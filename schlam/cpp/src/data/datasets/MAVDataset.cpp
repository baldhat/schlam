
#include "MAVDataset.hpp"
#include "tft/rigid_transform_3d.hpp"
#include "data/data_helper.hpp"

#include <csv.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc.hpp>

#include <yaml-cpp/yaml.h>

// STL
#include <filesystem>
#include <stdexcept>



MAVDataset::MAVDataset(std::shared_ptr<tft::Transformer> aTransformer, const std::string& sequence)
    : mImageQueue(3), mIMUQueue(2000), mGTQueue(2000), mSequence(sequence) {
    const char *raw_val = std::getenv("MAV_PATH");
    mDatasetPath = std::filesystem::path((raw_val != nullptr) ? raw_val : "") / mSequence / "mav0";

    loadCamera0Config();
    aTransformer->registerTransform(std::make_shared<tft::RigidTransform3D>(
        mCamera0CF, mGTCF, mCamera0Rotation, mCamera0Translation));

    loadIMUConfig(*aTransformer);
    loadGTConfig();
    mImageLoader = std::thread(&MAVDataset::loadImageData, this);
    if (hasIMU()) mIMULoader = std::thread(&MAVDataset::loadIMUData, this);
    if (hasGT()) mGTLoader = std::thread(&MAVDataset::loadGTData, this);
}

MAVDataset::~MAVDataset() {
    mImageQueue.close();
    mIMUQueue.close();
    mGTQueue.close();
    if (mImageLoader.joinable())
        mImageLoader.join();
    if (mIMULoader.joinable())
        mIMULoader.join();
    if (mGTLoader.joinable())
        mGTLoader.join();
}

double MAVDataset::getImageAspectRatio() {
    return 1920 / 1080.0;
}

bool MAVDataset::hasIMU() {
    return static_cast<bool>(mIMUCSVReader);
}

bool MAVDataset::hasGT() {
    return static_cast<bool>(mGTCSVReader);
}

bool MAVDataset::empty() {
    return mImageQueue.closed() && mImageQueue.empty();
}

float MAVDataset::percentageRead() {
    const auto count = mNumImages.load();
    return count == 0 ? 0.0f : static_cast<float>(100.0 * mNumImagesRead / count);
}

void MAVDataset::loadCamera0Config() {
    mCamera0Path = mDatasetPath / "cam0";
    YAML::Node camera0Config = YAML::LoadFile(mCamera0Path / "sensor.yaml");
    double fu = camera0Config["intrinsics"][0].as<double>(0.0);
    double fv = camera0Config["intrinsics"][1].as<double>(0.0);
    double cu = camera0Config["intrinsics"][2].as<double>(0.0);
    double cv = camera0Config["intrinsics"][3].as<double>(0.0);
    mCamera0Intrinsics << fu, 0, cu, 0, fv, cv, 0, 0, 1;

    const auto coefficients = camera0Config["distortion_coefficients"].as<std::vector<double> >(std::vector<double>{});
    const auto distortionModel = camera0Config["distortion_model"].as<std::string>("rad-tan");
    const auto cameraModel = camera0Config["camera_model"].as<std::string>("pinhole");
    mCamera0DistortionCoefficients = cv::Mat(coefficients).clone();

    auto ec = camera0Config["T_BS"]["data"].as<std::vector<double> >();
    mCamera0Rotation << ec[0], ec[1], ec[2], ec[4], ec[5], ec[6], ec[8], ec[9],
            ec[10];
    mCamera0Translation = Eigen::Vector3d(ec[3], ec[7], ec[11]);
}

Eigen::Matrix3d MAVDataset::getCameraIntrinsics() {
    return mCamera0Intrinsics;
}


void MAVDataset::loadIMUConfig(tft::Transformer& transformer) {
    const auto imuDataPath = mDatasetPath / "imu0" / "data.csv";
    if (!std::filesystem::exists(imuDataPath)) return;
    YAML::Node imuConfig = YAML::LoadFile(mDatasetPath / "imu0" / "sensor.yaml");
    mGyroscopeNoiseDensity = imuConfig["gyroscope_noise_density"].as<double>();
    mGyroscopeRandomWalk = imuConfig["gyroscope_random_walk"].as<double>();
    mAccelerometerNoiseDensity = imuConfig["accelerometer_noise_density"].as<double>();
    mAccelerometerRandomWalk = imuConfig["accelerometer_random_walk"].as<double>();

    if (const auto extrinsics = imuConfig["T_BS"]; extrinsics) {
        const auto matrix = extrinsics["data"].as<std::vector<double>>();
        if (matrix.size() != 16) throw std::invalid_argument("IMU T_BS must be a 4x4 matrix");
        Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> imuToBody(matrix.data());
        if (!imuToBody.isIdentity()) {
            mIMUCF = "gt/imu0";
            transformer.registerTransform(std::make_shared<tft::RigidTransform3D>(
                mIMUCF, mGTCF, imuToBody.topLeftCorner<3, 3>(), imuToBody.topRightCorner<3, 1>()));
        }
    }

    mIMUCSVReader = std::make_shared<io::CSVReader<7>>(imuDataPath.string());
    mIMUCSVReader->read_header(io::ignore_extra_column, "#timestamp [ns]",
                               "w_RS_S_x [rad s^-1]", "w_RS_S_y [rad s^-1]",
                               "w_RS_S_z [rad s^-1]", "a_RS_S_x [m s^-2]",
                               "a_RS_S_y [m s^-2]", "a_RS_S_z [m s^-2]");
}

void MAVDataset::loadGTConfig() {
    const auto gtDataPath = mDatasetPath / "state_groundtruth_estimate0" / "data.csv";
    if (!std::filesystem::exists(gtDataPath)) return;
    mGTCSVReader = std::make_shared<io::CSVReader<11>>(gtDataPath.string());
    mGTCSVReader->read_header(
        io::ignore_extra_column, "#timestamp", "p_RS_R_x [m]", "p_RS_R_y [m]",
        "p_RS_R_z [m]", "q_RS_w []", "q_RS_x []", "q_RS_y []", "q_RS_z []",
        "v_RS_R_x [m s^-1]", "v_RS_R_y [m s^-1]", "v_RS_R_z [m s^-1]");
}

void MAVDataset::loadImageData() {
    auto imagePath = mCamera0Path / "data";
    std::vector<std::filesystem::path> filesInDirectory;
    auto imageFilepaths = std::filesystem::directory_iterator(imagePath);
    std::copy(imageFilepaths, std::filesystem::directory_iterator(), std::back_inserter(filesInDirectory));
    std::sort(filesInDirectory.begin(), filesInDirectory.end());

    mNumImages = filesInDirectory.size();

    cv::Mat cameraMatrix;
    cv::eigen2cv(mCamera0Intrinsics, cameraMatrix);
    cv::Mat map1, map2;
    cv::Size mapSize;

    for (auto &filepath: filesInDirectory) {
        const std::string imageFile = filepath.string();
        utils::TTimestamp timestamp =
                helpers::stringNanoToTimePoint(filepath.filename().stem());

        cv::Mat image = cv::imread(imageFile, cv::IMREAD_GRAYSCALE);
        if (!image.empty() && !mCamera0DistortionCoefficients.empty()) {
            if (map1.empty() || mapSize != image.size()) {
                mapSize = image.size();
                // Keep the original intrinsics for the corrected pinhole image.
                cv::initUndistortRectifyMap(cameraMatrix, mCamera0DistortionCoefficients,
                                            cv::Mat(), cameraMatrix, mapSize, CV_16SC2, map1, map2);
            }
            cv::Mat correctedImage;
            cv::remap(image, correctedImage, map1, map2, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
            image = std::move(correctedImage);
        }
        auto imageData = std::make_shared<ImageData>(
            timestamp, image, mCamera0Intrinsics, mCamera0CF);
        if (!helpers::pushWhileOpen(mImageQueue, std::move(imageData))) break;
    }
    mImageQueue.close();
}

void MAVDataset::loadIMUData() {
    std::uint64_t ts;
    double ax, ay, az, wx, wy, wz;
    while (mIMUCSVReader->read_row(ts, wx, wy, wz, ax, ay, az)) {
        auto imuData = std::make_shared<IMUData>(
            helpers::longNanoToTimePoint(ts), Eigen::Vector3d(ax, ay, az), Eigen::Vector3d(wx, wy, wz), mIMUCF,
            mGyroscopeNoiseDensity, mGyroscopeRandomWalk,
            mAccelerometerNoiseDensity, mAccelerometerRandomWalk);
        if (!helpers::pushWhileOpen(mIMUQueue, std::move(imuData))) break;
    }
    mIMUQueue.close();
}

void MAVDataset::loadGTData() {
    std::uint64_t gt_ts;
    double gt_px, gt_py, gt_pz, gt_qw, gt_qx, gt_qy, gt_qz, gt_vx, gt_vy, gt_vz;
    while (mGTCSVReader->read_row(gt_ts, gt_px, gt_py, gt_pz, gt_qw, gt_qx, gt_qy,
                                  gt_qz, gt_vx, gt_vy, gt_vz)) {
        Eigen::Vector3d gtPos(gt_px, gt_py, gt_pz);
        Eigen::Vector3d gtVel(gt_vx, gt_vy, gt_vz);
        Eigen::Quaterniond gtQuat(gt_qw, gt_qx, gt_qy, gt_qz);
        // The CSV quaternion can have norm drift. Eigen's conversion assumes a
        // unit quaternion; otherwise the matrix includes scale/shear and is not
        // a valid rotation for either tracking or trajectory evaluation.
        gtQuat.normalize();

        auto gtData = std::make_shared<GTData>(helpers::longNanoToTimePoint(gt_ts), gtPos, gtQuat.toRotationMatrix(),
                                               gtVel, "world");
        if (!helpers::pushWhileOpen(mGTQueue, std::move(gtData))) break;
    }
    mGTQueue.close();
}

std::shared_ptr<ImageData> MAVDataset::getNextImageData() {
    std::shared_ptr<ImageData> imageData;
    if (mImageQueue.wait_pull_front(imageData) == boost::queue_op_status::success) ++mNumImagesRead;
    return imageData;
}

std::shared_ptr<IMUData> MAVDataset::getNextIMUData() {
    std::shared_ptr<IMUData> sample;
    if (hasIMU()) mIMUQueue.wait_pull_front(sample);
    return sample;
}

std::shared_ptr<GTData> MAVDataset::getNextGTData() {
    std::shared_ptr<GTData> sample;
    if (hasGT()) mGTQueue.wait_pull_front(sample);
    return sample;
}

