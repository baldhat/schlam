#include <gtest/gtest.h>

#include "data/datasets/MAVDataset.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <array>
#include <numbers>
#include <optional>

#include "data/data_helper.hpp"
#include "tft/transformer.hpp"
#include "schlam/SchlamValidator.h"

class MAVDatasetTest : public ::testing::Test {
protected:
    std::filesystem::path dataset;
    std::filesystem::path datasetRoot;
    std::optional<std::string> originalDatasetPath;

    void SetUp() override {
        if (const char* value = std::getenv("MAV_PATH")) originalDatasetPath = value;
        datasetRoot = std::filesystem::temp_directory_path() /
            ("schlam_loader_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        dataset = datasetRoot / "ci_smoke" / "mav0";
        std::filesystem::create_directories(dataset / "cam0/data");
        std::filesystem::create_directories(dataset / "imu0");
        std::filesystem::create_directories(dataset / "state_groundtruth_estimate0");
        setenv("MAV_PATH", datasetRoot.c_str(), 1);
        std::ofstream(dataset / "imu0/sensor.yaml") <<
            "gyroscope_noise_density: 0.001\ngyroscope_random_walk: 0.001\n"
            "accelerometer_noise_density: 0.001\naccelerometer_random_walk: 0.001\n";
        std::ofstream(dataset / "imu0/data.csv") <<
            "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
            "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
            "1000000000,0,0,0,0,0,0\n";
        std::ofstream(dataset / "state_groundtruth_estimate0/data.csv") <<
            "#timestamp,p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],"
            "q_RS_y [],q_RS_z [],v_RS_R_x [m s^-1],v_RS_R_y [m s^-1],v_RS_R_z [m s^-1]\n"
            "1000000000,0,0,0,1,0,0,0,0,0,0\n";
    }

    void TearDown() override {
        if (originalDatasetPath) setenv("MAV_PATH", originalDatasetPath->c_str(), 1);
        else unsetenv("MAV_PATH");
        std::filesystem::remove_all(datasetRoot);
    }

    void calibration(const std::string& distortionYaml) {
        std::ofstream(dataset / "cam0/sensor.yaml") <<
            "camera_model: pinhole\nintrinsics: [40, 45, 31.5, 31.5]\n" << distortionYaml <<
            "T_BS:\n  data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]\n";
    }

    cv::Mat image(const std::string& timestamp, cv::Size size = {64, 64}) {
        cv::Mat pixels(size, CV_8UC1);
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) pixels.at<uint8_t>(y, x) = 3 * x;
        }
        std::ofstream file(dataset / "cam0/data" / (timestamp + ".pgm"), std::ios::binary);
        file << "P5\n" << size.width << ' ' << size.height << "\n255\n";
        file.write(reinterpret_cast<const char*>(pixels.data), pixels.total());
        return pixels;
    }

    void expectIntrinsics(const ImageData& frame) {
        Eigen::Matrix3d expected;
        expected << 40, 0, 31.5, 0, 45, 31.5, 0, 0, 1;
        EXPECT_TRUE(frame.mIntrinsics.isApprox(expected));
        EXPECT_EQ(frame.mCoordinateFrame, "gt/cam0");
    }
};

TEST_F(MAVDatasetTest, ReadsImuPastGroundTruthEofWithCalibratedNoise) {
    calibration("");
    std::ofstream(dataset / "imu0/data.csv", std::ios::app) << "1005000000,1,2,3,4,5,6\n";

    MAVDataset loader(std::make_shared<tft::Transformer>(), "ci_smoke");
    ASSERT_TRUE(loader.getNextGTData());
    EXPECT_FALSE(loader.getNextGTData());
    ASSERT_TRUE(loader.getNextIMUData());
    const auto sample = loader.getNextIMUData();
    ASSERT_TRUE(sample);
    EXPECT_EQ(sample->mTimestamp, helpers::longNanoToTimePoint(1005000000ULL));
    EXPECT_TRUE(sample->mRotationalVelocity.isApprox(Eigen::Vector3d(1, 2, 3)));
    EXPECT_TRUE(sample->mAcceleration.isApprox(Eigen::Vector3d(4, 5, 6)));
    EXPECT_DOUBLE_EQ(sample->mAccelerometerNoiseDensity, 0.001);
    EXPECT_DOUBLE_EQ(sample->mAccelerometerRandomWalk, 0.001);
    EXPECT_DOUBLE_EQ(sample->mGyroscopeNoiseDensity, 0.001);
    EXPECT_DOUBLE_EQ(sample->mGyroscopeRandomWalk, 0.001);
    EXPECT_FALSE(loader.getNextIMUData());
}

TEST(DatasetQueueTest, ShutdownWithUnreadDataWakesTheProducer) {
    boost::sync_bounded_queue<int> queue(1);
    ASSERT_TRUE(helpers::pushWhileOpen(queue, 1));
    bool pushed = true;
    std::thread producer([&] { pushed = helpers::pushWhileOpen(queue, 2); });
    queue.close();
    producer.join();
    EXPECT_FALSE(pushed);
    int item = 0;
    EXPECT_EQ(queue.wait_pull_front(item), boost::queue_op_status::success);
    EXPECT_EQ(item, 1);
    EXPECT_EQ(queue.wait_pull_front(item), boost::queue_op_status::closed);
}

TEST_F(MAVDatasetTest, ComposesCameraToImuCalibrationWithoutGroundTruth) {
    calibration("");
    std::filesystem::remove(dataset / "state_groundtruth_estimate0/data.csv");
    std::ofstream(dataset / "imu0/sensor.yaml", std::ios::app) <<
        "T_BS:\n  data: [0, -1, 0, 0.1, 1, 0, 0, 0.2, 0, 0, 1, 0.3, 0, 0, 0, 1]\n";

    const auto transformer = std::make_shared<tft::Transformer>();
    MAVDataset loader(transformer, "ci_smoke");
    EXPECT_FALSE(loader.hasGT());
    EXPECT_FALSE(loader.getNextGTData());
    const auto sample = loader.getNextIMUData();
    ASSERT_TRUE(sample);
    EXPECT_EQ(sample->mCoordinateFrame, loader.getImuFrame());
    const auto cameraToImu = transformer->findTransform("gt/cam0", loader.getImuFrame());
    ASSERT_TRUE(cameraToImu);
    EXPECT_TRUE(cameraToImu->mRotation.isApprox(
        Eigen::AngleAxisd(-std::numbers::pi / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix()));
    EXPECT_TRUE(cameraToImu->mTranslation.isApprox(Eigen::Vector3d(-0.2, 0.1, -0.3)));
}

TEST_F(MAVDatasetTest, RadTanCorrectionUsesCalibratedRaysAndPreservesMetadata) {
    calibration("distortion_model: rad-tan\ndistortion_coefficients: [-0.25, 0.05, 0.01, -0.015]\n");
    image("1000000000");
    image("2000000000");
    MAVDataset loader(std::make_shared<tft::Transformer>(), "ci_smoke");
    for (int frameIndex = 0; frameIndex < 2; ++frameIndex) {
        const auto frame = loader.getNextImageData();
        ASSERT_EQ(frame->mImage.size(), cv::Size(64, 64));
        expectIntrinsics(*frame);
        EXPECT_EQ(frame->mTimestamp, helpers::longNanoToTimePoint((frameIndex + 1) * 1000000000ULL));
        // The input ramp has intensity 3*x. Compute its source coordinate from
        // the calibrated radial/tangential projection, independent of remapping.
        const double x = (10 - 31.5) / 40;
        const double y = (16 - 31.5) / 45;
        const double r2 = x * x + y * y;
        const double radial = 1 - 0.25 * r2 + 0.05 * r2 * r2;
        const double distortedX = x * radial + 2 * 0.01 * x * y - 0.015 * (r2 + 2 * x * x);
        const double expectedIntensity = 3 * (40 * distortedX + 31.5);
        EXPECT_NEAR(frame->mImage.at<uint8_t>(16, 10), expectedIntensity, 1);
        EXPECT_NE(frame->mImage.at<uint8_t>(16, 10), 30);
    }
}

TEST_F(MAVDatasetTest, ZeroRadTanDistortionPreservesImage) {
    calibration("distortion_model: rad-tan\ndistortion_coefficients: [0, 0, 0, 0]\n");
    const auto original = image("1000000000");
    MAVDataset loader(std::make_shared<tft::Transformer>(), "ci_smoke");
    const auto frame = loader.getNextImageData();
    EXPECT_EQ(cv::norm(original, frame->mImage, cv::NORM_INF), 0);
    expectIntrinsics(*frame);
}

TEST_F(MAVDatasetTest, EuRoCDistortionModelNameIsSupported) {
    calibration("distortion_model: radial-tangential\ndistortion_coefficients: [-0.25, 0.05, 0.01, -0.015]\n");
    image("1000000000");
    MAVDataset loader(std::make_shared<tft::Transformer>(), "ci_smoke");
    const auto frame = loader.getNextImageData();
    EXPECT_NE(frame->mImage.at<uint8_t>(16, 10), 30);
    expectIntrinsics(*frame);
}

TEST_F(MAVDatasetTest, CalibrationWithoutDistortionPreservesImage) {
    calibration("");
    const auto original = image("1000000000");
    MAVDataset loader(std::make_shared<tft::Transformer>(), "ci_smoke");
    EXPECT_EQ(cv::norm(original, loader.getNextImageData()->mImage, cv::NORM_INF), 0);
}

TEST_F(MAVDatasetTest, CorrectionMapsFollowImageResolution) {
    calibration("distortion_model: rad-tan\ndistortion_coefficients: [-0.25, 0.05, 0.01, -0.015]\n");
    image("1000000000");
    image("2000000000", {72, 60});
    MAVDataset loader(std::make_shared<tft::Transformer>(), "ci_smoke");
    EXPECT_EQ(loader.getNextImageData()->mImage.size(), cv::Size(64, 64));
    EXPECT_EQ(loader.getNextImageData()->mImage.size(), cv::Size(72, 60));
}

TEST_F(MAVDatasetTest, NormalizesGroundTruthQuaternionsBeforeCameraTrajectoryEvaluation) {
    calibration("");
    image("1000000000");
    const Eigen::Quaterniond orientation(Eigen::AngleAxisd(std::numbers::pi / 2, Eigen::Vector3d::UnitZ()));
    const std::array<double, 4> scales{1.0, 1.00001, 1.00005, -1.0001};
    const std::array<Eigen::Vector3d, 4> positions{
        Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0),
        Eigen::Vector3d(0, 1, 0), Eigen::Vector3d(0, 0, 1)};
    SchlamResult result;
    {
        std::ofstream imu(dataset / "imu0/data.csv");
        imu << "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
               "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n";
        std::ofstream gt(dataset / "state_groundtruth_estimate0/data.csv");
        gt << std::setprecision(17)
           << "#timestamp,p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],"
              "q_RS_y [],q_RS_z [],v_RS_R_x [m s^-1],v_RS_R_y [m s^-1],v_RS_R_z [m s^-1]\n";
        for (std::size_t i = 0; i < scales.size(); ++i) {
            const auto timestamp = 1000000000ULL + 5000000ULL * i;
            auto quaternion = orientation;
            quaternion.coeffs() *= scales[i];
            if (i == 2) {
                const auto rawRotation = quaternion.toRotationMatrix();
                ASSERT_GT((rawRotation.transpose() * rawRotation - Eigen::Matrix3d::Identity()).norm(), 1e-4);
            }
            imu << timestamp << ",0,0,0,0,0,0\n";
            gt << timestamp << ',' << positions[i].x() << ',' << positions[i].y() << ',' << positions[i].z()
               << ',' << quaternion.w() << ',' << quaternion.x() << ',' << quaternion.y() << ',' << quaternion.z()
               << ",0,0,0\n";
            result.predictedPath.push_back({helpers::longNanoToTimePoint(timestamp),
                orientation.toRotationMatrix(), positions[i]});
        }
    }
    auto transformer = std::make_shared<tft::Transformer>();
    MAVDataset loader(transformer, "ci_smoke");
    const auto cameraToBody = transformer->findTransform("gt/cam0", "gt/body");
    for (std::size_t i = 0; i < scales.size(); ++i) {
        const auto gt = loader.getNextGTData();
        EXPECT_EQ(gt->mTimestamp, result.predictedPath[i].timestamp);
        EXPECT_TRUE(gt->mPosition.isApprox(positions[i]));
        EXPECT_TRUE(gt->mRotation.isApprox(orientation.toRotationMatrix(), 1e-12));
        EXPECT_TRUE((gt->mRotation.transpose() * gt->mRotation).isApprox(Eigen::Matrix3d::Identity(), 1e-12));
        EXPECT_NEAR(gt->mRotation.determinant(), 1.0, 1e-12);
        const auto bodyToWorld = std::make_shared<tft::RigidTransform3D>(
            "gt/body", "world", gt->mRotation, gt->mPosition);
        const auto cameraToWorld = bodyToWorld * cameraToBody;
        result.groundTruthPath.push_back({gt->mTimestamp, cameraToWorld->mRotation, cameraToWorld->mTranslation});
    }
    const auto validation = SchlamValidator().validate(result);
    ASSERT_EQ(validation.status, SchlamValidator::Status::SUCCESS);
    EXPECT_EQ(validation.matchedPoses, scales.size());
    EXPECT_NEAR(validation.absoluteTranslation->rmse, 0.0, 1e-12);
    EXPECT_NEAR(validation.relativeTranslation->rmse, 0.0, 1e-12);
    EXPECT_NEAR(validation.relativeRotationRadians->rmse, 0.0, 1e-12);
}
