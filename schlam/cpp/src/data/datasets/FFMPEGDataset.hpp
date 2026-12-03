#pragma once

#include "data/DatasetInterface.hpp"

#include <filesystem>
#include <string>

namespace schlam::config { struct LiveImu; }
namespace tft { class Transformer; }

class FFMPEGDataset final : public DatasetInterface {
public:
    FFMPEGDataset(const std::filesystem::path& calibrationFile, const std::string& source);
    ~FFMPEGDataset();

    double getImageAspectRatio() override;
    bool hasIMU() override { return static_cast<bool>(imu_); }
    bool isImuLive() const override { return static_cast<bool>(imu_); }
    std::string getCameraFrame() const override;
    std::string getImuFrame() const override;
    void enableLiveImu(const schlam::config::LiveImu& settings, tft::Transformer& transformer, int argc, char** argv);
    bool hasGT() override { return false; }
    std::shared_ptr<ImageData> getNextImageData() override;
    std::shared_ptr<IMUData> getNextIMUData() override;
    std::shared_ptr<GTData> getNextGTData() override { return nullptr; }
    bool empty() override { return !stream_; }
    Eigen::Matrix3d getCameraIntrinsics() override { return intrinsics_; }
    float percentageRead() override { return 0.0f; }

private:
    struct LiveImu;
    struct Stream;
    std::unique_ptr<Stream> stream_;
    std::unique_ptr<LiveImu> imu_;
    utils::TTimestamp::duration cameraTimeOffset_{};
    Eigen::Matrix3d intrinsics_;
    cv::Size imageSize_;
    cv::Mat undistortMap1_;
    cv::Mat undistortMap2_;
};
