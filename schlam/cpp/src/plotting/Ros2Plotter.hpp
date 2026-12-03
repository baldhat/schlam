#pragma once

#include "IPlotter.hpp"

namespace tft {
class Transformer;
}

class Ros2Plotter final : public IPlotter {
public:
    Ros2Plotter(std::shared_ptr<tft::Transformer> transformer, int argc, char** argv);
    ~Ros2Plotter() override;

    bool shouldPause() override { return false; }
    bool shouldQuit() const override;
    void setMap(const Map* map) override;
    void setCameraToImu(std::shared_ptr<const tft::RigidTransform3D> calibration) override;
    void updateFrustum(std::shared_ptr<ImageData> image,
                       std::shared_ptr<tft::RigidTransform3D> predictedPose = nullptr) override;
    void updateTimestamp(const utils::TTimestamp& timestamp) override;
    void updateStatus(const PlotterStatus& status) override;
    void recordFrameTime(std::chrono::steady_clock::duration elapsed) override;
    void resetCameraPaths(const Eigen::Vector3d& reference) override;
    void replacePredictedCameraPath(std::span<const PredictedPose> poses) override;
    void addGroundTruthCameraPosition(const Eigen::Vector3d& position) override;
    void addPredictedCameraPosition(const Eigen::Vector3d& position) override;
    void plotFeatures(const cv::Mat&, const std::vector<std::shared_ptr<KeyPoint>>&,
                      const QuadTreeNode&) override {}
    void plotMatches(const cv::Mat&, const cv::Mat&,
                     const std::array<std::vector<std::shared_ptr<KeyPoint>>, 2>&) override {}
    void run() override;
    void finish() noexcept override;

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};
