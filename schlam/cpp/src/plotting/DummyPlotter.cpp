//
// Created by jonathan_michel on 10/24/26.
//

#include "DummyPlotter.h"

#include <iostream>

bool DummyPlotter::shouldPause() {return false;}
void DummyPlotter::setMap(const Map* map) {}
void DummyPlotter::updateFrustum(const std::shared_ptr<ImageData> aImageData,
                   const std::shared_ptr<tft::RigidTransform3D> aPredictedPose) {}
void DummyPlotter::updateTimestamp(const utils::TTimestamp& aTimestamp) {}
void DummyPlotter::updateStatus(const PlotterStatus& status) {
    const bool stateChanged = status.state != mStatus.state;
    mStatus = status;
    const auto now = std::chrono::steady_clock::now();
    if (stateChanged || mReportedFrames == 0 || now >= mNextReport) {
        reportStatus();
        mNextReport = now + std::chrono::seconds(1);
    }
}
void DummyPlotter::recordFrameTime(std::chrono::steady_clock::duration elapsed) {}
void DummyPlotter::resetCameraPaths(const Eigen::Vector3d& aReferencePosition) {}
void DummyPlotter::addGroundTruthCameraPosition(const Eigen::Vector3d& aPosition) {}
void DummyPlotter::addPredictedCameraPosition(const Eigen::Vector3d& aPosition) {}
void DummyPlotter::plotFeatures(const cv::Mat &aImage, const std::vector<std::shared_ptr<KeyPoint>>& aFeatures,
                      const QuadTreeNode& aTree) {}
void DummyPlotter::plotMatches(const cv::Mat& oldFrame, const cv::Mat& newFrame,
                 const std::array<std::vector<std::shared_ptr<KeyPoint>>, 2>& aMatches) {}
void DummyPlotter::run() { }

void DummyPlotter::finish() noexcept {
    if (mReportedFrames != mStatus.processedFrames) reportStatus();
}

void DummyPlotter::reportStatus() {
    std::clog << "[SLAM] " << trackingStateName(mStatus.state)
              << ", frames " << mStatus.processedFrames
              << ", tracked points " << mStatus.map.trackedPoints << '/' << mStatus.map.points
              << ", candidate matches " << mStatus.candidateMatches
              << ", keyframes " << mStatus.map.keyFrames << '\n';
    mReportedFrames = mStatus.processedFrames;
}
