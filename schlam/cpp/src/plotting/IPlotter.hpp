//
// Created by jonathan_michel on 10/24/26.
//

#ifndef SCHLAM_PLOTTERINTERFACE_H
#define SCHLAM_PLOTTERINTERFACE_H

#include <span>

#include "schlam/Map.h"
#include "schlam/TrackingState.hpp"
#include "../schlam/helpers/utils.h"
#include "data/image_data.hpp"

class QuadTreeNode;
struct PredictedPose;

struct PlotterStatus {
    TrackingState state{TrackingState::INITIALIZING};
    std::size_t processedFrames{0};
    std::size_t candidateMatches{0};
    MapCounts map;
    bool metricTracking = false;
};

class IPlotter {
public:
    virtual ~IPlotter() = default;
    virtual bool shouldPause() = 0;
    virtual bool shouldQuit() const { return false; }
    // The map stays alive until finish() returns.
    virtual void setMap(const Map* map) = 0;
    // The calibration maps camera coordinates into the IMU frame. Set before run().
    virtual void setCameraToImu(std::shared_ptr<const tft::RigidTransform3D>) {}
    // The predicted pose maps the camera into world coordinates.
    virtual void updateFrustum(const std::shared_ptr<ImageData> aImageData,
                       const std::shared_ptr<tft::RigidTransform3D> aPredictedPose = nullptr) = 0;
    virtual void updateTimestamp(const utils::TTimestamp& aTimestamp) = 0;
    virtual void updateStatus(const PlotterStatus&) {}
    virtual void recordFrameTime(std::chrono::steady_clock::duration elapsed) = 0;
    // Camera positions are expressed in world coordinates.
    virtual void resetCameraPaths(const Eigen::Vector3d& aReferencePosition) = 0;
    virtual void replacePredictedCameraPath(std::span<const PredictedPose>) {}
    virtual void addGroundTruthCameraPosition(const Eigen::Vector3d& aPosition) = 0;
    virtual void addPredictedCameraPosition(const Eigen::Vector3d& aPosition) = 0;
    virtual void plotFeatures(const cv::Mat &aImage, const std::vector<std::shared_ptr<KeyPoint>>& aFeatures,
                      const QuadTreeNode& aTree) = 0;
    virtual void plotMatches(const cv::Mat& oldFrame, const cv::Mat& newFrame,
                     const std::array<std::vector<std::shared_ptr<KeyPoint>>, 2>& aMatches) = 0;
    // Start visualization.
    virtual void run() = 0;
    // Flush asynchronous work once mapping is complete. May be called again during teardown.
    virtual void finish() noexcept {}
};

#endif //SCHLAM_PLOTTERINTERFACE_H
