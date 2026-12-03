//
// Created by jonathan_michel on 10/25/26.
//

#ifndef SCHLAM_SCHLAMSYSTEM_H
#define SCHLAM_SCHLAMSYSTEM_H
#include <memory>
#include <thread>
#include <vector>
#include <boost/thread/concurrent_queues/sync_bounded_queue.hpp>
#include <Eigen/Eigen>

#include "ImuInitializer.h"
#include "MapTypes.h"
#include "Ransac.h"
#include "TrackingState.hpp"
#include "config/Config.hpp"
#include "utils.hpp"


namespace tft {
    class Transformer;
    class RigidTransform3D;
}

struct MapPointMatch;
class GTData;
class ORBFeatureDetector;
class IPlotter;
class DatasetInterface;
class ImageData;
class Optimizer;
class MotionModel;
class Map;
class Frame;
class KeyPoint;


struct SynchronizedData {
    std::shared_ptr<ImageData> imageData;
    std::vector<ImuSample> imuSamples;
    std::shared_ptr<tft::RigidTransform3D> cameraToWorld;
};

struct PredictedPose {
    utils::TTimestamp timestamp;
    Eigen::Matrix3d rotation;
    Eigen::Vector3d position;
};

struct SchlamResult {
    // Positions and camera poses are expressed in world coordinates.
    std::vector<Eigen::Vector3d> mapPoints;
    // Accepted online estimates, including the reference pose once initialized.
    std::vector<PredictedPose> predictedPath;
    // Processed frames / total processing seconds, excluding viewer pauses.
    double averageFrameRate{0.0};
    // Camera-to-world GT poses, at their original sensor timestamps (not image timestamps).
    // Includes samples consumed during initialization and synchronization.
    std::vector<PredictedPose> groundTruthPath;
    std::size_t processedFrames{0};
    TrackingState finalTrackingState{TrackingState::INITIALIZING};
    std::optional<ImuInitialization> imuInitialization;
};

class SchlamSystem {
public:
    SchlamSystem(
        std::shared_ptr<DatasetInterface> dataset,
        std::shared_ptr<tft::Transformer> transformer,
        std::shared_ptr<IPlotter> plotter,
        std::shared_ptr<ORBFeatureDetector> featureDetector,
        std::shared_ptr<Optimizer> optimizer,
        MotionModel& motionModel,
        schlam::config::Config settings = {});
    ~SchlamSystem();

    SchlamResult run();
private:
    std::shared_ptr<DatasetInterface> dataset_;
    std::shared_ptr<tft::Transformer> transformer_;
    std::shared_ptr<IPlotter> plotter_;
    std::shared_ptr<ORBFeatureDetector> featureDetector_;
    std::shared_ptr<Optimizer> optimizer_;
    MotionModel& motionModel_;
    schlam::config::Config settings_;
    Reconstructor reconstructor_;
    ImuSynchronizer imuSynchronizer_;
    GyroRotationPredictor gyroPredictor_;
    ImuInitializer imuInitializer_;
    std::optional<ImuInitialization> imuInitialization_;

    std::unique_ptr<Map> map_;
    std::vector<PredictedPose> predictedPath_;
    std::vector<PredictedPose> groundTruthPath_;
    std::shared_ptr<GTData> previousGroundTruth_;
    std::shared_ptr<GTData> nextGroundTruth_;
    bool groundTruthEof_{false};
    std::shared_ptr<tft::RigidTransform3D> cameraToGroundTruthBody_;
    std::shared_ptr<tft::RigidTransform3D> cameraToIMU_;
    std::uint32_t framesSinceLastKeyframe_{0};
    TrackingState state_{TrackingState::INITIALIZING};
    std::thread localMappingThread_;
    std::atomic_bool localMappingIdle_{false};
    std::atomic_bool stopLocalMapping_{false};
    boost::sync_bounded_queue<KeyFrameId> localMappingQueue_;

    // Reference frame
    std::shared_ptr<tft::RigidTransform3D> referenceCameraToWorld_;
    std::shared_ptr<tft::RigidTransform3D> referenceGTCameraPose_;
    std::shared_ptr<Frame> referenceFrame_;
    const char *referenceFrameName_ = "cam_ref";

    SynchronizedData getNextSynchronizedData();
    std::shared_ptr<tft::RigidTransform3D> synchronizeGroundTruth(utils::TTimestamp timestamp);
    std::shared_ptr<tft::RigidTransform3D> cameraToWorldFromGroundTruth(const GTData& data) const;
    bool waitingForMetricInitialization() const;
    void startLocalMapping();
    void applyImuInitialization(ImuInitialization initialization);

    bool scaleToBaseline(
        std::shared_ptr<tft::RigidTransform3D> referenceGTCameraPose,
        std::shared_ptr<tft::RigidTransform3D> cameraToWorld,
        Eigen::Vector3d& t_opt,
        std::vector<Eigen::Matrix<double, 3, 1>>& pts_opt
    );

    void buildMap(
        std::string prevFrameName,
        std::shared_ptr<Frame> referenceFrame,
        std::shared_ptr<Frame> frame,
        std::vector<std::shared_ptr<KeyPoint>> pts2D_1,
        std::vector<std::shared_ptr<KeyPoint>> pts2D_2,
        std::vector<Eigen::Vector3d> pts_opt
    );

    void triangulateUnmatchedFeatures(const std::size_t frameId);

    std::size_t initialize(const SynchronizedData& data);
    std::size_t track(const SynchronizedData& data);
    void localMapping();

    void setFrameAsReference(
        std::shared_ptr<Frame> frame,
        const std::shared_ptr<tft::RigidTransform3D>& cameraToWorld);

    SchlamResult buildResult(std::size_t processedFrames, double processingMilliseconds) const;

    void finishLocalMapping();
};

#endif //SCHLAM_SCHLAMSYSTEM_H
