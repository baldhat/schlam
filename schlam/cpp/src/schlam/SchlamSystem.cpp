//
// Created by jonathan_michel on 10/25/26.
//

#include "SchlamSystem.h"
#include "optimization/Optimizer.h"
#include "MotionModel.h"

#include <algorithm>
#include <thread>
#include <spdlog/common.h>
#include <tracy/Tracy.hpp>

#include "Frame.h"
#include "KeyFrame.h"
#include "Map.h"
#include "MapPoint.hpp"
#include "Matcher.h"
#include "feature_detection/orb/ORBFeatureDetector.h"
#include "helpers/Profiler.h"
#include "Ransac.h"
#include "helpers/utils.h"
#include "data/DatasetInterface.hpp"
#include "optimization/CovisibilityHelpers.h"
#include "tft/transformer.hpp"
#include "plotting/IPlotter.hpp"

SchlamSystem::SchlamSystem(
        std::shared_ptr<DatasetInterface> dataset,
        std::shared_ptr<tft::Transformer> transformer,
        std::shared_ptr<IPlotter> plotter,
        std::shared_ptr<ORBFeatureDetector> featureDetector,
        std::shared_ptr<Optimizer> optimizer,
        MotionModel& motionModel,
        schlam::config::Config settings)
    : dataset_(dataset)
    , transformer_(transformer)
    , plotter_(plotter)
    , featureDetector_(featureDetector)
    , optimizer_(optimizer)
    , motionModel_(motionModel)
    , settings_(std::move(settings))
    , reconstructor_(settings_.reconstruction)
    , imuSynchronizer_(settings_.imu.maximumSampleGapMs)
    , localMappingQueue_(settings_.mapping.queueCapacity) {

    if (dataset_->hasGT()) {
        cameraToGroundTruthBody_ = transformer_->findTransform("gt/cam0", "gt/body");
    }
    if (dataset_->hasIMU()) {
        cameraToIMU_ = transformer_->findTransform("gt/cam0", dataset_->getImuFrame());
        if (cameraToIMU_) plotter_->setCameraToImu(cameraToIMU_);
    }
}

SchlamSystem::~SchlamSystem() {
    finishLocalMapping();
    plotter_->finish();
}

SchlamResult SchlamSystem::run() {
    tracy::SetThreadName("Main");
    std::size_t processedFrames = 0;
    double processingMilliseconds = 0.0;

    // initialization
    while (state_ != TrackingState::LOST && !plotter_->shouldQuit() && !dataset_->empty()) {
        const auto frameStart = std::chrono::steady_clock::now();

        auto data = getNextSynchronizedData();
        if (!data.imageData || plotter_->shouldQuit()) break;

        Profiler frameTimer(*plotter_, frameStart);

        plotter_->updateFrustum(data.imageData);

        if (settings_.imu.gyroPrediction && cameraToIMU_) gyroPredictor_.addInterval(data.imuSamples);
        if (waitingForMetricInitialization()) imuInitializer_.addInterval(data.imuSamples);

        std::size_t candidateMatches = 0;
        switch (state_) {
            case TrackingState::INITIALIZING:
                candidateMatches = initialize(data);
                break;
            case TrackingState::TRACKING:
                candidateMatches = track(data);
                break;
            case TrackingState::LOST:
                break;

        }

        ++processedFrames;
        plotter_->updateStatus({state_, processedFrames, candidateMatches, map_ ? map_->getCounts() : MapCounts{}});
        FrameMarkNamed("Frame");
        const double frameMilliseconds = frameTimer.finish();
        processingMilliseconds += frameMilliseconds;
        std::cout << "Frame handling took " << frameMilliseconds << " ms" << std::endl;
        while (plotter_->shouldPause() && !plotter_->shouldQuit()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    finishLocalMapping();
    plotter_->finish();

    SchlamResult result = buildResult(processedFrames, processingMilliseconds);
    return result;
}

SynchronizedData SchlamSystem::getNextSynchronizedData() {
    auto imageData = dataset_->getNextImageData();
    if (!imageData) return {};
    const auto timestamp = imageData->mTimestamp;
    auto groundTruthPose = synchronizeGroundTruth(timestamp);
    auto imuSamples = dataset_->hasIMU() ? imuSynchronizer_.advanceTo(*dataset_, timestamp) : std::vector<ImuSample>{};
    plotter_->updateTimestamp(timestamp);
    return {std::move(imageData), std::move(imuSamples), std::move(groundTruthPose)};
}

std::shared_ptr<tft::RigidTransform3D> SchlamSystem::cameraToWorldFromGroundTruth(const GTData& data) const {
    const auto bodyToWorld = std::make_shared<tft::RigidTransform3D>(
        cameraToGroundTruthBody_->mTarget, "world", data.mRotation, data.mPosition);
    return bodyToWorld * cameraToGroundTruthBody_;
}

std::shared_ptr<tft::RigidTransform3D> SchlamSystem::synchronizeGroundTruth(utils::TTimestamp timestamp) {
    if (!cameraToGroundTruthBody_) return nullptr;
    const auto readNext = [this] {
        nextGroundTruth_ = dataset_->getNextGTData();
        if (!nextGroundTruth_) {
            groundTruthEof_ = true;
            return;
        }
        const auto pose = cameraToWorldFromGroundTruth(*nextGroundTruth_);
        groundTruthPath_.push_back({nextGroundTruth_->mTimestamp, pose->mRotation, pose->mTranslation});
    };
    if (!nextGroundTruth_ && !groundTruthEof_) readNext();
    while (nextGroundTruth_ && nextGroundTruth_->mTimestamp < timestamp) {
        previousGroundTruth_ = std::move(nextGroundTruth_);
        readNext();
    }

    auto nearest = nextGroundTruth_;
    if (previousGroundTruth_ &&
        (!nearest || timestamp - previousGroundTruth_->mTimestamp <= nearest->mTimestamp - timestamp)) {
        nearest = previousGroundTruth_;
    }
    constexpr auto tolerance = std::chrono::milliseconds(20);
    if (!nearest || nearest->mTimestamp - timestamp > tolerance || timestamp - nearest->mTimestamp > tolerance) {
        return nullptr;
    }

    const auto bodyToWorld = std::make_shared<tft::RigidTransform3D>(
        cameraToGroundTruthBody_->mTarget, "world", nearest->mRotation, nearest->mPosition);
    transformer_->registerTransform(bodyToWorld);
    const auto cameraToWorld = bodyToWorld * cameraToGroundTruthBody_;
    transformer_->registerTransform(cameraToWorld);
    return cameraToWorld;
}

std::size_t SchlamSystem::initialize(const SynchronizedData& data) {
    ZoneScoped;
    auto frame = std::make_shared<Frame>(data.imageData);

    featureDetector_->extractFeatures(*frame);

    const auto groundTruthSeed = settings_.imu.metricInitialization ? nullptr : data.cameraToWorld;
    if (!referenceFrame_ || (groundTruthSeed && !referenceGTCameraPose_)) {
        setFrameAsReference(frame, groundTruthSeed);
        return 0;
    }

    if (data.cameraToWorld) {
        plotter_->addGroundTruthCameraPosition(data.cameraToWorld->mTranslation);
    }

    auto oldFrame = referenceFrame_.get();
    auto [matches, _] = matchWindow(oldFrame->mKeypointTree,
                                 frame->mKeypointTree,
                                 settings_.initialization.matchHammingDistance,
                                 settings_.initialization.matchWindowPixels);
    plotter_->plotMatches(oldFrame->mImage, frame->mImage, matches);
    const auto candidateMatches = matches[0].size();
    TracyPlot("Matches", static_cast<int64_t>(candidateMatches));

    if (candidateMatches < settings_.initialization.minimumMatches) {
        setFrameAsReference(frame, groundTruthSeed);
        TracyPlot("New reference", data.imageData->mTimestamp.time_since_epoch().count());
        std::cout << "Selecting new reference" << std::endl;
        return candidateMatches;
    }

    auto reconstructOpt = reconstructor_.reconstructInitial(matches[0], matches[1], data.imageData->mIntrinsics);

    if (reconstructOpt.has_value()) {
        auto [R, t, pts, inliers] = reconstructOpt.value();
        auto filtered_pts = filterByInlierMask(pts, inliers);
        auto pts2D_1 = filterByInlierMask(matches[0], inliers);
        auto pts2D_2 = filterByInlierMask(matches[1], inliers);
        TracyPlot("Inliers", static_cast<int64_t>(filtered_pts.size()));

        auto [R_opt, t_opt, pts_opt] = optimizer_->optimizePoseAndPoints(
{pts2D_1, pts2D_2}, R, t, filtered_pts, data.imageData->mIntrinsics
        );

        if (referenceGTCameraPose_ && groundTruthSeed &&
            scaleToBaseline(referenceGTCameraPose_, groundTruthSeed, t_opt, pts_opt)) return candidateMatches;

        const std::string frameName = "pred/cam0";
        const auto referenceToNew = std::make_shared<tft::RigidTransform3D>(
            referenceFrameName_, frameName, R_opt, t_opt);
        referenceFrame_->mMapToCamera = tft::RigidTransform3D::identity(referenceFrameName_, referenceFrameName_);
        frame->mMapToCamera = referenceToNew;
        transformer_->registerTransform(referenceCameraToWorld_);
        const auto newCameraToWorld = referenceCameraToWorld_ * referenceToNew->inverse();
        transformer_->registerTransform(newCameraToWorld);
        plotter_->updateFrustum(data.imageData, newCameraToWorld);
        if (!referenceGTCameraPose_) {
            plotter_->addPredictedCameraPosition(referenceCameraToWorld_->mTranslation);
        }
        plotter_->addPredictedCameraPosition(newCameraToWorld->mTranslation);

        motionModel_.addPose(transformer_->findTransform(referenceFrameName_, "world"), referenceFrame_->mTimestamp);
        motionModel_.addPose(transformer_->findTransform(frameName, "world"), frame->mTimestamp);

        buildMap(referenceFrameName_, referenceFrame_, frame, pts2D_1, pts2D_2, pts_opt);
        predictedPath_.push_back({referenceFrame_->mTimestamp,
            referenceCameraToWorld_->mRotation, referenceCameraToWorld_->mTranslation});
        predictedPath_.push_back({frame->mTimestamp,
            newCameraToWorld->mRotation, newCameraToWorld->mTranslation});
        plotter_->setMap(map_.get());

        gyroPredictor_.startFromVisualPose();
        if (waitingForMetricInitialization()) {
            imuInitializer_.addPose(frame->mTimestamp, *newCameraToWorld, *cameraToIMU_);
        }
        state_ = TrackingState::TRACKING;
        startLocalMapping();
    }
    return candidateMatches;
}

std::size_t SchlamSystem::track(const SynchronizedData& data) {
    ZoneScoped;
    const auto linearPose = motionModel_.estimateLinearAt(data.imageData->mTimestamp);
    auto estimatedPose = linearPose;
    if (settings_.imu.gyroPrediction && cameraToIMU_) {
        if (const auto relativeBodyRotation = gyroPredictor_.rotation()) {
            const auto& cameraToBody = cameraToIMU_->mRotation;
            const Eigen::Matrix3d orientation = predictedPath_.back().rotation *
                cameraToBody.transpose() * *relativeBodyRotation * cameraToBody;
            estimatedPose = std::make_shared<tft::RigidTransform3D>(
                linearPose->mSource, linearPose->mTarget, orientation, linearPose->mTranslation);
        }
    }
    if (data.cameraToWorld) {
        plotter_->addGroundTruthCameraPosition(data.cameraToWorld->mTranslation);
    }

    auto frame = std::make_shared<Frame>(data.imageData);
    featureDetector_->extractFeatures(*frame);

    TrackingSnapshot trackingSnapshot = map_->getTrackingSnapshot();
    TracyPlot("MapPoints", static_cast<int64_t>(trackingSnapshot.mapPoints.size()));
    struct TrackingAttempt {
        std::vector<MapPointMatch> matches;
        std::array<std::vector<std::shared_ptr<KeyPoint>>, 2> features;
        PoseOptimizationResult pose;
        std::size_t inlierCount{0};
    };
    const auto estimate = [&](const std::shared_ptr<tft::RigidTransform3D>& seed) {
        TrackingAttempt attempt;
        transformer_->registerTransform(seed);
        attempt.matches = matchMapPointsByProjection(trackingSnapshot, frame, seed, transformer_,
            settings_.tracking.matchHammingDistance, settings_.tracking.projectionWindowPixels);
        std::vector<Eigen::Vector3d> points;
        points.reserve(attempt.matches.size());
        for (auto& features : attempt.features) features.reserve(attempt.matches.size());
        for (const auto& match : attempt.matches) {
            points.push_back(trackingSnapshot.mapPoints.at(match.mapPointId).mPosition);
            attempt.features[0].push_back(match.projectedFeature);
            attempt.features[1].push_back(match.feature);
        }
        const auto initial = transformer_->findTransform(trackingSnapshot.frame, seed->mSource);
        attempt.pose = optimizer_->optimizePoseWithInliers(attempt.features[1], initial->mRotation,
            initial->mTranslation, points, data.imageData->mIntrinsics);
        const Eigen::Vector3d cameraCenter = -attempt.pose.rotation.transpose() * attempt.pose.translation;
        for (std::size_t j = 0; j < attempt.matches.size(); ++j) {
            const auto& point = trackingSnapshot.mapPoints.at(attempt.matches[j].mapPointId);
            attempt.pose.inliers[j] = attempt.pose.inliers[j] && point.isViewDirectionCompatible(cameraCenter);
            attempt.inlierCount += attempt.pose.inliers[j];
        }
        return attempt;
    };
    auto attempt = estimate(estimatedPose);
    if (estimatedPose != linearPose &&
        (attempt.inlierCount < settings_.tracking.minimumPoseInliers ||
         attempt.matches.size() < settings_.tracking.minimumMatchesBeforeLost)) {
        auto fallback = estimate(linearPose);
        if (fallback.inlierCount >= settings_.tracking.minimumPoseInliers ||
            (attempt.inlierCount < settings_.tracking.minimumPoseInliers &&
             fallback.matches.size() >= attempt.matches.size())) {
            attempt = std::move(fallback);
            estimatedPose = linearPose;
        } else {
            transformer_->registerTransform(estimatedPose);
        }
    }
    plotter_->updateFrustum(data.imageData, estimatedPose);
    plotter_->plotMatches(frame->mImage, frame->mImage, attempt.features);
    const auto& matches = attempt.matches;
    const auto inlierCount = attempt.inlierCount;
    const auto& [rotation, translation, inliers] = attempt.pose;
    TracyPlot("Matches", static_cast<int64_t>(matches.size()));
    TracyPlot("Inliers", static_cast<int64_t>(inlierCount));
    if (inlierCount >= settings_.tracking.minimumPoseInliers) {
        frame->mMapToCamera = std::make_shared<tft::RigidTransform3D>(
            trackingSnapshot.frame, estimatedPose->mSource, rotation, translation);
        recordMapPointVisibility(trackingSnapshot, *frame, *frame->mMapToCamera);
        const Eigen::Vector3d acceptedCameraCenter = -rotation.transpose() * translation;
        for (std::size_t j = 0; j < matches.size(); ++j) {
            if (inliers[j]) {
                trackingSnapshot.newObservations.insert_or_assign(matches[j].mapPointId, Observation{matches[j].feature->getDescriptor(), acceptedCameraCenter});
            }
        }
        const auto mapToWorld = transformer_->findTransform(trackingSnapshot.frame, "world");

        map_->applyTrackingSnapshot(trackingSnapshot, frame->mTimestamp);

        if (map_->decideNewKeyframe(inlierCount, framesSinceLastKeyframe_, localMappingIdle_)) {
            framesSinceLastKeyframe_ = 0;
            const KeyFrameId frameId = map_->addKeyFrame(frame, matches, inliers);
            if (!localMappingIdle_) {
                optimizer_->stopCovisibility();
            }
            localMappingQueue_.push_back(frameId);
        }

        auto cameratoworld = mapToWorld * frame->mMapToCamera->inverse();
        transformer_->registerTransform(cameratoworld);
        motionModel_.addPose(cameratoworld, data.imageData->mTimestamp);
        gyroPredictor_.startFromVisualPose();
        predictedPath_.push_back({data.imageData->mTimestamp,
            cameratoworld->mRotation, cameratoworld->mTranslation});
        if (waitingForMetricInitialization()) {
            if (const auto initialization = imuInitializer_.addPose(frame->mTimestamp, *cameratoworld, *cameraToIMU_)) {
                applyImuInitialization(*initialization);
                cameratoworld = transformer_->findTransform(cameratoworld->mSource, "world");
            }
        }
        plotter_->updateFrustum(data.imageData, cameratoworld);
        plotter_->addPredictedCameraPosition(cameratoworld->mTranslation);
    } else {
        map_->setTrackedPoints(frame->mTimestamp);
    }

    framesSinceLastKeyframe_++;
    if (matches.size() < settings_.tracking.minimumMatchesBeforeLost) {
        std::cout << "Lost tracking!" << std::endl;
        state_ = TrackingState::LOST;
    }
    return matches.size();
}

bool SchlamSystem::waitingForMetricInitialization() const {
    return settings_.imu.metricInitialization && cameraToIMU_ && dataset_->hasIMU() && !imuInitialization_;
}

void SchlamSystem::startLocalMapping() {
    stopLocalMapping_ = false;
    localMappingThread_ = std::thread(&SchlamSystem::localMapping, this);
}

void SchlamSystem::applyImuInitialization(ImuInitialization initialization) {
    const Eigen::Matrix3d alignGravity = Eigen::Quaterniond::FromTwoVectors(
        initialization.gravity, -Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const auto scale = initialization.scale;

    // Drain queued visual optimization before changing the map's units.
    finishLocalMapping();
    map_->scaleGeometry(scale);
    referenceCameraToWorld_ = std::make_shared<tft::RigidTransform3D>(referenceFrameName_, "world",
        alignGravity * referenceCameraToWorld_->mRotation, scale * alignGravity * referenceCameraToWorld_->mTranslation);
    transformer_->registerTransform(referenceCameraToWorld_);
    for (auto& pose : predictedPath_) {
        pose.rotation = (alignGravity * pose.rotation).eval();
        pose.position = (scale * alignGravity * pose.position).eval();
    }
    motionModel_.clear();
    for (std::size_t i = predictedPath_.size() - 2; i < predictedPath_.size(); ++i) {
        const auto& pose = predictedPath_[i];
        auto cameraToWorld = std::make_shared<tft::RigidTransform3D>("pred/cam0", "world", pose.rotation, pose.position);
        motionModel_.addPose(cameraToWorld, pose.timestamp);
        if (i == predictedPath_.size() - 1) transformer_->registerTransform(cameraToWorld);
    }

    initialization.gravity = alignGravity * initialization.gravity;
    initialization.velocity = alignGravity * initialization.velocity;
    gyroPredictor_.setBias(initialization.gyroscopeBias);
    imuInitialization_ = initialization;
    imuInitializer_.clear();
    plotter_->setMap(map_.get());
    // track() publishes the current pose after updating the frustum.
    const auto history = std::span<const PredictedPose>(predictedPath_).first(predictedPath_.size() - 1);
    plotter_->replacePredictedCameraPath(history);
    startLocalMapping();
}

void SchlamSystem::localMapping() {
    tracy::SetThreadName("Local Mapping");
    while (!stopLocalMapping_ || !localMappingQueue_.empty()) {
        localMappingIdle_ = true;

        if (localMappingQueue_.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        auto frameId = localMappingQueue_.pull_front();
        localMappingIdle_ = false;
        ZoneScoped;

        map_->cullMapPoints();

        triangulateUnmatchedFeatures(frameId);

        optimizer_->optimizeCovisibilityGraph(map_.get(), std::prev(map_->mKeyFrames.end())->second,
            settings_.optimizer.localMaxVariableKeyframes, settings_.optimizer.localMaxFixedKeyframes);

    }
    std::cout << "Local mapping finished!" << std::endl;
}

bool SchlamSystem::scaleToBaseline(std::shared_ptr<tft::RigidTransform3D> referenceGTCameraPose,
                     std::shared_ptr<tft::RigidTransform3D> cameraToWorld,
                     Eigen::Vector3d& t_opt,
                     std::vector<Eigen::Matrix<double, 3, 1>>& pts_opt) {
    const double gtBaseline = (cameraToWorld->mTranslation -
                               referenceGTCameraPose->mTranslation).norm();
    const double estimatedBaseline = t_opt.norm();
    if (!std::isfinite(gtBaseline) || gtBaseline <= 0 ||
        !std::isfinite(estimatedBaseline) || estimatedBaseline <= 0) {
        return true;
    }
    const double scale = gtBaseline / estimatedBaseline;
    t_opt *= scale;
    for (auto& point : pts_opt) {
        point *= scale;
    }
    return false;
}

void SchlamSystem::buildMap(std::string prevFrameName,
              std::shared_ptr<Frame> referenceFrame,
              std::shared_ptr<Frame> frame,
              std::vector<std::shared_ptr<KeyPoint>> pts2D_1,
              std::vector<std::shared_ptr<KeyPoint>> pts2D_2, std::vector<Eigen::Vector3d> pts_opt) {
    map_ = std::make_unique<Map>(prevFrameName, settings_.mapping, settings_.mapPoints);
    const auto referenceKeyFrameId = map_->addKeyFrame(referenceFrame);
    const auto initialKeyFrameId = map_->addKeyFrame(frame);
    const auto pointIds = map_->addMapPoints(pts_opt, pts2D_2, initialKeyFrameId);
    for (std::size_t pointIndex = 0; pointIndex < pointIds.size(); ++pointIndex) {
        const auto referenceFeatureIndex = pts2D_1[pointIndex]->getIndex().value();
        const auto initialFeatureIndex = pts2D_2[pointIndex]->getIndex().value();
        map_->addObservation(referenceKeyFrameId, referenceFeatureIndex, pointIds[pointIndex]);
        map_->addObservation(initialKeyFrameId, initialFeatureIndex, pointIds[pointIndex]);
    }
    map_->setTrackedPoints(frame->mTimestamp, pointIds);
}

void SchlamSystem::triangulateUnmatchedFeatures(const std::size_t frameId) {
    std::size_t numNeighbors = settings_.mapping.triangulationNumNeighbors;
    std::size_t numShared = settings_.mapping.triangulationMinimumSharedObservedCount;
    auto neighbors = getCovisibilityNeighbors(map_.get(), frameId, numNeighbors, numShared);

    if (neighbors.size() < numNeighbors) {
        std::cout << "[WARN]: Could not find " << numNeighbors << " neighbors in covisibility graph! Only found "
        << neighbors.size() << "." << std::endl;
    }

    auto& frame = map_->mKeyFrames.at(frameId);

    for (auto& neighbor : neighbors) {
        auto& neighborFrame = map_->mKeyFrames.at(neighbor.first);
        const auto neighborToMap = neighborFrame.mMapToCamera->inverse();
        const auto transform = frame.mMapToCamera * neighborToMap;
        const auto matches = matchUnmatchedFeatures(neighborFrame, frame,
            settings_.mapping.triangulationMatchHammingDistance, *transform, settings_.reconstruction.essentialChi2);
        auto optionalResult = reconstructor_.triangulate(matches[0], matches[1], frame.mIntrinsics, transform);
        if (optionalResult.has_value()) {
            // add new MapPoints and observations
            auto [pts, inliers] = optionalResult.value();
            std::size_t numInliers{0};
            std::vector<MapPointId> newMapPointIds;
            for (std::size_t i = 0; i < pts.size(); i++) {
                if (inliers[i]) {
                    numInliers++;
                    const auto pointInMap = neighborToMap->apply(pts[i]);
                    const auto pointId = map_->addMapPoint(pointInMap, matches[0][i], frame.mId);
                    map_->mPoints.at(pointId).addTriangulationObservation(matches[1][i]->getDescriptor());
                    newMapPointIds.push_back(pointId);
                    map_->addObservation(neighborFrame.mId, matches[0][i]->getIndex().value(), pointId);
                    map_->addObservation(frame.mId, matches[1][i]->getIndex().value(), pointId);
                }
            }
            std::cout << "Triangulated " << numInliers << " new MapPoints!" << std::endl;
        }
    }
}

void SchlamSystem::setFrameAsReference(std::shared_ptr<Frame> frame,
                                       const std::shared_ptr<tft::RigidTransform3D>& cameraToWorld) {
    referenceCameraToWorld_ = cameraToWorld
        ? std::make_shared<tft::RigidTransform3D>(referenceFrameName_, "world",
                                                 cameraToWorld->mRotation, cameraToWorld->mTranslation)
        : tft::RigidTransform3D::identity(referenceFrameName_, "world");
    referenceGTCameraPose_ = cameraToWorld;
    referenceFrame_ = std::move(frame);
    if (referenceGTCameraPose_) {
        plotter_->resetCameraPaths(referenceGTCameraPose_->mTranslation);
    }
};

SchlamResult SchlamSystem::buildResult(std::size_t processedFrames, double processingMilliseconds) const {
    SchlamResult result;
    if (map_) {
        const auto snapshot = map_->getSnapshot();
        const auto mapToWorld = transformer_->findTransform(map_->mFrame, "world");
        result.mapPoints.reserve(snapshot.points.size());
        for (const auto& point : snapshot.points) {
            result.mapPoints.push_back(mapToWorld->apply(point));
        }
    }
    result.predictedPath = predictedPath_;
    result.groundTruthPath = groundTruthPath_;
    result.processedFrames = processedFrames;
    result.finalTrackingState = state_;
    result.imuInitialization = imuInitialization_;
    if (processingMilliseconds > 0.0) {
        result.averageFrameRate = 1000.0 * processedFrames / processingMilliseconds;
    }
    return result;
}

void SchlamSystem::finishLocalMapping() {
    stopLocalMapping_ = true;
    if (localMappingThread_.joinable()) localMappingThread_.join();
}
