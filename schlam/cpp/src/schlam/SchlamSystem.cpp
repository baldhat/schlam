//
// Created by jonathan_michel on 10/25/26.
//

#include "SchlamSystem.h"
#include "optimization/Optimizer.h"
#include "MotionModel.h"

#include <algorithm>
#include <ranges>
#include <stdexcept>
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

namespace {
constexpr auto imuKeyFramePeriod = std::chrono::milliseconds(400);
constexpr auto maximumImuLinkDuration = std::chrono::seconds(1);
constexpr auto imuHistoryDuration = std::chrono::seconds(2);

void applyKeyFrameCorrections(std::span<const KeyFrameSnapshot> keyframes, const tft::RigidTransform3D& mapToWorld,
                              std::span<PredictedPose> path) {
    struct Correction {
        utils::TTimestamp timestamp;
        Eigen::Vector3d trackedCenter;
        Eigen::Vector3d optimizedCenter;
        Eigen::Quaterniond rotation;

        Eigen::Vector3d apply(const Eigen::Vector3d& position) const {
            return optimizedCenter + rotation * (position - trackedCenter);
        }
    };

    std::vector<Correction> corrections;
    corrections.reserve(keyframes.size());
    for (const auto& keyframe : keyframes) {
        const auto tracked = std::ranges::lower_bound(path, keyframe.timestamp, {}, &PredictedPose::timestamp);
        if (tracked == path.end() || tracked->timestamp != keyframe.timestamp) continue;
        const auto& pose = keyframe.mapToCamera;
        const Eigen::Matrix3d cameraToWorld = mapToWorld.mRotation * pose.mRotation.transpose();
        const Eigen::Vector3d center = mapToWorld.mTranslation - cameraToWorld * pose.mTranslation;
        corrections.push_back({tracked->timestamp, tracked->position, center,
            Eigen::Quaterniond(cameraToWorld * tracked->rotation.transpose()).normalized()});
    }
    if (corrections.empty()) return;

    auto upper = corrections.begin();
    for (auto& pose : path) {
        while (std::next(upper) != corrections.end() && upper->timestamp < pose.timestamp) ++upper;
        const auto& lower = upper == corrections.begin() ? *upper : *std::prev(upper);
        const double segment = std::chrono::duration<double>(upper->timestamp - lower.timestamp).count();
        const double elapsed = std::chrono::duration<double>(pose.timestamp - lower.timestamp).count();
        const double weight = segment > 0.0 ? std::clamp(elapsed / segment, 0.0, 1.0) : 1.0;
        // Blend the corrections in time while retaining the tracked motion between anchors.
        pose.position = ((1.0 - weight) * lower.apply(pose.position) + weight * upper->apply(pose.position)).eval();
        pose.rotation = (lower.rotation.slerp(weight, upper->rotation).toRotationMatrix() * pose.rotation).eval();
    }
}
}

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

    if (settings_.imu.metricInitialization && settings_.imu.bundleAdjustment && settings_.imu.localKeyframes < 2) {
        throw std::invalid_argument("imu.localKeyframes must be at least two");
    }
    if (dataset_->hasGT()) {
        cameraToGroundTruthBody_ = transformer_->findTransform("gt/cam0", "gt/body");
    }
    if (dataset_->hasIMU()) {
        cameraToIMU_ = transformer_->findTransform(dataset_->getCameraFrame(), dataset_->getImuFrame());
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
    std::shared_ptr<ImageData> lastImage;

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

        lastImage = data.imageData;
        ++processedFrames;
        const bool metricTracking = dataset_->isImuLive() && imuInitialization_.has_value() &&
            state_ == TrackingState::TRACKING && consecutiveTrackingMisses_ == 0 && !data.imuSamples.empty();
        plotter_->updateStatus({state_, processedFrames, candidateMatches,
                                map_ ? map_->getCounts() : MapCounts{}, metricTracking});
        FrameMarkNamed("Frame");
        const double frameMilliseconds = frameTimer.finish();
        processingMilliseconds += frameMilliseconds;
        std::cout << "Frame handling took " << frameMilliseconds << " ms" << std::endl;
        while (plotter_->shouldPause() && !plotter_->shouldQuit()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    finishLocalMapping();
    SchlamResult result = buildResult(processedFrames, processingMilliseconds);
    if (result.inertialOptimizations > 0) {
        const auto& lastPose = result.predictedPath.back();
        if (lastImage->mTimestamp == lastPose.timestamp) {
            plotter_->updateFrustum(lastImage, std::make_shared<tft::RigidTransform3D>(
                "pred/cam0", "world", lastPose.rotation, lastPose.position));
        }
        plotter_->replacePredictedCameraPath(result.predictedPath);
    }
    plotter_->finish();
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

    const auto groundTruthSeed = settings_.imu.metricInitialization && cameraToIMU_ ? nullptr : data.cameraToWorld;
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
    if (gravityInMap_) appendImuHistory(data.imuSamples);
    const auto inertialPrediction = predictWithImu(data.imageData->mTimestamp);
    const auto linearPose = motionModel_.estimateLinearAt(data.imageData->mTimestamp);
    auto gyroPose = linearPose;
    if (settings_.imu.gyroPrediction && cameraToIMU_) {
        if (const auto relativeBodyRotation = gyroPredictor_.rotation()) {
            const auto& cameraToBody = cameraToIMU_->mRotation;
            const Eigen::Matrix3d orientation = predictedPath_.back().rotation *
                cameraToBody.transpose() * *relativeBodyRotation * cameraToBody;
            gyroPose = std::make_shared<tft::RigidTransform3D>(
                linearPose->mSource, linearPose->mTarget, orientation, linearPose->mTranslation);
        }
    }
    auto estimatedPose = gyroPose;
    bool recoveredWithoutProjection = false;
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
    const std::span<const double> resizeFactors = featureDetector_->pyramidResizeFactors();
    const auto refine = [&](std::vector<MapPointMatch> matches, const tft::RigidTransform3D& initial,
                            bool checkViewingDirection) {
        TrackingAttempt attempt;
        attempt.matches = std::move(matches);
        std::vector<Eigen::Vector3d> points;
        points.reserve(attempt.matches.size());
        for (auto& features : attempt.features) features.reserve(attempt.matches.size());
        for (const auto& match : attempt.matches) {
            points.push_back(trackingSnapshot.mapPoints.at(match.mapPointId).mPosition);
            attempt.features[0].push_back(match.projectedFeature);
            attempt.features[1].push_back(match.feature);
        }
        attempt.pose = optimizer_->optimizePoseWithInliers(attempt.features[1], initial.mRotation,
            initial.mTranslation, points, data.imageData->mIntrinsics);
        const Eigen::Vector3d cameraCenter = -attempt.pose.rotation.transpose() * attempt.pose.translation;
        for (std::size_t j = 0; j < attempt.matches.size(); ++j) {
            const auto& point = trackingSnapshot.mapPoints.at(attempt.matches[j].mapPointId);
            attempt.pose.inliers[j] = attempt.pose.inliers[j] &&
                (!checkViewingDirection || point.isViewDirectionCompatible(cameraCenter));
            attempt.inlierCount += attempt.pose.inliers[j];
        }
        return attempt;
    };
    const auto estimate = [&](const std::shared_ptr<tft::RigidTransform3D>& seed, double window, bool useScale = true) {
        transformer_->registerTransform(seed);
        auto matches = matchMapPointsByProjection(trackingSnapshot, frame, seed, transformer_,
            settings_.tracking.matchHammingDistance, window, useScale ? resizeFactors : std::span<const double>{});
        const auto initial = transformer_->findTransform(trackingSnapshot.frame, seed->mSource);
        return refine(std::move(matches), *initial, true);
    };
    const double window = settings_.tracking.projectionWindowPixels;
    const auto inertialPose = inertialPrediction ? inertialPrediction->cameraToWorld : linearPose;
    auto attempt = estimate(estimatedPose, window);
    const auto acceptsPose = [this](const TrackingAttempt& candidate) {
        return candidate.inlierCount >= settings_.tracking.minimumPoseInliers &&
               candidate.matches.size() >= settings_.tracking.minimumMatchesBeforeLost;
    };
    std::shared_ptr<tft::RigidTransform3D> lastAttempted = estimatedPose;
    for (const auto& seed : {inertialPose, linearPose}) {
        const bool weakVisualTracking = inertialPrediction && attempt.inlierCount < settings_.mapping.keyframeMinimumInliers;
        if (acceptsPose(attempt) && !weakVisualTracking) break;
        if (seed == lastAttempted || seed == estimatedPose) continue;
        auto fallback = estimate(seed, window);
        lastAttempted = seed;
        if ((acceptsPose(fallback) && (!acceptsPose(attempt) || fallback.inlierCount > attempt.inlierCount)) ||
            (attempt.inlierCount < settings_.tracking.minimumPoseInliers &&
             fallback.matches.size() >= attempt.matches.size())) {
            attempt = std::move(fallback);
            estimatedPose = seed;
        }
    }
    // Keep an unscaled retry at the usual radius before admitting the extra
    // descriptor candidates of a wider window.
    const auto retryUnscaled = [&](const std::shared_ptr<tft::RigidTransform3D>& seed, double radius) {
        auto fallback = estimate(seed, radius, false);
        lastAttempted = seed;
        if (!acceptsPose(fallback) ||
            (acceptsPose(attempt) && fallback.inlierCount <= attempt.inlierCount)) return false;
        attempt = std::move(fallback);
        estimatedPose = seed;
        return true;
    };
    if (attempt.inlierCount < settings_.mapping.keyframeMinimumInliers || !acceptsPose(attempt)) {
        retryUnscaled(estimatedPose, window);
    }
    if (!acceptsPose(attempt)) {
        if (!retryUnscaled(estimatedPose, 2.0 * window) && estimatedPose != inertialPose) {
            retryUnscaled(inertialPose, 2.0 * window);
        }
    }
    const auto acceptRecovery = [&](std::optional<MapPoseRecovery> recovered) {
        if (!recovered) return false;
        auto candidate = refine(std::move(recovered->inliers), *recovered->mapToCamera, false);
        if (!acceptsPose(candidate)) return false;
        attempt = std::move(candidate);
        estimatedPose = referenceCameraToWorld_ * recovered->mapToCamera->inverse();
        recoveredWithoutProjection = true;
        return true;
    };
    const auto minimumRecoveryInliers = std::max(settings_.tracking.minimumPoseInliers,
                                                  settings_.tracking.minimumMatchesBeforeLost);
    if (!acceptsPose(attempt) && acceptRecovery(recoverMapPoseByOpticalFlow(trackingSnapshot, *frame,
        lastTrackedImage_, lastTrackedLandmarks_, estimatedPose->mSource, minimumRecoveryInliers))) {
        std::cout << "Recovered tracking with optical flow and " << attempt.inlierCount
                  << " landmark inliers." << std::endl;
    }
    if (!acceptsPose(attempt) && consecutiveTrackingMisses_ > 0) {
        constexpr std::size_t recoveryKeyframes = 8;
        std::vector<MapPointId> candidates;
        {
            std::lock_guard lock(map_->mMutex);
            for (const auto& [id, keyframe] : map_->mKeyFrames | std::views::reverse | std::views::take(recoveryKeyframes)) {
                candidates.insert(candidates.end(), keyframe.mObservedPoints.begin(), keyframe.mObservedPoints.end());
            }
        }
        std::ranges::sort(candidates);
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        const auto recover = [&](std::span<const MapPointId> landmarks) {
            if (!acceptRecovery(recoverMapPose(trackingSnapshot, *frame, landmarks, estimatedPose->mSource,
                settings_.tracking.matchHammingDistance, minimumRecoveryInliers))) return false;
            std::cout << "Recovered tracking from " << attempt.inlierCount << " landmark inliers." << std::endl;
            return true;
        };
        if (!recover(candidates) && consecutiveTrackingMisses_ >= 2 && candidates.size() < trackingSnapshot.mapPoints.size()) {
            candidates.clear();
            candidates.reserve(trackingSnapshot.mapPoints.size());
            for (const auto& [id, point] : trackingSnapshot.mapPoints) candidates.push_back(id);
            recover(candidates);
        }
    }
    if (lastAttempted != estimatedPose) transformer_->registerTransform(estimatedPose);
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
        lastTrackedImage_ = frame->mImage;
        lastTrackedLandmarks_.clear();
        lastTrackedLandmarks_.reserve(inlierCount);
        for (std::size_t j = 0; j < matches.size(); ++j) {
            if (inliers[j]) {
                const auto& [id, feature, projectedFeature] = matches[j];
                trackingSnapshot.newObservations.insert_or_assign(id, Observation{feature->getDescriptor(), acceptedCameraCenter});
                lastTrackedLandmarks_.emplace_back(id, Eigen::Vector2d(feature->getImgX(), feature->getImgY()));
            }
        }
        const auto mapToWorld = transformer_->findTransform(trackingSnapshot.frame, "world");

        map_->applyTrackingSnapshot(trackingSnapshot, frame->mTimestamp);
        const bool insertAfterPose = gravityInMap_ || (waitingForMetricInitialization() &&
            settings_.imu.bundleAdjustment && imuSynchronizer_.noise());
        if (!insertAfterPose && map_->decideNewKeyframe(inlierCount, framesSinceLastKeyframe_, localMappingIdle_)) {
            addTrackingKeyFrame(frame, matches, inliers, std::nullopt);
        }

        auto cameratoworld = mapToWorld * frame->mMapToCamera->inverse();
        transformer_->registerTransform(cameratoworld);
        if (recoveredWithoutProjection) motionModel_.clear();
        motionModel_.addPose(cameratoworld, data.imageData->mTimestamp);
        gyroPredictor_.startFromVisualPose();
        predictedPath_.push_back({data.imageData->mTimestamp,
            cameratoworld->mRotation, cameratoworld->mTranslation});
        if (waitingForMetricInitialization()) {
            if (const auto initialization = imuInitializer_.addPose(frame->mTimestamp, *cameratoworld, *cameraToIMU_)) {
                applyImuInitialization(*initialization);
                cameratoworld = transformer_->findTransform(cameratoworld->mSource, "world");
                frame->mMapToCamera = cameratoworld->inverse() * referenceCameraToWorld_;
            }
        }

        const auto mappingIdle = localMappingIdle_.load();
        const bool startImuChain = gravityInMap_ && !lastInertialKeyFrame_;
        const bool imuKeyFrameDue = lastInertialKeyFrameTime_ &&
            frame->mTimestamp - *lastInertialKeyFrameTime_ >= imuKeyFramePeriod &&
            inlierCount >= settings_.mapping.keyframeMinimumInliers &&
            (mappingIdle || framesSinceLastKeyframe_ >= settings_.mapping.keyframeMinimumFrameGapWhenBusy);
        if (insertAfterPose &&
            (startImuChain || imuKeyFrameDue || map_->decideNewKeyframe(inlierCount, framesSinceLastKeyframe_, mappingIdle))) {
            addTrackingKeyFrame(frame, matches, inliers, inertialPrediction);
        }

        plotter_->updateFrustum(data.imageData, cameratoworld);
        plotter_->addPredictedCameraPosition(cameratoworld->mTranslation);
    } else {
        map_->setTrackedPoints(frame->mTimestamp);
    }

    framesSinceLastKeyframe_++;
    if (inlierCount < settings_.tracking.minimumPoseInliers) {
        ++consecutiveTrackingMisses_;
    } else {
        consecutiveTrackingMisses_ = 0;
    }
    if (matches.size() < settings_.tracking.minimumMatchesBeforeLost &&
        consecutiveTrackingMisses_ >= settings_.tracking.consecutiveMissesBeforeLost) {
        std::cout << "Lost tracking!" << std::endl;
        state_ = TrackingState::LOST;
    }
    return matches.size();
}

void SchlamSystem::appendImuHistory(std::span<const ImuSample> samples) {
    if (samples.empty() || (!imuHistory_.empty() && imuHistory_.back().timestamp != samples.front().timestamp)) {
        imuHistory_.clear();
    }
    if (samples.empty()) return;
    const auto first = imuHistory_.empty() ? samples.begin() : samples.begin() + 1;
    imuHistory_.insert(imuHistory_.end(), first, samples.end());
    const auto oldest = imuHistory_.back().timestamp - imuHistoryDuration;
    imuHistory_.erase(imuHistory_.begin(), std::ranges::lower_bound(imuHistory_, oldest, {}, &ImuSample::timestamp));
}

std::span<const ImuSample> SchlamSystem::imuInterval(utils::TTimestamp start, utils::TTimestamp end) const {
    if (end <= start || end - start > maximumImuLinkDuration || imuHistory_.empty()) return {};
    const auto first = std::ranges::lower_bound(imuHistory_, start, {}, &ImuSample::timestamp);
    if (first == imuHistory_.end() || first->timestamp != start) return {};
    const auto last = std::ranges::lower_bound(first, imuHistory_.end(), end, {}, &ImuSample::timestamp);
    if (last == imuHistory_.end() || last->timestamp != end) return {};
    return {first, last + 1};
}

std::optional<SchlamSystem::InertialPrediction> SchlamSystem::predictWithImu(utils::TTimestamp timestamp) {
    if (!lastInertialKeyFrame_) return std::nullopt;
    const auto& accepted = predictedPath_.back();
    const auto samples = imuInterval(accepted.timestamp, timestamp);
    if (samples.empty()) return std::nullopt;
    const auto& gravity = *gravityInMap_;
    const Eigen::Matrix3d worldToMap = referenceCameraToWorld_->mRotation.transpose();
    const Eigen::Matrix3d bodyToMap = worldToMap * accepted.rotation * cameraToIMU_->mRotation.transpose();
    const ImuBodyPose body{Eigen::Quaterniond(bodyToMap).normalized(),
        worldToMap * (accepted.position - referenceCameraToWorld_->mTranslation) -
        bodyToMap * cameraToIMU_->mTranslation};
    const auto propagate = [&](const InertialKeyFrameEstimate& anchor) -> std::optional<InertialPrediction> {
        Eigen::Vector3d velocity = anchor.state.velocity;
        if (anchor.timestamp != accepted.timestamp) {
            const auto prior = imuInterval(anchor.timestamp, accepted.timestamp);
            if (prior.empty()) return std::nullopt;
            const auto delta = integrateImuMotion(prior, anchor.state.bias);
            const auto keyFrameBody = imuPoseInMap(*anchor.mapToCamera, *cameraToIMU_);
            velocity += gravity * delta.seconds + keyFrameBody.rotation * delta.velocity;
        }
        // Use the last visual pose as the start of the short prediction. A
        // delayed mapper update supplies velocity and bias without moving it.
        const auto delta = integrateImuMotion(samples, anchor.state.bias);
        const auto bodyRotation = (body.rotation * delta.rotation).normalized();
        const double dt = delta.seconds;
        const Eigen::Vector3d center = body.position + velocity * dt + gravity * (0.5 * dt * dt) +
            body.rotation * delta.position + bodyRotation * cameraToIMU_->mTranslation;
        const Eigen::Matrix3d orientation = bodyRotation.toRotationMatrix() * cameraToIMU_->mRotation;
        const InertialState state{velocity + gravity * dt + body.rotation * delta.velocity, anchor.state.bias};
        const auto cameraToMap = std::make_shared<tft::RigidTransform3D>(
            anchor.mapToCamera->mTarget, map_->mFrame, orientation, center);
        return InertialPrediction{referenceCameraToWorld_ * cameraToMap, state};
    };
    if (const auto optimized = map_->getLatestOptimizedInertialKeyFrame()) {
        gyroPredictor_.setBias(optimized->state.bias.gyro);
        if (auto prediction = propagate(*optimized)) return prediction;
    }
    if (const auto recent = map_->getInertialKeyFrame(*lastInertialKeyFrame_)) return propagate(*recent);
    return std::nullopt;
}

void SchlamSystem::addTrackingKeyFrame(const std::shared_ptr<Frame>& frame, const std::vector<MapPointMatch>& matches,
                                      const std::vector<bool>& inliers,
                                      const std::optional<InertialPrediction>& prediction) {
    std::optional<KeyFrameInertialData> inertial;
    if (gravityInMap_) {
        inertial.emplace();
        inertial->state.bias = {imuInitialization_->gyroscopeBias, imuInitialization_->accelerometerBias};
        if (!lastInertialKeyFrame_) {
            inertial->state.velocity = referenceCameraToWorld_->mRotation.transpose() * imuInitialization_->velocity;
        } else if (prediction) {
            inertial->state = prediction->state;
        } else {
            // Restart propagation from visual velocity when the raw stream has a gap.
            if (const auto optimized = map_->getLatestOptimizedInertialKeyFrame()) {
                inertial->state.bias = optimized->state.bias;
            }
            const auto bodyCenter = [this](const PredictedPose& camera) -> Eigen::Vector3d {
                return camera.position - camera.rotation * cameraToIMU_->mRotation.transpose() * cameraToIMU_->mTranslation;
            };
            const auto& current = predictedPath_.back();
            const auto& previous = predictedPath_[predictedPath_.size() - 2];
            const auto dt = std::chrono::duration<double>(current.timestamp - previous.timestamp).count();
            inertial->state.velocity = referenceCameraToWorld_->mRotation.transpose() *
                (bodyCenter(current) - bodyCenter(previous)) / dt;
        }
        if (lastInertialKeyFrame_) {
            const auto samples = imuInterval(*lastInertialKeyFrameTime_, frame->mTimestamp);
            if (!samples.empty()) {
                inertial->incoming = ImuKeyFrameLink{*lastInertialKeyFrame_, {samples.begin(), samples.end()}};
            }
        }
    }

    framesSinceLastKeyframe_ = 0;
    const auto frameId = map_->addKeyFrame(frame, matches, inliers, std::move(inertial));
    if (gravityInMap_) {
        lastInertialKeyFrame_ = frameId;
        lastInertialKeyFrameTime_ = frame->mTimestamp;
    }
    if (!localMappingIdle_) optimizer_->stopCovisibility();
    localMappingQueue_.push_back(frameId);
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
    if (settings_.imu.bundleAdjustment && imuSynchronizer_.noise()) {
        gravityInMap_ = referenceCameraToWorld_->mRotation.transpose() * initialization.gravity;
        map_->setInertialCalibration({*cameraToIMU_, *gravityInMap_, *imuSynchronizer_.noise(),
                                      settings_.imu.localKeyframes});
    }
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

        KeyFrameId optimizationFrame = frameId;
        {
            std::lock_guard lock(map_->mMutex);
            if (!map_->mInertialCalibration) optimizationFrame = map_->mKeyFrames.rbegin()->first;
        }
        optimizer_->optimizeCovisibilityGraph(map_.get(), optimizationFrame,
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
    std::unique_lock mapLock(map_->mMutex);
    const auto neighbors = getCovisibilityNeighbors(map_.get(), frameId, numNeighbors, numShared);
    auto& frame = map_->mKeyFrames.at(frameId);
    std::vector<KeyFrame*> neighborFrames;
    for (const auto& [neighborId, shared] : neighbors) neighborFrames.push_back(&map_->mKeyFrames.at(neighborId));
    mapLock.unlock();

    if (neighbors.size() < numNeighbors) {
        std::cout << "[WARN]: Could not find " << numNeighbors << " neighbors in covisibility graph! Only found "
        << neighbors.size() << "." << std::endl;
    }

    for (auto* neighbor : neighborFrames) {
        auto& neighborFrame = *neighbor;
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
                    {
                        std::lock_guard lock(map_->mMutex);
                        map_->mPoints.at(pointId).addTriangulationObservation(matches[1][i]->getDescriptor());
                    }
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
    result.predictedPath = predictedPath_;
    if (map_) {
        const auto snapshot = map_->getSnapshot();
        result.inertialOptimizations = map_->inertialOptimizationCount();
        const auto mapToWorld = transformer_->findTransform(map_->mFrame, "world");
        if (result.inertialOptimizations > 0) {
            applyKeyFrameCorrections(snapshot.keyFrames, *mapToWorld, result.predictedPath);
        }
        result.mapPoints.reserve(snapshot.points.size());
        for (const auto& point : snapshot.points) {
            result.mapPoints.push_back(mapToWorld->apply(point));
        }
    }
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
