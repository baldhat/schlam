//
// Created by baldhat on 10/11/26.
//

#include "Map.h"

#include "KeyPoint.h"
#include "Matcher.h"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <tracy/Tracy.hpp>

#include "KeyFrame.h"
#include "MapPoint.hpp"


Map::Map(const std::string& frameName, schlam::config::Mapping mapping,
         schlam::config::MapPoints mapPoints)
    : mFrame(frameName), mMappingSettings(mapping), mMapPointSettings(mapPoints) {}

std::vector<MapPointId> Map::addMapPoints(const std::vector<Eigen::Vector3d>& points3d,
        const std::vector<std::shared_ptr<KeyPoint>>& keyPoints, const KeyFrameId creatorId) {
    if (points3d.size() != keyPoints.size() ) {
        throw std::runtime_error("[Map::addMapPoints] 3D points and Keypoints need to be the same number!");
    }
    std::vector<MapPointId> pointIds;
    pointIds.reserve(points3d.size());
    for (std::size_t i = 0; i < points3d.size(); ++i) {
        pointIds.push_back(addMapPoint(points3d[i], keyPoints[i], creatorId));
    }
    return pointIds;
}
MapPointId Map::addMapPoint(const Eigen::Vector3d& point, const std::shared_ptr<KeyPoint>& keyPoint, const KeyFrameId creatorId) {
    auto descriptor = keyPoint->getDescriptor();
    std::lock_guard guard(mMutex);
    const auto pointId = nextMapPointId;
    mPoints.insert({pointId, MapPoint(point, descriptor, pointId, creatorId, mMapPointSettings)});
    nextMapPointId++;
    ++mGeometryRevision;
    return pointId;
}

KeyFrameId Map::addKeyFrame(const std::shared_ptr<Frame>& frame,
                            const std::vector<MapPointMatch>& matches, const std::vector<bool>& inliers,
                            std::optional<KeyFrameInertialData> inertial) {
    auto keyFrameId = addKeyFrame(frame, std::move(inertial));
    for (std::size_t j = 0; j < matches.size(); ++j) {
        if (!inliers[j]) continue;

        const auto featureIndex = matches[j].feature->getIndex().value();
        addObservation(keyFrameId, featureIndex, matches[j].mapPointId);
    }
    std::cout << "[Map]: Added new keyframe with id " << keyFrameId << std::endl;
    return keyFrameId;
}

KeyFrameId Map::addKeyFrame(const std::shared_ptr<Frame>& frame, std::optional<KeyFrameInertialData> inertial) {
    std::lock_guard guard(mMutex);
    const auto keyFrameId = nextKeyFrameId;
    mKeyFrames.insert({keyFrameId, KeyFrame(keyFrameId, *frame, std::move(inertial))});
    nextKeyFrameId++;
    ++mGeometryRevision;
    return keyFrameId;
}

void Map::setInertialCalibration(InertialCalibration calibration) {
    std::lock_guard guard(mMutex);
    mInertialCalibration.emplace(std::move(calibration));
}

std::optional<InertialKeyFrameEstimate> Map::getInertialKeyFrame(KeyFrameId id) const {
    std::lock_guard guard(mMutex);
    const auto frame = mKeyFrames.find(id);
    if (frame == mKeyFrames.end() || !frame->second.mInertial) return std::nullopt;
    const auto& keyframe = frame->second;
    return InertialKeyFrameEstimate{id, keyframe.mTimestamp, keyframe.mMapToCamera, keyframe.mInertial->state};
}

std::optional<InertialKeyFrameEstimate> Map::getLatestOptimizedInertialKeyFrame() const {
    std::lock_guard guard(mMutex);
    if (!mLatestOptimizedInertialKeyFrame) return std::nullopt;
    const auto& keyframe = mKeyFrames.at(*mLatestOptimizedInertialKeyFrame);
    return InertialKeyFrameEstimate{keyframe.mId, keyframe.mTimestamp, keyframe.mMapToCamera, keyframe.mInertial->state};
}

std::size_t Map::inertialOptimizationCount() const {
    std::lock_guard guard(mMutex);
    return mInertialOptimizationCount;
}

MapSnapshot Map::getSnapshot() const {
    std::lock_guard guard(mMutex);
    MapSnapshot snapshot;
    snapshot.points.reserve(mPoints.size());
    for (const auto& [id, point] : mPoints) {
        snapshot.points.push_back(point.mPosition);
    }
    snapshot.keyFrames.reserve(mKeyFrames.size());
    for (const auto& [id, keyFrame] : mKeyFrames) {
        snapshot.keyFrames.push_back({
            id, keyFrame.mIntrinsics, keyFrame.mImageData, *keyFrame.mMapToCamera, keyFrame.mTimestamp});
    }
    return snapshot;
}

bool Map::tryGetGeometrySnapshot(MapGeometrySnapshot& snapshot) const {
    std::unique_lock lock(mMutex, std::try_to_lock);
    if (!lock.owns_lock() || snapshot.revision == mGeometryRevision) return false;

    snapshot.points.clear();
    snapshot.points.reserve(mPoints.size());
    for (const auto& [id, point] : mPoints) {
        const bool tracked = mTrackingTimestamp.has_value() && point.mLastTrackedGeneration == mTrackingGeneration;
        snapshot.points.push_back({point.mPosition, tracked});
    }
    snapshot.keyFrames.clear();
    snapshot.keyFrames.reserve(mKeyFrames.size());
    for (const auto& [id, keyFrame] : mKeyFrames) {
        snapshot.keyFrames.push_back({keyFrame.mTimestamp, keyFrame.mMapToCamera});
    }
    snapshot.revision = mGeometryRevision;
    snapshot.trackingTimestamp = mTrackingTimestamp;
    return true;
}

TrackingSnapshot Map::getTrackingSnapshot() const {
    ZoneScoped;
    std::lock_guard guard(mMutex);
    TrackingSnapshot snapshot;
    snapshot.frame = mFrame;
    for (const auto& [id, point] : mPoints) {
        auto trackingPoint = point.trackingState();
        if (!point.mObservations.empty()) {
            auto reference = point.mObservations.find(point.mCreatorId);
            if (reference == point.mObservations.end()) {
                reference = std::min_element(point.mObservations.begin(), point.mObservations.end(),
                    [](const auto& first, const auto& second) { return first.first < second.first; });
            }
            const auto& keyframe = mKeyFrames.at(reference->first);
            const auto& pose = *keyframe.mMapToCamera;
            const double distance = (pose.mRotation * point.mPosition + pose.mTranslation).norm();
            trackingPoint.mScaleReference = LandmarkScaleReference{
                distance, keyframe.mKeyPoints.at(reference->second)->getLevel()};
        }
        snapshot.mapPoints.emplace_hint(snapshot.mapPoints.end(), id, std::move(trackingPoint));
    }
    return snapshot;
}

MapCounts Map::getCounts() const {
    std::lock_guard guard(mMutex);
    return {mPoints.size(), mTrackedPointCount, mKeyFrames.size()};
}

void Map::scaleGeometry(double scale) {
    std::lock_guard guard(mMutex);
    for (auto& [id, point] : mPoints) point.mPosition *= scale;
    for (auto& [id, keyframe] : mKeyFrames) {
        const auto& pose = *keyframe.mMapToCamera;
        keyframe.mMapToCamera = std::make_shared<tft::RigidTransform3D>(
            pose.mSource, pose.mTarget, pose.mRotation, scale * pose.mTranslation);
    }
    // Viewing directions are unit rays and are invariant under a uniform scale.
    ++mGeometryRevision;
}

void Map::updateMapPointPosition(MapPointId pointId, const Eigen::Vector3d& position) {
    std::lock_guard guard(mMutex);
    mPoints.at(pointId).mPosition = position;
    ++mGeometryRevision;
}

void Map::updateKeyFramePose(KeyFrameId keyFrameId, const tft::RigidTransform3D& mapToCamera) {
    if (mapToCamera.mSource != mFrame) {
        throw std::invalid_argument("Keyframe pose must use the map coordinate frame");
    }
    std::lock_guard guard(mMutex);
    mKeyFrames.at(keyFrameId).mMapToCamera = std::make_shared<tft::RigidTransform3D>(mapToCamera);
    ++mGeometryRevision;
}

void Map::applyTrackingSnapshot(const TrackingSnapshot& snapshot, std::optional<utils::TTimestamp> timestamp) {
    ZoneScoped;
    std::lock_guard guard(mMutex);
    if (timestamp) beginTrackingFrame(*timestamp);
    for (const auto& [pointId, obs] : snapshot.newObservations) {
        const auto point = mPoints.find(pointId);
        if (point == mPoints.end()) continue;
        point->second.addInlierObservation(obs.descriptor, obs.acceptedCameraCenter);
        if (timestamp) markTracked(point->second);
    }
    for (const auto& [pointId, num] : snapshot.visibleInTracking) {
        if (mPoints.contains(pointId)) {
            mPoints.at(pointId).mVisibleInTracking = num;
        }
    }
}

void Map::setTrackedPoints(const utils::TTimestamp& timestamp, std::span<const MapPointId> points) {
    std::lock_guard guard(mMutex);
    beginTrackingFrame(timestamp);
    for (const auto pointId : points) {
        const auto point = mPoints.find(pointId);
        if (point != mPoints.end()) markTracked(point->second);
    }
}

void Map::beginTrackingFrame(const utils::TTimestamp& timestamp) {
    mTrackingTimestamp = timestamp;
    ++mTrackingGeneration;
    mTrackedPointCount = 0;
    ++mGeometryRevision;
}

void Map::markTracked(MapPoint& point) {
    if (point.mLastTrackedGeneration == mTrackingGeneration) return;
    point.mLastTrackedGeneration = mTrackingGeneration;
    ++mTrackedPointCount;
}


void Map::addObservation(KeyFrameId keyFrameId, std::size_t featureIndex, MapPointId pointId) {
    std::lock_guard guard(mMutex);
    auto& keyframe = mKeyFrames.at(keyFrameId);
    if (!mPoints.contains(pointId)) return;
    auto& point = mPoints.at(pointId);
    const auto& feature = keyframe.mKeyPoints.at(featureIndex);
    const auto& existingPoint = keyframe.mObservedPointByFeature.at(featureIndex);
    const auto existingObservation = point.mObservations.find(keyFrameId);
    if (existingPoint && *existingPoint != pointId) {
        throw std::invalid_argument("Feature is already assigned to another map point");
    }
    if (existingObservation != point.mObservations.end()) {
        if (existingObservation->second != featureIndex) {
            throw std::invalid_argument("Map point is already observed at another feature");
        }
        return;
    }

    for (const auto& [otherId, _] : point.mObservations) {
        auto& other = mKeyFrames.at(otherId);
        ++other.mSharedPointCount[keyFrameId];
        ++keyframe.mSharedPointCount[otherId];
    }
    point.mObservations.emplace(keyFrameId, featureIndex);
    // The two keyframes that establish a point seed its viewing direction.
    // Accepted tracking matches update it afterward.
    if (point.mObservations.size() <= 2) {
        const auto& pose = *keyframe.mMapToCamera;
        const Eigen::Vector3d cameraCenter = -pose.mRotation.transpose() * pose.mTranslation;
        point.addViewingObservation(cameraCenter);
    }
    keyframe.mObservedPoints.push_back(pointId);
    keyframe.mObservedPointByFeature[featureIndex] = pointId;
    feature->setObservation(pointId);
}

bool Map::removePoint(MapPointId pointId) {
    std::lock_guard guard(mMutex);
    const auto pointIt = mPoints.find(pointId);
    if (pointIt == mPoints.end()) return false;

    const auto& observations = pointIt->second.mObservations;
    const auto decrement = [](auto& counts, KeyFrameId otherId) {
        const auto it = counts.find(otherId);
        if (it == counts.end()) return;
        if (it->second <= 1) counts.erase(it);
        else --it->second;
    };
    for (auto first = observations.begin(); first != observations.end(); ++first) {
        for (auto second = std::next(first); second != observations.end(); ++second) {
            auto& firstCounts = mKeyFrames.at(first->first).mSharedPointCount;
            auto& secondCounts = mKeyFrames.at(second->first).mSharedPointCount;
            decrement(firstCounts, second->first);
            decrement(secondCounts, first->first);
        }
    }

    for (const auto& [frameId, featureIndex] : observations) {
        auto& frame = mKeyFrames.at(frameId);
        auto& observedPoint = frame.mObservedPointByFeature.at(featureIndex);
        if (observedPoint && *observedPoint == pointId) {
            observedPoint.reset();
            frame.mKeyPoints.at(featureIndex)->clearObservation();
        }
        auto& pointIds = frame.mObservedPoints;
        pointIds.erase(std::remove(pointIds.begin(), pointIds.end(), pointId), pointIds.end());
    }

    if (mTrackingTimestamp && pointIt->second.mLastTrackedGeneration == mTrackingGeneration) {
        --mTrackedPointCount;
    }
    mPoints.erase(pointIt);
    ++mGeometryRevision;
    return true;
}


bool Map::decideNewKeyframe(const std::uint32_t numInliers, const std::uint32_t framesSinceLastKeyframe, const bool localMappingIdle) {
    bool hasMinimumInliers = numInliers >= mMappingSettings.keyframeMinimumInliers;
    bool hasMinimumVisibleChange = numInliers < mMappingSettings.keyframeMaximumInliers;
    bool localMappingCanProcess = localMappingIdle || framesSinceLastKeyframe >= mMappingSettings.keyframeMinimumFrameGapWhenBusy;
    return hasMinimumInliers && hasMinimumVisibleChange && localMappingCanProcess;
}

void Map::cullMapPoints() {
    ZoneScoped;
    std::vector<MapPointId> toRemove;
    {
        std::lock_guard guard(mMutex);
        for (const auto& [id, point] : mPoints) {
            if (point.mVisibleInTracking >= mMapPointSettings.minimumVisibilityCount &&
                static_cast<double>(point.mNumInlierObservations) / static_cast<double>(point.mVisibleInTracking) < mMapPointSettings.minimumTrackingSuccessRate) {
                toRemove.push_back(id);
            }
        }
    }
    for (const auto pointId : toRemove) removePoint(pointId);
}
