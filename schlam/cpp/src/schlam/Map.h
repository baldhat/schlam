//
// Created by baldhat on 10/11/26.
//

#ifndef SCHLAM_MAP_H
#define SCHLAM_MAP_H

#include "MapTypes.h"
#include "config/Config.hpp"

#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <map>

#include <Eigen/Core>
#include <opencv2/core/core.hpp>

#include "KeyPoint.h"
#include "MapPoint.hpp"
#include "tft/rigid_transform_3d.hpp"
#include "utils.hpp"

struct MapPointMatch;
class Frame;
class KeyFrame;


struct KeyFrameSnapshot {
    KeyFrameId id;
    Eigen::Matrix3d intrinsics;
    cv::Mat imageData;
    tft::RigidTransform3D mapToCamera;
};

struct MapSnapshot {
    std::vector<Eigen::Vector3d> points;
    std::vector<KeyFrameSnapshot> keyFrames;
};

struct MapGeometrySnapshot {
    struct Point {
        Eigen::Vector3d position;
        bool tracked;
    };

    struct KeyFramePose {
        utils::TTimestamp timestamp;
        std::shared_ptr<const tft::RigidTransform3D> mapToCamera;
    };

    std::vector<Point> points;
    std::vector<KeyFramePose> keyFrames;
    std::optional<std::uint64_t> revision;
    std::optional<utils::TTimestamp> trackingTimestamp;
};

struct Observation {
    DescriptorPtr descriptor;
    Eigen::Vector3d acceptedCameraCenter;
};

struct TrackingSnapshot {
    std::map<MapPointId, TrackingMapPoint> mapPoints;
    std::map<MapPointId, Observation> newObservations;
    std::map<MapPointId, std::uint64_t> visibleInTracking;
    std::string frame;
};

struct MapCounts {
    std::size_t points{0};
    std::size_t trackedPoints{0};
    std::size_t keyFrames{0};
};

class Map {
public:
    Map(const std::string& frameName, schlam::config::Mapping mapping = {},
        schlam::config::MapPoints mapPoints = {});
    std::vector<MapPointId> addMapPoints(const std::vector<Eigen::Vector3d>& points3d,
        const std::vector<std::shared_ptr<KeyPoint>>& keyPoints, const KeyFrameId creatorId);
    MapPointId addMapPoint(const Eigen::Vector3d& point, const std::shared_ptr<KeyPoint>& keyPoint, const KeyFrameId creatorId);

    KeyFrameId addKeyFrame(const std::shared_ptr<Frame>& frame,
        const std::vector<MapPointMatch> matches,
        const std::vector<bool> inliers);
    KeyFrameId addKeyFrame(const std::shared_ptr<Frame>& frame);

    MapSnapshot getSnapshot() const;
    bool tryGetGeometrySnapshot(MapGeometrySnapshot& snapshot) const;
    TrackingSnapshot getTrackingSnapshot() const;
    MapCounts getCounts() const;
    void scaleGeometry(double scale);
    void updateMapPointPosition(MapPointId pointId, const Eigen::Vector3d& position);
    void updateKeyFramePose(KeyFrameId keyFrameId, const tft::RigidTransform3D& mapToCamera);
    void applyTrackingSnapshot(const TrackingSnapshot& snapshot,
                               std::optional<utils::TTimestamp> timestamp = std::nullopt);
    void setTrackedPoints(const utils::TTimestamp& timestamp, std::span<const MapPointId> points = {});
    void addObservation(KeyFrameId keyFrameId, std::size_t featureIndex, MapPointId pointId);
    bool removePoint(MapPointId pointId);

    bool decideNewKeyframe(const std::uint32_t numInliers, const std::uint32_t framesSinceLastKeyframe, const bool localMappingIdle);
    void cullMapPoints();

    std::string mFrame;
    std::map<MapPointId, MapPoint> mPoints;
    std::map<KeyFrameId, KeyFrame> mKeyFrames;

    MapPointId nextMapPointId{0};
    KeyFrameId nextKeyFrameId{0};

private:
    // Called with mMutex held. A new generation clears the flags without walking the map.
    void beginTrackingFrame(const utils::TTimestamp& timestamp);
    void markTracked(MapPoint& point);

    schlam::config::Mapping mMappingSettings;
    schlam::config::MapPoints mMapPointSettings;
    mutable std::mutex mMutex;
    std::uint64_t mGeometryRevision{0};
    std::uint64_t mTrackingGeneration{0};
    std::size_t mTrackedPointCount{0};
    std::optional<utils::TTimestamp> mTrackingTimestamp;
};


#endif //SCHLAM_MAP_H
