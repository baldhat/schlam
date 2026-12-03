//
// Created by baldhat on 10/12/26.
//

#ifndef SCHLAM_KEYFRAME_H
#define SCHLAM_KEYFRAME_H
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "Frame.h"
#include "ImuPreintegration.h"
#include "feature_detection/orb/OrbDescriptor.h"
#include "tft/rigid_transform_3d.hpp"


struct ImuKeyFrameLink {
    KeyFrameId previous;
    std::vector<ImuSample> samples;
};

struct KeyFrameInertialData {
    InertialState state;
    std::optional<ImuKeyFrameLink> incoming;
};

class KeyFrame {
public:
    KeyFrame(
      const KeyFrameId id,
      const Frame& frame, std::optional<KeyFrameInertialData> inertial = std::nullopt);

    std::vector<std::shared_ptr<KeyPoint>> getUnmatchedFeatures() const;
    const std::vector<OrbDescriptor::Words>& packedOrbDescriptors() const { return mOrbDescriptors; }

    const KeyFrameId mId;
    const utils::TTimestamp mTimestamp;
    const Eigen::Matrix3d mIntrinsics;
    std::shared_ptr<QuadTreeNode> mKeypointTree;
    const std::vector<std::shared_ptr<KeyPoint>> mKeyPoints;
    std::vector<MapPointId> mObservedPoints;
    std::vector<std::optional<MapPointId>> mObservedPointByFeature;
    std::unordered_map<KeyFrameId, std::uint32_t> mSharedPointCount;
    std::shared_ptr<tft::RigidTransform3D> mMapToCamera;
    std::optional<KeyFrameInertialData> mInertial;
    cv::Mat mImageData;

private:
    // Keyframes are created after feature extraction, when their descriptors are complete.
    std::vector<OrbDescriptor::Words> mOrbDescriptors;
};


#endif //SCHLAM_KEYFRAME_H
