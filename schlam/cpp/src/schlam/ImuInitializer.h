#pragma once

#include "ImuIntegration.h"

#include <deque>

namespace tft { class RigidTransform3D; }

struct ImuInitialization {
    utils::TTimestamp timestamp;
    double scale;  // Meters per unit in the initial visual map.
    Eigen::Vector3d gravity;  // World axes.
    Eigen::Vector3d velocity;  // Latest IMU velocity, in world coordinates after initialization.
    // Both biases are in the IMU sensor axes.
    Eigen::Vector3d gyroscopeBias;
    Eigen::Vector3d accelerometerBias;
};

class ImuInitializer {
public:
    void addInterval(std::span<const ImuSample> samples);
    std::optional<ImuInitialization> addPose(utils::TTimestamp timestamp,
                                            const tft::RigidTransform3D& cameraToWorld,
                                            const tft::RigidTransform3D& cameraToImu);
    void clear();

private:
    struct Pose {
        utils::TTimestamp timestamp;
        Eigen::Vector3d cameraCenter;
        Eigen::Matrix3d bodyToWorld;
        Eigen::Vector3d cameraToBodyOffset;  // In world axes, in meters.
        std::vector<ImuSample> fromPrevious;
    };

    std::optional<ImuInitialization> solve() const;

    std::deque<Pose> poses_;
    std::vector<ImuSample> pending_;
};
