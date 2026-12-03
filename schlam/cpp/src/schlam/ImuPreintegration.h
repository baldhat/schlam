#pragma once

#include "ImuIntegration.h"
#include "tft/rigid_transform_3d.hpp"

struct ImuBias {
    Eigen::Vector3d gyro = Eigen::Vector3d::Zero();
    Eigen::Vector3d accelerometer = Eigen::Vector3d::Zero();
};

struct InertialState {
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  // In map coordinates.
    ImuBias bias;  // In sensor coordinates.
};

struct ImuBodyPose {
    Eigen::Quaterniond rotation;  // Body to map.
    Eigen::Vector3d position;
};

struct ImuDelta {
    double seconds = 0.0;
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
};

using ImuVector = Eigen::Matrix<double, 15, 1>;
using ImuMatrix = Eigen::Matrix<double, 15, 15>;

struct ImuPreintegration {
    ImuDelta delta;
    ImuBias bias;
    Eigen::Matrix<double, 9, 6> biasJacobian;
    ImuMatrix information;  // Rotation, velocity, position, gyro bias, accelerometer bias.

    ImuVector residual(const ImuBodyPose& fromPose, const InertialState& from,
                       const ImuBodyPose& toPose, const InertialState& to,
                       const Eigen::Vector3d& gravity) const;
};

ImuBodyPose imuPoseInMap(const Eigen::Quaterniond& mapToCameraRotation,
                       const Eigen::Vector3d& mapToCameraTranslation,
                       const tft::RigidTransform3D& cameraToImu);
ImuBodyPose imuPoseInMap(const tft::RigidTransform3D& mapToCamera, const tft::RigidTransform3D& cameraToImu);

ImuDelta integrateImuMotion(std::span<const ImuSample> samples, const ImuBias& bias);
std::optional<ImuPreintegration> preintegrateImu(std::span<const ImuSample> samples,
                                               const ImuBias& bias, const ImuNoise& noise);
