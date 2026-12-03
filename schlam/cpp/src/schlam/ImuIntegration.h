#pragma once

#include "utils.hpp"

#include <Eigen/Geometry>

#include <memory>
#include <optional>
#include <span>
#include <vector>

class DatasetInterface;
class IMUData;

struct ImuSample {
    utils::TTimestamp timestamp;
    Eigen::Vector3d angularVelocity;
    Eigen::Vector3d specificForce;
};

struct ImuNoise {
    double gyroDensity;
    double accelerometerDensity;
    double gyroRandomWalk;
    double accelerometerRandomWalk;

    bool valid() const;
};

class ImuSynchronizer {
public:
    explicit ImuSynchronizer(double maximumGapMs);

    // Both endpoints are at image time. An empty interval indicates missing coverage.
    std::vector<ImuSample> advanceTo(DatasetInterface& dataset, utils::TTimestamp timestamp);
    const std::optional<ImuNoise>& noise() const { return noise_; }

private:
    double maximumGapSeconds_;
    bool eof_{false};
    std::shared_ptr<IMUData> before_;
    std::shared_ptr<IMUData> after_;
    std::optional<ImuSample> previousBoundary_;
    std::optional<ImuNoise> noise_;
};

class GyroRotationPredictor {
public:
    void addInterval(std::span<const ImuSample> samples);
    void startFromVisualPose();
    void setBias(const Eigen::Vector3d& bias);

    // Relative body rotation from the last accepted visual pose.
    std::optional<Eigen::Matrix3d> rotation() const;

private:
    void findStationaryBias(std::span<const ImuSample> samples);

    Eigen::Quaterniond rotation_{Eigen::Quaterniond::Identity()};
    Eigen::Vector3d bias_{Eigen::Vector3d::Zero()};
    bool valid_{false};
    bool biasEstimated_{false};
    std::vector<ImuSample> stationarySamples_;
};

Eigen::Quaterniond integrateGyro(std::span<const ImuSample> samples, const Eigen::Vector3d& bias);
Eigen::Quaterniond rotationIncrement(const Eigen::Vector3d& radians);
