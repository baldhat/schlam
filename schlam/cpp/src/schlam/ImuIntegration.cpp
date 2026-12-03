#include "ImuIntegration.h"

#include "data/DatasetInterface.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

double seconds(utils::TTimestamp end, utils::TTimestamp start) {
    return std::chrono::duration<double>(end - start).count();
}

ImuSample sampleFrom(const IMUData& sample) {
    return {sample.mTimestamp, sample.mRotationalVelocity, sample.mAcceleration};
}

bool finite(const ImuSample& sample) {
    return sample.angularVelocity.allFinite() && sample.specificForce.allFinite();
}

}  // namespace

bool ImuNoise::valid() const {
    const auto positive = [](double value) { return std::isfinite(value) && value > 0.0; };
    return positive(gyroDensity) && positive(accelerometerDensity) &&
           positive(gyroRandomWalk) && positive(accelerometerRandomWalk);
}

ImuSynchronizer::ImuSynchronizer(double maximumGapMs) : maximumGapSeconds_(maximumGapMs / 1000.0) {
    if (!std::isfinite(maximumGapMs) || maximumGapMs <= 0.0) {
        throw std::invalid_argument("imu.maximumSampleGapMs must be positive and finite");
    }
}

std::vector<ImuSample> ImuSynchronizer::advanceTo(DatasetInterface& dataset, utils::TTimestamp timestamp) {
    const auto readNext = [&] {
        after_ = dataset.getNextIMUData();
        eof_ = !after_ && !dataset.isImuLive();
        if (after_ && !noise_) {
            const ImuNoise calibration{after_->mGyroscopeNoiseDensity, after_->mAccelerometerNoiseDensity,
                                       after_->mGyroscopeRandomWalk, after_->mAccelerometerRandomWalk};
            if (calibration.valid()) noise_ = calibration;
        }
    };
    if (!after_ && !eof_) readNext();

    std::vector<ImuSample> interval;
    if (previousBoundary_ && previousBoundary_->timestamp < timestamp) {
        interval.push_back(*previousBoundary_);
    }
    bool chronological = true;
    while (after_ && after_->mTimestamp <= timestamp) {
        auto current = std::move(after_);
        const auto time = current->mTimestamp;
        if (before_ && time <= before_->mTimestamp) {
            chronological = false;
        } else {
            before_ = std::move(current);
            if (!interval.empty() && time > interval.front().timestamp && time < timestamp) {
                interval.push_back(sampleFrom(*before_));
            }
        }
        if (time == timestamp && chronological) break;
        readNext();
    }

    previousBoundary_.reset();
    if (before_ && before_->mTimestamp == timestamp) {
        previousBoundary_ = sampleFrom(*before_);
    } else if (before_ && after_ && before_->mTimestamp < timestamp && after_->mTimestamp > timestamp) {
        const auto duration = seconds(after_->mTimestamp, before_->mTimestamp);
        if (duration <= maximumGapSeconds_) {
            const auto weight = seconds(timestamp, before_->mTimestamp) / duration;
            previousBoundary_ = ImuSample{
                timestamp,
                (1.0 - weight) * before_->mRotationalVelocity + weight * after_->mRotationalVelocity,
                (1.0 - weight) * before_->mAcceleration + weight * after_->mAcceleration};
        }
    }

    if (previousBoundary_ && !finite(*previousBoundary_)) previousBoundary_.reset();
    if (!chronological || interval.empty() || !previousBoundary_) return {};
    interval.push_back(*previousBoundary_);
    for (std::size_t i = 1; i < interval.size(); ++i) {
        const auto duration = seconds(interval[i].timestamp, interval[i - 1].timestamp);
        if (!finite(interval[i]) || duration <= 0.0 || duration > maximumGapSeconds_) return {};
    }
    return interval;
}

Eigen::Quaterniond rotationIncrement(const Eigen::Vector3d& radians) {
    const auto angle = radians.norm();
    return angle > 0.0 ? Eigen::Quaterniond(Eigen::AngleAxisd(angle, radians / angle))
                       : Eigen::Quaterniond::Identity();
}

Eigen::Quaterniond integrateGyro(std::span<const ImuSample> samples, const Eigen::Vector3d& bias) {
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    for (std::size_t i = 1; i < samples.size(); ++i) {
        const auto& left = samples[i - 1];
        const auto& right = samples[i];
        const auto dt = seconds(right.timestamp, left.timestamp);
        rotation *= rotationIncrement((0.5 * (left.angularVelocity + right.angularVelocity) - bias) * dt);
    }
    return rotation.normalized();
}

void GyroRotationPredictor::addInterval(std::span<const ImuSample> samples) {
    if (samples.empty()) {
        valid_ = false;
        stationarySamples_.clear();
        return;
    }
    if (valid_) rotation_ = (rotation_ * integrateGyro(samples, bias_)).normalized();
    if (!biasEstimated_) findStationaryBias(samples);
}

void GyroRotationPredictor::startFromVisualPose() {
    rotation_ = Eigen::Quaterniond::Identity();
    valid_ = true;
}

void GyroRotationPredictor::setBias(const Eigen::Vector3d& bias) {
    bias_ = bias;
    biasEstimated_ = true;
    stationarySamples_.clear();
}

std::optional<Eigen::Matrix3d> GyroRotationPredictor::rotation() const {
    if (!valid_) return std::nullopt;
    return rotation_.toRotationMatrix();
}

void GyroRotationPredictor::findStationaryBias(std::span<const ImuSample> samples) {
    const auto stationary = [](const ImuSample& sample) {
        return sample.angularVelocity.norm() < 0.06 && std::abs(sample.specificForce.norm() - 9.81) < 0.25;
    };
    for (const auto& sample : samples) {
        if (!stationary(sample)) {
            stationarySamples_.clear();
            continue;
        }
        if (!stationarySamples_.empty() && stationarySamples_.back().timestamp == sample.timestamp) continue;
        stationarySamples_.push_back(sample);
        if (seconds(sample.timestamp, stationarySamples_.front().timestamp) < 0.5) continue;

        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for (const auto& value : stationarySamples_) mean += value.angularVelocity;
        mean /= static_cast<double>(stationarySamples_.size());
        const auto& force = stationarySamples_.front().specificForce;
        if (std::ranges::all_of(stationarySamples_, [&](const ImuSample& value) {
                return (value.angularVelocity - mean).norm() < 0.015 &&
                       (value.specificForce - force).norm() < 0.2;
            })) {
            setBias(mean);
            return;
        }
        stationarySamples_.clear();
    }
}
