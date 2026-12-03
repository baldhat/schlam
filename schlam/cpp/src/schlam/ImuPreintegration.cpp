#include "ImuPreintegration.h"

#include <Eigen/Cholesky>

namespace {

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d matrix;
    matrix << 0, -v.z(), v.y(),
              v.z(), 0, -v.x(),
              -v.y(), v.x(), 0;
    return matrix;
}

Eigen::Matrix3d rightJacobian(const Eigen::Vector3d& angle) {
    const Eigen::Matrix3d cross = skew(angle);
    const auto theta = angle.norm();
    if (theta < 1e-4) return Eigen::Matrix3d::Identity() - 0.5 * cross + cross * cross / 6.0;
    return Eigen::Matrix3d::Identity() - ((1.0 - std::cos(theta)) / (theta * theta)) * cross +
        ((theta - std::sin(theta)) / (theta * theta * theta)) * cross * cross;
}

struct ImuStep {
    double dt;
    Eigen::Vector3d angle;
    Eigen::Quaterniond rotation;
    Eigen::Quaterniond halfRotation;
    Eigen::Matrix3d midpoint;
    Eigen::Vector3d force;
};

ImuStep midpointStep(const ImuSample& first, const ImuSample& last, const ImuBias& bias, const ImuDelta& delta) {
    const auto dt = std::chrono::duration<double>(last.timestamp - first.timestamp).count();
    const Eigen::Vector3d angle = (0.5 * (first.angularVelocity + last.angularVelocity) - bias.gyro) * dt;
    const auto half = rotationIncrement(0.5 * angle);
    return {dt, angle, rotationIncrement(angle), half, (delta.rotation * half).toRotationMatrix(),
            0.5 * (first.specificForce + last.specificForce) - bias.accelerometer};
}

void accumulate(ImuDelta& delta, const ImuStep& step) {
    const Eigen::Vector3d acceleration = step.midpoint * step.force;
    delta.position += delta.velocity * step.dt + 0.5 * acceleration * step.dt * step.dt;
    delta.velocity += acceleration * step.dt;
    delta.rotation = (delta.rotation * step.rotation).normalized();
    delta.seconds += step.dt;
}

}  // namespace

ImuBodyPose imuPoseInMap(const Eigen::Quaterniond& mapToCameraRotation,
                       const Eigen::Vector3d& mapToCameraTranslation,
                       const tft::RigidTransform3D& cameraToImu) {
    const Eigen::Quaterniond cameraToMap = mapToCameraRotation.conjugate();
    const Eigen::Quaterniond imuToMap = (cameraToMap * Eigen::Quaterniond(cameraToImu.mRotation).conjugate()).normalized();
    return {imuToMap, -(cameraToMap * mapToCameraTranslation) - imuToMap * cameraToImu.mTranslation};
}

ImuBodyPose imuPoseInMap(const tft::RigidTransform3D& pose, const tft::RigidTransform3D& cameraToImu) {
    return imuPoseInMap(Eigen::Quaterniond(pose.mRotation), pose.mTranslation, cameraToImu);
}

ImuDelta integrateImuMotion(std::span<const ImuSample> samples, const ImuBias& bias) {
    ImuDelta result;
    for (std::size_t i = 1; i < samples.size(); ++i) {
        accumulate(result, midpointStep(samples[i - 1], samples[i], bias, result));
    }
    return result;
}

std::optional<ImuPreintegration> preintegrateImu(std::span<const ImuSample> samples,
                                               const ImuBias& bias, const ImuNoise& noise) {
    if (samples.size() < 2 || !noise.valid()) return std::nullopt;
    ImuPreintegration result{.delta = {}, .bias = bias, .biasJacobian = Eigen::Matrix<double, 9, 6>::Zero(),
                             .information = ImuMatrix::Zero()};
    ImuMatrix covariance = ImuMatrix::Zero();
    const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();

    for (std::size_t i = 1; i < samples.size(); ++i) {
        const auto step = midpointStep(samples[i - 1], samples[i], bias, result.delta);
        const double dt = step.dt;
        if (dt <= 0.0 || !step.angle.allFinite() || !step.force.allFinite()) return std::nullopt;
        ImuMatrix transition = ImuMatrix::Identity();
        const Eigen::Matrix3d forceDerivative = -step.midpoint * skew(step.force);
        transition.block<3, 3>(0, 0) = step.rotation.conjugate().toRotationMatrix();
        transition.block<3, 3>(0, 9) = -rightJacobian(step.angle) * dt;
        transition.block<3, 3>(3, 0) = dt * forceDerivative * step.halfRotation.conjugate().toRotationMatrix();
        transition.block<3, 3>(3, 9) = -0.5 * dt * dt * forceDerivative * rightJacobian(step.angle * 0.5);
        transition.block<3, 3>(3, 12) = -dt * step.midpoint;
        transition.block<3, 3>(6, 0) = 0.5 * dt * transition.block<3, 3>(3, 0);
        transition.block<3, 3>(6, 3) = dt * identity;
        transition.block<3, 3>(6, 9) = 0.5 * dt * transition.block<3, 3>(3, 9);
        transition.block<3, 3>(6, 12) = 0.5 * dt * transition.block<3, 3>(3, 12);

        Eigen::Matrix<double, 15, 6> sampleNoise = Eigen::Matrix<double, 15, 6>::Zero();
        sampleNoise.topRows<9>() = transition.topRightCorner<9, 6>();
        sampleNoise.leftCols<3>() *= noise.gyroDensity / std::sqrt(dt);
        sampleNoise.rightCols<3>() *= noise.accelerometerDensity / std::sqrt(dt);
        covariance = (transition * covariance * transition.transpose() + sampleNoise * sampleNoise.transpose()).eval();
        covariance.diagonal().segment<3>(9).array() += noise.gyroRandomWalk * noise.gyroRandomWalk * dt;
        covariance.diagonal().segment<3>(12).array() += noise.accelerometerRandomWalk * noise.accelerometerRandomWalk * dt;
        result.biasJacobian = (transition.topLeftCorner<9, 9>() * result.biasJacobian +
                               transition.topRightCorner<9, 6>()).eval();
        accumulate(result.delta, step);
    }

    // The discrete position and velocity noise are correlated even over a single sample.
    covariance.diagonal().array() += 1e-12;
    if (!covariance.allFinite()) return std::nullopt;
    const Eigen::LLT<ImuMatrix> factor(covariance);
    if (factor.info() != Eigen::Success) return std::nullopt;
    result.information = factor.solve(ImuMatrix::Identity());
    result.information = (0.5 * (result.information + result.information.transpose())).eval();
    return result;
}

ImuVector ImuPreintegration::residual(const ImuBodyPose& fromPose, const InertialState& from,
                                     const ImuBodyPose& toPose, const InertialState& to,
                                     const Eigen::Vector3d& gravity) const {
    Eigen::Matrix<double, 6, 1> biasChange;
    biasChange << from.bias.gyro - bias.gyro, from.bias.accelerometer - bias.accelerometer;
    const Eigen::Matrix<double, 9, 1> correction = biasJacobian * biasChange;
    const auto correctedRotation = delta.rotation * rotationIncrement(correction.head<3>());
    const auto mapToFrom = fromPose.rotation.conjugate();
    const Eigen::AngleAxisd rotationError(correctedRotation.conjugate() * mapToFrom * toPose.rotation);
    const double dt = delta.seconds;
    ImuVector error;
    error << rotationError.axis() * rotationError.angle(),
             mapToFrom * (to.velocity - from.velocity - gravity * dt) - delta.velocity - correction.segment<3>(3),
             mapToFrom * (toPose.position - fromPose.position - from.velocity * dt - 0.5 * gravity * dt * dt) -
                        delta.position - correction.tail<3>(),
             to.bias.gyro - from.bias.gyro,
             to.bias.accelerometer - from.bias.accelerometer;
    return error;
}
