#include "ImuInitializer.h"

#include "tft/rigid_transform_3d.hpp"

#include <Eigen/Cholesky>
#include <Eigen/QR>

#include <cmath>
#include <utility>

namespace {

constexpr double gravityMagnitude = 9.81;
constexpr auto poseSpacing = std::chrono::milliseconds(225);
constexpr auto minimumWindow = std::chrono::seconds(3);
constexpr auto maximumWindow = std::chrono::milliseconds(4500);
constexpr auto maximumPoseGap = std::chrono::milliseconds(600);

struct PreintegratedTranslation {
    double dt{0.0};
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
    Eigen::Matrix3d positionBiasIntegral{Eigen::Matrix3d::Zero()};
    Eigen::Matrix3d velocityBiasIntegral{Eigen::Matrix3d::Zero()};
};

PreintegratedTranslation integrateTranslation(std::span<const ImuSample> samples, const Eigen::Vector3d& gyroBias) {
    PreintegratedTranslation result;
    Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
    for (std::size_t i = 1; i < samples.size(); ++i) {
        const auto& left = samples[i - 1];
        const auto& right = samples[i];
        const auto dt = std::chrono::duration<double>(right.timestamp - left.timestamp).count();
        const Eigen::Vector3d angle = (0.5 * (left.angularVelocity + right.angularVelocity) - gyroBias) * dt;
        const Eigen::Matrix3d midpoint = (rotation * rotationIncrement(0.5 * angle)).toRotationMatrix();
        const Eigen::Vector3d force = midpoint * (0.5 * (left.specificForce + right.specificForce));
        result.position += result.velocity * dt + 0.5 * force * dt * dt;
        result.positionBiasIntegral += result.velocityBiasIntegral * dt + 0.5 * midpoint * dt * dt;
        result.velocity += force * dt;
        result.velocityBiasIntegral += midpoint * dt;
        result.dt += dt;
        rotation = (rotation * rotationIncrement(angle)).normalized();
    }
    return result;
}

Eigen::Vector3d rotationError(std::span<const ImuSample> samples, const Eigen::Vector3d& bias,
                             const Eigen::Matrix3d& measured) {
    const Eigen::AngleAxisd error(integrateGyro(samples, bias).toRotationMatrix().transpose() * measured);
    return error.axis() * error.angle();
}

}  // namespace

void ImuInitializer::clear() {
    poses_.clear();
    pending_.clear();
}

void ImuInitializer::addInterval(std::span<const ImuSample> samples) {
    if (samples.empty() || (!poses_.empty() && samples.back().timestamp - poses_.back().timestamp > maximumPoseGap)) {
        clear();
        return;
    }
    if (poses_.empty()) return;
    if (pending_.empty()) pending_.push_back(samples.front());
    pending_.insert(pending_.end(), samples.begin() + 1, samples.end());
}

std::optional<ImuInitialization> ImuInitializer::addPose(utils::TTimestamp timestamp,
                                                       const tft::RigidTransform3D& cameraToWorld,
                                                       const tft::RigidTransform3D& cameraToImu) {
    if (!poses_.empty() && timestamp - poses_.back().timestamp < poseSpacing) return std::nullopt;
    if (!poses_.empty() && (pending_.empty() || pending_.front().timestamp != poses_.back().timestamp ||
                           pending_.back().timestamp != timestamp)) {
        clear();
    }
    const Eigen::Matrix3d bodyToWorld = cameraToWorld.mRotation * cameraToImu.mRotation.transpose();
    poses_.push_back({timestamp, cameraToWorld.mTranslation, bodyToWorld,
                      -bodyToWorld * cameraToImu.mTranslation, std::exchange(pending_, {})});
    while (timestamp - poses_.front().timestamp > maximumWindow) {
        poses_.pop_front();
        poses_.front().fromPrevious.clear();
    }
    if (poses_.size() < 7 || timestamp - poses_.front().timestamp < minimumWindow) return std::nullopt;
    return solve();
}

std::optional<ImuInitialization> ImuInitializer::solve() const {
    Eigen::Vector3d gyroBias = Eigen::Vector3d::Zero();
    for (int iteration = 0; iteration < 3; ++iteration) {
        Eigen::Matrix3d normal = Eigen::Matrix3d::Zero();
        Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
        double squaredError = 0.0;
        for (std::size_t i = 1; i < poses_.size(); ++i) {
            const auto& pose = poses_[i];
            const Eigen::Matrix3d measured = poses_[i - 1].bodyToWorld.transpose() * pose.bodyToWorld;
            const auto residual = rotationError(pose.fromPrevious, gyroBias, measured);
            squaredError += residual.squaredNorm();
            Eigen::Matrix3d jacobian;
            constexpr double epsilon = 1e-5;
            for (Eigen::Index axis = 0; axis < 3; ++axis) {
                const Eigen::Vector3d step = epsilon * Eigen::Vector3d::Unit(axis);
                jacobian.col(axis) = (rotationError(pose.fromPrevious, gyroBias + step, measured) -
                                      rotationError(pose.fromPrevious, gyroBias - step, measured)) / (2.0 * epsilon);
            }
            normal.noalias() += jacobian.transpose() * jacobian;
            rhs.noalias() -= jacobian.transpose() * residual;
        }
        if (iteration == 2 && std::sqrt(squaredError / (poses_.size() - 1)) > 0.04) return std::nullopt;
        gyroBias += normal.ldlt().solve(rhs);
        if (!gyroBias.allFinite() || gyroBias.norm() > 0.3) return std::nullopt;
    }

    // Fit each observed camera center to a position integrated from the beginning
    // of the window. This avoids differentiating noisy visual poses twice.
    // s * (c_i - c_0) - v_0 * t - g * t² / 2 + J_p * b_a = Δp - (lever_i - lever_0).
    const Eigen::Index rows = 3 * static_cast<Eigen::Index>(poses_.size() - 1);
    Eigen::VectorXd scaleColumn(rows);
    Eigen::MatrixX3d velocityColumns(rows, 3);
    Eigen::MatrixX3d gravityColumns(rows, 3);
    Eigen::MatrixX3d biasColumns(rows, 3);
    Eigen::VectorXd measured(rows);
    PreintegratedTranslation window;
    for (std::size_t i = 1; i < poses_.size(); ++i) {
        const auto& start = poses_[i - 1];
        const auto& end = poses_[i];
        const auto delta = integrateTranslation(end.fromPrevious, gyroBias);
        const auto& rotation = start.bodyToWorld;
        window.position += window.velocity * delta.dt + rotation * delta.position;
        window.positionBiasIntegral += window.velocityBiasIntegral * delta.dt + rotation * delta.positionBiasIntegral;
        window.velocity += rotation * delta.velocity;
        window.velocityBiasIntegral += rotation * delta.velocityBiasIntegral;
        window.dt += delta.dt;
        const auto row = 3 * static_cast<Eigen::Index>(i - 1);
        scaleColumn.segment<3>(row) = end.cameraCenter - poses_.front().cameraCenter;
        velocityColumns.middleRows<3>(row) = -window.dt * Eigen::Matrix3d::Identity();
        gravityColumns.middleRows<3>(row) = 0.5 * window.dt * window.dt * Eigen::Matrix3d::Identity();
        biasColumns.middleRows<3>(row) = window.positionBiasIntegral;
        measured.segment<3>(row) = window.position - (end.cameraToBodyOffset - poses_.front().cameraToBodyOffset);
    }

    Eigen::MatrixXd seedSystem(rows, 7);
    seedSystem.col(0) = scaleColumn;
    seedSystem.middleCols<3>(1) = velocityColumns;
    seedSystem.rightCols<3>() = -gravityColumns;
    const auto seedSolver = seedSystem.colPivHouseholderQr();
    if (seedSolver.rank() < 7) return std::nullopt;
    const Eigen::VectorXd seed = seedSolver.solve(measured);
    Eigen::Vector3d gravity = seed.tail<3>();
    if (!seed.allFinite() || gravity.norm() < 7.0 || gravity.norm() > 13.0) return std::nullopt;
    gravity = gravity.normalized() * gravityMagnitude;

    // Solve again with gravity confined to its tangent plane. A weak zero-bias
    // prior regularizes axes that the initial motion does not excite.
    Eigen::MatrixXd system = Eigen::MatrixXd::Zero(rows + 3, 9);
    system.col(0).head(rows) = scaleColumn;
    system.block(0, 1, rows, 3) = velocityColumns;
    system.topRightCorner(rows, 3) = biasColumns;
    system.bottomRightCorner<3, 3>() = 0.15 * Eigen::Matrix3d::Identity();
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(rows + 3);
    Eigen::Vector3d initialVelocity = Eigen::Vector3d::Zero();
    Eigen::Vector3d accelerometerBias = Eigen::Vector3d::Zero();
    double scale = seed[0];
    for (int iteration = 0; iteration < 5; ++iteration) {
        Eigen::Matrix<double, 3, 2> tangent;
        tangent.col(0) = gravity.unitOrthogonal();
        tangent.col(1) = gravity.normalized().cross(tangent.col(0));
        system.block(0, 4, rows, 2) = -gravityColumns * tangent;
        rhs.head(rows) = measured + gravityColumns * gravity;
        const Eigen::VectorXd solution = system.colPivHouseholderQr().solve(rhs);
        if (!solution.allFinite()) return std::nullopt;
        scale = solution[0];
        initialVelocity = solution.segment<3>(1);
        gravity = (gravity + tangent * solution.segment<2>(4)).normalized() * gravityMagnitude;
        accelerometerBias = solution.tail<3>();
    }

    const Eigen::VectorXd residual = scaleColumn * scale + velocityColumns * initialVelocity - gravityColumns * gravity +
                                     biasColumns * accelerometerBias - measured;
    const auto nuisance = system.rightCols(8);
    const Eigen::VectorXd independentScale = system.col(0) - nuisance *
        nuisance.colPivHouseholderQr().solve(system.col(0));
    const auto excitation = scale * independentScale.norm() / std::sqrt(poses_.size() - 1);
    const auto error = residual.norm() / std::sqrt(poses_.size() - 1);
    if (scale <= 0.0 || excitation < 0.025 || error > 0.12 || excitation < error ||
        accelerometerBias.norm() > 1.0) {
        return std::nullopt;
    }

    const Eigen::Vector3d velocity = initialVelocity + gravity * window.dt + window.velocity -
        window.velocityBiasIntegral * accelerometerBias;
    return ImuInitialization{poses_.back().timestamp, scale, gravity, velocity, gyroBias, accelerometerBias};
}
