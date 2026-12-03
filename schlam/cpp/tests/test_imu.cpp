#include <gtest/gtest.h>

#include "data/DatasetInterface.hpp"
#include "schlam/ImuInitializer.h"
#include "schlam/ImuPreintegration.h"
#include "tft/rigid_transform_3d.hpp"

#include <cmath>

namespace {

utils::TTimestamp timeAt(int milliseconds) {
    return utils::TTimestamp(std::chrono::seconds(1'400'000'000) + std::chrono::milliseconds(milliseconds));
}

class ImuDataset : public DatasetInterface {
public:
    std::vector<std::shared_ptr<IMUData>> samples;
    std::size_t next{0};
    bool live = false;
    bool isImuLive() const override { return live; }
    bool hasIMU() override { return true; }
    bool hasGT() override { return false; }
    bool empty() override { return true; }
    double getImageAspectRatio() override { return 1.0; }
    std::shared_ptr<ImageData> getNextImageData() override { return nullptr; }
    std::shared_ptr<GTData> getNextGTData() override { return nullptr; }
    std::shared_ptr<IMUData> getNextIMUData() override {
        return next < samples.size() ? samples[next++] : nullptr;
    }
    Eigen::Matrix3d getCameraIntrinsics() override { return Eigen::Matrix3d::Identity(); }
    float percentageRead() override { return 100.0; }

    void addSample(int milliseconds) {
        samples.push_back(std::make_shared<IMUData>(timeAt(milliseconds), Eigen::Vector3d::Zero(),
            Eigen::Vector3d(0, 0, milliseconds), "imu", 0.1, 0.1, 0.1, 0.1));
    }
};

TEST(ImuSynchronizerTest, ClipsAtImageTimesAndKeepsLookaheadAcrossImages) {
    ImuDataset dataset;
    for (int time = 0; time <= 30; time += 5) dataset.addSample(time);
    ImuSynchronizer synchronizer(10.0);
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(2)).empty());
    const auto first = synchronizer.advanceTo(dataset, timeAt(18));
    ASSERT_EQ(first.size(), 5);
    EXPECT_EQ(first.front().timestamp, timeAt(2));
    EXPECT_EQ(first[1].timestamp, timeAt(5));
    EXPECT_EQ(first[3].timestamp, timeAt(15));
    EXPECT_EQ(first.back().timestamp, timeAt(18));
    EXPECT_NEAR(first.front().angularVelocity.z(), 2.0, 1e-12);
    EXPECT_NEAR(first.back().angularVelocity.z(), 18.0, 1e-12);
    const auto second = synchronizer.advanceTo(dataset, timeAt(30));
    ASSERT_EQ(second.size(), 4);
    EXPECT_EQ(second.front().timestamp, timeAt(18));
    EXPECT_EQ(second[1].timestamp, timeAt(20));
    EXPECT_EQ(second.back().timestamp, timeAt(30));
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(35)).empty());
}

TEST(ImuSynchronizerTest, DropsGapsAndResumesAtLaterImages) {
    ImuDataset dataset;
    for (const int time : {0, 5, 40, 45, 50}) dataset.addSample(time);
    ImuSynchronizer synchronizer(10.0);
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(0)).empty());
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(10)).empty());
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(42)).empty());
    const auto resumed = synchronizer.advanceTo(dataset, timeAt(47));
    ASSERT_EQ(resumed.size(), 3);
    EXPECT_EQ(resumed.front().timestamp, timeAt(42));
    EXPECT_EQ(resumed.back().timestamp, timeAt(47));
}

TEST(ImuSynchronizerTest, ResumesAfterALiveStreamTemporarilyRunsDry) {
    ImuDataset dataset;
    dataset.live = true;
    ImuSynchronizer synchronizer(15.0);
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(0)).empty());

    for (const int time : {5, 15, 25}) dataset.addSample(time);
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(10)).empty());
    const auto first = synchronizer.advanceTo(dataset, timeAt(20));
    ASSERT_EQ(first.size(), 3);
    EXPECT_EQ(first.front().timestamp, timeAt(10));
    EXPECT_EQ(first.back().timestamp, timeAt(20));

    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(35)).empty());
    for (const int time : {40, 50, 60}) dataset.addSample(time);
    EXPECT_TRUE(synchronizer.advanceTo(dataset, timeAt(45)).empty());
    const auto resumed = synchronizer.advanceTo(dataset, timeAt(55));
    ASSERT_EQ(resumed.size(), 3);
    EXPECT_EQ(resumed.front().timestamp, timeAt(45));
    EXPECT_EQ(resumed.back().timestamp, timeAt(55));
}

TEST(GyroPredictionTest, RemovesBiasAndAccumulatesUntilAVisualPoseIsAccepted) {
    GyroRotationPredictor predictor;
    const Eigen::Vector3d bias(0.01, -0.02, 0.03);
    const Eigen::Vector3d angularVelocity(0.4, -0.3, 0.8);
    const Eigen::Vector3d force(0, 0, 9.81);
    predictor.setBias(bias);
    predictor.startFromVisualPose();
    for (int start : {0, 50}) {
        const std::vector<ImuSample> samples{
            {timeAt(start), angularVelocity + bias, force},
            {timeAt(start + 50), angularVelocity + bias, force}};
        predictor.addInterval(samples);
    }
    ASSERT_TRUE(predictor.rotation());
    EXPECT_TRUE(predictor.rotation()->isApprox(rotationIncrement(angularVelocity * 0.1).toRotationMatrix(), 1e-12));
    predictor.addInterval({});
    EXPECT_FALSE(predictor.rotation());
    predictor.startFromVisualPose();
    ASSERT_TRUE(predictor.rotation());
    EXPECT_TRUE(predictor.rotation()->isIdentity());
}

TEST(ImuPreintegrationTest, BiasCorrectionMatchesReintegrationAndWeightsRandomWalk) {
    std::vector<ImuSample> samples;
    for (int ms = 0; ms <= 400; ms += 5) {
        const double t = ms * 0.001;
        samples.push_back({timeAt(ms), Eigen::Vector3d(0.6 * t, 0.2, 0.1 - t),
            Eigen::Vector3d(0.4 + t, -0.5 * t, 9.81)});
    }
    const ImuNoise noise{0.001, 0.004, 0.0002, 0.001};
    const ImuBias bias{{0.003, -0.001, 0.002}, {0.01, -0.03, 0.02}};
    const auto linearized = preintegrateImu(samples, ImuBias{}, noise);
    ASSERT_TRUE(linearized);
    const auto expected = integrateImuMotion(samples, bias);
    const Eigen::Vector3d gravity(0.3, 0, -9.8);
    const ImuBodyPose start{rotationIncrement(Eigen::Vector3d(0.1, -0.4, 0.3)), {1, 2, 3}};
    const InertialState from{{0.4, -0.3, 1.0}, bias};
    const double dt = expected.seconds;
    const ImuBodyPose end{start.rotation * expected.rotation,
        start.position + dt * from.velocity + 0.5 * gravity * dt * dt + start.rotation * expected.position};
    const InertialState to{from.velocity + gravity * dt + start.rotation * expected.velocity, bias};
    EXPECT_LT(linearized->residual(start, from, end, to, gravity).norm(), 1e-5);
    EXPECT_TRUE(linearized->information.isApprox(linearized->information.transpose(), 1e-12));
    const ImuNoise noisier{0.002, 0.008, 0.0004, 0.002};
    const auto lowerWeight = preintegrateImu(samples, ImuBias{}, noisier);
    ASSERT_TRUE(lowerWeight);
    EXPECT_LT(lowerWeight->information.trace(), linearized->information.trace());

    auto changed = to;
    changed.bias.gyro.z() += 0.002;
    EXPECT_NEAR(linearized->residual(start, from, end, changed, gravity)[11], 0.002, 1e-12);
}

TEST(ImuInitializerTest, RecoversScaleAndGravityWithBiasedImuAndCameraLeverArm) {
    ImuInitializer initializer;
    constexpr double scale = 2.7;
    const Eigen::Vector3d gyroBias(0.013, -0.025, 0.031);
    const Eigen::Vector3d accelBias(0.03, -0.06, 0.11);
    const Eigen::Vector3d gravity = Eigen::Vector3d(0.2, 0.6, -1.0).normalized() * 9.81;
    const tft::RigidTransform3D cameraToBody("camera", "body",
        Eigen::AngleAxisd(0.64, Eigen::Vector3d::UnitX()).toRotationMatrix(), Eigen::Vector3d(0.06, -0.1, 0.03));

    std::optional<ImuInitialization> result;
    std::vector<ImuSample> interval;
    for (int ms = 0; ms <= 3500 && !result; ms += 5) {
        const double t = ms / 1000.0;
        const auto yaw = rotationIncrement(Eigen::Vector3d(0, 0, 0.45 * t));
        const auto pitch = rotationIncrement(Eigen::Vector3d(0, 0.4 * std::sin(1.7 * t), 0));
        const auto roll = rotationIncrement(Eigen::Vector3d(0.3 * std::sin(2.1 * t), 0, 0));
        const Eigen::Matrix3d bodyToWorld = (yaw * pitch * roll).toRotationMatrix();
        const Eigen::Vector3d position(0.5 * std::sin(2 * t), 0.4 * std::cos(1.7 * t), 0.1 * std::sin(3 * t));
        const Eigen::Vector3d acceleration(-2 * std::sin(2 * t), -1.156 * std::cos(1.7 * t), -0.9 * std::sin(3 * t));
        const Eigen::Vector3d angularVelocity = roll.conjugate() * (pitch.conjugate() * Eigen::Vector3d(0, 0, 0.45) +
            Eigen::Vector3d(0, 0.68 * std::cos(1.7 * t), 0)) + Eigen::Vector3d(0.63 * std::cos(2.1 * t), 0, 0);
        const ImuSample sample{timeAt(ms), angularVelocity + gyroBias,
            bodyToWorld.transpose() * (acceleration - gravity) + accelBias};
        interval.push_back(sample);
        if (ms % 50 != 0) continue;

        if (ms != 0) initializer.addInterval(interval);
        interval = {sample};
        const tft::RigidTransform3D pose("camera", "world", bodyToWorld * cameraToBody.mRotation,
            (position + bodyToWorld * cameraToBody.mTranslation) / scale);
        result = initializer.addPose(timeAt(ms), pose, cameraToBody);
        if (result) {
            const Eigen::Vector3d velocity(std::cos(2 * t), -0.68 * std::sin(1.7 * t), 0.3 * std::cos(3 * t));
            EXPECT_NEAR(result->scale, scale, 0.08);
            EXPECT_LT((result->gravity - gravity).norm(), 0.1);
            EXPECT_LT((result->velocity - velocity).norm(), 0.08);
            EXPECT_LT((result->gyroscopeBias - gyroBias).norm(), 2e-4);
            EXPECT_LT((result->accelerometerBias - accelBias).norm(), 0.1);
        }
    }
    EXPECT_TRUE(result);
}

TEST(ImuInitializerTest, RejectsConstantVelocity) {
    ImuInitializer initializer;
    const Eigen::Vector3d force(0, 0, 9.81);
    const auto cameraToBody = tft::RigidTransform3D::identity("camera", "body");
    for (int ms = 0; ms <= 3500; ms += 250) {
        if (ms != 0) {
            const std::vector<ImuSample> samples{{timeAt(ms - 250), Eigen::Vector3d::Zero(), force},
                                                 {timeAt(ms), Eigen::Vector3d::Zero(), force}};
            initializer.addInterval(samples);
        }
        EXPECT_FALSE(initializer.addPose(timeAt(ms), tft::RigidTransform3D(
            "camera", "world", Eigen::Matrix3d::Identity(), Eigen::Vector3d(ms / 1000.0, 0, 0)), *cameraToBody));
    }
}

}  // namespace
