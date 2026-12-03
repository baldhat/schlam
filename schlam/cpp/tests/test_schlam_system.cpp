#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "data/DatasetInterface.hpp"
#include "plotting/DummyPlotter.h"
#include "random.hpp"
#include "schlam/MotionModel.h"
#include "../src/schlam/feature_detection/orb/ORBFeatureDetector.h"
#include "../src/schlam/optimization/Optimizer.h"
#include "schlam/SchlamSystem.h"
#include "schlam/SchlamValidator.h"
#include "tft/transformer.hpp"

namespace {
class MemoryDataset : public DatasetInterface {
public:
    std::vector<cv::Mat> images;
    std::size_t index = 0;
    bool provideGroundTruth = true;
    bool streamEndsOnRead = false;
    Eigen::Vector3d origin{3, 4, 5};
    Eigen::Matrix3d orientation = Eigen::Matrix3d::Identity();
    std::chrono::nanoseconds gtTimestampOffset{0};
    std::vector<utils::TTimestamp> groundTruthTimestamps;
    std::size_t groundTruthIndex{0};
    std::vector<std::shared_ptr<IMUData>> imuSamples;
    std::size_t imuIndex{0};
    Eigen::Matrix3d intrinsics = (Eigen::Matrix3d() <<
        200, 0, 128, 0, 200, 128, 0, 0, 1).finished();

    static utils::TTimestamp timestamp(std::size_t index) {
        return utils::TTimestamp(std::chrono::seconds(100) + std::chrono::milliseconds(50 * index));
    }
    double getImageAspectRatio() override { return 1.0; }
    bool hasIMU() override { return !imuSamples.empty(); }
    bool hasGT() override { return provideGroundTruth; }
    bool empty() override { return !streamEndsOnRead && index == images.size(); }
    Eigen::Matrix3d getCameraIntrinsics() override { return intrinsics; }
    float percentageRead() override { return images.empty() ? 100 : 100.0 * index / images.size(); }
    std::shared_ptr<ImageData> getNextImageData() override {
        if (index == images.size()) {
            streamEndsOnRead = false;
            return nullptr;
        }
        const auto current = index++;
        return std::make_shared<ImageData>(timestamp(current), images[current], intrinsics, "gt/cam0");
    }
    std::shared_ptr<IMUData> getNextIMUData() override {
        return imuIndex < imuSamples.size() ? imuSamples[imuIndex++] : nullptr;
    }
    std::shared_ptr<GTData> getNextGTData() override {
        if (!provideGroundTruth) return nullptr;
        const auto count = groundTruthTimestamps.empty() ? images.size() : groundTruthTimestamps.size();
        if (groundTruthIndex == count) return nullptr;
        const auto current = groundTruthIndex++;
        const auto gtTimestamp = groundTruthTimestamps.empty() ? timestamp(current) + gtTimestampOffset :
            groundTruthTimestamps[current];
        return std::make_shared<GTData>(gtTimestamp,
            origin + orientation * Eigen::Vector3d(0.1 * current, 0, 0),
            orientation, Eigen::Vector3d::Zero(), "world");
    }
};

class RecordingPlotter : public DummyPlotter {
public:
    double processingSeconds = 0.0;
    std::size_t frames = 0;
    const Map* map = nullptr;
    void setMap(const Map* value) override { map = value; }
    void recordFrameTime(std::chrono::steady_clock::duration elapsed) override {
        processingSeconds += std::chrono::duration<double>(elapsed).count();
        ++frames;
    }
};

class SchlamSystemResultTest : public ::testing::Test {
protected:
    std::shared_ptr<MemoryDataset> dataset = std::make_shared<MemoryDataset>();
    std::shared_ptr<RecordingPlotter> plotter = std::make_shared<RecordingPlotter>();
    std::shared_ptr<tft::Transformer> transformer = std::make_shared<tft::Transformer>();
    schlam::config::Config settings;
    MotionModel motion;
    MapSnapshot finalMap;
    Eigen::Vector3d cameraOffset = Eigen::Vector3d::Zero();
    Eigen::Matrix3d cameraRotation = Eigen::Matrix3d::Identity();

    void SetUp() override {
        settings.imu.gyroPrediction = false;
        settings.imu.metricInitialization = false;
    }

    void addTranslatedTextureFrames(int count) {
        cv::Mat texture(256, 256, CV_8UC1);
        cv::RNG random(1234);
        random.fill(texture, cv::RNG::UNIFORM, 0, 256);
        for (int frame = 0; frame < count; ++frame) {
            cv::Mat image;
            cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, -10 * frame, 0, 1, 0);
            cv::warpAffine(texture, image, shift, texture.size());
            dataset->images.push_back(image);
        }
    }

    void addImuSamples(int end, const Eigen::Vector3d& angularVelocity) {
        for (int ms = 0; ms <= end; ms += 5) {
            dataset->imuSamples.push_back(std::make_shared<IMUData>(
                MemoryDataset::timestamp(0) + std::chrono::milliseconds(ms),
                Eigen::Vector3d(0, 0, 9.81), angularVelocity, "gt/body", 0.001, 0.001, 0.001, 0.001));
        }
    }

    SchlamResult run() {
        transformer->registerTransform(std::make_shared<tft::RigidTransform3D>(
            "gt/cam0", "gt/body", cameraRotation, cameraOffset));
        utils::randomEngine().seed(settings.reconstruction.randomSeed);
        SchlamSystem system(dataset, transformer, plotter,
            std::make_shared<ORBFeatureDetector>(settings.features, plotter),
            std::make_shared<Optimizer>(settings.optimizer), motion, settings);
        auto result = system.run();
        if (plotter->map) finalMap = plotter->map->getSnapshot();
        return result;
    }
};

TEST_F(SchlamSystemResultTest, EmptyDatasetReturnsEmptyResultAndZeroFrameRate) {
    const auto result = run();
    EXPECT_TRUE(result.mapPoints.empty());
    EXPECT_TRUE(result.predictedPath.empty());
    EXPECT_TRUE(result.groundTruthPath.empty());
    EXPECT_EQ(result.processedFrames, 0);
    EXPECT_DOUBLE_EQ(result.averageFrameRate, 0.0);
}

TEST_F(SchlamSystemResultTest, UninitializedFramesHaveTimingButNoInventedPath) {
    dataset->images.assign(2, cv::Mat(256, 256, CV_8UC1, cv::Scalar(0)));
    const auto result = run();
    EXPECT_TRUE(result.mapPoints.empty());
    EXPECT_TRUE(result.predictedPath.empty());
    EXPECT_EQ(result.groundTruthPath.size(), 2);
    EXPECT_EQ(result.processedFrames, 2);
    EXPECT_EQ(result.finalTrackingState, TrackingState::INITIALIZING);
    ASSERT_EQ(plotter->frames, 2);
    ASSERT_GT(plotter->processingSeconds, 0.0);
    EXPECT_NEAR(result.averageFrameRate, plotter->frames / plotter->processingSeconds, 1e-6);
}

TEST_F(SchlamSystemResultTest, InitializedRunReturnsWorldMapAndTimestampedPath) {
    addTranslatedTextureFrames(3);
    dataset->orientation = Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    settings.mapping.keyframeMaximumInliers = 10000;
    settings.mapping.keyframeMinimumFrameGapWhenBusy = 0;
    const auto result = run();
    ASSERT_FALSE(result.mapPoints.empty());
    ASSERT_EQ(finalMap.keyFrames.size(), 3);
    ASSERT_EQ(result.mapPoints.size(), finalMap.points.size());
    for (std::size_t point = 0; point < result.mapPoints.size(); ++point) {
        EXPECT_TRUE(result.mapPoints[point].isApprox(
            dataset->orientation * finalMap.points[point] + dataset->origin));
    }
    ASSERT_EQ(result.predictedPath.size(), 3);
    ASSERT_EQ(result.groundTruthPath.size(), 3);
    EXPECT_EQ(result.processedFrames, 3);
    EXPECT_EQ(result.finalTrackingState, TrackingState::TRACKING);
    EXPECT_TRUE(result.predictedPath.front().position.isApprox(dataset->origin));
    for (std::size_t frame = 0; frame < result.predictedPath.size(); ++frame) {
        EXPECT_EQ(result.predictedPath[frame].timestamp, MemoryDataset::timestamp(frame));
        EXPECT_EQ(result.groundTruthPath[frame].timestamp, MemoryDataset::timestamp(frame));
        EXPECT_TRUE(result.groundTruthPath[frame].rotation.isApprox(dataset->orientation));
        EXPECT_TRUE(result.groundTruthPath[frame].position.isApprox(
            dataset->origin + dataset->orientation * Eigen::Vector3d(0.1 * frame, 0, 0)));
        EXPECT_TRUE(result.predictedPath[frame].rotation.allFinite());
        EXPECT_TRUE(result.predictedPath[frame].rotation.isApprox(dataset->orientation, 0.01));
        EXPECT_TRUE(result.predictedPath[frame].position.isApprox(
            dataset->origin + dataset->orientation * Eigen::Vector3d(0.1 * frame, 0, 0), 0.01));
    }
    for (const auto& point : result.mapPoints) {
        EXPECT_TRUE(point.allFinite());
        EXPECT_GT(point.z(), dataset->origin.z());
    }
    EXPECT_NEAR(result.averageFrameRate, plotter->frames / plotter->processingSeconds, 1e-6);
    SchlamValidator::Options options;
    options.alignment = SchlamValidator::Alignment::NONE;
    const auto validation = SchlamValidator(options).validate(result);
    ASSERT_EQ(validation.status, SchlamValidator::Status::SUCCESS);
    EXPECT_EQ(validation.matchedPoses, 3);
    EXPECT_LT(validation.absoluteTranslation->rmse, 0.01);
}

TEST_F(SchlamSystemResultTest, ImageOnlyStreamTracksFromOriginAndHandlesEndOfStream) {
    addTranslatedTextureFrames(3);
    dataset->provideGroundTruth = false;
    dataset->streamEndsOnRead = true;
    const auto result = run();

    EXPECT_TRUE(result.groundTruthPath.empty());
    EXPECT_FALSE(result.mapPoints.empty());
    EXPECT_EQ(result.finalTrackingState, TrackingState::TRACKING);
    EXPECT_EQ(result.processedFrames, 3);
    EXPECT_TRUE(dataset->empty());
    ASSERT_EQ(result.predictedPath.size(), 3);
    EXPECT_TRUE(result.predictedPath.front().position.isZero());
    EXPECT_TRUE(result.predictedPath.front().rotation.isIdentity());
    EXPECT_GT(result.predictedPath.back().position.norm(), 0.0);
}

TEST_F(SchlamSystemResultTest, LostTrackingReturnsLastMapAndPathWithoutReadingAnotherFrame) {
    addTranslatedTextureFrames(2);
    for (int i = 0; i < 6; ++i) dataset->images.emplace_back(256, 256, CV_8UC1, cv::Scalar(0));
    settings.tracking.consecutiveMissesBeforeLost = 5;
    const auto result = run();
    ASSERT_EQ(dataset->index, 7);
    ASSERT_EQ(plotter->frames, 7);
    EXPECT_FALSE(result.mapPoints.empty());
    ASSERT_EQ(result.predictedPath.size(), 2);
    EXPECT_EQ(result.groundTruthPath.size(), 7);
    EXPECT_EQ(result.processedFrames, 7);
    EXPECT_EQ(result.finalTrackingState, TrackingState::LOST);
    EXPECT_EQ(result.predictedPath.back().timestamp, MemoryDataset::timestamp(1));
    EXPECT_NEAR(result.averageFrameRate, plotter->frames / plotter->processingSeconds, 1e-6);
}

TEST_F(SchlamSystemResultTest, GroundTruthRetainsSensorTimestampAndCameraExtrinsics) {
    dataset->images.assign(1, cv::Mat(256, 256, CV_8UC1, cv::Scalar(0)));
    dataset->gtTimestampOffset = std::chrono::milliseconds(-5);
    dataset->orientation = Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    cameraOffset = Eigen::Vector3d(0.2, -0.3, 0.1);
    cameraRotation = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const auto result = run();
    ASSERT_EQ(result.groundTruthPath.size(), 1);
    const auto& gt = result.groundTruthPath.front();
    EXPECT_EQ(gt.timestamp, MemoryDataset::timestamp(0) + dataset->gtTimestampOffset);
    EXPECT_TRUE(gt.position.isApprox(dataset->origin + dataset->orientation * cameraOffset));
    EXPECT_TRUE(gt.rotation.isApprox(dataset->orientation * cameraRotation));
}

TEST_F(SchlamSystemResultTest, GroundTruthSamplesSkippedBySynchronizationRemainInResult) {
    dataset->images.assign(2, cv::Mat(256, 256, CV_8UC1, cv::Scalar(0)));
    dataset->groundTruthTimestamps = {
        MemoryDataset::timestamp(0) - std::chrono::milliseconds(10),
        MemoryDataset::timestamp(0) - std::chrono::milliseconds(5),
        MemoryDataset::timestamp(0), MemoryDataset::timestamp(1)};
    const auto result = run();
    ASSERT_EQ(result.groundTruthPath.size(), 4);
    for (std::size_t i = 0; i < result.groundTruthPath.size(); ++i) {
        EXPECT_EQ(result.groundTruthPath[i].timestamp, dataset->groundTruthTimestamps[i]);
    }
    EXPECT_EQ(result.processedFrames, 2);
}

TEST_F(SchlamSystemResultTest, LateGroundTruthAndEarlyImuEofKeepAllImages) {
    dataset->images.assign(4, cv::Mat(256, 256, CV_8UC1, cv::Scalar(0)));
    dataset->groundTruthTimestamps = {MemoryDataset::timestamp(2)};
    addImuSamples(20, Eigen::Vector3d::Zero());

    const auto result = run();
    EXPECT_EQ(result.processedFrames, 4);
    ASSERT_EQ(result.groundTruthPath.size(), 1);
    EXPECT_EQ(result.groundTruthPath.front().timestamp, MemoryDataset::timestamp(2));
    EXPECT_EQ(dataset->imuIndex, dataset->imuSamples.size());
}

TEST_F(SchlamSystemResultTest, LateGroundTruthCanSeedTheVisualMapBeforeItInitializes) {
    addTranslatedTextureFrames(4);
    dataset->groundTruthTimestamps = {
        MemoryDataset::timestamp(1), MemoryDataset::timestamp(2), MemoryDataset::timestamp(3)};
    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 3);
    EXPECT_EQ(result.predictedPath.front().timestamp, MemoryDataset::timestamp(1));
    EXPECT_TRUE(result.predictedPath.front().position.isApprox(dataset->origin));
    EXPECT_EQ(result.processedFrames, 4);
}

TEST_F(SchlamSystemResultTest, BadGyroSeedFallsBackToVisualTracking) {
    addTranslatedTextureFrames(3);
    addImuSamples(100, Eigen::Vector3d(0, 50, 0));
    settings.imu.gyroPrediction = true;

    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 3);
    EXPECT_EQ(result.finalTrackingState, TrackingState::TRACKING);
    EXPECT_NEAR(result.predictedPath.back().position.x(), dataset->origin.x() + 0.2, 0.01);
    EXPECT_TRUE(result.predictedPath.back().rotation.isIdentity(0.01));
}

TEST_F(SchlamSystemResultTest, VisualTrackingRetriesBeyondTheNormalProjectionWindow) {
    addTranslatedTextureFrames(3);
    const cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, -28, 0, 1, 0);
    cv::warpAffine(dataset->images.front(), dataset->images.back(), shift, dataset->images.front().size());
    settings.tracking.projectionWindowPixels = 5.0;

    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 3);
    EXPECT_EQ(result.finalTrackingState, TrackingState::TRACKING);
    EXPECT_NEAR(result.predictedPath.back().position.x(), dataset->origin.x() + 0.28, 0.03);
}

TEST_F(SchlamSystemResultTest, TrackingRecoversAfterAnUnmatchableFrame) {
    addTranslatedTextureFrames(4);
    dataset->images[2] = cv::Mat(256, 256, CV_8UC1, cv::Scalar(0));

    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 3);
    EXPECT_EQ(result.finalTrackingState, TrackingState::TRACKING);
    EXPECT_EQ(result.predictedPath[1].timestamp, MemoryDataset::timestamp(1));
    EXPECT_EQ(result.predictedPath[2].timestamp, MemoryDataset::timestamp(3));
    EXPECT_EQ(result.processedFrames, 4);
}

TEST_F(SchlamSystemResultTest, TrackingRecoversFromRecentLandmarksAfterAProjectionMiss) {
    addTranslatedTextureFrames(4);
    dataset->images[2] = cv::Mat(256, 256, CV_8UC1, cv::Scalar(0));
    const cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, -55, 0, 1, 0);
    cv::warpAffine(dataset->images.front(), dataset->images.back(), shift, dataset->images.front().size());
    settings.tracking.projectionWindowPixels = 5.0;

    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 3);
    EXPECT_EQ(result.predictedPath.back().timestamp, MemoryDataset::timestamp(3));
    EXPECT_NEAR(result.predictedPath.back().position.x(), dataset->origin.x() + 0.55, 0.06);
}

TEST_F(SchlamSystemResultTest, TrackingRecoversWithOpticalFlowOnTheFirstProjectionMiss) {
    addTranslatedTextureFrames(4);
    const cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, -53, 0, 1, 0);
    cv::warpAffine(dataset->images.front(), dataset->images.back(), shift, dataset->images.front().size());
    settings.tracking.projectionWindowPixels = 5.0;

    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 4);
    EXPECT_EQ(result.predictedPath.back().timestamp, MemoryDataset::timestamp(3));
    EXPECT_NEAR(result.predictedPath.back().position.x(), dataset->origin.x() + 0.53, 0.05);
}

TEST_F(SchlamSystemResultTest, MetricInitializationNeverSeedsFromGroundTruth) {
    addTranslatedTextureFrames(3);
    addImuSamples(100, Eigen::Vector3d::Zero());
    settings.imu.metricInitialization = true;

    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 3);
    ASSERT_EQ(result.groundTruthPath.size(), 3);
    EXPECT_FALSE(result.imuInitialization);
    EXPECT_TRUE(result.predictedPath.front().position.isZero());
    EXPECT_TRUE(result.predictedPath.front().rotation.isIdentity());
    EXPECT_TRUE(result.groundTruthPath.front().position.isApprox(dataset->origin));
}

TEST_F(SchlamSystemResultTest, ImuOptionsKeepGroundTruthSeedOnDatasetWithoutImu) {
    addTranslatedTextureFrames(3);
    settings.imu.gyroPrediction = true;
    settings.imu.metricInitialization = true;

    const auto result = run();
    ASSERT_EQ(result.predictedPath.size(), 3);
    EXPECT_TRUE(result.predictedPath.front().position.isApprox(dataset->origin));
    EXPECT_FALSE(result.imuInitialization);
    EXPECT_EQ(result.inertialOptimizations, 0);
}
}  // namespace
