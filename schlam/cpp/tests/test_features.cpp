#include <gtest/gtest.h>

#include "../src/schlam/feature_detection/orb/FastFeatureDetector.h"
#include "schlam/Matcher.h"
#include "../src/schlam/feature_detection/orb/ORBFeatureDetector.h"
#include "schlam/Frame.h"
#include "schlam/KeyFrame.h"
#include "schlam/Map.h"
#include "schlam/MapPoint.hpp"
#include "tft/transformer.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "schlam/feature_detection/orb/OrbDescriptor.h"

namespace {
KeyPoint describedKeyPoint(double x, double y, const TDescriptor& descriptor = {}) {
    return KeyPoint(x, y, 0, 0, 0, std::make_shared<OrbDescriptor>(descriptor));
}

KeyFrame matchingKeyFrame(KeyFrameId id, const std::vector<KeyPoint>& points,
                         const Eigen::Matrix3d& intrinsics = Eigen::Matrix3d::Identity(), bool divide = false) {
    cv::Mat image(100, 100, CV_8UC1);
    auto data = std::make_shared<ImageData>(utils::TTimestamp{}, image, intrinsics, "camera");
    Frame frame(data);
    frame.mKeypointTree = std::make_shared<QuadTreeNode>(0, 100, 0, 100, points);
    if (divide) frame.mKeypointTree->divide();
    return KeyFrame(id, frame);
}
}

class ORBFeatureDetectorTest : public ::testing::Test {
protected:
    ORBFeatureDetector detector{1000, nullptr, 1};

    auto filter(std::vector<KeyPoint> points, uint32_t count, bool preserveCoverage = true) {
        detector.mSettings.preserveSpatialCoverage = preserveCoverage;
        return detector.selectLevelFeatures(points, 100, 100, count);
    }

    auto detectCorners(const schlam::config::Features& settings, const cv::Mat& image) {
        return ORBFeatureDetector(settings, nullptr).detectLevelFeatures(image);
    }

    auto detect(const cv::Mat& image) {
        auto tree = detector.calcFeatures({image});
        detector.addOrientation({image}, tree.get());
        detector.addDescriptors({image}, tree.get());
        return tree;
    }

    auto detectPyramid(cv::Mat image, uint32_t count = 1000, uint8_t levels = 8) {
        ORBFeatureDetector multilevel(count, nullptr, levels);
        auto data = std::make_shared<ImageData>(utils::TTimestamp{}, image,
            Eigen::Matrix3d::Identity(), "pyramid");
        Frame frame(data);
        multilevel.extractFeatures(frame);
        return std::pair(frame.mKeypointTree, multilevel.mNumFeaturesPerLevel);
    }

    auto selectPyramid(const std::vector<cv::Mat>& pyramid, uint32_t count) {
        ORBFeatureDetector multilevel(count, nullptr, static_cast<uint8_t>(pyramid.size()));
        return multilevel.calcFeatures(pyramid);
    }

    void describe(const cv::Mat& image, QuadTreeNode& tree) {
        detector.addDescriptors({image}, &tree);
    }

    auto harris(const cv::Mat& image, std::vector<KeyPoint> points) {
        detector.computeHarrisResponse(image, points, 7);
        return points;
    }

    auto describeRescaledCorner(const cv::Mat& image, uint8_t level) {
        ORBFeatureDetector multilevel(1000, nullptr, 8);
        const auto pyramid = buildPyramid(image, 8, 1.0 / 1.2);
        QuadTreeNode expected(0, pyramid[level].cols, 0, pyramid[level].rows,
            {KeyPoint(24, 29)});
        detector.addOrientation({pyramid[level]}, &expected);
        detector.addDescriptors({pyramid[level]}, &expected);

        std::vector<std::shared_ptr<KeyPoint>> points{std::make_shared<KeyPoint>(24, 29)};
        multilevel.rescaleFeatures(points, 1.0 / multilevel.mLevelFactors[level], level);
        QuadTreeNode actual(0, image.cols, 0, image.rows, points, nullptr);
        multilevel.addOrientation(pyramid, &actual);
        multilevel.addDescriptors(pyramid, &actual);
        return std::pair(actual.getFeatures()[0], expected.getFeatures()[0]);
    }
};

TEST(KeyPointTest, ScalingAndGeometryConversionPreserveFractionalPositions) {
    auto point = std::make_shared<KeyPoint>(24.25, 29.75);
    EXPECT_DOUBLE_EQ(point->getImgX(), 24.25);
    EXPECT_DOUBLE_EQ(point->getImgY(), 29.75);
    point->scaleBy(1.2, 1.44);

    const auto positions = toEigen({point});
    ASSERT_EQ(positions.size(), 1);
    EXPECT_NEAR(positions[0].x(), 29.1, 1e-12);
    EXPECT_NEAR(positions[0].y(), 42.84, 1e-12);
    point->scaleBy(1.0 / 1.2, 1.0 / 1.44);
    EXPECT_NEAR(point->getImgX(), 24.25, 1e-12);
    EXPECT_NEAR(point->getImgY(), 29.75, 1e-12);
}

TEST(QuadTreeTest, EmptyTreeCanBeQueriedAndFiltered) {
    QuadTreeNode tree(0, 100, 0, 100, {});
    EXPECT_TRUE(tree.getFeatures().empty());
    EXPECT_TRUE(tree.getFeatures(0, 100, 0, 100).empty());
    tree.divide();
    tree.retainBestFeaturesPerLeaf();
    EXPECT_TRUE(tree.getFeatures().empty());
}

TEST(QuadTreeTest, UnsplitTreeReturnsAllFeaturesInsideWindow) {
    QuadTreeNode tree(0, 100, 0, 100, {KeyPoint(25, 25), KeyPoint(75, 75)});
    EXPECT_EQ(tree.getFeatures().size(), 2);
    EXPECT_EQ(tree.getFeatures(0, 100, 0, 100).size(), 2);
    EXPECT_EQ(tree.getFeatures(20, 30, 20, 30).size(), 1);
}

TEST(QuadTreeTest, WindowContainedWithinChildFindsFeature) {
    QuadTreeNode tree(0, 100, 0, 100, {KeyPoint(25, 25), KeyPoint(75, 75)});
    tree.divide();
    auto points = tree.getFeatures(20, 30, 20, 30);
    ASSERT_EQ(points.size(), 1);
    EXPECT_EQ(points[0]->getImgX(), 25);
    EXPECT_EQ(tree.getFeatures(25, 25, 25, 25).size(), 1);
    EXPECT_TRUE(tree.getFeatures(110, 120, 110, 120).empty());
}

TEST(QuadTreeTest, FeatureIdentityAndLifetimeSurviveSubdivision) {
    auto tree = std::make_unique<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{KeyPoint(25, 25), KeyPoint(75, 75)});
    auto features = tree->getFeatures();
    std::weak_ptr<KeyPoint> retained = features[0];

    tree->divide();
    const auto window = tree->getFeatures(20, 30, 20, 30);
    ASSERT_EQ(window.size(), 1);
    EXPECT_EQ(window[0], features[0]);
    window[0]->setScore(42);
    EXPECT_EQ(features[0]->getScore(), 42);

    tree.reset();
    EXPECT_FALSE(retained.expired());
    EXPECT_EQ(features[0]->getImgX(), 25);
    EXPECT_EQ(features[1]->getImgY(), 75);
}

TEST(MatcherTest, WindowMatchingCanBeRepeatedAndUsesEachTargetOnce) {
    auto source = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(25, 25), describedKeyPoint(26, 26)});
    auto target = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(25, 25)});
    // Persistent state from another operation must not affect this matching call.
    target->getFeatures()[0]->setObservation(42);
    const auto [first, firstMask] = matchWindow(source, target, 20, 5);
    const auto [second, secondMask] = matchWindow(source, target, 20, 5);
    EXPECT_EQ(first[0].size(), 1);
    EXPECT_EQ(second[0].size(), 1);
    EXPECT_EQ(firstMask, (std::vector<bool>{true, false}));
    EXPECT_EQ(secondMask, firstMask);
}

TEST(MatcherTest, IdenticalFeaturesMatchThroughDividedTree) {
    auto source = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(25, 25)});
    auto target = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(25, 25), describedKeyPoint(75, 75)});
    target->divide();
    const auto [matches, matched] = matchWindow(source, target, 20, 5);
    EXPECT_EQ(matches[0].size(), 1);
    EXPECT_EQ(matched, (std::vector<bool>{true}));
}

TEST(MatcherTest, WindowMatchesOwnFeaturesAfterTreesAreDestroyed) {
    auto source = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(25, 25)});
    auto target = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(26, 25), describedKeyPoint(75, 75)});
    target->divide();
    std::weak_ptr<KeyPoint> sourceFeature = source->getFeatures()[0];
    std::weak_ptr<KeyPoint> targetFeature = target->getFeatures(20, 30, 20, 30)[0];

    auto [matches, matched] = matchWindow(source, target, 20, 5);
    ASSERT_EQ(matches[0].size(), 1);
    ASSERT_EQ(matches[1].size(), 1);
    source.reset();
    target.reset();

    EXPECT_EQ(matches[0][0], sourceFeature.lock());
    EXPECT_EQ(matches[1][0], targetFeature.lock());
    EXPECT_EQ(matches[0][0]->getImgX(), 25);
    EXPECT_EQ(matches[1][0]->getImgX(), 26);
    matches = {};
    EXPECT_TRUE(sourceFeature.expired());
    EXPECT_TRUE(targetFeature.expired());
}

TEST(MatcherTest, GlobalMatchesOwnFeaturesAndUseEachTargetOnce) {
    auto source = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(25, 25), describedKeyPoint(26, 25)});
    auto target = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(75, 75)});
    auto matches = matchGlobally(source, target, 20);
    ASSERT_EQ(matches[0].size(), 1);
    ASSERT_EQ(matches[1].size(), 1);
    EXPECT_EQ(matches[0][0], source->getFeatures()[0]);
    EXPECT_EQ(matches[1][0], target->getFeatures()[0]);

    source.reset();
    target.reset();
    EXPECT_EQ(matches[0][0]->getImgX(), 25);
    EXPECT_EQ(matches[1][0]->getImgY(), 75);
}

TEST(MatcherTest, PackedKeyFrameMatchingPreservesCutoffsTiesAndFeatureAvailability) {
    TDescriptor oneBit{}, twoBits{};
    oneBit[31] = 1;
    twoBits[31] = 3;
    auto source = matchingKeyFrame(0, {describedKeyPoint(10, 20), describedKeyPoint(20, 20), describedKeyPoint(30, 20)});
    auto target = matchingKeyFrame(1, {describedKeyPoint(10, 30, oneBit), describedKeyPoint(20, 30, oneBit),
        describedKeyPoint(30, 30, twoBits)});

    for (double cutoff : {0.0, 1.0, 1.5, 2.0, 2.5, 256.0, 257.0}) {
        SCOPED_TRACE(cutoff);
        EXPECT_EQ(matchUnmatchedFeatures(source, target, cutoff),
            matchGlobally(source.getUnmatchedFeatures(), target.getUnmatchedFeatures(), cutoff));
    }
    auto matches = matchUnmatchedFeatures(source, target, 2);
    ASSERT_EQ(matches[1].size(), 2);
    EXPECT_EQ(matches[1][0], target.mKeyPoints[0]);
    EXPECT_EQ(matches[1][1], target.mKeyPoints[1]);

    target.mKeyPoints[0]->setObservation(42);
    source.mKeyPoints[0]->setObservation(43);
    matches = matchUnmatchedFeatures(source, target, 2);
    ASSERT_EQ(matches[1].size(), 1);
    EXPECT_EQ(matches[0][0], source.mKeyPoints[1]);
    EXPECT_EQ(matches[1][0], target.mKeyPoints[1]);
}

TEST(MatcherTest, EpipolarMatchingFindsTheBestCandidateInsideTheBand) {
    Eigen::Matrix3d intrinsics;
    intrinsics << 100, 0, 50, 0, 200, 50, 0, 0, 1;
    TDescriptor oneBit{};
    oneBit[0] = 1;
    auto source = matchingKeyFrame(0, {describedKeyPoint(70, 48)}, intrinsics);
    auto target = matchingKeyFrame(1, {describedKeyPoint(40, 76), describedKeyPoint(40, 52, oneBit)}, intrinsics, true);
    const tft::RigidTransform3D sourceToTarget("source", "target", Eigen::Matrix3d::Identity(), Eigen::Vector3d(-1, 0, 0));

    const auto ungated = matchUnmatchedFeatures(source, target, 30);
    ASSERT_EQ(ungated[1].size(), 1);
    EXPECT_EQ(ungated[1][0]->getImgY(), 76);
    EXPECT_EQ(matchUnmatchedFeatures(source, target, 30, sourceToTarget, std::numeric_limits<double>::infinity()), ungated);

    // With unequal focal lengths, this four-pixel vertical residual passes the normalized check.
    const auto gated = matchUnmatchedFeatures(source, target, 30, sourceToTarget, 5.991);
    ASSERT_EQ(gated[1].size(), 1);
    EXPECT_EQ(gated[0][0], source.mKeyPoints[0]);
    EXPECT_EQ(gated[1][0]->getImgY(), 52);
    EXPECT_TRUE(matchUnmatchedFeatures(source, target, 30, sourceToTarget, 3.0)[1].empty());
}

TEST(MatcherTest, EpipolarMatchingSkipsAnUntriangulatableZeroBaseline) {
    auto source = matchingKeyFrame(0, {describedKeyPoint(20, 20)});
    auto target = matchingKeyFrame(1, {describedKeyPoint(20, 20)});
    const auto pose = tft::RigidTransform3D::identity("source", "target");
    EXPECT_TRUE(matchUnmatchedFeatures(source, target, 30, *pose, 5.991)[1].empty());
}

TEST(MapPointTest, ViewingAngleUsesSixtyDegreeLimit) {
    const auto descriptor = std::make_shared<OrbDescriptor>(TDescriptor{});
    MapPoint point(Eigen::Vector3d::Zero(), descriptor, 0, 0);
    point.addInlierObservation(descriptor, Eigen::Vector3d::UnitZ());
    EXPECT_EQ(point.mNumInlierObservations, 1);
    const double radians = std::numbers::pi / 180.0;
    EXPECT_TRUE(point.isViewDirectionCompatible(Eigen::Vector3d(
        std::sin(59.0 * radians), 0, std::cos(59.0 * radians))));
    EXPECT_FALSE(point.isViewDirectionCompatible(Eigen::Vector3d(
        std::sin(61.0 * radians), 0, std::cos(61.0 * radians))));
}

TEST(MapPointTest, TrackingSnapshotOwnsTheStateItUsesForMatching) {
    Map map("world");
    const auto source = std::make_shared<KeyPoint>(describedKeyPoint(12, 20));
    const Eigen::Vector3d initialPosition(0, 0, 5);
    const auto id = map.addMapPoint(initialPosition, source, 0);
    auto& point = map.mPoints.at(id);
    point.mVisibleInTracking = 3;
    point.addViewingObservation(Eigen::Vector3d::Zero());

    const auto snapshot = map.getTrackingSnapshot();
    map.updateMapPointPosition(id, Eigen::Vector3d(0, 0, -5));
    point.mVisibleInTracking = 4;

    const auto& captured = snapshot.mapPoints.at(id);
    EXPECT_EQ(captured.mPosition, initialPosition);
    EXPECT_EQ(captured.mDescriptor, source->getDescriptor());
    EXPECT_EQ(captured.mLastInlierDescriptor, source->getDescriptor());
    EXPECT_EQ(captured.mVisibleInTracking, 3);
    EXPECT_TRUE(captured.isViewDirectionCompatible(Eigen::Vector3d::Zero()));
    EXPECT_FALSE(point.isViewDirectionCompatible(Eigen::Vector3d::Zero()));
}

TEST(MapPointTest, GeometrySnapshotReportsInliersFromTheLatestFrame) {
    Map map("world");
    const auto source = std::make_shared<KeyPoint>(describedKeyPoint(12, 20));
    const auto first = map.addMapPoint(Eigen::Vector3d(0, 0, 5), source, 0);
    const auto second = map.addMapPoint(Eigen::Vector3d(1, 0, 5), source, 0);
    const auto initialTimestamp = utils::TTimestamp(std::chrono::seconds(1));
    const std::array initialPoints{first, second};
    map.setTrackedPoints(initialTimestamp, initialPoints);

    MapGeometrySnapshot geometry;
    ASSERT_TRUE(map.tryGetGeometrySnapshot(geometry));
    ASSERT_EQ(geometry.points.size(), 2);
    EXPECT_TRUE(geometry.points[0].tracked);
    EXPECT_TRUE(geometry.points[1].tracked);
    EXPECT_EQ(map.getCounts().trackedPoints, 2);
    EXPECT_EQ(geometry.trackingTimestamp, initialTimestamp);

    TrackingSnapshot tracking;
    tracking.newObservations.emplace(second, Observation{source->getDescriptor(), Eigen::Vector3d::Zero()});
    tracking.visibleInTracking.emplace(first, 1);
    const auto acceptedTimestamp = initialTimestamp + std::chrono::milliseconds(10);
    map.applyTrackingSnapshot(tracking, acceptedTimestamp);
    ASSERT_TRUE(map.tryGetGeometrySnapshot(geometry));
    EXPECT_FALSE(geometry.points[0].tracked);
    EXPECT_TRUE(geometry.points[1].tracked);
    EXPECT_EQ(map.getCounts().trackedPoints, 1);
    EXPECT_EQ(geometry.trackingTimestamp, acceptedTimestamp);

    const auto rejectedTimestamp = acceptedTimestamp + std::chrono::milliseconds(10);
    map.setTrackedPoints(rejectedTimestamp);
    ASSERT_TRUE(map.tryGetGeometrySnapshot(geometry));
    EXPECT_FALSE(geometry.points[0].tracked);
    EXPECT_FALSE(geometry.points[1].tracked);
    EXPECT_EQ(map.getCounts().trackedPoints, 0);
    EXPECT_EQ(geometry.trackingTimestamp, rejectedTimestamp);
    EXPECT_FALSE(map.tryGetGeometrySnapshot(geometry));
    map.setTrackedPoints(rejectedTimestamp, initialPoints);
    ASSERT_TRUE(map.removePoint(first));
    EXPECT_EQ(map.getCounts().points, 1);
    EXPECT_EQ(map.getCounts().trackedPoints, 1);
}

TEST(MatcherTest, ViewingAngleGatesMatchesAndAcceptedVisibility) {
    cv::Mat image(100, 100, CV_8UC1, cv::Scalar(0));
    Eigen::Matrix3d intrinsics;
    intrinsics << 100, 0, 50, 0, 100, 50, 0, 0, 1;
    auto imageData = std::make_shared<ImageData>(utils::TTimestamp{}, image, intrinsics, "current");
    auto frame = std::make_shared<Frame>(imageData);
    frame->mKeypointTree = std::make_shared<QuadTreeNode>(
        0, 100, 0, 100, std::vector<KeyPoint>{describedKeyPoint(50, 50)});

    Map map("world");
    auto source = std::make_shared<KeyPoint>(describedKeyPoint(50, 50));
    const auto pointId = map.addMapPoint(Eigen::Vector3d(0, 0, 5), source, 0);
    auto& point = map.mPoints.at(pointId);
    point.addViewingObservation(Eigen::Vector3d::Zero());

    auto frontPose = std::make_shared<tft::RigidTransform3D>(
        "current", "world", Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    auto frontTransformer = std::make_shared<tft::Transformer>();
    frontTransformer->registerTransform(frontPose);
    auto frontSnapshot = map.getTrackingSnapshot();
    EXPECT_EQ(matchMapPointsByProjection(frontSnapshot, frame, frontPose, frontTransformer, 20, 2).size(), 1);
    EXPECT_EQ(point.mVisibleInTracking, 0);
    recordMapPointVisibility(frontSnapshot, *frame, *frontTransformer->findTransform("world", "current"));
    map.applyTrackingSnapshot(frontSnapshot);
    EXPECT_EQ(point.mVisibleInTracking, 1);

    const Eigen::Matrix3d oppositeRotation =
        (Eigen::Matrix3d() << -1, 0, 0, 0, 1, 0, 0, 0, -1).finished();
    auto backPose = std::make_shared<tft::RigidTransform3D>(
        "current", "world", oppositeRotation, Eigen::Vector3d(0, 0, 10));
    auto backTransformer = std::make_shared<tft::Transformer>();
    backTransformer->registerTransform(backPose);
    auto backSnapshot = map.getTrackingSnapshot();
    EXPECT_TRUE(matchMapPointsByProjection(backSnapshot, frame, backPose, backTransformer, 20, 2).empty());
    recordMapPointVisibility(backSnapshot, *frame, *backTransformer->findTransform("world", "current"));
    map.applyTrackingSnapshot(backSnapshot);
    EXPECT_EQ(point.mVisibleInTracking, 1);
}

TEST(MatcherTest, ProjectionUsesPredictedOctavesAndScalesTheSearchRadius) {
    cv::Mat image(100, 100, CV_8UC1, cv::Scalar(0));
    Eigen::Matrix3d intrinsics;
    intrinsics << 100, 0, 50, 0, 100, 50, 0, 0, 1;
    auto imageData = std::make_shared<ImageData>(utils::TTimestamp{}, image, intrinsics, "current");
    auto frame = std::make_shared<Frame>(imageData);
    auto descriptor = std::make_shared<OrbDescriptor>(TDescriptor{});
    TDescriptor oneBit{};
    oneBit[0] = 1;
    const auto octaveOneDescriptor = std::make_shared<OrbDescriptor>(oneBit);
    frame->mKeypointTree = std::make_shared<QuadTreeNode>(0, 100, 0, 100, std::vector<KeyPoint>{
        KeyPoint(50, 50, 2, 0, 0, descriptor), KeyPoint(52.3, 50, 1, 0, 0, octaveOneDescriptor)});

    MapPoint point(Eigen::Vector3d(0, 0, 5), descriptor, 0, 0);
    auto state = point.trackingState();
    state.mScaleReference = LandmarkScaleReference{5.0, 1};
    TrackingSnapshot snapshot;
    snapshot.frame = "world";
    snapshot.mapPoints.emplace(0, state);
    const auto pose = tft::RigidTransform3D::identity("current", "world");
    auto transformer = std::make_shared<tft::Transformer>();
    transformer->registerTransform(pose);

    constexpr std::array resizeFactors{1.0, 0.8, 0.64};
    const auto scaled = matchMapPointsByProjection(snapshot, frame, pose, transformer, 20, 3, resizeFactors);
    ASSERT_EQ(scaled.size(), 1);
    EXPECT_EQ(scaled[0].feature->getLevel(), 1);
    EXPECT_EQ(scaled[0].projectedFeature->getLevel(), 1);
    EXPECT_EQ(scaled[0].feature->getDescriptor(), octaveOneDescriptor);
    const auto unscaled = matchMapPointsByProjection(snapshot, frame, pose, transformer, 20, 3);
    ASSERT_EQ(unscaled.size(), 1);
    EXPECT_EQ(unscaled[0].feature->getLevel(), 2);

    TDescriptor fiveBits{}, sixBits{};
    fiveBits[0] = 31;
    sixBits[0] = 63;
    frame->mKeypointTree = std::make_shared<QuadTreeNode>(0, 100, 0, 100, std::vector<KeyPoint>{
        KeyPoint(50, 50, 1, 0, 0, std::make_shared<OrbDescriptor>(fiveBits)),
        KeyPoint(51, 50, 1, 0, 0, std::make_shared<OrbDescriptor>(sixBits))});
    EXPECT_TRUE(matchMapPointsByProjection(snapshot, frame, pose, transformer, 20, 3, resizeFactors).empty());

    frame->mKeypointTree = std::make_shared<QuadTreeNode>(0, 100, 0, 100, std::vector<KeyPoint>{
        KeyPoint(52.3, 50, 0, 0, 0, descriptor)});
    snapshot.mapPoints.at(0).mScaleReference = LandmarkScaleReference{5.0, 0};
    EXPECT_TRUE(matchMapPointsByProjection(snapshot, frame, pose, transformer, 20, 3, resizeFactors).empty());

    frame->mKeypointTree = std::make_shared<QuadTreeNode>(0, 100, 0, 100, std::vector<KeyPoint>{
        KeyPoint(50, 50, 0, 0, 0, descriptor)});
    const auto distantPose = std::make_shared<tft::RigidTransform3D>(
        "current", "world", Eigen::Matrix3d::Identity(), Eigen::Vector3d(0, 0, -3));
    transformer->registerTransform(distantPose);
    ASSERT_EQ(matchMapPointsByProjection(snapshot, frame, distantPose, transformer, 20, 3).size(), 1);
    EXPECT_TRUE(matchMapPointsByProjection(snapshot, frame, distantPose, transformer, 20, 3, resizeFactors).empty());
}

TEST(MatcherTest, WindowMaskIncludesUnmatchedSourcesAtTheirOriginalIndices) {
    std::vector<std::shared_ptr<KeyPoint>> source{
        std::make_shared<KeyPoint>(describedKeyPoint(80, 80)),
        std::make_shared<KeyPoint>(describedKeyPoint(25, 25)),
        std::make_shared<KeyPoint>(describedKeyPoint(26, 25))};
    auto target = std::make_shared<QuadTreeNode>(0, 100, 0, 100,
        std::vector<KeyPoint>{describedKeyPoint(25, 25)});
    const auto [matches, matched] = matchWindow(source, target, 20, 2);
    ASSERT_EQ(matches[0].size(), 1);
    EXPECT_EQ(matches[0][0], source[1]);
    EXPECT_EQ(matched, (std::vector<bool>{false, true, false}));
}

TEST_F(ORBFeatureDetectorTest, SparseInputPreservesFeatures) {
    const auto points = filter({KeyPoint(25, 25, 0, 1), KeyPoint(75, 75, 0, 2)}, 1000);
    ASSERT_EQ(points.size(), 2);
    EXPECT_EQ(points[0]->getImgX(), 75);
    EXPECT_EQ(points[1]->getImgX(), 25);
}

TEST_F(ORBFeatureDetectorTest, FilteringRetainsSingletonLeavesAndHonorsBudget) {
    const auto points = filter({KeyPoint(25, 25, 0, 4), KeyPoint(75, 25, 0, 3),
                        KeyPoint(25, 75, 0, 2), KeyPoint(75, 75, 0, 1)}, 3);
    ASSERT_EQ(points.size(), 3);
    EXPECT_TRUE(std::all_of(points.begin(), points.end(), [](const auto& point) {
        return point->getScore() >= 2;
    }));
}

TEST_F(ORBFeatureDetectorTest, FilteringTerminatesForCoincidentFeatures) {
    const auto points = filter({KeyPoint(25, 25, 0, 1), KeyPoint(25, 25, 0, 3),
                        KeyPoint(25, 25, 0, 2)}, 2);
    ASSERT_EQ(points.size(), 1);
    EXPECT_EQ(points[0]->getScore(), 3);
}

TEST_F(ORBFeatureDetectorTest, FilteringPreservesQuadrantOrderAfterPruning) {
    const auto points = filter({KeyPoint(25, 25, 0, 8), KeyPoint(50, 25, 0, 6),
        KeyPoint(24, 24, 0, 7), KeyPoint(50, 50, 0, 10), KeyPoint(25, 75, 0, 1)}, 3);
    ASSERT_EQ(points.size(), 3);
    EXPECT_EQ(points[0]->getScore(), 8);
    EXPECT_EQ(points[1]->getScore(), 6);
    EXPECT_EQ(points[2]->getScore(), 10);
}

TEST_F(ORBFeatureDetectorTest, BudgetPruningKeepsARepresentativeFromEveryOccupiedParent) {
    const std::vector<KeyPoint> corners{KeyPoint(10, 10, 0, 100), KeyPoint(35, 10, 0, 90),
        KeyPoint(10, 35, 0, 80), KeyPoint(35, 35, 0, 70), KeyPoint(75, 25, 0, 60),
        KeyPoint(25, 75, 0, 20), KeyPoint(75, 75, 0, 10)};
    const auto points = filter(corners, 5);
    ASSERT_EQ(points.size(), 5);
    std::array<int, 4> count{};
    for (const auto& point : points) {
        const auto quadrant = 2 * (point->getImgY() >= 50) + (point->getImgX() >= 50);
        ++count[quadrant];
    }
    EXPECT_EQ(count, (std::array{2, 1, 1, 1}));
    EXPECT_EQ(points[1]->getScore(), 90);

    const auto scoreOnly = filter(corners, 5, false);
    ASSERT_EQ(scoreOnly.size(), 5);
    EXPECT_TRUE(std::ranges::all_of(scoreOnly, [](const auto& point) { return point->getImgY() < 50; }));
}

TEST_F(ORBFeatureDetectorTest, FastRetriesEmptyCellsIncludingTheirEdgesAtTheLowerThreshold) {
    cv::Mat backing(105, 110, CV_8UC1, cv::Scalar(100));
    auto image = backing(cv::Rect(5, 4, 96, 96));
    image.at<std::uint8_t>(28, 28) = 180;
    image.at<std::uint8_t>(40, 40) = 115;
    image.at<std::uint8_t>(49, 49) = 115;
    image.at<std::uint8_t>(76, 76) = 115;
    image.at<std::uint8_t>(12, 12) = 180;
    schlam::config::Features settings;
    settings.fastThreshold = 20;
    settings.fastMinimumThreshold = 7;

    const auto positions = [](const auto& features) {
        std::vector<std::pair<int, int>> result;
        for (const auto& feature : features) result.emplace_back(feature.getImgX(), feature.getImgY());
        std::ranges::sort(result);
        return result;
    };
    EXPECT_EQ(positions(detectCorners(settings, image)), (std::vector<std::pair<int, int>>{
        {28, 28}, {49, 49}, {76, 76}}));

    settings.fastMinimumThreshold.reset();
    EXPECT_EQ(positions(detectCorners(settings, image)), (std::vector<std::pair<int, int>>{{28, 28}}));
}

TEST_F(ORBFeatureDetectorTest, EmptyInputAndZeroBudgetReturnNoFeatures) {
    EXPECT_TRUE(filter({}, 1000).empty());
    EXPECT_TRUE(filter({KeyPoint(25, 25)}, 0).empty());
}

TEST_F(ORBFeatureDetectorTest, BlankImageHasNoFeatures) {
    EXPECT_TRUE(detect(cv::Mat(64, 64, CV_8UC1, cv::Scalar(100)))->getFeatures().empty());
}

TEST_F(ORBFeatureDetectorTest, HarrisResponsesMatchOpenCVForCornerEdgeAndFlatRegions) {
    cv::Mat image(80, 80, CV_8UC1, cv::Scalar(0));
    cv::rectangle(image, cv::Rect(24, 24, 32, 32), cv::Scalar(255), cv::FILLED);
    cv::Mat reference;
    cv::cornerHarris(image, reference, 7, 3, 0.04);
    const auto points = harris(image, {KeyPoint(24, 24), KeyPoint(40, 24), KeyPoint(40, 40)});

    EXPECT_GT(points[0].getScore(), 0);
    EXPECT_LT(points[1].getScore(), 0);
    EXPECT_DOUBLE_EQ(points[2].getScore(), 0);
    for (const auto& point : points) {
        const int x = static_cast<int>(point.getImgX());
        const int y = static_cast<int>(point.getImgY());
        EXPECT_TRUE(std::isfinite(point.getScore()));
        EXPECT_NEAR(point.getScore(), reference.at<float>(y, x), 1e-7);
    }
}

TEST_F(ORBFeatureDetectorTest, ByteHarrisScoresMatchFloatScoresAtHorizontalBorders) {
    cv::Mat byteImage(21, 23, CV_8UC1);
    cv::RNG rng(4623);
    rng.fill(byteImage, cv::RNG::UNIFORM, 0, 256);
    cv::Mat floatImage;
    byteImage.convertTo(floatImage, CV_32F);
    const cv::Rect area(4, 3, 14, 15);
    const std::vector<KeyPoint> points{KeyPoint(0, 4), KeyPoint(12, 7), KeyPoint(5, 9)};
    const auto byteView = byteImage(area);
    const auto floatView = floatImage(area);
    const auto actual = harris(byteView.clone(), points);
    const auto expected = harris(floatView.clone(), points);
    const auto actualWithParent = harris(byteView, points);
    const auto expectedWithParent = harris(floatView, points);
    for (std::size_t i = 0; i < points.size(); ++i) {
        EXPECT_EQ(actual[i].getScore(), expected[i].getScore());
        EXPECT_EQ(actualWithParent[i].getScore(), expectedWithParent[i].getScore());
    }
}

TEST_F(ORBFeatureDetectorTest, PyramidRescalingPreservesOrientationAndDescriptorSampling) {
    cv::Mat image(256, 256, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    for (uint8_t level = 0; level < 8; ++level) {
        SCOPED_TRACE(static_cast<int>(level));
        const auto [actual, expected] = describeRescaledCorner(image, level);
        EXPECT_NEAR(actual->getAngle(), expected->getAngle(), 1e-12);
        const auto actualDescriptor = std::dynamic_pointer_cast<const OrbDescriptor>(actual->getDescriptor());
        const auto expectedDescriptor = std::dynamic_pointer_cast<const OrbDescriptor>(expected->getDescriptor());
        ASSERT_NE(actualDescriptor, nullptr);
        ASSERT_NE(expectedDescriptor, nullptr);
        EXPECT_EQ(actualDescriptor->mDescriptor, expectedDescriptor->mDescriptor);
    }
}

TEST_F(ORBFeatureDetectorTest, PyramidRetainsEveryLevelQuotaAndSupportsFractionalWindowQueries) {
    cv::Mat image(480, 752, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    const auto [tree, budgets] = detectPyramid(image);
    EXPECT_EQ(budgets, (std::vector<uint32_t>{217, 181, 151, 126, 105, 87, 73, 60}));
    const auto features = tree->getFeatures();
    ASSERT_EQ(features.size(), 1000);
    std::vector<uint32_t> counts(8, 0);
    for (const auto& feature : features) {
        ASSERT_LT(feature->getLevel(), counts.size());
        ++counts[feature->getLevel()];
        const auto nearby = tree->getFeatures(
            feature->getImgX() - 1e-6, feature->getImgX() + 1e-6,
            feature->getImgY() - 1e-6, feature->getImgY() + 1e-6);
        EXPECT_NE(std::find(nearby.begin(), nearby.end(), feature), nearby.end());
    }
    EXPECT_EQ(counts, budgets);
    EXPECT_EQ(tree->getFeatures(0, image.cols, 0, image.rows).size(), features.size());
}

TEST_F(ORBFeatureDetectorTest, SmallPyramidBudgetsDoNotExceedTotalFeatureLimit) {
    cv::Mat image(256, 256, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    for (uint32_t limit : {0, 7}) {
        SCOPED_TRACE(limit);
        const auto [tree, budgets] = detectPyramid(image, limit);
        std::vector<uint32_t> counts(8, 0);
        for (const auto& feature : tree->getFeatures()) {
            ASSERT_LT(feature->getLevel(), counts.size());
            ++counts[feature->getLevel()];
        }
        uint32_t allocated = 0;
        for (size_t level = 0; level < budgets.size(); ++level) {
            allocated += budgets[level];
            EXPECT_LE(counts[level], budgets[level]);
        }
        EXPECT_EQ(allocated, limit);
        EXPECT_EQ(tree->getFeatures().size(), limit);
    }
}

TEST_F(ORBFeatureDetectorTest, BlankPyramidDoesNotFillMissingLevelQuotas) {
    const auto [tree, budgets] = detectPyramid(cv::Mat(256, 256, CV_8UC1, cv::Scalar(100)));
    EXPECT_TRUE(tree->getFeatures().empty());
    EXPECT_TRUE(tree->getFeatures(0, 256, 0, 256).empty());
}

TEST_F(ORBFeatureDetectorTest, PyramidPreservesCoincidentFeaturesFromDifferentLevels) {
    cv::Mat fine(144, 144, CV_8UC1, cv::Scalar(0));
    cv::Mat coarse(120, 120, CV_8UC1, cv::Scalar(0));
    fine.at<uint8_t>(72, 72) = 255;
    coarse.at<uint8_t>(60, 60) = 255;
    const auto tree = selectPyramid({fine, coarse}, 2);
    const auto features = tree->getFeatures(72 - 1e-6, 72 + 1e-6, 72 - 1e-6, 72 + 1e-6);
    ASSERT_EQ(tree->getFeatures().size(), 2);
    ASSERT_EQ(features.size(), 2);
    EXPECT_NE(features[0]->getLevel(), features[1]->getLevel());
}

TEST_F(ORBFeatureDetectorTest, SparsePyramidPreservesAvailableFeaturesWithinTheirQuota) {
    cv::Mat fine(144, 144, CV_8UC1, cv::Scalar(0));
    cv::Mat coarse(120, 120, CV_8UC1, cv::Scalar(0));
    coarse.at<uint8_t>(60, 60) = 255;
    const auto tree = selectPyramid({fine, coarse}, 1000);
    const auto features = tree->getFeatures();
    ASSERT_EQ(features.size(), 1);
    EXPECT_EQ(features[0]->getLevel(), 1);
    EXPECT_NEAR(features[0]->getImgX(), 72, 1e-12);
    EXPECT_NEAR(features[0]->getImgY(), 72, 1e-12);
}

TEST(FastFeatureDetectorTest, DetectsEveryRotationOfNineSampleArc) {
    const schlam::FastFeatureDetector detector;
    // Standard FAST circle in (row, column) coordinates, independent of the detector's table.
    const std::array<std::array<int, 2>, 16> ring{{
        {-3, 0}, {-3, 1}, {-2, 2}, {-1, 3}, {0, 3}, {1, 3}, {2, 2}, {3, 1},
        {3, 0}, {3, -1}, {2, -2}, {1, -3}, {0, -3}, {-1, -3}, {-2, -2}, {-3, -1}
    }};
    for (int value : {0, 200}) {
        for (int start = 0; start < 16; ++start) {
            cv::Mat image(9, 9, CV_8UC1, cv::Scalar(100));
            for (int i = 0; i < 9; ++i) {
                const auto& offset = ring[(start + i) % 16];
                image.at<uint8_t>(4 + offset[0], 4 + offset[1]) = value;
            }
            const auto points = detector.calculateFastFeatures(image);
            EXPECT_TRUE(std::any_of(points.begin(), points.end(), [](const auto& point) {
                return point.getImgX() == 4 && point.getImgY() == 4;
            })) << "Arc start " << start << ", intensity " << value;
        }
    }
}

TEST(FastFeatureDetectorTest, ConstructorThresholdControlsBrightAndDarkCornerDetection) {
    const schlam::FastFeatureDetector belowContrast(19);
    const schlam::FastFeatureDetector atContrast(20);
    for (int value : {80, 120}) {
        cv::Mat image(9, 9, CV_8UC1, cv::Scalar(value));
        image.at<uint8_t>(4, 4) = 100;
        const auto detectsCenter = [&](const auto& detector) {
            const auto points = detector.calculateFastFeatures(image);
            return std::any_of(points.begin(), points.end(), [](const auto& point) {
                return point.getImgX() == 4 && point.getImgY() == 4;
            });
        };
        EXPECT_TRUE(detectsCenter(belowContrast));
        EXPECT_FALSE(detectsCenter(atContrast));
    }
}

TEST(FastFeatureDetectorTest, ConfigurableArcLengthAcceptsExactArcsAndRejectsShorterArcs) {
    const std::array<std::array<int, 2>, 16> ring{{
        {-3, 0}, {-3, 1}, {-2, 2}, {-1, 3}, {0, 3}, {1, 3}, {2, 2}, {3, 1},
        {3, 0}, {3, -1}, {2, -2}, {1, -3}, {0, -3}, {-1, -3}, {-2, -2}, {-3, -1}
    }};
    for (int length = 1; length <= 16; ++length) {
        const schlam::FastFeatureDetector detector(7, length);
        for (int value : {0, 200}) {
            for (int start = 0; start < 16; ++start) {
                SCOPED_TRACE(::testing::Message() << "Length " << length
                    << ", start " << start << ", intensity " << value);
                cv::Mat image(9, 9, CV_8UC1, cv::Scalar(100));
                for (int i = 0; i < length; ++i) {
                    const auto& offset = ring[(start + i) % 16];
                    image.at<uint8_t>(4 + offset[0], 4 + offset[1]) = value;
                }
                const auto detectsCenter = [&] {
                    const auto points = detector.calculateFastFeatures(image);
                    return std::any_of(points.begin(), points.end(), [](const auto& point) {
                        return point.getImgX() == 4 && point.getImgY() == 4;
                    });
                };
                EXPECT_TRUE(detectsCenter());
                const auto& last = ring[(start + length - 1) % 16];
                image.at<uint8_t>(4 + last[0], 4 + last[1]) = 100;
                EXPECT_FALSE(detectsCenter());
            }
        }
    }
}

TEST(FastFeatureDetectorTest, ConstructorRejectsInvalidParameters) {
    EXPECT_THROW(schlam::FastFeatureDetector(-1), std::invalid_argument);
    EXPECT_THROW(schlam::FastFeatureDetector(256), std::invalid_argument);
    EXPECT_THROW(schlam::FastFeatureDetector(7, -1), std::invalid_argument);
    EXPECT_THROW(schlam::FastFeatureDetector(7, 0), std::invalid_argument);
    EXPECT_THROW(schlam::FastFeatureDetector(7, 17), std::invalid_argument);
    EXPECT_NO_THROW(schlam::FastFeatureDetector(0, 1));
    EXPECT_NO_THROW(schlam::FastFeatureDetector(255, 16));
}

TEST_F(ORBFeatureDetectorTest, DescriptorUsesNegativeOffsetsAtZeroRotation) {
    cv::Mat image(64, 64, CV_8UC1);
    // Pattern bit 0 compares (8,-3) with (9,5). This ramp gives equal intensities,
    // but truncating the negative y offset incorrectly makes the first sample darker
    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x) {
            image.at<uint8_t>(y, x) = std::clamp(128 + 8 * (x - 32) - (y - 32), 0, 255);
        }
    }
    QuadTreeNode tree(0, 64, 0, 64, {KeyPoint(32, 32)});
    describe(image, tree);
    const auto descriptor = std::dynamic_pointer_cast<const OrbDescriptor>(tree.getFeatures()[0]->getDescriptor());
    ASSERT_NE(descriptor, nullptr);
    EXPECT_EQ(descriptor->mDescriptor[0] & 1, 0);
}

TEST_F(ORBFeatureDetectorTest, RotatedDescriptorsStayInsideImageAtRetainedBorder) {
    cv::Mat image(64, 64, CV_8UC1);
    cv::randu(image, 0, 256);
    for (int cornerX : {19, 44}) {
        for (int cornerY : {19, 44}) {
            for (int rotation = 0; rotation < 8; ++rotation) {
                QuadTreeNode tree(0, 64, 0, 64,
                    {KeyPoint(cornerX, cornerY, 0, 0, rotation * std::numbers::pi / 4)});
                describe(image, tree);
                EXPECT_EQ(tree.getFeatures().size(), 1);
            }
        }
    }
}

TEST_F(ORBFeatureDetectorTest, DetectionExcludesUnsafeDescriptorBorder) {
    cv::Mat image(64, 64, CV_8UC1);
    cv::randu(image, 0, 256);
    const auto tree = detect(image);
    const auto points = tree->getFeatures();
    ASSERT_FALSE(points.empty());
    EXPECT_TRUE(std::all_of(points.begin(), points.end(), [](const auto& point) {
        return point->getImgX() >= 19 && point->getImgX() < 45 &&
               point->getImgY() >= 19 && point->getImgY() < 45;
    }));
}
