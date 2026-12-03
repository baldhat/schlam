#pragma once

// local
#include "../tft/rigid_transform_3d.hpp"
#include "../tft/transformer.hpp"
#include "../data/image_data.hpp"
#include "schlam/Frame.h"
#include "schlam/MapTypes.h"

// pangolin
#include <pangolin/pangolin.h>

// eigen
#include <Eigen/Core>

// STL
#include <vector>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <optional>
#include <stop_token>
#include <unordered_map>

#include "IPlotter.hpp"


class KeyPoint;
class QuadTreeNode;
class Map;

class PangolinPlotter : public IPlotter {
public:
    // RGB values are 8-bit in the header; OpenGL and OpenCV conversions stay in plotter.cpp.
    struct Color {
        unsigned char red;
        unsigned char green;
        unsigned char blue;
    };

    struct Theme {
        Color background{15, 23, 42};       // slate
        Color grid{51, 65, 85};
        Color text{226, 232, 240};
        Color textOutline{15, 23, 42};
        Color keyframeText{255, 237, 178};
        Color sidebarBackground{17, 28, 46};
        Color sidebarSurface{30, 41, 59};
        Color sidebarBorder{71, 85, 105};
        Color sidebarText{241, 245, 249};
        Color sidebarMutedText{148, 163, 184};
        Color sidebarAccent{45, 212, 191};
        Color sidebarAccentText{15, 23, 42};
        Color statusBackground{17, 28, 46};
        Color statusText{241, 245, 249};
        Color textureTint{255, 255, 255}; // keeps camera and image textures true to color
        Color axisX{251, 113, 133};
        Color axisY{52, 211, 153};
        Color axisZ{96, 165, 250};
        Color groundTruth{163, 230, 53};
        Color predicted{251, 113, 133};
        Color keyframe{251, 191, 36};
        Color mapPointNear{45, 212, 191};
        Color mapPointFar{167, 139, 250};
        Color featureMarker{251, 113, 133};
        Color matchMarker{45, 212, 191};
        std::array<Color, 6> matchLines{{
            {96, 165, 250}, {251, 191, 36}, {167, 139, 250},
            {45, 212, 191}, {251, 113, 133}, {52, 211, 153}
        }};
    };

    PangolinPlotter(std::shared_ptr<tft::Transformer> apTransformer, const Eigen::Matrix3d& aCameraIntrinsics);
    // Supply a theme before visualization starts to customize every plotter color.
    PangolinPlotter(std::shared_ptr<tft::Transformer> apTransformer, const Eigen::Matrix3d& aCameraIntrinsics,
            const Theme& aTheme, const double aRatio, const bool ZUP);

    ~PangolinPlotter() = default;
    bool shouldQuit() const override { return mQuit.load(); }

    bool shouldPause() override;

    // The caller owns the map and must keep it alive while visualization runs.
    void setMap(const Map* map) override;

    // The predicted pose maps the camera into world coordinates.
    void updateFrustum(const std::shared_ptr<ImageData> aImageData,
                       const std::shared_ptr<tft::RigidTransform3D> aPredictedPose = nullptr) override;

    void updateTimestamp(const utils::TTimestamp& aTimestamp) override;
    void updateStatus(const PlotterStatus& status) override;

    void recordFrameTime(std::chrono::steady_clock::duration elapsed) override;

    // Camera positions are expressed in world coordinates.
    void resetCameraPaths(const Eigen::Vector3d& aReferencePosition) override;
    void replacePredictedCameraPath(std::span<const PredictedPose> poses) override;

    void addGroundTruthCameraPosition(const Eigen::Vector3d& aPosition) override;

    void addPredictedCameraPosition(const Eigen::Vector3d& aPosition) override;

    void plotFeatures(const cv::Mat &aImage, const std::vector<std::shared_ptr<KeyPoint>>& aFeatures,
                      const QuadTreeNode& aTree) override;

    void plotMatches(const cv::Mat& oldFrame, const cv::Mat& newFrame,
                     const std::array<std::vector<std::shared_ptr<KeyPoint>>, 2>& aMatches) override;

    // Start visualization (runs in main thread)
    void run() override;
    void runUntilStopped(std::stop_token stop);

private:
    std::atomic<bool> mQuit{false};
    const Theme mTheme;
    const bool mZUP{false};
    std::atomic_bool mPause{false};
    std::mutex mPauseMutex;

    Eigen::Matrix3d mCameraIntrinsics;

    std::shared_ptr<tft::Transformer> mpTransformer;
    const Map* mpMap{nullptr};
    std::shared_ptr<tft::RigidTransform3D> mMapToWorld;
    std::uint64_t mMapRevision{0};
    std::mutex mMapMutex;
    std::uint64_t mKeyFrameTextureMapRevision{0};
    std::unordered_map<KeyFrameId, std::unique_ptr<pangolin::GlTexture>> mKeyFrameTextures;

    std::shared_ptr<tft::RigidTransform3D> mFrustumPose;
    std::shared_ptr<tft::RigidTransform3D> mPredictedFrustumPose;
    std::shared_ptr<ImageData> mFrustum;
    // Camera paths and frustums must be rendered from the same pose state.
    std::mutex mCameraVisualizationMutex;

    std::string mTimestampText;
    std::optional<utils::TTimestamp> mSequenceStartTimestamp;
    std::mutex mTimestampMutex;
    std::deque<double> mRecentFrameTimesMs;
    double mRecentFrameTimeSumMs{0.0};
    std::mutex mFrameTimeMutex;
    PlotterStatus mStatus;
    std::mutex mStatusMutex;

    double mImageAspectRatio {1920.0/1080.0};

    std::vector<Eigen::Vector3d> mGroundTruthCameraPath;
    std::vector<Eigen::Vector3d> mPredictedCameraPath;


    mutable std::unique_ptr<pangolin::GlTexture> m3DImageTexture;
    std::atomic_bool m3DImageChanged{false};

    // Feature Image
    mutable std::unique_ptr<pangolin::GlTexture> mFeatureImageTexture;
    cv::Mat mFeatureImage;
    cv::Mat mFeatureTreeImage;
    std::atomic_bool mFeatureImageChanged{false};
    std::mutex mFeatureImageMutex;
    bool mFeatureTreeShown{false};

    // Matcher Image
    mutable std::unique_ptr<pangolin::GlTexture> mMatcherImageTexture;
    cv::Mat mMatcherImage;
    std::mutex mMatchImageMutex;
    std::atomic_bool mMatcherImageChanged{false};


    // Helper drawing functions
    void DrawGrid(int size, double step);

    void plotTransform(const std::shared_ptr<tft::RigidTransform3D> transform,
                       const double radius,
                       const double length,
                       const bool showFrameNames
    );

    void plotFrustum(const cv::Mat& image, const Eigen::Matrix3d& intrinsics,
                     const std::shared_ptr<tft::RigidTransform3D>& transform,
                     pangolin::GlTexture& texture, double alpha);

    void drawCameras(bool showGroundTruthPath, bool showPredictedPath,
                     bool showCam0Frustum, bool showPredictedFrustum, double alpha);

    // Called with mCameraVisualizationMutex held by drawCameras.
    void drawFrustums(bool aShowCam0, bool aShowPredicted, double aAlpha);

    void drawMap(bool showMapPoints, bool showKeyFrameFrustums, bool showFrameNames, double alpha);

    void setFeatureTexture(const cv::Mat &aImage, const cv::Mat& aTreeImage);

    void setMatcherTexture(const cv::Mat &aImage);

    void showFeatures(bool showKeypointTree);

    void showMatches();

    void showStatus();

    void drawCameraPaths(bool aShowGroundTruth, bool aShowPredicted);

    pangolin::OpenGlMatrix GetPangolinModelMatrix(const Eigen::Matrix3d &R, const Eigen::Vector3d &t) const;

    void drawCylinder(double radius, double length, int slices = 16);

    void drawAxes(const double radius, const double length);
};
