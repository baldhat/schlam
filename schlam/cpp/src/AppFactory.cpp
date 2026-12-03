#include "AppFactory.hpp"

#include "data/datasets/FFMPEGDataset.hpp"
#include "data/datasets/KittiDataset.hpp"
#include "data/datasets/MAVDataset.hpp"
#include "plotting/DummyPlotter.h"
#include "random.hpp"
#include "schlam/feature_detection/orb/ORBFeatureDetector.h"
#include "schlam/optimization/Optimizer.h"
#include "tft/transformer.hpp"

#if SCHLAM_WITH_PANGOLIN
#include "plotting/PangolinPlotter.hpp"
#endif

#if SCHLAM_WITH_ROS2
#include "plotting/Ros2Plotter.hpp"
#include <rclcpp/utilities.hpp>
#endif

#include <stdexcept>

extern "C" {
#include <libavutil/log.h>
}

namespace {
std::shared_ptr<DatasetInterface> makeDataset(const schlam::config::Dataset& settings,
                                              const std::shared_ptr<tft::Transformer>& transformer,
                                              int argc, char** argv) {
    if (settings.type == "MAVDataset") {
        return std::make_shared<MAVDataset>(transformer, settings.sequence);
    }
    if (settings.type == "FFMPEGDataset") {
        av_log_set_level(AV_LOG_QUIET);
        auto dataset = std::make_shared<FFMPEGDataset>(settings.calibrationFile, settings.source);
        if (settings.liveImu) dataset->enableLiveImu(*settings.liveImu, *transformer, argc, argv);
        return dataset;
    }
    return std::make_shared<KittiDataset>(transformer, settings.sequence);
}

std::shared_ptr<IPlotter> makePlotter(const schlam::config::Plotter& settings,
                                      const std::shared_ptr<tft::Transformer>& transformer,
                                      DatasetInterface& dataset, std::jthread& renderLoop,
                                      int argc, char** argv) {
#if SCHLAM_WITH_PANGOLIN
    if (settings.type == "PangolinPlotter") {
        auto plotter = std::make_shared<PangolinPlotter>(
            transformer, dataset.getCameraIntrinsics(), PangolinPlotter::Theme{},
            dataset.getImageAspectRatio(), settings.zUp);
        renderLoop = std::jthread([plotter](std::stop_token stop) { plotter->runUntilStopped(stop); });
        return plotter;
    }
#endif
#if SCHLAM_WITH_ROS2
    if (settings.type == "Ros2Plotter") {
        rclcpp::install_signal_handlers();
        return std::make_shared<Ros2Plotter>(transformer, argc, argv);
    }
#endif
    return std::make_shared<DummyPlotter>();
}
}

std::string appConfigPath(int argc, char** argv) {
#if SCHLAM_WITH_ROS2
    const auto arguments = rclcpp::remove_ros_arguments(argc, argv);
    return arguments.size() == 2 ? arguments[1] : SCHLAM_DEFAULT_CONFIG_PATH;
#else
    return argc == 2 ? argv[1] : SCHLAM_DEFAULT_CONFIG_PATH;
#endif
}

SchlamApp makeSchlamApp(const schlam::config::Config& settings, int argc, char** argv) {
#if !SCHLAM_WITH_ROS2
    if (settings.plotter.type == "Ros2Plotter") {
        throw std::invalid_argument("Ros2Plotter requires a build with SCHLAM_WITH_ROS2=ON");
    }
#endif

    utils::randomEngine().seed(settings.reconstruction.randomSeed);
    cv::theRNG() = cv::RNG(settings.reconstruction.randomSeed);
    auto transformer = std::make_shared<tft::Transformer>();

    SchlamApp app;
    app.dataset = makeDataset(settings.dataset, transformer, argc, argv);
    auto plotter = makePlotter(settings.plotter, transformer, *app.dataset, app.renderLoop, argc, argv);
    auto featureDetector = std::make_shared<ORBFeatureDetector>(settings.features, plotter);
    auto optimizer = std::make_shared<Optimizer>(settings.optimizer);
    app.motionModel = std::make_unique<MotionModel>(settings.motion.maximumExtrapolationIntervals);
    app.system = std::make_unique<SchlamSystem>(
        app.dataset, transformer, plotter, featureDetector, optimizer, *app.motionModel, settings);
    if (!app.renderLoop.joinable()) plotter->run();
    return app;
}
