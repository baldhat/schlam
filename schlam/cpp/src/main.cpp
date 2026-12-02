#include "AppFactory.hpp"
#include "config/ConfigParser.hpp"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) try {
    const auto settings = schlam::config::ConfigParser::load(appConfigPath(argc, argv));
    auto app = makeSchlamApp(settings, argc, argv);
    const auto result = app.system->run();

    if (settings.dataset.type == "FFMPEGDataset") {
        std::cout << "Processed " << result.processedFrames << " video frames." << std::endl;
    } else {
        std::cout << "Finished with " << app.dataset->percentageRead() << "% of data processed." << std::endl;
    }
    std::cout << "Created " << result.mapPoints.size() << " map points and "
              << result.predictedPath.size() << " predicted poses at "
              << result.averageFrameRate << " FPS." << std::endl;

    int exitCode = 0;
    try {
        const auto validation = app.validator.validate(result);
        if (app.dataset->hasGT()) {
            std::cout << "Trajectory validation: " << validation.message << " ("
                      << validation.matchedPoses << "/" << validation.estimatedPoses
                      << " poses associated)." << std::endl;
        }
        if (validation.trackingCoverage) {
            std::cout << "Tracking coverage of processed frames: "
                      << 100.0 * *validation.trackingCoverage << "%." << std::endl;
        }
        if (validation.absoluteTranslation) {
            std::cout << "Sim(3) alignment scale: " << validation.scale
                      << "; ATE RMSE: " << validation.absoluteTranslation->rmse << " m." << std::endl;
        }
        if (validation.relativeTranslation) {
            std::cout << "RPE RMSE: " << validation.relativeTranslation->rmse << " m, "
                      << validation.relativeRotationRadians->rmse << " rad ("
                      << validation.relativeTranslation->count << " adjacent pose pairs)." << std::endl;
        }
    } catch (const std::invalid_argument& error) {
        std::cerr << "Trajectory validation failed: " << error.what() << std::endl;
        exitCode = 1;
    }

    if (app.renderLoop.joinable()) {
        app.renderLoop.join();
    }
    std::cout << "Plotter finished..." << std::endl;
    return exitCode;
} catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
