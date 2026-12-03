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
    if (result.imuInitialization) {
        std::cout << "IMU initialization: " << result.imuInitialization->scale
                  << " meters per visual map unit." << std::endl;
    } else if (settings.imu.metricInitialization && app.dataset->hasIMU()) {
        std::cout << "IMU metric initialization did not converge." << std::endl;
    }
    if (settings.imu.metricInitialization && settings.imu.bundleAdjustment && app.dataset->hasIMU()) {
        std::cout << "Visual-inertial local optimizations: " << result.inertialOptimizations << std::endl;
    }

    int exitCode = 0;
    try {
        const auto validation = result.imuInitialization
            ? SchlamValidator(SchlamValidator::Options{.alignment = SchlamValidator::Alignment::SE3}).validate(result)
            : app.validator.validate(result);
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
            if (result.imuInitialization) {
                std::cout << "SE(3)-aligned ATE RMSE: ";
            } else {
                std::cout << "Sim(3) alignment scale: " << validation.scale << "; ATE RMSE: ";
            }
            std::cout << validation.absoluteTranslation->rmse << " m." << std::endl;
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
