#pragma once

#include "data/DatasetInterface.hpp"
#include "schlam/MotionModel.h"
#include "schlam/SchlamValidator.h"

#include <thread>

struct SchlamApp {
    std::shared_ptr<DatasetInterface> dataset;
    std::unique_ptr<MotionModel> motionModel;
    std::unique_ptr<SchlamSystem> system;
    SchlamValidator validator;
    // Join the viewer before destroying the system that owns its map.
    std::jthread renderLoop;
};

std::string appConfigPath(int argc, char** argv);
SchlamApp makeSchlamApp(const schlam::config::Config& settings, int argc, char** argv);
