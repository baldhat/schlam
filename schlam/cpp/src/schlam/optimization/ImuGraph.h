#pragma once

#include "../ImuPreintegration.h"
#include "../MapTypes.h"

namespace g2o { class SparseOptimizer; }
struct InertialCalibration;

struct InertialGraphFrame {
    KeyFrameId id;
    InertialState state;
    std::optional<ImuPreintegration> fromPrevious;
    int poseVertex = -1;
    int stateVertex = -1;
};

void addInertialFactors(g2o::SparseOptimizer& optimizer, std::span<InertialGraphFrame> frames,
                        const InertialCalibration& calibration, int& nextVertexId);
InertialState getInertialEstimate(const g2o::SparseOptimizer& optimizer, int vertexId);
