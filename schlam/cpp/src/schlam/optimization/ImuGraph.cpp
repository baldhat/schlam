#include "ImuGraph.h"

#include "../Map.h"

#include <g2o/core/base_multi_edge.h>
#include <g2o/core/base_unary_edge.h>
#include <g2o/core/base_vertex.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/types/sba/vertex_se3_expmap.h>

namespace {

using Vector9 = Eigen::Matrix<double, 9, 1>;

Vector9 pack(const InertialState& state) {
    Vector9 value;
    value << state.velocity, state.bias.gyro, state.bias.accelerometer;
    return value;
}

class VertexInertialState : public g2o::BaseVertex<9, Vector9> {
public:
    void setToOriginImpl() override { _estimate.setZero(); }
    void oplusImpl(const double* update) override { _estimate += Eigen::Map<const Vector9>(update); }
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    InertialState state() const {
        return {_estimate.head<3>(), {_estimate.segment<3>(3), _estimate.tail<3>()}};
    }
};

class EdgeInertial : public g2o::BaseMultiEdge<15, ImuPreintegration> {
public:
    explicit EdgeInertial(const InertialCalibration& calibration) : calibration_(calibration) { resize(4); }

    void computeError() override {
        const auto& from = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0])->estimate();
        const auto& to = static_cast<const g2o::VertexSE3Expmap*>(_vertices[2])->estimate();
        const auto fromState = static_cast<const VertexInertialState*>(_vertices[1])->state();
        const auto toState = static_cast<const VertexInertialState*>(_vertices[3])->state();
        _error = _measurement.residual(
            imuPoseInMap(from.rotation(), from.translation(), calibration_.cameraToImu), fromState,
            imuPoseInMap(to.rotation(), to.translation(), calibration_.cameraToImu), toState, calibration_.gravity);
    }

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

private:
    const InertialCalibration& calibration_;
};

class EdgeInertialPrior : public g2o::BaseUnaryEdge<9, Vector9, VertexInertialState> {
public:
    void computeError() override {
        _error = static_cast<const VertexInertialState*>(_vertices[0])->estimate() - _measurement;
    }
    void linearizeOplus() override { _jacobianOplusXi.setIdentity(); }
    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }
};

}  // namespace

void addInertialFactors(g2o::SparseOptimizer& optimizer, std::span<InertialGraphFrame> frames,
                        const InertialCalibration& calibration, int& nextVertexId) {
    for (auto& frame : frames) {
        auto* vertex = new VertexInertialState;
        frame.stateVertex = nextVertexId++;
        vertex->setId(frame.stateVertex);
        vertex->setEstimate(pack(frame.state));
        optimizer.addVertex(vertex);
    }

    auto* prior = new EdgeInertialPrior;
    prior->setVertex(0, optimizer.vertex(frames.front().stateVertex));
    prior->setMeasurement(pack(frames.front().state));
    // Keep the finite window anchored with uncertainty in velocity and biases.
    Vector9 standardDeviation;
    standardDeviation << 0.5, 0.5, 0.5, 0.02, 0.02, 0.02, 0.2, 0.2, 0.2;
    prior->setInformation(standardDeviation.cwiseInverse().cwiseAbs2().asDiagonal());
    optimizer.addEdge(prior);

    for (std::size_t i = 1; i < frames.size(); ++i) {
        const auto& previous = frames[i - 1];
        const auto& current = frames[i];
        auto* edge = new EdgeInertial(calibration);
        edge->setVertex(0, optimizer.vertex(previous.poseVertex));
        edge->setVertex(1, optimizer.vertex(previous.stateVertex));
        edge->setVertex(2, optimizer.vertex(current.poseVertex));
        edge->setVertex(3, optimizer.vertex(current.stateVertex));
        edge->setMeasurement(*current.fromPrevious);
        edge->setInformation(current.fromPrevious->information);
        auto* kernel = new g2o::RobustKernelHuber;
        kernel->setDelta(5.0);
        edge->setRobustKernel(kernel);
        optimizer.addEdge(edge);
    }
}

InertialState getInertialEstimate(const g2o::SparseOptimizer& optimizer, int vertexId) {
    return static_cast<const VertexInertialState*>(optimizer.vertex(vertexId))->state();
}
