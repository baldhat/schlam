#include "Ros2Plotter.hpp"

#include "schlam/SchlamSystem.h"
#include "tft/transformer.hpp"

#include <boost/circular_buffer.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Transform = std::shared_ptr<const tft::RigidTransform3D>;
using PointCloud = sensor_msgs::msg::PointCloud2;
using Path = nav_msgs::msg::Path;

constexpr auto frameInterval = 33ms;
constexpr auto geometryInterval = 200ms;
constexpr std::size_t pendingPathLimit = 1024;
constexpr std::size_t pathHistoryLimit = 8192;
constexpr auto worldFrame = "world";
constexpr auto predictedFrame = "pred/cam0";

struct MapPointRecord {
    float x;
    float y;
    float z;
    std::uint8_t tracked;
    std::array<std::uint8_t, 3> padding{};
};
static_assert(sizeof(MapPointRecord) == 16);

struct FrameData {
    utils::TTimestamp timestamp;
    Eigen::Matrix3d intrinsics = Eigen::Matrix3d::Zero();
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    Transform groundTruthPose;
    Transform predictedPose;
    PlotterStatus status;
    double milliseconds = 0;
};

struct PathSample {
    utils::TTimestamp timestamp;
    Eigen::Vector3d position;
    Transform pose;
};

template<typename T>
void appendBounded(std::deque<T>& items, T item, std::size_t limit) {
    if (items.size() == limit) items.pop_front();
    items.push_back(std::move(item));
}

struct PathUpdate {
    bool reset = false;
    std::vector<PredictedPose> replacement;
    boost::circular_buffer<PathSample> samples{pendingPathLimit};

    void clearHistory() {
        reset = true;
        replacement.clear();
        samples.clear();
    }

    void swap(PathUpdate& other) {
        std::swap(reset, other.reset);
        replacement.swap(other.replacement);
        samples.swap(other.samples);
    }

    void transferTo(PathUpdate& pending) {
        if (std::exchange(reset, false)) {
            pending.reset = true;
            pending.samples.clear();
            pending.replacement.swap(replacement);
            replacement.clear();
        }
        if (pending.samples.empty()) {
            pending.samples.swap(samples);
        } else {
            for (auto& sample : samples) pending.samples.push_back(std::move(sample));
            samples.clear();
        }
        samples.clear();
    }
};

struct MapRegistration {
    const Map* map;
    Transform mapToWorld;
};

struct Batch {
    FrameData frame;
    bool frameReady = false;
    PathUpdate groundTruthPath;
    PathUpdate predictedPath;
    std::optional<MapRegistration> map;

    void swap(Batch& other) {
        std::swap(frame, other.frame);
        std::swap(frameReady, other.frameReady);
        groundTruthPath.swap(other.groundTruthPath);
        predictedPath.swap(other.predictedPath);
        map.swap(other.map);
    }
};

builtin_interfaces::msg::Time toRosTime(utils::TTimestamp timestamp) {
    const auto seconds = std::chrono::floor<std::chrono::seconds>(timestamp);
    builtin_interfaces::msg::Time stamp;
    stamp.sec = seconds.time_since_epoch().count();
    stamp.nanosec = std::chrono::duration_cast<std::chrono::nanoseconds>(timestamp - seconds).count();
    return stamp;
}

geometry_msgs::msg::Quaternion toRosOrientation(const Eigen::Matrix3d& rotation) {
    const Eigen::Quaterniond quaternion = Eigen::Quaterniond(rotation).normalized();
    geometry_msgs::msg::Quaternion result;
    result.x = quaternion.x();
    result.y = quaternion.y();
    result.z = quaternion.z();
    result.w = quaternion.w();
    return result;
}

geometry_msgs::msg::PoseStamped toRosPose(utils::TTimestamp timestamp, const Eigen::Vector3d& position,
                                          const Eigen::Matrix3d& rotation) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = worldFrame;
    pose.header.stamp = toRosTime(timestamp);
    pose.pose.position.x = position.x();
    pose.pose.position.y = position.y();
    pose.pose.position.z = position.z();
    pose.pose.orientation = toRosOrientation(rotation);
    return pose;
}

geometry_msgs::msg::TransformStamped toRosTransform(const tft::RigidTransform3D& pose,
                                                    const builtin_interfaces::msg::Time& stamp) {
    geometry_msgs::msg::TransformStamped transform;
    transform.header.frame_id = pose.mTarget;
    transform.header.stamp = stamp;
    transform.child_frame_id = pose.mSource;
    transform.transform.translation.x = pose.mTranslation.x();
    transform.transform.translation.y = pose.mTranslation.y();
    transform.transform.translation.z = pose.mTranslation.z();
    transform.transform.rotation = toRosOrientation(pose.mRotation);
    return transform;
}

sensor_msgs::msg::PointField pointField(const char* name, std::uint32_t offset, std::uint8_t datatype) {
    sensor_msgs::msg::PointField field;
    field.name = name;
    field.offset = offset;
    field.datatype = datatype;
    field.count = 1;
    return field;
}

PointCloud makeMapCloud() {
    using sensor_msgs::msg::PointField;
    PointCloud cloud;
    cloud.height = 1;
    cloud.is_bigendian = std::endian::native == std::endian::big;
    cloud.is_dense = false;
    cloud.point_step = sizeof(MapPointRecord);
    cloud.fields = {
        pointField("x", offsetof(MapPointRecord, x), PointField::FLOAT32),
        pointField("y", offsetof(MapPointRecord, y), PointField::FLOAT32),
        pointField("z", offsetof(MapPointRecord, z), PointField::FLOAT32),
        pointField("tracked", offsetof(MapPointRecord, tracked), PointField::UINT8)
    };
    return cloud;
}

struct PathHistory {
    std::deque<geometry_msgs::msg::PoseStamped> poses;
    bool dirty = false;

    void apply(PathUpdate& update) {
        if (std::exchange(update.reset, false)) {
            poses.clear();
            dirty = true;
        }
        for (const auto& pose : update.replacement) {
            appendBounded(poses, toRosPose(pose.timestamp, pose.position, pose.rotation), pathHistoryLimit);
        }
        update.replacement.clear();
        for (const auto& sample : update.samples) {
            const Eigen::Matrix3d rotation = sample.pose ? sample.pose->mRotation : Eigen::Matrix3d::Identity();
            appendBounded(poses, toRosPose(sample.timestamp, sample.position, rotation), pathHistoryLimit);
            dirty = true;
        }
        update.samples.clear();
    }
};
}

struct Ros2Plotter::Impl {
    explicit Impl(std::shared_ptr<tft::Transformer> transformer, int argc, char** argv)
        : transformer(std::move(transformer)), context(std::make_shared<rclcpp::Context>()) {
        context->init(argc, argv);
        node = std::make_shared<rclcpp::Node>("schlam_plotter", rclcpp::NodeOptions().context(context));
        const auto snapshotQos = rclcpp::QoS(1).reliable().transient_local();
        const auto streamQos = rclcpp::QoS(1).best_effort();
        points = node->create_publisher<PointCloud>("/points", snapshotQos);
        keyframes = node->create_publisher<Path>("/keyframes", snapshotQos);
        cameraPath = node->create_publisher<Path>("/camera_path", snapshotQos);
        metricPose = node->create_publisher<geometry_msgs::msg::PoseStamped>("/schlam/metric_pose",
            rclcpp::QoS(1).best_effort().lifespan(rclcpp::Duration(std::chrono::milliseconds(250))));
        groundTruthPath = node->create_publisher<Path>("/gt_path", snapshotQos);
        cameraInfo = node->create_publisher<sensor_msgs::msg::CameraInfo>("/camera/camera_info", snapshotQos);
        transforms = node->create_publisher<tf2_msgs::msg::TFMessage>("/tf", rclcpp::QoS(100));
        staticTransforms = node->create_publisher<tf2_msgs::msg::TFMessage>("/tf_static", snapshotQos);
        diagnostics = node->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", snapshotQos);
        timestamp = node->create_publisher<builtin_interfaces::msg::Time>("/schlam/timestamp", streamQos);
        frameTime = node->create_publisher<std_msgs::msg::Float64>("/schlam/frame_time_ms", streamQos);
    }

    // Plotter callbacks run on the SLAM thread. The worker takes the mailbox
    // only to swap buffers. All message construction and publishing happen afterward.
    void submit() {
        if (std::exchange(staged.frameReady, false)) {
            std::swap(staged.frame, pending.frame);
            pending.frameReady = true;
        }
        staged.groundTruthPath.transferTo(pending.groundTruthPath);
        staged.predictedPath.transferTo(pending.predictedPath);
        if (staged.map) pending.map = std::exchange(staged.map, std::nullopt);
    }

    void addPathPosition(PathUpdate& path, const Eigen::Vector3d& position, const Transform& pose) {
        // A transform lookup can round the same camera center through an inverse.
        const bool samePosition = pose && (pose->mTranslation - position).squaredNorm() <= 1e-12;
        path.samples.push_back({staged.frame.timestamp, position, samePosition ? pose : nullptr});
    }

    template<typename Message>
    bool publish(rclcpp::Publisher<Message>& publisher, const Message& message) {
        try {
            publisher.publish(message);
            return true;
        } catch (const rclcpp::exceptions::RCLError& error) {
            if (context->is_valid()) {
                RCLCPP_WARN_THROTTLE(node->get_logger(), warningClock, 5000,
                    "ROS 2 plotter could not publish %s: %s", publisher.get_topic_name(), error.what());
            }
            return false;
        }
    }

    void publishPath(PathHistory& history, rclcpp::Publisher<Path>& publisher,
                     const std_msgs::msg::Header& header) {
        if (!history.dirty) return;
        pathMessage.header = header;
        pathMessage.poses.assign(history.poses.begin(), history.poses.end());
        history.dirty = !publish(publisher, pathMessage);
    }

    void publishStatus(const FrameData& frame, const builtin_interfaces::msg::Time& stamp) {
        using DiagnosticStatus = diagnostic_msgs::msg::DiagnosticStatus;
        diagnostic_msgs::msg::DiagnosticArray message;
        message.header.stamp = stamp;
        auto& status = message.status.emplace_back();
        status.name = "Schlam tracking";
        status.message = trackingStateName(frame.status.state);
        switch (frame.status.state) {
            case TrackingState::INITIALIZING: status.level = DiagnosticStatus::WARN; break;
            case TrackingState::TRACKING: status.level = DiagnosticStatus::OK; break;
            case TrackingState::LOST: status.level = DiagnosticStatus::ERROR; break;
        }
        const auto addValue = [&status](const char* key, std::string value) {
            auto& field = status.values.emplace_back();
            field.key = key;
            field.value = std::move(value);
        };
        status.values.reserve(7);
        addValue("metric_tracking", frame.status.metricTracking ? "true" : "false");
        addValue("tracked_points", std::to_string(frame.status.map.trackedPoints));
        addValue("map_points", std::to_string(frame.status.map.points));
        addValue("keyframes", std::to_string(frame.status.map.keyFrames));
        addValue("candidate_matches", std::to_string(frame.status.candidateMatches));
        addValue("processed_frames", std::to_string(frame.status.processedFrames));
        addValue("frame_time_ms", std::to_string(frame.milliseconds));
        publish(*diagnostics, message);
    }

    void publishFrame(const FrameData& frame) {
        const auto stamp = toRosTime(frame.timestamp);
        publish(*timestamp, stamp);
        std_msgs::msg::Float64 elapsed;
        elapsed.data = frame.milliseconds;
        publish(*frameTime, elapsed);
        publishStatus(frame, stamp);
        if (frame.status.metricTracking && cameraToImu && frame.predictedPose) {
            const auto& camera = *frame.predictedPose;
            const Eigen::Matrix3d rotation = camera.mRotation * cameraToImu->mRotation.transpose();
            const Eigen::Vector3d translation = camera.mTranslation - rotation * cameraToImu->mTranslation;
            publish(*metricPose, toRosPose(frame.timestamp, translation, rotation));
        }

        tf2_msgs::msg::TFMessage tf;
        if (frame.groundTruthPose) {
            const auto& cameraToWorld = *frame.groundTruthPose;
            if (cameraToImu && cameraToImu->mSource == cameraToWorld.mSource) {
                // cameraToWorld = imuToWorld * cameraToImu.
                const Eigen::Matrix3d rotation = cameraToWorld.mRotation * cameraToImu->mRotation.transpose();
                const Eigen::Vector3d translation = cameraToWorld.mTranslation - rotation * cameraToImu->mTranslation;
                const tft::RigidTransform3D imuToWorld(cameraToImu->mTarget, cameraToWorld.mTarget,
                                                     rotation, translation);
                tf.transforms.push_back(toRosTransform(imuToWorld, stamp));
            } else {
                tf.transforms.push_back(toRosTransform(cameraToWorld, stamp));
            }
        }
        if (frame.predictedPose) tf.transforms.push_back(toRosTransform(*frame.predictedPose, stamp));
        if (!tf.transforms.empty()) publish(*transforms, tf);

        sensor_msgs::msg::CameraInfo info;
        info.header.stamp = stamp;
        info.header.frame_id = frame.predictedPose ? frame.predictedPose->mSource :
            frame.groundTruthPose ? frame.groundTruthPose->mSource : predictedFrame;
        if (frame.width > 0 && frame.height > 0) {
            info.width = frame.width;
            info.height = frame.height;
            info.distortion_model = "plumb_bob";
            info.d.resize(5, 0.0);
            for (std::size_t row = 0; row < 3; ++row) {
                info.r[row * 3 + row] = 1;
                for (std::size_t column = 0; column < 3; ++column) {
                    info.k[row * 3 + column] = frame.intrinsics(row, column);
                    info.p[row * 4 + column] = frame.intrinsics(row, column);
                }
            }
            publish(*cameraInfo, info);
        }
    }

    void publishMap(const MapRegistration& registration, std_msgs::msg::Header header) {
        pathMessage.poses.clear();
        mapCloud.width = 0;
        mapCloud.row_step = 0;
        if (registration.map) {
            if (!registration.map->tryGetGeometrySnapshot(mapSnapshot)) return;
            if (mapSnapshot.trackingTimestamp) header.stamp = toRosTime(*mapSnapshot.trackingTimestamp);
            const auto& mapToWorld = *registration.mapToWorld;
            mapCloud.width = mapSnapshot.points.size();
            mapCloud.row_step = mapCloud.width * mapCloud.point_step;
            mapCloud.data.resize(mapCloud.row_step);
            auto* destination = mapCloud.data.data();
            for (const auto& [position, tracked] : mapSnapshot.points) {
                const Eigen::Vector3f world = (mapToWorld.mRotation * position + mapToWorld.mTranslation).cast<float>();
                const MapPointRecord record{world.x(), world.y(), world.z(), static_cast<std::uint8_t>(tracked)};
                std::memcpy(destination, &record, sizeof(record));
                destination += sizeof(record);
            }

            pathMessage.poses.reserve(mapSnapshot.keyFrames.size());
            for (const auto& keyFrame : mapSnapshot.keyFrames) {
                if (!keyFrame.mapToCamera) continue;
                const auto& mapToCamera = *keyFrame.mapToCamera;
                const Eigen::Matrix3d cameraToWorld = mapToWorld.mRotation * mapToCamera.mRotation.transpose();
                const Eigen::Vector3d position = mapToWorld.mTranslation - cameraToWorld * mapToCamera.mTranslation;
                pathMessage.poses.push_back(toRosPose(keyFrame.timestamp, position, cameraToWorld));
            }
        } else {
            mapCloud.data.clear();
        }
        mapCloud.header = header;
        const bool publishedPoints = publish(*points, mapCloud);
        pathMessage.header = header;
        if (!publish(*keyframes, pathMessage) || !publishedPoints) mapSnapshot.revision.reset();
    }

    void publishLoop(std::stop_token stop) {
        Batch batch;
        PathHistory groundTruthHistory;
        PathHistory predictedHistory;
        std::optional<MapRegistration> map;
        auto nextGeometry = Clock::time_point::min();
        std_msgs::msg::Header worldHeader;
        worldHeader.frame_id = worldFrame;

        bool calibrationPublished = !cameraToImu;
        try {
            while (context->is_valid()) {
                const auto start = Clock::now();
                const bool final = stop.stop_requested();
                if (!calibrationPublished) {
                    tf2_msgs::msg::TFMessage tf;
                    tf.transforms.push_back(toRosTransform(*cameraToImu, builtin_interfaces::msg::Time{}));
                    calibrationPublished = publish(*staticTransforms, tf);
                }
                {
                    std::lock_guard lock(mailbox);
                    batch.swap(pending);
                }
                if (std::exchange(batch.frameReady, false)) {
                    publishFrame(batch.frame);
                    worldHeader.stamp = toRosTime(batch.frame.timestamp);
                }
                if (batch.map) {
                    map = std::exchange(batch.map, std::nullopt);
                    mapSnapshot.revision.reset();
                }
                groundTruthHistory.apply(batch.groundTruthPath);
                predictedHistory.apply(batch.predictedPath);
                if (final || start >= nextGeometry) {
                    publishPath(groundTruthHistory, *groundTruthPath, worldHeader);
                    publishPath(predictedHistory, *cameraPath, worldHeader);
                    if (map) publishMap(*map, worldHeader);
                    nextGeometry = start + geometryInterval;
                }
                if (final) break;
                std::this_thread::sleep_until(start + frameInterval);
            }
        } catch (const std::exception& error) {
            if (context->is_valid()) RCLCPP_ERROR(node->get_logger(), "ROS 2 plotter stopped: %s", error.what());
        }
        quit.store(true, std::memory_order_relaxed);
    }

    std::shared_ptr<tft::Transformer> transformer;
    Transform cameraToImu;
    rclcpp::Context::SharedPtr context;
    rclcpp::Node::SharedPtr node;
    rclcpp::Clock warningClock{RCL_STEADY_TIME};
    rclcpp::Publisher<PointCloud>::SharedPtr points;
    rclcpp::Publisher<Path>::SharedPtr keyframes, cameraPath, groundTruthPath;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr metricPose;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr cameraInfo;
    rclcpp::Publisher<tf2_msgs::msg::TFMessage>::SharedPtr transforms, staticTransforms;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics;
    rclcpp::Publisher<builtin_interfaces::msg::Time>::SharedPtr timestamp;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr frameTime;

    Batch staged;
    std::mutex mailbox;
    Batch pending;
    PointCloud mapCloud = makeMapCloud();
    Path pathMessage;
    MapGeometrySnapshot mapSnapshot;
    std::atomic<bool> quit{false};
    std::jthread worker;
};

Ros2Plotter::Ros2Plotter(std::shared_ptr<tft::Transformer> transformer, int argc, char** argv)
    : mImpl(std::make_unique<Impl>(std::move(transformer), argc, argv)) {}

Ros2Plotter::~Ros2Plotter() {
    finish();
}

bool Ros2Plotter::shouldQuit() const {
    return mImpl->quit.load(std::memory_order_relaxed);
}

void Ros2Plotter::setMap(const Map* map) {
    Transform mapToWorld = map ? mImpl->transformer->findTransform(map->mFrame, worldFrame) : nullptr;
    if (map && !mapToWorld) throw std::invalid_argument("Cannot visualize a map without its world transform");
    mImpl->staged.map = MapRegistration{map, std::move(mapToWorld)};
}

void Ros2Plotter::setCameraToImu(std::shared_ptr<const tft::RigidTransform3D> calibration) {
    mImpl->cameraToImu = std::move(calibration);
}

void Ros2Plotter::updateFrustum(std::shared_ptr<ImageData> image,
                                std::shared_ptr<tft::RigidTransform3D> predictedPose) {
    auto& frame = mImpl->staged.frame;
    if (image && frame.width == 0) {
        frame.width = image->mImage.cols;
        frame.height = image->mImage.rows;
        frame.intrinsics = image->mIntrinsics;
        frame.groundTruthPose = mImpl->transformer->findTransform(image->mCoordinateFrame, worldFrame);
    }
    frame.predictedPose = std::move(predictedPose);
}

void Ros2Plotter::updateTimestamp(const utils::TTimestamp& timestamp) {
    auto& frame = mImpl->staged.frame;
    mImpl->staged.frameReady = false;
    frame.timestamp = timestamp;
    frame.width = 0;
    frame.height = 0;
    frame.groundTruthPose.reset();
    frame.predictedPose.reset();
}

void Ros2Plotter::recordFrameTime(Clock::duration elapsed) {
    mImpl->staged.frame.milliseconds = std::chrono::duration<double, std::milli>(elapsed).count();
    mImpl->staged.frameReady = true;
    std::unique_lock lock(mImpl->mailbox, std::try_to_lock);
    if (lock.owns_lock()) mImpl->submit();
}

void Ros2Plotter::updateStatus(const PlotterStatus& status) {
    mImpl->staged.frame.status = status;
}

void Ros2Plotter::resetCameraPaths(const Eigen::Vector3d& reference) {
    auto& staged = mImpl->staged;
    staged.groundTruthPath.clearHistory();
    staged.predictedPath.clearHistory();
    addGroundTruthCameraPosition(reference);
    mImpl->addPathPosition(staged.predictedPath, reference, staged.frame.groundTruthPose);
}

void Ros2Plotter::replacePredictedCameraPath(std::span<const PredictedPose> poses) {
    auto& predicted = mImpl->staged.predictedPath;
    predicted.clearHistory();
    poses = poses.last(std::min(poses.size(), pathHistoryLimit));
    predicted.replacement.assign(poses.begin(), poses.end());
}

void Ros2Plotter::addGroundTruthCameraPosition(const Eigen::Vector3d& position) {
    mImpl->addPathPosition(mImpl->staged.groundTruthPath, position, mImpl->staged.frame.groundTruthPose);
}

void Ros2Plotter::addPredictedCameraPosition(const Eigen::Vector3d& position) {
    mImpl->addPathPosition(mImpl->staged.predictedPath, position, mImpl->staged.frame.predictedPose);
}

void Ros2Plotter::run() {
    if (!mImpl->worker.joinable()) {
        mImpl->worker = std::jthread([impl = mImpl.get()](std::stop_token stop) { impl->publishLoop(stop); });
    }
}

void Ros2Plotter::finish() noexcept {
    if (!mImpl->worker.joinable()) return;
    {
        std::lock_guard lock(mImpl->mailbox);
        mImpl->submit();
    }
    mImpl->worker.request_stop();
    mImpl->worker.join();
}
