![3D Path and Map Reconstruction](doc/screenshot2.png)

# schlam

A from-scratch visual(-inertial) SLAM playground. The core building blocks of a SLAM frontend — feature detection, matching, RANSAC-based pose estimation, and bundle adjustment — are implemented by hand rather than taken off the shelf, in two parallel implementations:

- **C++** (`schlam/cpp`): the main pipeline, supporting the [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) and KITTI Odometry, with Pangolin, ROS 2, and headless plotter options.
- **Python** (`schlam/python`): a PyTorch-based prototyping ground with IMU preintegration, pyceres bundle adjustment, and ROS 2 visualization. Supports EuRoC MAV and KITTI Odometry.

## C++ pipeline

The main executable (`src/main.cpp`) runs a frame-to-frame visual odometry loop:

1. **Data loading** (`src/data`) — threaded EuRoC MAV and KITTI Odometry loaders, selected through the application YAML config. MAV also loads IMU samples and sensor calibration.
2. **Feature detection** (`src/schlam`) — custom FAST and ORB detectors with a quadtree (`QuadTreeNode`) for spatially even keypoint distribution.
3. **Matching** (`Matcher`) — windowed descriptor matching between consecutive frames.
4. **Initial reconstruction** (`Ransac`) — essential matrix estimation with RANSAC, pose recovery, and point triangulation.
5. **Optimization** (`Optimizer`) — two-view bundle adjustment over poses and landmarks using [g2o](https://github.com/RainerKuemmerle/g2o) (Levenberg-Marquardt with Huber kernels).
6. **Visualization** (`src/plotting`) — interactive Pangolin viewer, ROS 2 publishing for RViz and telemetry consumers, and `DummyPlotter` for headless runs.

`src/tft` is a small transform-tree library ("tf for the rest of us") for registering and chaining rigid 3D transforms between named coordinate frames (`imu`, `cam0`, `world`, ...).

### Building

The C++ project uses C++23, CMake 3.23 or newer, and Conan 2.24.0. CI uses GCC/G++ 14. Pangolin and g2o are built through the local [Conan recipes](schlam/cpp/recipes/README.md); `conan.lock` pins dependency recipe revisions.

On Ubuntu 24.04, install the [complete system package list](schlam/cpp/recipes/system-packages-ubuntu.txt). This includes the build and graphics dependencies and the system libraries required by the locked Conan recipes for Xorg, keyboard data, VA-API, and VDPAU:

```bash
sudo apt-get update
xargs -r -a schlam/cpp/recipes/system-packages-ubuntu.txt sudo apt-get install -y
```

From the repository root, install Conan in a Python virtual environment and build:

```bash
python3 -m venv .venv-conan
source .venv-conan/bin/activate
python -m pip install conan==2.24.0

export CC=gcc-14
export CXX=g++-14
cd schlam/cpp
conan profile detect --force
conan create recipes/g2o -s build_type=Release -s compiler.cppstd=23 --lockfile=conan.lock --build=missing -c tools.build:jobs="$(nproc)"
conan create recipes/pangolin -s build_type=Release -s compiler.cppstd=23 --lockfile=conan.lock --build=missing -c tools.build:jobs="$(nproc)"
conan install . -s build_type=Release -s compiler.cppstd=23 --lockfile=conan.lock --build=missing -c tools.build:jobs="$(nproc)"
cmake -S . -B build/Release -DCMAKE_TOOLCHAIN_FILE="$PWD/build/Release/generators/conan_toolchain.cmake" -DCMAKE_BUILD_TYPE=Release
source build/Release/generators/conanrun.sh
cmake --build build/Release --parallel "$(nproc)"
ctest --test-dir build/Release --output-on-failure
```

Replace `Release` with `Debug` throughout to build and test Debug. `conan profile detect --force` replaces the default Conan profile; keep an existing custom profile if you already use one.

Use the Conan option `-o '&:with_pangolin=False'` to build a headless `app`. [Build instructions for the headless variant](schlam/cpp/recipes/README.md#building-without-pangolin).

### Running

Run these commands from `schlam/cpp`. In each new shell, first run `source build/Release/generators/conanrun.sh` so shared libraries resolve from Conan. This activation is also required during the build because GoogleTest runs the test binary to discover tests. Pass a YAML config as the executable's argument to select the dataset, sequence, plotter, and component parameters:

| Config | Dataset and sequence | Plotter |
| --- | --- | --- |
| [`config/mav.yaml`](schlam/cpp/config/mav.yaml) | EuRoC MAV, `V1_02_medium` | `PangolinPlotter` |
| [`config/mav_headless.yaml`](schlam/cpp/config/mav_headless.yaml) | EuRoC MAV, `V1_02_medium` | `DummyPlotter` |
| [`config/kitti.yaml`](schlam/cpp/config/kitti.yaml) | KITTI Odometry, `00` | `PangolinPlotter` |
| [`config/kitti_headless.yaml`](schlam/cpp/config/kitti_headless.yaml) | KITTI Odometry, `00` | `DummyPlotter` |

For MAV, set `MAV_PATH` to the directory containing the sequence directories. The loader reads `$MAV_PATH/<dataset.sequence>/mav0`, including `cam0/`, `imu0/`, and `state_groundtruth_estimate0/`:

```bash
export MAV_PATH=/path/to/euroc
build/Release/app config/mav.yaml
# Run without a display or rendering thread:
build/Release/app config/mav_headless.yaml
```

For KITTI, set `KITTI_PATH` to the directory containing the extracted `data_odometry_gray`, `data_odometry_calib`, and `data_odometry_poses` directories:

```bash
export KITTI_PATH=/path/to/kitti
build/Release/app config/kitti.yaml
```

With no argument, `app` uses `config/mav.yaml`. Edit `dataset.sequence` in the selected config to run another sequence. The `tft` executable runs the transform-tree visualization on its own.

### ORB feature coverage

The feature budget is applied per pyramid level. When subdividing the image
would exceed that budget, each occupied parent region keeps its best corner
before the remaining slots are assigned by score. Set
`features.fastMinimumThreshold` below `features.fastThreshold` to retry empty
30-pixel cells at the lower threshold. The KITTI configurations use
`features.preserveSpatialCoverage: false` to retain score-based pruning. The
coverage-first selector lost tracking late in the sequence 00 replay.

### EuRoC IMU

Add these settings to a MAV config to enable gyro-assisted projection matching,
metric initialization, and visual–inertial local bundle adjustment:

```yaml
imu:
  gyroPrediction: true
  metricInitialization: true
  bundleAdjustment: true
  localKeyframes: 6
  maximumSampleGapMs: 25.0
```

Gyro prediction and metric initialization can be enabled independently. Gyro prediction
falls back to the visual motion model if samples have a gap or the predicted pose
fails to yield enough inliers. Metric initialization uses an initial window of
visual poses and IMU measurements to recover scale, gravity, velocity, and bias.
In this mode, ground truth is reserved for visualization and evaluation. Until
the initializer succeeds, tracking uses visual map units. Once it succeeds, the
returned map and path use meters and validation uses SE(3) alignment. Local bundle
adjustment combines visual reprojection with preintegrated IMU measurements
between consecutive keyframes. Tracking uses the refined gyro bias for rotation
prediction and can retry matching with a pose propagated from the optimized
velocity and biases. After local mapping finishes, the reported trajectory
includes the optimized keyframe poses and interpolates their corrections across
the intervening tracked poses. An IMU gap breaks the chain. Set `bundleAdjustment: false`
for metric initialization with visual-only bundle adjustment.
Datasets without IMU data, including KITTI Odometry, use visual tracking and
their normal pose initialization even if the IMU options are enabled.
Projection matching uses each landmark's reference distance and ORB octave to
predict its scale, filter candidate octaves, and adjust the search radius.
When projection matching fails, tracking can recover landmarks using optical flow
from the last accepted image or descriptor matching against the map. A recovered
pose must pass geometric verification. The setting
`tracking.consecutiveMissesBeforeLost` controls how many consecutive missed frames
can accumulate before the tracker enters `LOST` when matches remain insufficient.

### ROS 2 plotter

Install the ROS 2 development packages for `rclcpp`, `diagnostic_msgs`, `nav_msgs`, `sensor_msgs`, and `tf2_msgs`. Source the ROS 2 environment before configuring CMake and before running the app. For example, with ROS 2 Jazzy and the existing headless Conan build, run these commands from `schlam/cpp`:

```bash
source /opt/ros/jazzy/setup.bash
cmake --preset conan-headless-release -DSCHLAM_WITH_ROS2=ON
source build/headless/Release/generators/conanrun.sh
cmake --build --preset conan-headless-release --parallel
```

In the YAML config for your dataset, set `plotter.type` to `Ros2Plotter`, then pass that config to `app`. Standard ROS arguments can follow the config. In RViz, use `world` as the fixed frame.

| Topic | ROS 2 type | Contents |
| --- | --- | --- |
| `/points` | `sensor_msgs/msg/PointCloud2` | World coordinates as FLOAT32 `x`, `y`, and `z`, plus a UINT8 `tracked` field |
| `/keyframes` | `nav_msgs/msg/Path` | Optimized keyframe poses in world coordinates, ordered by keyframe ID |
| `/camera_path`, `/gt_path` | `nav_msgs/msg/Path` | Predicted and available ground-truth camera trajectories |
| `/tf` | `tf2_msgs/msg/TFMessage` | Predicted camera and available ground-truth poses relative to `world` |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | Camera pose in the IMU frame for datasets with IMU calibration |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Camera intrinsics and dimensions |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Tracking state, tracked and total map points, candidate matches, keyframes, processed frames, and frame time |
| `/schlam/timestamp` | `builtin_interfaces/msg/Time` | Dataset timestamp of the published frame |
| `/schlam/frame_time_ms` | `std_msgs/msg/Float64` | Frame processing duration in milliseconds |

The cloud timestamp identifies the frame used for the `tracked` flags. A value of `1` means the frame accepted that point as an inlier. A rejected frame clears the flags, and the frame that initializes the map marks its initial inlier landmarks.

Map, keyframe, path, camera info, static TF, and diagnostic topics use reliable, transient-local QoS with depth 1. The `/schlam/*` streams use best-effort QoS with depth 1. Camera publishing is limited to calibration, dimensions, and poses. With EuRoC, the TF chain is `world → gt/body → gt/cam0`. Add a TF display in RViz to visualize the calibrated IMU and camera frames.

The worker publishes the latest frame at up to about 30 Hz and updated maps and paths at up to 5 Hz. The handoff can coalesce intermediate frames under load and buffers up to 1,024 pending samples per path. Each published trajectory retains the most recent 8,192 samples. The worker flushes pending updates after local mapping finishes.

The Pangolin status bar and headless console also report tracking state, tracked and total map points, candidate matches, keyframes, and processed frames.

### Live camera

Install `ffmpeg` and `v4l-utils` on the camera host and build the headless app with `SCHLAM_WITH_ROS2=ON`. Use `v4l2-ctl --list-devices` and `v4l2-ctl -d /dev/video0 --list-formats-ext` to select a supported camera mode. Set `calibrationFile` in [config/camera.yaml](schlam/cpp/config/camera.yaml) to the camera calibration and use its resolution when starting the launcher.

```bash
./schlam/cpp/run-camera.sh 640x480 30 /dev/video0 mjpeg
```

The [launcher](schlam/cpp/run-camera.sh) uses the active ROS 2 environment, activates RoboStack from `~/dev/ros-jazzy/pixi.toml`, or sources `/opt/ros/jazzy/setup.bash`, in that order. It loads the Conan runtime and pipes the camera frames into Schlam without re-encoding. Start the visualizer with the same `ROS_DOMAIN_ID` and discovery range. The launcher defaults to `42` and `SUBNET`. Run it with `--help` to see the workspace, build, and config overrides.

### Run results

`SchlamSystem::run()` returns an owned `SchlamResult` after queued local mapping work finishes:

```cpp
const SchlamResult result = schlamSystem.run();
```

| Field | Contents |
| --- | --- |
| `mapPoints` | Latest map point positions as `std::vector<Eigen::Vector3d>`, transformed into world coordinates |
| `predictedPath` | Accepted online camera poses; each `PredictedPose` has a dataset `timestamp`, camera-to-world `rotation`, and world `position` |
| `averageFrameRate` | Processed frames divided by total frame processing time in seconds; excludes viewer pauses and the final mapping wait |

The path includes the reference pose once initialization succeeds and each subsequently accepted pose. Map points and the path are empty if initialization never succeeds. An empty dataset returns zero FPS. Tracking loss returns the map and accepted path accumulated so far. The returned path records online estimates; later bundle adjustment can refine the map without rewriting earlier path poses.

### GitHub Actions

The [C++ workflow](.github/workflows/cpp.yml) runs a Debug and Release matrix:

| Trigger | Runner | Ordered stages |
| --- | --- | --- |
| Every push | Self hosted Linux x64 (`self-hosted`, `linux`, `x64` labels) | Debug: build → run tests; Release: build → run tests → validate MAV and KITTI headlessly |
| Pull request | GitHub hosted Ubuntu 24.04 | Build → run tests |

Install the system dependencies listed above on the self hosted runner. The workflow installs Conan and selects Python 3.12. The runner's service account must be able to read the installed MAV dataset at `/home/baldhat/data/mav/vicon_room1/V1_02_medium/mav0` and KITTI at `/home/baldhat/data/kitti`. The job defaults to `MAV_PATH=/home/baldhat/data/mav/vicon_room1` and `KITTI_PATH=/home/baldhat/data/kitti`; Actions repository variables named `MAV_PATH` and `KITTI_PATH` override these paths. Release runs both `config/mav_headless.yaml` and `config/kitti_headless.yaml`, each with a 30-minute timeout, even if the first fails. The job summary reports validation status, coverage, scale, ATE/RPE RMSEs, FPS, and dataset percentage processed for each config. Full application output is available in the headless step's job log. Log files and config copies remain under `build/validation` on the runner. An application error, timeout, or unsuccessful/missing validation fails the step after both runs finish.

Conan uses the runner account's persistent cache, normally `~/.conan2` (or `CONAN_HOME` when configured). `--build=missing` reuses matching g2o and Pangolin binaries on later pushes. Debug and Release need separate binaries; changes to recipes, dependencies, or compiler settings can require rebuilding. Separate runner machines or accounts have separate caches unless configured otherwise.

Self hosted builds use all processors reported by `nproc`. GitHub hosted PR builds use two build jobs to limit memory use. Fresh hosted runners build the local packages from source; no private Conan remote or credentials are required.


## Python pipeline

The Python implementation (`schlam/python/main.py`) mirrors the C++ pipeline but adds:

- **IMU preintegration** (`imu_calc.py`) between camera frames.
- **Sliding-window local bundle adjustment** (`local_bundle_adjustment.py`) over the last N frames using pyceres.
- **Matching** via FLANN or pyramidal Lucas-Kanade optical flow (`matcher.py`).
- **ROS 2 visualization** (`visualizer.py`) publishing camera path, point cloud, and TF frames (view with RViz).

Install dependencies with Poetry (a working ROS 2 installation with `rclpy`/`tf2_ros` is required separately):

```bash
poetry install
```

Set the dataset path and run:

```bash
export KITTI_ODOMETRY_PATH=/path/to/KittiOdometry
python schlam/python/main.py
```

## Repository layout

```
schlam/
├── cpp/
│   ├── src/
│   │   ├── schlam/     # Feature detection, matching, RANSAC, optimization
│   │   ├── config/     # Application config parser and component settings
│   │   ├── data/       # EuRoC MAV and KITTI dataset loading
│   │   ├── tft/        # Rigid transform tree
│   │   └── plotting/   # Pangolin visualization
│   ├── tests/          # GTest unit tests
│   ├── config/         # MAV, KITTI, and headless YAML configs
│   ├── recipes/        # Pinned g2o and Pangolin Conan recipes
│   ├── conanfile.py     # Conan dependencies and build options
│   └── conan.lock       # Dependency recipe revisions
└── python/             # PyTorch/pyceres prototype pipeline
```
