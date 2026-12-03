#!/usr/bin/env bash
set -eo pipefail

usage() {
    cat <<'EOF'
Usage: run-camera.sh WIDTHxHEIGHT FPS [DEVICE [INPUT_FORMAT]]

DEVICE defaults to /dev/video0 and INPUT_FORMAT defaults to mjpeg.
Choose a supported camera mode that matches the calibration resolution.

Overrides:
  SCHLAM_CAMERA_CONFIG  Camera YAML with dataset.source set to pipe:0
  SCHLAM_BUILD_DIR      ROS 2 build directory, default build/headless/Release
  SCHLAM_CONAN_RUN_ENV  Conan runtime script, default $SCHLAM_BUILD_DIR/generators/conanrun.sh
  SCHLAM_PIXI_MANIFEST  RoboStack workspace, default ~/dev/ros-jazzy/pixi.toml
  ROS_DOMAIN_ID         Default 42
  ROS_AUTOMATIC_DISCOVERY_RANGE  Default SUBNET
EOF
}

fail() {
    printf 'run-camera.sh: %s\n' "$1" >&2
    exit 1
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# < 2 || $# > 4 )); then
    usage >&2
    exit 2
fi

cpp_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
build_dir=${SCHLAM_BUILD_DIR:-$cpp_dir/build/headless/Release}
conan_run_env=${SCHLAM_CONAN_RUN_ENV:-$build_dir/generators/conanrun.sh}
config=${SCHLAM_CAMERA_CONFIG:-$cpp_dir/config/camera.yaml}
device=${3:-/dev/video0}
input_format=${4:-mjpeg}

[[ -x "$build_dir/app" ]] || fail "Build the ROS 2 app or set SCHLAM_BUILD_DIR ($build_dir/app was not found)."
[[ -r "$conan_run_env" ]] || fail "Cannot read Conan runtime script $conan_run_env. Set SCHLAM_CONAN_RUN_ENV if it was generated separately."
[[ -r "$config" ]] || fail "Cannot read camera configuration $config."
ffmpeg_bin=$(command -v ffmpeg) || fail "Install FFmpeg and make it available on PATH."

if [[ -z ${ROS_DISTRO:-} && -z ${AMENT_PREFIX_PATH:-} ]]; then
    pixi_manifest=${SCHLAM_PIXI_MANIFEST:-$HOME/dev/ros-jazzy/pixi.toml}
    if [[ -n ${SCHLAM_PIXI_MANIFEST:-} || -f "$pixi_manifest" ]]; then
        [[ -r "$pixi_manifest" ]] || fail "Cannot read Pixi manifest $pixi_manifest."
        pixi_bin=$(command -v pixi || printf '%s\n' "$HOME/.pixi/bin/pixi")
        [[ -x "$pixi_bin" ]] || fail "Install Pixi or make it available on PATH."
        activation=$("$pixi_bin" shell-hook --shell bash --manifest-path "$pixi_manifest")
        eval "$activation"
    elif [[ -r /opt/ros/jazzy/setup.bash ]]; then
        source /opt/ros/jazzy/setup.bash
    else
        fail "Activate ROS 2 or set SCHLAM_PIXI_MANIFEST to your RoboStack workspace."
    fi
fi

source "$conan_run_env"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-SUBNET}"

"$ffmpeg_bin" -hide_banner -nostdin \
    -f v4l2 -input_format "$input_format" -video_size "$1" -framerate "$2" -i "$device" \
    -map 0:v:0 -c:v copy -f nut -flush_packets 1 pipe:1 |
    "$build_dir/app" "$config"
