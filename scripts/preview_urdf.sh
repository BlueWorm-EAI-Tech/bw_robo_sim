#!/usr/bin/env bash
set -e
SIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${BW_STD_DESCRIPTION_ROOT:-}" ]]; then
  echo 'Set BW_STD_DESCRIPTION_ROOT to the description package root.' >&2
  exit 2
fi
DESCRIPTION_ROOT="$BW_STD_DESCRIPTION_ROOT"
PREVIEW_ROOT="$SIM_ROOT/evidence/urdf_review/ros"
source /opt/ros/humble/setup.bash
if [[ ! -f "$PREVIEW_ROOT/install/share/bw_std_description/package.xml" ]]; then
  colcon --log-base "$PREVIEW_ROOT/log" build \
    --base-paths "$DESCRIPTION_ROOT" \
    --build-base "$PREVIEW_ROOT/build" --install-base "$PREVIEW_ROOT/install" \
    --merge-install --symlink-install --packages-select bw_std_description
fi
source "$PREVIEW_ROOT/install/setup.bash"
# Keep preview-only robot descriptions and joint states off the robot's DDS graph.
export ROS_DOMAIN_ID="${BW_SIM_PREVIEW_DOMAIN_ID:-181}"
export ROS_LOCALHOST_ONLY=1
exec ros2 launch bw_std_description display.launch.py robot_model:=std_v1 "$@"
