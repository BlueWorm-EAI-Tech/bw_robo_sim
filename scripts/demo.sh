#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ " ${*} " != *" --viewer "* ]]; then export MUJOCO_GL="${MUJOCO_GL:-egl}"; fi
exec .venv/bin/python -m bw_robo_sim.demo "$@"
