#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID="${HUSKY_DEMO_DOMAIN:-96}" ROS_LOCALHOST_ONLY=1
export GZ_PARTITION="husky_transformer_stage67_demo_${ROS_DOMAIN_ID}_$$"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ -d /usr/lib/wsl/lib ]]; then
    export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi
exec /usr/bin/python3 bench/transformer_execution/live_demo.py "$@"
