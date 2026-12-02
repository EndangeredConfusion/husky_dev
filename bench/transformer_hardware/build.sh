#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/jazzy/setup.bash
export PYTHONNOUSERSITE=1
colcon build --build-base build_hardware --install-base install_hardware \
  --packages-select husky_interfaces husky_transformer_policy husky_transformer_bridge \
  husky_rl husky_localization husky_transformer_hardware
