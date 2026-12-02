#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source /home/jetson/husky_ws/install_hardware/setup.bash
export PYTHONNOUSERSITE=1
export ROS_DOMAIN_ID=0
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
unset ROS_LOCALHOST_ONLY
exec /usr/bin/python3 /home/jetson/husky_ws/bench/transformer_hardware/gps_supervisor.py
