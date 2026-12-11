# Historical setup (superseded)

For the current 86 Field laptop simulation and live commands, see the [demo guide](demo/README.md).


Retained for reference. Use the root README and current bench guides for deployment.

## Transformer interface (Jetson, stages 0–1 and 3–4)

The isolated ROS/GPU interface is in `src/husky_transformer_bridge` and
`src/husky_transformer_policy`. See [deployment and tests](docs/transformer/README.md)
and the [input contract](docs/transformer/CONTRACT.txt).
It does not subscribe to live odometry or issue navigation/velocity commands yet.
Transactional history and a paced, isolated ROS/GPU recorded replay are available.
Live state adaptation and calibration remain outstanding.
Weights, the GPU environment and runtime logs stay in `~/transformer_deployment`.

See the [GPS reception and NavFn/A* bench](bench/gps_navfn/README.md) for setup, rerun commands and recorded results.

The sections below describe the earlier robot/DQN setup; their launch and velocity
examples are not the Transformer smoke-test procedure or the current upgraded
robot's velocity interface.

robot: a200-balto


(mdns is set up such that)


`ssh <username>@a200-balto.local`
works while on the OARBOT networks.


the UWB configured
`lrwxrwxrwx 1 root root 13 Apr  2 18:32 usb-SEGGER_J-Link_000760168714-if00 -> ../../ttyACM0`

map of lab:
<img width="509" height="509" alt="image" src="https://github.com/user-attachments/assets/5dfee510-45ea-4d4c-993d-df247aa27079" />

Anchor positions can be configured via:
`~/config/uwb_locations.yaml`
The anchor ID is whatever the anchor thinks it is. If an anchor is publishing that is not in this map wherever the anchor thinks it is (what it's firmware was configured to) will be used instead. This may be very wrong as many of the anchors are set to some pretty random locations.


publish twist:
`ros2 topic pub /a200_1201/cmd_vel geometry_msgs/msg/Twist "{linear: {x: .1, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}" -r 20`

start ekf:
`ros2 run husky_localization ekf`

start uwb reader:
`ros2 run husky_localization uwb_pub --ros-args -p uwb_port:=/dev/serial/by-id/usb-SEGGER_J-Link_000760168714-if00`


## RL Pipeline

Pipeline:
```
EKF -> Discretizer -> RL Policy -> A* -> Controller -> Motors
                          ^
                    Lambda Node
```

All RL-side nodes live in `src/husky_rl/`. Build order:
```
colcon build --packages-select husky_interfaces
colcon build --packages-select husky_rl husky_control
```

**Launch (fixed lambda):**
```
ros2 launch husky_rl rl.launch.py adaptive:=false fixed_lambda:="[1,2,2,9]"
```

**Launch (adaptive lambda / Algo 2):**
```
ros2 launch husky_rl rl.launch.py adaptive:=true
```

This starts five nodes: `discretizer`, `lambda_node`, `rl_policy`, `astar_node`,
and `point_controller`. The Discretizer deliberately publishes nothing while
`cell_size_m` is left at its safe default of `0.0`.

Before enabling the full pipeline, measure the grid geometry and launch with:
```
ros2 launch husky_rl rl.launch.py \
  cell_size_m:=<metres_per_cell> \
  origin_x_m:=<grid_origin_x> \
  origin_y_m:=<grid_origin_y> \
  invert_y_axis:=false
```

### Topics

| Topic                | Type                             | Publisher        | Subscriber                         |
| -------------------- | -------------------------------- | ---------------- | ---------------------------------- |
| `/agent_grid_cell`   | `husky_interfaces/GridCell`      | Discretizer      | rl_policy, lambda_node, astar_node |
| `/lambda_values`     | `std_msgs/Float32MultiArray`     | lambda_node      | rl_policy                          |
| `/rl_goal`           | `husky_interfaces/GridCell`      | rl_policy        | astar_node                         |
| `/rl_goal_index`     | `std_msgs/Int32`                 | rl_policy        | debug                              |
| `/rl_path`           | `std_msgs/Int32MultiArray`       | astar_node       | point_controller                   |
| `/a200_1201/cmd_vel` | `geometry_msgs/Twist`            | point_controller | motors                             |

### TODO
- **Grid calibration**: measure `cell_size_m` and the world-frame grid origin.
  The Discretizer is implemented, but remains disabled until these values are
  supplied. A* still publishes raw grid integers, so the controller is not yet
  safe to run against physical coordinates.
  On the '86 Field the cells are not evenly sized (each walkway's cells are spaced
  evenly along that walk), so a single `cell_size_m` + origin can't describe it.
  Use the per-cell positions in `field86_cells.yaml` (odom/world x, y and lat/lon)
  for both the Discretizer (nearest cell) and A* (cell -> physical waypoint).
- Tune EKF
- Review and finalize `point_controller.py` integration
