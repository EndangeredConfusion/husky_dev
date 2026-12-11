# Husky + Jetson policy integration

ROS 2 Jazzy workspace for GPS localization, DQN/Transformer goal selection and path
planning. The Transformer runs on Jetson GPU using BF16.

**Robot controllers remain disabled by default (`enable_controller=false`).**
Execution is validated in isolated Gazebo and stationary bench tests; physical
motor execution is not enabled.

## Current status

- GPS → valid grid observation → Transformer → candidate goal → A* metric path:
  bench-tested. Select `policy:=dqn` or `policy:=transformer` in the RL launch files.
- Gazebo execution → macro feedback → Transformer history: validated for six
  consecutive decisions (30 primitive steps), including nonzero rewards.
- Physical-chain state validation, A* planning and transactional history are in
  `husky_transformer_hardware`. A non-moving substitute completed six GPU-backed
  macros; 29 new unit tests and eight ROS/GPU scenarios passed. Real motion and
  mounting/map calibration remain pending.
- Duplicate/stale feedback, lost commit acknowledgments, localization dropout,
  worker loss and coordinator loss have dedicated checks.
- Full Husky simulation in 86 Field is implemented with GPS-based localization and Nav2.
  The simulation guide records eight scripted macros on this model. A desktop RTX 5090 with the world grass mask completed
  20 CUDA BF16 policy decisions, 100 confirmed primitives and 20 history updates. Physical map calibration and hardware
  execution remain follow-up work. Three existing map/tracker test failures are recorded
  in the candidate bench results.

## Live full-field demo on desktop or laptop

For laptop setup, the verified environment, meeting commands and expected display, open the [short demo README](docs/demo/README.md). The live view shows the Husky trail and highlights the selected goal with a yellow ring.

On the prepared desktop, run this from PowerShell for a one-decision check:

```powershell
wsl -d Ubuntu-24.04 -u linx7 --cd /home/linx7/husky_dev -- ./demo.sh --start 13 1 --lambda 2 7 2 2 --decisions 1
```

Omit `--start` for a random open cell and `--decisions` for a full episode. Press **Q** or **Esc** to end the run. The ordinary ROS launch and hardware bench have separate defaults.

## Transformer policy on the full Husky in 86 Field

After the first-time workspace setup below, prepare the PyTorch environment described in the
[full Husky simulation guide](bench/transformer_execution/README.md#full-husky-model-rpi_86_field).
For a dedicated Conda environment named `husky-gazebo-policy`, pass its Python path
with `policy_python`. The Nav2 executor also imports `pathfinding` from ROS system Python.
On Ubuntu 24.04 with both interpreters on Python 3.12, install the pure Python dependency
into the simulation user's site directory:

```bash
~/miniconda3/envs/husky-gazebo-policy/bin/python -m pip install --no-deps \
  --target "$(/usr/bin/python3 -m site --user-site)" pathfinding==1.0.18
```

Run the launch from a shell with ROS and the workspace sourced:

```bash
export ROS_DOMAIN_ID=74 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=husky_transformer_stage67
ros2 launch husky_transformer_bridge husky_sim.launch.py policy:=cuda headless:=true grass_source:=world max_decisions:=20 \
  policy_python:="$HOME/miniconda3/envs/husky-gazebo-policy/bin/python"
```

Use an unused ROS domain. The default policy mode waits for scripted decisions.
The Transformer selects a goal, Nav2 drives the Husky, and each completed five-primitive
macro contributes one history update. Completed decisions are logged under `runs/`.

## Run and validate

| Task | Instructions and results |
|---|---|
| GPS reception and NavFn/A* bench | [GPS/planning guide](bench/gps_navfn/README.md) |
| Transformer candidates, controller off | [Candidate guide](bench/transformer_candidates/README.md) · [Results](bench/transformer_candidates/RESULTS.md) |
| Physical-chain coordination, stationary bench only | [Hardware guide](bench/transformer_hardware/README.md) · [Results](bench/transformer_hardware/RESULTS.md) |
| Gazebo execution and history updates | [Simulation guide](bench/transformer_execution/README.md) · [Results](bench/transformer_execution/RESULTS.md) |
| 86 Field multi-goal policy, GPS noise and interruption tests | [Desktop results](bench/transformer_execution/FIELD_VALIDATION.md) · [Run instructions](bench/transformer_execution/README.md#phase-4-field-scenarios) |
| Model setup and recorded replay | [Deployment](docs/transformer/README.md) · [Input contract](docs/transformer/CONTRACT.txt) |

The four required model files (`model.pt`, `config.json`, `ad_transformer.py`,
`ad_online.py`) are included in [models/transformer](models/transformer).
The GPU Python environment remains in `~/transformer_deployment/venv`, outside Git.
Follow the guides for build order, environment setup and isolated ROS domains.
The legacy run_simulation.py bench uses Gazebo's differential-drive example, not the full Husky
model; its results do not establish collision avoidance or field readiness.

## Gazebo handoff

Execution topics are under `/transformer_sim/`: `odom`, `cmd_vel`, `state`, `command`,
`feedback`, `heartbeat` and `audit`. The full Husky launch connects these interfaces to the field model and Nav2.
One policy decision holds a goal for up to **five primitive steps**, including turns;
reaching the end of a path is not automatically a completed macro action.

The hardware package does not change the Gazebo launch files, `/transformer_sim/*`
interfaces or shared execution logic, and cloning/building it starts no services.
The Jetson GPS service runs separately on ROS domain 0 and publishes `/gps/fix` and
`/heading`. Use a separate ROS domain for simulation to avoid mixing live and
synthetic sensor publishers; do not launch the hardware chain alongside Gazebo.

## Workspace layout

| Package | What it holds |
|---|---|
| `husky_description` | Sensors Clearpath doesn't support: RPLidar S2E, u-blox ZED-X20D GNSS antennas (front + rear), simulated ZED 2i camera |
| `husky_bringup` | `robot.yaml`, Gazebo bridge config, RViz view (`sim.rviz`), launch files (`sim.launch.py`, `real.launch.py`) |
| `husky_interfaces` | Custom messages (`GridCell`, ...) |
| `husky_control`, `husky_localization`, `husky_rl` | Controller, EKF/UWB, RL pipeline (see below) |
| `husky_transformer_bridge`, `husky_transformer_policy` | Transformer interface (see above) |

Clearpath reads `~/clearpath/robot.yaml` (a link to `husky_bringup/config/robot.yaml`) and builds the
robot from it. `robot.yaml` pulls in `husky_description/urdf/husky_extras.urdf.xacro` for our sensors.

### First-time setup (new machine)

```bash
# ROS 2 Jazzy installed and sourced first: source /opt/ros/jazzy/setup.bash
git clone <this repo> ~/husky_dev
cd ~/husky_dev
rosdep install --from-paths src -yi                 # installs Clearpath packages and other deps
bash src/husky_bringup/scripts/setup_clearpath.sh   # links ~/clearpath/robot.yaml to this repo
colcon build --symlink-install
```

Add to `~/.bashrc`:

```bash
source /opt/ros/jazzy/setup.bash
source ~/clearpath_ws/install/setup.bash   # only for the modified Clearpath packages (below)
source ~/husky_dev/install/setup.bash
```

#### Modified Clearpath package (Nav2 config)

Clearpath's Nav2 config expects a SLAM map, which the open field can't provide. Until the params move
into `husky_bringup`, keep this overlay in `~/clearpath_ws/src`:

- `clearpath_nav2_demos`: odom-only Nav2 params in `config/a200/nav2.yaml` (global frames `odom`,
  no `static_layer`, `inf_is_valid: true`)

The '86 Field world no longer needs a modified Clearpath package: it lives in `husky_bringup/worlds/`,
and `sim.launch.py` passes it to Gazebo by full path (Clearpath's `gz_sim.launch.py` overwrites
`GZ_SIM_RESOURCE_PATH`, so a search-path entry is lost).

```bash
cd ~/clearpath_ws && colcon build --symlink-install
```

## Simulation ('86 Field, Gazebo)

The world is RPI's '86 Field built from the KML points: walkways, plazas, the parking lot at point 8,
tree rows along 2→3, pots (obstacles) at points 2 and 3, and markers for the 11 points and every grid cell.
Positions match the real field (WGS84), so the simulated GNSS reports real lat/lon.

Files: `husky_bringup/worlds/rpi_86_field.sdf` (world), `husky_bringup/maps/rpi_86_field_surface.{png,yaml}`
(pavement/grass map, white = pavement, 5 cm/px, same frame as odom).

| World (top view) | Grid map (points 1–11) |
|---|---|
| ![rpi_86_field world](src/husky_bringup/maps/rpi_86_field_preview.png) | ![86 Field grid](src/husky_bringup/maps/field86_grid.png) |

```bash
cd ~/husky_dev && colcon build --symlink-install && source install/setup.bash
ros2 launch husky_bringup sim.launch.py                         # Gazebo + Husky + sensor bridge + Nav2 + RViz
ros2 launch husky_bringup sim.launch.py world:=warehouse        # a stock Clearpath world
ros2 launch husky_bringup sim.launch.py use_rviz:=false nav2_delay:=40.0
```

The robot spawns at point 1 (grid cell 1,1) facing east. Positions are in the `odom` frame
(x east, y north, metres). Grid cell positions: `field86_cells.yaml`.

> Namespace: the sim currently runs as `a200_0000`; the real robot is `a200_1201`. To share topic
> names, set `serial_number: a200-1201` / `namespace: a200_1201` in `robot.yaml` and update `ns` in
> `husky_extras.urdf.xacro`, `config/gz_bridge.yaml` and the `namespace` defaults in the launch files.

Send a goal / drive:

```bash
ros2 action send_goal /a200_0000/navigate_to_pose nav2_msgs/action/NavigateToPose \
"{pose: {header: {frame_id: odom}, pose: {position: {x: 2.0, y: 0.0}, orientation: {w: 1.0}}}}" --feedback

ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/a200_0000/cmd_vel
```

Heading: yaw θ → `orientation: {z: sin(θ/2), w: cos(θ/2)}` (facing north: `{z: 0.707, w: 0.707}`).

### Sensor topics (sim and real use the same names)

| Sensor | Topic (under the robot namespace) | Frame |
|---|---|---|
| RPLidar S2E | `sensors/lidar2d_0/scan` | `rplidar_laser` |
| GNSS front antenna | `sensors/gps_0/fix` | `gps_front_link` |
| GNSS rear antenna | `sensors/gps_1/fix` | `gps_rear_link` |
| ZED 2i color / depth / cloud | `sensors/camera_0/image`, `depth_image`, `points` | `zed_sim_optical_frame` (sim) |
| Odometry (EKF) | `platform/odom/filtered` | `odom` |
| Velocity command | `cmd_vel` | |

View the camera feed, then pick `/a200_0000/sensors/camera_0/image` in the dropdown:

```bash
ros2 run rqt_image_view rqt_image_view
```

Mount positions in `husky_extras.urdf.xacro` (and the camera in `robot.yaml`) are estimated from a
top-view picture (about ±5 cm); measure and correct them.

### Real robot sensors

Clearpath's services run the base (motors, EKF, IMU) at boot from `/etc/clearpath/robot.yaml`.
For the sensors Clearpath doesn't support:

```bash
sudo cp ~/husky_dev/src/husky_bringup/config/robot.yaml /etc/clearpath/robot.yaml   # once, then restart Clearpath services
ros2 launch husky_bringup real.launch.py namespace:=a200_1201 lidar_ip:=192.168.11.2
```

Driver `frame_id`s must match the link names above. The GNSS (ZED-X20D) driver is still a TODO in `real.launch.py`.

### Checks and troubleshooting

```bash
ros2 topic list | grep a200_0000                       # robot up, namespace right
ros2 topic hz /a200_0000/sensors/lidar2d_0/scan        # lidar publishing
ros2 lifecycle get /a200_0000/bt_navigator             # Nav2 ready: "active"
gz topic -i -t /a200_0000/sensors/zed_sim/image        # exactly one camera publisher
ls -l ~/clearpath/robot.yaml                           # link points into this repo
```

| Problem | Fix |
|---|---|
| Topics from an old run, odd TF | Clean restart: `wsl --shutdown` in PowerShell, reopen the terminal |
| `Package '...' not found` | Source the workspaces or run `rosdep install` |
| RViz errors, robot shown as a white block | Fixed Frame `odom` (no `map` without SLAM); `sim.launch.py` loads `sim.rviz` with this set |
| Nav2 goal rejected / aborted | Wait for `bt_navigator` `active`; use `frame_id: odom`; split goals over ~10 m (rolling costmap is 20 m) |
| Goal at grid cells (4,1) or (12,1) fails | The pots sit on points 2 and 3; use a neighbouring cell |
| Camera image flickers | Two Gazebo publishers on one topic; ours uses `sensors/zed_sim` to avoid Clearpath's `camera_0` |
| Sim very slow | Lower lidar `samples` (e.g. 800) or camera size/rate in `husky_extras.urdf.xacro` |
| Namespace error | Namespace uses `_` (`a200_1201`), serial uses `-` (`a200-1201`) |

The previous UWB/DQN setup notes are preserved in [historical setup](docs/legacy_setup.md).
