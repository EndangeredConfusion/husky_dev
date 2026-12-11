# Transformer execution/history simulation (stages 6–7)

This suite runs the real Jetson BF16 policy worker with a Gazebo differential-drive
model, observed odometry, primitive execution feedback and transactional history
commits. It never launches the Husky point controller or publishes to robot topics.
The generated world publishes odometry at 50 Hz; the bundled example's 1 Hz default
would race the unchanged one-second stale-pose watchdog.
The existing RL and simulation launch files still default `enable_controller=false`.

For the live full-field Husky window, laptop installation and meeting commands, use the [demo README](../../docs/demo/README.md). The commands below also cover the standalone interface bench.

## Scope and geometry

The Gazebo vehicle is the installed Gazebo 8 differential-drive example, not the full
Clearpath Husky model. This tests interfaces and fault behavior, not Husky dynamics,
collision avoidance or field readiness. The world is flat and unobstructed.
Grid walls are enforced as virtual blocked-forward primitives. The executor maps
observed odometry to the field86 cell centers, assigning its initial pose to `(4,3)`.
This initial alignment is a test fixture, not GPS/map calibration.

Logical directions follow training (right/down/left/up). A right-turn primitive
physically turns clockwise by 90 degrees. A forward primitive aligns to the measured
metric edge and drives to its endpoint; such alignment is part of the forward motion,
not an additional logical training step. This distinction matters on the irregular
field map. Successful primitive completion requires observed pose, not elapsed time.

Training semantics come from the supplied archive's
`code_evaluation/thesis/envs/goal_selection_wrapper.py` and `astar_planner.py`:

- Hold one selected goal for five primitive steps, including right turns and blocked
  forward actions. Replan at macro start; preserve A* event count across macros.
- At every fifth episode primitive step, if positioned at a goal, primitive reward
  is that goal's raw lambda multiplied by `0.99 ** max(0, astar_events - 1)`.
- Macro reward is the sum of primitive rewards discounted by `0.99 ** offset`.
- The reference environment overrides termination to false; the configured episode
  limit is 1500 primitive steps. End flags are passed through to history.

The simulation executable uses the same macro/event logic but is not a replacement
for validating a continuous-motion deployment policy against the training simulator.

## Run on Jetson

Stop any earlier stage-6/7 test processes before starting a new run. Choose an unused
nonzero ROS domain. The Gazebo partition below must contain only this test world.

```bash
cd ~/husky_ws
source /opt/ros/jazzy/setup.bash
source install_candidates/setup.bash
export PYTHONPATH="$HOME/husky_ws/src/husky_transformer_bridge:$HOME/husky_ws/src/husky_transformer_policy:$HOME/husky_ws/src/husky_control:$HOME/transformer_deployment/ros_deps:$PYTHONPATH"
export ROS_DOMAIN_ID=74
export ROS_LOCALHOST_ONLY=1
export PYTHONNOUSERSITE=1
export GZ_PARTITION=husky_transformer_stage67

python3 bench/transformer_execution/run_simulation.py \
  --scenario nominal --output /tmp/transformer_nominal_new
```

The runner creates a fresh output directory, builds the test world from the locally
installed Gazebo example, assigns a unique Gazebo partition for that run, then starts
its own process groups, records ROS interfaces, checks results, then stops only the
processes it owns. Existing output directories
are rejected to preserve evidence. Use a new directory for each run.

Available fault scenarios: `pose_dropout`, `worker_loss`, `heartbeat_loss`.
They interrupt execution after a nonzero turn command, then verify failure feedback,
a fault-associated zero command, no resumed nonzero commands, and no history commit
for the interrupted macro. Pose and command bridges are separate so sensor loss
does not also remove the channel that sends the stop command.

## Interfaces

All new execution interfaces use `/transformer_sim/`:

| Topic | Purpose |
|---|---|
| `odom` | Gazebo wheel odometry, with monotonically advancing source timestamps |
| `cmd_vel` | Simulation-only Twist, bridged to `/model/vehicle_blue/cmd_vel` |
| `state` | Cell, logical direction, pose sequence, validity and busy state |
| `command` | initialize / execute / stop; execute includes epoch, decision ID, ticket and history version |
| `feedback` | initialized / accepted / primitive_completed / completed / failed / stopped |
| `heartbeat` | Coordinator lease; executor stops after two seconds without renewal |
| `audit` | Decisions, committed histories, pauses, reset and recovery records |
| `control` | Explicit operator stop / retry_commit / reset requests |

Worker status is checked every 0.5 seconds; RPC timeout is one second. Stale
simulation odometry stops execution after one second. Source timestamps must advance,
so repeated old odometry cannot renew validity. Primitive execution has a 120-second
timeout. Runtime checks reject ROS domain 0 and the wrong Gazebo partition.

## Commit and recovery contract

Only an acknowledged, completed macro with matching task epoch, decision ID,
observation sequence and action can update history. Failed, cancelled or incomplete
macros never synthesize rewards. Duplicate identical feedback returns the original
acknowledgment; conflicting duplicates and old task feedback are rejected.

If a commit reply is lost, the exact payload and ticket are retained and inference
pauses. `retry_commit` retries that transaction; the worker's commit ledger prevents
double counting. The recorded-feedback GPU check exercises this with a real commit
followed by an intentionally lost acknowledgment:

```bash
# Coordinator must be stopped before this separate recorded-feedback test.
python3 bench/transformer_execution/check_gpu_transactions.py \
  --socket /path/to/live/test/worker.sock --simulation-log /path/to/coordinator.log
```

Task changes require stop acknowledgment before reset. An interrupted primitive can
leave the vehicle between grid centers or midway through a turn. In that case the
executor refuses reinitialization: stop the test processes and start a fresh Gazebo
episode and task, rather than silently accepting the cached cell. The automated
runner performs this fresh initialization for each invocation. No automatic resume
is attempted after uncertain execution or worker loss. If the worker was lost during
an uncertain commit, preserve the audit log and restart the test episode/processes;
the old in-memory history cannot be reconstructed from a missing acknowledgment.

The separate point-controller change checks both EkfState source time and local
receipt age, rejects nonfinite pose/path input, sends zero and clears the active path
on pose loss. It requires a new path to resume. Its callback tests create no ROS node
or publisher. This does not enable that controller on the real robot.

MPPI, hardware motion, field calibration and full Husky/Gazebo model validation remain
outside this simulation interface task.

## Full Husky model (rpi_86_field)

`husky_transformer_bridge/launch/husky_sim.launch.py` runs Transformer execution against the
Clearpath Husky in `rpi_86_field`, spawned on the centre of `start_cell` (default (4,3)). The
world frame is the cell-table frame (origin cell (1,1), x east, y north), so no fixture offset
is applied; initialization refuses a robot more than 0.5 m from `start_cell`. The real-robot
controller stays disabled; everything here is simulation only.

Build once (and after every change):

```bash
cd ~/husky_dev            # ~/husky_ws on the Jetson
source /opt/ros/jazzy/setup.bash
colcon build --packages-select husky_bringup husky_transformer_bridge
```

Terminal 1, the sim (Gazebo, Husky, Nav2, executor):

```bash
source /opt/ros/jazzy/setup.bash
source ~/husky_dev/install/setup.bash
export ROS_DOMAIN_ID=74 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=husky_transformer_stage67
ros2 launch husky_transformer_bridge husky_sim.launch.py use_rviz:=true
```

- `use_rviz:=true` opens RViz (`husky_bringup/config/sim.rviz`) in the GPS-anchored `map` frame.
  The map frame appears once GPS is publishing; costmaps and the plan once Nav2 is active.
- `headless:=true` drops the Gazebo window. Use it on a machine without a GPU (see Known limit).
- `policy:=cpu` runs the Transformer policy (`models/transformer`) on this machine's CPU and the
  coordinator, so the policy chooses each goal; no NVIDIA GPU needed. `max_decisions` (20) ends
  the run. `policy:=cuda` does the same with the GPU worker (Jetson). `socket_path:=...` starts
  only the coordinator, for a worker started separately. Without any of these, decisions come
  from the test script below.

  One-time CPU setup (CPU-only PyTorch in its own venv, ~200 MB; system Python is untouched):

  ```bash
  python3 -m venv --without-pip ~/transformer_deployment/venv-cpu
  pip --python ~/transformer_deployment/venv-cpu/bin/python install \
    --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
  pip --python ~/transformer_deployment/venv-cpu/bin/python install numpy==1.26.4
  ```

  The CPU worker uses the same checkpoint and BF16 autocast as the Jetson, but CPU kernels round
  differently, so logits can differ slightly and a close call can flip; use it to exercise the
  loop, and the Jetson for results. Inference takes milliseconds with a short history and ~1.5 s
  near the full 2400-step context, so the coordinator's RPC timeout is 5 s with `policy:=cpu`.

For the desktop or laptop CUDA environment, use the [pinned laptop setup](../../docs/transformer/README.md#laptop-gazebo-environment). It uses a dedicated Conda interpreter and ROS system Python for Nav2. The full-field Transformer launch uses the workspace Nav2 parameters.

Run it with the same sourcing and exports as terminal 1 (`policy_python:=/path/to/python` if the
venv is elsewhere; add `headless:=true` for no Gazebo window):

```bash
ros2 launch husky_transformer_bridge husky_sim.launch.py policy:=cuda policy_python:="$HOME/miniconda3/envs/husky-gazebo-policy/bin/python" max_decisions:=20 use_rviz:=true
```

What happens with `policy:=cpu` or `policy:=cuda`:

- Startup takes 1–2 minutes. `[policy_worker] READY` means the model loaded; ~30 s later the
  coordinator prints `"event": "task_initialized"` (the CUDA worker reports peak CUDA allocation).
  If Nav2 or the controllers fail to start (no decisions after ~3 minutes), stop and relaunch.
- Each decision prints `"event": "decision"` (the chosen `"goal"`), then, once the robot gets
  there, `"event": "history_committed"` (`"end_cell"`, `"reward"`, `"committed"` counting up).
- After a positive `max_decisions` cap, or episode completion with `max_decisions:=0`, it prints `"event": "run_complete"` and the coordinator stops issuing decisions. Gazebo
  and Nav2 keep running: Ctrl+C, then check `pgrep -af "gz sim"` for leftover servers.
- With the default lambda `[7,2,2,2]` (fixed for the whole run), expect the robot to drive
  to goal 0 at (1,1) and stay there; later decisions finish almost instantly.

Log: every policy run writes one CSV row per decision to
`~/husky_dev/runs/decisions_<date>_<time>.csv` (`runs/` in the workspace, ignored by Git;
`csv_path:=...` to change, `csv_path:=''` for none). It is flushed after each row, so a
crashed run keeps what it finished. Columns:

| Column | Meaning |
|---|---|
| `step` | Decision number (1, 2, ...) |
| `time_s` | Seconds since the coordinator started |
| `start_x`, `start_y` | Cell when the policy decided |
| `goal`, `goal_x`, `goal_y` | Chosen goal (0–3) and its cell |
| `end_x`, `end_y` | Cell after the move |
| `reward` | Reward for that decision |
| `blocked_moves` | Moves that did not change cell (blocked, or already at the goal) |
| `lambda` | Goal values used |

Terminal 2, fixed decisions instead of the policy (same sourcing and exports as terminal 1):

```bash
cd ~/husky_dev
python3 bench/transformer_execution/husky_scripted_run.py \
  --goals 0 0 0 0 1 1 1 1 --output /tmp/husky_run.jsonl
```

It can start straight away; it waits until Nav2 is active. Goals are indices into
`GOALS` in `macro_execution.py`: 0 = (1,1), 1 = (15,1), 2 = (1,9), 3 = (15,9).

Before relaunching, check that no Gazebo is left over from an earlier run
(`pgrep -af 'gz sim'` prints nothing). A leftover server in the same partition publishes a
second world of the same name, and the GUI and bridges mix the two.

### Repeat the scripted baseline on the desktop

Open two PowerShell tabs. In **each** tab, enter the simulation distribution and
prepare the ROS shell with the commands below. Choose an unused ROS domain.

```powershell
wsl -d Ubuntu-24.04 -u linx7
```

```bash
cd ~/husky_dev
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=85 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=husky_transformer_stage67_manual
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

In the first tab start a fresh simulation with the known pavement boundary and live lidar obstacles. Add `use_rviz:=true` to watch the map and plan.

```bash
ros2 launch husky_transformer_bridge husky_sim.launch.py headless:=true policy:=none grass_source:=world
```

In the second tab run the eight fixed decisions:

```bash
mkdir -p runs
trace=$(mktemp "$PWD/runs/stage2-manual-XXXXXX.jsonl")
python3 bench/transformer_execution/husky_scripted_run.py --goals 0 0 0 0 1 1 1 1 --output "$trace"
python3 bench/transformer_execution/check_husky_baseline.py "$trace"
```

Look for `run_complete`, eight `decision_done` events and forty `primitive_completed`
feedbacks. The final completed macro should report cell `[15, 1]`. The trace also
contains sampled Gazebo model poses (`kind=trajectory`, times in simulation seconds).
The checker measures the configured footprint against the SDF pavement and planter cylinders
at the sampled poses. It reports the largest pavement overhang and each minimum signed
planter clearance in metres. Zero overhang and positive clearances pass the geometry check.
Stop the launch with Ctrl+C in the first tab. Start a fresh world for each repeat.

Two independent headless desktop runs with the world mask each finished at (15,1)
with 8 macros and 40 primitives. Across 1,032 and 1,040 sampled poses (largest interval
0.21 simulation seconds), the configured footprint stayed on pavement. Minimum sampled
clearance to planters 2 and 3 was 0.227 / 0.135 m and 0.220 / 0.156 m respectively.
With the camera mask, Nav2 aborted a repeat near the far end of the top row. Use
`grass_source:=world` to reproduce the verified baseline.

### Pose

Gazebo true pose -> `sim_gps` -> `gps_pose` (the real robot's GPS-to-cell-table conversion) ->
executor, on `/transformer_sim/gps/*`. `gps_noise_std_m` adds fix noise.

### Executors and the five-step contract

Both executors keep the same command/feedback protocol and `MacroExecution`: each policy
decision is one macro of five training primitives (right turns and blocked forwards count),
reported per primitive and then as `completed`, and history is committed every macro.

- `executor:=nav2` (default). Nav2 drives continuously; primitives are bookkeeping. Turns and
  blocked forwards are logical. A forward completes when the robot is within `reach_radius_m`
  (1.2 m) of the cell centre, or within 2 m and already heading on to the next cell. Nav2
  (`NavigateThroughPoses`) is sent the corner cells of the macro's A* path up to 20 m ahead, so
  the robot does not stop at cells. If the lidar costmap shows an obstacle within
  0.7 m of the entered cell's centre, the centre is replaced by the nearest clear point beside
  it (outside the inflation, leaning towards the next cell), so the robot neither noses into
  the obstacle nor cuts across the field past the cell. An `initialize` that arrives before
  Nav2 is active is held until it is, so the coordinator or test script can start at once.
  `gps_map_odom` publishes map -> odom from the GPS pose, so Nav2 works in the cell-table frame
  and odometry drift is corrected continuously; each fix moves the anchor 10% of the way, so the
  pose is not snapped at every fix. Nav2 parameters:
  `husky_transformer_bridge/config/nav2_field86.yaml` (Clearpath's a200 file with the changes
  listed at its top: Regulated Pure Pursuit instead of MPPI, Theta* instead of NavFn, absolute
  lidar topics, and lidar obstacles marked to 6 m in the global costmap).
  Grass is off limits: both costmaps load `<ns>/grass_mask` (100 = grass, -1 = not seen) as a
  static layer before inflation, so plans keep the whole robot on pavement. `grass_source` picks
  who makes it: `camera` (default), `grass_camera` marks ground as grass or not as the simulated
  ZED sees it (to 8 m, remembered afterwards; a green test tuned for Gazebo's colours, not real
  grass); `world`, `grass_mask` draws it all at startup from the world file, for comparison.
  `world` counts the 8 grass-coloured beds in the world's pavement model as pavement.
- `executor:=primitive`: the stop-and-go primitive controller from the diff-drive bench, with
  Nav2 off. It cannot get past an obstacle on a straight leg.

Any failure (operator stop, heartbeat loss, stale pose, 120 s primitive timeout, Nav2 abort)
cancels the Nav2 goal and publishes zero velocity; the interrupted macro is not committed.

### Planters on cell centres

`pot_point_2` and `pot_point_3` (0.5 m collision radius) stand on the centres of cells (4,1) and
(12,1), probably as in the real field. The Husky (0.99 x 0.70 m) cannot bring its centre within
~1.0 m of them, hence the 1.2 m reach radius and, with Nav2, the blocked-centre rule above.

### Checking a run without the GPU worker

`husky_scripted_run.py` stands in for the coordinator with fixed goal decisions. For every
primitive it logs the error to the cell centre from the executor's pose and from Gazebo truth
(bridged by the launch on `<ns>/ground_truth/pose`). `--fault heartbeat|stop` interrupts the
first decision mid-drive and checks that the robot comes to rest and nothing is committed.

Run commands are at the top of this section.

With decisions 0 0 0 0 1 1 1 1 from (4,3), the Nav2 executor completed all eight macros past
both planters, and its 8 `completed` feedbacks and 40 primitive traces were identical to the
primitive executor's, including runs where the test script was started before Nav2 was
active. Driving: steering reversed ~3 times a minute (28.7 with Nav2's example 1.2 m
look-ahead and a GPS anchor snapped at every fix); along the top row the robot stays about
0.3 m from the walkway line on average, drifting a little to one side between cells and
correcting at each one; up to 1.1 m at the planter detours.

Known limit: on a heavily loaded machine Nav2's lifecycle manager can shut Nav2 down if a
server misses its 4 s heartbeat. The decision in progress then fails with "Nav2 goal ...
ended with status 6" (aborted), and the robot stops. Seen on a 12-core WSL PC with the Gazebo
GUI open, where the GUI and server took ~5 cores. Without a GPU, use `headless:=true` for runs.

### Desktop CUDA policy validation

The RTX 5090 WSL run used the dedicated Conda worker, BF16, the world pavement mask
and the default lambda [7,2,2,2]. From (4,3), the policy chose goal 0 on all 20
decisions. It reached (1,1) during decision 3 and stayed there. The audit and CSV
agreed on all 100 primitives, all 20 discounted rewards and history versions 0–20.
Eighteen macros earned positive reward. A separate CUDA worker replayed the recorded
feedback and passed the lost-acknowledgment, duplicate, conflicting duplicate, abort
and stale-epoch checks. Gazebo reported D3D12 on the RTX 5090 for rendering.

### Phase 4 field scenarios

Run from the workspace root in Ubuntu-24.04 WSL after sourcing Jazzy and
`install/setup.bash`. Each invocation starts a fresh field and CUDA task, drives
the full Husky with Nav2 and the world pavement mask, and closes its launch group.
Choose an unused nonzero ROS domain. The output directory must be new.

```bash
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
batch=$(mktemp -d "$PWD/runs/field4-XXXXXX")
for scenario in goal0 goal1 goal2 goal3 noise gps worker coordinator; do
  python3 bench/transformer_execution/check_field_scenario.py "$scenario" --output "$batch/$scenario" || echo "Inspect $batch/$scenario"
done
```

`goal0` through `goal3` start two grid edges from the corresponding target
and assign it weight 7, keeping the other three at 2. The CUDA policy chooses
the action at every decision. Each test checks three completed macros, their
history versions, the final cell, and the Gazebo model's distance from the goal.
The strict scenario check also expects the highest-weight target on each decision.
Inspect the recorded actions when that expectation fails: the policy may change goals.
`noise` repeats goal 0 with 0.12 m standard deviation per simulated GPS axis.
The fault scenarios interrupt the named process after the model moves at least
0.65 m. They check failure feedback, physical motion from five to ten seconds
after injection, and commits for the interrupted macro. The surviving worker
is queried directly when possible. `result.json`, `audit.json`, `poses.csv`,
`decisions.csv` and `launch.log` retain each scenario's evidence.


To repeat the fixed-choice southwest comparison, follow the two-terminal scripted
instructions above. Add `start_cell:=3,9` to the launch and use
`--goals 2 2 2 --lambda-values 2 2 7 2` in the driver. Inspect the three
completed end cells and `run_complete` in the trace. The eight-decision baseline
checker is specific to its original route. [Desktop results](FIELD_VALIDATION.md)
