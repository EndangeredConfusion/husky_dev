# Physical Transformer chain — stationary bench only

For a meeting demo with the simulated Husky, see the [86 Field laptop guide](../../docs/demo/README.md).


This is independent of the Gazebo suite. The new `husky_transformer_hardware`
package reuses `ExecutionSession` and `MacroExecution` without modifying them.
**There is no physical motor adapter. `enable_controller` must remain false.**

## What is connected

`/gps/fix` + `/heading` → validated robot-centre position/yaw/grid state →
Transformer GPU worker → A* grid and metric path → execution transaction → history.
The last execution component is a **synthetic, non-moving bench substitute**.
Real execution feedback and obstacle-aware motion remain the next stage.

Physical topics use `/transformer_hw/{state,command,feedback,control,status,audit}`.
The bench uses `/transformer_hw/bench/*`, an isolated nonzero ROS domain, synthetic
GPS and explicit `synthetic=true` markers. Physical sessions reject bench feedback.
Neither path publishes `/cmd_vel` or `/platform/cmd_vel`.

## Build and live read-only launch on Jetson

```bash
cd ~/husky_ws
bash bench/transformer_hardware/build.sh
source /opt/ros/jazzy/setup.bash
source install_hardware/setup.bash
export PYTHONNOUSERSITE=1
export PYTHONPATH="$HOME/transformer_deployment/ros_deps:$PYTHONPATH"
export ROS_DOMAIN_ID=0
ros2 launch husky_transformer_hardware hardware.launch.py
```

This starts only the GPU worker, state adapter and coordinator. It does not start
an executor or automatically begin a task. Model files are in `models/transformer`;
the GPU venv stays outside Git. Worker and coordinator must run on the same host
because their transport is a local Unix socket; sensor/feedback topics may cross hosts.

`src/husky_transformer_hardware/config/hardware.yaml` keeps
`calibration_confirmed: false`. Confirm antenna offsets, heading convention and
site-map registration before changing it. The initial logical direction must be
supplied explicitly when a future real executor is available; it is not inferred
from an arbitrary spawn pose. Do not enable the old point controller to bypass this.

The state adapter uses the same compensated robot-centre position for metric pose
and grid assignment. It rejects old/future timestamps, invalid quaternions,
unknown/excessive position uncertainty, missing heading and excessive sensor skew.
Defaults (1 s timeout, 0.25 s skew, 0.5 m standard deviation, 1.5 m cell radius) are
provisional configuration, not measured field accuracy. RTK status alone does not
distinguish fixed/float. No valid position/heading is expected indoors.

## GPS service and time

The deployment profile is recorded in `deployment.json`. On Jetson:

```bash
sudo install -m 644 bench/transformer_hardware/husky-gps.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now husky-gps.service
journalctl -u husky-gps.service -n 20 --no-pager
```

The service grants its process dialout access, starts the X20D reader and NMEA
parser, and supervises valid NMEA traffic. Missing traffic for 15 seconds tears
down only its GPS process group; systemd retries after 5 seconds. It waits while
the system clock is uninitialized. It does **not** require a satellite fix or valid
THS heading to stay alive. Do not also run the older `start_gps.sh` or another serial
reader. Stop with `sudo systemctl stop husky-gps.service`; disable to undo autostart.

Jetson is the existing LAN time server; Husky follows `192.168.131.5`. During this
bench Jetson's UTC clock was seeded from the connected PC and saved to its RTC.
`/etc/default/chrony` now includes `-s` (restore from RTC at startup), with a backup
at `/etc/default/chrony.before-transformer-hw-20261201`. Internet NTP is unavailable
on the current direct cable connection: local stratum is **not** external UTC sync.
After power loss check `date -u`, `sudo hwclock --show --utc`, and `chronyc tracking`
on both hosts. RTC battery retention across a power cycle was not tested.
If RTC is wrong, seed Jetson with trusted current UTC, save it using
`sudo hwclock --systohc --utc`, then resync Husky using `chronyc burst`/`makestep`
while execution is stopped. `makestep` alone cannot invent a valid time source.

The real command chain is `/cmd_vel` (`TwistStamped`) → existing `twist_mux` →
`/platform/cmd_vel`; do not bypass the mux. Its stop locks and teleop priorities
remain untouched. No new component is wired to either velocity topic.

## Reproduce the static bench

After building/sourcing above, choose an unused nonzero domain:

```bash
export ROS_DOMAIN_ID=76 ROS_LOCALHOST_ONLY=1
python3 -m pytest -q src/husky_transformer_hardware/test
python3 bench/transformer_hardware/run_bench.py \
  --scenario nominal --output /tmp/hardware_nominal_fresh
```

Other scenarios: `duplicate`, `bad_feedback`, `cancel`, `pose_dropout`,
`executor_loss` (feedback/health channel loss with GPS still alive), `worker_loss`,
`coordinator_loss`. Each run owns and cleans up its subprocesses, uses a fresh socket
and results directory, checks history and asserts no velocity topic exists in its
test graph. A completed macro has five confirmed substitute steps, including turns;
the substitute is not evidence that physical motion occurred.

`check_readonly_launch.py` exercises live domain-0 inputs with the default inhibited
configuration. It refuses to run if `/cmd_vel` already has a publisher and verifies
that a start request is rejected, no execute command is sent and history stays zero.
Run it with the normal domain-0 environment, not the isolated bench variables.

## Execution/feedback contract and recovery

`command` carries `lease`, `execute` and `stop`. Execute includes epoch, decision ID,
ticket, observation sequence, action, frame, expiry, grid/metric path and five-step
plan. Feedback carries `health`, `accepted`, `completed`, `failed` and `stopped`.
Completion must match the decision, observed endpoint, primitive trace and computed
training reward. Identical duplicates acknowledge once; conflicting/stale feedback
pauses the session. There is one in-flight macro. The 10 Hz timer services the
coordinator; it does not select a new goal ten times per second during execution.

Control accepts `start`/`reset` with `lambda_values` and `direction`, `cancel`/`stop`,
and `retry_commit`. Lambda changes require an explicit stopped task reset. A reset
waits for the matching stop ID; uncertain commits retain their exact request for
retry. A successful retry resolves history only and never resumes execution.
`confirm_worker_loss: true` is an explicit discard/new-task recovery after stop
acknowledgment, not automatic retry. Worker, executor, pose or coordinator loss
must not generate synthetic success. After coordinator loss, start a fresh bench
episode/worker; no restart resumes an old in-flight task automatically.

Remaining physical work: actual executor and primitive completion sensing,
calibrated grid/heading mapping, map-table consistency fixes, obstacle handling and
controlled motion validation. MPPI remains TODO. The old candidate-only RL launch
and Gazebo implementation are unchanged.
