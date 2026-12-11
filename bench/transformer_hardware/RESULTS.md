# Physical-chain bench — 2026-12-01 (America/New_York)

For a meeting demo with the simulated Husky, see the [86 Field laptop guide](../../docs/demo/README.md).


Baseline: `75fd8ea` plus the uncommitted hardware package and bench files.
Target: Jetson `192.168.131.5`, with Husky `192.168.131.1` on ROS domain 0.
No physical executor/controller was started. Gazebo code and tests were unchanged.

## Deployment and live inputs

- Six-package `install_hardware` build passed. This is a separate overlay.
- Jetson UTC was seeded from the connected PC, saved to RTC, and chrony configured
  with `-s` to restore RTC time on startup. Chrony restart preserved the corrected date.
- Husky resynchronized to Jetson. This is offline LAN synchronization, not a claim
  of Internet/GNSS UTC lock. Power-cycle RTC retention was not tested.
  Five samples over an established SSH connection were consistent with a clock
  difference below 1 ms (network timing uncertainty included).
- `husky-gps.service` is enabled and running as `jetson` with supplemental dialout
  access. A supervisor owns the reader/parser process group.
- Both Jetson and Husky received two advancing `/gps/fix` samples in `gps_link`.
  Status was `-1` with no valid satellite fix; THS arrived at approximately 10 Hz,
  mode `V`. Invalid heading was correctly withheld.
- Terminating only the service-owned X20D reader triggered the NMEA watchdog and
  one systemd restart; the service returned to active. This was a process-failure
  test, not a physical USB-unplug test.
- The real command input was verified as `/cmd_vel`, `TwistStamped`, subscribed by
  `twist_mux`. Its `/platform/cmd_vel` output, stop locks and teleop priorities were
  not changed. No application velocity publisher was added.
- Default live hardware launch rejected start with calibration unconfirmed,
  emitted no execute command and kept history at zero. `/cmd_vel` publisher count
  remained zero. Worker, coordinator and state node exited cleanly after the final
  shutdown-order fix.
- `enable_controller:=true` was rejected before child processes launched (exit 1).

## Automated validation

The new state/session unit suite passed **29 tests**, covering shared robot-centre
coordinates, source/receipt timeouts, invalid heading/covariance, sensor skew,
feedback identity, trace/reward validation, cancellation, duplicate commit,
lost commit reply with exact retry, task-change gating and disconnections.
The 11 existing shared execution-session/macro/control tests also passed unchanged.

| GPU/ROS scenario | Final result | History commits |
|---|---|---:|
| Nominal six-macro sequence | PASS | 6 |
| Duplicate completion feedback | PASS, no double counting | 6 |
| Mismatched feedback | PASS, stopped | 0 |
| Operator cancellation | PASS, stopped | 0 |
| Position stream dropout | PASS, stopped | 0 |
| Executor health/feedback loss | PASS, stopped | 0 |
| Worker exit | PASS, stopped | 0 |
| Coordinator exit | PASS, substitute lease expired | 0 |

GPU/ROS scenario results are stored in `results.json`. They use a real BF16 worker,
synthetic GPS through the new state adapter, A* paths and an explicitly tagged
non-moving executor substitute. Successful macros are five substitute primitive
steps; this does not establish physical motion performance.

Final live-launch evidence: `/tmp/hardware_readonly_launch_final.log`.
Build evidence: `/tmp/hardware_build.log`, `/tmp/hardware_build2.log`,
`/tmp/hardware_build3.log`. Unit evidence: `/tmp/hardware_units.log`.
Final scenario evidence: `/tmp/hardware_<scenario>_03/` and
`/tmp/hardware_suite_final.log` on Jetson. Result summaries are copied into the source tree;
large raw logs/records remain outside the source tree.

## Issues resolved during this work

- Candidate-only inference was not repurposed as execution feedback: a separate
  physical-chain coordinator owns complete transactions.
- Metric pose and cell assignment now use the same compensated robot reference.
- Added source-time heading checks and explicit uncertainty/sensor-skew rejection.
- Added command identity/expiry, grid and metric path metadata, stop acknowledgment,
  health leases and explicit task reset rather than silent history reset.
- Fixed a test-fixture dictionary merge before counting unit checks as passed.
- Live-launch shutdown exposed invalid ROS context before stop publication; the
  coordinator now sends stop while its ROS context is still alive.

## Scope limits / handoff

Actual motor execution is not implemented and remains inhibited. Antenna mounting,
absolute/logical heading alignment, site-map calibration and position accuracy
still require measurement. The three pre-existing map/tracker failures were not
fixed by this task. Unknown/invalid localization must remain invalid rather than
being replaced by a guessed position. MPPI, collision handling and outdoor motion
tests remain later work. The GPS service is the only newly enabled persistent
service; the policy chain is manually started and does not auto-execute.
