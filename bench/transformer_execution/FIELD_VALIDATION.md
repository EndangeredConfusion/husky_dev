# 86 Field validation on the RTX 5090 desktop

For the current 86 Field laptop simulation and live commands, see the [demo guide](../../docs/demo/README.md).


The full Husky ran headless in Gazebo with Nav2, simulated GPS, the world pavement mask
and lidar obstacles. The WSL distribution was Ubuntu 24.04.5, ROS 2 Jazzy, Clearpath
simulator 2.9.6 and Nav2 1.3.14. The dedicated policy environment used Python 3.12.16,
PyTorch 2.10.0+cu128 and the repository checkpoint in BF16. Follow the
[scenario runner instructions](README.md#phase-4-field-scenarios) to reproduce these runs.
Each scenario starts a new world and history epoch. Goal indices 0–3 correspond to
(1,1), (15,1), (1,9) and (15,9).

## Initial choice across the map

For each of the 67 cell-table entries, the CUDA worker made one prediction in each
of four fresh tasks. The favored goal had weight 7 and the other three had weight 2.
The table counts how often the first choice matched the favored goal. Each prediction
used empty history. These counts describe preference, not navigation success or
optimality under the discounted macro reward.

| Favored goal | Matching first choices / starts |
|---|---:|
| 0 | 34 / 67 |
| 1 | 34 / 67 |
| 2 | 36 / 67 |
| 3 | 53 / 67 |

## Closed-loop CUDA runs

Each row used three decisions (15 training primitives). The audit and CSV matched the
executed action, primitive sequence, discounted reward and history version at every
commit. The acceptance condition for reaching a goal uses grid feedback and the
Gazebo model position; the executor counts entering the cell before reaching its
exact centre. Distance below is from the *final* true pose to the favored goal.

| Favored goal | Start | Actual decisions | End cell | Final distance (m) | Observed behavior |
|---|---|---|---|---:|---|
| 0 | (3,1) | 0,0,0 | (1,1) | 0.966 | Reached and stayed |
| 1 | (13,1) | 1,1,1 | (15,1) | 0.871 | Reached and stayed |
| 2 | (3,9) | 3,2,2 | (1,9) | 1.111 | First went east to (8,9), then returned west; 125.3 m traveled |
| 3 | (13,9) | 3,1,1 | (10,7) | 28.450 | Reached (15,9) on the first macro, then left; closest approach 0.499 m |
| 0 with GPS noise | (3,1) | 0,0,0 | (1,1) | 0.958 | Reached and stayed |

The lower two corners failed the expectation that all three decisions favor the
highest weight. Goal 2 still achieved the final target. Goal 3 did not. No action
was substituted and neither task changed its lambda mid-run.

The noise trial added independent Gaussian noise with 0.12 m standard deviation
per horizontal axis. Before movement, the measured east/north RMS errors were
0.113/0.124 m across 221 samples. The zero-noise comparison had 241 samples with
both errors below 0.001 m. This is one trial per condition on this route.

From the same (3,9) start, the fixed sequence 2,2,2 reached (1,9) during the
first macro and stayed there for all three macros, traveling 19.6 m. This
independent navigation run used scripted goals. The 125.3 m autonomous run
used the policy's actual 3,2,2 sequence.

Two startup attempts produced no navigated route. One lifecycle manager aborted
because the bt_navigator change-state service was unavailable. Another attempt
stalled on a collision_monitor lifecycle response. Fresh worlds in new domains
completed the zero-noise baseline and the scripted southwest comparison. These
runs used a headless full Husky, the world pavement mask and one trial per nominal
condition. The raw logs, CSVs, per-run result files and first-choice logits for
this desktop run are stored under `runs/field4-kf7S62/`.

## Interruptions during motion

Each interruption used its own launch. After Gazebo reported displacement greater
than 0.65 m from the initial (4,3) location, the probe killed the selected test
process. Feedback times are wall seconds from injection to the executor's failure
message. The stationary check measures the largest horizontal displacement from
the first sample in the 5–10 second post-injection window.

| Interrupted process | Feedback time (s) | Settled displacement (m) | Commits | What survived |
|---|---:|---:|---:|---|
| Simulated GPS publisher | 1.02 | <0.001 | 0 | Worker paused at history version 0 |
| CUDA worker (two runs) | 0.22, 0.33 | <0.001 | 0 | Coordinator paused on a refused connection and stopped the executor |
| Coordinator | 2.05 | <0.001 | 0 | Executor stopped on heartbeat timeout; worker remained ready at version 0 |

The first worker-loss probe saved its result but hung during ROS teardown and was
terminated. The probe now detaches before the launch is stopped. The repeat passed and exited normally.
