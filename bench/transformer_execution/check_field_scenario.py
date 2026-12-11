"""Run one isolated full-Husky CUDA scenario; see the phase 4 instructions."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from husky_interfaces.msg import EkfState
from husky_rl.cell_table import CellTable, default_table_path
from husky_transformer_bridge.macro_execution import GOALS
from husky_transformer_policy.protocol import request

STARTS = [(3, 1), (13, 1), (3, 9), (13, 9)]
FAULTS = {'gps': 'sim_gps', 'worker': 'policy_worker', 'coordinator': 'sim_coordinator'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', choices=[f'goal{i}' for i in range(4)] + list(FAULTS) + ['noise'])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--policy-python', default='~/miniconda3/envs/husky-gazebo-policy/bin/python')
    args = parser.parse_args()
    domain = int(os.environ.get('ROS_DOMAIN_ID', '0'))
    require(1 <= domain <= 232 and os.environ.get('ROS_LOCALHOST_ONLY') == '1',
            'Set an unused nonzero ROS_DOMAIN_ID and ROS_LOCALHOST_ONLY=1')
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    os.environ['GZ_PARTITION'] = f'husky_transformer_stage67_field_{os.getpid()}'
    fault = args.scenario in FAULTS
    target = int(args.scenario[-1]) if args.scenario.startswith('goal') else 0
    start = (4, 3) if fault else STARTS[target]
    weights = [2]*4
    weights[target] = 7
    noise = .12 if args.scenario == 'noise' else 0.
    table = CellTable.load(default_table_path())
    origin, destination = table.center(start), table.center(GOALS[target])
    command = ['ros2', 'launch', 'husky_transformer_bridge', 'husky_sim.launch.py',
               'headless:=true', 'policy:=cuda', 'grass_source:=world', 'max_decisions:=3',
               'policy_python:='+os.path.expanduser(args.policy_python),
               'lambda_values:='+','.join(map(str, weights)), f'gps_noise_std_m:={noise}',
               'start_cell:='+','.join(map(str, start)), 'csv_path:='+str(directory/'decisions.csv')]
    result = dict(scenario=args.scenario, command=command, passed=False)
    poses, feedback, events = [], [], []
    rclpy.init()
    node = rclpy.create_node('field_scenario_probe')

    def truth(msg):
        for tf in msg.transforms:
            if tf.child_frame_id == 'a200_0000/robot':
                p = tf.transform.translation
                poses.append((time.monotonic(), p.x, p.y))

    stationary_errors = []

    def gps_pose(msg):
        if (poses and not events and time.monotonic()-poses[-1][0] < .3
                and math.dist(poses[-1][1:], origin) < .03):
            stationary_errors.append((msg.position_m.x-origin[0], msg.position_m.y-origin[1]))

    node.create_subscription(EkfState, '/transformer_sim/gps/local_pose', gps_pose, 10)
    node.create_subscription(TFMessage, '/a200_0000/ground_truth/pose', truth, qos_profile_sensor_data)
    node.create_subscription(String, '/transformer_sim/feedback',
                             lambda m: feedback.append((time.monotonic(), json.loads(m.data))), 100)
    log = directory/'launch.log'
    with log.open('w') as out, log.open() as stream:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        injected = None
        pids = {}
        try:
            deadline = time.monotonic()+300
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.03)
                for line in stream:
                    if 'Aborting bringup' in line:
                        raise RuntimeError('Nav2 lifecycle manager aborted bringup; see launch.log')
                    match = re.search(r'\[([a-z_]+)-\d+\]: process started with pid \[(\d+)\]', line)
                    if match:
                        pids[match[1]] = int(match[2])
                    if '[sim_coordinator-' in line and '{"event"' in line:
                        events.append(json.JSONDecoder().raw_decode(line[line.index('{"event"'):])[0])
                require(proc.poll() is None, 'launch exited early')
                if not fault:
                    require(not any(e['event']=='paused' for e in events), 'coordinator paused')
                    if any(e['event']=='run_complete' for e in events):
                        break
                    continue
                if injected is None and poses and math.dist(poses[-1][1:], origin) > .65:
                    worker = pids['policy_worker']
                    argv = Path(f'/proc/{worker}/cmdline').read_bytes().decode().split('\0')
                    sock = argv[argv.index('--socket')+1]
                    pid = pids[FAULTS[args.scenario]]
                    require(os.getpgid(pid)==proc.pid, 'fault target outside test launch')
                    result['before'] = request(sock, 'status')
                    injected = time.monotonic()
                    os.kill(pid, signal.SIGKILL)
                if injected is not None and time.monotonic()-injected >= 10:
                    break
            else:
                raise TimeoutError('scenario timed out')
            commits = [e for e in events if e['event']=='history_committed']
            require(poses, 'no Gazebo model poses')
            if stationary_errors:
                result['stationary_gps_samples'] = len(stationary_errors)
                result['stationary_gps_rms_xy_m'] = [
                    math.sqrt(sum(v[i]**2 for v in stationary_errors)/len(stationary_errors))
                    for i in (0, 1)]
            if fault:
                stopped = [(t,f) for t,f in feedback if t>=injected and f.get('status')=='failed']
                require(stopped, 'no executor failure after injection')
                samples = [p for p in poses if injected+5 <= p[0] <= injected+10]
                require(samples and samples[-1][0]-samples[0][0]>4.5, 'missing settled poses')
                drift = max(math.dist(p[1:], samples[0][1:]) for p in samples)
                result.update(failure_s=stopped[0][0]-injected, reason=stopped[0][1].get('reason'),
                              settled_drift_m=drift, commits=len(commits))
                require(drift<.05 and not commits and result['before']['history_version']==0,
                        'movement continued or interrupted macro committed')
                if args.scenario != 'worker':
                    result['after'] = request(sock, 'status')
                    require(result['after']['history_version']==0, 'worker history advanced')
                else:
                    require(not Path(f'/proc/{worker}').exists(), 'worker still present')
            else:
                decisions = [e['decision'] for e in events if e['event']=='decision']
                result.update(actions=[e['action'] for e in decisions], end_cells=[e['feedback']['end_cell'] for e in commits],
                              closest_goal_m=min(math.dist(p[1:], destination) for p in poses),
                              goal_distance_m=math.dist(poses[-1][1:], destination), gps_noise_std_m=noise)
                require(len(decisions)==len(commits)==3 and decisions[0]['start']==list(start), 'decision count/start mismatch')
                for i,(decision,commit) in enumerate(zip(decisions,commits)):
                    f=commit['feedback']
                    require(decision['action']==f['action'] and decision['history_version']==i
                            and f['decision_id']==decision['decision_id'] and f['primitive_steps']==5
                            and commit['worker']['history_version']==i+1, 'policy/feedback mismatch')
                require(result['end_cells'][-1]==list(GOALS[target]) and result['goal_distance_m']<1.5,
                        'target not reached')
                result['all_choices_match_highest_weight'] = all(a == target for a in result['actions'])
                require(result['all_choices_match_highest_weight'],
                        'reached target, but not every policy choice matched its highest weight')
            result['passed'] = True
        except Exception as exc:
            result['error'] = str(exc)
            raise
        finally:
            (directory/'result.json').write_text(json.dumps(result, indent=2)+'\n')
            (directory/'audit.json').write_text(json.dumps(events)+'\n')
            with (directory/'poses.csv').open('w') as f:
                csv.writer(f).writerows(poses)
            try:
                # Detach the ROS probe while the Gazebo bridges are still alive.
                node.destroy_node()
                rclpy.shutdown()
            finally:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(10)
    print(json.dumps(result), flush=True)


if __name__=='__main__':
    main()
