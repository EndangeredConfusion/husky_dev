"""Drive the Husky sim executor with fixed goal decisions (no GPU worker). Simulation only.

Stands in for sim_coordinator to check map alignment and Husky motion, keeping the
execution-feedback contract: each decision is one macro of up to five primitive steps.
For every completed primitive it logs the executor's cell, the odometry pose in the
cell-table frame and, when available, Gazebo ground truth, so odometry drift and
cell-centre error are measured separately.

    ros2 launch husky_transformer_bridge husky_sim.launch.py      # in another shell
    python3 bench/transformer_execution/husky_scripted_run.py --goals 3 3 1 --output /tmp/husky_run.jsonl
"""
import argparse
import json
import math
import os
import time
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import TwistStamped
from husky_rl.cell_table import CellTable, default_table_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--goals', type=int, nargs='+', required=True, help='Goal index (0-3) per decision')
    p.add_argument('--lambda-values', type=float, nargs=4, default=[7.0, 2.0, 2.0, 2.0])
    p.add_argument('--odom-origin', type=float, nargs=3, required=True, help='Spawn x y yaw (world)')
    p.add_argument('--ground-truth', default='/a200_0000/ground_truth/pose', help='TF topic; "" to skip')
    p.add_argument('--output', required=True)
    p.add_argument('--fault', choices=['none', 'heartbeat', 'stop'], default='none',
                   help='heartbeat: stop renewing the lease; stop: send op stop. Injected mid-drive.')
    p.add_argument('--trajectory', help='Also write Gazebo true pose and commanded velocity at 10 Hz here (JSONL)')
    p.add_argument('--fault-after-s', type=float, default=8.0, help='Seconds into the first decision')
    a = p.parse_args()
    if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232:
        raise RuntimeError('Simulation domains only')
    table = CellTable.load(default_table_path())
    rclpy.init()
    node = Node('transformer_husky_scripted_run')
    out = open(a.output, 'w')
    st = dict(state=None, feedback=[], odom=None, truth=None)
    ox, oy, oyaw = a.odom_origin

    def on_odom(msg):
        q, pp = msg.pose.pose.orientation, msg.pose.pose.position
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        c, s = math.cos(oyaw), math.sin(oyaw)
        st['odom'] = (ox + c*pp.x - s*pp.y, oy + s*pp.x + c*pp.y, yaw + oyaw)

    def on_truth(msg):
        for t in msg.transforms:
            if t.child_frame_id.endswith('a200_0000') or t.child_frame_id.endswith('robot'):
                q, pp = t.transform.rotation, t.transform.translation
                st['truth'] = (pp.x, pp.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))

    def log(kind, **data):
        out.write(json.dumps(dict(t=time.monotonic(), kind=kind, **data)) + '\n')
        out.flush()
        print(kind, json.dumps(data), flush=True)

    def on_feedback(msg):
        d = json.loads(msg.data)
        st['feedback'].append(d)
        extra = {}
        if d['status'] in ('primitive_completed', 'completed'):
            cell = tuple(d['primitive']['end']) if 'primitive' in d else None
            extra['odom'] = st['odom']
            extra['truth'] = st['truth']
            if cell:
                cx, cy = table.center(cell)
                if st['odom']:
                    extra['odom_err_m'] = math.hypot(st['odom'][0]-cx, st['odom'][1]-cy)
                if st['truth']:
                    extra['truth_err_m'] = math.hypot(st['truth'][0]-cx, st['truth'][1]-cy)
                if st['odom'] and st['truth']:
                    extra['drift_m'] = math.hypot(st['odom'][0]-st['truth'][0], st['odom'][1]-st['truth'][1])
                    extra['yaw_drift_deg'] = math.degrees(math.remainder(st['odom'][2]-st['truth'][2], 2*math.pi))
        log('feedback', **d, **extra)

    node.create_subscription(String, '/transformer_sim/state', lambda m: st.__setitem__('state', json.loads(m.data)), 10)
    node.create_subscription(String, '/transformer_sim/feedback', on_feedback, 100)
    node.create_subscription(Odometry, '/transformer_sim/odom', on_odom, 10)
    if a.ground_truth:
        node.create_subscription(TFMessage, a.ground_truth, on_truth, 10)
    if a.trajectory:
        track = open(a.trajectory, 'w')
        cmd = {'v': 0.0, 'w': 0.0}

        def on_cmd(msg):
            cmd['v'], cmd['w'] = msg.twist.linear.x, msg.twist.angular.z
        node.create_subscription(TwistStamped, '/a200_0000/cmd_vel', on_cmd, 10)
        node.create_timer(.1, lambda: st['truth'] and track.write(json.dumps(dict(
            t=time.monotonic(), truth=st['truth'], v=cmd['v'], w=cmd['w'],
            cell=st['state'] and st['state']['cell'])) + '\n'))
    command = node.create_publisher(String, '/transformer_sim/command', 10)
    heartbeat = node.create_publisher(String, '/transformer_sim/heartbeat', 10)
    lease = {'on': True}
    node.create_timer(.5, lambda: lease['on'] and heartbeat.publish(String(data='scripted')))

    def spin_until(pred, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            if pred():
                return True
        return False

    def last(statuses):
        return st['feedback'] and st['feedback'][-1]['status'] in statuses

    try:
        if not spin_until(lambda: st['state'] and st['state']['pose_seq'] > 0 and st['odom']
                          and command.get_subscription_count() > 0, 120):
            raise TimeoutError('No executor state with pose')
        spin_until(lambda: False, 1.0)  # let discovery settle in both directions
        log('start', state=st['state'], odom=st['odom'], truth=st['truth'])
        command.publish(String(data=json.dumps(dict(op='initialize', lambda_values=a.lambda_values))))
        print('initializing (with Nav2 this waits until Nav2 is active, which can take a minute or two)', flush=True)
        if not spin_until(lambda: last(('initialized', 'failed')), 300) or not last(('initialized',)):
            raise RuntimeError('Initialization failed: ' + json.dumps(st['feedback'][-1:]))
        if a.fault != 'none':
            command.publish(String(data=json.dumps(dict(
                op='execute', decision_id='fault-0', epoch='scripted', history_version=0,
                state_seq=0, action=a.goals[0], start=st['state']['cell']))))
            spin_until(lambda: False, a.fault_after_s - 1)
            before = st['truth']
            spin_until(lambda: False, 1.0)
            moving_from = st['truth']
            speed = math.hypot(moving_from[0]-before[0], moving_from[1]-before[1])  # m per wall second
            if a.fault == 'heartbeat':
                lease['on'] = False
            else:
                command.publish(String(data=json.dumps(dict(op='stop'))))
            injected = time.monotonic()
            if not spin_until(lambda: any(f['status'] == 'failed' for f in st['feedback']), 10):
                raise RuntimeError('No failure feedback after fault')
            failed_after = time.monotonic() - injected
            spin_until(lambda: False, 3.0)
            settled = st['truth']
            spin_until(lambda: False, 5.0)
            later = st['truth']
            drift = math.hypot(later[0]-settled[0], later[1]-settled[1])
            commits = [f for f in st['feedback'] if f['status'] == 'completed']
            ok = speed > .05 and drift < .05 and not commits
            log('fault_result', fault=a.fault, failure_latency_s=failed_after, speed_before_fault_m_per_s=speed,
                motion_3_to_8s_after_m=drift, completed=len(commits), passed=ok,
                reasons=[f.get('reason') for f in st['feedback'] if f['status'] == 'failed'])
            if not ok:
                raise RuntimeError('Robot not moving at the fault, kept moving after it, or a macro completed')
            return
        expected = list(st['state']['cell'])
        for i, goal in enumerate(a.goals):
            # Wait for a state message showing the executor idle at the cell its last feedback reported.
            st['state'] = None
            if not spin_until(lambda: st['state'] and not st['state']['busy'] and st['state']['cell'] == expected, 5):
                raise TimeoutError(f'Executor not idle at {expected}: {st["state"]}')
            st['feedback'].clear()
            started = time.monotonic()
            command.publish(String(data=json.dumps(dict(
                op='execute', decision_id=f'scripted-{i}', epoch='scripted', history_version=i,
                state_seq=i, action=goal, start=st['state']['cell']))))
            if not spin_until(lambda: last(('completed', 'failed')), 5*130):
                raise TimeoutError(f'Decision {i} did not finish')
            if last(('failed',)):
                raise RuntimeError('Decision failed: ' + json.dumps(st['feedback'][-1]))
            expected = list(st['feedback'][-2]['primitive']['end'])
            log('decision_done', index=i, goal=goal, seconds=time.monotonic()-started)
        log('run_complete')
    finally:
        command.publish(String(data=json.dumps(dict(op='stop'))))
        spin_until(lambda: False, .3)
        out.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
