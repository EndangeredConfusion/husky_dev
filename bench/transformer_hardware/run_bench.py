"""Static physical-chain bench: real GPU, ROS inputs, no motors or Gazebo."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenario', choices=['nominal', 'duplicate', 'bad_feedback', 'cancel',
        'pose_dropout', 'executor_loss', 'worker_loss', 'coordinator_loss'], default='nominal')
    p.add_argument('--gpu-python', default=str(Path.home()/'transformer_deployment/venv/bin/python'))
    a = p.parse_args()
    if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232 or os.environ.get('ROS_LOCALHOST_ONLY') != '1':
        raise RuntimeError('Set an unused nonzero ROS_DOMAIN_ID and ROS_LOCALHOST_ONLY=1')
    if a.output.exists():
        raise RuntimeError('Choose a fresh output directory')
    a.output.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[2]
    socket = a.output/'worker.sock'
    children, logs = {}, []
    def spawn(name, args):
        log = (a.output/(name+'.log')).open('w')
        logs.append(log)
        children[name] = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    node = None
    try:
        spawn('worker', [a.gpu_python, '-m', 'husky_transformer_policy.policy_worker',
                         '--model-dir', str(repo/'models/transformer'), '--socket', str(socket)])
        until = time.monotonic()+60
        while not socket.exists():
            if children['worker'].poll() is not None or time.monotonic() > until:
                raise RuntimeError('Worker failed to become ready')
            time.sleep(.1)
        ns = '/transformer_hw/bench'
        def ros(module, *params):
            return [sys.executable, '-m', 'husky_transformer_hardware.'+module,
                    '--ros-args', '-r', '__ns:='+ns, *params]
        spawn('state', ros('hardware_state_node', '-p', 'gps_fix_topic:='+ns+'/gps/fix',
            '-p', 'heading_topic:='+ns+'/heading', '-p', 'state_topic:='+ns+'/state',
            '-p', 'calibration_confirmed:=true', '-p', 'bench_mode:=true'))
        spawn('coordinator', ros('hardware_coordinator', '-p', 'socket_path:='+str(socket),
            '-p', 'bench_mode:=true', '-p', 'max_decisions:=6', '-p', 'enable_controller:=false'))
        spawn('stub', ros('hardware_bench_stub', '-p', 'scenario:='+a.scenario))
        import rclpy
        from std_msgs.msg import String
        rclpy.init()
        node = rclpy.create_node('hardware_bench_probe')
        records = []
        latest = {}
        def receive(topic, msg):
            value = json.loads(msg.data)
            latest[topic] = value
            records.append(dict(topic=topic, monotonic=time.monotonic(), data=value))
        for topic in ('state', 'status', 'audit', 'feedback', 'command'):
            node.create_subscription(String, ns+'/'+topic, lambda m, t=topic: receive(t, m), 100)
        control = node.create_publisher(String, ns+'/control', 10)
        def wait(predicate, seconds=30):
            end = time.monotonic()+seconds
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=.05)
                if predicate():
                    return
            raise TimeoutError('Bench condition timed out: '+json.dumps(latest.get('status')))
        wait(lambda: latest.get('state', {}).get('valid') and
             latest.get('feedback', {}).get('status') == 'health' and control.get_subscription_count() == 1)
        # A pre-existing publisher could hide unintended control. Reject every velocity topic.
        topics = node.get_topic_names_and_types()
        assert not any('cmd_vel' in name for name, _ in topics), topics
        control.publish(String(data=json.dumps(dict(op='start', lambda_values=[7.,2.,2.,2.], direction=0))))
        accepted = lambda: any(r['topic']=='feedback' and r['data'].get('status')=='accepted' for r in records)
        wait(accepted)
        if a.scenario == 'cancel':
            control.publish(String(data='{"op":"cancel"}'))
        elif a.scenario in ('worker_loss', 'coordinator_loss'):
            target = 'worker' if a.scenario == 'worker_loss' else 'coordinator'
            os.killpg(children[target].pid, signal.SIGKILL)
        if a.scenario in ('nominal', 'duplicate'):
            wait(lambda: latest.get('status', {}).get('committed') == 6 and latest['status'].get('stopped'))
        elif a.scenario == 'coordinator_loss':
            wait(lambda: any(r['topic']=='feedback' and r['data'].get('reason')=='coordinator lease expired'
                             for r in records))
        else:
            wait(lambda: latest.get('status', {}).get('stopped') and not latest['status']['running'])
        # Observe a quiet interval after stopping: no new execute or history commit.
        stop_time = time.monotonic()
        wait(lambda: time.monotonic()-stop_time > 1.2, seconds=3)
        later = [r for r in records if r['monotonic'] > stop_time]
        assert not any(r['topic']=='command' and r['data'].get('op')=='execute' for r in later)
        assert not any(r['topic']=='audit' and r['data'].get('event')=='history_committed' for r in later)
        from husky_transformer_policy.protocol import request
        worker = None if a.scenario=='worker_loss' else request(socket, 'status')
        commits = [r for r in records if r['topic']=='audit' and r['data'].get('event')=='history_committed']
        expected = 6 if a.scenario in ('nominal', 'duplicate') else 0
        assert len(commits) == expected, commits
        if worker:
            assert worker['history_version'] == worker['history_size'] == expected, worker
        if a.scenario == 'duplicate':
            assert sum(r['topic']=='audit' and r['data'].get('event')=='duplicate_ack' for r in records) == 6
        assert not any('cmd_vel' in name for name, _ in node.get_topic_names_and_types())
        result = dict(status='PASS', scenario=a.scenario, commits=len(commits), worker=worker,
                      no_velocity_topics=True, no_execute_after_stop=True, synthetic_inputs=True)
        (a.output/'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        if node:
            (a.output/'records.json').write_text(json.dumps(records))
            node.destroy_node()
            rclpy.shutdown()
        for proc in children.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
        for proc in children.values():
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        for log in logs:
            log.close()


if __name__ == '__main__':
    main()
