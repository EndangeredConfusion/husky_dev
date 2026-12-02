"""Validate the physical launch against live sensors without an executor."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import rclpy
from std_msgs.msg import String


def main():
    socket = '/tmp/husky_hardware_readonly_check.sock'
    if Path(socket).exists():
        raise RuntimeError('Existing check socket; do not interfere with its worker')
    rclpy.init(domain_id=0)
    node = rclpy.create_node('hardware_readonly_probe')
    records = dict(state=[], status=[], audit=[], command=[])
    for key in records:
        node.create_subscription(String, '/transformer_hw/'+key,
            lambda msg, k=key: records[k].append(json.loads(msg.data)), 30)
    control = node.create_publisher(String, '/transformer_hw/control', 10)
    proc = None
    try:
        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=.1)
        assert not node.get_publishers_info_by_topic('/cmd_vel'), 'Existing velocity publisher: check aborted'
        proc = subprocess.Popen(['ros2', 'launch', 'husky_transformer_hardware', 'hardware.launch.py',
                                 'socket_path:='+socket], start_new_session=True)
        end = time.monotonic()+45
        while time.monotonic() < end and (not records['state'] or not records['status'] or not Path(socket).exists()):
            rclpy.spin_once(node, timeout_sec=.1)
        assert records['state'] and records['status'] and Path(socket).exists()
        assert records['state'][-1]['valid'] is False
        control.publish(String(data='{"op":"start","lambda_values":[7,2,2,2],"direction":0}'))
        end = time.monotonic()+3
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
        assert any(x['event']=='control_rejected' for x in records['audit'])
        assert not any(x.get('op')=='execute' for x in records['command'])
        assert not node.get_publishers_info_by_topic('/cmd_vel')
        assert all(not x['running'] and x['committed']==0 for x in records['status'])
        print(json.dumps(dict(status='PASS', live_state=records['state'][-1],
                              start_rejected=True, no_execute=True, cmd_vel_publishers=0)), flush=True)
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
