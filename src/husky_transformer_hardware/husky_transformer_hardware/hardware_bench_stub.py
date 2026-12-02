"""Explicit bench-only execution substitute: synthetic GPS and JSON feedback.

No geometry_msgs/Twist publisher, no motor interface, no Gazebo dependency.
"""
import json
import math
import os
import time
import uuid
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import NavSatFix
from geometry_msgs.msg import QuaternionStamped
from husky_rl.cell_table import CellTable, default_table_path
from husky_rl.astar_node import OPEN_CELLS
from husky_transformer_hardware.hardware_coordinator import plan
from husky_transformer_bridge.macro_execution import MacroExecution


class BenchStub(Node):
    def __init__(self):
        super().__init__('transformer_bench_stub')
        if self.get_namespace() != '/transformer_hw/bench' or not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232:
            raise ValueError('Stub requires /transformer_hw/bench in an isolated nonzero ROS domain')
        self.declare_parameter('scenario', 'nominal')
        self.scenario = self.get_parameter('scenario').value
        self.table = CellTable.load(default_table_path())
        self.cell, self.direction = (4, 3), 0
        self.engine = MacroExecution(plan, OPEN_CELLS, [7., 2., 2., 2.])
        self.boot = str(uuid.uuid4())
        self.active = None
        self.lease = 0.
        self.pose_enabled = True
        self.health_enabled = True
        self.feedback_pub = self.create_publisher(String, 'feedback', 10)
        self.gps = self.create_publisher(NavSatFix, 'gps/fix', 10)
        self.heading = self.create_publisher(QuaternionStamped, 'heading', 10)
        self.create_subscription(String, 'command', self.command, 10)
        self.create_timer(.05, self.tick)

    def emit(self, status, **extra):
        data = dict(status=status, synthetic=True, **extra)
        self.feedback_pub.publish(String(data=json.dumps(data)))

    def command(self, msg):
        q = json.loads(msg.data)
        if q['op'] == 'lease':
            self.lease = time.monotonic()
        elif q['op'] == 'stop':
            self.active = None
            self.emit('stopped', stop_id=q['stop_id'])
        elif q['op'] == 'execute':
            if q.get('synthetic') is not True or self.active is not None:
                return
            if q['expires_at'] < self.get_clock().now().nanoseconds*1e-9:
                return
            identity = {k: q[k] for k in ('decision_id', 'epoch', 'history_version', 'state_seq', 'action')}
            self.active = identity
            self.started = time.monotonic()
            self.moved = False
            self.engine.begin(q['action'], self.cell, self.direction)
            self.emit('accepted', **identity)
            if self.scenario == 'pose_dropout':
                self.pose_enabled = False
            if self.scenario == 'executor_loss':
                self.health_enabled = False

    def tick(self):
        if self.health_enabled:
            self.emit('health', kind='bench_stub', boot_id=self.boot)
        if self.active and time.monotonic()-self.lease > 1.:
            self.emit('failed', **self.active, reason='coordinator lease expired')
            self.active = None
        if self.active and self.scenario in ('nominal', 'duplicate', 'bad_feedback'):
            age = time.monotonic()-self.started
            if age > .3 and not self.moved:
                for _ in range(5):
                    p = self.engine.next_primitive()
                    self.cell, self.direction = p['end'], p['direction']
                    self.engine.confirm(self.cell, self.direction)
                self.moved = True
            if age > .7:
                result = dict(self.active, **self.engine.feedback())
                if self.scenario == 'bad_feedback':
                    result['action'] = (result['action']+1) % 4
                self.emit('completed', **result)
                if self.scenario == 'duplicate':
                    self.emit('completed', **result)
                self.active = None
        if self.pose_enabled:
            stamp = self.get_clock().now().to_msg()
            heading = QuaternionStamped()
            heading.header.stamp = stamp
            angle = math.pi/2 + self.direction*math.pi/2
            heading.quaternion.z, heading.quaternion.w = math.sin(angle/2), math.cos(angle/2)
            self.heading.publish(heading)
            gps = NavSatFix()
            gps.header.stamp = stamp
            gps.header.frame_id = 'gps_link'
            gps.latitude, gps.longitude = self.table.frame.to_latlon(*self.table.center(self.cell))
            gps.status.status = 2
            gps.status.service = 1
            gps.position_covariance_type = 2
            gps.position_covariance = [.01, 0., 0., 0., .01, 0., 0., 0., .01]
            self.gps.publish(gps)


def main():
    rclpy.init()
    node = BenchStub()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
