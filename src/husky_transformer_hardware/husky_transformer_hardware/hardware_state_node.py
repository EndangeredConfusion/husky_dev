"""Read-only GPS/heading adapter. Publishes state, never velocity commands."""
import json
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import NavSatFix
from geometry_msgs.msg import QuaternionStamped
from std_msgs.msg import String
from husky_rl.cell_table import CellTable, CellTracker, default_table_path
from husky_transformer_hardware.hardware_state import HardwareState


class HardwareStateNode(Node):
    def __init__(self):
        super().__init__('transformer_hardware_state')
        defaults = dict(cell_table=default_table_path(), gps_fix_topic='/gps/fix',
                        heading_topic='/heading', state_topic='/transformer_hw/state',
                        timeout_s=1., max_sensor_skew_s=.25, max_horizontal_std_m=.5,
                        require_rtk=True, antenna_offset_x_m=0., antenna_offset_y_m=0.,
                        heading_offset_rad=0., heading_convention='cw_from_north',
                        reached_radius_m=1.5, off_walkway_m=6., calibration_confirmed=False,
                        bench_mode=False)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = lambda name: self.get_parameter(name).value
        table = CellTable.load(p('cell_table'))
        tracker = CellTracker(table, p('reached_radius_m'), p('off_walkway_m'), False)
        self.validator = HardwareState(table, tracker, p('timeout_s'), p('max_sensor_skew_s'),
            p('max_horizontal_std_m'), p('require_rtk'),
            (p('antenna_offset_x_m'), p('antenna_offset_y_m')),
            p('heading_offset_rad'), p('heading_convention'))
        self.calibrated = p('calibration_confirmed')
        self.bench = p('bench_mode')
        self.output = self.create_publisher(String, p('state_topic'), 10)
        self.create_subscription(NavSatFix, p('gps_fix_topic'), self.fix, qos_profile_sensor_data)
        self.create_subscription(QuaternionStamped, p('heading_topic'), self.heading, qos_profile_sensor_data)
        self.create_timer(.1, self.publish)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def heading(self, msg):
        q = msg.quaternion
        try:
            self.validator.set_heading([q.x, q.y, q.z, q.w], self.stamp(msg), self.now(), time.monotonic())
        except ValueError:
            pass  # publish() exposes invalidity and the rejection reason.

    def fix(self, msg):
        try:
            self.validator.set_fix(msg.latitude, msg.longitude, msg.status.status,
                msg.position_covariance, msg.position_covariance_type,
                self.stamp(msg), self.now(), time.monotonic())
        except ValueError:
            pass

    def publish(self):
        state = self.validator.snapshot(self.now(), time.monotonic())
        if not self.calibrated:
            state = dict(valid=False, reason='mounting/map calibration not confirmed')
        if self.now() < 1767225600:  # 2026-01-01 UTC: reject an unseeded boot clock.
            state = dict(valid=False, reason='system clock is not initialized')
        state['synthetic'] = self.bench
        self.output.publish(String(data=json.dumps(state, allow_nan=False)))


def main():
    rclpy.init()
    node = HardwareStateNode()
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
