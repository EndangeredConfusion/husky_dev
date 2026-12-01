"""Connect /transformer_sim/ to the simulated Clearpath Husky. Simulation only.

mode 'command': /transformer_sim/cmd_vel (Twist) -> <ns>/cmd_vel (TwistStamped, through twist_mux)
mode 'pose':    <ns>/platform/odom/filtered -> /transformer_sim/odom (odometry frame, drifts)
mode 'gps_pose': gps_pose EkfState (cell-table frame) -> /transformer_sim/odom, frame 'field86'

Run one process per mode, so losing the pose channel keeps the stop command path.
"""
import math
import os
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from husky_interfaces.msg import EkfState


class HuskySimAdapter(Node):
    def __init__(self):
        if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232 or not os.environ.get('GZ_PARTITION', '').startswith('husky_transformer_stage67'):
            raise RuntimeError('Simulation requires isolated ROS domain and Gazebo partition')
        super().__init__('transformer_husky_adapter')
        self.declare_parameter('mode', 'command')
        self.declare_parameter('namespace', 'a200_0000')
        self.declare_parameter('gps_pose_topic', '/transformer_sim/gps/local_pose')
        mode = self.get_parameter('mode').value
        ns = '/' + self.get_parameter('namespace').value
        if mode == 'command':
            self.out = self.create_publisher(TwistStamped, ns + '/cmd_vel', 10)
            self.create_subscription(Twist, '/transformer_sim/cmd_vel', self.on_twist, 10)
        elif mode == 'pose':
            self.out = self.create_publisher(Odometry, '/transformer_sim/odom', 10)
            self.create_subscription(Odometry, ns + '/platform/odom/filtered', self.out.publish, 10)
        elif mode == 'gps_pose':
            self.out = self.create_publisher(Odometry, '/transformer_sim/odom', 10)
            self.create_subscription(EkfState, self.get_parameter('gps_pose_topic').value, self.on_gps_pose, 10)
        else:
            raise ValueError("mode must be 'command', 'pose' or 'gps_pose'")

    def on_gps_pose(self, msg):
        # The executor's stale-pose gate needs advancing source stamps: keep the fix time.
        out = Odometry()
        out.header.stamp = msg.timestamp
        out.header.frame_id = 'field86'
        out.child_frame_id = 'base_link'
        out.pose.pose.position = msg.position_m
        out.pose.pose.orientation.z = math.sin(msg.theta_rad / 2)
        out.pose.pose.orientation.w = math.cos(msg.theta_rad / 2)
        self.out.publish(out)

    def on_twist(self, msg):
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = 'base_link'
        out.twist = msg
        self.out.publish(out)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = HuskySimAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
