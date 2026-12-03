"""Publish map -> odom from the GPS pose, so Nav2 works in the field86 cell-table frame. Simulation only.

  in : gps_pose_topic  husky_interfaces/EkfState  (gps_pose output, cell-table metres, ENU yaw)
       odom_topic      nav_msgs/Odometry          (<ns>/platform/odom/filtered, odom -> base_link)
  out: <ns>/tf         map -> odom

map is the cell-table frame. Odometry stays the smooth short-term source for Nav2's controller;
every GPS pose re-anchors it, so its drift never reaches map. The transform is published with
each odometry message and carries that message's stamp, so map -> odom always exists at the
latest odom -> base_link time (and the node needs no sim clock). Nothing is published until
both inputs have arrived, or while the GPS anchor is stale, so Nav2 sees missing localization
instead of an old anchor.
"""
import math
import os
import time
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from husky_interfaces.msg import EkfState


def yaw_of(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def map_to_odom(gps, odom):
    """Return (x, y, yaw) of odom in map, given base_link in map (gps) and in odom."""
    gx, gy, gyaw = gps
    ox, oy, oyaw = odom
    yaw = math.remainder(gyaw - oyaw, 2*math.pi)
    c, s = math.cos(yaw), math.sin(yaw)
    return gx - (c*ox - s*oy), gy - (s*ox + c*oy), yaw


def blend(old, new, alpha):
    """Move pose old (x, y, yaw) the fraction alpha towards new, yaw along the short way round."""
    dyaw = math.remainder(new[2] - old[2], 2*math.pi)
    return (old[0] + alpha*(new[0]-old[0]), old[1] + alpha*(new[1]-old[1]),
            math.remainder(old[2] + alpha*dyaw, 2*math.pi))


class GpsMapOdom(Node):
    def __init__(self):
        if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232 or not os.environ.get('GZ_PARTITION', '').startswith('husky_transformer_stage67'):
            raise RuntimeError('Simulation requires isolated ROS domain and Gazebo partition')
        super().__init__('transformer_gps_map_odom')
        self.declare_parameter('namespace', 'a200_0000')
        self.declare_parameter('gps_pose_topic', '/transformer_sim/gps/local_pose')
        self.declare_parameter('stale_s', 1.0)
        # Each GPS fix moves the anchor this fraction of the way (10 Hz fixes: ~1 s time constant).
        # Drift builds up slowly, so this still removes it, without snapping the pose at every fix,
        # which made the controller weave.
        self.declare_parameter('smoothing', 0.1)
        ns = '/' + self.get_parameter('namespace').value
        self.stale = float(self.get_parameter('stale_s').value)
        self.alpha = float(self.get_parameter('smoothing').value)
        if not 0 < self.alpha <= 1:
            raise ValueError('smoothing must be in (0, 1]')
        self.odom = self.anchor = None
        self.odom_time = self.anchor_time = 0.0
        self.odom_stamp = None
        # Clearpath namespaces TF; Nav2 under <ns> reads <ns>/tf.
        self.tf = self.create_publisher(TFMessage, ns + '/tf', 100)
        self.create_subscription(Odometry, ns + '/platform/odom/filtered', self.on_odom, 10)
        self.create_subscription(EkfState, self.get_parameter('gps_pose_topic').value, self.on_gps, 10)

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))
        self.odom_time = time.monotonic()
        self.odom_stamp = msg.header.stamp
        self.publish()

    def on_gps(self, msg):
        if self.odom is None or time.monotonic() - self.odom_time > self.stale:
            return
        gps = (msg.position_m.x, msg.position_m.y, msg.theta_rad)
        if not all(math.isfinite(v) for v in gps):
            return
        target = map_to_odom(gps, self.odom)
        if self.anchor is None or time.monotonic() - self.anchor_time > self.stale:
            self.anchor = target  # first fix, or after a gap: take it as is
        else:
            self.anchor = blend(self.anchor, target, self.alpha)
        self.anchor_time = time.monotonic()

    def publish(self):
        now = time.monotonic()
        if self.anchor is None or now - self.anchor_time > self.stale:
            return
        x, y, yaw = self.anchor
        t = TransformStamped()
        t.header.stamp = self.odom_stamp
        t.header.frame_id = 'map'
        t.child_frame_id = 'odom'
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw/2), math.cos(yaw/2)
        self.tf.publish(TFMessage(transforms=[t]))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = GpsMapOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
