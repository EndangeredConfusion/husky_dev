"""Build the keep-off-the-grass mask from what the ZED camera has seen so far. Simulation only.

  in : <ns>/sensors/camera_0/{image, depth_image, camera_info}, TF map -> camera
  out: <ns>/grass_mask  nav_msgs/OccupancyGrid (map frame, transient local):
       -1 not seen yet, 0 seen and not grass, 100 grass

Starts all unknown. For each frame, every grid cell on the ground within max_range_m that projects
into the image is looked up there: the pixel's depth must match the ground's (otherwise the cell is
hidden behind something, or by the robot's own deck), and the pixel's colour says grass or not.
Cells remember evidence, so seen ground stays known after the camera turns away; nearer views count
more. Nav2's static layers read the mask. Unseen ground stays unknown, which the planner may cross
at a high cost. Nothing here reads the world file; grass_mask is the ground-truth version.

Colour is a plain green test, tuned for Gazebo's flat colours: real grass needs its own classifier.
"""
import array
import os
import time
from collections import deque
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


def rotation(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def is_grass(rgb, threshold):
    """Green above both other channels by threshold of the sum; brightness cancels out. rgb: [..., 3].
    Not excess green (2g-r-b): the blue point markers, saturated by the sun, pass that."""
    c = rgb.astype(np.float32)
    return (c[..., 1] - np.maximum(c[..., 0], c[..., 2])) / np.maximum(c.sum(-1), 1.0) > threshold


class GrassEvidence:
    """Evidence grid (row 0 at y0): > 0 grass, < 0 not grass, near 0 not known."""

    def __init__(self, x0, y0, width, height, res, max_range=8.0, depth_tolerance=.12,
                 green=.08, decide=.5, limit=4.0):
        self.x0, self.y0, self.res = x0, y0, res
        self.max_range, self.tolerance, self.green = max_range, depth_tolerance, green
        self.decide, self.limit = decide, limit
        self.evidence = np.zeros((height, width), np.float32)

    def update(self, rgb, depth, k, rot, pos, ground_z):
        """rgb [h,w,3], depth [h,w] metres along the optical axis, camera pose rot/pos in map.
        Returns the number of cells seen."""
        rows, cols = self.evidence.shape
        n = int(self.max_range / self.res)
        ci, cj = int((pos[0]-self.x0) / self.res), int((pos[1]-self.y0) / self.res)
        i0, i1 = max(0, ci-n), min(cols, ci+n+1)
        j0, j1 = max(0, cj-n), min(rows, cj+n+1)
        if i0 >= i1 or j0 >= j1:
            return 0
        I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
        I, J = I.ravel(), J.ravel()
        d = np.stack([self.x0 + (I+.5)*self.res - pos[0], self.y0 + (J+.5)*self.res - pos[1],
                      np.full(I.shape, ground_z - pos[2])], 1)
        reach = np.hypot(d[:, 0], d[:, 1])
        cam = d @ rot  # map -> optical frame: x right, y down, z forward
        ok = (reach <= self.max_range) & (cam[:, 2] > .1)
        I, J, cam, reach = I[ok], J[ok], cam[ok], reach[ok]
        u = np.floor(k[0]*cam[:, 0]/cam[:, 2] + k[2]).astype(int)
        v = np.floor(k[4]*cam[:, 1]/cam[:, 2] + k[5]).astype(int)
        h, w = depth.shape
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        I, J, cam, reach, u, v = I[ok], J[ok], cam[ok], reach[ok], u[ok], v[ok]
        seen = depth[v, u]
        ok = np.isfinite(seen) & (np.abs(seen - cam[:, 2]) <= self.tolerance*cam[:, 2])
        I, J, reach, u, v = I[ok], J[ok], reach[ok], u[ok], v[ok]
        weight = np.minimum(1.0, (3.0/np.maximum(reach, .1))**2)
        vote = np.where(is_grass(rgb[v, u], self.green), weight, -weight)
        self.evidence[J, I] = np.clip(self.evidence[J, I] + vote, -self.limit, self.limit)
        return len(I)

    def grid(self):
        out = np.full(self.evidence.shape, -1, np.int8)
        out[self.evidence >= self.decide] = 100
        out[self.evidence <= -self.decide] = 0
        return out


def image_array(msg):
    """rgb8/bgr8/rgba8/bgra8 -> [h,w,3] RGB; 32FC1 -> [h,w] float."""
    if msg.encoding == '32FC1':
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step//4)[:, :msg.width]
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}[msg.encoding]
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    a = a[:, :msg.width*channels].reshape(msg.height, msg.width, channels)[..., :3]
    return a[..., ::-1] if msg.encoding.startswith('bgr') else a


class GrassCamera(Node):
    def __init__(self):
        if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232 or not os.environ.get('GZ_PARTITION', '').startswith('husky_transformer_stage67'):
            raise RuntimeError('Simulation requires isolated ROS domain and Gazebo partition')
        super().__init__('transformer_grass_camera')
        from husky_rl.cell_table import CellTable, default_table_path
        p = {k: self.declare_parameter(k, v).value for k, v in dict(
            namespace='a200_0000', resolution=0.1, border_m=15.0, max_range_m=8.0,
            green_threshold=0.08, update_hz=5.0, publish_hz=2.0, ground_frame='base_footprint').items()}
        centres = np.array(list(CellTable.load(default_table_path()).centers.values()))
        res, border = p['resolution'], p['border_m']
        x0, y0 = centres.min(0) - border
        width, height = (np.ceil((centres.max(0) - centres.min(0) + 2*border) / res)).astype(int)
        self.map = GrassEvidence(float(x0), float(y0), int(width), int(height), res,
                                 max_range=p['max_range_m'], green=p['green_threshold'])
        self.ground_frame = p['ground_frame']
        self.k = None
        self.images, self.depths = {}, {}  # stamp -> message, until both halves of a frame arrived
        self.frames = deque(maxlen=15)     # (stamp, image, depth, frame_id) waiting for TF
        self.dirty = True
        self.used_time = time.monotonic()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)  # launch remaps /tf to <ns>/tf
        ns = '/' + p['namespace']
        self.pub = self.create_publisher(OccupancyGrid, ns + '/grass_mask', QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        camera = ns + '/sensors/camera_0/'
        self.create_subscription(CameraInfo, camera + 'camera_info',
                                 lambda m: setattr(self, 'k', m.k), qos_profile_sensor_data)
        self.create_subscription(Image, camera + 'image',
                                 lambda m: self.on_half(m, self.images), qos_profile_sensor_data)
        self.create_subscription(Image, camera + 'depth_image',
                                 lambda m: self.on_half(m, self.depths), qos_profile_sensor_data)
        self.create_timer(1/p['update_hz'], self.process)
        self.create_timer(1/p['publish_hz'], self.publish)
        self.create_timer(10.0, self.check)
        self.publish()  # all unknown, so Nav2's static layers have a map to start from
        self.get_logger().info(f'camera grass mask {width}x{height} at {res} m, all unknown until seen')

    def on_half(self, msg, store):
        key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        store[key] = msg
        if key in self.images and key in self.depths:
            self.frames.append((Time.from_msg(msg.header.stamp), self.images.pop(key),
                                self.depths.pop(key), msg.header.frame_id))
        while len(store) > 10:
            store.pop(next(iter(store)))

    def process(self):
        """Use the newest frame whose exact-time camera pose is known."""
        if self.k is None:
            return
        for index in range(len(self.frames)-1, -1, -1):
            stamp, image, depth, frame = self.frames[index]
            try:
                t = self.tf.lookup_transform('map', frame, stamp).transform
                ground = self.tf.lookup_transform('map', self.ground_frame, stamp).transform.translation.z
            except TransformException:
                continue
            for _ in range(index+1):
                self.frames.popleft()
            pos = np.array([t.translation.x, t.translation.y, t.translation.z])
            if self.map.update(image_array(image), image_array(depth), self.k, rotation(t.rotation), pos, ground):
                self.dirty = True
                self.used_time = time.monotonic()
            return

    def check(self):
        if time.monotonic() - self.used_time > 10:
            self.get_logger().warn('no ground seen by the camera for 10 s; the grass mask is not growing')

    def publish(self):
        if not self.dirty:
            return
        self.dirty = False
        rows, cols = self.map.evidence.shape
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution, msg.info.width, msg.info.height = self.map.res, cols, rows
        msg.info.origin.position.x, msg.info.origin.position.y = self.map.x0, self.map.y0
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', self.map.grid().tobytes())
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = GrassCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
