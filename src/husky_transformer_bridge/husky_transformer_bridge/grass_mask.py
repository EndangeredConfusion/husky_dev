"""Publish a keep-off-the-grass mask for Nav2, built from the world file's pavement. Simulation only.

  out: <ns>/grass_mask  nav_msgs/OccupancyGrid (map frame, transient local): 100 grass, 0 pavement

Every pavement visual (boxes and discs) in the world SDF is drawn as free, everything else in
the area round the training grid is grass. Nav2's costmaps read this as a static layer before
inflation, so the planner keeps the robot's centre away from grass edges like any obstacle.
Every leg between adjacent training cells stays at least 1.28 m from grass, so the default
pavement_margin_m (widens pavement) is 0. This is the ground-truth baseline for a camera-built mask.
"""
import math
import os
import re
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid
from ament_index_python.packages import get_package_share_directory


def pavement_shapes(sdf_text):
    """[(kind, x, y, yaw, a, b)]: box half sizes a, b or disc radius a, from the 'pavement' model."""
    start = sdf_text.index('<model name="pavement">')
    model = sdf_text[start:sdf_text.index('</model>', start)]
    shapes = []
    for m in re.finditer(r'<pose>([^<]+)</pose><geometry><(box|cylinder)>(.*?)</\2>', model):
        x, y, _, _, _, yaw = map(float, m.group(1).split())
        if m.group(2) == 'box':
            sx, sy, _ = map(float, re.search(r'<size>([^<]+)', m.group(3)).group(1).split())
            shapes.append(('box', x, y, yaw, sx/2, sy/2))
        else:
            shapes.append(('disc', x, y, 0.0, float(re.search(r'<radius>([^<]+)', m.group(3)).group(1)), 0.0))
    return shapes


def grass_grid(shapes, x0, y0, width, height, res, margin):
    """int8 array [height, width], row 0 at y0: 100 where no pavement within margin, else 0."""
    xs = x0 + (np.arange(width) + .5) * res
    ys = y0 + (np.arange(height) + .5) * res
    X, Y = np.meshgrid(xs, ys)
    paved = np.zeros(X.shape, bool)
    for kind, x, y, yaw, a, b in shapes:
        dx, dy = X - x, Y - y
        if kind == 'disc':
            paved |= dx*dx + dy*dy <= (a + margin)**2
        else:
            c, s = math.cos(yaw), math.sin(yaw)
            paved |= (np.abs(c*dx + s*dy) <= a + margin) & (np.abs(-s*dx + c*dy) <= b + margin)
    return np.where(paved, 0, 100).astype(np.int8)


class GrassMask(Node):
    def __init__(self):
        if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232 or not os.environ.get('GZ_PARTITION', '').startswith('husky_transformer_stage67'):
            raise RuntimeError('Simulation requires isolated ROS domain and Gazebo partition')
        super().__init__('transformer_grass_mask')
        from husky_rl.cell_table import CellTable, default_table_path
        p = {k: self.declare_parameter(k, v).value for k, v in dict(
            namespace='a200_0000', world='rpi_86_field', resolution=0.1,
            pavement_margin_m=0.0, border_m=15.0).items()}
        path = os.path.join(get_package_share_directory('husky_bringup'), 'worlds', p['world'] + '.sdf')
        shapes = pavement_shapes(open(path).read())
        table = CellTable.load(default_table_path())
        centres = np.array(list(table.centers.values()))
        res, border = p['resolution'], p['border_m']
        x0, y0 = centres.min(0) - border
        width, height = (np.ceil((centres.max(0) - centres.min(0) + 2*border) / res)).astype(int)
        grid = grass_grid(shapes, x0, y0, width, height, res, p['pavement_margin_m'])
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution, msg.info.width, msg.info.height = res, int(width), int(height)
        msg.info.origin.position.x, msg.info.origin.position.y = float(x0), float(y0)
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.ravel().tolist()
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(OccupancyGrid, '/' + p['namespace'] + '/grass_mask', qos)
        self.pub.publish(msg)
        self.get_logger().info(f'grass mask {width}x{height} at {res} m from {len(shapes)} pavement shapes, '
                               f'{100*np.mean(grid == 0):.1f}% paved')


def main():
    rclpy.init()
    node = GrassMask()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
