"""Gazebo-only continuous executor: Nav2 drives, training primitives are bookkeeping. Simulation only.

Same command/feedback protocol, guards and MacroExecution as sim_executor, so the coordinator
and the policy history are unchanged: each decision is still one macro of five training
primitives (right turns and blocked forwards included), reported one by one and then as
'completed'. Only how a primitive is confirmed differs:

  right turn       logical only; confirmed at once (Nav2 orients the robot while driving)
  blocked forward  logical only; confirmed once the robot is within reach of its cell
  forward          confirmed when the robot is within reach_radius_m of the cell centre, or within
                   pass_radius_m of it and already heading on to the next cell (see passed()).

Nav2 (NavigateThroughPoses, map = cell-table frame, lidar costmaps) is sent the macro's A* path
up to route_horizon_m ahead, as its corner cells only (plus detour points and the last cell in
range), so the robot drives one straight line down each walk instead of re-aiming at every cell.
The robot drives through cells instead of stopping at each one. If Nav2's global costmap (built from the lidar) shows an
obstacle on the entered cell's centre (cells (4,1) and (12,1) have a planter on the centre),
the centre is replaced by the nearest clear point beside it (no inflation cost, so the robot
can turn there), leaning towards the next cell; the robot drives through that point, which
counts as passing the cell. Aiming at the blocked centre itself drives the robot nose-first
into the obstacle, where it cannot turn; leaving the cell out lets it cut across the field and
never pass the cell. Once a cell is confirmed the poses are resent without it, so Nav2 never
turns back for it. At the path's end only the goal cell is sent.

Re-routing: if the costmap shows the walk between the current cell and the one being entered
cut (some cross-section within cut_halfwidth_m of the straight leg has no free cell), that cell
is closed for the rest of the episode: removed from the
open cells (a forward into it becomes a blocked forward, like a wall in training) and from A*,
and the macro re-plans from the current cell, which counts as an A* event as in training. The
unreported primitive is discarded, so history only holds primitives that happened. A cell, not
the link, is closed: the pathfinding grid has no per-link walls. After max_reroutes in one macro
the decision fails. A Nav2 abort alone is not taken as a blocked walk (its controller also gives
up when squeezing past a planter): the goal is resent, up to max_retries times per primitive.

An 'initialize' that arrives before Nav2's navigator is active is held and completed once it
is (Nav2 can take over a minute to start), instead of accepting work Nav2 would reject.

If no new macro is accepted within idle_stop_s of one completing, the Nav2 goal is
cancelled. Any failure (stop, heartbeat, stale pose, timeout, Nav2 abort) cancels the goal
and publishes zero velocity.
"""
import json
import math
import time
import rclpy
from rclpy.action import ActionClient
from rclpy.signals import SignalHandlerOptions
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav2_msgs.action import NavigateThroughPoses
from husky_transformer_bridge.sim_executor import SimExecutor


class Nav2Executor(SimExecutor):
    def __init__(self):
        super().__init__()
        self.declare_parameter('namespace', 'a200_0000')
        self.declare_parameter('idle_stop_s', 3.0)
        self.declare_parameter('pass_radius_m', 2.0)
        self.idle_stop = float(self.get_parameter('idle_stop_s').value)
        self.pass_radius = float(self.get_parameter('pass_radius_m').value)
        self.declare_parameter('route_horizon_m', 20.0)
        self.declare_parameter('cut_halfwidth_m', 2.0)
        self.declare_parameter('max_reroutes', 3)
        self.declare_parameter('detour_range_m', 8.0)
        self.declare_parameter('max_retries', 2)
        self.max_retries = int(self.get_parameter('max_retries').value)
        self.retries = 0
        self.detour_range = float(self.get_parameter('detour_range_m').value)
        self.horizon = float(self.get_parameter('route_horizon_m').value)
        self.cut_halfwidth = float(self.get_parameter('cut_halfwidth_m').value)
        self.max_reroutes = int(self.get_parameter('max_reroutes').value)
        self.closed = set()  # cells found impassable this episode
        self.reroutes = 0
        self.nav = ActionClient(self, NavigateThroughPoses,
                                '/' + self.get_parameter('namespace').value + '/navigate_through_poses')
        self.goal_cell = self.goal_handle = None  # goal_cell: ((cell, (x, y)), ...) last sent
        self.detours = {}  # cell -> clear point used instead of its blocked centre
        self.costmap = None
        self.nav2_active = False
        self.pending_init = None
        self.nav2_state_call = None
        self.nav2_state_sent = 0.0
        self.nav2_state = self.create_client(
            GetState, '/' + self.get_parameter('namespace').value + '/bt_navigator/get_state')
        self.create_timer(1.0, self.poll_nav2)
        self.create_subscription(
            OccupancyGrid, '/' + self.get_parameter('namespace').value + '/global_costmap/costmap',
            lambda msg: setattr(self, 'costmap', msg),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.goal_serial = 0
        self.macro_done_time = None

    # ── Nav2 readiness ───────────────────────────────────────────────────────

    def poll_nav2(self):
        if self.nav2_active or not self.nav2_state.service_is_ready():
            return
        if self.nav2_state_call is not None:
            if time.monotonic() - self.nav2_state_sent < 3.0:
                return
            # No reply (a request made while Nav2 starts can be lost): ask again.
            self.nav2_state.remove_pending_request(self.nav2_state_call)
        self.nav2_state_sent = time.monotonic()
        call = self.nav2_state_call = self.nav2_state.call_async(GetState.Request())
        call.add_done_callback(lambda f: self.on_nav2_state(f) if f is self.nav2_state_call else None)

    def on_nav2_state(self, future):
        self.nav2_state_call = None
        result = future.result()
        if result is None or result.current_state.id != State.PRIMARY_STATE_ACTIVE:
            return
        self.nav2_active = True
        self.get_logger().info('Nav2 is active')
        if self.pending_init is not None:
            msg, self.pending_init = self.pending_init, None
            super().on_command(msg)

    def on_command(self, msg):
        try:
            op = json.loads(msg.data).get('op')
        except (ValueError, AttributeError):
            op = None
        if op == 'initialize' and not self.nav2_active:
            self.pending_init = msg
            self.get_logger().info('initialize received; waiting for Nav2 to become active')
            return
        if op == 'stop':
            self.pending_init = None
        if op == 'initialize':
            self.closed.clear()
        if op == 'execute':
            self.reroutes = 0
        super().on_command(msg)

    def plan(self, start, goal):
        if not self.closed:
            return super().plan(start, goal)
        from pathfinding.core.diagonal_movement import DiagonalMovement
        from pathfinding.core.grid import Grid
        from pathfinding.finder.a_star import AStarFinder
        from husky_transformer_bridge.sim_executor import WALKABILITY_MATRIX
        matrix = WALKABILITY_MATRIX.tolist()
        for x, y in self.closed:
            matrix[y][x] = 0
        grid = Grid(matrix=matrix)
        path, _ = AStarFinder(diagonal_movement=DiagonalMovement.never).find_path(
            grid.node(*start), grid.node(*goal), grid)
        return [(n.x, n.y) for n in path]

    # ── Nav2 goal handling ───────────────────────────────────────────────────

    def route(self, p):
        """Stops for Nav2: path cells from the one being entered, up to route_horizon_m from the robot
        (at least one), keeping corners, detoured cells and the last; straight-through cells are left
        to the costmaps, which keep the robot on the walk."""
        cells = [tuple(c) for c in self.engine.path]
        # At a goal the planner can retain a singleton path at the old cell.
        # An unblocked training forward still needs its actual destination.
        if not cells or cells[0] != tuple(p['end']):
            cells = [tuple(p['end'])]
        x, y = self.pose[:2]
        ahead = [cells[0]] + [c for c in cells[1:] if math.hypot(*(a-b for a, b in zip(self.table.center(c), (x, y)))) <= self.horizon]
        ahead = ahead[:next((i for i in range(1, len(ahead)) if ahead[i] != cells[i]), len(ahead))]  # contiguous
        stops, prev = [], tuple(p['start'])
        for i, cell in enumerate(ahead):
            nxt = cells[i+1] if i+1 < len(cells) else None
            # Only decide detours within detour_range_m (the lidar marks obstacles to 6 m; from
            # further a planter is half seen), and drop one the costmap has since marked.
            near = math.hypot(*(a-b for a, b in zip(self.table.center(cell), (x, y)))) <= self.detour_range
            if cell in self.detours and self.cost_at(self.detours[cell]) >= 99:  # now inscribed/lethal
                del self.detours[cell]
            if nxt and near and cell not in self.detours and self.blocked(cell):
                point = self.clear_point(cell, nxt)
                if point is not None:
                    self.detours[cell] = point
                    self.get_logger().info(f'cell {cell} centre blocked; passing it via {point[0]:.1f}, {point[1]:.1f}')
            corner = nxt is None or (cell[0]-prev[0], cell[1]-prev[1]) != (nxt[0]-cell[0], nxt[1]-cell[1])
            if corner or cell in self.detours or i == len(ahead)-1:
                stops.append(self.stop_for(cell))
            prev = cell
        return tuple(stops)

    def cost_at(self, point):
        """Global costmap value at (x, y); 0 without a costmap or outside it."""
        grid = self.costmap
        if grid is None:
            return 0
        info = grid.info
        i = int((point[0] - info.origin.position.x) / info.resolution)
        j = int((point[1] - info.origin.position.y) / info.resolution)
        return grid.data[j*info.width + i] if 0 <= i < info.width and 0 <= j < info.height else 0

    def cut(self, start, end):
        """True if some cross-section of the straight leg start -> end, within cut_halfwidth_m either
        side, has no free costmap cell (all inscribed or lethal): an obstacle across the whole walk.
        Unknown cells count as free."""
        grid = self.costmap
        if grid is None:
            return False
        (sx, sy), (ex, ey) = self.table.center(start), self.table.center(end)
        length = math.hypot(ex-sx, ey-sy)
        if length == 0:
            return False
        ux, uy = (ex-sx)/length, (ey-sy)/length
        info = grid.info
        res, ox, oy = info.resolution, info.origin.position.x, info.origin.position.y
        steps = int(self.cut_halfwidth / res)
        for k in range(int(length / res) + 1):
            cx, cy = sx + ux*k*res, sy + uy*k*res
            seen = free = False
            for m in range(-steps, steps+1):
                i, j = int((cx - uy*m*res - ox) / res), int((cy + ux*m*res - oy) / res)
                if not (0 <= i < info.width and 0 <= j < info.height):
                    continue
                seen = True
                if grid.data[j*info.width + i] < 99:
                    free = True
                    break
            if seen and not free:
                return True
        return False

    def reroute(self, cell, why):
        """Close cell for the episode and re-plan the macro from the current cell (an A* event)."""
        self.reroutes += 1
        if self.reroutes > self.max_reroutes:
            self.fail(f'{why}; gave up after {self.max_reroutes} re-routes')
            return
        self.closed.add(tuple(cell))
        self.engine.open_cells.discard(tuple(cell))
        self.engine.pending = None
        self.engine.path = []
        self.primitive = None
        self.detours.pop(tuple(cell), None)
        self.cancel_drive()
        self.get_logger().warn(f'{why}; closing cell {tuple(cell)} and re-planning from {tuple(self.cell)}')

    def lookahead(self):
        """Cell after the one being entered on the macro's A* path, or None at the path's end."""
        path = self.engine.path  # path[0] is the cell being entered once a forward is issued
        return tuple(path[1]) if len(path) > 1 else None

    def stop_for(self, cell):
        """(cell, point Nav2 drives through for it): the centre, or a clear point beside a blocked one."""
        cell = tuple(cell)
        return cell, self.detours.get(cell, self.table.center(cell))

    def drive_to(self, stops, start):
        """Send Nav2 through the stops' points in order; each pose faces along the walk into it."""
        stops = tuple(stops)
        if self.goal_cell == stops:
            return
        if not self.nav.server_is_ready():
            raise RuntimeError('Nav2 navigate_through_poses is not available')
        goal = NavigateThroughPoses.Goal()
        px, py = start
        for _, (tx, ty) in stops:
            heading = math.atan2(ty-py, tx-px) if (tx, ty) != (px, py) else self.pose[2]
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.pose.position.x, pose.pose.position.y = tx, ty
            pose.pose.orientation.z, pose.pose.orientation.w = math.sin(heading/2), math.cos(heading/2)
            goal.poses.append(pose)
            px, py = tx, ty
        self.goal_serial += 1
        serial = self.goal_serial
        self.goal_cell = stops
        self.goal_handle = None
        self.nav.send_goal_async(goal).add_done_callback(lambda f: self.on_goal_response(f, serial))

    def on_goal_response(self, future, serial):
        handle = future.result()
        if serial != self.goal_serial:  # superseded or cancelled meanwhile
            if handle.accepted:
                handle.cancel_goal_async()
            return
        if not handle.accepted:
            self.fail('Nav2 rejected goal')
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self.on_goal_result(f, serial))

    def on_goal_result(self, future, serial):
        status = future.result().status
        if serial != self.goal_serial or status == GoalStatus.STATUS_CANCELED:
            return
        if status == GoalStatus.STATUS_SUCCEEDED:
            # A goal sent just as the previous one is reached can come back succeeded at once, with
            # the robot still at the old one. Believe it only near the last stop; otherwise resend.
            x, y = self.goal_cell[-1][1]
            if math.hypot(x-self.pose[0], y-self.pose[1]) < self.reach_radius:
                return
        # Aborted, or ended short, while it was still the current goal: Nav2 did not get there.
        p = self.primitive
        if self.command is not None and p is not None and self.retries < self.max_retries:
            self.retries += 1
            self.get_logger().warn(f'Nav2 goal through cells {[c for c, _ in self.goal_cell]} ended with '
                                   f'status {status}; resending ({self.retries}/{self.max_retries})')
            self.goal_cell = self.goal_handle = None  # next tick resends
        elif self.command is not None and p is not None:
            self.fail(f'Nav2 goal through cells {[c for c, _ in self.goal_cell]} ended with status {status}')
        else:
            self.goal_cell = self.goal_handle = None

    def cancel_drive(self):
        self.goal_serial += 1
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        self.goal_cell = self.goal_handle = None

    def fail(self, reason):
        self.cancel_drive()
        super().fail(reason)

    # ── execution ────────────────────────────────────────────────────────────

    def blocked(self, cell, radius=.7):
        """True if the global costmap has an obstacle (inscribed or lethal) within radius of the cell
        centre. A lidar sees only an obstacle's surface, so the inside of a planter standing on the
        centre is not marked; its edge is, within ~0.5 m."""
        grid = self.costmap
        if grid is None:
            return False
        tx, ty = self.table.center(cell)
        info = grid.info
        res = info.resolution
        n = int(radius / res)
        ci = int((tx - info.origin.position.x) / res)
        cj = int((ty - info.origin.position.y) / res)
        for j in range(cj-n, cj+n+1):
            for i in range(ci-n, ci+n+1):
                if 0 <= i < info.width and 0 <= j < info.height and (i-ci)**2 + (j-cj)**2 <= n*n \
                        and grid.data[j*info.width + i] >= 99:  # costmap_2d: 99 inscribed, 100 lethal
                    return True
        return False

    def clear_point(self, cell, following, radius=1.8):
        """Nearest point to the cell centre, within radius, with no costmap cost (at least the
        inflation radius from any obstacle, so the Husky can turn there), leaning towards following.
        None if there is none."""
        grid = self.costmap
        if grid is None:
            return None
        tx, ty = self.table.center(cell)
        nx, ny = self.table.center(following)
        info = grid.info
        res, ox, oy = info.resolution, info.origin.position.x, info.origin.position.y
        n = int(radius / res)
        ci, cj = int((tx - ox) / res), int((ty - oy) / res)
        best, best_score = None, math.inf
        for j in range(cj-n, cj+n+1):
            for i in range(ci-n, ci+n+1):
                if not (0 <= i < info.width and 0 <= j < info.height) or grid.data[j*info.width + i] != 0:
                    continue
                x, y = ox + (i+.5)*res, oy + (j+.5)*res
                d = math.hypot(x-tx, y-ty)
                # Lidar can leave the far face of a planter unseen. Keep room for
                # its 0.5 m body, the rotating Husky footprint and tracking error.
                if d < 1.3 or d > radius:
                    continue
                score = d + .25*math.hypot(nx-x, ny-y)
                if score < best_score:
                    best, best_score = (x, y), score
        return best

    def near(self, cell):
        tx, ty = self.table.center(cell)
        return math.hypot(tx-self.pose[0], ty-self.pose[1]) < self.reach_radius

    def passed(self, cell, following):
        """True when the robot is within pass_radius_m of cell and already closer to following than
        cell is: a detour round an obstacle on the cell centre counts, cutting the corner does not."""
        if following is None:
            return False
        tx, ty = self.table.center(cell)
        nx, ny = self.table.center(following)
        x, y = self.pose[:2]
        return math.hypot(tx-x, ty-y) < self.pass_radius and math.hypot(nx-x, ny-y) < math.hypot(nx-tx, ny-ty)

    def tick(self):
        fresh = self.pose is not None and time.monotonic()-self.pose_time <= 1
        self.observations.publish(self.state_message(fresh))
        if not fresh:
            if self.command is not None:
                self.fail('simulation localization timeout')
            return
        if self.command is None:
            if self.goal_cell is not None and self.macro_done_time is not None \
                    and time.monotonic() - self.macro_done_time > self.idle_stop:
                self.cancel_drive()
            return
        if time.monotonic() - self.heartbeat_time > 2.0:
            self.fail('coordinator heartbeat timeout')
            return
        # Confirm every primitive the robot has already satisfied, in order, this tick.
        while self.command is not None:
            if self.primitive is None:
                try:
                    self.primitive = self.engine.next_primitive()
                except Exception as exc:
                    self.fail(str(exc))
                    return
                self.primitive_started = time.monotonic()
            p = self.primitive
            if p['primitive_action'] == 2 and not p['blocked']:
                following = self.lookahead()
                if self.cut(p['start'], p['end']):
                    self.reroute(p['end'], f'walk from {tuple(p["start"])} to {tuple(p["end"])} is blocked')
                    continue
                try:
                    self.drive_to(self.route(p), self.table.center(p['start']))
                except RuntimeError as exc:
                    self.fail(str(exc))
                    return
                if not (self.near(p['end']) or self.passed(p['end'], following)):
                    break
            elif p['blocked'] and not self.near(p['end']):
                if self.goal_cell is None:
                    self.drive_to((self.stop_for(p['end']),), self.table.center(p['end']))
                break
            self.confirm_primitive()
        if self.primitive is not None and time.monotonic()-self.primitive_started > 120:
            self.fail('primitive execution timeout')

    def confirm_primitive(self):
        p = self.primitive
        self.cell, self.direction = p['end'], p['direction']
        self.detours.pop(tuple(self.cell), None)
        self.retries = 0
        macro_done = self.engine.confirm(self.cell, self.direction)
        self.send('primitive_completed', primitive=self.engine.trace[-1])
        self.primitive = None
        if macro_done:
            self.send('completed', **self.engine.feedback())
            self.finished_ids.add(self.command['decision_id'])
            if len(self.finished_ids) > 1024:
                self.finished_ids = {self.command['decision_id']}
            self.command = None
            self.macro_done_time = time.monotonic()
            # Until the next decision arrives, keep heading on but drop the cell just confirmed,
            # so Nav2 does not turn back for a centre it could not reach.
            if self.goal_cell and len(self.goal_cell) > 1 and self.goal_cell[0][0] == tuple(self.cell):
                self.drive_to(self.goal_cell[1:], self.goal_cell[0][1])
            if self.engine.episode_steps >= self.engine.max_steps:
                self.paused = True
                self.cancel_drive()


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Nav2Executor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.command = node.primitive = None
        node.paused = True
        node.cancel_drive()
        node.stop()
        rclpy.spin_once(node, timeout_sec=.05)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
