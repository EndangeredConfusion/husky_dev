"""Nav2 executor and GPS map->odom checks without constructing a ROS node or publisher."""
import math
from types import SimpleNamespace as NS
from unittest.mock import patch
from nav_msgs.msg import OccupancyGrid
from husky_transformer_bridge.gps_map_odom import blend, map_to_odom
from husky_transformer_bridge.nav2_executor import Nav2Executor
from husky_transformer_bridge.sim_executor import SimExecutor

CENTRES = {(11, 1): (0.0, 0.0), (12, 1): (8.0, 0.0), (13, 1): (16.0, 0.0)}
TABLE = NS(center=lambda c: CENTRES[tuple(c)])


def executor(pose=(0.0, 0.0, 0.0), costmap=None):
    return NS(pose=pose, table=TABLE, reach_radius=1.2, pass_radius=2.0, costmap=costmap)


def test_map_to_odom_places_odom_origin():
    # base_link at map (10, 5) facing north; odometry says it drove 2 m straight ahead from its origin.
    x, y, yaw = map_to_odom((10.0, 5.0, math.pi/2), (2.0, 0.0, 0.0))
    assert (round(x, 9), round(y, 9), round(yaw, 9)) == (10.0, 3.0, round(math.pi/2, 9))


def test_map_to_odom_round_trip():
    gps, odom = (3.0, -4.0, 2.5), (1.5, 0.7, -0.4)
    ox, oy, oyaw = map_to_odom(gps, odom)
    c, s = math.cos(oyaw), math.sin(oyaw)
    assert math.isclose(ox + c*odom[0] - s*odom[1], gps[0], abs_tol=1e-9)
    assert math.isclose(oy + s*odom[0] + c*odom[1], gps[1], abs_tol=1e-9)
    assert math.isclose(math.remainder(oyaw + odom[2] - gps[2], 2*math.pi), 0, abs_tol=1e-9)


def test_passed_detour_round_blocked_centre_counts():
    # 1.6 m to the side of (12,1), past its centre towards (13,1): a detour round a planter.
    assert Nav2Executor.passed(executor((8.5, 1.5, 0.0)), (12, 1), (13, 1))


def test_passed_rejects_corner_cut_and_approach():
    assert not Nav2Executor.passed(executor((9.0, 3.5, 0.0)), (12, 1), (13, 1))  # 3.6 m off the centre
    assert not Nav2Executor.passed(executor((6.8, 0.5, 0.0)), (12, 1), (13, 1))  # still before the cell
    assert not Nav2Executor.passed(executor((8.5, 1.5, 0.0)), (12, 1), None)     # path end: reach only


def grid_with_ring(cx, cy, r_surface):
    g = OccupancyGrid()
    g.info.resolution, g.info.width, g.info.height = .1, 60, 60
    g.info.origin.position.x, g.info.origin.position.y = cx - 3, cy - 3
    data = []
    for j in range(60):
        for i in range(60):
            d = math.hypot(cx - 3 + (i+.5)*.1 - cx, cy - 3 + (j+.5)*.1 - cy)
            data.append(100 if abs(d - r_surface) <= .05 else 99 if r_surface < d <= r_surface + .35 else 0)
    g.data = data
    return g


def test_blocked_sees_planter_edge_round_cell_centre():
    # Lidar marks only the surface ring; the planter's inside (the cell centre) stays free.
    e = executor(costmap=grid_with_ring(8.15, 0.0, .5))
    assert Nav2Executor.blocked(e, (12, 1))
    assert not Nav2Executor.blocked(executor(costmap=grid_with_ring(8.0, 3.0, .5)), (12, 1))
    assert not Nav2Executor.blocked(executor(costmap=None), (12, 1))


def test_lookahead_is_cell_after_the_one_entered():
    e = NS(engine=NS(path=[(12, 1), (13, 1), (14, 1)]))
    assert Nav2Executor.lookahead(e) == (13, 1)
    e.engine.path = [(15, 1)]
    assert Nav2Executor.lookahead(e) is None


def test_failure_cancels_the_nav2_goal_before_stopping():
    calls = []
    e = Nav2Executor.__new__(Nav2Executor)  # no ROS node is constructed
    e.cancel_drive = lambda: calls.append('cancel')
    with patch.object(SimExecutor, 'fail', lambda self, reason: calls.append(('fail', reason))):
        e.fail('coordinator heartbeat timeout')
    assert calls == ['cancel', ('fail', 'coordinator heartbeat timeout')]


def test_blend_moves_part_way_and_wraps_yaw():
    x, y, yaw = blend((0.0, 0.0, math.pi - .1), (10.0, -10.0, -math.pi + .1), .5)
    assert (x, y) == (5.0, -5.0)
    assert math.isclose(abs(yaw), math.pi, abs_tol=1e-9)  # through +-pi, not back through 0


def test_initialize_waits_for_nav2_then_completes():
    from std_msgs.msg import String
    e = Nav2Executor.__new__(Nav2Executor)
    e.nav2_active, e.pending_init, e.nav2_state_call = False, None, None
    e.get_logger = lambda: NS(info=lambda *a, **k: None)
    seen = []
    with patch.object(SimExecutor, 'on_command', lambda self, msg: seen.append(msg.data)):
        e.on_command(String(data='{"op": "initialize", "lambda_values": [7, 2, 2, 2]}'))
        assert seen == [] and e.pending_init is not None          # held, not failed
        done = NS(result=lambda: NS(current_state=NS(id=3)))      # PRIMARY_STATE_ACTIVE
        e.on_nav2_state(done)
        assert len(seen) == 1 and e.pending_init is None and e.nav2_active
        e.on_command(String(data='{"op": "stop"}'))
        assert len(seen) == 2


def test_stop_drops_a_held_initialize():
    from std_msgs.msg import String
    e = Nav2Executor.__new__(Nav2Executor)
    e.nav2_active, e.pending_init = False, None
    e.get_logger = lambda: NS(info=lambda *a, **k: None)
    with patch.object(SimExecutor, 'on_command', lambda self, msg: None):
        e.on_command(String(data='{"op": "initialize", "lambda_values": [7, 2, 2, 2]}'))
        e.on_command(String(data='{"op": "stop"}'))
    assert e.pending_init is None


def test_clear_point_beside_blocked_centre_leans_to_next_cell():
    # Planter (0.5 m) on (12,1)'s centre with 0.8 m inflation; next cell (13,1) is east (+x).
    g = grid_with_ring(8.0, 0.0, .5)
    g.data = [99 if v == 0 and math.hypot(-3 + (k % 60 + .5)*.1, -3 + (k // 60 + .5)*.1) <= 1.3 else v
              for k, v in enumerate(g.data)]  # inflation out to 1.3 m from the planter centre
    x, y = Nav2Executor.clear_point(executor(costmap=g), (12, 1), (13, 1))
    d = math.hypot(x - 8.0, y)
    assert 1.3 < d <= 1.5 and x > 8.0  # just outside the inflation, on the side towards (13,1)
    assert Nav2Executor.clear_point(executor(costmap=None), (12, 1), (13, 1)) is None


def test_detour_with_only_planter_surface_marked_clears_rotating_footprint():
    # Outside the laser returns, the uninflated cells look free even near the pot.
    g = grid_with_ring(8.0, 0.0, .5)
    x, y = Nav2Executor.clear_point(executor(costmap=g), (12, 1), (13, 1))
    clearance = math.hypot(x - 8.0, y) - .5 - math.hypot(.495, .349)
    assert clearance > .15


def test_grass_mask_frees_pavement_shapes_only():
    from husky_transformer_bridge.grass_mask import grass_grid, pavement_shapes
    sdf = ('<model name="pavement"><link>'
           '<visual name="a"><pose>2 0 0.02 0 0 1.5707963</pose><geometry><box><size>4 1 0.002</size></box></geometry></visual>'
           '<visual name="b"><pose>-2 0 0.02 0 0 0</pose><geometry><cylinder><radius>1</radius><length>0.002</length></cylinder></geometry></visual>'
           '</link></model><model name="grass"></model>')
    shapes = pavement_shapes(sdf)
    assert [s[0] for s in shapes] == ['box', 'disc']
    g = grass_grid(shapes, -4, -3, 80, 60, .1)  # x -4..4, y -3..3
    at = lambda x, y: g[int((y + 3) / .1), int((x + 4) / .1)]
    assert at(2, 1.8) == 0 and at(2.6, 0) == 100   # box turned north: 1 m wide, 4 m long
    assert at(-2, .9) == 0 and at(-2, 1.1) == 100  # disc radius 1
    assert at(0, 0) == 100


def walk_grid(blocked_x=None):
    """Costmap 30 x 10 m, origin (-5,-5): a 2.6 m walk along y=0 (free), lethal elsewhere;
    optionally a wall across the walk at x=blocked_x."""
    g = OccupancyGrid()
    g.info.resolution, g.info.width, g.info.height = .1, 300, 100
    g.info.origin.position.x, g.info.origin.position.y = -5.0, -5.0
    data = []
    for j in range(100):
        for i in range(300):
            x, y = -5 + (i+.5)*.1, -5 + (j+.5)*.1
            wall = blocked_x is not None and abs(x - blocked_x) < .3
            data.append(100 if abs(y) > 1.3 or wall else 0)
    g.data = data
    return g


def test_cut_needs_an_obstacle_across_the_whole_walk():
    e = NS(costmap=walk_grid(), table=TABLE, cut_halfwidth=2.0)
    assert not Nav2Executor.cut(e, (11, 1), (12, 1))           # open walk
    e.costmap = walk_grid(blocked_x=4.0)
    assert Nav2Executor.cut(e, (11, 1), (12, 1))               # wall across it
    assert not Nav2Executor.cut(e, (12, 1), (13, 1))           # next leg is clear


def test_route_keeps_corners_and_last_cell_in_range():
    centres = {(1, 1): (0., 0.), (2, 1): (7., 0.), (3, 1): (14., 0.), (3, 2): (14., 7.), (3, 3): (14., 14.)}
    e = NS(engine=NS(path=[(2, 1), (3, 1), (3, 2), (3, 3)]), pose=(0., 0., 0.), horizon=18.0, detour_range=8.0,
           table=NS(center=lambda c: centres[tuple(c)]), detours={}, costmap=None,
           get_logger=lambda: NS(info=print))
    e.blocked = lambda c: False
    e.cost_at = lambda p: 0
    e.stop_for = lambda c: Nav2Executor.stop_for(e, c)
    stops = Nav2Executor.route(e, {'start': (1, 1), 'end': (2, 1)})
    # (2,1) straight through: left to Nav2; (3,1) corner; (3,2) last within 18 m; (3,3) at 19.8 m is out
    assert [c for c, _ in stops] == [(3, 1), (3, 2)]


def test_forward_from_goal_routes_to_confirmed_primitive_destination():
    e = NS(engine=NS(path=[(1, 1)]), pose=(0., 0., 0.), horizon=18., detour_range=8.,
           table=NS(center=lambda c: (float(c[0]), float(c[1]))), detours={})
    e.stop_for = lambda c: Nav2Executor.stop_for(e, c)
    stops = Nav2Executor.route(e, {'start': (1, 1), 'end': (2, 1)})
    assert stops == (((2, 1), (2., 1.)),)


def test_reroute_closes_cell_and_replans():
    e = Nav2Executor.__new__(Nav2Executor)
    e.reroutes, e.max_reroutes, e.closed, e.detours, e.cell = 0, 3, set(), {}, (11, 1)
    e.engine = NS(open_cells={(11, 1), (12, 1)}, pending={'x': 1}, path=[(12, 1)])
    e.primitive, e.cancel_drive = {'x': 1}, lambda: None
    e.get_logger = lambda: NS(warn=lambda *a: None)
    Nav2Executor.reroute(e, (12, 1), 'blocked')
    assert e.closed == {(12, 1)} and (12, 1) not in e.engine.open_cells
    assert e.engine.pending is None and e.engine.path == [] and e.primitive is None


def test_stale_detour_is_dropped_and_far_cells_are_not_detoured():
    centres = {(1, 1): (0., 0.), (2, 1): (7., 0.), (3, 1): (14., 0.)}
    e = NS(engine=NS(path=[(2, 1), (3, 1)]), pose=(0., 0., 0.), horizon=20.0, detour_range=8.0,
           table=NS(center=lambda c: centres[tuple(c)]), detours={(2, 1): (7., 1.5)}, costmap=None,
           get_logger=lambda: NS(info=lambda *a: None))
    e.cost_at = lambda p: 100 if p == (7., 1.5) else 0       # old detour point is now an obstacle
    e.blocked = lambda c: True
    e.clear_point = lambda c, n: (7., -1.5)
    e.stop_for = lambda c: Nav2Executor.stop_for(e, c)
    stops = Nav2Executor.route(e, {'start': (1, 1), 'end': (2, 1)})
    assert e.detours == {(2, 1): (7., -1.5)}                 # re-picked; (3,1) at 14 m not decided yet
    assert [p for _, p in stops] == [(7., -1.5), (14., 0.)]


def test_unanswered_nav2_state_request_is_retried():
    import time as t
    e = Nav2Executor.__new__(Nav2Executor)
    sent, removed = [], []
    class Fut:
        def add_done_callback(self, cb): pass
    e.nav2_active, e.nav2_state_call, e.nav2_state_sent = False, None, 0.0
    e.nav2_state = NS(service_is_ready=lambda: True, call_async=lambda req: sent.append(1) or Fut(),
                      remove_pending_request=removed.append)
    e.poll_nav2()
    e.poll_nav2()                                   # still waiting: no second request
    assert len(sent) == 1
    e.nav2_state_sent = t.monotonic() - 5           # no reply for 5 s
    e.poll_nav2()
    assert len(sent) == 2 and len(removed) == 1


def goal_result(pose, status, retries=0):
    e = executor(pose)
    failures = []
    e.goal_serial, e.goal_cell, e.goal_handle = 7, (((12, 1), (8.0, 0.0)),), object()
    e.command, e.primitive, e.retries, e.max_retries = {}, {}, retries, 2
    e.fail = failures.append
    e.get_logger = lambda: NS(warn=lambda m: None)
    Nav2Executor.on_goal_result(e, NS(result=lambda: NS(status=status)), 7)
    return e, failures


def test_goal_succeeded_short_of_last_stop_is_resent():
    from action_msgs.msg import GoalStatus
    e, failures = goal_result((0.0, 0.0, 0.0), GoalStatus.STATUS_SUCCEEDED)
    assert e.goal_cell is None and e.retries == 1 and not failures
    _, failures = goal_result((0.0, 0.0, 0.0), GoalStatus.STATUS_SUCCEEDED, retries=2)
    assert len(failures) == 1


def test_goal_succeeded_at_last_stop_is_kept():
    from action_msgs.msg import GoalStatus
    e, failures = goal_result((7.8, 0.1, 0.0), GoalStatus.STATUS_SUCCEEDED)
    assert e.goal_cell is not None and e.retries == 0 and not failures


def camera_scene():
    """Camera at (0, 0, .6) looking along +x over flat ground: grass left (y > 0), pavement right,
    and a wall 4 m ahead covering the right half of the image."""
    import numpy as np
    k = [224.0, 0, 320.0, 0, 224.0, 180.0, 0, 0, 1]
    rot = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # optical -> map
    U, V = np.meshgrid(np.arange(640)+.5, np.arange(360)+.5)
    down, right = (V-180)/224, (U-320)/224
    depth = np.where(down > 0, .6/np.maximum(down, 1e-9), np.inf)
    rgb = np.where((right < 0)[..., None], [77, 140, 51], [135, 130, 140]).astype(np.uint8)
    wall = (right >= 0) & (depth > 4)
    return rgb, np.where(wall, 4.0, depth).astype(np.float32), k, rot, np.array([0.0, 0, .6])


def test_grass_camera_marks_only_what_it_sees():
    from husky_transformer_bridge.grass_camera import GrassEvidence
    m = GrassEvidence(-10.0, -10.0, 200, 200, .1)
    assert (m.grid() == -1).all()  # nothing known at startup
    for _ in range(6):
        assert m.update(*camera_scene(), ground_z=0.0) > 0
    g = m.grid()

    def at(x, y):
        return g[int((y+10)/.1), int((x+10)/.1)]
    assert at(3.05, 1.05) == 100 and at(3.05, -1.05) == 0
    assert at(6.05, 1.05) == 100
    assert at(6.05, -1.05) == -1   # hidden by the wall
    assert at(-3.05, 1.05) == -1   # behind the camera
    assert at(9.05, 1.05) == -1    # beyond max_range
    assert at(.35, .05) == -1      # below the image


def test_grass_camera_later_views_correct_earlier_ones():
    import numpy as np
    from husky_transformer_bridge.grass_camera import GrassEvidence, is_grass
    m = GrassEvidence(-10.0, -10.0, 200, 200, .1)
    rgb, depth, k, rot, pos = camera_scene()
    m.update(rgb, depth, k, rot, pos, 0.0)
    assert m.grid()[110, 130] == 100
    for _ in range(10):
        m.update(np.full_like(rgb, 130), depth, k, rot, pos, 0.0)
    assert m.grid()[110, 130] == 0
    tones = np.array([[77, 140, 51], [40, 75, 28], [212, 196, 176], [135, 130, 140],
                      [38, 180, 255], [250, 204, 26]], np.uint8)  # last two: point markers
    assert is_grass(tones, .08).tolist() == [True, True, False, False, False, False]
