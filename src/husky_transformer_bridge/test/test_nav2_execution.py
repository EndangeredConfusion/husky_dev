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
