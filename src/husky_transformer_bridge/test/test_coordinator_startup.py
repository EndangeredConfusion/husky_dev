"""Exercise the ordering of initialization feedback and the first valid state."""
import time
from unittest.mock import MagicMock

from std_msgs.msg import String
from husky_transformer_bridge.sim_coordinator import SimCoordinator


def test_pre_init_state_never_starts_or_aborts_a_decision():
    node = MagicMock()
    node.initialized = False
    node.started = True
    node.fault = None
    node.state = {'valid': False}
    SimCoordinator.on_feedback(node, String(data='{"status":"initialized"}'))
    SimCoordinator.tick(node)
    node.fail.assert_not_called()
    node.session.infer.assert_not_called()

    node.state = {'valid': True, 'busy': False, 'cell': [4, 3]}
    node.state_time = node.last_health = time.monotonic()
    node.session.pending = None
    node.committed, node.limit, node.sequence = 0, 20, 0
    node.session.infer.return_value = {'decision_id': 'first'}
    SimCoordinator.tick(node)
    node.session.infer.assert_called_once_with([4, 3], 1)
    node.state['valid'] = False
    SimCoordinator.tick(node)
    node.fail.assert_called_once_with('Executor reported invalid state')


def test_missing_first_state_times_out_without_inference():
    node = MagicMock()
    node.initialized = node.started = True
    node.fault = node.state = None
    node.first_state_deadline = time.monotonic()-1.
    SimCoordinator.tick(node)
    node.fail.assert_called_once_with('No executor state received')
    node.session.infer.assert_not_called()

def test_final_confirmation_completes_even_with_old_pose():
    import json
    for truncated, limit, reason in [(False, 1, 'decision limit reached'), (True, 0, 'episode ended')]:
        node = MagicMock()
        node.fault = None
        node.limit, node.committed, node.state_time = limit, 0, 0.
        node.session.completed = {}
        feedback = dict(status='completed', decision_id='last', terminated=False, truncated=truncated)
        SimCoordinator.on_feedback(node, String(data=json.dumps(feedback)))
        node.finish.assert_called_once_with(reason)
        node.fail.assert_not_called()


def test_episode_end_state_waits_for_final_feedback_with_timeout():
    node = MagicMock()
    node.started = node.initialized = True
    node.fault = node.first_state_deadline = node.final_feedback_deadline = None
    node.state = {'valid': False, 'episode_ended': True}
    SimCoordinator.tick(node)
    node.fail.assert_not_called()
    node.finish.assert_not_called()
    node.final_feedback_deadline = time.monotonic() - 1.
    SimCoordinator.tick(node)
    node.fail.assert_called_once_with('Final execution feedback timed out')
