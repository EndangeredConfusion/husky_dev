import copy
import pytest
from husky_transformer_hardware.hardware_session import HardwareSession


class Worker:
    def __init__(self):
        self.version = 0
        self.epoch = 'task'
        self.paused = False
        self.ledger = {}
        self.lose_ack = False
        self.dead = False

    def __call__(self, op, **q):
        if self.dead:
            raise ConnectionError('worker unavailable')
        if op == 'init_task':
            self.version, self.paused = 0, False
        elif op == 'infer':
            return dict(epoch=self.epoch, history_version=self.version,
                        ticket=str(self.version), goal_grid_xy=[1, 1], goal_index=0)
        elif op == 'commit':
            if q['ticket'] not in self.ledger:
                self.version += 1
                self.ledger[q['ticket']] = q
            if self.lose_ack:
                self.lose_ack = False
                raise ConnectionError('reply lost after commit')
        elif op == 'abort':
            self.paused = True
        return dict(epoch=self.epoch, history_version=self.version,
                    history_size=self.version, paused=self.paused)


def ready():
    now, sent, worker = [100.], [], Worker()
    core = HardwareSession(worker, sent.append,
        lambda start, goal: [(3, 1), (2, 1), (1, 1)],
        {(1, 1), (2, 1), (3, 1)}, lambda: now[0], bench=True)
    observation = dict(valid=True, synthetic=True, frame='field86_local_enu',
        reference='base_link', cell=[3, 1], position_m=[0., 0.], yaw=0.,
        source_stamp=100., heading_stamp=100., state_seq=1)
    core.observe(observation)
    core.feedback(dict(status='health', kind='bench_stub', boot_id='boot'))
    core.start([7., 2., 2., 2.], 0)
    core.tick()
    return core, now, sent, worker, observation


def completion(core, observation):
    ident = {k: core.session.pending[k] for k in
             ('decision_id', 'epoch', 'history_version', 'state_seq', 'action')}
    core.feedback(dict(status='accepted', synthetic=True, **ident))
    core.observe(dict(observation, cell=[1, 1], state_seq=2))
    return dict(ident, status='completed', synthetic=True, **copy.deepcopy(core.expected))


def test_completed_macro_and_duplicate_commit_once():
    c, _, _, w, s = ready()
    f = completion(c, s)
    assert f['primitive_steps'] == 5
    assert f['reward'] == pytest.approx(7*.99**4)
    c.feedback(f)
    c.feedback(f)
    assert c.committed == w.version == 1


@pytest.mark.parametrize('field,value', [('action', 3), ('epoch', 'old'),
    ('state_seq', 99), ('reward', 999.), ('primitive_steps', 3), ('end_cell', [2, 1])])
def test_bad_feedback_stops_without_commit(field, value):
    c, _, sent, w, s = ready()
    f = completion(c, s)
    f[field] = value
    with pytest.raises(ValueError):
        c.feedback(f)
    assert not c.running and w.version == 0 and sent[-1]['op'] == 'stop'


def test_cancel_then_late_completion_does_not_commit():
    c, _, _, w, s = ready()
    f = completion(c, s)
    c.stop('operator cancel')
    with pytest.raises(ValueError):
        c.feedback(f)
    assert w.version == 0
    with pytest.raises(ValueError, match='stop acknowledgment'):
        c.start([1.]*4, 0)


def test_lost_commit_reply_can_only_retry_after_matching_stop_ack():
    c, _, _, w, s = ready()
    f = completion(c, s)
    w.lose_ack = True
    with pytest.raises(ConnectionError):
        c.feedback(f)
    assert w.version == 1 and c.session.commit_request is not None
    c.feedback(dict(status='stopped', stop_id='wrong'))
    with pytest.raises(ValueError):
        c.retry_commit()
    c.feedback(dict(status='stopped', stop_id=c.stop_id))
    c.retry_commit()
    assert w.version == c.committed == 1 and not c.running


@pytest.mark.parametrize('fault', ['pose', 'executor', 'worker'])
def test_disconnections_pause_and_send_stop(fault):
    c, now, sent, w, s = ready()
    if fault == 'worker':
        w.dead = True
        now[0] += .6
    else:
        now[0] += 1.1
        if fault == 'executor':
            c.observe(dict(s, source_stamp=now[0], heading_stamp=now[0]))
    c.tick()
    assert not c.running and w.version == 0 and sent[-1]['op'] == 'stop'


def test_lambda_cannot_change_during_active_execution():
    c, _, _, w, _ = ready()
    with pytest.raises(ValueError):
        c.start([1.]*4, 0)
    assert w.version == 0 and c.lam == [7., 2., 2., 2.]


def test_bench_feedback_rejected_in_physical_mode():
    c, _, _, w, s = ready()
    f = completion(c, s)
    c.bench = False
    with pytest.raises(ValueError, match='physical history'):
        c.feedback(f)
    assert w.version == 0
