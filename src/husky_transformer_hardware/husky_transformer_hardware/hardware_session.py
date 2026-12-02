"""Physical-chain coordinator core; no ROS, velocity output or auto-resume.

ExecutionSession remains shared and unmodified. This layer owns observation,
executor leases, explicit task transitions and stop acknowledgments.
"""
import copy
import math
import uuid
from husky_transformer_bridge.execution_session import ExecutionSession
from husky_transformer_bridge.macro_execution import MacroExecution


class HardwareSession:
    def __init__(self, rpc, send, planner, open_cells, clock, bench=False):
        self.rpc, self.send, self.planner, self.clock = rpc, send, planner, clock
        self.cells = set(open_cells)
        self.session = ExecutionSession(rpc)
        self.bench = bench
        self.state = None
        self.state_received = self.executor_received = None
        self.last_health = 0.
        self.running = False
        self.stop_id = None
        self.stopped = False
        self.reason = 'explicit start required'
        self.trace_engine = None
        self.expected = None
        self.lam = None
        self.sent_at = None
        self.committed = 0

    def fresh(self):
        now = self.clock()
        return (self.state is not None and self.state_received is not None
                and 0 <= now-self.state_received <= 1.
                and 0 <= now-self.state['source_stamp'] <= 1.
                and 0 <= now-self.state['heading_stamp'] <= 1.)

    def observe(self, state):
        try:
            if state.get('valid') is not True:
                raise ValueError(state.get('reason', 'invalid localization'))
            if bool(state.get('synthetic', False)) != self.bench:
                raise ValueError('bench/physical observation mismatch')
            if state.get('frame') != 'field86_local_enu' or state.get('reference') != 'base_link':
                raise ValueError('pose frame/reference mismatch')
            cell = state['cell']
            if len(cell) != 2 or any(type(v) is not int for v in cell) or tuple(cell) not in self.cells:
                raise ValueError('invalid walkable cell')
            if type(state['state_seq']) is not int or state['state_seq'] < 0:
                raise ValueError('invalid observation sequence')
            if len(state['position_m']) != 2 or not all(math.isfinite(v) for v in
                    (*state['position_m'], state['yaw'], state['source_stamp'], state['heading_stamp'])):
                raise ValueError('invalid pose')
            if self.state and state['state_seq'] < self.state['state_seq']:
                raise ValueError('observation sequence regressed; reset task')
            self.state = copy.deepcopy(state)
            self.state_received = self.clock()
            if not self.fresh():
                raise ValueError('stale source localization')
        except (ValueError, TypeError, KeyError) as exc:
            self.state = None
            if self.running:
                self.stop(str(exc))
            else:
                self.reason = str(exc)

    def executor_health(self, feedback):
        if feedback.get('kind') != ('bench_stub' if self.bench else 'physical'):
            raise ValueError('wrong executor kind')
        if feedback.get('boot_id') != getattr(self, 'executor_boot', None):
            if self.running:
                self.stop('executor restarted')
            self.executor_boot = feedback['boot_id']
        self.executor_received = self.clock()

    def start(self, lam, direction, confirm_worker_loss=False):
        if self.running or (self.stop_id is not None and not self.stopped):
            raise ValueError('wait for matching executor stop acknowledgment')
        if not self.fresh():
            raise ValueError('fresh calibrated position and heading required')
        if self.executor_received is None or self.clock()-self.executor_received > 1.:
            raise ValueError('executor is unavailable')
        if type(direction) is not int or direction not in range(4):
            raise ValueError('confirmed initial logical direction required')
        # Construct before resetting worker: invalid task parameters cannot erase history.
        engine = MacroExecution(self.planner, self.cells, lam)
        if self.session.commit_request is not None and not confirm_worker_loss:
            raise ValueError('resolve uncertain commit before task reset')
        if self.session.pending is not None or confirm_worker_loss:
            self.session.reset_after_worker_loss()
        self.session.initialize(lam)
        self.trace_engine, self.lam = engine, list(lam)
        self.direction = direction
        self.running, self.stopped = True, False
        self.stop_id = None
        self.reason = ''
        self.committed = 0

    def stop(self, reason):
        self.running = False
        self.reason = str(reason)
        if self.stop_id is None:
            self.stop_id = str(uuid.uuid4())
            self.stopped = False
        self.send(dict(op='stop', stop_id=self.stop_id, reason=self.reason))
        if self.session.commit_request is None:
            try:
                self.session.abort(reason)
            except Exception:
                pass

    def tick(self):
        self.send(dict(op='lease', running=self.running))
        if not self.running:
            return
        try:
            if not self.fresh():
                raise ValueError('localization timeout')
            if self.executor_received is None or self.clock()-self.executor_received > 1.:
                raise ValueError('executor disconnected')
            if self.clock()-self.last_health >= .5:
                status = self.rpc('status')
                self.last_health = self.clock()
                if status['epoch'] != self.session.task['epoch'] or status['paused']:
                    raise ValueError('worker task changed or paused')
            if self.session.pending is not None:
                timeout = 2. if self.session.pending['status'] == 'proposed' else 600.
                if self.clock()-self.sent_at > timeout:
                    raise ValueError('execution acknowledgment/completion timeout')
                return
            d = self.session.infer(self.state['cell'], self.state['state_seq'])
            if not self.fresh():
                raise ValueError('localization expired during inference')
            path = self.planner(tuple(d['start']), tuple(d['goal']))
            if not path:
                raise ValueError('no valid path')
            self.trace_engine.begin(d['action'], d['start'], self.direction)
            for _ in range(5):
                p = self.trace_engine.next_primitive()
                self.trace_engine.confirm(p['end'], p['direction'])
            self.expected = self.trace_engine.feedback()
            self.sent_at = self.clock()
            self.send(dict(op='execute', **d, frame='field86_local_enu',
                           source_stamp=self.state['source_stamp'], expires_at=self.clock()+2.,
                           start_direction=self.direction, cells=[list(c) for c in path],
                           primitive_plan=copy.deepcopy(self.expected['trace']),
                           synthetic=self.bench))
        except Exception as exc:
            self.stop(str(exc))

    def feedback(self, f):
        if f.get('status') == 'health':
            self.executor_health(f)
            return None
        if f.get('status') == 'stopped':
            if self.stop_id is not None and f.get('stop_id') == self.stop_id:
                self.stopped = True
            return None
        try:
            if bool(f.get('synthetic', False)) != self.bench:
                raise ValueError('bench feedback cannot update physical history')
            if f.get('status') == 'completed' and f.get('decision_id') in self.session.completed:
                return self.session.complete(f)  # exact duplicate only
            if not self.running or not self.fresh():
                raise ValueError('feedback while paused or localization stale')
            pending = self.session.pending
            if pending is None:
                raise ValueError('no active decision')
            for k in ('decision_id', 'epoch', 'history_version', 'state_seq', 'action'):
                if f.get(k) != pending[k]:
                    raise ValueError('execution identity mismatch: '+k)
            if f['status'] == 'accepted':
                self.session.accepted(f['decision_id'])
            elif f['status'] == 'completed':
                for k in ('primitive_steps', 'end_cell', 'end_direction', 'trace',
                          'episode_primitive_steps', 'astar_events', 'terminated', 'truncated'):
                    # JSON arrays and Python tuples must compare as the same wire value.
                    import json
                    if json.dumps(f.get(k), sort_keys=True) != json.dumps(self.expected[k], sort_keys=True):
                        raise ValueError('execution trace mismatch: '+k)
                if not math.isclose(f['reward'], self.expected['reward'], abs_tol=1e-8):
                    raise ValueError('macro reward mismatch')
                if self.state['cell'] != f['end_cell']:
                    raise ValueError('observed endpoint differs from feedback')
                result = self.session.complete(f)
                self.direction = f['end_direction']
                self.committed += 1
                if f['terminated'] or f['truncated']:
                    self.stop('episode ended; explicit reset required')
                return result
            elif f['status'] == 'failed':
                self.stop(f.get('reason', 'execution failed'))
            else:
                raise ValueError('unknown feedback status')
        except Exception as exc:
            self.stop(str(exc))
            raise

    def retry_commit(self):
        if not self.stopped:
            raise ValueError('executor must acknowledge stop before retry')
        result = self.session.retry_commit()
        self.committed += 1
        # Recovery resolves accounting only; explicit fresh task required to move again.
        self.running = False
        return result
