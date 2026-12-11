"""Simulation-only policy/execution/history coordinator; explicit fault recovery."""
import csv
import json
import os
import time
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from husky_transformer_policy.protocol import request
from husky_transformer_bridge.execution_session import ExecutionSession


class SimCoordinator(Node):
    def __init__(self):
        if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232 or not os.environ.get('GZ_PARTITION', '').startswith('husky_transformer_stage67'):
            raise RuntimeError('Simulation requires isolated ROS domain and Gazebo partition')
        super().__init__('transformer_sim_coordinator')
        self.declare_parameter('socket_path', '/tmp/husky_policy_execution.sock')
        self.declare_parameter('max_decisions', 6)
        self.declare_parameter('lambda_values', [7.0, 2.0, 2.0, 2.0])
        # Worker RPC timeout. 1 s suits the Jetson GPU; a CPU worker needs ~1.5 s near a full context.
        self.declare_parameter('rpc_timeout_s', 1.0)
        self.rpc_timeout = float(self.get_parameter('rpc_timeout_s').value)
        # One CSV row per completed decision; empty = no file.
        self.declare_parameter('csv_path', '')
        display_path = self.declare_parameter('display_events_path', '').value
        self.display_events = open(display_path, 'a', buffering=1) if display_path else None
        self.csv = None
        self.decisions = {}  # decision_id -> decision, until its result is written
        path = os.path.expanduser(self.get_parameter('csv_path').value)
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.csv_file = open(path, 'w', newline='')
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow(['step', 'time_s', 'start_x', 'start_y', 'goal', 'goal_x', 'goal_y',
                               'end_x', 'end_y', 'reward', 'blocked_moves', 'lambda'])
            self.csv_file.flush()
            self.start_time = time.monotonic()
            self.get_logger().info(f'logging decisions to {path}')
        self.socket = self.get_parameter('socket_path').value
        self.lam = list(self.get_parameter('lambda_values').value)
        self.limit = int(self.get_parameter('max_decisions').value)
        if self.limit < 0:
            raise ValueError('max_decisions must be nonnegative')
        self.session = ExecutionSession(self.rpc)
        self.state = None
        self.state_time = 0.0
        self.first_state_deadline = None
        self.final_feedback_deadline = None
        self.initialized = False
        self.started = False
        self.stopped = False
        self.fault = None
        self.committed = 0
        self.sequence = 0
        self.last_health = 0.0
        self.command_time = 0.0
        self.commands = self.create_publisher(String, '/transformer_sim/command', 10)
        self.audit = self.create_publisher(String, '/transformer_sim/audit', 10)
        self.heartbeat = self.create_publisher(String, '/transformer_sim/heartbeat', 10)
        self.create_subscription(String, '/transformer_sim/state', self.on_state, 10)
        self.create_subscription(String, '/transformer_sim/feedback', self.on_feedback, 10)
        self.create_subscription(String, '/transformer_sim/control', self.on_control, 10)
        self.create_timer(.1, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def rpc(self, op, **payload):
        return request(self.socket, op, timeout=self.rpc_timeout, **payload)

    def emit(self, event, **extra):
        record = dict(event=event, committed=self.committed, **extra)
        payload = json.dumps(record)
        if self.display_events is not None:
            self.display_events.write(payload + '\n')
        self.audit.publish(String(data=payload))
        self.get_logger().info(payload)

    def write_row(self, f):
        d = self.decisions.pop(f['decision_id'], None)
        if self.csv is None or d is None:
            return
        self.csv.writerow([self.committed, round(time.monotonic()-self.start_time, 1), *d['start'],
                           d['action'], *d['goal'], *f['end_cell'], round(f['reward'], 4),
                           sum(t['blocked'] for t in f['trace']), ' '.join(map(str, self.lam))])
        self.csv_file.flush()

    def command(self, op, **extra):
        self.commands.publish(String(data=json.dumps(dict(op=op, **extra))))

    def finish(self, reason):
        self.command('stop')
        self.fault = reason  # Holds the run until explicit reset.
        self.emit('run_complete', reason=reason, worker=self.session.task)

    def fail(self, reason):
        self.command('stop')
        if self.fault is not None:
            return
        self.fault = str(reason)
        self.initialized = False
        try:
            self.session.abort(reason)
        except Exception:
            pass  # Uncertain commits remain preserved for explicit retry.
        self.emit('paused', reason=self.fault)

    def on_state(self, msg):
        try:
            self.state = json.loads(msg.data)
            self.state_time = time.monotonic()
        except (ValueError, TypeError):
            self.fail('malformed simulation state')

    def on_feedback(self, msg):
        try:
            f = json.loads(msg.data)
            status = f['status']
            if status == 'stopped':
                self.stopped = True
                return
            if status == 'initialized' and not self.initialized:
                # State and feedback are separate topics; wait for a post-init snapshot.
                self.state = None
                self.first_state_deadline = time.monotonic() + 1.0
                self.initialized = True
                return
            if self.fault is not None:
                self.emit('feedback_ignored_while_paused', status=status)
                return
            if status == 'accepted':
                self.session.accepted(f['decision_id'])
            elif status == 'completed':
                duplicate = f['decision_id'] in self.session.completed
                result = self.session.complete(f)
                if not duplicate:
                    self.committed += 1
                    self.emit('history_committed', feedback=f, worker=result)
                    self.write_row(f)
                    if f['terminated'] or f['truncated']:
                        self.finish('episode ended')
                    elif self.limit and self.committed >= self.limit:
                        self.finish('decision limit reached')
            elif status == 'failed':
                self.fail(f.get('reason', 'execution failed'))
        except Exception as exc:
            self.fail(str(exc))

    def on_control(self, msg):
        try:
            q = json.loads(msg.data)
            if q['op'] == 'stop':
                self.fail('operator stop')
            elif q['op'] == 'retry_commit':
                result = self.session.retry_commit()
                self.committed += 1
                self.emit('history_commit_recovered', worker=result)
                # Executor was stopped: do not automatically resume movement.
            elif q['op'] == 'reset':
                if not self.stopped or self.state is None or self.state['busy']:
                    raise ValueError('Wait for executor stop acknowledgment before reset')
                if self.session.commit_request is not None:
                    raise ValueError('Resolve uncertain commit before reset, or explicitly confirm worker loss')
                self.session.reset_after_worker_loss()
                self.lam = q.get('lambda_values', self.lam)
                self.session.initialize(self.lam)
                self.initialized = False
                self.command('initialize', lambda_values=self.lam)
                self.fault = None
                self.final_feedback_deadline = None
                self.stopped = False
                self.committed = 0
                self.emit('task_reset', worker=self.session.task)
            else:
                raise ValueError('Unknown control operation')
        except Exception as exc:
            self.emit('control_rejected', reason=str(exc))

    def tick(self):
        self.heartbeat.publish(String(data='alive'))
        if self.fault is not None:
            return
        if not self.started:
            if self.commands.get_subscription_count() == 0:
                return
            try:
                self.session.initialize(self.lam)
                self.command('initialize', lambda_values=self.lam)
                self.started = True
                self.emit('task_initialized', worker=self.session.task)
            except Exception as exc:
                self.get_logger().warning(str(exc), throttle_duration_sec=5.)
            return
        if not self.initialized:
            return
        if self.first_state_deadline is not None:
            if (self.state is None or not self.state['valid']) and time.monotonic() < self.first_state_deadline:
                return
            self.first_state_deadline = None
        now = time.monotonic()
        if self.state is None:
            self.fail('No executor state received')
            return
        if self.state.get('episode_ended') and self.session.pending is not None:
            # The executor stops itself at the horizon. Its last state and feedback
            # arrive on separate topics. Only confirmed feedback can finish the run.
            if self.final_feedback_deadline is None:
                self.final_feedback_deadline = now + 2.0
            if now >= self.final_feedback_deadline:
                self.fail('Final execution feedback timed out')
            return
        if now - self.state_time > 1:
            self.fail('Executor state update timed out')
            return
        if not self.state['valid']:
            self.fail('Localization update timed out' if self.state.get('pose_fresh') is False
                      else 'Executor reported invalid state')
            return
        try:
            if time.monotonic()-self.last_health > .5:
                status = self.rpc('status')
                self.last_health = time.monotonic()
                if status['epoch'] != self.session.task['epoch'] or status['paused']:
                    raise RuntimeError('Worker task changed or paused')
            if self.session.pending is not None:
                if self.session.pending['status'] == 'proposed' and time.monotonic()-self.command_time > 2:
                    raise RuntimeError('Execution acceptance timed out')
                return
            if self.state['busy']:
                return
            self.sequence += 1
            d = self.session.infer(self.state['cell'], self.sequence)
            self.emit('decision', decision=d)
            self.command('execute', **d)
            self.command_time = time.monotonic()
            self.decisions[d['decision_id']] = d
        except Exception as exc:
            self.fail(str(exc))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = SimCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.fault = 'shutdown'
        node.command('stop')
        rclpy.spin_once(node, timeout_sec=.05)
        if node.display_events is not None:
            node.display_events.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
