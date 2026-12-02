"""ROS adapter for HardwareSession. No velocity publishers or controller launch."""
import json
import signal
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from husky_transformer_policy.protocol import request
from husky_transformer_hardware.hardware_session import HardwareSession
from husky_rl.astar_node import OPEN_CELLS, WALKABILITY_MATRIX
from husky_rl.cell_table import CellTable, default_table_path
from pathfinding.core.grid import Grid
from pathfinding.finder.a_star import AStarFinder
from pathfinding.core.diagonal_movement import DiagonalMovement


def plan(start, goal):
    grid = Grid(matrix=WALKABILITY_MATRIX.tolist())
    path, _ = AStarFinder(diagonal_movement=DiagonalMovement.never).find_path(
        grid.node(*start), grid.node(*goal), grid)
    return [(n.x, n.y) for n in path]


class HardwareCoordinator(Node):
    def __init__(self):
        super().__init__('transformer_hardware_coordinator')
        for k, v in dict(socket_path='/tmp/husky_policy_hardware.sock', bench_mode=False,
                         enable_controller=False, max_decisions=0).items():
            self.declare_parameter(k, v)
        if self.get_parameter('enable_controller').value:
            raise ValueError('Hardware motor adapter is not implemented; controller must remain disabled')
        self.socket = self.get_parameter('socket_path').value
        self.declare_parameter('cell_table', default_table_path())
        self.table = CellTable.load(self.get_parameter('cell_table').value)
        self.limit = self.get_parameter('max_decisions').value
        bench = self.get_parameter('bench_mode').value
        self.commands = self.create_publisher(String, 'command', 10)
        self.audit = self.create_publisher(String, 'audit', 10)
        self.status = self.create_publisher(String, 'status', 10)
        self.core = HardwareSession(self.rpc, self.send, plan, OPEN_CELLS, self.now, bench)
        self.create_subscription(String, 'state', self.observe, 10)
        self.create_subscription(String, 'feedback', self.feedback, 10)
        self.create_subscription(String, 'control', self.control, 10)
        self.create_timer(.1, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def rpc(self, op, **payload):
        return request(self.socket, op, timeout=1., **payload)

    def emit(self, event, **data):
        message = dict(event=event, stamp=self.now(), **data)
        self.audit.publish(String(data=json.dumps(message, allow_nan=False)))
        self.get_logger().info(json.dumps(message))

    def send(self, command):
        if command['op'] == 'execute':
            command['path_metres'] = self.table.path_to_local(command['cells'])
        self.commands.publish(String(data=json.dumps(command, allow_nan=False)))
        if command['op'] != 'lease':
            self.emit('command', command=command)

    def observe(self, msg):
        try:
            self.core.observe(json.loads(msg.data))
        except Exception as exc:
            self.core.stop('invalid observation: '+str(exc))

    def feedback(self, msg):
        try:
            f = json.loads(msg.data)
            duplicate = f.get('decision_id') in self.core.session.completed
            result = self.core.feedback(f)
            if result is not None:
                self.emit('duplicate_ack' if duplicate else 'history_committed', worker=result)
        except Exception as exc:
            self.core.stop(str(exc))
            self.emit('feedback_rejected', reason=str(exc))

    def control(self, msg):
        try:
            q = json.loads(msg.data)
            if q['op'] in ('start', 'reset'):
                self.core.start(q['lambda_values'], q['direction'], q.get('confirm_worker_loss', False))
                self.emit('task_started', worker=self.core.session.task)
            elif q['op'] in ('stop', 'cancel'):
                self.core.stop('operator '+q['op'])
            elif q['op'] == 'retry_commit':
                self.emit('commit_recovered', worker=self.core.retry_commit())
            else:
                raise ValueError('unknown control operation')
        except Exception as exc:
            self.emit('control_rejected', reason=str(exc))

    def tick(self):
        if self.limit and self.core.committed >= self.limit and self.core.running:
            self.core.stop('bench decision limit reached')
        self.core.tick()
        self.status.publish(String(data=json.dumps(dict(running=self.core.running,
            reason=self.core.reason, stopped=self.core.stopped, committed=self.core.committed,
            pending=self.core.session.pending, task=self.core.session.task))))


def main():
    # Keep ROS alive until our stop command has been sent on shutdown.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    node = HardwareCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.core.stop('coordinator shutdown')
        rclpy.spin_once(node, timeout_sec=.05)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
