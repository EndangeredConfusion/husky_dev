"""Live full-field Gazebo camera for the Husky CUDA policy demo."""
import argparse
import fcntl
import json
import math
import os
import random
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import cv2
import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node
from husky_rl.cell_table import CellTable, default_table_path

WORLD = '/world/rpi_86_field'
WINDOW = '86 Field | Husky live'
WIDTH, HEIGHT = 1280, 720
CX, CY, ALTITUDE, FOV = 56, -47, 134, 1.32
CAMERA = f"""<sdf version="1.9"><model name="demo_camera"><static>true</static>
<pose>{CX} {CY} {ALTITUDE} 0 1.57079632679 1.57079632679</pose><link name="body">
<sensor name="overhead" type="camera"><always_on>true</always_on><update_rate>12</update_rate>
<topic>/demo/overhead</topic><camera><horizontal_fov>{FOV}</horizontal_fov>
<image><width>{WIDTH}</width><height>{HEIGHT}</height><format>R8G8B8</format></image>
<clip><near>0.1</near><far>220</far></clip></camera></sensor></link></model></sdf>"""


def pixel(x, y):
    scale = WIDTH / (2 * math.tan(FOV / 2) * ALTITUDE)
    return round(WIDTH / 2 + (x - CX) * scale), round(HEIGHT / 2 - (y - CY) * scale)


class View:
    def __init__(self, table, args):
        self.table = table
        self.args = args
        self.image = self.position = self.goal = None
        self.trail = []
        self.last_cell = tuple(args.start)
        self.status = 'Starting Gazebo and CUDA policy'
        self.transport = Node()
        self.transport.subscribe(Image, '/demo/overhead', self.on_image)
        self.transport.subscribe(Pose_V, WORLD + '/dynamic_pose/info', self.on_pose)

    def on_image(self, msg):
        if (msg.width, msg.height) == (WIDTH, HEIGHT) and msg.step == 3 * WIDTH:
            rgb = np.frombuffer(msg.data, np.uint8).reshape(HEIGHT, WIDTH, 3)
            self.image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def on_pose(self, msg):
        for pose in msg.pose:
            if pose.name == 'a200_0000/robot':
                self.position = pixel(pose.position.x, pose.position.y)
                break

    def on_event(self, event):
        kind = event['event']
        if kind == 'task_initialized':
            self.status = 'Waiting for navigation'
        elif kind == 'decision':
            decision = event['decision']
            self.goal = decision['action']
            self.status = f"Decision {event['committed'] + 1}   |   G{self.goal}  {tuple(decision['goal'])}"
        elif kind == 'history_committed':
            self.last_cell = tuple(event['feedback']['end_cell'])
            return
        elif kind == 'run_complete':
            reason = event.get('reason')
            label = 'Episode complete' if reason == 'episode ended' else 'Decision limit reached'
            self.status = f"Finished: {label}   |   Cell {self.last_cell}"
        elif kind == 'paused':
            prefix = 'Stopped' if event['reason'] == 'operator stop' else 'Error'
            self.status = f"{prefix}: {event['reason']}   |   Last cell {self.last_cell}"
        else:
            return
        print(self.status, flush=True)

    def draw(self):
        img = self.image
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8) if img is None else img.copy()
        for idx, cell in self.table.goals.items():
            x, y = pixel(*self.table.center(cell))
            selected = idx == self.goal
            color = (0, 225, 255) if selected else (240, 242, 240)
            if selected:
                cv2.circle(frame, (x, y), 16, (28, 34, 30), 6, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 16, color, 4, cv2.LINE_AA)
                continue
            cv2.circle(frame, (x, y), 10, color, 2, cv2.LINE_AA)
        p = self.position
        if p is not None:
            if not self.trail or p != self.trail[-1]:
                self.trail.append(p)
            cv2.polylines(frame, [np.array(self.trail, np.int32)], False, (90,230,255), 2, cv2.LINE_AA)
            cv2.circle(frame, p, 7, (255,255,255), 2, cv2.LINE_AA)
        bar = f" Start {tuple(self.args.start)}    |    Weights {tuple(self.args.weights)}    |    {self.status}"
        cv2.rectangle(frame, (0, HEIGHT-38), (WIDTH, HEIGHT), (38,35,31), -1)
        cv2.putText(frame, bar, (8, HEIGHT-13), 0, .57, (245,245,245), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, frame)


def show(args, table, process, events_path):
    view = View(table, args)
    camera_ready = False
    retry = 0
    started = time.monotonic()
    reported = False
    with events_path.open() as events:
        while process.poll() is None:
            now = time.monotonic()
            if not camera_ready and now >= retry:
                ok, reply = view.transport.request(WORLD + '/create', EntityFactory(sdf=CAMERA),
                                                   EntityFactory, Boolean, 150)
                camera_ready = ok and reply.data
                retry = now + 2
            while True:
                offset = events.tell()
                line = events.readline()
                if not line.endswith('\n'):
                    events.seek(offset)
                    break
                view.on_event(json.loads(line))
            view.draw()
            if view.image is not None and view.position is not None and not reported:
                print('Live field camera and Husky pose ready.', flush=True)
                reported = True
            if not reported and now-started > 120:
                raise RuntimeError('No live camera or robot pose after 120 seconds. See launch.log.')
            if (cv2.waitKey(40) & 255) in (27, ord('q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
        raise RuntimeError(f'Gazebo launch exited ({process.returncode}). See launch.log.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, nargs=2, metavar=('X','Y'),
                        help='Starting cell (default: choose a random open cell)')
    parser.add_argument('--lambda', dest='weights', type=float, nargs=4, default=[7,2,2,2],
                        metavar=('G0','G1','G2','G3'))
    parser.add_argument('--decisions', type=int, help='Optional decision cap (default: one full episode)')
    parser.add_argument('--list-cells', action='store_true')
    args = parser.parse_args()
    table = CellTable.load(default_table_path())
    if args.list_cells:
        for y in sorted({y for x,y in table.centers}):
            print(f'y={y}: x =', *sorted(x for x,row in table.centers if row == y))
        return
    if args.start is None:
        args.start = random.choice(list(table.centers))
    if tuple(args.start) not in table.centers:
        parser.error('Start cell must be open. See --list-cells.')
    if not all(0 <= x <= 10 for x in args.weights) or (args.decisions is not None and args.decisions < 1):
        parser.error('Use four weights in [0,10] and at least one decision.')
    policy = Path.home() / 'miniconda3/envs/husky-gazebo-policy/bin/python'
    if not policy.is_file():
        parser.error(f'Missing policy environment at {policy}')
    runs = Path('runs').resolve()
    runs.mkdir(exist_ok=True)
    with (runs / f"demo-{os.environ['ROS_DOMAIN_ID']}.lock").open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A demo is already running on this ROS domain.')
        folder = Path(tempfile.mkdtemp(prefix='live-demo-', dir=runs))
        print(f'Start cell: {tuple(args.start)}', flush=True)
        print(f'Logs: {folder}\nClose the window or press Q or Esc to stop.', flush=True)
        events_path = folder / 'display.jsonl'
        events_path.touch()
        command = ['ros2','launch','husky_transformer_bridge','husky_sim.launch.py',
                   'headless:=true','policy:=cuda','grass_source:=world',f'policy_python:={policy}',
                   'start_cell:=' + ','.join(map(str,args.start)),
                   'lambda_values:=' + ','.join(map(str,args.weights)),
                   f'display_events_path:={events_path}', f'max_decisions:={args.decisions or 0}',f'csv_path:={folder}/decisions.csv']
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
        try:
            with (folder/'launch.log').open('w') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    show(args, table, process, events_path)
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGINT)
                        try:
                            process.wait(25)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGTERM)
                            process.wait(10)
        finally:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
