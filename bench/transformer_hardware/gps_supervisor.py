"""Own only the GPS launch process; restart on child exit or absent NMEA traffic.

No fix/heading solution is required: checksum-valid NMEA traffic is sufficient.
"""
import os
import signal
import subprocess
import time
import rclpy
from nmea_msgs.msg import Sentence


def main():
    rclpy.init()
    node = rclpy.create_node('husky_gps_supervisor')
    received = [time.monotonic()]
    node.create_subscription(Sentence, '/nmea_sentence',
                             lambda _: received.__setitem__(0, time.monotonic()), 10)
    proc = None
    try:
        # Wait for a plausible RTC/NTP seed; do not publish 1970 timestamps.
        while time.time() < 1767225600:
            time.sleep(1)
        proc = subprocess.Popen(['ros2', 'launch', 'husky_localization', 'gps_x20d.launch.py'],
                                start_new_session=True)
        received[0] = time.monotonic()
        while proc.poll() is None:
            rclpy.spin_once(node, timeout_sec=.5)
            if time.monotonic()-received[0] > 15:
                raise RuntimeError('No valid NMEA traffic for 15 seconds; restart GPS launch')
        raise RuntimeError('GPS launch exited')
    except KeyboardInterrupt:
        pass
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
