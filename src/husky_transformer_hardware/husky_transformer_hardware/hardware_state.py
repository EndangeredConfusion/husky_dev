"""Validated physical pose shared by policy discretization and execution.

No ROS or hardware side effects. Values crossing this boundary are raw metres,
radians and grid indices; model normalization remains in ad_online.py.
"""
import math
from husky_localization.gps_pose_math import antenna_to_base, heading_to_enu_yaw


class HardwareState:
    def __init__(self, table, tracker, timeout=1.0, max_skew=.25,
                 max_std=.5, require_rtk=True, antenna=(0., 0.),
                 heading_offset=0., convention='cw_from_north'):
        self.table, self.tracker = table, tracker
        self.timeout, self.max_skew, self.max_std = timeout, max_skew, max_std
        if not all(math.isfinite(x) and x > 0 for x in (timeout, max_skew, max_std)):
            raise ValueError('Positive finite quality limits required')
        if not all(math.isfinite(x) for x in (*antenna, heading_offset)):
            raise ValueError('Invalid mounting calibration')
        heading_to_enu_yaw(0., convention)
        self.require_rtk, self.antenna = require_rtk, antenna
        self.heading_offset, self.convention = heading_offset, convention
        self.heading = self.last_fix = self.state = None
        self.sequence = 0
        self.reason = 'waiting for position and heading'

    def fresh_stamp(self, stamp, now):
        if not all(math.isfinite(v) for v in (stamp, now)) or not 0 <= now-stamp <= self.timeout:
            raise ValueError('stale or future source timestamp')

    def set_heading(self, quaternion, stamp, now, monotonic):
        try:
            self.fresh_stamp(stamp, now)
            if self.heading is not None and stamp <= self.heading['stamp']:
                raise ValueError('non-advancing heading timestamp')
            if len(quaternion) != 4 or not all(math.isfinite(v) for v in quaternion):
                raise ValueError('invalid heading quaternion')
            norm = math.sqrt(sum(v*v for v in quaternion))
            if abs(norm-1.) > .01:
                raise ValueError('heading quaternion must be normalized')
            x, y, z, w = (v/norm for v in quaternion)
            raw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            self.heading = dict(yaw=heading_to_enu_yaw(raw, self.convention, self.heading_offset),
                                stamp=stamp, received=monotonic)
        except ValueError as exc:
            self.heading = self.state = None
            self.reason = str(exc)
            raise

    def set_fix(self, latitude, longitude, status, covariance, covariance_type,
                stamp, now, monotonic):
        self.state = None
        try:
            self.fresh_stamp(stamp, now)
            if self.last_fix is not None and stamp <= self.last_fix:
                raise ValueError('non-advancing fix timestamp')
            if status < (2 if self.require_rtk else 0):
                raise ValueError('fix quality rejected')
            if not (math.isfinite(latitude) and math.isfinite(longitude)
                    and -90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError('invalid coordinates')
            if covariance_type == 0 or len(covariance) != 9:
                raise ValueError('position uncertainty unknown')
            variances = (covariance[0], covariance[4])
            if any(not math.isfinite(v) or v < 0 for v in variances):
                raise ValueError('invalid position covariance')
            if math.sqrt(max(variances)) > self.max_std:
                raise ValueError('position uncertainty exceeds limit')
            h = self.heading
            if h is None:
                raise ValueError('no valid heading')
            self.fresh_stamp(h['stamp'], now)
            if not 0 <= monotonic-h['received'] <= self.timeout:
                raise ValueError('heading receipt timeout')
            if abs(stamp-h['stamp']) > self.max_skew:
                raise ValueError('position/heading timestamp mismatch')
            east, north = self.table.frame.to_local(latitude, longitude)
            east, north = antenna_to_base(east, north, h['yaw'], *self.antenna)
            update = self.tracker.update(east, north)
            if update.off_walkway or update.cell is None:
                raise ValueError('no valid walkable cell')
            self.sequence += 1
            self.last_fix = stamp
            self.state = dict(valid=True, cell=list(update.cell),
                              position_m=[east, north], yaw=h['yaw'],
                              frame='field86_local_enu', reference='base_link',
                              source_stamp=stamp, heading_stamp=h['stamp'],
                              state_seq=self.sequence, received=monotonic)
            self.reason = ''
            return self.snapshot(now, monotonic)
        except ValueError as exc:
            self.reason = str(exc)
            raise

    def snapshot(self, now, monotonic):
        if self.state is not None:
            s = self.state
            try:
                self.fresh_stamp(s['source_stamp'], now)
                self.fresh_stamp(s['heading_stamp'], now)
                if not 0 <= monotonic-s['received'] <= self.timeout:
                    raise ValueError('position receipt timeout')
                return {k: v for k, v in s.items() if k != 'received'}
            except ValueError as exc:
                self.reason = str(exc)
        return dict(valid=False, state_seq=self.sequence, reason=self.reason)
