"""Stationary-frame consensus for the table scan. ROS time for images, monotonic time for waits."""
from dataclasses import dataclass
import time

import numpy as np

# SAM3 on the Jetson delivers wrist clouds ~2.3 s after capture (12/17). Every image must still be
# taken after the check started (arm settled), so age only guards against a stalled pipeline.
MAX_AGE_S = 4.


@dataclass
class Fix:
    stamp: float
    xy: np.ndarray
    axis: np.ndarray

    def check(self, other, distance=.020, angle=20.):
        if (np.linalg.norm(self.xy - other.xy) > distance or
                self.axis @ other.axis < np.cos(np.radians(angle))):
            raise RuntimeError('Table cover moved or changed orientation. Reacquire before continuing.')


def overview_xy(cover):
    if not cover or not 0 < cover.get('height_mm', 99) < 30:
        return None
    xy = np.asarray(cover['xy_mm'], float) / 1000
    if xy.shape != (2,) or not inside(xy):
        raise RuntimeError('Invalid overview cover coordinates')
    return xy


def inside(xy):
    # Same calibrated working rectangle as calibration/scene_locate.py.
    return .30 <= xy[0] <= 1.50 and .15 <= xy[1] <= 1.55


def now(node):
    return node.get_clock().now().nanoseconds * 1e-9


def acquire(observer, node, spin, overview, previous=None, timeout=10., strict=False):
    """Wait for two distinct, recent B images taken AFTER the arm settled. Never use delivery time."""
    after = now(node)
    end = time.monotonic() + timeout
    first = None
    reason = 'no fresh wrist images'
    while time.monotonic() < end:
        spin(.06)
        sample = observer.read()
        if sample is None:
            first, reason = None, observer.reason
            continue
        stamp, xy = sample
        age = now(node) - stamp
        if not (stamp > after and 0 <= age <= MAX_AGE_S):
            first, reason = None, (f'old or invalid image timestamp (newest wrist cloud {age:.1f} s old, '
                                   f'taken {stamp - after:+.1f} s from the check start; limit {MAX_AGE_S:.1f} s)')
            continue
        if first is not None and stamp == first.stamp:
            continue
        if (not inside(xy) or not np.isfinite(observer.axis).all() or
                (overview is not None and np.linalg.norm(xy - overview) > .060)):
            first, reason = None, 'outside work area or >60 mm from overview'
            continue
        fix = Fix(stamp, xy.copy(), observer.axis.copy())
        if previous is not None:
            previous.check(fix, .006 if strict else .020, 8. if strict else 20.)
        if first is not None and .2 <= stamp - first.stamp <= 2.5:
            try:
                first.check(fix, .006 if strict else .010, 8. if strict else 12.)
            except RuntimeError:
                reason = 'unstable table cover'
            else:
                fix.xy = (first.xy + xy) / 2
                return fix
        first = fix
    if previous is not None:
        raise RuntimeError(f'Table lock lost: {reason}')
    print(f'No table lock in this view: {reason}', flush=True)
    return None


def verify_before_pick(node, table_z, expected, overview):
    """Re-check the frozen pick after the operator prompt, then drop the cloud subscription."""
    import rclpy
    from tf2_ros import Buffer, TransformListener
    from tasks.table_observer import TableObserver

    buf = Buffer()
    listener = TransformListener(buf, node)
    observer = TableObserver(node, buf, table_z)

    def spin(seconds):
        if not rclpy.ok():
            raise RuntimeError('ROS stopped')
        rclpy.spin_once(node, timeout_sec=seconds)

    try:
        acquire(observer, node, spin, overview, expected, timeout=9., strict=True)
    finally:
        observer.close()
        listener.unregister()
