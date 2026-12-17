"""Arm B's SAM3 detections for table search. Never authorizes a grasp.

SAM3 publishes this cloud even if grasp planning or clearance subsequently
fails. The caller checks capture age, agreement with the overview and stability.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from calibration.cover_heading import heading_xy


FRAME = 'arm_b_wrist_camera_left_camera_frame'


def _points(msg):
    """Validate the packed x-forward XYZ/RGB format published by LiveGrasp."""
    fields = {f.name: (f.offset, f.datatype, f.count) for f in msg.fields}
    if (msg.header.frame_id != FRAME or msg.is_bigendian or msg.height != 1
            or msg.point_step != 16 or msg.row_step != 16 * msg.width
            or len(msg.data) != msg.row_step or len(fields) != len(msg.fields)
            or any(fields.get(k) != (4*i, 7, 1) for i, k in enumerate('xyz'))):
        raise ValueError('unexpected SAM3 cloud frame or layout')
    if msg.width < 150:
        raise ValueError('too few SAM3 points')
    p = np.frombuffer(msg.data, '<f4').reshape(-1, 4)[:, :3]
    if not np.isfinite(p).all() or np.any(p[:, 0] <= 0):
        raise ValueError('invalid SAM3 points')
    # Bound the cost of the heading search for close views.
    return p[::(len(p) + 4095) // 4096].astype(float)


def _fit(world, table_z):
    if not np.isfinite(world).all() or not np.isfinite(table_z):
        raise ValueError('invalid world coordinates')
    # Nominal face is 13–14 mm above the table. Do not crop a raised or
    # mixed mask down to the points that happen to land near the table.
    lo, mid, hi = np.percentile(world[:, 2] - table_z, [3, 50, 97])
    if not (.005 <= mid <= .024 and lo >= -.005 and hi <= .030 and hi - lo <= .018):
        raise ValueError('not a thin object on the table')
    center = np.median(world, axis=0)
    if np.mean(np.linalg.norm(world - center, axis=1) > .09) > .02:
        raise ValueError('mixed SAM3 mask')
    normal = np.linalg.eigh(np.cov(world.T))[1][:, 0]
    if abs(normal[2]) < np.cos(np.deg2rad(8)):
        raise ValueError('cover tilted')
    fit = heading_xy(world[:, :2])
    if not (83 <= fit['length_mm'] <= 113 and 59 <= fit['width_mm'] <= 89
            and fit['contrast_mm'] >= 8):
        raise ValueError('not a confident 98 x 74 mm D outline')
    return fit['center_mm'] / 1000., fit['axis']


class TableObserver:
    """Keep just the newest cloud. Call read() outside controller streaming."""

    def __init__(self, node, tf_buffer, table_z):
        from sensor_msgs.msg import PointCloud2
        self.node, self.buffer, self.table_z = node, tf_buffer, table_z
        self._pending = self._result = self.axis = None
        self.reason = 'waiting for SAM3 cloud'
        self._sub = node.create_subscription(PointCloud2, '/grasp/object_cloud', self._receive, 1)

    def close(self):
        if self._sub is not None:
            self.node.destroy_subscription(self._sub)
            self._sub = None
        self._pending = self._result = self.axis = None

    def _receive(self, msg):
        self._pending = msg

    def read(self):
        """Return (capture seconds, world XY metres) or None, cached until the next cloud.

        axis points toward the round end in world XY for the returned detection.
        An invalid cloud or missing capture-time TF clears the previous result.
        """
        if self._pending is None:
            return self._result
        from rclpy.time import Time
        from tf2_ros import TransformException

        msg, self._pending = self._pending, None
        self._result = self.axis = None
        try:
            s = msg.header.stamp
            if s.sec < 0 or not 0 <= s.nanosec < 10**9 or (s.sec == 0 and s.nanosec == 0):
                raise ValueError('invalid capture stamp')  # zero requests the latest TF
            p = _points(msg)
            tf = self.buffer.lookup_transform('world', FRAME, Time.from_msg(s)).transform
            t, q = tf.translation, tf.rotation
            quat = np.array([q.x, q.y, q.z, q.w])
            if not np.isclose(np.linalg.norm(quat), 1., atol=.001):
                raise ValueError('invalid camera rotation')
            world = Rotation.from_quat(quat).apply(p) + [t.x, t.y, t.z]
            xy, self.axis = _fit(world, self.table_z)
            self._result = s.sec + s.nanosec * 1e-9, xy
            self.reason = ''
        except (TransformException, ValueError, TypeError, AttributeError, BufferError,
                OverflowError, np.linalg.LinAlgError) as exc:
            self.reason = str(exc)
        return self._result
