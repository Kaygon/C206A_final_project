#!/usr/bin/env python3
"""Read-only live grasp waypoint visualization, using capture-time TF.

Subscribe to the existing corrected TCP PoseArray and estimated table marker.
Match their capture headers exactly. Publish a PoseArray in arm_b_base in
order [pre-grasp, grasp, lift]. No controller clients or motion commands.
"""
import os
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from tf2_ros import Buffer, TransformListener, TransformException
from geometry_msgs.msg import Pose, PoseArray
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header


class GraspPoseTransformer(Node):
    """Generate diagnostic TCP waypoints using a synchronized table normal.

    All translations are metres internally; rotations are active, xyzw
    quaternions. A TF lookup target=base, source=camera maps camera points
    into base coordinates. TCP +Z is the approach direction. The table
    marker's +Z is the fitted unit normal toward the camera.
    """
    def __init__(self):
        super().__init__('grasp_pose_transformer')
        self.declare_parameter('base_frame', 'arm_b_base')
        self.declare_parameter('pregrasp_mm', 50.0)
        self.declare_parameter('lift_mm', 100.0)
        self.declare_parameter('max_age_s', 5.0)
        self.declare_parameter('depth_correction_mm', 0.0)  # + = grasp deeper along the approach (measured bias)
        self.declare_parameter('lateral_correction_mm', 0.0)  # manual shift along the TCP x (jaw closing) axis
        # auto_center: shift the grasp along TCP x by the jaw-centre offset measured after each place
        # (calibration/place_errors.yaml from tasks.check_place), so both fingers touch together.
        self.declare_parameter('auto_center', True)
        # tcp_above_table_mm > 0: put the grasp TCP this high above the calibrated table top (world z table_z),
        # whatever height SAM3 gives the cover's top face (12/18 the same depth_correction gave 10..22 mm above the
        # table from run to run; 10 mm hit the engine on the place, 22 mm caught only the rim). Replaces
        # depth_correction_mm for that grasp.
        self.declare_parameter('tcp_above_table_mm', 0.0)
        self.declare_parameter('table_z', 0.082)
        self.declare_parameter('world_frame', 'world')
        self.base = self.get_parameter('base_frame').value
        self.pre = self.get_parameter('pregrasp_mm').value / 1000.0
        self.lift = self.get_parameter('lift_mm').value / 1000.0
        self.max_age = self.get_parameter('max_age_s').value
        self.depth = float(self.get_parameter('depth_correction_mm').value) / 1000.0
        if not -0.015 <= self.depth <= 0.015:
            raise ValueError('depth_correction_mm must be within +-15 mm')
        self.lateral = float(self.get_parameter('lateral_correction_mm').value) / 1000.0
        self.tcp_h = float(self.get_parameter('tcp_above_table_mm').value) / 1000.0
        if not (self.tcp_h == 0 or 0.008 <= self.tcp_h <= 0.035):
            raise ValueError('tcp_above_table_mm must be 0 (off) or 8-35 mm')
        self.table_z = float(self.get_parameter('table_z').value)
        self.world = self.get_parameter('world_frame').value
        if not -0.015 <= self.lateral <= 0.015:
            raise ValueError('lateral_correction_mm must be within +-15 mm')
        if not self.base or not np.all(np.isfinite([self.pre,self.lift,self.max_age])) or min(self.pre,self.lift,self.max_age) <= 0:
            raise ValueError('Positive finite offsets and age limit required')
        self.buffer = Buffer(cache_time=Duration(seconds=30.0))
        self.listener = TransformListener(self.buffer, self)
        self.pub = self.create_publisher(PoseArray, '/grasp/base_waypoints', 1)
        self.tcp_sub = self.create_subscription(PoseArray, '/grasp/tcp_hypotheses', self.on_tcp, 5)
        self.marker_sub = self.create_subscription(MarkerArray, '/grasp/markers', self.on_markers, 5)
        self.tcp = None
        self.table = None
        self.published = None
        self.latest_key = None
        self.active = False
        self.auto_center = bool(self.get_parameter('auto_center').value)
        self.center_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                        'calibration', 'grasp_center.yaml')
        self.errors_file = os.path.join(os.path.dirname(self.center_file), 'place_errors.yaml')
        self.applied_file = os.path.join(os.path.dirname(self.center_file), 'grasp_shift_applied.yaml')
        self.center_mtime, self.learned = None, 0.0  # learned shift along TCP x (m)
        self.timer = self.create_timer(0.1, self.update)
        self.get_logger().info(f'Visualization only: /grasp/base_waypoints in {self.base}; '
                               + (f'grasp TCP {self.tcp_h*1000:.1f} mm above the table (z {self.table_z*1000:.0f} mm),'
                                  if self.tcp_h else f'depth correction {self.depth*1000:+.1f} mm,')
                               + f' lateral correction {self.lateral*1000:+.1f} mm (TCP x)')

    @staticmethod
    def key(header):
        """Return capture time and frame identifier for exact matching."""
        return (header.stamp.sec, header.stamp.nanosec, header.frame_id)

    @staticmethod
    def matrix(q):
        """Convert a finite unit quaternion (xyzw) to a 3x3 rotation."""
        a = np.array([q.x,q.y,q.z,q.w], dtype=float)
        if not np.all(np.isfinite(a)) or not np.isclose(np.linalg.norm(a),1.0,atol=1e-3):
            raise ValueError('Invalid quaternion')
        return Rotation.from_quat(a).as_matrix()

    @staticmethod
    def vector(p):
        """Convert Point or Vector3 to a finite 3-vector in metres."""
        a = np.array([p.x,p.y,p.z],dtype=float)
        if not np.all(np.isfinite(a)):
            raise ValueError('Invalid position')
        return a

    @staticmethod
    def pose(p, R):
        """Construct ROS Pose from metre position and proper rotation."""
        q = Rotation.from_matrix(R).as_quat()
        msg = Pose()
        msg.position.x,msg.position.y,msg.position.z = map(float,p)
        msg.orientation.x,msg.orientation.y,msg.orientation.z,msg.orientation.w = map(float,q)
        return msg

    @staticmethod
    def waypoints(R_bc, t_bc, R_cg, p_cg, n_c, pre, lift, depth=0.0, lateral=0.0):
        """Return (3,3) positions and common orientation in base frame.

        Args:
            R_bc, R_cg: (3,3) camera-to-base and grasp-to-camera rotations.
            t_bc, p_cg: (3,) translation vectors in metres.
            n_c: (3,) unit table normal in camera coordinates.
            pre, lift: positive offsets in metres.
        Returns:
            Positions ordered pre-grasp, grasp, lift; rotation R_bg.
        """
        R_bg = R_bc @ R_cg
        p = R_bc @ p_cg + t_bc
        n = R_bc @ n_c
        a = R_bg[:,2]
        if not np.isclose(np.linalg.norm(n),1.0,atol=1e-5) or a @ n >= -0.5:
            raise ValueError('Approach does not point toward estimated table')
        p = p + depth*a + lateral*R_bg[:,0]
        return np.stack([p-pre*a,p,p+lift*n]), R_bg

    def invalidate(self, stamp=None):
        """Clear diagnostic output; never republish an expired waypoint."""
        if self.active:
            header = Header(frame_id=self.base)
            if stamp is not None:
                header.stamp = stamp
            else:
                header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(PoseArray(header=header))
        self.active = False
        self.published = None

    def on_tcp(self, msg):
        """Receive corrected camera-frame TCP or explicit invalidation."""
        k = self.key(msg.header)
        if self.latest_key is not None and k[:2] < self.latest_key[:2]:
            return
        self.latest_key = k
        if len(msg.poses) != 1:
            self.tcp = None
            self.table = None
            self.invalidate(msg.header.stamp)
            return
        self.tcp = msg

    def on_markers(self, msg):
        """Extract only the estimated_table marker, not arbitrary mesh poses."""
        tables = [m for m in msg.markers if m.ns == 'estimated_table' and m.action == Marker.ADD and m.type == Marker.CUBE]
        if len(tables) == 1:
            self.table = tables[0]
        elif any(m.action == Marker.DELETEALL for m in msg.markers):
            self.table = None
            self.tcp = None
            self.invalidate()

    def read_center(self):
        """Grasp shift along TCP x (jaw axis) so both fingers touch the cover together.

        Preferred: calibration/grasp_center.yaml, written by place_planner from how far the wrist camera saw the
        cover move while the jaw closed (same camera pose before/after, so it measures the push of the first
        finger directly). Fallback before any such measurement: -median in-hand offset from check_place
        (calibration/place_errors.yaml). Re-read when either file changes."""
        if not self.auto_center:
            return
        mt = []
        for f in (self.center_file, self.errors_file):
            try:
                mt.append(os.path.getmtime(f))
            except OSError:
                mt.append(None)
        if mt == self.center_mtime:
            return
        self.center_mtime = mt
        try:
            d = (yaml.safe_load(open(self.center_file)) or {}) if mt[0] else {}
            if d.get('slides'):
                v, src = float(d['lateral_mm']), f'measured slide while closing, {len(d["slides"])} grasps'
            else:
                runs = (yaml.safe_load(open(self.errors_file)) or []) if mt[1] else []
                xs = [float(r['slide_x_mm']) for r in runs if 'slide_x_mm' in r][-5:]
                if not xs:
                    return
                v, src = -float(np.median(xs)), f'in-hand offset from {len(xs)} placements'
        except Exception:
            return
        self.learned = float(np.clip(v, -10.0, 10.0)) / 1000.0
        self.get_logger().info(f'auto centre: grasp shifted {self.learned*1000:+.1f} mm along TCP x ({src})')
        try:  # tell place_planner which shift the next grasps really use, so its slide learning starts from it
            with open(self.applied_file, 'w') as f:
                yaml.safe_dump({'lateral_mm': round((self.learned + self.lateral) * 1000, 2), 'source': src}, f)
        except OSError:
            pass

    def update(self):
        """Retry exact-time TF without blocking the listener's executor."""
        self.read_center()
        now = self.get_clock().now().nanoseconds
        if self.published is not None:
            sec, ns, _ = self.published
            if (now-sec*10**9-ns)/1e9 > self.max_age:
                self.invalidate()
        if self.tcp is None or self.table is None:
            return
        header = self.tcp.header
        key = self.key(header)
        if key != self.key(self.table.header) or key == self.published:
            return
        stamp = Time.from_msg(header.stamp)
        age = (now-stamp.nanoseconds)/1e9
        if stamp.nanoseconds == 0 or not header.frame_id or not 0 <= age <= self.max_age:
            self.invalidate()
            self.tcp = None
            return
        try:
            tr = self.buffer.lookup_transform(self.base, header.frame_id, stamp)
        except TransformException as exc:
            self.get_logger().warn(f'Waiting for capture-time TF: {exc}', throttle_duration_sec=2.0)
            return
        try:
            R_bc = self.matrix(tr.transform.rotation)
            t_bc = self.vector(tr.transform.translation)
            p = self.tcp.poses[0]
            R_cg = self.matrix(p.orientation)
            p_cg = self.vector(p.position)
            n_c = self.matrix(self.table.pose.orientation)[:,2]
            depth = self.depth
            if self.tcp_h:
                tw = self.buffer.lookup_transform(self.world, self.base, Time())
                R_wb, t_wb = self.matrix(tw.transform.rotation), self.vector(tw.transform.translation)
                p0 = R_wb @ (R_bc @ p_cg + t_bc) + t_wb
                a_z = (R_wb @ R_bc @ R_cg)[2, 2]
                if a_z > -0.9:
                    raise ValueError('gripper not pointing down: cannot set the TCP height above the table')
                depth = (self.table_z + self.tcp_h - p0[2]) / a_z
                if abs(depth) > 0.03:
                    raise ValueError(f'SAM3 grasp is {depth*1000:+.0f} mm from {self.tcp_h*1000:.0f} mm above the table: '
                                     'not the cover on the table?')
            positions, R_bg = self.waypoints(R_bc,t_bc,R_cg,p_cg,n_c,self.pre,self.lift,depth,self.lateral+self.learned)
            out = PoseArray(header=Header(frame_id=self.base,stamp=header.stamp),poses=[self.pose(x,R_bg) for x in positions])
            self.pub.publish(out)
            self.published = key
            self.active = True
            self.get_logger().info('Base-frame TCP [pre, grasp, lift] (m): '+np.array2string(positions,precision=4)+f' | age={age:.2f} s')
        except TransformException as exc:
            self.get_logger().warn(f'Waiting for tf {self.world} <- {self.base}: {exc}', throttle_duration_sec=2.0)
        except ValueError as exc:
            self.invalidate(header.stamp)
            self.tcp = None
            self.get_logger().warn(f'Waypoint rejected: {exc}')


def main():
    rclpy.init()
    node = None
    try:
        node = GraspPoseTransformer()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.invalidate()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
