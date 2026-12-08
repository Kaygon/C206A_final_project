"""Read a frozen SAM3 observation and visualize geometric grasp hypotheses in ROS2.

Inputs: synchronized NPZ and mask PNG from the existing perception pipeline.
Outputs: PointCloud2, MarkerArray, PoseArray and PoseStamped visualization topics.
All ROS positions are metres in the original camera frame. No robot commands,
TF broadcasts, collision validation or physical insertion-depth planning.
"""
import argparse
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import Header
from geometry_msgs.msg import Point, Pose, PoseArray, PoseStamped, Quaternion
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from grasp_pipeline import GraspPipeline


class GraspVisualizer(Node):
    """Publish a static grasp-planning snapshot, repeated for RViz subscribers.

    Args:
        result: PipelineResult from GraspPipeline, including optional table.
        scene_xyz: (N,3) full cloud in camera-frame metres.
        scene_rgb: (N,3) RGB uint8 values.
        object_xyz: (M,3) segmented cloud in the same frame and units.
        object_rgb: (M,3) RGB uint8 values.
        frame_id: Source camera frame name (not optical frame).
    """

    def __init__(self, result, scene_xyz, scene_rgb, object_xyz, object_rgb, frame_id):
        """Construct messages once and publish them periodically; no motion I/O."""
        super().__init__('grasp_visualizer')
        if not frame_id or not result.candidates:
            raise ValueError('A source frame and at least one grasp are required')
        self.frame_id = frame_id
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.object_pub = self.create_publisher(PointCloud2, '/grasp/object_cloud', qos)
        self.scene_pub = self.create_publisher(PointCloud2, '/grasp/scene_cloud', qos)
        self.marker_pub = self.create_publisher(MarkerArray, '/grasp/markers', qos)
        self.candidates_pub = self.create_publisher(PoseArray, '/grasp/candidates', qos)
        self.best_pub = self.create_publisher(PoseStamped, '/grasp/best_pose', qos)
        self.object_msg = self.cloud_message(object_xyz, object_rgb)
        self.scene_msg = self.cloud_message(scene_xyz, scene_rgb)
        self.marker_msg = self.build_markers(result)
        self.candidate_msg = PoseArray(header=self.header(), poses=[
            self.pose(c.T_camera_grasp) for c in result.candidates])
        self.best_msg = PoseStamped(header=self.header(), pose=self.pose(result.best.T_camera_grasp))
        self.timer = self.create_timer(1.0, self.publish_snapshot)
        self.publish_snapshot()
        self.get_logger().info(f'Publishing {len(result.candidates)} static grasp hypotheses in {frame_id}; no robot commands')

    def header(self):
        """Return source-frame header with zero time for offline snapshot display."""
        return Header(frame_id=self.frame_id)

    @staticmethod
    def point(xyz):
        """Convert a three-vector in metres to a ROS Point."""
        return Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))

    @staticmethod
    def quaternion(R):
        """Convert a proper (3,3) rotation matrix to a normalized ROS quaternion."""
        R = np.asarray(R, dtype=float)
        if R.shape != (3, 3) or not np.isfinite(R).all() or not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1, atol=1e-5):
            raise ValueError('Expected a proper rotation matrix')
        # Symmetric eigenproblem, quaternion ordered x,y,z,w.
        xx, xy, xz = R[0]; yx, yy, yz = R[1]; zx, zy, zz = R[2]
        K = np.array([[xx-yy-zz, xy+yx, xz+zx, zy-yz],
                      [xy+yx, yy-xx-zz, yz+zy, xz-zx],
                      [xz+zx, yz+zy, zz-xx-yy, yx-xy],
                      [zy-yz, xz-zx, yx-xy, xx+yy+zz]]) / 3
        q = np.linalg.eigh(K)[1][:, -1]
        if q[3] < 0:
            q = -q
        return Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))

    @classmethod
    def pose(cls, T):
        """Convert a grasp-to-camera (4,4) matrix with metre translation to Pose."""
        return Pose(position=cls.point(T[:3, 3]), orientation=cls.quaternion(T[:3, :3]))

    def cloud_message(self, xyz, rgb):
        """Encode finite XYZ (metres) and RGB (0–255) as packed PointCloud2."""
        xyz, rgb = np.asarray(xyz), np.asarray(rgb)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
            raise ValueError('XYZ and RGB must both have shape (N,3)')
        valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 0] > 0)
        xyz = xyz[valid]; rgb = rgb[valid].astype(np.uint32)
        records = np.empty(len(xyz), dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
        for i, name in enumerate(('x','y','z')):
            records[name] = xyz[:, i]
        records['rgb'] = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        msg = PointCloud2(header=self.header(), height=1, width=len(xyz),
                          is_bigendian=False, point_step=16, row_step=16*len(xyz), is_dense=True)
        msg.fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                      for i, name in enumerate(('x','y','z','rgb'))]
        msg.data = records.tobytes()
        return msg

    def marker(self, ns, ident, kind, rgba, scale, T=None, points=None, text=''):
        """Create a marker; scale is metres and rgba components lie in [0,1]."""
        m = Marker(header=self.header(), ns=ns, id=ident, type=kind, action=Marker.ADD)
        m.pose.orientation.w = 1.0
        if T is not None:
            m.pose = self.pose(T)
        m.scale.x, m.scale.y, m.scale.z = map(float, scale)
        m.color.r, m.color.g, m.color.b, m.color.a = map(float, rgba)
        if points is not None:
            m.points = [self.point(p) for p in points]
        m.text = text
        return m

    def build_markers(self, result):
        """Return best grasp axes, inferred contacts, open-jaw proxies and table.

        All jaw proxies terminate at the estimated top plane. They are not
        actual gripper geometry or a proposed physical insertion depth.
        Alternative contact spans are shown separately for RViz toggling.
        """
        markers = []
        best = result.best
        T = best.T_camera_grasp
        R, center = T[:3, :3], T[:3, 3]
        pca = result.boundary.pca
        plane = result.boundary.plane_center_mm
        def contacts(candidate):
            return pca.to_camera(np.column_stack([candidate.contacts_mm, np.full(2, plane)]))
        for i, color in enumerate([(1,0.15,0.15,1), (0.15,1,0.15,1), (0.15,0.4,1,1)]):
            markers.append(self.marker('best_axes', i, Marker.ARROW, color, (.002,.004,.006),
                                       points=[center, center+.035*R[:, i]]))
        pts = contacts(best)
        markers.append(self.marker('best_contacts', 0, Marker.SPHERE_LIST, (0.1,1,0.2,1), (.005,.005,.005), points=pts))
        markers.append(self.marker('best_contact_span', 0, Marker.LINE_LIST, (0.1,1,0.2,1), (.0015,0,0), points=pts))
        # Proxy jaw dimensions (closing thickness, lateral width, approach length).
        # Inner faces are separated by opening_mm; tips lie at the top plane.
        thickness, width, length = .005, .018, .035
        opening = best.opening_mm / 1000
        for i, sign in enumerate((-1, 1)):
            jaw = T.copy()
            jaw[:3, 3] = center + sign*(opening/2+thickness/2)*R[:,0] - length/2*R[:,2]
            markers.append(self.marker('illustrative_open_jaws', i, Marker.CUBE, (1,.65,.1,.65),
                                       (thickness,width,length), T=jaw))
        for i, candidate in enumerate(result.candidates[1:], start=2):
            markers.append(self.marker('alternative_contact_spans', i, Marker.LINE_LIST, (.2,.8,1,.55), (.0008,0,0), points=contacts(candidate)))
        label = np.eye(4); label[:3,3] = center - .065*R[:,2]
        markers.append(self.marker('best_label', 0, Marker.TEXT_VIEW_FACING, (1,1,1,1), (0,0,.008), T=label,
                                   text=f'Best: {best.width_mm:.1f} mm / open {best.opening_mm:.1f} mm'))
        if result.table is not None:
            table = result.table
            table_T = np.eye(4); table_T[:3,:3] = table.table_axes
            # Thin patch below plane so upper face coincides with fitted plane.
            table_T[:3,3] = table.table_origin - .0005*table.normal
            markers.append(self.marker('estimated_table', 0, Marker.CUBE, (.45,.55,.65,.22), (.25,.25,.001), T=table_T))
        return MarkerArray(markers=markers)

    def publish_snapshot(self):
        """Republish immutable visualization messages once per second."""
        self.object_pub.publish(self.object_msg)
        self.scene_pub.publish(self.scene_msg)
        self.marker_pub.publish(self.marker_msg)
        self.candidates_pub.publish(self.candidate_msg)
        self.best_pub.publish(self.best_msg)


def main():
    """Load a frozen snapshot, run the existing planner and spin visualization only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='cloud_results/latest_cloud.npz')
    parser.add_argument('--mask', default='cloud_results/latest_mask.png')
    args = parser.parse_args()
    # The acquisition node must be stopped before reading this snapshot.
    result = GraspPipeline().from_npz(args.input, args.mask)
    with np.load(args.input) as data:
        inputs = (data['xyz'], data['rgb'], data['object_xyz'], data['object_rgb'], str(data['frame_id'].item()))
    rclpy.init()
    node = None
    try:
        node = GraspVisualizer(result, *inputs)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
