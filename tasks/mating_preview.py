"""Generate and visualize a post-lift mating trajectory. NEVER commands hardware."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from motion_planning.motion_limits import MotionLimits
from motion_planning.remaining_plan import RemainingPlan
from motion_planning.mating_planner import plan_mating

JAW = 'sb_shoulder45_bimanual_arm_b_gripper_width_joint'


def preview(result, model, state, urdf, limits, jaw, part_points=None):
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray
    from motion_planning.frozen_preview import VisualTree

    class Preview(Node):
        def __init__(self):
            super().__init__('mating_preview')
            self.tree = VisualTree(urdf)
            self.pub = self.create_publisher(MarkerArray, '/mating/mesh_preview', 1)
            self.moving = {self.tree.root: False}
            for p, c, j, _, _ in self.tree.joints:
                self.moving[c] = self.moving[p] or j.get('name') in model.names
            self.start = time.monotonic()
            if part_points is not None:
                self.local_points = (part_points - result.T_grasp[:3, 3]) @ result.T_grasp[:3, :3]
            else:
                self.local_points = None
            self.create_timer(.1, self.tick)

        @staticmethod
        def point(x):
            return Point(x=float(x[0]), y=float(x[1]), z=float(x[2]))

        def marker(self, ns, i, typ, color):
            m = Marker(); m.header.frame_id = 'arm_b_base'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = ns; m.id = i; m.type = typ; m.action = Marker.ADD
            m.pose.orientation.w = 1.; m.lifetime.sec = 1
            m.color.r, m.color.g, m.color.b, m.color.a = color
            return m

        def tick(self):
            p = result.trajectory
            duration = p.time[-1] / limits.speed_scale
            elapsed = min(duration, (time.monotonic() - self.start) % (duration + 1.))
            i = min(len(p.time)-1, int(np.searchsorted(p.time, elapsed*limits.speed_scale)))
            q = p.q[i]
            F = self.tree.transforms({**state, **dict(zip(model.names, q)), JAW: jaw})
            B = np.linalg.inv(F['arm_b_base']); markers = []
            for k, (link, T, g) in enumerate(self.tree.visuals):
                if not self.moving[link]:
                    continue
                A = B @ F[link] @ T
                m = self.marker('mating_mesh', k, Marker.MESH_RESOURCE if g.tag == 'mesh' else Marker.CUBE, (.3,.8,1.,.65))
                m.pose.position = self.point(A[:3,3])
                m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, Rotation.from_matrix(A[:3,:3]).as_quat())
                if g.tag == 'mesh':
                    m.mesh_resource = g.get('filename'); m.mesh_use_embedded_materials = False
                    size = np.fromstring(g.get('scale','1 1 1'), sep=' ')
                else:
                    size = np.fromstring(g.get('size'), sep=' ')
                m.scale.x, m.scale.y, m.scale.z = map(float, size)
                markers.append(m)
            for stage, color in [(3,(.2,.8,.4,1.)), (4,(1.,.5,.1,1.))]:
                ids = np.flatnonzero(p.stage == stage)
                if stage == 4:
                    ids = np.r_[ids[0]-1, ids]
                m = self.marker('mating_path', stage, Marker.LINE_STRIP, color)
                m.scale.x = .004; m.points = [self.point(v) for v in p.tcp[ids,:3,3]]
                markers.append(m)
            if self.local_points is not None:
                A = p.tcp[i]
                cloud = self.local_points @ A[:3,:3].T + A[:3,3]
                m = self.marker('mating_part', 0, Marker.POINTS, (1.,.65,.15,1.))
                m.scale.x = m.scale.y = .003
                m.points = [self.point(v) for v in cloud]; markers.append(m)
            m = self.marker('mating_label', 0, Marker.TEXT_VIEW_FACING, (1.,1.,1.,1.))
            m.pose.position = self.point(p.tcp[i,:3,3]+[0,0,.12]); m.scale.z = .025
            m.text = ('TRANSFER' if p.stage[i] == 3 else 'INSERTION') + ' / PREVIEW ONLY'
            markers.append(m); self.pub.publish(MarkerArray(markers=markers))

    rclpy.init(); node = None
    try:
        node = Preview(); print('RViz: /mating/mesh_preview (MarkerArray), arm_b_base', flush=True)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None: node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grasp-plan', required=True, type=Path)
    p.add_argument('--target', required=True, type=Path)
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--jaw', type=float, help='Measured or hypothetical retained jaw fraction, for visualization only')
    p.add_argument('--part-cloud', type=Path, help='Optional Nx3 .npy original (before grasp) target points in arm_b_base, metres')
    p.add_argument('--output', type=Path, help='Optional new diagnostic NPZ; never overwrite')
    p.add_argument('--no-rviz', action='store_true')
    a = p.parse_args()
    raw = a.grasp_plan.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
    with np.load(a.grasp_plan, allow_pickle=False) as f:
        limits = MotionLimits(*map(float, f['motion_limits'])) if 'motion_limits' in f else MotionLimits()
    grasp = RemainingPlan(a.grasp_plan, a.urdf, limits)
    if grasp.digest != digest or hashlib.sha256(a.grasp_plan.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Grasp file changed during planning')
    q_grasp = grasp.curve(1, grasp.duration(1))
    q_lift = grasp.curve(2, grasp.duration(2))
    target_raw = a.target.read_bytes(); spec = json.loads(target_raw)
    result = plan_mating(grasp.model, q_grasp, q_lift, spec, limits)
    tr = result.trajectory
    jaw = float(grasp.state[JAW] if a.jaw is None else a.jaw)
    if not np.isfinite(jaw) or not 0 <= jaw <= 1: p.error('Jaw fraction must be in [0,1]')
    part = None
    if a.part_cloud:
        part = np.asarray(np.load(a.part_cloud, allow_pickle=False), dtype=float)
        if part.ndim != 2 or part.shape[1] != 3 or not len(part) or not np.isfinite(part).all():
            p.error('Expected finite Nx3 original target points in arm_b_base')
        # Limit RViz load, NOT a collision representation.
        part = part[::max(1, int(np.ceil(len(part)/10000)))]
    print('DIAGNOSTIC ONLY: not collision checked; no physical commands.')
    if a.jaw is None: print('Using original frozen jaw width; supply --jaw for retained-part visualization.')
    print('Post-lift TCP:\n', result.T_lift, '\nPre-mating TCP:\n', result.T_pre, '\nGoal TCP:\n', result.T_goal)
    print('Transfer / insertion preview duration (s):', result.transfer_duration/limits.speed_scale,
          (tr.time[-1]-result.transfer_duration)/limits.speed_scale)
    if a.output:
        with a.output.open('xb') as f:
            np.savez_compressed(f, time=tr.time, q=tr.q, tcp=tr.tcp, stage=tr.stage,
                                base='arm_b_base', tip='arm_b_tcp', joint_names=grasp.model.names,
                                motion_limits=limits.values, T_grasp=result.T_grasp, T_lift=result.T_lift,
                                T_pre=result.T_pre, T_goal=result.T_goal, transfer_duration=result.transfer_duration,
                                grasp_sha256=digest, target_sha256=hashlib.sha256(target_raw).hexdigest(),
                                urdf_sha256=hashlib.sha256(Path(a.urdf).read_bytes()).hexdigest(), diagnostic_only=True)
        print('Saved diagnostic samples:', a.output)
    if not a.no_rviz:
        preview(result, grasp.model, grasp.state, a.urdf, limits, jaw, part)

if __name__ == '__main__':
    main()
