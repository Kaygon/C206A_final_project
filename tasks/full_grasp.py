"""Single-entry Arm B grasp workflow, read-only unless explicitly enabled.

Requires the existing pregrasp_execution and grasp_completion modules. Live
perception and the pose transformer run separately. Freeze one waypoint set,
review the entire reconstructed path, then perform separately authorized stages
or an explicitly selected streamlined sequence with a retention check before lift.
No collision certification, contact sensing, or automatic recovery is provided.
"""
import argparse
import hashlib
from pathlib import Path
import select
import sys
import tempfile
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray
import yaml

from motion_planning.frozen_preview import FrozenPreview, VisualTree
from motion_planning.remaining_plan import RemainingPlan
from motion_planning.motion_limits import MotionLimits
from tasks.grasp_executor import load_plan
from control.remaining_controller import RemainingController

JAW = 'sb_shoulder45_bimanual_arm_b_gripper_width_joint'


class FullPlan:
    """Bind validated pre-grasp and remaining curves to one immutable file digest.

    Curves take elapsed seconds and return six joint angles in radians.
    All durations include the reviewed execution speed scaling.
    """
    def __init__(self, path, urdf, limits=None):
        self.path = Path(path)
        self.digest, self.created, self.state, self.pre, self.pre_duration = load_plan(path, urdf, limits)
        self.remaining = RemainingPlan(path, urdf, limits)
        self.model = self.remaining.model
        if self.digest != self.remaining.digest or self.state != self.remaining.state:
            raise ValueError('Frozen file changed during validation')
        if not np.allclose(self.pre(self.pre_duration), self.remaining.curve(1, 0), atol=1e-9, rtol=0):
            raise ValueError('Pre-grasp/descent discontinuity')

    def duration(self, stage):
        return self.pre_duration if stage == 0 else self.remaining.duration(stage)

    def curve(self, stage, t):
        return self.pre(t) if stage == 0 else self.remaining.curve(stage, t)

    def verify_file(self, fresh=False):
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.digest:
            raise RuntimeError('Frozen file changed; abort')
        if fresh and not 0 <= time.time() - self.created <= 300:
            raise RuntimeError('Initial plan older than 300 seconds; restart and review')


class FullPreview(Node):
    """Animate exact controller curves, with illustrative jaw closing only.

    The lift uses a hypothetical retained jaw fraction; the physical object is
    NOT rendered or collision checked. The real robot is never commanded here.
    """
    def __init__(self, plan, urdf, jaw):
        super().__init__('full_grasp_preview')
        self.plan, self.jaw = plan, jaw
        self.tree = VisualTree(urdf)
        self.moving = {self.tree.root: False}
        for p, c, j, _, _ in self.tree.joints:
            self.moving[c] = self.moving[p] or j.get('name') in plan.model.names
        self.pub = self.create_publisher(MarkerArray, '/grasp/full_mesh_preview', 1)
        self.start = time.monotonic()
        self.create_timer(.1, self.tick)

    def tick(self):
        p = self.plan
        d0, d1, d2 = [p.duration(i) for i in range(3)]
        t = (time.monotonic() - self.start) % (d0 + d1 + 2 + d2 + 1)
        if t < d0:
            q, jaw, label = p.curve(0, t), 1., 'PRE-GRASP'
        elif t < d0 + d1:
            q, jaw, label = p.curve(1, t-d0), 1., 'DESCENT'
        elif t < d0 + d1 + 2:
            q = p.curve(1, d1)
            jaw = 1 + (self.jaw-1)*(t-d0-d1)/2
            label = 'HYPOTHETICAL JAW CLOSURE'
        else:
            q, jaw, label = p.curve(2, t-d0-d1-2), self.jaw, 'LIFT (object not rendered)'
        state = {**p.state, **dict(zip(p.model.names, q)), JAW: jaw}
        F = self.tree.transforms(state)
        B = np.linalg.inv(F['arm_b_base'])
        markers = []
        for k, (link, T, g) in enumerate(self.tree.visuals):
            if not self.moving[link]:
                continue
            A = B @ F[link] @ T
            m = Marker()
            m.header.frame_id = 'arm_b_base'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'full_grasp_mesh'; m.id = k
            m.type = Marker.MESH_RESOURCE if g.tag == 'mesh' else Marker.CUBE
            m.action = Marker.ADD
            m.pose.position = Point(x=float(A[0,3]), y=float(A[1,3]), z=float(A[2,3]))
            m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, Rotation.from_matrix(A[:3,:3]).as_quat())
            m.color.r, m.color.g, m.color.b, m.color.a = .3, .8, 1., .65
            m.lifetime.sec = 1
            if g.tag == 'mesh':
                m.mesh_resource = g.get('filename')
                m.mesh_use_embedded_materials = False
                s = np.fromstring(g.get('scale', '1 1 1'), sep=' ')
            else:
                s = np.fromstring(g.get('size'), sep=' ')
            m.scale.x, m.scale.y, m.scale.z = map(float, s)
            markers.append(m)
        m = Marker(); m.header.frame_id = 'arm_b_base'; m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'full_grasp_stage'; m.id = 0; m.type = Marker.TEXT_VIEW_FACING; m.action = Marker.ADD
        pos = p.model.fk(q)[:3,3] + np.array([0,0,.12])
        m.pose.position = Point(x=float(pos[0]),y=float(pos[1]),z=float(pos[2])); m.pose.orientation.w = 1.
        m.scale.z = .025; m.color.r = m.color.g = m.color.b = m.color.a = 1.; m.lifetime.sec = 1
        m.text = label + '\n' + p.digest[:12]
        self.pub.publish(MarkerArray(markers=markers+[m]))


def gate(node, phrase):
    """Keep preview/feedback callbacks alive while awaiting terminal approval."""
    print((phrase+': press Enter to continue; anything else aborts:') if phrase else
          'Press Enter ONLY after confirming secure object retention and clear lift path; any other input aborts:', flush=True)
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.05)
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line or line.strip() not in ('', phrase):  # Enter (or the old typed word)
                raise RuntimeError('Operator aborted; no further stage')
            return
    raise RuntimeError('ROS stopped')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Enable separately authorized physical stages')
    parser.add_argument('--streamlined', action='store_true',
                        help='One initial START authorization; automatically approach and close, then press Enter after verifying retention to authorize lift.')
    parser.add_argument('--close-target', type=float)
    parser.add_argument('--contact-window', type=float, nargs=2)
    parser.add_argument('--gripper-speed', type=float, default=.1)
    parser.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--capture-timeout', type=float, default=60.)
    parser.add_argument('--velocity', type=float, default=.15, help='Planning joint velocity cap (rad/s)')
    parser.add_argument('--acceleration', type=float, default=.30, help='Planning joint acceleration cap (rad/s^2)')
    parser.add_argument('--speed-scale', type=float, default=.5, help='Execution time scaling (0 < scale <= 1)')
    a = parser.parse_args()
    try:
        limits = MotionLimits(a.velocity, a.acceleration, a.speed_scale)
    except ValueError as exc:
        parser.error(str(exc))
    print(f'Planning caps: {limits.velocity:g} rad/s, {limits.acceleration:g} rad/s^2; execution caps: {limits.execution_velocity:g} rad/s, {limits.execution_acceleration:g} rad/s^2', flush=True)
    if not np.isfinite(a.capture_timeout) or a.capture_timeout <= 0:
        parser.error('Positive finite capture timeout required')
    if a.execute or a.close_target is not None or a.contact_window is not None:
        if a.close_target is None or a.contact_window is None:
            parser.error('Measured/approved --close-target and --contact-window LOW HIGH required together')
        if not all(np.isfinite(v) for v in [a.close_target, a.gripper_speed, *a.contact_window]) or not 0 <= a.close_target <= a.contact_window[0] <= a.contact_window[1] < .99 or not 0 < a.gripper_speed <= .2:
            parser.error('Invalid jaw parameters')
    if a.streamlined and not a.execute:
        parser.error('--streamlined requires --execute')
    if a.execute and not sys.stdin.isatty():
        parser.error('Physical execution requires an interactive terminal')
    # A new file every run; never overwrite an earlier reviewed plan.
    root = Path('grasp_runs'); root.mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix='run-', dir=root)).resolve() / 'frozen_trajectory.npz'
    urdf = str(Path(a.urdf).resolve())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = FrozenPreview(limits=limits)
        if Path(node.get_parameter('urdf').value).resolve() != Path(urdf):
            raise RuntimeError('FrozenPreview URDF differs from requested model')
        result = node.set_parameters([Parameter('output', value=str(path))])[0]
        if not result.successful:
            raise RuntimeError('Could not set output path: '+result.reason)
        deadline = time.monotonic()+a.capture_timeout
        while rclpy.ok() and not path.is_file():
            if time.monotonic() >= deadline:
                raise RuntimeError('No valid frozen hypothesis before capture timeout')
            rclpy.spin_once(node, timeout_sec=.1)
        if not path.is_file():
            raise RuntimeError('Capture interrupted')
        node.destroy_node(); node = None
        plan = FullPlan(path, urdf, limits)
        print('Frozen file:', path, '\nSHA256:', plan.digest, flush=True)
        for i, name in enumerate(('Pre-grasp','Descent','Lift')):
            print(name, 'duration (s):', round(plan.duration(i),3), 'end (deg):', np.degrees(plan.curve(i,plan.duration(i))))
        # In read-only mode without jaw geometry, do not invent a closing target.
        jaw = a.close_target if a.close_target is not None else 1.
        node = FullPreview(plan, urdf, jaw)
        print('RViz: /grasp/full_mesh_preview; Fixed Frame arm_b_base. NOT collision certified.', flush=True)
        if a.close_target is None:
            print('No jaw target supplied: preview keeps jaw open.', flush=True)
        if not a.execute:
            print('READ ONLY. Ctrl-C exits; no robot commands.', flush=True)
            rclpy.spin(node)
            return
        print('Review entire path and both arms, actual object and carried-object clearance, approved gripping settings, lab supervision and hardware E-stop. Confirm object unchanged. No automatic collision detection.', flush=True)
        if a.streamlined:
            print('STREAMLINED: START authorizes pre-grasp, descent and closing without intermediate prompts. Review entire frozen path first; lift still requires retention confirmation.', flush=True)
        gate(node, 'START' if a.streamlined else 'REVIEW '+plan.digest)
        plan.verify_file(fresh=True)
        node.destroy_node(); node = None
        with open(a.config) as f:
            cfg = yaml.safe_load(f)['arms']
        node = Node('full_grasp_executor')
        c = RemainingController(node, cfg, plan.state)
        c.acquire(); print('Initial hardware preflight passed.', flush=True)
        if not a.streamlined:
            gate(node, 'EXECUTE ARM B PREGRASP'); c.acquire()
        plan.verify_file(fresh=True)
        c.move(lambda t: plan.curve(0,t), plan.duration(0))
        print('Pre-grasp completed.' if a.streamlined else 'Pre-grasp completed. Inspect actual alignment and unchanged object.', flush=True)
        c.set_start(plan.curve(1,0), 1.); c.acquire()
        if not a.streamlined:
            gate(node, 'EXECUTE ARM B DESCENT'); c.acquire()
        plan.verify_file()
        c.move(lambda t: plan.curve(1,t), plan.duration(1))
        print('Descent completed.' if a.streamlined else 'Descent completed. Inspect actual fingertip placement.', flush=True)
        c.set_start(plan.curve(2,0), 1.); c.acquire()
        if not a.streamlined:
            gate(node, 'EXECUTE ARM B GRASP'); c.acquire()
        plan.verify_file()
        g = c.close(a.close_target, a.gripper_speed, a.contact_window)
        print('Observed jaw fraction:', g, '; position only, NOT verified gripping force. Confirm object retention and stable jaw after session stop.', flush=True)
        c.set_start(plan.curve(2,0), g)
        if not a.streamlined:
            c.acquire()
        gate(node, '' if a.streamlined else 'EXECUTE ARM B LIFT')
        c.acquire(); plan.verify_file()
        c.move(lambda t: plan.curve(2,t), plan.duration(2))
        print('Lift completed. No automatic release or return.', flush=True)
    except KeyboardInterrupt:
        print('Interrupted. No further stages commanded; inspect robot.', flush=True)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
