"""RViz2 preview of a saved trajectory. Publishes markers only.

  python3 -m planning_rrt.preview PLAN.npz
  rviz2 -d planning_rrt/preview.rviz

Topics (visualization_msgs/MarkerArray, frame world):
  /planning_rrt/preview/robot      arm B replayed along the trajectory
  /planning_rrt/preview/obstacles  obstacles and the frozen arm A
  /planning_rrt/preview/path       path of the tool centre point

This node has no publisher on /joint_states, /tf or any arm topic, and it
subscribes to nothing. It only reads the plan file and the URDF.
"""
import argparse
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import Marker, MarkerArray

from motion_planning.frozen_preview import VisualTree

from . import sim
from .planner import load_plan
from .scene import ARM_JOINTS, BASE, JAW, URDF, calibration_frames, pose

TOPIC = '/planning_rrt/preview/'
ARM_COLOUR = (.3, .8, 1., .7)
CARRIED_COLOUR = (.3, 1., .5, .6)
ARM_A_COLOUR = (.6, .6, .6, .6)
MEASURED_COLOUR = (.5, .5, .5, .5)
UNMEASURED_COLOUR = (1., .55, 0., .45)


class Preview(Node):
    """Replays one plan as markers.

    In: Plan, its file digest, playback speed factor (1 = execution speed),
    calibration frames (dict) or None = the live calibration file.
    """

    def __init__(self, plan, digest, speed=1., calib=None):
        super().__init__('planning_rrt_preview')
        self.plan, self.digest, self.speed = plan, digest, speed
        self.curve, self.duration = plan.curve()
        self.tree = VisualTree(str(URDF))
        self.moving = {self.tree.root: False}
        for p, c, j, _, _ in self.tree.joints:
            self.moving[c] = self.moving[p] or j.get('name') in ARM_JOINTS
        self.frozen = self.tree.transforms(plan.state)
        self.calib = calibration_frames() if calib is None else calib
        self.pubs = {k: self.create_publisher(MarkerArray, TOPIC + k, 1)
                     for k in ('robot', 'obstacles', 'path')}
        self.start = time.monotonic()
        self.ticks = 0
        self.create_timer(.1, self.tick)

    def marker(self, ns, i, kind, T, scale, colour):
        """In: namespace, id, Marker type, 4x4 world pose, scale (3),
        colour (r, g, b, a). Out: a filled Marker in frame world."""
        m = Marker()
        m.header.frame_id = 'world'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, i, kind, Marker.ADD
        m.pose.position = Point(x=float(T[0, 3]), y=float(T[1, 3]),
                                z=float(T[2, 3]))
        quat = Rotation.from_matrix(T[:3, :3]).as_quat()
        o = m.pose.orientation
        o.x, o.y, o.z, o.w = map(float, quat)
        m.scale.x, m.scale.y, m.scale.z = map(float, scale)
        m.color.r, m.color.g, m.color.b, m.color.a = map(float, colour)
        return m

    def link_markers(self, ns, frames, want_moving, colour):
        """In: namespace, link transforms, which links (moving or not),
        colour. Out: one marker per URDF visual shape of those links."""
        out = []
        for k, (link, T, g) in enumerate(self.tree.visuals):
            if self.moving[link] != want_moving:
                continue
            if not want_moving and not link.startswith(('arm_a', 'lrq_')):
                continue
            if g.tag == 'mesh':
                scale = np.fromstring(g.get('scale', '1 1 1'), sep=' ')
                m = self.marker(ns, k, Marker.MESH_RESOURCE,
                                frames[link] @ T, scale, colour)
                m.mesh_resource = g.get('filename')
                m.mesh_use_embedded_materials = False
            else:
                size = np.fromstring(g.get('size'), sep=' ')
                m = self.marker(ns, k, Marker.CUBE, frames[link] @ T,
                                size, colour)
            out.append(m)
        return out

    def shape_marker(self, ns, i, o, W, colour):
        """In: namespace, id, obstacle dict, 4x4 world pose, colour.
        Out: a cube, sphere or point-list marker for the obstacle."""
        if o['type'] == 'box':
            return self.marker(ns, i, Marker.CUBE, W, o['size'], colour)
        if o['type'] == 'sphere':
            return self.marker(ns, i, Marker.SPHERE, W,
                               [2 * o['radius']] * 3, colour)
        size = 2 * float(o.get('radius', .01))
        m = self.marker(ns, i, Marker.POINTS, W, [size, size, size], colour)
        pts = np.asarray(o['points'], float).reshape(-1, 3)
        m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                    for p in pts]
        return m

    def obstacle_markers(self, frames, carried):
        """In: link transforms, True for shapes carried by arm B or False
        for fixed ones. Out: markers; UNMEASURED shapes are orange."""
        out = []
        for i, o in enumerate(self.plan.obstacles):
            frame = o.get('frame', 'world')
            is_carried = self.moving.get(frame, False)
            if is_carried != carried:
                continue
            base = frames[frame] if frame in frames else self.calib[frame]
            W = base @ pose(o.get('xyz', (0, 0, 0)),
                            o.get('rpy_deg', (0, 0, 0)))
            if o.get('UNMEASURED'):
                colour = UNMEASURED_COLOUR
            else:
                colour = CARRIED_COLOUR if carried else MEASURED_COLOUR
            ns = 'carried' if carried else 'obstacles'
            out.append(self.shape_marker(ns, i, o, W, colour))
        return out

    def path_markers(self):
        """Out: tool centre point path as a line, waypoints as spheres."""
        W = self.frozen[BASE]
        line = self.marker('tcp_path', 0, Marker.LINE_STRIP, np.eye(4),
                           [.004, 0, 0], (1., 1., 0., 1.))
        for T in self.plan.tcp[::5]:
            p = (W @ T)[:3, 3]
            line.points.append(Point(x=float(p[0]), y=float(p[1]),
                                     z=float(p[2])))
        out = [line]
        ends = np.r_[0, np.cumsum(self.plan.durations)]
        for k, t in enumerate(ends):
            i = int(np.argmin(np.abs(self.plan.time - t)))
            out.append(self.marker('waypoints', k, Marker.SPHERE,
                                   W @ self.plan.tcp[i], [.02] * 3,
                                   (1., .2, .2, 1.)))
        return out

    def tick(self):
        """Timer: publish the moving arm; every second also the fixed
        markers, so an RViz started later still receives them."""
        loop = self.duration / self.speed + 1.5
        t = min(((time.monotonic() - self.start) % loop) * self.speed,
                self.duration)
        q = self.curve(t)
        state = dict(self.plan.state)
        state.update(zip(ARM_JOINTS, q))
        state[JAW] = self.plan.jaws[0]
        frames = self.tree.transforms(state)
        robot = self.link_markers('arm_b', frames, True, ARM_COLOUR)
        robot += self.obstacle_markers(frames, True)
        tip = frames['arm_b_tcp'].copy()
        tip[:3, :3] = np.eye(3)
        tip[2, 3] += .15
        label = self.marker('label', 0, Marker.TEXT_VIEW_FACING, tip,
                            [0, 0, .03], (1., 1., 1., 1.))
        label.text = (f'PREVIEW ONLY  {t:.1f} / {self.duration:.1f} s\n'
                      f'{self.digest[:12]}')
        if self.plan.unmeasured:
            label.text += '\nUNMEASURED OBSTACLES'
        if self.plan.sim:
            label.text += f"\nSIM {self.plan.sim['name']}"
        self.pubs['robot'].publish(MarkerArray(markers=robot + [label]))
        if self.ticks % 10 == 0:
            fixed = self.link_markers('arm_a', self.frozen, False,
                                      ARM_A_COLOUR)
            fixed += self.obstacle_markers(self.frozen, False)
            self.pubs['obstacles'].publish(MarkerArray(markers=fixed))
            self.pubs['path'].publish(
                MarkerArray(markers=self.path_markers()))
        self.ticks += 1


def main():
    """Loads the plan, prints a summary, replays it until Ctrl-C."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('plan')
    p.add_argument('--speed', type=float, default=1.,
                   help='playback speed, 1 = the real execution speed')
    p.add_argument('--sim', help='snapshot folder the plan was made from')
    a = p.parse_args()
    plan, digest = load_plan(a.plan)
    calib = None
    if plan.sim and not a.sim:
        raise SystemExit(f'SIM plan ({plan.sim}): give --sim DIR')
    if a.sim:
        f = sim.files(a.sim)
        pose = plan.sim['engine_pose'] if plan.sim else None
        calib = sim.move_engine(
            calibration_frames(f['camera_calibration.yaml']), pose)
    rclpy.init()
    node = Preview(plan, digest, a.speed, calib)
    print(f'previewing {a.plan} ({node.duration:.1f} s at execution speed)')
    print('topics: ' + ', '.join(TOPIC + k for k in node.pubs))
    print('markers only; nothing is sent to the robot. Ctrl-C to stop.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
