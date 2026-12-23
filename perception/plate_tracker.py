#!/usr/bin/env python3
"""Live tracker for the cover ("plate") held in a person's hand, for tasks.handover. Read only: no robot commands.

Which object is the plate: SAM3 (/grasp/object_cloud, ~1 Hz, the same node as the table pick).
Where it is now:           the wrist camera cloud, up to --rate Hz. Each frame: plane of the face, then the
                           D outline fitted to the face's 2D outline with the held end left out, then the free
                           tip pins the position along the length (perception/plate_geometry.py).
Which end the hand holds:  points just outside the outline / on the face near an end (majority of 7 frames).
Still:                     how long the pose stayed within --still-mm / --still-deg (10 mm / 8 deg) of its median over
                           the last second (T_avg); 1 frame in 10 may be outside.

Publishes
  /handover/plate         std_msgs/String JSON {stamp, T (16, world from plate), T_avg (median, 1 s), fit,
                          still_s, hand, counts, source, lost, ...}. tasks.handover follows this.
  /handover/plate_pose    PoseStamped (world) and /handover/plate_marker (D outline) for RViz.

  python3 -u -m perception.plate_tracker                    # "plate tracker" terminal (arm B camera + SAM3)
  (--camera arm_a: arm A's camera, started from arm B's tracker; not used by tasks.handover now)
"""
import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker

from perception import jaw_centre, plate_geometry as pg

WORLD = 'world'
TOOL = 'arm_b_tool0'
TCP_Z = .1422  # arm_b_tcp in the tool0 frame (urdf/cell_robotiq.urdf: straight ahead, not turned)
VERSION = 7  # 7: finds the plate when only its rim is seen; 6: says where SAM3 sees it; 5: no walking centre; 4: jaw lanes, knows where it sees the middle of the jaw (tasks.handover refuses an older tracker)
RAW = '/arm_b_wrist_camera/zed_node/point_cloud/cloud_registered'


def xyz_of(msg, max_points=300_000):
    """XYZ (N,3) float64 of a PointCloud2 (any layout with float32 x/y/z), subsampled to about max_points."""
    off = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.row_step)[:, :msg.width * msg.point_step]
    rec = np.ascontiguousarray(raw).view(np.dtype({'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3,
                                                   'offsets': [off['x'], off['y'], off['z']],
                                                   'itemsize': msg.point_step})).reshape(msg.height, msg.width)
    s = int(np.ceil(np.sqrt(rec.size / max_points))) if rec.size > max_points else 1
    rec = rec[::s, ::s].reshape(-1)
    P = np.column_stack([rec['x'], rec['y'], rec['z']]).astype(np.float64)
    return P[np.all(np.isfinite(P), axis=1)]


def own_gripper(Q, jaw_off=0.):
    """Which points (tool0 frame) are the open gripper itself? The wrist camera sees its two fingers: on the way in they
    looked like a hand beside the plate. jaw_off: where it sees the middle of the jaw (perception.jaw_centre)."""
    x, y, z = np.abs(Q[:, 0] - jaw_off), np.abs(Q[:, 1]), Q[:, 2] - TCP_Z
    fingers = (x > .0395) & (x < .085) & (y < .020) & (z < .024)  # open: inner sides 42.5 mm out, tips 18.75 mm past the TCP
    return fingers | ((x < .09) & (y < .05) & (z < -.05))


def T_of(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    return pg.make_T(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array([t.x, t.y, t.z]))


class PlateTracker(Node):
    def __init__(self, a):
        super().__init__(a.name)
        self.a = a
        # tf in its own node + thread (as in tasks.handover): in this node's own callbacks a transform that is a few ms late
        # never came, the wait ran out (0.1 s per frame) and the newest one was used
        self.buf = Buffer(cache_time=Duration(seconds=20.))
        self.tf_node = Node(a.name + '_tf')
        self.tfl = TransformListener(self.buf, self.tf_node, spin_thread=True)
        self.T_tool = {}          # tool0 <- camera frame (fixed), by frame name
        self.jaw_x, self.jaw_read = 0., 0.
        _, self.poly, tpl = pg.plate_model(3.0)
        self.outline = pg.outline_points(self.poly)
        self.T = None             # world <- plate
        self.t_pose = None        # stamp (s) of self.T
        self.vel = np.zeros(3)
        self.hist = collections.deque(maxlen=200)
        self.raws = collections.deque(maxlen=int(np.ceil(1.6 * a.rate)))
        self.sides = collections.deque(maxlen=7)
        self.lanes = collections.deque(maxlen=5)  # points where the gripper's fingers would go (pg.jaw_lanes)
        self.side = '?'
        self.last_ok = 0.0        # wall time of the last good update
        self.last_any = 0.0       # wall time of the last good OR coarse update
        self.last_raw = 0.0
        self.sam3_miss, self.sam3_seen, self.kept = 0, 0.0, 0
        self.sight, self.sight_t = None, 0.0
        self.kept_at, self.kept_same = np.full(3, 9.), 0
        self.d_checked, self.d_margin = False, 0.0  # D direction (+x = round end) checked against the free end
        self.last_reason, self.last_lost_pub = '', 0.0
        self.pub = self.create_publisher(String, a.out_topic, 10)
        self.pose_pub = self.create_publisher(PoseStamped, a.out_topic + '_pose', 10)
        self.marker_pub = self.create_publisher(Marker, a.out_topic + '_marker', 10)
        if a.sam3_topic != 'none':
            self.create_subscription(PointCloud2, a.sam3_topic, self.on_sam3, 2)
        if a.seed_topic:  # start from another tracker's pose (arm A's camera has no SAM3 of its own)
            self.create_subscription(String, a.seed_topic, self.on_seed, 10)
        self.create_subscription(PointCloud2, a.raw_topic, self.on_raw, qos_profile_sensor_data)
        self.create_timer(0.5, self.watchdog)
        self.get_logger().info(f'plate tracker: SAM3 {a.sam3_topic}, seed {a.seed_topic or "-"} + {a.raw_topic} '
                               f'at <= {a.rate:g} Hz -> {a.out_topic}')

    def on_seed(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        if d.get('lost') or self.T is not None or 'T' not in d:
            return
        self.sam3_seen = time.time()  # the seeding tracker vouches for the plate (it has SAM3)
        self.reset(np.array(d['T']).reshape(4, 4), d['stamp'], f"seeded from {self.a.seed_topic}")
        if d.get('hand') in ('+x', '-x'):
            self.sides.extend([d['hand']] * 4)
            self.side = d['hand']
            self.d_checked = bool(d.get('d_checked'))

    # ------------------------------------------------------------------ helpers
    def lookup(self, frame, stamp):
        try:
            return T_of(self.buf.lookup_transform(WORLD, frame, Time.from_msg(stamp), timeout=Duration(seconds=0.1)))
        except Exception as e:
            # the cloud is a few ms newer than the newest joint/TF data: use the newest transform (slow arm)
            if 'future' not in str(e):
                raise
            return T_of(self.buf.lookup_transform(WORLD, frame, Time(), timeout=Duration(seconds=0.1)))

    def tool_from(self, frame):
        """tool0 <- a wrist camera frame (does not change), or None while tf does not know it."""
        if self.a.camera != 'arm_b':
            return None
        if frame not in self.T_tool:
            try:
                self.T_tool[frame] = T_of(self.buf.lookup_transform(TOOL, frame, Time(), timeout=Duration(seconds=0.1)))
            except Exception as e:
                self.get_logger().warn(f'no {TOOL} <- {frame} ({e}): cannot tell the gripper from a hand')
                return None
        return self.T_tool[frame]

    def jaw_off(self):
        """Where the camera sees the middle of the jaw. tasks.handover measures it while this runs: look every 2 s."""
        if abs(time.time() - self.jaw_read) > 2.:
            self.jaw_x, self.jaw_read = jaw_centre.read()[0], time.time()
        return self.jaw_x

    def ahead(self, P, msg, T_wc):
        """The points (world) the gripper's fingers still have to pass: behind the fingertips it is the fingers themselves."""
        T_tool = self.tool_from(msg.header.frame_id)
        if T_tool is None:
            return P
        z = (T_tool @ np.linalg.inv(T_wc))[2]
        return P[P @ z[:3] + z[3] > TCP_Z + pg.TIP_PAST_TCP + .004]

    def pose_at(self, t):
        """Tracked pose nearest to time t (s), or None."""
        if not self.hist:
            return None
        best = min(self.hist, key=lambda h: abs(h[0] - t))
        return best[1] if abs(best[0] - t) < 0.3 else None

    def reset(self, T, t, why):
        self.T, self.t_pose, self.vel = T, t, np.zeros(3)
        # a fresh SAM3 pose counts as a good fix: the next weak outline fit gets the usual --lost-s / --coarse-s
        # grace instead of being dropped at once (it was: re-acquired, lost 0.1 s later, every second)
        self.last_ok = self.last_any = time.time()
        self.d_checked, self.d_margin = False, 0.0
        self.hist.clear()
        self.sides.clear()
        self.lanes.clear()
        self.side = '?'
        self.get_logger().info(f'plate (re)acquired from SAM3: {why}')

    def lose(self, why):
        if self.T is not None:
            self.get_logger().warn(f'plate lost: {why}')
        self.T, self.t_pose = None, None
        self.hist.clear()
        self.sides.clear()
        self.lanes.clear()
        self.side = '?'
        self.last_reason = why

    # ------------------------------------------------------------------ SAM3: which object is the plate
    def on_sam3(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if msg.width < 150:
            self.sam3_miss += 1
            if self.T is not None and self.sam3_miss >= self.a.sam3_misses:
                self.lose(f'SAM3 has not seen the cover for {self.sam3_miss} frames')
            return
        try:
            T_wc = self.lookup(msg.header.frame_id, msg.header.stamp)
        except Exception as e:
            self.last_reason = f'tf: {e}'
            return
        P = xyz_of(msg) @ T_wc[:3, :3].T + T_wc[:3, 3]
        guesses = pg.plate_guesses(P, T_wc[:3, 3], self.poly)
        if isinstance(guesses, str):
            self.sam3_miss += 1
            self.last_reason = 'SAM3 points: ' + guesses
            c = np.median(P, axis=0)  # far away or with part of the hand in it: good enough to bring the camera closer
            if self.held_there(c, T_wc) is None and c[2] > self.a.table_z + self.a.min_height and \
                    np.max(np.ptp(np.percentile(P, [10, 90], axis=0), axis=0)) < .14:
                self.sight, self.sight_t = c, time.time()
                self.keep(P, T_wc, stamp)
            return
        self.sam3_miss, self.sam3_seen = 0, time.time()
        face = float(np.median([T[2, 3] for T, _ in guesses]))
        if face < self.a.table_z + self.a.min_height:
            self.last_reason = f'cover lies on the table (face {face * 1000:.0f} mm): not a handover'
            if self.T is not None:
                self.lose(self.last_reason)
            return
        c = np.mean([T[:3, 3] for T, _ in guesses], axis=0)
        why = self.held_there(c, T_wc)
        if why:
            self.last_reason = why
            return
        self.sight, self.sight_t = c, time.time()  # a real detection, even if the outline does not fit
        self.keep(P, T_wc, stamp)
        # Does the track still sit on what SAM3 sees? Compared by the points themselves: fingers over one end make
        # SAM3's own idea of the long axis jump by 90 deg, which used to restart the track (and 'still') every second.
        then = self.pose_at(stamp) if self.T is not None else None
        if self.T is not None and (then is None or pg.on_plate(P, then, self.poly) > 0.7):
            return
        # (re)find it: SAM3 says which object and where its straight sides are; the camera cloud taken at the same
        # moment says which way round it is and at which end the hand holds it
        T, side, q = self.find(guesses, stamp)
        if T is None:
            self.last_reason = f'SAM3 sees the cover; {side}'
            return
        if self.T is None:
            why = f"{len(P)} points, held at {side}, outline fit {q['fit']:.2f}"
        else:
            why = f'tracker was off what SAM3 sees ({pg.on_plate(P, then, self.poly):.0%} of it on the plate)'
        self.reset(T, stamp, why)
        if side in ('+x', '-x'):
            self.sides.extend([side] * 4)
            self.side = side
        for m in [m for m in self.raws if self.stamp_of(m) > stamp + 0.05]:  # catch up to now
            if self.T is None:
                break
            self.update(m, time.time())

    def held_there(self, c, T_wc):
        """None if a person can hold the plate at c (world), else what is wrong with that."""
        far = float(np.linalg.norm(c - T_wc[:3, 3]))
        x0, x1, y0, y1 = self.a.area
        if self.a.camera != 'arm_b' or (far < self.a.max_dist and x0 < c[0] < x1 and y0 < c[1] < y1 and c[2] < self.a.max_z):
            return None
        return f'SAM3 sees something at x {c[0] * 1000:.0f} y {c[1] * 1000:.0f} z {c[2] * 1000:.0f} mm, {far * 100:.0f} cm away: ' \
               'not where you hold it'

    @staticmethod
    def stamp_of(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def keep(self, P, T_wc, stamp):
        """Record what the cameras really see of a held plate, to work on the outline fit offline."""
        if self.a.record <= 0 or not self.raws:
            return
        # held still in the gripper it filled all the places with one and the same picture (12/22): at most 5 of each
        c = np.median(P, axis=0)
        tool = self.tool_from(self.raws[-1].header.frame_id)
        if tool is not None:
            at = (tool @ np.linalg.inv(T_wc) @ np.r_[c, 1.])[:3]
            if np.linalg.norm(at - self.kept_at) < .004:
                self.kept_same += 1
                if self.kept_same > 5:
                    return
            else:
                self.kept_at, self.kept_same = at, 0
        try:
            d = Path(__file__).resolve().parents[1] / 'handover_runs' / 'plate_views'
            d.mkdir(parents=True, exist_ok=True)
            m = min(self.raws, key=lambda x: abs(self.stamp_of(x) - stamp))
            T = self.lookup(m.header.frame_id, m.header.stamp)
            Q = xyz_of(m) @ T[:3, :3].T + T[:3, 3]
            Q = Q[np.linalg.norm(Q - np.median(P, axis=0), axis=1) < .2]
            tool = self.tool_from(m.header.frame_id)
            np.savez_compressed(d / f'{self.kept % self.a.record:04d}.npz', cloud=Q.astype(np.float32), sam3=P.astype(np.float32),
                                T_wc=T, T_wc_sam3=T_wc, T_tool=np.zeros((4, 4)) if tool is None else tool,
                                stamp=[stamp, self.stamp_of(m)], tracked=np.zeros((4, 4)) if self.T is None else self.T,
                                reason=str(self.last_reason), side=self.side)
            self.kept += 1
        except Exception as e:  # only a recording
            self.get_logger().warn(f'plate view not recorded: {e}')
            self.a.record = 0

    def find(self, guesses, stamp):
        """The guess that fits the wrist cloud closest in time to SAM3's picture. (T, side, quality) or (None, why, 0)."""
        if not self.raws:
            return None, 'no wrist camera cloud yet', 0
        msg = min(self.raws, key=lambda m: abs(self.stamp_of(m) - stamp))
        try:
            T_wc = self.lookup(msg.header.frame_id, msg.header.stamp)
        except Exception as e:
            return None, f'tf: {e}', 0
        c = np.mean([T[:3, 3] for T, _ in guesses], axis=0)
        P = self.near(msg, T_wc, c)
        return pg.locate(guesses, P, self.poly, self.outline) if len(P) >= 80 else (None, 'nothing there now', 0)

    def near(self, msg, T_wc, c):
        """Camera points within --gate-m of c, without the gripper itself, in world, one per 2.5 mm."""
        c_cam = np.linalg.inv(T_wc) @ np.r_[c, 1.0]
        P = xyz_of(msg)
        P = P[np.sum((P - c_cam[:3]) ** 2, axis=1) < self.a.gate_m ** 2]
        T_tool = self.tool_from(msg.header.frame_id)
        if T_tool is not None:
            P = P[~own_gripper(P @ T_tool[:3, :3].T + T_tool[:3, 3], self.jaw_off())]
        return pg.voxel(P @ T_wc[:3, :3].T + T_wc[:3, 3], 0.0025)

    # ------------------------------------------------------------------ wrist cloud: where it is now
    def on_raw(self, msg):
        now = time.time()
        if now - self.last_raw < 0.9 / self.a.rate:
            return
        self.last_raw = now
        self.raws.append(msg)  # the last ~1.5 s, for find()
        if self.T is not None:
            self.update(msg, now)

    def update(self, msg, now):
        stamp = self.stamp_of(msg)
        try:
            T_wc = self.lookup(msg.header.frame_id, msg.header.stamp)
        except Exception as e:
            self.last_reason = f'tf: {e}'
            return
        dt = float(np.clip(stamp - self.t_pose, 0.0, 0.5))
        T_pred = self.T.copy()
        T_pred[:3, 3] += np.clip(self.vel * dt, -0.05, 0.05)
        P = self.near(msg, T_wc, T_pred[:3, 3])
        T_new, q = (None, f'{len(P)} points around the plate') if len(P) < 80 else \
            pg.track(P, T_pred, self.side, self.poly, self.outline)
        if T_new is not None and not isinstance(q, dict):  # never crash the tracker on a bad quality value
            T_new, q = None, str(q)
        if T_new is not None and q['fit'] < self.a.min_fit:
            T_new, q = None, f"outline fit {q['fit']:.2f} < {self.a.min_fit}"
        if T_new is not None:
            jump = np.linalg.norm(T_new[:3, 3] - T_pred[:3, 3])
            if jump > 0.04:
                T_new, q = None, f'jump {jump * 1000:.0f} mm'
        if T_new is None:
            self.last_reason = q
            if self.coarse(P, T_pred, T_wc, stamp, now, q, msg.header.stamp):
                return
            if now - self.last_ok > self.a.lost_s:
                self.lose(q)
            return
        if not self.d_checked and self.side in ('+x', '-x'):
            # which end is round: fit the D both ways round with the held end left out; the free end decides
            flip = np.diag([-1., -1., 1., 1.])
            other = '-x' if self.side == '+x' else '+x'  # the hand is at the other end of the turned frame
            T_f, q_f = pg.track(P, T_new @ flip, other, self.poly, self.outline)
            if T_f is not None:
                self.d_margin = q['fit'] - q_f['fit']
                if self.d_margin < -0.08:
                    T_new, q = T_f, q_f
                    self.sides = collections.deque([other] * len(self.sides), maxlen=7)
                    self.side = other
                    self.get_logger().info(f'D turned round: the round end is the other way ({-self.d_margin:.2f} better fit)')
                self.d_checked = True
        side, counts = pg.hand_side(P, T_new, self.poly)
        self.lanes.append(pg.jaw_lanes(self.ahead(P, msg, T_wc), T_new, self.poly))
        self.sides.append(side)
        votes = collections.Counter(self.sides).most_common(1)[0]
        # once it is known at which end the hand is, 'cannot tell' does not change that: with the gripper around the plate
        # the hand is hidden, and an outline fit that does not know about the hand slides 12-20 mm along the plate
        if votes[1] >= 4 and (votes[0] in ('+x', '-x', 'side') or self.side not in ('+x', '-x')):
            self.side = votes[0]
        if self.t_pose is not None and stamp > self.t_pose:
            v = (T_new[:3, 3] - self.T[:3, 3]) / max(stamp - self.t_pose, 1e-3)
            self.vel = 0.5 * self.vel + 0.5 * v
        self.T, self.t_pose, self.last_ok, self.last_any = T_new, stamp, now, now
        self.hist.append((stamp, T_new))
        still, T_avg, n_avg = pg.steady(list(self.hist), self.a.still_mm / 1000, np.radians(self.a.still_deg))
        n = T_new[:3, 2]
        out = {'v': VERSION, 'stamp': stamp, 'T': np.round(T_new, 5).reshape(-1).tolist(),
               'T_avg': np.round(T_avg, 5).reshape(-1).tolist(), 'n_avg': n_avg, 'fit': round(q['fit'], 3),
               'rmse_mm': round(q['rmse_mm'], 2), 'still_s': round(still, 2), 'hand': self.side,
               'hand_now': side, 'counts': counts, 'lanes': np.median(self.lanes, axis=0).astype(int).tolist(), 'speed_mm_s': round(float(np.linalg.norm(self.vel)) * 1000, 1),
               'tilt_deg': round(float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), 1),
               'cam_dist_m': round(float(np.linalg.norm(T_wc[:3, 3] - T_new[:3, 3])), 3),
               'sam3_age_s': round(now - self.sam3_seen, 1), 'd_checked': self.d_checked,
               'd_margin': round(abs(self.d_margin), 3), 'source': 'track', 'lost': False}
        self.pub.publish(String(data=json.dumps(out)))
        self.publish_rviz(T_new, msg.header.stamp)

    def coarse(self, P, T_pred, T_wc, stamp, now, why, ros_stamp):
        """The D outline did not fit (plate edge-on, turning fast, partly hidden) but the plate's points are still
        where it was predicted: publish only their centre, orientation kept, marked source 'coarse', for at most
        --coarse-s after the last good fit. Enough for arm B's camera to stay locked on; tasks.handover never
        grasps on a coarse pose. SAM3 (~1 Hz) still resets the track if it disagrees. True if published."""
        if self.a.coarse_s <= 0 or now - self.last_ok > self.a.coarse_s:
            return False
        C = P[np.linalg.norm(P - T_pred[:3, 3], axis=1) < self.a.coarse_r]
        if len(C) < 40:
            return False
        c = np.median(C, axis=0)
        if np.linalg.norm(c - T_pred[:3, 3]) > 0.05:
            return False
        T = self.T.copy()
        T[:3, 3] = c
        if self.t_pose is not None and stamp > self.t_pose:
            v = (c - self.T[:3, 3]) / max(stamp - self.t_pose, 1e-3)
            self.vel = 0.5 * self.vel + 0.5 * v
        self.T, self.t_pose, self.last_any = T, stamp, now
        n = T[:3, 2]
        out = {'v': VERSION, 'stamp': stamp, 'T': np.round(T, 5).reshape(-1).tolist(), 'fit': 0.0, 'rmse_mm': 0.0, 'still_s': 0.0,
               'hand': self.side, 'hand_now': '?', 'counts': {}, 'speed_mm_s': round(float(np.linalg.norm(self.vel)) * 1000, 1),
               'tilt_deg': round(float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), 1),
               'cam_dist_m': round(float(np.linalg.norm(T_wc[:3, 3] - c)), 3),
               'sam3_age_s': round(now - self.sam3_seen, 1), 'd_checked': self.d_checked,
               'd_margin': round(abs(self.d_margin), 3), 'source': 'coarse', 'why': str(why), 'lost': False}
        self.pub.publish(String(data=json.dumps(out)))
        self.publish_rviz(T, ros_stamp)
        return True

    def publish_rviz(self, T, stamp):
        ps = PoseStamped()
        ps.header.frame_id, ps.header.stamp = WORLD, stamp
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in T[:3, 3])
        qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = qx, qy, qz, qw
        self.pose_pub.publish(ps)
        m = Marker()
        m.header = ps.header
        m.ns, m.id, m.type, m.action = 'plate', 0, Marker.LINE_STRIP, Marker.ADD
        m.pose = ps.pose
        m.scale.x = 0.003
        m.color.r, m.color.g, m.color.b, m.color.a = (0.1, 0.9, 0.2, 1.0) if self.side in ('+x', '-x') else \
            (1.0, 0.7, 0.1, 1.0)
        m.points = [Point(x=float(x), y=float(y), z=0.0) for x, y in np.vstack([self.poly, self.poly[:1]])]
        m.lifetime = Duration(seconds=1.0).to_msg()
        self.marker_pub.publish(m)

    def watchdog(self):
        now = time.time()
        if self.T is not None and now - self.last_any > self.a.lost_s and (now - self.sam3_seen > self.a.lost_s
                                                                           or self.a.sam3_topic == 'none'):
            self.lose(self.last_reason or 'no update')
        if self.T is None and now - self.last_lost_pub > 0.5:
            self.last_lost_pub = now
            self.pub.publish(String(data=json.dumps({'v': VERSION, 'stamp': now, 'lost': True, 'reason': self.last_reason, **(
                {'sight': np.round(self.sight, 4).tolist()} if now - self.sight_t < 1.6 else {}),
                                                     'sam3_age_s': round(now - self.sam3_seen, 1)})))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camera', choices=['arm_b', 'arm_a'], default='arm_b',
                   help="arm_a: arm A's wrist camera, started from arm B's tracker (no SAM3), publishes /handover/plate_a")
    p.add_argument('--rate', type=float, default=10., help='max tracking updates per second')
    p.add_argument('--sam3-topic', default='/grasp/object_cloud')
    p.add_argument('--raw-topic', default=None)
    p.add_argument('--out-topic', default=None)
    p.add_argument('--seed-topic', default=None)
    p.add_argument('--gate-m', type=float, default=0.12, help='only camera points this close to the predicted plate')
    p.add_argument('--min-fit', type=float, default=0.55, help='share of the outline that must match')
    p.add_argument('--lost-s', type=float, default=1.0, help='no good update this long = lost (SAM3 re-acquires)')
    p.add_argument('--coarse-s', type=float, default=0.,
                   help='outline fit fails: keep publishing the centre of the points there (source coarse) this '
                        'long after the last good fit; 0 = off (on the robot that centre walked off along the arm '
                        'that held the plate, and arm B after it)')
    p.add_argument('--max-dist', type=float, default=.75, help='SAM3 detections further from the camera are ignored (m)')
    p.add_argument('--max-z', type=float, default=.58, help='... or higher than this (m, world)')
    p.add_argument('--area', type=float, nargs=4, default=[.2, 1.25, -.1, .95], metavar=('X0', 'X1', 'Y0', 'Y1'),
                   help='... and outside this area (m, world)')
    p.add_argument('--record', type=int, default=150, help='keep the last N SAM3 + camera pictures of the plate in '
                   'handover_runs/plate_views (0 = none)')
    p.add_argument('--coarse-r', type=float, default=0.07, help='coarse: points this close to the predicted centre (m)')
    p.add_argument('--sam3-misses', type=int, default=6, help='SAM3 frames without the cover before lost')
    p.add_argument('--still-mm', type=float, default=10., help='a hand is never quite still: within this of the '
                   'median pose of the last second counts as still (was 5 mm from the newest frame)')
    p.add_argument('--still-deg', type=float, default=8.)
    p.add_argument('--table-z', type=float, default=.082)
    p.add_argument('--min-height', type=float, default=.10, help='a face lower than this above the table = on the table')
    a = p.parse_args(argv)
    a.raw_topic = a.raw_topic or RAW.replace('arm_b', a.camera)
    a.out_topic = a.out_topic or ('/handover/plate' if a.camera == 'arm_b' else '/handover/plate_a')
    if a.camera == 'arm_a':
        a.seed_topic = a.seed_topic or '/handover/plate'
        a.sam3_topic = 'none'  # SAM3 points are arm B's camera; arm A's tracker starts from arm B's tracker
    a.name = 'plate_tracker' if a.camera == 'arm_b' else 'plate_tracker_a'
    return a


def main():
    a = arguments()
    rclpy.init()
    node = PlateTracker(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.tfl.unregister()
            node.tf_node.destroy_node()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
