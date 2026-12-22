"""Arm B takes the cover ("plate") out of your hand and places it on the engine, while arm A works over the
engine at the same time. If the cover lies on the table instead, arm B picks it from there (tasks.pick_and_place)
while arm A takes the seat picture.

  0. checks: cameras, SAM3, plate tracker, place planner running; jaw open
  1. overview: engine found. Cover ON the table -> table pick (below). Cover not on the table -> handover:
  2. search: Chaewon's point clouds, one snapshot of all three cameras (her scout_map capture, arms still), each
     view minus the robot at its own joint state, minus her scanned environment (scouting/*/processed) and the
     engine -> clusters (her DBSCAN) = your arm; a flat ~98 x 74 mm patch at its tip = the plate. (Her taught
     4-pose scan as a second try with --scout-session.) Arm B points its wrist camera there (Enter); SAM3 +
     perception.plate_tracker confirm it is the cover and that it is held.
  3. ARM A FIRST, ALONE: camera above the engine, seat picture (the match runs in the background); it waits there.
     Then ARM B ALONE follows the plate at --standoff (18 cm, Enter starts, Enter stops); arm A does not move
     while arm B follows. Arm B may not enter the engine zone (--zone-r 30 cm) while arm A is there.
     A hand is never quite still: the plate counts as still within 10 mm / 8 deg of its average (plate_tracker
     --still-mm / --still-deg). After 0.5 s arm B stops too and holds until the plate really moves (--lock-mm).
  4. plate still 2 s, held by one END -> arm B approaches to 6 cm (a move > 15 mm -> back to following), straight
     in, close. The grab may be rough: where the plate sits in the gripper is measured next, not assumed
  5. "let go", then Enter -> first grip estimate (arm B's camera), back out 8 cm
  6. Enter -> arm B brings the plate to the edge of the engine zone, bottom face towards arm A; arm A turns its
     camera from the seat to the plate (--engine-view-dist 38 cm) and fits the D outline again and again until 3
     measurements agree: centre, round end, depth, tilt. Fails -> overview camera. The place planner puts THAT centre
     over the seat's centre and levels the plate; the offset is printed and published on /handover/grip_error.
     Tilted > 10 deg or > 30 mm from the wrist estimate -> not placed.
  7. Enter -> BOTH ARMS: arm A leaves the engine while arm B carries the plate in (arm B starts as late as needed to
     stay clear; waits for the seat match), lowers, opens
  8. BOTH ARMS: arm B backs away while arm A comes back above the seat for a picture of the placed plate

  Table pick: BOTH ARMS: arm B's camera above the cover, arm A's above the seat; arm A captures the seat and parks;
  when the match is done, tasks.pick_and_place --no-look picks and places with arm B (needs the grasp transformer).

How to hold it: TOP face towards the robot, roughly flat (< 50 deg tilt), by one END (fingers on the last 2-3 cm),
at least 10 cm above the table, away from the engine. Keep still when it comes in.
Needs running: cameras, model, publish_calib, SAM3, perception.plate_tracker, place_planner run --check
(+ grasp transformer for a table pick). Arm A always works too (seat picture, grip check).
Two arms at once: one controller streams both (control/two_arms.py DualController); every joint move is timed so
the arms' collision boxes stay --arm-gap (5 cm) apart, checked again live every ~40 ms (both stop if not).
Every arm part is also kept --frame-margin (3 cm) below the overhead frame beams (URDF boxes).
NOT checked against the table, engine or a person. Hold the E-stop.

  python -u -m tasks.handover                     # read only: checks, search, plans; no motion
  python -u -m tasks.handover --table-scan        # preview wrist survey from HOME, no hand fallback
  python -u -m tasks.handover --execute
  python -u -m tasks.handover --execute --hand                    # cover in your hand: ignore marks on the table
  python -u -m tasks.handover --execute --look-at 900 800 450     # skip the search: look there (world mm)
  python -u -m tasks.handover --execute --hand --streamlined --max-wrist-z 0.92
      # like tasks.full_grasp --streamlined: one Enter, then search/follow/approach/close without another;
      # jaw defaults are Chaewon's measured --close-target 0.82 --contact-window 0.83 0.90 --gripper-speed 0.1.
      # Plate held too high: arm B still follows (up to --follow-drop below), but only grasps once it is lower.
"""
import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from control.follow_controller import FollowController
from control.two_arms import ArmBoxes, DualController, arm_a_controller, set_state
from motion_planning.motion_limits import MotionLimits
from motion_planning.robot_kinematics import RobotKinematics
from motion_planning.trajectory_planner import TrajectoryPlanner
from perception import plate_geometry as pg
from tasks import hand_retry
from tasks.full_place import PREFIX, gate, pose_to_T, stage_curve
from tasks.pick_and_place import JAW_B, SCENE, chain, open_jaw_now, slowed

sys.path.insert(0, 'calibration')
from place_planner import HANDOVER_PATH, IN_HAND_PATH, urdf_chain  # noqa: E402

CAM_OPT = 'arm_b_wrist_camera_left_camera_frame_optical'
CAM = 'arm_b_wrist_camera_left_camera_frame'          # frame of /grasp/object_cloud
CAM_A_OPT = 'arm_a_wrist_camera_left_camera_frame_optical'
RAW_A = '/arm_a_wrist_camera/zed_node/point_cloud/cloud_registered'
CAL = 'calibration/camera_calibration.yaml'
# the overview's cover top this high above the table or less = lying on the table (seen 16-31 mm on 12/18;
# a hand-held cover is held >= 10 cm up; pick_and_place itself refuses a grasp > 50 mm above the table)
ON_TABLE_MM = 50
NEEDED = (
    ('cameras', '/arm_b_wrist_camera/zed_node/rgb/color/rect/camera_info', CameraInfo, 'restart the cameras terminal'),
    ('SAM3', '/sam3/arm_b/overlay', Image, 'SAM3 terminal: restart sam3_live_grasp.py'),
    ('plate tracker', '/handover/plate', String, 'plate tracker terminal: python3 -u -m perception.plate_tracker'),
    ('place planner', '/place/status', String,
     'place planner terminal: python3 calibration/place_planner.py run --check'),
)


def T_of(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    return pg.make_T(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array([t.x, t.y, t.z]))


def say(text):
    print(text, flush=True)


def run(cmd, title):
    """Run a step as its own program, echo its output; raise if it failed."""
    say(f'\n=== {title}\n$ {" ".join(cmd)}')
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = []
    for line in p.stdout:
        print(line, end='', flush=True)
        out.append(line)
    p.wait()
    text = ''.join(out)
    if (p.returncode != 0 and 'Traceback' not in text and any('capture_view.py' in c for c in cmd)
            and re.search(r'^saved \S+', text, re.M)):
        # the capture is complete once 'saved' is printed; the ZED/ROS teardown after it sometimes aborts
        say(f'  (capture saved; the program then exited with {p.returncode} while shutting down: ignored)')
        return text
    if p.returncode != 0 or 'Traceback' in text:
        raise RuntimeError(f'{title} failed (exit {p.returncode}). Nothing else was done.')
    return text


class Link:
    """ROS side of the task: tracker messages, joint states, the place planner's output, SAM3 clouds."""

    def __init__(self, node):
        self.node = node
        self.msg, self.msg_t, self.seen_t = None, 0.0, 0.0
        self.msg_a, self.msg_a_t = None, 0.0
        self.track = collections.deque(maxlen=10)  # (receive time, T) of the last tracked (not coarse) poses
        self._recent = (None, None)
        self.grip_pub = node.create_publisher(String, '/handover/grip_error', 10)
        self.joints, self.place, self.clouds = {}, {}, None
        self.need_a = False
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, '/handover/plate', self.on_plate, 10)
        node.create_subscription(String, '/handover/plate_a', self.on_plate_a, 10)
        node.create_subscription(String, '/place/status', lambda m: self.place.update(status=(time.time(), m.data)), latched)
        node.create_subscription(PoseArray, '/place/base_waypoints', lambda m: self.place.update(wp=(time.time(), m)), latched)
        node.create_subscription(JointState, '/joint_states', lambda m: self.joints.update(zip(m.name, m.position)),
                                 qos_profile_sensor_data)
        # tf in its own node + thread: no tf callbacks inside the 5 ms streaming loop
        self.tf_node = Node('handover_tf')
        self.buf = Buffer(cache_time=Duration(seconds=30.))
        self.tfl = TransformListener(self.buf, self.tf_node, spin_thread=True)

    def on_plate(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        self.msg, self.msg_t = d, time.monotonic()
        if not d.get('lost'):
            self.seen_t = self.msg_t
            if d.get('source') != 'coarse':
                self.track.append((self.msg_t, np.array(d['T']).reshape(4, 4)))

    def on_plate_a(self, m):
        try:
            self.msg_a, self.msg_a_t = json.loads(m.data), time.monotonic()
        except ValueError:
            pass

    def plate(self, max_age=0.6, cam='b', coarse=False):
        """Latest tracked plate message (dict with T as 4x4) if fresh and not lost, else None.
        cam 'b': arm B's camera (with SAM3), 'a': arm A's camera. coarse=True also returns the tracker's coarse
        poses (centre only, while the outline does not fit): for keeping the camera locked on, never for a grasp."""
        d, t = (self.msg, self.msg_t) if cam == 'b' else (self.msg_a, self.msg_a_t)
        if d is None or d.get('lost') or time.monotonic() - t > max_age:
            return None
        if d.get('source') == 'coarse' and not coarse:
            return None
        d = dict(d)
        d['T'] = np.array(d['T']).reshape(4, 4)
        # median over the last second (a plate tracker from before 12/21 does not send it: single frames then)
        d['T_avg'] = np.array(d['T_avg']).reshape(4, 4) if 'T_avg' in d else d['T']
        return d

    def recent_pose(self, n=3, max_age=.8):
        """Median of the last n tracked poses (~0.3 s): quicker than T_avg, but no single noisy frame. Or None."""
        last = [(t, T) for t, T in self.track if time.monotonic() - t < max_age][-n:]
        if not last:
            return None
        key = tuple(t for t, _ in last)
        if key != self._recent[0]:  # asked at every 5 ms tick: average once per new frame
            self._recent = (key, pg.average_pose([T for _, T in last]))
        return self._recent[1]

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=.02)

    def lookup(self, parent, child, stamp=None):
        t = Time() if stamp is None else Time.from_msg(stamp)
        return T_of(self.buf.lookup_transform(parent, child, t, timeout=Duration(seconds=1.)))

    def start_clouds(self):
        self.clouds = []
        self.cloud_sub = self.node.create_subscription(PointCloud2, '/grasp/object_cloud',
                                                       lambda m: self.clouds.append(m), 5)

    def stop_clouds(self):
        self.node.destroy_subscription(self.cloud_sub)
        out, self.clouds = self.clouds, None
        return out


def preflight(link, wait_s=4.):
    seen = {}
    subs = [link.node.create_subscription(typ, topic, lambda m, w=what: seen.update({w: True}),
                                          qos_profile_sensor_data if typ is not String else 10)
            for what, topic, typ, _ in NEEDED[:2]]
    end = time.monotonic() + wait_s
    while time.monotonic() < end and not ('cameras' in seen and JAW_B in link.joints and link.msg is not None):
        rclpy.spin_once(link.node, timeout_sec=.1)
    problems = []
    for what, topic, typ, fix in NEEDED:
        if link.node.count_publishers(topic) == 0:
            problems.append(f'{what} is NOT running ({topic} has no publisher). Fix: {fix}')
        elif what == 'cameras' and what not in seen:
            problems.append(f'cameras running but no frames for {wait_s:.0f} s. Fix: {NEEDED[0][3]}')
    for s in subs:
        link.node.destroy_subscription(s)
    return problems


def load_background(path):
    """Chaewon's scanned environment (world points) for background removal, or None."""
    if path == 'none':
        return None, 'none'
    if path == 'auto':
        found = sorted(glob.glob('scouting/*/processed/environment.npz') + glob.glob('scouting/*/processed/floor.ply'),
                       key=os.path.getmtime)
        if not found:
            return None, 'none found in scouting/*/processed'
        path = found[-1]
    if path.endswith('.npz'):
        with np.load(path, allow_pickle=False) as f:
            return np.asarray(f['xyz'], float), path
    with open(path) as f:
        n = 0
        for line in f:
            n += 1
            if line.strip() == 'end_header':
                break
    return np.loadtxt(path, skiprows=n, usecols=(0, 1, 2)), path


def find_person(P, a, scene, joints, urdf, out_dir, cam):
    """Clusters of new things above the table in the overview cloud (world). Returns candidates, biggest first:
    dict(n voxels, tip, target (centre of the 8 cm around the tip, or of the plate if one is seen there),
    touches_edge, plate (size info if a plate-shaped flat patch is at the tip))."""
    from scipy.spatial import cKDTree
    from motion_planning.collision_checker import CollisionChecker
    from perception.fit_floor import write_ply
    from perception.scout_map import voxelize
    from tasks.cluster_objects import PALETTE, dbscan_labels
    from tasks.scout_workspace import BOUNDS, robot_candidates
    x0, x1, y0, y1 = BOUNDS[:4]
    keep = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & \
           (P[:, 2] > a.table_z + a.search_min_h) & (P[:, 2] < a.table_z + a.search_max_h)
    P = P[keep]
    say(f'  {len(P):,} points {a.search_min_h * 100:.0f}-{a.search_max_h * 100:.0f} cm above the table')
    bg, src = load_background(a.background)
    if bg is not None and len(P):
        d, _ = cKDTree(bg).query(P, distance_upper_bound=a.background_m)
        P = P[~np.isfinite(d)]
        say(f'  minus the scanned environment ({os.path.relpath(src)}, {len(bg):,} points): {len(P):,} left')
    else:
        say(f'  no scanned environment ({src}): only height, engine and robot are removed')
    eng = (scene or {}).get('engine')
    if eng and len(P):
        c = np.array(eng['xy_mm']) / 1000
        r = max(eng['size_mm']) / 2000 + 0.06
        P = P[~((np.linalg.norm(P[:, :2] - c, axis=1) < r) & (P[:, 2] < eng['top_z_mm'] / 1000 + 0.03))]
        say(f'  minus the engine: {len(P):,} left')
    if len(P) and joints is not None:  # (scout snapshots remove the robot per camera view, with that view's joints)
        names = [f'{PREFIX}{arm}_joint{i}' for arm in ('arm_a', 'arm_b') for i in range(6)]
        mask = robot_candidates(P, CollisionChecker(urdf, names), joints, a.robot_tol)
        P = P[~mask]
        say(f'  minus both robot arms (+{a.robot_tol * 100:.0f} cm): {len(P):,} left')
    if len(P) < 20:
        return []
    V, counts = voxelize(P, 0.01)
    V = V[counts >= 2]
    labels = dbscan_labels(V, 0.025, 4)
    cands = []
    for k in range(int(labels.max()) + 1 if len(labels) else 0):
        C = V[labels == k]
        if len(C) < a.min_voxels:
            continue
        inner = np.minimum.reduce([C[:, 0] - x0, x1 - C[:, 0], C[:, 1] - y0, y1 - C[:, 1]])
        tip = C[np.argmax(inner)]
        near = C[np.linalg.norm(C - tip, axis=1) < 0.08]
        cd = {'n': len(C), 'tip': tip, 'target': near.mean(0), 'touches_edge': bool(inner.min() < 0.05),
              'label': k, 'plate': None}
        fixed = [xy for xy in getattr(a, 'ignore_xy', []) if np.linalg.norm(cd['target'][:2] - xy) < a.ignore_r]
        if fixed:  # a known fixed thing (corner, mounted object): it showed up as "plate seen" in every run
            say(f'  (skipping a cluster at x {cd["target"][0] * 1000:.0f} y {cd["target"][1] * 1000:.0f} mm: '
                f'--ignore-xy {fixed[0][0] * 1000:.0f},{fixed[0][1] * 1000:.0f})')
            continue
        # is the plate itself visible at the tip? (a flat ~98 x 74 mm patch in the raw points there)
        T_pl, info = pg.find_flat_plate(P[np.linalg.norm(P - tip, axis=1) < 0.15], cam)
        if T_pl is not None:
            cd['plate'], cd['target'] = info, T_pl[:3, 3]
        cands.append(cd)
    # a cluster far bigger than a hand + plate is a parked arm that the robot mask missed: last, even when a
    # flat patch at its tip looks like a plate (parked arm A did, 1680-2068 cm^3). Then plate-like first, then bigger.
    cands.sort(key=lambda c: (c['n'] > a.max_cluster_cm3, c['plate'] is None, -c['n']))
    try:
        col = np.array([PALETTE[l % len(PALETTE)] if l >= 0 else [90, 90, 90] for l in labels], np.uint8)
        k = 0
        while (out_dir / f'search_clusters_{k}.ply').exists():  # one file per snapshot (was: File exists)
            k += 1
        write_ply(out_dir / f'search_clusters_{k}.ply', V, col)
        find_person.last_ply = out_dir / f'search_clusters_{k}.ply'
    except Exception as e:
        say(f'  (could not save search_clusters.ply: {e})')
    return cands


class MissedPlate(RuntimeError):
    """The jaw closed past the plate (nothing between the fingers) and is open again: worth another try."""


class Handover:
    def __init__(self, a, link, model, planner, limits):
        self.a, self.link, self.model, self.planner, self.limits = a, link, model, planner, limits
        _, self.poly, tpl = pg.plate_model(3.0)
        self.T_bw = link.lookup('arm_b_base', 'world')
        self.T_wb = np.linalg.inv(self.T_bw)
        self.T_tool0_tcp = urdf_chain(a.urdf, 'arm_b_tool0', 'arm_b_tcp')
        T_tool0_opt = link.lookup('arm_b_tool0', CAM_OPT)
        self.T_c_tcp = np.linalg.inv(T_tool0_opt) @ self.T_tool0_tcp
        self.T_tool0_cam = link.lookup('arm_b_tool0', CAM)
        self.c = None
        self.box = np.array(a.box, float)
        self.last_print = 0.0
        # arm A: camera arm. Same kind of kinematics/planner as arm B; both arms kept apart by ArmBoxes.
        self.boxes = ArmBoxes(a.urdf, a.arm_gap)
        self.model_a = RobotKinematics(a.urdf, 'arm_a_base', 'arm_a_tcp')
        self.planner_a = TrajectoryPlanner(self.model_a, a.velocity_a, a.acceleration)
        self.T_aw = link.lookup('arm_a_base', 'world')
        self.T_wa = np.linalg.inv(self.T_aw)
        T_tool0a_tcp = urdf_chain(a.urdf, 'arm_a_tool0', 'arm_a_tcp')
        self.T_c_tcp_a = np.linalg.inv(link.lookup('arm_a_tool0', CAM_A_OPT)) @ T_tool0a_tcp
        self.ca, self.qa_park = None, None
        # arm A works over the engine (seat picture, grip check, check picture) while arm B works on your side
        self.seat_xy, self.a_zone, self.pending_a, self.seat_job = None, False, None, None
        self.retry_ref = None

    def alive(self, seconds=120.):
        """Tell place_planner a handover is running (expires by itself if this program dies)."""
        if self.a.execute:
            with open(HANDOVER_PATH, 'w') as f:
                yaml.safe_dump({'until': time.time() + seconds, 'pid': os.getpid()}, f)

    # ------------------------------------------------------------------ kinematics
    def tcp_world(self, q):
        return self.T_wb @ self.model.fk(q)

    def wrist_top(self, T_w_tcp):
        return max((T_w_tcp @ np.array([0, 0, -d, 1]))[2] for d in (0., .15, .25, .35))

    def ik_world(self, T_w_tcp, seed):
        return self.planner.ik(self.T_bw @ T_w_tcp, seed)

    def target_q(self, T_p, side, standoff, q_seed, offset=None, check_a=True, cap=False):
        """Joint goal that puts the TCP `standoff` (m) out from the plate face along its normal, jaws across the
        plate (on the free half when the hand end is known). Returns (q, F world, G world grasp) or (None, why).
        cap=True (following only): a plate held too high still gets a goal, lowered by up to --follow-drop so the
        wrist stays under --max-wrist-z; self.capped then says why it will not grasp from there ('' otherwise)."""
        a = self.a
        self.capped = ''
        tilt = np.degrees(np.arccos(np.clip(T_p[2, 2], -1, 1)))
        if tilt > a.max_tilt:
            return None, f'plate tilted {tilt:.0f} deg (> {a.max_tilt:.0f}): hold it flatter'
        R_ref = self.tcp_world(q_seed)[:3, :3]
        known = side in ('+x', '-x')
        G, _ = pg.grasp_pose(T_p, side if known else '+x', R_ref, self.poly,
                             (a.grasp_offset if offset is None else offset) if known else 0.0, a.insertion)
        F = G.copy()
        F[:3, 3] = G[:3, 3] + T_p[:3, 2] * (a.insertion + standoff)
        p = F[:3, 3]
        lo, hi = self.box[[0, 2, 4]], self.box[[1, 3, 5]]
        if np.any(p < lo) or np.any(p > hi):
            F[:3, 3] = np.clip(p, lo, hi)  # stay inside the box; the camera may lose the plate if you go further
        top = self.wrist_top(F)
        if top > a.max_wrist_z:
            over = top - a.max_wrist_z
            why = (f'wrist would go {over * 100:.0f} cm above the overhead limit ({a.max_wrist_z * 1000:.0f} mm): '
                   f'lower the plate to at most {(T_p[2, 3] - over - a.table_z) * 100:.0f} cm above the table '
                   f'(now {(T_p[2, 3] - a.table_z) * 100:.0f} cm)')
            if not cap or over + .005 > a.follow_drop:
                return None, why + (' (too high even to follow)' if cap else '')
            # follow from below: same direction, just lower, so the wrist camera keeps the plate in view
            F[:3, 3] -= np.array([0., 0., over + .005])
            if F[2, 3] < lo[2]:
                return None, why + ' (too high even to follow)'
            self.capped = why
        try:
            q = self.ik_world(F, q_seed)
        except ValueError as e:
            return None, f'no IK ({e})'
        if np.max(np.abs(q - q_seed)) > a.max_jump:
            return None, f'needs a {np.degrees(np.max(np.abs(q - q_seed))):.0f} deg joint turn: move the plate back a bit'
        if check_a:
            st = self.state()
            st.update({f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(q)})
            if not self.boxes.clear(st):
                return None, f'arm B would come within {a.arm_gap * 100:.0f} cm of arm A there'
            if self.a_zone and self.b_in_zone(st):
                return None, 'that is over the engine, where arm A is working: move the plate away from the engine'
        return q, F, G

    def watch_q(self, c, q_seed):
        """Lock-on goal: arm B's wrist camera aimed at the plate centre c (world, m), --watch-dist from it, from the
        direction it already looks from (so a moving or turning plate gives small, smooth joint changes and the
        camera roll stays as it is). Any plate tilt. Returns (q, '') or (None, why)."""
        a = self.a
        T_wc0 = self.tcp_world(q_seed) @ np.linalg.inv(self.T_c_tcp)
        u = T_wc0[:3, 3] - c
        n = np.linalg.norm(u)
        if n < 1e-3:
            return None, 'camera at the plate'
        u /= n
        z = -u
        x = T_wc0[:3, 0] - z * (T_wc0[:3, 0] @ z)  # keep the camera roll
        if np.linalg.norm(x) < 1e-3:
            x = np.cross([0., 0, 1], z)
        x /= np.linalg.norm(x)
        T_wc = pg.make_T(np.column_stack([x, np.cross(z, x), z]), c + u * a.watch_dist)
        G = T_wc @ self.T_c_tcp
        lo, hi = self.box[[0, 2, 4]], self.box[[1, 3, 5]]
        G[:3, 3] = np.clip(G[:3, 3], lo, hi)
        top = self.wrist_top(G)
        if top > a.max_wrist_z:  # lower the whole camera; the plate is then a bit off-centre, still in view
            if top - a.max_wrist_z > a.follow_drop:
                return None, f'plate too high to watch: lower it {(top - a.max_wrist_z) * 100:.0f} cm'
            G[2, 3] -= top - a.max_wrist_z + .005
        try:
            q = self.ik_world(G, q_seed)
        except ValueError as e:
            return None, f'no IK to watch ({e})'
        if np.max(np.abs(q - q_seed)) > a.max_jump:
            return None, f'watching there needs a {np.degrees(np.max(np.abs(q - q_seed))):.0f} deg joint turn'
        st = self.state()
        st.update({f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(q)})
        if not self.boxes.clear(st):
            return None, f'arm B would come within {a.arm_gap * 100:.0f} cm of arm A there'
        if self.a_zone and self.b_in_zone(st):
            return None, 'over the engine, where arm A is: move the plate away from the engine'
        return q, ''

    # ------------------------------------------------------------------ controller
    def controller(self, cfg):
        c = FollowController(self.link.node, cfg, {})
        self.ca = arm_a_controller(self.link.node, cfg)  # its 'arm_b' is the real arm A
        self.ca.hold_before, self.ca.hold_after, self.ca.acquire_s = .3, 1., .3
        self.ca.max_rate = self.a.velocity_a
        self.cd = DualController(self.link.node, cfg, {})
        self.cd.hold_before, self.cd.hold_after, self.cd.acquire_s = .3, 1., .3
        self.link.spin(1.0)
        c.hold_before, c.hold_after, c.acquire_s = .3, 1., .3
        c.max_rate = self.a.follow_vmax
        self.c = c
        st = self.state()
        set_state(c, st)
        self.qa_park = self.qa()
        return c

    def state(self):
        """Real joint state of both arms now (fresh feedback), plus any other joints from /joint_states."""
        st = {k: float(v) for k, v in self.link.joints.items()}
        for arm in ('arm_a', 'arm_b'):
            q, g = self.c.snapshot(arm)
            st.update({f'{PREFIX}{arm}_joint{i}': float(v) for i, v in enumerate(q)})
            st[f'{PREFIX}{arm}_gripper_width_joint'] = float(g)
        return st

    def qa(self):
        return self.c.snapshot('arm_a')[0]

    def here(self):
        """Arm B controller ready at the current pose; both arms' references refreshed (arm A may have moved)."""
        self.link.spin(.3)  # fresh feedback after any long computation
        set_state(self.c, self.state())
        self.c.acquire()
        return self.c.reference('arm_b')

    def b_path_problem(self, qs, every=None, strict=False):
        """Arm B joint path vs arm A and the overhead frame (every link, every sample on the way, not only the
        wrist at the goal). Text, or None if clear. strict=False (planning): the arms are not moving, so when the
        controller's feedback has gone stale during long IK work, /joint_states is good enough for this check."""
        if self.c is None:
            return None
        try:
            st = self.state()
        except RuntimeError:
            if strict:
                raise
            self.link.spin(.1)
            st = {k: float(v) for k, v in self.link.joints.items()}
            if not all(f'{PREFIX}{arm}_joint{i}' in st for arm in ('arm_a', 'arm_b') for i in range(6)):
                return 'no joint state for the path check (/joint_states)'
        kw = {} if every is None else {'every': every}
        return (self.boxes.path_problem(np.asarray(qs), 'arm_b', st, **kw) or
                self.boxes.ceiling_problem(np.asarray(qs), 'arm_b', st, self.a.frame_margin, **kw))

    def check_b_path(self, qs):
        pr = self.b_path_problem(qs, strict=True)
        if pr:
            raise RuntimeError(pr)

    def move_traj(self, traj, scale=1., before_move=None):
        self.link.spin(.3)
        self.check_b_path(traj.q)  # slow: before the controller takes its fresh state
        if before_move is not None:
            before_move()
        q, g = self.here()
        curve, dur = stage_curve(traj, 0, scale)
        if np.max(np.abs(curve(0.) - q)) > .003:
            raise RuntimeError('planned move does not start where the arm is')
        self.c.max_rate = self.limits.execution_velocity
        self.c.move(curve, dur)
        q2, g2 = self.here()
        return q2

    # ------------------------------------------------------------------ arm A: the camera arm
    def a_view_plan(self, target, dirs, dist, b_states=(), why='', b_q=None, check_return=False):
        """Joint move for arm A that puts its wrist camera `dist` from `target` along one of `dirs` (unit vectors
        target -> camera, tried in order), looking at it. Path and end must stay clear of arm B now and of arm B
        at each joint vector in b_states (e.g. B's coming grasp). Returns (traj, end q, info) or raises."""
        a = self.a
        q0 = self.qa()
        st0 = self.state()
        if b_q is not None:  # plan against arm B where it will be, not where it is now
            st0.update({f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(b_q)})
        seeds = [q0] + [q0 + np.eye(6)[j] * d for j in (3, 4, 5) for d in (np.pi / 2, -np.pi / 2, np.pi)]
        if self.qa_park is not None:
            seeds.append(self.qa_park)
        tried, found, why_not = 0, [], {}

        def reject(k):
            why_not[k] = why_not.get(k, 0) + 1
        for u in dirs:
            cam = target + u * dist
            if cam[2] < a.table_z + .15:
                reject('camera too low')
                continue
            z = -u
            x0 = np.cross([0., 0, 1], z)
            x0 = x0 / np.linalg.norm(x0) if np.linalg.norm(x0) > 1e-6 else np.array([1., 0, 0])
            sols = []
            for j in range(12):
                x = np.cos(j * np.pi / 6) * x0 + np.sin(j * np.pi / 6) * np.cross(z, x0)
                T_wc = pg.make_T(np.column_stack([x, np.cross(z, x), z]), cam)
                goal = self.T_aw @ T_wc @ self.T_c_tcp_a
                for seed in seeds:
                    try:
                        q = self.planner_a.ik(goal, seed)
                    except ValueError:
                        continue
                    if not any(np.max(np.abs(q - s_)) < .05 for _, s_ in sols):
                        sols.append((np.max(np.abs(q - q0)), q))
            if not sols:
                reject('no IK')
                continue
            tried += 1
            for cost, q1 in sorted(sols, key=lambda c: c[0])[:6]:  # cheapest few joint solutions of this view
                if np.degrees(cost) > a.max_travel_deg:
                    reject(f'joint travel > {a.max_travel_deg:.0f} deg')
                    continue
                st = dict(st0)
                st.update({f'{PREFIX}arm_a_joint{i}': float(v) for i, v in enumerate(q1)})
                if any(not self.boxes.clear({**st, **{f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(qb)}})
                       for qb in b_states):
                    reject('too close to arm B')
                    continue
                traj = self.planner_a.plan_joint_trajectory(q0, q1)
                pr = self.boxes.path_problem(traj.q, 'arm_a', st0)
                top = max((self.T_wa @ T @ np.array([0, 0, -d, 1]))[2] for T in traj.tcp for d in (0., .25))
                low = min((self.T_wa @ T)[2, 3] for T in traj.tcp)
                if pr:
                    reject('path too close to arm B')
                    continue
                if check_return and self.qa_park is not None:
                    # arm A must also be able to go back (HOME) from there while arm B stands at each b_state
                    # (same planner and every-sample checks as check_camera_return, so what passes here passes there)
                    back = self.planner_a.plan_joint_trajectory(q1, self.qa_park).q
                    sts = [{**st0, **{f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(qb)}} for qb in b_states]
                    if any(self.boxes.path_problem(back, 'arm_a', sb, every=1) for sb in sts):
                        reject('way back too close to arm B')
                        continue
                    if self.boxes.ceiling_problem(back, 'arm_a', st0, a.frame_margin, every=1):
                        reject('way back rises to the overhead frame')
                        continue
                if top > a.max_wrist_z:
                    reject('wrist above the overhead beam')
                    continue
                if self.boxes.ceiling_problem(traj.q, 'arm_a', st0, a.frame_margin):
                    reject('arm rises above the overhead frame')
                    continue
                if low < a.table_z + .10:
                    reject('path dips near the table')
                    continue
                found.append((cost, traj, q1, cam))
                break
            if len(found) >= 3:
                break
        if not found:
            raise RuntimeError(f'arm A: no camera pose {why} that is reachable and clear of arm B '
                               f'({len(dirs)} view directions, {tried} with IK; rejected: '
                               + ', '.join(f'{k} x{v}' for k, v in why_not.items()) + ')')
        # dirs are in order of preference (straight down above the seat first): take the first that passes.
        # (12/17: the cheapest of three made arm A take the seat picture 30 deg from the side, not from above)
        cost, traj, q1, cam = found[0]
        return traj, q1, f'arm A camera at x {cam[0] * 1000:.0f} y {cam[1] * 1000:.0f} z {cam[2] * 1000:.0f} mm, ' \
                         f'largest joint travel {np.degrees(cost):.0f} deg, {traj.time[-1]:.1f} s'

    def a_move(self, traj):
        """Move arm A along a planned joint path (arm B frozen and checked by the same controller)."""
        self.link.spin(.3)
        st = self.state()
        curve, dur = stage_curve(traj, 0, 1.)
        if np.max(np.abs(curve(0.) - self.qa())) > .003:
            raise RuntimeError('arm A move does not start where arm A is')
        pr = self.boxes.path_problem(traj.q, 'arm_a', st) or \
            self.boxes.ceiling_problem(traj.q, 'arm_a', st, self.a.frame_margin)  # slow: before fresh state
        if pr:
            raise RuntimeError(pr)
        self.link.spin(.3)
        set_state(self.ca, self.state(), swapped=True)
        self.ca.acquire()
        self.ca.max_rate = self.a.velocity_a
        self.ca.move(curve, dur)
        set_state(self.c, self.state())

    def a_park(self):
        """Arm A back to where it was at the start (out of arm B's way)."""
        if self.qa_park is None or np.max(np.abs(self.qa() - self.qa_park)) < .01:
            return
        traj = self.planner_a.plan_joint_trajectory(self.qa(), self.qa_park)
        say(f'Arm A back to its start pose ({traj.time[-1]:.1f} s).')
        self.a_move(traj)

    def b_look_down(self, target, height, q0=None):
        """Joint move putting arm B's wrist camera `height` straight above `target` (world), from q0 (default:
        where arm B is). Returns the trajectory."""
        if q0 is None:
            q0, _ = self.c.snapshot('arm_b')
        seeds = [q0] + [q0 + np.eye(6)[j] * d for j in (3, 5) for d in (np.pi / 2, -np.pi / 2, np.pi)]
        best = None
        for k in range(12):
            ang = k * np.pi / 6
            x = np.array([np.cos(ang), np.sin(ang), 0.])
            z = np.array([0., 0, -1])
            T_wc = pg.make_T(np.column_stack([x, np.cross(z, x), z]), np.asarray(target) + [0, 0, height])
            for seed in seeds:
                try:
                    q = self.ik_world(T_wc @ self.T_c_tcp, seed)
                except ValueError:
                    continue
                cost = np.max(np.abs(q - q0))
                if best is None or cost < best[0]:
                    best = (cost, q)
        if best is None:
            raise RuntimeError('arm B: no IK for a camera above the cover')
        return self.planner.plan_joint_trajectory(q0, best[1])

    # ------------------------------------------------------------------ both arms at once
    def b_in_zone(self, st):
        """Arm B's wrist or gripper over the engine (box centres within --zone-r of the seat, horizontally)?
        Only the hand end counts: the long upper-arm boxes reach far and the box check keeps the arms apart."""
        _, c, h, n = self.boxes.boxes(st, 'arm_b')
        hand = np.array([any(k in name for k in ('rrq', 'gripper', 'wrist', 'rq_', 'tool', 'flange'))
                         for name in n])
        if not hand.any():
            hand = np.zeros(len(n), bool)
            hand[-max(1, len(n) // 3):] = True  # last third of the chain
        return bool(np.any(np.linalg.norm(c[hand, :2] - self.seat_xy, axis=1) < self.a.zone_r))

    def a_in_zone(self, qa):
        T = self.T_wa @ self.model_a.fk(qa)
        return bool(np.linalg.norm(T[:2, 3] - self.seat_xy) < self.a.zone_r + .1)

    def a_dirs(self, xy):
        """View directions for arm A's camera above xy: straight down first, then tilted 15 and 30 deg, those
        leaning towards arm A's base first (camera pose is in the capture, so a tilted view is fine)."""
        to_a = self.T_wa[:3, 3][:2] - np.asarray(xy)
        to_a /= max(np.linalg.norm(to_a), 1e-6)
        dirs = [np.array([0., 0, 1])]
        for tilt in (15, 30):
            for az in sorted(range(0, 360, 30), key=lambda d: -np.cos(np.radians(d))):
                c, s_ = np.cos(np.radians(az)), np.sin(np.radians(az))
                h = np.array([c * to_a[0] - s_ * to_a[1], s_ * to_a[0] + c * to_a[1]])
                dirs.append(np.r_[h * np.sin(np.radians(tilt)), np.cos(np.radians(tilt))])
        return dirs

    def plan_a_to_seat(self, b_also=()):
        """Arm A's camera --seat-view-dist straight above the seat. Returns (curve, duration) or raises.
        b_also: arm B joint vectors it will also be at (e.g. its camera above the cover): arm A's view and its way
        back must be clear of those too."""
        seat = np.r_[self.seat_xy, self.seat_z]
        traj, q1, info = self.a_view_plan(seat, self.a_dirs(self.seat_xy), self.a.seat_view_dist,
                                          [self.c.snapshot('arm_b')[0]] + list(b_also), 'above the seat',
                                          check_return=bool(b_also))
        say(f'  arm A: {info}')
        return stage_curve(traj, 0, 1.)

    def seat_first(self, out_dir, timeout=60.):
        """Arm A alone (arm B holds still): camera above the engine, seat picture, then arm A STAYS there for the
        grip check. Arm B follows and grasps afterwards on its own, so arm A is never streamed at the same time as
        a following arm B. The seat match keeps running in the background. Raises on failure."""
        seat = np.r_[self.seat_xy, self.seat_z]
        traj, _, info = self.a_view_plan(seat, self.a_dirs(self.seat_xy), self.a.seat_view_dist,
                                         [self.c.snapshot('arm_b')[0]], 'above the seat')
        say(f'  arm A: {info}')
        self.a_move(traj)
        self.a_zone = True  # from here arm B keeps out of the engine zone
        self.start_seat_job(out_dir)
        say('Arm A: seat picture...')
        end = time.monotonic() + timeout
        while self.seat_job.poll() is None and not self.seat_job_state().get('captured'):
            if time.monotonic() > end:
                raise RuntimeError(f'arm A took no seat picture in {timeout:.0f} s')
            self.link.spin(.3)
        if self.seat_job.poll() not in (None, 0) and not self.seat_job_state().get('captured'):
            raise RuntimeError('seat picture failed: ' + str(self.seat_job_state().get('message')))
        say('  seat picture taken; the match runs in the background. Arm A goes back to its start pose (HOME) now '
            'and comes back for the grip check.')
        # out of arm B's way while it follows your hand (12/17: arm B kept refusing goals 'within 5 cm of arm A')
        self.a_park()
        self.a_zone = False
        self.link.spin(.3)
        set_state(self.c, self.state())  # arm B's controller: arm A's new pose is the reference now

    def start_seat_job(self, out_dir, armed=False):
        """Low-priority seat capture. In armed mode wait for the dual controller before exposing."""
        self.seat_job_file = out_dir / 'seat_job.yaml'
        self.seat_job = subprocess.Popen([sys.executable, '-m', 'tasks.seat_job', '--camera', 'arm_a_wrist_camera',
                                          '--out', str(self.seat_job_file), '--max-match-mm', str(self.a.max_match_mm)]
                                         + (['--armed'] if armed else []), stdin=subprocess.PIPE if armed else None,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                                              'MKL_NUM_THREADS': '1'},
                                         preexec_fn=lambda: os.nice(19))  # never steal CPU from the 200 Hz arm loop

    def seat_job_state(self):
        try:
            return yaml.safe_load(open(self.seat_job_file)) or {}
        except (OSError, AttributeError):
            return {}

    def pair_delay(self, curve_b, dur_b, curve_a, dur_a, step=.2, wait='b', zone=True):
        """Smallest delay (s) for arm B's curve so that, sampled together with arm A's curve, the arms' boxes stay
        apart and arm B is never over the engine while arm A is there. None if no delay works (the last tried
        is: arm B starts after arm A has finished, i.e. one at a time)."""
        st0 = self.state()
        for d in list(np.arange(0., dur_a + dur_b, 1.)) + [dur_a + dur_b + 1.]:
            ok = True
            da, db = (0., d) if wait == 'b' else (d, 0.)
            for t in np.arange(0., max(da + dur_a, db + dur_b) + step, step):
                qa, qb = curve_a(min(max(t - da, 0.), dur_a)), curve_b(min(max(t - db, 0.), dur_b))
                st = {**st0, **{f'{PREFIX}arm_a_joint{i}': float(v) for i, v in enumerate(qa)},
                      **{f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(qb)}}
                pairs = self.boxes.gap_pairs(st)
                if pairs or (zone and self.a_in_zone(qa) and self.b_in_zone(st)):
                    self.pair_why = (f'boxes {pairs[0][0]} / {pairs[0][1]}' if pairs else 'arm B over the engine while '
                                     'arm A is there') + f' at {t:.1f} s'
                    ok = False
                    break
            if ok:
                return float(d)
        return None

    def check_camera_return(self, curve_b, dur_b, curve_a, dur_a):
        """Predict a_park with B held above the cover. a_move still checks the actual return."""
        self.link.spin(.3)
        st = self.state().copy()
        st.update({f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(curve_b(dur_b))})
        qa = curve_a(dur_a)
        if self.qa_park is None:
            raise RuntimeError('Camera approach: no arm A return pose')
        if np.max(np.abs(qa - self.qa_park)) < .01:  # same no-motion case as a_park
            return
        back = self.planner_a.plan_joint_trajectory(qa, self.qa_park)
        pr = (self.boxes.path_problem(back.q, 'arm_a', st, every=1) or
              self.boxes.ceiling_problem(back.q, 'arm_a', st, self.a.frame_margin, every=1))
        if pr:
            raise RuntimeError(f'Arm A return preflight: {pr}. Choose a different starting pose.')

    def pair_curves(self, curve_b, dur_b, curve_a, dur_a, what, wait='b', zone=True,
                    table_views=False, plan_only=False, on_a_done=None):
        """Run both arms' planned curves at once; the `wait` arm starts as late as pair_delay says.
        zone=False skips the engine zone. Keep frame and inter-arm checks in all modes."""
        if table_views:
            self.check_camera_return(curve_b, dur_b, curve_a, dur_a)
            self.link.spin(.3)
        st0 = self.state()
        for arm, cv, du in (('arm_a', curve_a, dur_a), ('arm_b', curve_b, dur_b)):
            qs = np.array([cv(t) for t in np.linspace(0., du, 60)])
            pr = self.boxes.ceiling_problem(qs, arm, st0, self.a.frame_margin, every=1)
            if pr:
                raise RuntimeError(f'{what}: {pr}; not moving')
        # The frame checks can outlast the feedback age limit. Service ROS before
        # pair_delay reads state again. Never extend the controller's age limit.
        if table_views:
            self.link.spin(.3)
        d = self.pair_delay(curve_b, dur_b, curve_a, dur_a, wait=wait, zone=zone)
        if table_views and (d is None or d >= dur_a):
            reason = getattr(self, 'pair_why', 'no overlap')
            raise RuntimeError(f'{what}: no overlapping camera move ({reason})')
        if d is None:
            raise RuntimeError(f'{what}: no timing keeps the arms apart ({self.pair_why}); doing it one arm at a time')
        if plan_only:
            say(f'READ ONLY: {what}, arm B delay {d:.1f} s, overlap {min(dur_b, dur_a - d):.1f} s. '
                'Arm A return checked. No motion.')
            return
        da, db = (0., d) if wait == 'b' else (d, 0.)
        ca0, dur0 = curve_a, dur_a
        curve_a, dur_a = (lambda t: ca0(min(max(t - da, 0.), dur0))), dur0 + da
        say(f'{what}: both arms together, arm {"B" if wait == "b" else "A"} starts {d:.1f} s after the other '
            f'({max(dur_a, db + dur_b):.1f} s).')
        d = db
        self.link.spin(.3)  # fresh feedback after the timing search
        st = self.state().copy()
        if table_views:
            for arm, cv in (('arm_a', curve_a), ('arm_b', curve_b)):
                q = np.array([st[f'{PREFIX}{arm}_joint{i}'] for i in range(6)])
                if np.max(np.abs(cv(0.) - q)) > .003:
                    raise RuntimeError(f'{what}: {arm} moved since planning')
        set_state(self.cd, st)
        self.cd.acquire()
        self.cd.max_rate = max(self.limits.execution_velocity, self.a.velocity_a)
        res, qb, qa = self.cd.pair(lambda q, t: curve_b(min(max(t - d, 0.), dur_b)),
                                   lambda q, v, g, t: 'done' if t >= d + dur_b and np.max(np.abs(curve_b(dur_b) - q)) < .0015
                                   and np.max(np.abs(v)) < .003 else None,
                                   curve_a, dur_a, self.boxes, self.state(), vmax=self.limits.execution_velocity,
                                   amax=1., kp=6., max_time=d + dur_b + 20., on_a_done=on_a_done)
        set_state(self.c, self.state())
        if res != 'done':
            raise RuntimeError(f'{what} stopped: {res}')

    def look_plan(self, target, q0, dist=None, elev=None):
        a = self.a
        dist = a.look_distance if dist is None else dist
        base = self.T_wb[:3, 3]
        h = base[:2] - target[:2]
        h = h / max(np.linalg.norm(h), 1e-6)
        el = np.radians(a.look_elevation if elev is None else elev)
        u = np.r_[h * np.cos(el), np.sin(el)]
        z = -u
        x0 = np.cross([0., 0, 1], z)
        x0 /= np.linalg.norm(x0)
        seeds = [q0] + [q0 + np.eye(6)[j] * d for j in (3, 5) for d in (np.pi / 2, -np.pi / 2, np.pi)]
        best = None
        for k in range(12):
            ang = np.radians(30 * ((k + 1) // 2) * (1 if k % 2 else -1)) if k else 0.
            x = np.cos(ang) * x0 + np.sin(ang) * np.cross(z, x0)
            T_wc = pg.make_T(np.column_stack([x, np.cross(z, x), z]), target + u * dist)
            goal = T_wc @ self.T_c_tcp
            for seed in seeds:
                try:
                    q = self.ik_world(goal, seed)
                except ValueError:
                    continue
                cost = np.max(np.abs(q - q0))
                if best is None or cost < best[0]:
                    best = (cost, q)
            if best is not None and best[0] < np.radians(60):
                break
        if best is None:
            raise RuntimeError('no IK for a camera pose looking at that point')
        traj = self.planner.plan_joint_trajectory(q0, best[1])
        z_path = np.array([(self.T_wb @ T)[2, 3] for T in traj.tcp])
        dip = min(z_path[0], z_path[-1]) - z_path.min()
        top = max(self.wrist_top(self.T_wb @ T) for T in traj.tcp)
        travel = np.degrees(best[0])
        problems = []
        if dip > .05:
            problems.append(f'the move dips {dip * 100:.0f} cm')
        if top > a.max_wrist_z:
            problems.append(f'wrist rises to {top * 1000:.0f} mm (overhead beam {a.max_wrist_z * 1000:.0f})')
        if travel > min(a.max_travel_deg, a.max_look_travel_deg):
            problems.append(f'joint travel {travel:.0f} deg (limit {min(a.max_travel_deg, a.max_look_travel_deg):.0f})')
        base_turn = abs(np.degrees(traj.q[-1][0] - traj.q[0][0]))
        if base_turn > a.max_look_base_deg:  # a big base swing sends the whole arm sideways (the arm "went over there")
            problems.append(f'base turns {base_turn:.0f} deg (limit {a.max_look_base_deg:.0f})')
        if z_path.min() < a.table_z + .10:
            problems.append(f'TCP goes down to {(z_path.min() - a.table_z) * 1000:.0f} mm above the table')
        if not problems:
            # The same check move_traj runs after Enter, done now so a view whose path swings a link into the
            # frame (forearm / wrist_2 at 16-49 % of the move in the 12/11 runs) is skipped, not a STOP.
            pr = self.b_path_problem(traj.q)
            if pr:
                problems.append(pr)
        return traj, travel, problems

    def wait_lock(self, seconds):
        """Wait until the tracker reports the plate in 3 messages in a row."""
        end, n, last = time.monotonic() + seconds, 0, None
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self.link.node, timeout_sec=.05)
            d = self.link.plate()
            if d is not None and d['stamp'] != last:
                last = d['stamp']
                n += 1
                if n >= 3:
                    return d
            elif d is None:
                n = 0
        return None

    # ------------------------------------------------------------------ 4/5. follow, approach, grasp
    def status(self, d, what, extra=''):
        if time.monotonic() - self.last_print < 1.0:
            return
        self.last_print = time.monotonic()
        self.alive()
        if d is None:
            m = self.link.msg or {}
            say(f'  [{what}] plate not seen ({m.get("reason", "no tracker message")}){extra}')
            return
        p = d['T'][:3, 3] * 1000
        if d.get('source') == 'coarse':
            say(f'  [{what}] plate x {p[0]:.0f} y {p[1]:.0f} z {p[2]:.0f} mm (coarse: centre only, outline not '
                f'matched), camera {d["cam_dist_m"] * 100:.0f} cm{extra}')
            return
        say(f'  [{what}] plate x {p[0]:.0f} y {p[1]:.0f} z {p[2]:.0f} mm, tilt {d["tilt_deg"]:.0f} deg, '
            f'still {d["still_s"]:.1f} s, hand {d["hand"]}, fit {d["fit"]:.2f}, camera {d["cam_dist_m"] * 100:.0f} cm{extra}')

    def follow(self):
        self.retry_ref = None
        if not self.a.hand_ik_retry:
            return self._follow(None, self.a.follow_time)
        deadline = time.monotonic() + self.a.follow_time
        blocked = None
        while time.monotonic() < deadline:
            result, q = self._follow(blocked, deadline - time.monotonic())
            if result != 'retry IK':
                return result, q
            # The controller has braked and ended streaming before the search.
            self.link.spin(.2)
            d = self.link.plate()
            if not hand_retry.stable(self.a, d, hand_retry.now(self)):
                continue
            try:
                data = hand_retry.plan(self, d)
            except ValueError as exc:
                say(f'{exc}. Watching until the cover changes position or orientation.')
                blocked = d
                continue
            hand_retry.align_once(self, d, data, deadline)
            self.retry_ref = d
            return 'still', data[0].q[-1]
        return 'timeout', None

    def _follow(self, blocked, timeout):
        """Lock on to the plate and chase it until it has been still for --still-s, held by one end.

        Two goals, chosen per tracker message:
          grasp: gripper square to the plate face at --standoff (only when the plate is flat enough, < --max-tilt,
                 with 5 deg hysteresis so it does not flip back and forth); needed before it comes in to grasp.
          watch: otherwise (tilted, too far a turn, no IK): the camera stays aimed at the plate centre,
                 --watch-dist away, from the side it already looks from. Any tilt or rotation.
        The plate pose is smoothed (--watch-smooth), and a short tracker gap (< --hold-s) keeps the last goal
        instead of braking, so the arm moves steadily instead of stop-and-go.
        Hold: once the plate has been still for --lock-after, arm B goes to that (averaged) pose and STAYS there
        until the plate has really moved (> --lock-mm / --lock-deg). Before, every tracker frame moved the goal a
        little, so the arm never settled and never came in although the hand was still."""
        a, link = self.a, self.link
        st = {'stamp': None, 'q': None, 'why': '', 'capped': '', 'mode': 'watch', 'c': None, 'R': None, 'lock': None,
              'watched': None}

        def held(d):
            """Is the plate still where arm B is holding for it?"""
            T0, side = st['lock']
            if d.get('source') == 'coarse':  # centre only (outline not matched in this frame)
                return np.linalg.norm(d['T'][:3, 3] - T0[:3, 3]) < 1.5 * a.lock_mm / 1000
            dist, ang = pg.pose_delta(d['T_avg'], T0)
            if d['hand'] in ('+x', '-x') and d['hand'] != side:  # the other end, or it was not known before
                return False
            return dist < a.lock_mm / 1000 and np.degrees(ang) < a.lock_deg

        def goal_fn(q, t):
            d = link.plate(coarse=True)
            if d is None:  # tracker gap: keep the last goal for a moment, then stop where it is
                return st['q'] if time.monotonic() - link.seen_t < a.hold_s else None
            if d['stamp'] != st['stamp']:
                st['stamp'] = d['stamp']
                if st['lock'] is not None:
                    if held(d):
                        return st['q']
                    st['lock'] = None
                    say('  [follow] the plate moved: following again')
                c = d['T'][:3, 3]
                if st['c'] is None or np.linalg.norm(c - st['c']) > .15:  # first lock, or a jump: take it as is
                    st['c'], st['R'] = c.copy(), d['T'][:3, :3]
                else:
                    st['c'] = st['c'] + a.watch_smooth * (c - st['c'])
                    R = pg.turned(d['T'], pg.make_T(st['R'], c))[:3, :3]
                    if pg.rot_angle(st['R'].T @ R) < np.radians(25):
                        R = Rotation.from_matrix([st['R'], R]).mean([1 - a.watch_smooth, a.watch_smooth]).as_matrix()
                    # keep the tracker's own D direction (the grasp goes on the end away from the hand)
                    st['R'] = pg.turned(pg.make_T(R, c), d['T'])[:3, :3]
                T = pg.make_T(st['R'], st['c'])
                steady = d.get('source') != 'coarse' and d['still_s'] >= a.lock_after
                if steady:
                    T = d['T_avg'].copy()
                limit = a.max_tilt - (0. if st['mode'] == 'grasp' else 5.)
                if d.get('source') == 'coarse':  # centre only: watch, never line up for a grasp on it
                    r = (None, 'outline not matched just now (' + str(d.get('why', '')) + ')')
                elif d['tilt_deg'] <= limit:
                    r = self.target_q(T, d['hand'], a.standoff, q, cap=True)
                else:
                    r = (None, f'plate tilted {d["tilt_deg"]:.0f} deg (> {limit:.0f}): hold it flatter to be grasped')
                if r[0] is not None:
                    st.update(q=r[0], why='', capped=self.capped, mode='grasp')
                    st['watched'] = None
                    if steady and not self.capped:
                        st['lock'] = (T, d['hand'])
                else:
                    st.update(why=r[1], capped='', mode='watch')
                    if st['watched'] is not None and np.linalg.norm(st['c'] - st['watched']) < .005:
                        return st['q']  # the camera still aims at it: do not move for noise
                    w = self.watch_q(st['c'], q)
                    if w[0] is not None:
                        st['q'], st['watched'] = w[0], st['c'].copy()
                    else:  # cannot watch from there either: keep the last goal
                        st['why'] = r[1] + '; ' + w[1]
            return st['q']

        def done_fn(q, v, goal, t):
            d = link.plate(coarse=True)
            if d is None:
                self.status(None, 'follow')
                return 'lost' if time.monotonic() - link.seen_t > a.lost_s else None
            hint = (f'locked on, watching ({st["why"]})' if st['mode'] == 'watch' else
                    f'following from below; {st["capped"]}' if st['capped'] else '')
            if not hint and st['lock'] is not None and d['still_s'] < a.still_s:
                hint = 'arm holds still'
            if not hint and d['still_s'] >= a.still_s and d['hand'] not in ('+x', '-x'):
                hint = 'hold it by one END' if d['hand'] in ('side', 'under') else 'cannot tell where your hand is'
            if not hint and d['still_s'] >= a.still_s and d['fit'] < a.grasp_fit:
                hint = f'outline fit {d["fit"]:.2f} < {a.grasp_fit}: turn the top face to the camera'
            self.status(d, 'follow', f' | {hint}' if hint else '')
            if (a.hand_ik_retry and self.pending_a is None and st['mode'] == 'watch'
                    and st['why'].startswith(('no IK (', 'needs a ')) and d['stamp'] == st['stamp']
                    and hand_retry.stable(a, d, hand_retry.now(self))
                    and (blocked is None or not hand_retry.same_pose(d, blocked, .03, 12.))):
                return 'retry IK'
            arrived = st['q'] is not None and np.max(np.abs(st['q'] - q)) < .01 and np.max(np.abs(v)) < .02
            if (arrived and st['mode'] == 'grasp' and d.get('source') != 'coarse' and not st['capped']
                    and d['still_s'] >= a.still_s and d['hand'] in ('+x', '-x')
                    and d['fit'] >= a.grasp_fit and d['stamp'] == st['stamp']):
                return 'still'
            return None

        self.here()
        if self.pending_a is not None:  # arm A goes to the engine while arm B follows you
            curve_a, dur_a = self.pending_a
            say(f'Arm A goes above the engine for the seat picture while arm B follows ({dur_a:.1f} s).')
            set_state(self.cd, self.state())
            self.cd.acquire()
            self.cd.max_rate = max(a.follow_vmax, a.velocity_a)
            res, qb, qa = self.cd.pair(goal_fn, done_fn, curve_a, dur_a, self.boxes, self.state(), vmax=a.follow_vmax,
                                       amax=a.follow_amax, vlin=a.follow_mps, fk=self.model.fk, max_time=timeout,
                                       lower=self.model.lower, upper=self.model.upper,
                                       on_a_done=lambda: self.start_seat_job(self.out_dir))
            self.pending_a = None if self.seat_job is not None else self.pending_a
            set_state(self.c, self.state())
            if self.seat_job is None:  # arm A stopped short (arms too close / abort): plan it again next time
                try:
                    self.pending_a = self.plan_a_to_seat()
                except RuntimeError as e:
                    say(f'  arm A cannot reach above the seat now ({e})')
                    self.pending_a = None
            return res, qb
        return self.c.servo(goal_fn, done_fn, vmax=a.follow_vmax, amax=a.follow_amax, vlin=a.follow_mps,
                            fk=self.model.fk, max_time=timeout, lower=self.model.lower, upper=self.model.upper)

    def approach(self):
        """From the standoff to --pre-gap (6 cm) in front of the plate's averaged pose. The goal only changes when
        the averaged pose is more than --retarget-mm away from it, so the arm arrives instead of chasing noise.
        Returns ('ready', plate dict with the averaged pose) or (reason, None)."""
        a, link = self.a, self.link
        d0 = link.plate()
        if d0 is None:
            return 'lost', None
        if self.retry_ref is not None and not hand_retry.confirmed(self, d0, self.retry_ref):
            raise RuntimeError('Plate changed before approach')
        side, T0 = d0['hand'], d0['T_avg']
        q0, _ = self.here()
        r = self.target_q(T0, side, a.pre_gap, q0)
        if r[0] is None:
            return f'cannot come in from here: {r[1]}', None
        st = {'stamp': None, 'q': r[0], 'T': T0, 'd': d0}
        say(f'Plate still {d0["still_s"]:.1f} s, held at its {side} end: coming in to {a.pre_gap * 100:.0f} cm. '
            'Keep still (Enter stops).')

        def goal_fn(q, t):
            d = link.plate()
            if d is None:  # a short gap (or only a coarse pose): go on to the same goal, then stop where it is
                return st['q'] if time.monotonic() - link.seen_t < a.hold_s else None
            if d['stamp'] != st['stamp']:
                st['stamp'], st['d'] = d['stamp'], d
                dist, ang = pg.pose_delta(d['T_avg'], st['T'])
                if d['still_s'] >= a.lock_after and (dist > a.retarget_mm / 1000 or np.degrees(ang) > a.lock_deg):
                    r = self.target_q(d['T_avg'], side, a.pre_gap, q)
                    if r[0] is not None:
                        st['q'], st['T'] = r[0], d['T_avg']
            return st['q']

        def done_fn(q, v, goal, t):
            d = link.plate()
            if self.retry_ref is not None and not hand_retry.confirmed(self, d, self.retry_ref):
                return 'hand lock changed'
            if d is None:
                return 'lost' if time.monotonic() - link.seen_t > 1.5 else None
            now = link.recent_pose()
            dist, ang = pg.pose_delta(d['T_avg'] if now is None else now, T0)
            if dist > a.abort_move_m or np.degrees(ang) > a.abort_deg:
                return f'moved {dist * 1000:.0f} mm / {np.degrees(ang):.0f} deg (arm B camera)'
            if d['hand'] in ('+x', '-x') and d['hand'] != side:
                return 'hand moved to the other end'
            self.status(d, 'approach')
            off = pg.pose_delta(d['T_avg'], st['T'])[0]
            if (np.max(np.abs(st['q'] - q)) < .002 and np.max(np.abs(v)) < .005
                    and off <= a.retarget_mm / 1000 and d['still_s'] >= .5 and d['stamp'] == st['stamp']):
                return 'ready'
            return None

        self.here()  # fresh feedback right before the stream starts
        res, q = self.c.servo(goal_fn, done_fn, vmax=a.approach_vmax, amax=a.follow_amax, vlin=a.approach_mps,
                              fk=self.model.fk, max_time=30., lower=self.model.lower, upper=self.model.upper)
        if res != 'ready':
            return res, None
        d = dict(st['d'])
        d['T'], d['hand'] = d['T_avg'], side
        return res, d

    def insert(self, d):
        """Straight in from the pre-grasp to the grasp (Cartesian line, slow). While the fingertips are still in
        front of the plate the line is shifted sideways with it (at most --slide-in-m); once they pass its face the
        line is fixed. The grasp does not have to be exact: arm A's camera measures afterwards how the plate sits in
        the gripper. It only has to go between the fingers: across the jaw is the tight direction (~5 mm a side)
        while the fingertips pass the face; along the plate and in depth there is more room.
        Returns ('in', G world where the arm really is) or (reason, None)."""
        a, link = self.a, self.link
        q0, _ = self.here()
        T_p0, side = d['T'], d['hand']
        G, width = pg.grasp_pose(T_p0, side, self.tcp_world(q0)[:3, :3], self.poly, a.grasp_offset, a.insertion)
        if G is None:
            return width, None
        if width > a.max_opening:
            return f'plate {width * 1000:.0f} mm wide at the grasp: too wide for the jaw', None
        if T_p0[2, 3] < a.table_z + a.min_grasp_h:
            return f'plate only {(T_p0[2, 3] - a.table_z) * 1000:.0f} mm above the table: hold it higher', None
        traj = self.planner.plan_cartesian_trajectory(q0, self.T_bw @ G, stage=0)
        dist = np.linalg.norm(self.tcp_world(q0)[:3, 3] - G[:3, 3])
        scale = min(1., float(traj.time[-1]) / (dist / a.insert_mps))
        curve, dur = stage_curve(traj, 0, scale)
        self.check_b_path(traj.q)
        if self.retry_ref is not None:
            link.spin(.2)
            problem = hand_retry.screen(self, traj, self.state(), PREFIX, T_p0, -a.insertion - .002)
            if problem:
                raise RuntimeError(problem)
        start, _ = self.here()  # fresh feedback after the check
        if self.retry_ref is not None and (np.max(np.abs(start - q0)) > .003
                or not hand_retry.confirmed(self, link.plate(), self.retry_ref)):
            raise RuntimeError('Hand alignment changed before insertion')
        say(f'Going in: {dist * 1000:.0f} mm in {dur:.1f} s, jaws across {width * 1000:.0f} mm of plate.')
        st = {'dq': np.zeros(6), 'slide': np.zeros(3), 'stamp': d['stamp']}
        slide_ok = self.retry_ref is None  # the reviewed alternate path is not changed on the way

        def tip_gap(q, plate_dz=0.):
            """Fingertips (TIP_PAST_TCP beyond the TCP) in front of the plate's face (m); < 0: already beside it."""
            return (self.tcp_world(q)[:3, 3] - T_p0[:3, 3]) @ T_p0[:3, 2] - pg.TIP_PAST_TCP - plate_dz

        def goal_fn(q, t):
            d2 = link.plate(max_age=1.0)
            if slide_ok and d2 is not None and d2['stamp'] != st['stamp'] and tip_gap(q) > .005:
                now = link.recent_pose()
                if now is not None:
                    dp, _ = pg.drift(T_p0, now)
                    slide = np.r_[np.clip(dp[:2], -a.slide_in_m, a.slide_in_m), 0.]
                    if np.linalg.norm(slide - st['slide']) > .0015:
                        move = self.T_bw[:3, :3] @ T_p0[:3, :3] @ slide  # arm_b_base
                        J = self.model.jacobian(q)
                        st['dq'] = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.r_[move, 0., 0., 0.])
                        st['slide'] = slide
            if d2 is not None:
                st['stamp'] = d2['stamp']
            return curve(t) + st['dq']

        def done_fn(q, v, goal, t):
            d2 = link.plate(max_age=1.0)
            if self.retry_ref is not None and not hand_retry.confirmed(self, d2, self.retry_ref):
                return 'hand lock changed during insertion'
            now = link.recent_pose()
            if d2 is not None and now is not None and d2['stamp'] != d['stamp']:
                # B's camera may lose it close up; while it sees it, watch it (median of 3 frames)
                dp, ang = pg.drift(T_p0, now)
                off = dp - st['slide']
                # tight only while the fingertips pass the face (they could land on it); once beside the plate the
                # closing jaw centres it anyway
                room = a.abort_jaw_m if -.003 <= tip_gap(q, dp[2]) <= .005 else a.abort_insert_m
                if abs(off[1]) > room:
                    return f'plate moved {abs(off[1]) * 1000:.0f} mm across the jaw while going in (arm B camera)'
                if abs(off[0]) > a.abort_insert_m or abs(off[2]) > a.max_dz or ang > a.abort_deg:
                    return (f'plate moved {abs(off[0]) * 1000:.0f} mm along, {abs(off[2]) * 1000:.0f} mm in depth, '
                            f'{ang:.0f} deg while going in (arm B camera)')
            if t >= dur and np.max(np.abs(curve(dur) + st['dq'] - q)) < .0015 and np.max(np.abs(v)) < .003:
                return 'in'
            return None

        res, q = self.c.servo(goal_fn, done_fn, vmax=a.approach_vmax, amax=a.follow_amax, kp=6.,
                              fk=self.model.fk, max_time=dur + 8., lower=self.model.lower, upper=self.model.upper)
        return res, (self.tcp_world(q) if res == 'in' else None)

    def back_out(self, gap):
        """Straight back along the gripper axis by `gap` (m)."""
        q0, _ = self.here()
        T = self.tcp_world(q0)
        T[:3, 3] -= T[:3, 2] * gap
        traj = self.planner.plan_cartesian_trajectory(q0, self.T_bw @ T, stage=0)
        return self.move_traj(traj, scale=min(1., float(traj.time[-1]) / (gap / .04)))

    def close(self):
        """Close on the plate. A jaw that stops outside the window (a finger?) opens again at once."""
        a = self.a
        q, g = self.here()
        if self.retry_ref is not None and not hand_retry.confirmed(self, self.link.plate(), self.retry_ref):
            raise RuntimeError('Hand lock changed before closing; jaw stays open')
        try:
            return self.c.close_watch(a.close_target, a.gripper_speed, a.contact_window)
        except RuntimeError as e:
            say(f'JAW PROBLEM: {e}. Opening again.')
            q, g = self.c.snapshot('arm_b')
            self.c.set_start(q, g)
            self.c.acquire()
            self.c.open_jaw(1.0, a.gripper_speed)
            if 'missed the plate' in str(e) and self.retry_ref is None:
                raise MissedPlate('closed next to the plate; the jaw is open again')
            raise RuntimeError('grasp failed; the jaw is open again. Nothing was taken.')

    # ------------------------------------------------------------------ overview camera
    def overview_frames(self, n=1, timeout=8.):
        """n overview point clouds in world: list of (points, camera position)."""
        return self.camera_frames(self.a.overview_topic, n, timeout)

    def camera_frames(self, topic, n=1, timeout=8.):
        """n point clouds of a camera topic, in world: list of (points, camera position)."""
        from perception.scout_map import decode_cloud_xyzrgb
        msgs = []
        sub = self.link.node.create_subscription(PointCloud2, topic, lambda m: msgs.append(m),
                                                 qos_profile_sensor_data)
        end = time.monotonic() + timeout
        while len(msgs) < n and time.monotonic() < end:
            rclpy.spin_once(self.link.node, timeout_sec=.1)
        self.link.node.destroy_subscription(sub)
        if not msgs:
            raise RuntimeError(f'no point cloud on {topic}')
        out = []
        for m in msgs[:n]:
            T = self.link.lookup('world', m.header.frame_id, m.header.stamp)
            out.append((decode_cloud_xyzrgb(m)[0] @ T[:3, :3].T + T[:3, 3], T[:3, 3].copy()))
        return out

    # ------------------------------------------------------------------ 3. Chaewon's scout point clouds
    def load_views(self, dirs):
        """Fuse Chaewon's scout captures (perception.scout_map / tasks.scout_workspace view_* folders: one .npz per
        camera with xyz, T_map_camera and the joint state at that instant) into world points above the table,
        each view with the robot removed using ITS joint state (her robot_candidates). Returns (points, overview
        camera position or None)."""
        from motion_planning.collision_checker import CollisionChecker
        from perception.scout_map import transform_points
        from tasks.scout_workspace import BOUNDS, robot_candidates
        a = self.a
        names = [f'{PREFIX}{arm}_joint{i}' for arm in ('arm_a', 'arm_b') for i in range(6)]
        checker = CollisionChecker(a.urdf, names)
        x0, x1, y0, y1 = BOUNDS[:4]
        out, cam = [], None
        for d in dirs:
            for f in sorted(Path(d).glob('*.npz')):
                with np.load(f, allow_pickle=False) as z:
                    if str(z['map_frame']) != 'world':
                        raise RuntimeError(f'{f}: not captured in world')
                    T = z['T_map_camera']
                    P = transform_points(z['xyz'], T)
                    state = dict(zip(z['state_names'].tolist(), z['state_values'].tolist())) if 'state_names' in z else None
                if 'overview' in f.stem:
                    cam = T[:3, 3].copy()
                keep = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & \
                       (P[:, 2] > a.table_z + a.search_min_h) & (P[:, 2] < a.table_z + a.search_max_h)
                P = P[keep]
                n0 = len(P)
                if state is not None and len(P):
                    P = P[~robot_candidates(P, checker, state, a.robot_tol)]
                say(f'  {Path(d).name}/{f.stem}: {n0:,} points above the table, {n0 - len(P):,} of them robot')
                out.append(P)
        if not out:
            raise RuntimeError(f'no camera captures in {", ".join(map(str, dirs))}')
        return np.vstack(out), cam

    def scout_snapshot(self, folder):
        """All cameras at once, arms still (perception.scout_map capture, Chaewon's), fused."""
        cams = self.a.scan_cameras
        run([sys.executable, '-m', 'perception.scout_map', 'capture', '--with-joint-state', '--cameras', *cams,
             '--out', str(folder)], 'point cloud snapshot: ' + ', '.join(cams))
        return self.load_views([folder])

    def scout_scan(self, folder):
        """Chaewon's taught scan: arm B through her 4 reviewed poses, both wrist cameras at each (she types SCAN)."""
        run([sys.executable, '-u', '-m', 'tasks.scout_workspace', 'scan', '--session', str(folder), '--execute',
             '--reviewed-session', self.a.scout_session, '--capture-only'], "Chaewon's scout scan (4 taught poses)")
        return self.load_views(sorted(Path(folder).glob('view_*')))

    # ------------------------------------------------------------------ 6b. show the plate to the overview camera
    def show_point(self, cam, seat_xy):
        """Where to show the plate to the overview camera: on the line camera -> above the seat."""
        a = self.a
        P0 = np.array([seat_xy[0], seat_xy[1], a.table_z + a.show_h])
        d = P0 - cam
        P = cam + d / np.linalg.norm(d) * min(np.linalg.norm(d), a.show_dist)
        P[2] = max(P[2], a.table_z + a.show_h)
        return P

    def show_plan(self, T_tool0_top, cam, P):
        """Joint move that holds the plate's BOTTOM face towards the overview camera (the gripper is behind the
        plate, so nothing hides the face). Plate centre on the line camera -> point above the seat, at most
        --show-dist from the camera, at least --show-h above the table; gripper axis within 45 deg of the camera
        direction. Returns (trajectory, T_world_tcp goal, gripper-to-camera angle deg, joint travel deg) or raises."""
        a = self.a
        q0, _ = self.c.snapshot('arm_b')
        st_now = self.state()
        u = (cam - P) / np.linalg.norm(cam - P)  # towards the camera
        c_tcp = (np.linalg.inv(self.T_tool0_tcp) @ T_tool0_top)[:3, 3]  # plate centre in the TCP frame
        w0 = np.cross(u, [0., 0, 1])
        w0 = w0 / np.linalg.norm(w0) if np.linalg.norm(w0) > 1e-6 else np.array([1., 0, 0])
        seeds = [q0] + [q0 + np.eye(6)[j] * s for j in (3, 4, 5) for s in (np.pi / 2, -np.pi / 2, np.pi)]
        best = None
        for tilt in (0, 15, 30, 45):
            for k in range(8 if tilt else 1):
                w = np.cos(k * np.pi / 4) * w0 + np.sin(k * np.pi / 4) * np.cross(u, w0)
                z = np.cos(np.radians(tilt)) * u + np.sin(np.radians(tilt)) * w  # TCP z (approach) ~ towards camera
                x0 = np.cross(z, [0., 0, 1])
                x0 = x0 / np.linalg.norm(x0) if np.linalg.norm(x0) > 1e-6 else np.array([1., 0, 0])
                for j in range(12):
                    x = np.cos(j * np.pi / 6) * x0 + np.sin(j * np.pi / 6) * np.cross(z, x0)
                    R = np.column_stack([x, np.cross(z, x), z])
                    F = pg.make_T(R, P - R @ c_tcp)
                    if self.wrist_top(F) > a.max_wrist_z:
                        continue
                    for seed in seeds:
                        try:
                            q = self.ik_world(F, seed)
                        except ValueError:
                            continue
                        cost = np.max(np.abs(q - q0))
                        if best is not None and cost >= best[0]:
                            continue
                        if not self.boxes.clear(
                                {**st_now, **{f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(q)}}):
                            continue
                        best = (cost, q, F, tilt)
            if best is not None and best[0] < np.radians(90):
                break
        if best is None:
            raise RuntimeError('no reachable pose that shows the plate to the overview camera')
        traj = self.planner.plan_joint_trajectory(q0, best[1])
        z_path = np.array([(self.T_wb @ T)[2, 3] for T in traj.tcp])
        dip = min(z_path[0], z_path[-1]) - z_path.min()
        top = max(self.wrist_top(self.T_wb @ T) for T in traj.tcp)
        problems = []
        if dip > .05:
            problems.append(f'the move dips {dip * 100:.0f} cm')
        if top > a.max_wrist_z:
            problems.append(f'wrist rises to {top * 1000:.0f} mm')
        if np.degrees(best[0]) > a.max_travel_deg:
            problems.append(f'joint travel {np.degrees(best[0]):.0f} deg')
        if z_path.min() < a.table_z + .12:
            problems.append(f'TCP goes down to {(z_path.min() - a.table_z) * 1000:.0f} mm above the table')
        if problems:
            raise RuntimeError('show move not safe: ' + '; '.join(problems))
        return traj, best[2], best[3], np.degrees(best[0])

    def grip_fit(self, T_tool0_top, frames, label):
        """Plate pose in the gripper from one set of a camera's point clouds (world; arm B still, bottom face to the
        camera). Returns (T_tool0_top measured, round-end margin, fit, camera distance m) or raises."""
        q, _ = self.c.snapshot('arm_b')
        T_w_tool0 = self.tcp_world(q) @ np.linalg.inv(self.T_tool0_tcp)
        T_pred = pg.bottom_frame(T_w_tool0 @ T_tool0_top)
        c0 = T_pred[:3, 3]
        P = np.vstack([pts[np.linalg.norm(pts - c0, axis=1) < .12] for pts, _ in frames])
        P = pg.voxel(P, .003, mean=True)  # the frames averaged per 3 mm cell
        dist = float(np.linalg.norm(frames[0][1] - c0))
        if len(P) < 150:
            raise RuntimeError(f'{label} sees only {len(P)} points around the plate ({dist:.2f} m away)')
        T_b, q, margin = pg.fit_grip(P, T_pred, self.poly)
        if T_b is None:
            raise RuntimeError(f'{label}: no plate outline ({q})')
        if q['fit'] < self.a.min_overview_fit:
            raise RuntimeError(f'{label}: outline fit only {q["fit"]:.2f}')
        return np.linalg.inv(T_w_tool0) @ pg.top_from_bottom(T_b), margin, q['fit'], dist

    def measure_grip(self, T_est, topic, label, need=3, most=8):
        """Where the plate really sits in the gripper, measured again and again while arm B holds it in front of
        `topic`'s camera, until `need` measurements agree (--grip-spread-mm). Each one is printed and published on
        /handover/grip_error (JSON: centre of the plate from the gripper centre). Returns a dict or raises."""
        a = self.a
        grips, seen, why, r = [], None, '', None
        x_jaw = self.T_tool0_tcp[:3, 0]
        y_len = self.T_tool0_tcp[:3, 1]
        for k in range(most):
            try:
                T, margin, fit, dist = self.grip_fit(T_est, self.camera_frames(topic, 2), label)
            except RuntimeError as e:
                why = str(e)
                say(f'  {k + 1}: {why}')
                continue
            grips.append((T, margin))
            seen = (fit, dist)
            off = (T[:3, 3] - self.T_tool0_tcp[:3, 3]) * 1000
            say(f'  {k + 1}: plate centre {off @ x_jaw:+.1f} mm across the jaw, {off @ y_len:+.1f} mm along the plate '
                f'from the gripper centre (fit {fit:.2f})')
            self.link.grip_pub.publish(String(data=json.dumps(
                {'stage': 'measuring', 'camera': label, 'n': k + 1, 'across_mm': round(float(off @ x_jaw), 1),
                 'along_mm': round(float(off @ y_len), 1), 'fit': round(fit, 2)})))
            r = pg.settle_grips(grips, need)
            if r is not None and r[2] <= a.grip_spread_mm / 1000 and r[3] <= 3.:
                break
        if r is None:
            raise RuntimeError(f'{label}: only {len(grips)} usable measurements ({why or "they disagree on the round end"})')
        T, margin, spread, spread_deg, n = r
        if spread > 2 * a.grip_spread_mm / 1000 or spread_deg > 6.:
            raise RuntimeError(f'{label}: the measurements scatter by {spread * 1000:.1f} mm / {spread_deg:.0f} deg')
        a_t, c_t, dz, tilt = pg.tool_plate(T, self.T_tool0_tcp)
        info = (f'{label} {seen[1]:.2f} m away, {n} measurements within {spread * 1000:.1f} mm, fit {seen[0]:.2f}, '
                f'round end margin {margin:.2f}, {np.linalg.norm(T[:3, 3] - T_est[:3, 3]) * 1000:.0f} mm from the '
                'wrist estimate')
        return {'T': T, 'a': a_t, 'c': c_t, 'dz': dz, 'tilt': tilt, 'margin': margin, 'info': info}

    def grip_with_arm_a_at_engine(self, T_est):
        """Arm A took the seat picture and went back to its start pose; it comes back next to the engine to look. Arm B brings the plate to the edge of
        the engine zone, bottom face towards arm A's camera, and arm A only turns its camera to it (a short move,
        it stays where it is). Returns the measure_grip dict, or raises."""
        a = self.a
        if self.seat_job is not None and not self.seat_job_state().get('captured'):
            say('  waiting until arm A has taken the seat picture...')
            while self.seat_job.poll() is None and not self.seat_job_state().get('captured'):
                self.link.spin(.3)
        # where arm A's camera was for the seat picture (arm A now waits at its start pose and comes back from there)
        cam_a = np.r_[self.seat_xy, self.seat_z + a.seat_view_dist]
        qb0, _ = self.c.snapshot('arm_b')
        toward_b = self.tcp_world(qb0)[:3, 3][:2] - self.seat_xy
        toward_b /= max(np.linalg.norm(toward_b), 1e-6)
        best = None
        for r in (a.zone_r + .12, a.zone_r + .2):          # plate just outside the engine zone, on arm B's side
            for turn in (0, 25, -25, 50, -50):
                c, s_ = np.cos(np.radians(turn)), np.sin(np.radians(turn))
                h = np.array([c * toward_b[0] - s_ * toward_b[1], s_ * toward_b[0] + c * toward_b[1]])
                M = np.r_[self.seat_xy + h * r, max(self.seat_z + .2, a.table_z + a.present_h)]
                u = cam_a - M
                cam = M + u / np.linalg.norm(u) * a.engine_view_dist
                try:
                    traj, F, ang, travel = self.show_plan(T_est, cam, M)
                except RuntimeError:
                    continue
                best = (traj, F, M, cam, travel)
                break
            if best:
                break
        if best is None:
            raise RuntimeError('no pose where arm B can show the plate to arm A next to the engine')
        traj, F, M, cam, travel = best
        say(f'Arm B shows the plate to arm A next to the engine ({traj.time[-1]:.1f} s, {travel:.0f} deg).')
        self.move_traj(traj)
        T_center = self.tcp_world(self.c.snapshot('arm_b')[0]) @ np.linalg.inv(self.T_tool0_tcp) @ T_est
        n_b = F[:3, 2]
        side = np.cross(n_b, [0., 0, 1])
        side /= max(np.linalg.norm(side), 1e-6)
        dirs = [n_b] + [np.cos(np.radians(t)) * n_b + np.sin(np.radians(t)) * w for t in (12, 24)
                        for w in (side, -side, np.array([0., 0, 1]))]
        traj_a, qa, info = self.a_view_plan(T_center[:3, 3], [d / np.linalg.norm(d) for d in dirs],
                                            a.engine_view_dist, (), 'to look at the grip')
        say(f'Arm A turns its camera from the seat to the grip ({info}).')
        self.a_move(traj_a)
        self.link.spin(1.0)
        return self.measure_grip(T_est, RAW_A, "arm A's camera")

    # ------------------------------------------------------------------ 6. in the hand
    def measure_in_hand(self, d_ready, G):
        """How the cover sits in the gripper: SAM3 views now (camera fixed on the tool) + the prediction from the
        tracked plate at the grasp. Returns dict for last_cover_in_hand.yaml, or raises."""
        a, link = self.a, self.link
        # prediction: tracked plate relative to the TCP at the grasp
        T_tool0_p = self.T_tool0_tcp @ np.linalg.inv(G) @ d_ready['T']
        a_pred = T_tool0_p[:3, 0].copy()
        a_pred[2] = 0
        a_pred /= np.linalg.norm(a_pred)
        c_pred = np.array([T_tool0_p[0, 3], T_tool0_p[1, 3], 0.])
        dz_pred = T_tool0_p[2, 3] - (self.T_tool0_tcp[2, 3] - pg.TABLE_INSERTION)
        link.start_clouds()
        link.spin(a.measure_s)
        msgs = link.stop_clouds()
        from perception.plate_tracker import xyz_of
        views = [xyz_of(m) @ self.T_tool0_cam[:3, :3].T + self.T_tool0_cam[:3, 3] for m in msgs if m.width >= 120]
        info = []
        try:
            m = pg.in_hand(views, self.T_tool0_tcp)
        except ValueError as e:
            m = None
            info.append(f'camera: {e}')
        if m is not None:
            say(f'  seen in the gripper ({m["n"]} views): centre x {m["c_tool_m"][0] * 1000:+.1f} y '
                f'{m["c_tool_m"][1] * 1000:+.1f} mm, round end {np.degrees(np.arctan2(m["a_tool"][1], m["a_tool"][0])):+.0f} deg '
                f'(contrast {m["contrast_mm"]:.0f} mm), face {m["dz_m"] * 1000:+.1f} mm vs a table grasp, '
                f'tilt {m["tilt_deg"]:.1f} deg, {m["jaw_offset_mm"]:+.1f} mm along the jaw')
        say(f'  predicted from the tracked plate: centre x {c_pred[0] * 1000:+.1f} y {c_pred[1] * 1000:+.1f} mm, '
            f'round end {np.degrees(np.arctan2(a_pred[1], a_pred[0])):+.0f} deg '
            f'({"checked" if d_ready.get("d_checked") else "NOT checked"} by the free end, margin {d_ready.get("d_margin", 0):.2f}), '
            f'face {dz_pred * 1000:+.1f} mm')
        tilt = None if m is None else round(m['tilt_deg'], 1)
        if m is not None:
            if abs(m['jaw_offset_mm']) > 10 or np.linalg.norm(m['c_tool_m'][:2] - c_pred[:2]) > 0.02:
                info.append('camera view disagrees with the prediction: using the prediction')
                m = None
        if m is None:
            a_use, c_use, dz_use, src = a_pred, c_pred, dz_pred, 'predicted from the tracked plate'
        else:
            clear = m['contrast_mm'] >= 8 and m['agree'] >= .6
            a_use = m['a_tool'] if clear or not d_ready.get('d_checked') else a_pred
            if not clear and a_pred @ m['a_tool'] < 0:
                info.append('round end unclear in the gripper view: using the tracker\'s')
            c_use, dz_use, src = m['c_tool_m'], m['dz_m'], f'seen in the gripper ({m["n"]} views)'
        return {'a_tool': [round(float(v), 6) for v in a_use], 'c_tool_m': [round(float(v), 6) for v in c_use],
                'dz_m': round(float(dz_use), 5), 'time': time.time(), 'source': 'handover', 'tilt_deg': tilt,
                'info': src + ('; ' + '; '.join(info) if info else '')}

    def final_grip(self, hand, m):
        """The grip used for the place: the second camera's (m, from measure_grip) if there is one, checked against
        the wrist camera's; else the wrist camera's. The grab was only rough, so an off-centre or tilted plate is
        normal here: it is measured and the place planner moves (and tilts) the gripper to make up for it."""
        a = self.a
        if m is None:
            if (hand.get('tilt_deg') or 0.) > a.max_wrist_tilt:
                raise RuntimeError(f'cover tilted {hand["tilt_deg"]:.0f} deg in the gripper and only the wrist camera '
                                   'saw it: not placing')
            return {**hand, 'n_tool': [0., 0., -1.], 'time': time.time(),
                    'z_face_m': round(float(self.T_tool0_tcp[2, 3] - pg.TABLE_INSERTION + hand['dz_m']), 5)}
        dc = float(np.linalg.norm(m['c'][:2] - np.array(hand['c_tool_m'][:2])))
        say(f'  second camera: centre x {m["c"][0] * 1000:+.1f} y {m["c"][1] * 1000:+.1f} mm, round end '
            f'{np.degrees(np.arctan2(m["a"][1], m["a"][0])):+.0f} deg, face {m["dz"] * 1000:+.1f} mm vs a table grasp, '
            f'tilt {m["tilt"]:.1f} deg ({m["info"]})')
        if m['tilt'] > a.max_hand_tilt:
            raise RuntimeError(f'cover tilted {m["tilt"]:.0f} deg in the gripper (> {a.max_hand_tilt:.0f}): not placing')
        if dc > a.max_disagree:
            raise RuntimeError(f'second camera and wrist camera disagree by {dc * 1000:.0f} mm about where the '
                               'cover sits in the gripper: not placing')
        dz, note = m['dz'], ''
        if abs(dz - hand['dz_m']) > .004:  # depth is each camera's weak direction: take the higher release
            dz = max(dz, hand['dz_m'])
            note = f'; depth: cameras differ by {abs(m["dz"] - hand["dz_m"]) * 1000:.0f} mm, using the higher release'
        return {**hand, 'a_tool': [round(float(v), 6) for v in m['a']],
                'c_tool_m': [round(float(v), 6) for v in m['c']], 'dz_m': round(float(dz), 5),
                'n_tool': [round(float(v), 6) for v in m['T'][:3, 2]], 'tilt_deg': round(m['tilt'], 1),
                'z_face_m': round(float(self.T_tool0_tcp[2, 3] - pg.TABLE_INSERTION + dz), 5),
                'time': time.time(), 'info': m['info'] + note}

    def place_error(self, T_w_tcp, hand, seat, stage):
        """Offset between the plate's centre and the seat's centre for a gripper pose (world), from the measured
        grip. Printed and published on /handover/grip_error. Returns (x mm, y mm, height mm, yaw deg, tilt deg)."""
        T_tool0_top = pg.tool0_top_frame(hand['a_tool'], hand['c_tool_m'], hand['dz_m'], self.T_tool0_tcp)
        if 'n_tool' in hand:
            T_tool0_top[:3, :3] = pg.frame_with_normal(hand['a_tool'], hand['n_tool'])
        T_seat = pg.make_T(Rotation.from_quat(seat['rotation_xyzw']).as_matrix(), np.array(seat['translation'], float))
        e = pg.place_error(T_seat, T_w_tcp @ np.linalg.inv(self.T_tool0_tcp) @ T_tool0_top)
        say(f'  {stage}: plate centre vs seat centre x {e[0]:+.1f} y {e[1]:+.1f} mm, turned {e[3]:+.1f} deg, '
            f'tilted {e[4]:.1f} deg')
        self.link.grip_pub.publish(String(data=json.dumps(
            {'stage': stage, 'x_mm': round(e[0], 1), 'y_mm': round(e[1], 1), 'height_mm': round(e[2], 1),
             'yaw_deg': round(e[3], 1), 'tilt_deg': round(e[4], 1)})))
        return e

    def check_hand(self, hand):
        if abs(hand['dz_m']) > self.a.max_dz:
            raise RuntimeError(f'cover sits {hand["dz_m"] * 1000:+.0f} mm off a normal grasp depth '
                               f'(> {self.a.max_dz * 1000:.0f}): not placing (no force control)')


def cam_check(ho, a, node, link, cover, py):
    """Arm A calibration check: the cover lies flat on the table. Arm B's camera looks at it from above and
    captures, then arm B moves off to its own side (towards its base), arm A's camera looks at it and captures,
    and arm A goes back. tasks.compare_cameras fits the cover in both captures and prints where arm A's camera
    puts it compared with arm B's. One arm moves at a time."""
    if a.look_at:
        target = np.array(a.look_at, float) / 1000
    elif cover and cover.get('height_mm', 99) < ON_TABLE_MM:
        target = np.r_[np.array(cover['xy_mm'][:2]) / 1000, a.table_z + .013]
    else:
        raise SystemExit('Camera check: put the cover flat on the table (where the overview camera sees it), '
                         'or give --look-at X Y Z (world mm).')
    say(f'\n=== camera check: both wrist cameras look at the cover at x {target[0] * 1000:.0f} '
        f'y {target[1] * 1000:.0f} mm, one arm at a time')
    qb0 = ho.c.snapshot('arm_b')[0].copy()
    traj_b = ho.b_look_down(target, a.check_dist, qb0)
    q_look = traj_b.q[-1]
    say(f'  arm B: camera {a.check_dist * 100:.0f} cm above the cover ({traj_b.time[-1]:.1f} s), capture.')
    # where arm B waits while arm A looks: its start pose if that is out of the way, else its camera above a
    # table spot on its own side (away from arm A's base)
    b_base = ho.T_wb[:3, 3]
    away = np.r_[b_base[:2] - (ho.T_wa[:3, 3][:2] - b_base[:2]) * .3, 0.]
    spots = [None] + [np.r_[xy, a.table_z] for xy in (
        (target[0], b_base[1] - .15), (target[0] - .1, b_base[1] - .25), (b_base[0] + .35, b_base[1]),
        (away[0] + .35, away[1]), (target[0], target[1] - .25))]
    plan = None
    why = []
    for spot in spots:
        link.spin(.3)  # fresh joint feedback: each try plans for a few seconds
        if spot is None:
            qr, traj_r, where = qb0, ho.planner.plan_joint_trajectory(q_look, qb0), 'back to its start pose'
        else:
            try:
                traj_r = ho.b_look_down(spot, .30, q_look)
            except RuntimeError:
                continue
            qr = traj_r.q[-1]
            where = f'to its own side (camera above x {spot[0] * 1000:.0f} y {spot[1] * 1000:.0f} mm)'
        try:
            traj_a, _, info = ho.a_view_plan(target, ho.a_dirs(target[:2]), a.check_dist, [qr], 'above the cover',
                                             b_q=qr)
        except RuntimeError as e:
            why.append(f'B {where}: {e}')
            continue
        plan = (traj_r, qr, where)
        break
    if plan is None:
        raise SystemExit('No way found for arm A to look at the cover with arm B out of its way. Put the cover '
                         'nearer arm A (its base is at y %.0f mm, arm B\'s at y %.0f mm).\n  '
                         % (ho.T_wa[1, 3] * 1000, b_base[1] * 1000) + '\n  '.join(why))
    traj_r, qr, where = plan
    say(f'  then arm B moves {where} ({traj_r.time[-1]:.1f} s).')
    say(f'  then arm A: {info}, capture, back.')
    if not a.execute:
        say('READ ONLY (no --execute): not moving.')
        return
    say('Arm B moves first. Keep clear of both arms.')
    gate(node, '')
    ho.move_traj(traj_b)
    link.spin(1.5)
    text = run([py, 'calibration/capture_view.py', '--camera', 'arm_b_wrist_camera', '--name', 'camcheck_b'],
               "capture with arm B's camera")
    fb = re.search(r'saved (\S+)', text).group(1)
    link.spin(.5)  # fresh joint feedback after the capture
    say(f'Arm B moves {where}.')
    ho.move_traj(ho.planner.plan_joint_trajectory(ho.c.snapshot('arm_b')[0], qr))
    say('Arm A moves now.')
    link.spin(.3)
    traj_a, _, info = ho.a_view_plan(target, ho.a_dirs(target[:2]), a.check_dist, [], 'above the cover')
    ho.a_move(traj_a)
    link.spin(1.5)
    text = run([py, 'calibration/capture_view.py', '--camera', 'arm_a_wrist_camera', '--name', 'camcheck_a'],
               "capture with arm A's camera")
    fa = re.search(r'saved (\S+)', text).group(1)
    link.spin(.5)
    ho.a_park()
    say('Arm B stays where it is now.')
    run([py, '-m', 'tasks.compare_cameras', fb, fa, '--near', f'{target[0] * 1000:.1f}', f'{target[1] * 1000:.1f}',
         '--table-z', str(a.table_z)], 'compare the two cameras')


def direct_table_view(ho, a, node, link, cover, out_dir):
    """Original direct camera move when the overview already sees the cover."""
    target = np.r_[np.array(cover['xy_mm']) / 1000, a.table_z + .01]
    traj_b = ho.b_look_down(target, a.cover_view_h)
    cb, db = stage_curve(traj_b, 0, 1.)
    ho.link.spin(.3)  # refresh after B inverse kinematics
    ca, da = ho.plan_a_to_seat(b_also=[cb(db)]) if not a.skip_seat else (None, None)
    if ca is not None:
        # Run the same preflight before approval and again after the operator wait.
        ho.pair_curves(cb, db, ca, da, 'Cover + seat cameras', zone=False,
                       table_views=True, plan_only=True)
    if not a.execute:
        say(f'READ ONLY: arm B camera {a.cover_view_h * 100:.0f} cm above the cover ({db:.1f} s)'
            + ('' if ca is None else f', arm A camera above the seat ({da:.1f} s)') + '. Not moving.')
        return
    say('Arm B: camera above the cover.' + (' Arm A: camera above the seat.' if ca is not None else '')
        + ' Step back.')
    gate(node, '')
    if ca is not None:
        ho.a_zone = True
        # Never convert stale feedback or a rejected trajectory into sequential motion.
        ho.pair_curves(cb, db, ca, da, 'Cover + seat cameras', zone=False, table_views=True)
        ho.start_seat_job(out_dir)
        say('Arm A: seat picture...')
        while ho.seat_job.poll() is None and not ho.seat_job_state().get('captured'):
            link.spin(.3)
        ho.a_zone = False
        ho.a_park()  # out of arm B's way before the pick and place
        say('Seat match running (1-3 min); arm B waits for it before it places...')
        while ho.seat_job.poll() is None:
            link.spin(.5)
    else:
        ho.move_traj(traj_b)


def table_pick(ho, a, node, link, cover, engine_xy_mm, out_dir, py):
    """The cover is on the table: arm B picks it up and places it (tasks.pick_and_place, the tested table pick),
    while arm A takes the seat picture. Together: arm B's camera goes above the cover while arm A's goes above the
    seat. Arm A captures the seat and parks (the match runs in the background); when the match is done,
    pick_and_place picks and places with arm B (its own Enter, its own check)."""
    if node.count_publishers('/grasp/base_waypoints') == 0:
        # Not running in its own terminal: start it here (stopped again when this run ends).
        how = (f'grasp TCP {a.grasp_tcp_mm:.0f} mm above the table' if a.grasp_tcp_mm
               else f'grasp {a.grasp_depth_mm:+.1f} mm deeper than SAM3 plans')
        say(f'Grasp transformer not running: starting it ({how}).')
        tf_proc = subprocess.Popen(
            [py, 'perception/grasp_oop_documented/grasp_pose_transformer.py', '--ros-args',
             '-p', f'depth_correction_mm:={a.grasp_depth_mm}', '-p', f'tcp_above_table_mm:={a.grasp_tcp_mm}',
             '-p', f'table_z:={a.table_z}'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=lambda: os.nice(10))  # low priority: the arm streaming loops must not miss their 50 ms
        import atexit
        atexit.register(lambda: tf_proc.poll() is None and tf_proc.terminate())
        t0 = time.time()
        while node.count_publishers('/grasp/base_waypoints') == 0 and time.time() - t0 < 20:
            if tf_proc.poll() is not None:
                break
            rclpy.spin_once(node, timeout_sec=.2)
        if node.count_publishers('/grasp/base_waypoints') == 0:
            raise SystemExit('Could not start the grasp transformer. Start it in its own terminal: python3 '
                             'perception/grasp_oop_documented/grasp_pose_transformer.py --ros-args '
                             f'-p depth_correction_mm:={a.grasp_depth_mm}')
    else:
        say('Grasp transformer already running (its own terminal): its own depth_correction_mm is used, '
            f'not --grasp-depth-mm {a.grasp_depth_mm}.')
    lock = None
    seen = bool(cover and cover.get('height_mm', 99) < ON_TABLE_MM)
    if a.table_scan and seen:
        say(f'Overview sees the cover at x {cover["xy_mm"][0]:.0f} y {cover["xy_mm"][1]:.0f} mm: straight to it '
            '(arm B camera above the cover, arm A at the seat), no wrist search.')
    if a.table_scan and not seen:
        from tasks.table_scan import scan
        lock = scan(ho, cover, out_dir, run)
        if not a.execute:
            return
    else:
        direct_table_view(ho, a, node, link, cover, out_dir)
        if not a.execute:
            return
    if not a.skip_seat:
        sj = ho.seat_job_state()
        say('  ' + str(sj.get('message')))
        seat = (yaml.safe_load(open(CAL)) or {}).get('place_fixture')
        if not sj.get('ok') or not seat:
            raise SystemExit('No good seat match. Check ' + str(sj.get('folder')))
        gap = float(np.hypot(*(np.array(engine_xy_mm) - np.array(seat['translation'][:2]) * 1000)))
        if not gap <= 200:  # seat is ~110 mm from the engine blob centre; the blob centre moves with the engine pose (cylinder side). A wrong match is ~800 mm off
            raise SystemExit(f'The matched seat is {gap:.0f} mm from the engine: not placing.')
    link.spin(2.0)  # SAM3 + grasp transformer see the cover from above
    say('\n=== pick and place with arm B (tasks.pick_and_place, camera already above the cover)')
    cmd = [py, '-u', '-m', 'tasks.pick_and_place', '--no-look', '--velocity', str(a.table_velocity),
           '--acceleration', str(a.table_acceleration), '--execute']
    if lock is not None:
        cmd.extend(['--table-z', str(a.table_z), '--table-lock', *map(str, lock.xy), *map(str, lock.axis)])
    say('$ ' + ' '.join(cmd))
    r = subprocess.run(cmd)
    if r.returncode:
        raise SystemExit(f'pick_and_place stopped (exit {r.returncode}).')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--cam-check', action='store_true', help="arm A calibration check: arm B's camera, then arm A's, "
                   'look at the cover on the table; prints where each puts it (tasks.compare_cameras). No pick')
    p.add_argument('--check-dist', type=float, default=.28, help='camera check: camera to the cover (m)')
    p.add_argument('--skip-overview', action='store_true', help='use the last calibration/scene_latest.yaml')
    p.add_argument('--skip-seat', action='store_true', help='engine has not moved: keep the matched seat')
    p.add_argument('--engine-max-move', type=float, default=.30,
                   help='the overview\'s engine must be within this (m) of the last matched seat, else stop')
    p.add_argument('--engine-moved', action='store_true',
                   help='the engine really was moved: no Enter question when the overview engine is far from the last matched seat')
    p.add_argument('--max-match-mm', type=float, default=1.5)
    p.add_argument('--table-scan', action='store_true', help='from HOME: search three corners with B while A measures the seat; never seek a hand')
    p.add_argument('--no-sweep', dest='sweep', action='store_false',
                   help='hand search: do not sweep arm B\'s camera when the overview sees no cover')
    p.add_argument('--sweep-h', type=float, default=.30, help='sweep: look this high above the table (m)')
    p.add_argument('--sweep-wait', type=float, default=4., help='sweep: seconds to look at each spot')
    p.add_argument('--search-tries', type=int, default=6, help='hand search: overview/wrist snapshots before giving up')
    p.add_argument('--hand', action='store_true', help='the cover is in your hand: ignore anything on the table that looks like it')
    p.add_argument('--look-at', type=float, nargs=3, metavar=('X', 'Y', 'Z'), help='skip the search: look here (world mm)')
    # search
    p.add_argument('--background', default='auto', help="Chaewon's environment map (.npz/.ply), 'auto' = newest "
                   "scouting/*/processed, 'none'")
    p.add_argument('--background-m', type=float, default=.02)
    p.add_argument('--search-min-h', type=float, default=.12, help='m above the table')
    p.add_argument('--search-max-h', type=float, default=.70)
    p.add_argument('--max-cluster-cm3', type=int, default=1000,
                   help='search clusters bigger than this (cm^3) are ranked last: a parked arm, not a hand')
    p.add_argument('--robot-tol', type=float, default=.04)
    p.add_argument('--min-voxels', type=int, default=40)
    p.add_argument('--overview-topic', default='/overview_camera/zed_node/point_cloud/cloud_registered')
    p.add_argument('--scan-cameras', nargs='+', default=['overview_camera', 'arm_a_wrist_camera', 'arm_b_wrist_camera'],
                   help="cameras fused for the search snapshot (Chaewon's scout_map capture)")
    p.add_argument('--scout-session', help="reviewed preview of Chaewon's taught scan (tasks.scout_workspace scan "
                   'without --execute); then a second search try runs her 4-pose scan')
    p.add_argument('--look-distance', type=float, default=.40, help='camera to your hand (m)')
    p.add_argument('--look-elevation', type=float, default=40., help='deg above horizontal')
    # follow
    p.add_argument('--hand-ik-retry', action='store_true',
                   help='--hand only: stop on stable IK failure, check alternate wrist poses and ask before aligning')
    p.add_argument('--standoff', type=float, default=.18, help='fingertips to the plate face while following (m)')
    p.add_argument('--still-s', type=float, default=2.0)
    p.add_argument('--watch-dist', type=float, default=.30,
                   help='lock-on: camera this far from the plate centre while the plate is too tilted to grasp (m)')
    p.add_argument('--watch-smooth', type=float, default=.5,
                   help='0-1: share of each new plate position used (lower = smoother, slower)')
    p.add_argument('--hold-s', type=float, default=.8,
                   help='tracker gap shorter than this: keep going to the last goal instead of braking (s)')
    p.add_argument('--lock-after', type=float, default=.5,
                   help='follow: plate still this long -> arm B goes to its averaged pose and stays there (s)')
    p.add_argument('--lock-mm', type=float, default=10., help='... until the plate moves more than this')
    p.add_argument('--lock-deg', type=float, default=8.)
    p.add_argument('--retarget-mm', type=float, default=4., help='approach: new goal only if the averaged plate pose '
                                                                 'is this far from the current one')
    p.add_argument('--follow-mps', type=float, default=.12, help='TCP speed cap while following (m/s)')
    p.add_argument('--follow-vmax', type=float, default=.35, help='joint speed cap (rad/s)')
    p.add_argument('--follow-amax', type=float, default=.8)
    p.add_argument('--follow-time', type=float, default=180.)
    p.add_argument('--lost-s', type=float, default=6., help='plate not seen this long while following -> search again')
    p.add_argument('--max-tilt', type=float, default=50., help='plate face tilt from horizontal (deg)')
    p.add_argument('--max-jump', type=float, default=.6, help='largest joint change for one new target (rad)')
    p.add_argument('--box', type=float, nargs=6, default=[.15, 1.38, .15, 1.56, .23, .80], metavar=('XMIN', 'XMAX',
                   'YMIN', 'YMAX', 'ZMIN', 'ZMAX'), help='while following, the TCP stays in here (world m)')
    p.add_argument('--min-grasp-h', type=float, default=.10, help='plate face at least this high above the table (m)')
    p.add_argument('--max-wrist-z', type=float, default=.85)
    p.add_argument('--frame-margin', type=float, default=.03,
                   help='closest any arm part may get to the overhead frame beams (m, box check from the URDF)')
    p.add_argument('--grasp-fit', type=float, default=.6, help='tracker outline fit needed to grasp')
    # approach + grasp
    p.add_argument('--pre-gap', type=float, default=.06)
    p.add_argument('--approach-mps', type=float, default=.05)
    p.add_argument('--approach-vmax', type=float, default=.2)
    p.add_argument('--insert-mps', type=float, default=.025)
    p.add_argument('--abort-move-m', type=float, default=.015, help='plate moves more during the approach -> follow again')
    p.add_argument('--abort-deg', type=float, default=10., help='the same for turning, approach and insertion')
    p.add_argument('--abort-insert-m', type=float, default=.015, help='plate moves more along its length while going '
                   'in -> back out (arm A measures afterwards where it was grabbed)')
    p.add_argument('--slide-in-m', type=float, default=.010, help='going in: follow the plate sideways up to this far, '
                   'until the fingertips reach it')
    p.add_argument('--abort-jaw-m', type=float, default=.004, help='while the fingertips pass the face: plate more '
                   'than this off across the jaw -> back out (the open jaw has only ~5 mm on each side)')
    p.add_argument('--grasp-offset', type=float, default=.015, help='grasp this far from the centre, away from the hand')
    p.add_argument('--insertion', type=float, default=pg.GRASP_INSERTION,
                   help='TCP below the plate face, m (the fingertips reach 18.75 mm past the TCP). -0.0058 = as deep as '
                        'the table pick; default 0; was 0.007, which put the fingertips ~13 mm out below the plate')
    p.add_argument('--max-opening', type=float, default=.080)
    # jaw values measured on the cover by Chaewon (tasks.full_grasp / tasks.pick_and_place)
    p.add_argument('--close-target', type=float, default=.82)
    p.add_argument('--contact-window', type=float, nargs=2, default=[.83, .90])
    p.add_argument('--gripper-speed', type=float, default=.1)
    p.add_argument('--streamlined', action='store_true',
                   help='like tasks.full_grasp --streamlined: press Enter once; then search moves, follow, approach '
                        'and close run without Enter. "Let go" + Enter after the close still applies.')
    p.add_argument('--follow-drop', type=float, default=.10,
                   help='plate held too high: arm B still follows, up to this far (m) below the usual pose to keep '
                        'the wrist under --max-wrist-z. It never grasps from there: lower the plate.')
    p.add_argument('--ignore-xy', nargs='*', default=['40,75', '992,1680', '1516,1100', '290,680'],
                   metavar='X,Y', help='world mm of fixed things the search keeps taking for a hand (table corner, '
                   'fixed objects). Give --ignore-xy with nothing to use none.')
    p.add_argument('--ignore-r', type=float, default=.10, help='radius around each --ignore-xy (m)')
    p.add_argument('--release-wait', type=float, default=0., help='s to wait for you to let go instead of Enter')
    p.add_argument('--measure-s', type=float, default=4.)
    p.add_argument('--max-hand-tilt', type=float, default=10., help='cover tilted more than this in the gripper (deg, '
                   'second camera) -> not placing. Less is made up for by tilting the gripper')
    p.add_argument('--max-wrist-tilt', type=float, default=8., help='the same when only the wrist camera measured it')
    p.add_argument('--grip-spread-mm', type=float, default=3., help="arm A's repeated grip measurements must agree")
    p.add_argument('--max-plan-error-mm', type=float, default=3., help='planned plate centre vs seat centre')
    p.add_argument('--max-dz', type=float, default=.008)
    p.add_argument('--grip-check', choices=['arm_a', 'overview', 'wrist'], default='arm_a',
                   help="second look at the grip: arm A's camera from over the engine (else overview), overview only, "
                        "or arm B's wrist camera only")
    p.add_argument('--require-overview', action='store_true', help='stop if the second camera cannot measure the grip')
    # arm A
    p.add_argument('--zone-r', type=float, default=.30, help='engine zone radius (m): arm A\'s while it works there')
    p.add_argument('--seat-view-dist', type=float, default=.30, help="arm A's camera above the seat (m)")
    p.add_argument('--cover-view-h', type=float, default=.25, help="table pick: arm B's camera above the cover (m)")
    p.add_argument('--table-velocity', type=float, default=1., help='table pick: pick_and_place --velocity')
    p.add_argument('--grasp-depth-mm', type=float, default=14.,
                   help='table pick: fingertips this much deeper than SAM3 plans (grasp transformer depth_correction_mm; '
                        'was 3.0; 12/18: even 8 left the TCP 22 mm above the table on a 14 mm cover, only the rim was gripped). '
                        'Max 15. pick_and_place prints the planned TCP height and still refuses a grasp below the table')
    p.add_argument('--grasp-tcp-mm', type=float, default=19.,
                   help='table pick: grasp TCP this high above the table top, whatever SAM3 says about the cover top '
                        '(12/18: 16-21 mm gripped well and placed cleanly, 10 mm hit the engine with the gripper, 22 mm '
                        'caught only the rim). 0 = use --grasp-depth-mm instead. 8-35')
    p.add_argument('--table-acceleration', type=float, default=1.6)
    p.add_argument('--engine-view-dist', type=float, default=.38,
                   help="parallel: arm A's camera to the plate shown next to the engine (m; closer brings the arms "
                        "too near each other)")
    p.add_argument('--arm-gap', type=float, default=.05, help='closest the two arms (collision boxes) may come (m)')
    p.add_argument('--velocity-a', type=float, default=.4, help='arm A joint speed (rad/s)')
    p.add_argument('--present-h', type=float, default=.30, help='plate height above the table for the grip check (m)')
    p.add_argument('--show-dist', type=float, default=.8, help='plate at most this far from the overview camera (m)')
    p.add_argument('--show-h', type=float, default=.30, help='plate at least this high above the table (m)')
    p.add_argument('--min-overview-fit', type=float, default=.5)
    p.add_argument('--max-disagree', type=float, default=.030, help='second camera vs wrist camera grip estimate (m); '
                   'the second camera is the one used')
    # place
    p.add_argument('--velocity', type=float, default=.5)
    p.add_argument('--acceleration', type=float, default=.80)
    p.add_argument('--descent-velocity', type=float, default=.1)
    p.add_argument('--table-z', type=float, default=.082)
    p.add_argument('--no-check', action='store_true')
    p.add_argument('--urdf', default='urdf/cell_robotiq.urdf')
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--max-travel-deg', type=float, default=120.)
    p.add_argument('--max-look-travel-deg', type=float, default=70.,
                   help='arm B turning its camera to a hand/target: refuse bigger joint moves')
    p.add_argument('--max-look-base-deg', type=float, default=45.,
                   help='arm B turning its camera to a hand/target: refuse a bigger turn of the base joint')
    a = p.parse_args()
    if a.hand_ik_retry and (not a.hand or a.cam_check or a.streamlined or a.skip_seat):
        p.error('--hand-ik-retry requires --hand, seat capture and manual confirmation')
    if a.table_scan:
        if a.max_wrist_z > .920:
            p.error('--table-scan wrist ceiling cannot exceed 0.920 m')
        if (a.hand or a.cam_check or a.look_at or a.skip_seat or a.skip_overview
                or a.streamlined or a.scout_session):
            p.error('--table-scan requires both arms, fresh overview and seat, and no hand or other search mode')
        if not all(np.isfinite(v) and v > 0 for v in (a.max_wrist_z, a.arm_gap, a.frame_margin, a.zone_r,
                a.cover_view_h, a.max_look_base_deg, a.max_look_travel_deg, a.max_travel_deg, a.table_z)):
            p.error('Positive finite camera and clearance limits required')
    if not 0 <= a.grasp_depth_mm <= 15:
        p.error('--grasp-depth-mm must be 0-15 (the grasp transformer refuses more)')
    if a.execute and not sys.stdin.isatty():
        p.error('Physical execution requires an interactive terminal')
    if not 0 <= a.close_target <= a.contact_window[0] <= a.contact_window[1] < .99 or not 0 < a.gripper_speed <= .2:
        p.error('Invalid jaw parameters')
    if a.streamlined and not a.execute:
        p.error('--streamlined requires --execute')
    if not 0 < a.watch_smooth <= 1 or not .15 <= a.watch_dist <= .45 or not 0 <= a.hold_s <= 2:
        p.error('--watch-smooth 0-1, --watch-dist 0.15-0.45 m, --hold-s 0-2 s')
    if not 0 <= a.follow_drop <= .15:
        p.error('--follow-drop must be 0-0.15 m')
    try:
        a.ignore_xy = [np.array([float(v) for v in s.split(',')]) / 1000 for s in a.ignore_xy]
        assert all(len(v) == 2 for v in a.ignore_xy)
    except (ValueError, AssertionError):
        p.error('--ignore-xy takes X,Y pairs in mm, e.g. --ignore-xy 40,75 992,1680')
    a.urdf = str(Path(a.urdf).resolve())
    limits = MotionLimits(a.velocity, a.acceleration, 1.)
    model = RobotKinematics(a.urdf, 'arm_b_base', 'arm_b_tcp')
    limits.check_urdf(a.urdf, model.names)
    planner = TrajectoryPlanner(model, a.velocity, a.acceleration)
    py = sys.executable
    out_dir = Path(time.strftime('handover_runs/%m%d_%H%M%S'))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)['arms']

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('handover')
    link = Link(node)
    holding = False
    try:
        # 0. checks
        problems = preflight(link)
        if a.table_scan and node.count_publishers('/grasp/object_cloud') != 1:
            problems.append('Table scan needs exactly one SAM3 /grasp/object_cloud publisher')
        for pr in problems:
            say('PROBLEM: ' + pr)
        if problems:
            raise SystemExit('Fix the problems above, then run this again.')
        if JAW_B not in link.joints:
            raise SystemExit('No arm_b jaw on /joint_states. Is the model terminal running?')
        if link.joints[JAW_B] < .99:
            if a.table_scan:
                raise SystemExit('Table scan requires an already open Arm B jaw at HOME.')
            if not a.execute:
                raise SystemExit(f'arm_b jaw at {link.joints[JAW_B]:.3f}, not open. Run with --execute to open it.')
            open_jaw_now(node, cfg, link.joints, ask=True)
        say('Cameras, SAM3, plate tracker, place planner running; jaw open.')

        # 1. overview: engine yes, cover on the table no
        if not a.skip_overview:  # camera only, no motion: also in read-only mode
            run([py, 'calibration/scene_locate.py', '--capture', '--allow-no-cover']
                + (['--table-z', str(a.table_z)] if a.table_scan else []), 'overview: find the engine')
        scene = yaml.safe_load(open(SCENE)) if os.path.exists(SCENE) else {}
        if not scene.get('engine'):
            if not a.cam_check:
                raise SystemExit('The overview did not find the engine (calibration/scene_locate.py --capture).')
            say('  (no engine found: not needed for the camera check)')
            scene['engine'] = {'xy_mm': [-10000., -10000.]}  # far away: no engine zone
        cover = scene.get('cover')
        on_table = bool(cover and cover.get('height_mm', 99) < ON_TABLE_MM) and not a.hand
        if a.hand and cover:
            say(f'--hand: ignoring the cover-like thing on the table at x {cover["xy_mm"][0]:.0f} y {cover["xy_mm"][1]:.0f} mm.')
        engine_xy = scene['engine']['xy_mm']  # (not 'e': 'except ... as e' would delete it)
        if a.table_scan:
            from tasks.table_lock import inside
            if len(engine_xy) != 2 or not inside(np.asarray(engine_xy, float) / 1000):
                raise SystemExit('Invalid engine location in overview')
        # Safety: the overview can take a person (arm + hand + plate seen from above) for the engine; arm A then
        # goes "above the engine", i.e. to your hand (12/11 00:52: engine x 1220 y 618, really ~x 895 y 1162).
        # The engine is bolted down: it must be near the last matched seat unless you say it moved.
        last = (yaml.safe_load(open(CAL)) or {}).get('place_fixture') if os.path.exists(CAL) else None
        if last and not a.cam_check:
            lx, ly = np.array(last['translation'][:2]) * 1000
            off = float(np.hypot(engine_xy[0] - lx, engine_xy[1] - ly))
            if off > a.engine_max_move * 1000 and not a.engine_moved:
                # Arm A goes wherever the overview puts the engine. If that is a person or an arm reaching in (12/11:
                # 'engine' at x 1220 y 618, really ~x 895 y 1162), arm A would go there: so a big move is confirmed
                # by you (look at the picture), not silently accepted. --engine-moved skips the question.
                say(f'\nCHECK: the overview puts the engine at x {engine_xy[0]:.0f} y {engine_xy[1]:.0f} mm, {off:.0f} mm '
                    f'from where the seat was last matched (x {lx:.0f} y {ly:.0f}). Look at '
                    f'{os.path.join(scene.get("folder", "calibration/captures"), "scene.jpg")}: is the ORANGE part '
                    'the engine (not a person or arm)? Arm A will take the new seat picture there.')
                if not a.execute:
                    say('READ ONLY: with --execute you confirm this with Enter.')
                else:
                    say('Enter = yes, the engine was moved there; anything else = stop.')
                    gate(node, '')
        if a.table_scan:
            say('Table mode. Cover seen by the overview: straight to it. Not seen: arm B searches with its wrist '
            'camera while arm A measures the seat. No hand fallback.')
        elif on_table:
            say(f'Engine at x {engine_xy[0]:.0f} y {engine_xy[1]:.0f} mm; the cover is ON THE TABLE at x {cover["xy_mm"][0]:.0f} '
                f'y {cover["xy_mm"][1]:.0f} mm -> table pick by arm B, seat picture by arm A at the same time.')
        else:
            say(f'Engine at x {engine_xy[0]:.0f} y {engine_xy[1]:.0f} mm; no cover on the table -> it must be in '
                'someone\'s hand.')

        # 2. seat
        if not a.table_scan:
            say('Arm A takes the seat picture first and goes back to its start pose; then arm B follows and grasps on '
                'its own; then arm A comes back and measures the grip.')
        seat = (yaml.safe_load(open(CAL)) or {}).get('place_fixture')
        if not seat:
            seat = {'translation': [engine_xy[0] / 1000, engine_xy[1] / 1000, a.table_z + .10]}  # rough, until arm A matches it

        ho = Handover(a, link, model, planner, limits)
        c = ho.controller(cfg)
        q_now, _ = c.snapshot('arm_b')
        ho.out_dir = out_dir
        ho.seat_xy = np.array(engine_xy, float) / 1000
        ho.seat_z = float(seat['translation'][2])
        if a.cam_check:
            cam_check(ho, a, node, link, cover, py)
            return
        if on_table or a.table_scan:
            table_pick(ho, a, node, link, cover, engine_xy, out_dir, py)
            return
        old = []
        if link.msg is not None and link.msg.get('v', 1) < 2:
            old.append('the plate tracker')
        if node.count_publishers('/place/features') == 0:
            old.append('the place planner')
        if old:
            raise SystemExit('Still running old code: ' + ' and '.join(old) + '. In that terminal: Ctrl+C, then start it '
                             'again (after git pull). Then run this again.')
        if a.execute:  # from here the place planner treats the cover as handed over (no table views, nothing learned)
            ho.alive()
        if a.streamlined:
            say('\nSTREAMLINED: Enter lets arm A take the seat picture (it then goes back to its start pose), and arm B '
                'search for you, follow the plate, come in and close WITHOUT more '
                'Enter prompts (Enter during follow/approach still stops it). After the close you still confirm '
                'that you let go. Hold the plate up now, top face to the robot, by one END. Hand on the E-stop.')
            gate(node, '')
        # Arm A first, alone: seat picture, then it waits above the engine for the grip check. Arm B never
        # follows while arm A moves (the paired stream is where the stale-feedback stops happened).
        if a.execute and not a.skip_seat:
            say('\n=== arm A: camera above the engine for the seat picture (arm B holds still)')
            if not a.streamlined:
                gate(node, '')
            try:
                ho.seat_first(out_dir)
            except RuntimeError as e:
                if 'stopped' in str(e).lower() or 'stale' in str(e).lower() or 'deadline' in str(e).lower():
                    raise
                raise SystemExit(f'Arm A cannot take the seat picture: {e}.')

        # 3. search
        def sweep_points():
            """Hand-height spots on arcs around arm B's base (+x = over the table), serpentine order, outside the
            engine zone and inside the work area: arm B turns its camera to each in turn."""
            base, pts = ho.T_wb[:2, 3], []
            for k, r in enumerate((.55, .80)):
                angs = range(-60, 61, 20) if k % 2 == 0 else range(60, -61, -20)
                for ang in angs:
                    xy = base + r * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
                    if not (.30 <= xy[0] <= 1.50 and .10 <= xy[1] <= 1.55):
                        continue
                    if ho.seat_xy is not None and np.linalg.norm(xy - ho.seat_xy) < a.zone_r + .10:
                        continue
                    pts.append(np.r_[xy, a.table_z + a.sweep_h])
            return pts

        for attempt in range(a.search_tries):
            sweep = False
            # SAM3 runs at ~1 Hz: give the tracker a few seconds before searching with the point clouds
            if link.plate() is not None or (attempt == 0 and not a.look_at and ho.wait_lock(4.) is not None):
                say('The wrist camera already sees the plate.')
                break
            if not a.look_at:
                where = 'about x 1100 y 650 mm, 20-30 cm above the table'
                try:  # where arm B's wrist camera looks NOW (it depends on the start pose): 30 cm in front of it
                    T_c = T_of(link.buf.lookup_transform('world', CAM_OPT, Time(), timeout=Duration(seconds=.5)))
                    pt = T_c[:3, 3] + .3 * T_c[:3, 2]
                    where = f'about x {pt[0] * 1000:.0f} y {pt[1] * 1000:.0f} z {pt[2] * 1000:.0f} mm, 30 cm in front of it'
                except Exception:
                    pass
                say('  arm B\'s wrist camera does not see the plate. Easiest: hold it in front of that camera '
                    f'({where}, top face to the camera).')
                # arm B's look-at moves are often refused (overhead beam, travel limits), so give the person
                # time to bring the plate to where the camera already looks before searching with the clouds
                wait_s = 5. if attempt == 0 else 2.  # short: the overview + wrist search below is the main way
                say(f'  waiting {wait_s:.0f} s for the plate there (arm B does not move)...')
                if ho.wait_lock(wait_s) is not None or link.plate() is not None:
                    say('The wrist camera sees the plate.')
                    break
            if a.look_at:
                targets = [np.array(a.look_at) / 1000]
                say(f'Looking at the given point x {a.look_at[0]:.0f} y {a.look_at[1]:.0f} z {a.look_at[2]:.0f} mm.')
            else:
                say('\n=== search: the cover is not on the table; looking for a hand holding it (point clouds)')
                link.spin(.5)
                if attempt == 1 and a.scout_session:  # the snapshot found no plate: Chaewon's full taught scan
                    say('Running the taught scout scan; arm B moves through 4 poses. Stand still, plate held up.')
                    P, cam = ho.scout_scan(out_dir / 'scout')
                else:
                    P, cam = ho.scout_snapshot(out_dir / f'snapshot_{attempt}')
                if cam is None:
                    cam = ho.overview_frames(1)[0][1]
                cands = find_person(P, a, scene, None, a.urdf, out_dir, cam)
                for k, cd in enumerate(cands[:4]):
                    t = cd['target'] * 1000
                    pl = cd['plate']
                    say(f'  cluster {k + 1}: {cd["n"]} cm^3, look at x {t[0]:.0f} y {t[1]:.0f} z {t[2]:.0f} mm'
                        f'{", reaches in from outside (an arm)" if cd["touches_edge"] else ""}'
                        + (f', PLATE seen at its tip ({pl["length_mm"]:.0f} x {pl["width_mm"]:.0f} mm, flat)' if pl else
                           ', no plate visible at its tip'))
                if not any(cd['plate'] is not None for cd in cands) and a.sweep:
                    targets = sweep_points()
                    say(f'  the overview sees no cover in a hand: arm B sweeps its camera over {len(targets)} spots '
                        f'around the table, {a.sweep_h * 100:.0f} cm up (stops as soon as it sees the cover)')
                    sweep = True
                elif not cands:
                    say('  nothing found above the table. Hold the plate up where the cameras see it '
                        f'({a.search_min_h * 100:.0f}-{a.search_max_h * 100:.0f} cm above the table) and wait.')
                    link.spin(5.)
                    continue
                if cands:
                    say(f'  saved {getattr(find_person, "last_ply", out_dir)} (open in RViz/MeshLab to check)')
                # a plate seen at the tip of a cluster wins, even a big one (a person's arm reaching in with the
                # plate is 1500-2000 cm^3), unless that cluster is at arm A (its parked arm looked like that)
                try:
                    tip_a = (ho.T_wa @ ho.model_a.fk(ho.qa()))[:3, 3]
                except Exception:
                    tip_a = np.array([np.inf, np.inf, 0.])  # unknown: treat no cluster as arm A
                cands.sort(key=lambda cd: not (cd['plate'] is not None and
                                               (tip_a is None or np.linalg.norm(cd['target'][:2] - tip_a[:2]) > .35)))
                if not sweep:
                    targets = [cd['target'] for cd in cands[:3]]
            locked = None
            gated = False
            for target in targets:
                # The blocking cloud search or a previous IK attempt can outlast
                # the feedback age limit. Process pending callbacks before reading.
                link.spin(.3)
                q_now, _ = c.snapshot('arm_b')
                dist_used, elev_used = a.look_distance, a.look_elevation
                wrist_only = False
                try:
                    traj, travel, problems = ho.look_plan(target, q_now)
                except RuntimeError as err:  # e.g. no IK for any camera pose there: try the wrist turn below
                    say(f'  x {target[0] * 1000:.0f} y {target[1] * 1000:.0f} z {target[2] * 1000:.0f} mm: {err}')
                    traj, travel, problems = None, 0., [str(err)]
                if traj is not None and problems and all(p.startswith('wrist rises') or 'overhead frame' in p or 'other arm' in p
                                    for p in problems):
                    # only the overhead frame (or arm A) is in the way: a closer or flatter (lower) camera view
                    for d2, e2 in ((.34, a.look_elevation), (.30, a.look_elevation), (.27, a.look_elevation),
                                   (.34, 30.), (.30, 30.), (.27, 30.)):
                        if d2 > a.look_distance:
                            continue
                        try:
                            t2, tr2, pr2 = ho.look_plan(target, q_now, d2, e2)
                        except RuntimeError as err:  # no IK for that view: try the next one
                            say(f'  view {d2 * 100:.0f} cm, {e2:.0f} deg up: {err}')
                            continue
                        if pr2:
                            say(f'  view {d2 * 100:.0f} cm, {e2:.0f} deg up: ' + '; '.join(pr2))
                        if not pr2:
                            traj, travel, problems, dist_used, elev_used = t2, tr2, pr2, d2, e2
                            break
                if traj is not None:
                    say(f'Camera {dist_used * 100:.0f} cm ({elev_used:.0f} deg up) from x {target[0] * 1000:.0f} y {target[1] * 1000:.0f} '
                        f'z {target[2] * 1000:.0f} mm: joint move {traj.time[-1]:.1f} s, largest joint travel {travel:.0f} deg. '
                        'NOT collision checked.')
                if problems:
                    say('  not moving there: ' + '; '.join(problems))
                    # the full camera move is refused (beam, travel, base turn): turn only the wrist (joints 3-5,
                    # the table-scan wrist planner) so the camera points at the hand from where arm B is
                    try:
                        from tasks.table_scan import wrist_view
                        tcp_cam = np.linalg.inv(ho.T_c_tcp)
                        lim = np.radians(min(70., a.max_look_travel_deg, a.max_travel_deg))
                        _, traj, peak, miss, _ = wrist_view(ho, lambda q: ho.tcp_world(q) @ tcp_cam, target,
                                                            q_now, q_now, lim, ho.state())
                    except (ValueError, RuntimeError) as err:
                        say(f'  wrist-only turn: {err}')
                        continue
                    wrist_only, problems = True, []
                    say(f'  wrist-only turn instead: {traj.time[-1]:.1f} s, camera {miss:.0f} deg off the target, '
                        f'wrist top {peak * 1000:.0f} mm')
                if not a.execute:
                    say('READ ONLY (no --execute): not moving.')
                    raise SystemExit(0)
                if not sweep:
                    say('Arm B will turn its camera towards your hand.')
                if not a.streamlined and not gated:
                    if sweep:
                        say('Arm B sweeps its camera around the table now (each move checked). Stand clear of it.')
                    gate(node, '')
                    gated = sweep
                ho.move_traj(traj, scale=min(1., .24 / a.velocity) if (wrist_only or sweep) else 1.)
                say('Looking for the plate (SAM3 + tracker)...')
                locked = ho.wait_lock(a.sweep_wait if sweep else 12.)
                if locked is not None:
                    break
                say('  the wrist camera does not see the plate there.')
            if locked is not None or link.plate() is not None:
                break
        else:
            raise SystemExit(f'Could not find the plate in {a.search_tries} tries. Hold it where the wrist camera sees it, or use '
                             '--look-at X Y Z (mm).')

        d = link.plate()
        if d is None:
            d = ho.wait_lock(5.)
        if d is None:
            raise SystemExit('Plate lost again. Run again.')
        say(f'Plate found: hand {d["hand"]}, tilt {d["tilt_deg"]:.0f} deg, camera {d["cam_dist_m"] * 100:.0f} cm away.')
        if not a.execute:
            q_now, _ = c.snapshot('arm_b')
            r = ho.target_q(d['T'], d['hand'], a.standoff, q_now, cap=True)
            say('Follow target: ' + ('joint (deg) ' + str(np.round(np.degrees(r[0]), 1).tolist()) if r[0] is not None
                                     else 'not reachable: ' + r[1])
                + (f' (following from below, no grasp: {ho.capped})' if r[0] is not None and ho.capped else ''))
            if a.hand_ik_retry:
                if hand_retry.stable(a, d, hand_retry.now(ho)):
                    try:
                        hand_retry.plan(ho, d)
                    except ValueError as exc:
                        say(str(exc))
                else:
                    say('No stable hand track for alternate IK preview.')
            say('READ ONLY (no --execute): not moving.')
            return

        # 4/5. follow until still, approach, insert, close
        # (arm A already took the seat picture and waits above the engine: arm B follows on its own)
        say('\n=== follow: arm B keeps its distance and follows the plate. Hold it by one END, top face to the robot. '
            f'Hold still {a.still_s:.0f} s and it comes to take it. Enter stops the arm.')
        if not a.streamlined:
            gate(node, '')
        searches = misses = refused = 0
        while True:
            res, q = ho.follow()
            say(f'Follow ended: {res}.')
            if res in ('abort', 'timeout', 'joint limit'):
                raise SystemExit(f'Stopped ({res}). The jaw is open; nothing was taken.')
            if res == 'lost':
                searches += 1
                if searches > 3:
                    raise SystemExit('Plate lost too often. Run again.')
                say('Plate lost: hold it where the camera saw it last; waiting 10 s...')
                if ho.wait_lock(10.) is None:
                    raise SystemExit('Plate not found again. Run again (the search starts from the overview).')
                continue
            res, d_ready = ho.approach()
            say(f'Approach: {res}.')
            if res.startswith('cannot come in'):
                refused += 1
                if refused >= 5:
                    raise SystemExit('Arm B cannot come in from there (see the reason above). Nothing was taken. Hold '
                                     'the plate somewhere else or flatter, then run again.')
                link.spin(2.)  # give the person time to change how they hold it
            if ho.retry_ref is not None and res != 'ready':
                raise SystemExit(f'Alternate approach stopped ({res}). Inspect before any further movement.')
            if res == 'abort':
                ho.back_out(.05)
                raise SystemExit('Stopped. Nothing was taken.')
            if res != 'ready':
                continue  # it moved: back to following (the follow target is further out)
            res, G = ho.insert(d_ready)
            say(f'Insert: {res}.')
            if ho.retry_ref is not None and res != 'in':
                raise SystemExit(f'Alternate insertion stopped ({res}). Inspect before any further movement.')
            if res != 'in':
                ho.back_out(.06)
                if res == 'abort':
                    raise SystemExit('Stopped. Nothing was taken.')
                continue
            try:
                g = ho.close()
            except MissedPlate as e:
                misses += 1
                ho.back_out(.06)
                if misses >= 3:
                    raise SystemExit(f'Missed the plate {misses} times. Stopped; the jaw is open.')
                say(f'{e}. Backed out; trying again ({misses}/3). Keep holding it.')
                continue
            holding = True
            say(f'Closed on the plate (jaw {g:.3f}).')
            break

        # 6. let go, then measure it in the gripper
        if a.release_wait > 0:
            say(f'I have the plate. LET GO and take your hand away ({a.release_wait:.0f} s).')
            link.spin(a.release_wait)
        else:
            say('I have the plate. LET GO, take your hand away, then press Enter.')
            ho.alive(600.)
            gate(node, '')
        ho.alive(600.)
        say('Measuring how the cover sits in the gripper, wrist camera first...')
        hand = ho.measure_in_hand(d_ready, G)
        say(f'  wrist estimate: {hand["info"]}')
        ho.back_out(.08)

        # 6b. measure the grip with a second camera: arm A's (close), else the overview's
        T_est = pg.tool0_top_frame(hand['a_tool'], hand['c_tool_m'], hand['dz_m'], ho.T_tool0_tcp)
        modes = {'arm_a': ['arm_a', 'overview'], 'overview': ['overview'], 'wrist': []}[a.grip_check]
        if 'arm_a' in modes:
            # arm A is over the engine: it looks at the grip from there (arm B brings the plate to the zone's edge)
            if ho.seat_xy is not None:
                modes[modes.index('arm_a')] = 'arm_a_engine'
            else:
                modes.remove('arm_a')
        if modes:
            say('Next: the grip is measured with ' + ' (else '.join(
                {'arm_a_engine': "arm A's camera (from over the engine)",
                 'overview': 'the overview camera'}[m] for m in modes)
                + ')' * (len(modes) - 1) + '. Step back from the robot.')
            ho.alive(600.)
            gate(node, '')
        measured = None
        for mode in modes:
            try:
                if mode == 'arm_a_engine':
                    measured = ho.grip_with_arm_a_at_engine(T_est)
                else:
                    cam = ho.overview_frames(1)[0][1]
                    traj, F, ang, travel = ho.show_plan(T_est, cam, ho.show_point(cam, np.array(seat['translation'][:2])))
                    say(f'Showing the plate to the overview camera: {traj.time[-1]:.1f} s, {travel:.0f} deg, '
                        f'gripper {ang:.0f} deg off the camera direction.')
                    ho.move_traj(traj)
                    link.spin(1.0)
                    measured = ho.measure_grip(T_est, a.overview_topic, 'overview camera')
                break
            except RuntimeError as e:
                if 'not placing' in str(e) or a.require_overview:
                    raise
                say(f'  grip check with {mode} failed ({e})')
                pass
        if measured is None and modes:
            say('No second camera measured the grip: only the wrist camera estimate is left (less accurate after a rough '
                'grab). Enter = place with it anyway; anything else stops with the plate in the gripper.')
            ho.alive(600.)
            gate(node, '')
        hand = ho.final_grip(hand, measured)
        ho.check_hand(hand)
        if ho.seat_job is not None:
            say('Waiting for arm A\'s seat match...')
            while ho.seat_job.poll() is None:
                link.spin(.5)
            sj = ho.seat_job_state()
            say('  ' + str(sj.get('message')))
            seat = (yaml.safe_load(open(CAL)) or {}).get('place_fixture')
            if not sj.get('ok') or not seat:
                raise SystemExit('No good seat match: the plate stays in the gripper (python -u -m tasks.open_gripper, '
                                 'hold it). Check ' + str(sj.get('folder')))
            gap = float(np.hypot(*(np.array(engine_xy) - np.array(seat['translation'][:2]) * 1000)))
            if gap > 200:  # same limit as the table pick: correct matches gave up to 158 mm (12/18)
                raise SystemExit(f'The matched seat is {gap:.0f} mm from the engine: the plate stays in the gripper.')
            ho.seat_xy = np.array(seat['translation'][:2])
        elif a.execute and not a.skip_seat:
            raise SystemExit('Arm A never got above the engine for the seat picture: the plate stays in the gripper.')
        with open(IN_HAND_PATH, 'w') as f:
            yaml.safe_dump(hand, f)
        t_written = time.time()
        say(f'  using: {hand["info"]}')
        place, end = None, time.time() + 8.
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            st, wp = link.place.get('status'), link.place.get('wp')
            if st and wp and st[0] > t_written + .2 and wp[0] > t_written + .2 and 'handover' in st[1]:
                if 'UNDECIDED' not in st[1]:
                    place = wp[1]
                    break
        say('Place: ' + (link.place.get('status', (0, 'no /place/status'))[1]))
        if place is None or place.header.frame_id != 'arm_b_base' or len(place.poses) != 3:
            raise SystemExit('No place decided. The plate stays in the gripper: python -u -m tasks.open_gripper '
                             'to let it go (hold it).')

        # Does the planner's target really put the measured plate centre on the seat? (its deliberate --offset-mm /
        # --yaw-offset-deg are allowed for) A stale grip or seat must not get as far as the engine.
        T_place = ho.T_wb @ pose_to_T(place.poses[1])
        err = ho.place_error(T_place, hand, seat, 'planned place')
        try:
            lp = yaml.safe_load(open('calibration/last_place.yaml')) or {}
        except OSError:
            lp = {}
        off, yaw0 = lp.get('offset_mm', [0., 0.]), lp.get('yaw_offset_deg', 0.)
        miss = float(np.hypot(err[0] - off[0], err[1] - off[1]))
        with open(out_dir / 'grip.yaml', 'w') as f:  # to fit the remaining offset from several runs later
            yaml.safe_dump({'grip': hand, 'planned_error': [round(float(v), 2) for v in err], 'offset_mm': off,
                            'yaw_offset_deg': yaw0}, f, sort_keys=False)
        if miss > a.max_plan_error_mm or abs(err[3] - yaw0) > 5. or err[4] > 5.:
            raise SystemExit(f'The planned place would be {miss:.0f} mm / {err[3] - yaw0:+.0f} deg off the seat, tilted '
                             f'{err[4]:.0f} deg (allowed: {a.max_plan_error_mm:.0f} mm, 5 deg, 5 deg). Restart the place '
                             'planner. The plate stays in the gripper: python -u -m tasks.open_gripper (hold it).')
        if any(off) or yaw0:
            say(f'  (on purpose: --offset-mm {off[0]:+.1f} {off[1]:+.1f}, --yaw-offset-deg {yaw0:+.1f} of the place planner)')
        n_seat = Rotation.from_quat(seat['rotation_xyzw']).as_matrix()[:, 2]
        lean = float(np.degrees(np.arccos(np.clip(-T_place[:3, 2] @ n_seat, -1, 1))))
        if lean > 3.:
            say(f'  The gripper goes in tilted by {lean:.0f} deg to put the cover down flat: nothing checks it against the '
                'engine, so look whether it clears.')
        if (not a.streamlined or lean > 5.) and a.grip_check != 'wrist':
            say('Next: arm B places it there. Step back from the robot.')
            ho.alive(600.)
            gate(node, '')

        # 7. carry, place
        q_lift, g = c.snapshot('arm_b')
        targets = [pose_to_T(x) for x in place.poses]
        traj, via = None, []
        for up in (0., .08, .15, .25):
            try:
                q0, legs = q_lift, []
                if up:
                    V = targets[0].copy()
                    V[2, 3] += up
                    legs = [planner.plan_joint_trajectory(q_lift, planner.ik(V, q_lift, multi=True))]
                    q0 = legs[0].q[-1]
                tr = planner.plan(q0, targets)
            except ValueError as exc:
                say(f'  carry via +{up * 100:.0f} cm: {exc}')
                continue
            zs = [tr.tcp[tr.stage == 0][:, 2, 3]] + [l.tcp[:, 2, 3] for l in legs]
            sag = max(min(z[0], z[-1]) - z.min() for z in zs)
            if sag <= .05:
                traj, via = tr, [stage_curve(l, 0, 1.) for l in legs]
                break
        if traj is None:
            raise SystemExit('No carry move to the seat without a > 5 cm dip. The plate stays in the gripper.')
        pc = [stage_curve(traj, s, 1.) for s in range(3)]
        k = max(1., a.velocity / a.descent_velocity)
        say(f'Carry + place: {sum(v[1] for v in via) + pc[0][1] + pc[1][1] * k:.1f} s.')
        ho.alive(600.)
        if a.grip_check == 'wrist':
            say('Step back from the robot.')
            gate(node, '')
        c.max_rate = limits.execution_velocity
        carry = chain(*via, pc[0], slowed(pc[1], k))
        done_parallel = False
        if np.max(np.abs(ho.qa() - ho.qa_park)) > .01:
            # arm A leaves the engine while arm B brings the plate; arm B waits as long as needed to stay clear
            try:
                tr_a = ho.planner_a.plan_joint_trajectory(ho.qa(), ho.qa_park)
                ca_, da_ = stage_curve(tr_a, 0, 1.)
                ho.pair_curves(carry[0], carry[1], ca_, da_, 'Carry')
                done_parallel = True
            except RuntimeError as e:
                if 'stopped' in str(e):
                    raise
                say(f'  {e}')
        ho.a_zone = False
        if not done_parallel:
            ho.a_park()  # arm A out of the way before arm B goes to the engine
            ho.check_b_path([carry[0](t) for t in np.linspace(0, carry[1], 200)] + [pc[2][0](t) for t in np.linspace(0, pc[2][1], 40)])
            set_state(c, ho.state())
            c.acquire()
            c.move(*carry)
        q_end = pc[1][0](pc[1][1])
        c.set_start(q_end, g)
        try:
            ho.place_error(ho.tcp_world(c.snapshot('arm_b')[0]), hand, seat, 'before release')
        except RuntimeError as e:  # only a report: never stop here with the plate over the seat
            say(f'  (no reading before the release: {e})')
        c.acquire()
        g = c.open_jaw(1.0, a.gripper_speed)
        holding = False
        set_state(c, ho.state())
        c.acquire()
        if not a.no_check:
            # arm B backs away while arm A comes back above the seat for the check picture
            try:
                ca_, da_ = ho.plan_a_to_seat()
                ho.a_zone = True
                ho.pair_curves(pc[2][0], pc[2][1], ca_, da_, 'Retreat + check', wait='a')
                say('Handover complete: the plate is on the engine.')
                run([py, 'calibration/capture_view.py', '--camera', 'arm_a_wrist_camera', '--name', 'placed'],
                    "arm A's picture of the placed plate")
                say('(check_place needs SAM3 on arm B\'s camera, so the numbers come from arm B: '
                    'python -u -m tasks.check_place --no-log after arm A parks, if wanted)')
                ho.a_park()
                return
            except RuntimeError as e:
                if 'stopped' in str(e):
                    raise
                say(f'  {e}')
        c.move(*pc[2])
        say('Handover complete: the plate is on the engine.')
        if not a.no_check:
            node.destroy_node()
            node = None
            run([py, '-u', '-m', 'tasks.look_at_cover', '--target', 'engine', '--source', 'seat', '--height', '0.25',
                 '--execute', '--yes', '--velocity', '.25'], 'camera above the seat')
            time.sleep(2.)
            run([py, '-u', '-m', 'tasks.check_place', '--no-log'], 'how well it sits (not logged: handover)')
    except KeyboardInterrupt:
        say('Interrupted. No further moves; inspect the robot.')
        if a.table_scan:
            raise SystemExit(130)
    except RuntimeError as e:
        say(f'STOPPED: {e}')
        if a.table_scan or a.hand_ik_retry:
            raise SystemExit(1) from e
    finally:
        if holding:
            say('The plate is still in the gripper. Hold it and run python -u -m tasks.open_gripper to let go.')
        try:
            os.remove(HANDOVER_PATH)
        except OSError:
            pass
        if node is not None:
            node.destroy_node()
        try:
            link.tfl.unregister()
            link.tf_node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
