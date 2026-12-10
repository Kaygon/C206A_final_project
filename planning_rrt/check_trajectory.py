"""Independent re-check of a saved trajectory. Reads only; never moves an arm.

  python3 -m planning_rrt.check_trajectory PLAN.npz --live
  python3 -m planning_rrt.check_trajectory PLAN.npz --current-json STATE.json

This file shares no code with the planner (scene.py, rrt.py, planner.py,
timing.py) and none with the team's collision code. It has its own URDF
reader, its own forward kinematics and a different collision method:
points sampled on the real collision meshes are tested against exact boxes
and against the convex hulls of the other meshes (not spheres).

Checks: file format, URDF unchanged, speed settings within the team's
caps, joint limits, velocity and acceleration, samples equal to the stated
curve, stored tool poses equal to this file's kinematics, start equal to
the current joints, and distance to everything at a fine step.
Exit code 0 = PASS, 1 = FAIL, 2 = no failure but not complete.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
URDF = REPO / 'urdf' / 'cell_robotiq.urdf'
CALIB = REPO / 'calibration' / 'camera_calibration.yaml'
OBSTACLES = Path(__file__).resolve().parent / 'obstacles.yaml'
PREFIX = 'sb_shoulder45_bimanual_'
ARM = [PREFIX + f'arm_b_joint{i}' for i in range(6)]
ARM_A = [PREFIX + f'arm_a_joint{i}' for i in range(6)]
JAW_A = PREFIX + 'arm_a_gripper_width_joint'
JAW_B = PREFIX + 'arm_b_gripper_width_joint'
CAP_VELOCITY, CAP_ACCELERATION, CAP_SCALE = .15, .30, .5
START_TOL, JAW_TOL = .003, .01


# ---------------------------------------------------------------- geometry

def origin(element):
    """In: URDF element with an optional <origin>. Out: 4x4 transform."""
    T = np.eye(4)
    o = element.find('origin')
    if o is not None:
        rpy = np.array(o.get('rpy', '0 0 0').split(), float)
        T[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
        T[:3, 3] = np.array(o.get('xyz', '0 0 0').split(), float)
    return T


def pose(xyz, rpy_deg):
    """In: position (m), roll-pitch-yaw (deg). Out: 4x4 transform."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('xyz', rpy_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


def read_stl(path):
    """In: binary or text STL file. Out: triangles, array N x 3 x 3."""
    raw = Path(path).read_bytes()
    count = int.from_bytes(raw[80:84], 'little') if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * count:
        record = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)),
                           ('a', '<u2')])
        tri = np.frombuffer(raw, dtype=record, offset=84)['v'].astype(float)
    else:
        rows = [line.split()[1:4] for line in raw.decode().splitlines()
                if line.strip().startswith('vertex')]
        tri = np.array(rows, float).reshape(-1, 3, 3)
    if not len(tri) or not np.isfinite(tri).all():
        raise ValueError(f'bad STL {path}')
    return tri


def box_triangles(half):
    """In: box half sizes. Out: its 12 surface triangles (12 x 3 x 3)."""
    h = np.asarray(half, float)
    tris = []
    for axis in range(3):
        u, v = [k for k in range(3) if k != axis]
        for side in (-1, 1):
            c = []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[u], p[v] = side * h[axis], su * h[u], sv * h[v]
                c.append(p)
            tris += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    return np.array(tris)


def sphere_triangles(radius, count=300):
    """In: radius. Out: triangles of a many-sided ball just outside it."""
    k = np.arange(count) + .5
    z = 1 - 2 * k / count
    angle = np.pi * (1 + 5 ** .5) * k
    ring = np.sqrt(1 - z * z)
    pts = np.c_[ring * np.cos(angle), ring * np.sin(angle), z]
    pts = pts * radius * 1.03
    return pts[ConvexHull(pts).simplices]


def surface_points(tri, spacing):
    """In: triangles, largest gap between points (m). Puts a grid of
    points on every triangle. Out: M x 3 points, near-duplicates removed."""
    edges = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    n = np.maximum(1, np.ceil(edges / spacing)).astype(int)
    pts = [tri[n == 1].reshape(-1, 3)]
    for t, k in zip(tri[n > 1], n[n > 1]):
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
        keep = i + j <= k
        u, v = i[keep] / k, j[keep] / k
        pts.append(t[0] + u[:, None] * (t[1] - t[0])
                   + v[:, None] * (t[2] - t[0]))
    P = np.vstack(pts)
    cells = np.round(P / (spacing / 4)).astype(np.int64)
    _, first = np.unique(cells, axis=0, return_index=True)
    return P[np.sort(first)]


def split(points, count):
    """In: N x 3 points, number of slices. Cuts the points into slices
    along their longest direction. Out: list of (points of the slice,
    centre, radius of a ball that holds them all)."""
    slab = np.zeros(len(points), int)
    if count > 1 and len(points) > count:
        centred = points - points.mean(axis=0)
        axis = np.linalg.eigh(centred.T @ centred)[1][:, -1]
        x = centred @ axis
        edges = np.linspace(x.min(), x.max(), count + 1)
        slab = np.clip(np.searchsorted(edges, x, side='right') - 1,
                       0, count - 1)
    out = []
    for g in np.unique(slab):
        p = points[slab == g]
        c = (p.min(axis=0) + p.max(axis=0)) / 2
        out.append((p, c, float(np.linalg.norm(p - c, axis=1).max())))
    return out


def hull_planes(points):
    """In: N x 3 points. Out: K x 4 planes (n, d) of their convex hull;
    a point x is inside when n.x + d <= 0 for every plane."""
    try:
        eq = ConvexHull(points).equations
    except QhullError:
        lo, hi = points.min(axis=0) - 1e-6, points.max(axis=0) + 1e-6
        eq = np.vstack([np.c_[np.eye(3), -hi], np.c_[-np.eye(3), lo]])
    return np.unique(np.round(eq, 6), axis=0)


def signed(planes, X):
    """In: hull planes, N x 3 points in the same frame. Out: N values:
    negative inside the hull; outside, never more than the true distance."""
    out = np.empty(len(X))
    for i in range(0, len(X), 2000):
        part = X[i:i + 2000]
        out[i:i + 2000] = (part @ planes[:, :3].T + planes[:, 3]).max(axis=1)
    return out


def box_signed(X, box):
    """In: N x 3 world points, box dict (Tinv, half). Out: N exact signed
    distances to the box surface (negative inside)."""
    local = X @ box['Tinv'][:3, :3].T + box['Tinv'][:3, 3]
    e = np.abs(local) - box['half']
    outside = np.linalg.norm(np.maximum(e, 0), axis=1)
    return outside + np.minimum(e.max(axis=1), 0)


def to_local(T, X):
    """In: 4x4 world-from-frame, N x 3 world points. Out: points in frame."""
    return (X - T[:3, 3]) @ T[:3, :3]


def to_world(T, X):
    """In: 4x4 world-from-frame, N x 3 frame points. Out: world points."""
    return X @ T[:3, :3].T + T[:3, 3]


# -------------------------------------------------------------- robot model

class Model:
    """Own reader of the cell URDF: joints, limits, collision shapes, FK.

    In: URDF path. moving[link] is True for links that arm B's six joints
    move. group[link] names the rigid body a link belongs to.
    """

    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        links = [l.get('name') for l in root.findall('link')]
        joints = []
        for j in root.findall('joint'):
            ax, mm, lim = j.find('axis'), j.find('mimic'), j.find('limit')
            axis = np.array((ax.get('xyz') if ax is not None
                             else '1 0 0').split(), float)
            joints.append(dict(
                name=j.get('name'), type=j.get('type'),
                parent=j.find('parent').get('link'),
                child=j.find('child').get('link'), T=origin(j),
                axis=axis / np.linalg.norm(axis),
                mimic=None if mm is None else (
                    mm.get('joint'), float(mm.get('multiplier', '1')),
                    float(mm.get('offset', '0'))),
                limit=None if lim is None else (
                    float(lim.get('lower', '0')),
                    float(lim.get('upper', '0')))))
        roots = set(links) - {j['child'] for j in joints}
        if len(roots) != 1:
            raise ValueError('URDF must have exactly one root link')
        self.world = roots.pop()
        self.order, known, pending = [], {self.world}, list(joints)
        while pending:
            ready = [j for j in pending if j['parent'] in known]
            if not ready:
                raise ValueError('URDF tree is not connected')
            for j in ready:
                self.order.append(j)
                known.add(j['child'])
                pending.remove(j)
        self.group = {self.world: self.world}
        self.moving = {self.world: False}
        self.adjacent = set()
        for j in self.order:
            p, c = j['parent'], j['child']
            self.group[c] = self.group[p] if j['type'] == 'fixed' else c
            self.moving[c] = self.moving[p] or j['name'] in ARM
            if self.group[c] != self.group[p]:
                self.adjacent.add(frozenset((self.group[c], self.group[p])))
        self.limits = {j['name']: j['limit'] for j in joints if j['limit']}
        self.required = [j['name'] for j in joints
                         if j['type'] != 'fixed' and j['mimic'] is None]
        self.collisions = self._collisions(root)

    @staticmethod
    def _collisions(root):
        """In: URDF root. Out: list of (link, link-from-shape transform,
        'mesh' or 'box', triangles or half sizes). Padded meshes skipped."""
        out, cache = [], {}
        for link in root.findall('link'):
            for col in link.findall('collision'):
                g = col.find('geometry')[0]
                if g.tag == 'box':
                    half = np.array(g.get('size').split(), float) / 2
                    out.append((link.get('name'), origin(col), 'box', half))
                elif g.tag == 'mesh':
                    path = unquote(urlparse(g.get('filename')).path)
                    if '_padded.' in path:
                        continue
                    if path not in cache:
                        cache[path] = read_stl(path)
                    scale = np.array(g.get('scale', '1 1 1').split(), float)
                    out.append((link.get('name'), origin(col), 'mesh',
                                cache[path] * scale))
                else:
                    raise ValueError(f'unsupported collision shape {g.tag}')
        return out

    def fk(self, state):
        """In: dict joint name -> value (rad, or jaw fraction).
        Out: dict link -> 4x4 world-from-link."""
        F = {self.world: np.eye(4)}
        for j in self.order:
            M = np.eye(4)
            if j['type'] != 'fixed':
                if j['mimic'] is None:
                    x = float(state[j['name']])
                else:
                    source, factor, offset = j['mimic']
                    x = float(state[source]) * factor + offset
                if j['type'] == 'revolute':
                    M[:3, :3] = Rotation.from_rotvec(j['axis'] * x).as_matrix()
                elif j['type'] == 'prismatic':
                    M[:3, 3] = j['axis'] * x
                else:
                    raise ValueError(f"unsupported joint type {j['type']}")
            F[j['child']] = F[j['parent']] @ j['T'] @ M
        return F


def calibration_frames(path=CALIB):
    """In: camera_calibration.yaml, or a ready dict (returned as is).
    Out: dict frame -> world-from-frame, for entries whose parent is
    world."""
    if isinstance(path, dict):
        return path
    frames = {}
    if Path(path).is_file():
        data = yaml.safe_load(Path(path).read_text()) or {}
        for e in data.values():
            if e.get('parent') == 'world':
                T = np.eye(4)
                T[:3, :3] = Rotation.from_quat(e['rotation_xyzw']).as_matrix()
                T[:3, 3] = e['translation']
                frames[e['child']] = T
    return frames


def read_obstacles(path=OBSTACLES, enable=()):
    """In: obstacles.yaml, names to switch on. Out: (obstacle dicts,
    ignored pairs). Own reader, not the planner's."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    out = []
    for o in data.get('obstacles') or []:
        if o.get('enabled', True) or o['name'] in enable:
            o = dict(o)
            if o['type'] == 'points' and 'points' not in o:
                o['points'] = np.load(o['file'])
            out.append(o)
    return out, [tuple(p) for p in data.get('ignore_link_pairs') or []]


# ---------------------------------------------------------- distance checks

class Checker:
    """Distances between arm B and everything else, for one frozen cell.

    In: Model, state (every joint), obstacle dicts, ignored pairs,
    calibration frames, point spacing (m), near (m): pairs proven farther
    apart than `near` are not measured exactly.
    fast=True: hulls are built from the STL corners (not from the sampled
    points) and every shape has BALLS bounding balls instead of one. No
    point is skipped; every distance below `near` is still measured on
    all its points. fast=False is the first method, kept for comparison.
    """
    BALLS = 12

    def __init__(self, model, state, obstacles, ignore_pairs, calib,
                 spacing=.006, near=.05, fast=True):
        self.model, self.state = model, dict(state)
        self.spacing, self.near, self.fast = spacing, near, fast
        self.ignore = {frozenset(p) for p in ignore_pairs}
        self.mov, self.fixed, self.boxes, self.clouds = [], [], [], []
        self._sampled = {}
        frozen = model.fk(self.state)
        for link, T, kind, data in model.collisions:
            if model.moving[link]:
                tri = data if kind == 'mesh' else box_triangles(data)
                self.mov.append(self._solid(link, link, tri, T))
            elif kind == 'box':
                W = frozen[link] @ T
                self.boxes.append(dict(name=link, link=link, half=data,
                                       Tinv=np.linalg.inv(W)))
            else:
                self.fixed.append(self._solid(link, link, data,
                                              frozen[link] @ T))
        for o in obstacles:
            self._add_obstacle(o, frozen, calib)
        pairs = self._pairs
        self.box_pairs = pairs(self.mov, self.boxes)
        self.fixed_pairs = pairs(self.mov, self.fixed)
        self.mov_pairs = [(a, b) for a, b in pairs(self.mov, self.mov)
                          if a < b]

    def _solid(self, name, link, tri, T):
        """In: name, link, triangles, transform to apply. Out: item dict
        with surface points, hull planes, bounding ball (c, R) and the
        points cut into parts, each with its own ball."""
        key = id(tri)
        if key not in self._sampled:
            self._sampled[key] = (tri, surface_points(tri, self.spacing))
        pts = to_world(T, self._sampled[key][1])
        c = (pts.min(axis=0) + pts.max(axis=0)) / 2
        R = float(np.linalg.norm(pts - c, axis=1).max())
        corners = to_world(T, tri.reshape(-1, 3))
        planes = hull_planes(corners if self.fast else pts)
        parts = split(pts, self.BALLS if self.fast else 1)
        return dict(name=name, link=link, pts=pts, planes=planes, c=c, R=R,
                    parts=parts)

    def _least(self, value, parts, keep=None):
        """In: value(X) -> one signed distance per point (it must never
        change faster than the point moves), parts as made by split,
        optional keep(X) -> which points to measure.
        Out: the smallest value over the points. A part whose ball proves
        all its points farther than `near` gives that proof value instead
        of being measured point by point."""
        best = np.inf
        for pts, c, R in parts:
            if len(parts) > 1:
                low = value(c[None])[0] - R
                if low > self.near:
                    best = min(best, low)
                    continue
            if keep is not None:
                pts = pts[keep(pts)]
            if len(pts):
                best = min(best, value(pts).min())
        return best

    def _add_obstacle(self, o, frozen, calib):
        """In: obstacle dict, frozen link transforms, calibration frames.
        Adds it as carried by arm B or as fixed in the world."""
        name, frame = o['name'], o.get('frame', 'world')
        T = pose(o.get('xyz', (0, 0, 0)), o.get('rpy_deg', (0, 0, 0)))
        kind = o['type']
        if kind == 'box':
            tri = box_triangles(np.asarray(o['size'], float) / 2)
        elif kind == 'sphere':
            tri = sphere_triangles(float(o['radius']))
        elif kind != 'points':
            raise ValueError(f'{name}: unknown type {kind}')
        if frame in self.model.group and self.model.moving[frame]:
            if kind == 'points':
                raise ValueError(f'{name}: points cannot be carried')
            self.mov.append(self._solid(name, frame, tri, T))
            return
        if frame in self.model.group:
            W = frozen[frame] @ T
        elif frame in calib:
            W = calib[frame] @ T
        else:
            raise ValueError(f'{name}: unknown frame {frame}')
        if kind == 'box':
            self.boxes.append(dict(name=name, link=None,
                                   half=np.asarray(o['size'], float) / 2,
                                   Tinv=np.linalg.inv(W)))
        elif kind == 'sphere':
            self.fixed.append(self._solid(name, None, tri, W))
        else:
            P = np.asarray(o['points'], float).reshape(-1, 3)
            self.clouds.append(dict(name=name, pts=to_world(W, P),
                                    radius=float(o.get('radius', .01))))

    def _skip(self, a, b):
        """In: two items. Out: True if the pair is not checked: same rigid
        body, direct neighbours, same gripper, or listed as ignored."""
        if a is b or frozenset((a['name'], b['name'])) in self.ignore:
            return True
        la, lb = a['link'], b['link']
        if la is None or lb is None:
            return False
        if frozenset((la, lb)) in self.ignore:
            return True
        ga, gb = self.model.group[la], self.model.group[lb]
        gripper = la[:4] == lb[:4] and la[:4] in ('rrq_', 'lrq_')
        return (ga == gb or frozenset((ga, gb)) in self.model.adjacent
                or gripper)

    def _pairs(self, first, second):
        """Out: index pairs (i, k) of items that must be checked."""
        return [(i, k) for i, a in enumerate(first)
                for k, b in enumerate(second) if not self._skip(a, b)]

    def measure(self, q, jaw):
        """In: six arm B joints (rad), jaw fraction.
        Out: (env, own): each [distance, name, name]; env is arm B against
        everything else, own is arm B against itself. Far pairs give a
        lower bound, so the values are never optimistic."""
        state = dict(self.state)
        state.update(zip(ARM, map(float, q)))
        state[JAW_B] = float(jaw)
        F = self.model.fk(state)
        W = [F[m['link']] for m in self.mov]
        C = [to_world(T, m['c'][None])[0] for m, T in zip(self.mov, W)]
        env, own = [np.inf, '', ''], [np.inf, '', '']

        def note(best, d, a, b):
            if d < best[0]:
                best[:] = [float(d), a, b]

        for i, k in self.box_pairs:
            item, box = self.mov[i], self.boxes[k]
            d = box_signed(C[i][None], box)[0] - item['R']
            if d <= self.near:
                d = self._least(
                    lambda X, T=W[i], box=box: box_signed(to_world(T, X), box),
                    item['parts'])
            note(env, d, item['name'], box['name'])
        for i, k in self.fixed_pairs:
            item, fix = self.mov[i], self.fixed[k]
            low1 = signed(fix['planes'], C[i][None])[0] - item['R']
            centre = to_local(W[i], fix['c'][None])
            low2 = signed(item['planes'], centre)[0] - fix['R']
            d = max(low1, low2)
            if d <= self.near:
                T, centre, reach = W[i], C[i], item['R'] + self.near
                d = min(
                    self._least(lambda X: signed(fix['planes'],
                                                 to_world(T, X)),
                                item['parts']),
                    self._least(lambda Y: signed(item['planes'],
                                                 to_local(T, Y)),
                                fix['parts'],
                                lambda Y: np.linalg.norm(Y - centre,
                                                         axis=1) < reach))
            note(env, d, item['name'], fix['name'])
        for i, k in self.mov_pairs:
            a, b = self.mov[i], self.mov[k]
            low1 = signed(b['planes'], to_local(W[k], C[i][None]))[0] - a['R']
            low2 = signed(a['planes'], to_local(W[i], C[k][None]))[0] - b['R']
            d = max(low1, low2)
            if d <= self.near:
                Ta, Tb = W[i], W[k]
                d = min(
                    self._least(lambda X: signed(
                        b['planes'], to_local(Tb, to_world(Ta, X))),
                        a['parts']),
                    self._least(lambda X: signed(
                        a['planes'], to_local(Ta, to_world(Tb, X))),
                        b['parts']))
            note(own, d, a['name'], b['name'])
        for cloud in self.clouds:
            for i, item in enumerate(self.mov):
                gap = np.linalg.norm(cloud['pts'] - C[i], axis=1)
                reach = item['R'] + self.near + cloud['radius']
                close = cloud['pts'][gap < reach]
                if len(close):
                    d = signed(item['planes'], to_local(W[i], close)).min()
                    note(env, d - cloud['radius'], item['name'],
                         cloud['name'])
        return env, own


# ------------------------------------------------------------------ checks

def curve_at(waypoints, durations, times):
    """In: waypoints, segment durations, sample times. Recomputes the
    rest-to-rest curve q = a + (3u^2 - 2u^3)(b - a). Out: M x 6 joints."""
    ends = np.cumsum(durations)
    out = []
    for t in times:
        k = min(int(np.searchsorted(ends, t, side='right')),
                len(durations) - 1)
        u = np.clip((t - (ends[k] - durations[k])) / durations[k], 0., 1.)
        s = 3 * u * u - 2 * u ** 3
        out.append(waypoints[k] + s * (waypoints[k + 1] - waypoints[k]))
    return np.array(out)


def read_current(names, timeout=10.):
    """In: joint names. Listens to /joint_states once (read only).
    Out: dict joint name -> value."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    got = {}

    def on_joints(msg):
        values = dict(zip(msg.name, msg.position))
        if all(n in values for n in names):
            got.update({n: float(values[n]) for n in names})

    rclpy.init()
    node = Node('planning_rrt_check_reader')
    try:
        node.create_subscription(JointState, '/joint_states', on_joints,
                                 qos_profile_sensor_data)
        end = time.monotonic() + timeout
        while rclpy.ok() and not got and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not got:
        raise RuntimeError('no complete /joint_states message')
    return got


def check(path, current=None, obstacles=None, ignore_pairs=None, enable=(),
          from_plan=False, step=.002, spacing=.006, min_clearance=.01,
          self_clearance=0., urdf=URDF, obstacles_file=OBSTACLES,
          calib=CALIB, log=print, fast=True, extra_file=None, sim=None):
    """Re-check one saved trajectory.

    In: path: the .npz. current: dict of the joints right now, or None.
        obstacles / ignore_pairs: lists to check against; None = read
        obstacles.yaml (or the copy stored in the plan if from_plan).
        step: largest joint change between tested configurations (rad).
        spacing: gap between surface points (m). min_clearance: required
        distance to everything else (m). self_clearance: arm B to itself.
        fast: False = the first, slower method (see Checker).
        extra_file: second obstacle file added to obstacles_file.
        sim: SIM mark of this check (snapshot name, engine pose) or None.
    Out: dict with 'verdict' ('PASS', 'FAIL' or 'INCOMPLETE'), 'rows'
        (label, status, text), 'env' and 'own' (smallest distances).
    """
    rows = []

    def add(label, ok, text):
        status = 'SKIP' if ok is None else ('PASS' if ok else 'FAIL')
        rows.append((label, status, text))
        log(f'[{status}] {label}: {text}')

    with np.load(Path(path), allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    t, q, w, dur = d['time'], d['q'], d['waypoints'], d['durations']
    state = dict(zip(d['state_names'].tolist(), d['state_values'].tolist()))
    jaws = d['jaws'].tolist()
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f'file {path}\nsha256 {digest}')
    log(f"age {time.time() - float(d['created_unix']):.0f} s")

    shapes = (t.ndim == 1 and q.shape == (len(t), 6) and w.ndim == 2
              and w.shape[1] == 6 and dur.shape == (len(w) - 1,)
              and d['tcp'].shape == (len(t), 4, 4))
    finite = shapes and all(np.isfinite(x).all() for x in (t, q, w, dur))
    ordered = finite and t[0] == 0 and np.all(np.diff(t) > 0) \
        and np.all(dur > 0) and list(d['joint_names']) == ARM
    add('file format', bool(ordered), f'{len(t)} samples, '
        f'{len(w)} waypoints, {t[-1]:.1f} s at planning caps')
    if not ordered:
        return dict(verdict='FAIL', rows=rows, env=None, own=None)

    same = str(d['urdf_sha256']) == hashlib.sha256(
        Path(urdf).read_bytes()).hexdigest()
    add('URDF unchanged since planning', same, Path(urdf).name)

    stored = str(d['sim_json']) if 'sim_json' in d else ''
    stored = json.loads(stored) if stored else None
    if stored or sim:
        add('same snapshot and engine pose as the planner used',
            stored == sim, f'plan: {stored}, this check: {sim}')
        add('live cell, not a simulation', None,
            'SIM: this trajectory must never be executed')

    v_cap, a_cap, scale = d['motion_limits'].tolist()
    caps = (0 < v_cap <= CAP_VELOCITY and 0 < a_cap <= CAP_ACCELERATION
            and 0 < scale <= CAP_SCALE)
    add('speed settings within team caps', caps,
        f'{v_cap:g} rad/s, {a_cap:g} rad/s^2, scale {scale:g} (caps '
        f'{CAP_VELOCITY:g}, {CAP_ACCELERATION:g}, {CAP_SCALE:g})')

    model = Model(urdf)
    lo = np.array([model.limits[n][0] for n in ARM])
    hi = np.array([model.limits[n][1] for n in ARM])
    inside = np.all(q >= lo) and np.all(q <= hi) \
        and np.all(w >= lo) and np.all(w <= hi)
    room = float(min((q - lo).min(), (hi - q).min()))
    add('joint position limits', bool(inside),
        f'closest to a limit: {np.degrees(room):.1f} deg')

    error = float(np.abs(curve_at(w, dur, t) - q).max())
    ends_ok = np.allclose(q[0], w[0], atol=1e-9) \
        and np.allclose(q[-1], w[-1], atol=1e-9) \
        and abs(t[-1] - dur.sum()) < 1e-6
    add('samples equal the stated curve', error < 1e-6 and ends_ok,
        f'largest difference {error:.1e} rad')

    travel = np.abs(np.diff(w, axis=0)).max(axis=1)
    v_peak = float((1.5 * travel / dur).max())
    a_peak = float((6 * travel / dur ** 2).max())
    vel = np.diff(q, axis=0) / np.diff(t)[:, None]
    acc = np.diff(vel, axis=0) / ((t[2:] - t[:-2]) / 2)[:, None]
    v_seen, a_seen = float(np.abs(vel).max()), float(np.abs(acc).max())
    add('velocity limit', max(v_peak, v_seen) <= v_cap * 1.001,
        f'peak {v_peak:.3f} rad/s (samples {v_seen:.3f}), cap {v_cap:g}; '
        f'executed at {v_peak * scale:.3f} rad/s')
    add('acceleration limit', max(a_peak, a_seen) <= a_cap * 1.001,
        f'peak {a_peak:.3f} rad/s^2 (samples {a_seen:.3f}), cap {a_cap:g}; '
        f'executed at {a_peak * scale ** 2:.3f} rad/s^2')

    worst = 0.
    for i in np.unique(np.linspace(0, len(t) - 1, 25).astype(int)):
        s = dict(state)
        s.update(zip(ARM, q[i]))
        F = model.fk(s)
        mine = np.linalg.inv(F['arm_b_base']) @ F['arm_b_tcp']
        worst = max(worst, float(np.abs(mine - d['tcp'][i]).max()))
    add('stored tool poses equal own kinematics', worst < 1e-4,
        f'largest difference {worst:.1e}')

    if current is None:
        add('start equals current joints', None,
            'not compared; use --live or --current-json')
    else:
        now = np.array([current[n] for n in ARM])
        miss = float(np.abs(now - w[0]).max())
        other = max(abs(current[n] - state[n]) for n in ARM_A)
        jaw = max(abs(current[n] - state[n]) for n in (JAW_A, JAW_B))
        ok = miss <= START_TOL and other <= START_TOL and jaw <= JAW_TOL
        add('start equals current joints', ok,
            f'arm B {miss:.4f} rad, arm A {other:.4f} rad (limit '
            f'{START_TOL}), jaws {jaw:.3f} (limit {JAW_TOL})')

    stored = json.loads(str(d['obstacles_json']))
    if obstacles is None:
        if from_plan:
            obstacles = stored
            ignore_pairs = json.loads(str(d['ignore_pairs_json']))
        else:
            obstacles, ignore_pairs = read_obstacles(obstacles_file, enable)
            if extra_file:
                obstacles = obstacles + read_obstacles(extra_file)[0]
    ignore_pairs = ignore_pairs or []
    names = sorted(o['name'] for o in obstacles)
    add('same obstacle names as the planner used',
        names == sorted(o['name'] for o in stored), ', '.join(names) or '-')
    if ignore_pairs:
        log(f'NOTE ignored pairs: {ignore_pairs}')

    log('building the mesh model (this takes a moment)')
    checker = Checker(model, state, obstacles, ignore_pairs,
                      calibration_frames(calib), spacing, fast=fast)
    configs = [(0, 0., w[0])]
    for k in range(len(w) - 1):
        n = max(1, int(np.ceil(np.abs(w[k + 1] - w[k]).max() / step)))
        for i in range(1, n + 1):
            configs.append((k, i / n, w[k] + (w[k + 1] - w[k]) * (i / n)))
    env, own = [np.inf, '', '', ''], [np.inf, '', '', '']
    for count, (k, frac, x) in enumerate(configs):
        if count and count % 100 == 0:
            log(f'  {count} / {len(configs)} configurations')
        for jaw in jaws:
            e, o = checker.measure(x, jaw)
            where = f'segment {k} at {frac * 100:.0f} %, jaw {jaw:.2f}'
            if e[0] < env[0]:
                env = e + [where]
            if o[0] < own[0]:
                own = o + [where]
    add(f'distance to obstacles and arm A >= {min_clearance * 1000:.0f} mm',
        env[0] >= min_clearance,
        f'smallest {env[0] * 1000:.1f} mm: {env[1]} / {env[2]}, {env[3]} '
        f'({len(configs)} configurations, step {step} rad)')
    add(f'arm B to itself >= {self_clearance * 1000:.0f} mm',
        own[0] >= self_clearance,
        f'smallest {own[0] * 1000:.1f} mm: {own[1]} / {own[2]}, {own[3]}')
    log(f'SAFETY MARGIN: {env[0] * 1000:.1f} mm to the surroundings, '
        f'{own[0] * 1000:.1f} mm arm B to itself (values above '
        f'{checker.near * 1000:.0f} mm are lower bounds; point spacing '
        f'{spacing * 1000:.0f} mm)')

    unmeasured = [o['name'] for o in obstacles if o.get('UNMEASURED')]
    if unmeasured:
        add('all obstacles measured', None,
            'UNMEASURED placeholders: ' + ', '.join(unmeasured))
    statuses = [r[1] for r in rows]
    verdict = ('FAIL' if 'FAIL' in statuses
               else 'INCOMPLETE' if 'SKIP' in statuses else 'PASS')
    log(f'RESULT: {verdict}')
    if verdict == 'INCOMPLETE':
        log('Nothing failed, but the skipped lines above must be resolved '
            'before this trajectory may be executed.')
    return dict(verdict=verdict, rows=rows, env=env, own=own)


def main():
    """Command line entry: parse arguments, run check, set the exit code."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('plan')
    p.add_argument('--live', action='store_true',
                   help='read the current joints from /joint_states')
    p.add_argument('--current-json', help='file with {joint name: value}')
    p.add_argument('--obstacles',
                   help='default: obstacles.yaml, or the snapshot copy')
    p.add_argument('--sim', help='snapshot folder; nothing live is read')
    p.add_argument('--engine-pose', type=float, nargs=3,
                   metavar=('X', 'Y', 'YAW_DEG'),
                   help='with --sim: the engine pose the plan was made with')
    p.add_argument('--extra-obstacles',
                   help='second obstacle file, added to --obstacles')
    p.add_argument('--enable', nargs='*', default=[])
    p.add_argument('--obstacles-from-plan', action='store_true',
                   help='use the obstacle copy stored inside the plan file')
    p.add_argument('--step', type=float, default=.002)
    p.add_argument('--spacing', type=float, default=.006)
    p.add_argument('--min-clearance', type=float, default=.01)
    p.add_argument('--old-method', action='store_true',
                   help='hulls from sampled points, one ball per shape '
                        '(slow; only to compare with the default)')
    a = p.parse_args()
    calib, mark = CALIB, None
    if a.engine_pose is not None and not a.sim:
        raise SystemExit('--engine-pose needs --sim')
    if a.sim:
        from . import sim
        if a.live or a.current_json:
            raise SystemExit('--sim reads the snapshot only: no --live, '
                             '--current-json')
        f = sim.files(a.sim)
        a.obstacles = a.obstacles or str(f['obstacles.yaml'])
        calib = sim.move_engine(
            calibration_frames(f['camera_calibration.yaml']), a.engine_pose)
        mark = sim.tag(a.sim, a.engine_pose)
    current = None
    if a.current_json:
        current = json.loads(Path(a.current_json).read_text())
    elif a.live:
        current = read_current(ARM + ARM_A + [JAW_A, JAW_B])
    result = check(a.plan, current, enable=a.enable,
                   from_plan=a.obstacles_from_plan, step=a.step,
                   spacing=a.spacing, min_clearance=a.min_clearance,
                   obstacles_file=a.obstacles or OBSTACLES,
                   fast=not a.old_method, extra_file=a.extra_obstacles,
                   calib=calib, sim=mark)
    sys.exit({'PASS': 0, 'FAIL': 1, 'INCOMPLETE': 2}[result['verdict']])


if __name__ == '__main__':
    main()
