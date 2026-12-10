"""Collision scene for arm B: is one joint configuration free or not.

Arm B (links, 2F-85, wrist camera, carried shapes) is a set of spheres.
The spheres come from the team's SphereCollisionChecker (imported).
Fixed things are exact boxes, sphere sets (arm A, mount) or point clouds.
A few named pairs are measured on the mesh surface instead (MESH_PAIRS).
No ROS, no robot commands. Metres and radians.
"""
import json
from pathlib import Path
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from motion_planning.collision_checker import corners, origin
from motion_planning.sphere_model import SphereCover
from motion_planning.sphere_collision_checker import SphereCollisionChecker

from . import cache, mesh

REPO = Path(__file__).resolve().parents[1]
URDF = REPO / 'urdf' / 'cell_robotiq.urdf'
CALIB = REPO / 'calibration' / 'camera_calibration.yaml'
OBSTACLES = Path(__file__).resolve().parent / 'obstacles.yaml'
PREFIX = 'sb_shoulder45_bimanual_'
ARM_JOINTS = [PREFIX + f'arm_b_joint{i}' for i in range(6)]
JAW = PREFIX + 'arm_b_gripper_width_joint'
BASE, TIP = 'arm_b_base', 'arm_b_tcp'
UPPER = 'arm_b_upper_arm_link'

# (moving link, fixed link): real near-contacts. When the spheres say
# "too close", the distance is measured on the mesh surfaces instead.
# The margin stays the same. Nothing is ignored.
MESH_PAIRS = ((UPPER, 'mount_base_link'), (UPPER, 'arm_b_base_link'))

# Part of a moving link that may be near one fixed link: everything within
# `radius` (m) of the moving link's own x axis. For the upper arm that
# axis is joint 1, which is rigidly 172 mm above and 188.5 mm beside the
# base. Joint 1 turns this part about that axis and joint 0 carries it
# around the base, so no joint can bring it closer to the base.
# plan_cli --diagnose checks this with a swept cylinder.
ALLOWED = (dict(moving=UPPER, fixed='arm_b_base_link', radius=.11),)

# Fixed links whose visual mesh replaces the collision mesh in MESH_PAIRS.
# Empty = use the collision mesh the URDF declares (for the mount: a
# convex hull). Add 'mount_base_link' only if --diagnose shows that the
# hull fills space that is empty on the real stand.
VISUAL_LINKS = ()


def pose(xyz=(0, 0, 0), rpy_deg=(0, 0, 0)):
    """In: position (m), roll-pitch-yaw (deg). Out: 4x4 transform."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('xyz', rpy_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


def required_joints(urdf=URDF):
    """In: URDF path. Out: names of all joints that need a value
    (not fixed, not mimic), in file order."""
    joints = ET.parse(urdf).getroot().findall('joint')
    return [j.get('name') for j in joints
            if j.get('type') != 'fixed' and j.find('mimic') is None]


def calibration_frames(path=CALIB):
    """In: camera_calibration.yaml, or a ready dict (returned as is).
    Reads entries whose parent is world.
    Out: dict frame name -> 4x4 world-from-frame."""
    if isinstance(path, dict):
        return path
    frames = {}
    if not Path(path).is_file():
        return frames
    data = yaml.safe_load(Path(path).read_text()) or {}
    for entry in data.values():
        if entry.get('parent') != 'world':
            continue
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(entry['rotation_xyzw']).as_matrix()
        T[:3, 3] = entry['translation']
        frames[entry['child']] = T
    return frames


def load_obstacles(path=OBSTACLES, enable=()):
    """In: obstacles.yaml path, names to switch on. Reads the file.
    Out: (list of obstacle dicts that are enabled, list of ignored pairs)."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    entries = data.get('obstacles') or []
    unknown = set(enable) - {o['name'] for o in entries}
    if unknown:
        raise ValueError(f'--enable: no obstacle named {sorted(unknown)}')
    out = []
    for o in entries:
        if not (o.get('enabled', True) or o['name'] in enable):
            continue
        o = dict(o)
        if o['type'] == 'points' and 'points' not in o:
            o['points'] = np.load(o['file'])
        out.append(o)
    pairs = [tuple(p) for p in data.get('ignore_link_pairs') or []]
    return out, pairs


def box_distance(points, T_box_world, half):
    """In: Nx3 world points, 4x4 box-from-world, box half sizes.
    Out: N signed distances to the box surface (negative = inside)."""
    local = points @ T_box_world[:3, :3].T + T_box_world[:3, 3]
    e = np.abs(local) - half
    outside = np.linalg.norm(np.maximum(e, 0), axis=1)
    return outside + np.minimum(e.max(axis=1), 0)


def pair_distance(A, ra, B, rb):
    """In: two sphere sets (centres Nx3 / Mx3, radii N / M).
    Out: smallest surface-to-surface distance (negative = overlap)."""
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
    return float(np.min(d - ra[:, None] - rb[None, :]))


def shape_cover(o):
    """In: obstacle dict (box or sphere). Out: SphereCover enclosing it,
    centred on the shape's own frame."""
    if o['type'] == 'sphere':
        r = float(o['radius'])
        return SphereCover(np.zeros((1, 3)), np.array([r]), np.zeros(3), r)
    if o['type'] == 'box':
        half = np.asarray(o['size'], float) / 2
        target = float(o.get('sphere_radius', .02))
        return SphereCover.from_vertices(corners(-half, half), target)
    raise ValueError(f"{o['name']}: a carried shape must be a box or sphere")


def urdf_shape(geometry):
    """In: the element inside a URDF <geometry>.
    Out: ('box', half sizes) or ('mesh', (file path, scale))."""
    if geometry.tag == 'box':
        return 'box', tuple(float(x) / 2 for x in geometry.get('size').split())
    path = unquote(urlparse(geometry.get('filename')).path)
    scale = tuple(float(x) for x in geometry.get('scale', '1 1 1').split())
    return 'mesh', (path, scale)


def obstacle_shape(o):
    """In: obstacle dict. Out: ('box', half sizes), ('sphere', radius)
    or ('points', None)."""
    if o['type'] == 'box':
        return 'box', tuple(float(x) / 2 for x in o['size'])
    if o['type'] == 'sphere':
        return 'sphere', float(o['radius'])
    return 'points', None


def move(T, points):
    """In: 4x4 transform, Nx3 points. Out: transformed Nx3 points."""
    return points @ T[:3, :3].T + T[:3, 3]


class Scene:
    """Everything arm B could hit, for one frozen state of the cell.

    In: state: dict joint name -> value for every joint of
        required_joints() (arm A and both jaws stay at these values);
        obstacles: list of dicts as in obstacles.yaml;
        jaws: arm B jaw fractions to check (0 closed, 1 open), default
        the value in state; margin: required distance to everything
        that is not arm B itself (m); self_margin: required distance
        between two parts of arm B (m); mesh_pairs, allowed,
        visual_links: see MESH_PAIRS, ALLOWED, VISUAL_LINKS;
        spacing: distance between mesh surface points (m);
        cache_steps: cell sizes (rad), coarse first. Mesh distances of
        MESH_PAIRS are computed once per cell of the joints that move
        the link (see cell_value). () switches the cache off;
        field_step: grid step (m) of the distance field that speeds up
        the exact mesh search without changing its result. 0 = off;
        cache_dir: folder for the cache files, None = memory only.
    stats counts mesh-path uses, and hits and misses per cache level.
    """

    def __init__(self, state, obstacles=(), jaws=None, margin=.02,
                 self_margin=0., ignore_pairs=(), urdf=URDF, calib=CALIB,
                 near=.05, mesh_pairs=MESH_PAIRS, allowed=ALLOWED,
                 visual_links=VISUAL_LINKS, spacing=.003,
                 cache_steps=(.02, .002), field_step=.005,
                 cache_dir=cache.CACHE):
        missing = [n for n in required_joints(urdf) if n not in state]
        if missing:
            raise ValueError(f'state has no value for {missing}')
        self.state = {k: float(v) for k, v in state.items()}
        self.jaws = [self.state[JAW]] if jaws is None else list(map(float, jaws))
        if not all(0. <= j <= 1. for j in self.jaws):
            raise ValueError('jaw fractions must be between 0 and 1')
        self.margin, self.self_margin = float(margin), float(self_margin)
        self.near = max(float(near), self.margin, self.self_margin)
        self.ignore = {frozenset(p) for p in ignore_pairs}
        self.mesh_pairs = {tuple(p) for p in mesh_pairs}
        self.allowed = [dict(rule) for rule in allowed]
        self.visual_links = set(visual_links)
        self.spacing = float(spacing)
        self.ck = SphereCollisionChecker(str(urdf), ARM_JOINTS, self.margin)
        self.unmeasured = [o['name'] for o in obstacles if o.get('UNMEASURED')]
        self.mov, self.boxes, self.sets, self.clouds = [], [], [], []
        # name -> (link or None, transform, shape): where the surface is.
        self.shape, self.visual = {}, {}
        self._trees, self._pts = {}, {}
        self.cache_steps = tuple(float(s) for s in cache_steps)
        self.field_step = float(field_step)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.urdf = Path(urdf)
        self._memo, self._lever, self._members = {}, {}, {}
        self._fields, self._keys, self._dirty = {}, {}, set()
        levels = len(self.cache_steps)
        self.stats = dict(mesh=0, direct=0, hits=[0] * levels,
                          misses=[0] * levels, fields_built=0,
                          fields_loaded=0)
        frozen = self.ck.transforms(self.state)
        self._add_urdf(frozen)
        self._add_obstacles(obstacles, frozen, calibration_frames(calib))
        self._index()

    def _add_urdf(self, frozen):
        """In: world-from-link transforms at the frozen state. Sorts every
        URDF collision shape into moving / fixed box / fixed sphere set.
        A link with several shapes gets names like cell_padding[4]."""
        ck = self.ck
        links = {l.get('name'): l for l in ck.root.findall('link')}
        count = {}
        for part in ck.parts:
            count[part[0]] = count.get(part[0], 0) + 1
        for (name, i, T, v), cover in zip(ck.parts, ck.covers):
            g = links[name].findall('collision')[i].find('geometry')[0]
            label = f'{name}[{i}]' if count[name] > 1 else name
            if ck.moving[name]:
                self.mov.append((label, name, T, cover))
                self.shape[label] = (name, T, urdf_shape(g))
                continue
            W = frozen[name] @ T
            self.shape[label] = (None, W, urdf_shape(g))
            if g.tag == 'box':
                self.boxes.append((label, name, np.linalg.inv(W),
                                   v.max(axis=0)))
                continue
            C, c = cover.transformed(W)
            self.sets.append((label, name, C, cover.radii, c,
                              cover.coarse_radius))
            vis = links[name].find('visual')
            if vis is not None and vis.find('geometry')[0].tag == 'mesh':
                self.visual[label] = (None, frozen[name] @ origin(vis),
                                      urdf_shape(vis.find('geometry')[0]))

    def _add_obstacles(self, obstacles, frozen, calib):
        """In: obstacle dicts, frozen link transforms, calibration frames.
        Adds each obstacle as carried (moving) or fixed."""
        for o in obstacles:
            name, frame = o['name'], o.get('frame', 'world')
            T = pose(o.get('xyz', (0, 0, 0)), o.get('rpy_deg', (0, 0, 0)))
            if frame in self.ck.group:
                if self.ck.moving[frame]:
                    self.mov.append((name, frame, T, shape_cover(o)))
                    self.shape[name] = (frame, T, obstacle_shape(o))
                    continue
                W = frozen[frame] @ T
            elif frame in calib:
                W = calib[frame] @ T
            else:
                raise ValueError(f'{name}: unknown frame {frame}')
            self.shape[name] = (None, W, obstacle_shape(o))
            if o['type'] == 'box':
                half = np.asarray(o['size'], float) / 2
                self.boxes.append((name, None, np.linalg.inv(W), half))
            elif o['type'] == 'sphere':
                r = float(o['radius'])
                self.sets.append((name, None, W[:3, 3][None], np.array([r]),
                                  W[:3, 3], r))
            elif o['type'] == 'points':
                P = move(W, np.asarray(o['points'], float).reshape(-1, 3))
                self.clouds.append((name, cKDTree(P),
                                    float(o.get('radius', .01))))
            else:
                raise ValueError(f"{name}: unknown type {o['type']}")

    def _skip(self, a, b):
        """In: two items (name, link, ...). Out: True if the pair is never
        checked: same rigid body, neighbours, same gripper, or ignored."""
        if frozenset((a[0], b[0])) in self.ignore:
            return True
        la, lb = a[1], b[1]
        if la is None or lb is None:
            return False
        if frozenset((la, lb)) in self.ignore:
            return True
        ga, gb = self.ck.group[la], self.ck.group[lb]
        same_gripper = la[:4] == lb[:4] and la[:4] in ('rrq_', 'lrq_')
        return ga == gb or frozenset((ga, gb)) in self.ck.adj or same_gripper

    def _radius(self, link_a, link_b):
        """In: moving link, fixed link. Out: radius of the allowed part
        around the moving link's x axis (m), or None if there is no rule."""
        for rule in self.allowed:
            if (link_a, link_b) == (rule['moving'], rule['fixed']):
                return float(rule['radius'])
        return None

    def _checked_spheres(self, m, other):
        """In: moving item, fixed item. Out: True per sphere of the moving
        item that is tested against the other. A sphere is left out only
        if it lies completely inside an allowed part."""
        cover, R = m[3], self._radius(m[1], other[1])
        if R is None:
            return np.ones(len(cover.radii), bool)
        c = move(m[2], cover.centers)
        return np.hypot(c[:, 1], c[:, 2]) + cover.radii > R

    def _index(self):
        """Prepares, once, which moving spheres are tested against what."""
        mov = self.mov
        counts = [len(m[3].radii) for m in mov]
        self.off = np.r_[0, np.cumsum(counts)].astype(int)
        self.radii = np.concatenate([m[3].radii for m in mov])
        self.owner = np.repeat(np.arange(len(mov)), counts)
        self.links = {x[0]: x[1] for x in mov + self.boxes + self.sets}
        self.mov_at = {m[0]: k for k, m in enumerate(mov)}
        self.set_at = {s[0]: k for k, s in enumerate(self.sets)}
        self.box_idx = []
        for box in self.boxes:
            keep = [np.arange(self.off[k], self.off[k + 1])
                    for k, m in enumerate(mov) if not self._skip(m, box)]
            self.box_idx.append(np.concatenate(keep) if keep
                                else np.zeros(0, int))
        self.set_pairs = [(k, s) for k, m in enumerate(mov)
                          for s, st in enumerate(self.sets)
                          if not self._skip(m, st)]
        self.keep = {(k, s): self._checked_spheres(mov[k], self.sets[s])
                     for k, s in self.set_pairs}
        self.mov_pairs = [(a, b) for a in range(len(mov))
                          for b in range(a + 1, len(mov))
                          if not self._skip(mov[a], mov[b])]

    def frames(self, q, jaw):
        """In: six arm B joints (rad), jaw fraction.
        Out: dict link -> 4x4 world-from-link (arm A stays frozen)."""
        state = dict(self.state)
        state.update(zip(ARM_JOINTS, map(float, q)))
        state[JAW] = float(jaw)
        return self.ck.transforms(state)

    def spheres(self, frames):
        """In: link transforms. Out: (all moving sphere centres Nx3 in
        world, one coarse centre per moving item)."""
        parts = [m[3].transformed(frames[m[1]] @ m[2]) for m in self.mov]
        return (np.vstack([p[0] for p in parts]),
                np.array([p[1] for p in parts]))

    def _local(self, a, b, part):
        """In: item name a, partner name b, 'checked' or 'allowed'.
        Out: surface points of a in its link frame (world frame for a
        fixed item), limited to that part; None if a has no surface."""
        key = (a, b, part)
        if key not in self._pts:
            link, T, shape = self.shape[a]
            P = mesh.surface(shape, self.spacing)
            R = self._radius(link, self.links.get(b))
            if P is not None:
                P = move(T, P)
            if P is not None and R is not None:
                inside = np.hypot(P[:, 1], P[:, 2]) <= R
                P = P[inside if part == 'allowed' else ~inside]
            elif part == 'allowed':
                P = None
            self._pts[key] = P
        return self._pts[key]

    def _levers(self, name):
        """In: moving item name. Walks up the URDF tree from its link.
        Out: (list of (arm joint number, lever), anchor link) or None.
        lever (m): no surface point of the item is farther than this from
        that joint's axis, in any pose. anchor: the link of the first arm
        joint; its origin never moves. None if the item has no surface or
        a joint outside the six arm joints moves it too."""
        if name in self._lever:
            return self._lever[name]
        link, T, shape = self.shape[name]
        P = mesh.surface(shape, self.spacing)
        up = {c: (p, j, Tj) for p, c, j, Tj, _ in self.ck.ordered}
        out, anchor = [], None
        ok = P is not None and link is not None
        dist = float(np.linalg.norm(move(T, P), axis=1).max()) if ok else 0.
        while ok and link in up:
            p, j, Tj = up[link]
            if j.get('type') != 'fixed':
                ok = j.get('name') in ARM_JOINTS
                if ok:
                    out.append((ARM_JOINTS.index(j.get('name')), dist))
                    anchor = link
            dist += float(np.linalg.norm(Tj[:3, 3]))
            link = p
        self._lever[name] = (out, anchor) if ok and out else None
        return self._lever[name]

    def cell_move(self, name, level):
        """In: moving item name, cache level. Out: the most any surface
        point of the item can move when its joints go from a cell centre
        to anywhere in that cell (m). None if the item is not cached."""
        lev = self._levers(name) if name in self.shape else None
        if lev is None or level >= len(self.cache_steps):
            return None
        return sum(x for _, x in lev[0]) * self.cache_steps[level] / 2

    def cache_loss(self, name, level):
        """In: moving item name, cache level. Out: the most a cached mesh
        distance can be below the directly measured one (m): the value
        is taken at the cell centre (off by up to cell_move) and then
        lowered by cell_move. None if the item is not cached."""
        move_ = self.cell_move(name, level)
        return None if move_ is None else 2 * move_

    def _field(self, b, visual, a, frames):
        """In: fixed item, visual flag, moving item (or None), link
        transforms. Out: mesh.Field of the fixed item's surface points,
        read from disk when its key matches, else built and saved.
        None for a moving item or when field_step is 0."""
        link = (self.visual if visual else self.shape)[b][0]
        if link is not None or not self.field_step:
            return None
        tree, lo, hi = self._tree(b, visual, frames, a)
        if id(tree) not in self._fields:
            cap = self.near + 2 * self.spacing + 2 * self.field_step + .001
            key = cache.digest(tree.data.tobytes(),
                               repr((1, self.field_step, cap)))
            data = cache.load(self.cache_dir, 'field', key)
            if data is None:
                grid = mesh.Field.build(tree, lo - cap, hi + cap,
                                        self.field_step, cap)
                cache.save(self.cache_dir, 'field', key, lo=grid.lo,
                           step=grid.step, cap=grid.cap, D=grid.D)
                self.stats['fields_built'] += 1
            else:
                grid = mesh.Field(data['lo'], float(data['step']),
                                  data['D'], float(data['cap']))
                self.stats['fields_loaded'] += 1
            self._fields[id(tree)] = grid
        return self._fields[id(tree)]

    def _memo_for(self, a, b, visual):
        """In: moving item, fixed item, visual flag. Out: one dict per
        cache level, joint cell -> cached mesh distance. Read from disk
        the first time, only from the file with exactly this key: URDF
        file, both shape files, both sets of surface points, and every
        parameter the values depend on."""
        name = (a, b, visual)
        if name in self._memo:
            return self._memo[name]
        tree = self._tree(b, visual, self.ck.transforms(self.state), a)[0]
        files = [self.urdf.read_bytes()]
        for table, item in ((self.shape, a),
                            (self.visual if visual else self.shape, b)):
            kind, data = table[item][2]
            files.append(Path(data[0]).read_bytes() if kind == 'mesh'
                         else repr((kind, data)))
        params = dict(version=1, near=self.near, spacing=self.spacing,
                      steps=self.cache_steps, levers=self._levers(a)[0],
                      pair=[a, b, bool(visual)])
        key = cache.digest(*files, self._local(a, b, 'checked').tobytes(),
                           tree.data.tobytes(), json.dumps(params))
        data = cache.load(self.cache_dir, 'memo', key) or {}
        levels = []
        for i in range(len(self.cache_steps)):
            cells = data.get(f'cells{i}', ())
            values = data.get(f'values{i}', ())
            levels.append({tuple(int(x) for x in c): float(v)
                           for c, v in zip(cells, values)})
        self._keys[name], self._memo[name] = key, levels
        return levels

    def save_cache(self):
        """Writes every mesh cache that got new values to cache_dir."""
        for name in sorted(self._dirty, key=str):
            arrays, joints = {}, len(self._levers(name[0])[0])
            for i, level in enumerate(self._memo[name]):
                cells = np.array(list(level), dtype=np.int64)
                arrays[f'cells{i}'] = cells.reshape(len(level), joints)
                arrays[f'values{i}'] = np.array(list(level.values()), float)
            cache.save(self.cache_dir, 'memo', self._keys[name], **arrays)
        self._dirty.clear()

    def cell_value(self, a, b, q, level, visual=False):
        """In: moving item, fixed item, six joints (rad), cache level.
        Out: the cached mesh distance (m): the direct value at the centre
        of the joint cell that holds q, minus cell_move. It is never
        above the direct value at q, and at most cache_loss below it.
        Computed once per cell. None if the item is not cached."""
        lev = self._levers(a) if a in self.shape else None
        if lev is None or level >= len(self.cache_steps):
            return None
        memo = self._memo_for(a, b, visual)[level]
        step = self.cache_steps[level]
        joints = [i for i, _ in lev[0]]
        cell = np.round(np.asarray(q, float)[joints] / step)
        key = tuple(int(c) for c in cell)
        if key in memo:
            self.stats['hits'][level] += 1
            return memo[key]
        self.stats['misses'][level] += 1
        centre = np.array(q, float)
        centre[joints] = cell * step
        frames = self.frames(centre, self.jaws[0])
        exact = self.mesh_distance(a, b, frames, visual)
        memo[key] = (np.inf if exact is None
                     else exact - self.cell_move(a, level))
        self._dirty.add((a, b, visual))
        return memo[key]

    def _tree(self, b, visual, frames, a=None):
        """In: item name, True for its visual mesh, link transforms,
        optionally the moving item a that will be measured against it.
        Out: (search tree of its world surface points, lowest corner,
        highest corner). Kept in memory for fixed items. With a, points
        that a can never come near are left out."""
        link, T, shape = (self.visual if visual else self.shape)[b]
        lev = None
        if a is not None and link is None:
            lev = self._levers(a)
        key = (b, visual, a if lev is not None else None)
        if key in self._trees:
            return self._trees[key]
        Y = move(T, mesh.surface(shape, self.spacing))
        if link is not None:
            Y = move(frames[link], Y)
        if lev is not None:
            centre = frames[lev[1]][:3, 3]
            far = lev[0][-1][1] + self.near + 2 * self.spacing + .002
            inside = np.linalg.norm(Y - centre, axis=1) <= far
            if inside.any():
                Y = Y[inside]
        out = (cKDTree(Y), Y.min(axis=0), Y.max(axis=0))
        if link is None:
            self._trees[key] = out
        return out

    def _candidates(self, a, b, part, frames, reach):
        """In: moving item a, fixed item b, part of a, link transforms,
        reach (m). Every surface point lies inside a sphere of its own
        cover, so a point of a can be within reach of b only if one of
        its spheres is within reach of a sphere of b.
        Out: numbers of those points of _local(a, b, part); None = all."""
        k, s = self.mov_at.get(a), self.set_at.get(b)
        if k is None or s is None or self.sets[s][1] is None:
            return None
        m = self.mov[k]
        key = (a, b, part)
        if key not in self._members:
            tree = cKDTree(self._local(a, b, part))
            lists = tree.query_ball_point(move(m[2], m[3].centers),
                                          m[3].radii + 1e-6)
            lists = [np.asarray(x, dtype=int) for x in lists]
            seen = np.zeros(tree.n, bool)
            for x in lists:
                seen[x] = True
            self._members[key] = (lists, np.flatnonzero(~seen))
        lists, loose = self._members[key]
        A = m[3].transformed(frames[m[1]] @ m[2])[0]
        D, rs = self.sets[s][2:4]
        gap = np.linalg.norm(A[:, None] - D[None], axis=2) - rs[None]
        active = np.flatnonzero(gap.min(axis=1) - m[3].radii <= reach)
        return np.unique(np.concatenate([lists[i] for i in active] + [loose]))

    def mesh_distance(self, a, b, frames, visual=False, part='checked',
                      field=True):
        """In: moving item name a, other item name b, link transforms.
        Measures from points on the surface of a to b (exact box or
        sphere, or points on its mesh). visual=True uses the visual mesh
        of b. part='allowed' measures only the part of a that an ALLOWED
        rule leaves unchecked; the default measures the rest.
        Out: distance (m), on the safe side: the true distance lies
        between this value and this value + 2 * spacing. Values above
        about 50 mm are cut off. None if a shape has no surface, or if
        that part of a is empty. field=False searches every point
        directly; the result is the same, only slower."""
        other = (self.visual if visual else self.shape).get(b)
        P = self._local(a, b, part) if a in self.shape else None
        if P is None or other is None or not len(P):
            return None
        link_a = self.shape[a][0]
        link, T, (kind, data) = other
        reach = self.near + 2 * self.spacing + .001
        if kind == 'mesh' and not visual:
            pick = self._candidates(a, b, part, frames, reach)
            P = P if pick is None else P[pick]
        X = P if link_a is None else move(frames[link_a], P)
        W = T if link is None else frames[link] @ T
        if kind == 'box':
            d = box_distance(X, np.linalg.inv(W), np.asarray(data)).min()
            return float(d) - self.spacing
        if kind == 'sphere':
            d = np.linalg.norm(X - W[:3, 3], axis=1).min() - data
            return float(d) - self.spacing
        if kind != 'mesh':
            return None
        tree, lo, hi = self._tree(b, visual, frames, a)
        X = X[np.all((X > lo - reach) & (X < hi + reach), axis=1)]
        grid = None
        if field and len(X):
            grid = self._field(b, visual, a, frames)
        d = mesh.closest(tree, X, reach, grid)
        return float(d) - 2 * self.spacing

    def _mesh_value(self, k, s, visual, frames, q):
        """In: moving item number, fixed set number, visual flag, link
        transforms, six joints or None. Out: mesh distance for the pair.
        With q and a cacheable item: the coarse cell value if it is
        above the margin, otherwise the next finer one. Every level is
        never above the directly measured value (see cell_value)."""
        a, b = self.mov[k][0], self.sets[s][0]
        self.stats['mesh'] += 1
        value = None
        for level in range(len(self.cache_steps) if q is not None else 0):
            value = self.cell_value(a, b, q, level, visual)
            if value is None or value > self.margin:
                break
        if value is None:
            self.stats['direct'] += 1
            value = self.mesh_distance(a, b, frames, visual)
            value = np.inf if value is None else value
        return value

    def _set_distance(self, k, s, C, frames, q=None):
        """In: moving item number, fixed set number, all moving sphere
        centres, link transforms, six joints (None = no cache).
        Out: the distance used for this pair: spheres, or the mesh
        surfaces when the pair is in MESH_PAIRS and the spheres are
        closer than the margin."""
        name, link = self.sets[s][0], self.sets[s][1]
        cover, keep = self.mov[k][3], self.keep[(k, s)]
        if not keep.any():
            return np.inf
        mine = C[self.off[k]:self.off[k + 1]][keep]
        d = pair_distance(mine, cover.radii[keep], *self.sets[s][2:4])
        if d <= self.margin and (self.mov[k][1], link) in self.mesh_pairs:
            visual = link in self.visual_links and name in self.visual
            d = self._mesh_value(k, s, visual, frames, q)
        return d

    def _scan(self, frames, note, q=None):
        """In: link transforms, callback note(distance, needed, a, b),
        six joints for the mesh cache. Measures every checked pair.
        Out: True if note asked to stop."""
        mov, r = self.mov, self.radii
        C, coarse = self.spheres(frames)
        for (name, _, Ti, half), idx in zip(self.boxes, self.box_idx):
            if not len(idx):
                continue
            d = box_distance(C[idx], Ti, half) - r[idx]
            k = int(np.argmin(d))
            if note(d[k], self.margin, mov[self.owner[idx[k]]][0], name):
                return True
        for name, tree, radius in self.clouds:
            d = tree.query(C)[0] - r - radius
            k = int(np.argmin(d))
            if note(d[k], self.margin, mov[self.owner[k]][0], name):
                return True
        for k, s in self.set_pairs:
            name, _, _, _, c, R = self.sets[s]
            d = np.linalg.norm(coarse[k] - c) - mov[k][3].coarse_radius - R
            if d <= self.near:
                d = self._set_distance(k, s, C, frames, q)
            if note(d, self.margin, mov[k][0], name):
                return True
        for a, b in self.mov_pairs:
            ca, cb = mov[a][3], mov[b][3]
            d = (np.linalg.norm(coarse[a] - coarse[b])
                 - ca.coarse_radius - cb.coarse_radius)
            if d <= self.near:
                d = pair_distance(C[self.off[a]:self.off[a + 1]], ca.radii,
                                  C[self.off[b]:self.off[b + 1]], cb.radii)
            if note(d, self.self_margin, mov[a][0], mov[b][0]):
                return True
        return False

    def slack(self, q, stop=None, found=None):
        """In: six joints (rad). Measures all pairs for every jaw value.
        Out: (slack, a, b, distance) of the worst pair, where
        slack = distance - required margin; slack <= 0 means not free.
        Far pairs use a lower bound, so the result is never optimistic.
        stop: return early once slack <= stop. found: list that receives
        every (distance, a, b) with slack <= 0."""
        best = [np.inf, '', '', np.inf]

        def note(d, need, a, b):
            s = float(d) - need
            if found is not None and s <= 0:
                found.append((float(d), a, b))
            if s < best[0]:
                best[:] = [s, a, b, float(d)]
            return stop is not None and s <= stop

        for jaw in self.jaws:
            if self._scan(self.frames(q, jaw), note, q):
                break
        return tuple(best)

    def free(self, q):
        """In: six joints (rad). Out: True if every pair keeps its margin."""
        return self.slack(q, stop=0.)[0] > 0.
