"""Report for plan_cli --diagnose. Prints only; nothing moves.

For every pair the spheres call too close, and every pair of MESH_PAIRS:
sphere distance and mesh distance side by side, and what the planner uses.
Then facts about the model (mesh sizes, arm base against the mount).
"""
from pathlib import Path

import numpy as np

from . import mesh
from .scene import box_distance, move


def mm(value):
    """In: metres or None. Out: text in whole millimetres, '-' for None."""
    return '-' if value is None else f'{value * 1000:.0f}'


def checked_pairs(scene):
    """In: Scene. Out: list of (moving item number, 'box' | 'set' | 'mov',
    other item number, other name, needed distance) for every pair the
    planner checks (point clouds left out)."""
    out = []
    for j, idx in enumerate(scene.box_idx):
        for k in np.unique(scene.owner[idx]):
            out.append((int(k), 'box', j, scene.boxes[j][0], scene.margin))
    for k, s in scene.set_pairs:
        out.append((k, 'set', s, scene.sets[s][0], scene.margin))
    for a, b in scene.mov_pairs:
        out.append((a, 'mov', b, scene.mov[b][0], scene.self_margin))
    return out


def closest_sphere(scene, C, k, kind, j):
    """In: Scene, all moving sphere centres, moving item number, kind and
    number of the other item. Uses every sphere of the moving item.
    Out: (sphere distance, number of the closest sphere of item k)."""
    mine = C[scene.off[k]:scene.off[k + 1]]
    r = scene.mov[k][3].radii
    if kind == 'box':
        d = box_distance(mine, *scene.boxes[j][2:4]) - r
    else:
        if kind == 'set':
            D, rs = scene.sets[j][2:4]
        else:
            D = C[scene.off[j]:scene.off[j + 1]]
            rs = scene.mov[j][3].radii
        gap = np.linalg.norm(mine[:, None] - D[None], axis=2) - rs[None]
        d = gap.min(axis=1) - r
    i = int(np.argmin(d))
    return float(d[i]), i


def pair_rows(scene, frames, q, log):
    """In: Scene, link transforms, six joints, print function. Prints
    one block per pair that the spheres call too close or that is in
    MESH_PAIRS. 'planner uses' includes the mesh cache, so for a cached
    pair it can be lower than 'mesh' by up to the cache loss."""
    C, _ = scene.spheres(frames)
    log('Distances in mm. spheres: sphere model, whole link. mesh: '
        'surface points against the collision shape. visual: against '
        'the visual mesh. overshoot = mesh - spheres.')
    for k, kind, j, other, need in checked_pairs(scene):
        m = scene.mov[k]
        d, i = closest_sphere(scene, C, k, kind, j)
        exact = (kind == 'set'
                 and (m[1], scene.sets[j][1]) in scene.mesh_pairs)
        if d > need and not exact:
            continue
        used = d
        if kind == 'set':
            used = scene._set_distance(k, j, C, frames, q)
        surf = scene.mesh_distance(m[0], other, frames)
        vis = scene.mesh_distance(m[0], other, frames, visual=True)
        over = None if surf is None else surf - d
        verdict = 'ok' if used > need else 'TOO CLOSE'
        log(f'{m[0]} / {other}')
        log(f'  spheres {mm(d)} | mesh {mm(surf)} | visual {mm(vis)} | '
            f'overshoot {mm(over)} | planner uses {mm(used)}, '
            f'needs more than {mm(need)}: {verdict}')
        c = move(m[2], m[3].centers[i:i + 1])[0] * 1000
        log(f'  closest sphere: radius {mm(m[3].radii[i])}, centre '
            f'x {c[0]:.0f} y {c[1]:.0f} z {c[2]:.0f} in {m[1]}, '
            f'{np.hypot(c[1], c[2]):.0f} from its x axis')
        part = scene.mesh_distance(m[0], other, frames, part='allowed')
        if part is not None:
            R = scene._radius(m[1], scene.links.get(other))
            log(f'  allowed part (within {mm(R)} of the x axis of '
                f'{m[1]}): mesh {mm(part)}, not checked; the mesh '
                f'column above is the rest of the link')


def swept_cylinder(scene, rule, q):
    """In: Scene, one ALLOWED rule, six joints. The allowed part lies
    inside a cylinder around the moving link's x axis. Turns joint 0
    through a full turn and measures that cylinder against the fixed link.
    Out: smallest distance (m, negative = the cylinder cuts the fixed
    link), or None if the rule does not apply to this scene."""
    a, b, R = rule['moving'], rule['fixed'], float(rule['radius'])
    if a not in scene.shape or b not in scene.shape:
        return None
    P = scene._local(a, b, 'allowed')
    if P is None or not len(P):
        return None
    jaw = scene.jaws[0]
    Y = scene._tree(b, False, scene.frames(q, jaw))[0].data
    x0, x1 = P[:, 0].min(), P[:, 0].max()
    best = np.inf
    for j0 in np.linspace(-np.pi, np.pi, 73):
        frames = scene.frames(np.r_[j0, q[1:]], jaw)
        L = move(np.linalg.inv(frames[a]), Y)
        rho = np.hypot(L[:, 1], L[:, 2]) - R
        dx = np.maximum(np.maximum(x0 - L[:, 0], L[:, 0] - x1), 0)
        d = np.where(dx > 0, np.hypot(np.maximum(rho, 0), dx), rho)
        best = min(best, float(d.min()))
    return best - scene.spacing


def model_facts(scene, frames, log):
    """In: Scene, link transforms, print function. Prints mesh sizes with
    their URDF scale, and where the arm B base sits against the mount."""
    for name in ('arm_b_upper_arm_link', 'arm_b_base_link',
                 'mount_base_link'):
        for tag, table in (('collision', scene.shape),
                           ('visual', scene.visual)):
            if name not in table or table[name][2][0] != 'mesh':
                continue
            path, scale = table[name][2][1]
            P = mesh.surface(table[name][2], scene.spacing)
            size = np.round((P.max(axis=0) - P.min(axis=0)) * 1000)
            log(f'{name} {tag} mesh {Path(path).name}: size x y z = '
                f'{size.tolist()} mm, URDF scale {scale}')
    if 'arm_b_base_link' not in scene.shape:
        return
    o, axis = frames['arm_b_base_link'][:3, 3], frames['arm_b_base_link'][:3, 2]
    Y = scene._tree('arm_b_base_link', False, frames)[0].data
    h = (Y - o) @ axis
    log(f'arm_b_base_link mesh along the base axis: from {mm(h.min())} '
        f'to {mm(h.max())} mm (0 = base origin = mount_end_b_link)')
    for tag, visual in (('collision', False), ('visual', True)):
        table = scene.visual if visual else scene.shape
        if 'mount_base_link' not in table:
            continue
        tree = scene._tree('mount_base_link', visual, frames)[0]
        log(f'arm B base origin to the nearest surface of the mount '
            f'{tag} mesh: {mm(tree.query(o)[0])} mm '
            f'(+- {mm(scene.spacing)})')


def report(scene, q, log=print):
    """In: Scene, six arm B joints (rad), print function. Prints the full
    diagnose report for this configuration (first jaw value for the
    table, every jaw value for the verdict at the end)."""
    q = np.asarray(q, float)
    frames = scene.frames(q, scene.jaws[0])
    log(f'moving items: {len(scene.mov)}, spheres: {len(scene.radii)}, '
        f'fixed boxes: {len(scene.boxes)}, fixed sphere sets: '
        f'{len(scene.sets)}, point clouds: {len(scene.clouds)}')
    log('--- pairs ---')
    pair_rows(scene, frames, q, log)
    log('--- mesh cache ---')
    for name in sorted({a for a, _ in scene.mesh_pairs}):
        for level, step in enumerate(scene.cache_steps):
            loss = scene.cache_loss(name, level)
            if loss is not None:
                log(f'{name}, level {level}: one value per {step} rad cell '
                    f'of its joints; never above the direct value, at '
                    f'most {loss * 1000:.1f} mm below it')
    scene.save_cache()
    log('--- allowed parts ---')
    for rule in scene.allowed:
        d = swept_cylinder(scene, rule, q)
        state = 'not in this scene' if d is None else (
            f'clears it by {mm(d)} mm over a full turn of joint 0 '
            f'({"valid" if d > 0 else "NOT VALID, lower the radius"})')
        log(f"{rule['moving']} within {mm(float(rule['radius']))} mm of "
            f"its x axis, against {rule['fixed']}: the enclosing "
            f'cylinder {state}')
    log('--- model facts ---')
    model_facts(scene, frames, log)
    log('--- verdict (what the planner decides) ---')
    found = []
    slack, a, b, dist = scene.slack(q, found=found)
    log(f'closest pair: {a} / {b}, {mm(dist)} mm (slack {mm(slack)} mm)')
    if not found:
        log('DIAGNOSE: this state is free')
    for d, x, y in sorted(set(found)):
        log(f'TOO CLOSE: {x} / {y}: {mm(d)} mm')
