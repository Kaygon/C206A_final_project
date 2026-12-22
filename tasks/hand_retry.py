"""Stationary handover fallback. Run IK and path checks only after servo() stops."""
from collections import Counter
import time

import numpy as np


def same_pose(d, ref, distance, degrees):
    # Unlike the outline comparison, a D flipping end-for-end invalidates a hand grasp.
    T, U = d.get('T_avg', d['T']), ref.get('T_avg', ref['T'])
    cosine = (np.trace(T[:3, :3].T @ U[:3, :3]) - 1.) / 2.
    return (d['hand'] == ref['hand'] and np.linalg.norm(T[:3, 3] - U[:3, 3]) <= distance
            and cosine >= np.cos(np.radians(degrees)))


def stable(a, d, now):
    return (d is not None and d.get('source') == 'track' and not d.get('lost')
            and d['hand'] in ('+x', '-x') and 0 <= now - d['stamp'] <= .6
            and d['still_s'] >= a.still_s and d['fit'] >= a.grasp_fit
            and d['tilt_deg'] <= a.max_tilt - 5. and np.isfinite(d['T']).all()
            and d['T'][2, 3] >= a.table_z + a.min_grasp_h)


def now(ho):
    return ho.link.node.get_clock().now().nanoseconds * 1e-9


def confirmed(ho, d, ref):
    return (stable(ho.a, d, now(ho)) and d['stamp'] > ref['stamp']
            and same_pose(d, ref, min(.010, ho.a.abort_move_m), 8.))


def seeds(q, model):
    # Seeds are IK initial guesses only. Never send a seed as a command.
    yield q.copy()
    for j in (4, 3, 5, 2, 1):
        for offset in (.35, -.35):
            s = q.copy()
            s[j] += offset
            yield np.clip(s, model.lower, model.upper)


def candidates(ho, q, plate, grasp, rejected):
    a = ho.a
    options = []
    for gap in (a.standoff, a.standoff + .03, a.standoff + .06):
        for flip in (False, True):
            goal = grasp.copy()
            if flip:
                goal[:3, :2] *= -1  # roll about TCP z, same free end and approach normal
            goal[:3, 3] += plate[:3, 2] * (a.insertion + gap)
            if (not np.all((goal[:3, 3] >= ho.box[::2]) & (goal[:3, 3] <= ho.box[1::2]))
                    or not ho.wrist_top(goal) < a.max_wrist_z):
                rejected['workspace/height'] += 1
                continue
            for seed in seeds(q, ho.model):
                try:
                    dest = ho.ik_world(goal, seed)
                except ValueError:
                    rejected['IK'] += 1
                    continue
                travel = np.max(np.abs(dest - q))
                if not travel <= a.max_jump:
                    rejected['joint jump'] += 1
                    continue
                if any(np.max(np.abs(other[1] - dest)) < .001 for other in options):
                    continue
                options.append((travel, dest, gap, flip))
    return sorted(options, key=lambda item: item[0])


def screen(ho, traj, state, prefix, plate, min_gap):
    a = ho.a
    arcs = ho.T_wb @ traj.tcp
    pos = arcs[:, :3, 3]
    if not np.all((pos >= ho.box[::2]) & (pos <= ho.box[1::2])):
        return 'outside work box'
    if not all(ho.wrist_top(T) < a.max_wrist_z for T in arcs):
        return 'wrist height'
    if not np.all((pos - plate[:3, 3]) @ plate[:3, 2] >= min_gap):
        return 'approach clearance'
    if ho.a_zone:
        st = state.copy()
        for q in traj.q:
            st.update({f'{prefix}arm_b_joint{i}': float(v) for i, v in enumerate(q)})
            if ho.b_in_zone(st):
                return 'engine zone'
    return (ho.boxes.path_problem(traj.q, 'arm_b', state, every=1) or
            ho.boxes.ceiling_problem(traj.q, 'arm_b', state, a.frame_margin, every=1))


def plan(ho, d):
    from perception import plate_geometry as pg
    from tasks.full_place import PREFIX
    a = ho.a
    ho.link.spin(.25)
    state = ho.state()
    q = ho.c.snapshot('arm_b')[0]
    T = d['T']
    current = ho.tcp_world(q)
    G, width = pg.grasp_pose(T, d['hand'], current[:3, :3], ho.poly, a.grasp_offset, a.insertion)
    if G is None or not 0 < width <= a.max_opening:
        raise ValueError('no valid free-end grip width')
    start_gap = (current[:3, 3] - T[:3, 3]) @ T[:3, 2]
    floor = max(a.pre_gap + .04, min(a.standoff, start_gap) - .002)
    rejected = Counter()
    for travel, dest, gap, flip in candidates(ho, q, T, G, rejected):
        try:
            align = ho.planner.plan_joint_trajectory(q, dest)
            # Verify the original approach can continue from this exact IK branch.
            pre = G.copy()
            if flip:
                pre[:3, :2] *= -1
            pre[:3, 3] += T[:3, 2] * (a.insertion + a.pre_gap)
            qp = ho.ik_world(pre, dest)
            if not np.max(np.abs(qp - dest)) <= a.max_jump:
                rejected['pre-gap jump'] += 1
                continue
            approach = ho.planner.plan_joint_trajectory(dest, qp)
            end = G.copy()
            end[:3, :3] = pre[:3, :3]
            insertion = ho.planner.plan_cartesian_trajectory(qp, ho.T_bw @ end, stage=0)
        except ValueError:
            rejected['approach/insert IK'] += 1
            continue
        problem = (screen(ho, align, state, PREFIX, T, floor)
                   or screen(ho, approach, state, PREFIX, T, a.pre_gap - .002)
                   or screen(ho, insertion, state, PREFIX, T, -a.insertion - .002))
        if problem:
            rejected[problem] += 1
            continue
        print(f'Hand IK: gap {gap*1000:.0f} mm, roll {180 if flip else 0} deg, '
              f'max turn {np.degrees(travel):.1f} deg. Sampled checks only.', flush=True)
        return align, state, floor
    raise ValueError('No clear hand alignment: ' + ', '.join(f'{k} x{n}' for k, n in rejected.items()))


def align_once(ho, ref, plan_data, deadline):
    """Execute only the reviewed alignment, never a precomputed approach or grasp."""
    from tasks.full_place import PREFIX, gate, stage_curve
    a = ho.a
    traj, state, floor = plan_data
    print('Alternate hand alignment. Review clearance to the hand and cell before approving.', flush=True)
    gate(ho.link.node, '')
    ho.link.spin(.3)
    actual = ho.state()
    if any(abs(actual[f'{PREFIX}arm_a_joint{i}'] - state[f'{PREFIX}arm_a_joint{i}']) > .003 for i in range(6)):
        raise RuntimeError('Arm A moved since hand planning')
    problem = screen(ho, traj, actual, PREFIX, ref['T'], floor)
    if problem:
        raise RuntimeError(problem)
    q, jaw = ho.here()
    if not jaw >= .99 or not np.max(np.abs(q - traj.q[0])) <= .003:
        raise RuntimeError('Arm B or jaw changed since hand planning')
    curve, dur = stage_curve(traj, 0, min(1., a.approach_vmax / a.velocity))
    def tracked():
        return confirmed(ho, ho.link.plate(), ref)

    if not tracked() or time.monotonic() >= deadline:
        raise RuntimeError('Hand alignment expired or plate changed after planning')

    def done(q, v, goal, elapsed):
        if not tracked():
            return 'plate lost, moved or no longer stable'
        if elapsed >= dur and np.max(np.abs(q - traj.q[-1])) < .002 and np.max(np.abs(v)) < .005:
            return 'aligned'
        return None

    result, _ = ho.c.servo(lambda q, t: curve(min(t, dur)), done, vmax=a.approach_vmax,
                           amax=a.follow_amax, vlin=a.approach_mps, fk=ho.model.fk,
                           max_time=min(deadline - time.monotonic(), dur + 10.),
                           lower=ho.model.lower, upper=ho.model.upper)
    if result != 'aligned':
        raise RuntimeError(f'Hand alignment stopped: {result}')
    ho.link.spin(.15)
    if not tracked():
        raise RuntimeError('Plate changed at end of hand alignment')
