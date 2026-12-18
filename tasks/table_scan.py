"""Opt-in wrist-only table survey from HOME, then gated visual approach.

B points the optical axis using the three wrist joints. The camera and fingers
move on arcs. No point cloud fitting or IK runs inside either command loop.
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

from tasks.table_lock import acquire, inside, now, overview_xy
from tasks.table_observer import TableObserver


def corners(base, hint):
    """World metres. Use scene_locate's work area, not the edges of the physical bench."""
    points = [np.array([x, y]) for x in (.30, 1.50) for y in (.15, 1.55)]
    points.pop(int(np.argmin([np.linalg.norm(p - base) for p in points])))
    if hint is not None:
        points.sort(key=lambda p: np.linalg.norm(p - hint))
    return points


def direction(cam, target):
    delta = target - cam[:3, 3]
    return delta / max(1e-8, np.linalg.norm(delta))


def aim(camera, target, q, home, model, limit, *, clearance=None, roll_deg=0.):
    """Aim from a bounded wrist seed. Clearance is a search preference only.

    Joint moves interpolate a straight segment in joint space. Sample it here
    to steer away from high solutions. check_view still tests the dense path.
    """
    lo = np.maximum(model.lower[3:], np.maximum(home[3:], q[3:]) - limit)
    hi = np.minimum(model.upper[3:], np.minimum(home[3:], q[3:]) + limit)
    seed = np.clip(q[3:] + [0., 0., np.radians(roll_deg)], lo, hi)

    def residual(wrist):
        goal = np.r_[q[:3], wrist]
        cam = camera(goal)
        errors = np.r_[cam[:3, 2] - direction(cam, target), .06 * (wrist - seed)]
        if clearance is None:
            return errors
        # Prefer 5 mm of spare height. The hard limit is never relaxed.
        shortfall = [max(0., .005 - clearance(q + u * (goal - q))) for u in (.25, .5, .75, 1.)]
        return np.r_[errors, 100. * np.array(shortfall)]

    result = least_squares(residual, seed, bounds=(lo, hi), max_nfev=80)
    goal = np.r_[q[:3], result.x]
    cam = camera(goal)
    miss = np.degrees(np.arccos(np.clip(cam[:3, 2] @ direction(cam, target), -1, 1)))
    if not result.success or not (miss <= 18. and cam[2, 2] < 0.):
        raise ValueError(f'unreachable direction ({miss:.1f} deg off)')
    return goal


def require_home(ho):
    from tasks.home_pose import load_home, AT_HOME_RAD
    home, _ = load_home()
    ho.link.spin(.3)
    for arm in ('arm_a', 'arm_b'):
        q, _ = ho.c.snapshot(arm)
        if home[arm].shape != (6,) or not np.isfinite(home[arm]).all():
            raise RuntimeError(f'Invalid HOME for {arm}')
        delta = q - home[arm]
        delta[5] = (delta[5] + np.pi) % (2 * np.pi) - np.pi
        if not np.max(np.abs(delta)) <= AT_HOME_RAD:
            raise RuntimeError(f'{arm} must already be at saved HOME for a table scan')
    return ho.c.snapshot('arm_b')[0]


def check_view(ho, traj, state, target=None):
    """Check B's complete sampled path, with A fixed at its planned or measured pose."""
    from tasks.full_place import PREFIX
    a = ho.a
    travel = np.abs(np.degrees(traj.q[-1] - traj.q[0]))
    if travel.max() > min(a.max_travel_deg, a.max_look_travel_deg) + 1e-6 or travel[0] > a.max_look_base_deg:
        raise ValueError('camera joint travel exceeds look limit')
    poses = ho.T_wb @ traj.tcp
    z = poses[:, 2, 3]
    if z.min() < a.table_z + .10 or min(z[0], z[-1]) - z.min() > .05:
        raise ValueError('camera path dips too low')
    peak = float(np.max([ho.wrist_top(p) for p in poses]))
    if not peak < min(.920, a.max_wrist_z):
        raise ValueError(f'wrist height limit (peak {1000 * peak:.1f} mm)')
    st = state.copy()
    for q in traj.q:
        st.update({f'{PREFIX}arm_b_joint{i}': float(v) for i, v in enumerate(q)})
        if ho.b_in_zone(st):
            raise ValueError('wrist or gripper enters engine zone')
    if target is not None:
        for cam in poses @ np.linalg.inv(ho.T_c_tcp):
            if cam[:3, 2] @ direction(cam, target) < np.cos(np.radians(25)):
                raise ValueError('predicted loss of cover from camera view')
    problem = (ho.boxes.path_problem(traj.q, 'arm_b', state, every=1) or
               ho.boxes.ceiling_problem(traj.q, 'arm_b', state, a.frame_margin, every=1))
    if problem:
        raise ValueError(problem)
    return peak


def wrist_view(ho, camera, target, q, home, limit, state):
    """Try other wrist rolls only for planning rejections, never controller failures."""
    def clearance(joints):
        return min(.920, ho.a.max_wrist_z) - ho.wrist_top(ho.tcp_world(joints))

    reason = 'no wrist solution'
    for attempt, roll in enumerate((0., 25., -25., 50., -50.), 1):
        try:
            goal = aim(camera, target, q, home, ho.model, limit, clearance=clearance, roll_deg=roll)
            traj = ho.planner.plan_joint_trajectory(q, goal)
            peak = check_view(ho, traj, state)
        except ValueError as exc:
            reason = str(exc)
            continue
        cam = camera(goal)
        miss = np.degrees(np.arccos(np.clip(cam[:3, 2] @ direction(cam, target), -1, 1)))
        return goal, traj, peak, miss, attempt
    raise ValueError(f'5 wrist attempts rejected, last reason: {reason}')


def plan_sweep(ho, hint, home, ca, da, focus_only=False, sweep_when_seen=False):
    """Overview saw the cover (hint): one direct wrist view, no corner sweep, unless that view
    cannot be planned or sweep_when_seen. No hint: sweep the corners."""
    from tasks.full_place import PREFIX, stage_curve
    ho.link.spin(.3)
    st = ho.state().copy()
    st.update({f'{PREFIX}arm_a_joint{i}': float(v) for i, v in enumerate(ca(da))})
    tcp_cam = np.linalg.inv(ho.T_c_tcp)
    camera = lambda q: ho.tcp_world(q) @ tcp_cam
    limit = np.radians(min(70., ho.a.max_look_travel_deg, ho.a.max_travel_deg))
    q, views = (ho.c.snapshot('arm_b')[0] if focus_only else home), []
    targets = [] if focus_only else corners(ho.T_wb[:2, 3], hint)
    if hint is not None:
        targets.insert(0, hint)
    for xy in targets:
        target = np.r_[xy, ho.a.table_z + .014]
        try:
            goal, traj, peak, miss, attempt = wrist_view(ho, camera, target, q, home, limit, st)
        except ValueError as exc:
            if not views or np.max(np.abs(q - home)) < .01:
                print(f'Skipping view toward {xy} m: {exc}', flush=True)
                continue
            # Two extreme viewing directions can be too far apart for one turn.
            # Keep joints 0-2 fixed. Add neither leg unless both pass preflight.
            neutral = np.r_[q[:3], home[3:]]
            try:
                goal, traj, peak, miss, attempt = wrist_view(ho, camera, target, neutral, home, limit, st)
                back = ho.planner.plan_joint_trajectory(q, neutral)
                back_peak = check_view(ho, back, st)
            except ValueError as retry:
                print(f'Skipping view toward {xy} m: {exc}; from starting wrist: {retry}', flush=True)
                continue
            reset = stage_curve(back, 0, min(1., .24 / ho.a.velocity))
            ho.check_camera_return(*reset, ca, da)
            print(f'Return wrist only to starting angles, {reset[1]:.1f} s, '
                  f'peak wrist {back_peak * 1000:.1f} mm', flush=True)
            views.append(reset)
            q = neutral
        speed = min(1., .24 / ho.a.velocity)
        if not views and not focus_only:
            # Leave time for the seat camera to start as B completes its first turn.
            speed = min(speed, traj.time[-1] / (da + 4.))
        cb, db = stage_curve(traj, 0, speed)
        if not views and not focus_only:
            ho.pair_curves(cb, db, ca, da, 'Seat + first wrist view', table_views=True, plan_only=True)
        else:
            ho.check_camera_return(cb, db, ca, da)
        print(f'Look toward {xy} m, wrist change {np.round(np.degrees(goal[3:] - q[3:]), 1)} deg, '
              f'{db:.1f} s, peak wrist {peak * 1000:.1f} mm, aim error {miss:.1f} deg, '
              f'attempt {attempt}', flush=True)
        views.append((cb, db))
        q = goal
        if hint is not None and not focus_only and not sweep_when_seen and xy is targets[0]:
            print('Overview already sees the cover: one direct wrist view, no corner sweep.', flush=True)
            break
    if not views:
        raise RuntimeError('No clear wrist views from HOME')
    return views


def approach_step(ho, target, q, state):
    """Advance the optical centre by at most 14 cm toward top-down. Aim at the latest fix."""
    cam = ho.tcp_world(q) @ np.linalg.inv(ho.T_c_tcp)
    delta = target + [0., 0., ho.a.cover_view_h] - cam[:3, 3]
    distance = np.linalg.norm(delta)
    if distance <= .009 and cam[2, 2] < -np.cos(np.radians(4)):
        return None
    reason = 'IK failed'
    for step in (.14, .07, .035):
        goal = np.eye(4)
        goal[:3, 3] = cam[:3, 3] + delta * min(1., step / max(distance, 1e-8))
        z = direction(goal, target)
        y = np.cross(z, cam[:3, 0])
        if np.linalg.norm(y) < .1:
            raise RuntimeError('Cannot maintain camera roll')
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        for roll in np.radians([0, 15, -15, 30, -30]):
            u = x * np.cos(roll) + y * np.sin(roll)
            goal[:3, :3] = np.column_stack([u, np.cross(z, u), z])
            try:
                dest = ho.ik_world(goal @ ho.T_c_tcp, q)
                if np.max(np.abs(dest - q)) > np.radians(35):
                    raise ValueError('approach step exceeds 35 deg')
                traj = ho.planner.plan_joint_trajectory(q, dest)
                check_view(ho, traj, state, target)
                return traj
            except ValueError as exc:
                reason = str(exc)
    raise RuntimeError(f'No clear approach maintaining cover view: {reason}')


def survey(ho, out_dir, run, hint):
    import yaml
    path = out_dir / 'survey.yaml'
    cmd = [sys.executable, 'calibration/scene_locate.py', '--capture', '--table-z', str(ho.a.table_z),
           '--survey-output', str(path)]
    if hint is not None:
        cmd.extend(['--cover-near', *map(str, hint * 1000)])
    run(cmd, 'Overview during seat measurement')
    scene = yaml.safe_load(path.read_text())
    xy = overview_xy(scene.get('cover'))
    if xy is not None and hint is not None and np.linalg.norm(xy - hint) > .060:
        raise RuntimeError('Overview cover changed between views')
    return xy if xy is not None else hint


def start_scan(ho, out_dir, view, ca, da):
    """Prestart the camera worker. Only a one-byte signal runs in the 200 Hz loop."""
    ho.start_seat_job(out_dir, armed=True)
    with ho.seat_job.stdin as pipe:
        def capture():
            os.write(pipe.fileno(), b'C')

        ho.pair_curves(*view, ca, da, 'Seat + first wrist view', table_views=True, on_a_done=capture)
        os.write(pipe.fileno(), b'M')


def check_seat(ho):
    # seat_job reports match failures through its file even on exit code 0.
    result = ho.seat_job.poll()
    if result is not None:
        state = ho.seat_job_state()
        if result or not state.get('ok'):
            raise RuntimeError('Seat capture or match failed: ' + str(state.get('message')))


def scan(ho, cover, out_dir, run):
    """Return a confirmed close-up Fix, or None for a read-only preview."""
    import yaml
    from tasks.full_place import gate
    from tasks.pick_and_place import SCENE

    link, a = ho.link, ho.a
    home = require_home(ho)
    hint = overview_xy(cover)
    ca, da = ho.plan_a_to_seat()
    views = plan_sweep(ho, hint, home, ca, da)
    if not a.execute:
        print('READ ONLY: survey preview only. Approach needs live two-camera agreement.', flush=True)
        return None
    print('Seat camera and slow wrist scan. Clear the cell and hold the E-stop.', flush=True)
    gate(link.node, '')
    require_home(ho)
    ho.a_zone = True
    observer = TableObserver(link.node, link.buf, a.table_z)
    try:
        start_scan(ho, out_dir, views[0], ca, da)
        # A moving-frame observation may suggest a direction, never a lock.
        sample = observer.read()
        focus = None
        if sample is not None and 0 <= now(link.node) - sample[0] <= 2. and inside(sample[1]):
            focus = sample[1]
        reference = survey(ho, out_dir, run, hint)
        if reference is not None:
            focus = reference if hint is None else None
        for i, (curve, duration) in enumerate(views):
            check_seat(ho)
            if i:
                link.spin(.3)
                q = ho.c.snapshot('arm_b')[0]
                goal = curve(duration).copy()
                goal[:3] = q[:3]
                traj = ho.planner.plan_joint_trajectory(q, goal)
                check_view(ho, traj, ho.state())
                ho.move_traj(traj, scale=min(1., .24 / a.velocity))
            fix = acquire(observer, link.node, link.spin, reference)
            if fix is not None:
                break
            if i == len(views) - 1 and focus is not None:
                views.extend(plan_sweep(ho, focus, home, ca, da, focus_only=True))
                focus = None
        if fix is None:
            raise RuntimeError('No table cover confirmed by the wrist. No hand fallback.')
        deadline = time.monotonic() + 60
        while not ho.seat_job_state().get('captured'):
            if ho.seat_job.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Seat picture not confirmed')
            link.spin(.2)
        link.spin(.3)
        check_seat(ho)
        ho.a_park()
        ho.a_zone = False
        # A is out of the overview now. Refresh the actual scene used by pick_and_place,
        # including the engine check. A wrist-only candidate can never start an approach.
        run([sys.executable, 'calibration/scene_locate.py', '--capture', '--table-z', str(a.table_z),
             '--cover-near', *map(str, fix.xy * 1000)], 'Confirm cover and engine after arm A parks')
        scene = yaml.safe_load(SCENE.read_text())
        ref = overview_xy(scene.get('cover'))
        engine = np.array(scene.get('engine', {}).get('xy_mm', []), float) / 1000
        if engine.shape != (2,) or not np.linalg.norm(engine - ho.seat_xy) <= .060:
            raise RuntimeError('Overview engine did not match the starting scene')
        if ref is None or np.linalg.norm(ref - fix.xy) > .060:
            raise RuntimeError('Overview did not confirm the wrist detection')
        print(f'Cover confirmed at {np.round(fix.xy*1000, 1)} mm. Begin staged camera approach.', flush=True)
        gate(link.node, '')
        anchor = fix
        for _ in range(16):
            check_seat(ho)
            fix = acquire(observer, link.node, link.spin, ref, fix)
            anchor.check(fix, .040, 25.)
            link.spin(.2)
            q = ho.c.snapshot('arm_b')[0]
            traj = approach_step(ho, np.r_[fix.xy, a.table_z + .014], q, ho.state())
            if traj is None:
                break
            # The IK and frame checks can take seconds. Recheck *after* planning.
            def confirm():
                acquire(observer, link.node, link.spin, ref, fix, strict=True)
                check_seat(ho)
            ho.move_traj(traj, scale=min(1., .30 / a.velocity), before_move=confirm)
        else:
            raise RuntimeError('Table camera approach did not converge')
        print('Camera centred. Watching the cover while the seat match finishes.', flush=True)
        deadline = time.monotonic() + 300
        while ho.seat_job.poll() is None:
            if time.monotonic() > deadline:
                raise RuntimeError('Seat match timed out')
            acquire(observer, link.node, link.spin, ref, fix, strict=True)
        check_seat(ho)
        return acquire(observer, link.node, link.spin, ref, fix, strict=True)
    finally:
        observer.close()
        if ho.seat_job is not None and ho.seat_job.poll() is None:
            # fixture_match --save owns the calibration until it finishes or restores
            # the backup. Don't let a retry race that write after a search failure.
            print('No more motion. Waiting for the seat camera worker to finish.', flush=True)
            ho.seat_job.wait()
