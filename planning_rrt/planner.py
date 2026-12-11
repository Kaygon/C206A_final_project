"""Plan a collision-free joint trajectory for arm B. Plans only.

plan() -> Plan. save_plan()/load_plan() write and read a .npz file with the
same keys as the team's frozen_trajectory.npz (time, q, tcp, stage,
joint_names, state_names, state_values, urdf_sha256, created_unix, base,
tip, motion_limits) plus the waypoints, segment durations and obstacles.
Nothing here talks to ROS or to an arm.
"""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from motion_planning.motion_limits import MotionLimits
from motion_planning.robot_kinematics import RobotKinematics

from . import rrt, timing
from .scene import ARM_JOINTS, BASE, CALIB, TIP, URDF, Scene

IK_POSITION_TOL = .001
IK_ROTATION_TOL = np.deg2rad(.2)
# Extra IK seed: the pre-place joints taught on Dec 10 (rad).
TAUGHT_PRE_PLACE = np.radians([-55.2, -41.7, -86.4, 6.0, 51.7, -140.4])


class PlanningError(RuntimeError):
    """Base class: no plan was produced."""


class StartInCollision(PlanningError):
    """The start joints are outside limits or too close to something."""


class GoalInCollision(PlanningError):
    """The goal is outside limits or too close to something."""


class GoalUnreachable(PlanningError):
    """Inverse kinematics found no joint solution for the goal pose."""


class NoPathFound(PlanningError):
    """RRT-Connect used its whole budget without joining start and goal."""


@dataclass
class Plan:
    """A timed joint trajectory and what it was planned against.

    time (s, at planning caps), q (rad), tcp (4x4 arm_b_base-from-tcp),
    stage (all 0), segment (index of the straight segment per sample),
    waypoints and durations (the exact curve), state (every joint of the
    cell at planning time), limits (MotionLimits), jaws, margin,
    obstacles (list of dicts), ignore_pairs, min_slack (planner's own
    sampled value, m), created (unix time).
    """
    time: np.ndarray
    q: np.ndarray
    tcp: np.ndarray
    stage: np.ndarray
    segment: np.ndarray
    waypoints: np.ndarray
    durations: np.ndarray
    state: dict
    limits: MotionLimits
    jaws: list
    margin: float
    obstacles: list = field(default_factory=list)
    ignore_pairs: list = field(default_factory=list)
    min_slack: float = float('nan')
    created: float = 0.
    sim: dict = None      # SIM mark (see sim.tag), None for a live plan

    def curve(self):
        """Out: (curve, duration) at execution speed (time / speed_scale).
        curve(t) takes elapsed seconds and returns six joint angles, the
        form control.trajectory_controller.TrajectoryController.run takes."""
        c = timing.Curve(self.waypoints, self.durations / self.limits.speed_scale)
        return c, c.duration

    @property
    def unmeasured(self):
        """Out: names of obstacles still marked UNMEASURED."""
        return [o['name'] for o in self.obstacles if o.get('UNMEASURED')]


def inside_limits(model, q):
    """In: kinematic model, six joints. Out: True if finite and in limits."""
    q = np.asarray(q, float)
    return bool(q.shape == (6,) and np.isfinite(q).all()
                and np.all(q >= model.lower) and np.all(q <= model.upper))


def describe(found):
    """In: list of (distance, a, b). Out: readable text, closest first."""
    rows = sorted(set(found))[:8]
    return '; '.join(f'{a} / {b}: {d * 1000:.0f} mm' for d, a, b in rows)


def require_free(model, scene, q, error, label):
    """In: model, scene, joints, exception class, text label.
    Raises the exception if q is outside limits or not free."""
    if not inside_limits(model, q):
        raise error(f'{label} joints are outside the URDF joint limits: '
                    f'{np.round(np.degrees(q), 1).tolist()} deg')
    found = []
    scene.slack(q, found=found)
    if found:
        raise error(f'{label} is too close to: {describe(found)}')


def solve_goal(model, scene, goal_pose, start, rng, tries=400):
    """In: model, scene, 4x4 arm_b_base-from-tcp goal, start joints,
    random generator. Runs the team's IK from the start, from the taught
    pre-place joints and from random seeds over the whole joint range.
    Out: the free solution closest to the start (smallest largest joint
    change; ties go to the least wrist rotation).
    Raises GoalUnreachable or GoalInCollision."""
    start = np.asarray(start, float)
    seeds = [start, TAUGHT_PRE_PLACE]
    seeds += list(rng.uniform(model.lower, model.upper, (tries, 6)))
    reachable = []
    for seed in seeds:
        try:
            rc, q, (pos, rot) = model.solve(goal_pose, seed)
        except (ValueError, RuntimeError):
            continue
        ok = rc >= 0 and pos <= IK_POSITION_TOL and rot <= IK_ROTATION_TOL
        if not ok or not inside_limits(model, q):
            continue
        if not any(np.abs(q - r).max() < 1e-3 for r in reachable):
            reachable.append(q)
    if not reachable:
        raise GoalUnreachable('IK found no solution inside the joint '
                              f'limits ({len(seeds)} seeds)')
    free = [q for q in reachable if scene.free(q)]
    if not free:
        found = []
        scene.slack(reachable[0], found=found)
        raise GoalInCollision(f'all {len(reachable)} IK solutions are too '
                              f'close to something, e.g. {describe(found)}')

    def cost(q):
        change = np.abs(q - start)
        return float(change.max()), float(change[3:].sum())
    return min(free, key=cost)


def plan(start, state, obstacles=(), goal_joints=None, goal_pose=None,
         jaws=None, margin=.02, self_margin=0., limits=None,
         ignore_pairs=(), seed=0, pad=1.0, step=.2, edge_step=.005,
         max_iter=3000, urdf=URDF, log=print, calib=CALIB):
    """Plan arm B from start to goal around the obstacles.

    In: start: six arm B joints (rad). state: dict with every joint of the
        cell (arm A and jaws are frozen at these values). obstacles: list
        of dicts as in obstacles.yaml. goal_joints: six joints (rad) OR
        goal_pose: 4x4 arm_b_base-from-arm_b_tcp. jaws: arm B jaw
        fractions to check. margin: distance kept to everything else (m).
        limits: MotionLimits (default 0.15 rad/s, 0.30 rad/s^2, 0.5).
        pad: the random samples stay within start/goal +- pad (rad).
        step / edge_step: tree growth and edge test resolution (rad).
        calib: calibration file, or a dict frame -> 4x4 (simulation).
    Out: Plan. Raises a PlanningError subclass when there is no plan.
    """
    if (goal_joints is None) == (goal_pose is None):
        raise ValueError('give exactly one of goal_joints and goal_pose')
    limits = limits if limits is not None else MotionLimits()
    model = RobotKinematics(str(urdf), BASE, TIP)
    if list(model.names) != ARM_JOINTS:
        raise ValueError('URDF joint names differ from the expected arm B names')
    limits.check_urdf(str(urdf), model.names)
    start = np.asarray(start, float)
    state = {k: float(v) for k, v in state.items()}
    state.update(zip(ARM_JOINTS, map(float, start)))
    scene = Scene(state, obstacles, jaws, margin, self_margin,
                  ignore_pairs, urdf, calib)
    rng = np.random.default_rng(seed)
    try:
        return _search(model, scene, start, state, obstacles, goal_joints,
                       goal_pose, limits, ignore_pairs, rng, pad, step,
                       edge_step, max_iter, margin, log)
    finally:
        scene.save_cache()


def _search(model, scene, start, state, obstacles, goal_joints, goal_pose,
            limits, ignore_pairs, rng, pad, step, edge_step, max_iter,
            margin, log):
    """In: the prepared model, scene and arguments of plan(). Does the
    search and the timing. Out: Plan, or raises a PlanningError."""
    require_free(model, scene, start, StartInCollision, 'start')
    if goal_joints is not None:
        goal = np.asarray(goal_joints, float)
        require_free(model, scene, goal, GoalInCollision, 'goal')
    else:
        goal = solve_goal(model, scene, np.asarray(goal_pose, float),
                          start, rng)
    log(f'goal joints (deg): {np.round(np.degrees(goal), 1).tolist()}')

    lo = np.maximum(model.lower, np.minimum(start, goal) - pad)
    hi = np.minimum(model.upper, np.maximum(start, goal) + pad)

    def is_free(q):
        return scene.free(q)

    path = rrt.rrt_connect(start, goal, is_free, lo, hi, rng, step,
                           edge_step, max_iter, log)
    if path is None:
        raise NoPathFound(f'no path after {max_iter} iterations; this is '
                          'not a proof that no path exists')
    log(f'raw path: {len(path)} points; shortening')
    path = rrt.shortcut(path, is_free, edge_step)
    if not rrt.path_free(path, is_free, edge_step):
        raise PlanningError('final path failed its own re-check (bug)')

    waypoints = np.array(path)
    seg = timing.durations(waypoints, limits.velocity, limits.acceleration)
    t, q, segment = timing.sample(waypoints, seg)
    tcp = np.array([model.fk(x) for x in q])
    picks = np.unique(np.linspace(0, len(q) - 1, 200).astype(int))
    min_slack = min(scene.slack(q[i])[0] for i in picks)
    return Plan(t, q, tcp, np.zeros(len(t), int), segment, waypoints, seg,
                state, limits, list(scene.jaws), float(margin),
                [dict(o) for o in obstacles], [list(p) for p in ignore_pairs],
                float(min_slack), time.time())


def _plain(value):
    """JSON helper: numpy arrays and numbers become lists and floats."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def save_plan(plan, path, urdf=URDF):
    """In: Plan, output .npz path. Writes the file (never overwrites).
    Out: sha256 of the written file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'{path} exists; choose a new name')
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(plan.state)
    with path.open('wb') as f:
        np.savez_compressed(
            f, time=plan.time, q=plan.q, tcp=plan.tcp, stage=plan.stage,
            joint_names=np.array(ARM_JOINTS), state_names=np.array(names),
            state_values=np.array([plan.state[n] for n in names]),
            urdf_sha256=hashlib.sha256(Path(urdf).read_bytes()).hexdigest(),
            created_unix=plan.created, base=BASE, tip=TIP,
            motion_limits=np.array(plan.limits.values),
            segment=plan.segment, waypoints=plan.waypoints,
            durations=plan.durations, jaws=np.array(plan.jaws),
            margin=plan.margin, min_slack=plan.min_slack,
            obstacles_json=json.dumps(plan.obstacles, default=_plain),
            ignore_pairs_json=json.dumps(plan.ignore_pairs),
            sim_json=json.dumps(plan.sim) if plan.sim else '',
            planner='planning_rrt')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan(path):
    """In: .npz written by save_plan. Out: (Plan, sha256 of the file)."""
    raw = Path(path).read_bytes()
    with np.load(Path(path), allow_pickle=False) as f:
        state = dict(zip(f['state_names'].tolist(),
                         f['state_values'].tolist()))
        plan = Plan(f['time'], f['q'], f['tcp'], f['stage'], f['segment'],
                    f['waypoints'], f['durations'], state,
                    MotionLimits(*f['motion_limits'].tolist()),
                    f['jaws'].tolist(), float(f['margin']),
                    json.loads(str(f['obstacles_json'])),
                    json.loads(str(f['ignore_pairs_json'])),
                    float(f['min_slack']), float(f['created_unix']))
        if 'sim_json' in f.files and str(f['sim_json']):
            plan.sim = json.loads(str(f['sim_json']))
    return plan, hashlib.sha256(raw).hexdigest()
