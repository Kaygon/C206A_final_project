"""Diagnostic-only post-lift transfer and straight insertion (SI units)."""
from dataclasses import dataclass
import numpy as np
from .trajectory_planner import Trajectory, TrajectoryPlanner
from .motion_limits import MotionLimits


def rigid_transform(value):
    T = np.asarray(value, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-6, rtol=0)):
        raise ValueError('Expected finite proper SE(3) matrix (metres)')
    return T.copy()


def target_tcp(T_grasp, T_lift, spec):
    if spec.get('frame') != 'arm_b_base':
        raise ValueError('Target and approach direction must use arm_b_base')
    mode = spec['mode']
    T = rigid_transform(spec['transform'])
    if mode == 'tcp_goal':
        return T
    if mode == 'original_part_delta':
        return rigid_transform(T @ rigid_transform(T_grasp))
    if mode == 'lifted_part_delta':
        return rigid_transform(T @ rigid_transform(T_lift))
    raise ValueError('Unknown target mode: ' + str(mode))


def concatenate(segments):
    times, qs, poses, stages = [], [], [], []
    offset = 0.
    for k, seg in enumerate(segments):
        if k and not np.allclose(segments[k-1].q[-1], seg.q[0], atol=1e-9, rtol=0):
            raise ValueError('Discontinuous segment boundary')
        sl = slice(1 if k else 0, None)
        times.append(seg.time[sl] + offset)
        qs.append(seg.q[sl]); poses.append(seg.tcp[sl]); stages.append(seg.stage[sl])
        offset += float(seg.time[-1])
    return Trajectory(np.concatenate(times), np.concatenate(qs),
                      np.concatenate(poses), np.concatenate(stages))


@dataclass
class MatingPlan:
    trajectory: Trajectory
    T_grasp: np.ndarray
    T_lift: np.ndarray
    T_pre: np.ndarray
    T_goal: np.ndarray
    transfer_duration: float  # nominal seconds; scale separately


def plan_mating(model, q_grasp, q_lift, spec, limits=None):
    limits = limits if limits is not None else MotionLimits()
    planner = TrajectoryPlanner(model, velocity=limits.velocity,
                                acceleration=limits.acceleration)
    q_grasp = np.asarray(q_grasp, dtype=float)
    q_lift = np.asarray(q_lift, dtype=float)
    if q_grasp.shape != (6,) or q_lift.shape != (6,):
        raise ValueError('Expected two six-joint configurations')
    planner.check_q(q_grasp); planner.check_q(q_lift)
    T_grasp = model.fk(q_grasp); T_lift = model.fk(q_lift)
    goal = target_tcp(T_grasp, T_lift, spec)
    n = np.asarray(spec['approach_direction'], dtype=float)
    d = float(spec['approach_distance_m'])
    if (n.shape != (3,) or not np.isfinite(n).all()
            or np.linalg.norm(n) < 1e-8 or not np.isfinite(d) or d <= 0):
        raise ValueError('Expected nonzero outward direction and positive approach distance')
    pre = goal.copy(); pre[:3, 3] += d * n / np.linalg.norm(n)
    segments = []
    q = q_lift
    for waypoint in [*spec.get('via_tcp_poses', []), pre]:
        seg = planner.plan_cartesian_trajectory(q, rigid_transform(waypoint), stage=3)
        segments.append(seg); q = seg.q[-1]
    transfer_duration = sum(float(s.time[-1]) for s in segments)
    segments.append(planner.plan_cartesian_trajectory(q, goal, stage=4))
    return MatingPlan(concatenate(segments), T_grasp, T_lift, pre, goal, transfer_duration)
