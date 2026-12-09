"""Timing of the planner and of the independent check. Nothing moves.

Needs no robot and no ROS node. Run from the repository root:

  python3 -m planning_rrt.time_check
  python3 -m planning_rrt.time_check --full-check
  python3 -m planning_rrt.time_check --state-json /tmp/state.json

Prints: time per configuration test (200 random configurations near the
start) and how many used the mesh path; planning time for one fixed start
and goal with a fixed seed; time of the independent re-check of that plan
(measured on a few configurations and scaled up, or in full with
--full-check).
"""
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from . import check_trajectory as ct
from . import planner
from .plan_cli import offline_state
from .scene import ARM_JOINTS, MESH_PAIRS, Scene
from .scene import load_obstacles, required_joints

START_DEG = [-40.9, -33.6, -88.9, -28.9, 68.4, -161.5]     # pose 5
GOAL_DEG = [-42.8, -29.2, -100.3, 18.1, 89.6, -73.1]       # pose 4


def quiet(*_):
    """Log function that prints nothing."""


def clock(function, *args):
    """In: function and arguments. Out: (result, seconds it took)."""
    tic = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - tic


def joint_limits(scene):
    """In: Scene. Out: (lower, upper) of the six arm B joints (rad)."""
    limit = {j.get('name'): j.find('limit')
             for j in scene.ck.root.findall('joint')}
    lo = [float(limit[n].get('lower')) for n in ARM_JOINTS]
    hi = [float(limit[n].get('upper')) for n in ARM_JOINTS]
    return np.array(lo), np.array(hi)


def time_configurations(scene, start, seed, count=200):
    """In: Scene, start joints, seed. Tests `count` random configurations
    within 0.5 rad of the start. Prints the time per test."""
    _, first = clock(scene.free, start)
    print(f'first test (reads the meshes): {first:.2f} s')
    rng = np.random.default_rng(seed)
    lo, hi = joint_limits(scene)
    configs = np.clip(start + rng.uniform(-.5, .5, (count, 6)), lo, hi)
    before = cache_counts(scene)
    times, free, on_mesh = [], 0, 0
    for q in configs:
        seen = scene.stats['mesh']
        ok, seconds = clock(scene.free, q)
        times.append(seconds)
        free += bool(ok)
        on_mesh += scene.stats['mesh'] > seen
    print(f'configuration test: mean {np.mean(times) * 1000:.2f} ms, '
          f'median {np.median(times) * 1000:.2f} ms, slowest '
          f'{np.max(times) * 1000:.1f} ms ({count} configurations, '
          f'{free} free)')
    print(f'  {on_mesh} of {count} used the mesh path')
    print_cache(scene, before)
    _, t_frames = clock(lambda: [scene.frames(q, 1.) for q in configs])
    frames = [scene.frames(q, 1.) for q in configs]
    _, t_spheres = clock(lambda: [scene.spheres(f) for f in frames])
    print(f'  of which forward kinematics {t_frames / count * 1000:.2f} ms '
          f'and sphere placement {t_spheres / count * 1000:.2f} ms; the '
          f'rest is the loop over pairs '
          f'({len(scene.boxes)} boxes, {len(scene.set_pairs)} set pairs, '
          f'{len(scene.mov_pairs)} arm B pairs)')
    for name in sorted({a for a, _ in MESH_PAIRS}):
        for level, step in enumerate(scene.cache_steps):
            loss = scene.cache_loss(name, level)
            if loss is not None:
                print(f'  mesh cache of {name}, level {level}: cell {step} '
                      f'rad, at most {loss * 1000:.1f} mm below direct')


def cache_counts(scene):
    """In: Scene. Out: copy of its counters, to subtract later."""
    return {k: list(v) if isinstance(v, list) else v
            for k, v in scene.stats.items()}


def print_cache(scene, before):
    """In: Scene, counters from cache_counts taken earlier. Prints the
    mesh-path uses since then and the hit rate of every cache level."""
    now = scene.stats
    print(f"  mesh values asked: {now['mesh'] - before['mesh']} "
          f"({now['direct'] - before['direct']} without cache); distance "
          f"fields built {now['fields_built'] - before['fields_built']}, "
          f"read from disk {now['fields_loaded'] - before['fields_loaded']}")
    for level, step in enumerate(scene.cache_steps):
        hits = now['hits'][level] - before['hits'][level]
        misses = now['misses'][level] - before['misses'][level]
        rate = 100 * hits / max(1, hits + misses)
        print(f'  cache level {level} (cell {step} rad): {hits + misses} '
              f'lookups, {hits} hits ({rate:.0f} %), {misses} computed')


def time_plan(start, goal, state, obstacles, pairs, seed):
    """In: start, goal, cell state, obstacles, ignored pairs, seed.
    Plans once. Prints the time and the cache hit rates of that plan.
    Out: Plan, or None if there is no plan."""
    made = []
    original = planner.Scene

    def remember(*args, **kwargs):
        made.append(original(*args, **kwargs))
        return made[-1]

    planner.Scene = remember
    try:
        result, seconds = clock(lambda: planner.plan(
            start, state, obstacles, goal_joints=goal, ignore_pairs=pairs,
            seed=seed, log=quiet))
    except planner.PlanningError as error:
        print(f'planning: NO PLAN ({type(error).__name__}): {error}')
        return None
    finally:
        planner.Scene = original
        if made:
            zero = {k: [0] * len(v) if isinstance(v, list) else 0
                    for k, v in made[-1].stats.items()}
            print('planning, cache use:')
            print_cache(made[-1], zero)
    print(f'planning: {seconds:.1f} s, {len(result.waypoints)} waypoints, '
          f'{result.time[-1]:.1f} s trajectory, seed {seed}')
    return result


def check_configurations(plan, step):
    """In: Plan, joint step (rad). Out: the configurations that
    check_trajectory.check tests, as a list of six-joint arrays."""
    w = plan.waypoints
    out = [w[0]]
    for k in range(len(w) - 1):
        n = max(1, int(np.ceil(np.abs(w[k + 1] - w[k]).max() / step)))
        out += [w[k] + (w[k + 1] - w[k]) * (i / n) for i in range(1, n + 1)]
    return out


def time_check(plan, obstacles, pairs, step, full):
    """In: Plan, obstacles, ignored pairs, check step (rad), True to run
    the whole check. Prints where the independent check spends its time."""
    model, t_model = clock(ct.Model, ct.URDF)
    checker, t_build = clock(lambda: ct.Checker(
        model, plan.state, obstacles, pairs, ct.calibration_frames(), .006))
    planes = sorted(((len(m['planes']), len(m['pts']), m['name'])
                     for m in checker.mov + checker.fixed), reverse=True)
    print(f'check: reading the URDF and meshes {t_model:.1f} s, building '
          f'points and hulls {t_build:.1f} s')
    print('  most hull planes: ' + '; '.join(
        f'{name} {k} planes, {n} points' for k, n, name in planes[:4]))
    configs = check_configurations(plan, step)
    picks = np.unique(np.linspace(0, len(configs) - 1, 20).astype(int))
    original, spent = ct.signed, [0., 0]

    def timed(hull, X):
        out, seconds = clock(original, hull, X)
        spent[0] += seconds
        spent[1] += len(hull) * len(X)
        return out

    ct.signed = timed
    try:
        _, t_measure = clock(lambda: [checker.measure(configs[i], jaw)
                                      for i in picks for jaw in plan.jaws])
    finally:
        ct.signed = original
    tests = len(picks) * len(plan.jaws)
    each = t_measure / tests
    total = len(configs) * len(plan.jaws)
    print(f'  one configuration: {each * 1000:.0f} ms ({tests} measured), '
          f'{spent[0] / t_measure * 100:.0f} % of it in point-against-hull '
          f'products ({spent[1] / tests / 1e6:.1f} million per '
          f'configuration)')
    print(f'  whole check at step {step} rad: {total} configurations, '
          f'about {t_model + t_build + each * total:.0f} s (estimate)')
    if not full:
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'plan.npz'
        planner.save_plan(plan, path)
        result, seconds = clock(lambda: ct.check(
            path, current=plan.state, obstacles=obstacles,
            ignore_pairs=pairs, step=step, log=quiet))
    print(f'  whole check, measured: {seconds:.0f} s, '
          f"RESULT {result['verdict']}")


def main():
    """Reads the arguments, builds the scene, runs the three timings."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--start-deg', type=float, nargs=6, default=START_DEG)
    p.add_argument('--goal-deg', type=float, nargs=6, default=GOAL_DEG)
    p.add_argument('--state-json', help='real cell state; default made up')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--check-step', type=float, default=.002)
    p.add_argument('--full-check', action='store_true',
                   help='also run the whole independent check (slow)')
    a = p.parse_args()
    names = required_joints()
    if a.state_json:
        data = json.loads(Path(a.state_json).read_text())
        state = {n: float(data[n]) for n in names}
    else:
        state = offline_state(names)
        print('made-up cell state: arm A parked, both jaws open')
    start, goal = np.radians(a.start_deg), np.radians(a.goal_deg)
    state.update(zip(ARM_JOINTS, map(float, start)))
    obstacles, pairs = load_obstacles()
    scene, seconds = clock(lambda: Scene(state, obstacles,
                                         ignore_pairs=pairs))
    print(f'building the scene: {seconds:.2f} s')
    time_configurations(scene, start, a.seed)
    scene.save_cache()
    plan =time_plan(start, goal, state, obstacles, pairs, a.seed)
    if plan is None:
        print('no plan, so the check is not timed; give another '
              '--start-deg / --goal-deg')
        return
    time_check(plan, obstacles, pairs, a.check_step, a.full_check)
    print('Nothing was sent to the robot.')


if __name__ == '__main__':
    main()
