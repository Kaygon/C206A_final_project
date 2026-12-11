"""Phase 4: replay ONE reviewed plan on arm B. THIS MOVES THE ROBOT.

  python3 -m planning_rrt.execute PLAN.npz --reviewed-sha256 HEX \
      [--enable held_part] [--extra-obstacles FILE]

Run it only with the hardware emergency stop in your hand. It never
plans: it replays the exact curve stored in the file. It refuses to move
unless every line below holds:

  1. the file's sha256 equals the one you typed (the one you reviewed);
  2. the plan is not a SIM plan and is at most 30 minutes old;
  3. both arms and both jaws are where the plan was made (live feedback);
  4. the full independent check (check_trajectory) gives RESULT: PASS
     with the live joints. INCOMPLETE is refused: no override exists;
  5. you type EXECUTE.

The motion is streamed by the team's control.remaining_controller
(RemainingController.move), which watches tracking, arm A and the jaws
and stops on any error. No gripper command is sent.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

from .check_trajectory import ARM, ARM_A, JAW_A, JAW_B, OBSTACLES, check
from .planner import load_plan

MAX_AGE = 1800.     # s
WORD = 'EXECUTE'


def live_joints(controller):
    """In: the team's controller with fresh feedback. Out: dict joint
    name -> value for both arms and both jaws, read now."""
    qa, ga = controller.snapshot('arm_a')
    qb, gb = controller.snapshot('arm_b')
    now = dict(zip(ARM_A, map(float, qa)))
    now.update(zip(ARM, map(float, qb)))
    now[JAW_A], now[JAW_B] = float(ga), float(gb)
    return now


def refuse_early(a, plan, digest):
    """In: arguments, Plan, sha256 of its file. Stops the program if the
    plan is not the reviewed one, is a simulation or is too old."""
    if not sys.stdin.isatty():
        raise SystemExit('REFUSED: an interactive terminal is required')
    if digest != a.reviewed_sha256.strip().lower():
        raise SystemExit(f'REFUSED: file sha256 is {digest}, not the '
                         'reviewed one')
    if plan.sim:
        raise SystemExit(f'REFUSED: SIM plan {plan.sim}; never executed')
    age = time.time() - plan.created
    if not 0 <= age <= MAX_AGE:
        raise SystemExit(f'REFUSED: plan is {age / 60:.0f} min old '
                         f'(limit {MAX_AGE / 60:.0f}); plan again')


def main():
    """Command line entry: all checks, typed confirmation, one motion."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('plan')
    p.add_argument('--reviewed-sha256', required=True,
                   help='sha256 printed by plan_cli and check_trajectory')
    p.add_argument('--obstacles', default=str(OBSTACLES))
    p.add_argument('--extra-obstacles',
                   help='second obstacle file, as used for planning')
    p.add_argument('--enable', nargs='*', default=[])
    p.add_argument('--config', default='config.yaml')
    a = p.parse_args()

    plan, digest = load_plan(a.plan)
    refuse_early(a, plan, digest)

    import rclpy
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    import yaml
    from control.remaining_controller import RemainingController
    from tasks.full_place import gate

    with open(a.config) as f:
        cfg = yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('planning_rrt_execute')
    try:
        c = RemainingController(node, cfg, dict(plan.state))
        c.max_rate = plan.limits.execution_velocity
        # 3. both arms and jaws equal the planning state (0.003 rad, 0.01)
        c.acquire()
        now = live_joints(c)

        # 4. the full independent check, with the live joints
        result = check(a.plan, now, enable=a.enable,
                       obstacles_file=a.obstacles,
                       extra_file=a.extra_obstacles)
        if result['verdict'] != 'PASS':
            raise SystemExit(f"REFUSED: check gives {result['verdict']}, "
                             'not PASS. Nothing was sent to the robot.')
        if hashlib.sha256(Path(a.plan).read_bytes()).hexdigest() != digest:
            raise SystemExit('REFUSED: the plan file changed during the check')

        curve, duration = plan.curve()
        if np.abs(curve(0.) - plan.waypoints[0]).max() > 1e-9:
            raise SystemExit('REFUSED: curve does not start at the plan start')
        env = result['env']
        print(f'\nReviewed plan {digest[:12]}: {len(plan.waypoints)} '
              f'waypoints, {duration:.1f} s, at most '
              f'{plan.limits.execution_velocity:g} rad/s.\n'
              f'Smallest distance to the surroundings: {env[0] * 1000:.1f} '
              f'mm ({env[1]} / {env[2]}).\n'
              'Confirm: scene unchanged since planning, nobody in the cell, '
              'no other motion program, emergency stop in your hand.',
              flush=True)

        # 5. typed confirmation, fresh feedback again, then the one motion
        c.acquire()
        gate(node, WORD)
        c.acquire()
        c.move(curve, duration)
        print(f'Done. End error {np.degrees(c.end_error):.2f} deg. '
              'No gripper command was sent.', flush=True)
    except KeyboardInterrupt:
        print('Interrupted. No further motion commanded; inspect the robot.',
              flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
