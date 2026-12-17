"""Open the Arm B gripper where the arm is (recovery after an interrupted run). The arm does not move.

  python -u -m tasks.open_gripper          # press Enter to confirm
Hold the cover or make sure it can drop safely before confirming.
"""
import argparse
import sys

import rclpy
import yaml
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

from tasks.full_place import PREFIX, PlaceController, gate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', type=float, default=1.)
    p.add_argument('--gripper-speed', type=float, default=.1)
    p.add_argument('--config', default='config.yaml')
    a = p.parse_args()
    if not sys.stdin.isatty():
        p.error('Requires an interactive terminal')
    with open(a.config) as f:
        cfg = yaml.safe_load(f)['arms']
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node('open_gripper')
    try:
        c = PlaceController(node, cfg, {})
        for _ in range(60):
            rclpy.spin_once(node, timeout_sec=.05)
        state = {}
        for arm in ('arm_a', 'arm_b'):
            q, g = c.snapshot(arm)
            for i, v in enumerate(q):
                state[f'{PREFIX}{arm}_joint{i}'] = float(v)
            state[f'{PREFIX}{arm}_gripper_width_joint'] = float(g)
        c.frozen = state
        jaw = state[f'{PREFIX}arm_b_gripper_width_joint']
        print(f'Arm B jaw now {jaw:.3f}.', flush=True)
        if jaw > .97:
            print('Already open.', flush=True)
            return
        print('The cover will be released here. Hold it or make sure it can drop safely.', flush=True)
        gate(node, 'OPEN')
        c.hold_before = .3
        c.acquire(.3)
        print(f'Gripper open ({c.open_jaw(a.target, a.gripper_speed):.3f}).', flush=True)
    except KeyboardInterrupt:
        print('Interrupted.', flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
