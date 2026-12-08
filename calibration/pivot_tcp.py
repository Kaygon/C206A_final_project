#!/usr/bin/env python3
"""Measure where the closed gripper's fingertip centre really is (our "pin"), relative to <arm>_tcp.

Mark one fixed point on the table (a pen dot, a screw head). Close the gripper fully.
Touch the dot with the fingertip centre from 5-8 DIFFERENT wrist orientations (tilt ~20-40 deg
in different directions), pressing Enter at each. The fingertip stays on the dot; only the wrist turns.

  python3 calibration/pivot_tcp.py --arm arm_b

Solves R_i @ tip + t_i = dot for all touches (least squares). Saves tip (mm, in the TCP frame) to
calibration/tcp_tip.yaml; touch_fixture.py uses it automatically.
"""
import argparse
import os

import numpy as np
import yaml

import calib_common as cc

TIP_PATH = os.path.join(cc.FOLDER, "tcp_tip.yaml")


def solve_pivot(transforms):
    """transforms: list of 4x4 T_world_tcp. Returns tip (TCP frame, m), dot (world, m), residuals (mm)."""
    A = np.vstack([np.hstack([T[:3, :3], -np.eye(3)]) for T in transforms])
    b = np.concatenate([-T[:3, 3] for T in transforms])
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    tip, dot = x[:3], x[3:]
    residual = np.array([np.linalg.norm(T[:3, :3] @ tip + T[:3, 3] - dot) for T in transforms]) * 1000
    return tip, dot, residual


def load_tip(arm):
    if os.path.exists(TIP_PATH):
        data = yaml.safe_load(open(TIP_PATH)) or {}
        if arm in data:
            return np.array(data[arm]["tip_mm"], dtype=float) / 1000
    return np.zeros(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="arm_b")
    args = parser.parse_args()
    config = cc.load_config()
    world, tcp = config["world_frame"], config["tcp_frame"].format(arm=args.arm)
    node = cc.make_camera_node([], "pivot_tcp")
    poses = []
    print("Enter = record (fingertip on the dot, arm still), u = undo, s = solve and save, q = quit")
    try:
        while True:
            command = input(f"[{len(poses)} touches] > ").strip()
            if command == "q":
                break
            if command == "u" and poses:
                poses.pop()
            elif command == "":
                try:
                    poses.append(node.lookup_still(world, tcp))
                except Exception as error:
                    print(f"  not recorded: {error}")
                    continue
                angle = max(cc.rotation_angle_deg(poses[0][:3, :3].T @ T[:3, :3]) for T in poses)
                print(f"  recorded. Largest wrist rotation so far: {angle:.0f} deg (want > 30)")
            elif command == "s":
                if len(poses) < 4:
                    print("  need at least 4 touches")
                    continue
                tip, dot, residual = solve_pivot(poses)
                print(f"  fingertip centre in {tcp}: {np.round(tip * 1000, 2).tolist()} mm "
                      f"(0,0,0 = TCP is already at the fingertips)")
                print(f"  residual per touch: {np.round(residual, 2).tolist()} mm, "
                      f"RMS {np.sqrt(np.mean(residual ** 2)):.2f} mm (aim < 1 mm)")
                data = yaml.safe_load(open(TIP_PATH)) if os.path.exists(TIP_PATH) else {}
                data = data or {}
                data[args.arm] = {"tip_mm": [round(float(v) * 1000, 2) for v in tip],
                                  "rms_mm": round(float(np.sqrt(np.mean(residual ** 2))), 3),
                                  "touches": len(poses)}
                with open(TIP_PATH, "w") as f:
                    yaml.safe_dump(data, f)
                print(f"  saved {TIP_PATH}")
            else:
                print("Enter / u / s / q")
    finally:
        cc.shutdown(node)


if __name__ == "__main__":
    main()
