#!/usr/bin/env python3
"""Check the camera match: touch the real holes with the tip and compare with the predicted holes.

Needs: fixture_match.py ... --save (saves holes_world_mm), the same bit held in the gripper as in
pivot_tcp.py (tip offset from calibration/tcp_tip.yaml), model.launch.py running.

  python3 calibration/check_holes.py [--arm arm_b] [--name place_fixture]

Hand-guide the bit tip into the CENTRE of a real hole on the engine, hold still, press Enter.
Do as many holes as you like (2-4). 'q' prints the summary and quits.
Error is split into xy (what the camera measures) and z (taken from the touch-off).
"""
import argparse
import os

import numpy as np
import yaml

import calib_common as cc
from pivot_tcp import load_tip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="arm_b")
    parser.add_argument("--name", default="place_fixture")
    args = parser.parse_args()

    data = yaml.safe_load(open(cc.RESULT_PATH)) or {}
    entry = data.get(args.name, {})
    if "holes_world_mm" not in entry:
        raise SystemExit(f"no holes_world_mm in '{args.name}'. Run fixture_match.py <capture> --save first.")
    holes = np.array(entry["holes_world_mm"], float)
    print(f"{len(holes)} predicted holes from {entry.get('source', '?')}")

    config = cc.load_config()
    world, tcp = config["world_frame"], config["tcp_frame"].format(arm=args.arm)
    tip = load_tip(args.arm)
    if not np.any(tip):
        print("warning: no tip offset in tcp_tip.yaml (pivot_tcp.py) -> using the tcp frame itself")
    node = cc.make_camera_node([], "check_holes")
    results = []
    try:
        while True:
            cmd = input(f"[{len(results)} touched] tip in a hole centre, Enter (q = summary) > ").strip()
            if cmd == "q":
                break
            try:
                T = node.lookup_still(world, tcp)
            except Exception as error:
                print(f"  not recorded: {error}")
                continue
            p = (T[:3, :3] @ tip + T[:3, 3]) * 1000
            d = np.linalg.norm(holes[:, :2] - p[:2], axis=1)
            i = int(np.argmin(d))
            dz = p[2] - holes[i, 2]
            print(f"  tip {np.round(p, 1).tolist()} mm -> hole {i}: xy error {d[i]:.1f} mm "
                  f"(dx {p[0] - holes[i, 0]:+.1f}, dy {p[1] - holes[i, 1]:+.1f}), dz {dz:+.1f} mm")
            if d[i] > 15:
                print("  (more than 15 mm away from every predicted hole: wrong hole or bad match)")
            results.append((i, d[i], p[:2] - holes[i, :2], dz))
    finally:
        cc.shutdown(node)

    if results:
        xy = np.array([r[1] for r in results])
        off = np.mean([r[2] for r in results], axis=0)
        print(f"\nsummary over {len(results)} touches: xy error mean {xy.mean():.1f} mm, max {xy.max():.1f} mm")
        print(f"  mean offset dx {off[0]:+.1f} dy {off[1]:+.1f} mm "
              "(same sign everywhere = a shift; mixed = rotation/scale)")
        print("  target: xy max <= 2-3 mm")


if __name__ == "__main__":
    main()
