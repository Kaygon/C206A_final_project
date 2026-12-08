#!/usr/bin/env python3
"""Measure the pose of the fixed machine part (place fixture) by touching it with the gripper tip.
Do this ONCE, with the gripper empty and fully closed, before any pick-and-place.

Two modes:
  A) with a model file (recommended): you know where each touch point is ON THE PART
     (from the drawing or calipers), in mm, in a frame you choose on the part:
        # calibration/fixture_points.yaml
        frame: place_fixture
        points:              # name: [x, y, z] mm in the part frame
          hole_1: [0, 0, 0]
          hole_2: [120, 0, 0]
          hole_3: [120, 80, 0]
          corner_a: [-15, -10, 0]
     -> least-squares fit (Kabsch/SVD) of all touched points, per-point residual in mm.
  B) without a model: P1 = origin, P2 = along +x, then any number of extra points on the same
     top face. z = normal of the plane fitted to ALL points, x = P1->P2 projected onto that plane.

  python3 calibration/touch_fixture.py --arm arm_b [--model calibration/fixture_points.yaml]

Touch each point 2-3 times (Enter each time, lifting and re-touching in between), then 'n' for the
next point. Saves world -> <frame> to camera_calibration.yaml; publish_calib.launch.py publishes it.
"""
import argparse

import numpy as np
import yaml

import calib_common as cc
from pivot_tcp import load_tip

AUTO_NEXT_M = 0.010  # a touch > 10 mm from the current point starts the next point

HELP = """
commands:
  Enter   add a touch for the current point (TCP on the point, arm still)
  n       go to the next point (also automatic: a touch > 10 mm away starts the next point)
  u       undo the last touch
  l       list points
  s       fit and save the frame
  q       quit
"""


def fit_with_model(model_mm, world_m):
    """Kabsch: world = R @ model + t. Returns T_world_fixture and residuals (mm)."""
    model_m = np.asarray(model_mm) / 1000.0
    world_m = np.asarray(world_m)
    R, t = cc.kabsch(model_m, world_m)
    residual_mm = np.linalg.norm((model_m @ R.T + t) - world_m, axis=1) * 1000
    return cc.make_T(R, t), residual_mm


def fit_without_model(world_m):
    """Origin = P1, z = plane normal of all points (pointing up), x = P1->P2 in the plane."""
    P = np.asarray(world_m)
    center = P.mean(axis=0)
    z = np.linalg.svd(P - center)[2][-1]
    if z[2] < 0:
        z = -z
    x = P[1] - P[0]
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = cc.make_T(np.column_stack([x, y, z]), P[0])
    plane_residual_mm = np.abs((P - center) @ z) * 1000
    return T, plane_residual_mm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="arm_b")
    parser.add_argument("--model", default=None, help="yaml with the touch points in the part frame (mm)")
    parser.add_argument("--name", default=None, help="frame name (default: model 'frame' or place_fixture)")
    args = parser.parse_args()

    model = None
    if args.model:
        data = yaml.safe_load(open(args.model))
        model = list(data["points"].items())
        name = args.name or data.get("frame", "place_fixture")
    else:
        name = args.name or "place_fixture"

    config = cc.load_config()
    world = config["world_frame"]
    tcp = config["tcp_frame"].format(arm=args.arm)
    tip = load_tip(args.arm)
    print(f"fingertip offset in {tcp}: {np.round(tip * 1000, 2).tolist()} mm (from pivot_tcp.py; 0 = not measured)")
    node = cc.make_camera_node([], "touch_fixture")
    touches = [[]]  # touches[i] = list of world positions for point i

    def label(i):
        if model is None:
            return {0: "P1 (origin)", 1: "P2 (+x direction)"}.get(i, f"P{i + 1} (same top face)")
        return f"{model[i][0]} {model[i][1]} mm" if i < len(model) else "(no more model points)"

    print(f"touching with {tcp}, frame '{name}' in '{world}'" + HELP)
    try:
        while True:
            i = len(touches) - 1
            command = input(f"[{label(i)}: {len(touches[i])} touches] > ").strip()
            if command == "q":
                break
            if command == "":
                if model is not None and i >= len(model):
                    print("  all model points done, press s")
                    continue
                try:
                    T = node.lookup_still(world, tcp)
                except Exception as error:
                    print(f"  not recorded: {error}")
                    continue
                point = T[:3, :3] @ tip + T[:3, 3]
                if touches[i] and np.linalg.norm(point - np.mean(touches[i], axis=0)) > AUTO_NEXT_M:
                    if model is not None and i + 1 >= len(model):
                        print(f"  {np.linalg.norm(point - np.mean(touches[i], axis=0)) * 1000:.0f} mm from "
                              f"this point but no more model points; not recorded")
                        continue
                    touches.append([])  # far from the current point: it is the next point
                    i += 1
                    print(f"  far from the last point -> started {label(i)}")
                touches[i].append(point)
                pts = np.array(touches[i])
                spread = np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1)) * 1000 if len(pts) > 1 else 0
                print(f"  {np.round(touches[i][-1] * 1000, 2).tolist()} mm  (repeat spread {spread:.2f} mm)")
            elif command == "n":
                if not touches[i]:
                    print("  touch this point first")
                else:
                    touches.append([])
            elif command == "u":
                if touches[i]:
                    touches[i].pop()
                elif len(touches) > 1:
                    touches.pop()
                    touches[-1].pop()
                print("  removed last touch")
            elif command == "l":
                for k, t in enumerate(touches):
                    if t:
                        print(f"  {label(k)}: {len(t)} touches, mean {np.round(np.mean(t, axis=0) * 1000, 2).tolist()} mm")
            elif command == "s":
                done = [k for k, t in enumerate(touches) if t]
                world_pts = [np.mean(touches[k], axis=0) for k in done]
                if len(world_pts) < 3:
                    print("  need at least 3 points")
                    continue
                if model is not None:
                    T, residual = fit_with_model([model[k][1] for k in done], world_pts)
                    for k, r in zip(done, residual):
                        flag = "  <-- check this point" if r > max(1.0, 3 * np.median(residual)) else ""
                        print(f"  {model[k][0]:>12}: residual {r:5.2f} mm{flag}")
                    print(f"  RMS {np.sqrt(np.mean(residual ** 2)):.2f} mm over {len(done)} points")
                else:
                    T, residual = fit_without_model(world_pts)
                    print(f"  plane fit: max {residual.max():.2f} mm, RMS {np.sqrt(np.mean(residual ** 2)):.2f} mm "
                          f"over {len(done)} points (large = points not on one flat face)")
                print(f"  origin {np.round(T[:3, 3] * 1000, 1).tolist()} mm, "
                      f"tilt from horizontal {np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))):.2f} deg")
                cc.save_result(name, world, name, T,
                               {"method": f"touch_off_{args.arm}", "points": len(done),
                                "residual_rms_mm": round(float(np.sqrt(np.mean(residual ** 2))), 3)})
            else:
                print(HELP)
    finally:
        cc.shutdown(node)


if __name__ == "__main__":
    main()
