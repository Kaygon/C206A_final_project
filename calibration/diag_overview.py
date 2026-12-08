#!/usr/bin/env python3
"""Diagnose high overview RMS from overview_board_samples.yaml."""
import argparse, os
import numpy as np, yaml
import calib_common as cc
from calib_overview_touch import solve_camera_pose

OVERVIEW = "overview_camera"
SAMPLES_PATH = os.path.join(cc.FOLDER, "overview_board_samples.yaml")

def per_sample_camera(sample, board_points, K, D):
    ids = [p["id"] for p in sample["points"]]
    B = np.array([board_points[i] for i in ids])
    W = np.array([p["world"] for p in sample["points"]])
    P = np.array([p["pixel"] for p in sample["points"]])
    R, t = cc.kabsch(B, W)
    T_world_board = cc.make_T(R, t)
    T_ov_board, rms = cc.solve_pnp(B, P, K, D)
    return T_world_board @ cc.inv_T(T_ov_board), T_ov_board, T_world_board, rms

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default=None); args = ap.parse_args()
    config = cc.load_config()
    _, board_points = cc.make_board_detector(config["board"])
    samples = yaml.safe_load(open(SAMPLES_PATH))
    if args.arm:
        samples = [s for s in samples if s["wrist"] == args.arm]
    print(f"{len(samples)} samples")
    node = cc.make_camera_node([OVERVIEW], "diag_overview")
    try:
        _, info = node.wait_for_camera(OVERVIEW); K, D = cc.camera_info_to_K_D(info)
    finally:
        cc.shutdown(node)
    print(f"overview K: fx {K[0,0]:.1f} fy {K[1,1]:.1f} cx {K[0,2]:.1f} cy {K[1,2]:.1f}, D {np.round(np.ravel(D),4).tolist()}")

    poses = [per_sample_camera(s, board_points, K, D) for s in samples]
    pos = np.array([p[0][:3, 3] for p in poses]); med = np.median(pos, axis=0); ref = poses[0][0]
    print("\n1) camera pose from each sample alone: offset from median (mm) / rot vs #0 (deg)")
    for i, (s, (T, Tob, _, rms)) in enumerate(zip(samples, poses)):
        off = (T[:3, 3] - med) * 1000
        rot = cc.rotation_angle_deg(ref[:3, :3].T @ T[:3, :3])
        print(f"  {i:2d} {s['wrist'][:5]} d={np.linalg.norm(Tob[:3,3]):.2f}m off [{off[0]:6.1f} {off[1]:6.1f} {off[2]:6.1f}] rot {rot:4.2f} pnp {rms:.2f}px")
    print(f"  spread (std mm): {np.round(pos.std(axis=0)*1000,1).tolist()}")

    points = [p for s in samples for p in s["points"]]
    T_wo, dist, _ = solve_camera_pose(points, K, D)
    print(f"\n2) joint RMS {np.sqrt(np.mean(dist**2)):.2f} mm. distance world-chain / overview-PnP:")
    ratios = []
    for i, (s, (_, Tob, Twb, _)) in enumerate(zip(samples, poses)):
        dw = np.linalg.norm(Twb[:3, 3] - T_wo[:3, 3]); do = np.linalg.norm(Tob[:3, 3])
        ratios.append(dw / do); print(f"  {i:2d} {s['wrist'][:5]} {dw:.4f}/{do:.4f} = {dw/do:.4f}")
    print(f"  mean {np.mean(ratios):.4f} std {np.std(ratios):.4f}")

    print("\n3) joint RMS vs fx,fy scale s")
    best = None
    for s in np.arange(0.95, 1.0501, 0.005):
        Ks = K.copy(); Ks[0, 0] *= s; Ks[1, 1] *= s
        _, d, _ = solve_camera_pose(points, Ks, D)
        r = float(np.sqrt(np.mean(d ** 2))); best = min(best, (r, s)) if best else (r, s)
        print(f"  s={s:.3f} RMS {r:6.2f}")
    print(f"  best s={best[1]:.3f} RMS {best[0]:.2f} mm")

if __name__ == "__main__":
    main()
