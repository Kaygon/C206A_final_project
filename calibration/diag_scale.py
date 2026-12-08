#!/usr/bin/env python3
import argparse, os
import numpy as np, yaml
import calib_common as cc
from calib_overview_touch import solve_camera_pose
OVERVIEW = "overview_camera"
ap = argparse.ArgumentParser(); ap.add_argument("--arm", default=None); args = ap.parse_args()
samples = yaml.safe_load(open(os.path.join(cc.FOLDER, "overview_board_samples.yaml")))
if args.arm:
    samples = [s for s in samples if s["wrist"] == args.arm]
assert all("wrist_center" in s for s in samples), "re-record samples with the updated calib_overview_board.py"
node = cc.make_camera_node([OVERVIEW], "diag_scale")
try:
    _, info = node.wait_for_camera(OVERVIEW); K, D = cc.camera_info_to_K_D(info)
finally:
    cc.shutdown(node)
cfg = cc.load_config()["board"]
best = None
for k in np.arange(0.97, 1.0301, 0.0025):
    pts = []
    for s in samples:
        c = np.array(s["wrist_center"])
        for p in s["points"]:
            pts.append({"pixel": p["pixel"], "world": (c + k * (np.array(p["world"]) - c)).tolist()})
    _, d, _ = solve_camera_pose(pts, K, D)
    r = float(np.sqrt(np.mean(d ** 2))); best = min(best, (r, k)) if best else (r, k)
    print(f"  scale {k:.4f} (tag {cfg['black_square_m']*k*1000:.2f} mm, gap {cfg['gap_m']*k*1000:.2f} mm): RMS {r:6.2f} mm")
print(f"best scale {best[1]:.4f}: RMS {best[0]:.2f} mm")
