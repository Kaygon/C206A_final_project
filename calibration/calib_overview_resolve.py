#!/usr/bin/env python3
import argparse, os
import yaml
import calib_common as cc
from calib_overview_board import OVERVIEW, SAMPLES_PATH, solve
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default=None)
ap.add_argument("--drop", type=int, nargs="*", default=[])
args = ap.parse_args()
samples = yaml.safe_load(open(SAMPLES_PATH))
if args.arm:
    samples = [s for s in samples if s["wrist"] == args.arm]
samples = [s for i, s in enumerate(samples) if i not in args.drop]
print(f"{len(samples)} samples")
config = cc.load_config()
node = cc.make_camera_node([OVERVIEW], "calib_overview_resolve")
try:
    _, info = node.wait_for_camera(OVERVIEW)
    link_frame = config["camera_link_frame"].format(camera=OVERVIEW)
    solve(node, samples, cc.camera_info_to_K_D(info), config["world_frame"], info.header.frame_id, link_frame)
finally:
    cc.shutdown(node)
