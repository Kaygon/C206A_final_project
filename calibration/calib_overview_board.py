#!/usr/bin/env python3
"""Overview camera -> world calibration with the ChArUco board, no touching.

The wrist cameras are already placed in tf by the URDF (and checked with
calib_wrist_handeye.py). So when a wrist camera and the overview camera see the same board at
the same time, the wrist camera tells us where every board corner is in the world frame, and
the overview camera tells us where those corners are in its image. From all corners of all
samples, PnP gives the overview camera's pose in the world.

For each sample:
  1. Put the board on a stand (box, book) about 40-60 cm from the overview camera, facing it.
     It must not move during the capture. Hands off.
  2. Jog one arm so its wrist camera sees the whole board too (~25-40 cm away).
  3. Press Enter.
Take 8-10 samples. SPREAD THEM OUT: near (~45 cm) AND as far from the overview camera as it
still detects the board (watch live_view.py), left/right/up/down in the image, different tilts.
Samples bunched near the camera make the result much worse at the far side of the table,
because small errors get extrapolated. Then 's'.

Needs running: cameras.launch.py, model.launch.py.
Usage:  python3 calibration/calib_overview_board.py
"""
import os

import numpy as np
import yaml

import calib_common as cc
from calib_overview_touch import solve_camera_pose

OVERVIEW = "overview_camera"
WRISTS = ["arm_a_wrist_camera", "arm_b_wrist_camera"]
SAMPLES_PATH = os.path.join(cc.FOLDER, "overview_board_samples.yaml")
MIN_CORNERS = 12
HELP = """
commands:
  Enter   record a sample (board still, one wrist camera and the overview camera see it)
  l       list samples
  u       undo last sample
  s       solve and save
  q       quit
"""


def board_pose(node, camera, detect, board_points, infos, group_size=1):
    """Average 15 frames, robust PnP. Returns ((T_cam_board, ids, pixels, rms), n) or (None, n)."""
    corners = cc.average_charuco(node.frames_from(camera, 15), detect)
    if len(corners) < MIN_CORNERS:
        return None, len(corners)
    K, D = infos[camera]
    T_cam_board, rms, ids, _ = cc.solve_board_pnp(corners, board_points, K, D, group_size)
    if T_cam_board is None or len(ids) < MIN_CORNERS:
        return None, len(ids)
    pixels = np.array([corners[i] for i in ids])
    return (T_cam_board, ids, pixels, rms), len(ids)


def record(node, detect, board_points, infos, optical, config):
    group = cc.board_group_size(config["board"])
    overview, n_overview = board_pose(node, OVERVIEW, detect, board_points, infos, group)
    if overview is None:
        return None, f"overview camera sees {n_overview}/24 corners (need {MIN_CORNERS}+)"
    T_overview_board, overview_ids, overview_pixels, overview_rms = overview
    overview_distance = float(np.linalg.norm(T_overview_board[:3, 3]))

    best = None
    for wrist in WRISTS:
        result, n = board_pose(node, wrist, detect, board_points, infos, group)
        if result is not None and (best is None or len(result[1]) > len(best[1][1])):
            best = (wrist, result)
    if best is None:
        return None, "no wrist camera sees the board well enough. Move an arm so it does."
    wrist, (T_wrist_board, wrist_ids, _, wrist_rms) = best
    if wrist_rms > 1.5:
        return None, f"{wrist} reprojection {wrist_rms:.2f} px is too high (blur? board moving?)"

    try:
        T_world_wrist = node.lookup_still(config["world_frame"], optical[wrist])
    except Exception as error:
        return None, str(error)
    T_world_board = T_world_wrist @ T_wrist_board
    points = []
    for corner_id, pixel in zip(overview_ids, overview_pixels):
        world_point = T_world_board[:3, :3] @ board_points[corner_id] + T_world_board[:3, 3]
        points.append({"id": int(corner_id), "pixel": [float(v) for v in pixel],
                       "world": [float(v) for v in world_point]})
    summary = (f"overview {len(overview_ids)} corners ({overview_rms:.2f} px), {wrist} "
               f"{len(wrist_ids)} corners ({wrist_rms:.2f} px), board "
               f"{np.linalg.norm(T_world_board[:3, 3] - T_world_wrist[:3, 3]):.2f} m from wrist camera")
    summary += f", {overview_distance:.2f} m from overview camera"
    return {"wrist": wrist, "points": points, "overview_distance_m": overview_distance,
            "wrist_center": [float(v) for v in T_world_wrist[:3, 3]]}, summary


def main():
    config = cc.load_config()
    detect, board_points = cc.make_board_detector(config["board"])
    cameras = [OVERVIEW] + WRISTS
    node = cc.make_camera_node(cameras, "calib_overview_board")
    try:
        infos, optical = {}, {}
        for camera in cameras:
            _, info = node.wait_for_camera(camera)
            infos[camera] = cc.camera_info_to_K_D(info)
            optical[camera] = info.header.frame_id
        link_frame = config["camera_link_frame"].format(camera=OVERVIEW)
        samples = []
        print(HELP)
        while True:
            command = input(f"[{len(samples)} samples] > ").strip()
            if command == "q":
                break
            if command == "l":
                for i, s in enumerate(samples):
                    print(f"  {i}: {s['wrist']}, {len(s['points'])} corners")
            elif command == "u" and samples:
                samples.pop()
                print("  removed last sample")
            elif command == "s":
                solve(node, samples, infos[OVERVIEW], config["world_frame"], optical[OVERVIEW], link_frame)
                continue
            elif command == "":
                sample, message = record(node, detect, board_points, infos, optical, config)
                if sample is None:
                    print(f"  not recorded: {message}")
                    continue
                samples.append(sample)
                print(f"  recorded: {message}")
            else:
                print(HELP)
                continue
            with open(SAMPLES_PATH, "w") as samples_file:
                yaml.safe_dump(samples, samples_file)
    finally:
        cc.shutdown(node)


def solve(node, samples, K_D, world, optical_frame, link_frame):
    if len(samples) < 4:
        print("  need at least 4 samples (8-10 spread near and far is better)")
        return
    distances_m = [s["overview_distance_m"] for s in samples]
    print(f"  board distance from overview camera: {min(distances_m):.2f}-{max(distances_m):.2f} m")
    if max(distances_m) - min(distances_m) < 0.3:
        print("  WARNING: samples cover < 30 cm of depth. Add samples farther from the overview camera,")
        print("           or the far side of the table may be off by 5-10 mm.")
    K, D = K_D
    points = [p for s in samples for p in s["points"]]
    T_world_optical, distances, reprojection = solve_camera_pose(points, K, D)
    print("  per sample: mean distance from camera ray (mm) / mean reprojection (px)")
    start = 0
    for i, s in enumerate(samples):
        n = len(s["points"])
        d, r = distances[start:start + n], reprojection[start:start + n]
        flag = "  <-- off from the others, remove it?" if d.mean() > max(3 * np.median(distances), 2.0) else ""
        print(f"    {i} ({s['wrist']}, {s['overview_distance_m']:.2f} m): {d.mean():5.2f} mm / {r.mean():4.2f} px{flag}")
        start += n
    rms = float(np.sqrt(np.mean(distances ** 2)))
    print(f"  RMS {rms:.2f} mm over {len(points)} corners. Camera at "
          f"{np.round(T_world_optical[:3, 3], 3).tolist()} m in {world}")
    try:
        T_optical_link = node.lookup(optical_frame, link_frame)
    except Exception as error:
        print(f"  could not look up {optical_frame} <- {link_frame}: {error}")
        return
    cc.save_result(OVERVIEW, world, link_frame, T_world_optical @ T_optical_link,
                   {"method": "board_via_wrist_camera", "samples": len(samples),
                    "corners": len(points), "rms_mm": round(rms, 3)})


if __name__ == "__main__":
    main()
