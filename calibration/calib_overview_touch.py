#!/usr/bin/env python3
"""Overview camera -> world calibration by touching marker corners.

1. The overview camera finds the pixel position of every corner of the table markers (IDs 0-3),
   averaged over 60 frames, while the arms are out of the way.
2. You jog an arm so its tip sits exactly on a corner and type "<id> <corner>". The script
   records where the tip is in the world frame (from tf).
3. With 6+ points (12+ over all four markers recommended), 's' solves the camera pose from
   world points <-> pixels (PnP). No marker size or per-marker depth is needed, so this is
   much more accurate than estimating each marker's distance on its own.

Needs running: cameras.launch.py, model.launch.py.
Usage:  python3 calibration/calib_overview_touch.py [--arm arm_a] [--resume]
"""
import argparse
import os

import cv2
import numpy as np
import yaml

import calib_common as cc

CAMERA = "overview_camera"
POINTS_PATH = os.path.join(cc.FOLDER, "overview_touch_points.yaml")
HELP = """
commands:
  <id> <corner> [a|b]     record: tip of arm a/b is on corner (0-3) of marker <id>
  v <id> <corner> [a|b]   verify only (after solving): how far the tip is from where the camera
                          sees that corner, in mm. Does not add a point.
  c                       re-capture marker corners (move arms out of view first)
  l / u                   list points / undo last point
  s                       solve and save
  q                       quit
"""


def capture_pixels(node, detect, config):
    """{id: 4x2 averaged pixel corners} for the table markers."""
    frames = node.frames_from(CAMERA, 60)
    detections = cc.average_detections(frames, detect)
    table = {i: c for i, c in detections.items() if i in config["table_marker_ids"]}
    print(f"  table markers seen: {sorted(table) or 'none (check view / lighting)'}")
    return table


def ray_distance_mm(T_world_optical, K, D, pixel, world_point):
    """Distance from a world point to the camera ray through `pixel`."""
    normalized = cv2.undistortPoints(np.array([[pixel]], dtype=float), K, D).reshape(2)
    direction = T_world_optical[:3, :3] @ np.array([normalized[0], normalized[1], 1.0])
    direction /= np.linalg.norm(direction)
    offset = np.asarray(world_point) - T_world_optical[:3, 3]
    return float(np.linalg.norm(offset - direction * (offset @ direction))) * 1000


def solve_camera_pose(points, K, D):
    """PnP from world points to pixels. Returns T_world_optical, per-point ray distance (mm),
    per-point reprojection error (px)."""
    world_points = np.array([p["world"] for p in points], dtype=float)
    pixels = np.array([p["pixel"] for p in points], dtype=float)
    T_optical_world, _ = cc.solve_pnp(world_points, pixels, K, D)
    if T_optical_world is None:
        raise RuntimeError("PnP failed")
    T_world_optical = cc.inv_T(T_optical_world)
    cam_points = (T_optical_world[:3, :3] @ world_points.T).T + T_optical_world[:3, 3]
    projected, _ = cv2.projectPoints(cam_points, np.zeros(3), np.zeros(3), K, D)
    reprojection = np.linalg.norm(projected.reshape(-1, 2) - pixels, axis=1)
    distances = np.array([ray_distance_mm(T_world_optical, K, D, p, w)
                          for p, w in zip(pixels, world_points)])
    return T_world_optical, distances, reprojection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="arm_a", help="default arm for recorded points")
    parser.add_argument("--resume", action="store_true", help="keep points from the last run")
    args = parser.parse_args()

    config = cc.load_config()
    detect = cc.make_detector(config["dictionary"])
    tip = np.array(config["tcp_tip_offset_m"], dtype=float)
    world = config["world_frame"]

    node = cc.make_camera_node([CAMERA], "calib_overview_touch")
    try:
        _, info = node.wait_for_camera(CAMERA)
        K, D = cc.camera_info_to_K_D(info)
        optical_frame = info.header.frame_id
        link_frame = config["camera_link_frame"].format(camera=CAMERA)
        print(f"camera optical frame: {optical_frame}")

        points = []  # dicts: id, corner, arm, pixel [2], world [3]
        if args.resume and os.path.exists(POINTS_PATH):
            with open(POINTS_PATH) as points_file:
                points = yaml.safe_load(points_file) or []
            print(f"resumed {len(points)} points")

        input("\nMove both arms out of the camera's view of the markers, then press Enter...")
        pixels = capture_pixels(node, detect, config)
        solution = None
        print(HELP)

        while True:
            command = input(f"[{len(points)} points] > ").strip().split()
            if not command:
                continue
            verify = command[0] == "v"
            if verify:
                command = command[1:]
            if command and command[0] == "q":
                break
            if command and command[0] == "c":
                pixels = capture_pixels(node, detect, config)
            elif command and command[0] == "l":
                for p in points:
                    print(f"  marker {p['id']} corner {p['corner']} ({p['arm']})")
            elif command and command[0] == "u" and points:
                print(f"  removed marker {points[-1]['id']} corner {points[-1]['corner']}")
                points.pop()
            elif command and command[0] == "s":
                solution = solve(node, points, K, D, world, optical_frame, link_frame) or solution
                continue
            elif len(command) >= 2 and command[0].isdigit() and command[1].isdigit():
                marker_id, corner = int(command[0]), int(command[1])
                arm = {"a": "arm_a", "b": "arm_b"}.get(command[2] if len(command) > 2 else "", args.arm)
                if marker_id not in pixels or not 0 <= corner <= 3:
                    print("  unknown marker/corner. Corners are 0-3 as printed on the sheet.")
                    continue
                try:
                    T_world_tcp = node.lookup_still(world, config["tcp_frame"].format(arm=arm))
                except Exception as error:  # tf errors or arm moving
                    print(f"  not recorded: {error}")
                    continue
                tip_world = T_world_tcp[:3, :3] @ tip + T_world_tcp[:3, 3]
                pixel = pixels[marker_id][corner]
                if verify:
                    if solution is None:
                        print("  solve first ('s')")
                    else:
                        error_mm = ray_distance_mm(solution, K, D, pixel, tip_world)
                        print(f"  tip is {error_mm:.2f} mm from the camera's ray to that corner")
                    continue
                points.append({"id": marker_id, "corner": corner, "arm": arm,
                               "pixel": [float(v) for v in pixel],
                               "world": [float(v) for v in tip_world]})
                print(f"  recorded marker {marker_id} corner {corner} with {arm}: "
                      f"tip at {np.round(tip_world, 4).tolist()} m")
            else:
                print(HELP)
                continue
            with open(POINTS_PATH, "w") as points_file:
                yaml.safe_dump(points, points_file)
    finally:
        cc.shutdown(node)


def solve(node, points, K, D, world, optical_frame, link_frame):
    if len(points) < 6:
        print("  need at least 6 points (12+ spread over all four markers is better)")
        return None
    try:
        T_world_optical, distances, reprojection = solve_camera_pose(points, K, D)
    except RuntimeError as error:
        print(f"  {error}")
        return None
    print("  per point: distance from camera ray (mm) / reprojection (px)")
    for p, d, r in zip(points, distances, reprojection):
        flag = "  <-- re-touch this one?" if d > max(3 * np.median(distances), 2.0) else ""
        print(f"    marker {p['id']} corner {p['corner']} ({p['arm']}): {d:5.2f} mm / {r:4.2f} px{flag}")
    rms = float(np.sqrt(np.mean(distances ** 2)))
    print(f"  RMS {rms:.2f} mm, max {distances.max():.2f} mm")
    for arm in sorted({p["arm"] for p in points}):
        arm_d = [d for p, d in zip(points, distances) if p["arm"] == arm]
        print(f"  {arm}: mean {np.mean(arm_d):.2f} mm over {len(arm_d)} points")
    print(f"  camera is at {np.round(T_world_optical[:3, 3], 3).tolist()} m in {world}")
    try:
        T_optical_link = node.lookup(optical_frame, link_frame)
    except Exception as error:
        print(f"  could not look up {optical_frame} <- {link_frame}: {error}")
        return T_world_optical
    cc.save_result(CAMERA, world, link_frame, T_world_optical @ T_optical_link,
                   {"method": "touch_pnp", "points": len(points), "rms_mm": round(rms, 3)})
    return T_world_optical


if __name__ == "__main__":
    main()
