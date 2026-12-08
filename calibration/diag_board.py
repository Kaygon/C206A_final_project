#!/usr/bin/env python3
"""Diagnose a high reprojection error on the calibration board.

For each camera that sees the board: detect it, solve PnP with the board model from
calib_config.yaml, and print the reprojection error. Then try a few alternatives (tag outline
1.14x smaller, distortion off) to see which one explains the error. Also saves the image and
camera_info to calibration/diag/ so they can be inspected offline.

Needs running: cameras.launch.py.   Usage: python3 calibration/diag_board.py
"""
import copy
import os

import cv2
import numpy as np
import yaml

import calib_common as cc

CAMERAS = ["overview_camera", "arm_a_wrist_camera", "arm_b_wrist_camera"]


def reprojection(board_cfg, gray, K, D):
    detect, obj = cc.make_board_detector(board_cfg)
    corners = detect(gray)
    if len(corners) < 12:
        return None, len(corners)
    _, rms, ids, dropped = cc.solve_board_pnp(corners, obj, K, D, cc.board_group_size(board_cfg))
    return rms, f"{len(ids)} (dropped {dropped} tags)"


def main():
    config = cc.load_config()
    board = config["board"]
    print("calib_common.py has markerBorderBits:",
          "markerBorderBits" in open(os.path.join(cc.FOLDER, "calib_common.py")).read())
    print("board config:", {k: board.get(k) for k in
                            ("type", "border_bits", "black_square_m", "gap_m", "black_to_detected_ratio")})
    out = os.path.join(cc.FOLDER, "diag")
    os.makedirs(out, exist_ok=True)
    node = cc.make_camera_node(CAMERAS, "diag_board")
    try:
        for camera in CAMERAS:
            try:
                image, info = node.wait_for_camera(camera, timeout_s=5)
            except RuntimeError as error:
                print(f"\n{camera}: {error}")
                continue
            bgr = cc.image_msg_to_bgr(image)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            K, D = cc.camera_info_to_K_D(info)
            cv2.imwrite(os.path.join(out, f"{camera}.png"), bgr)
            with open(os.path.join(out, f"{camera}_camera_info.yaml"), "w") as f:
                yaml.safe_dump({"K": K.tolist(), "D": D.tolist(), "frame_id": info.header.frame_id,
                                "width": info.width, "height": info.height,
                                "distortion_model": info.distortion_model}, f)
            print(f"\n{camera}: fx {K[0, 0]:.1f} fy {K[1, 1]:.1f}, D = {np.round(D, 4).tolist()}")
            variants = [("config as is", board, D)]
            smaller = copy.deepcopy(board)
            smaller["black_square_m"] = board["black_square_m"] / 1.140
            smaller["gap_m"] = board["black_square_m"] + board["gap_m"] - smaller["black_square_m"]
            variants.append(("tag outline 1.14x smaller", smaller, D))
            variants.append(("config, distortion off", board, np.zeros(5)))
            for border in (1, 2):
                b = copy.deepcopy(board)
                b["border_bits"] = border
                variants.append((f"border_bits {border}", b, D))
            for name, cfg, dist in variants:
                rms, n = reprojection(cfg, gray, K, dist)
                text = f"{rms:.2f} px" if rms is not None else "not enough corners"
                print(f"  {name:28s}: {n} corners, reprojection {text}")
        print(f"\nsaved images and camera_info to {out}/ (put this folder in the Mac folder if asked)")
    finally:
        cc.shutdown(node)


if __name__ == "__main__":
    main()
