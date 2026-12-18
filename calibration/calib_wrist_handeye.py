#!/usr/bin/env python3
"""Wrist camera -> TCP calibration (eye-in-hand, AX = XB).

The cell URDF already places each wrist camera on its arm from CAD. This script measures where
the camera really is, compares it with the CAD pose, and if CAD is off by more than ~3 mm prints
the corrected <origin> for the camera joint in urdf/cell_robotiq.urdf. It does not publish any tf.

Lay the calibration board (see 'board' in calib_config.yaml) flat on the table so it cannot move. Jog the arm to 12-20
poses where the wrist camera sees the board, TILTING the camera differently each time
(+-20-30 deg about different axes). Press Enter at each pose to record. Then 's' to solve.

Needs running: cameras.launch.py, model.launch.py.
Usage:  python3 calibration/calib_wrist_handeye.py --arm arm_a
"""
import argparse
import itertools
import os

import cv2
import numpy as np
import yaml

import calib_common as cc

METHODS = {
    name: getattr(cv2, f"CALIB_HAND_EYE_{name}")
    for name in ["TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"]
    if hasattr(cv2, f"CALIB_HAND_EYE_{name}")
}
HELP = """
commands:
  Enter   record this pose (hold the arm still)
  l       list samples
  u       undo last sample
  s       solve and save
  q       quit
"""


def measure_board(node, camera, detect, board_points, K, D, group_size=1):
    frames = node.frames_from(camera, 15)
    corners = cc.average_charuco(frames, detect)
    if len(corners) < 8:
        return None, f"only {len(corners)} board corners seen (need 8+)"
    T_cam_board, rms, ids, dropped = cc.solve_board_pnp(corners, board_points, K, D, group_size)
    if T_cam_board is None or len(ids) < 8:
        return None, "PnP failed (too few consistent corners)"
    if rms > 1.5:
        return None, f"reprojection {rms:.2f} px is too high (blurry, or wrong board size in config?)"
    return (T_cam_board, rms, len(ids)), None


def park_martin(samples):
    """Closed-form AX = XB (Park & Martin 1994) in numpy, over all pose pairs.
    A = T_world_tcp_i^-1 T_world_tcp_j (TCP motion), B = T_cam_board_i T_cam_board_j^-1."""
    alphas, betas, pairs = [], [], []
    for (G_i, C_i), (G_j, C_j) in itertools.combinations(samples, 2):
        A, B = cc.inv_T(G_i) @ G_j, C_i @ cc.inv_T(C_j)
        a, _ = cv2.Rodrigues(A[:3, :3])
        b, _ = cv2.Rodrigues(B[:3, :3])
        if np.linalg.norm(a) < np.radians(2):  # pairs that barely rotate carry no rotation info
            continue
        alphas.append(a.ravel())
        betas.append(b.ravel())
        pairs.append((A, B))
    if len(pairs) < 3:
        raise ValueError("not enough rotation between poses")
    # R_X maps every beta onto its alpha: orthogonal Procrustes, no centering.
    H = np.array(betas).T @ np.array(alphas)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    # (R_A - I) t_X = R_X t_B - t_A, stacked over all pairs.
    lhs = np.vstack([A[:3, :3] - np.eye(3) for A, _ in pairs])
    rhs = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in pairs])
    t = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return R, t


def solve_handeye(samples):
    """samples: list of (T_world_tcp, T_cam_board).
    Returns [(spread_mm, name, X = T_tcp_cam, rotation_spread_deg)], best first."""
    R_g2b = [s[0][:3, :3] for s in samples]
    t_g2b = [s[0][:3, 3] for s in samples]
    R_t2c = [s[1][:3, :3] for s in samples]
    t_t2c = [s[1][:3, 3] for s in samples]
    candidates = []
    try:
        candidates.append(("PARK_NUMPY", *park_martin(samples)))
    except (ValueError, np.linalg.LinAlgError):
        pass
    if hasattr(cv2, "calibrateHandEye"):  # missing in some OpenCV 5 builds
        for name, method in METHODS.items():
            try:
                candidates.append((name, *cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)))
            except cv2.error:
                continue
    results = []
    for name, R, t in candidates:
        X = cc.make_T(R, t)
        # The board does not move, so world <- board must come out the same for every sample.
        boards = [T_world_tcp @ X @ T_cam_board for T_world_tcp, T_cam_board in samples]
        positions = np.array([b[:3, 3] for b in boards])
        spread_mm = float(np.sqrt(np.mean(np.sum((positions - positions.mean(0)) ** 2, axis=1)))) * 1000
        angles = [cc.rotation_angle_deg(boards[0][:3, :3].T @ b[:3, :3]) for b in boards[1:]]
        results.append((spread_mm, name, X, float(np.max(angles)) if angles else 0.0))
    results.sort(key=lambda r: r[0])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["arm_a", "arm_b"])
    args = parser.parse_args()
    camera = f"{args.arm}_wrist_camera"
    samples_path = os.path.join(cc.FOLDER, f"{camera}_handeye_samples.yaml")

    config = cc.load_config()
    detect, board_points = cc.make_board_detector(config["board"])
    world = config["world_frame"]
    tcp_frame = config["tcp_frame"].format(arm=args.arm)
    link_frame = config["camera_link_frame"].format(camera=camera)

    node = cc.make_camera_node([camera], f"calib_{camera}")
    samples = []  # (T_world_tcp, T_cam_board)
    try:
        _, info = node.wait_for_camera(camera)
        K, D = cc.camera_info_to_K_D(info)
        optical_frame = info.header.frame_id
        print(f"camera optical frame: {optical_frame}, TCP frame: {tcp_frame}")
        print(HELP)
        while True:
            command = input(f"[{len(samples)} samples] > ").strip()
            if command == "q":
                break
            if command == "l":
                for i, (T_wt, T_cb) in enumerate(samples):
                    print(f"  {i}: tcp at {np.round(T_wt[:3, 3], 3)}, board "
                          f"{np.linalg.norm(T_cb[:3, 3]):.3f} m away")
            elif command == "u" and samples:
                samples.pop()
                print("  removed last sample")
            elif command == "s":
                solve(node, samples, tcp_frame, optical_frame, link_frame, camera)
            elif command == "":
                try:
                    T_world_tcp = node.lookup_still(world, tcp_frame)
                except Exception as error:
                    print(f"  not recorded: {error}")
                    continue
                measured, problem = measure_board(node, camera, detect, board_points, K, D,
                                                  cc.board_group_size(config["board"]))
                if problem:
                    print(f"  not recorded: {problem}")
                    continue
                T_cam_board, rms, count = measured
                samples.append((T_world_tcp, T_cam_board))
                diversity = max(
                    (cc.rotation_angle_deg(a[0][:3, :3].T @ b[0][:3, :3])
                     for a, b in itertools.combinations(samples, 2)), default=0.0)
                print(f"  recorded: {count} corners, {rms:.2f} px, board "
                      f"{np.linalg.norm(T_cam_board[:3, 3]):.3f} m away. "
                      f"Largest rotation between poses so far: {diversity:.0f} deg")
            else:
                print(HELP)
                continue
            with open(samples_path, "w") as samples_file:
                yaml.safe_dump([[a.tolist(), b.tolist()] for a, b in samples], samples_file)
    finally:
        cc.shutdown(node)


def board_spread_mm(samples, X):
    """How much world <- board moves across samples if the camera sits at X (tcp <- optical)."""
    positions = np.array([(T_wt @ X @ T_cb)[:3, 3] for T_wt, T_cb in samples])
    return float(np.sqrt(np.mean(np.sum((positions - positions.mean(0)) ** 2, axis=1)))) * 1000


def solve(node, samples, tcp_frame, optical_frame, link_frame, camera):
    if len(samples) < 8:
        print("  need at least 8 samples (12-20 is better)")
        return
    results = solve_handeye(samples)
    if not results:
        print("  every method failed. Add poses with more varied tilt.")
        return
    print("  board position spread across samples (lower is better):")
    for spread, name, _, angle in results:
        print(f"    {name:10s} {spread:6.2f} mm, rotation spread {angle:.2f} deg")
    spread, name, X, _ = results[0]
    print(f"  using {name}. Camera is {np.linalg.norm(X[:3, 3]) * 1000:.1f} mm from the TCP.")
    if spread > 5:
        print("  WARNING: spread > 5 mm. Check the board did not move, and add more tilted poses.")

    # The cell URDF already places the wrist camera on the arm (CAD camera mount). Compare.
    try:
        nominal = node.lookup(tcp_frame, optical_frame)
    except Exception as error:
        print(f"  no CAD (URDF) pose for {optical_frame} in tf to compare with: {error}")
        nominal = None
    if nominal is not None:
        delta = cc.inv_T(nominal) @ X
        nominal_spread = board_spread_mm(samples, nominal)
        print(f"  CAD pose from the URDF: board spread {nominal_spread:.2f} mm "
              f"(calibrated: {spread:.2f} mm)")
        print(f"  calibrated vs CAD: {np.linalg.norm(delta[:3, 3]) * 1000:.2f} mm, "
              f"{cc.rotation_angle_deg(delta[:3, :3]):.2f} deg")
        if nominal_spread < 3.0:
            print("  -> the CAD pose is already good. Nothing to change.")
        else:
            print_urdf_fix(node, camera, tcp_frame, optical_frame, X)

    cc.save_result(f"{camera}_handeye", tcp_frame, optical_frame, X,
                   {"method": f"handeye_{name}", "samples": len(samples),
                    "board_spread_mm": round(spread, 3), "publish": False})


def print_urdf_fix(node, camera, tcp_frame, optical_frame, X):
    """The camera already has a parent in the URDF, so a static tf cannot be added on top of it.
    Print the corrected origin of the URDF joint that places the camera instead."""
    parent, child = f"{camera}_mount_end_link", f"{camera}_base_link"
    try:
        T_parent_tcp = node.lookup(parent, tcp_frame)
        T_optical_child = node.lookup(optical_frame, child)
    except Exception as error:
        print(f"  could not compute the URDF fix ({parent} -> {child}): {error}")
        return
    T = T_parent_tcp @ X @ T_optical_child
    roll, pitch, yaw = cc.matrix_to_rpy(T[:3, :3])
    xyz = " ".join(f"{v:.5f}" for v in T[:3, 3])
    print(f"  -> to use the calibration, in urdf/cell_robotiq.urdf set the origin of the joint "
          f"{parent} -> {child} to:")
    print(f'     <origin xyz="{xyz}" rpy="{roll:.5f} {pitch:.5f} {yaw:.5f}"/>')


if __name__ == "__main__":
    main()
