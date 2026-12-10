"""Shared helpers for the camera calibration scripts: marker detection, pose math, a camera
node that keeps the latest image, and result saving."""
import datetime
import os
import threading
import time

import cv2
import numpy as np
import yaml

FOLDER = os.path.dirname(os.path.realpath(__file__))
CONFIG_PATH = os.path.join(FOLDER, "calib_config.yaml")
RESULT_PATH = os.path.join(FOLDER, "camera_calibration.yaml")


def load_config():
    with open(CONFIG_PATH) as config_file:
        return yaml.safe_load(config_file)


# ---------------------------------------------------------------- rotations / transforms


def quat_to_matrix(x, y, z, w):
    q = np.array([x, y, z, w], dtype=float)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(R):
    """Rotation matrix -> (x, y, z, w)."""
    trace = np.trace(R)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def matrix_to_rpy(R):
    """URDF roll-pitch-yaw (fixed axes x, y, z): R = Rz(yaw) Ry(pitch) Rx(roll)."""
    pitch = np.arcsin(-np.clip(R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-6:
        roll, yaw = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        roll, yaw = np.arctan2(-R[1, 2], R[1, 1]), 0.0
    return roll, pitch, yaw


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rotation_angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def transform_msg_to_T(transform):
    """geometry_msgs/Transform -> 4x4."""
    q, t = transform.rotation, transform.translation
    return make_T(quat_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z])


def kabsch(points_from, points_to):
    """Best R, t with points_to ~= R @ points_from + t (least squares). Nx3 inputs."""
    P = np.asarray(points_from, dtype=float)
    Q = np.asarray(points_to, dtype=float)
    p_mean, q_mean = P.mean(axis=0), Q.mean(axis=0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = q_mean - R @ p_mean
    return R, t


# ---------------------------------------------------------------- markers


def make_detector(dictionary_name, border_bits=1):
    """Works with both the old (<4.7) and new cv2.aruco APIs. Returns detect(gray).
    border_bits: width of the black border in tag cells (2 for the Kalibr-style AprilGrid)."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.01   # small / far markers too
        params.adaptiveThreshWinSizeMax = 53   # and big ones close up
        params.adaptiveThreshWinSizeStep = 10
        params.markerBorderBits = border_bits
        detector = cv2.aruco.ArucoDetector(dictionary, params)

        def detect(gray):
            corners, ids, _ = detector.detectMarkers(gray)
            return corners, ids

    else:
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.01   # small / far markers too
        params.adaptiveThreshWinSizeMax = 53   # and big ones close up
        params.adaptiveThreshWinSizeStep = 10
        params.markerBorderBits = border_bits

        def detect(gray):
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
            return corners, ids

    return detect


def detections_dict(corners, ids):
    """{id: 4x2 pixel corners}, corners in ArUco order 0=TL 1=TR 2=BR 3=BL."""
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.flatten(), corners)}


def marker_object_points(size):
    """Corners of one marker in its own frame (x right, y up, z out of the paper)."""
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=float)


def make_board_detector(board_config):
    """Calibration board detector. Returns (detect(gray) -> {corner_id: pixel 2},
    {corner_id: board xyz 3}). Supports the big AprilGrid (type: aprilgrid) and the small
    Standard Bots ChArUco board (type: charuco)."""
    if board_config.get("type", "charuco") == "aprilgrid":
        return _make_aprilgrid_detector(board_config)
    return _make_charuco_detector(board_config)


def _make_aprilgrid_detector(board_config):
    """AprilGrid: tag_cols x tag_rows AprilTags, IDs row by row. Holding the board so the tags
    read upright, ID 0 is at the top RIGHT and IDs increase to the left, then down (checked on
    the board photo). Board frame: origin at the top-left corner of the top-left black square,
    x right, y down, z into the board. Corner id = tag_id * 4 + k, k in ArUco order (TL, TR,
    BR, BL).

    The config holds what you measure with a ruler: the printed black square and the white gap.
    These tags have a 2-bit black border (Kalibr style): detected with markerBorderBits = 2, the
    outline OpenCV finds is the printed black square itself (checked on the board photo: 0.99x,
    and gap / square = 0.30 there, the same as the ruler)."""
    cols, rows = board_config["tag_cols"], board_config["tag_rows"]
    size = board_config["black_square_m"]
    pitch = size + board_config["gap_m"]
    inset = 0.0
    object_points = {}
    for tag_id in range(cols * rows):
        row, col = divmod(tag_id, cols)
        x0, y0 = (cols - 1 - col) * pitch + inset, row * pitch + inset
        tag = [[x0, y0, 0], [x0 + size, y0, 0], [x0 + size, y0 + size, 0], [x0, y0 + size, 0]]
        for k in range(4):
            object_points[tag_id * 4 + k] = np.array(tag[k], dtype=float)

    detect_markers = make_detector(board_config["dictionary"], board_config.get("border_bits", 1))

    def detect(gray):
        found = {}
        for tag_id, corners in detections_dict(*detect_markers(gray)).items():
            if tag_id < cols * rows:
                for k in range(4):
                    found[tag_id * 4 + k] = corners[k]
        return found

    return detect, object_points


def _make_charuco_detector(board_config):
    """ChArUco board (the Standard Bots 437-00020-A). Works with the old (<4.7) and new
    cv2.aruco APIs."""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board_config["dictionary"]))
    size = (board_config["squares_x"], board_config["squares_y"])
    square, marker = board_config["square_size_m"], board_config["marker_size_m"]
    if hasattr(cv2.aruco, "CharucoDetector"):
        board = cv2.aruco.CharucoBoard(size, square, marker, dictionary)
        marker_params = cv2.aruco.DetectorParameters()
        marker_params.minMarkerPerimeterRate = 0.005  # same as live_view.py: small markers too
        detector = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), marker_params)
        board_corners = np.asarray(board.getChessboardCorners(), dtype=float)

        def detect_raw(gray):
            corners, ids, _, _ = detector.detectBoard(gray)
            return corners, ids

    else:
        board = cv2.aruco.CharucoBoard_create(size[0], size[1], square, marker, dictionary)
        params = cv2.aruco.DetectorParameters_create()
        params.minMarkerPerimeterRate = 0.005  # same as live_view.py: small markers too
        board_corners = np.asarray(board.chessboardCorners, dtype=float)

        def detect_raw(gray):
            marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
            if marker_ids is None:
                return None, None
            _, corners, ids = cv2.aruco.interpolateCornersCharuco(marker_corners, marker_ids, gray, board)
            return corners, ids

    def detect(gray):
        corners, ids = detect_raw(gray)
        if ids is None or corners is None:
            return {}
        return {int(i): c.reshape(2).astype(float) for i, c in zip(ids.flatten(), corners)}

    object_points = {i: board_corners[i].reshape(3) for i in range(len(board_corners))}
    return detect, object_points


make_charuco_detector = make_board_detector  # old name


def average_charuco(frames, detect):
    """Average each board corner's pixel position over frames (corners seen in half or more)."""
    sums, counts = {}, {}
    for frame in frames:
        for corner_id, pixel in detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)).items():
            sums[corner_id] = sums.get(corner_id, 0) + pixel
            counts[corner_id] = counts.get(corner_id, 0) + 1
    needed = max(1, len(frames) // 2)
    return {i: sums[i] / counts[i] for i in sums if counts[i] >= needed}


def solve_pnp(object_points, image_points, K, D, single_marker=False):
    """Returns (T_camera_object 4x4, RMS reprojection error in px) or (None, None)."""
    obj = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    flag = cv2.SOLVEPNP_IPPE_SQUARE if single_marker else cv2.SOLVEPNP_ITERATIVE
    if not single_marker and len(obj) >= 4:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=flag)
    if not ok:
        return None, None
    projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rvec)
    return make_T(R, tvec), rms


def solve_board_pnp(corners, object_points, K, D, group_size=1, max_rounds=3):
    """PnP on board corners {id: pixel} that drops tags which disagree with the rest.

    Some AprilGrid tags are now and then detected with an outline ~10% too small (the detector
    catches an inner edge), which puts those 4 corners ~8 px off. Corners are grouped by tag
    (group_size=4 for the AprilGrid, corner id // 4), the worst groups are removed if their error
    is > 2 px and > 3x the median, and PnP is solved again.
    Returns (T_camera_board, rms px, kept corner ids, number of dropped tags) or (None, ...)."""
    ids = sorted(corners)
    dropped = 0
    for _ in range(max_rounds + 1):
        if len(ids) < 4:
            return None, None, ids, dropped
        obj = np.array([object_points[i] for i in ids])
        img = np.array([corners[i] for i in ids])
        T, _ = solve_pnp(obj, img, K, D)
        if T is None:
            return None, None, ids, dropped
        rvec, _ = cv2.Rodrigues(T[:3, :3])
        projected, _ = cv2.projectPoints(obj, rvec, T[:3, 3], K, D)
        errors = np.linalg.norm(projected.reshape(-1, 2) - img, axis=1)
        groups = {}
        for i, e in zip(ids, errors):
            groups.setdefault(i // group_size, []).append(e)
        group_error = {g: float(np.mean(v)) for g, v in groups.items()}
        median = float(np.median(list(group_error.values())))
        bad = {g for g, e in group_error.items() if e > max(2.0, 3.0 * median)}
        if not bad:
            break
        ids = [i for i in ids if i // group_size not in bad]
        dropped += len(bad)
    rms = float(np.sqrt(np.mean(errors ** 2)))
    return T, rms, ids, dropped


def board_group_size(board_config):
    return 4 if board_config.get("type") == "aprilgrid" else 1


# ---------------------------------------------------------------- images


def image_msg_to_bgr(msg):
    """sensor_msgs/Image (bgra8 / bgr8 / rgb8 / mono8) -> BGR numpy, without cv_bridge."""
    data = np.frombuffer(msg.data, dtype=np.uint8)
    rows = data.reshape(msg.height, msg.step)
    if msg.encoding in ("bgra8", "rgba8"):
        image = rows[:, : msg.width * 4].reshape(msg.height, msg.width, 4)
        code = cv2.COLOR_BGRA2BGR if msg.encoding == "bgra8" else cv2.COLOR_RGBA2BGR
        return cv2.cvtColor(image, code)
    if msg.encoding in ("bgr8", "rgb8"):
        image = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return image.copy() if msg.encoding == "bgr8" else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if msg.encoding == "mono8":
        return cv2.cvtColor(rows[:, : msg.width].copy(), cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported image encoding {msg.encoding}")


def camera_info_to_K_D(info):
    K = np.array(info.k, dtype=float).reshape(3, 3)
    D = np.array(info.d, dtype=float) if len(info.d) else np.zeros(5)
    return K, D


# ---------------------------------------------------------------- ROS node


def make_camera_node(camera_names, node_name):
    """A node that keeps the latest image and camera_info of each camera plus a tf buffer.
    Imports rclpy here so the math above can be tested without ROS."""
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import Buffer, TransformListener

    class CameraNode(Node):
        def __init__(self):
            super().__init__(node_name)
            self.lock = threading.Lock()
            self.images = {}
            self.infos = {}
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            for camera in camera_names:
                base = f"/{camera}/zed_node/rgb/color/rect"
                self.create_subscription(
                    Image, f"{base}/image",
                    lambda m, c=camera: self._store(self.images, c, m), qos_profile_sensor_data,
                )
                self.create_subscription(
                    CameraInfo, f"{base}/camera_info",
                    lambda m, c=camera: self._store(self.infos, c, m), qos_profile_sensor_data,
                )

        def _store(self, table, camera, msg):
            with self.lock:
                table[camera] = msg

        def latest(self, camera):
            with self.lock:
                return self.images.get(camera), self.infos.get(camera)

        def wait_for_camera(self, camera, timeout_s=15.0):
            end = time.time() + timeout_s
            while time.time() < end:
                image, info = self.latest(camera)
                if image is not None and info is not None:
                    return image, info
                time.sleep(0.1)
            raise RuntimeError(
                f"no image/camera_info from {camera}. Is cameras.launch.py running and was "
                "setup.bash sourced in this terminal?"
            )

        def lookup(self, target_frame, source_frame, timeout_s=2.0):
            """T_target_source: pose of source_frame expressed in target_frame (latest)."""
            from rclpy.duration import Duration
            transform = self.tf_buffer.lookup_transform(
                target_frame, source_frame, Time(), timeout=Duration(seconds=timeout_s)
            )
            return transform_msg_to_T(transform.transform)

        def lookup_still(self, target_frame, source_frame, wait_s=0.3, max_move_m=0.0005):
            """Look up twice; refuse if the frame moved in between (arm still moving)."""
            first = self.lookup(target_frame, source_frame)
            time.sleep(wait_s)
            second = self.lookup(target_frame, source_frame)
            moved = np.linalg.norm(first[:3, 3] - second[:3, 3])
            if moved > max_move_m:
                raise RuntimeError(f"{source_frame} moved {moved * 1000:.1f} mm, hold the arm still")
            return second

        def frames_from(self, camera, count, timeout_s=5.0):
            """Collect `count` new images (BGR) of one camera."""
            frames, last_stamp, end = [], None, time.time() + timeout_s
            while len(frames) < count and time.time() < end:
                image, _ = self.latest(camera)
                if image is not None:
                    stamp = (image.header.stamp.sec, image.header.stamp.nanosec)
                    if stamp != last_stamp:
                        frames.append(image_msg_to_bgr(image))
                        last_stamp = stamp
                time.sleep(0.01)
            return frames

    rclpy.init()
    node = CameraNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    return node


def shutdown(node):
    import rclpy
    node.destroy_node()
    try:
        rclpy.shutdown()
    except Exception:  # Ctrl-C may already have shut rclpy down
        pass


def average_detections(frames, detect):
    """Detect markers in several frames and average each corner's pixel position."""
    sums, counts = {}, {}
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for marker_id, corners in detections_dict(*detect(gray)).items():
            sums[marker_id] = sums.get(marker_id, 0) + corners
            counts[marker_id] = counts.get(marker_id, 0) + 1
    needed = max(1, len(frames) // 2)  # seen in at least half the frames
    return {i: sums[i] / counts[i] for i in sums if counts[i] >= needed}


# ---------------------------------------------------------------- results


def save_result(key, parent, child, T, extra):
    results = {}
    if os.path.exists(RESULT_PATH):
        with open(RESULT_PATH) as result_file:
            results = yaml.safe_load(result_file) or {}
    results[key] = {
        "parent": parent,
        "child": child,
        "translation": [round(float(v), 6) for v in T[:3, 3]],
        "rotation_xyzw": [round(float(v), 8) for v in matrix_to_quat(T[:3, :3])],
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        **extra,
    }
    with open(RESULT_PATH, "w") as result_file:
        yaml.safe_dump(results, result_file, sort_keys=False)
    print(f"saved '{key}' ({parent} -> {child}) to {RESULT_PATH}")
