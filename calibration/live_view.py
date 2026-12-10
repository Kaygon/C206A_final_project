#!/usr/bin/env python3
"""Live view of the three cameras in a web browser, with ArUco markers drawn on top.

No display needed: VS Code forwards the port to your laptop (Ports tab), so open
http://localhost:8080 there. Markers of the calibration board are outlined in green
with their width in pixels, and the count is shown top-left (green at 3+ tags, which is what
the calibration scripts need): use it to place the board. The board is set in calib_config.yaml.

Needs running: cameras.launch.py.   Usage: python3 calibration/live_view.py [--port 8080] [--check: calibration overlays]
"""
import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

CAMERAS = ["overview_camera", "arm_a_wrist_camera", "arm_b_wrist_camera"]
PAGE = """<!doctype html><html><head><title>Cameras</title>
<style>body{background:#111;color:#ddd;font-family:sans-serif;margin:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:8px}
img{width:100%;border:1px solid #333}</style></head><body><div class="grid">
""" + "".join(f'<div><div>{c}</div><img src="/stream/{c}"></div>' for c in CAMERAS) + """
</div></body></html>"""


def make_marker_detector(dictionary_name, border_bits=1):
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.minMarkerPerimeterRate = 0.01
        params.markerBorderBits = border_bits
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return lambda gray: detector.detectMarkers(gray)[:2]
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerPerimeterRate = 0.01
    params.markerBorderBits = border_bits
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)[:2]


def annotate(image, detect, total, scale=0.5):
    """Draw detected markers and their pixel width; small markers are hard to detect.
    Detection runs on a half-size image to keep up on the Jetson (AprilTags are slow); the
    calibration scripts detect at full size, so they find at least as many as shown here."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else gray
    corners, ids = detect(small)
    corners = [c / scale for c in corners] if ids is not None else corners
    count = 0 if ids is None else len(ids)
    widths = []
    for c in corners if count else []:
        pts = c.reshape(4, 2)
        widths.append(np.linalg.norm(pts[1] - pts[0]))
        cv2.polylines(image, [pts.astype(int)], True, (0, 255, 0), 3)
        cv2.putText(image, f"{widths[-1]:.0f}px", tuple(pts[0].astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    text = f"board markers: {count}/{total}"
    if widths:
        text += f"   width {min(widths):.0f}-{max(widths):.0f}px"
    cv2.rectangle(image, (0, 0), (720, 50), (0, 0, 0), -1)
    cv2.putText(image, text, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0, 255, 0) if count >= 3 else (0, 0, 255), 2)
    return image


class Frames:
    """Latest JPEG per camera, shared between the ROS callbacks and the web server."""

    def __init__(self):
        self.lock = threading.Lock()
        self.jpegs = {}

    def put(self, camera, jpeg):
        with self.lock:
            self.jpegs[camera] = jpeg

    def get(self, camera):
        with self.lock:
            return self.jpegs.get(camera)


def make_handler(frames):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            camera = self.path.removeprefix("/stream/")
            if camera not in CAMERAS:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpeg = frames.get(camera)
                    if jpeg is not None:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check", action="store_true",
                        help="show the /calib_check/<camera> overlays (needs calibration/check_calib.py running)")
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    import calib_common as cc

    board = cc.load_config()["board"]
    total = board.get("tag_cols", 0) * board.get("tag_rows", 0) or 17
    frames = Frames()
    detect = make_marker_detector(board["dictionary"], board.get("border_bits", 1))
    last = {}

    def on_image(camera, msg):
        now = time.time()
        if now - last.get(camera, 0) < 0.33:  # ~3 fps per camera is enough to place a board
            return
        last[camera] = now
        image = cc.image_msg_to_bgr(msg)
        if not args.check:
            image = annotate(image, detect, total)
        small = cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2))
        ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            frames.put(camera, jpeg.tobytes())

    rclpy.init()
    node = Node("live_view")
    for camera in CAMERAS:
        topic = f"/calib_check/{camera}" if args.check else f"/{camera}/zed_node/rgb/color/rect/image"
        node.create_subscription(Image, topic,
                                 lambda m, c=camera: on_image(c, m), qos_profile_sensor_data)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(frames))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"open http://localhost:{args.port} (VS Code forwards the port). Ctrl-C to stop.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:  # Ctrl-C may already have shut rclpy down
            pass


if __name__ == "__main__":
    main()
