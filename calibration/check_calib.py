#!/usr/bin/env python3
"""Check the calibration by drawing tf frames on the camera images.

Draws the origin and axes (x red, y green, z blue) of each frame in --frames on every camera
image and publishes it on /calib_check/<camera>. View with:
    ros2 run rqt_image_view rqt_image_view /calib_check/overview_camera
If the calibration is right, the dot for arm_a_tcp sits on the real tip of arm_a, etc.
Move each arm around (slowly) and watch the dot follow the tip in all three cameras.
For a number in mm, use the 'v' command in calib_overview_touch.py.

Needs running: cameras.launch.py, model.launch.py, publish_calib.launch.py.
"""
import argparse
import os
import time

import cv2
import numpy as np

import calib_common as cc

CAMERAS = ["overview_camera", "arm_a_wrist_camera", "arm_b_wrist_camera"]


def draw_frame(image, K, D, T_cam_frame, label, axis_m=0.05):
    if T_cam_frame[2, 3] <= 0.05:
        return  # behind or too close to the camera
    points = np.array([[0, 0, 0], [axis_m, 0, 0], [0, axis_m, 0], [0, 0, axis_m]], dtype=float)
    cam_points = (T_cam_frame[:3, :3] @ points.T).T + T_cam_frame[:3, 3]
    pixels, _ = cv2.projectPoints(cam_points, np.zeros(3), np.zeros(3), K, D)
    pixels = pixels.reshape(-1, 2).astype(int)
    origin = tuple(pixels[0])
    for end, color in zip(pixels[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.line(image, origin, tuple(end), color, 3)
    cv2.circle(image, origin, 7, (0, 255, 255), -1)
    cv2.putText(image, label, (origin[0] + 10, origin[1] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", nargs="+", default=["world", "arm_a_tcp", "arm_b_tcp"])
    args = parser.parse_args()

    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    node = cc.make_camera_node(CAMERAS, "check_calib")
    publishers = {c: node.create_publisher(Image, f"/calib_check/{c}", qos_profile_sensor_data)
                  for c in CAMERAS}
    print("publishing /calib_check/<camera>. Ctrl-C to stop.")
    try:
        while True:
            for camera in CAMERAS:
                msg, info = node.latest(camera)
                if msg is None or info is None:
                    continue
                image = cc.image_msg_to_bgr(msg)
                K, D = cc.camera_info_to_K_D(info)
                for frame in args.frames:
                    try:
                        T_cam_frame = node.lookup(info.header.frame_id, frame, timeout_s=0.05)
                    except Exception:
                        continue
                    draw_frame(image, K, D, T_cam_frame, frame)
                os.makedirs(os.path.join(cc.FOLDER, "check"), exist_ok=True)
                cv2.imwrite(os.path.join(cc.FOLDER, "check", f"{camera}.jpg"), image)
                out = Image()
                out.header = msg.header
                out.height, out.width = image.shape[:2]
                out.encoding, out.step = "bgr8", image.shape[1] * 3
                out.data = image.tobytes()
                publishers[camera].publish(out)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        cc.shutdown(node)


if __name__ == "__main__":
    main()
