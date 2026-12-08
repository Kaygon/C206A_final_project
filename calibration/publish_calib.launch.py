"""Publish the camera calibration from camera_calibration.yaml as static tf.

Usage:  ros2 launch ./calibration/publish_calib.launch.py
"""
import os

import yaml
from launch import LaunchDescription
from launch_ros.actions import Node

FOLDER = os.path.dirname(os.path.realpath(__file__))


def generate_launch_description():
    path = os.path.join(FOLDER, "camera_calibration.yaml")
    if not os.path.exists(path):
        raise RuntimeError(f"{path} not found. Run the calibration scripts first.")
    with open(path) as result_file:
        results = yaml.safe_load(result_file) or {}
    nodes = []
    for name, entry in results.items():
        if not entry.get("publish", True):
            continue  # e.g. wrist cameras: already placed by the URDF, see calib_wrist_handeye.py
        x, y, z = entry["translation"]
        qx, qy, qz, qw = entry["rotation_xyzw"]
        nodes.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name=f"calib_tf_{name}",
                arguments=[
                    "--x", str(x), "--y", str(y), "--z", str(z),
                    "--qx", str(qx), "--qy", str(qy), "--qz", str(qz), "--qw", str(qw),
                    "--frame-id", entry["parent"], "--child-frame-id", entry["child"],
                ],
            )
        )
    return LaunchDescription(nodes)
