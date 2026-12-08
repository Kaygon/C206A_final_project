#!/usr/bin/env python3
"""Save one image from each camera to snapshots/<camera>.png (no display needed)."""
import os, cv2, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

CAMERAS = ["overview_camera", "arm_a_wrist_camera", "arm_b_wrist_camera"]
OUT = os.path.join(os.path.dirname(os.path.realpath(__file__)), "snapshots")

class Snap(Node):
    def __init__(self):
        super().__init__("snap_cameras")
        os.makedirs(OUT, exist_ok=True)
        self.saved = set()
        for c in CAMERAS:
            self.create_subscription(Image, f"/{c}/zed_node/rgb/color/rect/image",
                                     lambda m, c=c: self.save(c, m), qos_profile_sensor_data)
    def save(self, camera, m):
        if camera in self.saved:
            return
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 4]
        img = cv2.cvtColor(img.reshape(m.height, m.width, 4), cv2.COLOR_BGRA2BGR)
        cv2.imwrite(os.path.join(OUT, f"{camera}.png"), img)
        self.saved.add(camera)
        print(f"saved snapshots/{camera}.png")

rclpy.init()
node = Snap()
end = node.get_clock().now().nanoseconds + 10e9
while len(node.saved) < len(CAMERAS) and node.get_clock().now().nanoseconds < end:
    rclpy.spin_once(node, timeout_sec=0.5)
missing = set(CAMERAS) - node.saved
if missing:
    print("no image from:", ", ".join(sorted(missing)))
