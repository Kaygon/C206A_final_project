
import time
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image as ROSImage
from cv_bridge import CvBridge

from huggingface_hub import hf_hub_download
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


class Sam3LiveRGB(Node):

    def __init__(self):
        super().__init__("sam3_live_rgb")

        self.declare_parameter(
            "rgb_topic",
            "/arm_b_wrist_camera/zed_node/rgb/image_rect_color"
        )

        self.declare_parameter("prompt", "Ethernet port")
        self.declare_parameter("threshold", 0.3)
        self.declare_parameter("inference_hz", 1.0)

        self.rgb_topic = self.get_parameter("rgb_topic").value

        self.bridge = CvBridge()
        self.latest_image = None
        self.last_stamp = None

        self.output_dir = (
            Path(__file__).resolve().parent / "results"
        )
        self.output_dir.mkdir(
            parents=True, exist_ok=True
        )

        # Initialize SAM3 once
        self.get_logger().info("Loading SAM3...")

        checkpoint = hf_hub_download(
            repo_id="facebook/sam3",
            filename="sam3.pt",
            local_files_only=True
        )

        self.model = build_sam3_image_model(
            checkpoint_path=checkpoint,
            load_from_HF=False,
            device="cuda",
            eval_mode=True
        )

        self.processor = Sam3Processor(
            self.model,
            confidence_threshold=self.get_parameter(
                "threshold"
            ).value
        )

        # Subscribe to the wrist camera
        self.image_sub = self.create_subscription(
            ROSImage,
            self.rgb_topic,
            self.image_callback,
            qos_profile_sensor_data
        )

        # Publish visualization and binary mask
        self.overlay_pub = self.create_publisher(
            ROSImage,
            "/sam3/arm_b/overlay",
            1
        )

        self.mask_pub = self.create_publisher(
            ROSImage,
            "/sam3/arm_b/mask",
            1
        )

        hz = self.get_parameter("inference_hz").value

        self.timer = self.create_timer(
            1.0 / hz,
            self.process_image
        )

        self.get_logger().info(
            f"Listening to {self.rgb_topic}"
        )

    def image_callback(self, msg):
        if self.latest_image is None:
            self.get_logger().info("First camera image received!")
        self.latest_image = msg

    def process_image(self):
        self.get_logger().info("Timer triggered")

        if self.latest_image is None:
            return

        msg = self.latest_image

        stamp = (
            msg.header.stamp.sec,
            msg.header.stamp.nanosec
        )

        if stamp == self.last_stamp:
            return

        self.last_stamp = stamp

        prompt = self.get_parameter("prompt").value

        start = time.perf_counter()

        rgb = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="rgb8"
        )

        image = Image.fromarray(rgb)
        image.save(self.output_dir / "arm_b_raw.png")

        # SAM3 inference
        with torch.inference_mode(), torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):
            state = self.processor.set_image(image)

            output = self.processor.set_text_prompt(
                state=state,
                prompt=prompt
            )

        scores = (
            output["scores"]
            .detach().float().cpu().numpy()
            .reshape(-1)
        )

        overlay = rgb.copy()

        combined_mask = np.zeros(
            rgb.shape[:2],
            dtype=np.uint8
        )

        # Visualize every detected instance
        for i, score in enumerate(scores):

            mask = (
                output["masks"][i]
                .detach().float().cpu().numpy()
                .squeeze() > 0.5
            )

            if mask.shape != rgb.shape[:2]:
                self.get_logger().error(
                    f"Unexpected mask shape: {mask.shape}"
                )
                continue

            box = (
                output["boxes"][i]
                .detach().float().cpu().numpy()
            )

            x1, y1, x2, y2 = map(int, box)

            combined_mask[mask] = 255

            color = np.array([0, 255, 0])

            overlay[mask] = (
                0.5 * overlay[mask] + 0.5 * color
            ).astype(np.uint8)

            cv2.rectangle(
                overlay,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                overlay,
                f"{prompt} {i}: {score:.2f}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # Publish overlay
        overlay_msg = self.bridge.cv2_to_imgmsg(
            overlay,
            encoding="rgb8"
        )

        overlay_msg.header = msg.header
        self.overlay_pub.publish(overlay_msg)

        # Publish binary segmentation mask
        mask_msg = self.bridge.cv2_to_imgmsg(
            combined_mask,
            encoding="mono8"
        )

        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)

        # Save latest result for headless visualization
        Image.fromarray(overlay).save(
            self.output_dir / "arm_b_live_overlay.png"
        )

        Image.fromarray(combined_mask).save(
            self.output_dir / "arm_b_live_mask.png"
        )

        elapsed = time.perf_counter() - start

        self.get_logger().info(
            f"Prompt: {prompt} | "
            f"Objects: {len(scores)} | "
            f"Scores: {scores.round(3)} | "
            f"Time: {elapsed:.3f} s"
        )


def main():
    rclpy.init()
    node = Sam3LiveRGB()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

