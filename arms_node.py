#!/usr/bin/env python3
"""ROS 2 node that watches the cameras, then moves one joint and the gripper of both arms
out and back.

Usage: arms_node.py

Both arms move once, together, as soon as an image has arrived from every camera. The
node streams joint targets to each arm at 200 Hz through an external-control session. The
grippers get one position when the arms start moving out and their start position again
when the arms start moving back. If either arm stops following, both sessions are stopped.
"""
import json
import math
import os
import urllib.error
import urllib.request

import rclpy
import yaml
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray

JOINT_NAMES = [f"joint{index}" for index in range(6)]
STREAM_RATE_HZ = 200.0
REPORT_PERIOD_S = 2.0
HOLD_S = 1.0
MAX_TRACKING_ERROR_RAD = 0.03
MAX_FEEDBACK_AGE_S = 0.3
FEEDBACK_TIMEOUT_S = 10.0
# Gripper positions and speeds are fractions: 0 is the closed end of the travel, 1 the open end.
GRIPPER_SPEED = 1.0
GRIPPER_COMMAND_PERIOD_S = 0.1
MAX_GRIPPER_ERROR = 0.02


class ArmApi:
    def __init__(self, url, token):
        self.url = f"{url}/api/v1"
        self.token = token

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        http_request = urllib.request.Request(f"{self.url}/{path}", data=data, method=method)
        http_request.add_header("Authorization", f"Bearer {self.token}")
        http_request.add_header("robot_kind", "live")
        http_request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(http_request, timeout=30) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{method} {path} failed: {error.code} {error.read().decode()}")

    def start_streaming(self):
        self.request(
            "POST", "external-control/start", {"controlledBy": "rosJazzy", "streamType": "joints"}
        )

    def stop_streaming(self):
        self.request("POST", "external-control/stop", {})


class Arm:
    def __init__(self, node, arm_name, arm):
        self.name = arm_name
        self.api = ArmApi(arm["url"], arm["token"])
        self.streaming = False
        self.hardware_joints = None
        self.start_joints = None
        self.target_joints = None
        self.measured_joints = None
        self.feedback_time = None
        self.gripper_start = None
        self.gripper_target = None
        self.measured_gripper = None
        self.joint_target_publisher = node.create_publisher(
            JointState,
            f"/{arm['bot_id']}/external/joints",
            QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE),
        )
        node.create_subscription(
            JointState,
            f"/{arm['bot_id']}/ro1/hardware/joint_state",
            self.on_hardware_joint_state,
            qos_profile_sensor_data,
        )
        node.create_subscription(
            JointState,
            f"/{arm['bot_id']}/external/robot_joints",
            lambda joint_state: self.on_joint_feedback(joint_state, node.now()),
            qos_profile_sensor_data,
        )
        self.gripper_target_publisher = node.create_publisher(
            Float64MultiArray,
            f"/{arm['bot_id']}/external/gripper",
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
        node.create_subscription(
            Float64MultiArray,
            f"/{arm['bot_id']}/external/robot_gripper",
            self.on_gripper_feedback,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )

    def on_hardware_joint_state(self, joint_state):
        self.hardware_joints = list(joint_state.position[:6])

    def on_joint_feedback(self, joint_state, time):
        self.measured_joints = list(joint_state.position[:6])
        self.feedback_time = time

    def on_gripper_feedback(self, gripper_state):
        self.measured_gripper = gripper_state.data[0]

    def has_feedback(self):
        return self.measured_joints is not None and self.measured_gripper is not None

    def start_streaming(self):
        self.start_joints = list(self.hardware_joints)
        self.target_joints = list(self.start_joints)
        self.api.start_streaming()
        self.streaming = True

    def stop_streaming(self):
        if self.streaming:
            self.streaming = False
            self.api.stop_streaming()

    def publish_target(self, stamp):
        joint_target = JointState()
        joint_target.header.stamp = stamp
        joint_target.name = JOINT_NAMES
        joint_target.position = self.target_joints
        self.joint_target_publisher.publish(joint_target)

    def publish_gripper_target(self):
        self.gripper_target_publisher.publish(
            Float64MultiArray(data=[self.gripper_target, GRIPPER_SPEED])
        )

    def tracking_error(self):
        return max(
            abs(measured - target)
            for measured, target in zip(self.measured_joints, self.target_joints)
        )


class ArmsNode(Node):
    def __init__(self, arms, motion, cameras):
        super().__init__("arms_node")
        self.moved_joint = motion["moved_joint"]
        self.offset_rad = motion["offset_rad"]
        self.gripper_offset = motion["gripper_offset"]
        self.ramp_s = motion["ramp_s"]

        self.latest_images = {}
        self.image_counts = {camera_name: 0 for camera_name in cameras}
        for camera_name in cameras:
            self.create_subscription(
                Image,
                f"/{camera_name}/zed_node/rgb/color/rect/image",
                lambda image, camera_name=camera_name: self.on_image(camera_name, image),
                qos_profile_sensor_data,
            )

        self.state = "waiting_for_images"
        self.motion_start_time = None
        self.session_start_time = None
        self.arms = [Arm(self, arm_name, arm) for arm_name, arm in arms.items()]
        self.create_timer(
            1.0 / STREAM_RATE_HZ, self.stream, callback_group=MutuallyExclusiveCallbackGroup()
        )
        self.create_timer(
            GRIPPER_COMMAND_PERIOD_S,
            self.command_grippers,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        self.create_timer(
            REPORT_PERIOD_S, self.report, callback_group=MutuallyExclusiveCallbackGroup()
        )

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def on_image(self, camera_name, image):
        self.latest_images[camera_name] = image
        self.image_counts[camera_name] += 1

    def report(self):
        for camera_name, count in self.image_counts.items():
            image = self.latest_images.get(camera_name)
            size = f"{image.width}x{image.height} {image.encoding}" if image else "no image yet"
            self.get_logger().info(f"{camera_name}: {count / REPORT_PERIOD_S:.1f} fps, {size}")
            self.image_counts[camera_name] = 0
        for arm in self.arms:
            if arm.hardware_joints is None:
                self.get_logger().info(f"{arm.name}: no joint state from the arm yet")
                return
            joints = ", ".join(f"{angle:+.3f}" for angle in arm.hardware_joints)
            self.get_logger().info(f"{arm.name} joint angles (rad): {joints}")
        if self.state == "waiting_for_images" and len(self.latest_images) == len(self.image_counts):
            self.start_motion()

    def start_motion(self):
        self.state = "starting_sessions"
        try:
            for arm in self.arms:
                self.get_logger().info(f"{arm.name}: starting external-control session")
                arm.start_streaming()
        except (RuntimeError, OSError) as error:
            self.finish(str(error))
            return
        self.session_start_time = self.now()
        self.state = "waiting_for_feedback"

    def stream(self):
        if self.state in ("waiting_for_images", "starting_sessions", "finished"):
            return
        stamp = self.get_clock().now().to_msg()
        for arm in self.arms:
            arm.publish_target(stamp)
        if self.state == "waiting_for_feedback":
            if all(arm.has_feedback() for arm in self.arms):
                self.start_moving()
            elif self.now() - self.session_start_time > FEEDBACK_TIMEOUT_S:
                self.finish("no joint or gripper feedback from the arms")
        elif self.state == "moving":
            self.update_targets()

    def command_grippers(self):
        if self.state == "moving":
            for arm in self.arms:
                arm.publish_gripper_target()

    def start_moving(self):
        for arm in self.arms:
            arm.gripper_start = arm.measured_gripper
            arm.gripper_target = arm.gripper_start
            gripper_end = arm.gripper_start + self.gripper_offset
            if not 0.0 <= gripper_end <= 1.0:
                self.finish(
                    f"{arm.name} gripper is at {arm.gripper_start:.2f}; moving it by "
                    f"{self.gripper_offset} would leave the 0 to 1 range"
                )
                return
        self.get_logger().info(
            f"moving joint {self.moved_joint} of both arms by {self.offset_rad} rad and both "
            f"grippers by {self.gripper_offset}, and back"
        )
        self.motion_start_time = self.now()
        self.state = "moving"

    def update_targets(self):
        for arm in self.arms:
            tracking_error = arm.tracking_error()
            if tracking_error > MAX_TRACKING_ERROR_RAD:
                self.finish(f"{arm.name} is {tracking_error:.3f} rad away from its target")
                return
            if self.now() - arm.feedback_time > MAX_FEEDBACK_AGE_S:
                self.finish(f"joint feedback from {arm.name} stopped")
                return
        elapsed_s = self.now() - self.motion_start_time
        fraction, finished = self.fraction_at(elapsed_s)
        gripper_moved = HOLD_S <= elapsed_s < 2 * HOLD_S + self.ramp_s
        for arm in self.arms:
            target_joints = list(arm.start_joints)
            target_joints[self.moved_joint] += self.offset_rad * fraction
            arm.target_joints = target_joints
            arm.gripper_target = arm.gripper_start + (self.gripper_offset if gripper_moved else 0.0)
        if finished:
            for arm in self.arms:
                if abs(arm.measured_gripper - arm.gripper_start) > MAX_GRIPPER_ERROR:
                    self.finish(
                        f"{arm.name} gripper is at {arm.measured_gripper:.2f}, not back at "
                        f"{arm.gripper_start:.2f}"
                    )
                    return
            self.finish("both arms and grippers are back at their start positions")

    def fraction_at(self, elapsed_s):
        """How far along the move the arms should be, 0 at the start position and 1 at the
        far end: hold, smooth ramp out, hold, smooth ramp back, hold."""
        if elapsed_s < HOLD_S:
            return 0.0, False
        elapsed_s -= HOLD_S
        if elapsed_s < self.ramp_s:
            return 0.5 * (1 - math.cos(math.pi * elapsed_s / self.ramp_s)), False
        elapsed_s -= self.ramp_s
        if elapsed_s < HOLD_S:
            return 1.0, False
        elapsed_s -= HOLD_S
        if elapsed_s < self.ramp_s:
            return 0.5 * (1 + math.cos(math.pi * elapsed_s / self.ramp_s)), False
        elapsed_s -= self.ramp_s
        return 0.0, elapsed_s >= HOLD_S

    def finish(self, message):
        self.state = "finished"
        self.stop_streaming()
        self.get_logger().info(f"external-control sessions stopped: {message}")

    def stop_streaming(self):
        errors = []
        for arm in self.arms:
            try:
                arm.stop_streaming()
            except (RuntimeError, OSError) as error:
                errors.append(f"{arm.name}: {error}")
        if errors:
            raise RuntimeError("; ".join(errors))


def main():
    config_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "config.yaml")
    with open(config_path) as config_file:
        config = yaml.safe_load(config_file)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = ArmsNode(config["arms"], config["motion"], config["cameras"])
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.stop_streaming()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
