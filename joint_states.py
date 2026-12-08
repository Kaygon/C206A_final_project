#!/usr/bin/env python3
"""Republish both arms' joint angles and gripper positions on /joint_states under the joint
names the URDF uses."""
import os

import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

JOINTS_PER_ARM = 6
PUBLISH_RATE_HZ = 50.0


class JointStates(Node):
    def __init__(self, arms, urdf):
        super().__init__("joint_states")
        self.joint_prefix = urdf["joint_prefix"]
        self.gripper_closed_position = urdf["gripper_closed_position"]
        self.gripper_open_position = urdf["gripper_open_position"]
        self.arm_positions = {arm_name: None for arm_name in arms}
        self.gripper_positions = {arm_name: None for arm_name in arms}
        for arm_name, arm in arms.items():
            self.create_subscription(
                JointState,
                f"/{arm['bot_id']}/ro1/hardware/joint_state",
                lambda joint_state, arm_name=arm_name: self.on_joint_state(arm_name, joint_state),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Float64MultiArray,
                f"/{arm['bot_id']}/external/robot_gripper",
                lambda gripper_state, arm_name=arm_name: self.on_gripper_state(
                    arm_name, gripper_state
                ),
                QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
            )
        self.joint_states_publisher = self.create_publisher(JointState, "/joint_states", 10)
        self.create_timer(1.0 / PUBLISH_RATE_HZ, self.publish)

    def on_joint_state(self, arm_name, joint_state):
        self.arm_positions[arm_name] = list(joint_state.position[:JOINTS_PER_ARM])

    def on_gripper_state(self, arm_name, gripper_state):
        self.gripper_positions[arm_name] = gripper_state.data[0]

    def gripper_joint_position(self, gripper_position):
        """The URDF's gripper joint runs from 0 at its closed end to 1 at its open end."""
        fraction = (gripper_position - self.gripper_closed_position) / (
            self.gripper_open_position - self.gripper_closed_position
        )
        return min(max(fraction, 0.0), 1.0)

    def publish(self):
        if any(positions is None for positions in self.arm_positions.values()):
            return
        if any(position is None for position in self.gripper_positions.values()):
            return
        joint_states = JointState()
        joint_states.header.stamp = self.get_clock().now().to_msg()
        for arm_name, positions in self.arm_positions.items():
            for joint_index, position in enumerate(positions):
                joint_states.name.append(f"{self.joint_prefix}_{arm_name}_joint{joint_index}")
                joint_states.position.append(position)
            joint_states.name.append(f"{self.joint_prefix}_{arm_name}_gripper_width_joint")
            joint_states.position.append(
                self.gripper_joint_position(self.gripper_positions[arm_name])
            )
        self.joint_states_publisher.publish(joint_states)


def main():
    config_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "config.yaml")
    with open(config_path) as config_file:
        config = yaml.safe_load(config_file)
    rclpy.init()
    node = JointStates(config["arms"], config["urdf"])
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
