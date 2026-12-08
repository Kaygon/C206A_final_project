"""Publish the cell model: the URDF on /robot_description and the transform of every arm link."""
import os
import sys

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

FOLDER = os.path.dirname(os.path.realpath(__file__))


def generate_launch_description():
    with open(os.path.join(FOLDER, "urdf", "cell_robotiq.urdf")) as urdf_file:
        robot_description = urdf_file.read()
    return LaunchDescription(
        [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": robot_description}],
            ),
            ExecuteProcess(
                cmd=[sys.executable, os.path.join(FOLDER, "joint_states.py")], output="screen"
            ),
        ]
    )
