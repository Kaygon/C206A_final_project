"""Start one ZED X Mini driver per camera listed in config.yaml."""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource

FOLDER = os.path.dirname(os.path.realpath(__file__))
# Two cameras opening at the same moment make the Jetson's capture service time out.
SECONDS_BETWEEN_CAMERA_STARTS = 5.0


def generate_launch_description():
    with open(os.path.join(FOLDER, "config.yaml")) as config_file:
        cameras = yaml.safe_load(config_file)["cameras"]
    zed_launch_file = os.path.join(
        get_package_share_directory("zed_wrapper"), "launch", "zed_camera.launch.py"
    )
    return LaunchDescription(
        [
            TimerAction(
                period=camera_index * SECONDS_BETWEEN_CAMERA_STARTS,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(zed_launch_file),
                        launch_arguments={
                            "camera_name": camera_name,
                            "camera_model": "zedxm",
                            "serial_number": str(camera["serial_number"]),
                            "ros_params_override_path": os.path.join(FOLDER, "cameras.yaml"),
                            # The camera's place in the world comes from the URDF, not from
                            # the driver's own motion tracking.
                            "publish_tf": "false",
                            "publish_map_tf": "false",
                        }.items(),
                    )
                ],
            )
            for camera_index, (camera_name, camera) in enumerate(cameras.items())
        ]
    )
