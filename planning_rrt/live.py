"""Read-only access to the running system: joint states and one goal pose.

Creates subscriptions only. No publisher, no service call, no arm command.
"""
import time

import numpy as np


def read_live(names, pose_topic=None, timeout=10.):
    """In: joint names to wait for, optional PoseArray topic, timeout (s).
    Listens to /joint_states (and the topic) until both have arrived.
    Out: (dict joint name -> value, PoseArray message or None).
    Raises RuntimeError when something did not arrive in time."""
    import rclpy
    from geometry_msgs.msg import PoseArray
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    got = {}

    def on_joints(msg):
        values = dict(zip(msg.name, msg.position))
        if all(n in values and np.isfinite(values[n]) for n in names):
            got['joints'] = {n: float(values[n]) for n in names}

    def on_poses(msg):
        if msg.poses:
            got['poses'] = msg

    rclpy.init()
    node = Node('planning_rrt_reader')
    try:
        node.create_subscription(JointState, '/joint_states', on_joints,
                                 qos_profile_sensor_data)
        if pose_topic:
            # One latched and one normal subscription: whichever matches
            # the publisher receives the message.
            latched = QoSProfile(depth=1,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            node.create_subscription(PoseArray, pose_topic, on_poses, latched)
            node.create_subscription(PoseArray, pose_topic, on_poses, 1)
        end = time.monotonic() + timeout
        want = 2 if pose_topic else 1
        while rclpy.ok() and len(got) < want and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if 'joints' not in got:
        raise RuntimeError('no complete /joint_states message; is '
                           'model.launch.py running and setup.bash sourced?')
    if pose_topic and 'poses' not in got:
        raise RuntimeError(f'no poses on {pose_topic}')
    return got['joints'], got.get('poses')
