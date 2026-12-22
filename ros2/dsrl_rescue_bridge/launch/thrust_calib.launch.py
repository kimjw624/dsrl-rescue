"""Thrust sweep (see thrust_calib_node.py). Empty space with 15 m of height above it."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = {"altitude": "15.0", "levels": "0.40,0.50,0.60,0.70,0.80,0.90", "hover": "0.6", "output": "/tmp/thrust.yaml"}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args.items()] + [
        Node(package="dsrl_rescue_bridge", executable="thrust_calib", output="screen", emulate_tty=True,
             parameters=[{k: LaunchConfiguration(k) for k in args}])])
