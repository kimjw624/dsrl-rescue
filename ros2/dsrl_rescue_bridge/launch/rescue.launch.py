"""Fly one mission with a running PX4 and DDS agent.

    ros2 launch dsrl_rescue_bridge rescue.launch.py config:=sitl_x500 label:=first
    ros2 launch dsrl_rescue_bridge rescue.launch.py config:=/path/to/my_vehicle.yaml trees:="3,0.2,0.3" hazards:=none

`config` is a name in config/ or a path. Every setting of the YAML can be given as an argument as well; `none` clears a
text. `--show-args` lists them.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

import dsrl_rescue_bridge  # noqa: F401  (finds the core package)
from dsrl_rescue.deploy.settings import defaults, merge, read_yaml


def setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context).strip()
    config = Path(get("config")).expanduser()
    if not config.is_file():
        config = Path(get_package_share_directory("dsrl_rescue_bridge")) / "config" / f"{get('config')}.yaml"
        if not config.is_file():
            raise RuntimeError(f"no config '{get('config')}' (have {', '.join(sorted(p.stem for p in config.parent.glob('*.yaml')))})")
    # merged here, not by ROS: given 1.0 in a file and "2.0" as an argument, ROS keeps both and uses 1.0
    given = {k: v for k, v in context.launch_configurations.items() if k != "config" and v.strip()}      # typos included
    settings = merge(read_yaml(config), given)
    return [Node(package="dsrl_rescue_bridge", executable="rescue_node", name="dsrl_rescue", output="screen", emulate_tty=True,
                 parameters=[settings])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("config", default_value="sitl_x500", description="name in config/ or a path")]
                             + [DeclareLaunchArgument(n, default_value="", description=f"instead of the YAML's; default {v!r}") for n, v in defaults().items()]
                             + [OpaqueFunction(function=setup)])
