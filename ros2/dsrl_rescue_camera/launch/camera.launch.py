"""The camera and the marker finder.

  ros2 launch dsrl_rescue_camera camera.launch.py                    camera v2, markers of 0.16 m (the A4 sheets)
  ... marker:=0.300                                                  side of the black square [m], as measured on the print
  ... size:=half                                                     820 x 616: faster, reaches half as far
  ... exposure:=4000 gain:=4.0                                       fixed exposure [microseconds], against blur in flight; 0: automatic
  ... fake:=true [scene:=board]                                      drawn pictures instead of the camera
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {"marker": "0.16", "size": "full", "exposure": "0", "gain": "4.0", "rate": "15.0", "calibration": "", "fake": "false", "scene": "markers"}


def nodes(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}; fake = a["fake"] == "true"
    out = [Node(package="dsrl_rescue_camera", executable="markers", name="markers", output="screen", on_exit=Shutdown(),
                parameters=[{"marker_size": float(a["marker"]), "calibration": a["calibration"], "source": "topic" if fake else "pi", "size": a["size"],
                             "rate": float(a["rate"]), "exposure": int(a["exposure"]), "gain": float(a["gain"])}])]
    if fake:
        out.append(Node(package="dsrl_rescue_camera", executable="fake_camera", name="camera", parameters=[{"scene": a["scene"], "marker_size": float(a["marker"])}]))
    return out


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] + [OpaqueFunction(function=nodes)])
