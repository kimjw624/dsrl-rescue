"""The camera and the marker finder.

  ros2 launch dsrl_rescue_camera camera.launch.py                    camera v2, markers of 0.16 m (the A4 sheets)
  ... marker:=0.300                                                  side of the black square [m], as measured on the print
  ... size:=half                                                     820 x 616: faster, reaches half as far
  ... exposure:=4000 gain:=4.0                                       fixed exposure [microseconds], against blur in flight; 0: automatic
  ... fake:=true [scene:=board]                                      drawn pictures instead of the camera
"""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {"marker": "0.16", "size": "full", "format": "", "camera": "0", "exposure": "0", "gain": "4.0", "calibration": "", "fake": "false", "scene": "markers"}


def nodes(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    remembered = Path.home() / "dsrl_camera" / "format"                    # scripts/camera_setup.sh writes the format that worked
    fmt = a["format"] or (remembered.read_text().strip() if remembered.exists() else "YUYV")
    w, h = {"full": (1640, 1232), "half": (820, 616)}[a["size"]]
    if a["fake"] == "true":
        camera = Node(package="dsrl_rescue_camera", executable="fake_camera", name="camera", parameters=[{"scene": a["scene"], "marker_size": float(a["marker"])}])
    else:
        p = {"camera": int(a["camera"]) if a["camera"].isdigit() else a["camera"], "role": "video", "format": fmt, "width": w, "height": h,
             "sensor_mode": "1640:1232", "frame_id": "camera", "FrameDurationLimits": [66667, 66667]}      # the mode with the whole view; 15 pictures/s
        if int(a["exposure"]) > 0:
            p |= {"AeEnable": False, "ExposureTime": int(a["exposure"]), "AnalogueGain": float(a["gain"])}
        camera = Node(package="camera_ros", executable="camera_node", name="camera", parameters=[p])
    return [camera, Node(package="dsrl_rescue_camera", executable="markers", name="markers", output="screen",
                         parameters=[{"marker_size": float(a["marker"]), "calibration": a["calibration"]}])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] + [OpaqueFunction(function=nodes)])
