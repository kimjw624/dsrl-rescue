"""PX4's topics: names, message classes, quality of service."""
from __future__ import annotations

import re

from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleControlMode, VehicleLocalPosition,
                          VehicleOdometry, VehicleRatesSetpoint, VehicleStatus)
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

TOPICS = {"odometry": ("/fmu/out/vehicle_odometry", VehicleOdometry),
          "local_position": ("/fmu/out/vehicle_local_position", VehicleLocalPosition),
          "status": ("/fmu/out/vehicle_status", VehicleStatus),
          "control_mode": ("/fmu/out/vehicle_control_mode", VehicleControlMode),            # thrust calibration only
          "offboard_control_mode": ("/fmu/in/offboard_control_mode", OffboardControlMode),
          "trajectory_setpoint": ("/fmu/in/trajectory_setpoint", TrajectorySetpoint),
          "rates_setpoint": ("/fmu/in/vehicle_rates_setpoint", VehicleRatesSetpoint),
          "vehicle_command": ("/fmu/in/vehicle_command", VehicleCommand)}

CMD_LAND, CMD_SET_MODE, CMD_ARM = 21, 176, 400          # MAV_CMD numbers of VehicleCommand


def topic_name(key: str) -> str:
    """PX4's name of a topic: it appends _v<N> when the message has MESSAGE_VERSION N > 0, and N depends on the PX4
    release. The installed px4_msgs must come from the same release, so the number is read from it."""
    base, cls = TOPICS[key]
    version = int(getattr(cls, "MESSAGE_VERSION", 0) or 0)
    return re.sub(r"_v\d+$", "", base) + (f"_v{version}" if version > 0 else "")


def qos(depth: int) -> QoSProfile:
    return QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                      history=HistoryPolicy.KEEP_LAST, depth=depth)


def vehicle_command(command: int, stamp_us: int = 0, **params) -> VehicleCommand:
    msg = VehicleCommand()
    msg.timestamp, msg.command = int(stamp_us), int(command)
    for i in range(1, 8):
        setattr(msg, f"param{i}", float(params.get(f"param{i}", 0.0)))
    msg.target_system = msg.target_component = msg.source_system = msg.source_component = 1
    msg.from_external = True
    return msg
