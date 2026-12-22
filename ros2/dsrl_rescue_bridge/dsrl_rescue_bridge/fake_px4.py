"""A stand-in PX4 on real ROS 2 topics: tests the node, its timing and its CPU use without PX4, simulator or DDS agent.

    ros2 run dsrl_rescue_bridge fake_px4 --config sitl_x500 --duration 90
    ros2 launch dsrl_rescue_bridge rescue.launch.py config:=sitl_x500 label:=fake         (second terminal)

It runs the stand-in vehicle of dsrl_rescue/deploy/vehicle_sim.py in real time with the delay and the thrust map of the
YAML, and behaves like PX4's uXRCE-DDS client: odometry at 100 Hz, local position at 50 Hz, status at 5 Hz; stamps in the
agent's clock; an incoming stamp of 0 means "now"; a change between position and body-rate setpoints takes effect up to
0.5 s late; offboard mode is lost 1 s after the last offboard_control_mode
message, and then it lands. `--jumps 15:+6,22:-3` shifts the time-sync offset during the flight.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from ament_index_python.packages import get_package_share_directory
from px4_msgs.msg import VehicleLocalPosition, VehicleOdometry, VehicleStatus
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

from dsrl_rescue.deploy import frames as fr
from dsrl_rescue.deploy.settings import read_yaml
from dsrl_rescue.deploy.thrust import ThrustModel
from dsrl_rescue.deploy.vehicle_sim import FakeVehicle, VehicleConfig
from dsrl_rescue_bridge.px4_io import CMD_ARM, CMD_LAND, CMD_SET_MODE, TOPICS, qos, topic_name

LAG, OFFBOARD_LOSS = 0.05, 1.0


class FakePX4(Node):
    def __init__(self, p: dict, jumps: str, seed: int) -> None:
        super().__init__("fake_px4")
        self.thrust = ThrustModel(p.get("thrust_model", "linear"), hover_thrust=float(p.get("hover_thrust", 0.5)),
                                  k0=float(p.get("thrust_k0", 0)), k1=float(p.get("thrust_k1", 0)), k2=float(p.get("thrust_k2", 0)))
        self.veh = FakeVehicle(VehicleConfig(tau_rate_xy=LAG, command_delay=max(float(p.get("delay", 0.12)) - LAG, 0.0),
                                             thrust_accel_max=self.thrust.max_accel, seed=seed))
        self.boot = time.monotonic()
        self.offset_us = int(time.time() * 1e6) - 5_000_000
        self.jumps = sorted((float(a), float(b)) for a, b in (j.split(":") for j in jumps.split(",") if j))
        self.offboard_us, self.events, self.arrivals, self.mode = None, [], [], "position"
        pub = lambda k: self.create_publisher(TOPICS[k][1], topic_name(k), qos(1))
        self.pub_odom, self.pub_lpos, self.pub_status = pub("odometry"), pub("local_position"), pub("status")
        for k, f in (("offboard_control_mode", self._on_mode), ("rates_setpoint", self._on_rates),
                     ("trajectory_setpoint", self._on_position), ("vehicle_command", self._on_command)):
            self.create_subscription(TOPICS[k][1], topic_name(k), f, qos(5))
        self.next = {"odom": 0.0, "lpos": 0.0, "status": 0.0}
        self.create_timer(0.002, self._tick)

    def _now_us(self) -> int:
        return 5_000_000 + int((time.monotonic() - self.boot) * 1e6)

    def _note(self, text: str) -> None:
        self.events.append(f"{time.monotonic() - self.boot:.2f} s: {text}")
        self.get_logger().info(text)

    # ------------------------------------------------------------------ in
    def _on_mode(self, msg) -> None:
        now = self._now_us()
        self.mode = "rates" if msg.body_rate else "position"
        self.offboard_us = now if msg.timestamp == 0 else min(int(msg.timestamp) - self.offset_us, now)

    def _on_rates(self, msg) -> None:
        self.arrivals.append(time.monotonic())
        self.veh.apply(SimpleNamespace(requests=[], mode=self.mode, a_cmd=self.thrust.accel_from_thrust(-msg.thrust_body[2]),
                                       rates=fr.frd_to_flu(np.array([msg.roll, msg.pitch, msg.yaw], float))))

    def _on_position(self, msg) -> None:
        p = fr.ned_to_enu(np.asarray(msg.position, float))
        if np.isfinite(p).all():
            self.veh.apply(SimpleNamespace(requests=[], mode=self.mode, position=p, yaw=fr.yaw_enu_to_px4(float(msg.yaw))))

    def _on_command(self, msg) -> None:
        name = {CMD_SET_MODE: "offboard", CMD_ARM: "arm", CMD_LAND: "land"}.get(int(msg.command))
        if name:
            self.veh._pending.append((self.veh.t + self.veh.cfg.mode_delay, name))

    # ------------------------------------------------------------------ the vehicle in real time
    def _tick(self) -> None:
        veh, wall = self.veh, time.monotonic() - self.boot
        while veh.t + veh.cfg.dt_sim <= wall:
            veh.advance(veh.cfg.dt_sim)
        if veh.offboard and self.offboard_us is not None and self._now_us() >= self.offboard_us + OFFBOARD_LOSS * 1e6:
            veh.offboard, veh.nav, veh._land_z = False, "land", float(veh.p[2])
            self._note("offboard signal lost: landing")
        while self.jumps and wall >= self.jumps[0][0]:
            d = self.jumps.pop(0)[1]
            self.offset_us += int(d * 1e6)
            self._note(f"time-sync offset {d:+.2f} s")
        stamp = self._now_us() + self.offset_us
        x, omega, a = veh.estimate()
        due = [k for k, t in self.next.items() if wall >= t]
        if "odom" in due:
            m = VehicleOdometry()
            m.timestamp = m.timestamp_sample = stamp
            m.position, m.velocity = fr.enu_to_ned(x[0:3]).astype(np.float32), fr.enu_to_ned(x[3:6]).astype(np.float32)
            m.q, m.velocity_frame = fr.enu_flu_to_px4_quat(x[6:10]).astype(np.float32), VehicleOdometry.VELOCITY_FRAME_NED
            m.angular_velocity = fr.flu_to_frd(omega).astype(np.float32)
            self.pub_odom.publish(m)
        if "lpos" in due:
            m = VehicleLocalPosition()
            m.timestamp = stamp
            acc = np.zeros(3) if veh.on_ground else a * fr.rotation_matrix(x[6:10])[:, 2] - [0, 0, 9.81]
            m.ax, m.ay, m.az = (float(v) for v in fr.enu_to_ned(acc))
            self.pub_lpos.publish(m)
        if "status" in due:
            m = VehicleStatus()
            m.timestamp = stamp
            m.arming_state = VehicleStatus.ARMING_STATE_ARMED if veh.armed else VehicleStatus.ARMING_STATE_DISARMED
            m.nav_state = {"offboard": VehicleStatus.NAVIGATION_STATE_OFFBOARD, "land": VehicleStatus.NAVIGATION_STATE_AUTO_LAND}.get(
                veh.nav, VehicleStatus.NAVIGATION_STATE_AUTO_LOITER)
            m.pre_flight_checks_pass = True
            self.pub_status.publish(m)
        for k in due:
            self.next[k] += {"odom": 0.01, "lpos": 0.02, "status": 0.2}[k]


def main(args=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="sitl_x500", help="name in config/ or a path: delay and thrust map")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--jumps", default="", help="t:offset,... [s]")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(args)
    path = Path(a.config).expanduser()
    if not path.is_file():
        path = Path(get_package_share_directory("dsrl_rescue_bridge")) / "config" / f"{a.config}.yaml"
    rclpy.init()
    node = FakePX4(read_yaml(path), a.jumps, a.seed)
    ex = SingleThreadedExecutor(); ex.add_node(node)
    end, flown = time.monotonic() + a.duration, False
    try:
        while rclpy.ok() and time.monotonic() < end:
            ex.spin_once(timeout_sec=0.1)
            if flown and not node.veh.armed:                 # landed: keep talking a little longer, then end
                end, flown = min(end, time.monotonic() + 3.0), False
            flown |= node.veh.armed
    except KeyboardInterrupt:
        pass
    gap = 1e3 * np.diff(node.arrivals) if len(node.arrivals) > 2 else np.zeros(1)
    print(json.dumps({"rate_commands": len(node.arrivals), "gap_ms": {"median": round(float(np.median(gap)), 1), "p95": round(
        float(np.percentile(gap, 95)), 1), "max": round(float(gap.max()), 1)}, "events": node.events}))
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
