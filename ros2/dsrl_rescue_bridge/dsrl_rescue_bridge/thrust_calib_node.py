"""Measure the thrust map of an airframe: short thrust pulses at level attitude, then a quadratic fit.

    ros2 launch dsrl_rescue_bridge thrust_calib.launch.py altitude:=15.0 output:=/tmp/thrust.yaml

Climbs, then for each level applies the thrust with zero body rates for a moment and reads the vertical acceleration;
between pulses PX4 holds the position. Copy the four printed lines into the vehicle's YAML. Needs an empty space with
15 m of height above it. On a vehicle prefer the hover throttle from a flight log (thrust_model: linear).

PX4 changes between position and body-rate setpoints up to 0.5 s late. A pulse is therefore timed from the moment PX4
reports the change, and after it the node sends about hover thrust (`hover`) until PX4 holds the position again.
"""
from __future__ import annotations

import math
import time

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleRatesSetpoint, VehicleStatus
import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node

from dsrl_rescue.deploy import frames as fr
from dsrl_rescue.deploy.flight import tilt_deg
from dsrl_rescue.deploy.settings import coerce
from dsrl_rescue.deploy.thrust import fit_quadratic
from dsrl_rescue_bridge.px4_io import CMD_ARM, CMD_LAND, CMD_SET_MODE, TOPICS, qos, topic_name, vehicle_command

NAN = float("nan")
PARAMS = {"levels": "0.40,0.50,0.60,0.70,0.80,0.90", "altitude": 15.0, "pulse": 0.40, "skip": 0.15, "settle": 6.0, "hover": 0.6,
          "climb_timeout": 60.0, "output": ""}


class ThrustCalib(Node):
    def __init__(self) -> None:
        super().__init__("dsrl_thrust_calib")
        for k, v in PARAMS.items():
            self.declare_parameter(k, v, ParameterDescriptor(dynamic_typing=True))
        self.p = {k: coerce(self.get_parameter(k).value, v, k) for k, v in PARAMS.items()}
        self.levels = [float(v) for v in self.p["levels"].split(",")]
        pub = lambda k: self.create_publisher(TOPICS[k][1], topic_name(k), qos(1))
        self.pub_mode, self.pub_traj, self.pub_rates, self.pub_cmd = (pub(k) for k in (
            "offboard_control_mode", "trajectory_setpoint", "rates_setpoint", "vehicle_command"))
        for k, f in (("odometry", self._on_odometry), ("local_position", self._on_local_position), ("status", self._on_status),
                     ("control_mode", self._on_control_mode)):
            self.create_subscription(TOPICS[k][1], topic_name(k), f, qos(5))
        self.x, self.accel, self.armed, self.offboard, self.ready = None, NAN, False, False, False
        self.stage, self.t0, self.hold, self.t_note, self.t_cmd = "boot", time.monotonic(), None, 0.0, 0.0
        self.i, self.samples, self.results, self.done = 0, [], [], False
        self.rates_on, self.t_on = False, None               # PX4 follows body rates; since when, in this pulse
        self.create_timer(0.02, self._tick)

    # ------------------------------------------------------------------ PX4
    def _on_odometry(self, msg) -> None:
        a = [np.asarray(v, dtype=np.float64) for v in (msg.position, msg.velocity, msg.q)]
        if all(np.isfinite(v).all() for v in a):
            self.x = fr.odometry_to_state(*a)

    def _on_local_position(self, msg) -> None:
        self.accel = 9.81 - float(msg.az)                    # thrust acceleration at level attitude
        if self.stage == "pulse" and self.t_on and time.monotonic() - self.t_on > self.p["skip"] and math.isfinite(self.accel):
            self.samples.append(self.accel)

    def _on_status(self, msg) -> None:
        self.armed = int(msg.arming_state) == int(VehicleStatus.ARMING_STATE_ARMED)
        self.offboard = int(msg.nav_state) == int(VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        self.ready = bool(msg.pre_flight_checks_pass)

    def _on_control_mode(self, msg) -> None:
        self.rates_on = bool(msg.flag_control_rates_enabled) and not bool(msg.flag_control_attitude_enabled)
        if self.stage == "pulse" and self.rates_on and self.t_on is None:
            self.t_on = time.monotonic()

    def _send(self, thrust: float | None = None) -> None:
        mode = OffboardControlMode()
        mode.position, mode.body_rate = thrust is None, thrust is not None
        self.pub_mode.publish(mode)
        if thrust is None and self.rates_on:                 # PX4 still follows the last rates and thrust: make them a hover
            sp = VehicleRatesSetpoint()
            sp.thrust_body = [0.0, 0.0, -self.p["hover"]]
            self.pub_rates.publish(sp)
        if thrust is None:
            sp = TrajectorySetpoint()
            sp.position = [float(v) for v in fr.enu_to_ned(self.hold)]
            sp.velocity = sp.acceleration = [NAN] * 3
            sp.yaw, sp.yawspeed = fr.yaw_enu_to_px4(0.0), NAN
            self.pub_traj.publish(sp)
        else:
            sp = VehicleRatesSetpoint()
            sp.thrust_body = [0.0, 0.0, -float(thrust)]
            self.pub_rates.publish(sp)

    # ------------------------------------------------------------------ the procedure
    def _to(self, stage: str) -> None:
        self.get_logger().info(f"{self.stage} -> {stage}")
        self.stage, self.t0 = stage, time.monotonic()

    def _tick(self) -> None:
        now, log = time.monotonic(), self.get_logger()
        t = now - self.t0
        if self.x is None:
            if t > 5.0 and now - self.t_note > 5.0:
                self.t_note = now; log.warning(f"no odometry on {topic_name('odometry')}")
            return
        if self.stage == "boot":
            if self.hold is None:
                self.hold = self.x[0:3] + [0, 0, self.p["altitude"]]
            self._send()
            if t > 2.0:
                self._to("arm")
        elif self.stage == "arm":
            self._send()
            if self.armed and self.offboard:
                self._to("climb")
            elif tilt_deg(self.x[6:10]) > 30.0:
                if now - self.t_note > 5.0:
                    self.t_note = now; log.error("not arming: the vehicle is not upright")
            elif now - self.t_cmd > 1.0:
                self.t_cmd = now
                if not self.offboard:
                    self.pub_cmd.publish(vehicle_command(CMD_SET_MODE, param1=1.0, param2=6.0))
                elif self.ready:
                    self.pub_cmd.publish(vehicle_command(CMD_ARM, param1=1.0))
        elif self.stage in ("climb", "settle", "pulse") and not (self.armed and self.offboard):
            log.error("offboard mode or arming lost: stopping")
            self.done = True
        elif self.stage == "climb":
            self._send()
            if abs(self.x[2] - self.hold[2]) < 0.7 and abs(self.x[5]) < 0.5:
                self._to("settle")
            elif t > self.p["climb_timeout"]:
                log.error(f"still {self.hold[2] - self.x[2]:.1f} m below the target: landing (is MPC_THR_HOVER right?)")
                self._to("land")
        elif self.stage == "settle":
            self._send()
            if t > self.p["settle"]:
                if self.i == len(self.levels):
                    self._finish(); self._to("land")
                else:
                    self.samples, self.t_on = [], None; self._to("pulse")
        elif self.stage == "pulse":
            self._send(self.levels[self.i])
            if t > 2.0 and self.t_on is None:
                log.error("PX4 does not change to body-rate control: landing"); self._to("land")
            elif self.t_on and now - self.t_on > self.p["pulse"]:
                a = float(np.median(self.samples)) if self.samples else NAN
                log.info(f"thrust {self.levels[self.i]:.2f} -> {a:.2f} m/s^2 ({len(self.samples)} samples)")
                self.results.append((self.levels[self.i], a)); self.i += 1
                self._to("settle")
        elif self.stage == "land":
            if self.offboard and now - self.t_cmd > 1.0:
                self.t_cmd = now
                self.pub_cmd.publish(vehicle_command(CMD_LAND))
            self.done = not self.armed

    def _finish(self) -> None:
        ok = np.array([r for r in self.results if math.isfinite(r[1])]).reshape(-1, 2)
        if len(ok) < 3:
            self.get_logger().error("too few valid pulses for a fit")
            return
        f = fit_quadratic(ok[:, 0], ok[:, 1])
        rms = float(np.sqrt(np.mean([(f.accel_from_thrust(a) - b) ** 2 for a, b in ok])))
        text = (f'thrust_model: "quadratic"\nthrust_k2: {f.k2:.6f}\nthrust_k1: {f.k1:.6f}\nthrust_k0: {f.k0:.6f}\n')
        self.get_logger().info(f"fit error {rms:.2f} m/s^2, hover at {f.thrust_from_accel(9.81)[0]:.3f}, at most "
                               f"{f.max_accel:.1f} m/s^2. For the YAML:\n{text}")
        if self.p["output"]:
            with open(self.p["output"], "w", encoding="utf-8") as g:
                g.write(text)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ThrustCalib()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
