"""The ROS 2 node: PX4 messages in, flight logic and filter, PX4 setpoints out.

A thin shell around dsrl_rescue.deploy.flight.RescueFlight, which decides everything. One thread, no rclpy executor
(polled_loop.py). Its parameters are the settings of dsrl_rescue/deploy/settings.py; the files in config/ hold them per
vehicle.

Clock. Control steps follow PX4's clock (the odometry stamps), so they stay right in a simulation slower than real
time. Stamps pass through a guard that absorbs jumps of the DDS time sync.

Outgoing stamps are 0: PX4 then stamps on receipt, so its offboard check measures whether messages arrive and not how
well two clocks agree (a time-sync jump made PX4 drop offboard mode in five flights before this).

Moving obstacles from a tracker (`hazard_tracker: true`): std_msgs/Float64MultiArray on `hazard_topic`, data =
[t, x, y, vx, vy, radius, x, y, vx, vy, radius, ...]: t the time of the measurement on this computer's clock (Unix
seconds; 0: now), positions and velocities in PX4's local frame, x east, y north [m, m/s]. Publish at 10 Hz or faster,
an empty list of obstacles included.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import resource
import time

import dsrl_rescue
import numpy as np
import rclpy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleOdometry, VehicleRatesSetpoint, VehicleStatus
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from dsrl_rescue.deploy import frames as fr
from dsrl_rescue.deploy.flight import Phase, RescueFlight
from dsrl_rescue.deploy.runtime import make_runtime
from dsrl_rescue.deploy.settings import FlightConfig, RuntimeConfig, build, coerce, defaults, pin
from dsrl_rescue.deploy.stamp_guard import StampGuard
from dsrl_rescue.deploy.thrust import ThrustModel
from dsrl_rescue_bridge.polled_loop import PolledLoop
from dsrl_rescue_bridge.px4_io import CMD_ARM, CMD_LAND, CMD_SET_MODE, TOPICS, qos, topic_name, vehicle_command

NAN = float("nan")

class RescueNode(Node):
    def __init__(self) -> None:
        super().__init__("dsrl_rescue")
        log = self.get_logger()
        known = {**defaults(), **{f"topic_{k}": topic_name(k) for k in TOPICS}}
        anything = ParameterDescriptor(dynamic_typing=True)            # 1 for 1.0 is fine
        for name, value in known.items():
            self.declare_parameter(name, value, anything)
        self.p = p = {name: coerce(self.get_parameter(name).value, value, name) for name, value in known.items()}

        fr.self_check()
        self.thrust = ThrustModel(p["thrust_model"], hover_thrust=p["hover_thrust"], k0=p["thrust_k0"], k1=p["thrust_k1"],
                                  k2=p["thrust_k2"], thrust_min=p["thrust_min"], thrust_max=p["thrust_max"])
        self.runtime = make_runtime(build(RuntimeConfig, p), logger=log)      # compiles the filter: before any message
        d = self.runtime.describe()
        lo, hi = (self.thrust.thrust_from_accel(d[k][0]) for k in ("action_low", "action_high"))
        log.info(f"thrust map: {self.thrust.describe()}; commands {d['action_low'][0]:.1f}..{d['action_high'][0]:.1f} m/s^2 "
                 f"-> {lo[0]:.2f}..{hi[0]:.2f}")
        if lo[1] or hi[1]:
            log.warning("the thrust map saturates inside the controller's range: the vehicle cannot deliver every command")

        log_dir = ""
        if p["log_root"]:
            stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
            log_dir = str(Path(p["log_root"]).expanduser() / f"{stamp}-{p['label'] or 'flight'}")
        self.flight = RescueFlight(self.runtime, build(FlightConfig, {**p, "log_dir": log_dir}), logger=log,
                                   thrust_map=self.thrust.thrust_from_accel)
        if log_dir:
            (Path(log_dir) / "node_params.json").write_text(json.dumps({**p, "controller_code": str(Path(dsrl_rescue.__file__).parent)}, indent=2) + "\n")

        # --- state
        self.x: np.ndarray | None = None           # [p, v, q], x east, y north, z up, body z up
        self.omega = np.full(3, NAN)
        self.accel_ned: np.ndarray | None = None
        self.armed = self.offboard = self.landing = self.preflight_ok = False
        self.status_seen = self.failed = self.done = False
        self.odom_mono: float | None = None        # when the newest odometry arrived (monotonic clock)
        self.odom_period: float | None = None      # spacing of its stamps [s] (set by the loop)
        self.rtf = 1.0                             # simulation time / wall time
        self._stamp_s: float | None = None
        self._clock_offset = 0.0
        self._rtf_ref = (0.0, 0.0)
        self._stamp_guard = StampGuard()
        self._reset_counter: int | None = None
        self._last_step_t: float | None = None     # vehicle time of the last control step (None: not in POLICY)
        self._last_command = self._last_land = -1e9
        self._mode = ""                            # "position" or "rates"; with it goes every setpoint that is not None:
        self._traj: TrajectorySetpoint | None = None
        self._rates: np.ndarray | None = None      # roll, pitch, yaw rate [rad/s], normalized thrust; body z down
        self._cpu: tuple | None = None
        self.loop: PolledLoop | None = None

        # --- topics
        name = {k: p[f"topic_{k}"] for k in TOPICS}
        pub = lambda k: self.create_publisher(TOPICS[k][1], name[k], qos(1))
        self.pub_mode, self.pub_traj, self.pub_rates, self.pub_cmd = (pub(k) for k in (
            "offboard_control_mode", "trajectory_setpoint", "rates_setpoint", "vehicle_command"))
        for k, callback in (("odometry", self._on_odometry), ("local_position", self._on_local_position), ("status", self._on_status)):
            self.create_subscription(TOPICS[k][1], name[k], callback, qos(5))
        if p["hazard_tracker"]:
            self.create_subscription(Float64MultiArray, p["hazard_topic"], self._on_hazards, 1)
            log.info(f"moving obstacles from {p['hazard_topic']}")
        self.topic = name
        log.info(f"node: pid {os.getpid()}, {pin(p['bridge_cpu'])}; controller code from {Path(dsrl_rescue.__file__).parent}")
        log.info("PX4 topics: " + ", ".join(name.values()))
        log.info("ready: streaming setpoints, then requesting offboard mode and arming")

    # ------------------------------------------------------------------ clock
    def now_s(self) -> float:
        """The vehicle clock: the stamp of the newest odometry. If odometry stops it runs on wall time (scaled by the
        real-time factor), so that the time-outs after an abort still work."""
        if self._stamp_s is None:
            return time.monotonic()
        stale = time.monotonic() - self.odom_mono - self.p["odom_timeout"] / max(self.rtf, 0.02)
        return self._stamp_s + self._clock_offset + max(0.0, stale) * self.rtf

    def _continuous(self, stamp_us: int) -> int:
        """The stamp on a clock without the jumps of the DDS time sync."""
        mapped, jump = self._stamp_guard(stamp_us, time.monotonic())
        n = len(self._stamp_guard.jumps)
        if jump is not None and n <= 10:
            self.flight.add_event(self.now_s(), f"PX4's stamps jumped by {jump.raw_step_s:+.3f} s (DDS time sync): absorbed" + (
                "; not reported any more. Many in a second mean two PX4s on this ROS domain" if n == 10 else ""))
        return mapped

    # ------------------------------------------------------------------ messages in
    def _on_odometry(self, msg: VehicleOdometry) -> None:
        p, v, q = (np.asarray(a, dtype=np.float64) for a in (msg.position, msg.velocity, msg.q))
        if int(msg.velocity_frame) == int(VehicleOdometry.VELOCITY_FRAME_BODY_FRD):
            v = fr.rotation_matrix(q) @ v
        if not (np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(q).all()):
            return
        mono, before = time.monotonic(), self.now_s() if self._stamp_s is not None else None
        stamp = self._continuous(int(msg.timestamp)) * 1e-6
        self._stamp_s, self.odom_mono = stamp, mono
        if before is None:
            self._rtf_ref = (stamp, mono)
        else:
            if stamp + self._clock_offset < before:          # the clock ran on while odometry was missing: no step back
                self._clock_offset = before - stamp
            if mono - self._rtf_ref[1] > 1.0:
                if stamp > self._rtf_ref[0]:
                    self.rtf = float(np.clip((stamp - self._rtf_ref[0]) / (mono - self._rtf_ref[1]), 0.02, 5.0))
                self._rtf_ref = (stamp, mono)
        self.x = fr.odometry_to_state(p, v, q)
        w = np.asarray(msg.angular_velocity, dtype=np.float64)
        if np.isfinite(w).all():
            self.omega = fr.frd_to_flu(w)
        count = int(msg.reset_counter)
        if self._reset_counter not in (None, count) and self.flight.origin is not None:
            self.flight.add_event(self.now_s(), "the autopilot reset part of its state estimate after the take-off point was taken")
        self._reset_counter = count

    def _on_local_position(self, msg) -> None:
        a = np.array([msg.ax, msg.ay, msg.az], dtype=np.float64)
        if np.isfinite(a).all():
            self.accel_ned = a

    def _on_status(self, msg: VehicleStatus) -> None:
        self.armed = int(msg.arming_state) == int(VehicleStatus.ARMING_STATE_ARMED)
        self.offboard = int(msg.nav_state) == int(VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        self.landing = int(msg.nav_state) == int(VehicleStatus.NAVIGATION_STATE_AUTO_LAND)
        self.preflight_ok = bool(msg.pre_flight_checks_pass)
        self.status_seen = True

    def _on_hazards(self, msg: Float64MultiArray) -> None:
        if self.flight.origin is None:
            return
        data = np.asarray(msg.data, dtype=np.float64)
        if len(data) % 5 != 1 or not np.isfinite(data).all():
            self.get_logger().warning("hazard message ignored: data must be [t, x, y, vx, vy, radius, ...], finite",
                                      throttle_duration_sec=2.0)
            return
        h = data[1:].reshape(-1, 5).copy()
        h[:, 0:2] -= self.flight.origin[0:2]
        self.runtime.set_hazards(h, max(time.time() - data[0], 0.0) if data[0] > 0 else 0.0)

    def _measured_thrust(self) -> float | None:
        """Thrust acceleration along body z, from the estimator's acceleration."""
        if self.accel_ned is None:
            return None
        a = fr.ned_to_enu(self.accel_ned) + [0.0, 0.0, 9.81]
        return float(a @ fr.rotation_matrix(self.x[6:10])[:, 2])

    # ------------------------------------------------------------------ messages out
    def _position_setpoint(self, p: np.ndarray, yaw: float = 0.0) -> TrajectorySetpoint:
        msg = TrajectorySetpoint()
        msg.position = [float(a) for a in fr.enu_to_ned(p)]
        msg.velocity = msg.acceleration = [NAN] * 3
        msg.yaw, msg.yawspeed = fr.yaw_enu_to_px4(yaw), NAN
        return msg

    def _apply(self, cmd) -> None:
        self._mode = cmd.mode
        self._traj = None if cmd.position is None else self._position_setpoint(cmd.position, cmd.yaw)
        self._rates = None if cmd.rates is None else np.r_[fr.flu_to_frd(cmd.rates), self.thrust.thrust_from_accel(cmd.a_cmd)[0]]
        if cmd.rates is not None:
            self.publish_setpoint()                          # at once, not with the next stream tick
            self._last_command = time.monotonic()
        for r in cmd.requests:
            self.pub_cmd.publish({"offboard": lambda: vehicle_command(CMD_SET_MODE, param1=1.0, param2=6.0),
                                  "arm": lambda: vehicle_command(CMD_ARM, param1=1.0),
                                  "land": lambda: vehicle_command(CMD_LAND)}[r]())

    def publish_setpoint(self) -> None:
        if not self._mode:
            return
        if (self.failed or self.flight.phase in (Phase.LAND, Phase.DONE)) and self.status_seen and not self.offboard:
            return                                           # PX4 or the pilot flies: nothing to say
        mode = OffboardControlMode()
        mode.position, mode.body_rate = self._mode == "position", self._mode == "rates"
        self.pub_mode.publish(mode)
        if self._traj is not None:
            self.pub_traj.publish(self._traj)
        if self._rates is not None:
            msg = VehicleRatesSetpoint()
            msg.roll, msg.pitch, msg.yaw, thrust = (float(a) for a in self._rates)
            msg.thrust_body = [0.0, 0.0, -thrust]
            self.pub_rates.publish(msg)

    def stream_tick(self) -> None:
        """Offboard stream; quiet while control steps publish (PX4 holds the last command)."""
        if time.monotonic() - self._last_command >= 1.5 * self.runtime.dt:
            self.publish_setpoint()

    # ------------------------------------------------------------------ flight logic
    @property
    def in_policy(self) -> bool:
        return self.flight.phase is Phase.POLICY and not self.failed

    def _step(self) -> None:
        self.flight.update_status(armed=self.armed, offboard=self.offboard, preflight_ok=self.preflight_ok)
        self._apply(self.flight.step(self.now_s(), self.x, omega_meas=self.omega if np.isfinite(self.omega).all() else None,
                                     a_meas=self._measured_thrust()))
        if self.flight.phase is Phase.DONE:
            self.done = True

    def logic_tick(self) -> None:
        """Every phase except the controller phase, whose steps control_step makes."""
        self._watch_cpu()
        if self.failed:
            self._failsafe()
        elif self.x is not None and not self.in_policy:
            try:
                self._step()
            except Exception as exc:                         # never leave the vehicle in the air without a setpoint
                self.get_logger().error(f"flight logic error: {exc!r}: asking PX4 to land")
                self.failed = True
                try:
                    self.flight.end(self.now_s(), f"aborted: flight logic error {exc!r}")
                except Exception as exc2:
                    self.get_logger().error(f"could not write the flight summary: {exc2!r}")
                self._failsafe()

    def _failsafe(self) -> None:
        """The flight logic has failed: land in PX4's land mode, unless the pilot has taken over."""
        if not (self.armed and self.offboard):
            self.done = True
        elif time.monotonic() - self._last_land > 1.0:
            self._last_land = time.monotonic()
            if self.x is not None and self._mode == "rates":  # never leave a rate command standing
                self._mode, self._traj = "position", self._position_setpoint(self.x[0:3])
                self._rates = np.r_[0.0, 0.0, 0.0, self.thrust.thrust_from_accel(9.81)[0]]
            self.pub_cmd.publish(vehicle_command(CMD_LAND))

    def step_due(self) -> float | None:
        """Monotonic time at which the odometry stamps should reach the next control step (None: now)."""
        if self._last_step_t is None or self.odom_mono is None:
            return None
        left = self._last_step_t + self.runtime.dt - (self._stamp_s + self._clock_offset)
        if self.odom_period and left > 0.0:                  # it comes with the first odometry stamped at or after it
            left = math.ceil(left / self.odom_period - 1e-6) * self.odom_period
        return self.odom_mono + left / max(self.rtf, 0.02)

    def control_step(self, before_step) -> bool:
        """In the controller phase: one step if the vehicle clock has reached it. True if it stepped (or aborted)."""
        if not self.in_policy:
            self._last_step_t = None
            return False
        dt, now = self.runtime.dt, self.now_s()
        if self._last_step_t is None:                        # first step right after the hand-over
            self._last_step_t = now - dt
        age, limit = time.monotonic() - self.odom_mono, self.p["odom_timeout"] / max(self.rtf, 0.02)
        if age > limit:
            self._apply(self.flight.abort(now, self.x, f"odometry {1e3 * age:.0f} ms old"))
            return True
        due = self._last_step_t + dt
        if now < due:
            return False
        # Advance by exactly dt, so that arrival times give jitter and not drift; after a stall start again from now.
        self._last_step_t = now if now - due > dt else due
        before_step()                                        # the other subscriptions: status, measured thrust, hazards
        try:
            self._step()
        except Exception as exc:
            self.get_logger().error(f"control step failed: {exc!r}")
            self._apply(self.flight.abort(self.now_s(), self.x, f"exception {exc!r}"))
        return True

    # ------------------------------------------------------------------ health
    def health_tick(self) -> None:
        if self.x is None:
            self.get_logger().warning(f"no odometry on {self.topic['odometry']}: is PX4 running and the DDS agent connected?")
        elif not self.status_seen:
            self.get_logger().warning(f"no vehicle status on {self.topic['status']}: px4_msgs must come from the PX4 release "
                                      "on the vehicle ('ros2 topic list' shows PX4's names)")
        elif self.accel_ned is None:
            self.get_logger().warning(f"nothing on {self.topic['local_position']}: no measured thrust before the hand-over")

    def _watch_cpu(self) -> None:
        """CPU use of this process and of the controller over the controller phase, into the flight record."""
        use = resource.getrusage(resource.RUSAGE_SELF)
        now = (time.monotonic(), use.ru_utime + use.ru_stime, getattr(self.runtime, "cpu_s", None))
        if self.in_policy and self._cpu is None:
            self._cpu = now
        elif not self.in_policy and isinstance(self._cpu, tuple) and self._cpu:
            span, text = now[0] - self._cpu[0], ""
            if span > 1.0:
                text = f"CPU in the controller phase: node {100 * (now[1] - self._cpu[1]) / span:.0f} % of a core"
                if now[2] is not None and self._cpu[2] is not None:
                    text += f", controller process {100 * (now[2] - self._cpu[2]) / span:.0f} %"
                if self.loop is not None:
                    text += f"; {self.loop.summary()}"
                self.flight.add_event(self.now_s(), text, warn=False)
            self._cpu = ()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = RescueNode()
        node.loop = PolledLoop(node)
        node.loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.flight.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
