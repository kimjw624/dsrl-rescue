"""Flight logic: take off, hand over to the filter, fly to the target, hover, land.

    BOOT -> ARM -> TAKEOFF -> GOTO_START -> SWITCH -> POLICY -> HOLD (hover) -> LAND -> DONE

* Up to GOTO_START the autopilot's position control flies: up to `flight_height` above the take-off point, yaw 0 (body
  x east). It holds there until position, speed and tilt have been inside their gates for `settle_time` and the filter
  can certify a plan from the state.
* SWITCH: PX4 changes from position to body-rate setpoints only when it next publishes its control mode, twice a second.
  Until then it goes on with the last setpoint of the OLD kind. So around both changes (here and at the start of HOLD)
  the logic sends setpoints of both kinds, for the same hover. The controller starts when its commands have an effect,
  and no body-rate command stays active after an abort.
* POLICY: the controller commands body rates and collective thrust every control step.
* It ends at the target (slower than `arrive_speed`), after `policy_timeout`, or by an abort: contact, tilt, speed,
  height, a non-finite state or command, stale odometry, an exception. Each time the autopilot's position control takes
  over where the vehicle is, and after a short hover its land mode lands. Losing offboard mode or arming (the pilot
  took over) ends the flight logic at once.

Plain Python: no ROS, no PX4 types. The caller feeds the state in the autopilot's local frame, z up (x east, y north),
and executes the returned `Command`. The task frame is that frame moved to the take-off point.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from enum import Enum, auto
import json
import math
from pathlib import Path

import numpy as np

from dsrl_rescue.deploy.rate_response import fit_rate_response
from dsrl_rescue.deploy.runtime import N_HAZARD_SLOTS, ControlOutput
from dsrl_rescue.deploy.settings import FlightConfig
from dsrl_rescue.filter import MODES
from dsrl_rescue.nominal import velocity_command


class Phase(Enum):
    BOOT = auto()
    ARM = auto()
    TAKEOFF = auto()
    GOTO_START = auto()
    SWITCH = auto()
    POLICY = auto()
    HOLD = auto()
    LAND = auto()
    DONE = auto()


@dataclass
class Command:
    """What the caller must send to the autopilot now: the mode and every setpoint that is not None."""
    mode: str = "position"                         # "position" or "rates"
    position: np.ndarray | None = None             # local frame [m]
    yaw: float = 0.0                               # about z up, 0 = body x along local x
    rates: np.ndarray | None = None                # body rates, body frame z up [rad/s]
    a_cmd: float = 0.0                             # with rates: thrust acceleration along body z [m/s^2]
    requests: list = field(default_factory=list)   # any of "offboard", "arm", "land"


SWITCH_TIME = 0.6                                  # [s] longer than PX4 takes to change the kind of setpoint (0.5)

STATE_COLUMNS = ["px", "py", "pz", "vx", "vy", "vz", "qw", "qx", "qy", "qz"]
CONTROL_COLUMNS = (["a_cmd", "wx", "wy", "wz", "a_task", "wx_task", "wy_task", "wz_task", "wx_meas", "wy_meas", "wz_meas",
                    "a_meas", "thrust_norm", "saturated", "mode", "lam", "variant", "n_cert", "end", "covered_s",
                    "tree_gap", "hazard_gap", "known", "dhat_x", "dhat_y", "dhat_z", "decide_ms", "latency_ms"]
                   + [f"hz{i}_{k}" for i in range(N_HAZARD_SLOTS) for k in ("x", "y", "r")])
CSV_COLUMNS = ["t_flight", "phase", "t_policy"] + STATE_COLUMNS + CONTROL_COLUMNS


def tilt_deg(q: np.ndarray) -> float:
    """Angle between body z and world z for q = (w, x, y, z)."""
    cz = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]) / max(float(np.dot(q, q)), 1e-12)
    return math.degrees(math.acos(min(1.0, max(-1.0, cz))))


def stats(values) -> dict:
    a = np.asarray(values, float)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


class RescueFlight:
    def __init__(self, runtime, cfg: FlightConfig, *, logger=None, thrust_map=None) -> None:
        """runtime: RescueRuntime or RuntimeProcess. thrust_map(a) -> (normalized thrust, saturated): only recorded."""
        self.rt, self.cfg, self._log, self._thrust_map = runtime, cfg, logger, thrust_map
        runtime.reset()
        self.phase = Phase.BOOT
        self.origin: np.ndarray | None = None         # take-off point in the local frame = origin of the task frame
        self.start = np.asarray(runtime.start_state[0:3], float)
        self.armed = self.offboard = False
        self.preflight_ok = True
        self.landing: bool | None = None              # the autopilot is in its land mode, if the caller knows
        self.outcome, self.stats, self.summary, self.events = "", {}, {}, []
        self._t_first: float | None = None
        self._t_phase = self._t0 = 0.0
        self._t_request = self._t_note = -1e9
        self._t_obs = self._t_gate = self._t_land = None
        self._t_end = 0.0
        self._ground: list[tuple[float, np.ndarray]] = []
        self._hold_at: np.ndarray | None = None
        self._hold_time = cfg.recover_time
        self._handover: dict = {}
        self._rec: list[dict] = []
        self._file = self._csv = None
        if not runtime.clearance(np.r_[self.start, np.zeros(7)]) > 0.0:
            raise ValueError("a tree covers the start point")
        if cfg.log_dir:
            Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
            self._file = open(Path(cfg.log_dir) / "flight.csv", "w", newline="", encoding="utf-8")
            self._csv = csv.writer(self._file)
            self._csv.writerow(CSV_COLUMNS)

    # ------------------------------------------------------------------ helpers
    def _info(self, msg: str) -> None:
        (self._log.info if self._log is not None else print)(msg)

    def _warn(self, msg: str) -> None:
        self._log.warning(msg) if self._log is not None else print("WARNING: " + msg)

    def _set_phase(self, phase: Phase, now: float) -> None:
        if phase is not self.phase:
            self._info(f"phase: {self.phase.name} -> {phase.name}")
            self.phase, self._t_phase = phase, now

    def to_task(self, x_local: np.ndarray) -> np.ndarray:
        x = np.array(x_local, float)
        x[0:3] -= self.origin
        return x

    def update_status(self, *, armed: bool, offboard: bool, preflight_ok: bool = True, landing: bool | None = None) -> None:
        self.armed, self.offboard, self.preflight_ok, self.landing = bool(armed), bool(offboard), bool(preflight_ok), landing

    def add_event(self, now: float, text: str, warn: bool = True) -> None:
        """Record something the caller noticed (an estimator reset, say); it goes into the summary."""
        self.events.append({"t_flight": None if self._t_first is None else float(now - self._t_first),
                            "phase": self.phase.name, "event": text})
        (self._warn if warn else self._info)(f"{text} (phase {self.phase.name})")

    def _every(self, now: float, period: float) -> bool:
        if now - self._t_note < period:
            return False
        self._t_note = now
        return True

    def _hold(self, p_local: np.ndarray, *requests: str) -> Command:
        return Command(position=np.asarray(p_local, float)[0:3].copy(), requests=list(requests))

    def _hover_both(self, mode: str, x_local: np.ndarray, p_local: np.ndarray) -> Command:
        """Hover at p_local, as a position setpoint and as body rates with thrust (brakes with at most 12 deg of tilt)."""
        m, u = self.rt.m, np.array([9.81, 0.0, 0.0, 0.0])
        x, d = self.to_task(x_local), np.asarray(self.rt.d_hat, float)
        if np.isfinite(x).all() and np.isfinite(d).all():
            to_go = np.clip(np.asarray(p_local, float)[0:3] - self.origin - x[0:3], -1.0, 1.0)
            u = velocity_command(m, x, to_go, 1.5, 4.0, 1.0, 12.0, d)
        cmd = self._hold(p_local if np.isfinite(p_local).all() else self.origin + self.start)
        cmd.mode, cmd.a_cmd, cmd.rates = mode, float(u[0]), u[1:4].copy()
        return cmd

    # ------------------------------------------------------------------ one step
    def step(self, now: float, x_local: np.ndarray, *, omega_meas: np.ndarray | None = None,
             a_meas: float | None = None) -> Command:
        """Advance the flight. now: the vehicle clock [s]; x_local = [p, v, q]; omega_meas: body rates; a_meas: thrust
        acceleration along body z, both measured (None: not available)."""
        x = np.asarray(x_local, float)
        if self._t_first is None:
            self._t_first = self._t_phase = now
        if (self.phase in (Phase.TAKEOFF, Phase.GOTO_START, Phase.SWITCH) and a_meas is not None and np.isfinite(a_meas)
                and np.all(np.isfinite(x))):                         # keep the observer warm for the hand-over
            if self._t_obs is None:
                self.rt.reset_observer(self.to_task(x))
            else:
                self.rt.observe(self.to_task(x), float(a_meas), now - self._t_obs)
            self._t_obs = now
        if self.phase is Phase.POLICY:
            return self._policy(now, x, omega_meas, a_meas)
        phase = self.phase
        cmd = {Phase.BOOT: self._boot, Phase.ARM: self._arm, Phase.TAKEOFF: self._takeoff, Phase.GOTO_START: self._goto_start, Phase.SWITCH: self._switch,
               Phase.HOLD: self._holding, Phase.LAND: self._land, Phase.DONE: self._done}[phase](now, x)
        if self.origin is not None:
            self._row(now, phase, self.to_task(x))
        return cmd

    # ------------------------------------------------------------------ before the hand-over
    def _boot(self, now: float, x: np.ndarray) -> Command:
        c = self.cfg
        self._ground = [] if self.armed else [s for s in self._ground if now - s[0] <= c.boot_time] + [(now, x[0:3].copy())]
        p = np.array([s[1] for s in self._ground]).reshape(-1, 3)
        full = len(p) >= 10 and now - self._ground[0][0] >= 0.9 * c.boot_time
        spread = float(np.ptp(p, axis=0).max()) if len(p) else float("inf")
        if now - self._t_phase >= c.boot_time and full and spread <= c.ground_spread_tol:
            self.origin = np.median(p, axis=0)
            self._info(f"take-off point {np.round(self.origin, 3).tolist()} m in the autopilot's local frame (east, north, up)")
            self._set_phase(Phase.ARM, now)
        elif now - self._t_phase >= c.boot_time + 5.0 and self._every(now, 5.0):
            self._warn(f"waiting for the vehicle to stand still and disarmed (position spread {spread:.2f} m over "
                       f"{c.boot_time:g} s, armed {self.armed})")
        return self._hold(x)

    def _arm(self, now: float, x: np.ndarray) -> Command:
        cmd = self._hold(self.origin + self.start)                   # must be streaming before the mode switch
        tilt = tilt_deg(x[6:10])
        if tilt > self.cfg.max_prearm_tilt_deg:
            if self._every(now, 5.0):
                self._warn(f"not arming: the vehicle is tilted {tilt:.0f} deg")
            return cmd
        if self.armed and self.offboard:
            self._set_phase(Phase.TAKEOFF, now)
        elif now - self._t_request >= 1.0 and (not self.offboard or self.preflight_ok):
            self._t_request = now                                    # offboard first: the pre-flight check is per mode
            cmd.requests.append("arm" if self.offboard else "offboard")
        elif now - self._t_phase > 10.0 and self._every(now, 5.0):
            self._warn(f"still waiting after {now - self._t_phase:.0f} s: offboard {self.offboard}, armed {self.armed}, "
                       f"pre-flight checks {'pass' if self.preflight_ok else 'FAIL'}")
        return cmd

    def _lost_offboard(self, now: float) -> bool:
        if self.armed and self.offboard:
            return False
        self._finish(now, "aborted: lost arming or offboard mode", Phase.DONE)
        return True

    def _takeoff(self, now: float, x: np.ndarray) -> Command:
        p = self.origin + self.start
        if self._lost_offboard(now):
            return self._hold(p)
        if float(np.linalg.norm(x[0:3] - p)) < self.cfg.takeoff_tol:
            self._set_phase(Phase.GOTO_START, now)
        elif now - self._t_phase > self.cfg.start_timeout:
            self._hold_at = p
            self._finish(now, f"aborted before the hand-over: {x[2] - self.origin[2]:.1f} m high after {self.cfg.start_timeout:g} s", Phase.LAND)
        return self._hold(p)

    def _goto_start(self, now: float, x: np.ndarray) -> Command:
        c, p = self.cfg, self.origin + self.start
        cmd = self._hold(p)
        if self._lost_offboard(now):
            return cmd
        err, speed, tilt = float(np.linalg.norm(x[0:3] - p)), float(np.linalg.norm(x[3:6])), tilt_deg(x[6:10])
        note = (f"position {err:.2f}/{c.start_pos_tol:.2f} m, speed {speed:.2f}/{c.start_speed_tol:.2f} m/s, tilt "
                f"{tilt:.1f}/{c.start_tilt_tol_deg:.1f} deg")
        inside = err < c.start_pos_tol and speed < c.start_speed_tol and tilt < c.start_tilt_tol_deg
        self._t_gate = (now if self._t_gate is None else self._t_gate) if inside else None
        if inside and now - self._t_gate >= c.settle_time:
            xt = self.to_task(x)
            ok, why = self.rt.ready(xt)
            if ok:
                if self._t_obs is None:
                    self.rt.reset_observer(xt)
                self._handover = {"position_error_m": err, "speed_m_s": speed, "tilt_deg": tilt, "d_hat": list(self.rt.d_hat)}
                self._info(f"hand-over: {note}; estimated push {np.round(self.rt.d_hat, 2).tolist()} m/s^2")
                self._set_phase(Phase.SWITCH, now)
                return self._hover_both("rates", x, p)
            note = why
            if self._every(now, 2.0):
                self._warn(f"not handing over: {why}")
        if now - self._t_phase > c.start_timeout:
            self._hold_at = p
            self._finish(now, f"aborted before the hand-over: {note}", Phase.LAND)
        return cmd

    def _switch(self, now: float, x: np.ndarray) -> Command:
        if not self._lost_offboard(now) and now - self._t_phase >= SWITCH_TIME:
            self._t0 = now
            self._set_phase(Phase.POLICY, now)
        return self._hover_both("rates", x, self.origin + self.start)

    # ------------------------------------------------------------------ the controller phase
    def _policy(self, now: float, x_local: np.ndarray, omega_meas, a_meas) -> Command:
        c, t = self.cfg, now - self._t0
        if self._lost_offboard(now):
            return self._hold(x_local)
        x = self.to_task(x_local)
        if not np.all(np.isfinite(x)):
            return self.abort(now, x_local, "non-finite state")
        out = self.rt.act(x, t)
        if not np.all(np.isfinite(out.u)):
            return self.abort(now, x_local, "non-finite command")
        i, speed, tilt = out.info, float(np.linalg.norm(x[3:6])), tilt_deg(x[6:10])
        thrust = self._thrust_map(float(out.u[0])) if self._thrust_map is not None else (math.nan, False)
        omega = np.full(3, np.nan) if omega_meas is None else np.asarray(omega_meas, float)
        a_meas = math.nan if a_meas is None else float(a_meas)
        self._row(now, Phase.POLICY, x, t, out, omega, a_meas, thrust)
        self._rec.append({"t": t, "p": x[0:3].copy(), "speed": speed, "tilt": tilt, "u": out.u, "u_task": out.u_task,
                          "omega": omega, "a_meas": a_meas, "saturated": bool(thrust[1]), "latency": 1e3 * out.latency_s,
                          "compute": i.get("compute_ms", 1e3 * out.latency_s), **{k: i[k] for k in (
                              "mode", "lam", "tree_gap", "hazard_gap", "decide_ms", "d_hat", "covered_s")}})
        for gap, what in ((i["tree_gap"], "tree"), (i["hazard_gap"], "moving obstacle")):
            if c.contact_abort and gap < 0.0:
                return self.abort(now, x_local, f"contact with a {what} ({gap:+.2f} m)")
        for bad, why in ((tilt > c.tilt_abort_deg, f"tilt {tilt:.0f} deg"), (speed > c.max_speed, f"speed {speed:.2f} m/s"),
                         (out.height < c.min_height, f"height {out.height:.2f} m")):
            if bad:
                return self.abort(now, x_local, why)
        r = self.rt.cfg.goal_radius
        if i["to_target"] < r and speed < c.arrive_speed:
            self._end_here(now, x_local, f"target reached: inside {r:g} m after {self.rt.goal_entered_t:.2f} s, slower than "
                                         f"{c.arrive_speed:g} m/s after {t:.2f} s", c.end_hold_time)
        elif t + 0.5 * self.rt.dt >= c.policy_timeout:
            self._end_here(now, x_local, f"time-out after {t:.1f} s, {i['to_target']:.2f} m from the target", c.end_hold_time)
        return Command(mode="rates", rates=np.asarray(out.u[1:4], float), a_cmd=float(out.u[0]))

    def _end_here(self, now: float, x_local: np.ndarray, outcome: str, hold_time: float) -> None:
        p = np.asarray(x_local, float)[0:3]
        self._hold_at, self._hold_time = p.copy() if np.isfinite(p).all() else self.origin + self.start, max(float(hold_time), 2 * SWITCH_TIME)
        self._finish(now, outcome, Phase.HOLD)

    def abort(self, now: float, x_local: np.ndarray, reason: str) -> Command:
        """Back to the autopilot's position hold where the vehicle is, then land (also for the caller)."""
        if self.phase is Phase.POLICY:
            self._end_here(now, x_local, f"aborted: {reason}", self.cfg.recover_time)
            return self._hover_both("position", x_local, self._hold_at)
        return self._hold(self._hold_at if self._hold_at is not None else x_local)

    def end(self, now: float, outcome: str) -> None:
        """For the caller: the flight is over for a reason outside this logic. Writes the records, commands nothing."""
        if self.phase is not Phase.DONE:
            self._finish(now, outcome, Phase.DONE)

    # ------------------------------------------------------------------ after it
    def _holding(self, now: float, x: np.ndarray) -> Command:
        if not self.offboard:                                        # the pilot (or a failsafe) has taken over
            self._set_phase(Phase.DONE, now); self._write_summary(now)
        elif now - self._t_phase > self._hold_time:
            self._set_phase(Phase.LAND, now)
        return self._hover_both("position", x, self._hold_at) if now - self._t_phase < SWITCH_TIME else self._hold(self._hold_at)

    def _land(self, now: float, x: np.ndarray) -> Command:
        cmd = self._hold(self._hold_at if self._hold_at is not None else x)
        waiting = self.offboard if self.landing is None else not self.landing     # repeat until it is in its land mode
        if self._t_land is None or (waiting and self.offboard and self.armed and now - self._t_land > 1.0):
            self._t_land = now
            cmd.requests.append("land")
        if not self.armed:
            self._set_phase(Phase.DONE, now)
            self._write_summary(now)
        return cmd

    def _done(self, now: float, x: np.ndarray) -> Command:
        return self._hold(x)

    # ------------------------------------------------------------------ records
    def _finish(self, now: float, outcome: str, next_phase: Phase) -> None:
        if not self.outcome:
            self.outcome = outcome
            self._t_end = now
            (self._warn if outcome.startswith(("aborted", "time-out")) else self._info)(f"controller phase ended: {outcome}")
        self._set_phase(next_phase, now)
        if next_phase is Phase.DONE:
            self._write_summary(now)

    def _controller_stats(self) -> dict:
        """Takes up to a second on a small computer: only called when nothing has to be commanded any more."""
        n = len(self._rec)
        s: dict = {"steps": n, "duration_s": float(self._t_end - self._t0) if n else 0.0, "handover": self._handover}
        if not n:
            return s
        r = {k: [e[k] for e in self._rec] for k in self._rec[0]}
        u, mode, dh = np.array(r["u"]), np.array(r["mode"]), np.array(r["d_hat"])
        s.update({
            "expected_steps": int(round((self._t_end - self._t0) / self.rt.dt)) + 1, "target_reached_s": self.rt.goal_entered_t,
            "min_tree_gap_m": float(min(r["tree_gap"])), "min_hazard_gap_m": float(min(r["hazard_gap"])),
            "modes": {k: float(np.mean(mode == k)) for k in MODES}, "lam_mean": float(np.mean(r["lam"])),
            "lam_changes_per_s": float(np.abs(np.diff(r["lam"])).sum() / max(s["duration_s"], 1e-6)),
            "intervened": float(np.mean(np.abs(u - np.array(r["u_task"])).max(1) > 1e-6)),
            "max_tilt_deg": float(max(r["tilt"])), "max_speed_m_s": float(max(r["speed"])),
            "min_height_m": float(np.array(r["p"])[:, 2].min()), "thrust_range_m_s2": [float(u[:, 0].min()), float(u[:, 0].max())],
            "max_rate_rad_s": float(np.abs(u[:, 1:]).max()), "saturated_steps": int(np.sum(r["saturated"])),
            "d_hat_end": dh[-1].tolist(), "d_hat_max": float(np.linalg.norm(dh, axis=1).max()),
            "control_period_ms": 1e3 * float(self.rt.dt), "decide_ms": stats(r["decide_ms"]), "compute_ms": stats(r["compute"]),
            "latency_ms": stats(r["latency"])})
        e = np.array(r["omega"]) - u[:, 1:]
        if np.isfinite(e).all(1).any():
            s["rate_error_rms_rad_s"] = np.sqrt(np.nanmean(e ** 2, axis=0)).tolist()
        ea = np.array(r["a_meas"]) - u[:, 0]
        if np.isfinite(ea).any():
            s["thrust_error_m_s2"] = {"mean": float(np.nanmean(ea)), "rms": float(np.sqrt(np.nanmean(ea ** 2)))}
        try:
            s["rate_response"] = fit_rate_response(np.array(r["t"]), u[:, 1:], np.array(r["omega"]))
        except Exception as exc:
            self._warn(f"rate-response fit failed: {exc!r}")
        md, reached = s["modes"], s["target_reached_s"]
        gap = lambda v: f"{v:+.2f} m" if v < 100.0 else "none there"
        self._info(f"  {n} control steps in {s['duration_s']:.2f} s (expected {s['expected_steps']}); target "
                   + (f"reached after {reached:.2f} s" if reached is not None else "not reached")
                   + f"; smallest distance beyond the drone's circle: tree {gap(s['min_tree_gap_m'])}, moving obstacle {gap(s['min_hazard_gap_m'])}")
        self._info(f"  certificate: fresh {100 * md['fresh']:.0f} %, tracking the stored plan {100 * md['committed']:.0f} %, "
                   f"lost {100 * md['lost']:.0f} % of the steps; task share {s['lam_mean']:.2f}, filter active {100 * s['intervened']:.0f} %")
        self._info(f"  step: decision {s['decide_ms']['median']:.2f} ms median, {s['decide_ms']['max']:.2f} max; whole step "
                   f"{s['latency_ms']['median']:.2f} median, {s['latency_ms']['max']:.2f} max, of {s['control_period_ms']:.0f} ms")
        self._info(f"  tilt up to {s['max_tilt_deg']:.1f} deg, speed up to {s['max_speed_m_s']:.2f} m/s, thrust "
                   f"{u[:, 0].min():.1f}..{u[:, 0].max():.1f} m/s^2 ({s['saturated_steps']} steps saturated); push estimate at the end "
                   f"{np.round(s['d_hat_end'], 2).tolist()} m/s^2")
        if s.get("rate_response"):
            f, D = s["rate_response"], self.rt.describe()["filter"]["delay"]
            total = f["effective_delay_s"]
            self._info(f"  body-rate response: {1e3 * f['delay_s']:.0f} ms delay + {1e3 * f['tau_s']:.0f} ms lag = {total:.3f} s; "
                       f"the setting `delay` is {D:.3f} s"
                       + ("" if abs(total - D) < 0.03 else "  <-- run scripts/calibrate.py on this flight and update it"))
        return s

    def _row(self, now, phase: Phase, x, t=None, out: ControlOutput | None = None, omega=None, a_meas=None, thrust=None) -> None:
        if self._csv is None:
            return
        row = [f"{now - self._t_first:.4f}", phase.name, "" if t is None else f"{t:.4f}"] + [f"{v:.6f}" for v in x]
        if out is None:
            row += [""] * len(CONTROL_COLUMNS)
            row[CSV_COLUMNS.index("dhat_x"):CSV_COLUMNS.index("dhat_z") + 1] = [f"{v:.6f}" for v in self.rt.d_hat]
        else:
            i, f6 = out.info, lambda a: [f"{float(v):.6f}" for v in np.atleast_1d(a)]
            row += f6(out.u) + f6(out.u_task) + f6(omega) + f6(a_meas) + f6(thrust[0]) + [int(bool(thrust[1]))]
            row += [i["mode"], f"{i['lam']:.3f}", i["variant"], i["n_cert"], i["end"], f"{i['covered_s']:.3f}"]
            row += f6(i["tree_gap"]) + f6(i["hazard_gap"]) + [i["known"]] + f6(i["d_hat"])
            row += [f"{i['decide_ms']:.3f}", f"{1e3 * out.latency_s:.3f}"]
            for h in i["hazards"]:
                row += f6(h[[0, 1, 4]]) if h[5] > 0.5 else ["", "", ""]
        self._csv.writerow(row)

    def _write_summary(self, now: float) -> None:
        if self.summary:
            return
        self.stats = self._controller_stats()
        self.summary = {"outcome": self.outcome or "ended before the controller phase", "controller": self.stats,
                        "events": self.events, "flight_duration_s": float(now - self._t_first) if self._t_first is not None else 0.0,
                        "take_off_point_local": None if self.origin is None else self.origin.tolist(),
                        "setup": self.rt.describe(), "runtime": asdict(self.rt.cfg), "flight": asdict(self.cfg)}
        if self._file is not None:
            self._file.flush()
            text = json.dumps(self.summary, indent=2, default=lambda v: np.asarray(v).tolist())
            (Path(self.cfg.log_dir) / "summary.json").write_text(text + "\n", encoding="utf-8")
        self._info(f"flight complete ({self.summary['outcome']})" + (f"; records in {self.cfg.log_dir}" if self.cfg.log_dir else ""))

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = self._csv = None
        self.rt.close()
