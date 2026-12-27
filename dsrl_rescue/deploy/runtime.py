"""The controller of one vehicle: state in, command out, once per control period.

    d = observer.update(x, t, queue)                    push estimate, with the command that ACTED since the last step
    z = predict(m, x, queue, d, t)                      state D ahead, from commands already on their way
    u_task = task policy(z, target, known trees, d)
    u = filter.decide(z, u_task, d, trees, hazards, t, target)
    queue.push(t, u)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import time

import numpy as np

from dsrl_rescue.deploy.settings import RuntimeConfig, policy_folder, rows
from dsrl_rescue.config import RescueConfig
from dsrl_rescue.delay import CommandQueue, DelayAwareObserver, predict
from dsrl_rescue.filter import MODES, RescueFilter
from dsrl_rescue.model import ABSENT, body_z, load_backup, surface_distance
from dsrl_rescue.nominal import Nominal, NominalConfig
from dsrl_rescue.task import PLAN, LearnedTask, drive

N_HAZARD_SLOTS = 4


@dataclass
class ControlOutput:
    u: np.ndarray                         # command: thrust acceleration [m/s^2], body rates [rad/s], body z up
    u_task: np.ndarray                    # what the task policy asked for
    height: float                         # above the take-off point [m]
    latency_s: float                      # time of the whole step
    info: dict = field(default_factory=dict)


class VirtualHazards:
    """Moving cylinders p(t) = mid + half cos(2 pi t / period); refused if they break the assumed bounds."""

    def __init__(self, spec: str, c: RescueConfig) -> None:
        a = rows(spec, 6, "hazards", "x0,y0,x1,y1,period,radius")
        if len(a) > N_HAZARD_SLOTS:
            raise ValueError(f"at most {N_HAZARD_SLOTS} moving obstacles, got {len(a)}")
        self.mid, self.half = 0.5 * (a[:, 0:2] + a[:, 2:4]), 0.5 * (a[:, 0:2] - a[:, 2:4])
        self.w, self.r = 2 * np.pi / a[:, 4], a[:, 5]
        amp = np.linalg.norm(self.half, axis=1)
        for i, (v, acc) in enumerate(zip(amp * self.w, amp * self.w ** 2)):
            if v > c.v_c + 1e-9 or acc > c.a_c + 1e-9:
                raise ValueError(f"hazard {i}: peak {v:.2f} m/s, {acc:.2f} m/s^2 breaks v_c = {c.v_c}, a_c = {c.a_c}; "
                                 f"use a period of at least {2 * np.pi * max(amp[i] / c.v_c, np.sqrt(amp[i] / c.a_c)):.1f} s")

    def at(self, t: float) -> np.ndarray:
        out = np.zeros((N_HAZARD_SLOTS, 6)); n = len(self.r)
        cos, sin = np.cos(self.w * t)[:, None], np.sin(self.w * t)[:, None]
        out[:n, 0:2] = self.mid + self.half * cos
        out[:n, 2:4] = -self.half * self.w[:, None] * sin
        out[:n, 4], out[:n, 5] = self.r, 1.0
        return out


class RescueRuntime:
    def __init__(self, cfg: RuntimeConfig, *, logger=None) -> None:
        self.cfg, self._log = cfg, logger
        self.rc = replace(cfg.filter_config(), past_speed=float(cfg.cruise))
        self.m, self.actor, self.meta = load_backup(policy_folder(cfg.policy))
        self.m.r_drone = float(cfg.drone_radius)
        self.trees, self.target = cfg.layout()
        self.virtual = VirtualHazards(cfg.hazards, self.rc) if cfg.hazards.strip() else None
        if self.virtual is not None and cfg.hazard_tracker:
            raise ValueError("either virtual hazards or a hazard tracker, not both")
        if cfg.task_policy in ("straight", "search"):
            self.task = Nominal(self.m, NominalConfig(cruise=cfg.cruise, margin=cfg.search_margin, search=cfg.task_policy == "search"))
        elif cfg.task_policy == "plan":
            self.task = LearnedTask(self.m, None, cfg.cruise, PLAN)
        else:
            self.task = LearnedTask(self.m, policy_folder(cfg.task_policy, "task.json"), cfg.cruise)
        self.filter = RescueFilter(self.m, self.actor, self.rc)
        self.dt = self.rc.hold * self.m.dt                         # control period
        self.start_state = np.array([0.0, 0.0, cfg.flight_height, 0, 0, 0, 1, 0, 0, 0])
        T = self.filter.tube
        self.label = (f"target {self.target[:2].tolist()} m, {len(self.trees)} trees, "
                      + ("hazard tracker" if cfg.hazard_tracker else f"{0 if self.virtual is None else len(self.virtual.r)} virtual hazards")
                      + f"; policy {cfg.policy}, delay {self.rc.delay:g} s, drone radius {self.m.r_drone:g} m, "
                      f"{self.filter.R} candidates every {1e3 * self.dt:.0f} ms, tube {T.p[0]:.2f}-{T.p[-1]:.2f} m, "
                      f"hover tube {T.hp:.2f} m")
        self.reset()
        t0 = time.perf_counter()
        self._warm_up()
        self._info(f"controller: {self.label}")
        self._info(f"compiled in {time.perf_counter() - t0:.1f} s")

    def _info(self, msg: str) -> None:
        (self._log.info if self._log is not None else print)(msg)

    def describe(self) -> dict:
        """What the flight records keep about the controller."""
        return {"label": self.label, "trees_xyr": self.trees[:, :3].tolist(), "target": self.target.tolist(),
                "drone_radius": self.m.r_drone, "dt": self.dt, "filter": self.rc.as_dict(),
                "task_policy": {"name": self.cfg.task_policy, **self.task.as_dict()}, "action_low": self.m.low.tolist(), "action_high": self.m.high.tolist(),
                "policy_run": self.meta.get("run", "")}

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.filter.reset()
        self._forget()
        self.known = np.zeros(len(self.trees), bool)
        self.queue: CommandQueue | None = None
        self.obs: DelayAwareObserver | None = None
        self.xi: np.ndarray | None = None
        self.d_hat = np.zeros(3)
        self.goal_entered_t: float | None = None
        self._tracked: tuple[np.ndarray, float] | None = None
        self._x_last = self.start_state

    def _forget(self) -> None:
        if isinstance(self.task, LearnedTask):
            self.task.reset()

    def _warm_up(self) -> None:
        """Compile everything before the vehicle needs it (tests/test_deploy.py checks that nothing is left for the flight)."""
        f = RescueFilter(self.m, self.actor, self.rc)
        x, d = self.start_state[None].copy(), np.zeros((1, 3))
        z = predict(self.m, x, CommandQueue(np.array([[self.m.gravity, 0.0, 0.0, 0.0]]), max(self.rc.delay, 0.02)), d, 0.0)
        near = np.zeros((1, N_HAZARD_SLOTS, 6)); near[0, 0] = [z[0, 0] + 0.6, z[0, 1], 0, 0, 0.3, 1]
        for i, hz in enumerate((0 * near, near, near)):               # certified, tracked, and lost
            drive(self.task, f, z, self.target[None], self.trees[None], d, hz, 2.0 * i)
        self._forget()

    # ------------------------------------------------------------------ before the hand-over
    def reset_observer(self, x: np.ndarray) -> None:
        self.xi, self.d_hat = np.asarray(x[3:6], float).copy(), np.zeros(3)

    def observe(self, x: np.ndarray, a_thrust: float, dt: float) -> None:
        """Run the observer on the thrust the autopilot applies, so that the push is known at the hand-over."""
        if self.xi is None:
            self.reset_observer(x)
            return
        if not (np.isfinite(a_thrust) and 0.0 < dt < 0.2):
            return
        d = self.rc.obs_gain * (np.asarray(x[3:6]) - self.xi)
        self.d_hat = d * min(1.0, self.rc.d_hat_max / max(float(np.linalg.norm(d)), 1e-9))
        a = float(np.clip(a_thrust, self.m.low[0], self.m.high[0]))
        self.xi = self.xi + dt * (body_z(np.asarray(x[6:10], float)) * a - np.array([0.0, 0.0, self.m.gravity]) + self.d_hat)

    def clearance(self, x: np.ndarray) -> float:
        """Horizontal distance from the drone's circle to the nearest tree [m] (< 0: contact)."""
        return float(surface_distance(np.asarray(x[0:2])[None], self.trees[None])[0].min(initial=ABSENT)) - self.m.r_drone

    def ready(self, x: np.ndarray) -> tuple[bool, str]:
        """Would the first control step from x find a fresh certificate? Checked on a scratch filter."""
        if self.cfg.hazard_tracker and (self._tracked is None or time.monotonic() - self._tracked[1] > 1.0):
            return False, "no recent message from the hazard tracker"
        X, d = np.asarray(x, float)[None], self.d_hat[None]
        trees = self.trees[None].copy()
        trees[..., 3] = surface_distance(X[:, 0:2], trees) <= self.cfg.sensing_range
        f = RescueFilter(self.m, self.actor, self.rc)
        _, _, info = drive(self.task, f, X, self.target[None], trees, d, self._hazards(0.0)[None], 0.0)
        self._forget()
        ok = int(info["mode"][0]) == 0
        return ok, "" if ok else "no plan can be certified from here (an obstacle is too close to the start)"

    # ------------------------------------------------------------------ moving obstacles
    def set_hazards(self, hazards, age: float = 0.0) -> None:
        """Newest tracker output: rows [x, y, vx, vy, radius] in the task frame, `age` seconds old at this call."""
        out, a = np.zeros((N_HAZARD_SLOTS, 6)), np.asarray(hazards, float).reshape(-1, 5)
        if len(a) > N_HAZARD_SLOTS:                                    # keep the nearest ones
            a = a[np.argsort(np.linalg.norm(a[:, :2] - self._x_last[:2], axis=1) - a[:, 4])[:N_HAZARD_SLOTS]]
        out[:len(a), :5], out[:len(a), 5] = a, 1.0
        self._tracked = (out, time.monotonic() - float(age))

    def _hazards(self, t: float) -> np.ndarray:
        """Hazard rows as they were `hazard_latency` ago (what the filter assumes about its input)."""
        if self.virtual is not None:
            return self.virtual.at(t - self.rc.hazard_latency)
        if self._tracked is None:
            return np.zeros((N_HAZARD_SLOTS, 6))
        hz, stamp = self._tracked
        out, extra = hz.copy(), time.monotonic() - stamp - self.rc.hazard_latency
        if extra > 0.0:                                                # older than assumed: move it and grow it
            out[:, 0:2] += extra * out[:, 2:4]
            out[:, 4] += self.rc.hazard_err[1] * extra + 0.5 * self.rc.a_c * extra ** 2
        return out

    # ------------------------------------------------------------------ one control step
    def _start(self, X: np.ndarray, t: float) -> None:
        """Hand-over: the vehicle hovers on the autopilot; keep the push estimate of the warm-up."""
        u0 = np.array([[self.m.gravity - self.d_hat[2], 0.0, 0.0, 0.0]])
        self.queue = CommandQueue(u0, self.rc.delay)
        self.obs = DelayAwareObserver(self.m, self.rc.obs_gain, self.rc.d_hat_max)
        self.obs.reset(X, t)
        self.obs.d_hat = self.d_hat[None].copy()
        self.obs.xi = X[:, 3:6] - self.obs.d_hat / self.rc.obs_gain

    def act(self, x: np.ndarray, t: float) -> ControlOutput:
        """Command for the state x = [p, v, q] (task frame) at time t [s] since the hand-over."""
        t0 = time.perf_counter()
        X = np.asarray(x, np.float64)[None]
        self._x_last = X[0]
        if self.queue is None:
            self._start(X, t)
        d = self.obs.update(X, t, self.queue)
        self.d_hat = d[0].copy()
        z = predict(self.m, X, self.queue, d, t)
        dist = surface_distance(X[:, 0:2], self.trees[None])[0]
        self.known |= dist <= self.cfg.sensing_range
        trees = self.trees[None].copy(); trees[0, :, 3] = self.known
        hz = self._hazards(t)
        u_task, U, info = drive(self.task, self.filter, z, self.target[None], trees, d, hz[None], t)
        u = U[0]
        self.queue.push(t, U)
        now = self.virtual.at(t) if self.virtual is not None else hz
        gap = np.where(now[:, 5] > 0.5, np.linalg.norm(X[0, :2] - now[:, :2], axis=1) - now[:, 4], ABSENT).min() - self.m.r_drone
        to_target = float(np.linalg.norm(X[0, 0:2] - self.target[0:2]))
        if self.goal_entered_t is None and to_target < self.cfg.goal_radius:
            self.goal_entered_t = float(t)
        rec = {"mode": MODES[int(info["mode"][0])], "lam": float(info["lam"][0]), "variant": int(info["var"][0]),
               "n_cert": int(info["n_cert"][0]), "end": ("none", "hover", "brake")[int(info["end"][0])],
               "covered_s": float(info["t_exp"][0] - t), "tree_gap": float(dist.min(initial=ABSENT)) - self.m.r_drone,
               "hazard_gap": float(gap), "known": int(self.known.sum()), "to_target": to_target, "d_hat": self.d_hat.copy(),
               "hazards": now, "decide_ms": float(info["decide_ms"])}
        return ControlOutput(u=u, u_task=u_task[0].copy(), height=float(X[0, 2]), latency_s=time.perf_counter() - t0, info=rec)

    def close(self) -> None:
        pass


def make_runtime(cfg: RuntimeConfig, *, logger=None):
    """The controller in this process, or (cfg.process) behind a proxy to one in its own process."""
    if cfg.process:
        from dsrl_rescue.deploy.worker import RuntimeProcess
        return RuntimeProcess(cfg, logger=logger)
    return RescueRuntime(cfg, logger=logger)
