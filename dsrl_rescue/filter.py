"""Decision layer: candidates, certificate, selection, stored plan. Batched over E vehicles (E = 1 onboard)."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from dsrl_rescue.fast import actor_arrays
from dsrl_rescue.model import Actor, CylModel, cross, equilibrium, local_view
from dsrl_rescue import kernel as K
from dsrl_rescue.config import RescueConfig
from dsrl_rescue.tube import Tube, build_tube

FRESH, COMMITTED, LOST = 0, 1, 2
MODES = ("fresh", "committed", "lost")


@dataclass
class Plan:
    """The certified trajectory that is flown when no new one is certified (one entry per vehicle)."""
    X: np.ndarray          # (E, M + 1, 10) states, X[:, 0] = predicted state when it was made
    U: np.ndarray          # (E, M, 4) commands along it
    m_hover: np.ndarray    # (E,) step from which it holds the anchor (M + 1: it ends in a braking state)
    a0: np.ndarray         # (E, 3) that anchor
    t: np.ndarray          # (E,) time it was made
    t_exp: np.ndarray      # (E,) the certificate covers the vehicle until this time (inf: hover, no hazard)
    hazards: np.ndarray    # (E, L, 6) hazards it was certified against
    var: np.ndarray        # (E,) recovery variant


class RescueFilter:
    def __init__(self, m: CylModel, actor: Actor, cfg: RescueConfig) -> None:
        self.m, self.cfg = m, cfg
        self.H, self.N = int(cfg.hold), int(round(cfg.horizon / m.dt / cfg.hold)) * int(cfg.hold)
        self.M = self.H + self.N
        self.tube: Tube = build_tube(m, cfg)
        f = lambda a: np.ascontiguousarray(a, dtype=np.float64)
        self.V = K.Veh(m.dt, m.gravity, f(m.low), f(m.high), m.z_floor, cfg.z_max, m.r_drone, m.c_B, m.rho_xy,
                       m.z_ext, f(m.S), f(m.DT), f(m.KtT))
        self.Q = K.Net(*actor_arrays(actor, m.obs_dim), m.backup_action == "residual_lqr")
        ang = np.radians([v[1] for v in cfg.variants])
        self.a_max = float(m.gravity * np.tan(np.radians(cfg.tilt_max_deg)))
        self.L = K.Law(cfg.react, cfg.k_vel, cfg.k_att, cfg.k_yaw, self.a_max, cfg.push_dist,
                       m.z_floor + cfg.z_min_escape, cfg.h_on, cfg.h_off, f([v[0] for v in cfg.variants]),
                       f(np.cos(ang)), f(np.sin(ang)), cfg.v_c, cfg.a_c, *cfg.hazard_err,
                       cfg.margin + cfg.fresh_margin)
        self.nv = len(cfg.variants)
        self.lam = np.repeat(np.asarray(cfg.blends), self.nv)        # candidates: blends x variants
        self.var = np.tile(np.arange(self.nv), len(cfg.blends))
        self.C = len(self.lam)
        self.mu = np.where(self.lam > 0, cfg.margin + cfg.fresh_margin, cfg.margin)   # pure recovery: no extra
        self.h_end = np.where(self.lam > 0, cfg.fresh_margin_h, 0.0)
        self.plan: Plan | None = None

    def reset(self) -> None:
        self.plan = None

    def braking_credit(self, d: np.ndarray) -> np.ndarray:
        """a_e <= g tan(theta_max) - |d_hat| - w_bar(T): what is left to brake with after the push."""
        return np.minimum(self.cfg.a_evade, self.a_max - np.linalg.norm(d[:, :2], axis=1) - self.tube.w_end)

    # ------------------------------------------------------------------------------- one decision
    def decide(self, z: np.ndarray, u_task: np.ndarray, d: np.ndarray, trees: np.ndarray, hazards: np.ndarray,
               t: float) -> tuple[np.ndarray, dict]:
        """z (E,10) predicted state, u_task (E,4), d (E,3), trees (E,M,4), hazards (E,L,6), t: time of the
        measurements. Returns the command (E,4) and a record of the decision."""
        t0 = time.perf_counter()
        m, c, E, C = self.m, self.cfg, z.shape[0], self.C
        z, u_task, d, trees, hazards = (np.ascontiguousarray(a, float) for a in (z, u_task, d, trees, hazards))
        if self.plan is None:
            self.plan = Plan(np.zeros((E, self.M + 1, 10)), np.zeros((E, self.M, 4)), np.full(E, self.M + 1),
                             np.zeros((E, 3)), np.full(E, -np.inf), np.full(E, -np.inf), hazards.copy(), np.zeros(E, int))
        p = self.plan
        view = local_view(m, z, trees, c.obstacle_range)
        age = np.full(E, c.hazard_latency + c.delay)                 # z is D ahead of the measurements
        a_e = self.braking_credit(d)
        data = (z, view, trees, hazards, age, d, a_e)
        U, end, slack, h = self._rollouts(data, u_task, np.arange(C), full=False)
        t1 = time.perf_counter()
        good = end > 0
        fresh = good.any(1)
        pick = self._select(U, good, u_task, h[:, 0], p.var)
        # no candidate certified: track the stored trajectory while it is still covered
        u_plan, valid = (u_task, fresh) if fresh.all() else self._follow(z, d, trees, hazards, t)
        mode = np.where(fresh, FRESH, np.where(valid, COMMITTED, LOST))
        e = np.arange(E)
        if (mode == LOST).any():                                     # nothing left: the recovery that violates the
            i = np.flatnonzero(mode == LOST)                         # constraints least over the whole horizon
            cand = np.arange(C - self.nv, C)
            U2, _, sl, _ = self._rollouts(tuple(a[i] for a in data), u_task[i], cand, full=True)
            pick[i] = cand[np.argmax(sl, axis=1)]
            slack[i, pick[i]] = sl.max(1); U[i, pick[i]] = U2[np.arange(len(i)), np.argmax(sl, axis=1)]
        u = np.where((mode == COMMITTED)[:, None], u_plan, U[e, pick])
        if fresh.any():
            self._store(np.flatnonzero(fresh), data, u, pick, t)
        info = {"mode": mode, "lam": np.where(mode == COMMITTED, 0.0, self.lam[pick]), "h": h[:, 0],
                "var": np.where(mode == COMMITTED, p.var, self.var[pick]), "end": np.where(fresh, end[e, pick], 0),
                "n_cert": good.sum(1), "slack": slack[e, pick], "t_exp": self.plan.t_exp.copy(),
                "decide_ms": 1e3 * (time.perf_counter() - t0), "kernel_ms": 1e3 * (t1 - t0)}
        return u, info

    def _rollouts(self, data: tuple, u_task: np.ndarray, cand: np.ndarray, full: bool) -> tuple:
        """The candidates `cand` of every vehicle through the kernel; results as (E, len(cand), ...)."""
        z, view, trees, hazards, age, d, a_e = data
        E, R = len(z), len(cand)
        every = lambda a: np.repeat(a, R, axis=0)
        tile = lambda a: np.ascontiguousarray(np.tile(a[cand], E))
        n = E * R
        U = np.zeros((n, 4)); end = np.zeros(n, np.int64); n_safe = np.zeros(n, np.int64)
        slack = np.zeros(n); h = np.zeros(n)
        K.certify(every(z), tile(self.lam), every(u_task), tile(self.var), every(view), every(trees), every(hazards),
                  every(age), every(d), tile(self.mu), tile(self.h_end), every(a_e), self.cfg.a_evade_min, self.H, self.N,
                  full, self.V, self.Q, self.L, self.tube, U, end, n_safe, slack, h)
        return U.reshape(E, R, 4), end.reshape(E, R), slack.reshape(E, R), h.reshape(E, R)

    def _select(self, U, good, u_task, h, var_now) -> np.ndarray:
        """The certified candidate closest to the task command within the blend fade; if only larger task shares
        are certified, the smallest of those. Never turns a certificate down."""
        cap = np.clip(h / self.cfg.fade_off, 0.0, 1.0) if self.cfg.fade_off > 0 else np.ones(len(h))
        dev = np.sqrt((((U - u_task[:, None]) / self.m.scale) ** 2).sum(2))
        lam, var = self.lam[None], self.var[None]
        tie = 1e-3 * lam + 1e-3 * (var == var_now[:, None]) - 1e-6 * var
        key = np.where(lam <= cap[:, None] + 1e-6, -dev + tie, -1e6 - lam + tie)
        return np.argmax(np.where(good, key, -1e9), axis=1)

    def _store(self, i: np.ndarray, data: tuple, u: np.ndarray, pick: np.ndarray, t: float) -> None:
        """Keep the whole trajectory of the chosen candidate and the time until which it is certified."""
        z, view, trees, hazards, age, d, a_e = (np.ascontiguousarray(a[i]) for a in data)
        n, p = len(i), self.plan
        X = np.zeros((n, self.M + 1, 10)); U = np.zeros((n, self.M, 4)); mh = np.zeros(n, np.int64); a0 = np.zeros((n, 3))
        K.record(z, np.ascontiguousarray(u[i]), self.var[pick[i]], view, trees, hazards, age, d, self.mu[pick[i]], a_e,
                 self.cfg.a_evade_min, self.H, self.N, self.V, self.Q, self.L, self.tube, X, U, mh, a0)
        free = (mh <= self.M) & ~(hazards[..., 5] > 0.5).any(1)
        p.X[i], p.U[i], p.m_hover[i], p.a0[i], p.t[i], p.hazards[i], p.var[i] = X, U, mh, a0, t, hazards, self.var[pick[i]]
        p.t_exp[i] = np.where(free, np.inf, t + self.cfg.delay + self.M * self.m.dt)

    def _follow(self, z, d, trees, hazards, t) -> tuple[np.ndarray, np.ndarray]:
        """Tracking command u = u_ref - K (z - x_ref) of the stored trajectory, and whether it is still covered."""
        m, c, p, E = self.m, self.cfg, self.plan, len(z)
        k = np.where(np.isfinite(p.t), np.round((t - np.where(np.isfinite(p.t), p.t, t)) / m.dt), self.M).astype(np.int64)
        hold = (p.m_hover <= self.M) & (k >= p.m_hover)
        r_eq, u_eq = equilibrium(m, d)
        q_eq = np.concatenate([np.ones((E, 1)), 0.5 * r_eq[:, 3:]], 1)
        q_eq /= np.linalg.norm(q_eq, axis=1, keepdims=True)
        e, j = np.arange(E), np.minimum(k, self.M - 1)
        xr, ur = p.X[e, j].copy(), p.U[e, j].copy()
        xr[hold] = np.concatenate([p.a0, r_eq[:, :3], q_eq], 1)[hold]; ur[hold] = u_eq[hold]
        u = np.clip(ur - state_error(z, xr) @ m.K.T, m.low, m.high)
        # newest data: trees must still be clear (map noise up to the margin); a hazard that left the set
        # predicted for it, or is new, is checked again; one inside its set cannot invalidate the plan
        off = self._surprises(hazards, t)
        hz = hazards.copy(); hz[..., 5] *= off
        age = np.full(E, c.hazard_latency + c.delay)
        clear = K.plan_slack(p.X, np.minimum(k, self.M), p.m_hover, p.a0, trees, hz, age, 0.0, self.M, self.V, self.L,
                             self.tube) >= 0.0
        valid = clear & ((k < self.M) | np.isinf(p.t_exp) & hold)
        # holding the anchor and it stays clear for another horizon: covered that much longer
        again = hold & (K.hold_slack(p.a0, trees, hazards, age, self.braking_credit(d), c.a_evade_min, c.margin, self.M,
                                     self.V, self.L, self.tube) >= 0.0)
        has = (hazards[..., 5] > 0.5).any(1)
        p.t_exp = np.where(again & has, t + c.delay + self.M * m.dt, np.where(again, np.inf, p.t_exp))
        return u, valid | again

    def _surprises(self, hazards, t) -> np.ndarray:
        """1 where a hazard measurement lies outside the set predicted from the plan's measurement, or is new."""
        c, p = self.cfg, self.plan
        dt = np.where(np.isfinite(p.t), t - np.where(np.isfinite(p.t), p.t, t), 0.0)[:, None]
        old = p.hazards
        d1 = np.linalg.norm(hazards[..., :2] - old[..., :2] - old[..., 2:4] * dt[..., None], axis=2)
        d2 = np.linalg.norm(hazards[..., :2] - old[..., :2], axis=2)
        e = 2.0 * c.hazard_err[0]
        inside = (d1 <= e + c.hazard_err[1] * dt + 0.5 * c.a_c * dt ** 2) & (d2 <= e + c.v_c * dt) & (old[..., 5] > 0.5)
        return np.where(inside, 0.0, 1.0)


def state_error(x: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
    """(position, velocity, attitude) error; attitude = 2 vec(q_ref^-1 q), positive scalar part."""
    a, b = x_ref[..., 6:10] * [1, -1, -1, -1], x[..., 6:10]
    w = a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + cross(a[..., 1:], b[..., 1:])
    return np.concatenate([x[..., :6] - x_ref[..., :6], 2.0 * np.where(w < 0, -1.0, 1.0)[..., None] * v], -1)
