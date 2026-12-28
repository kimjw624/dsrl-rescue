"""Decision layer: candidates, certificate, selection, stored plan. Batched over E vehicles (E = 1 onboard)."""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from dsrl_rescue.fast import actor_arrays
from dsrl_rescue.model import Actor, CylModel, cross, equilibrium, local_view
from dsrl_rescue import kernel as K
from dsrl_rescue.config import RescueConfig
from dsrl_rescue.nominal import Nominal, NominalConfig
from dsrl_rescue.seen import ALL_KNOWN, Field, turned
from dsrl_rescue.tube import Tube, build_tube

FRESH, COMMITTED, LOST = 0, 1, 2
MODES = ("fresh", "committed", "lost")


@dataclass
class Plan:
    """The certified trajectory that is flown when no new one is certified (one entry per vehicle)."""
    X: np.ndarray          # (E, M + 1, 10) states, X[:, 0] = predicted state when it was made
    U: np.ndarray          # (E, M, 4) commands along it
    m_hover: np.ndarray    # (E,) step from which it holds the anchor (M + 1: it ends in a braking state)
    a0: np.ndarray         # (E, 4) that anchor and how far from it the vehicle can get
    t: np.ndarray          # (E,) time it was made
    t_exp: np.ndarray      # (E,) the certificate covers the vehicle until this time (inf: hover, no hazard)
    hazards: np.ndarray    # (E, L, 6) hazards it was certified against
    var: np.ndarray        # (E,) recovery variant
    cap: np.ndarray        # (E,) task share allowed by the rise limit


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
        self.L = K.Law(cfg.react, cfg.k_vel, cfg.k_att, cfg.k_yaw, self.a_max, cfg.push_dist, cfg.past_push, float(cfg.tight_hover),
                       m.z_floor + cfg.z_min_escape, cfg.h_on, cfg.h_off,
                       f([min(v[0], cfg.past_speed) if v[2] else v[0] for v in cfg.variants]),
                       f(np.cos(ang)), f(np.sin(ang)), f([v[2] for v in cfg.variants]), cfg.v_c, cfg.a_c, *cfg.hazard_err,
                       cfg.margin + cfg.fresh_margin)
        self.nv = len(cfg.variants)
        self.lam = np.repeat(np.asarray(cfg.blends), self.nv)        # candidates: blends x variants
        self.var = np.tile(np.arange(self.nv), len(cfg.blends))
        self.C = len(self.lam)
        self.R = len(cfg.blends) * min(cfg.per_step or self.nv, self.nv)          # of them per control step
        self.mu = np.where(self.lam > 0, cfg.margin + cfg.fresh_margin, cfg.margin)   # pure recovery: no extra
        self.h_end = np.where(self.lam > 0, cfg.fresh_margin_h, 0.0)
        self.way = Nominal(m, NominalConfig(cruise=cfg.past_speed, margin=m.r_drone + cfg.free_margin, search=cfg.free_margin > 0))
        # The hover policy does not see the drone's size. For a drone wider than the one it was trained for, trees that much
        # thicker are the same problem, so it needs no new training. The certificate always uses the real trees.
        self.thicker = m.r_drone - float(m.settings.get("r_drone", m.r_drone))
        self.plan: Plan | None = None
        self.unseen: Field = ALL_KNOWN           # flying with a camera: the space it has not seen yet (set it before decide)
        self.turn = 0
        self.side: np.ndarray | None = None      # (E, 2) free direction chosen last

    def reset(self) -> None:
        self.plan = None
        self.unseen = ALL_KNOWN
        self.turn = 0
        self.side: np.ndarray | None = None      # (E, 2) free direction chosen last

    def turn_frame(self, by: np.ndarray) -> None:
        """The frame of the next decision is turned by `by` (E,) against the last one: turn what is stored with it."""
        if self.plan is not None and by.any():
            p = self.plan; none = np.zeros((len(by), 0, 4))
            p.X, p.a0, _, _, p.hazards = turned(by, p.X, p.a0, none, np.zeros((len(by), 3)), p.hazards)
        if self.side is not None and by.any():
            c, s = np.cos(by), np.sin(by); a, b = self.side.T
            self.side = np.stack([c * a + s * b, c * b - s * a], 1)

    def braking_credit(self, d: np.ndarray) -> np.ndarray:
        """a_e <= g tan(theta_max) - |d_hat| - w_bar(T): what is left to brake with after the push."""
        return np.minimum(self.cfg.a_evade, self.a_max - np.linalg.norm(d[:, :2], axis=1) - self.tube.w_end)

    # ------------------------------------------------------------------------------- one decision
    def decide(self, z: np.ndarray, u_task: np.ndarray, d: np.ndarray, trees: np.ndarray, hazards: np.ndarray,
               t: float, target: np.ndarray | None = None, direction: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """z (E,10) predicted state, u_task (E,4), d (E,3), trees (E,M,4), hazards (E,L,6), t: time of the
        measurements, target (E,3): only for escapes that go past an obstacle towards it; direction (E,2): where these
        fly instead of the free direction, length <= 1 (a learned task policy). Returns the command (E,4)
        and a record of the decision."""
        t0 = time.perf_counter()
        m, c, E = self.m, self.cfg, z.shape[0]
        z, u_task, d, trees, hazards = (np.ascontiguousarray(a, float) for a in (z, u_task, d, trees, hazards))
        if self.plan is None:
            self.plan = Plan(np.zeros((E, self.M + 1, 10)), np.zeros((E, self.M, 4)), np.full(E, self.M + 1),
                             np.zeros((E, 4)), np.full(E, -np.inf), np.full(E, -np.inf), hazards.copy(), np.zeros(E, int),
                             np.ones(E))
        p = self.plan
        view = local_view(m, z, trees, c.obstacle_range)
        view[..., 2] += self.thicker * view[..., 3]                  # only what the learned hover policy sees
        age = np.full(E, c.hazard_latency + c.delay)                 # z is D ahead of the measurements
        a_e = self.braking_credit(d)
        to = np.zeros((E, 2))
        if self.L.past.any():
            if target is None:
                raise ValueError("a recovery variant refers to the target: pass it to decide()")
            to = self.towards(z, np.asarray(target, float), trees) if direction is None else np.ascontiguousarray(direction, float)
        data = (z, view, trees, hazards, age, d, a_e, to)
        cand = self._candidates(p.var)
        U, end, slack, h = self._rollouts(data, u_task, cand, full=False)
        t1 = time.perf_counter()
        good = end > 0
        fresh = good.any(1)
        col = self._select(U, good, u_task, h[:, 0], slack, p, cand)
        # no candidate certified: track the stored trajectory while it is still covered
        u_plan, valid = (u_task, fresh) if fresh.all() else self._follow(z, d, trees, hazards, t)
        mode = np.where(fresh, FRESH, np.where(valid, COMMITTED, LOST))
        e = np.arange(E)
        if (mode == LOST).any():                                     # nothing left: the recovery that violates the
            i = np.flatnonzero(mode == LOST)                         # constraints least over the whole horizon
            pure = np.arange(cand.shape[1])[-cand.shape[1] // len(c.blends):]
            U2, _, sl, _ = self._rollouts(tuple(a[i] for a in data), u_task[i], cand[np.ix_(i, pure)], full=True, who=i)
            best = np.argmax(sl, axis=1); col[i] = pure[best]
            slack[i, col[i]] = sl.max(1); U[i, col[i]] = U2[np.arange(len(i)), best]
        pick = cand[e, col]
        u = np.where((mode == COMMITTED)[:, None], u_plan, U[e, col])
        lam = np.where(mode == FRESH, self.lam[pick], 0.0)
        below = np.where(self.lam[None] <= p.cap[:, None] + 1e-6, self.lam[None], 0.0).max(1)
        p.cap = np.where(lam < below - 1e-6, lam, p.cap)               # held back by more than the rise limit: start there
        if fresh.any():
            self._store(np.flatnonzero(fresh), data, u, pick, t)
        info = {"mode": mode, "lam": np.where(mode == COMMITTED, 0.0, self.lam[pick]), "h": h[:, 0],
                "var": np.where(mode == COMMITTED, p.var, self.var[pick]), "end": np.where(fresh, end[e, col], 0),
                "n_cert": good.sum(1), "slack": slack[e, col], "t_exp": self.plan.t_exp.copy(),
                "decide_ms": 1e3 * (time.perf_counter() - t0), "kernel_ms": 1e3 * (t1 - t0)}
        return u, info

    def towards(self, z: np.ndarray, target: np.ndarray, trees: np.ndarray) -> np.ndarray:
        """(E, 2) the free direction closest to the target; shorter than 1 within 1.5 m of it: escapes slow down there."""
        far = np.linalg.norm(target[:, :2] - z[:, :2], axis=1, keepdims=True)
        x = z.copy()
        if self.side is not None:                      # prefers the way chosen before: left or right must not alternate
            x[:, 3:5] = self.way.cfg.cruise * self.side
        self.side = self.way.heading(x, target, trees, unseen=self.unseen, room=self.m.r_drone + self.cfg.margin + float(self.tube.p[-1]))
        return np.ascontiguousarray(self.side * np.minimum(far / 1.5, 1.0))

    def _candidates(self, last: np.ndarray) -> np.ndarray:
        """(E, R) the candidates of this step: every blend with every recovery variant, or (per_step) with the one
        flown last and the next others in turn. The pure recoveries come last."""
        n, S, E = self.nv, self.cfg.per_step or self.nv, len(last)
        if S >= n:
            return np.broadcast_to(np.arange(self.C), (E, self.C))
        others = (last[:, None] + 1 + (self.turn + np.arange(S - 1)) % (n - 1)) % n
        self.turn = (self.turn + S - 1) % (n - 1)
        var = np.sort(np.concatenate([last[:, None], others], 1), axis=1)
        return (np.arange(0, self.C, n)[None, :, None] + var[:, None]).reshape(E, -1)

    def _rollouts(self, data: tuple, u_task: np.ndarray, cand: np.ndarray, full: bool, who: np.ndarray | None = None) -> tuple:
        """The candidates `cand`, (R,) or (E, R), of every vehicle through the kernel; results as (E, R, ...)."""
        z, view, trees, hazards, age, d, a_e, to = data
        E = len(z); cand = np.broadcast_to(cand, (E, np.shape(cand)[-1])); R = cand.shape[1]
        every = lambda a: np.repeat(a, R, axis=0)
        tile = lambda a: a[cand].ravel()
        n = E * R
        U = np.zeros((n, 4)); end = np.zeros(n, np.int64); n_safe = np.zeros(n, np.int64)
        slack = np.zeros(n); h = np.zeros(n)
        K.certify(every(z), tile(self.lam), every(u_task), tile(self.var), every(view), every(trees), every(hazards),
                  every(age), every(d), tile(self.mu), tile(self.h_end), every(a_e), every(to), self.cfg.a_evade_min, self.H, self.N,
                  full, self.V, self.Q, self.L, self.tube, self.unseen, every(np.arange(E) if who is None else np.asarray(who)).astype(np.int64),
                  U, end, n_safe, slack, h)
        return U.reshape(E, R, 4), end.reshape(E, R), slack.reshape(E, R), h.reshape(E, R)

    def _select(self, U, good, u_task, h, slack, p, cand) -> np.ndarray:
        """The certified candidate closest to the task command within the fades and the rise limit; if only larger
        task shares are certified, the smallest of those. Never turns a certificate down."""
        c = self.cfg
        p.cap = np.minimum(p.cap + c.rise, 1.0)
        cap = np.minimum(np.clip(h / c.fade_off, 0.0, 1.0) if c.fade_off > 0 else 1.0, p.cap)[:, None]
        if c.fade_slack > 0:
            cap = np.minimum(cap, np.clip(slack / c.fade_slack, 0.0, 1.0))
        dev = np.sqrt((((U - u_task[:, None]) / self.m.scale) ** 2).sum(2))
        lam, var = self.lam[cand], self.var[cand]
        tie = 1e-3 * lam + c.stay * (var == p.var[:, None]) + c.ahead * (self.L.past[var] * self.L.speed[var] > 0) - 1e-6 * var
        key = np.where(lam <= cap + 1e-6, -dev + tie, -1e6 - lam + tie)
        return np.argmax(np.where(good, key, -1e9), axis=1)

    def _store(self, i: np.ndarray, data: tuple, u: np.ndarray, pick: np.ndarray, t: float) -> None:
        """Keep the whole trajectory of the chosen candidate and the time until which it is certified."""
        z, view, trees, hazards, age, d, a_e, to = (np.ascontiguousarray(a[i]) for a in data)
        n, p = len(i), self.plan
        X = np.zeros((n, self.M + 1, 10)); U = np.zeros((n, self.M, 4)); mh = np.zeros(n, np.int64); a0 = np.zeros((n, 4))
        K.record(z, np.ascontiguousarray(u[i]), self.var[pick[i]], view, trees, hazards, age, d, self.mu[pick[i]], a_e, to,
                 self.cfg.a_evade_min, self.H, self.N, self.V, self.Q, self.L, self.tube, self.unseen, i.astype(np.int64), X, U, mh, a0)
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
        xr[hold] = np.concatenate([p.a0[:, :3], r_eq[:, :3], q_eq], 1)[hold]; ur[hold] = u_eq[hold]
        u = np.clip(ur - state_error(z, xr) @ m.K.T, m.low, m.high)
        # newest data: trees must still be clear (map noise up to the margin); a hazard that left the set
        # predicted for it, or is new, is checked again; one inside its set cannot invalidate the plan
        off = self._surprises(hazards, t)
        hz = hazards.copy(); hz[..., 5] *= off
        age = np.full(E, c.hazard_latency + c.delay)
        clear = K.plan_slack(p.X, np.minimum(k, self.M), p.m_hover, p.a0, trees, hz, age, 0.0, self.M, self.V, self.L,
                             self.tube, self.unseen) >= 0.0
        valid = clear & ((k < self.M) | np.isinf(p.t_exp) & hold)
        # holding the anchor and it stays clear for another horizon: covered that much longer
        again = hold & (K.hold_slack(p.a0, trees, hazards, age, self.braking_credit(d), c.a_evade_min, c.margin, self.M,
                                     self.V, self.L, self.tube, self.unseen) >= 0.0)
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
