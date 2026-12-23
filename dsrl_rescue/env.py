"""Phase II training environment: a residual task policy with the unified filter in the loop.

    env = RescueEnv(m, actor, RescueConfig(), n=128)
    obs = env.reset()
    obs, reward, done, info = env.step(a)          # a (n, 4) in [-1, 1]:  u_task = clip(nominal(z) + residual * a)
    # store (obs, a, reward, next obs, done) where info["valid"]; all episodes restart together (env.reset)

The policy sees the PREDICTED state z and d_hat, so it needs no command history; the vehicle's delay, lag, push and
gains are drawn per episode. Reward per control step:
    w_p * progress - w_t - w_a |a|^2 - w_f |(u - u_task) / scale|^2 + bonus (target) - penalty (contact, floor)
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from dsrl_rescue.config import RescueConfig
from dsrl_rescue.delay import CommandQueue, DelayAwareObserver, predict
from dsrl_rescue.filter import RescueFilter
from dsrl_rescue.model import CylModel, body_z, chart, surface_distance
from dsrl_rescue.nominal import Nominal, NominalConfig
from dsrl_rescue.sim import Hazards, Plant, PlantConfig, SceneConfig, make_scenes


class RescueEnv:
    TREES, HAZARDS = 4, 2                                   # nearest ones in the observation
    OBS_DIM = 7 + 3 + 4 * TREES + 6 * HAZARDS + 3 + 4       # own state, target, trees, hazards, push, last command

    def __init__(self, m: CylModel, actor, c: RescueConfig, *, n=128, seed=0, cruise=1.5, T=25.0, residual=0.35,
                 behaviours=("cross", "wander", "pursue"), w=dict(p=1.0, t=0.01, a=0.01, f=0.05, bonus=10.0, penalty=20.0)):
        c = replace(c, past_speed=cruise)
        self.m, self.c, self.n, self.cruise, self.T = m, c, n, cruise, T
        self.actor, self.seed, self.behaviours, self.w = actor, seed, behaviours, w
        self.residual = residual * m.scale
        self.nominal = Nominal(m, NominalConfig(cruise=cruise, search=False))
        self.filter = RescueFilter(m, actor, c)

    def reset(self) -> np.ndarray:
        self.seed += 1
        c, m, n = self.c, self.m, self.n
        rng = np.random.default_rng(self.seed)
        self.scene = SceneConfig(behaviour=str(rng.choice(self.behaviours)), n_hazards=self.HAZARDS)
        self.ep, r2 = make_scenes(self.scene, n, self.seed)
        self.hz = Hazards(self.scene, c, n, self.cruise, r2)
        self.P = Plant(m, PlantConfig(delay_max=5, tau_rate=(0.03, 0.08), tau_thrust=(0.03, 0.06), thrust_gain=(0.95, 1.05),
                                      rate_gain=(0.97, 1.03), gust=0.15, gust_freq=(0.05, 0.2)), self.ep.x0, self.seed)
        self.P.delay[:] = rng.integers(1, 6, n)                        # 20 ... 100 ms dead time; the filter assumes c.delay
        th = rng.uniform(-np.pi, np.pi, n)
        self.P.wind = rng.uniform(0, 0.6, (n, 1)) * np.stack([np.cos(th), np.sin(th), 0 * th], 1)
        self.u = np.tile([m.gravity, 0, 0, 0.0], (n, 1)); self.q = CommandQueue(self.u, c.delay)
        self.ob = DelayAwareObserver(m, c.obs_gain, c.d_hat_max); self.filter.reset()
        self.hist = [self.hz.rows()] * (int(round(c.hazard_latency / m.dt)) + 1)
        self.k, self.active = 0, np.ones(n, bool)
        self.dist = np.linalg.norm(self.ep.goal[:, :2] - self.P.x[:, :2], axis=1)
        return self._observe()

    def _observe(self) -> np.ndarray:
        t, m = self.k * self.m.dt, self.m
        x = self.P.estimate()
        self.d = self.ob.update(x, t, self.q).copy()
        self.z = z = predict(m, x, self.q, self.d, t)
        self.rows = self.hz.measure(self.hist[0])
        near = lambda key, k: np.argsort(key, axis=1)[:, :k, None]
        tr, hz = self.ep.obst, self.rows
        tr = np.take_along_axis(tr, near(np.where(tr[..., 3] > 0.5, surface_distance(z[:, :2], tr), 99.0), self.TREES), 1)
        hz = np.take_along_axis(hz, near(np.linalg.norm(hz[..., :2] - z[:, None, :2], axis=2), self.HAZARDS), 1)
        on = tr[..., 3:] > 0.5
        tree = np.concatenate([(tr[..., :2] - z[:, None, :2]) / 5.0 * on, tr[..., 2:3] * on, on], 2)
        haz = np.concatenate([(hz[..., :2] - z[:, None, :2]) / 5.0, hz[..., 2:4], hz[..., 4:]], 2)
        return np.concatenate([z[:, 2:3] / 2.0, z[:, 3:6], chart(z[:, 6:10]), (self.ep.goal - z[:, :3]) / 10.0,
                               tree.reshape(self.n, -1), haz.reshape(self.n, -1), self.d,
                               (self.u - [m.gravity, 0, 0, 0]) / m.scale], 1)

    def step(self, a: np.ndarray):
        m, c, w = self.m, self.c, self.w
        a, valid = np.clip(a, -1.0, 1.0), self.active.copy()
        u_task = np.clip(self.nominal(self.z, self.ep.goal, self.ep.obst, self.d) + self.residual * a, m.low, m.high)
        self.u, info = self.filter.decide(self.z, u_task, self.d, self.ep.obst, self.rows, self.k * m.dt, self.ep.goal)
        self.q.push(self.k * m.dt, self.u)
        hit = np.zeros(self.n, bool); goal = hit.copy()
        for _ in range(c.hold):
            self.P.apply(self.u, self.active); self.hz.step(self.P.x, self.k * m.dt, m.dt); self.k += 1
            self.hist = self.hist[1:] + [self.hz.rows()]
            p = self.P.x
            gap = np.linalg.norm(p[:, None, :2] - self.hz.p, axis=2).min(1) - self.scene.hazard_r
            hit |= (np.minimum(surface_distance(p[:, :2], self.ep.obst).min(1), gap) < m.r_drone) | (p[:, 2] < 0.05)
            goal |= np.linalg.norm(p[:, :2] - self.ep.goal[:, :2], axis=1) < 0.5
        dist = np.linalg.norm(self.ep.goal[:, :2] - self.P.x[:, :2], axis=1)
        r = (w["p"] * (self.dist - dist) - w["t"] - w["a"] * (a ** 2).sum(1)
             - w["f"] * (((self.u - u_task) / m.scale) ** 2).sum(1) + w["bonus"] * (goal & ~hit) - w["penalty"] * hit)
        self.dist = dist
        done = valid & (hit | goal)
        self.active &= ~done
        over = self.k * m.dt >= self.T or not self.active.any()
        info.update(valid=valid, u_task=u_task, u=self.u, hit=hit & valid, goal=goal & ~hit & valid, episode_over=over,
                    tilt=np.degrees(np.arccos(np.clip(body_z(self.P.x[:, 6:])[:, 2], -1, 1))))
        return self._observe(), np.where(valid, r, 0.0), done, info
