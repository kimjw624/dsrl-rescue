"""Phase II training environment: the learned residual of `task.py` with the unified filter in the loop.

    env = RescueEnv(m, actor, RescueConfig(), TaskConfig(), n=32)
    obs = env.reset()
    obs, reward, done, info = env.step(a)          # a (n, n_act) in [-1, 1], one decision = TaskConfig.repeat control steps
    # store (obs, a, reward, info["next_obs"], done) where info["valid"]

The policy sees the PREDICTED state z and the push estimate, so it needs no command history. The vehicle's delay, lag, push
and gains are drawn per mission. All n missions of an env start together; when the last one is over, step() starts new ones
(info["next_obs"] is the observation before that).

Reward of a decision, the sums running over its control steps while the mission lasts:
    progress [m] - w_t dt - w_f |(u - u_task) / scale|^2 dt - w_l [no certificate] dt - w_a |a - a_last|^2 - w_s |a|^2 - w_v (speed above 1.05 cruise)^2 dt
    - w_g (tilt above 12 deg)^2 dt
    + bonus (target reached) - penalty (contact)
Progress sums to the same total for every mission that arrives, so what counts is the time w_t.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from dsrl_rescue.config import RescueConfig
from dsrl_rescue.delay import CommandQueue, DelayAwareObserver, predict
from dsrl_rescue.filter import LOST, RescueFilter
from dsrl_rescue.model import CylModel, body_z, surface_distance
from dsrl_rescue.sim import Hazards, Plant, PlantConfig, SceneConfig, make_scenes
from dsrl_rescue.task import TaskCommand, TaskConfig, observe


@dataclass(frozen=True)
class Reward:
    time: float = 0.5            # w_t [1/s]
    filter: float = 0.2          # w_f [1/s]
    lost: float = 2.0            # w_l [1/s]
    change: float = 0.05         # w_a: calm commands
    size: float = 0.01           # w_s: small residuals unless they pay
    speed: float = 50.0          # w_v [s/m^2]: more than flying faster can earn
    tilt: float = 20.0           # w_g [1/(rad^2 s)]
    bonus: float = 2.0
    penalty: float = 10.0


SCENES = (dict(n_hazards=0), dict(n_hazards=0, n_trees=(8, 11), gap=2.2), dict(behaviour="cross"), dict(behaviour="wander"),
          dict(behaviour="cross", n_trees=(8, 11), gap=2.2), dict(behaviour="pursue"))


class RescueEnv:
    def __init__(self, m: CylModel, actor, c: RescueConfig, tc: TaskConfig = TaskConfig(), *, n=32, seed=0, cruise=1.0, T=40.0,
                 a_max=np.inf, push=1.2, gust=0.3, scenes=SCENES, first=0, reward: Reward = Reward(), use_filter=True) -> None:
        self.m, self.n, self.cruise, self.T, self.a_max, self.push, self.gust = m, n, cruise, T, a_max, push, gust
        self.c, self.tc, self.w, self.scenes = replace(c, past_speed=cruise), tc, reward, scenes
        self.seed, self.turn, self.use_filter = seed, first, use_filter
        self.command = TaskCommand(tc, m, cruise)
        self.filter = RescueFilter(m, actor, self.c)
        self.truth = replace(RescueConfig(variants=((9.0, 0.0),)), v_c=c.v_c, a_c=c.a_c)

    def reset(self) -> np.ndarray:
        self.seed += 1; self.turn += 1
        c, m, n = self.c, self.m, self.n
        rng = np.random.default_rng(self.seed)
        self.scene = SceneConfig(**self.scenes[self.turn % len(self.scenes)])
        self.ep, r2 = make_scenes(self.scene, n, self.seed)
        self.hz = Hazards(self.scene, self.truth, n, self.cruise, r2)
        self.P = Plant(m, PlantConfig(delay_max=4, tau_rate=(0.03, 0.08), tau_thrust=(0.03, 0.06), thrust_gain=(0.95, 1.05),
                                      rate_gain=(0.97, 1.03), gust=0.0, gust_freq=(0.05, 0.2)), self.ep.x0, self.seed)
        self.P.a_max = self.a_max
        self.P.delay[:] = rng.integers(1, 5, n)                        # 20 ... 80 ms dead time + the lag; the filter assumes c.delay
        self.P.gust_amp = rng.uniform(0, self.gust, (n, 1))
        th = rng.uniform(-np.pi, np.pi, n)
        self.P.wind = rng.uniform(0, self.push, (n, 1)) * np.stack([np.cos(th), np.sin(th), 0 * th], 1)
        self.u = np.tile([m.gravity, 0, 0, 0.0], (n, 1)); self.q = CommandQueue(self.u, c.delay)
        self.ob = DelayAwareObserver(m, c.obs_gain, c.d_hat_max); self.filter.reset()
        self.hist = [self.hz.rows()] * (int(round(c.hazard_latency / m.dt)) + 1)
        self.k, self.active = 0, np.ones(n, bool)
        self.a, self.share = np.zeros((n, self.tc.n_act)), np.ones(n)
        self.dist = np.linalg.norm(self.ep.goal[:, :2] - self.P.x[:, :2], axis=1)
        self._sense()
        return self._observe()

    def _sense(self) -> None:
        t = self.k * self.m.dt
        x = self.P.estimate()
        self.d = self.ob.update(x, t, self.q).copy()
        self.z = predict(self.m, x, self.q, self.d, t)
        self.rows, self.trees = self.hz.measure(self.hist[0]), self.ep.obst
        if not self.active.all():                                      # missions that are over: a hover in free air costs no time
            o = ~self.active; self.trees = self.trees.copy()
            self.z[o] = [0, 0, self.scene.z, 0, 0, 0, 1, 0, 0, 0]; self.d[o] = 0.0; self.trees[o] = 0.0; self.rows[o] = 0.0
        self.wish = self.command.wish(self.z, self.ep.goal, self.trees, self.rows)

    def _observe(self) -> np.ndarray:
        return observe(self.tc, self.m, self.z, self.ep.goal, self.trees, self.rows, self.d, self.a, self.share, self.wish)

    def step(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        m, c, w, n = self.m, self.c, self.w, self.n
        a, valid = np.clip(a, -1.0, 1.0), self.active.copy()
        r = -(w.change * ((a - self.a) ** 2).sum(1) + w.size * (a ** 2).sum(1)) * self.tc.repeat / 5.0
        self.a = a
        hit, goal, lost, dt = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n), c.hold * m.dt
        for j in range(self.tc.repeat):
            if j:
                self._sense()
            t = self.k * m.dt
            u_task, to = self.command(self.z, self.ep.goal, self.wish, self.d, a)
            if self.use_filter:
                self.u, info = self.filter.decide(self.z, u_task, self.d, self.trees, self.rows, t, self.ep.goal,
                                                  direction=to if self.tc.steer_escapes else None)
                self.share, no_cert = info["lam"], info["mode"] == LOST
            else:
                self.u, no_cert = u_task, np.zeros(n, bool)
            self.q.push(t, self.u)
            on = self.active.copy()
            for _ in range(c.hold):
                self.P.apply(self.u, self.active); self.hz.step(self.P.x, self.k * m.dt, m.dt); self.k += 1
                self.hist = self.hist[1:] + [self.hz.rows()]
                p = self.P.x
                gap = (np.linalg.norm(p[:, None, :2] - self.hz.p, axis=2) - self.scene.hazard_r).min(1, initial=9.0)
                bad = self.active & ((np.minimum(surface_distance(p[:, :2], self.ep.obst).min(1), gap) < m.r_drone) | (p[:, 2] < 0.05))
                there = self.active & ~bad & (np.linalg.norm(p[:, :2] - self.ep.goal[:, :2], axis=1) < 0.5)
                hit |= bad; goal |= there; self.active &= ~(bad | there)
            over = np.maximum(np.linalg.norm(self.P.x[:, 3:5], axis=1) - 1.05 * self.cruise, 0.0)
            lean = np.maximum(np.arccos(np.clip(body_z(self.P.x[:, 6:10])[:, 2], -1.0, 1.0)) - np.radians(12.0), 0.0)
            r -= on * dt * (w.time + w.filter * (((self.u - u_task) / m.scale) ** 2).sum(1) + w.lost * no_cert + w.speed * over ** 2 + w.tilt * lean ** 2)
            lost += on * no_cert
        dist = np.linalg.norm(self.ep.goal[:, :2] - self.P.x[:, :2], axis=1)
        r += (self.dist - dist) + w.bonus * goal - w.penalty * hit
        self.dist = dist
        done = valid & (hit | goal)                                    # a time-out is not an end: the learner bootstraps there
        self._sense()
        o2 = obs = self._observe()
        ended = self.k * m.dt >= self.T or not self.active.any()
        info = {"valid": valid, "next_obs": o2, "hit": hit, "goal": goal, "lost": lost, "ended": ended, "t": self.k * m.dt, "scene": self.turn % len(self.scenes)}
        if ended:
            info["time_out"] = self.active.copy()
            obs = self.reset()
        return obs, np.where(valid, r, 0.0), done, info
