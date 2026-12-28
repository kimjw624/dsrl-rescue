"""Closed-loop episodes of the rescue task: trees, moving obstacles, a target, delay, lag, noise and a push."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from dsrl_rescue.model import CylModel, body_z, step, surface_distance
from dsrl_rescue.nominal import Nominal, NominalConfig
from dsrl_rescue.config import RescueConfig
from dsrl_rescue.delay import CommandQueue, DelayAwareObserver, predict
from dsrl_rescue.filter import MODES, RescueFilter
from dsrl_rescue.seen import ALL_KNOWN, CameraConfig, Gaze, SimCamera
from dsrl_rescue.task import drive


# --------------------------------------------------------------------------- the simulated vehicle
@dataclass
class PlantConfig:
    ideal: bool = False
    substeps: int = 2
    delay_max: int = 2            # control steps (0..delay_max, per episode)
    tau_rate: tuple = (0.03, 0.08)
    tau_thrust: tuple = (0.02, 0.06)
    thrust_gain: tuple = (0.92, 1.08)
    rate_gain: tuple = (0.95, 1.05)
    wind: float = 0.0             # constant horizontal push, magnitude up to this [m/s^2] (0: not considered for now)
    gust: float = 0.0             # sinusoidal push amplitude [m/s^2]
    gust_freq: tuple = (0.05, 0.5)
    noise_p: float = 0.02         # estimate noise (standard deviations) [m]
    noise_v: float = 0.03         # [m/s]
    noise_att: float = 0.01       # [rad]


def _quat_step(q: np.ndarray, w: np.ndarray, h: float) -> np.ndarray:
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    qn = q + 0.5 * h * np.stack([-qx * wx - qy * wy - qz * wz, qw * wx - qz * wy + qy * wz,
                                 qz * wx + qw * wy - qx * wz, -qy * wx + qx * wy + qw * wz], 1)
    return qn / np.linalg.norm(qn, axis=1, keepdims=True)


class Plant:
    """The realistic vehicle (see the module); state x (E, 10) plus actual rates and thrust."""

    def __init__(self, m: CylModel, cfg: PlantConfig, x0: np.ndarray, seed: int = 0) -> None:
        self.m, self.cfg = m, cfg
        E = x0.shape[0]
        rng = np.random.default_rng(seed + 7919)
        self.rng = rng
        self.x = x0.copy()
        self.w = np.zeros((E, 3))
        self.a = np.full(E, m.gravity)
        ideal = cfg.ideal
        u = lambda lo_hi: rng.uniform(*lo_hi, E)
        self.delay = np.zeros(E, int) if ideal else rng.integers(0, cfg.delay_max + 1, E)
        self.tau_w = None if ideal else u(cfg.tau_rate)
        self.tau_a = None if ideal else u(cfg.tau_thrust)
        self.g_a = np.ones(E) if ideal else u(cfg.thrust_gain)
        self.g_w = np.ones(E) if ideal else u(cfg.rate_gain)
        th = rng.uniform(-np.pi, np.pi, E)
        mag = 0.0 if ideal else rng.uniform(0.0, cfg.wind, E)
        self.wind = np.stack([mag * np.cos(th), mag * np.sin(th), np.zeros(E)], 1)
        th2 = rng.uniform(-np.pi, np.pi, E)
        self.gust_dir = np.stack([np.cos(th2), np.sin(th2), np.zeros(E)], 1)
        self.gust_amp = 0.0 if ideal else cfg.gust
        self.gust_f = u(cfg.gust_freq)
        self.gust_ph = rng.uniform(0, 2 * np.pi, E)
        self.buf = np.tile(np.array([m.gravity, 0, 0, 0.0]), (E, int(cfg.delay_max) + 1, 1))
        self.t = 0.0
        self.a_max = np.inf

    def estimate(self) -> np.ndarray:
        if self.cfg.ideal:
            return self.x.copy()
        E, c = self.x.shape[0], self.cfg
        x = self.x.copy()
        x[:, 0:3] += c.noise_p * self.rng.normal(size=(E, 3))
        x[:, 3:6] += c.noise_v * self.rng.normal(size=(E, 3))
        dq = 0.5 * c.noise_att * self.rng.normal(size=(E, 3))
        q = x[:, 6:10]
        x[:, 6:10] = _quat_step(q, 2.0 * dq, 1.0)            # small random rotation
        return x

    def apply(self, u: np.ndarray, active: np.ndarray) -> None:
        m, c = self.m, self.cfg
        if c.ideal:
            self.x = np.where(active[:, None], step(m, self.x, u), self.x)
            self.t += m.dt
            return
        self.buf = np.roll(self.buf, 1, axis=1)
        self.buf[:, 0] = u
        ud = self.buf[np.arange(u.shape[0]), self.delay]
        a_cmd = np.minimum(np.clip(ud[:, 0], m.low[0], m.high[0]) * self.g_a, self.a_max)
        w_cmd = np.clip(ud[:, 1:4], m.low[1:], m.high[1:]) * self.g_w[:, None]
        h = m.dt / c.substeps
        x = self.x.copy()
        for _ in range(c.substeps):
            self.w += (h / self.tau_w)[:, None] * (w_cmd - self.w)
            self.a += (h / self.tau_a) * (a_cmd - self.a)
            q = x[:, 6:10]
            qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            zb = np.stack([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)], 1)
            push = self.wind + self.gust_amp * np.sin(2 * np.pi * self.gust_f * self.t + self.gust_ph)[:, None] * self.gust_dir
            acc = zb * self.a[:, None] - np.array([0, 0, m.gravity]) + push
            x[:, 0:3] += h * x[:, 3:6] + 0.5 * h * h * acc
            x[:, 3:6] += h * acc
            x[:, 6:10] = _quat_step(x[:, 6:10], self.w, h)
            self.t += h
        self.x = np.where(active[:, None], x, self.x)


# --------------------------------------------------------------------------- scenes
@dataclass
class Episodes:
    x0: np.ndarray         # (E, 10)
    goal: np.ndarray       # (E, 3)
    obst: np.ndarray       # (E, M, 4)


@dataclass(frozen=True)
class SceneConfig:
    length: float = 14.0             # start (0, 0) -> target (length, 0) [m]
    n_trees: tuple = (4, 7)
    tree_r: tuple = (0.15, 0.40)
    gap: float = 2.4                 # surface to surface
    half_width: float = 3.5
    n_hazards: int = 2
    hazard_r: float = 0.30
    behaviour: str = "cross"         # cross: heads for where the vehicle will be; wander; pursue
    z: float = 1.5


@dataclass(frozen=True)
class TrueVehicle:
    dead_steps: int = 3              # pure delay, 20 ms steps
    lag: float = 0.05                # body-rate and thrust lag [s]
    push: float = 0.5                # constant push [m/s^2], random direction
    gust: float = 0.15               # sinusoidal part
    gust_hz: tuple = (0.05, 0.2)
    noise: float = 1.0               # factor on the errors of the state estimate (PlantConfig.noise_*)
    a_max: float = np.inf            # the thrust acceleration it can deliver at most, whatever is commanded [m/s^2]


def make_scenes(s: SceneConfig, n: int, seed: int):
    rng = np.random.default_rng(seed)
    M = s.n_trees[1]
    trees = np.zeros((n, M, 4))
    for e in range(n):
        placed = []
        for _ in range(2000):
            if len(placed) == rng.integers(s.n_trees[0], M + 1) and len(placed) >= s.n_trees[0]:
                break
            if len(placed) == M:
                break
            r = rng.uniform(*s.tree_r)
            p = np.array([rng.uniform(2.5, s.length - 2.0), rng.uniform(-s.half_width, s.half_width)])
            if all(np.hypot(*(p - q[:2])) - r - q[2] >= s.gap for q in placed):
                placed.append(np.array([*p, r, 1.0]))
        trees[e, :len(placed)] = placed
    x0 = np.zeros((n, 10)); x0[:, 2] = s.z; x0[:, 6] = 1.0
    return Episodes(x0=x0, goal=np.tile([s.length, 0.0, s.z], (n, 1)), obst=trees), rng


class Hazards:
    """Moving obstacles that keep |v| <= v_c and |a| <= a_c. They ignore the trees (the harder case)."""

    def __init__(self, s: SceneConfig, c: RescueConfig, n: int, cruise: float, rng) -> None:
        self.s, self.c, self.rng, L = s, c, rng, s.n_hazards
        self.p = np.zeros((n, L, 2)); self.v = np.zeros((n, L, 2)); self.t_turn = rng.uniform(1, 3, (n, L))
        for j in range(L):
            x_meet = s.length * (j + rng.uniform(0.6, 1.3, n)) / (L + 1)
            side = rng.choice([-1.0, 1.0], n)
            t_meet = x_meet / (0.7 * cruise)
            sp = rng.uniform(0.5, 1.0, n) * c.v_c
            th = rng.uniform(-0.6, 0.6, n)
            d = np.stack([np.sin(th), -side * np.cos(th)], 1)
            t_lead = np.minimum(t_meet, 8.0)
            self.v[:, j] = sp[:, None] * d
            self.p[:, j] = np.stack([x_meet, 0 * x_meet], 1) - self.v[:, j] * t_lead[:, None]
            near = np.hypot(*self.p[:, j].T) < 3.0
            self.p[near, j, 1] += 3.0 * side[near]

    def step(self, x: np.ndarray, t: float, dt: float) -> None:
        c, a = self.c, np.zeros_like(self.v)
        if self.s.behaviour == "wander":
            turn = t > self.t_turn
            self.t_turn = np.where(turn, t + self.rng.uniform(1, 3, turn.shape), self.t_turn)
            th = self.rng.uniform(-np.pi, np.pi, turn.shape)
            self.a = np.where(turn[..., None], c.a_c * np.stack([np.cos(th), np.sin(th)], -1), getattr(self, "a", a))
            a = self.a
        elif self.s.behaviour == "pursue":
            to = x[:, None, :2] - self.p
            want = c.v_c * to / (np.linalg.norm(to, axis=2, keepdims=True) + 1e-9)
            a = (want - self.v) / dt
            a *= np.minimum(1.0, c.a_c / (np.linalg.norm(a, axis=2, keepdims=True) + 1e-9))
        self.v = self.v + dt * a
        self.v *= np.minimum(1.0, c.v_c / (np.linalg.norm(self.v, axis=2, keepdims=True) + 1e-9))
        self.p = self.p + dt * self.v

    def rows(self) -> np.ndarray:
        r = np.full(self.p.shape[:2] + (1,), self.s.hazard_r)
        return np.concatenate([self.p, self.v, r, np.ones_like(r)], 2)

    def measure(self, latency_rows: np.ndarray) -> np.ndarray:
        """The measurement the filter gets: hazard_latency old, with errors inside hazard_err."""
        z = latency_rows.copy()
        for a, b, e in ((0, 2, self.c.hazard_err[0]), (2, 4, self.c.hazard_err[1])):
            n = self.rng.normal(size=z[..., a:b].shape) * e / 2.5
            z[..., a:b] += n * np.minimum(1.0, e / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9))
        return z


def run(m: CylModel, actor, c: RescueConfig, *, scene=SceneConfig(), veh=TrueVehicle(), n=64, seed=0, cruise=1.0,
        T=40.0, use_d=True, use_delay=True, task=None, log=False, filt_cls=RescueFilter, truth=None,
        camera: CameraConfig | None = None, scan: float = 0.0, guard: bool = True,
        look: bool = True, follow_task: bool = False) -> dict:
    """use_d / use_delay switch the observer and the predictor off (ablation). truth: how the moving obstacles really
    behave (v_c, a_c, hazard_latency, hazard_err), if not as the filter's settings `c` assume. camera: the trees are known only from its
    pictures; scan: it looks around by this angle [deg] before the start; guard = False: the filter is not told what is unseen; look = False: the nose
    never turns."""
    truth = truth or c
    ep, rng = make_scenes(scene, n, seed)
    hz = Hazards(scene, truth, n, cruise, rng)
    pc = PlantConfig(delay_max=max(veh.dead_steps, 1), tau_rate=(veh.lag,) * 2, tau_thrust=(veh.lag,) * 2,
                     thrust_gain=(0.96, 1.04), rate_gain=(0.97, 1.03), gust=veh.gust, gust_freq=veh.gust_hz,
                     noise_p=0.02 * veh.noise, noise_v=0.03 * veh.noise, noise_att=0.01 * veh.noise)
    P = Plant(m, pc, ep.x0, seed + 11)
    P.delay[:] = veh.dead_steps; P.a_max = veh.a_max
    th = rng.uniform(-np.pi, np.pi, n)
    P.wind = veh.push * np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    cc = replace(c, past_speed=cruise, delay=c.delay if use_delay else 0.0)
    f = filt_cls(m, actor, cc)
    task = task or Nominal(m, NominalConfig(cruise=cruise, search=False))
    u = np.tile([m.gravity, 0, 0, 0.0], (n, 1))
    q = CommandQueue(u, cc.delay)
    ob = DelayAwareObserver(m, c.obs_gain, c.d_hat_max)
    lat = int(round(truth.hazard_latency / m.dt))
    eye = SimCamera(camera, ep.obst, ep.x0[:, :2], np.random.default_rng(seed + 23), scan) if camera else None
    gaze = Gaze(camera, m, n, follow_task=follow_task) if camera and look else None
    hist = [hz.rows()] * (lat + 1)
    active = np.ones(n, bool)
    out = {k: np.zeros(n, bool) for k in ("goal", "tree", "hazard", "floor")}
    clear = {k: np.full(n, 9.0) for k in ("tree", "hazard")}
    t_goal = np.full(n, np.nan); t_end = np.full(n, np.nan); modes = np.zeros((n, 3)); ends = np.zeros((n, 3)); dl = np.zeros(n); lp = None
    share = np.zeros(n); dw = np.zeros(n); up = u
    tilt = np.zeros(n); path = np.zeros(n); vmax = np.zeros(n); ms = []; rec = []; t_exp = np.full(n, -np.inf); covered = np.zeros(n, bool)
    for k in range(int(T / m.dt)):
        t = k * m.dt
        if k % c.hold == 0:
            x = P.estimate()
            d = ob.update(x, t, q).copy() if use_d else np.zeros((n, 3))
            z = predict(m, x, q, d, t)
            rows = hz.measure(hist[0]); trees = ep.obst
            if eye:
                trees, space = eye.step(P.x, x, active, c.hold * m.dt); f.unseen = space if guard else ALL_KNOWN
            if not active.all():                       # missions that are over: a hover in free air, which costs no time
                over, trees = ~active, trees.copy()
                z[over] = [0, 0, scene.z, 0, 0, 0, 1, 0, 0, 0]; d[over] = 0.0; trees[over] = 0.0; rows[over] = 0.0
            _, u, info = drive(task, f, z, ep.goal, trees, d, rows, t, gaze, eye and eye.space, c.hold * m.dt)
            q.push(t, u)
            modes[np.arange(n), info["mode"]] += active
            ends[np.arange(n), info["end"]] += active
            if lp is not None:
                dl += np.abs(info["lam"] - lp) * active
            lp = info["lam"]; ms.append(info["decide_ms"])
            share += lp * active; dw += np.abs(u[:, 1:] - up[:, 1:]).sum(1) * active; up = u
            t_exp = info["t_exp"]
            if log:
                rec.append({"t": t, "x": P.x.copy(), "z": z, "d": d.copy(), "hz": hz.rows(), "u": u.copy(), **info})
        P.apply(u, active)
        hz.step(P.x, t, m.dt)
        hist = hist[1:] + [hz.rows()]
        speed = np.linalg.norm(P.x[:, 3:5], axis=1); path += active * speed * m.dt; vmax = np.where(active, np.maximum(vmax, speed), vmax)
        ct = surface_distance(P.x[:, :2], ep.obst).min(1) - m.r_drone
        ch = (np.linalg.norm(P.x[:, None, :2] - hz.p, axis=2) - scene.hazard_r - m.r_drone).min(1, initial=9.0)
        clear["tree"] = np.where(active, np.minimum(clear["tree"], ct), clear["tree"])
        clear["hazard"] = np.where(active, np.minimum(clear["hazard"], ch), clear["hazard"])
        tilt = np.where(active, np.maximum(tilt, np.degrees(np.arccos(np.clip(body_z(P.x[:, 6:])[:, 2], -1, 1)))), tilt)
        ev = {"tree": ct < 0, "hazard": ch < 0, "floor": P.x[:, 2] < 0.05,
              "goal": np.linalg.norm(P.x[:, :2] - ep.goal[:, :2], axis=1) < 0.5}
        for key in ("tree", "hazard", "floor", "goal"):
            new = active & ev[key]
            out[key] |= new
            if key in ("tree", "hazard", "floor"):
                covered |= new & (t + m.dt <= t_exp)                 # a contact the certificate had excluded
            t_end[new] = t + m.dt
            if key == "goal":
                t_goal[new] = t + m.dt
            active &= ~new
        if not active.any():
            break
    tt = np.where(np.isnan(t_end), t + m.dt, t_end)                  # goal, contact or time-out
    r = {"n": n, **{k: float(v.mean()) for k, v in out.items()}, "contact_in_cert": float(covered.mean()),
         "t_goal": float(np.nanmean(t_goal)) if out["goal"].any() else None,
         "clear_tree_min": float(clear["tree"].min()), "clear_hazard_min": float(clear["hazard"].min()),
         "tilt_max": float(tilt.max()), "dlam_per_s": float((dl / tt).mean()), "decide_ms_med": float(np.median(ms)),
         **{f"mode_{k}": float(modes[:, i].sum() / modes.sum()) for i, k in enumerate(MODES)},
         "per_episode": {"goal": out["goal"].tolist(), "tree": clear["tree"].tolist(), "hazard": clear["hazard"].tolist(),
                         "lost_steps": modes[:, 2].tolist(), "hit_tree": out["tree"].tolist(), "hit_hazard": out["hazard"].tolist(),
                         "hit_floor": out["floor"].tolist(), "in_cert": covered.tolist(), "t": tt.tolist(), "tilt": tilt.tolist(), "path": path.tolist(), "vmax": vmax.tolist(),
                         "steps": modes.sum(1).tolist(), "share": (share / modes.sum(1)).tolist(),
                         "dlam_per_s": (dl / tt).tolist(), "drate_per_s": (dw / tt).tolist()}}
    r["timeout"] = 1.0 - r["goal"] - r["tree"] - r["hazard"] - r["floor"]
    if log:
        r["log"] = rec; r["scene"] = ep
    return r


def line(tag: str, r: dict) -> str:
    tg = "  -  " if r["t_goal"] is None else f"{r['t_goal']:5.1f}"
    return (f"{tag:34s} goal {100 * r['goal']:5.1f}%  tree {100 * r['tree']:4.1f}%  hazard {100 * r['hazard']:4.1f}%  "
            f"timeout {100 * r['timeout']:5.1f}%  t {tg}  min tree {r['clear_tree_min']:+.2f} hazard {r['clear_hazard_min']:+.2f}  "
            f"in-cert {100 * r['contact_in_cert']:.1f}%  lost {100 * r['mode_lost']:4.1f}%  comm {100 * r['mode_committed']:4.1f}%  tilt {r['tilt_max']:4.1f}  dlam {r['dlam_per_s']:.2f}")
