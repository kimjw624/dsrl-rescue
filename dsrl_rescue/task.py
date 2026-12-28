"""Phase II: a learned residual on the nominal flight to the target (numpy, batched).

Two places to add it (`kind`):

  velocity   v_task = sat( v_nom + k_v v_cruise (a_1 e + a_2 e_perp) ),  the nominal velocity loop turns it into a command
  rates      u_task = clip( u_nom + k_u (u_max - u_min) / 2 a ),  thrust and body rates directly, as in DSRL

e points from the vehicle to the target; everything the policy sees or does is expressed in that frame, so one policy serves
every target direction. a = 0 is the nominal controller. sat keeps the commanded speed at or below the cruise speed: the
policy can choose another way or wait, but cannot win time by flying faster.

The safety filter does not depend on this policy. It gets the task command like any other, and certifies it or not.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from dsrl_rescue.model import CylModel, chart, surface_distance
from dsrl_rescue.nominal import Nominal, NominalConfig, velocity_command
from dsrl_rescue.seen import turned

FORMAT = "dsrl-rescue-task/1"
TREES, HAZARDS = 4, 2                            # the nearest ones in the observation
ACTIONS = {"velocity": 2, "rates": 4}


@dataclass(frozen=True)
class TaskConfig:
    kind: str = "velocity"
    repeat: int = 5                              # control steps per decision (5: 0.2 s); between them a is held
    gain_v: float = 1.5                          # k_v
    gain_u: float = 0.8                          # k_u: 0.8 moves the speed by up to about 1.3 m/s, enough to go sideways
    planner: bool = False                        # residual on the heading search (which predicts moving obstacles) instead of the
                                                 # straight flight
    sensing: float = 6.0                         # a tree is seen once its surface is this close [m]
    steer_escapes: bool = False                  # the filter's go-around escapes follow v_task, not the free direction
    share: bool = True                           # the observation has the task share the filter allowed last

    @property
    def n_act(self) -> int:
        return ACTIONS[self.kind]

    @property
    def n_obs(self) -> int:
        return 15 + 5 * TREES + 7 * HAZARDS + self.n_act + 1


def to_target(z: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(E, 2) unit vector to the target, (E,) distance."""
    d = goal[:, :2] - z[:, :2]
    L = np.sqrt((d ** 2).sum(1))
    return d / np.maximum(L, 1e-6)[:, None], L


def turn(e: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Components of the horizontal vectors v (E, ..., 2) along e and e_perp."""
    c, s = (e[:, i].reshape((-1,) + (1,) * (v.ndim - 2)) for i in (0, 1))
    return np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def back(e: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.stack([e[:, 0] * v[:, 0] - e[:, 1] * v[:, 1], e[:, 1] * v[:, 0] + e[:, 0] * v[:, 1]], -1)


def observe(c: TaskConfig, m: CylModel, z: np.ndarray, goal: np.ndarray, trees: np.ndarray, hazards: np.ndarray, d: np.ndarray,
            last: np.ndarray, share: np.ndarray, v_nom: np.ndarray) -> np.ndarray:
    """(E, n_obs). v_nom (E, 2): what the nominal controller wants [cruise speeds]. The obstacles come with the room that is left to them, so the drone's size is part of what is seen."""
    E = len(z)
    e, L = to_target(z, goal)
    out = np.zeros((E, c.n_obs))
    out[:, 0], out[:, 1] = np.minimum(L, 3.0) / 3.0, np.minimum(L, 15.0) / 15.0
    out[:, 2:4], out[:, 4], out[:, 5] = turn(e, z[:, 3:5]), z[:, 5], goal[:, 2] - z[:, 2]
    phi = chart(z[:, 6:10])
    out[:, 6:8], out[:, 8] = 3.0 * turn(e, phi[:, :2]), 3.0 * phi[:, 2]
    out[:, 9:11], out[:, 11] = turn(e, d[:, :2]), d[:, 2]
    out[:, 12], out[:, 13:15] = m.r_drone, turn(e, v_nom)
    def nearest(o: np.ndarray, gap: np.ndarray, on: np.ndarray, k: int) -> tuple:
        n = o.shape[1]
        i = np.argsort(np.where(on, gap, 1e3), axis=1, kind="stable")[:, :k]
        t = lambda a: np.take_along_axis(a, i.reshape(i.shape + (1,) * (a.ndim - 2)), 1)
        return t(o), t(gap), t(on), min(k, n)
    k0 = 15
    if trees.shape[1]:
        gap = surface_distance(z[:, :2], trees) - m.r_drone
        o, g, on, k = nearest(trees, gap, (trees[..., 3] > 0.5) & (gap + m.r_drone <= c.sensing), TREES)
        rel = turn(e, o[..., :2] - z[:, None, :2])
        f = np.concatenate([rel / 5.0, np.minimum(g, 3.0)[..., None] / 3.0, o[..., 2:3], np.ones_like(o[..., 3:])], -1) * on[..., None]
        out[:, k0:k0 + 5 * k] = f.reshape(E, -1)
    k0 += 5 * TREES
    if hazards.shape[1]:
        gap = np.sqrt(((hazards[..., :2] - z[:, None, :2]) ** 2).sum(-1)) - hazards[..., 4] - m.r_drone
        o, g, on, k = nearest(hazards, gap, (hazards[..., 5] > 0.5) & (gap <= 8.0), HAZARDS)
        rel, vel = turn(e, o[..., :2] - z[:, None, :2]), turn(e, o[..., 2:4])
        f = np.concatenate([rel / 5.0, vel, np.minimum(g, 5.0)[..., None] / 5.0, o[..., 4:5], np.ones_like(o[..., 5:])], -1) * on[..., None]
        out[:, k0:k0 + 7 * k] = f.reshape(E, -1)
    k0 += 7 * HAZARDS
    out[:, k0:k0 + c.n_act] = last
    out[:, -1] = share if c.share else 0.0
    return out


def mirror(c: TaskConfig) -> tuple[np.ndarray, np.ndarray]:
    """Signs of the observation and of the action when left and right are exchanged (for training on both)."""
    o = np.ones(c.n_obs)
    o[[3, 6, 8, 10, 14]] = -1.0                  # sideways speed, roll, yaw, sideways push, sideways nominal speed
    for i in range(TREES):
        o[15 + 5 * i + 1] = -1.0
    for i in range(HAZARDS):
        o[15 + 5 * TREES + 7 * i + np.array([1, 3])] = -1.0
    a = np.array([1.0, -1.0]) if c.kind == "velocity" else np.array([1.0, -1.0, 1.0, -1.0])
    o[15 + 5 * TREES + 7 * HAZARDS:-1] = a
    return o, a


class TaskCommand:
    """From the residual a (E, n_act) to the task command, at every control step."""

    def __init__(self, c: TaskConfig, m: CylModel, cruise: float) -> None:
        self.c, self.m = c, m
        self.nominal = Nominal(m, NominalConfig(cruise=cruise, search=c.planner, predict=c.planner))

    def wish(self, z: np.ndarray, goal: np.ndarray, trees: np.ndarray, hazards: np.ndarray) -> np.ndarray:
        """(E, 2) horizontal velocity of the nominal controller, in cruise speeds."""
        return self.nominal.heading(z, goal, trees, hazards) * np.clip(to_target(z, goal)[1] / max(self.nominal.cfg.arrive_dist, 1e-6), 0.0, 1.0)[:, None]

    def __call__(self, z: np.ndarray, goal: np.ndarray, wish: np.ndarray, d: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(u_task (E, 4), direction (E, 2) for the go-around escapes: v_task / v_cruise)"""
        n, k, m = self.nominal, self.nominal.cfg, self.m
        e, _ = to_target(z, goal)
        v = k.cruise * wish
        if self.c.kind == "velocity":
            v = v + self.c.gain_v * k.cruise * back(e, a)
            v = v * np.minimum(1.0, k.cruise / np.maximum(np.sqrt((v ** 2).sum(1)), 1e-6))[:, None]
        v_des = np.concatenate([v, (k.kz * (goal[:, 2] - z[:, 2]))[:, None]], 1)
        u = velocity_command(m, z, v_des, k.kv, k.katt, k.kyaw, k.tilt_max_deg, d)
        if self.c.kind == "rates":
            du = np.concatenate([a[:, :1], back(e, a[:, 1:3]), a[:, 3:]], 1)
            u = np.clip(u + self.c.gain_u * 0.5 * (m.high - m.low) * du, m.low, m.high)
        return u, v / max(k.cruise, 1e-6)


class LearnedTask:
    """A task policy for the simulator and the flight runtime: same call as `Nominal`, plus the moving obstacles. Without a folder:
    the nominal controller of `cfg` alone (a = 0). `share`: the task share of the filter's last decision, set by `drive`."""
    wants_hazards = True

    def __init__(self, m: CylModel, folder: str | Path | None, cruise: float = 1.0, cfg: TaskConfig | None = None) -> None:
        self.m, self.layers, self.meta, self.cfg = m, None, {}, cfg
        if folder is not None:
            p = Path(folder).expanduser()
            self.meta = json.loads((p / "task.json").read_text())
            if self.meta.get("format") != FORMAT:
                raise ValueError(f"{p}: not a {FORMAT} export")
            self.cfg = TaskConfig(**self.meta["config"])
            w = np.load(p / "task_weights.npz")
            self.layers = [(w[f"w{i}"].astype(np.float64), w[f"b{i}"].astype(np.float64)) for i in range(len(w.files) // 2)]
            if self.layers[0][0].shape[0] != self.cfg.n_obs or self.layers[-1][0].shape[1] != self.cfg.n_act:
                raise ValueError(f"{p}: the weights do not fit the observation of this version")
        self.command = TaskCommand(self.cfg, m, cruise)
        self.reset()

    def reset(self) -> None:
        self.k, self.a, self.share, self.direction = 0, None, None, None

    def act(self, o: np.ndarray) -> np.ndarray:
        for i, (w, b) in enumerate(self.layers):
            o = o @ w + b
            if i < len(self.layers) - 1:
                o = np.maximum(o, 0.0)
        return np.tanh(o)

    def __call__(self, z: np.ndarray, goal: np.ndarray, trees: np.ndarray, d: np.ndarray | None = None,
                 hazards: np.ndarray | None = None) -> np.ndarray:
        E = len(z)
        d = np.zeros((E, 3)) if d is None else d
        hazards = np.zeros((E, 0, 6)) if hazards is None else hazards
        if self.a is None or len(self.a) != E:
            self.k, self.a, self.share = 0, np.zeros((E, self.cfg.n_act)), np.ones(E)
        wish = self.command.wish(z, goal, trees, hazards)
        if self.layers is not None and self.k % self.cfg.repeat == 0:
            self.a = self.act(observe(self.cfg, self.m, z, goal, trees, hazards, d, self.a, self.share, wish))
        self.k += 1
        u, self.direction = self.command(z, goal, wish, d, self.a)
        return u

    def as_dict(self) -> dict:
        return {**asdict(self.cfg), "run": self.meta.get("run", "a = 0" if self.layers is None else ""), "cruise": self.command.nominal.cfg.cruise}


PLAN = TaskConfig(planner=True, steer_escapes=True)      # the heading search without learning, also steering the escapes


def drive(task, f, z: np.ndarray, goal: np.ndarray, trees: np.ndarray, d: np.ndarray, hazards: np.ndarray, t: float,
          gaze=None, seen=None, dt: float = 0.04) -> tuple:
    """One control step of any task policy with the filter `f`: (u_task, command, record of the decision). gaze, seen (seen.py): with a camera that
    does not see everything, the nose follows the way; everything below then works in the turned frame (commands are in the body frame)."""
    if gaze is not None:
        free = np.ones(len(z), bool) if gaze.last is None else gaze.last == 0
        f.turn_frame(gaze.update(z, goal, trees, seen, free, dt))
        if len(f.unseen.F):
            f.unseen = f.unseen._replace(turn=np.stack([np.cos(gaze.psi), np.sin(gaze.psi)], 1))
        z, goal, trees, d, hazards = turned(gaze.psi, z, goal, trees, d, hazards)
    u_task = task(z, goal, trees, d, hazards) if getattr(task, "wants_hazards", False) else task(z, goal, trees, d)
    steer = getattr(task.cfg, "steer_escapes", False) if hasattr(task, "cfg") else False
    if gaze is not None:
        u_task[:, 3] = np.clip(u_task[:, 3] + gaze.speed, f.m.low[3], f.m.high[3]); steer = steer and gaze.follow_task
    u, info = f.decide(z, u_task, d, trees, hazards, t, goal, **({"direction": task.direction} if steer else {}))
    if hasattr(task, "share"):
        task.share = info["lam"]
    if gaze is not None:
        gaze.last = info["mode"]
    return u_task, u, info


def save(folder: str | Path, c: TaskConfig, layers: list, meta: dict) -> None:
    p = Path(folder); p.mkdir(parents=True, exist_ok=True)
    np.savez(p / "task_weights.npz", **{f"{n}{i}": np.asarray(a, np.float32) for i, l in enumerate(layers) for n, a in zip("wb", l)})
    (p / "task.json").write_text(json.dumps({"format": FORMAT, "config": asdict(c), **meta}, indent=2) + "\n")
