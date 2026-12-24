#!/usr/bin/env python3
"""Phase III, offline part: what real flight logs say about the settings of the filter.

  pip install pyulog
  python3 scripts/phase3.py logs/*.ulg [--hover 0.731] [--delay 0.10] [--out phase3.json]

1. identify   delay (body-rate setpoint -> measured rate), thrust scale against battery voltage, mean push
2. replay     the residuals of each flight (push, rate-loop error, corrections of the state estimator) go through the
              tracking-error dynamics of the certified plan, from every moment of the flight:
                  e_{k+1} = A e_k - B K (e_k + noise) + dt [wp_k, d_k - d_hat, w_k],   no feedback for the first D seconds
              score of a start = largest |e| / tube over the plan. This needs no plan to have been flown.
3. tune       gain K of the plan's tracking law, on the same residuals (they do not depend on K), at a limited command size
4. calibrate  tube factor per axis = 1.1 x the largest of the flights' 99 % scores; tested by leaving one flight out

It reads any PX4 flight with some motion, in every mode; the filter need not have been on. It changes no setting by itself.
What a log cannot show is the error of the estimate itself (--noise): that needs RTK or motion capture as a reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]

import numpy as np  # noqa: E402

from dsrl_rescue import POLICY, model as om  # noqa: E402
from dsrl_rescue.config import RescueConfig  # noqa: E402
from dsrl_rescue.deploy.rate_response import fit_rate_response  # noqa: E402
from dsrl_rescue.model import load_backup  # noqa: E402
from dsrl_rescue.tube import build_tube, hover_model  # noqa: E402

TARGET, SAFETY = 0.99, 1.1


# ------------------------------------------------------------------------------------------------ the log
def load(path: str, hover: float | None, g: float, skip=(4.0, 5.0)) -> dict:
    """State and commands in the model's frames (north-west-up, forward-left-up), without take-off and landing."""
    from pyulog import ULog
    names = ("vehicle_local_position", "vehicle_attitude", "vehicle_rates_setpoint", "vehicle_angular_velocity",
             "battery_status", "vehicle_land_detected")
    u = ULog(path, list(names)); have = {d.name: d.data for d in reversed(u.data_list)}
    missing = [n for n in names if n not in have]
    if missing:
        raise SystemExit(f"{path}: topics not logged: {', '.join(missing)}")
    hover = hover or float(u.initial_parameters.get("MPC_THR_HOVER", 0.5))
    lp, at, rs, av, ba, ld = (have[n] for n in names)
    sec = lambda d, k="timestamp_sample": (d[k] if k in d else d["timestamp"]).astype(np.int64) / 1e6
    air = sec(ld, "timestamp")[ld["landed"] == 0]
    if len(air) < 2 or air[-1] - air[0] < sum(skip) + 8.0:
        raise SystemExit(f"{path}: less than 8 s in the air between take-off and landing")
    nwu = lambda d, k: np.stack([d[k[0]], -d[k[1]], -d[k[2]]], 1).astype(float)
    q = np.stack([at["q[0]"], at["q[1]"], -at["q[2]"], -at["q[3]"]], 1).astype(float)
    q *= np.cumprod(np.r_[1.0, np.where(np.sum(q[1:] * q[:-1], 1) < 0, -1.0, 1.0)])[:, None]
    U = np.stack([-rs["thrust_body[2]"] * g / hover, rs["roll"], -rs["pitch"], -rs["yaw"]], 1).astype(float)
    ok = np.isfinite(U).all(1)
    return dict(name=Path(path).stem, t0=air[0] + skip[0], t1=air[-1] - skip[1], hover=hover, tl=sec(lp), P=nwu(lp, "xyz"),
                V=nwu(lp, ("vx", "vy", "vz")), ta=sec(at), Q=q, tu=sec(rs, "timestamp")[ok], U=U[ok], tw=sec(av),
                W=nwu(av, ("xyz[0]", "xyz[1]", "xyz[2]")), tb=sec(ba, "timestamp"), volt=ba["voltage_v"].astype(float))


def residuals(d: dict, m, D: float, lam: float) -> dict:
    """The three residual channels on the model's time grid, in the heading frame."""
    dt = m.dt; s = np.arange(d["t0"], d["t1"], dt)
    it = lambda u, t, Y: np.stack([np.interp(u, t, Y[:, j]) for j in range(Y.shape[1])], 1)

    def pos(u):                                                  # cubic between the logged positions and velocities
        k = np.clip(np.searchsorted(d["tl"], u, side="right") - 1, 0, len(d["tl"]) - 2)
        h = (d["tl"][k + 1] - d["tl"][k])[:, None]; r = (u - d["tl"][k])[:, None] / h; P, V = d["P"], d["V"]
        return ((2*r**3 - 3*r**2 + 1) * P[k] + (r**3 - 2*r**2 + r) * h * V[k] + (3*r**2 - 2*r**3) * P[k+1] + (r**3 - r**2) * h * V[k+1])
    q = it(s, d["ta"], d["Q"]); q /= np.linalg.norm(q, axis=1, keepdims=True)
    v, vn = it(s, d["tl"], d["V"]), it(s + dt, d["tl"], d["V"])
    act = lambda u: d["U"][np.clip(np.searchsorted(d["tu"], u, side="right") - 1, 0, None)]
    U = np.mean([act(s - D + f * dt) for f in (.1, .3, .5, .7, .9)], 0)          # command at work during the step
    push = (vn - v) / dt - (om.body_z(q) * U[:, :1] - [0, 0, m.gravity])
    rate = it(s + dt / 2, d["tw"], d["W"]) - U[:, 1:]
    pull = (pos(s + dt) - pos(s)) / dt - (v + vn) / 2                            # position corrected by the estimator
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    cy, sy = np.cos(yaw), np.sin(yaw)
    head = lambda a: np.stack([cy * a[:, 0] + sy * a[:, 1], cy * a[:, 1] - sy * a[:, 0], a[:, 2]], 1)
    push, pull = head(push), head(pull)
    hat = np.zeros_like(push); hat[0] = push[:100].mean(0); a = np.exp(-lam * dt)
    for i in range(1, len(s)):
        hat[i] = a * hat[i - 1] + (1 - a) * push[i - 1]
    bz = om.body_z(q); up = np.sum((it(s, d["tl"], d["V"]) * 0 + (vn - v) / dt + [0, 0, m.gravity]) * bz, 1)
    return dict(s=s, push=push, rate=rate, pull=pull, hat=hat, thrust=float(np.median(up) / np.median(U[:, 0])))


# ------------------------------------------------------------------------------------------------ the replay
def replay(m, r: dict, K: np.ndarray, D: float, steps: int, hold: int, noise, every=2, seed=0, use=("push", "rate", "pull")):
    """(starts, steps + 1, 3) horizontal, height and speed error of a plan made at every moment; rms of its rate commands."""
    A, B = hover_model(m); nd = int(round(D / m.dt)); k = np.arange(50, len(r["s"]) - nd - steps - 1, every); n = len(k)
    rng = np.random.default_rng(seed); nz = lambda: np.concatenate([x * rng.normal(size=(n, 3)) for x in noise], 1)
    e, u, out, sq = -nz(), np.zeros((n, 4)), np.zeros((n, steps + 1, 3)), 0.0
    for i in range(nd + steps + 1):
        j = i - nd
        if j >= 0:
            out[:, j] = np.stack([np.hypot(e[:, 0], e[:, 1]), np.abs(e[:, 2]), np.hypot(e[:, 3], e[:, 4])], 1)
            if j % hold == 0:
                u = -(e + (nz() if j else 0.0)) @ K.T; sq += np.mean(u[:, 1] ** 2 + u[:, 2] ** 2)
        if i < nd + steps:
            w = np.zeros((n, 9))
            if "pull" in use: w[:, :3] = r["pull"][k + i]
            if "push" in use: w[:, 3:6] = r["push"][k + i] - r["hat"][k]
            if "rate" in use: w[:, 6:] = r["rate"][k + i]
            e = e @ A.T + (u @ B.T if j >= 0 else 0.0) + m.dt * w
    return out, float(np.sqrt(sq / (steps // hold + 1)))


def scores(e: np.ndarray, T) -> np.ndarray:
    """(starts, 3) largest ratio to the tube over the plan: horizontal, height, speed."""
    return np.stack([(e[..., i] / c[:e.shape[1]]).max(1) for i, c in enumerate((T.p, T.z, T.v))], 1)


def tune_gain(m, R: list, D: float, steps: int, hold: int, noise, limit: float):
    """LQR weights (position, velocity, tilt) with the smallest 99 % horizontal error, command size at most `limit` x now."""
    from scipy.linalg import solve_discrete_are
    from scipy.optimize import minimize
    A, B = hover_model(m); q0, r0 = (np.array(m.settings[k], float) for k in ("lqr_q", "lqr_r"))

    def gain(x):
        q = q0.copy()
        for i, a in zip((0, 3, 6), x): q[[i, i + 1]] *= np.exp(a)
        P = solve_discrete_are(A, B, np.diag(q), np.diag(r0)); return np.linalg.solve(np.diag(r0) + B.T @ P @ B, B.T @ P @ A)

    def judge(K):
        o = [replay(m, r, K, D, steps, hold, noise, every=20) for r in R]
        return np.array([(np.quantile(e[..., 0].max(1), TARGET), u) for e, u in o])
    now = judge(m.K)
    cost = lambda x: (lambda a: a[0] + 5 * max(0.0, a[1] - limit))((judge(gain(x)) / now).mean(0)) + .002 * np.sum(np.square(x))
    o = minimize(cost, np.zeros(3), method="Nelder-Mead", options=dict(maxfev=90, initial_simplex=np.vstack([np.zeros(3), .8 * np.eye(3)])))
    return gain(o.x)


# ------------------------------------------------------------------------------------------------ report
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+"); ap.add_argument("--hover", type=float, help="thrust setpoint that gives 1 g (default: MPC_THR_HOVER)")
    ap.add_argument("--delay", type=float, help="use this delay instead of the identified one [s]")
    ap.add_argument("--noise", type=float, nargs=3, default=(.02, .03, .01), metavar=("P", "V", "ATT"), help="error of the state estimate (1 sigma: m, m/s, rad)")
    ap.add_argument("--rate", type=float, default=1.5, help="size of the tracking commands allowed to the tuned gain, relative to now")
    ap.add_argument("--out", default="phase3.json"); a = ap.parse_args()
    m, _, _ = load_backup(POLICY); c = RescueConfig(); L = [load(p, a.hover, m.gravity) for p in a.logs]; n = len(L)
    fit = [fit_rate_response(d["tu"][s], d["U"][s, 1:], np.stack([np.interp(d["tu"][s], d["tw"], d["W"][:, j]) for j in range(3)], 1), max_delay=.4)
           for d in L for s in [(d["tu"] > d["t0"]) & (d["tu"] < d["t1"]) & np.r_[True, np.diff(d["tu"]) > 1e-4]]]
    found = [f["delay_s"] + f["tau_s"] for f in fit if f]
    if not found and a.delay is None: raise SystemExit("the body rates hardly vary in these logs: give --delay")
    D = a.delay or float(np.ceil(100 * np.median(found) - 1e-6) / 100)          # rounded up: too long is harmless, too short is not
    c = RescueConfig(delay=D); T0 = build_tube(m, c); steps = len(T0.p) - 1
    R = [residuals(d, m, D, c.obs_gain) for d in L]
    print("flight                         in the air  battery   delay   thrust scale  mean push  largest 99 % plan error [mm]: push / rate loop / estimator / all")
    for d, f, r in zip(L, fit, R):
        one = lambda *u: 1e3 * np.quantile(replay(m, r, m.K, D, steps, c.hold, (0, 0, 0), use=u)[0][..., 0].max(1), TARGET)
        v = np.interp(r["s"], d["tb"], d["volt"]).mean()
        print(f"{d['name'][-28:]:28s} {r['s'][-1] - r['s'][0]:8.0f} s {v:8.1f} V {f['delay_s'] + f['tau_s'] if f else np.nan:7.3f} s {r['thrust']:10.3f} "
              f"{np.linalg.norm(r['push'][:, :2].mean(0)):10.2f} m/s2     {one('push'):6.0f} / {one('rate'):4.0f} / {one('pull'):4.0f} / {one('push', 'rate', 'pull'):4.0f}")
    V = np.array([np.interp(r["s"], d["tb"], d["volt"]).mean() for r, d in zip(R, L)]); kT = np.array([r["thrust"] for r in R])
    line = np.polyfit(V - 22.5, kT, 1) if n >= 3 and np.ptp(V) > .5 else None
    if line is not None: print(f"thrust scale = {line[1]:.3f} + {line[0]:.3f} (U - 22.5 V), largest miss {np.abs(np.polyval(line, V - 22.5) - kT).max():.3f}")
    K = tune_gain(m, R, D, steps, c.hold, a.noise, a.rate); res = {}
    for tag, G in (("gain now", m.K), ("tuned gain", K)):
        old, m.K = m.K, G; T = build_tube(m, c)
        E = [replay(m, r, G, D, steps, c.hold, a.noise, seed=i)[0] for i, r in enumerate(R)]; m.K = old
        S = [scores(e, T) for e in E]; q = np.array([np.quantile(s, TARGET, axis=0) for s in S]); g = SAFETY * q.max(0)
        loo = [100 * np.mean((S[i] <= SAFETY * np.delete(q, i, 0).max(0)).all(1)) for i in range(n)] if n > 1 else []
        print(f"\n{tag}: tube of the settings after 1 s {1e3 * T.p[-1]:.0f} mm horizontal, {1e3 * T.z[-1]:.0f} mm height")
        for d, x in zip(L, q): print(f"  {d['name'][-28:]:28s} factor needed (99 % of the plans): horizontal {x[0]:.2f}  height {x[1]:.2f}  speed {x[2]:.2f}")
        print(f"  factor to use (largest x {SAFETY}): horizontal {g[0]:.2f}  height {g[1]:.2f}  speed {g[2]:.2f}  -> {1e3 * g[0] * T.p[-1]:.0f} mm and {1e3 * g[1] * T.z[-1]:.0f} mm after 1 s")
        if loo: print("  a flight left out: share of its plans inside the tube set by the others [%]: " + ", ".join(f"{x:.1f}" for x in loo))
        res[tag] = dict(K=np.asarray(G).tolist(), factor=dict(zip(("horizontal", "height", "speed"), g.round(3).tolist())))
    print(f"\n{n} flights: a new flight like these keeps its own 99 % score below the largest one here with probability at least {n}/{n + 1} = {100 * n / (n + 1):.0f} % (19 flights: 95 %)")
    json.dump(dict(delay=D, thrust_line=None if line is None else line.tolist(), flights=[d["name"] for d in L], **res), open(a.out, "w"), indent=1)
    print("written:", a.out)


if __name__ == "__main__":
    main()
