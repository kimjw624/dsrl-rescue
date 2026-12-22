#!/usr/bin/env python3
"""Vehicle constants of the unified filter from flight records (<flight>/flight.csv).

  python3 scripts/calibrate.py <flight.csv> [more.csv ...] [--config tarot650] [--quantile 0.95]

Prints the settings that this vehicle needs: `delay` goes into the YAML as it is, the others into its `filter` JSON.
  delay                dead time + lag of the measured roll / pitch rates (cross-check: the D with which the model
                       predicts best 0.6 s ahead of the measurement)
  x0_err               error of the predicted state z(t) against the state measured at t + D
  w_floor, delta_v     line through the residual push |d(t + D + tau) - d_hat(t)| against its age 1/lambda + D + tau
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import numpy as np  # noqa: E402

from dsrl_rescue.deploy.rate_response import fit_rate_response  # noqa: E402
from dsrl_rescue import POLICY, model as om  # noqa: E402
from dsrl_rescue.delay import CommandQueue, DelayAwareObserver, predict  # noqa: E402
from dsrl_rescue.fast import advance  # noqa: E402

STATE = ("px", "py", "pz", "vx", "vy", "vz", "qw", "qx", "qy", "qz")


def load(path: str):
    rows = [r for r in csv.DictReader(open(path)) if r["phase"] == "POLICY" and r["a_cmd"]]
    get = lambda keys: np.array([[float(r[k]) for k in keys] for r in rows])
    t = get(("t_policy",))[:, 0]; keep = np.r_[True, np.diff(t) > 1e-4]
    return t[keep], get(STATE)[keep], get(("a_cmd", "wx", "wy", "wz"))[keep]


def interp(t, X, s):
    out = np.stack([np.interp(s, t, X[:, j]) for j in range(X.shape[1])], -1)
    out[..., 6:10] /= np.linalg.norm(out[..., 6:10], axis=-1, keepdims=True)
    return out


def replay(m, t, X, U, D, gain, cap, leads):
    """Observer and predictor over the log. Returns z(t_k), d_hat(t_k), and the model state at each lead after z,
    driven by the commands that were really sent."""
    q = CommandQueue(U[:1], D); ob = DelayAwareObserver(m, gain, cap)
    full = CommandQueue(U[:1], D); full.t = [-np.inf, *t]; full.u = [U[:1], *[u[None] for u in U]]
    Z, Dh, F = [], [], []
    for k in range(len(t)):
        d = ob.update(X[k][None], t[k], q).copy()
        z = predict(m, X[k][None], q, d, t[k])
        Z.append(z[0]); Dh.append(d[0]); x, s, f = z, t[k] + D, []
        for L in np.diff(np.r_[0.0, leads]):
            for h, u in full.segments(s, s + L):
                n = max(int(np.ceil(h / m.dt - 1e-9)), 1)
                for _ in range(n):
                    x = advance(m, x, u, d, h / n)
            s += L; f.append(x[0])
        F.append(f); q.push(t[k], U[k][None])
    return np.array(Z), np.array(Dh), np.array(F)


def true_push(m, t, X, U, D, half=0.2):
    """Push averaged over [t - half, t + half]: velocity change minus what the acting thrust explains."""
    s = np.arange(t[0] + half + D, t[-1] - half, 0.02); fine = np.arange(t[0], t[-1], 0.01)
    xf = interp(t, X, fine)
    a = om.body_z(xf[:, 6:10]) * U[np.clip(np.searchsorted(t, fine - D, side="right") - 1, 0, len(t) - 1), :1]
    A = np.vstack([np.zeros(3), np.cumsum(a - [0, 0, m.gravity], 0) * 0.01])[:-1]
    at = lambda M, u: np.stack([np.interp(u, fine, M[:, j]) for j in range(3)], -1)
    return s, (at(xf[:, 3:6], s + half) - at(xf[:, 3:6], s - half) - at(A, s + half) + at(A, s - half)) / (2 * half)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+"); p.add_argument("--gain", type=float, default=2.0)
    p.add_argument("--cap", type=float, default=1.5); p.add_argument("--quantile", type=float, default=0.95)
    p.add_argument("--config", default="", help="name or path of the vehicle's YAML: its filter settings are kept in the output")
    a = p.parse_args(argv)
    m, _, _ = om.load_backup(POLICY)
    flown = [f for f in a.logs if any(r["phase"] == "POLICY" and r["a_cmd"] for r in csv.DictReader(open(f)))]
    for f in sorted(set(a.logs) - set(flown)):
        print(f"skipped, the controller never flew: {f}")
    if not flown:
        raise SystemExit("nothing to calibrate from")
    a.logs, logs = flown, [load(f) for f in flown]
    warm = 1.5 / a.gain                                               # skip the observer's start
    fits = []
    for f in a.logs:
        rows = [r for r in csv.DictReader(open(f)) if r["phase"] == "POLICY" and r["a_cmd"]]
        g = lambda ks: np.array([[float(r[k]) for k in ks] for r in rows])
        t = g(("t_policy",))[:, 0]; k = t >= 0.6                         # before that, PX4 may not have followed the rates yet
        r = fit_rate_response(t[k], g(("wx", "wy", "wz"))[k], g(("wx_meas", "wy_meas", "wz_meas"))[k])
        if r:
            fits.append(r["delay_s"] + r["tau_s"])
    print("dead time + rate lag per flight [s]:", np.round(fits, 3).tolist())
    scan = {}
    for D in np.arange(0.0, 0.201, 0.02):
        e = []
        for t, X, U in logs:
            _, _, F = replay(m, t, X, U, D, a.gain, a.cap, [0.6 - D])
            ok = (t > t[0] + warm) & (t + 0.6 < t[-1])
            e.append(np.linalg.norm(F[ok, 0, :2] - interp(t, X, t[ok] + 0.6)[:, :2], axis=1))
        scan[round(float(D), 2)] = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
    best = min(scan, key=scan.get)
    D = round(float(np.median(fits)), 2) if fits else best
    print("RMS horizontal error 0.6 s after the measurement [mm]:", {k: round(1e3 * v, 1) for k, v in scan.items()}, "best", best)
    err, taus, res = [], np.arange(0.0, 1.01, 0.1), []
    for t, X, U in logs:
        Z, Dh, _ = replay(m, t, X, U, D, a.gain, a.cap, [0.02])
        ok = (t > t[0] + warm) & (t + D < t[-1])
        Y = interp(t, X, t[ok] + D)
        dphi = np.linalg.norm(om.chart(Z[ok, 6:10]) - om.chart(Y[:, 6:10]), axis=1)
        err.append(np.c_[np.linalg.norm(Z[ok, :3] - Y[:, :3], axis=1), np.linalg.norm(Z[ok, 3:6] - Y[:, 3:6], axis=1), dphi])
        s, dt = true_push(m, t, X, U, D)
        for tau in taus:
            u = t[ok] + D + tau; k = u < s[-1]
            v = np.stack([np.interp(u[k], s, dt[:, j]) for j in range(3)], -1) - Dh[ok][k]
            res.append(np.c_[np.full(k.sum(), tau), np.linalg.norm(v[:, :2], axis=1)])
    err, res = np.concatenate(err), np.concatenate(res)
    x0 = np.quantile(err, a.quantile, axis=0)
    w = np.array([np.quantile(res[res[:, 0] == tau, 1], a.quantile) for tau in taus])
    age = 1 / a.gain + D + taus
    slope = max(np.polyfit(age, w, 1)[0], 0.0)
    floor = max(float((w - slope * age).max()), 0.0)
    print(f"{len(err)} starts from {len(logs)} flights; error of z(t) against x(t + D), {100 * a.quantile:g} %: "
          f"{x0[0]:.3f} m, {x0[1]:.3f} m/s, {x0[2]:.3f} rad")
    print("residual push by look-ahead [m/s^2]:", dict(zip(taus.round(1).tolist(), w.round(2).tolist())))
    new = {"x0_err": [round(float(v), 3) for v in x0], "w_floor": round(floor, 2), "delta_v": round(float(slope), 2)}
    if a.config:
        from rehearse import settings
        new = {**json.loads(settings(a.config, []).get("filter") or "{}"), **new}
    print(f"\nfor the YAML:\n    delay: {D}\n    filter: '{json.dumps(new)}'")


if __name__ == "__main__":
    main()
