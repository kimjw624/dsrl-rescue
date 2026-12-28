#!/usr/bin/env python3
"""Checks of the filter: all of them after an install or a change, or one with --only NAME.

  lemma      the predicted state obeys the delay-free model with |w| <= delta_v (1/lambda + D)
  queue      segment bookkeeping of the command queue against a brute-force lookup
  kernel     compiled certificate = an independent numpy implementation, row by row
  tube       share of flown plans (delayed, disturbed vehicle) that stay inside the tube
  hover      holding the anchor: the hover set is invariant without a push, and rho_xy + tube holds with one
  smooth     the recovery law does not chatter
  timing     decision time on this machine
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from dsrl_rescue import POLICY, model as om  # noqa: E402
from dsrl_rescue.nominal import Nominal, NominalConfig, rotation  # noqa: E402
from dsrl_rescue import kernel as K  # noqa: E402
from dsrl_rescue.config import RescueConfig  # noqa: E402
from dsrl_rescue.delay import CommandQueue, DelayAwareObserver, predict  # noqa: E402
from dsrl_rescue.fast import advance  # noqa: E402
from dsrl_rescue.filter import RescueFilter  # noqa: E402
from dsrl_rescue.sim import Hazards, Plant, PlantConfig, SceneConfig, make_scenes  # noqa: E402
from dsrl_rescue.tube import build_tube  # noqa: E402


def random_states(rng, n, speed=1.2, tilt=0.2):
    x = np.zeros((n, 10))
    x[:, :2] = rng.uniform(-1, 1, (n, 2)); x[:, 2] = rng.uniform(1.0, 2.5, n)
    x[:, 3:6] = rng.uniform(-speed, speed, (n, 3)) * [1, 1, 0.3]
    rv = rng.uniform(-tilt, tilt, (n, 3)); a = np.linalg.norm(rv, axis=1, keepdims=True) + 1e-12
    x[:, 6:7] = np.cos(a / 2); x[:, 7:] = np.sin(a / 2) * rv / a
    return x


def check_lemma(m, actor, c):
    """z[k+1] - F(z[k], u[k], d_hat[k]) is the residual w dt; run at 1 ms so that the Euler error is negligible."""
    rng, h, worst = np.random.default_rng(0), 1e-3, []
    for D, lam, dv in ((0.0, 20.0, 0.5), (0.06, 20.0, 0.5), (0.12, 20.0, 0.5), (0.12, 5.0, 0.5), (0.12, 2.0, 0.2)):
        dirn = rng.normal(size=3); dirn /= np.linalg.norm(dirn)
        w0 = dv / 0.5                                                # d = 0.5 sin(w0 t): |d'| <= dv
        i0, n, nd = int(6.0 / lam / h), int((6.0 / lam + np.pi / w0) / h), int(round(D / h))
        tt = np.arange(n + nd + 2) * h
        U = np.stack([9.81 + np.sin(2.1 * tt), 0.6 * np.sin(3.3 * tt + 1), 0.6 * np.sin(2.7 * tt), 0.2 * np.sin(tt)], 1)
        F = lambda x, u, d: advance(m, x[None], u[None], d[None], h)[0]
        x = np.r_[0, 0, 1.5, 0, 0, 0, 1, 0, 0, 0.0]; xi = x[3:6].copy()
        w_max, keep = 0.0, None
        for i in range(n):
            dh = lam * (x[3:6] - xi)
            if i >= i0 and i % 50 in (0, 1):
                z = x.copy()
                for j in range(nd):
                    z = F(z, U[i + j], dh)
                if i % 50 == 0:
                    keep = (z, dh)
                elif keep is not None:
                    w_max = max(w_max, np.linalg.norm((z - F(keep[0], U[i - 1 + nd], keep[1]))[3:6]) / h)
            xi = xi + h * (om.body_z(x[6:]) * U[i, 0] - [0, 0, m.gravity] + dh)
            x = F(x, U[i], 0.5 * np.sin(w0 * i * h) * dirn)
        bound = dv * (1 / lam + D)
        worst.append(w_max / bound)
        print(f"  D {D:.2f} s  lambda {lam:4.0f}  delta_v {dv}: residual {w_max:.4f}  bound {bound:.4f}  ratio {w_max / bound:.3f}")
    return max(worst) <= 1.02


def check_queue(m, actor, c):
    rng = np.random.default_rng(1)
    bad = 0
    for _ in range(200):
        D = rng.uniform(0.0, 0.2)
        q = CommandQueue(np.zeros((1, 4)), D)
        ts = np.cumsum(rng.choice([0.03, 0.04, 0.05], 12))
        for i, t in enumerate(ts):
            q.push(t, np.full((1, 4), i + 1.0))
        t0 = ts[-1]; seg = q.segments(t0, t0 + D)
        bad += abs(sum(L for L, _ in seg) - D) > 1e-9
        s = t0
        for L, u in seg:
            mid = s + 0.5 * L                                         # brute force: the last command issued before mid - D
            j = np.searchsorted(ts, mid - D, side="right")
            bad += abs(u[0, 0] - j) > 1e-9
            s += L
    print(f"  200 random queues, {bad} errors")
    return bad == 0


# ------------------------------------------------------------------------------- independent certificate (plain numpy)
def reference(m, actor, f, z, lam, u_task, var, view, trees, hz, age, d, mu, h_end, a_e, to):
    """One row of the certificate, written from the equations only (no shared code with kernel.py)."""
    c, T, H, M, norm = f.cfg, f.tube, f.H, f.M, np.linalg.norm
    trees, hz = trees[trees[:, 3] > 0.5], hz[hz[:, 5] > 0.5]
    stop = lambda s: s * c.react + s * s / (2 * a_e)

    def h_of(x, ag):
        h, e = [], []
        for p, r, vc in [(k[:2], k[2], 0.0) for k in trees] + [(k[:2] + k[2:4] * ag, k[4], c.v_c) for k in hz]:
            R = norm(x[:2] - p); e.append((x[:2] - p) / R)
            h.append(R - r - m.r_drone - stop(max(vc - e[-1] @ x[3:5], 0.0)))
        if not h:
            return K.BIG, np.array([1.0, 0.0])
        w = np.exp(-(np.clip(h, -10, 10) - min(h)) / K.SOFT)
        return min(h), w @ np.array(e) / w.sum()

    def law(x, ag):
        h, e = h_of(x, ag)
        inb = om.margins(m, x, f_trees, c.margin + c.fresh_margin, d)[1] >= 0
        u = om.lqr_action(m, x, None, d) if inb else actor(x[None], view[None], None, d[None])[0]
        sp, an, past = c.variants[var]; an = np.radians(an)
        sig = 1.0 if past else np.clip((c.h_off - h) / (c.h_off - c.h_on), 0, 1)
        if sig <= 0:
            return u
        reach = c.past_push if past else c.push_dist
        if past:
            e, sp = to, min(sp, c.past_speed)
        w = np.array([np.cos(an) * e[0] - np.sin(an) * e[1], np.sin(an) * e[0] + np.cos(an) * e[1]])
        a = om.anchor(m, x, None, d)[:2]
        for k in trees:
            g = norm(a - k[:2]) - k[2] - m.rho_xy - m.r_drone
            w = w + np.clip((reach - g) / reach, 0, 1) * (a - k[:2]) / norm(a - k[:2])
        v = np.r_[sp * w / max(norm(w), 1.0), 1.5 * max(m.z_floor + c.z_min_escape - x[2], 0.0)]
        F = c.k_vel * (v - x[3:6]) - d + [0, 0, m.gravity]
        F[:2] *= min(1.0, f.a_max / norm(F[:2]))
        Rm = rotation(x[6:]); zb = Rm[:, 2]
        om_ = c.k_att * Rm.T @ np.cross(zb, F / norm(F)); om_[2] -= c.k_yaw * np.arctan2(Rm[1, 0], Rm[0, 0])
        return np.clip((1 - sig) * u + sig * np.clip(np.r_[F @ zb, om_], m.low, m.high), m.low, m.high)

    def gap_h(p, ag, ks=None):
        g = [max(norm(p - k[:2] - k[2:4] * ag) - c.hazard_err[0] - c.hazard_err[1] * ag - 0.5 * c.a_c * ag ** 2,
                 norm(p - k[:2]) - c.hazard_err[0] - c.v_c * ag) - k[4] for k in (hz if ks is None else ks)]
        return min(g, default=K.BIG)

    gap_t = lambda p: min((norm(p - k[:2]) - k[2] for k in trees), default=K.BIG)
    f_trees = np.vstack([trees, np.zeros((1, 4))])
    x = z.copy()
    u = np.clip(lam * u_task + (1 - lam) * law(x, age), m.low, m.high)
    first = u.copy()
    for i in range(1, M + 1):
        x = om.step(m, x, u, d)
        ag = age + i * m.dt
        if min(min(x[2] - m.z_floor, c.z_max - m.r_drone - x[2]) - T.z[i],
               min(gap_t(x[:2]), gap_h(x[:2], ag)) - m.r_drone - mu - T.p[i]) < 0:
            return first, 0, i - 1
        if i % H:
            continue
        r = om.rvec(x, d, m); a = om.anchor(m, x, r)
        rd = m.rho_xy * (np.sqrt(r @ m.S @ r / m.c_B) if c.tight_hover else 1.0) + m.r_drone + mu + T.hp
        if (r @ m.S @ r <= m.c_B and a[2] - m.z_ext - m.z_floor - T.hz >= 0 and gap_t(a[:2]) >= rd
                and all(gap_h(a[:2], age + j * m.dt) >= rd for j in range(i, M + 1))
                and gap_h(a[:2], age + M * m.dt) - rd - stop(c.v_c) >= 0):
            return first, 1, M
        if i == M and a_e >= c.a_evade_min:
            h = min((norm(x[:2] - k[:2]) - k[2] - m.r_drone - T.p[i]
                     - stop(max(-(x[:2] - k[:2]) @ x[3:5] / norm(x[:2] - k[:2]), 0) + T.v[i]) for k in trees), default=K.BIG)
            for k in hz:
                q = x[:2] - k[:2] - k[2:4] * ag
                h = min(h, gap_h(x[:2], ag, [k]) - m.r_drone - T.p[i] - stop(max(c.v_c - q @ x[3:5] / norm(q), 0) + T.v[i]))
            sv = norm(x[3:5]); halt = x[:2] + x[3:5] * (c.react + sv / (2 * a_e))
            pts = x[:2] + np.linspace(0, 1, 4001)[:, None] * (halt - x[:2]); rb = m.r_drone + mu + T.p[i]
            for k in trees:
                h = min(h, (norm(pts - k[:2], axis=1) - k[2]).min() - rb, norm(halt - k[:2]) - k[2] - m.rho_xy - rb)
            if h >= h_end:
                return first, 2, M
        u = law(x, ag)
    return first, 0, M


def check_kernel(m, actor, c, n=300):
    """Twice: the real settings, and thin margins so that every kind of ending occurs."""
    thin = RescueConfig.from_dict({**c.as_dict(), "use_tube": False, "fixed_margin": 0.0, "horizon": 0.6, "a_c": 0.1,
                                   "v_c": 0.6, "hazard_err": (0.0, 0.0), "delta_v": 0.05, "w_floor": 0.0, "margin": 0.0})
    return all([compare_kernel(m, actor, c, n, 3), compare_kernel(m, actor, thin, 2 * n, 4)])


def compare_kernel(m, actor, c, n, seed):
    rng = np.random.default_rng(seed)
    f = RescueFilter(m, actor, c)
    z = random_states(rng, n)
    trees = np.zeros((n, 5, 4)); hz = np.zeros((n, 2, 6))
    trees[..., :2] = rng.uniform(-5, 5, (n, 5, 2)); trees[..., 2] = rng.uniform(0.15, 0.5, (n, 5))
    trees[..., 3] = rng.random((n, 5)) < 0.7
    hz[..., :2] = rng.uniform(-5, 5, (n, 2, 2)); hz[..., 2:4] = rng.uniform(-0.6, 0.6, (n, 2, 2))
    hz[..., 4] = 0.3; hz[..., 5] = rng.random((n, 2)) < 0.6
    d = rng.uniform(-0.6, 0.6, (n, 3)); lam = rng.choice(c.blends, n)
    ut = np.c_[rng.uniform(8, 12, n), rng.uniform(-1, 1, (n, 3))]; var = rng.integers(0, len(c.variants), n)
    view = om.local_view(m, z, trees, c.obstacle_range); age = np.full(n, 0.17)
    mu = np.full(n, 0.05); he = np.full(n, 0.1); a_e = f.braking_credit(d)
    to = rng.uniform(-1, 1, (n, 2)); to /= np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1.0)
    U = np.zeros((n, 4)); end = np.zeros(n, np.int64); ns = np.zeros(n, np.int64); sl = np.zeros(n); h = np.zeros(n)
    K.certify(z, lam, ut, var, view, trees, hz, age, d, mu, he, a_e, to, c.a_evade_min, f.H, f.N, False, f.V, f.Q,
              f.L, f.tube, f.unseen, np.arange(n), U, end, ns, sl, h)
    bad, du = 0, 0.0
    for i in range(n):
        u, e, s = reference(m, actor, f, z[i], lam[i], ut[i], var[i], view[i], trees[i], hz[i], age[i], d[i], mu[i],
                            he[i], a_e[i], to[i])
        du = max(du, np.abs(u - U[i]).max())
        bad += (e != end[i]) or (e == 0 and s != ns[i])
    print(f"  {n} rows: {bad} different verdicts, first command within {du:.1e}; endings "
          f"none/hover/brake = {np.bincount(end, minlength=3).tolist()}")
    return bad == 0 and du < 1e-5


# ------------------------------------------------------------------------------- tube coverage
def flown_plans(m, actor, c, n=1024, seed=5, push=0.5, gust=0.15, dead=3, lag=0.05):
    """Fly the task policy for 2.4 s, store one recovery trajectory, then track it to its end without new decisions
    on the delayed and disturbed vehicle. Returns |true state - stored state| per model step."""
    rng = np.random.default_rng(seed)
    f = RescueFilter(m, actor, c)
    ep, r2 = make_scenes(SceneConfig(), n, seed)
    hz = Hazards(SceneConfig(), c, n, 1.0, r2)
    x0 = random_states(rng, n, 0.8, 0.1); x0[:, 0] = rng.uniform(1, 11, n); x0[:, 1] = rng.uniform(-2.5, 2.5, n)
    P = Plant(m, PlantConfig(delay_max=dead, tau_rate=(lag, lag), tau_thrust=(lag, lag), thrust_gain=(0.96, 1.04),
                             rate_gain=(0.97, 1.03), gust=gust, gust_freq=(0.05, 0.2)), x0, seed)
    P.delay[:] = dead
    th = rng.uniform(-np.pi, np.pi, n); P.wind = push * np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    task = Nominal(m, NominalConfig(search=False))
    q = CommandQueue(np.tile([m.gravity, 0, 0, 0.0], (n, 1)), c.delay)
    ob = DelayAwareObserver(m, c.obs_gain, c.d_hat_max)
    k0, lead, on, true = 120, int(round(c.delay / m.dt)), np.ones(n, bool), []
    far = np.zeros((n, 2, 6))
    pick = (len(c.blends) - 1) * f.nv + rng.integers(0, f.nv, n)                  # a random pure recovery each
    for k in range(k0 + lead + f.M + 1):
        t = k * m.dt
        if k >= k0 + lead:
            true.append(P.x.copy())
        if k % c.hold == 0:
            x = P.estimate(); d = ob.update(x, t, q).copy(); z = predict(m, x, q, d, t)
            if k < k0:
                u = task(z, ep.goal, ep.obst, d)
            elif k == k0:
                f.decide(z, task(z, ep.goal, ep.obst, d), d, ep.obst, hz.rows(), t, ep.goal)       # sets f.plan up
                data = (z, om.local_view(m, z, ep.obst, c.obstacle_range), ep.obst, hz.rows(),
                        np.full(n, c.hazard_latency + c.delay), d, f.braking_credit(d), f.towards(z, ep.goal, ep.obst))
                u = f._rollouts(data, np.zeros((n, 4)), pick[:1], full=True)[0][:, 0]
                for v in range(f.nv):
                    s = pick == (len(c.blends) - 1) * f.nv + v
                    u[s] = f._rollouts(tuple(a[s] for a in data), np.zeros((s.sum(), 4)),
                                       np.array([(len(c.blends) - 1) * f.nv + v]), full=True)[0][:, 0]
                f._store(np.arange(n), data, u, pick, t)
                f.plan.m_hover[:] = f.M + 1                                        # the whole trajectory, no early hover
            else:
                u, _ = f._follow(z, d, ep.obst, far, t)
            q.push(t, u)
        P.apply(u, on); hz.step(P.x, t, m.dt)
    Y, X = np.stack(true, 1), f.plan.X
    return {"p": np.linalg.norm(Y[..., :2] - X[..., :2], axis=2), "z": np.abs(Y[..., 2] - X[..., 2]),
            "v": np.linalg.norm(Y[..., 3:5] - X[..., 3:5], axis=2)}, f.tube


def check_tube(m, actor, c):
    ok = True
    for name, kw in (("push 0.5, gust 0.15", {}), ("push 0.8, gust 0.30", dict(push=0.8, gust=0.3))):
        e, T = flown_plans(m, actor, c, **kw)
        print(f"  {name} m/s^2")
        for k in ("p", "z", "v"):
            tab = getattr(T, k); whole = (e[k] <= tab).all(1).mean(); i = [2, len(tab) // 2, len(tab) - 1]
            need = np.quantile((e[k] / tab).max(1), 0.99) * c.tube_gain
            print(f"    {k}: tube {np.round(tab[i], 3)}  99 % error {np.round(np.quantile(e[k], 0.99, axis=0)[i], 3)}  "
                  f"plans inside at every step {100 * whole:.1f} %  gain for 99 % {need:.2f}")
            ok &= whole >= 0.98
    return ok


def check_hover(m, actor, c):
    """Starts on the edge of the hover set and of smaller ones (level s^2 c_B). Without a push the level must not grow;
    with a push of size w_bar(0) that always points away from the anchor, the distance must stay below s rho_xy + the
    hover tube."""
    T = build_tube(m, c); rng = np.random.default_rng(7); n, w = 4000, c.w_bar(0)
    e = rng.normal(size=(n, 9)); lw, Uw = np.linalg.eigh(m.P)
    e = np.sqrt(m.c_B) * (e / np.linalg.norm(e, axis=1, keepdims=True)) @ (Uw @ np.diag(lw ** -0.5) @ Uw.T)
    a0, ok = np.zeros(3), True
    for size, push in ((1.0, 0.0), (1.0, w), (0.5, 0.0), (0.5, w), (0.2, w), (0.0, w)):
        x0 = np.zeros((n, 10)); x0[:, :6] = size * e[:, :6]; s = size * np.linalg.norm(e[:, 6:], axis=1) / 2
        x0[:, 6] = np.sqrt(np.maximum(1 - s ** 2, 0)); x0[:, 7:] = size * e[:, 6:] / 2
        x, lev, dist = x0.copy(), 0.0, 0.0
        for k in range(600):
            if k % c.hold == 0:
                u = om.held_action(m, x, a0)
            out = np.c_[x[:, :2] + 1.2 * x[:, 3:5], np.zeros(n)]
            x = om.step(m, x, u, push * out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9))
            lev = max(lev, om.held_level(m, x, a0).max()); dist = max(dist, np.linalg.norm(x[:, :2], axis=1).max())
        fine = dist <= size * m.rho_xy + (T.hp if push else 1e-3) and (push > 0 or lev <= 1.001 * size ** 2 * m.c_B); ok &= fine
        print(f"  start at {size:.1f} of the set, push {push:.3f} m/s^2: highest level {lev:5.2f} (start {size ** 2 * m.c_B:5.2f}), farthest "
              f"from the anchor {dist:.3f} m (allowed {size * m.rho_xy + (T.hp if push else 0):.3f}){'' if fine else '  FAILS'}")
    return ok


def check_smooth(m, actor, c, n=2000):
    """The recovery law must not flip its command from step to step: near two trees or two threats at equal distance it
    once did, at 12 Hz, and the vehicle did not move."""
    rng = np.random.default_rng(0); f = RescueFilter(m, actor, c)
    ep, r2 = make_scenes(SceneConfig(), n, 3); hz = Hazards(SceneConfig(), c, n, 1.0, r2).rows()
    z = random_states(rng, n, 1.0, 0.1); z[:, 0] = rng.uniform(1, 12, n); z[:, 1] = rng.uniform(-3, 3, n)
    hz[:, 0, :2] = z[:, :2] + rng.uniform(-3, 3, (n, 2)); d, none = np.zeros((n, 3)), np.zeros((n, 4))
    data = (z, om.local_view(m, z, ep.obst, c.obstacle_range), ep.obst, hz, np.full(n, c.hazard_latency + c.delay), d,
            f.braking_credit(d), f.towards(z, ep.goal, ep.obst))
    f.decide(z, none + [m.gravity, 0, 0, 0], d, ep.obst, hz, 0.0, ep.goal)
    share = []
    for k in range(f.C - f.nv, f.C):
        U = f._rollouts(data, none, np.array([k]), full=True)[0][:, 0]
        f._store(np.arange(n), data, U, np.full(n, k), 0.0)
        D = np.diff(f.plan.U[:, ::c.hold, 1:3], axis=1)
        back = (np.sign(D[:, 1:]) != np.sign(D[:, :-1])) & (np.minimum(abs(D[:, 1:]), abs(D[:, :-1])) > 0.3)
        share.append(back.any(2).mean())
    print(f"  steps of the planned recoveries where a body-rate command jumps back by more than 0.3 rad/s: at most "
          f"{100 * max(share):.2f} % (of any recovery)")
    return max(share) < 0.002


def check_timing(m, actor, c):
    rng = np.random.default_rng(2); f = RescueFilter(m, actor, c); ts = []
    trees = np.array([[[2.0, 0.4, 0.3, 1], [4.0, -0.8, 0.3, 1], [6.0, 0.6, 0.3, 1]]]); u = np.array([[9.81, 0, 0.3, 0]])
    hz = np.array([[[2.5, -2.0, 0, 0.6, 0.3, 1]]])
    for i in range(300):
        z = random_states(rng, 1, 0.8, 0.1)
        _, info = f.decide(z, u, np.array([[0.3, 0.2, 0]]), trees, hz, 0.04 * i, np.array([[14.0, 0, 1.5]])); ts.append((info["decide_ms"], info["kernel_ms"]))
    a = np.array(ts[20:])
    print(f"  {f.R} candidates, {c.horizon:g} s: decision median {np.median(a[:, 0]):.2f} ms, "
          f"p99 {np.quantile(a[:, 0], 0.99):.2f} ms (rollouts {np.median(a[:, 1]):.2f} ms)")
    return True


CHECKS = {"lemma": check_lemma, "queue": check_queue, "kernel": check_kernel, "tube": check_tube, "hover": check_hover,
          "smooth": check_smooth, "timing": check_timing}

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--only", choices=CHECKS); p.add_argument("--filter", default="", help="JSON overrides of RescueConfig")
    p.add_argument("--policy", default=str(POLICY), help="hover policy: a folder in dsrl_rescue/data, or a path")
    a = p.parse_args()
    from dsrl_rescue.deploy.settings import policy_folder
    m, actor, _ = om.load_backup(policy_folder(a.policy))
    c = RescueConfig.from_dict(json.loads(a.filter) if a.filter else None)
    res = {}
    for name in ([a.only] if a.only else CHECKS):
        print(name); t0 = time.time(); res[name] = bool(CHECKS[name](m, actor, c))
        print(f"  -> {'PASS' if res[name] else 'FAIL'} ({time.time() - t0:.1f} s)")
    sys.exit(0 if all(res.values()) else 1)
