"""The certificate: one compiled rollout per (blend, recovery) row, checked against the tightened sets.

Row layout
    trees   (M, 4)   cx, cy, radius, present                     static obstacles, vertical cylinders
    hazards (L, 6)   px, py, vx, vy, radius, present              moving obstacles, as measured
    age              a hazard measured `age` seconds before the model step is somewhere in
                     {|y - p - v age| <= r1} and {|y - p| <= r2},  r1 = e_p + e_v age + a_c age^2 / 2,  r2 = e_p + v_c age
    G, k            space that a camera has not seen yet (seen.py), and the vehicle of a row: an obstacle may stand there
The recovery law (learned hover + reflex) only GENERATES trajectories. What is flown after a certificate is
the stored trajectory with a linear tracking law (filter.py), so the tube does not depend on this law.
"""
from __future__ import annotations

from typing import NamedTuple

import numba as nb
import numpy as np

from dsrl_rescue.fast import _actor, _clip, _lqr, _step
from dsrl_rescue.seen import unseen_distance

BIG = 1.0e3
SOFT = 0.1                                   # [m] how sharply the nearest threat dominates the escape direction
END_NONE, END_HOVER, END_BRAKE = 0, 1, 2     # how a certified plan ends


class Veh(NamedTuple):
    dt: float; g: float; lo: np.ndarray; hi: np.ndarray; z_floor: float; z_max: float; r_d: float
    c_B: float; rho_xy: float; z_ext: float; S: np.ndarray; DT: np.ndarray; KtT: np.ndarray


class Net(NamedTuple):
    W0: np.ndarray; B0: np.ndarray; W1: np.ndarray; B1: np.ndarray; W2: np.ndarray; B2: np.ndarray
    relu: bool; mid: np.ndarray; half: np.ndarray; residual_lqr: bool


class Law(NamedTuple):
    react: float; k_vel: float; k_att: float; k_yaw: float; a_max: float; push_dist: float; past_push: float; tight: float; z_min: float
    h_on: float; h_off: float; speed: np.ndarray; ca: np.ndarray; sa: np.ndarray; past: np.ndarray
    v_c: float; a_c: float; e_p: float; e_v: float; sw_margin: float


@nb.njit(cache=True)
def error_vector(x, d, g, r):
    """r = (v, phi) - r_eq(d): deviation from the hover that cancels the push d."""
    s = -2.0 if x[6] < 0.0 else 2.0
    r[0] = x[3]; r[1] = x[4]; r[2] = x[5]
    r[3] = s * x[7] - d[1] / g; r[4] = s * x[8] + d[0] / g; r[5] = s * x[9]


@nb.njit(cache=True)
def anchor_level(x, r, S, DT):
    """Hover anchor a = p + D r and the level V_min = r' S r."""
    ax = x[0]; ay = x[1]; az = x[2]; lv = 0.0
    for j in range(6):
        ax += r[j] * DT[j, 0]; ay += r[j] * DT[j, 1]; az += r[j] * DT[j, 2]
        t = 0.0
        for i in range(6):
            t += S[j, i] * r[i]
        lv += t * r[j]
    return ax, ay, az, lv


@nb.njit(cache=True)
def tree_distance(px, py, trees):
    d = BIG
    for k in range(trees.shape[0]):
        if trees[k, 3] > 0.5:
            v = np.sqrt((trees[k, 0] - px) ** 2 + (trees[k, 1] - py) ** 2 + 1e-12) - trees[k, 2]
            d = min(d, v)
    return d


@nb.njit(cache=True)
def hazard_distance(px, py, hz, age, L):
    """Smallest possible distance to a moving obstacle's surface: outside BOTH reachable discs."""
    d = BIG
    for k in range(hz.shape[0]):
        if hz[k, 5] > 0.5:
            d1 = np.sqrt((px - hz[k, 0] - hz[k, 2] * age) ** 2 + (py - hz[k, 1] - hz[k, 3] * age) ** 2) \
                - (L.e_p + L.e_v * age + 0.5 * L.a_c * age * age)
            d2 = np.sqrt((px - hz[k, 0]) ** 2 + (py - hz[k, 1]) ** 2) - (L.e_p + L.v_c * age)
            d = min(d, max(d1, d2) - hz[k, 4])
    return d


@nb.njit(cache=True)
def stopping_margin(x, trees, hz, age, r_d, a_e, L):
    """h = range - radii - s react - s^2 / (2 a_e), s = worst closing speed; over trees (s: own speed only)
    and hazards (s: v_c more, centre at its predicted position). Returns the smallest h and the direction away from the
    threats: the mean of their unit vectors with weights exp(-h / SOFT). One threat: its unit vector. Two equal ones:
    between them, so that the direction never jumps from one to the other."""
    hm = BIG; ex = 0.0; ey = 0.0; tot = 0.0
    for k in range(trees.shape[0] + hz.shape[0]):
        if k < trees.shape[0]:
            if trees[k, 3] < 0.5:
                continue
            cx = trees[k, 0]; cy = trees[k, 1]; rad = trees[k, 2]; vc = 0.0
        else:
            j = k - trees.shape[0]
            if hz[j, 5] < 0.5:
                continue
            cx = hz[j, 0] + hz[j, 2] * age; cy = hz[j, 1] + hz[j, 3] * age; rad = hz[j, 4]; vc = L.v_c
        dx = x[0] - cx; dy = x[1] - cy
        R = np.sqrt(dx * dx + dy * dy + 1e-12)
        s = max(vc - (dx * x[3] + dy * x[4]) / R, 0.0)
        h = R - rad - r_d - s * L.react - s * s / (2.0 * a_e)
        hm = min(hm, h)
        w = np.exp(-min(max(h, -10.0), 10.0) / SOFT)
        ex += w * dx / R; ey += w * dy / R; tot += w
    return (hm, ex / tot, ey / tot) if tot > 0.0 else (hm, 1.0, 0.0)


@nb.njit(cache=True)
def reflex(x, r, d, trees, ex, ey, to, var, V, L, u):
    """Velocity loop away from the threats, turned by the variant's angle and pushed off EVERY tree nearby. (Pushing off
    the nearest one alone made the command flip at 12 Hz halfway between two trees, and the escape went nowhere.)"""
    if L.past[var] > 0.5:                              # angle from the direction to the target (length <= 1: slower near it)
        ex = to[0]; ey = to[1]
    ax = L.ca[var] * ex - L.sa[var] * ey; ay = L.sa[var] * ex + L.ca[var] * ey
    qx, qy, _, _ = anchor_level(x, r, V.S, V.DT)
    wx = ax; wy = ay; reach = L.past_push if L.past[var] > 0.5 else L.push_dist
    for k in range(trees.shape[0]):
        if trees[k, 3] > 0.5:
            dx = qx - trees[k, 0]; dy = qy - trees[k, 1]
            R = np.sqrt(dx * dx + dy * dy + 1e-12)
            push = min(max((reach - (R - trees[k, 2] - V.rho_xy - V.r_d)) / reach, 0.0), 1.0)
            wx += push * dx / R; wy += push * dy / R
    n = max(np.sqrt(wx * wx + wy * wy), 1.0)           # opposite pushes cancel: slow down, do not pick a side
    fx = L.k_vel * (L.speed[var] * wx / n - x[3]) - d[0]
    fy = L.k_vel * (L.speed[var] * wy / n - x[4]) - d[1]
    fz = L.k_vel * (1.5 * max(L.z_min - x[2], 0.0) - x[5]) - d[2] + V.g
    n = np.sqrt(fx * fx + fy * fy) + 1e-9
    if n > L.a_max:
        fx *= L.a_max / n; fy *= L.a_max / n
    qw = x[6]; q1 = x[7]; q2 = x[8]; q3 = x[9]
    bx = 2.0 * (q1 * q3 + qw * q2); by = 2.0 * (q2 * q3 - qw * q1); bz = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
    n = max(np.sqrt(fx * fx + fy * fy + fz * fz), 1e-6)
    cx = (by * fz - bz * fy) / n; cy = (bz * fx - bx * fz) / n; cz = (bx * fy - by * fx) / n    # z_B x f
    R00 = 1.0 - 2.0 * (q2 * q2 + q3 * q3); R10 = 2.0 * (q1 * q2 + qw * q3); R20 = 2.0 * (q1 * q3 - qw * q2)
    R01 = 2.0 * (q1 * q2 - qw * q3); R11 = 1.0 - 2.0 * (q1 * q1 + q3 * q3); R21 = 2.0 * (q2 * q3 + qw * q1)
    u[0] = fx * bx + fy * by + fz * bz
    u[1] = L.k_att * (R00 * cx + R10 * cy + R20 * cz)
    u[2] = L.k_att * (R01 * cx + R11 * cy + R21 * cz)
    u[3] = L.k_att * (bx * cx + by * cy + bz * cz) - L.k_yaw * np.arctan2(R10, R00)
    _clip(u, V.lo, V.hi)


@nb.njit(cache=True)
def recovery(x, var, view, trees, hz, age, d, a_e, to, V, Q, L, r, o, h0, h1, u, ur):
    """The recovery command at x into u; returns the stopping margin h. Leaves r = error_vector(x, d)."""
    error_vector(x, d, V.g, r)
    h, ex, ey = stopping_margin(x, trees, hz, age, V.r_d, a_e, L)
    sig = 1.0 if L.past[var] > 0.5 else min(max((L.h_off - h) / (L.h_off - L.h_on), 0.0), 1.0)
    if sig < 1.0:                                      # the learned hover policy, or its LQR close to the hover
        ax, ay, az, lv = anchor_level(x, r, V.S, V.DT)
        rd = V.r_d + L.sw_margin
        inside = (lv <= V.c_B and tree_distance(x[0], x[1], trees) >= rd and az - V.z_ext >= V.z_floor
                  and tree_distance(ax, ay, trees) >= V.rho_xy + rd and x[2] >= V.z_floor)
        if inside:
            _lqr(r, d, V.g, V.KtT, V.lo, V.hi, u)
        else:
            _actor(x, view, r, d, V.g, V.z_floor, V.KtT, V.lo, V.hi, Q.W0, Q.B0, Q.W1, Q.B1, Q.W2, Q.B2, Q.relu,
                   Q.mid, Q.half, Q.residual_lqr, o, h0, h1, u)
    if sig > 0.0:
        reflex(x, r, d, trees, ex, ey, to, var, V, L, ur)
        for i in range(4):
            u[i] = (1.0 - sig) * u[i] + sig * ur[i] if sig < 1.0 else ur[i]
        _clip(u, V.lo, V.hi)
    return h


@nb.njit(cache=True)
def path_slack(x, trees, hz, age, mu, m, V, L, T, G, k):
    """Tightened safe set at model step m: floor, ceiling, trees, reachable hazards. >= 0: inside."""
    s = min(x[2] - V.z_floor, V.z_max - V.r_d - x[2]) - T.z[m]
    s = min(s, min(tree_distance(x[0], x[1], trees), unseen_distance(x[0], x[1], G, k)) - V.r_d - mu - T.p[m])
    return min(s, hazard_distance(x[0], x[1], hz, age, L) - V.r_d - mu - T.p[m])


@nb.njit(cache=True)
def anchor_slack(ax, ay, rho, trees, hz, age, steps, stop, mu, V, L, T, G, k):
    """The hover disc around the anchor (radius rho, widened by the hover tube) against the trees and against the
    hazards at EVERY step from now to `steps` ahead (a crossing hazard may be gone again at the end). At the last
    step `stop` more is asked for: the distance an escape needs."""
    rd = rho + V.r_d + mu + T.hp
    s = min(tree_distance(ax, ay, trees), unseen_distance(ax, ay, G, k)) - rd
    j = 0
    while s >= 0.0 and j <= steps:
        s = min(s, hazard_distance(ax, ay, hz, age + j * V.dt, L) - rd)
        j += 1
    return min(s, hazard_distance(ax, ay, hz, age + steps * V.dt, L) - rd - stop)


@nb.njit(cache=True)
def hover_end(x, r, trees, hz, age, steps, mu, a_e, V, L, T, G, k):
    """Can the plan hold its hover anchor from this state on, for `steps` more? The state is inside the hover set
    (level at most c_B) and the anchor is clear. The level cannot grow, and a level lv keeps the vehicle within
    rho_xy sqrt(lv / c_B) of the anchor: one that has nearly stopped needs little room (tight = 0: always rho_xy).
    Returns the slack in metres (>= 0: yes), the anchor and that radius."""
    ax, ay, az, lv = anchor_level(x, r, V.S, V.DT)
    rho = V.rho_xy * np.sqrt(max(lv, 0.0) / V.c_B)
    s = min(V.rho_xy - rho, az - V.z_ext - V.z_floor - T.hz)
    if L.tight < 0.5:
        rho = V.rho_xy
    if s >= 0.0:
        stop = L.v_c * L.react + L.v_c * L.v_c / (2.0 * a_e)
        s = min(s, anchor_slack(ax, ay, rho, trees, hz, age, steps, stop, mu, V, L, T, G, k))
    return s, ax, ay, az, rho


@nb.njit(cache=True)
def brake_end(x, trees, hz, age, mu, m, a_e, V, L, T, G, e):
    """Slack of the braking end: stopping margin with the hazards anywhere in their reachable sets, lowered by
    the tube in range and closing speed; straight braking path and a hover at its end clear of the trees."""
    h = BIG
    dv = T.v[m]
    for k in range(trees.shape[0]):
        if trees[k, 3] > 0.5:
            dx = x[0] - trees[k, 0]; dy = x[1] - trees[k, 1]
            R = np.sqrt(dx * dx + dy * dy + 1e-12)
            s = max(-(dx * x[3] + dy * x[4]) / R, 0.0) + dv
            h = min(h, R - trees[k, 2] - V.r_d - T.p[m] - s * L.react - s * s / (2.0 * a_e))
    for k in range(hz.shape[0]):
        if hz[k, 5] > 0.5:
            dx = x[0] - hz[k, 0] - hz[k, 2] * age; dy = x[1] - hz[k, 1] - hz[k, 3] * age
            R = np.sqrt(dx * dx + dy * dy + 1e-12)
            s = max(L.v_c - (dx * x[3] + dy * x[4]) / R, 0.0) + dv
            gap = hazard_distance(x[0], x[1], hz[k:k + 1], age, L)
            h = min(h, gap - V.r_d - T.p[m] - s * L.react - s * s / (2.0 * a_e))
    t = L.react + np.sqrt(x[3] ** 2 + x[4] ** 2) / (2.0 * a_e)
    lx = x[3] * t; ly = x[4] * t; L2 = lx * lx + ly * ly
    rd = V.r_d + mu + T.p[m]
    if G.F.shape[0]:                                   # the braking path in steps of a quarter, and a hover at its end
        for j in range(1, 5):
            h = min(h, unseen_distance(x[0] + 0.25 * j * lx, x[1] + 0.25 * j * ly, G, e) - rd)
        h = min(h, unseen_distance(x[0] + lx, x[1] + ly, G, e) - V.rho_xy - rd)
    for j in range(trees.shape[0]):
        if trees[j, 3] > 0.5:
            cx = trees[j, 0] - x[0]; cy = trees[j, 1] - x[1]
            t = min(max((cx * lx + cy * ly) / L2, 0.0), 1.0) if L2 > 1e-12 else 0.0
            h = min(h, np.sqrt((t * lx - cx) ** 2 + (t * ly - cy) ** 2) - trees[j, 2] - rd)
            h = min(h, np.sqrt((lx - cx) ** 2 + (ly - cy) ** 2) - trees[j, 2] - V.rho_xy - rd)
    return h


@nb.njit(cache=True)
def certify(Z, lam, u_task, var, views, trees, hz, age, d, mu, h_end, a_e, to, a_min, H, N, full, V, Q, L, T, G, who,
            U, end, n_safe, slack, h_now):
    """Row i: the blend for one control period from Z[i], then the recovery law for N model steps.
    Writes the first command U, the end type, the steps before the first violation and the slack: the
    smallest constraint value met. full = False stops at the first violation (the certificate); full = True
    rolls every row to its end so that slack ranks rows by how little they violate (the fallback)."""
    r = np.zeros(6); u = np.zeros(4); ur = np.zeros(4); x = np.zeros(10); xn = np.zeros(10)
    F = Q.W0.dtype; o = np.zeros(Q.W0.shape[0], F); h0 = np.zeros(Q.W0.shape[1], F); h1 = np.zeros(Q.W1.shape[1], F)
    M = H + N
    for i in range(Z.shape[0]):
        x[:] = Z[i]
        h_now[i] = recovery(x, var[i], views[i], trees[i], hz[i], age[i], d[i], a_e[i], to[i], V, Q, L, r, o,
                            h0, h1, u, ur)
        for a in range(4):
            u[a] = lam[i] * u_task[i, a] + (1.0 - lam[i]) * u[a]
        _clip(u, V.lo, V.hi)
        U[i] = u
        end[i] = END_NONE; n_safe[i] = M; slack[i] = BIG
        for m in range(1, M + 1):
            _step(x, u, d[i], V.dt, V.g, V.lo, V.hi, xn)
            x[:] = xn
            s = path_slack(x, trees[i], hz[i], age[i] + m * V.dt, mu[i], m, V, L, T, G, who[i])
            slack[i] = min(slack[i], s)
            if s < 0.0:
                n_safe[i] = min(n_safe[i], m - 1)
                if not full:
                    break
            if m % H == 0:                                             # a command time
                if not full:
                    error_vector(x, d[i], V.g, r)
                    s, _, _, _, _ = hover_end(x, r, trees[i], hz[i], age[i] + m * V.dt, M - m, mu[i],
                                           max(a_e[i], a_min), V, L, T, G, who[i])
                    if s >= 0.0:
                        end[i] = END_HOVER
                        break
                if m == M:
                    s = brake_end(x, trees[i], hz[i], age[i] + m * V.dt, mu[i], m, max(a_e[i], a_min), V, L, T, G, who[i])
                    if full:
                        slack[i] = min(slack[i], s)
                    elif a_e[i] >= a_min and s >= h_end[i]:
                        end[i] = END_BRAKE
                        slack[i] = min(slack[i], s)
                else:
                    recovery(x, var[i], views[i], trees[i], hz[i], age[i] + m * V.dt, d[i], a_e[i], to[i], V, Q, L,
                             r, o, h0, h1, u, ur)


@nb.njit(cache=True)
def record(Z, U0, var, views, trees, hz, age, d, mu, a_e, to, a_min, H, N, V, Q, L, T, G, who, X, U, m_hover, A0):
    """The chosen rows once more, now stored: states X[i, 0..M], commands U[i, 0..M-1], the step m_hover from
    which the plan holds the anchor A0[i, :3] within A0[i, 3] (M + 1: never)."""
    r = np.zeros(6); u = np.zeros(4); ur = np.zeros(4); xn = np.zeros(10)
    F = Q.W0.dtype; o = np.zeros(Q.W0.shape[0], F); h0 = np.zeros(Q.W0.shape[1], F); h1 = np.zeros(Q.W1.shape[1], F)
    M = H + N
    for i in range(Z.shape[0]):
        X[i, 0] = Z[i]; u[:] = U0[i]; m_hover[i] = M + 1
        for m in range(1, M + 1):
            U[i, m - 1] = u
            _step(X[i, m - 1], u, d[i], V.dt, V.g, V.lo, V.hi, xn)
            X[i, m] = xn
            if m % H == 0:
                recovery(X[i, m], var[i], views[i], trees[i], hz[i], age[i] + m * V.dt, d[i], a_e[i], to[i], V, Q, L,
                         r, o, h0, h1, u, ur)
                s, ax, ay, az, rho = hover_end(X[i, m], r, trees[i], hz[i], age[i] + m * V.dt, M - m, mu[i],
                                          max(a_e[i], a_min), V, L, T, G, who[i])
                if s >= 0.0 and m_hover[i] > M:
                    m_hover[i] = m; A0[i, 0] = ax; A0[i, 1] = ay; A0[i, 2] = az; A0[i, 3] = rho


@nb.njit(cache=True)
def plan_slack(X, k0, m_hover, A0, trees, hz, age, mu, M, V, L, T, G):
    """The stored plan from step k0 to its end against newer obstacle data: smallest slack."""
    out = np.zeros(X.shape[0])
    for i in range(X.shape[0]):
        s = BIG
        for m in range(k0[i] + 1, min(M, m_hover[i]) + 1):
            s = min(s, path_slack(X[i, m], trees[i], hz[i], age[i] + (m - k0[i]) * V.dt, mu, m, V, L, T, G, i))
        if m_hover[i] <= M:
            j = max(m_hover[i] - k0[i], 0)
            s = min(s, anchor_slack(A0[i, 0], A0[i, 1], A0[i, 3], trees[i], hz[i], age[i] + j * V.dt, max(M - k0[i] - j, 0), 0.0,
                                    mu, V, L, T, G, i))
        out[i] = s
    return out


@nb.njit(cache=True)
def hold_slack(A0, trees, hz, age, a_e, a_min, mu, M, V, L, T, G):
    """Holding the anchor for another full horizon from now: the same test as the hover ending of a new plan."""
    out = np.zeros(A0.shape[0])
    for i in range(A0.shape[0]):
        stop = L.v_c * L.react + L.v_c * L.v_c / (2.0 * max(a_e[i], a_min))
        out[i] = anchor_slack(A0[i, 0], A0[i, 1], A0[i, 3], trees[i], hz[i], age[i], M, stop, mu, V, L, T, G, i)
    return out
