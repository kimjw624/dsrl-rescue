"""Compiled building blocks of the rollouts: clip, hover LQR, learned hover policy, one model step (numba).

The policy network runs in single precision: it takes most of the time of a rollout, and the certificate judges the
trajectory it produces, however it was produced.
"""
from __future__ import annotations

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _clip(u, lo, hi):
    for i in range(4):
        if u[i] < lo[i]:
            u[i] = lo[i]
        elif u[i] > hi[i]:
            u[i] = hi[i]


@nb.njit(cache=True)
def _lqr(r, d, g, KtT, lo, hi, u):
    u[0] = g - d[2]; u[1] = 0.0; u[2] = 0.0; u[3] = 0.0
    for j in range(6):
        for i in range(4):
            u[i] -= r[j] * KtT[j, i]
    _clip(u, lo, hi)


@nb.njit(cache=True)
def _actor(x, view, r, d, g, z_floor, KtT, lo, hi, W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr,
           o, h0, h1, u):
    """u = clip(base + mid + half tanh(MLP(obs))) with base the hover LQR about the push's equilibrium (residual_lqr)
    or the equilibrium input."""
    n_slots = view.shape[0]
    o[:] = 0.0
    o[0] = x[2] - z_floor
    o[1] = x[3]; o[2] = x[4]; o[3] = x[5]
    o[4] = x[6]; o[5] = x[7]; o[6] = x[8]; o[7] = x[9]
    for k in range(n_slots):
        if view[k, 3] > 0.5:
            b = 8 + 10 * k
            rx = view[k, 0] - x[0]; ry = view[k, 1] - x[1]
            n = np.sqrt(rx * rx + ry * ry + 1e-12)
            dd = n - view[k, 2]
            o[b] = dd / n * rx; o[b + 1] = dd / n * ry
            o[b + 2] = rx; o[b + 3] = ry
            o[b + 6] = 1.0
            o[b + 8] = view[k, 2]
            o[b + 9] = 1.0
    nh0 = W0.shape[1]
    for j in range(nh0):
        h0[j] = B0[j]
    for i in range(o.shape[0]):
        oi = o[i]
        if oi != 0.0:
            for j in range(nh0):
                h0[j] += oi * W0[i, j]
    for j in range(nh0):
        if relu:
            h0[j] = h0[j] if h0[j] > 0.0 else 0.0
        else:
            h0[j] = h0[j] if h0[j] > 0.0 else np.expm1(h0[j])
    nh1 = W1.shape[1]
    for j in range(nh1):
        h1[j] = B1[j]
    for i in range(nh0):
        hi_ = h0[i]
        if hi_ != 0.0:
            for j in range(nh1):
                h1[j] += hi_ * W1[i, j]
    for j in range(nh1):
        if relu:
            h1[j] = h1[j] if h1[j] > 0.0 else 0.0
        else:
            h1[j] = h1[j] if h1[j] > 0.0 else np.expm1(h1[j])
    if residual_lqr:
        _lqr(r, d, g, KtT, lo, hi, u)
    else:
        u[0] = g - d[2]; u[1] = 0.0; u[2] = 0.0; u[3] = 0.0
    for a in range(4):
        z = B2[a]
        for i in range(nh1):
            z += h1[i] * W2[i, a]
        du = mid[a] + half[a] * np.tanh(z)
        if du != du:            # nan_to_num
            du = 0.0
        u[a] += du
    _clip(u, lo, hi)


@nb.njit(cache=True)
def _step(x, u, d, dt, g, lo, hi, out):
    a = min(max(u[0], lo[0]), hi[0])
    wx = min(max(u[1], lo[1]), hi[1])
    wy = min(max(u[2], lo[2]), hi[2])
    wz = min(max(u[3], lo[3]), hi[3])
    qw = x[6]; qx = x[7]; qy = x[8]; qz = x[9]
    out[0] = x[0] + dt * x[3]
    out[1] = x[1] + dt * x[4]
    out[2] = x[2] + dt * x[5]
    hd = dt * a
    out[3] = x[3] + hd * 2.0 * (qx * qz + qw * qy) + dt * d[0]
    out[4] = x[4] + hd * 2.0 * (qy * qz - qw * qx) + dt * d[1]
    out[5] = x[5] + hd * (1.0 - 2.0 * (qx * qx + qy * qy)) - dt * g + dt * d[2]
    hh = 0.5 * dt
    nw = qw + hh * (-qx * wx - qy * wy - qz * wz)
    nx = qx + hh * (qw * wx - qz * wy + qy * wz)
    ny = qy + hh * (qz * wx + qw * wy - qx * wz)
    nz = qz + hh * (-qy * wx + qx * wy + qw * wz)
    n = np.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
    out[6] = nw / n; out[7] = nx / n; out[8] = ny / n; out[9] = nz / n


@nb.njit(cache=True)
def _advance(X, U, D, h, n, g, lo, hi):
    """n model steps of length h for every row of X (E, 10) under constant commands U and pushes D; in place."""
    out = np.zeros(10)
    for i in range(X.shape[0]):
        for _ in range(n):
            _step(X[i], U[i], D[i], h, g, lo, hi, out)
            X[i] = out


def advance(m, x: np.ndarray, u: np.ndarray, d: np.ndarray, h: float, n: int = 1) -> np.ndarray:
    """The certificate's model over n steps of length h: x (E, 10), u (E, 4), d (E, 3)."""
    X = np.array(x, np.float64)
    full = lambda a, k: np.ascontiguousarray(np.broadcast_to(a, (len(X), k)), dtype=np.float64)
    _advance(X, full(u, 4), full(d, 3), float(h), int(n), m.gravity, m.low, m.high)
    return X


def actor_arrays(actor, obs_dim: int):
    """(W0, B0, W1, B1, W2, B2, relu, mid, half) for the kernel; dummies without an actor."""
    f = np.float32
    if actor is None:
        z = np.zeros((obs_dim, 1), f); z1 = np.zeros(1, f)
        return z, z1, np.zeros((1, 1), f), z1, np.zeros((1, 4), f), np.zeros(4, f), True, np.zeros(4), np.zeros(4)
    if len(actor.layers) != 3:
        raise ValueError("the compiled path supports actors with two hidden layers")
    (W0, B0), (W1, B1), (W2, B2) = [(np.ascontiguousarray(w, f), np.ascontiguousarray(b, f)) for w, b in actor.layers]
    return W0, B0, W1, B1, W2, B2, actor.activation == "relu", np.asarray(actor.mid, float), np.asarray(actor.half, float)
