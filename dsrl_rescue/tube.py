"""Offline tube: how far the vehicle can be from the certified trajectory it tracks, per model step.

Tracking error e = (position, velocity, attitude) under u = u_ref - K e, commands held for `hold` steps:
    e[m+1] = A e[m] - B K e[k] + dt (B_v w_v[m] + B_p w_p),    |w_v[m]| <= w_bar(tau_m),  |w_p| <= w_p_bar
(A, B: hover model; k: last command time; K: the hover LQR). The tables are support functions of the
resulting error set, computed once at start-up and only looked up in flight.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from dsrl_rescue.model import CylModel
from dsrl_rescue.config import RescueConfig


class Tube(NamedTuple):
    p: np.ndarray       # horizontal position [m]           length H + N + 1, index = model step
    z: np.ndarray       # height [m]
    v: np.ndarray       # horizontal velocity [m/s]
    hp: float           # while holding the hover anchor, all later times: horizontal position [m]
    hz: float           # ... and height [m]
    w_end: float        # w_bar at the horizon, for the braking-authority budget


def hover_model(m: CylModel):
    A = np.zeros((9, 9)); A[0:3, 3:6] = np.eye(3); A[3, 7] = m.gravity; A[4, 6] = -m.gravity
    B = np.zeros((9, 4)); B[5, 0] = 1.0; B[6:9, 1:4] = np.eye(3)
    return np.eye(9) + m.dt * A, m.dt * B


def responses(m: CylModel, K: np.ndarray, E0: np.ndarray, start: int, steps: int, hold: int) -> np.ndarray:
    """Error after each step up to `steps`, for the error E0 (9, k) present at model step `start`."""
    Ad, Bd = hover_model(m)
    out = np.zeros((steps + 1,) + E0.shape)
    e, u = E0.copy(), np.zeros((4, E0.shape[1]))
    out[start] = e
    for i in range(start, steps):
        if i % hold == 0:
            u = -K @ e
        e = Ad @ e + Bd @ u
        out[i + 1] = e
    return out


def build_tube(m: CylModel, c: RescueConfig) -> Tube:
    H, N = c.hold, int(round(c.horizon / m.dt))
    M = H + N
    if not c.use_tube:
        k = np.full(M + 1, c.fixed_margin)
        o = np.zeros(M + 1)
        return Tube(k, o, o, c.fixed_margin, 0.0, c.w_bar(0.0))
    I9 = np.eye(9)
    maps = dict(p=I9[0:2], z=I9[2:3], v=I9[3:5])
    D, e_bar = c.delay, c.delta_v / c.obs_gain
    M2 = M + int(4.0 / m.dt)                                             # 4 s more: the hover phase settles
    w_v = np.array([c.w_bar(i * m.dt) for i in range(M)] + [c.w_bar(0.0)] * (M2 - M))    # hover: d_hat refreshed
    w_p = (D + 0.5 * c.obs_gain * D ** 2) * e_bar
    w_q = np.r_[np.zeros(H), np.full(M2 - H, c.delta_v / m.gravity)]      # hover attitude follows d_hat
    # |x(t + D) - z(t)|: what the delay interval itself adds, the same at every step
    off_p = 0.5 * D ** 2 * (e_bar + c.w_floor) + c.delta_v * D ** 3 / 6
    off_v = D * (e_bar + c.w_floor) + 0.5 * c.delta_v * D ** 2
    size = lambda C, G: np.linalg.norm(C @ G, ord=2, axis=(1, 2))         # per step: largest gain of a unit ball
    tab = {k: np.zeros(M2 + 1) for k in maps}
    for blk, err in zip((slice(0, 3), slice(3, 6), slice(6, 9)), c.x0_err):              # estimate error
        G = responses(m, m.K, I9[:, blk], 0, M2, H)
        for k, C in maps.items():
            tab[k] += err * size(C, G)
    late = {k: np.zeros(M2 + 1) for k in maps}
    for phase in range(H):                                # a push at step j acts as one at step phase = j mod H
        for blk, w in ((slice(3, 6), w_v), (slice(0, 3), np.full(M2, w_p)), (slice(6, 9), w_q)):
            G = responses(m, m.K, m.dt * I9[:, blk], phase + 1, M2 + H, H)[phase + 1:]
            for k, C in maps.items():
                g = size(C, G)
                for j in range(phase, M2, H):
                    (late if blk.start == 6 else tab)[k][j + 1:] += w[j] * g[:M2 - j]
    f = c.tube_gain
    hover = {k: f * (float((tab[k] + late[k])[H:].max()) + off_p) for k in ("p", "z")}
    return Tube(p=f * (tab["p"][:M + 1] + off_p), z=f * (tab["z"][:M + 1] + off_p), v=f * (tab["v"][:M + 1] + off_v),
                hp=hover["p"], hz=hover["z"], w_end=float(w_v[M - 1]))
