"""Command queue, delay-aligned disturbance observer and delay predictor (E vehicles at once; E = 1 onboard)."""
from __future__ import annotations

import numpy as np

from dsrl_rescue.fast import advance
from dsrl_rescue.model import CylModel, body_z


class CommandQueue:
    """Commands with their issue times. A command issued at t_j acts from t_j + D until the next one acts."""

    def __init__(self, u0: np.ndarray, delay: float) -> None:
        self.D = float(delay)
        self.t = [-np.inf]
        self.u = [np.array(u0, float)]

    def push(self, t: float, u: np.ndarray) -> None:
        self.t.append(float(t))
        self.u.append(np.array(u, float))
        while len(self.t) > 2 and self.t[1] <= t - self.D - 0.2:   # keep 0.2 s of history for the observer
            self.t.pop(0); self.u.pop(0)

    def segments(self, t0: float, t1: float) -> list:
        """[(length, command)] acting on the vehicle over [t0, t1]."""
        out, t = [], t0
        for j in range(len(self.t)):
            end = self.t[j + 1] + self.D if j + 1 < len(self.t) else np.inf
            if end <= t + 1e-9:
                continue
            L = min(end, t1) - t
            if L > 1e-9:
                out.append((L, self.u[j]))
                t += L
            if t >= t1 - 1e-9:
                break
        return out


def predict(m: CylModel, x: np.ndarray, queue: CommandQueue, d_hat: np.ndarray, t: float) -> np.ndarray:
    """z(t): the state D seconds ahead, driven only by commands that are already on their way."""
    z = x
    for L, u in queue.segments(t, t + queue.D):
        n = max(int(np.ceil(L / m.dt - 1e-9)), 1)                  # model steps no longer than dt
        z = advance(m, z, u, d_hat, L / n, n)
    return z if z is not x else x.copy()


class DelayAwareObserver:
    """d_hat = lambda (v - xi),  xi' = a_T z_B - g e3 + d_hat, with the thrust that ACTS during the interval."""

    def __init__(self, m: CylModel, gain: float, d_max: float) -> None:
        self.m, self.gain, self.d_max = m, float(gain), float(d_max)
        self.xi = None

    def reset(self, x: np.ndarray, t: float) -> None:
        self.xi = x[:, 3:6].copy()
        self.d_hat = np.zeros_like(self.xi)
        self.x_prev, self.t_prev = x.copy(), float(t)

    def update(self, x: np.ndarray, t: float, queue: CommandQueue, a_meas: np.ndarray | None = None) -> np.ndarray:
        """Integrate xi from the previous sample to t, then read d_hat at the new state x."""
        if self.xi is None:
            self.reset(x, t)
            return self.d_hat
        g3 = np.array([0.0, 0.0, self.m.gravity])
        T = max(t - self.t_prev, 1e-9)
        s = 0.0
        for L, u in queue.segments(self.t_prev, t):
            c = (s + 0.5 * L) / T                                  # attitude at the middle of the segment
            q0, q1 = self.x_prev[:, 6:10], x[:, 6:10]
            q = (1 - c) * q0 + c * q1 * np.sign(np.sum(q0 * q1, axis=1, keepdims=True) + 1e-12)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            a = np.clip(u[:, :1], self.m.low[0], self.m.high[0]) if a_meas is None else a_meas.reshape(-1, 1)
            self.xi = self.xi + L * (body_z(q) * a - g3 + self.d_hat)
            s += L
        d = self.gain * (x[:, 3:6] - self.xi)
        n = np.linalg.norm(d, axis=1, keepdims=True)
        self.d_hat = d * np.minimum(1.0, self.d_max / np.maximum(n, 1e-9))
        self.x_prev, self.t_prev = x.copy(), float(t)
        return self.d_hat
