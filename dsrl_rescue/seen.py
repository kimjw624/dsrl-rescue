"""Flying with a camera: which obstacles are known, and which space has been seen.

MarkerMap   positions of the fixed obstacles from repeated, imperfect sightings, with what is left of the error added to their radius
SeenMap     the places where an obstacle's centre would have been noticed. Everywhere else there may be one, of radius `need` at most.
            The filter gets the distance to the nearest unseen place (Field) and keeps plans that far away from it.

Seen space only grows and fixed obstacles stay where they are, so a plan that was certified stays certified. Assumed: every obstacle carries a marker
that is read whenever its centre is inside the camera's view and range with nothing in between; no obstacle has its centre within `free` of the start."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numba as nb
import numpy as np

FAR = 1.0e3


class Field(NamedTuple):
    F: np.ndarray          # (E, nx, ny) distance [m] from the middle of a cell to the nearest unseen one; E = 0: no camera, everything is known
    x0: np.ndarray         # (E,) middle of cell 0
    y0: np.ndarray
    res: float
    need: float            # largest radius of an obstacle not seen yet
    turn: np.ndarray       # (E, 2) cos, sin of the angle by which the frame of the questions is turned against the map (Gaze)


ALL_KNOWN = Field(np.zeros((0, 0, 0), np.float32), np.zeros(0), np.zeros(0), 0.1, 0.0, np.zeros((0, 2)))


@nb.njit(cache=True)
def unseen_distance(px, py, G, k):
    """Distance from (px, py) to the surface of the nearest obstacle that may be there unseen."""
    if G.F.shape[0] == 0:
        return FAR
    c = G.turn[k, 0]; s = G.turn[k, 1]
    u = (c * px - s * py - G.x0[k]) / G.res; v = (s * px + c * py - G.y0[k]) / G.res
    i = int(np.floor(u)); j = int(np.floor(v))
    if i < 0 or j < 0 or i + 1 >= G.F.shape[1] or j + 1 >= G.F.shape[2]:
        return -G.need
    a = u - i; b = v - j
    f = (1 - a) * ((1 - b) * G.F[k, i, j] + b * G.F[k, i, j + 1]) + a * ((1 - b) * G.F[k, i + 1, j] + b * G.F[k, i + 1, j + 1])
    return f - G.need


@nb.njit(cache=True)
def unseen_distances(P, G):
    """the same for the points P (E, n, 2)"""
    out = np.empty(P.shape[:2])
    for k in range(P.shape[0]):
        for i in range(P.shape[1]):
            out[k, i] = unseen_distance(P[k, i, 0], P[k, i, 1], G, k)
    return out


@nb.njit(cache=True)
def _look(S, x0, y0, res, px, py, heading, left, right, reach, half, trees):
    """marks what a camera at (px, py) sees; True if anything is new. trees: the known ones, which hide what is behind them"""
    M = trees.shape[0]; ta = np.zeros(M); tw = np.zeros(M); td = np.zeros(M); new = False
    for m in range(M):
        if trees[m, 3] > 0.5:
            dx = trees[m, 0] - px; dy = trees[m, 1] - py; d = np.sqrt(dx * dx + dy * dy)
            ta[m] = np.arctan2(dy, dx); td[m] = d; tw[m] = np.arcsin(min(trees[m, 2] / max(d, 1e-6), 1.0))
    i0 = max(int((px - reach - x0) / res), 0); i1 = min(int((px + reach - x0) / res) + 2, S.shape[0])
    j0 = max(int((py - reach - y0) / res), 0); j1 = min(int((py + reach - y0) / res) + 2, S.shape[1])
    for i in range(i0, i1):
        for j in range(j0, j1):
            if S[i, j]:
                continue
            dx = x0 + i * res - px; dy = y0 + j * res - py; d = np.sqrt(dx * dx + dy * dy)
            if d > reach or d < 1e-6:
                continue
            b = np.arctan2(dy, dx); a = (b - heading + np.pi) % (2 * np.pi) - np.pi; w = np.arctan(half / d)
            if a > left - w or a < -right + w:
                continue
            ok = True
            for m in range(M):
                if trees[m, 3] > 0.5 and d > td[m] and abs((b - ta[m] + np.pi) % (2 * np.pi) - np.pi) < tw[m]:
                    ok = False; break
            if ok:
                S[i, j] = True; new = True
    return new


@nb.njit(cache=True)
def _distance(S, res, F):
    """exact distance to the nearest unseen cell (outside the map: unseen), less half a cell's diagonal"""
    n, m = S.shape; g = np.zeros((n, m)); s = np.zeros(m, np.int64); t = np.zeros(m, np.int64)
    for i in range(n):
        for j in range(m):                                            # along x: nearest unseen in this column of cells
            g[i, j] = 0.0 if not S[i, j] else (g[i - 1, j] + 1 if i > 0 else 1.0)
    for i in range(n - 1, -1, -1):
        for j in range(m):
            e = g[i + 1, j] + 1 if i + 1 < n else 1.0
            if S[i, j] and e < g[i, j]:
                g[i, j] = e
    for i in range(n):                                                # along y: lower envelope of the parabolas (Meijster et al.)
        q = 0; s[0] = 0; t[0] = 0
        for u in range(1, m):
            while q >= 0 and (t[q] - s[q]) ** 2 + g[i, s[q]] ** 2 > (t[q] - u) ** 2 + g[i, u] ** 2:
                q -= 1
            if q < 0:
                q = 0; s[0] = u
            else:
                w = 1 + int(np.floor((u * u - s[q] * s[q] + g[i, u] ** 2 - g[i, s[q]] ** 2) / (2.0 * (u - s[q]))))
                if w < m:
                    q += 1; s[q] = u; t[q] = max(w, 0)
        for u in range(m - 1, -1, -1):
            d = np.sqrt((u - s[q]) ** 2 + g[i, s[q]] ** 2); d = min(d, u + 1.0, m - u + 0.0)
            F[i, u] = max(d - 0.7072, 0.0) * res
            if u == t[q]:
                q -= 1


@dataclass(frozen=True)
class CameraConfig:
    left: float = 31.9               # what it sees to the left and right of the nose [deg]: camera v2, calibration of 2026-12-28
    right: float = 32.7
    reach: float = 6.0               # markers of 0.3 m are read up to here [m]
    marker: float = 0.30             # side of the marker [m]; it has to be in the picture as a whole
    period: int = 3                  # control steps between pictures (3: 0.12 s)
    age: float = 0.15                # from taking a picture to using it [s]
    # errors of one sighting (simulation)
    range_scale: float = 0.015       # wrong by the same share during a flight: calibration, size of the marker
    range_noise: float = 0.0015      # [1/m] times distance^2: 2.4 cm at 4 m, 5.4 cm at 6 m
    angle_bias: float = 1.0          # direction wrong by this during a flight [deg]: mounting, level of the flight controller
    angle_noise: float = 0.3
    # what the filter is told
    need: float = 0.30               # largest radius of an obstacle that has not been seen yet [m]
    free: float = 2.5                # no obstacle has its centre within this distance of the start [m]
    err0: float = 0.03               # error of a map position: err0 + err1 x distance of the nearest sighting [m]
    err1: float = 0.03


class MarkerMap:
    """Positions of up to M obstacles from sightings. Nearer sightings count more."""

    def __init__(self, c: CameraConfig, E: int, M: int) -> None:
        self.c, self.sum, self.w, self.near, self.radius = c, np.zeros((E, M, 2)), np.zeros((E, M)), np.full((E, M), np.inf), np.zeros((E, M))

    def add(self, seen: np.ndarray, xy: np.ndarray, dist: np.ndarray, radius: np.ndarray) -> None:
        """seen (E, M) bool; xy (E, M, 2) measured position in the flight's frame; dist (E, M) from the camera; radius (E, M) of the obstacle"""
        w = np.where(seen, 1.0 / (self.c.err0 + self.c.err1 * dist) ** 2, 0.0)
        self.sum += w[..., None] * np.where(seen[..., None], xy, 0.0); self.w += w
        self.near = np.where(seen, np.minimum(self.near, dist), self.near); self.radius = np.where(seen, radius, self.radius)

    def trees(self) -> np.ndarray:
        """(E, M, 4) as the filter wants them; the error that is left makes them thicker"""
        on = self.w > 0
        xy = self.sum / np.maximum(self.w, 1e-12)[..., None]; r = self.radius + self.c.err0 + self.c.err1 * np.where(on, self.near, 0.0)
        return np.concatenate([xy, r[..., None], on[..., None]], -1) * on[..., None]


class SeenMap:
    def __init__(self, c: CameraConfig, start: np.ndarray, size=(24.0, 16.0), behind: float = 5.0, res: float = 0.1) -> None:
        """start (E, 2); the map reaches `behind` metres behind it (-x), size[0] in x and size[1] in y"""
        E = len(start); n = tuple(int(round(s / res)) for s in size); self.c, self.res = c, res
        self.S = np.zeros((E, *n), bool); self.x0 = start[:, 0] - behind; self.y0 = start[:, 1] - size[1] / 2
        X = self.x0[:, None] + res * np.arange(n[0]); Y = self.y0[:, None] + res * np.arange(n[1])
        self.S |= (X[:, :, None] - start[:, 0, None, None]) ** 2 + (Y[:, None] - start[:, 1, None, None]) ** 2 <= c.free ** 2
        self.F = np.zeros((E, *n), np.float32); self.field = Field(self.F, self.x0, self.y0, res, c.need, np.tile([1.0, 0.0], (E, 1)))
        for e in range(E):
            _distance(self.S[e], res, self.F[e])

    def look(self, e: int, x: float, y: float, heading: float, trees: np.ndarray) -> None:
        """a picture taken by vehicle e at (x, y); trees (M, 4) known then"""
        c = self.c; S = self.S[e]
        new = _look(S, self.x0[e], self.y0[e], self.res, x, y, heading, np.radians(c.left), np.radians(c.right), c.reach, c.marker / 2, trees)
        for m in range(len(trees)):                                      # where a known obstacle stands there is no other one
            if trees[m, 3] > 0.5:
                new |= _fill(S, self.x0[e], self.y0[e], self.res, trees[m, 0], trees[m, 1], trees[m, 2] + 0.1)
        if new:
            _distance(S, self.res, self.F[e])


@nb.njit(cache=True)
def _where(S, x0, y0, res, px, py, ex, ey, length, width, left, right, half, trees, keep):
    """Heading [rad] from which most of the unseen places near the way are in the picture. The way: from (px, py) along (ex, ey).
    Near ones count more, places hidden by known obstacles do not count. Nothing to see: along the way."""
    n = 72; w = np.zeros(3 * n); way = np.arctan2(ey, ex); r = length + width
    for i in range(max(int((px - r - x0) / res), 0), min(int((px + r - x0) / res) + 2, S.shape[0])):
        for j in range(max(int((py - r - y0) / res), 0), min(int((py + r - y0) / res) + 2, S.shape[1])):
            if S[i, j]:
                continue
            dx = x0 + i * res - px; dy = y0 + j * res - py; a = dx * ex + dy * ey; b = abs(dy * ex - dx * ey)
            if a < 0.0 or a > length or b > width:
                continue
            d = np.sqrt(dx * dx + dy * dy); ok = True
            for m in range(trees.shape[0]):
                if trees[m, 3] > 0.5:
                    tx = trees[m, 0] - px; ty = trees[m, 1] - py; t = (tx * dx + ty * dy) / max(d, 1e-6)
                    if 0.0 < t < d and tx * tx + ty * ty - t * t < trees[m, 2] ** 2:
                        ok = False; break
            if ok:
                g = (np.arctan2(dy, dx) - way + np.pi) % (2 * np.pi) - np.pi
                w[n + int((g + np.pi) / (2 * np.pi) * n) % n] += (1.0 - 0.7 * b / width) / (0.5 + a)
    tot = w.sum()
    if tot < keep:
        return way
    best = -1.0; out = 0.0; lo = int(np.ceil((-right + half) / (2 * np.pi) * n)); hi = int(np.floor((left - half) / (2 * np.pi) * n))
    for k in range(-n // 4, n // 4 + 1):                              # up to 90 degrees off the way, in steps of 5
        q = 0.0
        for j in range(k + lo, k + hi):
            q += w[n + n // 2 + j]
        q = q / tot - 0.02 * abs(k)
        if q > best:
            best = q; out = k * 2 * np.pi / n
    return way + out


@nb.njit(cache=True)
def _fill(S, x0, y0, res, cx, cy, r):
    new = False
    for i in range(max(int((cx - r - x0) / res), 0), min(int((cx + r - x0) / res) + 2, S.shape[0])):
        for j in range(max(int((cy - r - y0) / res), 0), min(int((cy + r - y0) / res) + 2, S.shape[1])):
            if not S[i, j] and (x0 + i * res - cx) ** 2 + (y0 + j * res - cy) ** 2 <= r * r:
                S[i, j] = True; new = True
    return new


def in_view(c: CameraConfig, p: np.ndarray, heading: np.ndarray, trees: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulation: which of the true obstacles (E, M, 4) are read from p (E, 2), their distance and direction from the nose."""
    d = trees[..., :2] - p[:, None]; R = np.sqrt((d ** 2).sum(-1) + 1e-12); b = np.arctan2(d[..., 1], d[..., 0]); on = trees[..., 3] > 0.5
    a = (b - heading[:, None] + np.pi) % (2 * np.pi) - np.pi; w = np.arctan(c.marker / 2 / R)
    ok = on & (R <= c.reach) & (a <= np.radians(c.left) - w) & (a >= -np.radians(c.right) + w)
    half = np.arcsin(np.minimum(trees[..., 2] / R, 1.0))
    hidden = (np.abs((b[:, :, None] - b[:, None] + np.pi) % (2 * np.pi) - np.pi) < half[:, None]) & (R[:, :, None] > R[:, None]) & on[:, None]
    hidden[:, np.arange(R.shape[1]), np.arange(R.shape[1])] = False
    return ok & ~hidden.any(2), R, a


class SimCamera:
    """The camera in the simulation: true obstacles in, what the filter knows out."""

    def __init__(self, c: CameraConfig, trees: np.ndarray, start: np.ndarray, rng, scan: float = 0.0, **size) -> None:
        E, M = trees.shape[:2]; self.c, self.true, self.rng = c, trees, rng
        self.map, self.space = MarkerMap(c, E, M), SeenMap(c, start, **size)
        self.scale = 1.0 + c.range_scale * rng.uniform(-1, 1, E); self.bias = np.radians(c.angle_bias) * rng.uniform(-1, 1, E); self.k = 0; self.old = []
        self.scan, self.start = scan, start

    def shoot(self, p_true, h_true, p_est, h_est, active) -> None:
        c = self.c; ok, R, a = in_view(c, p_true, h_true, self.true); n = self.rng.normal(size=(2, *R.shape))
        r = R * self.scale[:, None] + c.range_noise * R ** 2 * n[0]; b = h_est[:, None] + a + self.bias[:, None] + np.radians(c.angle_noise) * n[1]
        self.map.add(ok & active[:, None], p_est[:, None] + r[..., None] * np.stack([np.cos(b), np.sin(b)], -1), R, self.true[..., 2])
        T = self.map.trees()
        for e in np.flatnonzero(active):
            self.space.look(e, *p_est[e], h_est[e], T[e])

    def step(self, x_true, x_est, active, dt) -> tuple[np.ndarray, Field]:
        """once per control step; the pictures are used `age` later"""
        yaw = lambda q: np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        if self.k == 0:                                                  # before the start it has looked around, by `scan` to both sides
            for s in np.unique(np.concatenate([[0.0], np.arange(-self.scan, self.scan + 1e-9, 5.0)])):
                self.shoot(x_true[:, :2], yaw(x_true[:, 6:10]) + np.radians(s), x_est[:, :2], yaw(x_est[:, 6:10]) + np.radians(s), active)
        elif self.k % self.c.period == 0:
            self.old.append((self.k * dt, x_true[:, :2].copy(), yaw(x_true[:, 6:10]), x_est[:, :2].copy(), yaw(x_est[:, 6:10]), active.copy()))
        while self.old and self.k * dt - self.old[0][0] >= self.c.age - 1e-9:
            _, *shot, was = self.old.pop(0); self.shoot(*shot, was & active)
        self.k += 1
        return self.map.trees(), self.space.field


class Gaze:
    """Where the nose points: at the unseen places near the way to the target.

    The motion of the vehicle is the same in every horizontal frame. So the controller works in a frame that is turned with the nose (`turned`), where
    the nose points along x as it always did. `psi` changes slowly, and only while new plans are certified: a stored plan is turned with the frame."""

    def __init__(self, c: CameraConfig, m, E: int, rate: float = 0.3, length: float = 4.0, width: float = 1.4, follow_task: bool = False) -> None:
        from dsrl_rescue.nominal import Nominal, NominalConfig
        self.c, self.rate, self.length, self.width = c, rate, length, width
        self.psi = np.zeros(E); self.want = np.zeros(E); self.speed = np.zeros(E); self.side = None; self.k = 0
        self.last, self.follow_task = None, follow_task
        self.way = Nominal(m, NominalConfig(margin=m.r_drone + 0.5))

    def update(self, z: np.ndarray, goal: np.ndarray, trees: np.ndarray, seen: SeenMap, free: np.ndarray, dt: float) -> np.ndarray:
        """free (E,): the last decision was a new plan. Returns by how much the frame turned (E,); `speed`: its rate [rad/s]"""
        if self.k % self.c.period == 0:
            x = z.copy()
            if self.side is not None:
                x[:, 3:5] = self.side
            self.side = self.way.heading(x, goal, trees); c = self.c
            for e in range(len(z)):
                self.want[e] = _where(seen.S[e], seen.x0[e], seen.y0[e], seen.res, z[e, 0], z[e, 1], self.side[e, 0], self.side[e, 1], self.length, self.width,
                                      np.radians(c.left), np.radians(c.right), np.radians(3.0), trees[e], 1.0)
        self.k += 1
        gap = (self.want - self.psi + np.pi) % (2 * np.pi) - np.pi
        step = np.clip(gap, -self.rate * dt, self.rate * dt) * free
        self.psi = self.psi + step; self.speed = step / dt
        return step


def turned(psi: np.ndarray, z: np.ndarray, goal: np.ndarray, trees: np.ndarray, d: np.ndarray, hazards: np.ndarray) -> tuple:
    """States, target, obstacles and push in the frame turned by psi (E,)."""
    c, s = np.cos(psi), np.sin(psi)

    def r(a: np.ndarray, i: int = 0) -> np.ndarray:
        k = (slice(None),) + (None,) * (a.ndim - 2); a[..., i], a[..., i + 1] = c[k] * a[..., i] + s[k] * a[..., i + 1], c[k] * a[..., i + 1] - s[k] * a[..., i]
        return a
    h, g = np.cos(psi / 2)[(slice(None),) + (None,) * (z.ndim - 2)], np.sin(psi / 2)[(slice(None),) + (None,) * (z.ndim - 2)]
    x = r(r(z.copy()), 3); q = z[..., 6:10]                             # q' = q_z(-psi) q
    x[..., 6], x[..., 7], x[..., 8], x[..., 9] = h * q[..., 0] + g * q[..., 3], h * q[..., 1] + g * q[..., 2], h * q[..., 2] - g * q[..., 1], h * q[..., 3] - g * q[..., 0]
    return x, r(goal.copy()), r(trees.copy()), r(d.copy()), r(r(hazards.copy()), 2)
