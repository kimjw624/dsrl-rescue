"""Drawn camera pictures with known positions: to try everything without a camera, and for the tests."""
from __future__ import annotations

import cv2
import numpy as np

from .vision import DICT, FULL, Board, Camera


def marker_texture(i: int, cell: int = 40) -> np.ndarray:
    """marker with a white border of one cell; the whole is 8 cells wide, the marker 6"""
    t = np.full((8 * cell, 8 * cell), 235, np.uint8); d = cv2.aruco.getPredefinedDictionary(DICT)
    f = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    t[cell:7 * cell, cell:7 * cell] = np.where(f(d, i, 6 * cell) > 127, 235, 25)
    return t


def board_texture(sq: int = 80) -> np.ndarray:
    """the calibration board with a white border of half a square: 8 x 6 squares"""
    t = np.full((6 * sq, 8 * sq), 235, np.uint8); d = cv2.aruco.getPredefinedDictionary(DICT); h = sq // 2
    f = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    for r in range(Board.ROWS):
        for c in range(Board.COLS):
            y, x = h + r * sq, h + c * sq
            if (c, r) in Board.white:
                k = int(sq * Board.SHARE); o = (sq - k) // 2
                t[y + o:y + o + k, x + o:x + o + k] = np.where(f(d, Board.FIRST + Board.white.index((c, r)), k) > 127, 235, 25)
            else:
                t[y:y + sq, x:x + sq] = 25
    return t


def turn(yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    """rotation of a sheet that faces the camera at zero: about the vertical, the sideways and the viewing axis [rad]"""
    c, s = np.cos, np.sin
    Ry = np.array([[c(yaw), 0, s(yaw)], [0, 1, 0], [-s(yaw), 0, c(yaw)]]); Rx = np.array([[1, 0, 0], [0, c(pitch), -s(pitch)], [0, s(pitch), c(pitch)]])
    return Ry @ Rx @ np.array([[c(roll), -s(roll), 0], [s(roll), c(roll), 0], [0, 0, 1]])


class Studio:
    """true: the camera that takes the pictures (with its distortion)"""

    def __init__(self, true: Camera | None = None, seed: int = 0) -> None:
        self.cam = true or Camera.nominal(FULL); w, h = self.cam.size
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-8)
        g = np.stack([u, v], -1).reshape(-1, 1, 2)
        n = (cv2.undistortPointsIter(g, self.cam.K, self.cam.dist, None, None, crit) if hasattr(cv2, "undistortPointsIter") else cv2.undistortPoints(g, self.cam.K, self.cam.dist))
        self.rays = n.reshape(h, w, 2); self.rng = np.random.default_rng(seed)
        self.back = cv2.resize(self.rng.integers(80, 170, (h // 60, w // 60), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)

    def picture(self, sheets, noise=3.0, blur=0.6) -> np.ndarray:
        """sheets: (texture, width of the whole sheet [m], R, centre in the camera frame [m]); far ones first"""
        im = self.back.copy(); w, h = self.cam.size
        for tex, width, R, c in sheets:
            c = np.asarray(c, float); H, W = tex.shape; height = width * H / W
            q = np.array([[-width, -height, 0], [width, -height, 0], [width, height, 0], [-width, height, 0]]) / 2 @ R.T + c
            if q[:, 2].min() < 0.05:
                continue
            uv = cv2.projectPoints(q, np.zeros(3), np.zeros(3), self.cam.K, self.cam.dist)[0].reshape(4, 2)
            x0, y0 = np.clip(np.floor(uv.min(0)).astype(int) - 3, 0, [w, h]); x1, y1 = np.clip(np.ceil(uv.max(0)).astype(int) + 4, 0, [w, h])
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            k = np.linalg.norm(uv[1] - uv[0]) / W * 1.6                                 # about 1.6 texture points per picture point
            t = cv2.resize(tex, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else tex
            M = np.linalg.inv(np.stack([R[:, 0], R[:, 1], c], 1)).astype(np.float32); r = self.rays[y0:y1, x0:x1]
            d = M[2, 0] * r[..., 0] + M[2, 1] * r[..., 1] + M[2, 2]
            X = (M[0, 0] * r[..., 0] + M[0, 1] * r[..., 1] + M[0, 2]) / d; Y = (M[1, 0] * r[..., 0] + M[1, 1] * r[..., 1] + M[1, 2]) / d
            g = cv2.remap(t, ((X / width + 0.5) * t.shape[1] - 0.5).astype(np.float32), ((Y / height + 0.5) * t.shape[0] - 0.5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            on = (np.abs(X) < width / 2) & (np.abs(Y) < height / 2)
            im[y0:y1, x0:x1][on] = g[on]
        im = cv2.GaussianBlur(im, (0, 0), blur)
        return np.clip(im + self.rng.normal(0, noise, im.shape).astype(np.float32), 0, 255).astype(np.uint8) if noise else im


def marker_sheet(i: int, size: float, centre, yaw=0.0, pitch=0.0, roll=0.0):
    return marker_texture(i), size * 8 / 6, turn(yaw, pitch, roll), centre


def board_sheet(square: float, centre, yaw=0.0, pitch=0.0, roll=0.0):
    return board_texture(), square * 8, turn(yaw, pitch, roll), centre
