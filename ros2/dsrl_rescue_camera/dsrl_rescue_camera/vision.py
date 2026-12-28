"""Everything that needs no ROS: the camera model, ArUco markers and their positions, the calibration board, the calibration.

Camera frame as OpenCV has it: x right, y down, z forward [m]. Works with OpenCV 4.6 (Ubuntu 24.04) and later."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

DICT = cv2.aruco.DICT_4X4_50
FULL = (1640, 1232)                                  # camera v2: largest picture that shows the whole view and is fast
F_NOMINAL = 1283.0                                   # usual for a camera v2 at 1640: 1281 and 1288 in raspicam_node, 1275 ours. The data sheet's 62.2 deg would be 1359
HOME = Path.home() / "dsrl_camera"                   # calibration and measurements go here


# ------------------------------------------------------------------------------------------------ camera
@dataclass
class Camera:
    size: tuple[int, int]                            # (width, height) the numbers below belong to
    K: np.ndarray
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    name: str = "nominal"

    @staticmethod
    def nominal(size=FULL) -> "Camera":
        w, h = size; f = F_NOMINAL * w / FULL[0]
        return Camera((w, h), np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]]))

    def scaled(self, size) -> "Camera":
        """the same camera with a picture of another size (same view)"""
        if tuple(size) == tuple(self.size):
            return self
        sx, sy = size[0] / self.size[0], size[1] / self.size[1]
        if abs(sx / sy - 1) > 0.01:
            raise ValueError(f"a {size[0]}x{size[1]} picture does not show the same view as the calibrated {self.size[0]}x{self.size[1]}")
        K = self.K.copy(); K[0, 0] *= sx; K[1, 1] *= sy; K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5; K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        return Camera(tuple(size), K, self.dist, self.name)

    def save(self, path) -> None:
        """ROS's camera_info file format, so that other ROS nodes can read it too"""
        m = lambda a, r, c: {"rows": r, "cols": c, "data": [float(round(v, 8)) for v in np.ravel(a)]}
        P = np.hstack([self.K, np.zeros((3, 1))])
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(
            {"image_width": int(self.size[0]), "image_height": int(self.size[1]), "camera_name": self.name, "camera_matrix": m(self.K, 3, 3),
             "distortion_model": "plumb_bob", "distortion_coefficients": m(self.dist, 1, 5), "rectification_matrix": m(np.eye(3), 3, 3), "projection_matrix": m(P, 3, 4)},
            sort_keys=False))

    @staticmethod
    def load(path) -> "Camera":
        d = yaml.safe_load(Path(path).read_text())
        return Camera((d["image_width"], d["image_height"]), np.array(d["camera_matrix"]["data"], float).reshape(3, 3),
                      np.array(d["distortion_coefficients"]["data"], float), d.get("camera_name", ""))


def to_gray(data, width: int, height: int, step: int, encoding: str) -> np.ndarray:
    """brightness picture from the bytes of a sensor_msgs/Image"""
    a = np.frombuffer(data, np.uint8)
    e = encoding.lower()
    if e in ("mono8", "8uc1") or e.startswith(("nv", "yuv420", "i420")):          # the brightness comes first in these
        return np.ascontiguousarray(a[:step * height].reshape(height, step)[:, :width])
    if e in ("yuv422_yuy2", "yuyv"):
        return np.ascontiguousarray(a[:step * height].reshape(height, step)[:, 0:2 * width:2])
    if e in ("yuv422", "uyvy"):
        return np.ascontiguousarray(a[:step * height].reshape(height, step)[:, 1:2 * width:2])
    code = {"bgr8": (3, cv2.COLOR_BGR2GRAY), "rgb8": (3, cv2.COLOR_RGB2GRAY), "bgra8": (4, cv2.COLOR_BGRA2GRAY), "rgba8": (4, cv2.COLOR_RGBA2GRAY)}
    if e not in code:
        raise ValueError(f"unknown picture format {encoding}")
    n, c = code[e]
    return cv2.cvtColor(np.ascontiguousarray(a[:step * height].reshape(height, step)[:, :n * width].reshape(height, width, n)), c)


# ------------------------------------------------------------------------------------------------ markers
@dataclass
class Seen:
    id: int
    corners: np.ndarray                              # (4, 2) px
    p: np.ndarray                                    # centre of the marker in the camera frame [m]
    err: float                                       # how badly the four corners fit [px]

    @property
    def distance(self) -> float:
        """from the camera to the centre of the marker, as a tape measures it"""
        return float(np.linalg.norm(self.p))


class Finder:
    def __init__(self) -> None:
        if not hasattr(cv2, "aruco"):
            raise RuntimeError("this OpenCV has no ArUco: sudo apt install python3-opencv, and pip uninstall opencv-python if that was installed")
        new = hasattr(cv2.aruco, "ArucoDetector")                                   # 4.7 changed the interface
        self.dict = cv2.aruco.getPredefinedDictionary(DICT)
        p = cv2.aruco.DetectorParameters() if new else cv2.aruco.DetectorParameters_create()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.par = p
        self.run = cv2.aruco.ArucoDetector(self.dict, p).detectMarkers if new else (lambda g: cv2.aruco.detectMarkers(g, self.dict, parameters=p))

    def corners(self, gray: np.ndarray) -> dict[int, np.ndarray]:
        for k in ("adaptiveThreshWinSizeMin", "adaptiveThreshWinSizeMax"):          # one threshold window: three times as fast
            setattr(self.par, k, 23 if gray.shape[1] > 1000 else 13)
        c, ids, _ = self.run(gray)
        out, twice = {}, set()
        for i, q in zip([] if ids is None else np.ravel(ids).tolist(), c):
            (twice.add(i) if i in out else out.__setitem__(i, np.asarray(q, np.float64).reshape(4, 2)))
        return {i: q for i, q in out.items() if i not in twice}                     # the same number twice: cannot be told apart


def locate(corners: np.ndarray, size: float, cam: Camera) -> tuple[np.ndarray, float]:
    """centre [m] of a square marker of side `size` and the corner error [px]"""
    h = size / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    ok, rv, tv = cv2.solvePnP(obj, corners, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    q = cv2.projectPoints(obj, rv, tv, cam.K, cam.dist)[0].reshape(4, 2)
    return tv.ravel(), float(np.sqrt(np.mean(np.sum((q - corners) ** 2, 1))))


def see(gray: np.ndarray, finder: Finder, cam: Camera, size: float, sizes: dict[int, float] | None = None) -> list[Seen]:
    cam = cam.scaled(gray.shape[::-1])
    out = []
    for i, c in sorted(finder.corners(gray).items()):
        if i < Board.FIRST:
            p, e = locate(c, (sizes or {}).get(i, size), cam); out.append(Seen(i, c, p, e))
    return out


# ------------------------------------------------------------------------------------------------ calibration board
class Board:
    """Chessboard with a marker in every white square (7 x 5), so a part of it is enough. Only the corners of the squares are used.
    The size of the squares does not matter for the calibration: print it on A4 or A3, but flat."""
    COLS, ROWS, FIRST, SHARE = 7, 5, 30, 0.75        # squares; number of the first marker; marker side / square side
    white = [(i % 7, i // 7) for i in range(35) if (i % 7 + i // 7) % 2]
    inner = np.array([[1 + i % 6, 1 + i // 6] for i in range(24)], float)                  # 24 corners, in squares

    @classmethod
    def marker(cls, i: int) -> np.ndarray:
        c, r = cls.white[i - cls.FIRST]; a = (1 - cls.SHARE) / 2; b = 1 - a
        return np.array([[c + a, r + a], [c + b, r + a], [c + b, r + b], [c + a, r + b]])

    @classmethod
    def find(cls, gray: np.ndarray, finder: Finder, found: dict | None = None):
        """(numbers, pixel positions) of the visible corners, or None"""
        m = {i: q for i, q in (finder.corners(gray) if found is None else found).items() if cls.FIRST <= i < cls.FIRST + len(cls.white)}
        if len(m) < 4:
            return None
        H, ok = cv2.findHomography(np.concatenate([cls.marker(i) for i in m]), np.concatenate(list(m.values())), cv2.RANSAC, 4.0)
        if H is None or ok.mean() < 0.7:
            return None
        ids, px = [], []
        for k, s in enumerate(cls.inner):
            near = [i for i in m if np.abs(cls.marker(i).mean(0) - s).max() < 0.6]              # a corner lies between two white squares
            if len(near) < 2:
                continue
            A, B = np.concatenate([cls.marker(i) for i in near]), np.concatenate([m[i] for i in near])
            L = cv2.findHomography(A, B)[0]                                                     # local, so that lens distortion does not matter
            if L is None:
                continue
            p, e = (cv2.perspectiveTransform(np.array([[s, s + [0.1, 0]]]), L)[0])
            side = 10 * np.linalg.norm(e - p); w = int(np.clip(side * 0.10, 2, 11))
            if 2 * w + 2 < min(p[0], p[1], gray.shape[1] - 1 - p[0], gray.shape[0] - 1 - p[1]):
                q = cv2.cornerSubPix(gray, np.float32([[p]]), (w, w), (-1, -1), (3, 40, 0.01))[0, 0]
                if np.linalg.norm(q - p) < 0.15 * side:
                    ids.append(k); px.append(q)
        return (np.array(ids), np.array(px, np.float64)) if len(ids) >= 10 else None


def view_of(ids: np.ndarray, px: np.ndarray, size) -> np.ndarray:
    """where and how the board is seen: centre x, y (0-1), size (0-1), tilt left-right, tilt up-down"""
    H = cv2.findHomography(Board.inner[ids], px)[0]
    c = cv2.perspectiveTransform(np.array([[[0, 0], [Board.COLS, 0], [Board.COLS, Board.ROWS], [0, Board.ROWS]]], float), H)[0]
    L = lambda i, j: np.linalg.norm(c[i] - c[j])
    ctr = px.mean(0) / size
    return np.array([*ctr, np.sqrt(L(0, 1) * L(1, 2)) / size[0], np.log(L(1, 2) / L(0, 3)), np.log(L(0, 1) / L(3, 2))])


class Collector:
    """keeps views of the board that differ from those it has, and says what is missing"""
    WANT = 30

    def __init__(self, size) -> None:
        self.size, self.views, self.kind = tuple(size), [], []
        self.cover = np.zeros((3, 3), int)

    def offer(self, ids, px) -> bool:
        v = view_of(ids, px, self.size)
        if self.kind and min(np.abs((v - k) / [0.12, 0.12, 0.12, 0.10, 0.10]).max() for k in self.kind) < 1:
            return False
        self.views.append((ids, px)); self.kind.append(v)
        g = np.clip((px / self.size * 3).astype(int), 0, 2); np.add.at(self.cover, (g[:, 1], g[:, 0]), 1)
        return True

    def missing(self) -> list[str]:
        k = np.array(self.kind).reshape(-1, 5); out = []
        words = [["top left", "top middle", "top right"], ["middle left", "centre", "middle right"], ["bottom left", "bottom middle", "bottom right"]]
        thin = [words[r][c] for r in range(3) for c in range(3) if self.cover[r, c] < 24]
        if thin:
            out.append("move the board to the " + ", ".join(thin[:3]) + " of the picture")
        for j, edge in ((3, "short"), (4, "long")):
            if min((k[:, j] > 0.12).sum(), (k[:, j] < -0.12).sum()) < 3:
                out.append(f"close to the camera, tilt one {edge} edge of the board towards it, then the other one")
        if not out and len(self.views) < self.WANT:
            out.append("more views, near and far, tilted")
        return out

    @property
    def done(self) -> bool:
        return len(self.views) >= self.WANT and not self.missing()


@dataclass
class Result:
    camera: Camera
    rms: float                                       # fit of all corners [px]
    check: float                                     # corners of views left out of the fit [px]
    f_std: float                                     # uncertainty of the focal length [px]
    used: int
    dropped: int


def calibrate(views, size) -> Result:
    obj = lambda ids: np.float32(np.c_[Board.inner[ids], np.zeros(len(ids))])

    def fit(V):
        K0 = Camera.nominal(size).K
        r = cv2.calibrateCameraExtended([obj(i) for i, _ in V], [np.float32(p) for _, p in V], tuple(size), K0, np.zeros(5), flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3)
        return r[0], r[1], np.ravel(r[2])[:5], np.ravel(r[5]), np.ravel(r[7])

    def error(V, K, d):
        e = []
        for i, p in V:
            ok, rv, tv = cv2.solvePnP(obj(i), np.float32(p), K, d); e.append(cv2.projectPoints(obj(i), rv, tv, K, d)[0].reshape(-1, 2) - p)
        return float(np.sqrt(np.mean(np.sum(np.concatenate(e) ** 2, 1))))
    V = list(views); n0 = len(V)
    for _ in range(3):                                                              # blurred or bent views stand out: drop them
        _, _, _, _, each = fit(V); keep = each < max(2.5 * np.median(each), 0.5)
        if keep.all() or keep.sum() < 12:
            break
        V = [v for v, k in zip(V, keep) if k]
    rms, K, d, std, _ = fit(V)
    _, Kc, dc, _, _ = fit([v for j, v in enumerate(V) if j % 4])
    return Result(Camera(tuple(size), K, d, "camera_v2"), float(rms), error(V[::4], Kc, dc), float(std[0]), len(V), n0 - len(V))
