"""Example: distance of coloured obstacles from their width in the picture. A starting point for a detector without markers (docs/HANDOVER_COLOUR.md).

An upright round pillar of known width W, seen between the directions b1 (left edge) and b2 (right edge), has its axis at (W / 2) / sin((b1 - b2) / 2)
from the camera, in the direction in the middle. This example needs a LEVEL camera: leaning 5 degrees or more it misses pillars. Round, because a square box looks 1.0 to 1.4 times as wide, depending on how it stands.

On the Pi: camera.sh colour 0.40 [--hue 170 10]     prints what it finds; every second also ~/dsrl_camera/colour.jpg with the outlines"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .vision import Camera


@dataclass
class Pillar:
    p: np.ndarray                  # its axis at the height of the camera: x forward, y left [m], frame "camera"
    left: float                    # edges in the picture [px]
    right: float
    top: int
    bottom: int
    whole: bool                    # False: it reaches the left or right side of the picture, or a part of it is hidden. Then the distance is wrong

    @property
    def distance(self) -> float:
        return float(np.hypot(*self.p))


def mask(bgr: np.ndarray, hue=(170, 10), saturation=110, value=50) -> np.ndarray:
    """255 where the colour is right. Hue as OpenCV has it, 0 to 180; red is around 0, so its range goes over the end"""
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)); a, b = hue
    ok = ((h >= a) & (h <= b)) if a <= b else ((h >= a) | (h <= b))
    m = (ok & (s >= saturation) & (v >= value)).astype(np.uint8) * 255
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def find(bgr: np.ndarray, cam: Camera, width: float, smallest: int = 12, **colour) -> list[Pillar]:
    """Pillars of `width` metres, nearest first. smallest: narrower things are left out [px]"""
    h, w = bgr.shape[:2]; cam = cam.scaled((w, h)); m = mask(bgr, **colour); out = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if bw < smallest or bh < smallest or area < 0.6 * bw * bh:                  # a pillar fills its frame
            continue
        part = lab[y:y + bh, x:x + bw] == i; rows = np.flatnonzero(part.sum(1) > 0.5 * bw)
        rows = rows[len(rows) // 6:len(rows) - len(rows) // 6]                         # not the ends
        if not len(rows):
            continue
        a = part[rows].argmax(1); b = bw - part[rows][:, ::-1].argmax(1); v = y + rows.mean()
        l, r = x + np.median(a) - 0.5, x + np.median(b) - 0.5                          # between the last pixel outside and the first one inside
        q = cv2.undistortPoints(np.array([[[l, v]], [[r, v]]], np.float64), cam.K, cam.dist)[:, 0, 0]
        b1, b2 = -np.arctan(q); d = 0.5 * width / np.sin((b1 - b2) / 2); mid = (b1 + b2) / 2
        rest = np.percentile(np.stack([a, bw - b]), 90) < max(0.08 * bw, 3)             # straight edges on both sides
        out.append(Pillar(d * np.array([np.cos(mid), np.sin(mid)]), l, r, y, y + bh, bool(x > 2 and x + bw < w - 2 and rest)))
    return sorted(out, key=lambda q: q.distance)


def main() -> None:
    import argparse
    import time

    from .pi_camera import PiCamera
    from .vision import HOME
    a = argparse.ArgumentParser(); a.add_argument("width", type=float); a.add_argument("--hue", type=int, nargs=2, default=(170, 10))
    a.add_argument("--saturation", type=int, default=110); a.add_argument("--value", type=int, default=50); a.add_argument("--half", action="store_true")
    a.add_argument("--exposure", type=int, default=0, help="microseconds, 0: automatic"); a.add_argument("--gains", type=float, nargs=2, help="red and blue, fixed"); a = a.parse_args()
    f = HOME / "calibration.yaml"; cam = Camera.load(f) if f.exists() else Camera.nominal(); HOME.mkdir(parents=True, exist_ok=True)
    c = PiCamera((820, 616) if a.half else (1640, 1232), exposure_us=a.exposure, colour=True, colour_gains=a.gains); n, t, busy, old = 0, time.monotonic(), 0.0, 0.0
    try:
        while True:
            g, age = c.newest(); s = time.perf_counter(); P = find(g, cam, a.width, hue=a.hue, saturation=a.saturation, value=a.value); busy += time.perf_counter() - s; old += age; n += 1
            if time.monotonic() - t < 1.0:
                continue
            print(f"{n / (time.monotonic() - t):4.1f} pictures/s, {1e3 * busy / n:3.0f} ms each, {1e3 * old / n:3.0f} ms old before that, colour gains {c.info.get('ColourGains')} | "
                  + ("   ".join(f"{q.distance:.2f} m (left {q.p[1]:+.2f}{'' if q.whole else ', NOT WHOLE'})" for q in P) or "nothing of this colour"), flush=True)
            for q in P:
                cv2.rectangle(g, (int(q.left), int(q.top)), (int(q.right), int(q.bottom)), (0, 255, 0) if q.whole else (0, 200, 255), 3)
            cv2.imwrite(str(HOME / "colour.jpg"), cv2.resize(g, (820, 616), interpolation=cv2.INTER_AREA)); n, t, busy, old = 0, time.monotonic(), 0.0, 0.0
    except KeyboardInterrupt:
        pass
    finally:
        c.close()


if __name__ == "__main__":
    main()
