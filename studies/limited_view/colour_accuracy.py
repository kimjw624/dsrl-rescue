"""Distance of red round pillars from their width, on drawn pictures of the real camera v2 (calibration of 2026-12-28), and what an ArUco marker gave
in the same kind of test (marker_accuracy.json).   python3 studies/limited_view/colour_accuracy.py 24"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1] / "ros2/dsrl_rescue_camera"), str(HERE.parents[1] / "tests")]
from draw_pillar import Scene  # noqa: E402
from dsrl_rescue_camera import colour, vision  # noqa: E402

CAM = vision.Camera((1640, 1232), np.array([[1275.2, 0, 808], [0, 1275.2, 574], [0, 0, 1]]), np.array([0.153, -0.278, 0, 0, 0]))


def case(a):
    width, half, blur, n = a; cv2.setNumThreads(1); size = (820, 616) if half else (1640, 1232); S = Scene(CAM, size); out = []
    for d in (2.0, 3.0, 4.0, 6.0, 8.0):
        rng = np.random.default_rng(int(100 * d) + 7 * half); e = []; seen = 0
        for _ in range(n):
            t = d * rng.uniform(0.95, 1.05); at = rng.uniform(-0.4, 0.4)
            q = [p for p in colour.find(S.picture([(t, at, width, -0.8, 0.5)], rng, blur=blur * (0.5 if half else 1)), CAM, width, smallest=8) if p.whole]
            seen += len(q) == 1; e += [q[0].distance / t - 1] if len(q) == 1 else []
        out.append(dict(width=width, half=half, blur=blur, dist=d, n=n, found=seen / n, bias=float(np.mean(e)) * d, e95=float(np.quantile(np.abs(e), 0.95)) * d))
    return out


if __name__ == "__main__":
    J = [(w, h, b, int(sys.argv[1])) for w in (0.3, 0.4) for h in (False, True) for b in (1.0, 3.0)]
    with ProcessPoolExecutor(2) as p:
        R = [r for q in p.map(case, J) for r in q]
    (HERE / "colour_accuracy.json").write_text(json.dumps(R))
    for r in R:
        print(f"{r['width']} m, {'820' if r['half'] else '1640'} px, blur {r['blur']:.0f}: {r['dist']:.0f} m  found {r['found']:.2f}  mean error {100 * r['bias']:+5.1f} cm  95 % {100 * r['e95']:5.1f} cm")
