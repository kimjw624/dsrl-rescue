"""Calibration of the camera, in the terminal: move the printed board (docs/print/calibration_board_A4.pdf) in front of it.

  ros2 run dsrl_rescue_camera calibrate

The camera has to run: ros2 launch dsrl_rescue_camera camera.launch.py. It keeps a picture whenever the board is held still in a new place, says what is missing, and computes and saves when it has enough.
Ctrl-C ends it early (from 15 pictures on it still computes). Result: ~/dsrl_camera/calibration.yaml, used at once by the running camera node."""
import shutil
import sys
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from .vision import F_NOMINAL, FULL, HOME, Collector, calibrate


class Calibrate(Node):
    def __init__(self) -> None:
        super().__init__("calibrate")
        self.col, self.before, self.said, self.note = None, None, time.time(), "waiting for pictures from the camera"
        self.create_subscription(Float64MultiArray, "/camera/board", self.picture, 1)
        self.create_timer(3.0, self.hint)

    def picture(self, m: Float64MultiArray) -> None:
        t, width, height = m.data[0], int(m.data[1]), int(m.data[2]); a = np.array(m.data[3:]).reshape(-1, 3); b = (a[:, 0].astype(int), a[:, 1:])
        if self.col is None:
            self.col = Collector((width, height)); print(f"pictures of {width} x {height}. Hold the board in front of the camera.", flush=True)
        if not len(a):
            self.before, self.note = None, "board not seen (whole or mostly in the picture, 0.4 to 1 m away, good light)"; return
        now = {int(i): p for i, p in zip(*b)}
        old, self.before = self.before, (now, t)
        both = [i for i in now if old and i in old[0]]
        # moving at 40 px/s blurs by about 1 px at the longest exposure of 1/30 s
        if not both or max(np.linalg.norm(now[i] - old[0][i]) for i in both) > 40 * width / FULL[0] * max(t - old[1], 0.05):
            self.note = "hold it still for a moment"; return
        if self.col.offer(*b):
            self.said = time.time()
            print(f"  kept {len(self.col.views):2d} of {Collector.WANT}" + "".join(f" | {x}" for x in self.col.missing()[:1]), flush=True)
            if self.col.done:
                raise SystemExit
        self.note = "this place is done: move or tilt the board"

    def hint(self) -> None:
        if time.time() - self.said > 2.9:
            more = self.col.missing() if self.col and self.col.views else []
            print("  " + self.note + "".join(f" | {x}" for x in more[:1]), flush=True)


def finish(col) -> int:
    if col is None or len(col.views) < 15:
        print(f"\nonly {0 if col is None else len(col.views)} pictures: nothing computed"); return 1
    print(f"\ncomputing from {len(col.views)} pictures ...", flush=True)
    r = calibrate(col.views, col.size); f = r.camera.K[0, 0]; f0 = F_NOMINAL * col.size[0] / FULL[0]
    HOME.mkdir(parents=True, exist_ok=True)
    n = max(len(i) for i, _ in col.views); pad = lambda a: np.concatenate([a, np.full((n - len(a),) + a.shape[1:], np.nan)])
    np.savez_compressed(HOME / "calibration_views.npz", size=col.size, ids=np.stack([pad(i.astype(float)) for i, _ in col.views]), px=np.stack([pad(p) for _, p in col.views]))
    print(f"  focal length {f:.1f} px (usual for a camera v2: {f0:.0f}), uncertain by {r.f_std:.1f} px\n  centre {r.camera.K[0, 2]:.0f}, {r.camera.K[1, 2]:.0f} px; distortion {np.round(r.camera.dist[:2], 3).tolist()}\n"
          f"  corner error {r.rms:.2f} px, on pictures left out of the fit {r.check:.2f} px; {r.dropped} blurred pictures dropped")
    s = col.size[0] / FULL[0]; bad = []
    if r.check > 1.0 * max(s, 0.5):
        bad.append("the corners fit badly: is the board flat, the light good, the board held still?")
    if abs(f / f0 - 1) > 0.08:
        bad.append("the focal length is far from the usual one: is this a camera v2, and are the pictures tilted enough?")
    if r.f_std > 0.004 * f:
        bad.append("the focal length is uncertain: more tilted pictures, some of them close")
    if bad:
        r.camera.save(HOME / "calibration_rejected.yaml"); print("NOT GOOD: " + " ".join(bad) + "\nNothing was replaced. Run it again."); return 1
    target = HOME / "calibration.yaml"
    if target.exists():
        shutil.copy(target, HOME / "calibration_before.yaml")
    r.camera.save(target); print(f"GOOD. Saved: {target}\nNext: check distances with a tape measure (camera.sh tape 1.0)"); return 0


def main() -> None:
    rclpy.init(); node = Calibrate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    sys.exit(finish(node.col))


if __name__ == "__main__":
    main()
