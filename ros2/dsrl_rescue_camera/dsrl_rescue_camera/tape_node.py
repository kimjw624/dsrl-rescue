"""Check against a tape measure: put a marker at a measured distance and run

  ros2 run dsrl_rescue_camera tape 2.0            distance from the lens to the middle of the marker [m]; --id 3 if several are in view

It averages 30 readings, adds a line to ~/dsrl_camera/tape.csv and shows all lines so far. `tape --new` starts a new list."""
import argparse
import csv
import sys
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from visualization_msgs.msg import MarkerArray

from .vision import HOME

FILE, N = HOME / "tape.csv", 30


def table() -> None:
    R = [(float(r["tape_m"]), float(r["camera_m"]), float(r["scatter_mm"])) for r in csv.DictReader(open(FILE))]
    print("\n   tape    camera    error   scatter")
    for t, c, s in R:
        print(f"  {t:5.2f} m  {c:6.3f} m  {100 * (c - t):+5.1f} cm  {s:4.0f} mm   {'ok' if abs(c - t) <= max(0.03, 0.03 * t) else 'TOO FAR OFF'}")
    t, c = np.array(R)[:, :2].T
    if len(np.unique(t)) >= 3:
        k, o = np.polyfit(t, c, 1)
        print(f"\n  together: camera = {k:.3f} x tape {100 * o:+.1f} cm")
        if abs(k - 1) > 0.02:
            print(f"  All distances are wrong by the same share: measure the black square of the marker again. It would fit a square of {1 / k:.3f} x the size you gave.")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("distance", type=float, nargs="?"); a.add_argument("--id", type=int); a.add_argument("--new", action="store_true"); o = a.parse_args()
    if o.new and FILE.exists():
        FILE.rename(FILE.with_name(time.strftime("tape_until_%m%d_%H%M%S.csv")))
    if o.distance is None:
        return
    rclpy.init(); node = rclpy.create_node("tape"); D, ids, t0 = [], set(), time.time()

    def read(m):
        S = {k.id: np.linalg.norm([k.pose.position.x, k.pose.position.y, k.pose.position.z]) for k in m.markers if k.ns == "seen"}
        ids.update(S)
        if o.id is None and len(S) > 1:
            node.destroy_node(); sys.exit(f"markers {sorted(S)} are in view: say which one with --id")
        if S and (o.id is None or o.id in S):
            D.append(S[o.id if o.id is not None else next(iter(S))])
    node.create_subscription(MarkerArray, "/camera/markers", read, 5)
    try:
        while len(D) < N and time.time() - t0 < 15:
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    if len(D) < 5:
        sys.exit(f"only {len(D)} readings in 15 s. " + (f"In view: markers {sorted(ids)}." if ids else "No marker in view, or the camera node is not running."))
    HOME.mkdir(parents=True, exist_ok=True); new = not FILE.exists(); d = float(np.median(D))
    with open(FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "marker", "tape_m", "camera_m", "scatter_mm", "readings"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), o.id if o.id is not None else sorted(ids)[0], o.distance, round(d, 4), round(1e3 * float(np.std(D)), 1), len(D)])
    table()


if __name__ == "__main__":
    main()
