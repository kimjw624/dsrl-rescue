"""Finds the markers in the camera's pictures and says where they are.

in   the Raspberry Pi's camera, read directly (pi_camera.py), or with source:=topic the pictures on /camera/image_raw (drawn ones, a simulator)
out  /camera/markers              visualization_msgs/MarkerArray, frame "camera" (x forward, y left, z up); namespace "seen": id = marker number,
                                  pose.position = its centre [m]. The other namespaces are drawings for RViz
     /camera/view/compressed      small picture with the markers outlined, for RViz over Wi-Fi
     /camera/board                corners of the calibration board: time, picture width, height, then number, x, y of each corner
The full pictures (2 MB) are not published: that would cost the Pi more than finding the markers. The time stamps say when a picture was taken.
"""
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import ColorRGBA, Float64MultiArray
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .vision import HOME, Board, Camera, Finder, locate, to_gray

ROS = lambda p: np.array([p[2], -p[0], -p[1]])                         # camera frame of OpenCV -> x forward, y left, z up
XYZ = lambda p: Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
RGBA = lambda r, g, b, a=1.0: ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))
COLOUR = [(0.13, 0.55, 0.95), (0.95, 0.55, 0.10), (0.20, 0.70, 0.35), (0.85, 0.25, 0.30), (0.55, 0.35, 0.80), (0.10, 0.70, 0.70)]


class Markers(Node):
    def __init__(self) -> None:
        super().__init__("markers")
        self.size = float(self.declare_parameter("marker_size", 0.16).value)
        self.file = self.declare_parameter("calibration", "").value or str(HOME / "calibration.yaml")
        self.stamp, self.cam, self.finder = None, None, Finder()
        self.n, self.busy, self.age, self.t_print, self.t_view, self.last = 0, 0.0, 0.0, time.time(), 0.0, {}
        self.pub = self.create_publisher(MarkerArray, "/camera/markers", 5)
        self.view = self.create_publisher(CompressedImage, "/camera/view/compressed", 1)
        self.board = self.create_publisher(Float64MultiArray, "/camera/board", 1)
        P = lambda k, v: self.declare_parameter(k, v).value
        size, self.pi, self.failed = {"full": (1640, 1232), "half": (820, 616)}[P("size", "full")], None, None
        if P("source", "pi") == "topic":
            self.create_subscription(Image, "/camera/image_raw", self.from_topic, 1)   # reliable: "best effort" lost a third of the 4 MB pictures
        else:
            from .pi_camera import PiCamera
            self.pi = PiCamera(size, P("rate", 15.0), P("exposure", 0), P("gain", 4.0))
            self.get_logger().info(f"camera: {self.pi.format} {size[0]} x {size[1]}")
        self.create_timer(1.0, self.report)
        self.tf, t = StaticTransformBroadcaster(self), TransformStamped()           # only so that RViz knows the frame
        t.header.stamp, t.header.frame_id, t.child_frame_id, t.transform.rotation.w = self.get_clock().now().to_msg(), "camera_mount", "camera", 1.0; self.tf.sendTransform(t)
        self.read_calibration()
        if self.pi:
            threading.Thread(target=self.from_camera, daemon=True).start()

    def read_calibration(self) -> None:
        try:
            import os
            s = os.stat(self.file).st_mtime
            if s != self.stamp:
                self.cam, self.stamp = Camera.load(self.file), s
                self.get_logger().info(f"calibration: {self.file}, f = {self.cam.K[0, 0]:.0f} px at {self.cam.size[0]} x {self.cam.size[1]}")
        except OSError:
            if self.cam is None:
                self.cam = Camera.nominal()
                self.get_logger().warning("not calibrated yet: distances from the usual values of a camera v2, a few per cent off")

    def from_topic(self, m: Image) -> None:
        self.picture(to_gray(m.data, m.width, m.height, m.step, m.encoding), m.header.stamp)

    def from_camera(self) -> None:
        try:
            while rclpy.ok():
                g, age = self.pi.newest()
                if self.n == 0 and not self.pi.whole_view:
                    self.get_logger().warning("the sensor cuts the edges off: the calibration does not fit this mode", throttle_duration_sec=10.0)
                self.picture(g, (self.get_clock().now() - Duration(nanoseconds=int(1e9 * age))).to_msg())
        except Exception as e:  # noqa: BLE001  the node must not go on silently without pictures
            if rclpy.ok():
                self.failed = f"{type(e).__name__}: {e}"

    def picture(self, g, stamp) -> None:
        t0 = time.perf_counter()
        h, w = g.shape; cam = self.cam.scaled((w, h))
        found = self.finder.corners(g); seen = {}
        for i, c in found.items():
            if i < Board.FIRST:
                p, e = locate(c, self.size, cam); seen[i] = (ROS(p), e)
        self.publish(stamp, seen, g.shape[1] / 2 / cam.K[0, 0])
        if self.board.get_subscription_count():
            b = Board.find(g, self.finder, found); t = stamp.sec + 1e-9 * stamp.nanosec
            self.board.publish(Float64MultiArray(data=[t, float(w), float(h)] + ([] if b is None else np.c_[b].ravel().tolist())))
        now = time.time()
        if now - self.t_view > 0.2 and self.view.get_subscription_count():
            self.t_view = now; self.small(stamp, g, found, seen)
        self.n += 1; self.busy += time.perf_counter() - t0; self.last = seen
        self.age += (self.get_clock().now() - Time.from_msg(stamp)).nanoseconds * 1e-9

    def small(self, stamp, g, found, seen) -> None:
        s = 640 / g.shape[1]; v = cv2.cvtColor(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        for i, c in found.items():
            q = np.int32(np.round(c * s)); col = tuple(int(255 * x) for x in COLOUR[i % 6][::-1]) if i in seen else (90, 200, 90)
            cv2.polylines(v, [q], True, col, 2 if i in seen else 1, cv2.LINE_AA)
            if i in seen:
                d = np.linalg.norm(seen[i][0]); at = (int(q[:, 0].min()), max(int(q[:, 1].min()) - 6, 14))
                for w, k in ((4, (0, 0, 0)), (1, (255, 255, 255))):
                    cv2.putText(v, f"{i}: {d:.2f} m", at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, k, w, cv2.LINE_AA)
        o = CompressedImage(format="bgr8; jpeg compressed bgr8", data=cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()); o.header.stamp, o.header.frame_id = stamp, "camera"
        self.view.publish(o)

    def publish(self, stamp, seen, half_tan) -> None:
        out = []

        def add(ns, i, kind, scale, colour, life=0.0, **k):
            a = Marker(ns=ns, id=int(i), type=kind, action=Marker.ADD, color=RGBA(*colour), **k); a.header.stamp, a.header.frame_id = stamp, "camera"
            a.scale.x, a.scale.y, a.scale.z = (float(s) for s in scale); a.pose.orientation.w = 1.0
            a.lifetime.sec, a.lifetime.nanosec = int(life), int(life % 1 * 1e9); out.append(a); return a
        for i, (p, _) in seen.items():
            c = COLOUR[i % 6]
            add("seen", i, Marker.CUBE, (0.03, self.size, self.size), c, 0.6).pose.position = XYZ(p)
            add("distance", i, Marker.LINE_LIST, (0.01, 0, 0), (*c, 0.7), 0.6, points=[XYZ((0, 0, 0)), XYZ(p)])
            add("text", i, Marker.TEXT_VIEW_FACING, (0, 0, 0.18), (1, 1, 1), 0.6, text=f"{i}:{np.linalg.norm(p):.2f}m").pose.position = XYZ(p + [0, 0, self.size / 2 + 0.15])
        if self.n % 15 == 0:                                                        # what the camera sees, and circles every metre
            a = np.arctan(half_tan); arc = np.linspace(-a, a, 25); far = 6.0; L = []
            L += [(0, 0, 0), (far * np.cos(a), far * np.sin(a), 0), (0, 0, 0), (far * np.cos(a), -far * np.sin(a), 0)]
            for r in range(1, 7):
                q = [(r * np.cos(b), r * np.sin(b), 0) for b in arc]; L += [x for k in range(24) for x in (q[k], q[k + 1])]
                add("scale", r, Marker.TEXT_VIEW_FACING, (0, 0, 0.14), (0.7, 0.7, 0.7), text=f"{r}m").pose.position = XYZ((r * np.cos(a), -r * np.sin(a) - 0.2, 0))
            add("scale", 0, Marker.LINE_LIST, (0.012, 0, 0), (0.55, 0.55, 0.55), points=[XYZ(p) for p in L])
        self.pub.publish(MarkerArray(markers=out))

    def report(self) -> None:
        if self.failed:
            self.get_logger().error(f"the camera stopped: {self.failed}"); raise SystemExit(1)
        self.read_calibration()
        dt = time.time() - self.t_print; self.t_print = time.time()
        if not self.n:
            self.get_logger().warning("no pictures from the camera yet", throttle_duration_sec=5.0); return
        head = f"{self.n / dt:4.1f} pictures/s, {1e3 * self.busy / self.n:3.0f} ms each, {1e3 * self.age / self.n:4.0f} ms old | "
        self.get_logger().info(head + ("   ".join(f"marker {i}: {np.linalg.norm(p):.2f} m (left {p[1]:+.2f}, up {p[2]:+.2f})" for i, (p, _) in sorted(self.last.items())) or "no marker in view"))
        self.n, self.busy, self.age = 0, 0.0, 0.0


def main() -> None:
    cv2.setNumThreads(1); rclpy.init(); node = Markers(); code = 0
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except SystemExit as e:
        code = e.code
    if node.pi:
        node.pi.close()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
