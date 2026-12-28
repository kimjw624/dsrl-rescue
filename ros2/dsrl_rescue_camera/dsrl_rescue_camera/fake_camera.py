"""Stands in for the camera with drawn pictures: three markers (2.00 m, 3.00 m, one moving), or `--ros-args -p scene:=board` for the calibration."""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from .draw import Studio, board_sheet, marker_sheet
from .vision import FULL, Camera

TRUE = Camera(FULL, np.array([[1338.0, 0, 832], [0, 1341.0, 602], [0, 0, 1]]), np.array([0.18, -0.45, 0.001, -0.0015, 0.0]), "drawn")


class FakeCamera(Node):
    def __init__(self) -> None:
        super().__init__("camera")
        self.scene = self.declare_parameter("scene", "markers").value; self.size = float(self.declare_parameter("marker_size", 0.16).value)
        self.studio, self.k, self.rng = Studio(TRUE), 0, np.random.default_rng(3)
        self.pub = self.create_publisher(Image, "~/image_raw", 1); self.create_timer(1 / float(self.declare_parameter("rate", 8.0).value), self.step)

    def step(self) -> None:
        self.k += 1
        if self.scene == "board":
            if self.k % 6 == 1:
                z = self.rng.uniform(0.35, 1.1); r = self.rng.uniform(-1, 1, 5)
                self.sheets = [board_sheet(0.036, (0.45 * r[0] * z, 0.32 * r[1] * z, z), 0.7 * r[2], 0.7 * r[3], 0.3 * r[4])]
        else:
            at = lambda d, a, up=0.0: d * np.array([np.sin(a) * np.cos(up), -np.sin(up), np.cos(a) * np.cos(up)])
            self.sheets = [marker_sheet(1, self.size, at(3.0, 0.35), 0.35), marker_sheet(2, self.size, (0.9 * np.sin(self.k / 25), 0.1, 2.5)), marker_sheet(0, self.size, at(2.0, -0.35, 0.1), -0.2)]
        g = self.studio.picture(self.sheets)
        yuyv = np.full((*g.shape, 2), 128, np.uint8); yuyv[..., 0] = g                 # the format the real camera is asked for
        m = Image(height=g.shape[0], width=g.shape[1], encoding="yuv422_yuy2", step=2 * g.shape[1], data=yuyv.tobytes()); m.header.stamp = self.get_clock().now().to_msg(); m.header.frame_id = "camera"
        self.pub.publish(m)


def main() -> None:
    rclpy.init(); node = FakeCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
