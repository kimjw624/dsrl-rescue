"""Publishes moving obstacles the way a tracker would, to test `hazard_tracker: true` without one.

    ros2 run dsrl_rescue_bridge fake_tracker --ros-args -p hazards:="4.2,2.5,4.2,-2.5,16.5,0.3"
"""
from __future__ import annotations

import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from dsrl_rescue.config import RescueConfig
from dsrl_rescue.deploy.runtime import VirtualHazards


class FakeTracker(Node):
    def __init__(self) -> None:
        super().__init__("fake_tracker")
        get = lambda k, v: self.declare_parameter(k, v).value
        self.hz = VirtualHazards(get("hazards", "4.2,2.5,4.2,-2.5,16.5,0.3"), RescueConfig())
        self.pub = self.create_publisher(Float64MultiArray, get("topic", "/rescue/hazards"), 1)
        self.t0 = time.time()
        self.create_timer(1.0 / float(get("rate", 20.0)), self.tick)

    def tick(self) -> None:
        now = time.time()
        rows = self.hz.at(now - self.t0)
        self.pub.publish(Float64MultiArray(data=[now, *rows[rows[:, 5] > 0.5, :5].ravel().tolist()]))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FakeTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
