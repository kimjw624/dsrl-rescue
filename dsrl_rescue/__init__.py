"""DSRL-Rescue: one safety filter for input delay, disturbance, trees and moving obstacles on a quadrotor."""
from pathlib import Path

__version__ = "0.1.0"
DATA = Path(__file__).resolve().parent / "data"            # shipped with the package
POLICY = DATA / "hover_td3_w128"                           # the learned hover policy with its model constants
