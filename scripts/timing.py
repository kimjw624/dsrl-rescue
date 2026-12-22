#!/usr/bin/env python3
"""How fast is the controller on this computer, and which filter setting fits? Run it on the flight computer.

  python3 scripts/timing.py                          # the settings of the YAML files and some smaller ones
  python3 scripts/timing.py --cpu 3 --budget 20      # on core 3, at most 20 ms per step

One line per setting: the whole control step (observer, predictor, task policy, filter) over 1500 steps of a mission
between trees with a moving obstacle close by. "fits" means that the slowest 1 % stay inside the budget, by default
half of the 40 ms control period: the ROS node, PX4's messages and the operating system need the rest.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from dsrl_rescue.deploy.runtime import RescueRuntime  # noqa: E402
from dsrl_rescue.deploy.settings import RuntimeConfig, pin  # noqa: E402
from dsrl_rescue.model import step  # noqa: E402

THREE = [[1.0, 0], [1.0, 75], [1.0, -75]]
SETTINGS = {"30 candidates (default)": {},
            "18: 3 blends x 6 recoveries": {"blends": [1.0, 0.5, 0.0]},
            "15: 5 blends x 3 recoveries": {"variants": THREE, "v_c": 0.6},
            " 9: 3 x 3 (tarot650.yaml)": {"blends": [1.0, 0.5, 0.0], "variants": THREE, "v_c": 0.6},
            " 6: 2 x 3": {"blends": [1.0, 0.0], "variants": THREE, "v_c": 0.6}}


class Silent:
    info = warning = staticmethod(lambda msg: None)


def measure(over: dict, n: int) -> np.ndarray:
    v = over.get("v_c", 1.0)
    rt = RescueRuntime(RuntimeConfig(target="60,0", trees=";".join(f"{x},{(-1) ** x * 0.5},0.3" for x in range(3, 58, 3)),
                                     hazards=f"4,2.5,4,-2.5,{2 * np.pi * 2.5 / (0.95 * v):.2f},0.3;9,-2.5,9,2.5,{2 * np.pi * 2.5 / (0.9 * v):.2f},0.3",
                                     filter=json.dumps(over)), logger=Silent())
    x, ms = rt.start_state.copy(), []
    for k in range(n + 25):
        out = rt.act(x, k * rt.dt)
        ms.append(1e3 * out.latency_s)
        for _ in range(rt.rc.hold):
            x = step(rt.m, x[None], out.u[None], np.array([[0.3, 0.2, 0.0]]))[0]
    return np.array(ms[25:])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", type=int, default=-1)
    ap.add_argument("--budget", type=float, default=20.0, help="[ms]")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--filter", default="", help="also this JSON setting")
    a = ap.parse_args()
    print(f"{platform.machine()}, Python {platform.python_version()}, {os.cpu_count()} cores, {pin(a.cpu)}")
    print(f"{'setting':30s} {'median':>7s} {'99 %':>7s} {'max':>7s}  [ms]")
    first = None
    for name, over in {**SETTINGS, **({"--filter": json.loads(a.filter)} if a.filter else {})}.items():
        ms = measure(over, a.steps)
        p99 = float(np.percentile(ms, 99))
        fits = p99 <= a.budget
        first = first or (name if fits else None)
        print(f"{name:30s} {np.median(ms):7.2f} {p99:7.2f} {ms.max():7.2f}  {'fits' if fits else 'too slow'}", flush=True)
        if name == first:
            use = json.dumps(over)
    print(f"\nlargest setting that fits {a.budget:g} ms: {first.strip()}\n    filter: '{use}'" if first else
          "\nnothing fits: use fewer blends or recoveries, a shorter horizon, or a faster computer")


if __name__ == "__main__":
    main()
