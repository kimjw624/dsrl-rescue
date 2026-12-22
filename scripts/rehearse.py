#!/usr/bin/env python3
"""Fly a mission offline: the flight logic, controller and settings of the ROS node against a stand-in vehicle.

  python3 scripts/rehearse.py --config sitl_x500 --out /tmp/rehearsal
  python3 scripts/rehearse.py --config tarot650 trees:="3,0,0.3" hazards:=none cruise:=1.5
  python3 scripts/rehearse.py --config tarot650 --sweep                       # wrong delay, wrong thrust, wind, noise

`--config` is a name in ros2/dsrl_rescue_bridge/config/ or a path; `name:=value` changes a setting, as with ros2 launch.
The stand-in vehicle responds with the delay of the YAML unless `--vehicle command_delay=... tau_rate_xy=...` says
otherwise (fields of VehicleConfig, dsrl_rescue/deploy/vehicle_sim.py). `--out` keeps flight.csv and summary.json;
scripts/plot_flight.py draws them.
"""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from dsrl_rescue.deploy.flight import Phase, RescueFlight  # noqa: E402
from dsrl_rescue.deploy.runtime import make_runtime  # noqa: E402
from dsrl_rescue.deploy.settings import FlightConfig, RuntimeConfig, build, coerce, merge, read_yaml  # noqa: E402
from dsrl_rescue.deploy.thrust import ThrustModel  # noqa: E402
from dsrl_rescue.deploy.vehicle_sim import FakeVehicle, VehicleConfig  # noqa: E402

CONFIGS = ROOT / "ros2" / "dsrl_rescue_bridge" / "config"
SWEEP = {"as configured": {}, "delay 40 ms longer": {"command_delay": +0.04}, "delay 40 ms shorter": {"command_delay": -0.04},
         "thrust 8 % high": {"thrust_scale": 1.08}, "thrust 8 % low": {"thrust_scale": 0.92},
         "steady push 0.5 m/s^2": {"ext_accel": (0.35, 0.35, 0.0)},
         "push 0.4, gusts 0.3 at 0.2 Hz": {"ext_accel": (0.0, 0.4, 0.0), "ext_amp": 0.3, "ext_freq_hz": 0.2},
         "noisy estimate 1.5 cm, 0.04 m/s": {"pos_noise_std": 0.015, "vel_noise_std": 0.04}}


class Quiet:
    def info(self, msg):
        pass

    def warning(self, msg):
        print("  ! " + msg)


def settings(config: str, overrides: list[str]) -> dict:
    path = Path(config).expanduser()
    if any(":=" not in item for item in overrides):
        raise SystemExit(f"settings are given as name:=value, got {overrides}")
    return merge(read_yaml(path if path.is_file() else CONFIGS / f"{config}.yaml"), dict(i.split(":=", 1) for i in overrides))


def vehicle(p: dict, over: dict) -> VehicleConfig:
    """The stand-in with the delay and the thrust limit of the settings, changed by `over`."""
    lag, D = 0.05, float(p.get("delay", RuntimeConfig.delay))
    t = ThrustModel(p.get("thrust_model", "linear"), **{k.removeprefix("thrust_") if k != "hover_thrust" else k: float(p[k])
                                                       for k in ("hover_thrust", "thrust_k0", "thrust_k1", "thrust_k2") if k in p})
    return replace(VehicleConfig(tau_rate_xy=lag, command_delay=max(D - lag, 0.0), thrust_accel_max=t.max_accel), **over)


def fly(p: dict, vcfg: VehicleConfig, *, out: str = "", quiet: bool = False, max_time: float = 150.0) -> tuple[RescueFlight, dict]:
    rt = make_runtime(build(RuntimeConfig, p), logger=Quiet() if quiet else None)
    flight = RescueFlight(rt, build(FlightConfig, {**p, "log_dir": out}), logger=Quiet() if quiet else None)
    veh = FakeVehicle(vcfg)
    trees = np.array(rt.trees).reshape(-1, 4)
    gap = np.inf
    while flight.phase is not Phase.DONE and veh.t < max_time:
        x, omega, a = veh.estimate()
        flight.update_status(armed=veh.armed, offboard=veh.offboard)
        policy = flight.phase is Phase.POLICY
        cmd = flight.step(veh.t, x, omega_meas=omega, a_meas=a)
        if policy and len(trees):                                     # the true distance, not the estimated one
            true = veh.p[0:2] - flight.origin[0:2]
            gap = min(gap, float((np.linalg.norm(true - trees[:, 0:2], axis=1) - trees[:, 2]).min()) - rt.cfg.drone_radius)
        veh.apply(cmd)
        veh.advance(rt.dt)
    flight.close()
    return flight, {"landed": bool(veh.landed), "true_tree_gap": gap}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", metavar="name:=value")
    ap.add_argument("--config", default="sitl_x500")
    ap.add_argument("--vehicle", nargs="*", default=[], metavar="NAME=VALUE")
    ap.add_argument("--sweep", action="store_true", help="the mission with eight different vehicles")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    p = settings(a.config, a.overrides)
    names = {f.name: f.default for f in fields(VehicleConfig)}
    over = {k: tuple(map(float, v.split(","))) if isinstance(names[k], tuple) else coerce(v, names[k], k)
            for k, v in (item.split("=") for item in a.vehicle)}
    if not a.sweep:
        flight, truth = fly(p, vehicle(p, over), out=a.out)
        gap = truth["true_tree_gap"]
        print((f"true distance to the nearest tree beyond the drone's circle: {gap:+.2f} m; " if np.isfinite(gap) else "") + f"landed: {truth['landed']}")
        return 0 if flight.outcome.startswith("target reached") else 1
    good = 0
    print(f"{'vehicle':34s} {'target':>7s} {'tree':>6s} {'moving':>6s} {'tilt':>5s} {'lost':>5s}  outcome")
    base = vehicle(p, over)
    for name, change in SWEEP.items():
        change = {k: max(base.command_delay + v, 0.0) if k == "command_delay" else v for k, v in change.items()}
        flight, truth = fly({**p, "process": False}, replace(base, **change), quiet=True)
        s = flight.stats
        if s.get("steps"):
            t = s["target_reached_s"]
            print(f"{name:34s} {'-' if t is None else f'{t:.1f} s':>7s} {truth['true_tree_gap']:+6.2f} {min(s['min_hazard_gap_m'], 99):+6.2f} "
                  f"{s['max_tilt_deg']:5.1f} {100 * s['modes']['lost']:4.0f}%  {flight.outcome}", flush=True)
        else:
            print(f"{name:34s} {flight.outcome or 'no hand-over'}", flush=True)
        good += flight.outcome.startswith("target reached")
    print(f"{good} of {len(SWEEP)} reached the target")
    return 0 if good == len(SWEEP) else 1


if __name__ == "__main__":
    sys.exit(main())
