#!/usr/bin/env python3
"""Closed-loop study of the unified filter on random forests with moving obstacles.

  python3 scripts/study.py --out results.json [--n 64] [--jobs 2] [--only NAME]

Every arm flies the same scenes (same seed). Arms:
  full       observer + predictor + tube                         (the framework)
  no_delay   D = 0: no predictor, hazards aged by their own latency only
  no_push    d_hat = 0
  neither    both switched off
  fixed      observer + predictor, one fixed clearance instead of the tube
  no_age     predictor on, but hazards are not aged by D
  plain      neither, with the fixed clearance (how a filter without a vehicle model error budget works)
  small      full, 9 candidates for a Raspberry Pi, hazards up to 0.6 m/s
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ARMS = {"full": {}, "no_delay": {"use_delay": False}, "no_push": {"use_d": False},
        "neither": {"use_delay": False, "use_d": False}, "fixed": {"over": {"use_tube": False}}, "no_age": {"no_age": True},
        "plain": {"use_delay": False, "use_d": False, "over": {"use_tube": False}},
        "small": {"over": {"blends": [1.0, 0.5, 0.0], "variants": [[1.0, 0.0], [1.0, 75.0], [1.0, -75.0]], "v_c": 0.6}}}
SCENES = {"static": {"n_hazards": 0}, "cross": {}, "wander": {"behaviour": "wander"}, "pursue": {"behaviour": "pursue"}}
VEHICLES = {"normal": {}, "slow": {"dead_steps": 5, "lag": 0.07, "push": 0.6, "gust": 0.2}}


def job(a: tuple) -> dict:
    from dataclasses import replace
    from dsrl_rescue import POLICY
    from dsrl_rescue.model import load_backup
    from dsrl_rescue.config import RescueConfig
    from dsrl_rescue.filter import RescueFilter
    from dsrl_rescue.sim import SceneConfig, TrueVehicle, line, run
    arm, scene, veh, cruise, n, seed = a
    m, actor, _ = load_backup(POLICY)
    o = dict(ARMS[arm]); over = dict(o.pop("over", {})); no_age = o.pop("no_age", False)
    if veh == "slow":
        over["delay"] = 0.18                                          # what the calibration procedure would return
    cls = (lambda m, ac, c: RescueFilter(m, ac, replace(c, hazard_latency=c.hazard_latency - c.delay))) if no_age else RescueFilter
    t = time.time()
    r = run(m, actor, RescueConfig.from_dict(over), scene=SceneConfig(**SCENES[scene]), veh=TrueVehicle(**VEHICLES[veh]),
            n=n, seed=seed, cruise=cruise, T=45.0, filt_cls=cls, **o)
    tag = f"{arm}/{scene}/{veh}/{cruise:g}"
    print(line(tag, r), f"| {time.time() - t:.0f} s", flush=True)
    return {"arm": arm, "scene": scene, "vehicle": veh, "cruise": cruise, "seed": seed, **r}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=64)
    p.add_argument("--jobs", type=int, default=2); p.add_argument("--seed", type=int, default=7); p.add_argument("--only", default="")
    a = p.parse_args()
    jobs = [("full", s, "normal", v, a.n, a.seed) for s in SCENES for v in (1.0, 2.0)]
    jobs += [(arm, s, "slow", 2.0, a.n, a.seed) for s in ("static", "cross") for arm in ARMS if arm != "small"]
    jobs += [("small", s, "normal", 1.0, a.n, a.seed) for s in SCENES]
    jobs = [j for j in jobs if a.only in "/".join(map(str, j[:4]))]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(job, jobs))
    Path(a.out).write_text(json.dumps(res, indent=1))
