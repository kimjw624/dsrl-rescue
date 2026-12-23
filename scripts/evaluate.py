#!/usr/bin/env python3
"""Formal closed-loop evaluation: random missions, baselines on the same missions, confidence intervals, limits.

  python3 scripts/evaluate.py --out eval --jobs 16              # everything, 500 missions per case
  python3 scripts/evaluate.py --out eval --jobs 16 --part main  # main | ablation | limits | pi
  python3 scripts/evaluate.py --out eval --report               # only the tables, from what is there

No training is involved. Every finished batch is one file in <out>/batches, so an interrupted run continues where it
stopped and a larger --n only adds missions. Tables: <out>/report.md, one line per mission: <out>/missions.csv.
What is measured and why: docs/EVALUATION.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                                     # one process per core does the parallel work
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

BATCH = 50
STEP = 0.04                    # control period [s]
SEED = 2000                    # first seed. 1000 was the pilot that shaped the claims in docs/EVALUATION.md
# --- controllers. All use the same task ("fly straight at the target") unless `planner`, which steers round trees.
# FIRST: the settings before the tuning of 2026-12-23 (docs/TUNING.md); its six escapes all lead away from the obstacle.
# The switching filters fly the task command whenever it is certified, so nothing holds the task share back for them.
FIRST = {"variants": [[0.5, 0], [0.5, 90], [0.5, -90], [1.5, 0], [1.5, 60], [1.5, -60]], "fade_off": 1.0, "fade_slack": 0.0,
         "rise": 1.0, "stay": 1e-3, "ahead": 0.0, "tight_hover": False}
NO_BLEND = {**FIRST, "blends": [1.0, 0.0], "fade_off": 0.0}
HOVER_ONLY = {**NO_BLEND, "variants": [[1.5, 0.0]], "h_on": -9.0, "h_off": -8.0}                 # and the escape law, too
SMALL = {"blends": [1.0, 0.5, 0.0], "variants": [[1.0, 0], [1.0, 60], [1.0, -60], [2.0, 0, 1], [2.0, 25, 1], [2.0, -25, 1]],
         "per_step": 3, "v_c": 0.6}                                                          # config/tarot650.yaml
ARMS = {
    "none":         ("no filter", {"no_filter": True}),
    "planner":      ("no filter, task steers round trees", {"no_filter": True, "planner": True}),
    "hover":        ("one hover backup, switch", {"over": HOVER_ONLY}),
    "hover_planner": ("one hover backup, switch, task steers round trees", {"over": HOVER_ONLY, "planner": True}),
    "switch":       ("six escapes, switch, no blending", {"over": NO_BLEND}),
    "first":        ("the framework before the tuning", {"over": FIRST}),
    "full":         ("**the framework**", {}),
    "full_planner": ("the framework, task steers round trees", {"planner": True}),
    "no_delay":     ("without predictor", {"use_delay": False}),
    "no_push":      ("without observer", {"use_d": False}),
    "no_age":       ("hazards not aged by the delay", {"no_age": True}),
    "fixed":        ("fixed 0.10 m instead of the tube", {"over": {"use_tube": False}}),
    "plain":        ("without all three", {"use_delay": False, "use_d": False, "over": {"use_tube": False}}),
    "full_06":      ("30 candidates", {"over": {"v_c": 0.6}}),
    "small_06":     ("9 candidates", {"over": SMALL}),
}
AS_BEFORE = ("none", "planner", "hover", "hover_planner", "switch")      # the same in batches made before the tuning
SCENES = {
    "trees":  {"n_hazards": 0},
    "dense":  {"n_hazards": 0, "n_trees": (8, 11), "gap": 1.8},
    "cross":  {}, "wander": {"behaviour": "wander"}, "pursue": {"behaviour": "pursue"},
    "dense_cross": {"n_trees": (8, 11), "gap": 1.8},
}
# vehicle: (what is simulated, delay setting that calibrate.py would return for it)
VEHICLES = {"normal": ({}, 0.12), "slow": ({"dead_steps": 5, "lag": 0.07, "push": 0.6, "gust": 0.2}, 0.18),
            "harsh": ({"dead_steps": 12, "lag": 0.07, "push": 1.2, "gust": 0.15}, 0.32)}
# --- one assumption at a time: (what is varied, unit, assumed by the filter, [(value shown, vehicle, obstacles)])
LIMITS = {
    "delay": ("true delay", "s", "0.12", [(0.02 * k + 0.05, {"dead_steps": k}, {}) for k in (3, 7, 11, 15)]),
    "push": ("constant push", "m/s²", "up to 1.5", [(p, {"push": p}, {}) for p in (0.5, 1.5, 2.5, 3.5)]),
    "gust": ("change of the push", "m/s³", "up to 0.2",
             [(round(2 * np.pi * 0.2 * a, 2), {"gust": a, "gust_hz": (0.2, 0.2)}, {}) for a in (0.15, 0.6, 1.2, 2.4)]),
    "speed": ("obstacle speed bound", "m/s", "1.0", [(v, {}, {"v_c": v}) for v in (1.0, 1.25, 1.5, 2.0)]),
    "latency": ("age of obstacle data", "s", "0.05", [(a, {}, {"hazard_latency": a}) for a in (0.05, 0.25, 0.45, 0.65)]),
    "noise": ("position noise (1 sigma)", "m", "0.02", [(0.02 * k, {"noise": float(k)}, {}) for k in (1, 4, 8, 12)]),
}


def cases(part: str) -> list[dict]:
    C = lambda arm, scene, cruise, vehicle="normal", **k: {"part": part, "arm": arm, "scene": scene, "cruise": cruise, "vehicle": vehicle, "veh": {}, "truth": {}, **k}
    if part == "main":
        return [C(a, s, v) for s in ("trees", "dense", "cross", "wander", "pursue") for v in (1.0, 2.0)
                for a in ("none", "planner", "hover", "hover_planner", "switch", "first", "full", "full_planner")]
    if part == "ablation":
        return [C(a, "dense_cross", 2.0, v) for v in ("slow", "harsh") for a in ("full", "no_delay", "no_push", "no_age", "fixed", "plain")]
    if part == "limits":
        return [C("full", "dense_cross", 2.0, veh=v, truth=t, factor=f, value=x) for f, (*_, L) in LIMITS.items() for x, v, t in L]
    if part == "pi":
        return [C(a, s, 1.0, truth={"v_c": 0.6}) for s in ("dense", "cross", "wander", "pursue") for a in ("full_06", "small_06")]
    raise ValueError(part)


def name(c: dict) -> str:
    return "-".join([c["part"], c["arm"], c["scene"], f"{c['cruise']:g}"] + ([c["vehicle"]] if c["vehicle"] != "normal" else [])
                    + ([f"{c['factor']}_{c['value']:g}"] if "factor" in c else []))


class NoFilter:
    """Sends the task command as it is."""

    def __init__(self, m, actor, cfg) -> None:
        self.m = m

    def decide(self, z, u_task, d, trees, hazards, t, target=None):
        n = len(z); o = np.zeros(n, int)
        return np.clip(u_task, self.m.low, self.m.high), {"mode": o, "end": o, "lam": np.ones(n), "decide_ms": 0.0,
                                                          "t_exp": np.full(n, -np.inf)}


def settings(c: dict) -> dict:
    """Every filter setting of a case, as stored with its batches."""
    from dsrl_rescue.config import RescueConfig
    s = RescueConfig.from_dict({**ARMS[c["arm"]][1].get("over", {}), "delay": VEHICLES[c["vehicle"]][1]}).as_dict()
    return json.loads(json.dumps(s))


def flown(path: Path, c: dict) -> bool:
    """Is this batch there, and was it flown with today's settings?"""
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    return d["settings"] == settings(c) if "settings" in d else c["arm"] in AS_BEFORE


def batch(a: tuple) -> tuple[str, float]:
    from dataclasses import replace
    from dsrl_rescue import POLICY
    from dsrl_rescue.config import RescueConfig
    from dsrl_rescue.filter import RescueFilter
    from dsrl_rescue.model import load_backup
    from dsrl_rescue.nominal import Nominal, NominalConfig
    from dsrl_rescue.sim import SceneConfig, TrueVehicle, run
    c, seed, path = a
    m, actor, _ = load_backup(POLICY)
    o = dict(ARMS[c["arm"]][1]); over = dict(o.pop("over", {}))
    vehicle, over["delay"] = VEHICLES[c["vehicle"]]
    cfg, cls = RescueConfig.from_dict(over), RescueFilter
    if o.pop("no_filter", False):
        cls = NoFilter
    if o.pop("no_age", False):
        cls = lambda m, ac, k: RescueFilter(m, ac, replace(k, hazard_latency=k.hazard_latency - k.delay))
    task = Nominal(m, NominalConfig(cruise=c["cruise"], search=o.pop("planner", False)))
    truth = replace(RescueConfig(variants=((9.0, 0.0),)), **c["truth"])     # (a config wants an escape faster than v_c)
    t = time.time()
    r = run(m, actor, cfg, scene=SceneConfig(**SCENES[c["scene"]]), veh=TrueVehicle(**{**vehicle, **c["veh"]}), n=BATCH, seed=seed,
            cruise=c["cruise"], T=45.0, task=task, filt_cls=cls, truth=truth, **o)
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps({"case": c, "seed": seed, "settings": settings(c), "per_episode": r["per_episode"]})); tmp.replace(path)
    return Path(path).stem, time.time() - t


# ------------------------------------------------------------------------------------------------ statistics
def interval(k: int, n: int) -> tuple[float, float]:
    """Exact 95 % interval (Clopper-Pearson) of a rate, k of n."""
    from scipy.stats import beta
    return (0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))), (1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)))


def upper(k: int, n: int) -> float:
    """One-sided 95 % upper bound of a rate."""
    from scipy.stats import beta
    return 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k))


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided p of "both controllers fail equally often" on the same missions."""
    from scipy.stats import binomtest
    x, y = int((a & ~b).sum()), int((b & ~a).sum())
    return 1.0 if x + y == 0 else float(binomtest(x, x + y, 0.5).pvalue)


def load(folder: Path) -> dict:
    """{case name: (case, {column: values over all missions, ordered by seed})}"""
    D: dict = {}
    for f in sorted((folder / "batches").glob("*.json")):
        d = json.loads(f.read_text())
        if flown(f, d["case"]):
            D.setdefault(name(d["case"]), []).append(d)
    out = {}
    for k, L in D.items():
        L.sort(key=lambda d: d["seed"])
        E = {c: np.concatenate([np.asarray(d["per_episode"][c]) for d in L]) for c in L[0]["per_episode"]}
        E["seed"] = np.repeat([d["seed"] for d in L], BATCH); E["index"] = np.tile(np.arange(BATCH), len(L))
        # batches made before 2026-12-23 15:30 hold the end of the whole batch as the time of a mission with a contact
        t = np.where(E["hit_tree"] | E["hit_hazard"] | E["hit_floor"], np.minimum(E["t"], E["steps"] * STEP), E["t"])
        for k2 in ("dlam_per_s", "drate_per_s"):
            E[k2] = E[k2] * E["t"] / t
        E["t"] = t
        E["contact"] = E["hit_tree"] | E["hit_hazard"] | E["hit_floor"]
        out[k] = (L[0]["case"], E)
    return out


def report(folder: Path) -> str:
    D = load(folder)
    P = lambda part: {k: v for k, v in D.items() if v[0]["part"] == part}
    pc = lambda x: f"{100 * x:.1f}"
    rate = lambda b: f"{pc(b.mean())} ({'–'.join(pc(v) for v in interval(int(b.sum()), len(b)))})"
    med = lambda v, f=".1f": "–" if not len(v) else format(float(np.median(v)), f)
    R = ["# Evaluation of the unified filter in simulation", ""]
    # 1 ------------------------------------------------------------------ the guarantee
    keeps = ("full", "full_planner", "first", "switch", "hover", "hover_planner", "full_06", "small_06")      # their assumptions hold
    within = [(c, E) for c, E in D.values() if c["arm"] in keeps and c["part"] != "limits"]
    if within:
        n = sum(len(E["goal"]) for _, E in within); k = sum(int(E["in_cert"].sum()) for _, E in within)
        s = sum(E["steps"].sum() for _, E in within); lost = sum(E["lost_steps"].sum() for _, E in within)
        R += ["## 1. The guarantee", "", f"Contacts while a certificate was valid: **{k} in {n:,} flights** (95 % upper bound "
              f"{100 * upper(k, n):.3f} %). The assumptions hold in all of them; {s:,.0f} decisions, {100 * lost / s:.2f} % without a certificate.", ""]
    head = "| controller | n | target reached [%] | contact [%] | tree / moving / ground | contact in certificate | time [s] | p against the framework |"
    # 2, 3, 5 ------------------------------------------------------------- comparisons on the same missions
    def table(part: str, title: str, ref: str, note: str) -> None:
        L = P(part)
        if not L:
            return
        R.extend([title, "", note, ""])
        groups = dict.fromkeys((c["scene"], c["cruise"], c["vehicle"]) for c in cases(part))
        for g in groups:
            rows = {c["arm"]: E for c, E in L.values() if (c["scene"], c["cruise"], c["vehicle"]) == g}
            if not rows:
                continue
            R.extend([f"**{g[0]}, {g[1]:g} m/s" + (f", {g[2]} vehicle" if g[2] != "normal" else "") + "**", "", head, "|" + "---|" * 8])
            for a in ARMS:
                if a not in rows:
                    continue
                E, p = rows[a], "–"
                if ref in rows and a != ref:
                    n = min(len(E["goal"]), len(rows[ref]["goal"]))
                    if np.array_equal(E["seed"][:n], rows[ref]["seed"][:n]):
                        q = mcnemar(E["contact"][:n], rows[ref]["contact"][:n]); p = "<0.001" if q < 1e-3 else f"{q:.3f}"
                R.append(f"| {ARMS[a][0]} | {len(E['goal'])} | {rate(E['goal'])} | {rate(E['contact'])} | {int(E['hit_tree'].sum())} / "
                         f"{int(E['hit_hazard'].sum())} / {int(E['hit_floor'].sum())} | {'–' if ARMS[a][1].get('no_filter') else int(E['in_cert'].sum())} | {med(E['t'][E['goal']])} | {p} |")
            R.append("")
            R.extend(["| controller | smallest clearance, tree [m] | 5 % quantile | moving [m] | 5 % quantile | largest tilt [deg] | task share [%] | share changes [1/s] | rate command changes [rad/s per s] |", "|" + "---|" * 9])
            for a in ARMS:
                if a not in rows:
                    continue
                E = rows[a]; hz = E["hazard"].min() < 8.9
                q = lambda v: f"{v.min():.2f} | {np.quantile(v, .05):.2f}"
                R.append(f"| {ARMS[a][0]} | {q(E['tree'])} | {q(E['hazard']) if hz else '– | –'} | {E['tilt'].max():.1f} | {100 * E['share'].mean():.0f} | {E['dlam_per_s'].mean():.2f} | {E['drate_per_s'].mean():.1f} |")
            R.append("")
    table("main", "## 2. Against no filter and simpler filters", "full", "Same missions for every controller. In brackets: exact 95 % "
          "interval. p: exact McNemar test on contacts.")
    table("ablation", "## 3. What each part brings", "full", "Dense trees and crossing obstacles, 2 m/s. Slow vehicle: delay "
          "0.17 s, push 0.6 m/s²; harsh: 0.31 s, 1.2 m/s². Each controller is given the right delay.")
    # 4 ------------------------------------------------------------------ limits
    L = P("limits")
    if L:
        R += ["## 4. Beyond the assumptions", "", "The framework, dense trees and crossing obstacles, 2 m/s; one assumption is broken at a time. "
              "**Contacts in certificate** show where the guarantee stops to hold.", "",
              "| varied | the filter assumes | true value | n | target reached [%] | contact [%] | contacts in certificate | steps without certificate [%] |", "|" + "---|" * 8]
        for f, (what, unit, assumed, vals) in LIMITS.items():
            for x, *_ in vals:
                for c, E in L.values():
                    if c["factor"] == f and abs(c["value"] - x) < 1e-9:
                        R.append(f"| {what} [{unit}] | {assumed} | {x:g} | {len(E['goal'])} | {rate(E['goal'])} | {rate(E['contact'])} | "
                                 f"{int(E['in_cert'].sum())} | {100 * E['lost_steps'].sum() / E['steps'].sum():.2f} |")
        R.append("")
    table("pi", "## 5. The small setting for a Raspberry Pi", "full_06", "Obstacles up to 0.6 m/s, 1 m/s.")
    with open(folder / "missions.csv", "w", newline="") as fh:
        cols = ["seed", "index", "goal", "hit_tree", "hit_hazard", "hit_floor", "in_cert", "t", "tree", "hazard", "tilt", "steps", "lost_steps", "share", "dlam_per_s", "drate_per_s"]
        w = csv.writer(fh); w.writerow(["part", "arm", "scene", "cruise", "factor", "value"] + cols)
        for c, E in D.values():
            for i in range(len(E["goal"])):
                w.writerow([c["part"], c["arm"], c["scene"], c["cruise"], c.get("factor", ""), c.get("value", "")] + [
                    int(E[k][i]) if E[k].dtype == bool else round(float(E[k][i]), 4) for k in cols])
    text = "\n".join(R) + "\n"
    (folder / "report.md").write_text(text)
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=500, help=f"missions per case, rounded up to {BATCH}s")
    p.add_argument("--jobs", type=int, default=os.cpu_count()); p.add_argument("--part", default="all")
    p.add_argument("--only", default="", help="cases whose name contains one of these (comma)"); p.add_argument("--report", action="store_true")
    a = p.parse_args()
    out = Path(a.out); (out / "batches").mkdir(parents=True, exist_ok=True)
    parts = ("main", "ablation", "limits", "pi") if a.part == "all" else tuple(a.part.split(","))
    if not a.report:
        todo = [(c, SEED + s, str(out / "batches" / f"{name(c)}-{SEED + s}.json")) for s in range(-(-a.n // BATCH))
                for part in parts for c in cases(part) if any(o in name(c) for o in a.only.split(","))]
        left = [j for j in todo if not flown(Path(j[2]), j[0])]
        if any(Path(j[2]).exists() for j in left):
            print(f"{sum(Path(j[2]).exists() for j in left)} batches were flown with other filter settings: flown again", flush=True)
        print(f"{len(todo)} batches of {BATCH} missions, {len(todo) - len(left)} there already, {a.jobs} processes", flush=True)
        t0, busy = time.time(), 0.0
        with ProcessPoolExecutor(a.jobs) as ex:
            for i, f in enumerate(as_completed([ex.submit(batch, j) for j in left]), 1):
                k, s = f.result(); busy += s
                print(f"{i}/{len(left)} {k} {s:.0f} s; about {(time.time() - t0) / i * (len(left) - i) / 60:.0f} min left", flush=True)
    report(out); print(f"tables: {out / 'report.md'}, all missions: {out / 'missions.csv'}")
