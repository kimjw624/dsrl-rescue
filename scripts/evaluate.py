#!/usr/bin/env python3
"""Formal closed-loop evaluation: random missions, baselines on the same missions, confidence intervals, limits.

The trained policy (Phase II) on the Tarot, against the straight controller, with and without the filter:
  python3 scripts/evaluate.py --out eval_policy --part tarot --n 1000 --jobs $(nproc)
  python3 scripts/evaluate.py --out eval_policy --part tarot --n 1000 --jobs $(nproc) --policy task_tarot650 runs/s0/policy

The filter itself, and the simpler filters:
  python3 scripts/evaluate.py --out eval --jobs 16              # everything, 500 missions per case
  python3 scripts/evaluate.py --out eval --jobs 16 --part main  # main | ablation | limits | pi | tarot
  python3 scripts/evaluate.py --out eval --report               # only the tables, from what is there

Nothing is trained here. Every finished batch is one file in <out>/batches, so an interrupted run continues where it stopped
and a larger --n only adds missions. Tables: <out>/report.md, figure: <out>/report.png, one line per mission: <out>/missions.csv.
What is measured and why: docs/EVALUATION.md.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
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
T_MAX = 45.0                   # a mission that has not arrived by then is over; it counts with this time
SEED = 2000                    # first seed. 1000 was the pilot that shaped the claims in docs/EVALUATION.md
# --- controllers. All use the same task ("fly straight at the target") unless `planner`, which steers round trees.
# FIRST: the settings before the tuning of 2026-12-23 (docs/TUNING.md); its six escapes all lead away from the obstacle.
# The switching filters fly the task command whenever it is certified, so nothing holds the task share back for them.
FIRST = {"variants": [[0.5, 0], [0.5, 90], [0.5, -90], [1.5, 0], [1.5, 60], [1.5, -60]], "fade_off": 1.0, "fade_slack": 0.0,
         "rise": 1.0, "stay": 1e-3, "ahead": 0.0, "tight_hover": False}
NO_BLEND = {**FIRST, "blends": [1.0, 0.0], "fade_off": 0.0}
HOVER_ONLY = {**NO_BLEND, "variants": [[1.5, 0.0]], "h_on": -9.0, "h_off": -8.0}                 # and the escape law, too
SMALL = {"blends": [1.0, 0.5, 0.0], "variants": [[1.0, 0], [1.0, 60], [1.0, -60], [2.0, 0, 1], [2.0, 25, 1], [2.0, -25, 1]],
         "per_step": 3, "v_c": 0.6, "react": 0.2}                                                          # config/tarot650.yaml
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
    "small_lqr":    ("straight, plain LQR instead of the learned hover policy", {"over": SMALL, "no_network": True}),
    "small_straight": ("straight controller", {"over": SMALL}),
    "small_learned": ("**policy {}**", {"over": SMALL, "learned": True}),                # {}: the name given by --policy
    "small_plan":   ("planner without learning", {"over": SMALL, "learned": "plan"}),
    "alone":        ("straight controller, no filter", {"no_filter": True}),
    "learned_alone": ("policy {}, no filter", {"no_filter": True, "learned": True}),
}
AS_BEFORE = ("none", "planner", "hover", "hover_planner", "switch")      # the same in batches made before the tuning
SCENES = {
    "trees":  {"n_hazards": 0},
    "dense":  {"n_hazards": 0, "n_trees": (8, 11), "gap": 1.8},
    "cross":  {}, "wander": {"behaviour": "wander"}, "pursue": {"behaviour": "pursue"},
    "dense_cross": {"n_trees": (8, 11), "gap": 1.8},
    "dense_wide": {"n_hazards": 0, "n_trees": (8, 11), "gap": 2.2},         # the Tarot passes gaps of 1.9 m and more
    "dense_wide_cross": {"n_trees": (8, 11), "gap": 2.2},
}
TAROT_SCENES = {"trees": "scattered trees", "dense_wide": "dense trees", "cross": "trees, crossing obstacles", "wander": "trees, wandering obstacles",
                "dense_wide_cross": "dense trees, crossing obstacles", "pursue": "trees, two pursuers"}      # what the policy was trained on
# vehicle: (what is simulated, delay setting that calibrate.py would return for it)
VEHICLES = {"normal": ({}, 0.12), "slow": ({"dead_steps": 5, "lag": 0.07, "push": 0.6, "gust": 0.2}, 0.18),
            "harsh": ({"dead_steps": 12, "lag": 0.07, "push": 1.2, "gust": 0.15}, 0.32),
            # the Tarot 650 on a flat battery (hover throttle 0.77), in the calm and in the wind of the flight of 2026-11-21
            "tarot": ({"a_max": 1.30 * 9.81}, 0.12), "tarot_windy": ({"a_max": 1.30 * 9.81, "push": 1.2, "gust": 0.3}, 0.12)}
HOVER = {"tarot": "hover_tarot650", "tarot_windy": "hover_tarot650"}    # hover policy with its drone radius and command box; others: hover_td3_w128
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


def named(folders) -> dict[str, str]:
    """{name in the report: folder} of trained policies: a folder in dsrl_rescue/data, or a path such as runs/s0/policy."""
    from dsrl_rescue.deploy.settings import policy_folder
    out: dict[str, str] = {}
    for f in folders:
        p = policy_folder(f, "task.json").resolve()
        k = p.parent.name if p.name in ("policy", "last") else p.name
        k = (k if p.name != "last" else k + "_last").replace("-", "_")
        if k in out:
            raise SystemExit(f"two policies are called {k}: {out[k]} and {p}")
        out[k] = str(p)
    return out


def cases(part: str, policies: dict[str, str] | None = None) -> list[dict]:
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
    if part == "tarot":
        policies = named(["task_tarot650"]) if policies is None else policies
        return [C(a, s, 1.0, v, truth={"v_c": 0.6}, **k) for s in TAROT_SCENES for v in ("tarot", "tarot_windy")
                for a, k in [("small_straight", {})] + [("small_learned", {"policy": p, "label": n}) for n, p in policies.items()]
                + [("small_plan", {}), ("alone", {})] + [("learned_alone", {"policy": p, "label": n}) for n, p in policies.items()]]
    raise ValueError(part)


def name(c: dict) -> str:
    return "-".join([c["part"], c["arm"]] + ([c["label"]] if "label" in c else []) + [c["scene"], f"{c['cruise']:g}"]
                    + ([c["vehicle"]] if c["vehicle"] != "normal" else [])
                    + ([f"{c['factor']}_{c['value']:g}"] if "factor" in c else []))


class NoFilter:
    """Sends the task command as it is."""

    def __init__(self, m, actor, cfg) -> None:
        self.m = m

    def decide(self, z, u_task, d, trees, hazards, t, target=None, direction=None):
        n = len(z); o = np.zeros(n, int)
        return np.clip(u_task, self.m.low, self.m.high), {"mode": o, "end": o, "lam": np.ones(n), "decide_ms": 0.0,
                                                          "t_exp": np.full(n, -np.inf)}


def first_seed(c: dict) -> int:
    """Part tarot: new missions for every scene and wind, none of them used in training, validation or tuning, so that the missions of
    all cases can be counted together. The controllers of a case fly the same ones."""
    if c["part"] != "tarot":
        return SEED
    return 100_000 + 1000 * (2 * list(TAROT_SCENES).index(c["scene"]) + (c["vehicle"] == "tarot_windy"))


def settings(c: dict) -> dict:
    """Every filter setting of a case and which trained weights it flies, as stored with its batches."""
    from dsrl_rescue import DATA
    from dsrl_rescue.config import RescueConfig
    s = RescueConfig.from_dict({**ARMS[c["arm"]][1].get("over", {}), "delay": VEHICLES[c["vehicle"]][1]}).as_dict()
    if c["part"] == "tarot":
        files = {"hover": DATA / HOVER[c["vehicle"]] / "backup_weights.npz"}
        if "policy" in c:
            files["policy"] = Path(c["policy"]) / "task_weights.npz"
        s["weights"] = {k: hashlib.sha1(f.read_bytes()).hexdigest()[:12] if f.exists() else None for k, f in files.items()}
    return json.loads(json.dumps(s))


def flown(path: Path, c: dict) -> bool:
    """Is this batch there, and was it flown with today's settings and weights?"""
    if not path.exists():
        return False
    d = json.loads(path.read_text())
    if "settings" not in d:
        return c["arm"] in AS_BEFORE
    then, now = d["settings"], settings(c)
    if "weights" in then and "weights" in now:                          # a policy that is not on this computer cannot be compared
        now["weights"] = {k: v or then["weights"].get(k) for k, v in now["weights"].items()}
    return then == now


def batch(a: tuple) -> tuple[str, float]:
    from dataclasses import replace
    from dsrl_rescue import DATA, POLICY
    from dsrl_rescue.config import RescueConfig
    from dsrl_rescue.filter import RescueFilter
    from dsrl_rescue.model import load_backup
    from dsrl_rescue.nominal import Nominal, NominalConfig
    from dsrl_rescue.sim import SceneConfig, TrueVehicle, run
    from dsrl_rescue.task import PLAN, LearnedTask
    c, seed, path = a
    m, actor, _ = load_backup(DATA / HOVER[c["vehicle"]] if c["vehicle"] in HOVER else POLICY)
    o = dict(ARMS[c["arm"]][1]); over = dict(o.pop("over", {}))
    vehicle, over["delay"] = VEHICLES[c["vehicle"]]
    cfg, cls = RescueConfig.from_dict(over), RescueFilter
    if o.pop("no_filter", False):
        cls = NoFilter
    if o.pop("no_network", False):
        w, b = actor.layers[-1]; actor.layers[-1] = (0 * w, 0 * b)      # the residual is 0: the hover LQR alone
    if o.pop("no_age", False):
        cls = lambda m, ac, k: RescueFilter(m, ac, replace(k, hazard_latency=k.hazard_latency - k.delay))
    task = Nominal(m, NominalConfig(cruise=c["cruise"], search=o.pop("planner", False)))
    if (name_ := o.pop("learned", None)) is not None:
        task = LearnedTask(m, None if name_ == "plan" else c["policy"], c["cruise"], PLAN)
    truth = replace(RescueConfig(variants=((9.0, 0.0),)), **c["truth"])     # (a config wants an escape faster than v_c)
    t = time.time()
    r = run(m, actor, cfg, scene=SceneConfig(**SCENES[c["scene"]]), veh=TrueVehicle(**{**vehicle, **c["veh"]}), n=BATCH, seed=seed,
            cruise=c["cruise"], T=T_MAX, task=task, filt_cls=cls, truth=truth, **o)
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
        E = {c: np.concatenate([np.asarray(d["per_episode"][c]) for d in L]) for c in L[0]["per_episode"] if all(c in d["per_episode"] for d in L)}
        E["seed"] = np.repeat([d["seed"] for d in L], BATCH); E["index"] = np.tile(np.arange(BATCH), len(L))
        # batches made before 2026-12-23 15:30 hold the end of the whole batch as the time of a mission with a contact
        t = np.where(E["hit_tree"] | E["hit_hazard"] | E["hit_floor"], np.minimum(E["t"], E["steps"] * STEP), E["t"])
        for k2 in ("dlam_per_s", "drate_per_s"):
            E[k2] = E[k2] * E["t"] / t
        E["t"] = t
        E["contact"] = E["hit_tree"] | E["hit_hazard"] | E["hit_floor"]
        E["time"] = np.where(E["goal"], E["t"], T_MAX)
        out[k] = (L[0]["case"], E)
    return out


def against(A: list[dict], B: list[dict]) -> tuple[float, float] | None:
    """Mean time of A minus B on the missions both flew, and half the width of its 95 % interval. A and B: the same cases in the same order."""
    v = []
    for E, F in zip(A, B):
        n = min(len(E["goal"]), len(F["goal"]))
        if not n or not np.array_equal(E["seed"][:n], F["seed"][:n]):
            return None
        v.append(E["time"][:n] - F["time"][:n])
    v = np.concatenate(v)
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def by_controller(L: dict) -> dict:
    """{(arm, label): {(scene, vehicle): columns}}, in the order of ARMS"""
    out: dict = {}
    for c, E in sorted(L.values(), key=lambda v: list(ARMS).index(v[0]["arm"])):
        out.setdefault((c["arm"], c.get("label", "")), {})[c["scene"], c["vehicle"]] = E
    return out


def policies(L: dict) -> list[str]:
    """The section on the trained policies: one line per controller, then one per scene."""
    C = by_controller(L); ref = C.get(("small_straight", ""), {})
    every = sorted({k for v in C.values() for k in v}, key=lambda k: (list(TAROT_SCENES).index(k[0]), k[1]))
    pool = [k for k in every if k[0] != "pursue"]
    cat = lambda D, keys, c: np.concatenate([D[k][c] for k in keys])
    rate = lambda b: "{:.2f} ({:.2f}–{:.2f})".format(*(100 * x for x in (b.mean(), *interval(int(b.sum()), len(b)))))
    R = ["## The trained policy on the Tarot 650", "", f"All scenes without pursuers, calm and windy together. Time: mean; a mission that does not arrive counts with {T_MAX:g} s. "
         "Difference: against the straight controller with the filter on the same missions, with its 95 % interval.", "",
         "| controller | missions | mean time [s] | difference [s] | target reached [%] | contact [%] | tree / moving / ground | contact in certificate |", "|" + "---|" * 8]
    def diff(D: dict, keys: list) -> str:
        r = against([D[k] for k in keys], [ref[k] for k in keys]) if D is not ref and keys and all(k in ref and k in D for k in keys) else None
        return "–" if r is None else f"{r[0]:+.2f} ± {r[1]:.2f}"
    for (arm, label), D in C.items():
        keys = [k for k in pool if k in D]
        if not keys:
            continue
        s = lambda c: int(cat(D, keys, c).sum()); free = ARMS[arm][1].get("no_filter")
        R.append(f"| {ARMS[arm][0].format(label)} | {len(cat(D, keys, 'goal')):,} | {cat(D, keys, 'time').mean():.2f} | {'–' if free else diff(D, keys)} | {rate(cat(D, keys, 'goal'))} | "
                 f"{rate(cat(D, keys, 'contact'))} | {s('hit_tree')} / {s('hit_hazard')} / {s('hit_floor')} | {'–' if free else s('in_cert')} |")
    filtered = [k for k in C if not ARMS[k[0]][1].get("no_filter")]
    R += ["", "Mean time [s] and, in brackets, contacts, scene by scene:", "", "| scene | wind | missions | " + " | ".join(ARMS[a][0].format(b) for a, b in filtered)
          + " | " + " | ".join(f"difference, {b} [s]" for a, b in filtered if a == "small_learned") + " |", "|" + "---|" * (3 + len(filtered) + sum(a == "small_learned" for a, _ in filtered))]
    for k in every:
        cell = [f"{C[f][k]['time'].mean():.2f} ({int(C[f][k]['contact'].sum())})" if k in C[f] else "–" for f in filtered]
        R.append(f"| {TAROT_SCENES.get(k[0], k[0])} | {'windy' if k[1].endswith('windy') else 'calm'} | {max(len(C[f][k]['goal']) for f in filtered if k in C[f]) if any(k in C[f] for f in filtered) else 0} | "
                 + " | ".join(cell + [diff(C[f], [k]) if k in C[f] else "–" for f in filtered if f[0] == "small_learned"]) + " |")
    return R + [""]


def figure(folder: Path) -> Path | None:
    """<out>/report.png: time per scene and contacts of the straight controller and the trained policies. Needs matplotlib."""
    C = by_controller({k: v for k, v in load(folder).items() if v[0]["part"] == "tarot"})
    lines = [k for k in C if k[0] in ("small_straight", "small_learned")]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if len(lines) < 2:
        return None
    scenes = [s for s in TAROT_SCENES if all(any(k[0] == s for k in C[c]) for c in lines)]
    color = dict(zip(lines, ["#6b7280", "#1f6fd1", "#d2642a", "#2f8f5b", "#8a55c0", "#b58900"] * 3))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 0.55 * len(scenes) + 1.7), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.08}, layout="constrained")
    for i, c in enumerate(lines):
        y = [len(scenes) - 1 - j + 0.16 * ((len(lines) - 1) / 2 - i) for j in range(len(scenes))]
        v = [np.concatenate([E["time"] for k, E in C[c].items() if k[0] == s]) for s in scenes]
        ax.errorbar([x.mean() for x in v], y, xerr=[1.96 * x.std() / np.sqrt(len(x)) for x in v], fmt="o", ms=6, capsize=2, color=color[c], label=ARMS[c[0]][0].format(c[1]).strip("*"))
    ax.set_yticks(range(len(scenes))[::-1], [TAROT_SCENES[s] for s in scenes]); ax.set_xlabel("mean time to the target (s), with the filter"); ax.margins(y=0.12)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=min(len(lines), 3)); ax.grid(axis="x", color="#e5e7eb"); ax.set_axisbelow(True)
    bars = [(c, w, D) for c in lines for w, D in (("with the filter", C[c]), ("no filter", C.get(("alone" if c[0] == "small_straight" else "learned_alone", c[1]), {}))) if D]
    for i, (c, w, D) in enumerate(bars[::-1]):
        hit = np.concatenate([E["contact"] for k, E in D.items() if k[0] != "pursue"] or [np.zeros(1, bool)])
        bx.barh(i, 100 * hit.mean(), color=color[c], alpha=1.0 if w != "no filter" else 0.45, height=0.6); bx.text(100 * hit.mean() + 1.5, i, f"{hit.sum():,} of {len(hit):,}", va="center", fontsize=9)
    bx.set_yticks(range(len(bars)), [f"{ARMS[c[0]][0].format(c[1]).strip('*')},\n{w}" for c, w, _ in bars[::-1]], fontsize=9); bx.set_xlim(0, 145); bx.set_xticks([0, 25, 50, 75, 100])
    bx.set_xlabel("missions with a contact (%),\nall scenes but the pursuers")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(folder / "report.png", dpi=160); plt.close(fig)
    return folder / "report.png"


def report(folder: Path) -> str:
    D = load(folder)
    P = lambda part: {k: v for k, v in D.items() if v[0]["part"] == part}
    pc = lambda x: f"{100 * x:.1f}"
    rate = lambda b: f"{pc(b.mean())} ({'–'.join(pc(v) for v in interval(int(b.sum()), len(b)))})"
    med = lambda v, f=".1f": "–" if not len(v) else format(float(np.median(v)), f)
    R = ["# Evaluation of the unified filter in simulation", ""]
    # 1 ------------------------------------------------------------------ the guarantee
    keeps = ("full", "full_planner", "first", "switch", "hover", "hover_planner", "full_06", "small_06", "small_lqr", "small_plan", "small_straight", "small_learned")      # their assumptions hold
    within = [(c, E) for c, E in D.values() if c["arm"] in keeps and c["part"] != "limits"]
    if within:
        n = sum(len(E["goal"]) for _, E in within); k = sum(int(E["in_cert"].sum()) for _, E in within)
        s = sum(E["steps"].sum() for _, E in within); lost = sum(E["lost_steps"].sum() for _, E in within)
        R += ["## 1. The guarantee", "", f"Contacts while a certificate was valid: **{k} in {n:,} flights** (95 % upper bound "
              f"{100 * upper(k, n):.3f} %). The assumptions hold in all of them; {s:,.0f} decisions, {100 * lost / s:.2f} % without a certificate.", ""]
    if P("tarot"):
        R += policies(P("tarot"))
    head = "| controller | n | target reached [%] | contact [%] | tree / moving / ground | contact in certificate | time [s] | p against {} |"
    # 2, 3, 5 ------------------------------------------------------------- comparisons on the same missions
    def table(part: str, title: str, ref: str, note: str) -> None:
        L = P(part)
        if not L:
            return
        R.extend([title, "", note, ""])
        groups = dict.fromkeys((c["scene"], c["cruise"], c["vehicle"]) for c in cases(part))
        for g in groups:
            rows = {(c["arm"], c.get("label", "")): E for c, E in L.values() if (c["scene"], c["cruise"], c["vehicle"]) == g}
            order = sorted(rows, key=lambda k: list(ARMS).index(k[0])); base = rows.get((ref, ""))
            if not rows:
                continue
            R.extend([f"**{g[0]}, {g[1]:g} m/s" + (f", {g[2]} vehicle" if g[2] != "normal" else "") + "**", "", head.format("the straight controller" if part == "tarot" else "the framework"), "|" + "---|" * 8])
            for k in order:
                a, E, p = k[0], rows[k], "–"
                if base is not None and a != ref:
                    n = min(len(E["goal"]), len(base["goal"]))
                    if np.array_equal(E["seed"][:n], base["seed"][:n]):
                        q = mcnemar(E["contact"][:n], base["contact"][:n]); p = "<0.001" if q < 1e-3 else f"{q:.3f}"
                R.append(f"| {ARMS[a][0].format(k[1])} | {len(E['goal'])} | {rate(E['goal'])} | {rate(E['contact'])} | {int(E['hit_tree'].sum())} / "
                         f"{int(E['hit_hazard'].sum())} / {int(E['hit_floor'].sum())} | {'–' if ARMS[a][1].get('no_filter') else int(E['in_cert'].sum())} | {med(E['t'][E['goal']])} | {p} |")
            R.append("")
            R.extend(["| controller | smallest clearance, tree [m] | 5 % quantile | moving [m] | 5 % quantile | largest tilt [deg] | task share [%] | share changes [1/s] | rate command changes [rad/s per s] |", "|" + "---|" * 9])
            for k in order:
                E = rows[k]; hz = E["hazard"].min() < 8.9
                q = lambda v: f"{v.min():.2f} | {np.quantile(v, .05):.2f}"
                R.append(f"| {ARMS[k[0]][0].format(k[1])} | {q(E['tree'])} | {q(E['hazard']) if hz else '– | –'} | {E['tilt'].max():.1f} | {100 * E['share'].mean():.0f} | {E['dlam_per_s'].mean():.2f} | {E['drate_per_s'].mean():.1f} |")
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
    table("tarot", "## 6. The Tarot 650, scene by scene", "small_straight", "Details of the section on the trained policy. Time: median of the missions that "
          "arrived. p: exact McNemar test on contacts, against the straight controller.")
    with open(folder / "missions.csv", "w", newline="") as fh:
        cols = ["seed", "index", "goal", "hit_tree", "hit_hazard", "hit_floor", "in_cert", "t", "tree", "hazard", "tilt", "path", "vmax", "steps", "lost_steps", "share",
                "dlam_per_s", "drate_per_s"]
        w = csv.writer(fh); w.writerow(["part", "arm", "policy", "scene", "vehicle", "cruise", "factor", "value"] + cols)
        for c, E in D.values():
            for i in range(len(E["goal"])):
                w.writerow([c["part"], c["arm"], c.get("label", ""), c["scene"], c["vehicle"], c["cruise"], c.get("factor", ""), c.get("value", "")] + [
                    "" if k not in E else int(E[k][i]) if E[k].dtype.kind in "bi" else round(float(E[k][i]), 4) for k in cols])
    text = "\n".join(R) + "\n"
    (folder / "report.md").write_text(text)
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=500, help=f"missions per case, rounded up to {BATCH}s")
    p.add_argument("--jobs", type=int, default=os.cpu_count()); p.add_argument("--part", default="all")
    p.add_argument("--policy", nargs="+", default=["task_tarot650"], help="part tarot: trained policies, folders in dsrl_rescue/data or paths such as runs/s0/policy")
    p.add_argument("--only", default="", help="cases whose name contains one of these (comma)"); p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.n > 1000 * BATCH:
        p.error(f"at most {1000 * BATCH:,} missions per case: then the seeds of the next case begin")
    out = Path(a.out); (out / "batches").mkdir(parents=True, exist_ok=True)
    parts = ("main", "ablation", "limits", "pi", "tarot") if a.part == "all" else tuple(a.part.split(","))
    if not a.report:
        chosen = named(a.policy)
        todo = [(c, first_seed(c) + s, str(out / "batches" / f"{name(c)}-{first_seed(c) + s}.json")) for s in range(-(-a.n // BATCH))
                for part in parts for c in cases(part, chosen) if any(o in name(c) for o in a.only.split(","))]
        left = [j for j in todo if not flown(Path(j[2]), j[0])]
        if any(Path(j[2]).exists() for j in left):
            print(f"{sum(Path(j[2]).exists() for j in left)} batches were flown with other filter settings or weights: flown again", flush=True)
        print(f"{len(todo)} batches of {BATCH} missions, {len(todo) - len(left)} there already, {a.jobs} processes", flush=True)
        t0, busy = time.time(), 0.0
        with ProcessPoolExecutor(a.jobs) as ex:
            for i, f in enumerate(as_completed([ex.submit(batch, j) for j in left]), 1):
                k, s = f.result(); busy += s
                print(f"{i}/{len(left)} {k} {s:.0f} s; about {(time.time() - t0) / i * (len(left) - i) / 60:.0f} min left", flush=True)
    text = report(out)
    if "## The trained policy" in text:
        print("\n" + text.split("## The trained policy", 1)[1].split("\n\n")[2] + "\n")
    print(f"tables: {out / 'report.md'}, all missions: {out / 'missions.csv'}" + (f", figure: {fig}" if (fig := figure(out)) else ""))
