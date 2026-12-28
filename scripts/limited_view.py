"""Flights that know the obstacles only from a camera v2 with markers (simulation, fixed obstacles only). Guide: docs/LIMITED_VIEW.md

    python3 scripts/limited_view.py                         4 batches of 50 missions per case, about 15 minutes on two cores
    python3 scripts/limited_view.py --batches 200 --workers 8 --out ~/limited_view

Every batch is one file; started again, it goes on where it stopped. The obstacles are boxes and trunks up to 0.6 m wide.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import evaluate as ev

VIEWS = {   # name: (what it is, options of sim.run, options of CameraConfig)
    "all": ("knows every obstacle", None, {}),
    "now": ("camera, filter as it is", {"guard": False, "look": False}, {}),
    "seen": ("camera, only through seen space", {"look": False, "scan": 30.0}, {}),
    "look": ("the same, and the nose turns to unseen places", {"scan": 30.0}, {}),
}
SCENES = {"scattered": {**ev.SCENES["trees"], "tree_r": (0.15, 0.30)}, "dense": {**ev.SCENES["dense_wide"], "tree_r": (0.15, 0.30)}}
T_MAX = 60.0


def fly(job: tuple) -> None:
    view, task, scene, vehicle, seed, n, file = job
    if file.exists():
        return
    from dsrl_rescue import DATA
    from dsrl_rescue.config import RescueConfig
    from dsrl_rescue.model import load_backup
    from dsrl_rescue.nominal import Nominal, NominalConfig
    from dsrl_rescue.seen import CameraConfig
    from dsrl_rescue.sim import SceneConfig, TrueVehicle, run
    from dsrl_rescue.task import LearnedTask
    m, actor, _ = load_backup(DATA / ev.HOVER[vehicle]); true, delay = ev.VEHICLES[vehicle]
    cfg = RescueConfig.from_dict({**ev.ARMS["small_learned"][1]["over"], "delay": delay})
    T = LearnedTask(m, DATA / "task_tarot650", 1.0) if task == "learned" else Nominal(m, NominalConfig(cruise=1.0, search=False))
    _, how, cam = VIEWS[view]
    r = run(m, actor, cfg, scene=SceneConfig(**SCENES[scene]), veh=TrueVehicle(**true), n=n, seed=seed, cruise=1.0, T=T_MAX, task=T,
            **({} if how is None else {"camera": CameraConfig(**cam), **how}))
    tmp = file.with_suffix(".part"); tmp.write_text(json.dumps(r["per_episode"])); tmp.rename(file)


def table(out: Path, cases: list) -> str:
    L = ["| obstacles | wind | task | what the filter knows | missions | arrived | contacts | under a certificate | not there after 60 s | mean time [s] |", "|" + "---|" * 10]
    for view, task, scene, vehicle in cases:
        E = [json.loads(f.read_text()) for f in sorted(out.glob(f"{view}-{task}-{scene}-{vehicle}-*.json"))]
        if not E:
            continue
        g = lambda k: np.concatenate([np.asarray(e[k]) for e in E])
        ok, hit = g("goal"), g("hit_tree") | g("hit_floor")
        L.append(f"| {scene} | {'yes' if vehicle.endswith('windy') else 'no'} | {task} | {VIEWS[view][0]} | {len(ok)} | {ok.sum()} | {hit.sum()} | {g('in_cert').sum()} | {(~ok & ~hit).sum()} "
                 f"| {np.where(ok, g('t'), T_MAX).mean():.1f} |")
    return "\n".join(L)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--batches", type=int, default=4); a.add_argument("--workers", type=int, default=os.cpu_count()); a.add_argument("--out", default="out/limited_view")
    a.add_argument("--seed", type=int, default=600_000); a.add_argument("--n", type=int, default=50)
    for k, v in (("views", VIEWS), ("scenes", SCENES), ("tasks", ("learned", "straight")), ("vehicles", ("tarot", "tarot_windy"))):
        a.add_argument(f"--{k}", nargs="+", default=list(v), choices=list(v))
    a = a.parse_args(); out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True); t = time.time()
    cases = [(v, k, s, w) for s in a.scenes for w in a.vehicles for k in a.tasks for v in a.views]
    seeds = lambda s, w: a.seed + 100_000 * list(SCENES).index(s) + 50_000 * (w == "tarot_windy")        # the same missions for every view and task
    jobs = [(*c, seeds(c[2], c[3]) + b, a.n, out / f"{'-'.join(c)}-{seeds(c[2], c[3]) + b}.json") for b in range(a.batches) for c in cases]
    with ProcessPoolExecutor(a.workers) as p:
        for i, _ in enumerate(p.map(fly, jobs), 1):
            print(f"\r{i} of {len(jobs)} batches, {(time.time() - t) / 60:.0f} min", end="", flush=True)
    s = table(out, cases); (out / "table.md").write_text(s + "\n"); print("\n\n" + s)


if __name__ == "__main__":
    main()
