"""First look: the shipped controllers (trained and tuned with full view), when only what a forward camera sees is passed to them.
A tree or moving obstacle is seen when at least 2 of 121 rays across the horizontal field of view hit it first (so trees hide things) within the range. Trees are
remembered once seen (they do not move). Moving obstacles are known only while seen. heading 'fixed': always towards +x (where the target is); 'turn': the
camera turns towards the direction of flight with at most 0.4 rad/s (the yaw limit of tarot650.yaml).

    python3 studies/limited_view/view_angles.py out/angles 2 small_learned          2 batches of 50 missions per view and scene"""
import json, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / "scripts")]
import evaluate as ev
import dsrl_rescue.sim as sim

DRIVE, RAYS = sim.drive, 121


def seen(p, heading, trees, rows, hfov, reach):
    """p (n, 2); trees (n, M, 4) x y r on; rows (n, L, 6) x y vx vy r on -> which are seen"""
    n = len(p); K = trees.shape[1]
    c = np.concatenate([trees[..., :2], rows[..., :2]], 1) - p[:, None]; r = np.concatenate([trees[..., 2], rows[..., 4]], 1); on = np.concatenate([trees[..., 3], rows[..., 5]], 1) > 0.5
    a = heading[:, None] + np.linspace(-hfov / 2, hfov / 2, RAYS)[None]
    d = np.stack([np.cos(a), np.sin(a)], -1)                                   # (n, rays, 2)
    b = np.einsum("nrk,nok->nro", d, c); q = b * b - ((c ** 2).sum(-1) - r ** 2)[:, None]
    t = np.where((q >= 0) & on[:, None], b - np.sqrt(np.maximum(q, 0)), np.inf); t = np.where(t < 0.0, np.inf, t)     # distance to the surface along the ray
    first = t.argmin(2); hit = np.take_along_axis(t, first[..., None], 2)[..., 0] <= reach
    s = np.stack([((first == k) & hit).sum(1) >= 2 for k in range(c.shape[1])], 1)
    return s[:, :K], s[:, K:]


class View:
    def __init__(self, hfov_deg, reach, turn=False):
        self.f, self.reach, self.turn, self.mem, self.h, self.t = np.radians(hfov_deg), reach, turn, None, None, None

    def __call__(self, task, filt, z, goal, trees, d, rows, t, *_):
        n = len(z)
        if self.mem is None or t == 0.0:
            self.mem, self.h, self.t = np.zeros(trees.shape[:2], bool), np.zeros(n), t
        if self.turn:
            v = z[:, 3:5]; want = np.where(np.linalg.norm(v, axis=1) > 0.3, np.arctan2(v[:, 1], v[:, 0]), self.h)
            e = (want - self.h + np.pi) % (2 * np.pi) - np.pi; self.h = self.h + np.clip(e, -0.4 * (t - self.t), 0.4 * (t - self.t)); self.t = t
        st, sr = seen(z[:, :2], self.h, trees, rows, self.f, self.reach)
        self.mem |= st
        trees, rows = trees.copy(), rows.copy()
        trees[..., 3] *= self.mem; rows[..., 5] *= sr
        return DRIVE(task, filt, z, goal, trees, d, rows, t)


VIEWS = {"full": None, "360_3": (360, 3.0), "120_3": (120, 3.0), "90_3": (90, 3.0), "87_3": (87, 3.0), "87_6": (87, 6.0), "73_3": (73, 3.0), "73_6": (73, 6.0), "60_3": (60, 3.0),
         "87_3_turn": (87, 3.0, True), "73_3_turn": (73, 3.0, True), "73_6_turn": (73, 6.0, True)}


def job(a):
    view, scene, arm, vehicle, seed, out = a
    f = Path(out) / f"{view}-{arm}-{scene}-{vehicle}-{seed}.json"
    if f.exists():
        return f.stem
    sim.drive = DRIVE if VIEWS[view] is None else View(*VIEWS[view])
    c = next(c for c in ev.cases("tarot") if (c["scene"], c["arm"], c["vehicle"]) == (scene, arm, vehicle))
    ev.batch((c, seed, str(f)))
    return f.stem


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    out = sys.argv[1]; Path(out).mkdir(exist_ok=True); batches = int(sys.argv[2]); arms = sys.argv[3].split(","); views = sys.argv[4].split(",") if len(sys.argv) > 4 else list(VIEWS)
    J = [(v, s, a, veh, 40000 + 1000 * i + b, out) for b in range(batches) for i, (s, veh) in enumerate([(s, w) for s in ev.TAROT_SCENES for w in ("tarot",)]) for v in views for a in arms]
    t = time.time()
    with ProcessPoolExecutor(2) as p:
        for k, _ in enumerate(p.map(job, J)):
            if k % 20 == 19: print(k + 1, len(J), f"{time.time() - t:.0f} s", flush=True)
    print("done", len(J), f"{time.time() - t:.0f} s")
