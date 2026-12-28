"""Camera v2 with markers: what is seen is what carries a marker that the camera can read. An obstacle counts as seen when the direction to its centre lies
inside the horizontal view (less half a marker), nothing nearer covers that line, and it is within the range at which markers are read.
Trees are remembered. Moving obstacles: forgotten when out of view ('no'), or carried on with their last speed for `keep` seconds, radius growing 0.3 m/s.
Scenes: the random ones of evaluate.py, and 'flight' = the scene of tarot650.yaml (8 m, two trees, one obstacle going to and fro across the way).

    python3 studies/limited_view/view_markers.py out/markers 2 small_learned,small_straight full,v2,v2_keep,wide102_keep flight,cross,wander"""
import json, sys, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / "scripts")]
import evaluate as ev
import dsrl_rescue.sim as sim
DRIVE, SCENES0, HZ0 = sim.drive, sim.make_scenes, sim.Hazards
MARK = 0.3

def seen(p, trees, rows, hfov, reach):
    K = trees.shape[1]; c = np.concatenate([trees[..., :2], rows[..., :2]], 1) - p[:, None]; r = np.concatenate([trees[..., 2], rows[..., 4]], 1); on = np.concatenate([trees[..., 3], rows[..., 5]], 1) > .5
    d = np.linalg.norm(c, axis=-1); u = c / np.maximum(d, 1e-6)[..., None]; near = d - r
    inside = np.abs(np.arctan2(c[..., 1], c[..., 0])) < hfov / 2 - np.arctan(MARK / 2 / np.maximum(near, .2))
    along = np.einsum("nik,njk->nij", u, c); off = np.sqrt(np.maximum((d ** 2)[:, None] - along ** 2, 0))          # object j against the line to i
    block = (off < r[:, None]) & (along > 0) & (along < near[..., None]) & on[:, None]
    block[:, np.arange(d.shape[1]), np.arange(d.shape[1])] = False
    s = on & inside & (near < reach) & ~block.any(2)
    return s[:, :K], s[:, K:]

class View:
    def __init__(self, hfov, reach, keep=0.0): self.f, self.reach, self.keep, self.mem = np.radians(hfov), reach, keep, None
    def __call__(self, task, filt, z, goal, trees, d, rows, t, *_):
        if self.mem is None or t == 0.0:
            self.mem = np.zeros(trees.shape[:2], bool); self.last = np.zeros_like(rows); self.when = np.full(rows.shape[:2], -np.inf)
        st, sr = seen(z[:, :2], trees, rows, self.f, self.reach); self.mem |= st
        self.last[sr] = rows[sr]; self.when[sr] = t; age = t - self.when
        trees, out = trees.copy(), rows.copy(); trees[..., 3] *= self.mem; out[..., 5] *= sr
        k = ~sr & (age <= self.keep) & (rows[..., 5] > .5)
        if k.any():
            g = self.last.copy(); a = np.where(np.isfinite(age), age, 0)[..., None]; g[..., :2] += g[..., 2:4] * a; g[..., 4] += .3 * a[..., 0]; out[k] = g[k]
        return DRIVE(task, filt, z, goal, trees, d, out, t)

class ToAndFro:
    """the moving obstacle of tarot650.yaml: (4.2, 2.5) <-> (4.2, -2.5), period 26.5 s, any phase"""
    def __init__(self, s, c, n, cruise, rng): self.s, self.c, self.rng, self.ph, self.t = s, c, rng, rng.uniform(0, 26.5, n), 0.0; self.set()
    def set(self):
        w = 2 * np.pi / 26.5; a = w * (self.t + self.ph); n = len(a); self.p = np.stack([np.full(n, 4.2), 2.5 * np.cos(a)], 1)[:, None]; self.v = np.stack([np.zeros(n), -2.5 * w * np.sin(a)], 1)[:, None]
    def step(self, x, t, dt): self.t = t + dt; self.set()
    rows, measure = HZ0.rows, HZ0.measure

def flight_scenes(s, n, seed):
    rng = np.random.default_rng(seed); trees = np.tile(np.array([[3., .2, .3, 1], [5.5, -1.2, .3, 1]]), (n, 1, 1)); x0 = np.zeros((n, 10)); x0[:, 2] = s.z; x0[:, 6] = 1
    return sim.Episodes(x0=x0, goal=np.tile([8., 0, s.z], (n, 1)), obst=trees), rng

VIEWS = {"full": None, "v2": (62.2, 6.0), "v2_keep": (62.2, 6.0, 3.0), "wide102": (102, 6.0), "wide102_keep": (102, 6.0, 3.0), "wide120_keep": (120, 6.0, 3.0)}
def job(a):
    view, scene, arm, seed, out = a; f = Path(out) / f"{view}-{arm}-{scene}-{seed}.json"
    if f.exists(): return f.stem
    sim.drive = DRIVE if VIEWS[view] is None else View(*VIEWS[view]); flight = scene == "flight"
    sim.make_scenes, sim.Hazards = (flight_scenes, ToAndFro) if flight else (SCENES0, HZ0)
    c = next(c for c in ev.cases("tarot") if (c["scene"], c["arm"], c["vehicle"]) == ("cross" if flight else scene, arm, "tarot")); ev.batch((c, seed, str(f))); return f.stem
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    out, batches, arms, views, scenes = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(","), sys.argv[5].split(","); Path(out).mkdir(exist_ok=True, parents=True)
    J = [(v, s, a, 50000 + 1000 * i + b, out) for b in range(batches) for i, s in enumerate(scenes) for v in views for a in arms]; t = time.time()
    with ProcessPoolExecutor(2) as p:
        for k, x in enumerate(p.map(job, J)):
            if k % 10 == 9: print(k + 1, len(J), f"{time.time()-t:.0f} s", flush=True)
    print("done", len(J), f"{time.time()-t:.0f} s")
