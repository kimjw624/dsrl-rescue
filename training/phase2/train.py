#!/usr/bin/env python3
"""Phase II: train the residual task policy with the safety filter in the loop (SAC, JAX; the simulation runs on the CPU).

  python training/phase2/train.py --out runs/s0 --seed 0 --workers 8
  python training/phase2/train.py --out runs/rates_s0 --kind rates --seed 0 --workers 8         # the residual of DSRL

Writes <out>/policy/ (for scripts/evaluate.py, rehearse.py and the node), <out>/log.csv (validation) and <out>/config.json.
The vehicle, the filter and the drone radius are those of a flight file (--config tarot650). Nearly all time goes into the
simulation with the filter, so more --workers (one per core) help, a GPU does not.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import numpy as np  # noqa: E402


# --------------------------------------------------------------------------- simulation processes
def make_env(a: dict, seed: int, n: int, first: int, T: float = 40.0):
    from dsrl_rescue.deploy.settings import RuntimeConfig, build, policy_folder, read_yaml
    from dsrl_rescue.env import RescueEnv, Reward
    from dsrl_rescue.model import load_backup
    from dsrl_rescue.task import TaskConfig
    rc = build(RuntimeConfig, read_yaml(ROOT / "ros2/dsrl_rescue_bridge/config" / f"{a['config']}.yaml"))
    m, actor, _ = load_backup(policy_folder(a.get("policy") or rc.policy))
    m.r_drone = rc.drone_radius
    return RescueEnv(m, actor, rc.filter_config(), TaskConfig(**a["task"]), n=n, seed=seed, first=first, T=T, cruise=a["cruise"], a_max=a["a_max"],
                     reward=Reward(**a["reward"]), use_filter=a["use_filter"])


def worker(pipe, a: dict, seed: int, groups: int, n: int, first: int) -> None:
    envs = [make_env(a, seed + 100_000 * g, n, first + g) for g in range(groups)]
    pipe.send(np.concatenate([e.reset() for e in envs]))
    while (act := pipe.recv()) is not None:
        out = [e.step(x) for e, x in zip(envs, np.split(act, groups))]
        pipe.send((np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]), np.concatenate([o[2] for o in out]),
                   np.concatenate([o[3]["next_obs"] for o in out]), np.concatenate([o[3]["valid"] for o in out]),
                   np.concatenate([o[3]["hit"] for o in out]), np.concatenate([np.full(n, o[3]["ended"]) for o in out])))


def fly(a: dict, layers: list | None, scenes: range, n: int, seed: int) -> dict:
    """Validation: the same missions every time, the mean action. layers None: the nominal controller (a = 0)."""
    t, hit, reach, ret = [], [], [], []
    for s in scenes:
        e = make_env(a, seed + 1000 * s, n, s - 1, T=45.0)
        o, end = e.reset(), np.full(n, 45.0)
        h, g, R, over = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n), False
        while not over:
            x = o
            if layers is not None:
                for i, (w, b) in enumerate(layers):
                    x = x @ w + b
                    x = np.maximum(x, 0.0) if i < len(layers) - 1 else np.tanh(x)
            o, r, done, info = e.step(x if layers is not None else np.zeros((n, e.tc.n_act)))
            over = info["ended"]; R += r; h |= info["hit"]; g |= info["goal"]; end[info["goal"]] = info["t"]
        t.append(float(end.mean())); hit.append(int(h.sum())); reach.append(int(g.sum())); ret.append(float(R.mean()))
    return {"time": float(np.mean(t)), "times": [round(v, 2) for v in t], "contacts": sum(hit), "reached": sum(reach) / (n * len(t)), "return": float(np.mean(ret))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True); p.add_argument("--config", default="tarot650", help="flight file: vehicle size, delay, filter")
    p.add_argument("--policy", default="", help="hover policy instead of the one in the flight file (a folder)")
    p.add_argument("--kind", default="velocity", choices=("velocity", "rates")); p.add_argument("--repeat", type=int, default=5, help="control steps per decision")
    p.add_argument("--planner", action="store_true", help="residual on the heading search"); p.add_argument("--no-steer", action="store_true", help="velocity: the filter's go-around escapes do not follow the policy")
    p.add_argument("--no-filter", action="store_true", help="train without the filter (to see what the filter in the loop brings)")
    p.add_argument("--cruise", type=float, default=1.0); p.add_argument("--a-max", type=float, default=12.75, help="thrust limit of the simulated vehicle [m/s^2]")
    p.add_argument("--steps", type=float, default=4e5, help="decisions"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1); p.add_argument("--groups", type=int, default=4); p.add_argument("--n", type=int, default=12, help="missions per group")
    p.add_argument("--updates", type=float, default=1.0, help="gradient steps per decision"); p.add_argument("--batch", type=int, default=128); p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-step", type=int, default=3, help="rewards summed before the critic takes over")
    p.add_argument("--gamma", type=float, default=0.0, help="per decision (0: a horizon of 8 s)"); p.add_argument("--width", type=int, default=128); p.add_argument("--start", type=int, default=5000)
    p.add_argument("--warm", type=int, default=3000, help="gradient steps of the critics alone before the policy may move")
    p.add_argument("--entropy", type=float, default=-1.0, help="target entropy per action"); p.add_argument("--evals", type=int, default=8); p.add_argument("--val", type=int, default=16, help="validation missions per scene")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="reward weights (dsrl_rescue/env.py)")
    q = p.parse_args()

    import jax
    import jax.numpy as jnp
    from dsrl_rescue.env import SCENES, Reward
    from dsrl_rescue.task import TaskConfig, mirror, save
    tc = TaskConfig(kind=q.kind, repeat=q.repeat, planner=q.planner, steer_escapes=q.kind == "velocity" and not q.no_steer)
    a = {"config": q.config, "policy": q.policy, "task": asdict(tc), "cruise": q.cruise, "a_max": q.a_max, "use_filter": not q.no_filter,
         "reward": asdict(replace(Reward(), **{k: float(v) for k, v in (s.split("=") for s in q.set)}))}
    gamma = q.gamma or float(np.exp(-0.04 * tc.repeat / 8.0))
    out = Path(q.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(q), **a, "gamma": gamma}, indent=2))
    no, na, W = tc.n_obs, tc.n_act, q.width

    # ----------------------------------------------------------------------- networks
    def init(key, sizes, last=1.0):
        P = []
        for i, (u, v) in enumerate(zip(sizes, sizes[1:])):
            key, k = jax.random.split(key)
            P.append([jax.nn.initializers.orthogonal(last if i == len(sizes) - 2 else np.sqrt(2))(k, (u, v)), jnp.zeros(v)])
        return P

    def net(P, x, norm=False):
        for i, (w, b) in enumerate(P):
            x = x @ w + b
            if i < len(P) - 1:
                x = jax.nn.relu((x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-5) if norm else x)
        return x

    def sample(P, o, key):
        y = net(P, o); mu, ls = y[..., :na], jnp.clip(y[..., na:] - 1.0, -5.0, 1.0)
        g = mu + jnp.exp(ls) * jax.random.normal(key, mu.shape)
        lp = (-0.5 * ((g - mu) / jnp.exp(ls)) ** 2 - ls - 0.5 * jnp.log(2 * jnp.pi) - 2.0 * (jnp.log(2.0) - g - jax.nn.softplus(-2.0 * g))).sum(-1)
        return jnp.tanh(g), lp

    key = jax.random.PRNGKey(q.seed); key, k1, k2, k3 = jax.random.split(key, 4)
    actor = init(k1, (no, W, W, 2 * na), last=0.01)                      # starts as the nominal controller
    critic = [init(k, (no + na, W, W, 1)) for k in (k2, k3)]
    S = {"pi": actor, "q": critic, "qt": critic, "la": jnp.log(0.05)}
    zeros = lambda t: jax.tree_util.tree_map(jnp.zeros_like, t)
    M = {n: (zeros(S[n]), zeros(S[n])) for n in ("pi", "q", "la")}
    so, sa = (jnp.asarray(v) for v in mirror(tc))

    def adam(P, g, mv, t, lr):
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree_util.tree_leaves(g))); g = jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, 10.0 / (norm + 1e-9)), g)
        m1 = jax.tree_util.tree_map(lambda u, v: 0.9 * u + 0.1 * v, mv[0], g); m2 = jax.tree_util.tree_map(lambda u, v: 0.999 * u + 0.001 * v * v, mv[1], g)
        new = jax.tree_util.tree_map(lambda p_, u, v: p_ - lr * (u / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), P, m1, m2)
        return new, (m1, m2)

    def update(carry, x):
        S, M, t = carry
        (o, u, r, o2, g), key = x                                        # g: discount of the value at o2 (0 after an end)
        kf, ka, kb = jax.random.split(key, 3)
        f = jax.random.bernoulli(kf, 0.5, (len(o), 1))                    # half of the batch seen in a mirror
        o, o2, u = jnp.where(f, o * so, o), jnp.where(f, o2 * so, o2), jnp.where(f, u * sa, u)
        al = jnp.exp(S["la"]); t = t + 1.0
        u2, lp2 = sample(S["pi"], o2, ka)
        Q = lambda P, o, u: jnp.stack([net(c, jnp.concatenate([o, u], -1), True)[..., 0] for c in P])
        y = r + g * (Q(S["qt"], o2, u2).min(0) - al * lp2)
        lq, gq = jax.value_and_grad(lambda P: ((Q(P, o, u) - y) ** 2).mean())(S["q"])
        qn, mq = adam(S["q"], gq, M["q"], t, q.lr)
        def lpi(P):
            v, lp = sample(P, o, kb)
            return (al * lp - Q(qn, o, v).min(0)).mean(), lp
        (_, lp), gp = jax.value_and_grad(lpi, has_aux=True)(S["pi"])
        pn, mp_ = adam(S["pi"], gp, M["pi"], t, jnp.where(t > q.warm, q.lr, 0.0))
        ga = -(lp.mean() + q.entropy * na)
        la, ma = adam(S["la"], ga, M["la"], t, jnp.where(t > q.warm, q.lr, 0.0))
        S = {"pi": pn, "q": qn, "qt": jax.tree_util.tree_map(lambda u_, v: u_ + 0.005 * (v - u_), S["qt"], qn), "la": jnp.clip(la, -9.0, 0.0)}
        return (S, {"pi": mp_, "q": mq, "la": ma}, t), (lq, y.mean())

    train = jax.jit(lambda c, B, k: jax.lax.scan(update, c, (B, k)))
    act = jax.jit(lambda P, o, k: sample(P, o, k)[0])
    mean = lambda P: [(np.asarray(w)[:, :na] if i == len(P) - 1 else np.asarray(w), np.asarray(b)[:na] if i == len(P) - 1 else np.asarray(b)) for i, (w, b) in enumerate(P)]

    # ----------------------------------------------------------------------- simulation
    N = q.workers * q.groups * q.n
    ctx, pipes, procs, envs = mp.get_context("spawn"), [], [], None
    base = 1_000_000 * (1 + q.seed)
    if q.workers > 1:
        for w in range(q.workers):
            here, there = ctx.Pipe(); pr = ctx.Process(target=worker, args=(there, a, base + 10_000 * w, q.groups, q.n, w * q.groups), daemon=True); pr.start(); pipes.append(here); procs.append(pr)
        obs = np.concatenate([c.recv() for c in pipes])
    else:
        envs = [make_env(a, base + 100_000 * g, q.n, g) for g in range(q.groups)]; obs = np.concatenate([e.reset() for e in envs])

    def step(u):
        if envs is not None:
            o = [e.step(x) for e, x in zip(envs, np.split(u, q.groups))]
            return [np.concatenate(v) for v in zip(*[(x[0], x[1], x[2], x[3]["next_obs"], x[3]["valid"], x[3]["hit"], np.full(q.n, x[3]["ended"])) for x in o])]
        for c, x in zip(pipes, np.split(u, q.workers)):
            c.send(x)
        return [np.concatenate(v) for v in zip(*[c.recv() for c in pipes])]

    # ----------------------------------------------------------------------- loop
    cap = int(min(q.steps, 1_000_000)) + N
    B = {"o": np.zeros((cap, no), np.float32), "u": np.zeros((cap, na), np.float32), "r": np.zeros(cap, np.float32), "o2": np.zeros((cap, no), np.float32), "g": np.zeros(cap, np.float32)}
    open_ = [[] for _ in range(N)]                                       # the last decisions of every mission, not yet n steps old
    size = ptr = total = hits = 0; owed = 0.0; rng = np.random.default_rng(q.seed); carry = (S, M, jnp.array(0.0))
    best, t0, marks = np.inf, time.time(), list(np.linspace(q.steps / q.evals, q.steps, q.evals)); K = 32
    log = open(out / "log.csv", "w", newline=""); lw = csv.writer(log); lw.writerow("decisions minutes time_s contacts reached return times alpha q_mean train_contacts".split())
    val = lambda L: fly(a, L, range(len(SCENES)), q.val, 500_000)
    v = val(None); lw.writerow([0, 0, v["time"], v["contacts"], v["reached"], v["return"], v["times"], "", "", ""]); log.flush()
    print(f"nominal controller: {v}", flush=True); t0 = time.time(); qm = 0.0
    while total < q.steps:
        key, k = jax.random.split(key)
        u = np.asarray(act(carry[0]["pi"], jnp.asarray(obs, jnp.float32), k))
        o1, r, d, o2, ok, h, e = step(u.astype(np.float64))
        for j in np.flatnonzero(ok):
            open_[j].append((obs[j], u[j], r[j]))
            stop = d[j] or e[j]
            while open_[j] and (stop or len(open_[j]) == q.n_step):
                L = open_[j]; g = gamma ** np.arange(len(L))
                B["o"][ptr], B["u"][ptr], B["r"][ptr], B["o2"][ptr], B["g"][ptr] = L[0][0], L[0][1], sum(x[2] * y for x, y in zip(L, g)), o2[j], 0.0 if d[j] else gamma ** len(L)
                ptr, size = (ptr + 1) % cap, min(size + 1, cap); L.pop(0)
        n = int(ok.sum()); obs, total, hits = o1, total + n, hits + int(h.sum())
        if size >= q.start:
            owed += n * q.updates
            while owed >= K:
                owed -= K; j = rng.integers(0, size, (K, q.batch)); key, k = jax.random.split(key)
                carry, (_, y) = train(carry, tuple(jnp.asarray(B[x][j]) for x in ("o", "u", "r", "o2", "g")), jax.random.split(k, K)); qm = float(y[-1])
        if marks and total >= marks[0]:
            marks.pop(0); L = mean(carry[0]["pi"]); v = val(L); al = float(jnp.exp(carry[0]["la"]))
            lw.writerow([total, round((time.time() - t0) / 60, 1), v["time"], v["contacts"], v["reached"], v["return"], v["times"], al, qm, hits]); log.flush()
            print(f"{total} decisions, {(time.time() - t0) / 60:.1f} min: {v}  alpha {al:.3f} q {qm:.2f} training contacts {hits}", flush=True)
            meta = {"run": out.name, "decisions": total, "validation": v, "train": {**a, "seed": q.seed}}
            save(out / "last", tc, L, meta)
            score = v["time"] + 100.0 * v["contacts"] / (q.val * len(SCENES))          # a contact counts like 100 s
            if score < best:
                best = score; save(out / "policy", tc, L, meta)
    for c in pipes:
        c.send(None)


if __name__ == "__main__":
    main()
