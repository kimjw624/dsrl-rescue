"""Flying with a camera: the space that has been seen, the frame that turns with the nose."""
from dataclasses import replace

import numpy as np

from dsrl_rescue import seen as s
from dsrl_rescue.nominal import rotation

EXACT = s.CameraConfig(range_scale=0.0, range_noise=0.0, angle_bias=0.0, angle_noise=0.0)


def test_distance_to_unseen_space_is_exact():
    rng = np.random.default_rng(0)
    for n, m, p in ((23, 17, 0.02), (30, 41, 0.3), (12, 12, 0.0)):
        S = rng.uniform(size=(n, m)) >= p; F = np.zeros((n, m), np.float32); s._distance(S, 0.1, F)
        big = np.zeros((n + 2, m + 2), bool); big[1:-1, 1:-1] = S; U = np.argwhere(~big) - 1                       # outside the map: unseen
        for i, j in rng.integers(0, (n, m), (60, 2)):
            assert abs(F[i, j] - 0.1 * max(np.sqrt(((U - (i, j)) ** 2).sum(1).min()) - 0.7072, 0.0)) < 1e-5


def test_field_never_promises_too_much_between_the_cells():
    rng = np.random.default_rng(1); m = s.SeenMap(EXACT, np.zeros((1, 2)))
    trees = np.array([[3.0, 0.6, 0.3, 1.0], [5.0, -1.0, 0.2, 1.0]])
    for h in (-0.4, 0.0, 0.5):
        m.look(0, 0.2, 0.1, h, trees)
    U = np.argwhere(~m.S[0]) * m.res + [m.x0[0], m.y0[0]]
    for a in (0.0, 0.7):
        f = m.field._replace(turn=np.array([[np.cos(a), np.sin(a)]])); P = rng.uniform((-2, -3), (6, 3), (400, 2)); c, k = np.cos(a), np.sin(a)
        q = P @ np.array([[c, -k], [k, c]])                                                                      # the same points in the turned frame
        d = s.unseen_distances(q[None], f)[0] + f.need
        true = np.array([np.sqrt(((U - p) ** 2).sum(1).min()) for p in P])
        assert (d <= true + 0.075).all() and (d >= true - 0.16).all()


def test_no_obstacle_stands_unnoticed_in_seen_space():
    rng = np.random.default_rng(2); E, M = 40, 6
    trees = np.concatenate([rng.uniform((2.8, -4), (12, 4), (E, M, 2)), rng.uniform(0.1, 0.3, (E, M, 1)), np.ones((E, M, 1))], 2)
    trees[..., 3] = np.linalg.norm(trees[..., :2], axis=2) > 2.6
    cam = s.SimCamera(EXACT, trees, np.zeros((E, 2)), rng); on = np.ones(E, bool)
    for k in range(90):
        x = np.zeros((E, 10)); x[:, 0] = 0.05 * k; x[:, 1] = np.sin(0.1 * k); a = 0.6 * np.sin(0.2 * k) / 2; x[:, 6], x[:, 9] = np.cos(a), np.sin(a)
        known, field = cam.step(x, x, on, 0.04)
    miss = (trees[..., 3] > 0.5) & (known[..., 3] < 0.5); e, i = np.nonzero(miss)
    cell = lambda e, i: (int(round((trees[e, i, 0] - field.x0[e]) / field.res)), int(round((trees[e, i, 1] - field.y0[e]) / field.res)))
    assert miss.any() and (known[..., 3] > 0.5).any()
    inside = np.array([cam.space.S[(a, *cell(a, b))] and s.unseen_distances(trees[a, b, None, None, :2], s.Field(field.F[a:a + 1], field.x0[a:a + 1], field.y0[a:a + 1], *field[3:5], field.turn[a:a + 1]))[0, 0] + field.need > 0.1
                       for a, b in zip(e, i)])
    assert not inside.any()


def test_turned_frame():
    rng = np.random.default_rng(3); E = 7; psi = rng.uniform(-3, 3, E); q = rng.normal(size=(E, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
    z = np.concatenate([rng.normal(size=(E, 6)), q], 1); goal, d = rng.normal(size=(2, E, 3)); trees, hz = rng.normal(size=(E, 3, 4)), rng.normal(size=(E, 2, 6))
    zt, gt, tt, dt, ht = s.turned(psi, z, goal, trees, d, hz)
    Q = np.stack([[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]] for a in psi])                # turned frame -> ground
    back = lambda v: np.einsum("eij,ej->ei", Q, v)
    assert np.allclose(np.einsum("eij,ejk->eik", Q, rotation(zt[:, 6:])), rotation(q)) and np.allclose(back(zt[:, :3]), z[:, :3]) and np.allclose(back(zt[:, 3:6]), z[:, 3:6])
    assert np.allclose(back(gt), goal) and np.allclose(back(dt), d) and np.allclose(tt[..., 2:], trees[..., 2:])
    assert np.allclose(np.einsum("eij,elj->eli", Q[:, :2, :2], tt[..., :2]), trees[..., :2])
    assert all(np.allclose(np.einsum("eij,elj->eli", Q[:, :2, :2], ht[..., k:k + 2]), hz[..., k:k + 2]) for k in (0, 2))
    X = np.repeat(z[:, None], 4, 1); assert np.allclose(s.turned(psi, X, goal, trees, d, hz)[0][:, 2], zt)            # stored plans


def test_missions_with_a_camera():
    from dsrl_rescue import DATA
    from dsrl_rescue.config import RescueConfig
    from dsrl_rescue.model import load_backup
    from dsrl_rescue.sim import SceneConfig, TrueVehicle, run
    m, actor, _ = load_backup(DATA / "hover_tarot650")
    r = run(m, actor, RescueConfig(per_step=3, blends=(1.0, 0.5, 0.0)), scene=SceneConfig(n_hazards=0, tree_r=(0.15, 0.3)), veh=TrueVehicle(a_max=1.3 * 9.81), n=6, seed=5, T=60.0,
            camera=replace(s.CameraConfig(), age=0.12), scan=30.0)
    assert r["tree"] == 0 and r["goal"] >= 0.8 and r["mode_lost"] < 0.01
