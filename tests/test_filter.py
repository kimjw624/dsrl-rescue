"""The mathematics: each guarantee against a brute-force or independent computation (scripts/check.py)."""
import numpy as np
import pytest

import check
from dsrl_rescue.config import RescueConfig
from dsrl_rescue.filter import RescueFilter
from dsrl_rescue.model import CylModel
from dsrl_rescue.sim import SceneConfig, run


@pytest.mark.parametrize("name", ["lemma", "queue", "kernel", "hover", "smooth"])
def test_check(name, setup):
    assert check.CHECKS[name](*setup)


def test_tube_covers_flown_plans(setup):
    e, T = check.flown_plans(*setup, n=256)
    for k in ("p", "z", "v"):
        assert (e[k] <= getattr(T, k)).all(1).mean() >= 0.97


def test_design_reproduces_the_shipped_constants(setup):
    m = setup[0]
    again = CylModel.design(m.settings)
    for k in ("K", "P", "S", "D", "Kt", "low", "high"):
        np.testing.assert_allclose(getattr(again, k), getattr(m, k), rtol=1e-6, atol=1e-9)
    assert again.rho_xy == pytest.approx(m.rho_xy) and again.z_ext == pytest.approx(m.z_ext)


def test_settings_are_checked():
    with pytest.raises(ValueError):
        RescueConfig(variants=((0.5, 0.0),))                 # slower than the obstacles
    with pytest.raises(ValueError):
        RescueConfig(blends=(0.0, 1.0))
    with pytest.raises(ValueError):
        RescueConfig.from_dict({"dealy": 0.1})


def test_decision_stays_inside_the_command_box(setup):
    m, actor, c = setup
    f, rng = RescueFilter(m, actor, c), np.random.default_rng(0)
    z = check.random_states(rng, 50)
    trees = np.tile([[1.0, 0.5, 0.3, 1.0], [-1.0, -0.8, 0.3, 1.0]], (50, 1, 1))
    hz = np.tile([[2.0, 0.0, -0.5, 0.0, 0.3, 1.0]], (50, 1, 1))
    for k in range(3):
        u, info = f.decide(z, np.tile([14.0, 2, -2, 0.5], (50, 1)), np.zeros((50, 3)), trees, hz, 0.04 * k, np.tile([14.0, 0, 1.5], (50, 1)))
        assert np.isfinite(u).all() and (u >= m.low - 1e-9).all() and (u <= m.high + 1e-9).all()
    assert set(info["mode"]) <= {0, 1, 2}


def test_a_wider_drone_is_the_same_as_thicker_obstacles(setup):
    """Also for the learned hover policy, which was trained for one drone size and does not see it."""
    from copy import deepcopy
    m, actor, c = setup
    rng = np.random.default_rng(4); z = check.random_states(rng, 200)
    trees = np.zeros((200, 2, 4)); trees[..., 3] = 1.0; trees[..., 2] = rng.uniform(0.15, 0.4, (200, 2))
    ang, gap = rng.uniform(-np.pi, np.pi, (200, 2)), rng.uniform(1.2, 3.5, (200, 2))
    trees[..., :2] = z[:, None, :2] + gap[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1)
    hz, d, goal, task = np.zeros((200, 1, 6)), np.zeros((200, 3)), np.tile([14.0, 0, 1.5], (200, 1)), np.tile([9.81, 0, 0.2, 0], (200, 1))
    out = []
    for extra in (0.17, 0.0):                                # a drone 0.17 m wider; then trees 0.17 m thicker
        k = deepcopy(m); k.r_drone = m.r_drone + extra
        t = trees.copy(); t[..., 2] += 0.17 - extra
        out.append(RescueFilter(k, type(actor)(k, actor.layers, actor.activation, actor.mid - actor.half, actor.mid + actor.half), c)
                   .decide(z, task, d, t, hz, 0.0, goal))
    np.testing.assert_allclose(out[0][0], out[1][0], atol=1e-6)
    assert (out[0][1]["n_cert"] == out[1][1]["n_cert"]).all() and out[0][1]["n_cert"].max() > 0


def test_no_contact_in_closed_loop(setup):
    m, actor, c = setup
    r = run(m, actor, c, scene=SceneConfig(), n=12, seed=3, cruise=1.5, T=30.0)
    assert r["contact_in_cert"] == 0.0 and r["tree"] == 0.0 and r["goal"] >= 0.9


def test_training_environment(setup):
    from dsrl_rescue.env import RescueEnv
    m, actor, c = setup
    from dsrl_rescue.task import TaskConfig
    for kind in ("velocity", "rates"):
        tc = TaskConfig(kind=kind, planner=kind == "velocity")
        env = RescueEnv(m, actor, c, tc, n=8, seed=1, first=2)
        obs = env.reset()
        assert obs.shape == (8, tc.n_obs)
        for _ in range(3):
            obs, reward, done, info = env.step(np.full((8, tc.n_act), 0.2))
            assert np.isfinite(obs).all() and np.isfinite(reward).all() and info["valid"].shape == (8,)


def test_small_sets_take_turns_through_all_escapes(setup):
    m, actor, _ = setup
    f = RescueFilter(m, actor, RescueConfig(blends=(1.0, 0.5, 0.0), per_step=3))
    seen, last = set(), np.array([4])
    assert f.C == 18 and f.R == 9
    for _ in range(3):
        c = f._candidates(last)
        assert c.shape == (1, 9) and set(f.lam[c[0]]) == {1.0, 0.5, 0.0} and (f.lam[c[0, -3:]] == 0.0).all()
        assert last[0] in f.var[c[0]]                        # the one flown last is always tried
        seen |= set(f.var[c[0]])
    assert seen == set(range(6))


def test_free_direction_keeps_its_side(setup):
    """At a standstill in front of a tree, left and right are equally good: noise must not make the choice alternate."""
    m, actor, c = setup
    f, rng = RescueFilter(m, actor, c), np.random.default_rng(1)
    trees, target, side = np.array([[[2.0, 0.0, 0.3, 1.0]]]), np.array([[10.0, 0.0, 1.5]]), []
    for _ in range(50):
        z = np.array([[0.0, 0, 1.5, 0, 0, 0, 1, 0, 0, 0]]); z[0, :2] += rng.normal(0, 0.03, 2); z[0, 3:5] += rng.normal(0, 0.05, 2)
        to = f.towards(z, target, trees)[0]
        side.append(np.sign(to[1]))
        assert abs(np.linalg.norm(to) - 1.0) < 1e-6 and abs(np.degrees(np.arctan2(to[1], to[0]))) > 15
    assert len(set(side)) == 1


def test_escapes_past_an_obstacle_need_the_target(setup):
    m, actor, c = setup
    with pytest.raises(ValueError, match="target"):
        RescueFilter(m, actor, c).decide(check.random_states(np.random.default_rng(0), 1), np.array([[m.gravity, 0, 0, 0]]), np.zeros((1, 3)),
                                         np.zeros((1, 1, 4)), np.zeros((1, 1, 6)), 0.0)


def test_no_standstill_between_dense_trees(setup):
    """Before the tuning, a quarter of these missions hung in front of a gap at 1 m/s."""
    m, actor, c = setup
    r = run(m, actor, c, scene=SceneConfig(n_hazards=0, n_trees=(8, 11), gap=1.8), n=12, seed=3, cruise=1.0, T=40.0)
    assert r["tree"] == 0.0 and r["goal"] == 1.0
