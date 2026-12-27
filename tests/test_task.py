"""The learned task policy (Phase II): symmetries of what it sees and does, export, and the same behaviour in every place that uses it."""
import numpy as np
import pytest

from dsrl_rescue.config import RescueConfig
from dsrl_rescue.filter import RescueFilter
from dsrl_rescue.task import PLAN, LearnedTask, TaskCommand, TaskConfig, drive, mirror, observe, save


def scene(rng, E=40):
    z = np.zeros((E, 10)); z[:, 6] = 1.0; z[:, 2] = 1.5; z[:, 3:6] = rng.normal(0, 0.4, (E, 3))
    z[:, 7:10] = rng.normal(0, 0.05, (E, 3)); z[:, 6:10] /= np.linalg.norm(z[:, 6:10], axis=1, keepdims=True)
    goal = np.tile([9.0, 0.0, 1.5], (E, 1))
    trees = np.zeros((E, 5, 4)); trees[..., :2] = rng.uniform([-1, -4], [8, 4], (E, 5, 2)); trees[..., 2] = 0.3; trees[..., 3] = rng.random((E, 5)) > 0.3
    hz = np.zeros((E, 2, 6)); hz[..., :2] = rng.uniform([0, -4], [8, 4], (E, 2, 2)); hz[..., 2:4] = rng.normal(0, 0.4, (E, 2, 2)); hz[..., 4] = 0.3; hz[..., 5] = 1.0
    return z, goal, trees, hz, rng.normal(0, 0.3, (E, 3))


@pytest.mark.parametrize("kind", ["velocity", "rates"])
def test_left_and_right_are_exchanged_consistently(setup, kind):
    m, rng, c = setup[0], np.random.default_rng(0), TaskConfig(kind=kind)
    z, goal, trees, hz, d = scene(rng)
    a, last, share = rng.uniform(-1, 1, (40, c.n_act)), rng.uniform(-1, 1, (40, c.n_act)), rng.random(40)
    so, sa = mirror(c)
    flip = lambda v, *i: v * np.where(np.isin(np.arange(v.shape[-1]), i), -1.0, 1.0)
    z2, trees2, hz2, d2 = flip(z, 1, 4, 7, 9), flip(trees, 1), flip(hz, 1, 3), flip(d, 1)          # y -> -y; roll and yaw change sign
    cmd = TaskCommand(c, m, 1.0)
    o = observe(c, m, z, goal, trees, hz, d, last, share, cmd.wish(z, goal, trees, hz))
    o2 = observe(c, m, z2, goal, trees2, hz2, d2, last * sa, share, cmd.wish(z2, goal, trees2, hz2))
    np.testing.assert_allclose(o2, o * so, atol=1e-9)
    u, u2 = cmd(z, goal, cmd.wish(z, goal, trees, hz), d, a)[0], cmd(z2, goal, cmd.wish(z2, goal, trees2, hz2), d2, a * sa)[0]
    np.testing.assert_allclose(u2, flip(u, 1, 3), atol=1e-9)


def test_the_policy_does_not_care_where_the_target_is(setup):
    m, rng, c = setup[0], np.random.default_rng(1), TaskConfig()
    z, goal, trees, hz, d = scene(rng)
    z[:, 6:10] = [1, 0, 0, 0]; phi = 2.1; R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    rot = lambda v, *i: np.concatenate([v[..., :i[0]], v[..., list(i)] @ R.T, v[..., i[1] + 1:]], -1)
    z2, goal2, trees2, hz2, d2 = rot(rot(z, 0, 1), 3, 4), rot(goal, 0, 1), rot(trees, 0, 1), rot(rot(hz, 0, 1), 2, 3), rot(d, 0, 1)
    cmd, last, share = TaskCommand(c, m, 1.0), np.zeros((40, 2)), np.ones(40)
    np.testing.assert_allclose(observe(c, m, z2, goal2, trees2, hz2, d2, last, share, cmd.wish(z2, goal2, trees2, hz2)),
                               observe(c, m, z, goal, trees, hz, d, last, share, cmd.wish(z, goal, trees, hz)), atol=1e-9)


def test_commanded_speed_never_exceeds_the_cruise_speed(setup):
    m, rng = setup[0], np.random.default_rng(2)
    z, goal, trees, hz, d = scene(rng, 200)
    for c in (TaskConfig(), PLAN):
        cmd = TaskCommand(c, m, 0.8)
        to = cmd(z, goal, cmd.wish(z, goal, trees, hz), d, rng.uniform(-1, 1, (200, 2)))[1]
        assert np.linalg.norm(to, axis=1).max() <= 1.0 + 1e-9


def test_export_and_reset(setup, tmp_path):
    m, actor, _ = setup
    rng, c = np.random.default_rng(3), TaskConfig(planner=True, steer_escapes=True)
    save(tmp_path, c, [(rng.normal(0, 0.2, (c.n_obs, 16)), np.zeros(16)), (rng.normal(0, 0.2, (16, 2)), np.zeros(2))], {"run": "test"})
    task, f = LearnedTask(m, tmp_path, 1.0), RescueFilter(m, actor, RescueConfig())
    z, goal, trees, hz, d = scene(rng, 6)
    first = [drive(task, f, z, goal, trees, d, hz, 0.04 * k)[0] for k in range(7)]
    held = task.a.copy(); assert np.abs(held).max() <= 1.0 and task.k == 7 and task.share.shape == (6,)
    task.reset(); f.reset()
    np.testing.assert_allclose(first, [drive(task, f, z, goal, trees, d, hz, 0.04 * k)[0] for k in range(7)])


def test_flight_runtime_flies_a_trained_policy(setup, tmp_path):
    from dsrl_rescue.deploy.runtime import RescueRuntime
    from dsrl_rescue.deploy.settings import RuntimeConfig
    m, rng, c = setup[0], np.random.default_rng(4), TaskConfig(steer_escapes=True)
    save(tmp_path, c, [(rng.normal(0, 0.2, (c.n_obs, 16)), np.zeros(16)), (rng.normal(0, 0.2, (16, 2)), np.zeros(2))], {"run": "test"})
    rt = RescueRuntime(RuntimeConfig(trees="3,0.2,0.3", hazards="4,2,4,-2,20,0.3", task_policy=str(tmp_path)))
    x = np.array([0, 0, 1.5, 0, 0, 0, 1, 0, 0, 0.0])
    assert rt.ready(x)[0] and rt.task.k == 0                               # the check before the hand-over leaves no trace
    out = [rt.act(x, 0.04 * k) for k in range(6)]
    assert rt.task.k == 6 and all(np.isfinite(o.u).all() for o in out) and rt.describe()["task_policy"]["run"] == "test"
    with pytest.raises(FileNotFoundError):
        RescueRuntime(RuntimeConfig(task_policy="no_such_policy"))
