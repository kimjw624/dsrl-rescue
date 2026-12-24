"""scripts/phase3.py: the replay against the closed form, and the score of known residuals."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase3 as p3  # noqa: E402
from dsrl_rescue import POLICY  # noqa: E402
from dsrl_rescue.config import RescueConfig  # noqa: E402
from dsrl_rescue.model import load_backup  # noqa: E402
from dsrl_rescue.tube import build_tube, hover_model  # noqa: E402

M = load_backup(POLICY)[0]


def channels(n=400, push=None, rate=None, pull=None, hat=None):
    z = np.zeros((n, 3)); return dict(s=np.arange(n) * M.dt, push=z if push is None else push, rate=z if rate is None else rate,
                                      pull=z if pull is None else pull, hat=z if hat is None else hat)


def test_no_residual_no_error():
    e, u = p3.replay(M, channels(), M.K, 0.10, 52, 2, (0, 0, 0))
    assert not e.any() and u == 0.0


def test_constant_push_the_observer_missed():
    """Before the feedback starts the error is the free fall of the push; afterwards it follows e = A e - B K e + dt w."""
    push = np.tile([0.3, 0, 0], (400, 1)); D, nd = 0.10, 5
    e, _ = p3.replay(M, channels(push=push), M.K, D, 52, 2, (0, 0, 0))
    A, B = hover_model(M); x = np.zeros(9); w = np.r_[np.zeros(3), 0.3, np.zeros(5)]; want = []
    for i in range(nd + 53):
        if i >= nd:
            want.append(abs(x[0]))
            if (i - nd) % 2 == 0: u = -M.K @ x
        x = A @ x + (B @ u if i >= nd else 0) + M.dt * w
    assert np.allclose(e[0, :, 0], want) and np.allclose(e, e[:1])


def test_push_known_to_the_observer_is_harmless_and_scores_are_ratios():
    push = np.tile([0.3, -0.1, 0.05], (400, 1))
    assert np.abs(p3.replay(M, channels(push=push, hat=push), M.K, 0.10, 52, 2, (0, 0, 0))[0]).max() < 1e-12
    T = build_tube(M, RescueConfig(delay=0.10)); e = np.stack([T.p, 2 * T.z, 0.5 * T.v], 1)[None]
    assert np.allclose(p3.scores(e, T), [[1.0, 2.0, 0.5]])
