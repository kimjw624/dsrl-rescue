import json

import numpy as np

import evaluate as ev


def test_statistics():
    lo, hi = ev.interval(0, 500)
    assert lo == 0.0 and abs(hi - 0.00735) < 1e-4 and abs(ev.upper(0, 3000) - 0.000998) < 1e-5
    a, b = np.zeros(100, bool), np.zeros(100, bool)
    a[:12] = True; b[10:13] = True                                    # 10 missions only a fails, 1 only b fails
    assert abs(ev.mcnemar(a, b) - 2 * (1 + 11) / 2 ** 11) < 1e-12


def test_case_names_are_unique():
    n = [ev.name(c) for part in ("main", "ablation", "limits", "pi") for c in ev.cases(part)]
    assert len(set(n)) == len(n) and all(c["arm"] in ev.ARMS and c["scene"] in ev.SCENES for c in ev.cases("main"))


def test_unfiltered_batch_and_report(tmp_path):
    """The straight flight hits things (else the scenes would prove nothing), and the report can be written from it."""
    (tmp_path / "batches").mkdir()
    c = next(c for c in ev.cases("main") if c["arm"] == "none" and c["scene"] == "cross" and c["cruise"] == 2.0)
    f = tmp_path / "batches" / "x.json"
    ev.batch((c, 1000, str(f)))
    e = json.loads(f.read_text())["per_episode"]
    assert np.mean(e["hit_tree"]) + np.mean(e["hit_hazard"]) > 0.5 and not any(e["in_cert"])
    hit = np.array(e["hit_tree"]) | np.array(e["hit_hazard"])
    assert np.all(np.abs(np.array(e["t"]) - np.array(e["steps"]) * ev.STEP)[hit] <= ev.STEP)      # the time of the contact
    assert "no filter" in ev.report(tmp_path) and len((tmp_path / "missions.csv").read_text().splitlines()) == ev.BATCH + 1
