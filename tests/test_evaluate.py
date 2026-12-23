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


def test_batches_with_other_settings_are_flown_again(tmp_path):
    c = {arm: next(c for c in ev.cases("main") if c["arm"] == arm) for arm in ("full", "switch")}
    f = tmp_path / "x.json"
    assert not ev.flown(f, c["full"])
    f.write_text(json.dumps({"case": c["full"], "settings": ev.settings(c["full"])}))
    assert ev.flown(f, c["full"])
    f.write_text(json.dumps({"case": c["full"], "settings": {**ev.settings(c["full"]), "rise": 0.5}}))
    assert not ev.flown(f, c["full"])
    f.write_text(json.dumps({"case": c["full"]}))                             # from before the tuning
    assert not ev.flown(f, c["full"]) and ev.flown(f, c["switch"])


def test_small_setting_is_the_one_in_the_tarot_file():
    from pathlib import Path

    import yaml
    d = yaml.safe_load((Path(ev.__file__).parents[1] / "ros2/dsrl_rescue_bridge/config/tarot650.yaml").read_text())
    text = next(p["ros__parameters"]["filter"] for p in d.values())
    assert json.loads(text) == ev.SMALL
