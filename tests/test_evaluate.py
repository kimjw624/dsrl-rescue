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
    n = [ev.name(c) for part in ("main", "ablation", "limits", "pi", "tarot") for c in ev.cases(part)]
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


def test_policies_have_new_missions_and_their_own_results(tmp_path):
    """Seeds nobody trained, validated or tuned on; a policy that was trained again is flown again."""
    import shutil

    from dsrl_rescue import DATA
    shutil.copytree(DATA / "task_tarot650", tmp_path / "runs" / "s0" / "policy")
    P = ev.named(["task_tarot650", str(tmp_path / "runs/s0/policy")])
    assert list(P) == ["task_tarot650", "s0"]
    C = ev.cases("tarot", P)
    assert len({ev.name(c) for c in C}) == len(C) == 12 * 7
    first = {(c["scene"], c["vehicle"]): ev.first_seed(c) for c in C}
    assert len(set(first.values())) == 12 and min(first.values()) >= 100_000 and max(first.values()) + 1000 <= 500_000
    c = next(c for c in C if c.get("label") == "s0"); f = tmp_path / "x.json"
    f.write_text(json.dumps({"case": c, "settings": ev.settings(c)}))
    assert ev.flown(f, c)
    w = tmp_path / "runs/s0/policy/task_weights.npz"
    w.write_bytes(w.read_bytes() + b" ")
    assert not ev.flown(f, c)
    shutil.rmtree(tmp_path / "runs")                                          # tables can still be made on another computer
    assert ev.flown(f, c)


def test_section_on_the_trained_policy(tmp_path):
    """Made-up missions: the policy arrives 2 s earlier in all, but one mission it does not finish, one it hits a tree."""
    (tmp_path / "batches").mkdir()
    n, rng = ev.BATCH, np.random.default_rng(0)
    base = {k: [0.5] * n for k in ("tree", "hazard", "tilt", "path", "vmax", "share", "dlam_per_s", "drate_per_s", "lost_steps")}
    no = [False] * n
    t = 20 + rng.normal(size=n)
    for c in ev.cases("tarot"):
        if c["scene"] in ("cross", "pursue") and c["vehicle"] == "tarot" and c["arm"] in ("small_straight", "small_learned"):
            own = c["arm"] == "small_learned"
            goal, hit = [True] * n, list(no)
            if own and c["scene"] == "cross":
                goal[3] = goal[4] = False; hit[4] = True
            e = {**base, "goal": goal, "hit_tree": hit, "hit_hazard": no, "hit_floor": no, "in_cert": no, "t": (t - 2 * own).tolist(), "steps": [500] * n}
            (tmp_path / "batches" / f"{ev.name(c)}.json").write_text(json.dumps({"case": c, "seed": ev.first_seed(c), "settings": ev.settings(c), "per_episode": e}))
    text = ev.report(tmp_path)
    row = next(r for r in text.splitlines() if r.startswith("| **policy task_tarot650** | 50 |"))         # the pursuers are not in it
    d = np.where(np.isin(np.arange(n), (3, 4)), 45.0 - t, -2.0)
    assert f"| {d.mean():+.2f} ± {1.96 * d.std(ddof=1) / n ** 0.5:.2f} | 96.00 (" in row and row.endswith("| 1 / 0 / 0 | 0 |")
    assert "| trees, two pursuers | calm | 50 | 19" in text or "| trees, two pursuers | calm | 50 | 20" in text
    assert ev.figure(tmp_path).exists()


def test_small_setting_is_the_one_in_the_tarot_file():
    from pathlib import Path

    import yaml
    d = yaml.safe_load((Path(ev.__file__).parents[1] / "ros2/dsrl_rescue_bridge/config/tarot650.yaml").read_text())
    p = next(iter(d.values()))["ros__parameters"]
    assert json.loads(p["filter"]) == ev.SMALL and p["policy"] == ev.HOVER["tarot"] and p["delay"] == ev.VEHICLES["tarot"][1]
