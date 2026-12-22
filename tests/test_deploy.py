"""Everything between the filter and the vehicle: settings, frames, thrust map, worker process, whole missions."""
from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

import rehearse
from conftest import ROOT
from dsrl_rescue.deploy import frames as fr
from dsrl_rescue.deploy.flight import CSV_COLUMNS, Phase, RescueFlight
from dsrl_rescue.deploy.runtime import RescueRuntime, VirtualHazards, make_runtime
from dsrl_rescue.deploy.settings import FlightConfig, RuntimeConfig, build, coerce, merge, pin
from dsrl_rescue.deploy.stamp_guard import StampGuard
from dsrl_rescue.deploy.thrust import ThrustModel, fit_quadratic
from dsrl_rescue.deploy.vehicle_sim import FakeVehicle

CONFIGS = sorted(p.stem for p in rehearse.CONFIGS.glob("*.yaml"))


class Silent:
    info = warning = staticmethod(lambda msg: None)


@pytest.mark.parametrize("name", CONFIGS)
def test_every_yaml_is_valid(name):
    p = rehearse.settings(name, [])                                     # merge() refuses names that do not exist
    c = build(RuntimeConfig, p)
    c.filter_config(); c.layout(); VirtualHazards(c.hazards, c.filter_config()); build(FlightConfig, p)


@pytest.mark.parametrize("name", CONFIGS)
def test_mission_of_every_yaml(name, tmp_path):
    p = rehearse.settings(name, ["process:=false"])
    flight, truth = rehearse.fly(p, rehearse.vehicle(p, {}), out=str(tmp_path), quiet=True)
    assert flight.outcome.startswith("target reached") and truth["landed"] and truth["true_tree_gap"] > 0.0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["controller"]["min_hazard_gap_m"] > 0.0 and s["controller"]["modes"]["lost"] < 0.05
    assert abs(s["controller"]["rate_response"]["effective_delay_s"] - float(p["delay"])) < 0.03
    head = (tmp_path / "flight.csv").read_text().splitlines()
    assert head[0].split(",") == CSV_COLUMNS and all(line.count(",") == len(CSV_COLUMNS) - 1 for line in head)


def test_worker_process_sends_the_same_commands():
    cfg = RuntimeConfig(trees="2.0,0.1,0.3", target="4,0", hazards="3,2,3,-2,16,0.3")
    a, b = RescueRuntime(cfg, logger=Silent()), make_runtime(replace(cfg, process=True), logger=Silent())
    x = a.start_state.copy()
    try:
        assert b.ready(x)[0] and b.describe() == a.describe()
        for k in range(20):
            ua, ub = a.act(x, 0.04 * k), b.act(x, 0.04 * k)
            np.testing.assert_array_equal(ua.u, ub.u)
            x[3:5] = [0.02 * k, 0.0]; x[0] += 0.04 * x[3]
    finally:
        b.close()


@pytest.mark.parametrize("how", ["SIGKILL", "SIGSTOP"])
def test_a_dead_or_hanging_controller_ends_in_a_hover(how, tmp_path):
    import os, signal, time
    p = rehearse.settings("sitl_x500", ["process:=true", "hazards:=none", "settle_time:=1"])
    rt = make_runtime(build(RuntimeConfig, p), logger=Silent())
    flight = RescueFlight(rt, build(FlightConfig, {**p, "log_dir": str(tmp_path)}), logger=Silent())
    veh, k = FakeVehicle(rehearse.vehicle(p, {})), 0
    while flight.phase is not Phase.DONE and veh.t < 60:
        x, omega, a = veh.estimate()
        flight.update_status(armed=veh.armed, offboard=veh.offboard)
        k += flight.phase is Phase.POLICY
        if k == 10:
            os.kill(rt._proc.pid, getattr(signal, how)); time.sleep(0.05)
        try:
            cmd = flight.step(veh.t, x, omega_meas=omega, a_meas=a)
        except RuntimeError as e:                                       # what the node does with an exception
            cmd = flight.abort(veh.t, x, f"exception {e}")
            assert cmd.mode == "position"
        veh.apply(cmd); veh.advance(rt.dt)
    rt._proc.kill()
    assert "controller process is gone" in flight.outcome and flight.phase is Phase.DONE and veh.landed
    assert json.loads((tmp_path / "summary.json").read_text())["controller"]["steps"] == 9


def test_nothing_is_compiled_in_flight():
    """In a new process, because the other tests have compiled everything here. A compilation takes seconds on a Pi."""
    code = """if True:
        import numpy as np
        from dsrl_rescue import fast, kernel
        from dsrl_rescue.deploy.runtime import RescueRuntime
        from dsrl_rescue.deploy.settings import RuntimeConfig
        # an alley between three trees, with a moving obstacle coming in: certified, then tracked, then lost
        rt = RescueRuntime(RuntimeConfig(target='9,0', trees='0,1.5,0.3;0,-1.5,0.3;-1.6,0,0.3', hazard_tracker=True))
        compiled = lambda: {k: len(f.signatures) for mod in (fast, kernel) for k, f in vars(mod).items() if hasattr(f, 'signatures')}
        before, modes, x = compiled(), set(), rt.start_state.copy()
        for k in range(100):
            rt.set_hazards([[4.5 - 0.036 * k, 0.0, -0.9, 0.0, 0.3]])
            out = rt.act(x, 0.04 * k); modes.add(out.info['mode'])
            for _ in range(rt.rc.hold):
                x = fast.advance(rt.m, x[None], out.u[None], np.zeros((1, 3)), rt.m.dt)[0]
        assert len(modes) == 3, modes
        assert compiled() == before, {k: v for k, v in compiled().items() if v != before[k]}"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-1500:]


def test_worker_reports_a_wrong_setting():
    with pytest.raises(RuntimeError, match="no learned hover policy"):
        make_runtime(RuntimeConfig(policy="nothing", process=True), logger=Silent())


def test_tracker_input():
    rt = RescueRuntime(RuntimeConfig(hazard_tracker=True, target="6,0"), logger=Silent())
    x = rt.start_state
    assert not rt.ready(x)[0], "must not hand over before the tracker has spoken"
    rt.set_hazards(np.zeros((0, 5)))
    assert rt.ready(x)[0]
    rt.set_hazards([[3.0, 0.0, -0.5, 0.0, 0.3]], age=1.0)               # a second old: moved ahead and grown
    h = rt._hazards(0.0)[0]
    assert h[0] == pytest.approx(3.0 - 0.5 * 0.95, abs=0.02) and h[4] > 0.6
    rt.set_hazards([[i + 1.0, 0, 0, 0, 0.3] for i in range(6)])
    assert rt._hazards(0.0)[:, 5].sum() == 4 and rt._hazards(0.0)[:, 0].max() == 4.0, "keeps the nearest"


def test_virtual_hazards_respect_the_assumed_bounds():
    c = RuntimeConfig().filter_config()
    v = VirtualHazards("4,2.5,4,-2.5,16.5,0.3", c)
    t = np.arange(0, 20, 0.01); p = np.array([v.at(s)[0] for s in t])
    assert np.abs(np.gradient(p[:, 1], t) - p[:, 3]).max() < 5e-3 and np.abs(p[:, 3]).max() <= c.v_c
    with pytest.raises(ValueError):
        VirtualHazards("4,2.5,4,-2.5,5,0.3", c)


@pytest.mark.parametrize("event", ["pilot", "nan", "contact", "tilt"])
def test_aborts(event):
    p = rehearse.settings("sitl_x500", ["process:=false", "hazards:=none", "settle_time:=1"])
    rt = make_runtime(build(RuntimeConfig, p), logger=Silent())
    flight, veh, k = RescueFlight(rt, build(FlightConfig, p), logger=Silent()), FakeVehicle(rehearse.vehicle(p, {})), 0
    phases, tilts = [], []
    while flight.phase is not Phase.DONE and veh.t < 60:
        x, omega, a = veh.estimate()
        if flight.phase is Phase.POLICY:
            k += 1
            if k > 20:
                if event == "pilot":
                    veh.offboard, veh.nav = False, "hold"
                elif event == "nan":
                    x[3] = np.nan
                elif event == "contact":
                    rt.m.r_drone = 3.0                                   # as if a tree stood here
                elif event == "tilt":
                    x[6:10] = [np.cos(0.4), np.sin(0.4), 0, 0]
        flight.update_status(armed=veh.armed, offboard=veh.offboard)
        cmd = flight.step(veh.t, x, omega_meas=omega, a_meas=a)
        if flight.phase is not Phase.POLICY and k > 20:
            assert cmd.mode == "position", "no rate command may stand after an abort"
            if flight.phase is Phase.HOLD and veh._mode == "rates":       # PX4 still follows the rates: they must level it
                tilts.append(np.degrees(2 * np.arcsin(np.hypot(*veh.q[1:3]))))
            assert event != "pilot" or not cmd.requests, "the pilot has the vehicle: request nothing"
        phases.append(flight.phase)
        veh.apply(cmd); veh.advance(rt.dt)
    assert flight.outcome.startswith("aborted")
    assert (Phase.HOLD in phases) == (event != "pilot")
    assert max(tilts, default=0.0) < 15.0


def test_gives_up_when_it_cannot_climb():
    p = rehearse.settings("sitl_x500", ["process:=false", "hazards:=none", "start_timeout:=5"])
    from dataclasses import replace as change
    flight, truth = rehearse.fly(p, change(rehearse.vehicle(p, {}), thrust_scale=0.3), quiet=True, max_time=40.0)
    assert "aborted before the hand-over" in flight.outcome and flight.phase is Phase.DONE


def test_frames():
    fr.self_check()
    x = fr.odometry_to_state(np.array([1.0, 2.0, -3.0]), np.zeros(3), np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)]))
    np.testing.assert_allclose(x[:3], [2.0, 1.0, 3.0])                   # north 1, east 2, up 3
    np.testing.assert_allclose(np.abs(x[6:]), [1, 0, 0, 0], atol=1e-9)   # facing east = yaw 0


def test_thrust_map():
    for t in (ThrustModel("linear", hover_thrust=0.7), ThrustModel("quadratic", k2=14.6, k1=0.8, k0=1.5)):
        for a in (5.0, 9.81, 12.0):
            assert t.accel_from_thrust(t.thrust_from_accel(a)[0]) == pytest.approx(a, abs=1e-6)
        assert t.thrust_from_accel(99.0) == (1.0, True)
    f = fit_quadratic([0.4, 0.6, 0.8, 0.9], [14.6 * v ** 2 + 0.8 * v + 1.5 for v in (0.4, 0.6, 0.8, 0.9)])
    assert (f.k2, f.k1, f.k0) == pytest.approx((14.6, 0.8, 1.5))


@pytest.mark.parametrize("leap", [6.0, 0.36, -0.3, -1.79e9])
def test_stamp_guard_absorbs_jumps(leap):
    g, out = StampGuard(), []
    for k in range(600):                                       # 100 messages a second, one second in the other time base
        raw = 1_800_000_000_000_000 + 10_000 * k + (int(leap * 1e6) if 100 <= k < 200 else 0)
        out.append(g(raw, 0.01 * k + 0.004 * np.sin(k))[0])
    assert np.diff(out).min() >= 0 and np.diff(out).max() < 30_000 and len(g.jumps) == 2


@pytest.mark.parametrize("rate", [0.3, 1.0, 3.0])              # slow and fast simulations
def test_stamp_guard_does_not_take_a_stall_for_a_jump(rate):
    g, out = StampGuard(), []
    for k in range(600):                                       # 0.4 s of messages arrive late and all at once
        wall = 0.01 * (240 if 200 <= k < 240 else k)
        out.append(g(10_000_000 + int(rate * 10_000 * k), wall)[0])
    assert not g.jumps and out == [10_000_000 + int(rate * 10_000 * k) for k in range(600)]


def test_settings_from_text():
    p = merge({"cruise": 1, "trees": "1,2,0.3", "process": True}, {"cruise": "2.5", "trees": "none", "process": "false", "worker_cpu": "3"})
    assert p == {"cruise": 2.5, "trees": "", "process": False, "worker_cpu": 3} and type(merge({"cruise": 1}, {})["cruise"]) is float
    with pytest.raises(ValueError, match="cruse"):
        merge({}, {"cruse": "2"})
    assert coerce("true", False, "a") is True and coerce("3", 1, "a") == 3 and coerce("0.5", 1.0, "a") == 0.5
    for bad in (("maybe", False), ("1.5", 1), ("x", 1.0)):
        with pytest.raises(ValueError):
            coerce(*bad, "a")
    with pytest.raises(ValueError):
        RuntimeConfig(filter='{"delay": 0.1}').filter_config()
    assert "NOT pinned" in pin(999)
