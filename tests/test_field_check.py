"""field_check.py on made-up logs: what passes, what fails, what counts as covered."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import field_check as fc  # noqa: E402


def fake_log(motor=0.6, reset=False, rate_err=0.0, seconds=60.0, profile=27, kill=7, fence=15.0, rc_loss=3):
    t = (np.arange(0, seconds, 0.02) * 1e6).astype(np.int64)
    n = len(t); zero = np.zeros(n); one = np.ones(n)
    topics = {
        "actuator_motors": {f"control[{i}]": motor * one for i in range(4)},
        "vehicle_status": {"arming_state": 2 * one, "nav_state": 2 * one},
        "vehicle_land_detected": {"landed": zero},
        "vehicle_local_position": {"vx": zero, "vy": zero, "vz": zero, "z_reset_counter": zero,
                                   "xy_reset_counter": (np.arange(n) > n // 2).astype(int) if reset else zero},
        "vehicle_attitude": {"q[0]": one, "q[1]": zero, "q[2]": zero, "q[3]": zero},           # nose north
        "vehicle_angular_velocity": {"xyz[0]": np.radians(rate_err) * one, "xyz[1]": zero, "xyz[2]": zero},
        "vehicle_rates_setpoint": {"roll": zero, "pitch": zero, "yaw": zero},
        "vehicle_thrust_setpoint": {"xyz[2]": -0.72 * one},
        "vehicle_torque_setpoint": {"xyz[2]": zero},
        "vehicle_gps_position": {"satellites_used": 24 * one, "eph": 0.3 * one},
        "battery_status": {"voltage_v": 24.0 * one},
    }
    data = [SimpleNamespace(name=k, multi_id=0, data={"timestamp": t, **v}) for k, v in topics.items()]
    return SimpleNamespace(data_list=data, dropouts=[], logged_messages=[], start_timestamp=0, last_timestamp=int(t[-1]),
                           initial_parameters={"EKF2_HGT_REF": 0, "COM_RC_OVERRIDE": 3, "SDLOG_PROFILE": profile,
                                               "RC_MAP_KILL_SW": kill, "GF_MAX_HOR_DIST": fence, "GF_MAX_VER_DIST": 5.0,
                                               "NAV_RCL_ACT": rc_loss, "RTL_RETURN_ALT": 30.0})


def run(monkeypatch, **kw):
    monkeypatch.setattr(fc, "ULog", lambda path: fake_log(**kw))
    return fc.check("x.ulg")


def test_healthy_hover_passes_and_is_counted(monkeypatch):
    r = run(monkeypatch)
    assert not r["fail"] and not r["warn"]
    assert abs(r["info"]["hover_thrust"] - 0.72) < 1e-9 and r["info"]["height_ref"] == "baro"
    assert r["cover"]["hover_N"] > 55 and r["cover"]["hover_E"] == 0 and r["cover"]["full_batt"] > 55


def test_saturated_motors_fail(monkeypatch):
    assert any("95 %" in line for line in run(monkeypatch, motor=0.99)["fail"])


def test_estimator_reset_fails(monkeypatch):
    assert any("reset its position" in line for line in run(monkeypatch, reset=True)["fail"])


def test_rate_tracking_limits(monkeypatch):
    assert run(monkeypatch, rate_err=18.0)["warn"]
    assert run(monkeypatch, rate_err=30.0)["fail"]
    assert not run(monkeypatch, rate_err=30.0, seconds=8.0)["fail"]     # a short hop is not judged on it
    assert run(monkeypatch, rate_err=90.0, seconds=8.0)["fail"]         # unless control was plainly lost


def test_missing_campaign_logging_is_reported(monkeypatch):
    assert any("SDLOG_PROFILE" in line for line in run(monkeypatch, profile=1)["warn"])


def test_unsafe_settings_are_reported(monkeypatch):
    text = " ".join(run(monkeypatch, kill=0, fence=8.0, rc_loss=2)["warn"])
    assert "kill switch" in text and "too tight" in text and "Return" in text


def test_settings_are_checked_on_a_ground_log_too(monkeypatch):
    r = run(monkeypatch, seconds=2.0, kill=0)
    assert r["skip"] and any("kill switch" in line for line in r["warn"])
