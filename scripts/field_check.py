#!/usr/bin/env python3
"""Check PX4 logs on site: is the vehicle healthy, and what did the flights add to the campaign?

  python3 scripts/field_check.py flight.ulg                  # one flight, right after landing
  python3 scripts/field_check.py ~/logs/2027-01-09/*.ulg     # a whole day, with campaign totals

Per flight: GO (PASS or WARN) or STOP (FAIL), hover thrust for the YAML, and what the flight covered.
At the end: totals over the flights that passed, against the targets, and what is still missing.

The limits come from the 39 logs of this Tarot 650 (2026-10-02 to 11-21): they separate the flights with
badly fitted propellers (11-20) from the others. They are not an airworthiness test. Exit code 1 if any flight FAILs.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from pyulog import ULog

#        value                        warn   fail   text
LIMITS = {
    "full":   (0.05, 0.15, "a motor at more than 95 % (share of air time)"),
    "yaw":    (0.10, 0.14, "mean yaw torque needed to hold heading"),
    "spread": (0.25, None, "difference between the busiest and the idlest motor"),
    "rate":   (15.0, 25.0, "worst rate-tracking error, rms [deg/s]"),
    "clip":   (None, 0, "accelerometer clipping events"),
}
TOPICS = ("actuator_motors", "vehicle_status", "vehicle_land_detected", "vehicle_local_position", "vehicle_attitude",
          "vehicle_angular_velocity", "vehicle_rates_setpoint", "vehicle_thrust_setpoint", "vehicle_torque_setpoint",
          "vehicle_gps_position", "battery_status")
TARGETS = {  # over all flights that pass
    "flights": (5, "flights of 20 s or more"),
    "hover_N": (30, "s of hover, nose north"), "hover_E": (30, "s of hover, nose east"),
    "hover_S": (30, "s of hover, nose south"), "hover_W": (30, "s of hover, nose west"),
    "cruise": (60, "s at 0.75 to 1.5 m/s"), "fast": (30, "s at 1.5 to 2.5 m/s"),
    "roll": (15, "sharp roll inputs"), "pitch": (15, "sharp pitch inputs"),
    "offboard": (90, "s in offboard mode, airborne"),
    "full_batt": (20, "s of hover above 23.5 V"), "low_batt": (20, "s of hover below 22.0 V"),
}


def check(path: str) -> dict:
    u = ULog(path)

    def get(name):
        for q in u.data_list:
            if q.name == name and q.multi_id == 0:
                return q.data
        return None

    res = dict(path=path, fail=[], warn=[], skip=[], info={}, cover={})
    # ---- settings
    p = u.initial_parameters                                        # read on every log, a props-off one too
    res["info"]["height_ref"] = {0: "baro", 1: "GPS", 2: "range", 3: "vision"}.get(p.get("EKF2_HGT_REF"), "?")
    if p.get("COM_RC_OVERRIDE") != 3:
        res["warn"].append(f"COM_RC_OVERRIDE is {p.get('COM_RC_OVERRIDE')}: the sticks do not take over in offboard mode")
    if p.get("RC_MAP_KILL_SW", 0) == 0:
        res["warn"].append("no kill switch is mapped (RC_MAP_KILL_SW is 0)")
    radius, ceiling = p.get("GF_MAX_HOR_DIST", 0), p.get("GF_MAX_VER_DIST", 0)
    if radius == 0:
        res["warn"].append("no geofence radius (GF_MAX_HOR_DIST is 0)")
    elif radius < 12:
        res["warn"].append(f"geofence radius {radius:.0f} m is too tight for the 8 m mission (use 15)")
    if p.get("NAV_RCL_ACT") == 2 and 0 < ceiling < p.get("RTL_RETURN_ALT", 0):
        res["warn"].append("radio loss starts Return, which may climb above the geofence height (NAV_RCL_ACT 3 lands)")
    if int(p.get("SDLOG_PROFILE", 1)) & 27 != 27:
        res["warn"].append(f"SDLOG_PROFILE is {p.get('SDLOG_PROFILE')}, the campaign uses 27")

    missing = [n for n in TOPICS if get(n) is None]
    if missing:
        armed = get("vehicle_status") is not None and np.any(get("vehicle_status")["arming_state"] == 2)
        real = armed and u.last_timestamp - u.start_timestamp > 10e6       # not a switch-on of a few seconds
        res["fail" if real else "skip"].append("not logged: " + ", ".join(missing))
        return res

    am, st, ld = get("actuator_motors"), get("vehicle_status"), get("vehicle_land_detected")
    lp, att = get("vehicle_local_position"), get("vehicle_attitude")
    sec = lambda d: d["timestamp"].astype(float) / 1e6
    held = lambda d, key, t: d[key][np.clip(np.searchsorted(sec(d), t, side="right") - 1, 0, None)]
    lin = lambda d, key, t: np.interp(t, sec(d), d[key])

    dt = 0.02
    g = np.arange(sec(lp)[0], sec(lp)[-1], dt)
    air = (held(st, "arming_state", g) == 2) & (held(ld, "landed", g) == 0)
    air_s = float(air.sum() * dt)
    res["info"]["air_s"] = air_s
    if air_s < 3:
        res["skip"].append("did not fly")
        return res
    short = air_s < 15
    if short:
        res["warn"].append("under 15 s in the air: too short to judge handling")

    def limit(key, value):
        warn, fail, text = LIMITS[key]
        line = f"{text}: {value:.2f}" if value < 2 else f"{text}: {value:.0f}"
        if fail is not None and value > fail:
            res["fail"].append(line)
        elif warn is not None and value > warn:
            res["warn"].append(line)

    motors = np.nan_to_num(np.stack([lin(am, f"control[{i}]", g) for i in range(4)], 1))[air]
    median = np.median(motors, 0)
    limit("full", float((motors.max(1) > 0.95).mean()))
    rs, av = get("vehicle_rates_setpoint"), get("vehicle_angular_velocity")
    rate = float(max(np.degrees(np.sqrt(np.mean((lin(av, f"xyz[{i}]", g) - lin(rs, n, g))[air] ** 2)))
                     for i, n in enumerate(("roll", "pitch", "yaw"))))
    if not short:                                   # take-off dominates a short hop
        limit("spread", float(median.max() - median.min()))
        limit("yaw", float(abs(lin(get("vehicle_torque_setpoint"), "xyz[2]", g)[air].mean())))
        limit("rate", rate)
    elif rate > 60:                                 # no take-off does this
        res["fail"].append(f"lost control: rate-tracking error {rate:.0f} deg/s")
    imu = get("vehicle_imu_status")
    if imu is not None:
        k = np.interp(sec(imu), g, air.astype(float)) > 0.5
        if k.sum() > 1:
            limit("clip", float(sum(int(imu[f"accel_clipping[{i}]"][k][-1]) - int(imu[f"accel_clipping[{i}]"][k][0])
                                    for i in range(3))))

    # ---- state estimate
    in_air = (sec(lp) >= g[air][0] + 2) & (sec(lp) <= g[air][-1] - 2)
    for key, name in (("xy_reset_counter", "position"), ("z_reset_counter", "height")):
        if key in lp and np.any(np.diff(lp[key][in_air].astype(int)) != 0):
            res["fail"].append(f"the estimator reset its {name} in flight")
    gps = get("vehicle_gps_position")
    sats, eph = float(np.median(gps["satellites_used"])), float(np.median(gps["eph"]))
    if sats < 15 or eph > 1.0:
        res["warn"].append(f"weak GPS: {sats:.0f} satellites, eph {eph:.2f} m")
    lost = sum(d.duration for d in u.dropouts) / 1000.0
    if lost > 0.5:
        res["warn"].append(f"the logger lost {lost:.1f} s (slow SD card?)")

    bat = get("battery_status")
    volt = lin(bat, "voltage_v", g)
    if volt[air].min() < 21.0:
        res["warn"].append(f"battery fell to {volt[air].min():.1f} V (under 3.5 V per cell)")
    for _, level, text in u.logged_messages and [(m.timestamp, m.log_level_str(), m.message) for m in u.logged_messages]:
        if "magnetic interference" in text and "compass: magnetic interference reported" not in res["warn"]:
            res["warn"].append("compass: magnetic interference reported")
        if "Low battery" in text and "PX4 reported low battery" not in res["warn"]:
            res["warn"].append("PX4 reported low battery")

    # ---- coverage
    v = np.stack([lin(lp, k, g) for k in ("vx", "vy", "vz")], 1)
    speed = np.hypot(v[:, 0], v[:, 1])
    hover = air & (speed < 0.3) & (np.abs(v[:, 2]) < 0.2)
    q = np.stack([lin(att, f"q[{i}]", g) for i in range(4)], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    yaw = np.degrees(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
    quadrant = (np.floor((yaw + 45) / 90).astype(int)) % 4
    thr = -lin(get("vehicle_thrust_setpoint"), "xyz[2]", g)
    res["info"]["hover_thrust"] = float(np.median(thr[hover])) if hover.sum() * dt >= 5 else None

    def bursts(key):
        i = np.flatnonzero(air & (np.abs(lin(rs, key, g)) > 0.5))
        return 0 if len(i) == 0 else 1 + int((np.diff(i) > 1.0 / dt).sum())

    c = res["cover"]
    c["flights"] = 1 if air_s >= 20 else 0
    for n, name in enumerate("NESW"):
        c[f"hover_{name}"] = float((hover & (quadrant == n)).sum() * dt)
    c["cruise"] = float((air & (speed >= 0.75) & (speed < 1.5)).sum() * dt)
    c["fast"] = float((air & (speed >= 1.5) & (speed < 2.5)).sum() * dt)
    c["roll"], c["pitch"] = bursts("roll"), bursts("pitch")
    c["offboard"] = float((air & (held(st, "nav_state", g) == 14)).sum() * dt)
    c["full_batt"] = float((hover & (volt > 23.5)).sum() * dt)
    c["low_batt"] = float((hover & (volt < 22.0)).sum() * dt)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args(argv)
    total = {k: 0.0 for k in TARGETS}
    used = failed = 0
    for path in a.logs:
        try:
            r = check(path)
        except Exception as exc:                                    # a broken log must not hide the others
            r = dict(path=path, fail=[f"could not be read: {exc}"], warn=[], skip=[], info={}, cover={})
        state = "FAIL" if r["fail"] else "SKIP" if r["skip"] else "WARN" if r["warn"] else "PASS"
        i, c = r["info"], r["cover"]
        head = f"{state}  {path}"
        if "air_s" in i:
            head += f"  ({i['air_s']:.0f} s in the air"
            if "height_ref" in i:
                head += f", height from {i['height_ref']}"
            if i.get("hover_thrust"):
                head += f", hover_thrust {i['hover_thrust']:.3f}"
            head += ")"
        print(head)
        for line in r["fail"]:
            print(f"      FAIL  {line}")
        for line in r["warn"]:
            print(f"      warn  {line}")
        for line in r["skip"]:
            print(f"      skip  {line}")
        if c:
            print("      covered: " + ", ".join(f"{TARGETS[k][1]} {c[k]:.0f}" for k in TARGETS if k != "flights" and c[k] >= 1))
        if r["fail"]:
            failed += 1
        elif c:
            used += 1
            for k, val in c.items():
                total[k] += val
    print(f"\nTotals over the {used} flights without a FAIL:")
    for k, (want, text) in TARGETS.items():
        print(f"  {'done   ' if total[k] >= want else 'MISSING'}  {total[k]:5.0f} of {want:<3d} {text}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
