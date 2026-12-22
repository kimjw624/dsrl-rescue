#!/usr/bin/env python3
"""Draw a flight (SITL, vehicle or rehearsal): path, certificate, clearances, commands.

  python3 scripts/plot_flight.py ~/dsrl_rescue_flights/20261222_210000-first
  python3 scripts/plot_flight.py --latest ~/dsrl_rescue_flights

Writes flight.png into the flight's folder and prints its summary.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"fresh": "#2a78d6", "committed": "#eda100", "lost": "#d03b3b"}
WORDS = {"fresh": "new certificate", "committed": "stored plan", "lost": "lost"}
INK, MUTED = "#222222", "#8a8984"


def load(folder: Path) -> tuple[dict, dict]:
    R = [r for r in csv.DictReader(open(folder / "flight.csv")) if r["phase"] == "POLICY" and r["t_policy"]]
    if not R:
        raise SystemExit(f"{folder}: the controller never flew (see summary.json)")
    num = lambda v: float(v) if v not in ("", None) else np.nan
    d = {k: np.array([num(r[k]) for r in R]) for k in R[0] if k not in ("phase", "mode", "end")}
    d["mode"] = np.array([r["mode"] for r in R])
    s = folder / "summary.json"
    return d, json.loads(s.read_text()) if s.exists() else {}


def shade(ax, t, mode) -> None:
    for name in ("committed", "lost"):
        for i in np.flatnonzero(mode == name):
            ax.axvspan(t[i], t[min(i + 1, len(t) - 1)], color=COLORS[name], alpha=0.35, lw=0)


def draw(folder: Path) -> Path:
    d, s = load(folder)
    t, setup = d["t_policy"], s.get("setup", {})
    trees, target, rd = np.array(setup.get("trees_xyr", [])).reshape(-1, 3), setup.get("target", [np.nan] * 3), setup.get("drone_radius", 0.35)
    fig = plt.figure(figsize=(12, 8.2), layout="constrained")
    g = fig.add_gridspec(5, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(g[:, 0])
    for x, y, r in trees:
        ax.add_patch(plt.Circle((x, y), r, color="#7fa37f"))
        ax.add_patch(plt.Circle((x, y), r + rd, fill=False, color="#7fa37f", lw=1, ls="--"))
    for i in range(4):
        x, y, r = d[f"hz{i}_x"], d[f"hz{i}_y"], d[f"hz{i}_r"]
        if np.isfinite(x).any():
            ax.plot(x, y, color="#d03b3b", lw=1, alpha=0.6)
            for k in range(0, len(t), max(int(2.0 / max(np.median(np.diff(t)), 1e-3)), 1)):
                if np.isfinite(x[k]):
                    ax.add_patch(plt.Circle((x[k], y[k]), r[k], color="#d03b3b", alpha=0.15, lw=0))
                    ax.annotate(f"{t[k]:.0f} s", (x[k] + r[k], y[k]), fontsize=7, color="#d03b3b", va="center")
    for name, c in COLORS.items():
        i = d["mode"] == name
        if i.any():
            ax.plot(d["px"][i], d["py"][i], ".", ms=4, color=c, label=f"{WORDS[name]} ({100 * i.mean():.0f} %)")
    for k in range(0, len(t), max(int(2.0 / max(np.median(np.diff(t)), 1e-3)), 1)):
        ax.annotate(f"{t[k]:.0f} s", (d["px"][k], d["py"][k]), textcoords="offset points", xytext=(4, 5), fontsize=7, color=INK)
    ax.plot(*target[:2], "*", ms=14, color="#1b8a4b", label="target")
    ax.set(xlabel="x, east [m]", ylabel="y, north [m]", aspect="equal", title="Path; dashed: tree + drone radius")
    ax.legend(fontsize=8, loc="best", frameon=False)
    sp = np.hypot(d["vx"], d["vy"])
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (d["qx"] ** 2 + d["qy"] ** 2), -1, 1)))
    near = lambda v: np.where(v < 50, v, np.nan)
    panels = [("clearance [m]", [("tree", near(d["tree_gap"]), "#4d8a4d"), ("moving obstacle", near(d["hazard_gap"]), "#d03b3b")]),
              ("speed [m/s], height [m]", [("speed", sp, "#2a78d6"), ("height", d["pz"], MUTED)]),
              ("task share", [("lambda", d["lam"], "#2a78d6")]),
              ("tilt [deg]", [("tilt", tilt, "#2a78d6")]),
              ("roll, pitch rate [rad/s]", [("roll", d["wx"], "#2a78d6"), ("pitch", d["wy"], "#eb6834")])]
    first = None
    for row, (label, lines) in enumerate(panels):
        a = fig.add_subplot(g[row, 1], sharex=first)
        first = first or a
        shade(a, t, d["mode"])
        for name, v, c in lines:
            a.plot(t, v, color=c, lw=1.2, label=name)
        if row == 0:
            a.axhline(0, color="#d03b3b", lw=0.8, ls=":")
        a.set_ylabel(label, fontsize=8); a.tick_params(labelsize=7, labelbottom=row == len(panels) - 1)
        if len(lines) > 1:
            a.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
    a.set_xlabel("time since the hand-over [s]", fontsize=8)
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{folder.name}: {s.get('outcome', '?')}", fontsize=10, x=0.01, ha="left")
    out = folder / "flight.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    c = s.get("controller", {})
    print(f"{folder.name}: {s.get('outcome', '?')}")
    if c.get("steps"):
        gap = lambda v: f"{v:+.2f} m" if v < 100.0 else "none there"
        print(f"  {c['steps']} of {c['expected_steps']} steps; closest tree: {gap(c['min_tree_gap_m'])}, moving obstacle: "
              f"{gap(c['min_hazard_gap_m'])}; lost {100 * c['modes']['lost']:.0f} %; tilt up to {c['max_tilt_deg']:.0f} deg")
        if c.get("rate_response"):
            print(f"  body-rate response {c['rate_response']['effective_delay_s']:.3f} s (setting: {s['setup']['filter']['delay']:.3f} s)")
    print(f"  {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flights", nargs="*", type=Path)
    ap.add_argument("--latest", type=Path, help="the newest flight in this folder")
    args = ap.parse_args()
    if args.latest:
        args.flights.append(max((p.parent for p in args.latest.expanduser().glob("*/flight.csv")), key=lambda p: p.stat().st_mtime))
    if not args.flights:
        ap.error("give a flight folder, or --latest with the folder that holds them")
    for f in args.flights:
        draw(f.expanduser())
