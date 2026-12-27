#!/usr/bin/env bash
# Is the flight computer fast enough? One command on the Raspberry Pi, about 8 minutes, no vehicle and no PX4:
#
#   scripts/pi_bench.sh                 (after install/setup.sh; WS=~/ros2_px4_ws if your workspace is elsewhere)
#
# 1. scripts/timing.py: the controller alone, for several filter settings and for that of tarot650.yaml
# 2. the whole chain with tarot650.yaml: the ROS node flies a stand-in PX4 in real time, once with the straight controller
#    and twice with the learned policy
# It says PASS or FAIL for each and packs everything into ~/dsrl_pi_bench_<time>.tar.gz.
# Safety: it refuses to start while a DDS agent or PX4 runs, and uses its own ROS domain, so no command can reach a vehicle.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); WS=${WS:-$HOME/ros2_px4_ws}; CONFIG=${CONFIG:-tarot650}
if pgrep -x MicroXRCEAgent > /dev/null || pgrep -x px4 > /dev/null; then
  echo "A DDS agent or PX4 is running here. Stop it first (px4ctl down, or: pkill MicroXRCEAgent; pkill px4). It costs time, and a vehicle could be behind it."; exit 1
fi
if ! ros2 pkg prefix dsrl_rescue_bridge > /dev/null 2>&1; then
  [ -f "$WS/install/setup.bash" ] || { echo "no $WS/install/setup.bash: run install/setup.sh --ws $WS --px4 1.17 first, or set WS"; exit 1; }
  set +u; . "$WS/install/setup.bash"; set -u
  ros2 pkg prefix dsrl_rescue_bridge > /dev/null 2>&1 || { echo "dsrl_rescue_bridge is not in $WS: run install/setup.sh --ws $WS --px4 1.17"; exit 1; }
fi
export ROS_DOMAIN_ID=${BENCH_DOMAIN:-77} ROS_LOCALHOST_ONLY=1
NAME=dsrl_pi_bench_$(date +%m%d_%H%M); OUT=$HOME/$NAME; mkdir -p "$OUT"
state() {
  echo "$1: $(awk '{printf "%.0f C", $1 / 1000}' /sys/class/thermal/thermal_zone0/temp 2> /dev/null || echo '? C')," \
       "$(awk '{printf "%.0f MHz", $1 / 1000}' /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2> /dev/null || echo '? MHz')," \
       "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2> /dev/null || echo '?')," \
       "$(vcgencmd get_throttled 2> /dev/null || echo 'throttled=?'), load $(cut -d' ' -f1 /proc/loadavg)"
}
{ cat /proc/device-tree/model 2> /dev/null | tr -d '\0'; echo " $(uname -m) $(uname -r)"; state start; } | tee "$OUT/computer.txt"

CPU=3; [ "$(nproc)" -gt 3 ] || CPU=-1
FILTER=$(python3 - "$ROOT/ros2/dsrl_rescue_bridge/config/$CONFIG.yaml" <<'P'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
print(next(iter(d.values()))["ros__parameters"].get("filter", "") or "{}")
P
)
echo; echo "== 1. the controller alone (the line --filter is $CONFIG.yaml)"
python3 "$ROOT/scripts/timing.py" --cpu $CPU --filter "$FILTER" 2>&1 | sed -u '/^largest setting/,$d' | tee "$OUT/timing.txt"
state "after the timing" | tee -a "$OUT/computer.txt"

echo; echo "== 2. the whole chain with $CONFIG.yaml, three flights of about 45 s"
fly() {
  echo "  $1 ..."
  timeout 150 ros2 run dsrl_rescue_bridge fake_px4 --config "$CONFIG" --duration 140 > "$OUT/$1_fake_px4.txt" 2>&1 & FAKE=$!
  sleep 3
  timeout 130 ros2 launch dsrl_rescue_bridge rescue.launch.py config:="$CONFIG" label:="$1" log_root:="$OUT" "${@:2}" > "$OUT/$1_node.txt" 2>&1
  pkill -P $FAKE 2> /dev/null; kill $FAKE 2> /dev/null; wait $FAKE 2> /dev/null; pkill -f "[d]srl_rescue_bridge/fake_px4" 2> /dev/null; sleep 2
}
fly straight; fly learned1 task_policy:=task_tarot650; fly learned2 task_policy:=task_tarot650
state end | tee -a "$OUT/computer.txt"

echo; python3 - "$OUT" <<'P' | tee "$OUT/result.txt"
import glob, json, sys
from pathlib import Path
ok_all = True
print(f"{'flight':10s} {'steps':>10s} {'whole step median':>18s} {'95 %':>6s} {'max':>6s}  [ms, limit 40]   lost")
for label in ("straight", "learned1", "learned2"):
    f = sorted(glob.glob(f"{sys.argv[1]}/*-{label}/summary.json"))
    c = json.loads(Path(f[-1]).read_text()) if f else {}
    c, end = c.get("controller"), c.get("outcome", "no record: see " + label + "_node.txt")
    if not c:
        print(f"{label:10s} FAIL: {end}"); ok_all = False; continue
    t, n, m = c["compute_ms"], c["steps"], c["expected_steps"]
    bad = [w for w, b in (("target not reached", not end.startswith("target reached")), ("steps missing", n < 0.99 * m), ("step over 40 ms", t["max"] >= 40),
                          ("certificate lost", c["modes"]["lost"] > 0)) if b]
    ok_all &= not bad
    print(f"{label:10s} {n:>5d}/{m:<4d} {t['median']:18.1f} {t['p95']:6.1f} {t['max']:6.1f} {'':17s} {100 * c['modes']['lost']:.0f} %   {'FAIL: ' + ', '.join(bad) if bad else 'PASS'}")
print("\nRESULT:", "PASS: this computer is fast enough for the flight settings" if ok_all else "FAIL: do not fly with these settings; send the archive")
P
tar -czf "$HOME/$NAME.tar.gz" -C "$HOME" "$NAME" && echo "send this file: $HOME/$NAME.tar.gz"
grep -q "RESULT: PASS" "$OUT/result.txt"
