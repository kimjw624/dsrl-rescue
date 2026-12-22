#!/usr/bin/env bash
# Fly one mission in PX4 SITL: starts the DDS agent and PX4 if they are not running, flies, stops what it started.
#
#   scripts/sitl.sh gz_x500 label:=first          Gazebo x500          (settings: config/sitl_x500.yaml)
#   scripts/sitl.sh sih label:=first              PX4's built-in simulator, no Gazebo   (config/sitl_sih.yaml)
#   HEADLESS=1 scripts/sitl.sh gz_x500 hazards:=none trees:="3,0,0.3"
#
# Everything after the simulator goes to ros2 launch dsrl_rescue_bridge rescue.launch.py.
# Needs: this shell has sourced the workspace with px4_msgs and dsrl_rescue_bridge;
#   PX4_DIR   PX4-Autopilot, already built once with `make px4_sitl`      (default ~/PX4-Autopilot)
#   AGENT     the MicroXRCEAgent program                                  (default: from the PATH)
#   OUT       logs of PX4 and the agent, flight records                   (default ~/dsrl_rescue_flights)
set -u
SIM=${1:-}; [ $# -gt 0 ] && shift
case "$SIM" in
  gz_x500) MODEL=gz_x500; START=4001; CONFIG=sitl_x500 ;;
  sih)     MODEL=sihsim_quadx; START=10040; CONFIG=sitl_sih ;;
  *) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
PX4_DIR=${PX4_DIR:-$HOME/PX4-Autopilot}; AGENT=${AGENT:-MicroXRCEAgent}; OUT=${OUT:-$HOME/dsrl_rescue_flights}
BUILD=$PX4_DIR/build/px4_sitl_default
[ -x "$BUILD/bin/px4" ] || { echo "no $BUILD/bin/px4: set PX4_DIR, and build it once: cd \$PX4_DIR && make px4_sitl"; exit 1; }
ros2 pkg prefix dsrl_rescue_bridge > /dev/null 2>&1 || { echo "dsrl_rescue_bridge not found: source the workspace (install/setup.bash)"; exit 1; }
mkdir -p "$OUT/sitl_logs"; STARTED=(); OURS=0
stop() { [ ${#STARTED[@]} -gt 0 ] && { kill "${STARTED[@]}" 2> /dev/null; sleep 1; kill -9 "${STARTED[@]}" 2> /dev/null; }; wait 2> /dev/null; }
trap stop EXIT; trap 'exit 130' INT TERM

if ! pgrep -x MicroXRCEAgent > /dev/null; then
  command -v "$AGENT" > /dev/null || { echo "no DDS agent: install Micro-XRCE-DDS-Agent or set AGENT=/path/to/MicroXRCEAgent"; exit 1; }
  "$AGENT" udp4 -p 8888 > "$OUT/sitl_logs/agent.log" 2>&1 & STARTED+=($!)
fi
if ! pgrep -x px4 > /dev/null; then
  export PX4_SYS_AUTOSTART=$START PX4_SIM_MODEL=$MODEL
  mkdir -p "$BUILD/rootfs"
  ( cd "$BUILD/rootfs" && exec "$BUILD/bin/px4" -d "$BUILD/etc" ) < /dev/null > "$OUT/sitl_logs/px4.log" 2>&1 & STARTED+=($!); OURS=1
fi
[ ${#STARTED[@]} -gt 0 ] && echo "waiting for PX4 (logs in $OUT/sitl_logs)" || echo "PX4 and the agent are running already"
for i in $(seq 60); do
  timeout 3 ros2 topic echo --once --qos-reliability best_effort /fmu/out/vehicle_odometry > /dev/null 2>&1 && break
  [ "$i" = 60 ] && { echo "no odometry from PX4 after a minute. ROS_DOMAIN_ID here: ${ROS_DOMAIN_ID:-0}; PX4 must have been started with the same."
                     [ ${#STARTED[@]} -gt 0 ] && tail -5 "$OUT"/sitl_logs/*.log; exit 1; }
  sleep 1
done
param() { ( cd "$BUILD/rootfs" && "$BUILD/bin/px4-param" set "$1" "$2" > /dev/null ); }
if [ $OURS = 1 ]; then              # after the start: PX4 v1.16 drops some values given to it before
  param NAV_DLL_ACT 0               # arm without a ground station
  param COM_RC_IN_MODE 4            # ... and without a remote control
  # The built-in simulator's default drone has several times the air drag of a real multirotor (1 N per m/s on 1 kg)
  [ "$SIM" = sih ] && param SIH_KDV "${SIH_KDV:-0.2}"
fi
echo "PX4 is up; letting its estimator settle"; sleep "${SETTLE:-10}"
ros2 launch dsrl_rescue_bridge rescue.launch.py config:=$CONFIG log_root:="$OUT" "$@"
LAST=$(ls -td "$OUT"/*/flight.csv 2> /dev/null | head -1)
if [ -n "$LAST" ]; then
  LAST=$(dirname "$LAST"); python3 "$(dirname "$0")/plot_flight.py" "$LAST" || true
  grep -q '"outcome": "target reached' "$LAST/summary.json"
fi
