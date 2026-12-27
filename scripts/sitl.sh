#!/usr/bin/env bash
# Fly one mission in PX4 SITL: starts the DDS agent and PX4 if they are not running, flies, stops what it started.
#
#   scripts/sitl.sh gz_x500 label:=first          Gazebo x500          (settings: config/sitl_x500.yaml)
#   scripts/sitl.sh sih label:=first              PX4's built-in simulator, no Gazebo   (config/sitl_sih.yaml)
#   scripts/sitl.sh tarot label:=C1               the same simulator with the Tarot's hover throttle and thrust limit, flown
#                                                 with the file of the real flight (config/tarot650.yaml)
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
  tarot)   MODEL=sihsim_quadx; START=10040; CONFIG=tarot650 ;;
  *) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
PX4_DIR=${PX4_DIR:-$HOME/PX4-Autopilot}; AGENT=${AGENT:-MicroXRCEAgent}; OUT=${OUT:-$HOME/dsrl_rescue_flights}
BUILD=$PX4_DIR/build/px4_sitl_default
[ -x "$BUILD/bin/px4" ] || { echo "no $BUILD/bin/px4: set PX4_DIR, and build it once: cd \$PX4_DIR && make px4_sitl"; exit 1; }
ros2 pkg prefix dsrl_rescue_bridge > /dev/null 2>&1 || { echo "dsrl_rescue_bridge not found: source the workspace (install/setup.bash)"; exit 1; }
if pgrep -x px4 > /dev/null; then   # a PX4 that is already running keeps its own drone, whatever was asked for here
  NOW=$(cd "$BUILD/rootfs" 2> /dev/null && timeout 5 "$BUILD/bin/px4-param" show -q SYS_AUTOSTART 2> /dev/null | tail -1)
  if [ "$SIM" = tarot ] || { [ -n "$NOW" ] && [ "$NOW" != "$START" ]; }; then
    echo "PX4 is already running, with another drone (airframe ${NOW:-unknown}). Close it and Gazebo first:"
    echo "  Ctrl+C in its terminal, or: pkill -9 -x px4; pkill -9 -f 'gz sim'"; exit 1
  fi
fi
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
  # PX4 remembers parameters: without this, `sih` after `tarot` flies with the Tarot's motors and sinks
  [ "$SIM" != gz_x500 ] && ( cd "$BUILD/rootfs" && "$BUILD/bin/px4-param" reset SIH_T_MAX SIH_IXX SIH_IYY GF_ACTION GF_MAX_HOR_DIST GF_MAX_VER_DIST NAV_RCL_ACT > /dev/null )
  # The built-in simulator's default drone has several times the air drag of a real multirotor (1 N per m/s on 1 kg)
  [ "$SIM" != gz_x500 ] && param SIH_KDV "${SIH_KDV:-0.2}"
  if [ "$SIM" = tarot ]; then
    param SIH_T_MAX "${SIH_T_MAX:-3.355}"                    # N per motor on 1 kg: hovers at throttle 0.731, 1.37 g at most
    param SIH_IXX 0.0168; param SIH_IYY 0.0168               # keeps the rate loop as quick as with the default motors
    param GF_ACTION 2; param GF_MAX_HOR_DIST "${GF_MAX_HOR_DIST:-15}"; param GF_MAX_VER_DIST 5
    param NAV_RCL_ACT 3                                      # these four: docs/VEHICLE.md, step 4
  fi
fi
echo "PX4 is up; letting its estimator settle"; sleep "${SETTLE:-10}"
ros2 launch dsrl_rescue_bridge rescue.launch.py config:=$CONFIG log_root:="$OUT" "$@"
LAST=$(ls -td "$OUT"/*/flight.csv 2> /dev/null | head -1)
if [ -n "$LAST" ]; then
  LAST=$(dirname "$LAST"); python3 "$(dirname "$0")/plot_flight.py" "$LAST" || true
  grep -q '"outcome": "target reached' "$LAST/summary.json"
fi
