#!/usr/bin/env bash
# Camera on the Raspberry Pi (Ubuntu, ROS 2): installs what is missing, checks that the camera answers, takes pictures for a few seconds.
# Attach the camera while the Pi is OFF. Then, as the user who will fly (it asks for the password for apt and the access rule):
#
#   scripts/camera_setup.sh               (WS=~/ros2_px4_ws if your workspace is elsewhere)
#   scripts/camera_setup.sh --overlay     only if it says so: names the camera v2 (imx219) in /boot/firmware/config.txt, then reboot
#
# It ends with PASS or with what to do. Its log: ~/dsrl_camera/setup.log
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); WS=${WS:-$HOME/ros2_px4_ws}; OUT=$HOME/dsrl_camera; SYS=${SYS:-/sys}; BOOT=${BOOT:-/boot/firmware/config.txt}; SUDO=${SUDO-sudo}
mkdir -p "$OUT"; exec > >(tee "$OUT/setup.log") 2>&1
say() { printf '\n== %s\n' "$*"; }
stop() { printf '\nNOT READY: %s\n' "$*"; sleep 0.3; exit 1; }

if [ "${1:-}" = --overlay ]; then
  grep -q '^dtoverlay=imx219' "$BOOT" && stop "$BOOT already names the camera. If it is still not found, it is the cable."
  $SUDO cp "$BOOT" "$BOOT.before_camera" && printf '\n[all]\ncamera_auto_detect=0\ndtoverlay=imx219\n' | $SUDO tee -a "$BOOT" > /dev/null || stop "could not write $BOOT"
  echo "written (the old file is $BOOT.before_camera). Now: sudo reboot, then run this script again."; exit 0
fi

say "1. does the Pi see the camera?"
echo "$(tr -d '\0' < /proc/device-tree/model 2> /dev/null || echo 'not a Raspberry Pi'), $(uname -r)"
if ls -d "$SYS"/bus/i2c/drivers/imx219/*-00* > /dev/null 2>&1; then echo "camera v2 (imx219) found"
else
  OTHER=$(cat "$SYS"/class/video4linux/v4l-subdev*/name 2> /dev/null | tr '\n' ' ')
  [ -n "$OTHER" ] && echo "found instead: $OTHER"
  grep -hE '^(camera_auto_detect|dtoverlay=(imx|ov))' "$BOOT" 2> /dev/null
  if grep -q '^dtoverlay=imx219' "$BOOT" 2> /dev/null; then stop "the camera is named in $BOOT but does not answer: switch the Pi off and seat both ends of the cable again."; fi
  stop "no camera v2. Switch the Pi off, check the cable (which way round, both ends seated, CAMERA socket and not DISPLAY) and try again.
           If it is certainly right: scripts/camera_setup.sh --overlay"
fi

say "2. software"
[ -n "${ROS_DISTRO:-}" ] || { set +u; . "$(ls /opt/ros/*/setup.bash 2> /dev/null | tail -1)"; set -u; }
[ -n "${ROS_DISTRO:-}" ] || stop "no ROS 2 found"
NEED=()
python3 -c 'import cv2; cv2.aruco' 2> /dev/null || NEED+=(python3-opencv)
for M in visualization_msgs:visualization-msgs tf2_ros:tf2-ros-py sensor_msgs:sensor-msgs; do           # a small ROS installation may lack them
  python3 -c "import ${M%%:*}" 2> /dev/null || NEED+=("ros-$ROS_DISTRO-${M##*:}")
done
if [ ${#NEED[@]} -gt 0 ]; then
  echo "installing ${NEED[*]} (a few minutes, nothing is shown meanwhile)"
  $SUDO apt-get update -qq && $SUDO apt-get install -y -qq "${NEED[@]}" > /dev/null || stop "apt could not install ${NEED[*]}"
fi
python3 -c 'import cv2, numpy; cv2.aruco; print("OpenCV", cv2.__version__, "numpy", numpy.__version__)' || stop "python3 cannot use OpenCV with ArUco (the message above says why)"

SUDO="$SUDO" "$ROOT/scripts/build_libcamera.sh" || stop "no camera library (see above). Send ~/.local/share/dsrl_libcamera.build.log"

say "3. access for $USER"
RULE=/etc/udev/rules.d/60-dsrl-camera.rules; NEWGROUP=
if [ -e /dev/dma_heap ] && [ ! -e "$RULE" ]; then           # Ubuntu 24.04 leaves these to root; the camera library needs them
  echo 'SUBSYSTEM=="dma_heap", GROUP="video", MODE="0660"' | $SUDO tee "$RULE" > /dev/null
  $SUDO udevadm control --reload; $SUDO udevadm trigger --subsystem-match=dma_heap; sleep 1; echo "access rule written: $RULE"
fi
if ! id -nG "$USER" | grep -qw video; then $SUDO usermod -aG video "$USER"; echo "$USER is now in the group video"; fi
id -nG | grep -qw video || NEWGROUP=1                        # not in force in this login yet
echo "ok"

say "4. the camera programs"
[ -d "$WS/src" ] || stop "no workspace $WS: run install/setup.sh --ws $WS first, or set WS"
( cd "$WS" && colcon build --base-paths src --symlink-install --packages-select dsrl_rescue_camera ) 2>&1 | tail -2
[ -e "$WS/install/dsrl_rescue_camera" ] || stop "the build failed: is $ROOT linked into $WS/src? (install/setup.sh --ws $WS)"

# camera.sh loads ROS itself: changing the group with sg throws the library path away
camera() { if [ -n "$NEWGROUP" ]; then sg video -c "WS='$WS' '$ROOT/scripts/camera.sh' $*"; else WS="$WS" "$ROOT/scripts/camera.sh" "$@"; fi; }
show() { sed 's/\x1b\[[0-9;]*m//g' "$1" | grep -vE 'log files can be|logging verbosity|LOCALHOST_ONLY|localhost_only' | cut -c1-240 | tail -"$2" | sed 's/^/    /'; }

say "5. pictures"
if camera test > "$OUT/try_camera.log" 2>&1 && grep -q 'pictures/s' "$OUT/try_camera.log"; then grep 'pictures/s' "$OUT/try_camera.log"
else show "$OUT/try_camera.log" 25; stop "the camera is there but gives no pictures: the last lines are above. Send ~/dsrl_camera/try_camera.log"; fi

say "6. the marker finder"
export CAMERA_DOMAIN=78 ROS_LOCALHOST_ONLY=1; L="$OUT/try_markers.log"; : > "$L"
export -f camera; export NEWGROUP WS ROOT
setsid bash -c 'camera run' > "$L" 2>&1 & JOB=$!
for _ in $(seq 60); do grep -q 'pictures/s,' "$L" && { sleep 3; break; }; kill -0 $JOB 2> /dev/null || break; sleep 1; done
kill -INT -- -$JOB 2> /dev/null; for _ in 1 2 3 4 5 6 7 8; do kill -0 -- -$JOB 2> /dev/null || break; sleep 0.5; done; kill -KILL -- -$JOB 2> /dev/null; wait $JOB 2> /dev/null
R=$(grep -o '[0-9.]* pictures/s, *[0-9]* ms each, *[0-9]* ms old' "$L" | tail -1)
[ -n "$R" ] || { show "$L" 25; stop "the marker finder shows no pictures: the last lines are above. Send ~/dsrl_camera/try_markers.log"; }
echo "$R"
printf '\nPASS: the camera works.\n'; sleep 0.3
