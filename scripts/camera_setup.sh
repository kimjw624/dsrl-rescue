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
ros2 pkg prefix camera_ros > /dev/null 2>&1 || NEED+=("ros-$ROS_DISTRO-camera-ros")
python3 -c 'import cv2; cv2.aruco' 2> /dev/null || NEED+=(python3-opencv)
for M in visualization_msgs:visualization-msgs tf2_ros:tf2-ros-py sensor_msgs:sensor-msgs; do      # a small ROS installation may lack them
  python3 -c "import ${M%%:*}" 2> /dev/null || NEED+=("ros-$ROS_DISTRO-${M##*:}")
done
if [ ${#NEED[@]} -gt 0 ]; then
  echo "installing ${NEED[*]}"; $SUDO apt-get update -qq && $SUDO apt-get install -y -qq "${NEED[@]}" > /dev/null || stop "apt could not install ${NEED[*]}"
fi
python3 -c 'import cv2, numpy; cv2.aruco; print("OpenCV", cv2.__version__, "numpy", numpy.__version__)' || stop "python3 cannot use OpenCV with ArUco (the message above says why)"

say "3. access for $USER"
RULE=/etc/udev/rules.d/60-dsrl-camera.rules; NEWGROUP=
if [ -e /dev/dma_heap ] && [ ! -e "$RULE" ]; then           # Ubuntu 24.04 leaves these to root; the camera driver needs them
  echo 'SUBSYSTEM=="dma_heap", GROUP="video", MODE="0660"' | $SUDO tee "$RULE" > /dev/null
  $SUDO udevadm control --reload; $SUDO udevadm trigger --subsystem-match=dma_heap; sleep 1; echo "access rule written: $RULE"
fi
if ! id -nG "$USER" | grep -qw video; then $SUDO usermod -aG video "$USER"; echo "$USER is now in the group video"; fi
id -nG | grep -qw video || NEWGROUP=1                        # not in force in this login yet
echo "ok"

say "4. the camera programs"
[ -d "$WS/src" ] || stop "no workspace $WS: run install/setup.sh --ws $WS first, or set WS"
( cd "$WS" && colcon build --base-paths src --symlink-install --packages-select dsrl_rescue_camera ) 2>&1 | tail -2
set +u; . "$WS/install/setup.bash"; set -u
ros2 pkg prefix dsrl_rescue_camera > /dev/null 2>&1 || stop "the build failed: is $ROOT linked into $WS/src? (install/setup.sh --ws $WS)"

say "5. pictures"
python3 -c 'import dsrl_rescue_camera.markers_node' || stop "the marker finder does not start (the message above says why)"
clean() { sed 's/\x1b\[[0-9;]*m//g' "$1" | cut -c1-240; }
try() {                                                       # waits for the first speed report with this picture format, 45 s at most
  local L="$OUT/try_$1.log" c="ros2 launch dsrl_rescue_camera camera.launch.py format:=$1" n=0 p
  [ -z "$NEWGROUP" ] || c="sg video -c '$c'"
  setsid bash -c "exec $c" > "$L" 2>&1 & p=$!
  while [ $n -lt 45 ] && ! grep -q 'pictures/s,' "$L"; do
    kill -0 $p 2> /dev/null || break
    grep -q '\[camera_node-1\]: process has died' "$L" && break
    sleep 1; n=$((n + 1))
  done
  grep -q 'pictures/s,' "$L" && sleep 3
  kill -INT -- -$p 2> /dev/null; for _ in 1 2 3 4 5 6; do kill -0 -- -$p 2> /dev/null || break; sleep 0.5; done; kill -KILL -- -$p 2> /dev/null; wait $p 2> /dev/null
  grep -o '[0-9.]* pictures/s, *[0-9]* ms each' "$L" | tail -1
}
export ROS_DOMAIN_ID=${CAMERA_TEST_DOMAIN:-78} ROS_LOCALHOST_ONLY=1
for F in YUYV BGR888 XRGB8888; do
  echo "trying $F ..."; R=$(try $F)
  if [ -n "$R" ]; then
    echo "$F: $R"; echo "$F" > "$OUT/format"
    printf '\nPASS: the camera works. %s\n' "$([ -n "$NEWGROUP" ] && echo 'Log out and in once (or reboot) before you use it.')"; sleep 0.3; exit 0
  fi
  echo "$F: no pictures. The last lines of its log:"; clean "$OUT/try_$F.log" | grep -vE 'log files can be|logging verbosity|LOCALHOST_ONLY|localhost_only' | tail -12 | sed 's/^/    /'
done
stop "the camera answers but gives no pictures. Send ~/dsrl_camera/setup.log and the try_*.log files next to it."
