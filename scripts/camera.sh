#!/usr/bin/env bash
# The camera, step by step (docs/CAMERA.md).
#
# On the Raspberry Pi (from the laptop: ssh -t jay@<Pi> '~/dsrl-rescue/scripts/camera.sh run'):
#   camera.sh test                       60 pictures: speed, exposure, and one of them in ~/dsrl_camera/first_picture.jpg
#   camera.sh run [marker:=0.160 ...]    camera and marker finder; Ctrl-C ends it. Every option: ros2/dsrl_rescue_camera/launch/camera.launch.py
#   camera.sh calibrate                  while `run` is going: calibration with the printed board
#   camera.sh tape 2.0 [--id 3]          while `run` is going: compare a distance with a tape measure
#   camera.sh colour 0.40                instead of `run`: distances of red things 0.40 m wide, from their width in the picture (example, colour.py)
#   camera.sh pack                       everything measured so far into ~/dsrl_camera.tar.gz
# On the laptop:
#   camera.sh view <Pi's address>        RViz, in the container px4sitl (CONTAINER=... if it is called otherwise)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); WS=${WS:-$HOME/ros2_px4_ws}
export ROS_DOMAIN_ID=${CAMERA_DOMAIN:-0}
ros() {
  [ -f "$WS/install/setup.bash" ] || { echo "no $WS/install/setup.bash: run scripts/camera_setup.sh first, or set WS"; exit 1; }
  set +u; . "$WS/install/setup.bash"; set -u
  ros2 pkg prefix dsrl_rescue_camera > /dev/null 2>&1 || { echo "dsrl_rescue_camera is not built: run scripts/camera_setup.sh"; exit 1; }
}
DO=${1:-help}; [ $# -gt 0 ] && shift
case "$DO" in
  test) ros; exec python3 -m dsrl_rescue_camera.pi_camera ;;
  run) ros; exec ros2 launch dsrl_rescue_camera camera.launch.py "$@" ;;
  calibrate) ros; exec "$(ros2 pkg prefix dsrl_rescue_camera)/lib/dsrl_rescue_camera/calibrate" ;;
  tape) ros; exec "$(ros2 pkg prefix dsrl_rescue_camera)/lib/dsrl_rescue_camera/tape" "$@" ;;
  colour) ros; exec python3 -m dsrl_rescue_camera.colour "$@" ;;
  pack) tar -C "$HOME" -czf "$HOME/dsrl_camera.tar.gz" dsrl_camera && echo "$HOME/dsrl_camera.tar.gz" ;;
  view)
    PI=${1:-}; C=${CONTAINER:-px4sitl}
    [ -n "$PI" ] || { echo "which address has the Pi? camera.sh view 192.168.0.10"; exit 1; }
    docker inspect "$C" > /dev/null 2>&1 || { echo "no container $C on this computer: this command is for the laptop, outside the container"; exit 1; }
    [ "$(docker inspect -f '{{.State.Running}}' "$C")" = true ] || docker start "$C" > /dev/null || exit 1
    xhost +local: > /dev/null 2>&1 || true
    docker cp -q "$ROOT/ros2/dsrl_rescue_camera/config/camera.rviz" "$C:/tmp/camera.rviz" || exit 1
    IN=(docker exec -e "DISPLAY=${DISPLAY:-:0}" -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" -e "ROS_STATIC_PEERS=$PI" -e "LIBGL_ALWAYS_SOFTWARE=${SOFTWARE_GL:-1}")   # the container often has no access to the Intel graphics; this view needs little
    if ! "${IN[@]}" "$C" bash -c '. /opt/ros/jazzy/setup.bash; ros2 topic list --no-daemon --spin-time 5' 2> /dev/null | grep -q '^/camera/markers$'; then
      echo "The laptop does not hear the camera. Is 'camera.sh run' going on the Pi? Are both in the same Wi-Fi (ping $PI)? RViz opens anyway and shows it once it is there."
    fi
    exec "${IN[@]}" -it "$C" bash -c '. /opt/ros/jazzy/setup.bash; exec rviz2 -d /tmp/camera.rviz' ;;
  *) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
