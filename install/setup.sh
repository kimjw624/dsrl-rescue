#!/usr/bin/env bash
# Install on a computer that will run the controller: laptop, SITL container, Raspberry Pi, Jetson, any Linux with
# Python 3.10 or newer (x86_64 or aarch64). Run it again after moving the repository.
#
#   install/setup.sh                                  Python part only: offline tests and rehearsals
#   install/setup.sh --ws ~/ros2_px4_ws --px4 1.17    and the ROS 2 node, into that workspace
#
#   --ws DIR      ROS 2 workspace (created if missing); the repository is linked into its src/
#   --px4 X.Y     PX4 release on the vehicle or in the simulator. Only used if the workspace has no px4_msgs yet:
#                 its branch release/X.Y is cloned. The messages MUST come from the PX4 release that is flying.
#   --python EXE  the Python that ROS uses (default: python3)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd); WS=; PX4=; PY=python3
while [ $# -gt 0 ]; do case "$1" in
  --ws) WS=$2; shift 2 ;; --px4) PX4=$2; shift 2 ;; --python) PY=$2; shift 2 ;;
  *) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;; esac; done
say() { printf '\n== %s\n' "$*"; }

say "Python packages for $($PY -c 'import sys, platform; print(sys.executable, platform.python_version(), platform.machine())')"
$PY -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Python 3.10 or newer is needed"; exit 1; }
if ! $PY - <<'P'
import importlib.util as u, sys
missing = [m for m in ("numpy", "scipy", "numba", "yaml", "matplotlib") if u.find_spec(m) is None]
print("missing: " + " ".join(missing) if missing else "all there")
sys.exit(bool(missing))
P
then
  $PY -m pip --version > /dev/null 2>&1 || { echo "pip is missing: sudo apt install python3-pip"; exit 1; }
  FLAGS=()
  if [ "$($PY -c 'import os, sys; print(int(sys.prefix != sys.base_prefix or "CONDA_PREFIX" in os.environ))')" = 0 ]; then
    [ "$(id -u)" = 0 ] || FLAGS+=(--user)                                # the system's Python, no virtual environment
    if $PY -m pip install --help | grep -q break-system-packages; then FLAGS+=(--break-system-packages); fi
  fi
  KEEP=$(mktemp); $PY -c 'import numpy; print("numpy==" + numpy.__version__)' > "$KEEP" 2> /dev/null || : > "$KEEP"   # ROS needs its numpy
  $PY -m pip install ${FLAGS[@]+"${FLAGS[@]}"} -c "$KEEP" numpy scipy numba pyyaml matplotlib
fi

say "making dsrl_rescue importable from everywhere (a .pth file; same effect as pip install -e)"
SITE=$($PY - <<'P'
import os, site, sys
own = sys.prefix != sys.base_prefix or "CONDA_PREFIX" in os.environ or os.geteuid() == 0
print(site.getsitepackages()[0] if own else site.getusersitepackages())
P
)
mkdir -p "$SITE"; echo "$ROOT" > "$SITE/dsrl_rescue.pth"; echo "$SITE/dsrl_rescue.pth -> $ROOT"
( cd / && $PY -c 'import dsrl_rescue; print("import works, version", dsrl_rescue.__version__)' )

if [ -n "$WS" ]; then
  say "ROS 2 workspace $WS"
  if ! command -v ros2 > /dev/null; then
    SETUP=$(ls /opt/ros/*/setup.bash 2> /dev/null | tail -1 || true)
    [ -n "$SETUP" ] || { echo "no ROS 2 found: source its setup.bash first"; exit 1; }
    set +u; . "$SETUP"; set -u
  fi
  echo "ROS 2 ${ROS_DISTRO:-(distribution not named)}: $(command -v ros2)"
  mkdir -p "$WS/src"; WS=$(cd "$WS" && pwd)
  case "$ROOT/" in "$WS/src/"*) ;; *) ln -sfn "$ROOT" "$WS/src/dsrl-rescue" ;; esac
  PACKAGES=(dsrl_rescue_bridge)
  if [ -z "$(find -L "$WS/src" -maxdepth 4 -name package.xml -path '*px4_msgs/package.xml' -print -quit)" ]; then
    [ -n "$PX4" ] || { echo "no px4_msgs in $WS/src: add --px4 X.Y with the PX4 release in use"; exit 1; }
    git clone --depth 1 -b "release/$PX4" https://github.com/PX4/px4_msgs.git "$WS/src/px4_msgs"
  fi
  [ -d "$WS/install/px4_msgs" ] || PACKAGES=(px4_msgs dsrl_rescue_bridge)            # the messages take a while on a Pi
  ( cd "$WS" && colcon build --base-paths src --symlink-install --packages-select "${PACKAGES[@]}" )
  set +u; . "$WS/install/setup.bash"; set -u
  EXE=$(head -1 "$(ros2 pkg prefix dsrl_rescue_bridge)/lib/dsrl_rescue_bridge/rescue_node" | cut -c3-)
  ( cd / && $EXE - <<'P'
import sys, numba, numpy, dsrl_rescue
from dsrl_rescue_bridge.px4_io import topic_name
print(f"the node runs with {sys.executable}: numpy {numpy.__version__}, numba {numba.__version__}")
print("PX4 topics expected:", topic_name("odometry"), topic_name("local_position"), topic_name("status"))
P
  )
fi

say "compiling the filter and flying one mission offline (the first time takes a minute or two on a Pi)"
( cd "$ROOT" && $PY scripts/rehearse.py --config sitl_x500 process:=false )
say "done"
[ -z "$WS" ] || echo "in every new terminal: source $WS/install/setup.bash"
