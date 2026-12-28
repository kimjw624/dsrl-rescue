#!/usr/bin/env bash
# Builds the camera library for the Raspberry Pi 4 on Ubuntu 24.04, once, into a folder of its own (~/.local/share/dsrl_libcamera).
# Nothing of the system is replaced; delete that folder to undo it. scripts/camera_setup.sh calls this. 5 to 15 minutes on a Pi 4.
#
# Why (December 2026): neither ready-made version gives pictures with a camera v2 on a Pi 4.
#   ROS Jazzy's libcamera 0.8.0     its modules are not validly signed, so it runs them in a helper process, which crashes
#                                   ("A list of V4L2 controls requires a ControlInfoMap")
#   Ubuntu 24.04's libcamera 0.2.0  one value is never set ("assertion it != buffers_.end() failed in prepareIsp()"). Fixed upstream afterwards:
#                                   https://patchwork.libcamera.org/patch/19420/  This script builds that version with that one line added.
set -u
TAG=v0.2.0; COMMIT=89227a428a82e724548399d35c98ea89566f9045; PREFIX=${DSRL_LIBCAMERA:-$HOME/.local/share/dsrl_libcamera}; SUDO=${SUDO-sudo}
SRC=${SRC:-https://github.com/raspberrypi/libcamera}; WORK=$PREFIX.build; LOG=$WORK.log; STAMP="$TAG $COMMIT embedded=0"
if [ "$(cat "$PREFIX/stamp" 2> /dev/null)" = "$STAMP" ]; then echo "the camera library is already built: $PREFIX"; exit 0; fi
stop() { printf '\nThe camera library could not be built: %s\nThe last lines of %s:\n' "$1" "$LOG"; tail -15 "$LOG" 2> /dev/null; exit 1; }
mkdir -p "$(dirname "$PREFIX")"; rm -rf "$WORK" "$PREFIX"; : > "$LOG"

NEED=(); for P in git meson ninja-build pkg-config g++ openssl python3-dev python3-yaml python3-jinja2 python3-ply pybind11-dev libyaml-dev libgnutls28-dev libudev-dev; do dpkg -s "$P" > /dev/null 2>&1 || NEED+=("$P"); done
if [ ${#NEED[@]} -gt 0 ]; then echo "installing ${NEED[*]}"; $SUDO apt-get update -qq && $SUDO apt-get install -y -qq --no-install-recommends "${NEED[@]}" >> "$LOG" 2>&1 || stop "apt failed"; fi
[ "$(df -Pm "$(dirname "$PREFIX")" | awk 'NR == 2 {print $4}')" -gt 600 ] || stop "less than 600 MB of free space"

echo "downloading libcamera $TAG"
git clone -q --depth 1 -b "$TAG" "$SRC" "$WORK" >> "$LOG" 2>&1 || stop "download failed (internet?)"
cd "$WORK" || exit 1
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || stop "the download is not the expected version"
F=src/libcamera/pipeline/rpi/vc4/vc4.cpp
sed -i 's/^\tparams.requestControls = request->controls();$/&\n\tparams.buffers.embedded = 0;/' $F; [ "$(git diff --numstat | cut -f1,2)" = "$(printf '1\t0')" ] || stop "the correction does not fit this version"
PATH=/usr/bin:/bin:$PATH                                       # the system's Python, not one of a virtual environment
meson setup build --prefix="$PREFIX" --libdir=lib --buildtype=release --wrap-mode=nodownload -Dpipelines=rpi/vc4 -Dipas=rpi/vc4 -Dcam=disabled -Dqcam=disabled \
  -Dgstreamer=disabled -Dlc-compliance=disabled -Dpycamera=enabled -Dtest=false -Dtracing=disabled -Ddocumentation=disabled -Dwerror=false >> "$LOG" 2>&1 || stop "configuration failed"
J=$(nproc); M=$(awk '/MemAvailable/ {print int($2 / 900000)}' /proc/meminfo); [ "$M" -ge 1 ] || M=1; [ "$J" -le "$M" ] || J=$M       # about 0.9 GB per compiler
echo "building with $J processes"; T=$(date +%s)
ninja -C build -j "$J" >> "$LOG" 2>&1 & N=$!
while kill -0 $N 2> /dev/null; do sleep 5; printf '\r  %s, %d s ' "$(grep -o '^\[[0-9]*/[0-9]*\]' "$LOG" | tail -1)" $(($(date +%s) - T)); done; echo
wait $N || stop "compiling failed"
meson install -C build >> "$LOG" 2>&1 || stop "installing failed"
[ -f "$PREFIX/lib/libcamera/ipa_rpi_vc4.so.sign" ] || stop "the modules were not signed"
cd / && rm -rf "$WORK"; echo "$STAMP" > "$PREFIX/stamp"; echo "built in $((($(date +%s) - T + 59) / 60)) min: $PREFIX"
