# Camera: positions of obstacles with a marker

A Raspberry Pi camera v2 sees colour only. An obstacle with a printed ArUco marker of known size gives its distance:
*d ≈ f L / s*, with *L* the side of the marker, *s* its side in the picture [px] and *f* the focal length [px], about 1280 for the
camera v2 at 1640 x 1232. The calibration measures *f* and the distortion of your camera.

The programs for the camera do not talk to PX4 or to the controller yet. Nothing here can move the vehicle.

## Steps

`<Pi>` is the address of the Raspberry Pi. All commands are for the laptop, outside the container.

1. **Attach the camera with the Pi switched off.** Then install and check, one command, ends with PASS:
   ```bash
   ssh -t jay@<Pi> '~/dsrl-rescue/scripts/camera_setup.sh'
   ```
   The first time it builds the camera library, 5 to 15 minutes: neither the one of ROS Jazzy nor the one of Ubuntu 24.04 gives pictures with a camera v2 on
   a Pi 4 ([why](../scripts/build_libcamera.sh)). It goes into `~/.local/share/dsrl_libcamera`; nothing of the system is replaced.
2. **Print** [the calibration board](print/calibration_board_A4.pdf) and [the markers](print/markers_160mm_A4.pdf) at 100 % ("actual size").
   Tape the board flat on something stiff. Measure the black square of a marker with a ruler.
3. **Start the camera** and leave it running:
   ```bash
   ssh -t jay@<Pi> '~/dsrl-rescue/scripts/camera.sh run marker:=0.160'
   ```
4. **Look at it in RViz**, in a second terminal. Hold a marker in front of the camera:
   ```bash
   ~/dsrl-rescue/scripts/camera.sh view <Pi>
   ```
5. **Calibrate**, in a third terminal. Hold the board 0.4 to 1 m in front of the camera, still for a moment, then move on: all corners of the
   picture, near and far, tilted. It says what is missing and ends by itself with GOOD:
   ```bash
   ssh -t jay@<Pi> '~/dsrl-rescue/scripts/camera.sh calibrate'
   ```
6. **Compare with a tape measure**, from the lens to the middle of the marker, for example at 1, 2, 3 and 4 m:
   ```bash
   ssh -t jay@<Pi> '~/dsrl-rescue/scripts/camera.sh tape 1.0'
   ```
   `ok` means within 3 cm or 3 %, whichever is larger.
7. **Fetch the results:**
   ```bash
   ssh jay@<Pi> '~/dsrl-rescue/scripts/camera.sh pack' && scp jay@<Pi>:dsrl_camera.tar.gz ~/Downloads/
   ```

Without a camera: `camera.sh run fake:=true` draws three markers at 2.00 m, 3.00 m and one that moves; with `scene:=board` the calibration board.

## If something is wrong

| You see | Do |
|---|---|
| `no camera v2` | Pi off, seat the cable again at both ends, socket CAMERA (not DISPLAY). Certainly right? `camera_setup.sh --overlay`, then reboot |
| RViz does not open (`failed to load driver: iris`) | update: `camera.sh view` now draws without the graphics card. `SOFTWARE_GL=0` switches that off |
| RViz stays empty | is step 3 running? same Wi-Fi? Some networks block traffic between their devices: use a phone hotspot or a cable |
| the picture is upside down | turn the camera; the cable leaves it at the bottom |
| `no camera library`, or its build failed | read the lines it prints; the whole log is `~/.local/share/dsrl_libcamera.build.log` |
| `board not seen` | more light, whole board in the picture, 0.4 to 1 m away |
| all distances wrong by the same share | the black square is not as large as `marker:=` says: measure it again |
| fewer than 5 pictures/s | `size:=half`: four times fewer pixels, reaches half as far |
| markers lost when the camera moves | more light, or a short fixed exposure: `exposure:=4000 gain:=4.0` |

## What comes out

`/camera/markers` (`visualization_msgs/MarkerArray`, namespace `seen`): the marker's number and the position of its centre in the frame `camera`, x forward,
y left, z up [m]. Numbers 0 to 29 are for obstacles, 30 to 46 are the board's. The calibration is in `~/dsrl_camera/calibration.yaml`, in ROS's usual format.

The marker finder reads the camera itself; the full pictures are not published, which would cost the Pi more than finding the markers. The time stamps say when a
picture was taken. One picture as a file: `camera.sh test`, then `~/dsrl_camera/first_picture.jpg`.

Larger markers: `python3 scripts/print_sheets.py --marker 220 --paper A3`, or 300 on A2.

## Tested

With drawn pictures of a known camera, on OpenCV 4.6, 4.12 and 5.0: the calibration finds its focal length within 1 px and its centre within 1 px, distances at 1 to 4 m
are right within 1.5 %. The library builds on Ubuntu 24.04 for x86 and ARM; reading
the camera was tested against a simulated library with the same interface.

With the real camera v2 on a Pi 4B (2026-12-28): pictures, marker finder and calibration work. 33 of 36 pictures used, focal length 1275 ± 4 px, centre (808, 574), distortion 0.153 / −0.278,
error at the corners 0.37 px, and 0.42 px on pictures that were left out. **Not measured yet:** distances against a tape measure, pictures per second and delay on the Pi, blur in flight, colour pictures on the Pi.

Obstacles found by their colour instead of a marker: [HANDOVER_COLOUR.md](HANDOVER_COLOUR.md). What the controller does with a limited view: [LIMITED_VIEW.md](LIMITED_VIEW.md).
