# Handover: obstacles found by their colour

For the colour detector (clearly coloured obstacles, e.g. red) that is tried next to the detector with printed markers. State: 2026-12-28, branch
`limited-view`. Contact: Jungwon Kim.

**Aim of both methods:** one Raspberry Pi camera v2 on the front of the Tarot 650 tells the DSRL-Rescue controller where the fixed obstacles are. The camera
has no depth, so the distance comes from something whose size is known.

| | markers | colour |
|---|---|---|
| known size | printed square, 0.16 to 0.30 m | width (or height) of the obstacle |
| state | works on the Raspberry Pi with the real camera, calibrated | an example that works on drawn pictures **while the camera is level** ([`colour.py`](../ros2/dsrl_rescue_camera/dsrl_rescue_camera/colour.py)) |
| distances compared with a tape measure | not yet | not yet |
| connected to the controller | not yet, same connection for both (see below) | not yet |

## 1. Start

```bash
git clone https://github.com/kimjw624/dsrl-rescue.git
cd dsrl-rescue
git switch limited-view
git switch -c colour-detector
python3 -m venv .venv && . .venv/bin/activate
pip install numpy scipy numba pyyaml opencv-python pytest
python3 -m pytest -q tests/test_camera.py
```

On the Raspberry Pi 4B (Ubuntu 24.04, ROS 2 Jazzy, camera v2 on the CAMERA socket), with the same branch in `~/dsrl-rescue`:

```bash
~/dsrl-rescue/scripts/camera_setup.sh        # once, ends with PASS; the first time it builds the camera library, 5 to 15 minutes
~/dsrl-rescue/scripts/camera.sh colour 0.40  # distances of red things 0.40 m wide; outlines in ~/dsrl_camera/colour.jpg
```

`--hue 170 10 --saturation 110 --value 50` set the colour (OpenCV's scale, hue 0 to 180; red is around 0, so its range goes over the end),
`--exposure 4000` (µs) and `--gains 1.8 1.4` (red, blue) fix what the camera otherwise changes by itself, `--half` takes four times fewer pixels.
**Reading colour has been tested only against a simulated camera library, not on the Pi.** If it stops with "the colour planes are not where they are
expected", that line says where they are; the place to change is `pi_camera.py`.

Only one program can use the camera at a time: stop `camera.sh run` first.

## 2. What is already solved and can be used as it is

- **Getting pictures.** Neither ROS Jazzy's camera library (0.8.0) nor Ubuntu's (0.2.0) gives pictures with a camera v2 on a Pi 4; both stop with an error.
  `scripts/build_libcamera.sh` builds a corrected 0.2.0 into its own folder. `PiCamera(colour=True)` in `pi_camera.py` then gives the newest colour picture
  and **how long ago it was taken**.
- **Calibration.** `camera.sh run`, then `camera.sh calibrate` with the printed board ([guide](CAMERA.md)). The result, `~/dsrl_camera/calibration.yaml`, belongs to one camera: use the
  file only with the camera it was made with. Ours at 1640 x 1232: focal length 1275 ± 4 px, centre (808, 574), distortion 0.153 / −0.278, error at the corners 0.37 px.
  The data sheet's angle (62.2°) would give 1359 px, 6 % too much; other people's calibrations of this camera give 1281 and 1288.
- **View.** 31.9° to the left, 32.7° to the right, 24° up, 27° down. Only sizes with the whole view are right: 1640 x 1232 or 820 x 616. 1920 x 1080 and 640 x 480 cut the edges off.
- **From pixels to directions** including the lens: `Camera.load(...)`, `.scaled(size)` and `cv2.undistortPoints`, as in `colour.py`.
- **Full pictures over ROS** lose data: with "best effort" one reader got 82 of 120 pictures, two readers 9 and 6. Find the obstacles where the camera is read, and publish only the result.

## 3. Distance from colour

For an upright round pillar of width *W*, seen between the directions *b₁* (left edge) and *b₂* (right edge), its axis is at

$$d = \frac{W/2}{\sin\left(\frac{b_1 - b_2}{2}\right)}, \qquad \frac{\Delta d}{d} \approx \frac{\Delta w}{w}, \qquad w \approx \frac{f\,W}{d}$$

with *w* its width in the picture. A 0.4 m pillar at 4 m is 128 px wide at full size, so one pixel is 0.8 % or 3 cm.

**Error in drawn pictures** (our camera's lens, soft edges, noise, one side in the shade, 20 pictures per case, 95 % of the errors are below):

| | 2 m | 3 m | 4 m | 6 m | 8 m |
|---|---|---|---|---|---|
| colour, 0.4 m pillar, 1640 x 1232, still | 1 cm | 2 cm | 2 cm | 6 cm | 10 cm |
| the same, blurred by 3 px | 1 cm | 4 cm | 6 cm | 10 cm | 18 cm |
| colour, 0.4 m pillar, 820 x 616, still | 1 cm | 3 cm | 5 cm | 9 cm | 20 cm |
| colour, 0.3 m pillar, 1640 x 1232, still | 1 cm | 2 cm | 3 cm | 9 cm | 13 cm |
| marker 0.3 m, 1640 x 1232 (blur 3 to 7 px, turned up to 60°) | 1 cm | 1 to 3 cm | 1 to 4 cm | 4 to 13 cm | 7 to 33 cm, up to 18 % not read |

So the geometry is about as good as with markers. Real light is what these pictures do not have. `python3 studies/limited_view/colour_accuracy.py 20` makes them again.

**What to look out for**, most dangerous first:

1. **A partly hidden pillar looks narrower, so it seems farther away than it is.** The example marks pillars that touch the side of the picture (`whole = False`), but it
   does not notice a straight cut, for example behind a grey box. Compare the width with the height of the pillar, or with where it was before.
2. **Use round pillars, not boxes.** A square box is 1.0 to 1.4 times as wide, depending on how it stands: up to 41 % error. For boxes use the height of a coloured band of known height.
3. **The colour changes with the light.** Fix the colour gains and the exposure on site; try sun, shade and the camera towards the sun.
4. **Other things of the same colour**: clothes, fire extinguishers, signs, bricks. Point the camera at the whole test site once without the obstacles. A rarer colour may be
   better than red.
5. **Two pillars that overlap in the picture become one wide one**, which seems nearer. Two colours, or a check of the shape, help.
6. **The drone leans in flight, and the example cannot deal with it.** Leaning 5° sideways it misses most 0.3 m pillars from 3 m on, at 10° it finds none (30 drawn pictures each). Fit a straight line to each edge and take
   the angle between the two planes through the camera and these lines: that angle does not change when the camera leans.
7. **Blur makes pillars wider, so they seem nearer** (a 0.3 m pillar at 8 m, 820 x 616: 15 cm on average). That is the safe direction.

## 4. What the controller needs from any detector

This part is the same for markers and colour. If both give the same message, the rest (map, filter, simulation, flight) needs to be written only once.

**Message:** `/camera/markers`, `visualization_msgs/MarkerArray`, one message per picture, **also when nothing was found**:

| field | value |
|---|---|
| `header.stamp` | when the picture was **taken**, not when it was finished (`now − age`) |
| `header.frame_id` | `camera`: x forward, y left, z up |
| `ns` | `seen`; everything else is ignored and may be used for drawings |
| `id` | the marker's number; for colour any number, see below |
| `pose.position` | markers: centre of the printed square; colour: axis of the pillar at the camera's height [m] |
| `scale.x`, `scale.y` | colour: width of the pillar [m] |

**What it is used for.** Fixed obstacles are averaged over many sightings into a map and never forgotten. The controller may fly only through space the camera has already seen and where it
found nothing ([how](LIMITED_VIEW.md)). From this follow the requirements:

| | |
|---|---|
| Missed obstacles | the worst mistake: the place then counts as free. Within the range that is promised (planned: 6 m) and inside the view, every obstacle has to be found, or the detector has to say that it cannot tell there |
| False alarms | a wrong obstacle stays in the map for good and can block the way. Report only what was found in several pictures at the same place |
| Slow drift of the position | GPS can slide by 1 to 2 m within a flight, so a place in the map gets old. Keep reporting every obstacle in every picture; how old a sighting may be is still open in the controller ([why](LIMITED_VIEW.md#next)) |
| Error of the distance | known, as a limit that holds for 95 to 99 %. The simulation adds 3 cm + 3 % of the distance to every radius |
| Which one is it? | markers have numbers, colours do not. The map has to match by position (nearest known obstacle within about 0.5 m, otherwise a new one), so pillars should stand at least 1.5 m apart |
| Speed | at least 5 pictures/s. The simulation assumes 8 pictures/s, used 0.15 s after they were taken |
| Processor | the controller needs one core of the Pi 4B (10 ms, at most 27 ms, of every 40 ms). The detector gets another one: `cv2.setNumThreads(1)` |

**Not written yet:** the position of the camera on the drone, turning the positions into the ground's frame with the attitude at the time of the picture (1° is 7 cm at 4 m),
the map onboard, matching by position.

## 5. Comparing the two methods

The same places for both, camera still, 100 pictures each: 1, 2, 3, 4 and 6 m; left edge, middle and right edge of the picture; sun and shade. Then once turning the camera by hand, and
once the site without any obstacle.

| method | distance | mean error | 95 % error | missed | false alarms per minute | ms per picture | age of the picture |
|---|---|---|---|---|---|---|---|
| markers | | | | | | | |
| colour | | | | | | | |

Whichever is better at 4 m in sunlight, misses nothing and leaves the controller its core should fly. They can also be combined: a red pillar is seen from farther away and from the
side, a marker on it says which one it is.

## 6. State of the project

| | |
|---|---|
| Controller that knows all obstacles (branch `main`, tag `full-view-v1`) | 10,000 simulated missions: 9,998 arrived, 2 contacts; PX4 in simulation; Pi 4B check passed on 2026-12-28. **Not flown on the vehicle yet** |
| Camera on the Pi, calibration, marker finder, RViz view | works with the real camera (2026-12-28). Not measured: pictures per second and delay on the Pi, distances with a tape measure, blur in flight |
| Controller that knows only what the camera has seen | first version in simulation: [LIMITED_VIEW.md](LIMITED_VIEW.md) |
| Moving obstacles | left out for now: with 64° of view the drone hits those that come from the side |

**Where things are**

| | |
|---|---|
| `ros2/dsrl_rescue_camera/dsrl_rescue_camera/colour.py` | the example for colour: `mask`, `find`, and what `camera.sh colour` runs |
| `.../pi_camera.py`, `.../vision.py` | reading the camera; lens, calibration, markers. Used by both methods: please change them together |
| `.../markers_node.py` | the marker detector as a ROS node; a model for a `colour_node.py` |
| `tests/test_camera.py`, `tests/draw_pillar.py` | tests, and drawn pictures of pillars to try ideas without a camera |
| `dsrl_rescue/seen.py`, `scripts/limited_view.py` | the camera in the simulation and the rule about seen space. `CameraConfig` holds view, range, delay and errors: put the measured values of the colour detector there to see what they mean for the flight |
| `studies/limited_view/` | the tests behind the numbers above |
| `docs/CAMERA.md`, `docs/VEHICLE.md`, `docs/method.pdf` | camera guide, flight guide, the method with all equations |
