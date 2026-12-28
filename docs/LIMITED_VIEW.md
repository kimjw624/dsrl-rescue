# Flying with what the camera has seen

Branch `limited-view`, first version of 2026-12-28, simulation only. The version that is told every obstacle is on `main` (tag `full-view-v1`) and stays the fallback.

## Setting

- Raspberry Pi camera v2 on the front of the Tarot 650: 31.9° to the left, 32.7° to the right (our calibration), obstacles recognised up to 6 m.
- **Fixed obstacles only**, up to 0.6 m wide, each with a printed marker or a clear colour.
- Moving obstacles are left out: with this view the drone hits those that come from the side (table at the end).

## The rule

The certificate assumed that every obstacle is known. With a camera that is not so. New rule: **a plan may only go through space that the camera has already seen.**
Everywhere else there may be an obstacle, up to 0.3 m in radius.

- An obstacle's place counts as seen when a marker there would have been wholly in the picture, within 6 m, with no known obstacle in front of it. This is kept in a map with 0.1 m cells.
- For every plan, the distance to the nearest unseen place has to be as large as to a real obstacle, the tube for wind and delay included.
- Seen space only grows and fixed obstacles stay where they are. So a plan that was certified stays certified.

**What this gives:** no contact with any fixed obstacle, seen or not, **if** the detector finds every obstacle that is wholly in view within 6 m, the
positions are right to within 3 cm + 3 % of the distance, no obstacle is wider than 0.6 m, and none stands within 2.5 m of the start.

**Open: slow drift of the position (GPS).** The map takes old sightings as good as new ones, so it is wrong once the position estimate slides away. Learned policy, 100 missions each among scattered
pillars of 0.3 m, estimate sliding steadily: 0 contacts with 0 and with 0.9 m per 30 s, **4 contacts with 2.2 m per 30 s, all while the certificate was valid**. With a single pillar 1 contact in 100 at 0.9 m per 30 s.

Two things make it fly rather than wait:

- **It looks around before it starts**, 30° to both sides (about 5 s, not included in the times below).
- **The nose turns to the unseen places near the way**, at most 0.3 rad/s. The motion of the drone is the same in every horizontal frame, so the controller works in a
  frame that turns with the nose, and the certificate itself did not have to change.

## First results

100 random missions of 14 m per row, 1 m/s, Tarot 650 on a flat battery, calm. Errors of the camera as in `CameraConfig` (`dsrl_rescue/seen.py`): 1.5 % scale, 1° direction, noise that grows with the distance, 8 pictures/s
that are used 0.15 s later. "Late": not there after 60 s, which counts as 60 s in the mean time.

| obstacles | what the filter knows | learned policy: arrived / contacts / late | time | straight controller: arrived / contacts / late | time |
|---|---|---|---|---|---|
| scattered | every obstacle | 100 / 0 / 0 | 15.0 s | 100 / 0 / 0 | 15.3 s |
| | camera, filter as it was | 100 / 0 / 0 | 15.3 s | 100 / 0 / 0 | 15.7 s |
| | camera, only through seen space | 83 / 0 / 17 | 24.2 s | 77 / 0 / 23 | 27.3 s |
| | **the same, and the nose turns** | **100 / 0 / 0** | 20.5 s | 100 / 0 / 0 | 21.5 s |
| dense (gaps of 2.2 m and more) | every obstacle | 100 / 0 / 0 | 16.4 s | 100 / 0 / 0 | 17.7 s |
| | camera, filter as it was | 100 / 0 / 0 | 17.5 s | 100 / 0 / 0 | 18.9 s |
| | camera, only through seen space | 39 / 0 / 61 | 44.8 s | 36 / 0 / 64 | 47.3 s |
| | **the same, and the nose turns** | **94 / 0 / 6** | 31.7 s | 95 / 0 / 5 | 32.7 s |

How to read it:

- With the turning nose the rule works: no contacts, and nearly every mission arrives. It costs about 5 s among scattered obstacles and 14 s among dense ones.
- The filter as it was also had no contact in these 400 missions, but it has no guarantee. In an earlier test with obstacles up to 0.8 m wide it had 1 contact in 100, while its certificate
  was valid. How often that happens needs many more missions.
- The learned policy was trained while knowing every obstacle within 6 m. It has not been trained for this view yet, and its lead is small here.

Extra computing time on a workspace computer: 0.6 ms per picture for the map, 0.2 ms for where to look. On the Pi not measured.

Run it, 10,000 missions per case (it goes on where it stopped):

```bash
python3 scripts/limited_view.py --batches 200 --views all now look --out ~/limited_view
```

## Next

1. Drift of the position: old sightings have to count less, and places seen long ago have to become unseen again.
2. The large run above, with wind.
3. The six late missions among dense obstacles; training the task policy with this view.
4. Marker positions into the controller: place of the camera on the drone, attitude at the time of the picture, map onboard.
5. PX4 simulation, check on the Pi with the camera, vehicle.

## Why fixed obstacles only

Contacts of 100 missions with the controller of `main`, when only what a camera sees is passed to it (`studies/limited_view/view_markers.py`). "Memory": moving obstacles are carried on with their last speed for 3 s
after they leave the view.

| view | two trees and one crossing obstacle, learned / straight | crossing | wandering | dense, fixed |
|---|---|---|---|---|
| everything | 0 / 0 | | | |
| camera v2 | 48 / 21 | 58 | 36 | 1 |
| camera v2, memory | 39 / 13 | 37 | 33 | |
| 102° (Camera Module 3 Wide) | 44 / 6 | 21 | 17 | |
| 102°, memory | 0 / 2 | 4 | 8 | |

The width of the view decides, not the range: in 500 missions 360° with 3 m of range had 0 contacts, 87° had 52 with 3 m and 59 with 6 m (`view_angles.py`).

Distance from an ArUco marker on drawn pictures, 1640 x 1232, 95 % of the errors (`marker_accuracy.py`): 0.3 m marker 1 to 4 cm at 4 m, 4 to 13 cm at 6 m; 0.2 m marker 3 to 11 cm and 7 to 25 cm.
Distance from colour: [HANDOVER_COLOUR.md](HANDOVER_COLOUR.md).
