# Flight computer and vehicle

Written for the Tarot 650 with a Pixhawk 6C (PX4 v1.17) and a Raspberry Pi 4B (`config/tarot650.yaml`). Another
computer or vehicle: the same steps, with a copy of that YAML.

**This filter has not flown on a vehicle yet.** Each step below has a result to check before the next one.

## 1. Install on the flight computer

```bash
cd ~ && git clone https://github.com/kimjw624/dsrl-rescue.git && cd dsrl-rescue
source /opt/ros/$ROS_DISTRO/setup.bash
install/setup.sh --ws ~/ros2_px4_ws --px4 1.17
```

Later `git pull` in `~/dsrl-rescue` is enough; run `install/setup.sh` again only when a file was added to the ROS package.

Works on x86_64 and aarch64 with Python 3.10 or newer (Ubuntu 22.04 with Humble, 24.04 with Jazzy, so also a Jetson).
Next to PS2-RL and `ps2rl_px4_bridge` in the same workspace it causes no conflict: all names are different.

## 2. Is the computer fast enough?

One command, about 8 minutes, nothing else running (it refuses while a DDS agent or PX4 runs, so no command can reach a vehicle):

```bash
scripts/pi_bench.sh
```

It times the controller alone, flies the whole chain three times against a stand-in PX4 (straight controller, then the learned policy
twice), says PASS or FAIL and packs the results into `~/dsrl_pi_bench_<time>.tar.gz`. PASS means: target reached, at least 99 % of the
control steps, no step over 40 ms, lost 0 %.

The two parts by hand: first the controller alone,

```bash
python3 scripts/timing.py --cpu 3
```

which ends with the largest filter setting that fits half of the 40 ms period, as a line for the YAML. `tarot650.yaml` uses
9 candidates per step; the estimate for a Pi 4B is 14 ms per step with 9 and 29 ms with 30 (scaled from the controller flown
on 2026-11-21). The 9 are three blends with three of the six escapes, which take turns (`per_step`). Keep `v_c` at 0.6
there: the escapes that lead away are only 1 m/s fast.

Then the whole chain without a vehicle, in two terminals:

```bash
ros2 run dsrl_rescue_bridge fake_px4 --config tarot650
ros2 launch dsrl_rescue_bridge rescue.launch.py config:=tarot650 label:=bench
```

Add `task_policy:=task_tarot650` for the learned policy.

Before you travel, fly the same cards in SITL with the same file. The simulator gets the Tarot's hover throttle and thrust
limit ([SITL.md](SITL.md)):

```bash
PX4_DIR=~/PX4-Autopilot scripts/sitl.sh tarot label:=C1            # and with the arguments of A1 to B2 from step 6
```

## 3. The YAML of your vehicle

| Setting | How to get it |
|---|---|
| `hover_thrust` | hover in Position mode, read the throttle from the log (`vehicle_thrust_setpoint`, or `hover_thrust_estimate`) |
| `thrust_model: quadratic` | better above hover: `ros2 launch dsrl_rescue_bridge thrust_calib.launch.py`, 15 m of free height |
| `drone_radius` | centre to the tip of a propeller |
| `delay` | 0.12 to start with; step 6 measures it |
| `worker_cpu`, `bridge_cpu` | two cores that nothing else uses, or -1 |

The controller of `tarot650.yaml` asks for 0.8 to 1.2 g, 1.0 rad/s in roll and pitch and 0.4 rad/s in yaw at most. Another vehicle needs
its own hover policy: [training](../training/README.md).

## 4. PX4 parameters

| Parameter | Value | Why |
|---|---|---|
| `UXRCE_DDS_CFG` | the port of the computer, e.g. TELEM 2 | the link; baud rate 921600 (`SER_TEL2_BAUD`) |
| `COM_RC_OVERRIDE` | 3 | the sticks take over in offboard mode too. **PX4's default, 1, does not do that** |
| `COM_OF_LOSS_T` | 1 s (default) | offboard counts as lost after this |
| `COM_OBL_RC_ACT` | 0 (default) | then: Position mode |
| `GF_ACTION`, `GF_MAX_HOR_DIST`, `GF_MAX_VER_DIST` | 2 (hold), 15 m, 5 m | a fence PX4 itself enforces. The mission flies 8 m east: a radius of 8 m trips in flight |
| `NAV_RCL_ACT` | 3 (land) | on losing the radio. The default, Return, climbs towards `RTL_RETURN_ALT` |
| `RC_MAP_KILL_SW` | a switch of your remote | **0, the default, means there is no kill switch** |
| `SDLOG_PROFILE` | 27 | full logs for the calibration ([PHASE3.md](PHASE3.md)) |

Also: a mode switch to Position and a kill switch on the remote, both tried on the ground.

**Check the level first.** Stand the vehicle on a flat floor, check its top plate with a spirit level, and read roll and pitch in
QGroundControl: both should be within 1° of zero. If not, run *Vehicle Setup > Sensors > Level Horizon* and read them again, then
hover once in Position mode. The controller takes a wrong level for a steady sideways push, about 0.17 m/s² per degree, and the
estimate of the push stops at 1.5 m/s². On our Tarot 650 PX4 read about 2.7° of roll and 3.6° of pitch on the ground (October to
December 2026, whatever way the nose pointed), from a stored offset `SENS_BOARD_Y_OFF` of -4.2°: about half of the room for wind.

## 5. Start

```bash
MicroXRCEAgent serial --dev /dev/serial0 -b 921600                                   # terminal 1
tmux new -s flight                                                                  # terminal 2: survives a lost ssh
ros2 launch dsrl_rescue_bridge rescue.launch.py config:=tarot650 label:=A0
```

The node takes off by itself. The vehicle must stand still and disarmed when it starts; the take-off point becomes the
origin, x points **east**. Space for the mission in the YAML: 10 m east and
5 m to each side. It goes round the trees to the north or to the south, up to 3.3 m in SITL, and the arms add 0.5 m.

Ways to stop, from soft to hard: sticks or the mode switch (the node sees it, ends and sends nothing more), Ctrl-C (PX4
falls back to `COM_OBL_RC_ACT` after a second), kill switch. By itself the node stops the controller, hovers and
lands on arrival, on contact with a virtual obstacle, tilt over 35°, speed over 2 m/s, height under 0.3 m or odometry older than 0.5 s.

## 6. Order of flights

| | Command after `... config:=tarot650` | Check before going on |
|---|---|---|
| A0 | `trees:=none hazards:=none target:="3,0" policy_timeout:=10`, **propellers off** | arms, the motors spin up; after about 10 s PX4 disarms by itself (`COM_DISARM_PRFLT`) and the node ends with `lost arming` |
| A1 | `trees:=none hazards:=none target:="5,0" cruise:=0.5` | smooth flight; tilt under 15° (it leans 4 to 8° just to hover) |
| A2 | the same with `cruise:=1.0` | then calibrate, below |
| B1 | `hazards:=none trees:="3,0.2,0.3" target:="6,0"` | goes round; tree clearance above 0.2 m; lost 0 % |
| B2 | `hazards:=none` | both trees |
| C1 | nothing: the full YAML | the moving obstacle; lost 0 % |
| C2 | `task_policy:=task_tarot650` | the same with the learned residual: about 11 s and 11° of tilt in SITL, up to 17° in the rehearsals with wind; lost 0 % |

After A2:

```bash
python3 scripts/calibrate.py --config tarot650 ~/dsrl_rescue_flights/*A1*/flight.csv ~/dsrl_rescue_flights/*A2*/flight.csv
```

Copy the two lines it prints into the YAML. If the residual push is far above 0.3 m/s², it was too windy or the
thrust map is off; fix that first. Then rehearse the next flight with the new YAML at your desk, with other winds and delays:

```bash
python3 scripts/rehearse.py --config tarot650 --sweep
```

## 7. After each flight

`python3 scripts/plot_flight.py --latest ~/dsrl_rescue_flights`, and keep the PX4 log (`.ulg`) with the folder.
`python3 scripts/field_check.py <log.ulg>` says whether the vehicle is healthy and the settings are right.

| You see | Likely cause |
|---|---|
| oscillation, `delay` far from the measured response | set `delay` |
| drifts while hovering near a tree, large push estimate | thrust map or wind |
| `lost` above 0 % | obstacle faster than `v_c` (then raise it, [TUNING.md](TUNING.md)), or not enough room between the trees |
| stops in front of a gap | the gap between two trees must be about 0.9 m wider than the drone: 1.6 m for a radius of 0.35 m, 1.9 m for 0.52 m (simulated at 1 m/s) |
| fewer steps than expected | computer too slow: step 2 |
