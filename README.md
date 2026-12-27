# DSRL-Rescue

A quadrotor flies to a target (a fire spot, a person in the woods) between trees and moving obstacles. A task policy
says where to go; one safety filter decides, 25 times a second, how much of that is allowed. Input delay, disturbance,
trees and moving obstacles all go into one certificate.

```
PX4 odometry ──> observer ──> predictor ──> 30 candidates: 5 blends x 6 escapes ──> certificate ──> body rates,
                 push d        state z,      each rolled out 1 s from z              closest to      thrust ──> PX4
                               D ahead       tube + trees + reachable obstacles      the task
                                             nothing certified? track the stored plan
```

The method with all equations: [docs/method.pdf](docs/method.pdf). What the tuning of 2026-12-23 changed since, why,
and what it brings: [docs/TUNING.md](docs/TUNING.md).

## Start

Ubuntu, Python 3.10 or newer, x86_64 or aarch64.

```bash
install/setup.sh                                    # Python packages, then one mission offline
python3 scripts/check.py                            # the guarantees, each against an independent computation (1 to 3 min)
python3 scripts/rehearse.py --config sitl_x500 --out /tmp/r1 && python3 scripts/plot_flight.py /tmp/r1
```

| Next | Guide |
|---|---|
| PX4 SITL, Gazebo x500 or PX4's built-in simulator | [docs/SITL.md](docs/SITL.md) |
| Raspberry Pi or another flight computer, then the vehicle | [docs/VEHICLE.md](docs/VEHICLE.md) |
| Evaluate it formally in simulation, no training needed | [docs/EVALUATION.md](docs/EVALUATION.md) |
| Retrain the hover policy, train a task policy | [training/README.md](training/README.md) |

## What is where

| | |
|---|---|
| `dsrl_rescue/` | the filter: `config` settings, `delay` queue + observer + predictor, `tube`, `kernel` compiled certificate, `filter` decision and stored plan, `model` vehicle + hover set + learned hover policy, `nominal` task policy, `sim` and `env` closed-loop simulation |
| `dsrl_rescue/deploy/` | around it, without ROS: `settings` of a flight, `runtime` the controller, `worker` the same in its own process, `flight` the flight logic, `frames`, `thrust`, `vehicle_sim` a stand-in vehicle |
| `ros2/dsrl_rescue_bridge/` | the ROS 2 node, launch files, one YAML per vehicle, `fake_px4` and `fake_tracker` for tests, thrust calibration |
| `scripts/` | `rehearse` a mission offline, `check`, `timing` on this computer, `calibrate` from a flight, `phase3` from PX4 logs ([guide](docs/PHASE3.md)), `plot_flight`, `sitl.sh`, `evaluate` the filter or a trained policy over thousands of missions ([guide](docs/EVALUATION.md)), `study` its small predecessor |
| `tests/` | `python3 -m pytest` (2 min) |
| `training/` | Phase I (hover policy) and Phase II (learned residual on the nominal controller), JAX. Not needed to fly |

Change the mission in the YAML or on the command line; the names are the same everywhere:

```bash
python3 scripts/rehearse.py --config sitl_x500 target:="10,2" trees:="3,0,0.3;6,1,0.4" hazards:=none cruise:=1.5
ros2 launch dsrl_rescue_bridge rescue.launch.py config:=sitl_x500 target:="10,2" trees:="3,0,0.3;6,1,0.4" hazards:=none cruise:=1.5
```

`trees` are vertical cylinders `x,y,radius;...`, `hazards` virtual moving ones `x0,y0,x1,y1,period,radius;...`, in
metres from the take-off point, x east and y north. Real moving obstacles come from a tracker over a topic:
`hazard_tracker:=true`, format in `rescue_node.py`.

## What is guaranteed, and what is not

While a certificate is valid (`fresh` or `committed` in the records), the vehicle stays clear of every known tree and
moving obstacle, **if** these hold: the obstacles keep `v_c` and `a_c`, the push changes no faster than `delta_v`, the
delay is right to within about 40 ms, the thrust map to about 5 %. `scripts/calibrate.py` checks the vehicle's part from a flight.

A moving obstacle that keeps chasing the drone can outlast the certificate. The record then says `lost` and the filter
flies the least dangerous escape, without a guarantee.

Not covered: air drag is not in the model. It is seen as a push and followed by the observer, which is fine for the
0.1 to 0.3 m/s² per m/s of a usual multirotor and too slow for ten times that. Trees must be given; nothing here detects them.

## Tested so far

The flights in PX4 SITL and the 3,328-mission study were made **before the tuning**. The tuned settings have flown in the
closed-loop simulation and the offline rehearsals only: start with SITL again.

| | |
|---|---|
| Gazebo x500, PX4 v1.16.2, ROS 2 Jazzy | 7 missions, all reached the target, certificate valid throughout, 0.41 m or more to every obstacle, up to 2 m/s |
| PX4 v1.17.0's built-in simulator, Jazzy | 9 missions, all reached the target; certificate valid 99 to 100 % of the time; 0.21 m or more to the trees, 0.16 m to the moving obstacle (in a flight with `lost` steps) |
| Stand-in PX4 over ROS 2 Jazzy and Humble | also with jumps of the time sync, a tracker, a killed and a frozen controller process |
| Closed-loop study, 3,328 random missions | no contact while a certificate was valid, none with a tree, 39 with pairs of pursuers after it had expired (1 in 10 such missions) |
| Raspberry Pi 4B, any aarch64 computer | **not yet**. Estimate for the Pi with 9 candidates: 14 ms per step of 40 |
| A vehicle | **not yet** |

(Distances are what remains beyond the drone's own circle.)

Licence: MIT, see [LICENSE](LICENSE); origins of the code: [NOTICE.md](NOTICE.md).
