# PX4 SITL

## Once

You need PX4-Autopilot, the Micro XRCE-DDS Agent and ROS 2 (Jazzy or Humble) on the same machine or in the same
container. Then, with the PX4 release you simulate:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
install/setup.sh --ws ~/ws_shared --px4 1.16        # links this repository into the workspace, builds the node
cd ~/PX4-Autopilot && make px4_sitl                 # once, if it was never built
```

If the workspace already has `px4_msgs`, it is used as it is. It must be the branch of the PX4 release that runs
(`release/1.16`, `release/1.17`): topic names and message contents differ between releases.

## Fly, one command

```bash
source ~/ws_shared/install/setup.bash
PX4_DIR=~/PX4-Autopilot scripts/sitl.sh gz_x500 label:=first       # Gazebo; HEADLESS=1 for no window
PX4_DIR=~/PX4-Autopilot scripts/sitl.sh sih label:=first           # PX4's built-in simulator, light enough for a Pi
PX4_DIR=~/PX4-Autopilot scripts/sitl.sh tarot label:=C1            # the same, as the Tarot, with config/tarot650.yaml
```

With the learned task policy (Phase II), add `task_policy:=task_tarot650`, or the path of your own `policy` folder.

It starts the agent and PX4 if they are not running, flies, draws the flight and stops what it started.
A PX4 that is already running is used only if it simulates the drone you asked for, and never for `tarot`: that one needs
the settings the script gives to its own PX4.

From the host of a Docker container (here `px4sitl`), without opening a shell in it:

```bash
docker exec -it px4sitl bash -ic '
pkill -9 -x px4; pkill -9 -f "[g]z sim"; pkill -9 -x MicroXRCEAgent; sleep 3
source ~/ws_shared/install/setup.bash && cd ~/ws_shared/dsrl-rescue
scripts/sitl.sh tarot label:=C1'
```

## Fly, by hand

```bash
MicroXRCEAgent udp4 -p 8888                                                    # terminal 1
cd ~/PX4-Autopilot && make px4_sitl gz_x500                                    # terminal 2
ros2 launch dsrl_rescue_bridge rescue.launch.py config:=sitl_x500 label:=first     # terminal 3
```

If PX4 says `Preflight Fail: No connection to the ground control station`, connect QGroundControl or type
`param set NAV_DLL_ACT 0` in terminal 2. The script does that for the PX4 it starts.

The six escapes include three that go past an obstacle (since 2026-12-23): the drone now goes round the trees at nearly
cruise speed instead of stopping in front of them. `filter:=` with the first settings (`FIRST` in `scripts/evaluate.py`)
flies the old behaviour for comparison.

## Read the result

The node ends with a summary. The lines that matter:

```
certificate: fresh 100 %, tracking the stored plan 0 %, lost 0 % ...      lost should be 0
step: ... whole step 10.9 median, 21.1 max, of 40 ms                      max well below 40
body-rate response: 70 ms delay + 28 ms lag = 0.098 s; the setting `delay` is 0.100 s
```

Records: `~/dsrl_rescue_flights/<time>-<label>/` with `flight.csv` (every step), `summary.json` and `node_params.json`.
`python3 scripts/plot_flight.py --latest ~/dsrl_rescue_flights` draws the newest.

If the measured response is more than 30 ms away from `delay`, run `python3 scripts/calibrate.py <flight>/flight.csv`
and put its numbers into the YAML.

## Without PX4

`ros2 run dsrl_rescue_bridge fake_px4 --config sitl_x500` stands in for PX4 on the same topics; start the node as above
in a second terminal. `--jumps 15:+6` adds a jump of the time sync.

## A tracker instead of virtual obstacles

```bash
ros2 run dsrl_rescue_bridge fake_tracker
ros2 launch dsrl_rescue_bridge rescue.launch.py config:=sitl_x500 hazards:=none hazard_tracker:=true
```

## If something is wrong

| Message | Meaning |
|---|---|
| `no odometry on /fmu/out/vehicle_odometry` | PX4 or the agent is not running, or was started with another `ROS_DOMAIN_ID` than this terminal |
| `no vehicle status on /fmu/out/vehicle_status_v1` | `px4_msgs` is from another PX4 release than the one running |
| `still waiting ... pre-flight checks FAIL` | PX4 says why in its own terminal or in QGroundControl |
| `not handing over: no plan can be certified from here` | a tree or obstacle is closer than about 1 m to the start point |
| `the thrust map saturates ...` | the vehicle cannot deliver 1.5 g. Fine for calm missions; see VEHICLE.md |
| `ModuleNotFoundError: dsrl_rescue` or `numba` | the node runs with another Python: `install/setup.sh --python <the one on the first line of install/dsrl_rescue_bridge/lib/dsrl_rescue_bridge/rescue_node>` |
| `option --editable not recognized` while building | setuptools 80 or newer with an older colcon: `pip install "setuptools<80"` |
