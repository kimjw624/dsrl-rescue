"""Settings of one flight: RuntimeConfig (mission, vehicle, filter), FlightConfig (flight logic), NodeConfig (ROS node).
A YAML file in ros2/dsrl_rescue_bridge/config/ holds them under the names used here, and the same file drives the ROS
node and the offline rehearsal (scripts/rehearse.py --config ...). `filter` takes any setting of dsrl_rescue/config.py."""
from __future__ import annotations

from dataclasses import dataclass, fields
import json
import os
from pathlib import Path

import numpy as np

from dsrl_rescue import DATA
from dsrl_rescue.config import RescueConfig


@dataclass
class RuntimeConfig:
    # --- what is learned
    policy: str = "hover_td3_w128"        # learned hover policy: a folder in dsrl_rescue/data, or a path
    # --- the task (task frame: origin at the take-off point, x east, y north, z up) [m]
    target: str = "8.0,0.0"               # "x,y"
    trees: str = ""                       # "x,y,radius;x,y,radius;..."
    hazards: str = ""                     # virtual moving obstacles "x0,y0,x1,y1,period,radius;...": back and forth
    hazard_tracker: bool = False          # moving obstacles come from a tracker (RescueRuntime.set_hazards) instead
    flight_height: float = 1.5            # height of the hand-over point and of the course
    goal_radius: float = 0.5              # "target reached": horizontal distance
    # --- the task policy
    task_policy: str = "straight"         # straight: at the target, the filter alone goes round; search: free heading; plan: free
                                          # heading that predicts moving obstacles and also steers the escapes; or a trained
                                          # policy: a folder in dsrl_rescue/data, or a path (training/README.md, Phase II)
    search_margin: float = 1.0            # search: clearance of the heading rays from the trees
    cruise: float = 1.0                   # [m/s]
    sensing_range: float = 6.0            # a tree is known once its surface is this close
    # --- the vehicle
    delay: float = 0.12                   # D: command -> body-rate response, dead time + lag (scripts/calibrate.py) [s]
    drone_radius: float = 0.35            # radius of the circle around the rotors that must stay clear
    # --- the filter
    filter: str = ""                      # JSON with any other RescueConfig settings, e.g. '{"v_c": 0.6}'
    # --- compute
    process: bool = False                 # controller in its own process: no GIL shared with the ROS node
    worker_cpu: int = -1                  # process: pin it to this core (-1: no)

    def filter_config(self) -> RescueConfig:
        over = json.loads(self.filter) if self.filter.strip() else {}
        if not isinstance(over, dict) or "delay" in over:
            raise ValueError("filter must be a JSON object, and the delay goes into the setting `delay`")
        return RescueConfig.from_dict({**over, "delay": self.delay})

    def layout(self) -> tuple[np.ndarray, np.ndarray]:
        """trees (M, 4) x, y, radius, present and target (3,)"""
        trees = rows(self.trees, 3, "trees", "x,y,radius")
        target = rows(self.target, 2, "target", "x,y")
        if len(target) != 1:
            raise ValueError("give one target 'x,y'")
        return np.c_[trees, np.ones(len(trees))], np.r_[target[0], float(self.flight_height)]


@dataclass
class FlightConfig:
    # --- before the hand-over (the autopilot's position control flies)
    boot_time: float = 2.0                # setpoints must stream this long before offboard is requested [s]
    ground_spread_tol: float = 0.10       # standing still: position samples over boot_time stay within this [m]
    max_prearm_tilt_deg: float = 30.0     # refuse to arm a vehicle that lies on its side
    takeoff_tol: float = 0.3              # reached the height [m]
    start_pos_tol: float = 0.15           # hand-over gates: position [m], speed [m/s], tilt [deg] ...
    start_speed_tol: float = 0.15
    start_tilt_tol_deg: float = 5.0
    settle_time: float = 8.0              # ... held this long [s]
    start_timeout: float = 40.0           # give up and land: longest climb, and longest wait for the hand-over [s]
    # --- end of the controller phase
    arrive_speed: float = 0.25            # inside goal_radius and slower than this [m/s]
    policy_timeout: float = 60.0          # longest controller phase [s]
    end_hold_time: float = 3.0            # hover there, then land [s]
    # --- aborts: back to the autopilot's position hold where the vehicle is, then land
    contact_abort: bool = True            # the drone's circle touches a tree or a moving obstacle
    tilt_abort_deg: float = 35.0
    max_speed: float = 2.5                # [m/s]; above the fastest escape
    min_height: float = 0.3               # above the take-off point [m]
    recover_time: float = 3.0             # hover this long after an abort, then land [s]
    log_dir: str = ""                     # flight.csv and summary.json go here (empty: no files)


@dataclass
class NodeConfig:
    """What only the ROS node needs."""
    # --- thrust acceleration -> PX4's normalized thrust (dsrl_rescue/deploy/thrust.py)
    thrust_model: str = "linear"          # linear: a = g T / hover_thrust; quadratic: a = k2 T^2 + k1 T + k0
    hover_thrust: float = 0.5
    thrust_k2: float = 0.0
    thrust_k1: float = 0.0
    thrust_k0: float = 0.0
    thrust_min: float = 0.02
    thrust_max: float = 1.0
    # --- link to PX4
    setpoint_rate: float = 25.0           # offboard stream while no control step publishes [Hz]
    odom_timeout: float = 0.3             # stale odometry in the controller phase: abort [s]
    hazard_topic: str = "/rescue/hazards" # for hazard_tracker: true
    bridge_cpu: int = -1                  # pin the node to this core (-1: no)
    # --- records
    log_root: str = "~/dsrl_rescue_flights"   # each flight gets <log_root>/<time>-<label>/ (empty: no records)
    label: str = "flight"
    exit_when_done: bool = True


def defaults() -> dict:
    """Every setting with its default."""
    return {f.name: f.default for c in (RuntimeConfig, FlightConfig, NodeConfig) for f in fields(c) if f.name != "log_dir"}


def merge(params: dict, changes: dict) -> dict:
    """The settings of a YAML with changes given as text (`none`: empty), each in the type of its default. A name that
    does not exist is an error: ROS would ignore it silently."""
    known = defaults()
    unknown = sorted(k for k in {**params, **changes} if k not in known and not k.startswith("topic_"))
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(unknown)}")
    text = {k: "" if str(v).strip().lower() == "none" else v for k, v in changes.items()}
    return {k: coerce(v, known.get(k, ""), k) for k, v in {**params, **text}.items()}


def rows(text: str, n: int, name: str, form: str) -> np.ndarray:
    out = [[float(v) for v in item.split(",")] for item in str(text).split(";") if item.strip()]
    if any(len(r) != n for r in out):
        raise ValueError(f"{name} must be '{form};...', got '{text}'")
    return np.array(out, float).reshape(-1, n)


def coerce(value, default, name: str):
    """A setting given as text (command line, launch argument) in the type of its default."""
    try:
        if isinstance(default, bool):
            text = str(value).strip().lower()
            if text in ("true", "1", "yes", "on"):
                return True
            if text in ("false", "0", "no", "off"):
                return False
            raise ValueError("not a boolean")
        if isinstance(default, (int, float)):
            if isinstance(value, bool) or (isinstance(default, int) and not float(value).is_integer()):
                raise ValueError("wrong kind of number")
            return type(default)(float(value))
        return str(value).strip()
    except (TypeError, ValueError) as e:
        raise ValueError(f"setting '{name}': cannot read {value!r} as {type(default).__name__} ({e})") from e


def build(cls, values: dict):
    """cls from the entries of `values` that are its fields."""
    return cls(**{f.name: coerce(values[f.name], f.default, f.name) for f in fields(cls) if f.name in values})


def read_yaml(path: str | Path) -> dict:
    """The parameters of a ROS parameter file with one node in it."""
    import yaml
    doc = yaml.safe_load(Path(path).expanduser().read_text())
    return dict(next(iter(doc.values()))["ros__parameters"])


def policy_folder(name: str, file: str = "backup.json") -> Path:
    p = Path(name).expanduser()
    for q in (p, DATA / p):
        if (q / file).exists():
            return q
    raise FileNotFoundError(f"no learned {'hover' if file == 'backup.json' else 'task'} policy '{name}' (looked for {file} in {p} and {DATA / p})")


def pin(cpu: int) -> str:
    """Pin every thread of this process to a core (< 0: leave it). A core that does not exist here is no reason not to
    fly. Returns what was done, for the log."""
    if cpu < 0 or not hasattr(os, "sched_setaffinity"):
        return "not pinned to a core"
    try:
        for tid in os.listdir("/proc/self/task"):
            os.sched_setaffinity(int(tid), {cpu})
        return f"pinned to core {cpu}"
    except OSError as e:
        return f"NOT pinned: core {cpu} cannot be used here ({e.strerror}; available: {sorted(os.sched_getaffinity(0))})"
