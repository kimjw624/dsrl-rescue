"""All settings of the unified filter. Units: m, s, rad, m/s^2. One control step = hold * dt."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class RescueConfig:
    # --- timing
    hold: int = 2                  # model steps per command (dt = 0.02 -> 40 ms control period)
    horizon: float = 1.0           # recovery rollout after the blended command [s]
    delay: float = 0.12            # D: command -> body-rate response, dead time + rate lag (calibrate_rescue.py) [s]
    hazard_latency: float = 0.05   # age of a hazard measurement when the filter reads it [s]
    # --- disturbance observer
    obs_gain: float = 2.0          # lambda_o [1/s]
    d_hat_max: float = 1.5         # cap on |d_hat|
    # --- uncertainty budget  w(tau) = w_floor + delta_v (1/lambda_o + D + tau), at most w_cap
    w_floor: float = 0.10          # model error the observer never removes (from flight residuals)
    delta_v: float = 0.20          # bound on |d'| [m/s^3]
    w_cap: float = 1.5
    x0_err: tuple = (0.06, 0.12, 0.02)    # error of the predicted state now: position, velocity, attitude
    tube_gain: float = 1.0         # gamma: calibrated on nonlinear replays (check_rescue.py)
    use_tube: bool = True          # False: the fixed margins of the flown filter (ablation)
    # --- clearances added to the drone radius
    margin: float = 0.05           # mu of every plan; also covers the ~1 % of plans that leave the tube
    fresh_margin: float = 0.05     # added to mu for blends with a task share (pure recoveries keep mu)
    fresh_margin_h: float = 0.10   # h_end: stopping margin such a blend must have left at its end
    fixed_margin: float = 0.10     # use_tube False: replaces the tube
    # --- moving obstacles (vertical cylinders)
    v_c: float = 1.0               # speed bound [m/s]
    a_c: float = 0.5               # acceleration bound [m/s^2]
    hazard_err: tuple = (0.05, 0.10)      # measurement error: position [m], velocity [m/s]
    # --- recovery family: (speed [m/s], angle [deg] from "straight away from the threat"), or with a third entry 1:
    #     the angle is taken from the direction to the target, so that this escape goes past the obstacle.
    #     The fastest entry must exceed v_c, or certificates are lost near a pursuer (checked below).
    variants: tuple = ((1.0, 0.0), (2.0, 60.0), (2.0, -60.0), (2.0, 0.0, 1), (2.0, 25.0, 1), (2.0, -25.0, 1))
    past_speed: float = 2.0        # escapes towards the target are never faster than this: the cruise speed of the task
                                   # (the simulator, the environment and the flight runtime fill it in) [m/s]
    free_margin: float = 0.5       # their angle counts from the free direction closest to the target: a ray that keeps
                                   # this much beyond the drone's circle to every tree; 0 = from the target itself [m]
    past_push: float = 0.5         # push_dist of these escapes
    tight_hover: bool = True       # a plan that ends in the hover reserves the room its remaining motion needs, not the
                                   # radius of the whole hover set
    per_step: int = 0              # recovery variants tried per control step: the one flown last and the next others in
                                   # turn, so that a slow computer still uses the whole family; 0 = all of them
    react: float = 0.10            # attitude reaction time in the stopping margin (NOT the delay D) [s]
    a_evade: float = 1.5           # deceleration credited in the stopping margin
    a_evade_min: float = 0.3       # below this the braking end is refused
    tilt_max_deg: float = 15.0     # tilt limit of the reflex
    k_vel: float = 2.0             # reflex gains: velocity, attitude, yaw [1/s]
    k_att: float = 5.0
    k_yaw: float = 3.0
    push_dist: float = 1.5         # static obstacles closer than this to the hover point bend the escape
    z_min_escape: float = 1.0      # the escape climbs to at least this above the floor
    h_on: float = 0.5              # reflex weight 1 below ...
    h_off: float = 2.0             # ... 0 above
    # --- blending
    blends: tuple = (1.0, 0.75, 0.5, 0.25, 0.0)
    # The five below only choose among certified candidates: they shape the flight, not the guarantee.
    fade_off: float = 0.0          # task share allowed <= clip(h / fade_off, 0, 1), h: stopping margin now; 0 = off
    fade_slack: float = 0.3        # task share allowed <= clip(slack / fade_slack, 0, 1), slack: room [m] that the
                                   # candidate's own certified trajectory keeps beyond tube and margins; 0 = off
    rise: float = 0.05             # the task share may grow by this much per control step (it may fall at once)
    ahead: float = 0.3             # preference for the escapes that go past the obstacle, in the same units as `stay`
    stay: float = 0.2              # preference for the recovery variant flown last (in units of the scaled command)
    obstacle_range: float = 5.0    # what the learned hover policy sees
    z_max: float = 10.0            # ceiling

    def __post_init__(self):
        for f in ("x0_err", "hazard_err", "blends"):
            object.__setattr__(self, f, tuple(float(v) for v in getattr(self, f)))
        object.__setattr__(self, "variants", tuple((float(e[0]), float(e[1]), float(e[2]) if len(e) > 2 else 0.0) for e in self.variants))
        if self.blends[-1] != 0.0 or list(self.blends) != sorted(self.blends, reverse=True):
            raise ValueError("blends must fall from the task command (1) to pure recovery (0)")
        if max((v[0] for v in self.variants if not v[2]), default=0.0) <= self.v_c:
            raise ValueError("the fastest recovery that flies away must be faster than the hazard speed bound v_c")

    @classmethod
    def from_dict(cls, d: dict | None) -> "RescueConfig":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown rescue settings {sorted(unknown)}")
        return cls(**d)

    def as_dict(self) -> dict:
        return asdict(self)

    def w_bar(self, tau: float) -> float:
        """Velocity-channel residual at look-ahead tau from the predicted state."""
        age = 1.0 / self.obs_gain + self.delay + tau
        return min(self.w_floor + self.delta_v * age, self.w_cap)
