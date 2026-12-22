"""Keep PX4 message timestamps on one continuous clock across uXRCE-DDS time-sync resets.

What happens without it (Gazebo SITL, 2026-11-18, three policy flights aborted this way): PX4's DDS client
keeps its clock in step with the agent's (the computer's wall clock). When the simulation's real-time
factor wanders, that time sync declares a jump ("[timesync] time jump detected. Resetting time
synchroniser") and, while it re-converges, PX4 stamps a few outgoing messages in the agent's clock
(Unix time, ~1.79e9 s) instead of its own (seconds since PX4 started). The next message is back on
PX4's clock, i.e. 1.79e9 s "earlier", and an earlier bridge took that as an autopilot restart and
aborted, although the vehicle and its estimate were fine.

Leaps of a few tenths of a second happen as well, when the sync corrects its offset (PX4 v1.17 with the built-in
simulator, 2026-12-23: +0.36 s once per flight). They look like a gap in the odometry, but no time has passed: an
observer that integrates over them gets a wrong push estimate.

``StampGuard`` maps one topic's stamps onto a continuous clock: ordinary steps pass through unchanged (apart from a
constant offset after a jump). Two things are a change of time base, after which the mapped clock continues from
where it was: a step back by more than ``max_back_s``, and a stamp that is ahead of the computer's clock by more than
``slack_s`` compared with the last ``window_s`` seconds. Late messages are never ahead, so a stall is not a jump.
No ROS imports: the logic is tested on its own.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class StampJump:
    wall_s: float
    raw_step_s: float     # the step in the raw stamps that was absorbed


@dataclass
class StampGuard:
    max_back_s: float = 0.05     # further back is not just two messages in the wrong order
    slack_s: float = 0.15        # stamps this far ahead of the computer's clock are not believed ...
    max_rtf: float = 3.0         # ... unless a simulation of up to this speed explains it
    window_s: float = 2.0
    offset_us: int = 0
    last_raw_us: int | None = None
    last_out_us: int | None = None
    last_wall_s: float | None = None
    jumps: list[StampJump] = field(default_factory=list)
    _lead: deque = field(default_factory=deque)      # (wall time, mapped stamp - wall time), falling: the first is the largest

    def __call__(self, raw_us: int, wall_s: float) -> tuple[int, StampJump | None]:
        """Mapped stamp for a raw one, and the jump if one was absorbed."""
        raw_us = int(raw_us)
        if raw_us <= 0:
            return raw_us, None
        if self.last_out_us is None:
            self.last_raw_us, self.last_out_us, self.last_wall_s = raw_us, raw_us, wall_s
            self._lead.append((wall_s, raw_us * 1e-6 - wall_s))
            return raw_us, None
        elapsed = max(0.0, wall_s - (self.last_wall_s if self.last_wall_s is not None else wall_s))
        step_us = raw_us - self.last_raw_us
        while len(self._lead) > 1 and self._lead[0][0] < wall_s - self.window_s:
            self._lead.popleft()
        ahead = (raw_us + self.offset_us) * 1e-6 - wall_s - self._lead[0][1]
        jump = None
        if step_us < -int(self.max_back_s * 1e6) or ahead > self.slack_s + (self.max_rtf - 1.0) * elapsed:
            # a new time base: continue the mapped clock by (at most 0.1 s of) the wall time that passed
            cont_us = self.last_out_us + int(min(elapsed, 0.1) * 1e6)
            self.offset_us = cont_us - raw_us
            jump = StampJump(wall_s=wall_s, raw_step_s=step_us * 1e-6)
            self.jumps.append(jump)
        out = raw_us + self.offset_us
        lead = out * 1e-6 - wall_s
        while self._lead and self._lead[-1][1] <= lead:
            self._lead.pop()
        self._lead.append((wall_s, lead))
        self.last_raw_us, self.last_wall_s = raw_us, wall_s
        self.last_out_us = max(self.last_out_us, out)
        return out, jump
