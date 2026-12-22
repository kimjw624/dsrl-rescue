"""Runs the node without an rclpy executor.

On a Raspberry Pi 4B the executor took three quarters of the node's CPU: every PX4 message and every timer rebuilt a
wait set in Python, 225 times a second, and control steps fell behind. This loop does the same work in one thread and
wakes about 50 times a second:

* Controller phase: after a control step it sleeps until shortly before the odometry stamps reach the next one, waits
  for that odometry message, reads the other topics and makes the step.
* Other phases: it wakes for the flight logic (control rate), the setpoint stream and the health check, and reads every
  topic then.
"""
from __future__ import annotations

from collections import deque
import gc
import statistics
import time

import numpy as np
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.signals import SignalHandlerGuardCondition


class PolledLoop:
    EARLY = 0.003          # wake this long before the predicted control step (at least half an odometry period)
    SLACK = 0.002          # timers due this soon run in the current pass

    def __init__(self, node) -> None:
        self.node = node
        find = lambda name: next(s for s in node.subscriptions if s.topic_name == name)
        self.odometry = find(node.topic["odometry"])
        self.others = [s for s in node.subscriptions if s is not self.odometry]
        self._set = rclpy_implementation.WaitSet(1, 1, 0, 0, 0, 0, node.context.handle)
        self._sigint = SignalHandlerGuardCondition(node.context)
        self._stamp = 0
        self._spacing: deque = deque(maxlen=50)       # of the odometry stamps [us]
        self.passes_ms: list[float] = []              # in the controller phase
        self.span: list[float] = []

    # ------------------------------------------------------------------ waiting and reading
    def _wait(self, timeout_s: float, odometry: bool) -> bool:
        """Sleep; with `odometry` also wake for an odometry message. False on Ctrl-C."""
        self._set.clear_entities()
        if odometry:
            self._set.add_subscription(self.odometry.handle)
        self._set.add_guard_condition(self._sigint.handle)
        self._set.wait(int(max(0.0, timeout_s) * 1e9))
        return self._sigint.handle.pointer not in (self._set.get_ready_entities("guard_condition") or [])

    @staticmethod
    def _take(sub) -> list:
        """All queued messages of a subscription, with their middleware info."""
        out = []
        while True:
            with sub.handle:
                got = sub.handle.take_message(sub.msg_type, sub.raw)
            if got is None:
                return out
            out.append(got)

    def _read_odometry(self) -> None:
        got = self._take(self.odometry)
        for msg, _ in got:
            step = int(msg.timestamp) - self._stamp
            if self._stamp and 0 < step < 200_000:
                self._spacing.append(step)
            self._stamp = int(msg.timestamp)
        if got:
            msg, info = got[-1]
            self.odometry.callback(msg)
            rx = info.get("received_timestamp", 0) if isinstance(info, dict) else 0
            if rx:                                    # when it arrived, not when this loop got round to it
                self.node.odom_mono = time.monotonic() - min(max(time.time() - rx * 1e-9, 0.0), 0.5)
            if len(self._spacing) >= 5:
                self.node.odom_period = statistics.median(self._spacing) * 1e-6

    def _read_others(self) -> None:
        for sub in self.others:
            for msg, _ in self._take(sub)[-1:]:       # state messages: only the newest counts
                sub.callback(msg)

    # ------------------------------------------------------------------ the loop
    def run(self) -> None:
        node, health = self.node, 5.0
        logic, stream = float(node.runtime.dt), 1.0 / node.p["setpoint_rate"]
        t_logic = t_stream = time.monotonic()
        t_health = t_logic + health
        later = lambda t, period, now: t + period if t + period > now else now + period      # no bursts after a stall
        gc.collect(); gc.freeze()                     # what exists now is never garbage: do not walk it every pass
        while node.context.ok() and not (node.done and node.p["exit_when_done"]):
            now, wake, policy = time.monotonic(), min(t_logic, t_stream, t_health), node.in_policy
            due = node.step_due() if policy else None
            early = max(self.EARLY, 0.5 * (node.odom_period or 0.0))
            if policy and (due is None or due - early <= now):
                ok = self._wait(min(wake - now, 0.02), odometry=True)
            else:
                ok = self._wait(min(wake, due - early if policy else wake, now + 0.1) - now, odometry=False)
            if not ok:
                return
            t0 = time.monotonic()
            self._read_odometry()
            stepped = node.control_step(self._read_others) if policy else False
            now = time.monotonic()
            if stepped:                               # the logic tick only watches here; the stream has nothing to add
                node.logic_tick()
                t_logic, t_stream = now + logic, max(t_stream, now + 1.5 * logic)
            elif now + self.SLACK >= t_logic:
                self._read_others()
                node.logic_tick()
                t_logic = later(t_logic, logic, now)
            if now + self.SLACK >= t_stream:
                node.stream_tick()
                t_stream = later(t_stream, stream, now)
            if now + self.SLACK >= t_health:
                node.health_tick()
                t_health = now + health
            if policy:
                self.span = [self.span[0] if self.span else t0, time.monotonic()]
                self.passes_ms.append(1e3 * (self.span[1] - t0))

    def summary(self) -> str:
        if not self.passes_ms:
            return "no passes"
        s, p = max(self.span[1] - self.span[0], 1e-6), np.array(self.passes_ms)
        return (f"{len(p) / s:.0f} wake-ups/s, a pass takes {np.median(p):.1f} ms median, {np.percentile(p, 95):.1f} p95, "
                f"{p.max():.1f} max")
