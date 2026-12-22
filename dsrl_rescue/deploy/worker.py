"""The controller in its own process (setting `process: true`).

Inside the ROS node the control step shares Python's global lock with the message handling: a step of 8 ms took
23-32 ms on a Raspberry Pi 4B. Here it has an interpreter and, with `worker_cpu`, a core of its own; the node sends the
state through a pipe and waits for the command. The worker is a fresh interpreter (``python -m
dsrl_rescue.deploy.worker``) that ends when the pipe closes. If it dies or does not answer in time, the call raises,
and the flight logic goes back to the autopilot's position hold.
"""
from __future__ import annotations

from dataclasses import asdict
from multiprocessing.connection import Connection
import os
import subprocess
import sys
import time

import numpy as np

STEP_TIMEOUT, CALL_TIMEOUT = 0.3, 10.0        # [s] longest wait for a control step, for any other answer
CONSTANTS = ("dt", "start_state", "target", "trees", "label")
STATE = ("d_hat", "goal_entered_t")


class RuntimeProcess:
    """Same interface as RescueRuntime; every call is forwarded to one in the worker."""

    def __init__(self, cfg, *, logger=None, start_timeout: float = 180.0) -> None:
        self.cfg, self._log, self._gone = cfg, logger, ""
        p_rd, c_wr = os.pipe()                       # parent reads  <- child writes
        c_rd, p_wr = os.pipe()                       # child reads   <- parent writes
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        self._proc = subprocess.Popen([sys.executable, "-m", "dsrl_rescue.deploy.worker", str(c_rd), str(c_wr)],
                                      pass_fds=(c_rd, c_wr), env=env, close_fds=True)
        os.close(c_rd); os.close(c_wr)
        self._in, self._out = Connection(p_rd), Connection(p_wr)
        try:
            self._description = self._call("init", asdict(cfg), timeout=start_timeout)
        except RuntimeError:
            self.close()
            raise

    def _call(self, name: str, *args, timeout: float = CALL_TIMEOUT):
        if self._gone:
            raise RuntimeError(self._gone)
        try:
            self._out.send((name, args))
            if not self._in.poll(timeout):
                raise TimeoutError(f"no answer to {name} within {timeout:g} s")
            ok, result, attributes, logs = self._in.recv()
        except (EOFError, OSError) as e:                             # TimeoutError is an OSError
            self._gone = f"the controller process is gone ({type(e).__name__} {e})"      # a late answer would be the wrong one
            raise RuntimeError(self._gone) from e
        for level, msg in logs:
            print(msg) if self._log is None else getattr(self._log, level)(msg)
        if not ok:
            raise RuntimeError(f"controller process, {name}: {result}")
        self.__dict__.update(attributes)
        return result

    def describe(self) -> dict:
        return self._description                                     # constant; still there when the process is not

    def reset(self) -> None:
        self._call("reset")

    def reset_observer(self, x) -> None:
        self._call("reset_observer", np.asarray(x, float))

    def observe(self, x, a_thrust: float, dt: float) -> None:
        self._call("observe", np.asarray(x, float), float(a_thrust), float(dt))

    def clearance(self, x) -> float:
        return self._call("clearance", np.asarray(x, float))

    def ready(self, x) -> tuple[bool, str]:
        return self._call("ready", np.asarray(x, float))

    def set_hazards(self, hazards, age: float = 0.0) -> None:
        self._call("set_hazards", np.asarray(hazards, float), float(age))

    def act(self, x, t: float):
        t0 = time.perf_counter()
        out = self._call("act", np.asarray(x, float), float(t), timeout=STEP_TIMEOUT)
        out.info["compute_ms"] = 1e3 * out.latency_s                 # the worker's own time
        out.latency_s = time.perf_counter() - t0                     # what the caller waited
        return out

    def close(self) -> None:
        for c in (getattr(self, "_out", None), getattr(self, "_in", None)):
            try:
                if c is not None:
                    c.close()
            except OSError:
                pass
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------- the worker
class _Log:
    def __init__(self) -> None:
        self.lines: list = []

    def info(self, msg) -> None:
        self.lines.append(("info", str(msg)))

    def warning(self, msg) -> None:
        self.lines.append(("warning", str(msg)))

    def take(self) -> list:
        out, self.lines = self.lines, []
        return out


def _serve(fd_in: int, fd_out: int) -> None:
    import resource
    import traceback
    conn_in, conn_out, log, rt = Connection(fd_in), Connection(fd_out), _Log(), None
    while True:
        try:
            name, args = conn_in.recv()
        except (EOFError, OSError):
            return
        try:
            attributes, result = {}, None
            if name == "init":
                from dsrl_rescue.deploy.runtime import RescueRuntime
                from dsrl_rescue.deploy.settings import RuntimeConfig, pin
                cfg = RuntimeConfig(**{**args[0], "process": False})
                log.info(f"controller process: pid {os.getpid()}, {pin(cfg.worker_cpu)}")
                rt = RescueRuntime(cfg, logger=log)
                attributes = {k: getattr(rt, k) for k in CONSTANTS if hasattr(rt, k)}
                attributes["m"], result = rt.m, rt.describe()
            else:
                result = getattr(rt, name)(*args)
            use = resource.getrusage(resource.RUSAGE_SELF)
            attributes.update({k: getattr(rt, k) for k in STATE}, cpu_s=use.ru_utime + use.ru_stime)
            conn_out.send((True, result, attributes, log.take()))
        except Exception as exc:                                      # report it and keep serving: the caller decides
            conn_out.send((False, f"{exc!r}\n{traceback.format_exc()}", {}, log.take()))


if __name__ == "__main__":
    _serve(int(sys.argv[1]), int(sys.argv[2]))
