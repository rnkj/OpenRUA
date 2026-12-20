"""Free-running clock: the world runs with the wall clock once started.

Added in the ``free-running`` fork of OpenRUA 0.33.3 (not part of the
upstream release). ``protocol.clock.mode: free_running`` selects it; the
paused mainline never constructs anything here.

Semantics:

- Before the start, the world is paused exactly as in the mainline:
  observation never advances it. The episode starts at the first of
  (a) a call of the start service, (b) any motion command (trajectory,
  twist, gripper); a command that starts the episode is then executed.
- After the start, the sim-owner loop advances one control step each
  time the wall clock passes the next step's due time, whether or not a
  command is running: with no command the arm holds its last target.
- A lag beyond ``max_lag_steps`` is not caught up: the reference moves
  forward and the skipped steps are recorded as slip, so the world never
  fast-forwards to make up for a slow render.
- ``pause``/``resume`` stop and restart the wall reference (a quota
  suspension, the end of the operator); paused time is not owed.

Everything is recorded to ``clock.jsonl`` beside the resolved config, on
the host side of the mount; the agent's sandbox never sees it. One line
per step (``{"s": step, "w": wall}``) and one line per event.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

START_SERVICE = "/episode/start"
MAX_LAG_S = 0.5  # lag beyond this is slip, not catch-up
FLUSH_PERIOD_S = 1.0


class FreeClock:
    """Wall-clock pacing state; touched only on the sim-owner thread."""

    def __init__(self, control_dt: float, record_path: str | Path | None):
        self.dt = float(control_dt)
        self.max_lag_steps = max(1, round(MAX_LAG_S / self.dt))
        self.started = False
        self.running = False
        self.trigger: str | None = None
        self.steps = 0          # steps since the start
        self.slip_steps = 0     # steps skipped instead of caught up
        self.max_lag_s = 0.0
        self._ref = 0.0         # wall time at which step 0 was due
        self._paused_at = None
        self._paused_s = 0.0
        self._start_wall = None
        self._next_cmd_id = 0
        self._file = open(record_path, "a") if record_path else None
        self._last_flush = time.time()

    # --------------------------------------------------------------- record
    def _write(self, obj: dict) -> None:
        if self._file is None:
            return
        self._file.write(json.dumps(obj) + "\n")
        now = time.time()
        if now - self._last_flush >= FLUSH_PERIOD_S:
            self._file.flush()
            self._last_flush = now

    def event(self, ev: str, **fields) -> None:
        self._write({"ev": ev, "w": time.time(), "s": self.steps, **fields})

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    # ---------------------------------------------------------------- state
    def start(self, trigger: str) -> bool:
        """Start the episode; False when it had already started."""
        if self.started:
            return False
        self.started = self.running = True
        self.trigger = trigger
        self._start_wall = self._ref = time.time()
        self.event("start", trigger=trigger)
        self.flush()
        return True

    def pause(self, reason: str) -> None:
        if not self.running:
            return
        self.running = False
        self._paused_at = time.time()
        self.event("pause", reason=reason)
        self.flush()

    def resume(self, reason: str) -> None:
        if not self.started or self.running:
            return
        gap = time.time() - self._paused_at
        self._paused_s += gap
        self._ref += gap
        self.running = True
        self._paused_at = None
        self.event("resume", reason=reason, paused_s=round(gap, 3))
        self.flush()

    def due(self) -> int:
        """Steps owed now (0 when not running). Applies slip first."""
        if not self.running:
            return 0
        owed = int((time.time() - self._ref) / self.dt) + 1 - self.steps
        if owed > self.max_lag_steps:
            skipped = owed - 1
            self._ref += skipped * self.dt
            self.slip_steps += skipped
            self.event("slip", steps=skipped)
            owed = 1
        return max(0, owed)

    def seconds_to_next(self) -> float:
        if not self.running:
            return 0.1
        return max(0.0, self._ref + self.steps * self.dt - time.time())

    def stepped(self) -> None:
        """Account one step just taken."""
        lag = time.time() - (self._ref + self.steps * self.dt)
        self.max_lag_s = max(self.max_lag_s, lag)
        self.steps += 1
        self._write({"s": self.steps, "w": time.time()})

    def command_begin(self, kind: str) -> int:
        self._next_cmd_id += 1
        self.event("cmd_begin", id=self._next_cmd_id, kind=kind)
        return self._next_cmd_id

    def command_end(self, cmd_id: int, status: str) -> None:
        self.event("cmd_end", id=cmd_id, status=status)

    def summary(self) -> dict:
        """Totals for result.json."""
        wall = None
        if self._start_wall is not None:
            end = self._paused_at if not self.running else time.time()
            wall = end - self._start_wall - self._paused_s
        sim = self.steps * self.dt
        return {
            "mode": "free_running",
            "started": self.started,
            "start_trigger": self.trigger,
            "start_wall_unix": self._start_wall,
            "steps_since_start": self.steps,
            "sim_seconds_since_start": round(sim, 3),
            "wall_seconds_running": None if wall is None else round(wall, 3),
            "paused_seconds": round(self._paused_s, 3),
            "real_time_factor": (round(sim / wall, 4) if wall else None),
            "slip_steps": self.slip_steps,
            "max_lag_s": round(self.max_lag_s, 3),
        }
