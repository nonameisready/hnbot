"""BCI → robot bridge.

Four flickering tiles, four commands. Look at a tile for ~2-3 s and the robot
acts. STOP is always honoured, even while a task is running; every other
command is ignored while the robot is busy.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..robot import Robot
from ..skills import TaskRunner
from .ssvep import Decider, SSVEPClassifier
from .stream import Source


@dataclass
class Command:
    label: str
    icon: str
    action: str          # task name in skills.TASKS, or "stop"
    args: dict = field(default_factory=dict)
    alert: Optional[str] = None  # also send this text to the caregiver (Telegram)


# Frequencies are exact divisors of a 60 Hz screen (60/8, 60/7, 60/5, 60/4) so
# frame-locked flicker is clean, and they stay clear of the ~10 Hz alpha rhythm.
DEFAULT_FREQS = (7.5, 8.57, 12.0, 15.0)
DEFAULT_COMMANDS = (
    Command("Water", "💧", "fetch", {"what": "water bottle"}),
    Command("Tidy up", "🧸", "tidy"),
    Command("Help", "🆘", "come", {"reason": "help"}, alert="🆘 HELP requested via brain-computer interface."),
    Command("STOP", "⏹", "stop"),
)


class BCIBridge:
    def __init__(self, source: Source, robot: Robot, freqs=DEFAULT_FREQS, commands=DEFAULT_COMMANDS,
                 window_s: float = 2.0, step_s: float = 0.25, decider: Optional[Decider] = None,
                 notify: Optional[Callable[[str], None]] = None):
        assert len(freqs) == len(commands)
        self.source, self.robot = source, robot
        self.freqs, self.commands = tuple(freqs), tuple(commands)
        self.clf = SSVEPClassifier(self.freqs, source.fs, window_s)
        self.decider = decider or Decider()
        self.step_s = step_s
        self.notify = notify or (lambda text: None)
        self.runner = TaskRunner(robot, on_event=self._on_task)
        self.state = {"scores": [0.0] * len(freqs), "best": None, "fired": None, "fired_at": 0.0,
                      "task": None, "log": [], "running": False}
        self._stop = threading.Event()
        self._lock = threading.Lock()

    # ── events ──
    def _log(self, text: str):
        with self._lock:
            self.state["log"] = (self.state["log"] + [f"{time.strftime('%H:%M:%S')} {text}"])[-12:]

    def _on_task(self, kind: str, text: str):
        self._log(text)
        if kind in ("done", "error", "stopped"):
            self.notify(f"🧠 BCI task: {text}")

    def fire(self, idx: int) -> str:
        cmd = self.commands[idx]
        with self._lock:
            self.state["fired"], self.state["fired_at"] = idx, time.time()
        if cmd.alert:
            self.notify(cmd.alert)
        if cmd.action == "stop":
            self.runner.stop()
            self._log("⏹ STOP")
            return "stop"
        if self.runner.busy:
            self._log(f"ignored {cmd.label}: busy with {self.runner.busy}")
            return "busy"
        self.runner.start(cmd.action, **cmd.args)
        self._log(f"{cmd.icon} {cmd.label}")
        return "started"

    # ── loop ──
    def step(self, now: Optional[float] = None) -> Optional[int]:
        win = self.source.window(self.clf.n)
        if win is None:
            return None
        best, scores = self.clf.classify(win)
        fired = self.decider.update(scores, time.monotonic() if now is None else now)
        with self._lock:
            self.state["scores"] = [round(float(s), 3) for s in scores]
            self.state["best"] = best
            self.state["task"] = self.runner.busy
        if fired is not None:
            self.fire(fired)
        return fired

    def run(self):
        self.source.start()
        self.state["running"] = True
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                try:
                    self.step()
                except Exception as e:  # keep the loop alive; show the error
                    self._log(f"error: {e}")
                self._stop.wait(max(0.0, self.step_s - (time.monotonic() - t0)))
        finally:
            self.state["running"] = False
            self.source.stop()

    def shutdown(self):
        self._stop.set()

    def snapshot(self) -> dict:
        with self._lock:
            s = dict(self.state)
            s["log"] = list(s["log"])
        s["robot"] = self.robot.status()
        return s
