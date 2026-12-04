"""Household tasks built from the robot's atomic abilities, plus a runner that
executes one task at a time in the background and can be stopped at any point.

Every task is a generator: it yields short progress lines (sent to Telegram /
shown on the BCI screen) and may `return` a final message.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import threading
import traceback
from dataclasses import dataclass, field
from typing import Callable, Generator, Optional

from .robot import Cancelled, Robot, RobotError

Progress = Generator[str, None, Optional[str]]

TOY_BIN = "toy box"
USER_AREA = "user"


def tidy_toys(robot: Robot, area: str = "living room", container: Optional[str] = None, limit: int = 12) -> Progress:
    container = container or getattr(robot, "tray_name", TOY_BIN)
    yield f"Heading to the {area} to look for toys."
    robot.navigate(area)
    toys = robot.find("toys", area)
    if not toys:
        robot.say("No toys on the floor. All tidy!")
        return "Nothing to tidy: no toys found."
    done = []
    for obj in toys[:limit]:
        yield f"Picking up the {obj.name}…"
        robot.pick(obj)
        robot.place_in(container)
        done.append(obj.name)
    robot.say("All toys are put away.")
    return f"Done: put {len(done)} toy(s) in the {container}: {', '.join(done)}."


def fetch(robot: Robot, what: str, to: str = USER_AREA) -> Progress:
    yield f"Looking for the {what}…"
    found = robot.find(what)
    if not found:
        robot.say(f"Sorry, I could not find the {what}.")
        return f"Could not find the {what}."
    obj = found[0]
    if obj.area:
        yield f"Found the {obj.name} in the {obj.area}. Going to get it."
        robot.navigate(obj.area)
    robot.pick(obj)
    yield f"Got it. Bringing the {obj.name} to you."
    robot.navigate(to)
    robot.say(f"Here is your {obj.name}.")
    robot.hand_over()
    return f"Delivered the {obj.name}."


def go(robot: Robot, area: str) -> Progress:
    yield f"Moving to the {area}."
    robot.navigate(area)
    return f"Arrived at the {area}."


def come_to_user(robot: Robot, reason: str = "") -> Progress:
    yield "Coming to you."
    robot.navigate(USER_AREA)
    robot.say("I'm here. Help has been notified." if reason == "help" else "I'm here.")
    return "Arrived next to the user."


def dock(robot: Robot) -> Progress:
    yield "Returning to the charging dock."
    robot.dock()
    return "Docked."


def say(robot: Robot, text: str) -> Progress:
    robot.say(text)
    return f"Said: “{text}”"
    yield  # pragma: no cover  (makes this a generator)


TASKS: dict[str, Callable[..., Progress]] = {
    "tidy": tidy_toys,
    "fetch": fetch,
    "go": go,
    "come": come_to_user,
    "dock": dock,
    "say": say,
}
BUILTIN = frozenset(TASKS)


# ─── your own skills ────────────────────────────────────────────────────────
def register(name: str):
    """Decorator that adds a task, e.g.

        from hnbot.skills import register

        @register("patrol")
        def patrol(robot, rooms="living room,kitchen"):
            yield "Starting patrol."
            ...
            return "Patrol done."

    Load the file with `hnbot --skills my_skills.py ...` or HN_SKILLS=my_skills.py.
    """
    if not name.isidentifier():
        raise ValueError(f"skill name must be a simple word, got {name!r}")
    if name in BUILTIN:
        raise ValueError(f"'{name}' is a built-in task; pick another name")

    def deco(fn: Callable[..., Progress]) -> Callable[..., Progress]:
        TASKS[name] = fn
        return fn
    return deco


def load_plugins(spec: Optional[str] = None) -> list[str]:
    """Import skill files/modules (comma-separated paths or module names).
    Returns the names of tasks they added."""
    spec = spec if spec is not None else os.environ.get("HN_SKILLS", "")
    before = set(TASKS)
    for item in (x.strip() for x in spec.split(",")):
        if not item:
            continue
        if item.endswith(".py") or os.path.sep in item:
            path = os.path.abspath(os.path.expanduser(item))
            mod_name = "hnbot_plugin_" + os.path.splitext(os.path.basename(path))[0]
            sp = importlib.util.spec_from_file_location(mod_name, path)
            if sp is None or sp.loader is None:
                raise ImportError(f"cannot load skills from {item}")
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
        else:
            importlib.import_module(item)
    return sorted(set(TASKS) - before)


def parse_kwargs(words: list[str]) -> dict:
    """['rooms=kitchen,bedroom', 'look_for=shoes'] -> dict. Bare words become `text`."""
    kw, rest = {}, []
    for w in words:
        k, eq, v = w.partition("=")
        if eq and k.isidentifier():
            kw[k] = v
        else:
            rest.append(w)
    if rest:
        kw["text"] = " ".join(rest)
    return kw


@dataclass
class TaskRunner:
    """Runs one task at a time in a background thread."""

    robot: Robot
    on_event: Callable[[str, str], None] = lambda kind, text: None  # kind: progress|done|error|stopped
    _thread: Optional[threading.Thread] = field(default=None, init=False)
    _current: Optional[str] = field(default=None, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def busy(self) -> Optional[str]:
        return self._current

    def start(self, task: str, **kwargs) -> bool:
        if task not in TASKS:
            raise KeyError(task)
        with self._lock:
            if self._current:
                return False
            self._current = task
        self._thread = threading.Thread(target=self._run, args=(task, kwargs), daemon=True)
        self._thread.start()
        return True

    def _run(self, task: str, kwargs: dict):
        try:
            gen = TASKS[task](self.robot, **kwargs)
            while True:
                try:
                    self.on_event("progress", next(gen))
                except StopIteration as stop:
                    self.on_event("done", stop.value or "Done.")
                    break
        except Cancelled:
            self.on_event("stopped", "Stopped.")
        except RobotError as e:
            self.on_event("error", f"Could not finish: {e}")
        except Exception as e:  # never kill the bot thread
            traceback.print_exc()
            self.on_event("error", f"Unexpected error: {e}")
        finally:
            with self._lock:
                self._current = None

    def stop(self) -> None:
        """Always allowed: cancels the robot's motion immediately."""
        if self._current:
            self.robot.cancel()

    def wait(self, timeout: Optional[float] = None) -> None:
        if self._thread:
            self._thread.join(timeout)
