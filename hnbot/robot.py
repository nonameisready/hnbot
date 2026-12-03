"""Robot backends.

`Robot` is the small surface every app in this package uses. Two backends:

* `SimRobot`   - an in-memory household, so everything runs and is testable
                 without hardware (and makes nice demo recordings).
* `BajieRos`   - the real ECOVACS Bajie over ROS 2 (see bajie_ros.py), built
                 from the official ecovacs-bajie-rosmsg interfaces and SOP.
"""
from __future__ import annotations

import os
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Optional


class RobotError(RuntimeError):
    pass


class Cancelled(RobotError):
    pass


@dataclass
class Seen:
    """An object the robot found."""
    name: str
    area: str
    ref: Any = None  # backend handle (SDK object id / pose)


class Robot:
    """Interface. All methods block until the action finishes."""

    name = "robot"

    def status(self) -> dict: ...
    def navigate(self, area: str) -> None: ...
    def find(self, what: str, area: Optional[str] = None) -> list[Seen]: ...
    def pick(self, obj: Seen) -> None: ...
    def place_in(self, container: str) -> None: ...
    def hand_over(self) -> None: ...
    def photo(self) -> bytes: ...  # PNG or JPEG bytes
    def say(self, text: str) -> None: ...
    def dock(self) -> None: ...
    def cancel(self) -> None: ...


# ─── Simulator ──────────────────────────────────────────────────────────────
@dataclass
class _Item:
    name: str
    kind: str
    area: str


def _png(rgb: tuple[int, int, int], w: int = 64, h: int = 48) -> bytes:
    """A tiny solid-colour PNG (stdlib only) used as the simulator's camera."""
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@dataclass
class SimRobot(Robot):
    """A pretend home. `step` seconds per action keeps demos watchable."""

    step: float = 0.0
    name: str = "sim-bajie"
    area: str = "dock"
    battery: int = 87
    holding: Optional[str] = None
    log: list[str] = field(default_factory=list)
    items: list[_Item] = field(default_factory=lambda: [
        _Item("toy car", "toy", "living room"),
        _Item("plush dog", "toy", "living room"),
        _Item("building block", "toy", "living room"),
        _Item("water bottle", "bottle", "kitchen"),
        _Item("remote control", "remote", "living room"),
        _Item("glasses", "glasses", "bedroom"),
    ])
    areas: tuple[str, ...] = ("living room", "kitchen", "bedroom", "dock", "user")

    def __post_init__(self):
        self._cancel = threading.Event()

    # helpers
    def _act(self, msg: str):
        if self._cancel.is_set():
            self._cancel.clear()
            raise Cancelled("stopped")
        self.log.append(msg)
        if self.step:
            time.sleep(self.step)

    def _match(self, what: str, it: _Item) -> bool:
        w = what.lower().strip()
        if w in ("toy", "toys"):
            return it.kind == "toy"
        return w in it.name or it.name in w or w == it.kind

    # interface
    def status(self) -> dict:
        return {"robot": self.name, "area": self.area, "battery": self.battery,
                "holding": self.holding, "mode": "simulator"}

    def navigate(self, area: str) -> None:
        area = area.lower().strip()
        if area not in self.areas:
            raise RobotError(f"unknown area '{area}' (known: {', '.join(self.areas)})")
        self._act(f"navigate {area}")
        self.area = area

    def find(self, what: str, area: Optional[str] = None) -> list[Seen]:
        self._act(f"find {what}")
        return [Seen(it.name, it.area, it) for it in self.items
                if self._match(what, it) and (area is None or it.area == area)]

    def pick(self, obj: Seen) -> None:
        if self.holding:
            raise RobotError(f"already holding {self.holding}")
        it = obj.ref
        if it not in self.items:
            raise RobotError(f"{obj.name} is gone")
        if self.area != it.area:
            self.navigate(it.area)
        self._act(f"pick {it.name}")
        self.items.remove(it)
        self.holding = it.name

    def place_in(self, container: str) -> None:
        if not self.holding:
            raise RobotError("nothing in the gripper")
        self._act(f"place {self.holding} in {container}")
        self.holding = None

    def hand_over(self) -> None:
        if not self.holding:
            raise RobotError("nothing in the gripper")
        self._act(f"hand over {self.holding}")
        self.holding = None

    def photo(self) -> bytes:
        self._act("photo")
        return _png((20, 30, 60))

    def say(self, text: str) -> None:
        self._act(f"say {text}")

    def dock(self) -> None:
        self.navigate("dock")

    def cancel(self) -> None:
        self._cancel.set()


def make_robot(kind: Optional[str] = None, **kw) -> Robot:
    kind = (kind or os.environ.get("HN_ROBOT", "sim")).lower()
    if kind == "sim":
        return SimRobot(step=float(os.environ.get("HN_SIM_STEP", kw.pop("step", 0.6))))
    if kind == "bajie":
        from .bajie_ros import BajieRos
        return BajieRos(**kw)
    raise RobotError(f"unknown robot '{kind}' (use sim or bajie)")
