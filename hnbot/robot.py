"""Robot backends.

`Robot` is the small surface every app in this package uses. Two backends:

* `SimRobot`   - an in-memory household, so everything runs and is testable
                 without hardware (and makes nice demo recordings).
* `BajieRobot` - the real ECOVACS Bajie, through the official Python SDK you
                 download from the Bajie developer platform.

The official SDK exposes 45 "atomic abilities" named eco_* (eco_findObject,
eco_pick, eco_place_in, eco_navigateToSemanticArea, ...). Their exact Python
signatures are only in the SDK package itself, so every call goes through the
single table `BAJIE_CALLS` below. When you first connect to a real robot,
check that table against the SDK docs; nothing else needs to change.
"""
from __future__ import annotations

import importlib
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


# ─── Real robot ─────────────────────────────────────────────────────────────
# One row per Robot method: (SDK function name, how to build its kwargs).
# Names come from Bajie's published atomic-ability list. ⚠ Verify the argument
# names against the SDK docs on first connection and adjust here only.
BAJIE_CALLS: dict[str, tuple[str, Any]] = {
    "navigate": ("eco_navigateToSemanticArea", lambda area: {"area_name": area}),
    "find":     ("eco_findObject",            lambda what, area=None: {"object_name": what, **({"area_name": area} if area else {})}),
    "pick":     ("eco_pick",                  lambda ref: {"target": ref}),
    "place_in": ("eco_place_in",              lambda container: {"container_name": container}),
    "hand_over": ("eco_setRobotArmMode",      lambda: {"mode": "handover"}),
    "photo":    ("eco_captureImages",         lambda: {"camera": "head"}),
    "say":      ("eco_robotSpeech",           lambda text: {"text": text}),
    "dock":     ("eco_startRecharge",         lambda: {}),
    "cancel":   ("eco_cancelAllMissions",     lambda: {}),
    "battery":  ("eco_robotBattery",          lambda: {}),
    "info":     ("eco_robotInfo",             lambda: {}),
}


class BajieRobot(Robot):
    """Adapter over the official Bajie Python SDK.

    Env:
      BAJIE_SDK_MODULE  python module of the SDK          (default "bajie_sdk")
      BAJIE_HOST        robot address if the SDK needs it (default "127.0.0.1",
                        i.e. this program runs on the robot itself)
    """

    name = "bajie"

    def __init__(self, module: Optional[str] = None, host: Optional[str] = None):
        mod_name = module or os.environ.get("BAJIE_SDK_MODULE", "bajie_sdk")
        try:
            self.sdk = importlib.import_module(mod_name)
        except ImportError as e:  # pragma: no cover - needs the real SDK
            raise RobotError(
                f"Bajie SDK module '{mod_name}' not found. Install the Python SDK from the "
                "Bajie developer platform (ecovacs-tech.com) or set BAJIE_SDK_MODULE."
            ) from e
        self.host = host or os.environ.get("BAJIE_HOST", "127.0.0.1")
        connect = getattr(self.sdk, "connect", None)
        self.client = connect(self.host) if callable(connect) else self.sdk
        self._lock = threading.Lock()

    def _call(self, method: str, *args):
        fn_name, build = BAJIE_CALLS[method]
        fn = getattr(self.client, fn_name, None)
        if fn is None:
            raise RobotError(f"SDK has no {fn_name}; update BAJIE_CALLS in hnbot/robot.py")
        res = fn(**build(*args))
        # SDK calls commonly return {"code": 0, "data": ...}; normalise.
        if isinstance(res, dict) and res.get("code") not in (None, 0, "0", "success"):
            raise RobotError(f"{fn_name} failed: {res}")
        return res.get("data", res) if isinstance(res, dict) else res

    def status(self) -> dict:
        out = {"robot": "bajie", "host": self.host, "mode": "real"}
        try:
            out["battery"] = self._call("battery")
            out["info"] = self._call("info")
        except Exception as e:  # status must never crash the bot
            out["error"] = str(e)
        return out

    def navigate(self, area: str) -> None:
        self._call("navigate", area)

    def find(self, what: str, area: Optional[str] = None) -> list[Seen]:
        data = self._call("find", what, area) or []
        if isinstance(data, dict):
            data = data.get("objects", [data])
        return [Seen(str(d.get("name", what)) if isinstance(d, dict) else what,
                     (d.get("area") if isinstance(d, dict) else None) or area or "", d) for d in data]

    def pick(self, obj: Seen) -> None:
        self._call("pick", obj.ref)

    def place_in(self, container: str) -> None:
        self._call("place_in", container)

    def hand_over(self) -> None:
        self._call("hand_over")

    def photo(self) -> bytes:
        data = self._call("photo")
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)
        if isinstance(data, dict):
            for k in ("image", "jpeg", "data"):
                if isinstance(data.get(k), (bytes, bytearray)):
                    return bytes(data[k])
            if data.get("path"):
                with open(data["path"], "rb") as f:
                    return f.read()
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, (bytes, bytearray)):
                return bytes(first)
            if isinstance(first, str) and os.path.exists(first):
                with open(first, "rb") as f:
                    return f.read()
        raise RobotError("could not read image from eco_captureImages; adjust BajieRobot.photo")

    def say(self, text: str) -> None:
        self._call("say", text)

    def dock(self) -> None:
        self._call("dock")

    def cancel(self) -> None:
        self._call("cancel")


def make_robot(kind: Optional[str] = None, **kw) -> Robot:
    kind = (kind or os.environ.get("HN_ROBOT", "sim")).lower()
    if kind == "sim":
        return SimRobot(step=float(os.environ.get("HN_SIM_STEP", kw.pop("step", 0.6))))
    if kind == "bajie":
        return BajieRobot(**kw)
    raise RobotError(f"unknown robot '{kind}' (use sim or bajie)")
