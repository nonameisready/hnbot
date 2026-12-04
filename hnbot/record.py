"""Record teleoperated demonstrations at a fixed rate.

Raw format (light, stdlib-only, safe to write on the robot):

    <out>/dataset.json                     fps, robot_type, state/action names, cameras
    <out>/episode_000000/episode.json      task, frame count, timestamps
    <out>/episode_000000/frames.jsonl      {"i", "t", "state": [...], "action": [...]}
    <out>/episode_000000/<camera>/000000.png|jpg

`hnbot export-lerobot <out>` turns it into a LeRobotDataset (see lerobot_export.py).
Each frame pairs the observation at time t with the action commanded right after it,
which is the LeRobot convention.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from typing import Optional

from . import __version__
from .joints import JointIO
from .teleop import Teleop, hold


class Recorder:
    def __init__(self, io: JointIO, out_dir: str, fps: int = 15, task: str = ""):
        self.io, self.out, self.fps = io, os.path.abspath(out_dir), int(fps)
        self.task = task
        os.makedirs(self.out, exist_ok=True)
        meta_path = os.path.join(self.out, "dataset.json")
        meta = {
            "format": "hnbot-raw-v1", "hnbot_version": __version__, "fps": self.fps,
            "robot_type": io.robot_type, "robot": io.name,
            "state_names": list(io.state_names), "action_names": list(io.action_names),
            "cameras": {k: {"width": w, "height": h} for k, (w, h) in io.cameras.items()},
        }
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                old = json.load(f)
            for k in ("fps", "state_names", "action_names"):
                if old.get(k) != meta[k]:
                    raise SystemExit(f"{self.out} already holds a dataset with a different {k}; use a new --out folder")
            meta["cameras"] = old.get("cameras") or meta["cameras"]
        self.meta = meta
        self._write_meta()
        self.episodes = len(self._episode_dirs())
        self._ep: Optional[dict] = None

    def _write_meta(self):
        with open(os.path.join(self.out, "dataset.json"), "w") as f:
            json.dump(self.meta, f, indent=2)

    def _episode_dirs(self) -> list[str]:
        return sorted(d for d in os.listdir(self.out) if d.startswith("episode_") and os.path.isdir(os.path.join(self.out, d)))

    @property
    def recording(self) -> bool:
        return self._ep is not None

    def start_episode(self, task: Optional[str] = None):
        if self._ep:
            return
        tmp = os.path.join(self.out, f".recording_{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        self._ep = {"dir": tmp, "frames": 0, "t0": time.monotonic(), "started": time.time(),
                    "task": (task or self.task or "").strip(), "f": open(os.path.join(tmp, "frames.jsonl"), "w")}

    def add(self, state: list[float], action: list[float], images: dict[str, bytes]):
        ep = self._ep
        if not ep:
            return
        i = ep["frames"]
        for cam, data in images.items():
            ext = "png" if data[:4] == b"\x89PNG" else "jpg"
            d = os.path.join(ep["dir"], cam)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"{i:06d}.{ext}"), "wb") as f:
                f.write(data)
            if cam not in self.meta["cameras"]:
                self.meta["cameras"][cam] = {"width": 0, "height": 0}
        ep["f"].write(json.dumps({"i": i, "t": round(time.monotonic() - ep["t0"], 4),
                                  "state": [round(v, 6) for v in state], "action": [round(v, 6) for v in action]}) + "\n")
        ep["frames"] += 1

    def save_episode(self) -> Optional[str]:
        ep, self._ep = self._ep, None
        if not ep:
            return None
        ep["f"].close()
        if ep["frames"] < 2:
            shutil.rmtree(ep["dir"], ignore_errors=True)
            return None
        cams = [c for c in self.meta["cameras"] if os.path.isdir(os.path.join(ep["dir"], c))]
        for c in cams:  # every camera must have a frame for every step
            n = len(os.listdir(os.path.join(ep["dir"], c)))
            if n != ep["frames"]:
                shutil.rmtree(ep["dir"], ignore_errors=True)
                raise RuntimeError(f"camera {c} has {n} frames, expected {ep['frames']}")
        with open(os.path.join(ep["dir"], "episode.json"), "w") as f:
            json.dump({"task": ep["task"] or "teleoperated demonstration", "frames": ep["frames"],
                       "fps": self.fps, "started_at": ep["started"], "cameras": cams}, f, indent=2)
        name = f"episode_{self.episodes:06d}"
        os.rename(ep["dir"], os.path.join(self.out, name))
        self.episodes += 1
        self._write_meta()
        return name

    def discard_episode(self):
        ep, self._ep = self._ep, None
        if ep:
            ep["f"].close()
            shutil.rmtree(ep["dir"], ignore_errors=True)


def run(io: JointIO, teleop: Teleop, out_dir: str, fps: int = 15, task: str = "",
        max_episodes: Optional[int] = None, quiet: bool = False) -> int:
    """Main loop: read → teleop → act → record, at `fps`. Returns the number of saved episodes."""
    rec = Recorder(io, out_dir, fps, task)
    saved = 0
    period = 1.0 / fps
    teleop.start(io)
    last_action: Optional[list[float]] = None
    late = 0
    tty = not quiet and sys.stdout.isatty()
    try:
        nxt = time.monotonic()
        while True:
            state, images = io.read()
            out = teleop.poll(state)
            action = out.action or last_action or hold(state)
            io.act(action)
            last_action = action
            if rec.recording:
                rec.add(state, action, images)
            quit_ = False
            for ev in out.events:
                if ev == "start" or (ev == "toggle" and not rec.recording):
                    rec.start_episode(getattr(teleop, "task", None))
                    if not quiet:
                        print(f"\n● recording episode {rec.episodes} ({rec._ep['task'] or 'no task text'})")
                elif ev == "save" or (ev == "toggle" and rec.recording):
                    name = rec.save_episode()
                    if name:
                        saved += 1
                        if not quiet:
                            print(f"\n✔ saved {name}")
                elif ev == "discard":
                    rec.discard_episode()
                    if not quiet:
                        print("\n✕ episode discarded")
                elif ev == "quit":
                    quit_ = True
            teleop.info(rec.recording, rec.episodes, rec._ep["frames"] if rec._ep else 0, rec.task)
            if quit_ or (max_episodes is not None and saved >= max_episodes):
                break
            if tty:
                sys.stdout.write(f"\r{'REC ' if rec.recording else 'idle'} | saved {rec.episodes} | "
                                 f"frames {rec._ep['frames'] if rec._ep else 0:5d} | {teleop.status_line:24s}")
                sys.stdout.flush()
            nxt += period
            delay = nxt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                late += 1
                if delay < -period * 5:  # far behind (slow disk / cameras): resync instead of bursting
                    nxt = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        if rec.recording:
            rec.discard_episode()  # an interrupted episode is incomplete: don't keep it
        io.stop()
        teleop.close()
        io.close()
    if not quiet:
        print(f"\n{saved} episode(s) saved in {rec.out} ({rec.episodes} total)")
        if late > fps * 2:
            print(f"⚠ {late} frames were late: try a lower --fps")
    return saved
