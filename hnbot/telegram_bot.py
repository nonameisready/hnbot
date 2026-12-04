"""Telegram butler: chat with the robot from your phone.

Runs on the robot (or any machine on its network) with *long polling*, so it
needs no public URL and no open ports.

Use a SEPARATE bot from the website concierge bot (that one is wired to a
Cloudflare webhook, and Telegram allows either a webhook or polling per bot,
not both). Create one with @BotFather in 30 seconds.

Env:
  TELEGRAM_ROBOT_TOKEN   bot token from @BotFather            (required)
  TELEGRAM_OWNER_IDS     comma-separated chat ids allowed to command the robot
                         (send /id to the bot to see yours)    (required)
  GEMINI_API_KEY         optional: understands free-form requests
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Callable, Optional

from .intents import Intent, parse
from .robot import Robot
from .skills import BUILTIN, TASKS, TaskRunner

HELP = """🤖 HumanNode × Bajie

Just tell me what to do, e.g.
• put the toys away / 把玩具收起来
• bring me the water bottle / 帮我拿水
• go to the kitchen
• come here
• photo  · status  · dock
• say: dinner is ready

/stop stops the robot immediately."""


class Telegram:
    """Minimal Bot API client (stdlib only)."""

    def __init__(self, token: str, timeout: int = 50):
        self.base = f"https://api.telegram.org/bot{token}/"
        self.timeout = timeout

    def call(self, method: str, data: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        body = json.dumps(data or {}).encode()
        req = urllib.request.Request(self.base + method, data=body, headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout + 10) as r:
            res = json.load(r)
        if not res.get("ok"):
            raise RuntimeError(f"telegram {method}: {res}")
        return res["result"]

    def send(self, chat_id: int, text: str) -> None:
        try:
            self.call("sendMessage", {"chat_id": chat_id, "text": text[:4000]}, timeout=20)
        except Exception as e:
            print("telegram send failed:", e, file=sys.stderr)

    def send_photo(self, chat_id: int, image: bytes, caption: str = "") -> None:
        boundary = uuid.uuid4().hex
        ext, mime = ("png", "image/png") if image[:4] == b"\x89PNG" else ("jpg", "image/jpeg")
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat_id}\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption[:1000]}\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"bajie.{ext}\"\r\nContent-Type: {mime}\r\n\r\n".encode(),
            image, f"\r\n--{boundary}--\r\n".encode(),
        ]
        req = urllib.request.Request(self.base + "sendPhoto", data=b"".join(parts),
                                     headers={"content-type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                r.read()
        except Exception as e:
            print("telegram photo failed:", e, file=sys.stderr)


def owner_ids(raw: Optional[str] = None) -> set[int]:
    raw = raw if raw is not None else os.environ.get("TELEGRAM_OWNER_IDS", "")
    return {int(x) for x in raw.replace(" ", "").split(",") if x.lstrip("-").isdigit()}


class Butler:
    """Routes chat messages to robot tasks. Transport-agnostic for testing."""

    def __init__(self, robot: Robot, send: Callable[[int, str], None],
                 send_photo: Callable[[int, bytes, str], None], owners: set[int], use_ai: bool = True,
                 photo_on_done: bool = True):
        self.robot = robot
        self.send = send
        self.send_photo = send_photo
        self.owners = owners
        self.use_ai = use_ai
        self.photo_on_done = photo_on_done
        self.chat: Optional[int] = None  # who started the current task
        self.runner = TaskRunner(robot, on_event=self._on_event)

    def _on_event(self, kind: str, text: str):
        if self.chat is None:
            return
        icon = {"progress": "⏳", "done": "✅", "error": "⚠️", "stopped": "⏹"}.get(kind, "")
        self.send(self.chat, f"{icon} {text}")
        if kind == "done" and self.photo_on_done:
            try:
                self.send_photo(self.chat, self.robot.photo(), "Current view")
            except Exception:
                pass

    def handle(self, chat_id: int, text: str) -> Optional[Intent]:
        text = (text or "").strip()
        if text in ("/id", "/whoami"):
            self.send(chat_id, f"Your chat id: {chat_id}")
            return None
        if chat_id not in self.owners:
            self.send(chat_id, "Sorry, this robot only takes orders from its owner.\n"
                               f"(Owner: add {chat_id} to TELEGRAM_OWNER_IDS.)")
            return None

        # your own skills: "/patrol" or "/patrol rooms=kitchen,bedroom"
        if text.startswith("/"):
            from .skills import BUILTIN, TASKS, parse_kwargs
            name, *words = text[1:].split()
            name = name.split("@")[0]
            if name in TASKS and name not in BUILTIN:
                prev_chat, self.chat = self.chat, chat_id
                if not self.runner.start(name, **parse_kwargs(words)):
                    self.chat = prev_chat
                    self.send(chat_id, f"Busy with “{self.runner.busy}”. Send /stop first.")
                else:
                    self.send(chat_id, f"👍 Running {name}")
                return Intent(name, parse_kwargs(words), "skill")
        intent = parse(text, use_ai=self.use_ai)
        a = intent.action
        if a == "help":
            self.send(chat_id, HELP)
        elif a == "stop":
            self.runner.stop()
            self.send(chat_id, "⏹ Stop sent." if self.runner.busy else "Robot is idle.")
        elif a == "status":
            st = self.robot.status()
            busy = self.runner.busy
            lines = [f"{k}: {v}" for k, v in st.items()] + [f"task: {busy or 'idle'}"]
            self.send(chat_id, "📟 " + "\n".join(lines))
        elif a == "photo":
            try:
                self.send_photo(chat_id, self.robot.photo(), "📷 Bajie camera")
            except Exception as e:
                self.send(chat_id, f"⚠️ Camera error: {e}")
        else:
            prev_chat, self.chat = self.chat, chat_id
            if not self.runner.start(a, **intent.args):
                self.chat = prev_chat
                self.send(chat_id, f"Busy with “{self.runner.busy}”. Send /stop first.")
                return intent
            label = {"tidy": "Tidying up", "fetch": "Fetching", "go": "Moving", "come": "Coming",
                     "dock": "Docking", "say": "Speaking"}.get(a, a)
            extra = f" {intent.args.get('what') or intent.args.get('area') or ''}".rstrip()
            self.send(chat_id, f"👍 {label}{extra}" + (" (understood by AI)" if intent.source == "gemini" else ""))
        return intent


def run(robot: Robot, token: Optional[str] = None, owners: Optional[set[int]] = None) -> None:
    token = token or os.environ.get("TELEGRAM_ROBOT_TOKEN")
    if not token:
        sys.exit("Set TELEGRAM_ROBOT_TOKEN (a new bot from @BotFather, not the website bot).")
    owners = owners if owners is not None else owner_ids()
    if not owners:
        print("⚠ TELEGRAM_OWNER_IDS is empty: the bot will only answer /id until you set it.", file=sys.stderr)
    tg = Telegram(token)
    me = tg.call("getMe", timeout=20)
    try:
        tg.call("deleteWebhook", {"drop_pending_updates": True}, timeout=20)
        tg.call("setMyCommands", {"commands": [
            {"command": "status", "description": "Battery & state"},
            {"command": "photo", "description": "Camera snapshot"},
            {"command": "tidy", "description": "Put the toys away"},
            {"command": "come", "description": "Come to me"},
            {"command": "dock", "description": "Go charge"},
            {"command": "stop", "description": "Stop immediately"},
            {"command": "id", "description": "Show my chat id"},
        ] + [{"command": n, "description": (f.__doc__ or n).strip().split("\n")[0][:60]}
             for n, f in TASKS.items() if n not in BUILTIN]}, timeout=20)
    except Exception as e:
        print("setup warning:", e, file=sys.stderr)
    print(f"Butler online as @{me.get('username')} · robot={robot.name} · owners={sorted(owners) or 'none'}")
    butler = Butler(robot, tg.send, tg.send_photo, owners)
    offset = 0
    while True:
        try:
            updates = tg.call("getUpdates", {"offset": offset, "timeout": tg.timeout, "allowed_updates": ["message"]})
        except (urllib.error.URLError, TimeoutError, RuntimeError) as e:
            print("poll error:", e, file=sys.stderr)
            time.sleep(3)
            continue
        for u in updates:
            offset = u["update_id"] + 1
            msg = u.get("message") or {}
            if msg.get("text") and msg.get("chat", {}).get("type") == "private":
                # handle in a thread so /stop is never blocked by a slow call
                threading.Thread(target=butler.handle, args=(msg["chat"]["id"], msg["text"]), daemon=True).start()
