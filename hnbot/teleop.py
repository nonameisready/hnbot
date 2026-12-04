"""Teleoperation sources for demonstration recording.

Each source is polled at the recording rate:

    out = teleop.poll(state)      # state: list of STATE_NAMES values
    out.action                    # list of ACTION_NAMES values (or None = hold)
    out.events                    # e.g. ["start"], ["save"], ["discard"], ["quit"]

* `KeyboardTeleop` - terminal keys (Linux/macOS), works over SSH
* `WebTeleop`      - a phone / browser page with sliders and a drive pad
* `ScriptedTeleop` - automatic pick demos in the simulator (pipeline tests, tutorials)
"""
from __future__ import annotations

import hmac
import json
import math
import os
import random
import select
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .joints import ACTION_NAMES, HOME, LIMITS, STATE_NAMES, clamp_action


@dataclass
class Poll:
    action: Optional[list[float]] = None
    events: list[str] = field(default_factory=list)


class Teleop:
    status_line = ""

    def start(self, io) -> None: ...
    def poll(self, state: list[float]) -> Poll: ...
    def close(self) -> None: ...
    def info(self, recording: bool, episodes: int, frames: int, task: str) -> None:
        """Recorder → teleop: what's happening (shown in the UI)."""


def hold(target: list[float]) -> list[float]:
    return list(target[:8]) + [0.0, 0.0]


# ─── keyboard ───────────────────────────────────────────────────────────────
KEY_HELP = """Keyboard teleop
  1-6 select arm joint   w / s  move it   a / d  wrist roll (joint 6)
  r / f  lift up / down    g  open/close gripper    h  home pose
  ↑ ↓  drive forward/back  ← →  turn   (hold the key)
  SPACE  start / save episode    x  discard episode    q  quit"""


class KeyboardTeleop(Teleop):
    def __init__(self, step: float = 0.04, lift_step: float = 0.01, speed: float = 0.2, turn: float = 0.6):
        self.step, self.lift_step, self.speed, self.turn = step, lift_step, speed, turn
        self.joint = 0
        self.target: Optional[list[float]] = None
        self._base = [0.0, 0.0]
        self._base_t = 0.0
        self._old = None

    def start(self, io):
        import termios
        import tty
        if not sys.stdin.isatty():
            raise SystemExit("keyboard teleop needs an interactive terminal (or use --teleop web)")
        self._fd = sys.stdin.fileno()
        self._old = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        print(KEY_HELP)

    def close(self):
        if self._old is not None:
            import termios
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)
            self._old = None

    def _keys(self) -> list[str]:
        keys = []
        while select.select([sys.stdin], [], [], 0)[0]:
            ch = os.read(self._fd, 1).decode(errors="ignore")
            if ch == "\x1b":  # arrow keys: ESC [ A/B/C/D
                seq = os.read(self._fd, 2).decode(errors="ignore")
                ch = {"[A": "UP", "[B": "DOWN", "[C": "RIGHT", "[D": "LEFT"}.get(seq, "")
            keys.append(ch)
        return keys

    def poll(self, state):
        if self.target is None:
            self.target = list(state)
        out = Poll()
        for k in self._keys():
            t = self.target
            if k in "123456" and k:
                self.joint = int(k) - 1
            elif k in ("w", "s"):
                t[self.joint] += self.step if k == "w" else -self.step
            elif k in ("a", "d"):
                t[5] += self.step if k == "d" else -self.step
            elif k in ("r", "f"):
                t[7] += self.lift_step if k == "r" else -self.lift_step
            elif k == "g":
                t[6] = 0.0 if t[6] > 0.5 else 1.0
            elif k == "h":
                self.target = list(HOME)
            elif k in ("UP", "DOWN", "LEFT", "RIGHT"):
                self._base = {"UP": [self.speed, 0], "DOWN": [-self.speed, 0],
                              "LEFT": [0, self.turn], "RIGHT": [0, -self.turn]}[k]
                self._base_t = time.monotonic()
            elif k == " ":
                out.events.append("toggle")
            elif k == "x":
                out.events.append("discard")
            elif k == "q":
                out.events.append("quit")
        if time.monotonic() - self._base_t > 0.3:  # key released (no auto-repeat): stop driving
            self._base = [0.0, 0.0]
        self.target = clamp_action(self.target[:8] + [0.0, 0.0])[:8]
        out.action = self.target + list(self._base)
        self.status_line = f"joint {self.joint + 1}"
        return out


# ─── web (phone / browser) ──────────────────────────────────────────────────
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>hnbot teleop</title>
<style>
:root{color-scheme:dark}body{margin:0;font:15px system-ui,sans-serif;background:#07080d;color:#e8ecf4}
main{max-width:760px;margin:0 auto;padding:14px}h1{font-size:18px;margin:4px 0 10px}
.card{background:#10131c;border:1px solid #242a3a;border-radius:14px;padding:12px;margin:10px 0}
.row{display:grid;grid-template-columns:92px 1fr 58px;gap:8px;align-items:center;margin:6px 0}
input[type=range]{width:100%}code{color:#00f0ff}.v{font-family:ui-monospace,monospace;font-size:12px;text-align:right}
.btns{display:flex;flex-wrap:wrap;gap:8px}button{font:inherit;padding:12px 16px;border-radius:12px;border:1px solid #2d3548;background:#161b27;color:#e8ecf4;touch-action:manipulation}
button.rec{background:#c0264f;border-color:#c0264f}button.save{background:#0f8a5f;border-color:#0f8a5f}
.pad{display:grid;grid-template-columns:repeat(3,64px);gap:6px;justify-content:center}.pad button{height:56px;font-size:20px;padding:0}
#st{font-family:ui-monospace,monospace;font-size:13px}#task{width:100%;padding:10px;border-radius:10px;border:1px solid #2d3548;background:#0b0e15;color:#e8ecf4;box-sizing:border-box}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:#555;margin-right:6px}.dot.on{background:#ff3d6e;animation:b 1s infinite}@keyframes b{50%{opacity:.3}}
</style></head><body><main>
<h1>hnbot · teleop &amp; recording</h1>
<div class="card"><div id="st"><span class="dot" id="dot"></span>connecting…</div>
<p style="margin:8px 0 4px">Task (language instruction stored with each episode)</p><input id="task">
<div class="btns" style="margin-top:10px"><button class="rec" id="start">● Start episode</button><button class="save" id="save">✔ Save</button><button id="discard">✕ Discard</button><button id="home">⌂ Home</button></div></div>
<div class="card" id="joints"></div>
<div class="card"><div class="btns" style="justify-content:space-between;align-items:center"><button id="grip">✊ Close gripper</button>
<div class="pad"><span></span><button data-v="1,0">▲</button><span></span><button data-v="0,1">◀</button><button data-v="0,0">■</button><button data-v="0,-1">▶</button><span></span><button data-v="-1,0">▼</button><span></span></div></div></div>
<p style="color:#8a93a8;font-size:13px">Sliders set joint targets. Hold a drive arrow to move the base; release to stop. Closing this page stops the base.</p>
</main><script>
const T=new URLSearchParams(location.search).get("token")||"";const H={"content-type":"application/json","authorization":"Bearer "+T};
const NAMES=%NAMES%,LIM=%LIMITS%;let target=null,base=[0,0],dirty=false;
const J=document.getElementById("joints");
NAMES.slice(0,8).forEach((n,i)=>{if(n==="gripper")return;const r=document.createElement("div");r.className="row";
r.innerHTML=`<code>${n}</code><input type=range min=${LIM[n][0]} max=${LIM[n][1]} step=0.005 id=j${i}><span class=v id=v${i}></span>`;J.append(r);
r.querySelector("input").addEventListener("input",e=>{target[i]=+e.target.value;dirty=true;show()})});
function show(){if(!target)return;target.forEach((v,i)=>{const s=document.getElementById("j"+i),o=document.getElementById("v"+i);if(s&&document.activeElement!==s)s.value=v;if(o)o.textContent=v.toFixed(2)});
document.getElementById("grip").textContent=target[6]>0.5?"✋ Open gripper":"✊ Close gripper"}
async function post(b){try{const r=await fetch("cmd",{method:"POST",headers:H,body:JSON.stringify(b)});return r.json()}catch(e){return null}}
document.getElementById("grip").onclick=()=>{target[6]=target[6]>0.5?0:1;dirty=true;show()};
for(const id of ["start","save","discard","home"])document.getElementById(id).onclick=()=>post({event:id,task:document.getElementById("task").value}).then(()=>{if(id==="home")target=null});
document.querySelectorAll(".pad button").forEach(b=>{const v=b.dataset.v.split(",").map(Number);
const on=e=>{e.preventDefault();base=[v[0]*0.2,v[1]*0.6];dirty=true},off=()=>{base=[0,0];dirty=true};
b.addEventListener("pointerdown",on);b.addEventListener("pointerup",off);b.addEventListener("pointerleave",off)});
addEventListener("pagehide",()=>navigator.sendBeacon&&fetch("cmd",{method:"POST",headers:H,body:JSON.stringify({base:[0,0]}),keepalive:true}));
setInterval(async()=>{const s=await post(dirty&&target?{target,base}:{base});dirty=false;if(!s)return;if(!target&&s.state){target=s.state.slice(0,8);show()}
if(!document.getElementById("task").value&&s.task)document.getElementById("task").value=s.task;
document.getElementById("dot").className="dot"+(s.recording?" on":"");
document.getElementById("st").lastChild.textContent=`${s.recording?"RECORDING":"idle"} · episodes saved ${s.episodes} · frames ${s.frames}`},100);
</script></body></html>"""


class WebTeleop(Teleop):
    """Serve a control page; the robot follows the page's targets. The base only moves while
    the page keeps sending (it stops if the page goes away for 0.5 s)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8770, token: Optional[str] = None):
        from .mcp_server import _is_loopback
        if not _is_loopback(host) and not token:
            raise SystemExit("Refusing to serve teleop on a network address without a token: set HN_TELEOP_TOKEN.")
        self.host, self.port, self.token = host, port, token
        self._lock = threading.Lock()
        self._target: Optional[list[float]] = None
        self._base = [0.0, 0.0]
        self._seen = 0.0
        self._events: list[str] = []
        self._state: list[float] = []
        self._info = {"recording": False, "episodes": 0, "frames": 0, "task": ""}
        self.task: Optional[str] = None

    def start(self, io):
        tele = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _auth(self) -> bool:
                if not tele.token:
                    return True
                q = parse_qs(urlparse(self.path).query).get("token", [""])[0]
                got = self.headers.get("Authorization", "")
                ok = hmac.compare_digest(got, f"Bearer {tele.token}") or hmac.compare_digest(q, tele.token)
                if not ok:
                    self.send_response(401)
                    self.end_headers()
                return ok

            def _json(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if urlparse(self.path).path != "/" or not self._auth():
                    if urlparse(self.path).path != "/":
                        self.send_response(404)
                        self.end_headers()
                    return
                page = PAGE.replace("%NAMES%", json.dumps(STATE_NAMES)).replace("%LIMITS%", json.dumps(LIMITS)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)

            def do_POST(self):
                if urlparse(self.path).path != "/cmd" or not self._auth():
                    return
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                except ValueError:
                    body = {}
                with tele._lock:
                    tele._seen = time.monotonic()
                    if isinstance(body.get("target"), list) and len(body["target"]) == 8:
                        tele._target = [float(v) for v in body["target"]]
                    if isinstance(body.get("base"), list) and len(body["base"]) == 2:
                        tele._base = [float(v) for v in body["base"]]
                    ev = body.get("event")
                    if ev in ("start", "save", "discard", "home"):
                        if body.get("task"):
                            tele.task = str(body["task"])[:300]
                        tele._events.append(ev)
                    self._json({"state": tele._state, **tele._info})

        self._httpd = ThreadingHTTPServer((self.host, self.port), H)
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        q = f"?token={self.token}" if self.token else ""
        print(f"Teleop page: http://{self.host if self.host != '0.0.0.0' else '<robot-ip>'}:{self.port}/{q}")

    def close(self):
        if hasattr(self, "_httpd"):
            self._httpd.shutdown()

    def info(self, recording, episodes, frames, task):
        self._info = {"recording": recording, "episodes": episodes, "frames": frames, "task": task}

    def poll(self, state):
        with self._lock:
            self._state = [round(v, 4) for v in state]
            if self._target is None:
                self._target = list(state[:8])
            events, self._events = self._events, []
            out = Poll(events=[e for e in events if e != "home"])
            if "home" in events:
                self._target = list(HOME)
            base = self._base if time.monotonic() - self._seen < 0.5 else [0.0, 0.0]  # dead-man switch
            out.action = clamp_action(self._target + base)
            return out


# ─── scripted (simulator) ───────────────────────────────────────────────────
class ScriptedTeleop(Teleop):
    """Generates pick-and-lift demonstrations in SimArm: reach above the block, descend,
    grasp, lift. Each episode starts from home with the block at a random position."""

    def __init__(self, episodes: int = 5, seed: int = 0, noise: float = 0.01):
        self.episodes, self.noise = episodes, noise
        self._rng = random.Random(seed)
        self._plan: list[tuple[float, list[float]]] = []
        self._t0 = 0.0
        self._done = 0
        self._phase = "idle"

    def start(self, io):
        if not hasattr(io, "reset_scene"):
            raise SystemExit("scripted teleop only works with the simulator (--robot sim)")
        self.io = io

    def _ik(self, x: float, z: float, lift: float) -> list[float]:
        """Joint targets putting the gripper tip at (x, z), pointing down (coarse search + refine)."""
        best, best_err = None, 1e9
        for q1 in [i * 0.05 - 1.6 for i in range(65)]:
            for q2 in [i * 0.05 for i in range(53)]:
                q = list(HOME)
                q[1], q[2], q[7] = q1, q2, lift
                a2 = math.pi / 2 + q1 - q2
                q[4] = a2 + math.pi / 2  # last link straight down
                tx, tz = self.io.tip(q)
                err = (tx - x) ** 2 + (tz - z) ** 2
                if err < best_err:
                    best, best_err = q, err
        return best

    def _new_episode(self):
        self.io.reset_scene()
        bx = self.io.block[0]
        lift = 0.10
        above = self._ik(bx, 0.20, lift)
        down = self._ik(bx, 0.04, lift)
        closed, up = list(down), self._ik(bx, 0.30, lift)
        closed[6] = up[6] = 1.0
        n = lambda q: [v + self._rng.gauss(0, self.noise) if i < 6 else v for i, v in enumerate(q)]  # noqa: E731
        self._plan = [(0.0, list(HOME)), (1.6, n(above)), (2.8, n(down)), (3.6, closed), (4.0, closed), (5.4, n(up)), (6.2, up)]
        self._t0 = time.monotonic()

    def poll(self, state):
        out = Poll()
        if self._phase == "idle":
            if self._done >= self.episodes:
                out.events.append("quit")
                return out
            self._new_episode()
            self._phase = "run"
            out.events.append("start")
        t = time.monotonic() - self._t0
        if t >= self._plan[-1][0]:
            self._phase = "idle"
            self._done += 1
            out.events.append("save")
            out.action = hold(self._plan[-1][1])
            return out
        for (ta, qa), (tb, qb) in zip(self._plan, self._plan[1:]):
            if ta <= t < tb:
                f = (t - ta) / (tb - ta)
                f = f * f * (3 - 2 * f)  # smoothstep
                out.action = hold([a + (b - a) * f for a, b in zip(qa, qb)])
                break
        self.status_line = f"scripted demo {self._done + 1}/{self.episodes}"
        return out
