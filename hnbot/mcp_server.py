"""MCP server: lets Claude (or any MCP client) drive the robot.

    hnbot mcp                       # stdio: Claude Desktop / Claude Code start it themselves
    hnbot mcp --http                # Streamable HTTP on http://127.0.0.1:8765/mcp
    HN_MCP_TOKEN=… hnbot mcp --http --host 0.0.0.0   # reachable from your LAN, bearer token required

Standard library only, so it runs on the robot's Python with no extra installs.
Implements MCP (JSON-RPC 2.0) tools: initialize, ping, tools/list, tools/call,
progress notifications (stdio) and notifications/cancelled.

Safety:
* one motion at a time: a second motion call while the robot moves is refused
* `stop` always works, even while another tool call is running
* areas, skills and object ids are validated before the robot moves
"""
from __future__ import annotations

import base64
import hmac
import inspect
import ipaddress
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from . import __version__
from .robot import Cancelled, Robot, RobotError, Seen, SimRobot
from .skills import TASKS

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = """You control a real mobile manipulator robot (ECOVACS Bajie, or its simulator).
- Call get_status first to learn where the robot is and which areas exist.
- Prefer run_skill for whole jobs (tidy, fetch, go, come, dock, say, plus any custom skills).
  Use the atomic tools (navigate, find_objects, pick, place_in, hand_over) to build new behaviour.
- Only one motion runs at a time. If a call says the robot is busy, wait or call stop.
- If the user says stop / halt / 停, call stop immediately.
- take_photo shows you what the robot's camera sees; use it to check results."""


class ToolError(Exception):
    """Reported to the client as a tool result with isError=true."""


class RobotMCP:
    """Tool implementations, independent of the transport."""

    def __init__(self, robot: Robot):
        self.robot = robot
        self._motion = threading.Lock()
        self._busy: Optional[str] = None
        self._objects: dict[str, Seen] = {}
        self._next_obj = 1
        self.tools: dict[str, dict] = {}
        self._handlers: dict[str, Callable[..., Any]] = {}
        self._register_all()

    # ── registry ──
    def _tool(self, name: str, description: str, props: Optional[dict] = None, required=(),
              *, read_only=False, motion=False, title: Optional[str] = None):
        def deco(fn):
            self.tools[name] = {
                "name": name,
                "title": title or name.replace("_", " ").capitalize(),
                "description": description,
                "inputSchema": {"type": "object", "properties": props or {}, "required": list(required),
                                "additionalProperties": False},
                "annotations": {"readOnlyHint": read_only, "destructiveHint": False,
                                "idempotentHint": read_only, "openWorldHint": False},
            }
            self._handlers[name] = (fn, motion)
            return fn
        return deco

    def call(self, name: str, args: dict, progress: Callable[[str], None] = lambda s: None) -> list[dict]:
        if name not in self._handlers:
            raise ToolError(f"unknown tool '{name}'")
        fn, motion = self._handlers[name]
        args = args or {}
        schema = self.tools[name]["inputSchema"]
        unknown = set(args) - set(schema["properties"])
        if unknown:
            raise ToolError(f"unexpected argument(s): {', '.join(sorted(unknown))}")
        missing = [k for k in schema["required"] if k not in args]
        if missing:
            raise ToolError(f"missing argument(s): {', '.join(missing)}")
        if not motion:
            return fn(progress=progress, **args)
        if not self._motion.acquire(blocking=False):
            raise ToolError(f"robot is busy ({self._busy}). Wait for it to finish, or call stop.")
        self._busy = name if name != "run_skill" else f"skill {args.get('name')}"
        try:
            return fn(progress=progress, **args)
        except Cancelled:
            raise ToolError("stopped: the robot was stopped before it finished")
        except RobotError as e:
            raise ToolError(str(e))
        finally:
            self._busy = None
            self._motion.release()

    # ── helpers ──
    def areas(self) -> list[str]:
        if hasattr(self.robot, "rooms"):
            try:
                return [o.only_name or o.obj_name for o in self.robot.rooms()] + ["dock", "user"]
            except Exception:
                pass
        return list(getattr(self.robot, "areas", ()))

    def _check_area(self, area: str) -> str:
        area = str(area).strip().lower()
        known = [a.lower() for a in self.areas()]
        if known and area not in known:
            raise ToolError(f"unknown area '{area}'. Known areas: {', '.join(known)}")
        return area

    def _remember(self, seen: list[Seen]) -> list[dict]:
        out = []
        for s in seen:
            oid = f"obj-{self._next_obj}"
            self._next_obj += 1
            self._objects[oid] = s
            out.append({"id": oid, "name": s.name, "area": s.area})
        while len(self._objects) > 200:
            self._objects.pop(next(iter(self._objects)))
        return out

    @staticmethod
    def text(s: str) -> list[dict]:
        return [{"type": "text", "text": s}]

    # ── tools ──
    def _register_all(self):
        r = self.robot

        @self._tool("get_status", "Robot state: current area, battery, what the gripper holds, whether a "
                    "motion is running, and the list of known areas.", read_only=True)
        def get_status(progress):
            st = dict(r.status())
            st["busy"] = self._busy
            st["areas"] = self.areas()
            return self.text(json.dumps(st, ensure_ascii=False))

        @self._tool("navigate", "Drive the robot to an area (a room name from get_status, 'dock' or 'user').",
                    {"area": {"type": "string", "description": "Target area, e.g. 'kitchen'"}}, ["area"], motion=True)
        def navigate(progress, area):
            area = self._check_area(area)
            r.navigate(area)
            return self.text(f"Arrived at the {area}.")

        @self._tool("find_objects", "Look for objects by name or category (e.g. 'toys', 'water bottle'). "
                    "Returns object ids to use with pick.",
                    {"what": {"type": "string"}, "area": {"type": "string", "description": "Optional: only this area"}},
                    ["what"], motion=True)
        def find_objects(progress, what, area=None):
            found = r.find(str(what), self._check_area(area) if area else None)
            objs = self._remember(found)
            if not objs:
                return self.text(f"No '{what}' found.")
            return self.text(json.dumps({"found": objs}, ensure_ascii=False))

        @self._tool("pick", "Pick up an object found by find_objects (drives to it if needed).",
                    {"object_id": {"type": "string", "description": "id from find_objects, e.g. 'obj-3'"}},
                    ["object_id"], motion=True)
        def pick(progress, object_id):
            obj = self._objects.get(str(object_id))
            if not obj:
                raise ToolError(f"unknown object id '{object_id}'. Call find_objects first.")
            r.pick(obj)
            self._objects.pop(str(object_id), None)
            return self.text(f"Holding the {obj.name}.")

        @self._tool("place_in", "Put the held object into a container (e.g. 'toy box', 'tray').",
                    {"container": {"type": "string"}}, ["container"], motion=True)
        def place_in(progress, container):
            r.place_in(str(container))
            return self.text(f"Placed it in the {container}.")

        @self._tool("hand_over", "Hand the held object to the person in front of the robot.", motion=True)
        def hand_over(progress):
            r.hand_over()
            return self.text("Handed over.")

        @self._tool("say", "Speak a sentence through the robot's speaker.",
                    {"text": {"type": "string", "maxLength": 500}}, ["text"], motion=True)
        def say(progress, text):
            r.say(str(text)[:500])
            return self.text(f"Said: {text}")

        @self._tool("dock", "Return to the charging dock.", motion=True)
        def dock(progress):
            r.dock()
            return self.text("Docked.")

        @self._tool("take_photo", "Take a picture with the robot's head camera.", read_only=True)
        def take_photo(progress):
            data = r.photo()
            mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
            return [{"type": "image", "data": base64.b64encode(data).decode(), "mimeType": mime},
                    {"type": "text", "text": f"Photo from the robot in the {r.status().get('area', '?')}."}]

        @self._tool("stop", "Stop all motion immediately. Always allowed, even while another call is running.",
                    title="Emergency stop")
        def stop(progress):
            was = self._busy
            # The simulator keeps a pending stop until its next action, so only send it while moving.
            # A real robot always gets it: it may be moving because of Telegram or the BCI.
            if was or not isinstance(r, SimRobot):
                r.cancel()
            return self.text(f"Stop sent{f' (interrupted {was})' if was else ''}.")

        @self._tool("list_skills", "List the robot's skills (built-in and custom) with their parameters.", read_only=True)
        def list_skills(progress):
            out = []
            for name, fn in sorted(TASKS.items()):
                params = [p for p in inspect.signature(fn).parameters.values() if p.name != "robot"]
                out.append({
                    "name": name,
                    "description": (inspect.getdoc(fn) or "").split("\n")[0],
                    "params": {p.name: (None if p.default is inspect.Parameter.empty else p.default) for p in params},
                    "required": [p.name for p in params if p.default is inspect.Parameter.empty],
                })
            return self.text(json.dumps({"skills": out}, ensure_ascii=False))

        @self._tool("run_skill", "Run a whole skill and wait until it finishes, e.g. "
                    "{name:'fetch', args:{what:'water bottle'}} or {name:'tidy', args:{area:'living room'}}. "
                    "Call list_skills for names and parameters.",
                    {"name": {"type": "string"},
                     "args": {"type": "object", "description": "Skill parameters", "additionalProperties": True}},
                    ["name"], motion=True)
        def run_skill(progress, name, args=None):
            fn = TASKS.get(str(name))
            if not fn:
                raise ToolError(f"unknown skill '{name}'. Available: {', '.join(sorted(TASKS))}")
            args = {str(k): v for k, v in (args or {}).items()}
            sig = inspect.signature(fn)
            try:
                sig.bind(r, **args)
            except TypeError as e:
                raise ToolError(f"bad arguments for skill '{name}': {e}")
            lines, gen = [], fn(r, **args)
            while True:
                try:
                    line = next(gen)
                except StopIteration as stop:
                    lines.append(f"✔ {stop.value or 'Done.'}")
                    break
                lines.append(line)
                progress(line)
            return self.text("\n".join(lines))

        if hasattr(r, "gripper"):
            @self._tool("gripper", "Open or close the gripper.", {"open": {"type": "boolean"}}, ["open"], motion=True)
            def gripper(progress, open):
                r.gripper(bool(open))
                return self.text("Gripper opened." if open else "Gripper closed.")


# ─── JSON-RPC protocol (shared by both transports) ─────────────────────────
class Protocol:
    def __init__(self, server: RobotMCP, notify: Callable[[dict], None] = lambda m: None):
        self.server = server
        self.notify = notify

    @staticmethod
    def _error(id_, code, message):
        return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}

    def handle(self, msg: Any, notify: Optional[Callable[[dict], None]] = None) -> Optional[dict]:
        """One JSON-RPC message in → response dict (or None for notifications)."""
        notify = notify or self.notify
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method", ""), str):
            return self._error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
        method, id_, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method is None:  # a response from the client (we never send requests)
            return None
        is_note = "id" not in msg
        try:
            if method == "initialize":
                want = params.get("protocolVersion")
                return {"jsonrpc": "2.0", "id": id_, "result": {
                    "protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "hnbot", "title": "HumanNode robot (Bajie)", "version": __version__},
                    "instructions": INSTRUCTIONS,
                }}
            if method == "notifications/cancelled":
                if self.server._busy:  # the client gave up on a running call: stop the robot too
                    self.server.robot.cancel()
                return None
            if is_note:
                return None
            if method == "ping":
                return {"jsonrpc": "2.0", "id": id_, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": id_, "result": {"tools": list(self.server.tools.values())}}
            if method == "tools/call":
                name, args = params.get("name"), params.get("arguments") or {}
                if name not in self.server.tools:
                    return self._error(id_, -32602, f"Unknown tool: {name}")
                token = (params.get("_meta") or {}).get("progressToken")
                step = [0]

                def progress(line: str):
                    if token is None:
                        return
                    step[0] += 1
                    notify({"jsonrpc": "2.0", "method": "notifications/progress",
                                 "params": {"progressToken": token, "progress": step[0], "message": line}})
                try:
                    content = self.server.call(name, args, progress)
                    return {"jsonrpc": "2.0", "id": id_, "result": {"content": content, "isError": False}}
                except ToolError as e:
                    return {"jsonrpc": "2.0", "id": id_, "result": {"content": RobotMCP.text(str(e)), "isError": True}}
            return self._error(id_, -32601, f"Method not found: {method}")
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            return None if is_note else self._error(id_, -32603, f"Internal error: {e}")


# ─── stdio transport ────────────────────────────────────────────────────────
def serve_stdio(server: RobotMCP, inp=None, out=None) -> None:
    """Newline-delimited JSON-RPC on stdin/stdout. Each request runs in its own thread so that
    `stop` and `get_status` answer while a long motion is in progress."""
    inp = inp or sys.stdin
    out = out or sys.stdout
    lock = threading.Lock()

    def write(m: dict):
        with lock:
            out.write(json.dumps(m, ensure_ascii=False) + "\n")
            out.flush()

    proto = Protocol(server, notify=write)
    workers: list[threading.Thread] = []

    def work(msg):
        res = proto.handle(msg)
        if res is not None:
            write(res)

    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            write(Protocol._error(None, -32700, "Parse error"))
            continue
        msgs = msg if isinstance(msg, list) else [msg]
        for m in msgs:
            t = threading.Thread(target=work, args=(m,), daemon=True)
            t.start()
            workers.append(t)
        workers = [t for t in workers if t.is_alive()]
    for t in workers:  # stdin closed: let running calls finish their reply
        t.join(timeout=30)


# ─── Streamable HTTP transport ──────────────────────────────────────────────
def _is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_http_server(server: RobotMCP, host: str = "127.0.0.1", port: int = 8765,
                     token: Optional[str] = None, path: str = "/mcp") -> ThreadingHTTPServer:
    """MCP Streamable HTTP (JSON responses, no server-initiated stream)."""
    if not _is_loopback(host) and not token:
        raise SystemExit("Refusing to listen on a network address without a token: set HN_MCP_TOKEN.")
    proto = Protocol(server)

    class Handler(BaseHTTPRequestHandler):
        server_version = f"hnbot-mcp/{__version__}"

        def log_message(self, fmt, *a):  # stdout is not the protocol here, but keep logs on stderr
            sys.stderr.write("mcp-http: " + (fmt % a) + "\n")

        def _send(self, code: int, body: Optional[dict] = None, headers: Optional[dict] = None):
            data = json.dumps(body, ensure_ascii=False).encode() if body is not None else b""
            self.send_response(code)
            if body is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _guard(self) -> bool:
            if urlparse(self.path).path != path:
                self._send(404, {"error": "not found"})
                return False
            # DNS-rebinding protection: browsers send Origin; only accept local origins
            origin = self.headers.get("Origin")
            if origin and not _is_loopback(urlparse(origin).hostname or "") and not token:
                self._send(403, {"error": "origin not allowed"})
                return False
            if token:
                got = self.headers.get("Authorization", "")
                if not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
                    self._send(401, {"error": "unauthorized"}, {"WWW-Authenticate": "Bearer"})
                    return False
            return True

        def do_POST(self):
            if not self._guard():
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 1_000_000:
                    return self._send(413, {"error": "too large"})
                msg = json.loads(self.rfile.read(n) or b"null")
            except (ValueError, json.JSONDecodeError):
                return self._send(400, Protocol._error(None, -32700, "Parse error"))
            # A tool call that asked for progress, from a client that accepts SSE: stream progress
            # notifications, then the result, as server-sent events on this response.
            if (isinstance(msg, dict) and msg.get("method") == "tools/call"
                    and ((msg.get("params") or {}).get("_meta") or {}).get("progressToken") is not None
                    and "text/event-stream" in self.headers.get("Accept", "")):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                lock = threading.Lock()

                def event(m: dict):
                    with lock:
                        self.wfile.write(f"event: message\ndata: {json.dumps(m, ensure_ascii=False)}\n\n".encode())
                        self.wfile.flush()
                self.close_connection = True
                event(proto.handle(msg, notify=event))
                return
            msgs = msg if isinstance(msg, list) else [msg]
            replies = [r for r in (proto.handle(m) for m in msgs) if r is not None]
            if not replies:
                return self._send(202)
            self._send(200, replies if isinstance(msg, list) else replies[0])

        def do_GET(self):  # no server-initiated SSE stream
            if self._guard():
                self._send(405, None, {"Allow": "POST, DELETE"})

        def do_DELETE(self):  # stateless: nothing to tear down
            if self._guard():
                self._send(200, {})

    return ThreadingHTTPServer((host, port), Handler)


def main(robot: Robot, http: bool = False, host: str = "127.0.0.1", port: int = 8765) -> int:
    srv = RobotMCP(robot)
    if not http:
        sys.stderr.write(f"hnbot MCP server (stdio) · robot: {robot.name} · {len(srv.tools)} tools\n")
        serve_stdio(srv)
        return 0
    token = os.environ.get("HN_MCP_TOKEN") or None
    httpd = make_http_server(srv, host, port, token)
    sys.stderr.write(f"hnbot MCP server on http://{host}:{port}/mcp · robot: {robot.name} · "
                     f"{len(srv.tools)} tools · auth: {'bearer token' if token else 'none (localhost only)'}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
