"""Tiny local web server for the flicker screen (stdlib only).

GET  /              stimulus page (fullscreen it on the user's monitor)
GET  /api/config    frequencies + command labels
GET  /api/state     live CCA scores, detections, robot task, log
POST /api/gaze      simulator only: {"i": 0..3 | null} pretend the user looks at a tile
POST /api/fire      manual override (caregiver / testing): {"i": 0..3}
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

from .bridge import BCIBridge
from .stream import SimSource


def make_handler(bridge: BCIBridge, page: bytes):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("cache-control", "no-store")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path == "/api/config":
                return self._json({
                    "freqs": bridge.freqs,
                    "commands": [{"label": c.label, "icon": c.icon} for c in bridge.commands],
                    "sim": isinstance(bridge.source, SimSource),
                })
            if self.path == "/api/state":
                return self._json(bridge.snapshot())
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            # same-origin only: the page is served from here
            if self.headers.get("content-type", "").split(";")[0] != "application/json":
                return self._json({"error": "json only"}, 415)
            try:
                n = min(int(self.headers.get("content-length", 0)), 1024)
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._json({"error": "bad json"}, 400)
            i = body.get("i")
            valid = isinstance(i, int) and 0 <= i < len(bridge.freqs)
            if self.path == "/api/gaze":
                if not isinstance(bridge.source, SimSource):
                    return self._json({"error": "simulator only"}, 400)
                bridge.source.gaze = bridge.freqs[i] if valid else None
                return self._json({"ok": True, "gaze": bridge.source.gaze})
            if self.path == "/api/fire" and valid:
                return self._json({"ok": True, "result": bridge.fire(i)})
            self._json({"error": "not found"}, 404)

    return H


def serve(bridge: BCIBridge, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    page = resources.files("hnbot.bci").joinpath("stimulus.html").read_bytes()
    httpd = ThreadingHTTPServer((host, port), make_handler(bridge, page))
    return httpd
