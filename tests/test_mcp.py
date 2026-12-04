"""MCP server: protocol, tools, safety, stdio and HTTP transports (stdlib only)."""
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from hnbot.mcp_server import Protocol, RobotMCP, make_http_server, serve_stdio
from hnbot.robot import SimRobot


def rpc(proto, method, params=None, id_=1):
    msg = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        msg["params"] = params
    return proto.handle(msg)


def call(proto, name, args=None, **kw):
    res = rpc(proto, "tools/call", {"name": name, "arguments": args or {}, **kw})["result"]
    return res["isError"], res["content"]


@pytest.fixture
def proto():
    return Protocol(RobotMCP(SimRobot(step=0)))


def test_initialize_and_list(proto):
    r = rpc(proto, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
    assert r["result"]["protocolVersion"] == "2025-06-18"
    assert r["result"]["capabilities"]["tools"] == {"listChanged": False}
    assert rpc(proto, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    assert proto.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert rpc(proto, "ping")["result"] == {}
    tools = {t["name"]: t for t in rpc(proto, "tools/list")["result"]["tools"]}
    assert {"get_status", "navigate", "find_objects", "pick", "place_in", "hand_over",
            "say", "dock", "take_photo", "stop", "list_skills", "run_skill"} <= set(tools)
    for t in tools.values():
        assert t["inputSchema"]["type"] == "object" and t["description"]
    assert tools["get_status"]["annotations"]["readOnlyHint"] is True


def test_errors(proto):
    assert rpc(proto, "nope/nope")["error"]["code"] == -32601
    assert rpc(proto, "tools/call", {"name": "fly"})["error"]["code"] == -32602
    assert proto.handle({"id": 3, "method": "ping"})["error"]["code"] == -32600
    bad, c = call(proto, "navigate", {})
    assert bad and "missing" in c[0]["text"]
    bad, c = call(proto, "navigate", {"area": "kitchen", "speed": 9})
    assert bad and "unexpected" in c[0]["text"]
    bad, c = call(proto, "navigate", {"area": "garage"})
    assert bad and "Known areas" in c[0]["text"]
    bad, c = call(proto, "pick", {"object_id": "obj-999"})
    assert bad and "find_objects" in c[0]["text"]
    bad, c = call(proto, "run_skill", {"name": "rm_rf"})
    assert bad and "unknown skill" in c[0]["text"]
    bad, c = call(proto, "run_skill", {"name": "fetch", "args": {}})
    assert bad and "bad arguments" in c[0]["text"]


def test_atomic_tools_pick_and_place(proto):
    bad, c = call(proto, "find_objects", {"what": "toys"})
    found = json.loads(c[0]["text"])["found"]
    assert not bad and len(found) == 3
    assert call(proto, "pick", {"object_id": found[0]["id"]}) == (False, [{"type": "text", "text": "Holding the toy car."}])
    st = json.loads(call(proto, "get_status")[1][0]["text"])
    assert st["holding"] == "toy car" and st["area"] == "living room"
    assert not call(proto, "place_in", {"container": "toy box"})[0]
    bad, c = call(proto, "pick", {"object_id": found[0]["id"]})  # ids are single-use
    assert bad


def test_photo_is_image_content(proto):
    bad, c = call(proto, "take_photo")
    assert not bad and c[0]["type"] == "image" and c[0]["mimeType"] == "image/png" and c[0]["data"]


def test_skills_and_progress(proto):
    skills = json.loads(call(proto, "list_skills")[1][0]["text"])["skills"]
    fetch = next(s for s in skills if s["name"] == "fetch")
    assert fetch["required"] == ["what"]
    notes = []
    proto.notify = notes.append
    bad, c = call(proto, "run_skill", {"name": "fetch", "args": {"what": "glasses"}}, _meta={"progressToken": "p1"})
    assert not bad and c[0]["text"].endswith("✔ Delivered the glasses.")
    assert notes and all(n["method"] == "notifications/progress" and n["params"]["progressToken"] == "p1" for n in notes)
    assert [n["params"]["progress"] for n in notes] == list(range(1, len(notes) + 1))


def test_one_motion_at_a_time_and_stop():
    srv = RobotMCP(SimRobot(step=0.15))
    proto = Protocol(srv)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", call(proto, "run_skill", {"name": "tidy"})))
    t.start()
    time.sleep(0.25)
    bad, c = call(proto, "navigate", {"area": "kitchen"})
    assert bad and "busy" in c[0]["text"]
    assert not call(proto, "get_status")[0]  # read-only tools still answer
    assert "interrupted" in call(proto, "stop")[1][0]["text"]
    t.join(5)
    bad, c = out["r"]
    assert bad and "stopped" in c[0]["text"]
    assert not call(proto, "navigate", {"area": "kitchen"})[0]  # free again


def test_stop_when_idle_does_not_poison_next_action(proto):
    call(proto, "stop")
    assert not call(proto, "navigate", {"area": "kitchen"})[0]


def test_stdio_transport():
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "get_status", "arguments": {}}},
    ]
    inp = io.StringIO("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    out = io.StringIO()
    serve_stdio(RobotMCP(SimRobot(step=0)), inp, out)
    replies = {(m.get("id"), "error" in m): m for m in map(json.loads, out.getvalue().splitlines())}
    assert replies[(1, False)]["result"]["serverInfo"]["name"] == "hnbot"
    assert json.loads(replies[(2, False)]["result"]["content"][0]["text"])["robot"] == "sim-bajie"
    assert replies[(None, True)]["error"]["code"] == -32700


def test_cli_stdio_keeps_stdout_clean():
    env = dict(os.environ, HN_SIM_STEP="0", PYTHONPATH=os.path.dirname(os.path.dirname(__file__)))
    msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    p = subprocess.run([sys.executable, "-m", "hnbot.cli", "mcp"], input=msg, capture_output=True, text=True, env=env, timeout=30)
    out = [json.loads(line) for line in p.stdout.splitlines()]  # every stdout line is JSON-RPC
    assert out[0]["id"] == 1 and out[0]["result"]["tools"]
    assert "hnbot MCP server" in p.stderr


def _post(url, body, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json",
                                 "Accept": "application/json, text/event-stream", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, "", e.read().decode()


@pytest.fixture
def http_url():
    httpd = make_http_server(RobotMCP(SimRobot(step=0)), "127.0.0.1", 0, token="tok")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/mcp"
    httpd.shutdown()


def test_http_transport(http_url):
    auth = {"Authorization": "Bearer tok"}
    assert _post(http_url, {"jsonrpc": "2.0", "id": 1, "method": "ping"})[0] == 401
    assert _post(http_url, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"Authorization": "Bearer nope"})[0] == 401
    code, _, body = _post(http_url, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, auth)
    assert code == 200 and json.loads(body)["result"] == {}
    assert _post(http_url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, auth)[0] == 202
    assert _post(http_url.replace("/mcp", "/other"), {}, auth)[0] == 404
    # progress over SSE
    code, ctype, body = _post(http_url, {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
        "name": "run_skill", "arguments": {"name": "go", "args": {"area": "kitchen"}}, "_meta": {"progressToken": 7}}}, auth)
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    assert code == 200 and ctype.startswith("text/event-stream")
    assert events[0]["method"] == "notifications/progress" and events[-1]["id"] == 5
    assert events[-1]["result"]["content"][0]["text"].endswith("✔ Arrived at the kitchen.")


def test_network_bind_requires_token():
    with pytest.raises(SystemExit):
        make_http_server(RobotMCP(SimRobot(step=0)), "0.0.0.0", 0, token=None)


def test_official_sdk_client_if_installed():
    """Cross-check against the official MCP Python SDK (skipped when it isn't installed)."""
    mcp = pytest.importorskip("mcp")
    anyio = pytest.importorskip("anyio")
    if not hasattr(mcp, "Client"):
        pytest.skip("needs mcp>=2")

    async def run():
        env = dict(os.environ, HN_SIM_STEP="0", PYTHONPATH=os.path.dirname(os.path.dirname(__file__)))
        params = mcp.StdioServerParameters(command=sys.executable, args=["-m", "hnbot.cli", "mcp"], env=env)
        async with mcp.Client(params) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            res = await c.call_tool("run_skill", {"name": "go", "args": {"area": "bedroom"}})
            return names, res
    names, res = anyio.run(run)
    assert "run_skill" in names and not res.is_error
