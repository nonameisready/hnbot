"""Command line.

  hnbot telegram                       Telegram butler (long polling)
  hnbot bci [--eeg sim|cyton|...]      SSVEP brain control + flicker screen
  hnbot do tidy|fetch <what>|go <area>|come|dock|say <text>
  hnbot --skills my_skills.py do <your_skill> key=value ...   (your own skills)
  hnbot skills                         list every task, built-in and your own
  hnbot status | hnbot photo [-o file]
  hnbot doctor | hnbot rooms | hnbot gripper open|close   (real robot checks)
  hnbot ask "<natural language>"       parse like the butler, then run it
  hnbot mcp [--http]                   MCP server: let Claude / any MCP client drive the robot
  hnbot record --teleop web|keyboard|scripted --task "..." --out data/x   record demonstrations
  hnbot export-lerobot data/x --repo-id you/name [--push]               → LeRobotDataset
  hnbot joints                         joint/camera topics on the real robot (for HN_* settings)

Global: --robot sim|bajie (or env HN_ROBOT; default sim)
        --skills file.py[,module] (or env HN_SKILLS): load your own skills
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading


def _robot(args):
    from .robot import make_robot
    return make_robot(args.robot)


def _run_task(robot, task: str, **kw) -> int:
    from .skills import TaskRunner

    done = threading.Event()
    code = {"rc": 0}

    def on(kind, text):
        print(("✔ " if kind == "done" else "✖ " if kind in ("error", "stopped") else "… ") + text, flush=True)
        if kind != "progress":
            code["rc"] = 0 if kind == "done" else 1
            done.set()

    r = TaskRunner(robot, on_event=on)
    r.start(task, **kw)
    try:
        done.wait()
    except KeyboardInterrupt:
        r.stop()
        done.wait(10)
    return code["rc"]


def cmd_do(args) -> int:
    from .skills import BUILTIN, TASKS, parse_kwargs
    if args.task not in TASKS:
        sys.exit(f"unknown task '{args.task}'. Known: {', '.join(TASKS)}  (load your own with --skills)")
    if args.task not in BUILTIN:
        return _run_task(_robot(args), args.task, **parse_kwargs(args.rest))
    robot = _robot(args)
    rest = " ".join(args.rest).strip()
    kw = {}
    if args.task == "fetch":
        if not rest:
            sys.exit("usage: hnbot do fetch <object>")
        kw["what"] = rest
    elif args.task == "go":
        if not rest:
            sys.exit("usage: hnbot do go <area>")
        kw["area"] = rest
    elif args.task == "say":
        kw["text"] = rest or "Hello!"
    elif args.task == "tidy" and rest:
        kw["area"] = rest
    return _run_task(robot, args.task, **kw)


def cmd_ask(args) -> int:
    from .intents import parse
    intent = parse(" ".join(args.text), use_ai=not args.no_ai)
    print(f"→ {intent.action} {json.dumps(intent.args, ensure_ascii=False)} ({intent.source})")
    if intent.action in ("help",):
        return 2
    robot = _robot(args)
    if intent.action == "status":
        print(json.dumps(robot.status(), ensure_ascii=False, default=str))
        return 0
    if intent.action == "photo":
        return _photo(robot, args.out or "bajie.jpg")
    if intent.action == "stop":
        robot.cancel()
        return 0
    return _run_task(robot, intent.action, **intent.args)


def _photo(robot, out: str) -> int:
    img = robot.photo()
    if img[:4] == b"\x89PNG" and out.endswith(".jpg"):
        out = out[:-4] + ".png"
    with open(out, "wb") as f:
        f.write(img)
    print(os.path.abspath(out))
    return 0


def cmd_doctor(args) -> int:
    robot = _robot(args)
    if not hasattr(robot, "doctor"):
        print("doctor checks the real robot: run  hnbot --robot bajie doctor  on the Bajie")
        return 0
    bad = 0
    for name, ok, info in robot.doctor():
        bad += not ok
        print(f"{'✅' if ok else '❌'} {name:48} {info}")
    print("All good." if not bad else f"{bad} problem(s). See robot/README.md → Connecting the real Bajie.")
    return 1 if bad else 0


def cmd_rooms(args) -> int:
    robot = _robot(args)
    if not hasattr(robot, "rooms"):
        print(", ".join(robot.areas))
        return 0
    for o in robot.rooms(refresh=True):
        print(f"{o.only_name or o.obj_name}\t({len(o.bbox)} corner points)")
    return 0


def cmd_gripper(args) -> int:
    robot = _robot(args)
    if not hasattr(robot, "gripper"):
        print("simulator has no gripper control")
        return 0
    robot.gripper(args.state == "open")
    print(f"gripper {args.state}")
    return 0


def cmd_skills(args) -> int:
    import inspect
    from .skills import BUILTIN, TASKS
    for name, fn in TASKS.items():
        params = [p for p in inspect.signature(fn).parameters if p != "robot"]
        doc = (inspect.getdoc(fn) or "").split("\n")[0]
        print(f"{name:12} {'built-in' if name in BUILTIN else 'yours   '}  args: {', '.join(params) or '-'}  {doc}")
    return 0


def cmd_telegram(args) -> int:
    from .telegram_bot import run
    run(_robot(args))
    return 0


def cmd_bci(args) -> int:
    from .bci.bridge import BCIBridge
    from .bci.server import serve
    from .bci.ssvep import Decider
    from .bci.stream import BrainFlowSource, SimSource

    if args.eeg == "sim":
        source = SimSource(fs=250.0, channels=8, snr=args.sim_snr)
    else:
        chans = [int(c) for c in args.channels.split(",")] if args.channels else None
        source = BrainFlowSource(args.eeg, args.serial_port, args.ip_address, args.ip_port, chans)

    notify = None
    if args.notify:
        from .telegram_bot import Telegram, owner_ids
        token, owners = os.environ.get("TELEGRAM_ROBOT_TOKEN"), owner_ids()
        if not token or not owners:
            sys.exit("--notify needs TELEGRAM_ROBOT_TOKEN and TELEGRAM_OWNER_IDS")
        tg = Telegram(token)
        notify = lambda text: [tg.send(o, text) for o in owners]  # noqa: E731

    bridge = BCIBridge(source, _robot(args), window_s=args.window,
                       decider=Decider(threshold=args.threshold, hold=args.hold), notify=notify)
    httpd = serve(bridge, args.host, args.port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"Flicker screen: http://{args.host}:{args.port}/  (EEG: {args.eeg}, fs={source.fs:g} Hz, robot: {bridge.robot.name})")
    try:
        bridge.run()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.shutdown()
        httpd.shutdown()
    return 0


def cmd_mcp(args) -> int:
    from . import mcp_server
    if not args.http:
        # stdout carries the protocol: keep stray prints (SDKs, logs) off it
        proto_out, sys.stdout = sys.stdout, sys.stderr
        robot = _robot(args)
        srv = mcp_server.RobotMCP(robot)
        sys.stderr.write(f"hnbot MCP server (stdio) · robot: {robot.name} · {len(srv.tools)} tools\n")
        mcp_server.serve_stdio(srv, out=proto_out)
        return 0
    return mcp_server.main(_robot(args), http=True, host=args.host, port=args.port)


def cmd_record(args) -> int:
    from .joints import make_joints
    from .record import run
    from .teleop import KeyboardTeleop, ScriptedTeleop, WebTeleop
    io = make_joints(args.robot)
    if args.teleop == "keyboard":
        tele = KeyboardTeleop()
    elif args.teleop == "web":
        tele = WebTeleop(args.host, args.port, os.environ.get("HN_TELEOP_TOKEN") or None)
    else:
        tele = ScriptedTeleop(episodes=args.episodes or 5, seed=args.seed)
    run(io, tele, args.out, fps=args.fps, task=args.task, max_episodes=args.episodes)
    return 0


def cmd_export(args) -> int:
    from .lerobot_export import export
    export(args.raw, args.repo_id, args.out, push=args.push, use_videos=not args.images, private=not args.public)
    return 0


def cmd_joints(args) -> int:
    from .joints import topics_report
    for line in topics_report():
        print(line)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hnbot", description="HumanNode apps for the ECOVACS Bajie robot")
    p.add_argument("--robot", default=None, help="sim | bajie (default: $HN_ROBOT or sim)")
    p.add_argument("--skills", default=None, help="your skill files/modules, comma-separated (default: $HN_SKILLS)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("telegram", help="run the Telegram butler").set_defaults(fn=cmd_telegram)

    b = sub.add_parser("bci", help="SSVEP brain control with the NeuroNode EEG")
    b.add_argument("--eeg", default="sim", help="sim | synthetic | cyton | cyton_daisy | cyton_wifi | cyton_daisy_wifi")
    b.add_argument("--serial-port", default="", help="e.g. /dev/ttyUSB0 or COM3")
    b.add_argument("--ip-address", default="", help="amplifier IP for *_wifi boards")
    b.add_argument("--ip-port", type=int, default=0)
    b.add_argument("--channels", default="", help="0-based EEG channel indices on O1/Oz/O2/PO*, e.g. 5,6,7")
    b.add_argument("--window", type=float, default=2.0, help="analysis window seconds")
    b.add_argument("--threshold", type=float, default=0.35)
    b.add_argument("--hold", type=int, default=3, help="consecutive windows (x0.25 s) before firing")
    b.add_argument("--sim-snr", type=float, default=0.6)
    b.add_argument("--host", default="127.0.0.1")
    b.add_argument("--port", type=int, default=8765)
    b.add_argument("--notify", action="store_true", help="send alerts/results to Telegram owners")
    b.set_defaults(fn=cmd_bci)

    d = sub.add_parser("do", help="run one task")
    d.add_argument("task", help="tidy | fetch | go | come | dock | say | one of your skills")
    d.add_argument("rest", nargs="*")
    d.set_defaults(fn=cmd_do)

    a = sub.add_parser("ask", help="natural-language request")
    a.add_argument("text", nargs="+")
    a.add_argument("--no-ai", action="store_true")
    a.add_argument("-o", "--out", default=None)
    a.set_defaults(fn=cmd_ask)

    sub.add_parser("status").set_defaults(fn=lambda a: print(json.dumps(_robot(a).status(), ensure_ascii=False, default=str)) or 0)
    ph = sub.add_parser("photo")
    ph.add_argument("-o", "--out", default="bajie.jpg")
    ph.set_defaults(fn=lambda a: _photo(_robot(a), a.out))

    sub.add_parser("skills", help="list all tasks, including your own").set_defaults(fn=cmd_skills)
    sub.add_parser("doctor", help="check every Bajie ROS 2 interface").set_defaults(fn=cmd_doctor)
    sub.add_parser("rooms", help="list rooms in the robot's semantic map").set_defaults(fn=cmd_rooms)
    g = sub.add_parser("gripper", help="open/close the gripper (safe first test)")
    g.add_argument("state", choices=["open", "close"])
    g.set_defaults(fn=cmd_gripper)

    m = sub.add_parser("mcp", help="MCP server for Claude / any MCP client (stdio, or --http)")
    m.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
    m.add_argument("--host", default="127.0.0.1", help="HTTP bind address; non-local needs HN_MCP_TOKEN")
    m.add_argument("--port", type=int, default=8765)
    m.set_defaults(fn=cmd_mcp)

    r = sub.add_parser("record", help="teleoperate and record demonstrations (for LeRobot)")
    r.add_argument("--teleop", choices=["web", "keyboard", "scripted"], default="web")
    r.add_argument("--task", default="", help='language instruction stored with each episode, e.g. "pick up the toy"')
    r.add_argument("--out", default="data/demos", help="raw recording folder (episodes are appended)")
    r.add_argument("--fps", type=int, default=15)
    r.add_argument("--episodes", type=int, default=None, help="stop after this many saved episodes")
    r.add_argument("--host", default="127.0.0.1", help="web teleop bind address; non-local needs HN_TELEOP_TOKEN")
    r.add_argument("--port", type=int, default=8770)
    r.add_argument("--seed", type=int, default=0, help="scripted demos: random seed")
    r.set_defaults(fn=cmd_record)

    e = sub.add_parser("export-lerobot", help="convert recorded episodes into a LeRobotDataset")
    e.add_argument("raw", help="folder written by hnbot record")
    e.add_argument("--repo-id", required=True, help="e.g. yourname/bajie_pick_toy")
    e.add_argument("--out", default=None, help="dataset folder (default datasets/<name>)")
    e.add_argument("--push", action="store_true", help="upload to the Hugging Face Hub (huggingface-cli login first)")
    e.add_argument("--public", action="store_true", help="with --push: make the dataset public")
    e.add_argument("--images", action="store_true", help="store PNG frames instead of encoding videos")
    e.set_defaults(fn=cmd_export)

    sub.add_parser("joints", help="list joint / camera / base topics on the robot").set_defaults(fn=cmd_joints)

    args = p.parse_args(argv)
    from .skills import load_plugins
    load_plugins(args.skills)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
