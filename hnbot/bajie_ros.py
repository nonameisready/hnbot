"""Real ECOVACS Bajie backend over ROS 2 (rclpy + common_msgs).

Built from the official `ecovacs-bajie-rosmsg` repository and its
"ROS2 Humble 高阶开发 SOP". There is no separate Python SDK: the robot exposes
its abilities as ROS 2 actions / services / topics, and this file calls them.

Run it ON THE ROBOT (aarch64, Ubuntu 22.04, ROS 2 Humble) after:

    source /opt/ros/humble/setup.bash
    source ~/bajie_ws/install/setup.bash          # common_msgs built here
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    export CYCLONEDDS_URI=file:///factory/default.xml

Interfaces used (all marked releasable in the SOP; ✅ = verified on a robot by ECOVACS):
  /map_manager                  MapManager       query rooms (semantic map)
  /nav2_area_navi_points        AreaNav          room navigation (polygon from the map)
  /navigate_to_pose             NavigateToPose   (Nav2) drive to the pose AreaNav returns
  /searching_manager_action     Search      ✅   find objects → 6D grasp poses
  /arm/adaptive                 ArmAdaptivePose  adaptive grasp / tray placement
  /hand_controller/gripper_cmd  GripperCommand ✅ open (0.0) / close (0.3)
  /robot/control                RobotControl ✅  head pitch / lift
  /recharge/action              Recharge         go back to the dock
  /power/battery/state          BatteryState ✅  battery
  /berxel_upper/berxel_upper/color/image_raw    head camera

⚠ Items marked "template" in the SOP (navigation chaining, arm adaptive) are
not yet verified on hardware by ECOVACS either. Run `hnbot --robot bajie doctor`
first, then test step by step (see robot/README.md).

Object and room names: Bajie's vision and semantic map use Chinese labels
(玩具, 鞋子, 客厅…). English requests are translated with `to_robot_name`.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional

from .robot import Cancelled, Robot, RobotError, Seen

# ─── English → robot (Chinese) vocabulary ───────────────────────────────────
NAMES_EN_ZH = {
    "toy": "玩具", "toys": "玩具", "toy car": "玩具汽车", "plush": "玩偶", "plush toy": "玩偶", "doll": "玩偶",
    "teddy bear": "玩偶", "building block": "玩具积木", "blocks": "玩具积木", "ball": "玩具球",
    "water bottle": "水瓶", "bottle": "水瓶", "water": "水瓶", "cup": "杯子", "mug": "杯子",
    "glasses": "眼镜", "remote": "遥控器", "remote control": "遥控器", "phone": "手机", "keys": "钥匙",
    "medicine": "药", "pill box": "药盒", "tissues": "纸巾", "book": "书", "slippers": "拖鞋", "shoes": "鞋子",
    "shoe": "鞋子", "snack": "零食", "apple": "苹果", "pen": "笔",
}
AREAS_EN_ZH = {
    "living room": "客厅", "kitchen": "厨房", "bedroom": "卧室", "dining room": "餐厅",
    "study": "书房", "bathroom": "卫生间", "balcony": "阳台", "toy area": "玩具区",
}


def to_robot_name(name: str, table: dict = NAMES_EN_ZH) -> str:
    n = name.strip().lower()
    if n in table:
        return table[n]
    for en in sorted(table, key=len, reverse=True):
        if en in n:
            return table[en]
    return name.strip()


def pick_room(rooms: list, wanted_zh: str):
    """Choose the semantic-map room whose name matches (exact, then substring)."""
    def names(o):
        return [getattr(o, "only_name", "") or "", getattr(o, "obj_name", "") or ""]
    for o in rooms:
        if wanted_zh in names(o):
            return o
    for o in rooms:
        if any(wanted_zh and (wanted_zh in n or (n and n in wanted_zh)) for n in names(o)):
            return o
    return None


def image_to_jpeg(msg) -> bytes:
    """sensor_msgs/Image → JPEG bytes, without cv_bridge if unavailable."""
    import io

    import numpy as np
    enc = (msg.encoding or "rgb8").lower()
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if ch is None:
        raise RobotError(f"unsupported image encoding {msg.encoding}")
    arr = buf.reshape(msg.height, msg.step)[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    if enc.startswith("bgr"):
        arr = arr[..., [2, 1, 0] + ([3] if ch == 4 else [])]
    try:
        from PIL import Image
        mode = {1: "L", 3: "RGB", 4: "RGBA"}[ch]
        im = Image.fromarray(arr.squeeze() if ch == 1 else arr, mode).convert("RGB")
        out = io.BytesIO()
        im.save(out, "JPEG", quality=85)
        return out.getvalue()
    except ImportError:
        import cv2  # present on the robot (SOP uses cv_bridge/cv2)
        bgr = arr[..., ::-1] if ch >= 3 else arr
        ok, jpg = cv2.imencode(".jpg", bgr[..., :3] if ch == 4 else bgr)
        if not ok:
            raise RobotError("JPEG encoding failed")
        return jpg.tobytes()


ERRORS = {
    10016: "navigation parameters invalid", 10129: "vision model timeout", 10132: "no valid object recognised",
    28674: "route search failed", 28675: "goal unreachable", 28676: "path blocked",
    28677: "not relocalised — run relocation first", 36864: "arm execution failed", 36866: "arm trajectory planning failed",
    36868: "target out of arm workspace", 36870: "inverse kinematics failed", 36881: "bad arm parameters",
    36883: "adaptive grasp failed", 36969: "TF disconnected", 131072: "could not compute area navigation point",
    208896: "docking timeout", 208897: "dock reflector not found",
}


def explain(code: int) -> str:
    return f"code {code}: {ERRORS.get(int(code), 'see SOP §7.4')}"


class BajieRos(Robot):
    name = "bajie"
    tray_name = "tray"  # items ride on Bajie's own carry tray

    ACTIONS = {
        "map": ("/map_manager", "common_msgs.action", "MapManager"),
        "area_nav": ("/nav2_area_navi_points", "common_msgs.action", "AreaNav"),
        "nav2": ("/navigate_to_pose", "nav2_msgs.action", "NavigateToPose"),
        "search": ("/searching_manager_action", "common_msgs.action", "Search"),
        "arm": ("/arm/adaptive", "common_msgs.action", "ArmAdaptivePose"),
        "gripper": ("/hand_controller/gripper_cmd", "control_msgs.action", "GripperCommand"),
        "body": ("/robot/control", "common_msgs.action", "RobotControl"),
        "recharge": ("/recharge/action", "common_msgs.action", "Recharge"),
    }
    HEAD_IMAGE = "/berxel_upper/berxel_upper/color/image_raw"
    BATTERY = "/power/battery/state"

    def __init__(self, server_timeout: float = 5.0, task_timeout: float = 180.0):
        try:
            import rclpy
            from rclpy.action import ActionClient
            from rclpy.executors import MultiThreadedExecutor
            from rclpy.node import Node
        except ImportError as e:  # pragma: no cover - only on the robot
            raise RobotError("rclpy not found. Run on the robot after `source /opt/ros/humble/setup.bash` "
                             "and `source ~/bajie_ws/install/setup.bash` (see robot/README.md).") from e
        import importlib

        if os.environ.get("RMW_IMPLEMENTATION") != "rmw_cyclonedds_cpp":
            print("⚠ RMW_IMPLEMENTATION is not rmw_cyclonedds_cpp; Bajie nodes may be invisible.")
        self.server_timeout, self.task_timeout = server_timeout, task_timeout
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("humannode_hnbot")
        self.types: dict[str, Any] = {}
        self.clients: dict[str, Any] = {}
        for key, (path, mod, cls) in self.ACTIONS.items():
            try:
                t = getattr(importlib.import_module(mod), cls)
            except Exception:
                continue  # reported by doctor()
            self.types[key] = t
            self.clients[key] = ActionClient(self.node, t, path)

        self._img = None
        self._battery = None
        from sensor_msgs.msg import Image
        self.node.create_subscription(Image, self.HEAD_IMAGE, lambda m: setattr(self, "_img", m), 1)
        try:
            from common_msgs.msg import BatteryState
            self.node.create_subscription(BatteryState, self.BATTERY, lambda m: setattr(self, "_battery", m), 1)
        except ImportError:
            pass

        self._exec = MultiThreadedExecutor()
        self._exec.add_node(self.node)
        threading.Thread(target=self._exec.spin, daemon=True).start()

        self._active = None  # current goal handle (for cancel)
        self._cancelled = threading.Event()
        self._rooms_cache: Optional[list] = None
        self.area = "unknown"
        self.holding: Optional[str] = None

    # ── plumbing ──
    @staticmethod
    def _wait(fut, timeout: float):
        ev = threading.Event()
        fut.add_done_callback(lambda _f: ev.set())
        if not ev.wait(timeout):
            raise RobotError("timed out waiting for the robot")
        return fut.result()

    def _goal(self, key: str, fill: Callable[[Any], None], timeout: Optional[float] = None):
        if self._cancelled.is_set():
            self._cancelled.clear()
            raise Cancelled("stopped")
        client = self.clients.get(key)
        if client is None:
            raise RobotError(f"{self.ACTIONS[key][0]} interface type not installed (build common_msgs / nav2_msgs)")
        if not client.wait_for_server(timeout_sec=self.server_timeout):
            raise RobotError(f"{self.ACTIONS[key][0]} is not running on the robot")
        goal = self.types[key].Goal()
        fill(goal)
        gh = self._wait(client.send_goal_async(goal), 15)
        if not gh.accepted:
            raise RobotError(f"{self.ACTIONS[key][0]} rejected the goal")
        self._active = gh
        try:
            res = self._wait(gh.get_result_async(), timeout or self.task_timeout)
        finally:
            self._active = None
        if self._cancelled.is_set():
            self._cancelled.clear()
            raise Cancelled("stopped")
        return res.result

    @staticmethod
    def _code(result, *fields) -> int:
        for f in fields:
            if hasattr(result, f):
                return int(getattr(result, f))
        return 0

    # ── interface ──
    def status(self) -> dict:
        out = {"robot": "bajie", "mode": "ros2", "area": self.area, "holding": self.holding}
        b = self._battery
        if b is not None:
            pct = b.percent if b.percent > 1.0 else b.percent * 100
            out["battery"] = f"{pct:.0f}%"
            out["charging"] = {1: "charging", 2: "discharging", 3: "not charging", 4: "full"}.get(b.status, "unknown")
        else:
            out["battery"] = "no data yet"
        return out

    def rooms(self, refresh: bool = False) -> list:
        if self._rooms_cache is None or refresh:
            mm = self.types["map"]
            res = self._goal("map", lambda g: setattr(g, "cmd", mm.Goal.QUERY), 30)
            if res.err_code != 0:
                raise RobotError(f"semantic map query failed ({res.err_code}). Has the home been mapped?")
            self._rooms_cache = [o for o in res.result if int(getattr(o, "obj_level", 0)) == 1]
        return self._rooms_cache

    def navigate(self, area: str) -> None:
        area_l = area.strip().lower()
        if area_l in ("dock", "charger"):
            return self.dock()
        if area_l == "user":
            # The public interfaces have no person tracking. If HN_USER_ROOM is set
            # (e.g. "living room" / 客厅) go there; otherwise stay where we are.
            area_l = os.environ.get("HN_USER_ROOM", "").strip().lower()
            if not area_l:
                return
        zh = to_robot_name(area_l, AREAS_EN_ZH)
        room = pick_room(self.rooms(), zh)
        if room is None:
            known = ", ".join(sorted({o.only_name or o.obj_name for o in self.rooms()})) or "none"
            raise RobotError(f"room '{area}' ({zh}) not in the semantic map. Known rooms: {known}")

        def fill(g):
            g.module_name = "humannode_hnbot"
            g.obj_level = 1
            g.object_area = list(room.bbox)
            g.direction_edge = list(room.direction_edge)

        res = self._goal("area_nav", fill)
        if res.result_state != 0:
            raise RobotError(f"area navigation: {explain(res.result_state)}")
        # AreaNav computes a navigation pose for the room; drive there with Nav2.
        if "nav2" in self.clients and os.environ.get("HN_BAJIE_NAV2", "1") != "0":
            pose = res.area_nav_pose
            if not pose.header.frame_id:
                pose.header.frame_id = "map"
            self._goal("nav2", lambda g: setattr(g, "pose", pose))
        self.area = area_l

    def find(self, what: str, area: Optional[str] = None) -> list[Seen]:
        S = self.types["search"]
        zh = to_robot_name(what)

        def fill(g):
            g.task_id = f"hn_{int(time.time())}"
            g.name = zh
            if zh == "玩具":
                g.area_type = S.Goal.AREA_TYPE_TOY_AREA if area is None else S.Goal.AREA_TYPE_POINT
            else:
                g.area_type = S.Goal.AREA_TYPE_POINT  # search around where the robot is

        res = self._goal("search", fill)
        if res.error_code not in (0,) or not res.object_boxes_6dpose:
            return []
        # area "" = "right here": the grasp poses are relative to where we stand
        return [Seen(f"{what}", "", p) for p in res.object_boxes_6dpose]

    def pick(self, obj: Seen) -> None:
        if self.holding:
            raise RobotError(f"already holding {self.holding}")
        A = self.types["arm"]

        def fill(g):
            g.task_type = A.Goal.TASK_ARM_ADAPTIVE
            g.task_id = A.Goal.OBSERVATON_ID_FIRST
            g.gripper_type = A.Goal.GRIPPER_CLOSE
            g.poses_six_d = obj.ref

        res = self._goal("arm", fill)
        if res.result != 0:
            raise RobotError(f"grasp failed: {explain(res.result)}")
        self.holding = obj.name

    def place_in(self, container: str) -> None:
        """Bajie carries items on its own tray (5 kg); we place into the tray."""
        if not self.holding:
            raise RobotError("nothing in the gripper")
        A = self.types["arm"]

        def fill(g):
            g.task_type = A.Goal.TASK_PALLET_ADAPTIVE
            g.task_id = A.Goal.OBSERVATON_ID_FIRST
            g.gripper_type = A.Goal.GRIPPER_OPEN

        res = self._goal("arm", fill)
        if res.result != 0:
            raise RobotError(f"placing on tray failed: {explain(res.result)}")
        self.holding = None

    def hand_over(self) -> None:
        # Safest handover with the public interfaces: the object rides on the tray.
        if self.holding:
            self.place_in("tray")

    def gripper(self, open_: bool) -> None:
        def fill(g):
            g.command.position = 0.0 if open_ else 0.3
            g.command.max_effort = 30.0
        self._goal("gripper", fill, 20)

    def photo(self) -> bytes:
        deadline = time.time() + 3
        while self._img is None and time.time() < deadline:
            time.sleep(0.05)
        if self._img is None:
            raise RobotError(f"no image on {self.HEAD_IMAGE}")
        return image_to_jpeg(self._img)

    def say(self, text: str) -> None:
        # The public ROS interfaces have no TTS. If you have a command that
        # speaks on the robot (e.g. its OpenClaw voice tool), set HN_TTS_CMD.
        cmd = os.environ.get("HN_TTS_CMD")
        if cmd:
            import subprocess
            subprocess.run([*cmd.split(), text], timeout=30, check=False)
        else:
            self.node.get_logger().info(f"[say] {text}")

    def dock(self) -> None:
        res = self._goal("recharge", lambda g: None, 300)
        if res.error_code != 0:
            raise RobotError(f"recharge: {explain(res.error_code)}")
        self.area = "dock"

    def cancel(self) -> None:
        self._cancelled.set()
        gh = self._active
        if gh is not None:
            gh.cancel_goal_async()

    # ── diagnostics ──
    def doctor(self) -> list[tuple[str, bool, str]]:
        rows = []
        for key, (path, mod, cls) in self.ACTIONS.items():
            if key not in self.clients:
                rows.append((path, False, f"{mod}.{cls} not importable"))
                continue
            ok = self.clients[key].wait_for_server(timeout_sec=self.server_timeout)
            rows.append((path, ok, cls if ok else "server not running"))
        time.sleep(1.0)
        rows.append((self.HEAD_IMAGE, self._img is not None, "receiving" if self._img is not None else "no frames"))
        rows.append((self.BATTERY, self._battery is not None, self.status().get("battery", "")))
        try:
            names = [o.only_name or o.obj_name for o in self.rooms(refresh=True)]
            rows.append(("semantic map rooms", bool(names), ", ".join(names) or "none — map the home first"))
        except Exception as e:
            rows.append(("semantic map rooms", False, str(e)))
        return rows
