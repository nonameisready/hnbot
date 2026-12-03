"""BajieRos against a fake ROS 2 graph (no rclpy needed).

The fakes mirror the field names and constants of the official common_msgs
.action/.msg definitions, so a typo in an interface name or field fails here.
"""
import sys
import threading
import time
import types

import pytest


# ── tiny fake rclpy ────────────────────────────────────────────────────────
class Fut:
    def __init__(self):
        self._done, self._res, self._cbs = False, None, []

    def set(self, r):
        self._res, self._done = r, True
        for cb in self._cbs:
            cb(self)

    def add_done_callback(self, cb):
        self._cbs.append(cb) if not self._done else cb(self)

    def result(self):
        return self._res


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


SERVERS = {}   # path -> handler(goal, handle) -> result (may block)
LOG = []


class GoalHandle:
    def __init__(self, path, goal):
        self.accepted = True
        self.cancelled = threading.Event()
        self._res = Fut()
        handler = SERVERS[path]

        def run():
            LOG.append((path, goal))
            self._res.set(NS(result=handler(goal, self)))
        threading.Thread(target=run, daemon=True).start()

    def get_result_async(self):
        return self._res

    def cancel_goal_async(self):
        self.cancelled.set()
        f = Fut()
        f.set(None)
        return f


class ActionClient:
    def __init__(self, node, typ, path):
        self.path = path

    def wait_for_server(self, timeout_sec=0):
        return self.path in SERVERS

    def send_goal_async(self, goal):
        f = Fut()
        f.set(GoalHandle(self.path, goal))
        return f


class Node:
    def __init__(self, name):
        self.subs = {}

    def create_subscription(self, typ, topic, cb, qos):
        self.subs[topic] = cb

    def get_logger(self):
        return NS(info=lambda m: LOG.append(("log", m)))


def action_type(consts=None, goal_fields=None):
    consts = consts or {}
    goal_fields = goal_fields or {}

    class Goal:
        def __init__(self):
            for k, v in goal_fields.items():
                setattr(self, k, v() if callable(v) else v)
    for k, v in consts.items():
        setattr(Goal, k, v)
    return NS(Goal=Goal)


def install_fakes(monkeypatch):
    rclpy = types.ModuleType("rclpy")
    rclpy.ok = lambda: True
    rclpy.init = lambda: None
    mods = {
        "rclpy": rclpy,
        "rclpy.action": NS(ActionClient=ActionClient),
        "rclpy.node": NS(Node=Node),
        "rclpy.executors": NS(MultiThreadedExecutor=lambda: NS(add_node=lambda n: None, spin=lambda: None)),
        "sensor_msgs": NS(), "sensor_msgs.msg": NS(Image=object),
        "common_msgs": NS(),
        "common_msgs.msg": NS(BatteryState=object),
        "common_msgs.action": NS(
            MapManager=action_type({"INSERT": 0, "QUERY": 1}, {"cmd": 0}),
            AreaNav=action_type({}, {"module_name": "", "object_area": list, "obj_level": 0, "direction_edge": list}),
            Search=action_type({"AREA_TYPE_POINT": -1, "AREA_TYPE_AREA": 1, "AREA_TYPE_TOY_AREA": 4},
                               {"task_id": "", "name": "", "area_type": 0, "destinations": list}),
            ArmAdaptivePose=action_type({"TASK_ARM_ADAPTIVE": 1, "TASK_PALLET_ADAPTIVE": 2, "OBSERVATON_ID_FIRST": 0,
                                         "GRIPPER_CLOSE": 0, "GRIPPER_OPEN": 1},
                                        {"task_type": 0, "task_id": 0, "gripper_type": 0, "poses_six_d": None}),
            RobotControl=action_type(),
            Recharge=action_type(),
        ),
        "nav2_msgs": NS(), "nav2_msgs.action": NS(NavigateToPose=action_type({}, {"pose": None})),
        "control_msgs": NS(),
        "control_msgs.action": NS(GripperCommand=action_type({}, {"command": lambda: NS(position=0.0, max_effort=0.0)})),
    }
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")


def pose(frame=""):
    return NS(header=NS(frame_id=frame), pose=NS())


ROOMS = [NS(only_name="客厅", obj_name="客厅", obj_level=1, bbox=["p1", "p2", "p3", "p4"], direction_edge=["e1"]),
         NS(only_name="主卧", obj_name="卧室", obj_level=1, bbox=["q"], direction_edge=[]),
         NS(only_name="沙发", obj_name="沙发", obj_level=2, bbox=[], direction_edge=[])]


@pytest.fixture
def robot(monkeypatch):
    install_fakes(monkeypatch)
    SERVERS.clear()
    LOG.clear()
    SERVERS["/map_manager"] = lambda g, h: NS(err_code=0, result=ROOMS)
    SERVERS["/nav2_area_navi_points"] = lambda g, h: NS(result_state=0, area_nav_pose=pose())
    SERVERS["/navigate_to_pose"] = lambda g, h: NS(result=None)
    SERVERS["/searching_manager_action"] = lambda g, h: NS(error_code=0, object_boxes_6dpose=["pose_a", "pose_b"], message="")
    SERVERS["/arm/adaptive"] = lambda g, h: NS(result=0, message="")
    SERVERS["/recharge/action"] = lambda g, h: NS(error_code=0, message="")
    from hnbot.bajie_ros import BajieRos
    return BajieRos(server_timeout=0.1, task_timeout=3)


def sent(path):
    return [g for p, g in LOG if p == path]


def test_translation_and_room_matching():
    from hnbot.bajie_ros import AREAS_EN_ZH, pick_room, to_robot_name
    assert to_robot_name("toy car") == "玩具汽车"
    assert to_robot_name("my water bottle please") == "水瓶"
    assert to_robot_name("眼镜") == "眼镜"
    assert to_robot_name("living room", AREAS_EN_ZH) == "客厅"
    assert pick_room(ROOMS, "卧室").only_name == "主卧"
    assert pick_room(ROOMS, "厨房") is None


def test_navigate_uses_semantic_map_then_nav2(robot):
    robot.navigate("living room")
    g = sent("/nav2_area_navi_points")[0]
    assert g.object_area == ["p1", "p2", "p3", "p4"] and g.obj_level == 1 and g.direction_edge == ["e1"]
    assert sent("/navigate_to_pose")[0].pose.header.frame_id == "map"
    assert robot.area == "living room"


def test_unknown_room_lists_known_rooms(robot):
    from hnbot.robot import RobotError
    with pytest.raises(RobotError, match="Known rooms: .*客厅"):
        robot.navigate("kitchen")


def test_find_pick_place(robot):
    found = robot.find("toys", "living room")
    assert len(found) == 2 and found[0].area == ""
    s = sent("/searching_manager_action")[0]
    assert s.name == "玩具" and s.area_type == -1
    robot.pick(found[0])
    a = sent("/arm/adaptive")[0]
    assert (a.task_type, a.gripper_type, a.poses_six_d) == (1, 0, "pose_a")
    robot.place_in("tray")
    b = sent("/arm/adaptive")[1]
    assert (b.task_type, b.gripper_type) == (2, 1) and robot.holding is None


def test_error_codes_are_explained(robot):
    from hnbot.robot import RobotError
    SERVERS["/arm/adaptive"] = lambda g, h: NS(result=36868, message="")
    with pytest.raises(RobotError, match="out of arm workspace"):
        robot.pick(robot.find("cup")[0])


def test_missing_server_is_clear(robot):
    from hnbot.robot import RobotError
    del SERVERS["/recharge/action"]
    with pytest.raises(RobotError, match="/recharge/action is not running"):
        robot.dock()


def test_cancel_stops_running_goal(robot):
    from hnbot.robot import Cancelled

    def slow(g, h):
        h.cancelled.wait(3)
        return NS(error_code=0, message="")
    SERVERS["/recharge/action"] = slow
    err = {}

    def run():
        try:
            robot.dock()
        except Exception as e:
            err["e"] = e
    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.2)
    robot.cancel()
    t.join(3)
    assert isinstance(err.get("e"), Cancelled)


def test_full_tidy_task_on_bajie(robot):
    from hnbot.skills import TaskRunner
    events = []
    r = TaskRunner(robot, on_event=lambda k, t: events.append((k, t)))
    r.start("tidy")
    r.wait(5)
    assert events[-1][0] == "done", events
    assert "put 2 toy(s) in the tray" in events[-1][1]


def test_image_to_jpeg():
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    from hnbot.bajie_ros import image_to_jpeg
    w, h = 4, 2
    data = np.zeros((h, w, 3), np.uint8)
    data[..., 2] = 255  # blue in BGR
    msg = NS(encoding="bgr8", width=w, height=h, step=w * 3, data=data.tobytes())
    jpg = image_to_jpeg(msg)
    assert jpg[:2] == b"\xff\xd8"
