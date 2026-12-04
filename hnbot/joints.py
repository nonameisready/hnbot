"""Joint-level robot I/O for teleoperation and demonstration recording.

The skills in skills.py use high-level abilities (navigate, pick, …). Learning
policies (ACT, Diffusion Policy, SmolVLA, π0 …) instead need low-level data:
the joint state and the commanded joint targets at a fixed rate, plus camera
images. `JointIO` is that interface:

    io.read()          -> (state: list[float], images: {camera: PNG/JPEG bytes})
    io.act(action)     -> send one action (joint targets + base velocity)
    io.stop()          -> hold position, stop the base

State  = 6 arm joints (rad) + gripper (0 open … 1 closed) + lift (m)        → 8 values
Action = the same 8 targets + base linear velocity (m/s) + base yaw rate (rad/s) → 10 values

Backends:
* `SimArm`      - a kinematic simulator with rendered cameras (needs numpy for images)
* `BajieJoints` - the real robot over ROS 2; topic names are configurable (see below)
"""
from __future__ import annotations

import math
import os
import struct
import threading
import time
import zlib
from typing import Optional

ARM = [f"arm_joint{i}" for i in range(1, 7)]
STATE_NAMES = ARM + ["gripper", "lift"]
ACTION_NAMES = STATE_NAMES + ["base_vx", "base_wz"]

# Per-dimension limits for STATE_NAMES (+ base): used to clamp actions and scale teleop steps.
LIMITS = {
    "arm_joint1": (-2.9, 2.9), "arm_joint2": (-1.8, 1.8), "arm_joint3": (-2.6, 2.6),
    "arm_joint4": (-2.9, 2.9), "arm_joint5": (-1.9, 1.9), "arm_joint6": (-3.1, 3.1),
    "gripper": (0.0, 1.0), "lift": (0.0, 0.44),
    "base_vx": (-0.4, 0.4), "base_wz": (-1.0, 1.0),
}
HOME = [0.0, -0.6, 1.4, 0.0, 0.8, 0.0, 0.0, 0.10]
SHOULDER_Z = 0.25  # simulator: shoulder height above the floor at lift = 0 (m)


def clamp_action(action: list[float]) -> list[float]:
    if len(action) != len(ACTION_NAMES):
        raise ValueError(f"action needs {len(ACTION_NAMES)} values ({', '.join(ACTION_NAMES)}), got {len(action)}")
    return [min(max(float(v), LIMITS[n][0]), LIMITS[n][1]) for n, v in zip(ACTION_NAMES, action)]


def png_bytes(rgb, w: int, h: int) -> bytes:
    """Encode raw RGB bytes (h*w*3) as PNG with the standard library."""
    raw = b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b""))


class JointIO:
    name = "joints"
    robot_type = "ecovacs_bajie"
    state_names = STATE_NAMES
    action_names = ACTION_NAMES
    cameras: dict[str, tuple[int, int]] = {}  # name -> (width, height)

    def read(self) -> tuple[list[float], dict[str, bytes]]: ...
    def act(self, action: list[float]) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


# ─── simulator ──────────────────────────────────────────────────────────────
class SimArm(JointIO):
    """Joints follow their targets at a limited speed; two rendered cameras.

    The scene: a planar view of the arm (head camera) and a close-up showing the
    gripper and a coloured block (wrist camera). Crude, but the images change with
    the robot's state, which is what a data pipeline test needs.
    """

    name = "sim-joints"
    cameras = {"head": (160, 120), "wrist": (128, 96)}

    def __init__(self, max_speed: float = 1.5, images: bool = True, seed: int = 0):
        self.q = list(HOME)
        self.base = [0.0, 0.0, 0.0]  # x, y, yaw
        self.max_speed = max_speed
        self._target = list(HOME)
        self._vel = [0.0, 0.0]
        self._t = time.monotonic()
        self._lock = threading.Lock()
        self.block = [0.55, 0.0]  # object position in the arm plane (x forward, z up)
        self.held = False
        self.images = images
        try:
            import numpy as np  # noqa: F401
        except ImportError:
            self.images = False
        import random
        self._rng = random.Random(seed)

    def reset_scene(self):
        with self._lock:
            self.q = list(HOME)
            self._target = list(HOME)
            self.block = [0.45 + self._rng.random() * 0.2, 0.0]
            self.held = False

    # forward kinematics in the arm plane (joints 2, 3, 5 bend; 1 rotates the base view)
    def tip(self, q=None) -> tuple[float, float]:
        q = q or self.q
        l1, l2, l3 = 0.32, 0.30, 0.12
        a1 = math.pi / 2 + q[1]
        a2 = a1 - q[2]
        a3 = a2 - q[4]
        x = l1 * math.cos(a1) + l2 * math.cos(a2) + l3 * math.cos(a3)
        z = SHOULDER_Z + q[7] + l1 * math.sin(a1) + l2 * math.sin(a2) + l3 * math.sin(a3)
        return x, z

    def _step(self):
        now = time.monotonic()
        dt = min(now - self._t, 0.2)
        self._t = now
        for i, tgt in enumerate(self._target):
            d = tgt - self.q[i]
            lim = self.max_speed * dt * (0.25 if i == 7 else 1.0)
            self.q[i] += max(-lim, min(lim, d))
        vx, wz = self._vel
        self.base[2] += wz * dt
        self.base[0] += vx * dt * math.cos(self.base[2])
        self.base[1] += vx * dt * math.sin(self.base[2])
        x, z = self.tip()
        near = abs(x - self.block[0]) < 0.07 and z < 0.12
        if not self.held and near and self.q[6] > 0.7:
            self.held = True
        if self.held and self.q[6] < 0.3:
            self.held = False
        if self.held:
            self.block = [x, max(z, 0.0)]
        elif self.block[1] > 0:
            self.block[1] = max(0.0, self.block[1] - 2.0 * dt)  # dropped: falls

    def read(self):
        with self._lock:
            self._step()
            state = [round(v, 5) for v in self.q]
            imgs = self._render() if self.images else {}
        return state, imgs

    def act(self, action):
        a = clamp_action(action)
        with self._lock:
            self._step()
            self._target = a[:8]
            self._vel = a[8:10]

    def stop(self):
        with self._lock:
            self._target = list(self.q)
            self._vel = [0.0, 0.0]

    # ── rendering ──
    def _render(self) -> dict[str, bytes]:
        import numpy as np

        def canvas(w, h, top, bottom):
            g = np.linspace(0, 1, h)[:, None, None]
            return (np.array(top) * (1 - g) + np.array(bottom) * g).repeat(w, axis=1).astype(np.float32)

        def line(img, p0, p1, color, r=2):
            h, w = img.shape[:2]
            n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))) + 1
            for t in np.linspace(0, 1, n):
                x, y = int(p0[0] + (p1[0] - p0[0]) * t), int(p0[1] + (p1[1] - p0[1]) * t)
                img[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)] = color

        def rect(img, cx, cy, hw, hh, color):
            h, w = img.shape[:2]
            img[max(0, int(cy - hh)):min(h, int(cy + hh)), max(0, int(cx - hw)):min(w, int(cx + hw))] = color

        out = {}
        # head camera: side view; floor shifts with the base yaw so driving is visible
        W, H = self.cameras["head"]
        img = canvas(W, H, (18, 22, 40), (40, 46, 70))
        floor = int(H * 0.82)
        img[floor:] = (60, 52, 44)
        stripe = int((self.base[0] * 120 + self.base[2] * 40) % 20)
        img[floor:, stripe::20] = (80, 70, 60)
        sx = lambda x: W * 0.18 + x * W * 0.95  # noqa: E731
        sz = lambda z: floor - z * H * 0.9  # noqa: E731
        q = self.q
        l1, l2, l3 = 0.32, 0.30, 0.12
        a1 = math.pi / 2 + q[1]
        a2 = a1 - q[2]
        a3 = a2 - q[4]
        base_z = SHOULDER_Z + q[7]
        pts = [(0.0, 0.0), (0.0, base_z)]
        x, z = 0.0, base_z
        for L, a in ((l1, a1), (l2, a2), (l3, a3)):
            x, z = x + L * math.cos(a), z + L * math.sin(a)
            pts.append((x, z))
        rect(img, sx(0), sz(0.2), 8, int(0.2 * H * 0.9), (90, 90, 110))
        for (x0, z0), (x1, z1), c in zip(pts, pts[1:], [(120, 120, 140), (0, 220, 240), (140, 100, 255), (255, 80, 190)]):
            line(img, (sx(x0), sz(z0)), (sx(x1), sz(z1)), c, 2)
        gap = int(2 + 6 * (1 - q[6]))
        tx, tz = sx(pts[-1][0]), sz(pts[-1][1])
        rect(img, tx, tz - gap, 5, 2, (255, 255, 255))
        rect(img, tx, tz + gap, 5, 2, (255, 255, 255))
        rect(img, sx(self.block[0]), sz(self.block[1]) - 5, 6, 6, (255, 170, 40))
        out["head"] = png_bytes(np.clip(img, 0, 255).astype(np.uint8).tobytes(), W, H)

        # wrist camera: block grows as the gripper approaches it, jaws close at the sides
        W, H = self.cameras["wrist"]
        img = canvas(W, H, (30, 30, 36), (55, 50, 45))
        tip = self.tip()
        dist = math.hypot(tip[0] - self.block[0], tip[1] - self.block[1])
        size = max(3, min(W // 2, int(9 / (dist + 0.12))))
        off = int((self.block[0] - tip[0]) * W * 1.5)
        rect(img, W / 2 + off, H / 2, size, size, (255, 170, 40))
        jaw = int((W / 2 - 6) * (1 - q[6]))
        rect(img, W / 2 - jaw - 8, H / 2, 6, H / 3, (200, 200, 210))
        rect(img, W / 2 + jaw + 8, H / 2, 6, H / 3, (200, 200, 210))
        out["wrist"] = png_bytes(np.clip(img, 0, 255).astype(np.uint8).tobytes(), W, H)
        return out


# ─── real robot ─────────────────────────────────────────────────────────────
class BajieJoints(JointIO):
    """Joint-level I/O on the real Bajie over ROS 2.

    ⚠ ECOVACS documents high-level actions, not the joint-control topics, so the topic names
    below are configurable. Run `hnbot joints --robot bajie` on the robot to list the
    candidates, then set them in the environment:

        HN_JOINT_STATES   sensor_msgs/JointState topic          (default /joint_states)
        HN_ARM_JOINTS     6 arm joint names, comma-separated     (default: first 6 in JointState)
        HN_ARM_CMD        trajectory_msgs/JointTrajectory topic (default /arm_controller/joint_trajectory)
        HN_CMD_VEL        geometry_msgs/Twist topic for the base (default /cmd_vel)
        HN_WRIST_IMAGE    wrist camera topic (optional)

    The gripper uses the verified /hand_controller/gripper_cmd action; the lift is read from
    JointState if present and commanded through /robot/control.
    """

    name = "bajie-joints"
    HEAD_IMAGE = "/berxel_upper/berxel_upper/color/image_raw"

    def __init__(self):
        try:
            import rclpy
            from geometry_msgs.msg import Twist
            from rclpy.executors import MultiThreadedExecutor
            from rclpy.node import Node
            from sensor_msgs.msg import Image, JointState
            from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        except ImportError as e:  # pragma: no cover - only on the robot
            from .robot import RobotError
            raise RobotError("rclpy not found: run on the robot after sourcing ROS 2 (see the setup tutorial)") from e
        self._JT, self._JTP, self._Twist = JointTrajectory, JointTrajectoryPoint, Twist
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("humannode_hnbot_joints")
        env = os.environ.get
        self.arm_names = [n for n in env("HN_ARM_JOINTS", "").split(",") if n.strip()]
        self._js = None
        self._imgs: dict[str, object] = {}
        self.node.create_subscription(JointState, env("HN_JOINT_STATES", "/joint_states"), self._on_js, 10)
        cams = {"head": self.HEAD_IMAGE}
        if env("HN_WRIST_IMAGE"):
            cams["wrist"] = env("HN_WRIST_IMAGE")
        for cam, topic in cams.items():
            self.node.create_subscription(Image, topic, lambda m, c=cam: self._imgs.__setitem__(c, m), 1)
        self.cameras = {c: (640, 480) for c in cams}  # actual size is taken from the first frame
        self._arm_pub = self.node.create_publisher(JointTrajectory, env("HN_ARM_CMD", "/arm_controller/joint_trajectory"), 10)
        self._vel_pub = self.node.create_publisher(Twist, env("HN_CMD_VEL", "/cmd_vel"), 10)
        from .bajie_ros import BajieRos
        self._hl = None
        self._BajieRos = BajieRos
        self._gripper_closed: Optional[bool] = None
        self._exec = MultiThreadedExecutor()
        self._exec.add_node(self.node)
        threading.Thread(target=self._exec.spin, daemon=True).start()

    def _on_js(self, m):
        self._js = m
        if not self.arm_names:
            self.arm_names = list(m.name[:6])

    def _high_level(self):
        if self._hl is None:
            self._hl = self._BajieRos()
        return self._hl

    def read(self):
        from .bajie_ros import image_to_jpeg
        js = self._js
        if js is None:
            from .robot import RobotError
            raise RobotError("no JointState received yet: check HN_JOINT_STATES (run `hnbot joints`)")
        pos = dict(zip(js.name, js.position))
        arm = [float(pos.get(n, 0.0)) for n in self.arm_names[:6]]
        grip = 1.0 if self._gripper_closed else 0.0
        lift = float(next((v for k, v in pos.items() if "lift" in k.lower()), 0.0))
        imgs = {}
        for cam, msg in list(self._imgs.items()):
            imgs[cam] = image_to_jpeg(msg)
            self.cameras[cam] = (msg.width, msg.height)
        return arm + [grip, lift], imgs

    def act(self, action):
        a = clamp_action(action)
        traj = self._JT()
        traj.joint_names = self.arm_names[:6]
        pt = self._JTP()
        pt.positions = a[:6]
        pt.time_from_start.nanosec = 100_000_000  # reach within 0.1 s: streaming targets
        traj.points = [pt]
        self._arm_pub.publish(traj)
        tw = self._Twist()
        tw.linear.x, tw.angular.z = a[8], a[9]
        self._vel_pub.publish(tw)
        want_closed = a[6] > 0.5
        if want_closed != self._gripper_closed:  # the gripper is an action: only send on change
            self._gripper_closed = want_closed
            threading.Thread(target=lambda: self._high_level().gripper(not want_closed), daemon=True).start()

    def stop(self):
        self._vel_pub.publish(self._Twist())

    def close(self):
        self.stop()


def topics_report() -> list[str]:  # pragma: no cover - only on the robot
    """Candidate joint/camera/base topics, to fill in the HN_* variables."""
    import rclpy
    from rclpy.node import Node
    if not rclpy.ok():
        rclpy.init()
    node = Node("humannode_hnbot_probe")
    time.sleep(1.5)
    out = []
    for name, types in sorted(node.get_topic_names_and_types()):
        t = ",".join(types)
        if any(k in t for k in ("JointState", "JointTrajectory", "Twist", "sensor_msgs/msg/Image")):
            out.append(f"{name}\t{t}")
    node.destroy_node()
    return out


def make_joints(kind: Optional[str] = None, **kw) -> JointIO:
    kind = (kind or os.environ.get("HN_ROBOT", "sim")).lower()
    if kind == "sim":
        return SimArm(**kw)
    if kind == "bajie":
        return BajieJoints()
    raise ValueError(f"unknown robot '{kind}' (use sim or bajie)")
