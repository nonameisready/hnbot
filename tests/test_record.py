"""Demonstration recording (raw format), teleop safety, and LeRobot export."""
import json
import os
import time
import urllib.error
import urllib.request

import pytest

from hnbot.joints import ACTION_NAMES, HOME, STATE_NAMES, SimArm, clamp_action
from hnbot.record import Recorder, run
from hnbot.teleop import ScriptedTeleop, WebTeleop

np = pytest.importorskip("numpy")


def test_clamp_action_limits():
    a = clamp_action([99.0] * len(ACTION_NAMES))
    assert len(a) == len(ACTION_NAMES)
    assert all(v < 99 for v in a)


def test_sim_ik_reaches_and_grasps_block():
    io = SimArm(images=False, seed=3)
    tele = ScriptedTeleop(episodes=1)
    tele.start(io)
    io.reset_scene()
    bx = io.block[0]
    q = tele._ik(bx, 0.04, 0.10)
    tx, tz = io.tip(q)
    assert abs(tx - bx) < 0.02 and abs(tz - 0.04) < 0.02


def test_recorder_raw_format_and_discard(tmp_path):
    io = SimArm(seed=1)
    rec = Recorder(io, str(tmp_path), fps=10, task="pick up the block")
    rec.start_episode()
    for _ in range(5):
        state, images = io.read()
        rec.add(state, list(HOME) + [0.0, 0.0], images)
    assert rec.save_episode() == "episode_000000"
    rec.start_episode()
    state, images = io.read()
    rec.add(state, list(HOME) + [0.0, 0.0], images)
    rec.discard_episode()
    eps = sorted(d for d in os.listdir(tmp_path) if not d.startswith("."))
    assert eps == ["dataset.json", "episode_000000"]
    meta = json.loads((tmp_path / "dataset.json").read_text())
    assert meta["format"] == "hnbot-raw-v1" and meta["state_names"] == STATE_NAMES
    info = json.loads((tmp_path / "episode_000000" / "episode.json").read_text())
    assert info["frames"] == 5 and info["task"] == "pick up the block"
    rows = (tmp_path / "episode_000000" / "frames.jsonl").read_text().splitlines()
    assert len(rows) == 5 and len(json.loads(rows[0])["action"]) == len(ACTION_NAMES)
    for cam in info["cameras"]:
        assert len(os.listdir(tmp_path / "episode_000000" / cam)) == 5
    # reopening appends rather than overwriting
    assert Recorder(io, str(tmp_path), fps=10).episodes == 1
    with pytest.raises(SystemExit):
        Recorder(io, str(tmp_path), fps=30)


def test_scripted_demo_picks_up_block(tmp_path):
    io = SimArm(seed=0)
    saved = run(io, ScriptedTeleop(episodes=1), str(tmp_path), fps=15, task="pick", quiet=True)
    assert saved == 1
    rows = [json.loads(x) for x in (tmp_path / "episode_000000" / "frames.jsonl").read_text().splitlines()]
    assert len(rows) > 60
    assert io.held, "the scripted demo should end holding the block"
    assert io.block[1] > 0.1, "block should be lifted off the floor"


def _post(url, body, token=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read())


def test_web_teleop_requires_token_off_loopback():
    with pytest.raises(SystemExit):
        WebTeleop(host="0.0.0.0", port=0)


def test_web_teleop_auth_and_deadman():
    tele = WebTeleop(host="127.0.0.1", port=0, token="s3cret")
    io = SimArm(images=False)
    tele.start(io)
    try:
        url = f"http://127.0.0.1:{tele._httpd.server_address[1]}"
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(url + "/cmd", {"base": [0.3, 0.0]})
        assert e.value.code == 401
        _post(url + "/cmd", {"base": [0.3, 0.0], "event": "start", "task": "drive"}, token="s3cret")
        out = tele.poll(io.read()[0])
        assert out.action[-2] == pytest.approx(0.3) and out.events == ["start"] and tele.task == "drive"
        time.sleep(0.6)  # page went quiet: the base must stop
        assert tele.poll(io.read()[0]).action[-2:] == [0.0, 0.0]
    finally:
        tele.close()


def test_export_lerobot(tmp_path):
    pytest.importorskip("lerobot")
    from hnbot.lerobot_export import export
    io = SimArm(seed=2)
    rec = Recorder(io, str(tmp_path / "raw"), fps=10, task="pick")
    for _ in range(2):
        rec.start_episode()
        for _ in range(6):
            state, images = io.read()
            rec.add(state, list(HOME) + [0.0, 0.0], images)
        rec.save_episode()
    root = export(str(tmp_path / "raw"), "test/bajie", str(tmp_path / "ds"), use_videos=False, log=lambda *a: None)
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("test/bajie", root=root)
    assert ds.num_episodes == 2 and len(ds) == 12
    item = ds[0]
    assert tuple(item["observation.state"].shape) == (len(STATE_NAMES),)
    assert tuple(item["action"].shape) == (len(ACTION_NAMES),)
    assert item["task"] == "pick"
