import os
import subprocess
import sys

import pytest

from hnbot import skills
from hnbot.robot import SimRobot
from hnbot.skills import TaskRunner, load_plugins, parse_kwargs

HERE = os.path.dirname(__file__)
EXAMPLE = os.path.join(HERE, "..", "examples", "my_skills.py")


@pytest.fixture(autouse=True)
def clean_tasks():
    saved = dict(skills.TASKS)
    yield
    skills.TASKS.clear()
    skills.TASKS.update(saved)


def run(task, **kw):
    events = []
    r = TaskRunner(SimRobot(), on_event=lambda k, t: events.append((k, t)))
    assert r.start(task, **kw)
    r.wait(5)
    return events


def test_load_example_skills():
    added = load_plugins(EXAMPLE)
    assert added == ["bring_to", "patrol"]


def test_patrol_runs_on_simulator():
    load_plugins(EXAMPLE)
    ev = run("patrol", **parse_kwargs(["rooms=living room,kitchen"]))
    assert ev[-1][0] == "done", ev
    assert "living room: 3 toys" in ev[-1][1] and "kitchen: 0 toys" in ev[-1][1]


def test_bring_to_and_clean_failure():
    load_plugins(EXAMPLE)
    ev = run("bring_to", item="glasses", room="kitchen")
    assert ev[-1][0] == "done" and "on my tray in the kitchen" in ev[-1][1], ev
    ev = run("bring_to")
    assert ev[-1][0] == "error" and "what to bring" in ev[-1][1]


def test_cannot_override_builtin():
    with pytest.raises(ValueError):
        skills.register("tidy")


def test_parse_kwargs():
    assert parse_kwargs(["a=1", "hello", "world"]) == {"a": "1", "text": "hello world"}


def test_telegram_runs_custom_skill():
    from hnbot.telegram_bot import Butler
    load_plugins(EXAMPLE)
    sent = []
    b = Butler(SimRobot(), lambda c, t: sent.append(t), lambda c, i, t: None, {1}, use_ai=False, photo_on_done=False)
    b.handle(1, "/patrol rooms=kitchen dock=no")
    b.runner.wait(5)
    assert "👍 Running patrol" in sent
    assert any(t.startswith("✅ Patrol report: kitchen: 0 toys") for t in sent), sent


def test_cli_do_custom_skill():
    env = dict(os.environ, HN_SIM_STEP="0")
    out = subprocess.run([sys.executable, "-m", "hnbot.cli", "--skills", EXAMPLE, "do", "patrol", "rooms=bedroom", "dock=no"],
                         capture_output=True, text=True, env=env, cwd=os.path.join(HERE, ".."), timeout=30)
    assert out.returncode == 0, out.stderr
    assert "✔ Patrol report: bedroom: 0 toys" in out.stdout
