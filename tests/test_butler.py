import time

from hnbot.robot import SimRobot
from hnbot.telegram_bot import Butler, owner_ids
from hnbot.bci.bridge import BCIBridge
from hnbot.bci.ssvep import Decider
from hnbot.bci.stream import SimSource

OWNER = 42


def make(step=0.0):
    sent, photos = [], []
    robot = SimRobot(step=step)
    b = Butler(robot, lambda c, t: sent.append((c, t)), lambda c, img, cap: photos.append((c, cap)),
               {OWNER}, use_ai=False)
    return b, robot, sent, photos


def wait_idle(runner, t=5):
    end = time.time() + t
    while runner.busy and time.time() < end:
        time.sleep(0.01)
    runner.wait(1)


def test_owner_ids_parse():
    assert owner_ids("1, -100, x,22") == {1, -100, 22}


def test_stranger_is_refused():
    b, robot, sent, _ = make()
    b.handle(7, "put the toys away")
    assert "only takes orders" in sent[-1][1]
    assert robot.log == []


def test_tidy_end_to_end():
    b, robot, sent, photos = make()
    b.handle(OWNER, "把玩具收起来")
    wait_idle(b.runner)
    texts = [t for _, t in sent]
    assert any("Done: put 3 toy(s)" in t for t in texts), texts
    assert not [i for i in robot.items if i.kind == "toy"]
    assert photos and photos[-1][0] == OWNER


def test_fetch_and_busy_and_stop():
    b, robot, sent, _ = make(step=0.05)
    b.handle(OWNER, "bring me the water bottle")
    time.sleep(0.02)
    b.handle(OWNER, "put the toys away")
    assert "Busy" in sent[-1][1]
    b.handle(OWNER, "stop")
    wait_idle(b.runner)
    assert any("Stopped" in t for _, t in sent)
    # robot usable again after stop
    b.handle(OWNER, "bring me the water bottle")
    wait_idle(b.runner)
    assert any("Delivered the water bottle" in t for _, t in sent)


def test_fetch_missing_object():
    b, robot, sent, _ = make()
    b.handle(OWNER, "bring me the unicorn")
    wait_idle(b.runner)
    assert any("Could not find the unicorn" in t for _, t in sent)


def test_bci_bridge_sim_end_to_end():
    src = SimSource(fs=250.0, seed=3)
    robot = SimRobot()
    alerts = []
    br = BCIBridge(src, robot, decider=Decider(refractory_s=0), notify=alerts.append)
    # feed 2.5 s of "looking at Water" by faking the clock: pre-fill buffer
    src.gaze = br.freqs[0]
    src.start()
    src._last -= 2.5
    fired = None
    for k in range(12):
        src._last -= 0.25  # advance simulated time by one step
        fired = br.step(now=k * 0.25)
        if fired is not None:
            break
    assert fired == 0
    wait_idle(br.runner)
    assert any("Delivered the water bottle" in l for l in br.snapshot()["log"])
    # help tile alerts the caregiver
    br.fire(2)
    wait_idle(br.runner)
    assert any("HELP" in a for a in alerts)
