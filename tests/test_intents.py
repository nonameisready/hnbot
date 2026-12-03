import pytest
from hnbot.intents import parse, parse_rules, validate


@pytest.mark.parametrize("text,action,args", [
    ("put the toys away", "tidy", {}),
    ("把客厅的玩具收起来", "tidy", {"area": "living room"}),
    ("bring me the water bottle", "fetch", {"what": "water bottle"}),
    ("帮我拿眼镜", "fetch", {"what": "glasses"}),
    ("帮我拿水瓶过来", "fetch", {"what": "water bottle"}),
    ("get me my glasses", "fetch", {"what": "glasses"}),
    ("/stop", "stop", {}),
    ("停", "stop", {}),
    ("status", "status", {}),
    ("电量多少", "status", {}),
    ("/photo", "photo", {}),
    ("go to the kitchen", "go", {"area": "kitchen"}),
    ("come here", "come", {}),
    ("go charge", "dock", {}),
    ("say: dinner is ready", "say", {"text": "dinner is ready"}),
    ("/start", "help", {}),
])
def test_rules(text, action, args):
    i = parse_rules(text)
    assert i is not None and i.action == action and i.args == args


def test_unknown_without_ai_is_help():
    assert parse("what's the meaning of life", use_ai=False).action == "help"


def test_validate_rejects_unsafe_model_output():
    assert validate({"action": "rm -rf", "args": {}}) is None
    assert validate({"action": "fetch", "args": {}}) is None
    assert validate({"action": "go", "args": {"area": "neighbour's house"}}) is None
    assert validate({"action": "fetch", "args": {"what": "keys"}}).args == {"what": "keys"}
