"""Turn a chat message ("把玩具收起来", "bring me my glasses") into a task.

Fast keyword rules first (English + Chinese, no network). If nothing matches
and GEMINI_API_KEY is set, ask Gemini to map it onto the same fixed set of
actions. The model can only choose from that list: it never drives the robot
directly.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

ACTIONS = ("tidy", "fetch", "go", "come", "dock", "say", "photo", "status", "stop", "help")


@dataclass
class Intent:
    action: str
    args: dict = field(default_factory=dict)
    source: str = "rules"


AREAS = {
    "living room": ("living room", "lounge", "客厅"),
    "kitchen": ("kitchen", "厨房"),
    "bedroom": ("bedroom", "卧室", "房间"),
    "dock": ("dock", "charger", "充电"),
}

_STOP = re.compile(r"^\s*(/?stop|halt|停|停下|停止|别动|暂停)\b|^\s*(停|停下|停止|别动)", re.I)
_STATUS = re.compile(r"(/status|status|battery|电量|状态|在哪)", re.I)
_PHOTO = re.compile(r"(/photo|photo|picture|snapshot|camera|拍|照片|看看)", re.I)
_TIDY = re.compile(r"(/tidy|tidy|clean ?up|put .*toys? away|toys?|收拾|整理|收玩具|玩具)", re.I)
_DOCK = re.compile(r"(/dock|go charge|recharge|dock|回充|充电|回去)", re.I)
_COME = re.compile(r"(/come|come here|come to me|^\s*(?:你)?过来|来我这)", re.I)
_SAY = re.compile(r"^\s*(?:/say|say|说)\s*[:：]?\s*(.+)$", re.I)
_FETCH = re.compile(
    r"(?:/fetch|fetch|bring(?: me)?|get me|grab|hand me|find|帮我拿|拿|递给我|递|找)\s*(?:the |my |我的|一下|下)?\s*(.+?)\s*(?:to me|给我|过来|来)?[。.!！?？]*$",
    re.I,
)
_GO = re.compile(r"(?:/go|go to|move to|去)\s*(?:the )?(.+?)[。.!！]*$", re.I)


# Common household objects, Chinese -> the English names robot vision uses.
OBJECTS_ZH = {
    "水瓶": "water bottle", "水杯": "cup", "杯子": "cup", "水": "water bottle", "眼镜": "glasses",
    "遥控器": "remote control", "手机": "phone", "钥匙": "keys", "药": "medicine", "药盒": "pill box",
    "玩具车": "toy car", "毛绒玩具": "plush toy", "纸巾": "tissues", "书": "book", "拖鞋": "slippers",
    "鞋": "shoes", "积木": "building block", "零食": "snack", "苹果": "apple", "笔": "pen",
}
_CJK = re.compile(r"[\u4e00-\u9fff]")


def translate_object(what: str) -> str:
    w = what.strip()
    if w in OBJECTS_ZH:
        return OBJECTS_ZH[w]
    for zh in sorted(OBJECTS_ZH, key=len, reverse=True):  # longest match: 水瓶 before 水
        if zh in w:
            return OBJECTS_ZH[zh]
    return w


def _area(text: str) -> Optional[str]:
    t = text.lower()
    for area, words in AREAS.items():
        if any(w in t for w in words):
            return area
    return None


def parse_rules(text: str) -> Optional[Intent]:
    t = text.strip()
    if not t:
        return None
    if t.lower() in ("/start", "/help", "help", "帮助", "?"):
        return Intent("help")
    if _STOP.search(t):
        return Intent("stop")
    m = _SAY.match(t)
    if m:
        return Intent("say", {"text": m.group(1).strip()})
    if _STATUS.search(t):
        return Intent("status")
    if _PHOTO.search(t):
        return Intent("photo")
    if _COME.search(t):
        return Intent("come")
    if _DOCK.search(t):
        return Intent("dock")
    if _TIDY.search(t) and not re.search(r"(bring|fetch|拿|递)", t, re.I):
        args = {}
        if (a := _area(t)) and a != "dock":
            args["area"] = a
        return Intent("tidy", args)
    m = _FETCH.search(t)
    if m and m.group(1).strip():
        what = re.sub(r"^(the|my|a|an)\s+", "", m.group(1).strip(), flags=re.I)
        return Intent("fetch", {"what": translate_object(what)})
    m = _GO.search(t)
    if m:
        a = _area(m.group(1)) or m.group(1).strip().lower()
        return Intent("go", {"area": a})
    return None


GEMINI_PROMPT = """You convert a household robot user's chat message into ONE JSON action.
Allowed actions and args:
- tidy {"area": optional "living room"|"kitchen"|"bedroom"}   put toys away
- fetch {"what": object name in English}                       bring an object to the user
- go {"area": "living room"|"kitchen"|"bedroom"|"dock"}
- come {}     come to the user
- dock {}     go charge
- say {"text": what the robot should say aloud}
- photo {}    send a camera photo
- status {}   battery / state
- stop {}     stop immediately
- help {}     message is unclear, unsafe or not a robot task
Never invent other actions. Reply with JSON only, e.g. {"action":"fetch","args":{"what":"water bottle"}}"""


def parse_gemini(text: str, api_key: Optional[str] = None, model: Optional[str] = None, timeout: float = 15) -> Optional[Intent]:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
    body = {
        "systemInstruction": {"parts": [{"text": GEMINI_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": text[:500]}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 200, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
        parts = data["candidates"][0]["content"]["parts"]
        raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return validate(json.loads(raw), source="gemini")
    except Exception:
        return None


def validate(obj: dict, source: str = "gemini") -> Optional[Intent]:
    if not isinstance(obj, dict):
        return None
    action = obj.get("action")
    args = obj.get("args") or {}
    if action not in ACTIONS or not isinstance(args, dict):
        return None
    clean: dict = {}
    if action == "fetch":
        what = str(args.get("what", "")).strip()[:60]
        if not what:
            return None
        clean["what"] = what
    elif action in ("tidy", "go"):
        area = str(args.get("area", "")).strip().lower()
        if area in AREAS:
            clean["area"] = area
        elif action == "go":
            return None
    elif action == "say":
        text = str(args.get("text", "")).strip()[:200]
        if not text:
            return None
        clean["text"] = text
    return Intent(action, clean, source)


def parse(text: str, use_ai: bool = True) -> Intent:
    rule = parse_rules(text)
    # An object name we could not translate: let the model name it in English.
    if rule and rule.action == "fetch" and _CJK.search(rule.args["what"]) and use_ai:
        return parse_gemini(text) or rule
    return rule or (parse_gemini(text) if use_ai else None) or Intent("help", source="fallback")
