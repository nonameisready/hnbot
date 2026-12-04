"""Example skills for hnbot. Copy this file and make it your own.

Try them on the simulator first:

    hnbot --skills examples/my_skills.py skills
    hnbot --skills examples/my_skills.py do patrol
    hnbot --skills examples/my_skills.py do patrol rooms=kitchen,bedroom look_for=shoes
    hnbot --skills examples/my_skills.py do bring_to item=glasses room=bedroom

Then on the robot:  hnbot --robot bajie --skills examples/my_skills.py do patrol
And in Telegram:    HN_SKILLS=examples/my_skills.py hnbot --robot bajie telegram   →  send /patrol

A skill is a Python generator:
  * `robot` is always the first argument; every other argument arrives as a string
  * `yield "text"` sends a progress line (Telegram / terminal / BCI screen)
  * `return "text"` is the final result
  * raise RobotError("why") to fail cleanly; /stop raises Cancelled inside robot calls
"""
from hnbot.robot import RobotError
from hnbot.skills import register


@register("patrol")
def patrol(robot, rooms="living room,kitchen,bedroom", look_for="toys", dock="yes"):
    """Visit each room, count what it finds, then go charge."""
    report = []
    for room in [r.strip() for r in rooms.split(",") if r.strip()]:
        yield f"Checking the {room}…"
        robot.navigate(room)
        seen = robot.find(look_for, room)
        report.append(f"{room}: {len(seen)} {look_for}")
        yield report[-1]
    if dock.lower() in ("yes", "true", "1"):
        yield "Patrol finished, going back to charge."
        robot.dock()
    return "Patrol report: " + "; ".join(report)


@register("bring_to")
def bring_to(robot, item="", room="living room"):
    """Fetch an item and deliver it to a given room (not to you)."""
    if not item:
        raise RobotError("tell me what to bring, e.g. item=glasses")
    yield f"Looking for the {item}…"
    found = robot.find(item)
    if not found:
        return f"Could not find the {item}."
    obj = found[0]
    if obj.area:
        robot.navigate(obj.area)
    robot.pick(obj)
    robot.place_in("tray")
    yield f"Got the {item}. Taking it to the {room}."
    robot.navigate(room)
    robot.say(f"I brought the {item}.")
    return f"The {item} is on my tray in the {room}."
