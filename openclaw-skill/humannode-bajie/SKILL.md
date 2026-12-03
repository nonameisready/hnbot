---
name: humannode-bajie
description: Control the Bajie home robot through the HumanNode `hnbot` CLI. Put toys away, fetch an object for the user, move between rooms, come to the user, dock, speak, take a photo, or report status. Use it whenever the user asks the robot to do something physical in the home.
metadata: {"openclaw": {"requires": {"bins": ["hnbot"]}}}
---

# HumanNode × Bajie

You can make the robot act by running the `hnbot` command. Every command blocks until the
action has finished, prints progress lines, and ends with `✔ …` on success or `✖ …` on failure.

| User intent | Command |
|---|---|
| put toys away (optionally in a room) | `hnbot do tidy` · `hnbot do tidy living room` |
| bring an object to the user | `hnbot do fetch "<object in English>"` |
| go to a room | `hnbot do go kitchen` (rooms: living room, kitchen, bedroom, dock) |
| come to the user | `hnbot do come` |
| go charge | `hnbot do dock` |
| say something aloud | `hnbot do say "<text>"` |
| what does the robot see | `hnbot photo -o /tmp/bajie.jpg`, then send the printed file to the user |
| battery / state | `hnbot status` |
| anything unclear | `hnbot ask "<the user's words>"` parses the request safely; exit code 2 means it was not understood |

Rules:
- Run exactly one robot command at a time and wait for it to finish.
- Translate object names to simple English nouns ("水杯" becomes "cup").
- If the user says stop / 停 / halt, run `hnbot ask stop` immediately.
- Never run other shell commands to move the robot, and never change files under the hnbot package.
- After a task, report the final `✔`/`✖` line to the user in their language. If it succeeded, also offer a photo.
