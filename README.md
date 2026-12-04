# hnbot: HumanNode apps for the ECOVACS Bajie

[![tests](https://github.com/nonameisready/hnbot/actions/workflows/tests.yml/badge.svg)](https://github.com/nonameisready/hnbot/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Apps for the Bajie open home robot:

1. **Telegram butler.** Message the robot from your phone, e.g. "put the toys away", "帮我拿水", "/photo" or "/stop". It replies with progress and sends a photo when the task is done.
2. **Brain control (BCI).** The NeuroNode EEG reads SSVEP signals while the user looks at one of four flickering tiles (💧 Water · 🧸 Tidy up · 🆘 Help · ⏹ STOP). The robot then carries out that command. Help also alerts a caregiver on Telegram.
3. **MCP server for AI agents.** Claude Desktop, Claude Code or any MCP client can drive the robot, e.g. "go to the kitchen, take a photo and tell me if the stove is off".
4. **Demonstration recording → LeRobot.** Teleoperate the arm from a phone page or the keyboard, record synchronized joint states, actions and camera frames, then export a [LeRobot](https://github.com/huggingface/lerobot) dataset to train ACT / Diffusion / SmolVLA / π0 policies.

📘 **Step-by-step tutorials:** https://humannode.dev/docs/bajie/

Everything runs today against a built-in **simulator** (`--robot sim`, the default). Switch to `--robot bajie` once the real robot and its SDK are available.

```
 phone ── Telegram ──► hnbot telegram ─┐
                                       ├─► skills (tidy / fetch / go / come / dock / say)
 EEG ── BrainFlow ──► hnbot bci ───────┘            │
   ▲                     │                          ▼
   └── flicker screen ◄──┘                 Robot: SimRobot | BajieRos (ROS 2, official common_msgs)
```

## Install

```bash
cd robot
python3 -m pip install -e ".[bci]"      # or just -e . for the Telegram butler only
```

Python ≥ 3.9. The Telegram butler uses only the standard library. The BCI needs numpy, scipy and brainflow.

## 1 · Telegram butler

1. In Telegram, open @BotFather and send `/newbot` to create a new bot (for example `HumanNodeBajieBot`).
   Use a **different bot** from the website concierge bot, because that one is attached to a Cloudflare webhook.
2. Run:

   ```bash
   export TELEGRAM_ROBOT_TOKEN=123456:ABC...
   export TELEGRAM_OWNER_IDS=            # leave empty at first
   export GEMINI_API_KEY=...             # optional: understands free-form requests
   hnbot telegram                        # add --robot bajie on the real robot
   ```
3. Send `/id` to your new bot, put the number it replies with into `TELEGRAM_OWNER_IDS`, and restart the bot.
   Only those chat IDs can command the robot.

What it understands (English and Chinese keyword rules, with Gemini as a fallback):

| Say | Robot does |
|---|---|
| put the toys away / 把客厅的玩具收起来 | find toys → pick → put them in the toy box |
| bring me the water bottle / 帮我拿眼镜 | find → go → pick → bring to you → hand over |
| go to the kitchen · come here · go charge | moves |
| say: dinner is ready | speaks |
| photo · status · /stop | camera · battery/state · **immediate stop** |

Safety rules:
- Only one task runs at a time.
- `/stop` always works.
- Gemini can only choose from a fixed list of actions, and its output is validated before the robot moves.

## 2 · Brain control (SSVEP)

```bash
hnbot bci                                   # simulator: open http://127.0.0.1:8765, click a tile = "look at it"
hnbot bci --eeg cyton --serial-port /dev/ttyUSB0 --channels 5,6,7 --notify
hnbot bci --eeg cyton_daisy_wifi --ip-address 192.168.4.1 --robot bajie --notify
```

- **Electrodes.** Place them over the visual cortex at O1, Oz, O2 (plus PO3, POz, PO4 if you have them). Put the reference on an earlobe or mastoid. Pass those channel indices with `--channels`.
- **Screen.** Open the page on a 60 Hz monitor, at about 60 cm from the user, in full screen. The tiles flicker at 7.5 / 8.57 / 12 / 15 Hz. These are exact fractions of 60 Hz and stay clear of the ~10 Hz alpha rhythm.
- **Decoder.** CCA (canonical correlation analysis) with 3 harmonics, a 2 s window and a 0.25 s step. No per-user training is needed.
- **Safety.**
  - A command only fires after the same tile wins 3 windows in a row with a clear margin.
  - There is then a 3 s cooldown, and the user must look away before that tile can fire again.
  - STOP works even while a task is running.
- `--notify` sends Help alerts and task results to the Telegram owners.
- ⚠ The page shows a photosensitive-epilepsy warning before it starts flickering.

## Your own skills

Write a generator, decorate it with `@register("name")` and load the file with `--skills` (or `HN_SKILLS`). It then works in the CLI, in Telegram (`/name key=value`) and from OpenClaw. See `examples/my_skills.py` and the [tutorial](https://humannode.dev/docs/bajie/own-skill.html).

```bash
hnbot --skills examples/my_skills.py skills
hnbot --skills examples/my_skills.py do patrol rooms=kitchen,bedroom look_for=shoes
HN_SKILLS=examples/my_skills.py hnbot --robot bajie telegram      # then send /patrol
```

## Let Claude drive the robot (MCP)

`hnbot mcp` is an [MCP](https://modelcontextprotocol.io) server, so Claude Desktop, Claude Code, Cursor and other AI agents can use the robot as a set of tools:
- `get_status`, `navigate`, `find_objects`, `pick`, `place_in`, `hand_over`
- `take_photo` (returned as an image), `say`, `dock`, `stop`
- `list_skills` / `run_skill` (your own skills included)

It needs only the Python standard library.

```bash
claude mcp add bajie -- hnbot mcp                                   # Claude Code, simulator
claude mcp add bajie -- ssh user@robot "bash -lc 'source ~/bajie_ws/install/setup.bash && hnbot --robot bajie mcp'"
HN_MCP_TOKEN=… hnbot --robot bajie mcp --http --host 0.0.0.0        # Streamable HTTP on :8765/mcp, bearer token
```

The server enforces safety itself:
- one motion at a time
- `stop` works even during another call
- areas, skill arguments and object ids are validated before anything moves
- binding to a network address requires a token

Step-by-step guide: [Let Claude drive the robot](https://humannode.dev/docs/bajie/mcp).

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "bajie": { "command": "hnbot", "args": ["mcp"] } } }
```

## Record demonstrations → LeRobot dataset

```bash
# 1. record (on the robot, or in the simulator). Episodes are appended to --out.
hnbot record --teleop web --task "pick up the toy" --out data/pick_toy          # phone page with sliders
hnbot record --teleop keyboard --task "pick up the toy" --out data/pick_toy     # terminal keys
hnbot record --teleop scripted --episodes 20 --out data/sim_pick               # simulator: automatic demos

# 2. export (on your workstation)
pip install -e ".[lerobot]"
hnbot export-lerobot data/pick_toy --repo-id you/bajie_pick_toy [--push]

# 3. train with LeRobot
lerobot-train --dataset.repo_id=you/bajie_pick_toy --dataset.root=datasets/bajie_pick_toy \
              --policy.type=act --output_dir=outputs/act_bajie
```

| Feature | Shape | Contents |
|---|---|---|
| `observation.state` | 8 | `arm_joint1..6`, `gripper` (0 open … 1 closed), `lift` (m) |
| `action` | 10 | the same 8 targets + `base_vx` (m/s), `base_wz` (rad/s) |
| `observation.images.head` / `.wrist` | H×W×3 | camera frames, encoded as video |

- **Raw format first.** The robot writes a light stdlib-only format (`dataset.json`, `episode_*/frames.jsonl` plus PNG/JPEG frames); LeRobot is only needed for the export. Each row pairs the observation at *t* with the action commanded right after it.
- **Teleop keys:** `1`–`6` choose a joint, `w`/`s` move it, `a`/`d` wrist, `r`/`f` lift, `g` gripper, `h` home, arrows drive, **space** starts/saves an episode, `x` discards it, `q` quits.
- **Web teleop** binds to `127.0.0.1` unless `HN_TELEOP_TOKEN` is set (`--host 0.0.0.0` then opens it to your phone). The base stops if the page stops sending for 0.5 s.
- **Real robot topics** default to `/joint_states`, `/arm_controller/joint_trajectory`, `/cmd_vel` and the head camera; a wrist camera is added when `HN_WRIST_IMAGE` is set. These defaults are not yet verified on a real Bajie. Run `hnbot --robot bajie joints` to list what your robot publishes and override them with `HN_JOINT_STATES`, `HN_ARM_JOINTS`, `HN_ARM_CMD`, `HN_CMD_VEL`, `HN_WRIST_IMAGE`.

## Using it from OpenClaw on the robot

Copy `openclaw-skill/humannode-bajie` into OpenClaw's skills folder on the robot. The agent will then use the `hnbot` CLI for physical tasks, so Telegram, WhatsApp or any other OpenClaw channel gets the same safe, tested commands:

```bash
hnbot do tidy          hnbot do fetch "water bottle"     hnbot status
hnbot ask "把玩具收起来"   hnbot photo -o /tmp/bajie.jpg
```

## Connecting the real Bajie

Bajie has **no separate Python SDK**. Its abilities are ROS 2 actions, services and topics, defined in the official
[`ecovacs-bajie-rosmsg`](https://atomgit.com/ecovacs-bajie/ecovacs-bajie-rosmsg) repo as the `common_msgs` package.
`BajieRos` (`hnbot/bajie_ros.py`) calls them directly:

| hnbot action | Bajie interface |
|---|---|
| go to a room | `/map_manager` (finds the room outline in the semantic map) → `/nav2_area_navi_points` (computes a navigation point) → `/navigate_to_pose` (drives there with Nav2) |
| find objects | `/searching_manager_action` (returns 6D grasp poses) ✅ |
| pick | `/arm/adaptive`, task `TASK_ARM_ADAPTIVE`, gripper close |
| put away / hand over | `/arm/adaptive`, task `TASK_PALLET_ADAPTIVE`: the item goes on Bajie's carry tray (5 kg) |
| dock | `/recharge/action` |
| status | `/power/battery/state` ✅ |
| photo | `/berxel_upper/berxel_upper/color/image_raw` (head camera), sent as JPEG |
| gripper test | `/hand_controller/gripper_cmd` ✅ |

✅ = ECOVACS verified it on a robot. The other interfaces appear as templates in the official SOP, so test them step by step.

Notes:
- Object and room names are sent to the robot in Chinese: `toy car` becomes `玩具汽车` and `living room` becomes `客厅`. Chinese input passes through unchanged.
- The public interfaces include no text-to-speech. To make `say` speak, set `HN_TTS_CMD` to a command that does.
- There is also no person tracking. To make "come to me" go to a fixed room, set `HN_USER_ROOM=客厅`.

### Setup, on the robot

```bash
ssh Agi@<robot-ip>
# common_msgs, as in the SOP §2.3
mkdir -p ~/bajie_ws/src && cd ~/bajie_ws/src   # put ecovacs-bajie-rosmsg here
cd ~/bajie_ws && colcon build --packages-select common_msgs && source install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///factory/default.xml
# hnbot
cd ~ && git clone https://github.com/nonameisready/hnbot.git && cd hnbot && pip install --user -e .
```

### First run: go from safe to full

Run these on the robot in order:

1. `hnbot --robot bajie doctor` checks every interface, the camera, the battery and the rooms in the map.
2. `hnbot --robot bajie status` and `hnbot --robot bajie photo -o /tmp/a.jpg`
3. `hnbot --robot bajie gripper open`, then `gripper close`
4. `hnbot --robot bajie rooms`. The home must be mapped first, from the ECOVACS app or `/semantic_explore_action`.
5. `hnbot --robot bajie do go living room`
6. Put a toy in front of the robot, then run `hnbot --robot bajie do tidy`.
7. `hnbot --robot bajie do fetch 水瓶`
8. `hnbot --robot bajie telegram`, then `hnbot --robot bajie bci --eeg cyton ...`

If something fails, the error code is translated using the SOP error table. For example, `28677` means the robot has not relocalised yet: run relocation first.

## Tests

```bash
python3 -m pip install -e ".[dev]" && python3 -m pytest -q
```

The tests cover:
- the Bajie ROS 2 adapter against a fake ROS graph that uses the official message fields (navigation chain, search → grasp → tray, error codes, cancel)
- SSVEP accuracy on synthetic EEG (≥ 90 % per target)
- no false triggers over 20 s without gaze
- debounce and cooldown
- English and Chinese intent parsing
- rejection of unsafe model output
- owner-only access, busy / stop handling
- a full BCI-to-robot run in the simulator

## License

MIT. See [LICENSE](LICENSE). Contributions are welcome.
