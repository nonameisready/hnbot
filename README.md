# hnbot: HumanNode apps for the ECOVACS Bajie

Two apps for the Bajie open home robot:

1. **Telegram butler.** Message the robot from your phone, e.g. "put the toys away", "帮我拿水", "/photo" or "/stop". It replies with progress and sends a photo when the task is done.
2. **Brain control (BCI).** The NeuroNode EEG reads SSVEP signals while the user looks at one of four flickering tiles (💧 Water · 🧸 Tidy up · 🆘 Help · ⏹ STOP). The robot then carries out that command. Help also alerts a caregiver on Telegram.

Everything runs today against a built-in **simulator** (`--robot sim`, the default). Switch to `--robot bajie` once the real robot and its SDK are available.

```
 phone ── Telegram ──► hnbot telegram ─┐
                                       ├─► skills (tidy / fetch / go / come / dock / say)
 EEG ── BrainFlow ──► hnbot bci ───────┘            │
   ▲                     │                          ▼
   └── flicker screen ◄──┘                 Robot: SimRobot | BajieRobot (official SDK, eco_* calls)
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

## Using it from OpenClaw on the robot

Copy `openclaw-skill/humannode-bajie` into OpenClaw's skills folder on the robot. The agent will then use the `hnbot` CLI for physical tasks, so Telegram, WhatsApp or any other OpenClaw channel gets the same safe, tested commands:

```bash
hnbot do tidy          hnbot do fetch "water bottle"     hnbot status
hnbot ask "把玩具收起来"   hnbot photo -o /tmp/bajie.jpg
```

## Connecting the real Bajie

`BajieRobot` (in `hnbot/robot.py`) calls the official Python SDK from the Bajie developer platform. The default module is `bajie_sdk`; set `BAJIE_SDK_MODULE` and `BAJIE_HOST` if yours differs.

Every call goes through **one table, `BAJIE_CALLS`**, which maps actions to the published atomic abilities:
- `eco_navigateToSemanticArea`
- `eco_findObject`
- `eco_pick`
- `eco_place_in`
- `eco_captureImages`
- `eco_robotSpeech`
- `eco_startRecharge`
- `eco_cancelAllMissions`
- `eco_robotBattery`
- `eco_robotInfo`

The argument names in that table are a best guess: the SDK docs are only available once you have the robot. On first connection, check them against the docs and adjust the table. Nothing else needs to change. A safe way to start:

```bash
hnbot --robot bajie status
hnbot --robot bajie do say "hello"
hnbot --robot bajie photo
```

Then try `do go` and `do fetch`.

## Tests

```bash
python3 -m pip install -e ".[dev]" && python3 -m pytest -q
```

The tests cover:
- SSVEP accuracy on synthetic EEG (≥ 90 % per target)
- no false triggers over 20 s without gaze
- debounce and cooldown
- English and Chinese intent parsing
- rejection of unsafe model output
- owner-only access, busy / stop handling
- a full BCI-to-robot run in the simulator
