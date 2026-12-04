"""Convert recorded episodes (record.py raw format) into a LeRobotDataset.

    pip install "lerobot[dataset]"          # on your workstation, not needed on the robot
    hnbot export-lerobot data/pick_toy --repo-id you/bajie_pick_toy [--out datasets/] [--push]

Uses LeRobot's own `LeRobotDataset.create / add_frame / save_episode / finalize`, so the
result is whatever format your installed LeRobot writes (v3.0 for lerobot ≥ 0.4), with
camera streams encoded as videos and statistics computed. Train it with e.g.

    lerobot-train --dataset.repo_id=you/bajie_pick_toy --dataset.root=datasets/bajie_pick_toy \\
                  --policy.type=act --output_dir=outputs/act_bajie
"""
from __future__ import annotations

import io
import json
import os
from typing import Optional


def load_raw(raw_dir: str) -> tuple[dict, list[str]]:
    with open(os.path.join(raw_dir, "dataset.json")) as f:
        meta = json.load(f)
    if meta.get("format") != "hnbot-raw-v1":
        raise SystemExit(f"{raw_dir} is not an hnbot recording (dataset.json format={meta.get('format')})")
    eps = sorted(d for d in os.listdir(raw_dir) if d.startswith("episode_") and os.path.isfile(os.path.join(raw_dir, d, "episode.json")))
    if not eps:
        raise SystemExit(f"no episodes in {raw_dir}")
    return meta, eps


def _image(path: str):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _frames(raw_dir: str, ep: str):
    with open(os.path.join(raw_dir, ep, "episode.json")) as f:
        info = json.load(f)
    with open(os.path.join(raw_dir, ep, "frames.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return info, rows


def features_for(meta: dict, raw_dir: str, first_ep: str, use_videos: bool) -> dict:
    feats = {
        "observation.state": {"dtype": "float32", "shape": (len(meta["state_names"]),), "names": list(meta["state_names"])},
        "action": {"dtype": "float32", "shape": (len(meta["action_names"]),), "names": list(meta["action_names"])},
    }
    with open(os.path.join(raw_dir, first_ep, "episode.json")) as f:
        cams = json.load(f).get("cameras", [])
    for cam in cams:
        d = os.path.join(raw_dir, first_ep, cam)
        h, w, c = _image(os.path.join(d, sorted(os.listdir(d))[0])).shape
        feats[f"observation.images.{cam}"] = {"dtype": "video" if use_videos else "image", "shape": (h, w, c),
                                              "names": ["height", "width", "channels"]}
    return feats


def export(raw_dir: str, repo_id: str, out_root: Optional[str] = None, push: bool = False,
           use_videos: bool = True, private: bool = True, log=print) -> str:
    try:
        import numpy as np
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        try:  # lerobot < 0.4 kept datasets under lerobot.common
            import numpy as np
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as e:
            raise SystemExit('LeRobot is not installed: pip install "lerobot[dataset]"  (on your workstation)') from e

    meta, eps = load_raw(raw_dir)
    root = os.path.abspath(out_root or os.path.join("datasets", repo_id.split("/")[-1]))
    if os.path.exists(root) and os.listdir(root):
        raise SystemExit(f"{root} already exists; choose another --out or delete it")
    feats = features_for(meta, raw_dir, eps[0], use_videos)
    ds = LeRobotDataset.create(repo_id=repo_id, fps=int(meta["fps"]), features=feats, root=root,
                               robot_type=meta.get("robot_type", "ecovacs_bajie"), use_videos=use_videos)
    cams = [k.split(".", 2)[2] for k in feats if k.startswith("observation.images.")]
    total = 0
    for n, ep in enumerate(eps):
        info, rows = _frames(raw_dir, ep)
        task = info.get("task") or "teleoperated demonstration"
        for row in rows:
            frame = {
                "observation.state": np.asarray(row["state"], dtype=np.float32),
                "action": np.asarray(row["action"], dtype=np.float32),
                "task": task,
            }
            for cam in cams:
                d = os.path.join(raw_dir, ep, cam)
                path = next(os.path.join(d, f"{row['i']:06d}.{ext}") for ext in ("png", "jpg")
                            if os.path.exists(os.path.join(d, f"{row['i']:06d}.{ext}")))
                frame[f"observation.images.{cam}"] = _image(path)
            ds.add_frame(frame)
        ds.save_episode()
        total += len(rows)
        log(f"  {ep}: {len(rows)} frames · “{task}”  ({n + 1}/{len(eps)})")
    if hasattr(ds, "finalize"):
        ds.finalize()
    log(f"LeRobot dataset written: {root}  ({len(eps)} episodes, {total} frames, {meta['fps']} fps, cameras: {', '.join(cams) or 'none'})")
    if push:
        ds.push_to_hub(private=private)
        log(f"Pushed to https://huggingface.co/datasets/{repo_id}")
    return root
