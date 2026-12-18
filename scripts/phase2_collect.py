import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import yaml
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from vlarouter.envs.libero import FPS, IMAGE_KEYS, STATE_KEY, LiberoTaskEnv
from vlarouter.scripted.pick_place import PickPlaceParams, ScriptedPickPlace


def features(image_size: int) -> dict:
    feats = {
        k: {"dtype": "video", "shape": [image_size, image_size, 3], "names": ["height", "width", "channel"]}
        for k in IMAGE_KEYS
    }
    feats[STATE_KEY] = {"dtype": "float32", "shape": [8], "names": ["state"]}
    feats["action"] = {"dtype": "float32", "shape": [7], "names": ["actions"]}
    return feats


def run_demo(env, ctl, settle_steps: int):
    obs = env.reset(seed=ctl.seed, init_state=None)
    ctl.reset(env.instruction, obs)
    frames, success, extra = [], False, 0
    for _ in range(env.max_steps):
        action = ctl.select_action(obs)
        frames.append((obs, action))
        obs, success, _ = env.step(ctl.perturb(action))
        if ctl.stage >= len(ctl.plan):
            extra += 1
            if extra >= settle_steps:
                break
    return frames, success


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase2_collect.yaml")
    p.add_argument("--n-success", type=int)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.n_success:
        cfg["n_success"] = args.n_success

    root = Path(cfg["dataset_root"])
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} exists; pass --overwrite")
        shutil.rmtree(root)
    video_dir = Path(cfg["out"]) / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    env = LiberoTaskEnv(cfg["suite"], cfg["task_id"], image_size=cfg["image_size"])
    ds = LeRobotDataset.create(
        repo_id=cfg["repo_id"], fps=FPS, features=features(cfg["image_size"]), root=root, robot_type="panda"
    )
    params = PickPlaceParams(**cfg["controller"])
    n_ok = n_try = 0
    log = []
    try:
        while n_ok < cfg["n_success"] and n_try < cfg["max_attempts"]:
            seed = cfg["seed"] + n_try
            ctl = ScriptedPickPlace(env, params, np.random.default_rng(seed))
            ctl.seed = seed
            frames, success = run_demo(env, ctl, cfg["settle_steps"])
            n_try += 1
            log.append({"seed": seed, "success": success, "steps": len(frames)})
            if success:
                for obs, action in frames:
                    frame = {k: obs[k][0] for k in IMAGE_KEYS}
                    frame[STATE_KEY] = obs[STATE_KEY][0]
                    frame["action"] = action.astype(np.float32)
                    frame["task"] = env.instruction
                    ds.add_frame(frame)
                ds.save_episode()
                if n_ok < cfg["n_videos"]:
                    imgs = np.stack([np.concatenate([o[k][0] for k in IMAGE_KEYS], 1) for o, _ in frames])
                    iio.imwrite(video_dir / f"demo{n_ok:03d}.mp4", imgs, fps=FPS)
                n_ok += 1
            print(f"try {n_try} seed {seed}: success={success} steps={len(frames)} | {n_ok}/{n_try}", flush=True)
    finally:
        ds.finalize()
        env.close()

    stats = {
        "n_success": n_ok,
        "n_attempts": n_try,
        "success_rate": n_ok / max(n_try, 1),
        "config": cfg,
        "controller": asdict(params),
        "episodes": log,
    }
    (Path(cfg["out"]) / "collect_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"done: {n_ok}/{n_try} = {stats['success_rate']:.2f}")


if __name__ == "__main__":
    main()
