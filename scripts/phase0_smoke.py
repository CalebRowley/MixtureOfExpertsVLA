import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")

import imageio.v3 as iio
import numpy as np
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_task_env


def describe(space, prefix=""):
    out = {}
    if hasattr(space, "spaces") and isinstance(space.spaces, dict):
        for k, v in space.spaces.items():
            out.update(describe(v, f"{prefix}{k}."))
    else:
        out[prefix.rstrip(".")] = {"shape": list(space.shape), "dtype": str(space.dtype)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/phase0")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = LiberoEnvConfig(task=args.suite, task_ids=[args.task_id])
    env = make_task_env(cfg, args.suite, args.task_id, n_envs=1)
    obs, info = env.reset(seed=args.seed)

    rng = np.random.default_rng(args.seed)
    frames = []
    for _ in range(args.steps):
        cams = sorted(k for k in obs if k.startswith("observation.images."))
        frames.append(np.concatenate([obs[k][0] for k in cams], axis=1))
        action = rng.uniform(-1, 1, size=env.action_space.shape).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)

    iio.imwrite(out / "random_episode.mp4", np.stack(frames), fps=cfg.fps)
    spec = {
        "suite": args.suite,
        "task_id": args.task_id,
        "cameras": cams,
        "state_shape": list(obs["observation.state"].shape[1:]),
        "task": info["task"][0],
        "observation_space": describe(env.single_observation_space),
        "action_space": {
            "shape": list(env.single_action_space.shape),
            "low": env.single_action_space.low.tolist(),
            "high": env.single_action_space.high.tolist(),
        },
        "fps": cfg.fps,
        "info_keys": sorted(info),
    }
    (out / "spec.json").write_text(json.dumps(spec, indent=2, default=str))
    print(json.dumps(spec, indent=2, default=str))
    env.close()


if __name__ == "__main__":
    main()
