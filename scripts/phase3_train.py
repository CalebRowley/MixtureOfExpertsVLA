import argparse
import json
from pathlib import Path

import yaml

from vlarouter.data.feature_cache import load_cache
from vlarouter.experts.train import train_expert


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase3_expert.yaml")
    p.add_argument("--steps", type=int)
    p.add_argument("--device")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.steps:
        cfg["train"]["steps"] = args.steps
        cfg["train"]["log_every"] = min(cfg["train"]["log_every"], args.steps)
        cfg["train"]["warmup_steps"] = min(cfg["train"]["warmup_steps"], args.steps)

    cache = load_cache(Path(cfg["cache_path"]))
    out_dir = Path(cfg["experts_dir"]) / cfg["name"]
    info = train_expert(cache, cfg, out_dir, args.device or cfg["device"])
    meta = {
        "name": cfg["name"],
        "suite": cfg["suite"],
        "task_id": cfg["task_id"],
        "instruction": cache["instruction"],
        "paraphrases": cache["texts"],
        "encoder": cfg["encoder"],
        "inference": cfg["inference"],
        "n_train_episodes": int(cache["episode_index"].unique().numel()) - len(info["val_episodes"]),
        "n_params": info["n_params"],
        "final": info["history"][-1] if info["history"] else None,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print("saved expert ->", out_dir)


if __name__ == "__main__":
    main()
