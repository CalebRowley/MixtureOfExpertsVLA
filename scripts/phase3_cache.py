import argparse
from pathlib import Path

import yaml

from vlarouter.data.feature_cache import build_cache
from vlarouter.encoder.siglip import SiglipEncoder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase3_expert.yaml")
    p.add_argument("--max-episodes", type=int)
    p.add_argument("--device")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    enc_cfg = cfg["encoder"]
    encoder = SiglipEncoder(enc_cfg["model"], args.device or cfg["device"], enc_cfg["spatial_pool"])
    cache = build_cache(
        cfg["dataset"]["repo_id"],
        cfg["dataset"]["root"],
        encoder,
        Path(cfg["cache_path"]),
        cfg["paraphrases"],
        batch_size=enc_cfg["batch_size"],
        max_episodes=args.max_episodes,
    )
    print("cached", tuple(cache["images"].shape), "->", cfg["cache_path"])


if __name__ == "__main__":
    main()
