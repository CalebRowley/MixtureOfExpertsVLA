import argparse
import json
from pathlib import Path

import torch
import yaml

from vlarouter.data.feature_cache import load_cache
from vlarouter.router.prototype import build_prototypes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase3_expert.yaml")
    p.add_argument("--max-frames", type=int, default=50)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(cfg["experts_dir"]) / cfg["name"]
    cache = load_cache(Path(cfg["cache_path"]))
    val_eps = json.loads((out_dir / "train_log.json").read_text())["val_episodes"]

    first = (cache["frame_index"] == 0) & ~torch.isin(cache["episode_index"], torch.tensor(val_eps, dtype=torch.long))
    frames = cache["images"][first][:, 0, 0].float()
    g = torch.Generator().manual_seed(cfg["seed"])
    frames = frames[torch.randperm(len(frames), generator=g)[: args.max_frames]]
    protos = build_prototypes(cache["text"], frames)
    torch.save(protos, out_dir / "prototypes.pt")
    print(f"prototypes {tuple(protos.shape)} = {len(cache['text'])} texts x {len(frames)} first frames -> {out_dir}")


if __name__ == "__main__":
    main()
