import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from vlarouter.data.feature_cache import load_cache
from vlarouter.encoder.siglip import SiglipEncoder
from vlarouter.envs.libero import IMAGE_KEYS, LiberoTaskEnv
from vlarouter.router.prototype import PrototypeRouter, load_meta

NEG_CACHE = Path("cache/router/negatives.pt")


def negatives(encoder, suites, seed, skip):
    if NEG_CACHE.exists():
        return torch.load(NEG_CACHE)
    from lerobot.sim.integrations.libero import _get_suite

    out = []
    for suite in suites:
        for tid in range(_get_suite(suite).n_tasks):
            if (suite, tid) in skip:
                continue
            env = LiberoTaskEnv(suite, tid)
            obs = env.reset(seed=seed, init_state=0)
            img = encoder.encode_images(torch.from_numpy(obs[IMAGE_KEYS[0]]))[0, 0].cpu()
            out.append({"suite": suite, "task_id": tid, "instruction": env.instruction, "image": img})
            env.close()
            print(f"negative {suite}/{tid}: {env.instruction}", flush=True)
    texts = encoder.encode_text([o["instruction"] for o in out]).cpu()
    for o, t in zip(out, texts):
        o["text"] = t
    NEG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, NEG_CACHE)
    return out


def pick_threshold(pos: np.ndarray, neg: np.ndarray) -> tuple[float, dict]:
    if pos.min() > neg.max():
        return float((pos.min() + neg.max()) / 2), {"separable": True}
    cands = np.unique(np.concatenate([pos, neg]))
    bal = [((pos >= c).mean() + (neg < c).mean()) / 2 for c in cands]
    best = cands[int(np.argmax(bal))]
    return float(best), {"separable": False, "balanced_acc": float(max(bal))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/router.yaml")
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cal = cfg["calibration"]
    encoder = SiglipEncoder(cfg["encoder"]["model"], cfg["device"], cfg["encoder"]["spatial_pool"])
    router = PrototypeRouter(Path(cfg["experts_dir"]), threshold=-1)
    target = cal["target_expert"]
    meta = load_meta(Path(cfg["experts_dir"]) / target)

    cache = load_cache(Path(cal["target_cache"]))
    val_eps = json.loads((Path(cfg["experts_dir"]) / target / "train_log.json").read_text())["val_episodes"]
    first = (cache["frame_index"] == 0) & torch.isin(cache["episode_index"], torch.tensor(val_eps, dtype=torch.long))
    pos_imgs = cache["images"][first][:, 0, 0].float()
    pos_texts = encoder.encode_text(cal["heldout_paraphrases"]).cpu()
    pos = np.array([router.scores(t, i)[target] for t in pos_texts for i in pos_imgs])

    skip = {(meta["suite"], meta["task_id"])}
    negs = [n for n in negatives(encoder, cal["negative_suites"], cal["negative_seed"], skip) if n["instruction"] != meta["instruction"]]
    neg_scores = [(router.scores(n["text"], n["image"])[target], n) for n in negs]
    neg = np.array([s for s, _ in neg_scores])

    threshold, info = pick_threshold(pos, neg)
    hardest = sorted(neg_scores, key=lambda x: -x[0])[:10]
    report = {
        "threshold": threshold,
        **info,
        "pos": {"n": len(pos), "min": float(pos.min()), "mean": float(pos.mean())},
        "neg": {"n": len(neg), "max": float(neg.max()), "mean": float(neg.mean())},
        "tpr": float((pos >= threshold).mean()),
        "fpr": float((neg >= threshold).mean()),
        "hardest_negatives": [{"score": s, "suite": n["suite"], "task_id": n["task_id"], "instruction": n["instruction"]} for s, n in hardest],
    }
    out = Path("outputs/router/calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not args.no_write:
        cfg["threshold"] = round(threshold, 4)
        Path(args.config).write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main()
