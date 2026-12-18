import argparse
import json
from pathlib import Path

import yaml

from vlarouter.baseline.smolvla import SmolVLAPolicy
from vlarouter.encoder.siglip import SiglipEncoder
from vlarouter.eval.rollout import run_episodes, save_result
from vlarouter.experts.policy import ExpertPolicy
from vlarouter.router.prototype import load_meta
from vlarouter.system.routed import RoutedPolicy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase5_eval.yaml")
    p.add_argument("--policies", nargs="*")
    p.add_argument("--n-episodes", type=int)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    rcfg = yaml.safe_load(Path(cfg["router_config"]).read_text())
    policies = args.policies or cfg["policies"]
    n = args.n_episodes or cfg["n_episodes"]
    out = Path(cfg["out"])
    device = cfg["device"]

    encoder = None
    if {"routed", "expert"} & set(policies):
        encoder = SiglipEncoder(rcfg["encoder"]["model"], device, rcfg["encoder"]["spatial_pool"])
    expert_dir = Path(rcfg["experts_dir"]) / cfg["expert"]

    def make(name):
        if name == "smolvla":
            return SmolVLAPolicy(cfg["smolvla_checkpoint"], device)
        if name == "routed":
            return RoutedPolicy(
                Path(rcfg["experts_dir"]),
                rcfg["threshold"],
                encoder,
                lambda: SmolVLAPolicy(cfg["smolvla_checkpoint"], device),
            )
        if name == "expert":
            inf = load_meta(expert_dir).get("inference", {})
            return ExpertPolicy(expert_dir, encoder, inf.get("execute_steps", 8), inf.get("temporal_ensemble", False))
        raise ValueError(name)

    results_path = out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for name in policies:
        policy = make(name)
        r = run_episodes(
            policy,
            name,
            cfg["suite"],
            cfg["task_id"],
            n,
            seed=cfg["seed"],
            first_init_state=cfg["first_init_state"],
            video_dir=out / "videos" / name,
            n_videos=cfg["n_videos"],
        )
        save_result(r, out / f"{name}.json", {"eval": cfg, "router": rcfg})
        results[name] = {
            "success_rate": r.success_rate,
            "n_episodes": len(r.episodes),
            "mean_step_latency_ms": r.mean_step_latency_ms,
        }
        if name == "routed":
            results[name]["routes"] = {k: sum(e.route == k for e in r.episodes) for k in {e.route for e in r.episodes}}
        results_path.write_text(json.dumps(results, indent=2))
        print(f"== {name}: {r.success_rate:.2f} over {len(r.episodes)} | {r.mean_step_latency_ms:.1f} ms/step", flush=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
