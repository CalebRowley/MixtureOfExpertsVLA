import argparse
import json
from pathlib import Path

import yaml

from vlarouter.baseline.smolvla import SmolVLAPolicy
from vlarouter.eval.rollout import run_episodes, save_result


def parse_tasks(specs: list[str]) -> list[tuple[str, int]]:
    tasks = []
    for spec in specs:
        suite, ids = spec.split(":")
        if "-" in ids:
            lo, hi = ids.split("-")
            tasks += [(suite, i) for i in range(int(lo), int(hi) + 1)]
        else:
            tasks += [(suite, int(i)) for i in ids.split(",")]
    return tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/phase1_baseline.yaml")
    p.add_argument("--tasks", nargs="*", help="suite:ids, e.g. libero_90:0-9 or libero_10:0,3")
    p.add_argument("--n-episodes", type=int)
    p.add_argument("--out", default="outputs/baseline")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--summary", default="summary")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.tasks:
        cfg["tasks"] = args.tasks
    if args.n_episodes:
        cfg["n_episodes"] = args.n_episodes

    out = Path(args.out)
    policy = SmolVLAPolicy(cfg["checkpoint"], cfg["device"])
    summary_path = out / f"{args.summary}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for suite, task_id in parse_tasks(cfg["tasks"]):
        name = f"{suite}_{task_id:02d}_n{cfg['n_episodes']}"
        path = out / f"{name}.json"
        if args.skip_existing and path.exists():
            continue
        result = run_episodes(
            policy,
            "smolvla",
            suite,
            task_id,
            cfg["n_episodes"],
            seed=cfg["seed"],
            video_dir=out / "videos" / name,
            n_videos=cfg["n_videos"],
        )
        save_result(result, path, cfg)
        summary[name] = {
            "instruction": result.instruction,
            "success_rate": result.success_rate,
            "n": len(result.episodes),
            "latency_ms": result.mean_step_latency_ms,
        }
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"== {name}: {result.success_rate:.2f} | {result.instruction}", flush=True)


if __name__ == "__main__":
    main()
