import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import imageio.v3 as iio
import numpy as np

from vlarouter.envs.libero import FPS, IMAGE_KEYS, LiberoTaskEnv


class Policy(Protocol):
    def reset(self, instruction: str, first_obs: dict) -> None: ...

    def select_action(self, obs: dict) -> np.ndarray: ...


@dataclass
class EpisodeResult:
    index: int
    init_state: int
    seed: int
    success: bool
    steps: int
    route: str | None = None


@dataclass
class EvalResult:
    suite: str
    task_id: int
    instruction: str
    policy: str
    episodes: list[EpisodeResult] = field(default_factory=list)
    mean_step_latency_ms: float = 0.0

    @property
    def success_rate(self) -> float:
        return float(np.mean([e.success for e in self.episodes])) if self.episodes else 0.0

    def to_dict(self) -> dict:
        return {
            "suite": self.suite,
            "task_id": self.task_id,
            "instruction": self.instruction,
            "policy": self.policy,
            "n_episodes": len(self.episodes),
            "success_rate": self.success_rate,
            "mean_step_latency_ms": self.mean_step_latency_ms,
            "episodes": [e.__dict__ for e in self.episodes],
        }


def _frame(obs: dict) -> np.ndarray:
    return np.concatenate([obs[k][0] for k in IMAGE_KEYS], axis=1)


def run_episodes(
    policy: Policy,
    policy_name: str,
    suite: str,
    task_id: int,
    n_episodes: int,
    seed: int = 0,
    first_init_state: int = 0,
    video_dir: Path | None = None,
    n_videos: int = 0,
    instruction: str | None = None,
    env_kwargs: dict | None = None,
) -> EvalResult:
    env = LiberoTaskEnv(suite, task_id, **(env_kwargs or {}))
    instruction = instruction or env.instruction
    result = EvalResult(suite, task_id, instruction, policy_name)
    step_times = []
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)

    try:
        for i in range(n_episodes):
            ep_seed = seed + i
            init_state = (first_init_state + i) % env.n_init_states
            obs = env.reset(seed=ep_seed, init_state=init_state)
            obs["task"] = [instruction]
            policy.reset(instruction, obs)
            frames = [_frame(obs)] if i < n_videos else None
            success, steps = False, 0
            while steps < env.max_steps:
                t0 = time.perf_counter()
                action = policy.select_action(obs)
                step_times.append(time.perf_counter() - t0)
                obs, success, terminated = env.step(action)
                obs["task"] = [instruction]
                steps += 1
                if frames is not None:
                    frames.append(_frame(obs))
                if success or terminated:
                    break
            result.episodes.append(
                EpisodeResult(
                    index=i,
                    init_state=init_state,
                    seed=ep_seed,
                    success=success,
                    steps=steps,
                    route=getattr(policy, "route", None),
                )
            )
            if frames is not None:
                tag = "success" if success else "fail"
                iio.imwrite(video_dir / f"ep{i:03d}_{tag}.mp4", np.stack(frames), fps=FPS)
            print(f"[{policy_name}] {suite}/{task_id} ep {i}: success={success} steps={steps}", flush=True)
    finally:
        env.close()

    result.mean_step_latency_ms = 1000 * float(np.mean(step_times)) if step_times else 0.0
    return result


def save_result(result: EvalResult, path: Path, config: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = result.to_dict()
    data["config"] = config or {}
    path.write_text(json.dumps(data, indent=2))
