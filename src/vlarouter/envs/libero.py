import os

os.environ.setdefault("MUJOCO_GL", "cgl")

import numpy as np
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.sim.integrations.libero import (
    TASK_SUITE_MAX_STEPS,
    LiberoEnv,
    _get_suite,
    canonical_observation,
)

IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
STATE_KEY = "observation.state"
FPS = 20


def env_config(suite: str, task_id: int) -> LiberoEnvConfig:
    return LiberoEnvConfig(task=suite, task_ids=[task_id])


class LiberoTaskEnv:
    def __init__(self, suite: str, task_id: int, image_size: int = 360, hard_reset: bool = True):
        self.suite_name = suite
        self.task_id = task_id
        self._suite = _get_suite(suite)
        self._env = LiberoEnv(
            task_suite=self._suite,
            task_id=task_id,
            task_suite_name=suite,
            obs_type="pixels_agent_pos",
            observation_height=image_size,
            observation_width=image_size,
            control_freq=FPS,
            init_states=True,
            hard_reset=hard_reset,
        )
        self.instruction: str = self._env.task_description
        self.task_name: str = self._env.task
        self.max_steps: int = TASK_SUITE_MAX_STEPS.get(suite, 500)
        self.n_init_states: int = len(self._env._init_states)

    @property
    def sim(self):
        return self._env._env

    def reset(self, seed: int, init_state: int | None) -> dict:
        self._env.init_states = init_state is not None
        if init_state is not None:
            self._env.init_state_id = init_state
        obs, _ = self._env.reset(seed=seed)
        return self._batch(obs)

    def step(self, action: np.ndarray) -> tuple[dict, bool, bool]:
        obs, _, terminated, _, info = self._env.step(np.asarray(action, dtype=np.float32).reshape(-1))
        return self._batch(obs), bool(info["is_success"]), bool(terminated)

    def _batch(self, obs: dict) -> dict:
        out = {k: v[None] for k, v in canonical_observation(obs).items()}
        out["task"] = [self.instruction]
        return out

    def close(self) -> None:
        self._env.close()
