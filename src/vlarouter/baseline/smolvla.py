from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.utils import prepare_canonical_observation
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.processor.converters import policy_output_to_transition, transition_to_policy_action
from lerobot.processor.relative_action_processor import bind_relative_anchor
from lerobot.utils.constants import ACTION

from vlarouter.envs.libero import env_config

DEFAULT_CHECKPOINT = "lerobot/smolvla_libero"


class SmolVLAPolicy:
    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str = "mps", suite: str = "libero_10"):
        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        cfg.pretrained_path = Path(checkpoint) if Path(checkpoint).exists() else checkpoint
        cfg.device = device
        env_cfg = env_config(suite, 0)
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
        self.policy = make_policy(cfg=cfg, env_cfg=env_cfg)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=cfg.pretrained_path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        bind_relative_anchor(self.policy, self.pre)
        self.route = "smolvla"

    def reset(self, instruction: str, first_obs: dict) -> None:
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    @torch.inference_mode()
    def select_action(self, obs: dict) -> np.ndarray:
        task = obs["task"]
        batch = prepare_canonical_observation({k: v for k, v in obs.items() if k != "task"})
        batch["task"] = task
        batch = self.pre(self.env_pre(batch))
        action = transition_to_policy_action(policy_output_to_transition(self.policy.select_action(batch)))
        action = self.post(action)
        action = self.env_post({ACTION: action})[ACTION]
        return action.to("cpu").numpy()[0]
