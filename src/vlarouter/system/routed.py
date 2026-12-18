from pathlib import Path

import numpy as np
import torch

from vlarouter.encoder.siglip import SiglipEncoder
from vlarouter.envs.libero import IMAGE_KEYS
from vlarouter.experts.policy import ExpertPolicy
from vlarouter.router.prototype import PrototypeRouter, load_meta


class RoutedPolicy:
    def __init__(
        self,
        experts_dir: Path,
        threshold: float,
        encoder: SiglipEncoder,
        fallback_factory,
    ):
        self.experts_dir = Path(experts_dir)
        self.encoder = encoder
        self.router = PrototypeRouter(self.experts_dir, threshold)
        self.fallback_factory = fallback_factory
        self._fallback = None
        self._experts: dict[str, ExpertPolicy] = {}
        self.route = None
        self.route_log: list[dict] = []

    def _expert(self, name: str) -> ExpertPolicy:
        if name not in self._experts:
            inf = load_meta(self.experts_dir / name).get("inference", {})
            self._experts[name] = ExpertPolicy(
                self.experts_dir / name,
                self.encoder,
                execute_steps=inf.get("execute_steps", 8),
                temporal_ensemble=inf.get("temporal_ensemble", False),
            )
        return self._experts[name]

    @property
    def fallback(self):
        if self._fallback is None:
            self._fallback = self.fallback_factory()
        return self._fallback

    def reset(self, instruction: str, first_obs: dict) -> None:
        text = self.encoder.encode_text([instruction])[0]
        image = self.encoder.encode_images(torch.from_numpy(first_obs[IMAGE_KEYS[0]]))[0, 0]
        r = self.router.route(text, image)
        self.route = r.expert or "fallback"
        self.route_log.append({"instruction": instruction, "route": self.route, "score": r.score, "nearest": r.nearest})
        if r.expert is None:
            self.active = self.fallback
            self.active.reset(instruction, first_obs)
        else:
            self.active = self._expert(r.expert)
            self.active.reset(instruction, first_obs, text_emb=text)

    def select_action(self, obs: dict) -> np.ndarray:
        return self.active.select_action(obs)
