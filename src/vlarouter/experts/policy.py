from collections import deque
from pathlib import Path

import numpy as np
import torch

from vlarouter.encoder.siglip import SiglipEncoder
from vlarouter.envs.libero import IMAGE_KEYS, STATE_KEY
from vlarouter.experts.train import load_expert


class ExpertPolicy:
    def __init__(
        self,
        expert_dir: Path,
        encoder: SiglipEncoder,
        execute_steps: int = 8,
        temporal_ensemble: bool = False,
        ensemble_k: float = 0.01,
    ):
        self.encoder = encoder
        self.device = encoder.device
        self.model, self.stats = load_expert(Path(expert_dir), str(self.device))
        self.chunk = self.model.cfg.chunk
        self.execute_steps = min(execute_steps, self.chunk)
        self.temporal_ensemble = temporal_ensemble
        self.ensemble_k = ensemble_k
        self.route = Path(expert_dir).name

    def reset(self, instruction: str, first_obs: dict, text_emb: torch.Tensor | None = None) -> None:
        self.text = text_emb if text_emb is not None else self.encoder.encode_text([instruction])[0]
        self.queue: deque[np.ndarray] = deque()
        self.history: deque[np.ndarray] = deque(maxlen=self.chunk)

    @torch.inference_mode()
    def predict_chunk(self, obs: dict) -> np.ndarray:
        imgs = torch.stack([self.encoder.encode_images(torch.from_numpy(obs[k])) for k in IMAGE_KEYS], dim=1)
        state = self.stats.norm_state(torch.from_numpy(obs[STATE_KEY]).to(self.device).float())
        pred = self.model(imgs, self.text[None].to(self.device), state)
        return self.stats.unnorm_action(pred)[0].cpu().numpy()

    def select_action(self, obs: dict) -> np.ndarray:
        if self.temporal_ensemble:
            self.history.append(self.predict_chunk(obs))
            n = len(self.history)
            preds = np.stack([c[n - 1 - i] for i, c in enumerate(self.history)])
            w = np.exp(-self.ensemble_k * np.arange(n))
            return (preds * w[:, None]).sum(0) / w.sum()
        if not self.queue:
            self.queue.extend(self.predict_chunk(obs)[: self.execute_steps])
        return self.queue.popleft()
