import math
from typing import Protocol

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, SiglipModel

DEFAULT_MODEL = "google/siglip-base-patch16-224"


class Encoder(Protocol):
    dim: int
    tokens_per_image: int

    def encode_images(self, imgs: torch.Tensor) -> torch.Tensor: ...

    def encode_text(self, texts: list[str]) -> torch.Tensor: ...


class SiglipEncoder:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "mps", spatial_pool: int = 4):
        self.device = torch.device(device)
        self.model = SiglipModel.from_pretrained(model_name).to(self.device).eval()
        self.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        vcfg = self.model.config.vision_config
        self.image_size = vcfg.image_size
        self.dim = vcfg.hidden_size
        self.text_dim = self.model.config.text_config.hidden_size
        self.spatial_pool = spatial_pool
        self.tokens_per_image = 1 + spatial_pool * spatial_pool

    def _preprocess(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.dtype == torch.uint8:
            imgs = imgs.float() / 255
        if imgs.shape[-1] == 3:
            imgs = imgs.permute(0, 3, 1, 2)
        imgs = F.interpolate(imgs.to(self.device), size=self.image_size, mode="bilinear", antialias=True)
        return (imgs - 0.5) / 0.5

    @torch.inference_mode()
    def encode_images(self, imgs: torch.Tensor) -> torch.Tensor:
        out = self.model.vision_model(pixel_values=self._preprocess(imgs))
        pooled = out.pooler_output[:, None]
        patches = out.last_hidden_state
        b, n, d = patches.shape
        side = int(math.isqrt(n))
        grid = patches.transpose(1, 2).reshape(b, d, side, side)
        spatial = F.adaptive_avg_pool2d(grid.cpu(), self.spatial_pool).to(self.device).flatten(2).transpose(1, 2)
        return torch.cat([pooled, spatial], dim=1)

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(texts, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        return self.model.text_model(input_ids=tok["input_ids"]).pooler_output
