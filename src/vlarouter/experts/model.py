from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ExpertConfig:
    image_dim: int = 768
    text_dim: int = 768
    state_dim: int = 8
    action_dim: int = 7
    n_cams: int = 2
    tokens_per_image: int = 17
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ff_dim: int = 1024
    dropout: float = 0.1
    chunk: int = 16

    def to_dict(self) -> dict:
        return asdict(self)


class ExpertHead(nn.Module):
    def __init__(self, cfg: ExpertConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.img_proj = nn.Sequential(nn.LayerNorm(cfg.image_dim), nn.Linear(cfg.image_dim, d))
        self.text_proj = nn.Sequential(nn.LayerNorm(cfg.text_dim), nn.Linear(cfg.text_dim, d))
        self.state_proj = nn.Linear(cfg.state_dim, d)
        n_in = cfg.n_cams * cfg.tokens_per_image + 2
        self.pos = nn.Parameter(torch.zeros(1, n_in + cfg.chunk, d))
        self.queries = nn.Parameter(torch.zeros(1, cfg.chunk, d))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.queries, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, cfg.ff_dim, cfg.dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers)
        self.norm = nn.LayerNorm(d)
        self.action_out = nn.Linear(d, cfg.action_dim)

    def forward(self, images: torch.Tensor, text: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        b = images.shape[0]
        img = self.img_proj(images.flatten(1, 2).float())
        tokens = torch.cat(
            [img, self.text_proj(text.float())[:, None], self.state_proj(state.float())[:, None], self.queries.expand(b, -1, -1)],
            dim=1,
        )
        out = self.encoder(tokens + self.pos)
        return self.action_out(self.norm(out[:, -self.cfg.chunk :]))
