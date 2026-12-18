import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


def prototype(text_emb: torch.Tensor, image_emb: torch.Tensor) -> torch.Tensor:
    text_emb, image_emb = torch.atleast_2d(text_emb).float(), torch.atleast_2d(image_emb).float()
    return F.normalize(torch.cat([F.normalize(text_emb, dim=-1), F.normalize(image_emb, dim=-1)], dim=-1), dim=-1)


def build_prototypes(text_embs: torch.Tensor, first_frame_embs: torch.Tensor) -> torch.Tensor:
    t = text_embs[:, None].expand(-1, len(first_frame_embs), -1)
    i = first_frame_embs[None].expand(len(text_embs), -1, -1)
    return prototype(t.reshape(-1, t.shape[-1]), i.reshape(-1, i.shape[-1]))


@dataclass
class Route:
    expert: str | None
    score: float
    nearest: str


class PrototypeRouter:
    def __init__(self, experts_dir: Path, threshold: float):
        self.threshold = threshold
        self.names: list[str] = []
        protos, owners = [], []
        for d in sorted(Path(experts_dir).iterdir()):
            f = d / "prototypes.pt"
            if not (d / "head.pt").exists() or not f.exists():
                continue
            p = torch.load(f, map_location="cpu")
            self.names.append(d.name)
            protos.append(p)
            owners += [len(self.names) - 1] * len(p)
        self.protos = torch.cat(protos) if protos else torch.zeros(0, 1)
        self.owners = torch.tensor(owners, dtype=torch.long)

    def scores(self, text_emb: torch.Tensor, image_emb: torch.Tensor) -> dict[str, float]:
        q = prototype(text_emb.cpu(), image_emb.cpu())[0]
        sims = self.protos @ q
        return {n: sims[self.owners == i].max().item() for i, n in enumerate(self.names)}

    def route(self, text_emb: torch.Tensor, image_emb: torch.Tensor) -> Route:
        if not self.names:
            return Route(None, float("-inf"), "")
        scores = self.scores(text_emb, image_emb)
        best = max(scores, key=scores.get)
        return Route(best if scores[best] >= self.threshold else None, scores[best], best)


def load_meta(expert_dir: Path) -> dict:
    return json.loads((Path(expert_dir) / "meta.json").read_text())
