import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from vlarouter.experts.model import ExpertConfig, ExpertHead


@dataclass
class NormStats:
    state_mean: torch.Tensor
    state_std: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor

    @classmethod
    def fit(cls, state: torch.Tensor, action: torch.Tensor) -> "NormStats":
        eps = 1e-6
        return cls(state.mean(0), state.std(0) + eps, action.mean(0), action.std(0) + eps)

    def to_json(self) -> dict:
        return {k: v.tolist() for k, v in self.__dict__.items()}

    @classmethod
    def from_json(cls, d: dict) -> "NormStats":
        return cls(**{k: torch.tensor(v) for k, v in d.items()})

    def norm_state(self, x):
        return (x - self.state_mean.to(x.device)) / self.state_std.to(x.device)

    def norm_action(self, x):
        return (x - self.action_mean.to(x.device)) / self.action_std.to(x.device)

    def unnorm_action(self, x):
        return x * self.action_std.to(x.device) + self.action_mean.to(x.device)


class ChunkDataset(Dataset):
    def __init__(self, cache: dict, indices: torch.Tensor, chunk: int):
        self.c = cache
        self.idx = indices
        self.chunk = chunk
        ep = cache["episode_index"]
        last = torch.zeros_like(ep)
        for e in ep.unique():
            m = ep == e
            last[m] = torch.nonzero(m).max()
        self.last = last

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        t = int(self.idx[i])
        steps = torch.arange(t, t + self.chunk)
        mask = steps <= self.last[t]
        steps = torch.minimum(steps, self.last[t])
        text_i = torch.randint(len(self.c["text"]), ())
        return {
            "images": self.c["images"][t],
            "text": self.c["text"][text_i],
            "state": self.c["state"][t],
            "action": self.c["action"][steps],
            "mask": mask,
        }


def split_episodes(cache: dict, val_frac: float, seed: int):
    eps = cache["episode_index"].unique()
    g = torch.Generator().manual_seed(seed)
    eps = eps[torch.randperm(len(eps), generator=g)]
    n_val = max(1, int(round(len(eps) * val_frac))) if len(eps) > 1 else 0
    val_eps = eps[:n_val]
    is_val = torch.isin(cache["episode_index"], val_eps)
    return torch.nonzero(~is_val)[:, 0], torch.nonzero(is_val)[:, 0], val_eps.tolist()


def masked_l1(pred, target, mask):
    err = (pred - target).abs().mean(-1)
    return (err * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def evaluate(model, loader, stats, device):
    model.eval()
    tot, raw, n = 0.0, torch.zeros(model.cfg.action_dim), 0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        pred = model(b["images"], b["text"], stats.norm_state(b["state"]))
        tot += masked_l1(pred, stats.norm_action(b["action"]), b["mask"]).item() * len(pred)
        err = (stats.unnorm_action(pred) - b["action"]).abs() * b["mask"][..., None]
        raw += (err.sum((0, 1)) / b["mask"].sum().clamp(min=1)).cpu() * len(pred)
        n += len(pred)
    model.train()
    return tot / max(n, 1), (raw / max(n, 1)).tolist()


def train_expert(cache: dict, cfg: dict, out_dir: Path, device: str = "mps") -> dict:
    torch.manual_seed(cfg["seed"])
    tcfg = cfg["train"]
    mcfg = ExpertConfig(
        n_cams=cache["images"].shape[1], tokens_per_image=cache["images"].shape[2], **cfg["model"]
    )
    train_idx, val_idx, val_eps = split_episodes(cache, tcfg["val_frac"], cfg["seed"])
    stats = NormStats.fit(cache["state"][train_idx], cache["action"][train_idx])
    train_dl = DataLoader(
        ChunkDataset(cache, train_idx, mcfg.chunk), batch_size=tcfg["batch_size"], shuffle=True, drop_last=True
    )
    val_dl = DataLoader(ChunkDataset(cache, val_idx, mcfg.chunk), batch_size=tcfg["batch_size"]) if len(val_idx) else None

    model = ExpertHead(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    warmup, steps = tcfg["warmup_steps"], tcfg["steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)),
    )

    print(f"expert params: {n_params / 1e6:.2f}M | train frames {len(train_idx)} | val frames {len(val_idx)}")
    history, step, t0 = [], 0, time.time()
    while step < steps:
        for b in train_dl:
            b = {k: v.to(device) for k, v in b.items()}
            pred = model(b["images"], b["text"], stats.norm_state(b["state"]))
            loss = masked_l1(pred, stats.norm_action(b["action"]), b["mask"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            if step % tcfg["log_every"] == 0 or step == steps:
                rec = {"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
                if val_dl is not None:
                    rec["val_loss"], rec["val_l1_raw"] = evaluate(model, val_dl, stats, device)
                history.append(rec)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "val_l1_raw"}), flush=True)
            if step >= steps:
                break

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": mcfg.to_dict(), "state_dict": model.state_dict()}, out_dir / "head.pt")
    (out_dir / "norm_stats.json").write_text(json.dumps(stats.to_json(), indent=2))
    info = {"n_params": n_params, "val_episodes": val_eps, "history": history, "train_config": cfg}
    (out_dir / "train_log.json").write_text(json.dumps(info, indent=2))
    return info


def load_expert(out_dir: Path, device: str = "mps") -> tuple[ExpertHead, NormStats]:
    ckpt = torch.load(out_dir / "head.pt", map_location="cpu", weights_only=False)
    model = ExpertHead(ExpertConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    stats = NormStats.from_json(json.loads((out_dir / "norm_stats.json").read_text()))
    return model.to(device).eval(), stats
