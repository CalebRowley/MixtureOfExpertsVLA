from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader

from vlarouter.encoder.siglip import SiglipEncoder
from vlarouter.envs.libero import IMAGE_KEYS, STATE_KEY


def build_cache(
    repo_id: str,
    root: str | Path,
    encoder: SiglipEncoder,
    out_path: Path,
    paraphrases: list[str],
    batch_size: int = 64,
    max_episodes: int | None = None,
) -> dict:
    episodes = list(range(max_episodes)) if max_episodes else None
    ds = LeRobotDataset(repo_id, root=root, episodes=episodes)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    images, states, actions, ep_idx, frame_idx = [], [], [], [], []
    for batch in loader:
        cams = [encoder.encode_images(batch[k]).to("cpu", torch.float16) for k in IMAGE_KEYS]
        images.append(torch.stack(cams, dim=1))
        states.append(batch[STATE_KEY].float())
        actions.append(batch["action"].float())
        ep_idx.append(batch["episode_index"].long())
        frame_idx.append(batch["frame_index"].long())
        print(f"encoded {sum(len(x) for x in images)}/{len(ds)} frames", flush=True)

    instruction = ds.meta.tasks.index[0]
    texts = [instruction] + [t for t in paraphrases if t != instruction]
    cache = {
        "images": torch.cat(images),
        "state": torch.cat(states),
        "action": torch.cat(actions),
        "episode_index": torch.cat(ep_idx),
        "frame_index": torch.cat(frame_idx),
        "text": encoder.encode_text(texts).to("cpu", torch.float32),
        "texts": texts,
        "instruction": instruction,
        "image_keys": list(IMAGE_KEYS),
        "spatial_pool": encoder.spatial_pool,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out_path)
    return cache


def load_cache(path: Path) -> dict:
    return torch.load(path, weights_only=False)
