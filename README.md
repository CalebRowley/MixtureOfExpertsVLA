# EnsembleSmolVLA: routed small-expert policies vs. SmolVLA on LIBERO

Plan: `vla-expert-router-plan.md`. Env details: `docs/env_spec.md`.

## Setup (Apple Silicon)

```
git clone https://github.com/huggingface/lerobot.git ~/Robotics/lerobot
git -C ~/Robotics/lerobot checkout 2dbf5ef70c8e3c0faa3eac9b063176510dd9d8ac
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e "$HOME/Robotics/lerobot[smolvla,libero]"
uv pip install "hf-libero>=0.1.6,<0.2.0" "imageio[ffmpeg]" pyyaml
uv pip install -e . --no-deps
export MUJOCO_GL=cgl
```

Exact versions: `requirements.lock`.

## Status

### Phase 0: done
- MPS available (torch 2.15.0).
- `python scripts/phase0_smoke.py` runs a random-action libero_10 episode, writes
  `outputs/phase0/random_episode.mp4` (both cameras side by side) and `outputs/phase0/spec.json`.

Open issues:
- LeRobot marks LIBERO Linux-only; manual `hf-libero` install works on macOS with `MUJOCO_GL=cgl`.
- Plan asked for Python 3.10/3.11; current LeRobot requires ≥ 3.12.
