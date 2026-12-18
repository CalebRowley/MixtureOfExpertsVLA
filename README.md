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

### Phase 1: done
- Baseline: `lerobot/smolvla_libero`. Target task: libero_90 #49 (see `docs/target_task.md`).
- `python scripts/phase1_baseline.py --tasks libero_90:0-89 --n-episodes 5` screens SmolVLA (results in `outputs/baseline/`).
- `python scripts/phase1_rank.py --n 5` ranks the screen.
- Policy interface for every eval: `reset(instruction, first_obs)` + `select_action(obs) -> (7,)` (`src/vlarouter/eval/rollout.py`).

Open issues:
- Target-task baseline only has 25 episodes (0 successes); full 50 deferred to Phase 5.

### Phase 2: code done, full collection not run yet
- Scripted controller: `src/vlarouter/scripted/pick_place.py` (ground-truth poses, waypoint P-control, per-episode noise). 6/6 in tests.
- Training demos use random placements with seeds from 100000, disjoint from the 50 fixed eval init states.

### Phases 3–5: code done and smoke-tested on 1 demo, not run at scale
- Encoder: SigLIP base, frozen, 17 tokens/camera (pooled + 4×4 pool). Expert head: 5.16M params, chunk 16, executes 8.
- Router: prototypes = normalized concat(text emb, first-frame agentview pooled emb); cosine NN + threshold, else SmolVLA.
- New expert = new folder in `experts/` with `head.pt`, `norm_stats.json`, `prototypes.pt`, `meta.json`.

## Remaining compute steps (run in order, plugged in)

```
python scripts/phase2_collect.py --overwrite        # ~35 min, 200 demos
python scripts/phase3_cache.py                      # SigLIP features for all frames
python scripts/phase3_train.py                      # expert head, 20k steps on MPS
python scripts/phase4_register.py                   # prototypes.pt
python scripts/phase4_calibrate.py                  # ~130 env resets, writes threshold to configs/router.yaml
python scripts/phase5_eval.py                       # expert, routed, smolvla x 50 episodes -> outputs/eval/results.json
```

## Results (Phase 5, libero_90 #49, 50 eval init states, seeds 1000–1049)

| Policy | Success | Latency (ms/step, MPS) |
|---|---|---|
| SmolVLA (`lerobot/smolvla_libero`) | 0% (0/50) | 16.4 |
| RoutedPolicy (router in the loop) | **62% (31/50)** | 3.8 |
| Expert alone (oracle routing) | 62% (31/50) | 3.8 |

Success criterion (≥ +30 points over SmolVLA) met: +62 points. The router sent all 50 episodes to the expert.

Router calibration (`outputs/router/calibration.json`): threshold 0.955. Held-out paraphrases × held-out first frames route to the expert 80/80.
1 of 128 other LIBERO tasks is misrouted: libero_90 #48 "pick up the ketchup and put it in the basket" (same scene).

Notes:
- The first expert trained on noise-free scripted demos scored 0/5: no recovery data, so small errors compounded.
  Fixed by DART-style collection (`configs/phase2_collect_dart.yaml`): random action noise and short push bursts are executed,
  while the controller's clean corrective action is recorded as the label. Old expert kept in `outputs/old_experts/`.
- Expert pipeline uses `configs/phase3_expert_dart.yaml`.

Open issues:
- Router confuses same-scene tasks with near-identical instructions (#48). A second expert for that task, or more weight on the object noun, would be needed.
- Remaining expert failures mostly hover over the can without grasping.
