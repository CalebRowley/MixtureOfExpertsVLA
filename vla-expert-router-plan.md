# Plan: Routed Small-Expert Policy System vs. SmolVLA (LIBERO, Apple Silicon)

## Goal

Build a robot policy system made of:
- a **shared frozen encoder** (vision + text),
- a **router** that picks one **small task-specific expert head** per episode,
- a **fallback generalist** (SmolVLA) for tasks no expert covers.

Then show that the system **beats SmolVLA on a task SmolVLA is bad at**. That is the only benchmark in scope for now.

New tasks get added by training a new expert head and registering it with the router. The router is never retrained, and existing experts are never touched.

## Hardware and constraints

- Apple M4 Max, macOS. Use the PyTorch `mps` device. Nothing CUDA-only.
- Simulator: LIBERO (robosuite/MuJoCo), through Hugging Face LeRobot.
- MuJoCo rendering on macOS: use `MUJOCO_GL=glfw` (or `cgl`). Don't use `egl` or `osmesa`, which Linux guides suggest.
- LIBERO pins old dependencies (numpy, robosuite). Use a dedicated venv (Python 3.10 or 3.11) and record the exact working versions in `requirements.lock`.

## Repo layout

```
vla-router/
  README.md
  pyproject.toml / requirements.lock
  configs/                 # yaml configs per experiment
  src/vlarouter/
    envs/                  # LIBERO wrappers, seeding, init-state handling
    baseline/              # SmolVLA loading + eval
    scripted/              # scripted expert controllers per task
    data/                  # demo collection, LeRobot-format datasets, feature cache
    encoder/               # frozen shared encoder
    experts/               # expert head model + training
    router/                # prototype router + registry
    system/                # RoutedPolicy (router + experts + fallback)
    eval/                  # rollout + success-rate eval, video saving
  scripts/                 # CLI entry points, one per phase
  experts/                 # saved expert checkpoints + prototypes (gitignored)
  outputs/                 # logs, videos, results json (gitignored)
```

## Phase 0: Environment setup and smoke test

1. Install LeRobot with the SmolVLA and LIBERO extras (`pip install -e ".[smolvla,libero]"` from the LeRobot repo). Check the current LeRobot docs for the exact install and eval commands. Don't assume old CLI names.
2. Check that `torch.backends.mps.is_available()` is true.
3. Run one LIBERO episode with random actions, save an mp4, and confirm both cameras render.
4. Write down the observation and action spec: camera names, image resolution, proprio dims, action dims (expected: 7-D delta end-effector + gripper; verify), control frequency, and max episode steps per suite.

**Done when:** a random-action episode video is saved, and the spec is written to `docs/env_spec.md`.

## Phase 1: Baseline SmolVLA and target task selection

1. Find a SmolVLA checkpoint fine-tuned on LIBERO on the Hugging Face Hub (search for `smolvla libero`). Check its model card for which suites it was trained on. If no suitable one exists, use `lerobot/smolvla_base` and note it.
2. Build `eval/rollout.py`: given any policy with a `select_action(obs) -> action` interface, run N episodes on a task using **fixed LIBERO init states and seeds**. Report the success rate and save videos of the first few episodes.
3. Evaluate SmolVLA on candidate tasks: LIBERO-90 tasks outside its fine-tuning suites, plus its own tasks with perturbations (shifted object positions, distractors, paraphrased instruction).
4. Pick **one target task** where SmolVLA's success rate is ≤ 20% over ≥ 50 episodes, and that looks feasible for a scripted controller (pick-and-place style, not deformables).

**Done when:** `outputs/baseline/*.json` holds per-task success rates, and the target task and its reasons are recorded in `docs/target_task.md`.

## Phase 2: Scripted expert and demo collection

1. Write a scripted controller for the target task using privileged sim state (ground-truth object poses). The waypoint sequence is pre-grasp → grasp → lift → transport → place → release, sent through the env's native controller. Add small random noise to the waypoints for demo diversity.
2. Collect demos over varied init states (use different init-state indices or seeds from the eval set). Keep **successes only**. Target ≥ 200 successful demos.
3. Save the demos as a LeRobot-format dataset with the same observation and action keys the eval uses.
4. Hold out the init states used for evaluation. **No eval init state may appear in the training demos.**

**Done when:** the scripted controller succeeds ≥ 80% of the time, the dataset is saved, and a few demo videos look right.

## Phase 3: Shared encoder and expert head

### Encoder (frozen)
- Default: a SigLIP base model (vision + text towers), for example `google/siglip-base-patch16-224`. Keep it behind an `Encoder` interface so it can be swapped.
- `encode_images(imgs) -> tokens` returns a small set of tokens per camera. Start with the pooled embedding plus a 4×4 spatial pool. Make the token count configurable.
- `encode_text(str) -> vector`.
- **Precompute and cache the encoder features** for all demo frames to disk. The expert heads then train on the cached features. This is what makes expert training fast on the Mac.

### Expert head (~5–20M params)
- Inputs: camera tokens, the instruction embedding, and the proprio state (projected).
- Architecture: a small transformer encoder over the input tokens, plus learned action queries that decode an **action chunk** of length H (start with H=16; make it configurable).
- Loss: L1 on normalized actions (ACT-style). Flow-matching head is an optional later variant.
- Normalize actions and proprio with per-expert dataset statistics, saved alongside the checkpoint.
- At inference: temporal ensembling or execute-k-of-H. Make the choice configurable; start with executing 8 of 16 actions.

**Done when:** the expert trains on the cached features, the loss converges, and an open-loop check on held-out demos looks sane.

## Phase 4: Router and RoutedPolicy

### Expert registry
Each expert lives in `experts/<name>/` with:
- `head.pt`
- `norm_stats.json`
- `prototypes.pt`
- `meta.json` (task name, instructions, training info)

### Prototype router
- Prototype = concat(normalized text embedding of the instruction, normalized image embedding of the first frame).
- Each expert stores prototypes from its training demos: all instruction paraphrases × a sample of first frames. Generate 5–10 paraphrases of the task instruction, by hand or templated.
- Routing: cosine nearest neighbor against all registered prototypes. If max similarity < threshold, use the fallback generalist.
- Calibrate the threshold on held-out frames and paraphrases of the target task versus other LIBERO tasks. Store it in config.
- Route **once at episode start**. Per-step routing and chaining experts are out of scope.

### RoutedPolicy
- `reset(instruction, first_obs)` → runs the router and picks an expert or the fallback.
- `select_action(obs)` → runs the shared encoder plus the chosen expert head, or SmolVLA.
- Log which route was chosen for every episode.

### Extensibility
Registering a new expert means dropping a folder into `experts/`. No other code or model changes.

**Done when:** the target-task instruction routes to the expert, and other LIBERO task instructions route to the fallback.

## Phase 5: Evaluation (the only benchmark in scope)

Compare on the **target task only**, using the same held-out init states and seeds, with ≥ 50 episodes each:

| Policy | Success rate |
|---|---|
| SmolVLA (baseline) | from Phase 1 |
| RoutedPolicy (full system, router in the loop) | |
| Expert head alone (oracle routing) | |

Also log the average per-step latency on MPS for SmolVLA and for RoutedPolicy. This is informational only.

**Success criterion:** RoutedPolicy beats SmolVLA on the target task by a clear margin (≥ +30 points absolute).

Save results to `outputs/eval/results.json`, plus videos of successes and failures for both policies.

## If the expert underperforms, try in this order

1. More demos, or more varied ones (more init-state diversity, more waypoint noise).
2. More image tokens from the encoder (finer spatial pooling), or add the wrist camera if it isn't already used.
3. Unfreeze the encoder's last block, or train with image augmentations. This needs on-the-fly encoding instead of the feature cache.
4. Switch the chunk length or execution horizon, or turn on temporal ensembling.
5. Switch to a flow-matching action head.

## Stretch (only after Phase 5 passes)

Add a second target task with its own scripted controller and expert. Confirm that both tasks route correctly and that the first expert's results don't change, with no router retraining.

## Out of scope for now

- Benchmarks other than target-task success against SmolVLA
- Forgetting comparisons
- Generalization or perturbation studies
- Long-horizon chaining of experts
- Distillation into SmolVLA
- LoRA-adapter variants

## Working conventions

- Each phase has its own script in `scripts/` and its own yaml config. Results go to `outputs/<phase>/`.
- Fix seeds everywhere and log the full config with every run.
- Prefer LeRobot's existing utilities (datasets, env wrappers, SmolVLA policy) over reimplementing them.
- At the end of each phase, update `README.md` with what works, the exact commands, and any open issues.
- If a dependency or a macOS-specific problem blocks progress for more than a few attempts, document it in `docs/issues.md` and propose alternatives instead of hacking around it silently.
