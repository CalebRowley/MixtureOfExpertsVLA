# LIBERO environment spec (via LeRobot)

Verified with `scripts/phase0_smoke.py` on Apple M4 Max, macOS 26, `MUJOCO_GL=cgl`.
LeRobot commit: `2dbf5ef70c8e3c0faa3eac9b063176510dd9d8ac` (cloned at `~/Robotics/lerobot`).

## Observations (LeRobot env wrapper, `obs_type=pixels_agent_pos`)

| Key | Shape | Dtype | Meaning |
|---|---|---|---|
| `observation.images.image` | 360×360×3 | uint8 | `agentview` (third-person), flipped 180° by LeRobot |
| `observation.images.image2` | 360×360×3 | uint8 | `robot0_eye_in_hand` (wrist), flipped 180° by LeRobot |
| `observation.state` | 8 | float32 | eef pos (3) + eef axis-angle (3) + gripper qpos (2) |

Resolution is configurable via `LiberoEnvConfig.observation_height/width`.
Vector env: every array has a leading batch dim (`n_envs`).

## Actions

- 7-D: delta eef position (3) + delta eef rotation axis-angle (3) + gripper (1, -1 open / +1 close).
- OSC_POSE controller, `control_mode="relative"` (`use_delta=True`). Nominal range [-1, 1]; gym space reports ±inf.

## Timing

- Control frequency: 20 Hz.
- On reset, LeRobot sets the init state then runs 10 no-op steps before returning the first obs.
- Max episode steps: `libero_spatial` 280, `libero_object` 280, `libero_goal` 300, `libero_10` 520, `libero_90` 400.

## Init states and seeds

- Every task ships 50 fixed init states. The env cycles through them: `init_state_id` advances by `n_envs` each reset.
- `info["is_success"]` is the success flag; `info["task"]` is the language instruction.
- Train/eval split used in this project: **eval uses the 50 fixed init states; training demos use freshly sampled
  placements (`init_states=False`, random seeds)**, so no eval init state appears in training.

## macOS notes

- LeRobot's `libero` extra installs `hf-libero` only on Linux. On macOS install it manually:
  `uv pip install "hf-libero>=0.1.6,<0.2.0"`. It works with `MUJOCO_GL=cgl`.
- LeRobot now needs Python ≥ 3.12 (plan said 3.10/3.11). Using 3.12.
- First run downloads LIBERO assets to `~/.cache/libero/assets` and writes `~/.libero/config.yaml`.
