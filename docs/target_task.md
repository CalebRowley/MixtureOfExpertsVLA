# Target task

**libero_90 task 49: "pick up the tomato sauce and put it in the basket"**

## Baseline: `lerobot/smolvla_libero`

- Trained on `lerobot/libero` (libero_spatial, libero_object, libero_goal, libero_10; 40 tasks, 25k steps). LIBERO-90 is out of distribution.
- Wiring check: 3/3 on libero_spatial task 0 (in distribution).
- Task 49: **0/5** in the screen (init states 0–4) and **0/20** in the confirmation run (init states 0–19, seeds 1000–1019).
  Results: `outputs/baseline/libero_90_49_n5.json`, `outputs/baseline/libero_90_49_n50_partial.json`.
- Screen over all 90 LIBERO-90 tasks (5 episodes each): `outputs/baseline/ranking_n5.json`. SmolVLA scored 0% on most tasks.

## Why this task

- 0% over 25 episodes, well under the 20% bar.
- Single rigid object (can), top-down grasp, drop into a large basket: easy to script from ground-truth poses.
- libero_object has a near-identical task in a different scene, which SmolVLA was trained on. Failing here shows it doesn't transfer to a new scene.

## Open items

- The plan asks for ≥ 50 baseline episodes. The confirmation run was stopped at 20/50 to save battery.
  To finish it: `python scripts/phase1_baseline.py --tasks libero_90:49 --n-episodes 50`. Phase 5 runs the 50-episode baseline anyway.
- Other strong candidates if needed later: #52 (milk → basket), #09 (black bowl → plate). Both 0/5.
