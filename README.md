# EnsembleSmolVLA

A robot policy made of a router, small task-specific experts, and SmolVLA as a fallback, tested in the LIBERO simulator.

At the start of each episode, the router compares the instruction and first camera frame to each expert's stored examples. If one matches, that 5M-parameter expert runs; otherwise SmolVLA does. New tasks are added by dropping in a new expert folder, with no retraining.

## What it demonstrates

On a task SmolVLA fails at (LIBERO-90 #49, "pick up the tomato sauce and put it in the basket"), the routed system succeeds:

| Policy | Success (50 episodes) |
|---|---|
| SmolVLA | 0% |
| Routed system | **62%** |

The expert was trained on a laptop (Apple M4 Max) in under 30 minutes from 200 scripted demos, and runs about 4× faster per step than SmolVLA.
