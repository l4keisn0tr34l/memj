# Follow-up proposal (nothing starts until approved)

Costs below are **measured** on this PC (RTX 3060 Ti 8 GB) unless marked as an estimate. The long-history numbers come from `scripts/bench_long_history.py`: synthetic data, the unchanged training recipe, each job running alone on the GPU. Run times with 3 jobs sharing the GPU come from the 66 finished runs.

## 1. B-content: is B more than a position lookup?
- **Change:** B's learned query and keys no longer receive pose. The predictor still gets pose, both for the window tokens and for the retrieved memory tokens. Everything else stays as in B.
- **Runs:** decoder, revisit + control, 3 seeds = 6 runs.
- **Cost:** about 105 min per run with 3 sharing the GPU (measured for B), so **~3.5 h** for the 6 runs. VRAM is the same as B (1.9 GB per run). No new data.
- **What it answers:** if B-content stays near B (61% free-running memory), retrieval works from content. If it drops toward E (40%), B was mostly looking up position.

## 2. F-real: does F fail because generated latents pollute its memory?
Two options:
- **(a) Evaluation-only, ~10 min, recommended first.** Re-evaluate the 6 existing F checkpoints, with similarity search restricted to real prefix latents. F has no learned scorer, so this is a clean test of the pollution explanation on the very same models. The only code change is an evaluation flag.
- **(b) Retrain F-real:** generated latents are excluded from F's candidates during training rollouts as well. Revisit + control, 3 seeds = 6 runs, about 95 min each with 3 sharing, so **~3.2 h**.

## 3. Long history: A, B, C, D with a 1000-step prefix (episode 1100 steps; test segment still 100 steps)

Measured, each job alone on the GPU, batch 32 episodes × 1100 steps:

| variant | s / training step | peak training VRAM (model + activations) | free-running eval, 500 episodes |
|---|---|---|---|
| A window | 0.17 | 2.5 GB | ~1.1 min |
| B learned retrieval | 0.24 | 3.3 GB | ~1.6 min |
| C full history | 0.27 | **4.8 GB** | ~1.1 min |
| D oracle retrieval | 0.21 | 2.6 GB | ~1.3 min |

- **Data on the GPU:** as the code stands, the whole training set sits on the GPU. At 1100 steps that adds ~1 GB per run (estimate from array sizes), so C needs ~5.8 GB. Everything fits when run one at a time. Two at a time does **not** fit when C is involved, and is tight for the others.
- **Time, one run at a time:** A 43 min, B 61, C 68, D 51 per run (15k steps, +~10% for validation), so **~12 h for 4 variants × 3 seeds** (revisit only). Control too would add another ~12 h.
- **Faster option:** keep the training data in CPU memory and copy each batch to the GPU. This changes speed only. It would allow 2 runs at a time (not C with B) and bring the total to ~9–10 h.
- **Data generation:** ~15 min. Disk ~0.1 GB.

**Decisions needed for this setting (they change what is measured):**
1. **Map size.**
   - **(a) Same 19×19 map.** By ~200 steps most of it has been seen, so a 1000-step prefix mainly adds many revisits of the same cells. This tests "more history to search", but memory-resolvable cells will be seen many times.
   - **(b) Larger map, e.g. 41×41.** Exploration takes longer and memory spans more of the history, so it tests long-range recall. This needs a larger pose embedding and a regenerated policy schedule.
   - I recommend (b) if the question is "does selection beat full attention when histories are long *and* the needed step is far back"; (a) is the smaller change.
2. **Memory age buckets.** B/D/E tag each retrieved latent with a log-scale age bucket. With the current 16 buckets, every age above ~214 steps shares one bucket. Options:
   - (a) keep it, the unchanged design;
   - (b) extend to 24 buckets, which covers ~860 steps (a tiny parameter increase).
   - I recommend (b) for a 1000-step prefix.
3. **Settings:** revisit only (recommended, ~12 h), or revisit + control (~24 h).

## 4. Memory Maze (standard benchmark; details in `MEMORY_MAZE_PLAN.md`)
- Still needs: the disk space (C: now has 38 GB free; a 5k-trajectory subset + the eval set + working space needs ~30 GB, which fits but leaves little headroom), and your three decisions in that file (position input, training budget, data size).
- Estimate: ~1 day of code + tests; ~1.5–2 days of training on this PC.
- The training timing can only be measured once the image encoder exists, so it comes as the first step after approval.

## Suggested order
1. F-real (a): ~10 min, no training.
2. B-content: ~3.5 h.
3. Long history: ~12 h after the map and age decisions.
4. Memory Maze: in parallel with the coding, the download starts once disk is free.

Everything except Memory Maze fits in about one day of GPU time.
