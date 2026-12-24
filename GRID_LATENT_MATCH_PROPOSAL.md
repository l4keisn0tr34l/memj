# Proposal (not started): grid rerun of A, B, D and B without pose, with a latent-matching loss

## Why

In the decoder version, a prediction z-hat = head(h_t) is appended to the history as it is. Nothing trains it to match the encoder's latent of the same frame.

On the final checkpoints the two are nearly as far apart as two unrelated frames:
- cosine similarity 0.46–0.49 (G 0.29);
- the decoder reads real latents at only 57–60% cell accuracy.

So free-running histories mix two latent spaces (REPORT.md 1.7, 2.6 e, 4.4). The rerun checks which grid conclusions survive once that mixing is removed:
- A's free-running collapse below the trivial baselines;
- B's novel-cell advantage;
- B matching D.

## What changes (identical for A, B, D and B without pose; everything else as in Part 1)

Variants: A, B, D, and B without pose in its retrieval query and keys (the B-content variant; pose still enters the window and memory tokens), 3 seeds each (user, 2026-12-24).

- **Loss:** cross-entropy on the decoded next observation (unchanged), plus λ · ||head(h_t) − sg(z_{t+1})||², averaged over latent dimensions.
  - It applies to the teacher-forced targets and to the 4-step rollout targets.
  - sg = stop-gradient: z_{t+1} is the encoder's latent of the real next frame.
- **Normalisation:** LayerNorm without learnable scale or shift on the encoder output z and on the head output z-hat.
- **Unchanged:** 15k steps, seeds 0, 1 and 2, the same data, W, k and pose input, the same evaluation (revisit setting; control on request).

## Choosing λ (same rule as Memory Maze)

- Variant A, seed 0, with λ ∈ {0.1, 1, 10}.
  - The cross-entropy per cell is about 0.2–0.6 late in training.
  - The latent loss on LayerNorm-ed vectors starts near 2.
  - So these values span weaker than, about equal to, and stronger than the image loss.
- Each sweep run uses the full 15k-step schedule, stopped at 5k steps.
- Selection: free-running accuracy on all in-map cells, horizons 1–100, on the validation split.
- λ is then fixed for all four variants. The winning run is A seed 0 and resumes to 15k; it is not retrained.
- The z-hat/z gap is measured again on the final checkpoints (pilot/diag_zhat.py), so the fix is verified, not assumed.

## Cost

Measured from Part 1 and B-content, with 3 runs sharing the GPU (wall clock per run): A 79 min, B 104 min, D 89 min, B without pose about the same as B, plus about 10 min of evaluation each.

| Step | Runs | Wall clock |
|---|---|---|
| λ sweep | 3 A runs to 5k, in parallel | ~0.6 h |
| Reruns | 11 new runs + 1 resume (A seed 0 to 15k), 3 at a time, in 4 batches | ~7.5 h |
| Total | | ~8–8.5 h of GPU time |

Disk: about 0.7 GB.

## When

After Memory Maze (user, 2026-12-24), unless the user moves it to another GPU.
