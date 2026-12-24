# Proposal (not started): grid diagnostic "B-nopose-supervised"

> **Status (25 Dec):** approved with changes, see REPORT.md section 3.4.
> - Positives = the covering set, weighted.
> - Design = current-latent MLP query and MLP keys, chosen from the frozen study.
> - 3 seeds, starting right after B-content. The text below is the original proposal.

This is a diagnostic only, never a method.

## Question

B without pose retrieves at random level: precision against the oracle's set 2.4% (E 3.5%), with nearly flat scores (normalised entropy 0.84). Either:
- the latents lack the information needed to find the right past views without pose, or
- the information is there and the end-to-end learning signal is too weak to find it.

Giving the scorer direct supervision separates the two:
- high precision with supervision → the information is in the latents, and the learning signal is the problem;
- low precision even with supervision → the latents lack it.

## What changes (grid, decoder version, revisit setting)

The model is identical to B without pose (variant Bc: no pose in the retrieval query and keys; pose still enters the window and memory tokens), with one extra loss.

- **Ranking loss:** at each teacher-forced target t+1 whose oracle set S (D's set) is non-empty, over all valid candidates j ≤ t − W:
  - L_rank = −log Σ_{j∈S} softmax(scores)_j,
  - i.e. cross-entropy that puts all probability mass on D's set, using the same scores B uses to select.
  - Added to the usual loss with weight 1. That weight is my choice; please confirm.
- **Gradient path:** only into the scorer's two projections (qnet, knet). Their inputs are detached for this loss.
  - So the encoder, the latents and the rest of the predictor are trained only by the usual loss, exactly as in B without pose.
  - This keeps the question about the latents, not about latents reshaped for retrieval.
- **Everything else unchanged:** data, 15k steps, seeds, recipe, evaluation, k, W. Rollouts and free-running use the learned scorer as usual; D's set is never used at evaluation.

## Report

Against B without pose, B (pose) and D:
- retrieval precision against the oracle's set, and useful-retrieval rate;
- score entropy (pilot/diag_scores.py);
- share of real items retrieved;
- free-running and teacher-forced accuracy on memory, novel and in-window cells, by horizon bin.

## Cost

- Code: about 1–1.5 h of CPU work (new variant, loss, unit tests: gradient reaches only qnet/knet, D's set is not used at evaluation). It can be done before the GPU slot, so no GPU idles.
- Training, measured from B without pose (91 min with 2 runs sharing the GPU), plus about 10 min of evaluation per run:
  - 1 seed, alone on the GPU: about 1 h.
  - 3 seeds, in parallel: about 1.75–2 h.
- Disk: about 0.2 GB.

### Cheaper add-on (optional, evaluation only, about 10 min per checkpoint)

Train only qnet/knet with the ranking loss on the frozen final B-without-pose checkpoints, then measure precision. It answers the latents question on exactly the latents of the existing runs. It is no substitute for the run above, where the retrieved items also feed the predictor during training.

## Schedule (nothing reordered until the user chooses)

Current timeline (estimates, IST):
- B-content finishes about 02:15 Dec 25.
- Long history takes about 12 h, to about 14:30 Dec 25.
- The Memory Maze timing test follows.

**(a) Before the long-history run**, right after B-content:
- Long history and everything after it shift by about 1 h (1 seed) or 2 h (3 seeds).
- Results about 03:15–04:15 Dec 25.

**(b) After the long-history run**, before the Memory Maze timing test:
- Long-history results stay on schedule. The Memory Maze timing test and everything after it shift by the same 1–2 h.
- Results about 15:30–16:30 Dec 25.

Either way the total delay to Memory Maze is the same. (a) gives this answer about 12 h sooner; (b) gives the long-history results 1–2 h sooner. Neither can run in parallel with long history without contaminating its time and VRAM measurements.
