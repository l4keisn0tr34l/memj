# Stage 0 handoff (laptop → PC), 2026-12-21

Read together with `claude_code_prompt_retrieval_pilot.md`.

## Decision so far
- Laptop (RTX 3050 Laptop 4 GB, Ubuntu 24.04, Python 3.12.3) was rejected: `/` had only 1.6 GB free.
- User chose option (c): **run the pilot on the PC (8 GB GPU)**.
- Stage 0 must be redone on the PC (OS, GPU, driver, disk, RAM, estimates). "go" has NOT been given yet.

## Design defaults proposed in Stage 0 (not yet objected to; confirm with user alongside "go")
1. **Free-running latents:** predictor outputs a predicted next latent; decoder maps it to
   next-observation logits; loss is cross-entropy only. In rollouts the predicted latent is
   fed back directly (no decode → re-encode).
2. **Cell categories:** each cell of the next egocentric view is mapped to world coordinates
   and labelled from the true trajectory: in-window (seen in last W steps),
   memory-resolvable (seen only before t−W), novel (never seen).
3. **Oracle (D):** greedy pick of k past steps from outside the window that cover the most
   memory-resolvable target cells; most recent step wins ties. In the test segment some
   picked steps hold generated latents; log this.
4. **Control setting:** same map/view/models, but any cell (walls included, except the
   agent's own cell) is re-randomised once it has been out of view for W steps, so memory
   beyond the window is useless while inputs stay identical. (Alternative: full observability,
   which changes the input shape.)

## Laptop estimates (re-measure on PC)
- torch CUDA build: ~5–7 GB installed; recommend ≥15 GB free on the working drive.
- Data: 0.2–0.5 GB; checkpoints/logs for 42 runs: 1–2.5 GB.
- Peak VRAM expected 1–2 GB (C and B highest).
- Stage 4 on a 3050 Laptop was estimated at 15–35 h (low confidence); the PC GPU should be faster.
