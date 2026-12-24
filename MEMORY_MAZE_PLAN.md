# Memory Maze follow-up: plan (DRAFT, nothing starts until approved)

## Benchmark: Memory Maze offline probing (Pasukonis, Lillicrap, Hafner, ICLR 2023, arXiv 2210.13383)
- **Data:** 64×64 RGB first-person views and 6 actions (noop, forward, left, right, forward-left, forward-right). Each trajectory is 1000 steps (1001 frames), produced by a scripted planner with action noise that creates spatial loops. The 9×9 set has 29k training and 1k evaluation trajectories, one `.npz` per trajectory (`image`, `action`, `maze_layout`, `agent_pos`, `agent_dir`, `targets_pos`, `targets_vec`, ...). Download is from Google Drive, about 100 GB per dataset, roughly 3.3 MB per trajectory.
- **Standard protocol:**
  1. Train the sequence model on images and actions, without probe gradients.
  2. Freeze it and train a probe: a 4-hidden-layer MLP (1024 units, LayerNorm with eps 1e-3, ELU), using Adam at learning rate 3e-4 (eps 1e-5). The probe input is the model's 1-D state plus `agent_pos` and `agent_dir`.
     - **Walls:** binary cross-entropy on the 9×9 `maze_layout`, scored as % accuracy over tiles.
     - **Objects:** MSE on agent-centric `targets_vec`, averaged over objects.
  3. Score the mean over **steps 500–1000** of each of the 1k evaluation trajectories. The model infers over the whole trajectory using real observations.
- **Published numbers** (Table 4; 9×9 walls % ↑ / 9×9 objects MSE ↓ / 15×15 walls / 15×15 objects):

| method | 9×9 walls | 9×9 objects | 15×15 walls | 15×15 objects |
|---|---|---|---|---|
| constant | 80.8 | 23.9 | 78.3 | 64.8 |
| VAE (no memory) | 84.1±0.3 | 17.2±0.2 | 78.7±0.1 | 56.2±0.1 |
| RSSM | 89.0±0.3 | 8.3±0.3 | 80.0±0.1 | 39.5±0.3 |
| VAE+GRU (TBTT) | 90.0±0.1 | 7.8±0.2 | 80.2±0.1 | 34.9±0.1 |
| RSSM (TBTT) | 94.0±0.5 | 6.2±0.3 | 80.5±0.2 | 33.8±0.1 |
| supervised oracle | 99.7±0.1 | 0.3±0.1 | 88.5±0.1 | 9.2±0.8 |

  Published models were trained for **1M gradient steps** (batch 32 × sequence length 48), with 3 seeds.
- **Not stated in the paper:** probe batch size, probe training steps, and the unit of the objects MSE. I'll check the authors' code (github.com/jurgisp/memory-maze, pydreamer) before implementing.

## Proposed study (9×9 first; 15×15 only if 9×9 is informative)
- **Variants:** A window, B learned retrieval, C full history, D oracle retrieval, and G recurrent, which is the closest to the published VAE+GRU. I'd also include E random retrieval (cheap, and it calibrates B). 3 seeds each.
- **Two scores per run:**
  1. **Standard probe score** (walls %, objects MSE over steps 500–1000), comparable to the table above.
  2. **Our split.** A 2-D ray-caster over `maze_layout`, using the camera field of view from the memory-maze code, labels each wall tile at each step as in-window, memory-resolvable or never seen. That gives probe accuracy by category, plus free-running image-prediction accuracy (per-pixel or per-tile) against horizon.
- **Oracle D:** past steps whose view rays covered the memory-resolvable tiles of the next view.

## Decisions needed (user)
1. **Position input.** Published models get images and actions only. For a fair comparison, our models must not get position either, so B and D must work from content alone (this is also the B-content question). Options: (a) no position for any model, the comparable setting (recommended as the main result); (b) with position, as in the grid world; (c) both, which doubles the runs.
2. **Training budget.** 1M steps per run isn't feasible here (5–6 variants × 3 seeds). With a matched but smaller budget (for example 50k steps), our absolute numbers aren't directly comparable to the table. I'd rerun the constant and no-memory (VAE-like) baselines under our budget, so there's an anchor at the same budget.
3. **Training data size:** all 29k trajectories (~96 GB) or a subset (5k, ~17 GB). The evaluation set (1k, ~3.3 GB) is always the standard one.

## Disk
- Evaluation set 3.3 GB; training set 17 GB (5k) or 96 GB (29k); working space ~10 GB.
- Preprocessed copies go on the WSL disk, which lives on C:. Reading training data from /mnt/d or /mnt/e during training is too slow.

## Timeline (low confidence until the timing test)
- **Timing test:** about 1 h, on locally generated episodes. Rendering works in WSL via EGL at ~37 ms/env step, so it doesn't need the download. Done on the GPU after Stage 4 ends (~20:00 IST Dec 24).
- **Code + tests:** ~1 day. Loader, image encoder/decoder, ray-cast labels, probe protocol, a reproduction check of the constant baseline (80.8 / 23.9).
- **Training:** ~1.5–2 days on this PC, or ~½ day on Arsh's cluster.

## Environment status (prepared 2026-12-23)
- `.venv_mm`: memory-maze 1.0.3, dm_control 1.0.54, mujoco 4.2.0, labmaze 1.0.6, gym 0.26.2. It is separate from `.venv` so the running jobs are untouched. MUJOCO_GL=egl rendering works.
- Training will use the main `.venv` (torch) on preprocessed arrays.

---
## DECISIONS (user, 2026-12-24) — these override the draft above where they differ

Round 1
1. Start download + code now; training waits until the long-history grid run finishes. Running jobs untouched.
2. Official offline dataset, 9x9, 5k-train subset + standard 1k eval set. 15x15 only if 9x9 is informative.
3. Position input: none for every variant (default; final after B-content results). No separate B-content variant.
   If B without position collapses on the grid, tell the user before Memory Maze training starts.
4. Variants A, B, C, D, E, G, decoder architecture, 3 seeds, same steps (~50k) for all. Rerun constant and
   no-memory baselines at the same budget. Report convergence curves.
5. Evaluation (a): paper probing protocol on filtered states. (b) free-run with true actions; probes on predicted
   states; walls accuracy by category via ray-caster; image MSE secondary. Oracle D = past steps whose rays
   covered the target tiles, past only. Unit-test ray-caster and leakage.
6. Image encoder: propose (size, params, VRAM) before training; same for all variants; trainable.
7. JEPA/JEDI: no 32 h grid rerun. Plan JEPA/JEDI for Memory Maze later, with the rerun-proposal fixes.
8. Final plan with timing measured on a short test before full training.

Round 2
1. Split: five 100-step free-runs starting at t0 = 500, 600, 700, 800, 900, each conditioned on all real frames
   before t0. Report by horizon bin within each. Plan 15x15 for the never-seen question; flag its download/disk.
2. Free-run categories, relative to real data before t0: seen in real data (age buckets since last real
   sighting) vs never seen. In-window vs memory only for filtered evaluation. Report notes age >= horizon in free-run.
3. MAIN METRIC = what the model predicts. View probe trained on frozen latents of REAL frames (training split
   only): for each tile the ray-caster marks visible at that step, wall vs free; plus object presence/position in
   view. Applied to each variant's PREDICTED frames. Accuracy on visible tiles by category. Same probe
   architecture and training budget for all variants.
4. Paper map probe (walls on maze_layout, objects MSE): comparability only. Both probes get
   state + agent_pos + agent_dir. "State" defined identically for every variant (definition to be sent to user).
   Report notes the map probe favours running-map models (RSSM/GRU/full history) over on-demand retrieval.
5. Ray-caster: report precision excluding the agent's own tile; exclude that tile from "visible" everywhere
   (categories and oracle D).
6. Unit test for action alignment (action[t] -> image[t], action[0] empty).
7. Send encoder design, W, k, sequence length, batch size when ready.

## Verified facts (2026-12-24)
- Drive folder: memory-maze-9x9/{eval.zip, train-part0..9.zip}; same for 15x15. eval.zip 9x9 = 3.48 GB
  (1000 npz); each train part ~10 GB (~2.9k trajectories). Per trajectory npz ~3.4 MB compressed, 12.3 MB raw.
- maze_layout: 1 = free, 0 = wall, indexed [y, x]; agent_pos = (x, y) in tile units, tile = floor; agent_dir unit vector.
- Camera 'walker/egocentric' fovy 80 deg, 64x64; camera pose == agent_pos/agent_dir (checked in physics).
- action[t] (one-hot) is the action that produced image[t]; action[0] = zeros. 1001 frames, 1000 actions.
- Coverage (100 eval eps, ray-cast): seen by step 100/200/500 = 85/94/97.4% of tiles; 97.7% ever visible.
- Probe details not in the paper: probe batch size, probe steps, MSE unit. pydreamer: probe trained jointly on
  detached features at 32x48; objects MSE = per-object squared Euclidean distance (grid units^2), mean over objects.

## Ray-caster (done, 2026-12-24) — pilot_mm/raycast.py, tests/test_mm_raycast.py (8 tests)
- 2-D DDA over maze_layout, 161 rays over the 80 deg FOV. Own tile excluded (user). Free tiles need the ray to leave
  them beyond the floor cutoff (camera 0.45 tiles high, pitched 5.71 deg down -> floor visible from 0.44/cos(bearing)).
  A tile needs >= 3 rays (~1 pixel at 64x64) [my choice; with 1 ray: recall 0.996, precision 0.856].
- Validated against MuJoCo depth renders (400 frames, own tile excluded): recall 0.987, precision 0.904
  (logs/mm_raycast_validation.log). Camera pose == agent_pos/agent_dir exactly.
- Objects: index 0/1/2 = red/green/blue in every episode checked; targets_pos static within an episode.

## Design proposal (PENDING APPROVAL, sent 2026-12-24)
See the message to the user; recorded here once approved.

Round 3 (2026-12-24)
1. z-hat gap: option 3, latent-matching loss ||head(h_t) - sg(z_{t+1})||^2 next to the image loss; LayerNorm without
   affine on z and on the head output; weight chosen by a short sweep on A (~3 values), judged on validation free-run
   accuracy, then fixed for all variants. A seed 0 to 5k, measure the gap like the grid diagnostic, send before
   other runs; A seed 0 resumes.
2. Grid: long-history unchanged; gap added to grid discussion with flags; propose (not start) A, B, D x 3 rerun with
   option 3 (GRID_LATENT_MATCH_PROPOSAL.md).
3. 4.3 choices all approved; subset rule only as a fallback from the full 29k.
4. B-content results to be sent with a note on how they interact with the z-hat gap.

## Sweep proposal for the latent-matching weight (PENDING APPROVAL)
- lambda in {0.01, 0.1, 1} (image MSE on [0,1] pixels is ~0.01; latent MSE on LayerNorm-ed vectors starts ~2).
- Each sweep run = A seed 0 on the full 50k-step schedule; all three stop at 5k for the gap check (sent to user),
  continue to 10k, selection at 10k; the winner resumes to 50k.
- Selection metric: judge accuracy on ray-cast-visible tiles of predicted frames, free-run horizons 1-100 from
  t0 = 500..900, on 500 validation trajectories (last 500 of the 29k by sorted name, excluded from world-model
  and judge training).

Round 4 (2026-12-24)
1. B-content report when all 6 runs finish: Bc vs B, A, D, E; FR and TF accuracy by category; precision vs oracle;
   real-vs-generated share; interpret against E (does Bc beat random?).
2. HOLD the pose decision and the Memory Maze sweep until then. Intended plan if seeds 1-2 confirm seed 0: Memory
   Maze main runs WITH agent_pos and agent_dir as input to every variant (as on the grid), plus one extra variant,
   B without pose in its retrieval query and keys (3 seeds). Added cost to be given.
3. Sweep approved as designed, with the confirmed pose setting, plus: log z variance across frames (mean
   per-dimension std over a batch) and the image loss throughout; reject any lambda whose z variance collapses or
   whose validation image loss is clearly worse than the lowest-lambda run; report both with judge accuracy.
   The judge excludes the 500 validation trajectories.
4. Grid rerun proposal: A, B, D + B without pose, 3 seeds each, latent-matching loss. After Memory Maze unless moved
   to another GPU.

Round 5 (2026-12-24): sweep rules, revised
1. Sweep = 4 runs of A seed 0, lambda in {0, 0.01, 0.1, 1}; lambda = 0 = z-hat appended, no latent loss.
   Gap check at 5k for all four.
2. Collapse checks relative to lambda = 0 at the same step: reject if the mean per-dimension std of z across frames
   is below half of lambda = 0's, or if the effective rank of z over a batch (exp of the entropy of normalised
   singular values) is below half of lambda = 0's. Both logged throughout.
3. Image sanity filter: reject if validation image MSE at 10k is > 5% above lambda = 0's. Selection is by judge
   accuracy (free-run, validation).
4. Tie-break: if the top two lambdas are within 1 pp of judge free-run accuracy, choose the smaller.
5. REPORT notes that lambda is tuned on A only and applied to all variants.
6. B-content report adds: entropy of B-without-pose's retrieval scores; whether its free-run gain over A disappears
   against E restricted to real items only (E-real, as F-real).
My choice (to confirm): all four sweep runs use the same LayerNorm (no affine) on z and the head output, so only
lambda differs; lambda = 0 is therefore "no latent loss", not the grid's exact architecture (which had no LayerNorm).

Round 6 (2026-12-24)
1. Sweep: all four runs share LayerNorm (no learnable scale/shift) on z and z-hat; only lambda differs. In the report,
   lambda = 0 is labelled "LayerNorm, no latent loss", not the grid design.
2. If any B-content run crashes or slows sharply while E-real runs: tell the user; resume, don't restart.
   (Checked: E-real finished for all 6 E runs; B-content seeds 1 unaffected, 0.27-0.34 s/step.)
3. Proposal (not started): grid diagnostic "B-nopose-supervised" (GRID_BC_SUPERVISED_PROPOSAL.md).

## Pose decision (user, 25 Dec 2026, after B-content)
- agent_pos and agent_dir are input to every variant (main runs), plus the variant "B without pose in the retrieval
  query and keys", 3 seeds.
- Note in the report: published Memory Maze models get no pose, so absolute numbers aren't directly comparable.
- Extra variants planned after the grid retrieval fixes: B-best and the single best fix, both without pose, 3 seeds
  each (only if they qualify under the E-real criterion).
- Data fallback if Drive keeps blocking: use the 11,600 extracted trajectories, the same 50k steps and the same 500
  validation trajectories; never change the training set mid-run.
