# Research handoff: selective retrieval of past latents for long-horizon world-model prediction

*Snapshot as of 26 Dec 2026, about 10:45 IST. Written by Claude (Opus 5.5) from the project files, the run outputs and the full conversation transcript, for an incoming research assistant (Gemini). All times are IST (UTC+5:30).*

Companion files in this folder:
- `RESEARCH_LEDGER.md`: every experiment, decision and verification status.
- `OPEN_QUESTIONS.md`: unresolved scientific and engineering questions.
- `NEXT_STEPS.md`: prioritised roadmap.
- `CODEBASE_MAP.md`: the repository explained.

The authoritative technical record is `REPORT.md` at the repository root (about 1,100 lines). It records every approved change, with the user's decision and the date. This handoff summarises it and adds context. Where they disagree, `REPORT.md` and the JSON result files win.

---

## 0. Read this first: how to read this document

### Evidence labels
Every claim carries one of these labels:

| label | meaning |
|---|---|
| **CONFIRMED** | Measured on 3 seeds (or evaluation-only on the same checkpoints). The numbers come from a named result file and appear in `REPORT.md`. "Confirmed" means the measurement is reproducible, not that the interpretation is correct. |
| **SINGLE-SEED** | Measured on one seed only. No seed spread is available. |
| **NEW, UNREVIEWED** | Computed from result files while this handoff was written. The user has not seen or discussed it yet. |
| **HYPOTHESIS** | An explanation that was proposed but not tested. |
| **PROPOSED / NOT RUN** | A plan that exists on paper only. |
| **ABANDONED** | Considered and explicitly closed. Do not treat it as a current objective. |
| **NOT DISCUSSED** | A topic the handoff request asked about that never came up in this project. Nothing is claimed about it. |

### Precision
`REPORT.md` gives numbers at 0.1 precision, as mean ± std over seeds. Full-precision values are in the JSON files named next to each table.

### Who decided what
- **"The user"** is the project owner (the person transferring the project).
- **"Arsh"** is the user's senior. Arsh asked for a standard named benchmark, which led to Memory Maze, and owns a GPU cluster that has not been used.
- **"Claude"** is the previous assistant.
- Every design change was either approved by the user (recorded in `REPORT.md` as "Approved by the user") or listed as one of Claude's own choices awaiting approval.

---

## 1. Research overview and motivation

### 1.1 Domain
The domain is **learned world models**: neural networks that predict future observations (or latent states) of an environment from past observations and actions. The project concerns **long-horizon, free-running (open-loop) prediction in partially observable environments**.

### 1.2 The problem
In a partially observable environment, what you will see next often depends on something you saw long ago. For example, you return to a corridor you walked through 300 steps earlier. A world model that keeps only a short context window (W steps) cannot know what is there.

When the model runs **free** (it is given real observations for a prefix, then must consume its own predictions with only the true actions given), two different failure sources mix:

- **Forgetting.** The information needed for the next prediction has left the context window. *Retrieval should help here.*
- **Drift / compounding error.** Small prediction errors compound, so the model's inputs move off the training distribution. *Retrieval should not help much, and more history may make it worse.*

The original brief (`claude_code_prompt_retrieval_pilot.md`) cites "a 2026 analysis of autoregressive video diffusion" that found a trade-off between less forgetting and more error accumulation. **No citation was given and none was ever identified in this project (UNKNOWN).**

### 1.3 The research question (verbatim intent from the brief)
> Does letting a world model **retrieve and weight specific past latent states** improve **free-running, long-horizon prediction**?

The brief insists that the pilot must **separate predictions that memory can help from predictions it cannot**. Otherwise any result is uninterpretable. That is why every evaluation splits target cells or tiles by category:
- **in-window**: seen within the last W steps;
- **memory-resolvable**: seen before, but only outside the window;
- **novel**: never seen.

### 1.4 What the senior (Arsh) wanted
Based on the conversation record, this is limited to what can be stated with confidence:
- The brief says: "The goal is evidence, not a polished system. My senior will use the results to decide whether this direction is worth pursuing at larger scale."
- During the project Arsh asked for three things: a horizon-vs-accuracy table (sent), a dataset description (sent, `DATASET.md`), and "try on a standard named benchmark comparable to other methods". That third request led to Memory Maze.
- Arsh offered cluster GPUs (48/80 GB). They were queued for 3–4 days when first asked. The user later chose to run on the local PC and will ask Arsh again once Memory Maze seed-0 results are in.
- **Anything beyond this about Arsh's broader goals is UNKNOWN to Claude.** The handoff request mentions things "my senior originally wanted" in connection with JEDI, latent diffusion and language. None of these appear in the project record (see 1.6).

### 1.5 Mathematical framing used in the project
Notation:
- Observation `o_t`, action `a_t`, pose `p_t` (grid: row, col, heading; Memory Maze: agent_pos, agent_dir).
- Encoder `z_t = enc(o_t)`.
- History `H_{≤t}` = the sequence of latent tokens.

The predictor reads:
- a **window** of the last W = 16 tokens `x_s = E_z(z_s) + E_a(a_s) + E_p(p_s)`, for s in t−15..t;
- for retrieval variants, **k = 8 retrieved memory tokens** from candidate steps `j ≤ t − W`, each delivered as `m_j = mem_z(z_j) + E_p(p_j) + E_age(bucket(t − j))`, plus a learned null token.

The predictor outputs features `h_t`. A head gives `ẑ_{t+1} = head(h_t)`, and a decoder maps `ẑ_{t+1}` to the next observation.

**Training loss** (decoder architecture; identical for every variant):
- Teacher-forced next-step loss plus a 4-step rollout loss in which predictions are fed back.
- Grid: per-cell cross-entropy on the decoded 7×7 view.
- Memory Maze: pixel MSE on the decoded 64×64×3 frame.
- Optional latent matching (added later; see 4.6):
  `L = L_obs + λ · mean_d (LN(ẑ_{t+1}) − sg(LN(z_{t+1})))²`
  where LN is LayerNorm without learnable scale or shift, and sg is stop-gradient.

**Free-running evaluation:**
1. Encode the real prefix observations.
2. For each test step, append the model's own `ẑ` to the window and to memory, never re-encoding a decoded image.
3. Supply only the true actions and poses.
4. Log whether each retrieved item is real (prefix) or generated.

**Learned retrieval (B):**
- Score: `s_{t,j} = q(x_t) · key(mem_z(z_j) + E_p(p_j)) / √d_q`.
- Selection: hard top-k over the candidates.
- The selected items enter cross-attention with an additive log-weight bias `log softmax(s_{t,sel}) + log k`, so uniform scores give bias 0.
- Selection is not differentiable. The scorer learns only through this bias.

**Age bucket:** `floor(4 · log2(max(age, W) / W))`, clamped to [0, N_age − 1]. N_age = 16 on the 300-step grid and 25 on Memory Maze and the long-history grid.

**Gap closure:** `(X − A) / (D − A)` on free-run memory-cell accuracy. Later, for the pose-free variants: `(X − E_real) / (D − E_real)`.

**Seed spread (user's definition):** the standard deviation over seeds of the per-seed paired difference (X_s − Ref_s).

**Effective rank (collapse check):** `exp(−Σ p_i log p_i)`, where p_i are the normalised singular values of the centred batch of z.

### 1.6 How JEPA, JEDI, latent diffusion and Dreamer fit in (honest scope)

- **JEPA-style architecture: tested on the grid (Part 2 of `REPORT.md`).**
  - Predicts the latent of the next observation from an EMA target encoder (stop-gradient), with a VICReg-style variance–covariance regulariser.
  - The online encoder is trained. There is no pixel or cell decoder; a probe trained afterwards reads cells out of latents.
  - Run for A, B, D and E, 3 seeds, revisit setting only.
- **"JEDI-like": tested on the grid.**
  - **In this project "JEDI-like" means "a predictor with a diffusion head"** (the user's required wording). It is **not** a reimplementation of any published JEDI model.
  - The predictor's features condition a small MLP denoiser (1.6M parameters, x0-prediction, cosine 1000-step schedule, 50-step DDIM with η = 0), with a JEPA-style latent target.
  - 8 sampled futures per rollout at evaluation.
- **The published JEDI paper: NOT DISCUSSED.**
  - Its architecture, training and findings never came up in project files or conversation.
  - If the incoming assistant believes the project should relate to a specific JEDI paper, it must read that paper itself. No claim is made here about what that paper does.
- **Latent diffusion world models in general, EDM, and efficient diffusion inference: NOT DISCUSSED.** The only diffusion component is the small DDPM/DDIM-style head above.
- **Dreamer: only the DreamerV2 *encoder layout* is used** (Memory Maze image encoder: 4 conv layers, 4×4 stride 2, 32-64-128-256 channels).
  - The Memory Maze paper's baselines (RSSM, VAE+GRU) come from the Dreamer line and are quoted for context.
  - Rewards, termination, actor-critic imagination and planning were **never part of this project**. Everything is action-conditioned observation prediction from offline data.
- **"Understanding the Limits of Latent World Models": NOT DISCUSSED.** Never mentioned before the handoff request. No claim is made about its content.
- **Language guidance: NOT DISCUSSED.** No experiment, proposal or discussion involved language. It appears only as a speculative direction in `NEXT_STEPS.md`.

### 1.7 What the project tries to extend beyond existing approaches
The intended contribution is to test, in a controlled way, whether **learned selective retrieval of specific past latent states** helps where it should (forgetting), and not where it shouldn't (drift). It is compared against:
- window-only (A);
- full-history attention (C);
- compressed recurrent state (G, a GRU);
- random (E), similarity (F) and oracle (D) retrieval.

Each is measured per prediction category and per horizon. The project also checks two things:
- whether the retrieval works **from content alone, without pose**;
- whether it carries over to a **standard benchmark** (Memory Maze).

**Novelty has not been assessed.** No literature search on retrieval-augmented or memory-augmented world models was carried out in this project; see `OPEN_QUESTIONS.md`.

---

## 2. Scientific background and literature

### 2.1 What the project actually used, and what is verified

| source | how it was used | verification status |
|---|---|---|
| **Memory Maze** (Pasukonis, Lillicrap, Hafner, "Evaluating Long-Term Memory in 3D Mazes", ICLR 2023, arXiv 2210.13383) | Benchmark, offline dataset (9×9: 29k training / 1k evaluation trajectories of 1,000 steps, 64×64 RGB, 6 actions), probing protocol, published baselines | Paper details looked up and recorded in `MEMORY_MAZE_PLAN.md`; dataset facts verified on the data (REPORT 4.2) |
| **pydreamer** (the Memory Maze authors' code) | Probe details the paper leaves out: the probe is trained jointly on detached features; objects MSE = squared Euclidean distance per object in grid units², averaged over objects | Read from the code (REPORT 4.2) |
| **DreamerV2** | Encoder layout only | Architecture as used is in `pilot_mm/models.py` |
| **VICReg** (variance–covariance regularisation) | Collapse prevention in the JEPA-style and JEDI-like grid variants (variance weight 1.0, covariance 0.04) | Used as implemented in `pilot/models.py` and `pilot/train.py`; weights were Claude's choice and are recorded |
| **LeWM / PLDM** | Named by the user as the style for a *proposed* JEPA rerun: drop the EMA target, predict the stop-gradient online latent, keep VICReg | Style reference only; no paper content was read or verified in this project. What "LeWM" refers to precisely is UNKNOWN to Claude |
| **"2026 analysis of autoregressive video diffusion"** (cited in the brief) | Motivation for the forgetting vs drift split | Citation UNKNOWN |

Published Memory Maze 9×9 probe numbers, recorded in `MEMORY_MAZE_PLAN.md`:
- walls accuracy: constant 80.8; VAE 84.1; RSSM 89.0; VAE+GRU (TBTT) 90.0; RSSM (TBTT) 94.0; supervised oracle 99.7;
- objects MSE: constant 23.9 … oracle 0.3;
- training budget: 1M gradient steps, batch 32 × sequence length 48, 3 seeds.

This project trains for 50k steps and gives pose to every variant, so **our numbers are not comparable with these** (see `OPEN_QUESTIONS.md`).

### 2.2 Background from general knowledge, NOT discussed or verified in this project
The handoff request asked for these topics. The notes below are Claude's general knowledge, not project findings. They are kept short on purpose, and the incoming assistant should check the primary sources before relying on them.

- **JEPA (joint-embedding predictive architectures).**
  - Proposed by LeCun (2022 position paper). Instances: I-JEPA (images, 2023) and V-JEPA (video, 2024).
  - A predictor maps a context embedding to the embedding of a target, produced by an EMA target encoder, so prediction happens in representation space rather than pixel space. Collapse is avoided by the EMA/stop-gradient asymmetry or by explicit regularisers (VICReg-style).
  - Relevance here: the grid JEPA-style variant follows this recipe. One problem found: the **two latent spaces** (online vs target encoder, and predicted vs encoded) need care in free-running rollouts.
- **Dreamer (V1–V3).**
  - Model-based RL with a recurrent state-space model (RSSM: deterministic GRU state plus stochastic latent). Trained by reconstruction, reward and continue prediction, and a KL term.
  - The policy is learned by actor-critic in imagined latent rollouts.
  - Relevance: G (GRU) is the closest variant to this family's compressed-state memory. Memory Maze's RSSM baselines come from it. **The RL parts were never used here.**
- **Diffusion world models.**
  - Examples Claude knows of: DIAMOND (2024), which uses the EDM formulation (Karras et al. 2022) for pixel-space world modelling.
  - The general trade-off: better sample fidelity and multimodality at the cost of iterative sampling.
  - Relevance: the grid "JEDI-like" head is a tiny instance. It was the weakest architecture in the project (Part 2.2).
- **Teacher forcing vs free running; exposure bias.**
  - Models trained only on ground-truth histories see their own errors at test time (exposure bias). Known mitigations include scheduled sampling and multi-step rollout losses.
  - For video diffusion, newer methods include Diffusion Forcing (2024) and Self Forcing (2025). Claude's knowledge of these is general; they were not used.
  - Relevance: this project's training uses a 4-step rollout loss for every variant. Evaluation always reports teacher-forced and free-running numbers side by side, so drift and memory effects can be told apart.
- **"Understanding the Limits of Latent World Models", JEDI (the paper), language-guided world models: Claude has no project-grounded information about these.** Read them directly.

### 2.3 Technical connections, as established by the project's own results
1. **Retrieval interacts with drift through the latent space.** Free-running memory contains both real latents (prefix) and generated ẑ.
   - On the grid, without latent matching, ẑ is nearly as far from the real latent of the same frame as two unrelated frames are (cosine 0.46–0.49, one-step).
   - So retrieval quality during free-running depends on how well real and generated latents share a space. Pose bypasses the problem; content-only retrieval suffers from it.
   - See 4.4 and the ledger.
2. **Access to real past latents anchors rollouts against drift, even when chosen at random.**
   - Grid: E (random) recovers about half the A→D gap in free-running, but only +1.1 pp teacher-forced.
   - So part of the "memory" benefit in free-running is anti-drift anchoring, not recall. This blurs the clean forgetting vs drift separation the brief wanted.
3. **The training signal for a non-differentiable top-k scorer is weak.**
   - Without pose, the end-to-end gradient through the attention bias does not teach the scorer. Supervised ranking does.
   - So the representation contains the information; the learning signal is the bottleneck.

---

## 3. The research question and how it evolved

| phase | question | status |
|---|---|---|
| Brief (21 Dec) | Does learned retrieval (B) close the gap between window-only (A) and oracle retrieval (D) on memory-resolvable cells in free-running? Does it beat C, E, F, G? Is there a drift cost on novel cells? Is it harmless in a control setting where memory is useless? | Answered on the grid (CONFIRMED, with limitations) |
| Extension (21 Dec) | Does the same hold in JEPA-style and JEDI-like ("predictor with a diffusion head") architectures? | Answered: partly (closure about 0.8) |
| Follow-ups (23–25 Dec) | Is B just a position lookup (B-content)? Does similarity fail because of generated-latent pollution (F-real)? Can content-only retrieval be fixed (Bs, Bh, Bu)? Does mixing real and generated latents confound results (latent matching)? | Answered: yes, B depends on pose; F-real ≈ random; Bh is a partial fix; latent-matching rerun half done |
| Long history (planned) | Does selective retrieval beat full attention when histories are long (1,000-step prefix, 41×41 map)? | Data generated; **NOT RUN** (moved after Memory Maze) |
| Memory Maze (main deliverable since 25 Dec) | Does retrieval help on a standard 3D benchmark? Does content-only retrieval (Bc, Bh) beat random real memories (E-real)? | Running: A and B seed 0 done, D seed 0 training |

### Answers to the specific questions in the handoff request

- **Why do latent world models diverge during extended rollouts?** In this project, the evidence points to a combination:
  - (i) **Forgetting.** A's memory-cell accuracy collapses while D's does not. Retrieval of real latents prevents most of it. CONFIRMED on the grid.
  - (ii) **Distribution shift / drift** of the model's own predictions. Even D and B lose accuracy with horizon. The control setting collapses every variant below the majority baseline. CONFIRMED.
  - (iii) **A latent-space mismatch** between predicted and encoded latents (4.4). Flagged as a possible confound.
    - **NEW, UNREVIEWED:** the grid rerun with latent matching (λ = 0.1) leaves A's collapse essentially unchanged: free-run memory 19.0 ± 0.3% vs 18.1 ± 0.7% before.
    - This **weakens** the hypothesis that the mismatch caused A's collapse. It does not settle it, because the free-run cosine at λ = 0.1 is only about 0.53.
  - Representation quality was not isolated as a cause. The encoder is trained end to end and never frozen.
- **Could language guidance help?** NOT DISCUSSED. No evidence either way.
- **Can latent diffusion improve reliability without expensive inference?** NOT DISCUSSED as a question. The only data point: on the grid, the small diffusion head was the weakest architecture, its single samples were noisy, and averaging 8 samples recovered 9–12 pp. 50 DDIM steps × 8 samples cost 2.4–5.8 min of evaluation per run, against 0.3–0.6 min for JEPA-style.

---

## 4. Established technical understanding

### 4.1 Grid environment (`DATASET.md`, `pilot/env.py`)
- **World:** 19×19 map, about 22% random walls (largest connected component kept, ≥ 60% open). 6 floor colours in Voronoi patches plus 10% random cells, giving 7 cell types.
- **View:** egocentric 7×7 (agent bottom-centre, facing up; walls do not block view).
- **Actions:** forward, left, right, stay. The policy never attempts a blocked move, so pose follows from the actions alone (unit-tested).
- **Episodes:** 300 steps = 200-step exploration prefix (avoiding a reserved 10×10 region) + 100-step test segment (70% returns to landmarks unseen for ≥ 30 steps, 30% into the reserved region).
- **Splits:** 4,000 / 200 / 500 episodes (train / val / test) per setting, on separate maps.
- **Control setting:** any in-map cell out of view for 16 steps is redrawn from a fresh map, so memory beyond the window is useless while the input format is identical.
- **Test-segment shares (in-map):** in-window 89.5%, memory-resolvable 9.8% (200,823 cells), novel 0.75% (15,321 cells).

### 4.2 Grid models (`pilot/models.py`)
- **Sizes:** latent 128, width 192, 4 heads, RoPE.
- **Encoder:** 442,560 parameters, never frozen. Relative L2 weight change over training: decoder 2.24–2.58, JEPA 1.68–1.71, JEDI 1.58–1.59.
- **Decoder:** 441,927 parameters.
- **Predictors** (matched to within 5%; totals 3.35–3.46M):
  - A: 5-layer causal transformer over the window.
  - B, D, E, F: 4 self-attention layers + cross-attention to the k memory tokens.
  - C: full causal attention over the episode.
  - G: 3-layer GRU, hidden 360.
- **Retrieval modes:**
  - learned (B: query from the current token including pose; keys from memory latent + pose);
  - learned_content (Bc: query from z_t + a_t, keys from mem_z(z_j); no pose);
  - oracle (D: greedy cover of in-map memory cells of the target view, most recent wins ties, filled to 8 by view overlap);
  - random (E);
  - cosine (F).
- **Recipe:** 15,000 steps; batch 32 episodes × 32 teacher-forced targets + 4 rollout starts × 4 steps; AdamW lr 3e-4, betas (0.9, 0.95), weight decay 0.05, warm-up 1000, cosine to 10%, clip 1.0, bf16.
- **JEPA/JEDI additions:** LayerNorm (no affine) on the encoder output; EMA target with momentum 0.996 → 1.0 (cosine, so frozen at the end); VC weights 1.0 / 0.04.
  - JEDI denoiser: MLP, hidden 256, 3 adaLN blocks, 1.6M parameters, x0-prediction, cosine ᾱ over 1000 steps, 50-step DDIM (η = 0), 8 samples.
  - The JEDI rollout loss feeds back a one-shot clean-latent estimate at a random noise level (user-approved).
  - Probe: MLP trained 4000 steps, batch 2048, lr 1e-3, on frozen target-encoder latents. Reads real latents at 97–98%.

### 4.3 Retrieval fixes for the pose-free case (grid)
- **Bs (supervised diagnostic):** B without pose + a ranking loss (weight 1) on detached inputs that trains only the scorer.
  - Positives: the covering set (past steps j ≤ t−W showing ≥ 1 in-map memory cell of the target), weighted by the share of cells each shows; soft-target cross-entropy.
- **Bh (B-soft2hard):** for the first 20% of training the predictor attends to all valid candidates, with bias `log softmax(scores) + log(n_kept)` (uniform scores reduce to C-like attention).
  - The kept count then falls geometrically to 8 between 20% and 50%, then stays at hard top-8. Evaluation always uses hard top-8.
  - Function `bh_k` in `pilot/train.py`.
- **Bu (B-util), ABANDONED:** scorer trained by KL to `softmax(u/τ)`, where:
  - `u_j = CE(no memory) − CE(memory = {j})` over 16 candidates (top 8 + 8 random);
  - `τ = max(std(u), 0.002)`;
  - 2,000-step warm-up.

### 4.4 The z-hat gap (latent mismatch) on the grid (`results/diag_zhat.json`)
One-step teacher-forced, 100 test episodes, original checkpoints (no latent matching):
- cosine(ẑ, z) = 0.46–0.49 (G 0.29);
- L2(ẑ, z) / L2(different frames) = 0.84–0.93 (G 1.40);
- the decoder reads its own ẑ at 92–93% but real z at only 57–60% (G 45%).

Free-run cosine (validation, seed 0): A −0.04, B 0.15 (`results/diag_zhat_val_freerun.json`).

### 4.5 Memory Maze models (`pilot_mm/models.py`, `pilot_mm/train.py`)
- **Encoder:** DreamerV2-style CNN, 0.95M parameters, trainable, with LayerNorm (no affine) on the 256-d output.
- **Decoder:** 4 transposed convs to 64×64×3, 3.82M parameters. Pixel MSE on [0, 1] targets.
- **Predictors:** the grid classes, unchanged, with swapped parts:
  - token embedding for a 256-d latent, 6 actions, continuous pose (sin/cos features of agent_pos at 6 periods + agent_dir + its double angle, 28 features → MLP);
  - mem_z 256 → 192;
  - 25 age buckets.
- **Recipe:** batch 8 whole 1,001-frame trajectories; 128 teacher-forced targets + 16 four-step rollouts per trajectory; AdamW 3e-4, warm-up 1000, cosine, bf16; 50k steps; W 16, k 8.
- **Pose:** agent_pos and agent_dir are input to every variant. The extra variant Bc (B without pose in the scorer) and Bh (Bh schedule scaled: soft 20%, k = 8 from 50%) are included.
- **Bh memory fix:** the soft phase over about 1,000 candidates runs out of 8 GB, so an **exact** chunked backward is used (`loss_backward_exact`).
  - It produces the same loss and gradients (tested), with adaptive chunking: 4 chunks while needed, unchunked once k fits.

### 4.6 Latent matching (`pilot/latent_match.py`, shared)
`L += λ · mean (LN(head(h_t)) − sg(LN(z_{t+1})))²`, applied to teacher-forced and rollout targets.

- **Grid:** λ = 0.1 selected by a sweep on A seed 0 (λ ∈ {0, 0.1, 1, 10}). λ = 1 and λ = 10 failed the 5% image (CE) filter.
- **Memory Maze:** λ = 0 selected (sweep λ ∈ {0, 0.01, 0.1, 1}).
  - λ = 0.1 and λ = 1 failed the 5% image-MSE filter. λ = 0.01 was within 1 pp of λ = 0, so the smaller λ won.
  - Memory Maze λ = 0 **still has the LayerNorm on z and ẑ**, so it is not the original grid design.
  - At λ = 0 the judge-accuracy gap between frames decoded from ẑ and from real z was already only 2.0 pp. Free-run cosine is 0.181 (λ = 0.01 gave 0.397 at the same accuracy).

### 4.7 Memory Maze evaluation (`pilot_mm/evaluate.py`, `pilot_mm/judge.py`, `pilot_mm/raycast.py`)
- **Ray-caster:** 2-D DDA over maze_layout, 80° FOV, 161 rays.
  - Own tile excluded. A free tile counts only if its floor is in view (camera 0.45 tiles high, 5.71° pitch). At least 3 rays per tile.
  - Validated against MuJoCo depth renders (400 frames): recall 0.987, precision 0.904.
- **Judge (main metric):** one shared, frozen CNN.
  - Same conv layout as the encoder, then flatten + pose → MLP 2×512. 1.53M parameters.
  - Trained on clean real frames from the training split (no augmentation; Adam 3e-4; batch 256).
  - Predicts wall/free for each visible tile, plus object presence and position.
  - Applied to decoded predicted frames, with the true pose of that step.
  - Selected judge: the "plateau" judge (47k steps). Validation real-frame tile accuracy 91.0%; test real frames 91.0%.
- **Free-run protocol:** five 100-step free-runs from t0 = 500, 600, 700, 800, 900, each conditioned on all real frames before t0.
  - Accuracy by horizon bin (1–10, 11–25, 26–50, 51–100) and by age since the last real sighting (1–25, 26–100, 101–300, 301+).
  - Image MSE; cosine(ẑ, z).
  - One-step teacher-forced on frames 501–1000, split into in-window / memory / novel.
  - Seen-layout (299) and unseen-layout (701) test episodes reported separately.
  - E, Bc and Bh are also evaluated with memory restricted to real items (E-real, Bc-real, Bh-real).
- **Splits:**
  - Training: 11,100 trajectories (frozen manifest, sha256 737281bd06f1…).
  - Validation: the last 500 of the 11,600 extracted.
  - Test: the official 1,000-trajectory evaluation split.
  - Maze layouts repeat across the official splits: 295 of 982 distinct test layouts also occur in training.

---

## 5. Codebase and implementation status (summary; details in `CODEBASE_MAP.md`)
- **Location:** `attjep/` in the user's home directory on their PC (WSL2 Ubuntu 24.04, RTX 3060 Ti 8 GB, 16 CPUs, 15.9 GB RAM). Also in a private GitHub repository owned by the user.
- **Software:** Python 3.12.3, torch 2.11.0+cu128, numpy 2.5.5. No torch.compile.
- **Completed:**
  - grid environment, data, 7 variants × 3 architectures, training, evaluation, reports, diagnostics, retrieval fixes, latent-matching code;
  - Memory Maze loader, ray-caster, oracle, judge, model, training, evaluation, test-eval pipeline, queue.
  - Tests: `tests/` (89 grid tests passed on the final code) and `tests_mm/` (52 passing).
- **Not written yet (Memory Maze):** z-probe (secondary metric), the paper's map probe, the per-frame autoencoder and constant baselines, the judge-ceiling / blur-cost report.
- **Discrepancies between intent and code** (all disclosed in `REPORT.md`):
  - (a) C and G use incremental training rollouts. Mathematically identical; tested.
  - (b) The grid uses pose everywhere, while the brief's design had none. Approved, but it changes what B tests.
  - (c) The grid's D is not a true ceiling (about 21–30% of its free-run picks are generated latents).
  - (d) Memory Maze's λ = 0 includes LayerNorm.
  - (e) JEPA/JEDI design details chosen by Claude (VC weights, EMA schedule, x0-prediction, probe recipe, conditioning the denoiser on predictor features). The user OK'd most of them, and flagged the online vs target encoder issue, which was then checked (closure unchanged).

---

## 6. Experiments and results (headline numbers; complete record in `RESEARCH_LEDGER.md`)

### 6.1 Grid, decoder, revisit, free-running, memory-resolvable cells, horizons 1–100 (CONFIRMED, 3 seeds; `results/summary.md`)

| A | B | C | D | E | F | G | majority | copy-last |
|---|---|---|---|---|---|---|---|---|
| 18.1 ± 0.6 | **61.2 ± 0.3** | 61.2 ± 0.4 | 60.8 ± 0.4 | 40.4 ± 0.3 | 24.8 ± 0.4 | 25.2 ± 0.7 | 22.6 | 21.4 |

- B closes about 100% of the A→D gap (+43.1 vs +42.7 pp) and ties C (+0.06 ± 0.34 pp).
- In the control setting all variants score 15–17%.

### 6.2 Grid, pose-free retrieval (CONFIRMED, 3 seeds; `results/retrieval_nopose.md`, `results/bcontent.md`)

| Bc (B without pose) | Bs (supervised) | Bh (soft→hard) | Bu (utility) | E-real | E | B (pose) | D |
|---|---|---|---|---|---|---|---|
| 36.1 ± 1.0 | 45.6 ± 2.4 | **47.2 ± 1.7** | 37.3 ± 4.1 | 42.0 ± 0.5 | 40.4 ± 0.3 | 61.2 ± 0.3 | 60.8 ± 0.4 |

- Bh beats E-real in every seed (+6.3 / +6.7 / +2.5 pp; spread 1.9 pp), so it "helps" by the user's criterion.
- It closes 27% of the E-real→D gap.

### 6.3 Grid, other architectures (CONFIRMED, 3 seeds, unconverged)
B's closure of the A→D gap, free-running:
- decoder 1.01;
- JEPA-style 0.80 (B 58.3 ± 3.7 vs D 68.0 ± 0.5; large seed spread);
- JEDI-like 0.79 per sample (B 34.8 ± 1.6 vs D 39.7 ± 0.4).

### 6.4 Grid latent-matching rerun, λ = 0.1 (NEW, UNREVIEWED; A and B done, 3 seeds each; `runs_lm/*/result.json`)
Free-run, 1–100; values are mean ± std over seeds, with per-seed values in brackets.

| | memory | novel | in-window | teacher-forced memory |
|---|---|---|---|---|
| A, original | 18.1 ± 0.7 | 16.5 ± 0.4 | 23.9 ± 1.2 | 55.5 ± 0.1 |
| A, λ = 0.1 | 19.0 ± 0.3 (18.8/19.3/18.9) | 17.5 ± 0.5 | 24.7 ± 1.1 | 55.6 ± 0.1 |
| B, original | 61.2 ± 0.4 | 40.5 ± 0.8 | 60.2 ± 0.1 | 64.5 ± 0.1 |
| B, λ = 0.1 | 61.4 ± 0.6 (60.8/62.0/61.3) | 41.5 ± 1.6 | 61.2 ± 0.9 | 63.6 ± 0.5 |

(The std column is per-variant sample std computed for this handoff, which is why it differs slightly from REPORT's rounding.)

Reading, provisional:
- Removing most of the one-step latent mismatch barely changes either variant.
- A still collapses below the trivial baselines, and B's novel-cell advantage remains (+24 pp).
- The two conclusions flagged as "possibly confounded" in REPORT 1.7 look robust to this fix. Caveats:
  - the free-run cosine at λ = 0.1 was only 0.53 on validation;
  - the z-hat gap on these final checkpoints has not been measured;
  - Bh, Bc and D of the rerun have not run yet.

### 6.5 Memory Maze test set (SINGLE-SEED; `results/mm_test_table.md`, `results/mm_test/*.json`)
Judge accuracy on visible tiles, %.

| | A s0 | B s0 |
|---|---|---|
| free-run h1–10 / 11–25 / 26–50 / 51–100 | 85.6 / 78.8 / 77.2 / 76.9 | 87.4 / 82.7 / 80.2 / 79.0 |
| free-run h1–100 | 78.1 | **80.7** |
| seen-layout / unseen-layout | 78.6 / 78.0 | 81.0 / 80.5 |
| free-run cosine(ẑ, z) | 0.315 | 0.388 |
| one-step from ẑ (memory tiles) | 89.8 (79.6) | 90.0 (80.3) |
| one-step from real z; gap | 87.6; 2.2 | 87.5; 2.4 |
| image MSE | 0.0167 | 0.0155 |

- B − A = +2.6 pp free-run, one seed. **No trivial baselines yet** for this metric.
- Tiles seen 301+ steps ago score higher (A 84.4%) than tiles seen 101–300 steps ago (78.1%). Unexplained.

---

## 7. Key decisions and why (details in `RESEARCH_LEDGER.md`)
- **Pose as input everywhere** (grid, 21 Dec). Without pose, a retrieved egocentric view cannot be placed relative to the current one, so D ≈ A would have been uninterpretable.
  - This later turned out to make B mostly a position lookup.
  - Memory Maze kept pose for comparability with the grid and added the pose-free variants Bc and Bh.
- **In-map cells only** for categories and the oracle. 71% of "novel" cells were constant out-of-map walls.
- **15k steps, no resume to 30k** (user, time). Convergence is a stated limitation.
- **E-real as the bar for content-only retrieval** (user). Random *real* memories already give much of the anti-drift benefit.
- **λ chosen on variant A only**, then applied to all variants. Avoids tuning on a memory variant.
- **One shared, frozen pixel-space judge** for Memory Maze, rather than per-variant probes. Re-encoding through each variant's encoder would confound blur robustness.
- **Validation never uses the test split.** Grid: 200 val episodes. Memory Maze: 500 held-out training trajectories, also excluded from the judge.

---

## 8. What is running right now, and what happens automatically

Everything runs on the user's PC.

| what | state | automatic? |
|---|---|---|
| Memory Maze main queue (`pilot_mm.queue`, under `scripts/mm_chain2.sh`) | A s0 done, B s0 done, **D s0 training since 08:31 IST, 26 Dec**; then Bc, Bh, E, C, G (seed 0), then seeds 1–2 in the same order | Yes. Each run trains, then `pilot_mm.test_eval` writes `results/mm_test/<run>.json`. Bh seed 0 first measures its chunk table (`results/mm_bh_chunks.json`). |
| ETA, end of first pass (seed 0 of all 8) | about 21:00–22:00 IST, 27 Dec (Bh estimated at about 10.5 h) | |
| Grid latent-matching rerun (`pilot.runqueue --study lm_main`) | A and B done (3 seeds); Bh, Bc, D (3 seeds each) waiting. **Paused** by `logs/PAUSE_GRID` | Yes. It resumes when `mm_chain2.sh` removes PAUSE_GRID after the Memory Maze queue ends. |
| Memory Maze data download/extract (`scripts/mm_full_data.sh`) | **Failed** on part 7 extraction with "Cannot allocate memory" at 00:01 IST, 26 Dec; zip kept; 22,897 files on disk. **The previous assistant's watcher did not catch it.** | No. Current runs are unaffected (manifest frozen at 11,100 / 500). The approved full-29k plan is stalled. |
| Result tables, reports, git commit/push, messages to the user | | **No. Manual.** Run `scripts/mm_test_table.py`, then `scripts/refresh_reports.sh`, then commit. |

**Do not kill or restart the queues.**
- Training is resumable from checkpoints, and finished runs are skipped.
- A killed run redoes the work since its last checkpoint.
- The data pipeline competes with training for RAM. Ask the user before restarting it.

---

## 9. Rules the incoming assistant must follow (from the user; still in force)
1. **Never change the experimental design on your own to fit a constraint** (VRAM, disk, RAM, time, packages). Stop, say what does not fit and by how much, give 2–3 options with trade-offs, and wait. This covers freezing parts of the model, shrinking data, dropping variants or seeds, changing horizons, and lowering precision.
2. **The encoder must never be frozen.**
3. **Be honest:** null and negative results are valid. Don't tune one variant more than another. Don't hide failed runs.
4. **Proposals do not start until approved.** Conditional pre-approvals: verify the conditions, record them, then start.
5. **Record every approved change in `REPORT.md`.** List your own choices separately for approval. Claude's choices 1–9 in REPORT §4.5a are **still awaiting approval**.
6. **Don't assume facts about the machine** (disk, drives, GPU state): check them or ask.
7. **Keep every running job as it is.**
8. **Report times in IST only.**
9. **No delays:** chain stages automatically and resume rather than retrain.
10. **Memory Maze is the main deliverable.** Grid jobs yield the GPU.

---

## 10. Instructions for the incoming research assistant
- **Re-derive, don't inherit.** Every interpretation here (for example "B is mostly a position lookup" or "Bh is a partial fix") follows from specific numbers. Check them against the JSON files and decide for yourself whether the inference holds.
- **A working implementation is not a validated method.** The code passes leakage and equivalence tests. That says nothing about whether the scientific claims generalise: one grid environment, unconverged runs, three seeds.
- **Separate evidence from reasoning.** Items labelled HYPOTHESIS were never tested.
- **Don't repeat completed experiments without a reason.** All grid runs, follow-ups and diagnostics listed in the ledger are done, with checkpoints on disk. Most new questions can be answered evaluation-only from existing checkpoints.
- **Prefer novelty over cosmetic changes.**
  - The interesting open problem is content-only retrieval that survives free-running: Bh closes only 27% of the gap to D.
  - The second is whether selection beats full attention at long histories, which has never been tested.
  - Wider denoisers or new heads without a hypothesis are not progress.
- **Check novelty against the literature before claiming a contribution.** No prior-work search was done.
- **Preserve reproducibility:**
  - seeds are recorded in every result's `meta`;
  - the Memory Maze manifest hash is stored in every checkpoint;
  - batches come from per-step seeds, so resumed runs see identical data;
  - keep it that way.
