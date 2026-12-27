# Research Roadmap & Active Hypotheses

*Owner: Antigravity (research takeover from 26 Dec 2026). Living document updated as evidence arrives.*

> **Hard Rule (user, 26 Dec 2026):** No picker variant may use simulator labels (map, visibility, oracle picks) as a training signal for the main method. Answer-key (supervised) pickers (e.g. `Bs`) are allowed **only** as labelled diagnostics / upper bounds and must be reported as such. Simulator labels are used only for evaluation and for the oracle baseline (`D`).

---

## 1. Strategic Objective & Venue Path

- **Immediate milestone (for Arsh):** Clean, defensible, unconfounded **Memory Maze 9×9** preliminary results showing selective latent retrieval works on a standard 3D benchmark—with exact constant/prior baselines, class-balanced metrics, retrieval diagnostics (`frac_real`, `joint_cov`), and blur-free `ZProbe`—to unlock 48/80 GB cluster GPUs and finalize the target angle.
- **Core publishable scientific problem (ICLR Workshop → IROS / ICML):**
  > **Content-only selective latent retrieval (no pose in query/key) that survives free-running distribution shift**—and cleanly separating **anti-drift anchoring** (`E-real`) from **true content recall**.
- **Why this is the right contribution (literature check):**
  - Pose/coordinate-indexed external memory retrieval (`B`) is already well-covered by recent spatial-memory world models (e.g., *WorldMem*, *Learning-to-Retrieve / L2R*, *HLA-WM*, *McCast*, *Memory Forcing*). It is our **pipeline check and upper reference**, not our novelty claim.
  - Meanwhile, two genuinely under-solved scientific phenomena emerged directly from our controlled evidence:
    1. **Anti-drift anchoring vs. recall:** Random real memories (`E-real`) already recover ~50% of the `A → D` free-running gap on the grid (`42.0%` vs `A 18.1%`, `D 60.8%`) while gaining only `+1.1 pp` teacher-forced. Any claim about "memory retrieval helping long rollouts" must beat `E-real`, not just `A`.
    2. **Content-only selection fails under end-to-end top-k AND under imagined-query shift:** `Bc` falls *below* `E-real` (`36.1% < 42.0%`) even though the latents hold the information (`60.7%` supervised precision). `Bh` (soft→hard) beats `E-real` in all 3 seeds (`47.2%`), but closes only **27%** of `E-real → D`—and even oracle-supervised `Bs` drops `-20 pp` in joint coverage from teacher-forced (`84.9%`) to free-running (`64.9%`).

---

## 2. Mechanistic Hypotheses for Closing the Content-Only Gap (73% Remaining)

Every hypothesis below is grounded in verified diagnostic measurements and specifies its exact competing explanation and minimal falsifying ablation.

### H1 — Attention-Distilled Content Retrieval (Solving Flat Scores Without Oracles)
- **Observation (`results/retrieval_nopose.md`):** Even after `Bh`'s soft phase (0–20%), content scorer scores remain nearly flat (`entropy = 0.89`, `top-1 prob = 0.034`, vs `B`'s `0.264` and `0.496`).
- **Mechanism (discovered in `pilot/models.py:255`):** In `Bh`'s soft phase, the predictor's multi-layer cross-attention (`xattn`) attends to all `T` memory tokens `mtok = mem_z(z_j) + pose(p_j) + age`. Because `xattn` can route directly via `pose(p_j)` inside `mtok`, the task gradient pushing the content-only scorer `mem_bias` (no pose in query/key) to sharpen vanishes!
- **Proposed method (zero oracle):** During the soft phase (or via a soft auxiliary branch), compute the predictor's own cross-attention distribution `α_xattn(t, j)` (averaged across heads/layers, stop-gradient) and distill it into the content-only scorer `p_scorer(j | z_t, a_t)` (no pose in query/key) via `KL(sg(α_xattn) || p_scorer)`.
- **Competing explanation:** Maybe `xattn` itself is flat, or maybe `qnet/knet` lacks capacity to separate visual keys without multi-step context (`win` query).
- **Minimum test (grid, ~3 h for 3 seeds):** `Bh` vs `Bh + xattn→scorer KL` (teacher-forced only). Success criterion: beats `Bh` (`47.2%`) and `E-real` (`42.0%`), sharpens scorer entropy from `~0.89` toward `< 0.50`, and increases TF/FR joint coverage.

### H2 — Rollout-Consistent Query Alignment (Solving Imagined-Query Shift)
- **Observation (`results/retrieval_nopose.md`):** Oracle-supervised `Bs` loses **-20.0 pp** joint coverage between teacher-forced (`84.9%`) and free-running (`64.9%`), whereas pose-based `B` loses **0.1 pp** (`98.4% → 98.3%`).
- **Mechanism:** Scorer training sees predominantly real encoder queries `q(z_t)` while free-running queries come from predicted `z-hat_t`, which drifts off the encoder manifold.
- **Proposed method (zero oracle, pairs naturally with H1):** On the 4-step training rollouts, match the scorer's distribution on imagined queries `p_scorer(· | z-hat_{s+i})` to its own detached teacher-forced distribution `sg(p_teacher(· | z_{s+i}))` (using either `sg(α_xattn)` from H1 or the real-query scorer distribution), while keeping keys anchored to real past latents.
- **Competing explanation:** Latent matching (`λ = 0.1`, already queued for `Bh` in `runs_lm`) may alone close the `TF → FR` coverage drop by aligning `z-hat` to `z`.
- **Minimum test (grid):** Compare (a) `Bh` (`λ = 0`), (b) `Bh + LM` (`λ = 0.1`, already queued in `runs_lm`), (c) `Bh + H1 (TF distill)`, (d) `Bh + H1 + H2 (TF + rollout query distill)`. If (d) beats both (b) and oracle-supervised `Bs` (`45.6%`) on free-run memory accuracy, H1+H2 is a clean, standalone, oracle-free contribution.

### H3 — Long-History Scaling: Selective Retrieval (`B` / `Bh`) vs. Full Attention (`C`)
- **Observation (`REPORT.md` §1.5):** At 300 steps, `B` ties `C` (`61.2%` vs `61.2%`). Selection has not yet been tested where `C` becomes expensive or suffers attention dilution.
- **Minimum test (approved, data ready in `data_long/`):** 41×41 grid, 1,000-step prefix, `A, B, C, D` (+ best content-only fix) × 3 seeds, reporting accuracy, wall-clock s/step, and peak VRAM vs. prefix length.

### H4 — Blur-Free Latent Evaluation (`ZProbe`) on Memory Maze
- **Observation (`REPORT.md` §4.6):** Both `mm_A_s0` (`78.1%`) and `mm_B_s0` (`80.7%`) score below the static per-tile prior (`83.15%`) under the sharp-frame pixel judge, even though balanced accuracy (`+4.1 pp`) and wall recall (`+7.8 pp`) show a strong `B > A` gain.
- **Minimum test (`pilot_mm/probes.py` ready):** Run `ZProbe` on `A, B, D, Bc, Bh, E, C, G` (seed 0) immediately after Pass 1 finishes to separate true latent-dynamics accuracy from decoder/judge blur loss.

### H5 (Main Next-Stage Candidate) — Longer Training Rollouts (`rollout_len > W`, e.g. `L = 24–32`)
- **Full proposal & VRAM/cost math:** [LONGER_ROLLOUT_PROPOSAL.md](file:///home/aarnav/attjep/LONGER_ROLLOUT_PROPOSAL.md) *(proposal only — not started)*.
- **Core observation:** On Memory Maze 9×9, oracle `D` beats no-memory `A` by only `+1.9 pp` on 1-step TF `memory` tiles (`81.5%` vs `79.6%`) yet by **`+9.8 pp`** (`87.9%` vs `78.1%`, `3.1×` lower MSE) in 100-step free-run. Because `rollout_len = 4 < W = 16`, `12–15` real frames remain in the window throughout training rollouts—never reaching the `h > W` all-`z-hat` window regime (`84%` of free-run evaluation) and starving `qnet/knet` of end-to-end gradient.
- **8 GB-feasible design:** Iso-decoded-frame budget (`nR = 2, L = 32` → identical `1,536` decoded frames/step, `50%` of rollout steps strictly beyond `W = 16`, `~5.6–5.9 GiB` peak VRAM, `+12–18%` step time).

### Open Post-Seed-0 Framing Decision — The "Pose-Free Claim" Issue
- Documented in [LONGER_ROLLOUT_PROPOSAL.md](file:///home/aarnav/attjep/LONGER_ROLLOUT_PROPOSAL.md#L92-L99): `Bc` and `Bh` currently omit pose only from `qnet/knet` while still feeding ground-truth `(agent_pos, agent_dir)` into window tokens `X` and memory tokens `mtok`. After Seed 0 + `Geom` + `MapProbe`, choose explicitly between **(F1) Truly pose-free visual world model** (no pose in `X`, `mtok`, or scorer) and **(F3) Privileged-pose training → pose-free deployment** only. *(Option F2 is **PARKED** and not part of the methodology.)*

---

## 3. Execution Queue & Decision Gates

| Gate | Trigger / Timing | Concrete Action |
|---|---|---|
| **Gate 1 (Today, ~13:15 IST)** | `mm_D_s0` finishes | Regenerate `results/mm_test_table.md`, inspect `D s0` balanced acc & retrieval diagnostics vs `A s0` and `B s0`, confirm oracle ceiling beats the 83.15% static prior. |
| **Gate 2 (26–27 Dec)** | `mm_Bc_s0` and `mm_Bh_s0` finish | Check `Bh` chunk table (`results/mm_bh_chunks.json`), check `Bc`/`Bh` vs `E-real` and their `retr_frac_real` / `retr_joint_cov`. |
| **Gate 3 (~27 Dec night)** | Seed-0 pass of all 8 MM variants finishes | Run `pilot_mm.probes zprobe` across all 8 seed-0 checkpoints (~30 min total on GPU). Compile full seed-0 report for Arsh. **Decision point:** decide whether to continue seeds 1–2 at `λ = 0` as-is OR prioritize `runs_lm` (`Bh + LM`), `data_long/`, and testing **H1 + H2** on the grid (~6 h) before spending 3.5 days on MM seeds 1–2. |
| **Gate 4 (Post-H1/H2 grid validation)** | If H1+H2 closes >50% of `E-real → D` on grid (3 seeds) | Port H1+H2 cleanly to Memory Maze (with `Bc`/`Bh` baseline) and prepare full benchmark package (including pose-free Memory Maze ablation if Arsh's cluster GPUs open up). |
