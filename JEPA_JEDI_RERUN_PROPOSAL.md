# Proposal: corrected JEPA-style / JEDI-like rerun to 30k steps (NOT started)

**Scope:** all 24 runs (A, B, D, E × 3 seeds × 2 architectures, revisit), the same data and splits, and 30k steps for every variant. The results of the evaluation-only diagnostics that motivate this are in REPORT.md §2.6.

## 1. One latent space everywhere: drop the EMA target
**Proposed change**
- The predictor's target is the stop-gradient **online**-encoder latent of the next observation.
- The VICReg variance and covariance penalty stays on the online encoder to prevent collapse, as in LeWM and PLDM.
- Window, memory and predictions are then all in one space.
- The readout probe is trained on frozen online-encoder latents of real observations.

**Why not keep the EMA**
- With an EMA target, the only way to get a single space is to put target-encoder latents into the window and memory as well.
- The online encoder would then feed nothing the predictor uses and get no gradient from prediction. That amounts to a frozen encoder, which the brief rules out.
- So a single space with a trained encoder means dropping the EMA.

**What it gives up:** the EMA's stabilising effect. VICReg is what prevents collapse instead.
- Collapse check: per-dimension std, the covariance term, and probe accuracy on real latents. These are logged during training; a run with a collapsed std is reported, not hidden.

**Expected effect on the B–D gap:** probably small. The diagnostics show the online and target encoders nearly agree at the end of training (cosine 0.997), and the teacher-forced closure is low even though teacher-forced memory is all one space. The change is mainly about cleanliness, not a likely fix.

## 2. Small learning-rate sweep per architecture, chosen on variant A
- **Values:** lr ∈ {1e-4, 3e-4 (current), 1e-3}, with every other setting fixed.
- **Selection:** variant A only. The chosen value is then used identically for A, B, D and E of that architecture.
- **Selection metric:** probe accuracy on the **validation** split (200 episodes, never test), one-step teacher-forced, on all in-map cells.
  - Latent MSE can't be compared across learning rates: the target is the encoder's own output, so its scale and spread depend on the learning rate.
  - I use teacher-forced accuracy because A has no memory; this avoids choosing the learning rate on memory-cell performance.
- **Sweep length:** 15k steps, with the cosine schedule over 15k. A 30k sweep would double its cost (see the options below).

## 3. JEDI-like: diffusion head
**Problem found:** the 8 samples are not identical; they are too different.
- The average distance between two samples is 7.8–8.3, half the distance between latents of two *different* observations (16.0).
- Each sample is about as far from the true latent (7.8–8.6) as from the other samples.
- So the head is not ignoring the noise. It produces broad, poorly concentrated samples. The mean of the samples is closer to the target (5.9–6.6), which is why sample means score 9–12 points higher.

**Proposed changes**
1. **Loss weighting:** switch to v-prediction, or keep clean-latent prediction with min-SNR-γ weighting (γ = 5), so that low-noise steps dominate the gradient less. I'd pick v-prediction, the standard fix for this failure mode.
2. **A larger denoiser, which runs into the parameter cap (rule 1).** JEDI is already at 4.48–4.59M against the brief's 1–5M range. Options:
   - (a) Accept >5M for all JEDI variants equally (e.g. hidden 384, 4 blocks, about 3.5M, giving ~6.5M in total). The variants stay matched to each other, but JEDI goes over the cap.
   - (b) Stay ≤5M: a slightly wider denoiser (hidden 288, 3 blocks, ~2.0M, ~5.0M total). This is a small capacity gain.
   - (c) Keep the denoiser size and change only the loss weighting.
   - I recommend (b), with (c) as the fallback if (b) still overshoots after exact counting.
3. **Sample check, reported per run:**
   - pairwise sample distance;
   - distance of samples to the target, and of the sample mean to the target;
   - one-step cell disagreement between samples.
   - A head that ignores the noise shows pairwise distance ≈ 0. A head that is too noisy shows pairwise distance ≈ sample-to-target. A calibrated head shows the sample mean much closer to the target than the samples are.

## 4. Cost (this PC, 3 runs at a time; based on the finished runs)
- **Sweep:** 2 architectures × 3 learning rates, run on A, 15k steps = 6 runs, about 2 batches × ~1.7 h ≈ **3.5 h**.
- **Reruns at 30k:**
  - JEPA: 12 runs × ~190 min, 3 at a time, about 4 batches ≈ **12.7 h**.
  - JEDI: 12 runs × ~220 min, about 4 batches ≈ **14.7 h**.
  - Total ≈ **27.4 h**, plus evaluation (~1 h).
- **Total ≈ 32 h** of GPU time. It starts after the long-history runs, which take ~12 h on their own.
- **Option:** sweep at 30k instead of 15k: +3.5 h.

## 5. Parity with the decoder
The decoder runs stay at 15k steps with no sweep. Once the JEPA/JEDI runs have 30k steps and a tuned learning rate, comparisons across architectures would mix training budget and tuning with architecture.
- **Option:** rerun decoder A, B, D and E (revisit, 3 seeds) at 30k steps. That's 12 runs × ~190 min, 3 at a time ≈ **13 h**, plus the same 3-value sweep on decoder A (~1.7 h).
- Without it, the report would compare B vs D *within* each architecture only, which is the question that matters, and would say so.

## Decisions needed
1. Approve dropping the EMA (§1).
2. Learning-rate grid and the 15k vs 30k sweep (§2).
3. Denoiser size option (a), (b) or (c), and v-prediction vs min-SNR (§3).
4. Decoder parity rerun: yes or no (§5).
