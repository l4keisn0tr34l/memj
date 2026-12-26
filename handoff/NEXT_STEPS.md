# Next steps: prioritised roadmap

*Snapshot as of 26 Dec 2026, about 10:45 IST.*

Items marked **APPROVED** were agreed with the user and are queued or planned. Everything else is a **suggestion** and needs the user's approval before it starts (hard rule). Directions in §4 are speculative and have **no evidence** from this project.

## 1. Already running or approved (do these first; they are committed work)

| # | step | depends on | why | status |
|---|---|---|---|---|
| 1 | Finish the Memory Maze first pass (seed 0 of A, B, D, Bc, Bh, E, C, G) | queue running | main deliverable | APPROVED, automatic; ETA about 21:00–22:00 IST, 27 Dec |
| 2 | After each finished run: `scripts/mm_test_table.py` → `scripts/refresh_reports.sh` → commit → send `results/mm_test_table.md` to the user | 1 | the user wants results as each run finishes | manual |
| 3 | When Bh seed 0 starts, check `results/mm_bh_chunks.json` and its train log (k_train, chunks per step); report Bh's real speed | 1 | adaptive exact chunking is new code; first real use | manual check |
| 4 | After seed 0: seed-0 comparison report. Include B − A, Bc and Bh against E-real (the formal criterion needs 3 seeds), C vs B, D as the ceiling, and the judge accuracies | 1 | the user will ask Arsh for GPUs after seeing it | manual |
| 5 | Seeds 1 and 2 (same order) | 1 | 3-seed results and the E-real criterion | APPROVED, automatic |
| 6 | Write the missing Memory Maze evaluation pieces: per-frame autoencoder and constant baselines (3 seeds, 50k steps), the paper's map probe, the z-probe, the judge-ceiling / blur-cost report | can be coded on CPU now; GPU after the main runs | without baselines the 76–90% numbers have no floor | APPROVED, not written |
| 7 | Grid latent-matching rerun: Bh, Bc, D × 3 (A and B done), then measure the z-hat gap on the final checkpoints and write the grid rerun report | resumes when the Memory Maze queue ends (PAUSE_GRID removed by `mm_chain2.sh`) | tests whether the "possibly confounded" grid conclusions survive | APPROVED, automatic training; report manual |
| 8 | Long-history grid (41×41, 1,000-step prefix, 25 age buckets; A, B, C, D × 3) | after Memory Maze | **the only test of whether selection beats full attention** | APPROVED, data generated, about 12 h |
| 9 | Get approval for Claude's choices 1–9 (REPORT §4.5a) | — | rule: own choices are listed for approval | waiting on the user |
| 10 | Report the data-pipeline failure (part 7, out of memory) and ask whether to restart extraction, and when | — | approved full-29k plan stalled; restarting competes with training for RAM | waiting on the user |

## 2. Highest-value analyses that need no new training (suggestions)

These use existing checkpoints and are cheap. Propose them to the user first.

1. **Explain the Memory Maze age anomaly** (301+ steps ago > 101–300). Break each age bin down by tile type (wall/free), distance and planner phase. If the bins differ in composition, the seen-age analysis needs a controlled version.
2. **Memory Maze retrieval diagnostics per variant:** share of real items, joint coverage of target tiles, precision against D's set and the covering set. These mirror the grid diagnostics that explained Bc's failure. Check what `pilot_mm/evaluate.py` already logs before adding anything.
3. **z-hat gap on the grid latent-matching checkpoints (A and B, 3 seeds)**, one-step and free-run, so the "A's collapse is not caused by the mismatch" reading can be confirmed or rejected.
4. **Grid E vs E-real vs D at matched real share:** quantify how much of D's and B's free-running benefit is anchoring (any real latent) and how much is recall (the right latent). One approach: random retrieval restricted to real items with the same age distribution as D's picks.

## 3. Research directions with the best evidence behind them (suggestions, need approval)

1. **Content-only retrieval that survives free-running.** This is the core open problem: Bh closes 27% of the E-real→D gap on the grid; Bs (supervised) 19%. Candidate ideas, each needing a one-change ablation against Bh with the E-real criterion:
   - **Querying with real-space latents during free-running.** For example, a learned map from ẑ into the encoder's space for the query only, or latent matching (already available; λ = 0.1 on the grid) combined with Bh. Evidence for this: Bs and Bh lose coverage between teacher-forced and free-running; B with pose does not.
   - **Better gradients through selection:** straight-through or Gumbel top-k, differentiable sorting, or a REINFORCE signal from prediction error. Unexplored. Bh's soft phase is the only variant tried.
   - **Training the scorer on generated keys and queries.** Bu's utilities were only ever computed on real histories, and Bu drifted toward generated picks during free-running.
   - **Keep the scorer's own top-k from flattening** (temperature or margin losses). Scores are almost flat in Bc, Bh, Bs and Bu, so small shifts reorder picks.
2. **Selection vs full attention as history grows** (long-history run, then possibly longer). Report accuracy, time per step and VRAM against prefix length. If C stays as good and is affordable, selection's case rests on cost at lengths beyond what was tested.
3. **JEPA-style retrieval on Memory Maze** (planned "later" by the user, with the fixes in `JEPA_JEDI_RERUN_PROPOSAL.md`: no EMA target, LR sweep on A, better diffusion head). Only after the decoder results are in.

## 4. Speculative directions (no evidence from this project; listed because the handoff request asked)

None of these was discussed or tested. Each needs a literature check and a concrete hypothesis before any proposal.

- **Language-guided predictive representations.** No language data exists in the grid or Memory Maze setups. A meaningful test would need an environment with language (instructions or descriptions) and a reason to expect language to help retrieval, such as language keys for memories. Without that, this is out of scope.
- **Computationally efficient latent diffusion.** On the grid, the diffusion head was the weakest architecture, and its cost was in sampling (50 DDIM steps × 8 samples). Worth pursuing only if a diffusion head first matches the deterministic decoder on one-step accuracy. Few-step samplers or distillation would then be the efficiency question.
- **Better rollout-consistency objectives.** The project's latent matching (ẑ to sg(z)) is one such objective. Others (multi-step latent consistency, self-forcing-style training on own rollouts) are untested here. The 4-step rollout loss length was never varied.
- **Relation to "Understanding the Limits of Latent World Models" and to the published JEDI.** Unknown. Read them, then decide whether they motivate or pre-empt any of the above.

## 5. What must be shown before anything counts as a contribution

1. **A selection method beats full-history attention (C)** on free-running memory accuracy at equal or lower cost, at a history length where C is still affordable to run as a baseline, over ≥ 3 seeds, by more than the seed spread.
2. **Or content-only retrieval reaches most of the oracle's gain without pose** (for example closing more than 50% of the E-real→D gap), on more than one environment.
3. **The benefit holds on Memory Maze** with trivial baselines in place, 3 seeds, and an analysis that rules out judge or metric artefacts.
4. **Convergence:** results hold at a training length where validation loss has plateaued, or the trend is shown not to change the ordering.
5. **A literature comparison** showing the method or finding is not already known (retrieval- and memory-augmented world models, episodic memory in model-based RL, memory in video world models).
6. **For any comparison with published Memory Maze numbers:** remove pose from all inputs, or state clearly why the comparison is not like-for-like.
