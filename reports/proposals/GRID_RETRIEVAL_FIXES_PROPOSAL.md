# Proposal (not started): four single-change fixes for retrieval without pose (grid)

> **Status (25 Dec, about 01:20 IST):** approved with changes, see REPORT.md section 3.4.
> - Only B-util and B-soft2hard run (3 seeds each). B-ctxkey is dropped. B-ctx is on hold until the frozen study.
> - B-util now: targets with memory cells only; tau = max(std, tau_min = 0.002); warm-up rule; KL loss weight 1.
> - Measured costs: B-util +17% per step; B-soft2hard 6.4x in its soft phase (4.3 GB), so it runs one seed at a time.
> - Schedule (a). The text below is the original proposal.

Grid, decoder version, revisit setting, 3 seeds each.

Each variant changes ONE thing relative to B without pose (Bc). Everything else is identical:
- k = 8, W = 16;
- recipe, 15k steps, data, seeds and evaluation;
- pose still enters the window and memory tokens, but never the retrieval query or keys.

## Evidence so far (frozen-checkpoint study, seed 0 of B without pose; seeds 1–2 after B-content)

A scorer trained directly on the frozen latents to find the covering set reaches about 61% precision against the covering set. B without pose's own end-to-end scorer reaches 15.7%, and random reaches 18.5%.

So the information is in the latents; the end-to-end learning signal is what fails. That supports fixes 1 and 2.

Design-relevant details:
- Query from the mean of the window's pose-free tokens: 37% (worse than the current latent's 61%).
- Query from h_t: 66%. But h_t carries pose, because B without pose's window tokens include pose.
- Keys from frames j−2..j+2: 59.5% (no gain over 61%).

## 1. B-util: scorer trained on predictive utility (FAR / EMDR²-style)

- **Targets per step:** 4 of the 32 teacher-forced targets per episode (128 per step), recomputed every step, so utilities track the current predictor.
- **Candidates per target:** the scorer's current top 8 plus 8 random other valid candidates (j ≤ t − W): 16 in all.
- **Utility of candidate j:** u_j = CE(no memory) − CE(memory = {j} only).
  - CE is the per-cell cross-entropy of the decoded prediction of o_{t+1}.
  - "No memory" means the null memory token only.
  - Computed with the current predictor, no gradient, same window.
- **Target distribution:** p = softmax(u / τ), with τ = the standard deviation of u over the 16 candidates (plus a small epsilon). This is scale-free, so it stays the same whether utilities are large early or small late.
- **Loss:** KL(p ‖ softmax(scores over the same 16)), weight 1.
  - The scorer's inputs are detached, so this loss trains only qnet and knet.
  - The scorer still also gets the usual end-to-end gradient, as in B without pose.
- **Extra cost:** about 2,200 extra forward-only target evaluations per step (128 × 17), against about 1,500 targets with backward in a normal step. Expected +45–60% step time; I'll measure it in the smoke run.
- **Leakage:** utilities use o_{t+1} only during training; candidates are only past steps outside the window; nothing utility-related exists at evaluation.

## 2. B-soft2hard: soft attention over all candidates early, annealed to hard top-8

- **Steps 0–3,000 (first 20%):** the predictor's cross-attention covers ALL valid candidates (up to about 280), with log softmax(scores) as attention bias, like C but weighted by the scorer.
- **Steps 3,000–7,500 (20–50%):** keep the top-k_soft by score, with k_soft falling geometrically from all candidates to 8, and softmax weights among the kept ones.
- **Steps 7,500–15,000 (last 50%):** hard top-8, exactly like B without pose.
- **Evaluation:** hard top-8, exactly like B.
- **No extra parameters.**
- **Extra cost:** in the soft phase, memory holds up to about 280 tokens instead of 9 per target. Expected +30–50% time over the first half and about 1–2 GB extra VRAM; to be measured.

## 3. B-ctx: query from the window context (design adjusted by the frozen study)

- **Query** = MLP([current pose-free token ; attention-pooled pose-free window tokens of t−W+1..t]).
  - The pooling is a learned single-query attention over the window.
  - "Pose-free token" = emb.z(z) + emb.a(a).
- **Why not h_t:** h_t carries pose, through the window tokens, and needs an extra window-only predictor pass because h_t is computed after retrieval.
- **Why not mean pooling alone:** it was clearly worse in the frozen study (37% vs 61%).
- Concatenating with the current token keeps the current information, so the change is "add window context", not "replace".
- **Parameters:** +37k (+1.1% of the 3.445M model).

## 4. B-ctxkey: keys from a memory step and its neighbours

- **Key** = MLP(concat of mem_z of frames j−2..j+2), clipped at the episode edges.
- Neighbours are always earlier than t, so there is no future leakage. Some may lie inside the window or, in free-run, be generated frames, exactly like other history.
- **Parameters:** +147k (+4.3% of the model).
- **Note:** the frozen study shows no gain from neighbours (59.5% vs 60.7%), so expectations are low; included as requested.

## Tests (each variant)

- No future leakage: queries, keys, neighbour frames and utilities use only steps ≤ t, and candidates ≤ t − W.
- The selection ignores pose.
- No oracle, covering-set or utility target is used at evaluation: a shuffled oracle gives identical outputs.
- B-util's utility loss reaches only qnet/knet.
- B-soft2hard is exactly hard top-8 at evaluation and after step 7,500.
- The existing window-strictness, candidate, gradient and free-run tests.

## Report (same format as B-content)

Against B without pose, B (pose), D and E (E as the chance baseline, on the same measures):
- free-run and teacher-forced accuracy by category and horizon;
- precision against the covering set and against D's set;
- useful-retrieval rate;
- score entropy;
- real-vs-generated share;
- per-seed paired differences against B without pose.

A variant "helps" only if it beats B without pose on free-run memory accuracy in all 3 seeds, by more than the seed spread. If none do, the report says so plainly.

## Next step (propose only, after the grid results)

- **B-best:** the helpful variants combined, 3 seeds on the grid.
- **Memory Maze:** B-best and the single best variant, both without pose, 3 seeds each, as extra variants, with the approved Memory Maze design (including the selected latent-matching weight).

## Cost

Grid runs with 3 sharing the GPU (B is about 104 min per run; B without pose runs at B's speed), each variant's 3 seeds in parallel:

| Variant | Runs | Time |
|---|---|---|
| B-ctx | 3 | ~1.9 h |
| B-ctxkey | 3 | ~2.0 h |
| B-soft2hard | 3 | ~2.5 h |
| B-util | 3 | ~2.9 h |
| **All 12 grid runs** | 12 | **~9.5–10 h with evaluation** (±30% until measured) |
| B-best | 3 | ~2–3 h |
| Memory Maze additions | 6 | 21 → 27 runs, about +29% of the Memory Maze world-model time; more if B-best includes B-util's +50% step cost. Hours after the timing test. |

Code and tests: about 4–5 h of CPU work, which can overlap with the B-without-pose-supervised run.

## Schedules (IST)

Fixed points:
- B-content ends about 02:15 Dec 25.
- B-nopose-supervised ends about 04:15 Dec 25.
- Long history takes about 12 h, and the Memory Maze timing test about 2.5–3 h.

**(a) Long history after Memory Maze**

| Step | Time |
|---|---|
| 12 grid runs | 04:15 → ~14:15 Dec 25 |
| Memory Maze timing test | ~14:15 → ~17:00 Dec 25 |
| Memory Maze sweep and main runs | from ~17:00 Dec 25 |
| Long history | after Memory Maze (about 12 h) |

**(b) Long history before Memory Maze**

| Step | Time |
|---|---|
| 12 grid runs | 04:15 → ~14:15 Dec 25 |
| Long history | ~14:15 Dec 25 → ~02:15 Dec 26 |
| Memory Maze timing test | ~02:15 → ~05:00 Dec 26 |

**(c) Long history off this PC**

As (a), without long history at the end. It needs:
- another GPU with at least 6 GB, for about 12 h;
- the code plus data_long (86 MB) and one command.

B-best, if approved after the grid results, adds about 2–3 h before the Memory Maze timing test in every schedule.

If the user picks (a), (b) or (c), the chain must be changed before about 04:15 IST, because it currently starts long history right after the supervised run. The 12 runs also need their code ready by then; if it is not, the GPU idles until it is.
