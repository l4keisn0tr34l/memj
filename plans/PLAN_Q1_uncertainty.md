> Copy of the plan doc (https://claude.ai/artifact/DLgZjgYAPVGSd4fDxx966B), exported 29 Dec 2026 for review. The doc is the master copy.

# Execution plan: retrieval and uncertainty in stochastic world models

## Summary

The paper asks whether retrieval makes a stochastic world model confident in the right places: certain where retrieved history settles the future, and still uncertain where it cannot. It is tested on two benchmarks, Memory Maze and LoopNav (Minecraft), with a JEDI-style latent diffusion predictor.

- **Main question:** does a world model with retrieval become confident only where memory settles the future, and stay calibrated elsewhere? If not, a method that fixes it.
- **Sub-question:** what happens to that confidence when a content-only picker fetches the wrong memories during imagination (the collapse seen in the Memory Maze pilot)?
- **Why two benchmarks:** Memory Maze gives an exact answer key (every wall tile is either seen before or never seen); LoopNav gives realistic 3D revisits in a static Minecraft world, with public data and diffusion baselines.
- **Starting point:** the deterministic Memory Maze pilot (seed 0 done, seeds 1–2 finishing 29 Dec) supplies the retrieval variants, controls, judge and evaluation code.

## Hypotheses

Each hypothesis is stated before any stochastic results exist, with the measurement that decides it.

1. **H1 — retrieval sharpens where it should.** With retrieval that works (oracle, position-based), predictions on memory-resolvable regions are both more accurate and less spread than without memory. *Decided by:* accuracy and spread on seen tiles / revisited views, memory vs no memory.
2. **H2 — retrieval also sharpens where it should not.** Current designs (attention over retrieved items, clean memory conditioning) make the model overconfident on regions memory cannot resolve. *Decided by:* calibration on unseen tiles / new views, memory vs no memory.
3. **H3 — wrong retrieval makes confident errors.** When a content-only picker drifts and fetches wrong memories, predictions become confidently wrong rather than uncertain. *Decided by:* calibration on seen regions for the content picker vs the position-based picker, by imagination horizon.
4. **H4 — a method can separate the two.** A retrieval or conditioning method can keep the gains of H1 while fixing H2 (and H3). *Decided by:* the same metrics, against all baselines, on both benchmarks.

If H2 is false (current designs are already well calibrated), the paper becomes a measurement result, and the method phase is re-scoped before spending GPU time on it.

## Stochastic predictor

The deterministic predictor’s single output is replaced by JEDI-style latent diffusion; everything else in the pilot pipeline stays, so deterministic vs stochastic is a one-change comparison.

**Taken from JEDI** ([Lim et al., 2026](https://arxiv.org/abs/2605.13013)):

- EDM preconditioning, with the noise level drawn from a log-normal distribution.
- Euler sampler with 3 steps per imagined frame.
- In training, the next step’s input is chosen at random (50/50) between the model’s own predicted latent and the encoder’s latent, so the model practises on its own outputs.

**Kept from the pilot:**

- The window transformer becomes the denoiser: it receives the noised next latent plus its noise level, the 16-frame window, and the 8 retrieved memories through the same cross-attention. Retrieval code is unchanged.
- Encoder and decoder train jointly as in the pilot; nothing is frozen. The decoder is needed because both benchmarks are scored on pixels.
- Same data, training steps and seeds as the matching deterministic runs, which stay in every table.

**Not adopted now: full JEDI** (latent learned from the diffusion loss alone, no decoder shaping it). JEDI’s encoder also learns from reward and termination heads, and both benchmarks have sparse or no reward, so the latent could collapse. It is kept as a later robustness check, not the main model.

**Open:** confirm with Arsh that “JEDI-style” means JEDI’s diffusion dynamics on this pipeline (recommended), not full JEDI.

## Retrieval variants

Six ways of choosing memories, each trained in both a deterministic and a stochastic version, on both benchmarks.

| Variant | How it picks 8 memories | Role in the paper | LoopNav note |
| --- | --- | --- | --- |
| No memory | None; 16-frame window only | Floor | — |
| Random real | 8 random past real frames | Is any memory enough? | — |
| Full attention | Attends to every past frame | Strong standard baseline | History is long at 20 FPS; needs a strided history, stated openly |
| Position-based | Past views whose camera view overlaps the current one | Retrieval that works during imagination | Overlap computed from recorded position, yaw and pitch, without occlusion |
| Oracle | Memory Maze: frames that saw the tiles to be predicted. LoopNav: past frames closest to the true next frame | Ceiling | Uses the future; ceiling only |
| Content-only picker | Learned, by appearance only | Sub-question (H3) | Same picker as the Memory Maze pilot |

The position-based picker and the oracle use privileged information on purpose: the main question is about uncertainty, so retrieval quality is held fixed with pickers known to work. Agent position also enters the predictor’s tokens for every variant, as in the pilot.

## Benchmarks and answer keys

Both benchmarks have a ground-truth split between what memory can settle and what it cannot, which the main question needs.

|  | Memory Maze 9×9 | LoopNav (Minecraft) |
| --- | --- | --- |
| Data | Official offline dataset: 11,100 train, 500 validation (100 tune / 400 verdict), 1,000 test episodes | [Public dataset](https://huggingface.co/datasets/kevinLian/LoopNav): 17,280 train, 960 validation, 960 test loops |
| Frames | 64×64, as in the pilot | 640×360 at 20 FPS; downscaled and strided by us |
| Imagination test | 100 steps from starts at steps 500–900 | Outbound half as context, return leg imagined (LoopNav’s own protocol) |
| Memory can settle it | Wall tiles visible in any real frame before the start | Return-leg views whose camera overlaps an outbound view |
| Memory cannot | Tiles never seen before the start | New views, mainly the C leg of ABCA loops |
| Read by | The pilot’s frozen pixel judge (91.0% on real frames) | Image metrics on the frame; no tile judge |

**LoopNav preprocessing (to fix before training):**

- **Frame size:** 128×72 keeps the aspect ratio; 64×64 reuses the pilot’s encoder unchanged. Recommend 128×72.
- **Frame rate:** keep every 4th frame (5 FPS), summing the actions in between; LoopNav records one action per step.
- **Disk:** an estimate of about 50 GB for the full training split at 64×64 and 5 FPS, more at 128×72; to be checked against the actual download before committing.
- **Answer key check:** the overlap test ignores occlusion, so labels are checked by eye on a sample of loops before use.

LoopNav’s published diffusion baseline DIAMOND was trained at 320×180, so its FVD, LPIPS and SSIM numbers are cited for context, not compared directly.

## Measuring uncertainty

Every imagined step is sampled N = 16 times, and every metric is reported separately for what memory can settle and what it cannot, by horizon (steps 1–10, 11–25, 26–50, 51–100 on Memory Maze; early and late return leg on LoopNav).

**Memory Maze (per wall tile):** the share of the 16 samples the judge reads as wall gives a probability of wall.

- Accuracy: raw and balanced, of the majority reading.
- Calibration: Brier score, log-likelihood, and reliability (when the model says 70% wall, is it a wall about 70% of the time?).
- Sharpness: average entropy of the wall probability.
- Scored twice: against the true layout, and against the judge’s reading of the real frame, so judge errors (about 9% on real frames) are not blamed on the model.

**LoopNav (per frame):**

- Error: LPIPS and latent error of each sample against the true frame, averaged and best of 16.
- Spread: average LPIPS between pairs of samples.
- Calibration: whether spread predicts error (frames with more spread should have more error), as a correlation and a binned reliability plot.
- LoopNav’s own FVD, LPIPS and SSIM on the return leg, for context.

**What “good” means:** where memory cannot settle the answer, the target is calibration, not maximum uncertainty. Some unseen Memory Maze tiles are predictable from maze structure (pillars are always walls), and a model should get credit for that.

Deterministic models have no spread, so they enter the accuracy comparisons only.

## Method phase

The method is chosen after the first measurement shows which failure is real; choosing it now would be guessing.

| If the measurement shows | Candidate methods |
| --- | --- |
| H2: overconfident where memory cannot settle the answer | Scale how strongly the denoiser relies on retrieved memories by how well they cover the region being predicted; train with memories randomly dropped, so the model learns what to do without them |
| H3: confidently wrong when retrieval is wrong | Gate memory use by agreement among the retrieved memories, or by the spread of the model’s own samples |
| Both | Combine the two gates, tested separately first |

**Success criterion (fixed now):** on the verdict split, over 3 seeds, the method improves calibration where memory cannot settle the answer, by more than twice the seed-to-seed spread, without losing accuracy where it can, on both benchmarks. The bar for a main-conference submission is higher: the method should also improve long-horizon accuracy, or win on the downstream test below. Test results are reported, never used to choose.

The parked loop-closure idea (correcting the imagined state from a trusted memory) fits here only if a confidence gate proves reliable first.

## Downstream benefit

The paper has to show that a model which is honest about what memory settles works better, not only that it is better calibrated. Two tests, cheapest first, both after the method phase:

1. **Trusting imagination (offline, cheap).** The model answers questions from its own imagined rollouts, such as whether a tile ahead is a wall, and may decline when unsure. Success: the answers it gives with confidence are more often right than the baselines’ (a risk–coverage curve), on both benchmarks.
2. **Exploring where memory is thin (Memory Maze, online).** An agent picks moves that lead to where the model is unsure. Success: it sees more of the maze within a fixed number of steps than random or novelty-seeking exploration. This needs the Memory Maze environment running, not only the offline dataset, which is extra setup.

A fifth hypothesis follows: **H5 — calibrated memory helps decisions,** decided by these two tests.

## Rigour

Every choice that could be tuned after seeing results is fixed in this plan, before any stochastic run.

- **Seeds:** 3 per variant for every number in the paper; seed 0 first as a screen.
- **Splits:** tune, verdict and test kept apart. Memory Maze reuses the pilot’s frozen 100 / 400 / 1,000 split; LoopNav uses its own validation split, divided the same way, and its test split. Decisions use the verdict split only.
- **Fixed in advance:** N = 16 samples, the horizon bands, the answer-key thresholds, training steps, and the success criterion above.
- **Paired comparisons:** deterministic and stochastic versions of each variant share data, steps and seeds; differences are reported with seed spread.
- **No silent changes:** any change to this plan (frame size, sampler steps, a metric) is written here with the reason before it is run.
- **Review:** the build plan for each stage goes to the audit agent before code is written, and results are checked against this plan before they are reported.

## Timeline

Building happens on the PC until GPU access on 6 January; full runs happen on Arsh’s GPUs after it.

| Item | Dates (proposed) | Where |
| --- | --- | --- |
| Pilot seeds 1–2 done | 29 Dec | PC (done) |
| Build stochastic model | 29 Dec – 2 Jan | PC |
| LoopNav data and answer key | 30 Dec – 5 Jan | PC |
| Memory Maze test run (stochastic, seed 0) | 3 – 5 Jan | PC |
| GPU access | 6 Jan | — |
| Memory Maze, all variants | 6 – 12 Jan | Arsh's GPUs |
| LoopNav, all variants | 10 – 18 Jan | Arsh's GPUs |
| Method decision | 19 Jan | — |
| Method, seeds 1–2 | 19 Jan – 9 Feb | Arsh's GPUs |

All seed-0 results on both benchmarks come before the method decision on 19 January; dates are a plan and move with results.

## Risks

The biggest risk is H2 turning out false, which would make the first result a measurement rather than a method.

| Risk | Early sign | Response |
| --- | --- | --- |
| Current retrieval is already well calibrated (H2 false) | Seed-0 calibration on unseen regions matches no-memory | Re-scope the method phase before spending GPU time; keep the measurement as a workshop result |
| LoopNav setup takes longer than planned | Download size or preprocessing over budget | Memory Maze results go first; LoopNav joins when ready |
| LoopNav answer key is noisy (overlap test ignores occlusion) | Visual check disagrees on many frames | Tighten thresholds; report results at more than one threshold |
| Judge errors distort Memory Maze calibration | Large gap between the two scorings | Lead with judge-referenced scores; report both |
| Stochastic model is weak at this scale | Sample quality clearly worse than deterministic accuracy | Report it; compare accuracy against the deterministic twin |
| Sampling cost (16 samples × 3 steps per imagined frame) | Evaluation time per variant | Development on the PC; full evaluations on Arsh’s GPUs |

## Decisions needed

Four choices need agreement before building starts; each has a recommendation.

| Decision | Recommendation | Why |
| --- | --- | --- |
| What “JEDI-style” means | JEDI’s diffusion dynamics on the pilot pipeline; full JEDI later as a check | One change from the deterministic pilot; no latent-collapse risk |
| LoopNav frame size | 128×72 at 5 FPS | Keeps the aspect ratio and enough detail to tell views apart |
| Number of samples | 16 per imagined step | Enough for a stable spread; affordable on Arsh’s GPUs |
| Target venue | A workshop first, then IROS or NeurIPS 2027 | Gives a first submission while the method matures |

## Sources

- [JEDI: Joint Embedding Diffusion World Model for Online Model-Based RL](https://arxiv.org/abs/2605.13013) (Lim et al., 2026)
- [Toward Memory-Aided World Models: Benchmarking via Spatial Consistency](https://arxiv.org/abs/2505.22976) (LoopNav; Lian et al.)
- [LoopNav dataset](https://huggingface.co/datasets/kevinLian/LoopNav)
