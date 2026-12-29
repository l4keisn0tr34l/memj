> Copy of the plan doc (https://claude.ai/artifact/DLgZjgYAPVGSd4fDxx966B), 29 Dec 2026. **v2, final:** folds in the audit agent's review (197e39a) and re-review (4c172a4) with the user's approval. The doc is the master copy; this file adds PC-only details (disk) that the doc leaves out. Build details: `plans/SPEC_stage1_mm_stochastic.md`.

# Execution plan: retrieval and uncertainty in stochastic world models

## Summary

The paper asks whether retrieval makes a stochastic world model confident in the right places: certain where retrieved history settles the future, and still uncertain where it cannot. It is tested on two benchmarks, Memory Maze and LoopNav (Minecraft), with a JEDI-style latent diffusion predictor.

- **Main question:** does a world model with retrieval become confident only where memory settles the future, and stay calibrated elsewhere? If not, a method that fixes it. The method is built on whichever retrieval suits the failure it fixes: the position-based picker for overconfidence on unseen regions, the content-only picker for confident errors from wrong retrieval. It does not have to be content-only.
- **Sub-question:** what happens to that confidence when a content-only picker fetches the wrong memories during imagination (the collapse seen in the Memory Maze pilot)?
- **Why two benchmarks:** Memory Maze gives an exact answer key (every wall tile is seen before or not); LoopNav gives realistic 3D revisits in a static Minecraft world, with public data and diffusion baselines.
- **Starting point:** the deterministic Memory Maze pilot (3 seeds done) supplies the retrieval variants, controls, judge and evaluation code.

## Hypotheses

Each hypothesis is stated before any stochastic results exist, with the measurement that decides it.

1. **H1 — retrieval sharpens where it should.** With retrieval that works (oracle, position-based), predictions on regions that long-term memory can settle are both more accurate and less spread than without memory. Regions still inside the 16-frame window are excluded, since the window alone settles them. *Decided by:* accuracy and spread on long-term-memory tiles / revisited views, memory vs no memory.
2. **H2 — retrieval also sharpens where it should not.** Current designs make the model overconfident on regions memory cannot settle. *Decided by:* calibration on never-seen tiles / new views, memory vs no memory.
3. **H3 — wrong retrieval makes confident errors.** When the content-only picker drifts and fetches the wrong memories, predictions become confidently wrong rather than uncertain. *Decided by:* the confidently-wrong rate on tiles that were seen but not covered by the fetched memories, content-only vs position-based picker, by horizon.
4. **H4 — a method can separate the two.** A method keeps the gains of H1 while fixing H2 (and H3). *Decided by:* the same metrics, against all baselines, on both benchmarks.

If H2 and H3 are both false (current designs are already well calibrated), the paper becomes a measurement result, and the method phase is re-scoped before spending GPU time on it.

## Stochastic predictor

The deterministic predictor's single output is replaced by JEDI-style latent diffusion; retrieval and the predictor stay as they are.

**Design:**

- The pilot's predictor (window transformer with the 8 retrieved memories, or full attention) runs once per imagined step and produces a context vector, exactly as now. Retrieval code is unchanged.
- A small denoiser on top of that context vector replaces the pilot's single-output head. It works on the 256-number frame code and never re-runs the transformer, so sampling stays cheap and full attention keeps its fast caching.
- **What trains what:** the decoder learns only to reconstruct real frames from their codes; the predictor and denoiser learn only to denoise the next frame's code (whose own gradient is stopped, as in JEDI); the encoder learns from both, with JEDI's lower learning rate (0.3×) for the denoising signal. No pixel loss reaches the denoiser, so it cannot learn to output a blurred average.

**Taken from JEDI** ([Lim et al., 2026](https://arxiv.org/abs/2605.13013)): EDM preconditioning, noise levels drawn from a log-normal distribution (JEDI's values, from the DIAMOND library it builds on), Euler sampler with 3 steps per imagined frame (5 steps as a side check), no extra sampling noise, and training on the model's own predictions (its one-shot denoised output fed back into the history).

**Not adopted: full JEDI** (a decoder-free latent). JEDI's latent stays useful thanks to reward and termination heads, which these benchmarks lack, and both benchmarks are scored on pixels.

**Guard against collapse:** removing the pilot's image loss on predictions removes one guard against the frame codes collapsing. The weight of the denoising signal into the encoder is screened before full runs, with the pilot's 25 Dec checks (code spread and effective rank, reconstruction quality); if no weight passes, work stops and options are reported.

**Deterministic comparisons:** a deterministic twin trained the same way (plain regression instead of denoising), and the same stochastic model asked for its single average guess. The existing pilot checkpoints are a labelled extra reference only, since they were trained differently.

## Retrieval variants

Six ways of choosing memories, each in a deterministic and a stochastic version, on both benchmarks.

| Variant | How it picks 8 memories | Role in the paper | LoopNav note |
| --- | --- | --- | --- |
| No memory | None; 16-frame window only | Floor | — |
| Random real | 8 random past real frames | Is any memory enough? | — |
| Full attention | Attends to every past frame | Strong standard baseline | Fits unstrided at 5 FPS (loops are a few hundred frames) |
| Position-based | Past views whose camera view overlaps the current one, from position alone (walls ignored) | Retrieval that works during imagination; base for the H2 fix | Overlap from recorded position, yaw and pitch |
| Oracle | Memory Maze: frames that saw the tiles to be predicted. LoopNav: past frames closest to the true next frame | Ceiling | Uses the future; ceiling only |
| Content-only picker | Learned, by appearance only | Sub-question (H3); base for the H3 fix | Same picker as the Memory Maze pilot |

The position-based picker uses the agent's own position (like odometry), which every variant also receives in its tokens; it never uses the maze map or visibility. The oracle uses the answer key on purpose and is a ceiling only. No method uses simulator labels.

## Benchmarks and answer keys

Both benchmarks need imagined stretches where memory can settle the answer and stretches where it cannot.

|  | Memory Maze 9×9 | LoopNav (Minecraft) |
| --- | --- | --- |
| Data | Official offline dataset: 11,100 train, 500 validation (100 tune / 400 verdict), 1,000 test episodes | [Public dataset](https://huggingface.co/datasets/kevinLian/LoopNav), ABA + ABCA loops: 15,360 train, 1,920 validation, 1,920 test (TURN loops left out: they spin in place) |
| Frames | 64×64, as in the pilot | 640×360 at 20 FPS; reduced to 128×72 at 5 FPS |
| Imagination test | 100 steps from starts at steps 32, 75, 150, 500 and 800 | ABA: A→B shown, B→A imagined. ABCA: LoopNav's own test (A→B→C shown, C→A imagined), plus A→B shown and B→C→A imagined |
| Memory can settle it | Tiles seen in a real frame before the start, split into "still in the 16-frame window" and "long-term memory" | Imagined views whose camera overlaps a shown view |
| Memory cannot | Tiles never seen before the start | Views with no overlap, mainly the B→C stretch |
| Read by | The pilot's frozen pixel judge (91.0% on real frames) | Image metrics on the frame; no tile judge |

**Why the early starts:** from starts at steps 500–900, almost every visible tile has already been seen (under 0.1% never seen; 0% at step 800 on the tuning episodes), so "uncertain where memory cannot help" would have nothing to test. From step 32, about 41% of visible tiles are never seen; from step 150, about 5%. Results are pooled over the 5 starts, since some single starts have too few never-seen tiles. The pilot's starts (500–900) are also reported, for comparison with the pilot.

**LoopNav preprocessing:**

- **Frames:** 128×72 at 5 FPS (every 4th frame). The encoder and decoder get one extra stage for the larger frame; the frame code stays 256 numbers.
- **Actions:** LoopNav takes one action per tick (forward, jump or camera turn). The 4 ticks between kept frames are kept in order, not summed, since turning then stepping differs from stepping then turning.
- **Data:** the full download is about 774 GB. Archives are streamed (downloaded, reduced, deleted), so a disk holds only the reduced data (estimated at about 80 GB for train and validation). The PC has only about 15 GB usable, so on the PC there is only a pipeline check: 2 training and 2 validation villages, one archive (2–5 GB) at a time, downloaded to a Windows temporary folder and read without unpacking, so the WSL disk (which never gives space back) grows only by the reduced output (about 1–3 GB). Measured estimate: peak about 6–8 GB on C:. The full training and validation sets are downloaded and reduced on Arsh's server; test villages only at the end.
- **Answer key check:** the overlap test ignores walls and buildings, so it is checked by eye on a sample of loops and reported at more than one threshold.
- **Context only:** LoopNav's published DIAMOND baseline predicts at 64×36 and upsamples to 320×180, so its numbers are cited, not compared directly. Long ABCA loops (range 50) leave the village into open grass, which the LoopNav paper notes inflates scores; these are flagged.

## Measuring uncertainty

Each imagined test is run as 16 separate imagined futures from the same start, each built on its own previous guesses and fetching its own memories (16 one-step guesses on a single history would fake agreement). N = 16 everywhere, including tuning. Every metric is reported by category and by horizon (steps 1–10, 11–25, 26–50, 51–100 on Memory Maze; early and late imagined stretch on LoopNav).

**Memory Maze categories (per visible tile):** still in the 16-frame window; long-term memory, split by how many of the 16 futures fetched a memory showing that tile (none, some, all); never seen.

**Memory Maze scores:** the share of the 16 futures the judge reads as wall gives a probability of wall (with half a vote added on each side, so a unanimous wrong answer cannot score infinitely badly).

- Accuracy: raw and balanced, of the majority reading.
- Calibration: Brier score, log-likelihood, calibration error and a reliability table (when the model says 70% wall, is it a wall about 70% of the time?).
- Disagreement between futures, with the judge's own per-frame unsureness subtracted, so judge errors are not counted as model doubt.
- Confidently wrong: how often at least 15 of 16 futures agree on the wrong answer.
- Scored against the true layout, against the judge's reading of the real frame, and on tiles the judge reads correctly in the real frame.

**LoopNav scores (per frame):**

- Error: LPIPS and latent error of each future against the true frame, average and best of 16.
- A proper score (energy score) that rewards being close and punishes spread that is too narrow or too wide, in latent space and in LPIPS feature space.
- Calibration: whether the size of the spread matches the size of the error (binned; a correlation alone cannot catch spread that is 10 times too small).
- LoopNav's own metrics, including its headline spatial-consistency score, and FVD, LPIPS and SSIM for context.

**Diagnostic:** for pickers whose choice depends on the imagined frames (content-only, random), a run where all 16 futures share one set of memories, against one where each fetches its own, shows whether shared wrong memories make the futures agree. The content-only picker is also run in the pilot's mode where imagined frames can be fetched as memories, since that was the pilot's observed failure. The position-based picker and the oracle pick the same memories for all futures by construction, so any false agreement there comes from the denoiser.

**What "good" means:** where memory cannot settle the answer, the target is calibration, not maximum uncertainty; some unseen tiles are predictable from maze structure (pillars are always walls).

Deterministic models have no spread, so they enter the accuracy comparisons only.

## Method phase

The method is chosen after the first measurement shows which failure is real. No candidate uses simulator labels. The H2 candidate works with the position-based and content-only pickers; the H3 candidate needs a picker that scores memories, so it is built on the content-only picker.

| If the measurement shows | Candidate methods |
| --- | --- |
| H2: overconfident where memory cannot settle the answer | Train with memories sometimes hidden and sometimes replaced by unrelated frames from the same run, so the model learns to check whether a memory fits what it sees and widens its guesses when it does not |
| H3: confidently wrong when retrieval is wrong | Each future fetches its memories with some randomness, plus a "none fit" option, so futures spread out when the picker is unsure |
| Either, if the first fixes are not enough | A training penalty when two sampled futures agree on a wrong answer, plus keeping imagined-time picks close to real-time picks |

**Success criterion (fixed now):** on the verdict split, over 3 seeds, the method improves calibration where memory cannot settle the answer, by more than twice the seed-to-seed spread, without losing accuracy where it can, on both benchmarks. The bar for a main-conference submission is higher: the method should also improve long-horizon accuracy, or win on a downstream test below. Test results are reported, never used to choose.

## Downstream benefit

The paper has to show that a model honest about what memory settles leads to better decisions, not only better calibration. Three tests, cheapest first, after the method phase:

1. **Trusting imagination (offline).** The model answers questions from its own imagined futures, such as whether a tile ahead is a wall, and may decline when unsure. Success: its confident answers are right more often than the baselines' (risk–coverage curve), on both benchmarks.
2. **Looking only when unsure (offline).** During a long imagined stretch, the model may ask for a real frame when it is unsure. Success: the most accuracy per real frame used, on both benchmarks.
3. **Navigating with imagined futures (Memory Maze).** A planner reaches targets using the 16 futures, avoiding or checking paths where they disagree. The memoryless model wastes steps re-checking; an overconfident one commits to dead ends. Needs the Memory Maze environment or a grid version of it.

A fifth hypothesis follows: **H5 — calibrated memory helps decisions,** decided by these tests.

## Rigour

Every choice that could be tuned after seeing results is fixed in this plan, before any stochastic run.

- **Seeds:** 3 per variant for every number in the paper; seed 0 first as a screen.
- **Splits:** tune, verdict and test kept apart. Memory Maze reuses the pilot's frozen 100 / 400 / 1,000 split; LoopNav divides its validation split the same way and keeps its test split. Decisions use the verdict split only.
- **Fixed in advance:** N = 16 futures, 3 sampler steps, start points, horizon bands, categories, answer-key thresholds, training steps, and the success criterion above.
- **Paired comparisons:** deterministic and stochastic versions share data, steps and seeds; differences are reported with seed spread.
- **No silent changes:** any change to this plan is written here with the reason before it is run.
- **Review:** each stage's build spec goes to the audit agent before code is written, and results are checked against this plan before they are reported.

## Timeline

Building happens on the PC until GPU access on 6 January; full runs happen on Arsh's GPUs after it.

| Item | Dates (proposed) | Where |
| --- | --- | --- |
| Pilot seeds 1–2 done | 29 Dec | PC (done) |
| Build stochastic model | 30 Dec – 2 Jan | PC |
| LoopNav pipeline and answer-key check (4 villages) | 30 Dec – 5 Jan | PC |
| LoopNav full download and reduction | 6 – 9 Jan | Arsh's server |
| Memory Maze first runs (seed 0: no memory, position-based, content-only) | 2 – 5 Jan | PC |
| GPU access | 6 Jan | — |
| Memory Maze, all variants | 6 – 12 Jan | Arsh's GPUs |
| LoopNav, all variants | 10 – 18 Jan | Arsh's GPUs |
| Method decision | 19 Jan | — |
| Method, seeds 1–2 | 19 Jan – 9 Feb | Arsh's GPUs |

Dates are a plan and move with results.

## Risks

| Risk | Early sign | Response |
| --- | --- | --- |
| Current retrieval is already well calibrated (H2 and H3 false) | Seed-0 calibration on never-seen tiles matches no-memory | Re-scope the method phase before spending GPU time |
| Frame codes collapse without the pilot's image loss on predictions | Code spread or effective rank falls in the screen | Stop and report options; nothing is changed silently |
| LoopNav setup takes longer than planned | Download or reduction on Arsh's server behind schedule | Memory Maze results go first; LoopNav joins when ready |
| PC disk runs out (about 15 GB usable; the WSL disk does not give space back to Windows) | Free space on C: below 5 GB | Stop new writes and ask; nothing is deleted without approval |
| LoopNav answer key is noisy (overlap ignores walls) | Visual check disagrees on many frames | Tighten thresholds; report more than one |
| Judge errors distort Memory Maze calibration | Large gap between the scorings | Lead with judge-referenced scores; report all |
| Stochastic model is weak at this scale | Majority-vote accuracy clearly below the deterministic twin | Report it; compare against the twin |

## Decisions

| Decision | Choice | Why |
| --- | --- | --- |
| What "JEDI-style" means | JEDI's diffusion dynamics as a small denoiser on the pilot predictor | Retrieval unchanged; pixel-scored benchmarks need a decoder |
| Base for the method | Position-based picker for H2; content-only picker for H3 (its fix needs a scoring picker) | The method is about uncertainty, not about content-only retrieval |
| LoopNav frames | 128×72 at 5 FPS, actions kept in order | Keeps the aspect ratio and landmark detail |
| Number of futures | 16, everywhere | Stable estimates; tuning measured the same way as the verdict |
| Target venue | NeurIPS 2027 main track | The method plus two benchmarks plus a downstream test is a main-conference story |

## Changes from v1 (29 Dec)

- Denoiser moved from inside the transformer to a small module on its output; training signals separated (decoder on real frames only).
- 16 futures defined as separate imagined runs; N = 16 also for tuning.
- Memory Maze early starts (32, 75, 150) added; in-window tiles separated from long-term memory; long-term memory split by coverage of the fetched memories.
- LoopNav facts corrected (774 GB, 15,360 / 1,920 / 1,920 loops, official ABCA test imagines only C→A); B→C→A imagination added; actions kept in order; full attention unstrided; TURN loops left out.
- Calibration scores fixed (half-vote smoothing, judge-corrected disagreement, confidently-wrong rate; energy score and spread-matches-error on LoopNav).
- The coverage-based method candidate removed (it needed simulator visibility); replaced with label-free candidates.
- PC disk corrected (about 15 GB usable, not the 820 GiB WSL reports): only a 4-village LoopNav pipeline check on the PC; the full set on Arsh's server.
- Downstream: "look only when unsure" and navigation tests added.
- Method base: position-based picker for H2, content-only picker for H3. Venue: NeurIPS 2027 main track.

## Sources

- [JEDI: Joint Embedding Diffusion World Model for Online Model-Based RL](https://arxiv.org/abs/2605.13013) (Lim et al., 2026)
- [LoopNav: Benchmarking Spatial Consistency in World Models](https://arxiv.org/abs/2505.22976) (Lian et al.)
- [LoopNav dataset](https://huggingface.co/datasets/kevinLian/LoopNav)
