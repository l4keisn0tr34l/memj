# Pilot study: does selective retrieval of past latents help long-horizon world-model prediction?

You are helping me run a small, careful pilot experiment for a research project. The goal is evidence, not a polished system. My senior will use the results to decide whether this direction is worth pursuing at larger scale.

Work in stages. **Stage 0 is a report only: do not install, download, generate data or train anything until I reply "go".** After that, run straight through, and stop only if something blocks you.

There are no limits on disk, downloads, model size or run time. Use what the experiment needs.

---

## Hard rules

1. **Never change the experimental design on your own to fit a constraint.** Last time a tool silently froze the encoder because of disk and compute limits, and that invalidated the results. If something does not fit (VRAM, disk, RAM, time, a package that won't install), stop. Tell me what doesn't fit, by how much, and give me 2–3 options with their trade-offs. Then wait for me to choose. This covers freezing parts of the model, shrinking datasets, dropping variants or seeds, changing horizons, and lowering precision beyond what is listed here.
2. Work in a **new directory**. Don't modify any existing project or repo unless I tell you to.
3. **Be honest in the report.** A null or negative result is a valid outcome. Don't tune one variant more than the others, and don't hide failed runs.

---

## Stage 0: Preflight report (report, then wait)

Inspect the machine and tell me:

- OS, Python version, available environment managers (conda, venv, uv).
- GPU model, VRAM, CUDA and driver versions, and whether PyTorch can see the GPU. I have two machines (a laptop with a 4 GB GPU and a PC with an 8 GB GPU). Tell me which one you are on and whether it is enough.
- Free disk space on the working drive, and system RAM.
- The packages you plan to install, with their approximate download size.
- For each later stage, your estimate of disk use, peak VRAM and wall-clock time. Say how confident you are in each estimate.
- Anything that looks like it could be a problem: WSL quirks, low disk, an old driver, antivirus, laptop thermal throttling.

End Stage 0 with a short table: **stage | disk | VRAM | time | risk**. Then wait for "go".

---

## Background (read before designing anything)

The research question: does letting a world model **retrieve and weight specific past latent states** improve **free-running, long-horizon prediction**? Free-running means the model consumes its own predictions after an initial context.

The literature separates two causes of rollout degradation:

- **Forgetting.** Information needed for the next prediction has left the context window, for example when the agent returns to a place it saw earlier. Retrieval should help here.
- **Drift.** Small errors compound, so later inputs fall off the training distribution. Retrieval should not help much here, and adding more history can make it worse. A 2026 analysis of autoregressive video diffusion found a trade-off between less forgetting and more error accumulation.

So the pilot must **separate predictions that memory can help from predictions it cannot**. Otherwise any result is uninterpretable.

---

## Stage 1: Environment and data

Build a lightweight procedural environment that runs fast on CPU. Something like a 2D grid world (about 15×15 to 25×25) with random wall layouts and coloured floor tiles or objects. The agent gets an **egocentric partial view** (for example 5×5 or 7×7 cells, one-hot per cell type) and discrete actions (move or turn). Other designs are fine if they keep these properties:

- **Partial observability**, so the future depends on things seen earlier.
- **Ground truth for every predicted cell**: was it in the recent window, seen earlier but outside the window ("memory-resolvable"), or never seen before ("novel")?
- **Revisits.** Each episode has an **exploration prefix** (say 200 steps) that covers much of the map. It is followed by a **test segment** (say 100 steps) that returns to earlier-seen places and also enters some unseen ones. Use scripted or mixed policies (random walks plus return-to-landmark paths) so revisits are guaranteed.
- A **control setting** where history beyond a short window cannot matter: for example full observability, or a fresh random map on every step. This checks that retrieval does no harm when memory is useless.

Report dataset statistics before moving on: episode count, the share of test-segment cells in each category, and a few rendered example episodes saved as PNGs.

---

## Stage 2: Models (identical training recipe for all variants)

Use a small latent world model: encoder → latent z_t → dynamics predictor → decoder to next-observation logits (cross-entropy per cell). The encoder is trained end to end and **must not be frozen**. Keep every variant roughly matched in parameter count (about 1–5M); pad smaller variants with extra layers and report the final counts.

Variants:

| ID | Name | What the predictor sees at step t |
| --- | --- | --- |
| A | Window | The last W steps of (z, action), W ≈ 16, through a small causal transformer |
| B | Learned retrieval | Window + top-k (k ≈ 8) past latents selected from all steps older than the window. Scores come from a learned query (current latent + action) against learned keys; softmax weights over the selected k; predictor cross-attends to them |
| C | Full history | Causal attention over the entire episode so far, with no hard selection |
| D | Oracle retrieval | Window + the k past steps whose observations actually covered the cells to be predicted, using only the past |
| E | Random retrieval | Window + k random past steps from outside the window |
| F | Similarity retrieval | Window + top-k by cosine similarity of latents, with no learned scorer |
| G | Recurrent | A GRU or LSTM over the full history; the compressed-state baseline |

Requirements:

- **No future leakage.** Retrieval and the oracle may only use steps strictly before t. Write unit tests for this and for tensor shapes, and run them.
- **Same training for everyone:** teacher-forced next-step loss plus a short multi-step rollout loss (about 4 steps), with the same optimiser, steps and data. Use mixed precision if it fits; don't change the design to make something fit.
- During free-running evaluation, memory holds the **encoded real observations from the prefix**, and the model's **own predicted latents** are appended as the rollout proceeds. Log the origin of every retrieved item: real prefix or generated.

---

## Stage 3: Smoke test

Train every variant briefly (a few minutes each) on a small data slice. Check that losses go down, the tests pass and evaluation runs end to end.

Then tell me the real measured VRAM, time per run and disk use, plus a projected total for the full study (7 variants × 3 seeds × 2 settings). Carry on to Stage 4 without waiting, unless something won't run on this machine. In that case, stop and tell me (see rule 1).

---

## Stage 4: Full runs

Run 3 seeds per variant in both the revisit setting and the control setting. Free-running evaluation: condition on the prefix, then roll out the test segment open-loop using the true actions.

Metrics:

- Per-step cell accuracy over rollout horizons of 1, 10, 25, 50 and 100 steps, **split into memory-resolvable, novel and in-window cells**. This split is the main result.
- Teacher-forced one-step accuracy, to separate drift from memory.
- For B and F: **retrieval precision against the oracle** (the share of retrieved steps that are in D's set), and the share of retrieved items that are real versus generated.
- Wall-clock time and peak VRAM per variant.

---

## Stage 5: Report

Write `REPORT.md` with:

1. A results table (mean ± std over seeds) and plots of accuracy against horizon for each cell category, one line per variant.
2. Plain answers to these questions:
   - Does the oracle (D) beat the window model (A) on memory-resolvable cells in free-running rollouts? If not, memory isn't the bottleneck here, and the direction needs rethinking.
   - How much of the D−A gap does learned retrieval (B) close? Does it beat random (E), similarity (F), full history (C) and recurrent (G)?
   - Does B lose accuracy on **novel** cells compared with A? That would be the drift trade-off.
   - In the control setting, is B no worse than A?
   - Does B's advantage grow or shrink with horizon?
3. Your assessment: is there enough signal to justify a larger study? What should change next?
4. Exact configs, seeds, commands, package versions and any deviations from this plan. There should be none that I didn't approve.

Keep the code readable, with a README explaining how to rerun everything with one command per stage.
