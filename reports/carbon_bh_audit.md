# Carbon Audit — Task 1: Why `Bh` Adds Nothing Over `A` in Stage 1

**Audited branches (read-only):**
- Stage 1: `origin/q1-uncertainty` (`b19cde93315f7dab2cf4cd9658b9b64cd43af624`: `q1/`, `results_q1/`, `plans/`) and read-only run artifacts in `/home/aarnav/attjep-q1/{runs_q1,logs_q1}/`.
- Frozen pilot: `origin/pilot-v1` (`e8fd2b0768dae6b7114b54f6cd24eb2e756c35e9`: `pilot/`, `pilot_mm/`, `results/mm_test/`, `REPORT.md`) and read-only checkpoints in `/home/aarnav/attjep/runs_mm/`.
- Hardware mode: **CPU-only** (`CUDA_VISIBLE_DEVICES=""`), scratch scripts in `/tmp/carbon/` only; zero code, checkpoint, or result edits.

---

## 0. Verification of Stated Facts

Every fact stated in the prompt was checked directly against the JSON/log files and evaluation code. **All stated numbers match.**

| Fact | Source File & Key / Line | Exact Value Found | Prompt Value | Status |
| --- | --- | --- | --- | --- |
| Stage 1 `A det`, VERDICT `q1`, long-term `bal_acc` | `results_q1/q1_A_det_w0p01_s0_verdict_q1.json` → `pooled.true_layout.h1_100.long_term.bal_acc` (`n = 1,764,995`) | `0.737705` (**73.77%**) | `73.8` | **MATCH** |
| Stage 1 `Geom det`, VERDICT `q1`, long-term `bal_acc` | `results_q1/q1_Geom_det_w0p01_s0_verdict_q1.json` → `pooled.true_layout.h1_100.long_term_all.bal_acc` | `0.754648` (**75.46%**) | `75.5` | **MATCH** |
| Stage 1 `Bh det`, VERDICT `q1`, long-term `bal_acc` | `results_q1/q1_Bh_det_w0p01_s0_verdict_q1.json` → `pooled.true_layout.h1_100.long_term_all.bal_acc` | `0.735731` (**73.57%**) | `73.6` | **MATCH** |
| Stage 1 `A diff`, VERDICT `q1`, long-term `bal_acc` | `results_q1/q1_A_diff_w0p01_s0_verdict_q1.json` → `pooled.true_layout.h1_100.long_term.bal_acc` | `0.758246` (**75.82%**) | `75.8` | **MATCH** |
| Stage 1 `Geom diff`, VERDICT `q1`, long-term `bal_acc` | `results_q1/q1_Geom_diff_w0p01_s0_verdict_q1.json` → `pooled.true_layout.h1_100.long_term_all.bal_acc` | `0.755925` (**75.59%**) | `75.6` | **MATCH** |
| Stage 1 `Bh diff`, VERDICT `q1`, long-term `bal_acc` | `results_q1/q1_Bh_diff_w0p01_s0_verdict_q1.json` → `pooled.true_layout.h1_100.long_term_all.bal_acc` | `0.754217` (**75.42%**) | `75.4` | **MATCH** |
| Stage 1 `A det` vs `Bh det`, `verdict_pilot`, all visible, `raw_acc` | `results_q1/q1_{A,Bh}_det_w0p01_s0_verdict_pilot.json` → `pooled.true_layout.h1_100.all_visible.raw_acc` (`n = 2,172,772`) | `A det`: `0.781082` (**78.11%**, `bal = 74.71%`)<br>`Bh det`: `0.778405` (**77.84%**, `bal = 74.99%`) | `78.1` vs `77.8` | **MATCH** (note `+0.28 pp` on `bal_acc`) |
| Pilot `A`, `Bh`, `Bh` real-only (`s0`, TEST split, `all_visible` `raw_acc`) | `origin/pilot-v1:results/mm_test/mm_{A,Bh}_s0.json` → `freerun.all.tile_all_h1_100` & `freerun_real_only.all.tile_all_h1_100`; `results/mm_test_table.md:10–11` | `A`: `0.781432` (**78.14%**, `bal = 71.23%`)<br>`Bh`: `0.806023` (**80.60%**, `bal = 75.70%`)<br>`Bh` real-only: `0.808467` (**80.85%**, `bal = 76.02%`) | `78.14`, `80.60`, `80.85` | **MATCH** |
| Pilot `Bh` trained 50k steps & scored from `ckpt_final.pt` | `origin/pilot-v1:REPORT.md:1194`; `/home/aarnav/attjep/runs_mm/mm_Bh_s0/train_done.json` (`steps: 50000`); `pilot_mm/test_eval.py:59` | `steps = 50000` (`500` train logs `0..49900`, `val` at `50000`); `test_eval.py:59` loads `ckpt_final.pt` | 50k steps, `ckpt_final` | **MATCH** |
| Coverage definitions & shares (`verdict_q1`, `h1_100`, `n = 1,764,995`) | `q1/eval_uncertainty.py:520–535`; `results_q1/q1_Bh_{diff,det}_w0p01_s0_verdict_q1.json` → `long_term_{c1,cmid,c0}.n / long_term_all.n` | `Bh diff` (`n_eff = 16`): `c1 = 18.11%` (`bal 81.07%`), `cmid = 78.29%` (`bal 74.15%`), `c0 = 3.60%` (`bal 67.46%`)<br>`Bh det` (`n_eff = 1`): `c1 = 67.04%` (`bal 74.91%`), `c0 = 32.96%` (`bal 70.38%`) | `Bh diff`: `18% / 78% / 4%`<br>`Bh det`: `67% / 33%` | **MATCH** |

---

## (a) Comparability: Every Difference Between Pilot `Bh`-vs-`A` and Stage 1 `Bh`-vs-`A`

| Dimension | Frozen Pilot (`origin/pilot-v1`) | Stage 1 (`origin/q1-uncertainty`) | Could Plausibly Remove `Bh`'s Gain? |
| --- | --- | --- | --- |
| **1. Episodes & starts** | `1,000` `eval` (`TEST`) episodes (`299` seen + `701` unseen layouts); starts `T0S = (500, 600, 700, 800, 900)`, `H = 100`. | `400` `val` (`VERDICT`) episodes (`configs/mm_val_tune_verdict_split.json`); primary starts `T0S_Q1 = (32, 75, 150, 500, 800)`, secondary `T0S_PILOT = (500, 600, 700, 800, 900)`, `H = 100`. (Note: training set is identical `11,100` episodes from `manifest.json`.) | **NO** for starts/episodes overall. On `verdict_pilot` (same starts `500..900`), `Bh det` (`77.84%` raw / `74.99%` bal) still adds `-0.27 pp` raw / `+0.28 pp` bal over `A det` (`78.11%` / `74.71%`). Early starts (`t0 = 32, 75`) trim memory pool size slightly, but per-start `verdict_q1` shows `Bh det - A det` is flat at `t0 = 500` (`-0.20 pp`) and `t0 = 800` (`+0.35 pp`) too. |
| **2. Evaluation code & metrics** | `pilot_mm/evaluate.py:freerun_eval`: `N = 1` deterministic rollout; headline `all_visible` `raw_acc` (`tile_all_h1_100`) against `true_layout` via frozen pixel judge (`judge_plateau/judge.pt`, step 47k). | `q1/eval_uncertainty.py` + `q1/sample.py`: same frozen judge (`judge_plateau/judge.pt`); primary `long_term` (`age > 16`) `bal_acc` (`0.5 * (TPR + TNR)`). For `det`: `N = 1` (`logit > 0`). For `diff`: `N = 16` independent autoregressive rollouts, majority vote (`k > 8`, tie `k = 8` broken by mean judge logit `> 0`). Also reports `judge_real` and `judge_correct` references. | **NO** for metric/category/reference definitions (`Bh - A` is `-0.20 pp` on `true_layout`, `-0.29 pp` on `judge_real`, `-0.37 pp` on `judge_correct`; and flat on `all_visible` raw and balanced). **YES (indirectly, in `diff` mode only)** for `N = 16` majority voting over sharp sampled frames: it lifts no-memory `A diff` by `+2.05 pp` bal (`+4.06 pp` raw) over `A det` by eliminating blurry-mean-image judge errors. |
| **3. Training objective & loss weights** | `pilot_mm/train.py:55–91`: **end-to-end future-pixel prediction** `L = L_img_tf + L_img_ro + lambda * (L_lm_tf + L_lm_ro)` with **`lambda = 0`** (`image_mse(decoder(z_hat), img_next)` on `128` TF + `16 × 4` rollout steps). **Zero** current-frame reconstruction loss; gradients flow **through `MMDecoder` into `LatentHead`, `WindowPredictor` (`qnet`/`knet`), and `MMEncoder`**, and **unstopped across all 4 rollout steps**. | `q1/train.py:126–247`: **decoupled autoencoder + stop-grad latent target** `L = L_rec + w * L_pred` with **`w = 0.01`**. `L_rec` trains `MMEncoder` + `MMDecoder` on **clean real target frames only** (`decoder(z_next)`). **Zero pixel loss on `z_hat`**. `z_next` is detached (`sg(z_next)`) in `L_pred` (`L_reg` MSE in `det`; float32 EDM `L_diff` with `ln sigma ~ N(-0.4, 1.2^2)` in `diff`). Rollout feedback (`L = 4`) is **detached between steps** (`z_feed = z_hat.detach()`). | **YES — PRIMARY CAUSE.** Explains both (i) why `Bh` still wins at `h1–10` (`+1.30 pp` `det`, `+0.87 pp` `diff` on `verdict_q1` `long_term` `bal_acc`) and wins on validation `L_pred` (`0.1351` vs `0.1892` in `det`; `0.2923` vs `0.3055` in `diff`), yet loses its edge once `h > 16` (pure-imagined window), and (ii) why even `Geom diff` (`75.59%`) fails to beat `A diff` (`75.82%`). Detailed below. |
| **4. Encoder LR scale** | `1.0 × base_lr` (`3e-4` peak cosine to `3e-5`) for all parameter groups (`pilot_mm/train.py:225–228`). `MMEncoder` relative weight movement `||Δθ|| / ||θ_0|| = 1.895`. | `0.3 × base_lr` (`9e-5` peak) on `MMEncoder` groups in **both** `det` and `diff` (`q1/train.py:48, 75–96`). `MMEncoder` relative weight movement drops `2.9×` to `0.655` (`Bh det`) / `0.669` (`Bh diff`). | **YES — CONTRIBUTING CAUSE.** Combined with `L_rec` and `sg(z_next)`, `0.3×` encoder LR keeps `MMEncoder` anchored to per-frame pixel appearance rather than shaping `z` into a rollout-invariant retrieval key/query space. |
| **5. Model code paths** | `MMWorldModel`: `MMEncoder` → `WindowPredictor('learned_content', W=16, k=8)` → `LatentHead(192, 256)` (`Linear + LayerNorm`) → `MMDecoder`. | `Q1WorldModel`: identical `MMEncoder`, `WindowPredictor`, `MMDecoder`. `mode="det"` uses the **exact same** `LatentHead(192, 256)`. `mode="diff"` replaces `LatentHead` with `EDMDenoiser(256, 192, hid=512, n_blocks=4)` (`+8.0M` params) sampled with 3-step Karras Euler (`sigma_max = 5.0 -> 0.002`) + `latent_norm`. | **NO** in `det` mode (architecture is bit-for-bit identical to `MMWorldModel`). **YES** in `diff` mode (`EDMDenoiser` + noisy `L_diff` changes how strongly the head relies on imperfect cross-attention memories, as proved by `Geom diff` and the picker-swap runs). |
| **6. Memory pool at evaluation** | Main table: `real_only = False` (`j <= t - 16`, imagined frames allowed). Side check: `real_only = True` (`j <= min(t - 16, t0 - 1)`), which *improved* pilot `Bh` from `80.60%` to `80.85%` (`+0.25 pp` raw, `+0.32 pp` bal). | Main evaluation: `real_only = True` (`q1/eval_uncertainty.py:559`, `q1/sample.py:367`: `pred.real_upto = t0_f - 1`, restricting `j <= min(t - 16, t0 - 1)`). | **NO.** `real_only = True` helped `Bh` in the pilot (`+0.61 pp` bal at `h51–100`) by blocking self-retrieval of imagined frames; comparing Stage 1 `Bh` against pilot `Bh` real-only (`80.85%`) makes the gap slightly larger, not smaller. |

### Mechanistic Breakdown of Why `Bh`'s Gain Vanishes Over `h1–100`

Crucially, **`Bh` is NOT dead in Stage 1**: at short horizons (`h1–10`, while real frames remain inside the 16-frame query window) and on the training objective (`val.loss_pred`), **`Bh` beats both `A` and `Geom` in both `det` and `diff` modes**:

| Run | `val@50k` `L_pred` | `verdict_q1` `long_term` `bal_acc` `h1–10` | `h11–25` | `h26–50` | `h51–100` | Pooled `h1–100` | `verdict_pilot` `all_vis` `raw (bal)` `h1–10` → `h51–100` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Pilot `mm_A_s0` *(TEST)* | — | — | — | — | — | — | `85.62% (81.73%)` → `76.92% (69.32%)` |
| Pilot `mm_Bh_s0` *(TEST, real-only)* | — | — | — | — | — | — | `87.74% (84.51%)` → `78.94% (73.80%)` |
| `q1_A_det_w0p01_s0` | `0.1892` | `75.28%` | `75.61%` | `73.92%` | `73.07%` | **73.77%** | `85.82% (82.94%)` → `76.71% (73.01%)` |
| `q1_Geom_det_w0p01_s0` | `0.1651` | `76.43%` | `76.60%` | `75.56%` | `75.03%` | **75.46%** | `86.73% (83.87%)` → `78.98% (75.72%)` |
| `q1_Bh_det_w0p01_s0` | **`0.1351`** | **`76.58%`** | `75.87%` | `73.48%` | `72.77%` | **73.57%** | **`86.91% (84.20%)`** → `75.68% (72.79%)` |
| `q1_A_diff_w0p01_s0` | `0.3055` | `75.96%` | `77.09%` | `76.02%` | `75.36%` | **75.82%** | `86.79% (83.27%)` → `81.59% (75.12%)` |
| `q1_Geom_diff_w0p01_s0` | `0.3052` | `76.44%` | `77.15%` | `75.79%` | `74.99%` | **75.59%** | `86.76% (83.83%)` → `81.39% (74.83%)` |
| `q1_Bh_diff_w0p01_s0` | **`0.2923`** | **`76.83%`** | `77.14%` | `75.53%` | `74.78%` | **75.42%** | **`87.26% (84.10%)`** → `81.31% (74.54%)` |
| `q1_D_diff_w0p01_s0` *(oracle)* | **`0.2835`** | **`79.56%`** | `80.67%` | `79.40%` | `78.17%` | **78.93%** | `89.22% (86.53%)` → `84.61% (80.18%)` |

Three concrete mechanisms remove `Bh`'s `h1–10` lead over `h17–100`:

1. **Latent cone anisotropy & uncalibrated pure-imagination queries (`h > 16`) under `L_rec + 0.01 * L_pred` with stop-grad 4-step rollouts (`det` and `diff`):**
   - `latent_norm` (`LayerNorm(256, elementwise_affine=False)`) normalizes per-vector across channels, not across time/batch. Measuring `diff_cos` (mean cosine similarity between real frame codes 500 steps apart) and across-time `z_std` shows that Stage 1's `0.01 * L_pred` gradient into `encoder` through context `h` (`||grad_enc(0.01*L_reg)|| / ||grad_enc(L_rec)|| = 2.65×` at 50k in `Bh det`; `1.0×` in `Bh diff`) pulls frame codes into a narrow static cone: `diff_cos` rises from **`0.194`** (`z_std = 0.921`) in pilot `mm_Bh_s0` to **`0.575`** (`z_std = 0.680`) in `q1_Bh_det_s0` and **`0.435`** (`z_std = 0.799`) in `q1_Bh_diff_s0`.
   - Because `Bh` scores candidates solely from content (`qnet([z_t, a_t]) · knet(z_j)`, no pose), losing half of the inter-frame directional variance flattens its softmax (`TF H_norm` rising from `0.825` in the pilot to `0.853` in `Bh det` and `0.945` in `Bh diff`). Worse, because Stage 1 detaches rollout steps (`L = 4 < W = 16`), `qnet` never sees a 100%-imagined 16-frame window during training and never gets multi-step gradient pushing `z_hat` to remain retrieval-compatible. Once `h > 16`, `Bh det` coverage `c1` on `verdict_pilot` falls from `80.4%` (`h1–10`) to `62.5%` (`h51–100`), whereas pose-anchored `Geom` rises from `73.9%` to `79.7%`.
2. **Higher `A` floor + off-manifold decoder mismatch in `det` mode:**
   - Decoupling `MMDecoder` onto clean real frames (`realz_judge_acc` rising from `86.3%` in the pilot 10k ref to `90.2%` in `screen_decision.json`) raised no-memory `A det` balanced accuracy by **`+3.48 pp`** (`71.23%` pilot TEST → `74.71%` `verdict_pilot`), because the pilot's end-to-end pixel MSE forced `A` to output blurry wall-floor averages that biased the judge toward the majority free-space class. At the same time, Stage 1 `MMDecoder` is never trained on `LatentHead` regression outputs `z_hat`; at `h51–100`, `Bh det`'s narrower-cone `z_hat` shifts decoded wall predictions upward (`40.7%` vs `38.9%` on 3-traj CPU probe), losing `-1.03 pp` raw accuracy (`-0.22 pp` balanced) relative to `A det`.
3. **In `diff` mode, noisy `L_diff` under-utilizes imperfect memories for *all* realistic pickers (`Geom diff` also adds `0 pp` over `A diff`):**
   - `A diff` jumps another `+2.05 pp` balanced (`+4.06 pp` raw) over `A det` because 16-future majority voting over sharp sampled frames eliminates single-mean blur penalties on the sharp-frame pixel judge.
   - Under `ln sigma ~ N(-0.4, 1.2^2)`, `Geom diff` (`75.59%`, `val.loss_diff = 0.3052`) also fails to beat `A diff` (`75.82%`, `val.loss_diff = 0.3055`). The committed picker-swap diagnostics (`64bd9e0`, `results_q1/swap_*_verdict_q1.json`) confirm this is a **predictor/denoiser reliance bottleneck, not a `Bh` picker bug**: feeding 100%-coverage oracle picks to `Geom diff` at evaluation (`swap_GeomTrained_OraclePicks`) reaches only `76.06%` (`+0.47 pp`, vs `D diff`'s `78.93%`), while feeding `Geom` or random picks to `D diff` drops it to `76.04%` / `76.11%`. When all 16 `Bh diff` futures *do* cover a tile (`long_term_c1`, `18.11%` of tiles), `Bh diff` actually reaches **`81.07%` balanced accuracy** (`83.01%` on `verdict_pilot`), versus `74.15%` on `cmid` (`78.29%`) and `67.46%` on `c0` (`3.60%`)—proving `Bh` retrieves genuinely informative frames when futures agree, but per-future stochastic query divergence pushes `78.3%` of tiles into `cmid` where weak cross-attention utilization washes out the majority-vote gain.

---

## (b) Five Code-Path Bug Checks (`q1/` + Imported `pilot/` and `pilot_mm/`)

**Result: 0 bugs found across all 5 checks.**

1. **`Bh` scorer (`qnet`/`knet`) gradient in soft, annealing, and hard phases — PASS:**
   - `Q1WorldModel("Bh", ...)` (`q1/model.py:37`) calls `pilot_mm.models.build_predictor("Bh", W=16, k=8)`, returning `WindowPredictor(..., retrieval="learned_content")`.
   - In `WindowPredictor.select` (`pilot/models.py:252–261`), `soft = self.training and kk >= n_cand` (`k_train = 10^9` during steps `0..9,999`) computes `bias = log_softmax(logits, -1) + log(N_kept)`, and annealing (`10,000..24,999`, `kk` from `985 -> 8`) / hard (`25,000..49,999`, `kk = 8`) gathers `topk` indices and computes `bias = log_softmax(logits, -1).gather(-1, sel) + log(kk)`. Every cross-attention block (`pilot/models.py:133, 296–302`) adds `mem_bias` directly to attention pre-softmax scores (`force_sel` is never passed for `Bh`).
   - **CPU verification (`/tmp/carbon/audit_bh_deep.py`):** non-zero `||grad(qnet)||` and `||grad(knet)||` confirmed in all 6 `(det, diff) × (soft, anneal(16), hard(8))` cases (`det`: `2.61e-5 .. 3.18e-5`; `diff`: `1.96e-6 .. 2.07e-6`).
   - **Actual 50k checkpoints (`ckpt_init.pt → ckpt_final.pt`):** relative L2 movement `||Δθ|| / ||θ_0||` of `qnet / knet` is **`1.1245 / 1.0752`** (`q1_Bh_det_w0p01_s0`) and **`0.8126 / 0.7879`** (`q1_Bh_diff_w0p01_s0`), fully comparable to **`0.8898 / 0.8594`** in pilot `mm_Bh_s0`.
2. **Evaluation top-8 real-only memory selection before `t0` — PASS:**
   - `q1/eval_uncertainty.py:559, 824` defaults `real_only=True` (`not args.normal_mode`).
   - `q1/sample.py:244, 367–369` sets `model.eval()` (`self.training = False` → hard top-`k` with `kk = 8`) and `pred.real_upto = t0_f - 1` (`1-D LongTensor [R]`).
   - `pilot/models.py:221–225` broadcasts `ru = self.real_upto[:, None, None]` onto `cand = (j <= t - 16) & (j <= t0 - 1)`, masking non-candidates to `-inf` (`:242`) before `topk(8)` (`:259`), and setting `selv = cand.gather(-1, sel)` (`:260`). At step `i = 0` (`s = t0`, `t = t0 - 1`), `min(t0 - 17, t0 - 1) = t0 - 17`; for `i >= 16` (`t >= t0 + 15`), `min(t - 16, t0 - 1) = t0 - 1`. This matches `pilot_mm/evaluate.py:130` (`pred.real_upto = t0 - 1`) bit-for-bit.
3. **Chunked backward exactness for `Bh` (`q1/train.py:267–391`) — PASS:**
   - `loss_backward_exact` draws `(t, s, sigma_tf, eps_tf, sigma_ro, eps_ro)` upfront before the chunk loop (`:299–308`), divides `M = 128` and `NR = 128` evenly by `chunks in {1, 2, 4}` (`:304`), leaves `gen` untouched for `Bh` (`window_dropout == 0.0`), scales each chunk loss by `1 / chunks` (`:366`), and backpropagates `H.backward(Hd.grad)` once (`:375`). On OOM retry (`:554–596`), `opt.zero_grad(set_to_none=True)` and RNG states (`rng_state`, `gen_state`, `dgen_state`) are restored before re-running with doubled `chunks`.
   - **CPU verification:** across all 6 `(det, diff) × (soft, anneal, hard)` tests, `|loss(c=1) - loss(c=2)| <= 1.65e-8` and `max_p |grad(c=1) - grad(c=2)| = 3.17e-8` (float32 machine precision).
4. **Logged `k_train` matches `bh_k(step, 50000, R)` over all 50k steps — PASS:**
   - Checked all `501` logged training records (`step = 0, 100, ..., 49900, 49999`) in both `runs_q1/q1_Bh_det_w0p01_s0/train_log.jsonl` and `runs_q1/q1_Bh_diff_w0p01_s0/train_log.jsonl` against `pilot.train.bh_k(step, 50000, RECIPE)`: **`0` mismatches** (`10^9` on `0..9,900`; linear `985 -> 8` on `10,000..25,000`; `8` on `25,000..49,999`; `chunks` transitioned `4 -> 2 -> 1`; `0` resumes; `0%` steps clipped above `grad_norm = 1.0`).
5. **Audit for any unintended Stage 1 vs Pilot `Bh` differences (`PLAN_Q1_uncertainty.md` & `SPEC_stage1_mm_stochastic.md`) — NONE AFFECTING `Bh`:**
   - `git diff origin/pilot-v1 origin/q1-uncertainty -- pilot/ pilot_mm/`: before `q1-uncertainty` froze scoring (`305a566`), `pilot/models.py` gained `1-D LongTensor` support on `real_upto` (intended by `SPEC_stage1:27, 36, 51`) and `self.window_dropout = 0.0` (`:67, 95–98`, strictly `0.0` everywhere in `q1/`, hence a dead branch). Zero edits were made to `pilot/` or `pilot_mm/` during Stage 1.
   - `q1/train.py:222, 348` sets `pred.real_upto = s - 1` during 4-step training rollouts (`SPEC_stage1:27, 36`), whereas `pilot_mm/train.py:73` left `real_upto = None`. Because `L = 4 <= W = 16`, every rollout query index `t = s + i` (`i in 0..3`) already satisfies `t - 16 <= s - 13 < s - 1`, so `min(t - 16, s - 1) == t - 16`: **`real_upto = s - 1` during `L = 4` training rollouts is mathematically a no-op.**
   - **Completeness note (not a bug):** `SPEC_stage1:55–57` also specifies side-check evaluations for `Bh` (`--normal_mode` allowing imagined memories, `--shared_memory` sharing future 1's `(sel, selv, bias)`, and `--reading avg_guess` / `mean_code`). All four flags are implemented and tested in `q1/sample.py` and `q1/eval_uncertainty.py`, but `q1/run_stage1_pc.sh:116–139` only ran the primary `real_only=True`, independent-futures suite (`tune:q1`, `verdict:q1`, `verdict:pilot`).

---

## (c) Single Cheapest Test Separating "Setup/Objective Difference" from "Bug" (Not Run)

**Checkpoint compatibility (verified on CPU):** `MMWorldModel` (`pilot_mm/models.py`) and `Q1WorldModel(variant, mode="det")` (`q1/model.py:27–44`) have **identical parameter names and tensor shapes** (`z_norm` is parameter-free `LayerNorm(..., elementwise_affine=False)`). On CPU, `Q1WorldModel('A', 'det').load_state_dict(torch.load('runs_mm/mm_A_s0/ckpt_final.pt')['model'], strict=True)` and `Q1WorldModel('Bh', 'det').load_state_dict(torch.load('runs_mm/mm_Bh_s0/ckpt_final.pt')['model'], strict=True)` both **PASS with `strict=True`**.

**Proposed evaluation-only test (~16.7 min total on RTX 3060 Ti, 0 training, ~270 KiB JSON output — DO NOT RUN WITHOUT APPROVAL):**
Score the frozen **pilot** checkpoints `mm_A_s0/ckpt_final.pt` and `mm_Bh_s0/ckpt_final.pt` directly through the **Stage 1** evaluator `q1.eval_uncertainty` on `VERDICT` (at `--starts pilot` and `--starts q1`, `real_only=True` by default):

```bash
PY=/home/aarnav/attjep/.venv/bin/python
JUDGE=/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt
for V in A Bh; do
  for ST in pilot q1; do
    $PY -m q1.eval_uncertainty \
      --ckpt /home/aarnav/attjep/runs_mm/mm_${V}_s0/ckpt_final.pt \
      --variant "$V" --mode det --judge "$JUDGE" \
      --split verdict --starts "$ST" --max_futures 160 \
      --out /tmp/carbon/pilot_${V}_via_q1eval_verdict_${ST}.json
  done
done
```

**How it decides cleanly:**
- **If pilot `mm_Bh_s0` beats pilot `mm_A_s0` by `~2.0–2.7 pp` raw / `~4.0–4.8 pp` balanced on `verdict` (`--starts pilot` and `--starts q1`) inside `q1.eval_uncertainty`:** every Stage 1 evaluation component (`VERDICT` split, `T0S_Q1` starts, `long_term` `bal_acc`, `q1/sample.py` `real_upto` masking, `Q1WorldModel` forward path) is exonerated 100%, proving the Stage 1 `Bh` flatline comes **entirely from Stage 1's training objective (`q1/train.py`)**.
- **If pilot `mm_Bh_s0` also collapses to `mm_A_s0` inside `q1.eval_uncertainty` on `--starts pilot`:** there is a hidden evaluation/data discrepancy on `VERDICT` despite passing static and CPU checks. (Even cheaper 4-minute variant: run on `--split tune` first, `2.0 + 2.2 = 4.2 min`.)

---

## (d) Verdict

- **Verdict:** **Real finding** caused by Stage 1's training-objective design (`L_rec + 0.01 * L_pred` with zero pixel loss on predicted codes, `0.3×` encoder LR, and stop-grad 4-step rollouts in `det` and `diff`, compounded in `diff` by noisy EDM denoising under-utilizing imperfect memories across *both* `Geom diff` and `Bh diff` relative to a much stronger 16-sample majority-vote `A diff` baseline) — **not a code bug** and **not a measurement/split artefact**.
- **Confidence:** **High (90%).** All 5 `Bh` training/evaluation invariants were verified analytically, on CPU, and in the 50k logs/checkpoints; `verdict_pilot` rules out start/metric artefacts; `Bh` measurably wins `val.loss_pred` and `h1–10` free-run accuracy in both modes before pure-imagined window drift (`h > 16`) sets in; and `Geom diff` + the committed picker-swap diagnostics independently exhibit the exact same non-utilization of imperfect memories in `diff` mode.
- **What evidence would change this verdict:**
  1. If the 17-minute cross-evaluation in **(c)** failed to reproduce pilot `mm_Bh_s0 > mm_A_s0` (`+2.5 pp` raw / `+4.5 pp` bal) on `VERDICT --starts pilot`, the verdict would flip immediately to **evaluation/split artefact or bug**.
  2. Conversely, if an ablation training `Q1WorldModel("Bh", "det")` with unstopped rollout gradients (`L >= 16` or end-to-end decoder loss / `1.0×` encoder LR) restored `Bh det > A det` at `h26–100`, or if training `diff` with window-dropout / memory-reliance curriculum (`H2` candidate in `PLAN_Q1_uncertainty.md:114`) lifted both `Geom diff` and `Bh diff` toward `D diff` (`78.9%`), that would constructively confirm the exact sub-mechanism within the Stage 1 objective.
