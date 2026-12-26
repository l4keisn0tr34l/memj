# Proposal (Do Not Run Yet): Longer Training Rollouts (`rollout_len > W`) & Post-Seed-0 Pose Framing

*Status: **PROPOSAL ONLY — NOT STARTED.** Queued as the primary next-stage methodological candidate after the Seed-0 + `Geom` + `MapProbe` + `λ = 0.01` validation package is reviewed.*

---

## 1. Scientific Problem & Direct Empirical Evidence

### Why current training (`rollout_len = 4 < W = 16`) starves selective memory of task gradient
In [pilot_mm/train.py](file:///home/aarnav/attjep/pilot_mm/train.py#L28-L33), every training step optimizes:
- **128 teacher-forced (1-step) targets** per trajectory (`1,024` frames/step across `B = 8` trajectories), plus
- **16 four-step (`L = 4`) rollouts** per trajectory (`512` frames/step; `1,536` decoded frames/step total), with local attention window **`W = 16`**.

Our Seed-0 Memory Maze 9×9 audit ([results/mm_test_table.md](file:///home/aarnav/attjep/results/mm_test_table.md)) exposed a striking mismatch between **short-horizon (in-window) supervision** and **long-horizon (`h > W`) free-running**:

| Variant | One-Step TF (`memory` tiles, %) | 50k `val loss_tf` | 50k `val loss_ro` (`L=4`) | **100-Step Free-Run (`h 1–100`, %)** | **Free-Run `h 51–100` (%)** | **Free-Run Pixel MSE** |
|---|---:|---:|---:|---:|---:|---:|
| **`A` (window `W=16`, no memory)** | `79.6%` | `~0.00109` | `~0.00160` | `78.1%` | `76.9%` | `0.0167` |
| **`Bc` (no-pose scorer)** | `80.0%` (`+0.4`) | `~0.00108` | `~0.00155` | `79.9%` (`+1.8`) | `78.5%` (`+1.6`) | `0.0172` |
| **`B` (pose scorer)** | `80.3%` (`+0.7`) | `~0.00107` | `~0.00152` | `80.7%` (`+2.6`) | `79.0%` (`+2.1`) | `0.0155` |
| **`D` (oracle retrieval)** | **`81.5%` (`+1.9`)** | **`0.00102`** | **`0.00142`** | **`87.9%` (`+9.8`)** | **`87.7%` (`+10.8`)** | **`0.0053` (`3.1×` lower)** |

**Three mechanistic consequences of `L = 4 < W = 16`:**
1. **Real-window shielding (`12–15 / 16` window tokens are still real `z`):** At 5 Hz continuous 3D motion, 4 steps (`0.8 s`) barely leaves the corridor already visible in the `12–15` real encoder frames remaining inside the `W = 16` window. Even oracle `D` improves 1-step `memory`-tile accuracy by only `+1.9 pp` and `val loss_tf` by only `~6%`. External memory is nearly redundant throughout `i = 0..3`, giving `qnet`/`knet` weak end-to-end credit assignment (`H_norm = 0.84` for `B`, `0.92` for `Bc`).
2. **Never training in the pure-imagination window regime (`i >= W`):** At test time, for **84% of the 100-step rollout (`h = 17..100`)**, **0 of the 16 window tokens are real encoder latents**—all 16 are self-generated `z-hat`. During training (`L = 4`), the predictor and scorer **never once experience an all-`z-hat` window**!
3. **Training the scorer directly against `z-hat` query drift:** Our TF-vs-FR tie-aware rank audit proved `B` (`57.0% → 31.6%` Top-8) and `Bc` (`44.5% → 19.3%` Top-8) already know how to retrieve reasonably well from real `z_t`, but degrade rapidly as `z-hat_t` drifts over `h = 1..25`. Extending training rollouts to **`L = 24` or `L = 32` (`> W = 16`)** forces `qnet(z-hat_{s+i})` at steps `i = 16..L-1` to retrieve sharp pre-rollout real memories `< s` using **drifted multi-step `z-hat` queries**—directly aligning the training objective with free-run evaluation without using any simulator labels!

---

## 2. Exact Compute & VRAM Analysis (`RTX 3060 Ti 8 GB` vs. `48/80 GB`)

### Why naive `nR = 16, L = 24–32` unchunked OOMs on 8 GB
In [pilot_mm/train.py](file:///home/aarnav/attjep/pilot_mm/train.py#L86-L95), the rollout loop expands `Hr = H[rows]` to `[B * nR, T, DZ] = [128, 1001, 256]` (`65.6 MB` in bf16) and at **every** rollout step `i = 0 .. L - 1`:
1. Clones `Hr` (`65.6 MB` per step `i`),
2. Runs `pred.emb(Hr, Ar, Pr)` (`[128, 1001, 192]` = `49.2 MB`), `pred.mem_z(Hr)` (`49.2 MB`), and `knet(...)` (`16.4 MB`) across all `1,001` time steps,
3. Runs 4-layer window+cross-attention (`W = 16, k = 9`) and `MMDecoder` (`[128, 64, 64, 3]`, ~45 MB activations per step).

Measured baseline at `nR = 16, L = 4` ([results/mm_timing.json](file:///home/aarnav/attjep/results/mm_timing.json)):
- Available PyTorch VRAM on RTX 3060 Ti: **`7,126 MiB` free** (`8,192 MiB` total).
- `B` (`nR = 16, L = 4`, 1 chunk): **`5,638 MiB` peak alloc / `5,724 MiB` peak reserved**, `0.338 s/step` (`4.7 h` / 50k steps).
- `Bc` / `Bh_hard` (`nR = 16, L = 4`, 1 chunk): **`5,230 MiB` peak alloc / `5,344 MiB` peak reserved**, `0.334 s/step`.
- Naive unchunked `nR = 16, L = 24` adds `20` sequential steps × `~225 MB/step` of retained autograd activations (`~4.5 GB`), pushing peak VRAM to **`~10.2 GB` (`~12.0 GB` at `L = 32`) → guaranteed OOM on 8 GB** without either iso-frame budgeting or exact chunking/checkpointing.

---

### Option 5A (Recommended for 8 GB GPU): Iso-Decoded-Frame Budget (`nR = 2, L = 32` or `nR = 3, L = 24`)
Keep total decoded frames per optimizer step **constant** (`1,536` frames/step = `1,024` TF + `512` RO) by trading redundant 4-step rollout starts (`16`/traj) for deep rollouts that cross `W = 16`:

| Configuration | TF / traj | Rollout `nR × L` / traj | Total Decoded / Step | Steps `> W=16` (`100% z-hat` window) | Peak Reserved VRAM (`B` / `Bc`, 1 chunk) | Est. Step Time (`B` / `Bc`) | 50k Wall-Clock (`B` / `Bc` vs `Bh`) |Fits 8 GB? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Current Baseline** | `128` | `16 × 4 = 64` | `1,536` | **`0%`** (`0 / 512`) | `5.72 / 5.34 GiB` | `0.34–0.37 s` | `4.7–5.2 h` (`Bh`: `8.5 h`) | Yes (1 ch; `Bh` 4 ch) |
| **Iso-Frame `L = 24`** | `128` | **`3 × 24 = 72`** (`24` rows) | `1,600` (`+4%`) | **`33%`** (`192 / 576`, `h=17..24`) | **`~5.8–6.1 GiB`** | `~0.39–0.43 s` | **`~5.5–6.0 h`** (`Bh`: `~9.6 h`) | **Yes** (1 ch; `Bh` 4 ch) |
| **Iso-Frame `L = 32`** | `128` | **`2 × 32 = 64`** (`16` rows) | **`1,536` (`0%`)** | **`50%`** (`256 / 512`, `h=17..32`) | **`~5.6–5.9 GiB`** | `~0.38–0.42 s` | **`~5.3–5.8 h`** (`Bh`: `~9.4 h`) | **Yes** (1 ch; `Bh` 4 ch) |

*Why Iso-Frame `L = 32` (`nR = 2`) fits in ~5.8 GiB unchunked:* Each rollout step has `B * nR = 16` rows instead of `128` (`8×` smaller `[16, 1001, *]` tensors = `8.2 MB`/clone instead of `65.6 MB`), so `32` steps × `16` rows = **`512` row-steps — identical total activation memory to `4` steps × `128` rows (`512` row-steps)**! And if any peak spike exceeds `6.6 GiB`, `loss_backward_exact(chunks=2)` drops peak VRAM below `4.2 GiB` with **bit-identical gradients**.

*(Free math-identical speedup if adopted: inside `WindowPredictor.features`, embedding only the `W = 16` window indices `idx` for `X` rather than all `T = 1,001` steps saves `31 × [16, 1001, 192]` redundant linear/pose projections per rollout step while producing bit-identical outputs and gradients.)*

---

### Option 5B (Heavy Budget — Best for Arsh's 48/80 GB GPUs, or Chunked on 8 GB): `nR = 8, L = 24–32`
If we want *more* rollout starts per trajectory alongside `L > W` (e.g. `nR = 8, L = 24` → `1,536` RO frames + `1,024` TF frames = `2,560` frames/step):
- **On 8 GB RTX 3060 Ti:** Requires `loss_backward_exact(chunks=4, ckpt=True)` → peak VRAM **`~4.6–5.2 GiB`** (safe), step time **`~0.95–1.15 s/step` (`~13–16 h` per 50k run for `B`/`Bc`; `~22 h` for `Bh`)**.
- **On Arsh's 48 / 80 GB GPU (A6000 / A100):** Runs unchunked (`chunks=1, ckpt=False`) at **`~10–13 GiB` VRAM** and **`~0.22–0.30 s/step` (`~3.1–4.2 h` per 50k run)**.

---

### Proposed Controlled Test & Falsification Criteria (When Approved)
1. **Fast 2D Grid pre-check (~2.5 h total, 3 seeds) OR Memory Maze Seed-0 check (`A, B, Bc` [+ `Bh`]):**
   - Compare **Iso-Frame `nR = 2, L = 32`** against baseline **`nR = 16, L = 4`** at the exact same decoded-frame budget (`1,536` frames/step), learning rate, and 50k steps.
2. **Diagnostic question to answer (separating two mechanisms):**
   - Does `L = 32 > W = 16` (a) **sharpen teacher-forced retrieval** (higher TF tie-aware Top-8 recall & lower `H_norm` because steps `17..32` genuinely need external memory), (b) **reduce free-run query drift collapse** (smaller TF → FR Top-8 drop because `qnet` and `head` are trained through 32 steps of self-fed `z-hat`), or both?
   - **Ablation:** `L = 32` with truncated gradient (`z-hat.detach()` at `i = 4` vs full BPTT through `i = 0..31`) cleanly separates multi-step latent stabilization from simply exposing the scorer to `i > 16` states.

---

## 3. Open Framing Decision for After Seed 0: The "Pose-Free Claim" Asymmetry

### The architectural reality in the current codebase
In [pilot/models.py](file:///home/aarnav/attjep/pilot/models.py#L234-L295) (shared by grid and Memory Maze):
- **`B` (learned with pose):** Ground-truth `pose = (agent_pos, agent_dir)` enters:
  1. Window tokens `X_t = emb.z(z_t) + emb.a(a_t) + emb.pose(P_t)`,
  2. Scorer query & keys (`qnet(X_t)`, `knet(mem_z(z_j) + emb.pose(P_j))`), and
  3. Retrieved memory tokens `mtok_j = mem_z(z_j) + emb.pose(P_j) + age(t - j)`.
- **`Bc` and `Bh` ("B without pose in scorer"):** Ground-truth `pose` is removed **only from (2) `qnet` and `knet`**, while **still entering (1) window tokens `X_t` and (3) retrieved memory tokens `mtok_j`** (including true future ego-poses `P_{t0+i}` during free-running!).

### Why this matters for paper framing (ICLR Workshop → IROS / ICML)
As an **internal scientific ablation**, `Bc` and `Bh` answered a precise question: *"Does `B`'s retrieval work without pose inside the dot-product scorer?"*
However, as an **external paper claim**, calling `Bc`/`Bh` "pose-free retrieval" creates an immediate reviewer objection:
> *"If exact ground-truth `(x, y, θ)` is already available at every test step for `X_t` and `mtok_j`, why not pass it to the picker—especially since a zero-parameter causal frustum heuristic (`Geom`) gets `77.4%` joint coverage from that same `(x, y, θ)` without suffering `z-hat` query drift? Conversely, if pose is NOT available at test time, `X_t` and `mtok_j` cannot receive ground-truth pose either."*

### Three clean framing options to choose between after Seed 0 + `Geom` + `MapProbe` finish
1. **Option F1 — Truly Pose-Free Visual World Model (Strongest ICML / ICLR-Workshop alignment):**
   - Remove `agent_pos, agent_dir` from the **entire** world model (`X_t`, `mtok_j`, and `qnet/knet` — observations + actions only, matching published Memory Maze / Dreamer / S4WM protocols!), keeping ground-truth pose strictly inside the frozen evaluation `Judge` and `MapProbe`.
   - Test `A_nopose`, `E-real_nopose`, `Bc_full_nopose`, `Bh_full_nopose` (+ `L = 32` / self-distillation), with `B` and `D` retained as privileged-pose upper references.
2. **Option F2 — Noisy / Action-Integrated Odometry (Strongest IROS / Robotics alignment):**
   - Replace ground-truth global pose with action-integrated dead-reckoning (which accumulates realistic drift over 500–1,000 steps). Under odometry drift, pure geometric lookup (`Geom`) and pose-indexed retrieval (`B`) fail on long loop closures, creating a natural, realistic regime where **visual content retrieval (`Bc`/`Bh`) re-anchors drifted odometry**.
3. **Option F3 — Privileged-Pose Training → Pose-Free Deployment:**
   - Use ground-truth pose (or `D`/`Geom`/`xattn` teacher) *only during training* to distill a content scorer + pose-free predictor that runs from `(images, actions)` alone at test time (obeying the rule that simulator map/visibility labels are never used if distilling from pose-only `Geom`/`xattn`).
