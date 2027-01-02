# Carbon Review — Task 2: LoopNav Stage 2a Spec Draft v2 (`SPEC_stage2a_loopnav_pipeline_check.md`)

**Reviewed file:** `origin/loopnav-spec-draft:plans/SPEC_stage2a_loopnav_pipeline_check.md` (`1527326`, 79 lines, DRAFT v2).  
**Checked against:** `origin/q1-uncertainty:plans/PLAN_Q1_uncertainty.md` (`b19cde9`, v2 final) and live PC constraints (`C:` free measured via `os.statvfs("/mnt/c")` on 2 Jan 2027 = **`31.94 GiB`**).

**Overall assessment:** **DO NOT RUN AS WRITTEN — revise first.** The staging structure (hard disk rules → discovery stop → 4-village streaming reduction → pose-only answer key + eye check → server projection) is sound, and **the discovery stop is in the right place**, but Draft v2 contains **3 concrete bugs/contradictions**, **3 disk-safety holes** on a drive with only `6.94 GiB` margin above the `25 GiB` floor, **3 silent plan/leakage gaps** (including potential `VERDICT` leakage and missing in-window exclusion), **1 major 3D geometry flaw in the answer key**, and **3 server-scaling gaps** that would force a rewrite on Arsh's server (`6–9 Jan`). Exact drop-in text edits are provided in Section 7.

---

## 1. Concrete Mistakes & Internal Contradictions

1. **M1 — Step 1.3 vs Step 1.4 contradiction (cannot inspect both `ABA` and `ABCA` from one archive):**
   - `§1.3` (line 29) notes that *"archives are per biome and per loop type (separate tars under `ABA/` and `ABCA/`)"*.
   - `§1.4` (line 30) says *"download **one** archive (the smallest) there"*, then line 34 requires *"one ABA and one ABCA example printed in full (first 30 ticks + boundary ticks)."*
   - If `ABA/` and `ABCA/` are separate tars, one archive contains only `ABA` **or** `ABCA` — never both. Moreover, `ABCA` has two turn boundaries (`A→B`, `B→C`, `C→A`) needed for both official `C→A` and the plan's extra `B→C→A` test (`PLAN_Q1:66, 187`), whereas `ABA` has only one. Step 1.4 must sequentially inspect **the smallest `ABA` archive and the smallest `ABCA` archive** (downloading one, streaming 1 example, deleting it, then downloading the second).
2. **M2 — `ceil(b / 4)` boundary mapping off-by-one when `b` is an inclusive turn-point frame (`§2`, line 44):**
   - Kept frames correspond to original frames `0, 4, 8, ..., 4t`. In our rollout convention (`q1/sample.py`), imagination start `t0` means kept frames `0 .. t0 - 1` are **shown** and kept frames `t0, t0 + 1, ...` are **imagined** (with `actions[t0 - 1]` spanning ticks `4(t0 - 1) .. 4t0 - 1` to predict frame `4t0`).
   - If JSON boundary `b` is the **first imagined original frame** (exclusive end of shown prefix: `0 .. b - 1` shown), then `t0 = ceil(b / 4)` is exact (`4(t0 - 1) <= b - 1 < 4t0`).
   - **However**, if JSON boundary `b` marks the **turn-point frame `B` or `C` itself** (inclusive end of `A→B` or `A→B→C`: `0 .. b` shown, imagination predicts frames strictly after reaching `B`/`C`), then whenever `b = 4k` (25% of arbitrary indices, and **nearly 100% of integer-second segments at 20 FPS** since `20 = 4 × 5`), `ceil(4k / 4) = k` classifies the turn-point frame `orig = 4k` itself as **imagined** instead of **shown**, stripping the turn-point view from conditioning! For an inclusive last-shown frame `b_incl`, the exact mapping is `t0 = floor(b_incl / 4) + 1`. Line 44 must distinguish `b_first_imagined` (`ceil(b / 4)`) from `b_last_shown` (`floor(b / 4) + 1`) based on Step 1.4's JSON definition.
3. **M3 — Split worktree vs venv/data/manifest paths (`§0.5` lines 16, 18 vs `§2` lines 45–47):**
   - `§0.5` puts Stage 2a in `/home/aarnav/attjep-loopnav` (branch `loopnav-stage2a`) and forbids touching Memory Maze / frozen pilot state, yet puts `.venv_loopnav` and `data_loopnav/check/...` inside `/home/aarnav/attjep/` (the frozen `pilot-v1` worktree), while lines 46–47 write relative paths `data_loopnav/check/manifest.json` and `logs_loopnav/disk.log` (which resolve inside `/home/aarnav/attjep-loopnav/`, separating `manifest.json` from the `.npz` files). Put `.venv_loopnav`, `data_loopnav/check/`, and `logs_loopnav/` consistently under `/home/aarnav/attjep-loopnav/` (gitignored).

---

## 2. Disk-Safety Holes (`C:` Currently Has Only `31.94 GiB` Free)

Measured today via `os.statvfs("/mnt/c")`, `C:` has **`31.94 GiB` free** — leaving only **`4.94 GiB` above the `27 GiB` pre-download guard** and **`6.94 GiB` above the `25 GiB` hard floor**:

1. **D1 — Budget collision with `~5 GB` archive cap & no live watchdog (`§0.1` line 11, `§1.3` line 29):**
   - After creating `.venv_loopnav` (`~0.35–0.8 GiB`) and accumulating `1–3 GiB` of reduced WSL `.npz` files across 8 archives (4 villages × `{ABA, ABCA}`), `C:` free drops to `~28.1–30.5 GiB`. Any `3.5–5 GB` archive allowed by `§1.3` would fail `projected >= 27 GiB` mid-run or breach `25 GiB` if any transient temp file is written. Tighten per-archive size in Stage 2a to **`<= 2.5 GiB`** without explicit user approval, and run `q1/disk_watchdog.sh` (at `--min-free-gib 25.0`) continuously alongside every download/reduction process.
2. **D2 — Silent `/tmp` (`ext4.vhdx`) bloat when decoding video from streamed tars (`§0.2` line 12, `§1.4` line 30, `§2` line 41):**
   - `cv2.VideoCapture` cannot read a Python `tarfile.ExFileObject` stream (it requires a filesystem path), `MP4` files with trailing `moov` atoms require seeking, and random seeking inside `tarfile.open(..., "r:gz")` either fails or re-decompresses from byte 0. If an implementer spools each `.mp4` to `tempfile.NamedTemporaryFile()` (default `/tmp`, inside WSL's non-shrinking `ext4.vhdx`!), `ext4.vhdx` permanently grows by the unpacked video peak.
   - **Fix:** open tars sequentially with single-pass `tarfile.open(path, mode="r|*")`, read each loop's `.mp4` and `.json` bytes into **in-memory `io.BytesIO`** (`~1–10 MB` per loop in RAM, zero disk writes), decode frames in memory via **PyAV (`av.open(BytesIO)`)**, resize with `cv2.resize(..., interpolation=cv2.INTER_AREA)` from `opencv-python-headless`, and export `TMPDIR=/mnt/c/.../loopnav_tmp/tmp` so no library can write temp files to WSL `/tmp`.
3. **D3 — Incomplete Hugging Face (`hf_xet`) and `pip` cache isolation + post-stage WSL cleanup (`§0.5` lines 16–17):**
   - Recent `huggingface_hub` (`>= 0.30`) uses **Xet chunk caching (`hf_xet`)**, writing multi-GB chunks under `HF_XET_CACHE` / `~/.cache/huggingface/xet` even when `HF_HUB_CACHE` is set, and `hf_hub_download(..., local_dir=...)` creates `<local_dir>/.cache/huggingface/download/*.incomplete` sidecars that must be deleted with each archive. Likewise, `pip install` without `--no-cache-dir` writes `~300–500 MB` of wheels permanently into WSL `~/.cache/pip`.
   - **Fix:** export `HF_HOME`, `HF_HUB_CACHE`, `HF_XET_CACHE`, `XDG_CACHE_HOME`, and `TMPDIR` to the Windows temp folder; set `HF_HUB_DISABLE_XET=1` and `PIP_NO_CACHE_DIR=1`; install `opencv-python-headless` (keeping `.venv_loopnav < 400 MB`); wipe `<win_temp>/.cache` after each archive; and assert `du -sb ~/.cache` is **unchanged (`0` bytes added)** after venv setup and after every archive. Also note whether `data_loopnav/check/` stays on the PC after Stage 2a (`1–3 GiB` permanently in `ext4.vhdx`); cap total reduced WSL output in Stage 2a at **`<= 1.5 GiB`** (stop-and-ask above `1.5 GiB`).

---

## 3. Silent Plan Deviations & `VERDICT` Leakage Risks

1. **S1 — Missing `TUNE / VERDICT` split of LoopNav validation (`PLAN_Q1:135, 136, 168` vs `SPEC_stage2a:5, 29, 57, 78`):**
   - `PLAN_Q1:135` mandates: *"Memory Maze reuses the pilot's frozen 100 / 400 / 1,000 split; **LoopNav divides its validation split the same way** and keeps its test split. Decisions use the verdict split only."* (`1:4` of `1,920` val loops = **`384 TUNE / 1,536 VERDICT`**.)
   - Draft v2 never defines `TUNE` vs `VERDICT`. If Step 1.3 picks 2 validation villages that land in `VERDICT`, and Step 3 / Open Question 2 inspects 40 loops from them to adjust `R` or tighten overlap thresholds (`PLAN_Q1:168`), **`VERDICT` is leaked**.
   - **Fix:** Step 1.2 must deterministically generate and hash `configs/loopnav_val_tune_verdict_split.json` (`seed = 42`, 1:4 `TUNE / VERDICT`, split by village if validation has `>= 5` villages, else stratified by `(biome, loop_type, radius)`). The **2 validation villages in Stage 2a and all 40 eye-check loops must come exclusively from `train` + `TUNE` (zero `VERDICT` loops touched)**, and `R` + the 3 thresholds must be frozen before any `VERDICT` archive is reduced on Arsh's server.
2. **S2 — Missing in-window exclusion in the LoopNav answer key (`PLAN_Q1:18, 67` vs `SPEC_stage2a:51, 55`):**
   - `PLAN_Q1:18` states: *"H1 — retrieval sharpens where it should... **Regions still inside the 16-frame window are excluded, since the window alone settles them.**"*
   - In `SPEC_stage2a:51, 55`, `score(i) = max_{j < t0} Overlap(i, j)` maximizes over **all** shown frames `j < t0`. For the first 16 imagined frames (`i in [t0, t0 + 15]`), recently shown frames `j in [i - 16, t0 - 1]` are **still inside the 16-frame sliding window** (visible to no-memory `A` and excluded from retrieval candidates `j <= (i - 1) - 16`!). Taking `max_{j < t0}` mislabels those early frames as "long-term memory can settle it."
   - **Fix:** store **both** `score_ltm(i) = max_{0 <= j <= min(t0 - 1, i - 17)} Overlap(i, j)` (primary for H1/H2 long-term memory evaluation, plus an `in_window_settled` mask where `max_{max(0, i - 16) <= j < t0} Overlap(i, j) >= threshold`) and `score_all_shown(i) = max_{0 <= j < t0} Overlap(i, j)` (for LoopNav's full-sequence context).
3. **S3 — Missing explicit `is_open_grass_r50` flag (`PLAN_Q1:79`):**
   - `PLAN_Q1:79` requires: *"Long ABCA loops (range 50) leave the village into open grass, which the LoopNav paper notes inflates scores; **these are flagged.**"* Add explicit boolean `flag_open_grass_r50 = (path_type == "ABCA" and radius == 50)` in `manifest.json` so downstream Stage 2b evaluation reports both all-loops and `not flag_open_grass_r50` automatically.

---

## 4. Is the Discovery Stop in the Right Place?

**Yes — the stop after Step 1 (before running 4-village reduction and answer-key generation) is in the right place**, because video codec/FPS, JSON action/pose keys, action-to-frame causality timing, segment boundary semantics, FOV metadata, and biome-to-split structure are all undocumented on the dataset card.  
**Two adjustments are required inside Step 1 before stopping** so we do not need a *second* discovery stop:
1. Inspect **1 smallest `ABA` archive + 1 smallest `ABCA` archive** sequentially (fixing M1).
2. In Step 1.2 & 1.4, determine the `val.csv` biome count so `TUNE / VERDICT` (`configs/loopnav_val_tune_verdict_split.json`) can be proposed cleanly, and empirically verify **Minecraft's `(x, y, z, yaw, pitch)` sign convention** (matching forward motion `(dx, dz)` to `yaw` and vertical pixel shift to `pitch`) in the discovery report.

---

## 5. Soundness of the Answer Key (`§3`, lines 49–58)

- **What is sound:** using `(x, y, z, yaw, pitch)` while ignoring walls/buildings (matches `PLAN_Q1:52, 67, 78`); reporting **all three thresholds (`0.25 / 0.50 / 0.75`)** fixed before model results; and fixing a seeded 40-loop × 5-frame visual eye-check sample in advance.
- **What is NOT sound and must be fixed before coding:**
  1. **A1 — 2D ground-at-feet-height discretization (`§3` lines 53–54) breaks under 3D village terrain and level/upward pitch:**
     - Projecting only onto a flat 2D plane at `i`'s feet height (`y_eye - 1.62`) has two fatal flaws in Minecraft villages:
       (i) **Zero/vanishing denominator `|cells(i)|`:** every ray above the horizon (`vertical angle >= 0°`) never hits `y = y_feet`! Even at `pitch = 0°` (level gaze, `fov_v = 70°`), the entire upper half of the screen (houses, roofs, towers, trees — the main landmarks!) is ignored; when pitching upward (climbing hills/stairs or looking at buildings, e.g. `pitch <= -3° .. -35°` in Minecraft's negative-up convention), `|cells(i)| -> 0`, producing `0 / 0` `NaN`s or noisy few-cell ratios and falsely labelling overlapping building views as "cannot settle."
       (ii) **Uneven village elevation (`y_i != y_j`):** village loops traverse slopes and stairs (`Δy = 5–20` blocks), so `i`'s feet plane `y = y_i` does not even coincide with `j`'s ground plane `y = y_j`.
     - **Fix — 3D world-voxel perspective frustum:** discretize a **3D world grid** `(x, y, z)` around the loop at `1`-block (or `2`-block, verified `< 2 ms/frame`) resolution spanning `[y_min - 2, y_max + 16]` (capturing both ground and `16`-block building heights). For frame `t` with eye position `p_eye(t) = (x_t, y_t + 1.62, z_t)`, rotate `d = p - p_eye(t)` by `(yaw_t, pitch_t)` into camera coordinates `(x_cam, y_cam, z_cam)` (`+z_cam` forward, `+x_cam` right, `+y_cam` up) and test exact pinhole frustum membership:
       $$z_{\text{cam}} > 0,\quad \|d\|_2 \le R,\quad |x_{\text{cam}}| \le z_{\text{cam}}\tan(\text{fov}_h / 2),\quad |y_{\text{cam}}| \le z_{\text{cam}}\tan(\text{fov}_v / 2).$$
       Because the 3D frustum volume in camera space is invariant to pitch and elevation (`|cells(i)| > 0` constant up to grid rounding for every pitch in `[-90°, +90°]`), `|cells(i) ∩ cells(j)| / |cells(i)|` is always well-defined, symmetric in 3D world space when `y_i != y_j`, and still 100% pose-only (walls ignored).
  2. **A2 — Explicit pinhole formula for `fov_h` from `fov_v` (`§3` line 54):**
     - Write out $\text{fov}_h = 2\arctan(\tan(\text{fov}_v / 2) \times 16 / 9)$ (`= 102.45°` when `fov_v = 70°`) so an implementer does not write `70° * 16 / 9 = 124.44°` (`22°` error) or test independent spherical angles instead of tangent planes.
  3. **A3 — Separate answer-key arrays for `ABCA official` (`C→A`) vs `ABCA extra` (`B→C→A`) (`§3` line 51):**
     - On `C→A`, `ABCA official` conditions on `A→B→C` (`j < t0_C`), whereas `ABCA extra` conditions only on `A→B` (`j < t0_B`). Store separate per-regime score arrays (`aba_B2A`, `abca_official_C2A`, `abca_extra_BC2A`), each with `score_ltm` and `score_all_shown`.
  4. **A4 — Pre-registered eye-check rubric & rule for Open Question 2 (`§3` lines 56–57, `§7` line 78):**
     - Draw the 40 loops strictly from `train + TUNE` (`20 train + 20 TUNE`, stratified across `ABA` / `ABCA official` / `ABCA extra`). Pre-register `R = 32` (unless Step 1.4 finds a smaller recorded render distance in JSON) and thresholds `(0.25, 0.50, 0.75)`; only revise them before `VERDICT` reduction if eye-check agreement at `0.50` falls below `75%` (recording the change in `PLAN_Q1_uncertainty.md` per its "No silent changes" rule).

---

## 6. Gaps That Would Cause Rework on Arsh's Server (`6–9 Jan`, `774 GB` → `~80 GB`)

1. **G1 — Action-to-frame offset `delta` & yaw-conservation unit test (`§1.4` line 33, `§2` line 42, `§4` line 62):**
   - Parameterize the 4-tick action slice for kept frame `t` as `raw_actions[4*t + delta : 4*t + 4 + delta]` (`delta in {0, 1}` locked from Step 1.4; recall Memory Maze required `delta = 1`), and assert in `§4` / reduction that `wrap180(pose[t + 1].yaw - pose[t].yaw)` matches `sum(actions[t, :, yaw_idx])` on real loops (catching off-by-one tick alignment automatically).
2. **G2 — Shared geometry code for the Position-based picker (`Geom`) and Oracle (`D`) (`PLAN_Q1:52–53`):**
   - On LoopNav, **`Geom` uses the exact same `(pos, yaw, pitch)` camera-view overlap** (`PLAN_Q1:52`) to pick `k = 8` causal memories (`j <= t - W`) for every kept frame `t` across all `17,280` train+val loops, and `D` picks past frames closest to the true next frame (`PLAN_Q1:53`). Factor the 3D frustum overlap module in Stage 2a so it also outputs causal `geom_idx [T, 8]` (greedy set-cover / top-8 overlap, matching `pilot_mm/geom.py`) and measure its runtime per loop now, avoiding a second pass over `17,280` loops on Arsh's server.
3. **G3 — Pickle-free `.npz` schema, idempotent resume, and decomposed server timing (`§2` lines 45–46, `§5` line 69):**
   - Do **not** pass a Python `dict` `meta` into `np.savez_compressed` (creates a pickled `object` array requiring `allow_pickle=True` in every DataLoader worker). Store only numeric tensors (`allow_pickle=False` enforced in `§4` round-trip test!) and keep string metadata in `manifest.json`.
   - Write every `.npz` atomically via `<name>.tmp.npz` + `os.replace`, support `--resume` skipping archives/loops whose `sha256` already matches `manifest.json`, add `--workers` multiprocessing per archive (default `1–2` on PC, `8–16` on Arsh's server), and benchmark **download**, **PyAV decode+resize**, **`savez_compressed`**, and **3D overlap + `Geom` precompute** times separately in `§5` (`savez_compressed` single-thread `zlib` can dominate CPU time on `[T, 72, 128, 3]` RGB arrays).

---

## 7. Proposed Exact Text Edits to `plans/SPEC_stage2a_loopnav_pipeline_check.md`

### Edit 1 — `§0` Hard constraints (lines 11–18): disk floor, archive/output caps, watchdog, Xet/pip/tmp isolation, and worktree paths
Replace lines 11–18 with:
```markdown
1. **C: must keep ≥ 25 GiB free at all times** (user's floor; measured with `os.statvfs("/mnt/c")` as in `q1/disk_watchdog.sh`; current free space is ~31.9 GiB). Run `q1/disk_watchdog.sh --min-free-gib 25.0` continuously during every download and reduction command. Before each download: projected free after download + reduction must be ≥ 27 GiB, and no single archive in Stage 2a may exceed **2.5 GiB** (or cumulative reduced WSL output exceed **1.5 GiB**) without stopping and asking first.
2. **The WSL disk never gives space back.** Raw archives therefore go to a **Windows temporary folder** `<WIN_TMP>` (path confirmed by the user before any download), are streamed sequentially in memory (`tarfile.open(..., mode="r|*")` + `io.BytesIO` + PyAV — **never** unpacked and **never** spooled to `/tmp`), and are deleted together with `<WIN_TMP>/.cache` immediately after reduction and verification. Export `TMPDIR="<WIN_TMP>/tmp"` (`TEMP`, `TMP` likewise) so no library writes temp files to WSL `/tmp`.
3. **One archive at a time.** Download → reduce (atomic `.tmp.npz` → `os.replace`) → verify → delete archive & `<WIN_TMP>/.cache` → log `C:` free & `~/.cache` size → next.
4. **Test and VERDICT villages are never downloaded or inspected** in this stage. Validation loops inspected or reduced in Stage 2a come strictly from the `TUNE` portion of `configs/loopnav_val_tune_verdict_split.json` (defined in Step 1.2).
5. Do not touch Memory Maze data, `/home/aarnav/attjep` (frozen pilot worktree), `q1/` frozen scoring files, `runs_q1/`, `results_q1/`, or any running job.
   **Git & paths:** work on branch `loopnav-stage2a` created from `q1-uncertainty`, in worktree `/home/aarnav/attjep-loopnav` (do not switch branches in `/home/aarnav/attjep-q1`). Keep `.venv_loopnav`, `data_loopnav/check/`, and `logs_loopnav/` inside `/home/aarnav/attjep-loopnav/` (all gitignored).
   **Separate venv & pip cache:** do not install anything into `/home/aarnav/attjep/.venv`. Install LoopNav tools (`huggingface_hub`, `av`, `opencv-python-headless`, `numpy`) into `/home/aarnav/attjep-loopnav/.venv_loopnav` using `PIP_NO_CACHE_DIR=1 pip install --no-cache-dir`; record exact package versions. Ask first if `.venv_loopnav` would exceed ~500 MB.
   **Hugging Face & Xet cache:** export `HF_HOME="<WIN_TMP>/hf"`, `HF_HUB_CACHE="<WIN_TMP>/hf/hub"`, `HF_XET_CACHE="<WIN_TMP>/hf/xet"`, `XDG_CACHE_HOME="<WIN_TMP>/xdg"`, and `HF_HUB_DISABLE_XET=1`; download with `local_dir="<WIN_TMP>/dl"`. Record `du -sb ~/.cache` before and after venv creation and each archive, asserting **0 bytes growth** inside WSL `~/.cache`.
```

### Edit 2 — `§1` Discovery (lines 28–35): `TUNE/VERDICT` split proposal, sequential `ABA` + `ABCA` archive check, and Euler sign verification
Replace lines 28–35 with:
```markdown
2. From the manifests (`train.csv`, `val.csv`, `test.csv`): is the split **by village (biome)**, i.e. does any biome appear in more than one split, and how many distinct biomes exist in `val.csv`? Count ABA/ABCA loops per split and per radius; confirm 15,360 / 1,920 / 1,920 (plan v2) and report any mismatch. Propose the deterministic 1:4 `TUNE` (384) / `VERDICT` (1,536) split of `val.csv` (`seed = 42`, matching `PLAN_Q1_uncertainty.md` Rigour: by biome if `val.csv` has ≥ 5 balanced biomes, else stratified by `(biome, loop_type, radius)`), to be frozen at `configs/loopnav_val_tune_verdict_split.json`.
3. The card says archives are **per biome and per loop type** (separate tars under `ABA/` and `ABCA/`), so each village has two archives. Pick **2 training villages and 2 `TUNE` validation villages** (never `VERDICT`) with the smallest combined ABA + ABCA archive size (report all sizes; total well under 15 GiB, no single archive > 2.5 GiB without asking).
4. **After the user has confirmed `<WIN_TMP>`**, sequentially inspect **two** smallest archives — **one `ABA` and one `ABCA`** (download `ABA` → stream 1 member pair in memory → delete archive & `<WIN_TMP>/.cache` → repeat for `ABCA`). Report:
   - video: container/codec, resolution, fps, frame count (via PyAV on `io.BytesIO` — no temp file on WSL);
   - JSON: full key list and structure; per-tick fields for **actions** (names, types, ranges), **position** (x, y, z), **yaw**, **pitch**; **Euler sign convention** (empirically match forward motion `(dx, dz)` to `yaw` and vertical image shift to `pitch`); any field marking **A/B/C segment boundaries** (and whether a boundary index `b` is the last shown frame or first imagined frame); any FOV / render-distance camera setting;
   - alignment & timing convention: does the JSON have 1 entry per video frame? Does the action at tick `k` cause the transition `frame k → frame k+1` (`delta = 0`) or is it logged on the resulting frame (`delta = 1`)? Prove it by matching `pose[k+1].yaw - pose[k].yaw` and visual turn onset against the camera-turn action column;
   - one ABA and one ABCA example printed in full (first 30 ticks + all segment boundary ticks).
5. Write `reports/loopnav_discovery.md` and STOP for Carbon + user review before freezing `configs/loopnav_val_tune_verdict_split.json` and running Section 2.
```

### Edit 3 — `§2` Reduction (lines 42–47): parameterized `delta`, exact inclusive/exclusive boundary rule, pickle-free `.npz`, `r50` flag, and server-ready resume/workers
Replace lines 42–47 with:
```markdown
- **Actions:** for kept frame `t` (original frame `4t`), slice the **4 causal ticks `raw_actions[4*t + delta : 4*t + 4 + delta]` in order, not summed** (`delta ∈ {0, 1}` fixed from Step 1.4 so `actions[t]` causes `4t → 4(t+1)`) → `float32 [T, 4, A]` (discrete buttons as 0/1, camera turns as raw degrees). Pad and set `action_mask` (`bool [T, 4]`) `False` where `4*t + j + delta` exceeds available ticks (including the final kept frame).
- **Pose:** `float32 [T, 5]` = `(x, y, z, yaw, pitch)` at each kept frame `4t` (raw units; yaw wrap-around handled via sin/cos in the model).
- **Segments:** kept-frame start/end indices defining imagination starts `t0` (where kept frames `0 .. t0 - 1` are shown and `t0 .. T - 1` are imagined) for `ABA` (`t0_B`), `ABCA official` (`t0_C`, `A→B→C` shown), and `ABCA extra` (`t0_B`, `A→B` shown). **Exact mapping rule:** if original boundary `b` is the **first imagined frame** (`0 .. b - 1` shown), `t0 = ceil(b / 4)`; if `b` is the **turn-point frame included in the shown prefix** (`0 .. b` shown), `t0 = floor(b / 4) + 1` (so the turn-point frame is never dropped when `b` is a multiple of 4). Record both original and kept indices.
- **Storage (pickle-free, atomic, resumable):** one compressed `.npz` per loop written via `<id>.tmp.npz` + `os.replace`, containing **numeric arrays only** (`allow_pickle=False`): `frames` (`uint8`), `actions` (`float32`), `action_mask` (`bool`), `pose` (`float32`), `segments` (`int32`), `geom_idx` (`int32 [T, 8]`, causal `j <= t - 16` top-8 3D-overlap picks for the `Geom` variant, `PLAN_Q1:52`), and answer-key overlap arrays from Section 3. Output under `/home/aarnav/attjep-loopnav/data_loopnav/check/{train,val_tune}/<biome>/`. Support `--workers` multiprocessing and `--resume` (skipping loops whose `.npz` sha256 matches `manifest.json`) so the exact script scales to Arsh's server.
- **Manifest:** `/home/aarnav/attjep-loopnav/data_loopnav/check/manifest.json` with per-loop `source_path`, `biome`, `split` (`train` / `val_tune` / `val_verdict`), `path_type`, `radius`, `flag_open_grass_r50` (`bool`: `path_type == "ABCA" and radius == 50`, per `PLAN_Q1:79`), `orig_frames`, `kept_frames`, `fps`, `segments`, and `.npz` `sha256`.
- **Disk log:** `C:` free (`os.statvfs("/mnt/c")`), WSL output size, and `du -sb ~/.cache` after every archive in `/home/aarnav/attjep-loopnav/logs_loopnav/disk.log`.
```

### Edit 4 — `§3` Answer key & `§4–5` Tests/Report (lines 51–69, 75–79): 3D voxel frustum, explicit `fov_h`, separate ABCA & LTM scores, `TUNE`-only eye check, and server timing breakdown
Replace lines 51–66 (and update Open Questions 2–3 at lines 78–79) with:
```markdown
For every imagined frame in each test regime — **ABA** (`t >= t0_B`, shown `j < t0_B`), **ABCA official** (`t >= t0_C`, shown `j < t0_C`), and **ABCA extra** (`t >= t0_B`, shown `j < t0_B`) — compute its **3D camera-view overlap** with shown frames from **position, yaw and pitch only** (walls and buildings ignored, as plan v2 says):

- Discretise a **3D world-coordinate voxel grid** around the loop (`[x_min - R, x_max + R] × [y_min - 2, y_max + 16] × [z_min - R, z_max + R]` at 1-block resolution, or 2-block if verified < 0.01 max score diff and needed for speed; `R = 32` blocks unless Step 1.4 records a smaller render distance). A 3D grid covering `[y_min - 2, y_max + 16]` captures both uneven hill terrain (`y_i != y_j`) and vertical building/tree landmarks above the horizon, keeping `|cells(i)| > 0` constant-scale even when pitching upward.
- For frame `t` with eye position `p_eye = (x_t, y_t + 1.62, z_t)`, rotate `d = p - p_eye` by `(yaw_t, pitch_t)` (using the verified Step 1.4 Minecraft Euler convention) into camera coordinates `(x_cam, y_cam, z_cam)` (`+z_cam` forward, `+x_cam` right, `+y_cam` up). Using vertical FOV `fov_v` (`70°` default, or JSON value from Step 1.4) and exact 16:9 pinhole horizontal FOV `fov_h = 2 * arctan(tan(fov_v / 2) * (16 / 9))` (`102.45°` at `70°`), a voxel is in view iff:
  `z_cam > 0`, `||d||_2 <= R`, `|x_cam| <= z_cam * tan(fov_h / 2)`, and `|y_cam| <= z_cam * tan(fov_v / 2)`.
- `Overlap(i, j) = |cells(i) ∩ cells(j)| / |cells(i)|`. For each regime, store **two** max-overlap scores per imagined frame `i`:
  1. `score_ltm(i) = max_{0 <= j <= min(t0 - 1, i - 17)} Overlap(i, j)` (primary for H1/H2 long-term memory, excluding shown frames `i - 16 <= j < t0` still inside the 16-frame window per `PLAN_Q1:18`, which are flagged separately by `in_window_overlap(i) = max_{max(0, i - 16) <= j < t0} Overlap(i, j)`);
  2. `score_all_shown(i) = max_{0 <= j < t0} Overlap(i, j)`.
- **Labels reported at three pre-registered thresholds (`0.25 / 0.50 / 0.75`):** "memory can settle" iff `score >= threshold`. All three are kept; none is chosen after seeing model results.
- **Check by eye (`train + TUNE` only, never `VERDICT`):** a fixed seeded sample (`seed = 20270102`) of **40 loops** (20 from the 2 `train` villages + 20 from the 2 `TUNE` villages, balanced across `ABA`, `ABCA official`, and `ABCA extra`) × 5 imagined frames (`h >= 17`) = 200 pairs. Save small side-by-side PNG contact sheets (imagined-time true frame vs argmax-overlap shown frame + `score_ltm`) in `reports/loopnav_answer_key_check/`. Record visual agreement per threshold; `R = 32` and `(0.25, 0.50, 0.75)` stay locked unless `0.50` agreement is `< 75%`, in which case STOP and ask before touching any `VERDICT` village.

## 4. Tests (CPU, must pass before the 4-village run)

- Frame subsampling: synthetic 20-fps in-memory MP4 with burned-in frame counter decoded via PyAV `BytesIO` → kept frames are `0, 4, 8, ...` and `/tmp` gains 0 bytes.
- Action grouping & causality: synthetic + discovered loop sequence → `[T, 4, A]` order preserved, nothing summed, last frame masked, and `wrap180(pose[t+1].yaw - pose[t].yaw)` matches `sum(actions[t, :, yaw_col])` (not `t-1` or `t+1`).
- Segment boundary mapping: test both `b = 4k` and `b = 4k + r` (`r ∈ {1, 2, 3}`), confirming the turn-point frame is included in `0 .. t0 - 1` when `b` is inclusive and excluded when `b` is exclusive.
- 3D overlap & `Geom` picks: synthetic cameras — identical pose → `1.0`; opposite yaw → `0.0`; far apart (`> 2R`) → `0.0`; monotone in yaw and pitch difference; **upward pitch (`+20°` above horizon) and uneven terrain (`y_j = y_i + 8` looking at shared elevated landmark) both yield non-empty `|cells(i)| > 0` and finite overlap in `(0, 1]`**; causal `geom_idx[t]` never selects `j > t - 16`.
- Round trip: write/read `.npz` with `np.load(..., allow_pickle=False)`, `sha256` matches `manifest.json`, and `--resume` skips an already-verified loop cleanly.
- Disk & cache guard: dry run refuses download when projected `C:` free < 27 GiB or archive > 2.5 GiB; mock cache check fails if `~/.cache` grows by > 0 bytes.
```
*(And in `§5` line 69, report decomposed timings — **download MB/s**, **PyAV decode+resize ms/loop**, **`savez_compressed` ms/loop**, and **3D overlap + `Geom` ms/loop** — so Arsh's server wall time for `17,280` loops is projected per bottleneck.)*
