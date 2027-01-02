# SPEC — Stage 2a: LoopNav pipeline check on the PC (4 villages)

**Status:** DRAFT v2 (Claude, 1 Jan 2027; v2 fixes found in self-review) for Carbon review. Nothing in this spec runs until the user approves it.
**Plan reference:** `plans/PLAN_Q1_uncertainty.md` (v2): "LoopNav preprocessing", "Benchmarks and answer keys", timeline row "LoopNav pipeline and answer-key check (4 villages), 30 Dec – 5 Jan, PC".
**Goal:** build and verify the LoopNav data pipeline and the answer key on 2 training + 2 validation villages, so the full download and reduction on Arsh's server (6–9 Jan) is a run of tested code. **No model training in this stage.**

---

## 0. Hard constraints (apply to every step)

1. **C: must keep ≥ 25 GiB free at all times** (user's floor; measured with `os.statvfs("/mnt/c")` as in `q1/disk_watchdog.sh`). Before each download: projected free after download + reduction must be ≥ 27 GiB, else STOP and ask.
2. **The WSL disk never gives space back.** Raw archives therefore go to a **Windows temporary folder** (path to be confirmed by the user before any download), are read from there **without unpacking**, and are deleted after reduction. Only the reduced output is written inside WSL.
3. **One archive at a time.** Download → reduce → verify → delete → next.
4. **Test villages are never downloaded** in this stage (or at all before the final evaluation).
5. Do not touch Memory Maze data, `q1/` frozen scoring files, `runs_q1/`, `results_q1/`, or any running job.
   **Do not install anything into the project venv** (`/home/aarnav/attjep/.venv`), since that could change the Memory Maze environment. LoopNav tools (e.g. `huggingface_hub`, PyAV/ffmpeg, OpenCV) go into a separate venv `/home/aarnav/attjep/.venv_loopnav`; record its package versions in the report. Ask first if that venv would need more than ~1 GB.
   **Hugging Face cache:** `huggingface_hub` caches downloads under `~/.cache/huggingface` by default, which is inside WSL and would grow the WSL disk permanently. Set `HF_HOME` (and `HF_HUB_CACHE`) to a folder inside the Windows temp folder and download with `local_dir` there; after each download, confirm `~/.cache/huggingface` did not grow.
   **Git:** work on a new branch `loopnav-stage2a` created from `q1-uncertainty`, in a new worktree `/home/aarnav/attjep-loopnav`. Do not switch branches in `/home/aarnav/attjep-q1`.
6. TURN loops are excluded (plan v2: they spin in place).
7. No simulator labels are used by any method later; the pose fields here feed only (a) every variant's pose tokens, (b) the position-based picker, (c) the answer key.
8. Agents ask before changing any outside setting or any decision in this spec. If a fact found in Step 1 contradicts this spec, STOP and report; do not adapt silently.

## 1. Discovery (read-only except one download) — STOP after this step

Purpose: the dataset card does not document the video format, the JSON fields, or the archive layout, so those are measured first.

1. Using `huggingface_hub` (no token needed for a public dataset), list the repo files with sizes (`HfApi().list_repo_tree(..., repo_type="dataset", recursive=True, expand=True)` or equivalent). Report: archive names, sizes, layout under `ABA/`, `ABCA/`, `TURN/`; and the manifests `train.csv`, `val.csv`, `test.csv`.
2. From the manifests: is the split **by village (biome)**, i.e. does any biome appear in more than one split? Count ABA/ABCA loops per split and per radius; confirm 15,360 / 1,920 / 1,920 (plan v2). Report any mismatch.
3. The card says archives are **per biome and per loop type** (separate tars under `ABA/` and `ABCA/`), so each village has two archives. Pick **2 training and 2 validation villages** with the smallest combined ABA + ABCA archive size (report the choice and all sizes; the total should be well under 20 GB, and no single archive over ~5 GB without asking).
4. **After the user has confirmed the Windows folder**, download **one** archive (the smallest) there. Without unpacking (`tarfile` streaming), report:
   - video: container/codec, resolution, fps, frame count (via `ffprobe` or PyAV on one streamed member);
   - JSON: full key list and structure; per-tick fields for **actions** (names, types, ranges), **position** (x, y, z), **yaw**, **pitch**; any field marking the **A/B/C segment boundaries**; any FOV / camera setting;
   - alignment: does the JSON have exactly one entry per video frame? If not, how do they map? **Timing convention:** does the action logged at tick k produce frame k+1, or is it recorded with the frame it follows? Show the evidence (e.g. a camera-turn tick and the frame where the view first changes).
   - one ABA and one ABCA example printed in full (first 30 ticks + boundary ticks).
5. Write `reports/loopnav_discovery.md` and STOP. The rest of this spec is finalised against that report (Carbon + user review).

## 2. Reduction (after discovery is approved)

Per loop (ABA and ABCA only):

- **Frames:** decode the video; keep every 4th frame (20 → 5 FPS), starting at frame 0; resize 640×360 → **128×72** with area interpolation (`cv2.INTER_AREA`); store uint8 RGB `[T, 72, 128, 3]`.
- **Actions:** for kept frame t, the **4 ticks between kept frames t and t+1, in order, not summed** (plan v2) → `[T, 4, A]` with the raw per-tick fields found in Step 1 (discrete buttons as 0/1, camera turns as raw degrees). The last kept frame's actions are padded and masked.
- **Pose:** x, y, z, yaw, pitch at each kept frame (raw units; the wrap-around of yaw handled as sin/cos later in the model, not here).
- **Segments:** start/end indices (kept-frame units) of A→B, B→A (ABA) and A→B, B→C, C→A (ABCA). Taken from the JSON if present; if they must be derived (e.g. from positions), the derivation is proposed in the discovery report and approved first. **Mapping rule:** a boundary at original frame b maps to kept index ceil(b / 4), so every "shown" kept frame lies strictly before the imagination start; record the original index too.
- **Storage:** one compressed `.npz` per loop (like Memory Maze): `frames`, `actions`, `action_mask`, `pose`, `segments`, plus `meta` (source path, biome, radius, path_type, original frame count, fps). Output under `/home/aarnav/attjep/data_loopnav/check/{train,val}/<biome>/`.
- **Manifest:** `data_loopnav/check/manifest.json` with per-loop length, segment indices and sha256 of each `.npz`.
- **Disk log:** C: free and WSL output size after every archive, in `logs_loopnav/disk.log`.

## 3. Answer key: "memory can settle it" vs "cannot"

For every imagined frame (ABA: B→A; ABCA official: C→A; ABCA extra: B→C→A), compute its **camera-view overlap** with every shown frame (frames before the imagination start), from **position, yaw and pitch only** (walls and buildings ignored, as plan v2 says):

- Discretise the ground around the loop into 1-block cells within a fixed view range R (proposed R = 32 blocks; to be confirmed against Minecraft's render distance in the data).
- A cell is "in view" of a frame if it lies inside that frame's horizontal field of view (Minecraft's FOV setting is **vertical**, default 70°; take it from Step 1 if recorded; the horizontal FOV follows from the 16:9 frame), within R, and inside the vertical field of view given the frame's **pitch** (the cell's ground point, at the agent's feet height, seen from eye height 1.62 blocks). Plan v2 requires position, yaw **and** pitch.
- Overlap(imagined i, shown j) = |cells(i) ∩ cells(j)| / |cells(i)|; the frame's score = max over shown frames j.
- **Labels reported at three thresholds** (proposed 0.25 / 0.5 / 0.75): "memory can settle" if score ≥ threshold, "cannot" otherwise. All three are kept; none is chosen after seeing model results.
- **Check by eye:** a fixed random sample of 40 loops (seeded, drawn before looking): for 5 imagined frames each, save a side-by-side image of the true imagined-time frame and its best-overlap shown frame, with the score. Saved as small PNG contact sheets in `reports/loopnav_answer_key_check/` for the user and Claude to review. Record, per threshold, how often the label matches what is visible.

## 4. Tests (CPU, must pass before the 4-village run)

- Frame subsampling: synthetic 20-fps clip with a frame counter → kept frames are exactly 0, 4, 8, ….
- Action grouping: synthetic tick sequence → `[T, 4, A]` order preserved, nothing summed, last frame masked.
- Overlap: synthetic cameras (same pose → 1.0; opposite yaw, same place → ~0; far apart → 0; monotone in yaw difference).
- Round trip: write/read one `.npz`, sha256 matches the manifest.
- Disk guard: a dry run refuses to download when projected free space < 27 GiB.

## 5. Report (end of stage)

`reports/loopnav_pipeline_check.md`: villages used; loops reduced per type/radius; reduced size per loop and total; **projected full-dataset reduced size and processing time** (for Arsh's server); answer-key fractions ("can settle" / "cannot") per segment and threshold; the eye-check agreement; disk log summary; any problems. Commit code, tests, manifest (not the data) and the report to `loopnav-stage2a`; no secrets, no tokens; push.

## 6. Out of scope here

Encoder/decoder changes for 128×72, training, the full download, test villages, LoopNav metrics (LPIPS, FVD, energy score) — all later stages.

## Open questions for the user / Carbon

1. Which Windows folder for the raw archives and the Hugging Face cache (e.g. `C:\Users\AORUS\AppData\Local\Temp\loopnav\`)? Confirm before any download.
2. View range R and the three overlap thresholds: accept the proposals, or set after discovery?
3. If the split is not by village, how should the 2 + 2 villages be chosen?
