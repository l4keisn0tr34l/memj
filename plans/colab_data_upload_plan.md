# Stage 1 Colab Data Upload Plan & Completion Record

Updated: 2026-12-31 (`12:38 IST`) · Branch: `q1-uncertainty` · Status: **UPLOADED & VERIFIED (`52` objects, `42.490 GiB` / `45,623,288,998` B, `0` mismatches)**

---

## 1. Exact Inputs Required by a Colab Run of Stage 1

Audited across `q1/train.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, `q1/screen.py`, `q1/dataset.py`, `q1/model.py`, `q1/denoiser.py`, `q1/edm.py`, `q1/run_stage1_pc*.sh`, `q1/README.md`, `pilot_mm/{data,dataset,models,train,judge,oracle,geom,raycast}.py`, and `pilot/{models,train,latent_match,env}.py`.

### 1.1 External Data & Checkpoints Uploaded

The frozen Stage 1 manifest (`/home/aarnav/attjep/data_mm/9x9/manifest.json`, logical `sha256 = 737281bd06f1297110cee2aae43b0179c546f3e1113730f4e985224c078b5392`, `val_rule = last_of_available`) covers **11,100 `train` + 500 `val` (`tune` 100 + `verdict` 400) = 11,600 episodes** (exactly `parts 0–3`) plus **1,000 `eval` (`test`) episodes**.

| Category | Source Path | Read By | Files | Exact Size (`du -sb`) | Human Size | Uploaded? |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `train/` (`part0`, 2,900 train) | `$MM_DATA/train/` (`train_files_part0.txt`) | `q1.train` | 2,900 | 10,104,916,895 | 9.41 GiB (10.10 GB) | **Yes (`train_part0.tar`)** |
| `train/` (`part1`, 2,900 train) | `$MM_DATA/train/` (`train_files_part1.txt`) | `q1.train` | 2,900 | 10,132,100,171 | 9.44 GiB (10.13 GB) | **Yes (`train_part1.tar`)** |
| `train/` (`part2`, 2,900 train) | `$MM_DATA/train/` (`train_files_part2.txt`) | `q1.train` | 2,900 | 10,057,671,096 | 9.37 GiB (10.06 GB) | **Yes (`train_part2.tar`)** |
| `train/` (`part3`, 2,400 train + 500 val) | `$MM_DATA/train/` (`train_files_part3.txt`) | `q1.train`, `q1.eval_uncertainty`, `q1.screen` | 2,900 | 10,107,301,979 | 9.41 GiB (10.11 GB) | **Yes (`train_part3.tar`)** |
| `eval/` (1,000 `test` episodes) | `$MM_DATA/eval/` | `q1.eval_uncertainty --split test` | 1,000 | 3,490,630,932 | 3.25 GiB (3.49 GB) | **Yes (`eval.tar`)** |
| Manifest | `$MM_DATA/manifest.json` | `q1.dataset` (all scripts) | 1 | 353,082 | 345 KiB | **Yes (`data/meta/`)** |
| Train/val labels (`part0..3`) | `$MM_DATA/train_labels_part{0..3}.npz` | `q1.dataset` (all scripts) | 4 | 436,896,204 | 416.66 MiB | **Yes (`data/meta/`)** |
| Eval/test labels | `$MM_DATA/eval_labels.npz` | `q1.eval_uncertainty --split test` | 1 | 37,215,536 | 35.49 MiB | **Yes (`data/meta/`)** |
| Oracle training indices (`D`) | `$MM_DATA/oracle_train.npz` (11,600 eps) | `q1.train --variant D` | 1 | 59,950,315 | 57.17 MiB | **Yes (`data/meta/`)** |
| Geometric picker indices (`Geom`) | `$MM_DATA/geom_train.npz` (20,300 eps) | `q1.train --variant Geom` | 1 | 101,223,828 | 96.53 MiB | **Yes (`data/meta/`)** |
| Eval helper metadata | `$MM_DATA/{oracle_eval.npz,geom_eval.npz,eval_layout_groups.json}` | `pilot_mm.dataset.eval_layout_groups` | 3 | 9,986,294 | 9.52 MiB | **Yes (`data/meta/`)** |
| Frozen pixel judge | `/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt` | `q1.eval_uncertainty`, `q1.screen` | 1 | 6,117,117 | 5.83 MiB | **Yes (`judge/judge.pt`)** |
| Screen 10k reference | `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` | `q1.screen` | 1 | 29,792,723 | 28.41 MiB | **Yes (`ckpt/`)** |
| `A diff` (50k, full folder) | `runs_q1/q1_A_diff_w0p01_s0` | diagnostics / `test` eval | 7 | 309,271,402 | 294.94 MiB | **Yes (`ckpt/`)** |
| `Geom diff` (50k, full folder) | `runs_q1/q1_Geom_diff_w0p01_s0` | diagnostics / `test` eval | 5 | 246,072,459 | 234.67 MiB | **Yes (`ckpt/`)** |
| `A det` (50k, full folder) | `runs_q1/q1_A_det_w0p01_s0` | diagnostics / `test` eval | 5 | 119,522,642 | 113.99 MiB | **Yes (`ckpt/`)** |
| `Geom det` (50k, full folder) | `runs_q1/q1_Geom_det_w0p01_s0` | diagnostics / `test` eval | 5 | 118,106,530 | 112.63 MiB | **Yes (`ckpt/`)** |
| `D diff` (50k, full folder) | `runs_q1/q1_D_diff_w0p01_s0` | diagnostics / `test` eval | 5 | 246,069,980 | 234.67 MiB | **Yes (`ckpt/`)** |

#### Excluded from `$MM_DATA` (Not Read by Stage 1 — Saves 49.85 GB / 46.43 GiB)

Full `$MM_DATA` on disk is `94,392,396,700` bytes (`87.91 GiB`, `23,927` files). Excluded:
- `$MM_DATA/train/` extra episodes outside `manifest.json` (parts 4–6 + partial part 7): `11,297` files, `39,251,444,102` B (`36.56 GiB`).
- `$MM_DATA/pools/` (judge training memmaps): `6` files, `10,088,473,398` B (`9.40 GiB`).
- `$MM_DATA/train_labels_part{4..6}.npz` (`3` files, `324,087,141` B), legacy `$MM_DATA/train_labels.npz` (`1` file, `189,399,227` B), and `$MM_DATA/*_files*.txt` (`9` files, `746,500` B).

### 1.2 Repo-Tracked Code & Config Dependencies

All code and config files needed from the repository are committed and pushed on `origin/q1-uncertainty`:
- `configs/mm_val_tune_verdict_split.json` (`16,263` B), `results/mm_bh_chunks.json` (`5,798` B), `results_q1/screen_decision.json` (`2,738` B), and all modules in `q1/`, `pilot_mm/`, and `pilot/`.
- **Uncommitted code/config dependencies:** **None.**

---

## 2. Pre-Upload Audits (N1, N2) & Equivalence Check (P1)

### 2.1 N1: Reads of Excluded Files & Globs/`listdir` Over `MM_DATA` or `train/`

- **`train_labels_part*.npz` glob:**
  - `pilot_mm/dataset.py:72-75` (`_label_files`) runs `sorted(glob.glob(os.path.join(root, "train_labels_part*.npz")))` — **reached** by Stage 1 `train`/`eval` via `q1/dataset.py:47` (`load_q1_labels`). Because `train_labels_part{4..6}.npz` contain `0` episodes in `manifest.json`, Stage 1 immediately skips them (`q1/dataset.py:51-52`); excluding them yields bit-identical loaded arrays (verified in P1).
  - `pilot_mm/dataset.py:32` (`available_train_names`), `pilot_mm/geom.py:117,143` (`precompute*`), `pilot_mm/precompute.py:28` (`precompute`) — **not reached** by Stage 1 (offline data-prep CLIs only).
- **Legacy `train_labels.npz`:** written only in `pilot_mm/data.py:105` (`prepare`); **0 reads anywhere**, **not reached** by Stage 1.
- **`*_files*.txt`:** written only in `pilot_mm/data.py:94,148` (`prepare` / `extract_part`); **0 reads anywhere**, **not reached** by Stage 1.
- **`pools/` (`POOL_DIR`):** `pilot_mm/judge.py:32,97,105,122,128-129` (`build_pool` / `load_pool`, called only by `train_judge`); **not reached** by Stage 1 (`q1/` imports only `Judge` and `frame_targets`).
- **`listdir`/`scandir`/`os.walk`/`iterdir`/`rglob` over `MM_DATA` or `train/`:** **0 hits** across `q1/`, `pilot_mm/`, `pilot/`, and `configs/`.

### 2.2 N2: Writes Into `MM_DATA`

- **0 Stage 1 writes into `MM_DATA`.**
  - All `q1/` writes go strictly under `--out` (`q1/train.py:442-652`, `q1/eval_uncertainty.py:831-832`, `q1/screen.py:312-313`).
  - `pilot_mm/dataset.py:54` is inside `make_manifest` (lines 37–56), which has **0 callers** anywhere in `q1/`, `pilot_mm/`, `pilot/`, or `tests_q1/`, and refuses to overwrite an existing manifest (`FileExistsError` at lines 43–44).
  - All other `ROOT` writes exist strictly in offline prep scripts (`pilot_mm/data.py`, `pilot_mm/judge.py:build_pool`, `pilot_mm/geom.py`, `pilot_mm/precompute.py`) never called by Stage 1.

### 2.3 P1: CPU-Only Hard-Link Subset Equivalence Check (`PASSED`, 48 s)

Ran with `CUDA_VISIBLE_DEVICES="" nice -n 19` after Stage 1 Part 2 (`PGID 26027`) exited cleanly at `11:55:47 IST`.

- **Hard-linked subset (`/home/aarnav/mm_subset_check`):** `12,611` inode-verified hard links (`11,600` `train/` + `1,000` `eval/` + `11` metadata/label/picker files; `0` copied bytes).
- **Exact `q1.dataset` comparison (`ORIG` vs `SUB`) across all 5 splits (no episode `.npz` image arrays loaded into RAM):**

| Split | Base Split | Episodes | Relative Paths SHA-256 (first 16) | `Q1TrajData.act` | `Q1TrajData.pose` | `D` `oracle` | `Geom` `geom` | `EVAL_LABEL_KEYS` (all 7) | Result |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `train` | `train` | 11,100 | `dfe1ce8cdf137c4c` | `b32fd47ae97db4a2` | `8bcff7b9f5485478` | `b251b45b7394e3b2` | `a777a846c40f98d0` | Exact match | **PASS** |
| `val` | `val` | 500 | `deb00a381f029b4c` | `e816ac01ee7519d0` | `e5c3f0fd9e4e0deb` | `38f6a52da0b58269` | `33cf4c2d618b04f9` | Exact match | **PASS** |
| `tune` | `val` | 100 | `1af1be743aa6b97e` | `920146839e0b7555` | `91c29cff27f2e869` | `12e605f388267f56` | `8a72461f2c2664a2` | Exact match | **PASS** |
| `verdict` | `val` | 400 | `f4f0f670c9000662` | `39475643bebbd20f` | `378ae860bd22aac2` | `200cacd5840352bb` | `54c5719f9baecaca` | Exact match | **PASS** |
| `test` | `eval` | 1,000 | `b59f7b7c1ba5725d` | `c16c6077db29e8b0` | `ef78d6f2be9954f6` | `200bd09ee092c78e` | `a63131ba01dc2df3` | Exact match | **PASS** |

- **Pre/Post integrity verification & cleanup:**
  - Removed `/home/aarnav/mm_subset_check` cleanly (`0` originals affected).
  - Originals unchanged: `23,927` files, `94,392,396,700` bytes before and after.
  - Logical `manifest_hash(m) == m["sha256"] == 737281bd06f1297110cee2aae43b0179c546f3e1113730f4e985224c078b5392` before and after.
  - All 11 metadata/label/picker on-disk SHA-256 hashes identical before and after:
    - `manifest.json`: `641189e08ef54f66744a46fcdff5fed26c8c451880895a970907beb0561e7de8`
    - `train_labels_part0.npz`: `4886823a38eb1222517e495035aabd83b877c13071d2eea5260a15deaea30ce0`
    - `train_labels_part1.npz`: `cc730e9bbb30b5e2287c12178baa6cee3f59038885d814e27c870bccd42a38ab`
    - `train_labels_part2.npz`: `ce142662a216ed2b95a8ea218191484a929716083c14c7705060e6a3f153c35a`
    - `train_labels_part3.npz`: `2359c647f46048cd48574590aeb248b2c152641af18a9a31314556e1101b5ad0`
    - `eval_labels.npz`: `ac3c2750bcf4e4c546f80521e24026e7d90d32e6d1af935cbd6423d09439b0bb`
    - `oracle_train.npz`: `42f12c15775cf185c1c1bad42d6105dc0ff6909b9f9e39bfb7409cb9db900d28`
    - `geom_train.npz`: `5d52e843b1d4bc71bec08714471f98c0efeeb0623effa9a7ae71538f49e0e4d4`
    - `oracle_eval.npz`: `d075dfe4b26b414ec801204a577464516bf13bf600b13898bc76a8d4af76b219`
    - `geom_eval.npz`: `9d3674c185ecf30c4c7b8e421a3dfbcacc7e0a16428ce2ad9f279d64b3f89d40`
    - `eval_layout_groups.json`: `c2bc2e8ccd94ec44b468ece5154edb1890065a2d07ef93c08f3df0cfb93f6dc8`

---

## 3. Executed Upload Layout, Verification Summary & Commands (P2)

### 3.1 Upload Summary & Timing

- **Window (IST):** `2026-12-31 12:01:20 IST` → `12:37:50 IST` (**Total wall time: `36 min 30 s` (`2,190 s`)**, including full MD5 + `rclone check` verification).
- **Drive Total (`rclone size gdrive:memj_colab`):** **`52` objects**, **`42.490 GiB` (`45,623,288,998` bytes)**, **`0` mismatches**.
- **Local Disk (`C:` free via `os.statvfs("/mnt/c")`):**
  - Initial prep before rclone (`09:04:57 IST`): `31.9166 GiB` → after rclone (`09:34:01 IST`): `31.4529 GiB`
  - Before P2 upload (`12:01:20 IST`): **`34.1668 GiB`**
  - After P2 upload & verification (`12:37:50 IST`): **`34.1542 GiB`** (peak local scratch `/tmp/memj_colab_upload` was `460 KiB`, removed after completion; `>= 25.0 GiB` floor maintained throughout).

### 3.2 Google Drive Locations, Checksums & Path Lists

| Drive Path | Contents | Files / Members | Time | Verification |
| --- | --- | --- | ---: | --- |
| `gdrive:memj_colab/data/train_part0.tar` | `train/` part 0 (`train_part0.tar.paths.txt`) | 2,900 episodes | 519 s | `rclone md5sum` **EXACT MATCH** (`e208163d9d23727780e7899e13e53f2e`) |
| `gdrive:memj_colab/data/train_part1.tar` | `train/` part 1 (`train_part1.tar.paths.txt`) | 2,900 episodes | 464 s | `rclone md5sum` **EXACT MATCH** (`67964bc16aac0da3de10f387293829d5`) |
| `gdrive:memj_colab/data/train_part2.tar` | `train/` part 2 (`train_part2.tar.paths.txt`) | 2,900 episodes | 429 s | `rclone md5sum` **EXACT MATCH** (`586e4851adfab5db18daa2eb4d151e06`) |
| `gdrive:memj_colab/data/train_part3.tar` | `train/` part 3 (`train_part3.tar.paths.txt`) | 2,900 episodes (2,400 train + 500 val) | 427 s | `rclone md5sum` **EXACT MATCH** (`2ba0bc3322d22b68d2b8873408d76585`) |
| `gdrive:memj_colab/data/eval.tar` | `eval/` sorted (`eval.tar.paths.txt`) | 1,000 episodes | 152 s | `rclone md5sum` **EXACT MATCH** (`27e0bd13251b922f503ac3cd52c631a9`) |
| `gdrive:memj_colab/data/SHA256SUMS.txt` | Stream SHA-256 of all 5 `.tar` shards | 1 file | — | `rclone check` **0 diffs** |
| `gdrive:memj_colab/data/MD5SUMS.txt` | Stream MD5 of all 5 `.tar` shards | 1 file | — | `rclone check` **0 diffs** |
| `gdrive:memj_colab/data/*.tar.paths.txt` | Exact `tar --index-file` member lists for all 5 shards | 5 files | — | `rclone check` **0 diffs** |
| `gdrive:memj_colab/data/meta/` | `manifest.json`, `train_labels_part0..3.npz`, `eval_labels.npz`, `oracle_{train,eval}.npz`, `geom_{train,eval}.npz`, `eval_layout_groups.json` | 11 files | 37 s | `rclone check` **11 matching, 0 diffs** |
| `gdrive:memj_colab/judge/judge.pt` | Frozen pixel judge | 1 file | 8 s | `rclone check` **1 matching, 0 diffs** |
| `gdrive:memj_colab/ckpt/ref_mm_A_s0_ckpt_step10000.pt` | Screen 10k reference checkpoint | 1 file | 9 s | `rclone md5sum` **EXACT MATCH** (`fdfea03b389bf68e8e7cacfbe10ee678`) |
| `gdrive:memj_colab/ckpt/q1_A_diff_w0p01_s0/` | Full 50k run folder | 7 files | 18 s | `rclone check` **7 matching, 0 diffs** |
| `gdrive:memj_colab/ckpt/q1_Geom_diff_w0p01_s0/` | Full 50k run folder | 5 files | 17 s | `rclone check` **5 matching, 0 diffs** |
| `gdrive:memj_colab/ckpt/q1_A_det_w0p01_s0/` | Full 50k run folder | 5 files | 26 s | `rclone check` **5 matching, 0 diffs** |
| `gdrive:memj_colab/ckpt/q1_Geom_det_w0p01_s0/` | Full 50k run folder | 5 files | 13 s | `rclone check` **5 matching, 0 diffs** |
| `gdrive:memj_colab/ckpt/q1_D_diff_w0p01_s0/` | Full 50k run folder | 5 files | 27 s | `rclone check` **5 matching, 0 diffs** |

#### Stream-Computed Tar Shard Checksums (Recorded on Drive in `SHA256SUMS.txt` & `MD5SUMS.txt`)

```text
# SHA256SUMS.txt (gdrive:memj_colab/data/SHA256SUMS.txt)
feda0043617385be0c18c635c1f9d7b9cd7f50d996f161947f688bd79cfe6267  train_part0.tar
29208d160f216075968834ba7b2670f04be631c178293e8394719da4f979e7e8  train_part1.tar
34cc4e2ddf120a073c21f5edf6d675797f088cf02e55a071b0804a6edb0e3a5b  train_part2.tar
804abab8c97a31c91490a2637e1652f49b58dc03be856d0df96b78b8ad515704  train_part3.tar
82684bcb43d7c6105d105a2c92f65d6e0a7d8cbf37894776bec6d3563d395542  eval.tar

# MD5SUMS.txt (gdrive:memj_colab/data/MD5SUMS.txt — verified 5/5 against Drive MD5s)
e208163d9d23727780e7899e13e53f2e  train_part0.tar
67964bc16aac0da3de10f387293829d5  train_part1.tar
586e4851adfab5db18daa2eb4d151e06  train_part2.tar
2ba0bc3322d22b68d2b8873408d76585  train_part3.tar
27e0bd13251b922f503ac3cd52c631a9  eval.tar
```

### 3.3 Exact Commands Executed

```bash
set -euo pipefail
RCLONE="$HOME/tools/rclone/rclone"
MM_DATA="/home/aarnav/attjep/data_mm/9x9"
JUDGE="/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt"
REF_CKPT="/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt"
RUNS_DIR="/home/aarnav/attjep-q1/runs_q1"
OUT_DIR="/tmp/memj_colab_upload"
mkdir -p "$OUT_DIR"

# 1. Stream train parts 0..3 with path lists + dual sha256/md5 tees
for p in 0 1 2 3; do
  SHARD="train_part${p}.tar"
  sed 's|^|train/|' "$MM_DATA/train_files_part${p}.txt" \
    | nice -n 19 ionice -c3 tar -C "$MM_DATA" -cv --index-file="$OUT_DIR/${SHARD}.paths.txt" -f - -T - \
    | tee >(sha256sum | awk -v f="$SHARD" '{print $1 "  " f}' > "$OUT_DIR/sha_${SHARD}.txt") \
          >(md5sum    | awk -v f="$SHARD" '{print $1 "  " f}' > "$OUT_DIR/md5_${SHARD}.txt") \
    | "$RCLONE" rcat "gdrive:memj_colab/data/${SHARD}" \
        --drive-chunk-size 128M --stats 60s --stats-one-line
done

# 2. Stream sorted eval/ (1,000 episodes) with path list + dual sha256/md5 tees
(cd "$MM_DATA" && find eval -maxdepth 1 -type f | LC_ALL=C sort) \
  | nice -n 19 ionice -c3 tar -C "$MM_DATA" -cv --index-file="$OUT_DIR/eval.tar.paths.txt" -f - -T - \
  | tee >(sha256sum | awk '{print $1 "  eval.tar"}' > "$OUT_DIR/sha_eval.tar.txt") \
        >(md5sum    | awk '{print $1 "  eval.tar"}' > "$OUT_DIR/md5_eval.tar.txt") \
  | "$RCLONE" rcat "gdrive:memj_colab/data/eval.tar" \
      --drive-chunk-size 128M --stats 60s --stats-one-line

# 3. Upload combined checksums, path lists, meta/, judge/, screen ref, and 5 full Stage 1 run folders
cat "$OUT_DIR"/sha_train_part{0,1,2,3}.tar.txt "$OUT_DIR/sha_eval.tar.txt" > "$OUT_DIR/SHA256SUMS.txt"
cat "$OUT_DIR"/md5_train_part{0,1,2,3}.tar.txt "$OUT_DIR/md5_eval.tar.txt" > "$OUT_DIR/MD5SUMS.txt"

"$RCLONE" copy "$OUT_DIR" "gdrive:memj_colab/data" \
  --include "/SHA256SUMS.txt" --include "/MD5SUMS.txt" --include "/*.tar.paths.txt" --exclude "*" \
  --transfers 4 --checksum --stats 30s --stats-one-line

"$RCLONE" copy "$MM_DATA" "gdrive:memj_colab/data/meta" \
  --include "/manifest.json" --include "/train_labels_part[0-3].npz" \
  --include "/eval_labels.npz" --include "/oracle_train.npz" --include "/geom_train.npz" \
  --include "/oracle_eval.npz" --include "/geom_eval.npz" --include "/eval_layout_groups.json" \
  --exclude "*" --transfers 4 --drive-chunk-size 64M --checksum --stats 30s --stats-one-line

"$RCLONE" copyto "$JUDGE" "gdrive:memj_colab/judge/judge.pt" --drive-chunk-size 64M --checksum
"$RCLONE" copyto "$REF_CKPT" "gdrive:memj_colab/ckpt/ref_mm_A_s0_ckpt_step10000.pt" --drive-chunk-size 64M --checksum
for run in q1_A_diff_w0p01_s0 q1_Geom_diff_w0p01_s0 q1_A_det_w0p01_s0 q1_Geom_det_w0p01_s0 q1_D_diff_w0p01_s0; do
  "$RCLONE" copy "${RUNS_DIR}/${run}" "gdrive:memj_colab/ckpt/${run}" \
    --transfers 4 --drive-chunk-size 64M --checksum --stats 30s --stats-one-line
done

# 4. Verification
"$RCLONE" md5sum "gdrive:memj_colab/data/" --max-depth 1
"$RCLONE" check "$OUT_DIR" "gdrive:memj_colab/data" \
  --include "/SHA256SUMS.txt" --include "/MD5SUMS.txt" --include "/*.tar.paths.txt" --exclude "*"
"$RCLONE" check "$MM_DATA" "gdrive:memj_colab/data/meta" \
  --include "/manifest.json" --include "/train_labels_part[0-3].npz" \
  --include "/eval_labels.npz" --include "/oracle_train.npz" --include "/geom_train.npz" \
  --include "/oracle_eval.npz" --include "/geom_eval.npz" --include "/eval_layout_groups.json" --exclude "*"
"$RCLONE" check "/home/aarnav/attjep/runs_mm/judge_plateau" "gdrive:memj_colab/judge" --include "/judge.pt" --exclude "*"
"$RCLONE" md5sum "gdrive:memj_colab/ckpt/ref_mm_A_s0_ckpt_step10000.pt"
for run in q1_A_diff_w0p01_s0 q1_Geom_diff_w0p01_s0 q1_A_det_w0p01_s0 q1_Geom_det_w0p01_s0 q1_D_diff_w0p01_s0; do
  "$RCLONE" check "${RUNS_DIR}/${run}" "gdrive:memj_colab/ckpt/${run}"
done
"$RCLONE" size "gdrive:memj_colab"
```

On Colab, restoring `$MM_DATA` onto local fast SSD (e.g., `/content/data_mm/9x9`):
1. Copy `memj_colab/data/meta/*` into `$MM_DATA/`.
2. Verify downloaded shard SHA-256 against `memj_colab/data/SHA256SUMS.txt` (`sha256sum -c SHA256SUMS.txt`) and unpack each shard with `tar -xf <shard>.tar -C "$MM_DATA"`.
3. Export `MM_DATA=/content/data_mm/9x9` and pass `--judge /content/judge/judge.pt`.

---

## 4. rclone Setup & Local Reference Environment

- **rclone:** `/home/aarnav/tools/rclone/rclone` (`rclone v1.76.1`, `linux/amd64`, `81 MiB`; no `sudo`, nothing installed on Windows).
- **Drive remote (`gdrive`):** `type = drive`, `scope = drive.file`, configured with a user-owned Desktop OAuth client via `127.0.0.1:53682` (Google returned `Error 403: rate_limit_exceeded` on rclone's shared default client). Token lives exclusively in `~/.config/rclone/rclone.conf` (`0600`, `701` B; never printed or committed).
- **Local Python/PyTorch (`/home/aarnav/attjep/.venv`):**
  - Python `3.12.3 (main, Dec 15 2026, 18:28:39) [GCC 13.3.0]`
  - PyTorch `2.11.0+cu128`, CUDA `12.8`, cuDNN `91900`

<details>
<summary>Full <code>pip freeze</code> (43 packages)</summary>

```text
contourpy==1.4.0
cuda-bindings==12.9.7
cuda-pathfinder==1.6.0
cuda-toolkit==12.8.1
cycler==1.4.0
filelock==4.6.1
fonttools==4.69.1
fsspec==2026.9.0
iniconfig==2.3.1
Jinja2==3.1.6
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.11.2
mpmath==1.3.0
networkx==3.7
numpy==2.5.5
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.19.0.56
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.28.9
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
packaging==26.4
pillow==13.0.0
pluggy==1.7.0
Pygments==2.21.0
pyparsing==3.3.4
pytest==9.2.0
python-dateutil==4.0.0
PyYAML==6.0.5
setuptools==78.1.0
sympy==1.14.0
torch==2.11.0+cu128
tqdm==4.70.2
triton==3.6.0
typing_extensions==1.16.0
tzdata==2026.6
```

</details>
