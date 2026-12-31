# Stage 1 Colab Data Upload Plan

Prepared: 2026-12-31 (`09:34 IST`) · Branch: `q1-uncertainty` · Status: **PREPARED ONLY — NO UPLOAD STARTED**

---

## 1. Exact Inputs Required by a Colab Run of Stage 1

Audited across `q1/train.py`, `q1/sample.py`, `q1/eval_uncertainty.py`, `q1/screen.py`, `q1/dataset.py`, `q1/model.py`, `q1/denoiser.py`, `q1/edm.py`, `q1/run_stage1_pc*.sh`, `q1/README.md`, `pilot_mm/{data,dataset,models,train,judge,oracle,geom,raycast}.py`, and `pilot/{models,train,latent_match,env}.py`.

### 1.1 External Data & Checkpoints (Not in Git)

The frozen Stage 1 manifest (`/home/aarnav/attjep/data_mm/9x9/manifest.json`, `sha256 = 737281bd06f1297110cee2aae43b0179c546f3e1113730f4e985224c078b5392`, `val_rule = last_of_available`) covers **11,100 `train` + 500 `val` (`tune` 100 + `verdict` 400) = 11,600 episodes** (exactly `parts 0–3`) plus **1,000 `eval` (`test`) episodes**.

| Category | Source Path | Read By | Files | Exact Size (`du -sb`) | Human Size | Upload? |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `train/` (`part0`, 2,900 train) | `$MM_DATA/train/` (`train_files_part0.txt`) | `q1.train` | 2,900 | 10,104,916,895 | 9.41 GiB (10.10 GB) | **Required** |
| `train/` (`part1`, 2,900 train) | `$MM_DATA/train/` (`train_files_part1.txt`) | `q1.train` | 2,900 | 10,132,100,171 | 9.44 GiB (10.13 GB) | **Required** |
| `train/` (`part2`, 2,900 train) | `$MM_DATA/train/` (`train_files_part2.txt`) | `q1.train` | 2,900 | 10,057,671,096 | 9.37 GiB (10.06 GB) | **Required** |
| `train/` (`part3`, 2,400 train + 500 val) | `$MM_DATA/train/` (`train_files_part3.txt`) | `q1.train`, `q1.eval_uncertainty`, `q1.screen` | 2,900 | 10,107,301,979 | 9.41 GiB (10.11 GB) | **Required** |
| `eval/` (1,000 `test` episodes) | `$MM_DATA/eval/` | `q1.eval_uncertainty --split test` | 1,000 | 3,490,630,932 | 3.25 GiB (3.49 GB) | **Required** (for final `test`) |
| Manifest | `$MM_DATA/manifest.json` | `q1.dataset` (all scripts) | 1 | 353,082 | 345 KiB | **Required** |
| Train/val labels (`part0..3`) | `$MM_DATA/train_labels_part{0..3}.npz` | `q1.dataset` (all scripts) | 4 | 436,896,204 | 416.66 MiB | **Required** |
| Eval/test labels | `$MM_DATA/eval_labels.npz` | `q1.eval_uncertainty --split test` | 1 | 37,215,536 | 35.49 MiB | **Required** |
| Oracle training indices (`D`) | `$MM_DATA/oracle_train.npz` (11,600 eps) | `q1.train --variant D` | 1 | 59,950,315 | 57.17 MiB | **Required** (for `D`) |
| Geometric picker indices (`Geom`) | `$MM_DATA/geom_train.npz` (20,300 eps) | `q1.train --variant Geom` | 1 | 101,223,828 | 96.53 MiB | **Required** (for `Geom`) |
| Frozen pixel judge | `/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt` | `q1.eval_uncertainty`, `q1.screen` | 1 | 6,117,117 | 5.83 MiB | **Required** |
| Eval helper metadata | `$MM_DATA/{oracle_eval.npz,geom_eval.npz,eval_layout_groups.json}` | `pilot_mm.dataset.eval_layout_groups` (not needed by `q1.eval_uncertainty`, which computes `oracle_freerun`/`geom_freerun` on the fly) | 3 | 9,986,294 | 9.52 MiB | Tiny / include |
| **Core Colab Total** | | | **12,612** | **44,544,363,452** | **41.49 GiB (44.54 GB)** | **Recommended** |

#### Excluded from `$MM_DATA` (Not Read by Stage 1 — Saves 49.85 GB / 46.43 GiB)

Full `$MM_DATA` on disk is `94,392,396,700` bytes (`87.91 GiB`, `23,927` files). The following are **never read** by Stage 1 and should be excluded:

- `$MM_DATA/train/` extra episodes outside `manifest.json` (parts 4–6 + partial part 7): `11,297` files, `39,251,444,102` B (`36.56 GiB`).
- `$MM_DATA/pools/` (judge training memmaps): `6` files, `10,088,473,398` B (`9.40 GiB`).
- `$MM_DATA/train_labels_part{4..6}.npz` (`3` files, `324,087,141` B), legacy `$MM_DATA/train_labels.npz` (`1` file, `189,399,227` B), and `$MM_DATA/*_files*.txt` (`9` files, `746,500` B).

### 1.2 Optional Uploads (Screen Reference & Trained Seed-0 Stage 1 Checkpoints)

For re-running `q1.screen` (already decided at `w = 0.01`) or running later diagnostics / `test` evaluation on Colab without re-training seed 0:

| Item | Path | Full Folder (Files / Bytes) | `ckpt_final.pt` Only |
| --- | --- | --- | --- |
| Screen 10k reference (`q1.screen` only) | `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt` | 1 file / `29,792,723` B (28.41 MiB) | `29,792,723` B (28.41 MiB) |
| `A diff` (50k, done) | `runs_q1/q1_A_diff_w0p01_s0` | 7 files / `309,271,402` B (294.94 MiB) | `185,372,099` B (176.78 MiB) |
| `Geom diff` (50k, done) | `runs_q1/q1_Geom_diff_w0p01_s0` | 5 files / `246,072,459` B (234.67 MiB) | `184,311,235` B (175.77 MiB) |
| `A det` (50k, done) | `runs_q1/q1_A_det_w0p01_s0` | 5 files / `119,522,642` B (113.99 MiB) | `89,396,771` B (85.26 MiB) |
| `Geom det` (50k, done) | `runs_q1/q1_Geom_det_w0p01_s0` | 5 files / `118,106,530` B (112.63 MiB) | `88,335,651` B (84.24 MiB) |
| `D diff` (50k, currently training) | `runs_q1/q1_D_diff_w0p01_s0` | Currently 4 files / `245,938,329` B; expected ~5 files / `~246 MB` (~235 MiB) when done | Expected `~184.3 MB` (~175.8 MiB) |
| **Optional Checkpoints Total (all 5 + ref)** | | **28 files / `~1.07 GB` (`~1.00 GiB`)** | **6 files / `~761.5 MB` (`~726.2 MiB`)** |

### 1.3 Repo-Tracked Code & Config Dependencies (Git Status Check)

All code and config files imported or read from the repository are **committed and pushed on `origin/q1-uncertainty`** (`0` commits ahead, `0` behind):

- `configs/mm_val_tune_verdict_split.json` (`16,263` B — tracked)
- `results/mm_bh_chunks.json` (`5,798` B — tracked; used by `Bh` on `< 24 GiB` GPUs, bypassed automatically on `>= 24 GiB` GPUs)
- `results_q1/screen_decision.json` (`2,738` B — tracked)
- All modules in `q1/`, `pilot_mm/`, and `pilot/` (tracked, clean).
- **Uncommitted code/config dependencies:** **None.** (`git status --short` shows only runtime `M logs_q1/disk_watchdog.log`, untracked `logs_q1/*`, `runs_q1/`, and `runs_q1_screen/`.)

---

## 2. Recommended Upload Layout & Commands (NOT Executed)

Because the manifest dataset contains **12,600 individual `.npz` files** (well above `2,000`), plain per-file `rclone copy` would hit Google Drive's file-creation rate limits and add hours of API overhead.

**Recommended layout:** **5 streaming uncompressed `.tar` shards** (`~3.5–10.1 GB` each, zero local archive on disk, stream-hashed via `tee` + `sha256sum`, lowest CPU/IO priority `nice -n 19 ionice -c3`) for the `.npz` trajectories, plus plain `rclone copy` (with per-file Drive MD5 verification) for the small metadata, judge, and optional checkpoints. `.npz` files are already zlib-compressed, so uncompressed `tar -cf -` avoids unnecessary CPU load during training.

### 2.1 Target Google Drive Layout (`gdrive:memj_colab/`)

```text
memj_colab/
├── data/
│   ├── train_part0.tar          # train/<2,900 episodes from train_files_part0.txt>  (9.41 GiB / 10.10 GB)
│   ├── train_part1.tar          # train/<2,900 episodes from train_files_part1.txt>  (9.44 GiB / 10.13 GB)
│   ├── train_part2.tar          # train/<2,900 episodes from train_files_part2.txt>  (9.37 GiB / 10.06 GB)
│   ├── train_part3.tar          # train/<2,900 episodes from train_files_part3.txt>  (9.41 GiB / 10.11 GB; includes all 500 val/tune/verdict)
│   ├── eval.tar                 # eval/<all 1,000 eval/test episodes>                (3.25 GiB /  3.49 GB)
│   ├── SHA256SUMS.txt           # stream-computed SHA-256 of all 5 tar shards
│   └── meta/                    # 11 small files copied directly (645.7 MB / 0.60 GiB):
│       ├── manifest.json
│       ├── train_labels_part0.npz .. train_labels_part3.npz
│       ├── eval_labels.npz
│       ├── oracle_train.npz
│       ├── geom_train.npz
│       ├── oracle_eval.npz
│       ├── geom_eval.npz
│       └── eval_layout_groups.json
├── judge/
│   └── judge.pt                 # frozen pixel judge (5.83 MiB)
└── ckpt/                        # OPTIONAL (wait for D diff to finish before copying D diff)
    ├── ref_mm_A_s0_ckpt_step10000.pt   # optional screen reference (28.41 MiB)
    ├── q1_A_diff_w0p01_s0/ckpt_final.pt
    ├── q1_Geom_diff_w0p01_s0/ckpt_final.pt
    ├── q1_A_det_w0p01_s0/ckpt_final.pt
    ├── q1_Geom_det_w0p01_s0/ckpt_final.pt
    └── q1_D_diff_w0p01_s0/ckpt_final.pt
```

### 2.2 Exact Commands (To Run ONLY After Approval)

```bash
set -euo pipefail
RCLONE="$HOME/tools/rclone/rclone"
MM_DATA="/home/aarnav/attjep/data_mm/9x9"
SHA_FILE="/tmp/memj_colab_sha256sums.txt"
: > "$SHA_FILE"

# 1. Stream train parts 0..3 straight to Drive (no local tar written; lowest CPU/IO priority)
for p in 0 1 2 3; do
  sed 's|^|train/|' "$MM_DATA/train_files_part${p}.txt" \
    | nice -n 19 ionice -c3 tar -C "$MM_DATA" -cf - -T - \
    | tee >(sha256sum | awk -v f="train_part${p}.tar" '{print $1 "  " f}' >> "$SHA_FILE") \
    | "$RCLONE" rcat "gdrive:memj_colab/data/train_part${p}.tar" \
        --drive-chunk-size 128M --stats 30s --stats-one-line
done

# 2. Stream eval/ (1,000 episodes) straight to Drive
nice -n 19 ionice -c3 tar -C "$MM_DATA" -cf - eval \
  | tee >(sha256sum | awk '{print $1 "  eval.tar"}' >> "$SHA_FILE") \
  | "$RCLONE" rcat "gdrive:memj_colab/data/eval.tar" \
      --drive-chunk-size 128M --stats 30s --stats-one-line

# 3. Upload shard checksums + small metadata/label/picker files (MD5 verified by rclone)
"$RCLONE" copyto "$SHA_FILE" "gdrive:memj_colab/data/SHA256SUMS.txt" --checksum
"$RCLONE" copy "$MM_DATA" "gdrive:memj_colab/data/meta" \
  --include "/manifest.json" \
  --include "/train_labels_part[0-3].npz" \
  --include "/eval_labels.npz" \
  --include "/oracle_train.npz" \
  --include "/geom_train.npz" \
  --include "/oracle_eval.npz" \
  --include "/geom_eval.npz" \
  --include "/eval_layout_groups.json" \
  --exclude "*" \
  --transfers 4 --drive-chunk-size 64M --checksum --stats 15s --stats-one-line

# 4. Upload frozen pixel judge
"$RCLONE" copyto /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt \
  "gdrive:memj_colab/judge/judge.pt" --drive-chunk-size 64M --checksum

# 5. OPTIONAL: upload trained Stage 1 seed-0 ckpt_final.pt files (and screen ref)
#    Wait until D diff finishes before uploading q1_D_diff_w0p01_s0/ckpt_final.pt.
"$RCLONE" copyto /home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt \
  "gdrive:memj_colab/ckpt/ref_mm_A_s0_ckpt_step10000.pt" --drive-chunk-size 64M --checksum
for run in q1_A_diff_w0p01_s0 q1_Geom_diff_w0p01_s0 q1_A_det_w0p01_s0 q1_Geom_det_w0p01_s0 q1_D_diff_w0p01_s0; do
  "$RCLONE" copyto "/home/aarnav/attjep-q1/runs_q1/${run}/ckpt_final.pt" \
    "gdrive:memj_colab/ckpt/${run}/ckpt_final.pt" --drive-chunk-size 64M --checksum
done
```

On Colab, restoring `$MM_DATA` onto local fast SSD (e.g., `/content/data_mm/9x9`) is simply:
- Copy `memj_colab/data/meta/*` into `$MM_DATA/`,
- Verify shard SHA-256 against `SHA256SUMS.txt` and unpack each `train_part{0..3}.tar` and `eval.tar` directly with `tar -xf <shard>.tar -C "$MM_DATA"`,
- Export `MM_DATA=/content/data_mm/9x9` and pass `--judge /content/judge/judge.pt`.

### 2.3 Upload Time Estimate (at ~250 Mbps)

- **Nominal rate:** `250 Mbps` = `31.25 MB/s`; realistic Drive chunked effective rate (`~80–88%`): **`~25–27.5 MB/s`**.
- **Core required upload (`44.56 GB` incl. ~13 MB tar headers):**
  - `train_part0..3.tar` (`~10.1 GB` each): `~5.4–6.7 min` per shard (`~22–27 min` total)
  - `eval.tar` (`3.49 GB`): `~2.0–2.4 min`
  - `meta/` + `judge.pt` (`652 MB`): `~25–35 s`
  - **Total core upload:** **`~24–30 min`** (theoretical floor `23.8 min`).
- **With optional checkpoints (`+0.76 GB` for `ckpt_final.pt` + ref, or `+1.07 GB` for full folders):** adds `~30–45 s` (**`~25–31 min`** total).

---

## 3. Setup Verification & Disk Space Check

- **rclone installed:** `/home/aarnav/tools/rclone/rclone` (`rclone v1.76.1`, `linux/amd64`, `81 MiB` total; no `sudo`, nothing installed on Windows).
- **Drive remote (`gdrive`):** Configured with `type = drive`, `scope = drive.file`, using a user-owned Desktop OAuth client (Google returned `Error 403: rate_limit_exceeded` on rclone's shared default client) and auto-config via `127.0.0.1:53682`. Token stored only in `~/.config/rclone/rclone.conf` (`0600`, `701` B; never printed or committed).
- **Verification:** `~/tools/rclone/rclone lsd gdrive:` exited `0` with an empty listing (expected success for `drive.file` scope).
- **C: free space** (measured identically to `q1/disk_watchdog.sh` via `os.statvfs("/mnt/c")`):
  - Before (`09:04:57 IST`): **`31.9166 GiB`**
  - After (`09:34:01 IST`): **`31.4529 GiB`** (`>= 25.0 GiB` floor preserved; includes `81 MiB` rclone binary + 29 min background Windows/training activity).

---

## 4. Local Reference Environment (`/home/aarnav/attjep/.venv`)

- **Python:** `3.12.3 (main, Dec 15 2026, 18:28:39) [GCC 13.3.0]`
- **PyTorch:** `2.11.0+cu128`
- **CUDA (`torch.version.cuda`):** `12.8`
- **cuDNN:** `91900`

<details>
<summary>Full <code>pip freeze</code> (43 packages)</summary>

```text
contourpy==1.4.0
cuda-bindings==12.9.7
cuda-pathfinder==1.6.0
cuda-toolkit==12.8.1
cycler==0.12.1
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
typing_extensions==4.16.0
tzdata==2026.6
```

</details>
