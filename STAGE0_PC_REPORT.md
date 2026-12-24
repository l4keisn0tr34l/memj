# Stage 0 preflight report: PC, 2026-12-21

Status: report only. Nothing has been installed, downloaded, generated or trained. Waiting for "go".

## Machine
- **Which machine:** the **PC** (WSL2 on Windows, user `AORUS`). Its GPU is good enough.
- OS: Ubuntu 24.04.2 LTS on WSL2 (WSL 3.0.5, kernel 6.18.58.1-microsoft-standard-WSL2).
- Python: 3.12.3 (`/usr/bin/python3`). There's no pip, conda, mamba, micromamba, uv or virtualenv on the system.
  `python3.12-venv` is installed and the bundled pip 24.0 wheel is present, so `python3 -m venv` will work without sudo.
  sudo needs a password, but I won't need it.
- GPU: **NVIDIA GeForce RTX 3060 Ti, 8192 MiB** (compute capability 8.6, so bf16/fp16 AMP is supported). About 0.9 GiB is already used by
  the Windows desktop (Xwayland), leaving **about 7.2 GiB usable**.
- Driver: 621.01 on Windows; nvidia-smi 620.67.01 in WSL; the driver supports up to CUDA 13.5. There is no local CUDA toolkit or nvcc, and none is needed
  because PyTorch wheels ship their own CUDA runtime.
- Can PyTorch see the GPU? I can't tell yet because PyTorch isn't installed. The driver is visible inside WSL, which is the precondition.
- CPU: AMD Ryzen 7 3700X, 16 threads. RAM: 32 GB on the host; **WSL sees 15 GiB** (the default half) plus 4 GiB of swap.
- Disk: `df` shows 925 GB free on `/`, but that is the virtual size. The WSL disk image lives on **C:, which has only 83 GB free
  (90% full)**. **The real limit is 83 GB.** The study needs about 15 GB, so there is plenty of room.
- Antivirus: Windows Defender real-time protection is **off**, so it won't slow down file I/O.

## Planned working directory and environment
- `/home/aarnav/attjep/` (it was empty this morning; it now also holds the two handoff `.md` files). I won't touch any other project in `~`.
- `python3 -m venv .venv`, then pip install:

| package | download | installed |
|---|---|---|
| torch (current stable, CUDA 12.8+ wheel) + nvidia-* runtime deps | ~2.5–3 GB | ~6–7 GB |
| numpy | ~20 MB | ~60 MB |
| matplotlib (+ pillow, fonttools, etc.) | ~25 MB | ~80 MB |
| pytest, pyyaml, tqdm | ~3 MB | ~10 MB |
| **total** | **~3 GB** | **~7 GB** |

## Settings I'd use where the prompt gives a range (say if you want them changed)
- Map 19×19 with random walls and coloured floor tiles. Egocentric 7×7 view with a one-hot cell type. Actions: forward, turn left, turn right, stay.
- Prefix of 200 steps, then a test segment of 100. W = 16, k = 8, 4-step rollout loss.
- About 4,000 training, 200 validation and 500 test episodes per setting. The same training-step budget for every variant (I'll fix it after the smoke test, before
  Stage 4, and report it).
- Models of about 1–5M parameters, matched by padding. The encoder is trained end to end and never frozen.

## Design defaults carried over from the laptop handoff (please confirm alongside "go")
1. **Free-running latents:** the predictor outputs the next latent and the decoder maps it to logits. The loss is cross-entropy only. Rollouts feed the
   predicted latent back in directly, without decoding and re-encoding.
2. **Cell categories:** each cell of the next view is mapped to world coordinates and labelled in-window (seen in the
   last W steps), memory-resolvable (seen only before t−W) or novel (never seen).
3. **Oracle (D):** a greedy pick of k past steps from outside the window that cover the most memory-resolvable target cells; ties go to the most
   recent step. In the test segment some picked steps will hold generated latents, and I'll log that.
4. **Control:** the same map, view and models, but any cell (walls included, except the agent's own cell) is re-randomised once it has been out of view
   for W steps. Inputs keep the same shape, and memory beyond the window becomes useless. The alternative is full observability, which changes the input shape.

## Estimates

| stage | disk | peak VRAM | time | risk |
|---|---|---|---|---|
| Setup (venv + torch) | ~7 GB | 0 | 5–15 min (network-bound) | low |
| 1 Env + data (both settings) | 0.2–0.5 GB | 0 | 10–30 min on CPU (multiprocess) | low |
| 2 Models + leakage/shape tests | <10 MB | <1 GB (tests) | 1–3 h of coding, then tests in minutes | medium (correctness of retrieval masks) |
| 3 Smoke test (7 variants) | <0.2 GB | 1–2 GB (C, B highest) | 30–60 min | low |
| 4 Full runs (7 × 3 seeds × 2 settings = 42) | 1–2.5 GB | 1–2 GB per run; 2–3 runs side by side stay under 7 GB | **8–25 h** | medium (time, interruptions) |
| 5 Report + plots | <50 MB | 0 | <30 min | low |
| **Total** | **~9–10 GB of 83 GB** | **≤ ~6 GB** | **~10–30 h** | |

Confidence: disk is high. VRAM is medium; C (full-history attention over 300 steps) and B (scoring all past steps) are the largest, and Stage 3 will
measure them. Time is low; the Stage 3 measurements replace these numbers. The 3060 Ti should be about 2–2.5× faster than the 3050 Laptop
(whose Stage 4 estimate was 15–35 h). Running 2–3 small runs side by side is a scheduling choice only and changes nothing in the
design. If the measured projection is far off, I'll tell you in Stage 3.

## Possible problems
- **C: is 90% full**, and the WSL disk image grows into it. There is ample room for this study, but if C: fills up for another reason,
  WSL can go read-only. Keep at least about 20 GB free on C:.
- **Interruptions during the multi-hour Stage 4:** Windows Update restarts, sleep or hibernate, or WSL shutting down when every terminal is closed.
  Mitigation: every run checkpoints and writes its own result file, and the Stage 4 script skips finished runs and resumes partial ones. Please
  turn off sleep and keep a WSL terminal open.
- **Shared GPU:** the desktop already holds about 0.9 GiB. Games or other GPU-heavy apps during Stage 4 could cause OOM errors or slow runs down.
- **WSL RAM is capped at 15 GiB.** That is enough (the dataset is under 0.5 GB), but I'll keep the number of data-loader workers modest.
- Old driver: no. Laptop thermal throttling: not relevant on a desktop.

Reply "go", and confirm or adjust design defaults 1–4 above.
