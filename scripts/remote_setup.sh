#!/usr/bin/env bash
# Remote GPU setup for Memory Maze (Arsh's 80 GB + 48 GB Linux machine).
# Clones repo on branch `next-steps`, creates a driver-aware PyTorch venv, places data
# (either downloading the 5 verified official Memory Maze 9x9 zips and filtering by manifest.json,
#  or verifying an rsynced dataset), and runs CPU + 1-step GPU smoke tests.
#
# Fill in the <PLACEHOLDER_...> variables below (or override via environment variables) before running.
set -euo pipefail

# ==================== PLACEHOLDERS (FILL BEFORE RUNNING) ====================
REMOTE_REPO_URL="${REMOTE_REPO_URL:-<PLACEHOLDER_GIT_URL_e.g._https://github.com/l4keisn0tr34l/memj.git>}"
REMOTE_WORKDIR="${REMOTE_WORKDIR:-<PLACEHOLDER_WORKDIR_e.g._/workspace/attjep>}"
REMOTE_DATA_DIR="${REMOTE_DATA_DIR:-<PLACEHOLDER_DATA_DIR_e.g._/scratch/data_mm/9x9>}"
REMOTE_RUNS_DIR="${REMOTE_RUNS_DIR:-<PLACEHOLDER_RUNS_DIR_e.g._/scratch/runs_mm>}"
SMOKE_GPU_ID="${SMOKE_GPU_ID:-<PLACEHOLDER_GPU_ID_e.g._0>}"
# DATA_MODE:
#   "download_official" -> upload only ~1.4 GiB metadata+labels+ckpts from home via
#                          `scripts/mm_manifest_files.py --mode meta_only --ckpts item1`,
#                          then let this script download the 5 official Memory Maze zips directly on remote.
#   "rsync"             -> upload manifest-filtered ~42.8 GiB directly via
#                          `scripts/mm_manifest_files.py --mode full --ckpts item1`.
DATA_MODE="${DATA_MODE:-download_official}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"   # optional explicit override, e.g. https://download.pytorch.org/whl/cu124
# ============================================================================

for var in REMOTE_REPO_URL REMOTE_WORKDIR REMOTE_DATA_DIR REMOTE_RUNS_DIR SMOKE_GPU_ID; do
  val="${!var}"
  if [[ "$val" == *"<PLACEHOLDER"* ]]; then
    echo "ERROR: $var is still a placeholder ($val). Set it before running." >&2
    exit 1
  fi
done

echo "=== 1. Clone / checkout branch next-steps ==="
if [ ! -d "$REMOTE_WORKDIR/.git" ]; then
  mkdir -p "$(dirname "$REMOTE_WORKDIR")"
  git clone --branch next-steps "$REMOTE_REPO_URL" "$REMOTE_WORKDIR"
fi
cd "$REMOTE_WORKDIR"
git fetch origin
git checkout next-steps
git pull --ff-only origin next-steps || true

echo "=== 2. Create Python virtualenv ==="
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
PY="$REMOTE_WORKDIR/.venv/bin/python"
PIP="$REMOTE_WORKDIR/.venv/bin/pip"
"$PIP" install --upgrade pip wheel setuptools

echo "=== 3. Driver-aware PyTorch + pinned requirements ==="
if [ -z "$TORCH_INDEX_URL" ]; then
  CUDA_VER="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -n1 | awk '{print $3}' || true)"
  echo "Detected nvidia-smi CUDA Version: ${CUDA_VER:-UNKNOWN}"
  if [ -z "$CUDA_VER" ]; then
    echo "ERROR: nvidia-smi failed or no CUDA version detected; set TORCH_INDEX_URL explicitly." >&2
    exit 1
  fi
  CUDA_MAJOR="${CUDA_VER%%.*}"
  CUDA_MINOR="${CUDA_VER#*.}"
  if [ "$CUDA_MAJOR" -gt 12 ] || { [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 8 ]; }; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
    TORCH_PKG="torch==2.11.0"
  elif [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 4 ]; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"
    TORCH_PKG="torch"
  elif [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 1 ]; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cu121"
    TORCH_PKG="torch"
  else
    echo "ERROR: Driver CUDA $CUDA_VER < 12.1; set TORCH_INDEX_URL explicitly." >&2
    exit 1
  fi
else
  TORCH_PKG="torch"
fi
echo "Installing $TORCH_PKG from $TORCH_INDEX_URL ..."
"$PIP" install "$TORCH_PKG" --index-url "$TORCH_INDEX_URL"
"$PIP" install -r requirements-mm.txt
mkdir -p logs
"$PIP" freeze > logs/remote_pip_freeze.txt

echo "=== 4. Link data & runs directories ==="
mkdir -p "$REMOTE_DATA_DIR" "$REMOTE_RUNS_DIR" "$(dirname "$REMOTE_WORKDIR/data_mm/9x9")"
if [ "$(realpath -m "$REMOTE_WORKDIR/data_mm/9x9")" != "$(realpath -m "$REMOTE_DATA_DIR")" ]; then
  if [ ! -e "$REMOTE_WORKDIR/data_mm/9x9" ]; then
    ln -s "$REMOTE_DATA_DIR" "$REMOTE_WORKDIR/data_mm/9x9"
  fi
fi
if [ "$(realpath -m "$REMOTE_WORKDIR/runs_mm")" != "$(realpath -m "$REMOTE_RUNS_DIR")" ]; then
  if [ ! -e "$REMOTE_WORKDIR/runs_mm" ]; then
    ln -s "$REMOTE_RUNS_DIR" "$REMOTE_WORKDIR/runs_mm"
  fi
fi
export MM_DATA="$REMOTE_DATA_DIR"
export PYTHONPATH="$REMOTE_WORKDIR"

echo "=== 5. Place / verify Memory Maze 9x9 data (DATA_MODE=$DATA_MODE) ==="
if [ ! -f "$REMOTE_DATA_DIR/manifest.json" ]; then
  echo "ERROR: $REMOTE_DATA_DIR/manifest.json missing!" >&2
  echo "First upload metadata+labels+checkpoints from home using:" >&2
  echo "  .venv/bin/python scripts/mm_manifest_files.py --mode meta_only --ckpts item1 > /tmp/mm_files.txt" >&2
  echo "  rsync -avP --files-from=/tmp/mm_files.txt /home/aarnav/attjep/ <USER>@<HOST>:$REMOTE_WORKDIR/" >&2
  exit 1
fi

if [ "$DATA_MODE" = "download_official" ]; then
  # Verified official Memory Maze 9x9 Google Drive IDs (identical raw .npz bytes to local data_mm/9x9).
  # Extracts ONLY files listed in manifest.json directly via Python zipfile (no WSL /mnt/c statvfs call).
  # Single-attempt download (NO retry loops): on failure or quota/non-zip response, deletes partial zip
  # and prints the exact manifest-only rsync fallback command from the home PC.
  "$PY" - "$REMOTE_DATA_DIR" "$REMOTE_WORKDIR" <<'PYEOF'
import json, os, subprocess, sys, zipfile

root = sys.argv[1]
workdir = sys.argv[2]
man = json.load(open(os.path.join(root, "manifest.json")))
want_train = set(man["train"]) | set(man["val"])
want_eval = set(man["eval"])
os.makedirs(os.path.join(root, "train"), exist_ok=True)
os.makedirs(os.path.join(root, "eval"), exist_ok=True)
zdir = os.path.join(root, "_zips_tmp")
os.makedirs(zdir, exist_ok=True)


def _load_part_list(fname, manifest_set):
    p = os.path.join(root, fname)
    if not os.path.exists(p):
        print(f"ERROR: missing part list {p} — upload metadata first via mm_manifest_files.py --mode meta_only.", file=sys.stderr)
        sys.exit(1)
    names = {line.strip().split(":")[-1] for line in open(p) if line.strip()}
    in_man = names & manifest_set
    if not in_man:
        print(f"ERROR: {p} has 0 entries matching manifest.json!", file=sys.stderr)
        sys.exit(1)
    return in_man


def _fail_with_rsync_fallback(zname, zpath, reason):
    for p in (zpath, zpath + ".part"):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass
    print(f"\nERROR: Google Drive download failed for {zname}: {reason}", file=sys.stderr)
    print("Partial zip removed. No retry loop will be attempted.", file=sys.stderr)
    print("\nFallback — run these two commands on your home PC for a manifest-only rsync (~42.7 GiB):", file=sys.stderr)
    print("  /home/aarnav/attjep/.venv/bin/python /home/aarnav/attjep-next/scripts/mm_manifest_files.py \\", file=sys.stderr)
    print("    --repo_root /home/aarnav/attjep --mode full --ckpts item1 > /tmp/mm_rsync_full.txt", file=sys.stderr)
    print(f"  rsync -avP --files-from=/tmp/mm_rsync_full.txt /home/aarnav/attjep/ <USER>@<HOST>:{workdir}/", file=sys.stderr)
    print("Then re-run scripts/remote_setup.sh with DATA_MODE=rsync.", file=sys.stderr)
    sys.exit(1)


PARTS = [
    ("eval.zip",        "18YPeLnu_TkVx7r4mZjeQ9gSMPEI-jtiP", "eval",  _load_part_list("eval_files.txt", want_eval)),
    ("train-part0.zip", "1EdWafDjZG3VUo7CXTERx7fTx4IqWWNvC", "train", _load_part_list("train_files_part0.txt", want_train)),
    ("train-part1.zip", "1Kyn8seqBiU8drJ8uyS2RSgeefLatUCzi", "train", _load_part_list("train_files_part1.txt", want_train)),
    ("train-part2.zip", "1FaxOJJu6hbPjkab5dtCu-QWxMVDEcj5T", "train", _load_part_list("train_files_part2.txt", want_train)),
    ("train-part3.zip", "1S6G-knZUG2V0Jhobseb_2-_V5n2jhVMS", "train", _load_part_list("train_files_part3.txt", want_train)),
]

gdown_bin = os.path.join(os.path.dirname(sys.executable), "gdown")
for zname, fid, subdir, part_want in PARTS:
    out_dir = os.path.join(root, subdir)
    have = {f for f in os.listdir(out_dir) if f.endswith(".npz")}
    if part_want.issubset(have):
        print(f"SKIP {zname}: all {len(part_want)} manifest files for this part already present", flush=True)
        continue
    zpath = os.path.join(zdir, zname)
    if os.path.exists(zpath) and not zipfile.is_zipfile(zpath):
        os.remove(zpath)
    if not os.path.exists(zpath):
        print(f"Downloading {zname} (Drive ID {fid}, single attempt) ...", flush=True)
        proc = subprocess.run([gdown_bin, "--id", fid, "-O", zpath], check=False)
        if proc.returncode != 0:
            _fail_with_rsync_fallback(zname, zpath, f"gdown exited with code {proc.returncode} (network or Google Drive quota error)")
        if not os.path.exists(zpath) or not zipfile.is_zipfile(zpath):
            _fail_with_rsync_fallback(zname, zpath, "downloaded file is missing or not a valid zip (likely Drive quota/HTML page)")

    matched_in_zip = 0
    extracted = 0
    try:
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():
                bn = os.path.basename(member)
                if not bn.endswith(".npz") or bn not in part_want:
                    continue
                matched_in_zip += 1
                dst = os.path.join(out_dir, bn)
                if os.path.exists(dst):
                    continue
                tmp = dst + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(zf.read(member))
                os.replace(tmp, dst)
                extracted += 1
    except (zipfile.BadZipFile, OSError) as e:
        _fail_with_rsync_fallback(zname, zpath, f"corrupt/incomplete zip during extraction: {e}")

    os.remove(zpath)
    have_after = {f for f in os.listdir(out_dir) if f.endswith(".npz")}
    present_for_part = len(part_want & have_after)
    if matched_in_zip != len(part_want) or present_for_part != len(part_want):
        print(
            f"ERROR: {zname} per-part manifest count mismatch! "
            f"expected={len(part_want)}, matched_in_zip={matched_in_zip}, present_on_disk={present_for_part}. Stopping.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"VERIFIED {zname}: {present_for_part}/{len(part_want)} manifest files ({extracted} newly extracted); zip deleted.", flush=True)

have_tr = {f for f in os.listdir(os.path.join(root, "train")) if f.endswith(".npz")}
have_ev = {f for f in os.listdir(os.path.join(root, "eval")) if f.endswith(".npz")}
miss_tr = want_train - have_tr
miss_ev = want_eval - have_ev
assert not miss_tr, f"Missing {len(miss_tr)} train/val manifest files!"
assert not miss_ev, f"Missing {len(miss_ev)} eval manifest files!"
print(f"VERIFIED official dataset: {len(want_train)} train+val, {len(want_eval)} eval.", flush=True)
PYEOF
elif [ "$DATA_MODE" = "rsync" ]; then
  "$PY" - "$REMOTE_DATA_DIR" <<'PYEOF'
import json, os, sys
root = sys.argv[1]
man = json.load(open(os.path.join(root, "manifest.json")))
miss_tr = [n for n in (man["train"] + man["val"]) if not os.path.exists(os.path.join(root, "train", n))]
miss_ev = [n for n in man["eval"] if not os.path.exists(os.path.join(root, "eval", n))]
assert not miss_tr, f"Missing {len(miss_tr)} train/val files in {root}/train"
assert not miss_ev, f"Missing {len(miss_ev)} eval files in {root}/eval"
print(f"VERIFIED rsynced dataset: {len(man['train'])} train, {len(man['val'])} val, {len(man['eval'])} eval.")
PYEOF
else
  echo "ERROR: unknown DATA_MODE=$DATA_MODE (expected download_official or rsync)" >&2
  exit 1
fi

echo "=== 6. CPU unit tests ==="
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests_mm/test_next_steps.py tests_mm/test_mm_eval_extras.py

echo "=== 7. 1-step GPU smoke check (GPU $SMOKE_GPU_ID) ==="
CUDA_VISIBLE_DEVICES="$SMOKE_GPU_ID" "$PY" - <<'PYEOF'
import numpy as np, torch
from pilot_mm.models import MMWorldModel
from pilot_mm.train import RECIPE, compute_loss, load_chunk_table

assert torch.cuda.is_available(), "CUDA not available!"
dev = torch.device("cuda:0")
props = torch.cuda.get_device_properties(dev)
vram_gib = props.total_memory / (1024 ** 3)
print(f"GPU: {props.name} | VRAM: {vram_gib:.1f} GiB | torch: {torch.__version__} | cuda: {torch.version.cuda}")
ct = load_chunk_table(vram_gib=vram_gib)
print(f"load_chunk_table(vram_gib={vram_gib:.1f}) -> {ct}")
if vram_gib >= 24.0:
    assert ct == {1: 10 ** 9}, "Expected 8 GB chunk table bypass on >= 24 GiB GPU!"

# Synthetic 1-step L=32 nR=2 forward+backward smoke test in bf16
B, T = 4, 128
b = {
    "image": torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8, device=dev),
    "act": torch.randint(0, 6, (B, T), dtype=torch.long, device=dev),
    "pose": torch.randn(B, T, 4, device=dev),
}
m = MMWorldModel("Bh", W=16, k=8, lm=0.0).to(dev)
R = dict(RECIPE, batch_traj=B, rollout_len=32, rollout_starts=2, window_dropout=0.0)
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss, logs, _ = compute_loss(m, b, np.random.default_rng(0), R, torch.Generator(device=dev).manual_seed(0))
loss.backward()
peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
print(f"GPU SMOKE PASS: Bh L=32 nR=2 loss={loss.item():.4f}, peak_vram={peak_gib:.2f} GiB")
PYEOF

echo "=== REMOTE SETUP COMPLETE ==="
