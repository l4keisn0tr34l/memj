"""Generate an exact manifest-filtered file list for rsyncing ONLY required Memory Maze files.

Avoids transferring the ~37.4 GiB of unused raw train/*.npz files and ~8.7 GiB of train/val frame pools.
Supports two transfer modes:
  --mode full      (~42.8 GiB data): manifest train (11,100) + val (500) + eval (1,000) + labels/oracle/geom/eval-pool.
  --mode meta_only (~1.4 GiB data):  metadata, manifest, labels, oracle/geom .npz, and eval pool ONLY
                                     (use when remote_setup.sh downloads the 5 official Memory Maze zips directly).

And optional checkpoints:
  --ckpts none   (default)
  --ckpts judge  (judge.pt + judge_selected.json only, ~6 MB)
  --ckpts item1  (judge + mm_{Bh,E}_s{0,1,2}/{ckpt_final.pt,meta.json}, ~520 MB)
  --ckpts all    (judge + all existing runs_mm/mm_*/{ckpt_final.pt,meta.json}, ~1.1 GiB)

Usage:
  .venv/bin/python scripts/mm_manifest_files.py --mode meta_only --ckpts item1 > /tmp/mm_rsync_files.txt
  rsync -avP --files-from=/tmp/mm_rsync_files.txt /home/aarnav/attjep/ <USER>@<HOST>:<REMOTE_WORKDIR>/
"""
from __future__ import annotations

import argparse
import glob
import json
import os


META_FILES = [
    "data_mm/9x9/manifest.json",
    "data_mm/9x9/eval_layout_groups.json",
    "data_mm/9x9/eval_files.txt",
    "data_mm/9x9/train_files_part0.txt",
    "data_mm/9x9/train_files_part1.txt",
    "data_mm/9x9/train_files_part2.txt",
    "data_mm/9x9/train_files_part3.txt",
    "data_mm/9x9/train_labels_part0.npz",
    "data_mm/9x9/train_labels_part1.npz",
    "data_mm/9x9/train_labels_part2.npz",
    "data_mm/9x9/train_labels_part3.npz",
    "data_mm/9x9/eval_labels.npz",
    "data_mm/9x9/oracle_train.npz",
    "data_mm/9x9/oracle_eval.npz",
    "data_mm/9x9/geom_train.npz",
    "data_mm/9x9/geom_eval.npz",
    "data_mm/9x9/pools/eval_img.u8.npy",
    "data_mm/9x9/pools/eval_meta.npz",
]


def collect_files(repo_root: str, mode: str, ckpts: str) -> list[str]:
    man_path = os.path.join(repo_root, "data_mm/9x9/manifest.json")
    man = json.load(open(man_path))
    files: list[str] = []

    for rel in META_FILES:
        if os.path.exists(os.path.join(repo_root, rel)):
            files.append(rel)

    if mode == "full":
        for name in man["train"]:
            files.append(f"data_mm/9x9/train/{name}")
        for name in man["val"]:
            files.append(f"data_mm/9x9/train/{name}")
        for name in man["eval"]:
            files.append(f"data_mm/9x9/eval/{name}")

    if ckpts in ("judge", "item1", "all"):
        sel_rel = "runs_mm/judge_selected.json"
        sel_abs = os.path.join(repo_root, sel_rel)
        if os.path.exists(sel_abs):
            files.append(sel_rel)
            jrel = json.load(open(sel_abs)).get("path", "runs_mm/judge/judge.pt")
            if os.path.exists(os.path.join(repo_root, jrel)):
                files.append(jrel)
        elif os.path.exists(os.path.join(repo_root, "runs_mm/judge/judge.pt")):
            files.append("runs_mm/judge/judge.pt")
    if ckpts == "item1":
        for v in ("Bh", "E"):
            for s in (0, 1, 2):
                for fn in ("ckpt_final.pt", "meta.json"):
                    rel = f"runs_mm/mm_{v}_s{s}/{fn}"
                    if os.path.exists(os.path.join(repo_root, rel)):
                        files.append(rel)
    elif ckpts == "all":
        for d in sorted(glob.glob(os.path.join(repo_root, "runs_mm", "mm_*"))):
            base = os.path.relpath(d, repo_root)
            for fn in ("ckpt_final.pt", "meta.json"):
                rel = f"{base}/{fn}"
                if os.path.exists(os.path.join(repo_root, rel)):
                    files.append(rel)

    # Deduplicate preserving order
    return list(dict.fromkeys(files))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_root", default=".")
    ap.add_argument("--mode", choices=("full", "meta_only"), default="meta_only")
    ap.add_argument("--ckpts", choices=("none", "judge", "item1", "all"), default="item1")
    ap.add_argument("--summary", action="store_true", help="print total file count and size to stderr")
    a = ap.parse_args()
    files = collect_files(a.repo_root, a.mode, a.ckpts)
    for rel in files:
        print(rel)
    if a.summary:
        import sys
        tot = sum(os.path.getsize(os.path.join(a.repo_root, rel)) for rel in files if os.path.exists(os.path.join(a.repo_root, rel)))
        print(f"TOTAL: {len(files)} files, {tot / (1024 ** 3):.2f} GiB", file=sys.stderr)


if __name__ == "__main__":
    main()
