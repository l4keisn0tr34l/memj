"""Precompute oracle sets (D) for every labelled trajectory: data_mm/9x9/oracle_{train,eval}.npz.

python -m pilot_mm.precompute [--workers 6]   (CPU only; re-run after new parts are extracted: it recomputes all)
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np

from .data import ROOT, unpack_vis
from .oracle import categories_and_oracle

W, K = 16, 8


def _one(packed):
    vis = unpack_vis(packed).reshape(packed.shape[0], -1)
    _, idx, nc = categories_and_oracle(vis, W, K)
    return idx, nc


def run(split, workers):
    files = [os.path.join(ROOT, "eval_labels.npz")] if split == "eval" else sorted(glob.glob(os.path.join(ROOT, "train_labels_part*.npz")))
    names, idxs, ncs = [], [], []
    t0 = time.time()
    for f in files:
        d = np.load(f)
        with Pool(workers) as p:
            res = p.map(_one, list(d["vis"]), chunksize=8)
        names += list(d["names"]); idxs += [r[0] for r in res]; ncs += [r[1] for r in res]
        print(f"[{split}] {os.path.basename(f)}: {len(d['names'])} done ({time.time() - t0:.0f}s)", flush=True)
    out = os.path.join(ROOT, f"oracle_{split}.npz")
    np.savez_compressed(out + ".tmp.npz", names=np.array(names), oracle_idx=np.stack(idxs), oracle_ncover=np.stack(ncs), W=W, k=K)
    os.replace(out + ".tmp.npz", out)
    print(f"[{split}] wrote {out}: {len(names)} trajectories", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--splits", nargs="+", default=["eval", "train"])
    a = ap.parse_args()
    for s in a.splits:
        run(s, a.workers)
