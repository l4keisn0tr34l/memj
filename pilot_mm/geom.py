"""Non-learned geometric picker baseline (Geom): pure pose + 80-deg FOV frustum overlap.

Strictly obeys the no-simulator-labels rule: NEVER reads maze_layout or ray-cast wall visibility.
Each frame's visible region is its unoccluded camera frustum over the empty 9x9 arena [0, 9] x [0, 9]
(identical FOV = 80 deg, camera height/pitch floor cutoff, >= 3 rays, own tile excluded).

Strictly causal (same pose info as B's query): when predicting frame s = t + 1 from step t, the target
frustum is computed from current pose P[t] = P[s - 1] (NEVER P[s]). Candidate steps are j <= t - W = s - 1 - W
(or j <= min(s - 1 - W, t0 - 1) in real-only free-run). Selection uses greedy frustum cover (most recent wins
ties, filled to k = 8 by frustum overlap desc, recency desc).

Precompute CLI (CPU only):
  python -m pilot_mm.geom [--workers 6]
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np

from .data import ROOT
from .oracle import _greedy
from .raycast import visible_tiles

W, K = 16, 8
_EMPTY_ROOM = np.ones((9, 9), dtype=np.uint8)


def unoccluded_frustum(pos: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """pos [T, 2], direction [T, 2] -> [T, 81] bool unoccluded camera frustum over empty 9x9 arena."""
    return visible_tiles(_EMPTY_ROOM, pos, direction).reshape(len(pos), 81)


def geom_indices(pos: np.ndarray, direction: np.ndarray, W: int = W, k: int = K) -> np.ndarray:
    """Causal geometric greedy-cover indices [T, k] int16 (-1 empty).

    Row s (s >= 1) holds the k past candidate steps j <= s - 1 - W whose unoccluded frustums best cover
    the unoccluded frustum of step t = s - 1 (current pose P[t]; never uses P[s] or maze_layout).
    """
    F = unoccluded_frustum(pos, direction)
    T = F.shape[0]
    out = np.full((T, k), -1, dtype=np.int16)
    for s in range(1, T):
        jmax = s - 1 - W
        if jmax < 0:
            continue
        tgt = F[s - 1]                                         # strictly causal: current pose P[t]
        vc = np.nonzero(tgt)[0]
        if not vc.size:
            continue
        n_cand = jmax + 1
        cov = F[:n_cand][:, vc]
        chosen, _ = _greedy(cov, cov.sum(1), k, n_cand)
        out[s, :len(chosen)] = chosen
    return out


def geom_freerun(pos: np.ndarray, direction: np.ndarray, t0: int, horizon: int,
                 W: int = W, k: int = K, real_only: bool = False) -> np.ndarray:
    """Geometric picker indices [horizon, k] int16 for a free-run from t0 (target frames s = t0 .. t0 + horizon - 1).

    Causal: target frustum for s = t + 1 uses P[t] = P[s - 1].
    real_only=False: candidates j <= s - 1 - W (normal free-run, may include generated steps j >= t0).
    real_only=True:  candidates j <= min(s - 1 - W, t0 - 1) (real pre-t0 steps only).
    """
    F = unoccluded_frustum(pos, direction)
    out = np.full((horizon, k), -1, dtype=np.int16)
    for i in range(horizon):
        s = t0 + i
        jmax = min(s - 1 - W, t0 - 1) if real_only else (s - 1 - W)
        if jmax < 0:
            continue
        vc = np.nonzero(F[s - 1])[0]                           # strictly causal: P[t]
        if not vc.size:
            continue
        n_cand = jmax + 1
        cov = F[:n_cand][:, vc]
        chosen, _ = _greedy(cov, cov.sum(1), k, n_cand)
        out[i, :len(chosen)] = chosen
    return out


def rollout_geom_masked(frustum: np.ndarray, start_s: int, L: int, W: int = W, k: int = K) -> np.ndarray:
    """Exact causal pre-rollout real-only (j < start_s) geometric frustum picks for training rollout.

    For rollout step i (0..L-1), current pose is P[t] = P[start_s + i] (strictly causal for predicting frame start_s+i+1).
    Candidates are strictly j <= min(start_s + i - W, start_s - 1). Returns [L, k] int64 (-1 empty).
    """
    F = np.asarray(frustum, dtype=bool)
    out = np.full((L, k), -1, dtype=np.int64)
    for i in range(L):
        t = start_s + i
        jmax = min(t - W, start_s - 1)
        if jmax < 0:
            continue
        vc = np.nonzero(F[t])[0]
        if not vc.size:
            continue
        n_cand = jmax + 1
        cov = F[:n_cand][:, vc]
        chosen, _ = _greedy(cov, cov.sum(1), k, n_cand)
        out[i, :len(chosen)] = chosen
    return out


def _one(job):
    pos, direction = job
    return geom_indices(pos, direction, W, K)


def precompute(split: str, workers: int = 6):
    files = ([os.path.join(ROOT, "eval_labels.npz")] if split == "eval"
             else sorted(glob.glob(os.path.join(ROOT, "train_labels_part*.npz"))))
    names, idxs = [], []
    t0 = time.time()
    for f in files:
        d = np.load(f)
        jobs = list(zip(d["agent_pos"], d["agent_dir"]))       # never loads maze_layout or vis
        with Pool(workers) as p:
            res = p.map(_one, jobs, chunksize=8)
        names += list(d["names"])
        idxs += res
        print(f"[geom {split}] {os.path.basename(f)}: {len(d['names'])} done ({time.time() - t0:.0f}s)", flush=True)
    out = os.path.join(ROOT, f"geom_{split}.npz")
    np.savez_compressed(out + ".tmp.npz", names=np.array(names), geom_idx=np.stack(idxs), W=W, k=K)
    os.replace(out + ".tmp.npz", out)
    print(f"[geom {split}] wrote {out}: {len(names)} trajectories", flush=True)


def _one_frustum(job):
    pos, direction = job
    return np.packbits(unoccluded_frustum(pos, direction).astype(np.uint8), axis=-1)


def precompute_frustums(split: str, workers: int = 6):
    """Precompute bit-packed unoccluded frustums [N, T, 11] uint8 (~116 MB for train+val, ~5 min on 6 cores)
    for fast L > W j < s training rollouts without re-running ray-casting in DataLoader workers."""
    files = ([os.path.join(ROOT, "eval_labels.npz")] if split == "eval"
             else sorted(glob.glob(os.path.join(ROOT, "train_labels_part*.npz"))))
    names, frusts = [], []
    t0 = time.time()
    for f in files:
        d = np.load(f)
        jobs = list(zip(d["agent_pos"], d["agent_dir"]))
        with Pool(workers) as p:
            res = p.map(_one_frustum, jobs, chunksize=8)
        names += list(d["names"])
        frusts += res
        print(f"[geom_frustum {split}] {os.path.basename(f)}: {len(d['names'])} done ({time.time() - t0:.0f}s)", flush=True)
    out = os.path.join(ROOT, f"geom_frustum_{split}.npz")
    np.savez_compressed(out + ".tmp.npz", names=np.array(names), frustum_packed=np.stack(frusts))
    os.replace(out + ".tmp.npz", out)
    print(f"[geom_frustum {split}] wrote {out}: {len(names)} trajectories", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--splits", nargs="+", default=["eval", "train"])
    ap.add_argument("--frustums_only", action="store_true",
                    help="precompute bit-packed unoccluded frustums for fast L > W j < s Geom training rollouts")
    a = ap.parse_args()
    for s in a.splits:
        if a.frustums_only:
            precompute_frustums(s, a.workers)
        else:
            precompute(s, a.workers)
