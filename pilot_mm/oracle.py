"""Memory Maze cell categories and oracle retrieval sets (D), from ray-cast visibility.

Same conventions as the grid (pilot/conventions.py, pilot/env.py):
  - the predictor at step t holds frames t-W+1..t and predicts frame s = t+1;
  - retrieval / oracle candidates for target s are steps j <= s-1-W (candidate_max);
  - a tile of target frame s is "in window" if last seen at a step >= s-W, "memory" if last seen earlier,
    "novel" if never seen before s. Visibility = ray-cast tiles (pilot_mm/raycast.py, own tile excluded).
Oracle set for target s (teacher-forced / filtered): greedy cover of the memory tiles of frame s by candidate
steps (most recent wins ties), then filled to k by overlap with all tiles visible at s (overlap desc, recency desc),
exactly as pilot/env.py does on the grid. All 81 tiles are in the map (no interior mask needed).

Free-run (evaluation only, user decision 2026-12-24): "in free-run only real steps before t0". For a free-run
from t0 (real frames 0..t0-1 are the history), the oracle set for target s >= t0 uses candidates
j <= min(s-1-W, t0-1); the tiles to cover are the tiles visible at s that were seen in real data at a candidate
step (no window exclusion: the window holds generated frames). See `oracle_freerun`.
"""
from __future__ import annotations

import numpy as np

CAT_INWIN, CAT_MEM, CAT_NOVEL = 0, 1, 2


def _greedy(cover_mem, overlap, k, n_cand):
    """cover_mem [n_cand, m] bool, overlap [n_cand] int -> (chosen list, n_cover)."""
    chosen = []
    if cover_mem.shape[1]:
        unc = np.ones(cover_mem.shape[1], dtype=bool)
        for _ in range(k):
            gains = cover_mem[:, unc].sum(1).astype(np.int64)
            if chosen:
                gains[chosen] = -1
            if gains.max() <= 0:
                break
            j = n_cand - 1 - int(np.argmax(gains[::-1]))      # most recent wins ties
            chosen.append(j)
            unc &= ~cover_mem[j]
            if not unc.any():
                break
    ncov = len(chosen)
    if len(chosen) < k:
        order = np.lexsort((-np.arange(n_cand), -overlap))   # overlap desc, recency desc
        for j in order:
            if len(chosen) >= k:
                break
            if j not in chosen:
                chosen.append(int(j))
    return chosen, ncov


def categories_and_oracle(vis: np.ndarray, W: int = 16, k: int = 8):
    """vis [T,81] bool -> cat [T,81] uint8 (255 = not visible), oracle_idx [T,k] int16 (-1 empty),
    oracle_ncover [T] uint8. oracle_idx[s] is the set for predicting frame s (all entries <= s-1-W)."""
    vis = np.asarray(vis, dtype=bool)
    T, C = vis.shape
    last_seen = np.full(C, -1, dtype=np.int64)
    cat = np.full((T, C), 255, dtype=np.uint8)
    oracle_idx = np.full((T, k), -1, dtype=np.int16)
    ncover = np.zeros(T, dtype=np.uint8)
    for s in range(T):
        vc = np.nonzero(vis[s])[0]
        if s > 0 and vc.size:
            ls = last_seen[vc]
            cs = np.where(ls < 0, CAT_NOVEL, np.where(ls >= s - W, CAT_INWIN, CAT_MEM))
            cat[s, vc] = cs
            jmax = s - 1 - W
            if jmax >= 0:
                n_cand = jmax + 1
                mem = vc[cs == CAT_MEM]
                chosen, nc = _greedy(vis[:n_cand][:, mem], vis[:n_cand][:, vc].sum(1), k, n_cand)
                oracle_idx[s, :len(chosen)] = chosen
                ncover[s] = nc
        last_seen[vc] = s
    return cat, oracle_idx, ncover


def oracle_freerun(vis: np.ndarray, t0: int, horizon: int, W: int = 16, k: int = 8):
    """Oracle sets for a free-run from t0 (history = real frames 0..t0-1, predictions for frames t0..t0+horizon-1).
    Returns idx [horizon, k] int16 (row i = target frame t0+i; candidates j <= min(t0+i-1-W, t0-1), all real)."""
    vis = np.asarray(vis, dtype=bool)
    out = np.full((horizon, k), -1, dtype=np.int16)
    for i in range(horizon):
        s = t0 + i
        jmax = min(s - 1 - W, t0 - 1)
        if jmax < 0:
            continue
        n_cand = jmax + 1
        vc = np.nonzero(vis[s])[0]
        cov = vis[:n_cand][:, vc]
        tgt = cov.any(0)                                   # tiles of frame s seen in real data at a candidate step
        chosen, _ = _greedy(cov[:, tgt], cov.sum(1), k, n_cand)
        out[i, :len(chosen)] = chosen
    return out


def greedy_cover_step_masked(mask_grid: np.ndarray, tgt_step: int, max_cand_excl: int, W: int = 16, k: int = 8) -> np.ndarray:
    """Single-step greedy cover over candidates j <= min(tgt_step - 1 - W, max_cand_excl - 1) (strictly j < max_cand_excl).

    mask_grid: [T, 81] bool (ray-cast `vis` for D, or unoccluded frustum `F` for Geom).
    When used for D, pass tgt_step = s + i + 1 (predicting frame s+i+1); for Geom causal P[t], pass tgt_step = s + i.
    Wait: for exact parity with oracle_freerun / geom_freerun, use `rollout_oracle_masked` / `rollout_geom_masked` below.
    """
    jmax = min(tgt_step - 1 - W, max_cand_excl - 1)
    out = np.full((k,), -1, dtype=np.int64)
    if jmax < 0:
        return out
    n_cand = jmax + 1
    vc = np.nonzero(mask_grid[tgt_step])[0]
    if not vc.size:
        return out
    cov = mask_grid[:n_cand][:, vc]
    tgt = cov.any(0)
    chosen, _ = _greedy(cov[:, tgt], cov.sum(1), k, n_cand)
    out[:len(chosen)] = chosen
    return out


def rollout_oracle_masked(vis: np.ndarray, start_s: int, L: int, W: int = 16, k: int = 8) -> np.ndarray:
    """Exact pre-rollout real-only (j < start_s) oracle picks for training rollout predicting frames start_s+1 .. start_s+L.

    For rollout step i (0..L-1), input step is t = start_s + i, predicted frame is p = start_s + i + 1.
    Candidates are strictly j <= min(t - W, start_s - 1) = min(start_s + i - W, start_s - 1).
    Returns [L, k] int64 (-1 empty). Matches `oracle_freerun` convention identically.
    """
    vis = np.asarray(vis, dtype=bool)
    out = np.full((L, k), -1, dtype=np.int64)
    for i in range(L):
        p = start_s + i + 1
        jmax = min(start_s + i - W, start_s - 1)
        if jmax < 0:
            continue
        n_cand = jmax + 1
        vc = np.nonzero(vis[p])[0]
        if not vc.size:
            continue
        cov = vis[:n_cand][:, vc]
        tgt = cov.any(0)
        chosen, _ = _greedy(cov[:, tgt], cov.sum(1), k, n_cand)
        out[i, :len(chosen)] = chosen
    return out


def seen_age_freerun(vis: np.ndarray, t0: int, horizon: int):
    """Free-run categories relative to real data before t0: for target frame t0+i, per tile: -1 = not visible,
    -2 = visible and never seen in frames 0..t0-1, else age = (t0+i) - last real sighting (>= i+1)."""
    vis = np.asarray(vis, dtype=bool)
    T, C = vis.shape
    seen = vis[:t0]
    any_seen = seen.any(0)
    last = np.where(any_seen, t0 - 1 - np.argmax(seen[::-1], axis=0), -1)
    out = np.full((horizon, C), -1, dtype=np.int32)
    for i in range(horizon):
        s = t0 + i
        v = vis[s]
        out[i, v & ~any_seen] = -2
        m = v & any_seen
        out[i, m] = s - last[m]
    return out
