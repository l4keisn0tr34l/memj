"""CPU-only Memory Maze baseline & age-anomaly audit script.

Computes exact trivial baselines on the official 1,000-episode Memory Maze eval split:
  1. Global majority class (always predict FREE)
  2. Per-tile (y, x) empirical prior fitted strictly on the frozen 11,100-trajectory training split
  3. Wall fraction, border fraction, and per-age-bin composition (explaining the 301+ age anomaly)
  4. Re-normalised comparison of mm_A_s0 and mm_B_s0 relative to [majority floor, judge ceiling].

Runs entirely on CPU (touches zero GPU memory) so it is safe to run alongside GPU training.
"""
from __future__ import annotations

import json
import os
import numpy as np

from pilot_mm import dataset as ds
from pilot_mm.data import unpack_vis
from pilot_mm.evaluate import AGE_BINS, HBINS, HORIZON, T0S
from pilot_mm.oracle import seen_age_freerun


def main():
    man = ds.load_manifest()
    # 1. Fit per-tile (y, x) wall prior strictly on the frozen training split
    tr_lab = ds.load_labels(man["train"], "train", keys=("layout",))
    tr_wall = (tr_lab["layout"] == 0).reshape(-1, 81)  # True = wall
    tile_wall_prob = tr_wall.mean(axis=0)              # [81]
    tile_prior_pred = tile_wall_prob >= 0.5            # [81] bool: predict wall if P(wall) >= 0.5

    # 2. Evaluate on official eval split (all 1,000 episodes)
    ev_lab = ds.load_labels(man["eval"], "eval", keys=("vis", "layout"))
    N = len(man["eval"])

    border_mask = np.zeros((9, 9), dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
    border_flat = border_mask.reshape(81)

    keys = ["all", "never", "seen"] + [f"age_{a}_{b}" for a, b in AGE_BINS]
    stats = {k: {"n": 0, "wall": 0, "border": 0, "prior_ok": 0} for k in keys}

    for i in range(N):
        vis = unpack_vis(ev_lab["vis"][i]).reshape(-1, 81)
        wall = (ev_lab["layout"][i].reshape(81) == 0)
        prior_ok_tile = (tile_prior_pred == wall)
        for s0 in T0S:
            ag = seen_age_freerun(vis, s0, HORIZON)
            v = vis[s0:s0 + HORIZON]
            w = np.broadcast_to(wall[None, :], v.shape)
            bd = np.broadcast_to(border_flat[None, :], v.shape)
            po = np.broadcast_to(prior_ok_tile[None, :], v.shape)

            def acc(k, m):
                s = stats[k]
                s["n"] += int(m.sum())
                s["wall"] += int((w & m).sum())
                s["border"] += int((bd & m).sum())
                s["prior_ok"] += int((po & m).sum())

            acc("all", v)
            acc("never", v & (ag == -2))
            seen = v & (ag > 0)
            acc("seen", seen)
            for alo, ahi in AGE_BINS:
                acc(f"age_{alo}_{ahi}", seen & (ag >= alo) & (ag <= ahi))

    out = {
        "n_train_layouts": int(tr_wall.shape[0]),
        "n_eval_episodes": N,
        "train_tile_wall_prob_min": float(tile_wall_prob.min()),
        "train_tile_wall_prob_max": float(tile_wall_prob.max()),
        "n_tiles_prior_wall": int(tile_prior_pred.sum()),
        "bins": {},
    }
    print(f"Train split ({tr_wall.shape[0]} trajs): tiles with P(wall)>=0.5 = {int(tile_prior_pred.sum())}/81 "
          f"(min={tile_wall_prob.min():.3f}, max={tile_wall_prob.max():.3f})")
    print(f"{'bin':18s} | {'n':>9s} | {'wall%':>6s} | {'border%':>7s} | {'always_free%':>12s} | {'tile_prior%':>11s}")
    print("-" * 76)
    for k in keys:
        s = stats[k]
        n = max(s["n"], 1)
        wf = s["wall"] / n
        bf = s["border"] / n
        af = 1.0 - wf
        tp = s["prior_ok"] / n
        out["bins"][k] = {
            "n": s["n"],
            "wall_frac": wf,
            "border_frac": bf,
            "always_free_acc": af,
            "tile_prior_acc": tp,
        }
        print(f"{k:18s} | {s['n']:9d} | {wf*100:5.1f}% | {bf*100:6.1f}% | {af*100:11.2f}% | {tp*100:10.2f}%")

    os.makedirs("results", exist_ok=True)
    with open("results/mm_baselines_audit.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote results/mm_baselines_audit.json")


if __name__ == "__main__":
    main()
