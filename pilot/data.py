"""Stage 1: generate datasets for the revisit and control settings, report stats, render examples.

Usage: python -m pilot.data --out data [--workers 14]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .conventions import CAT_INWIN, CAT_MEM, CAT_NOVEL
from .env import generate_episode

SPLITS = {"train": (4000, 0), "val": (200, 1_000_000), "test": (500, 2_000_000)}
PREFIX = int(os.environ.get("PILOT_PREFIX", 200))
T = PREFIX + 100
W, K = 16, 8
KEYS = ["obs", "act", "pose", "cat", "mem_real", "oracle_idx", "oracle_ncover", "grid0", "reserved"]


def _gen(args):
    seed, control = args
    ep = generate_episode(seed, control, T=T, prefix=PREFIX, W=W, k=K)
    return {k: ep[k] for k in KEYS}


def generate_split(n, base_seed, control, workers):
    # identical map / policy seeds in both settings
    jobs = [(base_seed + i, control) for i in range(n)]
    with Pool(workers) as pool:
        eps = pool.map(_gen, jobs, chunksize=8)
    return {k: np.stack([e[k] for e in eps]) for k in KEYS}


def split_stats(d):
    from .env import PAD, P, view_cells_batch
    pose = d["pose"].astype(np.int64)
    V = view_cells_batch(pose[..., 0] + PAD, pose[..., 1] + PAD, pose[..., 2])[:, PREFIX:]
    inside = (V // P >= PAD) & (V // P < P - PAD) & (V % P >= PAD) & (V % P < P - PAD)
    cat = d["cat"][:, PREFIX:]
    names = [("in_window", CAT_INWIN), ("memory", CAT_MEM), ("novel", CAT_NOVEL)]
    # main counts: in-map cells only (approved change 7); all-cells counts as secondary
    counts = {name: int(((cat == c) & inside).sum()) for name, c in names}
    counts_all = {name: int((cat == c).sum()) for name, c in names}
    tot = sum(counts.values())
    tot_all = sum(counts_all.values())
    mem_real = int((d["mem_real"][:, PREFIX:] & inside).sum())
    oracle_nonempty = float((d["oracle_ncover"][:, PREFIX:] > 0).mean())
    return {
        "episodes": int(cat.shape[0]),
        "test_segment_cells": tot,
        "counts": counts,
        "shares": {k: v / tot for k, v in counts.items()},
        "counts_incl_outside_map": counts_all,
        "shares_incl_outside_map": {k: v / tot_all for k, v in counts_all.items()},
        "memory_with_prefix_sighting": mem_real,
        "memory_only_test_segment_sighting": counts["memory"] - mem_real,
        "frac_test_steps_with_memory_cells": float((((cat == CAT_MEM) & inside).sum(-1) > 0).mean()),
        "frac_test_steps_oracle_nonempty": oracle_nonempty,
        "action_counts": np.bincount(d["act"][:, :-1].ravel(), minlength=4).tolist(),
    }


def render(d, i, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from .env import PAD, N
    cmap = ListedColormap(["#222222", "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4"])
    g = d["grid0"][i][PAD:PAD + N, PAD:PAD + N]
    pose = d["pose"][i].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    ax = axes[0]
    ax.imshow(g, cmap=cmap, vmin=0, vmax=6)
    res = d["reserved"][i][PAD:PAD + N, PAD:PAD + N]
    ax.contour(res, levels=[0.5], colors="white", linewidths=1.5, linestyles="--")
    ax.plot(pose[:PREFIX, 1], pose[:PREFIX, 0], "-", color="cyan", lw=1, alpha=0.8, label="prefix (0-199)")
    ax.plot(pose[PREFIX - 1:, 1], pose[PREFIX - 1:, 0], "-", color="white", lw=2, label="test (200-299)")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title(f"{title}: map at t=0, reserved region dashed")
    # category map for test segment
    cat = d["cat"][i]
    ax = axes[1]
    sh = np.stack([(cat[PREFIX:] == c).sum(-1) for c in (CAT_INWIN, CAT_MEM, CAT_NOVEL)], -1)
    ax.stackplot(np.arange(PREFIX, T), sh.T, labels=["in-window", "memory-resolvable", "novel"],
                 colors=["#9ecae1", "#fd8d3c", "#74c476"])
    ax.set_xlabel("step"); ax.set_ylabel("cells of target view"); ax.legend(fontsize=7)
    ax.set_title("category of target cells in test segment")
    ax = axes[2]
    for j, s in enumerate([PREFIX, PREFIX + 50, T - 1]):
        sub = fig.add_axes([0.70 + 0.09 * j, 0.35, 0.08, 0.3])
        sub.imshow(d["obs"][i][s], cmap=cmap, vmin=0, vmax=6)
        sub.set_xticks([]); sub.set_yticks([]); sub.set_title(f"o_{s}", fontsize=8)
    ax.axis("off"); ax.set_title("egocentric views (agent bottom-centre, facing up)")
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--settings", default="revisit,control")
    ap.add_argument("--figs", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figs, exist_ok=True)
    stats = {}
    for setting, control in [(s, s == "control") for s in args.settings.split(",")]:
        for split, (n, base) in SPLITS.items():
            t0 = time.time()
            d = generate_split(n, base, control, args.workers)
            np.savez_compressed(os.path.join(args.out, f"{setting}_{split}.npz"), **d)
            stats[f"{setting}/{split}"] = split_stats(d)
            print(f"{setting}/{split}: {n} episodes in {time.time() - t0:.0f}s", flush=True)
            if split == "test":
                for i in range(3):
                    render(d, i, f"{args.figs}/example_{setting}_{i}.png", f"{setting} test ep {i}")
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
