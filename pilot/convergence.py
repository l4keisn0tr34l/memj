"""Validation-loss curves (one PNG per run) and the convergence check agreed with the user:
flag any run whose validation loss fell by more than 2% over the last 3k steps.

Usage: python -m pilot.convergence --runs runs --out results --figs figures/val_curves
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

THRESH = 0.02
WINDOW = 3000


def read_val(run_dir):
    steps, tf, ro = [], [], []
    for line in open(os.path.join(run_dir, "train_log.jsonl")):
        d = json.loads(line)
        if "val" in d:
            if steps and d["step"] <= steps[-1]:      # resumed run: keep the latest record per step
                k = steps.index(d["step"]) if d["step"] in steps else None
                if k is not None:
                    steps, tf, ro = steps[:k], tf[:k], ro[:k]
            steps.append(d["step"]); tf.append(d["val"]["loss_tf"]); ro.append(d["val"]["loss_ro"])
    return np.array(steps), np.array(tf), np.array(ro)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figs", default="figures/val_curves")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figs, exist_ok=True)
    rows = []
    groups = defaultdict(list)
    for rd in sorted(glob.glob(os.path.join(args.runs, "*"))):
        if not os.path.exists(os.path.join(rd, "train_log.jsonl")):
            continue
        name = os.path.basename(rd)
        steps, tf, ro = read_val(rd)
        if len(steps) == 0:
            continue
        tot = tf + ro
        last = steps[-1]
        drop = None
        if last - WINDOW in steps:
            v0 = tot[list(steps).index(last - WINDOW)]
            drop = (v0 - tot[-1]) / v0
        rows.append({"run": name, "last_step": int(last), "val_total": float(tot[-1]), "drop_last_3k": None if drop is None else float(drop),
                     "flag": bool(drop is not None and drop > THRESH), "done": os.path.exists(os.path.join(rd, "result.json"))})
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(steps, tf, label="val teacher-forced")
        ax.plot(steps, ro, label="val rollout (4-step)")
        ax.plot(steps, tot, label="val total", color="k", lw=2)
        ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend()
        ax.set_title(f"{name}" + (f"  (drop over last 3k: {100 * drop:.2f}%)" if drop is not None else ""))
        fig.savefig(os.path.join(args.figs, f"{name}.png"), dpi=90, bbox_inches="tight")
        plt.close(fig)
        arch, setting, v, seed = name.split("_")
        groups[(arch, setting)].append((v, seed, steps, tot))
    # one overview per group
    for (arch, setting), items in groups.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        for v, seed, steps, tot in sorted(items):
            ax.plot(steps, tot, label=f"{v} {seed}", alpha=0.8)
        ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("val total loss"); ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=3); ax.set_title(f"{arch} / {setting}: validation loss, all runs")
        fig.savefig(os.path.join(args.figs, f"_overview_{arch}_{setting}.png"), dpi=90, bbox_inches="tight")
        plt.close(fig)
    lines = ["| run | last step | val total | drop over last 3k steps | > 2%? |", "|---|---|---|---|---|"]
    for r in rows:
        d = "n/a" if r["drop_last_3k"] is None else f"{100 * r['drop_last_3k']:.2f}%"
        lines.append(f"| {r['run']} | {r['last_step']} | {r['val_total']:.4f} | {d} | {'YES' if r['flag'] else ''} |")
    flagged = [r["run"] for r in rows if r["flag"]]
    lines.append(f"\nFlagged runs ({len(flagged)}): {', '.join(flagged) if flagged else 'none'}")
    open(os.path.join(args.out, "convergence.md"), "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(os.path.join(args.out, "convergence.json"), "w"), indent=1)
    print("\n".join(lines[-1:]))


if __name__ == "__main__":
    main()
