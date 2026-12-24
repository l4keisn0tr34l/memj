"""B-util: utility of memories over training (user, 25 Dec).

Top row: mean single-item utility u_j = CE(no memory) - CE({j}) over the 16 candidates per target, with a band of
± the mean per-target std across the 16 candidates. Bottom row: mean utility of the scorer's top 8 versus the 8 random
other candidates. If the scorer improves, the top-8 line rises above the random-8 line. Values are logged every 100
steps from a single training batch; thick lines are a 5-point (500-step) rolling mean, thin lines the raw values.
Usage: python scripts/plot_util.py [run dirs...]  (default: runs_followup/dec_revisit_Bu_s*)
"""
import glob
import os
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
WARM = 2000


def load(rdir):
    rows = [json.loads(l) for l in open(f"{rdir}/train_log.jsonl")]
    rows = [r for r in rows if "util_mean" in r and "step" in r]
    k = lambda key: np.array([r[key] for r in rows])
    return k("step"), {key: k(key) for key in ("util_mean", "util_std", "util_top8", "util_rand", "util_best")}


def smooth(x, n=5):
    if len(x) < n:
        return x
    c = np.convolve(x, np.ones(n) / n, mode="valid")
    return np.concatenate([np.full(n - 1, np.nan), c])


def main():
    runs = sys.argv[1:] or sorted(glob.glob("runs_followup/dec_revisit_Bu_s*"))
    out = "figures/butil_utility_over_training.png"  # copied into reports/ by refresh_reports.sh
    if os.environ.get("PLOT_OUT"):
        out = os.environ["PLOT_OUT"]
    fig, axes = plt.subplots(2, len(runs), figsize=(4.2 * len(runs), 6.4), sharex=True, sharey="row", squeeze=False)
    for i, rdir in enumerate(runs):
        step, d = load(rdir)
        name = rdir.rstrip("/").split("_")[-1]
        a = axes[0, i]
        m, sd = smooth(d["util_mean"]), smooth(d["util_std"])
        a.fill_between(step, m - sd, m + sd, color=BLUE, alpha=0.15, lw=0)
        a.plot(step, d["util_mean"], color=BLUE, lw=0.6, alpha=0.4)
        a.plot(step, m, color=BLUE, lw=2)
        a.set_title(f"seed {name[1:]}", color=INK, fontsize=10)
        b = axes[1, i]
        for key, col, lab in (("util_top8", BLUE, "scorer's top 8"), ("util_rand", ORANGE, "8 random others")):
            b.plot(step, d[key], color=col, lw=0.6, alpha=0.4)
            b.plot(step, smooth(d[key]), color=col, lw=2, label=lab)
        for ax in (a, b):
            ax.axhline(0, color=INK2, lw=0.8)
            ax.axvline(WARM, color=INK2, lw=0.8, ls="--")
            ax.grid(color=GRID, lw=0.6)
            ax.tick_params(colors=INK2, labelsize=8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        b.set_xlabel("training step", color=INK2, fontsize=9)
    axes[0, 0].set_ylabel("mean utility, 16 candidates\n(band: ± per-target std)", color=INK2, fontsize=9)
    axes[1, 0].set_ylabel("mean utility (nats per cell)", color=INK2, fontsize=9)
    axes[0, 0].text(WARM, axes[0, 0].get_ylim()[1], " utility loss on", color=INK2, fontsize=8, va="top")
    axes[1, -1].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("B-util: how useful single memories are over training "
                 "(u = CE without memory − CE with that memory alone)", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
