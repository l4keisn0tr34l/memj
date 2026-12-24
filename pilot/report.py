"""Stage 5: aggregate result.json files into tables (results/summary.md, results/summary.json) and plots (figures/).

Usage: python -m pilot.report --runs runs --out results
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

CATS_MAIN = ["memory", "novel", "in_window"]
BINS = ["1-1", "2-10", "11-25", "26-50", "51-100", "1-100"]
EXACT = ["1", "10", "25", "50", "100"]
VARIANT_NAMES = {"Bs": "B-nopose-supervised", "Bu": "B-util", "Bh": "B-soft2hard", "A": "A window", "B": "B learned retr.", "C": "C full history", "D": "D oracle retr.",
                 "E": "E random retr.", "F": "F similarity retr.", "G": "G GRU", "Bc": "B-content (no pose in query/keys)"}


def load(runs_dir):
    groups = defaultdict(dict)   # (arch, setting) -> variant -> seed -> result
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "result.json"))):
        r = json.load(open(p))
        m = r["meta"]
        groups[(m["arch"], m["setting"])].setdefault(m["variant"], {})[m["seed"]] = r
    return groups


def ms(vals):
    v = np.array(vals, dtype=float)
    return (float(v.mean()), float(v.std(ddof=0)) if len(v) > 1 else 0.0, len(v))


def fmt(m, s, n=None, pct=True):
    k = 100 if pct else 1
    return f"{m * k:.1f} ± {s * k:.1f}" if pct else f"{m:.3f} ± {s:.3f}"


def get(r, mode, kind, key, cat, sub=None):
    d = r[mode] if sub is None else r[mode][sub]
    return d[kind][key][cat]


BASELINES = {}   # setting -> name -> result (filled in main from runs_baselines/)
BASELINE_NAMES = {"majority": "baseline: majority class", "copy_last": "baseline: copy last real obs"}


def table_acc(vs, mode, kind, keys, cat, sub=None, setting=None):
    rows = []
    for v in sorted(vs):
        seeds = vs[v]
        cells = []
        for key in keys:
            vals = [get(seeds[s], mode, kind, key, cat, sub) for s in sorted(seeds)]
            cells.append(fmt(*ms(vals)[:2]))
        rows.append(f"| {VARIANT_NAMES.get(v, v)} | " + " | ".join(cells) + f" | {len(seeds)} |")
    if setting is not None and sub is None:
        for bname, br in sorted(BASELINES.get(setting, {}).items()):
            cells = [f"{100 * br[mode][kind][key][cat]:.1f}" if key in br[mode][kind] else "n/a" for key in keys]
            rows.append(f"| *{BASELINE_NAMES[bname]}* | " + " | ".join(cells) + " | – |")
    head = f"| variant | " + " | ".join(keys) + " | seeds |\n|---|" + "---|" * (len(keys) + 1)
    return head + "\n" + "\n".join(rows)


def paired(vs, a, b, mode, kind, key, cat, sub=None):
    """Paired over seeds: mean and std of (b - a)."""
    if a not in vs or b not in vs:
        return None
    common = sorted(set(vs[a]) & set(vs[b]))
    if not common:
        return None
    d = [get(vs[b][s], mode, kind, key, cat, sub) - get(vs[a][s], mode, kind, key, cat, sub) for s in common]
    return {"mean": float(np.mean(d)), "std": float(np.std(d)), "per_seed": d, "n": len(d)}


def plot_group(vs, arch, setting, out_dir, mode="free_running", smooth=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"A": "#1f77b4", "B": "#d62728", "C": "#9467bd", "D": "#2ca02c", "E": "#7f7f7f", "F": "#ff7f0e", "G": "#8c564b"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=False)
    for ax, cat in zip(axes, CATS_MAIN):
        for v in sorted(vs):
            curves = np.array([vs[v][s][mode]["per_step"][cat] for s in sorted(vs[v])])
            mean = curves.mean(0)
            if smooth > 1:
                k = np.ones(smooth) / smooth
                pad = np.pad(mean, (smooth // 2, smooth // 2), mode="edge")
                mean_s = np.convolve(pad, k, mode="valid")
            else:
                mean_s = mean
            h = np.arange(1, len(mean) + 1)
            ax.plot(h, mean_s, color=colors.get(v), lw=1.8, label=VARIANT_NAMES.get(v, v))
            if curves.shape[0] > 1:
                sd = curves.std(0)
                pad = np.pad(sd, (smooth // 2, smooth // 2), mode="edge")
                sd_s = np.convolve(pad, np.ones(smooth) / smooth, mode="valid")
                ax.fill_between(h, mean_s - sd_s, mean_s + sd_s, color=colors.get(v), alpha=0.12)
        ax.set_title(f"{cat} cells")
        ax.set_xlabel("free-running horizon (steps after prefix)" if mode == "free_running" else "test step")
        ax.set_ylabel("cell accuracy")
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 25, 50, 100])
        ax.set_xticklabels(["1", "10", "25", "50", "100"])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{arch} / {setting}: {mode.replace('_', '-')} accuracy vs horizon "
                 f"(mean over seeds, ±1 sd band, {smooth}-step moving average)")
    path = os.path.join(out_dir, f"acc_{arch}_{setting}_{mode}.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_jedi_spread(vs, setting, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"A": "#1f77b4", "B": "#d62728", "D": "#2ca02c", "E": "#7f7f7f"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, cat in zip(axes, CATS_MAIN):
        for v in sorted(vs):
            curves = np.array([vs[v][s]["free_running"]["spread"]["per_step"][cat] for s in sorted(vs[v])])
            ax.plot(np.arange(1, curves.shape[1] + 1), curves.mean(0), color=colors.get(v), label=VARIANT_NAMES[v])
        ax.set_title(f"{cat} cells: pairwise disagreement of 8 samples")
        ax.set_xscale("log"); ax.set_xlabel("horizon"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    path = os.path.join(out_dir, f"jedi_spread_{setting}.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figs", default="figures")
    ap.add_argument("--baselines", default="runs_baselines")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figs, exist_ok=True)
    groups = load(args.runs)
    for p in sorted(glob.glob(os.path.join(args.baselines, "*.json"))):
        r = json.load(open(p))
        BASELINES.setdefault(r["meta"]["setting"], {})[r["meta"]["baseline"]] = r
    md = []
    js = {}
    for (arch, setting), vs in sorted(groups.items()):
        key = f"{arch}/{setting}"
        js[key] = {}
        md.append(f"\n## {arch} / {setting}\n")
        for mode in ("free_running", "teacher_forced"):
            md.append(f"\n### {mode}: accuracy (%) by horizon bin, mean ± sd over seeds\n")
            for cat in CATS_MAIN + ["memory_prefix", "all"]:
                md.append(f"\n**{cat}**\n\n" + table_acc(vs, mode, "bins", BINS, cat, setting=setting))
            md.append(f"\n*Secondary ({mode}): all view cells, including the constant walls outside the map*\n")
            for cat in ["memory_incl_outside", "novel_incl_outside", "in_window_incl_outside", "all_incl_outside"]:
                md.append(f"\n**{cat}**\n\n" + table_acc(vs, mode, "bins", BINS, cat, setting=setting))
            md.append(f"\n{mode}: accuracy (%) at exact horizon h (single step, noisier)\n")
            for cat in CATS_MAIN:
                md.append(f"\n**{cat} (exact h)**\n\n" + table_acc(vs, mode, "exact", EXACT, cat, setting=setting))
            if arch != "dec" or True:
                pass
        # JEDI extras
        if arch == "jedi":
            for sub, label in [("mean_latent", "probe(mean of 8 latents)"), ("mean_prob", "mean of 8 probe distributions")]:
                md.append(f"\n### free_running, {label}: accuracy (%)\n")
                for cat in CATS_MAIN:
                    md.append(f"\n**{cat}**\n\n" + table_acc(vs, "free_running", "bins", BINS, cat, sub))
            md.append("\n### free_running, per-sample accuracy (%): mean ± sd over the 8 samples, averaged over seeds\n")
            md.append("| variant | cat | " + " | ".join(BINS) + " |\n|---|---|" + "---|" * len(BINS))
            for v in sorted(vs):
                for cat in CATS_MAIN:
                    cells = []
                    for b in BINS:
                        per_seed_sd = []
                        per_seed_mean = []
                        for s in vs[v]:
                            ps = [vs[v][s]["free_running"]["per_sample"][i]["bins"][b][cat]
                                  for i in range(len(vs[v][s]["free_running"]["per_sample"]))]
                            per_seed_mean.append(np.mean(ps)); per_seed_sd.append(np.std(ps))
                        cells.append(f"{100 * np.mean(per_seed_mean):.1f} ± {100 * np.mean(per_seed_sd):.2f}")
                    md.append(f"| {VARIANT_NAMES[v]} | {cat} | " + " | ".join(cells) + " |")
            md.append("\n### free_running, spread between samples (pairwise disagreement, %), mean ± sd over seeds\n")
            for cat in CATS_MAIN:
                md.append(f"\n**{cat}**\n\n" + table_acc(vs, "free_running", "bins", BINS, cat, "spread"))
            md.append("\n### teacher_forced, spread between samples (%)\n")
            for cat in CATS_MAIN:
                md.append(f"\n**{cat}**\n\n" + table_acc(vs, "teacher_forced", "bins", BINS, cat, "spread"))
            plot_jedi_spread(vs, setting, args.figs)
        if arch != "dec":
            md.append("\n### probe accuracy on real latents of test-segment observations (readout ceiling)\n")
            md.append("| variant | target encoder | online encoder |\n|---|---|---|")
            for v in sorted(vs):
                t = ms([vs[v][s]["readout_on_real_latents"]["target_encoder"] for s in vs[v]])
                o = ms([vs[v][s]["readout_on_real_latents"]["online_encoder"] for s in vs[v]])
                md.append(f"| {VARIANT_NAMES[v]} | {fmt(*t[:2])} | {fmt(*o[:2])} |")
        # retrieval diagnostics
        md.append("\n### retrieval diagnostics (free-running / teacher-forced), mean over seeds\n")
        md.append("| variant | mode | bin | frac real | precision vs D's set | precision vs D's covering steps | "
                  "recall of covering steps | useful rate |\n|---|---|---|---|---|---|---|---|")
        for v in sorted(vs):
            for mode in ("free_running", "teacher_forced"):
                r0 = vs[v][next(iter(vs[v]))][mode]
                if "retrieval" not in r0:
                    continue
                for b in BINS:
                    vals = {k: np.mean([vs[v][s][mode]["retrieval"][b][k] for s in vs[v]])
                            for k in ("frac_real", "precision_vs_oracle", "precision_vs_oracle_cover",
                                      "recall_of_oracle_cover", "useful_rate")}
                    md.append(f"| {VARIANT_NAMES[v]} | {mode} | {b} | {100 * vals['frac_real']:.1f} | "
                              f"{100 * vals['precision_vs_oracle']:.1f} | {100 * vals['precision_vs_oracle_cover']:.1f} | "
                              f"{100 * vals['recall_of_oracle_cover']:.1f} | {100 * vals['useful_rate']:.1f} |")
        # paired comparisons
        md.append("\n### paired differences over seeds (percentage points, mean ± sd of per-seed differences)\n")
        md.append("| comparison | mode | cat | " + " | ".join(BINS) + " |\n|---|---|---|" + "---|" * len(BINS))
        comps = [("A", "D"), ("A", "B"), ("E", "B"), ("F", "B"), ("C", "B"), ("G", "B"), ("A", "E"), ("A", "C"), ("A", "G"), ("B", "D")]
        js[key]["paired"] = {}
        for a, b in comps:
            for mode in ("free_running", "teacher_forced"):
                for cat in CATS_MAIN:
                    cells = []
                    for bn in BINS:
                        p = paired(vs, a, b, mode, "bins", bn, cat)
                        if p is None:
                            cells.append("n/a")
                            continue
                        js[key]["paired"][f"{b}-{a}/{mode}/{cat}/{bn}"] = p
                        cells.append(f"{100 * p['mean']:+.2f} ± {100 * p['std']:.2f}")
                    if all(c == "n/a" for c in cells):
                        continue
                    md.append(f"| {b} − {a} | {mode} | {cat} | " + " | ".join(cells) + " |")
        # gap closure
        md.append("\n### gap closure on memory cells, (B−A)/(D−A), free-running, from seed-mean accuracies\n")
        md.append("| bin | D−A (pp) | B−A (pp) | closure |\n|---|---|---|---|")
        for bn in BINS:
            pda = paired(vs, "A", "D", "free_running", "bins", bn, "memory")
            pba = paired(vs, "A", "B", "free_running", "bins", bn, "memory")
            if pda and pba:
                clo = pba["mean"] / pda["mean"] if abs(pda["mean"]) > 1e-9 else float("nan")
                md.append(f"| {bn} | {100 * pda['mean']:+.2f} | {100 * pba['mean']:+.2f} | {clo:.2f} |")
        # meta
        md.append("\n### parameters, encoder training, time and memory\n")
        md.append("| variant | seed | total params | predictor | encoder (trainable) | encoder rel. change | "
                  "train min | eval min | peak train VRAM MiB | peak eval VRAM MiB | concurrency |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for v in sorted(vs):
            for s in sorted(vs[v]):
                m = vs[v][s]["meta"]
                md.append(f"| {v} | {s} | {m['params']['total_trainable']:,} | {m['params']['predictor']:,} | "
                          f"{m['encoder_trainable_params']:,} | {m['encoder_change_rel']:.3f} | {m['train_seconds'] / 60:.1f} | "
                          f"{m['eval_seconds'] / 60:.1f} | {m['peak_vram_train_reserved_mib']:.0f} | "
                          f"{m['peak_vram_eval_alloc_mib']:.0f} | {m['concurrent_note']} |")
        for mode in ("free_running", "teacher_forced"):
            plot_group(vs, arch, setting, args.figs, mode)
        js[key]["n_runs"] = {v: sorted(vs[v]) for v in vs}
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("# Aggregated results (generated by pilot/report.py)\n" + "\n".join(md) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(js, f, indent=1)
    print(f"wrote {args.out}/summary.md, {args.out}/summary.json and figures in {args.figs}/")


if __name__ == "__main__":
    main()
