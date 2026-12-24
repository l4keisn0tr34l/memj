"""B-content report: B without pose (Bc) vs B, A, D, E. Usage: python scripts/bcontent_report.py [> results/bcontent.md]"""
import json
import os

import numpy as np

SRC = {"Bc": "runs_followup", "B": "runs", "A": "runs", "D": "runs", "E": "runs"}
NAMES = {"Bc": "B without pose", "B": "B (pose)", "A": "A window", "D": "D oracle", "E": "E random"}
CATS = ["memory", "novel", "in_window"]
BINS = ["1-1", "2-10", "11-25", "26-50", "51-100", "1-100"]


def load(v, setting, s):
    p = os.path.join(SRC[v], f"dec_{setting}_{v}_s{s}", "result.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{100*np.mean(xs):.1f} ± {100*np.std(xs):.1f}" if len(xs) > 1 else f"{100*xs[0]:.1f}"


for setting in ("revisit", "control"):
    R = {v: [load(v, setting, s) for s in range(3)] for v in SRC}
    n_bc = sum(r is not None for r in R["Bc"])
    print(f"\n## {setting} (B without pose: {n_bc}/3 seeds; mean ± std over seeds, %)\n")
    for mode in ("free_running", "teacher_forced"):
        print(f"**{mode.replace('_', '-')}, horizons 1-100**\n")
        print("| variant | " + " | ".join(CATS) + " |\n|---|" + "---|" * len(CATS))
        for v in SRC:
            print(f"| {NAMES[v]} | " + " | ".join(ms([r[mode]['bins']['1-100'][c] if r else None for r in R[v]]) for c in CATS) + " |")
        print()
    print("**free-running, memory cells by horizon bin**\n")
    print("| variant | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
    for v in SRC:
        print(f"| {NAMES[v]} | " + " | ".join(ms([r['free_running']['bins'][b]['memory'] if r else None for r in R[v]]) for b in BINS) + " |")
    print()
    for mode in ("free_running", "teacher_forced"):
        print(f"**retrieval, {mode.replace('_', '-')}, 1-100**\n")
        print("| variant | precision vs oracle set | useful rate | share real |\n|---|---|---|---|")
        for v in ("Bc", "B", "D", "E"):
            g = lambda k: ms([r[mode]['retrieval']['1-100'][k] if r and 'retrieval' in r[mode] else None for r in R[v]])
            print(f"| {NAMES[v]} | {g('precision_vs_oracle')} | {g('useful_rate')} | {g('frac_real')} |")
        print()
    # E restricted to real items only (E-real, evaluation only, like F-real)
    ER = [json.load(open(p)) if os.path.exists(p := f"runs/dec_{setting}_E_s{s}/result_ereal.json") else None for s in range(3)]
    if any(ER):
        print("**E restricted to real (prefix) items only (E-real), free-running 1-100**\n")
        print("| variant | memory | novel | in_window | share real |\n|---|---|---|---|---|")
        for nm, rs, fn in (("E random", R["E"], None), ("E-real", ER, None), ("B without pose", R["Bc"], None)):
            print(f"| {nm} | " + " | ".join(ms([r['free_running']['bins']['1-100'][c] if r else None for r in rs]) for c in CATS)
                  + " | " + ms([r['free_running']['retrieval']['1-100']['frac_real'] if r else None for r in rs]) + " |")
        print()
        d = [100 * (a['free_running']['bins']['1-100']['memory'] - b['free_running']['bins']['1-100']['memory'])
             for a, b in zip(R["Bc"], ER) if a and b]
        if d:
            print("- free-running: B without pose − E-real, memory 1-100: " + ", ".join(f"{x:+.1f}" for x in d) + f" (mean {np.mean(d):+.1f})\n")
    if setting == "revisit" and os.path.exists("results/diag_scores.json"):
        sc = json.load(open("results/diag_scores.json"))
        print("**retrieval score peakedness (teacher-forced, test segment; 1.0 = uniform)**\n")
        print("| variant | entropy over all candidates (norm.) | entropy over selected k (norm.) | score std | mean top-1 prob (uniform = 0.0044) |\n|---|---|---|---|---|")
        for v in ("Bc", "B"):
            rs = [sc.get(f"dec_revisit_{v}_s{s}") for s in range(3)]
            rs = [r for r in rs if r]
            if rs:
                g = lambda k, f="{:.3f}": " / ".join(f.format(r[k]) for r in rs)
                print(f"| {NAMES[v]} ({len(rs)} seeds) | {g('entropy_all_candidates_normalised')} | {g('entropy_selected_k_normalised')} | {g('score_std_across_candidates', '{:.1f}')} | {g('mean_top1_prob')} |")
        print()
    print("**paired differences per seed, memory cells 1-100 (pp)**\n")
    for mode in ("free_running", "teacher_forced"):
        for other in ("E", "A", "B"):
            d = [100 * (a[mode]['bins']['1-100']['memory'] - b[mode]['bins']['1-100']['memory'])
                 for a, b in zip(R["Bc"], R[other]) if a and b]
            if d:
                print(f"- {mode.replace('_', '-')}: B without pose − {NAMES[other]}: " + ", ".join(f"{x:+.1f}" for x in d) + f" (mean {np.mean(d):+.1f})")
    print()
