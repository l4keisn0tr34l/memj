"""Retrieval-without-pose report (revisit, decoder, 3 seeds): B without pose, the supervised diagnostic (Bs) and the
fixes (Bu, Bh) against B, A, D, E and E-real. Variants that have not finished yet are left out.

Retrieval measures come from result_cov.json (re-evaluation with joint coverage and redundancy, same seeds, same
accuracies) when it exists, else result.json. E-real = E's checkpoints evaluated on real (prefix) items only.

Success criterion (user, 25 Dec): a fix helps only if it beats E-real on free-run memory accuracy (1-100) in all
3 seeds by more than the seed spread. Seed spread = the std of the 3 per-seed paired differences X - E-real
(user, 25 Dec; same seed number = same data order and initialisation seed).
Gap closed: (X - E-real) / (Bs - E-real) and (X - E-real) / (D - E-real), on seed means.

Usage: .venv/bin/python scripts/retrieval_report.py > results/retrieval_nopose.md
"""
import json
import os

import numpy as np

SRC = {"Bc": "runs_followup", "Bs": "runs_followup", "Bu": "runs_followup", "Bh": "runs_followup",
       "B": "runs", "A": "runs", "D": "runs", "E": "runs", "Ereal": "runs"}
NAMES = {"Bc": "B without pose", "Bs": "Bs (supervised, diagnostic)", "Bu": "B-util", "Bh": "B-soft2hard",
         "B": "B (pose)", "A": "A window", "D": "D oracle", "E": "E random", "Ereal": "E-real"}
FIXES = ("Bu", "Bh")
CATS = ["memory", "novel", "in_window"]
BINS = ["1-1", "2-10", "11-25", "26-50", "51-100", "1-100"]
RKEYS = [("precision_vs_oracle", "precision vs D's set"), ("useful_rate", "useful rate (precision vs covering set)"),
         ("joint_coverage", "joint coverage"), ("redundancy_cos", "redundancy (mean pair cos)"),
         ("frac_real", "share real")]


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load(v, s, cov):
    run = os.path.join(SRC[v], f"dec_revisit_{'E' if v == 'Ereal' else v}_s{s}")
    base = "result_ereal" if v == "Ereal" else "result"
    if cov and (r := _load(os.path.join(run, base + "_cov.json"))):
        return r
    return _load(os.path.join(run, base + ".json"))


def pct(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{100*np.mean(xs):.1f} ± {100*np.std(xs):.1f}" if len(xs) > 1 else f"{100*xs[0]:.1f}"


def num(xs, f="{:.3f}"):
    xs = [x for x in xs if x is not None]
    return " / ".join(f.format(x) for x in xs) if xs else "n/a"


def mem(r, mode="free_running"):
    return r[mode]["bins"]["1-100"]["memory"] if r else None


R = {v: [load(v, s, cov=False) for s in range(3)] for v in SRC}
RC = {v: [load(v, s, cov=True) for s in range(3)] for v in SRC}
have = [v for v in SRC if all(R[v])]
missing = [v for v in SRC if v not in have and any(R[v])]
print("# Retrieval without pose: revisit, decoder, 3 seeds (mean ± std over seeds, %)\n")
if missing:
    print("Incomplete (left out): " + ", ".join(f"{NAMES[v]} ({sum(r is not None for r in R[v])}/3)" for v in missing) + "\n")

for mode in ("free_running", "teacher_forced"):
    print(f"## {mode.replace('_', '-')}, horizons 1-100\n")
    print("| variant | " + " | ".join(CATS) + " |\n|---|" + "---|" * len(CATS))
    for v in have:
        print(f"| {NAMES[v]} | " + " | ".join(pct([r[mode]['bins']['1-100'][c] for r in R[v]]) for c in CATS) + " |")
    print()

print("## free-running, memory cells by horizon bin\n")
print("| variant | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
for v in have:
    print(f"| {NAMES[v]} | " + " | ".join(pct([r['free_running']['bins'][b]['memory'] for r in R[v]]) for b in BINS) + " |")
print()

for mode in ("free_running", "teacher_forced"):
    print(f"## retrieval, {mode.replace('_', '-')}, 1-100 (redundancy is a cosine, not %)\n")
    print("| variant | " + " | ".join(n for _, n in RKEYS) + " |\n|---|" + "---|" * len(RKEYS))
    for v in have:
        if v == "A":
            continue
        cells = []
        for k, _ in RKEYS:
            xs = [r[mode].get("retrieval", {}).get("1-100", {}).get(k) if r else None for r in RC[v]]
            cells.append(num(xs, "{:.3f}") if k == "redundancy_cos" else pct(xs))
        print(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
    print()

sc = _load("results/diag_scores.json") or {}
print("## score peakedness (teacher-forced, test segment; per seed; 1.0 = uniform)\n")
print("| variant | entropy, all candidates | entropy, selected 8 | mean top-1 prob (uniform 0.0044) |\n|---|---|---|---|")
for v in ("B", "Bc", "Bs") + FIXES:
    rs = [sc.get(f"dec_revisit_{v}_s{s}") for s in range(3)]
    if all(rs):
        print(f"| {NAMES[v]} | {num([r['entropy_all_candidates_normalised'] for r in rs])} | "
              f"{num([r['entropy_selected_k_normalised'] for r in rs])} | {num([r['mean_top1_prob'] for r in rs], '{:.4f}')} |")
print()

print("## paired differences per seed, free-running memory 1-100 (pp)\n")
for x in [v for v in ("Bs",) + FIXES if v in have]:
    for other in ("Ereal", "Bc", "E", "D", "B") + (("Bs",) if x != "Bs" else ()):
        if other in have:
            d = [100 * (mem(a) - mem(b)) for a, b in zip(R[x], R[other])]
            print(f"- {NAMES[x]} − {NAMES[other]}: " + ", ".join(f"{z:+.1f}" for z in d) + f" (mean {np.mean(d):+.1f})")
    print()

print("## success criterion against E-real and gap closed\n")
er = np.array([mem(r) for r in R["Ereal"]])
for x in [v for v in ("Bs",) + FIXES if v in have]:
    xv = np.array([mem(r) for r in R[x]])
    d = xv - er
    spread = d.std()
    ok = bool((d > spread).all())
    line = (f"- {NAMES[x]}: X − E-real per seed {', '.join(f'{100*z:+.1f}' for z in d)} pp; seed spread "
            f"{100*spread:.2f} pp; beats E-real in all 3 seeds by more than the spread: **{'yes' if ok else 'no'}**")
    gaps = []
    for ref in ("Bs", "D"):
        if ref in have and ref != x:
            den = np.mean([mem(r) for r in R[ref]]) - er.mean()
            gaps.append(f"gap closed toward {NAMES[ref]}: {(xv.mean() - er.mean()) / den:+.2f}")
    print(line + ("; " + "; ".join(gaps) if gaps else ""))
print()

# real-only re-evaluation (user, 25 Dec): free-running memory restricted to real (prefix) items, like E-real
RR = {v: [_load(os.path.join(SRC[v], f"dec_revisit_{v}_s{s}", "result_real.json")) for s in range(3)] for v in ("Bs",) + FIXES}
RR = {v: rs for v, rs in RR.items() if all(rs)}
if RR:
    print("## real-only memory in free-running (evaluation only; same checkpoints)\n")
    print("| variant | memory 1-100, normal | memory 1-100, real only | joint coverage, real only | vs E-real per seed (pp) | spread | beats E-real |\n|---|---|---|---|---|---|---|")
    for v, rs in RR.items():
        xv = np.array([mem(r) for r in rs]); d = xv - er
        print(f"| {NAMES[v]} | {pct([mem(r) for r in R[v]])} | {pct(list(xv))} | "
              f"{pct([r['free_running']['retrieval']['1-100']['joint_coverage'] for r in rs])} | "
              f"{', '.join(f'{100*z:+.1f}' for z in d)} | {100*d.std():.2f} | {'yes' if (d > d.std()).all() else 'no'} |")
    if "Bu" in RR and "Bh" in RR:
        d = [100 * (mem(a) - mem(b)) for a, b in zip(RR["Bu"], RR["Bh"])]
        print("\n- B-util (real only) − B-soft2hard (real only): " + ", ".join(f"{z:+.1f}" for z in d))
        d = [100 * (mem(a) - mem(b)) for a, b in zip(RR["Bu"], R["Bh"])]
        print("- B-util (real only) − B-soft2hard (normal): " + ", ".join(f"{z:+.1f}" for z in d))
    print()
