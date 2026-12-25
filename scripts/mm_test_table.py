"""Memory Maze test results table (official eval split): results/mm_test/*.json -> results/mm_test_table.md.
Seed means (per-seed values in brackets when > 1 seed). Every table carries the judge's accuracy on real test frames
and the one-step decoded accuracy (user, 25 Dec). Free-run cosine z-hat vs z for every variant (user, 25 Dec).
Seen/unseen-layout groups (user, 25 Dec). Real-only memory for E, Bc, Bh; success bar for Bc and Bh = E-real
(beats E-real in all seeds by more than the seed spread = std of the per-seed paired differences)."""
import glob
import json
import os

import numpy as np

ORDER = ["A", "B", "D", "Bc", "Bh", "E", "C", "G"]
NAMES = {"A": "A window", "B": "B learned (pose)", "D": "D oracle", "Bc": "B without pose", "Bh": "Bh soft-to-hard",
         "E": "E random", "C": "C full history", "G": "G GRU"}
R = {}
for f in sorted(glob.glob("results/mm_test/mm_*_s[0-9].json")):
    d = json.load(open(f))
    R.setdefault(d["variant"], {})[int(d["run"].rsplit("_s", 1)[1])] = d
vs = [v for v in ORDER if v in R]


def cell(v, get, sc=100, nd=1):
    xs = [get(R[v][s]) for s in sorted(R[v])]
    m = f"{np.mean(xs) * sc:.{nd}f}"
    return m + (" (" + ", ".join(f"{x * sc:.{nd}f}" for x in xs) + ")" if len(xs) > 1 else "")


def seeds(v):
    return ",".join(str(s) for s in sorted(R[v]))


out = ["# Memory Maze test results (official eval split, 1,000 episodes)", ""]
if vs:
    j = next(iter(R[vs[0]].values()))["judge"]
    out += [f"Judge: {j['path']} ({j['steps']} steps). Wall/free accuracy on visible tiles of real test frames "
            f"(steps 500-1000): {100 * j['real_frames_test_pool']['tile_acc']:.1f}%. One-step decoded accuracy per "
            "variant: column 'one-step, from z-hat' below. Values: seed mean (per seed in brackets).", ""]
fr = lambda k, g="all": (lambda d: d["freerun"][g][k])
os_ = lambda k, g="all": (lambda d: d["onestep"][g][k])

out += ["## Free-run, all episodes: judge wall/free accuracy on visible tiles (%) by horizon, and more", "",
        "| variant | seeds | h 1-10 | h 11-25 | h 26-50 | h 51-100 | h 1-100 | seen 101-300 steps ago | seen 301+ ago | object in view | image MSE | cosine z-hat vs z, 1-100 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for v in vs:
    out.append(f"| {NAMES[v]} | {seeds(v)} | " + " | ".join(cell(v, fr(k)) for k in (
        "tile_all_h1_10", "tile_all_h11_25", "tile_all_h26_50", "tile_all_h51_100", "tile_all_h1_100",
        "tile_seen_age101_300_h1_100", "tile_seen_age301_1000000_h1_100", "obj_h1_100"))
        + f" | {cell(v, fr('imgmse_h1_100'), 1, 4)} | {cell(v, fr('cos_zhat_z_h1_100'), 1, 3)} |")

out += ["", "## Free-run h 1-100 by layout group (seen-layout 299 episodes, unseen-layout 701)", "",
        "| variant | accuracy, all | seen-layout | unseen-layout | cosine, all | cosine seen-layout | cosine unseen-layout |",
        "|---|---|---|---|---|---|---|"]
for v in vs:
    out.append(f"| {NAMES[v]} | " + " | ".join(cell(v, fr("tile_all_h1_100", g)) for g in ("all", "seen", "unseen"))
               + " | " + " | ".join(cell(v, fr("cos_zhat_z_h1_100", g), 1, 3) for g in ("all", "seen", "unseen")) + " |")

out += ["", "## One-step (frames 501-1000, teacher-forced): judge accuracy (%) by category, z-hat gap", "",
        "| variant | one-step, from z-hat | in window | memory | novel | from real z | gap z-hat - real z (pp) | cosine z-hat vs z | memory, seen-layout | memory, unseen-layout |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for v in vs:
    gap = lambda d: d["onestep"]["all"]["tile_all_zhat"] - d["onestep"]["all"]["tile_all_realz"]
    out.append(f"| {NAMES[v]} | " + " | ".join(cell(v, os_(k)) for k in (
        "tile_all_zhat", "tile_inwin_zhat", "tile_memory_zhat", "tile_novel_zhat", "tile_all_realz"))
        + f" | {cell(v, gap)} | {cell(v, os_('cos_zhat_z'), 1, 3)} | {cell(v, os_('tile_memory_zhat', 'seen'))} | {cell(v, os_('tile_memory_zhat', 'unseen'))} |")

ro = [v for v in vs if all("freerun_real_only" in R[v][s] for s in R[v])]
if ro:
    out += ["", "## Memory restricted to real items before t0 (evaluation only): free-run h 1-100", "",
            "| variant | normal | real only | real only, seen 101-300 ago | real only, seen 301+ ago | cosine, real only | real only, seen-layout | real only, unseen-layout |",
            "|---|---|---|---|---|---|---|---|"]
    rr = lambda k, g="all": (lambda d: d["freerun_real_only"][g][k])
    for v in ro:
        out.append(f"| {NAMES[v]} | {cell(v, fr('tile_all_h1_100'))} | {cell(v, rr('tile_all_h1_100'))} | "
                   f"{cell(v, rr('tile_seen_age101_300_h1_100'))} | {cell(v, rr('tile_seen_age301_1000000_h1_100'))} | "
                   f"{cell(v, rr('cos_zhat_z_h1_100'), 1, 3)} | {cell(v, rr('tile_all_h1_100', 'seen'))} | {cell(v, rr('tile_all_h1_100', 'unseen'))} |")
    if "E" in ro:
        out += ["", "Success bar for the variants without pose (Bc, Bh): beat E-real on free-run accuracy (1-100) in "
                "every seed by more than the seed spread (std of the per-seed paired differences X - E-real).", ""]
        for x in ("Bc", "Bh"):
            if x not in R:
                continue
            ss = sorted(set(R[x]) & set(R["E"]))
            if not ss:
                continue
            d = np.array([R[x][s]["freerun"]["all"]["tile_all_h1_100"] - R["E"][s]["freerun_real_only"]["all"]["tile_all_h1_100"] for s in ss])
            spread = d.std() if len(d) > 1 else float("nan")
            ok = len(d) == 3 and bool((d > spread).all())
            out.append(f"- {NAMES[x]} - E-real per seed ({','.join(map(str, ss))}): " + ", ".join(f"{100 * z:+.1f}" for z in d)
                       + f" pp; spread {100 * spread:.2f} pp; meets the bar: " + ("yes" if ok else "no" if len(d) == 3 else "not yet (needs 3 seeds)"))
open("results/mm_test_table.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
