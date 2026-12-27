"""Memory Maze test results table (official eval split): results/mm_test/*.json -> results/mm_test_table.md.
Seed means (per-seed values in brackets when > 1 seed). Every table carries the judge's accuracy on real test frames
and the one-step decoded accuracy (user, 25 Dec). Free-run cosine z-hat vs z for every variant (user, 25 Dec).
Seen/unseen-layout groups (user, 25 Dec). Real-only memory for E, Bc, Bh; success bar for Bc and Bh = E-real
(beats E-real in all seeds by more than the seed spread = std of the per-seed paired differences)."""
import argparse
import glob
import json
import os

import numpy as np

_ap = argparse.ArgumentParser()
_ap.add_argument("--test_dir", default="results/mm_test")
_ap.add_argument("--out", default="results/mm_test_table.md")
_ap.add_argument("--no_picker_diag", action="store_true")
_args = _ap.parse_args()

ORDER = ["A", "B", "D", "Geom", "Bc", "Bh", "E", "C", "G"]
NAMES = {"A": "A window", "B": "B learned (pose)", "D": "D oracle", "Geom": "Geom frustum (pose+FOV)",
         "Bc": "Bc content-only scorer (no pose in query/key)",
         "Bh": "Bh content-only scorer, soft-to-hard (no pose in query/key)",
         "E": "E random", "C": "C full history", "G": "G GRU"}
R = {}
for f in sorted(glob.glob(os.path.join(_args.test_dir, "mm_*_s[0-9].json"))):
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

if os.path.exists("results/mm_baselines_audit.json"):
    bl = json.load(open("results/mm_baselines_audit.json"))["bins"]
    out.append(f"| *baseline: always free* | — | — | — | — | — | {100*bl['all']['always_free_acc']:.1f} | "
               f"{100*bl['age_101_300']['always_free_acc']:.1f} | {100*bl['age_301_1000000']['always_free_acc']:.1f} | — | — | — |")
    out.append(f"| *baseline: static tile prior* | — | — | — | — | — | {100*bl['all']['tile_prior_acc']:.1f} | "
               f"{100*bl['age_101_300']['tile_prior_acc']:.1f} | {100*bl['age_301_1000000']['tile_prior_acc']:.1f} | — | — | — |")

bal_vs = [v for v in vs if all("wall_rec_all_h1_100" in R[v][s]["freerun"]["all"] for s in R[v])]
if bal_vs:
    def _bal(pfx, g="all"):
        return lambda d: 0.5 * (d["freerun"][g][f"wall_rec_{pfx}"] + d["freerun"][g][f"free_rec_{pfx}"])

    def _f1(pfx, g="all"):
        def f(d):
            p = d["freerun"][g][f"wall_prec_{pfx}"]
            r = d["freerun"][g][f"wall_rec_{pfx}"]
            return (2 * p * r / (p + r)) if (p + r) > 0 else float("nan")
        return f

    out += ["", "## Free-run class-balanced accuracy & wall F1 (%) — unconfounded across age bins", "",
            "| variant | bal acc h 1-100 | wall rec | free rec | wall F1 | bal age 1-25 | bal age 26-100 | bal age 101-300 | bal age 301+ |",
            "|---|---|---|---|---|---|---|---|---|"]
    for v in bal_vs:
        out.append(f"| {NAMES[v]} | {cell(v, _bal('all_h1_100'))} | {cell(v, fr('wall_rec_all_h1_100'))} | "
                   f"{cell(v, fr('free_rec_all_h1_100'))} | {cell(v, _f1('all_h1_100'))} | "
                   f"{cell(v, _bal('seen_age1_25_h1_100'))} | {cell(v, _bal('seen_age26_100_h1_100'))} | "
                   f"{cell(v, _bal('seen_age101_300_h1_100'))} | {cell(v, _bal('seen_age301_1000000_h1_100'))} |")

retr_vs = [v for v in vs if all("retr_frac_real_h1_100" in R[v][s]["freerun"]["all"] for s in R[v])]
if retr_vs:
    out += ["", "## Free-run retrieval diagnostics, h 1-100 (%)", "",
            "| variant | share real | useful rate | joint coverage (all) | joint coverage (real picks) | one-step mem joint cov |",
            "|---|---|---|---|---|---|"]
    for v in retr_vs:
        os_jc = cell(v, os_("retr_joint_cov_mem")) if all("retr_joint_cov_mem" in R[v][s]["onestep"]["all"] for s in R[v]) else "—"
        out.append(f"| {NAMES[v]} | {cell(v, fr('retr_frac_real_h1_100'))} | {cell(v, fr('retr_useful_rate_h1_100'))} | "
                   f"{cell(v, fr('retr_joint_cov_h1_100'))} | {cell(v, fr('retr_joint_cov_real_h1_100'))} | {os_jc} |")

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
        # Seed-0 plain comparison table: E / E-real side-by-side with B, Bc, Bh (normal & real-only)
        if 0 in R["E"]:
            er0 = R["E"][0]["freerun_real_only"]["all"]["tile_all_h1_100"]
            e0 = R["E"][0]["freerun"]["all"]["tile_all_h1_100"]
            out += ["", "## Seed-0 learned pickers vs. E-real (normal & real-only, free-run h 1-100)", "",
                    "| variant (seed 0) | normal (%) | Δ vs E-real (pp) | real-only (%) | Δ real-only vs E-real (pp) | beats E-real by > 1 pp? |",
                    "|---|---:|---:|---:|---:|---|"]
            out.append(f"| E random | {100*e0:.2f} | {100*(e0-er0):+.2f} | {100*er0:.2f} | +0.00 | baseline |")
            any_gt1 = []
            for v in ("B", "Bc", "Bh"):
                if v not in R or 0 not in R[v]:
                    continue
                nv = R[v][0]["freerun"]["all"]["tile_all_h1_100"]
                dn = 100 * (nv - er0)
                if "freerun_real_only" in R[v][0]:
                    rv = R[v][0]["freerun_real_only"]["all"]["tile_all_h1_100"]
                    dr = 100 * (rv - er0)
                    r_str, dr_str = f"{100*rv:.2f}", f"{dr:+.2f}"
                else:
                    dr, r_str, dr_str = None, "—", "—"
                best_d = max(dn, dr) if dr is not None else dn
                if best_d > 1.0:
                    any_gt1.append(f"{v} ({best_d:+.2f} pp)")
                out.append(f"| {NAMES[v]} | {100*nv:.2f} | {dn:+.2f} | {r_str} | {dr_str} | {'yes' if best_d > 1.0 else 'no'} |")
            out.append("")
            if any_gt1:
                names_only = [x.split(" (")[0] for x in any_gt1]
                joined = " and ".join(names_only) if len(names_only) <= 2 else ", ".join(names_only[:-1]) + f", and {names_only[-1]}"
                detail = ", ".join(any_gt1)
                verdict_str = f"{joined} beat E-real ({100*er0:.2f}%) by >1 pp on seed 0 ({detail}; single seed; Memory Maze seed spread not yet known)."
            else:
                verdict_str = f"No learned picker beats E-real ({100*er0:.2f}%) by >1 pp on seed 0 (single seed; Memory Maze seed spread not yet known)."
            out.append(f"**Seed-0 plain verdict:** {verdict_str}")

        # Per-seed paired comparison: E-real vs Bh (normal and real-only; raw & class-balanced), mean ± paired-diff std (ddof=1), >1 pp verdict
        if "Bh" in R:
            paired_seeds = sorted(set(R["Bh"]) & set(R["E"]))
            if paired_seeds:
                def _bal_val(d, mode="freerun"):
                    f = d[mode]["all"]
                    return 50.0 * (f["wall_rec_all_h1_100"] + f["free_rec_all_h1_100"])

                out += [
                    "",
                    "## Paired E-real vs. Bh (content-only scorer, no pose in query/key) across seeds (λ = 0, free-run h 1-100)",
                    "",
                    "| seed | E-real raw (%) | Bh normal raw (%) | Δ raw normal (pp) | Bh real-only raw (%) | Δ raw real-only (pp) | E-real bal (%) | Bh normal bal (%) | Δ bal normal (pp) | Bh real-only bal (%) | Δ bal real-only (pp) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
                e_reals, bh_norms, bh_reals, d_norms, d_reals = [], [], [], [], []
                eb_reals, bhb_norms, bhb_reals, db_norms, db_reals = [], [], [], [], []
                for s in paired_seeds:
                    er = 100.0 * R["E"][s]["freerun_real_only"]["all"]["tile_all_h1_100"]
                    bn = 100.0 * R["Bh"][s]["freerun"]["all"]["tile_all_h1_100"]
                    br = 100.0 * R["Bh"][s]["freerun_real_only"]["all"]["tile_all_h1_100"]
                    dn, dr = bn - er, br - er
                    ebr = _bal_val(R["E"][s], "freerun_real_only")
                    bbn = _bal_val(R["Bh"][s], "freerun")
                    bbr = _bal_val(R["Bh"][s], "freerun_real_only")
                    dbn, dbr = bbn - ebr, bbr - ebr
                    e_reals.append(er); bh_norms.append(bn); bh_reals.append(br)
                    d_norms.append(dn); d_reals.append(dr)
                    eb_reals.append(ebr); bhb_norms.append(bbn); bhb_reals.append(bbr)
                    db_norms.append(dbn); db_reals.append(dbr)
                    out.append(
                        f"| {s} | {er:.2f} | {bn:.2f} | {dn:+.2f} | {br:.2f} | {dr:+.2f} | "
                        f"{ebr:.2f} | {bbn:.2f} | {dbn:+.2f} | {bbr:.2f} | {dbr:+.2f} |"
                    )
                dn_a, dr_a = np.array(d_norms), np.array(d_reals)
                dbn_a, dbr_a = np.array(db_norms), np.array(db_reals)
                if len(paired_seeds) >= 2:
                    sn_s, sr_s = float(dn_a.std(ddof=1)), float(dr_a.std(ddof=1))
                    sbn_s, sbr_s = float(dbn_a.std(ddof=1)), float(dbr_a.std(ddof=1))
                    out.append(
                        f"| **Mean ± paired std (ddof=1)** | {np.mean(e_reals):.2f} | {np.mean(bh_norms):.2f} | "
                        f"**{dn_a.mean():+.2f} ± {sn_s:.2f}** | {np.mean(bh_reals):.2f} | **{dr_a.mean():+.2f} ± {sr_s:.2f}** | "
                        f"{np.mean(eb_reals):.2f} | {np.mean(bhb_norms):.2f} | **{dbn_a.mean():+.2f} ± {sbn_s:.2f}** | "
                        f"{np.mean(bhb_reals):.2f} | **{dbr_a.mean():+.2f} ± {sbr_s:.2f}** |"
                    )
                    out.append("")
                    all_gt1_n = bool((dn_a > 1.0).all())
                    all_gt1_r = bool((dr_a > 1.0).all())
                    n_lbl = f"{len(paired_seeds)} seeds ({','.join(map(str, paired_seeds))})" + (" — complete" if len(paired_seeds) == 3 else " — partial, needs 3 seeds")
                    out.append(
                        f"**Paired E-real vs. Bh >1 pp verdict ({n_lbl}, ddof=1):** "
                        f"raw Bh normal = `{dn_a.mean():+.2f} ± {sn_s:.2f} pp` (>1 pp in all seeds: {'YES' if all_gt1_n else 'NO'}), "
                        f"raw Bh real-only = `{dr_a.mean():+.2f} ± {sr_s:.2f} pp` (>1 pp in all seeds: {'YES' if all_gt1_r else 'NO'}); "
                        f"balanced Bh normal = `{dbn_a.mean():+.2f} ± {sbn_s:.2f} pp`, "
                        f"balanced Bh real-only = `{dbr_a.mean():+.2f} ± {sbr_s:.2f} pp`."
                    )
                else:
                    out.append("")
                    out.append(
                        f"**Paired E-real vs. Bh >1 pp verdict (seed 0 only):** "
                        f"raw Bh normal = `{dn_a[0]:+.2f} pp`, raw Bh real-only = `{dr_a[0]:+.2f} pp`; "
                        f"balanced Bh normal = `{dbn_a[0]:+.2f} pp`, balanced Bh real-only = `{dbr_a[0]:+.2f} pp` "
                        f"(single seed; Memory Maze seed spread not yet known)."
                    )

        out += ["", "Success bar for the content-only scorer variants (Bc, Bh; no pose in query/key): beat E-real on free-run accuracy (1-100) in "
                "every seed by more than the seed spread (sample std, ddof=1, of the per-seed paired differences X - E-real).", ""]
        for x in ("Bc", "Bh"):
            if x not in R:
                continue
            ss = sorted(set(R[x]) & set(R["E"]))
            if not ss:
                continue
            d = np.array([R[x][s]["freerun"]["all"]["tile_all_h1_100"] - R["E"][s]["freerun_real_only"]["all"]["tile_all_h1_100"] for s in ss])
            spread = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
            ok = len(d) == 3 and bool((d > spread).all())
            out.append(f"- {NAMES[x]} - E-real per seed ({','.join(map(str, ss))}): " + ", ".join(f"{100 * z:+.1f}" for z in d)
                       + f" pp; spread (ddof=1) {100 * spread:.2f} pp; meets the bar: " + ("yes" if ok else "no" if len(d) == 3 else "not yet (needs 3 seeds)"))

rk_specs = [
    ("B learned (pose)", "results/mm_picker_diag/mm_B_s0_tf_vs_fr.json"),
    ("Bc content-only scorer (no pose in query/key)", "results/mm_picker_diag/mm_Bc_s0_tf_vs_fr.json"),
    ("Bh content-only scorer, soft-to-hard (no pose in query/key)", "results/mm_picker_diag/mm_Bh_s0_tf_vs_fr.json"),
    ("Bh content-only scorer, soft-to-hard (real-only)", "results/mm_picker_diag/mm_Bh_s0_real_only_tf_vs_fr.json"),
    ("E random (empirical)", "results/mm_picker_diag/mm_E_s0_tf_vs_fr.json"),
]
rk_loaded = [] if _args.no_picker_diag else [(lbl, json.load(open(p))) for lbl, p in rk_specs if os.path.exists(p)]
if rk_loaded:
    out += ["", "## Picker rank diagnostic (Seed 0, 102 test rollouts): tie-aware max-coverage & single d_best vs. random chance / E", "",
            "| variant | TF tie-aware Top-8 / Med | FR tie-aware Top-8 / Med | FR tie-aware h=1 → h=100 | TF single d_best Top-8 / Med | FR single d_best Top-8 / Med | Tied-miss Top-1 imag (h 51-100) |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    ch_ref = None
    for lbl, d in rk_loaded:
        ft = d.get("freerun_tied_max_cov_pre_t0", {})
        tt = d.get("teacher_forced_tied_max_cov_pre_t0", {})
        fs = d["freerun_d_best_pre_t0"]["overall_h1_100"]
        ts = d["teacher_forced_d_best_pre_t0"]["overall_h1_100"]
        if "freerun_tied_miss_top1_origin" in d:
            m51_str = f"{d['freerun_tied_miss_top1_origin']['h51_100']['miss_top1_imag_pct'] * 100:.1f}%"
        else:
            m51_str = "—"
        if ft and tt:
            ft_o, tt_o = ft["overall_h1_100"], tt["overall_h1_100"]
            h1 = ft["by_horizon"]["1"]["pct_top8"] * 100
            h100 = ft["by_horizon"]["100"]["pct_top8"] * 100
            tied_tf = f"{tt_o['pct_top8']*100:.1f}% / {tt_o['median']:.0f}"
            tied_fr = f"{ft_o['pct_top8']*100:.1f}% / {ft_o['median']:.0f}"
            tied_h = f"{h1:.1f}% → {h100:.1f}%"
            if ch_ref is None and not d.get("real_only") and "random_chance_baseline" in d:
                ch_ref = d["random_chance_baseline"]["overall_h1_100"]
        else:
            tied_tf = tied_fr = tied_h = "—"
        out.append(f"| {lbl} | {tied_tf} | {tied_fr} | {tied_h} | "
                   f"{ts['pct_top8']*100:.1f}% / {ts['median']:.0f} | {fs['pct_top8']*100:.1f}% / {fs['median']:.0f} | {m51_str} |")
    if ch_ref:
        out.append(f"| *exact random chance (hypergeometric, mean {ch_ref['n_ties']:.1f} ties)* | "
                   f"{ch_ref['tied_top8']*100:.1f}% / E={ch_ref['tied_exp_rank']:.0f} | "
                   f"{ch_ref['tied_top8']*100:.1f}% / E={ch_ref['tied_exp_rank']:.0f} | — | "
                   f"{ch_ref['single_top8']*100:.2f}% / — | {ch_ref['single_top8']*100:.2f}% / — | — |")
os.makedirs(os.path.dirname(_args.out) or ".", exist_ok=True)
open(_args.out, "w").write("\n".join(out) + "\n")
print("\n".join(out))
