"""Validation-only decision & side-by-side test reporting for Memory Maze lambda = 0 vs lambda = 0.01 (Seed 0).

Reads:
  1. Validation evaluations (DECISION BASIS ONLY, 500 val trajs):
       results/mm_val/mm_{v}_s0_lam0.json
       results/mm_val/mm_{v}_s0_lam0.01.json
     and validation TF-vs-FR D-best rank diagnostics (102 val rollouts):
       results/mm_picker_diag_val/mm_{v}_s0_lam0_tf_vs_fr.json
       results/mm_picker_diag_val/mm_{v}_s0_lam0.01_tf_vs_fr.json
  2. Test evaluations (REPORTING ONLY, NEVER USED FOR SELECTION, 1,000 eval trajs):
       results/mm_test/mm_{v}_s0.json
       results/mm_test_lam001/mm_{v}_s0.json
     and test TF-vs-FR D-best rank diagnostics:
       results/mm_picker_diag/mm_{v}_s0_tf_vs_fr.json
       results/mm_picker_diag_lam001/mm_{v}_s0_lam001_tf_vs_fr.json

Writes:
  results/mm_lam001_comparison.md
  results/mm_lam001_decision.json

Usage:
  PYTHONPATH=. .venv/bin/python scripts/mm_lam001_table.py
"""
from __future__ import annotations

import argparse
import json
import math
import os


VARIANTS_ORDER = ("A", "B", "Bc", "Bh")
PICKER_VARIANTS = ("B", "Bc", "Bh")


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _bal(fr):
    wr = fr.get("wall_rec_all_h1_100")
    fr_ = fr.get("free_rec_all_h1_100")
    if wr is None or fr_ is None or math.isnan(wr) or math.isnan(fr_):
        return float("nan")
    return 0.5 * (wr + fr_)


def _f(v, mult=1.0, fmt=".1f"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return format(v * mult, fmt)


def _delta(v1, v0, mult=1.0, fmt="+.1f"):
    if v1 is None or v0 is None:
        return "—"
    if isinstance(v1, float) and math.isnan(v1):
        return "—"
    if isinstance(v0, float) and math.isnan(v0):
        return "—"
    return format((v1 - v0) * mult, fmt)


def evaluate_val_decision(val0: dict, val1: dict, rk0: dict, rk1: dict):
    """Apply the pre-registered validation-only decision rule for lambda = 0 vs lambda = 0.01."""
    checks = {}
    collapse_ok = True
    for v in VARIANTS_ORDER:
        if v not in val0 or v not in val1:
            continue
        g0, g1 = val0[v]["latent_geometry"], val1[v]["latent_geometry"]
        std_ok = g1["z_std_per_dim"] >= 0.5 * g0["z_std_per_dim"]
        rank_ok = g1["z_effective_rank"] >= 0.5 * g0["z_effective_rank"]
        fr0, fr1 = val0[v]["freerun"], val1[v]["freerun"]
        d_raw = (fr1["tile_all_h1_100"] - fr0["tile_all_h1_100"]) * 100.0
        d_bal = (_bal(fr1) - _bal(fr0)) * 100.0
        d_wrec = (fr1.get("wall_rec_all_h1_100", float("nan")) - fr0.get("wall_rec_all_h1_100", float("nan"))) * 100.0
        cos0 = fr0["cos_zhat_z_h1_100"]
        cos1 = fr1["cos_zhat_z_h1_100"]
        diff0 = g0["cos_z_different_frames"]
        diff1 = g1["cos_z_different_frames"]
        entry = {
            "collapse_std_ok": std_ok,
            "collapse_rank_ok": rank_ok,
            "val_raw_lam0": fr0["tile_all_h1_100"],
            "val_raw_lam001": fr1["tile_all_h1_100"],
            "delta_raw_pp": d_raw,
            "val_bal_lam0": _bal(fr0),
            "val_bal_lam001": _bal(fr1),
            "delta_bal_pp": d_bal,
            "delta_wall_rec_pp": d_wrec,
            "fr_cos_lam0": cos0,
            "fr_cos_lam001": cos1,
            "cos_diff_lam0": diff0,
            "cos_diff_lam001": diff1,
            "cos_margin_lam0": cos0 - diff0,
            "cos_margin_lam001": cos1 - diff1,
        }
        if v in rk0 and v in rk1:
            r0 = rk0[v]["freerun_d_best_pre_t0"]["overall_h1_100"]
            r1 = rk1[v]["freerun_d_best_pre_t0"]["overall_h1_100"]
            t0 = rk0[v]["teacher_forced_d_best_pre_t0"]["overall_h1_100"]
            t1 = rk1[v]["teacher_forced_d_best_pre_t0"]["overall_h1_100"]
            entry.update({
                "val_fr_top8_lam0": r0["pct_top8"],
                "val_fr_top8_lam001": r1["pct_top8"],
                "delta_fr_top8_pp": (r1["pct_top8"] - r0["pct_top8"]) * 100.0,
                "val_fr_med_rank_lam0": r0["median"],
                "val_fr_med_rank_lam001": r1["median"],
                "val_tf_top8_lam0": t0["pct_top8"],
                "val_tf_top8_lam001": t1["pct_top8"],
                "val_tf_med_rank_lam0": t0["median"],
                "val_tf_med_rank_lam001": t1["median"],
            })
        if not (std_ok and rank_ok):
            collapse_ok = False
        checks[v] = entry

    a_ok = ("A" in checks) and (checks["A"]["delta_raw_pp"] >= -1.0)
    picker_gains = {}
    for v in PICKER_VARIANTS:
        if v not in checks:
            continue
        c = checks[v]
        acc_up = (c["delta_raw_pp"] > 0.0) and (c["delta_bal_pp"] > 0.0)
        rank_up = (
            "val_fr_top8_lam001" in c
            and c["val_fr_top8_lam001"] > c["val_fr_top8_lam0"]
            and c["val_fr_med_rank_lam001"] < c["val_fr_med_rank_lam0"]
        )
        picker_gains[v] = {"acc_up": acc_up, "rank_up": rank_up, "passes": acc_up and rank_up}

    any_picker_pass = any(p["passes"] for p in picker_gains.values())
    all_required = all(v in checks for v in ("A", "B", "Bc"))
    lam001_wins = all_required and collapse_ok and a_ok and any_picker_pass
    return {
        "all_required_present": all_required,
        "collapse_ok": collapse_ok,
        "a_non_regression_ok": a_ok,
        "picker_gains": picker_gains,
        "lam001_beats_lam0_on_val": lam001_wins,
        "val_winner_lambda": 0.01 if lam001_wins else 0.0,
        "next_action": (
            "WAIT FOR USER APPROVAL (never mix lambda across seeds): "
            "Option (a) keep main 3-seed table at lambda=0 and report lambda=0.01 as a separate labelled experiment; "
            "Option (b) switch main table to lambda=0.01 and re-run Seed 0 of every variant (incl. D, E, C, G, Geom, Bh) before Seeds 1-2."
            if lam001_wins else
            "WAIT FOR USER APPROVAL before launching Seeds 1-2 at lambda=0."
        ),
        "per_variant": checks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_dir", default="results/mm_val")
    ap.add_argument("--val_rk_dir", default="results/mm_picker_diag_val")
    ap.add_argument("--test0_dir", default="results/mm_test")
    ap.add_argument("--test1_dir", default="results/mm_test_lam001")
    ap.add_argument("--test_rk0_dir", default="results/mm_picker_diag")
    ap.add_argument("--test_rk1_dir", default="results/mm_picker_diag_lam001")
    ap.add_argument("--out_md", default="results/mm_lam001_comparison.md")
    ap.add_argument("--out_json", default="results/mm_lam001_decision.json")
    args = ap.parse_args()

    val0, val1, rk0, rk1 = {}, {}, {}, {}
    test0, test1, trk0, trk1 = {}, {}, {}, {}
    for v in VARIANTS_ORDER:
        d = _load(os.path.join(args.val_dir, f"mm_{v}_s0_lam0.json"))
        if d:
            val0[v] = d
        d = _load(os.path.join(args.val_dir, f"mm_{v}_s0_lam0.01.json"))
        if d:
            val1[v] = d
        d = _load(os.path.join(args.val_rk_dir, f"mm_{v}_s0_lam0_tf_vs_fr.json"))
        if d:
            rk0[v] = d
        d = _load(os.path.join(args.val_rk_dir, f"mm_{v}_s0_lam0.01_tf_vs_fr.json"))
        if d:
            rk1[v] = d
        d = _load(os.path.join(args.test0_dir, f"mm_{v}_s0.json"))
        if d:
            test0[v] = d
        d = _load(os.path.join(args.test1_dir, f"mm_{v}_s0.json"))
        if d:
            test1[v] = d
        d = _load(os.path.join(args.test_rk0_dir, f"mm_{v}_s0_tf_vs_fr.json"))
        if d:
            trk0[v] = d
        d = _load(os.path.join(args.test_rk1_dir, f"mm_{v}_s0_lam001_tf_vs_fr.json"))
        if d:
            trk1[v] = d

    dec = evaluate_val_decision(val0, val1, rk0, rk1)

    lines = [
        "# Memory Maze Seed-0 Comparison: λ = 0 vs. λ = 0.01",
        "",
        "## 1. Validation-Only Decision Basis (500 held-out validation trajectories; NEVER uses test)",
        "",
        "| Variant | λ | Val FR Raw (%) | Val FR Bal (%) | Wall Rec (%) | Img MSE | FR Cos | Diff-Frame Cos | Cos Margin | z Std / Eff Rank | Val FR Top-8 (%) | Val FR Med Rank | Val TF Top-8 / Med |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in VARIANTS_ORDER:
        for lm_lbl, vd, rkd in (("0", val0, rk0), ("0.01", val1, rk1)):
            if v not in vd:
                continue
            fr = vd[v]["freerun"]
            g = vd[v]["latent_geometry"]
            rk = rkd.get(v)
            fr_t8 = _f(rk["freerun_d_best_pre_t0"]["overall_h1_100"]["pct_top8"], 100.0) if rk else "—"
            fr_med = _f(rk["freerun_d_best_pre_t0"]["overall_h1_100"]["median"], 1.0, ".0f") if rk else "—"
            tf_str = (
                f"{rk['teacher_forced_d_best_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}% / "
                f"{rk['teacher_forced_d_best_pre_t0']['overall_h1_100']['median']:.0f}"
                if rk else "—"
            )
            margin = fr["cos_zhat_z_h1_100"] - g["cos_z_different_frames"]
            lines.append(
                f"| {v} | {lm_lbl} | {_f(fr['tile_all_h1_100'], 100)} | {_f(_bal(fr), 100)} | "
                f"{_f(fr.get('wall_rec_all_h1_100'), 100)} | {_f(fr['imgmse_h1_100'], 1, '.4f')} | "
                f"{_f(fr['cos_zhat_z_h1_100'], 1, '.3f')} | {_f(g['cos_z_different_frames'], 1, '.3f')} | "
                f"{_f(margin, 1, '+.3f')} | {g['z_std_per_dim']:.2f} / {g['z_effective_rank']:.1f} | "
                f"{fr_t8} | {fr_med} | {tf_str} |"
            )

    lines += [
        "",
        f"**Validation-only comparison outcome:** `val_winner_lambda = {dec['val_winner_lambda']}` "
        f"(all_required={dec['all_required_present']}, collapse_ok={dec['collapse_ok']}, "
        f"A_non_regression={dec['a_non_regression_ok']}, picker_gains={dec['picker_gains']}).",
        f"**Next step:** {dec['next_action']}",
        "",
        "## 2. Side-by-Side Test Results (1,000 official test trajectories — REPORTING ONLY, not used for selection)",
        "",
        "| Variant | λ | Test FR Raw (%) | Seen / Unseen (%) | Test FR Bal (%) | Wall Rec (%) | Img MSE | Obj (%) | FR Cos | Joint Cov (%) | Test FR Top-8 (%) | Test FR Med Rank | Test TF Top-8 / Med |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in VARIANTS_ORDER:
        for lm_lbl, td, rkd in (("0", test0, trk0), ("0.01", test1, trk1)):
            if v not in td:
                continue
            fr = td[v]["freerun"]["all"]
            fs = td[v]["freerun"]["seen"]["tile_all_h1_100"]
            fu = td[v]["freerun"]["unseen"]["tile_all_h1_100"]
            rk = rkd.get(v)
            fr_t8 = _f(rk["freerun_d_best_pre_t0"]["overall_h1_100"]["pct_top8"], 100.0) if rk else "—"
            fr_med = _f(rk["freerun_d_best_pre_t0"]["overall_h1_100"]["median"], 1.0, ".0f") if rk else "—"
            tf_str = (
                f"{rk['teacher_forced_d_best_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}% / "
                f"{rk['teacher_forced_d_best_pre_t0']['overall_h1_100']['median']:.0f}"
                if rk else "—"
            )
            lines.append(
                f"| {v} | {lm_lbl} | {_f(fr['tile_all_h1_100'], 100)} | {fs*100:.1f} / {fu*100:.1f} | "
                f"{_f(_bal(fr), 100)} | {_f(fr.get('wall_rec_all_h1_100'), 100)} | "
                f"{_f(fr['imgmse_h1_100'], 1, '.4f')} | {_f(fr.get('obj_h1_100'), 100)} | "
                f"{_f(fr['cos_zhat_z_h1_100'], 1, '.3f')} | {_f(fr.get('retr_joint_cov_h1_100'), 100)} | "
                f"{fr_t8} | {fr_med} | {tf_str} |"
            )

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(args.out_json, "w") as f:
        json.dump(dec, f, indent=2)
    print(f"Wrote {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
