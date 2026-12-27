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
    """Apply the pre-registered validation-only decision rule for lambda = 0 vs lambda = 0.01 (user, 27 Dec):
      - No collapse: z_std >= 0.5x and z_effective_rank >= 0.5x of lambda=0 on every evaluated variant.
      - 5% one-step image-MSE check: val onestep imgmse_zhat <= 1.05x lambda=0 (free-run imgmse is reported, NOT a veto).
      - A non-regression: val FR raw acc within 1.0 pp (delta_raw_pp >= -1.0).
      - No picker regression > 0.5 pp: every evaluated picker has delta_raw_pp >= -0.5 and delta_bal_pp >= -0.5.
      - At least one picker gains >= +1.0 pp on BOTH val FR raw AND val FR balanced, with positive cos_margin gain
        and improved val FR Top-8 recall / median rank.
    """
    checks = {}
    collapse_ok = True
    onestep_mse_ok = True
    for v in VARIANTS_ORDER:
        if v not in val0 or v not in val1:
            continue
        g0, g1 = val0[v]["latent_geometry"], val1[v]["latent_geometry"]
        std_ok = g1["z_std_per_dim"] >= 0.5 * g0["z_std_per_dim"]
        rank_ok = g1["z_effective_rank"] >= 0.5 * g0["z_effective_rank"]
        fr0, fr1 = val0[v]["freerun"], val1[v]["freerun"]
        os0, os1 = val0[v].get("onestep", {}), val1[v].get("onestep", {})
        os_mse0 = os0.get("imgmse_zhat")
        os_mse1 = os1.get("imgmse_zhat")
        mse_5pct_ok = False if (os_mse0 is None or os_mse1 is None) else (os_mse1 <= 1.05 * os_mse0)
        d_raw = (fr1["tile_all_h1_100"] - fr0["tile_all_h1_100"]) * 100.0
        d_bal = (_bal(fr1) - _bal(fr0)) * 100.0
        d_wrec = (fr1.get("wall_rec_all_h1_100", float("nan")) - fr0.get("wall_rec_all_h1_100", float("nan"))) * 100.0
        cos0 = fr0["cos_zhat_z_h1_100"]
        cos1 = fr1["cos_zhat_z_h1_100"]
        diff0 = g0["cos_z_different_frames"]
        diff1 = g1["cos_z_different_frames"]
        m0 = cos0 - diff0
        m1 = cos1 - diff1
        entry = {
            "collapse_std_ok": std_ok,
            "collapse_rank_ok": rank_ok,
            "onestep_mse_5pct_ok": mse_5pct_ok,
            "val_onestep_mse_lam0": os_mse0,
            "val_onestep_mse_lam001": os_mse1,
            "val_freerun_mse_lam0_no_veto": fr0.get("imgmse_h1_100"),
            "val_freerun_mse_lam001_no_veto": fr1.get("imgmse_h1_100"),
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
            "cos_margin_lam0": m0,
            "cos_margin_lam001": m1,
            "cos_margin_gain": m1 - m0,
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
            if "freerun_tied_max_cov_pre_t0" in rk0[v] and "freerun_tied_max_cov_pre_t0" in rk1[v]:
                rt0 = rk0[v]["freerun_tied_max_cov_pre_t0"]["overall_h1_100"]
                rt1 = rk1[v]["freerun_tied_max_cov_pre_t0"]["overall_h1_100"]
                entry.update({
                    "val_fr_tied_top8_lam0": rt0["pct_top8"],
                    "val_fr_tied_top8_lam001": rt1["pct_top8"],
                    "delta_fr_tied_top8_pp": (rt1["pct_top8"] - rt0["pct_top8"]) * 100.0,
                    "val_fr_tied_med_rank_lam0": rt0["median"],
                    "val_fr_tied_med_rank_lam001": rt1["median"],
                })
        if not (std_ok and rank_ok):
            collapse_ok = False
        if not mse_5pct_ok:
            onestep_mse_ok = False
        checks[v] = entry

    a_ok = ("A" in checks) and (checks["A"]["delta_raw_pp"] >= -1.0)
    picker_present = [v for v in PICKER_VARIANTS if v in checks]
    no_picker_reg = all(
        (checks[v]["delta_raw_pp"] >= -0.5) and (checks[v]["delta_bal_pp"] >= -0.5)
        for v in picker_present
    )
    picker_gains = {}
    for v in picker_present:
        c = checks[v]
        acc_up = (c["delta_raw_pp"] >= 1.0) and (c["delta_bal_pp"] >= 1.0)
        cos_margin_up = c["cos_margin_gain"] > 0.0
        if "val_fr_tied_top8_lam001" in c:
            rank_up = (
                c["val_fr_tied_top8_lam001"] > c["val_fr_tied_top8_lam0"]
                and c["val_fr_tied_med_rank_lam001"] < c["val_fr_tied_med_rank_lam0"]
            )
        else:
            rank_up = (
                "val_fr_top8_lam001" in c
                and c["val_fr_top8_lam001"] > c["val_fr_top8_lam0"]
                and c["val_fr_med_rank_lam001"] < c["val_fr_med_rank_lam0"]
            )
        picker_gains[v] = {
            "acc_up_1pp": acc_up,
            "cos_margin_up": cos_margin_up,
            "rank_up": rank_up,
            "no_regression_0p5pp": (c["delta_raw_pp"] >= -0.5) and (c["delta_bal_pp"] >= -0.5),
            "passes": acc_up and cos_margin_up and rank_up,
        }

    any_picker_pass = any(p["passes"] for p in picker_gains.values())
    all_required = ("A" in checks) and ("B" in checks) and (("Bh" in checks) or ("Bc" in checks))
    lam001_wins = all_required and collapse_ok and onestep_mse_ok and a_ok and no_picker_reg and any_picker_pass
    return {
        "all_required_present": all_required,
        "collapse_ok": collapse_ok,
        "onestep_mse_5pct_ok": onestep_mse_ok,
        "a_non_regression_ok": a_ok,
        "no_picker_regression_0p5pp_ok": no_picker_reg,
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
        "| Variant | λ | Val FR Raw (%) | Val FR Bal (%) | Wall Rec (%) | 1-Step MSE (5% check) | FR Img MSE (no veto) | FR Cos | Diff Cos | Cos Margin | z Std / Eff Rank | FR Tied Top-8 / Med | FR Single Top-8 / Med |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in VARIANTS_ORDER:
        for lm_lbl, vd, rkd in (("0", val0, rk0), ("0.01", val1, rk1)):
            if v not in vd:
                continue
            fr = vd[v]["freerun"]
            os_ = vd[v].get("onestep", {})
            g = vd[v]["latent_geometry"]
            rk = rkd.get(v)
            single_str = (
                f"{rk['freerun_d_best_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}% / "
                f"{rk['freerun_d_best_pre_t0']['overall_h1_100']['median']:.0f}"
                if rk else "—"
            )
            tied_str = (
                f"{rk['freerun_tied_max_cov_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}% / "
                f"{rk['freerun_tied_max_cov_pre_t0']['overall_h1_100']['median']:.0f}"
                if (rk and "freerun_tied_max_cov_pre_t0" in rk) else "—"
            )
            margin = fr["cos_zhat_z_h1_100"] - g["cos_z_different_frames"]
            lines.append(
                f"| {v} | {lm_lbl} | {_f(fr['tile_all_h1_100'], 100)} | {_f(_bal(fr), 100)} | "
                f"{_f(fr.get('wall_rec_all_h1_100'), 100)} | {_f(os_.get('imgmse_zhat'), 1, '.5f')} | "
                f"{_f(fr['imgmse_h1_100'], 1, '.4f')} | {_f(fr['cos_zhat_z_h1_100'], 1, '.3f')} | "
                f"{_f(g['cos_z_different_frames'], 1, '.3f')} | {_f(margin, 1, '+.3f')} | "
                f"{g['z_std_per_dim']:.2f} / {g['z_effective_rank']:.1f} | {tied_str} | {single_str} |"
            )

    lines += [
        "",
        f"**Validation-only comparison outcome:** `val_winner_lambda = {dec['val_winner_lambda']}` "
        f"(all_required={dec['all_required_present']}, collapse_ok={dec['collapse_ok']}, "
        f"onestep_mse_5pct_ok={dec['onestep_mse_5pct_ok']}, A_non_regression={dec['a_non_regression_ok']}, "
        f"no_picker_regression_0p5pp={dec['no_picker_regression_0p5pp_ok']}, picker_gains={dec['picker_gains']}).",
        f"**Next step:** {dec['next_action']}",
        "",
        "## 2. Side-by-Side Test Results (1,000 official test trajectories — REPORTING ONLY, not used for selection)",
        "",
        "| Variant | λ | Test FR Raw (%) | Seen / Unseen (%) | Test FR Bal (%) | Wall Rec (%) | FR Img MSE | Obj (%) | FR Cos | Joint Cov (%) | FR Tied Top-8 / Med | FR Single Top-8 / Med | TF Tied Top-8 / Med |",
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
            single_str = (
                f"{rk['freerun_d_best_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}% / "
                f"{rk['freerun_d_best_pre_t0']['overall_h1_100']['median']:.0f}"
                if rk else "—"
            )
            tied_str = (
                f"{rk['freerun_tied_max_cov_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}% / "
                f"{rk['freerun_tied_max_cov_pre_t0']['overall_h1_100']['median']:.0f}"
                if (rk and "freerun_tied_max_cov_pre_t0" in rk) else "—"
            )
            tf_tied_str = (
                f"{rk['teacher_forced_tied_max_cov_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}% / "
                f"{rk['teacher_forced_tied_max_cov_pre_t0']['overall_h1_100']['median']:.0f}"
                if (rk and "teacher_forced_tied_max_cov_pre_t0" in rk) else "—"
            )
            lines.append(
                f"| {v} | {lm_lbl} | {_f(fr['tile_all_h1_100'], 100)} | {fs*100:.1f} / {fu*100:.1f} | "
                f"{_f(_bal(fr), 100)} | {_f(fr.get('wall_rec_all_h1_100'), 100)} | "
                f"{_f(fr['imgmse_h1_100'], 1, '.4f')} | {_f(fr.get('obj_h1_100'), 100)} | "
                f"{_f(fr['cos_zhat_z_h1_100'], 1, '.3f')} | {_f(fr.get('retr_joint_cov_h1_100'), 100)} | "
                f"{tied_str} | {single_str} | {tf_tied_str} |"
            )

    os.makedirs(os.path.dirname(args.out_md), exist_ok=True)
    with open(args.out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(args.out_json, "w") as f:
        json.dump(dec, f, indent=2)
    print(f"Wrote {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
