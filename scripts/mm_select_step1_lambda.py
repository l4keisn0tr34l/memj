"""Locked GPU-B Step 1 lambda selection rule (Bh VERDICT split ONLY; never touches test).

Locked rule (user, 27 Dec):
  Choose lambda = 0.01 ONLY IF ALL of the following hold on Bh (L = 32) evaluated on the disjoint VERDICT split (400 trajs):
    1. delta_bal_pp >= max(0.5, 2.0 * bh_val_bal_sd_pp),
       where delta_bal_pp = (bal_FR(lam=0.01) - bal_FR(lam=0)) * 100 on Bh VERDICT (h1-100), and
       bh_val_bal_sd_pp is the seed-to-seed sample SD (ddof=1, in percentage points) of Bh's VERDICT FR balanced accuracy
       from seeds 0-2 (at L = 4, e.g. recorded in results/mm_item1/mm_item1_results.json).
    2. No-collapse guard:
         z_std_per_dim(lam=0.01)    >= 0.5 * z_std_per_dim(lam=0)
         z_effective_rank(lam=0.01) >= 0.5 * z_effective_rank(lam=0)
    3. Cosine margin improves:
         margin(lam=0.01) > margin(lam=0),
       where margin = freerun.cos_zhat_z_h1_100 - latent_geometry.cos_z_different_frames.
  Otherwise choose lambda = 0.0.

Usage:
  python scripts/mm_select_step1_lambda.py \
      --val0 results/mm_val_l32/mm_Bh_s0_lam0_verdict.json \
      --val1 results/mm_val_l32/mm_Bh_s0_lam0.01_verdict.json \
      --item1_json results/mm_item1/mm_item1_results.json \
      --out results/mm_val_l32/step1_lambda_decision.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np


def _bal_h1_100(fr: dict) -> float:
    wr = fr.get("wall_rec_all_h1_100")
    fr_ = fr.get("free_rec_all_h1_100")
    if wr is None or fr_ is None or math.isnan(wr) or math.isnan(fr_):
        return float("nan")
    return 0.5 * (wr + fr_)


def select_step1_lambda(val0: dict, val1: dict, bh_val_bal_sd_pp: float, require_verdict: bool = True) -> dict:
    """Apply the exact locked GPU-B Step 1 lambda selection rule."""
    if require_verdict:
        assert val0.get("split") == "val_verdict", f"val0 must be split=='val_verdict', got {val0.get('split')!r}"
        assert val1.get("split") == "val_verdict", f"val1 must be split=='val_verdict', got {val1.get('split')!r}"
    if bh_val_bal_sd_pp is None or not math.isfinite(bh_val_bal_sd_pp) or bh_val_bal_sd_pp < 0.0:
        raise ValueError(f"Invalid bh_val_bal_sd_pp={bh_val_bal_sd_pp!r}; need finite >= 0 SD from Bh seeds 0-2.")

    fr0, fr1 = val0["freerun"], val1["freerun"]
    g0, g1 = val0["latent_geometry"], val1["latent_geometry"]

    bal0, bal1 = _bal_h1_100(fr0), _bal_h1_100(fr1)
    delta_bal_pp = (bal1 - bal0) * 100.0
    threshold_pp = max(0.5, 2.0 * float(bh_val_bal_sd_pp))
    bal_ok = bool(math.isfinite(delta_bal_pp) and delta_bal_pp >= threshold_pp)

    std_ok = bool(g1["z_std_per_dim"] >= 0.5 * g0["z_std_per_dim"])
    rank_ok = bool(g1["z_effective_rank"] >= 0.5 * g0["z_effective_rank"])
    collapse_ok = std_ok and rank_ok

    m0 = float(fr0["cos_zhat_z_h1_100"]) - float(g0["cos_z_different_frames"])
    m1 = float(fr1["cos_zhat_z_h1_100"]) - float(g1["cos_z_different_frames"])
    cos_margin_gain = m1 - m0
    cos_margin_ok = bool(math.isfinite(cos_margin_gain) and cos_margin_gain > 0.0)

    choose_001 = bal_ok and collapse_ok and cos_margin_ok
    out = {
        "selected_lambda": 0.01 if choose_001 else 0.0,
        "selected_lambda_str": "0.01" if choose_001 else "0",
        "bh_verdict_bal_lam0_pct": bal0 * 100.0,
        "bh_verdict_bal_lam001_pct": bal1 * 100.0,
        "delta_bal_pp": delta_bal_pp,
        "bh_seeds_0_2_val_bal_sd_pp": float(bh_val_bal_sd_pp),
        "required_threshold_pp": threshold_pp,
        "bal_threshold_ok": bal_ok,
        "z_std_lam0": float(g0["z_std_per_dim"]),
        "z_std_lam001": float(g1["z_std_per_dim"]),
        "z_std_ok": std_ok,
        "eff_rank_lam0": float(g0["z_effective_rank"]),
        "eff_rank_lam001": float(g1["z_effective_rank"]),
        "eff_rank_ok": rank_ok,
        "no_collapse_ok": collapse_ok,
        "cos_margin_lam0": m0,
        "cos_margin_lam001": m1,
        "cos_margin_gain": cos_margin_gain,
        "cos_margin_ok": cos_margin_ok,
    }
    if "freerun_real_only" in val0 and "freerun_real_only" in val1:
        r0 = _bal_h1_100(val0["freerun_real_only"])
        r1 = _bal_h1_100(val1["freerun_real_only"])
        out["info_bh_real_verdict_bal_lam0_pct"] = r0 * 100.0
        out["info_bh_real_verdict_bal_lam001_pct"] = r1 * 100.0
        out["info_bh_real_delta_bal_pp"] = (r1 - r0) * 100.0
    return out


def _resolve_sd_pp(args) -> float:
    if args.bh_val_bal_sd_pp is not None:
        return float(args.bh_val_bal_sd_pp)
    if args.item1_json and os.path.exists(args.item1_json):
        d = json.load(open(args.item1_json))
        sd = d.get("bh_verdict_bal_h1_100_sd_ddof1")
        if sd is not None and math.isfinite(float(sd)):
            return float(sd) * 100.0
    if args.bh_val_jsons:
        vals = [_bal_h1_100(json.load(open(p))["freerun"]) * 100.0 for p in args.bh_val_jsons]
        if len(vals) >= 2:
            return float(np.std(vals, ddof=1))
    print(
        "ERROR: Bh seeds 0-2 VERDICT FR balanced accuracy SD is unavailable. "
        "Provide --item1_json (after GPU-A finishes Item 1), --bh_val_jsons (3 VERDICT val_eval JSONs), "
        "or --bh_val_bal_sd_pp. Refusing to guess SD=0.",
        file=sys.stderr,
    )
    sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val0", required=True, help="Bh L=32 lambda=0 val_eval JSON (split=val_verdict)")
    ap.add_argument("--val1", required=True, help="Bh L=32 lambda=0.01 val_eval JSON (split=val_verdict)")
    ap.add_argument("--item1_json", default=None, help="mm_item1_results.json containing bh_verdict_bal_h1_100_sd_ddof1")
    ap.add_argument("--bh_val_jsons", nargs="+", default=None, help="3 Bh s0-s2 VERDICT val_eval JSONs to compute ddof=1 SD")
    ap.add_argument("--bh_val_bal_sd_pp", type=float, default=None, help="explicit Bh seeds 0-2 VERDICT FR bal SD in pp")
    ap.add_argument("--allow_non_verdict", action="store_true", help="only for unit tests; never use in production")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sd_pp = _resolve_sd_pp(a)
    val0 = json.load(open(a.val0))
    val1 = json.load(open(a.val1))
    dec = select_step1_lambda(val0, val1, sd_pp, require_verdict=(not a.allow_non_verdict))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(dec, f, indent=2)
    print(json.dumps(dec, indent=2))
    print(f"SELECTED_LAMBDA={dec['selected_lambda_str']}")


if __name__ == "__main__":
    main()
