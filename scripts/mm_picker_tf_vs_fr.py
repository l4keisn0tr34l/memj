"""Decisive diagnostic: Free-run vs. Teacher-forced rank of D's best memory + real-vs-imagined top-1 on misses.

Runs on the exact same 102 test rollouts (34 eval trajectories x t0 in {216, 516, 900}) as scripts/mm_picker_probs.py:
  - Free-run (FR): model consumes its own predicted z-hat from t0 onward.
  - Teacher-forced (TF): real encoded frames Hreal at every step (zero query/history drift).

Tracks:
  1. Rank of D's best single memory (< t0, identical target memory in FR and TF) in the picker's softmax ranking:
     median rank, % in top 8 / top 20 / top 50, overall and per step h = 1..100.
  2. Also tracks TF rank of the best single memory across ALL valid candidates 0..N-1 (d_best_any) to control for
     newer real frames in [t0, s-1-W] appearing after h > W = 16.
  3. On FR steps where D's best memory is missed (rank > 8), records whether the picker's top-1 memory is
     REAL (< t0) or IMAGINED (>= t0), per step h = 1..100 (and restricted to h >= 17 where imagined candidates exist).

Usage:
  CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR=/tmp/mpl PYTHONPATH=. .venv/bin/python scripts/mm_picker_tf_vs_fr.py runs_mm/mm_B_s0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pilot_mm.models import MMWorldModel          # sets PILOT_N_AGE=25 before pilot.models
from pilot_mm import dataset as ds
from pilot_mm.data import unpack_vis
from pilot_mm.oracle import seen_age_freerun
from scripts.mm_picker_probs import HORIZON, HORIZONS_HIST, T0S, load_run, random_chance_topk, scorer_logits_all


def rank_summary(ranks):
    a = np.asarray(ranks, dtype=np.float64)
    return {
        "n": int(len(a)),
        "median": float(np.median(a)),
        "mean": float(np.mean(a)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "pct_top8": float((a <= 8).mean()),
        "pct_top20": float((a <= 20).mean()),
        "pct_top50": float((a <= 50).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", choices=("eval", "val"), default="eval")
    ap.add_argument("--real_only", action="store_true", help="restrict FR rollout + ranking candidates to real steps < t0")
    ap.add_argument("--tag", default=None, help="output filename stem (defaults to run basename)")
    ap.add_argument("--n_traj", type=int, default=34)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--fig_dir", default="figures/mm_picker_diag")
    ap.add_argument("--dev", default="cpu")
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device(args.dev)
    if dev.type == "cpu":
        torch.set_num_threads(4)

    m, variant, name = load_run(args.run, dev)
    stem = args.tag or (f"{name}_real_only" if args.real_only else name)
    man = ds.load_manifest()
    names = man[args.split][:args.n_traj]
    data = ds.TrajData(names, args.split, with_oracle=False)
    lab = ds.load_labels(names, args.split, keys=("vis",))

    W = m.W
    nt = len(T0S)
    gen = torch.Generator(device=dev).manual_seed(0)
    gen_tf = torch.Generator(device=dev).manual_seed(10000)

    # Per-horizon rank lists (h_idx = 0..99): single d_best AND tie-aware best-of-max-cov
    fr_ranks_h = [[] for _ in range(HORIZON)]
    tf_ranks_h = [[] for _ in range(HORIZON)]
    fr_tied_ranks_h = [[] for _ in range(HORIZON)]
    tf_tied_ranks_h = [[] for _ in range(HORIZON)]
    tf_any_ranks_h = [[] for _ in range(HORIZON)]
    fr_any_ranks_h = [[] for _ in range(HORIZON)]

    # Exact hypergeometric random-chance accumulators per horizon h_idx = 0..99
    chance_keys = ("single_top8", "single_top20", "single_top50",
                   "tied_top8", "tied_top20", "tied_top50", "tied_exp_rank", "n_ties")
    chance_sum_h = {k: np.zeros(HORIZON, dtype=np.float64) for k in chance_keys}
    chance_cnt_h = np.zeros(HORIZON, dtype=np.int64)

    # Misses (single d_best r_fr > 8 AND tie-aware r_fr_tied > 8) top-1 real vs imagined counters
    miss_tot_h = np.zeros(HORIZON, dtype=np.int64)
    miss_top1_real_h = np.zeros(HORIZON, dtype=np.int64)
    miss_top1_imag_h = np.zeros(HORIZON, dtype=np.int64)
    tmiss_tot_h = np.zeros(HORIZON, dtype=np.int64)
    tmiss_top1_real_h = np.zeros(HORIZON, dtype=np.int64)
    tmiss_top1_imag_h = np.zeros(HORIZON, dtype=np.int64)
    # Also all steps top-1 real vs imagined
    all_tot_h = np.zeros(HORIZON, dtype=np.int64)
    all_top1_real_h = np.zeros(HORIZON, dtype=np.int64)
    # Also miss with d_rank > 1
    miss1_tot_h = np.zeros(HORIZON, dtype=np.int64)
    miss1_top1_imag_h = np.zeros(HORIZON, dtype=np.int64)

    t0_groups = [(s0,) for s0 in T0S] if args.real_only else [T0S]
    try:
        with torch.no_grad():
            for a in range(0, len(names), 4):
                ids = list(range(a, min(a + 4, len(names))))
                items = [data[i] for i in ids]
                img = torch.stack([it["image"] for it in items]).to(dev)
                A = torch.stack([it["act"] for it in items]).to(dev)
                P = torch.stack([it["pose"] for it in items]).to(dev)
                Hreal = m.encoder(img).float()
                B_sz, T = A.shape
                vis_np = [unpack_vis(lab["vis"][i]).reshape(T, 81) for i in ids]

                for t0_sub in t0_groups:
                    m.predictor.real_upto = (t0_sub[0] - 1) if args.real_only else None
                    nt_sub = len(t0_sub)
                    rows = torch.arange(B_sz, device=dev).repeat_interleave(nt_sub)
                    t0 = torch.tensor(list(t0_sub) * B_sz, device=dev)
                    R = rows.shape[0]
                    rr = torch.arange(R, device=dev)
                    age_np = np.stack([seen_age_freerun(vis_np[b], s0, HORIZON) for b in range(B_sz) for s0 in t0_sub])

                    H_fr = Hreal[rows].clone()
                    H_tf = Hreal[rows]
                    Ar, Pr = A[rows], P[rows]
                    for i in range(HORIZON):
                        s = t0 + i
                        t_idx = (s - 1)[:, None]
                        sc_fr_all = scorer_logits_all(m.predictor, H_fr, Ar, Pr, t_idx, gen=gen).cpu().numpy()
                        sc_tf_all = scorer_logits_all(m.predictor, H_tf, Ar, Pr, t_idx, gen=gen_tf).cpu().numpy()
                        if m.predictor.retrieval == "random":
                            # Advance gen_tf once per step just like features() advances gen
                            _ = torch.rand((R, 1, T), device=dev, generator=gen_tf)

                        h_feat, _ = m.predictor.features(H_fr, Ar, Pr, t_idx, None, gen)
                        H_fr[rr, s] = m.head(h_feat[:, 0]).float()

                        for r_idx in range(R):
                            b_i = int(rows[r_idx])
                            t0_val = int(t0[r_idx])
                            s_val = int(s[r_idx])
                            jmax_tf = s_val - 1 - W
                            jmax_fr = min(jmax_tf, t0_val - 1) if args.real_only else jmax_tf
                            if jmax_fr < 0:
                                continue
                            N_tf = jmax_tf + 1
                            N_fr = jmax_fr + 1
                            vis_ep = vis_np[b_i]
                            seen_m = vis_ep[s_val] & (age_np[r_idx, i] > 0)
                            if not seen_m.any():
                                continue

                            cov_tf = (vis_ep[:N_tf] & seen_m[None, :]).sum(axis=1)
                            n_real = min(N_fr, t0_val)
                            rc = cov_tf[:n_real]
                            if len(rc) == 0 or rc.max() == 0:
                                continue
                            mx_cov = int(rc.max())
                            ties = np.nonzero(rc == mx_cov)[0]
                            m_ties = int(len(ties))
                            d_best = int(ties[-1])
                            d_best_any_tf = N_tf - 1 - int(np.argmax(cov_tf[::-1]))
                            d_best_any_fr = N_fr - 1 - int(np.argmax(cov_tf[:N_fr][::-1]))

                            # TF ALWAYS ranks against all causal real candidates 0..s-1-W (never restricted by --real_only)
                            sc_fr = sc_fr_all[r_idx, :N_fr]
                            sc_tf = sc_tf_all[r_idx, :N_tf]
                            r_fr = 1 + int((sc_fr > sc_fr[d_best]).sum())
                            r_tf = 1 + int((sc_tf > sc_tf[d_best]).sum())
                            r_fr_tied = 1 + int((sc_fr > float(sc_fr[ties].max())).sum())
                            r_tf_tied = 1 + int((sc_tf > float(sc_tf[ties].max())).sum())
                            r_tf_any = 1 + int((sc_tf > sc_tf[d_best_any_tf]).sum())
                            r_fr_any = 1 + int((sc_fr > sc_fr[d_best_any_fr]).sum())

                            fr_ranks_h[i].append(r_fr)
                            tf_ranks_h[i].append(r_tf)
                            fr_tied_ranks_h[i].append(r_fr_tied)
                            tf_tied_ranks_h[i].append(r_tf_tied)
                            tf_any_ranks_h[i].append(r_tf_any)
                            fr_any_ranks_h[i].append(r_fr_any)

                            chance_cnt_h[i] += 1
                            chance_sum_h["n_ties"][i] += m_ties
                            chance_sum_h["tied_exp_rank"][i] += (N_fr + 1.0) / (m_ties + 1.0)
                            for k_ in (8, 20, 50):
                                chance_sum_h[f"single_top{k_}"][i] += random_chance_topk(N_fr, 1, k_)
                                chance_sum_h[f"tied_top{k_}"][i] += random_chance_topk(N_fr, m_ties, k_)

                            top1_j = int(np.argmax(sc_fr))
                            is_real = top1_j < t0_val
                            all_tot_h[i] += 1
                            all_top1_real_h[i] += int(is_real)
                            if r_fr > 8:
                                miss_tot_h[i] += 1
                                miss_top1_real_h[i] += int(is_real)
                                miss_top1_imag_h[i] += int(not is_real)
                            if r_fr_tied > 8:
                                tmiss_tot_h[i] += 1
                                tmiss_top1_real_h[i] += int(is_real)
                                tmiss_top1_imag_h[i] += int(not is_real)
                            if r_fr > 1:
                                miss1_tot_h[i] += 1
                                miss1_top1_imag_h[i] += int(not is_real)

                print(f"[tf_vs_fr {stem}] {min(a + 4, len(names))}/{len(names)} trajs ({time.time() - t_start:.1f}s)", flush=True)
    finally:
        m.predictor.real_upto = None

    fr_all = np.concatenate(fr_ranks_h)
    tf_all = np.concatenate(tf_ranks_h)
    fr_tied_all = np.concatenate(fr_tied_ranks_h)
    tf_tied_all = np.concatenate(tf_tied_ranks_h)
    tf_any_all = np.concatenate(tf_any_ranks_h)
    fr_any_all = np.concatenate(fr_any_ranks_h)

    def per_step_stats(ranks_list):
        return {
            "median": [float(np.median(x)) for x in ranks_list],
            "pct_top8": [float((np.asarray(x) <= 8).mean()) for x in ranks_list],
            "pct_top20": [float((np.asarray(x) <= 20).mean()) for x in ranks_list],
            "pct_top50": [float((np.asarray(x) <= 50).mean()) for x in ranks_list],
        }

    fr_curve = per_step_stats(fr_ranks_h)
    tf_curve = per_step_stats(tf_ranks_h)
    fr_tied_curve = per_step_stats(fr_tied_ranks_h)
    tf_tied_curve = per_step_stats(tf_tied_ranks_h)
    tf_any_curve = per_step_stats(tf_any_ranks_h)

    tot_ch = max(int(chance_cnt_h.sum()), 1)
    chance_overall = {k: float(chance_sum_h[k].sum() / tot_ch) for k in chance_keys}
    chance_per_step = {k: (chance_sum_h[k] / np.maximum(chance_cnt_h, 1)).tolist() for k in ("single_top8", "tied_top8", "tied_exp_rank")}

    # Check if E's actual empirical baseline JSON already exists for the same split
    e_ref_path = os.path.join(
        os.path.dirname(args.out_json) if args.out_json else "results/mm_picker_diag",
        "mm_E_s0_tf_vs_fr.json" if args.split == "eval" else "mm_E_s0_lam0_tf_vs_fr.json",
    )
    e_actual = None
    if variant != "E" and os.path.exists(e_ref_path):
        ed = json.load(open(e_ref_path))
        if ed.get("split") == args.split:
            e_actual = {
                "source": e_ref_path,
                "freerun_single": ed.get("freerun_d_best_pre_t0", {}).get("overall_h1_100"),
                "freerun_tied": ed.get("freerun_tied_max_cov_pre_t0", {}).get("overall_h1_100"),
            }

    # Misses summary overall (h 1..100) and h 17..100 (where imagined candidates exist in j <= s-1-W)
    def miss_block(sl, tot_arr=miss_tot_h, real_arr=miss_top1_real_h, imag_arr=miss_top1_imag_h):
        mt = int(tot_arr[sl].sum())
        mr = int(real_arr[sl].sum())
        mi = int(imag_arr[sl].sum())
        at = int(all_tot_h[sl].sum())
        ar = int(all_top1_real_h[sl].sum())
        return {
            "n_misses_gt8": mt,
            "miss_top1_real_pct": mr / max(mt, 1),
            "miss_top1_imag_pct": mi / max(mt, 1),
            "all_steps_top1_real_pct": ar / max(at, 1),
            "all_steps_top1_imag_pct": (at - ar) / max(at, 1),
        }

    out = {
        "run": name,
        "tag": stem,
        "variant": variant,
        "lm": float(m.lm),
        "split": args.split,
        "real_only": bool(args.real_only),
        "n_rollouts": len(names) * nt,
        "freerun_d_best_pre_t0": {
            "overall_h1_100": rank_summary(fr_all),
            "by_horizon": {str(h): rank_summary(fr_ranks_h[h - 1]) for h in HORIZONS_HIST},
            "per_step": fr_curve,
        },
        "teacher_forced_d_best_pre_t0": {
            "overall_h1_100": rank_summary(tf_all),
            "by_horizon": {str(h): rank_summary(tf_ranks_h[h - 1]) for h in HORIZONS_HIST},
            "per_step": tf_curve,
        },
        "freerun_tied_max_cov_pre_t0": {
            "overall_h1_100": rank_summary(fr_tied_all),
            "by_horizon": {str(h): rank_summary(fr_tied_ranks_h[h - 1]) for h in HORIZONS_HIST},
            "per_step": fr_tied_curve,
        },
        "teacher_forced_tied_max_cov_pre_t0": {
            "overall_h1_100": rank_summary(tf_tied_all),
            "by_horizon": {str(h): rank_summary(tf_tied_ranks_h[h - 1]) for h in HORIZONS_HIST},
            "per_step": tf_tied_curve,
        },
        "random_chance_baseline": {
            "overall_h1_100": chance_overall,
            "per_step": chance_per_step,
        },
        "e_actual_baseline": e_actual,
        "teacher_forced_d_best_any_cand": {
            "overall_h1_100": rank_summary(tf_any_all),
            "by_horizon": {str(h): rank_summary(tf_any_ranks_h[h - 1]) for h in HORIZONS_HIST},
            "per_step": tf_any_curve,
        },
        "freerun_d_best_any_cand": {
            "overall_h1_100": rank_summary(fr_any_all),
        },
        "freerun_miss_top1_origin": {
            "h1_100": miss_block(slice(0, HORIZON)),
            "h17_100_when_imagined_available": miss_block(slice(W, HORIZON)),
            "h51_100": miss_block(slice(50, HORIZON)),
            "per_step_miss_top1_real_pct": (miss_top1_real_h / np.maximum(miss_tot_h, 1)).tolist(),
            "per_step_miss_top1_imag_pct": (miss_top1_imag_h / np.maximum(miss_tot_h, 1)).tolist(),
        },
        "freerun_tied_miss_top1_origin": {
            "h1_100": miss_block(slice(0, HORIZON), tmiss_tot_h, tmiss_top1_real_h, tmiss_top1_imag_h),
            "h17_100_when_imagined_available": miss_block(slice(W, HORIZON), tmiss_tot_h, tmiss_top1_real_h, tmiss_top1_imag_h),
            "h51_100": miss_block(slice(50, HORIZON), tmiss_tot_h, tmiss_top1_real_h, tmiss_top1_imag_h),
            "per_step_miss_top1_real_pct": (tmiss_top1_real_h / np.maximum(tmiss_tot_h, 1)).tolist(),
            "per_step_miss_top1_imag_pct": (tmiss_top1_imag_h / np.maximum(tmiss_tot_h, 1)).tolist(),
        },
    }

    out_json = args.out_json or os.path.join("results/mm_picker_diag", f"{stem}_tf_vs_fr.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_json}", flush=True)

    # 2x2 decisive plot: TF vs FR rank + miss top-1 real-vs-imagined split
    os.makedirs(args.fig_dir, exist_ok=True)
    hs = np.arange(1, HORIZON + 1)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8))

    # Panel A: Median rank vs horizon (FR vs TF pre-t0 vs TF any-cand)
    ax = axes[0, 0]
    ax.plot(hs, fr_curve["median"], color="#d95f02", lw=2.2, label=f"Free-run (D-best <t0, overall med={out['freerun_d_best_pre_t0']['overall_h1_100']['median']:.0f})")
    ax.plot(hs, tf_curve["median"], color="#1b9e77", lw=2.2, label=f"Teacher-forced (same D-best <t0, med={out['teacher_forced_d_best_pre_t0']['overall_h1_100']['median']:.0f})")
    ax.plot(hs, tf_any_curve["median"], color="#386cb0", lw=1.6, ls="--", label=f"Teacher-forced (best any cand, med={out['teacher_forced_d_best_any_cand']['overall_h1_100']['median']:.0f})")
    ax.axvline(W, color="#666666", ls=":", lw=1.0, label="h = 16 (imagined enter pool at h=17)")
    ax.set_xlabel("Horizon h", fontsize=9.5)
    ax.set_ylabel("Median rank of D's best memory (↓ better)", fontsize=9)
    ax.set_title("Median Rank vs. Horizon: Free-Run vs. Teacher-Forced", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)

    # Panel B: Top-8 recall vs horizon — single d_best vs tie-aware max-cov + exact random-chance baseline
    ax = axes[0, 1]
    fr8_s = out["freerun_d_best_pre_t0"]["overall_h1_100"]["pct_top8"] * 100
    tf8_s = out["teacher_forced_d_best_pre_t0"]["overall_h1_100"]["pct_top8"] * 100
    fr8_t = out["freerun_tied_max_cov_pre_t0"]["overall_h1_100"]["pct_top8"] * 100
    tf8_t = out["teacher_forced_tied_max_cov_pre_t0"]["overall_h1_100"]["pct_top8"] * 100
    ch8_s = chance_overall["single_top8"] * 100
    ch8_t = chance_overall["tied_top8"] * 100
    ax.plot(hs, np.array(fr_tied_curve["pct_top8"]) * 100, color="#1b9e77", lw=2.2, label=f"FR Tie-Aware Top-8 ({fr8_t:.1f}%)")
    ax.plot(hs, np.array(tf_tied_curve["pct_top8"]) * 100, color="#1b9e77", lw=1.9, ls="--", label=f"TF Tie-Aware Top-8 ({tf8_t:.1f}%)")
    ax.plot(hs, np.array(fr_curve["pct_top8"]) * 100, color="#d95f02", lw=2.0, label=f"FR Single d_best Top-8 ({fr8_s:.1f}%)")
    ax.plot(hs, np.array(tf_curve["pct_top8"]) * 100, color="#d95f02", lw=1.8, ls="--", label=f"TF Single d_best Top-8 ({tf8_s:.1f}%)")
    ax.plot(hs, np.array(chance_per_step["tied_top8"]) * 100, color="#555555", lw=1.5, ls=":", label=f"Random Chance Tie-Aware ({ch8_t:.1f}%)")
    ax.plot(hs, np.array(chance_per_step["single_top8"]) * 100, color="#999999", lw=1.3, ls=":", label=f"Random Chance Single ({ch8_s:.1f}%)")
    if e_actual and e_actual.get("freerun_tied"):
        e8 = e_actual["freerun_tied"]["pct_top8"] * 100
        ax.axhline(e8, color="#7570b3", lw=1.4, ls="-.", label=f"E Actual Tie-Aware Top-8 ({e8:.1f}%)")
    ax.set_ylim(0, 102)
    ax.set_xlabel("Horizon h", fontsize=9.5)
    ax.set_ylabel("% of steps in Top-8", fontsize=9)
    ax.set_title("Top-8 Recall: Tie-Aware vs. Single d_best (+ Chance Baseline)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=7.5)

    # Panel C: Overall rank histogram overlaid (FR vs TF)
    ax = axes[1, 0]
    rbins = np.unique(np.round(np.logspace(0, 3, 46)).astype(int))
    rbins = np.concatenate([[0.5], rbins + 0.5])
    ax.hist(fr_all, bins=rbins, weights=np.ones_like(fr_all) / len(fr_all), alpha=0.5, color="#d95f02", edgecolor="#a63603", lw=0.5,
            label=f"Free-run (med={out['freerun_d_best_pre_t0']['overall_h1_100']['median']:.0f}, top8={out['freerun_d_best_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}%)")
    ax.hist(tf_all, bins=rbins, weights=np.ones_like(tf_all) / len(tf_all), alpha=0.55, color="#1b9e77", edgecolor="#006d2c", lw=0.5,
            label=f"Teacher-forced (med={out['teacher_forced_d_best_pre_t0']['overall_h1_100']['median']:.0f}, top8={out['teacher_forced_d_best_pre_t0']['overall_h1_100']['pct_top8']*100:.1f}%)")
    ax.axvline(8, color="black", ls="--", lw=1.2, label="Top 8")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1050)
    ax.set_xlabel("Rank of D's best single memory (< t0)", fontsize=9.5)
    ax.set_ylabel("Fraction of rollout steps", fontsize=9)
    ax.set_title("Overall Rank Distribution: Free-Run vs. Teacher-Forced", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel D: Per-step Real vs. Imagined split of picker's Top-1 when D's best is MISSED (rank > 8)
    ax = axes[1, 1]
    p_real = np.array(out["freerun_miss_top1_origin"]["per_step_miss_top1_real_pct"]) * 100
    p_imag = np.array(out["freerun_miss_top1_origin"]["per_step_miss_top1_imag_pct"]) * 100
    mb_all = out["freerun_miss_top1_origin"]["h1_100"]
    mb_17 = out["freerun_miss_top1_origin"]["h17_100_when_imagined_available"]
    mb_51 = out["freerun_miss_top1_origin"]["h51_100"]
    ax.fill_between(hs, 0, p_real, color="#386cb0", alpha=0.65, label=f"Top-1 is REAL (< t0): {mb_all['miss_top1_real_pct']*100:.1f}% all / {mb_51['miss_top1_real_pct']*100:.1f}% h51–100")
    ax.fill_between(hs, p_real, p_real + p_imag, color="#e7298a", alpha=0.65, label=f"Top-1 is IMAGINED (≥ t0): {mb_all['miss_top1_imag_pct']*100:.1f}% all / {mb_51['miss_top1_imag_pct']*100:.1f}% h51–100")
    ax.axvline(W + 1, color="black", ls="--", lw=1.1, label="h = 17 (first step imagined cand exist)")
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Free-run horizon h", fontsize=9.5)
    ax.set_ylabel("% of misses (D-best rank > 8)", fontsize=9)
    ax.set_title(f"When D's Best Is Missed: Is Top-1 Real or Imagined? (h17–100: {mb_17['miss_top1_imag_pct']*100:.1f}% imag)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)

    fig.suptitle(f"{stem} ({variant}, λ={m.lm:g}, {args.split}) — Decisive Drift Test: Free-Run vs. Teacher-Forced D-Best Rank ({len(names)*nt} rollouts)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f_out = os.path.join(args.fig_dir, f"{stem}_tf_vs_fr_rank.png")
    fig.savefig(f_out, dpi=150)
    plt.close(fig)
    print(f"Wrote {f_out} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
