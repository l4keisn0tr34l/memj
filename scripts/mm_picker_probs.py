"""Arsh's picker softmax probability diagnostic (evaluation only, CPU-safe, reusable for B / Bc / Bh).

For ~100 free-run test rollouts (default: 34 eval trajectories x 3 start points t0 in {216, 516, 900} = 102 rollouts,
giving candidate counts N ~ 200, ~500, and ~900 at h=1), records the picker's full softmax distribution p over ALL N
candidate memories (j <= t - W, BEFORE top-8) at every horizon h = 1..100.

Outputs:
  - results/mm_picker_diag/<run>.json     : per-horizon and per-N-group summary metrics (normalised entropy,
                                            top-1 p*N, useful vs useless mass, useful base rate, mass on real)
  - figures/mm_picker_diag/<run>_by_horizon.png : overlaid histograms of p*N (useful vs useless) at h = 1,20,25,50,100
  - figures/mm_picker_diag/<run>_by_N.png       : overlaid histograms of p*N grouped by candidate count (~200/~500/~900)
                                                  + horizon curves of normalised entropy, top-1 p*N, and useful mass.

Usage:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/mm_picker_probs.py runs_mm/mm_B_s0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from pilot_mm.models import MMWorldModel          # sets PILOT_N_AGE=25 before pilot.models
from pilot.models import _gather_t
from pilot_mm import dataset as ds
from pilot_mm.data import unpack_vis
from pilot_mm.oracle import seen_age_freerun

T0S = (216, 516, 900)           # N_cand at h=1 is 200, 500, 884 (spanning ~200, ~500, ~900)
N_LABELS = {216: "~200 cand (200–299)", 516: "~500 cand (500–599)", 900: "~900 cand (884–983)"}
HORIZONS_HIST = (1, 20, 25, 50, 100)
HORIZON = 100


def random_chance_topk(N: int, m: int, k: int) -> float:
    """Exact hypergeometric P(>=1 of m tied optimal items lands in a uniform random top-k draw from N candidates)."""
    if N <= 0 or m <= 0:
        return 0.0
    if k >= N or m > N - k:
        return 1.0
    p_none = 1.0
    for r in range(k):
        p_none *= (N - m - r) / (N - r)
    return 1.0 - p_none


@torch.no_grad()
def scorer_logits_all(pred, H, A, P, t, gen=None):
    """Exact pre-top-k scorer logits [R, T] for single step t [R, 1], matching pilot/models.py WindowPredictor.select."""
    if pred.retrieval == "learned":
        X = pred.emb(H, A, P)
        q = pred.qnet(_gather_t(X, t))                                    # [R, 1, dq]
        key = pred.knet(pred.mem_z(H) + pred.emb.pose(P))                 # [R, T, dq]
        return torch.einsum("nmd,ntd->nmt", q, key).float()[:, 0, :] / math.sqrt(pred.dq)
    elif pred.retrieval == "learned_content":
        q_in, k_in = pred.content_qk_inputs(H, A, t)
        q, key = pred.qnet(q_in), pred.knet(k_in)
        return torch.einsum("nmd,ntd->nmt", q, key).float()[:, 0, :] / math.sqrt(pred.dq)
    elif pred.retrieval == "random":
        # Clone generator state so E's diagnostic ranking matches the exact random draw inside pred.features(..., gen)
        if gen is not None:
            g = torch.Generator(device=H.device)
            g.set_state(gen.get_state())
        else:
            g = None
        return torch.rand((H.shape[0], t.shape[1], H.shape[1]), device=H.device, generator=g).float()[:, 0, :]
    else:
        raise ValueError(f"Unsupported retrieval mode for scorer diagnostic: {pred.retrieval}")


def load_run(run_dir, dev):
    ck = torch.load(os.path.join(run_dir, "ckpt_final.pt"), map_location=dev, weights_only=False)
    meta_p = os.path.join(run_dir, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    name = os.path.basename(run_dir.rstrip("/"))
    variant = ck.get("variant") or name.split("_")[1]
    lm = float(meta.get("lm", ck.get("lm", 0.0)))
    m = MMWorldModel(variant, lm=lm).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, variant, name


def plot_hist_panel(ax, u_use, u_not, title, stats_text):
    # Log-spaced bins from 1e-3 to 300 in p*N (1.0 = uniform)
    bins = np.logspace(-3, 2.5, 56)
    uu = np.clip(u_use, bins[0], bins[-1])
    un = np.clip(u_not, bins[0], bins[-1])
    # Density histograms over log10(p*N) so overlaid areas are directly comparable (each sums to 1)
    w_u = np.ones_like(uu) / max(len(uu), 1)
    w_n = np.ones_like(un) / max(len(un), 1)
    ax.hist(un, bins=bins, weights=w_n, alpha=0.45, color="#d95f02", edgecolor="#a63603", linewidth=0.5, label="Useless (0 needed tiles)")
    ax.hist(uu, bins=bins, weights=w_u, alpha=0.55, color="#1b9e77", edgecolor="#006d2c", linewidth=0.5, label="Useful (≥1 needed tile)")
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.2, label="Uniform (p·N = 1)")
    ax.set_xscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("p × N  (1 = uniform)", fontsize=9)
    ax.set_ylabel("Fraction of memories per bin", fontsize=8.5)
    ax.grid(True, which="major", alpha=0.25)
    ax.text(
        0.97, 0.95, stats_text, transform=ax.transAxes,
        ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--split", choices=("eval", "val"), default="eval")
    ap.add_argument("--tag", default=None, help="output filename stem (defaults to run basename)")
    ap.add_argument("--n_traj", type=int, default=34, help="34 trajs x 3 t0s = 102 free-run rollouts")
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--fig_dir", default="figures/mm_picker_diag")
    ap.add_argument("--dev", default="cpu")
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device(args.dev)
    if dev.type == "cpu":
        torch.set_num_threads(6)

    m, variant, name = load_run(args.run, dev)
    stem = args.tag or name
    man = ds.load_manifest()
    names = man[args.split][:args.n_traj]
    data = ds.TrajData(names, args.split, with_oracle=False)
    lab = ds.load_labels(names, args.split, keys=("vis",))

    # Per-(t0_group, h) metric accumulators
    # Store lists for histogram points to avoid unbounded RAM:
    #   by_h[h] = {"use": [], "not": []} for h in HORIZONS_HIST
    #   by_n[t0] = {"use": [], "not": []} across h in HORIZONS_HIST (balanced across horizons)
    by_h = {h: {"use": [], "not": []} for h in HORIZONS_HIST}
    by_n = {t0: {"use": [], "not": []} for t0 in T0S}

    # Per-step scalar metrics: indexed by (t0, h_idx 0..99)
    metric_keys = ("norm_ent", "top1_pN", "mass_useful", "mass_useless", "useful_base_rate", "mass_real", "n_cand",
                   "d_best_in_top8", "d_best_in_top20", "d_best_in_top50", "d_best_rank_norm",
                   "n_max_cov_ties", "tied_best_in_top8", "tied_best_in_top20", "tied_best_in_top50",
                   "chance_single_top8", "chance_single_top20", "chance_single_top50",
                   "chance_tied_top8", "chance_tied_top20", "chance_tied_top50", "chance_tied_exp_rank")
    step_sum = {t0: {k: np.zeros(HORIZON, dtype=np.float64) for k in metric_keys} for t0 in T0S}
    step_cnt = {t0: np.zeros(HORIZON, dtype=np.int64) for t0 in T0S}
    d_ranks_by_t0 = {t0: [] for t0 in T0S}
    d_ranks_by_h = {h: [] for h in HORIZONS_HIST}
    tied_ranks_by_t0 = {t0: [] for t0 in T0S}
    tied_ranks_by_h = {h: [] for h in HORIZONS_HIST}

    gen = torch.Generator(device=dev).manual_seed(0)
    nt = len(T0S)
    W = m.W

    with torch.no_grad():
        for a in range(0, len(names), 4):
            ids = list(range(a, min(a + 4, len(names))))
            items = [data[i] for i in ids]
            img = torch.stack([it["image"] for it in items]).to(dev)
            A = torch.stack([it["act"] for it in items]).to(dev)
            P = torch.stack([it["pose"] for it in items]).to(dev)
            Hreal = m.encoder(img).float()
            B_sz, T = A.shape
            rows = torch.arange(B_sz, device=dev).repeat_interleave(nt)
            t0 = torch.tensor(list(T0S) * B_sz, device=dev)
            R = rows.shape[0]
            rr = torch.arange(R, device=dev)

            vis_np = [unpack_vis(lab["vis"][i]).reshape(T, 81) for i in ids]
            age_np = np.stack([seen_age_freerun(vis_np[b], s0, HORIZON) for b in range(B_sz) for s0 in T0S])

            H = Hreal[rows].clone()
            Ar, Pr = A[rows], P[rows]
            for i in range(HORIZON):
                h_step = i + 1
                s = t0 + i
                t_idx = (s - 1)[:, None]
                scores_all = scorer_logits_all(m.predictor, H, Ar, Pr, t_idx, gen=gen).cpu().numpy()  # [R, T]
                h_feat, _ = m.predictor.features(H, Ar, Pr, t_idx, None, gen)
                zhat = m.head(h_feat[:, 0]).float()
                H[rr, s] = zhat

                for r_idx in range(R):
                    b_i = int(rows[r_idx])
                    t0_val = int(t0[r_idx])
                    s_val = int(s[r_idx])
                    jmax = s_val - 1 - W
                    if jmax < 0:
                        continue
                    N = jmax + 1
                    vis_ep = vis_np[b_i]
                    seen_m = vis_ep[s_val] & (age_np[r_idx, i] > 0)
                    if not seen_m.any():
                        continue

                    # Useful = candidate j (0..N-1) shows >= 1 needed tile of target s
                    cov_counts = (vis_ep[:N] & seen_m[None, :]).sum(axis=1)
                    n_real = min(N, t0_val)
                    rc = cov_counts[:n_real]
                    if len(rc) == 0 or rc.max() == 0:
                        continue
                    useful = cov_counts > 0

                    sc = scores_all[r_idx, :N].astype(np.float64)
                    sc = sc - sc.max()
                    ex = np.exp(sc)
                    p = ex / ex.sum()
                    pN = p * N

                    # 1. Single D-best (< t0, most recent breaks ties — identical to oracle_freerun pick #1)
                    mx_cov = int(rc.max())
                    ties = np.nonzero(rc == mx_cov)[0]
                    m_ties = int(len(ties))
                    d_best = int(ties[-1])
                    d_rank = 1 + int((sc > sc[d_best]).sum())             # 1-indexed rank in picker's softmax
                    # 2. Tie-aware best rank among ALL equally-optimal max-coverage pre-t0 memories
                    tied_best_sc = float(sc[ties].max())
                    tied_rank = 1 + int((sc > tied_best_sc).sum())

                    ent = -np.sum(p * np.log(np.clip(p, 1e-15, 1.0))) / math.log(N)
                    top1 = float(pN.max())
                    m_use = float(p[useful].sum())
                    m_not = float(p[~useful].sum())
                    base = float(useful.mean())
                    m_real = float(p[:n_real].sum())

                    st = step_sum[t0_val]
                    st["norm_ent"][i] += ent
                    st["top1_pN"][i] += top1
                    st["mass_useful"][i] += m_use
                    st["mass_useless"][i] += m_not
                    st["useful_base_rate"][i] += base
                    st["mass_real"][i] += m_real
                    st["n_cand"][i] += N
                    st["d_best_in_top8"][i] += float(d_rank <= 8)
                    st["d_best_in_top20"][i] += float(d_rank <= 20)
                    st["d_best_in_top50"][i] += float(d_rank <= 50)
                    st["d_best_rank_norm"][i] += d_rank / N
                    st["n_max_cov_ties"][i] += m_ties
                    st["tied_best_in_top8"][i] += float(tied_rank <= 8)
                    st["tied_best_in_top20"][i] += float(tied_rank <= 20)
                    st["tied_best_in_top50"][i] += float(tied_rank <= 50)
                    st["chance_single_top8"][i] += random_chance_topk(N, 1, 8)
                    st["chance_single_top20"][i] += random_chance_topk(N, 1, 20)
                    st["chance_single_top50"][i] += random_chance_topk(N, 1, 50)
                    st["chance_tied_top8"][i] += random_chance_topk(N, m_ties, 8)
                    st["chance_tied_top20"][i] += random_chance_topk(N, m_ties, 20)
                    st["chance_tied_top50"][i] += random_chance_topk(N, m_ties, 50)
                    st["chance_tied_exp_rank"][i] += (N + 1.0) / (m_ties + 1.0)
                    step_cnt[t0_val][i] += 1
                    d_ranks_by_t0[t0_val].append(d_rank)
                    tied_ranks_by_t0[t0_val].append(tied_rank)

                    if h_step in by_h:
                        u_use = pN[useful].astype(np.float32)
                        u_not = pN[~useful].astype(np.float32)
                        by_h[h_step]["use"].append(u_use)
                        by_h[h_step]["not"].append(u_not)
                        by_n[t0_val]["use"].append(u_use)
                        by_n[t0_val]["not"].append(u_not)
                        d_ranks_by_h[h_step].append(d_rank)
                        tied_ranks_by_h[h_step].append(tied_rank)

            print(f"[{name}] {min(a + 4, len(names))}/{len(names)} trajs ({time.time() - t_start:.1f}s)", flush=True)

    # Summarise metrics
    def summarize_slice(t0_list, h_indices):
        out = {}
        tot_c = sum(int(step_cnt[t0][h_indices].sum()) for t0 in t0_list)
        out["n_rollout_steps"] = tot_c
        for k in metric_keys:
            v = sum(float(step_sum[t0][k][h_indices].sum()) for t0 in t0_list) / max(tot_c, 1)
            out[k] = v
        out["useful_enrichment"] = out["mass_useful"] / max(out["useful_base_rate"], 1e-9)
        return out

    def rank_stats(arr):
        a = np.asarray(arr, dtype=np.float64)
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

    all_ranks = np.concatenate([np.asarray(d_ranks_by_t0[t0], dtype=np.int32) for t0 in T0S])
    all_tied_ranks = np.concatenate([np.asarray(tied_ranks_by_t0[t0], dtype=np.int32) for t0 in T0S])
    ov = summarize_slice(T0S, np.arange(HORIZON))
    summary = {
        "run": name,
        "tag": stem,
        "variant": variant,
        "lm": float(m.lm),
        "split": args.split,
        "n_trajectories": len(names),
        "t0s": list(T0S),
        "n_rollouts": len(names) * len(T0S),
        "overall_h1_100": ov,
        "by_horizon": {str(h): summarize_slice(T0S, np.array([h - 1])) for h in HORIZONS_HIST},
        "by_N_group_all_h": {str(t0): summarize_slice([t0], np.arange(HORIZON)) for t0 in T0S},
        "by_N_group_hist_h": {str(t0): summarize_slice([t0], np.array([h - 1 for h in HORIZONS_HIST])) for t0 in T0S},
        "d_best_rank": {
            "overall_h1_100": rank_stats(all_ranks),
            "by_horizon": {str(h): rank_stats(d_ranks_by_h[h]) for h in HORIZONS_HIST},
            "by_N_group": {str(t0): rank_stats(d_ranks_by_t0[t0]) for t0 in T0S},
        },
        "d_best_tied_max_cov_rank": {
            "overall_h1_100": rank_stats(all_tied_ranks),
            "by_horizon": {str(h): rank_stats(tied_ranks_by_h[h]) for h in HORIZONS_HIST},
            "by_N_group": {str(t0): rank_stats(tied_ranks_by_t0[t0]) for t0 in T0S},
            "mean_num_ties": ov["n_max_cov_ties"],
            "random_chance_baseline": {
                "single_top8": ov["chance_single_top8"],
                "single_top20": ov["chance_single_top20"],
                "single_top50": ov["chance_single_top50"],
                "tied_top8": ov["chance_tied_top8"],
                "tied_top20": ov["chance_tied_top20"],
                "tied_top50": ov["chance_tied_top50"],
                "tied_expected_mean_rank": ov["chance_tied_exp_rank"],
            },
        },
        "per_step_curves": {
            str(t0): {
                k: (step_sum[t0][k] / np.maximum(step_cnt[t0], 1)).tolist()
                for k in ("norm_ent", "top1_pN", "mass_useful", "useful_base_rate", "mass_real",
                          "d_best_in_top8", "d_best_in_top20", "d_best_in_top50",
                          "tied_best_in_top8", "tied_best_in_top20", "tied_best_in_top50",
                          "chance_single_top8", "chance_tied_top8")
            }
            for t0 in T0S
        },
    }

    out_json = args.out_json or os.path.join("results/mm_picker_diag", f"{stem}.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_json}", flush=True)

    os.makedirs(args.fig_dir, exist_ok=True)

    # Figure 1: Histograms by horizon (h = 1, 20, 25, 50, 100)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    axes_flat = axes.flatten()
    for idx, h in enumerate(HORIZONS_HIST):
        ax = axes_flat[idx]
        u_use = np.concatenate(by_h[h]["use"])
        u_not = np.concatenate(by_h[h]["not"])
        st = summary["by_horizon"][str(h)]
        txt = (f"H_norm = {st['norm_ent']:.3f}\n"
               f"top1·N = {st['top1_pN']:.1f}\n"
               f"mass useful = {st['mass_useful']*100:.1f}% (base {st['useful_base_rate']*100:.1f}%)\n"
               f"enrichment = {st['useful_enrichment']:.2f}× | real = {st['mass_real']*100:.1f}%")
        plot_hist_panel(ax, u_use, u_not, f"Horizon h = {h}  (mean N = {st['n_cand']:.0f})", txt)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    # 6th panel: Overall horizon curves (useful mass vs base rate, norm entropy, top1*N)
    ax_c = axes_flat[5]
    hs = np.arange(1, HORIZON + 1)
    c_ent = np.mean([summary["per_step_curves"][str(t0)]["norm_ent"] for t0 in T0S], axis=0)
    c_use = np.mean([summary["per_step_curves"][str(t0)]["mass_useful"] for t0 in T0S], axis=0)
    c_base = np.mean([summary["per_step_curves"][str(t0)]["useful_base_rate"] for t0 in T0S], axis=0)
    c_real = np.mean([summary["per_step_curves"][str(t0)]["mass_real"] for t0 in T0S], axis=0)
    ax_c.plot(hs, c_ent, label="Normalised entropy", color="#386cb0", lw=2)
    ax_c.plot(hs, c_use, label="Prob mass on useful", color="#1b9e77", lw=2)
    ax_c.plot(hs, c_base, label="Useful base rate (uniform)", color="#1b9e77", ls="--", lw=1.4)
    ax_c.plot(hs, c_real, label="Prob mass on real (< t0)", color="#7570b3", ls=":", lw=1.8)
    ax_c.set_ylim(0, 1.05)
    ax_c.set_xlabel("Free-run horizon h", fontsize=9)
    ax_c.set_ylabel("Ratio / Probability", fontsize=9)
    ax_c.set_title("Per-step summary across h = 1..100", fontsize=10, fontweight="bold")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="lower right", fontsize=8)

    fig.suptitle(f"{stem} ({variant}, λ={m.lm:g}, {args.split}) — Pre-top-k Softmax Probabilities p × N by Free-Run Horizon ({len(names)*nt} rollouts)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f1 = os.path.join(args.fig_dir, f"{stem}_by_horizon.png")
    fig.savefig(f1, dpi=150)
    plt.close(fig)

    # Figure 2: Histograms grouped by candidate count (~200, ~500, ~900) + curves by group
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    colors_g = {216: "#1b9e77", 516: "#386cb0", 900: "#7570b3"}
    for idx, t0 in enumerate(T0S):
        ax = axes[0, idx]
        u_use = np.concatenate(by_n[t0]["use"])
        u_not = np.concatenate(by_n[t0]["not"])
        st = summary["by_N_group_all_h"][str(t0)]
        txt = (f"H_norm = {st['norm_ent']:.3f}\n"
               f"top1·N = {st['top1_pN']:.1f}\n"
               f"mass useful = {st['mass_useful']*100:.1f}% (base {st['useful_base_rate']*100:.1f}%)\n"
               f"enrichment = {st['useful_enrichment']:.2f}× | real = {st['mass_real']*100:.1f}%")
        plot_hist_panel(ax, u_use, u_not, N_LABELS[t0], txt)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    # Bottom row: curves split by candidate-count group
    ax0, ax1, ax2 = axes[1, 0], axes[1, 1], axes[1, 2]
    for t0 in T0S:
        c = summary["per_step_curves"][str(t0)]
        lbl = N_LABELS[t0]
        col = colors_g[t0]
        ax0.plot(hs, c["norm_ent"], label=lbl, color=col, lw=1.8)
        ax1.plot(hs, c["top1_pN"], label=lbl, color=col, lw=1.8)
        ax2.plot(hs, c["mass_useful"], label=lbl + " (useful)", color=col, lw=1.8)
        ax2.plot(hs, c["useful_base_rate"], color=col, ls="--", lw=1.1, alpha=0.7)
    ax0.set_title("Normalised Entropy vs Horizon", fontsize=10, fontweight="bold")
    ax0.set_xlabel("Horizon h"); ax0.set_ylabel("H(p) / log(N)"); ax0.set_ylim(0, 1.05); ax0.grid(True, alpha=0.25); ax0.legend(fontsize=8)
    ax1.set_title("Top-1 Probability × N vs Horizon", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Horizon h"); ax1.set_ylabel("max(p) × N"); ax1.grid(True, alpha=0.25); ax1.legend(fontsize=8)
    ax2.set_title("Useful Prob Mass (solid) vs Uniform Base (dashed)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Horizon h"); ax2.set_ylabel("Probability Mass"); ax2.set_ylim(0, 1.05); ax2.grid(True, alpha=0.25); ax2.legend(fontsize=7.5)

    fig.suptitle(f"{stem} ({variant}, λ={m.lm:g}, {args.split}) — Pre-top-k Softmax Probabilities p × N by Candidate Count ({len(names)*nt} rollouts)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f2 = os.path.join(args.fig_dir, f"{stem}_by_N.png")
    fig.savefig(f2, dpi=150)
    plt.close(fig)

    # Figure 3: Rank of D's best single memory within the picker's softmax ranking
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    rbins = np.unique(np.round(np.logspace(0, 3, 46)).astype(int))
    rbins = np.concatenate([[0.5], rbins + 0.5])

    # Panel A: Overall rank histogram (single d_best + tie-aware best-of-max-cov)
    ax = axes[0, 0]
    rs = summary["d_best_rank"]["overall_h1_100"]
    rt = summary["d_best_tied_max_cov_rank"]["overall_h1_100"]
    ax.hist(all_ranks, bins=rbins, weights=np.ones_like(all_ranks) / len(all_ranks),
            color="#386cb0", alpha=0.55, edgecolor="#1f4e79", linewidth=0.5,
            label=f"Single d_best (med={rs['median']:.0f}, top8={rs['pct_top8']*100:.1f}%)")
    ax.hist(all_tied_ranks, bins=rbins, weights=np.ones_like(all_tied_ranks) / len(all_tied_ranks),
            color="#1b9e77", alpha=0.45, edgecolor="#006d2c", linewidth=0.5,
            label=f"Tie-aware max-cov (med={rt['median']:.0f}, top8={rt['pct_top8']*100:.1f}%)")
    for k_, col, ls in ((8, "black", "--"), (20, "#d95f02", ":"), (50, "#e7298a", ":")):
        ax.axvline(k_, color=col, linestyle=ls, linewidth=1.3, label=f"Top {k_}")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1050)
    ax.set_xlabel("Rank (1 = top pick)", fontsize=9.5)
    ax.set_ylabel("Fraction of rollout steps", fontsize=9)
    ax.set_title(f"Overall Rank Distribution (h = 1..100, {rs['n']} steps)", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    # Panel B: Rank CDF by candidate-count group
    ax = axes[0, 1]
    ks = np.arange(1, 1001)
    for t0 in T0S:
        arr = np.asarray(d_ranks_by_t0[t0], dtype=np.int32)
        cdf = np.array([(arr <= k_).mean() for k_ in ks])
        st_r = summary["d_best_rank"]["by_N_group"][str(t0)]
        ax.plot(ks, cdf * 100, color=colors_g[t0], lw=2.0,
                label=f"{N_LABELS[t0]} (med={st_r['median']:.0f}, top8={st_r['pct_top8']*100:.1f}%)")
    for k_, ls in ((8, "--"), (20, ":"), (50, "-.")):
        ax.axvline(k_, color="#444444", linestyle=ls, lw=1.0, alpha=0.8)
        ax.text(k_ * 1.07, 4, f"k={k_}", fontsize=8, color="#333333")
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Top-k cutoff (log scale)", fontsize=9.5)
    ax.set_ylabel("% of steps with D's best in top-k", fontsize=9)
    ax.set_title("Cumulative Recall of D's Best Memory by Candidate Count", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    # Panel C: Rank histograms at h = 1 vs h = 25 vs h = 100
    ax = axes[1, 0]
    for h_, col in ((1, "#1b9e77"), (25, "#386cb0"), (100, "#d95f02")):
        arr = np.asarray(d_ranks_by_h[h_], dtype=np.int32)
        st_h = summary["d_best_rank"]["by_horizon"][str(h_)]
        ax.hist(arr, bins=rbins, weights=np.ones_like(arr) / len(arr), histtype="step", lw=1.8, color=col,
                label=f"h = {h_} (med={st_h['median']:.0f}, top8={st_h['pct_top8']*100:.1f}%)")
    ax.axvline(8, color="black", ls="--", lw=1.1, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1050)
    ax.set_xlabel("Rank of D's best single memory", fontsize=9.5)
    ax.set_ylabel("Fraction of rollout steps", fontsize=9)
    ax.set_title("Rank Shift Across Horizons (h = 1 vs 25 vs 100)", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    # Panel D: % in top 8 / top 20 / top 50 vs horizon + tie-aware Top-8 & exact random chance
    ax = axes[1, 1]
    rc_b = summary["d_best_tied_max_cov_rank"]["random_chance_baseline"]
    t8_curve = np.mean([summary["per_step_curves"][str(t0)]["tied_best_in_top8"] for t0 in T0S], axis=0) * 100
    ch8_t = np.mean([summary["per_step_curves"][str(t0)]["chance_tied_top8"] for t0 in T0S], axis=0) * 100
    ch8_s = np.mean([summary["per_step_curves"][str(t0)]["chance_single_top8"] for t0 in T0S], axis=0) * 100
    ax.plot(hs, t8_curve, lw=2.2, color="#006d2c", label=f"Tie-aware Top 8 ({rt['pct_top8']*100:.1f}%)")
    for k_, col in ((8, "#1b9e77"), (20, "#d95f02"), (50, "#e7298a")):
        curve = np.mean([summary["per_step_curves"][str(t0)][f"d_best_in_top{k_}"] for t0 in T0S], axis=0) * 100
        ax.plot(hs, curve, lw=1.8, color=col, ls="-" if k_ == 8 else "--", label=f"Single Top {k_} ({rs[f'pct_top{k_}'] * 100:.1f}%)")
    ax.plot(hs, ch8_t, lw=1.5, color="#555555", ls=":", label=f"Chance Tie-aware Top 8 ({rc_b['tied_top8']*100:.1f}%)")
    ax.plot(hs, ch8_s, lw=1.2, color="#999999", ls=":", label=f"Chance Single Top 8 ({rc_b['single_top8']*100:.1f}%)")
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Free-run horizon h", fontsize=9.5)
    ax.set_ylabel("% of steps in top-k", fontsize=9)
    ax.set_title("Top-k Recall vs. Horizon (Single & Tie-Aware + Chance)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.92)

    fig.suptitle(f"{stem} ({variant}, λ={m.lm:g}, {args.split}) — Rank of D's Best Single Memory in Picker Softmax ({len(names)*nt} rollouts)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    f3 = os.path.join(args.fig_dir, f"{stem}_d_best_rank.png")
    fig.savefig(f3, dpi=150)
    plt.close(fig)
    print(f"Wrote {f1}, {f2}, and {f3} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
