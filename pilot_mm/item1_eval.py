"""Item 1 zero-training evaluation pass for Memory Maze (Carbon Stage 1/2 locked spec).

Runs strictly AFTER Bh s0-s2 and E s0-s2 finish (evaluation only, zero training).
Evaluates on official T0S = (500, 600, 700, 800, 900), HORIZON = 100, reporting all metrics by
horizon (h1-10, h11-25, h26-50, h51-100, h1-100):
  - selected-set hit rate (tie-aware: >=1 tied max-coverage pre-t0 frame in the 8 actually chosen S_8)
  - exact hypergeometric chance line
  - joint coverage (all picks & real picks)
  - free-run raw accuracy and class-balanced accuracy (0.5 * (wall_rec + free_rec))

Components:
  (a) Anatomy re-measure on full validation rollouts (Bh s0-s2): query-norm drop, imagined-key
      logit bias, burst redundancy (median temporal gap, % <= 3 frames, unique clusters).
  (b) NormBank + Div-MMR (bank-centered L2-cosine Q/K with temperature tau + greedy temporal-stride
      and latent-cosine MMR diversity), both normal and real-only.
  (c) E-div-real control (temporally stratified random real picks, bias = 0) on BOTH E s0-s2
      and Bh s0-s2 weights; pass mark uses, in each seed, whichever of the two is higher in that seed.
  (d) Prefix-TTT query calibration (closed-form ridge regression shrunk toward I on pre-t0
      self-rollouts strictly inside [0, 499]), both normal and real-only.
  (e) Tape-Bayes zero-training prototype (action-conditioned tape transition + clean real-to-real
      topological loop-jump graph + off-map/null state; zero pose, zero simulator labels).

Stage 0 (gate, runs FIRST): Bh-real (real-only free-run) on the full TEST split for Bh seed 0 must reproduce the
official pilot number results/mm_test/mm_Bh_s0.json (freerun_real_only, all 1,000 episodes, h1-100):
raw 80.847 % and balanced 76.024 %, each within 0.1 pp. Otherwise the script writes stage0_gate.json and STOPS
(exit code 3) before any tuning. The Stage 0 result is cached and reused as the TEST Bh_real seed-0 entry.

Selection rule (strictly validation-only; test reported alongside, NEVER used to choose):
  1. Hyperparameters for (b), (d), (e) are selected on TUNE (100 val trajectories) by h51-100 FR balanced
     accuracy, mean over seeds (tie-breaking on h51-100 selected-set hit rate).
  2. Locked pass mark (fixed 1 Jan 2027, before any results), on VERDICT (400 val trajectories), h51-100,
     Bh s0-s2 paired by seed (seed s of a method uses the Bh seed-s weights; Bh_real seed s is its pair):
       (a) bal(X, s) > bal(Bh_real, s) in all 3 seeds, AND mean_s(gain_s) > 2 * SD_s(gain_s) (ddof=1),
           AND mean_s(gain_s) >= 0.5 pp, where gain_s = bal(X, s) - bal(Bh_real, s);
       (b) hit_rate(X, s) > hit_rate(Bh_real, s) in all 3 seeds;
       (c) bal(X, s) > max(bal(E_div_real_E, s), bal(E_div_real_Bh, s)) in all 3 seeds, i.e. in each seed the
           method must beat whichever E-div-real control is higher IN THAT SEED (strict, per-seed maximum).
     PASS = (a) AND (b) AND (c); it requires exactly 3 seeds (with fewer seeds nothing can pass).
     If several methods pass, the winner is the one with the largest mean balanced gain over Bh_real;
     every method's results are reported either way. bal = 0.5 * (wall_rec + free_rec).

E-div-real random picks use a fixed, seed-dependent generator seed: E_DIV_SEED_BASE + training seed
(= 1000 + s; the same for the E and Bh weights of one seed, so the two controls are paired). Logged in the output.

Resume: every (split, method, config, seed) evaluation is written to <out_dir>/parts/ as soon as it finishes
(atomic write), keyed by a signature of everything that determines it: SHA-256 of this file and of every module it
imports that computes results (pilot/models.py, pilot/latent_match.py, pilot/env.py, pilot_mm/{models, evaluate, judge,
data, dataset, oracle, val_split, geom, raycast}.py), checkpoint SHA-256, judge SHA-256, episodes, method, params,
generator seed, device, GPU name, torch/CUDA version, batch size. A rerun skips finished parts; any change recomputes.

Usage (the judge must be given explicitly: the plateau judge, runs_mm/judge_plateau/judge.pt; any other judge is an
error unless --allow_nonplateau_judge is passed):
  python -m pilot_mm.item1_eval --seeds 0 1 2 --dev cuda --out_dir results/mm_item1 \
      --runs_root /home/aarnav/attjep/runs_mm --judge /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt
  python -m pilot_mm.item1_eval ... --stage0_only            # gate only (about 9 min on the 3060 Ti)
  CUDA_VISIBLE_DEVICES="" python -m pilot_mm.item1_eval --seeds 0 --n_tune 2 --n_verdict 2 --n_test 2 \
      --fast_grid --skip_stage0 --dev cpu --out_dir /tmp/item1_smoke \
      --runs_root /home/aarnav/attjep/runs_mm --judge /home/aarnav/attjep/runs_mm/judge_plateau/judge.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import dataset as ds
from .data import unpack_vis
from .evaluate import HBINS, HORIZON, T0S, _acc_add, _class_add, _finish, _traj_targets
from .judge import Judge
from .models import DM, MMWorldModel
from .oracle import seen_age_freerun
from .val_split import DEFAULT_SPLIT_PATH, make_or_load_val_split

# Strictly causal pre-t0 calibration starts inside [0, 499]: max frame accessed is 380 + 99 = 479 < 500
PREFIX_TTT_T_CALS = (200, 260, 320, 380)
PREFIX_TTT_HORIZON = 100

# Stage 0 gate: official Bh s0 real-only TEST free-run, all 1,000 episodes, h1-100 (results/mm_test/mm_Bh_s0.json)
STAGE0_REF = {"tile_all_h1_100": 0.80847, "bal_all_h1_100": 0.76024}
STAGE0_TOL_PP = 0.1
# E-div-real generator seed = E_DIV_SEED_BASE + training seed (fixed, logged; same for E and Bh weights of a seed)
E_DIV_SEED_BASE = 1000
PASS_HB = "h51_100"
PASS_MIN_MEAN_GAIN_PP = 0.5   # (a): mean paired balanced-accuracy gain over Bh_real must be >= 0.5 pp
PASS_MARK_RULE = (
    "VERDICT h51-100, paired by seed over exactly 3 seeds: (a) bal > Bh_real in all 3 seeds AND mean paired gain > "
    "2 x SD (ddof=1) of the per-seed gains AND mean paired gain >= 0.5 pp; (b) hit rate > Bh_real in all 3 seeds; (c) in each of the 3 seeds, bal > "
    "whichever of E_div_real_E / E_div_real_Bh has the higher bal in that seed (per-seed maximum). "
    "Winner among passing methods: largest mean bal gain over Bh_real."
)
CACHE_VERSION = 1


def e_div_gen_seed(seed) -> int:
    return E_DIV_SEED_BASE + int(seed)

DEFAULT_GRIDS = {
    "normbank_tau": [0.05, 0.10, 0.20],
    "div_mmr": [
        {"delta_min": 0, "lambda_div": 0.0},
        {"delta_min": 6, "lambda_div": 0.0},
        {"delta_min": 10, "lambda_div": 0.0},
        {"delta_min": 15, "lambda_div": 0.0},
        {"delta_min": 6, "lambda_div": 0.5},
        {"delta_min": 10, "lambda_div": 0.5},
        {"delta_min": 10, "lambda_div": 1.0},
        {"delta_min": 10, "lambda_div": 2.0},
    ],
    "prefix_ttt": [
        {"mu": 1.0, "horizon_split": False},
        {"mu": 10.0, "horizon_split": False},
        {"mu": 50.0, "horizon_split": False},
        {"mu": 200.0, "horizon_split": False},
        {"mu": 10.0, "horizon_split": True},
        {"mu": 50.0, "horizon_split": True},
    ],
    "tape_bayes": [
        {"gamma": 0.5, "tau_m": 0.10, "alpha_jump": 0.20, "null_q": 0.90, "delta_min": 6},
        {"gamma": 1.0, "tau_m": 0.10, "alpha_jump": 0.20, "null_q": 0.90, "delta_min": 6},
        {"gamma": 2.0, "tau_m": 0.10, "alpha_jump": 0.20, "null_q": 0.90, "delta_min": 6},
        {"gamma": 1.0, "tau_m": 0.05, "alpha_jump": 0.30, "null_q": 0.90, "delta_min": 6},
        {"gamma": 1.0, "tau_m": 0.20, "alpha_jump": 0.10, "null_q": 0.85, "delta_min": 10},
        {"gamma": 1.0, "tau_m": 0.10, "alpha_jump": 0.20, "null_q": 0.95, "delta_min": 0},
    ],
}

FAST_GRIDS = {
    "normbank_tau": [0.10],
    "div_mmr": [{"delta_min": 10, "lambda_div": 0.5}],
    "prefix_ttt": [{"mu": 50.0, "horizon_split": False}],
    "tape_bayes": [{"gamma": 1.0, "tau_m": 0.10, "alpha_jump": 0.20, "null_q": 0.90, "delta_min": 6}],
}


def random_chance_topk(N: int, m: int, k: int = 8) -> float:
    """Exact hypergeometric P(>=1 of m tied max-coverage items lands in uniform random k-subset of N)."""
    if N <= 0 or m <= 0:
        return 0.0
    if k >= N or m > N - k:
        return 1.0
    p_none = 1.0
    for r in range(k):
        p_none *= (N - m - r) / (N - r)
    return 1.0 - p_none


def _bal_from(m: dict, hb: str) -> float:
    wr = m.get(f"wall_rec_all_{hb}", float("nan"))
    fr = m.get(f"free_rec_all_{hb}", float("nan"))
    return 0.5 * (wr + fr)


def _load_model(run_dir: str, dev: torch.device, manifest_sha: str | None = None):
    ck = torch.load(os.path.join(run_dir, "ckpt_final.pt"), map_location=dev, weights_only=False)
    if manifest_sha is not None:
        assert ck.get("manifest") in (None, manifest_sha), f"{run_dir}: checkpoint manifest != data manifest"
    meta_p = os.path.join(run_dir, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    name = os.path.basename(run_dir.rstrip("/"))
    variant = ck.get("variant") or name.split("_")[1]
    lm = float(meta.get("lm", ck.get("lm", 0.0)))
    m = MMWorldModel(variant, lm=lm).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, variant, name


def _load_judge(jpath: str, dev: torch.device, manifest_sha: str | None = None) -> tuple[Judge, dict]:
    jk = torch.load(jpath, map_location=dev, weights_only=False)
    if manifest_sha is not None:
        assert jk.get("manifest") == manifest_sha, f"{jpath}: judge manifest != data manifest"
    judge = Judge().to(dev).eval()
    judge.load_state_dict(jk["model"])
    for p in judge.parameters():
        p.requires_grad_(False)
    return judge, {"path": jpath, "steps": int(jk.get("steps", 0))}


@torch.no_grad()
def _features_with_custom_mem(
    pred,
    H: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    t: torch.Tensor,
    sel: torch.Tensor,
    selv: torch.Tensor,
    bias: torch.Tensor,
    null_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact equivalent of WindowPredictor.features() using externally supplied (sel, selv, bias).

    Args:
        H: [N, T, DZ], A: [N, T], P: [N, T, 4], t: [N, 1]
        sel: [N, 1, k] long (-1 invalid), selv: [N, 1, k] bool, bias: [N, 1, k] float
        null_bias: optional [N, 1, 1] float logit bias for the null token (defaults to 0.0).
    Returns:
        h: [N, DM]
    """
    Nn = H.shape[0]
    M = t.shape[1]
    W = pred.W
    X = pred.emb(H, A, P)
    idx = t[..., None] + torch.arange(-(W - 1), 1, device=H.device)
    valid = idx >= 0
    x = X[torch.arange(Nn, device=H.device)[:, None, None], idx.clamp(min=0)].reshape(Nn * M, W, DM)
    valid = valid.reshape(Nn * M, W)
    causal = torch.ones(W, W, dtype=torch.bool, device=H.device).tril()
    eye = torch.eye(W, dtype=torch.bool, device=H.device)
    mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]

    selc = sel.clamp(min=0)
    bi = torch.arange(Nn, device=H.device)[:, None, None]
    age = pred.age_bucket(t[..., None] - selc)
    mtok = pred.mem_z(H[bi, selc]) + pred.emb.pose(P[bi, selc]) + pred.age(age)
    mtok = torch.cat([mtok, pred.null.expand(Nn, M, 1, DM).to(mtok.dtype)], 2)
    nb = torch.zeros(Nn, M, 1, device=H.device, dtype=bias.dtype) if null_bias is None else null_bias.to(bias.dtype)
    bias_full = torch.cat([bias.masked_fill(~selv, float("-inf")), nb], 2)
    mem = mtok.reshape(Nn * M, -1, DM)
    bias_4d = bias_full.reshape(Nn * M, 1, 1, -1)

    pos = torch.arange(W, device=H.device)
    for blk in pred.blocks:
        x = blk(x, mask=mask, rope_pos=pos, mem=mem, mem_bias=bias_4d)
    x = x[:, -1]
    for pad in pred.pads:
        x = pad(x)
    return pred.ln_f(x).reshape(Nn, M, DM)[:, 0]


@torch.no_grad()
def _content_qk(pred, H: torch.Tensor, A: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute content-only scorer query q [N, dq] at t [N, 1] and all keys k [N, T, dq]. No pose."""
    q_in, k_in = pred.content_qk_inputs(H, A, t)
    return pred.qnet(q_in)[:, 0].float(), pred.knet(k_in).float()


def _log_weight_bias(vals: torch.Tensor, selv: torch.Tensor, k: int) -> torch.Tensor:
    """Exact WindowPredictor.select log-weight bias for k hard picks (uniform scores -> bias 0)."""
    logits = vals.masked_fill(~selv, -1e9)
    logw = torch.log_softmax(logits, -1) + math.log(k)
    return torch.where(selv, logw, torch.zeros_like(logw)).masked_fill(~selv, float("-inf"))


def _select_topk_from_scores(scores: torch.Tensor, cand: torch.Tensor, k: int = 8):
    """scores [R, T], cand [R, T] bool -> sel [R, 1, k], selv [R, 1, k], bias [R, 1, k]."""
    sc = scores.float().masked_fill(~cand, float("-inf"))
    vals, sel = sc.topk(k, dim=-1)
    selv = torch.isfinite(vals)
    sel = torch.where(selv, sel, torch.full_like(sel, -1))
    bias = _log_weight_bias(vals, selv, k)
    return sel[:, None, :], selv[:, None, :], bias[:, None, :]


def _select_div_mmr(
    scores: torch.Tensor,
    cand: torch.Tensor,
    H_norm: torch.Tensor,
    k: int = 8,
    delta_min: int = 10,
    lambda_div: float = 0.5,
):
    """Greedy temporal-stride + latent-cosine MMR selection over valid candidates.

    scores: [R, T] float, cand: [R, T] bool, H_norm: [R, T, DZ] L2-normalized latents.
    Returns sel [R, 1, k], selv [R, 1, k], bias [R, 1, k].
    """
    scores = scores.float()
    R, T = scores.shape
    dev = scores.device
    t_idx = torch.arange(T, device=dev)
    sel = torch.full((R, k), -1, dtype=torch.long, device=dev)
    vals = torch.full((R, k), float("-inf"), dtype=torch.float32, device=dev)

    avail = cand.clone()
    max_sim = torch.zeros((R, T), dtype=torch.float32, device=dev)
    rr = torch.arange(R, device=dev)

    for m in range(k):
        eff = scores - (lambda_div * max_sim if (m > 0 and lambda_div > 0.0) else 0.0)
        eff_masked = eff.masked_fill(~avail, float("-inf"))
        # Fallback if temporal stride exhausted all candidates on some row
        no_avail = ~avail.any(dim=-1)
        if no_avail.any():
            fallback_avail = cand.clone()
            for prev_m in range(m):
                pm = sel[:, prev_m]
                ok_p = pm >= 0
                if ok_p.any():
                    fallback_avail[rr[ok_p], pm[ok_p]] = False
            eff_fb = eff.masked_fill(~fallback_avail, float("-inf"))
            eff_masked = torch.where(no_avail[:, None], eff_fb, eff_masked)

        best_val, best_j = eff_masked.max(dim=-1)
        valid_m = torch.isfinite(best_val)
        sel[:, m] = torch.where(valid_m, best_j, torch.full_like(best_j, -1))
        # Use unpenalized relevance score for cross-attention bias weighting
        raw_v = scores[rr, best_j.clamp(min=0)]
        vals[:, m] = torch.where(valid_m, raw_v, torch.full_like(raw_v, float("-inf")))

        if m + 1 < k:
            # Suppress exact pick and temporal window |j - best_j| < delta_min
            if delta_min > 0:
                too_close = (t_idx[None, :] - best_j[:, None]).abs() < delta_min
                avail = avail & (~(too_close & valid_m[:, None]))
            else:
                avail[rr[valid_m], best_j[valid_m]] = False
            if lambda_div > 0.0:
                chosen_h = H_norm[rr, best_j.clamp(min=0)]                 # [R, DZ]
                sim = torch.einsum("rd,rtd->rt", chosen_h, H_norm).float()  # [R, T]
                max_sim = torch.where(valid_m[:, None], torch.maximum(max_sim, sim), max_sim)

    selv = sel >= 0
    bias = _log_weight_bias(vals, selv, k)
    return sel[:, None, :], selv[:, None, :], bias[:, None, :]


def _select_e_div_real(t0: torch.Tensor, s: torch.Tensor, W: int, k: int, gen: torch.Generator, dev: torch.device):
    """Temporally stratified random real picks (< t0, <= s-1-W), bias = 0. Zero learned scorer."""
    R = t0.shape[0]
    jmax = torch.minimum(s - 1 - W, t0 - 1)                                # [R]
    sel = torch.full((R, k), -1, dtype=torch.long, device=dev)
    for r in range(R):
        N = int(jmax[r].item()) + 1
        if N <= 0:
            continue
        if N <= k:
            sel[r, :N] = torch.arange(N, device=dev)
        else:
            edges = torch.linspace(0, N, k + 1, device=dev)
            u = torch.rand((k,), device=dev, generator=gen)
            lo = edges[:-1].long()
            hi = edges[1:].long().clamp(min=lo + 1)
            sel[r] = lo + (u * (hi - lo).float()).long().clamp(max=hi - lo - 1)
    selv = sel >= 0
    bias = torch.zeros((R, k), dtype=torch.float32, device=dev).masked_fill(~selv, float("-inf"))
    return sel[:, None, :], selv[:, None, :], bias[:, None, :]


def _normbank_scores(q: torch.Tensor, key: torch.Tensor, cand: torch.Tensor, tau: float) -> torch.Tensor:
    """Bank-centered L2-cosine scores: kills both query-norm collapse and global synthetic mean shift."""
    # Center keys over each row's valid candidate set
    cm = cand.float()                                                       # [R, T]
    denom = cm.sum(dim=-1, keepdim=True).clamp(min=1.0)                     # [R, 1]
    k_mean = (key * cm[..., None]).sum(dim=1, keepdim=True) / denom[..., None]
    k_c = key - k_mean
    q_hat = F.normalize(q, dim=-1, eps=1e-6)                                # [R, dq]
    k_hat = F.normalize(k_c, dim=-1, eps=1e-6)                              # [R, T, dq]
    return torch.einsum("rd,rtd->rt", q_hat, k_hat).float() / tau


@torch.no_grad()
def _fit_prefix_ttt(
    model: MMWorldModel,
    Hreal: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    real_only: bool,
    mu: float,
    horizon_split: bool,
    dev: torch.device,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Calibrate linear query debiaser W_cal, b_cal per episode strictly inside [0, 499] (< min(T0S)).

    Runs PREFIX_TTT_T_CALS = (200, 260, 320, 380) for 100 steps (max frame 479 < 500) in one batched pass.
    Returns dict mapping bucket ("all", or "early"/"late") -> (W [B, dq, dq], b [B, dq]).
    """
    pred = model.predictor
    B, T = A.shape
    t_cals = PREFIX_TTT_T_CALS
    assert max(t_cals) + PREFIX_TTT_HORIZON <= min(T0S), "Prefix-TTT must stay strictly inside [0, 499]"
    nt = len(t_cals)
    rows = torch.arange(B, device=dev).repeat_interleave(nt)
    t0 = torch.tensor(list(t_cals) * B, device=dev)
    R = rows.shape[0]
    rr = torch.arange(R, device=dev)
    dq = pred.dq

    H = Hreal[rows].clone()
    Ar, Pr = A[rows], P[rows]
    gen = torch.Generator(device=dev).manual_seed(1337)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda"))

    q_fr_all = torch.empty((PREFIX_TTT_HORIZON, R, dq), device=dev, dtype=torch.float32)
    q_tf_all = torch.empty((PREFIX_TTT_HORIZON, R, dq), device=dev, dtype=torch.float32)

    with ac():
        for i in range(PREFIX_TTT_HORIZON):
            s = t0 + i
            ti = (s - 1)[:, None]
            q_fr, k_fr = _content_qk(pred, H, Ar, ti)
            q_tf, _ = _content_qk(pred, Hreal[rows], Ar, ti)
            q_fr_all[i] = q_fr
            q_tf_all[i] = q_tf

            j = torch.arange(T, device=dev)[None, :]
            cand = j <= (s - 1 - pred.W)[:, None]
            if real_only:
                cand = cand & (j <= (t0 - 1)[:, None])
            scores = torch.einsum("rd,rtd->rt", q_fr, k_fr).float() / math.sqrt(dq)
            sel, selv, bias = _select_topk_from_scores(scores, cand, pred.k)
            h = _features_with_custom_mem(pred, H, Ar, Pr, ti, sel, selv, bias)
            H[rr, s] = model.head(h).float()

    def _solve_ridge(q_in_b: torch.Tensor, q_tgt_b: torch.Tensor):
        # q_in_b, q_tgt_b: [B, N_pairs, dq]; shrink W toward I and b toward 0
        N_p = q_in_b.shape[1]
        ones = torch.ones((B, N_p, 1), device=dev, dtype=torch.float32)
        X = torch.cat([q_in_b, ones], dim=-1)                               # [B, N_p, dq+1]
        XtX = torch.bmm(X.transpose(1, 2), X)                               # [B, dq+1, dq+1]
        reg = torch.eye(dq + 1, device=dev, dtype=torch.float32)[None] * mu
        W0 = torch.zeros((B, dq + 1, dq), device=dev, dtype=torch.float32)
        W0[:, :dq, :dq] = torch.eye(dq, device=dev, dtype=torch.float32)[None]
        rhs = torch.bmm(X.transpose(1, 2), q_tgt_b) + mu * W0               # [B, dq+1, dq]
        theta = torch.linalg.solve(XtX + reg, rhs)                          # [B, dq+1, dq]
        return theta[:, :dq, :].transpose(1, 2).contiguous(), theta[:, dq, :].contiguous()

    # Reshape [H, B*nt, dq] -> [B, H*nt, dq]
    q_fr_b = q_fr_all.permute(1, 0, 2).reshape(B, nt, PREFIX_TTT_HORIZON, dq)
    q_tf_b = q_tf_all.permute(1, 0, 2).reshape(B, nt, PREFIX_TTT_HORIZON, dq)
    if not horizon_split:
        W_all, b_all = _solve_ridge(q_fr_b.reshape(B, -1, dq), q_tf_b.reshape(B, -1, dq))
        return {"all": (W_all, b_all)}
    W_e, b_e = _solve_ridge(q_fr_b[:, :, :25, :].reshape(B, -1, dq), q_tf_b[:, :, :25, :].reshape(B, -1, dq))
    W_l, b_l = _solve_ridge(q_fr_b[:, :, 25:, :].reshape(B, -1, dq), q_tf_b[:, :, 25:, :].reshape(B, -1, dq))
    return {"early": (W_e, b_e), "late": (W_l, b_l)}


class TapeBayesTracker:
    """Zero-training action-conditioned topological belief filter over clean real tape [0..t0-1] + off-map null state.

    Uses NO pose and NO simulator labels:
      - Local action-conditioned tape propagation: j -> j+1 if A[j] == a_{t-1}, else small diffusion
      - Real-to-real topological loop-jump matrix M_jj' built strictly from clean real keys k(z_0..z_{t0-1})
      - Explicit off-map/null state (last index) absorbing mass when no real memory matches well
      - Uncertainty-weighted Bayesian update with bank-centered L2-cosine content scores
    """

    def __init__(
        self,
        k_real: torch.Tensor,
        a_real: torch.Tensor,
        t0: torch.Tensor,
        tau_m: float = 0.10,
        alpha_jump: float = 0.20,
        gamma: float = 1.0,
        null_q: float = 0.90,
        p_off: float = 0.05,
        p_reenter: float = 0.05,
        top_m: int = 8,
    ):
        self.R, self.T_max, _ = k_real.shape
        self.dev = k_real.device
        self.t0 = t0                                                        # [R]
        self.a_real = a_real                                                # [R, T_max]
        self.alpha_jump = alpha_jump
        self.gamma = gamma
        self.null_q = null_q
        self.p_off = p_off
        self.p_reenter = p_reenter

        # Precompute sparse top-m real-to-real topological loop jumps strictly on clean prefix j < t0
        self.jump_idx = torch.zeros((self.R, self.T_max, top_m), dtype=torch.long, device=self.dev)
        self.jump_w = torch.zeros((self.R, self.T_max, top_m), dtype=torch.float32, device=self.dev)
        for r in range(self.R):
            n = int(t0[r].item())
            kr = k_real[r, :n]                                              # [n, dq]
            kr = F.normalize(kr - kr.mean(0, keepdim=True), dim=-1, eps=1e-6)
            sim = (kr @ kr.T) / tau_m                                       # [n, n]
            idx = torch.arange(n, device=self.dev)
            # Restrict jumps to non-local revisits |j' - j| > 5 so local tape handles continuity
            nonlocal_m = (idx[:, None] - idx[None, :]).abs() > 5
            sim = sim.masked_fill(~nonlocal_m, float("-inf"))
            m_use = min(top_m, max(n - 11, 1))
            vals, inds = sim.topk(m_use, dim=-1)
            w = torch.softmax(vals.masked_fill(~torch.isfinite(vals), -1e9), dim=-1)
            self.jump_idx[r, :n, :m_use] = inds
            self.jump_w[r, :n, :m_use] = w

        # Belief state b: [R, T_max + 1], index T_max is the explicit off-map/null state
        self.b = torch.zeros((self.R, self.T_max + 1), dtype=torch.float32, device=self.dev)
        self.initialized = False

    def step(
        self,
        a_prev: torch.Tensor,
        scores_norm: torch.Tensor,
        cand_real: torch.Tensor,
        H_norm: torch.Tensor,
        k: int = 8,
        delta_min: int = 6,
    ):
        """Propagate belief by exact action a_prev [R], fuse content likelihood scores_norm [R, T], pick top-k."""
        scores_norm = scores_norm.float()
        R, T = scores_norm.shape
        dev = self.dev
        eps = 1e-12

        if not self.initialized:
            prior = torch.zeros_like(self.b)
            cm = cand_real.float()
            prior[:, :T] = cm / cm.sum(dim=-1, keepdim=True).clamp(min=1.0) * (1.0 - self.p_off)
            prior[:, T] = self.p_off
            self.initialized = True
        else:
            b_real = self.b[:, :T]                                          # [R, T]
            b_null = self.b[:, T]                                           # [R]
            # 1. Local action-conditioned tape propagation
            act_match = (self.a_real[:, :T] == a_prev[:, None])             # [R, T]
            local = torch.zeros_like(b_real)
            # Matched action -> strong forward step j -> j+1; mismatch -> stay/neighbor diffusion
            fwd_w = torch.where(act_match, 0.85, 0.25) * b_real
            stay_w = torch.where(act_match, 0.10, 0.50) * b_real
            back_w = torch.where(act_match, 0.05, 0.25) * b_real
            local[:, 1:] += fwd_w[:, :-1]
            local[:, -1] += fwd_w[:, -1]
            local += stay_w
            local[:, :-1] += back_w[:, 1:]
            local[:, 0] += back_w[:, 0]

            # 2. Real-to-real topological loop-jump propagation (clean real <-> real, zero z_hat drift)
            jumped = torch.zeros_like(b_real)
            # Scatter mass b_real[r, j] * jump_w[r, j, m] -> jump_idx[r, j, m]
            mass = (b_real[:, :, None] * self.jump_w[:, :T, :]).reshape(R, -1)
            dest = self.jump_idx[:, :T, :].reshape(R, -1)
            jumped.scatter_add_(1, dest, mass)

            prop_real = (1.0 - self.alpha_jump) * local + self.alpha_jump * jumped
            prop_real = prop_real * cand_real.float()
            # Re-enter from off-map null state uniformly over valid real candidates
            cm = cand_real.float()
            unif = cm / cm.sum(dim=-1, keepdim=True).clamp(min=1.0)
            prior_real = (1.0 - self.p_off) * prop_real + self.p_reenter * b_null[:, None] * unif
            prior_null = self.p_off * prop_real.sum(dim=-1) + (1.0 - self.p_reenter) * b_null

            prior = torch.cat([prior_real, prior_null[:, None]], dim=-1)
            prior = prior / prior.sum(dim=-1, keepdim=True).clamp(min=eps)

        # 3. Observation likelihood update with off-map/null threshold
        # Compute per-row quantile of valid real scores for the off-map state
        null_score = torch.empty((R,), device=dev, dtype=torch.float32)
        for r in range(R):
            vr = scores_norm[r, cand_real[r]]
            null_score[r] = torch.quantile(vr.float(), self.null_q) if vr.numel() > 0 else 0.0

        log_post_real = torch.log(prior[:, :T].clamp(min=eps)) + self.gamma * scores_norm
        log_post_real = log_post_real.masked_fill(~cand_real, float("-inf"))
        log_post_null = torch.log(prior[:, T].clamp(min=eps)) + self.gamma * null_score
        log_post = torch.cat([log_post_real, log_post_null[:, None]], dim=-1)
        log_post = log_post - torch.logsumexp(log_post, dim=-1, keepdim=True)
        self.b = torch.exp(log_post)

        # 4. Select top-k real memories from belief log-posterior (with optional temporal spacing delta_min)
        if delta_min > 0:
            sel, selv, bias = _select_div_mmr(
                log_post_real, cand_real, H_norm, k=k, delta_min=delta_min, lambda_div=0.0
            )
        else:
            sel, selv, bias = _select_topk_from_scores(log_post_real, cand_real, k=k)
        # Scale null token bias gently when off-map belief is high: log(b_null / (1 - b_null)) clamped
        b_null_now = self.b[:, T].clamp(min=1e-4, max=0.95)
        null_bias = torch.log(b_null_now / (1.0 - b_null_now)).clamp(min=-2.0, max=2.0)[:, None, None]
        return sel, selv, bias, null_bias


@torch.no_grad()
def evaluate_method(
    model: MMWorldModel,
    judge: Judge,
    data: ds.TrajData,
    lab: dict,
    indices: list[int],
    dev: torch.device,
    method: str,
    real_only: bool = False,
    params: dict[str, Any] | None = None,
    t0s: tuple[int, ...] = T0S,
    horizon: int = HORIZON,
    bs_traj: int = 8,
    gen_seed: int = 0,
    collect_anatomy: bool = False,
) -> dict[str, Any]:
    """Evaluate one zero-training retrieval method over `indices` on official T0S = (500..900).

    Methods:
      - "baseline": standard Bh scorer (normal or real_only)
      - "e_div_real": temporally stratified random real picks (< t0, bias = 0)
      - "normbank_div_mmr": bank-centered L2-cosine Q/K (tau) + greedy Div-MMR (delta_min, lambda_div)
      - "prefix_ttt": causal pre-t0 ridge query calibration inside [0, 499] (mu, horizon_split)
      - "tape_bayes": action-conditioned topological belief filter over clean real tape + null state
    """
    params = params or {}
    model.eval()
    pred = model.predictor
    W, k = model.W, model.k
    nt = len(t0s)
    gen = torch.Generator(device=dev).manual_seed(gen_seed)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda"))

    tot: dict[str, tuple[float, float]] = {}
    anat: dict[str, dict[str, list[float]]] = {
        f"h{lo}_{hi}": {
            "q_tf_norm": [], "q_fr_norm": [], "k_real_norm": [], "k_imag_norm": [],
            "logit_gap_imag_minus_real": [], "burst_med_gap": [], "burst_le3": [], "burst_clusters": [],
        }
        for lo, hi in HBINS
    }
    # Global mean-shift accumulators for h51_100 anatomy (sum & count of vectors)
    ms_acc = {
        "q_fr_sum": np.zeros(pred.dq, dtype=np.float64), "q_fr_n": 0,
        "k_real_sum": np.zeros(pred.dq, dtype=np.float64), "k_real_n": 0,
        "k_imag_sum": np.zeros(pred.dq, dtype=np.float64), "k_imag_n": 0,
    }

    for a in range(0, len(indices), bs_traj):
        ids = indices[a:a + bs_traj]
        items = [data[i] for i in ids]
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)
        with ac():
            Hreal = torch.cat([model.encoder(img[e:e + 8]).float() for e in range(0, img.shape[0], 8)])
        B, T = A.shape
        rows = torch.arange(B, device=dev).repeat_interleave(nt)
        t0 = torch.tensor(list(t0s) * B, device=dev)
        R = rows.shape[0]
        rr = torch.arange(R, device=dev)
        j_grid = torch.arange(T, device=dev)[None, :]

        tg = [_traj_targets(data, i, lab) for i in ids]
        wall = torch.from_numpy(np.stack([x[0] for x in tg])).to(dev)
        vis = torch.from_numpy(np.stack([x[1] for x in tg])).to(dev)
        visn = [x[1] for x in tg]
        age = torch.from_numpy(np.stack([seen_age_freerun(visn[b], s0, horizon) for b in range(B) for s0 in t0s])).to(dev)

        # Per-episode calibration / tracker setup (strictly < t0!)
        ttt_cal = None
        if method == "prefix_ttt":
            ttt_cal = _fit_prefix_ttt(
                model, Hreal, A, P,
                real_only=real_only,
                mu=float(params.get("mu", 50.0)),
                horizon_split=bool(params.get("horizon_split", False)),
                dev=dev,
            )

        H = Hreal[rows].clone()
        Ar, Pr = A[rows], P[rows]
        H_norm = F.normalize(H, dim=-1, eps=1e-6)

        tb_tracker = None
        if method == "tape_bayes":
            with ac():
                _, k_init = _content_qk(pred, Hreal[rows], Ar, (t0 - 1)[:, None])
            tb_tracker = TapeBayesTracker(
                k_init, Ar, t0,
                tau_m=float(params.get("tau_m", 0.10)),
                alpha_jump=float(params.get("alpha_jump", 0.20)),
                gamma=float(params.get("gamma", 1.0)),
                null_q=float(params.get("null_q", 0.90)),
            )

        with ac():
            for i in range(horizon):
                s = t0 + i
                ti = (s - 1)[:, None]
                cand_all = j_grid <= (s - 1 - W)[:, None]
                cand_real = cand_all & (j_grid <= (t0 - 1)[:, None])
                cand = cand_real if (real_only or method in ("e_div_real", "tape_bayes")) else cand_all

                null_bias = None
                if method == "e_div_real":
                    sel, selv, bias = _select_e_div_real(t0, s, W, k, gen, dev)
                else:
                    q_fr, k_fr = _content_qk(pred, H, Ar, ti)
                    if method == "baseline":
                        scores = torch.einsum("rd,rtd->rt", q_fr, k_fr).float() / math.sqrt(pred.dq)
                        sel, selv, bias = _select_topk_from_scores(scores, cand, k)
                    elif method == "normbank_div_mmr":
                        scores = _normbank_scores(q_fr, k_fr, cand, tau=float(params.get("tau", 0.10)))
                        sel, selv, bias = _select_div_mmr(
                            scores, cand, H_norm, k=k,
                            delta_min=int(params.get("delta_min", 10)),
                            lambda_div=float(params.get("lambda_div", 0.5)),
                        )
                    elif method == "prefix_ttt":
                        bucket = "all" if "all" in ttt_cal else ("early" if i < 25 else "late")
                        Wc, bc = ttt_cal[bucket]
                        Wb, bb = Wc[rows], bc[rows]                         # [R, dq, dq], [R, dq]
                        q_corr = torch.einsum("rij,rj->ri", Wb, q_fr).float() + bb
                        scores = torch.einsum("rd,rtd->rt", q_corr, k_fr).float() / math.sqrt(pred.dq)
                        sel, selv, bias = _select_topk_from_scores(scores, cand, k)
                    elif method == "tape_bayes":
                        scores = _normbank_scores(q_fr, k_fr, cand_real, tau=float(params.get("tau", 0.10)))
                        sel, selv, bias, null_bias = tb_tracker.step(
                            Ar[rr, s - 1], scores, cand_real, H_norm, k=k,
                            delta_min=int(params.get("delta_min", 6)),
                        )
                    else:
                        raise ValueError(f"Unknown method: {method}")

                    # Optional anatomy measurements on full rollouts (always on baseline Bh)
                    if collect_anatomy:
                        q_tf, _ = _content_qk(pred, Hreal[rows], Ar, ti)
                        raw_sc = torch.einsum("rd,rtd->rt", q_fr, k_fr).float() / math.sqrt(pred.dq)
                        qn_tf = q_tf.norm(dim=-1).cpu().numpy()
                        qn_fr = q_fr.norm(dim=-1).cpu().numpy()
                        sel_np = sel[:, 0].cpu().numpy()
                        for lo_, hi_ in HBINS:
                            if not (lo_ <= i + 1 <= hi_):
                                continue
                            hb = f"h{lo_}_{hi_}"
                            anat[hb]["q_tf_norm"].extend(qn_tf.tolist())
                            anat[hb]["q_fr_norm"].extend(qn_fr.tolist())
                            for r_i in range(R):
                                t0v = int(t0[r_i].item())
                                jmax_v = int(s[r_i].item()) - 1 - W
                                kr_v = k_fr[r_i, :min(jmax_v + 1, t0v)]
                                if kr_v.shape[0] > 0:
                                    anat[hb]["k_real_norm"].append(float(kr_v.norm(dim=-1).mean().item()))
                                if jmax_v >= t0v:
                                    ki_v = k_fr[r_i, t0v:jmax_v + 1]
                                    anat[hb]["k_imag_norm"].append(float(ki_v.norm(dim=-1).mean().item()))
                                    gap_v = float(raw_sc[r_i, t0v:jmax_v + 1].mean().item() - raw_sc[r_i, :t0v].mean().item())
                                    anat[hb]["logit_gap_imag_minus_real"].append(gap_v)
                                picks = np.sort(sel_np[r_i][sel_np[r_i] >= 0])
                                if len(picks) >= 2:
                                    diffs = np.diff(picks)
                                    mg = float(np.median(diffs))
                                    anat[hb]["burst_med_gap"].append(mg)
                                    anat[hb]["burst_le3"].append(float(mg <= 3.0))
                                    anat[hb]["burst_clusters"].append(float(1 + (diffs >= 10).sum()))
                        if i >= 50:
                            ms_acc["q_fr_sum"] += q_fr.sum(0).cpu().numpy()
                            ms_acc["q_fr_n"] += R
                            for r_i in range(R):
                                t0v = int(t0[r_i].item())
                                jmax_v = int(s[r_i].item()) - 1 - W
                                if t0v > 0:
                                    ms_acc["k_real_sum"] += k_fr[r_i, :t0v].sum(0).cpu().numpy()
                                    ms_acc["k_real_n"] += t0v
                                if jmax_v >= t0v:
                                    ms_acc["k_imag_sum"] += k_fr[r_i, t0v:jmax_v + 1].sum(0).cpu().numpy()
                                    ms_acc["k_imag_n"] += (jmax_v + 1 - t0v)

                h = _features_with_custom_mem(pred, H, Ar, Pr, ti, sel, selv, bias, null_bias=null_bias)
                zhat = model.head(h).float()
                H[rr, s] = zhat
                H_norm[rr, s] = F.normalize(zhat, dim=-1, eps=1e-6)

                frame = model.decoder(zhat).float().clamp(0, 1)
                lw, _, _ = judge(frame, P[rows, s])
                pw = lw.float() > 0
                w = wall[rows, s]
                ok = (pw == w)
                v = vis[rows, s]
                ag = age[:, i]
                seen = v & (ag > 0)
                cos = F.cosine_similarity(zhat, Hreal[rows, s], dim=-1)
                mse = ((frame - img[rows, s].float() / 255.0) ** 2).mean((1, 2, 3))

                # Retrieval metrics + LOCKED selected-set tie-aware hit rate & hypergeometric chance
                sel_2d = sel[:, 0]                                          # [R, k]
                selv_2d = selv[:, 0]                                        # [R, k]
                selc = sel_2d.clamp(min=0)
                real_sel = selv_2d & (sel_2d <= (t0[:, None] - 1))
                sv = vis[rows[:, None], selc]                               # [R, k, 81]
                shown_all = (sv & selv_2d[:, :, None]).any(1)
                shown_real = (sv & real_sel[:, :, None]).any(1)
                has_seen = seen.any(-1)
                seen_cnt = seen.sum(-1).clamp(min=1).float()
                jc_all = (shown_all & seen).sum(-1).float() / seen_cnt
                jc_real = (shown_real & seen).sum(-1).float() / seen_cnt

                # Exact selected-set tie-aware top-8 hit rate & exact chance on pre-t0 optimal ties
                hit_sum = 0.0
                chance_sum = 0.0
                hit_n = 0.0
                sel_cpu = sel_2d.cpu().numpy()
                selv_cpu = selv_2d.cpu().numpy()
                seen_cpu = seen.cpu().numpy()
                for r_i in range(R):
                    if not seen_cpu[r_i].any():
                        continue
                    b_i = int(rows[r_i].item())
                    t0v = int(t0[r_i].item())
                    sv_i = int(s[r_i].item())
                    jmax_all = sv_i - 1 - W
                    if jmax_all < 0:
                        continue
                    n_real = min(jmax_all + 1, t0v)
                    N_cand = n_real if (real_only or method in ("e_div_real", "tape_bayes")) else (jmax_all + 1)
                    rc = (visn[b_i][:n_real] & seen_cpu[r_i][None, :]).sum(axis=1)
                    if len(rc) == 0 or rc.max() == 0:
                        continue
                    mx = int(rc.max())
                    ties_set = set(np.nonzero(rc == mx)[0].tolist())
                    chosen_set = {int(j_) for j_, ok_ in zip(sel_cpu[r_i], selv_cpu[r_i]) if ok_}
                    hit_sum += 1.0 if (ties_set & chosen_set) else 0.0
                    chance_sum += random_chance_topk(N_cand, len(ties_set), k)
                    hit_n += 1.0

                for lo_, hi_ in HBINS:
                    if not (lo_ <= i + 1 <= hi_):
                        continue
                    hb = f"h{lo_}_{hi_}"
                    _acc_add(tot, f"tile_all_{hb}", (ok & v).sum(), v.sum())
                    _class_add(tot, f"all_{hb}", pw, w, v)
                    _acc_add(tot, f"retr_frac_real_{hb}", real_sel.sum(), selv_2d.sum())
                    _acc_add(tot, f"retr_joint_cov_{hb}", jc_all[has_seen].sum(), has_seen.sum())
                    _acc_add(tot, f"retr_joint_cov_real_{hb}", jc_real[has_seen].sum(), has_seen.sum())
                    _acc_add(tot, f"set_hit_rate_{hb}", hit_sum, hit_n)
                    _acc_add(tot, f"chance_hit_rate_{hb}", chance_sum, hit_n)
                    _acc_add(tot, f"imgmse_{hb}", mse.sum(), R)
                    _acc_add(tot, f"cos_zhat_z_{hb}", cos.sum(), R)

    out: dict[str, Any] = {"metrics": _finish(tot)}
    for lo_, hi_ in HBINS:
        hb = f"h{lo_}_{hi_}"
        out["metrics"][f"bal_all_{hb}"] = _bal_from(out["metrics"], hb)

    if collect_anatomy:
        anat_sum = {}
        for hb, d_a in anat.items():
            qtf = float(np.mean(d_a["q_tf_norm"])) if d_a["q_tf_norm"] else float("nan")
            qfr = float(np.mean(d_a["q_fr_norm"])) if d_a["q_fr_norm"] else float("nan")
            anat_sum[hb] = {
                "q_tf_norm": qtf,
                "q_fr_norm": qfr,
                "q_norm_drop_pct": (100.0 * (qfr - qtf) / qtf) if (qtf and math.isfinite(qtf)) else float("nan"),
                "k_real_norm": float(np.mean(d_a["k_real_norm"])) if d_a["k_real_norm"] else float("nan"),
                "k_imag_norm": float(np.mean(d_a["k_imag_norm"])) if d_a["k_imag_norm"] else float("nan"),
                "mean_per_step_logit_gap_imag_minus_real": float(np.mean(d_a["logit_gap_imag_minus_real"])) if d_a["logit_gap_imag_minus_real"] else float("nan"),
                "burst_median_gap_frames": float(np.median(d_a["burst_med_gap"])) if d_a["burst_med_gap"] else float("nan"),
                "burst_pct_med_gap_le_3": float(np.mean(d_a["burst_le3"])) * 100.0 if d_a["burst_le3"] else float("nan"),
                "burst_mean_unique_clusters_gap10": float(np.mean(d_a["burst_clusters"])) if d_a["burst_clusters"] else float("nan"),
            }
        if ms_acc["q_fr_n"] > 0 and ms_acc["k_real_n"] > 0 and ms_acc["k_imag_n"] > 0:
            q_m = ms_acc["q_fr_sum"] / ms_acc["q_fr_n"]
            kr_m = ms_acc["k_real_sum"] / ms_acc["k_real_n"]
            ki_m = ms_acc["k_imag_sum"] / ms_acc["k_imag_n"]
            anat_sum["h51_100_global_mean_shift_logit_bias"] = float(np.dot(ki_m - kr_m, q_m) / math.sqrt(pred.dq))
        out["anatomy"] = anat_sum
    return out


def _pool_seeds(per_seed: dict[str, dict]) -> dict[str, Any]:
    """Pool mean and sample std (ddof=1) across seeds for every metric key."""
    seeds = sorted(per_seed)
    keys = [k for k in per_seed[seeds[0]]["metrics"] if not k.endswith("_n")]
    mean_d, std_d = {}, {}
    for k in keys:
        vals = np.array([per_seed[s]["metrics"][k] for s in seeds], dtype=np.float64)
        mean_d[k] = float(np.nanmean(vals))
        std_d[k] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else float("nan")
    return {"seeds": seeds, "mean": mean_d, "std_ddof1": std_d, "per_seed": {s: per_seed[s]["metrics"] for s in seeds}}


def evaluate_pass_mark(val_summary: dict[str, dict], seeds: list[str] | None = None) -> dict[str, Any]:
    """Apply the locked pass mark (PASS_MARK_RULE, module docstring) strictly on VERDICT h51-100, paired by seed.

    val_summary[name] = _pool_seeds(...) output (needs "per_seed"); seeds = seed labels (default: Bh_real's seeds).
    Returns {"rule", "seeds", "rule_applicable", "stronger_e_div_real_per_seed", "methods": {name: {...}}, "winner"}.
    """
    bal_k, hit_k = f"bal_all_{PASS_HB}", f"set_hit_rate_{PASS_HB}"
    seeds = [str(s) for s in (seeds if seeds is not None else val_summary["Bh_real"]["seeds"])]
    applicable = len(seeds) == 3

    def per(name: str, key: str) -> np.ndarray:
        return np.array([val_summary[name]["per_seed"][s][key] for s in seeds], dtype=np.float64)

    bh_bal, bh_hit = per("Bh_real", bal_k), per("Bh_real", hit_k)
    ed = {c: per(c, bal_k) for c in ("E_div_real_E", "E_div_real_Bh")}
    # (c) per-seed maximum of the two controls (strict reading, user 1 Jan 2027)
    ctrl = np.maximum(ed["E_div_real_E"], ed["E_div_real_Bh"])
    stronger = {s: ("E_div_real_E" if e >= b else "E_div_real_Bh")
                for s, e, b in zip(seeds, ed["E_div_real_E"], ed["E_div_real_Bh"])}

    methods = {}
    for name in val_summary:
        if name in ("Bh_normal", "Bh_real", "E_div_real_E", "E_div_real_Bh"):
            continue
        x_bal, x_hit = per(name, bal_k), per(name, hit_k)
        gain = x_bal - bh_bal
        sd = float(np.std(gain, ddof=1)) if len(gain) > 1 else float("nan")
        a_all = bool((gain > 0).all())
        a_sig = bool(len(gain) > 1 and gain.mean() > 2.0 * sd)
        a_min = bool(gain.mean() * 100.0 >= PASS_MIN_MEAN_GAIN_PP - 1e-9)   # 1e-9 pp: float-representation slack only
        b = bool((x_hit > bh_hit).all())
        c = bool((x_bal > ctrl).all())
        methods[name] = {
            "per_seed_bal_gain_vs_bh_real_pp": (gain * 100.0).tolist(),
            "mean_bal_gain_vs_bh_real_pp": float(gain.mean() * 100.0),
            "sd_bal_gain_ddof1_pp": sd * 100.0,
            "per_seed_hit_gain_vs_bh_real_pp": ((x_hit - bh_hit) * 100.0).tolist(),
            "per_seed_bal_gain_vs_per_seed_max_e_div_real_pp": ((x_bal - ctrl) * 100.0).tolist(),
            "a_bal_beats_bh_real_all_seeds": a_all,
            "a_mean_gain_gt_2sd": a_sig,
            "a_mean_gain_ge_0p5pp": a_min,
            "b_hit_beats_bh_real_all_seeds": b,
            "c_bal_beats_per_seed_max_e_div_real_all_seeds": c,
            "PASS": bool(applicable and a_all and a_sig and a_min and b and c),
        }
    passing = [n for n, v in methods.items() if v["PASS"]]
    winner = max(passing, key=lambda n: methods[n]["mean_bal_gain_vs_bh_real_pp"]) if passing else None
    return {
        "rule": PASS_MARK_RULE,
        "seeds": seeds,
        "rule_applicable": applicable,
        "stronger_e_div_real_per_seed": stronger,
        "methods": methods,
        "winner": winner,
    }


def format_pass_table(res: dict[str, Any]) -> str:
    """Render one clean markdown table with anatomy + validation pass/fail + test reported alongside."""
    lines = [
        "# Item 1 Zero-Training Pass Results (Official T0S = 500–900, Bh s0–s2 + E Controls)",
        "",
        f"Seeds: `{res['seeds']}` | Disjoint Val split (`{res.get('val_split_path', 'inline')}`, sha256 `{str(res.get('val_split_sha256', ''))[:12]}`): "
        f"**TUNE = `{res['n_tune']}`** (hyperparameter choice ONLY), **VERDICT = `{res['n_verdict']}`** (pass/fail verdict & baselines ONLY) | "
        f"Test episodes: `{res['n_test']}` (reported alongside, NEVER used to choose). Judge: `{res['judge']['path']}` ({res['judge']['steps']} steps).",
        "",
    ]
    s0 = res.get("stage0")
    if s0:
        lines += [
            f"**Stage 0 gate:** {'PASSED' if s0['passed'] else 'FAILED'} — Bh-real TEST s0 h1–100 raw {s0['got_pp']['tile_all_h1_100']:.3f} % "
            f"(ref {s0['ref_pp']['tile_all_h1_100']:.3f}), balanced {s0['got_pp']['bal_all_h1_100']:.3f} % (ref {s0['ref_pp']['bal_all_h1_100']:.3f}), "
            f"tolerance ±{s0['tol_pp']} pp.",
            "",
        ]
    elif res.get("stage0_skipped"):
        lines += ["**Stage 0 gate: SKIPPED (--skip_stage0, debug/smoke only).**", ""]
    lines += [f"E-div-real generator seeds: `{json.dumps(res.get('e_div_real_gen_seeds', {}))}`.", ""]
    if "anatomy_val" in res and res["anatomy_val"]:
        lines += [
            "## (a) VERDICT-Split Anatomy Re-Measure (`Bh` normal, averaged over seeds)",
            "",
            "| Horizon | `||q(z_real)||` | `||q(z_hat)||` | Query norm drop (%) | `||k_real||` / `||k_imag||` | Per-step imag−real logit gap | Burst med gap (frames) | `% med gap ≤ 3` | Unique clusters (gap≥10) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for lo_, hi_ in HBINS:
            hb = f"h{lo_}_{hi_}"
            a = res["anatomy_val"][hb]
            lines.append(
                f"| {hb} | {a['q_tf_norm']:.2f} | {a['q_fr_norm']:.2f} | {a['q_norm_drop_pct']:+.1f}% | "
                f"{a['k_real_norm']:.2f} / {a['k_imag_norm']:.2f} | {a['mean_per_step_logit_gap_imag_minus_real']:+.3f} | "
                f"{a['burst_median_gap_frames']:.1f} | {a['burst_pct_med_gap_le_3']:.1f}% | {a['burst_mean_unique_clusters_gap10']:.2f} |"
            )
        gb = res["anatomy_val"].get("h51_100_global_mean_shift_logit_bias")
        if gb is not None:
            lines.append(f"\nGlobal `h 51–100` mean-shift logit bias `(E[k_imag] − E[k_real]) · E[q_fr] / √dq = {gb:+.3f}`.")
        lines.append("")

    vd = res["verdicts"]
    lines += [
        "## Pass/Fail Table (locked pass mark on **VERDICT `h 51–100`**, paired by seed)",
        "",
        f"Rule: {vd['rule']}",
        "",
        f"Stronger E-div-real control per seed (used for c): `{json.dumps(vd['stronger_e_div_real_per_seed'])}`. Rule applicable (exactly 3 seeds): `{vd['rule_applicable']}`. "
        f"**Winner: `{vd['winner'] or 'none'}`**.",
        "",
        "| Method | Selected Params (TUNE) | Val `h51–100` Hit / Chance (%) | Val `h51–100` Joint Cov (%) | Val `h51–100` Raw / Bal (%) | Bal gain vs Bh_real per seed (pp) | mean ± SD (pp) | **VAL VERDICT** | Test `h51–100` Hit / Chance (%) | Test `h51–100` Raw / Bal (%) | Test `h1–100` Raw / Bal (%) |",
        "|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    val_s = res["val"]
    test_s = res["test"]
    order = [
        "Bh_normal", "Bh_real", "E_div_real_E", "E_div_real_Bh",
        "NormBank_DivMMR_normal", "NormBank_DivMMR_real",
        "Prefix_TTT_normal", "Prefix_TTT_real",
        "Tape_Bayes",
    ]
    for name in order:
        if name not in val_s:
            continue
        vm = val_s[name]["mean"]
        tm = test_s[name]["mean"]
        p_str = json.dumps(res["selected_params"][name]) if name in res["selected_params"] else "—"
        if name in vd["methods"]:
            v = vd["methods"][name]
            gains = ", ".join(f"{g:+.2f}" for g in v["per_seed_bal_gain_vs_bh_real_pp"])
            ms = f"{v['mean_bal_gain_vs_bh_real_pp']:+.2f} ± {v['sd_bal_gain_ddof1_pp']:.2f}"
            v_str = ("**PASS**" + (" (winner)" if name == vd["winner"] else "")) if v["PASS"] else (
                f"FAIL (a all:{'✓' if v['a_bal_beats_bh_real_all_seeds'] else '✗'}, "
                f"a 2SD:{'✓' if v['a_mean_gain_gt_2sd'] else '✗'}, "
                f"a ≥0.5pp:{'✓' if v['a_mean_gain_ge_0p5pp'] else '✗'}, "
                f"b hit:{'✓' if v['b_hit_beats_bh_real_all_seeds'] else '✗'}, "
                f"c Ediv:{'✓' if v['c_bal_beats_per_seed_max_e_div_real_all_seeds'] else '✗'})"
            )
        else:
            gains, ms, v_str = "—", "—", "baseline / control"
        lines.append(
            f"| {name} | `{p_str}` | "
            f"{vm['set_hit_rate_h51_100']*100:.1f} / {vm['chance_hit_rate_h51_100']*100:.1f} | "
            f"{vm['retr_joint_cov_h51_100']*100:.1f} | "
            f"{vm['tile_all_h51_100']*100:.2f} / {vm['bal_all_h51_100']*100:.2f} | "
            f"{gains} | {ms} | {v_str} | "
            f"{tm['set_hit_rate_h51_100']*100:.1f} / {tm['chance_hit_rate_h51_100']*100:.1f} | "
            f"{tm['tile_all_h51_100']*100:.2f} / {tm['bal_all_h51_100']*100:.2f} | "
            f"{tm['tile_all_h1_100']*100:.2f} / {tm['bal_all_h1_100']*100:.2f} |"
        )

    lines += [
        "",
        "## Per-Horizon Breakdown (Test Split, Selected Hyperparameters)",
        "",
        "| Method | `h1–10` Hit / Bal (%) | `h11–25` Hit / Bal (%) | `h26–50` Hit / Bal (%) | `h51–100` Hit / Bal (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in order:
        if name not in test_s:
            continue
        tm = test_s[name]["mean"]
        cells = [
            f"{tm[f'set_hit_rate_{hb}']*100:.1f} / {tm[f'bal_all_{hb}']*100:.2f}"
            for hb in ("h1_10", "h11_25", "h26_50", "h51_100")
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ resumable per-part cache
_SHA_CACHE: dict[tuple, str] = {}

# Every module whose code can change item1 results (item1 itself + everything it imports that computes them)
RESULT_MODULES = (
    "pilot_mm.item1_eval", "pilot.models", "pilot.latent_match", "pilot.env", "pilot_mm.models", "pilot_mm.evaluate",
    "pilot_mm.judge", "pilot_mm.data", "pilot_mm.dataset", "pilot_mm.oracle", "pilot_mm.val_split", "pilot_mm.geom",
    "pilot_mm.raycast",
)


def code_fingerprint() -> dict[str, str]:
    """SHA-256 of the source file of every module in RESULT_MODULES (keyed by module name)."""
    import importlib
    return {m: _sha256_file(os.path.abspath(importlib.import_module(m).__file__)) for m in RESULT_MODULES}


def env_fingerprint(dev: torch.device) -> dict[str, str]:
    return {
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
    }


def _sha256_file(path: str) -> str:
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def _names_sha(names: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(names)).encode()).hexdigest()


class PartCache:
    """One JSON per finished (split, label, seed, config) evaluation in <out_dir>/parts/, written atomically.

    A part is reused only if its stored signature equals the requested one (SHA-256 of item1_eval.py and of every
    module in RESULT_MODULES, checkpoint path + SHA-256, judge path + SHA-256, episode list, method, params, generator
    seed, anatomy flag, device type, GPU name, torch/CUDA version, batch size, T0S, horizon); any change -> recompute.
    """

    def __init__(self, root: str, common: dict[str, Any]):
        self.root = root
        self.common = common
        os.makedirs(root, exist_ok=True)

    def run(self, fields: dict[str, Any], fn) -> dict[str, Any]:
        sig = {**self.common, **fields}
        h = hashlib.sha256(json.dumps(sig, sort_keys=True, default=str).encode()).hexdigest()[:16]
        path = os.path.join(self.root, f"{fields['split']}__{fields['label']}__s{fields['seed']}__{h}.json")
        if os.path.exists(path):
            try:
                d = json.load(open(path))
                if d.get("signature") == json.loads(json.dumps(sig, sort_keys=True, default=str)):
                    print(f"[resume] skip {os.path.basename(path)}", flush=True)
                    return d["result"]
            except (json.JSONDecodeError, KeyError):
                pass
        t = time.time()
        res = fn()
        with open(path + ".tmp", "w") as f:
            json.dump({"signature": sig, "minutes": (time.time() - t) / 60.0,
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S %z"), "result": res}, f, default=str)
        os.replace(path + ".tmp", path)
        print(f"[part] done {os.path.basename(path)} ({(time.time() - t) / 60:.1f} min)", flush=True)
        return res


class _Split:
    def __init__(self, name: str, names: list[str], data_split: str, data_root: str):
        self.name, self.names = name, list(names)
        self.sha = _names_sha(self.names)
        self.data = ds.TrajData(self.names, data_split, root=data_root, with_oracle=False)
        self.lab = ds.load_labels(self.names, data_split, root=data_root, keys=("vis", "layout", "targets_pos", "targets_vec"))
        self.idx = list(range(len(self.names)))


def _eval_seeds(
    cache: PartCache, sp: _Split, label: str, models: dict[str, tuple[MMWorldModel, str]], judge: Judge,
    dev: torch.device, method: str, real_only: bool, params: dict[str, Any], bs_traj: int, collect_anatomy: bool = False,
) -> dict[str, dict]:
    """Evaluate one method/config for every seed, each seed cached as its own part."""
    out = {}
    for s, (m, ck_path) in models.items():
        gs = e_div_gen_seed(s) if method == "e_div_real" else 0
        fields = {
            "split": sp.name, "names_sha256": sp.sha, "n_episodes": len(sp.names), "label": label, "method": method,
            "real_only": bool(real_only), "params": params, "seed": str(s), "ckpt": ck_path,
            "ckpt_sha256": _sha256_file(ck_path), "gen_seed": gs,
            "collect_anatomy": bool(collect_anatomy),
        }
        out[s] = cache.run(fields, lambda m=m, gs=gs: evaluate_method(
            m, judge, sp.data, sp.lab, sp.idx, dev, method, real_only=real_only, params=params,
            bs_traj=bs_traj, gen_seed=gs, collect_anatomy=collect_anatomy))
    return out


def _tune_on_val(
    cache: PartCache, sp: _Split, label: str, models_bh: dict[str, tuple[MMWorldModel, str]], judge: Judge,
    dev: torch.device, method: str, real_only: bool, grid: list[dict[str, Any]], bs_traj: int,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Select best hyperparameters strictly on TUNE h51-100 FR balanced accuracy (seed mean; tie-break hit rate)."""
    best_cfg, best_pool, best_key = None, None, (-1e9, -1e9)
    log = []
    for cfg in grid:
        pool = _pool_seeds(_eval_seeds(cache, sp, label, models_bh, judge, dev, method, real_only, cfg, bs_traj))
        key = (pool["mean"]["bal_all_h51_100"], pool["mean"]["set_hit_rate_h51_100"])
        log.append({"params": cfg, "tune_h51_100_bal": key[0], "tune_h51_100_hit": key[1]})
        if key > best_key:
            best_key, best_cfg, best_pool = key, cfg, pool
    return best_cfg, best_pool, log


def stage0_check(metrics: dict[str, float]) -> dict[str, Any]:
    """Compare Bh-real TEST s0 h1-100 raw / balanced accuracy with the official pilot number (±STAGE0_TOL_PP)."""
    got = {"tile_all_h1_100": metrics["tile_all_h1_100"], "bal_all_h1_100": _bal_from(metrics, "h1_100")}
    diff = {k: (got[k] - STAGE0_REF[k]) * 100.0 for k in STAGE0_REF}
    return {
        "ref_pp": {k: v * 100.0 for k, v in STAGE0_REF.items()},
        "got_pp": {k: v * 100.0 for k, v in got.items()},
        "diff_pp": diff,
        "tol_pp": STAGE0_TOL_PP,
        "passed": bool(all(abs(d) <= STAGE0_TOL_PP for d in diff.values())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--runs_root", default="runs_mm")
    ap.add_argument("--data_root", default=ds.ROOT)
    ap.add_argument("--judge", required=True, help="judge checkpoint; must be the plateau judge runs_mm/judge_plateau/judge.pt")
    ap.add_argument("--allow_nonplateau_judge", action="store_true",
                    help="allow a judge outside a judge_plateau/ directory (otherwise an error)")
    ap.add_argument("--val_split_json", default=DEFAULT_SPLIT_PATH,
                    help="frozen disjoint TUNE (100) / VERDICT (400) split JSON (auto-created if absent)")
    ap.add_argument("--n_tune", type=int, default=None, help="debug/smoke only: cap TUNE trajectories")
    ap.add_argument("--n_verdict", type=int, default=None, help="debug/smoke only: cap VERDICT trajectories")
    ap.add_argument("--n_test", type=int, default=None, help="default None = all 1000 eval trajs")
    ap.add_argument("--bs_traj", type=int, default=8)
    ap.add_argument("--fast_grid", action="store_true", help="1-point grid for CPU smoke tests only")
    ap.add_argument("--stage0_only", action="store_true", help="run only the Stage 0 gate, then exit")
    ap.add_argument("--skip_stage0", action="store_true", help="debug/smoke only: skip the Stage 0 gate")
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--out_dir", default="results/mm_item1")
    args = ap.parse_args()
    assert not (args.stage0_only and args.skip_stage0)

    t_start = time.time()
    dev = torch.device(args.dev)
    if dev.type == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))

    grids = FAST_GRIDS if args.fast_grid else DEFAULT_GRIDS
    man_path = os.path.join(args.data_root, "manifest.json")
    man = ds.load_manifest(man_path)
    split = make_or_load_val_split(man_path, args.val_split_json, n_tune=100, seed=42)
    tune_names = split["tune"][:args.n_tune] if args.n_tune else split["tune"]
    verdict_names = split["verdict"][:args.n_verdict] if args.n_verdict else split["verdict"]
    assert not (set(tune_names) & set(verdict_names)), "TUNE and VERDICT must be strictly disjoint!"
    test_names = man["eval"][:args.n_test] if args.n_test else man["eval"]

    jpath = os.path.abspath(args.judge)
    judge, jinfo = _load_judge(jpath, dev, man["sha256"])
    if os.path.basename(os.path.dirname(jpath)) != "judge_plateau":
        if not args.allow_nonplateau_judge:
            sys.exit(f"ERROR: --judge {jpath} is not the plateau judge (.../judge_plateau/judge.pt). "
                     "Pass --allow_nonplateau_judge to use it anyway.")
        print(f"WARNING: --judge {jpath} is not the plateau judge; allowed by --allow_nonplateau_judge", flush=True)
    jinfo["nonplateau_allowed"] = bool(args.allow_nonplateau_judge)
    jinfo["sha256"] = _sha256_file(jpath)

    os.makedirs(args.out_dir, exist_ok=True)
    cache = PartCache(os.path.join(args.out_dir, "parts"), {
        "cache_version": CACHE_VERSION,
        "code_sha256": code_fingerprint(),
        "env": env_fingerprint(dev),
        "judge": jpath, "judge_sha256": jinfo["sha256"],
        "manifest_sha256": man["sha256"], "dev": dev.type, "bs_traj": args.bs_traj,
        "t0s": list(T0S), "horizon": HORIZON,
    })

    def load_runs(variant: str, seeds) -> dict[str, tuple[MMWorldModel, str]]:
        out = {}
        for s in seeds:
            rd = os.path.abspath(os.path.join(args.runs_root, f"mm_{variant}_s{s}"))
            out[str(s)] = (_load_model(rd, dev, man["sha256"])[0], os.path.join(rd, "ckpt_final.pt"))
        return out

    test_sp = _Split("test", test_names, "eval", args.data_root)

    # 0. Stage 0 gate: Bh-real on full TEST, seed 0, must reproduce the official pilot number
    stage0 = None
    if not args.skip_stage0:
        assert args.n_test is None, "Stage 0 needs the full TEST split (drop --n_test, or pass --skip_stage0 for smoke)"
        bh0 = load_runs("Bh", [0])
        r0 = _eval_seeds(cache, test_sp, "Bh_real", bh0, judge, dev, "baseline", True, {}, args.bs_traj)["0"]
        stage0 = stage0_check(r0["metrics"])
        stage0["ckpt"] = bh0["0"][1]
        stage0["judge"] = jinfo
        with open(os.path.join(args.out_dir, "stage0_gate.json"), "w") as f:
            json.dump(stage0, f, indent=2)
        print(f"STAGE0 {'PASSED' if stage0['passed'] else 'FAILED'}: {json.dumps(stage0['got_pp'])} vs ref "
              f"{json.dumps(stage0['ref_pp'])} (diff pp {json.dumps(stage0['diff_pp'])}, tol {STAGE0_TOL_PP})", flush=True)
        if not stage0["passed"]:
            print("STAGE0 FAILED: stopping before any tuning.", flush=True)
            sys.exit(3)
        del bh0
        if args.stage0_only:
            return

    tune_sp = _Split("tune", tune_names, "val", args.data_root)
    verdict_sp = _Split("verdict", verdict_names, "val", args.data_root)

    models_bh = load_runs("Bh", args.seeds)
    models_e = load_runs("E", args.seeds)
    seeds = [str(s) for s in args.seeds]

    val_res, test_res, sel_params, tune_logs = {}, {}, {}, {}
    ev = lambda sp, label, md, meth, ro, cfg, anat=False: _eval_seeds(cache, sp, label, md, judge, dev, meth, ro, cfg, args.bs_traj, anat)

    # 1. Baselines + controls + (a) anatomy — ALL strictly on VERDICT (400 trajs, zero overlap with TUNE)
    bh_norm_val_raw = ev(verdict_sp, "Bh_normal", models_bh, "baseline", False, {}, True)
    val_res["Bh_normal"] = _pool_seeds(bh_norm_val_raw)
    anat_avg = {}
    for lo_, hi_ in HBINS:
        hb = f"h{lo_}_{hi_}"
        keys_a = list(bh_norm_val_raw[seeds[0]]["anatomy"][hb].keys())
        anat_avg[hb] = {
            ka: float(np.nanmean([bh_norm_val_raw[s]["anatomy"][hb][ka] for s in bh_norm_val_raw]))
            for ka in keys_a
        }
    anat_avg["h51_100_global_mean_shift_logit_bias"] = float(
        np.nanmean([bh_norm_val_raw[s]["anatomy"].get("h51_100_global_mean_shift_logit_bias", float("nan")) for s in bh_norm_val_raw])
    )
    val_res["Bh_real"] = _pool_seeds(ev(verdict_sp, "Bh_real", models_bh, "baseline", True, {}))
    val_res["E_div_real_E"] = _pool_seeds(ev(verdict_sp, "E_div_real_E", models_e, "e_div_real", True, {}))
    val_res["E_div_real_Bh"] = _pool_seeds(ev(verdict_sp, "E_div_real_Bh", models_bh, "e_div_real", True, {}))

    # 2. Tune (b) NormBank + Div-MMR on TUNE (100) ONLY, then score winning config on disjoint VERDICT (400) ONLY
    for lbl, ro in (("NormBank_DivMMR_normal", False), ("NormBank_DivMMR_real", True)):
        tau_grid = [{"tau": t, "delta_min": 0, "lambda_div": 0.0} for t in grids["normbank_tau"]]
        best_tau_cfg, _, tlog1 = _tune_on_val(cache, tune_sp, lbl, models_bh, judge, dev, "normbank_div_mmr", ro, tau_grid, args.bs_traj)
        mmr_grid = [{"tau": best_tau_cfg["tau"], **g} for g in grids["div_mmr"]]
        best_cfg, _, tlog2 = _tune_on_val(cache, tune_sp, lbl, models_bh, judge, dev, "normbank_div_mmr", ro, mmr_grid, args.bs_traj)
        val_res[lbl] = _pool_seeds(ev(verdict_sp, lbl, models_bh, "normbank_div_mmr", ro, best_cfg))
        sel_params[lbl], tune_logs[lbl] = best_cfg, tlog1 + tlog2

    # 3. Tune (d) Prefix-TTT on TUNE (100) ONLY, then score winning config on disjoint VERDICT (400) ONLY
    for lbl, ro in (("Prefix_TTT_normal", False), ("Prefix_TTT_real", True)):
        best_cfg, _, tlog = _tune_on_val(cache, tune_sp, lbl, models_bh, judge, dev, "prefix_ttt", ro, grids["prefix_ttt"], args.bs_traj)
        val_res[lbl] = _pool_seeds(ev(verdict_sp, lbl, models_bh, "prefix_ttt", ro, best_cfg))
        sel_params[lbl], tune_logs[lbl] = best_cfg, tlog

    # 4. Tune (e) Tape-Bayes on TUNE (100) ONLY, then score winning config on disjoint VERDICT (400) ONLY
    best_cfg, _, tlog = _tune_on_val(cache, tune_sp, "Tape_Bayes", models_bh, judge, dev, "tape_bayes", True, grids["tape_bayes"], args.bs_traj)
    val_res["Tape_Bayes"] = _pool_seeds(ev(verdict_sp, "Tape_Bayes", models_bh, "tape_bayes", True, best_cfg))
    sel_params["Tape_Bayes"], tune_logs["Tape_Bayes"] = best_cfg, tlog

    # 5. Locked pass mark strictly on VERDICT (400) — NEVER uses TUNE or TEST
    verdicts = evaluate_pass_mark(val_res, seeds)

    # 6. Evaluate winning TUNE configs ONCE on TEST (1,000) — reporting alongside ONLY
    test_specs = [
        ("Bh_normal", models_bh, "baseline", False, {}),
        ("Bh_real", models_bh, "baseline", True, {}),
        ("E_div_real_E", models_e, "e_div_real", True, {}),
        ("E_div_real_Bh", models_bh, "e_div_real", True, {}),
        ("NormBank_DivMMR_normal", models_bh, "normbank_div_mmr", False, sel_params["NormBank_DivMMR_normal"]),
        ("NormBank_DivMMR_real", models_bh, "normbank_div_mmr", True, sel_params["NormBank_DivMMR_real"]),
        ("Prefix_TTT_normal", models_bh, "prefix_ttt", False, sel_params["Prefix_TTT_normal"]),
        ("Prefix_TTT_real", models_bh, "prefix_ttt", True, sel_params["Prefix_TTT_real"]),
        ("Tape_Bayes", models_bh, "tape_bayes", True, sel_params["Tape_Bayes"]),
    ]
    for lbl, md, meth, ro, cfg in test_specs:
        test_res[lbl] = _pool_seeds(ev(test_sp, lbl, md, meth, ro, cfg))

    out = {
        "seeds": args.seeds,
        "judge": jinfo,
        "stage0": stage0,
        "stage0_skipped": bool(args.skip_stage0),
        "t0s": list(T0S),
        "horizon": HORIZON,
        "e_div_real_gen_seeds": {s: e_div_gen_seed(s) for s in seeds},
        "pass_mark_rule": PASS_MARK_RULE,
        "val_split_path": args.val_split_json,
        "val_split_sha256": split["split_sha256"],
        "n_tune": len(tune_names),
        "n_verdict": len(verdict_names),
        "n_test": len(test_names),
        "bh_verdict_bal_h1_100_sd_ddof1": val_res["Bh_normal"]["std_ddof1"]["bal_all_h1_100"],
        "bh_real_verdict_bal_h1_100_sd_ddof1": val_res["Bh_real"]["std_ddof1"]["bal_all_h1_100"],
        "anatomy_val": anat_avg,
        "selected_params": sel_params,
        "tune_logs": tune_logs,
        "val": val_res,
        "verdicts": verdicts,
        "winner": verdicts["winner"],
        "test": test_res,
        "minutes_this_invocation": (time.time() - t_start) / 60.0,
    }
    jout = os.path.join(args.out_dir, "mm_item1_results.json")
    mout = os.path.join(args.out_dir, "mm_item1_pass_table.md")
    with open(jout + ".tmp", "w") as f:
        json.dump(out, f, indent=2)
    os.replace(jout + ".tmp", jout)
    md = format_pass_table(out)
    with open(mout, "w") as f:
        f.write(md)
    print(md)
    print(f"ITEM1_EVAL_DONE -> {jout}, {mout} ({out['minutes_this_invocation']:.1f} min this invocation)")


if __name__ == "__main__":
    main()
