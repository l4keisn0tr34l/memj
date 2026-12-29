"""Stage 1 uncertainty evaluation: categories, smoothing, calibration, BALD, risk-coverage.

Part of the Stage 1 Scoring-Code Freeze (`q1/eval_uncertainty.py`).

Import-order invariant: imports `pilot_mm.models` BEFORE `pilot.models`.

Fixed specification (Spec v2 Section 4):
  - Starts:
      Primary:   T0S_Q1    = (32, 75, 150, 500, 800), horizon = 100
      Secondary: T0S_PILOT = (500, 600, 700, 800, 900), horizon = 100
  - Horizon bands: ((1, 10), (11, 25), (26, 50), (51, 100), (1, 100))
  - Tile categories (via `pilot_mm.oracle.seen_age_freerun`):
      - `all_visible`: all visible tiles (`vis[s] == True`)
      - `in_window`:   visible & 1 <= age <= 16
      - `long_term` (for `A`, `C`) / `long_term_all` + `long_term_c0`, `long_term_cmid`, `long_term_c1`
        (for pickers `E`, `Geom`, `D`, `Bh`, split by coverage share c of real fetched memories `j < t0`)
      - `never_seen`:  visible & age == -2
  - Pooling: primary pooled over the 5 starts (exact micro-pooled counts), secondary per start.
    Any cell with `< 1,000` tile instances is flagged `under_1000: true`.
  - Probabilities & majority vote (N = 16, natural log `nats`):
      - p_vote  = (k + 0.5) / 17  (primary for Brier, LL, 10-bin ECE)
      - p_judge = mean_n sigmoid(l_n) (secondary for Brier, LL, 10-bin ECE)
      - Majority vote: wall if k > 8, free if k < 8, tie k == 8 broken by mean_n(l_n) > 0
      - Vote entropy: H_2(k / 16) with 0 * ln(0) = 0 (unsmoothed raw vote fraction)
      - BALD disagreement: max(0, H_2(p_judge) - mean_n H_2(q_n))
      - Confidently-wrong: >= 15/16 futures wrong (unconditional primary; conditional secondary)
      - Risk-coverage: primary ranked by BALD, secondary ranked by vote_entropy; raw error primary,
        balanced error secondary, with exact proportional tie-splitting and exact integral AURC.
  - Three references: `true_layout`, `judge_real`, `judge_correct`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Sequence

import numpy as np
import torch

# Import pilot_mm.models FIRST so PILOT_N_AGE=25 is bound before pilot.models is imported.
import pilot_mm.models  # noqa: F401
from pilot_mm.data import ROOT, unpack_vis
from pilot_mm.judge import Judge, frame_targets
from pilot_mm.oracle import seen_age_freerun

from . import dataset as qds
from .edm import DEFAULT_N_STEPS
from .model import Q1_MODES, Q1_VARIANTS, Q1WorldModel
from .sample import MAX_CONCURRENT_FUTURES, N_FUTURES_DEFAULT, encode_real_per_traj, imagine_step_stream

T0S_Q1 = (32, 75, 150, 500, 800)
T0S_PILOT = (500, 600, 700, 800, 900)
HORIZON = 100
DISJOINT_HBINS = ((1, 10), (11, 25), (26, 50), (51, 100))
HBINS = DISJOINT_HBINS + ((1, 100),)
REFERENCES = ("true_layout", "judge_real", "judge_correct")
N_CAL_BINS = 10
BALD_RC_BINS = 2048
RISK_COVERAGE_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DEFAULT_JUDGE_CKPT = "/home/aarnav/attjep/runs_mm/judge_plateau/judge.pt"

CATS_NO_PICKS = ("all_visible", "in_window", "long_term", "never_seen")
CATS_WITH_PICKS = ("all_visible", "in_window", "long_term_all", "long_term_c0", "long_term_cmid", "long_term_c1", "never_seen")


def hbin_name(lo: int, hi: int) -> str:
    return f"h{lo}_{hi}"


def binary_entropy_nats(p: torch.Tensor) -> torch.Tensor:
    """Binary entropy H_2(p) in natural-log nats with exact 0 * ln(0) = 0."""
    p = p.float().clamp(0.0, 1.0)
    p_safe = p.clamp(1e-30, 1.0)
    q_safe = (1.0 - p).clamp(1e-30, 1.0)
    t1 = torch.where(p > 0.0, -p * torch.log(p_safe), torch.zeros_like(p))
    t2 = torch.where(p < 1.0, -(1.0 - p) * torch.log(q_safe), torch.zeros_like(p))
    return t1 + t2


def summarize_future_logits(logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute all per-tile quantities from N future wall logits [..., N]."""
    l = logits.float()
    N = l.shape[-1]
    q = torch.sigmoid(l)
    k = (l > 0.0).sum(dim=-1)
    p_vote = (k.float() + 0.5) / float(N + 1)
    p_judge = q.mean(dim=-1)
    mean_logit = l.mean(dim=-1)
    half = N // 2
    if N % 2 == 0:
        yhat = (k > half) | ((k == half) & (mean_logit > 0.0))
    else:
        yhat = k > half
    vote_entropy = binary_entropy_nats(k.float() / float(N))
    bald = (binary_entropy_nats(p_judge) - binary_entropy_nats(q).mean(dim=-1)).clamp(min=0.0)
    return {
        "k": k,
        "p_vote": p_vote,
        "p_judge": p_judge,
        "yhat": yhat,
        "vote_entropy": vote_entropy,
        "bald": bald,
    }


def risk_coverage_from_groups(
    group_counts: np.ndarray,
    coverages: Sequence[float] = RISK_COVERAGE_GRID,
) -> dict:
    """Exact risk-coverage curve and exact integral AURC from ordered uncertainty groups.

    Args:
        group_counts: `[G, 4]` int64/float64 array of `(tp, tn, fp, fn)` ordered from lowest
            to highest uncertainty. Ties within a group are split proportionally (exact expectation
            over uniform random tie-breaking, completely order-independent).
        coverages: Target coverage levels in `(0, 1]`.

    Returns:
        dict with `coverages`, `raw_err`, `bal_err`, and `aurc` (exact integral of raw_err(c) dc).
    """
    counts = np.asarray(group_counts, dtype=np.float64)
    n_g = counts.sum(axis=1)
    nz = n_g > 0
    if not np.any(nz):
        nan_list = [float("nan")] * len(coverages)
        return {
            "coverages": [float(c) for c in coverages],
            "raw_err": nan_list,
            "bal_err": nan_list,
            "aurc": float("nan"),
        }
    counts = counts[nz]
    n_g = n_g[nz]
    N_tot = float(n_g.sum())
    cum_n = np.cumsum(n_g)
    cum_counts = np.cumsum(counts, axis=0)

    # Exact integral AURC = integral_0^1 raw_err(c) dc
    # On interval (m0, m1] where group g has error rate r_g = (fp_g + fn_g) / n_g:
    #   err(m) = E0 + r_g * (m - m0), so R(m) = r_g + (E0 - r_g * m0) / m
    #   integral_{m0}^{m1} R(m) dm / N_tot = (1/N_tot) * [r_g * (m1 - m0) + (E0 - r_g * m0) * ln(m1 / m0)]
    aurc = 0.0
    m0 = 0.0
    e0 = 0.0
    for idx in range(len(n_g)):
        ng = float(n_g[idx])
        eg = float(counts[idx, 2] + counts[idx, 3])
        rg = eg / ng
        m1 = m0 + ng
        if m0 == 0.0:
            aurc += rg * (m1 / N_tot)
        else:
            aurc += (rg * ng + (e0 - rg * m0) * math.log(m1 / m0)) / N_tot
        m0 = m1
        e0 += eg

    raw_errs: list[float] = []
    bal_errs: list[float] = []
    for c in coverages:
        M = float(c) * N_tot
        if M <= 0.0:
            raw_errs.append(float("nan"))
            bal_errs.append(float("nan"))
            continue
        pos = int(np.searchsorted(cum_n, M, side="left"))
        if pos >= len(n_g):
            pos = len(n_g) - 1
        prev_n = float(cum_n[pos - 1]) if pos > 0 else 0.0
        prev_c = cum_counts[pos - 1] if pos > 0 else np.zeros(4, dtype=np.float64)
        frac = min(1.0, max(0.0, (M - prev_n) / float(n_g[pos])))
        tot_c = prev_c + frac * counts[pos]
        tp, tn, fp, fn = float(tot_c[0]), float(tot_c[1]), float(tot_c[2]), float(tot_c[3])
        raw_errs.append((fp + fn) / M)
        n_pos = tp + fn
        n_neg = tn + fp
        if n_pos > 0.0 and n_neg > 0.0:
            bal_errs.append(1.0 - 0.5 * (tp / n_pos + tn / n_neg))
        else:
            bal_errs.append(float("nan"))

    return {
        "coverages": [float(c) for c in coverages],
        "raw_err": raw_errs,
        "bal_err": bal_errs,
        "aurc": float(aurc),
    }


def risk_coverage_exact(
    scores: np.ndarray,
    yhat: np.ndarray,
    y: np.ndarray,
    coverages: Sequence[float] = RISK_COVERAGE_GRID,
) -> dict:
    """Exact unbinned risk-coverage curve with proportional tie-splitting on arbitrary scores."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    yh = np.asarray(yhat, dtype=bool).reshape(-1)
    yt = np.asarray(y, dtype=bool).reshape(-1)
    if s.size == 0:
        return risk_coverage_from_groups(np.zeros((0, 4), dtype=np.int64), coverages)
    uniq, inv = np.unique(s, return_inverse=True)
    G = uniq.size
    counts = np.zeros((G, 4), dtype=np.int64)
    tp = yh & yt
    tn = (~yh) & (~yt)
    fp = yh & (~yt)
    fn = (~yh) & yt
    np.add.at(counts[:, 0], inv, tp.astype(np.int64))
    np.add.at(counts[:, 1], inv, tn.astype(np.int64))
    np.add.at(counts[:, 2], inv, fp.astype(np.int64))
    np.add.at(counts[:, 3], inv, fn.astype(np.int64))
    return risk_coverage_from_groups(counts, coverages)


def _bald_bin_indices(bald: np.ndarray, n_bins: int = BALD_RC_BINS) -> np.ndarray:
    """Map BALD values in [0, ln 2] to bins: 0 strictly for bald == 0.0, 1..n_bins-1 over (0, ln 2]."""
    max_val = math.log(2.0)
    scaled = np.ceil((bald / max_val) * (n_bins - 1)).astype(np.int64)
    idx = np.where(bald <= 0.0, 0, np.clip(scaled, 1, n_bins - 1))
    return idx


def _confusion_outcomes(yhat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Encode (tp=0, tn=1, fp=2, fn=3) per element."""
    # tp: yh=1, y=1 -> 0
    # tn: yh=0, y=0 -> 1
    # fp: yh=1, y=0 -> 2
    # fn: yh=0, y=1 -> 3
    out = np.empty(yhat.shape, dtype=np.int64)
    out[yhat & y] = 0
    out[(~yhat) & (~y)] = 1
    out[yhat & (~y)] = 2
    out[(~yhat) & y] = 3
    return out


class DeterministicCell:
    """Exact micro-pooled confusion-count accumulator for deterministic accuracy reporting."""

    def __init__(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

    def update(self, yhat: np.ndarray, y: np.ndarray):
        if yhat.size == 0:
            return
        self.tp += int(np.count_nonzero(yhat & y))
        self.tn += int(np.count_nonzero((~yhat) & (~y)))
        self.fp += int(np.count_nonzero(yhat & (~y)))
        self.fn += int(np.count_nonzero((~yhat) & y))

    def merge(self, other: DeterministicCell):
        self.tp += other.tp
        self.tn += other.tn
        self.fp += other.fp
        self.fn += other.fn

    def finalize(self) -> dict:
        n = self.tp + self.tn + self.fp + self.fn
        raw_acc = (self.tp + self.tn) / n if n > 0 else float("nan")
        n_pos = self.tp + self.fn
        n_neg = self.tn + self.fp
        bal_acc = (
            0.5 * (self.tp / n_pos + self.tn / n_neg)
            if (n_pos > 0 and n_neg > 0)
            else float("nan")
        )
        return {
            "n": int(n),
            "under_1000": bool(n < 1000),
            "tp": int(self.tp),
            "tn": int(self.tn),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "raw_acc": float(raw_acc),
            "bal_acc": float(bal_acc),
        }


class ProbabilisticCell:
    """Streaming exact micro-pooled accumulator for all Stage 1 probabilistic uncertainty metrics."""

    def __init__(self, n_futures: int = N_FUTURES_DEFAULT):
        self.n_futures = int(n_futures)
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0
        self.brier_vote_sum = 0.0
        self.brier_judge_sum = 0.0
        self.ll_vote_sum = 0.0
        self.ll_judge_sum = 0.0
        self.vote_entropy_sum = 0.0
        self.bald_sum = 0.0
        self.n_confident = 0
        self.n_confidently_wrong = 0

        self.cal_vote_n = np.zeros(N_CAL_BINS, dtype=np.int64)
        self.cal_vote_p = np.zeros(N_CAL_BINS, dtype=np.float64)
        self.cal_vote_y = np.zeros(N_CAL_BINS, dtype=np.float64)

        self.cal_judge_n = np.zeros(N_CAL_BINS, dtype=np.int64)
        self.cal_judge_p = np.zeros(N_CAL_BINS, dtype=np.float64)
        self.cal_judge_y = np.zeros(N_CAL_BINS, dtype=np.float64)

        self.rc_vote = np.zeros((self.n_futures // 2 + 1, 4), dtype=np.int64)
        self.rc_bald = np.zeros((BALD_RC_BINS, 4), dtype=np.int64)

    def update(
        self,
        k: np.ndarray,
        p_vote: np.ndarray,
        p_judge: np.ndarray,
        yhat: np.ndarray,
        vote_entropy: np.ndarray,
        bald: np.ndarray,
        y: np.ndarray,
    ):
        if y.size == 0:
            return
        k = np.asarray(k, dtype=np.int64).reshape(-1)
        pv = np.asarray(p_vote, dtype=np.float64).reshape(-1)
        pj = np.asarray(p_judge, dtype=np.float64).reshape(-1)
        yh = np.asarray(yhat, dtype=bool).reshape(-1)
        ve = np.asarray(vote_entropy, dtype=np.float64).reshape(-1)
        bd = np.asarray(bald, dtype=np.float64).reshape(-1)
        yt = np.asarray(y, dtype=bool).reshape(-1)
        yf = yt.astype(np.float64)

        self.tp += int(np.count_nonzero(yh & yt))
        self.tn += int(np.count_nonzero((~yh) & (~yt)))
        self.fp += int(np.count_nonzero(yh & (~yt)))
        self.fn += int(np.count_nonzero((~yh) & yt))

        self.brier_vote_sum += float(np.sum((pv - yf) ** 2))
        self.brier_judge_sum += float(np.sum((pj - yf) ** 2))
        self.ll_vote_sum += float(np.sum(yf * np.log(pv) + (1.0 - yf) * np.log(1.0 - pv)))
        pjc = np.clip(pj, 1e-7, 1.0 - 1e-7)
        self.ll_judge_sum += float(np.sum(yf * np.log(pjc) + (1.0 - yf) * np.log(1.0 - pjc)))
        self.vote_entropy_sum += float(np.sum(ve))
        self.bald_sum += float(np.sum(bd))

        # Confidently wrong: >= N - 1 futures agree (>= 15 of 16)
        conf_w = k >= (self.n_futures - 1)
        conf_f = k <= 1
        conf = conf_w | conf_f
        cwrong = (conf_w & (~yt)) | (conf_f & yt)
        self.n_confident += int(np.count_nonzero(conf))
        self.n_confidently_wrong += int(np.count_nonzero(cwrong))

        # 10 equal-width calibration bins over [0, 1] (right endpoint 1.0 in bin 9)
        bv = np.clip(np.floor(pv * N_CAL_BINS).astype(np.int64), 0, N_CAL_BINS - 1)
        self.cal_vote_n += np.bincount(bv, minlength=N_CAL_BINS)
        self.cal_vote_p += np.bincount(bv, weights=pv, minlength=N_CAL_BINS)
        self.cal_vote_y += np.bincount(bv, weights=yf, minlength=N_CAL_BINS)

        bj = np.clip(np.floor(pj * N_CAL_BINS).astype(np.int64), 0, N_CAL_BINS - 1)
        self.cal_judge_n += np.bincount(bj, minlength=N_CAL_BINS)
        self.cal_judge_p += np.bincount(bj, weights=pj, minlength=N_CAL_BINS)
        self.cal_judge_y += np.bincount(bj, weights=yf, minlength=N_CAL_BINS)

        # Streaming risk-coverage histograms
        outcomes = _confusion_outcomes(yh, yt)
        vote_lvl = np.minimum(k, self.n_futures - k)
        flat_v = vote_lvl * 4 + outcomes
        self.rc_vote += np.bincount(flat_v, minlength=self.rc_vote.size).reshape(-1, 4)

        bald_bin = _bald_bin_indices(bd, BALD_RC_BINS)
        flat_b = bald_bin * 4 + outcomes
        self.rc_bald += np.bincount(flat_b, minlength=self.rc_bald.size).reshape(-1, 4)

    def merge(self, other: ProbabilisticCell):
        assert self.n_futures == other.n_futures
        self.tp += other.tp
        self.tn += other.tn
        self.fp += other.fp
        self.fn += other.fn
        self.brier_vote_sum += other.brier_vote_sum
        self.brier_judge_sum += other.brier_judge_sum
        self.ll_vote_sum += other.ll_vote_sum
        self.ll_judge_sum += other.ll_judge_sum
        self.vote_entropy_sum += other.vote_entropy_sum
        self.bald_sum += other.bald_sum
        self.n_confident += other.n_confident
        self.n_confidently_wrong += other.n_confidently_wrong
        self.cal_vote_n += other.cal_vote_n
        self.cal_vote_p += other.cal_vote_p
        self.cal_vote_y += other.cal_vote_y
        self.cal_judge_n += other.cal_judge_n
        self.cal_judge_p += other.cal_judge_p
        self.cal_judge_y += other.cal_judge_y
        self.rc_vote += other.rc_vote
        self.rc_bald += other.rc_bald

    @staticmethod
    def _finish_calibration(cnt: np.ndarray, sum_p: np.ndarray, sum_y: np.ndarray, n_total: int) -> tuple[float, list[dict]]:
        table = []
        ece = 0.0
        for b in range(N_CAL_BINS):
            nb = int(cnt[b])
            if nb > 0:
                mp = float(sum_p[b] / nb)
                er = float(sum_y[b] / nb)
                ece += (nb / n_total) * abs(er - mp)
            else:
                mp = float("nan")
                er = float("nan")
            table.append({
                "bin": b,
                "lo": round(b / N_CAL_BINS, 2),
                "hi": round((b + 1) / N_CAL_BINS, 2),
                "count": nb,
                "mean_pred": mp,
                "empirical_wall_rate": er,
            })
        return (float(ece) if n_total > 0 else float("nan")), table

    def finalize(self) -> dict:
        n = self.tp + self.tn + self.fp + self.fn
        raw_acc = (self.tp + self.tn) / n if n > 0 else float("nan")
        n_pos = self.tp + self.fn
        n_neg = self.tn + self.fp
        bal_acc = (
            0.5 * (self.tp / n_pos + self.tn / n_neg)
            if (n_pos > 0 and n_neg > 0)
            else float("nan")
        )
        ece_vote, rel_vote = self._finish_calibration(self.cal_vote_n, self.cal_vote_p, self.cal_vote_y, n)
        ece_judge, rel_judge = self._finish_calibration(self.cal_judge_n, self.cal_judge_p, self.cal_judge_y, n)
        return {
            "n": int(n),
            "under_1000": bool(n < 1000),
            "tp": int(self.tp),
            "tn": int(self.tn),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "raw_acc": float(raw_acc),
            "bal_acc": float(bal_acc),
            "brier_vote": float(self.brier_vote_sum / n) if n > 0 else float("nan"),
            "brier_judge": float(self.brier_judge_sum / n) if n > 0 else float("nan"),
            "ll_vote": float(self.ll_vote_sum / n) if n > 0 else float("nan"),
            "ll_judge": float(self.ll_judge_sum / n) if n > 0 else float("nan"),
            "ece_vote": ece_vote,
            "ece_judge": ece_judge,
            "reliability_vote": rel_vote,
            "reliability_judge": rel_judge,
            "vote_entropy": float(self.vote_entropy_sum / n) if n > 0 else float("nan"),
            "bald": float(self.bald_sum / n) if n > 0 else float("nan"),
            "n_confident": int(self.n_confident),
            "n_confidently_wrong": int(self.n_confidently_wrong),
            "confidently_wrong_uncond": float(self.n_confidently_wrong / n) if n > 0 else float("nan"),
            "confidently_wrong_cond": (
                float(self.n_confidently_wrong / self.n_confident) if self.n_confident > 0 else float("nan")
            ),
            "risk_coverage_bald": risk_coverage_from_groups(self.rc_bald, RISK_COVERAGE_GRID),
            "risk_coverage_vote_entropy": risk_coverage_from_groups(self.rc_vote, RISK_COVERAGE_GRID),
        }


def count_categories_from_labels(
    lab: dict[str, np.ndarray],
    t0s: Sequence[int] = T0S_Q1,
    horizon: int = HORIZON,
    hbins: Sequence[tuple[int, int]] = DISJOINT_HBINS,
) -> dict:
    """Count visible-tile instances per (start, hbin, category) and pooled across `t0s`."""
    n_ep = lab["vis"].shape[0]
    cats = ("in_window", "long_term", "never_seen", "all_visible")
    per_start = {
        int(s0): {hbin_name(lo, hi): {c: 0 for c in cats} for lo, hi in hbins}
        for s0 in t0s
    }
    for ep in range(n_ep):
        vis = unpack_vis(lab["vis"][ep]).reshape(-1, 81)
        for s0 in t0s:
            ag = seen_age_freerun(vis, int(s0), horizon)  # [horizon, 81]
            for lo, hi in hbins:
                sl = ag[lo - 1 : hi]
                hb = hbin_name(lo, hi)
                d = per_start[int(s0)][hb]
                d["in_window"] += int(np.count_nonzero((sl >= 1) & (sl <= 16)))
                d["long_term"] += int(np.count_nonzero(sl > 16))
                d["never_seen"] += int(np.count_nonzero(sl == -2))
                d["all_visible"] += int(np.count_nonzero(sl != -1))
    pooled = {hbin_name(lo, hi): {c: 0 for c in cats} for lo, hi in hbins}
    for s0 in t0s:
        for lo, hi in hbins:
            hb = hbin_name(lo, hi)
            for c in cats:
                pooled[hb][c] += per_start[int(s0)][hb][c]
    return {"per_start": per_start, "pooled": pooled}


def _step_category_masks(
    age_step: np.ndarray,
    has_picks: bool,
    sel_step: np.ndarray | None = None,
    selv_step: np.ndarray | None = None,
    vis_traj: np.ndarray | None = None,
    t0_val: int = 0,
    n_futures: int = N_FUTURES_DEFAULT,
) -> dict[str, np.ndarray]:
    """Compute boolean [81] category masks for a single (traj, start, step)."""
    v = age_step != -1
    in_win = v & (age_step >= 1) & (age_step <= 16)
    lt = v & (age_step > 16)
    nev = v & (age_step == -2)
    if not has_picks:
        return {
            "all_visible": v,
            "in_window": in_win,
            "long_term": lt,
            "never_seen": nev,
        }
    assert sel_step is not None and selv_step is not None and vis_traj is not None
    # sel_step, selv_step: [n_eff, k]
    real_sel = selv_step & (sel_step >= 0) & (sel_step < int(t0_val))
    selc = np.maximum(sel_step, 0)
    sv = vis_traj[selc]  # [n_eff, k, 81]
    covered_per_future = np.any(sv & real_sel[:, :, None], axis=1)  # [n_eff, 81]
    cov_cnt = covered_per_future.sum(axis=0)  # [81] in 0..n_eff
    n_eff = sel_step.shape[0]
    return {
        "all_visible": v,
        "in_window": in_win,
        "long_term_all": lt,
        "long_term_c0": lt & (cov_cnt == 0),
        "long_term_cmid": lt & (cov_cnt > 0) & (cov_cnt < n_eff),
        "long_term_c1": lt & (cov_cnt == n_eff),
        "never_seen": nev,
    }


def _disjoint_hbin_for_step(i: int) -> str:
    h = i + 1
    for lo, hi in DISJOINT_HBINS:
        if lo <= h <= hi:
            return hbin_name(lo, hi)
    raise ValueError(f"Step horizon {h} outside DISJOINT_HBINS")


@torch.no_grad()
def evaluate_uncertainty(
    model: Q1WorldModel,
    judge: Judge,
    data: qds.Q1TrajData,
    eval_lab: dict[str, np.ndarray],
    traj_indices: Sequence[int],
    dev: torch.device,
    t0s: Sequence[int] = T0S_Q1,
    horizon: int = HORIZON,
    n_futures: int = N_FUTURES_DEFAULT,
    n_steps: int = DEFAULT_N_STEPS,
    reading: str = "sample",
    real_only: bool = True,
    shared_memory: bool = False,
    base_seed: int = 0,
    max_futures: int = MAX_CONCURRENT_FUTURES,
    bs_traj: int | None = None,
) -> dict:
    """Evaluate a `Q1WorldModel` on a trajectory set with streaming on-the-fly metric accumulation.

    Never writes generated frames or latent histories to disk. Batching respects `max_futures <= 160`
    and gives bit-identical results across `bs_traj` values.
    """
    model.eval()
    judge.eval()
    is_prob = (model.mode == "diff") and (reading == "sample")
    n_eff = 1 if (model.mode == "det" or reading == "avg_guess") else int(n_futures)
    has_picks = model.variant in ("E", "Geom", "D", "Bh")
    cats = CATS_WITH_PICKS if has_picks else CATS_NO_PICKS

    # One start per pass gives up to floor(max_futures / n_eff) trajectories per batch cleanly.
    max_bs = max(1, int(max_futures) // n_eff)
    bs = max_bs if bs_traj is None else min(int(bs_traj), max_bs)
    assert bs * n_eff <= max_futures

    def make_cell():
        return ProbabilisticCell(n_futures=n_futures) if is_prob else DeterministicCell()

    # Accumulate per_start over DISJOINT_HBINS; merge into h1_100 and pooled at the end.
    dhb_names = [hbin_name(lo, hi) for lo, hi in DISJOINT_HBINS]
    cells = {
        ref: {
            int(s0): {hb: {c: make_cell() for c in cats} for hb in dhb_names}
            for s0 in t0s
        }
        for ref in REFERENCES
    }

    traj_indices = [int(i) for i in traj_indices]
    for a in range(0, len(traj_indices), bs):
        batch_ids = traj_indices[a : a + bs]
        items = [data[i] for i in batch_ids]
        B = len(items)
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)

        Hreal = encode_real_per_traj(model, img)

        vis_list = [unpack_vis(eval_lab["vis"][i]).reshape(-1, 81) for i in batch_ids]
        wall_list = [
            frame_targets(
                np.repeat(eval_lab["layout"][i][None], vis_list[b].shape[0], axis=0),
                vis_list[b],
                eval_lab["targets_pos"][i],
                eval_lab["targets_vec"][i],
            )[0]
            for b, i in enumerate(batch_ids)
        ]

        # Run one start s0 at a time so G = B, R = B * n_eff <= max_futures.
        for s0 in t0s:
            s0 = int(s0)
            ages_b = [seen_age_freerun(vis_list[b], s0, horizon) for b in range(B)]
            stream = imagine_step_stream(
                model=model,
                img=img,
                A=A,
                P=P,
                traj_ids=batch_ids,
                t0s=(s0,),
                horizon=horizon,
                n_futures=n_futures,
                n_steps=n_steps,
                reading=reading,
                real_only=real_only,
                shared_memory=shared_memory,
                vis_np=vis_list if model.variant == "D" else None,
                base_seed=base_seed,
                max_futures=max_futures,
                decode=True,
                Hreal=Hreal,
            )
            for out in stream:
                i = out["i"]
                s_step = s0 + i
                hb = _disjoint_hbin_for_step(i)

                # Real-frame judge reading (computed once per trajectory at step s_step)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    real_lw = judge(img[:, s_step], P[:, s_step])[0].float()  # [B, 81]
                judge_real_wall = (real_lw > 0.0).detach().cpu().numpy()

                if reading == "mean_code":
                    fr_mc = out["mean_code_frames"]  # [B, 64, 64, 3]
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        lw_mc = judge(fr_mc, P[:, s_step])[0].float()
                    yhat_det = (lw_mc > 0.0).detach().cpu().numpy()  # [B, 81]
                else:
                    fr = out["frames"]  # [B, n_eff, 64, 64, 3]
                    P_rep = P[:, s_step : s_step + 1].expand(B, n_eff, 4).reshape(B * n_eff, 4)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        lw = judge(fr.reshape(B * n_eff, 64, 64, 3), P_rep)[0].float()
                    lw = lw.reshape(B, n_eff, 81)
                    if is_prob:
                        # Transpose to [B, 81, n_eff]
                        summ = summarize_future_logits(lw.transpose(1, 2))
                        k_np = summ["k"].detach().cpu().numpy()
                        pv_np = summ["p_vote"].detach().cpu().numpy()
                        pj_np = summ["p_judge"].detach().cpu().numpy()
                        yh_np = summ["yhat"].detach().cpu().numpy()
                        ve_np = summ["vote_entropy"].detach().cpu().numpy()
                        bd_np = summ["bald"].detach().cpu().numpy()
                    else:
                        yhat_det = (lw[:, 0] > 0.0).detach().cpu().numpy()

                sel_np = out["sel"].detach().cpu().numpy() if out["sel"] is not None else None
                selv_np = out["selv"].detach().cpu().numpy() if out["selv"] is not None else None

                for b in range(B):
                    cat_masks = _step_category_masks(
                        ages_b[b][i],
                        has_picks=has_picks,
                        sel_step=sel_np[b] if sel_np is not None else None,
                        selv_step=selv_np[b] if selv_np is not None else None,
                        vis_traj=vis_list[b],
                        t0_val=s0,
                        n_futures=n_eff,
                    )
                    w_true = wall_list[b][s_step]
                    w_jreal = judge_real_wall[b]
                    j_ok = w_jreal == w_true

                    ref_specs = (
                        ("true_layout", w_true, None),
                        ("judge_real", w_jreal, None),
                        ("judge_correct", w_true, j_ok),
                    )
                    for ref_name, y_ref, extra_mask in ref_specs:
                        hb_cells = cells[ref_name][s0][hb]
                        for c_name, cmask in cat_masks.items():
                            m = cmask if extra_mask is None else (cmask & extra_mask)
                            if not np.any(m):
                                continue
                            if is_prob:
                                hb_cells[c_name].update(
                                    k_np[b][m],
                                    pv_np[b][m],
                                    pj_np[b][m],
                                    yh_np[b][m],
                                    ve_np[b][m],
                                    bd_np[b][m],
                                    y_ref[m],
                                )
                            else:
                                hb_cells[c_name].update(yhat_det[b][m], y_ref[m])

    # Merge disjoint bands -> h1_100, and per_start -> pooled
    all_hb_names = [hbin_name(lo, hi) for lo, hi in HBINS]
    per_start_out: dict = {}
    pooled_out: dict = {}
    for ref in REFERENCES:
        per_start_out[ref] = {}
        pooled_cells = {hb: {c: make_cell() for c in cats} for hb in all_hb_names}
        for s0 in t0s:
            s0 = int(s0)
            s_key = str(s0)
            per_start_out[ref][s_key] = {}
            h1_100_cells = {c: make_cell() for c in cats}
            for hb in dhb_names:
                per_start_out[ref][s_key][hb] = {}
                for c in cats:
                    cell = cells[ref][s0][hb][c]
                    h1_100_cells[c].merge(cell)
                    pooled_cells[hb][c].merge(cell)
                    per_start_out[ref][s_key][hb][c] = cell.finalize()
            per_start_out[ref][s_key]["h1_100"] = {}
            for c in cats:
                pooled_cells["h1_100"][c].merge(h1_100_cells[c])
                per_start_out[ref][s_key]["h1_100"][c] = h1_100_cells[c].finalize()
        pooled_out[ref] = {
            hb: {c: pooled_cells[hb][c].finalize() for c in cats}
            for hb in all_hb_names
        }

    return {
        "meta": {
            "variant": model.variant,
            "mode": model.mode,
            "reading": reading,
            "out_of_training_distribution": bool(reading == "avg_guess"),
            "real_only": bool(real_only),
            "shared_memory": bool(shared_memory),
            "n_futures": int(n_eff),
            "n_steps": int(n_steps) if (model.mode == "diff" and reading != "avg_guess") else 1,
            "t0s": [int(x) for x in t0s],
            "horizon": int(horizon),
            "n_trajectories": len(traj_indices),
            "base_seed": int(base_seed),
            "max_futures": int(max_futures),
            "probabilistic": bool(is_prob),
        },
        "pooled": pooled_out,
        "per_start": per_start_out,
    }


def load_judge(judge_ckpt: str, dev: torch.device) -> Judge:
    ck = torch.load(judge_ckpt, map_location=dev, weights_only=False)
    j = Judge().to(dev)
    j.load_state_dict(ck["model"])
    j.eval()
    for p in j.parameters():
        p.requires_grad_(False)
    return j


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", required=True, choices=Q1_VARIANTS)
    ap.add_argument("--mode", required=True, choices=Q1_MODES)
    ap.add_argument("--judge", default=DEFAULT_JUDGE_CKPT)
    ap.add_argument("--split", default="tune", choices=["tune", "verdict", "test"])
    ap.add_argument("--starts", default="q1", choices=["q1", "pilot"])
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--n_futures", type=int, default=N_FUTURES_DEFAULT)
    ap.add_argument("--n_steps", type=int, default=DEFAULT_N_STEPS)
    ap.add_argument("--reading", default="sample", choices=["sample", "avg_guess", "mean_code"])
    ap.add_argument("--normal_mode", action="store_true", help="allow imagined frames in retrieval (Bh diagnostic)")
    ap.add_argument("--shared_memory", action="store_true", help="share future 1 memories across all 16 futures (Bh/E)")
    ap.add_argument("--max_futures", type=int, default=MAX_CONCURRENT_FUTURES)
    ap.add_argument("--base_seed", type=int, default=0)
    ap.add_argument("--n_traj", type=int, default=None, help="optional prefix of trajectories")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--manifest", default=qds.MANIFEST)
    ap.add_argument("--split_json", default=qds.DEFAULT_TUNE_VERDICT_SPLIT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    dev = torch.device(args.device)
    names, base_split = qds.load_split_names(args.split, args.manifest, args.split_json)
    if args.n_traj is not None:
        names = names[: args.n_traj]
    data = qds.Q1TrajData(names, base_split, variant="A", root=args.root)
    eval_lab = qds.load_eval_labels(names, base_split, root=args.root)

    model = Q1WorldModel(args.variant, args.mode).to(dev)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    judge = load_judge(args.judge, dev)

    t0s = T0S_Q1 if args.starts == "q1" else T0S_PILOT
    res = evaluate_uncertainty(
        model=model,
        judge=judge,
        data=data,
        eval_lab=eval_lab,
        traj_indices=list(range(len(names))),
        dev=dev,
        t0s=t0s,
        horizon=args.horizon,
        n_futures=args.n_futures,
        n_steps=args.n_steps,
        reading=args.reading,
        real_only=not args.normal_mode,
        shared_memory=args.shared_memory,
        base_seed=args.base_seed,
        max_futures=args.max_futures,
    )
    res["meta"]["split"] = args.split
    res["meta"]["ckpt"] = args.ckpt
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Wrote uncertainty evaluation to {args.out}")


if __name__ == "__main__":
    main()
