"""Tests 6 and 7: category parity with pilot freerun_eval, synthetic metrics, and weight-screen logic."""
from __future__ import annotations

import math

import numpy as np
import torch

# Import pilot_mm.models first (PILOT_N_AGE=25 invariant)
from pilot_mm.models import MMWorldModel
from pilot_mm.dataset import TrajData
from pilot_mm.evaluate import T0S as T0S_PILOT_MM, freerun_eval
from pilot_mm.judge import Judge

from q1 import dataset as qds
from q1.eval_uncertainty import (
    HBINS,
    T0S_PILOT,
    ProbabilisticCell,
    binary_entropy_nats,
    evaluate_uncertainty,
    hbin_name,
    risk_coverage_exact,
    summarize_future_logits,
)
from q1.model import Q1WorldModel
from q1.screen import decide_weight_screen


# ------------------------------------------------------------------ Test 6: Categories parity
def test_06_categories_match_pilot_freerun_eval_exactly():
    tune_names, base_split = qds.load_split_names("tune")
    names5 = tune_names[:5]
    eval_lab = qds.load_eval_labels(names5, base_split)

    torch.manual_seed(60)
    q1_m = Q1WorldModel(variant="A", mode="det", W=16, k=8)
    mm_m = MMWorldModel(variant="A", W=16, k=8, lm=0.0)
    mm_m.load_state_dict(
        {
            k: v
            for k, v in q1_m.state_dict().items()
            if k in mm_m.state_dict()
        }
    )
    judge = Judge()
    q1_m.eval()
    mm_m.eval()
    judge.eval()

    dev = torch.device("cpu")
    q1_data = qds.Q1TrajData(names5, base_split, variant="A")
    mm_data = TrajData(names5, base_split, with_oracle=False, with_geom=False)

    # Evaluate on pilot starts (500, 600, 700, 800, 900)
    q1_res = evaluate_uncertainty(
        model=q1_m,
        judge=judge,
        data=q1_data,
        eval_lab=eval_lab,
        traj_indices=list(range(5)),
        dev=dev,
        t0s=T0S_PILOT,
        horizon=100,
        bs_traj=5,
    )
    mm_res = freerun_eval(
        model=mm_m,
        judge=judge,
        data=mm_data,
        lab=eval_lab,
        idx=list(range(5)),
        dev=dev,
        t0s=T0S_PILOT_MM,
        horizon=100,
        bs_traj=5,
    )

    pooled = q1_res["pooled"]["true_layout"]
    for lo, hi in HBINS:
        hb = hbin_name(lo, hi)
        n_vis = pooled[hb]["all_visible"]["n"]
        n_seen = pooled[hb]["in_window"]["n"] + pooled[hb]["long_term"]["n"]
        n_never = pooled[hb]["never_seen"]["n"]
        assert n_vis == int(mm_res[f"tile_all_{hb}_n"]), f"all_visible mismatch on {hb}"
        assert n_seen == int(mm_res[f"tile_seen_{hb}_n"]), f"seen mismatch on {hb}"
        assert n_never == int(mm_res[f"tile_never_{hb}_n"]), f"never_seen mismatch on {hb}"
        assert n_vis == n_seen + n_never


# ------------------------------------------------------------------ Test 7: Metrics on synthetic inputs + screen
def test_07_probabilistic_metrics_analytical_and_edge_cases():
    N = 16
    # Edge cases: k=0, k=8 (tie positive and negative), k=16
    l_k0 = torch.full((1, N), -10.0)
    l_k16 = torch.full((1, N), 10.0)
    # k=8 tie with mean_logit > 0 -> wall (1)
    l_k8_pos = torch.tensor([[2.0] * 8 + [-1.0] * 8])
    # k=8 tie with mean_logit <= 0 -> free (0)
    l_k8_neg = torch.tensor([[1.0] * 8 + [-2.0] * 8])
    # All futures q_n = 0.5 (logit = 0.0): k=0 (strict > 0), BALD = 0.0
    l_half = torch.zeros((1, N))
    # Sharp disagreement: 8 futures at +10, 8 futures at -10 -> p_judge ~ 0.5, BALD ~ ln(2)
    l_bald_max = torch.tensor([[10.0] * 8 + [-10.0] * 8])

    s0 = summarize_future_logits(l_k0)
    s16 = summarize_future_logits(l_k16)
    s8p = summarize_future_logits(l_k8_pos)
    s8n = summarize_future_logits(l_k8_neg)
    sh = summarize_future_logits(l_half)
    sbm = summarize_future_logits(l_bald_max)

    assert int(s0["k"].item()) == 0
    assert math.isclose(float(s0["p_vote"].item()), 0.5 / 17.0, rel_tol=1e-6)
    assert float(s0["vote_entropy"].item()) == 0.0
    assert not bool(s0["yhat"].item())

    assert int(s16["k"].item()) == 16
    assert math.isclose(float(s16["p_vote"].item()), 16.5 / 17.0, rel_tol=1e-6)
    assert float(s16["vote_entropy"].item()) == 0.0
    assert bool(s16["yhat"].item())

    assert int(s8p["k"].item()) == 8 and bool(s8p["yhat"].item()) is True
    assert int(s8n["k"].item()) == 8 and bool(s8n["yhat"].item()) is False
    assert math.isclose(float(s8p["vote_entropy"].item()), math.log(2.0), rel_tol=1e-6)

    assert float(sh["bald"].item()) == 0.0
    assert abs(float(sbm["bald"].item()) - math.log(2.0)) < 1e-3

    # 1. Constant / unanimous wrong inputs (k=0 when y=1, k=16 when y=0): NO inf or nan!
    cell_wrong = ProbabilisticCell(n_futures=16)
    logits_w = torch.cat([l_k0, l_k16], dim=0)
    sw = summarize_future_logits(logits_w)
    y_w = np.array([True, False])
    cell_wrong.update(
        sw["k"].numpy(), sw["p_vote"].numpy(), sw["p_judge"].numpy(),
        sw["yhat"].numpy(), sw["vote_entropy"].numpy(), sw["bald"].numpy(), y_w,
    )
    fw = cell_wrong.finalize()
    for key in ("brier_vote", "brier_judge", "ll_vote", "ll_judge", "ece_vote", "ece_judge", "vote_entropy", "bald"):
        assert math.isfinite(fw[key]), f"{key} was not finite: {fw[key]}"
    assert fw["raw_acc"] == 0.0 and fw["bal_acc"] == 0.0
    assert fw["confidently_wrong_uncond"] == 1.0
    assert fw["confidently_wrong_cond"] == 1.0
    expected_ll = math.log(0.5 / 17.0)
    assert math.isclose(fw["ll_vote"], expected_ll, rel_tol=1e-6)
    expected_brier = (1.0 - 0.5 / 17.0) ** 2
    assert math.isclose(fw["brier_vote"], expected_brier, rel_tol=1e-6)

    # 2. Perfectly calibrated synthetic inputs: p_vote = (k + 0.5) / 17, empirical rate == p_vote
    # Use k=12 (p_vote = 12.5/17 = 25/34): 25 ones and 9 zeros -> empirical wall rate == 25/34 exactly!
    cell_cal = ProbabilisticCell(n_futures=16)
    n_cal = 34
    logits_cal = torch.cat([torch.full((n_cal, 12), 5.0), torch.full((n_cal, 4), -5.0)], dim=1)
    sc = summarize_future_logits(logits_cal)
    y_cal = np.array([True] * 25 + [False] * 9)
    cell_cal.update(
        sc["k"].numpy(), sc["p_vote"].numpy(), sc["p_judge"].numpy(),
        sc["yhat"].numpy(), sc["vote_entropy"].numpy(), sc["bald"].numpy(), y_cal,
    )
    fc = cell_cal.finalize()
    assert fc["ece_vote"] < 1e-6, f"Expected ECE~0 for perfectly calibrated bin, got {fc['ece_vote']}"
    p_v = 12.5 / 17.0
    assert math.isclose(fc["brier_vote"], p_v * (1.0 - p_v), rel_tol=1e-6)
    assert math.isclose(fc["ll_vote"], p_v * math.log(p_v) + (1.0 - p_v) * math.log(1.0 - p_v), rel_tol=1e-6)
    assert fc["confidently_wrong_uncond"] == 0.0
    assert math.isnan(fc["confidently_wrong_cond"])  # 0 confident tiles at k=12

    # 3. Overconfident synthetic inputs: k=15 on 50% wall / 50% free
    cell_oc = ProbabilisticCell(n_futures=16)
    logits_oc = torch.cat([torch.full((20, 15), 4.0), torch.full((20, 1), -4.0)], dim=1)
    soc = summarize_future_logits(logits_oc)
    y_oc = np.array([True] * 10 + [False] * 10)
    cell_oc.update(
        soc["k"].numpy(), soc["p_vote"].numpy(), soc["p_judge"].numpy(),
        soc["yhat"].numpy(), soc["vote_entropy"].numpy(), soc["bald"].numpy(), y_oc,
    )
    foc = cell_oc.finalize()
    assert math.isclose(foc["ece_vote"], abs(0.5 - 15.5 / 17.0), rel_tol=1e-6)
    assert math.isclose(foc["confidently_wrong_uncond"], 0.5, rel_tol=1e-6)
    assert math.isclose(foc["confidently_wrong_cond"], 0.5, rel_tol=1e-6)

    # 4. Risk-coverage curve: order-independence under ties & exact analytical AURC
    scores = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5])
    yhat = np.array([True, False, True, False, True, False, True, False])
    # Group 0 (score 0.0): all 4 correct; Group 1 (score 0.5): all 4 wrong -> r = 0.5 oracle separation
    y = np.array([True, False, True, False, False, True, False, True])
    rc1 = risk_coverage_exact(scores, yhat, y, coverages=(0.25, 0.5, 0.75, 1.0))
    # Shuffle identically in 5 permutations -> must match bit-for-bit!
    rng = np.random.default_rng(77)
    for _ in range(5):
        perm = rng.permutation(len(scores))
        rc_p = risk_coverage_exact(scores[perm], yhat[perm], y[perm], coverages=(0.25, 0.5, 0.75, 1.0))
        assert rc_p["raw_err"] == rc1["raw_err"]
        assert rc_p["bal_err"] == rc1["bal_err"]
        assert rc_p["aurc"] == rc1["aurc"]
    assert rc1["raw_err"] == [0.0, 0.0, 1.0 / 3.0, 0.5]
    # Exact analytical oracle AURC at r=0.5: 0.5 + 0.5 * ln(0.5)
    assert math.isclose(rc1["aurc"], 0.5 + 0.5 * math.log(0.5), rel_tol=1e-9)

    # Constant scores (all tied) -> constant risk 0.5 and AURC = 0.5
    rc_const = risk_coverage_exact(np.zeros(8), yhat, y, coverages=(0.25, 0.5, 1.0))
    assert all(math.isclose(e, 0.5, rel_tol=1e-9) for e in rc_const["raw_err"])
    assert math.isclose(rc_const["aurc"], 0.5, rel_tol=1e-9)

    # 5. ProbabilisticCell binned risk-coverage (BALD & vote_entropy) and merge() associativity
    rng_m = np.random.default_rng(707)
    n_tiles = 600
    # Mix sharp-agreement and sharp-disagreement logits so both BALD and vote_entropy span [0, ln 2]
    logits_m = torch.from_numpy(rng_m.normal(loc=0.0, scale=2.5, size=(n_tiles, N)).astype(np.float32))
    # Force some exact bald == 0 ties
    logits_m[:40] = 0.0
    sm = summarize_future_logits(logits_m)
    y_m = rng_m.random(n_tiles) < sm["p_judge"].numpy()

    cell_full = ProbabilisticCell(n_futures=N)
    cell_full.update(
        sm["k"].numpy(), sm["p_vote"].numpy(), sm["p_judge"].numpy(),
        sm["yhat"].numpy(), sm["vote_entropy"].numpy(), sm["bald"].numpy(), y_m,
    )
    ff = cell_full.finalize()

    # Exact merge associativity: splitting into two cells and merging equals single-cell update
    split = 237
    cell_a = ProbabilisticCell(n_futures=N)
    cell_b = ProbabilisticCell(n_futures=N)
    cell_a.update(
        sm["k"].numpy()[:split], sm["p_vote"].numpy()[:split], sm["p_judge"].numpy()[:split],
        sm["yhat"].numpy()[:split], sm["vote_entropy"].numpy()[:split], sm["bald"].numpy()[:split], y_m[:split],
    )
    cell_b.update(
        sm["k"].numpy()[split:], sm["p_vote"].numpy()[split:], sm["p_judge"].numpy()[split:],
        sm["yhat"].numpy()[split:], sm["vote_entropy"].numpy()[split:], sm["bald"].numpy()[split:], y_m[split:],
    )
    cell_a.merge(cell_b)
    fm = cell_a.finalize()
    for key in (
        "n", "tp", "tn", "fp", "fn", "raw_acc", "bal_acc", "brier_vote", "brier_judge",
        "ll_vote", "ll_judge", "ece_vote", "ece_judge", "vote_entropy", "bald",
        "confidently_wrong_uncond", "confidently_wrong_cond",
    ):
        assert math.isclose(ff[key], fm[key], rel_tol=1e-12, abs_tol=1e-12), f"merge mismatch on {key}"
    assert ff["risk_coverage_vote_entropy"] == fm["risk_coverage_vote_entropy"]
    assert ff["risk_coverage_bald"] == fm["risk_coverage_bald"]

    # Shuffled order gives identical ProbabilisticCell binned risk-coverage curves
    perm_m = rng_m.permutation(n_tiles)
    cell_shuf = ProbabilisticCell(n_futures=N)
    cell_shuf.update(
        sm["k"].numpy()[perm_m], sm["p_vote"].numpy()[perm_m], sm["p_judge"].numpy()[perm_m],
        sm["yhat"].numpy()[perm_m], sm["vote_entropy"].numpy()[perm_m], sm["bald"].numpy()[perm_m], y_m[perm_m],
    )
    fs = cell_shuf.finalize()
    assert fs["risk_coverage_vote_entropy"] == ff["risk_coverage_vote_entropy"]
    assert fs["risk_coverage_bald"] == ff["risk_coverage_bald"]

    # Parity between ProbabilisticCell binned RC and unbinned risk_coverage_exact
    rc_ve_exact = risk_coverage_exact(sm["vote_entropy"].numpy(), sm["yhat"].numpy(), y_m)
    rc_bd_exact = risk_coverage_exact(sm["bald"].numpy(), sm["yhat"].numpy(), y_m)
    assert math.isclose(ff["risk_coverage_vote_entropy"]["aurc"], rc_ve_exact["aurc"], rel_tol=1e-12, abs_tol=1e-12)
    for a, b in zip(ff["risk_coverage_vote_entropy"]["raw_err"], rc_ve_exact["raw_err"]):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    assert abs(ff["risk_coverage_bald"]["aurc"] - rc_bd_exact["aurc"]) < 1e-4


def test_07_weight_screen_decision_rules():
    ref = {"spread_2048": 0.60, "eff_rank_2048": 100.0, "realz_judge_acc": 0.86}

    # Case 1: Clear winner (> 1 pp above others)
    cands = [
        {"w": 0.001, "spread_2048": 0.58, "eff_rank_2048": 95.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.70},
        {"w": 0.01, "spread_2048": 0.55, "eff_rank_2048": 90.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.75},
        {"w": 0.1, "spread_2048": 0.52, "eff_rank_2048": 85.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.72},
    ]
    d1 = decide_weight_screen(ref, cands)
    assert d1["status"] == "SELECTED" and d1["chosen_w"] == 0.01

    # Case 2: Within 1 pp -> choose larger w (including exact 0.01 boundary)
    cands_tie = [
        {"w": 0.001, "spread_2048": 0.58, "eff_rank_2048": 95.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.76},
        {"w": 0.01, "spread_2048": 0.55, "eff_rank_2048": 90.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.755},
        {"w": 0.1, "spread_2048": 0.52, "eff_rank_2048": 85.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.75},
    ]
    d2 = decide_weight_screen(ref, cands_tie)
    assert d2["status"] == "SELECTED" and d2["chosen_w"] == 0.1

    # Case 3: Rejection on spread, eff_rank, and realz_judge_acc individually
    cands_rej = [
        {"w": 0.001, "spread_2048": 0.29, "eff_rank_2048": 95.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.90},  # spread < 0.30
        {"w": 0.01, "spread_2048": 0.55, "eff_rank_2048": 49.0, "realz_judge_acc": 0.85, "tune_bal_acc": 0.90},   # rank < 50
        {"w": 0.1, "spread_2048": 0.55, "eff_rank_2048": 90.0, "realz_judge_acc": 0.835, "tune_bal_acc": 0.90},   # acc < 0.84
    ]
    d3 = decide_weight_screen(ref, cands_rej)
    assert d3["status"] == "NO_PASSING_W" and d3["chosen_w"] is None
    assert all(not c["passed"] for c in d3["candidates"])
