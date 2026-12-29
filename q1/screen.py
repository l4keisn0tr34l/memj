"""Pre-registered Stage 1 weight-screen evaluator and decision logic.

Part of the Stage 1 Scoring-Code Freeze (`q1/screen.py`).

Import-order invariant: imports `pilot_mm.models` BEFORE `pilot.models`.

Fixed pre-registered rules (Spec v2 Section 2, lines 41-49):
  - Screen candidates: Variant A, mode='diff', seed=0, 10,000 steps, w in {0.001, 0.01, 0.1}.
  - Reference snapshot: `/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt`
    (if missing: STOP and ask).
  - Measured on TUNE (100 episodes in canonical `configs/mm_val_tune_verdict_split.json["tune"]` order),
    frames 501..1000 (`slice(501, 1001)`, 50,000 frames):
      * Decision statistics (LOCKED): `collapse_stats(z_tune_501_1000, n=2048, seed=0)`
      * Diagnostic statistics (logged alongside, NOT used for decisions): `collapse_stats(..., n=50000, seed=0)`
      * `realz_judge_acc`: raw visible-tile wall/free accuracy of frozen judge on `decoder(z_tune_501_1000)`.
  - Rejection criteria: reject `w` if
      * `spread_2048 < 0.5 * ref_spread_2048`, OR
      * `eff_rank_2048 < 0.5 * ref_eff_rank_2048`, OR
      * `realz_judge_acc < ref_realz_judge_acc - 0.02`.
  - Selection among passing `w` (LOCKED):
      * Highest TUNE majority-vote class-balanced accuracy against `true_layout`, over `all_visible`
        tiles, micro-pooled across `T0S_Q1 = (32, 75, 150, 500, 800)` and `h 1-100` (`N = 16`, `3` Euler steps);
      * Within `1` percentage point (`0.01`), select the larger `w`.
  - If NO `w` passes: STOP and report; NEVER widen the grid.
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
from pilot_mm.models import MMWorldModel
from pilot_mm.data import ROOT, unpack_vis
from pilot_mm.judge import Judge, frame_targets
from pilot_mm.train import collapse_stats

from . import dataset as qds
from .edm import DEFAULT_N_STEPS
from .eval_uncertainty import (
    DEFAULT_JUDGE_CKPT,
    HORIZON,
    T0S_Q1,
    DeterministicCell,
    evaluate_uncertainty,
    load_judge,
)
from .model import Q1WorldModel
from .sample import MAX_CONCURRENT_FUTURES, N_FUTURES_DEFAULT

SCREEN_W_GRID = (0.001, 0.01, 0.1)
SCREEN_VARIANT = "A"
SCREEN_MODE = "diff"
SCREEN_SEED = 0
SCREEN_STEPS = 10000
DEFAULT_REF_CKPT = "/home/aarnav/attjep/runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt"
TUNE_FRAME_START = 501
TUNE_FRAME_END = 1001
COLLAPSE_RATIO_MIN = 0.5
REALZ_ACC_MAX_DROP = 0.02
BAL_ACC_TIE_MARGIN = 0.01


def load_reference_model(ckpt_path: str, dev: torch.device) -> MMWorldModel:
    """Load the pilot 10k lambda=0 Variant A reference snapshot. Fails loudly if missing."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Required 10k lambda=0 reference snapshot is missing (STOP and ask): {ckpt_path}"
        )
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = MMWorldModel(variant="A", W=16, k=8, lm=0.0).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


@torch.no_grad()
def measure_realz_and_collapse(
    model,
    judge: Judge,
    data: qds.Q1TrajData,
    eval_lab: dict[str, np.ndarray],
    dev: torch.device,
    frame_start: int = TUNE_FRAME_START,
    frame_end: int = TUNE_FRAME_END,
    bs_frames: int = 250,
) -> dict[str, float]:
    """Measure collapse_stats (n=2048 decision + n=50000 diagnostic) and real-code judge accuracy.

    Evaluated on all episodes in `data` (canonical TUNE-100 order) on frames `frame_start:frame_end`
    (501..1000 = 500 frames/episode = 50,000 frames total).
    """
    model.eval()
    judge.eval()
    z_chunks: list[torch.Tensor] = []
    acc_cell = DeterministicCell()

    for ep in range(len(data)):
        item = data[ep]
        img = item["image"][frame_start:frame_end].to(dev)   # [F, 64, 64, 3]
        pose = item["pose"][frame_start:frame_end].to(dev)   # [F, 4]
        vis_full = unpack_vis(eval_lab["vis"][ep]).reshape(-1, 81)
        vis = vis_full[frame_start:frame_end]
        F_len = vis.shape[0]
        wall = frame_targets(
            np.repeat(eval_lab["layout"][ep][None], F_len, axis=0),
            vis,
            eval_lab["targets_pos"][ep][frame_start:frame_end],
            eval_lab["targets_vec"][ep][frame_start:frame_end],
        )[0]

        z_ep_parts = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            for c0 in range(0, F_len, bs_frames):
                c1 = min(c0 + bs_frames, F_len)
                z_c = model.encoder(img[c0:c1]).float()
                z_ep_parts.append(z_c.cpu())
                dec = model.decoder(z_c).float().clamp(0, 1)
                lw = judge(dec, pose[c0:c1])[0].float()
                pw = (lw > 0.0).detach().cpu().numpy()
                m = vis[c0:c1]
                acc_cell.update(pw[m], wall[c0:c1][m])
        z_chunks.append(torch.cat(z_ep_parts, dim=0))

    z_all = torch.cat(z_chunks, dim=0)  # [N_frames, 256] float32 on CPU
    n_total = int(z_all.shape[0])
    spread_2048, eff_rank_2048 = collapse_stats(z_all, n=min(2048, n_total), seed=0)
    spread_all, eff_rank_all = collapse_stats(z_all, n=n_total, seed=0)
    acc_stats = acc_cell.finalize()
    return {
        "n_frames": n_total,
        "spread_2048": float(spread_2048),
        "eff_rank_2048": float(eff_rank_2048),
        "spread_50000": float(spread_all),
        "eff_rank_50000": float(eff_rank_all),
        "realz_judge_acc": float(acc_stats["raw_acc"]),
        "realz_judge_bal_acc": float(acc_stats["bal_acc"]),
        "realz_visible_tiles": int(acc_stats["n"]),
    }


def _is_finite(val: float) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val))


def decide_weight_screen(
    ref_stats: dict[str, float],
    candidates: Sequence[dict[str, float]],
) -> dict:
    """Apply the pre-registered weight-screen rejection and selection rules.

    Args:
        ref_stats: Reference dict containing `spread_2048`, `eff_rank_2048`, `realz_judge_acc`.
        candidates: Sequence of candidate dicts, each containing:
            `w`, `spread_2048`, `eff_rank_2048`, `realz_judge_acc`, `tune_bal_acc`.

    Returns:
        Structured decision dict with `status` (`"SELECTED"` or `"NO_PASSING_W"`), `chosen_w`,
        thresholds, and per-candidate pass/fail breakdown.
    """
    ref_spread = float(ref_stats["spread_2048"])
    ref_rank = float(ref_stats["eff_rank_2048"])
    ref_acc = float(ref_stats["realz_judge_acc"])

    min_spread = COLLAPSE_RATIO_MIN * ref_spread
    min_rank = COLLAPSE_RATIO_MIN * ref_rank
    min_realz_acc = ref_acc - REALZ_ACC_MAX_DROP

    evaluated = []
    passing = []
    for c in sorted(candidates, key=lambda x: float(x["w"])):
        w = float(c["w"])
        sp = float(c["spread_2048"])
        rk = float(c["eff_rank_2048"])
        ra = float(c["realz_judge_acc"])
        ba = float(c["tune_bal_acc"])

        reasons = []
        if not all(_is_finite(v) for v in (sp, rk, ra, ba)):
            reasons.append("non_finite_metric")
        else:
            if sp < min_spread:
                reasons.append(f"spread_2048 ({sp:.4f}) < 0.5 * ref ({min_spread:.4f})")
            if rk < min_rank:
                reasons.append(f"eff_rank_2048 ({rk:.4f}) < 0.5 * ref ({min_rank:.4f})")
            if ra < min_realz_acc:
                reasons.append(f"realz_judge_acc ({ra:.4f}) < ref - 0.02 ({min_realz_acc:.4f})")

        entry = {
            **dict(c),
            "w": w,
            "passed": len(reasons) == 0,
            "reject_reasons": reasons,
        }
        evaluated.append(entry)
        if entry["passed"]:
            passing.append(entry)

    thresholds = {
        "min_spread_2048": min_spread,
        "min_eff_rank_2048": min_rank,
        "min_realz_judge_acc": min_realz_acc,
        "bal_acc_tie_margin": BAL_ACC_TIE_MARGIN,
    }

    if not passing:
        return {
            "status": "NO_PASSING_W",
            "chosen_w": None,
            "action": "STOP_AND_REPORT_DO_NOT_WIDEN_GRID",
            "ref_stats": dict(ref_stats),
            "thresholds": thresholds,
            "candidates": evaluated,
        }

    best_bal_acc = max(float(c["tune_bal_acc"]) for c in passing)
    eligible = [
        c for c in passing if float(c["tune_bal_acc"]) >= best_bal_acc - BAL_ACC_TIE_MARGIN - 1e-12
    ]
    chosen = max(eligible, key=lambda c: float(c["w"]))
    return {
        "status": "SELECTED",
        "chosen_w": float(chosen["w"]),
        "best_passing_tune_bal_acc": float(best_bal_acc),
        "chosen_tune_bal_acc": float(chosen["tune_bal_acc"]),
        "tie_break_eligible_ws": [float(c["w"]) for c in eligible],
        "ref_stats": dict(ref_stats),
        "thresholds": thresholds,
        "candidates": evaluated,
    }


def _parse_cand_arg(spec: str) -> tuple[float, str]:
    if "=" not in spec:
        raise ValueError(f"Expected w=ckpt_path, got {spec!r}")
    w_s, path = spec.split("=", 1)
    return float(w_s), path


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Evaluate pre-registered Stage 1 weight screen on TUNE-100.")
    ap.add_argument("--ref_ckpt", default=DEFAULT_REF_CKPT)
    ap.add_argument("--judge", default=DEFAULT_JUDGE_CKPT)
    ap.add_argument("--cand", nargs="+", required=True, help="Pairs w=ckpt_path (e.g. 0.001=path1 0.01=path2 0.1=path3)")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--manifest", default=qds.MANIFEST)
    ap.add_argument("--split_json", default=qds.DEFAULT_TUNE_VERDICT_SPLIT)
    ap.add_argument("--max_futures", type=int, default=MAX_CONCURRENT_FUTURES)
    ap.add_argument("--base_seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    dev = torch.device(args.device)
    tune_names, base_split = qds.load_split_names("tune", args.manifest, args.split_json)
    data = qds.Q1TrajData(tune_names, base_split, variant="A", root=args.root)
    eval_lab = qds.load_eval_labels(tune_names, base_split, root=args.root)
    judge = load_judge(args.judge, dev)

    ref_model = load_reference_model(args.ref_ckpt, dev)
    ref_stats = measure_realz_and_collapse(ref_model, judge, data, eval_lab, dev)
    del ref_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    cands = []
    for spec in args.cand:
        w_val, ckpt_path = _parse_cand_arg(spec)
        model = Q1WorldModel(SCREEN_VARIANT, SCREEN_MODE).to(dev)
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()
        rc = measure_realz_and_collapse(model, judge, data, eval_lab, dev)
        ev = evaluate_uncertainty(
            model=model,
            judge=judge,
            data=data,
            eval_lab=eval_lab,
            traj_indices=list(range(len(tune_names))),
            dev=dev,
            t0s=T0S_Q1,
            horizon=HORIZON,
            n_futures=N_FUTURES_DEFAULT,
            n_steps=DEFAULT_N_STEPS,
            reading="sample",
            real_only=True,
            shared_memory=False,
            base_seed=args.base_seed,
            max_futures=args.max_futures,
        )
        tune_cell = ev["pooled"]["true_layout"]["h1_100"]["all_visible"]
        cands.append({
            "w": w_val,
            "ckpt": ckpt_path,
            **rc,
            "tune_bal_acc": float(tune_cell["bal_acc"]),
            "tune_raw_acc": float(tune_cell["raw_acc"]),
            "tune_n_tiles": int(tune_cell["n"]),
            "tune_brier_vote": float(tune_cell["brier_vote"]),
            "tune_ece_vote": float(tune_cell["ece_vote"]),
        })
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    decision = decide_weight_screen(ref_stats, cands)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(decision, f, indent=2)
    print(json.dumps({"status": decision["status"], "chosen_w": decision["chosen_w"]}))


if __name__ == "__main__":
    main()
