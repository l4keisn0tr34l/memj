"""Memory Maze latent-matching weight sweep: per-lambda table at 5k and 10k and the decision (validation only).

python -m pilot_mm.lm_sweep runs_mm_sweep [--out results/mm_lm_sweep.json] [--steps 5000,10000]
Expects runs_mm_sweep/lam{lambda}/mm_A_s0/ckpt_step{N}.pt and runs_mm/judge/judge.pt.

Rules (user, 2026-12-24, fifth round): collapse checks against lambda = 0 at the same step (mean per-dimension std of
z, effective rank of z; reject below half of lambda = 0's); image filter: validation image MSE at 10k > 5% above
lambda = 0's rejects; selection by judge free-run accuracy on the validation trajectories; within 1 pp the smaller
lambda. Launch rule (user, 25 Dec): launch the main runs if the selected lambda passes the collapse checks and the 5%
image-MSE filter AND either (a) lambda > 0 and: free-run cosine z-hat vs z up by >= 0.1, judge accuracy on frames
decoded from real z up by >= 5 points, and the gap to frames decoded from z-hat shrinks; or (b) the selected lambda
is 0 and at lambda = 0 the gap between judge accuracy on frames decoded from z-hat and from real z is <= 5 points.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import torch

from .models import MMWorldModel
from . import dataset as ds
from .evaluate import freerun_eval, onestep_eval
from .judge import Judge
from .train import RECIPE, collapse_stats, compute_loss, to_dev


@torch.no_grad()
def val_image_mse(model, data, dev, bs=8):
    """Teacher-forced image MSE (training objective's loss_tf) over all validation trajectories, fixed targets."""
    model.eval()
    R = dict(RECIPE)
    rng = np.random.default_rng(12345)
    gen = torch.Generator(device=dev).manual_seed(12345)
    tot, n = 0.0, 0
    for a in range(0, len(data), bs):
        b = torch.utils.data.default_collate([data[i] for i in range(a, min(a + bs, len(data)))])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, logs, _ = compute_loss(model, to_dev(b, dev), rng, R, gen)
        tot += logs["loss_tf"] * b["act"].shape[0]
        n += b["act"].shape[0]
    return tot / n


@torch.no_grad()
def z_collapse(model, data, dev, n_traj=16):
    zs = []
    for i in range(min(n_traj, len(data))):
        img = data[i]["image"][None].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs.append(model.encoder(img)[0].float())
    return collapse_stats(torch.cat(zs), n=2048, seed=0)


def evaluate_ckpt(path, data, lab, judge, dev, lm):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = MMWorldModel("A", lm=lm).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    idx = list(range(len(data)))
    fr = freerun_eval(m, judge, data, lab, idx, dev)
    os_ = onestep_eval(m, judge, data, lab, idx[:100], dev)
    std, rank = z_collapse(m, data, dev)
    return {"lambda": lm, "step": ck["step"], "val_image_mse": val_image_mse(m, data, dev),
            "z_std_per_dim": std, "z_effective_rank": rank,
            "freerun_judge_tile_acc_1_100": fr["tile_all_h1_100"], "freerun_judge_tile_seen_1_100": fr["tile_seen_h1_100"],
            "freerun_cos_zhat_z_1_100": fr["cos_zhat_z_h1_100"], "freerun_cos_zhat_z_1_10": fr["cos_zhat_z_h1_10"],
            "freerun_cos_zhat_z_51_100": fr["cos_zhat_z_h51_100"], "freerun_image_mse_1_100": fr["imgmse_h1_100"],
            "onestep_cos_zhat_z": os_["cos_zhat_z"], "judge_acc_decoded_zhat": os_["tile_all_zhat"],
            "judge_acc_decoded_real_z": os_["tile_all_realz"], "freerun": fr, "onestep": os_}


def decide(res, last):
    lams = sorted({r["lambda"] for r in res.values()})
    base = res[f"lam{lams[0]:g}@{last}"]
    assert lams[0] == 0
    dec = {}
    passing = []
    for l in lams:
        r = res[f"lam{l:g}@{last}"]
        why = []
        if r["z_std_per_dim"] < 0.5 * base["z_std_per_dim"]:
            why.append(f"collapse: z std {r['z_std_per_dim']:.3f} < half of {base['z_std_per_dim']:.3f}")
        if r["z_effective_rank"] < 0.5 * base["z_effective_rank"]:
            why.append(f"collapse: effective rank {r['z_effective_rank']:.1f} < half of {base['z_effective_rank']:.1f}")
        if r["val_image_mse"] > 1.05 * base["val_image_mse"]:
            why.append(f"image filter: val image MSE {r['val_image_mse']:.5f} > 1.05 x {base['val_image_mse']:.5f}")
        dec[f"lam{l:g}"] = {"passes": not why, "reasons": why}
        if not why:
            passing.append(l)
    acc = {l: res[f"lam{l:g}@{last}"]["freerun_judge_tile_acc_1_100"] for l in passing}
    best = max(acc.values())
    sel = min(l for l in passing if acc[l] >= best - 0.01)
    r = res[f"lam{sel:g}@{last}"]
    gap = lambda x: abs(x["judge_acc_decoded_zhat"] - x["judge_acc_decoded_real_z"])
    g0 = gap(base)
    cond = {
        "selected lambda passed the collapse checks and the 5% image-MSE filter": True,   # selection is among passing
        "(a) lambda > 0": sel > 0,
        "(a) free-run cosine(z-hat, z) up by >= 0.1": r["freerun_cos_zhat_z_1_100"] - base["freerun_cos_zhat_z_1_100"] >= 0.1,
        "(a) judge accuracy on frames decoded from real z up by >= 5 points":
            r["judge_acc_decoded_real_z"] - base["judge_acc_decoded_real_z"] >= 0.05,
        "(a) gap judge acc(decoded z-hat) - acc(decoded real z) shrinks": gap(r) < g0,
        "(b) selected lambda is 0": sel == 0,
        "(b) at lambda = 0 the gap is already <= 5 points": g0 <= 0.05,
    }
    a_ok = all(v for k, v in cond.items() if k.startswith("(a)"))
    b_ok = all(v for k, v in cond.items() if k.startswith("(b)"))
    dec.update(selected=sel, rule="best judge free-run accuracy (validation, all visible tiles, 1-100) at the last "
               "step among passing; within 1 pp the smaller", launch_conditions=cond,
               launch_rule="user 25 Dec: selected lambda passes collapse + 5% image-MSE filter AND ((a) lambda > 0 and "
               "the three conditions hold, or (b) selected lambda = 0 and the lambda = 0 gap is <= 5 points)",
               launch_via="a" if a_ok else ("b" if b_ok else None), launch=a_ok or b_ok)
    return dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/mm_lm_sweep.json")
    ap.add_argument("--steps", default="5000,10000")
    ap.add_argument("--judge", default="runs_mm/judge/judge.pt")
    a = ap.parse_args()
    steps = [int(s) for s in a.steps.split(",")]
    dev = torch.device("cuda")
    man = ds.load_manifest()
    data = ds.TrajData(man["val"], "val", with_oracle=False)
    lab = ds.load_labels(man["val"], "val", keys=("vis", "layout", "targets_pos", "targets_vec"))
    judge = Judge().to(dev).eval()
    jk = torch.load(a.judge, map_location=dev, weights_only=False)
    assert jk["manifest"] == man["sha256"]
    judge.load_state_dict(jk["model"])
    for p in judge.parameters():
        p.requires_grad_(False)
    res = json.load(open(a.out))["results"] if os.path.exists(a.out) else {}
    for d in sorted(glob.glob(os.path.join(a.root, "lam*"))):
        lm = float(re.sub("^lam", "", os.path.basename(d)))
        for st in steps:
            key = f"lam{lm:g}@{st}"
            p = os.path.join(d, "mm_A_s0", f"ckpt_step{st}.pt")
            if key in res or not os.path.exists(p):
                continue
            res[key] = evaluate_ckpt(p, data, lab, judge, dev, lm)
            json.dump({"results": res}, open(a.out, "w"), indent=1)
            print(key, {k: v for k, v in res[key].items() if not isinstance(v, dict)}, flush=True)
    out = {"results": res}
    if all(f"lam{l:g}@{steps[-1]}" in res for l in (0, 0.01, 0.1, 1)):
        out["decision"] = decide(res, steps[-1])
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out.get("decision", {}), indent=1))


if __name__ == "__main__":
    main()
