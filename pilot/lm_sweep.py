"""Grid latent-matching lambda sweep: checks and selection (user-approved 25 Dec). VALIDATION episodes only
(data/revisit_val.npz, 200 episodes); the test episodes are never used here.

For each lambda in {0, 0.1, 1, 10} (A, seed 0, full 15k schedule stopped at 10k), at 5k and 10k:
- z-hat vs z gap: cosine, L2, decoder cell accuracy on real z vs on z-hat (one-step, teacher-forced);
- collapse: mean per-dimension std of z across frames, effective rank of z over 2,048 frames
  (exp of the entropy of the normalised singular values);
- validation free-run accuracy, all in-map cells, horizons 1-100 (the selection metric; at 10k);
- validation cross-entropy (teacher-forced loss_tf of the training log's validation pass).
Rules: reject if std or effective rank < half of lambda = 0's at the same step; reject if validation CE at 10k
> 5% above lambda = 0's; select the best free-run accuracy at 10k; within 1 pp, the smaller lambda.
Stop rule (user): if no lambda that passes the checks clearly shrinks the gap, report before the 14 runs.

Usage: python -m pilot.lm_sweep runs_lm_sweep [--out results/lm_sweep.json]
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .diag_zhat import freerun_gap, zhat_gap
from .evaluate import evaluate_run
from .models import WorldModel
from .train import RECIPE, load_split

LAMBDAS = [0.0, 0.1, 1.0, 10.0]
STEPS = [5000, 10000]


def lam_dir(root, lam):
    return os.path.join(root, f"lam{lam:g}", "dec_revisit_A_s0")


@torch.no_grad()
def collapse_stats(model, val, n=2048):
    O = val["obs"][:, :: 10].reshape(-1, *val["obs"].shape[2:])[:n]
    z = model.encoder(O).float()
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    erank = torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()).item()
    return {"z_std_per_dim": z.std(0).mean().item(), "z_effective_rank": erank}


def val_ce(rdir, step):
    for line in open(os.path.join(rdir, "train_log.jsonl")):
        d = json.loads(line)
        if d.get("step") == step and "val" in d:
            return d["val"]["loss_tf"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/lm_sweep.json")
    ap.add_argument("--steps", default="5000,10000", help="testing only")
    a = ap.parse_args()
    global STEPS
    STEPS = [int(x) for x in a.steps.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = load_split(os.path.join(a.data, "revisit_val.npz"), dev)
    res = {}
    for lam in LAMBDAS:
        rdir = lam_dir(a.root, lam)
        for step in STEPS:
            ck = os.path.join(rdir, f"ckpt_step{step}.pt")
            if not os.path.exists(ck):
                continue
            model = WorldModel("dec", "A", W=RECIPE["W"], k=RECIPE["k"], lm=lam).to(dev)
            model.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["model"])
            model.eval()
            r = {"lambda": lam, "step": step, **zhat_gap(model, val, seed=0), **freerun_gap(model, val, seed=0),
                 **collapse_stats(model, val),
                 "val_ce": val_ce(rdir, step)}
            ev = evaluate_run(model, None, val, seed=0)
            r["val_freerun_all_1_100"] = ev["free_running"]["bins"]["1-100"]["all"]
            r["val_freerun_memory_1_100"] = ev["free_running"]["bins"]["1-100"]["memory"]
            res[f"lam{lam:g}@{step}"] = r
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    # decision at 10k
    dec = {}
    b = res.get(f"lam0@{STEPS[-1]}")
    if b:
        for lam in LAMBDAS[1:]:
            r = res.get(f"lam{lam:g}@{STEPS[-1]}")
            if not r:
                continue
            why = []
            for k in ("z_std_per_dim", "z_effective_rank"):
                if r[k] < 0.5 * b[k]:
                    why.append(f"collapse: {k} {r[k]:.3g} < half of lambda=0's {b[k]:.3g}")
            if r["val_ce"] is not None and b["val_ce"] is not None and r["val_ce"] > 1.05 * b["val_ce"]:
                why.append(f"image filter: val CE {r['val_ce']:.4f} > 1.05 x {b['val_ce']:.4f}")
            dec[f"lam{lam:g}"] = {"passes": not why, "reasons": why}
        dec["lam0"] = {"passes": True, "reasons": []}
        ok = [lam for lam in LAMBDAS if dec.get(f"lam{lam:g}", {}).get("passes")]
        best = max(ok, key=lambda l: res[f"lam{l:g}@{STEPS[-1]}"]["val_freerun_all_1_100"])
        top = res[f"lam{best:g}@{STEPS[-1]}"]["val_freerun_all_1_100"]
        near = [l for l in ok if top - res[f"lam{l:g}@{STEPS[-1]}"]["val_freerun_all_1_100"] <= 0.01]
        dec["selected"] = min(near)
        dec["rule"] = "best validation free-run accuracy (all in-map, 1-100) at 10k among passing; within 1 pp the smaller"
        # launch rule (user, 25 Dec): all must hold at 10k against lambda = 0, else stop and report
        sel, r0 = dec["selected"], b
        rs = res[f"lam{sel:g}@{STEPS[-1]}"]
        gap = lambda r: r["decoder_cell_acc_on_zhat"] - r["decoder_cell_acc_on_real_z"]
        conds = {
            "selected lambda > 0 and passed the collapse and image checks": sel > 0 and dec[f"lam{sel:g}"]["passes"],
            "free-run cosine(z-hat, z) up by >= 0.1": rs["freerun_cos_zhat_z_1_100"] - r0["freerun_cos_zhat_z_1_100"] >= 0.1,
            "decoder accuracy on real z up by >= 5 points": rs["decoder_cell_acc_on_real_z"] - r0["decoder_cell_acc_on_real_z"] >= 0.05,
            "gap decoder acc(z-hat) - acc(real z) shrinks": abs(gap(rs)) < abs(gap(r0)),
        }
        dec["launch_conditions"] = conds
        dec["launch"] = all(conds.values())
    json.dump({"results": res, "decision": dec}, open(a.out, "w"), indent=1)
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
