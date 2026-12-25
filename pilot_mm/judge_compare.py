"""Judge selection (user, 25 Dec): compare the 20k judge and the plateau judge on one-step decoded VALIDATION frames
from the lambda = 0 sweep run (A seed 0, 10k snapshot; teacher-forced, not free-run). Keep whichever scores higher
on decoded frames (wall/free accuracy on visible tiles of frames decoded from z-hat). If the plateau judge is better
on real frames but worse on decoded ones, the 20k judge is kept and the case is flagged for the user.
Validation only, never test.

python -m pilot_mm.judge_compare --a runs_mm/judge/judge.pt --b runs_mm/judge_plateau/judge.pt \
    --ckpt runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt
Writes results/mm_judge_compare.json and runs_mm/judge_selected.json ({"path": ...})."""
from __future__ import annotations

import argparse
import json

import torch

from . import dataset as ds
from .evaluate import onestep_eval
from .judge import Judge, evaluate_pool, load_pool
from .models import MMWorldModel


def load_judge(path, dev, man):
    jk = torch.load(path, map_location=dev, weights_only=False)
    assert jk["manifest"] == man["sha256"]
    j = Judge().to(dev).eval()
    j.load_state_dict(jk["model"])
    for p in j.parameters():
        p.requires_grad_(False)
    return j, jk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="runs_mm/judge/judge.pt", help="the 20k judge (kept on a tie)")
    ap.add_argument("--b", default="runs_mm/judge_plateau/judge.pt", help="the plateau judge")
    ap.add_argument("--ckpt", default="runs_mm_sweep/lam0/mm_A_s0/ckpt_step10000.pt")
    ap.add_argument("--lm", type=float, default=0.0)
    ap.add_argument("--out", default="results/mm_judge_compare.json")
    ap.add_argument("--selected", default="runs_mm/judge_selected.json")
    ap.add_argument("--n_traj", type=int, default=500)
    a = ap.parse_args()
    dev = torch.device("cuda")
    man = ds.load_manifest()
    data = ds.TrajData(man["val"], "val", with_oracle=False)
    lab = ds.load_labels(man["val"], "val", keys=("vis", "layout", "targets_pos", "targets_vec"))
    vimg, vmeta, vnames = load_pool("val", dev)
    assert set(vnames) <= set(man["val"])
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    m = MMWorldModel("A", lm=a.lm).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    idx = list(range(min(a.n_traj, len(data))))
    res = {}
    for name, path in (("20k", a.a), ("plateau", a.b)):
        j, jk = load_judge(path, dev, man)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            real = evaluate_pool(j, vimg, vmeta, dev)
        os_ = onestep_eval(m, j, data, lab, idx, dev)
        res[name] = {"path": path, "steps": jk["steps"], "plateau_reached": jk.get("plateau_reached"),
                     "real_frames": real, "onestep_decoded_zhat": os_["tile_all_zhat"],
                     "onestep_decoded_real_z": os_["tile_all_realz"], "onestep": os_}
        print(name, {k: v for k, v in res[name].items() if k != "onestep"}, flush=True)
    A, B = res["20k"], res["plateau"]
    keep = "plateau" if B["onestep_decoded_zhat"] > A["onestep_decoded_zhat"] else "20k"
    flag = B["real_frames"]["tile_acc"] > A["real_frames"]["tile_acc"] and B["onestep_decoded_zhat"] < A["onestep_decoded_zhat"]
    out = {"judges": res, "model": a.ckpt, "val_trajectories": len(idx), "onestep_targets": "frames 501-1000",
           "kept": keep, "flag_plateau_better_real_worse_decoded": bool(flag),
           "rule": "keep the judge with higher wall/free accuracy on one-step decoded (z-hat) validation frames of "
                   "the lambda = 0 sweep run; the 20k judge on a tie"}
    json.dump(out, open(a.out, "w"), indent=1)
    json.dump({"path": res[keep]["path"], "which": keep, "steps": res[keep]["steps"]}, open(a.selected, "w"), indent=1)
    print(f"JUDGE_KEPT {keep} flag={flag}", flush=True)


if __name__ == "__main__":
    main()
