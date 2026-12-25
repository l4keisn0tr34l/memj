"""Evaluation-only: how peaked are learned retrieval scores? (B vs B without pose; teacher-forced, test segment)

For each target step, over all valid candidates (j <= t-W): normalised entropy of softmax(scores)
(1.0 = uniform), normalised entropy of the weights over the k selected items (1.0 = uniform over the k),
and the score standard deviation across candidates. CPU. Writes results/diag_scores.json.
Usage: CUDA_VISIBLE_DEVICES="" python -m pilot.diag_scores runs/dec_revisit_B_s0 runs_followup/dec_revisit_Bc_s0 ...
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from .evaluate import PREFIX
from .models import WorldModel, _gather_t
from .train import load_split


@torch.no_grad()
def score_stats(model, test, n_eps=100, every=5):
    pr = model.predictor
    dev = test["act"].device
    O, A, P = (test[k][:n_eps] for k in ("obs", "act", "pose"))
    n, T = A.shape
    H = model.encoder(O).float()
    X = pr.emb(H, A, P)
    t = torch.arange(PREFIX - 1, T - 1, every, device=dev)[None].expand(n, -1)
    if pr.retrieval == "learned":
        q = pr.qnet(_gather_t(X, t)); key = pr.knet(pr.mem_z(H) + pr.emb.pose(P))
    elif pr.retrieval == "learned_content":
        q = pr.qnet(pr.emb.z(_gather_t(H, t)) + pr.emb.a(_gather_t(A, t).long())); key = pr.knet(pr.mem_z(H))
    else:
        raise ValueError(pr.retrieval)
    scores = torch.einsum("nmd,ntd->nmt", q, key).float() / math.sqrt(pr.dq)
    j = torch.arange(T, device=dev)
    cand = j[None, None, :] <= (t - pr.W)[..., None]
    s = scores.masked_fill(~cand, float("-inf"))
    p = torch.softmax(s, -1)
    ncand = cand.sum(-1).float()
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
    ent_norm = (ent / torch.log(ncand)).mean().item()
    vals, _ = s.topk(pr.k, -1)
    w = torch.softmax(vals, -1)
    ent_k = (-(w * torch.log(w.clamp_min(1e-30))).sum(-1) / math.log(pr.k)).mean().item()
    sm = s.masked_fill(~cand, 0.0)
    mean = sm.sum(-1) / ncand
    std = (((sm - mean[..., None]) ** 2) * cand).sum(-1).div(ncand).sqrt().mean().item()
    top1 = p.max(-1).values.mean().item()
    return {"entropy_all_candidates_normalised": ent_norm, "entropy_selected_k_normalised": ent_k,
            "score_std_across_candidates": std, "mean_top1_prob": top1,
            "mean_n_candidates": ncand.mean().item(), "uniform_top1_prob": (1 / ncand).mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/diag_scores.json")
    a = ap.parse_args()
    dev = torch.device("cpu"); torch.set_num_threads(4)
    test = load_split(os.path.join(a.data, "revisit_test.npz"), dev)
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for rdir in a.runs:
        m = json.load(open(os.path.join(rdir, "result.json")))["meta"]
        model = WorldModel(m["arch"], m["variant"], W=m["recipe"]["W"], k=m["recipe"]["k"], lm=m.get("lm")).to(dev)
        model.load_state_dict(torch.load(os.path.join(rdir, "ckpt_final.pt"), map_location=dev, weights_only=False)["model"])
        model.eval()
        r = score_stats(model, test)
        out[m["name"]] = r
        print(m["name"], json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
