"""Evaluation-only diagnostics for the JEPA-style / JEDI-like runs (no training).

(a) online vs target encoder: for the same real observations, cosine similarity and L2 distance between
    online-encoder and target-encoder latents, compared with the distance between latents of different
    observations (so the raw distance has a scale).
(d) JEDI only: latent-level spread of the 8 samples for one-step (teacher-forced) predictions, compared
    with the distance from a sample to the real target latent and with the distance between different
    observations.
Writes results/diag_latent.json. Usage: python -m pilot.diag_latent runs/jepa_* runs/jedi_*
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F

from .evaluate import PREFIX
from .models import DZ, WorldModel
from .train import load_split


@torch.no_grad()
def encoder_gap(model, obs, gen):
    zo = model.encoder(obs).float()
    zt = model.target_encoder(obs).float()
    perm = torch.randperm(obs.shape[0], device=obs.device, generator=gen)
    return {
        "cos_online_target": F.cosine_similarity(zo, zt, dim=-1).mean().item(),
        "l2_online_target": (zo - zt).norm(dim=-1).mean().item(),
        "l2_between_different_obs_target": (zt - zt[perm]).norm(dim=-1).mean().item(),
        "cos_between_different_obs_target": F.cosine_similarity(zt, zt[perm], dim=-1).mean().item(),
        "latent_norm_target": zt.norm(dim=-1).mean().item(),
    }


@torch.no_grad()
def jedi_spread(model, test, n_eps=100, S=8, seed=0):
    dev = test["act"].device
    O, A, P, OI = (test[k][:n_eps] for k in ("obs", "act", "pose", "oracle_idx"))
    n, T = A.shape
    H = model.encoder(O).float()
    Ht = model.target_encoder(O).float()
    ts = torch.arange(PREFIX - 1, T - 1, 10, device=dev)[None].expand(n, -1)
    gen = torch.Generator(device=dev).manual_seed(10_000 + seed)
    ngen = torch.Generator(device=dev).manual_seed(20_000 + seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, _ = model.predictor.features(H, A, P, ts, OI, gen)
    h = h.float()
    samples = torch.stack([model.ddim_sample(h, torch.randn((*h.shape[:-1], DZ), device=dev, generator=ngen))
                           for _ in range(S)], 2)                                   # [n,M,S,DZ]
    target = Ht[torch.arange(n, device=dev)[:, None], ts + 1]                       # [n,M,DZ]
    d_pair = torch.cdist(samples.reshape(-1, S, DZ), samples.reshape(-1, S, DZ))    # [nM,S,S]
    iu = torch.triu_indices(S, S, 1)
    pair = d_pair[:, iu[0], iu[1]].mean().item()
    to_target = (samples - target[:, :, None]).norm(dim=-1).mean().item()
    mean_to_target = (samples.mean(2) - target).norm(dim=-1).mean().item()
    flat = target.reshape(-1, DZ)
    perm = torch.randperm(flat.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    diff_obs = (flat - flat[perm]).norm(dim=-1).mean().item()
    return {"mean_pairwise_l2_between_samples": pair, "mean_l2_sample_to_target": to_target,
            "l2_sample_mean_to_target": mean_to_target, "l2_between_different_obs": diff_obs,
            "n_predictions": int(flat.shape[0]), "samples": S, "mode": "teacher_forced one-step"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/diag_latent.json")
    args = ap.parse_args()
    dev = torch.device("cuda")
    test = load_split(os.path.join(args.data, "revisit_test.npz"), dev)
    obs = test["obs"][:, PREFIX:].reshape(-1, 7, 7)            # real test-segment observations
    out = {}
    for rdir in args.runs:
        m = json.load(open(os.path.join(rdir, "result.json")))["meta"]
        model = WorldModel(m["arch"], m["variant"], W=m["recipe"]["W"], k=m["recipe"]["k"], lm=m.get("lm")).to(dev)
        model.load_state_dict(torch.load(os.path.join(rdir, "ckpt_final.pt"), map_location=dev, weights_only=False)["model"])
        model.eval()
        gen = torch.Generator(device=dev).manual_seed(0)
        r = {"encoder_gap": encoder_gap(model, obs, gen)}
        if m["arch"] == "jedi":
            r["jedi_spread"] = jedi_spread(model, test, seed=m["seed"])
        out[m["name"]] = r
        print(m["name"], json.dumps(r), flush=True)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
