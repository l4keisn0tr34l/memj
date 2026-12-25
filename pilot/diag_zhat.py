"""Evaluation-only: gap between predicted latents z-hat = head(h_t) and encoder latents z = enc(o_{t+1}),
for the decoder-version grid runs (one-step, teacher-forced, test segment). No training.

Reports cosine similarity and L2 distance between z-hat and z of the same frame, scaled by the L2 distance
between latents of different frames and of consecutive frames; and how well the trained decoder reads the
REAL latent z (it was only ever trained on z-hat): cell accuracy of decoder(z_{t+1}) vs decoder(z-hat).
Usage: CUDA_VISIBLE_DEVICES="" python -m pilot.diag_zhat runs/dec_revisit_*_s*
"""
from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F

from .evaluate import PREFIX
from .models import WorldModel
from .train import load_split


@torch.no_grad()
def zhat_gap(model, test, n_eps=100, every=5, seed=0):
    dev = test["act"].device
    O, A, P, OI = (test[k][:n_eps] for k in ("obs", "act", "pose", "oracle_idx"))
    n, T = A.shape
    H = model.encoder(O).float()
    ts = torch.arange(PREFIX - 1, T - 1, every, device=dev)[None].expand(n, -1)
    gen = torch.Generator(device=dev).manual_seed(seed)
    h, _ = model.predictor.features(H, A, P, ts, OI, gen)
    zhat = model.head(h.float()).float()                                       # [n,M,DZ]
    ar = torch.arange(n, device=dev)[:, None]
    z = H[ar, ts + 1]                                                          # real latent of the target frame
    z_prev = H[ar, ts]                                                         # real latent of the previous frame
    flat = z.reshape(-1, z.shape[-1])
    perm = torch.randperm(flat.shape[0], device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    tgt = O[ar, ts + 1].long()                                                 # [n,M,7,7]
    acc_zhat = (model.decoder(zhat).argmax(-1) == tgt).float().mean().item()
    acc_z = (model.decoder(z).argmax(-1) == tgt).float().mean().item()
    return {
        "cos_zhat_z": F.cosine_similarity(zhat, z, dim=-1).mean().item(),
        "l2_zhat_z": (zhat - z).norm(dim=-1).mean().item(),
        "l2_z_consecutive_frames": (z - z_prev).norm(dim=-1).mean().item(),
        "l2_z_different_frames": (flat - flat[perm]).norm(dim=-1).mean().item(),
        "cos_z_different_frames": F.cosine_similarity(flat, flat[perm], dim=-1).mean().item(),
        "norm_z": z.norm(dim=-1).mean().item(), "norm_zhat": zhat.norm(dim=-1).mean().item(),
        "decoder_cell_acc_on_zhat": acc_zhat, "decoder_cell_acc_on_real_z": acc_z,
        "n_predictions": int(flat.shape[0]),
    }


@torch.no_grad()
def freerun_gap(model, data, n_eps=100, seed=0):
    """Free-running: history = encoded prefix, then the model's own z-hat appended step by step (as in evaluation).
    Compares each z-hat_{s} with the encoder's latent of the real frame o_s, horizons 1-100 after the prefix."""
    dev = data["act"].device
    O, A, P, OI = (data[k][:n_eps] for k in ("obs", "act", "pose", "oracle_idx"))
    n, T = A.shape
    gen = torch.Generator(device=dev).manual_seed(10_000 + seed)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        Z = model.encoder(O).float()                                           # real latents (targets only)
    H = torch.zeros_like(Z)
    H[:, :PREFIX] = Z[:, :PREFIX]
    cos = []
    for t in range(PREFIX - 1, T - 1):
        tt = torch.full((n, 1), t, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z, _, _ = model.predict(H, A, P, tt, OI, gen)
        z = z.float()[:, 0]
        H[:, t + 1] = z
        cos.append(F.cosine_similarity(z, Z[:, t + 1], dim=-1).mean().item())
    c = torch.tensor(cos)
    return {"freerun_cos_zhat_z_1_100": c.mean().item(), "freerun_cos_zhat_z_1_10": c[:10].mean().item(),
            "freerun_cos_zhat_z_51_100": c[50:].mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/diag_zhat.json")
    ap.add_argument("--split", default="test", help="test (as in 4.4) or val")
    ap.add_argument("--freerun", action="store_true", help="also the free-running gap")
    args = ap.parse_args()
    dev = torch.device("cpu")
    torch.set_num_threads(4)
    test = load_split(os.path.join(args.data, f"revisit_{args.split}.npz"), dev)
    out = {}
    for rdir in args.runs:
        m = json.load(open(os.path.join(rdir, "result.json")))["meta"]
        model = WorldModel(m["arch"], m["variant"], W=m["recipe"]["W"], k=m["recipe"]["k"], lm=m.get("lm")).to(dev)
        model.load_state_dict(torch.load(os.path.join(rdir, "ckpt_final.pt"), map_location=dev, weights_only=False)["model"])
        model.eval()
        r = zhat_gap(model, test, seed=m["seed"])
        if args.freerun:
            r.update(freerun_gap(model, test, seed=m["seed"]))
        out[m["name"]] = r
        print(m["name"], json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
