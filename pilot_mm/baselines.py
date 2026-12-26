"""Approved Memory Maze baselines (REPORT §4.3 choice 7; MEMORY_MAZE_PLAN.md):

1. Constant / zero-memory baselines (CPU, no training):
   - always_free: global majority class over visible tiles
   - static_tile_prior: per-tile (y, x) empirical majority fitted on the frozen 11,100-trajectory training split
   - const_mean_image: empirical training mean image fed into the frozen judge with true pose (blur/no-vision floor)
   Reports all / seen-layout / unseen-layout groups, horizon & seen-age bins, plus class-balanced accuracy.

2. Per-frame autoencoder baseline (GPU training, 3 seeds, 50k steps, 1,536 reconstructed frames/step):
   - Same MMEncoder + MMDecoder as the world models (no predictor, no memory).
   - Measures the pure autoencoder reconstruction ceiling under the frozen judge (blur cost without dynamics).

Usage:
  python -m pilot_mm.baselines constant --out results/mm_baselines_constant.json
  python -m pilot_mm.baselines ae --seed 0 --steps 50000 --out runs_mm/mm_ae_s0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import dataset as ds
from .data import unpack_vis
from .evaluate import AGE_BINS, HBINS, HORIZON, T0S
from .judge import Judge, frame_targets, load_pool
from .models import MMEncoder, MMDecoder, image_mse, param_report
from .oracle import seen_age_freerun
from .test_eval import selected_judge_path
from pilot.train import lr_at


class MMAutoencoder(nn.Module):
    """Per-frame DreamerV2 autoencoder baseline (same encoder + decoder as MMWorldModel, no dynamics)."""

    def __init__(self):
        super().__init__()
        self.encoder = MMEncoder()
        self.decoder = MMDecoder()

    def forward(self, img):
        z = self.encoder(img)
        return self.decoder(z), z


def fit_tile_prior(man=None):
    """Empirical per-tile wall probability [81] and thresholded bool prediction from the frozen training split."""
    man = man or ds.load_manifest()
    tr = ds.load_labels(man["train"], "train", keys=("layout",))
    prob = (tr["layout"] == 0).reshape(-1, 81).mean(axis=0)
    return prob, (prob >= 0.5)


def eval_constant_baselines(man=None, judge_path=None, judge_episodes=100, dev="cpu"):
    """Exact always-free & static-tile-prior baselines across all 1,000 eval episodes (all / seen / unseen),
    plus frozen-judge accuracy on the constant training-pool mean image (first `judge_episodes` episodes)."""
    man = man or ds.load_manifest()
    tile_prob, tile_pred = fit_tile_prior(man)
    groups = json.load(open("data_mm/9x9/eval_layout_groups.json"))
    names = man["eval"]
    pos = {n: i for i, n in enumerate(names)}
    lab = ds.load_labels(names, "eval", keys=("vis", "layout", "agent_pos", "agent_dir", "targets_pos", "targets_vec"))

    def score_indices(indices):
        keys = ["all", "never", "seen"] + [f"age_{a}_{b}" for a, b in AGE_BINS]
        st = {k: {"n": 0, "wall": 0, "prior_ok": 0, "prior_tp": 0, "prior_tn": 0} for k in keys}
        for i in indices:
            vis = unpack_vis(lab["vis"][i]).reshape(-1, 81)
            wall = (lab["layout"][i].reshape(81) == 0)
            p_ok = (tile_pred == wall)
            p_tp = (tile_pred & wall)
            p_tn = ((~tile_pred) & (~wall))
            for s0 in T0S:
                ag = seen_age_freerun(vis, s0, HORIZON)
                v = vis[s0:s0 + HORIZON]
                w = np.broadcast_to(wall[None, :], v.shape)
                ok = np.broadcast_to(p_ok[None, :], v.shape)
                tp = np.broadcast_to(p_tp[None, :], v.shape)
                tn = np.broadcast_to(p_tn[None, :], v.shape)

                def add(k, m):
                    s = st[k]
                    s["n"] += int(m.sum())
                    s["wall"] += int((w & m).sum())
                    s["prior_ok"] += int((ok & m).sum())
                    s["prior_tp"] += int((tp & m).sum())
                    s["prior_tn"] += int((tn & m).sum())

                add("all", v)
                add("never", v & (ag == -2))
                seen = v & (ag > 0)
                add("seen", seen)
                for alo, ahi in AGE_BINS:
                    add(f"age_{alo}_{ahi}", seen & (ag >= alo) & (ag <= ahi))
        out = {}
        for k, s in st.items():
            n = max(s["n"], 1)
            nw = max(s["wall"], 1)
            nf = max(s["n"] - s["wall"], 1)
            wr = s["prior_tp"] / nw
            fr = s["prior_tn"] / nf
            out[k] = {
                "n": s["n"],
                "wall_frac": s["wall"] / n,
                "always_free_acc": 1.0 - s["wall"] / n,
                "tile_prior_acc": s["prior_ok"] / n,
                "tile_prior_wall_rec": wr,
                "tile_prior_free_rec": fr,
                "tile_prior_bal_acc": 0.5 * (wr + fr),
            }
        return out

    seen_idx = sorted(pos[n] for n in groups["seen"])
    unseen_idx = sorted(pos[n] for n in groups["unseen"])
    all_idx = list(range(len(names)))
    res = {
        "n_tiles_prior_wall": int(tile_pred.sum()),
        "tile_wall_prob_range": [float(tile_prob.min()), float(tile_prob.max())],
        "all": score_indices(all_idx),
        "seen": score_indices(seen_idx),
        "unseen": score_indices(unseen_idx),
    }

    jpath = judge_path or selected_judge_path()
    if os.path.exists(jpath) and judge_episodes > 0:
        device = torch.device(dev)
        jk = torch.load(jpath, map_location=device, weights_only=False)
        judge = Judge().to(device).eval()
        judge.load_state_dict(jk["model"])
        timg, _, _ = load_pool("train", device)
        mean_img = torch.from_numpy(np.asarray(timg[:4096], dtype=np.float32).mean(axis=0) / 255.0).to(device)
        mean_batch = mean_img[None].expand(HORIZON, -1, -1, -1)
        tot_ok = tot_n = tot_tp = tot_w = tot_tn = tot_f = 0
        with torch.no_grad():
            for i in range(min(judge_episodes, len(names))):
                vis = unpack_vis(lab["vis"][i]).reshape(-1, 81)
                wall, vis_b, _, _ = frame_targets(
                    np.repeat(lab["layout"][i][None], vis.shape[0], 0), vis,
                    lab["targets_pos"][i], lab["targets_vec"][i],
                )
                pose = torch.from_numpy(
                    np.concatenate([lab["agent_pos"][i], lab["agent_dir"][i]], -1).astype(np.float32)
                ).to(device)
                for s0 in T0S:
                    lw = judge(mean_batch, pose[s0:s0 + HORIZON])[0].cpu().numpy() > 0
                    w = wall[s0:s0 + HORIZON]
                    v = vis_b[s0:s0 + HORIZON]
                    tot_ok += int(((lw == w) & v).sum())
                    tot_n += int(v.sum())
                    tot_tp += int((lw & w & v).sum())
                    tot_w += int((w & v).sum())
                    tot_tn += int(((~lw) & (~w) & v).sum())
                    tot_f += int(((~w) & v).sum())
        wr = tot_tp / max(tot_w, 1)
        fr = tot_tn / max(tot_f, 1)
        res["const_mean_image_judge"] = {
            "judge": jpath,
            "n_episodes": min(judge_episodes, len(names)),
            "tile_acc": tot_ok / max(tot_n, 1),
            "wall_rec": wr,
            "free_rec": fr,
            "bal_acc": 0.5 * (wr + fr),
        }
    return res


def train_ae(seed=0, steps=50000, out="runs_mm/mm_ae_s0", frames_per_step=1536, lr=3e-4):
    """Train the approved per-frame autoencoder baseline (1,536 frames/step, matching world-model decoded budget)."""
    dev = torch.device("cuda")
    man = ds.load_manifest()
    os.makedirs(out, exist_ok=True)
    timg, _, _ = load_pool("train", dev)
    vimg, _, _ = load_pool("val", dev)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MMAutoencoder().to(dev)
    R = dict(lr=lr, warmup=1000, min_lr_frac=0.1, weight_decay=0.05, betas=(0.9, 0.95), grad_clip=1.0)
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": R["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=R["lr"], betas=R["betas"])
    rng = np.random.default_rng(seed)
    logf = open(os.path.join(out, "train_log.jsonl"), "a")
    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, R)
        idx = np.sort(rng.choice(timg.shape[0], frames_per_step, replace=False))
        x = torch.from_numpy(np.ascontiguousarray(timg[idx])).to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, _ = model(x)
            loss = image_mse(rec, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), R["grad_clip"])
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                vx = torch.from_numpy(np.ascontiguousarray(vimg[:2048])).to(dev)
                vrec, _ = model(vx)
                vloss = image_mse(vrec, vx).item()
            model.train()
            logf.write(json.dumps({"step": step, "loss": loss.item(), "val_mse": vloss, "sec": time.time() - t0}) + "\n")
            logf.flush()
    torch.save({"model": model.state_dict(), "steps": steps, "seed": seed, "manifest": man["sha256"]},
               os.path.join(out, "ckpt_final.pt"))
    json.dump({"train_seconds": time.time() - t0, "params": sum(p.numel() for p in model.parameters())},
              open(os.path.join(out, "train_done.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["constant", "ae"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--judge_episodes", type=int, default=100)
    ap.add_argument("--dev", default="cpu")
    a = ap.parse_args()
    if a.cmd == "constant":
        res = eval_constant_baselines(judge_episodes=a.judge_episodes, dev=a.dev)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)
        print(json.dumps({"all_always_free": round(100 * res["all"]["all"]["always_free_acc"], 2),
                          "all_tile_prior": round(100 * res["all"]["all"]["tile_prior_acc"], 2),
                          "const_mean_img_judge": res.get("const_mean_image_judge")}, indent=2))
    else:
        train_ae(seed=a.seed, steps=a.steps, out=a.out)


if __name__ == "__main__":
    main()
