"""Shared pixel-space judge (main metric) and its frame pools.

Judge (REPORT 4.3 choices 2-4, approved): CNN with the world-model encoder's layout (4 conv 4x4 stride 2,
32-64-128-256, ELU), flatten, concat agent_pos (scaled to [-1, 1]) + agent_dir, MLP 2x512 (LayerNorm, ELU).
Outputs per frame: wall/free logit for each of the 81 tiles (loss only on ray-cast-visible tiles), object-in-view
logit for each of the 3 objects (in view = its tile is ray-cast visible), agent-centred position (targets_vec,
tile units; MSE only when in view). Adam 3e-4, batch 256 frames, 20k steps. One judge, one seed, frozen after.

Frame pools: frames sampled uniformly over (trajectory, step) are read from a pool of P frames per trajectory
written once to a uint8 memmap (decoding a 12 MB trajectory per sampled frame is too slow). Pool steps are drawn
uniformly per trajectory with a fixed seed.
python -m pilot_mm.judge pool --split train|val|eval [--per_traj 64]
python -m pilot_mm.judge train [--steps 20000]
python -m pilot_mm.judge time        (timing test only: 50 steps on random data)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ROOT, unpack_vis
from . import dataset as ds

POOL_DIR = os.path.join(ROOT, "pools")
MAZE = 9.0


class Judge(nn.Module):
    def __init__(self, depth=32, hid=512):
        super().__init__()
        c = [3, depth, 2 * depth, 4 * depth, 8 * depth]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(c[i], c[i + 1], 4, stride=2), nn.ELU()]
        self.conv = nn.Sequential(*layers)
        self.mlp = nn.Sequential(nn.Linear(8 * depth * 4 + 4, hid), nn.LayerNorm(hid), nn.ELU(),
                                 nn.Linear(hid, hid), nn.LayerNorm(hid), nn.ELU())
        self.out = nn.Linear(hid, 81 + 3 + 6)

    def forward(self, img, pose):
        """img [B,64,64,3] uint8 or float in [0,1]; pose [B,4] (x, y, dx, dy) -> (wall [B,81], obj [B,3], vec [B,3,2])."""
        x = img.permute(0, 3, 1, 2).float()
        x = (x / 255.0 if img.dtype == torch.uint8 else x) - 0.5
        p = torch.cat([pose[:, :2] / MAZE * 2 - 1, pose[:, 2:]], -1).float()
        o = self.out(self.mlp(torch.cat([self.conv(x).flatten(1), p], -1)))
        return o[:, :81], o[:, 81:84], o[:, 84:].reshape(-1, 3, 2)


def frame_targets(layout, vis, targets_pos, targets_vec):
    """Per frame: wall [..,81] (1 = wall), vis [..,81] bool, obj_in_view [..,3] bool, vec [..,3,2].
    layout [..,9,9] (1 free), vis [..,81] bool, targets_pos/vec [..,3,2] (x, y) tile units."""
    wall = (layout.reshape(*layout.shape[:-2], 81) == 0)
    tx = np.clip(np.floor(targets_pos[..., 0]).astype(np.int64), 0, 8)
    ty = np.clip(np.floor(targets_pos[..., 1]).astype(np.int64), 0, 8)
    tile = ty * 9 + tx                                                   # layout is indexed [y, x]
    obj = np.take_along_axis(vis, tile, axis=-1)
    return wall, vis, obj, targets_vec


def judge_loss(j, img, pose, wall, vis, obj, vec):
    lw, lo, lv = j(img, pose)
    m = vis.float()
    l_wall = (F.binary_cross_entropy_with_logits(lw.float(), wall.float(), reduction="none") * m).sum() / m.sum().clamp(min=1)
    l_obj = F.binary_cross_entropy_with_logits(lo.float(), obj.float())
    om = obj.float()[..., None]
    l_vec = (((lv.float() - vec.float()) ** 2) * om).sum() / (2 * om.sum()).clamp(min=1)
    return l_wall + l_obj + l_vec, {"l_wall": l_wall.item(), "l_obj": l_obj.item(), "l_vec": l_vec.item()}


@torch.no_grad()
def judge_scores(j, img, pose, wall, vis, obj, vec):
    """Accuracy sums: wall/free on visible tiles, object presence, position MSE on present objects."""
    lw, lo, lv = j(img, pose)
    pw = lw > 0
    return {"tile_correct": ((pw == wall) & vis).sum().item(), "tile_n": vis.sum().item(),
            "obj_correct": ((lo > 0) == obj).sum().item(), "obj_n": obj.numel(),
            "vec_se": (((lv - vec) ** 2).sum(-1) * obj).sum().item(), "vec_n": obj.sum().item()}


# ------------------------------------------------------------------ frame pools
def _pool_one(job):
    path, steps = job
    with np.load(path) as d:
        return d["image"][steps]


def build_pool(split, names, per_traj=64, workers=4, seed=0):
    """Writes POOL_DIR/{split}_img.u8 (memmap [N,64,64,3]) + {split}_meta.npz (traj index, step, targets)."""
    os.makedirs(POOL_DIR, exist_ok=True)
    lab = ds.load_labels(names, "eval" if split == "eval" else "train",
                         keys=("agent_pos", "agent_dir", "vis", "layout", "targets_pos", "targets_vec"))
    T = lab["vis"].shape[1]
    rng = np.random.default_rng([seed, {"train": 0, "val": 1, "eval": 2}[split]])
    lo = 500 if split == "eval" else 0                       # eval: ceiling on the scored steps 500-1000
    steps = np.stack([np.sort(rng.choice(np.arange(lo, T), per_traj, replace=False)) for _ in names])
    N = len(names) * per_traj
    img_path = os.path.join(POOL_DIR, f"{split}_img.u8")
    mm = np.lib.format.open_memmap(img_path + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(N, 64, 64, 3))
    d = os.path.join(ROOT, "eval" if split == "eval" else "train")
    t0 = time.time()
    with Pool(workers) as p:
        for i, fr in enumerate(p.imap(_pool_one, [(os.path.join(d, n), steps[i]) for i, n in enumerate(names)], chunksize=4)):
            mm[i * per_traj:(i + 1) * per_traj] = fr
            if (i + 1) % 1000 == 0:
                print(f"[pool {split}] {i + 1}/{len(names)} ({time.time() - t0:.0f}s)", flush=True)
    mm.flush()
    del mm
    os.replace(img_path + ".tmp.npy", img_path + ".npy")
    ti = np.repeat(np.arange(len(names)), per_traj)
    st = steps.reshape(-1)
    vis = unpack_vis(lab["vis"][ti, st]).reshape(N, 81)
    wall, vis, obj, vec = frame_targets(lab["layout"][ti], vis, lab["targets_pos"][ti, st], lab["targets_vec"][ti, st])
    pose = np.concatenate([lab["agent_pos"][ti, st], lab["agent_dir"][ti, st]], -1).astype(np.float32)
    np.savez(os.path.join(POOL_DIR, f"{split}_meta.npz"), names=np.array(names), traj=ti, step=st, pose=pose,
             wall=wall, vis=vis, obj=obj, vec=vec.astype(np.float32))
    print(json.dumps({"split": split, "frames": N, "seconds": round(time.time() - t0)}), flush=True)


def load_pool(split, dev):
    img = np.load(os.path.join(POOL_DIR, f"{split}_img.u8.npy"), mmap_mode="r")
    m = np.load(os.path.join(POOL_DIR, f"{split}_meta.npz"))
    meta = {k: torch.from_numpy(m[k]).to(dev) for k in ("pose", "wall", "vis", "obj", "vec")}
    return img, meta, list(m["names"])


def pool_batch(img, meta, idx, dev):
    idx = np.sort(idx)
    x = torch.from_numpy(np.ascontiguousarray(img[idx])).to(dev, non_blocking=True)
    it = torch.from_numpy(idx).to(dev)
    return x, {k: v[it] for k, v in meta.items()}


@torch.no_grad()
def evaluate_pool(j, img, meta, dev, bs=1024):
    tot = {}
    for a in range(0, img.shape[0], bs):
        x, m = pool_batch(img, meta, np.arange(a, min(a + bs, img.shape[0])), dev)
        for k, v in judge_scores(j, x, m["pose"], m["wall"], m["vis"], m["obj"], m["vec"]).items():
            tot[k] = tot.get(k, 0) + v
    return {"tile_acc": tot["tile_correct"] / tot["tile_n"], "obj_acc": tot["obj_correct"] / tot["obj_n"],
            "vec_mse": tot["vec_se"] / max(1, tot["vec_n"])}


def plateaued(hist, window=5000, min_gain_per_1k=0.001):
    """User rule (25 Dec): stop when validation tile accuracy on real frames gains less than 0.1 points per 1,000
    steps over the last 5,000 steps. hist: list of (step, tile_acc), in order."""
    if not hist or hist[-1][0] < window:
        return False
    d = dict(hist)
    s = hist[-1][0]
    return (s - window) in d and (d[s] - d[s - window]) < min_gain_per_1k * window / 1000


def train_judge(steps=20000, bs=256, out="runs_mm/judge", seed=0, eval_every=1000, dev=None, plateau=False):
    """plateau=True: train until `plateaued` (validation real frames only) or `steps` (the maximum)."""
    dev = dev or torch.device("cuda")
    man = ds.load_manifest()
    os.makedirs(out, exist_ok=True)
    timg, tmeta, tnames = load_pool("train", dev)
    vimg, vmeta, vnames = load_pool("val", dev)
    assert set(tnames) <= set(man["train"]) and not set(tnames) & set(man["val"]) and set(vnames) <= set(man["val"])
    torch.manual_seed(seed)
    j = Judge().to(dev)
    opt = torch.optim.Adam(j.parameters(), lr=3e-4)
    rng = np.random.default_rng(seed)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time()
    hist = []
    for step in range(steps):
        x, m = pool_batch(timg, tmeta, rng.choice(timg.shape[0], bs, replace=False), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss, lg = judge_loss(j, x, m["pose"], m["wall"], m["vis"], m["obj"], m["vec"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % eval_every == 0:
            j.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v = evaluate_pool(j, vimg, vmeta, dev)
            j.train()
            logf.write(json.dumps({"step": step + 1, "loss": loss.item(), **lg, "val": v, "sec": time.time() - t0}) + "\n")
            logf.flush()
            hist.append((step + 1, v["tile_acc"]))
            if plateau and plateaued(hist):
                break
    done = step + 1
    torch.save({"model": j.state_dict(), "steps": done, "manifest": man["sha256"], "plateau": plateau,
                "plateau_reached": bool(plateau and plateaued(hist))}, os.path.join(out, "judge.pt"))
    print(f"judge trained {done} steps; plateau reached: {bool(plateau and plateaued(hist))}", flush=True)


def time_judge(steps=50, bs=256):
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    j = Judge().to(dev)
    opt = torch.optim.Adam(j.parameters(), lr=3e-4)
    x = torch.randint(0, 256, (bs, 64, 64, 3), dtype=torch.uint8, device=dev)
    pose = torch.rand(bs, 4, device=dev)
    wall = torch.rand(bs, 81, device=dev) > 0.5
    vis = torch.rand(bs, 81, device=dev) > 0.7
    obj = torch.rand(bs, 3, device=dev) > 0.5
    vec = torch.randn(bs, 3, 2, device=dev)
    for i in range(steps + 5):
        if i == 5:
            torch.cuda.synchronize()
            t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = judge_loss(j, x, pose, wall, vis, obj, vec)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return {"judge_params": sum(p.numel() for p in j.parameters()), "gpu_s_per_step": (time.time() - t) / steps,
            "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2 ** 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "train", "time"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--per_traj", type=int, default=64)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs_mm/judge")
    ap.add_argument("--plateau", action="store_true", help="train to the plateau rule; --steps is the maximum")
    a = ap.parse_args()
    if a.cmd == "pool":
        man = ds.load_manifest()
        build_pool(a.split, man[a.split], a.per_traj, a.workers)
    elif a.cmd == "train":
        train_judge(a.steps, out=a.out, plateau=a.plateau)
    else:
        print(json.dumps(time_judge()))


if __name__ == "__main__":
    main()
