"""Approved Memory Maze probes (REPORT §4.3 choices 5-6; MEMORY_MAZE_PLAN.md; user 26-28 Dec):

1. z-probe (secondary metric, blur-free):
   - Same MLP layout and targets as Judge (wall/free on visible tiles, object presence, targets_vec),
     but takes frozen encoder latent z [B, DZ] + pose [B, 4] instead of pixels.
   - Trained on real training frames' frozen encoder latents (from train frame pool, excluding val);
     evaluated on predicted z-hat during free-run (t0 = 500..900).

2. Official Memory Maze offline map probe (fixed separate-MLP design, fixed step budget):
   Matched to the Memory Maze paper offline probing protocol (arXiv:2210.13383, Sec. 2.3 & Table `hparams_probe`)
   and verified against official `jurgisp/pydreamer` source where the paper is silent:
     - Architecture: TWO separate 4-hidden-layer x 1024 MLPs with LayerNorm (eps=1e-3) + ELU activation
       (paper Sec. 2.3 & Table `hparams_probe`: 4x1024 LN eps=1e-3 + ELU; separate Walls vs Objects probes;
       matches `pydreamer/models/probes.py:15-21` separate `MapProbeHead` and `GoalsProbe`).
     - Walls loss: summed BCE over all 81 binary cells, averaged over batch (`maze_layout` is 2-class binary
       per paper Table `dataset_keys`; mathematically identical to `pydreamer/models/decoders.py:220-225`
       `CatImageDecoder.loss` `loss.sum(dim=[-1, -2])`).
     - Object loss: `0.5 * ((pred - targets_vec) ** 2).sum(dim=(-1, -2)).mean()` (`pydreamer/models/decoders.py:302-309`
       `DenseNormalDecoder.loss`), evaluated via mean per-object squared Euclidean distance (`probes.py:113-115`).
     - Optimizer: `Adam(lr=3e-4, eps=1e-5)` (explicitly specified in paper Table `hparams_probe`).
     - Pose input:
         * WallsProbe always concatenates normalized 4-d pose `[x/9*2-1, y/9*2-1, dx, dy]`
           (paper Sec. 2.3 & `pydreamer/models/probes.py:20,52-54` `MapProbeHead(state_dim + 4)`).
         * ObjectsProbe takes state ONLY (`obj_probe_pose=False` by default, matching `pydreamer/models/probes.py:21,90-92`
           `GoalsProbe(state_dim)` and paper Table 4 Constant=23.9 / VAE=17.2).
     - Natural state per model:
         * Window/retrieval models (A, B, Bc, Bh, D, E, Geom) and C: `[h_t, z_t]` (DM + DZ = 448).
         * GRU baseline (G): full raw 3-layer GRU hidden states `[gru_h0, gru_h1, gru_h2]` (3 * 360 = 1080)
           concatenated with `z_t` (256) = 1336-d.
     - Evaluation: steps 500-1000 of all 1,000 official eval trajectories (paper Sec. 2.3 & Table `probing_summary`).
     - Training length: fixed step budget identical for every model (no plateau early stop; default 50k pending pilot).

Usage:
  python -m pilot_mm.probes zprobe runs_mm/mm_B_s0 --out results/mm_zprobe/mm_B_s0.json
  python -m pilot_mm.probes mapprobe runs_mm/mm_B_s0 --steps 30000 --out results/mm_mapprobe_v2/mm_B_s0.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import dataset as ds
from .evaluate import AGE_BINS, HBINS, HORIZON, T0S, _acc_add, _class_add, _finish, _traj_targets
from .geom import geom_freerun
from .judge import load_pool, pool_batch
from .models import DM, DZ, MAZE, MMWorldModel
from .oracle import oracle_freerun, seen_age_freerun


def _norm_pose(pose):
    return torch.cat([pose[..., :2] / MAZE * 2 - 1, pose[..., 2:]], -1).float()


def natural_state_dim(model: MMWorldModel) -> tuple[int, str]:
    """Return (state_dim, description) for a model's natural probe state."""
    pred = model.predictor
    if model.variant == "G" and hasattr(pred, "grus"):
        gru_dim = sum(g.hidden_size for g in pred.grus)
        return gru_dim + DZ, f"[gru_h0..h{len(pred.grus)-1} ({gru_dim}), z_t ({DZ})]"
    return DM + DZ, f"[h_t ({DM}), z_t ({DZ})]"


def _extract_natural_state_batch(model: MMWorldModel, H, A, P, ts, OI=None, gen=None, full_out=None):
    """Extract natural probe state at target steps `ts` [B, M] -> [B, M, state_dim] float32."""
    pred = model.predictor
    ar = torch.arange(H.shape[0], device=H.device)[:, None]
    if model.variant == "G" and hasattr(pred, "grus"):
        if full_out is None:
            _, states = pred.full_pass(H, A, P)
        else:
            _, states = full_out
        gru_cat = torch.cat([st[ar, ts].float() for st in states], dim=-1)    # [B, M, 3*360]
        return torch.cat([gru_cat, H[ar, ts].float()], dim=-1)                # [B, M, 1336]
    if hasattr(pred, "full_pass"):
        feats_all = full_out[0] if full_out is not None else pred.full_pass(H, A, P)[0]
        h = feats_all.float()[ar, ts]
    else:
        h = pred.features(H, A, P, ts, OI, gen)[0].float()
    return torch.cat([h, H[ar, ts].float()], dim=-1)                          # [B, M, 448]


class ZProbe(nn.Module):
    """Blur-free view probe on frozen latent z [..., DZ] + pose [..., 4] -> (wall [...,81], obj [...,3], vec [...,3,2])."""

    def __init__(self, dz=DZ, hid=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dz + 4, hid), nn.LayerNorm(hid), nn.ELU(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.ELU(),
        )
        self.out = nn.Linear(hid, 81 + 3 + 6)

    def forward(self, z, pose):
        sh = z.shape[:-1]
        x = torch.cat([z.float().reshape(-1, z.shape[-1]), _norm_pose(pose).reshape(-1, 4)], -1)
        o = self.out(self.mlp(x))
        return (o[:, :81].reshape(*sh, 81),
                o[:, 81:84].reshape(*sh, 3),
                o[:, 84:].reshape(*sh, 3, 2))


def zprobe_loss(probe, z, pose, wall, vis, obj, vec):
    """Identical target loss to pilot_mm.judge.judge_loss, operating on latent z instead of pixels."""
    lw, lo, lv = probe(z, pose)
    m = vis.float()
    l_wall = (F.binary_cross_entropy_with_logits(lw.float(), wall.float(), reduction="none") * m).sum() / m.sum().clamp(min=1)
    l_obj = F.binary_cross_entropy_with_logits(lo.float(), obj.float())
    om = obj.float()[..., None]
    l_vec = (((lv.float() - vec.float()) ** 2) * om).sum() / (2 * om.sum()).clamp(min=1)
    return l_wall + l_obj + l_vec, {"l_wall": l_wall.item(), "l_obj": l_obj.item(), "l_vec": l_vec.item()}


def _make_probe_mlp(in_dim: int, hid: int, n_layers: int) -> nn.Sequential:
    """Official Memory Maze offline probe MLP: 4x1024, LayerNorm(eps=1e-3), ELU (arXiv:2210.13383 Table hparams_probe)."""
    layers = []
    d = in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hid), nn.LayerNorm(hid, eps=1e-3), nn.ELU()]
        d = hid
    return nn.Sequential(*layers)


class WallsProbe(nn.Module):
    """Dedicated 4x1024 LN+ELU walls MLP: [state, norm_pose] -> 81 wall logits (no shared trunk with objects)."""

    def __init__(self, state_dim=DM + DZ, hid=1024, n_layers=4):
        super().__init__()
        self.state_dim = state_dim
        self.net = _make_probe_mlp(state_dim + 4, hid, n_layers)
        self.head = nn.Linear(hid, 81)

    def forward(self, state, pose):
        sh = state.shape[:-1]
        x = torch.cat([state.float().reshape(-1, state.shape[-1]), _norm_pose(pose).reshape(-1, 4)], -1)
        return self.head(self.net(x)).reshape(*sh, 81)


class ObjectsProbe(nn.Module):
    """Dedicated 4x1024 LN+ELU objects MLP: state (no pose by default, matching pydreamer GoalsProbe) -> [3, 2]."""

    def __init__(self, state_dim=DM + DZ, hid=1024, n_layers=4, use_pose: bool = False):
        super().__init__()
        self.state_dim = state_dim
        self.use_pose = bool(use_pose)
        in_dim = state_dim + (4 if self.use_pose else 0)
        self.net = _make_probe_mlp(in_dim, hid, n_layers)
        self.head = nn.Linear(hid, 6)

    def forward(self, state, pose=None):
        sh = state.shape[:-1]
        s_flat = state.float().reshape(-1, state.shape[-1])
        if self.use_pose:
            assert pose is not None, "ObjectsProbe(use_pose=True) requires pose"
            x = torch.cat([s_flat, _norm_pose(pose).reshape(-1, 4)], -1)
        else:
            x = s_flat
        return self.head(self.net(x)).reshape(*sh, 3, 2)


class MapProbe(nn.Module):
    """Container holding two completely separate 4x1024 LN+ELU MLPs: WallsProbe + ObjectsProbe (zero shared weights).

    Mirrors `pydreamer/models/probes.py:MapGoalsProbe` (separate `map_probe` with pose, `goals_probe` without pose).
    """

    def __init__(self, state_dim=DM + DZ, hid=1024, n_layers=4, obj_probe_pose: bool = False):
        super().__init__()
        self.state_dim = state_dim
        self.obj_probe_pose = bool(obj_probe_pose)
        self.walls_probe = WallsProbe(state_dim=state_dim, hid=hid, n_layers=n_layers)
        self.obj_probe = ObjectsProbe(state_dim=state_dim, hid=hid, n_layers=n_layers, use_pose=obj_probe_pose)

    def forward(self, state, pose):
        return self.walls_probe(state, pose), self.obj_probe(state, pose)


def walls_probe_loss(lw, wall):
    """Summed BCE over all 81 cells, averaged over batch (matches pydreamer CatImageDecoder.loss sum over H,W)."""
    bce_per_cell = F.binary_cross_entropy_with_logits(lw.float(), wall.float(), reduction="none")
    return bce_per_cell.sum(dim=-1).mean(), bce_per_cell.mean().item()


def objects_probe_loss(lv, targets_vec):
    """Official DenseNormalDecoder loss: 0.5 * sum squared error over all 6 coords, averaged over batch."""
    sq = (lv.float() - targets_vec.float()) ** 2
    l_obj = 0.5 * sq.sum(dim=(-1, -2)).mean()
    mse_per_obj = sq.sum(dim=-1).mean().item()
    return l_obj, mse_per_obj


def map_probe_loss(probe, state, pose, wall, targets_vec):
    """Separate-trunk loss matching pydreamer: summed 81-cell walls BCE + 0.5 * summed objects squared error."""
    lw, lv = probe(state, pose)
    l_wall_sum, l_wall_mean = walls_probe_loss(lw, wall)
    l_obj, obj_mse = objects_probe_loss(lv, targets_vec)
    return l_wall_sum + l_obj, {
        "l_wall_sum": l_wall_sum.item(),
        "l_wall_mean": l_wall_mean,
        "l_obj": l_obj.item(),
        "l_obj_mse": obj_mse,
    }


@torch.no_grad()
def map_probe_scores(probe, state, pose, wall, targets_vec):
    lw, lv = probe(state, pose)
    wall_acc = ((lw > 0) == wall).float().mean().item()
    wall_bce_mean = F.binary_cross_entropy_with_logits(lw.float(), wall.float()).item()
    obj_mse = ((lv.float() - targets_vec.float()) ** 2).sum(dim=-1).mean().item()
    return {"walls_acc": wall_acc, "walls_bce_mean": wall_bce_mean, "objects_mse": obj_mse}


# ------------------------------------------------------------------ ZProbe train + eval
def train_zprobe(model, timg, tmeta, dev, steps=10000, bs=256, lr=3e-4, seed=0):
    """Train ZProbe on frozen encoder latents of real training frames."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed + 101)
    probe = ZProbe().to(dev)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    rng = np.random.default_rng(seed + 101)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    probe.train()
    for _ in range(steps):
        x, m = pool_batch(timg, tmeta, rng.choice(timg.shape[0], bs, replace=False), dev)
        with torch.no_grad(), ac():
            z = model.encoder(x).float()
        with ac():
            loss, _ = zprobe_loss(probe, z, m["pose"], m["wall"], m["vis"], m["obj"], m["vec"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    probe.eval()
    for p in probe.parameters():
        p.requires_grad_(False)
    return probe


@torch.no_grad()
def eval_zprobe_freerun(model, probe, data, lab, idx, dev, t0s=T0S, horizon=HORIZON, bs_traj=8, gen_seed=0, real_only=False):
    """Evaluate blur-free ZProbe directly on predicted z-hat during free-running rollouts."""
    model.eval()
    probe.eval()
    pred = model.predictor
    W = model.W
    incremental = hasattr(pred, "full_pass")
    gen = torch.Generator(device=dev).manual_seed(gen_seed)
    nt = len(t0s)
    tot = {}
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    for a in range(0, len(idx), bs_traj):
        ids = idx[a:a + bs_traj]
        items = [data[i] for i in ids]
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)
        with ac():
            Hreal = torch.cat([model.encoder(img[e:e + 8]).float() for e in range(0, img.shape[0], 8)])
        B, T = A.shape
        rows = torch.arange(B, device=dev).repeat_interleave(nt)
        t0 = torch.tensor(list(t0s) * B, device=dev)
        R = rows.shape[0]
        rr = torch.arange(R, device=dev)
        tg = [_traj_targets(data, i, lab) for i in ids]
        wall = torch.from_numpy(np.stack([x[0] for x in tg])).to(dev)
        vis = torch.from_numpy(np.stack([x[1] for x in tg])).to(dev)
        obj = torch.from_numpy(np.stack([x[2] for x in tg])).to(dev)
        vec = torch.from_numpy(np.stack([x[3] for x in tg])).float().to(dev)
        visn = [x[1] for x in tg]
        age = torch.from_numpy(np.stack([seen_age_freerun(visn[b], s0, horizon) for b in range(B) for s0 in t0s])).to(dev)
        OI = None
        if model.variant == "D":
            OI = torch.full((R, T, model.k), -1, dtype=torch.long, device=dev)
            for r, (b, s0) in enumerate((b, s0) for b in range(B) for s0 in t0s):
                o = torch.from_numpy(oracle_freerun(visn[b], s0, horizon, W, model.k).astype(np.int64)).to(dev)
                OI[r, s0:s0 + horizon] = o
        elif model.variant == "Geom":
            OI = torch.full((R, T, model.k), -1, dtype=torch.long, device=dev)
            for r, (b, s0) in enumerate((b, s0) for b in range(B) for s0 in t0s):
                pb = items[b]["pose"].numpy()
                o = torch.from_numpy(geom_freerun(pb[:, :2], pb[:, 2:], s0, horizon, W, model.k, real_only=real_only).astype(np.int64)).to(dev)
                OI[r, s0:s0 + horizon] = o
        H = Hreal[rows].clone()
        Ar, Pr = A[rows], P[rows]
        with ac():
            if incremental:
                feats_all, cache = pred.full_pass(Hreal, A, P)
                state = pred.rollout_init(cache, rows, t0 - 1)
            zhat = None
            for i in range(horizon):
                s = t0 + i
                if incremental:
                    h = feats_all[rows, t0 - 1] if i == 0 else pred.rollout_step(state, zhat, Ar[rr, s - 1], Pr[rr, s - 1], s - 1)
                else:
                    h, _ = pred.features(H, Ar, Pr, (s - 1)[:, None], OI, gen)
                    h = h[:, 0]
                zhat = model.head(h).float()
                H[rr, s] = zhat
                lw, lo, lv = probe(zhat, P[rows, s])
                pw = lw.float() > 0
                w = wall[rows, s]
                ok = (pw == w)
                v = vis[rows, s]
                ag = age[:, i]
                seen = v & (ag > 0)
                oko = ((lo.float() > 0) == obj[rows, s])
                se = (((lv.float() - vec[rows, s]) ** 2).sum(-1) * obj[rows, s])
                lw_r = probe(Hreal[rows, s], P[rows, s])[0].float() > 0
                ok_r = (lw_r == w)
                for lo_, hi_ in HBINS:
                    if not (lo_ <= i + 1 <= hi_):
                        continue
                    hb = f"h{lo_}_{hi_}"
                    _acc_add(tot, f"tile_all_{hb}", (ok & v).sum(), v.sum())
                    _acc_add(tot, f"tile_all_realz_{hb}", (ok_r & v).sum(), v.sum())
                    _class_add(tot, f"all_{hb}", pw, w, v)
                    for alo, ahi in AGE_BINS:
                        m = seen & (ag >= alo) & (ag <= ahi)
                        _acc_add(tot, f"tile_seen_age{alo}_{ahi}_{hb}", (ok & m).sum(), m.sum())
                        _class_add(tot, f"seen_age{alo}_{ahi}_{hb}", pw, w, m)
                    _acc_add(tot, f"obj_{hb}", oko.sum(), oko.numel())
                    _acc_add(tot, f"vecmse_{hb}", se.sum(), obj[rows, s].sum())
    return _finish(tot)


# ------------------------------------------------------------------ Official MapProbe (separate MLPs, fixed budget)
@torch.no_grad()
def extract_state_pool(model, data, lab, dev, per_traj=64, lo=0, bs_traj=8, seed=0):
    """Extract frozen natural probe state (float16 on CPU) + pose/wall/vec for `per_traj` random steps/traj.

    - Window/retrieval models & C: [h_t, z_t] (448-d).
    - GRU model G: [gru_h0, gru_h1, gru_h2, z_t] (3*360 + 256 = 1336-d).
    """
    model.eval()
    sdim, _ = natural_state_dim(model)
    N = len(data)
    T = data[0]["act"].shape[0]
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed + 17)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    steps_all = np.stack([np.sort(rng.choice(np.arange(lo, T - 1), min(per_traj, T - 1 - lo), replace=False))
                          for _ in range(N)])
    M = steps_all.shape[1]
    tot_n = N * M
    states = torch.empty((tot_n, sdim), dtype=torch.float16)
    poses = torch.empty((tot_n, 4), dtype=torch.float32)
    walls = torch.empty((tot_n, 81), dtype=torch.bool)
    vecs = torch.empty((tot_n, 3, 2), dtype=torch.float32)
    idx_out = 0
    for a in range(0, N, bs_traj):
        ids = list(range(a, min(a + bs_traj, N)))
        items = [data[i] for i in ids]
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)
        OI = torch.stack([it["oracle"] for it in items]).to(dev) if "oracle" in items[0] else None
        B = len(ids)
        ts = torch.from_numpy(steps_all[ids]).to(dev)
        ar = torch.arange(B, device=dev)[:, None]
        with ac():
            H = model.encoder(img).float()
            st = _extract_natural_state_batch(model, H, A, P, ts, OI=OI, gen=gen)
        k_n = B * M
        states[idx_out:idx_out + k_n] = st.reshape(k_n, -1).half().cpu()
        poses[idx_out:idx_out + k_n] = P[ar, ts].reshape(k_n, 4).cpu()
        w = torch.from_numpy((lab["layout"][ids] == 0).reshape(B, 81))[:, None, :].expand(-1, M, -1)
        walls[idx_out:idx_out + k_n] = w.reshape(k_n, 81)
        tv = torch.from_numpy(lab["targets_vec"][ids]).float()[torch.arange(B)[:, None], torch.from_numpy(steps_all[ids])]
        vecs[idx_out:idx_out + k_n] = tv.reshape(k_n, 3, 2)
        idx_out += k_n
    return {"state": states, "pose": poses, "wall": walls, "vec": vecs}


@torch.no_grad()
def eval_mapprobe_pool(probe, pool, dev, bs=1024):
    probe.eval()
    n = pool["state"].shape[0]
    w_ok = w_n = w_bce_sum = obj_se = obj_n = 0.0
    probs_all = []
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    for a in range(0, n, bs):
        st = pool["state"][a:a + bs].to(dev)
        po = pool["pose"][a:a + bs].to(dev)
        wa = pool["wall"][a:a + bs].to(dev)
        ve = pool["vec"][a:a + bs].to(dev)
        with ac():
            lw, lv = probe(st, po)
        lw_f = lw.float()
        w_ok += ((lw_f > 0) == wa).sum().item()
        w_bce_sum += F.binary_cross_entropy_with_logits(lw_f, wa.float(), reduction="sum").item()
        w_n += wa.numel()
        obj_se += ((lv.float() - ve) ** 2).sum(-1).sum().item()
        obj_n += ve.shape[0] * 3
        probs_all.append(torch.sigmoid(lw_f).cpu())
    p_cat = torch.cat(probs_all, dim=0)
    return {
        "walls_acc": w_ok / max(w_n, 1),
        "walls_bce_mean": w_bce_sum / max(w_n, 1),
        "walls_pred_std_mean": float(p_cat.std(dim=0).mean().item()) if len(p_cat) > 1 else 0.0,
        "objects_mse": obj_se / max(obj_n, 1),
    }


def train_mapprobe_fixed(
    tr_pool, val_pool, dev,
    steps: int = 50000,
    bs: int = 256,
    eval_every: int = 2000,
    lr: float = 3e-4,
    hid: int = 1024,
    n_layers: int = 4,
    obj_probe_pose: bool = False,
    seed: int = 0,
):
    """Train separate WallsProbe and ObjectsProbe for an identical fixed step budget (no plateau early stop)."""
    torch.manual_seed(seed + 202)
    sdim = int(tr_pool["state"].shape[-1])
    probe = MapProbe(state_dim=sdim, hid=hid, n_layers=n_layers, obj_probe_pose=obj_probe_pose).to(dev)
    opt_w = torch.optim.Adam(probe.walls_probe.parameters(), lr=lr, eps=1e-5)
    opt_o = torch.optim.Adam(probe.obj_probe.parameters(), lr=lr, eps=1e-5)
    rng = np.random.default_rng(seed + 202)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    n_tr = tr_pool["state"].shape[0]
    curve = []
    probe.train()
    for step in range(steps):
        idx = rng.choice(n_tr, min(bs, n_tr), replace=False)
        st = tr_pool["state"][idx].to(dev, non_blocking=True)
        po = tr_pool["pose"][idx].to(dev, non_blocking=True)
        wa = tr_pool["wall"][idx].to(dev, non_blocking=True)
        ve = tr_pool["vec"][idx].to(dev, non_blocking=True)
        with ac():
            lw = probe.walls_probe(st, po)
            l_w, _ = walls_probe_loss(lw, wa)
            lv = probe.obj_probe(st, po)
            l_o, _ = objects_probe_loss(lv, ve)
        opt_w.zero_grad(set_to_none=True)
        l_w.backward()
        opt_w.step()
        opt_o.zero_grad(set_to_none=True)
        l_o.backward()
        opt_o.step()
        done = step + 1
        if done % eval_every == 0 or done == steps:
            v = eval_mapprobe_pool(probe, val_pool, dev)
            probe.train()
            curve.append({
                "step": done,
                "val_walls_acc": v["walls_acc"],
                "val_walls_bce_mean": v["walls_bce_mean"],
                "val_walls_pred_std_mean": v["walls_pred_std_mean"],
                "val_objects_mse": v["objects_mse"],
            })
    probe.eval()
    for p in probe.parameters():
        p.requires_grad_(False)
    return probe, {
        "stopping_rule": "fixed_budget",
        "steps_used": int(steps),
        "val_final": curve[-1] if curve else {},
        "curve": curve,
    }


@torch.no_grad()
def eval_mapprobe_trajs(model, probe, eval_data, eval_lab, indices, dev, eval_lo=500, bs_traj=8, seed=0):
    """Evaluate trained MapProbe on all steps [eval_lo, T - 2] (500..999) of `indices`."""
    model.eval()
    probe.eval()
    pred = model.predictor
    gen = torch.Generator(device=dev).manual_seed(seed + 303)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    tot_w_ok = tot_w_n = tot_w_bce = tot_obj_se = tot_obj_n = 0.0
    ep_means = []
    for a in range(0, len(indices), bs_traj):
        ids = indices[a:a + bs_traj]
        items = [eval_data[i] for i in ids]
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)
        OI = torch.stack([it["oracle"] for it in items]).to(dev) if "oracle" in items[0] else None
        B, T = A.shape
        wall_all = torch.from_numpy((eval_lab["layout"][ids] == 0).reshape(B, 81)).to(dev)
        tvec_all = torch.from_numpy(eval_lab["targets_vec"][ids]).float().to(dev)
        ep_p_sum = torch.zeros((B, 81), dtype=torch.float64)
        ep_p_cnt = 0
        with ac():
            H = model.encoder(img).float()
            full_out = pred.full_pass(H, A, P) if hasattr(pred, "full_pass") else None
            for c0 in range(eval_lo, T - 1, 64):
                ts = torch.arange(c0, min(c0 + 64, T - 1), device=dev)[None].expand(B, -1)
                ar = torch.arange(B, device=dev)[:, None]
                st = _extract_natural_state_batch(model, H, A, P, ts, OI=OI, gen=gen, full_out=full_out)
                lw, lv = probe(st, P[ar, ts])
                lw_f = lw.float()
                w = wall_all[:, None, :].expand_as(lw_f)
                tot_w_ok += ((lw_f > 0) == w).sum().item()
                tot_w_bce += F.binary_cross_entropy_with_logits(lw_f, w.float(), reduction="sum").item()
                tot_w_n += w.numel()
                tot_obj_se += ((lv.float() - tvec_all[ar, ts]) ** 2).sum(-1).sum().item()
                tot_obj_n += tvec_all[ar, ts].shape[0] * tvec_all[ar, ts].shape[1] * 3
                ep_p_sum += torch.sigmoid(lw_f).double().sum(dim=1).cpu()
                ep_p_cnt += ts.shape[1]
        ep_means.append(ep_p_sum / max(ep_p_cnt, 1))
    ep_mat = torch.cat(ep_means, dim=0) if ep_means else torch.zeros((0, 81))
    ep_std = float(ep_mat.std(dim=0).mean().item()) if ep_mat.shape[0] > 1 else 0.0
    return {
        "walls_acc": tot_w_ok / max(tot_w_n, 1),
        "walls_bce_mean": tot_w_bce / max(tot_w_n, 1),
        "walls_across_ep_std": ep_std,
        "objects_mse": tot_obj_se / max(tot_obj_n, 1),
        "n_episodes": len(indices),
        "n_wall_preds": int(tot_w_n),
        "n_obj_preds": int(tot_obj_n),
    }


def train_and_eval_mapprobe(
    model, train_data, train_lab, val_data, val_lab, eval_data, eval_lab, dev,
    max_steps=50000, bs=256, per_traj=64, eval_every=2000, eval_lo=500,
    eval_groups=None, obj_probe_pose=False, seed=0,
):
    """End-to-end cached MapProbe training with fixed step budget + evaluation on all/seen/unseen eval episodes."""
    tr_pool = extract_state_pool(model, train_data, train_lab, dev, per_traj=per_traj, lo=0, seed=seed)
    val_pool = extract_state_pool(model, val_data, val_lab, dev, per_traj=per_traj, lo=eval_lo, seed=seed + 1)
    probe, info = train_mapprobe_fixed(
        tr_pool, val_pool, dev, steps=max_steps, bs=bs, eval_every=eval_every,
        obj_probe_pose=obj_probe_pose, seed=seed,
    )
    if eval_groups is None:
        scores = {"all": eval_mapprobe_trajs(model, probe, eval_data, eval_lab, list(range(len(eval_data))),
                                             dev, eval_lo=eval_lo, seed=seed)}
    else:
        scores = {}
        for g in ("seen", "unseen"):
            scores[g] = eval_mapprobe_trajs(model, probe, eval_data, eval_lab, eval_groups[g],
                                            dev, eval_lo=eval_lo, seed=seed)
        nw = scores["seen"]["n_wall_preds"] + scores["unseen"]["n_wall_preds"]
        no = scores["seen"]["n_obj_preds"] + scores["unseen"]["n_obj_preds"]
        scores["all"] = {
            "walls_acc": (scores["seen"]["walls_acc"] * scores["seen"]["n_wall_preds"]
                          + scores["unseen"]["walls_acc"] * scores["unseen"]["n_wall_preds"]) / max(nw, 1),
            "walls_bce_mean": (scores["seen"]["walls_bce_mean"] * scores["seen"]["n_wall_preds"]
                               + scores["unseen"]["walls_bce_mean"] * scores["unseen"]["n_wall_preds"]) / max(nw, 1),
            "objects_mse": (scores["seen"]["objects_mse"] * scores["seen"]["n_obj_preds"]
                            + scores["unseen"]["objects_mse"] * scores["unseen"]["n_obj_preds"]) / max(no, 1),
            "n_episodes": scores["seen"]["n_episodes"] + scores["unseen"]["n_episodes"],
            "n_wall_preds": nw,
            "n_obj_preds": no,
        }
    return probe, scores, info


def _load_model(run_dir, dev):
    ck = torch.load(os.path.join(run_dir, "ckpt_final.pt"), map_location=dev, weights_only=False)
    meta_p = os.path.join(run_dir, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    name = os.path.basename(run_dir.rstrip("/"))
    variant = ck.get("variant") or name.split("_")[1]
    lm = float(meta.get("lm", ck.get("lm", 0.0)))
    m = MMWorldModel(variant, lm=lm).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, variant, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["zprobe", "mapprobe"])
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=50000,
                    help="zprobe steps (default 10000 if unset) or mapprobe fixed training budget (identical across models)")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--per_traj", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=None)
    ap.add_argument("--obj_probe_pose", action=argparse.BooleanOptionalAction, default=False,
                    help="include pose in ObjectsProbe (default False, matching pydreamer GoalsProbe & paper Table 4)")
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.dev)
    man = ds.load_manifest()
    m, variant, name = _load_model(a.run, dev)
    t0 = time.time()
    ev_names = man["eval"][:a.n_eval] if a.n_eval else man["eval"]
    wo, wg = (variant == "D"), (variant == "Geom")
    ev_data = ds.TrajData(ev_names, "eval", with_oracle=wo, with_geom=wg)
    ev_lab = ds.load_labels(ev_names, "eval", keys=("vis", "layout", "targets_pos", "targets_vec"))
    if a.cmd == "zprobe":
        timg, tmeta, _ = load_pool("train", dev)
        zsteps = a.steps if a.steps != 50000 else 10000
        probe = train_zprobe(m, timg, tmeta, dev, steps=zsteps)
        fr = eval_zprobe_freerun(m, probe, ev_data, ev_lab, list(range(len(ev_names))), dev)
        res = {"run": name, "variant": variant, "probe_steps": zsteps, "n_eval": len(ev_names),
               "freerun": fr, "minutes": (time.time() - t0) / 60}
    else:
        tr_data = ds.TrajData(man["train"], "train", with_oracle=wo, with_geom=wg)
        tr_lab = ds.load_labels(man["train"], "train", keys=("layout", "targets_vec"))
        va_data = ds.TrajData(man["val"], "val", with_oracle=wo, with_geom=wg)
        va_lab = ds.load_labels(man["val"], "val", keys=("layout", "targets_vec"))
        groups_raw = json.load(open(os.path.join(ds.ROOT, "eval_layout_groups.json")))
        pos = {n: i for i, n in enumerate(ev_names)}
        eval_groups = {g: sorted(pos[n] for n in groups_raw[g] if n in pos) for g in ("seen", "unseen")}
        sdim, sdesc = natural_state_dim(m)
        _, scores, info = train_and_eval_mapprobe(
            m, tr_data, tr_lab, va_data, va_lab, ev_data, ev_lab, dev,
            max_steps=a.steps, per_traj=a.per_traj, eval_every=a.eval_every,
            eval_groups=eval_groups, obj_probe_pose=a.obj_probe_pose,
        )
        res = {
            "run": name,
            "variant": variant,
            "n_train_traj": len(man["train"]),
            "n_val_traj": len(man["val"]),
            "n_eval": len(ev_names),
            "probe_arch": "separate_4x1024_LN_ELU_walls_and_objects",
            "optimizer": "Adam(lr=3e-4, eps=1e-5)",
            "state": sdesc,
            "state_dim": sdim,
            "walls_probe_pose": True,
            "obj_probe_pose": bool(a.obj_probe_pose),
            "training": info,
            "mapprobe": scores,
            "minutes": (time.time() - t0) / 60,
        }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"PROBE_DONE {a.cmd} {name} -> {a.out} ({res['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
