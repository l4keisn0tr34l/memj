"""Approved Memory Maze probes (REPORT §4.3 choices 5-6; MEMORY_MAZE_PLAN.md):

1. z-probe (secondary metric, blur-free):
   - Same MLP layout and targets as Judge (wall/free on visible tiles, object presence, targets_vec),
     but takes frozen encoder latent z [B, DZ] + pose [B, 4] instead of pixels.
   - Trained on real training frames' frozen encoder latents (from train frame pool, excluding val);
     evaluated on predicted z-hat during free-run (t0 = 500..900) and one-step (501..1000).
   - Separates latent dynamics accuracy from decoder blur / sharp-frame judge degradation.

2. Paper map probe (comparability metric, Pasukonis et al. ICLR 2023 / pydreamer):
   - 4-hidden-layer MLP (1024 units, LayerNorm eps=1e-3, ELU), Adam lr=3e-4, eps=1e-5.
   - Input: model state [z_t, h_t] (DZ + DM = 448) + agent_pos + agent_dir (4).
   - Targets: full 81-tile maze_layout (walls BCE over all 81 tiles) + agent-centric targets_vec (MSE over all 3 objects).
   - Evaluated over steps 500-1000 on filtered real trajectories.
   - Note: our models receive pose as input and train for 50k steps vs 1M, so numbers are for internal / budget-anchored
     comparison rather than direct comparison to Table 4 of the Memory Maze paper.

Usage:
  python -m pilot_mm.probes zprobe runs_mm/mm_B_s0 --out results/mm_zprobe/mm_B_s0.json
  python -m pilot_mm.probes mapprobe runs_mm/mm_B_s0 --out results/mm_mapprobe/mm_B_s0.json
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
from .data import unpack_vis
from .evaluate import AGE_BINS, HBINS, HORIZON, T0S, _acc_add, _class_add, _finish, _traj_targets
from .judge import frame_targets, load_pool, pool_batch
from .models import DM, DZ, MAZE, MMWorldModel
from .oracle import CAT_INWIN, CAT_MEM, CAT_NOVEL, categories_and_oracle, oracle_freerun, seen_age_freerun


def _norm_pose(pose):
    return torch.cat([pose[..., :2] / MAZE * 2 - 1, pose[..., 2:]], -1).float()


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


class MapProbe(nn.Module):
    """Memory Maze paper map probe: 4x1024 MLP (LayerNorm eps=1e-3, ELU) on [z_t, h_t] + pose."""

    def __init__(self, state_dim=DZ + DM, hid=1024, n_layers=4):
        super().__init__()
        layers = []
        d = state_dim + 4
        for _ in range(n_layers):
            layers += [nn.Linear(d, hid), nn.LayerNorm(hid, eps=1e-3), nn.ELU()]
            d = hid
        self.net = nn.Sequential(*layers)
        self.wall_head = nn.Linear(hid, 81)
        self.obj_head = nn.Linear(hid, 6)

    def forward(self, state, pose):
        sh = state.shape[:-1]
        x = torch.cat([state.float().reshape(-1, state.shape[-1]), _norm_pose(pose).reshape(-1, 4)], -1)
        h = self.net(x)
        return self.wall_head(h).reshape(*sh, 81), self.obj_head(h).reshape(*sh, 3, 2)


def map_probe_loss(probe, state, pose, wall, targets_vec):
    """Paper probing loss: BCE over all 81 wall tiles + per-object squared Euclidean distance MSE (pydreamer)."""
    lw, lv = probe(state, pose)
    l_wall = F.binary_cross_entropy_with_logits(lw.float(), wall.float())
    l_obj = ((lv.float() - targets_vec.float()) ** 2).sum(dim=-1).mean()
    return l_wall + l_obj, {"l_wall": l_wall.item(), "l_obj_mse": l_obj.item()}


@torch.no_grad()
def map_probe_scores(probe, state, pose, wall, targets_vec):
    lw, lv = probe(state, pose)
    wall_acc = ((lw > 0) == wall).float().mean().item()
    obj_mse = ((lv.float() - targets_vec.float()) ** 2).sum(dim=-1).mean().item()
    return {"walls_acc": wall_acc, "objects_mse": obj_mse}


# ------------------------------------------------------------------ train + eval helpers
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
def eval_zprobe_freerun(model, probe, data, lab, idx, dev, t0s=T0S, horizon=HORIZON, bs_traj=8, gen_seed=0):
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
                # Ceiling on real z of the same frame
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


@torch.no_grad()
def _filtered_states(model, img, A, P, OI, t_steps, gen):
    """Compute filtered state [z_t, h_t] [B, M, DZ+DM] at steps t_steps [B, M] from real observations."""
    pred = model.predictor
    H = model.encoder(img).float()
    ar = torch.arange(A.shape[0], device=A.device)[:, None]
    if hasattr(pred, "full_pass"):
        feats_all = pred.full_pass(H, A, P)[0].float()
        h = feats_all[ar, t_steps]
    else:
        h = pred.features(H, A, P, t_steps, OI, gen)[0].float()
    return torch.cat([H[ar, t_steps], h], dim=-1)


def train_and_eval_mapprobe(model, train_data, train_lab, eval_data, eval_lab, dev,
                            steps=5000, bs_traj=4, targets_per_traj=64, eval_lo=500, seed=0):
    """Train paper MapProbe on filtered [z_t, h_t] + pose of training trajectories, evaluate on eval steps 500..1000."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed + 202)
    probe = MapProbe().to(dev)
    opt = torch.optim.Adam(probe.parameters(), lr=3e-4, eps=1e-5)
    rng = np.random.default_rng(seed + 202)
    gen = torch.Generator(device=dev).manual_seed(seed + 202)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    n_tr = len(train_data)
    probe.train()
    for _ in range(steps):
        ids = rng.choice(n_tr, min(bs_traj, n_tr), replace=False)
        items = [train_data[int(i)] for i in ids]
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)
        OI = torch.stack([it["oracle"] for it in items]).to(dev) if "oracle" in items[0] else None
        B, T = A.shape
        t = torch.from_numpy(rng.integers(0, T - 1, size=(B, targets_per_traj))).to(dev)
        ar = torch.arange(B, device=dev)[:, None]
        wall = torch.from_numpy((train_lab["layout"][ids] == 0).reshape(B, 81)).to(dev)[:, None, :].expand(-1, targets_per_traj, -1)
        tvec = torch.from_numpy(train_lab["targets_vec"][ids]).float().to(dev)[ar, t]
        with torch.no_grad(), ac():
            st = _filtered_states(model, img, A, P, OI, t, gen)
        with ac():
            loss, _ = map_probe_loss(probe, st, P[ar, t], wall, tvec)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    probe.eval()
    # Evaluate on eval split, steps eval_lo..T-1
    tot_w_ok = tot_w_n = tot_obj_se = tot_obj_n = 0.0
    with torch.no_grad():
        for a in range(0, len(eval_data), bs_traj):
            ids = list(range(a, min(a + bs_traj, len(eval_data))))
            items = [eval_data[i] for i in ids]
            img = torch.stack([it["image"] for it in items]).to(dev)
            A = torch.stack([it["act"] for it in items]).to(dev)
            P = torch.stack([it["pose"] for it in items]).to(dev)
            OI = torch.stack([it["oracle"] for it in items]).to(dev) if "oracle" in items[0] else None
            B, T = A.shape
            wall_all = torch.from_numpy((eval_lab["layout"][ids] == 0).reshape(B, 81)).to(dev)
            tvec_all = torch.from_numpy(eval_lab["targets_vec"][ids]).float().to(dev)
            with ac():
                H = model.encoder(img).float()
                feats_all = model.predictor.full_pass(H, A, P)[0].float() if hasattr(model.predictor, "full_pass") else None
                for c0 in range(eval_lo, T - 1, 64):
                    ts = torch.arange(c0, min(c0 + 64, T - 1), device=dev)[None].expand(B, -1)
                    ar = torch.arange(B, device=dev)[:, None]
                    h = feats_all[ar, ts] if feats_all is not None else model.predictor.features(H, A, P, ts, OI, gen)[0].float()
                    st = torch.cat([H[ar, ts], h], dim=-1)
                    lw, lv = probe(st, P[ar, ts])
                    w = wall_all[:, None, :].expand_as(lw)
                    tot_w_ok += ((lw.float() > 0) == w).sum().item()
                    tot_w_n += w.numel()
                    tot_obj_se += ((lv.float() - tvec_all[ar, ts]) ** 2).sum(-1).sum().item()
                    tot_obj_n += tvec_all[ar, ts].shape[0] * tvec_all[ar, ts].shape[1] * 3
    return probe, {"walls_acc": tot_w_ok / max(tot_w_n, 1), "objects_mse": tot_obj_se / max(tot_obj_n, 1)}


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
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--n_eval", type=int, default=None)
    ap.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.dev)
    man = ds.load_manifest()
    m, variant, name = _load_model(a.run, dev)
    t0 = time.time()
    ev_names = man["eval"][:a.n_eval] if a.n_eval else man["eval"]
    ev_data = ds.TrajData(ev_names, "eval", with_oracle=(variant == "D"))
    ev_lab = ds.load_labels(ev_names, "eval", keys=("vis", "layout", "targets_pos", "targets_vec"))
    if a.cmd == "zprobe":
        timg, tmeta, _ = load_pool("train", dev)
        probe = train_zprobe(m, timg, tmeta, dev, steps=a.steps)
        fr = eval_zprobe_freerun(m, probe, ev_data, ev_lab, list(range(len(ev_names))), dev)
        res = {"run": name, "variant": variant, "probe_steps": a.steps, "n_eval": len(ev_names),
               "freerun": fr, "minutes": (time.time() - t0) / 60}
    else:
        tr_data = ds.TrajData(man["train"], "train", with_oracle=(variant == "D"))
        tr_lab = ds.load_labels(man["train"], "train", keys=("layout", "targets_vec"))
        _, scores = train_and_eval_mapprobe(m, tr_data, tr_lab, ev_data, ev_lab, dev, steps=a.steps)
        res = {"run": name, "variant": variant, "probe_steps": a.steps, "n_eval": len(ev_names),
               "mapprobe": scores, "minutes": (time.time() - t0) / 60}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"PROBE_DONE {a.cmd} {name} -> {a.out} ({res['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
