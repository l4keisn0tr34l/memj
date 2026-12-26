"""Approved Memory Maze probes (REPORT §4.3 choices 5-6; MEMORY_MAZE_PLAN.md; user 26 Dec):

1. z-probe (secondary metric, blur-free):
   - Same MLP layout and targets as Judge (wall/free on visible tiles, object presence, targets_vec),
     but takes frozen encoder latent z [B, DZ] + pose [B, 4] instead of pixels.
   - Trained on real training frames' frozen encoder latents (from train frame pool, excluding val);
     evaluated on predicted z-hat during free-run (t0 = 500..900).

2. Official Memory Maze offline map probe (context comparison vs. Memory Maze Table 4 & S4WM Table 6):
   - 4-hidden-layer MLP (1024 units, LayerNorm eps=1e-3, SiLU), Adam lr=3e-4, eps=1e-5.
   - Input: frozen model state [h_t, z_t] (DM + DZ = 448) concatenated with agent_pos + agent_dir (4).
   - Targets: full 9x9 maze_layout (walls BCE -> accuracy %) + agent-centric targets_vec (squared Euclidean MSE).
   - Trained on cached frozen training states (11,100 trajs) to a validation plateau on the 500 val trajectories
     (same rule as judge: stop when val walls accuracy gains < 0.1 pp per 1,000 steps over the last 5,000 steps;
     max 100k steps), reporting steps used.
   - Scored on steps 500-1000 of all 1,000 official eval trajectories, split into all / seen-layout / unseen-layout.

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
from .evaluate import AGE_BINS, HBINS, HORIZON, T0S, _acc_add, _class_add, _finish, _traj_targets
from .geom import geom_freerun
from .judge import load_pool, plateaued, pool_batch
from .models import DM, DZ, MAZE, MMWorldModel
from .oracle import oracle_freerun, seen_age_freerun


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
    """Official Memory Maze offline map probe: 4x1024 MLP (LayerNorm eps=1e-3, SiLU) on [h_t, z_t] + pose."""

    def __init__(self, state_dim=DM + DZ, hid=1024, n_layers=4):
        super().__init__()
        layers = []
        d = state_dim + 4
        for _ in range(n_layers):
            layers += [nn.Linear(d, hid), nn.LayerNorm(hid, eps=1e-3), nn.SiLU()]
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
    """Official probing loss: BCE over all 81 wall tiles + per-object squared Euclidean distance MSE (pydreamer)."""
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


# ------------------------------------------------------------------ Official MapProbe (cached states + plateau)
@torch.no_grad()
def extract_state_pool(model, data, lab, dev, per_traj=64, lo=0, bs_traj=8, seed=0):
    """Extract frozen [h_t, z_t] (float16 on CPU) + pose/wall/vec for `per_traj` random steps per trajectory."""
    model.eval()
    pred = model.predictor
    N = len(data)
    T = data[0]["act"].shape[0]
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed + 17)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    # Pick `per_traj` unique steps in [lo, T - 2] per trajectory (t + 1 valid for D / Geom)
    steps_all = np.stack([np.sort(rng.choice(np.arange(lo, T - 1), min(per_traj, T - 1 - lo), replace=False))
                          for _ in range(N)])
    M = steps_all.shape[1]
    tot_n = N * M
    states = torch.empty((tot_n, DM + DZ), dtype=torch.float16)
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
            if hasattr(pred, "full_pass"):
                h = pred.full_pass(H, A, P)[0].float()[ar, ts]
            else:
                h = pred.features(H, A, P, ts, OI, gen)[0].float()
            st = torch.cat([h, H[ar, ts]], dim=-1)                       # [h_t, z_t]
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
    w_ok = w_n = obj_se = obj_n = 0.0
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    for a in range(0, n, bs):
        st = pool["state"][a:a + bs].to(dev)
        po = pool["pose"][a:a + bs].to(dev)
        wa = pool["wall"][a:a + bs].to(dev)
        ve = pool["vec"][a:a + bs].to(dev)
        with ac():
            lw, lv = probe(st, po)
        w_ok += ((lw.float() > 0) == wa).sum().item()
        w_n += wa.numel()
        obj_se += ((lv.float() - ve) ** 2).sum(-1).sum().item()
        obj_n += ve.shape[0] * 3
    return {"walls_acc": w_ok / max(w_n, 1), "objects_mse": obj_se / max(obj_n, 1)}


def train_mapprobe_plateau(tr_pool, val_pool, dev, max_steps=100000, bs=256, eval_every=1000,
                           plateau_window=5000, min_gain_per_1k=0.001, seed=0):
    """Train MapProbe on cached training states to validation plateau (exact judge plateau rule)."""
    torch.manual_seed(seed + 202)
    probe = MapProbe().to(dev)
    opt = torch.optim.Adam(probe.parameters(), lr=3e-4, eps=1e-5)
    rng = np.random.default_rng(seed + 202)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    n_tr = tr_pool["state"].shape[0]
    hist = []
    curve = []
    probe.train()
    done = 0
    for step in range(max_steps):
        idx = rng.choice(n_tr, min(bs, n_tr), replace=False)
        st = tr_pool["state"][idx].to(dev, non_blocking=True)
        po = tr_pool["pose"][idx].to(dev, non_blocking=True)
        wa = tr_pool["wall"][idx].to(dev, non_blocking=True)
        ve = tr_pool["vec"][idx].to(dev, non_blocking=True)
        with ac():
            loss, _ = map_probe_loss(probe, st, po, wa, ve)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        done = step + 1
        if done % eval_every == 0 or done == max_steps:
            v = eval_mapprobe_pool(probe, val_pool, dev)
            probe.train()
            hist.append((done, v["walls_acc"]))
            curve.append({"step": done, "val_walls_acc": v["walls_acc"], "val_objects_mse": v["objects_mse"]})
            if plateaued(hist, window=plateau_window, min_gain_per_1k=min_gain_per_1k):
                break
    probe.eval()
    for p in probe.parameters():
        p.requires_grad_(False)
    return probe, {
        "steps_used": done,
        "plateau_reached": bool(plateaued(hist, window=plateau_window, min_gain_per_1k=min_gain_per_1k)),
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
    tot_w_ok = tot_w_n = tot_obj_se = tot_obj_n = 0.0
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
        with ac():
            H = model.encoder(img).float()
            feats_all = pred.full_pass(H, A, P)[0].float() if hasattr(pred, "full_pass") else None
            for c0 in range(eval_lo, T - 1, 64):
                ts = torch.arange(c0, min(c0 + 64, T - 1), device=dev)[None].expand(B, -1)
                ar = torch.arange(B, device=dev)[:, None]
                h = feats_all[ar, ts] if feats_all is not None else pred.features(H, A, P, ts, OI, gen)[0].float()
                st = torch.cat([h, H[ar, ts]], dim=-1)                   # [h_t, z_t]
                lw, lv = probe(st, P[ar, ts])
                w = wall_all[:, None, :].expand_as(lw)
                tot_w_ok += ((lw.float() > 0) == w).sum().item()
                tot_w_n += w.numel()
                tot_obj_se += ((lv.float() - tvec_all[ar, ts]) ** 2).sum(-1).sum().item()
                tot_obj_n += tvec_all[ar, ts].shape[0] * tvec_all[ar, ts].shape[1] * 3
    return {"walls_acc": tot_w_ok / max(tot_w_n, 1), "objects_mse": tot_obj_se / max(tot_obj_n, 1),
            "n_episodes": len(indices), "n_wall_preds": int(tot_w_n), "n_obj_preds": int(tot_obj_n)}


def train_and_eval_mapprobe(model, train_data, train_lab, val_data, val_lab, eval_data, eval_lab, dev,
                            max_steps=100000, bs=256, per_traj=64, eval_every=1000, eval_lo=500,
                            eval_groups=None, seed=0):
    """End-to-end cached MapProbe training to validation plateau + evaluation on all/seen/unseen eval episodes."""
    tr_pool = extract_state_pool(model, train_data, train_lab, dev, per_traj=per_traj, lo=0, seed=seed)
    val_pool = extract_state_pool(model, val_data, val_lab, dev, per_traj=per_traj, lo=eval_lo, seed=seed + 1)
    probe, info = train_mapprobe_plateau(tr_pool, val_pool, dev, max_steps=max_steps, bs=bs,
                                         eval_every=eval_every, seed=seed)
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
    ap.add_argument("--steps", type=int, default=100000, help="zprobe steps (default 10000 if set) or mapprobe max steps")
    ap.add_argument("--per_traj", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=None)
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
        zsteps = a.steps if a.steps != 100000 else 10000
        probe = train_zprobe(m, timg, tmeta, dev, steps=zsteps)
        fr = eval_zprobe_freerun(m, probe, ev_data, ev_lab, list(range(len(ev_names))), dev)
        res = {"run": name, "variant": variant, "probe_steps": zsteps, "n_eval": len(ev_names),
               "freerun": fr, "minutes": (time.time() - t0) / 60}
    else:
        tr_data = ds.TrajData(man["train"], "train", with_oracle=wo, with_geom=wg)
        tr_lab = ds.load_labels(man["train"], "train", keys=("layout", "targets_vec"))
        va_data = ds.TrajData(man["val"], "val", with_oracle=wo, with_geom=wg)
        va_lab = ds.load_labels(man["val"], "val", keys=("layout", "targets_vec"))
        groups_raw = json.load(open("data_mm/9x9/eval_layout_groups.json"))
        pos = {n: i for i, n in enumerate(ev_names)}
        eval_groups = {g: sorted(pos[n] for n in groups_raw[g] if n in pos) for g in ("seen", "unseen")}
        _, scores, info = train_and_eval_mapprobe(
            m, tr_data, tr_lab, va_data, va_lab, ev_data, ev_lab, dev,
            max_steps=a.steps, per_traj=a.per_traj, eval_groups=eval_groups,
        )
        res = {"run": name, "variant": variant, "n_train_traj": len(man["train"]), "n_val_traj": len(man["val"]),
               "n_eval": len(ev_names), "probe_arch": "4x1024_LN_SiLU", "state": "[h_t, z_t] + pose",
               "plateau": info, "mapprobe": scores, "minutes": (time.time() - t0) / 60}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"PROBE_DONE {a.cmd} {name} -> {a.out} ({res['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
