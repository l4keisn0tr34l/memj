"""Memory Maze evaluation.

Free-run (main metric, approved): five 100-step free-runs per trajectory from t0 = 500, 600, 700, 800, 900 with the
true actions, each conditioned on all real frames before t0 (history 0..t0-1); the predicted latent z-hat is fed back
into the history, as in training rollouts. Each predicted frame is decoded and scored by the frozen judge with the
true pose of that step: wall/free accuracy on the ray-cast-visible tiles, by category relative to real data before
t0 (seen, by age since the last real sighting; never seen), object-in-view accuracy, object position MSE; plus image
MSE and the cosine between z-hat and the encoder latent of the real frame (free-run z-hat gap). D uses the free-run
oracle (only real steps before t0, pilot_mm/oracle.py).

One-step (filtered): teacher-forced predictions of frames 501..1000 from real histories; judge accuracy by
in-window / memory / novel; the z-hat gap (cosine; judge accuracy on frames decoded from z-hat vs from real z).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import unpack_vis
from .geom import geom_freerun
from .judge import frame_targets
from .oracle import CAT_INWIN, CAT_MEM, CAT_NOVEL, categories_and_oracle, oracle_freerun, seen_age_freerun

T0S = (500, 600, 700, 800, 900)
HORIZON = 100
HBINS = ((1, 10), (11, 25), (26, 50), (51, 100), (1, 100))
AGE_BINS = ((1, 25), (26, 100), (101, 300), (301, 10 ** 6))


def _acc_add(tot, key, correct, n):
    c, m = tot.get(key, (0.0, 0.0))
    tot[key] = (c + float(correct), m + float(n))


def _class_add(tot, prefix, pw, w, m):
    """Exact additive wall/free confusion counts so combine(parts) pools balanced accuracy and wall F1 exactly."""
    wm = w & m
    fm = (~w) & m
    pm = pw & m
    tp = (pw & wm).sum()
    tn = ((~pw) & fm).sum()
    _acc_add(tot, f"wall_rec_{prefix}", tp, wm.sum())
    _acc_add(tot, f"free_rec_{prefix}", tn, fm.sum())
    _acc_add(tot, f"wall_prec_{prefix}", tp, pm.sum())


def _finish(tot):
    return {k: (c / m if m else float("nan")) for k, (c, m) in tot.items()} | {k + "_n": m for k, (c, m) in tot.items()}


def _traj_targets(data, i, lab):
    """Judge targets for every step of trajectory i: wall [T,81], vis [T,81], obj [T,3], vec [T,3,2]."""
    vis = unpack_vis(lab["vis"][i]).reshape(-1, 81)
    T = vis.shape[0]
    return frame_targets(np.repeat(lab["layout"][i][None], T, 0), vis, lab["targets_pos"][i], lab["targets_vec"][i])


@torch.no_grad()
def freerun_eval(model, judge, data, lab, idx, dev, t0s=T0S, horizon=HORIZON, bs_traj=8, gen_seed=0, real_only=False):
    """data: TrajData (images, act, pose); lab: labels dict with vis, layout, targets_pos, targets_vec (same order);
    idx: trajectory indices to evaluate. Returns a flat dict of metrics.

    real_only (evaluation only, user 25 Dec; as E-real on the grid): retrieval candidates are restricted to real
    steps before t0 (j <= t0-1), so memory never holds a generated item. Only for retrieval variants with a scorer
    (B, Bc, Bh, E). Runs one t0 at a time, because the grid predictor's restriction is a single step index."""
    if real_only:
        assert model.variant in REAL_ONLY_VARIANTS, model.variant
        if model.variant == "Geom":
            return _finish(_freerun_core(model, judge, data, lab, idx, dev, t0s, horizon, bs_traj, gen_seed, {}, real_only=True))
        tot = {}
        try:
            for s0 in t0s:
                model.predictor.real_upto = s0 - 1
                # one t0 per pass, so len(t0s) times more trajectories per batch keeps the rows per pass the same
                _freerun_core(model, judge, data, lab, idx, dev, (s0,), horizon, bs_traj * len(t0s), gen_seed + s0, tot)
        finally:
            model.predictor.real_upto = None
        return _finish(tot)
    assert getattr(model.predictor, "real_upto", None) is None
    return _finish(_freerun_core(model, judge, data, lab, idx, dev, t0s, horizon, bs_traj, gen_seed, {}, real_only=False))


REAL_ONLY_VARIANTS = ("B", "Bc", "Bh", "E", "Geom")


@torch.no_grad()
def _freerun_core(model, judge, data, lab, idx, dev, t0s, horizon, bs_traj, gen_seed, tot, real_only=False):
    model.eval()
    pred = model.predictor
    W = model.W
    incremental = hasattr(pred, "full_pass")
    gen = torch.Generator(device=dev).manual_seed(gen_seed)
    nt = len(t0s)
    for a in range(0, len(idx), bs_traj):
        ids = idx[a:a + bs_traj]
        items = [data[i] for i in ids]
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):   # encoder in groups of 8 trajectories (memory)
            Hreal = torch.cat([model.encoder(img[e:e + 8]).float() for e in range(0, img.shape[0], 8)])
        B, T = A.shape
        rows = torch.arange(B, device=dev).repeat_interleave(nt)            # row = (trajectory, t0)
        t0 = torch.tensor(list(t0s) * B, device=dev)
        R = rows.shape[0]
        rr = torch.arange(R, device=dev)
        tg = [_traj_targets(data, i, lab) for i in ids]
        wall = torch.from_numpy(np.stack([x[0] for x in tg])).to(dev)
        vis = torch.from_numpy(np.stack([x[1] for x in tg])).to(dev)
        obj = torch.from_numpy(np.stack([x[2] for x in tg])).to(dev)
        vec = torch.from_numpy(np.stack([x[3] for x in tg])).float().to(dev)
        visn = [x[1] for x in tg]
        age = torch.from_numpy(np.stack([seen_age_freerun(visn[b], s0, horizon) for b in range(B) for s0 in t0s])).to(dev)  # [R,h,81]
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
                o = torch.from_numpy(
                    geom_freerun(pb[:, :2], pb[:, 2:], s0, horizon, W, model.k, real_only=real_only).astype(np.int64)
                ).to(dev)
                OI[r, s0:s0 + horizon] = o
        H = Hreal[rows].clone()
        Ar, Pr = A[rows], P[rows]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if incremental:
                feats_all, cache = pred.full_pass(Hreal, A, P)
                state = pred.rollout_init(cache, rows, t0 - 1)
            zhat = None
            for i in range(horizon):
                s = t0 + i                                                   # target frame
                info = {}
                if incremental:
                    h = feats_all[rows, t0 - 1] if i == 0 else pred.rollout_step(state, zhat, Ar[rr, s - 1], Pr[rr, s - 1], s - 1)
                else:
                    h, info = pred.features(H, Ar, Pr, (s - 1)[:, None], OI, gen)
                    h = h[:, 0]
                zhat = model.head(h).float()
                H[rr, s] = zhat
                frame = model.decoder(zhat).float().clamp(0, 1)
                b_ = rows
                real = img[b_, s]
                lw, lo, lv = judge(frame, P[b_, s])
                pw = lw.float() > 0
                w = wall[b_, s]
                ok = (pw == w)
                v = vis[b_, s]
                ag = age[:, i]
                cos = F.cosine_similarity(zhat, Hreal[b_, s], dim=-1)
                mse = ((frame - real.float() / 255.0) ** 2).mean((1, 2, 3))
                oko = ((lo.float() > 0) == obj[b_, s])
                se = (((lv.float() - vec[b_, s]) ** 2).sum(-1) * obj[b_, s])
                seen = v & (ag > 0)
                retr_stats = None
                if "sel" in info:
                    sel = info["sel"][:, 0]                                  # [R, k]
                    selv = info["selv"][:, 0]                                # [R, k]
                    selc = sel.clamp(min=0)
                    real_sel = selv & (sel <= (t0[:, None] - 1))
                    sv = vis[b_[:, None], selc]                              # [R, k, 81]
                    shown_all = (sv & selv[:, :, None]).any(1)
                    shown_real = (sv & real_sel[:, :, None]).any(1)
                    useful = (sv & seen[:, None, :]).any(-1) & selv
                    has_seen = seen.any(-1)
                    seen_cnt = seen.sum(-1).clamp(min=1).float()
                    jc_all = (shown_all & seen).sum(-1).float() / seen_cnt
                    jc_real = (shown_real & seen).sum(-1).float() / seen_cnt
                    retr_stats = (real_sel.sum(), selv.sum(), useful.sum(),
                                  jc_all[has_seen].sum(), jc_real[has_seen].sum(), has_seen.sum())
                for lo_, hi_ in HBINS:
                    if not (lo_ <= i + 1 <= hi_):
                        continue
                    hb = f"h{lo_}_{hi_}"
                    _acc_add(tot, f"tile_all_{hb}", (ok & v).sum(), v.sum())
                    _class_add(tot, f"all_{hb}", pw, w, v)
                    nev = v & (ag == -2)
                    _acc_add(tot, f"tile_never_{hb}", (ok & nev).sum(), nev.sum())
                    _acc_add(tot, f"tile_seen_{hb}", (ok & seen).sum(), seen.sum())
                    _class_add(tot, f"seen_{hb}", pw, w, seen)
                    for alo, ahi in AGE_BINS:
                        m = seen & (ag >= alo) & (ag <= ahi)
                        _acc_add(tot, f"tile_seen_age{alo}_{ahi}_{hb}", (ok & m).sum(), m.sum())
                        _class_add(tot, f"seen_age{alo}_{ahi}_{hb}", pw, w, m)
                    if retr_stats is not None:
                        n_real, n_sel, n_use, jc_a, jc_r, n_hs = retr_stats
                        _acc_add(tot, f"retr_frac_real_{hb}", n_real, n_sel)
                        _acc_add(tot, f"retr_useful_rate_{hb}", n_use, n_sel)
                        _acc_add(tot, f"retr_joint_cov_{hb}", jc_a, n_hs)
                        _acc_add(tot, f"retr_joint_cov_real_{hb}", jc_r, n_hs)
                    _acc_add(tot, f"obj_{hb}", oko.sum(), oko.numel())
                    _acc_add(tot, f"vecmse_{hb}", se.sum(), obj[b_, s].sum())
                    _acc_add(tot, f"imgmse_{hb}", mse.sum(), R)
                    _acc_add(tot, f"cos_zhat_z_{hb}", cos.sum(), R)
    return tot


@torch.no_grad()
def onestep_eval(model, judge, data, lab, idx, dev, lo=500, bs_traj=4, chunk=128, gen_seed=0):
    """Teacher-forced one-step predictions of frames lo+1..T-1 (targets t = lo..T-2). Judge accuracy by category
    (in window / memory / novel) on frames decoded from z-hat; and on frames decoded from the real latent z of the
    same frame (z-hat gap, launch rule); cosine(z-hat, z)."""
    model.eval()
    pred = model.predictor
    gen = torch.Generator(device=dev).manual_seed(gen_seed)
    tot = {}
    for a in range(0, len(idx), bs_traj):
        ids = idx[a:a + bs_traj]
        items = [data[i] for i in ids]
        img = torch.stack([it["image"] for it in items]).to(dev)
        A = torch.stack([it["act"] for it in items]).to(dev)
        P = torch.stack([it["pose"] for it in items]).to(dev)
        OI = torch.stack([it["oracle"] for it in items]).to(dev) if "oracle" in items[0] else None
        B, T = A.shape
        tg = [_traj_targets(data, i, lab) for i in ids]
        wall = torch.from_numpy(np.stack([x[0] for x in tg])).to(dev)
        vis = torch.from_numpy(np.stack([x[1] for x in tg])).to(dev)
        cat = torch.from_numpy(np.stack([categories_and_oracle(x[1], model.W, model.k)[0] for x in tg])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            H = model.encoder(img)
            feats_all = pred.full_pass(H, A, P)[0] if hasattr(pred, "full_pass") else None
            for c0 in range(lo, T - 1, chunk):
                t = torch.arange(c0, min(c0 + chunk, T - 1), device=dev)[None].expand(B, -1)
                ar = torch.arange(B, device=dev)[:, None]
                info = {}
                if feats_all is not None:
                    h = feats_all[ar, t]
                else:
                    h, info = pred.features(H, A, P, t, OI, gen)
                zhat = model.head(h).float()
                zreal = H[ar, t + 1].float()
                s = t + 1
                Ps = P[ar, s].reshape(-1, 4)
                w_all = wall[ar, s].reshape(-1, 81)
                v = vis[ar, s].reshape(-1, 81)
                cs = cat[ar, s].reshape(-1, 81)
                if "sel" in info:
                    sel = info["sel"]                                        # [B, M, k]
                    selv = info["selv"]                                      # [B, M, k]
                    selc = sel.clamp(min=0)
                    bi = torch.arange(B, device=dev)[:, None, None]
                    sv = vis[bi, selc]                                       # [B, M, k, 81]
                    mem_m = (vis[ar, s] & (cat[ar, s] == CAT_MEM))           # [B, M, 81]
                    has_mem = mem_m.any(-1)                                  # [B, M]
                    shown_mem = (sv & selv[..., None]).any(2)                # [B, M, 81]
                    jc_mem = (shown_mem & mem_m).sum(-1).float() / mem_m.sum(-1).clamp(min=1).float()
                    useful_mem = (sv & mem_m[:, :, None, :]).any(-1) & selv
                    _acc_add(tot, "retr_joint_cov_mem", jc_mem[has_mem].sum(), has_mem.sum())
                    _acc_add(tot, "retr_useful_rate_mem", (useful_mem & has_mem[..., None]).sum(),
                             (selv & has_mem[..., None]).sum())
                for name, z in (("zhat", zhat), ("realz", zreal)):
                    frame = model.decoder(z).float().clamp(0, 1).reshape(-1, 64, 64, 3)
                    lw = judge(frame, Ps)[0].float() > 0
                    ok = (lw == w_all)
                    _acc_add(tot, f"tile_all_{name}", (ok & v).sum(), v.sum())
                    _class_add(tot, f"all_{name}", lw, w_all, v)
                    for cn, cv in (("inwin", CAT_INWIN), ("memory", CAT_MEM), ("novel", CAT_NOVEL)):
                        m = v & (cs == cv)
                        _acc_add(tot, f"tile_{cn}_{name}", (ok & m).sum(), m.sum())
                        _class_add(tot, f"{cn}_{name}", lw, w_all, m)
                    _acc_add(tot, f"imgmse_{name}", ((frame - img[ar, s].reshape(-1, 64, 64, 3).float() / 255) ** 2).mean((1, 2, 3)).sum(), frame.shape[0])
                _acc_add(tot, "cos_zhat_z", F.cosine_similarity(zhat, zreal, dim=-1).sum(), zhat[..., 0].numel())
    return _finish(tot)
