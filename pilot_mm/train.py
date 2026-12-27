"""Memory Maze world-model training (decoder architecture, image MSE, latent matching).

python -m pilot_mm.train --variant A --seed 0 --steps 50000 --lm 0.1 --out runs_mm [--stop_at 10000 --snap_at 5000,10000]

Recipe (approved, REPORT Part 4): batch 8 whole 1,001-frame trajectories; per trajectory 128 teacher-forced
next-frame targets + 16 four-step rollouts (predicted z-hat fed back into the history); 1,536 decoded frames per
step; AdamW 3e-4, warmup 1,000, cosine to 10%; bf16 autocast; grad clip 1. Latent matching (option 3):
loss = image MSE (tf + rollout) + lm * (MSE(z-hat_tf, sg z) + mean over rollout steps), shared module
pilot/latent_match.py; at lm = 0 the latent terms are logged but not added. B-soft2hard (Bh): soft over all
candidates for the first 20% of steps, geometric narrowing to k = 8 by 50% (pilot.train.bh_k, unchanged).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .models import MMWorldModel, image_mse, param_report  # sets PILOT_N_AGE=25 before pilot.models
from . import dataset as ds
from .data import unpack_vis
from .geom import rollout_geom_masked
from .oracle import rollout_oracle_masked
from pilot.latent_match import latent_match_loss
from pilot.train import bh_k, lr_at

RECIPE = dict(
    batch_traj=8, tf_targets=128, rollout_starts=16, rollout_len=4,
    lr=3e-4, betas=(0.9, 0.95), weight_decay=0.05, warmup=1000, min_lr_frac=0.1, grad_clip=1.0,
    W=16, k=8, soft_end=0.2, hard_from=0.5,
    val_traj=32,
)


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def collapse_stats(z, n=2048, seed=0):
    """z [..., D] -> mean per-dimension std over frames, effective rank (exp entropy of normalised singular values)."""
    z = z.reshape(-1, z.shape[-1]).float()
    g = torch.Generator(device=z.device).manual_seed(seed)
    z = z[torch.randperm(z.shape[0], generator=g, device=z.device)[:n]]
    std = z.std(0).mean().item()
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    return std, float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


def _build_masked_rollout_oi(model, b, OI, rows, s, L, W, k, dev):
    """For D and Geom when L > W, replace rollout steps i >= W with exact j < s masked greedy-cover picks.

    When L <= W (e.g. L = 4), s + i - W < s already holds for every step, so OIr = OI[rows] is returned untouched
    (zero overhead, bit-exact with current code).
    """
    if OI is None:
        return None
    if L <= W or model.variant not in ("D", "Geom"):
        return OI[rows]
    OIr = OI[rows].clone()
    rows_cpu = rows.detach().cpu().numpy()
    s_cpu = s.detach().cpu().numpy()
    if model.variant == "D":
        assert "vis_packed" in b, "D with L > W requires b['vis_packed'] for exact j < s masking"
        vp = b["vis_packed"].detach().cpu().numpy()
        unpacked = [unpack_vis(vp[bi]).reshape(vp.shape[1], 81) for bi in range(vp.shape[0])]
        for r_idx, (bi, sr) in enumerate(zip(rows_cpu, s_cpu)):
            masked = rollout_oracle_masked(unpacked[int(bi)], int(sr), L, W=W, k=k)
            OIr[r_idx, int(sr) + W + 1:int(sr) + L + 1] = torch.from_numpy(masked[W:]).to(dev)
    elif model.variant == "Geom":
        assert "frustum_packed" in b, "Geom with L > W requires b['frustum_packed'] for exact j < s masking"
        fp = b["frustum_packed"].detach().cpu().numpy()
        unpacked = [unpack_vis(fp[bi]).reshape(fp.shape[1], 81) for bi in range(fp.shape[0])]
        for r_idx, (bi, sr) in enumerate(zip(rows_cpu, s_cpu)):
            masked = rollout_geom_masked(unpacked[int(bi)], int(sr), L, W=W, k=k)
            OIr[r_idx, int(sr) + W + 1:int(sr) + L + 1] = torch.from_numpy(masked[W:]).to(dev)
    return OIr


def compute_loss(model, b, rng, R, gen):
    img, A, P = b["image"], b["act"], b["pose"]
    OI = b.get("oracle")
    B, T = A.shape
    dev = A.device
    H = model.encoder(img)                                                     # [B,T,DZ], LayerNorm-ed
    ar = torch.arange(B, device=dev)[:, None]
    pred = model.predictor
    incremental = hasattr(pred, "full_pass")                                    # C, G
    t = torch.from_numpy(rng.integers(0, T - 1, size=(B, R["tf_targets"]))).to(dev)
    if incremental:
        feats_all, cache = pred.full_pass(H, A, P)
        h_tf = feats_all[ar, t]
    else:
        pred.real_upto = None
        h_tf, _ = pred.features(H, A, P, t, OI, gen)
    z_tf = model.head(h_tf)
    loss_tf = image_mse(model.decoder(z_tf), img[ar, t + 1])
    lm_tf = latent_match_loss(z_tf, H[ar, t + 1])
    nR, L = R["rollout_starts"], R["rollout_len"]
    s = torch.from_numpy(rng.integers(0, T - L, size=(B * nR,))).to(dev)
    rows = torch.arange(B, device=dev).repeat_interleave(nR)
    rr = torch.arange(B * nR, device=dev)
    losses, lm_ro = [], []
    if incremental:
        state = pred.rollout_init(cache, rows, s)
        zhat = None
        for i in range(L):
            if i == 0:
                h = feats_all[rows, s][:, None]
            else:
                h = pred.rollout_step(state, zhat[:, 0], A[rows, s + i], P[rows, s + i], s + i)[:, None]
            zhat = model.head(h)
            losses.append(image_mse(model.decoder(zhat), img[rows, s + i + 1][:, None]))
            lm_ro.append(latent_match_loss(zhat, H[rows, s + i + 1][:, None]))
    else:
        Hr, Ar, Pr = H[rows], A[rows], P[rows]
        OIr = _build_masked_rollout_oi(model, b, OI, rows, s, L, R["W"], R["k"], dev)
        # Hard pre-rollout real-only candidate mask (j < s, i.e. j <= s - 1) for every retrieval variant
        prev_ru = pred.real_upto
        pred.real_upto = s - 1
        try:
            for i in range(L):
                ti = (s + i)[:, None]
                h, _ = pred.features(Hr, Ar, Pr, ti, OIr, gen)
                zhat = model.head(h)
                losses.append(image_mse(model.decoder(zhat), img[rows, s + i + 1][:, None]))
                lm_ro.append(latent_match_loss(zhat, H[rows, s + i + 1][:, None]))
                Hr = Hr.clone()
                Hr[rr, s + i + 1] = zhat[:, 0].to(Hr.dtype)
        finally:
            pred.real_upto = prev_ru
    loss_ro = torch.stack(losses).mean()
    lm_ro_m = torch.stack(lm_ro).mean()
    loss = loss_tf + loss_ro
    if model.lm > 0:
        loss = loss + model.lm * (lm_tf + lm_ro_m)
    logs = {"loss_tf": loss_tf.item(), "loss_ro": loss_ro.item(), "loss_lm_tf": lm_tf.item(), "loss_lm_ro": lm_ro_m.item()}
    return loss, logs, H


@torch.no_grad()
def val_loss(model, val_batches, R, dev):
    """Fixed validation batches (same trajectories, targets and rollout starts every time)."""
    was = model.training
    model.eval()
    tot = {}
    with torch.random.fork_rng(devices=[dev]):
        torch.manual_seed(54321)
        gen = torch.Generator(device=dev).manual_seed(12345)
        rng = np.random.default_rng(12345)
        for b in val_batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logs, H = compute_loss(model, to_dev(b, dev), rng, R, gen)
            for k, v in logs.items():
                tot[k] = tot.get(k, 0) + v / len(val_batches)
    if was:
        model.train()
    return tot


def run_name(variant, seed, lm):
    return f"mm_{variant}_s{seed}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lm", type=float, required=True)
    ap.add_argument("--out", default="runs_mm")
    ap.add_argument("--manifest", default=ds.MANIFEST)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--snap_at", default="")
    ap.add_argument("--stop_at", type=int, default=None)
    ap.add_argument("--train_traj", type=int, default=None, help="smoke test only: use a slice")
    ap.add_argument("--rollout_len", type=int, default=RECIPE["rollout_len"],
                    help="training rollout horizon L (default 4; configurable > W = 16, e.g. 32)")
    ap.add_argument("--rollout_starts", type=int, default=None,
                    help="rollout starts per trajectory nR (default 16; e.g. 2 for iso-frame L=32 on 8 GB)")
    ap.add_argument("--window_dropout", type=float, default=0.0,
                    help="separate Bh-only ablation: drop prob on past local-window frames 0..W-2 (OFF by default)")
    args = ap.parse_args(argv)
    snaps = {int(x) for x in args.snap_at.split(",") if x}
    R = dict(RECIPE)
    R["rollout_len"] = int(args.rollout_len)
    if args.rollout_starts is not None:
        R["rollout_starts"] = int(args.rollout_starts)
    R["window_dropout"] = float(args.window_dropout)
    assert 0.0 <= R["window_dropout"] < 1.0, "window_dropout must be in [0, 1)"
    if R["window_dropout"] > 0.0 and args.variant != "Bh":
        raise ValueError("--window_dropout > 0 is reserved as a separate Bh-only ablation")
    name = run_name(args.variant, args.seed, args.lm)
    rdir = os.path.join(args.out, name)
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "train_done.json")):
        print(f"{name}: training already done")
        return
    if args.variant == "Bh" and not os.path.exists(CHUNK_TABLE) and args.stop_at is None:
        # Only measure the 8 GB chunk table when total VRAM < 24 GiB (large GPUs run chunks=1 directly)
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
        if vram_gib < 24.0:
            import subprocess
            import sys
            rc = subprocess.run([sys.executable, "-m", "pilot_mm.bh_chunks", "--out", CHUNK_TABLE]).returncode
            print(f"Bh chunk table measured (rc={rc}): {os.path.exists(CHUNK_TABLE)}", flush=True)
    dev = torch.device("cuda")
    man = ds.load_manifest(args.manifest)
    logf = open(os.path.join(rdir, "train_log.jsonl"), "a")

    def log(d):
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    train_names = man["train"][:args.train_traj] if args.train_traj else man["train"]
    with_oracle = args.variant == "D"
    with_geom = args.variant == "Geom"
    need_l_gt_w = R["rollout_len"] > R["W"]
    train = ds.TrajData(train_names, "train", with_oracle=with_oracle, with_geom=with_geom,
                        with_vis_packed=(with_oracle and need_l_gt_w),
                        with_geom_frustum=(with_geom and need_l_gt_w))
    val = ds.TrajData(man["val"], "val", with_oracle=with_oracle, with_geom=with_geom,
                      with_vis_packed=(with_oracle and need_l_gt_w),
                      with_geom_frustum=(with_geom and need_l_gt_w))
    vb = [ds.batch_indices(999, i, len(val), R["batch_traj"]) for i in range(R["val_traj"] // R["batch_traj"])]
    val_batches = [torch.utils.data.default_collate([val[i] for i in idx]) for idx in vb]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = MMWorldModel(args.variant, W=R["W"], k=R["k"], lm=args.lm).to(dev)
    if hasattr(model.predictor, "window_dropout"):
        model.predictor.window_dropout = R["window_dropout"]
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": R["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=R["lr"], betas=R["betas"])
    gen = torch.Generator(device=dev).manual_seed(args.seed + 4242)
    ckpt_latest = os.path.join(rdir, "ckpt_latest.pt")
    start, elapsed_prev = 0, 0.0
    if os.path.exists(ckpt_latest):
        ck = torch.load(ckpt_latest, map_location=dev, weights_only=False)
        assert ck["manifest"] == man["sha256"], "training list changed since this run started; refusing to resume"
        assert ck["lm"] == args.lm and ck["variant"] == args.variant and ck["n_train"] == len(train)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].cpu())
        torch.set_rng_state(ck["torch_rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start, elapsed_prev = ck["step"], ck["elapsed"]
        log({"resumed_at": start})
    else:
        torch.save({"model": model.state_dict(), "step": 0}, os.path.join(rdir, "ckpt_init.pt"))
    meta = {"name": name, "args": vars(args), "recipe": R, "params": param_report(model), "n_train": len(train),
            "n_val": len(val), "manifest_sha256": man["sha256"], "val_rule": man["val_rule"], "lm": args.lm,
            "variant": args.variant, "seed": args.seed, "torch": torch.__version__}
    json.dump(meta, open(os.path.join(rdir, "meta.json"), "w"))
    log({"meta": meta})

    def save(step, path, full=True):
        d = {"model": model.state_dict(), "step": step, "lm": args.lm, "variant": args.variant,
             "manifest": man["sha256"], "n_train": len(train)}
        if full:
            d.update(opt=opt.state_dict(), gen=gen.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(), elapsed=elapsed_prev + time.time() - t0)
        torch.save(d, path + ".tmp")
        os.replace(path + ".tmp", path)

    vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3) if dev.type == "cuda" else 0.0
    chunk_table = load_chunk_table(vram_gib=vram_gib) if args.variant == "Bh" else None
    floor_path = os.path.join(rdir, "bh_chunk_floor.json")
    chunk_floor = {int(c): s for c, s in json.load(open(floor_path)).items()} if os.path.exists(floor_path) else {}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    t_prev, t_data = time.time(), 0.0
    model.train()
    it = iter(ds.loader(train, args.seed, start, args.steps, R["batch_traj"], args.workers))
    for step in range(start, args.steps):
        td = time.time()
        b = to_dev(next(it), dev)
        t_data += time.time() - td
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, R)
        if args.variant == "Bh":
            model.predictor.k_train = bh_k(step, args.steps, b["act"].shape[1], R)
        model.predictor.train_step = step
        rng = np.random.default_rng([args.seed, step, 11])          # targets / rollout starts: per step, resumable
        nch = bh_chunks(model.predictor.k_train, chunk_table, chunk_floor) if args.variant == "Bh" else 1
        opt.zero_grad(set_to_none=True)
        if nch == 1:
            gen_st = gen.get_state() if args.variant == "Bh" else None
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, logs, H = compute_loss(model, b, rng, R, gen)
                loss.backward()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if args.variant != "Bh" or "out of memory" not in str(e).lower():
                    raise
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                gen.set_state(gen_st)
                nch = 2
                kk = model.predictor.k_train or 8
                chunk_floor[nch] = min(chunk_floor.get(nch, kk), kk)
                json.dump(chunk_floor, open(floor_path, "w"))
                rng = np.random.default_rng([args.seed, step, 11])
                print(f"step {step}: out of memory at chunks=1, escalating to {nch} chunks", flush=True)
        if nch > 1:
            # Bh only (user, 25 Dec): exact memory fix while the candidate count needs it; same loss and gradients
            while True:
                try:
                    lv, logs = loss_backward_exact(model, b, rng, R, gen, chunks=nch)
                    break
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    if "out of memory" not in str(e).lower() or nch >= 8:
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    nch *= 2                                         # more chunks: still exact; redo this step
                    kk = model.predictor.k_train or 8
                    chunk_floor[nch] = min(chunk_floor.get(nch, kk), kk)
                    json.dump(chunk_floor, open(floor_path, "w"))
                    rng = np.random.default_rng([args.seed, step, 11])
                    print(f"step {step}: out of memory, now {nch} chunks", flush=True)
            loss = torch.tensor(lv)
            logs = dict(logs, chunks=nch)
            H = None
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), R["grad_clip"])
        opt.step()
        if step % 100 == 0:
            if H is None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    H = model.encoder(b["image"])
            zs, zr = collapse_stats(H.detach(), seed=step)
            n = 1 if step == start else 100
            log({"step": step, "loss": loss.item(), "grad_norm": gn.item(), "lr": opt.param_groups[0]["lr"],
                 "sec_per_step": (time.time() - t_prev) / n, "data_wait_per_step": t_data / n,
                 "z_std_per_dim": zs, "z_effective_rank": zr,
                 "peak_vram_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                 **({"k_train": model.predictor.k_train} if args.variant == "Bh" else {}), **logs})
            t_prev, t_data = time.time(), 0.0
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            log({"step": step + 1, "val": val_loss(model, val_batches, R, dev)})
        if step + 1 in snaps:
            save(step + 1, os.path.join(rdir, f"ckpt_step{step + 1}.pt"), full=False)
        stop_now = args.stop_at is not None and step + 1 == args.stop_at and step + 1 < args.steps
        if ((step + 1) % args.ckpt_every == 0 or stop_now) and step + 1 < args.steps:
            save(step + 1, ckpt_latest)
        if stop_now:
            log({"stopped_at": step + 1})
            json.dump({"step": step + 1}, open(os.path.join(rdir, "stopped.json"), "w"))
            return
    save(args.steps, os.path.join(rdir, "ckpt_final.pt"))
    json.dump({"train_seconds": elapsed_prev + time.time() - t0, "peak_vram_mib": torch.cuda.max_memory_allocated() / 2 ** 20},
              open(os.path.join(rdir, "train_done.json"), "w"))
    if os.path.exists(ckpt_latest):
        os.remove(ckpt_latest)
    print(f"{name}: training done")



# ------------------------------------------------------------------ exact memory fixes (measurement only so far)
CHUNK_TABLE = "results/mm_bh_chunks.json"


def load_chunk_table(path=CHUNK_TABLE, vram_gib: float = 0.0, bypass_gib: float = 24.0):
    """{chunks: largest k_train measured to fit} from pilot_mm.bh_chunks (measured on 8 GB RTX 3060 Ti).
    On GPUs with >= 24 GiB total VRAM (e.g. 48/80 GB), bypasses the 8 GB table and starts at chunks = 1
    (keeping the dynamic OOM-retry floor intact if a wide soft phase ever exceeds VRAM)."""
    if vram_gib >= bypass_gib:
        return {1: 10 ** 9}
    if os.path.exists(path):
        return {int(c): k for c, k in json.load(open(path))["max_k"].items()}
    return {1: 8, 4: 10 ** 9}


def bh_chunks(k_train, table, floor=None):
    """Fewest chunks whose measured limit covers k_train (k_train None = hard phase, k = 8). The maths is identical
    for any chunk count. `floor` ({chunks: k}) is written after an out-of-memory error in this run: from then on,
    at least that many chunks whenever k_train >= k."""
    k = 8 if k_train is None else k_train
    c = next((c for c in sorted(table) if k <= table[c]), max(table))
    return max([c] + [fc for fc, fk in (floor or {}).items() if k >= fk])


def loss_backward_exact(model, b, rng, R, gen, chunks=1, ckpt=False):
    """Same loss and gradients as `compute_loss(...)[0].backward()` (window predictors), computed with less memory:
    - chunks: the 128 teacher-forced targets per trajectory and the 16 x B rollout rows are split into `chunks`
      equal parts; each part's share of the loss is back-propagated separately and the gradients add up to the
      full gradient (the encoder runs once; its gradient is accumulated on a detached copy and passed back once);
    - ckpt: activation (gradient) checkpointing of each predictor call (recomputed in the backward pass).
    Targets and rollout starts are drawn from `rng` in the same order as compute_loss. Call under no autocast;
    autocast (bf16) is applied inside. Returns (loss value, logs) like compute_loss."""
    from torch.utils.checkpoint import checkpoint
    img, A, P = b["image"], b["act"], b["pose"]
    OI = b.get("oracle")
    B, T = A.shape
    dev = A.device
    pred = model.predictor
    assert not hasattr(pred, "full_pass"), "window predictors only"
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")
    with ac():
        H = model.encoder(img)
    Hd = H.detach().requires_grad_(True)
    t = torch.from_numpy(rng.integers(0, T - 1, size=(B, R["tf_targets"]))).to(dev)
    nR, L = R["rollout_starts"], R["rollout_len"]
    s = torch.from_numpy(rng.integers(0, T - L, size=(B * nR,))).to(dev)
    rows_all = torch.arange(B, device=dev).repeat_interleave(nR)
    M, NR = t.shape[1], rows_all.shape[0]
    assert M % chunks == 0 and NR % chunks == 0
    feat = (lambda *a: checkpoint(lambda *x: pred.features(*x)[0], *a, use_reentrant=False)) if ckpt else (lambda *a: pred.features(*a)[0])
    ar = torch.arange(B, device=dev)[:, None]
    tot = {"loss_tf": 0.0, "loss_ro": 0.0, "loss_lm_tf": 0.0, "loss_lm_ro": 0.0}
    lm = model.lm
    OIr_all = _build_masked_rollout_oi(model, b, OI, rows_all, s, L, R["W"], R["k"], dev)
    prev_ru = pred.real_upto
    try:
        for c in range(chunks):
            with ac():
                pred.real_upto = None
                tc = t[:, c * M // chunks:(c + 1) * M // chunks]
                h = feat(Hd, A, P, tc, OI, gen)
                z = model.head(h)
                l_tf = image_mse(model.decoder(z), img[ar, tc + 1])
                lm_tf = latent_match_loss(z, Hd[ar, tc + 1])
                sel = torch.arange(c * NR // chunks, (c + 1) * NR // chunks, device=dev)
                rows, sc = rows_all[sel], s[sel]
                rr = torch.arange(sel.shape[0], device=dev)
                Hr, Ar, Pr = Hd[rows], A[rows], P[rows]
                OIr = OIr_all[sel] if OIr_all is not None else None
                pred.real_upto = sc - 1
                lro, lmro = [], []
                for i in range(L):
                    h = feat(Hr, Ar, Pr, (sc + i)[:, None], OIr, gen)
                    zh = model.head(h)
                    lro.append(image_mse(model.decoder(zh), img[rows, sc + i + 1][:, None]))
                    lmro.append(latent_match_loss(zh, Hd[rows, sc + i + 1][:, None]))
                    Hr = Hr.clone()
                    Hr[rr, sc + i + 1] = zh[:, 0].to(Hr.dtype)
                l_ro, lm_ro = torch.stack(lro).mean(), torch.stack(lmro).mean()
                part = (l_tf + (lm * lm_tf if lm > 0 else 0)) / chunks + (l_ro + (lm * lm_ro if lm > 0 else 0)) / chunks
            part.backward()
            for k, v in (("loss_tf", l_tf), ("loss_ro", l_ro), ("loss_lm_tf", lm_tf), ("loss_lm_ro", lm_ro)):
                tot[k] += v.item() / chunks
    finally:
        pred.real_upto = prev_ru
    H.backward(Hd.grad)
    loss = tot["loss_tf"] + tot["loss_ro"] + (lm * (tot["loss_lm_tf"] + tot["loss_lm_ro"]) if lm > 0 else 0.0)
    return loss, tot


if __name__ == "__main__":
    main()
