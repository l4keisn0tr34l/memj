"""Stage 1 Memory Maze world-model training (diff and det twins).

Import-order invariant: imports `pilot_mm.models` BEFORE `pilot.models` / `pilot.train`.

Recipe (Spec v2 Section 2):
  - Same core recipe as `pilot_mm/train.py` RECIPE:
    batch_traj = 8, tf_targets = 128, rollout_starts = 16, rollout_len = 4,
    AdamW base lr = 3e-4, betas = (0.9, 0.95), weight_decay = 0.05 (0.0 on <2-D),
    warmup = 1,000, cosine decay to 10%, bf16 autocast, grad_clip = 1.0, 50k steps,
    W = 16, k = 8, Bh soft-to-hard schedule (soft_end = 0.2, hard_from = 0.5).
  - Decoupled losses (z = encoder(img), LayerNorm without affine):
      L_rec  = image_mse(decoder(z), img) on real target frames (TF mean + rollout mean).
      L_diff = MSE(F(c_in * x, c_noise, h), (sg(z_next) - c_skip * x) / c_out) in float32,
               where x = sg(z_next) + sigma * eps (z_next detached in BOTH x and target).
      L_reg  = MSE(LatentHead(h), sg(z_next)) in float32.
      Total  = L_rec + w * L_diff (or L_rec + w * L_reg). No pixel loss on predicted codes.
  - Encoder learning rate = 0.3 * base in BOTH modes (applied via `lr_scale` every step).
  - Rollout feedback: one-shot clean estimate (diff) or regression output (det), DETACHED and
    passed through `latent_norm`, with `real_upto = s - 1` during rollouts.
  - Bh chunked exact backward ported for the new losses (`loss_backward_exact`).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

# Import pilot_mm.models FIRST so PILOT_N_AGE=25 is bound before pilot.models is imported.
from pilot_mm.models import DZ, image_mse  # noqa: F401
from pilot_mm.train import CHUNK_TABLE, bh_chunks, collapse_stats, load_chunk_table, to_dev
from pilot.train import bh_k, lr_at

from . import dataset as qds
from .edm import edm_target_F, sample_sigma
from .model import Q1_MODES, Q1_VARIANTS, Q1WorldModel, param_report

RECIPE = dict(
    batch_traj=8,
    tf_targets=128,
    rollout_starts=16,
    rollout_len=4,
    lr=3e-4,
    encoder_lr_scale=0.3,
    betas=(0.9, 0.95),
    weight_decay=0.05,
    warmup=1000,
    min_lr_frac=0.1,
    grad_clip=1.0,
    W=16,
    k=8,
    soft_end=0.2,
    hard_from=0.5,
    val_traj=32,
)


def build_optimizer(model: Q1WorldModel, R: dict) -> torch.optim.AdamW:
    """AdamW with explicit `lr_scale` per param group: 0.3 for encoder groups, 1.0 for all others."""
    enc_ids = {id(p) for p in model.encoder.parameters() if p.requires_grad}
    enc_decay, enc_no_decay, oth_decay, oth_no_decay = [], [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        is_enc = id(p) in enc_ids
        if is_enc:
            (enc_no_decay if p.ndim < 2 else enc_decay).append(p)
        else:
            (oth_no_decay if p.ndim < 2 else oth_decay).append(p)

    enc_scale = float(R.get("encoder_lr_scale", 0.3))
    base_lr = float(R["lr"])
    wd = float(R["weight_decay"])
    groups = [
        {"name": "encoder_decay", "params": enc_decay, "weight_decay": wd, "lr_scale": enc_scale, "lr": base_lr * enc_scale},
        {"name": "encoder_no_decay", "params": enc_no_decay, "weight_decay": 0.0, "lr_scale": enc_scale, "lr": base_lr * enc_scale},
        {"name": "other_decay", "params": oth_decay, "weight_decay": wd, "lr_scale": 1.0, "lr": base_lr},
        {"name": "other_no_decay", "params": oth_no_decay, "weight_decay": 0.0, "lr_scale": 1.0, "lr": base_lr},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    n_grouped = sum(len(g["params"]) for g in groups)
    n_total = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_grouped == n_total, f"Param grouping mismatch: {n_grouped} != {n_total}"
    return torch.optim.AdamW(groups, lr=base_lr, betas=R["betas"])


def update_lr(opt: torch.optim.Optimizer, step: int, total_steps: int, R: dict) -> float:
    """Set every group's lr = g['lr_scale'] * lr_at(step, total_steps, R). Returns base_lr."""
    base_lr = lr_at(step, total_steps, R)
    for g in opt.param_groups:
        g["lr"] = g["lr_scale"] * base_lr
    return base_lr


def _get_precomputed_oi(model: Q1WorldModel, b: dict) -> torch.Tensor | None:
    if model.variant == "D":
        return b.get("oracle")
    if model.variant == "Geom":
        return b.get("geom")
    return None


def _draw_diff_noise(
    model: Q1WorldModel,
    B: int,
    M: int,
    NR: int,
    L: int,
    dz: int,
    dev: torch.device,
    diff_gen: torch.Generator | None,
):
    if model.mode != "diff":
        return None, None, None, None
    sigma_tf = sample_sigma((B, M), dev, generator=diff_gen)
    eps_tf = torch.randn((B, M, dz), device=dev, dtype=torch.float32, generator=diff_gen)
    sigma_ro = sample_sigma((NR, L), dev, generator=diff_gen)
    eps_ro = torch.randn((NR, L, dz), device=dev, dtype=torch.float32, generator=diff_gen)
    return sigma_tf, eps_tf, sigma_ro, eps_ro


def _pred_loss_and_feed(
    model: Q1WorldModel,
    h: torch.Tensor,
    z_next: torch.Tensor,
    sigma: torch.Tensor | None = None,
    eps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute prediction loss (float32) and detached, latent_norm-ed rollout feedback code."""
    z_tgt = z_next.detach()
    if model.mode == "diff":
        assert sigma is not None and eps is not None
        x_noisy = z_tgt.float() + sigma[..., None] * eps
        d_out, f_out = model.denoiser.forward_both(x_noisy, sigma, h)
        f_tgt = edm_target_F(z_tgt, x_noisy, sigma, sigma_data=model.denoiser.sigma_data)
        loss_pred = F.mse_loss(f_out.float(), f_tgt.float())
        z_feed = model.z_norm(d_out.detach())
        return loss_pred, z_feed
    z_hat = model.head(h)
    loss_pred = F.mse_loss(z_hat.float(), z_tgt.float())
    z_feed = z_hat.detach()
    return loss_pred, z_feed


def compute_losses(
    model: Q1WorldModel,
    b: dict,
    rng: np.random.Generator,
    R: dict,
    gen: torch.Generator | None,
    diff_gen: torch.Generator | None = None,
    w: float = 0.01,
    compute_sample_mse: bool = False,
):
    """Compute decoupled L_rec, L_pred (L_diff or L_reg), and total = L_rec + w * L_pred.

    Returns (total_loss, loss_rec, loss_pred, logs, H).
    """
    img, A, P = b["image"], b["act"], b["pose"]
    OI = _get_precomputed_oi(model, b)
    B, T = A.shape
    dev = A.device
    pred = model.predictor
    incremental = hasattr(pred, "full_pass")

    H = model.encoder(img)
    ar = torch.arange(B, device=dev)[:, None]
    t = torch.from_numpy(rng.integers(0, T - 1, size=(B, R["tf_targets"]))).to(dev)
    nR, L = R["rollout_starts"], R["rollout_len"]
    s = torch.from_numpy(rng.integers(0, T - L, size=(B * nR,))).to(dev)
    rows = torch.arange(B, device=dev).repeat_interleave(nR)
    rr = torch.arange(B * nR, device=dev)

    sigma_tf, eps_tf, sigma_ro, eps_ro = _draw_diff_noise(
        model, B, t.shape[1], rows.shape[0], L, H.shape[-1], dev, diff_gen
    )

    # Teacher-forced targets (t + 1)
    if incremental:
        feats_all, cache = pred.full_pass(H, A, P)
        h_tf = feats_all[ar, t]
    else:
        prev_ru = pred.real_upto
        pred.real_upto = None
        try:
            h_tf, _ = pred.features(H, A, P, t, OI, gen)
        finally:
            pred.real_upto = prev_ru

    z_next_tf = H[ar, t + 1]
    l_rec_tf = image_mse(model.decoder(z_next_tf), img[ar, t + 1])
    l_pred_tf, z_feed_tf = _pred_loss_and_feed(model, h_tf, z_next_tf, sigma_tf, eps_tf)

    # Multi-step rollouts (s + 1 .. s + L) with stop-grad feedback and real_upto = s - 1
    rec_ro_list, pred_ro_list = [], []
    if incremental:
        state = pred.rollout_init(cache, rows, s)
        z_feed = None
        for i in range(L):
            if i == 0:
                h = feats_all[rows, s][:, None]
            else:
                h = pred.rollout_step(state, z_feed[:, 0], A[rows, s + i], P[rows, s + i], s + i)[:, None]
            z_next_ro = H[rows, s + i + 1][:, None]
            rec_ro_list.append(image_mse(model.decoder(z_next_ro), img[rows, s + i + 1][:, None]))
            lp_i, z_feed = _pred_loss_and_feed(
                model,
                h,
                z_next_ro,
                sigma_ro[:, i : i + 1] if sigma_ro is not None else None,
                eps_ro[:, i : i + 1] if eps_ro is not None else None,
            )
            pred_ro_list.append(lp_i)
    else:
        Hr, Ar, Pr = H[rows], A[rows], P[rows]
        OIr = OI[rows] if OI is not None else None
        prev_ru = pred.real_upto
        pred.real_upto = s - 1
        try:
            for i in range(L):
                ti = (s + i)[:, None]
                h, _ = pred.features(Hr, Ar, Pr, ti, OIr, gen)
                z_next_ro = H[rows, s + i + 1][:, None]
                rec_ro_list.append(image_mse(model.decoder(z_next_ro), img[rows, s + i + 1][:, None]))
                lp_i, z_feed = _pred_loss_and_feed(
                    model,
                    h,
                    z_next_ro,
                    sigma_ro[:, i : i + 1] if sigma_ro is not None else None,
                    eps_ro[:, i : i + 1] if eps_ro is not None else None,
                )
                pred_ro_list.append(lp_i)
                Hr = Hr.clone()
                Hr[rr, s + i + 1] = z_feed[:, 0].to(Hr.dtype)
        finally:
            pred.real_upto = prev_ru

    l_rec_ro = torch.stack(rec_ro_list).mean()
    l_pred_ro = torch.stack(pred_ro_list).mean()
    loss_rec = l_rec_tf + l_rec_ro
    loss_pred = l_pred_tf + l_pred_ro
    total = loss_rec + float(w) * loss_pred

    pred_key = "loss_diff" if model.mode == "diff" else "loss_reg"
    logs = {
        "loss_rec": loss_rec.item(),
        "loss_rec_tf": l_rec_tf.item(),
        "loss_rec_ro": l_rec_ro.item(),
        "loss_pred": loss_pred.item(),
        pred_key: loss_pred.item(),
        "loss_pred_tf": l_pred_tf.item(),
        "loss_pred_ro": l_pred_ro.item(),
    }
    if compute_sample_mse:
        with torch.no_grad():
            n_mon = min(4, B)
            m_mon = min(16, t.shape[1])
            dec_sample = model.decoder(z_feed_tf[:n_mon, :m_mon]).float().clamp(0, 1)
            logs["sample_pixel_mse"] = image_mse(dec_sample, img[ar[:n_mon], t[:n_mon, :m_mon] + 1]).item()
    return total, loss_rec, loss_pred, logs, H


def loss_backward_exact(
    model: Q1WorldModel,
    b: dict,
    rng: np.random.Generator,
    R: dict,
    gen: torch.Generator | None,
    diff_gen: torch.Generator | None = None,
    w: float = 0.01,
    chunks: int = 1,
    ckpt: bool = False,
    compute_sample_mse: bool = False,
) -> tuple[float, dict[str, float]]:
    """Exact chunked backward for window predictors (Bh soft phase on 8 GB VRAM).

    Produces identical loss and gradients to `compute_losses(...)[0].backward()` for any `chunks`
    dividing `tf_targets` and `batch_traj * rollout_starts`. Draws all `(t, s, sigma, eps)` upfront
    so `chunks = 1` and `chunks > 1` see bit-identical targets and diffusion noise.
    """
    from torch.utils.checkpoint import checkpoint

    img, A, P = b["image"], b["act"], b["pose"]
    OI = _get_precomputed_oi(model, b)
    B, T = A.shape
    dev = A.device
    pred = model.predictor
    assert not hasattr(pred, "full_pass"), "loss_backward_exact supports window predictors only"

    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda"))
    with ac():
        H = model.encoder(img)
    Hd = H.detach().requires_grad_(True)

    t = torch.from_numpy(rng.integers(0, T - 1, size=(B, R["tf_targets"]))).to(dev)
    nR, L = R["rollout_starts"], R["rollout_len"]
    s = torch.from_numpy(rng.integers(0, T - L, size=(B * nR,))).to(dev)
    rows_all = torch.arange(B, device=dev).repeat_interleave(nR)
    M, NR = t.shape[1], rows_all.shape[0]
    assert M % chunks == 0 and NR % chunks == 0, f"chunks={chunks} must divide M={M} and NR={NR}"

    sigma_tf, eps_tf, sigma_ro, eps_ro = _draw_diff_noise(
        model, B, M, NR, L, H.shape[-1], dev, diff_gen
    )

    if ckpt:
        feat = lambda *a: checkpoint(lambda *x: pred.features(*x)[0], *a, use_reentrant=False)
    else:
        feat = lambda *a: pred.features(*a)[0]

    ar = torch.arange(B, device=dev)[:, None]
    tot = {"loss_rec_tf": 0.0, "loss_rec_ro": 0.0, "loss_pred_tf": 0.0, "loss_pred_ro": 0.0}
    sample_mse_val = None
    prev_ru = pred.real_upto
    try:
        for c in range(chunks):
            c0, c1 = c * M // chunks, (c + 1) * M // chunks
            r0, r1 = c * NR // chunks, (c + 1) * NR // chunks
            with ac():
                pred.real_upto = None
                tc = t[:, c0:c1]
                h_tf = feat(Hd, A, P, tc, OI, gen)
                z_next_tf = Hd[ar, tc + 1]
                l_rec_tf = image_mse(model.decoder(z_next_tf), img[ar, tc + 1])
                l_pred_tf, z_feed_tf = _pred_loss_and_feed(
                    model,
                    h_tf,
                    z_next_tf,
                    sigma_tf[:, c0:c1] if sigma_tf is not None else None,
                    eps_tf[:, c0:c1] if eps_tf is not None else None,
                )
                if compute_sample_mse and c == 0:
                    with torch.no_grad():
                        n_mon = min(4, B)
                        m_mon = min(16, tc.shape[1])
                        dec_s = model.decoder(z_feed_tf[:n_mon, :m_mon]).float().clamp(0, 1)
                        sample_mse_val = image_mse(dec_s, img[ar[:n_mon], tc[:n_mon, :m_mon] + 1]).item()

                sel = torch.arange(r0, r1, device=dev)
                rows, sc = rows_all[sel], s[sel]
                rr = torch.arange(sel.shape[0], device=dev)
                Hr, Ar, Pr = Hd[rows], A[rows], P[rows]
                OIr = OI[rows] if OI is not None else None
                pred.real_upto = sc - 1
                rec_ro_list, pred_ro_list = [], []
                for i in range(L):
                    h_ro = feat(Hr, Ar, Pr, (sc + i)[:, None], OIr, gen)
                    z_next_ro = Hd[rows, sc + i + 1][:, None]
                    rec_ro_list.append(image_mse(model.decoder(z_next_ro), img[rows, sc + i + 1][:, None]))
                    lp_i, z_feed = _pred_loss_and_feed(
                        model,
                        h_ro,
                        z_next_ro,
                        sigma_ro[sel, i : i + 1] if sigma_ro is not None else None,
                        eps_ro[sel, i : i + 1] if eps_ro is not None else None,
                    )
                    pred_ro_list.append(lp_i)
                    Hr = Hr.clone()
                    Hr[rr, sc + i + 1] = z_feed[:, 0].to(Hr.dtype)
                l_rec_ro = torch.stack(rec_ro_list).mean()
                l_pred_ro = torch.stack(pred_ro_list).mean()
                part = (l_rec_tf + l_rec_ro) / chunks + float(w) * (l_pred_tf + l_pred_ro) / chunks
            part.backward()
            tot["loss_rec_tf"] += l_rec_tf.item() / chunks
            tot["loss_rec_ro"] += l_rec_ro.item() / chunks
            tot["loss_pred_tf"] += l_pred_tf.item() / chunks
            tot["loss_pred_ro"] += l_pred_ro.item() / chunks
    finally:
        pred.real_upto = prev_ru

    H.backward(Hd.grad)
    loss_rec = tot["loss_rec_tf"] + tot["loss_rec_ro"]
    loss_pred = tot["loss_pred_tf"] + tot["loss_pred_ro"]
    total_val = loss_rec + float(w) * loss_pred
    pred_key = "loss_diff" if model.mode == "diff" else "loss_reg"
    logs = {
        "loss_rec": loss_rec,
        "loss_rec_tf": tot["loss_rec_tf"],
        "loss_rec_ro": tot["loss_rec_ro"],
        "loss_pred": loss_pred,
        pred_key: loss_pred,
        "loss_pred_tf": tot["loss_pred_tf"],
        "loss_pred_ro": tot["loss_pred_ro"],
    }
    if sample_mse_val is not None:
        logs["sample_pixel_mse"] = sample_mse_val
    return total_val, logs


@torch.no_grad()
def val_loss(model: Q1WorldModel, val_batches: list[dict], R: dict, dev: torch.device, w: float) -> dict[str, float]:
    """Fixed validation batches with deterministic seeds."""
    was = model.training
    model.eval()
    tot: dict[str, float] = {}
    gen = torch.Generator(device=dev).manual_seed(12345)
    diff_gen = torch.Generator(device=dev).manual_seed(54321)
    rng = np.random.default_rng(12345)
    for b in val_batches:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            total, _, _, logs, _ = compute_losses(model, to_dev(b, dev), rng, R, gen, diff_gen=diff_gen, w=w)
        logs_all = dict(logs, loss=total.item())
        for k, v in logs_all.items():
            tot[k] = tot.get(k, 0.0) + v / len(val_batches)
    if was:
        model.train()
    return tot


def run_name(variant: str, mode: str, seed: int, w: float) -> str:
    w_tag = f"{w:g}".replace(".", "p").replace("-", "m")
    return f"q1_{variant}_{mode}_w{w_tag}_s{seed}"


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A", choices=Q1_VARIANTS)
    ap.add_argument("--mode", default="diff", choices=Q1_MODES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--w", type=float, required=True, help="weight on L_diff (diff) or L_reg (det)")
    ap.add_argument("--out", default="runs_q1")
    ap.add_argument("--manifest", default=qds.MANIFEST)
    ap.add_argument("--root", default=qds.ROOT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--snap_at", default="")
    ap.add_argument("--stop_at", type=int, default=None)
    ap.add_argument("--train_traj", type=int, default=None, help="smoke test only: slice training list")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    snaps = {int(x) for x in args.snap_at.split(",") if x}
    R = dict(RECIPE)
    name = run_name(args.variant, args.mode, args.seed, args.w)
    rdir = os.path.join(args.out, name)
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "train_done.json")):
        print(f"{name}: training already done")
        return

    dev = torch.device(args.device)
    man = qds.load_manifest(args.manifest)
    logf = open(os.path.join(rdir, "train_log.jsonl"), "a")

    def log(d):
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    train_names = man["train"][: args.train_traj] if args.train_traj else man["train"]
    train = qds.Q1TrajData(train_names, "train", variant=args.variant, root=args.root)
    val = qds.Q1TrajData(man["val"], "val", variant=args.variant, root=args.root)
    vb = [qds.batch_indices(999, i, len(val), R["batch_traj"]) for i in range(R["val_traj"] // R["batch_traj"])]
    val_batches = [torch.utils.data.default_collate([val[i] for i in idx]) for idx in vb]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = Q1WorldModel(args.variant, args.mode, W=R["W"], k=R["k"]).to(dev)
    opt = build_optimizer(model, R)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 4242)
    diff_gen = torch.Generator(device=dev).manual_seed(args.seed + 9191)

    ckpt_latest = os.path.join(rdir, "ckpt_latest.pt")
    start, elapsed_prev = 0, 0.0
    if os.path.exists(ckpt_latest):
        ck = torch.load(ckpt_latest, map_location=dev, weights_only=False)
        assert ck["manifest"] == man["sha256"], "manifest mismatch on resume"
        assert ck["w"] == args.w and ck["variant"] == args.variant and ck["mode"] == args.mode
        assert ck["n_train"] == len(train)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].cpu())
        diff_gen.set_state(ck["diff_gen"].cpu())
        torch.set_rng_state(ck["torch_rng"].cpu())
        if dev.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start, elapsed_prev = ck["step"], ck["elapsed"]
        log({"resumed_at": start})
    else:
        torch.save({"model": model.state_dict(), "step": 0, "variant": args.variant, "mode": args.mode, "w": args.w},
                   os.path.join(rdir, "ckpt_init.pt"))

    meta = {
        "name": name,
        "args": vars(args),
        "recipe": R,
        "params": param_report(model),
        "n_train": len(train),
        "n_val": len(val),
        "manifest_sha256": man["sha256"],
        "variant": args.variant,
        "mode": args.mode,
        "w": args.w,
        "seed": args.seed,
        "torch": torch.__version__,
    }
    with open(os.path.join(rdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log({"meta": meta})

    def save(step: int, path: str, full: bool = True):
        d = {
            "model": model.state_dict(),
            "step": step,
            "w": args.w,
            "variant": args.variant,
            "mode": args.mode,
            "manifest": man["sha256"],
            "n_train": len(train),
        }
        if full:
            d.update(
                opt=opt.state_dict(),
                gen=gen.get_state(),
                diff_gen=diff_gen.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                elapsed=elapsed_prev + time.time() - t0,
            )
        torch.save(d, path + ".tmp")
        os.replace(path + ".tmp", path)

    vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3) if dev.type == "cuda" else 0.0
    chunk_table = load_chunk_table(CHUNK_TABLE, vram_gib=vram_gib) if args.variant == "Bh" else None
    floor_path = os.path.join(rdir, "bh_chunk_floor.json")
    chunk_floor = {int(c): s_ for c, s_ in json.load(open(floor_path)).items()} if os.path.exists(floor_path) else {}

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    t_prev, t_data = time.time(), 0.0
    model.train()
    it = iter(qds.loader(train, args.seed, start, args.steps, R["batch_traj"], args.workers))

    for step in range(start, args.steps):
        td = time.time()
        b = to_dev(next(it), dev)
        t_data += time.time() - td
        base_lr = update_lr(opt, step, args.steps, R)
        if args.variant == "Bh":
            model.predictor.k_train = bh_k(step, args.steps, b["act"].shape[1], R)
        model.predictor.train_step = step
        rng = np.random.default_rng([args.seed, step, 11])
        do_log = (step == 0) or (step == 1000) or (step % 100 == 0) or (step == args.steps - 1)
        nch = bh_chunks(model.predictor.k_train, chunk_table, chunk_floor) if (args.variant == "Bh" and dev.type == "cuda") else 1
        opt.zero_grad(set_to_none=True)

        if nch == 1:
            gen_st = gen.get_state() if args.variant == "Bh" else None
            dgen_st = diff_gen.get_state() if args.variant == "Bh" else None
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    loss, _, _, logs, H = compute_losses(
                        model, b, rng, R, gen, diff_gen=diff_gen, w=args.w, compute_sample_mse=do_log
                    )
                loss.backward()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if args.variant != "Bh" or "out of memory" not in str(e).lower():
                    raise
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                gen.set_state(gen_st)
                diff_gen.set_state(dgen_st)
                nch = 2
                kk = model.predictor.k_train or 8
                chunk_floor[nch] = min(chunk_floor.get(nch, kk), kk)
                json.dump(chunk_floor, open(floor_path, "w"))
                rng = np.random.default_rng([args.seed, step, 11])
                print(f"step {step}: OOM at chunks=1, escalating to {nch} chunks", flush=True)

        if nch > 1:
            while True:
                gen_st = gen.get_state()
                dgen_st = diff_gen.get_state()
                try:
                    lv, logs = loss_backward_exact(
                        model, b, rng, R, gen, diff_gen=diff_gen, w=args.w, chunks=nch, compute_sample_mse=do_log
                    )
                    break
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    if "out of memory" not in str(e).lower() or nch >= 8:
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    gen.set_state(gen_st)
                    diff_gen.set_state(dgen_st)
                    nch *= 2
                    kk = model.predictor.k_train or 8
                    chunk_floor[nch] = min(chunk_floor.get(nch, kk), kk)
                    json.dump(chunk_floor, open(floor_path, "w"))
                    rng = np.random.default_rng([args.seed, step, 11])
                    print(f"step {step}: OOM, escalating to {nch} chunks", flush=True)
            loss = torch.tensor(lv)
            logs = dict(logs, chunks=nch)
            H = None

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), R["grad_clip"])
        opt.step()

        if do_log:
            if H is None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    H = model.encoder(b["image"])
            zs, zr = collapse_stats(H.detach(), seed=step)
            n_dt = 1 if step == start else 100
            enc_lr = next(g["lr"] for g in opt.param_groups if g["name"].startswith("encoder"))
            log({
                "step": step,
                "loss": loss.item(),
                "grad_norm": gn.item(),
                "lr": base_lr,
                "encoder_lr": enc_lr,
                "sec_per_step": (time.time() - t_prev) / n_dt,
                "data_wait_per_step": t_data / n_dt,
                "z_std_per_dim": zs,
                "z_effective_rank": zr,
                "peak_vram_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else 0.0,
                **({"k_train": model.predictor.k_train} if args.variant == "Bh" else {}),
                **logs,
            })
            t_prev, t_data = time.time(), 0.0

        if (step + 1) % args.val_every == 0 or step + 1 == 1000 or step + 1 == args.steps:
            log({"step": step + 1, "val": val_loss(model, val_batches, R, dev, args.w)})
        if step + 1 in snaps:
            save(step + 1, os.path.join(rdir, f"ckpt_step{step + 1}.pt"), full=False)
        stop_now = args.stop_at is not None and step + 1 == args.stop_at and step + 1 < args.steps
        if ((step + 1) % args.ckpt_every == 0 or stop_now) and step + 1 < args.steps:
            save(step + 1, ckpt_latest)
        if stop_now:
            log({"stopped_at": step + 1})
            with open(os.path.join(rdir, "stopped.json"), "w") as f:
                json.dump({"step": step + 1}, f)
            logf.close()
            return

    save(args.steps, os.path.join(rdir, "ckpt_final.pt"))
    with open(os.path.join(rdir, "train_done.json"), "w") as f:
        json.dump(
            {
                "train_seconds": elapsed_prev + time.time() - t0,
                "peak_vram_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else 0.0,
            },
            f,
        )
    if os.path.exists(ckpt_latest):
        os.remove(ckpt_latest)
    logf.close()
    print(f"{name}: training done")


if __name__ == "__main__":
    main()
