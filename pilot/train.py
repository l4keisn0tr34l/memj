"""Training (identical recipe for every variant), probe training for JEPA/JEDI, then evaluation.

Usage:
  python -m pilot.train --arch dec --variant B --setting revisit --seed 0 --steps 30000 --out runs
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .latent_match import latent_match_loss
from .models import DZ, Decoder, WorldModel, param_report

# ---------------------------------------------------------------- shared recipe (same for all variants)
RECIPE = dict(
    batch_episodes=32,      # episodes per batch
    tf_targets=32,          # teacher-forced target steps per episode
    rollout_starts=4,       # rollout start points per episode
    rollout_len=4,          # multi-step rollout loss length
    lr=3e-4, betas=(0.9, 0.95), weight_decay=0.05, warmup=1000, min_lr_frac=0.1, grad_clip=1.0,
    amp_dtype="bfloat16",
    W=16, k=8,
    # JEPA / JEDI only
    ema_start=0.996, ema_end=1.0, vc_var=1.0, vc_cov=0.04,
    # probe (JEPA / JEDI evaluation readout)
    probe_steps=4000, probe_batch=2048, probe_lr=1e-3,
    # Bs (B-nopose-supervised diagnostic) only: ranking-loss weight (user-approved 1.0)
    rank_w=1.0,
    # Bu (B-util) only: utility-KL loss (proposal values, see GRID_RETRIEVAL_FIXES_PROPOSAL.md)
    util_w=1.0, util_targets=4, util_rand=8, util_tau_min=0.002, util_warm_steps=2000,
    # Bh (B-soft2hard) only: soft over all candidates until soft_end, geometric anneal to k until hard_from
    soft_end=0.2, hard_from=0.5,
)


def check_config(d, path):
    """The data must match this process's map size and prefix (PILOT_N / PILOT_PREFIX), or cells are miscategorised."""
    from .env import P as PADDED
    from .evaluate import PREFIX
    assert d["grid0"].shape[-1] == PADDED, f"{path}: map size {d['grid0'].shape[-1]} != this process's padded side {PADDED} (set PILOT_N)"
    assert d["act"].shape[1] == PREFIX + 100, f"{path}: episode length {d['act'].shape[1]} != PILOT_PREFIX + 100 = {PREFIX + 100}"


def run_config():
    from .env import N
    from .evaluate import PREFIX
    from .models import BS_DESIGN, N_AGE
    return {"map_side": N, "prefix": PREFIX, "episode_len": PREFIX + 100, "n_age_buckets": N_AGE, "bs_design": BS_DESIGN}


def load_split(path, device, eval_keys=True):
    """eval_keys=False skips the evaluation-only arrays (cat, mem_real, oracle_ncover); training never uses them."""
    d = np.load(path)
    check_config(d, path)
    out = {
        "obs": torch.from_numpy(d["obs"]).to(device),
        "act": torch.from_numpy(d["act"]).to(device),
        "pose": torch.from_numpy(d["pose"]).to(device),
        "oracle_idx": torch.from_numpy(d["oracle_idx"].astype(np.int64)).to(device),
    }
    if eval_keys:
        out["oracle_ncover"] = torch.from_numpy(d["oracle_ncover"]).to(device)
        out["cat"] = torch.from_numpy(d["cat"]).to(device)
        out["mem_real"] = torch.from_numpy(d["mem_real"]).to(device)
    return out


def vc_reg(z, var_w, cov_w):
    """VICReg-style variance + covariance regulariser on a batch of latents [n, d]."""
    z = z.float()
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var = F.relu(1 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    covl = (off ** 2).sum() / z.shape[1]
    return var_w * var + cov_w * covl, var.detach(), covl.detach()


def objective(model, h, O_next, Ht_next):
    """Prediction + loss from predictor features h [N,M,DM]. Returns (latent fed back into history, loss)."""
    if model.arch == "dec":
        z = model.head(h)
        logits = model.decoder(z).float()
        return z, F.cross_entropy(logits.reshape(-1, logits.shape[-1]), O_next.reshape(-1).long())
    if model.arch == "jepa":
        z = model.head(h)
        return z, F.mse_loss(z.float(), Ht_next.float())
    # jedi: one-shot clean-latent estimate at a random noise level (approved option)
    tau = torch.randint(1, model.diff_steps + 1, h.shape[:-1], device=h.device)
    xt = model.noise(Ht_next.float(), tau, torch.randn_like(Ht_next.float()))
    x0 = model.denoiser(xt, tau, h)
    return x0, F.mse_loss(x0.float(), Ht_next.float())


def compute_loss(model, batch, rng, R, gen):
    O, A, P, OI = batch["obs"], batch["act"], batch["pose"], batch["oracle_idx"]
    B, T = A.shape
    dev = A.device
    H = model.encoder(O)
    Ht = None
    if model.arch != "dec":
        with torch.no_grad():
            Ht = model.target_encoder(O)
    ar = torch.arange(B, device=dev)[:, None]
    pred = model.predictor
    incremental = hasattr(pred, "full_pass")      # C and G: exact incremental computation of the same thing
    # teacher-forced next-step loss
    t = torch.from_numpy(rng.integers(0, T - 1, size=(B, R["tf_targets"]))).to(dev)
    if incremental:
        feats_all, cache = pred.full_pass(H, A, P)
        h_tf = feats_all[ar, t]
    else:
        if model.variant in ("Bs", "Bu"):
            pred.rank_info = {}
        h_tf, info_tf = pred.features(H, A, P, t, OI, gen)
    z_tf, loss_tf = objective(model, h_tf, O[ar, t + 1], None if Ht is None else Ht[ar, t + 1])
    lm_on = getattr(model, "lm", None) is not None          # latent matching (option 3): log the term even at lambda 0
    lm_tf = latent_match_loss(z_tf, H[ar, t + 1]) if lm_on else None
    lm_ro = []
    loss_rank = None
    util = None
    if model.variant == "Bu":
        ri, pred.rank_info = pred.rank_info, None
        if model.training:
            util = utility_loss(model, batch, H, t, info_tf, ri, R, gen)
    if model.variant == "Bs":
        ri, pred.rank_info = pred.rank_info, None
        w = cover_weights(batch, t + 1, pred.W)                                # [B,M,T]
        ok = w.sum(-1) > 0
        q = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
        lsm = torch.log_softmax(ri["scores"], -1)
        lr_ = -(q * lsm.masked_fill(q == 0, 0)).sum(-1)
        loss_rank = (lr_ * ok).sum() / ok.sum().clamp(min=1)
    # multi-step rollout loss: predictions are fed back into the history
    nR, L = R["rollout_starts"], R["rollout_len"]
    s = torch.from_numpy(rng.integers(0, T - L, size=(B * nR,))).to(dev)
    rows = torch.arange(B, device=dev).repeat_interleave(nR)
    rr = torch.arange(B * nR, device=dev)
    losses = []
    if incremental:
        state = pred.rollout_init(cache, rows, s)
        zhat = None
        for i in range(L):
            if i == 0:
                h = feats_all[rows, s][:, None]
            else:
                h = pred.rollout_step(state, zhat[:, 0], A[rows, s + i], P[rows, s + i], s + i)[:, None]
            zhat, li = objective(model, h, O[rows, s + i + 1][:, None],
                                 None if Ht is None else Ht[rows, s + i + 1][:, None])
            losses.append(li)
            if lm_on:
                lm_ro.append(latent_match_loss(zhat, H[rows, s + i + 1][:, None]))
    else:
        Hr, Ar, Pr, OIr = H[rows], A[rows], P[rows], OI[rows]
        for i in range(L):
            ti = (s + i)[:, None]
            h, _ = pred.features(Hr, Ar, Pr, ti, OIr, gen)
            zhat, li = objective(model, h, O[rows, s + i + 1][:, None],
                                 None if Ht is None else Ht[rows, s + i + 1][:, None])
            losses.append(li)
            if lm_on:
                lm_ro.append(latent_match_loss(zhat, H[rows, s + i + 1][:, None]))
            Hr = Hr.clone()
            Hr[rr, s + i + 1] = zhat[:, 0].to(Hr.dtype)
    loss_ro = torch.stack(losses).mean()
    loss = loss_tf + loss_ro
    logs = {"loss_tf": loss_tf.item(), "loss_ro": loss_ro.item()}
    if lm_on:
        lm_ro_m = torch.stack(lm_ro).mean()
        logs.update(loss_lm_tf=lm_tf.item(), loss_lm_ro=lm_ro_m.item())
        if model.lm > 0:
            loss = loss + model.lm * (lm_tf + lm_ro_m)
    if loss_rank is not None:
        loss = loss + R["rank_w"] * loss_rank
        logs["loss_rank"] = loss_rank.item()
    if util is not None:
        # warm-up (user, 25 Dec): fixed step count, identical across seeds; utilities are logged from step 0
        lu, ul, _ = util
        logs.update(ul)
        on = pred.train_step >= R["util_warm_steps"]
        logs["util_on"] = float(on)
        if on:
            loss = loss + R["util_w"] * lu
    if model.arch != "dec":
        reg, var, cov = vc_reg(H.reshape(-1, H.shape[-1]), R["vc_var"], R["vc_cov"])
        loss = loss + reg
        logs.update(vc_var=var.item(), vc_cov=cov.item())
    return loss, logs


def bh_k(step, steps, T, R):
    """B-soft2hard: candidates kept at this training step (T = all valid candidates)."""
    f = step / steps
    if f < R["soft_end"]:
        return T
    if f >= R["hard_from"]:
        return R["k"]
    g = (f - R["soft_end"]) / (R["hard_from"] - R["soft_end"])
    kmax = T - 1 - R["W"]                                   # most candidates any target can have
    return max(R["k"], int(round(math.exp(math.log(kmax) + g * (math.log(R["k"]) - math.log(kmax))))))


def utility_loss(model, batch, H, t, info, ri, R, gen):
    """B-util. For up to util_targets TF targets per episode whose next view has in-map memory cells, measure each
    of 16 candidates' utility u_j = CE(no memory) - CE(memory = {j}) with the current model (no gradient), and train
    the scorer (detached inputs, ri) with KL(softmax(u/tau) || softmax(scores over the 16)). Returns (loss|None, logs)."""
    from .conventions import CAT_MEM
    from .evaluate import inside_map, world_views
    pred = model.predictor
    O, A, P = batch["obs"], batch["act"], batch["pose"]
    B, M = t.shape
    W, k, nr = pred.W, pred.k, R["util_rand"]
    dev = t.device
    with torch.no_grad():
        V = world_views(P)
        g = (t + 1)[..., None].expand(-1, -1, 49)
        has_mem = ((torch.gather(batch["cat"], 1, g) == CAT_MEM) & torch.gather(inside_map(V), 1, g)).any(-1)
        ok = has_mem & (t - W + 1 >= k + nr)                     # enough candidates for 8 top + 8 random
        pick = torch.rand(B, M, device=dev, generator=gen) + 2 * ok.float()
        mu = pick.topk(R["util_targets"], -1).indices            # [B,Mu]
        okm = torch.gather(ok, 1, mu)
        tu = torch.gather(t, 1, mu)
        top = torch.gather(info["sel"], 1, mu[..., None].expand(-1, -1, info["sel"].shape[-1]))   # scorer's top-8
        T = H.shape[1]
        j = torch.arange(T, device=dev)
        r = torch.rand(B, tu.shape[1], T, device=dev, generator=gen)
        r = r.masked_fill(j[None, None] > (tu - W)[..., None], -1)
        r.scatter_(2, top.clamp(min=0), -1)
        rnd = r.topk(nr, -1).indices
        cs = torch.cat([top, rnd], -1)                            # [B,Mu,16]
        C = cs.shape[-1]
        fs = torch.cat([torch.full_like(cs[..., :1], -1), cs], -1)               # [B,Mu,17]: no memory, then each j
        h, _ = pred.features(H, A, P, tu[..., None].expand(-1, -1, C + 1).reshape(B, -1), None, gen,
                             force_sel=fs.reshape(B, -1, 1))
        logits = model.decoder(model.head(h)).float()                             # [B,Mu*17,7,7,K]
        tgt = O[torch.arange(B, device=dev)[:, None], tu + 1]                      # [B,Mu,7,7]
        tgt = tgt[:, :, None].expand(-1, -1, C + 1, -1, -1).reshape(B, -1, *tgt.shape[2:])
        ce = F.cross_entropy(logits.permute(0, 4, 1, 2, 3), tgt.long(), reduction="none").mean((-1, -2))
        ce = ce.reshape(B, -1, C + 1)
        u = ce[..., :1] - ce[..., 1:]                                              # [B,Mu,16]
        valid = okm & (cs >= 0).all(-1)
        sd = u.std(-1)
        tau = sd.clamp(min=R["util_tau_min"])
        p = torch.softmax(u / tau[..., None], -1)
    logs = {}
    pred.util_dbg = (u[valid], sd[valid])                     # for scripts/util_scale.py
    if valid.any():
        uv = u[valid]
        logs = {"util_mean": uv.mean().item(), "util_top8": uv[:, :k].mean().item(), "util_rand": uv[:, k:].mean().item(),
                "util_best": uv.max(1).values.mean().item(), "util_std": sd[valid].mean().item(), "util_tau_floored": (sd[valid] < R["util_tau_min"]).float().mean().item()}
    s16 = torch.gather(ri["scores"][torch.arange(B, device=dev)[:, None], mu], 2, cs.clamp(min=0))   # detached-input scores
    s16 = torch.where(valid[..., None], s16, torch.zeros_like(s16))   # rows without 16 valid candidates: excluded
    lq = torch.log_softmax(s16, -1)
    kl = (p * (torch.log(p.clamp(min=1e-12)) - lq)).sum(-1)
    loss = torch.where(valid, kl, torch.zeros_like(kl)).sum() / valid.sum().clamp(min=1)
    logs["loss_util_kl"] = loss.item()
    return loss, logs, (u[valid].max(1).values.mean() if valid.any() else None)


def get_batch(data, idx):
    return {k: data[k][idx] for k in ("obs", "act", "pose", "oracle_idx", "cat") if k in data}


def cover_weights(batch, s_tgt, W):
    """Covering-set weights for target steps s_tgt [B,M]: w[b,m,j] = share of the in-map memory-resolvable cells of
    the target view o_s that are visible at candidate step j (j <= s-1-W), 0 elsewhere. [B,M,T] float."""
    from .conventions import CAT_MEM
    from .env import P as PADDED
    from .evaluate import inside_map, world_views
    P_, cat = batch["pose"], batch["cat"]
    B, T = P_.shape[:2]
    V = world_views(P_)                                                     # [B,T,49]
    vis = torch.zeros(B, T, PADDED * PADDED, dtype=torch.bool, device=P_.device)
    vis.scatter_(2, V.long(), True)
    g = s_tgt[..., None].expand(-1, -1, 49)
    memmask = (torch.gather(cat, 1, g) == CAT_MEM) & torch.gather(inside_map(V), 1, g)        # [B,M,49]
    tgt = torch.gather(V, 1, g).long()                                                       # [B,M,49]
    M = s_tgt.shape[1]
    shown = torch.gather(vis[:, None].expand(-1, M, -1, -1), 3, tgt[:, :, None, :].expand(-1, -1, T, -1))
    w = (shown & memmask[:, :, None, :]).sum(-1).float() / memmask.sum(-1).clamp(min=1)[..., None]
    j = torch.arange(T, device=P_.device)
    return w * (j[None, None, :] <= (s_tgt - 1 - W)[..., None])


def lr_at(step, total, R):
    if step < R["warmup"]:
        return R["lr"] * (step + 1) / R["warmup"]
    p = (step - R["warmup"]) / max(1, total - R["warmup"])
    return R["lr"] * (R["min_lr_frac"] + (1 - R["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def val_loss(model, val, R, n_batches=4):
    with torch.random.fork_rng(devices=[val["act"].device]):
        torch.manual_seed(54321)
        return _val_loss(model, val, R, n_batches)


def _val_loss(model, val, R, n_batches):
    model.eval()
    rng = np.random.default_rng(12345)
    gen = torch.Generator(device=val["act"].device).manual_seed(12345)
    tot = {}
    for b in range(n_batches):
        idx = torch.from_numpy(rng.choice(val["act"].shape[0], R["batch_episodes"], replace=False)).to(val["act"].device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, logs = compute_loss(model, get_batch(val, idx), rng, R, gen)
        for k, v in logs.items():
            tot[k] = tot.get(k, 0) + v / n_batches
    model.train()
    return tot


def train_probe(model, train, R, seed, log):
    """Readout for JEPA/JEDI: decoder trained on frozen target-encoder latents of real observations."""
    dev = train["act"].device
    torch.manual_seed(seed + 777)
    probe = Decoder().to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=R["probe_lr"], weight_decay=0.0)
    rng = np.random.default_rng(seed + 777)
    obs = train["obs"].reshape(-1, *train["obs"].shape[2:])
    model.eval()
    for step in range(R["probe_steps"]):
        idx = torch.from_numpy(rng.integers(0, obs.shape[0], R["probe_batch"])).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.target_encoder(obs[idx]).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = probe(z).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), obs[idx].reshape(-1).long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == R["probe_steps"] - 1:
            log({"probe_step": step, "probe_loss": loss.item()})
    for p in probe.parameters():
        p.requires_grad_(False)
    return probe


def encoder_change(init_sd, model):
    num = den = 0.0
    for k, v in model.encoder.state_dict().items():
        v0 = init_sd[k].to(v.device).float()
        num += (v.float() - v0).pow(2).sum().item()
        den += v0.pow(2).sum().item()
    return math.sqrt(num), math.sqrt(num / max(den, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="dec", choices=["dec", "jepa", "jedi"])
    ap.add_argument("--variant", default="A")
    ap.add_argument("--setting", default="revisit", choices=["revisit", "control"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--train_episodes", type=int, default=None, help="smoke test only: use a slice")
    ap.add_argument("--eval_episodes", type=int, default=None, help="smoke test only: use a slice")
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--lm", type=float, default=None, help="latent-matching weight lambda (option 3); omit = original model")
    ap.add_argument("--snap_at", default="", help="comma-separated steps: keep a model-only snapshot ckpt_step{N}.pt")
    ap.add_argument("--stop_at", type=int, default=None,
                    help="stop after this step with a resumable checkpoint (lambda sweep); same LR schedule as --steps")
    args = ap.parse_args()
    snaps = {int(x) for x in args.snap_at.split(",") if x}

    R = dict(RECIPE)
    name = f"{args.arch}_{args.setting}_{args.variant}_s{args.seed}"
    rdir = os.path.join(args.out, name)
    os.makedirs(rdir, exist_ok=True)
    if os.path.exists(os.path.join(rdir, "result.json")):
        print(f"{name}: already done, skipping")
        return
    dev = torch.device("cuda")
    logf = open(os.path.join(rdir, "train_log.jsonl"), "a")

    def log(d):
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    train = load_split(os.path.join(args.data, f"{args.setting}_train.npz"), dev, eval_keys=False)
    val = load_split(os.path.join(args.data, f"{args.setting}_val.npz"), dev, eval_keys=False)
    if args.variant in ("Bs", "Bu"):   # the ranking/utility losses need cell categories of the training targets
        for split, d_ in ((f"{args.setting}_train.npz", train), (f"{args.setting}_val.npz", val)):
            d_["cat"] = torch.from_numpy(np.load(os.path.join(args.data, split))["cat"]).to(dev)
    if args.train_episodes:
        train = {k: v[:args.train_episodes] for k, v in train.items()}
    n_train = train["act"].shape[0]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = WorldModel(args.arch, args.variant, W=R["W"], k=R["k"], lm=args.lm).to(dev)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": R["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=R["lr"], betas=R["betas"])
    rng = np.random.default_rng(args.seed)                   # batch / target sampling: identical across variants
    gen = torch.Generator(device=dev).manual_seed(args.seed + 4242)   # random retrieval (E)
    start = 0
    ckpt_latest = os.path.join(rdir, "ckpt_latest.pt")
    ckpt_init = os.path.join(rdir, "ckpt_init.pt")
    ckpt_final = os.path.join(rdir, "ckpt_final.pt")
    train_done = os.path.join(rdir, "train_done.json")
    done_info = None
    if os.path.exists(ckpt_final) and not os.path.exists(ckpt_latest):
        # training already finished, a later stage (probe / evaluation) failed: skip straight to it.
        # Probe and evaluation seed themselves, so the results are the same as an uninterrupted run.
        if os.path.exists(train_done):
            done_info = json.load(open(train_done))
        else:  # run started before train_done.json existed: time from the last checkpoint, peak VRAM unknown
            ej = os.path.join(rdir, "elapsed.json")
            done_info = {"train_seconds": json.load(open(ej))["train_seconds"] if os.path.exists(ej) else float("nan"),
                         "peak_train": float("nan"), "peak_train_reserved": float("nan")}
        ck = torch.load(ckpt_final, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        start = args.steps
        log({"resumed_after_training": start})
    elif os.path.exists(ckpt_latest):
        ck = torch.load(ckpt_latest, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        gen.set_state(ck["gen"].cpu() if hasattr(ck["gen"], "cpu") else ck["gen"])
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"].cpu())
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start = ck["step"]
        log({"resumed_at": start})
    else:
        torch.save({"model": model.state_dict(), "step": 0}, ckpt_init)
    init_enc = torch.load(ckpt_init, map_location="cpu", weights_only=False)["model"]
    init_enc = {k[len("encoder."):]: v for k, v in init_enc.items() if k.startswith("encoder.")}

    log({"name": name, "args": vars(args), "recipe": R, "params": param_report(model), "n_train": n_train})
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    t_prev = time.time()
    elapsed_prev = 0.0
    if start > 0:
        elapsed_prev = json.load(open(os.path.join(rdir, "elapsed.json")))["train_seconds"] if os.path.exists(os.path.join(rdir, "elapsed.json")) else 0.0
    model.train()
    for step in range(start, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, R)
        idx = torch.from_numpy(rng.choice(n_train, R["batch_episodes"], replace=False)).to(dev)
        if args.variant == "Bh":
            model.predictor.k_train = bh_k(step, args.steps, train["act"].shape[1], R)
        model.predictor.train_step = step
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, logs = compute_loss(model, get_batch(train, idx), rng, R, gen)
        if args.variant == "Bh":
            logs["k_train"] = model.predictor.k_train
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), R["grad_clip"])
        opt.step()
        if model.arch != "dec":
            m = R["ema_end"] - (R["ema_end"] - R["ema_start"]) * (math.cos(math.pi * step / args.steps) + 1) / 2
            model.ema_update(m)
        if step % 100 == 0:
            log({"step": step, "loss": loss.item(), "grad_norm": gn.item(), "lr": opt.param_groups[0]["lr"],
                 "sec_per_step": (time.time() - t_prev) / (1 if step == start else 100), **logs})
            t_prev = time.time()
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            log({"step": step + 1, "val": val_loss(model, val, R)})
        if step + 1 in snaps:
            torch.save({"model": model.state_dict(), "step": step + 1, "lm": args.lm}, os.path.join(rdir, f"ckpt_step{step + 1}.pt"))
        stop_now = args.stop_at is not None and step + 1 == args.stop_at and step + 1 < args.steps
        if ((step + 1) % args.ckpt_every == 0 or stop_now) and step + 1 < args.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                        "gen": gen.get_state(), "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(), "step": step + 1}, ckpt_latest)
            json.dump({"train_seconds": elapsed_prev + time.time() - t0}, open(os.path.join(rdir, "elapsed.json"), "w"))
        if stop_now:
            log({"stopped_at": step + 1})
            json.dump({"step": step + 1}, open(os.path.join(rdir, "stopped.json"), "w"))
            return
    if done_info is not None:
        train_seconds = done_info["train_seconds"]
        peak_train = done_info["peak_train"]
        peak_train_reserved = done_info["peak_train_reserved"]
    else:
        train_seconds = elapsed_prev + time.time() - t0
        peak_train = torch.cuda.max_memory_allocated() / 2 ** 20
        peak_train_reserved = torch.cuda.max_memory_reserved() / 2 ** 20
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                    "gen": gen.get_state(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "step": args.steps}, ckpt_final)
        json.dump({"train_seconds": train_seconds, "peak_train": peak_train,
                   "peak_train_reserved": peak_train_reserved}, open(train_done, "w"))
        if os.path.exists(ckpt_latest):
            os.remove(ckpt_latest)

    probe = None
    if model.arch != "dec":
        probe = train_probe(model, train, R, args.seed, log)
        torch.save(probe.state_dict(), os.path.join(rdir, "probe.pt"))

    enc_abs, enc_rel = encoder_change(init_enc, model)
    del train
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    from .evaluate import evaluate_run
    test = load_split(os.path.join(args.data, f"{args.setting}_test.npz"), dev)
    if args.eval_episodes:
        test = {k: v[:args.eval_episodes] for k, v in test.items()}
    t1 = time.time()
    res = evaluate_run(model, probe, test, seed=args.seed)
    eval_seconds = time.time() - t1
    res["meta"] = {
        "name": name, "arch": args.arch, "variant": args.variant, "setting": args.setting, "seed": args.seed,
        "steps": args.steps, "recipe": R, "lm": args.lm, "params": param_report(model),
        "encoder_trainable_params": sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
        "encoder_change_l2": enc_abs, "encoder_change_rel": enc_rel,
        "train_seconds": train_seconds, "eval_seconds": eval_seconds,
        "peak_vram_train_alloc_mib": peak_train, "peak_vram_train_reserved_mib": peak_train_reserved,
        "peak_vram_eval_alloc_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
        "n_train_episodes": n_train, "n_test_episodes": int(test["act"].shape[0]),
        "torch": torch.__version__, "config": run_config(), "concurrent_note": os.environ.get("PILOT_CONCURRENCY", "1"),
    }
    with open(os.path.join(rdir, "result.json"), "w") as f:
        json.dump(res, f)
    print(f"{name}: done in {train_seconds/60:.1f} min train + {eval_seconds/60:.1f} min eval; "
          f"peak train VRAM {peak_train:.0f} MiB; encoder rel change {enc_rel:.3f}")


if __name__ == "__main__":
    main()
