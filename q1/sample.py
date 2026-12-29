"""Parallel N=16 multi-future imagination, shared-memory diagnostic, and deterministic readings.

Part of the Stage 1 Scoring-Code Freeze (`q1/sample.py`).

Import-order invariant: imports `pilot_mm.models` BEFORE `pilot.models`.

Key invariants (Spec v2 Section 3):
  - N = 16 separate imagined futures per start; each keeps its own latent history, computes
    its own context `h`, and (for `Bh`, `E`) fetches its own memories.
  - Main mode: retrieval candidates restricted to real frames before the start (`j <= t0 - 1`).
    `Bh` also supports the pilot's "normal" mode (`real_only=False`, imagined frames allowed).
  - Batch-size invariance: all random draws (Euler sampler noise, `E`'s random retrieval picks)
    are seeded deterministically per `(base_seed, stream_tag, traj_id, start, future, step_i)`.
  - Shared-memory diagnostic (`shared_memory=True` for `Bh` and `E`): all 16 futures of a
    `(traj, start)` group share future 1's (`future = 0`) `(sel, selv, bias)` via
    `features_with_memories`, preserving `Bh`'s learned `bias` (NEVER zeroing via `force_sel`).
  - Streaming cap: at most `MAX_CONCURRENT_FUTURES = 160` futures processed concurrently.
"""
from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import torch

# Import pilot_mm.models FIRST so PILOT_N_AGE=25 is bound before pilot.models is imported.
import pilot_mm.models  # noqa: F401
from pilot_mm.geom import geom_freerun
from pilot_mm.oracle import oracle_freerun

from .edm import DEFAULT_N_STEPS, SIGMA_MAX, SIGMA_MIN, RHO, average_guess, euler_sample
from .model import Q1WorldModel

MAX_CONCURRENT_FUTURES = 160
N_FUTURES_DEFAULT = 16
STREAM_NOISE = 101
STREAM_E_PICK = 202


def derive_seed(
    base_seed: int,
    stream_tag: int,
    traj_id: int,
    start: int,
    future: int,
    step_i: int,
) -> int:
    """Deterministic uint32 seed for a specific (base_seed, stream, traj_id, start, future, step_i)."""
    ss = np.random.SeedSequence(
        [int(base_seed), int(stream_tag), int(traj_id), int(start), int(future), int(step_i)]
    )
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def sample_initial_eps(
    seeds: Sequence[int],
    dz: int,
    device: torch.device,
) -> torch.Tensor:
    """Draw unit-normal N(0, I) noise [R, dz] (float32) using per-row seeds on `device`."""
    R = len(seeds)
    eps = torch.empty((R, dz), dtype=torch.float32, device=device)
    gen = torch.Generator(device=device)
    for r, sd in enumerate(seeds):
        gen.manual_seed(int(sd))
        torch.randn((1, dz), generator=gen, device=device, dtype=torch.float32, out=eps[r : r + 1])
    return eps


def select_random_batched(
    pred,
    T: int,
    t: torch.Tensor,
    seeds: Sequence[int],
    device: torch.device,
    real_upto: int | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched random (`E`) memory selection matching row-by-row `pred.select(..., gen=gen_r)` bit-for-bit.

    Args:
        pred: `WindowPredictor` with `retrieval == "random"`.
        T: Episode length.
        t: Step indices `[R, 1]` (long).
        seeds: Per-row integer seeds of length `R`.
        device: Target torch device.
        real_upto: Optional `int` or 1-D `LongTensor [R]` restricting candidates to `j <= real_upto`.

    Returns:
        `(sel, selv, bias)` each of shape `[R, 1, min(k, T)]`.
    """
    R, M = t.shape
    assert M == 1, f"Expected M == 1, got {M}"
    assert len(seeds) == R
    scores = torch.empty((R, 1, T), dtype=torch.float32, device=device)
    gen = torch.Generator(device=device)
    for r, sd in enumerate(seeds):
        gen.manual_seed(int(sd))
        torch.rand((1, 1, T), generator=gen, device=device, out=scores[r : r + 1])
    j = torch.arange(T, device=device)
    cand = j[None, None, :] <= (t - pred.W)[..., None]
    if real_upto is not None:
        ru = real_upto.to(device)[:, None, None] if torch.is_tensor(real_upto) else int(real_upto)
        cand = cand & (j[None, None, :] <= ru)
    scores = scores.masked_fill(~cand, float("-inf"))
    kk = min(pred.k, T)
    vals, sel = scores.topk(kk, dim=-1)
    selv = torch.isfinite(vals)
    sel = torch.where(selv, sel, torch.full_like(sel, -1))
    bias = torch.zeros(sel.shape, dtype=torch.float32, device=device).masked_fill(~selv, float("-inf"))
    return sel, selv, bias


def features_with_memories(
    pred,
    H: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    t: torch.Tensor,
    sel: torch.Tensor,
    selv: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run `WindowPredictor` using caller-supplied `(sel, selv, bias)` WITHOUT zeroing `bias`.

    Matches `WindowPredictor.features(H, A, P, t, ...)` bit-for-bit in `eval()` mode when
    `(sel, selv, bias)` come from `pred.select(...)`, including when fewer than `k` candidates
    are valid (`-1` padding + null token). Preserves `Bh`'s learned `log_softmax(logits) + log(k)`
    attention bias for the shared-memory diagnostic.
    """
    Nn, T, _ = H.shape
    M = t.shape[1]
    W = pred.W
    DM = pred.ln_f.normalized_shape[0]
    X = pred.emb(H, A, P)
    idx = t[..., None] + torch.arange(-(W - 1), 1, device=H.device)
    valid = idx >= 0
    x = X[torch.arange(Nn, device=H.device)[:, None, None], idx.clamp(min=0)].reshape(Nn * M, W, DM)
    valid = valid.reshape(Nn * M, W)
    causal = torch.ones(W, W, dtype=torch.bool, device=H.device).tril()
    eye = torch.eye(W, dtype=torch.bool, device=H.device)
    mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]
    mem = mem_bias = None
    info: dict[str, torch.Tensor] = {}
    if pred.retrieval is not None:
        selc = sel.clamp(min=0)
        bi = torch.arange(Nn, device=H.device)[:, None, None]
        age = pred.age_bucket(t[..., None] - selc)
        mtok = pred.mem_z(H[bi, selc]) + pred.emb.pose(P[bi, selc]) + pred.age(age)
        mtok = torch.cat([mtok, pred.null.expand(Nn, M, 1, DM).to(mtok.dtype)], 2)
        bias_full = torch.cat([bias, torch.zeros(Nn, M, 1, device=H.device, dtype=bias.dtype)], 2)
        mem = mtok.reshape(Nn * M, -1, DM)
        mem_bias = bias_full.reshape(Nn * M, 1, 1, -1)
        info = {"sel": sel, "selv": selv, "bias": bias}
    pos = torch.arange(W, device=H.device)
    for blk in pred.blocks:
        x = blk(x, mask=mask, rope_pos=pos, mem=mem, mem_bias=mem_bias)
    x = x[:, -1]
    for pad in pred.pads:
        x = pad(x)
    h = pred.ln_f(x).reshape(Nn, M, DM)
    return h, info


@torch.no_grad()
def encode_real_per_traj(model: Q1WorldModel, img: torch.Tensor) -> torch.Tensor:
    """Encode real trajectories [B, T, 64, 64, 3] one trajectory at a time for exact bs_traj invariance."""
    dev = img.device
    outs = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        for b in range(img.shape[0]):
            outs.append(model.encoder(img[b : b + 1]).float())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def imagine_step_stream(
    model: Q1WorldModel,
    img: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    traj_ids: Sequence[int],
    t0s: Sequence[int],
    horizon: int = 100,
    n_futures: int = N_FUTURES_DEFAULT,
    n_steps: int = DEFAULT_N_STEPS,
    reading: str = "sample",
    real_only: bool = True,
    shared_memory: bool = False,
    vis_np: Sequence[np.ndarray] | None = None,
    base_seed: int = 0,
    max_futures: int = MAX_CONCURRENT_FUTURES,
    decode: bool = True,
    Hreal: torch.Tensor | None = None,
) -> Iterator[dict]:
    """Stream imagined steps `i = 0 .. horizon - 1` for a batch of `(traj, start)` groups.

    Args:
        model: `Q1WorldModel` in eval mode (called under `torch.no_grad()`).
        img: Real images `[B, T, 64, 64, 3]` uint8.
        A: Actions `[B, T]` int64.
        P: Poses `[B, T, 4]` float32.
        traj_ids: Canonical integer IDs of length `B` (used for `bs_traj`-invariant seeding).
        t0s: Sequence of start steps (length `nt`).
        horizon: Number of imagined steps (`s = t0 + i` for `i = 0 .. horizon - 1`).
        n_futures: Number of parallel imagined futures per `(traj, start)` (16 for stochastic).
        n_steps: Euler sampler steps (`3` primary, `5` side check).
        reading:
          - `"sample"`: standard `N = 16` parallel futures (`diff` mode) or `N = 1` (`det` mode).
          - `"avg_guess"`: deterministic reading (a) of `diff` model (`x = 0` at `sigma_max = 5.0`,
            out-of-training-distribution, `N = 1`, fed back).
          - `"mean_code"`: deterministic reading (b) of `diff` model — runs `N = 16` parallel
            futures and ALSO yields `latent_norm(mean_n z_s^{(n)})` (decoded, NOT fed back).
        real_only: Restrict retrieval candidates to real frames `< t0` (primary mode for all
            retrieval variants; `False` allowed for `Bh` normal mode / `E` / `Geom`).
        shared_memory: Diagnostic for `Bh` and `E` where all `N` futures of each `(traj, start)`
            group share future 1's (`n = 0`) `(sel, selv, bias)` while keeping their own histories
            and sampler noise.
        vis_np: Sequence of `[T, 81]` bool visibility arrays (required ONLY for `variant == "D"`).
        base_seed: Base seed for deterministic per-`(traj_id, start, future, step_i)` streams.
        max_futures: Hard cap on concurrent futures (`B * len(t0s) * n_eff <= max_futures`).
        decode: Whether to decode imagined codes into `[G, n_eff, 64, 64, 3]` float frames in `[0, 1]`.
        Hreal: Optional pre-encoded real codes `[B, T, DZ]` (float32).

    Yields per step `i`:
        dict with keys:
          - `"i"`: int step index (`0 .. horizon - 1`)
          - `"s"`: LongTensor `[G]` target step `t0 + i` per `(traj, start)` group
          - `"z"`: FloatTensor `[G, n_eff, DZ]` (`latent_norm`-ed codes fed into history)
          - `"frames"`: FloatTensor `[G, n_eff, 64, 64, 3]` in `[0, 1]` (or None if `decode=False`)
          - `"sel"`: LongTensor `[G, n_eff, k]` or None
          - `"selv"`: BoolTensor `[G, n_eff, k]` or None
          - `"bias"`: FloatTensor `[G, n_eff, k]` or None (present when `shared_memory=True`)
          - `"mean_code_z"`: FloatTensor `[G, DZ]` (present when `reading == "mean_code"`)
          - `"mean_code_frames"`: FloatTensor `[G, 64, 64, 3]` (when `reading == "mean_code"` and `decode=True`)
    """
    assert reading in ("sample", "avg_guess", "mean_code"), f"Unknown reading {reading!r}"
    if reading in ("avg_guess", "mean_code"):
        assert model.mode == "diff", f"reading={reading!r} requires mode='diff', got {model.mode!r}"
    if shared_memory:
        assert model.variant in ("Bh", "E"), f"shared_memory diagnostic is for Bh and E, got {model.variant!r}"
    if not real_only and model.variant == "D":
        raise ValueError("Oracle variant D in free-run is strictly real-only")

    model.eval()
    dev = A.device
    B, T = A.shape
    nt = len(t0s)
    G = B * nt
    assert len(traj_ids) == B
    n_eff = 1 if (model.mode == "det" or reading == "avg_guess") else int(n_futures)
    R = G * n_eff
    if R > max_futures:
        raise ValueError(f"Concurrent futures R={R} exceeds max_futures={max_futures} (B={B}, nt={nt}, n_eff={n_eff})")

    if Hreal is None:
        Hreal = encode_real_per_traj(model, img)
    else:
        Hreal = Hreal.float()

    pred = model.predictor
    incremental = hasattr(pred, "full_pass")
    dz = Hreal.shape[-1]

    # Group metadata: g = b * nt + j
    group_b = [b for b in range(B) for _ in range(nt)]
    group_tid = [int(traj_ids[b]) for b in range(B) for _ in range(nt)]
    group_t0 = [int(s0) for _ in range(B) for s0 in t0s]
    t0_g = torch.tensor(group_t0, dtype=torch.long, device=dev)          # [G]
    t0_f = t0_g.repeat_interleave(n_eff)                                 # [R]
    rows_traj_g = torch.tensor(group_b, dtype=torch.long, device=dev)    # [G]
    rows_traj = rows_traj_g.repeat_interleave(n_eff)                     # [R]
    rr = torch.arange(R, device=dev)
    f0 = torch.arange(0, R, n_eff, device=dev)                           # [G], future-1 indices

    # Precompute oracle / geometric retrieval indices per (b, s0) group, repeated across all n_eff futures
    OI = None
    if model.variant == "D":
        assert vis_np is not None and len(vis_np) == B, "variant='D' requires vis_np (evaluation/oracle only)"
        OI_g = torch.full((G, T, model.k), -1, dtype=torch.long, device=dev)
        for g, (b, s0) in enumerate(zip(group_b, group_t0)):
            o = oracle_freerun(vis_np[b], s0, horizon, W=model.W, k=model.k).astype(np.int64)
            OI_g[g, s0 : s0 + horizon] = torch.from_numpy(o).to(dev)
        OI = OI_g.repeat_interleave(n_eff, dim=0)
    elif model.variant == "Geom":
        OI_g = torch.full((G, T, model.k), -1, dtype=torch.long, device=dev)
        P_cpu = P.detach().cpu().numpy()
        for g, (b, s0) in enumerate(zip(group_b, group_t0)):
            o = geom_freerun(
                P_cpu[b, :, :2], P_cpu[b, :, 2:], s0, horizon, W=model.W, k=model.k, real_only=real_only
            ).astype(np.int64)
            OI_g[g, s0 : s0 + horizon] = torch.from_numpy(o).to(dev)
        OI = OI_g.repeat_interleave(n_eff, dim=0)

    Ar = A[rows_traj]
    Pr = P[rows_traj]
    H = None if incremental else Hreal[rows_traj].clone()

    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda"))
    feats_all = state = None
    if incremental:
        with ac():
            feats_all, cache = pred.full_pass(Hreal, A, P)
            state = pred.rollout_init(cache, rows_traj, t0_f - 1)

    prev_ru = getattr(pred, "real_upto", None)
    z_prev = None
    try:
        for i in range(horizon):
            s_g = t0_g + i                 # [G]
            s_f = t0_f + i                 # [R]
            t_in = (s_f - 1)[:, None]      # [R, 1]
            info: dict[str, torch.Tensor] = {}

            with ac():
                if incremental:
                    if i == 0:
                        h = feats_all[rows_traj, t0_f - 1]
                    else:
                        h = pred.rollout_step(state, z_prev, Ar[rr, s_f - 1], Pr[rr, s_f - 1], s_f - 1)
                elif model.variant == "A":
                    pred.real_upto = None
                    h_out, info = pred.features(H, Ar, Pr, t_in, None, None)
                    h = h_out[:, 0]
                elif model.variant in ("Geom", "D"):
                    pred.real_upto = (t0_f - 1) if real_only else None
                    h_out, info = pred.features(H, Ar, Pr, t_in, OI, None)
                    h = h_out[:, 0]
                elif model.variant == "E":
                    if shared_memory:
                        seeds_e0 = [
                            derive_seed(base_seed, STREAM_E_PICK, group_tid[g], group_t0[g], 0, i)
                            for g in range(G)
                        ]
                        sel0, selv0, bias0 = select_random_batched(
                            pred, T, (s_g - 1)[:, None], seeds_e0, dev, real_upto=(t0_g - 1) if real_only else None
                        )
                        sel = sel0.repeat_interleave(n_eff, dim=0)
                        selv = selv0.repeat_interleave(n_eff, dim=0)
                        bias = bias0.repeat_interleave(n_eff, dim=0)
                        h_out, info = features_with_memories(pred, H, Ar, Pr, t_in, sel, selv, bias)
                        h = h_out[:, 0]
                    else:
                        seeds_e = [
                            derive_seed(base_seed, STREAM_E_PICK, group_tid[g], group_t0[g], f, i)
                            for g in range(G)
                            for f in range(n_eff)
                        ]
                        sel, selv, _ = select_random_batched(
                            pred, T, t_in, seeds_e, dev, real_upto=(t0_f - 1) if real_only else None
                        )
                        pred.real_upto = None
                        h_out, info = pred.features(H, Ar, Pr, t_in, None, None, force_sel=sel)
                        h = h_out[:, 0]
                elif model.variant == "Bh":
                    if shared_memory:
                        pred.real_upto = (t0_g - 1) if real_only else None
                        X0 = pred.emb(H[f0], Ar[f0], Pr[f0])
                        sel0, selv0, bias0 = pred.select(
                            H[f0], Ar[f0], Pr[f0], X0, (s_g - 1)[:, None], oracle_idx=None, gen=None
                        )
                        sel = sel0.repeat_interleave(n_eff, dim=0)
                        selv = selv0.repeat_interleave(n_eff, dim=0)
                        bias = bias0.repeat_interleave(n_eff, dim=0)
                        h_out, info = features_with_memories(pred, H, Ar, Pr, t_in, sel, selv, bias)
                        h = h_out[:, 0]
                    else:
                        pred.real_upto = (t0_f - 1) if real_only else None
                        h_out, info = pred.features(H, Ar, Pr, t_in, None, None)
                        h = h_out[:, 0]
                else:
                    raise ValueError(f"Unsupported variant {model.variant!r}")

                if model.mode == "det":
                    z_next = model.head(h).float()
                elif reading == "avg_guess":
                    z_raw = average_guess(model.denoiser, h, sigma_max=SIGMA_MAX)
                    z_next = model.z_norm(z_raw).float()
                else:
                    seeds_n = [
                        derive_seed(base_seed, STREAM_NOISE, group_tid[g], group_t0[g], f, i)
                        for g in range(G)
                        for f in range(n_eff)
                    ]
                    eps = sample_initial_eps(seeds_n, dz, dev)
                    z_raw = euler_sample(
                        model.denoiser,
                        h,
                        n_steps=n_steps,
                        sigma_max=SIGMA_MAX,
                        sigma_min=SIGMA_MIN,
                        rho=RHO,
                        eps=eps,
                    )
                    z_next = model.z_norm(z_raw).float()

                if not incremental:
                    H[rr, s_f] = z_next
                z_prev = z_next

                z_view = z_next.reshape(G, n_eff, dz)
                frames = None
                if decode:
                    frames = model.decoder(z_next).float().clamp(0, 1).reshape(G, n_eff, 64, 64, 3)

                out = {
                    "i": i,
                    "s": s_g,
                    "z": z_view,
                    "frames": frames,
                    "sel": info["sel"][:, 0].reshape(G, n_eff, -1) if "sel" in info else None,
                    "selv": info["selv"][:, 0].reshape(G, n_eff, -1) if "selv" in info else None,
                    "bias": info["bias"][:, 0].reshape(G, n_eff, -1) if "bias" in info else None,
                }
                if reading == "mean_code":
                    z_mean = model.z_norm(z_view.mean(dim=1)).float()
                    out["mean_code_z"] = z_mean
                    if decode:
                        out["mean_code_frames"] = model.decoder(z_mean).float().clamp(0, 1)
            yield out
    finally:
        if hasattr(pred, "real_upto"):
            pred.real_upto = prev_ru
