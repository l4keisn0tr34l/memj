"""Tests 1-4: EDM preconditioning, shapes/dtypes, unchanged retrieval, gradient routing & encoder LR."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

# Import pilot_mm.models first (PILOT_N_AGE=25 invariant)
from pilot_mm.models import DM, DZ, MMWorldModel

from q1.denoiser import EDMDenoiser
from q1.edm import (
    RHO,
    SIGMA_DATA,
    SIGMA_MAX,
    SIGMA_MIN,
    SIGMA_TRAIN_MAX,
    SIGMA_TRAIN_MIN,
    c_in,
    c_noise,
    c_out,
    c_skip,
    edm_loss_weight,
    edm_target_F,
    euler_sample,
    karras_sigmas,
    sample_sigma,
)
from q1.model import Q1_MODES, Q1_VARIANTS, Q1WorldModel
from q1.train import RECIPE, build_optimizer, compute_losses, update_lr


def _synthetic_batch(B=2, T=40, k=8, seed=0):
    rng = np.random.default_rng(seed)
    img = torch.from_numpy(rng.integers(0, 256, size=(B, T, 64, 64, 3), dtype=np.uint8))
    act = torch.from_numpy(rng.integers(0, 6, size=(B, T), dtype=np.int64))
    pos = rng.uniform(0.5, 8.5, size=(B, T, 2)).astype(np.float32)
    ang = rng.uniform(-math.pi, math.pi, size=(B, T)).astype(np.float32)
    pose = torch.from_numpy(np.concatenate([pos, np.cos(ang)[..., None], np.sin(ang)[..., None]], axis=-1))
    oi = torch.full((B, T, k), -1, dtype=torch.long)
    for b in range(B):
        for s in range(17, T):
            jmax = s - 17
            n_pick = min(k, jmax + 1)
            oi[b, s, :n_pick] = torch.from_numpy(rng.choice(jmax + 1, size=n_pick, replace=False))
    return {"image": img, "act": act, "pose": pose, "oracle": oi, "geom": oi.clone()}


# ------------------------------------------------------------------ Test 1: EDM
def test_01_edm_preconditioning_schedule_and_init_variance():
    torch.manual_seed(0)
    denoiser = EDMDenoiser(dz=DZ, dc=DM, hid=512, n_blocks=4)
    denoiser.eval()

    x = torch.randn(8, DZ) * 1.7 + 0.3
    h = torch.randn(8, DM)

    # 1. Preconditioning reproduces input at small sigma
    sig_tiny = torch.full((8,), 1e-6, dtype=torch.float32)
    out_tiny = denoiser(x, sig_tiny, h)
    assert out_tiny.dtype == torch.float32
    assert torch.allclose(out_tiny, x, atol=1e-4), f"max diff = {(out_tiny - x).abs().max().item()}"

    # Confirm latent_norm is NOT applied inside EDMDenoiser (output keeps input's scale/mean)
    assert abs(out_tiny.mean().item() - x.mean().item()) < 1e-3
    assert abs(out_tiny.std().item() - x.std().item()) < 1e-3

    # 2. Loss weight and stable F-residual target are finite over [0.002, 20.0]
    sig_grid = torch.tensor([SIGMA_TRAIN_MIN, 0.01, 0.1, 1.0, 5.0, SIGMA_TRAIN_MAX], dtype=torch.float32)
    lw = edm_loss_weight(sig_grid)
    assert torch.isfinite(lw).all() and (lw > 0).all()
    z_clean = torch.randn(6, DZ)
    eps = torch.randn(6, DZ)
    x_noisy = z_clean + sig_grid[:, None] * eps
    f_tgt = edm_target_F(z_clean, x_noisy, sig_grid)
    assert torch.isfinite(f_tgt).all()
    # Algebraic check: (z - c_skip*(z + s*eps))/c_out == (s*z - eps)/sqrt(s^2+1)
    expected = (sig_grid[:, None] * z_clean - eps) / torch.sqrt(sig_grid[:, None] ** 2 + SIGMA_DATA ** 2)
    assert torch.allclose(f_tgt, expected, atol=1e-3)

    # Training sigma sampling respects bounds
    gen = torch.Generator().manual_seed(42)
    s_samp = sample_sigma((10000,), device="cpu", generator=gen)
    assert float(s_samp.min()) >= SIGMA_TRAIN_MIN - 1e-7
    assert float(s_samp.max()) <= SIGMA_TRAIN_MAX + 1e-7

    # 3. Karras 3-step and 5-step schedules
    s3 = karras_sigmas(3)
    assert s3.shape == (4,)
    assert math.isclose(float(s3[0]), SIGMA_MAX, rel_tol=1e-6)
    assert math.isclose(float(s3[-2]), SIGMA_MIN, rel_tol=1e-5)
    assert float(s3[-1]) == 0.0
    assert (s3[:-1] > s3[1:]).all()

    s5 = karras_sigmas(5)
    assert s5.shape == (6,)
    assert math.isclose(float(s5[0]), SIGMA_MAX, rel_tol=1e-6)
    assert float(s5[-1]) == 0.0

    # 4. Euler sampler initializes x_0 with variance sigma_max^2 = 25.0 (NOT 1.0)
    class IdentityDenoiser:
        dz = DZ

        def __call__(self, x_in, sigma, c):
            return x_in  # d = (x - D)/sigma = 0, so euler_sample returns x_0 untouched

    h_big = torch.zeros(512, DM)
    x0 = euler_sample(IdentityDenoiser(), h_big, n_steps=3, generator=torch.Generator().manual_seed(7))
    emp_var = float(x0.var().item())
    assert abs(emp_var - SIGMA_MAX ** 2) < 0.5, f"Expected init var ~25.0, got {emp_var:.3f}"


# ------------------------------------------------------------------ Test 2: Shapes & dtypes
@pytest.mark.parametrize("variant", Q1_VARIANTS)
@pytest.mark.parametrize("mode", Q1_MODES)
def test_02_shapes_dtypes_all_variants_and_modes(variant, mode):
    torch.manual_seed(1)
    model = Q1WorldModel(variant=variant, mode=mode, W=16, k=8)
    b = _synthetic_batch(B=2, T=32, k=8, seed=2)
    R = dict(RECIPE, batch_traj=2, tf_targets=8, rollout_starts=2, rollout_len=4)
    rng = np.random.default_rng(123)
    gen = torch.Generator().manual_seed(456)
    dgen = torch.Generator().manual_seed(789)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        total, l_rec, l_pred, logs, H = compute_losses(model, b, rng, R, gen, diff_gen=dgen, w=0.01, compute_sample_mse=True)

    assert H.shape == (2, 32, DZ)
    assert total.ndim == 0 and torch.isfinite(total)
    assert l_rec.dtype == torch.float32 and torch.isfinite(l_rec)
    assert l_pred.dtype == torch.float32 and torch.isfinite(l_pred)
    assert "loss_rec" in logs and ("loss_diff" if mode == "diff" else "loss_reg") in logs
    assert "sample_pixel_mse" in logs and math.isfinite(logs["sample_pixel_mse"])

    # Also verify C's full_pass + rollout_step equals C's features path
    if variant == "C" and mode == "diff":
        model.eval()
        with torch.no_grad():
            H32 = model.encoder(b["image"]).float()
            A, P = b["act"], b["pose"]
            feats_all, cache = model.predictor.full_pass(H32, A, P)
            s = torch.tensor([20, 22])
            rows = torch.tensor([0, 1])
            state = model.predictor.rollout_init(cache, rows, s)
            Hr = H32.clone()
            z_step = torch.randn(2, DZ)
            Hr[0, 21] = z_step[0]
            Hr[1, 23] = z_step[1]
            h_inc = model.predictor.rollout_step(state, z_step, A[rows, s + 1], P[rows, s + 1], s + 1)
            h_ref, _ = model.predictor.features(Hr, A, P, (s + 1)[:, None])
            assert torch.allclose(h_inc, h_ref[:, 0], atol=1e-4)


# ------------------------------------------------------------------ Test 3: Retrieval unchanged
@pytest.mark.parametrize("variant", ("E", "Geom", "D", "Bh"))
def test_03_retrieval_unchanged_and_real_upto(variant):
    torch.manual_seed(10)
    q1_m = Q1WorldModel(variant=variant, mode="diff", W=16, k=8)
    mm_m = MMWorldModel(variant=variant, W=16, k=8, lm=0.0)
    mm_m.predictor.load_state_dict(q1_m.predictor.state_dict())
    q1_m.eval()
    mm_m.eval()

    b = _synthetic_batch(B=2, T=40, k=8, seed=11)
    H = torch.randn(2, 40, DZ)
    A, P = b["act"], b["pose"]
    OI = b["oracle"] if variant in ("D", "Geom") else None
    t = torch.tensor([[20, 25, 35], [18, 28, 38]], dtype=torch.long)

    with torch.no_grad():
        g1 = torch.Generator().manual_seed(99)
        g2 = torch.Generator().manual_seed(99)
        h1, info1 = q1_m.predictor.features(H, A, P, t, OI, g1)
        h2, info2 = mm_m.predictor.features(H, A, P, t, OI, g2)
        assert torch.equal(info1["sel"], info2["sel"])
        assert torch.equal(info1["selv"], info2["selv"])
        assert torch.equal(h1, h2)

        # real_upto as int
        ru_int = 10
        q1_m.predictor.real_upto = ru_int
        mm_m.predictor.real_upto = ru_int
        try:
            g1 = torch.Generator().manual_seed(100)
            g2 = torch.Generator().manual_seed(100)
            h1, info1 = q1_m.predictor.features(H, A, P, t, OI, g1)
            h2, info2 = mm_m.predictor.features(H, A, P, t, OI, g2)
            assert torch.equal(info1["sel"], info2["sel"])
            assert torch.equal(h1, h2)
            valid = info1["selv"]
            if valid.any():
                assert int(info1["sel"][valid].max()) <= ru_int
        finally:
            q1_m.predictor.real_upto = None
            mm_m.predictor.real_upto = None

        # real_upto as 1-D LongTensor [N]
        ru_vec = torch.tensor([6, 14], dtype=torch.long)
        q1_m.predictor.real_upto = ru_vec
        mm_m.predictor.real_upto = ru_vec
        try:
            g1 = torch.Generator().manual_seed(101)
            g2 = torch.Generator().manual_seed(101)
            h1, info1 = q1_m.predictor.features(H, A, P, t, OI, g1)
            h2, info2 = mm_m.predictor.features(H, A, P, t, OI, g2)
            assert torch.equal(info1["sel"], info2["sel"])
            assert torch.equal(h1, h2)
            for row_i in range(2):
                v_i = info1["selv"][row_i]
                if v_i.any():
                    assert int(info1["sel"][row_i][v_i].max()) <= int(ru_vec[row_i])
        finally:
            q1_m.predictor.real_upto = None
            mm_m.predictor.real_upto = None


# ------------------------------------------------------------------ Test 4: Gradient routing & encoder LR
@pytest.mark.parametrize("mode", Q1_MODES)
def test_04_gradient_routing_and_encoder_lr(mode):
    torch.manual_seed(20)
    model = Q1WorldModel(variant="Bh", mode=mode, W=16, k=8)
    b = _synthetic_batch(B=2, T=32, k=8, seed=21)
    R = dict(RECIPE, batch_traj=2, tf_targets=8, rollout_starts=2, rollout_len=4)

    # (a) L_pred (L_diff / L_reg) sends ZERO gradient to decoder, nonzero to predictor & denoiser/head
    model.zero_grad(set_to_none=True)
    _, _, l_pred, _, _ = compute_losses(
        model, b, np.random.default_rng(1), R, torch.Generator().manual_seed(2),
        diff_gen=torch.Generator().manual_seed(3), w=0.01
    )
    l_pred.backward()
    for n, p in model.decoder.named_parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0, f"decoder.{n} got grad from L_pred"
    pred_gn = sum(float(p.grad.abs().sum()) for p in model.predictor.parameters() if p.grad is not None)
    assert pred_gn > 0.0
    head_mod = model.denoiser if mode == "diff" else model.head
    head_gn = sum(float(p.grad.abs().sum()) for p in head_mod.parameters() if p.grad is not None)
    assert head_gn > 0.0
    enc_gn = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters() if p.grad is not None)
    assert enc_gn > 0.0, "encoder must receive gradient from L_pred through context h"

    # (b) L_rec sends ZERO gradient to predictor and denoiser/head, nonzero to encoder & decoder
    model.zero_grad(set_to_none=True)
    _, l_rec, _, _, _ = compute_losses(
        model, b, np.random.default_rng(1), R, torch.Generator().manual_seed(2),
        diff_gen=torch.Generator().manual_seed(3), w=0.01
    )
    l_rec.backward()
    for n, p in model.predictor.named_parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0, f"predictor.{n} got grad from L_rec"
    for n, p in head_mod.named_parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0, f"head/denoiser.{n} got grad from L_rec"
    assert sum(float(p.grad.abs().sum()) for p in model.decoder.parameters() if p.grad is not None) > 0.0
    assert sum(float(p.grad.abs().sum()) for p in model.encoder.parameters() if p.grad is not None) > 0.0

    # (c) Target code z_next gets ZERO gradient through BOTH noised input x and target
    z_next = torch.randn(2, 4, DZ, requires_grad=True)
    h = torch.randn(2, 4, DM, requires_grad=True)
    from q1.train import _pred_loss_and_feed
    sigma = sample_sigma((2, 4), device="cpu", generator=torch.Generator().manual_seed(5)) if mode == "diff" else None
    eps = torch.randn(2, 4, DZ) if mode == "diff" else None
    lp, z_feed = _pred_loss_and_feed(model, h, z_next, sigma=sigma, eps=eps)
    lp.backward()
    assert z_next.grad is None or float(z_next.grad.abs().max()) == 0.0, "z_next leaked gradient!"
    assert h.grad is not None and float(h.grad.abs().max()) > 0.0
    assert not z_feed.requires_grad, "rollout feedback z_feed must be detached!"

    # (d) After one optimizer step with update_lr, encoder groups' lr == 0.3 * other groups' lr
    opt = build_optimizer(model, R)
    base_lr = update_lr(opt, step=50, total_steps=1000, R=R)
    opt.zero_grad(set_to_none=True)
    total, _, _, _, _ = compute_losses(
        model, b, np.random.default_rng(7), R, torch.Generator().manual_seed(8),
        diff_gen=torch.Generator().manual_seed(9), w=0.01
    )
    total.backward()
    opt.step()
    enc_lrs = [g["lr"] for g in opt.param_groups if g["name"].startswith("encoder")]
    oth_lrs = [g["lr"] for g in opt.param_groups if not g["name"].startswith("encoder")]
    assert len(enc_lrs) > 0 and len(oth_lrs) > 0
    for lr in oth_lrs:
        assert math.isclose(lr, base_lr, rel_tol=1e-9)
    for lr in enc_lrs:
        assert math.isclose(lr, 0.3 * base_lr, rel_tol=1e-9)
