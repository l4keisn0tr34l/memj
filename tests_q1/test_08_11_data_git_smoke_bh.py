"""Tests 8, 9, 10, and 11: no-label spy, zero pilot edits, 50-step CPU smoke run, Bh chunked backward."""
from __future__ import annotations

import math
import os
import subprocess

import numpy as np
import pytest
import torch

# Import pilot_mm.models first (PILOT_N_AGE=25 invariant)
from pilot_mm.models import DZ
from pilot_mm.train import collapse_stats

from q1 import dataset as qds
from q1.model import Q1_MODES, Q1_VARIANTS, Q1WorldModel
from q1.train import RECIPE, build_optimizer, compute_losses, loss_backward_exact, update_lr


# ------------------------------------------------------------------ Test 8: No-label spy check
def test_08_no_simulator_labels_during_training_all_variants(monkeypatch):
    man = qds.load_manifest()
    names2 = man["train"][:2]
    real_np_load = np.load

    for variant in Q1_VARIANTS:
        opened_paths: list[str] = []
        accessed_keys: list[tuple[str, str]] = []

        class SpyNpz:
            def __init__(self, inner, path):
                self._inner = inner
                self._path = str(path)

            def __getitem__(self, key):
                accessed_keys.append((self._path, str(key)))
                return self._inner[key]

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._inner.close()

            def close(self):
                self._inner.close()

            @property
            def files(self):
                return self._inner.files

        def spy_load(file, *args, **kwargs):
            opened_paths.append(str(file))
            obj = real_np_load(file, *args, **kwargs)
            if isinstance(obj, np.lib.npyio.NpzFile):
                return SpyNpz(obj, file)
            return obj

        monkeypatch.setattr(np, "load", spy_load)
        try:
            ds = qds.Q1TrajData(names2, "train", variant=variant)
            items = [ds[0], ds[1]]
            batch = torch.utils.data.default_collate(items)
            # Slice to T=36 for fast CPU forward/backward step
            batch_s = {k: (v[:, :36] if torch.is_tensor(v) and v.ndim >= 2 else v) for k, v in batch.items()}
            # Mask precomputed indices >= 36 if any (only happens for s < 36? No, s < 36 only has picks <= s-17 < 36)
            model = Q1WorldModel(variant=variant, mode="diff", W=16, k=8)
            R = dict(RECIPE, batch_traj=2, tf_targets=4, rollout_starts=2, rollout_len=4)
            total, _, _, _, _ = compute_losses(
                model, batch_s, np.random.default_rng(0), R, torch.Generator().manual_seed(1),
                diff_gen=torch.Generator().manual_seed(2), w=0.01
            )
            total.backward()
        finally:
            monkeypatch.setattr(np, "load", real_np_load)

        # NEVER read vis, layout, or maze_layout for ANY variant
        forbidden = {"vis", "layout", "maze_layout"}
        bad_keys = [(p, k) for p, k in accessed_keys if k in forbidden]
        assert not bad_keys, f"Variant {variant} accessed forbidden simulator label keys: {bad_keys}"

        # oracle_train.npz opened ONLY for D
        opened_oracle = [p for p in opened_paths if "oracle_" in os.path.basename(p)]
        if variant == "D":
            assert len(opened_oracle) == 1
            assert "oracle" in batch and "geom" not in batch
        else:
            assert len(opened_oracle) == 0, f"Variant {variant} unexpectedly opened {opened_oracle}"
            assert "oracle" not in batch

        # geom_train.npz opened ONLY for Geom
        opened_geom = [p for p in opened_paths if "geom_" in os.path.basename(p)]
        if variant == "Geom":
            assert len(opened_geom) == 1
            assert "geom" in batch and "oracle" not in batch
        else:
            assert len(opened_geom) == 0, f"Variant {variant} unexpectedly opened {opened_geom}"
            assert "geom" not in batch


# ------------------------------------------------------------------ Test 9: Zero edits to pilot/ and pilot_mm/
def test_09_zero_edits_to_pilot_and_pilot_mm():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    diff_origin = subprocess.check_output(
        ["git", "diff", "--stat", "origin/q1-uncertainty", "--", "pilot/", "pilot_mm/"],
        cwd=repo_root,
        text=True,
    ).strip()
    assert diff_origin == "", f"Edits vs origin/q1-uncertainty in pilot/ or pilot_mm/:\n{diff_origin}"

    diff_wt = subprocess.check_output(
        ["git", "diff", "--stat", "--", "pilot/", "pilot_mm/"],
        cwd=repo_root,
        text=True,
    ).strip()
    assert diff_wt == "", f"Uncommitted edits in pilot/ or pilot_mm/:\n{diff_wt}"

    untracked = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "pilot/", "pilot_mm/"],
        cwd=repo_root,
        text=True,
    ).strip()
    assert untracked == "", f"Untracked or modified files in pilot/ or pilot_mm/:\n{untracked}"


# ------------------------------------------------------------------ Test 10: 50-step CPU smoke run
@pytest.mark.parametrize("mode", Q1_MODES)
def test_10_50_step_cpu_smoke_run_per_mode(mode):
    man = qds.load_manifest()
    names2 = man["train"][:2]
    ds = qds.Q1TrajData(names2, "train", variant="A")
    # Slice first 48 frames of 2 real trajectories so 50 full forward+backward steps finish quickly on CPU
    batch = torch.utils.data.default_collate([ds[0], ds[1]])
    batch = {k: (v[:, :48] if torch.is_tensor(v) and v.ndim >= 2 else v) for k, v in batch.items()}

    torch.manual_seed(100)
    model = Q1WorldModel(variant="A", mode=mode, W=16, k=8)
    R = dict(RECIPE, batch_traj=2, tf_targets=8, rollout_starts=2, rollout_len=4, warmup=10)
    opt = build_optimizer(model, R)
    gen = torch.Generator().manual_seed(101)
    dgen = torch.Generator().manual_seed(102)

    losses = []
    rec_losses = []
    pred_losses = []
    model.train()
    for step in range(50):
        update_lr(opt, step, total_steps=50, R=R)
        rng = np.random.default_rng([0, step, 11])
        opt.zero_grad(set_to_none=True)
        total, l_rec, l_pred, logs, H = compute_losses(model, batch, rng, R, gen, diff_gen=dgen, w=0.01)
        assert torch.isfinite(total) and torch.isfinite(l_rec) and torch.isfinite(l_pred)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), R["grad_clip"])
        opt.step()
        losses.append(float(total.item()))
        rec_losses.append(float(l_rec.item()))
        pred_losses.append(float(l_pred.item()))

    # Losses must fall from early steps to late steps
    assert np.mean(losses[-5:]) < np.mean(losses[:5]), f"Total loss did not fall: {losses[:5]} -> {losses[-5:]}"
    assert np.mean(rec_losses[-5:]) < np.mean(rec_losses[:5]), f"L_rec did not fall: {rec_losses[:5]} -> {rec_losses[-5:]}"
    assert np.mean(pred_losses[-5:]) < np.mean(pred_losses[:5]), f"L_pred did not fall: {pred_losses[:5]} -> {pred_losses[-5:]}"

    with torch.no_grad():
        H_end = model.encoder(batch["image"]).detach()
    z_std, z_rank = collapse_stats(H_end, n=96, seed=0)
    assert math.isfinite(z_std) and z_std > 0.1, f"Degenerate z_std={z_std}"
    assert math.isfinite(z_rank) and z_rank > 5.0, f"Degenerate z_rank={z_rank}"


# ------------------------------------------------------------------ Test 11: Bh chunked backward equivalence
@pytest.mark.parametrize("mode", Q1_MODES)
def test_11_bh_chunked_backward_matches_unchunked(mode):
    torch.manual_seed(110)
    rng_np = np.random.default_rng(111)
    B, T = 2, 64
    b = {
        "image": torch.from_numpy(rng_np.integers(0, 256, size=(B, T, 64, 64, 3), dtype=np.uint8)),
        "act": torch.from_numpy(rng_np.integers(0, 6, size=(B, T), dtype=np.int64)),
        "pose": torch.from_numpy(rng_np.normal(size=(B, T, 4)).astype(np.float32)),
    }
    R = dict(RECIPE, batch_traj=2, tf_targets=8, rollout_starts=4, rollout_len=4)

    model = Q1WorldModel(variant="Bh", mode=mode, W=16, k=8)
    model.train()
    model.predictor.k_train = 40  # Soft phase (k_train > 8)

    # chunks = 1
    model.zero_grad(set_to_none=True)
    lv1, logs1 = loss_backward_exact(
        model, b, np.random.default_rng(555), R,
        torch.Generator().manual_seed(666), diff_gen=torch.Generator().manual_seed(777),
        w=0.01, chunks=1,
    )
    grads1 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # chunks = 2
    model.zero_grad(set_to_none=True)
    lv2, logs2 = loss_backward_exact(
        model, b, np.random.default_rng(555), R,
        torch.Generator().manual_seed(666), diff_gen=torch.Generator().manual_seed(777),
        w=0.01, chunks=2,
    )
    grads2 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # Direct compute_losses backward
    model.zero_grad(set_to_none=True)
    total_ref, _, _, logs_ref, _ = compute_losses(
        model, b, np.random.default_rng(555), R,
        torch.Generator().manual_seed(666), diff_gen=torch.Generator().manual_seed(777),
        w=0.01,
    )
    total_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    assert math.isclose(lv1, lv2, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(lv1, float(total_ref.item()), rel_tol=1e-5, abs_tol=1e-5)
    assert set(grads1.keys()) == set(grads2.keys()) == set(grads_ref.keys())
    for name in grads1:
        assert torch.allclose(grads1[name], grads2[name], atol=1e-4, rtol=1e-3), (
            f"Grad mismatch chunks=1 vs 2 on {name}: max diff={(grads1[name] - grads2[name]).abs().max().item()}"
        )
        assert torch.allclose(grads1[name], grads_ref[name], atol=1e-4, rtol=1e-3), (
            f"Grad mismatch chunks=1 vs compute_losses on {name}: max diff={(grads1[name] - grads_ref[name]).abs().max().item()}"
        )
