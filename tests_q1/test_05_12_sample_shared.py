"""Tests 5, 12, and 12b: multi-future seeding, bs_traj invariance, shared-memory Bh bias, helper parity."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from pilot_mm.models import DM, DZ

from q1.model import Q1WorldModel
from q1.sample import (
    STREAM_E_PICK,
    derive_seed,
    features_with_memories,
    imagine_step_stream,
    select_random_batched,
)


def _synthetic_trajs(B=2, T=60, seed=0):
    rng = np.random.default_rng(seed)
    img = torch.from_numpy(rng.integers(0, 256, size=(B, T, 64, 64, 3), dtype=np.uint8))
    act = torch.from_numpy(rng.integers(0, 6, size=(B, T), dtype=np.int64))
    pos = rng.uniform(0.5, 8.5, size=(B, T, 2)).astype(np.float32)
    ang = rng.uniform(-math.pi, math.pi, size=(B, T)).astype(np.float32)
    pose = torch.from_numpy(np.concatenate([pos, np.cos(ang)[..., None], np.sin(ang)[..., None]], axis=-1))
    vis_list = [rng.random((T, 81)) < 0.2 for _ in range(B)]
    return img, act, pose, vis_list


def _collect_rollout(model, img, act, pose, traj_ids, t0s, horizon=6, n_futures=4, **kwargs):
    zs, sels, selvs, biases, frames = [], [], [], [], []
    for out in imagine_step_stream(
        model=model,
        img=img,
        A=act,
        P=pose,
        traj_ids=traj_ids,
        t0s=t0s,
        horizon=horizon,
        n_futures=n_futures,
        **kwargs,
    ):
        zs.append(out["z"])
        if out["sel"] is not None:
            sels.append(out["sel"])
        if out["selv"] is not None:
            selvs.append(out["selv"])
        if out["bias"] is not None:
            biases.append(out["bias"])
        if out["frames"] is not None:
            frames.append(out["frames"])
    return {
        "z": torch.stack(zs, dim=0),
        "sel": torch.stack(sels, dim=0) if sels else None,
        "selv": torch.stack(selvs, dim=0) if selvs else None,
        "bias": torch.stack(biases, dim=0) if biases else None,
        "frames": torch.stack(frames, dim=0) if frames else None,
    }


# ------------------------------------------------------------------ Test 5: Futures & bs_traj invariance
@pytest.mark.parametrize("variant", ("E", "Bh", "C"))
def test_05_bs_traj_invariance_and_future_isolation(variant):
    torch.manual_seed(30)
    model = Q1WorldModel(variant=variant, mode="diff", W=16, k=8)
    model.eval()
    img, act, pose, _ = _synthetic_trajs(B=2, T=50, seed=31)
    t0s = (22,)
    horizon = 6
    n_futures = 4

    # Batch of 2 trajectories
    out_b2 = _collect_rollout(model, img, act, pose, traj_ids=[10, 27], t0s=t0s, horizon=horizon, n_futures=n_futures, base_seed=5)
    # Batch of 1 trajectory each
    out_b1_0 = _collect_rollout(model, img[0:1], act[0:1], pose[0:1], traj_ids=[10], t0s=t0s, horizon=horizon, n_futures=n_futures, base_seed=5)
    out_b1_1 = _collect_rollout(model, img[1:2], act[1:2], pose[1:2], traj_ids=[27], t0s=t0s, horizon=horizon, n_futures=n_futures, base_seed=5)

    if variant != "C":
        assert torch.equal(out_b2["sel"][:, 0], out_b1_0["sel"][:, 0])
        assert torch.equal(out_b2["sel"][:, 1], out_b1_1["sel"][:, 0])
        assert torch.equal(out_b2["selv"][:, 0], out_b1_0["selv"][:, 0])
        assert torch.equal(out_b2["selv"][:, 1], out_b1_1["selv"][:, 0])
    assert torch.allclose(out_b2["z"][:, 0], out_b1_0["z"][:, 0], atol=1e-5)
    assert torch.allclose(out_b2["z"][:, 1], out_b1_1["z"][:, 0], atol=1e-5)
    assert torch.allclose(out_b2["frames"][:, 0], out_b1_0["frames"][:, 0], atol=1e-5)
    assert torch.allclose(out_b2["frames"][:, 1], out_b1_1["frames"][:, 0], atol=1e-5)

    # Different future seeds produce different futures
    assert not torch.allclose(out_b1_0["z"][:, 0, 0], out_b1_0["z"][:, 0, 1])

    # Future isolation: future 0 when run with n_futures=1 matches future 0 when run with n_futures=4
    out_n1 = _collect_rollout(model, img[0:1], act[0:1], pose[0:1], traj_ids=[10], t0s=t0s, horizon=horizon, n_futures=1, base_seed=5)
    if variant != "C":
        assert torch.equal(out_b1_0["sel"][:, 0, 0], out_n1["sel"][:, 0, 0])
    assert torch.allclose(out_b1_0["z"][:, 0, 0], out_n1["z"][:, 0, 0], atol=1e-5)

    # For C (FullPredictor incremental KV cache): scrambling future real frames >= t0 must NOT leak into context
    if variant == "C":
        img_scram = img[0:1].clone()
        img_scram[:, t0s[0] :] = 255 - img_scram[:, t0s[0] :]
        out_scram = _collect_rollout(model, img_scram, act[0:1], pose[0:1], traj_ids=[10], t0s=t0s, horizon=horizon, n_futures=n_futures, base_seed=5)
        assert torch.equal(out_b1_0["z"], out_scram["z"])


def test_05_E_batched_force_sel_matches_row_by_row_select_including_few_candidates():
    torch.manual_seed(32)
    model = Q1WorldModel(variant="E", mode="diff", W=16, k=8)
    model.eval()
    pred = model.predictor
    R, T = 6, 40
    H = torch.randn(R, T, DZ)
    A = torch.randint(0, 6, (R, T))
    P = torch.randn(R, T, 4)
    # Include early steps with < k valid candidates (t=18 -> 3 valid, t=15 -> 0 valid)
    t = torch.tensor([[15], [18], [20], [25], [30], [35]], dtype=torch.long)
    ru = torch.tensor([14, 17, 19, 10, 20, 34], dtype=torch.long)
    seeds = [derive_seed(0, STREAM_E_PICK, r, 20, r, 0) for r in range(R)]

    with torch.no_grad():
        sel_b, selv_b, _ = select_random_batched(pred, T, t, seeds, device=H.device, real_upto=ru)
        pred.real_upto = None
        h_b, info_b = pred.features(H, A, P, t, None, None, force_sel=sel_b)

        for r in range(R):
            pred.real_upto = int(ru[r].item())
            try:
                gen_r = torch.Generator(device=H.device).manual_seed(seeds[r])
                h_r, info_r = pred.features(H[r : r + 1], A[r : r + 1], P[r : r + 1], t[r : r + 1], None, gen_r)
                assert torch.equal(info_b["sel"][r : r + 1], info_r["sel"])
                assert torch.equal(info_b["selv"][r : r + 1], info_r["selv"])
                assert torch.allclose(h_b[r : r + 1], h_r, atol=1e-6)
            finally:
                pred.real_upto = None


@pytest.mark.parametrize("variant", ("Geom", "D"))
def test_05_geom_and_D_picks_identical_across_all_16_futures(variant):
    torch.manual_seed(33)
    model = Q1WorldModel(variant=variant, mode="diff", W=16, k=8)
    model.eval()
    img, act, pose, vis_list = _synthetic_trajs(B=1, T=50, seed=34)
    out = _collect_rollout(
        model,
        img,
        act,
        pose,
        traj_ids=[0],
        t0s=(25,),
        horizon=5,
        n_futures=16,
        vis_np=vis_list if variant == "D" else None,
        decode=False,
    )
    sel = out["sel"]  # [horizon, 1, 16, 8]
    for f in range(1, 16):
        assert torch.equal(sel[:, 0, f], sel[:, 0, 0])
    # Also confirm real-only restriction (< 25)
    valid = out["selv"]
    assert int(sel[valid].max()) < 25


def test_05_side_checks_avg_guess_mean_code_and_5_steps():
    torch.manual_seed(35)
    model = Q1WorldModel(variant="A", mode="diff", W=16, k=8)
    model.eval()
    img, act, pose, _ = _synthetic_trajs(B=1, T=40, seed=36)

    steps_5 = list(imagine_step_stream(model, img, act, pose, [0], (20,), horizon=3, n_futures=4, n_steps=5, decode=False))
    assert len(steps_5) == 3 and steps_5[0]["z"].shape == (1, 4, DZ)

    avg = list(imagine_step_stream(model, img, act, pose, [0], (20,), horizon=3, reading="avg_guess", decode=True))
    assert len(avg) == 3 and avg[0]["z"].shape == (1, 1, DZ) and avg[0]["frames"].shape == (1, 1, 64, 64, 3)

    mc = list(imagine_step_stream(model, img, act, pose, [0], (20,), horizon=3, n_futures=4, reading="mean_code", decode=True))
    assert len(mc) == 3 and mc[0]["mean_code_z"].shape == (1, DZ) and mc[0]["mean_code_frames"].shape == (1, 64, 64, 3)


# ------------------------------------------------------------------ Test 12: Shared-memory diagnostic preserves Bh bias
def test_12_shared_memory_preserves_bh_weights_and_group_separation():
    torch.manual_seed(120)
    model = Q1WorldModel(variant="Bh", mode="diff", W=16, k=8)
    model.eval()
    img, act, pose, _ = _synthetic_trajs(B=2, T=60, seed=121)

    # 2 distinct trajectories x 1 start x 16 futures = 32 concurrent futures
    out = _collect_rollout(
        model,
        img,
        act,
        pose,
        traj_ids=[0, 1],
        t0s=(35,),
        horizon=4,
        n_futures=16,
        real_only=True,
        shared_memory=True,
        decode=False,
    )
    sel = out["sel"]      # [4, 2, 16, 8]
    selv = out["selv"]    # [4, 2, 16, 8]
    bias = out["bias"]    # [4, 2, 16, 8]
    assert bias is not None

    # Within each group g in {0, 1}, all 16 futures share future 0's (sel, selv, bias)
    for g in range(2):
        for f in range(1, 16):
            assert torch.equal(sel[:, g, f], sel[:, g, 0])
            assert torch.equal(selv[:, g, f], selv[:, g, 0])
            assert torch.equal(bias[:, g, f], bias[:, g, 0])

        # Bh's learned bias is strictly non-zero (NOT zeroed by force_sel!)
        valid_b = bias[:, g, 0][selv[:, g, 0]]
        assert valid_b.numel() > 0
        assert float(valid_b.abs().max()) > 1e-4, "Bh shared bias was zeroed!"

    # Distinct trajectories must NOT share each other's bias
    assert not torch.allclose(bias[:, 0, 0][selv[:, 0, 0]], bias[:, 1, 0][selv[:, 1, 0]])


# ------------------------------------------------------------------ Test 12b: features_with_memories bit-exact parity
@pytest.mark.parametrize("variant", ("Bh", "E"))
def test_12b_features_with_memories_bit_exact_parity(variant):
    torch.manual_seed(122)
    model = Q1WorldModel(variant=variant, mode="diff", W=16, k=8)
    model.eval()
    pred = model.predictor

    N, T = 4, 50
    H = torch.randn(N, T, DZ)
    A = torch.randint(0, 6, (N, T))
    P = torch.randn(N, T, 4)
    # Include t=15 (0 valid), t=18 (3 valid < k=8), t=25 (many valid), t=45 (many valid)
    t = torch.tensor([[15], [18], [25], [45]], dtype=torch.long)

    cases = [
        None,
        20,
        torch.tensor([14, 17, 22, 30], dtype=torch.long),
    ]
    with torch.no_grad():
        for ru in cases:
            pred.real_upto = ru
            try:
                g1 = torch.Generator().manual_seed(777)
                h_ref, info_ref = pred.features(H, A, P, t, None, g1)

                g2 = torch.Generator().manual_seed(777)
                X = pred.emb(H, A, P)
                sel, selv, bias = pred.select(H, A, P, X, t, None, g2)
                h_helper, info_helper = features_with_memories(pred, H, A, P, t, sel, selv, bias)

                assert torch.equal(info_helper["sel"], info_ref["sel"])
                assert torch.equal(info_helper["selv"], info_ref["selv"])
                assert torch.equal(h_helper, h_ref), f"Bit-exact parity failed for variant={variant}, real_upto={ru}"
            finally:
                pred.real_upto = None
