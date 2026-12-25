"""Memory Maze model, oracle, manifest and loss tests (CPU). Run separately from tests/: importing pilot_mm.models
sets PILOT_N_AGE=25 for the process (25 age buckets), which the grid tests must not see."""
import json
import os

import numpy as np
import pytest
import torch

from pilot_mm.models import DZ, VARIANTS, MMDecoder, MMEncoder, MMWorldModel, image_mse, pose_features
from pilot_mm import dataset as ds
from pilot_mm.oracle import categories_and_oracle, oracle_freerun, seen_age_freerun
from pilot_mm.train import RECIPE, compute_loss
from pilot.latent_match import latent_match_loss

W, K = 16, 8


def _batch(B=2, T=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    H = torch.nn.functional.layer_norm(torch.randn(B, T, DZ, generator=g), (DZ,))
    A = torch.randint(0, 6, (B, T), generator=g)
    P = torch.cat([torch.rand(B, T, 2, generator=g) * 9, torch.nn.functional.normalize(torch.randn(B, T, 2, generator=g), dim=-1)], -1)
    OI = torch.full((B, T, K), -1, dtype=torch.long)
    for s in range(T):
        if s - 1 - W >= 0:
            OI[:, s] = torch.randint(0, s - W, (B, K), generator=g)
    return H, A, P, OI


def test_param_counts():
    enc, dec = MMEncoder(), MMDecoder()
    assert abs(sum(p.numel() for p in enc.parameters()) - 0.95e6) < 0.01e6
    assert abs(sum(p.numel() for p in dec.parameters()) - 3.8e6) < 0.05e6


def test_encoder_decoder_shapes_and_layernorm():
    img = torch.randint(0, 256, (2, 3, 64, 64, 3), dtype=torch.uint8)
    z = MMEncoder()(img)
    assert z.shape == (2, 3, DZ)
    assert torch.allclose(z.mean(-1), torch.zeros(2, 3), atol=1e-4)
    out = MMDecoder()(z)
    assert out.shape == (2, 3, 64, 64, 3)
    assert image_mse(out, img).ndim == 0


def test_pose_features_periodic_and_bounded():
    P = torch.tensor([[1.0, 2.0, 1.0, 0.0], [1.0 + 18.0, 2.0, 1.0, 0.0]])
    f = pose_features(P)
    assert f.shape == (2, 28)
    assert torch.allclose(f[0], f[1], atol=1e-4)            # longest period is 18 tiles (twice the maze)
    assert f.abs().max() <= 1.0 + 1e-6


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_future_leakage(variant):
    torch.manual_seed(0)
    m = MMWorldModel(variant).eval()
    H, A, P, OI = _batch()
    T = H.shape[1]
    t = torch.tensor([[20, 35, 50], [18, 40, 58]])
    h0, _ = m.predictor.features(H, A, P, t, OI, torch.Generator().manual_seed(1))
    for b in range(2):
        for m_ in range(3):
            tt = int(t[b, m_])
            H2, A2, P2 = H.clone(), A.clone(), P.clone()
            H2[b, tt + 1:] = torch.randn_like(H2[b, tt + 1:])
            A2[b, tt + 1:] = (A2[b, tt + 1:] + 1) % 6
            P2[b, tt + 1:] = P2[b, tt + 1:] + 1.0
            h1, _ = m.predictor.features(H2, A2, P2, t, OI, torch.Generator().manual_seed(1))
            assert torch.allclose(h0[b, m_], h1[b, m_], atol=1e-5), (variant, b, tt)


@pytest.mark.parametrize("variant", ["Bc", "Bh"])
def test_content_scorer_ignores_pose(variant):
    torch.manual_seed(0)
    m = MMWorldModel(variant).eval()
    H, A, P, OI = _batch()
    t = torch.tensor([[30, 45, 59], [25, 40, 55]])
    _, i0 = m.predictor.features(H, A, P, t, OI)
    P2 = P.clone()
    P2[..., :2] = torch.rand_like(P2[..., :2]) * 9
    _, i1 = m.predictor.features(H, A, P2, t, OI)
    assert torch.equal(i0["sel"], i1["sel"])


def test_pose_scorer_uses_pose():
    torch.manual_seed(0)
    m = MMWorldModel("B").eval()
    H, A, P, OI = _batch()
    t = torch.tensor([[30, 45, 59], [25, 40, 55]])
    _, i0 = m.predictor.features(H, A, P, t, OI)
    P2 = P.clone()
    P2[..., :2] = torch.rand_like(P2[..., :2]) * 9
    _, i1 = m.predictor.features(H, A, P2, t, OI)
    assert not torch.equal(i0["sel"], i1["sel"])


def test_oracle_uses_only_candidates():
    torch.manual_seed(0)
    m = MMWorldModel("D").eval()
    H, A, P, OI = _batch()
    OI = torch.randint(0, 60, OI.shape)                      # includes indices inside the window and the future
    t = torch.tensor([[20, 35, 50], [18, 40, 58]])
    _, info = m.predictor.features(H, A, P, t, OI)
    sel, selv = info["sel"], info["selv"]
    assert (sel[selv] <= (t[..., None] - W).expand_as(sel)[selv]).all()


@pytest.mark.parametrize("variant", ["C", "G"])
def test_incremental_matches_features(variant):
    torch.manual_seed(0)
    m = MMWorldModel(variant).eval()
    H, A, P, _ = _batch(T=30)
    feats, cache = m.predictor.full_pass(H, A, P)
    t = torch.tensor([[10], [20]])
    f_ref, _ = m.predictor.features(H, A, P, t)
    assert torch.allclose(feats[torch.arange(2)[:, None], t], f_ref, atol=1e-4)
    rows, s = torch.arange(2), torch.tensor([10, 20])
    state = m.predictor.rollout_init(cache, rows, s)
    z = torch.nn.functional.layer_norm(torch.randn(2, DZ), (DZ,))
    h_inc = m.predictor.rollout_step(state, z, A[rows, s + 1], P[rows, s + 1], s + 1)
    H2 = H.clone()
    H2[rows, s + 1] = z
    h_ref, _ = m.predictor.features(H2, A, P, (s + 1)[:, None])
    assert torch.allclose(h_inc, h_ref[:, 0], atol=1e-4)


def _vis(T=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((T, 81)) < 0.15


def test_oracle_sets_are_candidates_and_cover():
    vis = _vis()
    cat, idx, nc = categories_and_oracle(vis, W, K)
    for s in range(vis.shape[0]):
        ok = idx[s][idx[s] >= 0]
        assert (ok <= s - 1 - W).all()
        assert len(set(ok.tolist())) == len(ok)
        mem = np.nonzero(cat[s] == 1)[0]
        if s - 1 - W >= 0 and mem.size:
            first = idx[s][:nc[s]]
            covered = vis[first][:, mem].any(0) if nc[s] else np.zeros(mem.size, bool)
            coverable = vis[: s - W][:, mem].any(0)
            assert (covered == coverable).all() or nc[s] == K
    # categories: in window = last seen within s-W..s-1
    s = 120
    for c in np.nonzero(vis[s])[0]:
        prev = np.nonzero(vis[:s, c])[0]
        exp = 2 if prev.size == 0 else (0 if prev[-1] >= s - W else 1)
        assert cat[s, c] == exp


def test_oracle_freerun_only_real_before_t0():
    vis = _vis(T=300)
    t0, hz = 150, 100
    idx = oracle_freerun(vis, t0, hz, W, K)
    for i in range(hz):
        ok = idx[i][idx[i] >= 0]
        assert (ok <= min(t0 + i - 1 - W, t0 - 1)).all()
    age = seen_age_freerun(vis, t0, hz)
    for i in (0, 50, 99):
        s = t0 + i
        for c in np.nonzero(vis[s])[0]:
            prev = np.nonzero(vis[:t0, c])[0]
            assert age[i, c] == (-2 if prev.size == 0 else s - prev[-1])
        assert (age[i][~vis[s]] == -1).all()


def test_loss_is_mse_plus_lambda_latent(monkeypatch):
    R = dict(RECIPE, tf_targets=4, rollout_starts=2, rollout_len=2)
    torch.manual_seed(0)
    B, T = 2, 40
    img = torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8)
    H_, A, P, OI = _batch(B, T)
    b = {"image": img, "act": A, "pose": P, "oracle": OI}
    m0, m1 = MMWorldModel("A", lm=0.0), MMWorldModel("A", lm=0.5)
    m1.load_state_dict(m0.state_dict())
    l0, g0, _ = compute_loss(m0, b, np.random.default_rng(3), R, None)
    l1, g1, _ = compute_loss(m1, b, np.random.default_rng(3), R, None)
    assert abs(l0.item() - (g0["loss_tf"] + g0["loss_ro"])) < 1e-4
    assert abs(l1.item() - (g1["loss_tf"] + g1["loss_ro"] + 0.5 * (g1["loss_lm_tf"] + g1["loss_lm_ro"]))) < 1e-4


def test_latent_target_is_stopgrad():
    z = torch.randn(3, DZ, requires_grad=True)
    zh = torch.randn(3, DZ, requires_grad=True)
    latent_match_loss(zh, z).backward()
    assert z.grad is None and zh.grad is not None


def test_encoder_gets_gradient_from_image_loss():
    R = dict(RECIPE, tf_targets=4, rollout_starts=2, rollout_len=2)
    m = MMWorldModel("B", lm=0.0)
    B, T = 2, 40
    _, A, P, OI = _batch(B, T)
    b = {"image": torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8), "act": A, "pose": P, "oracle": OI}
    loss, _, _ = compute_loss(m, b, np.random.default_rng(0), R, None)
    loss.backward()
    assert m.encoder.conv[0].weight.grad.abs().sum() > 0


def test_manifest_frozen_and_hash(tmp_path):
    root = tmp_path
    names = [f"2022T{i:04d}-1000.npz" for i in range(20)]
    for p in range(2):
        np.savez(root / f"train_labels_part{p}.npz", names=np.array(names[p * 10:(p + 1) * 10]))
    np.savez(root / "eval_labels.npz", names=np.array(["E1.npz", "E2.npz"]))
    path = str(root / "manifest.json")
    m = ds.make_manifest("last_of_available", n_val=5, root=str(root), path=path)
    assert m["val"] == names[-5:] and m["train"] == names[:-5]
    assert ds.load_manifest(path)["sha256"] == m["sha256"]
    with pytest.raises(FileExistsError):
        ds.make_manifest("last_of_available", n_val=5, root=str(root), path=path)
    with pytest.raises(AssertionError):
        ds.make_manifest("last_of_29k", n_val=5, root=str(root), path=str(root / "m2.json"))
    d = json.load(open(path))
    d["train"].append("X.npz")
    json.dump(d, open(path, "w"))
    with pytest.raises(AssertionError):
        ds.load_manifest(path)


def test_batch_indices_resumable_and_distinct():
    a = [ds.batch_indices(0, s, 100, 8) for s in range(5)]
    b = list(ds.StepSampler(0, 2, 5, 100, 8))
    assert a[2:] == b
    assert all(len(set(x)) == 8 for x in a)


class _FakeData:
    def __init__(self, img, act, pose):
        self.img, self.act, self.pose = img, act, pose

    def __getitem__(self, i):
        return {"image": self.img[i], "act": self.act[i], "pose": self.pose[i]}


@pytest.mark.parametrize("variant", ["A", "B", "C", "D", "G", "Bh"])
def test_freerun_never_reads_real_frames_from_t0(variant):
    from pilot_mm.evaluate import freerun_eval
    from pilot_mm.judge import Judge
    torch.manual_seed(0)
    T, t0, hz = 80, 50, 6
    rng = np.random.default_rng(0)
    img = torch.randint(0, 256, (1, T, 64, 64, 3), dtype=torch.uint8)
    _, A, P, _ = _batch(1, T)
    lab = {"vis": np.packbits(rng.random((1, T, 81)) < 0.2, axis=-1), "layout": rng.integers(0, 2, (1, 9, 9)).astype(np.uint8),
           "targets_pos": rng.random((1, T, 3, 2)).astype(np.float32) * 9, "targets_vec": rng.random((1, T, 3, 2)).astype(np.float32)}
    m, j = MMWorldModel(variant).eval(), Judge().eval()
    dev = torch.device("cpu")
    r1 = freerun_eval(m, j, _FakeData(img, A, P), lab, [0], dev, t0s=(t0,), horizon=hz)
    img2 = img.clone()
    img2[:, t0:] = torch.randint(0, 256, img2[:, t0:].shape, dtype=torch.uint8)
    r2 = freerun_eval(m, j, _FakeData(img2, A, P), lab, [0], dev, t0s=(t0,), horizon=hz)
    for k in r1:
        if k.startswith(("tile_", "obj_", "vecmse_")) and not np.isnan(r1[k]):
            assert r1[k] == r2[k], k
    assert r1["imgmse_h1_100"] != r2["imgmse_h1_100"]       # the real frames did change


@pytest.mark.parametrize("chunks,ckpt", [(1, False), (2, False), (4, False), (1, True), (2, True)])
@pytest.mark.parametrize("variant", ["Bh", "B", "D"])
def test_exact_memory_fixes_give_same_gradients(variant, chunks, ckpt):
    from pilot_mm.train import loss_backward_exact
    R = dict(RECIPE, tf_targets=8, rollout_starts=2, rollout_len=3)
    B, T = 2, 60
    torch.manual_seed(0)
    _, A, P, OI = _batch(B, T)
    b = {"image": torch.randint(0, 256, (B, T, 64, 64, 3), dtype=torch.uint8), "act": A, "pose": P, "oracle": OI}
    m1 = MMWorldModel(variant, lm=0.1)
    m2 = MMWorldModel(variant, lm=0.1)
    m2.load_state_dict(m1.state_dict())
    if variant == "Bh":
        m1.predictor.k_train = m2.predictor.k_train = T
    l1, g1, _ = compute_loss(m1, b, np.random.default_rng(5), R, None)
    l1.backward()
    l2, g2 = loss_backward_exact(m2, b, np.random.default_rng(5), R, None, chunks=chunks, ckpt=ckpt)
    assert abs(l1.item() - l2) < 1e-5
    for k in g1:
        assert abs(g1[k] - g2[k]) < 1e-5, k
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
        if p1.grad is None:
            assert p2.grad is None or p2.grad.abs().max() == 0, n
            continue
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-4), n


def _sweep_res(overrides):
    base = dict(z_std_per_dim=1.0, z_effective_rank=100, val_image_mse=0.010, freerun_judge_tile_acc_1_100=0.80,
                freerun_cos_zhat_z_1_100=0.1, judge_acc_decoded_real_z=0.6, judge_acc_decoded_zhat=0.85)
    return {f"lam{l:g}@10000": dict(base, **overrides.get(l, {}), **{"lambda": l}) for l in (0, 0.01, 0.1, 1)}


def test_mm_launch_rule():
    from pilot_mm.lm_sweep import decide
    # (a): lambda = 0.1 selected, all three conditions hold
    d = decide(_sweep_res({0.1: dict(freerun_judge_tile_acc_1_100=0.83, freerun_cos_zhat_z_1_100=0.5, judge_acc_decoded_real_z=0.8),
                           1: dict(val_image_mse=0.02, freerun_judge_tile_acc_1_100=0.9)}), 10000)
    assert d["selected"] == 0.1 and d["launch"] and d["launch_via"] == "a" and not d["lam1"]["passes"]
    # (a) fails on the cosine condition
    d = decide(_sweep_res({0.1: dict(freerun_judge_tile_acc_1_100=0.83, freerun_cos_zhat_z_1_100=0.15, judge_acc_decoded_real_z=0.8)}), 10000)
    assert d["selected"] == 0.1 and not d["launch"]
    # (b): lambda = 0 selected (others within 1 pp -> smaller), gap at lambda = 0 large -> no launch
    d = decide(_sweep_res({}), 10000)
    assert d["selected"] == 0 and not d["launch"]
    # (b): lambda = 0 selected and its gap <= 5 points -> launch
    d = decide(_sweep_res({l: dict(judge_acc_decoded_real_z=0.82) for l in (0, 0.01, 0.1, 1)}), 10000)
    assert d["selected"] == 0 and d["launch"] and d["launch_via"] == "b"


@pytest.mark.parametrize("variant", ["E", "Bc", "Bh", "B"])
def test_freerun_real_only_memory(variant):
    """E-real etc. (evaluation only): with real_only, every retrieved item is a real step before its run's t0;
    without it, generated items (>= t0) do get retrieved; other variants are refused."""
    from pilot_mm.evaluate import freerun_eval
    from pilot_mm.judge import Judge
    torch.manual_seed(0)
    T, t0s, hz = 90, (30, 40), 45
    rng = np.random.default_rng(0)
    img = torch.randint(0, 256, (1, T, 64, 64, 3), dtype=torch.uint8)
    _, A, P, _ = _batch(1, T)
    lab = {"vis": np.packbits(rng.random((1, T, 81)) < 0.2, axis=-1), "layout": rng.integers(0, 2, (1, 9, 9)).astype(np.uint8),
           "targets_pos": rng.random((1, T, 3, 2)).astype(np.float32) * 9, "targets_vec": rng.random((1, T, 3, 2)).astype(np.float32)}
    m, j = MMWorldModel(variant).eval(), Judge().eval()
    pred, orig = m.predictor, m.predictor.select
    seen = []

    def rec(H, A_, P_, X, t, *a, **k):
        sel, selv, bias = orig(H, A_, P_, X, t, *a, **k)
        seen.append((sel.clone(), selv.clone(), t.clone(), pred.real_upto))
        return sel, selv, bias
    pred.select = rec
    dev = torch.device("cpu")
    freerun_eval(m, j, _FakeData(img, A, P), lab, [0], dev, t0s=t0s, horizon=hz, real_only=True)
    assert pred.real_upto is None
    ups = set()
    for sel, selv, t, up in seen:
        assert up in (t0 - 1 for t0 in t0s)
        ups.add(up)
        assert (sel[selv] <= up).all()
        assert (sel[selv] <= (t - m.W)[..., None].expand_as(sel)[selv]).all()
    assert ups == {t0 - 1 for t0 in t0s}
    seen.clear()
    freerun_eval(m, j, _FakeData(img, A, P), lab, [0], dev, t0s=(30,), horizon=hz)
    assert any((sel[selv] >= 30).any() for sel, selv, _, _ in seen)    # normal mode does retrieve generated items
    with pytest.raises(AssertionError):
        freerun_eval(MMWorldModel("A").eval(), j, _FakeData(img, A, P), lab, [0], dev, t0s=(30,), horizon=5, real_only=True)


def test_bh_chunks_rule():
    from pilot_mm.train import bh_chunks, load_chunk_table
    T = {1: 64, 2: 400, 4: 10 ** 9}
    assert [bh_chunks(k, T) for k in (None, 8, 64, 65, 400, 401, 1001)] == [1, 1, 1, 2, 2, 4, 4]
    assert bh_chunks(60, T, {2: 50}) == 2 and bh_chunks(None, T, {2: 50}) == 1     # out-of-memory floor, from k on
    assert load_chunk_table("/nonexistent.json") == {1: 8, 4: 10 ** 9}              # no table: 4 chunks above k = 8


def test_judge_plateau_rule():
    from pilot_mm.judge import plateaued
    rising = [(i * 1000, 0.85 + 0.002 * i) for i in range(1, 30)]                   # +0.2 points per 1k
    flat = [(i * 1000, 0.85 + 0.0009 * i) for i in range(1, 30)]                   # +0.09 points per 1k
    assert not plateaued(rising) and plateaued(flat) and not plateaued(flat[:4])
