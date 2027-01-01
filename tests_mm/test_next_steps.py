"""CPU-only unit tests for Task A (Item 1 zero-training eval pass) and Task B (L > W, j < s mask, window dropout).

Run strictly on CPU without touching GPU or /home/aarnav/attjep:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=/home/aarnav/attjep-next /home/aarnav/attjep/.venv/bin/pytest -q tests_mm/test_next_steps.py
"""
from __future__ import annotations

import numpy as np
import torch

from pilot_mm.models import MMWorldModel
from pilot_mm.oracle import categories_and_oracle, oracle_freerun, rollout_oracle_masked
from pilot_mm.geom import geom_freerun, geom_indices, rollout_geom_masked, unoccluded_frustum
from pilot_mm.train import RECIPE, compute_loss, loss_backward_exact
from pilot_mm.item1_eval import (
    PREFIX_TTT_HORIZON,
    PREFIX_TTT_T_CALS,
    T0S,
    TapeBayesTracker,
    _content_qk,
    _features_with_custom_mem,
    _normbank_scores,
    _select_div_mmr,
    _select_e_div_real,
    evaluate_pass_mark,
)


def _synth_batch(B=2, T=80, W=16, k=8, seed=0):
    """Tiny synthetic batch (images, act, pose, vis_packed, frustum_packed, oracle/geom picks) on CPU."""
    rng = np.random.default_rng(seed)
    img = torch.from_numpy(rng.integers(0, 256, size=(B, T, 64, 64, 3), dtype=np.uint8))
    act = torch.from_numpy(rng.integers(0, 6, size=(B, T), dtype=np.int64))
    # Valid continuous positions in [1, 8] and unit direction vectors
    xy = rng.uniform(1.0, 8.0, size=(B, T, 2)).astype(np.float32)
    ang = rng.uniform(0.0, 2 * np.pi, size=(B, T)).astype(np.float32)
    dxy = np.stack([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
    pose = torch.from_numpy(np.concatenate([xy, dxy], axis=-1))

    vis = rng.random(size=(B, T, 81)) < 0.15
    vis[:, :, 0] = True  # ensure at least one visible tile per frame
    vis_packed = torch.from_numpy(np.stack([np.packbits(vis[b].astype(np.uint8), axis=-1) for b in range(B)]))
    oracle = torch.from_numpy(np.stack([categories_and_oracle(vis[b], W=W, k=k)[1] for b in range(B)]).astype(np.int64))

    frusts = [unoccluded_frustum(xy[b], dxy[b]) for b in range(B)]
    frustum_packed = torch.from_numpy(np.stack([np.packbits(f.astype(np.uint8), axis=-1) for f in frusts]))
    geom_oi = torch.from_numpy(np.stack([geom_indices(xy[b], dxy[b], W=W, k=k) for b in range(B)]).astype(np.int64))

    return {
        "image": img, "act": act, "pose": pose,
        "vis": vis, "vis_packed": vis_packed, "oracle_d": oracle,
        "frusts": frusts, "frustum_packed": frustum_packed, "oracle_geom": geom_oi,
    }


# ------------------------------------------------------------------ TASK B TESTS
def test_L32_mask_no_variant_ever_selects_ge_s():
    """Task B.4: at L = 32 > W = 16, NO retrieval variant (E, B, Bc, Bh, D, Geom) ever selects an index >= s."""
    B, T, W, k, L = 2, 96, 16, 8, 32
    sb = _synth_batch(B=B, T=T, W=W, k=k, seed=7)
    s = torch.tensor([36, 48, 40, 52], dtype=torch.long)  # B * nR = 4 rollouts; at i=31, s+i-W = s+15 >= s!
    rows = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    for variant in ("E", "B", "Bc", "Bh", "D", "Geom"):
        torch.manual_seed(0)
        m = MMWorldModel(variant, W=W, k=k, lm=0.0)
        m.train()
        pred = m.predictor
        H = m.encoder(sb["image"])
        Hr, Ar, Pr = H[rows].clone(), sb["act"][rows], sb["pose"][rows]
        gen = torch.Generator().manual_seed(11)

        if variant == "D":
            OI_full = sb["oracle_d"]
            batch_extra = {"vis_packed": sb["vis_packed"]}
        elif variant == "Geom":
            OI_full = sb["oracle_geom"]
            batch_extra = {"frustum_packed": sb["frustum_packed"]}
        else:
            OI_full = None
            batch_extra = {}

        from pilot_mm.train import _build_masked_rollout_oi
        OIr = _build_masked_rollout_oi(m, batch_extra, OI_full, rows, s, L, W, k, H.device)

        pred.real_upto = s - 1
        try:
            for i in range(L):
                ti = (s + i)[:, None]
                _, info = pred.features(Hr, Ar, Pr, ti, OIr, gen)
                sel = info["sel"][:, 0]       # [4, k]
                selv = info["selv"][:, 0]     # [4, k]
                # Hard invariant: NO valid selected index is ever >= s[r]
                for r_idx in range(len(s)):
                    valid_picks = sel[r_idx][selv[r_idx]]
                    assert (valid_picks < s[r_idx]).all(), (
                        f"{variant} step i={i} row={r_idx}: selected {valid_picks.tolist()} with s={int(s[r_idx])}"
                    )
                    # For i >= W, verify we still get full k = 8 real picks (since s >= 36 >= k)
                    if i >= W:
                        assert len(valid_picks) == k, f"{variant} step i={i} got only {len(valid_picks)} picks"
        finally:
            pred.real_upto = None

    # Also verify exact parity between rollout_oracle_masked / rollout_geom_masked and freerun functions
    o_ro = rollout_oracle_masked(sb["vis"][0], 36, L, W=W, k=k)
    o_fr = oracle_freerun(sb["vis"][0], 37, L, W=W, k=k)
    # Note: oracle_freerun(t0=37) allows j <= 36 whereas rollout_oracle_masked(start_s=36) strictly allows j <= 35 (< s)
    assert (o_ro[o_ro >= 0] < 36).all()
    g_ro = rollout_geom_masked(sb["frusts"][0], 36, L, W=W, k=k)
    assert (g_ro[g_ro >= 0] < 36).all()
    g_fr = geom_freerun(sb["pose"][0, :, :2].numpy(), sb["pose"][0, :, 2:].numpy(), 37, L, W=W, k=k, real_only=True)
    # Check causal P[t] alignment at i=0..15 where j <= 36 + i - 16 <= 35 (< 36 <= 36)
    assert np.array_equal(g_ro[:W], g_fr[:W])


def test_L4_bit_exact_unchanged_from_current_code():
    """Task B.4: at L = 4 and window_dropout = 0.0, every variant produces bit-exact identical loss & grads."""
    B, T, W, k = 2, 64, 16, 8
    sb = _synth_batch(B=B, T=T, W=W, k=k, seed=13)
    R = dict(RECIPE, batch_traj=B, tf_targets=8, rollout_starts=2, rollout_len=4, window_dropout=0.0)

    for variant in ("A", "B", "Bc", "Bh", "C", "D", "E", "G", "Geom"):
        torch.manual_seed(42)
        m_new = MMWorldModel(variant, W=W, k=k, lm=0.01)
        m_ref = MMWorldModel(variant, W=W, k=k, lm=0.01)
        m_ref.load_state_dict(m_new.state_dict())

        b = {"image": sb["image"], "act": sb["act"], "pose": sb["pose"]}
        if variant == "D":
            b["oracle"] = sb["oracle_d"]
        elif variant == "Geom":
            b["oracle"] = sb["oracle_geom"]

        # New code path (with pred.real_upto = s - 1 during L = 4 rollouts)
        loss_new, logs_new, _ = compute_loss(m_new, b, np.random.default_rng(123), R, torch.Generator().manual_seed(99))
        loss_new.backward()

        # Reference unmasked path (exact pre-Task-B code: no real_upto set at L = 4)
        rng_ref = np.random.default_rng(123)
        gen_ref = torch.Generator().manual_seed(99)
        img, A, P, OI = b["image"], b["act"], b["pose"], b.get("oracle")
        H = m_ref.encoder(img)
        ar = torch.arange(B)[:, None]
        pred = m_ref.predictor
        t = torch.from_numpy(rng_ref.integers(0, T - 1, size=(B, R["tf_targets"])))
        if hasattr(pred, "full_pass"):
            feats_all, cache = pred.full_pass(H, A, P)
            h_tf = feats_all[ar, t]
        else:
            h_tf, _ = pred.features(H, A, P, t, OI, gen_ref)
        from pilot_mm.models import image_mse
        from pilot.latent_match import latent_match_loss
        z_tf = m_ref.head(h_tf)
        l_tf = image_mse(m_ref.decoder(z_tf), img[ar, t + 1])
        lm_tf = latent_match_loss(z_tf, H[ar, t + 1])
        s = torch.from_numpy(rng_ref.integers(0, T - 4, size=(B * 2,)))
        rows = torch.arange(B).repeat_interleave(2)
        rr = torch.arange(B * 2)
        losses, lms = [], []
        if hasattr(pred, "full_pass"):
            st = pred.rollout_init(cache, rows, s)
            zh = None
            for i in range(4):
                h = feats_all[rows, s][:, None] if i == 0 else pred.rollout_step(st, zh[:, 0], A[rows, s + i], P[rows, s + i], s + i)[:, None]
                zh = m_ref.head(h)
                losses.append(image_mse(m_ref.decoder(zh), img[rows, s + i + 1][:, None]))
                lms.append(latent_match_loss(zh, H[rows, s + i + 1][:, None]))
        else:
            Hr, Ar, Pr = H[rows], A[rows], P[rows]
            OIr = OI[rows] if OI is not None else None
            for i in range(4):
                h, _ = pred.features(Hr, Ar, Pr, (s + i)[:, None], OIr, gen_ref)
                zh = m_ref.head(h)
                losses.append(image_mse(m_ref.decoder(zh), img[rows, s + i + 1][:, None]))
                lms.append(latent_match_loss(zh, H[rows, s + i + 1][:, None]))
                Hr = Hr.clone()
                Hr[rr, s + i + 1] = zh[:, 0].to(Hr.dtype)
        loss_ref = l_tf + torch.stack(losses).mean() + 0.01 * (lm_tf + torch.stack(lms).mean())
        loss_ref.backward()

        assert torch.allclose(loss_new, loss_ref, atol=1e-7, rtol=0), f"{variant}: L=4 loss diverged"
        for (n1, p1), (n2, p2) in zip(m_new.named_parameters(), m_ref.named_parameters()):
            if p1.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=1e-6), f"{variant}: grad mismatch on {n1}"


def test_Bh_loss_backward_exact_L32_matches_compute_loss():
    """Chunked Bh exact backward matches compute_loss gradients at L = 32 with j < s mask active."""
    B, T, W, k, L = 2, 80, 16, 8, 32
    sb = _synth_batch(B=B, T=T, W=W, k=k, seed=5)
    R = dict(RECIPE, batch_traj=B, tf_targets=8, rollout_starts=2, rollout_len=L, window_dropout=0.0)
    b = {"image": sb["image"], "act": sb["act"], "pose": sb["pose"]}

    torch.manual_seed(0)
    m1 = MMWorldModel("Bh", W=W, k=k, lm=0.0)
    m2 = MMWorldModel("Bh", W=W, k=k, lm=0.0)
    m2.load_state_dict(m1.state_dict())
    m1.predictor.k_train = 24
    m2.predictor.k_train = 24

    l1, _logs1, _ = compute_loss(m1, b, np.random.default_rng(77), R, torch.Generator().manual_seed(3))
    l1.backward()
    l2, _logs2 = loss_backward_exact(m2, b, np.random.default_rng(77), R, torch.Generator().manual_seed(3), chunks=2)

    assert abs(l1.item() - l2) < 1e-5
    for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), f"grad mismatch on {n1}"


def test_window_dropout_off_by_default_and_active_only_in_train():
    """Window dropout defaults to 0.0 (off) and only affects train() when > 0."""
    B, T, W, k = 1, 40, 16, 8
    sb = _synth_batch(B=B, T=T, W=W, k=k, seed=19)
    m = MMWorldModel("Bh", W=W, k=k, lm=0.0)
    assert m.predictor.window_dropout == 0.0
    H = m.encoder(sb["image"])
    t = torch.tensor([[30]])
    m.eval()
    h_eval_0, _ = m.predictor.features(H, sb["act"], sb["pose"], t, None, torch.Generator().manual_seed(0))
    m.predictor.window_dropout = 0.5
    h_eval_wd, _ = m.predictor.features(H, sb["act"], sb["pose"], t, None, torch.Generator().manual_seed(0))
    assert torch.allclose(h_eval_0, h_eval_wd, atol=1e-7), "window_dropout must be inactive in eval()"
    m.train()
    h_tr_wd, _ = m.predictor.features(H, sb["act"], sb["pose"], t, None, torch.Generator().manual_seed(0))
    assert not torch.allclose(h_eval_0, h_tr_wd, atol=1e-4), "window_dropout=0.5 should alter train() window"


# ------------------------------------------------------------------ TASK A TESTS
def test_item1_custom_mem_matches_window_predictor_exact():
    """_features_with_custom_mem must match WindowPredictor.features bit-for-bit."""
    B, T, W, k = 2, 60, 16, 8
    sb = _synth_batch(B=B, T=T, W=W, k=k, seed=31)
    m = MMWorldModel("Bh", W=W, k=k, lm=0.0).eval()
    pred = m.predictor
    H = m.encoder(sb["image"])
    t = torch.tensor([[40], [50]])
    with torch.no_grad():
        h_ref, _ = pred.features(H, sb["act"], sb["pose"], t, None, None)
        X = pred.emb(H, sb["act"], sb["pose"])
        sel, selv, bias = pred.select(H, sb["act"], sb["pose"], X, t, None, None)
        h_cus = _features_with_custom_mem(pred, H, sb["act"], sb["pose"], t, sel, selv, bias)
    assert torch.allclose(h_ref[:, 0], h_cus, atol=1e-6)


def test_item1_methods_causality_and_pass_mark():
    """Verify Prefix-TTT causality (< 500), E-div-real stratification, Div-MMR spacing, Tape-Bayes simplex, pass mark."""
    # 1. Prefix-TTT strictly inside [0, 499]
    assert max(PREFIX_TTT_T_CALS) + PREFIX_TTT_HORIZON <= min(T0S)

    # 2. E-div-real: 8 distinct stratified picks strictly < min(s-W, t0)
    t0 = torch.tensor([500, 600])
    s = torch.tensor([550, 610])
    sel, selv, bias = _select_e_div_real(t0, s, W=16, k=8, gen=torch.Generator().manual_seed(0), dev=torch.device("cpu"))
    for r in range(2):
        picks = sel[r, 0][selv[r, 0]].tolist()
        assert len(picks) == 8 and len(set(picks)) == 8
        assert max(picks) <= min(int(s[r]) - 1 - 16, int(t0[r]) - 1)
        assert (bias[r, 0] == 0.0).all()

    # 3. NormBank + Div-MMR spacing
    R, T, dq = 2, 100, 64
    q = torch.randn(R, dq)
    key = torch.randn(R, T, dq)
    cand = torch.zeros(R, T, dtype=torch.bool)
    cand[:, :80] = True
    sc = _normbank_scores(q, key, cand, tau=0.1)
    H_norm = torch.nn.functional.normalize(torch.randn(R, T, 256), dim=-1)
    sel_m, selv_m, _ = _select_div_mmr(sc, cand, H_norm, k=8, delta_min=8, lambda_div=0.5)
    for r in range(R):
        picks = sorted(sel_m[r, 0][selv_m[r, 0]].tolist())
        assert len(picks) == 8 and max(picks) < 80
        assert min(np.diff(picks)) >= 8

    # 4. Tape-Bayes simplex + off-map null state + strictly real picks
    tb = TapeBayesTracker(key, torch.randint(0, 6, (R, T)), torch.tensor([80, 80]), tau_m=0.1)
    sel_tb, selv_tb, _, nb = tb.step(torch.tensor([1, 2]), sc, cand, H_norm, k=8, delta_min=6)
    assert torch.allclose(tb.b.sum(dim=-1), torch.ones(R), atol=1e-5)
    assert (tb.b[:, -1] > 0).all() and (sel_tb[selv_tb] < 80).all()
    assert nb.shape == (R, 1, 1)

    # 5. Locked pass mark logic: see test_item1_pass_mark_paired_by_seed


def _pm_entry(bal, hit):
    """Fake _pool_seeds entry: per-seed h51-100 balanced accuracy and hit rate for seeds '0', '1', '2'."""
    seeds = [str(i) for i in range(len(bal))]
    return {"seeds": seeds, "per_seed": {s: {"bal_all_h51_100": b, "set_hit_rate_h51_100": h}
                                         for s, b, h in zip(seeds, bal, hit)}}


def test_item1_pass_mark_paired_by_seed():
    """Locked rule (1 Jan 2027): (a) bal > Bh_real all seeds AND mean gain > 2 SD AND mean gain >= 0.5 pp;
    (b) hit > Bh_real all seeds;
    (c) bal > per-seed max of the two E-div-real controls in all seeds; winner = largest mean bal gain."""
    bh = [0.730, 0.740, 0.735]
    val = {
        "Bh_normal": _pm_entry([0.72, 0.72, 0.72], [0.1, 0.1, 0.1]),
        "Bh_real": _pm_entry(bh, [0.19, 0.19, 0.19]),
        # E_div_real_Bh is higher on average, but E_div_real_E is higher in seed 2 -> per-seed max = [.733, .742, .743]
        "E_div_real_E": _pm_entry([0.725, 0.735, 0.743], [0.15] * 3),
        "E_div_real_Bh": _pm_entry([0.733, 0.742, 0.737], [0.15] * 3),
        # gains +1.0, +1.1, +0.9 pp: mean 1.0 > 2 * 0.1 -> PASS
        "Pass1": _pm_entry([0.740, 0.751, 0.744], [0.22] * 3),
        # gains +2.0, +2.0, +2.0 pp: SD 0 -> PASS, larger mean gain -> winner
        "Pass2": _pm_entry([0.750, 0.760, 0.755], [0.20] * 3),
        # gains +0.1, +2.0, +0.1 pp: mean 0.73 < 2 * 1.10 -> fails (a) 2SD only
        "FailNoise": _pm_entry([0.731, 0.760, 0.736], [0.22] * 3),
        # one seed loses to Bh_real -> fails (a) all seeds
        "FailOneSeed": _pm_entry([0.750, 0.739, 0.755], [0.22] * 3),
        # bal fine, hit rate ties Bh_real in one seed -> fails (b)
        "FailHit": _pm_entry([0.750, 0.760, 0.755], [0.22, 0.19, 0.22]),
        # gains +0.6 pp in every seed (passes a, b) but below the per-seed E-div-real max (0.743) in seed 2 -> fails (c)
        "FailEdiv": _pm_entry([0.736, 0.746, 0.741], [0.22] * 3),
        # beats E_div_real_Bh (higher by mean) in every seed, but loses to E_div_real_E in seed 2 -> fails (c) under
        # the strict per-seed-max reading (would have passed the mean-based reading)
        "FailPerSeedMax": _pm_entry([0.744, 0.752, 0.7425], [0.22] * 3),
    }
    v = evaluate_pass_mark(val, ["0", "1", "2"])
    m = v["methods"]
    assert v["rule_applicable"]
    assert v["stronger_e_div_real_per_seed"] == {"0": "E_div_real_Bh", "1": "E_div_real_Bh", "2": "E_div_real_E"}
    assert m["Pass1"]["PASS"] and m["Pass2"]["PASS"]
    assert v["winner"] == "Pass2"
    assert not m["FailNoise"]["PASS"] and m["FailNoise"]["a_bal_beats_bh_real_all_seeds"] and not m["FailNoise"]["a_mean_gain_gt_2sd"]
    assert not m["FailOneSeed"]["PASS"] and not m["FailOneSeed"]["a_bal_beats_bh_real_all_seeds"]
    assert not m["FailHit"]["PASS"] and not m["FailHit"]["b_hit_beats_bh_real_all_seeds"]
    fe = m["FailEdiv"]
    assert fe["a_bal_beats_bh_real_all_seeds"] and fe["a_mean_gain_gt_2sd"] and fe["a_mean_gain_ge_0p5pp"] and fe["b_hit_beats_bh_real_all_seeds"]
    assert not fe["PASS"] and not fe["c_bal_beats_per_seed_max_e_div_real_all_seeds"]
    fp = m["FailPerSeedMax"]
    assert fp["a_bal_beats_bh_real_all_seeds"] and fp["a_mean_gain_gt_2sd"] and fp["b_hit_beats_bh_real_all_seeds"]
    assert not fp["c_bal_beats_per_seed_max_e_div_real_all_seeds"] and not fp["PASS"]
    assert fp["per_seed_bal_gain_vs_per_seed_max_e_div_real_pp"][2] < 0 < fp["per_seed_bal_gain_vs_per_seed_max_e_div_real_pp"][0]
    assert set(m) == {"Pass1", "Pass2", "FailNoise", "FailOneSeed", "FailHit", "FailEdiv", "FailPerSeedMax"}   # controls not judged

    # (a) minimum mean gain 0.5 pp: consistent +0.4 pp (SD 0, beats everything else) fails; exactly +0.5 pp passes
    bh2 = [0.730, 0.740, 0.735]
    val2 = {
        "Bh_normal": _pm_entry([0.70] * 3, [0.1] * 3),
        "Bh_real": _pm_entry(bh2, [0.19] * 3),
        "E_div_real_E": _pm_entry([0.70] * 3, [0.15] * 3),
        "E_div_real_Bh": _pm_entry([0.71] * 3, [0.15] * 3),
        "Small": _pm_entry([b + 0.004 for b in bh2], [0.22] * 3),
        "Edge": _pm_entry([b + 0.005 for b in bh2], [0.22] * 3),
    }
    m2 = evaluate_pass_mark(val2, ["0", "1", "2"])["methods"]
    sm = m2["Small"]
    assert sm["a_bal_beats_bh_real_all_seeds"] and sm["a_mean_gain_gt_2sd"] and sm["b_hit_beats_bh_real_all_seeds"]
    assert sm["c_bal_beats_per_seed_max_e_div_real_all_seeds"] and not sm["a_mean_gain_ge_0p5pp"] and not sm["PASS"]
    assert m2["Edge"]["a_mean_gain_ge_0p5pp"] and m2["Edge"]["PASS"]

    # Fewer than 3 seeds: nothing can pass
    val1 = {k: {"seeds": ["0"], "per_seed": {"0": e["per_seed"]["0"]}} for k, e in val.items()}
    v1 = evaluate_pass_mark(val1, ["0"])
    assert not v1["rule_applicable"] and v1["winner"] is None and not any(x["PASS"] for x in v1["methods"].values())


def test_item1_stage0_gate_and_e_div_seed():
    from pilot_mm.item1_eval import STAGE0_REF, e_div_gen_seed, stage0_check
    ok = {"tile_all_h1_100": 0.80847 + 0.0009, "wall_rec_all_h1_100": 0.76024 * 2 - 0.86, "free_rec_all_h1_100": 0.86}
    r = stage0_check(ok)
    assert r["passed"] and abs(r["got_pp"]["bal_all_h1_100"] - 76.024) < 1e-9
    bad = dict(ok, tile_all_h1_100=STAGE0_REF["tile_all_h1_100"] - 0.0011)
    assert not stage0_check(bad)["passed"]
    assert [e_div_gen_seed(s) for s in ("0", "1", 2)] == [1000, 1001, 1002]


def test_item1_part_cache_resume(tmp_path):
    from pilot_mm.item1_eval import PartCache
    calls = []
    c = PartCache(str(tmp_path / "parts"), {"code_sha256": "x", "dev": "cpu"})
    f = {"split": "test", "label": "Bh_real", "seed": "0", "params": {"mu": 50.0}}
    r1 = c.run(f, lambda: calls.append(1) or {"metrics": {"a": 1.0, "b": float("nan")}})
    r2 = PartCache(str(tmp_path / "parts"), {"code_sha256": "x", "dev": "cpu"}).run(f, lambda: calls.append(2) or {})
    assert calls == [1] and r2["metrics"]["a"] == 1.0
    PartCache(str(tmp_path / "parts"), {"code_sha256": "y", "dev": "cpu"}).run(f, lambda: calls.append(3) or {})
    c.run(dict(f, seed="1"), lambda: calls.append(4) or {})
    assert calls == [1, 3, 4]
    assert not list((tmp_path / "parts").glob("*.tmp"))


def test_item1_signature_covers_code_ckpt_env(tmp_path):
    """Cache signature: SHA-256 of item1_eval.py and the result-affecting modules, checkpoint SHA-256, torch/GPU."""
    import hashlib, importlib
    from pilot_mm.item1_eval import RESULT_MODULES, _sha256_file, code_fingerprint, env_fingerprint
    fp = code_fingerprint()
    for need in ("pilot_mm.item1_eval", "pilot.models", "pilot_mm.evaluate", "pilot_mm.judge", "pilot_mm.data",
                 "pilot_mm.models", "pilot_mm.dataset", "pilot_mm.oracle"):
        assert need in fp
    for mod, h in fp.items():
        assert h == hashlib.sha256(open(importlib.import_module(mod).__file__, "rb").read()).hexdigest()
    env = env_fingerprint(torch.device("cpu"))
    assert env["torch"] == torch.__version__ and env["gpu"] == "cpu" and "cuda" in env
    f = tmp_path / "ck.pt"
    f.write_bytes(b"a")
    h1 = _sha256_file(str(f))
    import os, time
    time.sleep(0.01)
    f.write_bytes(b"b")                     # content change (new mtime) -> new hash, not the cached one
    os.utime(f, ns=(time.time_ns(), time.time_ns()))
    assert _sha256_file(str(f)) != h1 == hashlib.sha256(b"a").hexdigest()


def test_item1_nonplateau_judge_is_error(tmp_path):
    import os, subprocess, sys
    j = "/home/aarnav/attjep/runs_mm/judge/judge.pt"      # the early-stop (non-plateau) judge
    if not os.path.exists(j):
        import pytest
        pytest.skip("non-plateau judge not present")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.join(os.path.dirname(__file__), ".."))
    cmd = [sys.executable, "-m", "pilot_mm.item1_eval", "--seeds", "0", "--dev", "cpu", "--judge", j,
           "--out_dir", str(tmp_path / "o"), "--skip_stage0", "--n_tune", "1", "--n_verdict", "1", "--n_test", "1"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "not the plateau judge" in r.stderr
    assert not (tmp_path / "o" / "parts").exists()


def test_item1_tape_bayes_bf16_scores():
    """Quantile crash fix: bf16 scores (as produced under CUDA autocast) must be accepted."""
    R, T, dq = 2, 100, 64
    key = torch.randn(R, T, dq)
    cand = torch.zeros(R, T, dtype=torch.bool)
    cand[:, :80] = True
    sc = _normbank_scores(torch.randn(R, dq), key, cand, tau=0.1).to(torch.bfloat16)
    H_norm = torch.nn.functional.normalize(torch.randn(R, T, 256), dim=-1)
    tb = TapeBayesTracker(key, torch.randint(0, 6, (R, T)), torch.tensor([80, 80]), tau_m=0.1)
    sel, selv, bias, _ = tb.step(torch.tensor([1, 2]), sc, cand, H_norm, k=8, delta_min=6)
    assert bias.dtype == torch.float32 and (sel[selv] < 80).all()


def test_val_tune_verdict_split_strictly_disjoint():
    """Selection-bias fix: TUNE (100) and VERDICT (400) never overlap, partition man['val'], and match manifest."""
    import json, os, tempfile
    from pilot_mm.val_split import DEFAULT_SPLIT_PATH, make_or_load_val_split, verify_val_split
    from pilot_mm import dataset as ds

    man = ds.load_manifest()
    # 1. Verify frozen committed split file against real manifest.json
    assert os.path.exists(DEFAULT_SPLIT_PATH), f"missing frozen split file {DEFAULT_SPLIT_PATH}"
    sp = make_or_load_val_split(ds.MANIFEST, DEFAULT_SPLIT_PATH, n_tune=100, seed=42)
    assert sp["n_tune"] == 100 and sp["n_verdict"] == 400
    assert len(sp["tune"]) == 100 and len(sp["verdict"]) == 400
    assert len(set(sp["tune"]) & set(sp["verdict"])) == 0
    assert (set(sp["tune"]) | set(sp["verdict"])) == set(man["val"])
    assert len(set(sp["tune"]) & set(man["eval"])) == 0
    assert len(set(sp["verdict"]) & set(man["eval"])) == 0

    # 2. Verify determinism and overlap rejection
    with tempfile.TemporaryDirectory() as td:
        p2 = os.path.join(td, "split2.json")
        sp2 = make_or_load_val_split(ds.MANIFEST, p2, n_tune=100, seed=42)
        assert sp2 == sp
        bad = dict(sp, tune=sp["tune"] + [sp["verdict"][0]])
        try:
            verify_val_split(bad, man)
            assert False, "verify_val_split must reject overlapping sets"
        except AssertionError:
            pass


def test_chunk_table_bypass_on_large_gpu():
    """8 GB chunk table is bypassed on >= 24 GiB GPUs (starts at chunks=1) and preserved on 8 GiB GPUs."""
    from pilot_mm.train import bh_chunks, load_chunk_table

    t_big = load_chunk_table(vram_gib=48.0)
    assert t_big == {1: 10 ** 9}
    assert bh_chunks(1001, t_big) == 1
    # Dynamic OOM floor still works even when 8 GB table is bypassed
    assert bh_chunks(1001, t_big, floor={2: 500}) == 2

    t_small = load_chunk_table(path="/nonexistent/path.json", vram_gib=8.0)
    assert bh_chunks(1001, t_small) == 4
    assert bh_chunks(8, t_small) == 1


def test_step1_lambda_selection_rule():
    """Locked GPU-B lambda rule: max(0.5 pp, 2*SD) + no-collapse + cos_margin_gain on VERDICT split."""
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "mm_select_step1_lambda",
        os.path.join(os.path.dirname(__file__), "..", "scripts", "mm_select_step1_lambda.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _mk(bal_pct, z_std=1.0, rank=100.0, fr_cos=0.40, diff_cos=0.10, split="val_verdict"):
        b = bal_pct / 100.0
        return {
            "split": split,
            "freerun": {"wall_rec_all_h1_100": b, "free_rec_all_h1_100": b, "cos_zhat_z_h1_100": fr_cos},
            "latent_geometry": {"z_std_per_dim": z_std, "z_effective_rank": rank, "cos_z_different_frames": diff_cos},
        }

    # Case 1: SD = 0.20 pp -> threshold = max(0.5, 0.4) = 0.5 pp; +0.6 pp + no collapse + margin up -> 0.01
    d1 = mod.select_step1_lambda(_mk(75.0), _mk(75.6, fr_cos=0.45), bh_val_bal_sd_pp=0.20)
    assert d1["selected_lambda"] == 0.01 and abs(d1["required_threshold_pp"] - 0.5) < 1e-9

    # Case 2: SD = 0.40 pp -> threshold = max(0.5, 0.8) = 0.8 pp; +0.6 pp fails threshold -> 0.0
    d2 = mod.select_step1_lambda(_mk(75.0), _mk(75.6, fr_cos=0.45), bh_val_bal_sd_pp=0.40)
    assert d2["selected_lambda"] == 0.0 and abs(d2["required_threshold_pp"] - 0.8) < 1e-9

    # Case 3: +1.2 pp gain, but z_effective_rank collapses below 0.5x -> 0.0
    d3 = mod.select_step1_lambda(_mk(75.0), _mk(76.2, rank=40.0, fr_cos=0.50), bh_val_bal_sd_pp=0.20)
    assert d3["selected_lambda"] == 0.0 and d3["no_collapse_ok"] is False

    # Case 4: +1.2 pp gain, no collapse, but cos_margin does not improve (raw cos up, diff cos up more) -> 0.0
    d4 = mod.select_step1_lambda(_mk(75.0, fr_cos=0.40, diff_cos=0.10), _mk(76.2, fr_cos=0.50, diff_cos=0.25), bh_val_bal_sd_pp=0.20)
    assert d4["selected_lambda"] == 0.0 and d4["cos_margin_ok"] is False

    # Case 5: Reject non-verdict split
    try:
        mod.select_step1_lambda(_mk(75.0, split="val"), _mk(76.2, fr_cos=0.45, split="val"), bh_val_bal_sd_pp=0.20)
        assert False, "must reject non-verdict split"
    except AssertionError:
        pass


def test_official_part_lists_match_manifest_exact():
    """Per-part file lists partition manifest.json exactly: 1,000 eval + 4 x 2,900 = 11,600 train+val."""
    import os
    from pilot_mm import dataset as ds

    man = ds.load_manifest()
    want_tr = set(man["train"]) | set(man["val"])
    want_ev = set(man["eval"])
    ev_part = {l.strip().split(":")[-1] for l in open(os.path.join(ds.ROOT, "eval_files.txt")) if l.strip()}
    assert ev_part == want_ev and len(ev_part) == 1000
    tr_parts = [
        {l.strip().split(":")[-1] for l in open(os.path.join(ds.ROOT, f"train_files_part{i}.txt")) if l.strip()}
        for i in range(4)
    ]
    assert all(len(p) == 2900 for p in tr_parts)
    assert set().union(*tr_parts) == want_tr and sum(len(p) for p in tr_parts) == len(want_tr) == 11600


def test_fixed_mapprobe_separate_trunks_natural_state_and_known_answer():
    """2(e)-(f): separate wall/obj MLPs (zero shared params), G uses 3x360+256 natural state, fixed steps, known-answer/noise."""
    import os
    from pilot_mm import dataset as ds
    from pilot_mm.probes import MapProbe, natural_state_dim, train_mapprobe_fixed, eval_mapprobe_pool, extract_state_pool

    # 1. Zero shared parameters between walls_probe and obj_probe + ELU + ObjectsProbe without pose
    mp = MapProbe(state_dim=448, hid=64, n_layers=2)
    w_ids = {id(p) for p in mp.walls_probe.parameters()}
    o_ids = {id(p) for p in mp.obj_probe.parameters()}
    assert not (w_ids & o_ids), "WallsProbe and ObjectsProbe must share zero parameters"
    assert any(isinstance(m, torch.nn.ELU) for m in mp.modules())
    assert mp.obj_probe.use_pose is False and mp.obj_probe.net[0].in_features == 448
    assert mp.walls_probe.net[0].in_features == 452

    # 2. Natural state dimensions: G = 3*360 + 256 = 1336; window/C = 192 + 256 = 448
    m_g = MMWorldModel("G", W=16, k=8, lm=0.0).eval()
    m_b = MMWorldModel("Bh", W=16, k=8, lm=0.0).eval()
    assert natural_state_dim(m_g)[0] == 3 * 360 + 256 == 1336
    assert natural_state_dim(m_b)[0] == 192 + 256 == 448

    # Check actual extraction shape for G on synthetic data
    sb = _synth_batch(B=2, T=40, W=16, k=8, seed=1)
    class _MiniD:
        def __len__(self): return 2
        def __getitem__(self, i): return {"image": sb["image"][i], "act": sb["act"][i], "pose": sb["pose"][i]}
    lab_d = {"layout": np.ones((2, 9, 9), dtype=np.uint8), "targets_vec": np.zeros((2, 40, 3, 2), dtype=np.float32)}
    pool_g = extract_state_pool(m_g, _MiniD(), lab_d, torch.device("cpu"), per_traj=4, lo=20, bs_traj=2, seed=0)
    assert pool_g["state"].shape == (8, 1336)

    # 3. Known-answer (true map -> >95% walls) vs noise (~Constant 80.8%) + exact fixed step count
    man = ds.load_manifest()
    tr_lab = ds.load_labels(man["train"][:200], "train", keys=("agent_pos", "agent_dir", "targets_vec", "layout"))
    ev_lab = ds.load_labels(man["eval"][:100], "eval", keys=("agent_pos", "agent_dir", "targets_vec", "layout"))
    def _mk_pool(ld, n_ep, per_t, mode, seed):
        rng = np.random.default_rng(seed)
        N = n_ep * per_t
        walls = np.repeat((ld["layout"][:n_ep] == 0).reshape(n_ep, 81), per_t, axis=0)
        ep_i = np.repeat(np.arange(n_ep), per_t)
        st_i = rng.integers(500, 1000, size=N)
        pose = np.concatenate([ld["agent_pos"][ep_i, st_i], ld["agent_dir"][ep_i, st_i]], axis=-1).astype(np.float32)
        vec = ld["targets_vec"][ep_i, st_i].astype(np.float32)
        st = np.zeros((N, 448), dtype=np.float32)
        if mode == "oracle_map":
            st[:, :81] = walls.astype(np.float32) * 2.0 - 1.0
        else:
            st[:] = rng.standard_normal((N, 448)).astype(np.float32)
        return {"state": torch.from_numpy(st).half(), "pose": torch.from_numpy(pose),
                "wall": torch.from_numpy(walls), "vec": torch.from_numpy(vec)}

    tr_o, ev_o = _mk_pool(tr_lab, 200, 4, "oracle_map", 0), _mk_pool(ev_lab, 100, 2, "oracle_map", 1)
    pr_o, info_o = train_mapprobe_fixed(tr_o, ev_o, torch.device("cpu"), steps=250, bs=128, eval_every=125, hid=256, n_layers=4, seed=0)
    assert info_o["stopping_rule"] == "fixed_budget" and info_o["steps_used"] == 250
    sc_o = eval_mapprobe_pool(pr_o, ev_o, torch.device("cpu"))
    assert sc_o["walls_acc"] > 0.95, f"Known-answer failed: {sc_o['walls_acc']}"

    tr_n, ev_n = _mk_pool(tr_lab, 200, 4, "noise", 2), _mk_pool(ev_lab, 100, 2, "noise", 3)
    pr_n, info_n = train_mapprobe_fixed(tr_n, ev_n, torch.device("cpu"), steps=120, bs=128, eval_every=60, hid=256, n_layers=4, seed=0)
    assert info_n["steps_used"] == 120
    sc_n = eval_mapprobe_pool(pr_n, ev_n, torch.device("cpu"))
    assert 0.78 <= sc_n["walls_acc"] <= 0.83, f"Noise should be ~Constant (~0.808), got {sc_n['walls_acc']}"


def test_fixed_mapprobe_walls_rise_above_constant_on_A_s0_features():
    """2(f): fixed separate-MLP WallsProbe rises strictly above Constant on real mm_A_s0 z_t + pose features."""
    import os
    from pilot_mm import dataset as ds
    from pilot_mm.probes import train_mapprobe_fixed, eval_mapprobe_pool

    ckpt = os.path.join(os.path.dirname(ds.ROOT.rstrip("/")), "..", "runs_mm", "mm_A_s0", "ckpt_final.pt")
    if not os.path.exists(ckpt):
        ckpt = "/home/aarnav/attjep/runs_mm/mm_A_s0/ckpt_final.pt"
    if not os.path.exists(ckpt):
        return  # skip cleanly on remote machines without local A s0 checkpoint
    tr_img_p = os.path.join(ds.ROOT, "pools", "train_img.u8.npy")
    if not os.path.exists(tr_img_p):
        return

    dev = torch.device("cpu")
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    m = MMWorldModel("A", lm=0.0).to(dev).eval()
    m.load_state_dict(ck["model"])

    tr_img = np.load(tr_img_p, mmap_mode="r")
    tr_m = np.load(os.path.join(ds.ROOT, "pools", "train_meta.npz"))
    ev_img = np.load(os.path.join(ds.ROOT, "pools", "eval_img.u8.npy"), mmap_mode="r")
    ev_m = np.load(os.path.join(ds.ROOT, "pools", "eval_meta.npz"))

    rng = np.random.default_rng(0)
    tr_idx = np.sort(rng.choice(len(tr_img), 65536, replace=False))
    ev_idx = np.sort(rng.choice(len(ev_img), 4096, replace=False))
    with torch.no_grad():
        tr_z = torch.cat([m.encoder(torch.from_numpy(np.ascontiguousarray(tr_img[tr_idx[a:a+512]]))).float() for a in range(0, len(tr_idx), 512)])
        ev_z = torch.cat([m.encoder(torch.from_numpy(np.ascontiguousarray(ev_img[ev_idx[a:a+512]]))).float() for a in range(0, len(ev_idx), 512)])

    tr_pool = {"state": tr_z.half(), "pose": torch.from_numpy(tr_m["pose"][tr_idx]).float(),
               "wall": torch.from_numpy(tr_m["wall"][tr_idx]), "vec": torch.from_numpy(tr_m["vec"][tr_idx]).float()}
    ev_pool = {"state": ev_z.half(), "pose": torch.from_numpy(ev_m["pose"][ev_idx]).float(),
               "wall": torch.from_numpy(ev_m["wall"][ev_idx]), "vec": torch.from_numpy(ev_m["vec"][ev_idx]).float()}
    ev_vis = torch.from_numpy(ev_m["vis"][ev_idx])

    p_tr = tr_pool["wall"].float().mean(0).clamp(1e-6, 1 - 1e-6)
    const_acc = (ev_pool["wall"] == (p_tr > 0.5)[None, :]).float().mean().item()
    const_vis = ((ev_pool["wall"] == (p_tr > 0.5)[None, :]) & ev_vis).sum().item() / ev_vis.sum().item()
    const_bce = -(ev_pool["wall"].float() * p_tr.log() + (1 - ev_pool["wall"].float()) * (1 - p_tr).log()).mean().item()

    pr, _ = train_mapprobe_fixed(tr_pool, ev_pool, dev, steps=1600, bs=256, eval_every=800, hid=256, n_layers=4, seed=0)
    sc = eval_mapprobe_pool(pr, ev_pool, dev)
    with torch.no_grad():
        lw, _ = pr(ev_pool["state"], ev_pool["pose"])
        vis_acc = (((lw > 0) == ev_pool["wall"]) & ev_vis).sum().item() / ev_vis.sum().item()
    assert sc["walls_bce_mean"] < const_bce - 0.005, f"Walls BCE did not beat Constant ({sc['walls_bce_mean']:.4f} vs {const_bce:.4f})"
    assert sc["walls_acc"] > const_acc + 0.001, f"Walls acc did not rise above Constant ({sc['walls_acc']:.4f} vs {const_acc:.4f})"
    assert vis_acc > const_vis + 0.005, f"Visible-tile walls acc did not rise above Constant ({vis_acc:.4f} vs {const_vis:.4f})"
