"""CPU unit tests for Memory Maze balanced-accuracy metrics, retrieval diagnostics, baselines, and probes."""
from __future__ import annotations

import numpy as np
import torch

from pilot_mm.models import MMWorldModel, DZ, DM
from pilot_mm.judge import Judge
from pilot_mm.evaluate import freerun_eval, onestep_eval
from pilot_mm.test_eval import combine
from pilot_mm.baselines import MMAutoencoder
from pilot_mm.probes import (ZProbe, MapProbe, zprobe_loss, map_probe_loss, map_probe_scores,
                             train_zprobe, eval_zprobe_freerun, train_and_eval_mapprobe)
from pilot_mm.geom import geom_indices, geom_freerun


class _DummyTrajData:
    def __init__(self, n=2, T=60, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.items = []
        for i in range(n):
            self.items.append({
                "image": torch.randint(0, 256, (T, 64, 64, 3), dtype=torch.uint8, generator=g),
                "act": torch.randint(0, 6, (T,), dtype=torch.long, generator=g),
                "pose": torch.rand((T, 4), dtype=torch.float32, generator=g),
                "oracle": torch.full((T, 8), -1, dtype=torch.long),
                "i": i,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _dummy_lab(n=2, T=60, seed=0):
    rng = np.random.default_rng(seed)
    layout = (rng.random((n, 9, 9)) > 0.3).astype(np.uint8)
    vis_bool = rng.random((n, T, 81)) > 0.7
    vis_packed = np.packbits(vis_bool, axis=-1)
    tpos = rng.uniform(0, 9, size=(n, T, 3, 2)).astype(np.float32)
    tvec = rng.uniform(-4, 4, size=(n, T, 3, 2)).astype(np.float32)
    return {"vis": vis_packed, "layout": layout, "targets_pos": tpos, "targets_vec": tvec}


def test_freerun_and_onestep_balanced_and_retrieval_metrics():
    dev = torch.device("cpu")
    data = _DummyTrajData(n=2, T=60, seed=1)
    lab = _dummy_lab(n=2, T=60, seed=1)
    judge = Judge().eval()

    # Retrieval variant B: should emit balanced confusion rates AND retrieval diagnostics
    m_b = MMWorldModel("B", W=8, k=4, lm=0.0).eval()
    fr_b = freerun_eval(m_b, judge, data, lab, [0, 1], dev, t0s=(30,), horizon=10, bs_traj=2)
    os_b = onestep_eval(m_b, judge, data, lab, [0, 1], dev, lo=30, bs_traj=2, chunk=16)

    for key in ("wall_rec_all_h1_100", "free_rec_all_h1_100", "wall_prec_all_h1_100",
                "retr_frac_real_h1_100", "retr_useful_rate_h1_100",
                "retr_joint_cov_h1_100", "retr_joint_cov_real_h1_100"):
        assert key in fr_b and (key + "_n") in fr_b, f"missing {key}"
        assert 0.0 <= fr_b[key] <= 1.0 or np.isnan(fr_b[key])

    assert "retr_joint_cov_mem" in os_b and "retr_useful_rate_mem" in os_b
    assert "wall_rec_all_zhat" in os_b and "free_rec_all_zhat" in os_b

    # Real-only mode: frac_real must be 1.0 and joint_cov_real == joint_cov
    fr_b_real = freerun_eval(m_b, judge, data, lab, [0, 1], dev, t0s=(30,), horizon=10, bs_traj=2, real_only=True)
    assert fr_b_real["retr_frac_real_h1_100"] == 1.0
    assert abs(fr_b_real["retr_joint_cov_h1_100"] - fr_b_real["retr_joint_cov_real_h1_100"]) < 1e-6

    # Non-retrieval variant A: balanced metrics present, retr_* absent
    m_a = MMWorldModel("A", W=8, k=4, lm=0.0).eval()
    fr_a = freerun_eval(m_a, judge, data, lab, [0, 1], dev, t0s=(30,), horizon=10, bs_traj=2)
    assert "wall_rec_all_h1_100" in fr_a and "free_rec_all_h1_100" in fr_a
    assert "retr_frac_real_h1_100" not in fr_a


def test_combine_pools_balanced_accuracy_exactly():
    dev = torch.device("cpu")
    data = _DummyTrajData(n=2, T=60, seed=2)
    lab = _dummy_lab(n=2, T=60, seed=2)
    judge = Judge().eval()
    m = MMWorldModel("B", W=8, k=4, lm=0.0).eval()

    p0 = freerun_eval(m, judge, data, lab, [0], dev, t0s=(30,), horizon=10, bs_traj=1)
    p1 = freerun_eval(m, judge, data, lab, [1], dev, t0s=(30,), horizon=10, bs_traj=1)
    pooled = combine({"seen": p0, "unseen": p1})
    direct = freerun_eval(m, judge, data, lab, [0, 1], dev, t0s=(30,), horizon=10, bs_traj=2)

    for k in ("tile_all_h1_100", "wall_rec_all_h1_100", "free_rec_all_h1_100",
              "wall_prec_all_h1_100", "retr_frac_real_h1_100", "retr_joint_cov_h1_100"):
        assert abs(pooled[k] - direct[k]) < 1e-5, f"{k}: pooled {pooled[k]} != direct {direct[k]}"


def test_autoencoder_and_probes_shapes_and_grads():
    ae = MMAutoencoder()
    img = torch.randint(0, 256, (4, 64, 64, 3), dtype=torch.uint8)
    rec, z = ae(img)
    assert rec.shape == (4, 64, 64, 3) and z.shape == (4, DZ)
    rec.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ae.encoder.parameters())

    zp = ZProbe()
    pose = torch.rand(4, 4)
    wall = torch.randint(0, 2, (4, 81)).bool()
    vis = torch.ones(4, 81, dtype=torch.bool)
    obj = torch.ones(4, 3, dtype=torch.bool)
    vec = torch.randn(4, 3, 2)
    loss_z, _ = zprobe_loss(zp, z.detach(), pose, wall, vis, obj, vec)
    loss_z.backward()
    assert all(p.grad is not None for p in zp.parameters())

    mp = MapProbe()
    state = torch.randn(4, DZ + DM)
    loss_m, _ = map_probe_loss(mp, state, pose, wall, vec)
    loss_m.backward()
    assert all(p.grad is not None for p in mp.parameters())
    sc = map_probe_scores(mp, state, pose, wall, vec)
    assert 0.0 <= sc["walls_acc"] <= 1.0 and sc["objects_mse"] >= 0.0


def test_zprobe_and_mapprobe_end_to_end_cpu():
    dev = torch.device("cpu")
    data = _DummyTrajData(n=2, T=40, seed=7)
    lab = _dummy_lab(n=2, T=40, seed=7)
    # Verify ELU activation in MapProbe (arXiv:2210.13383 Table hparams_probe)
    mp = MapProbe()
    assert any(isinstance(m, torch.nn.ELU) for m in mp.modules())
    assert mp.obj_probe.use_pose is False
    # Build tiny in-memory frame pool matching load_pool format
    timg = np.random.default_rng(7).integers(0, 256, size=(16, 64, 64, 3), dtype=np.uint8)
    tmeta = {
        "pose": torch.rand(16, 4),
        "wall": torch.randint(0, 2, (16, 81)).bool(),
        "vis": torch.ones(16, 81, dtype=torch.bool),
        "obj": torch.ones(16, 3, dtype=torch.bool),
        "vec": torch.randn(16, 3, 2),
    }
    for var in ("B", "D", "Geom"):
        m = MMWorldModel(var, W=8, k=4, lm=0.0).eval()
        zp = train_zprobe(m, timg, tmeta, dev, steps=2, bs=4, seed=0)
        fr = eval_zprobe_freerun(m, zp, data, lab, [0, 1], dev, t0s=(20,), horizon=5, bs_traj=2)
        assert "tile_all_h1_100" in fr and "wall_rec_all_h1_100" in fr and "tile_all_realz_h1_100" in fr
        _, scores, info = train_and_eval_mapprobe(
            m, data, lab, data, lab, data, lab, dev,
            max_steps=4, bs=4, per_traj=6, eval_every=2, eval_lo=20,
            eval_groups={"seen": [0], "unseen": [1]}, seed=0,
        )
        assert info["steps_used"] == 4
        for g in ("all", "seen", "unseen"):
            assert 0.0 <= scores[g]["walls_acc"] <= 1.0 and scores[g]["objects_mse"] >= 0.0


def test_geom_picker_causal_and_no_maze_layout():
    rng = np.random.default_rng(11)
    T = 50
    pos = rng.uniform(1.0, 8.0, size=(T, 2)).astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi, size=(T,))
    direction = np.stack([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)

    idx1 = geom_indices(pos, direction, W=8, k=4)
    # Strictly causal: changing pose at step s = 35 must NOT alter row 35 (which predicts frame 35 from P[34])
    pos2 = pos.copy()
    dir2 = direction.copy()
    pos2[35:] = rng.uniform(1.0, 8.0, size=(T - 35, 2)).astype(np.float32)
    dir2[35:] = -dir2[35:]
    idx2 = geom_indices(pos2, dir2, W=8, k=4)
    assert np.array_equal(idx1[:36], idx2[:36]), "Geom leaked future pose P[t+1]!"
    # Candidate bound j <= s - 1 - W
    for s in range(T):
        valid = idx1[s][idx1[s] >= 0]
        if len(valid):
            assert (valid <= s - 1 - 8).all()

    # Real-only vs normal free-run: real-only picks strictly < t0; normal can pick >= t0 after horizon > W
    fr_norm = geom_freerun(pos, direction, t0=20, horizon=25, W=8, k=4, real_only=False)
    fr_real = geom_freerun(pos, direction, t0=20, horizon=25, W=8, k=4, real_only=True)
    assert (fr_real[fr_real >= 0] < 20).all()
    assert (fr_norm[fr_norm >= 0] >= 20).any()

    # End-to-end freerun_eval for Geom (normal + real_only)
    dev = torch.device("cpu")
    data = _DummyTrajData(n=2, T=50, seed=12)
    for it in data.items:
        it["pose"] = torch.from_numpy(np.concatenate([pos, direction], axis=-1))
    lab = _dummy_lab(n=2, T=50, seed=12)
    judge = Judge().eval()
    m = MMWorldModel("Geom", W=8, k=4, lm=0.0).eval()
    r_real = freerun_eval(m, judge, data, lab, [0, 1], dev, t0s=(20,), horizon=20, bs_traj=2, real_only=True)
    r_norm = freerun_eval(m, judge, data, lab, [0, 1], dev, t0s=(20,), horizon=20, bs_traj=2, real_only=False)
    assert r_real["retr_frac_real_h1_100"] == 1.0
    assert r_norm["retr_frac_real_h1_100"] < 1.0


def test_val_eval_latent_geometry_and_lam001_decision():
    from pilot_mm.val_eval import latent_geometry
    from scripts.mm_lam001_table import evaluate_val_decision

    dev = torch.device("cpu")
    data = _DummyTrajData(n=2, T=50, seed=21)
    lab = _dummy_lab(n=2, T=50, seed=21)
    judge = Judge().eval()
    m = MMWorldModel("Bc", W=8, k=4, lm=0.01).eval()

    g = latent_geometry(m, data, dev, n_traj=2, n_pairs=128)
    assert g["z_std_per_dim"] > 0.0 and g["z_effective_rank"] > 1.0
    assert -1.0 <= g["cos_z_different_frames"] <= 1.0
    assert g["n_frames"] == 100

    # Construct synthetic validation results using real freerun_eval output keys
    fr0 = freerun_eval(m, judge, data, lab, [0, 1], dev, t0s=(20,), horizon=10, bs_traj=2)
    fr0 = dict(fr0, cos_zhat_z_h1_100=0.25, imgmse_h1_100=0.0160)
    fr1 = dict(fr0)
    fr1["tile_all_h1_100"] = fr0["tile_all_h1_100"] + 0.015          # +1.5 pp (>= 1.0 pp)
    fr1["wall_rec_all_h1_100"] = fr0["wall_rec_all_h1_100"] + 0.020
    fr1["free_rec_all_h1_100"] = fr0["free_rec_all_h1_100"] + 0.010  # bal +1.5 pp (>= 1.0 pp)
    fr1["cos_zhat_z_h1_100"] = 0.45                                  # positive cos_margin gain
    fr1["imgmse_h1_100"] = 0.0220                                    # +37.5% FR MSE: must NOT veto!

    os0 = {"imgmse_zhat": 0.00200}
    os1 = {"imgmse_zhat": 0.00208}                                   # +4.0% (<= 5% one-step MSE check)

    val0 = {v: {"freerun": fr0, "onestep": os0, "latent_geometry": g} for v in ("A", "B", "Bc")}
    val1 = {
        "A": {"freerun": dict(fr0, tile_all_h1_100=fr0["tile_all_h1_100"] - 0.005), "onestep": os1, "latent_geometry": g},
        "B": {"freerun": fr1, "onestep": os1, "latent_geometry": g},
        "Bc": {"freerun": dict(fr0, tile_all_h1_100=fr0["tile_all_h1_100"] - 0.003), "onestep": os1, "latent_geometry": g},
    }
    rk0 = {
        v: {
            "freerun_d_best_pre_t0": {"overall_h1_100": {"pct_top8": 0.10, "median": 100.0}},
            "teacher_forced_d_best_pre_t0": {"overall_h1_100": {"pct_top8": 0.25, "median": 35.0}},
            "freerun_tied_max_cov_pre_t0": {"overall_h1_100": {"pct_top8": 0.20, "median": 50.0}},
        }
        for v in ("B", "Bc")
    }
    rk1 = {
        v: {
            "freerun_d_best_pre_t0": {"overall_h1_100": {"pct_top8": 0.18, "median": 55.0}},
            "teacher_forced_d_best_pre_t0": {"overall_h1_100": {"pct_top8": 0.25, "median": 35.0}},
            "freerun_tied_max_cov_pre_t0": {"overall_h1_100": {"pct_top8": 0.34, "median": 24.0}},
        }
        for v in ("B", "Bc")
    }
    dec_yes = evaluate_val_decision(val0, val1, rk0, rk1)
    assert dec_yes["lam001_beats_lam0_on_val"] is True and dec_yes["val_winner_lambda"] == 0.01

    # Sub-1.0 pp gain (+0.6 pp) must NOT trigger a win
    fr_small = dict(fr1, tile_all_h1_100=fr0["tile_all_h1_100"] + 0.006)
    dec_small = evaluate_val_decision(val0, dict(val1, B={"freerun": fr_small, "onestep": os1, "latent_geometry": g}), rk0, rk1)
    assert dec_small["lam001_beats_lam0_on_val"] is False

    # Picker regression > 0.5 pp on Bc (-0.7 pp) must veto even if B gained +1.5 pp
    fr_bcreg = dict(fr0, tile_all_h1_100=fr0["tile_all_h1_100"] - 0.007)
    dec_bcreg = evaluate_val_decision(val0, dict(val1, Bc={"freerun": fr_bcreg, "onestep": os1, "latent_geometry": g}), rk0, rk1)
    assert dec_bcreg["no_picker_regression_0p5pp_ok"] is False and dec_bcreg["lam001_beats_lam0_on_val"] is False

    # 5% one-step MSE check failure (+6% one-step MSE) must veto
    os_bad = {"imgmse_zhat": 0.00212}
    dec_mse = evaluate_val_decision(val0, dict(val1, B={"freerun": fr1, "onestep": os_bad, "latent_geometry": g}), rk0, rk1)
    assert dec_mse["onestep_mse_5pct_ok"] is False and dec_mse["lam001_beats_lam0_on_val"] is False

    # Missing one-step MSE must FAIL (not silently pass)
    dec_miss_mse = evaluate_val_decision(val0, dict(val1, B={"freerun": fr1, "latent_geometry": g}), rk0, rk1)
    assert dec_miss_mse["onestep_mse_5pct_ok"] is False and dec_miss_mse["lam001_beats_lam0_on_val"] is False

    # A + B + Bh (without Bc) must satisfy all_required_present and pass cleanly
    val0_bh = {"A": val0["A"], "B": val0["B"], "Bh": val0["Bc"]}
    val1_bh = {"A": val1["A"], "B": val1["B"], "Bh": val1["B"]}
    rk0_bh = {"B": rk0["B"], "Bh": rk0["Bc"]}
    rk1_bh = {"B": rk1["B"], "Bh": rk1["Bc"]}
    dec_bh = evaluate_val_decision(val0_bh, val1_bh, rk0_bh, rk1_bh)
    assert dec_bh["all_required_present"] is True and dec_bh["lam001_beats_lam0_on_val"] is True

    # Negative cos_margin gain (anisotropy inflation eating raw FR cos) must veto
    g_aniso = dict(g, cos_z_different_frames=g["cos_z_different_frames"] + 0.30)
    dec_cm = evaluate_val_decision(val0, dict(val1, B={"freerun": fr1, "onestep": os1, "latent_geometry": g_aniso}), rk0, rk1)
    assert dec_cm["picker_gains"]["B"]["cos_margin_up"] is False and dec_cm["lam001_beats_lam0_on_val"] is False

    # Collapse rejection: z_effective_rank drops below 50% of lam=0
    g_bad = dict(g, z_effective_rank=g["z_effective_rank"] * 0.4)
    val1_bad = dict(val1, Bc={"freerun": fr0, "onestep": os1, "latent_geometry": g_bad})
    dec_no = evaluate_val_decision(val0, val1_bad, rk0, rk1)
    assert dec_no["collapse_ok"] is False and dec_no["lam001_beats_lam0_on_val"] is False

    # A regression > 1 pp rejection
    val1_reg = dict(val1, A={"freerun": dict(fr0, tile_all_h1_100=fr0["tile_all_h1_100"] - 0.015), "onestep": os1, "latent_geometry": g})
    dec_reg = evaluate_val_decision(val0, val1_reg, rk0, rk1)
    assert dec_reg["a_non_regression_ok"] is False and dec_reg["lam001_beats_lam0_on_val"] is False


def test_random_chance_topk_and_E_scorer_matching():
    from scripts.mm_picker_probs import random_chance_topk, scorer_logits_all

    # Single item m=1 reduces exactly to min(k, N) / N
    assert abs(random_chance_topk(500, 1, 8) - 8.0 / 500.0) < 1e-12
    assert random_chance_topk(6, 1, 8) == 1.0
    # Pigeonhole: N=10, m=4, k=8 -> 1.0
    assert random_chance_topk(10, 4, 8) == 1.0
    # Exact 2-tie check: N=10, m=2, k=3 -> 1 - (8/10)*(7/9)*(6/8) = 1 - 7/15 = 8/15
    assert abs(random_chance_topk(10, 2, 3) - 8.0 / 15.0) < 1e-12

    # Variant E random scorer_logits_all matches exact top-k chosen by pred.features(..., gen)
    dev = torch.device("cpu")
    m_e = MMWorldModel("E", W=8, k=4, lm=0.0).eval()
    H = torch.randn(3, 30, DZ)
    A = torch.randint(0, 6, (3, 30))
    P = torch.rand(3, 30, 4)
    t_idx = torch.tensor([[20], [22], [25]])
    gen = torch.Generator(device=dev).manual_seed(99)
    sc = scorer_logits_all(m_e.predictor, H, A, P, t_idx, gen=gen)
    _, info = m_e.predictor.features(H, A, P, t_idx, None, gen)
    for r in range(3):
        jmax = int(t_idx[r, 0]) - 8
        top4_diag = set(torch.topk(sc[r, :jmax + 1], 4).indices.tolist())
        top4_feat = set(info["sel"][r, 0].tolist())
        assert top4_diag == top4_feat


