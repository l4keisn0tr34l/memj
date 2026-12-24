"""Shape, future-leakage, window-strictness, retrieval-mask and gradient tests for every model."""
import numpy as np
import pytest
import torch

from pilot import evaluate as ev
from pilot.models import DZ, WorldModel
from pilot.train import RECIPE, compute_loss

DEV = "cuda"
W, K = 16, 8
T = 64
N = 3
ALL = [(a, v) for a in ("dec", "jepa", "jedi") for v in "ABCDEFG"] + [("dec", "Bc"), ("dec", "Bs")]   # Bc = B-content, Bs = B-nopose-supervised


def make_data(seed=0, n=N, T=T):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, 7, (n, T, 7, 7), generator=g, dtype=torch.uint8)
    act = torch.randint(0, 4, (n, T), generator=g, dtype=torch.uint8)
    pose = torch.stack([torch.randint(0, 19, (n, T), generator=g), torch.randint(0, 19, (n, T), generator=g),
                        torch.randint(0, 4, (n, T), generator=g)], -1).to(torch.uint8)
    oi = torch.full((n, T, K), -1, dtype=torch.long)
    for s in range(T):
        jmax = s - 1 - W
        if jmax >= 0:
            m = min(K, jmax + 1)
            for b in range(n):
                oi[b, s, :m] = torch.randperm(jmax + 1, generator=g)[:m]
    cat = torch.randint(0, 3, (n, T, 49), generator=g, dtype=torch.uint8)   # in-window / memory / novel at random
    return {"obs": obs.to(DEV), "act": act.to(DEV), "pose": pose.to(DEV), "oracle_idx": oi.to(DEV), "cat": cat.to(DEV)}


def model_for(arch, variant, seed=0):
    torch.manual_seed(seed)
    m = WorldModel(arch, variant, W=W, k=K).to(DEV)
    m.eval()
    return m


def feats(m, H, A, P, OI, t, gen_seed=5):
    gen = torch.Generator(device=DEV).manual_seed(gen_seed)
    h, info = m.predictor.features(H, A, P, t, OI, gen)
    return h, info


@pytest.mark.parametrize("arch,variant", ALL)
def test_shapes(arch, variant):
    m = model_for(arch, variant)
    d = make_data()
    with torch.no_grad():
        H = m.encoder(d["obs"])
        assert H.shape == (N, T, DZ)
        t = torch.tensor([[0, 5, 17, 40, T - 2]] * N, device=DEV)
        h, info = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
        assert h.shape[:2] == (N, 5) and torch.isfinite(h).all()
        if arch == "jedi":
            z = m.ddim_sample(h.float(), torch.randn(N, 5, DZ, device=DEV), n_sample_steps=50)
        else:
            z, _, _ = m.predict(H, d["act"], d["pose"], t, d["oracle_idx"])
        assert z.shape == (N, 5, DZ) and torch.isfinite(z).all()
        if arch == "dec":
            assert m.decoder(z).shape == (N, 5, 7, 7, 7)
        if info:
            assert info["sel"].shape == (N, 5, K)


@pytest.mark.parametrize("arch,variant", ALL)
def test_no_future_leakage_teacher_forced(arch, variant):
    """Output at step t must not change when anything at steps > t is perturbed."""
    m = model_for(arch, variant)
    d = make_data()
    d2 = make_data(seed=99)
    with torch.no_grad():
        H = m.encoder(d["obs"])
        H2 = m.encoder(d2["obs"])
        for tv in [3, 16, 17, 25, 40, T - 2]:
            t = torch.full((N, 1), tv, device=DEV)
            Hp, Ap, Pp, OIp = H.clone(), d["act"].clone(), d["pose"].clone(), d["oracle_idx"].clone()
            Hp[:, tv + 1:] = H2[:, tv + 1:]
            Ap[:, tv + 1:] = d2["act"][:, tv + 1:]
            Pp[:, tv + 1:] = d2["pose"][:, tv + 1:]
            OIp[:, tv + 2:] = d2["oracle_idx"][:, tv + 2:]   # oracle set for target tv+1 stays (it is the oracle's input)
            h1, i1 = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
            h2, i2 = feats(m, Hp, Ap, Pp, OIp, t)
            assert torch.allclose(h1, h2, atol=1e-5), f"future leakage at t={tv}"
            if i1:
                assert torch.equal(i1["sel"], i2["sel"])


@pytest.mark.parametrize("arch,variant", [(a, v) for a in ("dec",) for v in ["A", "B", "D", "E", "F", "Bc", "Bs"]])
def test_window_is_strict(arch, variant):
    """Window variants only see steps t-W+1..t through self-attention; older steps only via retrieval."""
    m = model_for(arch, variant)
    d = make_data()
    with torch.no_grad():
        H = m.encoder(d["obs"])
        tv = 40
        t = torch.full((N, 1), tv, device=DEV)
        Hp, Ap, Pp = H.clone(), d["act"].clone(), d["pose"].clone()
        Hp[:, :tv - W + 1] = torch.randn_like(Hp[:, :tv - W + 1])
        Ap[:, :tv - W + 1] = (Ap[:, :tv - W + 1] + 1) % 4
        h1, _ = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
        h2, _ = feats(m, Hp, Ap, Pp, d["oracle_idx"], t)
        if variant == "A":
            assert torch.allclose(h1, h2, atol=1e-5), "window model saw a step older than the window"
        else:
            assert not torch.allclose(h1, h2, atol=1e-5), "retrieval had no effect"
        # changing the step just inside the window must matter
        Hq = H.clone()
        Hq[:, tv - W + 1] = torch.randn_like(Hq[:, tv - W + 1])
        h3, _ = feats(m, Hq, d["act"], d["pose"], d["oracle_idx"], t)
        assert not torch.allclose(h1, h3, atol=1e-5)


@pytest.mark.parametrize("variant", ["B", "D", "E", "F", "Bc", "Bs"])
def test_retrieval_candidates_and_early_steps(variant):
    m = model_for("dec", variant)
    d = make_data()
    with torch.no_grad():
        H = m.encoder(d["obs"])
        t = torch.arange(0, T - 1, device=DEV)[None].expand(N, -1)
        h, info = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
        sel, selv = info["sel"], info["selv"]
        assert torch.isfinite(h).all()
        assert (sel[selv] >= 0).all()
        assert (sel[~selv] == -1).all()
        assert ((sel <= (t - W)[..., None]) | ~selv).all(), "retrieved step inside window/future"
        n_valid = selv.sum(-1)
        expected = (t - W + 1).clamp(min=0, max=K)
        assert torch.equal(n_valid, expected), "wrong number of valid items at early steps"
        for b in range(N):
            for ti in range(t.shape[1]):
                v = sel[b, ti][selv[b, ti]]
                assert len(set(v.tolist())) == len(v), "duplicate retrieved step"


@pytest.mark.parametrize("arch,variant", [("dec", "B"), ("jepa", "B"), ("jedi", "B"), ("dec", "Bc"), ("dec", "Bs")])
def test_learned_scorer_gets_gradient_and_encoder_trains(arch, variant):
    torch.manual_seed(0)
    m = WorldModel(arch, variant, W=W, k=K).to(DEV)
    m.train()
    d = make_data(n=4, T=T)
    R = dict(RECIPE, batch_episodes=4, tf_targets=8, rollout_starts=2)
    rng = np.random.default_rng(0)
    gen = torch.Generator(device=DEV).manual_seed(0)
    # make sure targets with valid candidates are drawn: use late-episode data
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = compute_loss(m, d, rng, R, gen)
    loss.backward()
    for name in ["qnet", "knet"]:
        g = sum(p.grad.abs().sum().item() for p in getattr(m.predictor, name).parameters() if p.grad is not None)
        assert g > 0, f"learned scorer {name} receives no gradient"
    ge = sum(p.grad.abs().sum().item() for p in m.encoder.parameters() if p.grad is not None)
    assert ge > 0 and all(p.requires_grad for p in m.encoder.parameters()), "encoder frozen or no gradient"
    if arch != "dec":
        assert all(not p.requires_grad for p in m.target_encoder.parameters())


@pytest.mark.parametrize("arch,variant", [(a, v) for a in ("dec", "jepa", "jedi") for v in "ABCDEFG"] + [("dec", "Bc"), ("dec", "Bs")])
def test_free_running_ignores_test_segment_observations(arch, variant, monkeypatch):
    """Whole free-running evaluation: perturbing observations after the prefix must not change predictions."""
    prefix = 30
    monkeypatch.setattr(ev, "PREFIX", prefix)
    m = model_for(arch, variant)
    d = make_data(T=50)
    d2 = make_data(seed=7, T=50)
    test = dict(d)
    test["oracle_ncover"] = torch.zeros(N, 50, dtype=torch.uint8, device=DEV)
    test["cat"] = torch.randint(0, 3, (N, 50, 49), device=DEV).to(torch.uint8)
    test["mem_real"] = torch.zeros(N, 50, 49, dtype=torch.bool, device=DEV)
    captured = []
    orig = ev.readout_logits

    def spy(model, probe, z):
        captured.append(z.detach().clone())
        return orig(model, probe, z)

    monkeypatch.setattr(ev, "readout_logits", spy)
    probe = None if arch == "dec" else torch.nn.Identity()
    if probe is not None:
        from pilot.models import Decoder
        probe = Decoder().to(DEV)
    S = 2 if arch == "jedi" else 1
    ev.run_mode(m, probe, test, "free_running", seed=0, chunk=N, S=S)
    first = captured[:]
    captured.clear()
    test2 = dict(test)
    obs = test["obs"].clone()
    obs[:, prefix:] = d2["obs"][:, prefix:]
    test2["obs"] = obs
    ev.run_mode(m, probe, test2, "free_running", seed=0, chunk=N, S=S)
    assert len(first) == len(captured)
    for a, b in zip(first, captured):
        assert torch.allclose(a, b, atol=1e-5), "free-running evaluation used a test-segment observation"
    # sanity: perturbing a prefix observation does change predictions
    captured.clear()
    obs3 = test["obs"].clone()
    obs3[:, prefix - 1] = d2["obs"][:, prefix - 1]
    test3 = dict(test, obs=obs3)
    ev.run_mode(m, probe, test3, "free_running", seed=0, chunk=N, S=S)
    assert not torch.allclose(first[0], captured[0], atol=1e-5)


@pytest.mark.parametrize("arch,variant", [("dec", "C"), ("dec", "G"), ("jedi", "C"), ("jepa", "G")])
def test_incremental_rollout_matches_recompute(arch, variant):
    """C/G training rollouts use cached real history; must equal recomputing from the mixed history.
    Run in full fp32 (TF32 off) so the comparison checks logic, not rounding."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    m = model_for(arch, variant)
    d = make_data(n=4)
    with torch.no_grad():
        H = m.encoder(d["obs"]).float()
        rows = torch.tensor([0, 0, 1, 2, 3], device=DEV)
        s = torch.tensor([20, 35, 0, 50, 59], device=DEV)
        feats_all, cache = m.predictor.full_pass(H, d["act"], d["pose"])
        ref0, _ = m.predictor.features(H, d["act"], d["pose"], torch.arange(T - 1, device=DEV)[None].expand(4, -1))
        assert torch.allclose(feats_all[:, :T - 1], ref0, atol=1e-4)
        state = m.predictor.rollout_init(cache, rows, s)
        Hr = H[rows].clone()
        g = torch.Generator(device=DEV).manual_seed(3)
        for i in range(1, 4):
            z = torch.randn(len(rows), DZ, device=DEV, generator=g)
            Hr[torch.arange(len(rows), device=DEV), s + i] = z
            inc = m.predictor.rollout_step(state, z, d["act"][rows, s + i], d["pose"][rows, s + i], s + i)
            ref, _ = m.predictor.features(Hr, d["act"][rows], d["pose"][rows], (s + i)[:, None])
            assert torch.allclose(inc, ref[:, 0], atol=1e-4), f"incremental != recompute at step {i}"
    torch.backends.cudnn.allow_tf32 = True


def test_bcontent_selection_ignores_pose():
    """B-content: which steps are retrieved must not depend on pose (pose still reaches the predictor)."""
    m = model_for("dec", "Bc")
    d = make_data()
    d2 = make_data(seed=11)
    with torch.no_grad():
        H = m.encoder(d["obs"])
        t = torch.arange(W + 2, T - 1, device=DEV)[None].expand(N, -1)
        h1, i1 = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
        h2, i2 = feats(m, H, d["act"], d2["pose"], d["oracle_idx"], t)
        assert torch.equal(i1["sel"], i2["sel"]), "B-content selection depends on pose"
        assert not torch.allclose(h1, h2, atol=1e-5), "pose no longer reaches the predictor"
    mb = model_for("dec", "B")
    with torch.no_grad():
        Hb = mb.encoder(d["obs"])
        _, j1 = feats(mb, Hb, d["act"], d["pose"], d["oracle_idx"], t)
        _, j2 = feats(mb, Hb, d["act"], d2["pose"], d["oracle_idx"], t)
        assert not torch.equal(j1["sel"], j2["sel"]), "sanity: B's selection should depend on pose"


def test_freal_candidates_are_real_only(monkeypatch):
    """F-real: with real_upto set, no retrieved step is later than real_upto; teacher-forced F-real == F."""
    m = model_for("dec", "F")
    d = make_data()
    with torch.no_grad():
        H = m.encoder(d["obs"])
        t = torch.arange(W, T - 1, device=DEV)[None].expand(N, -1)
        m.predictor.real_upto = 30
        _, info = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
        m.predictor.real_upto = None
        assert ((info["sel"] <= 30) | ~info["selv"]).all()
    prefix = 30
    monkeypatch.setattr(ev, "PREFIX", prefix)
    test = dict(d)
    test["oracle_ncover"] = torch.zeros(N, T, dtype=torch.uint8, device=DEV)
    test["cat"] = torch.randint(0, 3, (N, T, 49), device=DEV).to(torch.uint8)
    test["mem_real"] = torch.zeros(N, T, 49, dtype=torch.bool, device=DEV)
    monkeypatch.setattr(ev, "REAL_ONLY_RETRIEVAL", False)
    a = ev.run_mode(m, None, test, "teacher_forced", seed=0, chunk=N, S=1)
    fa = ev.run_mode(m, None, test, "free_running", seed=0, chunk=N, S=1)
    monkeypatch.setattr(ev, "REAL_ONLY_RETRIEVAL", True)
    b = ev.run_mode(m, None, test, "teacher_forced", seed=0, chunk=N, S=1)
    fb = ev.run_mode(m, None, test, "free_running", seed=0, chunk=N, S=1)
    assert a["bins"] == b["bins"], "teacher-forced F-real must equal F"
    assert fb["retrieval"]["1-1"]["frac_real"] == 1.0
    checked = [k for k in fb["retrieval"] if "frac_real" in fb["retrieval"][k]]
    assert len(checked) >= 3
    assert all(fb["retrieval"][k]["frac_real"] == 1.0 for k in checked), "F-real retrieved a generated latent"
    assert any(fa["retrieval"][k]["frac_real"] < 1.0 for k in checked), "sanity: plain F does retrieve generated latents"
    assert m.predictor.real_upto is None


# ---------------------------------------------------------------- B-nopose-supervised (Bs) diagnostic
def test_bs_rank_gradient_reaches_only_scorer():
    """The ranking loss trains only qnet/knet: no gradient into the encoder, embeddings, memory projection or blocks."""
    torch.manual_seed(0)
    m = WorldModel("dec", "Bs", W=W, k=K).to(DEV)
    m.train()
    d = make_data(n=2)
    pr = m.predictor
    H = m.encoder(d["obs"])
    t = torch.arange(W + 2, T - 1, device=DEV)[None].expand(2, -1)
    pr.rank_info = {}
    pr.features(H, d["act"], d["pose"], t, d["oracle_idx"], torch.Generator(device=DEV).manual_seed(0))
    sc = pr.rank_info["scores"]
    pr.rank_info = None
    sc[torch.isfinite(sc)].pow(2).mean().backward()
    for name, p_ in m.named_parameters():
        g = 0.0 if p_.grad is None else p_.grad.abs().sum().item()
        if ".qnet." in name or ".knet." in name:
            continue
        assert g == 0.0, f"ranking loss leaks gradient into {name}"
    assert sum(p_.grad.abs().sum().item() for p_ in pr.qnet.parameters()) > 0
    assert sum(p_.grad.abs().sum().item() for p_ in pr.knet.parameters()) > 0


def test_bs_evaluation_never_uses_oracle_set():
    m = model_for("dec", "Bs")
    d = make_data()
    oi2 = torch.flip(d["oracle_idx"], [-1]).roll(3, 1)
    with torch.no_grad():
        H = m.encoder(d["obs"])
        t = torch.arange(W + 2, T - 1, device=DEV)[None].expand(N, -1)
        h1, i1 = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
        h2, i2 = feats(m, H, d["act"], d["pose"], oi2, t)
    assert torch.equal(i1["sel"], i2["sel"]) and torch.equal(h1, h2)


def test_bs_loss_runs_and_is_logged():
    torch.manual_seed(0)
    m = WorldModel("dec", "Bs", W=W, k=K).to(DEV)
    m.train()
    d = make_data(n=4)
    R = dict(RECIPE, batch_episodes=4, tf_targets=8, rollout_starts=2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, logs = compute_loss(m, d, np.random.default_rng(0), R, torch.Generator(device=DEV).manual_seed(0))
    assert "loss_rank" in logs and np.isfinite(logs["loss_rank"]) and logs["loss_rank"] > 0
    assert m.predictor.rank_info is None


def test_cover_weights_match_brute_force():
    from pilot.conventions import CAT_MEM
    from pilot.evaluate import inside_map, world_views
    from pilot.train import cover_weights
    d = make_data(n=2)
    s_t = torch.tensor([[W + 5, T - 1], [W + 20, W + 2]], device=DEV)
    w = cover_weights(d, s_t, W).cpu()
    V = world_views(d["pose"]).cpu()
    ins = inside_map(V)
    cat = d["cat"].cpu()
    for b in range(2):
        for m_ in range(2):
            s = int(s_t[b, m_])
            mem = {int(V[b, s, c]) for c in range(49) if cat[b, s, c] == CAT_MEM and ins[b, s, c]}
            for j in range(T):
                exp = 0.0 if (j > s - 1 - W or not mem) else len(mem & set(V[b, j].tolist())) / len(mem)
                assert abs(float(w[b, m_, j]) - exp) < 1e-6, (b, m_, j)


@pytest.mark.parametrize("design", [("cur", "mem", True), ("cur", "mem", False), ("win", "mem", True), ("cur", "nbr", True)])
def test_bs_designs_run_and_ignore_pose_in_selection(design):
    torch.manual_seed(0)
    m = WorldModel("dec", "Bs", W=W, k=K).to(DEV)
    m.predictor.set_content_design(*design)
    m.to(DEV).eval()
    d, d2 = make_data(), make_data(seed=11)
    with torch.no_grad():
        H = m.encoder(d["obs"])
        t = torch.arange(W + 2, T - 1, device=DEV)[None].expand(N, -1)
        _, i1 = feats(m, H, d["act"], d["pose"], d["oracle_idx"], t)
        _, i2 = feats(m, H, d["act"], d2["pose"], d["oracle_idx"], t)
    assert torch.equal(i1["sel"], i2["sel"]), "Bs selection depends on pose"
