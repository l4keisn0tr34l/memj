"""CPU tests for the --rollout_starts / --rollout_len flags of pilot_mm/train.py (branch icwm-l32).

Run from the worktree root (GPU hidden, low priority):
  CUDA_VISIBLE_DEVICES="" nice -n 19 /home/aarnav/attjep/.venv/bin/python -m scripts.l32_tests OUT.json SCRATCH_DIR

1. Default flags are bit-identical to e8fd2b0: the R and run name that main() builds from default argv equal the old
   ones, and on one fixed batch and rng the loss and every gradient are torch.equal (A; Bh soft and hard; Bh's
   4-chunk exact path). The old train.py is loaded from the git blob e8fd2b0:pilot_mm/train.py.
2. --rollout_starts 2 --rollout_len 32: start range, rollouts per trajectory, decoded frames per step, and the first
   rollout step whose 16-frame window holds only predicted frames (measured by comparing window frames with the
   real encodings).
3. Bh at L32: loss_backward_exact with 2 (and 4) chunks vs 1 chunk and vs compute_loss().backward(), in the soft,
   narrowing and hard phases (k_train set by hand; model in train mode; kept-candidate count asserted).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import threading
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import pilot
import pilot_mm
from pilot_mm import dataset as ds
from pilot_mm import train as new
from pilot_mm.models import MMWorldModel

HERE = os.getcwd()
assert pilot_mm.__file__.startswith("/home/aarnav/attjep-l32/") and pilot.__file__.startswith("/home/aarnav/attjep-l32/"), \
    (pilot_mm.__file__, pilot.__file__)
OUT, SCRATCH = sys.argv[1], sys.argv[2]
torch.set_num_threads(4)
RSS_CAP_GIB = 7.0   # die before a WSL out-of-memory kill could hit the running item1 job


def _rss_guard():
    while True:
        rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
        if rss > RSS_CAP_GIB:
            print(f"RSS {rss:.1f} GiB > {RSS_CAP_GIB} GiB cap: exiting", flush=True)
            os._exit(3)
        time.sleep(0.5)


threading.Thread(target=_rss_guard, daemon=True).start()
RES = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__, "threads": torch.get_num_threads()}


def save():
    json.dump(RES, open(OUT, "w"), indent=1)


# ---------------------------------------------------------------- old code (e8fd2b0), same package
diff = subprocess.check_output(["git", "diff", "--stat", "e8fd2b0", "--", "pilot", "pilot_mm"], text=True)
RES["git_diff_stat_vs_e8fd2b0"] = diff.strip()
assert diff.strip().splitlines()[0].strip().startswith("pilot_mm/train.py") and len(diff.strip().splitlines()) == 2, diff
old_path = os.path.join(SCRATCH, "train_e8fd2b0.py")
open(old_path, "w").write(subprocess.check_output(["git", "show", "e8fd2b0:pilot_mm/train.py"], text=True))
spec = importlib.util.spec_from_file_location("pilot_mm.train_e8fd2b0", old_path)
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)


class _Stop(Exception):
    pass


def main_R(mod, argv):
    """R and run name exactly as mod.main(argv) builds them (stops main at its first data access)."""
    orig = ds.load_manifest

    def stop(*a, **k):
        raise _Stop

    ds.load_manifest = stop
    tb = None
    try:
        mod.main(argv)
    except _Stop:
        tb = sys.exc_info()[2]
    finally:
        ds.load_manifest = orig
    assert tb is not None, "main did not reach load_manifest"
    while tb.tb_frame.f_code.co_name != "main":
        tb = tb.tb_next
    return dict(tb.tb_frame.f_locals["R"]), tb.tb_frame.f_locals["name"]


# ---------------------------------------------------------------- data and helpers
man = ds.load_manifest()
train_names = man["train"]
data = ds.TrajData(train_names[:64], "train")
idx8 = ds.batch_indices(0, 0, len(data), 8)


def batch(n, T=None):
    b = torch.utils.data.default_collate([data[i] for i in idx8[:n]])
    if T is not None:
        b = {k: (v[:, :T] if torch.is_tensor(v) and v.ndim >= 2 else v) for k, v in b.items()}
    return b


MODELS = {}


def model0(variant):
    if variant not in MODELS:
        torch.manual_seed(0)
        MODELS[variant] = MMWorldModel(variant, W=16, k=8, lm=0.0)
    m = copy.deepcopy(MODELS[variant])
    m.train()
    return m


def setk(m, variant, k_train):
    if variant == "Bh":
        m.predictor.k_train = k_train
        m.predictor.train_step = 0


def grads(m):
    return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


def run_compute(mod, variant, b, R, k_train=None):
    m = model0(variant)
    setk(m, variant, k_train)
    torch.manual_seed(123)
    loss, logs, _ = mod.compute_loss(m, b, np.random.default_rng([0, 0, 11]), R, torch.Generator().manual_seed(4242))
    loss.backward()
    return loss.detach().clone(), grads(m)


def run_exact(mod, variant, b, R, chunks, k_train=None, kept=None):
    m = model0(variant)
    setk(m, variant, k_train)
    if kept is not None:
        sel0 = m.predictor.select

        def sel(*a, **k):
            out = sel0(*a, **k)
            kept.add(int(out[0].shape[-1]))
            return out
        m.predictor.select = sel
    torch.manual_seed(123)
    lv, logs = mod.loss_backward_exact(m, b, np.random.default_rng([0, 0, 11]), R, torch.Generator().manual_seed(4242),
                                       chunks=chunks)
    return torch.tensor(lv, dtype=torch.float64), grads(m)


def equal(a, b):
    (la, ga), (lb, gb) = a, b
    assert set(ga) == set(gb)
    return bool(torch.equal(la, lb)) and all(torch.equal(ga[n], gb[n]) for n in ga), len(ga)


FLOOR = 1e-6   # tensors whose gradient is < 1e-6 of the total gradient norm are compared against that floor


def compare(a, b):
    """Per-tensor error ||g_a - g_b|| / max(||g_a||, FLOOR * ||g_total||). The floor matters for one tensor only:
    predictor.knet.2.bias, whose true gradient is exactly 0 (it adds q.b, the same for every candidate of a query,
    to the scores, and softmax / top-k are shift-invariant); its computed gradient is rounding noise (~3e-14 fp32,
    ~5e-23 fp64, total norm ~0.5), so a plain relative error there is noise over noise (~1)."""
    (la, ga), (lb, gb) = a, b
    assert set(ga) == set(gb)
    tot = float(torch.sqrt(sum((g.double() ** 2).sum() for g in ga.values())))
    rel = {n: float((ga[n] - gb[n]).norm()) / max(float(ga[n].norm()), FLOOR * tot) for n in ga}
    plain = {n: float((ga[n] - gb[n]).norm() / ga[n].norm().clamp(min=1e-30)) for n in ga}
    mx = max(rel, key=rel.get)
    excl = {n: v for n, v in plain.items() if n != "predictor.knet.2.bias"}
    mx2 = max(excl, key=excl.get)
    return {"loss_a": float(la), "loss_b": float(lb), "loss_rel_diff": abs(float(la) - float(lb)) / abs(float(la)),
            "grad_max_err": rel[mx], "grad_max_err_param": mx,
            "grad_max_plain_rel_err_excl_knet2_bias": excl[mx2], "grad_max_plain_rel_err_excl_param": mx2,
            "knet2_bias_grad_norm": float(ga["predictor.knet.2.bias"].norm()) if "predictor.knet.2.bias" in ga else None,
            "grad_total_norm": tot,
            "grad_max_abs_diff": max(float((ga[n] - gb[n]).abs().max()) for n in ga), "n_grads": len(ga)}


tmp = tempfile.mkdtemp(dir=SCRATCH)
base = ["--seed", "0", "--steps", "50000", "--lm", "0", "--out", tmp]

# ================================================================ test 1
t1 = RES["test1"] = {}
for v in ("A", "Bh"):
    R_new, name_new = main_R(new, ["--variant", v] + base)
    R_old, name_old = main_R(old, ["--variant", v] + base)
    assert R_new == R_old == old.RECIPE, (R_new, R_old)
    assert name_new == name_old == f"mm_{v}_s0", (name_new, name_old)
    t1[f"{v}_main_default_R_equals_e8fd2b0"] = True
    t1[f"{v}_run_name"] = name_new
R_def = main_R(new, ["--variant", "A"] + base)[0]
# Multi-threaded CPU conv backward is not bit-reproducible (the same code run twice at 4 threads differed by ~2e-7
# relative in encoder.conv.0.weight's gradient, loss equal); single-threaded it is, so the identity test uses 1 thread.
torch.set_num_threads(1)
t1["threads"] = 1
cases = [("A", None, None, "compute_loss"),                 # A: full 1,001-frame trajectories
         ("Bh", 300, 300, "compute_loss"),                  # Bh soft (all candidates kept), 300-frame slice
         ("Bh", 300, None, "compute_loss"),                 # Bh hard (k = 8)
         ("Bh", 300, 300, "exact4")]                        # Bh soft through the production 4-chunk exact path
for v, T, k, path in cases:
    b = batch(2, T)
    t0 = time.time()
    if path == "compute_loss":
        a, c = run_compute(old, v, b, old.RECIPE, k), run_compute(new, v, b, R_def, k)
    else:
        a, c = run_exact(old, v, b, old.RECIPE, 4, k), run_exact(new, v, b, R_def, 4, k)
    ok, n = equal(a, c)
    key = f"{v}_{path}_T{T or 1001}_k{k if k else 'hard'}"
    t1[key] = {"bit_identical": ok, "n_grad_tensors": n, "loss": float(a[0]), "sec": round(time.time() - t0, 1)}
    print("test1", key, t1[key], flush=True)
    assert ok, key
    save()

torch.set_num_threads(4)
# ================================================================ test 2
t2 = RES["test2"] = {}
l32 = ["--rollout_starts", "2", "--rollout_len", "32"]
for v in ("A", "Bh"):
    R32, name32 = main_R(new, ["--variant", v] + base + l32)
    assert name32 == f"mm_{v}_L32_s0", name32
    assert {k for k in R32 if R32[k] != new.RECIPE[k]} == {"rollout_starts", "rollout_len"}
    assert (R32["rollout_starts"], R32["rollout_len"]) == (2, 32)
    t2[f"{v}_run_name"] = name32
t2["recipe_L32"] = R32
# start range: the rollout-start draw is rng.integers(0, T - L) -> [0, T-32); check a large sample too
T = 1001
draws = np.random.default_rng(0).integers(0, T - 32, size=10 ** 6)
t2["start_draw_min_max_1e6"] = [int(draws.min()), int(draws.max())]
assert draws.min() == 0 and draws.max() == T - 33


def probe(v, nb, Tsl, k_train):
    m = model0(v)
    setk(m, v, k_train)
    b = batch(nb, Tsl)
    B, T = b["act"].shape
    nR, L = R32["rollout_starts"], R32["rollout_len"]
    rec = {"dec_frames": 0, "rollout_calls": [], "tf_calls": 0}
    enc = {}
    m.encoder.register_forward_hook(lambda mod, i, o: enc.__setitem__("H", o.detach()))
    m.decoder.register_forward_pre_hook(lambda mod, i: rec.__setitem__("dec_frames", rec["dec_frames"] + i[0].shape[0] * i[0].shape[1]))
    f0 = m.predictor.features
    rows = torch.arange(B).repeat_interleave(nR)

    def feats(H, A, P, t, *a, **k):
        if t.shape[1] == 1 and H.shape[0] == B * nR:          # rollout call
            Hreal = enc["H"][rows]
            ti = t[:, 0]
            idx = (ti[:, None] + torch.arange(-15, 1)).clamp(min=0)
            r = torch.arange(H.shape[0])[:, None]
            pred_mask = (H[r, idx] != Hreal[r, idx]).any(-1)          # [rows, 16] window frame was written by a rollout
            changed = (H != Hreal).any(-1)                            # [rows, T] all predicted frames in the history
            i = len(rec["rollout_calls"])
            if i == 0:
                rec["s"] = ti.clone()
            s = rec["s"]
            exp = torch.zeros_like(changed)
            for rI in range(H.shape[0]):
                exp[rI, s[rI] + 1:s[rI] + i + 1] = True
            rec["rollout_calls"].append({"i": i, "n_rows": int(H.shape[0]), "t_is_s_plus_i": bool((ti == s + i).all()),
                                         "pred_frames_are_s+1..s+i": bool(torch.equal(changed, exp)),
                                         "window_pred_min": int(pred_mask.sum(1).min()),
                                         "window_pred_max": int(pred_mask.sum(1).max()),
                                         "window_all_pred": bool(pred_mask.all())})
        else:
            rec["tf_calls"] += 1
        return f0(H, A, P, t, *a, **k)
    m.predictor.features = feats
    with torch.no_grad():
        new.compute_loss(m, b, np.random.default_rng([0, 0, 11]), R32, torch.Generator().manual_seed(4242))
    calls = rec["rollout_calls"]
    first_all = next(c["i"] for c in calls if c["window_all_pred"])
    s = rec["s"]
    out = {"B": B, "T": T, "starts": s.tolist(), "starts_in_range": bool(((s >= 0) & (s < T - 32)).all()),
           "rollout_calls": len(calls), "rows_per_call": calls[0]["n_rows"], "rollouts_per_traj": calls[0]["n_rows"] // B,
           "decoded_frames": rec["dec_frames"], "decoded_frames_per_traj": rec["dec_frames"] / B,
           "all_t_is_s_plus_i": all(c["t_is_s_plus_i"] for c in calls),
           "all_pred_frames_are_s+1..s+i": all(c["pred_frames_are_s+1..s+i"] for c in calls),
           "window_pred_count_by_step": [c["window_pred_min"] for c in calls],
           "first_step_window_all_predicted_i": first_all}
    assert out["starts_in_range"] and out["rollout_calls"] == 32 and out["rollouts_per_traj"] == 2
    assert out["decoded_frames_per_traj"] == 192 and out["all_t_is_s_plus_i"] and out["all_pred_frames_are_s+1..s+i"]
    assert all(c["window_pred_min"] == c["window_pred_max"] == min(c["i"], 16) for c in calls)
    assert first_all == 16 and not calls[15]["window_all_pred"]
    return out


t0 = time.time()
t2["A_B8_T1001"] = probe("A", 8, None, None)
t2["A_B8_T1001"]["sec"] = round(time.time() - t0, 1)
assert t2["A_B8_T1001"]["decoded_frames"] == 1536
print("test2 A", {k: v for k, v in t2["A_B8_T1001"].items() if k != "starts"}, flush=True)
save()
t0 = time.time()
t2["Bh_hard_B2_T300"] = probe("Bh", 2, 300, None)
t2["Bh_hard_B2_T300"]["sec"] = round(time.time() - t0, 1)
print("test2 Bh", {k: v for k, v in t2["Bh_hard_B2_T300"].items() if k != "starts"}, flush=True)
save()

# ================================================================ test 3
# fp32 (production dtype on CPU; 4 threads, so run-to-run noise is included), then fp64 (every .float() cast made
# float64 for this last section only), where the chunked and unchunked results should agree to rounding.
t3 = RES["test3"] = {"tolerance": {"float32": {"loss_rel": 1e-6, "grad_err": 1e-5}, "float64": {"loss_rel": 1e-12, "grad_err": 1e-10},
                                   "grad_err_definition": "||g_a - g_b|| / max(||g_a||, 1e-6 * ||g_total||) per tensor"}}
Tsl = 300
b32 = batch(2, Tsl)
for dt in ("float32", "float64"):
    if dt == "float64":
        import torch.nn.functional as F
        torch.Tensor.float = torch.Tensor.double
        new.image_mse = lambda pred, img: F.mse_loss(pred.double(), img.double() / 255.0)
        MODELS.clear()
        torch.manual_seed(0)
        MODELS["Bh"] = MMWorldModel("Bh", W=16, k=8, lm=0.0).double()
        b = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in b32.items()}
    else:
        b = b32
    tol = t3["tolerance"][dt]
    for phase, k_train in (("soft", Tsl), ("narrowing", 64), ("hard", None)):
        t0 = time.time()
        ref = run_compute(new, "Bh", b, R32, k_train)
        kept, res = {}, {}
        for ch in (1, 2, 4):
            kept[ch] = set()
            res[ch] = run_exact(new, "Bh", b, R32, ch, k_train, kept[ch])
        ph = {"k_train": k_train, "kept_candidates_seen": sorted(kept[1]),
              "exact2_vs_exact1": compare(res[1], res[2]), "exact4_vs_exact1": compare(res[1], res[4]),
              "exact1_vs_compute_loss": compare(ref, res[1]), "exact2_vs_compute_loss": compare(ref, res[2]),
              "exact4_vs_compute_loss": compare(ref, res[4]), "sec": round(time.time() - t0, 1)}
        exp_k = {"soft": Tsl, "narrowing": 64, "hard": 8}[phase]     # soft keeps all T columns (invalid ones masked)
        assert kept[1] == kept[2] == kept[4] == {exp_k}, (phase, kept)
        ph["passed"] = all(ph[k]["loss_rel_diff"] <= tol["loss_rel"] and ph[k]["grad_max_err"] <= tol["grad_err"]
                           for k in ph if k.startswith("exact"))
        t3[f"{dt}_{phase}"] = ph
        print("test3", dt, phase, "passed", ph["passed"], json.dumps({k: {kk: ph[k][kk] for kk in ("loss_rel_diff", "grad_max_err", "grad_max_abs_diff")} for k in ph if k.startswith("exact")}), flush=True)
        save()
RES["all_passed"] = all(v["passed"] for k, v in t3.items() if k != "tolerance")
RES["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()
print("ALL_PASSED", RES["all_passed"], flush=True)
