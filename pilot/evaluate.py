"""Free-running and teacher-forced evaluation, per-cell-category accuracy, retrieval diagnostics.

Free-running: the latent history holds encoded REAL observations for the prefix (steps 0..199) only.
From t = 199 on, the model predicts z_{t+1} with the true action a_t, the prediction is written to
history slot t+1, and is read out to score o_{t+1}. Observations of steps >= 200 are never encoded
(tested in tests/test_models.py::test_free_running_ignores_test_segment_observations).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .conventions import CAT_INWIN, CAT_MEM, CAT_NOVEL
from .env import P as PADDED, PAD, _VIEW_DC, _VIEW_DR
from .models import DZ

import os

PREFIX = int(os.environ.get("PILOT_PREFIX", 200))
# Evaluation-only options (defaults = the main study):
REAL_ONLY_RETRIEVAL = False   # F-real: in free-running, retrieval candidates are real prefix steps only
REAL_ENCODER = "online"       # diagnostic: encode real steps with "online" or "target" encoder (JEPA/JEDI)
# Main categories count only cells inside the 19x19 map: cells outside it are constant walls that are
# predictable from the pose input alone. "*_incl_outside" versions count every view cell.
CATS = ["in_window", "memory", "novel", "memory_prefix", "memory_testonly", "all",
        "in_window_incl_outside", "memory_incl_outside", "novel_incl_outside", "all_incl_outside"]
BINS = [(1, 1), (2, 10), (11, 25), (26, 50), (51, 100)]
EXACT = [1, 10, 25, 50, 100]


def cat_masks(cat, mem_real, inside):
    """cat [..., 49] uint8, mem_real/inside [..., 49] bool -> bool [..., 49, len(CATS)]"""
    mem = cat == CAT_MEM
    inw, nov, anyc = cat == CAT_INWIN, cat == CAT_NOVEL, cat != 255
    return torch.stack([inw & inside, mem & inside, nov & inside, mem & mem_real & inside, mem & ~mem_real & inside,
                        anyc & inside, inw, mem, nov, anyc], -1)


def inside_map(V):
    """V [...] padded flat ids -> bool, True for cells inside the 19x19 map."""
    r, c = V // PADDED, V % PADDED
    return (r >= PAD) & (r < PADDED - PAD) & (c >= PAD) & (c < PADDED - PAD)


def world_views(pose):
    """pose [N,T,3] (interior coords) -> padded-map flat ids of the view cells [N,T,49]."""
    dr = torch.as_tensor(_VIEW_DR, device=pose.device)
    dc = torch.as_tensor(_VIEW_DC, device=pose.device)
    r = pose[..., 0].long() + PAD
    c = pose[..., 1].long() + PAD
    d = pose[..., 2].long()
    return (r[..., None] + dr[d]) * PADDED + (c[..., None] + dc[d])


class Acc:
    def __init__(self, H, extra_shape=()):
        self.correct = np.zeros((*extra_shape, H, len(CATS)))
        self.count = np.zeros((H, len(CATS)))

    def add(self, h, correct, masks, extra_index=None):
        """correct [n,49] float (can be fractional), masks [n,49,6]"""
        c = (correct[..., None] * masks).sum((0, 1)).double().cpu().numpy()
        if extra_index is None:
            self.correct[h] += c
            self.count[h] += masks.sum((0, 1)).double().cpu().numpy()
        else:
            self.correct[extra_index][h] += c

    def add_count(self, h, masks):
        self.count[h] += masks.sum((0, 1)).double().cpu().numpy()


class RetrStats:
    """Retrieval diagnostics per horizon: real vs generated origin, precision vs oracle, usefulness."""

    def __init__(self, H):
        self.z = {k: np.zeros(H) for k in ["n_sel", "n_real", "n_sel_mem", "n_in_oracle", "n_useful", "n_steps_mem",
                                           "n_in_oracle_full", "n_cover", "n_cover_hit",
                                           "joint_cov_sum", "red_sum", "n_red"]}

    def add(self, h, sel, selv, s, rep, V, CAT, OI, ON, real_upto, INS, H=None):
        # sel/selv [rows,k]; target step s; rep maps rows -> episode index
        selc = sel.clamp(min=0)
        real = (sel <= real_upto) & selv
        ncov = ON[rep, s].long()                                    # [rows]
        cover = OI[rep, s]                                          # [rows,k]
        cover_valid = torch.arange(cover.shape[1], device=sel.device)[None] < ncov[:, None]
        in_or = ((sel[:, :, None] == cover[:, None, :]) & cover_valid[:, None, :]).any(-1) & selv
        full_valid = cover >= 0                                     # D's full set of k steps (cover + fill)
        in_full = ((sel[:, :, None] == cover[:, None, :]) & full_valid[:, None, :]).any(-1) & selv
        cover_hit = ((cover[:, :, None] == sel[:, None, :]) & selv[:, None, :]).any(-1) & cover_valid
        has_mem = ncov > 0
        memmask = (CAT[rep, s] == CAT_MEM) & INS[rep, s]            # in-map memory cells [rows,49]
        tgt = V[rep, s]                                             # [rows,49]
        sv = V[rep[:, None], selc]                                  # [rows,k,49]
        useful = ((sv[:, :, :, None] == tgt[:, None, None, :]) & memmask[:, None, None, :]).any(-1).any(-1) & selv
        z = self.z
        z["n_sel"][h] += selv.sum().item()
        z["n_real"][h] += real.sum().item()
        hm = has_mem[:, None]
        z["n_sel_mem"][h] += (selv & hm).sum().item()
        z["n_in_oracle"][h] += (in_or & hm).sum().item()
        z["n_useful"][h] += (useful & hm).sum().item()
        z["n_steps_mem"][h] += has_mem.sum().item()
        z["n_in_oracle_full"][h] += (in_full & hm).sum().item()
        z["n_cover"][h] += cover_valid.sum().item()
        z["n_cover_hit"][h] += cover_hit.sum().item()
        # joint coverage: share of the target's in-map memory cells shown by at least one of the picks
        shown = ((sv[:, :, :, None] == tgt[:, None, None, :]) & selv[:, :, None, None]).any(2).any(1)   # [rows,49]
        jc = (shown & memmask).sum(-1).float() / memmask.sum(-1).clamp(min=1).float()
        z["joint_cov_sum"][h] += jc[has_mem].sum().item()
        # redundancy: mean pairwise cosine similarity of the picked latents (as stored in the history at that time)
        if H is not None:
            lat = F.normalize(H[torch.arange(sel.shape[0], device=sel.device)[:, None], selc].float(), dim=-1)
            g = lat @ lat.transpose(1, 2)                                        # [rows,k,k]
            pm = selv[:, :, None] & selv[:, None, :] & ~torch.eye(sel.shape[1], dtype=torch.bool, device=sel.device)
            npair = pm.sum((1, 2))
            ok = has_mem & (npair > 0)
            red = (g * pm).sum((1, 2)) / npair.clamp(min=1)
            z["red_sum"][h] += red[ok].sum().item()
            z["n_red"][h] += ok.sum().item()

    def summary(self):
        z = self.z
        out = {}
        for lo, hi in BINS + [(1, 100)]:
            if lo > len(z["n_sel"]):
                continue
            sl = slice(lo - 1, hi)
            d = lambda a, b: float(z[a][sl].sum() / max(z[b][sl].sum(), 1))
            out[f"{lo}-{hi}"] = {"frac_real": d("n_real", "n_sel"),
                                 "precision_vs_oracle": d("n_in_oracle_full", "n_sel_mem"),       # share in D's set of k
                                 "precision_vs_oracle_cover": d("n_in_oracle", "n_sel_mem"),      # share in D's covering steps
                                 "recall_of_oracle_cover": d("n_cover_hit", "n_cover"),
                                 "useful_rate": d("n_useful", "n_sel_mem"),
                                 "joint_coverage": d("joint_cov_sum", "n_steps_mem"),   # mean over targets with memory cells
                                 "redundancy_cos": d("red_sum", "n_red")}
        out["raw"] = {k: v.tolist() for k, v in z.items()}
        return out


def summarise(correct, count):
    acc = correct / np.maximum(count, 1)
    out = {"per_step": {c: acc[:, i].tolist() for i, c in enumerate(CATS)},
           "count": {c: count[:, i].tolist() for i, c in enumerate(CATS)}, "bins": {}, "exact": {}}
    Hn = correct.shape[0]
    for lo, hi in BINS + [(1, 100)]:
        if lo > Hn:
            continue
        sl = slice(lo - 1, hi)
        out["bins"][f"{lo}-{hi}"] = {c: float(correct[sl, i].sum() / max(count[sl, i].sum(), 1)) for i, c in enumerate(CATS)}
    for h in [e for e in EXACT if e <= Hn]:
        out["exact"][str(h)] = {c: float(acc[h - 1, i]) for i, c in enumerate(CATS)}
    return out


def readout_logits(model, probe, z):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return (model.decoder if model.arch == "dec" else probe)(z).float()


def predict_step(model, H, A, P, OI, t, gen, ngen):
    """Returns z [rows,M,DZ] and retrieval info. JEDI: one DDIM sample per row."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if model.arch == "jedi":
            h, info = model.predictor.features(H, A, P, t, OI, gen)
        else:
            z, h, info = model.predict(H, A, P, t, OI, gen)
    if model.arch == "jedi":
        noise = torch.randn((*h.shape[:-1], DZ), device=h.device, generator=ngen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.ddim_sample(h.float(), noise)
    return z.float(), info


def pairwise_disagreement(pred):
    """pred [n,S,49] class ids -> fraction of sample pairs that disagree, per cell [n,49]."""
    S = pred.shape[1]
    oh = F.one_hot(pred.long(), 7).sum(1).float()        # [n,49,C]
    agree = (oh * (oh - 1) / 2).sum(-1)
    return 1 - agree / (S * (S - 1) / 2)


@torch.no_grad()
def run_mode(model, probe, test, mode, seed, chunk, S):
    dev = test["act"].device
    Nt, T = test["act"].shape
    Hn = T - PREFIX
    retrieval = getattr(model.predictor, "retrieval", None) is not None
    acc = Acc(Hn)
    acc_s = Acc(Hn, (S,)) if S > 1 else None
    acc_ml = Acc(Hn) if S > 1 else None
    acc_mp = Acc(Hn) if S > 1 else None
    spread = Acc(Hn) if S > 1 else None
    rstats = RetrStats(Hn) if retrieval else None
    if retrieval:
        model.predictor.real_upto = PREFIX - 1 if (REAL_ONLY_RETRIEVAL and mode == "free_running") else None
    gen = torch.Generator(device=dev).manual_seed(10_000 + seed)
    ngen = torch.Generator(device=dev).manual_seed(20_000 + seed)
    for c0 in range(0, Nt, chunk):
        sl = slice(c0, min(Nt, c0 + chunk))
        O, A, Pz, OI, ON = test["obs"][sl], test["act"][sl], test["pose"][sl], test["oracle_idx"][sl], test["oracle_ncover"][sl]
        CAT, MR = test["cat"][sl], test["mem_real"][sl]
        n = O.shape[0]
        rep = torch.arange(n, device=dev).repeat_interleave(S)
        Ar, Pr, OIr = A[rep], Pz[rep], OI[rep]
        V = world_views(Pz)
        INS = inside_map(V)
        enc_fn = model.target_encoder if REAL_ENCODER == "target" else model.encoder
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if mode == "free_running":
                enc = enc_fn(O[:, :PREFIX]).float()               # ONLY prefix observations are encoded
            else:
                enc = enc_fn(O).float()
        H = torch.zeros((n * S, T, DZ), device=dev)
        H[:, :enc.shape[1]] = enc[rep]
        if mode == "free_running":
            steps = [[t] for t in range(PREFIX - 1, T - 1)]
        else:
            steps = [list(range(a, min(a + 25, T - 1))) for a in range(PREFIX - 1, T - 1, 25)]
        for ts in steps:
            tt = torch.tensor(ts, device=dev)[None].expand(n * S, -1)
            z, info = predict_step(model, H, Ar, Pr, OIr, tt, gen, ngen)
            if mode == "free_running":
                H[:, ts[0] + 1] = z[:, 0]                        # feed own prediction back
            logits = readout_logits(model, probe, z)             # [rows,M,7,7,C]
            for mi, t in enumerate(ts):
                s = t + 1
                h = s - PREFIX
                target = O[:, s].reshape(n, -1).long()
                masks = cat_masks(CAT[:, s], MR[:, s], INS[:, s])
                lg = logits[:, mi].reshape(n, S, 49, -1)
                pred = lg.argmax(-1)                             # [n,S,49]
                corr = (pred == target[:, None]).float()
                acc.add(h, corr.mean(1), masks)
                if S > 1:
                    for si in range(S):
                        acc_s.add(h, corr[:, si], masks, extra_index=si)
                    zm = z[:, mi].reshape(n, S, DZ).mean(1)
                    pm = readout_logits(model, probe, zm).reshape(n, 49, -1).argmax(-1)
                    acc_ml.add(h, (pm == target).float(), masks)
                    pp = lg.softmax(-1).mean(1).argmax(-1)
                    acc_mp.add(h, (pp == target).float(), masks)
                    spread.add(h, pairwise_disagreement(pred), masks)
                if rstats is not None:
                    rstats.add(h, info["sel"][:, mi], info["selv"][:, mi], s, rep, V, CAT, OI, ON,
                               real_upto=PREFIX - 1 if mode == "free_running" else T, INS=INS, H=H)
    if retrieval:
        model.predictor.real_upto = None
    out = summarise(acc.correct, acc.count)
    if S > 1:
        out["per_sample"] = [summarise(acc_s.correct[si], acc.count) for si in range(S)]
        out["mean_latent"] = summarise(acc_ml.correct, acc.count)
        out["mean_prob"] = summarise(acc_mp.correct, acc.count)
        out["spread"] = summarise(spread.correct, acc.count)
        out["note"] = "top-level accuracy = mean over the S samples' accuracies"
    if rstats is not None:
        out["retrieval"] = rstats.summary()
    return out


@torch.no_grad()
def readout_on_real(model, probe, test):
    """Probe accuracy on target-encoder latents of real test-segment observations (readout ceiling)."""
    O = test["obs"][:, PREFIX:]
    out = {}
    encs = {"target_encoder": model.target_encoder, "online_encoder": model.encoder}
    for name, enc in encs.items():
        corr = tot = 0
        for c0 in range(0, O.shape[0], 100):
            o = O[c0:c0 + 100]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = enc(o).float()
            pred = readout_logits(model, probe, z).argmax(-1)
            corr += (pred == o.long()).sum().item()
            tot += o.numel()
        out[name] = corr / tot
    return out


def evaluate_run(model, probe, test, seed, n_samples=None):
    model.eval()
    S = n_samples or (8 if model.arch == "jedi" else 1)
    chunk = 50 if S > 1 else 100
    res = {"n_samples": S,
           "free_running": run_mode(model, probe, test, "free_running", seed, chunk, S),
           "teacher_forced": run_mode(model, probe, test, "teacher_forced", seed, chunk, S)}
    if model.arch != "dec":
        res["readout_on_real_latents"] = readout_on_real(model, probe, test)
    return res


def main():
    """Re-evaluate finished runs from ckpt_final.pt (+ probe.pt); keeps the training metadata."""
    import argparse
    import json
    import os
    import time
    from .models import Decoder, WorldModel
    from .train import load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data")
    ap.add_argument("--eval_episodes", type=int, default=None)
    ap.add_argument("--out_name", default="result.json", help="write here instead of overwriting result.json")
    ap.add_argument("--real_only", action="store_true", help="F-real: real-only retrieval candidates")
    ap.add_argument("--real_encoder", default="online", choices=["online", "target"])
    args = ap.parse_args()
    global REAL_ONLY_RETRIEVAL, REAL_ENCODER
    REAL_ONLY_RETRIEVAL, REAL_ENCODER = args.real_only, args.real_encoder
    dev = torch.device("cuda")
    frac = float(os.environ.get("PILOT_EVAL_MEM_FRAC", "0"))
    if frac > 0:   # cap this process so a re-evaluation can only fail itself, never squeeze running training jobs
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    for rdir in args.runs:
        res_path = os.path.join(rdir, "result.json")
        old = json.load(open(res_path))
        m = old["meta"]
        model = WorldModel(m["arch"], m["variant"], W=m["recipe"]["W"], k=m["recipe"]["k"], lm=m.get("lm")).to(dev)
        model.load_state_dict(torch.load(os.path.join(rdir, "ckpt_final.pt"), map_location=dev, weights_only=False)["model"])
        probe = None
        if m["arch"] != "dec":
            probe = Decoder().to(dev)
            probe.load_state_dict(torch.load(os.path.join(rdir, "probe.pt"), map_location=dev))
        test = load_split(os.path.join(args.data, f"{m['setting']}_test.npz"), dev)
        n = args.eval_episodes or m["n_test_episodes"]
        test = {k: v[:n] for k, v in test.items()}
        t0 = time.time()
        res = evaluate_run(model, probe, test, seed=m["seed"])
        m["eval_seconds"] = time.time() - t0
        m["reevaluated"] = True
        m["eval_options"] = {"real_only_retrieval": REAL_ONLY_RETRIEVAL, "real_encoder": REAL_ENCODER}
        res["meta"] = m
        json.dump(res, open(os.path.join(rdir, args.out_name), "w"))
        print(f"re-evaluated {rdir} in {m['eval_seconds']:.0f}s")


if __name__ == "__main__":
    main()
