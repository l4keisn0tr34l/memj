"""Frozen-checkpoint scorer study for B without pose (diagnostic only, never a method).

On a FROZEN B-without-pose checkpoint (encoder, token embeddings and predictor fixed), train only a new
retrieval scorer (query net + key net) to rank the covering set above other candidates, then measure on
held-out test episodes (teacher-forced test segment) how well its top-k matches the covering set and D's set.

Positives ("covering set"): every candidate step j <= t-W (target step s = t+1) whose view shows at least one
in-map memory-resolvable cell of the target view, weighted by the fraction of those cells it shows.
Loss: soft-target cross-entropy over all candidates, target q_j = w_j / sum_j w_j.

Scorer designs (inputs are the frozen model's own features, detached):
  cur-lin / cur-mlp : query from current latent + action  (emb.z(z_t) + emb.a(a_t)),  key from mem_z(z_j)
  ctx-mlp           : B-ctx query: MLP([current pose-free token ; attention-pool over window pose-free tokens])
  win-mlp           : query from the mean of the window's pose-free tokens (emb.z(z)+emb.a(a), steps t-W+1..t)
  h-mlp             : query from the predictor output h_t (NOTE: Bc's window tokens include pose, so h_t
                      carries pose; reported for completeness, not a pose-free design)
  cur-mlp-nbr       : as cur-mlp, key from mem_z of frames j-2..j+2 (concatenated)
Reference rows: the checkpoint's own scorer as trained (end to end), and random retrieval (E) on the same
targets and measures.
Measures (top-k, k = 8): precision vs covering set (= the evaluation's "useful rate"), precision vs D's set
(oracle_idx: the k steps D uses), weighted coverage (share of target memory cells shown by the union of the
k selected), normalised entropy of softmax(scores) over all candidates (1.0 = uniform).
Usage: CUDA_VISIBLE_DEVICES="" python -m pilot.scorer_probe runs_followup/dec_revisit_Bc_s0 [...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conventions import CAT_MEM
from .evaluate import PREFIX, inside_map, world_views
from .models import DM, WorldModel
from .train import load_split

PP = None   # padded map side squared, set in main


def prep(model, d, s_sel, need_h, keep_shown=False):
    """Frozen features for episodes d at target steps s_sel [N,M] (-1 = unused)."""
    pr = model.predictor
    O, A, P = d["obs"], d["act"], d["pose"]
    with torch.no_grad():
        H = torch.cat([model.encoder(O[i:i + 100]).float() for i in range(0, O.shape[0], 100)])
        tok = torch.cat([pr.emb.z(H[i:i + 500]) + pr.emb.a(A[i:i + 500].long()) for i in range(0, O.shape[0], 500)])
        km = torch.cat([pr.mem_z(H[i:i + 500]) for i in range(0, O.shape[0], 500)])
        t = (s_sel - 1).clamp(min=0)
        hq = None
        if need_h:
            hs = []
            for i in range(0, O.shape[0], 50):
                h, _ = pr.features(H[i:i + 50], A[i:i + 50], P[i:i + 50], t[i:i + 50], d["oracle_idx"][i:i + 50],
                                   torch.Generator().manual_seed(0))
                hs.append(h)
            hq = torch.cat(hs)
        # own scorer's scores (as trained)
        own_q = pr.qnet(pr.emb.z(torch.gather(H, 1, t[..., None].expand(-1, -1, H.shape[-1])))
                        + pr.emb.a(torch.gather(A, 1, t).long()))
        own_k = pr.knet(km)
        own = torch.einsum("nmd,ntd->nmt", own_q, own_k) / math.sqrt(pr.dq)
    V = world_views(P)                                     # [N,T,49] padded flat ids
    INS = inside_map(V)
    s_idx = s_sel.clamp(min=0)
    M, T = s_sel.shape[1], O.shape[1]
    memmask = (torch.gather(d["cat"], 1, s_idx[..., None].expand(-1, -1, 49)) == CAT_MEM) & \
        torch.gather(INS, 1, s_idx[..., None].expand(-1, -1, 49))                       # [N,M,49]
    tgt_cells = torch.gather(V, 1, s_idx[..., None].expand(-1, -1, 49)).long()          # [N,M,49]
    nmem = memmask.sum(-1).clamp(min=1)
    w = torch.zeros(O.shape[0], M, T)
    shown_all = torch.zeros(O.shape[0], M, T, 49, dtype=torch.bool) if keep_shown else None
    cs = max(1, 2_000_000 // (M * T * 49) * 10)
    for a0 in range(0, O.shape[0], cs):
        sl = slice(a0, a0 + cs)
        vis = torch.zeros(V[sl].shape[0], T, PP, dtype=torch.bool)
        vis.scatter_(2, V[sl].long(), True)                                            # [c,T,PP]
        idx = tgt_cells[sl][:, :, None, :].expand(-1, -1, T, -1)                         # [c,M,T,49]
        shown = torch.gather(vis[:, None].expand(-1, M, -1, -1), 3, idx) & memmask[sl][:, :, None, :]
        w[sl] = shown.sum(-1).float() / nmem[sl][..., None]
        if keep_shown:
            shown_all[sl] = shown
    T = O.shape[1]
    j = torch.arange(T)
    cand = (j[None, None, :] <= (s_sel - 1 - model.predictor.W)[..., None]) & (s_sel >= 0)[..., None]
    w = w * cand
    valid = (memmask.sum(-1) > 0) & (s_sel >= 0) & (w.sum(-1) > 0)
    oracle = torch.gather(d["oracle_idx"], 1, s_idx[..., None].expand(-1, -1, d["oracle_idx"].shape[-1])).long()
    return dict(tok=tok, km=km, hq=hq, t=t, w=w, cand=cand, valid=valid, oracle=oracle, own=own,
                shown=shown_all, memmask=memmask)


class Scorer(nn.Module):
    def __init__(self, qin, kin, mlp, dq=64):
        super().__init__()
        self.qin, self.kin = qin, kin
        kd = DM * 5 if kin == "nbr" else DM
        mk = (lambda i: nn.Sequential(nn.Linear(i, DM), nn.GELU(), nn.Linear(DM, dq))) if mlp else (lambda i: nn.Linear(i, dq))
        self.q, self.k, self.dq = mk(2 * DM if qin == "ctx" else DM), mk(kd), dq
        if qin == "ctx":            # B-ctx query: learned single-query attention pool over the window's pose-free tokens
            self.pool = nn.Linear(DM, 1, bias=False)

    def query(self, f, ep, m):
        t = f["t"][ep, m]
        if self.qin == "cur":
            x = f["tok"][ep, t]
        elif self.qin == "win":
            W = 16
            idx = (t[:, None] + torch.arange(-(W - 1), 1)).clamp(min=0)
            x = f["tok"][ep[:, None], idx].mean(1)
        elif self.qin == "ctx":
            W = 16
            idx = (t[:, None] + torch.arange(-(W - 1), 1)).clamp(min=0)
            win = f["tok"][ep[:, None], idx]                                   # [B,W,DM], steps t-W+1..t only
            a = torch.softmax(self.pool(win).squeeze(-1), -1)
            x = torch.cat([f["tok"][ep, t], (a[..., None] * win).sum(1)], -1)
        else:
            x = f["hq"][ep, m]
        return self.q(x)

    def keys(self, f, ep):
        km = f["km"][ep]                                   # [B,T,DM]
        if self.kin == "nbr":
            T = km.shape[1]
            parts = [km[:, (torch.arange(T) + o).clamp(0, T - 1)] for o in (-2, -1, 0, 1, 2)]
            km = torch.cat(parts, -1)
        return self.k(km)

    def scores(self, f, ep, m):
        return torch.einsum("bd,btd->bt", self.query(f, ep, m), self.keys(f, ep)) / math.sqrt(self.dq)


def measures(scores, f, ep, m, k=8):
    cand = f["cand"][ep, m]
    w = f["w"][ep, m]
    s = scores.masked_fill(~cand, float("-inf"))
    sel = s.topk(k, -1).indices
    selv = torch.isfinite(s.gather(1, sel))
    in_cover = (w.gather(1, sel) > 0) & selv
    orc = f["oracle"][ep, m]
    in_d = ((sel[:, :, None] == orc[:, None, :]) & (orc >= 0)[:, None, :]).any(-1) & selv
    shown = f["shown"][ep, m]                               # [B,T,49]
    cov = shown.gather(1, sel[..., None].expand(-1, -1, 49)).any(1).sum(-1).float() / f["memmask"][ep, m].sum(-1).clamp(min=1)
    p = torch.softmax(s, -1)
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / torch.log(cand.sum(-1).float().clamp(min=2))
    n = selv.sum().clamp(min=1)
    return {"precision_vs_covering_set": (in_cover.sum() / n).item(), "precision_vs_D_set": (in_d.sum() / n).item(),
            "weighted_coverage": cov.mean().item(), "entropy_norm": ent.mean().item()}


def evaluate(fn, f, rows, bs=512):
    acc = {}
    ep, m = rows
    for i in range(0, len(ep), bs):
        r = measures(fn(ep[i:i + bs], m[i:i + bs]), f, ep[i:i + bs], m[i:i + bs])
        for kk, v in r.items():
            acc.setdefault(kk, []).append((v, len(ep[i:i + bs])))
    return {kk: sum(v * n for v, n in vs) / sum(n for _, n in vs) for kk, vs in acc.items()}


def main():
    global PP
    # this diagnostic must never push the training runs or the data pipeline out of memory: be the first OOM victim
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--train_targets", type=int, default=16)
    ap.add_argument("--designs", default="cur-lin,cur-mlp,win-mlp,h-mlp,cur-mlp-nbr,ctx-mlp")
    ap.add_argument("--out", default="results/scorer_probe.json")
    a = ap.parse_args()
    torch.set_num_threads(8)
    from .env import P as PADDED
    PP = PADDED * PADDED
    dev = torch.device("cpu")
    tr = load_split("data/revisit_train.npz", dev)
    te = load_split("data/revisit_test.npz", dev)
    rng = np.random.default_rng(0)
    T = tr["act"].shape[1]
    s_tr = torch.from_numpy(rng.integers(17 + 1, T, size=(tr["act"].shape[0], a.train_targets)))
    s_te = torch.arange(PREFIX, T)[None].expand(te["act"].shape[0], -1).contiguous()
    designs = a.designs.split(",")
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for rdir in a.runs:
        t0 = time.time()
        m = json.load(open(os.path.join(rdir, "result.json")))["meta"]
        model = WorldModel(m["arch"], m["variant"], W=m["recipe"]["W"], k=m["recipe"]["k"], lm=m.get("lm"))
        model.load_state_dict(torch.load(os.path.join(rdir, "ckpt_final.pt"), map_location=dev, weights_only=False)["model"])
        model.eval()
        need_h = any(x.startswith("h-") for x in designs)
        ftr = prep(model, tr, s_tr, need_h)
        fte = prep(model, te, s_te, need_h, keep_shown=True)
        rows_tr = torch.nonzero(ftr["valid"], as_tuple=True)
        rows_te = torch.nonzero(fte["valid"], as_tuple=True)
        print(f"{m['name']}: prep {time.time() - t0:.0f}s, train targets {len(rows_tr[0])}, test targets {len(rows_te[0])}", flush=True)
        res = dict(out.get(m["name"], {}), n_test_targets=int(len(rows_te[0])))   # merge with earlier designs
        res["own scorer (end to end)"] = evaluate(lambda ep, mm: fte["own"][ep, mm], fte, rows_te)
        g = torch.Generator().manual_seed(1)
        res["random (E)"] = evaluate(lambda ep, mm: torch.rand(len(ep), T, generator=g), fte, rows_te)
        for des in designs:
            qin, kind, *rest = des.split("-")
            torch.manual_seed(0)
            sc = Scorer(qin, "nbr" if rest and rest[0] == "nbr" else "mem", kind == "mlp")
            opt = torch.optim.Adam(sc.parameters(), lr=1e-3)
            gen = torch.Generator().manual_seed(2)
            vmask = ftr["valid"].float()
            eps_ok = torch.nonzero(vmask.sum(1) > 0).squeeze(1)
            n_ep, n_t = 64, 8                                   # 64 episodes x 8 targets; keys computed once per episode
            for step in range(a.steps):
                ep = eps_ok[torch.randint(0, len(eps_ok), (n_ep,), generator=gen)]
                mm = torch.multinomial(vmask[ep], n_t, replacement=True, generator=gen)          # [E,8]
                epf = ep[:, None].expand(-1, n_t).reshape(-1)
                mmf = mm.reshape(-1)
                qv = sc.query(ftr, epf, mmf).reshape(n_ep, n_t, -1)
                kv = sc.keys(ftr, ep)                                                          # [E,T,dq]
                sco = torch.einsum("emd,etd->emt", qv, kv) / math.sqrt(sc.dq)
                sco = sco.masked_fill(~ftr["cand"][ep[:, None], mm], float("-inf"))
                q = ftr["w"][ep[:, None], mm]
                q = q / q.sum(-1, keepdim=True)
                loss = -(q * torch.log_softmax(sco, -1).masked_fill(q == 0, 0)).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                res[des] = evaluate(lambda ep, mm: sc.scores(fte, ep, mm), fte, rows_te)
                res[des]["final_train_loss"] = loss.item()
            print(f"  {des}: {json.dumps({k: round(v, 3) for k, v in res[des].items()})} ({time.time() - t0:.0f}s)", flush=True)
        for kk in ("own scorer (end to end)", "random (E)"):
            print(f"  {kk}: {json.dumps({k: round(v, 3) for k, v in res[kk].items()})}", flush=True)
        out[m["name"]] = res
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
