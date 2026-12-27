"""Latent world models: encoder, readouts, predictors (A-G), JEPA head, JEDI-like denoiser.

Predictor interface (all variants):
    features(H, A, P, t, oracle_idx=None, gen=None) -> (h [N,M,DM], info)
  H [N,T,DZ] latent history (real or partly generated), A [N,T] actions, P [N,T,3] poses,
  t [N,M] step indices; h is used to predict the latent of step t+1. Only H/A/P at steps <= t are
  read (tested in tests/test_models.py). oracle_idx [N,T,k] gives the oracle set for target step
  s at oracle_idx[:, s] (all entries <= s-1-W, built in pilot/env.py).
"""
from __future__ import annotations

import copy
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import N, N_ACTIONS, N_TYPES, VIEW
from .latent_match import LatentHead, latent_norm

DZ = 128      # latent size
DM = 192      # predictor width
HEADS = 4
N_AGE = int(os.environ.get("PILOT_N_AGE", 16))
BS_DESIGN = os.environ.get("PILOT_BS_DESIGN", "cur-mlp")   # Bs scorer design: cur-mlp | cur-lin | win-mlp | cur-mlp-nbr   # log-scale age buckets; 25 for the long-history setting


# ------------------------------------------------------------------ encoder / readout
class Encoder(nn.Module):
    def __init__(self, dz=DZ, ch=64, out_norm=False):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(N_TYPES, ch, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(ch, ch, 3, padding=1), nn.GELU())
        self.fc = nn.Linear(ch * VIEW * VIEW, dz)
        # JEPA / JEDI: parameter-free LayerNorm keeps latents at unit scale (diffusion target scale)
        # latent matching (option 3) uses the same parameter-free LayerNorm (shared module pilot/latent_match.py)
        self.out_norm = latent_norm(dz) if out_norm else nn.Identity()

    def forward(self, obs):
        sh = obs.shape[:-2]
        x = F.one_hot(obs.long().reshape(-1, VIEW, VIEW), N_TYPES).permute(0, 3, 1, 2).float()
        h = self.conv(x).flatten(1)
        return self.out_norm(self.fc(h)).reshape(*sh, -1)


class Decoder(nn.Module):
    """Latent -> per-cell logits [..., 7, 7, N_TYPES]. Also used as the frozen-latent probe."""

    def __init__(self, dz=DZ, ch=64):
        super().__init__()
        self.ch = ch
        self.fc = nn.Linear(dz, ch * VIEW * VIEW)
        self.conv = nn.Sequential(nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, N_TYPES, 1))

    def forward(self, z):
        sh = z.shape[:-1]
        h = self.fc(z.reshape(-1, z.shape[-1])).reshape(-1, self.ch, VIEW, VIEW)
        return self.conv(h).permute(0, 2, 3, 1).reshape(*sh, VIEW, VIEW, N_TYPES)


# ------------------------------------------------------------------ transformer parts
def apply_rope(x, pos):
    hd = x.shape[-1]
    half = hd // 2
    freqs = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    ang = pos.float()[..., None] * freqs            # [L,half] or [B,L,half]
    if ang.dim() == 3:
        ang = ang[:, None]                          # broadcast over heads
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class MHA(nn.Module):
    def __init__(self, dm=DM, heads=HEADS):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(dm, dm)
        self.kv = nn.Linear(dm, 2 * dm)
        self.o = nn.Linear(dm, dm)

    def qkv(self, x, ctx=None, rope_pos=None):
        B, L, D = x.shape
        ctx = x if ctx is None else ctx
        Lk = ctx.shape[1]
        q = self.q(x).view(B, L, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, Lk, 2, self.h, -1).permute(2, 0, 3, 1, 4)
        if rope_pos is not None:
            q, k = apply_rope(q, rope_pos), apply_rope(k, rope_pos)
        return q, k, v

    def attend(self, q, k, v, mask=None, causal=False):
        if mask is not None and mask.dtype != torch.bool:
            mask = mask.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
        B, h, L, hd = out.shape
        return self.o(out.transpose(1, 2).reshape(B, L, h * hd))

    def forward(self, x, ctx=None, mask=None, rope_pos=None, causal=False):
        q, k, v = self.qkv(x, ctx, rope_pos)
        return self.attend(q, k, v, mask, causal)


class PadMLP(nn.Module):
    """Residual MLP layer used only to pad smaller predictors to a matched parameter count."""

    def __init__(self, dm=DM, mult=4):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, mult * dm), nn.GELU(), nn.Linear(mult * dm, dm))

    def forward(self, x):
        return x + self.net(x)


class Block(nn.Module):
    def __init__(self, dm=DM, heads=HEADS, cross=False, mlp_mult=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dm)
        self.attn = MHA(dm, heads)
        self.cross = cross
        if cross:
            self.ln_q = nn.LayerNorm(dm)
            self.ln_m = nn.LayerNorm(dm)
            self.xattn = MHA(dm, heads)
        self.ln2 = nn.LayerNorm(dm)
        self.mlp = nn.Sequential(nn.Linear(dm, mlp_mult * dm), nn.GELU(), nn.Linear(mlp_mult * dm, dm))

    def forward(self, x, mask=None, rope_pos=None, causal=False, mem=None, mem_bias=None):
        x = x + self.attn(self.ln1(x), mask=mask, rope_pos=rope_pos, causal=causal)
        if self.cross:
            x = x + self.xattn(self.ln_q(x), ctx=self.ln_m(mem), mask=mem_bias)
        return x + self.mlp(self.ln2(x))


class TokenEmbed(nn.Module):
    """Token for step i: latent z_i + action a_i + pose (row, col, heading) at step i."""

    def __init__(self, dz=DZ, dm=DM):
        super().__init__()
        self.z = nn.Linear(dz, dm)
        self.a = nn.Embedding(N_ACTIONS, dm)
        self.pr = nn.Embedding(N, dm)
        self.pc = nn.Embedding(N, dm)
        self.pd = nn.Embedding(4, dm)

    def pose(self, P):
        P = P.long()
        return self.pr(P[..., 0]) + self.pc(P[..., 1]) + self.pd(P[..., 2])

    def forward(self, H, A, P):
        return self.z(H) + self.a(A.long()) + self.pose(P)


def _gather_t(X, t):
    """X [N,T,...], t [N,M] -> [N,M,...]"""
    return X[torch.arange(X.shape[0], device=X.device)[:, None], t]


# ------------------------------------------------------------------ predictors
class WindowPredictor(nn.Module):
    """A (retrieval=None) and the retrieval family B/D/E/F: window self-attention + cross-attention to k items."""

    def __init__(self, W=16, n_layers=4, retrieval=None, k=8, cos_tau=0.1, dq=64, n_pad=0):
        super().__init__()
        self.pads = nn.ModuleList([PadMLP() for _ in range(n_pad)])
        assert retrieval in (None, "learned", "learned_content", "oracle", "random", "cosine")
        self.W, self.k, self.retrieval, self.cos_tau = W, k, retrieval, cos_tau
        self.emb = TokenEmbed()
        self.blocks = nn.ModuleList([Block(cross=retrieval is not None) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(DM)
        if retrieval is not None:
            self.mem_z = nn.Linear(DZ, DM)
            self.age = nn.Embedding(N_AGE, DM)
            self.null = nn.Parameter(torch.zeros(1, DM))
        self.real_upto = None   # int or 1D LongTensor [N]: restrict candidates to steps j <= real_upto
        self.window_dropout = 0.0  # OFF by default; when >0 in train(), randomly mask past window positions 0..W-2
        # content-scorer design (B-nopose-supervised diagnostic only; defaults = the B-content design)
        self.q_from, self.k_from, self.qk_mlp = "cur", "mem", True
        if retrieval in ("learned", "learned_content"):
            self.qnet = nn.Sequential(nn.Linear(DM, DM), nn.GELU(), nn.Linear(DM, dq))
            self.knet = nn.Sequential(nn.Linear(DM, DM), nn.GELU(), nn.Linear(DM, dq))
        self.dq = dq
        self.rank_info = None   # Bs/Bu training only: scores with detached inputs, for the scorer-only losses
        self.k_train = None     # Bh training only: number of kept candidates this step (None = hard k, as in B)
        self.train_step = 0     # training step (set by the train loop; Bu's fixed warm-up)

    def set_content_design(self, q_from="cur", k_from="mem", mlp=True):
        """Bs only: query from 'cur' (z_t + a_t) or 'win' (mean of the window's pose-free tokens); keys from
        'mem' (mem_z(z_j)) or 'nbr' (mem_z of j-2..j+2, concatenated); MLP or linear projections."""
        self.q_from, self.k_from, self.qk_mlp = q_from, k_from, mlp
        kd = DM * 5 if k_from == "nbr" else DM
        mk = (lambda i: nn.Sequential(nn.Linear(i, DM), nn.GELU(), nn.Linear(DM, self.dq))) if mlp else (lambda i: nn.Linear(i, self.dq))
        self.qnet, self.knet = mk(DM), mk(kd)

    def content_qk_inputs(self, H, A, t):
        """Pose-free query input [N,M,DM] at steps t and key input [N,T,*] for every step."""
        if self.q_from == "cur":
            q_in = self.emb.z(_gather_t(H, t)) + self.emb.a(_gather_t(A, t).long())
        else:
            tok = self.emb.z(H) + self.emb.a(A.long())                          # pose-free tokens
            idx = (t[..., None] + torch.arange(-(self.W - 1), 1, device=H.device)).clamp(min=0)
            q_in = tok[torch.arange(H.shape[0], device=H.device)[:, None, None], idx].mean(2)
        km = self.mem_z(H)
        if self.k_from == "nbr":
            T = H.shape[1]
            km = torch.cat([km[:, (torch.arange(T, device=H.device) + o).clamp(0, T - 1)] for o in (-2, -1, 0, 1, 2)], -1)
        return q_in, km

    def age_bucket(self, age):
        b = torch.floor(4 * torch.log2(age.float().clamp(min=self.W) / self.W))
        return b.clamp(0, N_AGE - 1).long()

    def select(self, H, A, P, X, t, oracle_idx=None, gen=None):
        """Returns sel [N,M,k] (long, -1 invalid) and log-weight bias [N,M,k] (-inf invalid)."""
        Nn, T, _ = H.shape
        M = t.shape[1]
        k = self.k
        j = torch.arange(T, device=H.device)
        cand = j[None, None, :] <= (t - self.W)[..., None]          # j <= t-W  (candidate_max(t+1))
        ru = None
        if self.real_upto is not None:
            ru = (self.real_upto.to(H.device)[:, None, None]
                  if torch.is_tensor(self.real_upto) else int(self.real_upto))
            cand = cand & (j[None, None, :] <= ru)
        if self.retrieval == "oracle":
            sel = _gather_t(oracle_idx, t + 1).long()                 # oracle set for target t+1
            max_j = (t - self.W)[..., None]
            if ru is not None:
                max_j = torch.minimum(max_j, ru if torch.is_tensor(ru) else torch.full_like(max_j, ru))
            sel = torch.where(sel <= max_j, sel, torch.full_like(sel, -1))
            selv = sel >= 0
            bias = torch.zeros(sel.shape, device=H.device)
        else:
            if self.retrieval == "learned":
                q = self.qnet(_gather_t(X, t))                       # current latent + action + pose
                key = self.knet(self.mem_z(H) + self.emb.pose(P))    # past latent + pose
                scores = torch.einsum("nmd,ntd->nmt", q, key).float() / math.sqrt(self.dq)
            elif self.retrieval == "learned_content":
                # B-content: no pose in the query or keys (pose still enters the window and memory tokens)
                q_in, k_in = self.content_qk_inputs(H, A, t)
                q, key = self.qnet(q_in), self.knet(k_in)
                scores = torch.einsum("nmd,ntd->nmt", q, key).float() / math.sqrt(self.dq)
                if self.rank_info is not None:
                    # ranking loss (Bs): gradient only into qnet/knet, never into the latents or embeddings
                    rs = torch.einsum("nmd,ntd->nmt", self.qnet(q_in.detach()), self.knet(k_in.detach())).float()
                    self.rank_info["scores"] = (rs / math.sqrt(self.dq)).masked_fill(~cand, float("-inf"))
                    self.rank_info["cand"] = cand
            elif self.retrieval == "cosine":
                hn = F.normalize(H.float(), dim=-1)
                scores = torch.einsum("nmd,ntd->nmt", _gather_t(hn, t), hn)
            else:  # random
                scores = torch.rand((Nn, M, T), device=H.device, generator=gen)
            scores = scores.masked_fill(~cand, float("-inf"))
            soft = self.training and self.k_train is not None and self.k_train > k   # Bh soft phase (training only)
            kk = min(self.k_train if soft else k, T)
            vals, sel = scores.topk(kk, dim=-1)
            selv = torch.isfinite(vals)
            sel = torch.where(selv, sel, torch.full_like(sel, -1))
            if self.retrieval in ("learned", "learned_content", "cosine"):
                logits = vals if self.retrieval != "cosine" else vals / self.cos_tau
                logits = logits.masked_fill(~selv, -1e9)
                if soft:   # weights over all kept candidates; uniform scores -> bias 0 (exactly C-like attention)
                    logw = torch.log_softmax(logits, -1) + torch.log(selv.sum(-1, keepdim=True).clamp(min=1).float())
                else:
                    logw = torch.log_softmax(logits, -1) + math.log(k)   # uniform weights -> bias 0
                bias = torch.where(selv, logw, torch.zeros_like(logw))
            else:
                bias = torch.zeros(sel.shape, device=H.device)
        bias = bias.masked_fill(~selv, float("-inf"))
        return sel, selv, bias

    def features(self, H, A, P, t, oracle_idx=None, gen=None, force_sel=None):
        """force_sel [N,M,K'] (long, -1 = empty): B-util training only, a given memory set with bias 0 per item
        (no scorer weighting); all -1 = no memory (the null token only)."""
        Nn, T, _ = H.shape
        M = t.shape[1]
        W = self.W
        X = self.emb(H, A, P)                                         # [N,T,DM]
        idx = t[..., None] + torch.arange(-(W - 1), 1, device=H.device)  # window t-W+1..t
        valid = idx >= 0
        x = X[torch.arange(Nn, device=H.device)[:, None, None], idx.clamp(min=0)].reshape(Nn * M, W, DM)
        valid = valid.reshape(Nn * M, W)
        if self.training and self.window_dropout > 0.0 and W > 1:
            # Separate Bh-only ablation (OFF by default): mask past window positions 0..W-2, always keep current step W-1
            keep = torch.rand((Nn * M, W - 1), device=H.device, generator=gen) >= self.window_dropout
            valid = torch.cat([valid[:, :-1] & keep, valid[:, -1:]], dim=1)
        causal = torch.ones(W, W, dtype=torch.bool, device=H.device).tril()
        eye = torch.eye(W, dtype=torch.bool, device=H.device)
        mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]   # [NM,1,W,W]
        mem = bias = None
        info = {}
        if self.retrieval is not None:
            if force_sel is None:
                sel, selv, bias = self.select(H, A, P, X, t, oracle_idx, gen)
            else:
                sel = force_sel
                selv = (sel >= 0) & (sel <= (t - W)[..., None])      # candidates only: j <= t-W
                sel = torch.where(selv, sel, torch.full_like(sel, -1))
                bias = torch.zeros(sel.shape, device=H.device).masked_fill(~selv, float("-inf"))
            selc = sel.clamp(min=0)
            bi = torch.arange(Nn, device=H.device)[:, None, None]
            age = self.age_bucket(t[..., None] - selc)
            mtok = self.mem_z(H[bi, selc]) + self.emb.pose(P[bi, selc]) + self.age(age)   # [N,M,k,DM]
            mtok = torch.cat([mtok, self.null.expand(Nn, M, 1, DM).to(mtok.dtype)], 2)
            bias = torch.cat([bias, torch.zeros(Nn, M, 1, device=H.device)], 2)
            mem = mtok.reshape(Nn * M, -1, DM)
            bias = bias.reshape(Nn * M, 1, 1, -1)
            info = {"sel": sel, "selv": selv}
        pos = torch.arange(W, device=H.device)
        for blk in self.blocks:
            x = blk(x, mask=mask, rope_pos=pos, mem=mem, mem_bias=bias)
        x = x[:, -1]
        for pad in self.pads:
            x = pad(x)
        h = self.ln_f(x).reshape(Nn, M, DM)
        return h, info


class FullPredictor(nn.Module):
    """C: causal transformer over the entire episode so far (no hard selection).

    `features` recomputes from the (possibly mixed real/generated) history; it is the reference used in
    evaluation. Training rollouts use `full_pass` + `rollout_step`, an exactly equivalent incremental
    computation (cached real keys/values), tested against `features` in tests/test_models.py.
    """

    def __init__(self, n_layers=5, n_pad=0):
        super().__init__()
        self.pads = nn.ModuleList([PadMLP() for _ in range(n_pad)])
        self.emb = TokenEmbed()
        self.blocks = nn.ModuleList([Block() for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(DM)

    def _finish(self, x):
        for pad in self.pads:
            x = pad(x)
        return self.ln_f(x)

    def features(self, H, A, P, t, oracle_idx=None, gen=None):
        L = int(t.max()) + 1
        x = self.emb(H[:, :L], A[:, :L], P[:, :L])
        pos = torch.arange(L, device=H.device)
        for blk in self.blocks:
            x = blk(x, rope_pos=pos, causal=True)
        return self._finish(_gather_t(x, t)), {}

    def full_pass(self, H, A, P):
        T = H.shape[1]
        x = self.emb(H, A, P)
        pos = torch.arange(T, device=H.device)
        cache = []
        for blk in self.blocks:
            q, k, v = blk.attn.qkv(blk.ln1(x), rope_pos=pos)
            cache.append((k, v))
            x = x + blk.attn.attend(q, k, v, causal=True)
            x = x + blk.mlp(blk.ln2(x))
        return self._finish(x), cache

    def rollout_init(self, cache, rows, s):
        T = cache[0][0].shape[2]
        real = torch.arange(T, device=s.device)[None] <= s[:, None]        # real history 0..s
        return {"kv": [(k[rows], v[rows]) for k, v in cache], "real": real, "gen": [[] for _ in self.blocks]}

    def rollout_step(self, state, z, a, p, pos):
        """Features at position pos [R] for a token built from a generated latent z [R,DZ]."""
        x = self.emb(z[:, None], a[:, None], p[:, None])
        R = z.shape[0]
        for l, blk in enumerate(self.blocks):
            q, k, v = blk.attn.qkv(blk.ln1(x), rope_pos=pos[:, None])
            state["gen"][l].append((k, v))
            kc, vc = state["kv"][l]
            K = torch.cat([kc] + [g[0] for g in state["gen"][l]], 2)
            V = torch.cat([vc] + [g[1] for g in state["gen"][l]], 2)
            ng = len(state["gen"][l])
            mask = torch.cat([state["real"], torch.ones(R, ng, dtype=torch.bool, device=z.device)], 1)[:, None, None]
            x = x + blk.attn.attend(q, K, V, mask=mask)
            x = x + blk.mlp(blk.ln2(x))
        return self._finish(x[:, 0])


class GRUPredictor(nn.Module):
    """G: recurrent compressed-state baseline over the full history (stack of single-layer GRUs, fp32)."""

    def __init__(self, hidden=360, n_layers=3):
        super().__init__()
        self.emb = TokenEmbed()
        self.inp = nn.Linear(DM, hidden)
        self.grus = nn.ModuleList([nn.GRU(hidden, hidden, batch_first=True) for _ in range(n_layers)])
        self.out = nn.Linear(hidden, DM)
        self.ln_f = nn.LayerNorm(DM)

    def _run(self, x):
        states = []
        with torch.autocast("cuda", enabled=False):
            x = x.float()
            for g in self.grus:
                x, _ = g(x)
                states.append(x)
        return x, states

    def features(self, H, A, P, t, oracle_idx=None, gen=None):
        L = int(t.max()) + 1
        y, _ = self._run(self.inp(self.emb(H[:, :L], A[:, :L], P[:, :L])))
        return _gather_t(self.ln_f(self.out(y)), t), {}

    def full_pass(self, H, A, P):
        y, states = self._run(self.inp(self.emb(H, A, P)))
        return self.ln_f(self.out(y)), states

    def rollout_init(self, states, rows, s):
        return {"h": [st[rows, s] for st in states]}

    def rollout_step(self, state, z, a, p, pos):
        x = self.inp(self.emb(z[:, None], a[:, None], p[:, None]))
        with torch.autocast("cuda", enabled=False):
            x = x.float()
            for l, g in enumerate(self.grus):
                x, hn = g(x, state["h"][l][None].float())
                state["h"][l] = hn[0]
        return self.ln_f(self.out(x[:, 0]))


# ------------------------------------------------------------------ JEDI-like denoiser
def cosine_alpha_bar(n_steps=1000, s=0.008):
    tt = torch.arange(n_steps + 1, dtype=torch.float64) / n_steps
    f = torch.cos((tt + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    ab = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, 0)])
    return ab.float()   # ab[0] = 1 (clean), ab[n_steps] ~ 0


class Denoiser(nn.Module):
    """Small MLP denoiser with adaLN conditioning on (diffusion step, predictor context). Predicts x0."""

    def __init__(self, dz=DZ, dc=DM, hid=256, n_blocks=3):
        super().__init__()
        self.inp = nn.Linear(dz, hid)
        self.temb = nn.Sequential(nn.Linear(128, hid), nn.GELU(), nn.Linear(hid, hid))
        self.cond = nn.Linear(dc, hid)
        self.mods = nn.ModuleList([nn.Linear(hid, 3 * hid) for _ in range(n_blocks)])
        self.lns = nn.ModuleList([nn.LayerNorm(hid, elementwise_affine=False) for _ in range(n_blocks)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(hid, 2 * hid), nn.GELU(), nn.Linear(2 * hid, hid))
                                   for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(hid)
        self.out = nn.Linear(hid, dz)

    @staticmethod
    def sinus(tau, dim=128):
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=tau.device) / half)
        a = tau.float()[..., None] * freqs
        return torch.cat([a.sin(), a.cos()], -1)

    def forward(self, x, tau, c):
        e = self.temb(self.sinus(tau)) + self.cond(c)
        h = self.inp(x)
        for mod, ln, mlp in zip(self.mods, self.lns, self.mlps):
            sc, sh, g = mod(F.gelu(e)).chunk(3, -1)
            h = h + g * mlp(ln(h) * (1 + sc) + sh)
        return self.out(self.ln_out(h))


# ------------------------------------------------------------------ full model
VARIANT_RETRIEVAL = {"B": "learned", "D": "oracle", "E": "random", "F": "cosine", "Bc": "learned_content",
                     "Bs": "learned_content",   # Bs = B-nopose-supervised (diagnostic): Bc + ranking loss
                     "Bu": "learned_content",   # Bu = B-util: Bc + scorer trained on predictive utility (KL)
                     "Bh": "learned_content"}   # Bh = B-soft2hard: Bc, soft over all candidates early -> hard top-8


def build_predictor(variant, W=16, k=8):
    if variant == "A":
        return WindowPredictor(W=W, n_layers=5, retrieval=None, k=k, n_pad=1)
    if variant in VARIANT_RETRIEVAL:
        return WindowPredictor(W=W, n_layers=4, retrieval=VARIANT_RETRIEVAL[variant], k=k)
    if variant == "C":
        return FullPredictor(n_layers=5, n_pad=1)
    if variant == "G":
        return GRUPredictor(hidden=360, n_layers=3)
    raise ValueError(variant)


class WorldModel(nn.Module):
    def __init__(self, arch="dec", variant="A", W=16, k=8, diff_steps=1000, lm=None):
        """lm: latent-matching weight lambda (decoder arch only; grid rerun with option 3). None = original model
        (no LayerNorm on z or z-hat, no latent loss); 0 = LayerNorm on both, no latent loss."""
        super().__init__()
        assert arch in ("dec", "jepa", "jedi")
        assert lm is None or arch == "dec"
        self.arch, self.variant, self.W, self.k, self.lm = arch, variant, W, k, lm
        self.encoder = Encoder(out_norm=arch != "dec" or lm is not None)
        self.predictor = build_predictor(variant, W, k)
        if variant == "Bs":
            q, kf, mlp = BS_DESIGN.split("-")[0], ("nbr" if BS_DESIGN.endswith("nbr") else "mem"), "-lin" not in BS_DESIGN
            self.predictor.set_content_design(q, kf, mlp)
        if arch in ("dec", "jepa"):
            self.head = LatentHead(DM, DZ) if lm is not None else nn.Linear(DM, DZ)
        if arch == "dec":
            self.decoder = Decoder()
        else:
            self.target_encoder = copy.deepcopy(self.encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
        if arch == "jedi":
            self.denoiser = Denoiser()
            self.diff_steps = diff_steps
            self.register_buffer("alpha_bar", cosine_alpha_bar(diff_steps), persistent=False)

    # ---- one prediction step (deterministic archs, or one-shot denoise for JEDI training)
    def predict(self, H, A, P, t, oracle_idx=None, gen=None):
        h, info = self.predictor.features(H, A, P, t, oracle_idx, gen)
        return self.head(h), h, info

    @torch.no_grad()
    def ema_update(self, m):
        for pt, po in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            pt.mul_(m).add_(po.detach(), alpha=1 - m)

    def noise(self, x0, tau, eps):
        ab = self.alpha_bar[tau][..., None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps

    @torch.no_grad()
    def ddim_sample(self, c, noise, n_sample_steps=50):
        """Deterministic DDIM (eta=0), x0-parameterised, from x_T = noise. c [..., DM]."""
        taus = torch.linspace(self.diff_steps, 0, n_sample_steps + 1).round().long().tolist()
        x = noise
        for a, b in zip(taus[:-1], taus[1:]):
            tau = torch.full(x.shape[:-1], a, device=x.device, dtype=torch.long)
            x0 = self.denoiser(x, tau, c).float()
            ab_a, ab_b = self.alpha_bar[a], self.alpha_bar[b]
            eps = (x - ab_a.sqrt() * x0) / (1 - ab_a).sqrt()
            x = ab_b.sqrt() * x0 + (1 - ab_b).sqrt() * eps
        return x


def param_count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def param_report(model):
    r = {"encoder": param_count(model.encoder), "predictor": param_count(model.predictor)}
    if hasattr(model, "head"):
        r["head"] = param_count(model.head)
    if hasattr(model, "decoder"):
        r["decoder"] = param_count(model.decoder)
    if hasattr(model, "denoiser"):
        r["denoiser"] = param_count(model.denoiser)
    r["total_trainable"] = param_count(model)
    return r
