"""EDMDenoiser: residual MLP with adaptive LayerNorm conditioning and EDM preconditioning.

Copied from `pilot.models.Denoiser` (never edited in `pilot/models.py`) and adapted to
EDM preconditioning (Spec v2 Section 1, line 16):
  - dz = 256, dc = 192, hid = 512, n_blocks = 4
  - Noise embedding: sinus(1000.0 * c_noise(sigma))
  - Output: D(x, sigma, h) = c_skip(sigma) * x + c_out(sigma) * F(c_in(sigma) * x, c_noise(sigma), h)
  - `latent_norm` is NOT applied inside EDMDenoiser.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .edm import SIGMA_DATA, c_in, c_noise, c_out, c_skip


class EDMDenoiser(nn.Module):
    """Residual MLP denoiser with adaLN conditioning on (c_noise(sigma), predictor context h)."""

    def __init__(
        self,
        dz: int = 256,
        dc: int = 192,
        hid: int = 512,
        n_blocks: int = 4,
        sigma_data: float = SIGMA_DATA,
    ):
        super().__init__()
        self.dz = dz
        self.dc = dc
        self.hid = hid
        self.n_blocks = n_blocks
        self.sigma_data = float(sigma_data)

        self.inp = nn.Linear(dz, hid)
        self.temb = nn.Sequential(nn.Linear(128, hid), nn.GELU(), nn.Linear(hid, hid))
        self.cond = nn.Linear(dc, hid)
        self.mods = nn.ModuleList([nn.Linear(hid, 3 * hid) for _ in range(n_blocks)])
        self.lns = nn.ModuleList([nn.LayerNorm(hid, elementwise_affine=False) for _ in range(n_blocks)])
        self.mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(hid, 2 * hid), nn.GELU(), nn.Linear(2 * hid, hid)) for _ in range(n_blocks)]
        )
        self.ln_out = nn.LayerNorm(hid)
        self.out = nn.Linear(hid, dz)

    @staticmethod
    def sinus(tau: torch.Tensor, dim: int = 128) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=tau.device, dtype=torch.float32) / half)
        a = tau.float()[..., None] * freqs
        return torch.cat([a.sin(), a.cos()], -1)

    def forward_F(self, x_in: torch.Tensor, cn: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Raw preconditioned network F(c_in * x, c_noise, h)."""
        tau = 1000.0 * cn.float()
        t_feat = self.sinus(tau).to(self.temb[0].weight.dtype)
        e = self.temb(t_feat) + self.cond(c)
        h = self.inp(x_in.to(self.inp.weight.dtype))
        for mod, ln, mlp in zip(self.mods, self.lns, self.mlps):
            sc, sh, g = mod(F.gelu(e)).chunk(3, -1)
            h = h + g * mlp(ln(h) * (1 + sc) + sh)
        return self.out(self.ln_out(h))

    def forward_both(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (D_out, F_out) where D_out = c_skip * x + c_out * F_out (float32)."""
        sigma_f = sigma.float()
        cs = c_skip(sigma_f, sigma_data=self.sigma_data)[..., None]
        co = c_out(sigma_f, sigma_data=self.sigma_data)[..., None]
        ci = c_in(sigma_f, sigma_data=self.sigma_data)[..., None]
        cn = c_noise(sigma_f)
        x_in = ci * x.float()
        f_out = self.forward_F(x_in, cn, c)
        d_out = cs * x.float() + co * f_out.float()
        return d_out, f_out

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Clean next-code estimate D(x, sigma, h) without latent_norm."""
        d_out, _ = self.forward_both(x, sigma, c)
        return d_out
