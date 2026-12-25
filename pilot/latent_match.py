"""Latent matching (option 3, user-approved 2026-12-24), shared by the grid world model and Memory Maze.

- Encoder output z and predicted latent z-hat both pass through LayerNorm WITHOUT learnable scale or shift
  (`latent_norm`), so they live on the same unit-scale sphere-like shell.
- z-hat = latent_norm(Linear(h_t)) (`LatentHead`).
- Loss: lambda * mean over latent dims of (z-hat - stopgrad(z_next))^2 (`latent_match_loss`), on teacher-forced and
  rollout targets alike; z_next is the online encoder's latent of the real next frame. lambda = 0 keeps the
  normalisation but adds no latent loss ("LayerNorm, no latent loss").
- `gap_stats`: the z-hat vs z gap (cosine, L2) used for the lambda sweep's gap check.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def latent_norm(dz: int) -> nn.LayerNorm:
    """LayerNorm without learnable scale or shift."""
    return nn.LayerNorm(dz, elementwise_affine=False)


class LatentHead(nn.Module):
    """Predictor features h [..., dm] -> z-hat [..., dz] = LayerNorm_noaffine(Linear(h))."""

    def __init__(self, dm: int, dz: int):
        super().__init__()
        self.proj = nn.Linear(dm, dz)
        self.norm = latent_norm(dz)

    def forward(self, h):
        return self.norm(self.proj(h))


def latent_match_loss(zhat, z_next):
    """Mean over latent dims and positions of (z-hat - sg(z_next))^2, in float32. Returns the unweighted loss."""
    return F.mse_loss(zhat.float(), z_next.detach().float())


@torch.no_grad()
def gap_stats(zhat, z):
    """zhat, z [..., dz] for the same frames. Cosine and L2 between them, and L2 between unrelated frames' z."""
    zf, zh = z.reshape(-1, z.shape[-1]).float(), zhat.reshape(-1, zhat.shape[-1]).float()
    perm = torch.randperm(zf.shape[0], generator=torch.Generator().manual_seed(1)).to(zf.device)
    return {"cos_zhat_z": F.cosine_similarity(zh, zf, dim=-1).mean().item(),
            "l2_zhat_z": (zh - zf).norm(dim=-1).mean().item(),
            "l2_z_different_frames": (zf - zf[perm]).norm(dim=-1).mean().item(),
            "cos_z_different_frames": F.cosine_similarity(zf, zf[perm], dim=-1).mean().item()}
