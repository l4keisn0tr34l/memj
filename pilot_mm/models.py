"""Memory Maze world model: DreamerV2-style image encoder / decoder around the grid study's predictors.

The predictors (A window, B/Bc/Bh/D/E retrieval, C full history, G GRU) are the grid classes from pilot/models.py,
unchanged, with three grid-specific parts swapped (pilot/ is never edited for Memory Maze):
  - token embedding: latent (256-d) + action (6) + continuous pose (MMTokenEmbed below) instead of grid
    row/column/heading embeddings;
  - mem_z: Linear(256, 192) instead of Linear(128, 192);
  - 25 log-scale age buckets (PILOT_N_AGE=25, set before pilot.models is imported).
Latent matching uses the shared module pilot/latent_match.py (LayerNorm without affine on z and z-hat; loss).
"""
from __future__ import annotations

import os
import sys

if "pilot.models" in sys.modules:
    assert sys.modules["pilot.models"].N_AGE == 25, "pilot.models was imported before PILOT_N_AGE=25 was set"
os.environ["PILOT_N_AGE"] = "25"

import math  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pilot import models as gm  # noqa: E402
from pilot.latent_match import LatentHead, latent_norm  # noqa: E402

assert gm.N_AGE == 25
DZ = 256
DM = gm.DM            # 192, as on the grid
N_ACTIONS = 6
MAZE = 9.0            # 9x9 layout; agent_pos in [0, 9] tile units
VARIANTS = ("A", "B", "C", "D", "E", "G", "Bc", "Bh", "Geom")


class MMEncoder(nn.Module):
    """DreamerV2 image encoder: 4 conv 4x4 stride 2 (32-64-128-256, ELU), 64 -> 31 -> 14 -> 6 -> 2, then
    Linear(1024, 256) and LayerNorm without affine (latent matching). 0.95M parameters. Trainable."""

    def __init__(self, dz=DZ, depth=32):
        super().__init__()
        c = [3, depth, 2 * depth, 4 * depth, 8 * depth]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(c[i], c[i + 1], 4, stride=2), nn.ELU()]
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(8 * depth * 2 * 2, dz)
        self.out_norm = latent_norm(dz)

    def forward(self, img):
        """img [..., 64, 64, 3] uint8 -> z [..., dz]. Pixels scaled to [-0.5, 0.5]."""
        sh = img.shape[:-3]
        x = img.reshape(-1, 64, 64, 3).permute(0, 3, 1, 2).float()
        x = x / 255.0 - 0.5
        return self.out_norm(self.fc(self.conv(x).flatten(1))).reshape(*sh, -1)


class MMDecoder(nn.Module):
    """DreamerV2 image decoder: Linear(256, 1024) -> 1x1 -> transposed convs k5,k5,k6,k6 stride 2
    (128-64-32-3, ELU): 1 -> 5 -> 13 -> 30 -> 64. 3.8M parameters. Output = mean pixel in [0, 1] (+0.5 offset)."""

    def __init__(self, dz=DZ, depth=32):
        super().__init__()
        self.fc = nn.Linear(dz, 32 * depth)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(32 * depth, 4 * depth, 5, stride=2), nn.ELU(),
            nn.ConvTranspose2d(4 * depth, 2 * depth, 5, stride=2), nn.ELU(),
            nn.ConvTranspose2d(2 * depth, depth, 6, stride=2), nn.ELU(),
            nn.ConvTranspose2d(depth, 3, 6, stride=2))

    def forward(self, z):
        sh = z.shape[:-1]
        x = self.fc(z.reshape(-1, z.shape[-1]))[:, :, None, None]
        return (self.deconv(x) + 0.5).permute(0, 2, 3, 1).reshape(*sh, 64, 64, 3)


def image_mse(pred, img):
    """pred [..., 64,64,3] float (pixels in [0,1]), img uint8 -> MSE, mean over pixels and channels."""
    return F.mse_loss(pred.float(), img.float() / 255.0)


def pose_features(P):
    """P [..., 4] = (x, y, dx, dy) -> [..., 28]: sin/cos of x and y at periods 18, 9, 4.5, 2.25, 1.125, 0.5625
    tiles, plus (dx, dy, cos 2a, sin 2a)."""
    P = P.float()
    xy = P[..., :2]
    f = (2 * math.pi / (2 * MAZE)) * (2.0 ** torch.arange(6, device=P.device, dtype=torch.float32))
    ang = xy[..., :, None] * f                                        # [...,2,6]
    four = torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)          # [...,24]
    dx, dy = P[..., 2], P[..., 3]
    return torch.cat([four, torch.stack([dx, dy, dx * dx - dy * dy, 2 * dx * dy], -1)], -1)


class MMTokenEmbed(nn.Module):
    """Token for step i: z_i + action a_i + pose(agent_pos_i, agent_dir_i). Same interface as pilot.models.TokenEmbed
    (attributes z, a and method pose), so the grid predictors use it unchanged."""

    def __init__(self, dz=DZ, dm=DM):
        super().__init__()
        self.z = nn.Linear(dz, dm)
        self.a = nn.Embedding(N_ACTIONS, dm)
        self.p = nn.Sequential(nn.Linear(28, dm), nn.GELU(), nn.Linear(dm, dm))

    def pose(self, P):
        return self.p(pose_features(P))

    def forward(self, H, A, P):
        return self.z(H) + self.a(A.long()) + self.pose(P)


def build_predictor(variant, W=16, k=8):
    assert variant in VARIANTS, variant
    pred = gm.build_predictor("D" if variant == "Geom" else variant, W, k)
    pred.emb = MMTokenEmbed()
    if hasattr(pred, "mem_z"):
        pred.mem_z = nn.Linear(DZ, DM)
    if hasattr(pred, "age"):
        assert pred.age.num_embeddings == 25
    return pred


class MMWorldModel(nn.Module):
    """Encoder -> predictor -> z-hat head (LayerNorm, no affine) -> image decoder. lm = latent-matching weight."""
    arch = "dec"

    def __init__(self, variant="A", W=16, k=8, lm=0.0):
        super().__init__()
        assert lm is not None and lm >= 0
        self.variant, self.W, self.k, self.lm = variant, W, k, lm
        self.encoder = MMEncoder()
        self.predictor = build_predictor(variant, W, k)
        self.head = LatentHead(DM, DZ)
        self.decoder = MMDecoder()

    def predict(self, H, A, P, t, oracle_idx=None, gen=None):
        h, info = self.predictor.features(H, A, P, t, oracle_idx, gen)
        return self.head(h), h, info


def param_count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def param_report(model):
    return {"encoder": param_count(model.encoder), "predictor": param_count(model.predictor),
            "head": param_count(model.head), "decoder": param_count(model.decoder), "total_trainable": param_count(model)}
