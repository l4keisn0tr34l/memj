"""Q1WorldModel: Memory Maze world model with decoupled encoder/decoder and diff/det predictor head.

Import-order invariant: imports `pilot_mm.models` BEFORE `pilot.models` so `PILOT_N_AGE=25`
is set before `pilot.models` binds `N_AGE`.
"""
from __future__ import annotations

import torch.nn as nn

from pilot_mm.models import DM, DZ, MMDecoder, MMEncoder, build_predictor, image_mse, param_count  # noqa: F401
from pilot.latent_match import LatentHead, latent_norm

from .denoiser import EDMDenoiser

Q1_VARIANTS = ("A", "E", "C", "Geom", "D", "Bh")
Q1_MODES = ("diff", "det")


class Q1WorldModel(nn.Module):
    """Memory Maze Stage-1 world model supporting stochastic (`diff`) and deterministic (`det`) twins.

    Uses the exact `MMEncoder`, `MMDecoder`, and `build_predictor(variant, W, k)` from `pilot_mm.models`.
    - `mode="diff"`: `EDMDenoiser(dz=256, dc=192, hid=512, n_blocks=4)` on predictor context `h`.
    - `mode="det"`: `LatentHead(192, 256)` regression on predictor context `h`.
    """

    def __init__(self, variant: str = "A", mode: str = "diff", W: int = 16, k: int = 8):
        super().__init__()
        assert variant in Q1_VARIANTS, f"Unsupported variant {variant!r}; expected one of {Q1_VARIANTS}"
        assert mode in Q1_MODES, f"Unsupported mode {mode!r}; expected one of {Q1_MODES}"
        self.variant = variant
        self.mode = mode
        self.W = W
        self.k = k

        self.encoder = MMEncoder(dz=DZ)
        self.predictor = build_predictor(variant, W=W, k=k)
        self.decoder = MMDecoder(dz=DZ)
        self.z_norm = latent_norm(DZ)
        if mode == "diff":
            self.denoiser = EDMDenoiser(dz=DZ, dc=DM, hid=512, n_blocks=4)
        else:
            self.head = LatentHead(DM, DZ)


def param_report(model: Q1WorldModel) -> dict[str, int]:
    r = {
        "encoder": param_count(model.encoder),
        "predictor": param_count(model.predictor),
        "decoder": param_count(model.decoder),
    }
    if model.mode == "diff":
        r["denoiser"] = param_count(model.denoiser)
    else:
        r["head"] = param_count(model.head)
    r["total_trainable"] = param_count(model)
    return r
