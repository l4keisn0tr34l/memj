"""EDM preconditioning, log-normal noise sampling, Karras schedule, and Euler sampler.

Part of the Stage 1 Scoring-Code Freeze (`q1/edm.py`).

Fixed values (Spec v2 Section 1, DIAMOND/JEDI values from `diamond/config/trainer.yaml`,
with JEDI's `sigma_data = 1.0`):
  - sigma_data = 1.0
  - Training noise: ln(sigma) ~ N(-0.4, 1.2^2), clipped to [0.002, 20.0], no offset noise
  - Sampler schedule: sigma_max = 5.0, sigma_min = 0.002, rho = 7, n_steps = 3 (5 supported), S_churn = 0
  - Initial sampler state (Karras EDM Alg. 1 line 1): x_0 = sigma_max * eps, eps ~ N(0, I)
    (NOT DIAMOND diffusion_sampler.py:36's unscaled x_0 ~ N(0, I), which shrinks input variance 26x).
"""
from __future__ import annotations

import torch

SIGMA_DATA = 1.0
LOG_SIGMA_MEAN = -0.4
LOG_SIGMA_STD = 1.2
SIGMA_TRAIN_MIN = 0.002
SIGMA_TRAIN_MAX = 20.0

SIGMA_MAX = 5.0
SIGMA_MIN = 0.002
RHO = 7.0
DEFAULT_N_STEPS = 3
S_CHURN = 0.0
SIGMA_OFFSET_NOISE = 0.0


def c_skip(sigma: torch.Tensor, sigma_data: float = SIGMA_DATA) -> torch.Tensor:
    """c_skip(sigma) = sigma_data^2 / (sigma^2 + sigma_data^2); for sigma_data=1: 1 / (sigma^2 + 1)."""
    s = sigma.float()
    sd2 = float(sigma_data) ** 2
    return sd2 / (s * s + sd2)


def c_out(sigma: torch.Tensor, sigma_data: float = SIGMA_DATA) -> torch.Tensor:
    """c_out(sigma) = sigma * sigma_data / sqrt(sigma^2 + sigma_data^2); for sigma_data=1: sigma / sqrt(sigma^2 + 1)."""
    s = sigma.float()
    sd = float(sigma_data)
    return (s * sd) / torch.sqrt(s * s + sd * sd)


def c_in(sigma: torch.Tensor, sigma_data: float = SIGMA_DATA) -> torch.Tensor:
    """c_in(sigma) = 1 / sqrt(sigma^2 + sigma_data^2); for sigma_data=1: 1 / sqrt(sigma^2 + 1)."""
    s = sigma.float()
    sd2 = float(sigma_data) ** 2
    return torch.rsqrt(s * s + sd2)


def c_noise(sigma: torch.Tensor) -> torch.Tensor:
    """c_noise(sigma) = ln(sigma) / 4."""
    return torch.log(sigma.float()) / 4.0


def edm_loss_weight(sigma: torch.Tensor, sigma_data: float = SIGMA_DATA) -> torch.Tensor:
    """EDM loss weight lambda(sigma) = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2 = 1 / c_out(sigma)^2."""
    co = c_out(sigma, sigma_data=sigma_data)
    return 1.0 / (co * co)


def edm_target_F(
    z_clean: torch.Tensor,
    x_noisy: torch.Tensor,
    sigma: torch.Tensor,
    sigma_data: float = SIGMA_DATA,
) -> torch.Tensor:
    """Stable float32 EDM F-network target: (sg(z_clean) - c_skip * x_noisy) / c_out.

    Caller must pass detached z_clean; we also detach z_clean defensively here.
    """
    cs = c_skip(sigma, sigma_data=sigma_data)[..., None]
    co = c_out(sigma, sigma_data=sigma_data)[..., None]
    return (z_clean.detach().float() - cs * x_noisy.float()) / co


def sample_sigma(
    shape: tuple[int, ...],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw training noise levels ln(sigma) ~ N(-0.4, 1.2^2), clipped to [0.002, 20.0] in float32."""
    z = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    return torch.exp(LOG_SIGMA_MEAN + LOG_SIGMA_STD * z).clamp(SIGMA_TRAIN_MIN, SIGMA_TRAIN_MAX)


def karras_sigmas(
    n_steps: int = DEFAULT_N_STEPS,
    sigma_max: float = SIGMA_MAX,
    sigma_min: float = SIGMA_MIN,
    rho: float = RHO,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Karras EDM noise schedule of length n_steps + 1, starting at sigma_max and ending at 0.0."""
    assert n_steps >= 1, f"n_steps must be >= 1, got {n_steps}"
    lin = torch.linspace(0.0, 1.0, n_steps, dtype=torch.float32, device=device)
    inv_rho = 1.0 / float(rho)
    smax_r = float(sigma_max) ** inv_rho
    smin_r = float(sigma_min) ** inv_rho
    sigmas = (smax_r + lin * (smin_r - smax_r)) ** float(rho)
    return torch.cat([sigmas, torch.zeros(1, dtype=torch.float32, device=device)], dim=0)


def euler_sample(
    denoiser,
    h: torch.Tensor,
    n_steps: int = DEFAULT_N_STEPS,
    sigma_max: float = SIGMA_MAX,
    sigma_min: float = SIGMA_MIN,
    rho: float = RHO,
    eps: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Deterministic ODE Euler sampler (S_churn = 0, no offset noise) in float32.

    Initializes x_0 = sigma_max * eps with eps ~ N(0, I) (Karras EDM Alg. 1 line 1).
    Does NOT apply latent_norm; callers apply latent_norm before feeding back or decoding.
    """
    dz = denoiser.dz
    if eps is None:
        eps = torch.randn((*h.shape[:-1], dz), device=h.device, dtype=torch.float32, generator=generator)
    else:
        eps = eps.to(device=h.device, dtype=torch.float32)
    sigmas = karras_sigmas(n_steps=n_steps, sigma_max=sigma_max, sigma_min=sigma_min, rho=rho, device=h.device)
    x = sigmas[0] * eps
    for i in range(n_steps):
        s_cur = sigmas[i]
        s_next = sigmas[i + 1]
        sigma_t = torch.full(h.shape[:-1], float(s_cur.item()), device=h.device, dtype=torch.float32)
        denoised = denoiser(x, sigma_t, h).float()
        d = (x - denoised) / s_cur
        x = x + d * (s_next - s_cur)
    return x


def average_guess(
    denoiser,
    h: torch.Tensor,
    sigma_max: float = SIGMA_MAX,
) -> torch.Tensor:
    """Deterministic reading (a): single denoiser call at sigma_max with x = 0 (out-of-training-distribution).

    Does NOT apply latent_norm; callers apply latent_norm before feeding back or decoding.
    """
    x0 = torch.zeros((*h.shape[:-1], denoiser.dz), device=h.device, dtype=torch.float32)
    sigma_t = torch.full(h.shape[:-1], float(sigma_max), device=h.device, dtype=torch.float32)
    return denoiser(x0, sigma_t, h).float()
