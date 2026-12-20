# SPDX-License-Identifier: Apache-2.0
# Derived from diffusers 0.43.0 (423ab905): scheduling_flow_match_euler_discrete.py:127-143,283-391,507-526;
# embeddings.py:27-78,885-949; transformer_wan.py:309-328,355-416; autoencoder_kl_wan.py:273-316.
# VAE latent patch order: #1769 §3.4.
"""Config-only tables for the Wan DSL carriers."""

import math
from collections.abc import Sequence

import numpy as np
import torch

from shims import RowIndex


def sigmas(num_steps: int, shift: float) -> torch.Tensor:
    """Static FlowMatchEuler schedule with diffusers' 1,000 training steps."""
    # Only the endpoints of the fp32 training table feed set_timesteps.
    init = torch.tensor([1000, 1], dtype=torch.float32, device="cpu") / 1000
    sigma_max, sigma_min = (shift * init / (1 + (shift - 1) * init)).tolist()
    s = np.linspace(sigma_max * 1000, sigma_min * 1000, num_steps, dtype=np.float64) / 1000
    shifted = (shift * s / (1 + (shift - 1) * s)).astype(np.float32)
    return torch.from_numpy(np.append(shifted, np.float32(0)))


def dt(sigmas: torch.Tensor) -> torch.Tensor:
    """One Euler update coefficient per step, including the last step to zero."""
    return sigmas[1:] - sigmas[:-1]


def t_freq(t: torch.Tensor | float, freq_dim: int = 256) -> torch.Tensor:
    """Wan's cosine-first fp32 timestep rows for a scalar or a vector of steps."""
    steps = torch.as_tensor(t, dtype=torch.float32, device="cpu").reshape(-1)
    half = freq_dim // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device="cpu")
    angles = steps[:, None] * (exponent / half).exp()
    embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return torch.nn.functional.pad(embedding, (0, freq_dim % 2))


def t_freq_steps(num_steps: int, shift: float, freq_dim: int = 256) -> torch.Tensor:
    """The pipeline's per-step t_freq table: one [1, freq_dim] row per step at
    the scheduler's own timestep t = 1000·σ[s]
    (scheduling_flow_match_euler_discrete.py:367), so `t_freq[step]` is the
    denoiser's declared [1, freq_dim] input."""
    return t_freq(sigmas(num_steps, shift)[:-1] * 1000.0, freq_dim).unsqueeze(1)


def dt_rows(num_steps: int, shift: float, width: int) -> torch.Tensor:
    """The pipeline's per-step dt table: one broadcast [1, width] row per step
    holding σ[s+1] − σ[s] — #1770's proof design materializes the broadcast
    row, so `dt[step]` is the step carrier's declared [1, width] input."""
    steps = dt(sigmas(num_steps, shift))
    return steps[:, None, None].expand(-1, 1, width).contiguous()


def rope_angles(frames: int, h: int, w: int, head_dim: int) -> torch.Tensor:
    """One fp32 angle per adjacent pair, in (frame, height, width) patch row order."""
    spatial_dim = 2 * (head_dim // 6)
    dims = (head_dim - 2 * spatial_dim, spatial_dim, spatial_dim)
    coords = torch.cartesian_prod(*(torch.arange(n, device="cpu") for n in (frames, h, w)))
    angles = []
    for axis, dim in enumerate(dims):
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim))
        angles.append(torch.outer(coords[:, axis], inv_freq))
    return torch.cat(angles, dim=-1).float()


def unpatch_index(h: int, w: int, patch: tuple[int, int] = (2, 2)) -> RowIndex:
    """One latent frame: (patch_y, patch_x, dy, dx) rows to (y, x) raster rows."""
    ph, pw = patch
    if h % ph or w % pw:
        msg = f"latent grid {(h, w)} must be divisible by patch {patch}"
        raise ValueError(msg)
    return RowIndex(
        h * w,
        tuple(
            ((y // ph) * (w // pw) + x // pw) * ph * pw + (y % ph) * pw + x % pw
            for y in range(h)
            for x in range(w)
        ),
    )


def _frames2x_index(h: int, w: int) -> RowIndex:
    """(row, phase) after splitting a 2C row to (phase, row) for one input frame."""
    rows = h * w
    return RowIndex(2 * rows, tuple(2 * r + phase for phase in range(2) for r in range(rows)))


def _up2x_index(h: int, w: int) -> RowIndex:
    """Nearest 2x raster upsample of one frame."""
    return RowIndex(h * w, tuple((y // 2) * w + x // 2 for y in range(2 * h) for x in range(2 * w)))


# One builder per table name: the doublers share one (phase, row) gather and
# the upsamplers one nearest-2x gather, each over that site's input grid.
frames2x_index_a = frames2x_index_b = _frames2x_index
up2x_index_a = up2x_index_b = up2x_index_c = _up2x_index


def latents_mean(mean: Sequence[float]) -> torch.Tensor:
    """The VAE de-normalization shift, one [1, z_dim] row from config.latents_mean."""
    return torch.tensor(mean, dtype=torch.float32).reshape(1, -1)


def latents_std(std: Sequence[float]) -> torch.Tensor:
    """The VAE de-normalization scale, one [1, z_dim] row holding config.latents_std
    itself — the RECIPROCAL of pipeline_wan.py:669's
    `latents_std = 1.0 / tensor(config.latents_std)`, which the pipeline divides
    by at :672 (`latents / latents_std + latents_mean`, i.e. a multiply by
    config.latents_std); the DSL multiplies (`row_mul(x, latents_std)`), so the
    table the carrier multiplies by is 1/(1/config.latents_std) = config.latents_std."""
    return torch.tensor(std, dtype=torch.float32).reshape(1, -1)

