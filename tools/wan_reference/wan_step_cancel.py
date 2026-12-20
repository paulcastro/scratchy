# SPDX-License-Identifier: Apache-2.0
"""The #1770 wan_step cancellation constructions (plan todo 11).

Cancellation rows make the two valid f32 references of the wan_step proof
diverge in raw bits, which is what an ulp bound cannot cover: the latent
is set to -fl32(dt·velocity) per element with a product that rounds in
f32, so the separate reference is exactly +0 while the fused one keeps
different bits — a nonzero rounding residual where normal-range products
round, and only the zero's sign where they cannot. At step 0 every
normal-range product is exact, but the tiniest velocities multiply dt
into f32's subnormal range; those products round, and their cancellation
residuals sit below the smallest subnormal (2^-149), rounding to a
signed zero.
"""

from __future__ import annotations

import numpy as np
import torch


def residual_products_possible(dt_row: torch.Tensor) -> bool:
    """True when normal-range cancellation rows can keep a nonzero f32
    residual: the widest bf16 significand (255/128) times every column's
    dt rounds in f32. That product bounds every normal-range product from
    above, so if it is exact no normal-range product rounds, and when it
    rounds the perturbation — which escalates to this same widest
    significand — can force every lane to; the signed-zero pool covers
    every other dt (step 0: its dt cancels to a 16-bit odd part, so no
    normal-range product can round)."""
    probe = torch.tensor(255 / 128, dtype=torch.float32)
    exact = (probe * dt_row).double() == probe.double() * dt_row.double()
    return bool(exact.logical_not().all())


def signed_zero_pool(dt_row: torch.Tensor) -> torch.Tensor:
    """Every bf16 velocity whose cancellation at this dt row diverges in raw
    bits. An exhaustive scan of all 65,536 encodings keeps those whose f32
    product is finite but rounds and whose fused reference keeps different
    bits than the separate one (the IEEE +0 of x − x): the rounding
    residual is below f32's smallest subnormal, so only the zero's sign
    survives."""
    bits = torch.from_numpy(np.arange(65536, dtype=np.uint16))
    values = bits.view(torch.bfloat16)
    widened = values.float()[:, None]
    product = widened * dt_row
    fused = (-product.double() + widened.double() * dt_row.double()).float()
    eligible = (
        torch.isfinite(widened).all(dim=1)
        & torch.isfinite(product).all(dim=1)
        & (fused.view(torch.int32) != 0).all(dim=1)
    )
    return values[eligible]


def _force_inexact_product(velocity_rows: torch.Tensor, dt_row: torch.Tensor) -> None:
    """Perturb the bf16 mantissa wherever fl32(dt·v) is exact: first the low
    bit, then the full 7-bit mantissa — an odd full mantissa times dt's odd
    part stays above f32's 24-bit precision, which is the precondition
    checked before this runs."""
    for mask in (0b1, 0b1111111):
        exact = (velocity_rows.float() * dt_row).double() == velocity_rows.double() * dt_row.double()
        if not exact.any():
            return
        velocity_rows.view(torch.uint16).numpy()[exact.numpy()] |= mask
    exact = (velocity_rows.float() * dt_row).double() == velocity_rows.double() * dt_row.double()
    if exact.any():
        msg = "the residual precondition said these products round, but none do"
        raise AssertionError(msg)


def make_cancellation(velocity: torch.Tensor, latent: torch.Tensor, dt_row: torch.Tensor,
                      rows: int, shuffle_seed: int) -> None:
    """Turn rows [0:rows) of the seeded inputs into cancellation rows. The
    perturbation keeps a nonzero residual; where no normal-range product
    can round, the velocities are a seeded, bit-distinct selection from the
    signed-zero pool and the two references differ only in the zero's
    sign."""
    block = velocity[:rows]
    if residual_products_possible(dt_row):
        _force_inexact_product(block, dt_row)
    else:
        pool = signed_zero_pool(dt_row)
        if len(pool) < rows:
            msg = f"only {len(pool)} signed-zero cancellation velocities; need {rows}"
            raise AssertionError(msg)
        order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(shuffle_seed))
        shuffled = pool[order]
        offsets = (torch.arange(rows)[:, None] + torch.arange(block.shape[1])[None, :]) % len(pool)
        block.copy_(shuffled[offsets])
    latent[:rows] = -(block.float() * dt_row)
