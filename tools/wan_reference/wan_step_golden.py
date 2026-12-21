# SPDX-License-Identifier: Apache-2.0
# Derived from diffusers 0.43.0 (423ab905):
# schedulers/scheduling_flow_match_euler_discrete.py:493-526 — the f32 update
# `prev_sample = sample + dt * model_output` (:520) over the f32-widened sample
# (:493), and the cast back to the model output's dtype at :526.
"""Reference data for the #1770 `wan_step` proof (plan todo 11, GAP-7).

`wan_step` is the flow-match Euler update `latent' = latent + dt·velocity`:
three declared row inputs — bf16 velocity `[N, 64]`, f32 latent `[N, 64]`,
f32 dt `[1, 64]` broadcast across the row — and no weights. This generator
writes seeded fixtures plus their references as raw little-endian `.bin`
files and one `manifest.json` per N (shapes, dtypes, sigmas, versions,
sha256 per file); the design, layout and commands live in
`WAN_STEP_PROOF.md`. The `.bin` outputs are never committed; they default
to `$TMPDIR/wan-step-golden`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Final

import diffusers
import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

import tables
import wan_step_cancel

NUM_STEPS: Final = 50
SHIFT: Final = 3.0
WIDTH: Final = 64
CANCELLATION_ROWS: Final = 64
COLUMNWISE_N: Final = 1950
COLUMNWISE: Final = -1  # the supplementary case's pseudo-step: seeded dt, no scheduler

_DTYPE_NAMES: Final = {torch.bfloat16: "bfloat16", torch.float32: "float32"}
_LE_DTYPES: Final = {"bfloat16": "<u2", "float32": "<f4"}


def build_scheduler() -> FlowMatchEulerDiscreteScheduler:
    """A fresh 50-step scheduler; each fixture case uses its own."""
    scheduler = FlowMatchEulerDiscreteScheduler(shift=SHIFT)
    scheduler.set_timesteps(NUM_STEPS)
    return scheduler


def _seed_for(seed: int, n: int, step: int, slot: int) -> int:
    """One generator seed per (n, step, slot), so every fixture re-derives.

    Slots: 0 velocity, 1 latent, 2 the columnwise case's dt row,
    3 the step-0 signed-zero pool shuffle.
    """
    return seed + slot * 100_000_007 + n * 10_007 + step


def _randn(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator)


def fma_reference(latent: torch.Tensor, dt_row: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    """latent + dt·v rounded once to f32. The f64 product is exact (24 + 8 bits);
    only the f64 sum can round, and rounding it again to f32 is double rounding
    exactly when that sum lands on an f32 halfway point - refused, never guessed."""
    a, b = latent.double(), dt_row.double() * velocity.double()
    s = a + b
    err = (a - (s - (s - a))) + (b - (s - a))  # two-sum: the f64 sum's rounding error
    out = s.float()
    gap = s - out.double()
    neighbour = torch.nextafter(out, torch.where(gap > 0, float("inf"), float("-inf")).float())
    halfway = (gap != 0) & (gap.abs() * 2 == (neighbour.double() - out.double()).abs())
    if ((err != 0) & halfway).any():
        msg = "the f64 multiply-add sits on an f32 halfway point; rounding it to f32 would double-round"
        raise AssertionError(msg)
    return out


def write_bin(tensor: torch.Tensor, path: Path) -> None:
    """Raw little-endian bytes of a contiguous CPU tensor (bf16 as uint16 bits)."""
    if tensor.dtype == torch.bfloat16:
        array = tensor.contiguous().view(torch.uint16).numpy().astype("<u2", copy=False)
    else:
        array = tensor.contiguous().numpy().astype("<f4", copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    array.tofile(path)


def read_bin(path: Path, dtype: str, shape: list[int]) -> torch.Tensor:
    """The tensor `write_bin` wrote; `dtype` is the manifest's dtype name."""
    array = np.fromfile(path, dtype=_LE_DTYPES[dtype])
    if dtype == "bfloat16":
        return torch.from_numpy(array.astype(np.uint16, copy=False)).view(torch.bfloat16).reshape(shape)
    return torch.from_numpy(array.astype(np.float32, copy=False)).reshape(shape)


def _step_case(n: int, step: int, seed: int, sigmas: torch.Tensor) -> tuple[dict, dict[str, torch.Tensor]]:
    """One scheduler fixture: seeded inputs, dt row, and the three references."""
    scheduler = build_scheduler()
    dt_row = tables.dt_rows(NUM_STEPS, SHIFT, WIDTH)[step]
    velocity = _randn((n, WIDTH), _seed_for(seed, n, step, 0)).to(torch.bfloat16)
    latent = _randn((n, WIDTH), _seed_for(seed, n, step, 1))
    wan_step_cancel.make_cancellation(velocity, latent, dt_row, CANCELLATION_ROWS,
                                     _seed_for(seed, n, step, 3))
    expected_separate = scheduler.step(velocity.float(), scheduler.timesteps[step], latent).prev_sample
    if not torch.equal(latent + velocity * dt_row, expected_separate):
        msg = "the broadcast-row update is not the scheduler's own result"
        raise AssertionError(msg)
    meta = {
        "step": step,
        "timestep": float(scheduler.timesteps[step]),
        "sigma": float(sigmas[step]),
        "sigma_next": float(sigmas[step + 1]),
        "cancellation_rows": CANCELLATION_ROWS,
    }
    tensors = {
        "velocity": velocity,
        "latent": latent,
        "dt": dt_row.contiguous(),
        "expected_separate": expected_separate,
        "expected_fma": fma_reference(latent, dt_row, velocity),
        "expected_bf16_product": latent + (velocity * dt_row).to(torch.bfloat16).float(),
    }
    return meta, tensors


def _columnwise_case(n: int, seed: int) -> tuple[dict, dict[str, torch.Tensor]]:
    """The supplementary N = 1950 case: 64 distinct seeded per-column dt
    values, with the per-column references and the first-only broadcast."""
    dt_seed = _seed_for(seed, n, COLUMNWISE, 2)
    dt_row = (torch.rand(WIDTH, generator=torch.Generator().manual_seed(dt_seed)) * 0.05 + 0.001).reshape(1, WIDTH)
    # An odd f32 mantissa keeps every column's product with any odd bf16
    # mantissa above f32 precision, so the cancellation rows always diverge.
    bits = dt_row.view(torch.int32)
    bits |= 1
    distinct = len(set(dt_row.flatten().tolist()))
    if distinct != WIDTH:
        msg = f"the columnwise dt row has {distinct} distinct values, needs {WIDTH}"
        raise AssertionError(msg)
    velocity = _randn((n, WIDTH), _seed_for(seed, n, COLUMNWISE, 0)).to(torch.bfloat16)
    latent = _randn((n, WIDTH), _seed_for(seed, n, COLUMNWISE, 1))
    wan_step_cancel.make_cancellation(velocity, latent, dt_row, CANCELLATION_ROWS,
                                     _seed_for(seed, n, COLUMNWISE, 3))
    meta = {"dt_distinct": distinct, "cancellation_rows": CANCELLATION_ROWS}
    tensors = {
        "velocity": velocity,
        "latent": latent,
        "dt": dt_row,
        "expected_columnwise_separate": latent + velocity * dt_row,
        "expected_columnwise_fma": fma_reference(latent, dt_row, velocity),
        "expected_first_only": latent + velocity.float() * dt_row[0, 0],
    }
    return meta, tensors


def _stats(separate: torch.Tensor, fma: torch.Tensor, rows: int) -> dict:
    """Per-case summary, after checking every cancellation row in raw bits."""
    if rows:
        sep_bits = separate[:rows].view(torch.int32)
        fma_bits = fma[:rows].view(torch.int32)
        if not torch.equal(sep_bits, torch.zeros_like(sep_bits)):
            msg = "a cancellation row's separate reference is not exactly +0"
            raise AssertionError(msg)
        if (sep_bits == fma_bits).any():
            msg = "a cancellation row lost its reference bit difference"
            raise AssertionError(msg)
    bits_differ = separate.view(torch.int32) != fma.view(torch.int32)
    return {
        "cancellation_rows": rows,
        "separate_ne_fma_rows": int(bits_differ.any(dim=1).sum()),
    }


def _write_case(case_dir: Path, tensors: dict[str, torch.Tensor]) -> dict:
    """Write one case's tensors and return its manifest file records."""
    files = {}
    for name, tensor in tensors.items():
        path = case_dir / f"{name}.bin"
        write_bin(tensor, path)
        files[f"{name}.bin"] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "dtype": _DTYPE_NAMES[tensor.dtype],
            "shape": list(tensor.shape),
            "bytes": path.stat().st_size,
        }
    return files


def _parse_steps(text: str) -> list[int]:
    steps = [int(part) for part in text.split(",")]
    for step in steps:
        if not 0 <= step < NUM_STEPS:
            msg = f"step {step} is outside the {NUM_STEPS}-step table"
            raise argparse.ArgumentTypeError(msg)
    return steps


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the wan_step reference data (#1770 proof, plan todo 11)."
    )
    # One or more row counts: `--n {1950,23296,32760}` under bash brace expansion
    # is a single invocation generating every size.
    parser.add_argument("--n", type=int, nargs="+", required=True,
                        help="row count(s) N (the reference sizes are 1950, 23296 and 32760)")
    parser.add_argument("--steps", type=_parse_steps, default="0,25,49",
                        help="comma-separated step indices into the 50-step table")
    parser.add_argument("--seed", type=int, default=1770,
                        help="base seed; per-case seeds derive from it deterministically")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (default $TMPDIR/wan-step-golden)")
    args = parser.parse_args(argv)
    if any(n < CANCELLATION_ROWS for n in args.n):
        parser.error(f"every --n must be at least {CANCELLATION_ROWS} (cancellation rows)")
    if args.out is None:
        args.out = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()) / "wan-step-golden"
    return args


def _generate_n(n: int, steps: list[int], seed: int, sigmas: torch.Tensor, out_dir: Path) -> dict:
    """One N's tree: its cases, its manifest, and its summary entry."""
    n_dir = out_dir / f"n{n}"
    cases = {}
    case_summaries = {}
    for step in steps:
        meta, tensors = _step_case(n, step, seed, sigmas)
        stats = _stats(tensors["expected_separate"], tensors["expected_fma"], meta["cancellation_rows"])
        name = f"steps/s{step:03d}"
        cases[name] = {**meta, "files": _write_case(n_dir / name, tensors)}
        case_summaries[name] = stats
    if n == COLUMNWISE_N:
        meta, tensors = _columnwise_case(n, seed)
        stats = _stats(
            tensors["expected_columnwise_separate"], tensors["expected_columnwise_fma"],
            meta["cancellation_rows"],
        )
        cases["columnwise"] = {**meta, "files": _write_case(n_dir / "columnwise", tensors)}
        case_summaries["columnwise"] = {"dt_distinct": meta["dt_distinct"], **stats}
    manifest = {
        "format": 1,
        "generator": "tools/wan_reference/wan_step_golden.py",
        "seed": seed,
        "n": n,
        "width": WIDTH,
        "num_steps": NUM_STEPS,
        "shift": SHIFT,
        "steps": steps,
        "sigmas": [float(sigma) for sigma in sigmas],
        "diffusers_version": diffusers.__version__,
        "torch_version": torch.__version__,
        "cases": cases,
    }
    (n_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "cases": case_summaries,
        "total_bytes": sum(
            record["bytes"] for case in cases.values() for record in case["files"].values()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    sigmas = tables.sigmas(NUM_STEPS, SHIFT)
    if not torch.equal(sigmas, build_scheduler().sigmas):
        msg = "tables.sigmas no longer matches the diffusers schedule at this pin"
        raise SystemExit(msg)
    summary = {"n": args.n, "seed": args.seed, "out_dir": str(args.out), "per_n": {}}
    for n in args.n:
        summary["per_n"][f"n{n}"] = _generate_n(n, args.steps, args.seed, sigmas, args.out)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
