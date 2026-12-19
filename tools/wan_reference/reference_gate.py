# SPDX-License-Identifier: Apache-2.0
# Derived from diffusers 0.43.0 (423ab905): autoencoder_kl_wan.py:1199-1217 (unclamped decoder).
"""Run with tools/wan_reference/.venv/bin/python; dependencies are pinned beside this file."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Final, Literal, TypedDict, assert_never, get_args
from unittest.mock import patch

import torch
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanTransformer3DModel
from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
from transformers import UMT5Config, UMT5EncoderModel

import shims

type Carrier = Literal["umt5", "wan-dit", "wan-vae", "wan-step", "wan"]
type Json = str | int | float | bool | None | list[Json] | dict[str, Json]
type CarrierFn = Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]
type Input = torch.Tensor | shims.ConvCache | shims.RowIndex | Sequence[shims.RowIndex] | int | CarrierFn
type Weight = torch.Tensor | list[torch.Tensor] | SimpleNamespace
REPO: Final = Path(__file__).resolve().parents[2]
THRESHOLD: Final = 1e-4


class GateError(Exception):
    """A carrier cannot be compared with its reference."""


@dataclass(frozen=True, slots=True)
class CarrierFiles:
    source: Path
    config: Path
    arch: Path


@dataclass(frozen=True, slots=True)
class Options:
    carrier: Carrier
    seed: int
    small_magnitude: bool
    perturb: Literal["eps"] | None


@dataclass(frozen=True, slots=True)
class Comparison:
    """Named pairs of (DSL output, reference output) to check at one tolerance."""

    outputs: Mapping[str, tuple[torch.Tensor, torch.Tensor]]
    threshold: float = THRESHOLD


type Check = Callable[[CarrierFiles, Options], Comparison]
# Todos 3–6 register the per-carrier comparisons; an unregistered carrier fails.
CHECKS: Final[dict[Carrier, Check]] = {}


def resolve_files(carrier: Carrier, repo: Path = REPO) -> CarrierFiles:
    """Prefer the compiled tree per file, falling back to the draft tree."""
    compiled, draft = repo / "crates/models/arch", repo / "tools/wan_reference"

    def resolve(relative: str) -> Path:
        candidate = compiled / relative
        return (candidate if candidate.is_file() else draft / relative).resolve()

    return CarrierFiles(
        resolve(f"dsl/{carrier}.py"),
        resolve(f"configs/{carrier}/{carrier}-parity-tiny.json"),
        resolve(f"configs/{carrier}/arch.json"),
    )


def read_json(path: Path) -> dict[str, Json]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise GateError(f"Expected a JSON object in {path}")
    return data


def aliased_bounds(config: Mapping[str, Json], arch_path: Path) -> dict[str, Json]:
    """Config values under the carrier's DSL names; an explicit standard name wins."""
    bounds = dict(config)
    for dsl_name, checkpoint_name in read_json(arch_path).get("config_aliases", {}).items():
        if dsl_name not in bounds and checkpoint_name in bounds:
            bounds[dsl_name] = bounds[checkpoint_name]
    return bounds


@contextmanager
def cpu_reference_precision() -> Iterator[None]:
    """Keep diffusers' Wan RoPE construction on its f64 path on every CPU host."""
    with patch.object(torch.backends.mps, "is_available", return_value=False):
        yield


def build_reference(
    carrier: Carrier, config_path: Path, seed: int
) -> UMT5EncoderModel | WanTransformer3DModel | AutoencoderKLWan | FlowMatchEulerDiscreteScheduler:
    """Instantiate seeded random weights locally, without changing the caller's RNG."""
    config = read_json(config_path)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        match carrier:
            case "umt5":
                return UMT5EncoderModel(UMT5Config(**config)).float().eval()
            case "wan-dit":
                with cpu_reference_precision():
                    return WanTransformer3DModel.from_config(config).float().eval()
            case "wan-vae":
                with cpu_reference_precision():
                    return AutoencoderKLWan.from_config(config).float().eval()
            case "wan-step" | "wan":
                return FlowMatchEulerDiscreteScheduler.from_config(config)
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class WeightBinding:
    name: str
    layers: int | None = None
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None


def map_weights(
    model: torch.nn.Module, arch_path: Path, bindings: Sequence[WeightBinding]
) -> Mapping[str, Weight]:
    """Resolve DSL names forward to the state dict; materialize dotted DSL attributes."""
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    layout = arch.get("safetensors_layout", {})
    renames = arch.get("weight_leaf_renames", {})
    top_level = arch.get("top_level_weights", ())
    root = layout.get("root", "")
    subpath = layout.get("layered_subpath", "")
    state = model.state_dict()
    weights = SimpleNamespace()

    def read(binding: WeightBinding, key: str) -> torch.Tensor:
        if key in state:  # bare parameter, e.g. DiT scale_shift_table
            value = state[key]
        elif f"{key}.gamma" in state:  # VAE channel gain as a row
            value = state[f"{key}.gamma"].flatten()
        else:
            if (value := state.get(f"{key}.weight")) is None:
                raise GateError(f"No reference weight for {binding.name!r} at {key!r}")
            if isinstance(model.get_submodule(key), torch.nn.Linear):
                value = value.T
        if binding.transform is not None:
            value = binding.transform(value)
        value = value.detach()
        if (bias := state.get(f"{key}.bias")) is not None:
            value.bias = bias
        return value

    for binding in bindings:
        disk = re.sub(r"_(\d+)(?=\.|$)", r".\1", binding.name)
        for leaf in sorted(renames, key=len, reverse=True):
            disk = re.sub(rf"(?<![^.]){re.escape(leaf)}(?=\.|$)", lambda _: renames[leaf], disk)
        path = binding.name.split(".")
        node = weights
        for segment in path[:-1]:
            if not hasattr(node, segment):
                setattr(node, segment, SimpleNamespace())
            node = getattr(node, segment)
        if binding.layers is None:
            key = disk if not root or disk in top_level else f"{root}.{disk}"
            value: torch.Tensor | list[torch.Tensor] = read(binding, key)
        else:
            prefix = ".".join(part for part in (root, subpath) if part)
            prefix = f"{prefix}." if prefix else ""
            value = [read(binding, f"{prefix}{i}.{disk}") for i in range(binding.layers)]
        setattr(node, path[-1], value)
    return vars(weights)


@dataclass(frozen=True, slots=True)
class Bindings:
    bounds: Mapping[str, float | int]
    weights: Mapping[str, Weight]
    inputs: Mapping[str, Input]


def load_carrier(source: Path, bindings: Bindings, *, perturb: Literal["eps"] | None = None) -> CarrierFn:
    """Load the declared entry point through the shared shims, isolating each carrier's state."""
    bounds = bindings.bounds
    eps = bounds.get("layer_norm_eps", 1e-6) + (1e-5 if perturb == "eps" else 0)

    @contextmanager
    def shim_state() -> Iterator[None]:
        previous = shims.STATE.copy()
        try:
            shims.STATE.clear()
            shims.STATE.update(rms_eps=eps, heads=bounds.get("num_attention_heads", 1))
            yield
        finally:
            shims.STATE.clear()
            shims.STATE.update(previous)

    with shim_state():
        env = shims.make_env(bounds, bindings.weights, bindings.inputs)
        env.update(
            forward=shims.oracle.forward, tensor_forward=shims.oracle.forward, pipeline=shims.oracle.forward
        )
        shims.run_carrier(source.read_text(encoding="utf-8"), env, name=str(source.with_suffix("")))
    entry: CarrierFn = env["wan_t2v" if source.stem == "wan" else source.stem.replace("-", "_")]

    def run(*args: Input) -> torch.Tensor | tuple[torch.Tensor, ...]:
        with shim_state():
            return entry(*args)

    return run


def decode_unclamped(vae: AutoencoderKLWan, z: torch.Tensor) -> torch.Tensor:
    """The tiny untiled Wan decoder, before _decode clamps; z is already denormalized."""
    vae.clear_cache()
    try:
        chunks = [
            vae.decoder(frame, feat_cache=vae._feat_map, feat_idx=[0], first_chunk=i == 0)
            for i, frame in enumerate(vae.post_quant_conv(z).split(1, dim=2))
        ]
        out = torch.cat(chunks, dim=2)
        patch = vae.config.patch_size
        return unpatchify(out, patch_size=patch) if patch is not None else out
    finally:
        vae.clear_cache()


def relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """IS-1: max absolute error divided by max reference magnitude per tensor."""
    if actual.shape != reference.shape or actual.numel() == 0:
        raise GateError(f"Cannot compare output shapes {tuple(actual.shape)} and {tuple(reference.shape)}")
    a, b = actual.double(), reference.double()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return math.inf
    error, scale = (a - b).abs().max().item(), b.abs().max().item()
    return error / scale if scale else (math.inf if error else 0.0)


UMT5_TOKENS: Final = 70  # Past the relative-bucket boundaries: 8 exact buckets, the log term to 128.
SMALL_MAGNITUDE_SCALE: Final = 1e-2  # Seeded N(0,1) embeddings reach mean(x²) ≈ 1e-4, so eps shows.


def umt5_weight_bindings(layers: int) -> tuple[WeightBinding, ...]:
    return (
        WeightBinding("shared"),
        WeightBinding("attn_norm", layers=layers),
        WeightBinding("attn.q", layers=layers),
        WeightBinding("attn.k", layers=layers),
        WeightBinding("attn.v", layers=layers),
        WeightBinding("attn.o", layers=layers),
        WeightBinding("attn.relative_attention_bias", layers=layers),
        WeightBinding("ff_norm", layers=layers),
        WeightBinding("ff.gate", layers=layers),
        WeightBinding("ff.up", layers=layers),
        WeightBinding("ff.down", layers=layers),
        WeightBinding("final_layer_norm"),
    )


def _umt5_check(files: CarrierFiles, options: Options) -> Comparison:
    """IS-1 for the text encoder: the DSL's [T, D] rows vs transformers' [1, T, D]."""
    config = read_json(files.config)
    model = build_reference("umt5", files.config, options.seed)
    if options.small_magnitude:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(SMALL_MAGNITUDE_SCALE)
    weights = map_weights(model, files.arch, umt5_weight_bindings(int(config["num_layers"])))
    bounds = aliased_bounds(config, files.arch)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options.seed)
        ids = torch.randint(0, int(config["vocab_size"]), (UMT5_TOKENS,))
    carrier = load_carrier(files.source, Bindings(bounds, weights, {}), perturb=options.perturb)
    expected = model(input_ids=ids.unsqueeze(0)).last_hidden_state[0]
    return Comparison({"last_hidden_state": (carrier(ids), expected)})


CHECKS["umt5"] = _umt5_check


class GateReport(TypedDict, total=False):
    carrier: Carrier
    source: str
    rel_err: float | None
    threshold: float
    error: str
    output_errors: dict[str, float | None]
    compared: dict[str, dict[str, Json]]


def evaluate(files: CarrierFiles, options: Options, check: Check | None) -> tuple[GateReport, bool]:
    """Compare actual carrier outputs, or report why no comparison could be made."""
    report = GateReport(carrier=options.carrier, source=str(files.source), rel_err=None, threshold=THRESHOLD)
    try:
        for path in (files.source, files.config, files.arch):
            if not path.is_file():
                raise GateError(f"Carrier {options.carrier!r} is not present yet: missing {path}")
        if check is None:
            raise GateError(f"No reference comparison registered for {options.carrier!r}")
        with torch.inference_mode(), torch.device("cpu"):
            comparison = check(files, options)
            errors = {name: relative_error(*pair) for name, pair in comparison.outputs.items()}
            report["compared"] = {
                name: {"shape": list(actual.shape), "numel": actual.numel()}
                for name, (actual, _) in comparison.outputs.items()
            }
        if not errors:
            raise GateError("No outputs were compared")
        worst = max(errors.values())
        report["rel_err"] = worst if math.isfinite(worst) else None
        report["threshold"] = comparison.threshold
        report["output_errors"] = {name: err if math.isfinite(err) else None for name, err in errors.items()}
        return report, math.isfinite(worst) and worst <= comparison.threshold
    except (GateError, OSError, ValueError, RuntimeError, SyntaxError) as exc:
        report["error"] = str(exc)
        return report, False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--carrier", required=True, choices=get_args(Carrier.__value__))
    parser.add_argument("--seed", type=int, default=1770)
    parser.add_argument("--small-magnitude", action="store_true")
    parser.add_argument("--perturb", choices=("eps",))
    options = Options(**vars(parser.parse_args()))
    report, passed = evaluate(resolve_files(options.carrier), options, CHECKS.get(options.carrier))
    print(json.dumps({**report, "pass": passed}, allow_nan=False))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
