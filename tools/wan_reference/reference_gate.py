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
import tables

type Carrier = Literal["umt5", "wan-dit", "wan-vae", "wan-step", "wan"]
type Json = str | int | float | bool | None | list[Json] | dict[str, Json]
type CarrierFn = Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]
type Input = torch.Tensor | shims.ConvCache | shims.RowIndex | Sequence[shims.RowIndex] | int | CarrierFn
type Weight = torch.Tensor | list[torch.Tensor] | SimpleNamespace
type Record = tuple[str, str, bool]  # (value name, the op's own dtype before coercion, cast-flag)
REPO: Final = Path(__file__).resolve().parents[2]
THRESHOLD: Final = 1e-4
MIXED_THRESHOLD: Final = 1e-3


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
    mixed: bool = False
    rope_pairing: Literal["interleaved", "halves"] = "interleaved"
    adaln_elem: Literal["f32", "bf16"] = "f32"
    elem_flip: Literal["t_freq", "time_embedder"] | None = None
    no_zero_past: bool = False


@dataclass(frozen=True, slots=True)
class Comparison:
    """Named pairs of (DSL output, reference output) to check at one tolerance."""

    outputs: Mapping[str, tuple[torch.Tensor, torch.Tensor]]
    threshold: float = THRESHOLD
    dtype_checks: Mapping[str, Json] | None = None
    notes: Mapping[str, Json] | None = None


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
    """Config values under the carrier's DSL names (an explicit standard name wins),
    plus the arch's `params`: each `{name, from | expr | value}` stated over them."""
    bounds = dict(config)
    arch = read_json(arch_path)
    for dsl_name, checkpoint_name in arch.get("config_aliases", {}).items():
        if dsl_name not in bounds and checkpoint_name in bounds:
            bounds[dsl_name] = bounds[checkpoint_name]
    for param in arch.get("params", []):
        if "value" in param:
            bounds[param["name"]] = param["value"]
        elif "from" in param:
            bounds[param["name"]] = bounds[param["from"]]
        else:
            bounds[param["name"]] = plain_arithmetic(param["expr"], bounds, f"param {param['name']!r}")
    return bounds


def plain_arithmetic(expression: Json, bounds: Mapping[str, Json], what: str) -> Json:
    """A config-only arithmetic expression over bound values — no calls, no dots."""
    if not isinstance(expression, str) or not re.fullmatch(r"[\w\s+*/-]+", expression):
        raise GateError(f"{what} is not plain arithmetic: {expression!r}")
    return eval(expression, {"__builtins__": {}}, dict(bounds))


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


class Layered(list):
    """A per-layer weight that also carries its per-layer biases: the carrier's
    `w[layer]` and `w.bias[layer]` call forms (#1769 §3.2)."""

    @property
    def bias(self) -> list[torch.Tensor | None]:
        return [getattr(tensor, "bias", None) for tensor in self]


def renamed_state_path(name: str, renames: Mapping[str, Json]) -> str:
    """A DSL weight name as its state_dict path under the layout root: digit-
    suffixed segments split, leaf renames applied whole-segment."""
    disk = re.sub(r"_(\d+)(?=\.|$)", r".\1", name)
    for leaf in sorted(renames, key=len, reverse=True):
        disk = re.sub(rf"(?<![^.]){re.escape(leaf)}(?=\.|$)", lambda _: renames[leaf], disk)
    return disk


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
        disk = renamed_state_path(binding.name, renames)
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
            value = Layered(read(binding, f"{prefix}{i}.{disk}") for i in range(binding.layers))
        setattr(node, path[-1], value)
    return vars(weights)


@dataclass(frozen=True, slots=True)
class Bindings:
    bounds: Mapping[str, float | int]
    weights: Mapping[str, Weight]
    inputs: Mapping[str, Input]


def load_carrier(
    source: Path,
    bindings: Bindings,
    *,
    perturb: Literal["eps"] | None = None,
    elements: Mapping[str, str] | None = None,
    overrides: Mapping[str, object] | None = None,
) -> CarrierFn:
    """Load the declared entry point through the shared shims, isolating each carrier's state.

    `elements` is the arch.json per-value map: inputs are coerced to their declared
    elements at call time; `overrides` swaps named env ops (the negative controls).
    The returned callable carries the env's per-name records as `.records` when the
    element-aware mode is on."""
    bounds = bindings.bounds
    eps = bounds.get("layer_norm_eps", 1e-6) + (1e-5 if perturb == "eps" else 0)
    eps_by_width = bounds.get("layer_norm_eps_by_width")

    @contextmanager
    def shim_state() -> Iterator[None]:
        previous = shims.STATE.copy()
        try:
            state = {"rms_eps": eps, "heads": bounds.get("num_attention_heads", 1)}
            if isinstance(eps_by_width, Mapping):
                # The VAE's eps is per width (arch.json `layer_norm_eps_by_width`);
                # the perturbation bump rides every width, so --perturb eps stays a
                # visible negative control. Carriers without the table are unchanged.
                state["rms_eps_by_width"] = {
                    int(width): value + (1e-5 if perturb == "eps" else 0)
                    for width, value in eps_by_width.items()
                }
            shims.STATE.clear()
            shims.STATE.update(state)
            yield
        finally:
            shims.STATE.clear()
            shims.STATE.update(previous)

    with shim_state():
        env = shims.make_env(bounds, bindings.weights, bindings.inputs, elements=elements)
        env.update(
            forward=shims.oracle.forward, tensor_forward=shims.oracle.forward, pipeline=shims.oracle.forward
        )
        if overrides is not None:
            env.update(overrides)
        shims.run_carrier(source.read_text(encoding="utf-8"), env, name=str(source.with_suffix("")))
    entry: CarrierFn = env["wan_t2v" if source.stem == "wan" else source.stem.replace("-", "_")]
    arg_names = entry.__code__.co_varnames[: entry.__code__.co_argcount]
    records = env.get("_records")

    def run(*args: Input) -> torch.Tensor | tuple[torch.Tensor, ...]:
        with shim_state():
            if elements is not None:
                args = tuple(
                    shims.declared_value(arg, elements[name]) if name in elements else arg
                    for name, arg in zip(arg_names, args)
                )
                if isinstance(records, list):
                    # The inputs are values too: record each at the element the env
                    # executed it, so a narrowed input declaration is a named failure.
                    records.extend(
                        (name, str(getattr(arg, "dtype", type(arg).__name__)), False)
                        for name, arg in zip(arg_names, args)
                        if name in elements
                    )
            return entry(*args)

    run.records = records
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


WAN_DIT_FRAMES: Final = 3
WAN_DIT_GRID: Final = (3, 5)  # A 6x10 latent: 45 patch rows, not a power of two.
WAN_DIT_TEXT_TOKENS: Final = 20  # S != N.
WAN_DIT_TIMESTEP: Final = 500.0
ADALN_ELEMENT_NAMES: Final = (
    "mod", "shift1", "scale1", "gate1", "shift2", "scale2", "gate2", "shift", "scale",
    "scale_shift_table", "scale_shift_table_out",
)


def patch_rows(x: torch.Tensor, patch: tuple[int, ...]) -> torch.Tensor:
    """[B, C, F, H, W] as [F/p_t · H/p_h · W/p_w, p_t·p_h·p_w·C] rows in (f, h', w')
    order, columns (p_t, p_h, p_w, channel) — proj_out's layout, which the model's
    patchify and unpatchify both preserve (transformer_wan.py:726-727)."""
    batch, channels, frames, height, width = x.shape
    p_t, p_h, p_w = (int(p) for p in patch)
    return (
        x.view(batch, channels, frames // p_t, p_t, height // p_h, p_h, width // p_w, p_w)
        .permute(0, 2, 4, 6, 3, 5, 7, 1)
        .reshape(frames // p_t * (height // p_h) * (width // p_w), -1)
    )


def patch_weight(w: torch.Tensor) -> torch.Tensor:
    """Conv weight [N, C, p_t, p_h, p_w] as a gemm weight with its rows reordered
    to (p_t, p_h, p_w, channel), matching patch_rows' columns."""
    return w.permute(2, 3, 4, 1, 0).reshape(-1, w.shape[0])


def rotate_halves(q: torch.Tensor, k: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The NeoX half pairing (vision_rope_2d.metal:59) — the negative control for
    `--rope-pairing`; Wan rotates adjacent pairs (transformer_wan.py:109-118)."""
    cos, sin = torch.cos(freqs), torch.sin(freqs)

    def turn(t):
        rows, width = t.shape
        heads = width // (2 * freqs.shape[1])
        a, b = t.view(rows, heads, 2, freqs.shape[1]).unbind(2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        return torch.cat([a * c - b * s, a * s + b * c], dim=-1).reshape(rows, width).to(t.dtype)

    return turn(q), turn(k)


def to_mixed_reference(model: WanTransformer3DModel) -> WanTransformer3DModel:
    """The --mixed reference, by diffusers' own dtype policy: model.to(torch.bfloat16),
    then the loader's keep-in-fp32 rule applied to the model's own
    `_keep_in_fp32_modules` — a floating parameter whose dotted name holds a
    segment of that list stays f32, everything else takes the cast dtype
    (diffusers models/model_loading_utils.py:235-246, reached from
    ModelMixin.from_pretrained's keep_in_fp32_modules plumbing at
    models/modeling_utils.py:1198-1214, 1478-1480). Non-persistent buffers
    (Wan's rope cos/sin) never enter the state dict, so a load never rounds
    them: restore them as built. The forward's own f32 islands (`temb.float()`,
    the FP32LayerNorms over `x.float()`) are in the math either way."""
    keep = model._keep_in_fp32_modules
    keep = keep if isinstance(keep, list) else [keep]
    islands = {
        name: value.clone()
        for name, value in model.named_parameters()
        if torch.is_floating_point(value) and any(segment in keep for segment in name.split("."))
    }
    buffers = [
        (module, name, buffer.clone())
        for _, module in model.named_modules()
        for name, buffer in module.named_buffers(recurse=False)
        if name in module._non_persistent_buffers_set
    ]
    model.to(torch.bfloat16)
    for name, value in islands.items():
        model.get_parameter(name).data = value
    for module, name, buffer in buffers:
        module._buffers[name] = buffer
    return model


def wan_dit_weight_bindings(layers: int) -> tuple[WeightBinding, ...]:
    return (
        WeightBinding("time_embedder.linear_in"),
        WeightBinding("time_embedder.linear_out"),
        WeightBinding("time_proj"),
        WeightBinding("text_embedder.linear_in"),
        WeightBinding("text_embedder.linear_out"),
        WeightBinding("patch_embedding", transform=patch_weight),
        WeightBinding("scale_shift_table", layers=layers, transform=lambda w: w.flatten()),
        WeightBinding("attn1.to_q", layers=layers),
        WeightBinding("attn1.to_k", layers=layers),
        WeightBinding("attn1.to_v", layers=layers),
        WeightBinding("attn1.to_out", layers=layers),
        WeightBinding("attn1.norm_q", layers=layers),
        WeightBinding("attn1.norm_k", layers=layers),
        WeightBinding("norm2", layers=layers),
        WeightBinding("attn2.to_q", layers=layers),
        WeightBinding("attn2.to_k", layers=layers),
        WeightBinding("attn2.to_v", layers=layers),
        WeightBinding("attn2.to_out", layers=layers),
        WeightBinding("attn2.norm_q", layers=layers),
        WeightBinding("attn2.norm_k", layers=layers),
        WeightBinding("ffn.proj_in", layers=layers),
        WeightBinding("ffn.proj_out", layers=layers),
        WeightBinding("scale_shift_table_out", transform=lambda w: w.flatten()),
        WeightBinding("proj_out"),
    )


def wan_dit_dtype_checks(records: Sequence[Record], layers: int) -> dict[str, Json]:
    """The --mixed element contract off the env's per-name records: the t_freq
    input, the first time-embedder gemm's call-time input, the time-embedder
    weights and every adaLN value and pre-cast norm output f32, the
    time-embedder outputs f32 before temb's single narrowing, every post-cast
    norm and residual bf16, the carried x and the velocity bf16. Each record is
    the op's own dtype (before declared-element coercion), and the cast counts
    are exact — a missing cast is a failure, never a silent pass: 3·layers + 1
    norm cast pairs, 2·layers gated-residual casts, 1 + layers carried-x
    assignments, one temb narrowing."""

    # shortcut: dtype checks cover named values and the first time-embedder gemm input; a cast inserted inside the DSL between named values is not detected. Upgrade when #1770 open point 3's element rule lands and the compiler states elements per op.

    def check(names: tuple[str, ...], cast_result: bool, expected: int, dtype: str) -> dict[str, Json]:
        selected = [r for r in records if r[0] in names and r[2] == cast_result]
        failures = [f"{name} is {op_dtype}" for name, op_dtype, _ in selected if op_dtype != dtype]
        if len(selected) != expected:
            failures.append(f"expected {expected} records, found {len(selected)}")
        return {"ok": not failures, "checked": len(selected), "expected": expected, "failures": failures}

    adaln = ("mod", "shift1", "scale1", "gate1", "shift2", "scale2", "gate2", "shift", "scale")
    adaLN_rows = [r for r in records if r[0] in adaln]
    return {
        "adaLN_rows_float32": {
            "ok": all(op_dtype == str(torch.float32) for _, op_dtype, _ in adaLN_rows) and bool(adaLN_rows),
            "checked": len(adaLN_rows),
            "failures": [f"{name} is {op_dtype}" for name, op_dtype, _ in adaLN_rows if op_dtype != str(torch.float32)],
        },
        "temb_bfloat16_after_cast": check(("temb",), True, 1, str(torch.bfloat16)),
        "t_freq_float32": check(("t_freq",), False, 1, str(torch.float32)),
        "time_embedder_gemm_input_float32": check(("time_embedder_gemm_input",), False, 1, str(torch.float32)),
        "time_embedder_weights_float32": check(("time_embedder",), False, 1, str(torch.float32)),
        "temb_float32_before_cast": check(("temb",), False, 2, str(torch.float32)),
        "pre_cast_norm_outputs_float32": check(("n",), False, 3 * layers + 1, str(torch.float32)),
        "post_cast_norms_bfloat16": check(("n",), True, 3 * layers + 1, str(torch.bfloat16)),
        "residual_results_bfloat16_after_cast": check(("x",), True, 2 * layers, str(torch.bfloat16)),
        "carried_x_bfloat16": check(("x",), False, 1 + layers, str(torch.bfloat16)),
        "velocity_bfloat16": check(("velocity",), False, 1, str(torch.bfloat16)),
    }


def _wan_dit_check(files: CarrierFiles, options: Options) -> Comparison:
    """IS-1 for the denoiser: the DSL's [N, patch·C] velocity rows against
    WanTransformer3DModel's output un-patchified to the same layout. --mixed runs
    the reference as model.to(torch.bfloat16) and checks the element contract
    off the env's records at the 1e-3 mixed threshold; --rope-pairing halves,
    --adaln-elem bf16 and --elem-flip are the negative controls."""
    if options.adaln_elem != "f32" and not options.mixed:
        raise GateError("--adaln-elem needs --mixed (it flips the adaLN element declarations)")
    if options.elem_flip is not None and not options.mixed:
        raise GateError("--elem-flip needs --mixed (it flips one element declaration for the run)")
    config = read_json(files.config)
    model = build_reference("wan-dit", files.config, options.seed)
    if options.small_magnitude:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(SMALL_MAGNITUDE_SCALE)
    reference = to_mixed_reference(model) if options.mixed else model
    weights = map_weights(reference, files.arch, wan_dit_weight_bindings(int(config["num_layers"])))
    bounds = aliased_bounds(config, files.arch)
    patch = tuple(int(p) for p in config["patch_size"])
    grid_h, grid_w = WAN_DIT_GRID
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options.seed)
        latent = torch.randn(
            1, int(config["in_channels"]), WAN_DIT_FRAMES, grid_h * patch[1], grid_w * patch[2]
        )
        text = torch.randn(1, WAN_DIT_TEXT_TOKENS, int(config["text_dim"]))
    if options.mixed:
        latent, text = latent.to(torch.bfloat16), text.to(torch.bfloat16)
    t_freq = tables.t_freq(WAN_DIT_TIMESTEP, int(config["freq_dim"]))
    freqs = tables.rope_angles(WAN_DIT_FRAMES, grid_h, grid_w, int(config["attention_head_dim"]))
    elements = read_json(files.arch).get("elements") if options.mixed else None
    if elements is not None and options.adaln_elem != "f32":
        elements = {**elements, **{name: options.adaln_elem for name in ADALN_ELEMENT_NAMES}}
    if elements is not None and options.elem_flip is not None:
        # A literal one-key manifest edit: only the named declaration flips, exactly
        # as editing arch.json would; every other declaration stays as written.
        elements = {**elements, options.elem_flip: "bf16"}
    overrides = None if options.mixed else {"bf16": torch.float32}  # The fp32 parity run's activation element.
    if options.rope_pairing == "halves":
        overrides = {**(overrides or {}), "rotate": rotate_halves}
    carrier = load_carrier(
        files.source,
        Bindings(bounds, weights, {}),
        perturb=options.perturb,
        elements=elements,
        overrides=overrides,
    )
    velocity = carrier(patch_rows(latent, patch), text[0], t_freq, freqs)
    expected = reference(
        hidden_states=latent,
        timestep=torch.tensor([WAN_DIT_TIMESTEP]),
        encoder_hidden_states=text,
    ).sample
    dtype_checks = wan_dit_dtype_checks(carrier.records, int(config["num_layers"])) if options.mixed else None
    threshold = MIXED_THRESHOLD if options.mixed else THRESHOLD
    return Comparison({"velocity": (velocity, patch_rows(expected, patch))}, threshold, dtype_checks)


CHECKS["wan-dit"] = _wan_dit_check


WAN_VAE_LATENT_FRAMES: Final = 5  # 17 video frames: latent frame 3 is the doublers' first steady-state read.
WAN_VAE_LATENT_GRID: Final = (6, 10)  # 15 patch rows, then 60/240/960-row stages — none a multiple of 256.
WAN_VAE_PATCH: Final = (1, 2, 2)  # The DiT's latent patch: the decoder keeps proj_out's row layout.
WAN_VAE_TARGET_MAX_ABS: Final = 2.0  # The fixture's scaled reference peak, beyond [-1, 1] so a clamp anywhere shows.


def conv_weight_as_gemm(w: torch.Tensor) -> torch.Tensor:
    """A 1x1(x1) conv weight, stored [N, C·kt·kh·kw], as a gemm weight in [K, N]
    orientation — the transpose the load owns."""
    return w.reshape(w.shape[0], -1).t()


def resample_weight_as_conv3d(w: torch.Tensor) -> torch.Tensor:
    """The upsampler's stored Conv2d weight [N, C, 3, 3] as a (1, 3, 3)-tap
    conv3d weight [N, C, 1, 3, 3]."""
    return w.unsqueeze(2)


def wan_vae_weight_bindings() -> tuple[WeightBinding, ...]:
    resnets = (
        "mid0", "mid1",
        "up0.res0", "up0.res1", "up0.res2",
        "up1.res0", "up1.res1", "up1.res2",
        "up2.res0", "up2.res1", "up2.res2",
        "up3.res0", "up3.res1", "up3.res2",
    )
    bindings = [WeightBinding("post_quant_conv", transform=conv_weight_as_gemm)]
    for resnet in resnets:
        bindings += (
            WeightBinding(f"{resnet}.norm1"),
            WeightBinding(f"{resnet}.conv1"),
            WeightBinding(f"{resnet}.norm2"),
            WeightBinding(f"{resnet}.conv2"),
        )
    bindings += (
        WeightBinding("conv_in"),
        WeightBinding("mid_attn.norm"),
        WeightBinding("mid_attn.to_qkv", transform=conv_weight_as_gemm),
        WeightBinding("mid_attn.proj", transform=conv_weight_as_gemm),
        WeightBinding("up1.res0.shortcut", transform=conv_weight_as_gemm),
        WeightBinding("upa.time_conv"),
        WeightBinding("upa.resample", transform=resample_weight_as_conv3d),
        WeightBinding("upb.time_conv"),
        WeightBinding("upb.resample", transform=resample_weight_as_conv3d),
        WeightBinding("upc.resample", transform=resample_weight_as_conv3d),
        WeightBinding("norm_out"),
        WeightBinding("conv_out"),
    )
    return tuple(bindings)


def validate_weights_manifest(model: torch.nn.Module, files: CarrierFiles, bounds: Mapping[str, Json]) -> None:
    """weights.json states every weight's STORED checkpoint shape — rank 5
    [N, C, kt, kh, kw] for the 3D convs, rank 4 [N, C, kh, kw] for the five 2D
    ones, the norms' gamma as held — while the load-time transforms (the 1x1
    gemm transposes, the resample unsqueeze, the gamma flatten) live in the
    gate's bindings. A bound weight left undeclared, a declared name the
    carrier never reads, a name that resolves to no state_dict tensor, or a
    shape that differs fails the gate by name."""
    manifest = read_json(files.config.parent / "weights.json")
    declared = {name for name in manifest if name != "_comment"}
    bound = {binding.name for binding in wan_vae_weight_bindings()}
    if missing := bound - declared:
        raise GateError(f"weights.json is missing bound weights: {sorted(missing)}")
    if unused := declared - bound:
        raise GateError(f"weights.json declares weights the carrier never reads: {sorted(unused)}")
    arch = read_json(files.arch)
    renames = arch.get("weight_leaf_renames", {})
    root = arch.get("safetensors_layout", {}).get("root", "")
    top_level = arch.get("top_level_weights", ())
    state = model.state_dict()
    for name in sorted(declared):
        disk = renamed_state_path(name, renames)
        key = disk if not root or disk in top_level else f"{root}.{disk}"
        if key in state:
            stored = state[key]
        elif f"{key}.gamma" in state:
            stored = state[f"{key}.gamma"]
        elif f"{key}.weight" in state:
            stored = state[f"{key}.weight"]
        else:
            raise GateError(f"weights.json declares {name!r}, but the reference has no weight at {key!r}")
        shape = tuple(
            entry if isinstance(entry, int) else plain_arithmetic(entry, bounds, f"weights.json {name!r}")
            for entry in manifest[name]
        )
        if tuple(stored.shape) != shape:
            raise GateError(
                f"weights.json declares {name!r} as {shape}, but the checkpoint stores {tuple(stored.shape)} at {key!r}"
            )


def build_tables(arch: Mapping[str, Json], bounds: Mapping[str, Json]) -> dict[str, Input]:
    """The carrier's named tables from arch.json's `tables` rows: each names a
    tables.py builder whose arguments are bound values."""
    built: dict[str, Input] = {}
    for name, spec in arch.get("tables", {}).items():
        builder = getattr(tables, str(spec["builder"]))
        args = tuple(bounds[arg] if isinstance(arg, str) else arg for arg in spec["args"])
        built[name] = builder(*args)
    return built


def video_rows(video: torch.Tensor) -> torch.Tensor:
    """`[1, C, T, H, W]` frames as `[T·H·W, C]` rows in (t, h, w) order."""
    return video[0].permute(1, 2, 3, 0).reshape(-1, video.shape[1])


def _wan_vae_check(files: CarrierFiles, options: Options) -> Comparison:
    """IS-1 for the decoder: the DSL's per-frame rows, one latent frame per call
    over one ConvCache, against decode_unclamped. Two clips decode through the
    same cache: zeroing between them is what makes the second pass — --no-zero-past
    skips it, and the second clip reads the first's frames. The fixture's conv_out
    is scaled so the unclamped reference peaks beyond [-1, 1] (asserted), so a
    clamp anywhere in the DSL path changes values."""
    config = read_json(files.config)
    model = build_reference("wan-vae", files.config, options.seed)
    bounds = aliased_bounds(config, files.arch)
    validate_weights_manifest(model, files, bounds)
    if options.small_magnitude:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(SMALL_MAGNITUDE_SCALE)
    mean = torch.tensor(config["latents_mean"], dtype=torch.float32).view(1, int(config["z_dim"]), 1, 1, 1)
    std = 1.0 / torch.tensor(config["latents_std"], dtype=torch.float32).view(1, int(config["z_dim"]), 1, 1, 1)
    h0, w0 = WAN_VAE_LATENT_GRID
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options.seed)
        first_latent = torch.randn(1, int(config["z_dim"]), WAN_VAE_LATENT_FRAMES, h0, w0)
        second_latent = torch.randn(1, int(config["z_dim"]), WAN_VAE_LATENT_FRAMES, h0, w0)

    def denorm(z: torch.Tensor) -> torch.Tensor:
        # pipeline_wan.py:664-672: divide by the reciprocal, then add the mean.
        return z / std + mean

    # The decoder is exactly linear in conv_out (its last op), so one probe decode
    # fixes the scale that lifts the reference past the clamp range.
    probe = decode_unclamped(model, denorm(first_latent))
    scale = WAN_VAE_TARGET_MAX_ABS / probe.abs().max().item()
    if not (math.isfinite(scale) and scale > 0.0):
        raise GateError(f"The tiny VAE probe decoded to nothing usable: max|x| = {probe.abs().max().item()}")
    with torch.no_grad():
        model.decoder.conv_out.weight.mul_(scale)
        model.decoder.conv_out.bias.mul_(scale)

    expected = {
        "frames": decode_unclamped(model, denorm(first_latent)),
        "second_clip_frames": decode_unclamped(model, denorm(second_latent)),
    }
    max_abs = max(video.abs().max().item() for video in expected.values())
    if not max_abs > 1.0:
        raise GateError(f"The tiny VAE fixture stayed inside [-1, 1]: max|x| = {max_abs}")

    weights = map_weights(model, files.arch, wan_vae_weight_bindings())
    inputs = build_tables(read_json(files.arch), bounds)
    carrier = load_carrier(files.source, Bindings(bounds, weights, inputs), perturb=options.perturb)
    past = shims.ConvCache()
    outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, latent, zero_past in (
        ("frames", first_latent, True),
        ("second_clip_frames", second_latent, not options.no_zero_past),
    ):
        if zero_past:
            past.zero()
        frames = [
            carrier(patch_rows(latent[:, :, i : i + 1], WAN_VAE_PATCH), past, i)
            for i in range(WAN_VAE_LATENT_FRAMES)
        ]
        outputs[name] = (torch.cat(frames, dim=0), video_rows(expected[name]))
    return Comparison(outputs, notes={"max_abs": max_abs})


CHECKS["wan-vae"] = _wan_vae_check


class GateReport(TypedDict, total=False):
    carrier: Carrier
    source: str
    rel_err: float | None
    threshold: float
    error: str
    output_errors: dict[str, float | None]
    compared: dict[str, dict[str, Json]]
    notes: dict[str, Json]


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
        if comparison.dtype_checks is not None:
            report["dtype_checks"] = dict(comparison.dtype_checks)
        if comparison.notes is not None:
            report["notes"] = dict(comparison.notes)
        dtype_ok = all(check.get("ok") for check in (comparison.dtype_checks or {}).values())
        return report, math.isfinite(worst) and worst <= comparison.threshold and dtype_ok
    except (GateError, OSError, ValueError, RuntimeError, SyntaxError) as exc:
        report["error"] = str(exc)
        return report, False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--carrier", required=True, choices=get_args(Carrier.__value__))
    parser.add_argument("--seed", type=int, default=1770)
    parser.add_argument("--small-magnitude", action="store_true")
    parser.add_argument("--perturb", choices=("eps",))
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--rope-pairing", choices=("interleaved", "halves"), default="interleaved")
    parser.add_argument("--adaln-elem", choices=("f32", "bf16"), default="f32")
    parser.add_argument("--elem-flip", choices=("t_freq", "time_embedder"))
    parser.add_argument("--no-zero-past", action="store_true")
    options = Options(**vars(parser.parse_args()))
    report, passed = evaluate(resolve_files(options.carrier), options, CHECKS.get(options.carrier))
    print(json.dumps({**report, "pass": passed}, allow_nan=False))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
