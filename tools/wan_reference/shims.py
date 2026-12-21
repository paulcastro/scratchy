# SPDX-License-Identifier: Apache-2.0
# Derived from scratchy #1769 §4; diffusers 0.43.0 (423ab905) models/
# transformers/transformer_wan.py:98-100,104-115 (unflatten to heads; the nested
# `apply_rotary_emb` — the adjacent-pair rotation `rotate` runs), models/
# attention_dispatch.py:3821-3855 (the native backend the 3-argument `attention`
# mirrors: permute to heads, SDPA, back), models/autoencoders/autoencoder_kl_wan.py
# :135-177 (WanCausalConv3d — the causal pad and two-frame cache prepend
# `conv3d` and its ConvCache regions restate), :202-211 (WanRMS_norm, whose
# F.normalize·√D the per-width eps keys) and :273-294 (the decoder feat_cache
# "Rep" path the zeroed regions mirror), models/normalization.py:84-93
# (FP32LayerNorm, the f32 view `modulated_norm` runs); transformers 5.27.1
# (7c104998) models/umt5/modeling_umt5.py:209-210 (unscaled scores), :233-278
# (the bidirectional relative-position bucket) and :280-290 (compute_bias).
# The promoted rmsnorm matches torch 2.12.0 RMSNorm.forward (normalization.py:423-427),
# executed at the promoted dtype. The conv, pad and cast shims delegate to
# torch's own F.conv3d, F.pad and Tensor.to.
"""Torch shims for the Wan DSL carriers (#1769 §4), and the one env they run in.

The oracle `golden_gen_carrier.py` stays the source of the shared shims; this
file imports those by path and adds Wan's new ops. `attention` here shadows the
oracle's 3-argument form, which reads K at the query's row count.
"""

import ast
import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

_ORACLE_PATH = (
    Path(__file__).resolve().parents[2] / "backends" / "metal" / "crates" / "models" / "tests" / "golden_gen_carrier.py"
)
_spec = importlib.util.spec_from_file_location("golden_gen_carrier", _ORACLE_PATH)
oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracle)

# The live inherited bindings: `rmsnorm` runs under the per-width and promoted
# wrappers, and STATE is the shared shim state. Every other inherited op reaches
# the carriers only through the _ORACLE_SHIMS registry below.
rmsnorm = oracle.rmsnorm
STATE = oracle.STATE

_ORACLE_SHIMS = (
    "embed", "gemm", "rmsnorm", "mean", "sub", "add", "bias_add", "silu", "gelu",
    "split", "concat", "reshape", "scalar_weight_mul", "scalar",
)


def row_mul(x, r):
    return x * r


@dataclass(frozen=True)
class RowIndex:
    """DSL `RowIndex<R, S>`: one group's table of `S` source rows out of `R`."""

    rows_in: int
    table: tuple

    def __post_init__(self):
        assert all(0 <= i < self.rows_in for i in self.table), "index out of the group's rows"


def gather_rows(x, index):
    r = index.rows_in
    assert x.shape[0] % r == 0, f"{x.shape[0]} rows are not whole groups of {r}"
    groups = x.shape[0] // r
    table = torch.as_tensor(index.table, dtype=torch.long)
    rows = (torch.arange(groups).unsqueeze(1) * r + table.unsqueeze(0)).reshape(-1)
    return x[rows]


class ConvCache:
    """Clip-level conv state: one region per stateful `conv3d` call site.

    Each region holds that site's last two input frames, `[2, H, W, C]`, created
    zeroed on first use; a site no call has reached yet reads zeros, as
    diffusers' "Rep" path prepends zeros.
    """

    def __init__(self):
        self.regions = {}

    def zero(self):
        self.regions.clear()

    def site(self, k):
        return _Site(self, k)


@dataclass(frozen=True)
class _Site:
    cache: ConvCache
    k: int


def conv3d(x, w, grid, past=None):
    """x `[F·H·W, C]` in (f, h, w) row order; w as stored `[N, C, kt, kh, kw]`."""
    h, wd = (int(g) for g in grid)
    n, c, kt, kh, kw = w.shape
    assert x.shape[1] == c and x.shape[0] % (h * wd) == 0
    frames = x.shape[0] // (h * wd)
    v = x.view(frames, h, wd, c).permute(3, 0, 1, 2).unsqueeze(0)
    if past is None:
        assert kt == 1, "a conv with more than one time tap needs `past`"
        full = v
    else:
        region = past.cache.regions.get(past.k)
        if region is None:
            region = torch.zeros(2, h, wd, c, dtype=x.dtype)
        assert region.shape == (2, h, wd, c), f"site {past.k} changed shape"
        prev = region.permute(3, 0, 1, 2).unsqueeze(0)
        full = torch.cat([prev, v], dim=2)
        past.cache.regions[past.k] = full[0, :, -2:].permute(1, 2, 3, 0).clone()
        full = full[:, :, full.shape[2] - (frames + kt - 1):]
    full = F.pad(full, (kw // 2, kw // 2, kh // 2, kh // 2, 0, 0))
    out = F.conv3d(full, w)
    # `.contiguous()`: the permuted conv output is often view-compatible and
    # `reshape` then returns a transposed-stride view, which the DSL's own
    # `reshape` op (`x.view`) refuses; a kernel writes a row-major buffer.
    return out[0].permute(1, 2, 3, 0).reshape(-1, n).contiguous()


def rotate(q, k, freqs):
    """Adjacent-pair rotation (transformer_wan.py:104-115): pair (2i, 2i+1) turns by freqs[:, i]."""
    cos, sin = torch.cos(freqs), torch.sin(freqs)

    def turn(t):
        rows, width = t.shape
        heads = width // (2 * freqs.shape[1])
        tv = t.view(rows, heads, -1, 2)
        a, b = tv[..., 0], tv[..., 1]
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        return torch.stack([a * c - b * s, a * s + b * c], dim=-1).reshape(rows, width).to(t.dtype)

    return turn(q), turn(k)


def t5_bucket(relative, num_buckets=32, max_distance=128):
    """T5 bidirectional bucket of `j − i`, its log term in f64."""
    half = num_buckets // 2
    buckets = (relative > 0).long() * half
    dist = relative.abs()
    max_exact = half // 2
    large = max_exact + (
        torch.log(dist.double() / max_exact) / math.log(max_distance / max_exact) * (half - max_exact)
    ).long()
    large = torch.minimum(large, torch.full_like(large, half - 1))
    return buckets + torch.where(dist < max_exact, dist, large)


def _heads(q, k, v, heads):
    n, s = q.shape[0], k.shape[0]
    return (
        q.view(n, heads, -1).transpose(0, 1),
        k.view(s, heads, -1).transpose(0, 1),
        v.view(s, heads, -1).transpose(0, 1),
    )


def relative_bias_attention(q, k, v, bias):
    """umT5: unscaled scores plus `bias[bucket(j − i)][h]`, bidirectional."""
    heads = bias.shape[1]
    qh, kh, vh = _heads(q, k, v, heads)
    i = torch.arange(q.shape[0]).unsqueeze(1)
    j = torch.arange(k.shape[0]).unsqueeze(0)
    b = bias[t5_bucket(j - i)].permute(2, 0, 1)
    probs = torch.softmax(qh @ kh.transpose(1, 2) + b, dim=-1)
    return (probs @ vh).transpose(0, 1).reshape(q.shape[0], -1)


def attention(q, k, v, bias=None):
    """3 args: bidirectional, K and V at K's own rows and V at its own head
    width (Q rows N, K/V rows S, Vd independent of Q/K's head dim), scale
    1/sqrt(Q's head dim). 4 args: umT5's relative-bias attention. The
    3-argument form is diffusers' own dispatch (attention_dispatch.py's native
    backend): F.scaled_dot_product_attention over the [1, heads, rows, -1]
    permute, whose f32 softmax the Metal kernel will mirror; the output
    returns to the operands' dtype with V's width."""
    if bias is not None:
        return relative_bias_attention(q, k, v, bias)
    heads = STATE["heads"]

    def heads_view(t):
        return t.view(1, t.shape[0], heads, -1).permute(0, 2, 1, 3)

    out = F.scaled_dot_product_attention(query=heads_view(q), key=heads_view(k), value=heads_view(v))
    return out.permute(0, 2, 1, 3).reshape(q.shape[0], -1).to(q.dtype)


def cast(x, dtype):
    return x.to(dtype)


def per_width_rmsnorm(x, w):
    """The VAE's channel norm at its own width's eps: arch.json's
    `layer_norm_eps_by_width` (1e-24/D — F.normalize's 1e-12 floor over ‖x‖
    is D·eps, autoencoder_kl_wan.py:203-211) keys the eps by the normed
    width; a width the table omits keeps the single STATE["rms_eps"]. The
    same oracle shim runs underneath — only the eps varies per call."""
    table = STATE.get("rms_eps_by_width") or {}
    previous = STATE["rms_eps"]
    STATE["rms_eps"] = table.get(x.shape[-1], previous)
    try:
        return rmsnorm(x, w)
    finally:
        STATE["rms_eps"] = previous


_NEW_SHIMS = {
    "row_mul": row_mul, "gather_rows": gather_rows, "conv3d": conv3d, "rotate": rotate,
    "relative_bias_attention": relative_bias_attention, "attention": attention, "cast": cast,
    "RowIndex": RowIndex, "ConvCache": ConvCache, "f32": torch.float32, "bf16": torch.bfloat16,
}

# The declared element names the arch.json `elements` map uses.
ELEMENT_DTYPES = {"f32": torch.float32, "bf16": torch.bfloat16}


def declared_value(value, element):
    """A value at its declared element; anything without a dtype passes through.
    Per-layer lists, a weight's attached `.bias` and a nested weights namespace
    follow it."""
    if isinstance(value, list):
        return type(value)(declared_value(item, element) for item in value)
    if isinstance(value, SimpleNamespace):
        return SimpleNamespace(**{k: declared_value(v, element) for k, v in vars(value).items()})
    if isinstance(value, torch.Tensor):
        coerced = value.to(ELEMENT_DTYPES[element])
        bias = getattr(value, "bias", None)
        if bias is not None:
            coerced.bias = declared_value(bias, element)
        return coerced
    return value


def _declared(values, elements):
    """Every weight or input named in the elements map, cast to its declared element."""
    return {
        name: (declared_value(value, elements[name]) if name in elements else value)
        for name, value in values.items()
    }


def instrument_elements(carrier):
    """Rewrite `name = expr` to `name = __element__(expr, "name")` — and tuple
    targets likewise — so the env records each named value and executes it at its
    declared element. A `cast(...)` right-hand side passes a flag, so the records
    can tell a post-cast narrowing from a value the carrier computed itself."""
    tree = ast.parse(carrier)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            name = ast.Constant(target.id)
        elif isinstance(target, ast.Tuple):
            name = ast.Tuple([ast.Constant(e.id) for e in target.elts], ast.Load())
        else:
            continue
        cast_result = (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "cast"
        )
        node.value = ast.Call(
            func=ast.Name("__element__", ast.Load()),
            args=[node.value, name, ast.Constant(cast_result)],
            keywords=[],
        )
    return ast.unparse(ast.fix_missing_locations(tree))


def _is_weight_bias(bias, weight):
    """True when `bias` is `weight`'s `.bias`, with the same trailing index."""
    if isinstance(bias, ast.Attribute) and bias.attr == "bias":
        return ast.dump(bias.value) == ast.dump(weight)
    if (
        isinstance(bias, ast.Subscript)
        and isinstance(bias.value, ast.Attribute)
        and bias.value.attr == "bias"
        and isinstance(weight, ast.Subscript)
    ):
        return ast.dump(bias.value.value) == ast.dump(weight.value) and ast.dump(bias.slice) == ast.dump(weight.slice)
    return False


def fuse_gemm_bias(carrier):
    """Rewrite `bias_add(gemm(x, w), w.bias…)` to `gemm_bias(x, w)`. The fold
    absorbs the bias into the driving gemm (tape_folding.rs
    `a_matvecs_bias_scale_and_residual_add_fold_into_it`: a MatvecEpilogue), so
    the element-aware env executes the pair at the compiled kernel's granularity
    — one f32 accumulation and one rounding, as diffusers' own addmm."""
    tree = ast.parse(carrier)
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "bias_add"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Name)
            and node.args[0].func.id == "gemm"
            and len(node.args[0].args) == 2
            and _is_weight_bias(node.args[1], node.args[0].args[1])
        ):
            continue
        gemm_call = node.args[0]
        node.func = ast.Name("gemm_bias", ast.Load())
        node.args = gemm_call.args
    return ast.unparse(ast.fix_missing_locations(tree))


def fuse_modulated_norm(carrier):
    """Rewrite `bias_add(rmsnorm(sub(x, mean(x)), g), b)` to
    `modulated_norm(x, g, b)` — the fold's one-kernel centred norm with
    activation rows (tape_folding.rs:1755-1790), executed as diffusers'
    FP32LayerNorm over the f32 view with the rows as its affine parameters,
    so the kernel boundary matches the reference bit for bit."""
    tree = ast.parse(carrier)
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "bias_add"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Name)
            and node.args[0].func.id == "rmsnorm"
            and len(node.args[0].args) == 2
        ):
            continue
        rms_call = node.args[0]
        sub_call = rms_call.args[0]
        if not (
            isinstance(sub_call, ast.Call)
            and isinstance(sub_call.func, ast.Name)
            and sub_call.func.id == "sub"
            and len(sub_call.args) == 2
            and isinstance(sub_call.args[1], ast.Call)
            and isinstance(sub_call.args[1].func, ast.Name)
            and sub_call.args[1].func.id == "mean"
            and len(sub_call.args[1].args) == 1
            and ast.dump(sub_call.args[1].args[0]) == ast.dump(sub_call.args[0])
        ):
            continue
        node.func = ast.Name("modulated_norm", ast.Load())
        node.args = [sub_call.args[0], rms_call.args[1], node.args[1]]
    return ast.unparse(ast.fix_missing_locations(tree))

def number_conv_sites(carrier):
    """Rewrite each `conv3d(…, past)` call to `conv3d(…, past.site(k))`, k in source order."""
    tree = ast.parse(carrier)
    calls = sorted(
        (
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "conv3d"
            and len(node.args) == 4 and isinstance(node.args[3], ast.Name) and node.args[3].id == "past"
        ),
        key=lambda node: (node.lineno, node.col_offset),
    )
    for k, call in enumerate(calls):
        call.args[3] = ast.Call(
            func=ast.Attribute(value=ast.Name("past", ast.Load()), attr="site", ctx=ast.Load()),
            args=[ast.Constant(k)], keywords=[],
        )
    return ast.unparse(ast.fix_missing_locations(tree))


def _resolved_dtype(value):
    """The element a declared weight executes at: the dtype its tensors carry.
    A namespace's or list's leaves must agree; disagreement records itself."""
    found: list[str] = []

    def walk(item):
        if isinstance(item, torch.Tensor):
            found.append(str(item.dtype))
        elif isinstance(item, list):
            for entry in item:
                walk(entry)
        elif isinstance(item, SimpleNamespace):
            for entry in vars(item).values():
                walk(entry)

    walk(value)
    return found[0] if len(set(found)) == 1 else "mixed(" + ",".join(sorted(set(found))) + ")"


def make_env(bounds, weights, inputs, elements=None):
    """The one carrier execution env: shims, then bounds, weights and inputs by name.

    With `elements` (the arch.json per-value map), the env executes values at their
    declared elements: weights and inputs are cast there up front, and each named
    assignment is recorded and coerced through `__element__` — the P3-A carrier's
    implicit widening stays implicit, narrowing happens only at its explicit casts
    plus the declared carried values, and `shims.cast` rounds."""
    if "num_attention_heads" in bounds:
        STATE["heads"] = bounds["num_attention_heads"]
    if elements is not None:
        weights = _declared(weights, elements)
        inputs = _declared(inputs, elements)
    env = {"torch": torch, "math": math}
    env.update({name: getattr(oracle, name) for name in _ORACLE_SHIMS})
    env.update(_NEW_SHIMS)
    if STATE.get("rms_eps_by_width"):
        env["rmsnorm"] = per_width_rmsnorm
    if elements is not None:

        def promoted_gemm(x, w):
            """#1770 P3 A at the ops torch refuses to mix: gemm and attention
            widen their operands to the promoted dtype instead of raising."""
            dtype = torch.promote_types(x.dtype, w.dtype)
            return x.to(dtype) @ w.to(dtype)

        def promoted_attention(q, k, v, bias=None):
            dtype = torch.promote_types(q.dtype, torch.promote_types(k.dtype, v.dtype))
            return attention(q.to(dtype), k.to(dtype), v.to(dtype), bias)

        def gemm_bias(x, w):
            """The fold's MatvecEpilogue: the gemm with its bias_add absorbed —
            one f32 accumulation and one rounding, the granularity diffusers'
            addmm (and the compiled kernel) compute at."""
            bias = w.bias
            dtype = torch.promote_types(torch.promote_types(x.dtype, w.dtype), bias.dtype)
            return torch.addmm(bias.to(dtype), x.to(dtype), w.to(dtype))

        def modulated_norm(x, gain, bias):
            """The fold's fused centred norm (tape_folding.rs:1755-1790) at
            diffusers' granularity: FP32LayerNorm over the f32 view with the
            activation rows as its affine parameters — the fused and separate
            modulations are bit-identical in f32, so this matches the modulated
            norms (:488, :498, :714) and the weighted norm2 (:493) alike."""
            dtype = torch.promote_types(torch.promote_types(x.dtype, gain.dtype), bias.dtype)
            width = x.shape[-1]
            return F.layer_norm(x.to(dtype), (width,), gain.to(dtype).reshape(width), bias.to(dtype).reshape(width), STATE["rms_eps"])

        def promoted_rmsnorm(x, w):
            """torch.nn.RMSNorm's granularity: f32 internals, one rounding at the
            promoted dtype — an f32 gain (the modulated norms' rows) keeps the
            output f32, as the element contract states."""
            dtype = torch.promote_types(x.dtype, w.dtype)
            if w.dim() == 1 and x.shape[-1] % w.shape[0] == 0 and w.shape[0] != x.shape[-1]:
                return rmsnorm(x, w).to(dtype)
            xf = x.float()
            var = xf.pow(2).mean(-1, keepdim=True)
            return (xf * torch.rsqrt(var + STATE["rms_eps"]) * (w.float() + STATE.get("norm_gain_offset", 0.0))).to(dtype)

        records: list = []
        # The declared weights are values too: record each at the element the env
        # executes it (they are coerced up front, so the op's own dtype and the
        # received element agree), so a narrowed weight declaration is a named
        # failure even when promotion hides it from every downstream record.
        for name in weights:
            if name in elements:
                dtype = _resolved_dtype(weights[name])
                records.append((name, dtype, False, dtype))

        time_embedder_linear_in = getattr(weights.get("time_embedder"), "linear_in", None)

        def recording_gemm_bias(x, w):
            # The time-embedder's first linear is identified by its weight object, not
            # call order: record the dtype its input actually arrives with at call
            # time, before promotion — a cast inside the carrier between the input
            # record and this gemm shows here and nowhere else, and reordering the
            # carrier's other gemms never misattributes it. What arrives is what the
            # gemm receives, so the record's two dtype fields agree.
            if w is time_embedder_linear_in:
                dtype = str(x.dtype)
                records.append(("time_embedder_gemm_input", dtype, False, dtype))
            return gemm_bias(x, w)

        def apply(value, name, cast_result=False):
            if isinstance(name, tuple):
                return tuple(apply(item, item_name, cast_result) for item, item_name in zip(value, name))
            # Two observations per record: the op's own dtype, before any
            # declared-element coercion — a missing explicit cast must show up as
            # a wrongly typed record, never be narrowed away by the declaration —
            # and the element the consuming op receives, after the coercion. An
            # explicit cast is authoritative — its assignment is recorded, never
            # re-coerced, so its received element is the cast's own output.
            op_dtype = str(getattr(value, "dtype", type(value).__name__))
            if not cast_result:
                value = declared_value(value, elements[name]) if name in elements else value
            received = str(getattr(value, "dtype", type(value).__name__))
            records.append((name, op_dtype, cast_result, received))
            return value

        env["gemm"] = promoted_gemm
        env["gemm_bias"] = recording_gemm_bias
        env["rmsnorm"] = promoted_rmsnorm
        env["modulated_norm"] = modulated_norm
        env["attention"] = promoted_attention
        env["__element__"] = apply
        env["_records"] = records
    env.update(bounds)
    env.update(weights)
    env.update(inputs)
    return env


def run_carrier(carrier, env, name="carrier"):
    source = number_conv_sites(carrier)
    if "__element__" in env:
        source = instrument_elements(fuse_modulated_norm(fuse_gemm_bias(source)))
    exec(compile(source, f"{name}.py", "exec"), env)
    return env
