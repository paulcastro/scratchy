# SPDX-License-Identifier: Apache-2.0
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

import torch
import torch.nn.functional as F

_ORACLE_PATH = (
    Path(__file__).resolve().parents[2] / "backends" / "metal" / "crates" / "models" / "tests" / "golden_gen_carrier.py"
)
_spec = importlib.util.spec_from_file_location("golden_gen_carrier", _ORACLE_PATH)
oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracle)

embed = oracle.embed
gemm = oracle.gemm
rmsnorm = oracle.rmsnorm
mean = oracle.mean
sub = oracle.sub
add = oracle.add
bias_add = oracle.bias_add
silu = oracle.silu
gelu = oracle.gelu
split = oracle.split
concat = oracle.concat
reshape = oracle.reshape
scalar_weight_mul = oracle.scalar_weight_mul
scalar = oracle.scalar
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
    return out[0].permute(1, 2, 3, 0).reshape(-1, n)


def rotate(q, k, freqs):
    """Adjacent-pair rotation (transformer_wan.py:109-118): pair (2i, 2i+1) turns by freqs[:, i]."""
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
    """3 args: bidirectional, K and V at K's own rows, scale 1/sqrt(head_dim).
    4 args: umT5's relative-bias attention."""
    if bias is not None:
        return relative_bias_attention(q, k, v, bias)
    heads = STATE["heads"]
    qh, kh, vh = _heads(q, k, v, heads)
    scores = (qh @ kh.transpose(1, 2)) / math.sqrt(qh.shape[-1])
    return (torch.softmax(scores, dim=-1) @ vh).transpose(0, 1).reshape(q.shape[0], -1)


def cast(x, dtype):
    return x.to(dtype)


_NEW_SHIMS = {
    "row_mul": row_mul, "gather_rows": gather_rows, "conv3d": conv3d, "rotate": rotate,
    "relative_bias_attention": relative_bias_attention, "attention": attention, "cast": cast,
    "RowIndex": RowIndex, "f32": torch.float32, "bf16": torch.bfloat16,
}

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


def make_env(bounds, weights, inputs):
    """The one carrier execution env: shims, then bounds, weights and inputs by name."""
    if "num_attention_heads" in bounds:
        STATE["heads"] = bounds["num_attention_heads"]
    env = {"torch": torch, "math": math}
    env.update({name: getattr(oracle, name) for name in _ORACLE_SHIMS})
    env.update(_NEW_SHIMS)
    env.update(bounds)
    env.update(weights)
    env.update(inputs)
    return env


def run_carrier(carrier, env, name="carrier"):
    exec(compile(number_conv_sites(carrier), f"{name}.py", "exec"), env)
    return env
