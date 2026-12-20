// SPDX-License-Identifier: Apache-2.0
// Derived from scratchy #1769 §§4,6 and the Wan VAE index tables
// (tools/wan_reference/tables.py on wan/dsl-drafts: up2x_index,
// frames2x_index).

#include <metal_stdlib>
#include "baked.h"
using namespace metal;

SCRATCHY_CONSTANT(uint, G, 0);
SCRATCHY_CONSTANT(uint, R, 1);
SCRATCHY_CONSTANT(uint, S, 2);
SCRATCHY_CONSTANT(uint, D, 3);

// #1770 declaration (SCRATCHY_DECLARE, feat/generated-forward; a comment on main, whose baked.h has none):
// SCRATCHY_DECLARE(GatherRows,
//     symbol(gather_rows_{act}),
//     claims(gather_rows(x, index) -> out),
//     bind(G = groups, R = rows_in, S = rows_out, D = width),
//     grid(div_ceil(G * S * D, 256), 1, 1),
//     threads(256, 1, 1))

// A grouped row gather: `gather_rows<G, R, S, D>(x, index) -> out` of #1769 §4,
// one index table of `S` rows applied to every group of `R` rows:
//
//   out[(g·S + s)·D + c] = x[(g·R + index[s])·D + c]
//
// It generalizes `embedding_gather.metal`'s flat gather, which only permutes
// and takes its table from a two-name runtime set. `S = R` is a permutation
// (the VAE's unpatch to raster order, and `frames2x_index_a`'s doubled frame);
// `S = 4R` the nearest-2x spatial upsample (`up2x_index_a`). One thread per
// output element; the guard is `gid >= G·S·D`.
template <typename T>
[[kernel]] void gather_rows_impl(
    device T* out            [[buffer(0)]],
    device const T* x        [[buffer(1)]],
    device const uint* index [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= G * S * D) {
        return;
    }

    const uint col = gid % D;
    const uint s = gid / D % S;
    const uint g = gid / (D * S);
    out[gid] = x[(g * R + index[s]) * D + col];
}

SCRATCHY_KERNEL(gather_rows_bf16, gather_rows_impl<bfloat>)
SCRATCHY_KERNEL(gather_rows_f16, gather_rows_impl<half>)
