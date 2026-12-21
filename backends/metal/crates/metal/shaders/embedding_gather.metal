// SPDX-License-Identifier: Apache-2.0
// Row gather by a runtime u32 index buffer:
//
//   out[i, :] = src[indices[i], :]
//
// over a `[rows, width]` activation tile. Mirrors the cuda
// `kernels::embedding_gather` row semantics (scratchy-target-cuda
// kernels.rs) for `Instruction::EmbeddingGather` — Qwen2.5-VL permutes
// merged-token groups into window-contiguous order on encoder entry
// (indices = `vision_window_index`) and unpermutes the merger output
// (indices = `vision_reverse_indices`). The DSL reshapes so each row
// is one whole merge group; this kernel never sees the grouping.
//
// One thread per output ELEMENT: gid → (row = gid / width,
// col = gid % width). `n` = rows·width (m-scaled to the live token
// count by the dispatcher; the indices buffer holds exactly the live
// row count, so no guard beyond `gid >= n` is needed).
//
// The grouped gather of scratchy #1769 §4 folds into the same kernel
// (derived from the Wan VAE index tables, tools/wan_reference/tables.py
// on wan/dsl-drafts: up2x_index, frames2x_index): `gather_rows(x, index)`
// over `G` groups of `R` rows of width `D`, one index table of `S` rows
// applied to every group —
//
//   out[(g·S + s)·D + c] = x[(g·R + index[s])·D + c]
//
// `S = R` is a permutation (the VAE's unpatch to raster order, and
// `frames2x_index_a`'s doubled frame); `S = 4R` the nearest-2x spatial
// upsample (`up2x_index_a`). The row counts are optional slots: unset
// (the vision path's `EmbeddingGatherConstants`) the kernel is the flat
// gather above — `G = 1`, `R = S = rows`; set, `row = g·S + s` with
// `GATHER_N = G·S·D` (G needs no constant of its own) and the guard
// stays `gid >= GATHER_N`. Where the table comes from is the caller's
// choice — the vision path's two-name runtime `GatherIndices` set or a
// baked #1769 table; the kernel reads plain `buffer(2)` either way.
//
// #1770 declaration (SCRATCHY_DECLARE, feat/generated-forward; a comment on main, whose baked.h has none):
// SCRATCHY_DECLARE(GatherRows,
//     symbol(embedding_gather_rows_{act}),
//     claims(gather_rows(x, index) -> out),
//     bind(GATHER_N = groups * rows_out * width, GATHER_WIDTH = width,
//          GATHER_ROWS_IN = rows_in, GATHER_ROWS_OUT = rows_out),
//     grid(div_ceil(GATHER_N, 256), 1, 1),
//     threads(256, 1, 1))

#include <metal_stdlib>
#include "baked.h"
using namespace metal;

// `EmbeddingGatherConstants`, compiled in; the grouped form adds two
// optional row counts (no Rust constants struct of their own: no caller).
SCRATCHY_CONSTANT(uint, GATHER_N, 0);
SCRATCHY_CONSTANT(uint, GATHER_WIDTH, 1);
SCRATCHY_CONSTANT_OPTIONAL(uint, GATHER_ROWS_IN, 2);
SCRATCHY_CONSTANT_OPTIONAL(uint, GATHER_ROWS_OUT, 3);

static_assert(GATHER_ROWS_IN_SET == GATHER_ROWS_OUT_SET, "grouped gather needs both row counts");

template <typename T>
[[kernel]] void embedding_gather_rows(
    device T* output [[buffer(0)]],
    device const T* input [[buffer(1)]],
    device const uint* indices [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= GATHER_N) return;

    uint row = gid / GATHER_WIDTH;
    uint col = gid % GATHER_WIDTH;
    if constexpr (GATHER_ROWS_OUT_SET) {
        uint s = row % GATHER_ROWS_OUT;
        uint g = row / GATHER_ROWS_OUT;
        output[gid] = input[(g * GATHER_ROWS_IN + indices[s]) * GATHER_WIDTH + col];
    } else {
        output[gid] = input[indices[row] * GATHER_WIDTH + col];
    }
}

SCRATCHY_KERNEL(embedding_gather_rows_f16, embedding_gather_rows<half>)
SCRATCHY_KERNEL(embedding_gather_rows_bf16, embedding_gather_rows<bfloat>)
