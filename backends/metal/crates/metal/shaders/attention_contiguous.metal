// SPDX-License-Identifier: Apache-2.0
// Copyright © 2024 Apple Inc.
/*
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Fresh implementation of Dao (2023), FlashAttention-2, arXiv:2307.08691 §3,
// using the in-tree mlx_steel_attn/ primitives (attn.h, loader.h, mma.h,
// params.h, transforms.h, attn_ops.h) and the tiled recurrence in
// steel_attention_paged_kernel.h:608–807,857–891.
//
// Deviations from the vendored paged loop:
// - One sequence, equal Q/K/V head counts, and contiguous token-major buffers.
//   Baked TQ and TK replace runtime sequence metadata; BlockLoaderT stages K/V
//   directly, without pages, chunk tables, or a separate scratch source.
// - Bidirectional: visit every real key for every query. Only out-of-range
//   lanes in the last K tile are excluded. No causal/window/span masks,
//   RoPE, sinks, prefix state, or debug paths.
// - One serialized K/V staging tile, reused between QK and PV; no prefetch.
// Follow-ups: umT5 relative bias and head dim 384 stay on the scalar path.

#include "baked.h"
#include "mlx_steel_attn/attn.h"
#include "mlx_steel_attn/attn_ops.h"

using namespace mlx::steel;

SCRATCHY_CONSTANT(uint, TQ, 0);
SCRATCHY_CONSTANT(uint, TK, 1);
SCRATCHY_CONSTANT(uint, HEADS, 2);
SCRATCHY_CONSTANT(uint, HEAD_DIM, 3);
SCRATCHY_CONSTANT(float, SCALE, 4);
SCRATCHY_CONSTANT(uint, QUERY_TILE, 5);
using Frag = MMATile<float, 1, 1>::MMAFrag_t;
constant constexpr short FRAG = Frag::kFragRows;
constant constexpr short SIMD_LANES = Frag::kFragRows * Frag::kFragCols / Frag::kElemsPerFrag;
// One SIMD group per FRAG query rows.
constant constexpr uint THREADS = QUERY_TILE / FRAG * SIMD_LANES;
static_assert(QUERY_TILE % FRAG == 0, "QUERY_TILE must be a whole number of FRAG rows");

// #1770 declaration (SCRATCHY_DECLARE, feat/generated-forward; a comment on main, whose baked.h has none):
// SCRATCHY_DECLARE(AttentionContiguous,
//     symbol(attention_contiguous_{act}),
//     claims(attention(q, k, v) -> out),
//     bind(TQ = query_rows, TK = key_rows, HEADS = heads, HEAD_DIM = head_dim, SCALE = scale,
//          QUERY_TILE = query_tile),
//     grid(div_ceil(TQ, QUERY_TILE), HEADS, 1),
//     threads(THREADS, 1, 1))
template <typename T, short BD, short BK>
[[kernel, max_total_threads_per_threadgroup(THREADS)]]
void attention_contiguous_impl(
    device T* out     [[buffer(0)]], // [TQ, HEADS * BD]
    device const T* q [[buffer(1)]], // [TQ, HEADS * BD]
    device const T* k [[buffer(2)]], // [TK, HEADS * BD]
    device const T* v [[buffer(3)]], // [TK, HEADS * BD]
    uint3 block [[threadgroup_position_in_grid]],
    ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  static_assert(TK > 0 && HEADS > 0, "attention needs a key and a head");
  constexpr short D_FRAGS = BD / FRAG;
  constexpr short K_FRAGS = BK / FRAG;
  constexpr short PAD = 16 / sizeof(T);
  constexpr short Q_LD = BD + PAD;
  constexpr short K_LD = BK + PAD; // K is staged transposed for QK.
  constexpr int K_ELEMS = BD * K_LD;
  constexpr int V_ELEMS = BK * Q_LD;
  constexpr int KV_ELEMS = K_ELEMS > V_ELEMS ? K_ELEMS : V_ELEMS;
  static_assert(sizeof(T) * (QUERY_TILE * Q_LD + KV_ELEMS) <= 32768,
                "attention tile exceeds threadgroup memory");
  threadgroup T qs[QUERY_TILE * Q_LD];
  threadgroup T kv[KV_ELEMS];

  constexpr int stride = HEADS * BD;
  const uint q0 = block.x * QUERY_TILE;
  const short q_rows = short(min(uint(QUERY_TILE), TQ - q0));
  const uint head_offset = block.y * BD;
  const size_t q_offset = size_t(q0) * stride + head_offset;

  using QLoader = BlockLoaderT<T, QUERY_TILE, BD, Q_LD, 1, 0, THREADS>;
  using KLoader = BlockLoaderT<T, BK, BD, 1, K_LD, 0, THREADS>;
  using VLoader = BlockLoaderT<T, BK, BD, Q_LD, 1, 0, THREADS>;
  QLoader load_q(q + q_offset, stride, qs, group, lane);
  if (q_rows == QUERY_TILE) {
    load_q.load_unsafe();
  } else {
    load_q.load_safe(short2(BD, q_rows));
  }

  // Each SIMD group owns FRAG Q rows; each scans the same K/V tile.
  const short2 xy = Frag::get_coord(lane);
  const short row = group * FRAG + xy.y;
  MMATile<float, 1, D_FRAGS> numerator;
  numerator.clear();
  float row_max[1] = {Limits<float>::finite_min};
  float row_sum[1] = {0.0f};
  constexpr float log2_scale = SCALE * M_LOG2E_F;

  for (uint k0 = 0; k0 < TK; k0 += BK) {
    const short k_rows = short(min(uint(BK), TK - k0));
    const size_t kv_offset = size_t(k0) * stride + head_offset;
    KLoader load_k(k + kv_offset, stride, kv, group, lane);
    VLoader load_v(v + kv_offset, stride, kv, group, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup); // Previous PV is done reading kv.
    if (k_rows == BK) {
      load_k.load_unsafe();
    } else {
      load_k.load_safe(short2(BD, k_rows));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    MMATile<float, 1, K_FRAGS> scores;
    scores.clear();
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < BD; d += FRAG) {
      MMATile<float, 1, 1> q_frag;
      MMATile<float, 1, K_FRAGS> k_frags;
      simdgroup_barrier(mem_flags::mem_none);
      q_frag.template load<T, 1, 1, Q_LD, 1>(qs + row * Q_LD + d + xy.x);
      k_frags.template load<T, 1, 1, K_LD, 1>(kv + (d + xy.y) * K_LD + xy.x);
      simdgroup_barrier(mem_flags::mem_none);
      tile_matmad(scores, q_frag, k_frags, scores);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup); // QK is done reading kv.
    if (k_rows == BK) {
      load_v.load_unsafe();
    } else {
      load_v.load_safe(short2(BD, k_rows));
    }

    // Zero-filled K padding is not a real zero logit: it must contribute
    // nothing even to the softmax denominator.
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < K_FRAGS; ++f) {
      thread auto& score = scores.frag_at(0, f);
      STEEL_PRAGMA_UNROLL
      for (short col = 0; col < Frag::kElemCols; ++col) {
        score[col] = f * FRAG + xy.x + col < k_rows
            ? score[col] * log2_scale : Limits<float>::finite_min;
      }
    }
    float next_max[1] = {row_max[0]};
    scores.template row_reduce<MaxOp>(next_max);
    scores.template row_bin_op<ExpSubOp>(next_max);
    float tile_sum[1] = {0.0f};
    scores.template row_reduce<SumOp>(tile_sum);
    float rescale[1] = {fast::exp2(row_max[0] - next_max[0])};
    row_max[0] = next_max[0];
    row_sum[0] = row_sum[0] * rescale[0] + tile_sum[0];
    numerator.template row_bin_op<MulOp>(rescale);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < D_FRAGS; ++d) {
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < K_FRAGS; ++f) {
        MMATile<float, 1, 1> v_frag;
        if constexpr (BD == 128) {
          simdgroup_barrier(mem_flags::mem_none);
        }
        v_frag.template load<T, 1, 1, Q_LD, 1>(
            kv + (f * FRAG + xy.y) * Q_LD + d * FRAG + xy.x);
        if constexpr (BD == 128) {
          simdgroup_barrier(mem_flags::mem_none);
        }
        Frag::mma(numerator.frag_at(0, d), scores.frag_at(0, f),
                  v_frag.frag_at(0, 0), numerator.frag_at(0, d));
      }
    }
  }

  numerator.template row_bin_op<DivOp>(row_sum);
  if (row < q_rows) {
    // Every lane's two output columns fit because BD is a multiple of FRAG.
    numerator.template store<T, 1, 1>(out + q_offset + row * stride + xy.x, stride);
  }
}

// The bake keys head dim by constant, so the exported names only need dtype.
#define CONTIGUOUS_HEAD_DIM SCRATCHY_CONSTANT_3
#define INST_STEEL_CONTIGUOUS(tag, type, bk) \
  SCRATCHY_KERNEL(attention_contiguous_##tag, attention_contiguous_impl<type, HEAD_DIM, bk>)
#include "attention_contiguous_instantiations.h"
#undef INST_STEEL_CONTIGUOUS
#undef CONTIGUOUS_HEAD_DIM
