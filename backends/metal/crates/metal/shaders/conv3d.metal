// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Apple Inc.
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
// Derived from scratchy #1769 §§4,6 and diffusers 0.43.0 (423ab905),
// src/diffusers/models/autoencoders/autoencoder_kl_wan.py:31,167-176,282-294.
// Tiling follows MLX 0.32.4 steel/conv/kernels/steel_conv_3d.h:7-135 with
// the in-tree steel MMA. Instead of grouped/swizzled convolution with runtime
// params, gather causal taps from x or past using baked shape and tile slots.

#include <metal_stdlib>
#include "baked.h"
#include "mlx_steel_gemm/loader.h"
#include "mlx_steel_gemm/mma.h"
using namespace metal;

SCRATCHY_CONSTANT(uint, F, 0);
SCRATCHY_CONSTANT(uint, H, 1);
SCRATCHY_CONSTANT(uint, W, 2);
SCRATCHY_CONSTANT(uint, C, 3);
SCRATCHY_CONSTANT(uint, KT, 5);
static_assert(KT <= 3, "past holds two frames");

#if SCRATCHY_COMPILES(conv3d_bf16) || SCRATCHY_COMPILES(conv3d_f16)
SCRATCHY_CONSTANT(uint, N, 4);
SCRATCHY_CONSTANT(uint, KH, 6);
SCRATCHY_CONSTANT(uint, KW, 7);
SCRATCHY_CONSTANT(int, CONV_BM, 8);
SCRATCHY_CONSTANT(int, CONV_BN, 9);
SCRATCHY_CONSTANT(int, CONV_BK, 10);
SCRATCHY_CONSTANT(int, CONV_WM, 11);
SCRATCHY_CONSTANT(int, CONV_WN, 12);

// #1770 declaration (SCRATCHY_DECLARE, feat/generated-forward; a comment on main, whose baked.h has none):
// SCRATCHY_DECLARE(Conv3d,
//     symbol(conv3d_{act}),
//     claims(conv3d(x, w, past) -> out),
//     bind(F = frames, H = h, W = w, C = c, N = n, KT = kt, KH = kh, KW = kw,
//          CONV_BM = tile_m, CONV_BN = tile_n, CONV_BK = tile_k,
//          CONV_WM = warps_m, CONV_WN = warps_n),
//     grid(div_ceil(F * H * W, CONV_BM), div_ceil(N, CONV_BN), 1),
//     threads(CONV_WM * CONV_WN * 32, 1, 1),
//     writes(past),
//     after(Conv3dStorePast))
//
// x and out are raster rows (f, h, w), with channels contiguous. At load time
// transpose weights from checkpoint (n, c, t, kh, kw) to (n, t, kh, kw, c),
// i.e. row-major [N, K]; k = tap * C + c. Bias is a separate op.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(CONV_WM * CONV_WN * 32)]]
void conv3d_impl(
    device T* out        [[buffer(0)]],
    device const T* x    [[buffer(1)]],
    device const T* w    [[buffer(2)]],
    device const T* past [[buffer(3)]],
    uint3 block [[threadgroup_position_in_grid]],
    ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr short ld = CONV_BK + 16 / sizeof(T);
    constexpr int threads = CONV_WM * CONV_WN * 32;
    static_assert(threads % CONV_BK == 0, "each loader row needs a whole K tile");
    constexpr int VEC = 8 / sizeof(T);
    static_assert(CONV_BK % VEC == 0 && ld % VEC == 0, "A tile rows need whole vectors");
    constexpr int vec_cols = CONV_BK / VEC;
    constexpr int row_stride = threads / vec_cols;
    constexpr int ROWS = CONV_BM / row_stride;
    static_assert(threads % vec_cols == 0 && CONV_BM % row_stride == 0,
                  "A tile vectors must divide evenly across threads");
    using InputVector = metal::vec<T, VEC>;
    using MMA = mlx::steel::BlockMMA<
        T, T, CONV_BM, CONV_BN, CONV_BK, CONV_WM, CONV_WN, false, true, ld, ld>;
    using WeightLoader = mlx::steel::BlockLoader<T, CONV_BN, CONV_BK, ld, 1, threads>;
    alignas(InputVector) threadgroup T a[CONV_BM * ld];
    threadgroup T b[CONV_BN * ld];

    const uint m0 = block.x * CONV_BM;
    const uint n0 = block.y * CONV_BN;
    const short m_rows = short(min(uint(CONV_BM), F * H * W - m0));
    const short n_rows = short(min(uint(CONV_BN), N - n0));
    constexpr uint spatial_taps = KH * KW;
    constexpr uint K = KT * spatial_taps * C;
    constexpr uint mask_bits = sizeof(uint) * 8;
    constexpr uint mask_words = (spatial_taps + mask_bits - 1) / mask_bits;
    constexpr uint tap_step = CONV_BK / C;
    constexpr uint channel_step = CONV_BK % C;
    const int tid = group * 32 + lane;
    const int vec_row = tid / vec_cols;
    const int vec_col = (tid % vec_cols) * VEC;
    uint vec_tap = uint(vec_col) / C;
    uint channel = uint(vec_col) % C;
    device const T* row_base[ROWS][KT];
    uint spatial_mask[ROWS][mask_words] = {};
    if constexpr (C % VEC == 0) {
        STEEL_PRAGMA_UNROLL
        for (int i = 0; i < ROWS; ++i) {
            const int r = vec_row + i * row_stride;
            if (r >= m_rows) {
                continue;
            }
            const uint row = m0 + r;
            const int frame = int(row / (H * W));
            const uint h = row / W % H;
            const uint col = row % W;
            STEEL_PRAGMA_UNROLL
            for (uint tap = 0; tap < spatial_taps; ++tap) {
                const int ih = int(h) + int(tap / KW) - int((KH - 1) / 2);
                const int iw = int(col) + int(tap % KW) - int((KW - 1) / 2);
                const bool valid = uint(ih) < H && uint(iw) < W;
                spatial_mask[i][tap / mask_bits] |= uint(valid) << (tap % mask_bits);
            }
            STEEL_PRAGMA_UNROLL
            for (uint t = 0; t < KT; ++t) {
                const int source = frame + int(t) - int(KT - 1);
                const bool cached = KT > 1 && source < 0;
                const uint source_frame = uint(cached ? source + 2 : source);
                device const T* input = cached ? past : x;
                // Anchor at the in-bounds output pixel; apply the signed tap offset only on a hit.
                row_base[i][t] = input + ((size_t(source_frame) * H + h) * W + col) * C;
            }
        }
    }
    MMA mma(group, lane);
    WeightLoader load_b(w + size_t(n0) * K, K, b, group, lane);

    for (uint k0 = 0; k0 < K; k0 += CONV_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const short k_cols = short(min(uint(CONV_BK), K - k0));
        if constexpr (C % VEC == 0) {
            const uint t = vec_tap / spatial_taps;
            const uint tap = vec_tap % spatial_taps;
            const uint tap_bit = uint(1) << (tap % mask_bits);
            const int dh = int(tap / KW) - int((KH - 1) / 2);
            const int dw = int(tap % KW) - int((KW - 1) / 2);
            const int offset = (dh * int(W) + dw) * int(C) + int(channel);
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < ROWS; ++i) {
                InputVector value(T(0));
                // C and BK are vector multiples, so even the last K tile has no partial vectors.
                if (vec_col < k_cols && (spatial_mask[i][tap / mask_bits] & tap_bit)) {
                    value = *reinterpret_cast<device const InputVector*>(row_base[i][t] + offset);
                }
                const int r = vec_row + i * row_stride;
                *reinterpret_cast<threadgroup InputVector*>(a + r * ld + vec_col) = value;
            }
            // Advance in tap-major K by one baked BK, carrying across channel runs.
            channel += channel_step;
            const bool carry = channel >= C;
            channel -= carry ? C : 0;
            vec_tap += tap_step + uint(carry);
        } else {
            const int k_lane = tid % CONV_BK;
            const uint k = k0 + k_lane;
            const uint tap = k / C;
            const uint c = k % C;
            const int dt = int(tap / (KH * KW)) - int(KT - 1);
            const int dh = int(tap / KW % KH) - int((KH - 1) / 2);
            const int dw = int(tap % KW) - int((KW - 1) / 2);
            for (int r = tid / CONV_BK; r < CONV_BM; r += threads / CONV_BK) {
                const uint row = m0 + r;
                const int frame = int(row / (H * W)) + dt;
                const int ih = int(row / W % H) + dh;
                const int iw = int(row % W) + dw;
                T value = T(0);
                if (r < m_rows && k_lane < k_cols && ih >= 0 && ih < int(H) &&
                    iw >= 0 && iw < int(W)) {
                    // KT <= 3 bounds negative frames to -2 and -1. KT=1 never binds past.
                    const bool cached = KT > 1 && frame < 0;
                    device const T* input = cached ? past : x;
                    const uint source_frame = uint(cached ? frame + 2 : frame);
                    value = input[((size_t(source_frame) * H + uint(ih)) * W + uint(iw)) * C + c];
                }
                a[r * ld + k_lane] = value;
            }
        }
        if (n_rows == CONV_BN && k_cols == CONV_BK) {
            load_b.load_unsafe();
        } else {
            load_b.load_safe(short2(k_cols, n_rows));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.mma(a, b);
        load_b.next();
    }
    mma.store_result_safe(out + size_t(m0) * N + n0, N, short2(n_rows, m_rows));
}

SCRATCHY_KERNEL(conv3d_bf16, conv3d_impl<bfloat>)
SCRATCHY_KERNEL(conv3d_f16, conv3d_impl<half>)
#endif

#if SCRATCHY_COMPILES(conv3d_direct_bf16) || SCRATCHY_COMPILES(conv3d_direct_f16)
SCRATCHY_CONSTANT(uint, N, 4);
SCRATCHY_CONSTANT(uint, KH, 6);
SCRATCHY_CONSTANT(uint, KW, 7);

// #1770 declaration (SCRATCHY_DECLARE, feat/generated-forward; a comment on main, whose baked.h has none):
// SCRATCHY_DECLARE(Conv3dDirect,
//     symbol(conv3d_direct_{act}),
//     claims(conv3d(x, w, past) -> out),
//     bind(F = frames, H = h, W = w, C = c, N = n, KT = kt, KH = kh, KW = kw),
//     grid(div_ceil(F * H * W * N, 256), 1, 1),
//     threads(256, 1, 1),
//     writes(past),
//     after(Conv3dStorePast))
//
// Direct body: taps outside, channels inside, reading the same (n, t, kh, kw, c) weights as steel.
template <typename T>
[[kernel]] void conv3d_direct_impl(
    device T* out        [[buffer(0)]],
    device const T* x    [[buffer(1)]],
    device const T* w    [[buffer(2)]],
    device const T* past [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= F * H * W * N) {
        return;
    }

    const uint n = gid % N;
    const uint row = gid / N;
    const uint f = row / (H * W);
    const int h = int(row / W % H);
    const int col = int(row % W);
    const uint K = KT * KH * KW * C;

    float acc = 0.0f;
    for (uint t = 0; t < KT; ++t) {
        const int frame = int(f) + int(t) - int(KT - 1);
        // A one-tap temporal kernel never uses past. Earlier frames are zero.
        if (frame < -2) {
            continue;
        }
        device const T* input = (KT > 1 && frame < 0)
            ? past + uint(frame + 2) * H * W * C
            : x + uint(frame) * H * W * C;
        for (uint kh = 0; kh < KH; ++kh) {
            const int ih = h + int(kh) - int((KH - 1) / 2);
            if (ih < 0 || ih >= int(H)) {
                continue;
            }
            for (uint kw = 0; kw < KW; ++kw) {
                const int iw = col + int(kw) - int((KW - 1) / 2);
                if (iw < 0 || iw >= int(W)) {
                    continue;
                }
                // Channels innermost: x and w both read C contiguous values per tap.
                device const T* xs = input + (uint(ih) * W + uint(iw)) * C;
                device const T* ws = w + n * K + ((t * KH + kh) * KW + kw) * C;
                for (uint c = 0; c < C; ++c) {
                    acc = fma(float(xs[c]), float(ws[c]), acc);
                }
            }
        }
    }
    out[gid] = T(acc);
}

SCRATCHY_KERNEL(conv3d_direct_bf16, conv3d_direct_impl<bfloat>)
SCRATCHY_KERNEL(conv3d_direct_f16, conv3d_direct_impl<half>)
#endif

// #1770 declaration (SCRATCHY_DECLARE, feat/generated-forward; a comment on main, whose baked.h has none):
// SCRATCHY_DECLARE(Conv3dStorePast,
//     symbol(conv3d_store_past_{act}),
//     bind(F = frames, H = h, W = w, C = c, KT = kt),
//     grid(div_ceil(H * W * C, 256), 1, 1),
//     threads(256, 1, 1))
template <typename T>
[[kernel]] void conv3d_store_past_impl(
    device T* past    [[buffer(0)]],
    device const T* x [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    const uint frame_elements = H * W * C;
    if (KT == 1 || gid >= frame_elements) {
        return;
    }
    // One thread owns this element in both frames. For F=1 it reads the old
    // newer frame before replacing it; no other thread reads or writes it.
    past[gid] = F == 1 ? past[frame_elements + gid] : x[(F - 2) * frame_elements + gid];
    past[frame_elements + gid] = x[(F - 1) * frame_elements + gid];
}

SCRATCHY_KERNEL(conv3d_store_past_bf16, conv3d_store_past_impl<bfloat>)
SCRATCHY_KERNEL(conv3d_store_past_f16, conv3d_store_past_impl<half>)

// F(6x6,3x3), with MLX v0.32.4 conv.metal's coefficients from src/winograd.rs.
// Fresh separable transforms: baked shapes, masked causal input, and fp32 U/V/M.
// The transform family's membership, named once: the six transform symbols the
// shared preamble and the transform section both select on. Identical on every
// include of this shader in a bake batch, so each re-encounter is the legal
// benign redefinition; SCRATCHY_COMPILES expands at the `#if`, after the bake
// has defined the kernel's own SCRATCHY_KERNEL_<symbol>.
#define WINOGRAD_TRANSFORM (SCRATCHY_COMPILES(conv3d_winograd_weight_bf16) || \
    SCRATCHY_COMPILES(conv3d_winograd_weight_f16) || \
    SCRATCHY_COMPILES(conv3d_winograd_input_bf16) || \
    SCRATCHY_COMPILES(conv3d_winograd_input_f16) || \
    SCRATCHY_COMPILES(conv3d_winograd_output_bf16) || \
    SCRATCHY_COMPILES(conv3d_winograd_output_f16))

#if WINOGRAD_TRANSFORM || SCRATCHY_COMPILES(conv3d_winograd_gemm)
#include "winograd_transforms.h"
SCRATCHY_CONSTANT(uint, N, 4);
SCRATCHY_CONSTANT(uint, KH, 6);
SCRATCHY_CONSTANT(uint, KW, 7);
static_assert(KH == WINOGRAD_FILTER && KW == WINOGRAD_FILTER, "Winograd needs 3x3 spatial taps");

constant constexpr uint TH = (H + WINOGRAD_OUT - 1) / WINOGRAD_OUT;
constant constexpr uint TW = (W + WINOGRAD_OUT - 1) / WINOGRAD_OUT;
constant constexpr uint TILES = TH * TW;
constant constexpr uint SOURCES = F + KT - 1;
#endif

#if WINOGRAD_TRANSFORM
template <uint I, uint O>
inline void winograd_transform(
    constant const float (&a)[O][I],
    thread const float (&data)[I][I],
    thread float (&result)[O][O])
{
    float tmp[O][I];
    STEEL_PRAGMA_UNROLL
    for (uint y = 0; y < O; ++y) {
        STEEL_PRAGMA_UNROLL
        for (uint x = 0; x < I; ++x) {
            float sum = {};
            STEEL_PRAGMA_UNROLL
            for (uint k = 0; k < I; ++k) {
                sum = fma(a[y][k], data[k][x], sum);
            }
            tmp[y][x] = sum;
        }
    }
    STEEL_PRAGMA_UNROLL
    for (uint y = 0; y < O; ++y) {
        STEEL_PRAGMA_UNROLL
        for (uint x = 0; x < O; ++x) {
            float sum = {};
            STEEL_PRAGMA_UNROLL
            for (uint k = 0; k < I; ++k) {
                sum = fma(tmp[y][k], a[x][k], sum);
            }
            result[y][x] = sum;
        }
    }
}

// One filter/tap/channel per thread, written coefficient-major as U[a][n][t*C+c].
template <typename T>
[[kernel]] void conv3d_winograd_weight_impl(
    device float* u      [[buffer(0)]],
    device const T* w    [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N * KT * C) {
        return;
    }
    const uint nt = gid / C;
    const uint c = gid % C;
    float filter[KH][KW];
    STEEL_PRAGMA_UNROLL
    for (uint kh = 0; kh < KH; ++kh) {
        STEEL_PRAGMA_UNROLL
        for (uint kw = 0; kw < KW; ++kw) {
            filter[kh][kw] = float(w[((size_t(nt) * KH + kh) * KW + kw) * C + c]);
        }
    }
    float transformed[WINOGRAD_ALPHA][WINOGRAD_ALPHA];
    winograd_transform(WINOGRAD_G, filter, transformed);
    STEEL_PRAGMA_UNROLL
    for (uint y = 0; y < WINOGRAD_ALPHA; ++y) {
        STEEL_PRAGMA_UNROLL
        for (uint x = 0; x < WINOGRAD_ALPHA; ++x) {
            u[(size_t(y * WINOGRAD_ALPHA + x) * N * KT * C) + gid] = transformed[y][x];
        }
    }
}

// One (spatial tile, logical source frame, channel) per thread: V[a][tile][s][c].
template <typename T>
[[kernel]] void conv3d_winograd_input_impl(
    device float* v      [[buffer(0)]],
    device const T* x    [[buffer(1)]],
    device const T* past [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= TILES * SOURCES * C) {
        return;
    }
    const uint c = gid % C;
    const uint s = gid / C % SOURCES;
    const uint tile = gid / C / SOURCES;
    const int source = int(s) - int(KT - 1);
    device const T* input = x;
    uint frame = uint(source);
    if constexpr (KT > 1) {
        if (source < 0) {
            input = past;
            frame = uint(source + 2);
        }
    }
    input += size_t(frame) * H * W * C;
    const int h0 = int(tile / TW * WINOGRAD_OUT) - int(KH / 2);
    const int w0 = int(tile % TW * WINOGRAD_OUT) - int(KW / 2);
    float data[WINOGRAD_ALPHA][WINOGRAD_ALPHA];
    STEEL_PRAGMA_UNROLL
    for (uint y = 0; y < WINOGRAD_ALPHA; ++y) {
        STEEL_PRAGMA_UNROLL
        for (uint col = 0; col < WINOGRAD_ALPHA; ++col) {
            const uint h = uint(h0 + int(y));
            const uint w = uint(w0 + int(col));
            data[y][col] = h < H && w < W ? float(input[(size_t(h) * W + w) * C + c]) : float();
        }
    }
    float transformed[WINOGRAD_ALPHA][WINOGRAD_ALPHA];
    winograd_transform(WINOGRAD_BT, data, transformed);
    STEEL_PRAGMA_UNROLL
    for (uint y = 0; y < WINOGRAD_ALPHA; ++y) {
        STEEL_PRAGMA_UNROLL
        for (uint col = 0; col < WINOGRAD_ALPHA; ++col) {
            v[(size_t(y * WINOGRAD_ALPHA + col) * TILES * SOURCES * C) + gid] = transformed[y][col];
        }
    }
}

template <typename T>
[[kernel]] void conv3d_winograd_output_impl(
    device T* out         [[buffer(0)]],
    device const float* m [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= F * TILES * N) {
        return;
    }
    const uint n = gid % N;
    const uint tile = gid / N % TILES;
    const uint f = gid / N / TILES;
    float data[WINOGRAD_ALPHA][WINOGRAD_ALPHA];
    STEEL_PRAGMA_UNROLL
    for (uint y = 0; y < WINOGRAD_ALPHA; ++y) {
        STEEL_PRAGMA_UNROLL
        for (uint x = 0; x < WINOGRAD_ALPHA; ++x) {
            data[y][x] = m[(size_t(y * WINOGRAD_ALPHA + x) * F * TILES * N) + gid];
        }
    }
    float transformed[WINOGRAD_OUT][WINOGRAD_OUT];
    winograd_transform(WINOGRAD_AT, data, transformed);
    STEEL_PRAGMA_UNROLL
    for (uint y = 0; y < WINOGRAD_OUT; ++y) {
        STEEL_PRAGMA_UNROLL
        for (uint x = 0; x < WINOGRAD_OUT; ++x) {
            const uint h = tile / TW * WINOGRAD_OUT + y;
            const uint w = tile % TW * WINOGRAD_OUT + x;
            if (h < H && w < W) {
                out[((size_t(f) * H + h) * W + w) * N + n] = T(transformed[y][x]);
            }
        }
    }
}

SCRATCHY_KERNEL(conv3d_winograd_weight_bf16, conv3d_winograd_weight_impl<bfloat>)
SCRATCHY_KERNEL(conv3d_winograd_weight_f16, conv3d_winograd_weight_impl<half>)
SCRATCHY_KERNEL(conv3d_winograd_input_bf16, conv3d_winograd_input_impl<bfloat>)
SCRATCHY_KERNEL(conv3d_winograd_input_f16, conv3d_winograd_input_impl<half>)
SCRATCHY_KERNEL(conv3d_winograd_output_bf16, conv3d_winograd_output_impl<bfloat>)
SCRATCHY_KERNEL(conv3d_winograd_output_f16, conv3d_winograd_output_impl<half>)
#endif

#if SCRATCHY_COMPILES(conv3d_winograd_gemm)
SCRATCHY_CONSTANT(int, CONV_BM, 8);
SCRATCHY_CONSTANT(int, CONV_BN, 9);
SCRATCHY_CONSTANT(int, CONV_BK, 10);
SCRATCHY_CONSTANT(int, CONV_WM, 11);
SCRATCHY_CONSTANT(int, CONV_WN, 12);

using WinogradFrag = mlx::steel::MMATile<float, 1, 1>::MMAFrag_t;
constant constexpr int WINOGRAD_LANES =
    WinogradFrag::kFragRows * WinogradFrag::kFragCols / WinogradFrag::kElemsPerFrag;
constant constexpr int WINOGRAD_THREADS = CONV_WM * CONV_WN * WINOGRAD_LANES;

// M[a][f][tile][n] = V[a][tile][f .. f+KT][c] × U[a][n][t*C+c]ᵀ.
// The A row stride includes every source frame, but the reduction only spans KT.
[[kernel, max_total_threads_per_threadgroup(WINOGRAD_THREADS)]]
void conv3d_winograd_gemm(
    device float* m       [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device const float* u [[buffer(2)]],
    uint3 block [[threadgroup_position_in_grid]],
    ushort group [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint k = KT * C;
    constexpr short ld = CONV_BK + sizeof(float4) / sizeof(float);
    using LoaderA = mlx::steel::BlockLoader<float, CONV_BM, CONV_BK, ld, 1, WINOGRAD_THREADS>;
    using LoaderB = mlx::steel::BlockLoader<float, CONV_BN, CONV_BK, ld, 1, WINOGRAD_THREADS>;
    using MMA = mlx::steel::BlockMMA<
        float, float, CONV_BM, CONV_BN, CONV_BK, CONV_WM, CONV_WN, false, true, ld, ld>;
    threadgroup float a[CONV_BM * ld];
    threadgroup float b[CONV_BN * ld];

    const uint m0 = block.x * CONV_BM;
    const uint n0 = block.y * CONV_BN;
    const uint coord = block.z / F;
    const uint f = block.z % F;
    const short m_rows = short(min(uint(CONV_BM), TILES - m0));
    const short n_rows = short(min(uint(CONV_BN), N - n0));
    LoaderA load_a(v + (size_t(coord) * TILES + m0) * (SOURCES * C) + f * C,
                   SOURCES * C, a, group, lane);
    LoaderB load_b(u + (size_t(coord) * N + n0) * k, k, b, group, lane);
    MMA mma(group, lane);
    for (uint k0 = 0; k0 < k; k0 += CONV_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const short cols = short(min(uint(CONV_BK), k - k0));
        if (m_rows == CONV_BM && cols == CONV_BK) {
            load_a.load_unsafe();
        } else {
            load_a.load_safe(short2(cols, m_rows));
        }
        if (n_rows == CONV_BN && cols == CONV_BK) {
            load_b.load_unsafe();
        } else {
            load_b.load_safe(short2(cols, n_rows));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.mma(a, b);
        load_a.next();
        load_b.next();
    }
    mma.store_result_safe(m + (size_t(block.z) * TILES + m0) * N + n0, N, short2(n_rows, m_rows));
}
#endif
