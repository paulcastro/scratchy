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
    using MMA = mlx::steel::BlockMMA<
        T, T, CONV_BM, CONV_BN, CONV_BK, CONV_WM, CONV_WN, false, true, ld, ld>;
    using WeightLoader = mlx::steel::BlockLoader<T, CONV_BN, CONV_BK, ld, 1, threads>;
    threadgroup T a[CONV_BM * ld];
    threadgroup T b[CONV_BN * ld];

    const uint m0 = block.x * CONV_BM;
    const uint n0 = block.y * CONV_BN;
    const short m_rows = short(min(uint(CONV_BM), F * H * W - m0));
    const short n_rows = short(min(uint(CONV_BN), N - n0));
    constexpr uint K = KT * KH * KW * C;
    const int tid = group * 32 + lane;
    const int k_lane = tid % CONV_BK;
    MMA mma(group, lane);
    WeightLoader load_b(w + size_t(n0) * K, K, b, group, lane);

    for (uint k0 = 0; k0 < K; k0 += CONV_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const short k_cols = short(min(uint(CONV_BK), K - k0));
        // Gather only this tile of the logical im2col matrix. Adjacent K lanes
        // read adjacent channels wherever the run stays within one tap.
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
