// SPDX-License-Identifier: Apache-2.0
// Derived from scratchy #1769 §§4,6 and diffusers 0.43.0 (423ab905),
// src/diffusers/models/autoencoders/autoencoder_kl_wan.py:31,167-176,282-294.

#include <metal_stdlib>
#include "baked.h"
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

// #1770 declaration (SCRATCHY_DECLARE, feat/generated-forward; a comment on main, whose baked.h has none):
// SCRATCHY_DECLARE(Conv3d,
//     symbol(conv3d_{act}),
//     claims(conv3d(x, w, past) -> out),
//     bind(F = frames, H = h, W = w, C = c, N = n, KT = kt, KH = kh, KW = kw),
//     grid(div_ceil(F * H * W * N, 256), 1, 1),
//     threads(256, 1, 1),
//     writes(past),
//     after(Conv3dStorePast))
//
// x and out are raster rows (f, h, w), with channels contiguous. The weight
// stays in checkpoint order (n, c, t, kh, kw). Bias is a separate op.
template <typename T>
[[kernel]] void conv3d_impl(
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
    const uint taps = KT * KH * KW;

    float acc = 0.0f;
    for (uint c = 0; c < C; ++c) {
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
                    const uint xi = (uint(ih) * W + uint(iw)) * C + c;
                    const uint wi = (n * C + c) * taps + (t * KH + kh) * KW + kw;
                    acc = fma(float(input[xi]), float(w[wi]), acc);
                }
            }
        }
    }
    out[gid] = T(acc);
}

SCRATCHY_KERNEL(conv3d_bf16, conv3d_impl<bfloat>)
SCRATCHY_KERNEL(conv3d_f16, conv3d_impl<half>)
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
