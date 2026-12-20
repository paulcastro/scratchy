# SPDX-License-Identifier: Apache-2.0
# Derived from scratchy #1769 §3.4 and diffusers 0.43.0 (423ab905)
# models/autoencoders/autoencoder_kl_wan.py: WanCausalConv3d :166-176 (the
# two-frame causal pad and the cache prepend), WanRMS_norm :185-211
# (F.normalize(x)·√D·gamma — vae/config.json has no eps key, so arch.json
# states 1e-24/D per norm width), WanResample :273-316 (the frame-0 "Rep"
# skip :276-280, the doubling reshape :291-301, nearest-exact 2x and the
# 3x3 conv :303-306), WanResidualBlock :326-395 (the shortcut first, then
# norm→silu→conv twice), WanAttentionBlock :398-436 (one head of 384 over
# one frame's rows, chunk order q, k, v), WanMidBlock :448-470, WanUpBlock
# :740-789 (`first_chunk` is accepted and ignored — the frame-0 skip is
# the cache's "Rep"), WanDecoder3d :807-920, AutoencoderKLWan._decode
# :1191-1216 (post_quant_conv once, then one decoder call per latent
# frame; the clamp at :1214 is not this file's).
"""The Wan2.1 VAE decoder, a draft for #1770.

#1770 Model-row form: declared inputs (`def wan_vae(latent, past, frame)`),
no `@forward` — main's parser (parse_python.rs:628-632) still refuses
parameters, so this draft lives in tools/wan_reference/, outside every
scanner. It runs only under the torch shims (shims.make_env):
`rmsnorm(x, w)` is the VAE's channel norm (eps per width, arch.json
`layer_norm_eps_by_width`); `conv3d(x, w, [h, w], past)` is the causal conv
with its two-frame cache — one region per call site, numbered over this
file's source so both classes of `frame < 1` agree, including the two
doubling sites frame 0 skips (their regions stay zero, the "Rep" pad);
`gather_rows` applies an index table once per frame group; a 1x1(x1) conv
is a gemm; `attention(q, k, v)` is one head over the frame's rows.

P5 outcome B (the move rule frees buffers in a flat body): the decoder is
#1769 §3.4's flat listing — no loop, every block written out once, one
latent frame per call, the two classes `frame < 1` (1 video frame) and
later (4 video frames). Outcome A (a scope per block) would split the flat
body at these carriers, each called from `wan_vae`:

- `wan_vae_res(x, past, grid)` — each of the 14 residual blocks: mid0,
  mid1, up0.res0-2, up1.res0-2, up2.res0-2, up3.res0-2 (up1.res0 also
  carries the shortcut gemm);
- `wan_vae_attn(x)` — the mid attention, one head of 384;
- `wan_vae_up(x, past, grid, double)` — the three upsamplers upa and upb
  (both frame-doubling) and upc (spatial 2x only).

The gate is identical either way: the torch output is the same.
"""

def wan_vae(latent, past, frame):
    x = reshape(latent, [grid_rows, z_dim])                                  # patch rows → the frame's [h0·w0, z_dim]
    x = gather_rows(x, unpatch_index)                                        # patch order → raster order
    x = bias_add(row_mul(x, latents_std), latents_mean)                      # de-normalize: the latents_std table holds config.latents_std
    x = bias_add(gemm(x, post_quant_conv), post_quant_conv.bias)             # a 1x1x1 conv is a gemm
    x = bias_add(conv3d(x, conv_in, [h0, w0], past), conv_in.bias)
    # mid_block.resnets.0
    h = silu(rmsnorm(x, mid0.norm1))
    h = bias_add(conv3d(h, mid0.conv1, [h0, w0], past), mid0.conv1.bias)
    h = silu(rmsnorm(h, mid0.norm2))
    h = bias_add(conv3d(h, mid0.conv2, [h0, w0], past), mid0.conv2.bias)
    x = add(h, x)
    # mid_block.attentions.0: one head of 384 over the frame's rows
    n = rmsnorm(x, mid_attn.norm)
    qkv = bias_add(gemm(n, mid_attn.to_qkv), mid_attn.to_qkv.bias)
    (q, kv) = split(qkv, [c0, c0x2])
    (k, v) = split(kv, [c0, c0])
    a = attention(q, k, v)
    x = add(bias_add(gemm(a, mid_attn.proj), mid_attn.proj.bias), x)
    # mid_block.resnets.1
    h = silu(rmsnorm(x, mid1.norm1))
    h = bias_add(conv3d(h, mid1.conv1, [h0, w0], past), mid1.conv1.bias)
    h = silu(rmsnorm(h, mid1.norm2))
    h = bias_add(conv3d(h, mid1.conv2, [h0, w0], past), mid1.conv2.bias)
    x = add(h, x)
    # up_blocks.0
    h = silu(rmsnorm(x, up0.res0.norm1))
    h = bias_add(conv3d(h, up0.res0.conv1, [h0, w0], past), up0.res0.conv1.bias)
    h = silu(rmsnorm(h, up0.res0.norm2))
    h = bias_add(conv3d(h, up0.res0.conv2, [h0, w0], past), up0.res0.conv2.bias)
    x = add(h, x)
    h = silu(rmsnorm(x, up0.res1.norm1))
    h = bias_add(conv3d(h, up0.res1.conv1, [h0, w0], past), up0.res1.conv1.bias)
    h = silu(rmsnorm(h, up0.res1.norm2))
    h = bias_add(conv3d(h, up0.res1.conv2, [h0, w0], past), up0.res1.conv2.bias)
    x = add(h, x)
    h = silu(rmsnorm(x, up0.res2.norm1))
    h = bias_add(conv3d(h, up0.res2.conv1, [h0, w0], past), up0.res2.conv1.bias)
    h = silu(rmsnorm(h, up0.res2.norm2))
    h = bias_add(conv3d(h, up0.res2.conv2, [h0, w0], past), up0.res2.conv2.bias)
    x = add(h, x)
    # up_blocks.0.upsamplers.0: frame doubling, then the spatial 2x
    if frame < 1:
        x = x * 1.0                                                          # the clip's first latent frame is not doubled ("Rep")
    else:
        y = bias_add(conv3d(x, upa.time_conv, [h0, w0], past), upa.time_conv.bias)
        y = reshape(y, [rows_x2_a, c0])
        x = gather_rows(y, frames2x_index_a)                                 # first c0 columns are the earlier frame
    x = gather_rows(x, up2x_index_a)
    x = bias_add(conv3d(x, upa.resample, [h1, w1]), upa.resample.bias)
    # up_blocks.1
    s = bias_add(gemm(x, up1.res0.shortcut), up1.res0.shortcut.bias)         # the one block that changes width
    h = silu(rmsnorm(x, up1.res0.norm1))
    h = bias_add(conv3d(h, up1.res0.conv1, [h1, w1], past), up1.res0.conv1.bias)
    h = silu(rmsnorm(h, up1.res0.norm2))
    h = bias_add(conv3d(h, up1.res0.conv2, [h1, w1], past), up1.res0.conv2.bias)
    x = add(h, s)
    h = silu(rmsnorm(x, up1.res1.norm1))
    h = bias_add(conv3d(h, up1.res1.conv1, [h1, w1], past), up1.res1.conv1.bias)
    h = silu(rmsnorm(h, up1.res1.norm2))
    h = bias_add(conv3d(h, up1.res1.conv2, [h1, w1], past), up1.res1.conv2.bias)
    x = add(h, x)
    h = silu(rmsnorm(x, up1.res2.norm1))
    h = bias_add(conv3d(h, up1.res2.conv1, [h1, w1], past), up1.res2.conv1.bias)
    h = silu(rmsnorm(h, up1.res2.norm2))
    h = bias_add(conv3d(h, up1.res2.conv2, [h1, w1], past), up1.res2.conv2.bias)
    x = add(h, x)
    # up_blocks.1.upsamplers.0
    if frame < 1:
        x = x * 1.0
    else:
        y = bias_add(conv3d(x, upb.time_conv, [h1, w1], past), upb.time_conv.bias)
        y = reshape(y, [rows_x2_b, c0])
        x = gather_rows(y, frames2x_index_b)
    x = gather_rows(x, up2x_index_b)
    x = bias_add(conv3d(x, upb.resample, [h2, w2]), upb.resample.bias)
    # up_blocks.2
    h = silu(rmsnorm(x, up2.res0.norm1))
    h = bias_add(conv3d(h, up2.res0.conv1, [h2, w2], past), up2.res0.conv1.bias)
    h = silu(rmsnorm(h, up2.res0.norm2))
    h = bias_add(conv3d(h, up2.res0.conv2, [h2, w2], past), up2.res0.conv2.bias)
    x = add(h, x)
    h = silu(rmsnorm(x, up2.res1.norm1))
    h = bias_add(conv3d(h, up2.res1.conv1, [h2, w2], past), up2.res1.conv1.bias)
    h = silu(rmsnorm(h, up2.res1.norm2))
    h = bias_add(conv3d(h, up2.res1.conv2, [h2, w2], past), up2.res1.conv2.bias)
    x = add(h, x)
    h = silu(rmsnorm(x, up2.res2.norm1))
    h = bias_add(conv3d(h, up2.res2.conv1, [h2, w2], past), up2.res2.conv1.bias)
    h = silu(rmsnorm(h, up2.res2.norm2))
    h = bias_add(conv3d(h, up2.res2.conv2, [h2, w2], past), up2.res2.conv2.bias)
    x = add(h, x)
    # up_blocks.2.upsamplers.0: spatial 2x only, no frame doubling
    x = gather_rows(x, up2x_index_c)
    x = bias_add(conv3d(x, upc.resample, [h3, w3]), upc.resample.bias)
    # up_blocks.3
    h = silu(rmsnorm(x, up3.res0.norm1))
    h = bias_add(conv3d(h, up3.res0.conv1, [h3, w3], past), up3.res0.conv1.bias)
    h = silu(rmsnorm(h, up3.res0.norm2))
    h = bias_add(conv3d(h, up3.res0.conv2, [h3, w3], past), up3.res0.conv2.bias)
    x = add(h, x)
    h = silu(rmsnorm(x, up3.res1.norm1))
    h = bias_add(conv3d(h, up3.res1.conv1, [h3, w3], past), up3.res1.conv1.bias)
    h = silu(rmsnorm(h, up3.res1.norm2))
    h = bias_add(conv3d(h, up3.res1.conv2, [h3, w3], past), up3.res1.conv2.bias)
    x = add(h, x)
    h = silu(rmsnorm(x, up3.res2.norm1))
    h = bias_add(conv3d(h, up3.res2.conv1, [h3, w3], past), up3.res2.conv1.bias)
    h = silu(rmsnorm(h, up3.res2.norm2))
    h = bias_add(conv3d(h, up3.res2.conv2, [h3, w3], past), up3.res2.conv2.bias)
    x = add(h, x)
    # the head
    x = silu(rmsnorm(x, norm_out))
    frames = bias_add(conv3d(x, conv_out, [h3, w3], past), conv_out.bias)    # [frames·h3·w3, 3]
    return frames
