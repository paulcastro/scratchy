# SPDX-License-Identifier: Apache-2.0
# Derived from scratchy #1769 §3.2 and diffusers 0.43.0 (423ab905)
# models/transformers/transformer_wan.py: WanTimeTextImageEmbedding
# :309-328 (the time embedder and `time_proj`, :345), the text embedder
# (PixArt gelu-tanh projection), WanRotaryPosEmbed :355-416 with the
# adjacent-pair rotation :109-118, WanTransformerBlock :472-502 (the
# modulation order :483, the modulated norm :488, the gated residual
# :490, the weighted cross-attention norm :493 and cross-attention
# :494-495 with no rotation and no gate, the ffn norm :498 and gated
# residual :502), and WanTransformer3DModel :714 (the final table over
# the un-activated temb), :726-727 (patchify and unpatchify keep
# proj_out's column order through the loop).
"""The Wan2.1 denoiser (DiT), a draft for #1770.

#1770 Model-row form: declared inputs (`def wan_dit(latent, text,
t_freq, freqs)`), no `@forward` — main's parser (parse_python.rs:628-632)
still refuses parameters, so this draft lives in tools/wan_reference/,
outside every scanner. It runs under the torch shims (shims.make_env):
`attention(q, k, v)` is the 3-argument bidirectional form that reads K
and V at K's own row count (S text rows against N latent rows);
`rotate(q, k, freqs)` turns adjacent pairs; `rmsnorm` is the centred
norm's scale (the mean is subtracted first), and `gemm` takes its weight
in [K, N] orientation, so `patch_embedding` arrives reordered to
(dy, dx, channel) at load and the latent keeps proj_out's layout.

Element contract (transformer_wan.py:472-502, 339-345): the carried
`x` is bf16. `t_freq` and the time embedder are f32 — diffusers keeps
time_embedder in fp32 (_keep_in_fp32_modules), and its output `temb` is
narrowed once, where the forward rounds it
(`.type_as(encoder_hidden_states)`, :344), before the time projection
and the final modulation read it; `time_proj` stays bf16. The adaLN
rows — `bias_add(tproj, scale_shift_table[layer])`, its splits (shift1,
scale1, gate1, shift2, scale2, gate2) and the final shift/scale over
`concat(temb, temb)` — are f32, widened once at the table add
(diffusers' `scale_shift_table + temb.float()`). The three norms and
both gated residuals are computed in f32 and narrowed back to bf16 by
an explicit `cast` — one per modulated norm before its gemm and one
per gated residual (diffusers' `type_as(hidden_states)` at :488, :490,
:498, :502), plus norm2's own `type_as` at :493, the one narrowing the
§3.2 listing leaves implicit: without it the _cross_attention runs an
element wider than diffusers. P3 outcome A (implicit widening at the
first mixed op) is written; each outcome-B line (explicit `cast` to
f32) is the comment beneath it.
"""

def wan_dit(latent, text, t_freq, freqs):
    temb = bias_add(gemm(t_freq, time_embedder.linear_in), time_embedder.linear_in.bias)
    temb = bias_add(gemm(silu(temb), time_embedder.linear_out), time_embedder.linear_out.bias)
    temb = cast(temb, bf16)                                                       # type_as(encoder_hidden_states), :344
    tproj = bias_add(gemm(silu(temb), time_proj), time_proj.bias)                 # [1, 6·hidden]
    # P3 B: tproj = cast(bias_add(gemm(silu(temb), time_proj), time_proj.bias), f32)
    ctx = gelu(bias_add(gemm(text, text_embedder.linear_in), text_embedder.linear_in.bias))
    ctx = bias_add(gemm(ctx, text_embedder.linear_out), text_embedder.linear_out.bias)    # [S, hidden]
    x = bias_add(gemm(latent, patch_embedding), patch_embedding.bias)             # [N, hidden]
    for layer in range(num_hidden_layers):
        mod = bias_add(tproj, scale_shift_table[layer])                           # a table row: G3
        # P3 B: mod = bias_add(cast(tproj, f32), scale_shift_table[layer])
        (shift1, mod) = split(mod, [hidden_size, hidden5])
        (scale1, mod) = split(mod, [hidden_size, hidden4])
        (gate1, mod) = split(mod, [hidden_size, hidden3])
        (shift2, mod) = split(mod, [hidden_size, hidden2])
        (scale2, gate2) = split(mod, [hidden_size, hidden_size])
        n = bias_add(rmsnorm(sub(x, mean(x)), scale1 + 1.0), shift1)              # the centred norm, rows from activations: G4
        # P3 B: n = bias_add(rmsnorm(sub(cast(x, f32), mean(cast(x, f32))), scale1 + 1.0), shift1)
        n = cast(n, bf16)                                                         # type_as(hidden_states), :488
        q = rmsnorm(bias_add(gemm(n, attn1.to_q[layer]), attn1.to_q.bias[layer]), attn1.norm_q[layer])
        k = rmsnorm(bias_add(gemm(n, attn1.to_k[layer]), attn1.to_k.bias[layer]), attn1.norm_k[layer])
        v = bias_add(gemm(n, attn1.to_v[layer]), attn1.to_v.bias[layer])
        (q, k) = rotate(q, k, freqs)
        a = attention(q, k, v)
        a = bias_add(gemm(a, attn1.to_out[layer]), attn1.to_out.bias[layer])
        x = cast(add(row_mul(a, gate1), x), bf16)                                 # the gated residual, :490
        # P3 B: x = cast(add(row_mul(cast(a, f32), gate1), x), bf16)
        n = bias_add(rmsnorm(sub(x, mean(x)), norm2[layer]), norm2.bias[layer])   # LayerNorm with weights, as locateanything.py:19-22
        # P3 B: n = bias_add(rmsnorm(sub(cast(x, f32), mean(cast(x, f32))), norm2[layer]), norm2.bias[layer])
        n = cast(n, bf16)                                                         # type_as(hidden_states), :493 — the one narrowing the §3.2 listing leaves implicit
        q = rmsnorm(bias_add(gemm(n, attn2.to_q[layer]), attn2.to_q.bias[layer]), attn2.norm_q[layer])
        k = rmsnorm(bias_add(gemm(ctx, attn2.to_k[layer]), attn2.to_k.bias[layer]), attn2.norm_k[layer])
        v = bias_add(gemm(ctx, attn2.to_v[layer]), attn2.to_v.bias[layer])
        a = attention(q, k, v)                                                    # K/V rows S ≠ Q rows N
        x = add(bias_add(gemm(a, attn2.to_out[layer]), attn2.to_out.bias[layer]), x)
        n = bias_add(rmsnorm(sub(x, mean(x)), scale2 + 1.0), shift2)
        # P3 B: n = bias_add(rmsnorm(sub(cast(x, f32), mean(cast(x, f32))), scale2 + 1.0), shift2)
        n = cast(n, bf16)                                                         # :498
        f = gelu(bias_add(gemm(n, ffn.proj_in[layer]), ffn.proj_in.bias[layer]))
        f = bias_add(gemm(f, ffn.proj_out[layer]), ffn.proj_out.bias[layer])
        x = cast(add(row_mul(f, gate2), x), bf16)                                 # :502
        # P3 B: x = cast(add(row_mul(cast(f, f32), gate2), x), bf16)
    (shift, scale) = split(bias_add(concat(temb, temb), scale_shift_table_out), [hidden_size, hidden_size])
    # P3 B: (shift, scale) = split(bias_add(cast(concat(temb, temb), f32), scale_shift_table_out), [hidden_size, hidden_size])
    n = bias_add(rmsnorm(sub(x, mean(x)), scale + 1.0), shift)
    # P3 B: n = bias_add(rmsnorm(sub(cast(x, f32), mean(cast(x, f32))), scale + 1.0), shift)
    n = cast(n, bf16)
    velocity = bias_add(gemm(n, proj_out), proj_out.bias)                         # [N, 64]
    return velocity
