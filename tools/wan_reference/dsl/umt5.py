# SPDX-License-Identifier: Apache-2.0
# Derived from scratchy #1769 §3.1 and transformers 5.27.1 (7c104998)
# models/umt5/modeling_umt5.py: UMT5LayerNorm :60-81 (T5 RMS norm, no mean
# subtraction), UMT5DenseGatedActDense :107-126 (gated-gelu, `gelu_new`),
# UMT5Attention :209-222 (unscaled scores, bias-free projections) with a
# relative attention bias in every block :374-382.
"""The Wan2.1 text encoder (umT5-xxl, encoder-only), a draft for #1770.

Written in the #1770 Model-row form: a declared input
(`def umt5(input_ids)`), no `@forward` — main's parser
(parse_python.rs:628-632) still refuses parameters, so this draft lives in
tools/wan_reference/, outside every scanner. It runs only under the torch
shims (shims.make_env): `attention(q, k, v, bias)` is the 4-argument
relative-bias form with unscaled scores; `rmsnorm` is T5's scale-only norm.
"""

def umt5(input_ids):
    hidden_states = embed(input_ids, shared)
    for layer in range(num_hidden_layers):
        normed = rmsnorm(hidden_states, attn_norm[layer])
        q = gemm(normed, attn.q[layer])
        k = gemm(normed, attn.k[layer])
        v = gemm(normed, attn.v[layer])
        attn_out = attention(q, k, v, attn.relative_attention_bias[layer])
        hidden_states = add(gemm(attn_out, attn.o[layer]), hidden_states)
        normed = rmsnorm(hidden_states, ff_norm[layer])
        gate = gelu(gemm(normed, ff.gate[layer]))
        up = gemm(normed, ff.up[layer])
        hidden_states = add(gemm(gate * up, ff.down[layer]), hidden_states)
    hidden_states = rmsnorm(hidden_states, final_layer_norm)
    return hidden_states
