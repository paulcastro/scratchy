# SPDX-License-Identifier: Apache-2.0
"""ShimTests: each Wan shim, reached through `make_env` in its DSL call form,
against the upstream module it stands in for."""

import ast
import inspect
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d, WanRMS_norm
from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
from transformers import UMT5Config
from transformers.models.umt5.modeling_umt5 import UMT5Attention

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shims  # noqa: E402

torch.manual_seed(1770)


def run(snippet, bounds=None, weights=None, inputs=None):
    env = shims.make_env(bounds or {}, weights or {}, inputs or {})
    shims.run_carrier(snippet, env)
    return env


def rows(t):
    """`[1, C, F, H, W]` → DSL rows `[F·H·W, C]` in (f, h, w) order."""
    return t[0].permute(1, 2, 3, 0).reshape(-1, t.shape[1])


def l2norm_ref(x, w):
    """Wan's VAE RMS_norm (autoencoder_kl_wan.py:203-211, bias=False): F.normalize(x)·√D·w."""
    return F.normalize(x, dim=-1) * x.shape[-1] ** 0.5 * w


def upstream_apply_rotary_emb():
    """diffusers 0.43.0's own rotation, lifted verbatim from the installed pin:
    the nested `apply_rotary_emb` WanTransformer3DModel's attention calls
    (transformer_wan.py:104-115). The pinned oracle itself runs, never a
    restatement here — if the pin changes, the test follows it."""
    import diffusers.models.transformers.transformer_wan as transformer_wan

    function = next(
        node
        for node in ast.walk(ast.parse(inspect.getsource(transformer_wan)))
        if isinstance(node, ast.FunctionDef) and node.name == "apply_rotary_emb"
    )
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), transformer_wan.__file__, "exec"), scope)
    return scope["apply_rotary_emb"]


class ShimTests(unittest.TestCase):
    def close(self, a, b, tol=1e-5):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)

    def test_oracle_left_unchanged_names_resolve(self):
        env = run("y = embed(ids, shared)\n", inputs={"ids": torch.tensor([2, 0]), "shared": torch.eye(3)})
        self.close(env["y"], torch.eye(3)[[2, 0]])

    def test_row_mul(self):
        x, r = torch.randn(5, 8), torch.randn(1, 8)
        self.close(run("y = row_mul(x, r)\n", inputs={"x": x, "r": r})["y"], x * r)

    def test_gather_rows_permutation(self):
        x = torch.randn(12, 4)
        idx = shims.RowIndex(rows_in=4, table=(3, 0, 2, 1))
        y = run("y = gather_rows(x, idx)\n", inputs={"x": x, "idx": idx})["y"]
        want = torch.cat([x[g * 4 + torch.tensor(idx.table)] for g in range(3)])
        self.assertTrue(torch.equal(y, want))

    def test_gather_rows_nearest_2x_upsample(self):
        h, w, groups = 2, 3, 2
        table = tuple((i // 2) * w + (j // 2) for i in range(2 * h) for j in range(2 * w))
        idx = shims.RowIndex(rows_in=h * w, table=table)
        x = torch.randn(groups * h * w, 5)
        y = run("y = gather_rows(x, idx)\n", inputs={"x": x, "idx": idx})["y"]
        self.assertEqual(y.shape[0], groups * 4 * h * w)
        img = x.view(groups, h, w, 5).permute(0, 3, 1, 2)
        want = F.interpolate(img, scale_factor=2, mode="nearest").permute(0, 2, 3, 1).reshape(-1, 5)
        self.assertTrue(torch.equal(y, want))

    def test_gather_rows_per_group_not_global(self):
        x = torch.randn(8, 2)
        idx = shims.RowIndex(rows_in=4, table=(1, 0, 3, 2))
        y = run("y = gather_rows(x, idx)\n", inputs={"x": x, "idx": idx})["y"]
        self.assertFalse(torch.equal(y, x[torch.tensor(idx.table * 2)]))

    def conv_pair(self, cin, cout, taps):
        ref = WanCausalConv3d(cin, cout, taps, padding=tuple(t // 2 for t in taps)).float().eval()
        return ref, ref.weight.detach()

    def test_conv3d_matches_causal_conv_over_chunks(self):
        ref, w = self.conv_pair(3, 4, (3, 3, 3))
        clip = torch.randn(1, 3, 2, 4, 5)
        past = shims.ConvCache()
        got, cache_x = [], None
        with torch.no_grad():
            for f in range(2):
                chunk = clip[:, :, f:f + 1]
                env = run("y = conv3d(x, w, [4, 5], past)\n", weights={"w": w}, inputs={"x": rows(chunk), "past": past})
                want = ref(chunk, cache_x)
                cache_x = torch.cat([cache_x, chunk], dim=2)[:, :, -2:] if cache_x is not None else chunk
                self.close(env["y"] + ref.bias, rows(want))

    def test_conv3d_stale_past_differs(self):
        ref, w = self.conv_pair(3, 4, (3, 3, 3))
        chunk = torch.randn(1, 3, 1, 4, 5)
        past = shims.ConvCache()
        past.regions[0] = torch.randn(2, 4, 5, 3)
        with torch.no_grad():
            y = run("y = conv3d(x, w, [4, 5], past)\n", weights={"w": w}, inputs={"x": rows(chunk), "past": past})["y"]
            want = rows(ref(chunk))
        self.assertFalse(torch.allclose(y + ref.bias, want, atol=1e-4))

    TWO_SITES = "a = conv3d(x, wa, [4, 5], past)\nb = conv3d(reshape(z, [6, 2]), wb, [2, 3], past)\n"

    def test_conv_cache_two_sites_over_three_frames(self):
        ra, wa = self.conv_pair(3, 4, (3, 3, 3))
        rb, wb = self.conv_pair(2, 5, (3, 1, 1))
        past = shims.ConvCache()
        ca = cb = None
        with torch.no_grad():
            for f in range(3):
                xa, xb = torch.randn(1, 3, 1, 4, 5), torch.randn(1, 2, 1, 2, 3)
                env = run(self.TWO_SITES, weights={"wa": wa, "wb": wb}, inputs={"x": rows(xa), "z": rows(xb), "past": past})
                self.close(env["a"] + ra.bias, rows(ra(xa, ca)))
                self.close(env["b"] + rb.bias, rows(rb(xb, cb)))
                ca = xa if ca is None else torch.cat([ca, xa], dim=2)[:, :, -2:]
                cb = xb if cb is None else torch.cat([cb, xb], dim=2)[:, :, -2:]
        self.assertEqual(sorted(past.regions), [0, 1])

    def test_conv_cache_shared_region_fails(self):
        ra, wa = self.conv_pair(2, 4, (3, 1, 1))
        rb, wb = self.conv_pair(2, 5, (3, 1, 1))
        past = shims.ConvCache()
        snippet = "a = conv3d(x, wa, [2, 3], past.site(0))\nb = conv3d(z, wb, [2, 3], past.site(0))\n"
        ca = cb = None
        mismatch = False
        with torch.no_grad():
            for f in range(3):
                xa, xb = torch.randn(1, 2, 1, 2, 3), torch.randn(1, 2, 1, 2, 3)
                env = shims.make_env({}, {"wa": wa, "wb": wb}, {"x": rows(xa), "z": rows(xb), "past": past})
                exec(snippet, env)
                ok_a = torch.allclose(env["a"] + ra.bias, rows(ra(xa, ca)), atol=1e-5)
                ok_b = torch.allclose(env["b"] + rb.bias, rows(rb(xb, cb)), atol=1e-5)
                mismatch |= not (ok_a and ok_b)
                ca = xa if ca is None else torch.cat([ca, xa], dim=2)[:, :, -2:]
                cb = xb if cb is None else torch.cat([cb, xb], dim=2)[:, :, -2:]
        self.assertTrue(mismatch, "one region shared by two sites must break one of them")

    def test_conv_cache_site_skipped_on_frame_zero(self):
        snippet = (
            "a = conv3d(x, wa, [2, 3], past)\n"
            "if frame < 1:\n    b = x\n"
            "else:\n    b = conv3d(x, wb, [2, 3], past)\n"
        )
        self.assertEqual(shims.number_conv_sites(snippet).count("past.site(1)"), 1)
        ra, wa = self.conv_pair(2, 4, (3, 1, 1))
        rb, wb = self.conv_pair(2, 2, (3, 1, 1))
        past = shims.ConvCache()
        x0, x1 = torch.randn(1, 2, 1, 2, 3), torch.randn(1, 2, 1, 2, 3)
        with torch.no_grad():
            run(snippet, bounds={"frame": 0}, weights={"wa": wa, "wb": wb}, inputs={"x": rows(x0), "past": past})
            self.assertNotIn(1, past.regions)
            env = run(snippet, bounds={"frame": 1}, weights={"wa": wa, "wb": wb}, inputs={"x": rows(x1), "past": past})
            self.close(env["b"] + rb.bias, rows(rb(x1)))

    def test_rotate_matches_wan_rotary(self):
        heads, head_dim, f, h, w = 2, 12, 2, 2, 3
        rope = WanRotaryPosEmbed(head_dim, (1, 1, 1), max_seq_len=16)
        cos, sin = rope(torch.zeros(1, 1, f, h, w))
        angles = torch.atan2(sin[0, :, 0, 1::2], cos[0, :, 0, 0::2]).float()
        q, k = torch.randn(f * h * w, heads * head_dim), torch.randn(f * h * w, heads * head_dim)
        env = run("(qr, kr) = rotate(q, k, freqs)\n", inputs={"q": q, "k": k, "freqs": angles})
        apply_rotary_emb = upstream_apply_rotary_emb()
        for got, x in ((env["qr"], q), (env["kr"], k)):
            want = apply_rotary_emb(x.view(1, -1, heads, head_dim), cos, sin).reshape(x.shape)
            self.close(got, want)

    def umt5(self, n):
        cfg = UMT5Config(d_model=32, d_kv=8, num_heads=4, relative_attention_num_buckets=32,
                         relative_attention_max_distance=128, is_decoder=False, dropout_rate=0.0)
        cfg._attn_implementation = "eager"
        return UMT5Attention(cfg, has_relative_attention_bias=True, layer_idx=0).eval()

    def test_attention_4_args_matches_umt5(self):
        n = 140
        att = self.umt5(n)
        x = torch.randn(1, n, 32)
        with torch.no_grad():
            want, _ = att(x)
            env = run(
                "a = gemm(attention(gemm(x, wq), gemm(x, wk), gemm(x, wv), bias), wo)\n",
                weights={"wq": att.q.weight.T, "wk": att.k.weight.T, "wv": att.v.weight.T,
                         "wo": att.o.weight.T, "bias": att.relative_attention_bias.weight},
                inputs={"x": x[0]},
            )
        self.close(env["a"], want[0], tol=1e-4)

    def test_attention_3_args_reads_k_rows(self):
        n, s, heads, hd = 6, 11, 2, 8
        q, k, v = torch.randn(n, heads * hd), torch.randn(s, heads * hd), torch.randn(s, heads * hd)
        env = run("a = attention(q, k, v)\n", bounds={"num_attention_heads": heads}, inputs={"q": q, "k": k, "v": v})
        sh = lambda t: t.view(-1, heads, hd).transpose(0, 1)
        want = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(0, 1).reshape(n, -1)
        self.close(env["a"], want)

    def test_attention_3_args_reads_v_head_width(self):
        # V carries its own head width (Vd != Hd) beside S != N, as the oracle's
        # paged form and native SDPA both allow (#1769 §4's separately declared Vd).
        n, s, heads, dq, dv = 6, 11, 2, 8, 4
        q = torch.randn(n, heads * dq)
        k = torch.randn(s, heads * dq)
        v = torch.randn(s, heads * dv)
        env = run("a = attention(q, k, v)\n", bounds={"num_attention_heads": heads}, inputs={"q": q, "k": k, "v": v})
        sh = lambda t: t.view(-1, heads, t.shape[-1] // heads).transpose(0, 1)
        want = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(0, 1).reshape(n, -1)
        self.assertEqual(env["a"].shape, (n, heads * dv))
        self.close(env["a"], want)

    def test_oracle_attention_cannot_read_k_rows(self):
        n, s, heads, hd = 6, 11, 2, 8
        q, k, v = torch.randn(n, heads * hd), torch.randn(s, heads * hd), torch.randn(s, heads * hd)
        shims.STATE["attn"] = [{"q_heads": heads, "kv_heads": heads, "head_dim": hd, "scale": hd ** -0.5}]
        sh = lambda t: t.view(-1, heads, hd).transpose(0, 1)
        want = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(0, 1).reshape(n, -1)
        try:
            got = shims.oracle.attention(q, k, v)
        except RuntimeError:
            return
        self.assertFalse(torch.allclose(got, want, atol=1e-4))

    def test_cast(self):
        # Values, not just the dtype: on nonzero input the shim must be bit-exact
        # against torch's own .to() — a zeros_like mutant fails here.
        x = torch.randn(3, 4)
        y = run("y = cast(x, bf16)\n", inputs={"x": x})["y"]
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(y, x.to(torch.bfloat16)))


class VaeNormTests(unittest.TestCase):
    """The VAE uses `rmsnorm` at eps = 1e-24/D, which equals F.normalize(x)·√D above ‖x‖₂ ≈ 1e-12."""

    WIDTHS = (96, 192, 384)

    def norm(self, x, d):
        shims.STATE["rms_eps"] = 1e-24 / d
        return run("y = rmsnorm(x, g)\n", weights={"g": torch.ones(d)}, inputs={"x": x})["y"]

    def test_zero_vector_gives_zero(self):
        for d in self.WIDTHS:
            y = self.norm(torch.zeros(2, d), d)
            self.assertFalse(torch.isnan(y).any())
            self.assertTrue(torch.equal(y, torch.zeros(2, d)))

    def test_normal_inputs_match_rms_norm(self):
        for d in self.WIDTHS:
            x, g = torch.randn(64, d), torch.randn(d)
            shims.STATE["rms_eps"] = 1e-24 / d
            y = run("y = rmsnorm(x, g)\n", weights={"g": g}, inputs={"x": x})["y"]
            module = WanRMS_norm(d, channel_first=False, images=False, bias=False)
            with torch.no_grad():
                module.gamma.copy_(g)
                want = module(x)
            torch.testing.assert_close(y, want, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(y, l2norm_ref(x, g), rtol=1e-6, atol=1e-6)

    def test_below_floor_is_the_one_difference(self):
        """Below ‖x‖₂ ≈ 1e-12, F.normalize floors the norm at 1e-12 while rmsnorm's eps
        sits under the mean square, so they differ (0.5 vs 0.447 per element here)."""
        for d in self.WIDTHS:
            x = torch.full((1, d), 5e-13 / d ** 0.5)
            self.assertFalse(torch.allclose(self.norm(x, d), l2norm_ref(x, torch.ones(d)), rtol=1e-3))


if __name__ == "__main__":
    unittest.main()
