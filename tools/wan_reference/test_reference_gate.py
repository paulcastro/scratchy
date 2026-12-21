# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Wan table recipes and shared reference gate."""

import ast
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
from diffusers.models.embeddings import Timesteps
from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
from transformers import UMT5EncoderModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_gate as gate
import tables
from shims import gather_rows


class TablesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
        self.scheduler.set_timesteps(50)

    def test_sigmas_match_diffusers_bit_for_bit(self) -> None:
        actual = tables.sigmas(50, 3.0)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, self.scheduler.sigmas))

    def test_dt_matches_each_scheduler_step_bit_for_bit(self) -> None:
        actual = tables.dt(tables.sigmas(50, 3.0))
        # A unit velocity at zero latent exposes exactly the scheduler's dt.
        one, zero = torch.ones(1), torch.zeros(1)
        expected = torch.cat(
            [self.scheduler.step(one, t, zero).prev_sample for t in self.scheduler.timesteps]
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_linspace_1_to_0_is_not_diffusers(self) -> None:
        u = np.linspace(1, 0, 51)  # 50 real steps and a terminal zero
        old = float((3 * u / (1 + 2 * u))[-2])
        real = self.scheduler.sigmas[-2].item()
        self.assertAlmostEqual(old, 0.0577, places=4)
        self.assertAlmostEqual(real, 0.0089, places=4)
        self.assertNotEqual(old, real)

    def test_t_freq_matches_wan_time_projection(self) -> None:
        times = self.scheduler.timesteps[[0, 13, 49]]
        for dim in (256, 17):
            with self.subTest(dim=dim):
                expected = Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)(times)
                self.assertLessEqual(gate.relative_error(tables.t_freq(times, dim), expected), 1e-6)
        self.assertEqual(tables.t_freq(12.5).shape, (1, 256))

    def _rope_errors(self, shape: tuple[int, int, int]) -> tuple[float, float]:
        frames, h, w = shape
        dim = 128
        rope = WanRotaryPosEmbed(dim, (1, 1, 1), max_seq_len=max(shape))
        cos, sin = rope(torch.zeros(1, 1, frames, h, w))
        angles = tables.rope_angles(frames, h, w, dim)
        self.assertEqual(angles.shape, (frames * h * w, dim // 2))
        return (
            gate.relative_error(angles.cos(), cos[0, :, 0, 0::2]),
            gate.relative_error(angles.sin(), sin[0, :, 0, 1::2]),
        )

    def test_rope_angles_match_wan_adjacent_pairs(self) -> None:
        # diffusers transformer_wan.py:375 otherwise selects the MPS f32 fallback even on CPU.
        with gate.cpu_reference_precision():
            for shape in ((2, 3, 7), (4, 5, 52)):
                with self.subTest(shape=shape):
                    cos_error, sin_error = self._rope_errors(shape)
                    self.assertLessEqual(cos_error, 1e-6)
                    self.assertLessEqual(sin_error, 1e-6)

    def test_rope_mps_fallback_is_f32_only(self) -> None:
        shape = (4, 5, 52)
        with patch.object(torch.backends.mps, "is_available", return_value=True):
            with gate.cpu_reference_precision():
                stable = self._rope_errors(shape)
            fallback = self._rope_errors(shape)
        for component, stable_error, fallback_error in zip(("cos", "sin"), stable, fallback, strict=True):
            with self.subTest(component=component):
                self.assertGreater(fallback_error, stable_error)  # Also strictly greater than zero.
                self.assertLess(fallback_error, 1e-5)

    def test_unpatch_index_restores_raster_order(self) -> None:
        h, w, ph, pw = 4, 6, 2, 3
        pixels = torch.arange(h * w).reshape(h, w)
        patches = pixels.unfold(0, ph, ph).unfold(1, pw, pw).reshape(-1, 1)
        table = tables.unpatch_index(h, w, (ph, pw))
        self.assertEqual((table.rows_in, len(table.table)), (h * w, h * w))
        self.assertTrue(torch.equal(gather_rows(patches, table), pixels.reshape(-1, 1)))

    def test_frames2x_tables_keep_early_phase_first_within_each_frame(self) -> None:
        for builder, h, w in ((tables.frames2x_index_a, 2, 3), (tables.frames2x_index_b, 4, 6)):
            with self.subTest(h=h, w=w):
                n = h * w
                phases = torch.arange(2 * n * 2).reshape(2, n, 2)
                expected = phases.transpose(1, 2).reshape(-1, 1)
                table = builder(h, w)
                self.assertEqual((table.rows_in, len(table.table)), (2 * n, 2 * n))
                self.assertTrue(torch.equal(gather_rows(phases.reshape(-1, 1), table), expected))

    def test_up2x_tables_duplicate_each_pixel_in_both_spatial_axes(self) -> None:
        for builder, h, w in (
            (tables.up2x_index_a, 2, 3),
            (tables.up2x_index_b, 4, 6),
            (tables.up2x_index_c, 8, 12),
        ):
            with self.subTest(h=h, w=w):
                pixels = torch.arange(h * w, dtype=torch.float32).reshape(1, 1, h, w)
                expected = torch.nn.functional.interpolate(pixels, scale_factor=2, mode="nearest-exact")
                table = builder(h, w)
                self.assertEqual((table.rows_in, len(table.table)), (h * w, 4 * h * w))
                self.assertTrue(
                    torch.equal(gather_rows(pixels.reshape(-1, 1), table), expected.reshape(-1, 1))
                )


class GateTests(unittest.TestCase):
    def test_decode_unclamped_preserves_raw_cached_and_unpatchified_frames(self) -> None:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.random.default_generator.manual_seed(1770)
            vae = AutoencoderKLWan(
                base_dim=4,
                z_dim=2,
                dim_mult=[1, 2],
                num_res_blocks=1,
                temperal_downsample=[True],
                patch_size=2,
                out_channels=12,
            ).eval()
            vae.decoder.conv_out.weight.mul_(12)
            vae.decoder.conv_out.bias.add_(2)
            z = torch.randn(1, 2, 3, 2, 3)

            # Assemble the raw frame chunks captured from the real _decode call.
            chunks: list[torch.Tensor] = []
            handle = vae.decoder.register_forward_hook(lambda _module, _args, output: chunks.append(output))
            try:
                clamped = vae._decode(z).sample
            finally:
                handle.remove()
            expected = unpatchify(torch.cat(chunks, dim=2), patch_size=2)
            actual = gate.decode_unclamped(vae, z)
            self.assertGreater(expected.abs().max().item(), 1)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(vae.decode(z).sample, clamped))
            self.assertTrue(torch.equal(clamped, expected.clamp(-1, 1)))
            self.assertFalse(torch.equal(actual, clamped))

    def test_shared_gate_compares_real_mapped_weights_from_preferred_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            draft = repo / "tools/wan_reference"
            compiled = repo / "crates/models/arch/dsl"
            configs = draft / "configs/umt5"
            for directory in (configs, draft / "dsl", compiled):
                directory.mkdir(parents=True)
            (draft / "dsl/umt5.py").write_text("def umt5(ids): return ids\n", encoding="utf-8")
            (compiled / "umt5.py").write_text(
                "@forward\ndef umt5(ids):\n    return gemm(embed(ids, shared), attn.q[1])\n", encoding="utf-8"
            )
            (configs / "umt5-parity-tiny.json").write_text(
                '{"vocab_size": 16, "d_model": 8, "d_kv": 3, "d_ff": 12, "num_layers": 2, "num_heads": 2}',
                encoding="utf-8",
            )
            (configs / "arch.json").write_text(
                json.dumps(
                    {
                        "safetensors_layout": {"root": "encoder", "layered_subpath": "block"},
                        "top_level_weights": ["shared"],
                        "weight_leaf_renames": {"attn": "layer.0.SelfAttention"},
                    }
                ),
                encoding="utf-8",
            )
            options = gate.Options("umt5", 1770, False, None)

            def check(files: gate.CarrierFiles, opts: gate.Options) -> gate.Comparison:
                model = gate.build_reference(opts.carrier, files.config, opts.seed)
                self.assertIsInstance(model, UMT5EncoderModel)
                weights = gate.map_weights(
                    model, files.arch, (gate.WeightBinding("shared"), gate.WeightBinding("attn.q", layers=2))
                )
                call = gate.load_carrier(files.source, gate.Bindings({}, weights, {}))
                ids = torch.tensor([3, 5])
                expected = model.encoder.block[1].layer[0].SelfAttention.q(model.shared(ids))
                return gate.Comparison({"query": (call(ids), expected)})

            files = gate.resolve_files("umt5", repo)
            report, passed = gate.evaluate(files, options, check)
            self.assertTrue(passed, report)
            self.assertEqual(report["source"], str((compiled / "umt5.py").resolve()))
            self.assertLessEqual(report["rel_err"], gate.THRESHOLD)

    def test_eps_perturbation_changes_only_the_selected_carrier(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "wan-step.py"
            source.write_text("def wan_step(x):\n    return rmsnorm(x, gain)\n", encoding="utf-8")
            bindings = gate.Bindings({"layer_norm_eps": 1e-6}, {"gain": torch.ones(2)}, {})
            normal = gate.load_carrier(source, bindings)
            perturbed = gate.load_carrier(source, bindings, perturb="eps")
            x = torch.tensor([[0.01, -0.01]])
            expected = x / (0.01**2 + 1e-6) ** 0.5
            self.assertGreater(gate.relative_error(perturbed(x), expected), 1e-2)
            self.assertLessEqual(gate.relative_error(normal(x), expected), 1e-6)

    def test_relative_error_is_maximum_error_over_maximum_reference(self) -> None:
        actual, expected = torch.tensor([2.0, 3.0]), torch.tensor([0.0, 4.0])
        self.assertEqual(gate.relative_error(actual, expected), 0.5)


class Umt5GateTests(unittest.TestCase):
    """The umt5 reference gate end to end, on the committed draft files."""

    def _evaluate(self, options: gate.Options, repo: Path | None = None) -> tuple[gate.GateReport, bool]:
        return gate.evaluate(gate.resolve_files("umt5", repo or gate.REPO), options, gate.CHECKS["umt5"])

    def test_gate_passes_at_every_seed_and_names_the_compared_tensor(self) -> None:
        for seed in (1770, 42):
            with self.subTest(seed=seed):
                report, passed = self._evaluate(gate.Options("umt5", seed, False, None))
                self.assertTrue(passed, report)
                self.assertEqual(report["compared"], {"last_hidden_state": {"shape": [70, 24], "numel": 1680}})
                self.assertLessEqual(report["rel_err"], gate.THRESHOLD)

    def test_small_magnitude_passes_but_eps_perturbation_fails(self) -> None:
        report, passed = self._evaluate(gate.Options("umt5", 1770, True, None))
        self.assertTrue(passed, report)
        report, passed = self._evaluate(gate.Options("umt5", 1770, True, "eps"))
        self.assertFalse(passed)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_swapped_ff_gate_and_up_weights_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            draft = repo / "tools/wan_reference"
            real = gate.REPO / "tools/wan_reference"
            (draft / "dsl").mkdir(parents=True)
            (draft / "configs/umt5").mkdir(parents=True)
            shutil.copy(real / "dsl/umt5.py", draft / "dsl/umt5.py")
            shutil.copy(real / "configs/umt5/umt5-parity-tiny.json", draft / "configs/umt5")
            arch = json.loads((real / "configs/umt5/arch.json").read_text(encoding="utf-8"))
            renames = arch["weight_leaf_renames"]
            renames["ff.gate"], renames["ff.up"] = renames["ff.up"], renames["ff.gate"]
            (draft / "configs/umt5/arch.json").write_text(json.dumps(arch), encoding="utf-8")
            report, passed = self._evaluate(gate.Options("umt5", 1770, False, None), repo)
        self.assertFalse(passed, report)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)


class WanDitGateTests(unittest.TestCase):
    """The wan-dit reference gate end to end, on the committed draft files."""

    def _evaluate(self, options: gate.Options, repo: Path | None = None) -> tuple[gate.GateReport, bool]:
        return gate.evaluate(gate.resolve_files("wan-dit", repo or gate.REPO), options, gate.CHECKS["wan-dit"])

    def test_gate_passes_at_every_seed_and_names_the_compared_tensor(self) -> None:
        for seed in (1770, 42):
            with self.subTest(seed=seed):
                report, passed = self._evaluate(gate.Options("wan-dit", seed, False, None))
                self.assertTrue(passed, report)
                self.assertEqual(report["compared"], {"velocity": {"shape": [45, 64], "numel": 2880}})
                self.assertLessEqual(report["rel_err"], gate.THRESHOLD)
                self.assertNotIn("dtype_checks", report)

    def test_small_magnitude_passes_and_reruns_are_identical(self) -> None:
        options = gate.Options("wan-dit", 1770, True, None)
        first, passed = self._evaluate(options)
        self.assertTrue(passed, first)
        second, passed = self._evaluate(options)
        self.assertTrue(passed, second)
        self.assertEqual(first, second)

    def _staged_repo(self, temp: str, source: str) -> Path:
        """A temp repo holding one edited wan-dit carrier over the committed configs."""
        repo = Path(temp)
        draft = repo / "tools/wan_reference"
        (draft / "dsl").mkdir(parents=True)
        (draft / "configs/wan-dit").mkdir(parents=True)
        (draft / "dsl/wan-dit.py").write_text(source, encoding="utf-8")
        real = gate.REPO / "tools/wan_reference"
        for name in ("wan-dit-parity-tiny.json", "arch.json"):
            shutil.copy(real / f"configs/wan-dit/{name}", draft / f"configs/wan-dit/{name}")
        return repo

    def _wan_dit_source(self) -> str:
        return (gate.REPO / "tools/wan_reference/dsl/wan-dit.py").read_text(encoding="utf-8")

    def test_eps_perturbation_fails_at_small_magnitude(self) -> None:
        # The eps bump only shows once the norms' variance is scaled down; at the
        # default magnitude it stays under the threshold, which the plan assigns to
        # the small-magnitude fixture.
        report, passed = self._evaluate(gate.Options("wan-dit", 1770, True, "eps"))
        self.assertFalse(passed)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_mixed_passes_with_every_dtype_check(self) -> None:
        report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None, mixed=True))
        self.assertTrue(passed, report)
        self.assertLessEqual(report["rel_err"], gate.MIXED_THRESHOLD)
        self.assertEqual(report["threshold"], gate.MIXED_THRESHOLD)
        checks = report["dtype_checks"]
        for name, check in checks.items():
            self.assertTrue(check["ok"], (name, check))
            if "expected" in check:
                self.assertEqual(check["checked"], check["expected"], name)

    def test_mixed_missing_residual_casts_fail_the_dtype_checks(self) -> None:
        # Removing both gated-residual casts must fail --mixed even though the declared
        # carried element narrows x implicitly and the velocity survives: the records
        # carry the ops' own dtypes and the cast counts are exact.
        source = self._wan_dit_source()
        source = source.replace(
            "x = cast(add(row_mul(a, gate1), x), bf16)", "x = add(row_mul(a, gate1), x)"
        )
        source = source.replace(
            "x = cast(add(row_mul(f, gate2), x), bf16)", "x = add(row_mul(f, gate2), x)"
        )
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None, mixed=True), repo)
        self.assertFalse(passed, report)
        checks = report["dtype_checks"]
        self.assertIn(
            "expected 4 records, found 0", checks["residual_results_bfloat16_after_cast"]["failures"]
        )
        carried = checks["carried_x_bfloat16"]
        self.assertIn("expected 3 records, found 7", carried["failures"])
        self.assertTrue(any("x is torch.float32" in failure for failure in carried["failures"]), carried)

    def test_mixed_missing_temb_cast_fails_the_dtype_checks(self) -> None:
        # temb must be narrowed exactly once, where diffusers rounds it (:344); deleting
        # that cast leaves temb f32 through the time projection and the final modulation,
        # and the velocity alone stays within 1e-2 — the temb cast count catches it.
        source = "\n".join(
            line for line in self._wan_dit_source().splitlines() if "temb = cast(temb, bf16)" not in line
        )
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None, mixed=True), repo)
        self.assertFalse(passed, report)
        temb = report["dtype_checks"]["temb_bfloat16_after_cast"]
        self.assertIn("expected 1 records, found 0", temb["failures"])

    def test_p3_b_form_parses_and_passes_mixed(self) -> None:
        # The P3-B lines are the alternative form: with every A line replaced by the
        # B comment beneath it, the carrier parses and passes --mixed too.
        source = self._p3_b_source()
        ast.parse(source)
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None, mixed=True), repo)
        self.assertTrue(passed, report)
        self.assertTrue(all(check["ok"] for check in report["dtype_checks"].values()), report["dtype_checks"])

    def _p3_b_source(self) -> str:
        lines = self._wan_dit_source().splitlines()
        out = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("# P3 B: "):
                out[-1] = line[: len(line) - len(line.lstrip())] + stripped[len("# P3 B: ") :]
            else:
                out.append(line)
        return "\n".join(out) + "\n"

    def test_mixed_adaln_bf16_fails_the_dtype_assertion_and_exceeds_the_mixed_error(self) -> None:
        mixed, _ = self._evaluate(gate.Options("wan-dit", 1770, False, None, mixed=True))
        report, passed = self._evaluate(
            gate.Options("wan-dit", 1770, False, None, mixed=True, adaln_elem="bf16")
        )
        self.assertFalse(passed, report)
        failures = [f for check in report["dtype_checks"].values() for f in check["failures"]]
        self.assertIn("mod is torch.bfloat16", failures)
        self.assertGreater(report["rel_err"], mixed["rel_err"])
        self.assertGreater(report["rel_err"], gate.MIXED_THRESHOLD)

    def test_mixed_elem_flip_t_freq_fails(self) -> None:
        # Narrowing the t_freq input declaration rounds the time frequencies before the
        # f32 time embedder can see them; the input record catches it by name even when
        # the gemm promotes the result back to f32.
        report, passed = self._evaluate(
            gate.Options("wan-dit", 1770, False, None, mixed=True, elem_flip="t_freq")
        )
        self.assertFalse(passed, report)
        self.assertFalse(report["dtype_checks"]["t_freq_float32"]["ok"])
        self.assertIn("t_freq is torch.bfloat16", report["dtype_checks"]["t_freq_float32"]["failures"])

    def test_mixed_elem_flip_time_embedder_fails(self) -> None:
        # The flag is a literal one-key manifest edit: only elements.time_embedder
        # narrows, so the weights execute at bf16 while promotion keeps the temb gemm
        # outputs f32 — the weight-declaration check catches it by name.
        report, passed = self._evaluate(
            gate.Options("wan-dit", 1770, False, None, mixed=True, elem_flip="time_embedder")
        )
        self.assertFalse(passed, report)
        weights = report["dtype_checks"]["time_embedder_weights_float32"]
        self.assertFalse(weights["ok"], weights)
        self.assertIn("time_embedder is torch.bfloat16", weights["failures"])

    def test_mixed_elem_flip_gate1_fails_by_name(self) -> None:
        # The final-wave one-key probe: narrowing only elements.gate1 leaves every
        # record's op dtype f32 (the split of an f32 mod) and the velocity error at
        # 0.0, so the number alone passes — the adaLN check falls on the received
        # element, naming gate1, never a silent pass.
        report, passed = self._evaluate(
            gate.Options("wan-dit", 1770, True, None, mixed=True, elem_flip="gate1")
        )
        self.assertFalse(passed, report)
        adaln = report["dtype_checks"]["adaLN_rows_float32"]
        self.assertFalse(adaln["ok"], adaln)
        self.assertIn("gate1 received torch.bfloat16", adaln["failures"])
        self.assertEqual(adaln["checked"], 24)
        self.assertLessEqual(report["rel_err"], gate.MIXED_THRESHOLD)

    def test_mixed_one_key_time_embedder_flip_fails_by_name(self) -> None:
        # The round-4 report's probe D: a literal arch.json edit narrowing only
        # elements.time_embedder, at small magnitude and seed 1, where the velocity
        # error (8.2e-4) stays under the 1e-3 threshold — the named weight check is
        # the gate, not the number.
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, self._wan_dit_source())
            arch_path = repo / "tools/wan_reference/configs/wan-dit/arch.json"
            arch = json.loads(arch_path.read_text(encoding="utf-8"))
            arch["elements"]["time_embedder"] = "bf16"
            arch_path.write_text(json.dumps(arch), encoding="utf-8")
            report, passed = self._evaluate(gate.Options("wan-dit", 1, True, None, mixed=True), repo)
        self.assertFalse(passed, report)
        weights = report["dtype_checks"]["time_embedder_weights_float32"]
        self.assertFalse(weights["ok"], weights)
        self.assertIn("time_embedder is torch.bfloat16", weights["failures"])
        self.assertLessEqual(report["rel_err"], gate.MIXED_THRESHOLD)

    def test_mixed_in_carrier_t_freq_cast_fails_by_name(self) -> None:
        # The round-4 report's probe B: an explicit t_freq narrowing inside the carrier,
        # after the input record and before the first time-embedder gemm, leaves every
        # named value f32 at small magnitude (the velocity is bit-equal) — the gemm's
        # call-time input check is the gate, not the number.
        source = self._wan_dit_source().replace(
            "def wan_dit(latent, text, t_freq, freqs):\n",
            "def wan_dit(latent, text, t_freq, freqs):\n    t_freq = cast(t_freq, bf16)\n",
        )
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-dit", 1770, True, None, mixed=True), repo)
        self.assertFalse(passed, report)
        gemm = report["dtype_checks"]["time_embedder_gemm_input_float32"]
        self.assertFalse(gemm["ok"], gemm)
        self.assertIn("time_embedder_gemm_input is torch.bfloat16", gemm["failures"])
        self.assertLessEqual(report["rel_err"], gate.MIXED_THRESHOLD)

    def test_mixed_reordered_patch_gemm_passes(self) -> None:
        # The time-embedder gemm is identified by its weight object, not call order:
        # moving the unchanged patch-embedding gemm ahead of the time embedder must
        # leave every check green (the round-5 harness detail).
        source = self._wan_dit_source()
        patch_line = "    x = bias_add(gemm(latent, patch_embedding), patch_embedding.bias)"
        moved = [line for line in source.splitlines() if line.startswith(patch_line)]
        self.assertEqual(len(moved), 1)
        source = "\n".join(line for line in source.splitlines() if not line.startswith(patch_line))
        first_temb = "    temb = bias_add(gemm(t_freq, time_embedder.linear_in)"
        self.assertIn(first_temb, source)
        source = source.replace(first_temb, moved[0] + "\n" + first_temb, 1)
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-dit", 1770, True, None, mixed=True), repo)
        self.assertTrue(passed, report)
        self.assertTrue(all(check["ok"] for check in report["dtype_checks"].values()), report["dtype_checks"])

    def test_elem_flip_needs_mixed(self) -> None:
        report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None, elem_flip="t_freq"))
        self.assertFalse(passed)
        self.assertIn("--elem-flip needs --mixed", report["error"])

    def test_adaln_elem_needs_mixed(self) -> None:
        report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None, adaln_elem="bf16"))
        self.assertFalse(passed)
        self.assertIn("--adaln-elem needs --mixed", report["error"])

    def test_rope_pairing_halves_fails(self) -> None:
        report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None, rope_pairing="halves"))
        self.assertFalse(passed, report)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_zeroed_velocity_fails(self) -> None:
        # The compared tensor is named with its shape and numel, so a vacuous pass
        # cannot hide behind a wrong output: zero the velocity and the gate must fall.
        source = self._wan_dit_source().replace(
            "return velocity", "velocity = sub(velocity, velocity)\n    return velocity"
        )
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-dit", 1770, False, None), repo)
        self.assertFalse(passed, report)
        self.assertEqual(report["compared"]["velocity"]["numel"], 2880)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)


class WanVaeGateTests(unittest.TestCase):
    """The wan-vae reference gate end to end, on the committed draft files."""

    def _evaluate(self, options: gate.Options, repo: Path | None = None) -> tuple[gate.GateReport, bool]:
        return gate.evaluate(gate.resolve_files("wan-vae", repo or gate.REPO), options, gate.CHECKS["wan-vae"])

    def _staged_repo(self, temp: str, source: str) -> Path:
        """A temp repo holding one edited wan-vae carrier over the committed configs."""
        repo = Path(temp)
        draft = repo / "tools/wan_reference"
        (draft / "dsl").mkdir(parents=True)
        (draft / "configs/wan-vae").mkdir(parents=True)
        (draft / "dsl/wan-vae.py").write_text(source, encoding="utf-8")
        real = gate.REPO / "tools/wan_reference"
        for name in ("wan-vae-parity-tiny.json", "arch.json", "weights.json"):
            shutil.copy(real / f"configs/wan-vae/{name}", draft / f"configs/wan-vae/{name}")
        return repo

    def _wan_vae_source(self) -> str:
        return (gate.REPO / "tools/wan_reference/dsl/wan-vae.py").read_text(encoding="utf-8")

    def test_gate_passes_and_names_the_compared_frames(self):
        # Two clips of 17 video frames each (1 + 4·4 latent frames), both decoded
        # through one ConvCache, zeroed between clips.
        report, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None))
        self.assertTrue(passed, report)
        shape = {"shape": [65280, 3], "numel": 195840}
        self.assertEqual(report["compared"], {"frames": shape, "second_clip_frames": shape})
        self.assertLessEqual(report["rel_err"], gate.THRESHOLD)

    def test_gate_passes_at_a_second_seed_and_small_magnitude(self):
        for options in (gate.Options("wan-vae", 42, False, None), gate.Options("wan-vae", 1770, True, None)):
            with self.subTest(seed=options.seed, small_magnitude=options.small_magnitude):
                report, passed = self._evaluate(options)
                self.assertTrue(passed, report)
                self.assertGreater(report["notes"]["max_abs"], 1)
                self.assertLessEqual(report["rel_err"], gate.THRESHOLD)

    def test_reruns_are_identical(self):
        # stale_state: the gate is deterministic — identical reports across runs.
        first, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None))
        self.assertTrue(passed, first)
        second, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None))
        self.assertTrue(passed, second)
        self.assertEqual(first, second)

    def test_fixture_leaves_the_unit_range(self):
        # The max|x| > 1 assertion is live: aiming the fixture's peak back inside
        # [-1, 1] must fail the gate with the fixture error, never pass vacuously.
        with patch.object(gate, "WAN_VAE_TARGET_MAX_ABS", 0.5):
            report, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None))
        self.assertFalse(passed)
        self.assertIn("stayed inside [-1, 1]", report["error"])

    def test_no_zero_past_fails_the_second_clip_only(self):
        # A second clip decoded without past.zero() reads the first clip's frames
        # and fails; the first clip, decoded from the zeroed cache, still passes —
        # zeroing between clips is what makes the second clip pass.
        report, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None, no_zero_past=True))
        self.assertFalse(passed, report)
        self.assertLessEqual(report["output_errors"]["frames"], gate.THRESHOLD)
        self.assertGreater(report["output_errors"]["second_clip_frames"], gate.THRESHOLD)

    def test_eps_perturbation_fails_at_small_magnitude(self):
        # The VAE's eps is per width (1e-24/D, arch.json `layer_norm_eps_by_width`);
        # bumping it by 1e-5 fails once the fixture's activations shrink, so the
        # per-width mechanism provably reaches every norm.
        report, passed = self._evaluate(gate.Options("wan-vae", 1770, True, "eps"))
        self.assertFalse(passed, report)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_weights_manifest_post_load_shape_fails_by_name(self):
        # weights.json states STORED checkpoint shapes; the load-time transforms
        # live in the gate. Declaring to_qkv's post-load gemm orientation instead
        # of its stored rank-4 conv shape must fail, naming the weight.
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, self._wan_vae_source())
            weights_path = repo / "tools/wan_reference/configs/wan-vae/weights.json"
            manifest = json.loads(weights_path.read_text(encoding="utf-8"))
            manifest["mid_attn.to_qkv"] = ["c0", "3 * c0"]
            weights_path.write_text(json.dumps(manifest), encoding="utf-8")
            report, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None), repo)
        self.assertFalse(passed)
        self.assertIn("mid_attn.to_qkv", report["error"])
        self.assertIn("stores", report["error"])

    def test_zeroed_output_fails(self):
        # misleading_success_output: the compared tensors are named with shape and
        # numel, so a zeroed DSL output cannot hide behind a vacuous pass.
        source = self._wan_vae_source().replace(
            "return frames", "frames = sub(frames, frames)\n    return frames"
        )
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None), repo)
        self.assertFalse(passed, report)
        self.assertEqual(report["compared"]["frames"]["numel"], 195840)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_clamp_in_the_dsl_path_fails(self):
        # The reference peaks beyond [-1, 1] (asserted, in the JSON line), so a
        # clamp anywhere in the DSL path changes values and the comparison falls.
        source = self._wan_vae_source().replace(
            "return frames", "return torch.clamp(frames, -1.0, 1.0)"
        )
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-vae", 1770, False, None), repo)
        self.assertFalse(passed, report)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_unknown_flag_is_rejected(self):
        argv = ["reference_gate.py", "--carrier", "wan-vae", "--no-such-flag"]
        with patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as raised:
                gate.main()
        self.assertEqual(raised.exception.code, 2)


class WanStepGateTests(unittest.TestCase):
    """The wan-step reference gate end to end, on the committed draft files."""

    def _evaluate(self, options: gate.Options, repo: Path | None = None) -> tuple[gate.GateReport, bool]:
        return gate.evaluate(gate.resolve_files("wan-step", repo or gate.REPO), options, gate.CHECKS["wan-step"])

    def _source(self) -> str:
        return (gate.REPO / "tools/wan_reference/dsl/wan-step.py").read_text(encoding="utf-8")

    def _staged_repo(self, temp: str, source: str) -> Path:
        """A temp repo holding one edited wan-step carrier over the committed configs."""
        repo = Path(temp)
        draft = repo / "tools/wan_reference"
        (draft / "dsl").mkdir(parents=True)
        (draft / "configs/wan-step").mkdir(parents=True)
        (draft / "dsl/wan-step.py").write_text(source, encoding="utf-8")
        real = gate.REPO / "tools/wan_reference"
        for name in ("wan-step-parity-tiny.json", "arch.json"):
            shutil.copy(real / f"configs/wan-step/{name}", draft / f"configs/wan-step/{name}")
        return repo

    def test_gate_passes_at_every_seed_and_names_the_compared_tensor(self):
        for seed in (1770, 42):
            with self.subTest(seed=seed):
                report, passed = self._evaluate(gate.Options("wan-step", seed, False, None))
                self.assertTrue(passed, report)
                self.assertEqual(report["compared"], {"latent": {"shape": [1850, 64], "numel": 118400}})
                self.assertLessEqual(report["rel_err"], gate.THRESHOLD)

    def test_small_magnitude_passes_and_reruns_are_identical(self):
        options = gate.Options("wan-step", 1770, True, None)
        first, passed = self._evaluate(options)
        self.assertTrue(passed, first)
        second, passed = self._evaluate(options)
        self.assertTrue(passed, second)
        self.assertEqual(first, second)

    def test_bf16_latent_reports_a_nonzero_difference(self):
        # The scheduler's bf16-cast path (:526 with a bf16 model output) rounds
        # the reference latent back to bf16; the DSL keeps it f32, so the gate
        # reports a nonzero difference — the f32 latent is visible, never
        # narrowed away to a vacuous pass.
        report, passed = self._evaluate(gate.Options("wan-step", 1770, False, None, bf16_latent=True))
        self.assertFalse(passed, report)
        self.assertGreater(report["rel_err"], 0.0)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_p3_b_form_parses_and_passes(self):
        # Outcome B's explicit cast is the alternative form: with the A line
        # replaced by the B comment beneath it, the carrier parses and passes.
        source = self._source().replace(
            "return add(latent, row_mul(velocity, dt))",
            "return add(latent, row_mul(cast(velocity, f32), dt))",
        )
        ast.parse(source)
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-step", 1770, False, None), repo)
        self.assertTrue(passed, report)

    def test_zeroed_update_fails(self):
        # misleading_success_output: a DSL that drops the dt·velocity update and
        # returns the latent unchanged must fall.
        source = self._source().replace("return add(latent, row_mul(velocity, dt))", "return latent")
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan-step", 1770, False, None), repo)
        self.assertFalse(passed, report)
        self.assertGreater(report["rel_err"], gate.THRESHOLD)

    def test_steps_zero_is_rejected(self):
        report, passed = self._evaluate(gate.Options("wan-step", 1770, False, None, steps=0))
        self.assertFalse(passed)
        self.assertIn("--steps must be at least 1", report["error"])


class WanGateTests(unittest.TestCase):
    """The wan pipeline reference gate end to end, on the committed draft files."""

    def _evaluate(self, options: gate.Options, repo: Path | None = None) -> tuple[gate.GateReport, bool]:
        return gate.evaluate(gate.resolve_files("wan", repo or gate.REPO), options, gate.CHECKS["wan"])

    def _source(self) -> str:
        return (gate.REPO / "tools/wan_reference/dsl/wan.py").read_text(encoding="utf-8")

    def _staged_repo(self, temp: str, source: str) -> Path:
        """A temp repo holding one edited wan carrier over the committed configs
        and the four callee carriers it calls."""
        repo = Path(temp)
        draft = repo / "tools/wan_reference"
        real = gate.REPO / "tools/wan_reference"
        (draft / "dsl").mkdir(parents=True)
        for carrier in ("umt5", "wan-dit", "wan-vae", "wan-step"):
            shutil.copytree(real / f"configs/{carrier}", draft / f"configs/{carrier}")
            shutil.copy(real / f"dsl/{carrier}.py", draft / f"dsl/{carrier}.py")
        shutil.copytree(real / "configs/wan", draft / "configs/wan")
        (draft / "dsl/wan.py").write_text(source, encoding="utf-8")
        return repo

    def test_gate_passes_at_four_steps_and_names_the_compared_tensors(self):
        report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4))
        self.assertTrue(passed, report)
        self.assertEqual(
            report["compared"],
            {
                "latent": {"shape": [75, 64], "numel": 4800},
                "raw_frames": {"shape": [65280, 3], "numel": 195840},
                "postprocessed_frames": {"shape": [65280, 3], "numel": 195840},
            },
        )
        self.assertGreater(report["notes"]["max_abs"], 1)
        self.assertEqual(report["notes"]["steps"], 4)
        self.assertEqual(report["notes"]["guidance_scale"], 5.0)
        self.assertLessEqual(report["rel_err"], gate.THRESHOLD)

    def test_default_is_the_archs_fifty_steps(self):
        # Without --steps the gate runs the arch's declared 50-step schedule.
        report, passed = self._evaluate(gate.Options("wan", 1770, False, None))
        self.assertTrue(passed, report)
        self.assertEqual(report["notes"]["steps"], 50)

    def test_small_magnitude_passes_and_reruns_are_identical(self):
        options = gate.Options("wan", 1770, True, None, steps=4)
        first, passed = self._evaluate(options)
        self.assertTrue(passed, first)
        self.assertGreater(first["notes"]["max_abs"], 1)
        second, passed = self._evaluate(options)
        self.assertTrue(passed, second)
        self.assertEqual(first, second)

    def test_skip_denorm_fails_raw_frames_but_latents_pass(self):
        # Identity de-norm tables make wan_vae's de-normalization a no-op, so
        # the normalized latent decodes and the raw-frames comparison fails
        # while the latent, compared before the VAE, still passes.
        report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4, skip_denorm=True))
        self.assertFalse(passed, report)
        self.assertLessEqual(report["output_errors"]["latent"], gate.THRESHOLD)
        self.assertGreater(report["output_errors"]["raw_frames"], gate.THRESHOLD)
        self.assertGreater(report["output_errors"]["postprocessed_frames"], gate.THRESHOLD)

    def test_clamped_reference_fails_raw_frames_only(self):
        # vae.decode clamps (autoencoder_kl_wan.py:1214) and the fixture peaks
        # beyond [-1, 1] (asserted, in the JSON line), so the clamped reference
        # fails the raw-frames comparison — while the latent still passes and
        # the (x·0.5+0.5).clamp(0, 1) post-processing absorbs the clamp.
        report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4, clamped_reference=True))
        self.assertFalse(passed, report)
        self.assertLessEqual(report["output_errors"]["latent"], gate.THRESHOLD)
        self.assertGreater(report["output_errors"]["raw_frames"], gate.THRESHOLD)
        self.assertLessEqual(report["output_errors"]["postprocessed_frames"], gate.THRESHOLD)

    def test_reverse_frames_fails_raw_frames(self):
        report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4, reverse_frames=True))
        self.assertFalse(passed, report)
        self.assertLessEqual(report["output_errors"]["latent"], gate.THRESHOLD)
        self.assertGreater(report["output_errors"]["raw_frames"], gate.THRESHOLD)

    def test_reverse_video_frames_is_the_exact_video_axis_permutation(self):
        # T6-QA-REVERSE-FRAMES: the control reverses the 17 decoded video frames
        # — output frame i is original frame 16 − i with its rows intact — not
        # the five decoder chunks of 1/4/4/4/4 frames (which would give
        # [13,14,15,16,9,10,11,12,5,6,7,8,1,2,3,4,0]).
        frames = torch.arange(17 * 6 * 3, dtype=torch.float32).reshape(17 * 6, 3)
        reversed_frames = gate.reverse_video_frames(frames, 17)
        for i in range(17):
            self.assertTrue(
                torch.equal(reversed_frames[i * 6 : (i + 1) * 6], frames[(16 - i) * 6 : (17 - i) * 6]), i
            )
        self.assertTrue(torch.equal(gate.reverse_video_frames(reversed_frames, 17), frames))

    def test_a_second_vae_side_denormalization_fails_raw_frames_only(self):
        # T6-AC-LAST-STEP-LATENT: the latent check taps the final wan_step
        # result, so a second de-normalization added after the denoising loop
        # (before wan_vae) fails the frame comparisons while the reported
        # latent stays bit-identical to the unmutated run's.
        vae_config = json.loads(
            (gate.REPO / "tools/wan_reference/configs/wan-vae/wan-vae-parity-tiny.json").read_text(encoding="utf-8")
        )
        std, mean = vae_config["latents_std"], vae_config["latents_mean"]
        source = self._source().replace(
            "    latent = reshape(latent, [latent_frames, grid_patches, patch_dim])",
            "    latent = reshape(latent, [latent_frames, grid_patches, patch_dim])\n"
            "    latent = (latent.view(latent_frames, grid_patches, patch_dim // 16, 16)\n"
            f"        * torch.tensor({std}).view(1, 1, 1, 16)\n"
            f"        + torch.tensor({mean}).view(1, 1, 1, 16)).reshape(latent_frames, grid_patches, patch_dim)",
        )
        clean, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4))
        self.assertTrue(passed, clean)
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4), repo)
        self.assertFalse(passed, report)
        self.assertEqual(report["output_errors"]["latent"], clean["output_errors"]["latent"])
        self.assertGreater(report["output_errors"]["raw_frames"], gate.THRESHOLD)
        self.assertGreater(report["output_errors"]["postprocessed_frames"], gate.THRESHOLD)

    def test_dt_index_out_of_range_fails_with_a_named_denoising_error(self):
        # T6-ADV-DT-INDEX-STAGE: a schedule index that leaves its table
        # (dt[step + 1] at the last step) must fail as the gate's own JSON
        # report naming the denoising stage, the index and the step count —
        # never an uncaught traceback with empty stdout.
        source = self._source().replace("wan_step(v, latent, dt[step])", "wan_step(v, latent, dt[step + 1])")
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4), repo)
        self.assertFalse(passed)
        self.assertIn("denoising: schedule index out of range (4 steps)", report["error"])
        self.assertIn("index 4 is out of bounds", report["error"])
        self.assertIsNone(report["rel_err"])

    def test_zeroed_frames_fail(self):
        # misleading_success_output: a zeroed DSL frame tensor must fail.
        source = self._source().replace(
            "return torch.cat(video, dim=0)",
            "frames = torch.cat(video, dim=0)\n    return sub(frames, frames)",
        )
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4), repo)
        self.assertFalse(passed, report)
        self.assertGreater(report["output_errors"]["raw_frames"], gate.THRESHOLD)

    def test_guidance_one_fails_the_latent_check(self):
        # The guidance value is live in the compared latent: a DSL that guides
        # with g=1 while the pipeline guides with the arch's 5.0 must fail the
        # latent check itself, so the stage is named.
        source = self._source().replace("scalar(guidance_scale)", "scalar(1.0)")
        with tempfile.TemporaryDirectory() as temp:
            repo = self._staged_repo(temp, source)
            report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=4), repo)
        self.assertFalse(passed, report)
        self.assertGreater(report["output_errors"]["latent"], gate.THRESHOLD)

    def test_bf16_latent_is_a_wan_step_control(self):
        report, passed = self._evaluate(gate.Options("wan", 1770, False, None, bf16_latent=True))
        self.assertFalse(passed)
        self.assertIn("--bf16-latent is a wan-step control", report["error"])

    def test_steps_zero_is_rejected(self):
        report, passed = self._evaluate(gate.Options("wan", 1770, False, None, steps=0))
        self.assertFalse(passed)
        self.assertIn("--steps must be at least 1", report["error"])

    def test_unknown_flag_is_rejected(self):
        argv = ["reference_gate.py", "--carrier", "wan", "--no-such-flag"]
        with patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as raised:
                gate.main()
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
