# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Wan table recipes and shared reference gate."""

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


if __name__ == "__main__":
    unittest.main()
