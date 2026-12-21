# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the wan_step reference generator (plan todo 11).

Regenerates N = 1950 into a temp dir, then verifies the fixtures against
independent recomputations: `expected_separate` is the diffusers scheduler's
own result bit for bit (dtype, shape and raw int32 bits — torch.equal alone
would equate +0 with −0), `expected_fma` is the f64 multiply-add rounded
once to f32, every declared cancellation row carries the construction
(latent = -fl32(dt·v), separate exactly +0, a reference bit difference on
every lane — a nonzero residual at steps 25/49, the zero's sign at step 0),
the columnwise dt row is 64 distinct values matching the host per-column
multiply-add, and every manifest sha256 matches its file. The three failure
controls (`test_bf16_path_differs`, `test_bf16_product_differs`,
`test_first_only_differs`) prove the fixtures can catch a bf16-rounded
product and a mis-broadcast dt row — the failure modes the #1770 element
rule forbids.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Final

import diffusers
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wan_step_golden as golden

N: Final = 1950
STEPS: Final = (0, 25, 49)
SEED: Final = 1770


def _scheduler() -> FlowMatchEulerDiscreteScheduler:
    scheduler = FlowMatchEulerDiscreteScheduler(shift=golden.SHIFT)
    scheduler.set_timesteps(golden.NUM_STEPS)
    return scheduler


class WanStepGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory()
        generator = Path(__file__).resolve().parent / "wan_step_golden.py"
        command = [
            sys.executable, str(generator),
            "--n", str(N), "--steps", "0,25,49", "--seed", str(SEED), "--out", str(Path(cls._temp.name)),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        # Assert on the generator's own stderr: check=True would raise a
        # CalledProcessError that hides it.
        cls.assertEqual(cls(), result.returncode, 0, result.stderr)
        cls.n_dir = Path(cls._temp.name) / f"n{N}"
        cls.manifest = json.loads((cls.n_dir / "manifest.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    @staticmethod
    def _bits(tensor: torch.Tensor) -> torch.Tensor:
        """The raw f32 bits, for comparisons that see the sign of zero."""
        return tensor.contiguous().view(torch.int32)

    def _assert_bits(self, actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
        """A bit-for-bit claim: f32, one shape, identical int32 bit views."""
        self.assertEqual(actual.dtype, torch.float32, name)
        self.assertEqual(tuple(actual.shape), tuple(expected.shape), name)
        self.assertTrue(torch.equal(self._bits(actual), self._bits(expected)), name)

    def _load(self, case: str, name: str) -> torch.Tensor:
        record = self.manifest["cases"][case]["files"][f"{name}.bin"]
        return golden.read_bin(self.n_dir / case / f"{name}.bin", record["dtype"], record["shape"])

    def _inputs(self, case: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._load(case, "velocity"), self._load(case, "latent"), self._load(case, "dt")

    @staticmethod
    def _reference_names(case: str) -> tuple[str, str]:
        if case == "columnwise":
            return "expected_columnwise_separate", "expected_columnwise_fma"
        return "expected_separate", "expected_fma"

    def test_expected_separate_matches_scheduler_bit_for_bit(self) -> None:
        for step in STEPS:
            with self.subTest(step=step):
                case = f"steps/s{step:03d}"
                velocity, latent, dt = self._inputs(case)
                expected = self._load(case, "expected_separate")
                scheduler = _scheduler()
                out = scheduler.step(velocity.float(), scheduler.timesteps[step], latent).prev_sample
                self._assert_bits(out, expected, "scheduler")
                # The DSL's own broadcast-row form — add(latent, row_mul(velocity,
                # dt)) — is the scheduler's bits: the bf16 velocity widens at the
                # product, never rounding it back to bf16.
                self._assert_bits(latent + velocity * dt, expected, "broadcast-row form")

    def test_expected_fma_is_the_f64_multiply_add_rounded_once(self) -> None:
        for step in STEPS:
            with self.subTest(step=step):
                case = f"steps/s{step:03d}"
                velocity, latent, dt = self._inputs(case)
                fma = (latent.double() + dt.double() * velocity.double()).float()
                self._assert_bits(fma, self._load(case, "expected_fma"), "fma")

    def test_cancellation_rows_differ_between_the_two_references(self) -> None:
        total = 0
        for case_name, case in self.manifest["cases"].items():
            rows = case["cancellation_rows"]
            total += rows
            with self.subTest(case=case_name):
                velocity, latent, dt = self._inputs(case_name)
                separate_name, fma_name = self._reference_names(case_name)
                separate_bits = self._bits(self._load(case_name, separate_name)[:rows])
                fma_bits = self._bits(self._load(case_name, fma_name)[:rows])
                # The construction, verified from the inputs on every lane:
                # latent = -fl32(dt·v), which makes the separate reference
                # exactly +0, and the two references differ in raw bits on
                # every element of every declared row.
                self._assert_bits(latent[:rows], -(velocity[:rows].float() * dt), "latent construction")
                self.assertTrue(torch.equal(separate_bits, torch.zeros_like(separate_bits)), "separate is +0")
                self.assertTrue((separate_bits != fma_bits).all().item(), "bit difference per lane")
        self.assertGreaterEqual(total, 64)

    def test_dt_columnwise_distinct_and_matches_host_multiply_add(self) -> None:
        velocity, latent, dt = self._inputs("columnwise")
        self.assertEqual(len(set(dt.flatten().tolist())), golden.WIDTH)
        separate = self._load("columnwise", "expected_columnwise_separate")
        fma = self._load("columnwise", "expected_columnwise_fma")
        self._assert_bits(latent + velocity * dt, separate, "columnwise separate")
        self._assert_bits((latent.double() + dt.double() * velocity.double()).float(), fma, "columnwise fma")

    def test_bf16_path_differs(self) -> None:
        for step in STEPS:
            with self.subTest(step=step):
                case = f"steps/s{step:03d}"
                velocity, latent, _ = self._inputs(case)
                scheduler = _scheduler()
                bf16_out = scheduler.step(velocity, scheduler.timesteps[step], latent).prev_sample
                self.assertEqual(bf16_out.dtype, torch.bfloat16)
                expected = self._load(case, "expected_separate")
                self.assertFalse(torch.equal(self._bits(bf16_out.float()), self._bits(expected)))

    def test_bf16_product_differs(self) -> None:
        for step in STEPS:
            with self.subTest(step=step):
                case = f"steps/s{step:03d}"
                velocity, latent, dt = self._inputs(case)
                product = self._load(case, "expected_bf16_product")
                self._assert_bits(latent + (velocity * dt).to(torch.bfloat16).float(), product, "bf16 product")
                separate = self._load(case, "expected_separate")
                fma = self._load(case, "expected_fma")
                self.assertFalse(torch.equal(self._bits(product), self._bits(separate)))
                self.assertFalse(torch.equal(self._bits(product), self._bits(fma)))

    def test_first_only_differs(self) -> None:
        velocity, latent, dt = self._inputs("columnwise")
        first = self._load("columnwise", "expected_first_only")
        columnwise = self._load("columnwise", "expected_columnwise_separate")
        # `.float()`: a 0-dim f32 operand would leave the product in bf16.
        self._assert_bits(latent + velocity.float() * dt[0, 0], first, "first only")
        self.assertTrue(torch.equal(self._bits(first[:, 0]), self._bits(columnwise[:, 0])))
        for column in range(1, golden.WIDTH):
            self.assertFalse(
                torch.equal(self._bits(first[:, column]), self._bits(columnwise[:, column])), f"column {column}"
            )

    def test_manifest_sha256_matches_every_file(self) -> None:
        listed: set[str] = set()
        for case_name, case in self.manifest["cases"].items():
            for name, record in case["files"].items():
                path = self.n_dir / case_name / name
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"], f"{case_name}/{name}"
                )
                listed.add(f"{case_name}/{name}")
        found = {path.relative_to(self.n_dir).as_posix() for path in self.n_dir.rglob("*.bin")}
        self.assertEqual(found, listed)
        self.assertEqual(self.manifest["sigmas"], [float(sigma) for sigma in _scheduler().sigmas])
        self.assertEqual(self.manifest["diffusers_version"], diffusers.__version__)

    def test_fma_reference_refuses_double_rounding(self) -> None:
        # 1 + dt·v = 1 + 2^-24 + 2^-55: the f64 sum rounds to the f32 midpoint
        # 1 + 2^-24 and then to 1.0, while one rounding gives 1 + 2^-23.
        latent = torch.tensor([[1.0]])
        dt = torch.tensor([[float.fromhex("0x1.f81f82p-25")]])
        velocity = torch.tensor([[1.015625]], dtype=torch.bfloat16)
        with self.assertRaisesRegex(AssertionError, "double-round"):
            golden.fma_reference(latent, dt, velocity)
        # An exact midpoint is a tie, not double rounding: 1 + 2^-24 itself.
        tie = golden.fma_reference(latent, torch.tensor([[2.0**-24]]), torch.tensor([[1.0]], dtype=torch.bfloat16))
        self.assertEqual(tie.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
