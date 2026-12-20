<!-- SPDX-License-Identifier: Apache-2.0 -->

# The `wan_step` proof — design and reference data (#1770, plan todo 11)

`wan_step` is the #1770 §Proof's non-chat forward: a fixed-shape update with
no rungs, no weights, no KV, and three declared row inputs —
`velocity: Act<N, 64, Bf16>`, `latent: Act<N, 64, F32>`,
`dt: Act<1, 64, F32>` (dt is broadcast across the row: `σ[s+1] − σ[s]`, from
the scheduler). Output `latent' = latent + dt·velocity` in f32, with the
product `dt·velocity` formed in f32. The reference is
`FlowMatchEulerDiscreteScheduler(shift=3.0).step(velocity.float(), t,
latent)` (the f32 path, `scheduling_flow_match_euler_discrete.py:493-520`).
With the DSL's shapes, `bf16[N, 64] * f32[1, 64]` already widens to f32 in
torch; the #1770 element rule (open point P3, both outcomes) makes that
explicit so a Metal implementation can't round the product to bf16. What the
proof tests, before the text and Spyre proofs set the design: declared
inputs, a fixed-shape forward, mixed element types, and `row_mul` with an
activation row. The DSL text under test is `dsl/wan-step.py`; todo 12 runs
it as the generated `wan_step::<Metal>` fn against the data below.

## The bound: one of two valid f32 references

Each element of the Metal output must equal, bit for bit, **one of two valid
f32 references** (user decision after review round 4):

- `expected_separate` — torch's `latent + dt·velocity` with the product
  rounded to f32 first. This is the scheduler's own result.
- `expected_fma` — `fl32(latent + dt·velocity)` computed in f64 and rounded
  once, which is what a fused multiply-add gives.

Metal's compiler may contract `a*b+c`, and an ulp bound cannot cover the
cancellation case `latent = -round_f32(dt·velocity)`, where the separate
form gives exactly 0 and FMA keeps the product's rounding residual. Every
case's first 64 rows are cancellation rows: the latent is set to
`-round_f32(dt·velocity)` per element with a product that rounds in f32,
so `expected_separate` is exactly `+0` (`0x00000000`) on every lane while
`expected_fma` keeps different raw bits on every lane, and an output
matching only one form still passes. The generator and the unittest both
verify that per lane, in raw bits.

The two kinds of dt need different constructions, and step 0 is different
in kind, not excepted: σ[1] = 0.9931243658065796, so
`dt = σ[1] − σ[0] = −0.0068756341934204102` (f32 bits `0xbbe14d00`) — its
odd significand part is 16 bits, wide enough that every *normal-range*
bf16 product is exactly representable in f32. An exhaustive scan of all
65,536 bf16 encodings still finds 1,792 finite velocities whose product
rounds — the tiny magnitudes whose `dt·v` lands in f32's subnormal range —
and 896 of those make cancellation yield separate `+0` versus fused `−0`
(`0x80000000`): the rounding residual sits below f32's smallest subnormal
(2^-149), so no nonzero f32 residual exists at this step and only the
zero's sign survives. Step-0 cancellation rows are seeded, bit-distinct
selections from those 896 velocities; steps 25 and 49 (and the columnwise
case) keep the nonzero-residual construction, where a perturbed bf16
mantissa keeps a residual above 2^-149. At least 64 diverging rows exist
per N in every case, and the unittest asserts at least 64 in its
regenerated N = 1950 tree.

## Commands

```bash
# Generate the fixtures (one invocation; bash brace expansion supplies the
# three sizes to `--n`).
tools/wan_reference/.venv/bin/python tools/wan_reference/wan_step_golden.py \
  --n {1950,23296,32760} --steps 0,25,49 --seed 1770 --out "$TMPDIR/wan-step-golden"

# Verify: regenerates N = 1950 into a temp dir and checks every reference.
tools/wan_reference/.venv/bin/python -m unittest tools/wan_reference/test_wan_step_golden.py -v
```

Outputs are never committed (tens of MB at the largest N); they default to
`$TMPDIR/wan-step-golden`. `tools/wan_reference/.venv` pins torch 2.12.0 and
diffusers 0.43.0 (`423ab905`).

## File layout

Raw little-endian `.bin` files, row-major, one tree per N; the manifest
gives each file's dtype, shape and sha256. The three Ns are tiny
N = 1,950 (17×240×416) and the reference sizes N = 23,296 (61×448×832) and
N = 32,760 (81×480×832); steps are s ∈ {0, 25, 49} of the 50-step table.

```
$TMPDIR/wan-step-golden/
├── n1950/
│   ├── manifest.json
│   ├── steps/
│   │   ├── s000/                     # s025, s049: same six files
│   │   │   ├── velocity.bin          # bfloat16, [N, 64] — seeded randn; rows
│   │   │   │                         #   0-63 are cancellation rows: a seeded
│   │   │   │                         #   signed-zero pool at step 0, a perturbed
│   │   │   │                         #   mantissa elsewhere
│   │   │   ├── latent.bin            # float32,  [N, 64] — seeded randn; rows
│   │   │   │                         #   0-63 hold -fl32(dt·velocity)
│   │   │   ├── dt.bin                # float32,  [1, 64] — σ[s+1] − σ[s]
│   │   │   ├── expected_separate.bin # float32,  [N, 64]
│   │   │   ├── expected_fma.bin      # float32,  [N, 64]
│   │   │   └── expected_bf16_product.bin  # float32, [N, 64]
│   │   └── ...
│   └── columnwise/                   # only at N = 1950
│       ├── velocity.bin              # bfloat16, [1950, 64]
│       ├── latent.bin                # float32,  [1950, 64]
│       ├── dt.bin                    # float32,  [1, 64] — 64 distinct
│       │                             #   seeded values, not the scheduler's
│       ├── expected_columnwise_separate.bin  # float32, [1950, 64]
│       ├── expected_columnwise_fma.bin       # float32, [1950, 64]
│       └── expected_first_only.bin           # float32, [1950, 64]
├── n23296/  # steps/ only
└── n32760/  # steps/ only
```

- `expected_bf16_product` = `latent + (dt·velocity).to(bf16).float()` — what
  a mis-lowered `row_mul` that rounds the product to bf16 would produce. It
  differs from both valid references; the unittest's
  `test_bf16_product_differs` control asserts it, and todo 12's Rust test
  uses it as a failing substitution.
- `expected_first_only` = the separate reference with `dt[0,0]` broadcast
  across the row — what a kernel that reads only the first dt value would
  produce. `test_first_only_differs` asserts it matches `expected_columnwise`
  in column 0 and differs in every other column.
- The bf16-cast scheduler path (`:526`, velocity passed as bf16 so the
  output rounds back) is a negative control recomputed on the fly by
  `test_bf16_path_differs`; it is not a fixture file.

## Manifest

`n<N>/manifest.json` records, for the run that wrote it: `seed`, `n`,
`width`, `num_steps`, `shift`, `steps`, the full `sigmas` table (51 f32
values), the `diffusers` and `torch` versions, and one entry per case. A
step case adds `step`, `timestep`, `sigma`, `sigma_next`,
`cancellation_rows`; the columnwise case adds `dt_distinct`. Each case's
`files` map holds `{sha256, dtype, shape, bytes}` per `.bin`, relative to
the case directory. Every case's dt row equals `tables.dt_rows(50, 3.0,
64)[s]`, and `tables.sigmas` is asserted bit-equal to the live scheduler's
before anything is written.

## Determinism

All inputs derive from the one `--seed` (default 1770):
`seed + slot·100000007 + n·10007 + step`, with slot 0 = velocity,
1 = latent, 2 = the columnwise dt row (its pseudo-step is −1), 3 = the
step-0 signed-zero pool shuffle; each tensor is `torch.randn` (or `rand`,
for the columnwise dt, scaled into the scheduler's dt range and given an
odd f32 mantissa so every column's product can round) under
`torch.Generator().manual_seed` of that value. The same command rewrites
the same bytes. At steps 25/49 (and the columnwise case), cancellation
rows force a rounding product by setting the bf16 mantissa's low bit —
and then the full 7-bit mantissa — wherever `fl32(dt·v)` would be exact:
an odd full mantissa (255) times dt's odd part is exactly the
precondition the case was constructed under, so `expected_separate` is
exactly +0 on those rows and `expected_fma` is the product's rounding
residual. At step 0 the cancellation velocities are a seeded, bit-distinct
selection from the 896 signed-zero pool values instead (see the bound).

## What the Rust proof (todo 12) reads

`WAN_STEP_GOLDEN_DIR` names this tree. For each N and step the test loads
`velocity.bin`, `latent.bin`, `dt.bin`, verifies every sha256 against the
manifest, runs the generated `wan_step::<Metal>` fn, and requires each
output element to equal `expected_separate` or `expected_fma`. It prints
`GPU-PASS wan_step N=<n>` per size plus `GPU-PASS wan_step dt_columnwise`
after the columnwise case matches `expected_columnwise_separate` or
`expected_columnwise_fma`. Negative controls, both must fail: the
`dt_columnwise` output compared against `expected_first_only`, and an
output replaced with `expected_bf16_product`. With the variable unset the
test panics naming it. Fixtures whose contents change (a regenerated
manifest) still pass the sha check by design — only the value assertions
catch a wrong dt or a bf16-rounded product.
