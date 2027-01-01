// SPDX-License-Identifier: Apache-2.0
//! Standalone baked causal Conv3D and its two-frame cache on the production MTL4 path.
//! Run with `--test-threads=1 --nocapture` to count actual GPU comparisons.

mod common;
#[path = "conv3d/support.rs"]
mod winograd_support;

use common::{
    Buffer, Device, Dtype, dispatch_threadgroups, read_slice, shared_bytes, shared_slice,
    shared_zeroed,
};
use objc2_metal::MTLSize;
use scratchy_target_metal as backend;
use scratchy_target_metal::aot::baked_pipeline;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::interpreter::metal::pipelines::Conv3dBody;
use scratchy_target_metal::specialized_pipeline_cache::ConstantValue;
use winograd_support::{ALPHA, Bindings, Dims, OUT, Oracle, PastStore, WinogradPipelines};

// 13 shapes at two dtypes per body, two more per steel tile and dtype,
// plus one stale-history control per steel tile.
const BASE_CASES: usize = 88;
const WINOGRAD_BODIES: [Conv3dBody; 1] = [Conv3dBody::Winograd64];
const WINOGRAD_DTYPES: [Dtype; 2] = [Dtype::Bf16, Dtype::F16];
const WINOGRAD_TAPS: [usize; 2] = [3, 1];
const WINOGRAD_FRAMES: [usize; 2] = [1, 4];
const WINOGRAD_SHAPES: [[usize; 4]; 3] = [[13, 17, 32, 224], [12, 18, 64, 192], [7, 8, 96, 160]];
const GATE_PASSING: Dims = Dims([2, 32, 64, 32, 224, 3, 3, 3]);
const WITNESS_TAPS: [usize; 3] = [0, 1, 2];
const WITNESS_TILE_CORNERS: [[usize; 2]; 2] = [[OUT, OUT], [2 * OUT, 2 * OUT]];
const WINOGRAD_HEALTHY: usize = WINOGRAD_BODIES.len()
    * WINOGRAD_DTYPES.len()
    * (WINOGRAD_SHAPES.len() * WINOGRAD_TAPS.len() * WINOGRAD_FRAMES.len() + 1);
// The gate-passing shape once more per dtype, Steel32's tile baked into the GEMM.
const WINOGRAD_STEEL32_GATE: usize = WINOGRAD_DTYPES.len();
const WINOGRAD_WITNESSES: usize =
    WINOGRAD_BODIES.len() * (WITNESS_TAPS.len() * ALPHA * WITNESS_TILE_CORNERS.len() + 2);
// 88 legacy + 78 Winograd: 26 healthy + 2 steel32-tile gates + 50 witnesses.
const CASES: usize = BASE_CASES + WINOGRAD_HEALTHY + WINOGRAD_STEEL32_GATE + WINOGRAD_WITNESSES;
const _: () = assert!(CASES == 166);
const STEEL_BODIES: [Conv3dBody; 2] = [Conv3dBody::Steel64, Conv3dBody::Steel32];
const DIRECT_THREADS: usize = 256;
const STORE_THREADS: usize = 256;

#[derive(Clone, Copy, Debug)]
struct Case<const H: usize, const W: usize, const C: usize, const N: usize> {
    frames: usize,
    taps: [usize; 3],
    dtype: Dtype,
    body: Conv3dBody,
}

impl<const H: usize, const W: usize, const C: usize, const N: usize> Case<H, W, C, N> {
    fn reference(self, clip: &[f32], weights: &[f32]) -> (Vec<f32>, Vec<f64>) {
        let [kt, kh, kw] = self.taps;
        let (ph, pw) = ((kh - 1) / 2, (kw - 1) / 2);
        let (padded_h, padded_w) = (H + 2 * ph, W + 2 * pw);
        let at = |f, h, w| ((f * padded_h + h) * padded_w + w) * C;
        // Materialize the padded clip instead of reproducing the shader's border and source
        // branches. The first output starts at time zero in this concatenated clip.
        let mut padded = vec![0.0; clip.len() / (H * W * C) * padded_h * padded_w * C];
        for (row, pixel) in clip.as_chunks::<C>().0.iter().enumerate() {
            let offset = at(row / (H * W), row / W % H + ph, row % W + pw);
            padded[offset..offset + C].copy_from_slice(pixel);
        }
        let mut out = Vec::with_capacity(self.frames * H * W * N);
        let mut magnitudes = Vec::with_capacity(self.frames * H * W * N);
        for f in 0..self.frames {
            for h in 0..H {
                for w in 0..W {
                    for filter in weights.chunks_exact(C * kt * kh * kw) {
                        let mut sum = 0.0;
                        let mut magnitude = 0.0f64;
                        for (i, &weight) in filter.iter().enumerate() {
                            let c = i / (kt * kh * kw);
                            let t = i / (kh * kw) % kt;
                            let y = i / kw % kh;
                            let x = i % kw;
                            let input = padded[at(f + t, h + y, w + x) + c];
                            sum += input * weight;
                            magnitude += (f64::from(input) * f64::from(weight)).abs();
                        }
                        out.push(sum);
                        magnitudes.push(magnitude);
                    }
                }
            }
        }
        (out, magnitudes)
    }

    fn assert_matches(self, got: &[f32], (want, magnitudes): &(Vec<f32>, Vec<f64>)) {
        assert_eq!(got.len(), want.len());
        let [kt, kh, kw] = self.taps;
        let k = (C * kt * kh * kw) as f64;
        for (i, ((&got, &want), &magnitude)) in got.iter().zip(want).zip(magnitudes).enumerate() {
            let exponent =
                i32::try_from((want.to_bits() >> 23) & 0xff).expect("8-bit exponent") - 127;
            let bf16_ulp = 2.0f64.powi(exponent.max(-126) - 7);
            let ulp = match self.dtype {
                Dtype::Bf16 => bf16_ulp,
                // The f16 subnormal spacing can be larger than the BF16 cap.
                Dtype::F16 => 2.0f64.powi(exponent.max(-14) - 10).min(bf16_ulp),
                Dtype::F32 => unreachable!("Conv3D has no f32 symbol"),
            };
            // gamma_K bound: an f32 dot product of K terms in any order errs by at most K*2^-24*sum|x*w|.
            let allowance = ulp + k * 2.0f64.powi(-24) * magnitude;
            assert!(
                (f64::from(got) - f64::from(want)).abs() <= allowance,
                "{self:?} element {i}: expected {want}, got {got} (allowance = {allowance})"
            );
        }
    }
}

const fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

fn run_case<const H: usize, const W: usize, const C: usize, const N: usize>(
    device: &Device,
    case: Case<H, W, C, N>,
    check_stale: bool,
) -> Option<()> {
    let [kt, kh, kw] = case.taps;
    let dtype = case.dtype;
    let uint = |slot: u16, dim| ConstantValue::uint(slot, u32::try_from(dim).expect("fixture dim"));
    let store_constants = vec![
        uint(0, case.frames),
        uint(1, H),
        uint(2, W),
        uint(3, C),
        uint(5, kt),
    ];
    let mut constants = store_constants.clone();
    constants.extend([uint(4, N), uint(6, kh), uint(7, kw)]);
    let rows = case.frames * H * W;
    let output_elements = rows * N;
    let (symbol, label, groups, threads, guard_elements, k_tile) = match case.body.tile() {
        Some(tile) => {
            constants.extend(
                (8u16..=12)
                    .zip(tile)
                    .map(|(slot, dim)| ConstantValue::int(slot, dim)),
            );
            let [bm, bn, bk, wm, wn] = tile.map(|dim| usize::try_from(dim).expect("positive tile"));
            let groups = MTLSize {
                width: rows.div_ceil(bm),
                height: N.div_ceil(bn),
                depth: 1,
            };
            (
                "conv3d",
                format!("{bm}x{bn}"),
                groups,
                size(wm * wn * 32),
                groups.width * bm * N + groups.height * bn,
                Some(bk),
            )
        }
        None => {
            let groups = size(output_elements.div_ceil(DIRECT_THREADS));
            (
                "conv3d_direct",
                String::from("direct"),
                groups,
                size(DIRECT_THREADS),
                groups.width * DIRECT_THREADS + N,
                None,
            )
        }
    };
    let conv = baked_pipeline(
        device,
        "conv3d",
        &format!("{symbol}_{}", dtype.tag()),
        constants,
    )
    .expect("conv3d pipeline");
    let frame_elements = H * W * C;
    let cache_elements = 2 * frame_elements;
    let cache_bytes = cache_elements * dtype.size_bytes();
    let cache = (kt > 1).then(|| {
        let store = baked_pipeline(
            device,
            "conv3d",
            &format!("conv3d_store_past_{}", dtype.tag()),
            store_constants,
        )
        .expect("conv3d_store_past pipeline");
        (shared_zeroed(device, cache_bytes), store)
    });

    let values = |len, mut seed: u16| -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(25_173).wrapping_add(13_849);
                dtype.round(f32::from(seed) / 32_768.0 - 1.0)
            })
            .collect()
    };
    let taps = kt * kh * kw;
    let k = C * taps;
    let weights = values(N * k, 301);
    let mut transposed: Vec<_> = (0..N * k)
        .map(|i| weights[(i / k * C + i % C) * taps + i / C % taps])
        .collect();
    let k_tail = k_tile.filter(|&bk| !k.is_multiple_of(bk));
    if let Some(bk) = k_tail {
        // A missing K mask reads nonzero data, not an allocator's zero-fill.
        transposed.resize(transposed.len() + bk, 1.0);
    }
    let w = shared_bytes(device, &dtype.bytes(&transposed));
    let convolve = |x: &Buffer, past: Option<&Buffer>| -> Option<Vec<f32>> {
        // Cover the rounded-up grid even at the true row stride N, and check its first guard row.
        let out = shared_slice(device, &vec![u16::MAX; guard_elements]);
        let mut buffers = vec![&out, x, &w];
        buffers.extend(past); // KT=1 has no history binding at all.
        if !dispatch_threadgroups(device, &conv, &buffers, groups, threads) {
            return None;
        }
        let bits = read_slice::<u16>(&out, output_elements + N);
        assert_eq!(bits[output_elements..], [u16::MAX; N], "{case:?} guard row");
        Some(dtype.decode(&out, output_elements))
    };

    let prefix = if cache.is_some() { cache_elements } else { 0 };
    let chunk_elements = case.frames * frame_elements;
    let mut clip = vec![0.0; prefix];
    for (call, seed) in [812, 1597].into_iter().enumerate() {
        let mut x = values(chunk_elements, seed);
        clip.extend_from_slice(&x);
        if let Some(bk) = k_tail {
            x.resize(
                chunk_elements + bk.div_ceil(C * kh * kw) * frame_elements,
                1.0,
            );
        }
        let input = shared_bytes(device, &dtype.bytes(&x));
        let got = convolve(&input, cache.as_ref().map(|(past, _)| past))?;
        case.assert_matches(
            &got,
            &case.reference(&clip[call * chunk_elements..], &weights),
        );

        if check_stale && call == 1 {
            let zeroed = shared_zeroed(device, cache_bytes);
            let stale = convolve(&input, Some(&zeroed))?;
            let mut zero_history = vec![0.0; cache_elements];
            zero_history.extend_from_slice(&x[..chunk_elements]);
            case.assert_matches(&stale, &case.reference(&zero_history, &weights));
            assert_ne!(got, stale, "second call must depend on the first chunk");
        }

        if let Some((past, store)) = &cache {
            // The dispatch helper drains each submission, so the convolution has finished
            // reading past and the next chunk cannot race this cache write.
            if !dispatch_threadgroups(
                device,
                store,
                &[past, &input],
                size(frame_elements.div_ceil(STORE_THREADS)),
                size(STORE_THREADS),
            ) {
                return None;
            }
            let tail = &clip[clip.len() - cache_elements..];
            assert_eq!(
                read_slice::<u8>(past, cache_bytes),
                dtype.bytes(tail),
                "{case:?} call {call} cache bits"
            );
        }
    }
    println!(
        "\nGPU-PASS conv3d/{}/f{}-{H}x{W}-{C}to{N}/{kt}x{kh}x{kw}/{label}{}",
        dtype.tag(),
        case.frames,
        if check_stale {
            "/stale_past_differs"
        } else {
            ""
        }
    );
    Some(())
}

fn run_pointwise<const H: usize, const W: usize, const C: usize, const N: usize>(
    device: &Device,
    dtype: Dtype,
    body: Conv3dBody,
) -> Option<()> {
    let case = Case::<H, W, C, N> {
        frames: 1,
        taps: [1, 1, 1],
        dtype,
        body,
    };
    run_case(device, case, false)
}

fn tile_cases(device: &Device, dtype: Dtype, body: Conv3dBody) -> Option<usize> {
    let mut passed = 0;
    for frames in [1usize, 4] {
        let rows = frames * 3 * 5;
        let tail = match body.tile() {
            Some([bm, ..]) => rows % usize::try_from(bm).expect("positive BM"),
            None => rows * 5 % DIRECT_THREADS,
        };
        assert_ne!(tail, 0, "must overlaunch {body:?}");
        for taps in [[3, 3, 3], [1, 3, 3], [3, 1, 1], [1, 1, 1]] {
            let case = Case::<3, 5, 3, 5> {
                frames,
                taps,
                dtype,
                body,
            };
            run_case(device, case, false)?;
            passed += 1;
        }
    }
    run_pointwise::<7, 9, 32, 64>(device, dtype, body)?;
    run_pointwise::<8, 8, 32, 67>(device, dtype, body)?;
    run_pointwise::<8, 8, 32, 3>(device, dtype, body)?;
    run_pointwise::<8, 8, 19, 64>(device, dtype, body)?;
    let multi_tile = Case::<17, 17, 96, 96> {
        frames: 2,
        taps: [3, 3, 3],
        dtype,
        body,
    };
    run_case(device, multi_tile, false)?;
    passed += 5;
    if body.tile().is_some() {
        // C=20 splits taps across K tiles and leaves 12 valid columns in the last tile.
        let vector_k_tail = Case::<5, 7, 20, 35> {
            frames: 2,
            taps: [3, 3, 3],
            dtype,
            body,
        };
        run_case(device, vector_k_tail, false)?;
        // One vector per spatial tap; KT=1 must run without a past buffer.
        let single_vector = Case::<5, 7, 4, 33> {
            frames: 1,
            taps: [1, 3, 3],
            dtype,
            body,
        };
        run_case(device, single_vector, false)?;
        passed += 2;
    }
    Some(passed)
}

#[test]
fn conv3d_guard_row_untouched() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let mut passed = 0;
    for body in STEEL_BODIES.into_iter().chain([Conv3dBody::Direct]) {
        for dtype in [Dtype::Bf16, Dtype::F16] {
            let Some(count) = tile_cases(&dev.device, dtype, body) else {
                return;
            };
            passed += count;
        }
    }
    assert_eq!(passed + STEEL_BODIES.len(), BASE_CASES);
}

#[test]
fn conv3d_stale_past_differs() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    for body in STEEL_BODIES {
        let case = Case::<3, 5, 3, 5> {
            frames: 1,
            taps: [3, 1, 1],
            dtype: Dtype::Bf16,
            body,
        };
        if run_case(&dev.device, case, true).is_none() {
            return;
        }
    }
}

struct Operands {
    x: Vec<f32>,
    past: Vec<f32>,
    weights: Vec<f32>,
}

impl Operands {
    fn zeros(dims: Dims) -> Self {
        let [f, h, w, c, n, kt, kh, kw] = dims.0;
        Self {
            x: vec![0.0; f * h * w * c],
            past: vec![0.0; if kt > 1 { 2 * h * w * c } else { 0 }],
            weights: vec![0.0; n * kt * kh * kw * c],
        }
    }

    fn seeded(dims: Dims, dtype: Dtype) -> Self {
        fn fill(values: &mut [f32], dtype: Dtype, mut seed: u32, scale: f32) {
            for v in values {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = dtype.round(((seed >> 8) as f32 / 8_388_608.0 - 1.0) * scale);
            }
        }
        let mut operands = Self::zeros(dims);
        let [_, _, _, c, _, kt, kh, kw] = dims.0;
        fill(&mut operands.x, dtype, 812, 1.0);
        fill(&mut operands.past, dtype, 1_597, 1.0);
        fill(
            &mut operands.weights,
            dtype,
            301,
            ((kt * kh * kw * c) as f32).sqrt().recip(),
        );
        operands
    }
}

struct WinogradCase {
    name: String,
    dims: Dims,
    dtype: Dtype,
    tile: Option<[i32; 5]>,
}

fn run_winograd_case(
    device: &Device,
    case: WinogradCase,
    operands: Operands,
    witnesses: &[(usize, f64, f64)],
) {
    let WinogradCase {
        name,
        dims,
        dtype,
        tile,
    } = case;
    let [f, h, w, c, n, kt, ..] = dims.0;
    let frame = h * w * c;
    let output_elements = f * h * w * n;
    let x = shared_bytes(device, &dtype.bytes(&operands.x));
    let weights = shared_bytes(device, &dtype.bytes(&operands.weights));
    let past = (kt > 1).then(|| shared_bytes(device, &dtype.bytes(&operands.past)));
    let out = shared_slice(device, &vec![u16::MAX; output_elements + n]);
    const GUARD: usize = ALPHA * ALPHA;
    const SENTINEL: u32 = 0x7fc0_dead;
    let lengths = dims.scratch();
    let scratch = lengths.map(|len| {
        let mut storage = vec![0u32; len + GUARD];
        storage[len..].fill(SENTINEL);
        shared_slice(device, &storage)
    });
    let pipelines = WinogradPipelines::bake(device, dims, dtype, tile);
    // The launch width comes from the baked pipeline, never a host-side restatement.
    println!("\nGEMM-THREADS {name} = {}", pipelines.gemm_threads());
    let mut stages = Vec::from(pipelines.dispatches(Bindings {
        out: &out,
        x: &x,
        w: &weights,
        past: past.as_ref(),
        scratch: &scratch,
    }));
    let store = past.as_ref().map(|_| PastStore::bake(device, dims, dtype));
    if let (Some(store), Some(past)) = (&store, &past) {
        stages.push(store.dispatch(past, &x));
    }
    winograd_support::submit(device, &name, &stages);

    assert_eq!(
        read_slice::<u16>(&out, output_elements + n)[output_elements..],
        vec![u16::MAX; n],
        "{name}: output guard row",
    );
    for (i, (buffer, len)) in scratch.iter().zip(lengths).enumerate() {
        assert_eq!(
            read_slice::<u32>(buffer, len + GUARD)[len..],
            [SENTINEL; GUARD],
            "{name}: scratch buffer {i} guard",
        );
    }
    let history = &operands.past[operands.past.len() - (kt - 1) * frame..];
    let clip = [history, &operands.x].concat();
    if let Some(past) = &past {
        let last_two = &clip[clip.len() - 2 * frame..];
        assert_eq!(
            read_slice::<u8>(past, 2 * frame * dtype.size_bytes()),
            dtype.bytes(last_two),
            "{name}: cache"
        );
    }
    let oracle = Oracle::new(dims, &clip, &operands.weights);
    let rate = winograd_support::assert_winograd_matches(
        &oracle,
        &name,
        dtype,
        &dtype.decode(&out, output_elements),
        (0..output_elements).collect(),
        witnesses,
    );
    println!("GPU-PASS {name} mismatch-rate={:.4}%", 100.0 * rate);
}

#[test]
fn conv3d_winograd_healthy() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let shapes = WINOGRAD_SHAPES
        .into_iter()
        .flat_map(|[h, w, c, n]| {
            WINOGRAD_FRAMES.into_iter().flat_map(move |f| {
                WINOGRAD_TAPS
                    .into_iter()
                    .map(move |kt| Dims([f, h, w, c, n, kt, 3, 3]))
            })
        })
        .chain([GATE_PASSING]);
    let mut passed = 0;
    for dims in shapes {
        let [f, h, w, c, n, kt, ..] = dims.0;
        for dtype in WINOGRAD_DTYPES {
            for body in WINOGRAD_BODIES {
                let name = format!(
                    "conv3d_winograd/{}/f{f}-{h}x{w}-{c}to{n}/{kt}x3x3/{body:?}",
                    dtype.tag()
                );
                run_winograd_case(
                    &dev.device,
                    WinogradCase {
                        name,
                        dims,
                        dtype,
                        tile: body.tile(),
                    },
                    Operands::seeded(dims, dtype),
                    &[],
                );
                passed += 1;
            }
        }
    }
    // The gate-passing shape once more per dtype: the Winograd64 stages with
    // Steel32's tile baked into the GEMM's slots 8-12, so the smaller GEMM
    // tiling stays tested without a Winograd32 body.
    let [f, h, w, c, n, kt, ..] = GATE_PASSING.0;
    for dtype in WINOGRAD_DTYPES {
        let name = format!(
            "conv3d_winograd/{}/f{f}-{h}x{w}-{c}to{n}/{kt}x3x3/gate/steel32-tile",
            dtype.tag()
        );
        run_winograd_case(
            &dev.device,
            WinogradCase {
                name,
                dims: GATE_PASSING,
                dtype,
                tile: Conv3dBody::Steel32.tile(),
            },
            Operands::seeded(GATE_PASSING, dtype),
            &[],
        );
        passed += 1;
    }
    assert_eq!(passed, WINOGRAD_HEALTHY + WINOGRAD_STEEL32_GATE);
}

fn witness_dims(kt: usize) -> Dims {
    let [h, w, c, n] = WINOGRAD_SHAPES[0];
    Dims([1, h, w, c, n, kt, 3, 3])
}

#[test]
fn conv3d_winograd_witness_diagonal() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let dims = witness_dims(3);
    let [_, h, w, c, n, _, kh, kw] = dims.0;
    for body in WINOGRAD_BODIES {
        for t in WITNESS_TAPS {
            for r in 0..ALPHA {
                for (tile, [y0, x0]) in WITNESS_TILE_CORNERS.into_iter().enumerate() {
                    let y = (y0 + r - 1).min(h - 1);
                    let x = (x0 + r - 1).min(w - 1);
                    let pixel = y * w + x;
                    let mut operands = Operands::zeros(dims);
                    if t < 2 {
                        operands.past[(t * h * w + pixel) * c] = 1.0;
                    } else {
                        operands.x[pixel * c] = 1.0;
                    }
                    operands.weights[((t * kh + 1) * kw + 1) * c] = 1.0;
                    let name =
                        format!("conv3d_winograd_witness_diagonal_{body:?}/t{t}-r{r}-tile{tile}");
                    run_winograd_case(
                        &dev.device,
                        WinogradCase {
                            name,
                            dims,
                            dtype: Dtype::Bf16,
                            tile: body.tile(),
                        },
                        operands,
                        &[(pixel * n, 1.0, 0.1)],
                    );
                }
            }
        }
    }
}

#[test]
fn conv3d_winograd_witness_two_slots() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let dims = witness_dims(2);
    let [_, h, w, c, n, _, _, kw] = dims.0;
    let pixel = 7 * w + 8;
    for body in WINOGRAD_BODIES {
        let mut operands = Operands::zeros(dims);
        operands.past[pixel * c] = 3.0;
        operands.past[(h * w + pixel) * c] = 1.0;
        operands.weights[(kw + 1) * c] = 1.0;
        let name = format!("conv3d_winograd_witness_two_slots_{body:?}");
        run_winograd_case(
            &dev.device,
            WinogradCase {
                name,
                dims,
                dtype: Dtype::Bf16,
                tile: body.tile(),
            },
            operands,
            &[(pixel * n, 1.0, 0.2)],
        );
    }
}

#[test]
fn conv3d_winograd_witness_offcentre() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let dims = witness_dims(1);
    let [_, _, w, c, n, ..] = dims.0;
    let pixel = 8 * w + 9;
    for body in WINOGRAD_BODIES {
        let mut operands = Operands::zeros(dims);
        operands.x[pixel * c] = 1.0;
        operands.weights[c] = 1.0; // kh=0, kw=1
        let name = format!("conv3d_winograd_witness_offcentre_{body:?}");
        run_winograd_case(
            &dev.device,
            WinogradCase {
                name,
                dims,
                dtype: Dtype::Bf16,
                tile: body.tile(),
            },
            operands,
            &[((pixel + w) * n, 1.0, 0.1), ((pixel + 1) * n, 0.0, 0.1)],
        );
    }
}

#[test]
fn conv3d_winograd_symbols_bake() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let symbols = [
        ("conv3d_winograd_weight_bf16", None),
        ("conv3d_winograd_weight_f16", None),
        ("conv3d_winograd_input_bf16", None),
        ("conv3d_winograd_input_f16", None),
        ("conv3d_winograd_output_bf16", None),
        ("conv3d_winograd_output_f16", None),
        ("conv3d_winograd_gemm", Conv3dBody::Winograd64.tile()),
    ];
    println!(); // Separate the first marker from libtest's test-name prefix.
    for (symbol, tile) in symbols {
        assert!(
            baked_pipeline(&dev.device, "conv3d", symbol, GATE_PASSING.constants(tile)).is_ok(),
            "{symbol}"
        );
        println!("BAKE-PASS conv3d_winograd_symbol {symbol}");
    }
}
