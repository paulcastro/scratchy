// SPDX-License-Identifier: Apache-2.0
//! Standalone baked causal Conv3D and its two-frame cache on the production MTL4 path.
//! Run with `--test-threads=1 --nocapture` to count actual GPU comparisons.

mod common;

use common::{
    Buffer, Device, Dtype, dispatch_threadgroups, read_slice, shared_bytes, shared_slice,
    shared_zeroed,
};
use objc2_metal::MTLSize;
use scratchy_target_metal::aot::baked_pipeline;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::interpreter::metal::pipelines::Conv3dBody;
use scratchy_target_metal::specialized_pipeline_cache::ConstantValue;

// 13 shapes at two dtypes per body, two more per steel tile and dtype,
// plus one stale-history control per steel tile.
const CASES: usize = 88;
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
    assert_eq!(passed + STEEL_BODIES.len(), CASES);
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
