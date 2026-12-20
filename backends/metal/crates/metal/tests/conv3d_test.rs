// SPDX-License-Identifier: Apache-2.0
//! Standalone baked causal Conv3D and its two-frame cache on the production MTL4 path.
//! Run with `--test-threads=1 --nocapture` to count actual GPU comparisons.

mod common;

use common::{
    Buffer, Device, Dtype, dispatch_threadgroups, read_slice, shared_bytes, shared_zeroed,
};
use objc2_metal::MTLSize;
use scratchy_target_metal::aot::baked_pipeline;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::specialized_pipeline_cache::ConstantValue;

// Four tap shapes × two chunk lengths × two dtypes, plus the zeroed-cache control.
const CASES: usize = 17;
const H: usize = 3;
const W: usize = 5;
const C: usize = 3;
const N: usize = 5;
const FRAME_ELEMENTS: usize = H * W * C;
const CACHE_ELEMENTS: usize = 2 * FRAME_ELEMENTS;
const THREADS: usize = 256;

#[derive(Clone, Copy, Debug)]
struct Case {
    frames: usize,
    taps: [usize; 3],
    dtype: Dtype,
}

impl Case {
    fn reference(self, clip: &[f32], weights: &[f32]) -> Vec<f32> {
        let [kt, kh, kw] = self.taps;
        let (ph, pw) = ((kh - 1) / 2, (kw - 1) / 2);
        let (padded_h, padded_w) = (H + 2 * ph, W + 2 * pw);
        let at = |f, h, w| ((f * padded_h + h) * padded_w + w) * C;
        // Materialize the padded clip instead of reproducing the shader's border and source
        // branches. The first output starts at time zero in this concatenated clip.
        let mut padded = vec![0.0; clip.len() / FRAME_ELEMENTS * padded_h * padded_w * C];
        for (row, pixel) in clip.as_chunks::<C>().0.iter().enumerate() {
            let offset = at(row / (H * W), row / W % H + ph, row % W + pw);
            padded[offset..offset + C].copy_from_slice(pixel);
        }
        let mut out = Vec::with_capacity(self.frames * H * W * N);
        for f in 0..self.frames {
            for h in 0..H {
                for w in 0..W {
                    for filter in weights.chunks_exact(C * kt * kh * kw) {
                        let mut sum = 0.0;
                        for (i, &weight) in filter.iter().enumerate() {
                            let c = i / (kt * kh * kw);
                            let t = i / (kh * kw) % kt;
                            let y = i / kw % kh;
                            let x = i % kw;
                            sum += padded[at(f + t, h + y, w + x) + c] * weight;
                        }
                        out.push(sum);
                    }
                }
            }
        }
        out
    }

    fn assert_matches(self, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
            let exponent =
                i32::try_from((want.to_bits() >> 23) & 0xff).expect("8-bit exponent") - 127;
            let bf16_ulp = 2.0f64.powi(exponent.max(-126) - 7);
            let ulp = match self.dtype {
                Dtype::Bf16 => bf16_ulp,
                // The f16 subnormal spacing can be larger than the BF16 cap.
                Dtype::F16 => 2.0f64.powi(exponent.max(-14) - 10).min(bf16_ulp),
                Dtype::F32 => unreachable!("Conv3D has no f32 symbol"),
            };
            assert!(
                (f64::from(got) - f64::from(want)).abs() <= ulp,
                "{self:?} element {i}: expected {want}, got {got} (one ULP = {ulp})"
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

fn run_case(device: &Device, case: Case, check_stale: bool) -> Option<()> {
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
    let conv = baked_pipeline(
        device,
        "conv3d",
        &format!("conv3d_{}", dtype.tag()),
        constants,
    )
    .expect("conv3d pipeline");
    let cache_bytes = CACHE_ELEMENTS * dtype.size_bytes();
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
    let weights = values(N * C * kt * kh * kw, 301);
    let w = shared_bytes(device, &dtype.bytes(&weights));
    let output_elements = case.frames * H * W * N;
    let groups = output_elements.div_ceil(THREADS);
    let convolve = |x: &Buffer, past: Option<&Buffer>| -> Option<Vec<f32>> {
        // Allocate the full rounded-up grid, but assert on the first row beyond the output.
        let out = shared_zeroed(device, groups * THREADS * dtype.size_bytes());
        let mut buffers = vec![&out, x, &w];
        buffers.extend(past); // KT=1 has no history binding at all.
        if !dispatch_threadgroups(device, &conv, &buffers, size(groups), size(THREADS)) {
            return None;
        }
        let bits = read_slice::<u16>(&out, output_elements + N);
        assert_eq!(bits[output_elements..], [0; N], "{case:?} guard row");
        Some(dtype.decode(&out, output_elements))
    };

    let prefix = if cache.is_some() { CACHE_ELEMENTS } else { 0 };
    let chunk_elements = case.frames * FRAME_ELEMENTS;
    let mut clip = vec![0.0; prefix];
    for (call, seed) in [812, 1597].into_iter().enumerate() {
        let x = values(chunk_elements, seed);
        let input = shared_bytes(device, &dtype.bytes(&x));
        clip.extend_from_slice(&x);
        let got = convolve(&input, cache.as_ref().map(|(past, _)| past))?;
        case.assert_matches(
            &got,
            &case.reference(&clip[call * chunk_elements..], &weights),
        );

        if check_stale && call == 1 {
            let zeroed = shared_zeroed(device, cache_bytes);
            let stale = convolve(&input, Some(&zeroed))?;
            let mut zero_history = vec![0.0; CACHE_ELEMENTS];
            zero_history.extend_from_slice(&x);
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
                size(FRAME_ELEMENTS.div_ceil(THREADS)),
                size(THREADS),
            ) {
                return None;
            }
            let tail = &clip[clip.len() - CACHE_ELEMENTS..];
            assert_eq!(
                read_slice::<u8>(past, cache_bytes),
                dtype.bytes(tail),
                "{case:?} call {call} cache bits"
            );
        }
    }
    Some(())
}

#[test]
fn conv3d_guard_row_untouched() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let mut passed = 0;
    for dtype in [Dtype::Bf16, Dtype::F16] {
        for frames in [1, 4] {
            assert_ne!(frames * H * W * N % THREADS, 0, "must overlaunch");
            for taps in [[3, 3, 3], [1, 3, 3], [3, 1, 1], [1, 1, 1]] {
                let case = Case {
                    frames,
                    taps,
                    dtype,
                };
                if run_case(&dev.device, case, false).is_none() {
                    return;
                }
                let [kt, kh, kw] = taps;
                println!("\nGPU-PASS conv3d/{}/f{frames}/{kt}x{kh}x{kw}", dtype.tag());
                passed += 1;
            }
        }
    }
    assert_eq!(passed + 1, CASES);
}

#[test]
fn conv3d_stale_past_differs() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let case = Case {
        frames: 1,
        taps: [3, 1, 1],
        dtype: Dtype::Bf16,
    };
    if run_case(&dev.device, case, true).is_some() {
        println!("\nGPU-PASS conv3d/stale_past_differs");
    }
}
