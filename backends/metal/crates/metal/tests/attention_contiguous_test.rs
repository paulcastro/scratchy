// SPDX-License-Identifier: Apache-2.0
//! Standalone baked bidirectional attention on the production Metal 4 path.
//! Run serially with `--nocapture` to count comparisons that actually ran.

mod common;

use common::{Device, Dtype, dispatch_threadgroups, read_slice, shared_bytes, shared_zeroed};
use objc2_metal::{MTLComputePipelineState as _, MTLSize};
use scratchy_target_metal::aot::baked_pipeline;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::specialized_pipeline_cache::ConstantValue;

const CASES: usize = 34; // Four shapes × four head dims × two dtypes, plus two small-tile cases.
const HEADS: usize = 2;
const DEFAULT_QUERY_TILE: usize = 32;
const SMALL_QUERY_TILE: usize = 16;
const HEAD_DIMS: [u16; 4] = [64, 96, 128, 256];
const DTYPES: [Dtype; 2] = [Dtype::Bf16, Dtype::F16];
const FULL_KEY_TILES: [(usize, usize); 3] = [(64, 64), (4096, 512), (1950, 512)];
const PARTIAL_KEY_TILE: (usize, usize) = (77, 333);
const _: () =
    assert!(CASES == (FULL_KEY_TILES.len() + 1) * HEAD_DIMS.len() * DTYPES.len() + DTYPES.len());

#[derive(Clone, Copy, Debug)]
struct Case {
    tq: usize,
    tk: usize,
    bd: u16,
    dtype: Dtype,
    query_tile: usize,
}

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Case {
    fn inputs(self) -> Inputs {
        let bd = usize::from(self.bd);
        let width = HEADS * bd;
        let values = |n, mut state: u32| {
            (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let sample = u16::try_from(state >> 16).expect("upper 16 bits");
                    self.dtype.round(f32::from(sample) / 16_384.0 - 2.0)
                })
                .collect()
        };
        let mut input = Inputs {
            q: values(self.tq * width, 1770),
            k: values(self.tk * width, 1769),
            v: values(self.tk * width, 2307),
        };
        if (self.tq, self.tk) == PARTIAL_KEY_TILE && self.bd == 64 && self.dtype == Dtype::Bf16 {
            // The first query meets a logit of 128 in the last K tile,
            // overflowing unshifted f32 exp and forcing a late max update.
            let last = (self.tk - 1) * width;
            input.q[..bd].fill(4.0);
            input.k[last..last + bd].fill(4.0);
        }
        input
    }

    // Materialize all scores for one query/head; no tiling or online softmax.
    // Inputs have already been rounded to exactly what the GPU will load.
    fn reference(self, input: &Inputs, key_rows: usize) -> Vec<f64> {
        let bd = usize::from(self.bd);
        let width = HEADS * bd;
        let scale = 1.0 / f64::from(self.bd).sqrt();
        let q = input.q.iter().copied().map(f64::from).collect::<Vec<_>>();
        let k = input.k[..key_rows * width]
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        let v = input.v[..key_rows * width]
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        let mut out = vec![0.0; q.len()];
        let mut scores = vec![0.0; key_rows];
        for (query, output) in q.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            for head in 0..HEADS {
                let cols = head * bd..(head + 1) * bd;
                let query = &query[cols.clone()];
                for (score, key) in scores.iter_mut().zip(k.chunks_exact(width)) {
                    *score = query
                        .iter()
                        .zip(&key[cols.clone()])
                        .map(|(q, k)| q * k)
                        .sum::<f64>()
                        * scale;
                }
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for score in &mut scores {
                    *score = (*score - max).exp();
                }
                let sum: f64 = scores.iter().sum();
                let result = &mut output[cols.clone()];
                for (&weight, value) in scores.iter().zip(v.chunks_exact(width)) {
                    for (o, &v) in result.iter_mut().zip(&value[cols.clone()]) {
                        *o += (weight / sum) * v;
                    }
                }
            }
        }
        out
    }

    fn assert_matches(self, got: &[f32], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        let (mut dot, mut got_sq, mut want_sq, mut max_err, mut max_ref) =
            (0.0, 0.0, 0.0, 0.0_f64, 0.0_f64);
        for (&got, &want) in got.iter().zip(want) {
            let got = f64::from(got);
            dot += got * want;
            got_sq += got * got;
            want_sq += want * want;
            max_err = max_err.max((got - want).abs());
            max_ref = max_ref.max(want.abs());
        }
        let cosine = dot / (got_sq * want_sq).sqrt();
        let limit = max_ref / 128.0;
        assert!(
            cosine >= 0.9999 && max_err <= limit,
            "{self:?}: cosine={cosine}, max_abs_err={max_err}, limit={limit}"
        );
    }

    fn run(self, device: &Device, check_tail: bool) -> Option<()> {
        let uint = |slot, dim| ConstantValue::uint(slot, u32::try_from(dim).expect("fixture dim"));
        let pipeline = baked_pipeline(
            device,
            "attention_contiguous",
            &format!("attention_contiguous_{}", self.dtype.tag()),
            vec![
                uint(0, self.tq),
                uint(1, self.tk),
                uint(2, HEADS),
                ConstantValue::uint(3, u32::from(self.bd)),
                ConstantValue::float(4, 1.0 / f32::from(self.bd).sqrt()),
                uint(5, self.query_tile),
            ],
        )
        .expect("contiguous attention pipeline");
        // The dispatch width comes from the baked pipeline, never a host-side guess.
        let threads = pipeline.maxTotalThreadsPerThreadgroup();
        assert!(threads > 0);
        println!(
            "\nTHREADS attention_contiguous/{}/{}x{}/d{}/qt{} = {}",
            self.dtype.tag(),
            self.tq,
            self.tk,
            self.bd,
            self.query_tile,
            threads
        );
        let mut input = self.inputs();
        let width = HEADS * usize::from(self.bd);
        let groups = self.tq.div_ceil(self.query_tile);
        let elements = self.tq * width;
        let capacity = groups * self.query_tile * width;
        let q = shared_bytes(device, &self.dtype.bytes(&input.q));
        let k = shared_bytes(device, &self.dtype.bytes(&input.k));
        let dispatch = |values: &[f32]| {
            let v = shared_bytes(device, &self.dtype.bytes(values));
            let out = shared_zeroed(device, capacity * self.dtype.size_bytes());
            if !dispatch_threadgroups(
                device,
                &pipeline,
                &[&out, &q, &k, &v],
                MTLSize {
                    width: groups,
                    height: HEADS,
                    depth: 1,
                },
                MTLSize {
                    width: threads,
                    height: 1,
                    depth: 1,
                },
            ) {
                return None;
            }
            let guard = read_slice::<u16>(&out, capacity);
            assert!(
                guard[elements..].iter().all(|&x| x == 0),
                "{self:?}: Q tail wrote out of bounds"
            );
            Some(self.dtype.decode(&out, elements))
        };
        let got = dispatch(&input.v)?;
        let want = self.reference(&input, self.tk);
        self.assert_matches(&got, &want);
        if check_tail {
            let truncated = self.reference(&input, self.tq);
            assert_ne!(
                want, truncated,
                "{self:?}: using TQ for K must change the reference"
            );
            self.partial_tile_tail_is_read(&mut input, &got, dispatch)?;
        }
        println!(
            "\nGPU-PASS attention_contiguous/{}/{}x{}/d{}/qt{}",
            self.dtype.tag(),
            self.tq,
            self.tk,
            self.bd,
            self.query_tile
        );
        Some(())
    }

    fn partial_tile_tail_is_read(
        self,
        input: &mut Inputs,
        original: &[f32],
        dispatch: impl FnOnce(&[f32]) -> Option<Vec<f32>>,
    ) -> Option<()> {
        let last = (self.tk - 1) * HEADS * usize::from(self.bd);
        input.v[last..].fill(64.0);
        let boosted = dispatch(&input.v)?;
        self.assert_matches(&boosted, &self.reference(input, self.tk));
        assert_ne!(
            original, boosted,
            "{self:?}: the last key's V must change out"
        );
        Some(())
    }
}

fn run_tiled(
    shapes: &[(usize, usize)],
    head_dims: &[u16],
    dtypes: &[Dtype],
    query_tile: usize,
    check_tail: bool,
) {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    for &(tq, tk) in shapes {
        for &bd in head_dims {
            for &dtype in dtypes {
                if (Case {
                    tq,
                    tk,
                    bd,
                    dtype,
                    query_tile,
                })
                .run(&dev.device, check_tail)
                .is_none()
                {
                    return;
                }
            }
        }
    }
}

fn run_cases(shapes: &[(usize, usize)], check_tail: bool) {
    run_tiled(shapes, &HEAD_DIMS, &DTYPES, DEFAULT_QUERY_TILE, check_tail);
}

#[test]
fn attention_contiguous_matches_reference() {
    run_cases(&FULL_KEY_TILES, false);
}

#[test]
fn k_rows_are_not_q_rows() {
    run_cases(&[PARTIAL_KEY_TILE], true);
}

#[test]
fn small_query_tile_matches_reference() {
    run_tiled(
        &[FULL_KEY_TILES[0]],
        &[64u16],
        &DTYPES,
        SMALL_QUERY_TILE,
        false,
    );
}
