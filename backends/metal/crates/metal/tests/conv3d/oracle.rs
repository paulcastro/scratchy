// SPDX-License-Identifier: Apache-2.0
//! Independent f64 spatial correlation and componentwise Winograd error bound.

use std::array::from_fn;

use super::{ALPHA, Dims, OUT, backend};
use backend::mtl4_dispatch::Dtype;
use backend::winograd::{AT, BT, G};

type Coefficients = [[f64; ALPHA]; ALPHA];

pub(in super::super) struct Oracle<'a> {
    dims: Dims,
    // The final KT−1 history frames concatenated with x, not the GPU's two-slot cache.
    clip: &'a [f32],
    weights: &'a [f32],
    active_filters: Vec<bool>,
}

impl<'a> Oracle<'a> {
    pub(in super::super) fn new(dims: Dims, clip: &'a [f32], weights: &'a [f32]) -> Self {
        let [f, h, w, c, n, kt, kh, kw] = dims.0;
        assert_eq!(clip.len(), (f + kt - 1) * h * w * c);
        assert_eq!(weights.len(), n * kt * kh * kw * c);
        let active_filters = weights
            .chunks_exact(kt * kh * kw * c)
            .map(|filter| filter.iter().any(|&x| x != 0.0))
            .collect();
        Self {
            dims,
            clip,
            weights,
            active_filters,
        }
    }

    fn coordinate(&self, index: usize) -> [usize; 4] {
        let [_, h, w, _, n, ..] = self.dims.0;
        let row = index / n;
        [row / (h * w), row / w % h, row % w, index % n]
    }

    fn pixel(&self, frame: usize, padded_y: usize, padded_x: usize) -> Option<&[f32]> {
        let [_, h, w, c, _, _, kh, kw] = self.dims.0;
        let y = padded_y.checked_sub(kh / 2)?;
        let x = padded_x.checked_sub(kw / 2)?;
        if y < h && x < w {
            let start = ((frame * h + y) * w + x) * c;
            Some(&self.clip[start..start + c])
        } else {
            None
        }
    }

    pub(in super::super) fn direct(&self, index: usize) -> (f64, f64) {
        let [f, y, x, n] = self.coordinate(index);
        if !self.active_filters[n] {
            return (0.0, 0.0);
        }
        let [_, _, _, c, _, kt, kh, kw] = self.dims.0;
        let mut sum = 0.0;
        let mut abs_sum = 0.0;
        for t in 0..kt {
            for r in 0..kh {
                for s in 0..kw {
                    if let Some(pixel) = self.pixel(f + t, y + r, x + s) {
                        let offset = (((n * kt + t) * kh + r) * kw + s) * c;
                        for (a, b) in pixel.iter().zip(&self.weights[offset..offset + c]) {
                            let product = f64::from(*a) * f64::from(*b);
                            sum += product;
                            abs_sum += product.abs();
                        }
                    }
                }
            }
        }
        (sum, abs_sum)
    }

    fn filter(&self, n: usize) -> Vec<Coefficients> {
        let [_, _, _, c, _, kt, kh, kw] = self.dims.0;
        assert_eq!([kh, kw], [G[0].len(); 2]);
        (0..kt * c)
            .map(|k| {
                let nt = n * kt + k / c;
                envelope(
                    &G,
                    &from_fn(|r| {
                        from_fn(|s| f64::from(self.weights[((nt * kh + r) * kw + s) * c + k % c]))
                    }),
                )
            })
            .collect()
    }

    fn patch(&self, [f, tile_y, tile_x]: [usize; 3]) -> Vec<Coefficients> {
        let [_, _, _, c, _, kt, ..] = self.dims.0;
        (0..kt)
            .flat_map(|t| {
                let pixels: [[Option<&[f32]>; ALPHA]; ALPHA] =
                    from_fn(|r| from_fn(|s| self.pixel(f + t, tile_y * OUT + r, tile_x * OUT + s)));
                (0..c).map(move |ci| {
                    envelope(
                        &BT,
                        &pixels.map(|row| row.map(|p| p.map_or(0.0, |v| f64::from(v[ci])))),
                    )
                })
            })
            .collect()
    }
}

// |A| |x| |Aᵀ| with two short f64 passes, as in the CPU error study.
fn envelope<const I: usize, const O: usize>(a: &[[f64; I]; O], x: &[[f64; I]; I]) -> [[f64; O]; O] {
    let tmp: [[f64; I]; O] = from_fn(|y| {
        from_fn(|x0| {
            a[y].iter()
                .zip(x)
                .map(|(a, row)| a.abs() * row[x0].abs())
                .sum()
        })
    });
    from_fn(|y| from_fn(|x| tmp[y].iter().zip(a[x]).map(|(v, a)| v * a.abs()).sum()))
}

fn gamma(steps: usize, u: f64) -> f64 {
    let ku = steps as f64 * u;
    ku / (1.0 - ku)
}

fn precision(dtype: Dtype) -> (i32, i32) {
    match dtype {
        Dtype::Bf16 => (-126, 7),
        Dtype::F16 => (-14, 10),
        Dtype::F32 => unreachable!("Conv3D output is 16-bit"),
    }
}

fn ulp(dtype: Dtype, value: f64) -> f64 {
    let (emin, bits) = precision(dtype);
    let exponent = ((value.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    2.0f64.powi(exponent.max(emin) - bits)
}

fn round(dtype: Dtype, value: f64) -> f64 {
    // Round on the target's power-of-two lattice directly, without a double f64→f32→T round.
    let step = ulp(dtype, value);
    let rounded = (value / step).round_ties_even() * step;
    let limit = 2.0f64.powi(2 - precision(dtype).0);
    if rounded.abs() >= limit {
        f64::INFINITY.copysign(rounded)
    } else {
        rounded
    }
}

/// hand-tuned threshold, chosen after todo 3's CPU study (healthy F(6,3) ≤ 0.81 %, mutants ≥ 68 %); not derived
/// The 68 % figure is for the transform-row mutation. Sparse witnesses cover wrong-frame reads.
const WINOGRAD_MISMATCH_CAP: f64 = 0.05;

fn assert_winograd_mismatch_rate(case: &str, mismatches: usize, count: usize) -> f64 {
    assert!(count > 0, "{case}: no outputs checked");
    let rate = mismatches as f64 / count as f64;
    assert!(
        rate <= WINOGRAD_MISMATCH_CAP,
        "{case}: mismatch-rate {mismatches}/{count} ({:.3}%) exceeds {WINOGRAD_MISMATCH_CAP}",
        100.0 * rate,
    );
    rate
}

pub(in super::super) fn assert_winograd_matches(
    reference: &Oracle<'_>,
    case: &str,
    dtype: Dtype,
    output: &[f32],
    mut indices: Vec<usize>,
    witnesses: &[(usize, f64, f64)],
) -> f64 {
    fn key(reference: &Oracle<'_>, index: usize) -> ([usize; 3], usize) {
        let [f, y, x, n] = reference.coordinate(index);
        ([f, y / OUT, x / OUT], n)
    }

    let [_, _, _, c, n, kt, kh, kw] = reference.dims.0;
    let length = kt * c;
    let kappa = gamma(length + 4 * ALPHA + 6 + 2, 2.0f64.powi(-24));
    let gamma64 = gamma(length * kh * kw, 2.0f64.powi(-53));
    let u_t = 2.0f64.powi(-1 - precision(dtype).1);
    indices.sort_unstable_by_key(|&i| key(reference, i));
    let mut weights = vec![None; n];
    let mut patch = Vec::new();
    let mut h = [[0.0; OUT]; OUT];
    let mut last = None;
    let mut last_patch = None;
    let mut first_failure = None;
    let mut mismatches = 0;
    let mut checked_witnesses = 0;
    for &index in &indices {
        let (tile, filter) = key(reference, index);
        if last != Some((tile, filter)) {
            if reference.active_filters[filter] {
                if last_patch != Some(tile) {
                    patch = reference.patch(tile);
                    last_patch = Some(tile);
                }
                let weight = weights[filter].get_or_insert_with(|| reference.filter(filter));
                let mut sum = [[0.0; ALPHA]; ALPHA];
                for (u, v) in weight.iter().zip(&patch) {
                    for ((sr, ur), vr) in sum.iter_mut().zip(u).zip(v) {
                        for ((s, u), v) in sr.iter_mut().zip(ur).zip(vr) {
                            *s += u * v;
                        }
                    }
                }
                h = envelope(&AT, &sum);
            } else {
                h = [[0.0; OUT]; OUT];
            }
            last = Some((tile, filter));
        }
        let [_, y, x, _] = reference.coordinate(index);
        let (want, magnitude) = reference.direct(index);
        let r = kappa * h[y % OUT][x % OUT] + gamma64 * magnitude;
        let b_t = (1.0 + u_t) * r + ulp(dtype, want);
        let got = f64::from(output[index]);
        for &(_, exact, max_b) in witnesses.iter().filter(|(i, _, _)| *i == index) {
            assert_eq!(
                want, exact,
                "{case} witness {index}: incorrect CPU reference"
            );
            assert!(
                b_t <= max_b,
                "{case} witness {index}: allowance {b_t} > {max_b}"
            );
            checked_witnesses += 1;
        }
        if (got - want).abs() > b_t || !got.is_finite() {
            first_failure.get_or_insert((index, got, want, b_t));
        }
        mismatches += usize::from(got != round(dtype, want));
    }
    assert_eq!(
        checked_witnesses,
        witnesses.len(),
        "{case}: witness coverage"
    );
    if let Some((i, got, want, b_t)) = first_failure {
        // Report D8 even when the same run also crosses the mismatch-rate cap.
        eprintln!("{case} D8 element {i}: expected {want}, got {got}, allowance {b_t}");
    }
    let rate = assert_winograd_mismatch_rate(case, mismatches, indices.len());
    assert!(
        first_failure.is_none(),
        "{case}: D8 failure {first_failure:?}"
    );
    rate
}
