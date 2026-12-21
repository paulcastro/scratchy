// SPDX-License-Identifier: Apache-2.0
//! Grouped `gather_rows` (`out[(g·S + s)·D + c] = x[(g·R + index[s])·D + c]`, #1769 §4)
//! against a host gather on raw 16-bit patterns: a copy, so the output bits must equal the
//! input bits. Baked from `embedding_gather.metal` with the grouped row counts at slots
//! 2-3; the flat vision path leaves them unset (`vision_layernorm_test.rs`). Shapes cover
//! the Wan VAE's uses (§3.4): a permutation (`S = R`), the nearest-2× spatial upsample of
//! `tables.py`'s `up2x_index_a` (`S = 4R`), the frame doubling of `frames2x_index_a` (an
//! `S = R` interleave regroup), and an odd `G·S·D` whose guard row past the output must
//! stay zero bits. GPU test — run with `--test-threads=1 --nocapture` (standing rule).

mod common;

use common::{
    Device, Dtype, dispatch_threadgroups, read_slice, shared_bytes, shared_slice, shared_zeroed,
};
use objc2_metal::MTLSize;
use scratchy_target_metal::aot::baked_pipeline;
use scratchy_target_metal::detect_device;
use scratchy_target_metal::specialized_pipeline_cache::ConstantValue;

// Four shapes × two dtypes, plus the per-group negative control.
const CASES: usize = 9;
const THREADS: usize = 256;

/// One shape: `groups` blocks of `rows_in` rows of `width`, gathered through one
/// `rows_out`-entry index table applied per group.
struct Case {
    name: &'static str,
    groups: usize,
    rows_in: usize,
    rows_out: usize,
    width: usize,
    index: Vec<u32>,
}

impl Case {
    fn elements_out(&self) -> usize {
        self.groups * self.rows_out * self.width
    }

    /// The host gather: one table applied per group.
    fn gather(&self, x: &[u16]) -> Vec<u16> {
        let (r, s, d) = (self.rows_in, self.rows_out, self.width);
        let mut out = vec![0u16; self.elements_out()];
        for g in 0..self.groups {
            for (si, &src) in self.index.iter().enumerate() {
                out[(g * s + si) * d..][..d].copy_from_slice(&x[(g * r + src as usize) * d..][..d]);
            }
        }
        out
    }

    /// The wrong reference of the negative control: the same table applied once, globally,
    /// as if `x` were the flat table `embedding_gather` reads. A kernel that ignored the
    /// group offset `g·R` would match this and not [`Case::gather`].
    fn gather_flat(&self, x: &[u16]) -> Vec<u16> {
        let (s, d) = (self.rows_out, self.width);
        let mut out = vec![0u16; self.elements_out()];
        for g in 0..self.groups {
            for (si, &src) in self.index.iter().enumerate() {
                out[(g * s + si) * d..][..d].copy_from_slice(&x[src as usize * d..][..d]);
            }
        }
        out
    }
}

/// Distinct 16-bit patterns per element, so a wrong row, a swapped half or a missed group
/// offset shows in one element.
fn pattern(n: usize, seed: u16) -> Vec<u16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(25_173).wrapping_add(13_849);
            s
        })
        .collect()
}

fn bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `tables.py`'s `up2x_index_a`: the nearest-2× raster upsample of one `h × w` frame.
fn up2x_index(h: usize, w: usize) -> Vec<u32> {
    (0..2 * h)
        .flat_map(|y| (0..2 * w).map(move |x| ((y / 2) * w + x / 2) as u32))
        .collect()
}

/// `tables.py`'s `frames2x_index_a`: the doubled frame's `(phase, row)` rows read the
/// interleaved `(row, phase)` rows a `C → 2C` time conv left.
fn frames2x_index(rows: usize) -> Vec<u32> {
    (0..2)
        .flat_map(|phase| (0..rows).map(move |r| (2 * r + phase) as u32))
        .collect()
}

const fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

/// One case on one dtype: dispatch and read the output back with its guard row.
fn run(device: &Device, dtype: Dtype, case: &Case, x: &[u16]) -> Option<Vec<u16>> {
    let (r, s, d) = (case.rows_in, case.rows_out, case.width);
    let uint =
        |slot: u16, dim: usize| ConstantValue::uint(slot, u32::try_from(dim).expect("fixture dim"));
    // `embedding_gather.metal`'s slots: n = G·S·D, width, rows_in, rows_out.
    let constants = vec![
        uint(0, case.elements_out()),
        uint(1, d),
        uint(2, r),
        uint(3, s),
    ];
    let pipeline = baked_pipeline(
        device,
        "embedding_gather",
        &format!("embedding_gather_rows_{}", dtype.tag()),
        constants,
    )
    .expect("embedding_gather pipeline");
    let x_buf = shared_bytes(device, &bytes(x));
    let index_buf = shared_slice(device, &case.index);
    // One guard row past the output: the kernel must leave it alone.
    let out = shared_zeroed(device, (case.elements_out() + d) * 2);
    if !dispatch_threadgroups(
        device,
        &pipeline,
        &[&out, &x_buf, &index_buf],
        size(case.elements_out().div_ceil(THREADS)),
        size(THREADS),
    ) {
        return None;
    }
    Some(read_slice::<u16>(&out, case.elements_out() + d))
}

#[test]
fn gather_rows_copies_each_group() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let device = &dev.device;
    let cases = [
        // A permutation of one group's rows, applied per group.
        Case {
            name: "permutation",
            groups: 3,
            rows_in: 7,
            rows_out: 7,
            width: 5,
            index: vec![3, 0, 6, 1, 5, 2, 4],
        },
        // The nearest-2× spatial upsample of a 3×5 frame: 15 rows in, 60 out.
        Case {
            name: "up2x",
            groups: 2,
            rows_in: 15,
            rows_out: 60,
            width: 4,
            index: up2x_index(3, 5),
        },
        // Frame doubling of six rows: the (phase, row) regroup of twelve interleaved rows.
        Case {
            name: "frames2x",
            groups: 2,
            rows_in: 12,
            rows_out: 12,
            width: 3,
            index: frames2x_index(6),
        },
        // An odd G·S·D = 63: every case overlaunches its threadgroups (n < 256 threads),
        // and the guard row past the output must stay zero bits.
        Case {
            name: "odd_guard",
            groups: 3,
            rows_in: 5,
            rows_out: 7,
            width: 3,
            index: vec![1, 4, 2, 0, 3, 2, 4],
        },
    ];
    let mut passed = 0;
    for dtype in [Dtype::Bf16, Dtype::F16] {
        for case in &cases {
            let name = case.name;
            let x = pattern(case.groups * case.rows_in * case.width, 7_919);
            let Some(got) = run(device, dtype, case, &x) else {
                return;
            };
            let n = case.elements_out();
            assert_eq!(
                got[n..].to_vec(),
                vec![0u16; case.width],
                "{}/{name}: guard row stays zero",
                dtype.tag()
            );
            assert_eq!(got[..n].to_vec(), case.gather(&x), "{}/{name}", dtype.tag());
            println!("\nGPU-PASS embedding_gather/{}/{}", case.name, dtype.tag());
            passed += 1;
        }
    }
    assert_eq!(passed + 1, CASES);
}

/// The negative control: the kernel's gather must differ from the same table applied
/// globally, or the group offset is not exercised.
#[test]
fn gather_rows_per_group_not_global() {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let device = &dev.device;
    let case = Case {
        name: "permutation",
        groups: 3,
        rows_in: 7,
        rows_out: 7,
        width: 5,
        index: vec![3, 0, 6, 1, 5, 2, 4],
    };
    let x = pattern(case.groups * case.rows_in * case.width, 7_919);
    let Some(got) = run(device, Dtype::Bf16, &case, &x) else {
        return;
    };
    assert_eq!(
        got[..case.elements_out()].to_vec(),
        case.gather(&x),
        "the kernel gathers per group"
    );
    assert_ne!(
        got[..case.elements_out()].to_vec(),
        case.gather_flat(&x),
        "the table must not be applied globally"
    );
    println!("\nGPU-PASS embedding_gather/per_group_not_global");
}
