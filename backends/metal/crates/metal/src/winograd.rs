// Copyright © 2024 Apple Inc.
/*
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
//! F(6×6,3×3) correlation transforms, from MLX v0.32.4
//! `mlx/backend/metal/kernels/conv.metal:343–385`. Transposed as needed and
//! cropped to the non-padding dimensions; shared by the bake and CPU oracle.

/// Input transform Bᵀ.
pub const BT: [[f64; 8]; 8] = [
    [1.0, 0.0, -5.25, 0.0, 5.25, 0.0, -1.0, 0.0],
    [0.0, 1.0, 1.0, -4.25, -4.25, 1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0, 4.25, -4.25, -1.0, 1.0, 0.0],
    [0.0, 0.5, 0.25, -2.5, -1.25, 2.0, 1.0, 0.0],
    [0.0, -0.5, 0.25, 2.5, -1.25, -2.0, 1.0, 0.0],
    [0.0, 2.0, 4.0, -2.5, -5.0, 0.5, 1.0, 0.0],
    [0.0, -2.0, 4.0, 2.5, -5.0, -0.5, 1.0, 0.0],
    [0.0, -1.0, 0.0, 5.25, 0.0, -5.25, 0.0, 1.0],
];

/// Filter transform G.
pub const G: [[f64; 3]; 8] = [
    [1.0, 0.0, 0.0],
    [-2.0 / 9.0, -2.0 / 9.0, -2.0 / 9.0],
    [-2.0 / 9.0, 2.0 / 9.0, -2.0 / 9.0],
    [1.0 / 90.0, 1.0 / 45.0, 2.0 / 45.0],
    [1.0 / 90.0, -1.0 / 45.0, 2.0 / 45.0],
    [32.0 / 45.0, 16.0 / 45.0, 8.0 / 45.0],
    [32.0 / 45.0, -16.0 / 45.0, 8.0 / 45.0],
    [0.0, 0.0, 1.0],
];

/// Output transform Aᵀ.
pub const AT: [[f64; 8]; 6] = [
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 0.0],
    [0.0, 1.0, 1.0, 4.0, 4.0, 0.25, 0.25, 0.0],
    [0.0, 1.0, -1.0, 8.0, -8.0, 0.125, -0.125, 0.0],
    [0.0, 1.0, 1.0, 16.0, 16.0, 0.0625, 0.0625, 0.0],
    [0.0, 1.0, -1.0, 32.0, -32.0, 0.03125, -0.03125, 1.0],
];

#[cfg(test)]
mod tests {
    use super::{AT, BT, G};
    use std::array::from_fn;

    fn transform<const I: usize, const O: usize>(
        a: &[[f64; I]; O],
        data: &[[f64; I]; I],
    ) -> [[f64; O]; O] {
        from_fn(|y| {
            from_fn(|x| {
                data.iter()
                    .zip(&a[y])
                    .map(|(row, &ay)| ay * row.iter().zip(&a[x]).map(|(v, ax)| v * ax).sum::<f64>())
                    .sum()
            })
        })
    }

    #[test]
    fn winograd_transforms_give_spatial_correlation() {
        let mut seed = 710u32;
        let mut value = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(seed) / f64::from(u32::MAX) - 0.5
        };
        let d = from_fn(|_| from_fn(|_| value()));
        let g = from_fn(|_| from_fn(|_| value()));
        let u = transform(&G, &g);
        let v = transform(&BT, &d);
        let got = transform(&AT, &from_fn(|y| from_fn(|x| u[y][x] * v[y][x])));
        for (y, row) in got.iter().enumerate() {
            for (x, got) in row.iter().enumerate() {
                let want: f64 = g
                    .iter()
                    .enumerate()
                    .flat_map(|(i, row)| {
                        row.iter()
                            .enumerate()
                            .map(move |(j, w)| w * d[y + i][x + j])
                    })
                    .sum();
                assert!((got - want).abs() <= 1e-12, "({y}, {x}): {got} != {want}");
            }
        }
    }
}
