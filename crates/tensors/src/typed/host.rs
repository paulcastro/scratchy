// SPDX-License-Identifier: Apache-2.0
//! Exact host tensors at the boundary of a compiled workload.

use super::{Dim, FitsIn, S1, S2, S3, typenum};
use std::marker::PhantomData;
use typenum::Unsigned;

mod sealed {
    pub trait Shape {}
}

/// A rank-four host shape, in axis order.
pub struct S4<A, B, C, D>(PhantomData<fn() -> (A, B)>, PhantomData<fn() -> (C, D)>);

/// A rank-five host shape, in axis order.
pub struct S5<A, B, C, D, E>(
    PhantomData<fn() -> (A, B)>,
    PhantomData<fn() -> (C, D)>,
    PhantomData<fn() -> E>,
);

/// The fixed layout of a dense, row-major host tensor.
pub trait HostShape: sealed::Shape {
    const EXTENTS: &'static [usize];
    const ELEMENTS: usize;
}

// Device tensor extents are u32. Prove each axis fits before extracting its value.
type MaxAxis = typenum::Sub1<typenum::U4294967296>;

const fn element_count(extents: &[usize]) -> usize {
    let mut elements = 1usize;
    let mut i = 0;
    while i < extents.len() {
        assert!(extents[i] != 0, "host tensor axes must be positive");
        elements = match elements.checked_mul(extents[i]) {
            Some(n) => n,
            None => panic!("host tensor element count overflows usize"),
        };
        i += 1;
    }
    assert!(
        elements <= isize::MAX as usize / size_of::<f32>(),
        "host tensor exceeds the maximum allocation size"
    );
    elements
}

macro_rules! exact_shape {
    ($shape:ident<$($axis:ident),+>) => {
        impl<$($axis: FitsIn<MaxAxis>),+> sealed::Shape for $shape<$($axis),+> {}

        impl<$($axis: FitsIn<MaxAxis>),+> HostShape for $shape<$($axis),+> {
            const EXTENTS: &'static [usize] = &[$(<<$axis as Dim>::Num as Unsigned>::USIZE),+];
            const ELEMENTS: usize = element_count(Self::EXTENTS);
        }
    };
}

exact_shape!(S1<A>);
exact_shape!(S2<A, B>);
exact_shape!(S3<A, B, C>);
exact_shape!(S4<A, B, C, D>);
exact_shape!(S5<A, B, C, D, E>);

/// An input position in a particular carrier and workload.
pub struct Slot<Owner, Rank, const INDEX: usize>(PhantomData<fn() -> (Owner, Rank)>);

/// Owned f32 values with a fixed shape and, for an input, a fixed slot.
pub struct HostTensor<S: HostShape, Role = ()> {
    values: Vec<f32>,
    tag: PhantomData<fn() -> (S, Role)>,
}

impl<S: HostShape, Role> HostTensor<S, Role> {
    /// Takes ownership without copying the values.
    ///
    /// # Errors
    ///
    /// Returns an error unless the rank, each axis, and the length match `S`.
    pub fn from_shape_values(shape: &[usize], values: Vec<f32>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            shape == S::EXTENTS,
            "host tensor expects shape {:?}, got {shape:?}",
            S::EXTENTS
        );
        anyhow::ensure!(
            values.len() == S::ELEMENTS,
            "host tensor expects {} values, got {}",
            S::ELEMENTS,
            values.len()
        );
        Ok(Self {
            values,
            tag: PhantomData,
        })
    }

    /// Borrows the admitted values in row-major order.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

impl<S: HostShape> HostTensor<S> {
    /// Binds a result to an input position without copying or changing its shape.
    pub fn into_slot<C, R, const INDEX: usize>(self) -> HostTensor<S, Slot<C, R, INDEX>> {
        HostTensor {
            values: self.values,
            tag: PhantomData,
        }
    }
}

/// The types fixed together when a tensor workload is compiled.
pub trait TensorWorkload {
    type Carrier;
    type Rows: Dim;
    type Inputs;
    type Output;
    type Artifact;
}

/// A type-level witness for a carrier, its row binding, and the resulting contract.
pub struct Workload<C, R, I, O, A> {
    binding: PhantomData<fn() -> (C, R)>,
    signature: PhantomData<fn(I) -> O>,
    artifact: PhantomData<fn() -> A>,
}

impl<C, R: Dim, I, O, A> TensorWorkload for Workload<C, R, I, O, A> {
    type Carrier = C;
    type Rows = R;
    type Inputs = I;
    type Output = O;
    type Artifact = A;
}

#[cfg(test)]
mod tests {
    use super::*;
    use typenum::{U2, U8};

    type Matrix = HostTensor<S2<U2, U8>>;

    #[test]
    fn admits_values_at_the_declared_shape() {
        let values = vec![0.; 16];
        let tensor = Matrix::from_shape_values(&[2, 8], values).unwrap();

        assert_eq!(tensor.values(), &[0.; 16]);
    }

    #[test]
    fn refuses_mismatched_axes_and_rank_even_at_the_expected_length() {
        for shape in [&[2, 9][..], &[3, 8], &[2], &[8, 2]] {
            assert!(Matrix::from_shape_values(shape, vec![0.; 16]).is_err());
        }
    }

    #[test]
    fn refuses_short_values_even_at_the_declared_shape() {
        assert!(Matrix::from_shape_values(&[2, 8], vec![0.; 15]).is_err());
    }
}
