// SPDX-License-Identifier: Apache-2.0
//! A compiled forward with named host inputs and one output.

pub use scratchy_tensors::typed::{
    HostShape, HostTensor, S1, S2, S3, S4, S5, Slot, TensorWorkload, Workload,
};

/// Finds the baked workload whose input shapes match in parameter and axis order.
///
/// # Errors
///
/// Returns the requested and declared shapes if no workload matches.
pub fn admit_workload(workloads: &[&[&[usize]]], shapes: &[&[usize]]) -> anyhow::Result<usize> {
    workloads
        .iter()
        .position(|declared| *declared == shapes)
        .ok_or_else(|| {
            anyhow::anyhow!("undeclared tensor shapes {shapes:?}; declared {workloads:?}")
        })
}

/// Executes one compiled workload using its declared input and output types.
pub trait TypedTensorForward<W: TensorWorkload> {
    /// Runs the baked workload on the supplied inputs.
    ///
    /// # Errors
    ///
    /// Returns an error if staging, execution, or readback fails.
    fn tensor_forward(&self, inputs: &W::Inputs) -> anyhow::Result<W::Output>;
}

/// Binds preceding outputs to the named input fields of a workload.
///
/// Equal shapes do not make two input positions interchangeable:
///
/// ```compile_fail,E0308
/// use scratchy_forward_compiler::tensor_forward::{HostTensor, S2, Slot};
/// use scratchy_tensors::typed::typenum::{U2, U8};
///
/// struct Decoder;
/// type Context = HostTensor<S2<U2, U8>, Slot<Decoder, U2, 0>>;
/// type Features = HostTensor<S2<U2, U8>, Slot<Decoder, U2, 1>>;
///
/// fn stage_context(_: Context) {}
/// let features = Features::from_shape_values(&[2, 8], vec![0.; 16]).unwrap();
/// stage_context(features);
/// ```
///
/// An unbound result, by contrast, can be moved into a declared slot:
///
/// ```
/// use scratchy_forward_compiler::tensor_forward::{HostTensor, S1, Slot, TensorWorkload, Workload};
/// use scratchy_tensors::typed::typenum::{U1, U2};
///
/// struct Encoder;
/// struct Decoder;
/// type Encoding = Workload<Encoder, U1, (), HostTensor<S1<U2>>, ()>;
/// type DecoderInput = HostTensor<S1<U2>, Slot<Decoder, U1, 0>>;
///
/// let result = <Encoding as TensorWorkload>::Output::from_shape_values(&[2], vec![3., 5.])?;
/// let input: DecoderInput = result.into_slot();
/// assert_eq!(input.values(), &[3., 5.]);
/// # Ok::<(), anyhow::Error>(())
/// ```
pub trait TensorInputs {
    type Values;

    fn bind(values: Self::Values) -> Self;
}

#[cfg(test)]
mod tests {
    use super::*;
    use scratchy_tensors::typed::typenum::{U1, U2};

    #[test]
    fn binding_a_workload_result_preserves_its_allocation() {
        struct Encoder;
        struct Decoder;
        type Encoding = Workload<Encoder, U1, (), HostTensor<S1<U2>>, ()>;
        type Decoding = Workload<Decoder, U1, Inputs, HostTensor<S1<U2>>, ()>;

        struct Inputs {
            features: HostTensor<S1<U2>, Slot<Decoder, U1, 0>>,
        }

        impl TensorInputs for Inputs {
            type Values = <Encoding as TensorWorkload>::Output;

            fn bind(output: Self::Values) -> Self {
                Self {
                    features: output.into_slot(),
                }
            }
        }

        let output =
            <Encoding as TensorWorkload>::Output::from_shape_values(&[2], vec![3., 5.]).unwrap();
        let original = output.values().as_ptr();

        let inputs = <Decoding as TensorWorkload>::Inputs::bind(output);

        assert_eq!(inputs.features.values().as_ptr(), original);
        assert_eq!(inputs.features.values(), &[3., 5.]);
    }
}
