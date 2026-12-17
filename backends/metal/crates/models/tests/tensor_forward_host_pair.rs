// SPDX-License-Identifier: Apache-2.0
#![cfg(compiled_model = "host_pair::host_pair_tiny")]

use scratchy_forward_compiler::tensor_forward::{HostTensor, TensorInputs, TypedTensorForward};
use scratchy_target_metal_models::host_pair::host_pair_tiny::{
    self, Weights, tensor_workloads::r1,
};

#[test]
fn host_pair_stages_each_input_in_its_own_slot() -> anyhow::Result<()> {
    let path = tempfile::NamedTempFile::new()?;
    let empty = std::iter::empty::<(&str, safetensors::tensor::TensorView<'_>)>();
    std::fs::write(path.path(), safetensors::serialize(empty, None)?)?;
    let weights = host_pair_tiny::try_load_tensor(path.path())?;
    let a = HostTensor::from_shape_values(&[1, 1, 1, 2], vec![1., 2.])?;
    let b = HostTensor::from_shape_values(&[1, 1, 1, 2], vec![6., 8.])?;
    let output = <Weights as TypedTensorForward<r1::Workload>>::tensor_forward(
        &weights,
        &r1::Inputs::bind((a, b)),
    )?;
    assert_eq!(
        output.values(),
        &[8., 12.],
        "expected [8, 12]; swapped slots give [13, 18]"
    );
    Ok(())
}
