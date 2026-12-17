// SPDX-License-Identifier: Apache-2.0
#![cfg(compiled_model = "affine_pair::affine_pair_tiny")]

use safetensors::{Dtype, tensor::TensorView};
use scratchy_forward_compiler::tensor_forward::{HostTensor, TensorInputs, TypedTensorForward};
use scratchy_target_metal_models::affine_pair::affine_pair_tiny::{
    self, Weights, tensor_workloads,
};
use tensor_workloads::{r1, r2};

fn load_fixture() -> anyhow::Result<Weights> {
    let weight = [1f32, 0., 0., 2.].map(f32::to_le_bytes).concat();
    let bias = [6f32, 8.].map(f32::to_le_bytes).concat();
    let data = safetensors::serialize(
        [
            (
                "proj.weight",
                TensorView::new(Dtype::F32, vec![2, 2], &weight)?,
            ),
            ("proj.bias", TensorView::new(Dtype::F32, vec![2], &bias)?),
        ],
        None,
    )?;
    let path = tempfile::NamedTempFile::new()?;
    std::fs::write(path.path(), data)?;
    affine_pair_tiny::try_load_tensor(path.path())
}

#[test]
fn affine_forward_uses_the_checkpoint_bias() -> anyhow::Result<()> {
    let weights = load_fixture()?;
    let a = HostTensor::from_shape_values(&[1, 1, 1, 2], vec![1., 2.])?;
    let output = <Weights as TypedTensorForward<r1::Workload>>::tensor_forward(
        &weights,
        &r1::Inputs::bind((a,)),
    )?;
    assert_eq!(
        output.values(),
        &[7., 12.],
        "expected [7, 12]; swapped roles give [7, 18]"
    );
    Ok(())
}

#[test]
fn affine_forward_processes_both_rows() -> anyhow::Result<()> {
    let weights = load_fixture()?;
    let a = HostTensor::from_shape_values(&[1, 1, 2, 2], vec![1., 2., 3., 4.])?;
    let output = <Weights as TypedTensorForward<r2::Workload>>::tensor_forward(
        &weights,
        &r2::Inputs::bind((a,)),
    )?;
    assert_eq!(output.values(), &[7., 12., 9., 16.]);
    Ok(())
}

#[test]
fn affine_admission_refuses_an_undeclared_grid() {
    let refusal = tensor_workloads::admit(&[&[1, 1, 3, 2]])
        .unwrap_err()
        .to_string();
    for shape in ["[1, 1, 3, 2]", "[1, 1, 1, 2]", "[1, 1, 2, 2]"] {
        assert!(refusal.contains(shape), "missing {shape} in {refusal}");
    }
}
