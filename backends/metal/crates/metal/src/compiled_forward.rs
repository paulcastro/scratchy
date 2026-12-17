// SPDX-License-Identifier: Apache-2.0
//! Execution support for generated Metal tensor forwards.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use scratchy_forward_compiler::CanonicalParams;
use scratchy_tensors::lowering_dtype::ActDtype;
use scratchy_tensors::typed::{HostShape, HostTensor};
use scratchy_tensors::{DType, GpuTensor};

use crate::interpreter::metal::{
    BakedBuckets, MetalWorkerPool, PoolBuildError, RuntimeBindings, RuntimeFactory,
};
use crate::mtl4_dispatch::{Device, Dtype};
use crate::weights::GpuWeights;
use crate::{MetalAllocator, MetalHome};

fn activation<W: CanonicalParams>() -> (DType, Dtype) {
    match W::FACTS.act_dtype() {
        ActDtype::Bf16 => (DType::BF16, Dtype::Bf16),
        ActDtype::F16 => (DType::F16, Dtype::F16),
    }
}

/// Open a single checkpoint using the generated loader and build a pool over its baked tapes.
///
/// # Errors
/// Returns an error if the checkpoint, Metal device, or worker cannot be prepared.
pub fn try_load_tensor<W: CanonicalParams>(
    checkpoint: &Path,
    capacities: &[usize],
    load: impl FnOnce(&mut GpuWeights) -> Result<W>,
    make_pool: impl FnOnce(
        Arc<Device>,
        &W,
        Arc<MetalAllocator>,
        RuntimeFactory,
    ) -> Result<MetalWorkerPool<W>, PoolBuildError>,
) -> Result<(W, MetalWorkerPool<W>)> {
    let gpu = crate::detect_device().context("tensor forward requires a Metal device")?;
    let mut checkpoint =
        GpuWeights::from_single_file(checkpoint, MetalAllocator::new(gpu.device.clone()))?;
    let weights = load(&mut checkpoint)?;
    let (dtype, _) = activation::<W>();
    let host_tensors: Vec<GpuTensor<MetalHome>> = capacities
        .iter()
        .map(|&elements| {
            checkpoint.alloc_packed_with(&[elements], dtype, |bytes| {
                bytes.fill(0);
                Ok(())
            })
        })
        .collect::<Result<_>>()?;
    let runtime =
        RuntimeFactory::new(move |device, _| RuntimeBindings::tensor(device, host_tensors.clone()));
    // One worker owns these host slots. Checkout holds them until the GPU and readback finish.
    let pool = make_pool(
        Arc::new(gpu.device),
        &weights,
        Arc::new(checkpoint.allocator().clone()),
        runtime,
    )?;
    Ok((weights, pool))
}

/// Stage the admitted workload, execute its baked tape and widen its output to host floats.
///
/// # Errors
/// Returns an error if staging, execution, or readback fails.
pub fn play<W: CanonicalParams + BakedBuckets, S: HostShape>(
    pool: &MetalWorkerPool<W>,
    rows: u32,
    inputs: &[&[f32]],
) -> Result<HostTensor<S>> {
    use objc2_metal::MTLBuffer as _;

    let (_, dtype) = activation::<W>();
    let staged = inputs
        .iter()
        .map(|input| dtype.bytes(input))
        .collect::<Vec<_>>();
    pool.forward_tensor(rows, &staged, |output| {
        anyhow::ensure!(
            output.length() / dtype.size_bytes() >= S::ELEMENTS,
            "terminal slot is too small for declared output {:?}",
            S::EXTENTS,
        );
        HostTensor::from_shape_values(S::EXTENTS, dtype.decode(output, S::ELEMENTS))
    })?
}
