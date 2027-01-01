// SPDX-License-Identifier: Apache-2.0
//! Shared by Conv3D integration tests and the opt-in timing probe.

use std::ptr::NonNull;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::backend;
use backend::aot::{BakedPipeline, baked_pipeline};
use backend::mtl4_dispatch::{Buffer, Device, Dtype, Pipeline, build_arg_table, wait_drained};
use backend::residency::MetalResidencySet;
use backend::specialized_pipeline_cache::ConstantValue;
use backend::winograd::{AT, BT};
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{
    MTL4CommandBuffer, MTL4CommandEncoder, MTL4CommandQueue, MTL4CommitFeedback, MTL4CommitOptions,
    MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLBuffer, MTLComputePipelineState,
    MTLDevice, MTLSize, MTLStages,
};

#[path = "oracle.rs"]
mod oracle;
pub(super) use oracle::{Oracle, assert_winograd_matches};

pub(super) const ALPHA: usize = BT.len();
pub(super) const OUT: usize = AT.len();

#[derive(Clone, Copy)]
pub(super) struct Dims(pub(super) [usize; 8]);

impl Dims {
    pub(super) fn tiles(self) -> usize {
        let [_, h, w, ..] = self.0;
        h.div_ceil(OUT) * w.div_ceil(OUT)
    }

    pub(super) fn scratch(self) -> [usize; 3] {
        let [f, _, _, c, n, kt, ..] = self.0;
        let t = self.tiles();
        [n * kt * c, t * (f + kt - 1) * c, f * t * n].map(|s| ALPHA * ALPHA * s)
    }

    pub(super) fn constants(self, tile: Option<[i32; 5]>) -> Vec<ConstantValue> {
        (0u16..8)
            .zip(self.0)
            .map(|(slot, v)| ConstantValue::uint(slot, u32::try_from(v).expect("baked dimension")))
            .chain(
                (8u16..=12)
                    .zip(tile.into_iter().flatten())
                    .map(|(slot, v)| ConstantValue::int(slot, v)),
            )
            .collect()
    }
}

pub(super) const fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

pub(super) struct Dispatch<'a> {
    pub(super) pso: &'a Pipeline,
    pub(super) buffers: Vec<&'a Buffer>,
    pub(super) grid: MTLSize,
    pub(super) threads: MTLSize,
    pub(super) barrier_before: bool,
}

impl<'a> Dispatch<'a> {
    fn linear(
        pso: &'a Pipeline,
        buffers: Vec<&'a Buffer>,
        count: usize,
        threads: usize,
        barrier_before: bool,
    ) -> Self {
        Self {
            pso,
            buffers,
            grid: size(count.div_ceil(threads)),
            threads: size(threads),
            barrier_before,
        }
    }
}

pub(super) struct WinogradPipelines {
    stages: [BakedPipeline; 4],
    tile: [usize; 5],
    gemm_threads: usize,
    dims: Dims,
}

pub(super) struct Bindings<'a> {
    pub(super) out: &'a Buffer,
    pub(super) x: &'a Buffer,
    pub(super) w: &'a Buffer,
    pub(super) past: Option<&'a Buffer>,
    pub(super) scratch: &'a [Buffer; 3],
}

impl WinogradPipelines {
    pub(super) fn bake(device: &Device, dims: Dims, dtype: Dtype, tile: Option<[i32; 5]>) -> Self {
        let tile = tile.expect("Winograd GEMM tile");
        let stages = ["weight", "input", "gemm", "output"].map(|stage| {
            let (symbol, tile) = if stage == "gemm" {
                ("conv3d_winograd_gemm".to_owned(), Some(tile))
            } else {
                (format!("conv3d_winograd_{stage}_{}", dtype.tag()), None)
            };
            baked_pipeline(device, "conv3d", &symbol, dims.constants(tile))
                .unwrap_or_else(|e| panic!("{symbol}: {e}"))
        });
        // The GEMM's launch width comes from the baked pipeline, never a host-side
        // restatement: the shader declares max_total_threads_per_threadgroup.
        let gemm_threads = stages[2].maxTotalThreadsPerThreadgroup();
        assert!(gemm_threads > 0);
        Self {
            stages,
            tile: tile.map(|v| usize::try_from(v).expect("positive tile")),
            gemm_threads,
            dims,
        }
    }

    /// The GEMM's launch width as its baked pipeline declares it.
    pub(super) fn gemm_threads(&self) -> usize {
        self.gemm_threads
    }

    pub(super) fn dispatches<'a>(&'a self, b: Bindings<'a>) -> [Dispatch<'a>; 4] {
        const TRANSFORM_THREADS: usize = 64;
        let [weight, input, gemm, output] = &self.stages;
        let [u, v, m] = b.scratch;
        let [f, _, _, c, n, kt, ..] = self.dims.0;
        let t = self.dims.tiles();
        let [bm, bn, ..] = self.tile;
        let mut input_buffers = vec![v, b.x];
        input_buffers.extend(b.past); // KT=1 specializes out the past binding.
        [
            Dispatch::linear(weight, vec![u, b.w], n * kt * c, TRANSFORM_THREADS, false),
            Dispatch::linear(
                input,
                input_buffers,
                t * (f + kt - 1) * c,
                TRANSFORM_THREADS,
                false,
            ),
            Dispatch {
                pso: gemm,
                buffers: vec![m, v, u],
                grid: MTLSize {
                    width: t.div_ceil(bm),
                    height: n.div_ceil(bn),
                    depth: ALPHA * ALPHA * f,
                },
                threads: size(self.gemm_threads),
                barrier_before: true,
            },
            Dispatch::linear(output, vec![b.out, m], f * t * n, TRANSFORM_THREADS, true),
        ]
    }
}

pub(super) struct PastStore {
    pso: BakedPipeline,
    frame_elements: usize,
}

impl PastStore {
    pub(super) fn bake(device: &Device, dims: Dims, dtype: Dtype) -> Self {
        let [_, h, w, c, ..] = dims.0;
        let constants = dims
            .constants(None)
            .into_iter()
            .enumerate()
            .filter_map(|(slot, v)| matches!(slot, 0..=3 | 5).then_some(v))
            .collect();
        let pso = baked_pipeline(
            device,
            "conv3d",
            &format!("conv3d_store_past_{}", dtype.tag()),
            constants,
        )
        .expect("bake cache store");
        Self {
            pso,
            frame_elements: h * w * c,
        }
    }

    pub(super) fn dispatch<'a>(&'a self, past: &'a Buffer, x: &'a Buffer) -> Dispatch<'a> {
        Dispatch::linear(&self.pso, vec![past, x], self.frame_elements, 256, true)
    }
}

// Mtl4DispatchBatch does not expose the feedback error. Keep the same dispatch→dispatch
// device barriers, and use a commit callback as well as the event wait.
pub(super) fn submit(device: &Device, case: &str, dispatches: &[Dispatch<'_>]) -> f64 {
    let queue = device.newMTL4CommandQueue().expect("MTL4 queue");
    let residency = MetalResidencySet::new(device);
    let _pins: Vec<_> = dispatches
        .iter()
        .flat_map(|stage| stage.buffers.iter())
        .map(|&buffer| residency.pin(buffer.clone()))
        .collect();
    residency.commit();
    let tables: Vec<_> = dispatches
        .iter()
        .map(|d| {
            let bound: Vec<_> = d.buffers.iter().map(|b| b.gpuAddress()).zip(0..).collect();
            build_arg_table(device, &bound, bound[0].0)
        })
        .collect();
    let allocator = device.newCommandAllocator().expect("MTL4 allocator");
    let event = device.newSharedEvent().expect("MTL4 drain event");
    let cb = device.newCommandBuffer().expect("MTL4 command buffer");
    cb.beginCommandBufferWithAllocator(&allocator);
    // SAFETY: the buffer is recording, and the residency set and pins outlive the drain.
    unsafe {
        residency
            .attach_to_mtl4_command_buffer(Retained::as_ptr(&cb).cast::<AnyObject>().cast_mut())
    };
    let enc = cb.computeCommandEncoder().expect("MTL4 encoder");
    for (d, table) in dispatches.iter().zip(&tables) {
        if d.barrier_before {
            enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(
                MTLStages::Dispatch,
                MTLStages::Dispatch,
                MTL4VisibilityOptions::Device,
            );
        }
        let requested = d.threads.width * d.threads.height * d.threads.depth;
        assert!(
            requested <= d.pso.maxTotalThreadsPerThreadgroup(),
            "{case}: threadgroup cap",
        );
        enc.setComputePipelineState(d.pso);
        enc.setArgumentTable(Some(table));
        enc.dispatchThreadgroups_threadsPerThreadgroup(d.grid, d.threads);
    }
    enc.endEncoding();
    cb.endCommandBuffer();

    let options = MTL4CommitOptions::new();
    let (done, completed) = mpsc::channel();
    let handler = RcBlock::new(
        move |feedback: NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
            // SAFETY: Metal passes a live nonnull feedback object for the duration of the callback.
            let error = unsafe { feedback.as_ref() }
                .error()
                .map(|error| error.to_string());
            if done.send(error).is_err() {
                eprintln!("conv3d stopped waiting before commit feedback arrived");
            }
        },
    );
    // SAFETY: Metal retains the handler; the array below names one ended command buffer.
    unsafe { options.addFeedbackHandler(RcBlock::as_ptr(&handler) as _) };
    let cb_ref: &ProtocolObject<dyn MTL4CommandBuffer> = &cb;
    let mut commands = [NonNull::from(cb_ref)];
    let start = Instant::now();
    unsafe { queue.commit_count_options(NonNull::from(&mut commands[0]), 1, &options) };
    queue.signalEvent_value(ProtocolObject::from_ref(&*event), 1);
    wait_drained(&event, 1);
    let us = start.elapsed().as_secs_f64() * 1e6;
    let error = completed
        .recv_timeout(Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("{case}: missing completion feedback: {e}"));
    assert!(error.is_none(), "{case}: command buffer failed: {error:?}");
    println!("FEEDBACK {case} = nil");
    us
}
