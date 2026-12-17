// SPDX-License-Identifier: Apache-2.0
//! Emit the generated loader and per-workload Metal player beside the shared tensor contract.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use scratchy_forward_compiler_macro::codegen;
use scratchy_forward_compiler_macro::target::{TargetEmitter, TensorCx, TensorVariant};
use scratchy_forward_compiler_macro::weight_bindings::{
    Families, MlpPacking, WeightAbi, from_tape,
};

use crate::model::tensor_bake::TensorBuckets;

pub(crate) fn emit(cx: &TensorCx<'_>, emitter: &dyn TargetEmitter) -> TokenStream {
    cx.variants
        .iter()
        .map(|variant| {
            emit_variant(variant, cx.inputs, emitter).unwrap_or_else(|why| {
                let message = format!("{}: Metal tensor forward: {why}", variant.model.source_stem);
                quote! { compile_error!(#message); }
            })
        })
        .collect()
}

fn emit_variant(
    variant: &TensorVariant<'_>,
    inputs: &[String],
    emitter: &dyn TargetEmitter,
) -> Result<TokenStream, String> {
    let first = &variant.tapes[0];
    let program = &variant.program;
    let families = Families::of(&first.lowered, program);
    let abi = WeightAbi {
        mlp: MlpPacking::Split,
    };
    let bindings = from_tape(&first.lowered, program, &families, abi)?;
    let (dims, facts, weights) =
        codegen::emit_tensor_weights(variant, &bindings.accessors, emitter);
    let baked = TensorBuckets::bake(variant, &facts)?;
    let buckets = baked.items();
    let handles = baked.sources.resolver(&|base| {
        dims.handle(base).map(|handle| {
            let marker = &handle.weights;
            (handle.ty.clone(), quote!(__weights::#marker))
        })
    });
    let slots = baked.commands.slots();
    let unindexed = bindings
        .accessors
        .iter()
        .filter(|a| a.source_weights.iter().all(|(_, index)| index.is_none()))
        .map(|a| a.name.to_string())
        .collect();
    let binder = baked.sources.binder(
        &handles.typed,
        &dims,
        baked.commands.bound(),
        slots.blocks(),
        &crate::canonical::Lent::Lends(&[]),
        &unindexed,
    )?;
    let commands = baked
        .commands
        .into_tokens(&slots, &handles.typed, &handles.named, &dims.weight_markers)
        .map_err(|e| e.to_string())?;
    let handles = handles.tokens;

    let capacities = (0..inputs.len()).map(|i| {
        variant
            .tapes
            .iter()
            .map(|tape| tape.inputs[i].iter().product::<usize>())
            .max()
            .unwrap_or_default()
    });
    let fields = inputs
        .iter()
        .map(|name| format_ident!("{name}"))
        .collect::<Vec<_>>();
    let players = variant.tapes.iter().map(|tape| {
        let rows = tape.rows;
        let workload = format_ident!("r{rows}");
        quote! {
            impl ::scratchy_forward_compiler::tensor_forward::TypedTensorForward<
                tensor_workloads::#workload::Workload
            > for Weights {
                fn tensor_forward(
                    &self,
                    inputs: &tensor_workloads::#workload::Inputs,
                ) -> ::anyhow::Result<tensor_workloads::#workload::Output> {
                    let pool = self.metal_pool.get().ok_or_else(||
                        ::anyhow::anyhow!("tensor weights must be opened with try_load_tensor"))?;
                    __tensor::play(pool, #rows, &[#(inputs.#fields.values()),*])
                }
            }
        }
    });
    Ok(quote! {
        use ::scratchy_target_metal::{
            compiled_forward as __tensor,
            interpreter::metal as __metal,
            tape::{lowered as __tl, typed as __typed},
        };
        #weights
        #handles
        #binder
        #commands
        #buckets

        /// Load a single checkpoint and prepare this carrier's baked Metal pool.
        pub fn try_load_tensor(path: &::std::path::Path) -> ::anyhow::Result<Weights> {
            let (weights, pool) = __tensor::try_load_tensor(path, &[#(#capacities),*],
                |gw| {
                    ::anyhow::ensure!(
                        fingerprint_matches(|name| gw.tensor_shape_any(name)),
                        "checkpoint does not match the tensor carrier's declared weights: {:?}",
                        CHECKPOINT_TENSORS,
                    );
                    load(gw, (), 0, 0)
                },
                |device, weights, allocator, runtime| __metal::MetalWorkerPool::for_buckets(
                    device,
                    weights,
                    &::core::default::Default::default(),
                    allocator,
                    &TENSOR_RUNGS,
                    runtime,
                    1,
                    None,
                    0,
                    __tl::KvAddressing::Direct,
                    None,
                    __metal::ArenaShare::Own,
                    __metal::TerminalReads::Host,
                ),
            )?;
            weights.metal_pool.set(pool).map_err(|_|
                ::anyhow::anyhow!("tensor pool already initialized"))?;
            Ok(weights)
        }

        #(#players)*
    })
}
