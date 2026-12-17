// SPDX-License-Identifier: Apache-2.0
//! Emit nominal host types and a checkpoint gate for a lowered tensor variant.

use std::collections::BTreeMap;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};

use crate::codegen::TensorFieldLoad;
use crate::target::{TensorTape, TensorVariant};
use crate::weight_bindings::{Families, MlpPacking, WeightAbi, from_tape};
use crate::weights_manifest::WeightsManifest;

pub(super) fn emit_per_variant(
    variant: &TensorVariant<'_>,
    manifest: &WeightsManifest,
    inputs: &[String],
) -> Result<TokenStream, String> {
    let fields = inputs
        .iter()
        .map(|name| syn::parse_str::<syn::Ident>(name).map_err(|e| format!("input `{name}`: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let contracts = variant
        .tapes
        .iter()
        .map(|tape| emit_contract(tape, &fields));
    let modules = variant
        .tapes
        .iter()
        .map(|tape| format_ident!("r{}", tape.rows));
    let fingerprint = emit_tensor_fingerprint(variant, manifest)?;
    Ok(quote! {
        pub mod tensor_workloads {
            pub struct Carrier;
            #(#contracts)*

            pub const WORKLOADS: &[&[&[usize]]] = &[#(#modules::INPUT_SHAPES),*];

            pub fn admit(shapes: &[&[usize]]) -> ::anyhow::Result<usize> {
                ::scratchy_forward_compiler::tensor_forward::admit_workload(WORKLOADS, shapes)
            }
        }

        #fingerprint
    })
}

fn host_shape(axes: &[usize]) -> TokenStream {
    let rank = format_ident!("S{}", axes.len());
    let dims = axes
        .iter()
        .map(|&n| crate::codegen::unsigned_tokens(n as u64));
    quote! { ::scratchy_forward_compiler::tensor_forward::#rank<#(#dims),*> }
}

fn emit_contract(tape: &TensorTape, fields: &[syn::Ident]) -> TokenStream {
    let module = format_ident!("r{}", tape.rows);
    let rows = crate::codegen::unsigned_tokens(u64::from(tape.rows));
    let shapes: Vec<_> = tape.inputs.iter().map(|axes| host_shape(axes)).collect();
    let input_shapes = (0..fields.len())
        .map(|i| format_ident!("InputShape{i}"))
        .collect::<Vec<_>>();
    let slots = 0..fields.len();
    let output = host_shape(&tape.output);
    quote! {
        pub mod #module {
            use ::scratchy_forward_compiler::tensor_forward::{HostShape, HostTensor, Slot, TensorInputs};

            pub type Rows = #rows;
            #(pub type #input_shapes = #shapes;)*
            pub struct Inputs {
                #(pub #fields: HostTensor<#input_shapes, Slot<super::Carrier, Rows, #slots>>),*
            }
            impl TensorInputs for Inputs {
                type Values = (#(HostTensor<#input_shapes>,)*);

                fn bind(values: Self::Values) -> Self {
                    let (#(#fields,)*) = values;
                    Self { #(#fields: #fields.into_slot()),* }
                }
            }
            pub type Output = HostTensor<#output>;
            pub type Workload = ::scratchy_forward_compiler::tensor_forward::Workload<
                super::Carrier, Rows, Inputs, Output, Rows
            >;
            pub const INPUT_SHAPES: &[&[usize]] = &[#(<#input_shapes as HostShape>::EXTENTS),*];
        }
    }
}

fn emit_tensor_fingerprint(
    variant: &TensorVariant<'_>,
    manifest: &WeightsManifest,
) -> Result<TokenStream, String> {
    if !(manifest.packed_splits.is_empty()
        && manifest.packed_concats.is_empty()
        && manifest.pad_to_mult8.is_empty())
    {
        return Err(
            "UnsupportedTensorCheckpointLayout: split, concatenated or padded weights".into(),
        );
    }
    let mut tensors = BTreeMap::new();
    let program = &variant.program;
    for tape in &variant.tapes {
        let families = Families::of(&tape.lowered, program);
        let weights = from_tape(
            &tape.lowered,
            program,
            &families,
            WeightAbi {
                mlp: MlpPacking::Split,
            },
        )?;
        let mut model = variant.model.clone();
        model.bounds.clone_from(&tape.bounds);
        for accessor in &weights.accessors {
            let load = TensorFieldLoad::new(accessor, program, &tape.fuf, &model, manifest)?;
            for (name, shape) in load.checkpoint_shapes()? {
                if let Some(old) = tensors.insert(name.clone(), shape.clone())
                    && old != shape
                {
                    return Err(format!(
                        "checkpoint tensor `{name}` changes shape across workloads"
                    ));
                }
            }
        }
    }
    let rows = tensors
        .iter()
        .map(|(name, shape)| quote! { (#name, &[#(#shape),*]) });
    Ok(quote! {
        pub const CHECKPOINT_TENSORS: &[(&str, &[usize])] = &[#(#rows),*];

        pub fn fingerprint_matches(mut shape_of: impl FnMut(&str) -> Option<Vec<usize>>) -> bool {
            CHECKPOINT_TENSORS
                .iter()
                .all(|(name, shape)| shape_of(name).as_deref() == Some(*shape))
        }
    })
}
