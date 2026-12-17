// SPDX-License-Identifier: Apache-2.0
//! Resolve tensor contracts and lower exactly one point for each contract.

mod contract;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};

use crate::classified::{Program, Stmt};
use crate::config::ModelParams;
use crate::dim::Dim;
use crate::shape::Inferred;
use crate::target::{TargetEmitter, TensorCx, TensorTape, TensorVariant};
use crate::tensor_config::{Binding, concrete_shape};

pub(crate) struct Variants<'a> {
    pub arch: &'a str,
    pub models: &'a [ModelParams],
    pub inputs: &'a [String],
    pub input_rows: &'a [[Dim; 2]],
    pub fallback_rows: &'a [u64],
    pub program: &'a Program,
    pub inferred: &'a Inferred,
    pub manifest: &'a crate::weights_manifest::WeightsManifest,
}

struct Candidate<'a>(&'a ModelParams);

impl crate::HasSolvedSig for Candidate<'_> {
    fn dedup_signature(&self) -> String {
        let m = self.0;
        format!(
            "{:?}|{:?}|{:?}|{:?}|{}",
            m.bounds,
            m.scalars,
            m.layer_sets,
            m.arch,
            crate::dedup_quant_sig(m.quantization.as_ref())
        )
    }

    fn source_stem(&self) -> &str {
        &self.0.source_stem
    }

    fn model_name(&self) -> &str {
        &self.0.name
    }
}

pub(crate) fn compile(
    variants: Variants<'_>,
    emitter: &dyn TargetEmitter,
) -> Result<TokenStream, crate::CarrierError> {
    let candidates: Vec<_> = variants.models.iter().map(Candidate).collect();
    let canonicals = crate::compute_canonical_variants(&candidates);
    let mut lowered = Vec::new();
    let mut ops = BTreeSet::new();
    let mut modules = Vec::new();
    for (i, &Candidate(model)) in candidates.iter().enumerate() {
        let name = format_ident!("{}", model.name);
        let canonical = &canonicals[&i];
        if *canonical != name {
            modules.push(quote! { pub mod #name { pub use super::#canonical::*; } });
            continue;
        }
        let error = |why: String| crate::CarrierError::Config {
            stem: model.source_stem.clone(),
            source: syn::Error::new(Span::call_site(), why),
        };
        let mut program = variants.program.clone();
        program.weight_leaf_renames = model.arch.weight_leaf_renames.clone();
        crate::shape::erase_identity_regroupings(&mut program, variants.inferred, &model.bounds);
        let points: Vec<(u32, Option<&Binding>)> = match &model.arch.tensor_workloads {
            Some(workloads) => workloads.0.iter().map(|(&n, b)| (n, Some(b))).collect(),
            None => {
                let first = variants
                    .input_rows
                    .first()
                    .ok_or_else(|| error("no host inputs".into()))?;
                let rows = crate::shape::eval_closed_dim(&first[0], &model.bounds);
                let rows = rows.as_slice();
                let rows = if rows.is_empty() {
                    variants.fallback_rows
                } else {
                    rows
                };
                rows.iter()
                    .copied()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .map(|n| {
                        u32::try_from(n)
                            .ok()
                            .filter(|&n| n != 0)
                            .map(|n| (n, None))
                            .ok_or_else(|| {
                                error("tensor workload rows must fit in nonzero u32".into())
                            })
                    })
                    .collect::<Result<_, _>>()?
            }
        };
        let tapes = points
            .into_iter()
            .map(|point| lower_workload(&variants, model, &program, point).map_err(error))
            .collect::<Result<Vec<_>, _>>()?;
        for tape in &tapes {
            let graph = scratchy_subtile::subtile_ir::lower_region(
                &tape.lowered.input,
                std::num::NonZeroU32::MAX,
            );
            ops.extend(graph.nodes.iter().map(|node| node.op.name()));
        }
        let variant = TensorVariant {
            model,
            program,
            tapes,
            inferred: variants.inferred,
            manifest: variants.manifest,
        };
        let glue = contract::emit_per_variant(&variant, variants.manifest, variants.inputs)
            .map_err(error)?;
        lowered.push((name, glue, variant));
    }
    let ops = ops.into_iter().collect::<Vec<_>>();
    for (name, glue, variant) in &lowered {
        let player = emitter.tensor_player(&TensorCx {
            arch: variants.arch,
            ops: &ops,
            variants: std::slice::from_ref(variant),
            inputs: variants.inputs,
        });
        modules.push(quote! { pub mod #name { #glue #player } });
    }
    let facade = emitter.facade();
    let facade = (!facade.is_empty()).then(|| quote! { use #facade as __gpu; });
    Ok(quote! { #facade #(#modules)* })
}

fn lower_workload(
    variants: &Variants<'_>,
    model: &ModelParams,
    program: &Program,
    (rows, binding): (u32, Option<&Binding>),
) -> Result<TensorTape, String> {
    let mut model = model.clone();
    if let Some(binding) = binding {
        model.bounds = binding.bounds(&model.bounds)?;
    }
    model.bounds.insert("num_tokens".into(), u64::from(rows));
    let bounds = &model.bounds;
    let inputs = variants
        .inputs
        .iter()
        .map(|name| concrete_shape(name, &model.arch.inputs[name], bounds))
        .collect::<Result<Vec<_>, _>>()?;
    let (first, row_shape) = inputs
        .first()
        .zip(variants.input_rows.first())
        .ok_or("no host inputs")?;
    if crate::shape::eval_closed_dim(&row_shape[0], bounds) != Some(u64::from(rows)) {
        return Err(format!(
            "the first host input must declare the workload row extent {rows}"
        ));
    }
    if let Some(grid) = binding.and_then(|b| b.grid)
        && first.iter().map(|&axis| axis as u64).ne(grid)
    {
        return Err(format!(
            "grid workload {grid:?} requires the first input to have that shape, got {first:?}"
        ));
    }
    let cfg = crate::cfg::build_cfg(program, &model).map_err(|e| format!("tensor cfg: {e}"))?;
    // The parser only admits a return that names the preceding assignment.
    let Some(Stmt::Assign { target, .. }) = program.statements.last() else {
        return Err("tensor forward must return one tensor".into());
    };
    let (mut fuf, returned) = crate::fuf::unroll_return(&cfg, variants.inferred, *target)
        .map_err(|e| format!("tensor unroll: {e}"))?;
    fuf.annotate_storage_formats(program, &model);
    crate::rows_lowering::materialize_host_rows(&mut fuf, variants.input_rows);
    let (tile, slot) = returned;
    let output = &fuf.get(tile).outputs[usize::from(slot)];
    let output = if let ([t, h, w, _], [m, c]) = (first.as_slice(), output.as_slice())
        && *m == row_shape[0]
    {
        // Row-wise ops see [T*H*W, C], but don't change the host grid.
        vec![
            Dim::Lit(*t as u64),
            Dim::Lit(*h as u64),
            Dim::Lit(*w as u64),
            c.clone(),
        ]
    } else {
        output.clone()
    };
    let output = concrete_shape("output", &output, bounds)?;
    let lowered = crate::to_wavefront::lower_tensor_to_wavefront(
        &fuf,
        returned,
        variants.inferred,
        bounds,
        &model,
        rows,
        program,
    )
    .map_err(|e| format!("tensor lowering: {e}"))?;
    Ok(TensorTape {
        rows,
        inputs,
        output,
        bounds: model.bounds,
        fuf,
        lowered,
    })
}
