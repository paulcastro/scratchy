// SPDX-License-Identifier: Apache-2.0
//! The Metal bucket rows for an already lowered tensor carrier.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use scratchy_forward_compiler_macro::codegen::unsigned_tokens;
use scratchy_forward_compiler_macro::target::{TensorTape, TensorVariant};
use scratchy_forward_compiler_macro::weight_bindings::Families;
use scratchy_forward_compiler_macro::weight_vocab::eval_shape_with;
use scratchy_ir::model_facts::{DEFAULT_KV_PAGE, ModelFacts};
use scratchy_subtile::handoff::ArenaValue;
use scratchy_subtile::sample_rows::ResultRows;
use scratchy_target_metal::tape::ids::BlockSize;

use crate::canonical::{
    self, CanonicalAt, MetalCanonical, MetalStepFacts, MlpForm, SourceManifest,
};
use crate::static_tape::{self, BandArena, BucketLowerInput, BucketRows, CommandPool};

use super::{ArenaTypes, arena_extent, arena_value_shape};

pub(crate) struct TensorBuckets {
    arena: ArenaTypes,
    max_slots: u32,
    rows: Vec<TokenStream>,
    types: Vec<TokenStream>,
    tapes: Vec<TokenStream>,
    pub sources: SourceManifest,
    pub commands: CommandPool,
}

impl TensorBuckets {
    pub fn bake(variant: &TensorVariant<'_>, facts: &ModelFacts) -> Result<Self, String> {
        let mut baked = Self {
            arena: ArenaTypes::default(),
            max_slots: 0,
            rows: Vec::new(),
            types: Vec::new(),
            tapes: Vec::new(),
            sources: SourceManifest::default(),
            commands: CommandPool::default(),
        };
        for tape in &variant.tapes {
            let families = Families::of(&tape.lowered, &variant.program);
            let step_facts = MetalStepFacts {
                families: &families,
                shared_expert_banks: &Default::default(),
                embed_base: "",
                embed_quant: None,
                head_weight: None,
                mlp: MlpForm::Split,
                moe_expert_bits: None,
            };
            let rows = u64::from(tape.rows);
            let at = CanonicalAt {
                stem: &variant.model.source_stem,
                m: rows,
                tensor: true,
                buckets: &[rows],
                rows: ResultRows::Every,
            };
            let classed = canonical::lower_canonical_classed(
                &tape.lowered,
                &step_facts,
                facts,
                at,
                &mut baked.sources,
            )
            .map_err(|e| e.to_string())?;
            // Tensor lowering admits no routed experts, so both bands share one colouring.
            baked.bucket(tape, &classed.narrow, facts)?;
        }
        Ok(baked)
    }

    fn bucket(
        &mut self,
        tape: &TensorTape,
        canonical: &MetalCanonical,
        facts: &ModelFacts,
    ) -> Result<(), String> {
        use scratchy_forward_compiler_frontend::dim::Dim;

        let rows = tape.rows;
        let slots = canonical.colours.get();
        self.max_slots = self.max_slots.max(slots);
        // Tile IDs are local to a tape, not the model-wide extent declarations.
        self.arena.values = Default::default();
        let mut extents = vec![Vec::new(); slots as usize];
        for ((tile, out), colour) in canonical.arena.iter() {
            let value = ArenaValue::Tile { tile: tile.0, out };
            let shape = arena_value_shape(&tape.fuf, value)?;
            let shape = eval_shape_with(shape, &tape.bounds)
                .ok_or_else(|| format!("unbound extent for tile {} output {out}", tile.0))?;
            let shape = shape.into_iter().map(Dim::Lit).collect::<Vec<_>>();
            let extent = (arena_extent(&shape, &quote!(M), &quote!(S))?, false);
            self.arena.value(value, &extent);
            extents[colour as usize].push(self.arena.extent(&extent));
        }
        let colours: Vec<_> = extents
            .iter_mut()
            .zip(0u32..)
            .map(|(extents, slot)| {
                extents.sort();
                extents.dedup();
                self.arena.colour(slot, extents, &[])
            })
            .collect();
        let schema = self.arena.arena(&colours);
        let arena = BandArena {
            colours: colours.iter().map(ToString::to_string).collect(),
            rows: BucketRows::At { m: rows, sk: 0 },
        };
        let input = BucketLowerInput {
            steps: &canonical.steps,
            wide_band: None,
            bucket_m: rows,
            fewest_rows: std::num::NonZeroU32::new(rows).ok_or("empty tensor workload")?,
            num_arena_slots: slots,
            rotary: None,
            cap_ladder: &static_tape::kv_cap_ladder(None, BlockSize(DEFAULT_KV_PAGE.get())),
            operands: &canonical.operands,
            arena: &arena,
            extents: &self.arena.values,
        };
        let tapes = static_tape::bake_bucket_tapes(facts, &input, &mut self.commands)
            .map_err(|e| e.to_string())?;
        let tape_name = format_ident!("TAPES_{rows}");
        self.tapes
            .push(quote! { static #tape_name: &[__tl::ClassedTape] = #tapes; });

        let terminal = canonical.result.index();
        let m = unsigned_tokens(u64::from(rows));
        let sk = unsigned_tokens(0);
        let step_bytes = canonical.steps.weight_bytes();
        let (fixed, per_row) = (step_bytes.fixed, step_bytes.per_row);
        for band in [format_ident!("Narrow"), format_ident!("Wide")] {
            let name = format_ident!("B{}", self.types.len());
            self.types
                .push(quote! { #name = (#m, #band, super::__arena::#schema<#m, #sk>) });
            self.rows.push(quote! {
                __metal::MetalBucketSpec {
                    bucket_m: #rows,
                    band: __metal::FoldBand::#band,
                    num_arena_slots: #slots,
                    terminal_slot: #terminal,
                    backbone_slot: #terminal,
                    arena_bytes: <__arena::#schema<#m, #sk> as __typed::Arena>::BYTES,
                    logits_row_bytes: 0,
                    tapes: #tape_name,
                    kernels: METAL_KERNELS,
                    plays_result: true,
                    weight_bytes: ::scratchy_target_metal::tape::step::WeightBytes {
                        fixed: #fixed, per_row: #per_row,
                    },
                }
            });
        }
        Ok(())
    }

    pub fn items(&self) -> TokenStream {
        let schema = self.arena.tokens();
        let slots = proc_macro2::Literal::usize_unsuffixed(self.max_slots as usize);
        let (rows, types, tapes) = (&self.rows, &self.types, &self.tapes);
        quote! {
            mod __arena {
                use ::scratchy_tensors::typed::Act;
                #schema
            }
            mod __buckets {
                ::scratchy_target_metal::baked_buckets! { pub enum Bucket { #(#types),* } }
            }
            impl __metal::BakedBuckets for Weights {
                type Bucket = __buckets::Bucket;
            }
            #(#tapes)*
            pub static METAL_BUCKETS: &[__metal::MetalBucketSpec] = &[#(#rows),*];
            static TENSOR_RUNGS: __metal::MetalRungs = __metal::MetalRungs {
                buckets: METAL_BUCKETS,
                ranks: __metal::RankedSlots::<#slots>::of(METAL_BUCKETS).ranks(METAL_BUCKETS),
                door: __metal::bucket_row::<__buckets::Bucket>,
            };
        }
    }
}
