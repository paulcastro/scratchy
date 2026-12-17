// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use proc_macro2::TokenStream;
use scratchy_forward_compiler::tensor_forward::admit_workload;
use serde_json::{Value, json};

use crate::classified::OpKind;
use crate::config::{self, ConfigError};
use crate::target::{LoadCx, Shared, TargetEmitter, TensorCx};
use crate::{Scope, compile_carrier, parse_python_file};

const SOURCE: &str = "@tensor_forward\ndef probe(a, b):\n    out = add(a, b)\n    return out\n";
const GRID: [usize; 4] = [16, 32, 32, 16];
const OTHER_GRID: [usize; 4] = [16, 16, 64, 16];
const GRID_AXES: [&str; 4] = ["input0_t", "input0_h", "input0_w", "input0_c"];

struct Fixture {
    root: PathBuf,
    configs: PathBuf,
    source: &'static str,
}

impl Fixture {
    fn new(workloads: Value, axes: Value) -> Self {
        Self::for_carrier(SOURCE, workloads, json!({"b": axes, "a": axes}))
    }

    fn for_carrier(source: &'static str, workloads: Value, inputs: Value) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("tensor-contract-{}-{id}", std::process::id()));
        let configs = root.join("configs/probe");
        fs::create_dir(&root).unwrap();
        fs::create_dir_all(&configs).unwrap();
        fs::create_dir(root.join("dsl")).unwrap();
        fs::write(root.join("dsl/probe.py"), source).unwrap();
        fs::write(
            configs.join("arch.json"),
            json!({"inputs": inputs}).to_string(),
        )
        .unwrap();
        fs::write(
            configs.join("probe.json"),
            json!({"workloads": workloads}).to_string(),
        )
        .unwrap();
        Self {
            root,
            configs,
            source,
        }
    }

    fn compile(&self, target: &dyn TargetEmitter) -> syn::File {
        let tokens = self.expand(target).unwrap();
        syn::parse2(tokens).expect("valid Rust items")
    }

    fn expand(&self, target: &dyn TargetEmitter) -> Result<TokenStream, crate::CarrierError> {
        compile_carrier(
            parse_python_file(self.source).unwrap(),
            &self.configs,
            None,
            &Scope::all(),
            target,
        )
    }

    fn load_error(&self) -> ConfigError {
        let spec = config::load_arch_json(&self.configs).unwrap();
        config::load_dir_tensor(&self.configs, &spec, &Scope::all(), &Shared).unwrap_err()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

struct Probe<F>(F);

impl<F: Fn(&TensorCx<'_>) + Sync> TargetEmitter for Probe<F> {
    fn name(&self) -> &'static str {
        "probe"
    }

    fn facade(&self) -> TokenStream {
        TokenStream::new()
    }

    fn load_fn(&self, _: &LoadCx<'_>) -> TokenStream {
        TokenStream::new()
    }

    fn tensor_player(&self, cx: &TensorCx<'_>) -> TokenStream {
        (self.0)(cx);
        TokenStream::new()
    }
}

fn admit(config: &Fixture, shapes: &[&[usize]]) -> Result<usize, String> {
    let result = Mutex::new(None);
    config.compile(&Probe(|cx: &TensorCx<'_>| {
        let [variant] = cx.variants else {
            panic!("expected one canonical tensor variant");
        };
        let inputs: Vec<Vec<_>> = variant
            .tapes
            .iter()
            .map(|tape| tape.inputs.iter().map(Vec::as_slice).collect())
            .collect();
        let table: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let admitted = admit_workload(&table, shapes).map_err(|e| e.to_string());
        *result.lock().unwrap() = Some(admitted);
    }));
    result.into_inner().unwrap().expect("target was called")
}

#[test]
fn exact_grid_workload_is_admitted() {
    let config = Fixture::new(json!([GRID]), json!(GRID_AXES));
    assert_eq!(admit(&config, &[&GRID, &GRID]), Ok(0));
}

#[test]
fn equal_size_different_grid_is_refused_with_declared_shape() {
    let config = Fixture::new(json!([GRID]), json!(GRID_AXES));
    let error = admit(&config, &[&GRID, &OTHER_GRID]).unwrap_err();
    assert!(error.contains("declared [[[16, 32, 32, 16]"), "{error}");
}

#[test]
fn duplicate_grid_token_counts_are_refused_at_load() {
    let config = Fixture::new(json!([GRID, OTHER_GRID]), json!(GRID_AXES));
    assert!(matches!(
        config.load_error(),
        ConfigError::TensorWorkloads { reason, .. } if reason.contains("duplicate workload token count 16384")
    ));
}

#[test]
fn empty_workloads_are_refused_at_load() {
    let config = Fixture::new(json!([]), json!(GRID_AXES));
    assert!(matches!(
        config.load_error(),
        ConfigError::TensorWorkloads { reason, .. } if reason.contains("non-empty list")
    ));
}

#[test]
fn symbol_maps_bake_distinct_exact_contracts() {
    let config = Fixture::new(
        json!([{"num_tokens": 3, "width": 8}, {"num_tokens": 2, "width": 4}]),
        json!(["num_tokens", "width"]),
    );
    assert_eq!(admit(&config, &[&[2, 4], &[2, 4]]), Ok(0));
    assert_eq!(admit(&config, &[&[3, 8], &[3, 8]]), Ok(1));
}

#[test]
fn unbound_input_symbol_is_refused_at_load() {
    let config = Fixture::new(json!([{"num_tokens": 2}]), json!(["num_tokens", "width"]));
    assert!(matches!(
        config.load_error(),
        ConfigError::TensorWorkloads { reason, .. } if reason.contains("unbound") && reason.contains("width")
    ));
}

#[test]
fn returned_alias_selects_the_early_shape_and_tape_tile() {
    let config = Fixture::for_carrier(
        "@tensor_forward\ndef probe(a):\n    early = quick_gelu(a)\n    later = gemm(early, proj)\n    out = early\n    return out\n",
        json!([{"num_tokens": 2}]),
        json!({"a": [2, 4]}),
    );
    fs::write(config.configs.join("weights.json"), r#"{"proj":["4","2"]}"#).unwrap();

    let saw_result = Mutex::new(None);
    config.compile(&Probe(|cx: &TensorCx<'_>| {
        let tape = &cx.variants[0].tapes[0];
        let early = tape
            .fuf
            .nodes
            .iter()
            .find(|n| n.op == OpKind::QuickGelu)
            .unwrap();
        let later = tape
            .fuf
            .nodes
            .iter()
            .find(|n| n.op == OpKind::Gemm)
            .unwrap();
        assert!(early.id.0 < later.id.0);
        let lowered = &tape.lowered;
        let selected = lowered.op_tiles[lowered.input.result];
        *saw_result.lock().unwrap() = Some((tape.output.clone(), selected, early.id.0));
    }));

    let (shape, selected, early) = saw_result.into_inner().unwrap().expect("target was called");
    assert_eq!((shape, selected), (vec![2, 4], Some((early, 0))));
}

#[test]
fn rmsnorm_fingerprint_requires_exact_gain() {
    let config = Fixture::for_carrier(
        "@tensor_forward\ndef probe(a):\n    out = rmsnorm(a, gain)\n    return out\n",
        json!([{"num_tokens": 2}]),
        json!({"a": [2, 4]}),
    );
    fs::write(config.configs.join("weights.json"), r#"{"gain":["4"]}"#).unwrap();

    // Run the generated checkpoint gate, without the unrelated device and host-shape types.
    let file = config.compile(&Probe(|_: &TensorCx<'_>| {}));
    let variant = file
        .items
        .into_iter()
        .find_map(|item| match item {
            syn::Item::Mod(module) if module.ident == "probe" => {
                module.content.map(|(_, items)| items)
            }
            _ => None,
        })
        .expect("generated model module");
    let checkpoint = variant.iter().filter(|item| match item {
        syn::Item::Const(item) => item.ident == "CHECKPOINT_TENSORS",
        syn::Item::Fn(item) => item.sig.ident == "fingerprint_matches",
        _ => false,
    });
    let program = quote::quote! {
        #(#checkpoint)*
        fn main() {
            assert!(!fingerprint_matches(|_| None), "missing gain must be refused");
            assert!(!fingerprint_matches(|key| (key == "gain.weight").then(|| vec![3])));
            assert!(fingerprint_matches(|key| (key == "gain.weight").then(|| vec![4])));
            assert_eq!(CHECKPOINT_TENSORS, &[("gain.weight", &[4][..])]);
        }
    };
    let source = config.root.join("checkpoint.rs");
    let binary = config.root.join("checkpoint");
    fs::write(&source, program.to_string()).unwrap();
    let compile = Command::new(env!("TYPED_SHAPES_RUSTC"))
        .args(["--edition=2024", "-D", "warnings"])
        .arg(source)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(binary).output().unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn returning_gate_splits_second_slot_is_refused() {
    let config = Fixture::for_carrier(
        "@tensor_forward\ndef probe(a):\n    (query, gate) = gate_split(a)\n    out = gate\n    return out\n",
        json!([{"num_tokens": 2, "width": 4}]),
        json!({"a": [2, "width*2"]}),
    );
    let Err(error) = config.expand(&Probe(|_: &TensorCx<'_>| {})) else {
        panic!("returning a secondary slot must not silently return slot 0");
    };
    assert!(
        error.to_string().contains("GateSplit output slot 1"),
        "{error}"
    );
}

#[test]
fn fingerprint_names_are_the_generated_load_names() {
    use crate::codegen::TensorFieldLoad;
    use crate::weight_bindings::{Families, MlpPacking, WeightAbi, from_tape};

    fn names(tokens: TokenStream) -> std::collections::BTreeSet<String> {
        use proc_macro2::TokenTree;
        tokens
            .into_iter()
            .flat_map(|token| match token {
                TokenTree::Group(group) => names(group.stream()),
                TokenTree::Literal(lit) => syn::parse_str::<syn::LitStr>(&lit.to_string())
                    .ok()
                    .map(|s| s.value())
                    .into_iter()
                    .collect(),
                _ => Default::default(),
            })
            .collect()
    }

    let config = Fixture::for_carrier(
        "@tensor_forward\ndef probe(a, b):\n    linear = gemm(b, matrix)\n    by_head = head_matmul(a, proj)\n    out = rmsnorm(b, gain)\n    return out\n",
        json!([{"num_tokens": 2, "blocks": 2, "depth": 4}]),
        json!({"a": [2, "blocks*depth"], "b": [2, 4]}),
    );
    fs::write(
        config.configs.join("weights.json"),
        r#"{"matrix":["4","3"],"proj":["blocks","depth","3"],"gain":["4"]}"#,
    )
    .unwrap();
    let manifest = crate::weights_manifest::load_or_empty(&config.configs).unwrap();
    let reads = Mutex::new(None);
    let file = config.compile(&Probe(|cx: &TensorCx<'_>| {
        let variant = &cx.variants[0];
        let tape = &variant.tapes[0];
        let families = Families::of(&tape.lowered, &variant.program);
        let accessors = from_tape(
            &tape.lowered,
            &variant.program,
            &families,
            WeightAbi {
                mlp: MlpPacking::Split,
            },
        )
        .unwrap()
        .accessors;
        let mut model = variant.model.clone();
        model.bounds = tape.bounds.clone();
        let loads = accessors.iter().map(|accessor| {
            TensorFieldLoad::new(accessor, &variant.program, &tape.fuf, &model, &manifest)
                .unwrap()
                .emit_load(&accessor.name)
        });
        *reads.lock().unwrap() = Some(names(quote::quote!(#(#loads)*)));
    }));
    let table = file
        .items
        .into_iter()
        .filter_map(|item| match item {
            syn::Item::Mod(module) if module.ident == "probe" => module.content,
            _ => None,
        })
        .flat_map(|(_, items)| items)
        .find_map(|item| match item {
            syn::Item::Const(item) if item.ident == "CHECKPOINT_TENSORS" => Some(item.expr),
            _ => None,
        })
        .expect("generated checkpoint table");
    let reads = reads.into_inner().unwrap().expect("target was called");
    assert_eq!(
        reads,
        ["gain.weight", "matrix.weight", "proj.weight"]
            .map(String::from)
            .into_iter()
            .collect()
    );
    assert_eq!(names(quote::quote!(#table)), reads);
}
