// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Optimizer-state checkpoint convention (S6, wishlist W4) end to end.
//!
//! Everything here uses the public API. Synthetic optimizer-state artifacts
//! are built in memory (header + data section), written to a unique temp
//! path, and loaded through [`load_optimizer_state`], which composes the S5
//! [`TrustPolicy`] seam rather than bypassing it.
//!
//! Compiled only with `std` + `digest`: the loader's file-I/O and hash
//! surfaces (same gate as the S5 `checkpoint` module).

#![cfg(all(feature = "std", feature = "digest"))]

use katakuri::checkpoint::{META_MODEL_HASH, META_SCHEMA_HASH, META_SPEC, TrustPolicy};
use katakuri::digest::artifact_sha256;
use katakuri::error::{KatakuriError, NonfiniteKind};
use katakuri::model::{Activation, MlpLayerSpec, MlpSpec};
use katakuri::optimizer::{
    MAX_DIAGNOSTIC_EXCERPT_BYTES, MAX_DIAGNOSTIC_SHAPE_DIMS, META_OPTIMIZER,
    META_OPTIMIZER_STATE_VERSION, META_STEP, MomentKind, OPTIMIZER_ADAMW, OPTIMIZER_STATE_VERSION,
    OptimizerState, OptimizerStateError, SUFFIX_FIRST_MOMENT, SUFFIX_SECOND_MOMENT,
    bounded_excerpt, expected_optimizer_tensors, load_optimizer_state, moment_name,
    name_list_excerpt, shape_excerpt, split_moment_name,
};
use katakuri::safetensors::Dtype;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

// ── Helpers ───────────────────────────────────────────────────────

/// Every policy check on (the S5 `strict_policy` counterpart).
fn strict_policy() -> TrustPolicy {
    TrustPolicy {
        regular_file_only: true,
        byte_cap: 1 << 20,
        verify_schema_hash: true,
        verify_model_hash: true,
        reject_nonfinite: true,
    }
}

/// Every policy check off — each flag is an explicit choice.
fn permissive_policy() -> TrustPolicy {
    TrustPolicy {
        regular_file_only: false,
        byte_cap: u64::MAX,
        verify_schema_hash: false,
        verify_model_hash: false,
        reject_nonfinite: false,
    }
}

/// A fresh directory under the platform's temporary root. A root near the
/// platform's path limit leaves no room for the directories and fixtures
/// made under it: measured at a 4,054-byte root under Linux, every failure
/// of this suite came from this helper — at `create_dir_all`, or when
/// writing a fixture inside. That is one length's measurement, not a rule
/// about every near-limit root.
fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "katakuri-optimizer-test-{}-{tag}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_temp(tag: &str, bytes: &[u8]) -> PathBuf {
    let path = temp_dir(tag).join("optimizer.safetensors");
    std::fs::write(&path, bytes).expect("write optimizer fixture");
    path
}

fn spec_json(input_width: u64, hidden: &[u64], activation: &str) -> Value {
    json!({
        "model_type": "ia-mlp",
        "schema_version": 1,
        "input_width": input_width,
        "hidden": hidden.iter().map(|w| json!({ "width": w })).collect::<Vec<_>>(),
        "head": { "width": 1 },
        "hidden_activation": activation,
    })
}

fn spec(input_width: u64, hidden: &[u64], activation: &str) -> MlpSpec {
    MlpSpec::from_json(&spec_json(input_width, hidden, activation).to_string())
        .expect("generated spec is legal")
}

fn f32_bytes(count: usize, value: f32) -> Vec<u8> {
    std::iter::repeat_n(value.to_le_bytes(), count)
        .flatten()
        .collect()
}

fn f64_bytes(count: usize, value: f64) -> Vec<u8> {
    std::iter::repeat_n(value.to_le_bytes(), count)
        .flatten()
        .collect()
}

/// Builds a synthetic optimizer-state artifact for a spec: by default the
/// complete moment set (both moments per parameter) in canonical form, with
/// the convention metadata block.
struct StateBuilder {
    spec: MlpSpec,
    /// Also carry the parameter tensors (the "weights alongside moments"
    /// artifact shape).
    with_weights: bool,
    drops: Vec<String>,
    /// Replacements / additions, keyed by name.
    overrides: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    /// Metadata edits applied after the correct defaults are computed.
    edits: Vec<(String, Option<String>)>,
    /// Emit tensors in reversed physical order (canonicalization tests).
    reverse: bool,
}

impl StateBuilder {
    fn new(spec: MlpSpec) -> Self {
        Self {
            spec,
            with_weights: false,
            drops: Vec::new(),
            overrides: Vec::new(),
            edits: Vec::new(),
            reverse: false,
        }
    }

    /// Include the parameter tensors too (full weights + moments artifact).
    #[must_use]
    fn with_weights(mut self) -> Self {
        self.with_weights = true;
        self
    }

    /// Drop one tensor from the emitted set.
    #[must_use]
    fn drop_tensor(mut self, name: &str) -> Self {
        self.drops.push(name.to_string());
        self
    }

    /// Replace (or add) one tensor with explicit dtype/shape/payload.
    #[must_use]
    fn set_tensor(mut self, name: &str, dtype: Dtype, shape: Vec<usize>, data: Vec<u8>) -> Self {
        self.overrides.push((name.to_string(), dtype, shape, data));
        self
    }

    /// Override (or add) one metadata entry.
    #[must_use]
    fn set_meta(mut self, key: &str, value: &str) -> Self {
        self.edits.push((key.to_string(), Some(value.to_string())));
        self
    }

    /// Remove one metadata entry.
    #[must_use]
    fn remove_meta(mut self, key: &str) -> Self {
        self.edits.push((key.to_string(), None));
        self
    }

    /// Emit the tensors in REVERSED physical order (offsets recompute): a
    /// load-legal non-canonical arrangement.
    #[must_use]
    fn reversed(mut self) -> Self {
        self.reverse = true;
        self
    }

    fn build(self) -> Vec<u8> {
        let mut map: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        for (name, shape) in self.spec.expected_tensors() {
            let count: usize = shape.iter().product();
            if self.with_weights {
                map.insert(
                    name.clone(),
                    (Dtype::F32, shape.clone(), f32_bytes(count, 0.0)),
                );
            }
            for kind in [MomentKind::First, MomentKind::Second] {
                map.insert(
                    moment_name(&name, kind),
                    (Dtype::F32, shape.clone(), f32_bytes(count, 0.0)),
                );
            }
        }
        for name in &self.drops {
            map.remove(name);
        }
        for (name, dtype, shape, data) in self.overrides {
            map.insert(name, (dtype, shape, data));
        }

        let mut names: Vec<String> = map.keys().cloned().collect();
        if self.reverse {
            names.reverse();
        }

        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for name in &names {
            let (dtype, shape, payload) = &map[name];
            let start = data.len();
            data.extend_from_slice(payload);
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype_name(*dtype),
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }

        let canonical = self.spec.canonical_json();
        let mut metadata: BTreeMap<String, String> = BTreeMap::new();
        metadata.insert("ia.spec".to_string(), canonical.clone());
        metadata.insert(
            "ia.schema-hash".to_string(),
            artifact_sha256(canonical.as_bytes()),
        );
        metadata.insert("ia.model-hash".to_string(), artifact_sha256(&data));
        metadata.insert(
            "ia.provenance.training-data".to_string(),
            artifact_sha256(b"synthetic pairwise traces"),
        );
        metadata.insert(
            META_OPTIMIZER_STATE_VERSION.to_string(),
            OPTIMIZER_STATE_VERSION.to_string(),
        );
        metadata.insert(META_OPTIMIZER.to_string(), OPTIMIZER_ADAMW.to_string());
        metadata.insert(META_STEP.to_string(), "42".to_string());
        for (key, value) in self.edits {
            match value {
                Some(value) => {
                    metadata.insert(key, value);
                }
                None => {
                    metadata.remove(&key);
                }
            }
        }
        header.insert("__metadata__".to_string(), json!(metadata));

        let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
        let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        out
    }
}

fn dtype_name(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::F32 => "F32",
        Dtype::F64 => "F64",
        other => panic!("test builder does not emit {other:?}"),
    }
}

fn load(
    bytes: &[u8],
    tag: &str,
    policy: &TrustPolicy,
    spec: &MlpSpec,
) -> Result<katakuri::optimizer::ValidatedOptimizerState, OptimizerStateError> {
    let path = write_temp(tag, bytes);
    load_optimizer_state(&path, policy, spec)
}

fn expect_error(
    bytes: &[u8],
    tag: &str,
    policy: &TrustPolicy,
    spec: &MlpSpec,
) -> OptimizerStateError {
    match load(bytes, tag, policy, spec) {
        Ok(state) => panic!("expected rejection, got {state:?}"),
        Err(error) => error,
    }
}

// ── Naming: the frozen golden name set ────────────────────────────

#[test]
fn golden_moment_name_set_is_exact() {
    let spec = spec(2, &[3], "relu");
    assert_eq!(
        expected_optimizer_tensors(&spec),
        vec![
            ("head.bias.adamw.m".to_string(), vec![1]),
            ("head.bias.adamw.v".to_string(), vec![1]),
            ("head.weight.adamw.m".to_string(), vec![1, 3]),
            ("head.weight.adamw.v".to_string(), vec![1, 3]),
            ("hidden.0.bias.adamw.m".to_string(), vec![3]),
            ("hidden.0.bias.adamw.v".to_string(), vec![3]),
            ("hidden.0.weight.adamw.m".to_string(), vec![3, 2]),
            ("hidden.0.weight.adamw.v".to_string(), vec![3, 2]),
        ],
        "golden moment name set (lexicographic canonical order)"
    );
}

#[test]
fn golden_suffixes_are_frozen() {
    assert_eq!(SUFFIX_FIRST_MOMENT, ".adamw.m");
    assert_eq!(SUFFIX_SECOND_MOMENT, ".adamw.v");
    assert_eq!(
        moment_name("hidden.0.weight", MomentKind::First),
        "hidden.0.weight.adamw.m"
    );
    assert_eq!(
        moment_name("hidden.0.weight", MomentKind::Second),
        "hidden.0.weight.adamw.v"
    );
    // The naming rule in machine form: a name ending in a suffix is optimizer
    // state, never a parameter.
    assert_eq!(
        split_moment_name("hidden.0.weight.adamw.m"),
        Some(("hidden.0.weight", MomentKind::First))
    );
    assert_eq!(
        split_moment_name("head.bias.adamw.v"),
        Some(("head.bias", MomentKind::Second))
    );
    assert_eq!(split_moment_name("hidden.0.weight"), None);
    assert_eq!(
        split_moment_name(".adamw.m"),
        None,
        "an empty parameter part is not a moment"
    );
    let _ = (
        META_OPTIMIZER_STATE_VERSION,
        OPTIMIZER_STATE_VERSION,
        META_OPTIMIZER,
        META_STEP,
    );
}

#[test]
fn golden_name_set_is_lexicographic_and_matches_the_parameter_set() {
    let spec = spec(4, &[2, 5], "tanh");
    let moments = expected_optimizer_tensors(&spec);
    let names: Vec<&str> = moments.iter().map(|(name, _)| name.as_str()).collect();
    assert!(
        names.windows(2).all(|w| w[0] < w[1]),
        "moment names are lexicographically sorted: {names:?}"
    );
    // Every parameter contributes exactly two moments, same shape as the
    // parameter — the naming rule is the parameter name plus a suffix.
    let params = spec.expected_tensors();
    assert_eq!(moments.len(), 2 * params.len());
    for (param, shape) in &params {
        for kind in [MomentKind::First, MomentKind::Second] {
            let name = moment_name(param, kind);
            assert!(
                moments.contains(&(name.clone(), shape.clone())),
                "moment '{name}' carries the parameter shape {shape:?}"
            );
        }
    }
}

// ── Valid artifacts ───────────────────────────────────────────────

#[test]
fn complete_moment_set_validates_under_the_strict_policy() {
    let spec = spec(2, &[3], "relu");
    let state = load(
        &StateBuilder::new(spec.clone()).build(),
        "complete",
        &strict_policy(),
        &spec,
    )
    .expect("complete optimizer state validates");

    assert_eq!(state.optimizer_state_version, OPTIMIZER_STATE_VERSION);
    assert_eq!(state.step, 42, "step comes from metadata, not per-tensor");
    let names: Vec<&str> = state.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "head.bias.adamw.m",
            "head.bias.adamw.v",
            "head.weight.adamw.m",
            "head.weight.adamw.v",
            "hidden.0.bias.adamw.m",
            "hidden.0.bias.adamw.v",
            "hidden.0.weight.adamw.m",
            "hidden.0.weight.adamw.v",
        ],
        "validated tensors are in lexicographic canonical order"
    );
    assert!(state.tensors.iter().all(|t| t.dtype == Dtype::F32));
    let shapes: Vec<(&str, &[usize])> = state
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.shape.as_slice()))
        .collect();
    assert_eq!(
        shapes,
        vec![
            ("head.bias.adamw.m", &[1][..]),
            ("head.bias.adamw.v", &[1][..]),
            ("head.weight.adamw.m", &[1, 3][..]),
            ("head.weight.adamw.v", &[1, 3][..]),
            ("hidden.0.bias.adamw.m", &[3][..]),
            ("hidden.0.bias.adamw.v", &[3][..]),
            ("hidden.0.weight.adamw.m", &[3, 2][..]),
            ("hidden.0.weight.adamw.v", &[3, 2][..]),
        ],
        "every moment carries its parameter's shape"
    );

    let total: usize = state.tensors.iter().map(|t| t.data.len()).sum();
    assert_eq!(state.canonical_data_bytes().len(), total);
    assert_eq!(total, 4 * (1 + 1 + 3 + 3 + 3 + 3 + 6 + 6));

    let (first, second) = state
        .moments_for("hidden.0.weight")
        .expect("both moments for hidden.0.weight");
    assert_eq!(first.name, "hidden.0.weight.adamw.m");
    assert_eq!(second.name, "hidden.0.weight.adamw.v");
    assert_eq!(first.shape, vec![3, 2]);
    assert!(state.moments_for("hidden.9.weight").is_none());
}

#[test]
fn weights_alongside_moments_validate() {
    // The wishlist's "alongside model weights" artifact shape: parameters
    // keep their plain names, moments add the suffix.
    let spec = spec(2, &[3], "relu");
    let state = load(
        &StateBuilder::new(spec.clone()).with_weights().build(),
        "alongside",
        &strict_policy(),
        &spec,
    )
    .expect("weights + moments validate");
    assert_eq!(
        state.tensors.len(),
        4 + 8,
        "parameters plus two moments each"
    );
    assert_eq!(state.step, 42);
}

#[test]
fn physical_order_does_not_change_the_canonical_result() {
    let spec = spec(3, &[4], "gelu_tanh");
    let canonical = StateBuilder::new(spec.clone()).build();
    let reversed = StateBuilder::new(spec.clone()).reversed().build();
    assert_ne!(
        canonical, reversed,
        "the fixtures really differ in physical order"
    );

    let a = load(&canonical, "canon-a", &permissive_policy(), &spec).expect("canonical load");
    let b = load(&reversed, "canon-b", &permissive_policy(), &spec).expect("reversed load");
    assert_eq!(
        a.canonical_data_bytes(),
        b.canonical_data_bytes(),
        "canonical order is a property of the validated view, not of the file"
    );
    let a_names: Vec<&str> = a.tensors.iter().map(|t| t.name.as_str()).collect();
    let b_names: Vec<&str> = b.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(a_names, b_names);
}

// ── All-or-nothing completeness ───────────────────────────────────

#[test]
fn missing_single_moment_rejects() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .drop_tensor("hidden.0.bias.adamw.v")
            .build(),
        "missing-v",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::MissingMoment { param, moment } => {
            assert_eq!(param, "hidden.0.bias");
            assert_eq!(moment, MomentKind::Second);
        }
        other => panic!("expected MissingMoment, got {other:?}"),
    }
}

#[test]
fn partial_state_for_a_multi_layer_spec_rejects() {
    let spec = spec(4, &[3, 2, 5], "gelu_erf");
    // A file holding only the first layer's moments (a truncated resume).
    let mut builder = StateBuilder::new(spec.clone());
    for (param, _) in spec.expected_tensors() {
        if !param.starts_with("hidden.0.") {
            builder = builder
                .drop_tensor(&moment_name(&param, MomentKind::First))
                .drop_tensor(&moment_name(&param, MomentKind::Second));
        }
    }
    let error = expect_error(&builder.build(), "partial", &permissive_policy(), &spec);
    match error {
        OptimizerStateError::MissingMoment { param, moment } => {
            assert_eq!(param, "hidden.1.weight");
            assert_eq!(
                moment,
                MomentKind::First,
                "the first divergence in parameter order"
            );
        }
        other => panic!("expected MissingMoment, got {other:?}"),
    }
}

#[test]
fn parameter_subset_rejects() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .with_weights()
            .drop_tensor("head.bias")
            .build(),
        "param-subset",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::PartialParameters { detail } => {
            assert!(
                detail.contains("head.bias"),
                "names the missing parameter: {detail}"
            );
        }
        other => panic!("expected PartialParameters, got {other:?}"),
    }
}

// ── Dtype / shape agreement with the parameter ────────────────────

#[test]
fn moment_shape_mismatch_rejects() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_tensor(
                "hidden.0.bias.adamw.m",
                Dtype::F32,
                vec![2],
                f32_bytes(2, 0.0),
            )
            .build(),
        "shape",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::MomentShapeMismatch {
            tensor,
            expected,
            actual,
        } => {
            assert_eq!(tensor, "hidden.0.bias.adamw.m");
            assert_eq!(
                expected, "[3]",
                "the parameter's shape, bounded for diagnosis"
            );
            assert_eq!(actual, "[2]");
        }
        other => panic!("expected MomentShapeMismatch, got {other:?}"),
    }
}

#[test]
fn moment_dtype_mismatch_rejects() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_tensor(
                "head.weight.adamw.v",
                Dtype::F64,
                vec![1, 3],
                f64_bytes(3, 0.0),
            )
            .build(),
        "dtype",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::MomentDtypeMismatch {
            tensor,
            expected,
            actual,
        } => {
            assert_eq!(tensor, "head.weight.adamw.v");
            assert_eq!(expected, Dtype::F32, "the parameter's dtype");
            assert_eq!(actual, Dtype::F64);
        }
        other => panic!("expected MomentDtypeMismatch, got {other:?}"),
    }
}

// ── Metadata checks ───────────────────────────────────────────────

#[test]
fn missing_metadata_keys_reject() {
    let spec = spec(2, &[3], "relu");
    for key in [META_OPTIMIZER_STATE_VERSION, META_OPTIMIZER, META_STEP] {
        let error = expect_error(
            &StateBuilder::new(spec.clone()).remove_meta(key).build(),
            "meta-missing",
            &permissive_policy(),
            &spec,
        );
        match error {
            OptimizerStateError::MissingMetadata { key: missing } => assert_eq!(missing, key),
            other => panic!("expected MissingMetadata for {key}, got {other:?}"),
        }
    }
}

#[test]
fn unsupported_variants_reject() {
    let spec = spec(2, &[3], "relu");

    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_OPTIMIZER_STATE_VERSION, "2")
            .build(),
        "version",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::UnsupportedStateVersion { found } => assert_eq!(found, 2),
        other => panic!("expected UnsupportedStateVersion, got {other:?}"),
    }

    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_OPTIMIZER, "sgd")
            .build(),
        "optimizer",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::UnsupportedOptimizer { found } => assert_eq!(found, "sgd"),
        other => panic!("expected UnsupportedOptimizer, got {other:?}"),
    }
}

#[test]
fn malformed_metadata_values_reject() {
    let spec = spec(2, &[3], "relu");
    for (key, value) in [
        (META_OPTIMIZER_STATE_VERSION, "one"),
        (META_STEP, "later"),
        (META_STEP, "-1"),
    ] {
        let error = expect_error(
            &StateBuilder::new(spec.clone()).set_meta(key, value).build(),
            "meta-malformed",
            &permissive_policy(),
            &spec,
        );
        match error {
            OptimizerStateError::MalformedMetadata { key: k, .. } => assert_eq!(k, key),
            other => panic!("expected MalformedMetadata for {key}={value}, got {other:?}"),
        }
    }
}

#[test]
fn zero_step_is_legal() {
    let spec = spec(2, &[3], "relu");
    let state = load(
        &StateBuilder::new(spec.clone())
            .set_meta(META_STEP, "0")
            .build(),
        "step-zero",
        &permissive_policy(),
        &spec,
    )
    .expect("a resume before the first update is legal");
    assert_eq!(state.step, 0);
}

#[test]
fn foreign_spec_metadata_rejects() {
    let subject = spec(2, &[3], "relu");
    let foreign = spec(5, &[2], "tanh");
    let error = expect_error(
        &StateBuilder::new(subject.clone())
            .set_meta("ia.spec", &foreign.canonical_json())
            .build(),
        "spec-mismatch",
        &permissive_policy(),
        &subject,
    );
    match error {
        OptimizerStateError::SpecMismatch { detail } => {
            assert!(!detail.is_empty(), "detail explains the divergence");
        }
        other => panic!("expected SpecMismatch, got {other:?}"),
    }
}

// ── Collision / ambiguity rejection ───────────────────────────────

#[test]
fn nested_suffix_names_reject() {
    // "a name ending in .adamw.m is never a parameter": a nested suffix is
    // neither a parameter nor a moment of this spec.
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_tensor(
                "hidden.0.weight.adamw.m.adamw.m",
                Dtype::F32,
                vec![3, 2],
                f32_bytes(6, 0.0),
            )
            .build(),
        "nested",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::UnexpectedTensor { name } => {
            assert_eq!(name, "hidden.0.weight.adamw.m.adamw.m");
        }
        other => panic!("expected UnexpectedTensor, got {other:?}"),
    }
}

#[test]
fn suffix_tensor_without_a_parameter_rejects() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_tensor(
                "hidden.7.bias.adamw.m",
                Dtype::F32,
                vec![3],
                f32_bytes(3, 0.0),
            )
            .build(),
        "stray",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::UnexpectedTensor { name } => {
            assert_eq!(name, "hidden.7.bias.adamw.m");
        }
        other => panic!("expected UnexpectedTensor, got {other:?}"),
    }
}

#[test]
fn moment_shaped_tensor_at_a_parameter_name_rejects() {
    // A bare parameter name inside a moments-only artifact is ambiguous, not
    // silently accepted.
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_tensor("head.bias", Dtype::F32, vec![1], f32_bytes(1, 0.0))
            .build(),
        "param-in-moments",
        &permissive_policy(),
        &spec,
    );
    match error {
        OptimizerStateError::PartialParameters { detail } => {
            assert!(
                detail.contains("found 1 of 4"),
                "reports the incomplete parameter set: {detail}"
            );
            assert!(
                !detail.contains("missing head.bias"),
                "head.bias is present; only its siblings are missing: {detail}"
            );
        }
        other => panic!("expected PartialParameters, got {other:?}"),
    }
}

// ── Trust-policy composition (never bypassed) ─────────────────────

#[test]
fn policy_file_checks_apply_to_optimizer_state() {
    let spec = spec(2, &[3], "relu");
    let bytes = StateBuilder::new(spec.clone()).build();

    let tiny_cap = TrustPolicy {
        byte_cap: 64,
        ..permissive_policy()
    };
    let error = expect_error(&bytes, "cap", &tiny_cap, &spec);
    assert!(
        matches!(
            error,
            OptimizerStateError::Checkpoint(KatakuriError::CheckpointTooLarge { .. })
        ),
        "byte cap applies: {error:?}"
    );

    #[cfg(unix)]
    {
        let dir = temp_dir("symlink");
        let target = dir.join("real.safetensors");
        std::fs::write(&target, &bytes).expect("write target");
        let link = dir.join("link.safetensors");
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        let error = match load_optimizer_state(&link, &strict_policy(), &spec) {
            Ok(state) => panic!("expected rejection, got {state:?}"),
            Err(error) => error,
        };
        assert!(
            matches!(
                error,
                OptimizerStateError::Checkpoint(KatakuriError::CheckpointNotRegularFile { .. })
            ),
            "regular-file check applies: {error:?}"
        );
    }
}

#[test]
fn policy_hash_checks_apply_to_optimizer_state() {
    let spec = spec(2, &[3], "relu");

    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta("ia.model-hash", &"0".repeat(64))
            .build(),
        "model-hash",
        &strict_policy(),
        &spec,
    );
    assert!(
        matches!(
            error,
            OptimizerStateError::Checkpoint(KatakuriError::ModelHashMismatch { .. })
        ),
        "model hash is verified: {error:?}"
    );

    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta("ia.schema-hash", &"0".repeat(64))
            .build(),
        "schema-hash",
        &strict_policy(),
        &spec,
    );
    assert!(
        matches!(
            error,
            OptimizerStateError::Checkpoint(KatakuriError::SchemaHashMismatch { .. })
        ),
        "schema hash is verified against the caller's spec: {error:?}"
    );

    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta("ia.bogus", "anything")
            .build(),
        "unknown-ia",
        &permissive_policy(),
        &spec,
    );
    assert!(
        matches!(
            error,
            OptimizerStateError::Checkpoint(KatakuriError::UnknownIaMetadata { .. })
        ),
        "the S5 ia.* metadata convention applies: {error:?}"
    );
}

#[test]
fn nonfinite_moments_reject_only_when_the_policy_asks() {
    let spec = spec(2, &[3], "relu");
    let bytes = StateBuilder::new(spec.clone())
        .set_tensor(
            "hidden.0.weight.adamw.v",
            Dtype::F32,
            vec![3, 2],
            f32_bytes(6, f32::NAN),
        )
        .build();

    let error = expect_error(&bytes, "nan-strict", &strict_policy(), &spec);
    match error {
        OptimizerStateError::Checkpoint(KatakuriError::NonfiniteTensorValue { tensor, which }) => {
            assert_eq!(tensor, "hidden.0.weight.adamw.v");
            assert_eq!(which, NonfiniteKind::Nan);
        }
        other => panic!("expected NonfiniteTensorValue, got {other:?}"),
    }

    // Policy off: values are the compute layer's question, and S1's parse
    // stays value-blind.
    let state = load(&bytes, "nan-permissive", &permissive_policy(), &spec)
        .expect("policy off accepts nonfinite moments");
    assert_eq!(state.tensors.len(), 8);
}

// ── The parse seam stays value-blind ──────────────────────────────

#[test]
fn parse_is_value_blind_and_unvalidated() {
    let spec = spec(2, &[3], "relu");
    let bytes = StateBuilder::new(spec.clone())
        .set_tensor(
            "head.bias.adamw.m",
            Dtype::F32,
            vec![1],
            f32_bytes(1, f32::INFINITY),
        )
        .remove_meta(META_STEP)
        .build();

    let parsed = OptimizerState::parse(&bytes).expect("parse accepts any S1-valid file");
    assert_eq!(
        parsed.tensors().len(),
        8,
        "tensors are exposed in canonical order"
    );
    assert!(
        parsed.metadata().get(META_STEP).is_none(),
        "metadata is exposed but not interpreted"
    );
    // Validation is a separate, explicit step.
    let error = parsed
        .validate_optimizer_state(&spec)
        .expect_err("missing step metadata rejects at validation");
    assert!(matches!(error, OptimizerStateError::MissingMetadata { .. }));
}

// ── The S5 fixture spec is a legal optimizer-state subject ────────

#[test]
fn tiny_fixture_spec_moment_set() {
    let spec = spec(2, &[3], "relu");
    assert_eq!(spec.hidden, vec![MlpLayerSpec { width: 3 }]);
    assert_eq!(spec.head, MlpLayerSpec { width: 1 });
    assert_eq!(spec.hidden_activation, Activation::Relu);
    let state = load(
        &StateBuilder::new(spec.clone()).build(),
        "fixture-spec",
        &strict_policy(),
        &spec,
    )
    .expect("the S5 fixture spec validates as an optimizer-state subject");
    assert_eq!(state.optimizer_state_version, 1);
}

// ── Round 1 review: bounded diagnostics (P2a) ─────────────────────
//
// The doctrine: a rejection never copies unbounded untrusted input into its
// message. Every file-derived string or shape echoed by a diagnostic is
// capped at a documented small constant, truncated on a UTF-8 boundary,
// escaped, and length-stamped — so a 100,000-byte metadata value (or tensor
// name, or shape rank) still produces a small message.

/// No optimizer diagnostic may exceed this many bytes, whatever the input.
const MAX_DIAGNOSTIC_BYTES: usize = 1024;

/// Assert the diagnostic stays small and render a bounded excerpt for the
/// failure message (a panicking assertion must not itself dump 100 KB).
fn assert_bounded(error: &OptimizerStateError) {
    let message = error.to_string();
    assert!(
        message.len() <= MAX_DIAGNOSTIC_BYTES,
        "diagnostic is {} bytes (cap {MAX_DIAGNOSTIC_BYTES}); first 120 chars: {:?}",
        message.len(),
        message.chars().take(120).collect::<String>()
    );
}

#[test]
fn malformed_metadata_diagnostic_is_bounded() {
    let spec = spec(2, &[3], "relu");
    let huge = "x".repeat(100_000);
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_STEP, &huge)
            .build(),
        "huge-step",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::MalformedMetadata { .. }
    ));
    assert_bounded(&error);
    assert!(
        error.to_string().contains("100000"),
        "the true length is stamped: {}",
        error
    );
}

#[test]
fn metadata_diagnostic_truncates_on_a_utf8_boundary() {
    let spec = spec(2, &[3], "relu");
    // 2 bytes per char: a naive 64-byte slice would split a `char`.
    let widthful = "é".repeat(5_000);
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_OPTIMIZER_STATE_VERSION, &widthful)
            .build(),
        "utf8-step",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::MalformedMetadata { .. }
    ));
    assert_bounded(&error);
}

#[test]
fn diagnostics_escape_control_characters() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_STEP, "12\n34")
            .build(),
        "control-step",
        &permissive_policy(),
        &spec,
    );
    let message = error.to_string();
    assert_bounded(&error);
    assert!(
        !message.contains('\n'),
        "a diagnostic is one line — control characters are escaped: {message:?}"
    );
}

#[test]
fn unexpected_tensor_name_diagnostic_is_bounded() {
    let spec = spec(2, &[3], "relu");
    let huge_name = format!("{}{SUFFIX_FIRST_MOMENT}", "n".repeat(100_000));
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_tensor(&huge_name, Dtype::F32, vec![1], f32_bytes(1, 0.0))
            .build(),
        "huge-name",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::UnexpectedTensor { .. }
    ));
    assert_bounded(&error);
    assert!(
        error.to_string().contains("100008"),
        "the true name length is stamped (100_000 + the 8-byte suffix): {}",
        error
    );
}

#[test]
fn moment_shape_diagnostic_is_bounded_for_huge_ranks() {
    let spec = spec(2, &[3], "relu");
    // Rank 100_000 of `1`s: a legal S1 shape (product 1, so a 4-byte span)
    // and a perfectly legal way to make `{:?}` of a shape enormous.
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_tensor(
                "head.bias.adamw.m",
                Dtype::F32,
                vec![1; 100_000],
                f32_bytes(1, 0.0),
            )
            .build(),
        "huge-rank",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::MomentShapeMismatch { .. }
    ));
    assert_bounded(&error);
    assert!(
        error.to_string().contains("100000"),
        "the true rank is stamped: {}",
        error
    );
}

#[test]
fn parameter_mismatch_diagnostic_is_bounded_for_huge_ranks() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .with_weights()
            .set_tensor("head.bias", Dtype::F32, vec![1; 100_000], f32_bytes(1, 0.0))
            .build(),
        "huge-rank-param",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::ParameterMismatch { .. }
    ));
    assert_bounded(&error);
}

#[test]
fn unsupported_optimizer_diagnostic_is_bounded() {
    let spec = spec(2, &[3], "relu");
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_OPTIMIZER, &"o".repeat(100_000))
            .build(),
        "huge-optimizer",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::UnsupportedOptimizer { .. }
    ));
    assert_bounded(&error);
}

// ── Round 1 review: semantic spec comparison (P2b) ────────────────

#[test]
fn whitespace_equivalent_declared_spec_is_accepted() {
    let spec = spec(2, &[3], "relu");
    let canonical = spec.canonical_json();
    let pretty = serde_json::to_string_pretty(
        &serde_json::from_str::<Value>(&canonical).expect("canonical JSON parses"),
    )
    .expect("re-serialize");
    assert_ne!(pretty, canonical, "the fixtures really differ textually");

    let state = load(
        &StateBuilder::new(spec.clone())
            .set_meta("ia.spec", &pretty)
            .build(),
        "spec-pretty",
        &strict_policy(),
        &spec,
    )
    .expect("whitespace-equivalent declared spec is the same spec");
    assert_eq!(state.step, 42);
}

#[test]
fn reordered_key_declared_spec_is_accepted() {
    let spec = spec(2, &[3], "relu");
    let reordered = r#"{
        "hidden_activation" : "relu" ,
        "head" : { "width" : 1 } ,
        "hidden" : [ { "width" : 3 } ] ,
        "input_width" : 2 ,
        "schema_version" : 1 ,
        "model_type" : "ia-mlp"
    }"#;
    let state = load(
        &StateBuilder::new(spec.clone())
            .set_meta("ia.spec", reordered)
            .build(),
        "spec-reordered",
        &permissive_policy(),
        &spec,
    )
    .expect("key order is not semantic");
    assert_eq!(state.step, 42);
}

#[test]
fn malformed_declared_spec_is_not_a_mismatch() {
    let spec = spec(2, &[3], "relu");
    for (tag, declared) in [
        ("spec-junk", "not json at all"),
        ("spec-bert", r#"{"model_type":"bert","schema_version":1}"#),
        ("spec-empty", ""),
    ] {
        let error = expect_error(
            &StateBuilder::new(spec.clone())
                .set_meta("ia.spec", declared)
                .build(),
            tag,
            &permissive_policy(),
            &spec,
        );
        assert!(
            matches!(error, OptimizerStateError::MalformedSpecMetadata { .. }),
            "a malformed declared spec is its own typed error, not a mismatch ({tag}): {error:?}"
        );
        assert_bounded(&error);
    }
}

#[test]
fn malformed_declared_spec_diagnostic_is_bounded() {
    let spec = spec(2, &[3], "relu");
    // Legal JSON, illegal spec: the activation string is the bad value and it
    // is 100 KB long — the MlpSpec parser quotes it in its own detail.
    let bad = json!({
        "model_type": "ia-mlp",
        "schema_version": 1,
        "input_width": 2,
        "hidden": [{"width": 3}],
        "head": {"width": 1},
        "hidden_activation": "a".repeat(100_000),
    })
    .to_string();
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta("ia.spec", &bad)
            .build(),
        "spec-huge-value",
        &permissive_policy(),
        &spec,
    );
    assert!(
        matches!(error, OptimizerStateError::MalformedSpecMetadata { .. }),
        "typed as a malformed spec: {error:?}"
    );
    assert_bounded(&error);
}

// ── The bounded-excerpt helper itself ─────────────────────────────

#[test]
fn bounded_excerpt_passes_short_printable_input_through() {
    assert_eq!(bounded_excerpt(""), "");
    assert_eq!(bounded_excerpt("adamw"), "adamw");
    assert_eq!(bounded_excerpt("42"), "42");
}

#[test]
fn bounded_excerpt_truncates_at_the_cap_and_stamps_the_true_length() {
    let at_cap = "x".repeat(MAX_DIAGNOSTIC_EXCERPT_BYTES);
    assert_eq!(
        bounded_excerpt(&at_cap),
        at_cap,
        "input exactly at the cap is not truncated and is not length-stamped"
    );

    let above = "x".repeat(MAX_DIAGNOSTIC_EXCERPT_BYTES + 1);
    let excerpt = bounded_excerpt(&above);
    assert!(
        excerpt.ends_with(&format!("... ({} bytes)", above.len())),
        "true byte length is stamped: {excerpt}"
    );
    assert!(
        excerpt.starts_with(&at_cap),
        "the leading bytes are kept verbatim: {excerpt}"
    );
}

#[test]
fn bounded_excerpt_never_splits_a_multibyte_char() {
    // 2 bytes per char, an odd cap → a naive &text[..cap] would panic.
    let text = "é".repeat(200);
    let excerpt = bounded_excerpt(&text);
    assert!(
        excerpt.is_char_boundary(excerpt.len()),
        "valid UTF-8 by construction"
    );
    let kept = excerpt
        .split_once("...")
        .map_or(excerpt.as_str(), |(head, _)| head);
    assert_eq!(
        kept.len() % 2,
        0,
        "the kept prefix is a whole number of 2-byte chars: {kept:?}"
    );
    assert!(excerpt.ends_with("(400 bytes)"), "{excerpt}");
}

#[test]
fn bounded_excerpt_escapes_control_characters() {
    let excerpt = bounded_excerpt("a\nb\tc\u{0}");
    assert!(!excerpt.contains('\n'), "{excerpt:?}");
    assert!(!excerpt.contains('\t'), "{excerpt:?}");
    assert!(!excerpt.contains('\u{0}'), "{excerpt:?}");
    assert!(excerpt.starts_with("a\\nb"), "{excerpt:?}");
}

#[test]
fn shape_excerpt_caps_the_rank_and_stamps_the_true_rank() {
    assert_eq!(shape_excerpt(&[]), "[]");
    assert_eq!(shape_excerpt(&[3]), "[3]");
    assert_eq!(shape_excerpt(&[3, 2]), "[3, 2]");
    assert_eq!(
        shape_excerpt(&[1; MAX_DIAGNOSTIC_SHAPE_DIMS]),
        format!("[{}]", ["1"; MAX_DIAGNOSTIC_SHAPE_DIMS].join(", ")),
        "a shape at the cap renders fully, with no rank stamp"
    );
    let long = shape_excerpt(&vec![1; 100_000]);
    assert!(
        long.ends_with("(100000 dims)"),
        "the true rank is stamped: {long}"
    );
    assert!(
        long.len() < 256,
        "bounded rendering regardless of rank: {} bytes",
        long.len()
    );
}

// ── Round 2 review: PartialParameters name-list bound (P2) ────────
//
// `MlpSpec`'s fields are public, so the "spec-grammar-bounded" argument only
// covers parse-valid specs: a hand-built 10,000-layer spec is legal input to
// the public API and must not be able to inflate a diagnostic. The invariant
// is provenance-free: NO constructor of `OptimizerStateError` may produce an
// unbounded message, whatever built the spec.

#[test]
fn partial_parameters_diagnostic_is_bounded_for_hand_built_specs() {
    let layers = 10_000;
    let spec = MlpSpec {
        input_width: 1,
        hidden: (0..layers).map(|_| MlpLayerSpec { width: 1 }).collect(),
        head: MlpLayerSpec { width: 1 },
        hidden_activation: Activation::Relu,
    };
    // 2 * 10_000 + 2 parameters; complete moments for all of them, plus one
    // lone parameter tensor -> 20_001 missing names to render.
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            // No `ia.spec`: a hand-built spec is not a legal *document*, so
            // declaring it would (correctly) fail as MalformedSpecMetadata
            // first. The missing-name list is the code path under test.
            .remove_meta("ia.spec")
            .set_tensor("head.bias", Dtype::F32, vec![1], f32_bytes(1, 0.0))
            .build(),
        "many-layers",
        &permissive_policy(),
        &spec,
    );
    assert!(
        matches!(error, OptimizerStateError::PartialParameters { .. }),
        "expected PartialParameters, got a different variant"
    );
    assert_bounded(&error);
    let message = error.to_string();
    assert!(
        message.contains("found 1 of 20002"),
        "the true parameter count is stamped: {message}"
    );
    assert!(
        message.contains("19997 more"),
        "the true remainder of the capped name list is stamped: {message}"
    );
}

#[test]
fn name_list_excerpt_caps_entries_and_stamps_the_remainder() {
    assert_eq!(name_list_excerpt(&[]), "");
    assert_eq!(
        name_list_excerpt(&["a.bias", "a.weight"]),
        "a.bias, a.weight",
        "a short list renders in full, with no remainder stamp"
    );
    assert_eq!(
        name_list_excerpt(&["n0", "n1", "n2", "n3"]),
        "n0, n1, n2, n3",
        "a list at the cap renders fully"
    );
    let many: Vec<String> = (0..1000).map(|i| format!("hidden.{i}.weight")).collect();
    let refs: Vec<&str> = many.iter().map(String::as_str).collect();
    let rendered = name_list_excerpt(&refs);
    assert_eq!(
        rendered,
        "hidden.0.weight, hidden.1.weight, hidden.2.weight, hidden.3.weight, ... and 996 more",
        "the true remainder is stamped"
    );
    assert!(
        rendered.len() < 512,
        "bounded regardless of list length: {} bytes",
        rendered.len()
    );
}

#[test]
fn name_list_excerpt_bounds_each_name() {
    let huge = "n".repeat(100_000);
    let rendered = name_list_excerpt(&[huge.as_str()]);
    assert!(rendered.contains("(100000 bytes)"), "{rendered}");
    assert!(rendered.len() < 512, "{} bytes", rendered.len());
}

// ── Issue #23: the Checkpoint passthrough is bounded too ───────────
//
// PR #22 bounded every convention-own variant; the S5 passthrough
// (`OptimizerStateError::Checkpoint`) was reported there and deferred to
// this slice. These controls drive `load_optimizer_state` end-to-end with a
// ~100 KB adversarial input at the untrusted-text producers named below and
// assert the same invariant the convention-own variants already carry: the
// rendered diagnostic is small, one line, and stamps the true length. All
// but the header-parse guard — which passed on the pre-#23 tree too, a
// `Value` parse echoing no key — FAILED there (the passthrough quoted its
// input verbatim); all pass once the checkpoint-side constructors bound
// their text.

/// Rewrite (or add) one entry of a built artifact's safetensors header,
/// leaving the data section in place — for adversarial headers S1 rejects
/// before any convention code runs (dtype strings, unknown fields, non-string
/// metadata values).
fn with_header_entry(bytes: &[u8], name: &str, entry: Value) -> Vec<u8> {
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("prefix")) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).expect("header");
    header[name] = entry;
    let header_bytes = serde_json::to_vec(&header).expect("reserialize");
    let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&bytes[8 + header_len..]);
    out
}

/// Set one `__metadata__` entry of a built artifact to an arbitrary JSON
/// value (for non-string metadata, which S1 rejects).
fn with_metadata_value(bytes: &[u8], key: &str, value: Value) -> Vec<u8> {
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("prefix")) as usize;
    let mut header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).expect("header");
    header["__metadata__"][key] = value;
    let header_bytes = serde_json::to_vec(&header).expect("reserialize");
    let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&bytes[8 + header_len..]);
    out
}

/// Assert the full #23 diagnostic contract on a passthrough error whose
/// untrusted input was `true_len` bytes: bounded, one line, and stamped with
/// the TRUE input length (which may include a prefix such as `ia.`).
fn assert_checkpoint_diagnostic_bounded(error: &OptimizerStateError, true_len: usize) {
    assert!(
        matches!(error, OptimizerStateError::Checkpoint(_)),
        "the finding is about the passthrough; got {error:?}"
    );
    assert_bounded(error);
    let message = error.to_string();
    assert!(
        !message.contains(['\n', '\r']),
        "a diagnostic is one line — control characters are escaped: {}",
        message.chars().take(160).collect::<String>()
    );
    assert!(
        message.contains(&format!("({true_len} bytes)")),
        "the true input length ({true_len}) is stamped: {}",
        message.chars().take(160).collect::<String>()
    );
}

#[test]
fn issue23_unknown_ia_metadata_key_is_bounded_through_the_passthrough() {
    // The issue's headline vector: `UnknownIaMetadata { key }` built with
    // `key.clone()` from a ~100 KB `ia.*` metadata key.
    let spec = spec(2, &[3], "relu");
    let huge_key = format!("ia.{}", "k".repeat(100_000));
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(&huge_key, "v")
            .build(),
        "i23-unknown-key",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::UnknownIaMetadata { .. })
    ));
    assert_checkpoint_diagnostic_bounded(&error, huge_key.len());
}

#[test]
fn issue23_invalid_dtype_tensor_name_is_bounded_through_the_passthrough() {
    // S1 `InvalidDtype { tensor, dtype }` quoted the tensor name verbatim.
    // `InvalidDtype` fires only inside S1's parse, for an UNRECOGNIZED dtype
    // string — a recognized non-F32 dtype on an unknown name is routed to the
    // convention's own (already bounded) `UnexpectedTensor`. So both the
    // name and the dtype are written straight into the header.
    let spec = spec(2, &[3], "relu");
    let huge_name = "t".repeat(100_000);
    let error = expect_error(
        &with_header_entry(
            &StateBuilder::new(spec.clone()).build(),
            &huge_name,
            json!({ "dtype": "NOT_A_DTYPE", "shape": [1], "data_offsets": [0, 0] }),
        ),
        "i23-invalid-dtype-name",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::InvalidDtype { .. })
    ));
    assert_checkpoint_diagnostic_bounded(&error, huge_name.len());
}

#[test]
fn issue23_invalid_dtype_value_is_bounded_through_the_passthrough() {
    // The `dtype` field is untrusted text of its own (a hand-written header
    // can put any string there); it is escaped and bounded independently of
    // the tensor name.
    let spec = spec(2, &[3], "relu");
    let huge_dtype = "D".repeat(100_000);
    let error = expect_error(
        &with_header_entry(
            &StateBuilder::new(spec.clone()).build(),
            "head.bias.adamw.m",
            json!({ "dtype": huge_dtype, "shape": [1], "data_offsets": [0, 4] }),
        ),
        "i23-invalid-dtype-value",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::InvalidDtype { .. })
    ));
    assert_checkpoint_diagnostic_bounded(&error, huge_dtype.len());
}

#[test]
fn issue23_tensor_info_reason_is_bounded_through_the_passthrough() {
    // S1 `InvalidTensorInfo { tensor, reason }`: the `reason` quotes an
    // untrusted field key (`unknown field '{key}'`).
    let spec = spec(2, &[3], "relu");
    let huge_field = "f".repeat(100_000);
    let error = expect_error(
        &with_header_entry(
            &StateBuilder::new(spec.clone()).build(),
            "head.bias.adamw.m",
            json!({ "dtype": "F32", "shape": [1], "data_offsets": [0, 4], &huge_field: 0 }),
        ),
        "i23-tensor-info",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::InvalidTensorInfo { .. })
    ));
    assert_checkpoint_diagnostic_bounded(&error, huge_field.len());
}

#[test]
fn issue23_metadata_reason_is_bounded_through_the_passthrough() {
    // S1 `InvalidMetadata { reason }`: `__metadata__[{k}] must be a string`
    // quotes the metadata key.
    let spec = spec(2, &[3], "relu");
    let huge_key = "m".repeat(100_000);
    let error = expect_error(
        &with_metadata_value(
            &StateBuilder::new(spec.clone()).build(),
            &huge_key,
            json!(7),
        ),
        "i23-metadata-reason",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::InvalidMetadata { .. })
    ));
    assert_checkpoint_diagnostic_bounded(&error, huge_key.len());
}

#[test]
fn issue23_overlapping_tensor_names_are_bounded_through_the_passthrough() {
    // S1 `OverlappingTensors { first, second }` used to quote BOTH names
    // verbatim; each is a bounded excerpt now. A second tensor claiming a
    // span that overlaps a first one makes S1 reject during parse — before
    // any convention code — with the second one's name in `second` and the
    // first one's in `first`.
    //
    // PR #25 round 1 (P2): the first version only exercised `second` — a
    // reverted `first` bound survived. ASYMMETRIC fixture: two DIFFERENT
    // long names (`f…` at [0,4), `s…` at [2,6)) in a header that holds
    // nothing else, so each field carries its own witness, and BOTH fields
    // are asserted to be bounded and to carry their own true length. Both
    // names have the same length; only the letter tells them apart.
    let spec = spec(2, &[3], "relu");
    let first = "f".repeat(100_000);
    let second = "s".repeat(100_000);
    // A header with exactly three entries: these two, first at [0,4), second
    // at [2,6), and an empty `__metadata__`.
    let header = json!({
        &first: { "dtype": "F32", "shape": [1], "data_offsets": [0, 4] },
        &second: { "dtype": "F32", "shape": [1], "data_offsets": [2, 6] },
        "__metadata__": {},
    });
    let header_bytes = serde_json::to_vec(&header).expect("serialize");
    let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&[0u8; 8]);
    let error = expect_error(&out, "i23-overlap", &permissive_policy(), &spec);
    let (f, s) = match error {
        OptimizerStateError::Checkpoint(KatakuriError::OverlappingTensors {
            first,
            second,
            ..
        }) => (first, second),
        other => panic!("expected OverlappingTensors, got {other:?}"),
    };
    for (label, field, len) in [("first", &f, first.len()), ("second", &s, second.len())] {
        assert!(
            field.len() <= MAX_DIAGNOSTIC_BYTES,
            "{label} is {} bytes",
            field.len()
        );
        assert!(
            field.contains(&format!("({len} bytes)")),
            "{label} stamps its own true length: {field:?}"
        );
        assert!(
            field.starts_with(label.chars().next().unwrap()),
            "{label} is the right name: {field:?}"
        );
    }
}

#[test]
fn issue23_header_parse_detail_is_bounded_through_the_passthrough() {
    // S1 `HeaderParse { detail }` carries serde_json's error text. On the
    // `Value` parse path that text echoes the input only through serde's
    // private keys, as one bounded scalar literal or a category — 114 bytes
    // at the very most: a 20-digit integer, and position digits summing to
    // at most 16 (serde_json counts the line and the column in input bytes;
    // the longest sample before that bound was built was 105) — so this
    // control is GREEN on the baseline and is a GUARD, not a RED test. It is
    // a guard on the FINAL SIZE, not a detector of the parse target: the
    // typed-target path (`deny_unknown_fields`) DOES echo input (a 100,054
    // byte error for a 100 KB key); the producer bounds its `detail` to 256
    // bytes, so the whole `Display` is 282, a 26-byte prefix included — and
    // this test stays green on a typed struct too. It checks two things —
    // that the passthrough carries a `HeaderParse` error, and that its
    // final rendering is within the cap — and cannot see the parse target.
    // With that bound bypassed as well, the same error is a 100,080-byte
    // `Display`, and the size check is what turns red; a different variant
    // carrying the same bounded detail (`__metadata__ invalid: …`, 58 bytes
    // where the control's is 62) turns it red on the variant check. (PR #25
    // round 9, P2: this said a move to a typed struct is what would turn it
    // red; round 10, P2: that it sees "the final size and nothing else".)
    let spec = spec(2, &[3], "relu");
    let garbage = "g".repeat(100_000);
    let header_bytes = format!("{{\"{garbage}\"}}").into_bytes();
    let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header_bytes);
    let error = expect_error(&out, "i23-header-parse", &permissive_policy(), &spec);
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::HeaderParse { .. })
    ));
    assert_bounded(&error);
}

// ── Round 1 review (PR #25): the exhaustive-index controls ─────────
//
// Round 1 found five producer classes the first pass missed. Each control
// below was RED at 05d33ce (the r1 HEAD) and is named for its class — all
// but `r1_valid_digests_and_absent_render_unchanged_in_a_mismatch`, which
// was green there and guards the other direction. The
// r1 evidence directory (/tmp/katakuri-pr25-r1.*/witness) holds the probes
// these are ported from.

#[test]
fn r1_non_object_metadata_value_is_not_serialized_into_the_reason() {
    // `__metadata__ must be an object, got {entry}` printed the WHOLE Value.
    let spec = spec(2, &[3], "relu");
    let huge = "x".repeat(100_000);
    // `__metadata__` itself is replaced by a huge STRING (the reviewer's r1
    // probe shape) — `with_metadata_value` can only edit inside the object.
    let error = expect_error(
        &with_header_entry(
            &StateBuilder::new(spec.clone()).build(),
            "__metadata__",
            json!(huge),
        ),
        "r1-meta-object",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::InvalidMetadata { .. })
    ));
    assert_bounded(&error);
}

#[test]
fn r1_non_object_tensor_entry_is_not_serialized_into_the_reason() {
    let spec = spec(2, &[3], "relu");
    let huge = "w".repeat(100_000);
    let error = expect_error(
        &with_header_entry(&StateBuilder::new(spec.clone()).build(), "w", json!(huge)),
        "r1-entry-object",
        &permissive_policy(),
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::InvalidTensorInfo { .. })
    ));
    assert_bounded(&error);
}

#[test]
fn r1_oversized_declared_model_hash_is_bounded_in_the_mismatch() {
    let spec = spec(2, &[3], "relu");
    let mut policy = strict_policy();
    policy.verify_model_hash = true;
    policy.verify_schema_hash = false;
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_MODEL_HASH, &"x".repeat(100_000))
            .build(),
        "r1-model-hash",
        &policy,
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::ModelHashMismatch { .. })
    ));
    assert_bounded(&error);
}

#[test]
fn r1_oversized_declared_schema_hash_is_bounded_in_the_mismatch() {
    let spec = spec(2, &[3], "relu");
    let mut policy = strict_policy();
    policy.verify_schema_hash = true;
    policy.verify_model_hash = false;
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_SCHEMA_HASH, &"x".repeat(100_000))
            .build(),
        "r1-schema-hash",
        &policy,
        &spec,
    );
    assert!(matches!(
        error,
        OptimizerStateError::Checkpoint(KatakuriError::SchemaHashMismatch { .. })
    ));
    assert_bounded(&error);
}

#[test]
fn r1_valid_digests_and_absent_render_unchanged_in_a_mismatch() {
    // The bound must not alter the legitimate shapes: a real 64-hex digest
    // and "<absent>" pass through the declared side verbatim.
    let spec = spec(2, &[3], "relu");
    let mut policy = strict_policy();
    policy.verify_model_hash = true;
    policy.verify_schema_hash = false;
    let good = "a".repeat(64);
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_MODEL_HASH, &good)
            .build(),
        "r1-good-hash",
        &policy,
        &spec,
    );
    let msg = error.to_string();
    assert!(msg.contains(&format!("declared {good},")), "{msg}");
    let absent = expect_error(
        &StateBuilder::new(spec.clone())
            .remove_meta(META_MODEL_HASH)
            .build(),
        "r1-absent-hash",
        &policy,
        &spec,
    );
    assert!(
        absent.to_string().contains("declared <absent>,"),
        "{absent}"
    );
}

#[test]
fn r1_oversized_caller_path_is_bounded_in_io_and_policy_errors() {
    // The path is the CALLER's, not the file's — still untrusted text as far
    // as the diagnostic is concerned. No filesystem takes a 100 KB path
    // (Linux caps the whole path at PATH_MAX, 4096, and each component at
    // NAME_MAX, 255), so this one is refused by the OS before the crate
    // reads a byte — which is the `CheckpointIo` case. (Round 10, P2: this
    // said a 100 KB path is legal, with PATH_MAX for a per-component limit.)
    let spec = spec(2, &[3], "relu");
    let dir = temp_dir("r1-path");
    let path = dir.join("p".repeat(100_000));
    // A path the OS refuses → CheckpointIo under either policy: at the
    // open under the permissive policy, before it under the strict one.
    let io = load_optimizer_state(&path, &permissive_policy(), &spec)
        .expect_err("nonexistent path must fail");
    assert!(matches!(
        io,
        OptimizerStateError::Checkpoint(KatakuriError::CheckpointIo { .. })
    ));
    assert_bounded(&io);
    // A directory with regular_file_only → CheckpointNotRegularFile, on a
    // path longer than the cap, so that variant's rendering is checked on
    // an oversized path too.
    //
    // Which producer that reaches: the PRE-OPEN `ensure_regular_file`
    // (`symlink_metadata` sees a directory) — and no other. The post-open
    // re-check (the TOCTOU branch in `src/checkpoint.rs`) is a separate site
    // that is reached only by winning a race; this test does not reach it
    // and does not assert it — reverting the bound there leaves every test
    // green. (PR #25 round 9, P2: this said the oversized directory covered
    // that producer.)
    //
    // The path is sized against the budget this run actually has. Each
    // COMPONENT is capped by the OS (NAME_MAX = 255 on Linux), so a long
    // directory path is built from short ones (`./././…`, two bytes each);
    // the TOTAL is capped too (PATH_MAX = 4096), and the temporary
    // directory itself uses part of it — a temporary root of 1,836 bytes is
    // legal on Linux, and already over the cap. So the path is the SMALLEST
    // one over the cap
    // that still names this directory: no such component at all when the
    // directory is over it already, else just enough of them. If even that
    // is refused for its length, the directory case is skipped, and says so. (PR #25 round 10, P2: a fixed 1,200 components assumed a
    // short temporary root. Round 11, P2: "just enough" was one component
    // more than needed, and on a 4,052-byte TMPDIR — whose own directory,
    // 4,094 bytes, was usable — it skipped.)
    let policy = strict_policy();
    let mut long_dir = dir.clone();
    let components = 1025usize.saturating_sub(dir.as_os_str().len()).div_ceil(2);
    for _ in 0..components {
        long_dir = long_dir.join(".");
    }
    assert!(
        long_dir.as_os_str().len() > 1024,
        "path must exceed the cap"
    );
    let resolved = std::fs::symlink_metadata(&long_dir);
    #[cfg(unix)]
    if let Err(refused) = &resolved {
        // Refused for its LENGTH, and for nothing else: the directory
        // resolves and is SEARCHABLE — `access(2)` with `X_OK` on the
        // directory's OWN spelling says so — and the refusal is the OS's own
        // "file name too long" code. Anything else fails this test. (PR #25
        // round 12, P2: the two refusals were only compared with each other,
        // and a directory the process cannot search — created with mode
        // 0666 under `umask 0111` — made both fail alike, with `EACCES`.
        // Round 13, P2: the searchability check looked up a child of the
        // directory, which lengthens the spelling by two bytes, and a
        // directory within two bytes of the platform's limit — 4,094 or
        // 4,095 bytes on Linux — failed here instead of skipping; a check
        // on the directory itself adds nothing.) Neither check needs
        // `io::ErrorKind::InvalidFilename`, which is newer than this
        // crate's MSRV (round 11, P2); `libc` is a dependency of the
        // `digest` feature on Unix.
        assert!(
            std::fs::symlink_metadata(&dir).is_ok(),
            "the directory exists; only the length of a longer spelling of it can be refused"
        );
        let cdir = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(dir.as_os_str()))
            .expect("a temporary path holds no NUL");
        assert_eq!(
            unsafe { libc::access(cdir.as_ptr(), libc::X_OK) },
            0,
            "the directory must be searchable, or its long spelling is refused for another reason: {}",
            std::io::Error::last_os_error()
        );
        assert_eq!(
            refused.raw_os_error(),
            Some(libc::ENAMETOOLONG),
            "refused as too long, not for another reason: {refused}"
        );
        eprintln!(
            "skipping the oversized-directory case: this platform's path limit \
             leaves no room above the cap ({refused})"
        );
        return;
    }
    // Off Unix no code is named here, so a refusal is not classified: it
    // fails the test rather than skipping the case.
    #[cfg(not(unix))]
    resolved
        .expect("the oversized-directory case needs a Unix path limit; this spelling must resolve");
    let nrf_src = long_dir.clone();
    let nrf = load_optimizer_state(&nrf_src, &policy, &spec).expect_err("long dir must fail");
    assert!(matches!(
        nrf,
        OptimizerStateError::Checkpoint(KatakuriError::CheckpointNotRegularFile { .. })
    ));
    assert_bounded(&nrf);
    // The post-open re-check is reached when the pre-open check PASSES and
    // the opened descriptor is not a file — only by winning that race. It is
    // asserted nowhere: not here (see above), and not by
    // `symlinks_reject_under_the_regular_file_policy` in `tests/checkpoint.rs`
    // (that is the pre-open check again, on a short path). What IS asserted
    // is the helper both sites share, `path_excerpt` (`path_excerpt_*`), and
    // the pre-open site on an oversized path, above.
}

/// PR #25 round 4, P1: a path made of stray continuation bytes (invalid
/// UTF-8, not a character) through BOTH loaders — the optimizer passthrough
/// and `load_validated`. Unix-only: it builds a path from raw bytes.
#[cfg(unix)]
#[test]
fn r4_stray_continuation_path_is_bounded_through_both_loaders() {
    use std::os::unix::ffi::OsStrExt;
    let spec = spec(2, &[3], "relu");
    for byte in [0x80u8, 0xbf] {
        let path = PathBuf::from(std::ffi::OsStr::from_bytes(&vec![byte; 100_000]));
        let io = load_optimizer_state(&path, &strict_policy(), &spec)
            .expect_err("nonexistent path must fail");
        assert!(
            matches!(
                io,
                OptimizerStateError::Checkpoint(KatakuriError::CheckpointIo { .. })
            ),
            "0x{byte:02x}: {io:.200}"
        );
        assert_bounded(&io);
        let direct = katakuri::checkpoint::load_validated(&path, &strict_policy())
            .expect_err("nonexistent path must fail");
        assert!(
            matches!(direct, KatakuriError::CheckpointIo { .. }),
            "0x{byte:02x}"
        );
        let message = direct.to_string();
        assert!(
            message.len() <= MAX_DIAGNOSTIC_BYTES,
            "0x{byte:02x}: {} bytes",
            message.len()
        );
    }
}

/// PR #25 round 5, P2: a stray continuation byte AFTER a complete character.
/// The nominal cut is the stray byte; three backward steps landed inside the
/// valid character and split it. The reviewer's exact bytes — 😸, `0x80`,
/// then 63 `x` — through both loaders.
#[cfg(unix)]
#[test]
fn r5_stray_continuation_after_a_valid_character_through_both_loaders() {
    use std::os::unix::ffi::OsStrExt;
    let spec = spec(2, &[3], "relu");
    let mut raw = vec![0xF0, 0x9F, 0x98, 0xB8, 0x80];
    raw.extend(std::iter::repeat_n(b'x', 63));
    let path = PathBuf::from(std::ffi::OsStr::from_bytes(&raw));
    let texts = [
        load_optimizer_state(&path, &strict_policy(), &spec)
            .expect_err("nonexistent path must fail")
            .to_string(),
        katakuri::checkpoint::load_validated(&path, &strict_policy())
            .expect_err("nonexistent path must fail")
            .to_string(),
    ];
    // The stray byte alone is the kept head; the 😸 lies before the cut.
    let kept = format!("…\u{FFFD}{}", "x".repeat(63));
    for text in texts {
        assert!(text.contains(&format!("{kept} (68 bytes)")), "{text:.200}");
        assert!(
            !text.contains("\u{FFFD}\u{FFFD}"),
            "the valid character was split: {text:.200}"
        );
        assert!(text.len() <= MAX_DIAGNOSTIC_BYTES, "{}", text.len());
    }
}

// ── Round 2 review (PR #25): public helper rendered-byte budget ─────

#[test]
fn r2_name_list_excerpt_is_bounded_in_rendered_bytes() {
    // Budget = 1024 − 48 (reserved for the remainder clause; the widest
    // clause at these counts is 35) = 976 B. Each entry is a
    // bounded excerpt + 2 B per `, ` join.
    //
    // Four DISTINCT 64-byte control-char names (a 2-digit marker at offset
    // 60) each render as 60×`\u{1f}` + 2 digits + 2×`\u{1f}` = 374 chars:
    //   374 + (2 + 374) = 750 ≤ 976, a third needs 376 more → 1126 > 976.
    // Exactly two render; the remainder is exactly 2. The expected string is
    // built by escaping the names here, not by calling the code under test.
    let name = |i: usize| format!("{}{i:02}{}", "\u{1f}".repeat(60), "\u{1f}".repeat(2));
    let escaped = |s: &str| s.chars().flat_map(char::escape_debug).collect::<String>();
    let (n0, n1, n2, n3) = (name(0), name(1), name(2), name(3));
    assert_eq!(
        name_list_excerpt(&[&n0, &n1, &n2, &n3]),
        format!("{}, {}, ... and 2 more", escaped(&n0), escaped(&n1))
    );

    // Short names: the ENTRY cap binds first — 4 shown, the rest counted.
    let short: Vec<String> = (0..10).map(|i| format!("n{i}")).collect();
    let refs: Vec<&str> = short.iter().map(String::as_str).collect();
    assert_eq!(name_list_excerpt(&refs), "n0, n1, n2, n3, ... and 6 more");

    // A list that fits is unchanged — no remainder clause (the common case).
    assert_eq!(name_list_excerpt(&["a", "b"]), "a, b");
    assert_eq!(name_list_excerpt(&["a"]), "a");
}

// ── Round 2 review (PR #25): P3 — the stamped length is the ORIGINAL's ────

#[test]
fn r2_malformed_spec_stamp_reports_the_original_input_length_not_an_intermediate() {
    // model.rs bounds the offending value into MlpSpecParse.detail with its
    // true length; re-bounding that detail in optimizer.rs stamped the
    // INTERMEDIATE length instead of the original (100000) — 138 bytes for
    // this fixture's `model_type`, measured at 9277392; 165 is the
    // `hidden_activation` fixture's (round 13, P2: this said 165).
    let spec = spec(2, &[3], "relu");
    let mut bad = spec_json(2, &[3], "relu");
    bad["model_type"] = json!("x".repeat(100_000));
    let error = expect_error(
        &StateBuilder::new(spec.clone())
            .set_meta(META_SPEC, &bad.to_string())
            .build(),
        "r2-double-bound",
        &permissive_policy(),
        &spec,
    );
    let detail = match &error {
        OptimizerStateError::MalformedSpecMetadata { detail } => detail.clone(),
        other => panic!("expected MalformedSpecMetadata, got {other:?}"),
    };
    assert!(
        detail.contains("(100000 bytes)"),
        "ORIGINAL length: {detail}"
    );
    assert!(
        !detail.contains("(138 bytes)"),
        "no intermediate stamp: {detail}"
    );
}

// ── Rounds 2 + 4: twelve untrusted channels, through BOTH loaders ───────
//
// For each of the twelve channels listed below (an unrecognised `dtype` and
// an unknown tensor-field key are not among them: the `issue23_*` controls
// above take those), start from an artifact that is VALID FOR THAT LOADER,
// corrupt exactly one channel with a 100 KB payload,
// and assert (a) the variant that must fire and (b) the COMPLETE Display is
// within the cap and on one line. (PR #25 round 4, P2: the first version fed
// checkpoint-shaped fixtures to both loaders, so most optimizer calls failed
// for an unrelated missing `optimizer_state_version`, its "unknown key" did
// not start with `ia.`, and it asserted no variant.)

/// Re-encode a safetensors file after editing its header in place.
fn rewrite_header(bytes: &[u8], edit: impl FnOnce(&mut serde_json::Map<String, Value>)) -> Vec<u8> {
    let n = header_len(bytes);
    let mut header: serde_json::Map<String, Value> =
        serde_json::from_slice(&bytes[8..8 + n]).expect("header");
    edit(&mut header);
    let h = serde_json::to_vec(&header).expect("reserialize");
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&bytes[8 + n..]);
    out
}

fn header_len(bytes: &[u8]) -> usize {
    u64::from_le_bytes(bytes[..8].try_into().expect("prefix")) as usize
}

fn payload() -> String {
    "u".repeat(100_000)
}

fn first_tensor_key(header: &serde_json::Map<String, Value>) -> String {
    header
        .keys()
        .find(|k| k.as_str() != "__metadata__")
        .expect("a tensor entry")
        .clone()
}

fn set_meta(bytes: &[u8], key: &str, value: Value) -> Vec<u8> {
    rewrite_header(bytes, |h| {
        h.get_mut("__metadata__")
            .expect("metadata")
            .as_object_mut()
            .expect("string map")
            .insert(key.to_string(), value);
    })
}

fn not_json(bytes: &[u8]) -> Vec<u8> {
    let mut out = (100_000u64).to_le_bytes().to_vec();
    out.extend_from_slice(payload().as_bytes());
    out.extend_from_slice(&bytes[8 + header_len(bytes)..]);
    out
}
fn entry_not_object(bytes: &[u8]) -> Vec<u8> {
    rewrite_header(bytes, |h| {
        let k = first_tensor_key(h);
        h.insert(k, Value::String(payload()));
    })
}
fn tensor_renamed(bytes: &[u8]) -> Vec<u8> {
    rewrite_header(bytes, |h| {
        let k = first_tensor_key(h);
        let entry = h.remove(&k).expect("entry");
        h.insert(payload(), entry);
    })
}
fn extra_tensor(bytes: &[u8]) -> Vec<u8> {
    let end = bytes.len() - 8 - header_len(bytes);
    let mut out = rewrite_header(bytes, |h| {
        h.insert(
            payload(),
            json!({ "dtype": "F32", "shape": [1], "data_offsets": [end, end + 4] }),
        );
    });
    out.extend_from_slice(&0.0_f32.to_le_bytes());
    out
}

type Edits = fn(&[u8]) -> Vec<u8>;
type Ck = Option<fn(&KatakuriError) -> bool>;
type St = fn(&OptimizerStateError) -> bool;

/// The optimizer loader wraps every S5 failure in `Checkpoint(_)`.
fn passthrough(e: &OptimizerStateError, f: fn(&KatakuriError) -> bool) -> bool {
    matches!(e, OptimizerStateError::Checkpoint(k) if f(k))
}
const HEADER_PARSE: fn(&KatakuriError) -> bool = |e| matches!(e, KatakuriError::HeaderParse { .. });
const TENSOR_INFO: fn(&KatakuriError) -> bool =
    |e| matches!(e, KatakuriError::InvalidTensorInfo { .. });
const LAYOUT: fn(&KatakuriError) -> bool =
    |e| matches!(e, KatakuriError::WeightLayoutMismatch { .. });
const UNKNOWN_IA: fn(&KatakuriError) -> bool =
    |e| matches!(e, KatakuriError::UnknownIaMetadata { .. });
const BAD_METADATA: fn(&KatakuriError) -> bool =
    |e| matches!(e, KatakuriError::InvalidMetadata { .. });
const SPEC_PARSE: fn(&KatakuriError) -> bool = |e| matches!(e, KatakuriError::MlpSpecParse { .. });
const SCHEMA_HASH: fn(&KatakuriError) -> bool =
    |e| matches!(e, KatakuriError::SchemaHashMismatch { .. });
const MODEL_HASH: fn(&KatakuriError) -> bool =
    |e| matches!(e, KatakuriError::ModelHashMismatch { .. });

fn assert_one_line_within_cap(text: &str, label: &str) {
    assert!(
        text.len() <= MAX_DIAGNOSTIC_BYTES,
        "{label}: {} bytes:\n{}",
        text.len(),
        text.chars().take(400).collect::<String>()
    );
    assert!(
        !text.contains(['\n', '\r']),
        "{label}: spans lines:\n{}",
        text.chars().take(400).collect::<String>()
    );
}

#[test]
fn r4_every_untrusted_channel_fires_its_variant_and_is_bounded_through_both_loaders() {
    let spec = spec(2, &[3], "relu");
    let policy = strict_policy();
    // Baselines that are VALID for their loader — asserted, so a table built
    // on a bad baseline cannot pass vacuously.
    let ck: &[u8] = include_bytes!("fixtures/tiny-mlp.safetensors");
    let st = StateBuilder::new(spec.clone()).build();
    let ck_ok = katakuri::checkpoint::load_validated(&write_temp("r4-base-ck", ck), &policy)
        .expect("checkpoint baseline validates");
    drop(ck_ok);
    load(&st, "r4-base-st", &policy, &spec).expect("optimizer baseline validates");

    // (label, edit, expected from `load_validated` — None = accepted —,
    //  expected from the optimizer loader)
    let rows: Vec<(&str, Edits, Ck, St)> = vec![
        ("header is not JSON", not_json, Some(HEADER_PARSE), |e| {
            passthrough(e, HEADER_PARSE)
        }),
        (
            "tensor entry is a 100 KB string",
            entry_not_object,
            Some(TENSOR_INFO),
            |e| passthrough(e, TENSOR_INFO),
        ),
        (
            "tensor renamed to the payload",
            tensor_renamed,
            Some(LAYOUT),
            |e| matches!(e, OptimizerStateError::MissingMoment { .. }),
        ),
        (
            "extra tensor named with the payload",
            extra_tensor,
            Some(LAYOUT),
            |e| matches!(e, OptimizerStateError::UnexpectedTensor { .. }),
        ),
        (
            "unknown `ia.*` metadata key",
            |b| set_meta(b, &format!("ia.{}", payload()), json!("x")),
            Some(UNKNOWN_IA),
            |e| passthrough(e, UNKNOWN_IA),
        ),
        (
            "metadata value is not a string, under a 100 KB key",
            |b| set_meta(b, &payload(), json!(1)),
            Some(BAD_METADATA),
            |e| passthrough(e, BAD_METADATA),
        ),
        (
            "`ia.spec` is the payload",
            |b| set_meta(b, META_SPEC, json!(payload())),
            Some(SPEC_PARSE),
            |e| matches!(e, OptimizerStateError::MalformedSpecMetadata { .. }),
        ),
        (
            "`ia.schema-hash` is the payload",
            |b| set_meta(b, META_SCHEMA_HASH, json!(payload())),
            Some(SCHEMA_HASH),
            |e| passthrough(e, SCHEMA_HASH),
        ),
        (
            "`ia.model-hash` is the payload",
            |b| set_meta(b, META_MODEL_HASH, json!(payload())),
            Some(MODEL_HASH),
            |e| passthrough(e, MODEL_HASH),
        ),
        // The checkpoint loader tolerates these plain keys: nothing to bound.
        (
            "`step` is the payload",
            |b| set_meta(b, META_STEP, json!(payload())),
            None,
            |e| matches!(e, OptimizerStateError::MalformedMetadata { key, .. } if key == META_STEP),
        ),
        (
            "`optimizer` is the payload",
            |b| set_meta(b, META_OPTIMIZER, json!(payload())),
            None,
            |e| matches!(e, OptimizerStateError::UnsupportedOptimizer { .. }),
        ),
        (
            "`optimizer_state_version` is the payload",
            |b| set_meta(b, META_OPTIMIZER_STATE_VERSION, json!(payload())),
            None,
            |e| matches!(e, OptimizerStateError::MalformedMetadata { key, .. } if key == META_OPTIMIZER_STATE_VERSION),
        ),
    ];
    assert_eq!(rows.len(), 12, "the channel table is part of the claim");

    let mut fired = 0usize;
    for (label, edit, ck_expect, st_expect) in &rows {
        // Consumer 1: the validated loader, on the checkpoint baseline.
        let bytes = edit(ck);
        let path = write_temp("r4-channel-ck", &bytes);
        match (
            katakuri::checkpoint::load_validated(&path, &policy),
            ck_expect,
        ) {
            (Err(e), Some(want)) => {
                assert!(want(&e), "{label}: load_validated returned {e:.300}");
                assert_one_line_within_cap(&e.to_string(), label);
                fired += 1;
            }
            (Ok(_), None) => {}
            (Ok(ok), Some(_)) => {
                panic!("{label}: load_validated accepted a corrupt artifact: {ok:?}")
            }
            (Err(e), None) => {
                panic!("{label}: load_validated should tolerate this channel, got {e:.300}")
            }
        }

        // Consumer 2: the optimizer loader, on the optimizer baseline.
        let bytes = edit(&st);
        let e = load(&bytes, "r4-channel-st", &policy, &spec)
            .err()
            .unwrap_or_else(|| panic!("{label}: the optimizer loader accepted a corrupt artifact"));
        assert!(st_expect(&e), "{label}: optimizer loader returned {e:.300}");
        assert_one_line_within_cap(&e.to_string(), label);
        fired += 1;
    }
    // 12 optimizer rows + the 9 checkpoint rows that must reject.
    assert_eq!(fired, 21, "every row fired its own variant");
}
