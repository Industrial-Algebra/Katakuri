// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Validated checkpoint loading with an explicit trust policy (S5, wishlist
//! W2 — Amari Task 43).
//!
//! 0.1.0's [`SafeTensors::parse`] takes `&[u8]` and is deliberately
//! value-blind: it validates layout, never values. This module is the
//! **scoped and named reversal**: [`load_validated`] opens a file, applies an
//! explicit [`TrustPolicy`], parses through S1 unchanged, and finally may scan
//! values for nonfinite elements. `parse` itself stays value-blind.
//!
//! Feature gates: `std` (file I/O) **and** `digest` (schema/model hash
//! verification). Spec and manifest *types* build without either
//! ([`crate::model::MlpSpec`], [`crate::manifest::TensorManifest`]).
//!
//! # Pipeline (ordered, failure is total)
//!
//! 1. **Regular-file check** (`regular_file_only`): the path must resolve to a
//!    regular file. Symlinks, FIFOs, devices, and directories reject;
//!    hardlinks are regular files and are accepted. Enforced with
//!    `symlink_metadata` + `O_NOFOLLOW` (Unix) + `fstat` on the opened
//!    descriptor.
//! 2. **Byte cap** (`byte_cap`): a file larger than the cap rejects before any
//!    parse work.
//! 3. **Read** the bytes.
//! 4. **S1 parse** — value-blind, full safetensors validation.
//! 5. **Metadata convention** (§5.5): `ia.spec` must be present; the
//!    `ia.provenance.training-data` length bound applies; unknown `ia.*` keys
//!    reject.
//! 6. **Spec** — `ia.spec` parses as an [`MlpSpec`] (strict `ia-mlp`
//!    grammar).
//! 7. **Shape/schema agreement** — the tensor set must equal
//!    [`MlpSpec::expected_tensors`] (names, shapes, dtype F32), with no
//!    unexpected tensors.
//! 8. **Hashes** (`verify_schema_hash`, `verify_model_hash`), before the value
//!    scan: a tampered file reports a hash mismatch, not a value diagnostic.
//! 9. **Nonfinite scan** (`reject_nonfinite`): NaN / ±Infinity in any F32
//!    tensor rejects. Subnormals are finite and are kept — they are legal f32
//!    values; whether they are acceptable is the compute layer's question.
//! 10. **Manifest assembly** in canonical order.
//!
//! No partial load is ever returned: every step either yields the full
//! [`ValidatedCheckpoint`] or an error.
//!
//! [`SafeTensors::parse`]: crate::safetensors::SafeTensors::parse
//! [`MlpSpec::expected_tensors`]: crate::model::MlpSpec::expected_tensors

use crate::digest::artifact_sha256;
use crate::error::{
    KatakuriError, MAX_DIAGNOSTIC_EXCERPT_BYTES, NonfiniteKind, bounded_excerpt, shape_excerpt,
};
use crate::manifest::{
    DeterminismPolicy, ManifestDtype, ManifestEntry, ManifestLayout, TensorManifest,
};
use crate::model::MlpSpec;
use crate::safetensors::{Dtype, SafeTensors};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// `__metadata__` key carrying the [`MlpSpec`] JSON itself.
pub const META_SPEC: &str = "ia.spec";

/// `__metadata__` key carrying the sha256 of the spec's canonical JSON
/// ([`MlpSpec::canonical_json`]).
pub const META_SCHEMA_HASH: &str = "ia.schema-hash";

/// `__metadata__` key carrying the sha256 of the safetensors data section.
pub const META_MODEL_HASH: &str = "ia.model-hash";

/// `__metadata__` key Amari binds its replay/training-data hashes to
/// (free-form string, bounded to `1 ..= 4096` bytes).
pub const META_TRAINING_DATA: &str = "ia.provenance.training-data";

/// The `ia.` metadata namespace: keys outside the S5 convention reject.
const IA_PREFIX: &str = "ia.";

/// Largest accepted `ia.provenance.training-data` value, in bytes.
const MAX_PROVENANCE_BYTES: usize = 4096;

/// Trust policy for checkpoint loading (Amari Task 43). Every field is an
/// explicit choice; nothing is silently on.
#[derive(Clone, Debug)]
pub struct TrustPolicy {
    /// Reject unless the path resolves to a regular file (no symlinks, no
    /// FIFOs, no devices). Implemented via `symlink_metadata` + `O_NOFOLLOW`
    /// on Unix (plus `fstat` on the opened descriptor), and plain metadata
    /// elsewhere. Hardlinks are regular files and are accepted.
    pub regular_file_only: bool,
    /// Reject files larger than this many bytes. Checked before reading; the
    /// read itself is bounded by the same cap.
    pub byte_cap: u64,
    /// Verify `__metadata__["ia.schema-hash"]` (the sha256 of the parsed
    /// spec's canonical JSON) against the parsed spec.
    pub verify_schema_hash: bool,
    /// Verify `__metadata__["ia.model-hash"]` (the sha256 of the safetensors
    /// data section) against the file's data bytes.
    pub verify_model_hash: bool,
    /// **Scan values**: reject NaN / ±Infinity in any F32 tensor.
    ///
    /// This is the deliberate, scoped reversal of S1's "values never
    /// inspected": `parse` stays value-blind; this seam scans, because
    /// Amari's ordering decisions must never see nonfinite scores propagate
    /// (wishlist W3). Subnormals are finite and are KEPT — they are legal
    /// f32 values, and whether the compute layer tolerates them is its
    /// question, not the loader's.
    pub reject_nonfinite: bool,
}

/// A tensor's canonical name, dtype, shape, and raw little-endian element
/// bytes — an owned counterpart of S1's borrowed
/// [`Tensor`](crate::safetensors::Tensor) view, so a [`ValidatedCheckpoint`]
/// owns its data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedTensor {
    /// Canonical parameter name (`"hidden.0.weight"`, `"head.bias"`, …).
    pub name: String,
    /// Element type (F32 for every tensor the loader accepts).
    pub dtype: Dtype,
    /// Shape in row-major dimension order.
    pub shape: Vec<usize>,
    /// Raw element bytes, little-endian, no padding.
    pub data: Vec<u8>,
}

/// A fully validated checkpoint: spec, layout manifest, metadata, and tensors
/// in canonical order.
#[derive(Clone, Debug)]
pub struct ValidatedCheckpoint {
    /// The architecture spec parsed from `__metadata__["ia.spec"]`.
    pub spec: MlpSpec,
    /// The typed layout manifest, entries in canonical parameter order.
    pub manifest: TensorManifest,
    /// The full `__metadata__` string map, provenance included.
    pub metadata: BTreeMap<String, String>,
    /// Parsed tensors in canonical parameter order (the manifest's order).
    /// The FILE's physical layout may differ — load honors offsets, it does
    /// not require canonical arrangement; canonical ordering is a property
    /// of this return value (and of [`ValidatedCheckpoint::canonical_data_bytes`]),
    /// not of the input bytes.
    pub tensors: Vec<ParsedTensor>,
}

impl ValidatedCheckpoint {
    /// The data section in canonical parameter order: every tensor's bytes,
    /// concatenated in [`TensorManifest::entries`] order.
    ///
    /// This — not the input file's physical data section — is the stable
    /// form: two checkpoints holding the same tensors in different physical
    /// layouts load to equal `canonical_data_bytes` (review r1, P2: the
    /// earlier "byte-identical round-trip" phrasing overstated the
    /// guarantee; the round trip is canonicalization, and this is its byte
    /// witness).
    #[must_use]
    pub fn canonical_data_bytes(&self) -> Vec<u8> {
        let total: u64 = self.manifest.entries.iter().map(|e| e.byte_len).sum();
        let mut out = Vec::with_capacity(usize::try_from(total).unwrap_or(0));
        for tensor in &self.tensors {
            out.extend_from_slice(&tensor.data);
        }
        out
    }
}

/// Compare the declared `ia.schema-hash` against the spec's canonical digest.
///
/// The comparison uses the FULL declared string — a truncated comparison would
/// let two different oversized declarations compare equal — and only the
/// rendered `expected` is a [`bounded_excerpt`] (PR #25 round 1, P1: a
/// 100 KB declared hash printed verbatim). A legitimate 64-hex digest and the
/// `<absent>` marker pass through unchanged. `actual` is this crate's own
/// 64-hex output and is never bounded.
pub(crate) fn verify_schema_hash(
    metadata: &BTreeMap<String, String>,
    spec: &MlpSpec,
) -> Result<(), KatakuriError> {
    let actual = artifact_sha256(spec.canonical_json().as_bytes());
    let expected = metadata
        .get(META_SCHEMA_HASH)
        .map_or("<absent>", String::as_str);
    if expected != actual {
        return Err(KatakuriError::SchemaHashMismatch {
            expected: bounded_excerpt(expected),
            actual,
        });
    }
    Ok(())
}

/// Compare the declared `ia.model-hash` against the data section's digest.
/// Same contract as [`verify_schema_hash`]: full comparison, bounded render.
pub(crate) fn verify_model_hash(
    metadata: &BTreeMap<String, String>,
    data: &[u8],
) -> Result<(), KatakuriError> {
    let actual = artifact_sha256(data);
    let expected = metadata
        .get(META_MODEL_HASH)
        .map_or("<absent>", String::as_str);
    if expected != actual {
        return Err(KatakuriError::ModelHashMismatch {
            expected: bounded_excerpt(expected),
            actual,
        });
    }
    Ok(())
}

/// Load a safetensors checkpoint and validate it against `policy`.
///
/// The ordered pipeline is documented at the module level; failure is total
/// (no partial loads). The returned tensors are in canonical parameter order,
/// matching [`TensorManifest::entries`].
///
/// # Errors
///
/// - [`KatakuriError::CheckpointIo`] — the path could not be opened or read.
/// - [`KatakuriError::CheckpointNotRegularFile`] — `regular_file_only` is set
///   and the path is a symlink, FIFO, device, or directory.
/// - [`KatakuriError::CheckpointTooLarge`] — the file exceeds `byte_cap`.
/// - Any [`KatakuriError`] from S1's parse (truncated file, bad header, …).
/// - [`KatakuriError::ProvenanceMalformed`] — `ia.spec` absent, or
///   `ia.provenance.training-data` outside `1 ..= 4096` bytes.
/// - [`KatakuriError::UnknownIaMetadata`] — an unrecognized `ia.*` key.
/// - [`KatakuriError::MlpSpecParse`] — `ia.spec` is not a valid `ia-mlp` spec.
/// - [`KatakuriError::WeightLayoutMismatch`] — the tensor set diverges from
///   `expected_tensors()` (missing / unexpected / wrong shape / wrong dtype).
/// - [`KatakuriError::SchemaHashMismatch`] / [`KatakuriError::ModelHashMismatch`]
///   — a declared digest is absent or does not match.
/// - [`KatakuriError::NonfiniteTensorValue`] — `reject_nonfinite` is set and
///   an F32 tensor holds NaN or ±Infinity.
pub fn load_validated(
    path: &Path,
    policy: &TrustPolicy,
) -> Result<ValidatedCheckpoint, KatakuriError> {
    let bytes = read_checkpoint(path, policy)?;
    let parsed = SafeTensors::parse(&bytes)?;
    let metadata = parsed.metadata().clone();

    check_metadata_convention(&metadata)?;

    let spec_json = metadata
        .get(META_SPEC)
        .ok_or_else(|| KatakuriError::ProvenanceMalformed {
            key: META_SPEC.to_string(),
        })?;
    let spec = MlpSpec::from_json(spec_json)?;

    validate_layout(&spec, &parsed)?;

    if policy.verify_schema_hash {
        verify_schema_hash(&metadata, &spec)?;
    }
    if policy.verify_model_hash {
        verify_model_hash(&metadata, data_section(&bytes)?)?;
    }

    if policy.reject_nonfinite {
        scan_nonfinite(&spec, &parsed)?;
    }

    let mut entries = Vec::with_capacity(2 + 2 * spec.hidden.len());
    let mut tensors = Vec::with_capacity(2 + 2 * spec.hidden.len());
    for (name, shape) in spec.expected_tensors() {
        let tensor = parsed.tensor(&name)?;
        let (start, end) = tensor.data_offsets();
        entries.push(ManifestEntry {
            name: name.clone(),
            // Parse-valid widths are `<= 16384`, so the narrowing cannot fail.
            shape: shape.iter().map(|&dim| dim as u32).collect(),
            byte_offset: start as u64,
            byte_len: (end - start) as u64,
        });
        tensors.push(ParsedTensor {
            name,
            dtype: tensor.dtype(),
            shape: tensor.shape().to_vec(),
            data: tensor.bytes().to_vec(),
        });
    }

    Ok(ValidatedCheckpoint {
        spec,
        manifest: TensorManifest {
            entries,
            dtype: ManifestDtype::F32,
            layout: ManifestLayout::RowMajorContiguous,
            determinism: DeterminismPolicy::pinned(),
        },
        metadata,
        tensors,
    })
}

/// Apply the trust policy's file checks and read the bytes.
pub(crate) fn read_checkpoint(path: &Path, policy: &TrustPolicy) -> Result<Vec<u8>, KatakuriError> {
    if policy.regular_file_only {
        ensure_regular_file(path)?;
    }
    let file = open_checkpoint(path, policy.regular_file_only)?;
    let meta = file
        .metadata()
        .map_err(|e| io_error(path, &e.to_string()))?;
    if policy.regular_file_only {
        // Re-check on the opened descriptor: the path could have been swapped
        // between the metadata check and the open. This branch is reachable
        // ONLY by winning that TOCTOU race, so it has no deterministic witness
        // (PR #25 round 2, P2): it shares `path_excerpt` with the two policy
        // sites that ARE mutation-killed; the bound is the provenance-free
        // invariant, not an observable behavior here.
        if !meta.file_type().is_file() {
            return Err(KatakuriError::CheckpointNotRegularFile {
                path: path_excerpt(path),
            });
        }
    }
    let size = meta.len();
    if size > policy.byte_cap {
        return Err(KatakuriError::CheckpointTooLarge {
            size,
            cap: policy.byte_cap,
        });
    }

    let mut bytes = Vec::new();
    // Read at most one byte past the cap: a file that grew after the metadata
    // check is caught by the length check below rather than silently
    // truncated into a possibly-valid shorter file.
    let read = file
        .take(policy.byte_cap.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| io_error(path, &e.to_string()))?;
    if read as u64 > policy.byte_cap {
        return Err(KatakuriError::CheckpointTooLarge {
            size: read as u64,
            cap: policy.byte_cap,
        });
    }
    Ok(bytes)
}

/// Render a caller-supplied path for a diagnostic (PR #25 rounds 1–2).
///
/// A path is untrusted text as far as a diagnostic is concerned. Contract:
///
/// - **Tail-biased.** A path's identifying part is its END (the file name);
///   the prefix is usually a volatile directory. When the path exceeds
///   [`MAX_DIAGNOSTIC_EXCERPT_BYTES`], the head is dropped and marked `…`.
/// - **Always escaped.** Control characters (a newline in a short path made
///   a two-line diagnostic — round 2, P1) are `escape_debug`-escaped in every
///   path, short or long.
/// - **Bounded decoding.** Work happens on the OS encoding
///   ([`std::os_str_bytes`]-style raw bytes via `as_encoded_bytes`); an
///   invalid-UTF-8 path is never `to_string_lossy`-decoded whole (a 100 KB
///   such path allocated 400 KB and misreported its length — round 2, P1).
///   Only the kept tail is decoded, lossily, at the end.
/// - **Start aligned by declared width — never by validation.** If the cut
///   falls on a continuation byte, the kept tail starts at the lead byte
///   that DECLARES it, when one lies at most 3 bytes back (so the kept tail
///   is at most `CAP + 3` bytes); whether that sequence is valid UTF-8 is
///   not checked — a truncated one (`E0 80` just before ASCII) is kept
///   together and decodes to replacement characters. A stray continuation
///   byte — one that follows a complete character, or exceeds the length its
///   lead byte declares — is not a character: the cut stays where it is, so
///   the valid character before it is neither split nor silently included.
/// - **Original length.** The stamp reports the path's ORIGINAL byte length,
///   not the decoded character count.
///
/// Filesystem operations keep the original `Path`; this is rendering only.
///
/// [`std::os_str_bytes`]: std::ffi::OsStr::as_encoded_bytes
fn path_excerpt(path: &Path) -> String {
    const CAP: usize = MAX_DIAGNOSTIC_EXCERPT_BYTES;
    let bytes = path.as_os_str().as_encoded_bytes();
    let true_len = bytes.len();
    if true_len <= CAP {
        // Short path: keep every character, still escape (one-line contract).
        let kept = String::from_utf8_lossy(bytes);
        return kept.chars().flat_map(char::escape_debug).collect();
    }
    // Long path: keep the LAST `CAP` bytes, and align the START to the lead
    // byte that declares the byte at the cut — by prefix class, not by
    // validating the sequence — and to nothing else. Nothing here requires
    // the tail to validate: whatever is invalid
    // inside it decodes lossily below — on ≤ `CAP + 3` bytes — so the
    // allocation is bounded by the cap, never by the path. (PR #25 round 3,
    // P3: the first version required the whole suffix to validate, so one
    // invalid byte at the end slid the start forward through valid
    // characters. Round 4, P1: an unbounded look-behind walked back 99,936
    // positions over a path of `0x80` bytes. Round 5, P2: three unconditional
    // backward steps split the VALID character before a stray byte.)
    let start = lead_spanning(bytes, true_len - CAP).unwrap_or(true_len - CAP);
    let kept = String::from_utf8_lossy(&bytes[start..]);
    let mut out = String::with_capacity(CAP * 10 + 48);
    out.push('…');
    out.extend(kept.chars().flat_map(char::escape_debug));
    out.push_str(&format!(" ({true_len} bytes)"));
    out
}

/// If `at` is a continuation byte that a lead byte at most three positions
/// before it DECLARES as part of its sequence, return that lead byte's index.
///
/// `None` when `at` is itself a lead byte, or is a stray continuation byte —
/// one that follows a complete character, that exceeds the length its lead
/// byte declares, or that sits in a run of continuation bytes longer than any
/// sequence. At most three bytes before `at` are examined, so the work is
/// bounded whatever the path contains. The rule is by prefix class only: the
/// sequence is not validated (WTF-8 surrogate sequences on Windows align
/// like any 3-byte sequence, and a truncated sequence aligns to its lead).
fn lead_spanning(bytes: &[u8], at: usize) -> Option<usize> {
    if at == 0 || bytes[at] & 0xC0 != 0x80 {
        return None;
    }
    for dist in 1..=3 {
        let i = at.checked_sub(dist)?;
        let lead = bytes[i];
        if lead & 0xC0 == 0x80 {
            continue;
        }
        // The sequence is `lead` followed by `len - 1` continuation bytes; `at`
        // is inside it exactly when it comes before the sequence's end.
        let len = match lead {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => 0,
        };
        return (dist < len).then_some(i);
    }
    None
}

fn io_error(path: &Path, detail: &str) -> KatakuriError {
    KatakuriError::CheckpointIo {
        path: path_excerpt(path),
        detail: bounded_excerpt(detail),
    }
}

/// `regular_file_only` pre-check: `symlink_metadata` does not follow the final
/// component, so a symlink, FIFO, device, or directory is visible here.
/// Hardlinks resolve to a regular file and pass.
fn ensure_regular_file(path: &Path) -> Result<(), KatakuriError> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| io_error(path, &e.to_string()))?;
    if !meta.file_type().is_file() {
        return Err(KatakuriError::CheckpointNotRegularFile {
            path: path_excerpt(path),
        });
    }
    Ok(())
}

/// Open the checkpoint with the trust flags on Unix (`O_NOFOLLOW |
/// O_NONBLOCK` via libc — the verified per-arch values), closing the symlink
/// race between the metadata check and the open; `O_NONBLOCK` keeps a FIFO
/// (swapped in after the precheck) from blocking the open. The opened
/// descriptor is re-checked by `fstat` in [`read_checkpoint`]. Non-Unix
/// targets keep the metadata check only (documented platform bound).
fn open_checkpoint(path: &Path, nofollow: bool) -> Result<File, KatakuriError> {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    if nofollow {
        use std::os::unix::fs::OpenOptionsExt;
        // `O_NOFOLLOW`: opening through a symlink fails with `ELOOP`
        // (re-stated as the policy failure it is below).
        // `O_NONBLOCK` (review r1, P1): opening a FIFO read-only would
        // BLOCK until a writer appears — the post-open `fstat` would
        // never be reached. Nonblocking makes the open return
        // immediately so the descriptor check can reject it. Harmless
        // for regular files: reads are unaffected.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(not(unix))]
    let _ = nofollow;

    match options.open(path) {
        Ok(file) => Ok(file),
        Err(e) => {
            // `O_NOFOLLOW` surfaces as `ELOOP`; re-state it as the policy
            // failure it is. Any other error stays an I/O error. Reachable
            // only through the same TOCTOU race as the post-open re-check
            // (regular before open, `O_NOFOLLOW` open then fails): no
            // deterministic witness; bounded via the shared, mutation-killed
            // `path_excerpt`.
            if nofollow {
                if let Ok(meta) = std::fs::symlink_metadata(path) {
                    if !meta.file_type().is_file() {
                        return Err(KatakuriError::CheckpointNotRegularFile {
                            path: path_excerpt(path),
                        });
                    }
                }
            }
            Err(io_error(path, &e.to_string()))
        }
    }
}

/// Validate the `ia.*` metadata convention (S5 §5.5). Only `ia.*` keys are
/// governed: metadata outside the namespace is the writer's business.
pub(crate) fn check_metadata_convention(
    metadata: &BTreeMap<String, String>,
) -> Result<(), KatakuriError> {
    for (key, value) in metadata {
        match key.as_str() {
            META_SPEC | META_SCHEMA_HASH | META_MODEL_HASH => {}
            META_TRAINING_DATA => {
                let len = value.len();
                // Comparisons only: `len == 0 || len > MAX`.
                if len == 0 || len > MAX_PROVENANCE_BYTES {
                    return Err(KatakuriError::ProvenanceMalformed {
                        key: bounded_excerpt(key),
                    });
                }
            }
            _ if key.starts_with(IA_PREFIX) => {
                // Issue #23: the key is untrusted header text (a ~100 KB
                // `ia.*` key is legal safetensors) — quote an excerpt.
                return Err(KatakuriError::UnknownIaMetadata {
                    key: bounded_excerpt(key),
                });
            }
            _ => {}
        }
    }
    Ok(())
}

/// The budget, in **rendered bytes**, for one
/// [`KatakuriError::WeightLayoutMismatch`] diagnostic — the COMPLETE
/// `Display` output, variant prefix included (PR #25 round 2, P1: a budget
/// counted in *entries* let 16 control-character names expand to 6,406
/// bytes, because `escape_debug` grows one `char` to as much as 10).
///
/// This is a public constant so a consumer can size a log line against it.
pub const MAX_LAYOUT_DIAGNOSTIC_BYTES: usize = 1024;

/// Most layout problems rendered into one
/// [`KatakuriError::WeightLayoutMismatch`]: a secondary cap, so a stream of
/// tiny problems is still described as a count rather than a list.
pub const MAX_LAYOUT_PROBLEMS: usize = 16;

/// The `#[error(...)]` prefix of `WeightLayoutMismatch`, which the budget
/// must make room for (`"weight layout mismatch: "`).
const LAYOUT_DISPLAY_PREFIX_BYTES: usize = 24;

/// Room reserved for the remainder clause,
/// `"; ... and N more (omitted from this diagnostic)"`: 46 bytes plus the
/// digits of `N`. On a 32-bit target every possible `N` fits (`usize::MAX`
/// has ten digits: 56 bytes); on a 64-bit target every `N < 10^14` fits (60
/// bytes). (PR #25 round 5, P3: this said "up to 20 digits", which renders
/// 66.) No constructible input approaches the limit. `N` counts divergences:
///
/// - unexpected tensors — at most one per header entry, and an entry is at
///   least 49 bytes (`"":{"dtype":"U8","shape":[],"data_offsets":[0,1]}`), so
///   at most 2,040,816 fit in a header under S1's 100 MB cap;
/// - expected tensors — at most two per tensor (dtype and shape). A parsed
///   spec has at most 8 hidden layers plus the head: 18 tensors, 36
///   divergences. A hand-built `MlpSpec` may hold more layers. Each is a
///   4-byte `MlpLayerSpec` holding two tensors — a weight and a bias — and
///   so contributes at most FOUR divergences; `10^13` divergences would take
///   10 TB of spec. (PR #25 round 7, P3: this said two per layer, and 20 TB.)
///
/// `N` therefore stays far below `10^14`. A debug assertion at the render
/// site checks the clause against this reserve.
const LAYOUT_REMAINDER_RESERVE_BYTES: usize = 60;

/// Check the tensor set against [`MlpSpec::expected_tensors`], collecting
/// divergences diagnostics-first (the S3 style) up to
/// [`MAX_LAYOUT_PROBLEMS`]; the remainder is counted, not rendered.
fn validate_layout(spec: &MlpSpec, parsed: &SafeTensors<'_>) -> Result<(), KatakuriError> {
    let expected = spec.expected_tensors();
    let expected_names: BTreeSet<&str> = expected.iter().map(|(name, _)| name.as_str()).collect();
    let mut problems: Vec<String> = Vec::new();
    let mut omitted = 0usize;

    // Budget is applied at insertion, so no allocation ever exceeds the cap.
    // Budget is applied at insertion in RENDERED bytes, counting the `; `
    // join, the Display prefix and the reserved remainder clause — so the
    // complete `Display` never exceeds `MAX_LAYOUT_DIAGNOSTIC_BYTES`.
    let budget =
        MAX_LAYOUT_DIAGNOSTIC_BYTES - LAYOUT_DISPLAY_PREFIX_BYTES - LAYOUT_REMAINDER_RESERVE_BYTES;
    let mut used = 0usize;
    let mut push = |problems: &mut Vec<String>, omitted: &mut usize, rendered: String| {
        let cost = rendered.len() + if problems.is_empty() { 0 } else { 2 };
        if problems.len() < MAX_LAYOUT_PROBLEMS && used + cost <= budget {
            used += cost;
            problems.push(rendered);
        } else {
            *omitted += 1;
        }
    };

    for (name, shape) in &expected {
        match parsed.tensor(name) {
            Ok(tensor) => {
                let name = bounded_excerpt(name);
                if tensor.dtype() != Dtype::F32 {
                    push(
                        &mut problems,
                        &mut omitted,
                        format!(
                            "tensor '{name}': wrong dtype (expected F32, found {:?})",
                            tensor.dtype()
                        ),
                    );
                }
                if tensor.shape() != shape.as_slice() {
                    push(
                        &mut problems,
                        &mut omitted,
                        format!(
                            "tensor '{name}': wrong shape (expected {}, found {})",
                            shape_excerpt(shape),
                            shape_excerpt(tensor.shape())
                        ),
                    );
                }
            }
            // The expected name/shape here are the spec's own (grammar-bounded
            // for parsed specs) — but the invariant is provenance-free.
            Err(_) => push(
                &mut problems,
                &mut omitted,
                format!(
                    "missing tensor '{}' (expected {})",
                    bounded_excerpt(name),
                    shape_excerpt(shape)
                ),
            ),
        }
    }

    for name in parsed.names() {
        if !expected_names.contains(name) {
            // Issue #23: an unknown header key is untrusted text.
            push(
                &mut problems,
                &mut omitted,
                format!("unexpected tensor '{}'", bounded_excerpt(name)),
            );
        }
    }

    if problems.is_empty() {
        debug_assert_eq!(omitted, 0, "nothing omitted when nothing is wrong");
        Ok(())
    } else {
        let mut detail = problems.join("; ");
        if omitted > 0 {
            let tail = format!("; ... and {omitted} more (omitted from this diagnostic)");
            debug_assert!(
                tail.len() <= LAYOUT_REMAINDER_RESERVE_BYTES,
                "remainder clause is {} bytes, over the {} reserved",
                tail.len(),
                LAYOUT_REMAINDER_RESERVE_BYTES
            );
            detail.push_str(&tail);
        }
        debug_assert!(
            detail.len() + LAYOUT_DISPLAY_PREFIX_BYTES <= MAX_LAYOUT_DIAGNOSTIC_BYTES,
            "layout diagnostic is {} + {} bytes",
            detail.len(),
            LAYOUT_DISPLAY_PREFIX_BYTES
        );
        Err(KatakuriError::WeightLayoutMismatch { detail })
    }
}

/// Scan every expected F32 tensor for NaN / ±Infinity, in canonical order.
/// Subnormals are finite and pass.
fn scan_nonfinite(spec: &MlpSpec, parsed: &SafeTensors<'_>) -> Result<(), KatakuriError> {
    for (name, _shape) in spec.expected_tensors() {
        let tensor = parsed.tensor(&name)?;
        for chunk in tensor.bytes().chunks_exact(4) {
            let Ok(raw) = <[u8; 4]>::try_from(chunk) else {
                // `chunks_exact(4)` yields exactly four bytes; unreachable.
                continue;
            };
            let value = f32::from_le_bytes(raw);
            let which = if value.is_nan() {
                NonfiniteKind::Nan
            } else if value == f32::INFINITY {
                NonfiniteKind::PositiveInfinity
            } else if value == f32::NEG_INFINITY {
                NonfiniteKind::NegativeInfinity
            } else {
                continue;
            };
            return Err(KatakuriError::NonfiniteTensorValue {
                tensor: bounded_excerpt(&name),
                which,
            });
        }
    }
    Ok(())
}

/// The safetensors data section of a file that S1 has already parsed.
///
/// S1 does not expose the raw data slice, and the format's prefix is fixed:
/// 8-byte little-endian header length, then header, then data.
pub(crate) fn data_section(bytes: &[u8]) -> Result<&[u8], KatakuriError> {
    let prefix: [u8; 8] = bytes
        .get(..8)
        .and_then(|slice| slice.try_into().ok())
        .ok_or(KatakuriError::TruncatedFile {
            file_len: bytes.len(),
        })?;
    let header_len = u64::from_le_bytes(prefix);
    let header_len =
        usize::try_from(header_len).map_err(|_| KatakuriError::HeaderLengthExceedsFile {
            header_len,
            available: bytes.len(),
        })?;
    let start = 8usize
        .checked_add(header_len)
        .ok_or(KatakuriError::HeaderLengthExceedsFile {
            header_len: u64::try_from(header_len).unwrap_or(u64::MAX),
            available: bytes.len(),
        })?;
    bytes
        .get(start..)
        .ok_or(KatakuriError::HeaderLengthExceedsFile {
            header_len: u64::try_from(header_len).unwrap_or(u64::MAX),
            available: bytes.len(),
        })
}

#[cfg(all(test, unix))]
mod fifo_tests {
    use super::*;

    /// Review r1 P1: a FIFO swapped in after the metadata precheck must not
    /// hang the open. `O_NONBLOCK` makes the read-end open return
    /// immediately; the post-open descriptor check rejects it. If this flag
    /// is ever lost, this test HANGS (visible CI timeout), it does not fail
    /// fast — that is the failure mode being pinned.
    #[test]
    fn fifo_open_does_not_block() {
        let dir = std::env::temp_dir().join(format!("katakuri-fifo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("probe.fifo");
        let _ = std::fs::remove_file(&path);
        // SAFETY: mkfifo(path, 0o600) — path is NUL-terminated CString of a
        // temp path we just created the parent of; no TOCTOU concern for a
        // probe whose failure modes are all observable.
        let cpath = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())
            .expect("temp path is CString-safe");
        let rc = unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo probe");
        // Open with the trust flags, bypassing the path precheck (the race
        // window is exactly between precheck and open).
        let file = open_checkpoint(&path, true);
        match file {
            Ok(f) => {
                // Opened (nonblocking read-end succeeds); the fstat in
                // read_checkpoint rejects it — here, assert the descriptor
                // is NOT a regular file so the rejection would fire.
                assert!(!f.metadata().expect("fstat probe").file_type().is_file());
            }
            Err(KatakuriError::CheckpointNotRegularFile { .. }) => {}
            Err(other) => panic!("unexpected error: {other:?}"),
        }
        std::fs::remove_file(&path).ok();
    }
}

#[cfg(all(test, unix))]
mod path_excerpt_tests {
    use super::*;

    /// The identifying part of a path is its END (the file name); the prefix
    /// is usually a volatile temp dir. An excerpt that keeps the head hides
    /// the only part a human needs — found by `symlinks_reject_…` breaking
    /// when its 62-char path was cut before `link.safetensors`.
    #[test]
    fn path_excerpt_keeps_the_tail_so_the_file_name_survives() {
        let long = format!(
            "/tmp/katakuri-checkpoint-test-4111945-symlink-62/{}",
            "p".repeat(40)
        );
        let out = path_excerpt(Path::new(&long));
        assert!(
            out.contains(&"p".repeat(40)),
            "the file name must survive: {out:?}"
        );
        assert!(
            out.contains(&format!("({} bytes)", long.len())),
            "true length stamped: {out:?}"
        );
    }

    #[test]
    fn path_excerpt_leaves_short_paths_unchanged() {
        let short = "/tmp/x/link.safetensors";
        assert_eq!(path_excerpt(Path::new(short)), short);
    }

    #[test]
    fn path_excerpt_is_bounded_for_a_100kb_path() {
        let huge = "p".repeat(100_000);
        let out = path_excerpt(Path::new(&huge));
        assert!(
            out.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES * 10 + 48,
            "{} bytes",
            out.len()
        );
        assert!(out.contains("(100000 bytes)"), "{out:?}");
    }
}

#[cfg(all(test, unix))]
mod path_excerpt_tests_r2 {
    use super::*;

    /// PR #25 round 2, P1: a short path containing a newline produced a
    /// two-line diagnostic — the "short path unchanged" fast path skipped
    /// escaping. Short paths keep all their characters but are ESCAPED.
    #[test]
    fn path_excerpt_escapes_control_characters_in_short_paths() {
        let p = Path::new("/tmp/a\nb/link.safetensors");
        let out = path_excerpt(p);
        assert!(!out.contains('\n'), "one line: {out:?}");
        assert!(out.contains("\\n"), "newline is escaped: {out:?}");
        assert!(out.ends_with("link.safetensors"), "file name kept: {out:?}");
    }

    /// PR #25 round 2, P1: a 100,000-byte invalid-UTF-8 path made
    /// `to_string_lossy` allocate 400,000 bytes (U+FFFD per bad byte) and
    /// reported 300,000 as its length. Decoding is bounded and the stamp
    /// reports the ORIGINAL byte length.
    #[test]
    fn path_excerpt_bounds_decoding_of_invalid_utf8_and_stamps_original_length() {
        use std::os::unix::ffi::OsStrExt;
        let raw = vec![0xffu8; 100_000];
        let p = Path::new(std::ffi::OsStr::from_bytes(&raw));
        let out = path_excerpt(p);
        assert!(
            out.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES * 10 + 48,
            "{} bytes",
            out.len()
        );
        assert!(
            out.contains("(100000 bytes)"),
            "ORIGINAL length stamped: {out:?}"
        );
    }
    /// PR #25 round 3, P3: the boundary loop required the WHOLE kept tail to
    /// validate, so a single invalid byte at the END slid the start forward
    /// through valid characters — 49×x + é + 13 digits + FF rendered as
    /// `…<FFFD>1234567890123<FFFD>`, losing 48 x's and splitting é.
    #[test]
    fn r3_invalid_byte_at_the_end_does_not_split_valid_characters_before_it() {
        use std::os::unix::ffi::OsStrExt;
        let mut raw = vec![b'x'; 49];
        raw.extend_from_slice("é".as_bytes());
        raw.extend_from_slice(b"1234567890123");
        raw.push(0xFF);
        assert_eq!(raw.len(), 65);
        let out = path_excerpt(Path::new(std::ffi::OsStr::from_bytes(&raw)));
        // The last 64 bytes begin at offset 1 — an ASCII boundary — so
        // everything after the first `x` is kept; only the FF decodes lossily.
        let expected = format!("…{}é1234567890123\u{FFFD} (65 bytes)", "x".repeat(48));
        assert_eq!(out, expected);
    }

    /// A multi-byte character straddling the start boundary is kept whole:
    /// the start backs up to the lead byte (at most 3 bytes), never forward.
    #[test]
    fn r3_start_boundary_backs_up_to_the_lead_byte() {
        use std::os::unix::ffi::OsStrExt;
        let mut raw = "é".as_bytes().to_vec(); // offsets 0..2
        raw.extend_from_slice(&[b'y'; 63]); // 65 bytes total
        let out = path_excerpt(Path::new(std::ffi::OsStr::from_bytes(&raw)));
        // start = 65 − 64 = 1 lands INSIDE é → back up to 0.
        let expected = format!("…é{} (65 bytes)", "y".repeat(63));
        assert_eq!(out, expected);
    }

    /// Invalid bytes that fall BEFORE the kept tail are never rendered at all.
    #[test]
    fn r3_invalid_bytes_outside_the_kept_tail_are_not_rendered() {
        use std::os::unix::ffi::OsStrExt;
        let mut raw = vec![0xFF; 50];
        raw.extend_from_slice(&[b'x'; 49]);
        raw.extend_from_slice("é".as_bytes());
        raw.extend_from_slice(b"1234567890123");
        assert_eq!(raw.len(), 114);
        let out = path_excerpt(Path::new(std::ffi::OsStr::from_bytes(&raw)));
        let expected = format!("…{}é1234567890123 (114 bytes)", "x".repeat(49));
        assert_eq!(out, expected);
    }
    /// PR #25 round 4, P1: the round-3 fix backed up over continuation bytes
    /// with NO limit, so a path of 100,000 × `0x80` — stray continuation
    /// bytes, invalid UTF-8 rather than a character — walked back 99,936
    /// positions and decoded the whole path (a 300,018-byte rendering).
    #[test]
    fn r4_stray_continuation_run_does_not_walk_back_the_whole_path() {
        use std::os::unix::ffi::OsStrExt;
        for byte in [0x80u8, 0xbf] {
            let raw = vec![byte; 100_000];
            let out = path_excerpt(Path::new(std::ffi::OsStr::from_bytes(&raw)));
            assert!(
                out.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES * 10 + 48,
                "0x{byte:02x}: {} bytes",
                out.len()
            );
            assert!(out.ends_with("(100000 bytes)"), "0x{byte:02x}: {out:.120}");
        }
    }

    /// PR #25 round 5, P2: alignment must not split a VALID character that
    /// precedes a stray continuation byte. Align only when a lead byte's
    /// DECLARED sequence reaches the cut; otherwise keep the nominal cut.
    /// (Round 6, P3: this said "well-formed"; the rule validates nothing.)
    ///
    /// Each row puts the cut — 64 bytes from the end — on the first byte of
    /// `at_cut`. Expected renderings are hand-derived from that rule.
    #[test]
    fn r5_only_a_sequence_spanning_the_cut_is_aligned_to() {
        use std::os::unix::ffi::OsStrExt;
        const FFFD: &str = "\u{FFFD}";
        let x = |n: usize| "x".repeat(n);
        // (bytes ending exactly at the cut, bytes from the cut on, kept rendering)
        let cases: Vec<(&[u8], &[u8], String)> = vec![
            (
                &[0xF0, 0x9F, 0x98, 0xB8],
                &[0x80],
                format!("{FFFD}{}", x(63)),
            ), // 😸, then a stray: neither split nor included
            (&[0xE4, 0xB8, 0xAD], &[0x80], format!("{FFFD}{}", x(63))), // 国, then a stray
            (&[0xC3, 0xA9], &[0x80], format!("{FFFD}{}", x(63))),       // é, then a stray
            (&[0xC3], &[0xA9], format!("é{}", x(63))), // a genuine 2-byte split: aligned
            (&[0xF0, 0x9F, 0x98], &[0xB8], format!("😸{}", x(63))), // a genuine 4-byte split: aligned
            (&[0xE0, 0x80, 0x80], &[0x80], format!("{FFFD}{}", x(63))), // more continuation bytes than the lead declares
            (b"A", &[0x80], format!("{FFFD}{}", x(63))),                // ASCII, then a stray
            (
                &[0xC3, 0xA9],
                &[0x80, 0x80],
                format!("{FFFD}{FFFD}{}", x(62)),
            ), // a complete character, then two strays
            // the cut is ASCII: a truncated sequence before it is not pulled in
            (&[0xE1, 0x80], b"x", x(64)),
            // a truncated 3-byte prefix straddling the cut is kept together by its
            // declared width and decodes to TWO replacement characters — one more
            // than the nominal cut would give. Not validation: declared width.
            (&[0xE0], &[0x80], format!("{FFFD}{FFFD}{}", x(63))),
        ];
        for (before, at_cut, kept) in cases {
            let mut raw = b"yyyy".to_vec();
            raw.extend_from_slice(before);
            raw.extend_from_slice(at_cut);
            raw.extend(std::iter::repeat_n(b'x', 64 - at_cut.len()));
            let out = path_excerpt(Path::new(std::ffi::OsStr::from_bytes(&raw)));
            assert_eq!(
                out,
                format!("…{kept} ({} bytes)", raw.len()),
                "tail {:02x?} | {:02x?}",
                before,
                at_cut
            );
        }
    }
}

#[cfg(test)]
mod remainder_clause_tests {
    use super::*;

    fn clause(n: usize) -> String {
        format!("; ... and {n} more (omitted from this diagnostic)")
    }

    /// The clause is 46 bytes plus the digits of the count.
    #[test]
    fn r5_remainder_clause_is_forty_six_bytes_plus_digits() {
        assert_eq!(clause(0).len(), 47);
        assert_eq!(
            clause(usize::MAX).len(),
            46 + format!("{}", usize::MAX).len()
        );
    }

    /// On a 32-bit target `usize::MAX` has ten digits (56 bytes): every count
    /// that can exist fits the reserve.
    #[cfg(target_pointer_width = "32")]
    #[test]
    fn r5_remainder_reserve_covers_every_possible_count() {
        assert!(clause(usize::MAX).len() <= LAYOUT_REMAINDER_RESERVE_BYTES);
    }

    /// PR #25 round 5, P3: the reserve was documented as covering a 20-digit
    /// count. On this target it covers 14. Pin where the clause stops fitting,
    /// so the documentation cannot drift from the format string again.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn r5_remainder_reserve_covers_exactly_fourteen_digits() {
        assert_eq!(
            clause(99_999_999_999_999).len(),
            LAYOUT_REMAINDER_RESERVE_BYTES
        );
        assert_eq!(
            clause(100_000_000_000_000).len(),
            LAYOUT_REMAINDER_RESERVE_BYTES + 1
        );
        assert_eq!(clause(usize::MAX).len(), LAYOUT_REMAINDER_RESERVE_BYTES + 6);
    }
}

#[cfg(test)]
mod io_error_tests {
    use super::*;

    /// PR #25 round 4, P2: this bound was classed "equivalent" on the claim
    /// that OS error text is short. It is locale-dependent — a Japanese
    /// ENOENT renders 79 bytes — so the bound IS observable. Deterministic
    /// witness with an oversized detail.
    #[test]
    fn r4_io_error_detail_is_a_bounded_excerpt() {
        let error = io_error(Path::new("/x"), &"e".repeat(300));
        let KatakuriError::CheckpointIo { path, detail } = &error else {
            panic!("{error:?}")
        };
        assert_eq!(path, "/x");
        assert_eq!(
            detail.as_str(),
            format!("{}... (300 bytes)", "e".repeat(64))
        );
        let full = error.to_string();
        assert!(full.len() <= 1024, "{full}");
        assert!(!full.contains('\n'), "{full}");
    }
}
