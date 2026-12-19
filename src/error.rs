// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Central error type for Katakuri.
//!
//! # Doc links in this module
//!
//! This module is compiled under EVERY feature combination. Intra-doc links
//! to feature-gated items (`crate::checkpoint`, `crate::optimizer`,
//! `crate::hub`, `crate::digest`) are unresolved in the configurations that
//! do not enable them — and the strict per-feature rustdoc gate in CI fails
//! on exactly that. Refer to gated items by plain code span
//! (`katakuri::checkpoint::…`), never by `[…]` link. This bit PR #25 twice.
//!
//! One error enum for the whole crate, per IA conventions. Variants arrive
//! slice-by-slice with TDD: each variant exists because a test names its
//! failure mode. The S1 set covers safetensors validation failures and the
//! device-upload seam.

use thiserror::Error;

/// Largest number of **input** bytes of untrusted text a diagnostic quotes.
///
/// Bounded-diagnostics doctrine (PR #22 round 1; extended to every S1/S5
/// producer by issue #23): a rejection never copies an unbounded input just
/// to say "rejected". Metadata keys and values, tensor names, dtype strings
/// and header field names come straight out of the file, and a safetensors
/// header is allowed to be 100 MB — quoting one verbatim turns a one-line
/// rejection into a one-line rejection's opposite — and, through the
/// optimizer convention's transparent `OptimizerStateError::Checkpoint`
/// passthrough (feature `digest`), an unbounded one. (Plain code spans, not
/// intra-links: this module compiles under every feature combination and the
/// optimizer module does not.)
pub const MAX_DIAGNOSTIC_EXCERPT_BYTES: usize = 64;

/// Largest shape rank rendered into a diagnostic.
///
/// S1 does not bound a shape's rank — `[1, 1, … 1]` (100,000 dims) is a legal
/// shape with a 4-byte span — so `{:?}` of an untrusted shape is as unbounded
/// as an untrusted string. Rendered shapes keep at most this many dims and
/// stamp the true rank.
pub const MAX_DIAGNOSTIC_SHAPE_DIMS: usize = 8;

/// Render a shape for a diagnostic: at most [`MAX_DIAGNOSTIC_SHAPE_DIMS`]
/// dims, with the true rank stamped when truncated (`[1, 1, ...] (100000
/// dims)`). Short shapes render exactly as `{:?}` renders them.
#[must_use]
pub fn shape_excerpt(shape: &[usize]) -> String {
    let shown = shape.len().min(MAX_DIAGNOSTIC_SHAPE_DIMS);
    let mut out = String::with_capacity(8 * 8 + 24);
    out.push('[');
    for (index, dim) in shape[..shown].iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&dim.to_string());
    }
    if shape.len() > shown {
        let tail = format!(", ...] ({} dims)", shape.len());
        out.push_str(&tail);
    } else {
        out.push(']');
    }
    out
}

/// Render untrusted text for a diagnostic.
///
/// At most [`MAX_DIAGNOSTIC_EXCERPT_BYTES`] input bytes are kept (truncated on
/// a UTF-8 boundary, so multi-byte characters are never split), control
/// characters are escaped so a diagnostic stays one line, and a truncated
/// excerpt is stamped with the input's true byte length.
///
/// # This is a lossy rendering, not the identifier
///
/// Escaping applies to EVERY input, short or long (PR #25 round 1, P2):
/// `'`, `"` and `\` are backslash-escaped, control characters become
/// `\n`, `\u{1f}`, … — `a'b` (3 bytes) renders as `a\'b` (4). Other
/// non-ASCII passes through unchanged (`bounded_excerpt("é") == "é"`), so
/// do not reason about *when* it is unchanged: identity is simply **not
/// guaranteed**. A public error field holding an excerpt is diagnostic text —
/// never a lookup key. And an excerpt cannot identify which oversized value
/// it came from: two different 100 KB inputs sharing their first 64 bytes
/// render identically. Compare against the raw value you already hold; show
/// the excerpt to a human.
#[must_use]
pub fn bounded_excerpt(text: &str) -> String {
    let (kept, truncated) = if text.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES {
        (text, false)
    } else {
        let mut end = MAX_DIAGNOSTIC_EXCERPT_BYTES;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        (&text[..end], true)
    };
    let mut out = String::with_capacity(kept.len() + 32);
    out.extend(kept.chars().flat_map(char::escape_debug));
    if truncated {
        let true_len = format!("... ({} bytes)", text.len());
        out.push_str(&true_len);
    }
    out
}

/// The error type for every fallible Katakuri operation.
#[derive(Debug, Error)]
pub enum KatakuriError {
    /// File shorter than the 8-byte header-length prefix.
    #[error("file too short for an 8-byte header length prefix: {file_len} bytes")]
    TruncatedFile {
        /// Actual file length observed.
        file_len: usize,
    },

    /// Declared header length exceeds the bytes remaining after the prefix.
    #[error("header length {header_len} exceeds the {available} bytes available after the prefix")]
    HeaderLengthExceedsFile {
        /// Declared header length from the prefix.
        header_len: u64,
        /// Bytes actually available after the 8-byte prefix.
        available: usize,
    },

    /// Declared header length exceeds the safety cap (DoS guard; matches the
    /// reference implementation's 100 MB bound).
    #[error("header length {header_len} exceeds the maximum allowed header size (100000000 bytes)")]
    HeaderTooLarge {
        /// Declared header length from the prefix.
        header_len: u64,
    },

    /// The header region is not valid JSON.
    #[error("header is not valid JSON: {detail}")]
    HeaderParse {
        /// Underlying parse failure detail.
        detail: String,
    },

    /// The header parsed but is not a JSON object.
    #[error("header must be a JSON object")]
    HeaderNotAnObject,

    /// `__metadata__` present but not a string-to-string map.
    #[error("__metadata__ invalid: {reason}")]
    InvalidMetadata {
        /// What was wrong with the metadata entry.
        reason: String,
    },

    /// A tensor entry carries a dtype string outside the safetensors set.
    #[error("tensor '{tensor}': invalid dtype '{dtype}'")]
    InvalidDtype {
        /// Name of the offending tensor.
        tensor: String,
        /// The unrecognized dtype string.
        dtype: String,
    },

    /// A tensor entry is structurally invalid (missing/mistyped field,
    /// unknown field, bad shape dimension, malformed offsets).
    #[error("tensor '{tensor}': {reason}")]
    InvalidTensorInfo {
        /// Name of the offending tensor.
        tensor: String,
        /// What was wrong with the entry.
        reason: String,
    },

    /// Data offsets fall outside the data region, or start > end.
    #[error(
        "tensor '{tensor}': data offsets [{start}, {end}) exceed the {data_len}-byte data region"
    )]
    OffsetOutOfBounds {
        /// Name of the offending tensor.
        tensor: String,
        /// Start offset.
        start: usize,
        /// End offset.
        end: usize,
        /// Length of the data region.
        data_len: usize,
    },

    /// Byte span does not match shape × dtype size.
    #[error("tensor '{tensor}': byte span {found} does not match shape×dtype ({expected})")]
    SizeMismatch {
        /// Name of the offending tensor.
        tensor: String,
        /// Expected span: element count × dtype byte size.
        expected: u64,
        /// Actual span: end − start.
        found: u64,
    },

    /// shape × dtype byte size overflows u64 arithmetic.
    #[error("tensor '{tensor}': shape×dtype overflows u64")]
    SizeOverflow {
        /// Name of the offending tensor.
        tensor: String,
    },

    /// Two tensors claim overlapping byte ranges.
    #[error("tensors '{first}' and '{second}' overlap at byte {offset}")]
    OverlappingTensors {
        /// Tensor with the earlier start offset.
        first: String,
        /// Tensor whose start falls inside `first`'s span.
        second: String,
        /// Byte offset where the overlap begins.
        offset: usize,
    },

    /// Named-tensor lookup missed.
    #[error("tensor '{name}' not found in the manifest")]
    TensorNotFound {
        /// The requested name. Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        name: String,
    },

    /// A `tokenizer.json` carries a normalizer kind Katakuri does not
    /// implement (only `BertNormalizer` is supported).
    #[error("unsupported normalizer kind '{kind}' (only BertNormalizer)")]
    UnsupportedNormalizer {
        /// The rejected kind string.
        kind: String,
    },

    /// A `tokenizer.json` carries a pre-tokenizer kind Katakuri does not
    /// implement (only `BertPreTokenizer` is supported).
    #[error("unsupported pre-tokenizer kind '{kind}' (only BertPreTokenizer)")]
    UnsupportedPreTokenizer {
        /// The rejected kind string.
        kind: String,
    },

    /// A `tokenizer.json` carries a post-processor Katakuri does not
    /// implement, or a template shape other than `[CLS] A [SEP]`.
    #[error("unsupported post-processor: {kind}")]
    UnsupportedPostProcessor {
        /// The rejected kind or shape description.
        kind: String,
    },

    /// A `tokenizer.json` carries a model kind other than WordPiece.
    #[error("unsupported model kind '{kind}' (only WordPiece)")]
    UnsupportedModel {
        /// The rejected kind string.
        kind: String,
    },

    /// A `tokenizer.json` enables truncation with a strategy other than
    /// `LongestFirst` (the single-sequence BERT default).
    #[error("unsupported truncation strategy '{strategy}' (only LongestFirst)")]
    UnsupportedTruncationStrategy {
        /// The rejected strategy string.
        strategy: String,
    },

    /// A `tokenizer.json` enables truncation with a direction other than
    /// `Right` (left truncation is not implemented).
    #[error("unsupported truncation direction '{direction}' (only Right)")]
    UnsupportedTruncationDirection {
        /// The rejected direction string.
        direction: String,
    },

    /// A `config.json` value is malformed, missing, or outside the
    /// supported BERT subset. `detail` names the field and the problem.
    #[error("invalid model config: {detail}")]
    InvalidConfigJson {
        /// Field-level description of the divergence.
        detail: String,
    },

    /// A parsed weight set diverges from the spec's layout manifest.
    ///
    /// Two producers share this variant, with DIFFERENT guarantees:
    ///
    /// - **`checkpoint::load_validated`** (issue #23): `detail` is ONE line,
    ///   budgeted in rendered bytes to
    ///   `katakuri::checkpoint::MAX_LAYOUT_DIAGNOSTIC_BYTES` (1,024) for the
    ///   complete `Display`, every name and shape a bounded excerpt, and a
    ///   trailing `... and N more` clause counting what was omitted. An
    ///   unbounded number of bounded items is still unbounded.
    /// - **`model::BertSpec::validate_weights`** (S3): `detail` is
    ///   diagnostics-first — one divergence per line, ALL of them, names
    ///   quoted verbatim. It is NOT bounded, and is not made so by #23 (it
    ///   is outside the checkpoint/optimizer loaders' reach; bounding it is
    ///   a separate change with its own review).
    ///
    /// Consumers that must bound log lines should bound at the sink when the
    /// error comes from `validate_weights`.
    #[error("weight layout mismatch: {detail}")]
    WeightLayoutMismatch {
        /// Divergences, one line, budgeted; see the variant docs.
        detail: String,
    },

    /// A `tokenizer.json` is malformed: a required field is missing or has
    /// the wrong shape (model vocab, added-token entries, truncation
    /// parameters, added-token id/content mismatch against the vocab).
    #[error("tokenizer.json invalid: {detail}")]
    InvalidTokenizerJson {
        /// What was wrong.
        detail: String,
    },

    /// A vocab source contained no tokens at all.
    #[error("vocab is empty")]
    EmptyVocab,

    /// A BERT-class special token (`[CLS]`, `[SEP]`, `[UNK]`, `[PAD]`) is
    /// absent from the vocab.
    #[error("vocab is missing the special token '{token}'")]
    MissingSpecialToken {
        /// The missing special token text.
        token: String,
    },

    /// A Zunesha device operation failed (includes `NoDevice` — the typed
    /// signal that no GPU backend is available and weights stay host-side).
    #[error("device error: {0}")]
    Device(
        /// The underlying Zunesha device error.
        #[from]
        zunesha::DeviceError,
    ),

    /// A repo id, revision, or filename fails the strict path-safety
    /// grammar (empty segment, `/`, `..`, NUL, or a character outside
    /// ASCII alnum + `-._`).
    #[error("unsafe repo path: {detail}")]
    UnsafeRepoPath {
        /// What was rejected and why.
        detail: String,
    },

    /// Transport failure while fetching a model file (DNS, TLS, HTTP
    /// status, body read, size cap).
    #[error("hub fetch failed: {detail}")]
    HubFetch {
        /// Transport-level description.
        detail: String,
    },

    /// Local cache failure (unusable root, IO error, corrupt entry that
    /// cannot be repaired by refetch).
    #[error("hub cache error: {detail}")]
    HubCache {
        /// Cache-level description.
        detail: String,
    },

    /// A checkpoint path does not resolve to a regular file — a symlink, a
    /// FIFO, a device, a directory, or a path that does not exist. Only
    /// produced when the trust policy's `regular_file_only` flag is set;
    /// hardlinks resolve to a regular file and are accepted.
    #[error("checkpoint '{path}' is not a regular file")]
    CheckpointNotRegularFile {
        /// The rejected path, rendered for diagnostics.
        path: String,
    },

    /// A checkpoint's size exceeds the policy's byte cap.
    #[error("checkpoint is {size} bytes, above the policy cap of {cap} bytes")]
    CheckpointTooLarge {
        /// Observed file size in bytes.
        size: u64,
        /// The policy's cap in bytes.
        cap: u64,
    },

    /// Opening, stating, or reading a checkpoint file failed.
    #[error("checkpoint I/O error for '{path}': {detail}")]
    CheckpointIo {
        /// The path involved, rendered for diagnostics.
        path: String,
        /// The underlying operating-system error description.
        detail: String,
    },

    /// The declared `ia.schema-hash` does not match the canonical hash of the
    /// parsed [`MlpSpec`](crate::model::MlpSpec). `expected` is `"<absent>"`
    /// when the key was required by policy but missing.
    #[error("schema hash mismatch: declared {expected}, computed {actual}")]
    SchemaHashMismatch {
        /// The digest declared in checkpoint metadata (or `"<absent>"`).
        ///
        /// When the declaration exceeds the excerpt cap this is a
        /// diagnostic excerpt ([`bounded_excerpt`]) — it cannot identify
        /// *which* oversized value was declared. A legitimate 64-hex digest
        /// and `"<absent>"` are verbatim.
        expected: String,
        /// The digest computed over the parsed spec's canonical JSON.
        actual: String,
    },

    /// The declared `ia.model-hash` does not match the sha256 of the
    /// safetensors data section. `expected` is `"<absent>"` when the key was
    /// required by policy but missing.
    #[error("model hash mismatch: declared {expected}, computed {actual}")]
    ModelHashMismatch {
        /// The digest declared in checkpoint metadata (or `"<absent>"`).
        ///
        /// When the declaration exceeds the excerpt cap this is a
        /// diagnostic excerpt ([`bounded_excerpt`]) — it cannot identify
        /// *which* oversized value was declared. A legitimate 64-hex digest
        /// and `"<absent>"` are verbatim.
        expected: String,
        /// The digest computed over the data section bytes.
        actual: String,
    },

    /// An F32 tensor element is NaN or ±Infinity, and the trust policy's
    /// `reject_nonfinite` scan is on. Subnormals are finite and never produce
    /// this error.
    #[error("tensor '{tensor}' contains {which} (nonfinite values are rejected by policy)")]
    NonfiniteTensorValue {
        /// Canonical tensor name carrying the offending element.
        tensor: String,
        /// Which kind of nonfinite value was found first.
        which: NonfiniteKind,
    },

    /// A provenance metadata entry violates its convention — for example
    /// `ia.provenance.training-data` outside its `1..=4096` byte bound, or an
    /// `ia.spec` value that is absent where the loader requires one.
    #[error("provenance metadata '{key}' is malformed")]
    ProvenanceMalformed {
        /// The offending metadata key.
        key: String,
    },

    /// Checkpoint `__metadata__` carries an `ia.*` key outside the S5
    /// convention. Unknown keys reject rather than being silently ignored;
    /// forward compatibility is a `schema_version` bump.
    #[error("unknown ia.* metadata key '{key}'")]
    UnknownIaMetadata {
        /// The unrecognized key. Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        key: String,
    },

    /// An `ia-mlp` architecture spec is malformed, missing a required field,
    /// or outside the supported bounds (the strict-grammar family, mirroring
    /// [`InvalidConfigJson`](Self::InvalidConfigJson) for `BertSpec`).
    #[error("invalid ia-mlp spec: {detail}")]
    MlpSpecParse {
        /// Field-level description of the divergence.
        detail: String,
    },
}

/// Which nonfinite value an F32 tensor element carried, as reported by
/// [`KatakuriError::NonfiniteTensorValue`] (S5 checkpoint scan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonfiniteKind {
    /// Not-a-number (`f32::NAN`).
    Nan,
    /// Positive infinity (`f32::INFINITY`).
    PositiveInfinity,
    /// Negative infinity (`f32::NEG_INFINITY`).
    NegativeInfinity,
}

impl std::fmt::Display for NonfiniteKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Self::Nan => "NaN",
            Self::PositiveInfinity => "+Inf",
            Self::NegativeInfinity => "-Inf",
        };
        f.write_str(text)
    }
}
