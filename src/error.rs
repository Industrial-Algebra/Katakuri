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
/// Every input, short or long, is rendered with [`char::escape_debug`]:
///
/// - NUL, tab, carriage return and newline become `\0`, `\t`, `\r`, `\n`;
/// - `'`, `"` and `\` are backslash-escaped (`a'b` renders as `a\'b`);
/// - every other character that is non-printable, or in Unicode's
///   `Grapheme_Extend` class, becomes `\u{…}` — so U+001F, U+007F, U+00A0,
///   U+0301 and U+200D are escaped, while the spacing combining mark U+0903
///   and printable text such as `é` or `漢` are not;
/// - every remaining printable character passes through.
///
/// Do not reason about *when* a value is unchanged: identity is simply
/// **not guaranteed**. A public error field holding an excerpt is diagnostic
/// text — never a lookup key. And an excerpt cannot identify which oversized
/// value it came from: two different 100 KB inputs sharing their first 64
/// bytes render identically. Compare against the raw value you already hold;
/// show the excerpt to a human.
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

/// Largest RENDERED size of a parser message in a diagnostic.
///
/// serde_json's syntax errors are a fixed set of phrases plus a line and
/// column, and they do not echo input. Input is echoed in exactly one kind of
/// place: a document carrying one of serde's private keys, which have a
/// meaning only under a feature this crate does not enable but a downstream
/// crate can unify in. `$serde_json::private::Number` (`arbitrary_precision`)
/// yields ``invalid type: integer `<n>`…`` or ``… boolean `true`…``;
/// `$serde_json::private::RawValue` (`raw_value`) yields ``… floating point
/// `<f>`…`` (or an integer or boolean). Each echo is ONE scalar literal,
/// bounded by serde's own formatting rather than by the input: an integer
/// within u64/i64 (at most 20 digits), a boolean, or an f64 in shortest form
/// (23 bytes in the longest sample). A string value is never echoed as a string. Under `arbitrary_precision`
/// the `Number` key's string is parsed as a number; under `raw_value` the
/// `RawValue` key's string is reparsed as JSON — text that is not JSON is a
/// fixed phrase, and an inner document carrying the other key behaves as the
/// outer one, so an inner scalar may be echoed, as a bounded literal. Only
/// the FIRST key of an object is examined, at any depth. A `RawValue` string
/// may nest the `RawValue` key; each level escapes the one inside it, so the
/// size nearly doubles per level and a 100 MB header holds fewer than 25. A
/// number token under an inner `Number` key echoes the category `number`,
/// never its digits.
///
/// The sampled battery — 37 malformed documents, asserted invalid through
/// both entry points in every feature configuration, plus both private keys
/// with twenty values each, under four feature configurations — has 101 bytes
/// as its longest message. The cap is a last-resort backstop — a cut keeps
/// the tail, where the position is — not a bound any sampled message
/// reaches; that is evidence, not proof.
pub(crate) const MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES: usize = 256;

/// Bytes of TAIL kept when a parser message is cut: the tail is where a
/// parser puts the position.
const PARSER_MESSAGE_TAIL_BYTES: usize = 64;

/// Render a message generated by a parser (serde) for a diagnostic.
///
/// Unlike [`bounded_excerpt`] this does not escape quotes or backslashes: the
/// only backslashes in a parser message are its own notation (serde's
/// `control character (\u0000-\u001F) …`), and doubling them garbles it.
/// Control characters are still escaped, so the one-line contract holds.
///
/// The cap is on the RENDERED size, and it covers the WHOLE field: a control
/// character costs two bytes (`\0`), five (`\u{1}`) or six (`\u{1f}`), and
/// nothing is emitted past
/// [`MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES`]. A message that fits is kept
/// whole and verbatim, including the `at line L column C` tail — the only
/// actionable part of a parse error. One that does not fit is cut on
/// character boundaries keeping head AND tail (`…` between them) and
/// stamped with its true byte length:
///
/// ```text
/// <head> ... <tail> ... (1021 bytes)
/// ```
pub(crate) fn parser_message(message: &str) -> String {
    fn width(c: char) -> usize {
        if c.is_control() {
            c.escape_debug().map(char::len_utf8).sum()
        } else {
            c.len_utf8()
        }
    }
    fn escaped(c: char) -> String {
        if c.is_control() {
            c.escape_debug().collect()
        } else {
            c.to_string()
        }
    }
    let cap = MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES;
    if message.chars().map(width).sum::<usize>() <= cap {
        return message.chars().map(escaped).collect();
    }
    // Too long to keep whole. The tail carries the position, so keep head AND
    // tail, and fit all of it — length stamp included — inside the cap.
    let stamp = format!("... ({} bytes)", message.len());
    let tail_budget = PARSER_MESSAGE_TAIL_BYTES.min(cap / 2);
    let head_budget = cap - stamp.len() - tail_budget - " ... ".len() - " ".len();
    let mut head = String::new();
    for c in message.chars() {
        if head.len() + width(c) > head_budget {
            break;
        }
        head.push_str(&escaped(c));
    }
    let mut tail = String::new();
    for c in message.chars().rev() {
        if tail.len() + width(c) > tail_budget {
            break;
        }
        tail = escaped(c) + &tail;
    }
    let mut out = String::with_capacity(cap);
    out.push_str(&head);
    out.push_str(" ... ");
    out.push_str(&tail);
    out.push(' ');
    out.push_str(&stamp);
    debug_assert!(
        out.len() <= cap,
        "parser message rendered {} bytes",
        out.len()
    );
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
        /// Diagnostic text; any untrusted value in it is a bounded excerpt
        /// ([`bounded_excerpt`]) — lossy, not the raw value.
        /// Underlying parse failure detail.
        detail: String,
    },

    /// The header parsed but is not a JSON object.
    #[error("header must be a JSON object")]
    HeaderNotAnObject,

    /// `__metadata__` present but not a string-to-string map.
    #[error("__metadata__ invalid: {reason}")]
    InvalidMetadata {
        /// Diagnostic text; any untrusted value in it is a bounded excerpt
        /// ([`bounded_excerpt`]) — lossy, not the raw value.
        /// What was wrong with the metadata entry.
        reason: String,
    },

    /// A tensor entry carries a dtype string outside the safetensors set.
    #[error("tensor '{tensor}': invalid dtype '{dtype}'")]
    InvalidDtype {
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        /// Name of the offending tensor.
        tensor: String,
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        /// The unrecognized dtype string.
        dtype: String,
    },

    /// A tensor entry is structurally invalid (missing/mistyped field,
    /// unknown field, bad shape dimension, malformed offsets).
    #[error("tensor '{tensor}': {reason}")]
    InvalidTensorInfo {
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        /// Name of the offending tensor.
        tensor: String,
        /// Diagnostic text; any untrusted value in it is a bounded excerpt
        /// ([`bounded_excerpt`]) — lossy, not the raw value.
        /// What was wrong with the entry.
        reason: String,
    },

    /// Data offsets fall outside the data region, or start > end.
    #[error(
        "tensor '{tensor}': data offsets [{start}, {end}) exceed the {data_len}-byte data region"
    )]
    OffsetOutOfBounds {
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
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
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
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
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        /// Name of the offending tensor.
        tensor: String,
    },

    /// Two tensors claim overlapping byte ranges.
    #[error("tensors '{first}' and '{second}' overlap at byte {offset}")]
    OverlappingTensors {
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        /// Tensor with the earlier start offset.
        first: String,
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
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
        /// From `load_validated` (S5): one line, byte-budgeted, a counted
        /// remainder, and every name and shape in it an excerpt. From S3's
        /// `BertSpec::validate_weights`: none of that — one divergence per
        /// line, all of them, names verbatim. See the variant docs.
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
        /// Rendered by the internal `path_excerpt` — tail-biased, escaped, lossy;
        /// not the raw path.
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
        /// Rendered by the internal `path_excerpt` — tail-biased, escaped, lossy;
        /// not the raw path.
        /// The path involved, rendered for diagnostics.
        path: String,
        /// The underlying operating-system error description, as a diagnostic
        /// excerpt ([`bounded_excerpt`]) — lossy, not the raw message. Its
        /// length is locale-dependent: a Japanese ENOENT is 79 bytes and is
        /// truncated.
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
        /// This crate's own SHA-256 of the canonical bytes — 64 hex characters,
        /// never an excerpt.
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
        /// This crate's own SHA-256 of the data section — 64 hex characters,
        /// never an excerpt.
        /// The digest computed over the data section bytes.
        actual: String,
    },

    /// An F32 tensor element is NaN or ±Infinity, and the trust policy's
    /// `reject_nonfinite` scan is on. Subnormals are finite and never produce
    /// this error.
    #[error("tensor '{tensor}' contains {which} (nonfinite values are rejected by policy)")]
    NonfiniteTensorValue {
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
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
        /// Diagnostic excerpt ([`bounded_excerpt`]) — lossy, not the raw value.
        /// In practice always a constant key name this crate defines.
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
        /// Diagnostic text; any untrusted value in it is a bounded excerpt
        /// ([`bounded_excerpt`]) — lossy, not the raw value.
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

#[cfg(test)]
mod bounded_excerpt_size_tests {
    use super::*;

    /// PR #25 round 5, P2: the documented figure was "82 bytes, or 402 for
    /// control characters". Only a kept byte that needs no escape gives 82 —
    /// ASCII, or printable multi-byte text, which fills the 64 bytes with
    /// fewer characters; an apostrophe needs a two-byte escape, and a control
    /// character costs two, five or six. Pin the rendered size of a truncated
    /// excerpt per class of kept byte, so the docs cannot drift from the
    /// renderer again. (Round 6, P2: the stamp assertion was 64-bit-only.)
    #[test]
    fn r5_rendered_size_of_a_truncated_excerpt_by_class_of_kept_byte() {
        const N: usize = 100_000;
        const STAMP: usize = 18; // `... (100000 bytes)`
        assert_eq!(
            bounded_excerpt(&"x".repeat(N)).len(),
            64 + STAMP,
            "ASCII: needs no escape"
        );
        // Printable multi-byte text needs no escape either: 50,000 two-byte
        // and 25,000 four-byte characters each fill the 64 bytes exactly.
        assert_eq!(bounded_excerpt(&"é".repeat(N / 2)).len(), 64 + STAMP);
        assert_eq!(bounded_excerpt(&"😸".repeat(N / 4)).len(), 64 + STAMP);
        assert_eq!(
            bounded_excerpt(&'\''.to_string().repeat(N)).len(),
            64 * 2 + STAMP,
            "`'` → `\\'`"
        );
        assert_eq!(
            bounded_excerpt(&"\u{0}".repeat(N)).len(),
            64 * 2 + STAMP,
            "NUL → `\\0`"
        );
        assert_eq!(
            bounded_excerpt(&"\u{1}".repeat(N)).len(),
            64 * 5 + STAMP,
            "U+0001 → `\\u{{1}}`"
        );
        assert_eq!(
            bounded_excerpt(&"\u{1f}".repeat(N)).len(),
            64 * 6 + STAMP,
            "U+001F → `\\u{{1f}}`"
        );
        // Multi-byte and mixed inputs never exceed six bytes per kept byte.
        for text in [
            "é".repeat(N / 2),
            "😸".repeat(N / 4),
            format!("{}{}", "x".repeat(63), "\u{1f}").repeat(N / 79),
        ] {
            let out = bounded_excerpt(&text);
            assert!(out.len() <= 64 * 6 + STAMP, "{} bytes", out.len());
        }
        // The stamp is 12 bytes plus the digits of the length: 13 for a
        // one-digit length, and for the widest length a `usize` can hold 32 on
        // a 64-bit target (20 digits) or 22 on a 32-bit one (10 digits).
        assert_eq!(format!("... ({} bytes)", 0usize).len(), 13);
        let widest = format!("... ({} bytes)", usize::MAX).len();
        assert_eq!(widest, 12 + format!("{}", usize::MAX).len());
        assert_eq!(widest, if usize::BITS == 64 { 32 } else { 22 });
    }
}

#[cfg(test)]
mod parser_message_tests {
    use super::*;

    /// A parser message survives WHOLE and VERBATIM: serde's own backslash
    /// notation is not doubled and the position tail is not cut (PR #25
    /// round 3: `bounded_excerpt` turned an 81-byte message into
    /// `…string a... (81 bytes)`, hiding `at line 1 column 3`).
    #[test]
    fn keeps_a_parser_message_whole_and_verbatim() {
        let m =
            "control character (\\u0000-\\u001F) found while parsing a string at line 1 column 3";
        assert_eq!(parser_message(m), m);
        assert_eq!(
            parser_message("expected `:\"` at line 3 column 7"),
            "expected `:\"` at line 3 column 7"
        );
    }

    /// The one-line contract holds for parser output too. NUL, tab, CR and LF
    /// have short escapes; every other control character is `\u{…}`.
    #[test]
    fn escapes_control_characters() {
        assert_eq!(parser_message("a\nb\r\u{7f}"), "a\\nb\\r\\u{7f}");
        assert_eq!(parser_message("\0\t\u{9f}"), "\\0\\t\\u{9f}");
    }

    /// The cap is on the RENDERED size (PR #25 round 4: the first version
    /// capped the input, so 256 control characters rendered as 1,536 bytes).
    #[test]
    fn caps_the_rendered_size_not_the_input_size() {
        let controls = "\u{1f}".repeat(256); // 256 bytes in, 6 bytes out each
        // 42 × 6 = 252 ≤ 256; a 43rd needs 258 > 256 — so this one is CUT.
        // stamp 15 bytes → head 171 holds 28 controls (168; a 29th needs 174);
        // the 64-byte tail holds 10 (60; an 11th needs 66).
        assert_eq!(
            parser_message(&controls),
            format!(
                "{} ... {} ... (256 bytes)",
                "\\u{1f}".repeat(28),
                "\\u{1f}".repeat(10)
            )
        );
        let mixed = format!("{}{}", "\u{1f}".repeat(41), "z".repeat(300));
        // head: 28 controls (168 bytes); tail: the last 64 bytes, all `z`
        assert_eq!(
            parser_message(&mixed),
            format!(
                "{} ... {} ... (341 bytes)",
                "\\u{1f}".repeat(28),
                "z".repeat(64)
            )
        );
    }

    /// Last-resort backstop for plain text. A message longer than the cap is
    /// cut on character boundaries and stamped with the TRUE length — and the
    /// WHOLE rendering, stamp included, stays within the cap. No sampled
    /// serde message reaches this — hence direct unit tests rather than a
    /// loader witness.
    ///
    /// Budget: `head + " ... " + tail + " " + stamp <= 256`, tail = 64 bytes,
    /// so `head = 256 - stamp - 64 - 6`.
    #[test]
    fn caps_oversized_messages_on_a_character_boundary() {
        // stamp `... (300 bytes)` = 15 → head = 171; 171 + 5 + 64 + 1 + 15 = 256.
        let long = "x".repeat(300);
        assert_eq!(
            parser_message(&long),
            format!("{} ... {} ... (300 bytes)", "x".repeat(171), "x".repeat(64))
        );
        assert_eq!(
            parser_message(&long).len(),
            MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES
        );

        // the head budget (171) falls inside a 2-byte character: 85 fit, the
        // 86th would make 172; likewise the tail budget holds exactly 32.
        let wide = "é".repeat(200); // 400 bytes
        assert_eq!(
            parser_message(&wide),
            format!("{} ... {} ... (400 bytes)", "é".repeat(85), "é".repeat(32))
        );
    }

    /// The tail is the actionable part of a parse error — the position. A cut
    /// message keeps it.
    #[test]
    fn keeps_the_position_tail_when_it_cuts() {
        let message = format!("{} at line 7 column 42", "x".repeat(1000));
        // Derive from the documented budget rather than from a hand count.
        let stamp = format!("... ({} bytes)", message.len());
        let head = MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES - stamp.len() - 64 - 6;
        assert_eq!(head, 170);
        let out = parser_message(&message);
        assert!(
            out.ends_with(&format!(" at line 7 column 42 {stamp}")),
            "{out}"
        );
        assert!(
            out.starts_with(&format!("{} ... ", "x".repeat(head))),
            "{out}"
        );
        assert_eq!(out.len(), MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES);
    }

    /// Whatever the input, the whole field — head, tail and length stamp —
    /// fits the cap, stays one line, and states the true length.
    #[test]
    fn the_whole_rendering_including_the_stamp_fits_the_cap() {
        for message in [
            "x".repeat(100_000),
            "\u{1f}".repeat(100_000),
            "é".repeat(100_000),
            format!("{} at line 1 column 1", "\u{7f}".repeat(50_000)),
            format!("{}{}", "a".repeat(255), "b".repeat(100_000)),
        ] {
            let out = parser_message(&message);
            assert!(
                out.len() <= MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES,
                "{} bytes: {out:.96}",
                out.len()
            );
            assert!(
                out.ends_with(&format!("... ({} bytes)", message.len())),
                "{out:.96}"
            );
            assert!(!out.chars().any(char::is_control), "{out:.96}");
        }
    }

    /// EVIDENCE for "the backstop is unreachable through serde", not proof.
    /// Every sample is recorded exactly once, through BOTH entry points this
    /// crate uses — `from_slice::<Value>` for the S1 header, `from_str::<Value>`
    /// for the S5 spec — and the printed count is the number recorded.
    ///
    /// Two kinds of sample:
    ///
    /// - 37 malformed documents that are invalid under EVERY serde_json
    ///   feature configuration (round 4: the first battery included
    ///   out-of-range numbers, which `arbitrary_precision` accepts);
    /// - the two private keys to which serde_json gives a meaning only under a
    ///   feature this crate does not enable but a downstream crate can unify
    ///   in: `$serde_json::private::Number` (`arbitrary_precision`) and
    ///   `$serde_json::private::RawValue` (`raw_value`). These documents are
    ///   the ONLY input serde ever echoes — as ONE scalar literal.
    ///
    /// (PR #25 round 5, P2: the first version claimed "one integer literal,
    /// only under `arbitrary_precision`" — but `RawValue` echoes floats and
    /// `Number` echoes booleans too — and printed `bad.len() + 1` as the
    /// count whatever was recorded, with a maximum taken over one more.)
    ///
    /// Under the default features a private-key document is a plain object —
    /// unless its value text is itself invalid JSON (a raw newline), which
    /// fails with a fixed syntax phrase. How many documents fail, and how
    /// many echo a literal, is a function of which keys are active; both
    /// numbers are asserted EXACTLY per configuration. (Round 6, P2: the
    /// battery accepted any short literal and silently skipped successful
    /// parses, so it pinned nothing about echoes.)
    #[test]
    fn serde_messages_do_not_trip_the_backstop_sampled() {
        /// No sampled message comes near the cap: this is half of it.
        const SAMPLED_MAX: usize = 128;
        /// The longest scalar literal serde may echo: an f64 in shortest form.
        const LITERAL_MAX: usize = 32;
        let cap = MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES;

        let deep = "[".repeat(2000);
        let mut bad: Vec<String> = [
            "",
            "{",
            "}",
            "[",
            "]",
            "{} x",
            "{,}",
            "{\"a\"}",
            "{\"a\":}",
            "{\"a\" 1}",
            "{1:2}",
            "[1,]",
            "[1 2]",
            "\"\\q\"",
            "\"\\u00\"",
            "\"abc",
            "\"a\nb\"",
            "nul",
            "tru",
            "01",
            "1e",
            "-",
            "1.",
            ".5",
            "+1",
            "0x10",
            "Infinity",
            "NaN",
            "\u{0}",
            "\u{1}",
            "{\u{1}:1}",
            "{\"a\":\"\\ud800\"}",
            "{\"a\":\"\\ud800\\u0041\"}",
            "{\"a\":+1}",
            "{'a':1}",
            "{\"a\";1}",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert_eq!(bad.len(), 36);
        bad.push(deep);
        assert_eq!(bad.len(), 37, "36 documents plus one 2000-deep array");

        let mut scalars: Vec<String> = [
            "123456789",
            "-9223372036854775808",
            "18446744073709551615",
            "999999999999999999999999",
            "true",
            "false",
            "null",
            "[]",
            "{}",
            "0.125",
            "1.79e308",
            "5e-324",
            "1e21",
            "-1e-300",
            "0.1",
            "123456789012345678901234567890",
            "1.7976931348623157e308",
            "\"a\na\"",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect::<Vec<_>>();
        // String values under the private keys: never echoed as strings (the
        // one path that would be input-length-controlled). Their exact
        // outcomes per active key are asserted in
        // `r6_string_values_under_private_keys_are_never_echoed_as_strings`;
        // here they only add their fixed-phrase failures to the counts.
        scalars.push(format!("\"{}\"", "a".repeat(100_000)));
        scalars.push("\"q\\\"q\\u0001\"".to_string());
        let tagged: Vec<String> = [
            "$serde_json::private::Number",
            "$serde_json::private::RawValue",
        ]
        .into_iter()
        .flat_map(|key| {
            scalars
                .iter()
                .map(move |value| format!("{{\"{key}\":{value}}}"))
        })
        .collect();

        #[derive(Default)]
        struct Stats {
            recorded: usize,
            malformed: usize,
            tagged: usize,
            echoed: usize,
            longest: usize,
            longest_literal: usize,
        }
        fn record(stats: &mut Stats, kind: &str, malformed: bool, doc: &str, raw: String) {
            assert!(raw.len() <= SAMPLED_MAX, "{kind} {doc:.60} -> {raw}");
            assert!(
                !raw.chars().any(char::is_control),
                "{kind} {doc:.60} -> {raw}"
            );
            assert_eq!(
                &parser_message(&raw),
                &raw,
                "identity on serde output: {raw}"
            );
            if raw.starts_with("invalid type: ") {
                // A scalar literal serde echoes. (`null`, `sequence`, `map` and an
                // out-of-range `number` are named without one.)
                if let Some(literal) = raw.split('`').nth(1) {
                    assert!(literal.len() <= LITERAL_MAX, "{doc:.60} -> {raw}");
                    stats.echoed += 1;
                    stats.longest_literal = stats.longest_literal.max(literal.len());
                }
            } else {
                // A syntax error. It back-quotes grammar tokens only
                // (``expected `:` ``), never input: every token is short.
                for token in raw.split('`').skip(1).step_by(2) {
                    assert!(
                        token.len() <= 16,
                        "input echoed in a syntax error: {raw:.120}"
                    );
                }
            }
            stats.recorded += 1;
            stats.longest = stats.longest.max(raw.len());
            if malformed {
                stats.malformed += 1;
            } else {
                stats.tagged += 1;
            }
        }

        let mut stats = Stats::default();
        let both = |doc: &str| {
            [
                serde_json::from_slice::<serde_json::Value>(doc.as_bytes())
                    .err()
                    .map(|e| e.to_string()),
                serde_json::from_str::<serde_json::Value>(doc)
                    .err()
                    .map(|e| e.to_string()),
            ]
        };
        for doc in &bad {
            let errors = both(doc);
            assert!(
                errors[0].is_some() && errors[1].is_some(),
                "the malformed battery is feature-independent; this one parsed: {doc:.60}"
            );
            for raw in errors.into_iter().flatten() {
                record(&mut stats, "malformed", true, doc, raw);
            }
        }
        for doc in &tagged {
            for raw in both(doc).into_iter().flatten() {
                record(&mut stats, "private key", false, doc, raw);
            }
        }
        assert_eq!(
            stats.malformed,
            37 * 2,
            "every malformed document fails through both entry points"
        );
        assert_eq!(stats.recorded, stats.malformed + stats.tagged);
        assert!(stats.longest <= SAMPLED_MAX);
        // Which keys are active decides how many documents fail and how many
        // echo a literal. Detected by sentinels, then asserted exactly: a new
        // echo path — or a lost one — cannot pass silently.
        let active = active_keys();
        let (records, echoes) = match (active.number, active.raw_value) {
            (false, false) => (78, 0),
            (true, false) => (116, 10),
            (false, true) => (116, 28),
            (true, true) => (154, 20),
        };
        assert_eq!(
            (stats.recorded, stats.echoed),
            (records, echoes),
            "keys active: {active:?}"
        );
        let Stats {
            recorded,
            malformed,
            tagged,
            echoed,
            longest,
            longest_literal,
        } = stats;
        eprintln!(
            "sampled {recorded} serde messages: {malformed} from 37 malformed documents x 2 entry points, \
             {tagged} from private-key documents ({echoed} echoing a literal, longest literal {longest_literal} bytes); \
             longest {longest} bytes (cap {cap})"
        );
    }

    /// Which private keys serde_json currently gives a meaning to. That
    /// depends on the features a build unifies in, which this crate does not
    /// enable; a non-string scalar under a key is an error only when the key
    /// is active.
    #[derive(Debug, PartialEq, Eq, Clone, Copy)]
    struct ActiveKeys {
        number: bool,
        raw_value: bool,
    }

    fn active_keys() -> ActiveKeys {
        ActiveKeys {
            number: serde_json::from_str::<serde_json::Value>(
                r#"{"$serde_json::private::Number":true}"#,
            )
            .is_err(),
            raw_value: serde_json::from_str::<serde_json::Value>(
                r#"{"$serde_json::private::RawValue":0.125}"#,
            )
            .is_err(),
        }
    }

    /// PR #25 round 6, P2: the round-5 battery said a string value under a
    /// private key "is not echoed" but pinned nothing — a simulated string
    /// echo left it green. A string is never echoed AS A STRING; what happens
    /// instead is fixed, and every fixture below has an asserted outcome for
    /// each active key, through both entry points:
    ///
    /// - `Number` (under `arbitrary_precision`): the string is parsed as a
    ///   number. A non-number is `invalid number`, an empty one `EOF`.
    /// - `RawValue` (under `raw_value`): the string is REPARSED as JSON. Text
    ///   that is not JSON is `expected value` or `EOF`; JSON text is accepted;
    ///   and an inner document carrying the OTHER private key behaves as if
    ///   it were the outer one — so an inner scalar may be echoed, as a
    ///   bounded literal, never as the string that contained it.
    /// - key position and nesting: a private key counts only as the FIRST key
    ///   of its object; `RawValue` inside `RawValue` is reparsed level by
    ///   level, and the depth a header can hold is bounded by escaping.
    #[test]
    fn r6_string_values_under_private_keys_are_never_echoed_as_strings() {
        const NUMBER: &str = "$serde_json::private::Number";
        const RAW: &str = "$serde_json::private::RawValue";
        #[derive(Debug)]
        enum When {
            /// The document parses.
            Parses,
            /// It fails with exactly this message.
            Fails(&'static str),
            /// It parses unless the `Number` key is active too; then it fails
            /// with `invalid type: boolean `<literal>`, …` (an inner echo).
            FailsIfNumber(&'static str),
            /// A number TOKEN inside the inner document. With the `RawValue`
            /// key active it always fails, and the echo is the CATEGORY
            /// (`number`), never the digits (`raw_value` alone stops earlier:
            /// out of range). With the key inactive the document just parses.
            NumberToken,
        }
        let long = "a".repeat(100_000);
        let digits = "1".repeat(4_000);
        // `leaf` wrapped in `depth` RawValue documents: each level's text is
        // what the next one holds, escaped. `as_string` makes a fixture of it.
        let doc_at = |depth: usize, leaf: &str| {
            let mut doc = leaf.to_string();
            for _ in 0..depth {
                doc = format!("{{\"{RAW}\":{}}}", serde_json::to_string(&doc).unwrap());
            }
            doc
        };
        let as_string = |doc: String| serde_json::to_string(&doc).unwrap();
        // a string whose text is itself a document carrying the OTHER private key
        let inner = r#""{\"$serde_json::private::Number\":true}""#;
        let inner_number = as_string(doc_at(1, &format!("{{\"{NUMBER}\":{digits}}}")));
        let cases: [(&str, String, When); 18] = [
            (
                NUMBER,
                "\"abc\"".into(),
                When::Fails("invalid number at line 1 column 1"),
            ),
            (
                NUMBER,
                format!("\"{long}\""),
                When::Fails("invalid number at line 1 column 1"),
            ),
            (
                NUMBER,
                "\"\"".into(),
                When::Fails("EOF while parsing a value at line 1 column 0"),
            ),
            (NUMBER, "\"1.5\"".into(), When::Parses),
            (NUMBER, "\"1e999\"".into(), When::Parses),
            (
                NUMBER,
                "\"123456789012345678901234567890\"".into(),
                When::Parses,
            ),
            (
                RAW,
                format!("\"{long}\""),
                When::Fails("expected value at line 1 column 1"),
            ),
            (
                RAW,
                "\"q\\\"q\\u0001\"".into(),
                When::Fails("expected value at line 1 column 1"),
            ),
            (
                RAW,
                "\"\"".into(),
                When::Fails("EOF while parsing a value at line 1 column 0"),
            ),
            (RAW, "\"true\"".into(), When::Parses),
            (RAW, "\"123456789\"".into(), When::Parses),
            (RAW, "\"1.5\"".into(), When::Parses),
            (RAW, "\"{\\\"a\\\":1}\"".into(), When::Parses),
            (RAW, "\"[1,2]\"".into(), When::Parses),
            (RAW, inner.into(), When::FailsIfNumber("true")),
            // three levels down: each level reparses the one it holds
            (RAW, as_string(doc_at(3, "\"zzz\"")), When::Parses),
            (
                RAW,
                as_string(doc_at(3, "@")),
                When::Fails("expected value at line 1 column 1"),
            ),
            (RAW, inner_number, When::NumberToken),
        ];
        let active = active_keys();
        for (key, value, expected) in &cases {
            let key_active = if *key == NUMBER {
                active.number
            } else {
                active.raw_value
            };
            let doc = format!("{{\"{key}\":{value}}}");
            for raw in [
                serde_json::from_slice::<serde_json::Value>(doc.as_bytes())
                    .err()
                    .map(|e| e.to_string()),
                serde_json::from_str::<serde_json::Value>(&doc)
                    .err()
                    .map(|e| e.to_string()),
            ] {
                let label = format!("{key} : {value:.40}");
                let Some(raw) = raw else {
                    match expected {
                        When::Parses => {}
                        When::Fails(_) => assert!(
                            !key_active,
                            "{label}: parsed, but an error was expected (keys active: {active:?})"
                        ),
                        When::FailsIfNumber(_) => assert!(
                            !key_active || !active.number,
                            "{label}: parsed, but an inner echo was expected (keys active: {active:?})"
                        ),
                        When::NumberToken => assert!(
                            !key_active,
                            "{label}: parsed, but a failure was expected (keys active: {active:?})"
                        ),
                    }
                    continue;
                };
                let want = match expected {
                    When::Parses => panic!("{label}: a parse was expected, got {raw}"),
                    When::Fails(message) => message.to_string(),
                    When::FailsIfNumber(literal) if active.number => format!(
                        "invalid type: boolean `{literal}`, expected string containing a number at line 1 column 36"
                    ),
                    When::FailsIfNumber(_) => panic!("{label}: expected a parse, got {raw}"),
                    When::NumberToken => {
                        // The column is where the inner parse stopped: after the
                        // number, which follows `{"<Number key>":` in the inner text.
                        let column = 2 + NUMBER.len() + 2 + digits.len();
                        if active.number {
                            format!(
                                "invalid type: number, expected string containing a number at line 1 column {column}"
                            )
                        } else {
                            format!("number out of range at line 1 column {column}")
                        }
                    }
                };
                assert!(key_active, "{label}: the key is inactive, yet: {raw}");
                assert_eq!(raw, want, "{label}");
                // The string itself is never echoed — neither its bulk nor its
                // marks — and a number token never its digits.
                assert!(!raw.contains("aaaaaaaaaaaa"), "{label}: {raw:.120}");
                assert!(!raw.contains("q\\\"q"), "{label}: {raw:.120}");
                if matches!(expected, When::NumberToken) {
                    assert!(
                        !raw.contains("1111111111111111"),
                        "{label}: digits echoed: {raw:.160}"
                    );
                }
                assert_eq!(&parser_message(&raw), &raw);
            }
        }

        // A private key counts only as the FIRST key of its object. In any other
        // position it is an ordinary string key: the value stays a string, and
        // nothing parses it.
        let second = format!(
            "{{\"a\":1,\"{NUMBER}\":{}}}",
            serde_json::to_string(&long).unwrap()
        );
        let value: serde_json::Value = serde_json::from_str(&second).unwrap();
        assert_eq!(value[NUMBER].as_str().map(str::len), Some(long.len()));
        assert_eq!(value.get("a"), Some(&serde_json::Value::from(1)));
        // As the first key of a NESTED object it is honoured exactly as at the
        // top level.
        let nested_object = format!(
            "{{\"a\":{{\"{NUMBER}\":{}}}}}",
            serde_json::to_string(&long).unwrap()
        );
        let got = serde_json::from_str::<serde_json::Value>(&nested_object)
            .err()
            .map(|e| e.to_string());
        if active.number {
            assert_eq!(got.as_deref(), Some("invalid number at line 1 column 1"));
        } else {
            assert_eq!(got, None, "keys active: {active:?}");
        }

        // Nesting `RawValue` inside `RawValue`: every level escapes the one it
        // holds, so the size nearly doubles per level. Model a level by its
        // counts of backslashes, quotes and other bytes — the model is checked
        // against real nesting for shallow depths, so no large string is built.
        // The map is monotone in all three counts and the empty leaf is the
        // smallest, so the empty leaf bounds EVERY leaf from below.
        let model = |depth: usize, leaf: (usize, usize, usize)| {
            let (mut backslashes, mut quotes, mut other) = leaf;
            for _ in 0..depth {
                // escaping doubles every backslash and adds one before every
                // quote; wrapping adds `{"<key>":"` and `"}`: 4 quotes, key + 3
                (backslashes, quotes, other) =
                    (2 * backslashes + quotes, quotes + 4, other + RAW.len() + 3);
            }
            backslashes + quotes + other
        };
        for depth in 0..=12 {
            assert_eq!(
                model(depth, (0, 0, 1)),
                doc_at(depth, "1").len(),
                "depth {depth}"
            );
        }
        assert_eq!(model(16, (0, 0, 1)), 262_669);
        assert_eq!(model(20, (0, 0, 1)), 4_194_961);
        let cap = crate::safetensors::MAX_HEADER_BYTES as usize;
        assert!(model(24, (0, 0, 0)) < cap, "{}", model(24, (0, 0, 0)));
        assert!(model(25, (0, 0, 0)) >= cap, "{}", model(25, (0, 0, 0)));
    }
}
