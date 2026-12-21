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
/// column. They do not echo input text, with one bounded exception: under the
/// `arbitrary_precision` feature (not enabled by this crate, but a downstream
/// crate can enable it through feature unification) a document carrying
/// serde's private `$serde_json::private::Number` key yields
/// ``invalid type: integer `<n>`, …`` — one integer literal, at most 20
/// digits. The longest of the 37 messages sampled in the test battery (two
/// feature configurations) is 81 bytes. The cap is a last-resort backstop —
/// a cut keeps the tail, where the position is — not a bound any sampled
/// message reaches; that is evidence, not proof.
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
/// character costs six bytes, as `\u{1f}`, and nothing is emitted past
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

    /// EVIDENCE for "the backstop is unreachable through serde", not proof:
    /// a battery of malformed documents that are invalid under EVERY
    /// serde_json feature configuration (PR #25 round 4: the first battery
    /// included out-of-range numbers, which `arbitrary_precision` accepts),
    /// parsed as `Value` — every message well under the cap, free of control
    /// characters, and left untouched by `parser_message`.
    #[test]
    fn serde_messages_do_not_trip_the_backstop_sampled() {
        let deep = "[".repeat(2000);
        let bad: Vec<&str> = vec![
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
        ];
        assert_eq!(bad.len(), 36, "battery size is part of the claim");
        let mut longest = 0usize;
        for input in bad.iter().chain([&deep.as_str()]) {
            let raw = serde_json::from_str::<serde_json::Value>(input)
                .expect_err(
                    "every battery entry must fail to parse, in every feature configuration",
                )
                .to_string();
            assert!(
                raw.len() <= MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES,
                "{input:?} -> {raw:?}"
            );
            assert!(!raw.chars().any(char::is_control), "{input:?} -> {raw:?}");
            assert_eq!(
                &parser_message(&raw),
                &raw,
                "identity on serde output: {raw:?}"
            );
            longest = longest.max(raw.len());
        }

        // The one place serde echoes input at all: under `arbitrary_precision`
        // a private-number document is an error naming ONE integer literal;
        // under the default features it is simply an object. Either way the
        // message is within the cap and untouched.
        let tagged = "{\"$serde_json::private::Number\":123456789}";
        if let Err(e) = serde_json::from_str::<serde_json::Value>(tagged) {
            let raw = e.to_string();
            assert!(raw.contains("integer `123456789`"), "{raw}");
            assert!(raw.len() <= MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES, "{raw}");
            assert_eq!(&parser_message(&raw), &raw);
            longest = longest.max(raw.len());
        }
        eprintln!(
            "sampled {} serde messages; longest {longest} bytes (cap {MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES})",
            bad.len() + 1
        );
    }
}
