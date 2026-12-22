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
/// column, and they do not echo input. Both parsers that route a message
/// here — the safetensors header and the declared model spec — read into an
/// untyped `serde_json::Value`; for such a target, input is echoed in exactly
/// one kind of place: a document carrying one of serde's private keys, which
/// have a meaning only under a feature this crate does not enable but a
/// downstream crate can unify in. (A TYPED target would echo a string given
/// where a number is expected — the reason the header is not read into one.)
/// What is echoed is ONE scalar literal or a category, bounded by serde's
/// own formatting rather than by the input:
///
/// - an integer that fits u64 or i64 is echoed with its digits — at most 20:
///   ``invalid type: integer `42`, …`` — under either key;
/// - a boolean is echoed as a literal; `null`, a sequence and a map as
///   categories — under either key;
/// - under `arbitrary_precision` every OTHER number — a negative zero, an
///   exponent form, a float, an out-of-range integer — is the category
///   ``invalid type: number, …``;
/// - under `raw_value` ALONE a number that is not such an integer but PARSES
///   as a finite f64 — a float, or an integer beyond u64 and i64 — is echoed
///   in serde's shortest form: FIXED notation for zero and for magnitudes
///   from `1e-5` up to below `1e16` (`` `1.5` ``, `` `100.0` ``,
///   `` `-0.000011133103624439069` ``, `` `0.0` ``), SCIENTIFIC outside
///   them (`` `1e-6` ``, `` `1e+16` ``,
///   `` `1.7976931348623157e+308` ``) — checked on both sides of each
///   boundary and on every value the test's scan has serde print. The
///   literal is at most 24 bytes in EITHER form. A number that overflows f64
///   is `number out of range` before a
///   type check: 308 nines parse, 309 do not — with both keys on it parses
///   instead, `arbitrary_precision` keeping it as a number. (PR #25 rounds 7
///   and 8: this
///   said "23 bytes", then "WITH an exponent" — one sample's form taken for
///   the rule. It is not Rust's `Display`, which never uses an exponent and
///   would print 309 digits for `f64::MAX`.)
///
/// `$serde_json::private::Number` (`arbitrary_precision`) expects a string
/// and parses it as a number, so a string is never echoed as a string. A
/// malformed number is `invalid number` (`"abc"`, `"1x"`, `"01"`); an
/// INCOMPLETE one ends in `EOF` (`"1e"`, `"-"`, `"1e+"`); an empty one is
/// `EOF` at column 0.
/// `$serde_json::private::RawValue` (`raw_value`) expects a string and
/// REPARSES it as JSON, and the FIRST error wins: text that is not JSON
/// fails with a fixed syntax phrase (`expected value`, `trailing
/// characters`, `trailing comma`, `EOF while parsing a value`, `number out
/// of range`, `invalid number`, …); a string that IS JSON is reparsed under
/// the same feature, range and depth limits as the document itself, each
/// parse counting its own depth and reporting the reparsed text's OWN
/// coordinates, bounded by that text's length — itself never more than the
/// document's. Nested 128 levels deep is `recursion limit exceeded at line
/// L column C`, reported just after the opening delimiter that brings the
/// nesting depth to 128, in the reparsed text's own bytes and lines: for
/// nested arrays with nothing before them, line 1, column 128 (127 levels
/// parse). What comes before that delimiter moves the position as it moves
/// any byte count — on the same line, the column; across a newline, the
/// line — and a completed sibling CONTAINER (an opening delimiter with no
/// net depth) does not move the depth. A
/// number that overflows f64, `1e999`, is `number out of range` unless
/// `arbitrary_precision` is on, when it parses. And an inner document
/// carrying a private key behaves as the outer one — its type
/// error is raised BEFORE trailing garbage is reached (a string holding
/// `{"…RawValue":42} x` gives ``invalid type: integer `42`, …``, although it
/// is not valid JSON). An inner scalar may thus be echoed, as a bounded
/// literal, never as the string that contained it. Only the FIRST key of an
/// object is examined, at any depth. A `RawValue` string may nest the
/// `RawValue` key; each level escapes the one inside it, so the size nearly
/// doubles per level and a 100 MB header holds fewer than 25.
///
/// The longest message a header-bounded input can produce is therefore
/// ``invalid type: integer `<20 digits>`, expected string containing a number
/// at line <8 digits> column <8 digits>`` — 114 bytes. Both coordinates are
/// counted in bytes of the input (serde_json 1.0.154: line − 1 + column ≤
/// input length), so at the 100 MB cap their digits sum to at most 16 — a
/// 9-digit line leaves the other at most one. Eight and eight is attainable,
/// and is built in the test, as is the float shape's bound: 68 fixed bytes +
/// a literal of at most 24 + the same 16 = 108. (PR #25 round 7,
/// P3: this said 101, one sample. Round 8, P2: 116 and 110, two 9-digit
/// coordinates assumed at once.) A spec string of no bounded length adds
/// only the digits of its line and column.
///
/// The sampled battery — 37 malformed documents, asserted invalid through
/// both entry points in every feature configuration, plus both private keys
/// with twenty values each, under four feature configurations — is EVIDENCE
/// for this, not proof. The longest message on record is that 114-byte
/// witness; the 105-byte sample round 7 cited (the 20-digit integer after
/// 100,000 bytes of leading whitespace, at column 100052) is pinned beside
/// it, with both bounds, by
/// `r7_float_tokens_under_raw_value_alone_echo_in_shortest_form`. The cap is
/// a last-resort backstop — a cut keeps the tail, where the position is —
/// not a bound any sampled message approaches.
pub(crate) const MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES: usize = 256;

/// Bytes of TAIL kept when a parser message is cut: the tail is where a
/// parser puts the position.
const PARSER_MESSAGE_TAIL_BYTES: usize = 64;

/// Render a message generated by a parser (serde) for a diagnostic.
///
/// Unlike [`bounded_excerpt`] this does not escape quotes or backslashes: the
/// only backslashes in a parser message are serde's own — the fixed
/// `\u0000-\u001F` of its control-character phrase, the same for every
/// control character, not an escape of the one met — and doubling them
/// garbles it.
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
    /// control characters". The rendered size is the ESCAPED length of the
    /// kept prefix plus the stamp — and the kept prefix is the first 64
    /// bytes, backed up to a character boundary when byte 64 splits one, so
    /// 61 to 64 bytes are kept. 82 is the case of 64 kept bytes that need no
    /// escape; an apostrophe needs a two-byte escape, and a control character
    /// costs two, five or six. Pin the rendered size per class of kept byte,
    /// so the docs cannot drift from the renderer again. (Round 6, P2: the
    /// stamp assertion was 64-bit-only. Round 7, P3: "82 when no escape is
    /// needed" omitted the boundary condition.)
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
        // Byte 64 splits a character: the kept prefix is backed up to its
        // start. 33,333 three-byte characters and one ASCII byte are 100,000
        // bytes needing no escape — and render 81, because 21 characters fit.
        // The WHOLE rendering is asserted, so that a wrong length in the
        // stamp cannot hide behind a right total (round 8, P3: a mutant
        // stamping `100001` passed a length-only assertion).
        let split = format!("{}a", "漢".repeat(N / 3));
        assert_eq!(split.len(), N);
        assert_eq!(
            bounded_excerpt(&split),
            format!("{}... ({N} bytes)", &split[..63])
        );
        assert_eq!(bounded_excerpt(&split).len(), 63 + STAMP);
        // An escape inside the kept prefix makes up the difference: 62 ASCII
        // bytes, an apostrophe, then the split character — 63 bytes kept, 64
        // rendered, so 82 again. Size is not a function of "needs an escape".
        let offset = format!("{}'{}x", "x".repeat(62), "漢".repeat((N - 64) / 3));
        assert_eq!(offset.len(), N);
        assert_eq!(
            bounded_excerpt(&offset),
            format!("{}\\'... ({N} bytes)", "x".repeat(62))
        );
        assert_eq!(bounded_excerpt(&offset).len(), 64 + STAMP);
        // Fewer kept bytes, MORE rendered: 63 bytes of U+001F before a split
        // three-byte character keep 63 bytes and render 63 x 6 + the stamp.
        // (Round 8, P2: the docs said "fewer kept bytes render fewer".)
        let control = format!("{}漢{}", "\u{1f}".repeat(63), "x".repeat(N - 66));
        assert_eq!(control.len(), N);
        assert_eq!(
            bounded_excerpt(&control),
            format!("{}... ({N} bytes)", "\\u{1f}".repeat(63))
        );
        assert_eq!(bounded_excerpt(&control).len(), 63 * 6 + STAMP);
        // A setback of TWO: byte 64 — the last byte of the window — is the
        // SECOND byte of a three-byte character occupying bytes 63–65; the
        // cut backs up two bytes and keeps 62. And of THREE: byte 64 is the
        // THIRD byte of a four-byte character occupying bytes 62–65 — 61
        // kept. (Round 9, P3: with only the
        // one-byte setback pinned, a renderer that backs up three bytes
        // whenever the byte before the cut is a continuation byte — right
        // for setbacks of one and three — passed every test, and so did one
        // that mis-stamps a two-byte setback.)
        let split2 = format!("{}漢{}", "x".repeat(62), "y".repeat(N - 65));
        assert_eq!(split2.len(), N);
        assert_eq!(
            bounded_excerpt(&split2),
            format!("{}... ({N} bytes)", "x".repeat(62))
        );
        assert_eq!(bounded_excerpt(&split2).len(), 62 + STAMP);
        let split3 = format!("{}\u{1D11E}{}", "x".repeat(61), "y".repeat(N - 65));
        assert_eq!(split3.len(), N);
        assert_eq!(
            bounded_excerpt(&split3),
            format!("{}... ({N} bytes)", "x".repeat(61))
        );
        assert_eq!(bounded_excerpt(&split3).len(), 61 + STAMP);
        // A split TWO-byte character: 63 x's, then `é` (bytes 64 and 65) —
        // byte 64 is its first byte, so the cut backs up one byte and keeps
        // the 63. The same length as the 81-byte row above, different
        // content: a renderer that steps FORWARD past a split character
        // keeps the `é` — 65 bytes, 83 rendered — which the length shows,
        // and the whole rendering shows again, with the content. (Round 10,
        // P3.)
        let split_2 = format!("{}é{}", "x".repeat(63), "y".repeat(N - 65));
        assert_eq!(split_2.len(), N);
        assert_eq!(
            bounded_excerpt(&split_2),
            format!("{}... ({N} bytes)", "x".repeat(63))
        );
        assert_eq!(bounded_excerpt(&split_2).len(), 63 + STAMP);
        // A space right before a split two-byte character: 62 x's, a space
        // (byte 63), then `é` (bytes 64 and 65). The 62 x's and the space
        // are kept — 63 bytes, rendered 81, as in the row above — but the
        // LAST kept byte is whitespace: a renderer that trims trailing ASCII
        // whitespace after backing up keeps 62 and renders 80. (Round 11: the
        // one renderer mutation found to survive the six rows above.)
        let split_2_space = format!("{} é{}", "x".repeat(62), "y".repeat(N - 65));
        assert_eq!(split_2_space.len(), N);
        assert_eq!(
            bounded_excerpt(&split_2_space),
            format!("{} ... ({N} bytes)", "x".repeat(62))
        );
        assert_eq!(bounded_excerpt(&split_2_space).len(), 63 + STAMP);
        // Four renderers the round-12 reviewer found to survive the rows
        // above, each with the row that kills it: one that trims LEADING
        // whitespace (a leading space is kept like any other printable
        // byte); one that steps forward over a four-byte character split
        // after one or two of its bytes (the window then ends at 63 or 62
        // x's — `\u{1D11E}` is never kept); and one that rounds the stamped
        // length down to an even number (an odd length is stamped odd).
        let leading = format!(" {}é{}", "x".repeat(62), "y".repeat(N - 65));
        assert_eq!(leading.len(), N);
        assert_eq!(
            bounded_excerpt(&leading),
            format!(" {}... ({N} bytes)", "x".repeat(62))
        );
        for kept in [62, 63] {
            let four = format!("{}\u{1D11E}{}", "x".repeat(kept), "y".repeat(N - 4 - kept));
            assert_eq!(four.len(), N);
            assert_eq!(
                bounded_excerpt(&four),
                format!("{}... ({N} bytes)", "x".repeat(kept))
            );
        }
        let odd = format!("{}é{}", "x".repeat(63), "y".repeat(99_999 - 65));
        assert_eq!(odd.len(), 99_999);
        assert_eq!(
            bounded_excerpt(&odd),
            format!("{}... ({} bytes)", "x".repeat(63), 99_999)
        );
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
    /// text is not doubled and the position tail is not cut (PR #25
    /// round 3: `bounded_excerpt` turned an 81-byte message into
    /// `…string a... (81 bytes)`, hiding the `at line 1 column …` tail).
    /// The text below is SYNTHETIC — only its shape is exercised here. For
    /// the real three bytes `22 01 22` serde reports column 2, and the
    /// same fixed `\u0000-\u001F` phrase for every control character.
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
    ///   the ONLY input serde ever echoes — as ONE scalar literal (an integer, a
    ///   boolean, or an f64 with `raw_value` alone) or not at all: every other
    ///   number, `null`, a sequence and a map are named by category.
    ///
    /// (PR #25 round 5, P2: the first version claimed "one integer literal,
    /// only under `arbitrary_precision`" — but `RawValue` echoes floats and
    /// `Number` echoes booleans too — and printed `bad.len() + 1` as the
    /// count whatever was recorded, with a maximum taken over one more.)
    ///
    /// (PR #25 round 7, P2: the counter recognised a literal by its backticks
    /// only. serde prints an echoed STRING in double quotes, so a `visit_str`
    /// echo was invisible to it: a patched serde_json that echoed strings left
    /// the suite green. An `invalid type` message must now carry either a
    /// short literal or a known category, and may not contain a double quote.)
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
        /// The longest scalar literal serde may echo: an f64 in shortest form, fixed
        /// or scientific — 24 bytes at most; an integer is at most 20. Both are pinned by
        /// `r7_float_tokens_under_raw_value_alone_echo_in_shortest_form`.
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
            if let Some(after_type) = raw.strip_prefix("invalid type: ") {
                // serde prints `Unexpected::Str` in DOUBLE quotes. No private-key
                // path may ever produce one — a string echo is the one input-
                // length-controlled case — so it is rejected by its shape, not
                // counted. (PR #25 round 7, P2: this counter recognised a
                // literal by its backticks only, so a serde `visit_str` that
                // echoed a string left the suite green.)
                assert!(
                    !raw.contains('"'),
                    "a string value is echoed: {kind} {doc:.60} -> {raw:.160}"
                );
                if let Some(literal) = raw.split('`').nth(1) {
                    // A scalar literal serde echoes: an integer, a boolean, or
                    // (with `raw_value` alone) an f64 in shortest form.
                    assert!(literal.len() <= LITERAL_MAX, "{doc:.60} -> {raw}");
                    stats.echoed += 1;
                    stats.longest_literal = stats.longest_literal.max(literal.len());
                } else {
                    // Named WITHOUT a literal: the category `number`, or `null`,
                    // `sequence`, `map`. Any other shape has never been seen —
                    // fail rather than skip it silently.
                    let category = after_type.split(',').next().unwrap_or_default();
                    assert!(
                        matches!(category, "number" | "null" | "sequence" | "map"),
                        "an `invalid type` message with neither a literal nor a known category: {raw:.160}"
                    );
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
        // echo under a private key — or a lost one — changes these counts.
        // (A new fixed phrase elsewhere in serde's messages is not seen
        // here: the documents, not every message, are what is enumerated.)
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
    /// is active. Both probes use a BOOLEAN on purpose: with
    /// `arbitrary_precision` every float goes through `NumberFromString`, so
    /// a float can fail to parse for reasons that have nothing to do with
    /// the key (round 8: under a simulated all-strings-echoed serde the float
    /// probe misreported `raw_value` as active).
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
                r#"{"$serde_json::private::RawValue":true}"#,
            )
            .is_err(),
        }
    }

    /// PR #25 rounds 7 and 8 (the author's own probes — not findings of
    /// either round): what serde echoes for number tokens, and how long a
    /// message can be.
    ///
    /// With `arbitrary_precision` on, every number that is not an integer
    /// within u64/i64 is the category `number`. With `raw_value` ALONE a
    /// number that is not such an integer but parses as a finite f64 — a
    /// float, or an integer beyond range — is echoed in serde's shortest
    /// form: FIXED notation for zero and for magnitudes from `1e-5` up to
    /// below `1e16` (`1.5`, `100.0`, `-0.000011133103624439069`, `0.0`),
    /// SCIENTIFIC outside them (`1e-6`, `1e+16`, `5e-324`,
    /// `1.7976931348623157e+308`) — checked on both sides of each boundary
    /// and on every value serde prints in the scan, classifying the value
    /// PRINTED, recovered from its literal, never the sample: the default
    /// float parsing is not correctly rounded (round 9, P2). The literal is
    /// at most 24 bytes in EITHER form. A number that overflows f64 is
    /// `number out of range` before any type check: 308 nines parse, 309 do
    /// not. That is not Rust's `Display`, which never uses an exponent and
    /// would print 309 digits for `f64::MAX`. (Round 7 said "WITH an
    /// exponent"; round 8, P2: `1e2` echoes `100.0`.)
    ///
    /// The scan is the witness for the maximum: 200,000 bit patterns from a
    /// fixed seed, of which 199,904 are finite and rendered — 96 are not
    /// numbers — and the longest literal is 24 bytes in each form. The
    /// literal is the shortest form of the value serde_json PARSED, which is
    /// not always the token's exact value: its default float parsing is not
    /// correctly rounded (that is its `float_roundtrip` feature) and the
    /// scan met deviations of one and two units in the last place. So no
    /// round-trip is asserted.
    ///
    /// The bound. An `invalid type` message is a fixed part, the literal,
    /// and the line and column. serde_json counts both in bytes of the input
    /// (1.0.154: line − 1 + column ≤ input length), so for a document under
    /// the 100 MB cap their DIGITS sum to at most 16 — a 9-digit line leaves
    /// the other at most one. The longest message of any shape is therefore
    /// the `Number` key given a 20-digit integer at an 8-digit line and
    /// column: 78 + 20 + 16 = 114 bytes; the float shape's is 68 + 24 + 16 =
    /// 108. Both are BUILT here, from real documents of 20,000,052 and
    /// 20,000,058 bytes, not estimated. (Round 7 said 116 and 110, assuming
    /// two 9-digit coordinates at once; round 8, P2.)
    #[test]
    fn r7_float_tokens_under_raw_value_alone_echo_in_shortest_form() {
        const NUMBER: &str = "$serde_json::private::Number";
        const RAW: &str = "$serde_json::private::RawValue";
        const CAP: usize = crate::safetensors::MAX_HEADER_BYTES as usize;
        let active = active_keys();
        // the column just after a token that follows `{`, `"`, the key, `"`, `:`
        let column_after = |key: &str, token: &str| 2 + key.len() + 2 + token.len();
        let message = |doc: &str| {
            serde_json::from_str::<serde_json::Value>(doc)
                .err()
                .map(|e| e.to_string())
        };
        let keyed = |key: &str, token: &str| message(&format!("{{\"{key}\":{token}}}"));
        let digits = |mut n: usize| {
            let mut d = 1;
            while n >= 10 {
                n /= 10;
                d += 1;
            }
            d
        };

        // The most digits a line and a column can carry together. With
        // `line - 1 + column <= input length`, a line of `dl` digits and a
        // column of `dc` digits need at least (10^(dl-1) - 1) + 10^(dc-1)
        // bytes, and that is enough; so take every feasible split's larger
        // sum. Checked against trying every split where that is affordable.
        let position_digits = |input: usize| {
            // a column of at least one
            let column_at_least_one = (1..=digits(input + 1))
                .flat_map(|dl| (1..=digits(input.max(1))).map(move |dc| (dl, dc)))
                .filter(|&(dl, dc)| {
                    10usize.pow(dl as u32 - 1) - 1 + 10usize.pow(dc as u32 - 1) <= input
                })
                .map(|(dl, dc)| dl + dc)
                .max()
                .unwrap_or(0);
            // column 0 is a position too (`at line 1 column 0`), and costs nothing
            column_at_least_one.max(digits(input + 1) + 1)
        };
        for input in [
            0usize, 1, 9, 10, 11, 99, 100, 101, 999, 1_000, 10_000, 99_999,
        ] {
            let exhaustive = (0..=input)
                .map(|before| digits(before + 1) + digits(input - before))
                .max()
                .unwrap();
            assert_eq!(position_digits(input), exhaustive, "input {input}");
        }
        assert_eq!(position_digits(CAP), 16);
        // a 9-digit line leaves the column at most one digit
        assert_eq!(digits(100_000_000usize) + digits(CAP - 99_999_999), 10);

        // An 8-digit line and an 8-digit column: 10^7 - 1 newlines, then
        // 10^7 spaces, then the document — line 10000000, and the column is
        // 10^7 more than the document gives.
        let positioned = |key: &str, token: &str| {
            let doc = format!(
                "{}{}{{\"{key}\":{token}}}",
                "\n".repeat(10_000_000 - 1),
                " ".repeat(10_000_000)
            );
            assert!(doc.len() <= CAP, "{}", doc.len());
            message(&doc).expect("an echo")
        };
        let column_there = |key: &str, token: &str| 10_000_000 + column_after(key, token);
        let nines = |n: usize| "9".repeat(n);

        if active.number {
            // both keys on: a float, an out-of-range integer, or an overflow
            // is a category (with `arbitrary_precision` ALONE the `RawValue`
            // key is an ordinary one, and such a document parses)
            if active.raw_value {
                for token in [
                    "1.5",
                    "1e21",
                    "5e-324",
                    "1.7976931348623157e308",
                    "18446744073709551616",
                    "-0",
                    nines(309).as_str(),
                ] {
                    let want = format!(
                        "invalid type: number, expected raw value at line 1 column {}",
                        column_after(RAW, token)
                    );
                    assert_eq!(keyed(RAW, token).as_deref(), Some(want.as_str()), "{token}");
                }
            }
            let small = keyed(NUMBER, "18446744073709551615").expect("an echo");
            assert_eq!(
                small,
                "invalid type: integer `18446744073709551615`, expected string containing a \
                 number at line 1 column 52"
            );
            // the fixed part of this shape, from a real message
            let fixed = small.len() - 20 - 1 - digits(52);
            let witness = positioned(NUMBER, "18446744073709551615");
            assert_eq!(
                witness,
                format!(
                    "invalid type: integer `18446744073709551615`, expected string containing a \
                     number at line 10000000 column {}",
                    column_there(NUMBER, "18446744073709551615")
                )
            );
            assert_eq!(witness.len(), fixed + 20 + position_digits(CAP));
            assert_eq!(witness.len(), 114);
            // the 105-byte sample round 7 cited: that integer after 100,000
            // bytes of leading whitespace, at column 100052 (78 + 20 + 1 + 6)
            let sample = message(&format!(
                "{}{{\"{NUMBER}\":18446744073709551615}}",
                " ".repeat(100_000)
            ))
            .expect("an echo");
            assert_eq!(
                sample,
                "invalid type: integer `18446744073709551615`, expected string containing a \
                 number at line 1 column 100052"
            );
            assert_eq!(sample.len(), 105);
            return;
        }
        if !active.raw_value {
            // neither key active: nothing is echoed, so there is nothing to observe
            assert_eq!(keyed(RAW, "true"), None);
            return;
        }

        // `raw_value` alone: the vocabulary, exactly — both notations, the
        // extrema, negative zero, and integers beyond range as floats
        for (token, literal) in [
            ("1.5", "1.5"),
            ("0.1", "0.1"),
            ("1e2", "100.0"),
            ("1e15", "1000000000000000.0"),
            ("1e16", "1e+16"),
            ("1234567890123456.7", "1234567890123456.8"),
            ("1.0000001e16", "1.0000001e+16"),
            ("1e21", "1e+21"),
            ("1e-5", "0.00001"),
            ("1e-999", "0.0"),
            ("1e-6", "1e-6"),
            ("9.9999999e-5", "0.000099999999"),
            ("9.999999e-6", "9.999999e-6"),
            ("1e-7", "1e-7"),
            ("5e-324", "5e-324"),
            ("2.2250738585072014e-308", "2.2250738585072014e-308"),
            ("1.7976931348623157e308", "1.7976931348623157e+308"),
            ("-1.7976931348623157e308", "-1.7976931348623157e+308"),
            ("-1.2345678901234567e-308", "-1.2345678901234567e-308"),
            ("-0.000011133103624439069", "-0.000011133103624439069"),
            ("18446744073709551616", "1.8446744073709552e+19"),
            ("-9223372036854775809", "-9.223372036854776e+18"),
            ("-0", "-0.0"),
            ("-1e-999", "-0.0"),
            ("0.0", "0.0"),
        ] {
            let want = format!(
                "invalid type: floating point `{literal}`, expected raw value at line 1 column {}",
                column_after(RAW, token)
            );
            assert_eq!(keyed(RAW, token).as_deref(), Some(want.as_str()), "{token}");
        }
        // a number that overflows f64 fails BEFORE any type check: 308
        // nines are a finite float and are echoed; 309 are out of range
        assert!(
            keyed(RAW, &nines(308))
                .unwrap()
                .starts_with("invalid type: floating point `"),
        );
        for token in ["1e999", nines(309).as_str(), nines(400).as_str()] {
            let want = format!(
                "number out of range at line 1 column {}",
                column_after(RAW, token)
            );
            assert_eq!(keyed(RAW, token).as_deref(), Some(want.as_str()), "{token}");
        }
        // the float shape's bound, from a real message
        let small = keyed(RAW, "-1.2345678901234567e-308").expect("an echo");
        assert_eq!(small.len(), 68 + 24 + 1 + digits(58));
        let witness = positioned(RAW, "-1.2345678901234567e-308");
        assert_eq!(
            witness,
            format!(
                "invalid type: floating point `-1.2345678901234567e-308`, expected raw value at \
                 line 10000000 column {}",
                column_there(RAW, "-1.2345678901234567e-308")
            )
        );
        assert_eq!(witness.len(), 68 + 24 + position_digits(CAP));
        assert_eq!(witness.len(), 108);

        // the scan: every finite float's literal is serde's shortest form —
        // at most 24 bytes in either notation, and a finite number
        const PREFIX: &str = "invalid type: floating point `";
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let (mut longest_fixed, mut longest_scientific, mut scanned) = (0, 0, 0);
        for _ in 0..200_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let f = f64::from_bits(state);
            if !f.is_finite() {
                // not a JSON number token
                continue;
            }
            let token = format!("{f:e}");
            let suffix = format!(
                "`, expected raw value at line 1 column {}",
                column_after(RAW, &token)
            );
            let raw = keyed(RAW, &token).unwrap_or_else(|| panic!("{token} parsed"));
            assert!(
                raw.starts_with(PREFIX) && raw.ends_with(&suffix),
                "{token} -> {raw}"
            );
            let literal = &raw[PREFIX.len()..raw.len() - suffix.len()];
            assert!(literal.len() <= 24, "{token} -> {literal}");
            // Which notation is a property of the value serde PRINTED — and
            // that is not always the sample `f`: the default float parsing
            // is not correctly rounded, so it may differ from `f` by a ulp
            // (round 9, P2: `9.999999999999999e-6` is printed as `0.00001`).
            // The literal is the shortest form of the printed value, so
            // parsing it back recovers exactly that value. Classify it.
            let printed: f64 = literal.parse().expect("a finite literal");
            assert!(printed.is_finite(), "{token} -> {literal}");
            // and that IS the value serde parsed: its own f64 target agrees,
            // for every value of the scan, under either build
            assert_eq!(
                serde_json::from_str::<f64>(&token).ok(),
                Some(printed),
                "{token} -> {literal}: the printed value is not the parsed one"
            );
            // FIXED for zero and for magnitudes from 1e-5 up to below 1e16,
            // SCIENTIFIC outside them — on both sides of each boundary in
            // the fixtures above, and here on every value printed
            let fixed = printed == 0.0 || (1e-5..1e16).contains(&printed.abs());
            assert_eq!(
                !literal.contains('e'),
                fixed,
                "{token} -> {literal}: notation"
            );
            if literal.contains('e') {
                longest_scientific = longest_scientific.max(literal.len());
            } else {
                longest_fixed = longest_fixed.max(literal.len());
            }
            scanned += 1;
        }
        assert_eq!(scanned, 199_904, "of 200,000 bit patterns, the finite ones");
        assert_eq!(
            longest_fixed, 24,
            "the scan must reach the bound it asserts"
        );
        assert_eq!(longest_scientific, 24, "in each notation");

        // The adjacent value: the sample and the printed value fall on
        // OPPOSITE sides of the 1e-5 boundary under the default build.
        // Classifying the sample fails here; classifying the printed value
        // holds under either build. Measured on serde_json 1.0.154.
        let adjacent = "9.999999999999999e-6";
        let below = f64::from_bits(1e-5f64.to_bits() - 1);
        assert_eq!(adjacent.parse::<f64>(), Ok(below));
        let suffix = format!(
            "`, expected raw value at line 1 column {}",
            column_after(RAW, adjacent)
        );
        let message = keyed(RAW, adjacent).expect("the adjacent value parses");
        let literal = &message[PREFIX.len()..message.len() - suffix.len()];
        let printed: f64 = literal.parse().unwrap();
        // serde's own f64 target parses the very value it prints here
        assert_eq!(serde_json::from_str::<f64>(adjacent).ok(), Some(printed));
        assert_eq!(
            !literal.contains('e'),
            printed == 0.0 || (1e-5..1e16).contains(&printed.abs()),
            "{adjacent} -> {literal}: notation"
        );
        if serde_json::from_str::<f64>(adjacent).ok() == Some(below) {
            // correctly rounded (`float_roundtrip` unified in)
            assert_eq!((literal, printed), (adjacent, below));
        } else {
            // the default: one ulp high, and printed as that value
            assert_eq!((literal, printed), ("0.00001", 1e-5));
        }
    }

    /// PR #25 round 6, P2: the battery said a string under a private key
    /// "is not echoed" but pinned nothing — a simulated string echo left it
    /// green. A string is never echoed AS A STRING; what happens instead is
    /// fixed, and every fixture below has an asserted outcome for each active
    /// key, through both entry points:
    ///
    /// - `Number` (under `arbitrary_precision`): the string is parsed as a
    ///   number. A malformed one is `invalid number` (`abc`, `1x`, `01`); an
    ///   INCOMPLETE one ends in `EOF` (`1e`, `-`, `1e+`); an empty one is
    ///   `EOF` at column 0. (Round 8, P2: this said a non-number is
    ///   `invalid number` — an incomplete number is not one.)
    /// - `RawValue` (under `raw_value`): the string is REPARSED as JSON, and
    ///   the FIRST error wins. Text that is not JSON fails with one of
    ///   serde's fixed syntax phrases (`expected value`, `EOF while parsing a
    ///   value`, `trailing characters`, `trailing comma`, `number out of
    ///   range`, …); a string that IS JSON is reparsed under the same
    ///   feature, range and depth limits as the document itself, each parse
    ///   counting its own depth and reporting the reparsed text's own
    ///   coordinates, bounded by that text's length (127 levels of nesting
    ///   parse, 128 do not). The position is the one the rustdoc on
    ///   `MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES` states: just after the
    ///   opening delimiter that brings the depth to 128. The table at the
    ///   end of this test pins it for arrays, objects, a leading space, a
    ///   newline and completed siblings.
    ///   `1e999` is out of range only without `arbitrary_precision`; and an inner document carrying a
    ///   private key behaves as if it were the outer one — its type error is
    ///   raised BEFORE trailing garbage is reached, so `{"…RawValue":42} x`
    ///   is ``invalid type: integer `42`, …`` although it is not valid JSON
    ///   — so an inner scalar may be echoed, as a bounded literal, never as
    ///   the string that contained it.
    /// - a number TOKEN under an inner `Number` key is echoed as serde met
    ///   it: an integer that fits u64 or i64 WITH ITS DIGITS (at most 20),
    ///   every other number as the category `number`. (Round 7, P2: this
    ///   said "never its digits" on the strength of one oversized token.)
    /// - key position and nesting: a private key counts only as the FIRST key
    ///   of its object; `RawValue` inside `RawValue` is reparsed level by
    ///   level, and the depth a header can hold is bounded by escaping.
    #[test]
    fn r6_string_values_under_private_keys_are_never_echoed_as_strings() {
        const NUMBER: &str = "$serde_json::private::Number";
        const RAW: &str = "$serde_json::private::RawValue";
        #[derive(Debug)]
        enum When<'a> {
            /// The document parses.
            Parses,
            /// It fails with exactly this message.
            Fails(&'a str),
            /// It parses unless the `Number` key is active too; then it fails
            /// with `invalid type: boolean `<literal>`, …` (an inner echo).
            FailsIfNumber(&'a str),
            /// It parses unless the `RawValue` key is active; then the inner
            /// document's type error on this INTEGER literal is raised —
            /// before any trailing garbage in the string is reached.
            FailsIfRawValue(&'a str),
            /// It parses unless the `RawValue` key is active; then the inner
            /// document is reparsed under serde's own limits and fails with
            /// exactly this message.
            FailsIfRawValueMessage(&'a str),
            /// It fails with exactly this message unless the `Number` key is
            /// active too; then it parses (`arbitrary_precision` keeps an
            /// overflowing number as a number).
            FailsUnlessNumber(&'a str),
            /// A number TOKEN under an inner `Number` key, reached through the
            /// outer `RawValue` key — so the outer key must be active for
            /// anything to happen at all.
            NumberToken {
                token: &'a str,
                /// With the `Number` key active: an integer that fits u64 or
                /// i64 is echoed WITH ITS DIGITS (``integer `42` ``); every
                /// other number — negative zero, an exponent form, out of
                /// range — as the category `number`.
                integer: Option<&'a str>,
                /// With `RawValue` alone the inner document is ordinary JSON:
                /// it parses (`None`), unless the token is out of range or is
                /// not a token at all — then exactly this message, in which
                /// `{column}` stands for the position after the token.
                raw_only: Option<&'a str>,
            },
        }
        let long = "a".repeat(100_000);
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
        // the outer `RawValue` key holding an inner document whose `Number`
        // key holds this token
        let number_token = |token: &str| as_string(doc_at(1, &format!("{{\"{NUMBER}\":{token}}}")));
        // a string whose text is itself a document carrying the OTHER private key
        let inner = r#""{\"$serde_json::private::Number\":true}""#;
        let four_thousand = "1".repeat(4_000);
        let cases: [(&str, String, When); 42] = [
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
            // the escaped string under BOTH keys: here a non-number
            (
                NUMBER,
                "\"q\\\"q\\u0001\"".into(),
                When::Fails("invalid number at line 1 column 1"),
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
            // text that is not JSON fails with one of serde's fixed syntax
            // phrases — more than the two the first version of this test named
            (
                RAW,
                "\"true false\"".into(),
                When::Fails("trailing characters at line 1 column 6"),
            ),
            (
                RAW,
                "\"[1,]\"".into(),
                When::Fails("trailing comma at line 1 column 4"),
            ),
            (
                RAW,
                "\"nul\"".into(),
                When::Fails("EOF while parsing a value at line 1 column 3"),
            ),
            (RAW, "\"true\"".into(), When::Parses),
            (RAW, "\"123456789\"".into(), When::Parses),
            (RAW, "\"1.5\"".into(), When::Parses),
            (RAW, "\"{\\\"a\\\":1}\"".into(), When::Parses),
            (RAW, "\"[1,2]\"".into(), When::Parses),
            (RAW, inner.into(), When::FailsIfNumber("true")),
            // incomplete numbers end in EOF; a malformed one is `invalid
            // number` (round 8, P2: "a non-number is `invalid number`" was
            // not exact)
            (
                NUMBER,
                "\"1e\"".into(),
                When::Fails("EOF while parsing a value at line 1 column 2"),
            ),
            (
                NUMBER,
                "\"-\"".into(),
                When::Fails("EOF while parsing a value at line 1 column 1"),
            ),
            (
                NUMBER,
                "\"1x\"".into(),
                When::Fails("invalid number at line 1 column 2"),
            ),
            // the FIRST error wins: the inner type error is raised before
            // the trailing ` x` — which makes the text invalid JSON — is
            // reached
            (
                RAW,
                "\"{\\\"$serde_json::private::RawValue\\\":42} x\"".into(),
                When::FailsIfRawValue("42"),
            ),
            // an overflow is out of range — unless BOTH keys are on, when
            // `arbitrary_precision` keeps `1e999` as a number and it parses
            (
                RAW,
                "\"1e999\"".into(),
                When::FailsUnlessNumber("number out of range at line 1 column 5"),
            ),
            (
                RAW,
                "\"1 true\"".into(),
                When::Fails("trailing characters at line 1 column 3"),
            ),
            // three levels down: each level reparses the one it holds
            (RAW, as_string(doc_at(3, "\"zzz\"")), When::Parses),
            (
                RAW,
                as_string(doc_at(3, "@")),
                When::Fails("expected value at line 1 column 1"),
            ),
            // Number tokens: integers that fit echo their digits —
            // (round 7, P2: this test said "never the digits" on the strength
            // of ONE oversized token, which is not an integer to serde) —
            (
                RAW,
                number_token("42"),
                When::NumberToken {
                    token: "42",
                    integer: Some("42"),
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("-42"),
                When::NumberToken {
                    token: "-42",
                    integer: Some("-42"),
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("0"),
                When::NumberToken {
                    token: "0",
                    integer: Some("0"),
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("18446744073709551615"),
                When::NumberToken {
                    token: "18446744073709551615",
                    integer: Some("18446744073709551615"),
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("-9223372036854775808"),
                When::NumberToken {
                    token: "-9223372036854775808",
                    integer: Some("-9223372036854775808"),
                    raw_only: None,
                },
            ),
            // everything else is the category
            (
                RAW,
                number_token("-0"),
                When::NumberToken {
                    token: "-0",
                    integer: None,
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("18446744073709551616"),
                When::NumberToken {
                    token: "18446744073709551616",
                    integer: None,
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("1.5"),
                When::NumberToken {
                    token: "1.5",
                    integer: None,
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("1e2"),
                When::NumberToken {
                    token: "1e2",
                    integer: None,
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token("1e999"),
                When::NumberToken {
                    token: "1e999",
                    integer: None,
                    raw_only: Some("number out of range at line 1 column {column}"),
                },
            ),
            (
                RAW,
                number_token("123456789012345678901234567890"),
                When::NumberToken {
                    token: "123456789012345678901234567890",
                    integer: None,
                    raw_only: None,
                },
            ),
            (
                RAW,
                number_token(&"1".repeat(4_000)),
                When::NumberToken {
                    token: &four_thousand,
                    integer: None,
                    raw_only: Some("number out of range at line 1 column {column}"),
                },
            ),
            // `1x`: the type check fires on the `1` before the trailing `x` is read
            (
                RAW,
                number_token("1x"),
                When::NumberToken {
                    token: "1x",
                    integer: Some("1"),
                    raw_only: Some("expected `,` or `}` at line 1 column {column}"),
                },
            ),
            // a string that IS JSON is reparsed under serde's own limits:
            // 127 levels of nesting parse, 128 do not
            (
                RAW,
                format!("\"{}0{}\"", "[".repeat(127), "]".repeat(127)),
                When::Parses,
            ),
            (
                RAW,
                format!("\"{}0{}\"", "[".repeat(128), "]".repeat(128)),
                When::FailsIfRawValueMessage("recursion limit exceeded at line 1 column 128"),
            ),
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
                        When::FailsIfRawValue(_) => assert!(
                            !key_active || !active.raw_value,
                            "{label}: parsed, but an inner echo was expected (keys active: {active:?})"
                        ),
                        When::FailsIfRawValueMessage(_) => assert!(
                            !key_active || !active.raw_value,
                            "{label}: parsed, but an error was expected (keys active: {active:?})"
                        ),
                        When::FailsUnlessNumber(_) => assert!(
                            !key_active || active.number,
                            "{label}: parsed, but an error was expected (keys active: {active:?})"
                        ),
                        When::NumberToken { raw_only, .. } => assert!(
                            !key_active || (raw_only.is_none() && !active.number),
                            "{label}: parsed, but a failure was expected (keys active: {active:?})"
                        ),
                    }
                    continue;
                };
                // the inner parse stops after the token, which follows
                // `{"<Number key>":` — 32 bytes — in the inner text
                let column_after = |token: &str| 2 + NUMBER.len() + 2 + token.len();
                let want = match expected {
                    When::Parses => panic!("{label}: a parse was expected, got {raw}"),
                    When::Fails(message) => message.to_string(),
                    When::FailsIfNumber(literal) if active.number => format!(
                        "invalid type: boolean `{literal}`, expected string containing a number at line 1 column 36"
                    ),
                    When::FailsIfNumber(_) => panic!("{label}: expected a parse, got {raw}"),
                    When::FailsIfRawValue(literal) if active.raw_value => format!(
                        "invalid type: integer `{literal}`, expected raw value at line 1 column {}",
                        2 + RAW.len() + 2 + literal.len()
                    ),
                    When::FailsIfRawValue(_) => panic!("{label}: expected a parse, got {raw}"),
                    When::FailsIfRawValueMessage(message) if active.raw_value => {
                        message.to_string()
                    }
                    When::FailsIfRawValueMessage(_) => {
                        panic!("{label}: expected a parse, got {raw}")
                    }
                    When::FailsUnlessNumber(message) if !active.number => message.to_string(),
                    When::FailsUnlessNumber(_) => panic!("{label}: expected a parse, got {raw}"),
                    When::NumberToken {
                        token,
                        integer,
                        raw_only,
                    } => {
                        if active.number {
                            match integer {
                                Some(digits) => format!(
                                    "invalid type: integer `{digits}`, expected string containing a number at line 1 column {}",
                                    column_after(digits)
                                ),
                                None => format!(
                                    "invalid type: number, expected string containing a number at line 1 column {}",
                                    column_after(token)
                                ),
                            }
                        } else {
                            match raw_only {
                                Some(message) => {
                                    message.replace("{column}", &column_after(token).to_string())
                                }
                                None => panic!("{label}: expected a parse, got {raw}"),
                            }
                        }
                    }
                };
                assert!(key_active, "{label}: the key is inactive, yet: {raw}");
                assert_eq!(raw, want, "{label}");
                // The string itself is never echoed — neither its bulk nor its
                // marks — and a category never carries its number's digits.
                assert!(!raw.contains("aaaaaaaaaaaa"), "{label}: {raw:.120}");
                assert!(!raw.contains("q\\\"q"), "{label}: {raw:.120}");
                if let When::NumberToken {
                    token,
                    integer: None,
                    ..
                } = expected
                {
                    if active.number && token.len() >= 6 {
                        assert!(!raw.contains(token), "{label}: digits echoed: {raw:.160}");
                    }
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
        // top level: a number token echoes its digits from either place.
        let at_top = format!("{{\"{NUMBER}\":{}}}", serde_json::to_string(&long).unwrap());
        let got = serde_json::from_str::<serde_json::Value>(&at_top)
            .err()
            .map(|e| e.to_string());
        let nested_object = format!(
            "{{\"a\":{{\"{NUMBER}\":{}}}}}",
            serde_json::to_string(&long).unwrap()
        );
        let got_nested = serde_json::from_str::<serde_json::Value>(&nested_object)
            .err()
            .map(|e| e.to_string());
        if active.number {
            assert_eq!(got.as_deref(), Some("invalid number at line 1 column 1"));
            assert_eq!(got_nested.as_deref(), got.as_deref());
        } else {
            assert_eq!(got, None, "keys active: {active:?}");
            assert_eq!(got_nested, None, "keys active: {active:?}");
        }
        for (doc, column) in [
            (format!("{{\"{NUMBER}\":42}}"), 34),
            (format!("{{\"a\":{{\"{NUMBER}\":42}}}}"), 39),
        ] {
            let got = serde_json::from_str::<serde_json::Value>(&doc)
                .err()
                .map(|e| e.to_string());
            if active.number {
                assert_eq!(
                    got.as_deref(),
                    Some(format!(
                        "invalid type: integer `42`, expected string containing a number at line 1 column {column}"
                    )
                        .as_str())
                );
            } else {
                assert_eq!(got, None, "keys active: {active:?}: {doc}");
            }
        }

        // The reparse counts its OWN depth, and reports ITS OWN coordinates.
        // A document of 100 nested arrays around the object — 101 containers
        // — that holds a string of 100 nested arrays parses: 201 levels in
        // all, where the document alone is stopped at its 128th. The string's
        // 128th level is still refused, at the same limit as the document's,
        // and the position reported is the STRING's own: just after the
        // opening delimiter that brings its depth to 128 — in these unpadded
        // fixtures column 128 for nested arrays, 636 for nested `{"x":…}`
        // objects — while that byte is some other byte of the document.
        // (Round 10, P2: the first version of this carried a stray bracket
        // — 102 containers, 202 levels — and checked a byte that happened to
        // be `[` as well.)
        let arrays = |levels: usize| "[".repeat(levels);
        let inner_text = |levels: usize| format!("\"{}0{}\"", arrays(levels), "]".repeat(levels));
        // the document up to the value's opening quote; the string's first
        // byte is byte `prefix.len() + 2` of the document
        let prefix = format!("{}{{\"{RAW}\":", arrays(100));
        // the object closed, then the arrays
        let close = format!("}}{}", "]".repeat(100));
        let nested = |levels: usize| format!("{prefix}{}{close}", inner_text(levels));
        // depth is counted, not assumed: open containers, in each text — and
        // every one of them closed
        let depth_of = |text: &str| text.bytes().filter(|b| *b == b'[' || *b == b'{').count();
        let balanced = |text: &str| {
            let mut open = 0isize;
            for b in text.bytes() {
                open += isize::from(b == b'[' || b == b'{') - isize::from(b == b']' || b == b'}');
                assert!(open >= 0, "closed before opened");
            }
            open == 0
        };
        assert!(
            balanced(&nested(0)) && balanced(&nested(100)),
            "well formed"
        );
        assert_eq!(depth_of(&nested(0)), 101, "the document alone");
        assert_eq!(depth_of(&inner_text(100)), 100, "the string alone");
        assert_eq!(depth_of(&nested(100)), 201, "both");
        if active.raw_value {
            assert!(
                serde_json::from_str::<serde_json::Value>(&nested(100)).is_ok(),
                "each parse counts its own depth"
            );
            let document = nested(128);
            // the string's 128th byte is an opening bracket whose NEXT byte is
            // the leaf — that identifies the offset; a lone `[` does not
            let ordinal = prefix.len() + 1 + 128;
            assert_eq!(
                &document.as_bytes()[ordinal - 1..ordinal + 1],
                b"[0",
                "the string's 128th byte, counted in the document"
            );
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&document)
                    .err()
                    .map(|e| e.to_string()),
                // the string's own column — where its 128th level opens
                Some(format!(
                    "recursion limit exceeded at line 1 column {}",
                    ordinal - prefix.len() - 1
                ))
            );
            // the same limit, a different shape: nested objects are five
            // bytes a level, so the delimiter that brings the depth to 128
            // opens at the string's byte 636.
            // That text carries quotes, so it is made a JSON string literal
            // the way serde makes one — not by hand.
            let level = "{\"x\":";
            let text = format!("{}0{}", level.repeat(128), "}".repeat(128));
            let objects = serde_json::to_string(&text).unwrap();
            let document = format!("{prefix}{objects}{close}");
            assert!(balanced(&document), "well formed");
            assert_eq!(depth_of(&text), 128, "the string alone");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&document)
                    .err()
                    .map(|e| e.to_string()),
                Some(format!(
                    "recursion limit exceeded at line 1 column {}",
                    level.len() * 127 + 1
                ))
            );

            // The rule behind those two columns (round 12, P2: this said "the
            // 128th opening delimiter", which a completed sibling before
            // the arrays makes false): the position is just after the
            // opening delimiter that brings the DEPTH to 128. A completed
            // sibling CONTAINER is an opening delimiter with no net depth;
            // leading whitespace is no delimiter at all, and a newline in it
            // moves the position to the next line. Each row's hand-written
            // position is what the depth count must produce, and what serde
            // must report — inside the document through both parsers, and
            // on the bare text through `from_str` alone.
            let at_depth_128 = |text: &str| {
                let (mut depth, mut line, mut line_start) = (0isize, 1usize, 0usize);
                for (i, b) in text.bytes().enumerate() {
                    if b == b'\n' {
                        line += 1;
                        line_start = i + 1;
                    }
                    if b == b'[' || b == b'{' {
                        depth += 1;
                        if depth == 128 {
                            return format!("at line {line} column {}", i + 1 - line_start);
                        }
                    } else if b == b']' || b == b'}' {
                        depth -= 1;
                    }
                }
                panic!("no opening delimiter brings the depth to 128");
            };
            let arrays_text = |levels: usize| format!("{}0{}", arrays(levels), "]".repeat(levels));
            let rows = [
                ("nested arrays", arrays_text(128), "at line 1 column 128"),
                ("nested objects", text.clone(), "at line 1 column 636"),
                (
                    "a leading space, arrays",
                    format!(" {}", arrays_text(128)),
                    "at line 1 column 129",
                ),
                (
                    "a leading space, objects",
                    format!(" {text}"),
                    "at line 1 column 637",
                ),
                (
                    "a leading newline, arrays",
                    format!("\n{}", arrays_text(128)),
                    "at line 2 column 128",
                ),
                (
                    "a completed `[]`, arrays",
                    format!("[[],{}]", arrays_text(127)),
                    "at line 1 column 131",
                ),
                (
                    "a completed `{}`, arrays",
                    format!("[{{}},{}]", arrays_text(127)),
                    "at line 1 column 131",
                ),
                (
                    "two completed siblings, arrays",
                    format!("[[],{{}},{}]", arrays_text(127)),
                    "at line 1 column 134",
                ),
            ];
            for (what, bare, hand) in rows {
                assert!(balanced(&bare), "{what}: the text alone is well formed");
                assert_eq!(at_depth_128(&bare), hand, "{what}: the depth count");
                let document = format!("{prefix}{}{close}", serde_json::to_string(&bare).unwrap());
                assert!(balanced(&document), "{what}: well formed");
                let reported = |parsed: Result<serde_json::Value, serde_json::Error>| {
                    parsed
                        .err()
                        .map(|e| e.to_string())
                        .and_then(|m| m.rsplit_once("exceeded ").map(|(_, at)| at.to_string()))
                };
                assert_eq!(
                    reported(serde_json::from_str(&document)).as_deref(),
                    Some(hand),
                    "{what}: in the document, from_str"
                );
                assert_eq!(
                    reported(serde_json::from_slice(document.as_bytes())).as_deref(),
                    Some(hand),
                    "{what}: in the document, from_slice"
                );
                assert_eq!(
                    reported(serde_json::from_str(&bare)).as_deref(),
                    Some(hand),
                    "{what}: the bare text"
                );
            }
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
