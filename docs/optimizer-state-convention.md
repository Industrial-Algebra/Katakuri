# Katakuri optimizer-state checkpoint convention (S6 / wishlist W4)

- **Status:** frozen convention, version 1 (`optimizer_state_version = 1`)
- **Date:** 2026-11-04
- **Slice:** S6 (W4). Amari Task 42 (bounded AdamW training) is scheduled, so
  the S5 deferral condition for W4 is met.
- **Executable half:** `src/optimizer.rs` (`OptimizerState`,
  `load_optimizer_state`, `expected_optimizer_tensors`,
  `OptimizerStateError`).
- **Depends on:** S5 `checkpoint` (`TrustPolicy`, `load_validated`,
  `ia.*` metadata convention) and S5 `model::MlpSpec`.
- **Non-goals (S5 doctrine stands):** no compute, no autodiff, no optimizer
  math, no Zunesha dependency, no hub/tokenizer changes, no change to
  `SafeTensors::parse`'s value-blindness.

## 1. Goal

Training resumes must be **portable and auditable**. Katakuri never runs
AdamW, but it fixes the artifact's shape so that two independent writers —
Amari's hand-rolled bounded optimizer today, anything later — produce
byte-comparable, mutually loadable state, and so that a loader can say
*exactly* why a resume is unusable instead of silently training from the
wrong moments.

This document is the contract. `src/optimizer.rs` implements it; the two are
versioned together by `optimizer_state_version`.

## 2. Naming

| Tensor role | Name | Shape | Dtype |
|---|---|---|---|
| parameter (weight/bias) | `<param-name>` (unchanged) | as the spec | F32 |
| AdamW first moment `m` | `<param-name>.adamw.m` | **identical to the parameter** | **identical to the parameter** (F32) |
| AdamW second moment `v` | `<param-name>.adamw.v` | **identical to the parameter** | **identical to the parameter** (F32) |

For an `ia-mlp` spec of input width 2 and one hidden layer of width 3, the
canonical moment set is exactly:

```
head.bias.adamw.m            [1]
head.bias.adamw.v            [1]
head.weight.adamw.m          [1, 3]
head.weight.adamw.v          [1, 3]
hidden.0.bias.adamw.m        [3]
hidden.0.bias.adamw.v        [3]
hidden.0.weight.adamw.m      [3, 2]
hidden.0.weight.adamw.v      [3, 2]
```

(`expected_optimizer_tensors(&spec)` returns exactly this vector; a test pins
it byte for byte.)

**Reserved suffixes.** `.adamw.m` and `.adamw.v` are reserved by the
convention. A tensor name ending in either suffix is **optimizer state, never
a parameter**. Consequences, all enforced:

- A moment name must be `<parameter name>` + suffix. A suffix-named tensor
  whose stem is not a parameter of the spec (`hidden.7.bias.adamw.m` for a
  one-hidden-layer spec) is `UnexpectedTensor`.
- Nested suffixes (`hidden.0.weight.adamw.m.adamw.m`) are `UnexpectedTensor`:
  they are neither a parameter nor a moment of this spec.
- A *parameter* name that ends in a reserved suffix would collide with the
  moment namespace. It cannot arise from the `ia-mlp` grammar (parameter names
  are `hidden.<i>.weight|bias` and `head.weight|bias`), and the naming rule
  makes it illegal for any future spec family: classify with
  `split_moment_name` before treating a name as a parameter.

## 3. Dtype and layout

- **Dtype:** a moment's dtype is **identical to its parameter's** dtype. For
  the `ia-mlp` family that is F32, row-major. No f64 accumulators at rest, no
  bf16/f16 narrowing: a resume must reload the exact elements that were
  updated, and a dtype change is a semantic change the loader cannot verify.
- **Layout:** a moment's shape is **identical to its parameter's** shape. No
  transposes, no reshapes, no flattening at rest.
- **Encoding:** safetensors native — little-endian element bytes, contiguous
  spans, no padding, `data_offsets` in the header (S1 validates all of this).
- **Values are not inspected by `parse`.** `OptimizerState::parse` is
  value-blind like S1. Values are only scanned when a `TrustPolicy` asks for
  it (`reject_nonfinite`), and subnormals are kept — they are legal f32
  values (S5 doctrine).

## 4. Metadata (`__metadata__`)

| Key | Type | Value |
|---|---|---|
| `optimizer_state_version` | `u32` (decimal string) | `1` — this convention |
| `optimizer` | string | `"adamw"` |
| `step` | `u64` (decimal string) | the training step the state belongs to |
| `ia.spec` | string | *optional*: the parameter checkpoint's `MlpSpec` JSON |
| `ia.schema-hash`, `ia.model-hash`, `ia.provenance.*` | — | S5 convention, unchanged |

Rules:

- All three optimizer keys are **required**. A missing key is
  `MissingMetadata`; a value that does not parse is `MalformedMetadata`; a
  version this crate does not implement is `UnsupportedStateVersion`; an
  optimizer name other than `adamw` is `UnsupportedOptimizer`. Forward
  compatibility is a **version bump**, never a guess.
- `step` is **metadata only** — never a per-tensor, never inferred from a
  tensor's contents. `step = 0` is legal (a resume before the first update).
- Every `ia.*` key obeys the S5 metadata convention: unknown `ia.*` keys
  reject (`UnknownIaMetadata`). When `ia.spec` is present it must denote the
  caller's spec, otherwise `SpecMismatch` — state that belongs to a different
  architecture is a silent-failure generator. Agreement is **semantic**: the
  declared document is parsed and compared in canonical form (the same
  canonical JSON `ia.schema-hash` digests), so whitespace, key order, and any
  tolerated extra field are irrelevant. A declaration that is not a valid spec
  at all is `MalformedSpecMetadata` — its own typed failure, never a
  mismatch.
- Declared hashes are verified when the trust policy asks:
  `verify_model_hash` checks `ia.model-hash` against the data section,
  `verify_schema_hash` checks `ia.schema-hash` against the caller's spec's
  canonical JSON. An artifact that carries neither cannot satisfy those flags
  and rejects with `<absent>` (S5 behavior).

## 5. Canonical order and byte reproducibility

Tensors are read into **lexicographic order of their names** — the
safetensors canonical form, and the order of S1's `SafeTensors::names()`.
`ValidatedOptimizerState::tensors` is in that order, and
`canonical_data_bytes()` concatenates the tensors' bytes in that order.

The guarantee, stated exactly (the S5 r1 P2 lesson): canonical ordering is a
property of the **validated view**, not of the input file. A file whose
physical tensor order differs still yields identical `canonical_data_bytes()`
and identical tensor order. Round-tripping a checkpoint therefore means
*canonicalizing* it, not preserving its physical layout.

Lexicographic (not numeric) order is deliberate: it is byte-comparable across
languages without a numeric-name parser, and it is what the header's JSON map
already sorts by.

## 6. Completeness: all-or-nothing

An optimizer-state checkpoint is **valid iff every parameter tensor of the
spec has both moments present**. Partial state is never accepted, never
partially trusted, never repaired:

- one moment of a parameter missing → `MissingMoment { param, moment }`
- any tensor outside the derived moment set → `UnexpectedTensor { name }`

Accepted artifact shapes (exactly two):

1. **Moments only** — the tensor set is exactly
   `expected_optimizer_tensors(&spec)`. The parameters live in the model
   checkpoint; the spec is the shape/dtype oracle.
2. **Weights alongside moments** — the full parameter set *plus* the full
   moment set (the wishlist's "alongside model weights" artifact). Parameter
   tensors keep their plain names and must match the spec's dtype/shape
   (`ParameterMismatch`); a partial weight set is `PartialParameters` because
   full moments + incomplete weights is ambiguous.

Rationale: a resume that silently ignores one missing moment would restart
that parameter's moment at zero — a training bug that looks like a
hyperparameter change weeks later. The typed error names the parameter and
which moment is absent, so the fix is mechanical.

## 7. Validation pipeline

`load_optimizer_state(path, policy, spec)` — ordered, failure is total (no
partial loads), and it **composes the S5 trust seam rather than bypassing
it**:

1. **Trust policy** — `regular_file_only` (symlinks/FIFOs/devices/directories
   reject), `byte_cap`. Same code path as `load_validated`.
2. **S1 parse** — value-blind; layout, spans, dtype strings validated.
3. **`ia.*` metadata convention** (S5 §5.5) — unknown `ia.*` keys reject.
4. **Optimizer metadata** — §4 above.
5. **All-or-nothing moments** — §6.
6. **No unexpected tensors** — §6, including the collision rules of §2.
7. **Dtype/shape agreement** — §3.
8. **Hashes** — `verify_model_hash`, `verify_schema_hash` (before the value
   scan, so a tampered file reports a hash mismatch, not a value diagnostic).
9. **Nonfinite scan** — `reject_nonfinite` only; NaN/±Inf in any F32 moment
   rejects (`NonfiniteTensorValue`), subnormals pass.

`OptimizerState::parse(bytes)` stops after step 2 plus canonical ordering, and
`OptimizerState::validate_optimizer_state(&spec)` runs steps 4–7. Use those
two when the bytes and the trust policy are managed elsewhere; use
`load_optimizer_state` for the whole contract.

## 8. Errors

`OptimizerStateError` is the module's typed error. S5 failures arrive as
`OptimizerStateError::Checkpoint(KatakuriError)` — the convention adds no
second vocabulary for I/O, policy, parse, metadata, hash, or nonfinite
failures.

| Variant | Rule |
|---|---|
| `Checkpoint(KatakuriError)` | trust policy, S1 parse, `ia.*` metadata, hashes, nonfinite |
| `MissingMoment { param, moment }` | all-or-nothing (§6) |
| `UnexpectedTensor { name }` | outside the derived set; nested/stray suffixes (§2, §6) |
| `PartialParameters { detail }` | incomplete parameter set alongside moments (§6) |
| `ParameterMismatch { tensor, detail }` | carried parameter ≠ spec dtype/shape |
| `MomentShapeMismatch { tensor, expected, actual }` | moment ≠ parameter shape (§3); `expected`/`actual` are bounded renderings (§8.1) |
| `MomentDtypeMismatch { tensor, expected, actual }` | moment ≠ parameter dtype (§3) |
| `MissingMetadata { key }` | required optimizer key absent (§4) |
| `MalformedMetadata { key, detail }` | version/step does not parse (§4) |
| `UnsupportedStateVersion { found }` | version ≠ 1 (§4) |
| `UnsupportedOptimizer { found }` | optimizer ≠ `adamw` (§4) |
| `SpecMismatch { detail }` | declared `ia.spec` denotes a different spec (§4) |
| `MalformedSpecMetadata { detail }` | declared `ia.spec` is not a valid spec (§4) |

### 8.1 Bounded diagnostics

A rejection must never copy an unbounded input just to say "rejected". The
header is allowed to be 100 MB and S1 bounds neither a tensor name's length
nor a shape's rank (`[1, 1, …]` with 100,000 dims is a legal shape with a
4-byte span), so every *untrusted* value this module quotes is bounded:

| Untrusted input | Rendering |
|---|---|
| metadata value, tensor name, declared digest, caller-supplied I/O error text | `bounded_excerpt`: ≤ `MAX_DIAGNOSTIC_EXCERPT_BYTES` (64) input bytes, cut on a UTF-8 boundary, every character passed through `char::escape_debug` (a diagnostic stays one line), true byte length stamped when truncated |
| malformed spec detail (`MlpSpecParse.detail`, passed through unchanged as `MalformedSpecMetadata.detail`) | a message naming the field and the problem; any offending value inside it is a `bounded_excerpt` — the message itself is not limited to 64 bytes |
| parser error text (`HeaderParse.detail`, and invalid JSON inside `MlpSpecParse.detail`) | `parser_message`: kept whole and verbatim, control characters escaped; if it ever exceeded 256 bytes the whole field — head, tail and length stamp — would still fit in 256 — a last-resort backstop no sampled serde message reaches |
| shape | `shape_excerpt`: ≤ `MAX_DIAGNOSTIC_SHAPE_DIMS` (8) dims, true rank stamped when truncated |
| list of names | `name_list_excerpt`: ≤ `MAX_DIAGNOSTIC_NAME_LIST` (4) entries, each bounded, then `... and N more` with the true remainder |

**Where the helpers live.** Since issue #23, `bounded_excerpt`,
`shape_excerpt`, `MAX_DIAGNOSTIC_EXCERPT_BYTES` and
`MAX_DIAGNOSTIC_SHAPE_DIMS` live in `katakuri::error` (feature-free, so S1
and the checkpoint loader can bound at the source) and are re-exported by
`katakuri::optimizer`, so the optimizer surface is unchanged.
`name_list_excerpt` and `MAX_DIAGNOSTIC_NAME_LIST` live ONLY in
`katakuri::optimizer` (they are convention-specific) and are not in
`katakuri::error`.

**Excerpt fields are diagnostic text, not identifiers.** A public error
field that holds an excerpt is lossy. Precisely, `bounded_excerpt` renders
every input with `char::escape_debug`:

- NUL, tab, carriage return and newline become `\0`, `\t`, `\r`, `\n`;
  `'`, `"` and `\` are backslash-escaped — in short inputs too;
- every other character that is non-printable, or in Unicode's
  `Grapheme_Extend` class, becomes `\u{…}`: U+001F, U+007F, U+00A0, U+0301 and
  U+200D are escaped, while the spacing combining mark U+0903 is not;
- every remaining printable character passes through, including most
  non-ASCII text: `é` and `漢` are unchanged, while `a` followed by U+0301
  renders as `a\u{301}`.

Do not reason about *when* a value comes through unchanged: identity is
**not guaranteed**. Three further rules:

- Truncated inputs are cut at 64 bytes and stamped with the ORIGINAL
  length: `xxxx... (100000 bytes)`.
- **An excerpt cannot identify which oversized value it came from.** Two
  different 100 KB declared hashes that share their first 64 bytes render
  to the *same* `expected` field. Its size is the ESCAPED length of the kept
  prefix plus the stamp `... (N bytes)` (13–32 bytes), and an escape costs
  more than the byte it replaces. The cut is backed up to a character
  boundary when byte 64 splits one, so 61 to 64 bytes are kept. Among
  prefixes that need no escape — and with the same stamp — fewer kept
  bytes do render fewer: 64 plain bytes render 82 (ASCII, or printable
  multi-byte text such as `é`; 50,000 of them are the 100 KB value), and
  33,333 three-byte characters followed by one ASCII byte (100,000 bytes)
  keep 21 whole characters, 63 bytes, and render 81. But 63 bytes of
  U+001F followed by a split three-byte character keep FEWER bytes and
  render 396. Per class of kept byte: 146 when each is an apostrophe
  (`'` → `\'`) or NUL (`\0`); 338 for U+0001 (`\u{1}`, five bytes); 402 for
  U+001F (`\u{1f}`, six bytes). In general a truncated excerpt is at most
  `64 × 6` bytes of escapes plus its stamp. Compare against the raw value
  you already hold; show the excerpt to a human. (PR #25 round 8, P2: this
  said "fewer kept bytes render fewer" without the no-escape condition, and
  "100,000 three-byte characters" where 33,333 of them plus one ASCII
  byte are 100,000 bytes.)
- **Parser messages are not excerpts.** serde's syntax errors are a fixed
  phrase plus a line and column, and are kept whole, because the position is
  the only actionable part. (PR #25 round 3: excerpting one doubled the
  backslashes of serde's fixed `\u0000-\u001F` phrase — the same for every
  control character, an escape of none — and cut away `at line 1 column 2`.)
  These parsers
  read into an untyped `serde_json::Value`; for such a target, input is
  echoed in exactly one kind of place: a document carrying one of serde's
  private keys, which have a meaning only under a feature this crate does
  not enable but a downstream crate can unify in —
  `$serde_json::private::Number` (`arbitrary_precision`) and
  `$serde_json::private::RawValue` (`raw_value`). Each echo is ONE scalar
  literal or a category, bounded by serde's own formatting rather than by
  the input. Under either key an integer within u64/i64 is echoed WITH its
  digits (at most 20) and a boolean as a literal; `null`, a sequence and a
  map are categories. Under `arbitrary_precision` every other number — a
  negative zero, an exponent form, a float, an out-of-range integer — is
  the category `number`. Under `raw_value` ALONE a number that is not such
  an integer but parses as a finite f64 is echoed in serde's shortest form:
  fixed notation for zero and for magnitudes from `1e-5` up to below
  `1e16` (`1.5`, `100.0`, `-0.000011133103624439069`, `0.0`), scientific
  outside them (`1e-6`, `1e+16`, `1.7976931348623157e+308`) — checked on
  both sides of each boundary and on every value serde prints in the test's
  scan, classifying the value printed (recovered from its literal), not the
  sampled one, since the default float parsing is not correctly rounded; a
  literal is at most 24 bytes in either form, and a
  number that overflows f64 is `number out of range` before any type check
  (308 nines parse, 309 do not). With BOTH keys on it parses instead —
  `arbitrary_precision` keeps the overflow as a number. (PR #25 rounds 7
  and 8: this said "23 bytes", then "with an exponent".) A string value is
  never echoed as a string. Under `arbitrary_precision` the `Number` key's string is
  parsed as a number: a malformed one is `invalid number`, an INCOMPLETE
  one ends in `EOF` (`"1e"`, `"-"`), an empty one is `EOF` at column 0.
  Under `raw_value` the `RawValue` key's string is reparsed as JSON, and
  the FIRST error wins: text that is not JSON fails with a fixed phrase (a
  syntax phrase, `number out of range`, `invalid number`); a string that IS
  JSON is reparsed under the same feature, range and depth limits as the
  document itself, each parse counting its own depth and reporting the
  reparsed text's own coordinates, bounded by that text's length — itself
  never more than the document's. Nested 128 levels deep is `recursion
  limit exceeded at line L column C`, reported just after the opening
  delimiter that brings the nesting depth to 128 (127 levels parse); for
  nested arrays with nothing before them, line 1, column 128 — what comes
  before that delimiter moves the position as it moves any byte count, on
  the same line the column and across a newline the line, while a
  completed sibling container, an opening delimiter with no net depth,
  does not move the depth — and a number that overflows f64, `1e999`, is
  `number out of range` unless `arbitrary_precision` is on, when it
  parses; an inner document carrying a
  private key behaves as the outer one, and its type error is raised before
  trailing garbage is reached — a string holding
  `{"…RawValue":42} x` gives ``invalid type: integer `42`, …`` although it
  is not valid JSON — so an inner scalar may be echoed, as a bounded
  literal, never as the string that contained it. Only the first key of an
  object is examined, at any depth. A `RawValue` string may nest the
  `RawValue` key; each level escapes the one inside it, so the size nearly
  doubles per level and a 100 MB header holds fewer than 25. (PR #25 round
  7, P2: "never its digits"; round 8, P2: "a non-number is `invalid
  number`", and the precedence unstated.) A TYPED target would instead
  echo a string given where a number is expected, in full — the reason the
  header is not read into one. The sampled battery — 37 malformed
  documents (asserted invalid in every feature configuration) plus both
  keys with twenty values each, through both entry points, under four
  feature configurations — is evidence for this, not a proof. The longest
  message a header under the 100 MB cap can produce is 114 bytes:
  ``invalid type: integer `<20 digits>`, expected string containing a
  number at line <8 digits> column <8 digits>`` — 78 fixed bytes, a literal
  of at most 20 digits, and position digits summing to at most 16, because
  serde_json (1.0.154) counts the line and the column in bytes of the
  input, `line − 1 + column ≤ input length`: a 9-digit line leaves the
  other at most one. Eight and eight is attainable — and is built in the
  test, as is the float shape's: 68 fixed bytes + a literal of at most 24
  + the same 16 = 108. The 105-byte sample of round 7 (the
  same integer after 100,000 bytes of leading whitespace, at column
  100,052) is pinned beside it. (Round 7, P3: this said 101. Round 8, P2:
  116 and 110.)
  A control-character escape and a cap on the **rendered** size (256 bytes,
  the whole field: head, tail and length stamp) remain as a last-resort
  backstop. Should it ever trip, the cut keeps the tail — `<head> ...
  <tail> ... (N bytes)` — because the tail is the position.

The affected public fields — every `String` field of `OptimizerStateError`
and of the #23-bounded `KatakuriError` variants, each tagged on the field
itself. By rendering:

| Rendering | Fields |
|---|---|
| whole field is an excerpt | `InvalidDtype.{tensor,dtype}`, `InvalidTensorInfo.tensor`, `OffsetOutOfBounds.tensor`, `SizeMismatch.tensor`, `SizeOverflow.tensor`, `OverlappingTensors.{first,second}`, `TensorNotFound.name`, `NonfiniteTensorValue.tensor`, `UnknownIaMetadata.key`, `ProvenanceMalformed.key` (a constant, in practice), `{Schema,Model}HashMismatch.expected`, `CheckpointIo.detail` (operating-system error text), `MissingMoment.param`, `UnexpectedTensor.name`, `ParameterMismatch.tensor`, `MomentDtypeMismatch.tensor`, `MomentShapeMismatch.{tensor,expected,actual}` (shapes), `UnsupportedOptimizer.found` |
| message embedding an excerpt | `InvalidMetadata.reason`, `InvalidTensorInfo.reason`, `WeightLayoutMismatch.detail` (the names and shapes inside it), `MlpSpecParse.detail`, `ParameterMismatch.detail`, `MalformedMetadata.detail`, `MalformedSpecMetadata.detail` (passed through unchanged from `MlpSpecParse.detail`), `PartialParameters.detail` (a `name_list_excerpt`) |
| caller path | `CheckpointIo.path`, `CheckpointNotRegularFile.path` |
| parser message, kept whole | `HeaderParse.detail`, and the JSON-error case of `MlpSpecParse.detail` |
| **not** an excerpt — verbatim | `{Schema,Model}HashMismatch.actual` (this crate's own digest), `MissingMetadata.key` and `MalformedMetadata.key` (constants), `SpecMismatch.detail` (a fixed message) |

**Paths** (`CheckpointIo.path`, `CheckpointNotRegularFile.path`) are rendered
tail-biased — the file name is the identifying part, the prefix usually a
volatile directory — with a leading `…` when the head was dropped and the
path's ORIGINAL byte length stamped. A short path that literally begins with
`…` is indistinguishable from a truncated one: the marker is for humans, not
a parseable signal.

Scope of the guarantee — stated once: **every diagnostic emitted by the
loaders `load_optimizer_state` and `load_validated` (and by the S1/S5
producers they call) is bounded, with no provenance assumption.** That
includes the `Checkpoint` passthrough, whose S1/S5 producers bound at the
source (#23); it includes *how many* problems an aggregate diagnostic
renders (`WeightLayoutMismatch` from `load_validated` is budgeted in
rendered bytes for the COMPLETE `Display`, prefix and remainder clause
included, then a counted remainder); and it includes `OptimizerStateError`'s
own `Display` for every variant. It does NOT extend to `BertSpec::
validate_weights` (S3), whose `WeightLayoutMismatch` remains
diagnostics-first — every divergence, one per line, names verbatim.

Five lessons are folded in:

- *Names and shapes are untrusted even when they look structural.* S1 bounds
  neither a tensor name's length nor a shape's rank (`[1, 1, …]` with
  100,000 dims is a legal shape with a 4-byte span).
- *A spec is not necessarily parse-validated.* `MlpSpec`'s fields are public,
  so hand-built specs are legal input to this API; a 10,000-layer spec is
  constructible and derives 20,002 parameter names. "Bounded by the spec
  grammar" is true only of parse-validated specs, so the missing-name list is
  capped and remainder-stamped instead (PR #22 round 2: that message was
  377,901 bytes before the cap).
- *Serializing a JSON value is quoting it.* `got {entry}` on a 100 KB string
  is a 100 KB diagnostic; report the value's kind and size, never its
  contents.
- *An entry-counted cap is not a byte cap.* `escape_debug` grows one `char`
  to as much as 10 bytes, so 16 shown of 100 "bounded" control-character
  names were 6,406 bytes; aggregate budgets count rendered bytes (PR #25
  round 2).
- *The declared side of a hash comparison is attacker-chosen.* Compare the
  full strings — a truncated compare would let two oversized declarations
  collide — and bound only the rendering.

## 9. Reference API

```rust
use katakuri::checkpoint::TrustPolicy;
use katakuri::model::MlpSpec;
use katakuri::optimizer::{
    MomentKind, expected_optimizer_tensors, load_optimizer_state, moment_name,
};

fn load(
    spec: &MlpSpec,
    policy: &TrustPolicy,
    path: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    // The name set a writer must emit (lexicographic canonical order).
    let names = expected_optimizer_tensors(spec);

    // One moment's name.
    assert_eq!(
        moment_name("hidden.0.weight", MomentKind::First),
        "hidden.0.weight.adamw.m"
    );

    // Load a complete artifact under the S5 trust policy.
    let state = load_optimizer_state(path, policy, spec)?;
    let _ = (&names, state.step, state.moments_for("hidden.0.weight"));
    Ok(())
}
```

## 10. Versioning

This is version `1`. What a version bump means: a change to the naming rule,
the metadata keys or their types, the dtype/layout identity, the ordering
rule, or the completeness rule. Adding a second optimizer (SGD with momentum,
say) is a new `optimizer` value *and* a new suffix namespace, delivered as a
new version — v1 loaders reject it by `optimizer_state_version` or
`optimizer` rather than misreading it.

Additive, non-breaking work that does **not** bump the version: new error
variants for existing rules, new accessors, documentation.
