// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Weight parse + validate: dtype, shape, layout, and manifest checks over
//! the borrowed input bytes, plus a device-upload seam over
//! [`zunesha::Device`]. No math — Katakuri never computes.
//!
//! Replaces candle's `VarBuilder` and safetensors glue on Ijima's
//! `embeddings-candle` surface (slice S1).
//!
//! # Format
//!
//! A safetensors file is an 8-byte little-endian u64 header length N, then N
//! bytes of JSON header, then the data byte buffer. Header keys are tensor
//! names (or `__metadata__`); each tensor entry is
//! `{"dtype", "shape", "data_offsets": [start, end]}` with offsets relative
//! to the start of the data region.
//!
//! # Validation contract
//!
//! - header length capped at 100 MB (DoS guard, matching the reference
//!   implementation)
//! - `__metadata__` (if present) must be a string-to-string map
//! - tensor entries are strictly validated: exactly the three known fields,
//!   known dtype, integer shape dims, exactly two integer offsets
//! - `start <= end <= data_len` for every tensor
//! - `end - start == element_count * dtype_size` (checked u64 arithmetic)
//! - tensor byte spans must not overlap; gaps between tensors are allowed
//!   (every contiguous real-world file parses; corrupted ones reject)
//!
//! The parse is zero-copy: [`SafeTensors`] borrows the input slice and hands
//! out `&[u8]` views into it. GPU-less hardware is the first-class path —
//! nothing here requires a device. When one exists,
//! [`SafeTensors::upload_to_device`] moves a tensor's bytes into a
//! `zunesha::Buffer`.

use crate::error::{KatakuriError, bounded_excerpt, parser_message};
use serde_json::Value;

/// The JSON kind of a value, for a diagnostic — WITHOUT serializing the
/// value (PR #25 round 1, P1: `got {entry}` printed a 100 KB string).
/// Scalars report their kind; containers report their kind and element
/// COUNT (a bounded number), never their contents.
fn json_kind(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(_) => "a number".to_string(),
        Value::String(_) => "a string".to_string(),
        Value::Array(a) => format!("an array of {} elements", a.len()),
        Value::Object(o) => format!("an object of {} keys", o.len()),
    }
}
use std::collections::BTreeMap;

/// Maximum accepted header length in bytes (DoS guard; matches the
/// reference implementation's bound).
pub(crate) const MAX_HEADER_BYTES: u64 = 100_000_000;

// ── Dtype ─────────────────────────────────────────────────────────

/// Element types defined by the safetensors format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// Boolean, one byte per element.
    Bool,
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 8-bit integer.
    I8,
    /// 8-bit float, E5M2 encoding.
    F8E5M2,
    /// 8-bit float, E4M3 encoding.
    F8E4M3,
    /// Signed 16-bit integer.
    I16,
    /// Unsigned 16-bit integer.
    U16,
    /// 16-bit IEEE float.
    F16,
    /// 16-bit brain float.
    Bf16,
    /// Signed 32-bit integer.
    I32,
    /// Unsigned 32-bit integer.
    U32,
    /// 32-bit IEEE float.
    F32,
    /// 64-bit IEEE float.
    F64,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 64-bit integer.
    U64,
}

impl Dtype {
    /// Bytes per element for this dtype.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 | Dtype::F8E5M2 | Dtype::F8E4M3 => 1,
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::Bf16 => 2,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
        }
    }

    /// Parse the canonical safetensors dtype string (case-sensitive).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "BOOL" => Dtype::Bool,
            "U8" => Dtype::U8,
            "I8" => Dtype::I8,
            "F8_E5M2" => Dtype::F8E5M2,
            "F8_E4M3" => Dtype::F8E4M3,
            "I16" => Dtype::I16,
            "U16" => Dtype::U16,
            "F16" => Dtype::F16,
            "BF16" => Dtype::Bf16,
            "I32" => Dtype::I32,
            "U32" => Dtype::U32,
            "F32" => Dtype::F32,
            "F64" => Dtype::F64,
            "I64" => Dtype::I64,
            "U64" => Dtype::U64,
            _ => return None,
        })
    }
}

// ── Span arithmetic (pure; Kani harness target) ───────────────────

/// Byte span for `shape` × `dtype`, or `None` on u64 overflow.
///
/// Pure function separated from parsing so `#[cfg(kani)]` harnesses can
/// prove its arithmetic in isolation. An empty shape (scalar) has element
/// count 1 (empty product).
pub(crate) fn span_for(shape: &[usize], dtype: Dtype) -> Option<u64> {
    let mut product: u64 = 1;
    for &dim in shape {
        product = product.checked_mul(u64::try_from(dim).unwrap_or(u64::MAX))?;
    }
    product.checked_mul(dtype.byte_size() as u64)
}

// ── Metadata ──────────────────────────────────────────────────────

/// Manifest metadata for one named tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    /// Element type of the tensor.
    pub dtype: Dtype,
    /// Shape, in row-major dimension order. Empty means scalar.
    pub shape: Vec<usize>,
    /// `[start, end)` byte range within the data region.
    pub data_offsets: (usize, usize),
}

// ── Tensor view ───────────────────────────────────────────────────

/// A validated, borrowed view of one tensor: manifest metadata plus the
/// tensor's raw bytes (a slice of the parsed input).
#[derive(Debug)]
pub struct Tensor<'meta, 'data> {
    meta: &'meta TensorMeta,
    bytes: &'data [u8],
}

impl Tensor<'_, '_> {
    /// Element type of this tensor.
    #[must_use]
    pub fn dtype(&self) -> Dtype {
        self.meta.dtype
    }

    /// Shape, in row-major dimension order.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.meta.shape
    }

    /// `[start, end)` byte range within the data region.
    #[must_use]
    pub fn data_offsets(&self) -> (usize, usize) {
        self.meta.data_offsets
    }

    /// The tensor's raw bytes, little-endian element order, no padding.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }

    /// Element count: product of the shape dims (scalars have 1).
    #[must_use]
    pub fn elem_count(&self) -> u64 {
        self.meta
            .shape
            .iter()
            .map(|&d| u64::try_from(d).unwrap_or(u64::MAX))
            .product()
    }
}

// ── Parsed file ───────────────────────────────────────────────────

/// A parsed and fully validated safetensors manifest, borrowing the input
/// bytes.
///
/// Construct with [`SafeTensors::parse`]. All validation happens at parse
/// time: every tensor reachable afterwards satisfies the validation
/// contract in the module docs.
#[derive(Debug)]
pub struct SafeTensors<'a> {
    tensors: BTreeMap<String, TensorMeta>,
    metadata: BTreeMap<String, String>,
    data: &'a [u8],
}

impl<'a> SafeTensors<'a> {
    /// Parse and validate a safetensors file held in `bytes`.
    ///
    /// Zero-copy: the returned manifest borrows `bytes`; tensor byte views
    /// point into it.
    ///
    /// # Errors
    ///
    /// Every violation of the validation contract (module docs) returns a
    /// matching [`KatakuriError`] variant; see the variant docs for the
    /// exact conditions.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, KatakuriError> {
        let prefix: [u8; 8] =
            bytes
                .get(..8)
                .and_then(|s| s.try_into().ok())
                .ok_or(KatakuriError::TruncatedFile {
                    file_len: bytes.len(),
                })?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len > MAX_HEADER_BYTES {
            return Err(KatakuriError::HeaderTooLarge { header_len });
        }
        let available = bytes.len() - 8;
        if header_len > available as u64 {
            return Err(KatakuriError::HeaderLengthExceedsFile {
                header_len,
                available,
            });
        }
        let header_end = 8 + usize::try_from(header_len).expect("bounded by len");
        let header: Value = serde_json::from_slice(&bytes[8..header_end]).map_err(|e| {
            KatakuriError::HeaderParse {
                // serde's messages are parser output: a fixed phrase plus a
                // line and column. The only input serde ever echoes is one
                // scalar literal, through its private `Number` / `RawValue`
                // keys (under `arbitrary_precision` / `raw_value`) — bounded by
                // serde's own formatting. Kept WHOLE (the position is the actionable
                // part), with a control-character escape and a RENDERED-size
                // cap as a last-resort backstop. PR #25 round 3: excerpting it
                // here doubled the backslashes of serde's fixed `\u0000-\u001F`
                // phrase and cut away `at line 1 column 2` — for the three
                // bytes `22 01 22`.
                detail: parser_message(&e.to_string()),
            }
        })?;
        let map = header.as_object().ok_or(KatakuriError::HeaderNotAnObject)?;
        let data = &bytes[header_end..];

        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, entry) in map {
            if name == "__metadata__" {
                let obj = entry
                    .as_object()
                    .ok_or_else(|| KatakuriError::InvalidMetadata {
                        reason: format!("__metadata__ must be an object, got {}", json_kind(entry)),
                    })?;
                for (k, v) in obj {
                    let s = v.as_str().ok_or_else(|| KatakuriError::InvalidMetadata {
                        reason: format!("__metadata__[{}] must be a string", bounded_excerpt(k)),
                    })?;
                    metadata.insert(k.clone(), s.to_string());
                }
                continue;
            }
            let meta = parse_tensor_entry(name, entry, data.len())?;
            tensors.insert(name.clone(), meta);
        }
        validate_no_overlap(&tensors)?;

        Ok(Self {
            tensors,
            metadata,
            data,
        })
    }

    /// Tensor names, lexicographic order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Number of tensors in the manifest.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// The `__metadata__` string map (empty when absent).
    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Length of the data region in bytes.
    #[must_use]
    pub fn data_len(&self) -> usize {
        self.data.len()
    }

    /// Borrow a validated tensor view by name.
    ///
    /// # Errors
    ///
    /// [`KatakuriError::TensorNotFound`] when `name` is not in the manifest.
    pub fn tensor(&self, name: &str) -> Result<Tensor<'_, 'a>, KatakuriError> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| KatakuriError::TensorNotFound {
                name: bounded_excerpt(name),
            })?;
        let (start, end) = meta.data_offsets;
        Ok(Tensor {
            meta,
            bytes: &self.data[start..end],
        })
    }

    /// Upload one tensor's bytes into a device buffer via
    /// [`zunesha::Device::create_device_buffer`] (GPU-resident weights
    /// contract). The host view remains valid — the same weights can feed
    /// a precision CPU path or a Borsalino GPU path.
    ///
    /// # Errors
    ///
    /// [`KatakuriError::TensorNotFound`] on a lookup miss; any device
    /// failure (including `NoDevice` — the typed signal that no GPU
    /// backend exists and weights stay host-side) maps to
    /// [`KatakuriError::Device`].
    pub fn upload_to_device<D: zunesha::Device>(
        &self,
        name: &str,
        device: &D,
    ) -> Result<DeviceTensor, KatakuriError> {
        let t = self.tensor(name)?;
        let buffer = device.create_device_buffer(t.bytes())?;
        Ok(DeviceTensor {
            buffer,
            meta: t.meta.clone(),
        })
    }
}

/// A tensor's manifest plus its bytes living in a `zunesha::Buffer` on a
/// device.
#[derive(Debug)]
pub struct DeviceTensor {
    /// Device-owned byte buffer holding the tensor's data.
    pub buffer: zunesha::Buffer,
    /// The manifest entry the bytes were validated against.
    pub meta: TensorMeta,
}

// ── Entry parsing ─────────────────────────────────────────────────

fn parse_tensor_entry(
    name: &str,
    entry: &Value,
    data_len: usize,
) -> Result<TensorMeta, KatakuriError> {
    let obj = entry
        .as_object()
        .ok_or_else(|| KatakuriError::InvalidTensorInfo {
            tensor: bounded_excerpt(name),
            reason: format!("entry must be an object, got {}", json_kind(entry)),
        })?;
    for key in obj.keys() {
        if key != "dtype" && key != "shape" && key != "data_offsets" {
            return Err(KatakuriError::InvalidTensorInfo {
                tensor: bounded_excerpt(name),
                reason: format!("unknown field '{}'", bounded_excerpt(key)),
            });
        }
    }

    let dtype_str = obj.get("dtype").and_then(Value::as_str).ok_or_else(|| {
        KatakuriError::InvalidTensorInfo {
            tensor: bounded_excerpt(name),
            reason: "missing or non-string 'dtype'".to_string(),
        }
    })?;
    let dtype = Dtype::parse(dtype_str).ok_or_else(|| KatakuriError::InvalidDtype {
        tensor: bounded_excerpt(name),
        dtype: bounded_excerpt(dtype_str),
    })?;

    let shape_v = obj.get("shape").and_then(Value::as_array).ok_or_else(|| {
        KatakuriError::InvalidTensorInfo {
            tensor: bounded_excerpt(name),
            reason: "missing or non-array 'shape'".to_string(),
        }
    })?;
    let mut shape = Vec::with_capacity(shape_v.len());
    for dim in shape_v {
        let d = dim
            .as_u64()
            .and_then(|d| usize::try_from(d).ok())
            .ok_or_else(|| KatakuriError::InvalidTensorInfo {
                tensor: bounded_excerpt(name),
                reason: "shape dims must be non-negative integers".to_string(),
            })?;
        shape.push(d);
    }

    let offs = obj
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| KatakuriError::InvalidTensorInfo {
            tensor: bounded_excerpt(name),
            reason: "missing or non-array 'data_offsets'".to_string(),
        })?;
    if offs.len() != 2 {
        return Err(KatakuriError::InvalidTensorInfo {
            tensor: bounded_excerpt(name),
            reason: "data_offsets must have exactly two entries".to_string(),
        });
    }
    let to_usize =
        |v: &Value| -> Option<usize> { v.as_u64().and_then(|x| usize::try_from(x).ok()) };
    let (Some(start), Some(end)) = (to_usize(&offs[0]), to_usize(&offs[1])) else {
        return Err(KatakuriError::InvalidTensorInfo {
            tensor: bounded_excerpt(name),
            reason: "data_offsets entries must be non-negative integers".to_string(),
        });
    };

    if start > end || end > data_len {
        return Err(KatakuriError::OffsetOutOfBounds {
            tensor: bounded_excerpt(name),
            start,
            end,
            data_len,
        });
    }

    let expected = span_for(&shape, dtype).ok_or_else(|| KatakuriError::SizeOverflow {
        tensor: bounded_excerpt(name),
    })?;
    let found = u64::try_from(end - start).unwrap_or(u64::MAX);
    if expected != found {
        return Err(KatakuriError::SizeMismatch {
            tensor: bounded_excerpt(name),
            expected,
            found,
        });
    }

    Ok(TensorMeta {
        dtype,
        shape,
        data_offsets: (start, end),
    })
}

fn validate_no_overlap(tensors: &BTreeMap<String, TensorMeta>) -> Result<(), KatakuriError> {
    let mut spans: Vec<(&str, usize, usize)> = tensors
        .iter()
        .map(|(n, m)| (n.as_str(), m.data_offsets.0, m.data_offsets.1))
        // Empty spans claim zero bytes — they cannot conflict with any
        // other span (review round 1: zero-length tensors inside another
        // tensor's span were falsely rejected as overlapping).
        .filter(|&(_, start, end)| start < end)
        .collect();
    spans.sort_unstable_by_key(|&(_, start, _)| start);
    for pair in spans.windows(2) {
        let (prev_name, _, prev_end) = pair[0];
        let (next_name, next_start, _) = pair[1];
        if next_start < prev_end {
            return Err(KatakuriError::OverlappingTensors {
                first: bounded_excerpt(prev_name),
                second: bounded_excerpt(next_name),
                offset: next_start,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::MAX_DIAGNOSTIC_EXCERPT_BYTES;
    use serde_json::{Value, json};

    fn build_file(header: &Value, data: &[u8]) -> Vec<u8> {
        let header_bytes = serde_json::to_vec(header).expect("serialize header");
        let mut out = (header_bytes.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(data);
        out
    }

    fn simple_header() -> Value {
        json!({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}})
    }

    const SIMPLE_DATA: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

    // ── Dtype ─────────────────────────────────────────────────────

    #[test]
    fn dtype_byte_sizes_and_parse_roundtrip() {
        let all = [
            (Dtype::Bool, "BOOL", 1usize),
            (Dtype::U8, "U8", 1),
            (Dtype::I8, "I8", 1),
            (Dtype::F8E5M2, "F8_E5M2", 1),
            (Dtype::F8E4M3, "F8_E4M3", 1),
            (Dtype::I16, "I16", 2),
            (Dtype::U16, "U16", 2),
            (Dtype::F16, "F16", 2),
            (Dtype::Bf16, "BF16", 2),
            (Dtype::I32, "I32", 4),
            (Dtype::U32, "U32", 4),
            (Dtype::F32, "F32", 4),
            (Dtype::F64, "F64", 8),
            (Dtype::I64, "I64", 8),
            (Dtype::U64, "U64", 8),
        ];
        for (dt, s, size) in all {
            assert_eq!(dt.byte_size(), size, "{s}");
            assert_eq!(Dtype::parse(s), Some(dt), "{s}");
        }
        // Unknown and case-mismatched strings reject.
        assert_eq!(Dtype::parse("F128"), None);
        assert_eq!(Dtype::parse("f32"), None);
        assert_eq!(Dtype::parse(""), None);
    }

    // ── Header-level rejection ───────────────────────────────────

    #[test]
    fn parse_rejects_short_file() {
        assert!(matches!(
            SafeTensors::parse(&[]),
            Err(KatakuriError::TruncatedFile { file_len: 0 })
        ));
        assert!(matches!(
            SafeTensors::parse(&[0u8; 7]),
            Err(KatakuriError::TruncatedFile { file_len: 7 })
        ));
    }

    #[test]
    fn parse_rejects_header_too_large() {
        let mut bytes = 100_000_001u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::HeaderTooLarge {
                header_len: 100_000_001
            })
        ));
    }

    #[test]
    fn parse_rejects_header_len_exceeding_file() {
        let mut bytes = 100u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::HeaderLengthExceedsFile {
                header_len: 100,
                available: 2
            })
        ));
    }

    #[test]
    fn parse_rejects_invalid_json() {
        let mut bytes = 4u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"notj");
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::HeaderParse { detail }) => {
                assert!(!detail.is_empty());
            }
            other => panic!("expected HeaderParse, got {other:?}"),
        }
    }

    #[test]
    fn parse_rejects_non_object_header() {
        let mut bytes = 5u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"[1,2]");
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::HeaderNotAnObject)
        ));
    }

    // ── Metadata ─────────────────────────────────────────────────

    #[test]
    fn parse_rejects_invalid_metadata() {
        for bad in [json!(3), json!([1]), json!({"k": 1})] {
            let header = json!({"__metadata__": bad});
            let bytes = build_file(&header, &[]);
            assert!(
                matches!(
                    SafeTensors::parse(&bytes),
                    Err(KatakuriError::InvalidMetadata { .. })
                ),
                "metadata {bad} should reject"
            );
        }
    }

    #[test]
    fn metadata_roundtrip() {
        let header = json!({
            "__metadata__": {"format": "pt", "source": "katakuri-test"},
            "w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
        });
        let bytes = build_file(&header, &SIMPLE_DATA);
        let st = SafeTensors::parse(&bytes).expect("parse");
        assert_eq!(st.tensor_count(), 1);
        let md = st.metadata();
        assert_eq!(md.get("format"), Some(&"pt".to_string()));
        assert_eq!(md.get("source"), Some(&"katakuri-test".to_string()));
    }

    // ── Issue #23: every S1 name/dtype/field producer, FIELD-level ─────
    //
    // PR #25 round 2 (P2): reverting individual S1 name bounds survived the
    // whole digest suite — the loader-level controls assert the Display is
    // bounded, and a Display can be bounded by ANOTHER field. These assert
    // each FIELD, so a reverted bound at one site fails at least its own
    // field test here — for most sites only that one; the ledger lists one
    // site whose reversion fails three tests and another that fails two
    // field tests (round 13, P2: this said "exactly its own"). 100 KB
    // adversarial text at every site.

    /// A 100 KB name, bounded: 64 kept + "... (100000 bytes)".
    fn assert_bounded_field(field: &str, label: &str) {
        assert!(
            field.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES + 32,
            "{label} is {} bytes: {:?}",
            field.len(),
            field.chars().take(80).collect::<String>()
        );
        assert!(
            field.contains("(100000 bytes)"),
            "{label} stamps the true length: {field:?}"
        );
    }

    #[test]
    fn issue23_invalid_dtype_bounds_both_fields() {
        let huge = "t".repeat(100_000);
        let header =
            json!({ &huge: {"dtype": "D".repeat(100_000), "shape": [1], "data_offsets": [0, 0]} });
        let bytes = build_file(&header, &[]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::InvalidDtype { tensor, dtype }) => {
                assert_bounded_field(&tensor, "InvalidDtype.tensor");
                assert_bounded_field(&dtype, "InvalidDtype.dtype");
            }
            other => panic!("expected InvalidDtype, got {other:?}"),
        }
    }

    #[test]
    fn issue23_invalid_tensor_info_bounds_name_and_field_key() {
        let huge = "t".repeat(100_000);
        // unknown field → reason quotes the FIELD key
        let header = json!({ &huge: {"dtype": "F32", "shape": [1], "data_offsets": [0, 0], &"f".repeat(100_000): 0} });
        let bytes = build_file(&header, &[]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::InvalidTensorInfo { tensor, reason }) => {
                assert_bounded_field(&tensor, "InvalidTensorInfo.tensor");
                assert!(
                    reason.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES + 48,
                    "reason is {} bytes",
                    reason.len()
                );
                assert!(
                    reason.contains("(100000 bytes)"),
                    "field key stamped: {reason:?}"
                );
            }
            other => panic!("expected InvalidTensorInfo, got {other:?}"),
        }
        // missing dtype → tensor name still bounded
        let header = json!({ &huge: {"shape": [1], "data_offsets": [0, 0]} });
        let bytes = build_file(&header, &[]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::InvalidTensorInfo { tensor, .. }) => {
                assert_bounded_field(&tensor, "InvalidTensorInfo.tensor (missing dtype)");
            }
            other => panic!("expected InvalidTensorInfo, got {other:?}"),
        }
    }

    #[test]
    fn issue23_invalid_metadata_bounds_the_metadata_key() {
        let huge = "m".repeat(100_000);
        let header = json!({ "__metadata__": { &huge: 7 } });
        let bytes = build_file(&header, &[]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::InvalidMetadata { reason }) => {
                assert!(
                    reason.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES + 64,
                    "reason is {} bytes",
                    reason.len()
                );
                assert!(
                    reason.contains("(100000 bytes)"),
                    "metadata key stamped: {reason:?}"
                );
            }
            other => panic!("expected InvalidMetadata, got {other:?}"),
        }
    }

    #[test]
    fn issue23_overlapping_tensors_bounds_both_names_in_fields() {
        let a = "a".repeat(100_000);
        let b = "b".repeat(100_000);
        let header = json!({
            &a: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            &b: {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]},
        });
        let bytes = build_file(&header, &[0u8; 8]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::OverlappingTensors { first, second, .. }) => {
                assert_bounded_field(&first, "OverlappingTensors.first");
                assert_bounded_field(&second, "OverlappingTensors.second");
                assert!(
                    first.starts_with('a') && second.starts_with('b'),
                    "each field is its own name"
                );
            }
            other => panic!("expected OverlappingTensors, got {other:?}"),
        }
    }

    #[test]
    fn issue23_tensor_not_found_bounds_the_requested_name() {
        let bytes = build_file(
            &json!({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}),
            &[0u8; 4],
        );
        let st = SafeTensors::parse(&bytes).expect("parse");
        match st.tensor(&"n".repeat(100_000)) {
            Err(KatakuriError::TensorNotFound { name }) => {
                assert_bounded_field(&name, "TensorNotFound.name")
            }
            other => panic!("expected TensorNotFound, got {other:?}"),
        }
    }

    #[test]
    fn issue23_header_parse_detail_is_bounded_in_field() {
        let garbage = "{\"".to_string() + &"g".repeat(100_000);
        let hb = garbage.into_bytes();
        let mut bytes = (hb.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&hb);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::HeaderParse { detail }) => {
                assert!(
                    detail.len() <= MAX_DIAGNOSTIC_EXCERPT_BYTES + 32,
                    "detail is {} bytes",
                    detail.len()
                );
            }
            other => panic!("expected HeaderParse, got {other:?}"),
        }
    }

    /// PR #25 round 3, P2: this site was classed "equivalent" on a false
    /// claim ("39–50 bytes whatever the header"). Raw bytes `22 01 22` give
    /// an 81-byte serde message. The witness pins what that exposed: the
    /// message must survive WHOLE — excerpting it produced
    /// `…parsing a string a... (81 bytes)`, doubling serde's notation and
    /// cutting away `at line 1 column 2`, the only actionable part. (PR #25
    /// round 12, P2: this paragraph said column 3; the paragraph below,
    /// written in round 11, says 2.)
    ///
    /// What is true instead (measured, PR #25 rounds 10 and 11): into a
    /// `Value`, a 100 KB unknown key leaves no trace at all — serde's
    /// message is 36 bytes, ``expected `:` at line 1 column 100004``; a
    /// control character is NOT echoed — the 81 bytes here are a fixed
    /// phrase, ``control character (\u0000-\u001F) found while parsing a
    /// string at line 1 column 2``, identical for all 32 control
    /// characters but LF (which moves the position to line 2, column 0);
    /// and the only other echoes are the bounded private-key ones the
    /// rustdoc on `MAX_DIAGNOSTIC_PARSER_MESSAGE_BYTES` in `src/error.rs`
    /// enumerates. Size is not what tells a bounded parse from an unbounded
    /// one, and neither is the variant: a typed target with the bound in
    /// place also yields `HeaderParse`. What the test below the optimizer
    /// entry point catches is a wrong error variant, and a final size over
    /// the cap — not a change of parse target.
    #[test]
    fn issue23_header_parse_detail_keeps_the_parser_message_whole() {
        let header: &[u8] = &[0x22, 0x01, 0x22];
        let raw = serde_json::from_slice::<Value>(header)
            .expect_err("fixture must not parse")
            .to_string();
        assert!(
            raw.len() > MAX_DIAGNOSTIC_EXCERPT_BYTES,
            "fixture must exceed the 64-byte excerpt cap, got {} bytes: {raw:?}",
            raw.len()
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::HeaderParse { detail }) => {
                assert_eq!(detail, raw, "verbatim, position included");
                // a position is present — not pinned to a number I guessed
                assert!(detail.contains(" at line 1 column "), "{detail}");
            }
            other => panic!("expected HeaderParse, got {other:?}"),
        }
    }

    /// Every constant-reason `InvalidTensorInfo` branch, each with a header
    /// entry that triggers it under a 100 KB tensor name (PR #25 round 2,
    /// P2: these eleven bounds had no witness — a reverted one survived).
    #[test]
    fn issue23_every_tensor_info_branch_bounds_the_name() {
        let huge = "t".repeat(100_000);
        let cases: Vec<(&str, Value)> = vec![
            ("entry must be an object", json!(0)),
            (
                "missing or non-string 'dtype'",
                json!({"shape": [1], "data_offsets": [0, 0]}),
            ),
            (
                "missing or non-array 'shape'",
                json!({"dtype": "F32", "data_offsets": [0, 0]}),
            ),
            (
                "shape dims must be non-negative",
                json!({"dtype": "F32", "shape": [-1], "data_offsets": [0, 0]}),
            ),
            (
                "missing or non-array 'data_offsets'",
                json!({"dtype": "F32", "shape": [1]}),
            ),
            (
                "exactly two entries",
                json!({"dtype": "F32", "shape": [1], "data_offsets": [0]}),
            ),
            (
                "non-negative integers",
                json!({"dtype": "F32", "shape": [1], "data_offsets": [-1, 0]}),
            ),
        ];
        for (needle, entry) in cases {
            let header = json!({ &huge: entry });
            let bytes = build_file(&header, &[]);
            match SafeTensors::parse(&bytes) {
                Err(KatakuriError::InvalidTensorInfo { tensor, reason }) => {
                    assert!(
                        reason.contains(needle),
                        "row {:?} hit the wrong branch: {reason:?}",
                        needle
                    );
                    assert_bounded_field(&tensor, &format!("InvalidTensorInfo.tensor [{needle}]"));
                }
                other => panic!("row {needle:?}: expected InvalidTensorInfo, got {other:?}"),
            }
        }
        // The branches past the entry checks need a VALID entry that fails
        // later: offsets beyond the data region.
        {
            let header = json!({ &huge: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} });
            let bytes = build_file(&header, &[]);
            match SafeTensors::parse(&bytes) {
                Err(KatakuriError::OffsetOutOfBounds { tensor, .. }) => {
                    assert_bounded_field(&tensor, "OffsetOutOfBounds.tensor");
                }
                other => panic!("expected OffsetOutOfBounds, got {other:?}"),
            }
        }
        // SizeMismatch: a 1-element F32 shape with an 8-byte span.
        let header = json!({ &huge: {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]} });
        let bytes = build_file(&header, &[0u8; 8]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::SizeMismatch { tensor, .. }) => {
                assert_bounded_field(&tensor, "SizeMismatch.tensor")
            }
            other => panic!("expected SizeMismatch, got {other:?}"),
        }
        // SizeOverflow: shape×dtype overflows u64 (three u32-sized dims).
        let big = u32::MAX as u64;
        let header =
            json!({ &huge: {"dtype": "F64", "shape": [big, big, big], "data_offsets": [0, 0]} });
        let bytes = build_file(&header, &[]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::SizeOverflow { tensor }) => {
                assert_bounded_field(&tensor, "SizeOverflow.tensor")
            }
            other => panic!("expected SizeOverflow, got {other:?}"),
        }
    }

    // ── Tensor-entry rejection ───────────────────────────────────

    #[test]
    fn parse_rejects_unknown_dtype() {
        let header = json!({"w": {"dtype": "F128", "shape": [2], "data_offsets": [0, 8]}});
        let bytes = build_file(&header, &[0u8; 8]);
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::InvalidDtype {
                tensor,
                dtype
            }) if tensor == "w" && dtype == "F128"
        ));
    }

    #[test]
    fn parse_rejects_missing_fields() {
        for (label, entry) in [
            ("dtype", json!({"shape": [2], "data_offsets": [0, 8]})),
            ("shape", json!({"dtype": "F32", "data_offsets": [0, 8]})),
            ("data_offsets", json!({"dtype": "F32", "shape": [2]})),
        ] {
            let header = json!({"w": entry});
            let bytes = build_file(&header, &[0u8; 8]);
            match SafeTensors::parse(&bytes) {
                Err(KatakuriError::InvalidTensorInfo { reason, .. }) => {
                    assert!(reason.contains(label), "{label}: {reason}");
                }
                other => panic!("{label}: expected InvalidTensorInfo, got {other:?}"),
            }
        }
    }

    #[test]
    fn parse_rejects_unknown_tensor_field() {
        let header = json!({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8], "foo": 1}});
        let bytes = build_file(&header, &[0u8; 8]);
        match SafeTensors::parse(&bytes) {
            Err(KatakuriError::InvalidTensorInfo { reason, .. }) => {
                assert!(reason.contains("foo"), "reason names the field: {reason}");
            }
            other => panic!("expected InvalidTensorInfo, got {other:?}"),
        }
    }

    #[test]
    fn parse_rejects_bad_shape_entries() {
        for shape in [json!([-1]), json!([1.5]), json!("x")] {
            let header = json!({"w": {"dtype": "F32", "shape": shape, "data_offsets": [0, 8]}});
            let bytes = build_file(&header, &[0u8; 8]);
            assert!(
                matches!(
                    SafeTensors::parse(&bytes),
                    Err(KatakuriError::InvalidTensorInfo { .. })
                ),
                "shape {shape} should reject"
            );
        }
        // shape present but not an array at all
        let header = json!({"w": {"dtype": "F32", "shape": 2, "data_offsets": [0, 8]}});
        let bytes = build_file(&header, &[0u8; 8]);
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::InvalidTensorInfo { .. })
        ));
    }

    #[test]
    fn parse_rejects_bad_offsets_shape() {
        for offs in [json!([0]), json!([0, 8, 16]), json!("x")] {
            let header = json!({"w": {"dtype": "F32", "shape": [2], "data_offsets": offs}});
            let bytes = build_file(&header, &[0u8; 8]);
            assert!(
                matches!(
                    SafeTensors::parse(&bytes),
                    Err(KatakuriError::InvalidTensorInfo { .. })
                ),
                "offsets {offs} should reject"
            );
        }
    }

    // ── Offset / span validation ─────────────────────────────────

    #[test]
    fn parse_rejects_offset_out_of_bounds() {
        let header = json!({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}});
        let bytes = build_file(&header, &[0u8; 8]);
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::OffsetOutOfBounds {
                tensor,
                start: 0,
                end: 16,
                data_len: 8
            }) if tensor == "w"
        ));
        // start > end is also out of bounds
        let header = json!({"w": {"dtype": "F32", "shape": [2], "data_offsets": [6, 2]}});
        let bytes = build_file(&header, &[0u8; 8]);
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::OffsetOutOfBounds {
                start: 6,
                end: 2,
                ..
            })
        ));
    }

    #[test]
    fn parse_rejects_size_mismatch() {
        let header = json!({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 12]}});
        let bytes = build_file(&header, &[0u8; 12]);
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::SizeMismatch {
                tensor,
                expected: 8,
                found: 12
            }) if tensor == "w"
        ));
    }

    #[test]
    fn parse_rejects_size_overflow() {
        // Three `u32::MAX` dimensions: each fits a 32-bit `usize`, and their
        // product overflows on every target — (2^32 - 1)^2 already exceeds a
        // 32-bit `usize`, and the cube a `u64`. (PR #25 round 7, P3: with
        // `u64::MAX` dimensions a 32-bit target rejected the DIMENSIONS, with
        // `InvalidTensorInfo`, before any product was formed — so this test
        // failed under wasm32, on `develop` too.)
        let header = json!({"w": {"dtype": "F64", "shape": [u32::MAX, u32::MAX, u32::MAX], "data_offsets": [0, 0]}});
        let bytes = build_file(&header, &[]);
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::SizeOverflow { tensor }) if tensor == "w"
        ));
    }

    #[test]
    fn parse_rejects_overlapping_tensors() {
        let header = json!({
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
        });
        let bytes = build_file(&header, &[0u8; 12]);
        assert!(matches!(
            SafeTensors::parse(&bytes),
            Err(KatakuriError::OverlappingTensors {
                first,
                second,
                offset: 4
            }) if first == "a" && second == "b"
        ));
    }

    #[test]
    fn parse_allows_empty_tensors_within_other_spans() {
        // Review round 1: empty spans claim zero bytes and must not reject.
        for z_offsets in [[0, 0], [4, 4]] {
            let header = json!({
                "a": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
                "z": {"dtype": "U8", "shape": [0], "data_offsets": z_offsets}
            });
            let bytes = build_file(&header, &[0u8; 8]);
            let st = SafeTensors::parse(&bytes).expect("empty spans cannot overlap");
            assert_eq!(st.tensor_count(), 2);
            assert_eq!(st.tensor("a").unwrap().bytes().len(), 8);
            assert_eq!(st.tensor("z").unwrap().bytes(), &[] as &[u8]);
        }
    }

    // ── Acceptance ───────────────────────────────────────────────

    #[test]
    fn parse_allows_gap_between_tensors() {
        let header = json!({
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [12, 20]}
        });
        let mut data = vec![0xAA; 20];
        data[12..20].copy_from_slice(&[9, 8, 7, 6, 5, 4, 3, 2]);
        let bytes = build_file(&header, &data);
        let st = SafeTensors::parse(&bytes).expect("gap is legal");
        assert_eq!(st.tensor_count(), 2);
        assert_eq!(st.data_len(), 20);
        assert_eq!(st.tensor("a").unwrap().bytes(), &data[0..8]);
        let b = st.tensor("b").unwrap();
        assert_eq!(b.data_offsets(), (12, 20));
        assert_eq!(b.bytes(), &[9, 8, 7, 6, 5, 4, 3, 2]);
    }

    #[test]
    fn parse_scalar_tensor() {
        let header = json!({"s": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]}});
        let bytes = build_file(&header, &[1, 2, 3, 4]);
        let st = SafeTensors::parse(&bytes).expect("scalar parses");
        let t = st.tensor("s").unwrap();
        assert_eq!(t.elem_count(), 1, "empty product is 1");
        assert_eq!(t.bytes(), &[1, 2, 3, 4]);
    }

    #[test]
    fn parse_zero_dim_tensor() {
        let header = json!({"z": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}});
        let bytes = build_file(&header, &[]);
        let st = SafeTensors::parse(&bytes).expect("zero-dim parses");
        let t = st.tensor("z").unwrap();
        assert_eq!(t.elem_count(), 0);
        assert!(t.bytes().is_empty());
    }

    #[test]
    fn parse_empty_manifest() {
        let bytes = build_file(&json!({}), &[]);
        let st = SafeTensors::parse(&bytes).expect("empty manifest parses");
        assert_eq!(st.tensor_count(), 0);
        assert_eq!(st.names().count(), 0);
        assert!(st.metadata().is_empty());
        assert_eq!(st.data_len(), 0);
    }

    #[test]
    fn names_are_lexicographic() {
        let header = simple_header();
        let bytes = build_file(&header, &SIMPLE_DATA);
        let st = SafeTensors::parse(&bytes).expect("parse");
        let names: Vec<&str> = st.names().collect();
        assert_eq!(names, ["w"]);
        let header = json!({
            "b.w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "a.w": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
            "c.w": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}
        });
        let bytes = build_file(&header, &[0u8; 24]);
        let st = SafeTensors::parse(&bytes).expect("parse");
        let names: Vec<&str> = st.names().collect();
        assert_eq!(names, ["a.w", "b.w", "c.w"]);
    }

    #[test]
    fn tensor_lookup_hit_and_miss() {
        let bytes = build_file(&simple_header(), &SIMPLE_DATA);
        let st = SafeTensors::parse(&bytes).expect("parse");
        let t = st.tensor("w").expect("hit");
        assert_eq!(t.bytes(), &SIMPLE_DATA);
        assert!(matches!(
            st.tensor("nope"),
            Err(KatakuriError::TensorNotFound { name }) if name == "nope"
        ));
    }

    // ── Device seam ──────────────────────────────────────────────

    #[test]
    fn upload_to_nodevice_reports_no_device_and_host_stays_available() {
        let bytes = build_file(&simple_header(), &SIMPLE_DATA);
        let st = SafeTensors::parse(&bytes).expect("parse");
        let stub = zunesha::NoDeviceStub;
        let err = st
            .upload_to_device("w", &stub)
            .expect_err("stub has no device");
        assert!(matches!(
            err,
            KatakuriError::Device(zunesha::DeviceError::NoDevice)
        ));
        // NoDevice path is first-class: the host view is unaffected.
        let t = st.tensor("w").expect("host view still available");
        assert_eq!(t.bytes(), &SIMPLE_DATA);
    }

    // ── MiniLM-shaped round-trip ─────────────────────────────────

    fn minilm_entries(vocab: usize, hidden: usize, layers: usize) -> Vec<(String, Vec<usize>)> {
        let mut entries = vec![
            (
                "embeddings.word_embeddings.weight".to_string(),
                vec![vocab, hidden],
            ),
            (
                "embeddings.position_embeddings.weight".to_string(),
                vec![512, hidden],
            ),
            (
                "embeddings.token_type_embeddings.weight".to_string(),
                vec![2, hidden],
            ),
            ("embeddings.LayerNorm.weight".to_string(), vec![hidden]),
            ("embeddings.LayerNorm.bias".to_string(), vec![hidden]),
        ];
        for layer in 0..layers {
            for suffix in [
                "attention.self.query.weight",
                "attention.self.query.bias",
                "attention.self.key.weight",
                "attention.self.key.bias",
                "attention.self.value.weight",
                "attention.self.value.bias",
                "attention.output.dense.weight",
                "attention.output.dense.bias",
                "attention.output.LayerNorm.weight",
                "attention.output.LayerNorm.bias",
                "intermediate.dense.weight",
                "intermediate.dense.bias",
                "output.dense.weight",
                "output.dense.bias",
                "output.LayerNorm.weight",
                "output.LayerNorm.bias",
            ] {
                let name = format!("encoder.layer.{layer}.{suffix}");
                let shape = if suffix.ends_with(".bias") || suffix.contains("LayerNorm") {
                    vec![hidden]
                } else {
                    vec![hidden, hidden]
                };
                entries.push((name, shape));
            }
        }
        entries.push(("pooler.dense.weight".to_string(), vec![hidden, hidden]));
        entries.push(("pooler.dense.bias".to_string(), vec![hidden]));
        entries
    }

    fn build_safetensors(entries: &[(String, Vec<usize>)]) -> (Vec<u8>, Vec<Vec<u8>>) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut payloads = Vec::new();
        for (idx, (name, shape)) in entries.iter().enumerate() {
            let len: usize = shape.iter().product::<usize>() * 4; // F32
            let payload: Vec<u8> = (0..len).map(|i| ((idx * 31 + i) % 251) as u8).collect();
            let start = data.len();
            data.extend_from_slice(&payload);
            header.insert(
                name.clone(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [start, start + len]}),
            );
            payloads.push(payload);
        }
        (build_file(&Value::Object(header), &data), payloads)
    }

    #[test]
    fn roundtrip_minilm_shaped_manifest() {
        let entries = minilm_entries(32, 8, 6);
        assert_eq!(entries.len(), 103, "5 embedding + 6×16 encoder + 2 pooler");
        let (file, payloads) = build_safetensors(&entries);
        let st = SafeTensors::parse(&file).expect("MiniLM-shaped file parses");
        assert_eq!(st.tensor_count(), 103);
        for name in [
            "embeddings.word_embeddings.weight",
            "encoder.layer.0.attention.self.query.weight",
            "encoder.layer.5.output.LayerNorm.bias",
            "pooler.dense.weight",
        ] {
            assert!(st.tensor(name).is_ok(), "missing {name}");
        }
        for (idx, (name, shape)) in entries.iter().enumerate() {
            let t = st.tensor(name).expect(name);
            assert_eq!(t.dtype(), Dtype::F32, "{name}");
            assert_eq!(t.shape(), &shape[..], "{name}");
            let expected_elems: u64 = shape.iter().map(|&d| d as u64).product();
            assert_eq!(t.elem_count(), expected_elems, "{name}");
            assert_eq!(t.bytes(), payloads[idx].as_slice(), "{name} bytes");
        }
        let covered: usize = payloads.iter().map(Vec::len).sum();
        assert_eq!(st.data_len(), covered, "gap-free build covers exactly");
    }
}
