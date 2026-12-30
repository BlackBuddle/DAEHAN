// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust `.safetensors` header/offset manifest audit and IEEE-754 `BF16` / `F16` / `F32`
//! bit-exact converters (`0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;
use std::collections::BTreeMap;

use crate::json_mini::{parse_json_strict_unique, JsonError, JsonValue};

/// Hard ceiling (`64 MiB`) on `.safetensors` JSON header byte length.
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Supported `.safetensors` tensor dtypes for header/offset auditing.
///
/// Floating-point decoding ([`decode_tensor_bytes_to_f32`]) accepts only `F32`, `F16`, and `BF16`,
/// failing closed on integer/boolean/`F64` dtypes so multimodal auxiliary tensors (`model.visual.*`,
/// `mtp.*`) can be audited cleanly without allowing non-float text-backbone weights.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafetensorsDtype {
    F64,
    F32,
    F16,
    BF16,
    F8_E4M3,
    I64,
    I32,
    I16,
    I8,
    U8,
    BOOL,
}

impl SafetensorsDtype {
    #[must_use]
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name {
            "F64" => Some(Self::F64),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            "F8_E4M3" => Some(Self::F8_E4M3),
            "I64" => Some(Self::I64),
            "I32" => Some(Self::I32),
            "I16" => Some(Self::I16),
            "I8" => Some(Self::I8),
            "U8" => Some(Self::U8),
            "BOOL" => Some(Self::BOOL),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str_name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F8_E4M3 => "F8_E4M3",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::BOOL => "BOOL",
        }
    }

    #[must_use]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F8_E4M3 | Self::I8 | Self::U8 | Self::BOOL => 1,
        }
    }
}

/// Validated metadata entry for one tensor in a `.safetensors` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorMeta {
    pub name: String,
    pub dtype: SafetensorsDtype,
    pub shape: Vec<usize>,
    pub data_offsets: (u64, u64),
}

impl SafetensorsTensorMeta {
    /// Checked total element count across `shape`.
    #[must_use]
    pub fn numel(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
    }

    /// Byte length (`end - begin`) in the data section.
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }
}

/// Audited `.safetensors` header manifest with non-overlapping tensor byte ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsManifest {
    pub tensors: BTreeMap<String, SafetensorsTensorMeta>,
    pub data_section_byte_len: u64,
}

impl SafetensorsManifest {
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&SafetensorsTensorMeta> {
        self.tensors.get(name)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Fail-closed audit errors returned by `.safetensors` header/data parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetensorsError {
    HeaderTooLarge { len: u64, max: usize },
    EmptyHeader,
    InvalidUtf8,
    Json(JsonError),
    InvalidHeaderFormat(&'static str),
    UnsupportedDtype { tensor: String, dtype: String },
    ShapeOverflow { tensor: String },
    InvalidOffsets { tensor: String, begin: u64, end: u64, data_len: u64 },
    ByteLengthMismatch { tensor: String, expected: u64, actual: u64 },
    OverlappingOffsets { prev_tensor: String, prev_end: u64, tensor: String, begin: u64 },
    DecodeLengthMismatch { expected_bytes: usize, actual_bytes: usize },
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeaderTooLarge { len, max } => {
                write!(f, "safetensors header {len} B exceeds maximum {max} B")
            }
            Self::EmptyHeader => write!(f, "safetensors header is empty"),
            Self::InvalidUtf8 => write!(f, "safetensors header is not valid UTF-8"),
            Self::Json(err) => write!(f, "safetensors header JSON error: {err}"),
            Self::InvalidHeaderFormat(msg) => write!(f, "invalid safetensors header: {msg}"),
            Self::UnsupportedDtype { tensor, dtype } => {
                write!(f, "tensor '{tensor}' has unsupported dtype '{dtype}'")
            }
            Self::ShapeOverflow { tensor } => {
                write!(f, "tensor '{tensor}' shape/byte-length arithmetic overflow")
            }
            Self::InvalidOffsets {
                tensor,
                begin,
                end,
                data_len,
            } => write!(
                f,
                "tensor '{tensor}' offsets [{begin}, {end}) invalid for data section len {data_len}"
            ),
            Self::ByteLengthMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' offset byte length {actual} != expected {expected}"
            ),
            Self::OverlappingOffsets {
                prev_tensor,
                prev_end,
                tensor,
                begin,
            } => write!(
                f,
                "tensor '{tensor}' offset {begin} overlaps '{prev_tensor}' end {prev_end}"
            ),
            Self::DecodeLengthMismatch {
                expected_bytes,
                actual_bytes,
            } => write!(
                f,
                "safetensors raw slice length {actual_bytes} B != expected {expected_bytes} B"
            ),
        }
    }
}

impl std::error::Error for SafetensorsError {}

impl From<JsonError> for SafetensorsError {
    fn from(value: JsonError) -> Self {
        Self::Json(value)
    }
}

/// Decode the leading 8-byte little-endian header length prefix of a `.safetensors` file
/// and enforce `1..=MAX_SAFETENSORS_HEADER_BYTES`.
pub fn parse_safetensors_header_prefix(prefix_8_bytes: &[u8; 8]) -> Result<usize, SafetensorsError> {
    let len_u64 = u64::from_le_bytes(*prefix_8_bytes);
    if len_u64 == 0 {
        return Err(SafetensorsError::EmptyHeader);
    }
    if len_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(SafetensorsError::HeaderTooLarge {
            len: len_u64,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }
    Ok(len_u64 as usize)
}

fn parse_strict_nonneg_u64(
    val: &JsonValue,
    err_msg: &'static str,
) -> Result<u64, SafetensorsError> {
    match val {
        JsonValue::Int(i) if *i >= 0 => Ok(*i as u64),
        _ => Err(SafetensorsError::InvalidHeaderFormat(err_msg)),
    }
}

/// Parse and strictly audit a `.safetensors` JSON header byte slice against `data_section_byte_len`.
///
/// Enforces:
/// - `1 <= header_json_bytes.len() <= 64 MiB`
/// - `"__metadata__"` ignored
/// - `dtype in {F64, F32, F16, BF16, I64, I32, I16, I8, U8, BOOL}`
/// - checked multiplication across `shape` and `dtype.elem_bytes()`
/// - `begin <= end <= data_section_byte_len` and `end - begin == expected_byte_len`
/// - zero overlapping `[begin, end)` intervals across all tensors
pub fn parse_safetensors_header_bytes(
    header_json_bytes: &[u8],
    data_section_byte_len: u64,
) -> Result<SafetensorsManifest, SafetensorsError> {
    if header_json_bytes.is_empty() {
        return Err(SafetensorsError::EmptyHeader);
    }
    if header_json_bytes.len() > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(SafetensorsError::HeaderTooLarge {
            len: header_json_bytes.len() as u64,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }

    let header_str =
        core::str::from_utf8(header_json_bytes).map_err(|_| SafetensorsError::InvalidUtf8)?;
    let root = parse_json_strict_unique(header_str)?;
    let obj = root
        .as_object()
        .ok_or(SafetensorsError::InvalidHeaderFormat(
            "top-level header must be a JSON object",
        ))?;

    let mut tensors = BTreeMap::new();
    let mut intervals: Vec<(u64, u64, String)> = Vec::with_capacity(obj.len());

    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let entry = val
            .as_object()
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata entry must be a JSON object",
            ))?;

        let dtype_str = entry
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata missing string 'dtype'",
            ))?;
        let dtype = SafetensorsDtype::from_str_name(dtype_str).ok_or_else(|| {
            SafetensorsError::UnsupportedDtype {
                tensor: name.clone(),
                dtype: dtype_str.to_owned(),
            }
        })?;

        let shape_arr = entry
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata missing array 'shape'",
            ))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim_val in shape_arr {
            let dim_u64 = parse_strict_nonneg_u64(
                dim_val,
                "shape dimensions must be non-negative integers",
            )?;
            let dim = usize::try_from(dim_u64).map_err(|_| SafetensorsError::ShapeOverflow {
                tensor: name.clone(),
            })?;
            shape.push(dim);
        }

        let offsets_arr = entry
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or(SafetensorsError::InvalidHeaderFormat(
                "tensor metadata missing array 'data_offsets'",
            ))?;
        if offsets_arr.len() != 2 {
            return Err(SafetensorsError::InvalidHeaderFormat(
                "'data_offsets' must contain exactly 2 integers [begin, end]",
            ));
        }
        let begin = parse_strict_nonneg_u64(
            &offsets_arr[0],
            "data_offsets[0] must be non-negative integer",
        )?;
        let end = parse_strict_nonneg_u64(
            &offsets_arr[1],
            "data_offsets[1] must be non-negative integer",
        )?;

        let numel = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| SafetensorsError::ShapeOverflow {
                tensor: name.clone(),
            })?;
        let expected_bytes = numel
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| SafetensorsError::ShapeOverflow {
                tensor: name.clone(),
            })?;

        if begin > end || end > data_section_byte_len {
            return Err(SafetensorsError::InvalidOffsets {
                tensor: name.clone(),
                begin,
                end,
                data_len: data_section_byte_len,
            });
        }
        let actual_bytes = end - begin;
        if actual_bytes != expected_bytes {
            return Err(SafetensorsError::ByteLengthMismatch {
                tensor: name.clone(),
                expected: expected_bytes,
                actual: actual_bytes,
            });
        }

        intervals.push((begin, end, name.clone()));
        tensors.insert(
            name.clone(),
            SafetensorsTensorMeta {
                name: name.clone(),
                dtype,
                shape,
                data_offsets: (begin, end),
            },
        );
    }

    intervals.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for pair in intervals.windows(2) {
        let (_, prev_end, prev_name) = &pair[0];
        let (cur_begin, _, cur_name) = &pair[1];
        if cur_begin < prev_end {
            return Err(SafetensorsError::OverlappingOffsets {
                prev_tensor: prev_name.clone(),
                prev_end: *prev_end,
                tensor: cur_name.clone(),
                begin: *cur_begin,
            });
        }
    }

    Ok(SafetensorsManifest {
        tensors,
        data_section_byte_len,
    })
}

/// Bit-exact little-endian `BF16` -> `F32` conversion.
#[inline]
#[must_use]
pub fn bf16_le_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u32::from(u16::from_le_bytes(bytes)) << 16;
    f32::from_bits(bits)
}

/// IEEE-754 round-to-nearest-even `F32` -> little-endian `BF16` conversion
/// (preserving quiet NaN payload).
#[inline]
#[must_use]
pub fn f32_to_bf16_le(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    if value.is_nan() {
        let qnan = ((bits >> 16) as u16) | 0x0040;
        return qnan.to_le_bytes();
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    let rounded = bits.wrapping_add(rounding_bias);
    ((rounded >> 16) as u16).to_le_bytes()
}

/// Bit-exact IEEE-754 little-endian `F16` (binary16) -> `F32` (binary32) conversion,
/// handling zero, subnormals, normals, infinities, and quiet NaNs.
#[inline]
#[must_use]
pub fn f16_le_to_f32(bytes: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(bytes);
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);

    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut mant = frac;
            let mut e: i32 = -14;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                e -= 1;
            }
            let norm_frac = (mant & 0x03FF) << 13;
            let norm_exp = ((e + 127) as u32) << 23;
            sign | norm_exp | norm_frac
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let norm_exp = (exp + (127 - 15)) << 23;
        let norm_frac = frac << 13;
        sign | norm_exp | norm_frac
    };
    f32::from_bits(f_bits)
}

/// Bit-exact OCP FP8 `E4M3FN` (`float8_e4m3fn`, bias=7, no infinities, `0x7F`/`0xFF` = NaN)
/// -> IEEE-754 `F32` conversion (`0` unsafe).
#[inline]
#[must_use]
pub fn fp8_e4m3fn_to_f32(byte: u8) -> f32 {
    let sign = u32::from(byte & 0x80) << 24;
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = f32::from(mant) * (1.0 / 512.0);
        return if sign != 0 { -val } else { val };
    }
    let f32_exp = (u32::from(exp) + (127 - 7)) << 23;
    let f32_mant = u32::from(mant) << 20;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Decode a raw little-endian tensor byte slice of `dtype` (`F32`, `F16`, or `BF16`) into `out`.
/// Rejects non-floating-point / `F64` / `F8_E4M3` dtypes fail-closed with [`SafetensorsError::UnsupportedDtype`]
/// (FP8 weights require companion scale metadata and must be decoded via [`fp8_e4m3fn_to_f32`]).
pub fn decode_tensor_bytes_to_f32(
    dtype: SafetensorsDtype,
    raw: &[u8],
    out: &mut [f32],
) -> Result<(), SafetensorsError> {
    match dtype {
        SafetensorsDtype::F32 | SafetensorsDtype::F16 | SafetensorsDtype::BF16 => {}
        other => {
            return Err(SafetensorsError::UnsupportedDtype {
                tensor: "<decode_tensor_bytes_to_f32>".to_owned(),
                dtype: other.as_str_name().to_owned(),
            });
        }
    }

    let elem_bytes = dtype.elem_bytes() as usize;
    let expected_bytes =
        out.len()
            .checked_mul(elem_bytes)
            .ok_or(SafetensorsError::DecodeLengthMismatch {
                expected_bytes: usize::MAX,
                actual_bytes: raw.len(),
            })?;
    if raw.len() != expected_bytes {
        return Err(SafetensorsError::DecodeLengthMismatch {
            expected_bytes,
            actual_bytes: raw.len(),
        });
    }

    match dtype {
        SafetensorsDtype::F32 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        SafetensorsDtype::F16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_le_to_f32([chunk[0], chunk[1]]);
            }
        }
        SafetensorsDtype::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_le_to_f32([chunk[0], chunk[1]]);
            }
        }
        SafetensorsDtype::F64
        | SafetensorsDtype::F8_E4M3
        | SafetensorsDtype::I64
        | SafetensorsDtype::I32
        | SafetensorsDtype::I16
        | SafetensorsDtype::I8
        | SafetensorsDtype::U8
        | SafetensorsDtype::BOOL => {
            return Err(SafetensorsError::UnsupportedDtype {
                tensor: "<decode_tensor_bytes_to_f32>".to_owned(),
                dtype: dtype.as_str_name().to_owned(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_manifest_audit_and_guards() {
        let header = br#"{
            "__metadata__": {"format": "pt"},
            "embed.weight": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]},
            "norm.weight": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}
        }"#;
        let manifest = parse_safetensors_header_bytes(header, 24).expect("valid manifest");
        assert_eq!(manifest.len(), 2);
        let emb = manifest.get("embed.weight").expect("embed");
        assert_eq!(emb.dtype, SafetensorsDtype::BF16);
        assert_eq!(emb.shape, vec![4, 2]);
        assert_eq!(emb.numel(), Some(8));
        assert_eq!(emb.byte_len(), 16);

        // Overlapping intervals rejected
        let overlap = br#"{
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(overlap, 16),
            Err(SafetensorsError::OverlappingOffsets { .. })
        ));

        // Checked shape overflow rejected
        let overflow = br#"{
            "huge": {"dtype": "F32", "shape": [4294967296, 4294967296], "data_offsets": [0, 16]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(overflow, 16),
            Err(SafetensorsError::ShapeOverflow { .. })
        ));

        // Out-of-bounds offset rejected
        assert!(matches!(
            parse_safetensors_header_bytes(header, 20),
            Err(SafetensorsError::InvalidOffsets { .. })
        ));

        // Duplicate tensor key inside a single shard header must fail closed
        let dup_key = br#"{
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(dup_key, 16),
            Err(SafetensorsError::Json(_))
        ));

        // Header > 64 MiB prefix rejected
        let huge_prefix = ((MAX_SAFETENSORS_HEADER_BYTES as u64) + 1).to_le_bytes();
        assert!(matches!(
            parse_safetensors_header_prefix(&huge_prefix),
            Err(SafetensorsError::HeaderTooLarge { .. })
        ));

        // Float / exponential saturation in shape or data_offsets must fail closed
        let float_shape = br#"{
            "zero_huge": {"dtype": "F32", "shape": [0, 1e100], "data_offsets": [0, 0]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(float_shape, 16),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));

        let frac_shape = br#"{
            "f": {"dtype": "F32", "shape": [2.0], "data_offsets": [0, 8]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(frac_shape, 16),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));

        let neg_shape = br#"{
            "neg": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 0]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(neg_shape, 16),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));

        let float_offsets = br#"{
            "off": {"dtype": "F32", "shape": [2], "data_offsets": [0, 1e100]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(float_offsets, u64::MAX),
            Err(SafetensorsError::InvalidHeaderFormat(_))
        ));
    }

    #[test]
    fn test_bf16_f16_f32_bit_exact_converters() {
        // BF16 round-trip + RNE rounding
        for &v in &[0.0f32, -0.0, 1.0, -3.5, 42.25, f32::INFINITY, f32::NEG_INFINITY] {
            let bf = f32_to_bf16_le(v);
            let back = bf16_le_to_f32(bf);
            assert_eq!(back.to_bits(), v.to_bits());
        }
        assert!(bf16_le_to_f32(f32_to_bf16_le(f32::NAN)).is_nan());

        // F16 exact special & subnormal values
        assert_eq!(f16_le_to_f32(0x0000u16.to_le_bytes()).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_le_to_f32(0x8000u16.to_le_bytes()).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_le_to_f32(0x3C00u16.to_le_bytes()), 1.0f32);
        assert_eq!(f16_le_to_f32(0xC000u16.to_le_bytes()), -2.0f32);
        assert_eq!(f16_le_to_f32(0x0001u16.to_le_bytes()), 2.0f32.powi(-24));
        assert_eq!(
            f16_le_to_f32(0x03FFu16.to_le_bytes()),
            1023.0f32 * 2.0f32.powi(-24)
        );
        assert!(f16_le_to_f32(0x7C00u16.to_le_bytes()).is_infinite());
        assert!(f16_le_to_f32(0xFC00u16.to_le_bytes()).is_infinite());
        assert!(f16_le_to_f32(0x7E00u16.to_le_bytes()).is_nan());

        // Bulk decode_tensor_bytes_to_f32
        let raw_bf16: Vec<u8> = [1.5f32, -2.0, 0.25]
            .iter()
            .flat_map(|&x| f32_to_bf16_le(x))
            .collect();
        let mut out = [0.0f32; 3];
        decode_tensor_bytes_to_f32(SafetensorsDtype::BF16, &raw_bf16, &mut out)
            .expect("decode bf16");
        assert_eq!(out, [1.5, -2.0, 0.25]);
    }

    #[test]
    fn test_safetensors_non_float_auxiliary_dtypes_audit_and_decode_reject() {
        let header = br#"{
            "model.visual.pos_ids": {"dtype": "I64", "shape": [2], "data_offsets": [0, 16]},
            "model.visual.grid": {"dtype": "I32", "shape": [2], "data_offsets": [16, 24]},
            "model.visual.idx16": {"dtype": "I16", "shape": [2], "data_offsets": [24, 28]},
            "model.visual.q8": {"dtype": "I8", "shape": [2], "data_offsets": [28, 30]},
            "model.visual.u8": {"dtype": "U8", "shape": [2], "data_offsets": [30, 32]},
            "model.visual.mask": {"dtype": "BOOL", "shape": [4], "data_offsets": [32, 36]},
            "mtp.scale_f64": {"dtype": "F64", "shape": [1], "data_offsets": [36, 44]},
            "model.language_model.norm.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [44, 48]}
        }"#;
        let manifest =
            parse_safetensors_header_bytes(header, 48).expect("auxiliary dtypes must audit cleanly");
        assert_eq!(manifest.len(), 8);
        assert_eq!(manifest.get("model.visual.pos_ids").unwrap().dtype, SafetensorsDtype::I64);
        assert_eq!(manifest.get("model.visual.grid").unwrap().dtype, SafetensorsDtype::I32);
        assert_eq!(manifest.get("model.visual.idx16").unwrap().dtype, SafetensorsDtype::I16);
        assert_eq!(manifest.get("model.visual.q8").unwrap().dtype, SafetensorsDtype::I8);
        assert_eq!(manifest.get("model.visual.u8").unwrap().dtype, SafetensorsDtype::U8);
        assert_eq!(manifest.get("model.visual.mask").unwrap().dtype, SafetensorsDtype::BOOL);
        assert_eq!(manifest.get("mtp.scale_f64").unwrap().dtype, SafetensorsDtype::F64);

        // Byte-length mismatch on integer/bool dtypes still fails closed!
        let bad_len = br#"{
            "model.visual.pos_ids": {"dtype": "I64", "shape": [2], "data_offsets": [0, 8]}
        }"#;
        assert!(matches!(
            parse_safetensors_header_bytes(bad_len, 16),
            Err(SafetensorsError::ByteLengthMismatch {
                expected: 16,
                actual: 8,
                ..
            })
        ));

        // Decoding any non-float / F64 dtype to f32 MUST fail closed with UnsupportedDtype!
        for dtype in [
            SafetensorsDtype::F64,
            SafetensorsDtype::I64,
            SafetensorsDtype::I32,
            SafetensorsDtype::I16,
            SafetensorsDtype::I8,
            SafetensorsDtype::U8,
            SafetensorsDtype::BOOL,
        ] {
            let raw = vec![0u8; dtype.elem_bytes() as usize];
            let mut out = [0.0f32; 1];
            assert!(
                matches!(
                    decode_tensor_bytes_to_f32(dtype, &raw, &mut out),
                    Err(SafetensorsError::UnsupportedDtype { .. })
                ),
                "dtype {dtype:?} must fail closed in decode_tensor_bytes_to_f32"
            );
        }
    }

    #[test]
    fn test_fp8_e4m3fn_decode_and_manifest_audit() {
        assert_eq!(fp8_e4m3fn_to_f32(0x00), 0.0);
        assert!(fp8_e4m3fn_to_f32(0x80).is_sign_negative() && fp8_e4m3fn_to_f32(0x80) == 0.0);
        assert!((fp8_e4m3fn_to_f32(0x01) - (1.0 / 512.0)).abs() < 1e-9);
        assert!((fp8_e4m3fn_to_f32(0x38) - 1.0).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(0xB8) - (-1.0)).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(0x7E) - 448.0).abs() < 1e-5);
        assert!((fp8_e4m3fn_to_f32(0xFE) - (-448.0)).abs() < 1e-5);
        assert!(fp8_e4m3fn_to_f32(0x7F).is_nan() && fp8_e4m3fn_to_f32(0xFF).is_nan());
        let header = br#"{"w.weight":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]},"w.weight_scale_inv":{"dtype":"F32","shape":[1,1],"data_offsets":[4,8]}}"#;
        let manifest = parse_safetensors_header_bytes(header, 8).expect("F8_E4M3 audits cleanly");
        assert_eq!(manifest.get("w.weight").unwrap().dtype, SafetensorsDtype::F8_E4M3);
        let mut out = [0.0f32; 4];
        assert!(matches!(decode_tensor_bytes_to_f32(SafetensorsDtype::F8_E4M3, &[0x38, 0xB8, 0x40, 0x00], &mut out), Err(SafetensorsError::UnsupportedDtype { .. })));
    }
}
