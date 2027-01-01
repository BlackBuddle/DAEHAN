// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Explicit `TensorLayoutTag` fail-fast validation (`M02`) and lossless-exponent `pack12`
//! (`2 x BF16 -> 3 B`, `M08`) pure bit helpers (`0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;

use crate::arch_spec::{IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS};

/// Explicit wire & memory tensor layout tag for fail-fast dispatch (`M02`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorLayoutTag {
    Bf16RowMajor = 1,
    F16RowMajor = 2,
    F32RowMajor = 3,
    I8RowScale = 4,
    Pack12Bf16Hi = 5,
    Rht128Fp8E4m3 = 6,
    PlanarK1Int4Gs64 = 7,
    Iq4Xs = 8,
    Q4K = 9,
    GsqRcoIq3Xxs = 10,
    GsqRcoIq2S = 11,
    GsqRcoIq3S = 12,
    Rht64HeadQ6 = 13,
    CompactExpertV2 = 14,
    Nf4G32 = 15,
    Q8_0 = 16,
    Q4_0 = 17,
    Q4_1 = 18,
    Q5_0 = 19,
    Q5_1 = 20,
    Q5K = 21,
    Q6K = 22,
}

impl TensorLayoutTag {
    /// Decode a wire `u8` tag into a [`TensorLayoutTag`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Bf16RowMajor),
            2 => Some(Self::F16RowMajor),
            3 => Some(Self::F32RowMajor),
            4 => Some(Self::I8RowScale),
            5 => Some(Self::Pack12Bf16Hi),
            6 => Some(Self::Rht128Fp8E4m3),
            7 => Some(Self::PlanarK1Int4Gs64),
            8 => Some(Self::Iq4Xs),
            9 => Some(Self::Q4K),
            10 => Some(Self::GsqRcoIq3Xxs),
            11 => Some(Self::GsqRcoIq2S),
            12 => Some(Self::GsqRcoIq3S),
            13 => Some(Self::Rht64HeadQ6),
            14 => Some(Self::CompactExpertV2),
            15 => Some(Self::Nf4G32),
            16 => Some(Self::Q8_0),
            17 => Some(Self::Q4_0),
            18 => Some(Self::Q4_1),
            19 => Some(Self::Q5_0),
            20 => Some(Self::Q5_1),
            21 => Some(Self::Q5K),
            22 => Some(Self::Q6K),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16RowMajor => "Bf16RowMajor",
            Self::F16RowMajor => "F16RowMajor",
            Self::F32RowMajor => "F32RowMajor",
            Self::I8RowScale => "I8RowScale",
            Self::Pack12Bf16Hi => "Pack12Bf16Hi",
            Self::Rht128Fp8E4m3 => "Rht128Fp8E4m3",
            Self::PlanarK1Int4Gs64 => "PlanarK1Int4Gs64",
            Self::Iq4Xs => "Iq4Xs",
            Self::Q4K => "Q4K",
            Self::GsqRcoIq3Xxs => "GsqRcoIq3Xxs",
            Self::GsqRcoIq2S => "GsqRcoIq2S",
            Self::GsqRcoIq3S => "GsqRcoIq3S",
            Self::Rht64HeadQ6 => "Rht64HeadQ6",
            Self::CompactExpertV2 => "CompactExpertV2",
            Self::Nf4G32 => "Nf4G32",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q5K => "Q5K",
            Self::Q6K => "Q6K",
        }
    }

    /// Fixed-stride `(block_elements, block_bytes)` payload geometry for `self`,
    /// or `None` for variable-length arena records ([`Self::CompactExpertV2`]).
    #[must_use]
    pub const fn block_geometry(self) -> Option<(usize, usize)> {
        match self {
            Self::Bf16RowMajor | Self::F16RowMajor => Some((1, 2)),
            Self::F32RowMajor => Some((1, 4)),
            Self::I8RowScale => Some((1, 1)),
            Self::Pack12Bf16Hi => Some((2, 3)),
            Self::Rht128Fp8E4m3 => Some((128, 128)),
            // 64 int4 weights (32 B planar split nibbles) + 2 B FP16 group scale = 34 B
            Self::PlanarK1Int4Gs64 => Some((64, 34)),
            Self::Iq4Xs => Some((Q4_SUPERBLOCK_WEIGHTS, IQ4_XS_SUPERBLOCK_BYTES)),
            Self::Q4K => Some((Q4_SUPERBLOCK_WEIGHTS, Q4_K_SUPERBLOCK_BYTES)),
            Self::GsqRcoIq3Xxs => Some((256, 98)),
            Self::GsqRcoIq2S => Some((256, 82)),
            Self::GsqRcoIq3S => Some((256, 110)),
            // 64 x 6-bit packed (48 B) + 2 B FP16 scale = 50 B
            Self::Rht64HeadQ6 => Some((64, 50)),
            // Variable-length dead-unit-pruned arena record (X07)
            Self::CompactExpertV2 => None,
            // 32 int4 NF4 weights (16 B) + 1 B per-group scale share -> 128 elems = 68 B
            Self::Nf4G32 => Some((32, 17)),
            // Standard GGML quantized block geometries (`Q8_0`, `Q4_0`/`Q4_1`, `Q5_0`/`Q5_1`, `Q5_K`/`Q6_K`)
            Self::Q8_0 => Some((32, 34)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
        }
    }
}

/// Fail-closed layout validation and bit-packing errors (`M02` / `M08`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutMismatchError {
    LayoutUnsupported {
        tensor: String,
        expected: TensorLayoutTag,
        actual: TensorLayoutTag,
    },
    UnknownLayoutTag {
        tensor: String,
        raw_tag: u8,
    },
    InvalidElementCount {
        tag: TensorLayoutTag,
        elem_count: usize,
        required_multiple: usize,
    },
    VariableLengthLayout {
        tag: TensorLayoutTag,
    },
    ArithmeticOverflow {
        tag: TensorLayoutTag,
        elem_count: usize,
    },
    InvalidPackedLength {
        expected_multiple: usize,
        actual_len: usize,
    },
    BufferLengthMismatch {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for LayoutMismatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LayoutUnsupported {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "LAYOUT_UNSUPPORTED for tensor '{tensor}': expected {}, got {}",
                expected.as_str(),
                actual.as_str()
            ),
            Self::UnknownLayoutTag { tensor, raw_tag } => write!(
                f,
                "LAYOUT_UNSUPPORTED for tensor '{tensor}': unknown raw TensorLayoutTag {raw_tag}"
            ),
            Self::InvalidElementCount {
                tag,
                elem_count,
                required_multiple,
            } => write!(
                f,
                "invalid element count {elem_count} for layout {} (must be non-zero multiple of {required_multiple})",
                tag.as_str()
            ),
            Self::VariableLengthLayout { tag } => write!(
                f,
                "LAYOUT_UNSUPPORTED: {} uses variable-length records without fixed element stride",
                tag.as_str()
            ),
            Self::ArithmeticOverflow { tag, elem_count } => write!(
                f,
                "byte-size overflow for layout {} with {elem_count} elements",
                tag.as_str()
            ),
            Self::InvalidPackedLength {
                expected_multiple,
                actual_len,
            } => write!(
                f,
                "packed buffer length {actual_len} must be a multiple of {expected_multiple}"
            ),
            Self::BufferLengthMismatch { expected, actual } => write!(
                f,
                "output buffer length mismatch: expected {expected} elements/bytes, got {actual}"
            ),
        }
    }
}

impl std::error::Error for LayoutMismatchError {}

/// Compute exact packed payload byte size for `elem_count` elements in layout `tag`.
///
/// Fails closed on `elem_count == 0`, unaligned block counts, variable-length layouts
/// (`CompactExpertV2`), or `usize` multiplication overflow.
pub fn bytes_for_elements(
    tag: TensorLayoutTag,
    elem_count: usize,
) -> Result<usize, LayoutMismatchError> {
    let Some((block_elems, block_bytes)) = tag.block_geometry() else {
        return Err(LayoutMismatchError::VariableLengthLayout { tag });
    };
    if elem_count == 0 || elem_count % block_elems != 0 {
        return Err(LayoutMismatchError::InvalidElementCount {
            tag,
            elem_count,
            required_multiple: block_elems,
        });
    }
    let blocks = elem_count / block_elems;
    blocks
        .checked_mul(block_bytes)
        .ok_or(LayoutMismatchError::ArithmeticOverflow { tag, elem_count })
}

/// Fail-closed check asserting that tensor `tensor_name` carries the exact `expected` layout.
pub fn validate_tensor_layout(
    expected: TensorLayoutTag,
    actual: TensorLayoutTag,
    tensor_name: &str,
) -> Result<(), LayoutMismatchError> {
    if expected != actual {
        return Err(LayoutMismatchError::LayoutUnsupported {
            tensor: tensor_name.to_owned(),
            expected,
            actual,
        });
    }
    Ok(())
}

/// Fail-closed check decoding a raw wire `u8` layout tag and validating it against `expected`.
pub fn validate_raw_tensor_layout(
    expected: TensorLayoutTag,
    actual_raw: u8,
    tensor_name: &str,
) -> Result<(), LayoutMismatchError> {
    let actual = TensorLayoutTag::from_u8(actual_raw).ok_or_else(|| {
        LayoutMismatchError::UnknownLayoutTag {
            tensor: tensor_name.to_owned(),
            raw_tag: actual_raw,
        }
    })?;
    validate_tensor_layout(expected, actual, tensor_name)
}

/// Round one `BF16` bit pattern (`1s + 8e + 7m`) to lossless-exponent `FP12` (`1s + 8e + 3m`).
///
/// Preserves the full 8-bit IEEE-754 exponent, exact sign, Inf/NaN classification, and saturates
/// the maximum finite magnitude instead of overflowing finite weights into Inf.
#[inline]
#[must_use]
pub const fn bf16_to_hi12(bf16: u16) -> u16 {
    let sign = bf16 & 0x8000;
    let abs_bf16 = bf16 & 0x7FFF;
    // Inf or NaN (exponent == 0xFF)
    if abs_bf16 >= 0x7F80 {
        let mut hi = bf16 >> 4;
        // Preserve NaN payload if the only non-zero mantissa bits were in the low 4 bits.
        if abs_bf16 > 0x7F80 && (hi & 0x0007) == 0 {
            hi |= 1;
        }
        return hi;
    }
    let abs_hi = abs_bf16 >> 4;
    let rem = abs_bf16 & 0x000F;
    let round_up = rem > 8 || (rem == 8 && (abs_hi & 1) == 1);
    let rounded_abs = if round_up {
        // Clamp max finite magnitude (0x7F7) so finite weights never overflow to Inf (0x7F8).
        if abs_hi >= 0x07F7 {
            0x07F7
        } else {
            abs_hi + 1
        }
    } else {
        abs_hi
    };
    (sign >> 4) | rounded_abs
}

/// Pack two `BF16` elements (`a`, `b`) into `3` bytes (`2 x 12 bits = 24 bits`).
#[inline]
#[must_use]
pub const fn pack12_pair(a_bf16: u16, b_bf16: u16) -> [u8; 3] {
    let h0 = bf16_to_hi12(a_bf16);
    let h1 = bf16_to_hi12(b_bf16);
    [
        (h0 & 0x00FF) as u8,
        (((h0 >> 8) & 0x000F) | ((h1 & 0x000F) << 4)) as u8,
        ((h1 >> 4) & 0x00FF) as u8,
    ]
}

/// Unpack `3` bytes back into two `BF16` elements (`low 4 mantissa bits zero-filled`).
#[inline]
#[must_use]
pub const fn unpack12_pair(packed: [u8; 3]) -> (u16, u16) {
    let h0 = (packed[0] as u16) | (((packed[1] & 0x0F) as u16) << 8);
    let h1 = ((packed[1] >> 4) as u16) | ((packed[2] as u16) << 4);
    (h0 << 4, h1 << 4)
}

/// Pack a `BF16` slice (`len % 2 == 0`) into lossless-exponent `pack12` bytes (`3 B / 2 elems`).
pub fn pack12(bf16_slice: &[u16]) -> Result<Vec<u8>, LayoutMismatchError> {
    if bf16_slice.len() % 2 != 0 {
        return Err(LayoutMismatchError::InvalidPackedLength {
            expected_multiple: 2,
            actual_len: bf16_slice.len(),
        });
    }
    let out_len = (bf16_slice.len() / 2)
        .checked_mul(3)
        .ok_or(LayoutMismatchError::ArithmeticOverflow {
            tag: TensorLayoutTag::Pack12Bf16Hi,
            elem_count: bf16_slice.len(),
        })?;
    let mut out = vec![0u8; out_len];
    pack12_into(bf16_slice, &mut out)?;
    Ok(out)
}

/// Zero-allocation variant of [`pack12`] writing into `out` (`out.len() == bf16_slice.len() / 2 * 3`).
pub fn pack12_into(bf16_slice: &[u16], out: &mut [u8]) -> Result<usize, LayoutMismatchError> {
    if bf16_slice.len() % 2 != 0 {
        return Err(LayoutMismatchError::InvalidPackedLength {
            expected_multiple: 2,
            actual_len: bf16_slice.len(),
        });
    }
    let expected = (bf16_slice.len() / 2)
        .checked_mul(3)
        .ok_or(LayoutMismatchError::ArithmeticOverflow {
            tag: TensorLayoutTag::Pack12Bf16Hi,
            elem_count: bf16_slice.len(),
        })?;
    if out.len() != expected {
        return Err(LayoutMismatchError::BufferLengthMismatch {
            expected,
            actual: out.len(),
        });
    }
    for (pair, dst) in bf16_slice.chunks_exact(2).zip(out.chunks_exact_mut(3)) {
        let p = pack12_pair(pair[0], pair[1]);
        dst.copy_from_slice(&p);
    }
    Ok(expected)
}

/// Unpack a `pack12` byte slice (`len % 3 == 0`) back into `BF16` elements (`2 elems / 3 B`).
pub fn unpack12(packed: &[u8]) -> Result<Vec<u16>, LayoutMismatchError> {
    if packed.len() % 3 != 0 {
        return Err(LayoutMismatchError::InvalidPackedLength {
            expected_multiple: 3,
            actual_len: packed.len(),
        });
    }
    let out_len = (packed.len() / 3)
        .checked_mul(2)
        .ok_or(LayoutMismatchError::ArithmeticOverflow {
            tag: TensorLayoutTag::Pack12Bf16Hi,
            elem_count: packed.len(),
        })?;
    let mut out = vec![0u16; out_len];
    unpack12_into(packed, &mut out)?;
    Ok(out)
}

/// Zero-allocation variant of [`unpack12`] writing into `out` (`out.len() == packed.len() / 3 * 2`).
pub fn unpack12_into(packed: &[u8], out: &mut [u16]) -> Result<usize, LayoutMismatchError> {
    if packed.len() % 3 != 0 {
        return Err(LayoutMismatchError::InvalidPackedLength {
            expected_multiple: 3,
            actual_len: packed.len(),
        });
    }
    let expected = (packed.len() / 3)
        .checked_mul(2)
        .ok_or(LayoutMismatchError::ArithmeticOverflow {
            tag: TensorLayoutTag::Pack12Bf16Hi,
            elem_count: packed.len(),
        })?;
    if out.len() != expected {
        return Err(LayoutMismatchError::BufferLengthMismatch {
            expected,
            actual: out.len(),
        });
    }
    for (src, dst) in packed.chunks_exact(3).zip(out.chunks_exact_mut(2)) {
        let (a, b) = unpack12_pair([src[0], src[1], src[2]]);
        dst[0] = a;
        dst[1] = b;
    }
    Ok(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_layout_tag_roundtrip_and_bytes_for_elements() {
        let all = [
            TensorLayoutTag::Bf16RowMajor,
            TensorLayoutTag::F16RowMajor,
            TensorLayoutTag::F32RowMajor,
            TensorLayoutTag::I8RowScale,
            TensorLayoutTag::Pack12Bf16Hi,
            TensorLayoutTag::Rht128Fp8E4m3,
            TensorLayoutTag::PlanarK1Int4Gs64,
            TensorLayoutTag::Iq4Xs,
            TensorLayoutTag::Q4K,
            TensorLayoutTag::GsqRcoIq3Xxs,
            TensorLayoutTag::GsqRcoIq2S,
            TensorLayoutTag::GsqRcoIq3S,
            TensorLayoutTag::Rht64HeadQ6,
            TensorLayoutTag::CompactExpertV2,
            TensorLayoutTag::Nf4G32,
            TensorLayoutTag::Q8_0,
            TensorLayoutTag::Q4_0,
            TensorLayoutTag::Q4_1,
            TensorLayoutTag::Q5_0,
            TensorLayoutTag::Q5_1,
            TensorLayoutTag::Q5K,
            TensorLayoutTag::Q6K,
        ];
        for tag in all {
            assert_eq!(TensorLayoutTag::from_u8(tag.as_u8()), Some(tag));
            assert!(!tag.as_str().is_empty());
        }
        assert_eq!(TensorLayoutTag::from_u8(0), None);
        assert_eq!(TensorLayoutTag::from_u8(255), None);

        assert_eq!(bytes_for_elements(TensorLayoutTag::Bf16RowMajor, 16), Ok(32));
        assert_eq!(bytes_for_elements(TensorLayoutTag::F32RowMajor, 16), Ok(64));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Pack12Bf16Hi, 16), Ok(24));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Rht128Fp8E4m3, 256), Ok(256));
        assert_eq!(bytes_for_elements(TensorLayoutTag::PlanarK1Int4Gs64, 128), Ok(68));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Iq4Xs, 256), Ok(136));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q4K, 256), Ok(144));
        assert_eq!(bytes_for_elements(TensorLayoutTag::GsqRcoIq3Xxs, 256), Ok(98));
        assert_eq!(bytes_for_elements(TensorLayoutTag::GsqRcoIq2S, 256), Ok(82));
        assert_eq!(bytes_for_elements(TensorLayoutTag::GsqRcoIq3S, 256), Ok(110));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Rht64HeadQ6, 64), Ok(50));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Nf4G32, 128), Ok(68));
        assert_eq!(TensorLayoutTag::Q8_0.as_u8(), 16);
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q8_0, 64), Ok(68));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q4_0, 32), Ok(18));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q4_1, 32), Ok(20));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q5_0, 32), Ok(22));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q5_1, 32), Ok(24));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q5K, 256), Ok(176));
        assert_eq!(bytes_for_elements(TensorLayoutTag::Q6K, 256), Ok(210));

        // Zero elements, misaligned elements, and variable-length fail closed
        assert!(matches!(
            bytes_for_elements(TensorLayoutTag::Bf16RowMajor, 0),
            Err(LayoutMismatchError::InvalidElementCount { .. })
        ));
        assert!(matches!(
            bytes_for_elements(TensorLayoutTag::Pack12Bf16Hi, 3),
            Err(LayoutMismatchError::InvalidElementCount {
                required_multiple: 2,
                ..
            })
        ));
        assert!(matches!(
            bytes_for_elements(TensorLayoutTag::Iq4Xs, 128),
            Err(LayoutMismatchError::InvalidElementCount {
                required_multiple: 256,
                ..
            })
        ));
        assert!(matches!(
            bytes_for_elements(TensorLayoutTag::CompactExpertV2, 256),
            Err(LayoutMismatchError::VariableLengthLayout { .. })
        ));
    }

    #[test]
    fn test_validate_tensor_layout_fail_fast() {
        validate_tensor_layout(
            TensorLayoutTag::Iq4Xs,
            TensorLayoutTag::Iq4Xs,
            "blk.0.ffn_gate",
        )
        .expect("matching layout");

        let err = validate_tensor_layout(
            TensorLayoutTag::Iq4Xs,
            TensorLayoutTag::Q4K,
            "blk.0.ffn_gate",
        )
        .expect_err("mismatched layout must fail closed");
        assert!(matches!(
            err,
            LayoutMismatchError::LayoutUnsupported {
                expected: TensorLayoutTag::Iq4Xs,
                actual: TensorLayoutTag::Q4K,
                ..
            }
        ));
        assert!(err.to_string().contains("LAYOUT_UNSUPPORTED"));

        let raw_err = validate_raw_tensor_layout(TensorLayoutTag::Bf16RowMajor, 0xFE, "corrupt")
            .expect_err("corrupt raw tag must fail closed");
        assert!(matches!(
            raw_err,
            LayoutMismatchError::UnknownLayoutTag { raw_tag: 0xFE, .. }
        ));
        assert!(raw_err.to_string().contains("LAYOUT_UNSUPPORTED"));
    }

    #[test]
    fn test_pack12_unpack12_roundtrip_and_exponent_preservation() {
        // Exact 12-bit multiples (low nibble == 0) must round-trip bit-for-bit.
        let exact: Vec<u16> = vec![
            0x0000, 0x8000, // +0.0, -0.0
            0x3F80, 0xBF80, // +1.0, -1.0
            0x4000, 0xC2C0, // +2.0, -96.0
            0x7F70, 0xFF70, // max finite hi12 positive & negative
            0x7F80, 0xFF80, // +Inf, -Inf
            0x0080, 0x7FC0, // smallest normal, quiet NaN
        ];
        let packed = pack12(&exact).expect("pack exact");
        assert_eq!(packed.len(), exact.len() / 2 * 3);
        let unpacked = unpack12(&packed).expect("unpack exact");
        assert_eq!(unpacked, exact);

        // Non-zero low mantissa nibbles: exponent preserved and max-finite saturated safely.
        let noisy = [0x3F87u16, 0x7F7Fu16, 0x7F81u16, 0xBF88u16];
        let p2 = pack12(&noisy).expect("pack noisy");
        let u2 = unpack12(&p2).expect("unpack noisy");
        // 0x3F87 -> rem=7 <= 8 -> 0x3F80 (same exponent 0x7F)
        assert_eq!(u2[0], 0x3F80);
        // 0x7F7F -> finite max saturates to 0x7F70 (NOT +Inf 0x7F80!)
        assert_eq!(u2[1], 0x7F70);
        // 0x7F81 -> signaling NaN stays NaN (not collapsed to Inf!)
        assert!((u2[2] & 0x7FFF) > 0x7F80);
        // 0xBF88 -> tie-to-even (hi=0xBF8 is even) -> 0xBF80
        assert_eq!(u2[3], 0xBF80);

        // Empty slice succeeds; odd BF16 count or non-multiple-of-3 bytes fail closed.
        assert_eq!(pack12(&[]), Ok(Vec::new()));
        assert_eq!(unpack12(&[]), Ok(Vec::new()));
        assert!(matches!(
            pack12(&[0x3F80]),
            Err(LayoutMismatchError::InvalidPackedLength {
                expected_multiple: 2,
                actual_len: 1,
            })
        ));
        assert!(matches!(
            unpack12(&[1, 2]),
            Err(LayoutMismatchError::InvalidPackedLength {
                expected_multiple: 3,
                actual_len: 2,
            })
        ));
    }
}
