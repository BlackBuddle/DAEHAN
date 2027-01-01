// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `M27` — `lm_head`-bypass `0-token` [`VlaLatentFrame`] wire contract, exact IEEE-754 `f32 <-> fp16`
//! conversions, pure `hidden -> h_lang_fp16` projection, and fail-closed stiffness/velocity clamps
//! (`#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates).

use core::fmt;

use crate::crypto::crc32c;

/// Latent subgoal vector width (`128` IEEE-754 `fp16` elements = `256 B`).
pub const VLA_LATENT_DIM: usize = 128;

/// Cacheline alignment required for lock-free Seqlock SHM transport (`64 B`).
pub const VLA_LATENT_FRAME_ALIGN: usize = 64;

/// Byte offset where `crc32c` is stored (covers bytes `0..288`).
pub const VLA_LATENT_CRC_OFFSET: usize = 288;

/// Total aligned byte size of [`VlaLatentFrame`] (`320 B` = `5 * 64 B`).
pub const VLA_LATENT_FRAME_SIZE: usize = 320;

/// Safe minimum robot control stiffness / velocity scale (fail-closed floor on `NaN`/underflow).
pub const VLA_CONTROL_SCALE_MIN: f32 = 0.1;

/// Safe maximum robot control stiffness / velocity scale.
pub const VLA_CONTROL_SCALE_MAX: f32 = 1.0;

/// Cacheline-aligned `0-token` Vision-Language-Action latent subgoal frame (`M27`).
///
/// Layout (`#[repr(C, align(64))]`, `320 B` total):
/// - `0..8`: `seq_version: u64` (odd = write in progress, non-zero even = committed)
/// - `8..16`: `monotonic_ns: u64`
/// - `16..24`: `task_hash: u64`
/// - `24..28`: `recommended_stiffness: f32` (clamped to `[0.1, 1.0]`, `NaN -> 0.1`)
/// - `28..32`: `recommended_vel_scale: f32` (clamped to `[0.1, 1.0]`, `NaN -> 0.1`)
/// - `32..288`: `h_lang_fp16: [u16; 128]`
/// - `288..292`: `crc32c: u32` (Castagnoli CRC32C over bytes `0..288`)
/// - `292..296`: `_pad: [u8; 4]` (+ `24 B` trailing struct alignment padding to `320 B`)
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VlaLatentFrame {
    pub seq_version: u64,
    pub monotonic_ns: u64,
    pub task_hash: u64,
    pub recommended_stiffness: f32,
    pub recommended_vel_scale: f32,
    pub h_lang_fp16: [u16; VLA_LATENT_DIM],
    pub crc32c: u32,
    pub _pad: [u8; 4],
}

const _: () = assert!(core::mem::align_of::<VlaLatentFrame>() == VLA_LATENT_FRAME_ALIGN);
const _: () = assert!(core::mem::size_of::<VlaLatentFrame>() == VLA_LATENT_FRAME_SIZE);
const _: () = assert!(core::mem::size_of::<VlaLatentFrame>() % VLA_LATENT_FRAME_ALIGN == 0);

/// Fail-closed validation errors returned by [`decode_frame_verified`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VlaLatentError {
    InvalidLength { got: usize, expected: usize },
    UncommittedOrTornSeq { seq_version: u64 },
    ChecksumMismatch { expected: u32, got: u32 },
    InvalidControlRange,
    NonFiniteLatent { index: usize, bits: u16 },
}

impl fmt::Display for VlaLatentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength { got, expected } => {
                write!(f, "VlaLatentFrame byte length {got} != expected {expected}")
            }
            Self::UncommittedOrTornSeq { seq_version } => {
                write!(
                    f,
                    "VlaLatentFrame seq_version={seq_version} is zero or odd (uncommitted/torn)"
                )
            }
            Self::ChecksumMismatch { expected, got } => {
                write!(
                    f,
                    "VlaLatentFrame CRC32C mismatch: expected 0x{expected:08x}, got 0x{got:08x}"
                )
            }
            Self::InvalidControlRange => {
                write!(
                    f,
                    "VlaLatentFrame control scalar outside finite [0.1, 1.0] safety envelope"
                )
            }
            Self::NonFiniteLatent { index, bits } => {
                write!(
                    f,
                    "VlaLatentFrame non-finite fp16 latent at index {index} (bits=0x{bits:04x})"
                )
            }
        }
    }
}

impl std::error::Error for VlaLatentError {}

/// Clamp stiffness / velocity scale strictly to `[0.1, 1.0]`, failing closed to `0.1` on
/// `NaN` or `±Inf`.
#[inline]
#[must_use]
pub fn clamp_vla_control_scalar(val: f32) -> f32 {
    if !val.is_finite() {
        return VLA_CONTROL_SCALE_MIN;
    }
    val.clamp(VLA_CONTROL_SCALE_MIN, VLA_CONTROL_SCALE_MAX)
}

/// Exact IEEE-754 binary32 (`f32`) to binary16 (`u16`) conversion with round-to-nearest-even.
#[must_use]
pub fn f32_to_fp16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7C00;
        }
        // Preserve quiet NaN bit + top payload bits, guaranteeing non-zero payload.
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to signed infinity.
        return sign | 0x7C00;
    }

    if unbiased < -14 {
        // Subnormal or underflow to signed zero.
        if unbiased < -25 {
            return sign;
        }
        // Implicit leading 1 for normal f32 inputs; f32 subnormals (exp == 0) underflow to 0.
        if exp == 0 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13; // in 14..=24
        let half_mant = full_mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    // Normal binary16 number.
    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let combined = h_exp | h_mant;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (combined & 1) != 0) {
        combined + 1
    } else {
        combined
    };
    sign | (rounded as u16)
}

/// Exact IEEE-754 binary16 (`u16`) to binary32 (`f32`) conversion.
#[must_use]
pub fn fp16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize binary16 subnormal into binary32 normal.
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1F {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let f_exp = (exp + (127 - 15)) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Pure, `0`-alloc projection from an arbitrary-length hidden state slice (`f32`) into a
/// unit-normalized `128`-dim `fp16` latent subgoal vector (`h_lang_fp16`).
///
/// Non-finite hidden elements are treated as `0.0` (fail-closed) so `h_lang_fp16` is always finite.
#[must_use]
pub fn project_hidden_to_h_lang(hidden: &[f32]) -> [u16; VLA_LATENT_DIM] {
    let mut accum = [0.0f64; VLA_LATENT_DIM];
    if hidden.is_empty() {
        return [0u16; VLA_LATENT_DIM];
    }

    // Deterministic Rademacher-signed block folding into 128 lanes (0 heap alloc, preserves norm).
    for (idx, &v) in hidden.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let lane = idx % VLA_LATENT_DIM;
        let fold = idx / VLA_LATENT_DIM;
        let sign = if ((fold.wrapping_mul(0x9E37_79B9) ^ lane) & 1) == 0 {
            1.0f64
        } else {
            -1.0f64
        };
        accum[lane] += sign * f64::from(v);
    }

    let mut norm_sq = 0.0f64;
    for &x in &accum {
        norm_sq += x * x;
    }
    let mut out = [0u16; VLA_LATENT_DIM];
    if !norm_sq.is_finite() || norm_sq <= 1e-24 {
        return out;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for (dst, &x) in out.iter_mut().zip(accum.iter()) {
        let scaled = (x * inv_norm) as f32;
        *dst = if scaled.is_finite() {
            f32_to_fp16(scaled)
        } else {
            0
        };
    }
    out
}

/// Decode a `128`-element `h_lang_fp16` vector to `f32` on the stack (`0` heap alloc).
#[must_use]
pub fn decode_h_lang_f32(h_lang_fp16: &[u16; VLA_LATENT_DIM]) -> [f32; VLA_LATENT_DIM] {
    let mut out = [0.0f32; VLA_LATENT_DIM];
    for (dst, &bits) in out.iter_mut().zip(h_lang_fp16.iter()) {
        *dst = fp16_to_f32(bits);
    }
    out
}

impl VlaLatentFrame {
    /// Construct a sanitized [`VlaLatentFrame`] with clamped stiffness/vel_scale and freshly
    /// computed Castagnoli `crc32c`.
    #[must_use]
    pub fn new(
        seq_version: u64,
        monotonic_ns: u64,
        task_hash: u64,
        recommended_stiffness: f32,
        recommended_vel_scale: f32,
        h_lang_fp16: [u16; VLA_LATENT_DIM],
    ) -> Self {
        let mut frame = Self {
            seq_version,
            monotonic_ns,
            task_hash,
            recommended_stiffness: clamp_vla_control_scalar(recommended_stiffness),
            recommended_vel_scale: clamp_vla_control_scalar(recommended_vel_scale),
            h_lang_fp16,
            crc32c: 0,
            _pad: [0u8; 4],
        };
        let mut wire = [0u8; VLA_LATENT_FRAME_SIZE];
        encode_frame_into(&frame, &mut wire);
        frame.crc32c = u32::from_le_bytes([
            wire[VLA_LATENT_CRC_OFFSET],
            wire[VLA_LATENT_CRC_OFFSET + 1],
            wire[VLA_LATENT_CRC_OFFSET + 2],
            wire[VLA_LATENT_CRC_OFFSET + 3],
        ]);
        frame
    }
}

/// Serialize `frame` into a caller-provided `320 B` stack buffer (`0 B` heap alloc),
/// clamping stiffness & velocity scales safely into `[0.1, 1.0]` (`NaN -> 0.1`), sanitizing
/// non-finite `fp16` lanes to `0.0`, and sealing with Castagnoli `CRC32C`.
pub fn encode_frame_into(frame: &VlaLatentFrame, out: &mut [u8; VLA_LATENT_FRAME_SIZE]) {
    out.fill(0);
    let stiffness = clamp_vla_control_scalar(frame.recommended_stiffness);
    let vel_scale = clamp_vla_control_scalar(frame.recommended_vel_scale);

    out[0..8].copy_from_slice(&frame.seq_version.to_le_bytes());
    out[8..16].copy_from_slice(&frame.monotonic_ns.to_le_bytes());
    out[16..24].copy_from_slice(&frame.task_hash.to_le_bytes());
    out[24..28].copy_from_slice(&stiffness.to_le_bytes());
    out[28..32].copy_from_slice(&vel_scale.to_le_bytes());

    for (i, &bits) in frame.h_lang_fp16.iter().enumerate() {
        // Sanitize NaN/Inf fp16 lanes (exponent == 0x1F) fail-closed to +0.0.
        let safe_bits = if ((bits >> 10) & 0x1F) == 0x1F {
            0u16
        } else {
            bits
        };
        let off = 32 + i * 2;
        out[off..off + 2].copy_from_slice(&safe_bits.to_le_bytes());
    }

    let crc = crc32c(&out[0..VLA_LATENT_CRC_OFFSET]);
    out[VLA_LATENT_CRC_OFFSET..VLA_LATENT_CRC_OFFSET + 4].copy_from_slice(&crc.to_le_bytes());
}

/// Serialize `frame` into a `320 B` `CRC32C`-sealed wire array (`0 B` heap alloc).
#[must_use]
pub fn encode_frame(frame: &VlaLatentFrame) -> [u8; VLA_LATENT_FRAME_SIZE] {
    let mut out = [0u8; VLA_LATENT_FRAME_SIZE];
    encode_frame_into(frame, &mut out);
    out
}

/// Verify length, non-zero even `seq_version`, Castagnoli `CRC32C`, finite `[0.1, 1.0]` control
/// scalars, and finite `fp16` latents fail-closed before returning the decoded [`VlaLatentFrame`].
pub fn decode_frame_verified(bytes: &[u8]) -> Result<VlaLatentFrame, VlaLatentError> {
    if bytes.len() != VLA_LATENT_FRAME_SIZE {
        return Err(VlaLatentError::InvalidLength {
            got: bytes.len(),
            expected: VLA_LATENT_FRAME_SIZE,
        });
    }
    let seq_version = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    if seq_version == 0 || (seq_version & 1) != 0 {
        return Err(VlaLatentError::UncommittedOrTornSeq { seq_version });
    }
    let stored_crc = u32::from_le_bytes([
        bytes[VLA_LATENT_CRC_OFFSET],
        bytes[VLA_LATENT_CRC_OFFSET + 1],
        bytes[VLA_LATENT_CRC_OFFSET + 2],
        bytes[VLA_LATENT_CRC_OFFSET + 3],
    ]);
    let computed_crc = crc32c(&bytes[0..VLA_LATENT_CRC_OFFSET]);
    if stored_crc != computed_crc {
        return Err(VlaLatentError::ChecksumMismatch {
            expected: computed_crc,
            got: stored_crc,
        });
    }

    let monotonic_ns = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let task_hash = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    let recommended_stiffness =
        f32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let recommended_vel_scale =
        f32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);

    let stiffness_ok = recommended_stiffness.is_finite()
        && (VLA_CONTROL_SCALE_MIN..=VLA_CONTROL_SCALE_MAX).contains(&recommended_stiffness);
    let vel_ok = recommended_vel_scale.is_finite()
        && (VLA_CONTROL_SCALE_MIN..=VLA_CONTROL_SCALE_MAX).contains(&recommended_vel_scale);
    if !stiffness_ok || !vel_ok {
        return Err(VlaLatentError::InvalidControlRange);
    }

    let mut h_lang_fp16 = [0u16; VLA_LATENT_DIM];
    for (i, slot) in h_lang_fp16.iter_mut().enumerate() {
        let off = 32 + i * 2;
        let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        if ((bits >> 10) & 0x1F) == 0x1F {
            return Err(VlaLatentError::NonFiniteLatent { index: i, bits });
        }
        *slot = bits;
    }

    Ok(VlaLatentFrame {
        seq_version,
        monotonic_ns,
        task_hash,
        recommended_stiffness,
        recommended_vel_scale,
        h_lang_fp16,
        crc32c: stored_crc,
        _pad: [0u8; 4],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vla_frame_layout_alignment_and_roundtrip() {
        assert_eq!(core::mem::align_of::<VlaLatentFrame>(), 64);
        assert_eq!(core::mem::size_of::<VlaLatentFrame>(), 320);

        let hidden: Vec<f32> = (0..2048)
            .map(|i| ((i as f32) * 0.013).sin() * 0.75)
            .collect();
        let h_lang = project_hidden_to_h_lang(&hidden);
        let decoded_vec = decode_h_lang_f32(&h_lang);
        let norm: f32 = decoded_vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-2, "projected latent norm={norm}");

        let frame = VlaLatentFrame::new(2, 1_234_567_890, 0xCAFE_BABE_1234_5678, 0.72, 0.85, h_lang);
        let wire = encode_frame(&frame);
        let decoded = decode_frame_verified(&wire).expect("valid frame decodes");
        assert_eq!(decoded.seq_version, 2);
        assert_eq!(decoded.monotonic_ns, 1_234_567_890);
        assert_eq!(decoded.task_hash, 0xCAFE_BABE_1234_5678);
        assert!((decoded.recommended_stiffness - 0.72).abs() < 1e-6);
        assert!((decoded.recommended_vel_scale - 0.85).abs() < 1e-6);
        assert_eq!(decoded.h_lang_fp16, h_lang);
        assert_eq!(decoded.crc32c, frame.crc32c);
    }

    #[test]
    fn test_nan_and_out_of_range_control_clamps_fail_closed() {
        assert_eq!(clamp_vla_control_scalar(f32::NAN), 0.1);
        assert_eq!(clamp_vla_control_scalar(f32::INFINITY), 0.1);
        assert_eq!(clamp_vla_control_scalar(f32::NEG_INFINITY), 0.1);
        assert_eq!(clamp_vla_control_scalar(-5.0), 0.1);
        assert_eq!(clamp_vla_control_scalar(0.05), 0.1);
        assert_eq!(clamp_vla_control_scalar(2.5), 1.0);
        assert_eq!(clamp_vla_control_scalar(0.42), 0.42);

        let raw = VlaLatentFrame {
            seq_version: 4,
            monotonic_ns: 99,
            task_hash: 77,
            recommended_stiffness: f32::NAN,
            recommended_vel_scale: 9.9,
            h_lang_fp16: [f32_to_fp16(0.25); VLA_LATENT_DIM],
            crc32c: 0,
            _pad: [0; 4],
        };
        let wire = encode_frame(&raw);
        let decoded = decode_frame_verified(&wire).expect("clamped frame decodes");
        assert_eq!(decoded.recommended_stiffness, 0.1);
        assert_eq!(decoded.recommended_vel_scale, 1.0);

        // Tampered raw wire with NaN + recomputed CRC must still fail closed on decode.
        let mut tampered = wire;
        tampered[24..28].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_crc = crc32c(&tampered[0..VLA_LATENT_CRC_OFFSET]);
        tampered[VLA_LATENT_CRC_OFFSET..VLA_LATENT_CRC_OFFSET + 4]
            .copy_from_slice(&bad_crc.to_le_bytes());
        assert_eq!(
            decode_frame_verified(&tampered),
            Err(VlaLatentError::InvalidControlRange)
        );
    }

    #[test]
    fn test_crc_tamper_and_odd_seq_rejected_fail_closed() {
        let frame = VlaLatentFrame::new(6, 100, 200, 0.5, 0.5, [0u16; VLA_LATENT_DIM]);
        let mut wire = encode_frame(&frame);
        wire[64] ^= 0x01;
        assert!(matches!(
            decode_frame_verified(&wire),
            Err(VlaLatentError::ChecksumMismatch { .. })
        ));

        let odd = VlaLatentFrame::new(7, 100, 200, 0.5, 0.5, [0u16; VLA_LATENT_DIM]);
        let odd_wire = encode_frame(&odd);
        assert_eq!(
            decode_frame_verified(&odd_wire),
            Err(VlaLatentError::UncommittedOrTornSeq { seq_version: 7 })
        );
        assert_eq!(
            decode_frame_verified(&[0u8; 320]),
            Err(VlaLatentError::UncommittedOrTornSeq { seq_version: 0 })
        );
        assert_eq!(
            decode_frame_verified(&[0u8; 64]),
            Err(VlaLatentError::InvalidLength {
                got: 64,
                expected: 320
            })
        );
    }

    #[test]
    fn test_ieee754_fp16_exact_specials_subnormals_and_normals() {
        assert_eq!(f32_to_fp16(0.0), 0x0000);
        assert_eq!(f32_to_fp16(-0.0), 0x8000);
        assert_eq!(f32_to_fp16(1.0), 0x3C00);
        assert_eq!(f32_to_fp16(-2.0), 0xC000);
        assert_eq!(f32_to_fp16(65504.0), 0x7BFF);
        assert_eq!(f32_to_fp16(65536.0), 0x7C00); // overflow -> +Inf
        assert_eq!(f32_to_fp16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_fp16(f32::NEG_INFINITY), 0xFC00);
        assert!(fp16_to_f32(f32_to_fp16(f32::NAN)).is_nan());

        // Smallest positive subnormal: 2^-24
        let min_sub = f32_to_fp16(5.960_464_5e-8);
        assert_eq!(min_sub, 0x0001);
        assert!((fp16_to_f32(min_sub) - 5.960_464_5e-8).abs() < 1e-12);

        for bits in 0u16..=u16::MAX {
            if ((bits >> 10) & 0x1F) == 0x1F && (bits & 0x03FF) != 0 {
                continue; // NaN payload canonicalization
            }
            let f = fp16_to_f32(bits);
            let back = f32_to_fp16(f);
            assert_eq!(back, bits, "roundtrip failed for fp16 bits 0x{bits:04x} (f={f})");
        }
    }
}
