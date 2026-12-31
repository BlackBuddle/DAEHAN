// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Safe (`0` raw-pointer blocks) deterministic `IQ4_XS` (`4.25 bpw`, `136 B / 256 w`) and `Q4_K`
//! (`4.50 bpw`, `144 B / 256 w`) block quantize/dequantize, bit-exact `Q24.40` (`i64`) integer
//! dot-product reference, runtime CPU ISA dispatcher (`AVX-512` -> `AVX2` -> `Scalar`), and
//! zero-allocation `ColdExpertQ4FfnHeader` (`Q4FF`) evaluators.
//!
//! # Bit-Exact Cross-Tier Integer Contract (`Scalar == AVX2 == AVX-512 == GPU PTX dp4a`)
//! All tiers compute the exact same integer per-superblock dot sums:
//! - `IQ4_XS`:
//!   `weighted_dot_i32 = sum_{ib=0..8} ((ls[ib] as i32) - 32) * sum_{k=0..32} IQ4_XS_LUT[nib(ib,k)] * x_i8[ib*32+k]`
//!   (max magnitude `133,169,152 < 2^28`, zero `i32` overflow).
//! - `Q4_K`:
//!   `pos_dot_i32 = sum_{ib=0..8} sc[ib] * sum_{k=0..32} q4_u8(ib,k) * x_i8[ib*32+k]`
//!   `min_dot_i32 = sum_{ib=0..8} m[ib]  * sum_{k=0..32} x_i8[ib*32+k]`
//!   (max magnitudes `30,965,760` and `2,064,384`, zero `i32` overflow).
//!
//! Each superblock's integer dot is converted to `Q24.40` (`i64`, 40 fractional bits, clamped to
//! `±Q24_40_TERM_MAX_I64 = ±2^59`) via exact integer IEEE-754 `f16`/`f32` mantissa-exponent
//! decomposition (`i128` product + deterministic round-to-nearest-even right-shift), then summed
//! in exact `i64` (`0` floating-point rounding or FTZ/subnormal drift across x86 and NVIDIA PTX).

mod dispatcher;
mod ffn_eval;
pub mod fused_gate_up;
mod iq4xs;
mod q4k;
#[cfg(test)]
mod tests;

pub use dispatcher::Q4SimdDispatcher;
pub use ffn_eval::{
    decode_cold_expert_q4_header, eval_cold_expert_q4_ffn_slice,
    eval_cold_expert_q4_ffn_slice_multi_token, eval_cold_expert_q4_ffn_slice_q8_sb_multi_token,
    eval_cold_q4_rows_range, eval_cold_q4_rows_range_multi_token, eval_cold_q4_rows_range_q8_sb,
    eval_cold_q4_rows_range_q8_sb_multi_token, is_cold_expert_q4_ffn_slice,
    pack_cold_expert_q4_ffn, pack_cold_expert_q4_ffn_prequantized,
};
pub use fused_gate_up::{
    eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token,
    eval_fused_gate_up_swiglu_q8_sb_multi_token, eval_fused_gate_up_swiglu_q8_sb_shared_scales,
    FusedGateUpWeights, FusedTokenBatch, FUSED_ROW_TILE, MAX_FUSED_BATCH_TOKENS,
};
pub use iq4xs::{
    decode_iq4_xs_subscales, iq4_xs_block_weighted_dot_scalar, iq4_xs_dequantize_block_256,
    iq4_xs_quantize_block_256, iq4_xs_quantize_matrix, iq4_xs_row_dot_q24_40_scalar,
};
pub use q4k::{
    decode_q4_k_scales_mins, q4_k_block_weighted_dots_scalar, q4_k_dequantize_block_256,
    q4_k_quantize_block_256, q4_k_quantize_matrix, q4_k_row_dot_q24_40_scalar,
};

use daehan_contract::{
    WeightQuantKind, IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::{f16_le_to_f32, f64_to_f16_clamped_bits, Q24_40_FRAC_BITS, Q24_40_TERM_MAX_I64};

/// IEEE-754 binary16 encoding of `1.0` (`0x3C00`).
pub const F16_ONE_BITS: u16 = 0x3C00;

/// Deterministic `Q8_1`-style quantized 256-element activation super-block for integer `dp4a`
/// dot products against `IQ4_XS` and `Q4_K` weight super-blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8SuperBlock256 {
    pub d_f16_bits: u16,
    pub qs: [i8; Q4_SUPERBLOCK_WEIGHTS],
    pub sub_sums: [i32; 8],
}

impl Default for Q8SuperBlock256 {
    #[inline]
    fn default() -> Self {
        Self {
            d_f16_bits: 0,
            qs: [0i8; Q4_SUPERBLOCK_WEIGHTS],
            sub_sums: [0i32; 8],
        }
    }
}

/// Zero-allocation quantization of a contiguous `f32` vector (`len > 0 && len % 256 == 0`) into
/// pre-allocated [`Q8SuperBlock256`] blocks matching GPU `QUANTIZE_Q8_1_F32_PTX` bit-for-bit.
pub fn quantize_f32_slice_to_q8_sb_into(
    src: &[f32],
    dst: &mut [Q8SuperBlock256],
) -> Result<usize, String> {
    if src.is_empty() || src.len() % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return Err(format!(
            "quantize_f32_slice_to_q8_sb_into length ({}) must be > 0 and divisible by {Q4_SUPERBLOCK_WEIGHTS}",
            src.len()
        ));
    }
    let blocks = src.len() / Q4_SUPERBLOCK_WEIGHTS;
    if dst.len() < blocks {
        return Err(format!(
            "quantize_f32_slice_to_q8_sb_into dst len {} < required {blocks}",
            dst.len()
        ));
    }
    for b in 0..blocks {
        let chunk: &[f32; Q4_SUPERBLOCK_WEIGHTS] = src
            [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS]
            .try_into()
            .unwrap();
        dst[b] = Q8SuperBlock256::quantize_from_f32(chunk);
    }
    Ok(blocks)
}

impl Q8SuperBlock256 {
    /// Quantize `256` `f32` activations into a deterministic `Q8SuperBlock256` with `f16` scale
    /// and precomputed 32-element signed sub-block sums.
    #[must_use]
    pub fn quantize_from_f32(src: &[f32; Q4_SUPERBLOCK_WEIGHTS]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in src {
            if v.is_finite() {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        if max_abs == 0.0 {
            return Self {
                d_f16_bits: 0,
                qs: [0i8; Q4_SUPERBLOCK_WEIGHTS],
                sub_sums: [0i32; 8],
            };
        }
        let d_bits = f64_to_f16_clamped_bits(f64::from(max_abs / 127.0f32));
        let d = f16_le_to_f32(d_bits.to_le_bytes());
        if d == 0.0 || !d.is_finite() {
            return Self {
                d_f16_bits: 0,
                qs: [0i8; Q4_SUPERBLOCK_WEIGHTS],
                sub_sums: [0i32; 8],
            };
        }
        let inv_d = 1.0f32 / d;
        let mut qs = [0i8; Q4_SUPERBLOCK_WEIGHTS];
        let mut sub_sums = [0i32; 8];
        for ib in 0..8 {
            let mut s = 0i32;
            for k in 0..32 {
                let idx = ib * 32 + k;
                let v = if src[idx].is_finite() { src[idx] } else { 0.0 };
                let q = (v * inv_d).clamp(-127.0, 127.0).round_ties_even() as i8;
                qs[idx] = q;
                s += i32::from(q);
            }
            sub_sums[ib] = s;
        }
        Self {
            d_f16_bits: d_bits,
            qs,
            sub_sums,
        }
    }
}

/// Exact integer IEEE-754 binary16 decomposition `(signed_mantissa, binary_exp)` such that
/// `value == signed_mantissa * 2^binary_exp`, returning `None` for `NaN`/`Inf`.
#[inline]
#[must_use]
pub const fn decode_f16_mant_exp(bits: u16) -> Option<(i64, i32)> {
    let sign = (bits >> 15) != 0;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as i64;
    if exp == 31 {
        return None;
    }
    let (mant, shift) = if exp == 0 {
        if frac == 0 {
            return Some((0, 0));
        }
        (frac, -24)
    } else {
        ((1i64 << 10) | frac, exp - 25)
    };
    Some((if sign { -mant } else { mant }, shift))
}

/// Exact integer IEEE-754 binary32 decomposition `(signed_mantissa, binary_exp)` such that
/// `value == signed_mantissa * 2^binary_exp`, returning `None` for `NaN`/`Inf`.
#[inline]
#[must_use]
pub fn decode_f32_mant_exp(val: f32) -> Option<(i64, i32)> {
    let bits = val.to_bits();
    let sign = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = (bits & 0x007F_FFFF) as i64;
    if exp == 255 {
        return None;
    }
    let (mant, shift) = if exp == 0 {
        if frac == 0 {
            return Some((0, 0));
        }
        (frac, -149)
    } else {
        ((1i64 << 23) | frac, exp - 150)
    };
    Some((if sign { -mant } else { mant }, shift))
}

/// Pure-integer conversion of `mant * 2^shift_to_q24_40` into clamped `Q24.40` (`i64`,
/// `±Q24_40_TERM_MAX_I64`) using deterministic round-to-nearest-even (`0` FPU instructions).
#[inline]
#[must_use]
pub const fn scale_i128_to_q24_40_clamped(mant: i128, shift_to_q24_40: i32) -> i64 {
    if mant == 0 {
        return 0;
    }
    let neg = mant < 0;
    let abs_m: u128 = mant.unsigned_abs();
    let limit: u128 = Q24_40_TERM_MAX_I64 as u128;

    let mag: u128 = if shift_to_q24_40 >= 0 {
        let lshift = shift_to_q24_40 as u32;
        if lshift >= 64 {
            limit
        } else {
            match abs_m.checked_shl(lshift) {
                Some(v) if v <= limit => v,
                _ => limit,
            }
        }
    } else {
        let rshift = shift_to_q24_40.unsigned_abs();
        if rshift >= 128 {
            0
        } else {
            let q = abs_m >> rshift;
            let mask = (1u128 << rshift) - 1;
            let rem = abs_m & mask;
            let half = 1u128 << (rshift - 1);
            let rounded = if rem > half || (rem == half && (q & 1) == 1) {
                q + 1
            } else {
                q
            };
            if rounded > limit {
                limit
            } else {
                rounded
            }
        }
    };

    let signed_mag = mag as i64;
    if neg {
        -signed_mag
    } else {
        signed_mag
    }
}

/// Convert one super-block's integer weighted dot `int_dot` scaled by `d_w_f16 * row_scale_f16 * act_scale`
/// directly into clamped `Q24.40` (`i64`) with `0` floating-point rounding.
///
/// Exact integer formula shared identically by Scalar, AVX2, AVX-512, and GPU PTX `dp4a`:
/// `P = (int_dot as i128) * d_w_mant * row_scale_mant * act_mant` (`|P| < 2^74 << 2^127`),
/// `net_shift = d_w_exp + row_scale_exp + act_exp + 40`.
#[inline]
#[must_use]
pub fn q24_40_term_from_int_dot(
    int_dot: i64,
    d_w_f16: u16,
    row_scale_f16: u16,
    act_scale: f32,
) -> i64 {
    if int_dot == 0 {
        return 0;
    }
    let (Some((dw_m, dw_e)), Some((rs_m, rs_e)), Some((ax_m, ax_e))) = (
        decode_f16_mant_exp(d_w_f16),
        decode_f16_mant_exp(row_scale_f16),
        decode_f32_mant_exp(act_scale),
    ) else {
        return 0;
    };
    if dw_m == 0 || rs_m == 0 || ax_m == 0 {
        return 0;
    }
    let prod = i128::from(int_dot) * i128::from(dw_m) * i128::from(rs_m) * i128::from(ax_m);
    let shift = dw_e + rs_e + ax_e + (Q24_40_FRAC_BITS as i32);
    scale_i128_to_q24_40_clamped(prod, shift)
}

/// Pure-integer `Q24.40` term helper for `Q8SuperBlock256` (`f16` weight scale × `f16` activation scale).
#[inline]
#[must_use]
pub const fn q24_40_term_from_f16_pair(int_dot: i64, d_w_f16: u16, d_x_f16: u16) -> i64 {
    if int_dot == 0 {
        return 0;
    }
    let (Some((dw_m, dw_e)), Some((dx_m, dx_e))) =
        (decode_f16_mant_exp(d_w_f16), decode_f16_mant_exp(d_x_f16))
    else {
        return 0;
    };
    if dw_m == 0 || dx_m == 0 {
        return 0;
    }
    let prod = (int_dot as i128) * (dw_m as i128) * (dx_m as i128);
    let shift = dw_e + dx_e + (Q24_40_FRAC_BITS as i32);
    scale_i128_to_q24_40_clamped(prod, shift)
}

/// Fast pure-`i64` exact `Q24.40` term helper from pre-decoded `f16` `(mant, exp)` pairs.
///
/// Since `|int_dot| <= 2^31` and `|dw_m|, |dx_m| <= 2047 < 2^11`, the signed product satisfies
/// `|prod| < 2^53 << i64::MAX`, giving `0`-LSB identical output to [`q24_40_term_from_f16_pair`]
/// with zero `i128` arithmetic.
#[inline]
#[must_use]
pub const fn q24_40_term_from_decoded_f16_i64(
    int_dot: i32,
    dw_m: i64,
    dw_e: i32,
    dx_m: i64,
    dx_e: i32,
) -> i64 {
    if int_dot == 0 || dw_m == 0 || dx_m == 0 {
        return 0;
    }
    let prod = (int_dot as i64) * dw_m * dx_m;
    let shift = dw_e + dx_e + (Q24_40_FRAC_BITS as i32);
    let neg = prod < 0;
    let abs_m = prod.unsigned_abs();
    let limit = Q24_40_TERM_MAX_I64 as u64;

    let mag = if shift >= 0 {
        let lshift = shift as u32;
        if lshift >= 64 || abs_m > (limit >> lshift) {
            limit
        } else {
            abs_m << lshift
        }
    } else {
        let rshift = shift.unsigned_abs();
        if rshift >= 64 {
            0
        } else {
            let q = abs_m >> rshift;
            let mask = (1u64 << rshift) - 1;
            let rem = abs_m & mask;
            let half = 1u64 << (rshift - 1);
            let rounded = if rem > half || (rem == half && (q & 1) == 1) {
                q + 1
            } else {
                q
            };
            if rounded > limit {
                limit
            } else {
                rounded
            }
        }
    };

    let signed_mag = mag as i64;
    if neg {
        -signed_mag
    } else {
        signed_mag
    }
}

/// Super-block byte width (`136` for `IQ4_XS`, `144` for `Q4_K`).
#[inline]
#[must_use]
pub const fn q4_superblock_bytes(quant: WeightQuantKind) -> Option<usize> {
    match quant {
        WeightQuantKind::Iq4Xs => Some(IQ4_XS_SUPERBLOCK_BYTES),
        WeightQuantKind::Q4K => Some(Q4_K_SUPERBLOCK_BYTES),
        _ => None,
    }
}

/// Checked packed row byte length for a `Q4` (`IQ4_XS` or `Q4_K`) matrix (`cols % 256 == 0`).
#[inline]
#[must_use]
pub const fn q4_packed_row_bytes(cols: usize, quant: WeightQuantKind) -> Option<usize> {
    if cols == 0 || cols % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return None;
    }
    let Some(sb) = q4_superblock_bytes(quant) else {
        return None;
    };
    (cols / Q4_SUPERBLOCK_WEIGHTS).checked_mul(sb)
}

/// Quantize `rows × cols` row-major `f32` weights (`cols % 256 == 0`) directly into `out` (`0` extra
/// heap allocation beyond caller's slice).
pub fn q4_quantize_rows_into(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    quant: WeightQuantKind,
    out: &mut [u8],
) -> Result<(), String> {
    let sb = q4_superblock_bytes(quant)
        .ok_or_else(|| format!("unsupported Q4 quant kind {quant:?} (expected Iq4Xs or Q4K)"))?;
    if cols == 0 || cols % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return Err(format!(
            "Q4 quantization requires cols ({cols}) > 0 and divisible by {Q4_SUPERBLOCK_WEIGHTS}"
        ));
    }
    let expected_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| "Q4 matrix element count overflow".to_owned())?;
    if weights_f32.len() < expected_elems {
        return Err(format!(
            "Q4 source weights len {} < {}x{}",
            weights_f32.len(),
            rows,
            cols
        ));
    }
    let blocks_per_row = cols / Q4_SUPERBLOCK_WEIGHTS;
    let row_bytes = blocks_per_row
        .checked_mul(sb)
        .ok_or_else(|| "Q4 row byte count overflow".to_owned())?;
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "Q4 matrix byte count overflow".to_owned())?;
    if out.len() < total_bytes {
        return Err(format!(
            "Q4 destination buffer len {} < required {total_bytes}",
            out.len()
        ));
    }

    for r in 0..rows {
        let src_row = &weights_f32[r * cols..(r + 1) * cols];
        let dst_row = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks_per_row {
            let src_blk: &[f32; Q4_SUPERBLOCK_WEIGHTS] = src_row
                [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS]
                .try_into()
                .unwrap();
            match quant {
                WeightQuantKind::Iq4Xs => {
                    let dst_blk: &mut [u8; IQ4_XS_SUPERBLOCK_BYTES] = (&mut dst_row
                        [b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES])
                        .try_into()
                        .unwrap();
                    iq4_xs_quantize_block_256(src_blk, dst_blk);
                }
                WeightQuantKind::Q4K => {
                    let dst_blk: &mut [u8; Q4_K_SUPERBLOCK_BYTES] = (&mut dst_row
                        [b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES])
                        .try_into()
                        .unwrap();
                    q4_k_quantize_block_256(src_blk, dst_blk);
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(())
}
