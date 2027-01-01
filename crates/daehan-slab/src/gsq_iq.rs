// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust `ISTA-DASLab GSQ-RCO` ultra-low-bit decoders & dot-product evaluators (`M09-cpu`)
//! for `IQ3_XXS` (`98 B / 256 w`), `IQ3_S` (`110 B / 256 w`), and `IQ2_S` (`82 B / 256 w`)
//! matching [`TensorLayoutTag::GsqRcoIq3Xxs`], [`TensorLayoutTag::GsqRcoIq3S`], and
//! [`TensorLayoutTag::GsqRcoIq2S`] (`100%` safe Rust, `0` external crates).

use daehan_contract::{TensorLayoutTag, Q4_SUPERBLOCK_WEIGHTS};
use daehan_core::{f16_le_to_f32, f64_to_f16_clamped_bits, q24_40_to_f32};

use crate::simd_q4::{decode_f16_mant_exp, scale_i128_to_q24_40_clamped, Q8SuperBlock256};

/// Super-block element count shared across `IQ3_XXS`, `IQ3_S`, and `IQ2_S`.
pub const GSQ_SUPERBLOCK_WEIGHTS: usize = Q4_SUPERBLOCK_WEIGHTS;
/// Byte width of one `IQ3_XXS` super-block (`2 B d + 64 B qs + 32 B scales_and_signs = 98 B`).
pub const IQ3_XXS_SUPERBLOCK_BYTES: usize = 98;
/// Byte width of one `IQ3_S` super-block (`2 B d + 64 B qs + 8 B qh + 32 B signs + 4 B scales = 110 B`).
pub const IQ3_S_SUPERBLOCK_BYTES: usize = 110;
/// Byte width of one `IQ2_S` super-block (`2 B d + 64 B qs_and_signs + 8 B qh + 8 B scales = 82 B`).
pub const IQ2_S_SUPERBLOCK_BYTES: usize = 82;

const IQ3_INNER_GRID_4: [u8; 4] = [1, 3, 5, 7];
const IQ3_OUTER_GRID_4: [u8; 4] = [1, 5, 9, 13];
const IQ2_S_BANDS: [[u8; 2]; 4] = [[0, 2], [1, 3], [1, 5], [3, 7]];

/// Supported `GSQ-RCO` super-block formats mapped 1:1 to [`TensorLayoutTag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GsqIqFormat {
    Iq3Xxs,
    Iq3S,
    Iq2S,
}

impl GsqIqFormat {
    #[inline]
    #[must_use]
    pub const fn from_layout_tag(tag: TensorLayoutTag) -> Option<Self> {
        match tag {
            TensorLayoutTag::GsqRcoIq3Xxs => Some(Self::Iq3Xxs),
            TensorLayoutTag::GsqRcoIq3S => Some(Self::Iq3S),
            TensorLayoutTag::GsqRcoIq2S => Some(Self::Iq2S),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn layout_tag(self) -> TensorLayoutTag {
        match self {
            Self::Iq3Xxs => TensorLayoutTag::GsqRcoIq3Xxs,
            Self::Iq3S => TensorLayoutTag::GsqRcoIq3S,
            Self::Iq2S => TensorLayoutTag::GsqRcoIq2S,
        }
    }

    #[inline]
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Iq3Xxs => IQ3_XXS_SUPERBLOCK_BYTES,
            Self::Iq3S => IQ3_S_SUPERBLOCK_BYTES,
            Self::Iq2S => IQ2_S_SUPERBLOCK_BYTES,
        }
    }
}

/// Expand a 7-bit `IQ3_XXS` sign code into 8 sign bits with even parity (`ggml` `ksigns_iq2xs`).
#[inline]
#[must_use]
pub const fn ksigns_from_7bit(s7: u8) -> u8 {
    let low7 = s7 & 0x7F;
    low7 | (((low7.count_ones() & 1) as u8) << 7)
}

/// Decode one 4-weight `IQ3_XXS` grid entry (`idx in 0..256`) into positive integer magnitudes.
#[inline]
#[must_use]
pub const fn iq3_xxs_grid_entry(idx: u8) -> [u8; 4] {
    [
        IQ3_INNER_GRID_4[(idx & 0x03) as usize],
        IQ3_INNER_GRID_4[((idx >> 2) & 0x03) as usize],
        IQ3_INNER_GRID_4[((idx >> 4) & 0x03) as usize],
        IQ3_INNER_GRID_4[((idx >> 6) & 0x03) as usize],
    ]
}

/// Decode one 4-weight `IQ3_S` grid entry (`idx9 in 0..512`) into positive integer magnitudes.
#[inline]
#[must_use]
pub const fn iq3_s_grid_entry(idx9: u16) -> [u8; 4] {
    let tbl = if (idx9 & 0x100) != 0 { &IQ3_OUTER_GRID_4 } else { &IQ3_INNER_GRID_4 };
    let low = (idx9 & 0xFF) as usize;
    [tbl[low & 3], tbl[(low >> 2) & 3], tbl[(low >> 4) & 3], tbl[(low >> 6) & 3]]
}

/// Decode one 8-weight `IQ2_S` grid entry (`idx10 in 0..1024`) into non-negative integer magnitudes.
#[inline]
#[must_use]
pub const fn iq2_s_grid_entry(idx10: u16) -> [u8; 8] {
    let band = IQ2_S_BANDS[((idx10 >> 8) & 0x03) as usize];
    let bits = (idx10 & 0xFF) as u8;
    [
        band[(bits & 1) as usize],
        band[((bits >> 1) & 1) as usize],
        band[((bits >> 2) & 1) as usize],
        band[((bits >> 3) & 1) as usize],
        band[((bits >> 4) & 1) as usize],
        band[((bits >> 5) & 1) as usize],
        band[((bits >> 6) & 1) as usize],
        band[((bits >> 7) & 1) as usize],
    ]
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn q24_40_term_f16_pair_shifted(int_dot: i64, d_w_f16: u16, d_x_f16: u16, extra_pow2: i32) -> i64 {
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
    let prod = i128::from(int_dot) * i128::from(dw_m) * i128::from(dx_m);
    scale_i128_to_q24_40_clamped(prod, dw_e + dx_e + extra_pow2 + 40)
}

/// Quantize `256` `f32` weights into one `98 B` `IQ3_XXS` super-block (`NaN`/`Inf` clamped to `0`).
pub fn iq3_xxs_quantize_block_256(
    src: &[f32; GSQ_SUPERBLOCK_WEIGHTS],
    out: &mut [u8; IQ3_XXS_SUPERBLOCK_BYTES],
) {
    out.fill(0);
    let mut sub_max = [0.0f32; 8];
    let mut max_sub = 0.0f32;
    for ib in 0..8 {
        let mut m = 0.0f32;
        for k in 0..32 {
            m = m.max(sanitize_f32(src[ib * 32 + k]).abs());
        }
        sub_max[ib] = m;
        max_sub = max_sub.max(m);
    }
    if max_sub == 0.0 {
        return;
    }
    let d_f16 = f64_to_f16_clamped_bits(f64::from(max_sub) / 108.5);
    let d = f16_le_to_f32(d_f16.to_le_bytes());
    if d == 0.0 || !d.is_finite() {
        return;
    }
    out[0..2].copy_from_slice(&d_f16.to_le_bytes());

    for ib in 0..8 {
        let desired = (sub_max[ib] / (0.5 * d * 7.0)).clamp(1.0, 31.0);
        let s = (((desired - 1.0) * 0.5).round().clamp(0.0, 15.0)) as u32;
        let dl = 0.5 * d * (2 * s + 1) as f32;
        let mut aux32 = s << 28;

        for l in 0..4 {
            let w_base = ib * 32 + l * 8;
            // Enforce even sign parity by flipping only the smallest-magnitude element if odd.
            let mut raw_signs = 0u8;
            let mut min_abs = f32::INFINITY;
            let mut min_j = 0usize;
            for j in 0..8 {
                let v = sanitize_f32(src[w_base + j]);
                if v < 0.0 {
                    raw_signs |= 1u8 << j;
                }
                if v.abs() < min_abs {
                    min_abs = v.abs();
                    min_j = j;
                }
            }
            if (raw_signs.count_ones() & 1) != 0 {
                raw_signs ^= 1u8 << min_j;
            }
            let s7 = raw_signs & 0x7F;
            let signs8 = ksigns_from_7bit(s7);
            aux32 |= u32::from(s7) << (7 * l);

            for g in 0..2 {
                let mut q_idx = 0u8;
                for j in 0..4 {
                    let elem = g * 4 + j;
                    let v = sanitize_f32(src[w_base + elem]);
                    let signed_target = if ((signs8 >> elem) & 1) != 0 { -v } else { v };
                    let (mut bk, mut be) = (0u8, f32::INFINITY);
                    for (ki, &mag) in IQ3_INNER_GRID_4.iter().enumerate() {
                        let diff = signed_target - dl * f32::from(mag);
                        if diff * diff < be {
                            be = diff * diff;
                            bk = ki as u8;
                        }
                    }
                    q_idx |= bk << (2 * j);
                }
                out[2 + ib * 8 + l * 2 + g] = q_idx;
            }
        }
        out[66 + ib * 4..70 + ib * 4].copy_from_slice(&aux32.to_le_bytes());
    }
}

/// Dequantize one `98 B` `IQ3_XXS` super-block into `256` `f32` weights (`NaN`-safe).
pub fn iq3_xxs_dequantize_block_256(
    block: &[u8; IQ3_XXS_SUPERBLOCK_BYTES],
    out: &mut [f32; GSQ_SUPERBLOCK_WEIGHTS],
) {
    let d = sanitize_f32(f16_le_to_f32([block[0], block[1]]));
    for ib in 0..8 {
        let aux32 = u32::from_le_bytes(block[66 + ib * 4..70 + ib * 4].try_into().unwrap());
        let dl = 0.5 * d * (2 * ((aux32 >> 28) & 0x0F) + 1) as f32;
        for l in 0..4 {
            let signs8 = ksigns_from_7bit(((aux32 >> (7 * l)) & 0x7F) as u8);
            let o_base = ib * 32 + l * 8;
            for g in 0..2 {
                let mags = iq3_xxs_grid_entry(block[2 + ib * 8 + l * 2 + g]);
                for j in 0..4 {
                    let elem = g * 4 + j;
                    let w = dl * f32::from(mags[j]);
                    out[o_base + elem] = if ((signs8 >> elem) & 1) != 0 { -w } else { w };
                }
            }
        }
    }
}

/// Exact integer weighted dot product for one `IQ3_XXS` super-block (`weight = 0.5 * d * int_dot`).
#[must_use]
pub fn iq3_xxs_block_weighted_dot_i32(
    block: &[u8; IQ3_XXS_SUPERBLOCK_BYTES],
    x_i8: &[i8; GSQ_SUPERBLOCK_WEIGHTS],
) -> i32 {
    let mut total = 0i32;
    for ib in 0..8 {
        let aux32 = u32::from_le_bytes(block[66 + ib * 4..70 + ib * 4].try_into().unwrap());
        let scale_mult = (2 * ((aux32 >> 28) & 0x0F) + 1) as i32;
        let mut sub_dot = 0i32;
        for l in 0..4 {
            let signs8 = ksigns_from_7bit(((aux32 >> (7 * l)) & 0x7F) as u8);
            let x_base = ib * 32 + l * 8;
            for g in 0..2 {
                let mags = iq3_xxs_grid_entry(block[2 + ib * 8 + l * 2 + g]);
                for j in 0..4 {
                    let elem = g * 4 + j;
                    let w = i32::from(mags[j]);
                    let sw = if ((signs8 >> elem) & 1) != 0 { -w } else { w };
                    sub_dot += sw * i32::from(x_i8[x_base + elem]);
                }
            }
        }
        total += scale_mult * sub_dot;
    }
    total
}

/// Quantize `256` `f32` weights into one `110 B` `IQ3_S` super-block (`NaN`/`Inf` clamped to `0`).
pub fn iq3_s_quantize_block_256(
    src: &[f32; GSQ_SUPERBLOCK_WEIGHTS],
    out: &mut [u8; IQ3_S_SUPERBLOCK_BYTES],
) {
    out.fill(0);
    let mut sub_max = [0.0f32; 8];
    let mut max_sub = 0.0f32;
    for ib in 0..8 {
        let mut m = 0.0f32;
        for k in 0..32 {
            m = m.max(sanitize_f32(src[ib * 32 + k]).abs());
        }
        sub_max[ib] = m;
        max_sub = max_sub.max(m);
    }
    if max_sub == 0.0 {
        return;
    }
    let d_f16 = f64_to_f16_clamped_bits(f64::from(max_sub) / 201.5);
    let d = f16_le_to_f32(d_f16.to_le_bytes());
    if d == 0.0 || !d.is_finite() {
        return;
    }
    out[0..2].copy_from_slice(&d_f16.to_le_bytes());

    for ib in 0..8 {
        let desired = (sub_max[ib] / (0.5 * d * 13.0)).clamp(1.0, 31.0);
        let s = (((desired - 1.0) * 0.5).round().clamp(0.0, 15.0)) as u8;
        let dl = 0.5 * d * f32::from(2 * s + 1);
        out[106 + (ib >> 1)] |= (s & 0x0F) << (4 * (ib & 1));

        for g in 0..8 {
            let q_pos = ib * 8 + g;
            let w_base = q_pos * 4;
            let mut abs_v = [0.0f32; 4];
            for j in 0..4 {
                let v = sanitize_f32(src[w_base + j]);
                if v < 0.0 {
                    out[74 + (w_base + j) / 8] |= 1u8 << ((w_base + j) % 8);
                }
                abs_v[j] = v.abs();
            }
            let (mut best_qh, mut best_q8, mut best_err) = (0u8, 0u8, f32::INFINITY);
            for (qh_flag, tbl) in [(0u8, &IQ3_INNER_GRID_4), (1u8, &IQ3_OUTER_GRID_4)] {
                let (mut q8, mut err_sum) = (0u8, 0.0f32);
                for j in 0..4 {
                    let (mut bk, mut be) = (0u8, f32::INFINITY);
                    for (ki, &mag) in tbl.iter().enumerate() {
                        let diff = abs_v[j] - dl * f32::from(mag);
                        if diff * diff < be {
                            be = diff * diff;
                            bk = ki as u8;
                        }
                    }
                    err_sum += be;
                    q8 |= bk << (2 * j);
                }
                if err_sum < best_err {
                    (best_err, best_qh, best_q8) = (err_sum, qh_flag, q8);
                }
            }
            out[2 + q_pos] = best_q8;
            if best_qh != 0 {
                out[66 + q_pos / 8] |= 1u8 << (q_pos % 8);
            }
        }
    }
}

/// Dequantize one `110 B` `IQ3_S` super-block into `256` `f32` weights (`NaN`-safe).
pub fn iq3_s_dequantize_block_256(
    block: &[u8; IQ3_S_SUPERBLOCK_BYTES],
    out: &mut [f32; GSQ_SUPERBLOCK_WEIGHTS],
) {
    let d = sanitize_f32(f16_le_to_f32([block[0], block[1]]));
    for ib in 0..8 {
        let s = (block[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F;
        let dl = 0.5 * d * f32::from(2 * s + 1);
        for g in 0..8 {
            let q_pos = ib * 8 + g;
            let qh = u16::from((block[66 + q_pos / 8] >> (q_pos % 8)) & 1);
            let mags = iq3_s_grid_entry(u16::from(block[2 + q_pos]) | (qh << 8));
            for j in 0..4 {
                let idx = q_pos * 4 + j;
                let neg = ((block[74 + idx / 8] >> (idx % 8)) & 1) != 0;
                let w = dl * f32::from(mags[j]);
                out[idx] = if neg { -w } else { w };
            }
        }
    }
}

/// Exact integer weighted dot product for one `IQ3_S` super-block (`weight = 0.5 * d * int_dot`).
#[must_use]
pub fn iq3_s_block_weighted_dot_i32(
    block: &[u8; IQ3_S_SUPERBLOCK_BYTES],
    x_i8: &[i8; GSQ_SUPERBLOCK_WEIGHTS],
) -> i32 {
    let mut total = 0i32;
    for ib in 0..8 {
        let s = (block[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F;
        let mut sub_dot = 0i32;
        for g in 0..8 {
            let q_pos = ib * 8 + g;
            let qh = u16::from((block[66 + q_pos / 8] >> (q_pos % 8)) & 1);
            let mags = iq3_s_grid_entry(u16::from(block[2 + q_pos]) | (qh << 8));
            for j in 0..4 {
                let idx = q_pos * 4 + j;
                let neg = ((block[74 + idx / 8] >> (idx % 8)) & 1) != 0;
                let w = i32::from(mags[j]);
                sub_dot += (if neg { -w } else { w }) * i32::from(x_i8[idx]);
            }
        }
        total += i32::from(2 * s + 1) * sub_dot;
    }
    total
}

/// Quantize `256` `f32` weights into one `82 B` `IQ2_S` super-block (`NaN`/`Inf` clamped to `0`).
pub fn iq2_s_quantize_block_256(
    src: &[f32; GSQ_SUPERBLOCK_WEIGHTS],
    out: &mut [u8; IQ2_S_SUPERBLOCK_BYTES],
) {
    out.fill(0);
    let mut sub_max = [0.0f32; 16];
    let mut max_sub = 0.0f32;
    for sb in 0..16 {
        let mut m = 0.0f32;
        for k in 0..16 {
            m = m.max(sanitize_f32(src[sb * 16 + k]).abs());
        }
        sub_max[sb] = m;
        max_sub = max_sub.max(m);
    }
    if max_sub == 0.0 {
        return;
    }
    let d_f16 = f64_to_f16_clamped_bits(f64::from(max_sub) / 54.25);
    let d = f16_le_to_f32(d_f16.to_le_bytes());
    if d == 0.0 || !d.is_finite() {
        return;
    }
    out[0..2].copy_from_slice(&d_f16.to_le_bytes());

    for sb in 0..16 {
        let desired = (sub_max[sb] / (0.25 * d * 7.0)).clamp(1.0, 31.0);
        let s = (((desired - 1.0) * 0.5).round().clamp(0.0, 15.0)) as u8;
        let dl = 0.25 * d * f32::from(2 * s + 1);
        out[74 + (sb >> 1)] |= (s & 0x0F) << (4 * (sb & 1));

        for half in 0..2 {
            let grp = sb * 2 + half;
            let w_base = grp * 8;
            let mut abs_v = [0.0f32; 8];
            let mut sign_byte = 0u8;
            for j in 0..8 {
                let v = sanitize_f32(src[w_base + j]);
                if v < 0.0 {
                    sign_byte |= 1u8 << j;
                }
                abs_v[j] = v.abs();
            }
            out[34 + grp] = sign_byte;

            let (mut best_band, mut best_bits, mut best_err) = (0u8, 0u8, f32::INFINITY);
            for (b_idx, &band) in IQ2_S_BANDS.iter().enumerate() {
                let (mut bits, mut err_sum) = (0u8, 0.0f32);
                let (w0, w1) = (dl * f32::from(band[0]), dl * f32::from(band[1]));
                for j in 0..8 {
                    let (e0, e1) = ((abs_v[j] - w0).powi(2), (abs_v[j] - w1).powi(2));
                    if e1 < e0 {
                        bits |= 1u8 << j;
                        err_sum += e1;
                    } else {
                        err_sum += e0;
                    }
                }
                if err_sum < best_err {
                    (best_err, best_band, best_bits) = (err_sum, b_idx as u8, bits);
                }
            }
            out[2 + grp] = best_bits;
            out[66 + grp / 4] |= (best_band & 0x03) << (2 * (grp % 4));
        }
    }
}

/// Dequantize one `82 B` `IQ2_S` super-block into `256` `f32` weights (`NaN`-safe).
pub fn iq2_s_dequantize_block_256(
    block: &[u8; IQ2_S_SUPERBLOCK_BYTES],
    out: &mut [f32; GSQ_SUPERBLOCK_WEIGHTS],
) {
    let d = sanitize_f32(f16_le_to_f32([block[0], block[1]]));
    for sb in 0..16 {
        let s = (block[74 + (sb >> 1)] >> (4 * (sb & 1))) & 0x0F;
        let dl = 0.25 * d * f32::from(2 * s + 1);
        for half in 0..2 {
            let grp = sb * 2 + half;
            let qh = u16::from((block[66 + grp / 4] >> (2 * (grp % 4))) & 0x03);
            let mags = iq2_s_grid_entry(u16::from(block[2 + grp]) | (qh << 8));
            let sign_byte = block[34 + grp];
            for j in 0..8 {
                let w = dl * f32::from(mags[j]);
                out[grp * 8 + j] = if ((sign_byte >> j) & 1) != 0 { -w } else { w };
            }
        }
    }
}

/// Exact integer weighted dot product for one `IQ2_S` super-block (`weight = 0.25 * d * int_dot`).
#[must_use]
pub fn iq2_s_block_weighted_dot_i32(
    block: &[u8; IQ2_S_SUPERBLOCK_BYTES],
    x_i8: &[i8; GSQ_SUPERBLOCK_WEIGHTS],
) -> i32 {
    let mut total = 0i32;
    for sb in 0..16 {
        let s = (block[74 + (sb >> 1)] >> (4 * (sb & 1))) & 0x0F;
        let mut sub_dot = 0i32;
        for half in 0..2 {
            let grp = sb * 2 + half;
            let qh = u16::from((block[66 + grp / 4] >> (2 * (grp % 4))) & 0x03);
            let mags = iq2_s_grid_entry(u16::from(block[2 + grp]) | (qh << 8));
            let sign_byte = block[34 + grp];
            for j in 0..8 {
                let w = i32::from(mags[j]);
                let sw = if ((sign_byte >> j) & 1) != 0 { -w } else { w };
                sub_dot += sw * i32::from(x_i8[grp * 8 + j]);
            }
        }
        total += i32::from(2 * s + 1) * sub_dot;
    }
    total
}

/// Unified bounds-checked `Q24.40` (`i64`) row dot product for `IQ3_XXS`, `IQ3_S`, or `IQ2_S`.
pub fn gsq_iq_row_dot_q8_sb_q24_40(
    format: GsqIqFormat,
    row_blocks: &[u8],
    x_blocks: &[Q8SuperBlock256],
) -> Result<i64, String> {
    if x_blocks.is_empty() {
        return Err("GSQ-RCO row dot requires non-empty x_blocks".to_owned());
    }
    let sb = format.block_bytes();
    let need = x_blocks
        .len()
        .checked_mul(sb)
        .ok_or_else(|| "GSQ-RCO row byte length overflow".to_owned())?;
    if row_blocks.len() < need {
        return Err(format!("GSQ-RCO {format:?} row_blocks len {} < {need}", row_blocks.len()));
    }
    let mut acc = 0i64;
    for (b, xb) in x_blocks.iter().enumerate() {
        let slice = &row_blocks[b * sb..(b + 1) * sb];
        let d_w_f16 = u16::from_le_bytes([slice[0], slice[1]]);
        let (dot_i32, extra_pow2) = match format {
            GsqIqFormat::Iq3Xxs => (iq3_xxs_block_weighted_dot_i32(slice.try_into().unwrap(), &xb.qs), -1),
            GsqIqFormat::Iq3S => (iq3_s_block_weighted_dot_i32(slice.try_into().unwrap(), &xb.qs), -1),
            GsqIqFormat::Iq2S => (iq2_s_block_weighted_dot_i32(slice.try_into().unwrap(), &xb.qs), -2),
        };
        acc = acc.saturating_add(q24_40_term_f16_pair_shifted(
            i64::from(dot_i32), d_w_f16, xb.d_f16_bits, extra_pow2,
        ));
    }
    Ok(acc)
}

/// Unified bounds-checked `f32` row dot product for `IQ3_XXS`, `IQ3_S`, or `IQ2_S`.
pub fn gsq_iq_row_dot_q8_sb_f32(
    format: GsqIqFormat,
    row_blocks: &[u8],
    x_blocks: &[Q8SuperBlock256],
) -> Result<f32, String> {
    Ok(q24_40_to_f32(gsq_iq_row_dot_q8_sb_q24_40(format, row_blocks, x_blocks)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            d += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        d / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn test_gsq_iq_layout_tag_geometry_matches_contract() {
        for (fmt, tag, expected_bytes) in [
            (GsqIqFormat::Iq3Xxs, TensorLayoutTag::GsqRcoIq3Xxs, 98usize),
            (GsqIqFormat::Iq3S, TensorLayoutTag::GsqRcoIq3S, 110usize),
            (GsqIqFormat::Iq2S, TensorLayoutTag::GsqRcoIq2S, 82usize),
        ] {
            assert_eq!(GsqIqFormat::from_layout_tag(tag), Some(fmt));
            assert_eq!(fmt.layout_tag(), tag);
            assert_eq!(tag.block_geometry(), Some((256, expected_bytes)));
            assert_eq!(fmt.block_bytes(), expected_bytes);
        }
        assert_eq!(GsqIqFormat::from_layout_tag(TensorLayoutTag::Iq4Xs), None);
    }

    #[test]
    fn test_gsq_iq_roundtrip_fidelity_and_q24_40_dot_agreement() {
        let mut s = 0x2026_157A_DA51_AB01u64;
        let mut next_f = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s & 0xFFFF) as f32 / 32768.0) - 1.0
        };
        let mut w = [0.0f32; 256];
        let mut x = [0.0f32; 256];
        for i in 0..256 {
            w[i] = next_f() * 0.08 * ((i / 32) as f32 + 1.0);
            x[i] = next_f() * 0.5;
        }
        let xq = Q8SuperBlock256::quantize_from_f32(&x);
        let dx = f16_le_to_f32(xq.d_f16_bits.to_le_bytes());
        let dot_ref = |deq: &[f32; 256]| -> f64 {
            deq.iter().zip(xq.qs.iter()).map(|(&wi, &xi)| f64::from(wi) * f64::from(xi) * f64::from(dx)).sum()
        };

        let (mut b3x, mut d3x) = ([0u8; 98], [0.0f32; 256]);
        iq3_xxs_quantize_block_256(&w, &mut b3x);
        iq3_xxs_dequantize_block_256(&b3x, &mut d3x);
        assert!(cosine(&w, &d3x) > 0.985, "IQ3_XXS cosine={}", cosine(&w, &d3x));
        let q3x = f64::from(gsq_iq_row_dot_q8_sb_f32(GsqIqFormat::Iq3Xxs, &b3x, &[xq]).unwrap());
        assert!((dot_ref(&d3x) - q3x).abs() < 1e-4);

        let (mut b3s, mut d3s) = ([0u8; 110], [0.0f32; 256]);
        iq3_s_quantize_block_256(&w, &mut b3s);
        iq3_s_dequantize_block_256(&b3s, &mut d3s);
        assert!(cosine(&w, &d3s) > 0.985, "IQ3_S cosine={}", cosine(&w, &d3s));
        let q3s = f64::from(gsq_iq_row_dot_q8_sb_f32(GsqIqFormat::Iq3S, &b3s, &[xq]).unwrap());
        assert!((dot_ref(&d3s) - q3s).abs() < 1e-4);

        let (mut b2s, mut d2s) = ([0u8; 82], [0.0f32; 256]);
        iq2_s_quantize_block_256(&w, &mut b2s);
        iq2_s_dequantize_block_256(&b2s, &mut d2s);
        assert!(cosine(&w, &d2s) > 0.96, "IQ2_S cosine={}", cosine(&w, &d2s));
        let q2s = f64::from(gsq_iq_row_dot_q8_sb_f32(GsqIqFormat::Iq2S, &b2s, &[xq]).unwrap());
        assert!((dot_ref(&d2s) - q2s).abs() < 1e-4);
    }

    #[test]
    fn test_gsq_iq_nan_inf_clamp_and_bounds_safety() {
        let mut src = [0.0f32; 256];
        (src[0], src[1], src[2], src[3]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25);
        let (mut b3x, mut b3s, mut b2s) = ([0u8; 98], [0u8; 110], [0u8; 82]);
        iq3_xxs_quantize_block_256(&src, &mut b3x);
        iq3_s_quantize_block_256(&src, &mut b3s);
        iq2_s_quantize_block_256(&src, &mut b2s);

        for &bad_d in &[0x7E00u16, 0x7C00u16, 0xFC00u16] {
            let mut o = [1.0f32; 256];
            b3x[0..2].copy_from_slice(&bad_d.to_le_bytes());
            iq3_xxs_dequantize_block_256(&b3x, &mut o);
            assert!(o.iter().all(|&v| v.is_finite() && v == 0.0));
            b3s[0..2].copy_from_slice(&bad_d.to_le_bytes());
            iq3_s_dequantize_block_256(&b3s, &mut o);
            assert!(o.iter().all(|&v| v.is_finite() && v == 0.0));
            b2s[0..2].copy_from_slice(&bad_d.to_le_bytes());
            iq2_s_dequantize_block_256(&b2s, &mut o);
            assert!(o.iter().all(|&v| v.is_finite() && v == 0.0));
        }

        let xq = Q8SuperBlock256::default();
        assert!(gsq_iq_row_dot_q8_sb_q24_40(GsqIqFormat::Iq3Xxs, &b3x, &[]).is_err());
        assert!(gsq_iq_row_dot_q8_sb_q24_40(GsqIqFormat::Iq3Xxs, &b3x[..97], &[xq]).is_err());
        assert!(gsq_iq_row_dot_q8_sb_q24_40(GsqIqFormat::Iq3S, &b3s[..109], &[xq]).is_err());
        assert!(gsq_iq_row_dot_q8_sb_q24_40(GsqIqFormat::Iq2S, &b2s[..81], &[xq]).is_err());
    }
}
