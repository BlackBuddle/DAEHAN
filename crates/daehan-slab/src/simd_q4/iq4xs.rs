// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `IQ4_XS` (`4.25 bpw`, `136 B / 256 w`) block quantize/dequantize and bit-exact `Q24.40` scalar dot.

use daehan_contract::{
    WeightQuantKind, IQ4_XS_LUT_CENTROIDS_I8, IQ4_XS_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::{f16_le_to_f32, f64_to_f16_clamped_bits};

use crate::simd_q4_types::{q24_40_term_from_int_dot, q4_packed_row_bytes};

/// Decode the 8 signed 6-bit sub-block scales `sc[ib] in -32..=31` from a `136 B` `IQ4_XS` block.
#[inline]
#[must_use]
pub fn decode_iq4_xs_subscales(block: &[u8; IQ4_XS_SUPERBLOCK_BYTES]) -> [i32; 8] {
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let mut sc = [0i32; 8];
    for ib in 0..8 {
        let low4 = (block[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F;
        let high2 = ((scales_h >> (2 * ib)) & 0x03) as u8;
        let ls = low4 | (high2 << 4);
        sc[ib] = i32::from(ls) - 32;
    }
    sc
}

/// Deterministically quantize `256` `f32` weights into one `136 B` `IQ4_XS` super-block
/// matching `ggml` `block_iq4_xs` (`d: f16 | scales_h: u16 | scales_l: [u8; 4] | qs: [u8; 128]`).
pub fn iq4_xs_quantize_block_256(
    src: &[f32; Q4_SUPERBLOCK_WEIGHTS],
    out: &mut [u8; IQ4_XS_SUPERBLOCK_BYTES],
) {
    out.fill(0);

    let mut sub_scales = [0.0f32; 8];
    let mut max_sub_scale = 0.0f32;
    for ib in 0..8 {
        let mut max_pos = 0.0f32;
        let mut max_neg = 0.0f32;
        let base = ib * 32;
        for k in 0..32 {
            let v = src[base + k];
            if !v.is_finite() {
                continue;
            }
            if v > max_pos {
                max_pos = v;
            } else if -v > max_neg {
                max_neg = -v;
            }
        }
        // Asymmetric non-linear centroid span is [-127, +113].
        let s_ib = (max_pos / 113.0).max(max_neg / 127.0);
        sub_scales[ib] = s_ib;
        if s_ib > max_sub_scale {
            max_sub_scale = s_ib;
        }
    }

    if max_sub_scale == 0.0 {
        // ls = 32 -> sc = 0 for all 8 sub-blocks, d = 0.0.
        out[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        return;
    }

    let d_f16 = f64_to_f16_clamped_bits(f64::from(max_sub_scale) / 31.0);
    let d = f16_le_to_f32(d_f16.to_le_bytes());
    if d == 0.0 || !d.is_finite() {
        out[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        return;
    }

    out[0..2].copy_from_slice(&d_f16.to_le_bytes());

    let mut scales_h = 0u16;
    let mut scales_l = [0u8; 4];

    for ib in 0..8 {
        let sc_i32 = (sub_scales[ib] / d).round().clamp(0.0, 31.0) as i32;
        let ls = (sc_i32 + 32) as u8;
        let low4 = ls & 0x0F;
        let high2 = u16::from((ls >> 4) & 0x03);
        scales_l[ib >> 1] |= low4 << (4 * (ib & 1));
        scales_h |= high2 << (2 * ib);

        let dl = d * (sc_i32 as f32);
        let base_w = ib * 32;
        let base_q = 8 + ib * 16;

        for j in 0..16 {
            let w_lo = if src[base_w + j].is_finite() {
                src[base_w + j]
            } else {
                0.0
            };
            let w_hi = if src[base_w + 16 + j].is_finite() {
                src[base_w + 16 + j]
            } else {
                0.0
            };
            let n_lo = nearest_iq4_xs_nibble(w_lo, dl);
            let n_hi = nearest_iq4_xs_nibble(w_hi, dl);
            out[base_q + j] = (n_lo & 0x0F) | ((n_hi & 0x0F) << 4);
        }
    }

    out[2..4].copy_from_slice(&scales_h.to_le_bytes());
    out[4..8].copy_from_slice(&scales_l);
}

#[inline]
fn nearest_iq4_xs_nibble(w: f32, dl: f32) -> u8 {
    if dl == 0.0 {
        return 8; // centroid +1 (smallest magnitude)
    }
    let mut best_idx = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &c) in IQ4_XS_LUT_CENTROIDS_I8.iter().enumerate() {
        let diff = w - dl * f32::from(c);
        let err = diff * diff;
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Deterministically dequantize one `136 B` `IQ4_XS` super-block into `256` `f32` weights.
pub fn iq4_xs_dequantize_block_256(
    block: &[u8; IQ4_XS_SUPERBLOCK_BYTES],
    out: &mut [f32; Q4_SUPERBLOCK_WEIGHTS],
) {
    let d = f16_le_to_f32([block[0], block[1]]);
    let sc = decode_iq4_xs_subscales(block);
    let qs = &block[8..136];
    for ib in 0..8 {
        let dl = d * (sc[ib] as f32);
        let q_sub = &qs[ib * 16..ib * 16 + 16];
        let o_base = ib * 32;
        for j in 0..16 {
            let b = q_sub[j];
            let lo = IQ4_XS_LUT_CENTROIDS_I8[(b & 0x0F) as usize];
            let hi = IQ4_XS_LUT_CENTROIDS_I8[(b >> 4) as usize];
            out[o_base + j] = dl * f32::from(lo);
            out[o_base + 16 + j] = dl * f32::from(hi);
        }
    }
}

/// Scalar bit-exact integer weighted dot product for one `136 B` `IQ4_XS` super-block (`256` weights).
#[inline]
#[must_use]
pub fn iq4_xs_block_weighted_dot_scalar(
    block: &[u8; IQ4_XS_SUPERBLOCK_BYTES],
    x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
) -> i32 {
    let sc = decode_iq4_xs_subscales(block);
    let qs = &block[8..136];
    let mut total = 0i32;
    for ib in 0..8 {
        let q_sub = &qs[ib * 16..ib * 16 + 16];
        let x_sub = &x_i8[ib * 32..ib * 32 + 32];
        let mut sub_dot = 0i32;
        for j in 0..16 {
            let b = q_sub[j];
            let w_lo = i32::from(IQ4_XS_LUT_CENTROIDS_I8[(b & 0x0F) as usize]);
            let w_hi = i32::from(IQ4_XS_LUT_CENTROIDS_I8[(b >> 4) as usize]);
            sub_dot += w_lo * i32::from(x_sub[j]) + w_hi * i32::from(x_sub[16 + j]);
        }
        total += sc[ib] * sub_dot;
    }
    total
}

/// Scalar bit-exact `Q24.40` (`i64`) row dot product over contiguous `136 B` `IQ4_XS` super-blocks.
#[must_use]
pub fn iq4_xs_row_dot_q24_40_scalar(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    if !act_scale.is_finite() || x_i8.is_empty() || x_i8.len() % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return 0;
    }
    let n_blocks = x_i8.len() / Q4_SUPERBLOCK_WEIGHTS;
    if row_blocks.len() < n_blocks.saturating_mul(IQ4_XS_SUPERBLOCK_BYTES) {
        return 0;
    }
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_slice =
            &row_blocks[b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES];
        let x_slice = &x_i8[b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS];
        let blk_arr: &[u8; IQ4_XS_SUPERBLOCK_BYTES] = blk_slice.try_into().unwrap();
        let x_arr: &[i8; Q4_SUPERBLOCK_WEIGHTS] = x_slice.try_into().unwrap();
        let weighted_dot = iq4_xs_block_weighted_dot_scalar(blk_arr, x_arr);
        let d_f16 = u16::from_le_bytes([blk_arr[0], blk_arr[1]]);
        let term =
            q24_40_term_from_int_dot(i64::from(weighted_dot), d_f16, row_scale_f16, act_scale);
        acc_q24_40 = acc_q24_40.saturating_add(term);
    }
    acc_q24_40
}

/// Quantize a `rows × cols` `f32` matrix into contiguous `IQ4_XS` (`136 B / 256 w`) super-blocks.
pub fn iq4_xs_quantize_matrix(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let row_bytes = q4_packed_row_bytes(cols, WeightQuantKind::Iq4Xs)
        .ok_or_else(|| format!("invalid IQ4_XS cols={cols}"))?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "IQ4_XS matrix byte size overflow".to_owned())?;
    let mut out = vec![0u8; total];
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "IQ4_XS element count overflow".to_owned())?;
    if weights_f32.len() < expected {
        return Err(format!("IQ4_XS source weights len {} < {rows}x{cols}", weights_f32.len()));
    }
    let blocks_per_row = cols / Q4_SUPERBLOCK_WEIGHTS;
    for r in 0..rows {
        let src_row = &weights_f32[r * cols..(r + 1) * cols];
        let dst_row = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks_per_row {
            let src_blk: &[f32; Q4_SUPERBLOCK_WEIGHTS] = src_row
                [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS]
                .try_into()
                .unwrap();
            let dst_blk: &mut [u8; IQ4_XS_SUPERBLOCK_BYTES] = (&mut dst_row
                [b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES])
                .try_into()
                .unwrap();
            iq4_xs_quantize_block_256(src_blk, dst_blk);
        }
    }
    Ok(out)
}
