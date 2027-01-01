// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `Q4_K` (`4.50 bpw`, `144 B / 256 w`) block quantize/dequantize and bit-exact `Q24.40` scalar dot.

use daehan_contract::{WeightQuantKind, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS};
use daehan_core::{f16_le_to_f32, f64_to_f16_clamped_bits};

use crate::simd_q4_types::{q24_40_term_from_int_dot, q4_packed_row_bytes};

/// Decode the 8 unsigned 6-bit sub-block scales `sc[0..8]` and mins `m[0..8]` from a `144 B`
/// `Q4_K` super-block (exact `ggml` `get_scale_min_k4`).
#[inline]
#[must_use]
pub fn decode_q4_k_scales_mins(block: &[u8; Q4_K_SUPERBLOCK_BYTES]) -> ([i32; 8], [i32; 8]) {
    let s = &block[4..16];
    let mut sc = [0i32; 8];
    let mut m = [0i32; 8];
    for j in 0..4 {
        sc[j] = i32::from(s[j] & 63);
        m[j] = i32::from(s[j + 4] & 63);
    }
    for j in 4..8 {
        sc[j] = i32::from((s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4));
        m[j] = i32::from((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
    (sc, m)
}

/// Deterministically quantize `256` `f32` weights into one `144 B` `Q4_K` super-block
/// matching `ggml` `block_q4_K` (`d: f16 | dmin: f16 | scales: [u8; 12] | qs: [u8; 128]`).
pub fn q4_k_quantize_block_256(
    src: &[f32; Q4_SUPERBLOCK_WEIGHTS],
    out: &mut [u8; Q4_K_SUPERBLOCK_BYTES],
) {
    out.fill(0);

    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for ib in 0..8 {
        let base = ib * 32;
        let mut w_min = 0.0f32;
        let mut w_max = 0.0f32;
        for k in 0..32 {
            let v = src[base + k];
            if !v.is_finite() {
                continue;
            }
            if v < w_min {
                w_min = v;
            }
            if v > w_max {
                w_max = v;
            }
        }
        let min_pos = -w_min; // >= 0
        let span = (w_max - w_min) / 15.0;
        sub_scales[ib] = span;
        sub_mins[ib] = min_pos;
        if span > max_scale {
            max_scale = span;
        }
        if min_pos > max_min {
            max_min = min_pos;
        }
    }

    let d_f16 = if max_scale > 0.0 {
        f64_to_f16_clamped_bits(f64::from(max_scale) / 63.0)
    } else {
        0
    };
    let dmin_f16 = if max_min > 0.0 {
        f64_to_f16_clamped_bits(f64::from(max_min) / 63.0)
    } else {
        0
    };
    let d = f16_le_to_f32(d_f16.to_le_bytes());
    let dmin = f16_le_to_f32(dmin_f16.to_le_bytes());

    out[0..2].copy_from_slice(&d_f16.to_le_bytes());
    out[2..4].copy_from_slice(&dmin_f16.to_le_bytes());

    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for ib in 0..8 {
        sc[ib] = if d > 0.0 {
            (sub_scales[ib] / d).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        m[ib] = if dmin > 0.0 {
            (sub_mins[ib] / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    let mut scales_packed = [0u8; 12];
    for j in 0..4 {
        scales_packed[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        scales_packed[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        scales_packed[j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
    out[4..16].copy_from_slice(&scales_packed);

    for chunk in 0..4 {
        let sub_lo = chunk * 2;
        let sub_hi = sub_lo + 1;
        let d_lo = d * f32::from(sc[sub_lo]);
        let min_lo = dmin * f32::from(m[sub_lo]);
        let d_hi = d * f32::from(sc[sub_hi]);
        let min_hi = dmin * f32::from(m[sub_hi]);
        let base_w = chunk * 64;
        let base_q = 16 + chunk * 32;
        for l in 0..32 {
            let v_lo = if src[base_w + l].is_finite() {
                src[base_w + l]
            } else {
                0.0
            };
            let v_hi = if src[base_w + 32 + l].is_finite() {
                src[base_w + 32 + l]
            } else {
                0.0
            };
            let q_lo = if d_lo > 0.0 {
                ((v_lo + min_lo) / d_lo).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let q_hi = if d_hi > 0.0 {
                ((v_hi + min_hi) / d_hi).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            out[base_q + l] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
        }
    }
}

/// Deterministically dequantize one `144 B` `Q4_K` super-block into `256` `f32` weights.
pub fn q4_k_dequantize_block_256(
    block: &[u8; Q4_K_SUPERBLOCK_BYTES],
    out: &mut [f32; Q4_SUPERBLOCK_WEIGHTS],
) {
    let d = f16_le_to_f32([block[0], block[1]]);
    let dmin = f16_le_to_f32([block[2], block[3]]);
    let (sc, m) = decode_q4_k_scales_mins(block);
    let qs = &block[16..144];
    for chunk in 0..4 {
        let sub_lo = chunk * 2;
        let sub_hi = sub_lo + 1;
        let d_lo = d * (sc[sub_lo] as f32);
        let min_lo = dmin * (m[sub_lo] as f32);
        let d_hi = d * (sc[sub_hi] as f32);
        let min_hi = dmin * (m[sub_hi] as f32);
        let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
        let o_base = chunk * 64;
        for l in 0..32 {
            let b = q_chunk[l];
            out[o_base + l] = d_lo * f32::from(b & 0x0F) - min_lo;
            out[o_base + 32 + l] = d_hi * f32::from(b >> 4) - min_hi;
        }
    }
}

/// Scalar bit-exact integer weighted dots `(pos_sum_i32, min_sum_i32)` for one `144 B` `Q4_K`
/// super-block (`256` weights).
#[inline]
#[must_use]
pub fn q4_k_block_weighted_dots_scalar(
    block: &[u8; Q4_K_SUPERBLOCK_BYTES],
    x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
) -> (i32, i32) {
    let (sc, m) = decode_q4_k_scales_mins(block);
    let qs = &block[16..144];
    let mut pos_sum = 0i32;
    let mut min_sum = 0i32;

    for chunk in 0..4 {
        let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
        let x_lo = &x_i8[chunk * 64..chunk * 64 + 32];
        let x_hi = &x_i8[chunk * 64 + 32..chunk * 64 + 64];
        let mut dot_lo = 0i32;
        let mut dot_hi = 0i32;
        let mut xsum_lo = 0i32;
        let mut xsum_hi = 0i32;
        for l in 0..32 {
            let b = q_chunk[l];
            let ql = i32::from(b & 0x0F);
            let qh = i32::from(b >> 4);
            let xl = i32::from(x_lo[l]);
            let xh = i32::from(x_hi[l]);
            dot_lo += ql * xl;
            dot_hi += qh * xh;
            xsum_lo += xl;
            xsum_hi += xh;
        }
        pos_sum += sc[chunk * 2] * dot_lo + sc[chunk * 2 + 1] * dot_hi;
        min_sum += m[chunk * 2] * xsum_lo + m[chunk * 2 + 1] * xsum_hi;
    }

    (pos_sum, min_sum)
}

/// Scalar bit-exact `Q24.40` (`i64`) row dot product over contiguous `144 B` `Q4_K` super-blocks.
#[must_use]
pub fn q4_k_row_dot_q24_40_scalar(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    if !act_scale.is_finite() || x_i8.is_empty() || x_i8.len() % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return 0;
    }
    let n_blocks = x_i8.len() / Q4_SUPERBLOCK_WEIGHTS;
    if row_blocks.len() < n_blocks.saturating_mul(Q4_K_SUPERBLOCK_BYTES) {
        return 0;
    }
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_slice = &row_blocks[b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES];
        let x_slice = &x_i8[b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS];
        let blk_arr: &[u8; Q4_K_SUPERBLOCK_BYTES] = blk_slice.try_into().unwrap();
        let x_arr: &[i8; Q4_SUPERBLOCK_WEIGHTS] = x_slice.try_into().unwrap();
        let (pos_dot, min_dot) = q4_k_block_weighted_dots_scalar(blk_arr, x_arr);
        let d_f16 = u16::from_le_bytes([blk_arr[0], blk_arr[1]]);
        let dmin_f16 = u16::from_le_bytes([blk_arr[2], blk_arr[3]]);
        let pos_term =
            q24_40_term_from_int_dot(i64::from(pos_dot), d_f16, row_scale_f16, act_scale);
        let min_term =
            q24_40_term_from_int_dot(i64::from(min_dot), dmin_f16, row_scale_f16, act_scale);
        acc_q24_40 = acc_q24_40.saturating_add(pos_term.saturating_sub(min_term));
    }
    acc_q24_40
}

/// Quantize a `rows × cols` `f32` matrix into contiguous `Q4_K` (`144 B / 256 w`) super-blocks.
pub fn q4_k_quantize_matrix(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let row_bytes = q4_packed_row_bytes(cols, WeightQuantKind::Q4K)
        .ok_or_else(|| format!("invalid Q4_K cols={cols}"))?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "Q4_K matrix byte size overflow".to_owned())?;
    let mut out = vec![0u8; total];
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "Q4_K element count overflow".to_owned())?;
    if weights_f32.len() < expected {
        return Err(format!("Q4_K source weights len {} < {rows}x{cols}", weights_f32.len()));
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
            let dst_blk: &mut [u8; Q4_K_SUPERBLOCK_BYTES] = (&mut dst_row
                [b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES])
                .try_into()
                .unwrap();
            q4_k_quantize_block_256(src_blk, dst_blk);
        }
    }
    Ok(out)
}
