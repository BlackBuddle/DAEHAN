// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Single-pass fused CPU `Gate + Up + SwiGLU + Q8SuperBlock256` evaluator (`M05`, `M06`, `M15`)
//! with `M = 1..=8` batch weight-scale sharing and `0-ULP` bit-exact `Q24.40` parity against
//! [`super::eval_cold_expert_q4_ffn_slice_q8_sb_multi_token`].
//!
//! `100%` safe Rust (`0` `unsafe`): computes paired `Gate` + `Up` over L1-resident `16`-row
//! micro-tiles, fuses `SiLU(g) * u` into a stack `[f32; 256]` super-block buffer, and quantizes
//! directly into `out_mid_q8` without allocating intermediate `scratch_gate` / `scratch_up`.

use daehan_contract::{
    WeightQuantKind, IQ4_XS_LUT_CENTROIDS_I8, IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES,
    Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::{q24_40_to_f32, vq165_swiglu_elem_f32};

use crate::simd_avx2::SimdLutBackend;

use crate::simd_q4_types::{
    decode_f16_mant_exp, q24_40_term_from_decoded_f16_i64, q4_packed_row_bytes, q4_superblock_bytes,
    Q8SuperBlock256,
};
use super::dispatcher::Q4SimdDispatcher;
use super::ffn_eval::decode_cold_expert_q4_header;
use super::iq4xs::decode_iq4_xs_subscales;
use super::q4k::decode_q4_k_scales_mins;

#[inline]
const fn weakest_backend(a: SimdLutBackend, b: SimdLutBackend) -> SimdLutBackend {
    match (a, b) {
        (SimdLutBackend::ScalarFallback, _) | (_, SimdLutBackend::ScalarFallback) => {
            SimdLutBackend::ScalarFallback
        }
        (SimdLutBackend::Avx2, _) | (_, SimdLutBackend::Avx2) => SimdLutBackend::Avx2,
        (SimdLutBackend::Avx512VbmiVnni, SimdLutBackend::Avx512VbmiVnni) => {
            SimdLutBackend::Avx512VbmiVnni
        }
    }
}

/// Matrix descriptor for paired `Gate + Up` fused evaluation (`M05`/`M06`).
#[derive(Debug, Clone, Copy)]
pub struct FusedGateUpWeights<'a> {
    pub quant: WeightQuantKind,
    pub gate_matrix: &'a [u8],
    pub up_matrix: &'a [u8],
    pub cols: usize,
    pub intermediate_dim: usize,
}

/// Active-token batch descriptor (`M = 1..=8`, bitmask `token_mask`) for fused evaluation.
#[derive(Debug, Clone, Copy)]
pub struct FusedTokenBatch<'a> {
    pub m_width: usize,
    pub token_mask: u8,
    pub x_blocks_per_token: &'a [&'a [Q8SuperBlock256]],
}

/// Maximum tokens evaluated together in one fused `Gate+Up+SwiGLU+Q8_SB` batch (`M06`).
pub const MAX_FUSED_BATCH_TOKENS: usize = 8;
/// L1-resident paired `Gate` + `Up` row micro-tile width (divides `Q4_SUPERBLOCK_WEIGHTS = 256`).
pub const FUSED_ROW_TILE: usize = 16;

#[inline]
fn decode_f16_or_zero(bits: u16) -> (i64, i32) {
    decode_f16_mant_exp(bits).unwrap_or((0, 0))
}

#[inline]
fn collect_active_tokens(m_width: usize, token_mask: u8) -> ([usize; MAX_FUSED_BATCH_TOKENS], usize) {
    let mut active = [0usize; MAX_FUSED_BATCH_TOKENS];
    let mut k = 0usize;
    for m in 0..m_width.min(MAX_FUSED_BATCH_TOKENS) {
        if (token_mask & (1u8 << m)) != 0 {
            active[k] = m;
            k += 1;
        }
    }
    (active, k)
}

#[inline]
fn iq4_xs_block_shared_scale_batch(
    block: &[u8; IQ4_XS_SUPERBLOCK_BYTES],
    k_active: usize,
    x_qs: &[&[i8; Q4_SUPERBLOCK_WEIGHTS]; MAX_FUSED_BATCH_TOKENS],
    dx_decoded: &[(i64, i32); MAX_FUSED_BATCH_TOKENS],
    acc_q24: &mut [i64; MAX_FUSED_BATCH_TOKENS],
) {
    let (dw_m, dw_e) = decode_f16_or_zero(u16::from_le_bytes([block[0], block[1]]));
    if dw_m == 0 {
        return;
    }
    let sc = decode_iq4_xs_subscales(block);
    let qs = &block[8..136];
    let mut dots = [0i32; MAX_FUSED_BATCH_TOKENS];
    for ib in 0..8 {
        let s = sc[ib];
        if s == 0 {
            continue;
        }
        let q_sub = &qs[ib * 16..ib * 16 + 16];
        let x_base = ib * 32;
        let mut sub_dots = [0i32; MAX_FUSED_BATCH_TOKENS];
        for j in 0..16 {
            let b = q_sub[j];
            let w_lo = i32::from(IQ4_XS_LUT_CENTROIDS_I8[(b & 0x0F) as usize]);
            let w_hi = i32::from(IQ4_XS_LUT_CENTROIDS_I8[(b >> 4) as usize]);
            for t in 0..k_active {
                let x_sub = x_qs[t];
                sub_dots[t] += w_lo * i32::from(x_sub[x_base + j])
                    + w_hi * i32::from(x_sub[x_base + 16 + j]);
            }
        }
        for t in 0..k_active {
            dots[t] += s * sub_dots[t];
        }
    }
    for t in 0..k_active {
        let (dx_m, dx_e) = dx_decoded[t];
        acc_q24[t] = acc_q24[t].saturating_add(q24_40_term_from_decoded_f16_i64(
            dots[t], dw_m, dw_e, dx_m, dx_e,
        ));
    }
}

#[inline]
fn q4_k_block_shared_scale_batch(
    block: &[u8; Q4_K_SUPERBLOCK_BYTES],
    k_active: usize,
    x_qs: &[&[i8; Q4_SUPERBLOCK_WEIGHTS]; MAX_FUSED_BATCH_TOKENS],
    x_sub_sums: &[&[i32; 8]; MAX_FUSED_BATCH_TOKENS],
    dx_decoded: &[(i64, i32); MAX_FUSED_BATCH_TOKENS],
    acc_q24: &mut [i64; MAX_FUSED_BATCH_TOKENS],
) {
    let (dw_m, dw_e) = decode_f16_or_zero(u16::from_le_bytes([block[0], block[1]]));
    let (dm_m, dm_e) = decode_f16_or_zero(u16::from_le_bytes([block[2], block[3]]));
    if dw_m == 0 && dm_m == 0 {
        return;
    }
    let (sc, mins) = decode_q4_k_scales_mins(block);
    let qs = &block[16..144];
    let mut pos_dots = [0i32; MAX_FUSED_BATCH_TOKENS];
    let mut min_dots = [0i32; MAX_FUSED_BATCH_TOKENS];

    for chunk in 0..4 {
        let (sub_lo, sub_hi) = (chunk * 2, chunk * 2 + 1);
        let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
        let x_base = chunk * 64;
        let mut dot_lo = [0i32; MAX_FUSED_BATCH_TOKENS];
        let mut dot_hi = [0i32; MAX_FUSED_BATCH_TOKENS];
        for l in 0..32 {
            let b = q_chunk[l];
            let (ql, qh) = (i32::from(b & 0x0F), i32::from(b >> 4));
            for t in 0..k_active {
                let x = x_qs[t];
                dot_lo[t] += ql * i32::from(x[x_base + l]);
                dot_hi[t] += qh * i32::from(x[x_base + 32 + l]);
            }
        }
        for t in 0..k_active {
            pos_dots[t] += sc[sub_lo] * dot_lo[t] + sc[sub_hi] * dot_hi[t];
            min_dots[t] +=
                mins[sub_lo] * x_sub_sums[t][sub_lo] + mins[sub_hi] * x_sub_sums[t][sub_hi];
        }
    }
    for t in 0..k_active {
        let (dx_m, dx_e) = dx_decoded[t];
        let pos_t = q24_40_term_from_decoded_f16_i64(pos_dots[t], dw_m, dw_e, dx_m, dx_e);
        let min_t = q24_40_term_from_decoded_f16_i64(min_dots[t], dm_m, dm_e, dx_m, dx_e);
        acc_q24[t] = acc_q24[t].saturating_add(pos_t.saturating_sub(min_t));
    }
}

fn validate_fused_args(
    weights: FusedGateUpWeights<'_>,
    batch: FusedTokenBatch<'_>,
    out_mid_q8_per_token: &[&mut [Q8SuperBlock256]],
) -> Result<(usize, usize, usize, usize, [usize; MAX_FUSED_BATCH_TOKENS], usize), String> {
    if batch.m_width > MAX_FUSED_BATCH_TOKENS {
        return Err(format!("fused m_width={} exceeds {MAX_FUSED_BATCH_TOKENS}", batch.m_width));
    }
    let sb = q4_superblock_bytes(weights.quant)
        .ok_or_else(|| format!("unsupported Q4 quant {:?}", weights.quant))?;
    let row_bytes = q4_packed_row_bytes(weights.cols, weights.quant)
        .ok_or_else(|| format!("invalid fused Gate+Up cols={}", weights.cols))?;
    if weights.intermediate_dim == 0 || weights.intermediate_dim % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return Err(format!(
            "intermediate_dim ({}) must be >0 and % 256 == 0",
            weights.intermediate_dim
        ));
    }
    let h_blocks = weights.cols / Q4_SUPERBLOCK_WEIGHTS;
    let i_blocks = weights.intermediate_dim / Q4_SUPERBLOCK_WEIGHTS;
    let need = weights
        .intermediate_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| "fused Gate+Up matrix byte size overflow".to_owned())?;
    if weights.gate_matrix.len() < need || weights.up_matrix.len() < need {
        return Err("fused Gate+Up weight matrix buffer shorter than required".to_owned());
    }
    let (active, k_active) = collect_active_tokens(batch.m_width, batch.token_mask);
    for &m in &active[..k_active] {
        if m >= batch.x_blocks_per_token.len() || batch.x_blocks_per_token[m].len() < h_blocks {
            return Err(format!("x_blocks[{m}] shorter than {h_blocks}"));
        }
        if m >= out_mid_q8_per_token.len() || out_mid_q8_per_token[m].len() < i_blocks {
            return Err(format!("out_mid_q8[{m}] shorter than {i_blocks}"));
        }
    }
    Ok((sb, row_bytes, h_blocks, i_blocks, active, k_active))
}

/// Pure-scalar single-pass paired `Gate + Up + SwiGLU + Q8SuperBlock256` evaluator sharing
/// weight scales across all `M = 1..=8` active tokens and loading each `x_blocks[t][b]` ONCE
/// in L1 for both `gate` and `up` rows (`0-ULP` bit-exact with `Q24.40`).
pub fn eval_fused_gate_up_swiglu_q8_sb_shared_scales(
    weights: FusedGateUpWeights<'_>,
    batch: FusedTokenBatch<'_>,
    out_mid_q8_per_token: &mut [&mut [Q8SuperBlock256]],
) -> Result<(), String> {
    let (sb, row_bytes, h_blocks, i_blocks, active, k_active) =
        validate_fused_args(weights, batch, out_mid_q8_per_token)?;
    if k_active == 0 {
        return Ok(());
    }

    let zero_qs = [0i8; Q4_SUPERBLOCK_WEIGHTS];
    let zero_sums = [0i32; 8];
    let mut tile_swiglu = [[0.0f32; Q4_SUPERBLOCK_WEIGHTS]; MAX_FUSED_BATCH_TOKENS];

    for sb_idx in 0..i_blocks {
        let row_base = sb_idx * Q4_SUPERBLOCK_WEIGHTS;
        for r_off in 0..Q4_SUPERBLOCK_WEIGHTS {
            let r = row_base + r_off;
            let g_row = &weights.gate_matrix[r * row_bytes..(r + 1) * row_bytes];
            let u_row = &weights.up_matrix[r * row_bytes..(r + 1) * row_bytes];
            let mut acc_g = [0i64; MAX_FUSED_BATCH_TOKENS];
            let mut acc_u = [0i64; MAX_FUSED_BATCH_TOKENS];

            for b in 0..h_blocks {
                let mut x_qs = [&zero_qs; MAX_FUSED_BATCH_TOKENS];
                let mut x_sums = [&zero_sums; MAX_FUSED_BATCH_TOKENS];
                let mut dx_dec = [(0i64, 0i32); MAX_FUSED_BATCH_TOKENS];
                for t in 0..k_active {
                    let xb = &batch.x_blocks_per_token[active[t]][b];
                    x_qs[t] = &xb.qs;
                    x_sums[t] = &xb.sub_sums;
                    dx_dec[t] = decode_f16_or_zero(xb.d_f16_bits);
                }
                let g_blk = &g_row[b * sb..(b + 1) * sb];
                let u_blk = &u_row[b * sb..(b + 1) * sb];
                match weights.quant {
                    WeightQuantKind::Iq4Xs => {
                        let gb: &[u8; IQ4_XS_SUPERBLOCK_BYTES] = g_blk.try_into().unwrap();
                        let ub: &[u8; IQ4_XS_SUPERBLOCK_BYTES] = u_blk.try_into().unwrap();
                        iq4_xs_block_shared_scale_batch(gb, k_active, &x_qs, &dx_dec, &mut acc_g);
                        iq4_xs_block_shared_scale_batch(ub, k_active, &x_qs, &dx_dec, &mut acc_u);
                    }
                    WeightQuantKind::Q4K => {
                        let gb: &[u8; Q4_K_SUPERBLOCK_BYTES] = g_blk.try_into().unwrap();
                        let ub: &[u8; Q4_K_SUPERBLOCK_BYTES] = u_blk.try_into().unwrap();
                        q4_k_block_shared_scale_batch(gb, k_active, &x_qs, &x_sums, &dx_dec, &mut acc_g);
                        q4_k_block_shared_scale_batch(ub, k_active, &x_qs, &x_sums, &dx_dec, &mut acc_u);
                    }
                    _ => unreachable!(),
                }
            }
            for t in 0..k_active {
                tile_swiglu[t][r_off] =
                    vq165_swiglu_elem_f32(q24_40_to_f32(acc_g[t]), q24_40_to_f32(acc_u[t]));
            }
        }
        for t in 0..k_active {
            out_mid_q8_per_token[active[t]][sb_idx] =
                Q8SuperBlock256::quantize_from_f32(&tile_swiglu[t]);
        }
    }
    Ok(())
}

/// Dispatch-accelerated single-pass fused `Gate + Up + SwiGLU + Q8SuperBlock256` evaluator
/// supporting `M = 1..=8` active tokens with zero intermediate heap scratch buffers.
pub fn eval_fused_gate_up_swiglu_q8_sb_multi_token(
    weights: FusedGateUpWeights<'_>,
    dispatcher: &Q4SimdDispatcher,
    batch: FusedTokenBatch<'_>,
    out_mid_q8_per_token: &mut [&mut [Q8SuperBlock256]],
) -> Result<SimdLutBackend, String> {
    let (_, _, _, i_blocks, active, k_active) =
        validate_fused_args(weights, batch, out_mid_q8_per_token)?;
    if k_active == 0 {
        return Ok(SimdLutBackend::Avx512VbmiVnni);
    }

    let mut tile_swiglu = [[0.0f32; Q4_SUPERBLOCK_WEIGHTS]; MAX_FUSED_BATCH_TOKENS];
    let mut g_tile = [[0.0f32; FUSED_ROW_TILE]; 4];
    let mut u_tile = [[0.0f32; FUSED_ROW_TILE]; 4];
    let mut weakest = SimdLutBackend::Avx512VbmiVnni;

    for sb_idx in 0..i_blocks {
        let row_base = sb_idx * Q4_SUPERBLOCK_WEIGHTS;
        for r_off in (0..Q4_SUPERBLOCK_WEIGHTS).step_by(FUSED_ROW_TILE) {
            let (r0, r1) = (row_base + r_off, row_base + r_off + FUSED_ROW_TILE);
            let mut g_start = 0usize;
            while g_start < k_active {
                let g_len = (k_active - g_start).min(4);
                let grp_mask = ((1u8 << g_len) - 1) & 0x0F;
                let x_grp: [&[Q8SuperBlock256]; 4] = [
                    batch.x_blocks_per_token[active[g_start]],
                    batch.x_blocks_per_token[active[g_start + 1.min(g_len - 1)]],
                    batch.x_blocks_per_token[active[g_start + 2.min(g_len - 1)]],
                    batch.x_blocks_per_token[active[g_start + 3.min(g_len - 1)]],
                ];
                let bg = {
                    let [g0, g1, g2, g3] = &mut g_tile;
                    let mut outs: [&mut [f32]; 4] = [g0, g1, g2, g3];
                    dispatcher.q4_gemm_rows_q8_sb_multi_token_f32_into(
                        weights.quant, weights.gate_matrix, weights.cols, r0, r1, g_len, grp_mask, &x_grp[..g_len], &mut outs,
                    )
                };
                let bu = {
                    let [u0, u1, u2, u3] = &mut u_tile;
                    let mut outs: [&mut [f32]; 4] = [u0, u1, u2, u3];
                    dispatcher.q4_gemm_rows_q8_sb_multi_token_f32_into(
                        weights.quant, weights.up_matrix, weights.cols, r0, r1, g_len, grp_mask, &x_grp[..g_len], &mut outs,
                    )
                };
                weakest = weakest_backend(weakest, weakest_backend(bg, bu));
                for j in 0..g_len {
                    let t = g_start + j;
                    for i in 0..FUSED_ROW_TILE {
                        tile_swiglu[t][r_off + i] = vq165_swiglu_elem_f32(g_tile[j][i], u_tile[j][i]);
                    }
                }
                g_start += g_len;
            }
        }
        for t in 0..k_active {
            out_mid_q8_per_token[active[t]][sb_idx] =
                Q8SuperBlock256::quantize_from_f32(&tile_swiglu[t]);
        }
    }
    Ok(weakest)
}

/// End-to-end zero-intermediate-`f32` fused `Q4FF` SwiGLU FFN evaluation for `M = 1..=8` tokens.
pub fn eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
    cold_slice: &[u8],
    dispatcher: &Q4SimdDispatcher,
    batch: FusedTokenBatch<'_>,
    scratch_mid_q8: &mut [&mut [Q8SuperBlock256]],
    out_f32: &mut [&mut [f32]],
) -> Result<SimdLutBackend, String> {
    if batch.m_width > MAX_FUSED_BATCH_TOKENS {
        return Err(format!("fused Q4FF m_width={} exceeds {MAX_FUSED_BATCH_TOKENS}", batch.m_width));
    }
    let hdr = decode_cold_expert_q4_header(cold_slice)?;
    let quant = hdr
        .weight_quant_kind()
        .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
    let (h, i_dim) = (hdr.hidden_dim as usize, hdr.intermediate_dim as usize);
    let (active, k_active) = collect_active_tokens(batch.m_width, batch.token_mask);
    if k_active == 0 {
        return Ok(SimdLutBackend::Avx512VbmiVnni);
    }
    for &m in &active[..k_active] {
        if m >= out_f32.len() || out_f32[m].len() < h {
            return Err(format!("fused Q4FF out_f32[{m}] shorter than {h}"));
        }
    }

    let weights = FusedGateUpWeights {
        quant,
        gate_matrix: &cold_slice[hdr.gate_blocks_offset as usize..],
        up_matrix: &cold_slice[hdr.up_blocks_offset as usize..],
        cols: h,
        intermediate_dim: i_dim,
    };
    let mut weakest = eval_fused_gate_up_swiglu_q8_sb_multi_token(
        weights,
        dispatcher,
        batch,
        scratch_mid_q8,
    )?;

    let down_slice = &cold_slice[hdr.down_blocks_offset as usize..];
    let mut g_start = 0usize;
    while g_start < k_active {
        let g_len = (k_active - g_start).min(4);
        let grp_mask = ((1u8 << g_len) - 1) & 0x0F;
        let mid_grp: [&[Q8SuperBlock256]; 4] = [
            scratch_mid_q8[active[g_start]],
            scratch_mid_q8[active[g_start + 1.min(g_len - 1)]],
            scratch_mid_q8[active[g_start + 2.min(g_len - 1)]],
            scratch_mid_q8[active[g_start + 3.min(g_len - 1)]],
        ];
        let mut empty0: [f32; 0] = [];
        let mut empty1: [f32; 0] = [];
        let mut empty2: [f32; 0] = [];
        let m0 = active[g_start];
        let (_pre, tail0) = out_f32.split_at_mut(m0);
        let (s0_slot, mut cur_rest) = tail0.split_at_mut(1);
        let s0 = &mut s0_slot[0][..h];
        let (mut s1, mut s2, mut s3): (&mut [f32], &mut [f32], &mut [f32]) =
            (&mut empty0, &mut empty1, &mut empty2);
        let mut base_idx = m0 + 1;
        if g_len > 1 {
            let idx = active[g_start + 1];
            let (_, t) = cur_rest.split_at_mut(idx - base_idx);
            let (slot, r) = t.split_at_mut(1);
            s1 = &mut slot[0][..h];
            base_idx = idx + 1;
            cur_rest = r;
        }
        if g_len > 2 {
            let idx = active[g_start + 2];
            let (_, t) = cur_rest.split_at_mut(idx - base_idx);
            let (slot, r) = t.split_at_mut(1);
            s2 = &mut slot[0][..h];
            base_idx = idx + 1;
            cur_rest = r;
        }
        if g_len > 3 {
            let idx = active[g_start + 3];
            let (_, t) = cur_rest.split_at_mut(idx - base_idx);
            let (slot, _) = t.split_at_mut(1);
            s3 = &mut slot[0][..h];
        }
        let mut outs: [&mut [f32]; 4] = [s0, s1, s2, s3];
        let bd = dispatcher.q4_gemm_rows_q8_sb_multi_token_f32_into(
            quant, down_slice, i_dim, 0, h, g_len, grp_mask, &mid_grp[..g_len], &mut outs,
        );
        weakest = weakest_backend(weakest, bd);
        g_start += g_len;
    }
    Ok(weakest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ffn_eval::{eval_cold_expert_q4_ffn_slice_q8_sb_multi_token, pack_cold_expert_q4_ffn};
    use crate::simd_q4_types::quantize_f32_slice_to_q8_sb_into;

    fn synth_vec(n: usize, mut s: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.4
            })
            .collect()
    }

    #[test]
    fn test_fused_gate_up_zero_ulp_parity_all_backends_and_quants() {
        let (h, i_dim) = (512usize, 256usize);
        let (h_blocks, i_blocks) = (h / 256, i_dim / 256);
        let gate = synth_vec(i_dim * h, 0x1111_2222_3333_4444);
        let up = synth_vec(i_dim * h, 0x5555_6666_7777_8888);
        let down = synth_vec(h * i_dim, 0x9999_AAAA_BBBB_CCCC);

        let mut x_q8 = Vec::new();
        for tok in 0..8usize {
            let xf = synth_vec(h, 0xDEAD_0000 + tok as u64 * 97);
            let mut qb = vec![Q8SuperBlock256::default(); h_blocks];
            quantize_f32_slice_to_q8_sb_into(&xf, &mut qb).unwrap();
            x_q8.push(qb);
        }
        let x_refs: Vec<&[Q8SuperBlock256]> = x_q8.iter().map(|v| v.as_slice()).collect();

        for &quant in &[WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
            let (q4ff, _) =
                pack_cold_expert_q4_ffn(h as u32, i_dim as u32, quant, &gate, &up, &down).unwrap();
            let disp_ref = Q4SimdDispatcher::new();
            disp_ref.set_force_scalar(true);
            let mut ref_outs = vec![vec![0.0f32; h]; 8];
            let mut ref_mids = vec![vec![Q8SuperBlock256::default(); i_blocks]; 8];
            for chunk in 0..2usize {
                let mut sg: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; i_dim]);
                let mut su: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; i_dim]);
                let mut sm: [Vec<Q8SuperBlock256>; 4] =
                    core::array::from_fn(|_| vec![Q8SuperBlock256::default(); i_blocks]);
                let mut of: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; h]);
                eval_cold_expert_q4_ffn_slice_q8_sb_multi_token(
                    &q4ff, &disp_ref, 4, 0x0F, &x_refs[chunk * 4..chunk * 4 + 4],
                    &mut sg, &mut su, &mut sm, &mut of,
                )
                .unwrap();
                for j in 0..4 {
                    ref_outs[chunk * 4 + j].copy_from_slice(&of[j]);
                    ref_mids[chunk * 4 + j].copy_from_slice(&sm[j]);
                }
            }

            let hdr = decode_cold_expert_q4_header(&q4ff).unwrap();
            let mut shared_mids = vec![vec![Q8SuperBlock256::default(); i_blocks]; 8];
            let mut shared_refs: Vec<&mut [Q8SuperBlock256]> =
                shared_mids.iter_mut().map(|v| v.as_mut_slice()).collect();
            eval_fused_gate_up_swiglu_q8_sb_shared_scales(
                FusedGateUpWeights {
                    quant,
                    gate_matrix: &q4ff[hdr.gate_blocks_offset as usize..],
                    up_matrix: &q4ff[hdr.up_blocks_offset as usize..],
                    cols: h,
                    intermediate_dim: i_dim,
                },
                FusedTokenBatch { m_width: 8, token_mask: 0xFF, x_blocks_per_token: &x_refs },
                &mut shared_refs,
            )
            .unwrap();
            assert_eq!(shared_mids, ref_mids);

            for &(force_scalar, force_avx2) in &[(true, false), (false, true), (false, false)] {
                let disp = Q4SimdDispatcher::new();
                disp.set_force_scalar(force_scalar);
                disp.set_force_avx2_max(force_avx2);
                for &(m_width, mask) in &[(1usize, 0x01u8), (4, 0x0B), (8, 0xD7), (8, 0xFF)] {
                    let mut mids = vec![vec![Q8SuperBlock256::default(); i_blocks]; m_width];
                    let mut outs = vec![vec![0.0f32; h]; m_width];
                    let mut m_refs: Vec<&mut [Q8SuperBlock256]> =
                        mids.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut o_refs: Vec<&mut [f32]> =
                        outs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
                        &q4ff,
                        &disp,
                        FusedTokenBatch { m_width, token_mask: mask, x_blocks_per_token: &x_refs[..m_width] },
                        &mut m_refs,
                        &mut o_refs,
                    )
                    .unwrap();
                    for m in 0..m_width {
                        if (mask & (1u8 << m)) == 0 {
                            continue;
                        }
                        assert_eq!(mids[m], ref_mids[m]);
                        for c in 0..h {
                            assert_eq!(outs[m][c].to_bits(), ref_outs[m][c].to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_fused_gate_up_nan_inf_empty_and_2048x512_timing() {
        let (h, i_dim) = (256usize, 256usize);
        let (q4ff, _) = pack_cold_expert_q4_ffn(
            h as u32, i_dim as u32, WeightQuantKind::Iq4Xs,
            &synth_vec(i_dim * h, 1), &synth_vec(i_dim * h, 2), &synth_vec(h * i_dim, 3),
        )
        .unwrap();
        let disp = Q4SimdDispatcher::new();
        let mut em: [&mut [Q8SuperBlock256]; 0] = [];
        let mut eo: [&mut [f32]; 0] = [];
        eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
            &q4ff, &disp, FusedTokenBatch { m_width: 0, token_mask: 0, x_blocks_per_token: &[] }, &mut em, &mut eo,
        ).unwrap();
        assert!(eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
            &q4ff, &disp, FusedTokenBatch { m_width: 9, token_mask: 0xFF, x_blocks_per_token: &[] }, &mut em, &mut eo,
        ).is_err());

        let mut bad = [Q8SuperBlock256::default(); 3];
        bad[0].d_f16_bits = 0x7E00; // NaN
        bad[1].d_f16_bits = 0x7C00; // +Inf
        bad[2].d_f16_bits = 0xFC00; // -Inf
        for b in &mut bad {
            b.qs.fill(127);
        }
        let xr: [&[Q8SuperBlock256]; 3] = [&bad[0..1], &bad[1..2], &bad[2..3]];
        let mut mids = vec![vec![Q8SuperBlock256::default(); 1]; 3];
        let mut outs = vec![vec![1.0f32; h]; 3];
        let mut mr: Vec<&mut [Q8SuperBlock256]> = mids.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut or: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
        eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
            &q4ff, &disp, FusedTokenBatch { m_width: 3, token_mask: 7, x_blocks_per_token: &xr }, &mut mr, &mut or,
        ).unwrap();
        for tok in 0..3 {
            assert!(outs[tok].iter().all(|&v| v.to_bits() == 0));
        }

        // Canonical Qwen3.6-35B-A3B 2048x512 IQ4_XS latency probe (M=1 and M=4).
        let (bh, bi) = (2048usize, 512usize);
        let (big_q4, _) = pack_cold_expert_q4_ffn(
            bh as u32, bi as u32, WeightQuantKind::Iq4Xs,
            &synth_vec(bi * bh, 11), &synth_vec(bi * bh, 22), &synth_vec(bh * bi, 33),
        )
        .unwrap();
        let mut xq = vec![Q8SuperBlock256::default(); bh / 256];
        quantize_f32_slice_to_q8_sb_into(&synth_vec(bh, 44), &mut xq).unwrap();
        let x4: [&[Q8SuperBlock256]; 4] = [&xq, &xq, &xq, &xq];
        let mut mid4 = vec![vec![Q8SuperBlock256::default(); bi / 256]; 4];
        let mut out4 = vec![vec![0.0f32; bh]; 4];
        let mut mr4: Vec<&mut [Q8SuperBlock256]> = mid4.iter_mut().map(|v| v.as_mut_slice()).collect();
        let mut or4: Vec<&mut [f32]> = out4.iter_mut().map(|v| v.as_mut_slice()).collect();

        let iters = 16usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
                &big_q4, &disp, FusedTokenBatch { m_width: 1, token_mask: 1, x_blocks_per_token: &x4[..1] },
                &mut mr4[..1], &mut or4[..1],
            ).unwrap();
        }
        let us_m1 = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
                &big_q4, &disp, FusedTokenBatch { m_width: 4, token_mask: 0x0F, x_blocks_per_token: &x4 },
                &mut mr4, &mut or4,
            ).unwrap();
        }
        let us_m4_per_tok = (t1.elapsed().as_secs_f64() * 1e6 / iters as f64) / 4.0;
        eprintln!(
            "[W3A-BENCH] IQ4_XS 2048x512 fused: M=1 {us_m1:.1} us/expert | M=4 {us_m4_per_tok:.1} us/expert/tok"
        );
        assert!(us_m1 > 0.0 && us_m4_per_tok > 0.0);
    }
}
