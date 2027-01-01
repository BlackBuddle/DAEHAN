// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical `ColdExpertQ4FfnHeader` (`"Q4FF"`) packing and zero-allocation single-/multi-token
//! SwiGLU FFN evaluators.

use daehan_contract::{
    crc32c, validate_cold_expert_q4_ffn_slice, ColdExpertQ4FfnHeader, WeightQuantKind,
    COLD_EXPERT_Q4_FFN_HEADER_SIZE, COLD_EXPERT_Q4_FFN_MAGIC, Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::{quantize_row_symmetric_i8, vq165_swiglu_elem_f32};

use crate::simd_avx2::SimdLutBackend;

use super::dispatcher::{weakest_backend, Q4SimdDispatcher};
use crate::simd_q4_types::{
    q4_superblock_bytes, quantize_f32_slice_to_q8_sb_into, Q8SuperBlock256, F16_ONE_BITS,
};
use super::iq4xs::iq4_xs_quantize_block_256;
use super::q4k::q4_k_quantize_block_256;

fn q4_quantize_rows_local(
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
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| "Q4 matrix element count overflow".to_owned())?;
    if weights_f32.len() < expected {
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
                    let dst_blk: &mut [u8; daehan_contract::IQ4_XS_SUPERBLOCK_BYTES] =
                        (&mut dst_row[b * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES
                            ..(b + 1) * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES])
                            .try_into()
                            .unwrap();
                    iq4_xs_quantize_block_256(src_blk, dst_blk);
                }
                WeightQuantKind::Q4K => {
                    let dst_blk: &mut [u8; daehan_contract::Q4_K_SUPERBLOCK_BYTES] =
                        (&mut dst_row[b * daehan_contract::Q4_K_SUPERBLOCK_BYTES
                            ..(b + 1) * daehan_contract::Q4_K_SUPERBLOCK_BYTES])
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

/// Pack a single MoE SwiGLU expert `(gate_w[I×H], up_w[I×H], down_w[H×I])` into canonical
/// `64 B`-aligned `ColdExpertQ4FfnHeader` (`"Q4FF"`) format (`IQ4_XS` = `1,677,376 B` / `40` slots
/// per `64 MiB` chunk; `Q4_K` = `1,775,680 B` / `37` slots per `64 MiB` chunk for `2048×512`).
///
/// Returns `(payload_bytes, payload_crc32c)`.
pub fn pack_cold_expert_q4_ffn(
    hidden_dim: u32,
    intermediate_dim: u32,
    quant: WeightQuantKind,
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
) -> Result<(Vec<u8>, u32), String> {
    let hdr = ColdExpertQ4FfnHeader::canonical_layout(hidden_dim, intermediate_dim, quant)
        .map_err(|e| format!("ColdExpertQ4FfnHeader layout error: {e}"))?;
    let h = hidden_dim as usize;
    let i_dim = intermediate_dim as usize;
    let total_bytes = hdr.total_payload_bytes as usize;
    let mut buf = vec![0u8; total_bytes];

    buf[..COLD_EXPERT_Q4_FFN_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());

    let sb = q4_superblock_bytes(quant).ok_or_else(|| format!("unsupported Q4 quant {quant:?}"))?;
    let gu_blocks_len = i_dim * (h / Q4_SUPERBLOCK_WEIGHTS) * sb;
    let dn_blocks_len = h * (i_dim / Q4_SUPERBLOCK_WEIGHTS) * sb;

    let g_off = hdr.gate_blocks_offset as usize;
    let u_off = hdr.up_blocks_offset as usize;
    let d_off = hdr.down_blocks_offset as usize;

    q4_quantize_rows_local(gate_w, i_dim, h, quant, &mut buf[g_off..g_off + gu_blocks_len])?;
    q4_quantize_rows_local(up_w, i_dim, h, quant, &mut buf[u_off..u_off + gu_blocks_len])?;
    q4_quantize_rows_local(down_w, h, i_dim, quant, &mut buf[d_off..d_off + dn_blocks_len])?;

    // Unit f16 row scales (`1.0 = 0x3C00`) since IQ4_XS / Q4_K carry per-superblock `d` scales.
    let one_le = F16_ONE_BITS.to_le_bytes();
    let gs_off = hdr.gate_row_scales_f16_offset as usize;
    let us_off = hdr.up_row_scales_f16_offset as usize;
    let ds_off = hdr.down_row_scales_f16_offset as usize;
    for r in 0..i_dim {
        buf[gs_off + r * 2..gs_off + r * 2 + 2].copy_from_slice(&one_le);
        buf[us_off + r * 2..us_off + r * 2 + 2].copy_from_slice(&one_le);
    }
    for r in 0..h {
        buf[ds_off + r * 2..ds_off + r * 2 + 2].copy_from_slice(&one_le);
    }

    validate_cold_expert_q4_ffn_slice(&buf, hidden_dim, intermediate_dim)
        .map_err(|e| format!("Q4FF self-validation failed: {e}"))?;
    let crc = crc32c(&buf);
    Ok((buf, crc))
}

/// Pack pre-quantized `IQ4_XS` or `Q4_K` matrix byte buffers directly into canonical `Q4FF` format
/// without re-quantization (zero quality loss for GGUF -> native transcode).
pub fn pack_cold_expert_q4_ffn_prequantized(
    hidden_dim: u32,
    intermediate_dim: u32,
    quant: WeightQuantKind,
    gate_blocks: &[u8],
    up_blocks: &[u8],
    down_blocks: &[u8],
) -> Result<(Vec<u8>, u32), String> {
    let hdr = ColdExpertQ4FfnHeader::canonical_layout(hidden_dim, intermediate_dim, quant)
        .map_err(|e| format!("ColdExpertQ4FfnHeader layout error: {e}"))?;
    let h = hidden_dim as usize;
    let i_dim = intermediate_dim as usize;
    let sb = q4_superblock_bytes(quant).ok_or_else(|| format!("unsupported Q4 quant {quant:?}"))?;
    let gu_blocks_len = i_dim * (h / Q4_SUPERBLOCK_WEIGHTS) * sb;
    let dn_blocks_len = h * (i_dim / Q4_SUPERBLOCK_WEIGHTS) * sb;
    if gate_blocks.len() != gu_blocks_len
        || up_blocks.len() != gu_blocks_len
        || down_blocks.len() != dn_blocks_len
    {
        return Err(format!(
            "prequantized Q4FF block length mismatch (gate={}, up={}, down={}, expected gu={gu_blocks_len}, dn={dn_blocks_len})",
            gate_blocks.len(),
            up_blocks.len(),
            down_blocks.len()
        ));
    }

    let mut buf = vec![0u8; hdr.total_payload_bytes as usize];
    buf[..COLD_EXPERT_Q4_FFN_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());

    let g_off = hdr.gate_blocks_offset as usize;
    let u_off = hdr.up_blocks_offset as usize;
    let d_off = hdr.down_blocks_offset as usize;
    buf[g_off..g_off + gu_blocks_len].copy_from_slice(gate_blocks);
    buf[u_off..u_off + gu_blocks_len].copy_from_slice(up_blocks);
    buf[d_off..d_off + dn_blocks_len].copy_from_slice(down_blocks);

    let one_le = F16_ONE_BITS.to_le_bytes();
    let gs_off = hdr.gate_row_scales_f16_offset as usize;
    let us_off = hdr.up_row_scales_f16_offset as usize;
    let ds_off = hdr.down_row_scales_f16_offset as usize;
    for r in 0..i_dim {
        buf[gs_off + r * 2..gs_off + r * 2 + 2].copy_from_slice(&one_le);
        buf[us_off + r * 2..us_off + r * 2 + 2].copy_from_slice(&one_le);
    }
    for r in 0..h {
        buf[ds_off + r * 2..ds_off + r * 2 + 2].copy_from_slice(&one_le);
    }

    validate_cold_expert_q4_ffn_slice(&buf, hidden_dim, intermediate_dim)
        .map_err(|e| format!("prequantized Q4FF self-validation failed: {e}"))?;
    let crc = crc32c(&buf);
    Ok((buf, crc))
}

/// Fast zero-allocation check whether `cold_slice` carries a `Q4FF` (`IQ4_XS`/`Q4_K`) header.
#[inline]
#[must_use]
pub fn is_cold_expert_q4_ffn_slice(cold_slice: &[u8]) -> bool {
    cold_slice.len() >= COLD_EXPERT_Q4_FFN_HEADER_SIZE
        && cold_slice[0..4] == COLD_EXPERT_Q4_FFN_MAGIC
}

/// Decode and validate a `ColdExpertQ4FfnHeader` from `cold_slice` (`0 B` heap allocation).
pub fn decode_cold_expert_q4_header(cold_slice: &[u8]) -> Result<ColdExpertQ4FfnHeader, String> {
    if cold_slice.len() < COLD_EXPERT_Q4_FFN_HEADER_SIZE {
        return Err("Q4FF cold expert slice shorter than 64B header".to_owned());
    }
    let hdr_bytes: [u8; COLD_EXPERT_Q4_FFN_HEADER_SIZE] = cold_slice
        [..COLD_EXPERT_Q4_FFN_HEADER_SIZE]
        .try_into()
        .unwrap();
    let hdr = ColdExpertQ4FfnHeader::from_le_bytes(&hdr_bytes);
    validate_cold_expert_q4_ffn_slice(cold_slice, hdr.hidden_dim, hdr.intermediate_dim)
        .map_err(|e| format!("invalid Q4FF cold expert slice: {e}"))?;
    Ok(hdr)
}

/// Zero-allocation single-token `Q4FF` (`IQ4_XS` / `Q4_K`) SwiGLU FFN evaluation using bit-exact
/// `Q24.40` (`i64`) integer dot products.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_q4_ffn_slice(
    cold_slice: &[u8],
    dispatcher: &Q4SimdDispatcher,
    act_i8: &[i8],
    act_scale: f32,
    scratch_gate: &mut [f32],
    scratch_up: &mut [f32],
    scratch_act_i8: &mut [i8],
    out_f32: &mut [f32],
) -> Result<SimdLutBackend, String> {
    let hdr = decode_cold_expert_q4_header(cold_slice)?;
    let quant = hdr
        .weight_quant_kind()
        .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    if act_i8.len() < h
        || scratch_gate.len() < i_dim
        || scratch_up.len() < i_dim
        || scratch_act_i8.len() < i_dim
        || out_f32.len() < h
    {
        return Err("Q4FF evaluation scratch buffer too small".to_owned());
    }

    let bg = eval_cold_q4_rows_range(
        cold_slice,
        quant,
        hdr.gate_blocks_offset,
        hdr.gate_row_scales_f16_offset,
        h,
        0,
        i_dim,
        dispatcher,
        act_i8,
        act_scale,
        &mut scratch_gate[..i_dim],
    );
    let bu = eval_cold_q4_rows_range(
        cold_slice,
        quant,
        hdr.up_blocks_offset,
        hdr.up_row_scales_f16_offset,
        h,
        0,
        i_dim,
        dispatcher,
        act_i8,
        act_scale,
        &mut scratch_up[..i_dim],
    );
    for r in 0..i_dim {
        scratch_gate[r] = vq165_swiglu_elem_f32(scratch_gate[r], scratch_up[r]);
    }
    let mid_scale = quantize_row_symmetric_i8(&scratch_gate[..i_dim], &mut scratch_act_i8[..i_dim]);
    let bd = eval_cold_q4_rows_range(
        cold_slice,
        quant,
        hdr.down_blocks_offset,
        hdr.down_row_scales_f16_offset,
        i_dim,
        0,
        h,
        dispatcher,
        &scratch_act_i8[..i_dim],
        mid_scale,
        &mut out_f32[..h],
    );
    Ok(weakest_backend(weakest_backend(bg, bu), bd))
}

/// Zero-allocation multi-token (`m_width in 1..=4`) union-batch `Q4FF` SwiGLU FFN evaluation.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_q4_ffn_slice_multi_token(
    cold_slice: &[u8],
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    scratch_gate: &mut [Vec<f32>; 4],
    scratch_up: &mut [Vec<f32>; 4],
    scratch_act_i8: &mut [Vec<i8>; 4],
    out_f32: &mut [Vec<f32>; 4],
) -> Result<SimdLutBackend, String> {
    let hdr = decode_cold_expert_q4_header(cold_slice)?;
    let quant = hdr
        .weight_quant_kind()
        .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    let m_cap = m_width.min(4);
    let mut weakest = SimdLutBackend::Avx512VbmiVnni;

    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        let bg = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            hdr.gate_blocks_offset,
            hdr.gate_row_scales_f16_offset,
            h,
            0,
            i_dim,
            dispatcher,
            act_i8_per_token[m],
            act_scale_per_token[m],
            &mut scratch_gate[m][..i_dim],
        );
        let bu = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            hdr.up_blocks_offset,
            hdr.up_row_scales_f16_offset,
            h,
            0,
            i_dim,
            dispatcher,
            act_i8_per_token[m],
            act_scale_per_token[m],
            &mut scratch_up[m][..i_dim],
        );
        for r in 0..i_dim {
            scratch_gate[m][r] = vq165_swiglu_elem_f32(scratch_gate[m][r], scratch_up[m][r]);
        }
        let mid_scale =
            quantize_row_symmetric_i8(&scratch_gate[m][..i_dim], &mut scratch_act_i8[m][..i_dim]);
        let bd = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            hdr.down_blocks_offset,
            hdr.down_row_scales_f16_offset,
            i_dim,
            0,
            h,
            dispatcher,
            &scratch_act_i8[m][..i_dim],
            mid_scale,
            &mut out_f32[m][..h],
        );
        weakest = weakest_backend(weakest, weakest_backend(weakest_backend(bg, bu), bd));
    }
    Ok(weakest)
}

/// Zero-allocation row-range evaluator `[row_start..row_end)` on one `Q4FF` matrix (`gate`/`up`/`down`).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    scales_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    act_i8: &[i8],
    act_scale: f32,
    out_f32: &mut [f32],
) -> SimdLutBackend {
    let b_off = blocks_offset as usize;
    let s_off = scales_offset as usize;
    if b_off >= cold_slice.len() || s_off > cold_slice.len() {
        return SimdLutBackend::ScalarFallback;
    }
    dispatcher.q4_gemv_rows_f32_into(
        quant,
        &cold_slice[b_off..],
        Some(&cold_slice[s_off..]),
        cols,
        row_start,
        row_end,
        act_i8,
        act_scale,
        out_f32,
    )
}

/// Zero-allocation multi-token (`m_width in 1..=4`) row-range evaluator on one `Q4FF` matrix.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range_multi_token(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    scales_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    out_per_token: &mut [Vec<f32>; 4],
) -> SimdLutBackend {
    let row_len = row_end.saturating_sub(row_start);
    let m_cap = m_width.min(4);
    let mut weakest = SimdLutBackend::Avx512VbmiVnni;
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        let b = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            blocks_offset,
            scales_offset,
            cols,
            row_start,
            row_end,
            dispatcher,
            act_i8_per_token[m],
            act_scale_per_token[m],
            &mut out_per_token[m][..row_len],
        );
        weakest = weakest_backend(weakest, b);
    }
    weakest
}

/// Zero-allocation row-range evaluator `[row_start..row_end)` on one `Q4FF` matrix using per-256
/// [`Q8SuperBlock256`] activations (`0 LSB` / `0 ULP` identical to GPU `Q4_2D` PTX kernels).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range_q8_sb(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    x_blocks: &[Q8SuperBlock256],
    out_f32: &mut [f32],
) -> SimdLutBackend {
    let b_off = blocks_offset as usize;
    if b_off >= cold_slice.len() {
        return SimdLutBackend::ScalarFallback;
    }
    dispatcher.q4_gemv_rows_q8_sb_f32_into(
        quant,
        &cold_slice[b_off..],
        cols,
        row_start,
        row_end,
        x_blocks,
        out_f32,
    )
}

/// Zero-allocation multi-token (`m_width in 1..=4`) row-range evaluator on one `Q4FF` matrix
/// using per-256 [`Q8SuperBlock256`] activations (`0 LSB` GPU parity, 1x weight read across all
/// active tokens, zero per-block atomics).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range_q8_sb_multi_token(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[Q8SuperBlock256]],
    out_per_token: &mut [Vec<f32>; 4],
) -> SimdLutBackend {
    let b_off = blocks_offset as usize;
    if b_off >= cold_slice.len() {
        return SimdLutBackend::ScalarFallback;
    }
    let [o0, o1, o2, o3] = out_per_token;
    let mut out_slices: [&mut [f32]; 4] = [
        o0.as_mut_slice(),
        o1.as_mut_slice(),
        o2.as_mut_slice(),
        o3.as_mut_slice(),
    ];
    dispatcher.q4_gemm_rows_q8_sb_multi_token_f32_into(
        quant,
        &cold_slice[b_off..],
        cols,
        row_start,
        row_end,
        m_width,
        token_mask,
        x_blocks_per_token,
        &mut out_slices,
    )
}

/// Zero-allocation multi-token (`m_width in 1..=4`) union-batch `Q4FF` SwiGLU FFN evaluation
/// using per-256 [`Q8SuperBlock256`] activations (`0 LSB` / `0 ULP` identical to GPU `Q4_2D` PTX,
/// reading `gate`, `up`, and `down` matrices ONCE across all active tokens).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_q4_ffn_slice_q8_sb_multi_token(
    cold_slice: &[u8],
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[Q8SuperBlock256]],
    scratch_gate: &mut [Vec<f32>; 4],
    scratch_up: &mut [Vec<f32>; 4],
    scratch_mid_q8: &mut [Vec<Q8SuperBlock256>; 4],
    out_f32: &mut [Vec<f32>; 4],
) -> Result<SimdLutBackend, String> {
    let hdr = decode_cold_expert_q4_header(cold_slice)?;
    let quant = hdr
        .weight_quant_kind()
        .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    let i_blocks = i_dim / Q4_SUPERBLOCK_WEIGHTS;
    let m_cap = m_width.min(4);
    if m_cap == 0 || (token_mask & ((1u8 << m_cap) - 1)) == 0 {
        return Ok(SimdLutBackend::Avx512VbmiVnni);
    }

    let bg = eval_cold_q4_rows_range_q8_sb_multi_token(
        cold_slice,
        quant,
        hdr.gate_blocks_offset,
        h,
        0,
        i_dim,
        dispatcher,
        m_cap,
        token_mask,
        x_blocks_per_token,
        scratch_gate,
    );
    let bu = eval_cold_q4_rows_range_q8_sb_multi_token(
        cold_slice,
        quant,
        hdr.up_blocks_offset,
        h,
        0,
        i_dim,
        dispatcher,
        m_cap,
        token_mask,
        x_blocks_per_token,
        scratch_up,
    );
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        for r in 0..i_dim {
            scratch_gate[m][r] = vq165_swiglu_elem_f32(scratch_gate[m][r], scratch_up[m][r]);
        }
        quantize_f32_slice_to_q8_sb_into(
            &scratch_gate[m][..i_dim],
            &mut scratch_mid_q8[m][..i_blocks],
        )?;
    }
    let mid_slices: [&[Q8SuperBlock256]; 4] = [
        scratch_mid_q8[0].as_slice(),
        scratch_mid_q8[1].as_slice(),
        scratch_mid_q8[2].as_slice(),
        scratch_mid_q8[3].as_slice(),
    ];
    let bd = eval_cold_q4_rows_range_q8_sb_multi_token(
        cold_slice,
        quant,
        hdr.down_blocks_offset,
        i_dim,
        0,
        h,
        dispatcher,
        m_cap,
        token_mask,
        &mid_slices[..m_cap],
        out_f32,
    );
    Ok(weakest_backend(weakest_backend(bg, bu), bd))
}
