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

pub use crate::simd_q4_types::{
    decode_f16_mant_exp, decode_f32_mant_exp, q24_40_term_from_decoded_f16_i64,
    q24_40_term_from_f16_pair, q24_40_term_from_int_dot, q4_packed_row_bytes, q4_superblock_bytes,
    quantize_f32_slice_to_q8_sb_into, scale_i128_to_q24_40_clamped, Q8SuperBlock256, F16_ONE_BITS,
};

use daehan_contract::{
    WeightQuantKind, IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS,
};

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
