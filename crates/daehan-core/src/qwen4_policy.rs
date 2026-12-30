// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure `U-A` Phase 1 policy & math core for `Qwen/Qwen4-35B-A3B` (`docs/INVARIANTS.md` Clauses 11–12):
//! 1. [`PleRamCachePolicy`]: bounded `<= min(2 GiB, 25% free RAM)` `W-TinyLFU` RAM cache policy
//!    with `NaN`/`Inf`/negative fail-closed zeroing and `16 MiB` sub-arena downward quantization.
//! 2. [`PleNgramHasher`]: exact HF `modeling_qwen4_moe.py` `SplitMix64` (`+0x9E3779B97F4A7C15`
//!    pre-mix) multiplier generator, EOS segment reset, and 16-head prime modular row mapping.
//! 3. [`Nf4G32Quantizer`]: `DHPLE001` `68 B/row` (`NF4_G32`) quantizer/dequantizer with strict
//!    IEEE-754 binary16 `[-65504, 65504]` row super-scale clamp and L2-optimal 4x4b subgroup search.
//! 4. [`qsa_selected_token_count`]: exact `QSA` (`budget = 2048`, `compress = 4`) KV count rule.
//! 5. [`HybridSamMtpGate`]: single-path dual `5x5` Online-Ridge `SAM + 1L MTP` lossless gate
//!    (`CONSEC_ZERO_BACKOFF_LIMIT = 2`, explicit `is_finite()` fail-closed `M = 1` on `NaN`/`Inf` & `alpha -> 0`).
//! 6. [`Hc4MixReference`]: 4-stream `HyperConnection` (`GemmaRMSNorm` `(1 + w)`, `/ 4` scaling,
//!    per-stream `alpha_c = 2 * sigmoid((W_inj[c] . normed) / 4)` injection).
//! 7. [`qwen4_dual_slot_deltanet_commit`]: dual-slot zero-copy `GatedDeltaNet` rollback mirror.
//!
//! Strictly `#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates.

use daehan_contract::{
    PLE_CANONICAL_ROWS_PER_SHARD, PLE_HEAD_DIM, PLE_NF4_CODEBOOK_F32, PLE_NF4_G32_ROW_BYTES,
    PLE_QWEN4_HEAD_OFFSETS, PLE_QWEN4_HEAD_VOCAB_SIZES, PLE_QWEN4_LAYER_MULTIPLIERS,
    PLE_TOTAL_HEADS,
};

use crate::general_90tps::q24_40_cross_tier_reduce;
use crate::safetensors::f16_le_to_f32;
use crate::speculation::{
    deltanet_sequential_s_state_cost_ms, expected_accepted_tokens_geometric_decay,
    sam_peak_prob_allows_draft, DEFAULT_MTP_DEPTH_DECAY_GAMMA, DEFAULT_SAM_DEPTH_DECAY_GAMMA,
    DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
};

// ============================================================================
// 1. Canonical Qwen4-35B-A3B & Clause 11/12 Constants
// ============================================================================

pub const QWEN4_VOCAB_SIZE: u64 = 248_320;
pub const QWEN4_EOS_TOKEN_ID: u64 = 248_044;
pub const QWEN4_HIDDEN_DIM: usize = 2048;
pub const QWEN4_HC_COUNT: usize = 4;
pub const QWEN4_HC_LOWRANK: usize = 256;
pub const QWEN4_NUM_LAYERS: usize = 40;
pub const QWEN4_TOP_K: usize = 8;

pub const PLE_NGRAM_SIZE: usize = 3;
pub const PLE_HEADS_PER_NGRAM: usize = 8;
pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = PLE_CANONICAL_ROWS_PER_SHARD as u64;
pub const PLE_PADDED_VOCAB_ROWS: u64 = (PLE_SHARDS as u64) * PLE_ROWS_PER_SHARD;

/// SplitMix64 Weyl increment added BEFORE Stafford-13 bit-mixing in HF `modeling_qwen4_moe.py`.
pub const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Clause 11 hard `2.00 GiB` PLE RAM cache cap (`MiB`).
pub const PLE_MAX_CACHE_CAP_MIB: f64 = 2048.0;
/// `0 B` swap Linux emergency free-RAM reserve (`MiB`).
pub const OS_EMERGENCY_RESERVE_MIB: f64 = 512.0;
/// Downward quantization granularity for PLE RAM sub-arenas (`16 MiB`).
pub const PLE_SUBARENA_QUANT_MIB: f64 = 16.0;
/// Packed `NF4_G32` RAM cache slot footprint (`68 B` payload + `8 B` metadata = `76 B/slot`).
pub const PLE_CACHE_SLOT_BYTES: usize = 76;

/// Strict IEEE-754 binary16 maximum finite magnitude (`65504.0`).
pub const FP16_MAX_F64: f64 = 65_504.0;
pub const FP16_MAX_F32: f32 = 65_504.0;

/// Exact 16-entry NormalFloat4 (`NF4`, Dettmers et al. NeurIPS 2023) codebook in `f64`.
pub const NF4_CODEBOOK_F64: [f64; 16] = [
    -1.0,
    -0.696_192_800_998_687_7,
    -0.525_073_051_452_636_7,
    -0.394_917_488_098_144_53,
    -0.284_441_381_692_886_35,
    -0.184_773_430_228_233_34,
    -0.091_050_036_251_544_95,
    0.0,
    0.079_580_299_556_255_34,
    0.160_930_201_411_247_25,
    0.246_112_301_945_686_34,
    0.337_915_241_718_292_24,
    0.440_709_829_330_444_34,
    0.562_617_003_917_694_1,
    0.722_956_836_223_602_3,
    1.0,
];

pub const QSA_INDEXER_BUDGET: usize = 2048;
pub const QSA_COMPRESS_RATIO: usize = 4;

/// Unified consecutive-zero-acceptance backoff limit for single-path [`HybridSamMtpGate`].
pub const CONSEC_ZERO_BACKOFF_LIMIT: u32 = 2;
/// Calibrated reference workstation `C2_shortlist_16k_draft_mtp` draft cost (`0.74 ms` body + `0.12 ms` 16K lm_head).
pub const MTP_1L_SHORTLIST_16K_DRAFT_MS: f64 = 0.86;
/// Zero-weight `SAM` prefix lookup cost (`ms`).
pub const SAM_DRAFT_MS: f64 = 0.002;
/// Default per-step WCET guard (`ms`).
pub const QWEN4_STEP_WCET_MS: f64 = 28.0;

#[inline]
fn qf32(x: f64) -> f64 {
    f64::from(x as f32)
}

// ============================================================================
// 2. Clause 11 — PleRamCachePolicy (Bounded <= min(2 GiB, 25% free RAM) W-TinyLFU)
// ============================================================================

/// Result of evaluating [`PleRamCachePolicy::compute_budget`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleRamBudgetDecision {
    pub free_ram_mib: f64,
    pub budget_mib: f64,
    pub max_cached_rows: usize,
    pub ram_pressure: bool,
}

/// Pure Clause 11 PLE RAM cache sizing and `W-TinyLFU` eviction policy (`0` I/O, fail-closed).
pub struct PleRamCachePolicy;

impl PleRamCachePolicy {
    /// Compute bounded PLE RAM cache budget `<= min(2 GiB, 25% free RAM)` quantized downward
    /// to `16 MiB` sub-arenas. Fail-closed to `(0.0, 0.0, 0, true)` on `NaN`, `Inf`, or negative inputs.
    #[must_use]
    pub fn compute_budget(
        ram_total_mib: f64,
        fixed_rss_mib: f64,
        desktop_extra_mib: f64,
    ) -> PleRamBudgetDecision {
        if !ram_total_mib.is_finite()
            || !fixed_rss_mib.is_finite()
            || !desktop_extra_mib.is_finite()
            || ram_total_mib <= 0.0
            || fixed_rss_mib < 0.0
            || desktop_extra_mib < 0.0
        {
            return PleRamBudgetDecision {
                free_ram_mib: 0.0,
                budget_mib: 0.0,
                max_cached_rows: 0,
                ram_pressure: true,
            };
        }

        let free_mib = (ram_total_mib - fixed_rss_mib - desktop_extra_mib).max(0.0);
        if free_mib < OS_EMERGENCY_RESERVE_MIB {
            return PleRamBudgetDecision {
                free_ram_mib: free_mib,
                budget_mib: 0.0,
                max_cached_rows: 0,
                ram_pressure: true,
            };
        }

        let raw_cap_mib = PLE_MAX_CACHE_CAP_MIB.min(0.25 * free_mib);
        let sub_arenas = (raw_cap_mib / PLE_SUBARENA_QUANT_MIB).floor();
        let mut budget_mib = sub_arenas * PLE_SUBARENA_QUANT_MIB;
        if free_mib - budget_mib < OS_EMERGENCY_RESERVE_MIB {
            let safe_sub =
                ((free_mib - OS_EMERGENCY_RESERVE_MIB) / PLE_SUBARENA_QUANT_MIB).floor();
            budget_mib = (safe_sub * PLE_SUBARENA_QUANT_MIB).max(0.0);
        }
        let max_rows = ((budget_mib * 1024.0 * 1024.0) / (PLE_CACHE_SLOT_BYTES as f64)).floor()
            as usize;
        let ram_pressure = free_mib < 2048.0;

        PleRamBudgetDecision {
            free_ram_mib: free_mib,
            budget_mib,
            max_cached_rows: max_rows,
            ram_pressure,
        }
    }

    /// Execute one `W-TinyLFU` periodic `>>= 1` aging step (when `do_window_shift` is `true`)
    /// and evaluate strict admission (`!cache_full || candidate_freq > victim_freq`).
    #[must_use]
    pub fn wtinylfu_step(
        counters: &mut [u16],
        candidate_freq: u16,
        victim_freq: u16,
        cache_full: bool,
        do_window_shift: bool,
    ) -> bool {
        if do_window_shift {
            for c in counters.iter_mut() {
                *c >>= 1;
            }
        }
        if !cache_full {
            return true;
        }
        candidate_freq > victim_freq
    }
}

// ============================================================================
// 3. Clause 11 — PleNgramHasher (Exact SplitMix64 +gamma + 16 Primes + EOS Reset)
// ============================================================================

/// Exact HF `modeling_qwen4_moe.py` `SplitMix64` step: adds `SPLITMIX64_GAMMA` BEFORE mixing.
#[inline]
#[must_use]
pub const fn splitmix64_step(state: u64) -> u64 {
    let s = state.wrapping_add(SPLITMIX64_GAMMA);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Reproduce byte-exact `Qwen4-35B-A3B` `ple_embedding.layer_multipliers` (`I64 [3]`).
#[must_use]
pub const fn build_ple_layer_multipliers(layer_index: u64, base_seed: u64) -> [u64; 3] {
    let max_long: u64 = (1u64 << 63) - 1;
    let half_bound: u64 = (max_long / QWEN4_VOCAB_SIZE) / 2;
    let seed0 = base_seed.wrapping_add(10_007u64.wrapping_mul(layer_index));
    let mut out = [0u64; 3];
    let mut p = 0u64;
    while p < 3 {
        let st = seed0.wrapping_add(SPLITMIX64_GAMMA.wrapping_mul(p + 1));
        let rnd = splitmix64_step(st);
        out[p as usize] = 2u64.wrapping_mul(rnd % half_bound).wrapping_add(1);
        p += 1;
    }
    out
}

/// Resolved PLE table coordinates for one of the `16` hashed n-gram heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleNgramRowCoord {
    pub global_row: u64,
    pub shard_id: u32,
    pub local_row: u32,
}

/// Deterministic zero-allocation `Qwen4` 16-head (`8` bigram + `8` trigram) `SplitMix64` PLE hasher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleNgramHasher {
    pub eos_token_id: u64,
    pub rows_per_shard: u64,
    pub layer_multipliers: [u64; 3],
    pub head_vocab_sizes: [u64; PLE_TOTAL_HEADS],
    pub head_offsets: [u64; PLE_TOTAL_HEADS],
}

impl Default for PleNgramHasher {
    fn default() -> Self {
        Self::qwen4_canonical()
    }
}

impl PleNgramHasher {
    /// Canonical `Qwen/Qwen4-35B-A3B` `layers.1.ple` (`layer_index = 0`, `seed = 1234`) hasher.
    #[must_use]
    pub const fn qwen4_canonical() -> Self {
        Self {
            eos_token_id: QWEN4_EOS_TOKEN_ID,
            rows_per_shard: PLE_ROWS_PER_SHARD,
            layer_multipliers: PLE_QWEN4_LAYER_MULTIPLIERS,
            head_vocab_sizes: PLE_QWEN4_HEAD_VOCAB_SIZES,
            head_offsets: PLE_QWEN4_HEAD_OFFSETS,
        }
    }

    /// Compute all `16` (`8` bigram + `8` trigram) PLE row coordinates for token `w_curr`
    /// with EOS-aware segment reset (`0 B` heap allocation).
    #[must_use]
    pub const fn hash_token_16(
        &self,
        w_curr: u64,
        w_prev1: u64,
        w_prev2: u64,
        pos_in_segment: usize,
    ) -> [PleNgramRowCoord; PLE_TOTAL_HEADS] {
        let eos = self.eos_token_id;
        let t0 = if w_curr == eos { eos } else { w_curr };
        let t1 = if pos_in_segment < 1 || w_prev1 == eos {
            eos
        } else {
            w_prev1
        };
        let t2 = if pos_in_segment < 2 || w_prev1 == eos || w_prev2 == eos {
            eos
        } else {
            w_prev2
        };

        let m0 = self.layer_multipliers[0];
        let m1 = self.layer_multipliers[1];
        let m2 = self.layer_multipliers[2];

        let mix_bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let mix_trigram = mix_bigram ^ t2.wrapping_mul(m2);

        let rps = if self.rows_per_shard == 0 {
            1
        } else {
            self.rows_per_shard
        };

        let mut out = [PleNgramRowCoord {
            global_row: 0,
            shard_id: 0,
            local_row: 0,
        }; PLE_TOTAL_HEADS];

        let mut h = 0usize;
        while h < PLE_TOTAL_HEADS {
            let mixed = if h < PLE_HEADS_PER_NGRAM {
                mix_bigram
            } else {
                mix_trigram
            };
            let prime = if self.head_vocab_sizes[h] == 0 {
                1
            } else {
                self.head_vocab_sizes[h]
            };
            let global_row = self.head_offsets[h].wrapping_add(mixed % prime);
            let shard_id = (global_row / rps) as u32;
            let local_row = (global_row % rps) as u32;
            out[h] = PleNgramRowCoord {
                global_row,
                shard_id,
                local_row,
            };
            h += 1;
        }
        out
    }
}

// ============================================================================
// 4. Clause 11 — Nf4G32Quantizer (68 B/row, FP16 [-65504, 65504] Safe Clamp)
// ============================================================================

/// Convert finite `f64` clamped to `[-65504.0, 65504.0]` into IEEE-754 binary16 bits
/// (round-to-nearest-even, zero overflow/Inf/NaN).
#[must_use]
pub fn f64_to_f16_clamped_bits(val: f64) -> u16 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.clamp(-FP16_MAX_F64, FP16_MAX_F64) as f32;
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        // Max finite FP16 = 0x7BFF (65504.0)
        return sign | 0x7BFF;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        // Subnormal binary16
        let mant = (frac | 0x0080_0000) as u32;
        let shift = (14 - half_exp) as u32;
        let half_mant = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    let half_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    let rounded_frac = if rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) != 0) {
        half_frac + 1
    } else {
        half_frac
    };
    if rounded_frac == 0x0400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded_frac as u16)
}

/// Pure `DHPLE001` `NF4_G32` (`68 B/row`: 64 B packed 4-bit indices + 2 B FP16 row super-scale +
/// 2 B 4x4b subgroup scales) quantizer and zero-allocation dequantizer.
pub struct Nf4G32Quantizer;

impl Nf4G32Quantizer {
    /// Quantize a `128`-dim `f32` PLE row into `68 B` packed `NF4_G32` bytes using offline
    /// L2-optimal subgroup scale search (`m_q in 1..=15`) and strict `FP16 [-65504, 65504]` clamping.
    ///
    /// Returns cosine reconstruction error `1.0 - cos_sim` (`0.0` for zero or non-finite inputs).
    #[must_use]
    pub fn quantize_row_128(
        vec128: &[f32; PLE_HEAD_DIM],
        out_packed: &mut [u8; PLE_NF4_G32_ROW_BYTES],
    ) -> f64 {
        out_packed.fill(0);
        let mut vals = [0.0f64; PLE_HEAD_DIM];
        let mut raw_amax = 0.0f64;
        for (dst, &v) in vals.iter_mut().zip(vec128.iter()) {
            let fv = f64::from(v);
            if !fv.is_finite() {
                return 0.0;
            }
            *dst = fv;
            let a = fv.abs();
            if a > raw_amax {
                raw_amax = a;
            }
        }
        if !raw_amax.is_finite() || raw_amax <= 1e-12 {
            return 0.0;
        }

        let clamped_scale = (raw_amax / 15.0).clamp(-FP16_MAX_F64, FP16_MAX_F64);
        let super_bits = f64_to_f16_clamped_bits(clamped_scale);
        let mut super_scale = f64::from(f16_le_to_f32(super_bits.to_le_bytes()));
        if super_scale <= 0.0 || !super_scale.is_finite() {
            let min_pos_bits = f64_to_f16_clamped_bits(clamped_scale.max(6.0e-8));
            super_scale = f64::from(f16_le_to_f32(min_pos_bits.to_le_bytes())).max(1e-12);
            out_packed[64..66].copy_from_slice(&min_pos_bits.to_le_bytes());
        } else {
            out_packed[64..66].copy_from_slice(&super_bits.to_le_bytes());
        }

        let mut recon = [0.0f64; PLE_HEAD_DIM];
        let mut sub_scales_4 = [0u8; 4];

        for g in 0..4usize {
            let g_start = g * 32;
            let grp = &vals[g_start..g_start + 32];
            let mut g_amax = 0.0f64;
            for &v in grp {
                let a = v.abs();
                if a > g_amax {
                    g_amax = a;
                }
            }
            if !g_amax.is_finite() || g_amax <= 1e-12 {
                // Leave group nibbles at 7 (0.0) and subgroup scale = 0
                for j in 0..16usize {
                    out_packed[g * 16 + j] = (7u8) | (7u8 << 4);
                }
                sub_scales_4[g] = 0;
                continue;
            }

            let inv_g = 1.0 / g_amax;
            let mut best_err = f64::INFINITY;
            let mut best_mq: u8 = 1;
            let mut best_idx = [7u8; 32];
            let mut best_recon = [0.0f64; 32];

            for m_q in 1u8..=15u8 {
                let eff_s = super_scale * f64::from(m_q);
                let mut cand_idx = [0u8; 32];
                let mut cand_recon = [0.0f64; 32];
                let mut sq_err = 0.0f64;
                for (k, &v) in grp.iter().enumerate() {
                    let norm_v = (v / eff_s).clamp(-1.0, 1.0);
                    let mut best_c_idx = 0usize;
                    let mut best_d = f64::INFINITY;
                    for (ci, &c_val) in NF4_CODEBOOK_F64.iter().enumerate() {
                        let d_c = (norm_v - c_val).abs();
                        if d_c < best_d {
                            best_d = d_c;
                            best_c_idx = ci;
                        }
                    }
                    let rv = NF4_CODEBOOK_F64[best_c_idx] * eff_s;
                    cand_idx[k] = best_c_idx as u8;
                    cand_recon[k] = rv;
                    let diff_scaled = (v - rv) * inv_g;
                    sq_err += diff_scaled * diff_scaled;
                }
                if sq_err < best_err {
                    best_err = sq_err;
                    best_mq = m_q;
                    best_idx = cand_idx;
                    best_recon = cand_recon;
                }
            }

            sub_scales_4[g] = best_mq;
            for j in 0..16usize {
                let lo = best_idx[2 * j] & 0x0F;
                let hi = best_idx[2 * j + 1] & 0x0F;
                out_packed[g * 16 + j] = lo | (hi << 4);
            }
            recon[g_start..g_start + 32].copy_from_slice(&best_recon);
        }

        out_packed[66] = (sub_scales_4[0] & 0x0F) | ((sub_scales_4[1] & 0x0F) << 4);
        out_packed[67] = (sub_scales_4[2] & 0x0F) | ((sub_scales_4[3] & 0x0F) << 4);

        let mut recon_amax = 0.0f64;
        for &b in &recon {
            let a = b.abs();
            if a > recon_amax {
                recon_amax = a;
            }
        }
        if !recon_amax.is_finite() || recon_amax <= 1e-12 {
            return 0.0;
        }
        let inv_a = 1.0 / raw_amax;
        let inv_b = 1.0 / recon_amax;
        let mut dot = 0.0f64;
        let mut na_sq = 0.0f64;
        let mut nb_sq = 0.0f64;
        for (&a, &b) in vals.iter().zip(recon.iter()) {
            let sa = a * inv_a;
            let sb = b * inv_b;
            dot += sa * sb;
            na_sq += sa * sa;
            nb_sq += sb * sb;
        }
        let na = na_sq.sqrt();
        let nb = nb_sq.sqrt();
        if na <= 1e-12 || nb <= 1e-12 || !dot.is_finite() || !na.is_finite() || !nb.is_finite() {
            return 0.0;
        }
        let cos_sim = (dot / (na * nb)).clamp(-1.0, 1.0);
        (1.0 - cos_sim).max(0.0)
    }

    /// Zero-allocation hot-loop dequantization of one `68 B` `NF4_G32` row into `out[0..128]`.
    #[inline]
    pub fn dequantize_row_128(
        packed: &[u8; PLE_NF4_G32_ROW_BYTES],
        codebook: &[f32; 16],
        out: &mut [f32; PLE_HEAD_DIM],
    ) {
        let super_scale = f16_le_to_f32([packed[64], packed[65]]);
        if !super_scale.is_finite() || super_scale == 0.0 {
            out.fill(0.0);
            return;
        }
        let sub_scales = [
            f32::from(packed[66] & 0x0F),
            f32::from((packed[66] >> 4) & 0x0F),
            f32::from(packed[67] & 0x0F),
            f32::from((packed[67] >> 4) & 0x0F),
        ];
        for g in 0..4usize {
            let eff_s = super_scale * sub_scales[g];
            let byte_base = g * 16;
            let out_base = g * 32;
            for j in 0..16usize {
                let byte = packed[byte_base + j];
                let lo = usize::from(byte & 0x0F);
                let hi = usize::from((byte >> 4) & 0x0F);
                out[out_base + 2 * j] = codebook[lo] * eff_s;
                out[out_base + 2 * j + 1] = codebook[hi] * eff_s;
            }
        }
    }

    /// Convenience zero-allocation dequantization using [`PLE_NF4_CODEBOOK_F32`].
    #[inline]
    pub fn dequantize_row_128_default(
        packed: &[u8; PLE_NF4_G32_ROW_BYTES],
        out: &mut [f32; PLE_HEAD_DIM],
    ) {
        Self::dequantize_row_128(packed, &PLE_NF4_CODEBOOK_F32, out);
    }
}

// ============================================================================
// 5. Clause 12 — QSA Bounded KV Selection Policy
// ============================================================================

/// Exact `Qwen4` `QSA` selected KV token count: exact-full for `L <= 2051`, bounded `<= 2051` up to `1M`.
#[inline]
#[must_use]
pub const fn qsa_selected_token_count(
    seq_len: usize,
    budget: usize,
    compress_ratio: usize,
    include_tail: bool,
) -> usize {
    if seq_len == 0 || compress_ratio == 0 {
        return 0;
    }
    let complete_groups = seq_len / compress_ratio;
    let budget_groups = budget / compress_ratio;
    let selected_groups = if budget_groups < complete_groups {
        budget_groups
    } else {
        complete_groups
    };
    let tail = if include_tail {
        seq_len % compress_ratio
    } else {
        0
    };
    selected_groups * compress_ratio + tail
}

// ============================================================================
// 6. Clause 12 — Single-Path HybridSamMtpGate (Dual 5x5 Online-Ridge RLS)
// ============================================================================

/// Discrete speculation drafter mode chosen by [`HybridSamMtpGate`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecDraftMode {
    None = 0,
    Sam = 1,
    Mtp = 2,
}

impl SpecDraftMode {
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// Calibrated reference workstation `Qwen4-35B-A3B` 40-layer verification step latency (`ms`).
///
/// Fail-closed to `(M = 1, h_gpu = 0.0, ple_net_ms = 0.15)` BEFORE any clamp on `NaN`/`Inf`.
#[must_use]
pub fn estimate_qwen4_verify_step_ms(
    m_width: usize,
    h_gpu: f64,
    ple_net_ms: f64,
    quantize_f32: bool,
) -> f64 {
    let (m_eff, mut hg, mut ple_eff) = if !h_gpu.is_finite() || !ple_net_ms.is_finite() {
        (1usize, 0.0f64, 0.15f64)
    } else {
        (
            m_width.clamp(1, 4),
            h_gpu.clamp(0.0, 1.0),
            ple_net_ms.max(0.0),
        )
    };

    if quantize_f32 {
        hg = qf32(hg);
        ple_eff = qf32(ple_eff);
    }

    let m_minus_1 = (m_eff - 1) as f64;
    let spine_ms = 7.45 + 0.25 * m_minus_1 + 0.88 + 0.09 + ple_eff;
    let cold_per_tok = (QWEN4_TOP_K as f64) * (1.0 - hg);
    let distinct_cold_per_layer = if m_eff == 1 {
        cold_per_tok
    } else {
        cold_per_tok * (1.0 + 0.54 * m_minus_1)
    };
    let t_cold_expert = 0.0740;
    let cold_ms = (QWEN4_NUM_LAYERS as f64) * distinct_cold_per_layer * t_cold_expert;
    let gpu_moe_ms = (QWEN4_NUM_LAYERS as f64)
        * (0.0080 + (QWEN4_TOP_K as f64) * hg * 0.0046 * (1.0 + 0.12 * m_minus_1));

    if quantize_f32 {
        let gpu_terms = [spine_ms as f32, gpu_moe_ms as f32];
        let cpu_terms = [cold_ms as f32];
        match q24_40_cross_tier_reduce(&gpu_terms, &cpu_terms) {
            Ok((total_f32, _, _)) => f64::from(total_f32),
            Err(_) => qf32(spine_ms + cold_ms + gpu_moe_ms),
        }
    } else {
        spine_ms + cold_ms + gpu_moe_ms
    }
}

/// v3.4 calibrated verify step latency (`ms`) explicitly adding sequential `Gated DeltaNet`
/// `S`-state cost `+0.32 ms * (M - 1)` when `has_deltanet == true` (`U2-3`).
#[must_use]
pub fn estimate_qwen4_verify_step_ms_v34(
    m_width: usize,
    h_gpu: f64,
    ple_net_ms: f64,
    has_deltanet: bool,
    quantize_f32: bool,
) -> f64 {
    let base = estimate_qwen4_verify_step_ms(m_width, h_gpu, ple_net_ms, quantize_f32);
    let dn_cost = deltanet_sequential_s_state_cost_ms(m_width.clamp(1, 4), has_deltanet);
    if quantize_f32 {
        qf32(base + dn_cost)
    } else {
        base + dn_cost
    }
}

/// Pure `5x5` Recursive Least-Squares Ridge acceptance-rate predictor (`lambda = 8.0`, fail-closed).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4OnlineRidgePredictor {
    pub forgetting: f64,
    pub ridge_lambda: f64,
    pub w0: [f64; 5],
    pub w: [f64; 5],
    pub p_mat: [[f64; 5]; 5],
    pub alpha_ema: f64,
    pub consec_zero: u32,
    pub idle_steps: u32,
}

impl Qwen4OnlineRidgePredictor {
    #[must_use]
    pub fn new(init_weights: [f64; 5], forgetting: f64, ridge_lambda: f64) -> Self {
        let inv_l = 1.0 / ridge_lambda;
        let mut p_mat = [[0.0f64; 5]; 5];
        for (i, row) in p_mat.iter_mut().enumerate() {
            row[i] = inv_l;
        }
        Self {
            forgetting,
            ridge_lambda,
            w0: init_weights,
            w: init_weights,
            p_mat,
            alpha_ema: 0.68,
            consec_zero: 0,
            idle_steps: 0,
        }
    }

    pub fn tick_idle(&mut self) {
        if self.consec_zero > 0 {
            self.idle_steps = self.idle_steps.saturating_add(1);
            if self.idle_steps >= 8 {
                self.consec_zero = self.consec_zero.saturating_sub(1);
                self.idle_steps = 0;
            }
        }
    }

    #[must_use]
    pub fn is_healthy(&self) -> bool {
        if !self.alpha_ema.is_finite() {
            return false;
        }
        if self.w.iter().any(|v| !v.is_finite()) {
            return false;
        }
        self.p_mat.iter().all(|row| row.iter().all(|v| v.is_finite()))
    }

    #[must_use]
    pub fn predict(&self, feats: [f64; 5], quantize_f32: bool) -> f64 {
        if !self.is_healthy() || feats.iter().any(|f| !f.is_finite()) {
            return 0.0;
        }
        let blended = if quantize_f32 {
            let mut raw = 0.0f64;
            for i in 0..5 {
                raw = qf32(raw + qf32(qf32(self.w[i]) * qf32(feats[i])));
            }
            qf32(qf32(0.65 * raw) + qf32(0.35 * qf32(self.alpha_ema)))
        } else {
            let mut raw = 0.0f64;
            for i in 0..5 {
                raw += self.w[i] * feats[i];
            }
            0.65 * raw + 0.35 * self.alpha_ema
        };
        if !blended.is_finite() {
            return 0.0;
        }
        blended.clamp(0.0, 0.97)
    }

    pub fn update(
        &mut self,
        feats: [f64; 5],
        realized_alpha: f64,
        drafted_count: usize,
        accepted_drafts: usize,
        quantize_f32: bool,
    ) {
        if drafted_count == 0 {
            return;
        }
        if !self.is_healthy()
            || feats.iter().any(|f| !f.is_finite())
            || !realized_alpha.is_finite()
        {
            return;
        }
        let mut y = realized_alpha.clamp(0.0, 1.0);
        let mut feats_eff = feats;
        if quantize_f32 {
            y = qf32(y);
            for f in &mut feats_eff {
                *f = qf32(*f);
            }
        }

        if accepted_drafts == 0 {
            self.consec_zero = self.consec_zero.saturating_add(1);
            self.idle_steps = 0;
            self.alpha_ema = if quantize_f32 {
                qf32(0.68 * qf32(self.alpha_ema))
            } else {
                0.68 * self.alpha_ema
            };
        } else {
            self.consec_zero = 0;
            self.idle_steps = 0;
            self.alpha_ema = if quantize_f32 {
                qf32(qf32(0.78 * qf32(self.alpha_ema)) + qf32(0.22 * y))
            } else {
                0.78 * self.alpha_ema + 0.22 * y
            };
        }

        let mut px = [0.0f64; 5];
        let denom = if quantize_f32 {
            for i in 0..5 {
                let mut acc = 0.0f64;
                for j in 0..5 {
                    acc = qf32(acc + qf32(qf32(self.p_mat[i][j]) * feats_eff[j]));
                }
                px[i] = acc;
            }
            let mut quad = 0.0f64;
            for i in 0..5 {
                quad = qf32(quad + qf32(feats_eff[i] * px[i]));
            }
            qf32(qf32(self.forgetting) + quad)
        } else {
            for i in 0..5 {
                let mut acc = 0.0f64;
                for j in 0..5 {
                    acc += self.p_mat[i][j] * feats_eff[j];
                }
                px[i] = acc;
            }
            let mut quad = 0.0f64;
            for i in 0..5 {
                quad += feats_eff[i] * px[i];
            }
            self.forgetting + quad
        };

        if denom <= 1e-9 || !denom.is_finite() {
            return;
        }

        if quantize_f32 {
            let mut gain = [0.0f64; 5];
            let mut pred_w = 0.0f64;
            for i in 0..5 {
                gain[i] = qf32(px[i] / denom);
                pred_w = qf32(pred_w + qf32(qf32(self.w[i]) * feats_eff[i]));
            }
            let err = qf32(y - pred_w);
            for i in 0..5 {
                self.w[i] = qf32(qf32(self.w[i]) + qf32(gain[i] * err)).clamp(-2.0, 2.0);
            }
            let inv_f = qf32(1.0 / self.forgetting);
            let inv_l = qf32(1.0 / self.ridge_lambda);
            for i in 0..5 {
                for j in 0..5 {
                    let p0_ij = if i == j { inv_l } else { 0.0 };
                    let upd = qf32(qf32(qf32(self.p_mat[i][j]) - qf32(gain[i] * px[j])) * inv_f);
                    let val = qf32(qf32(0.96 * upd) + qf32(0.04 * p0_ij));
                    self.p_mat[i][j] = val.clamp(-10.0, 10.0);
                }
            }
        } else {
            let mut gain = [0.0f64; 5];
            let mut pred_w = 0.0f64;
            for i in 0..5 {
                gain[i] = px[i] / denom;
                pred_w += self.w[i] * feats_eff[i];
            }
            let err = y - pred_w;
            for i in 0..5 {
                self.w[i] = (self.w[i] + gain[i] * err).clamp(-2.0, 2.0);
            }
            let inv_f = 1.0 / self.forgetting;
            let inv_l = 1.0 / self.ridge_lambda;
            for i in 0..5 {
                for j in 0..5 {
                    let p0_ij = if i == j { inv_l } else { 0.0 };
                    let upd = (self.p_mat[i][j] - gain[i] * px[j]) * inv_f;
                    self.p_mat[i][j] = (0.96 * upd + 0.04 * p0_ij).clamp(-10.0, 10.0);
                }
            }
        }
    }
}

/// Deterministic decision returned by [`HybridSamMtpGate::select`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridGateDecision {
    pub mode: SpecDraftMode,
    pub m_width: usize,
    pub predicted_alpha: f64,
    pub est_ms_per_tok: f64,
}

/// Single-path Clause 12 Causal Online-Ridge `SAM + 1L MTP` Lossless Gate (`CONSEC_ZERO_BACKOFF_LIMIT = 2`).
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSamMtpGate {
    pub mtp_available: bool,
    pub mtp_draft_ms: f64,
    pub sam_rls: Qwen4OnlineRidgePredictor,
    pub mtp_rls: Qwen4OnlineRidgePredictor,
}

impl Default for HybridSamMtpGate {
    fn default() -> Self {
        Self::new(true, MTP_1L_SHORTLIST_16K_DRAFT_MS)
    }
}

impl HybridSamMtpGate {
    #[must_use]
    pub fn new(mtp_available: bool, mtp_draft_ms: f64) -> Self {
        Self {
            mtp_available,
            mtp_draft_ms,
            sam_rls: Qwen4OnlineRidgePredictor::new([0.04, 0.46, 0.36, 0.06, 0.04], 0.99, 8.0),
            mtp_rls: Qwen4OnlineRidgePredictor::new([0.10, 0.44, 0.34, 0.06, 0.04], 0.99, 8.0),
        }
    }

    /// Select `(mode, m_width, predicted_alpha, est_ms_per_tok)` via a single pure path.
    ///
    /// Fail-closed BEFORE any clamp: returns `(SpecDraftMode::None, 1, 0.0, conservative_m1_ms)`
    /// on any `NaN`/`Inf` input, unhealthy RLS state, VRAM pressure, or RAM pressure.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &self,
        suffix_len: f64,
        avail_sam_drafts: usize,
        top1_margin: f64,
        mtp_top1_conf: f64,
        h_gpu: f64,
        ple_hit_rate: f64,
        vram_pressure: bool,
        ram_pressure: bool,
        step_wcet_ms: f64,
        quantize_f32: bool,
    ) -> HybridGateDecision {
        if !suffix_len.is_finite()
            || !top1_margin.is_finite()
            || !mtp_top1_conf.is_finite()
            || !h_gpu.is_finite()
            || !ple_hit_rate.is_finite()
            || !step_wcet_ms.is_finite()
            || !self.mtp_draft_ms.is_finite()
            || !self.sam_rls.is_healthy()
            || !self.mtp_rls.is_healthy()
        {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: estimate_qwen4_verify_step_ms(1, 0.0, 0.15, quantize_f32),
            };
        }

        let suf_i = if suffix_len <= 0.0 {
            0usize
        } else {
            suffix_len as usize
        };
        let avail_i = avail_sam_drafts.min(3);
        let mut margin = top1_margin.clamp(0.0, 1.0);
        let mut m_conf = mtp_top1_conf.clamp(0.0, 1.0);
        let mut hg = h_gpu.clamp(0.0, 1.0);
        let mut ph = ple_hit_rate.clamp(0.0, 1.0);
        let mut wcet = step_wcet_ms;
        let mut mtp_dms = self.mtp_draft_ms.max(0.0);

        if quantize_f32 {
            margin = qf32(margin);
            m_conf = qf32(m_conf);
            hg = qf32(hg);
            ph = qf32(ph);
            wcet = qf32(wcet);
            mtp_dms = qf32(mtp_dms);
        }

        let ple_net = if quantize_f32 {
            qf32(0.055 + 0.065 * (1.0 - ph))
        } else {
            0.055 + 0.065 * (1.0 - ph)
        };
        let j_m1 = estimate_qwen4_verify_step_ms(1, hg, ple_net, quantize_f32);

        let sam_feats = [1.0, (suf_i.min(8) as f64) / 8.0, margin, hg, ph];
        let mtp_feats = [1.0, m_conf, margin, hg, ph];
        let alpha_sam = self.sam_rls.predict(sam_feats, quantize_f32);
        let alpha_mtp = self.mtp_rls.predict(mtp_feats, quantize_f32);

        if vram_pressure || ram_pressure || wcet <= 0.0 {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: j_m1,
            };
        }

        let cz_sam = self.sam_rls.consec_zero;
        let cz_mtp = self.mtp_rls.consec_zero;

        let mut best_mode = SpecDraftMode::None;
        let mut best_m = 1usize;
        let mut best_alpha = 0.0f64;
        // Require >= 2.5% net ROI improvement over M=1 to engage speculation
        let mut best_j = if quantize_f32 {
            qf32(j_m1 * 0.975)
        } else {
            j_m1 * 0.975
        };

        // Candidate A: Zero-weight SAM
        let min_sam_suf = if self.mtp_available && m_conf >= 0.55 {
            3
        } else {
            2
        };
        if suf_i >= min_sam_suf
            && avail_i >= 1
            && cz_sam < CONSEC_ZERO_BACKOFF_LIMIT
            && margin >= 0.22
        {
            let cand_ms: &[usize] = if avail_i < 3 || suf_i < 4 {
                &[2]
            } else {
                &[2, 4]
            };
            for &m_cand in cand_ms {
                let v_ms = estimate_qwen4_verify_step_ms(m_cand, hg, ple_net, quantize_f32);
                let step_cost = if quantize_f32 {
                    qf32(SAM_DRAFT_MS + v_ms)
                } else {
                    SAM_DRAFT_MS + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let mut exp_tau = 1.0f64;
                let mut a_pow = 1.0f64;
                for _ in 1..m_cand {
                    a_pow = if quantize_f32 {
                        qf32(a_pow * alpha_sam)
                    } else {
                        a_pow * alpha_sam
                    };
                    exp_tau = if quantize_f32 {
                        qf32(exp_tau + a_pow)
                    } else {
                        exp_tau + a_pow
                    };
                }
                let j_sam = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_sam < best_j {
                    best_j = j_sam;
                    best_mode = SpecDraftMode::Sam;
                    best_m = m_cand;
                    best_alpha = alpha_sam;
                }
            }
        }

        // Candidate B: 1L MTP (M in {2, 3})
        if self.mtp_available
            && cz_mtp < CONSEC_ZERO_BACKOFF_LIMIT
            && m_conf >= 0.36
            && margin >= 0.24
        {
            for m_cand in [2usize, 3usize] {
                if m_cand == 3 && m_conf < 0.66 {
                    continue;
                }
                let draft_cost = if quantize_f32 {
                    qf32(((m_cand - 1) as f64) * mtp_dms)
                } else {
                    ((m_cand - 1) as f64) * mtp_dms
                };
                let v_ms = estimate_qwen4_verify_step_ms(m_cand, hg, ple_net, quantize_f32);
                let step_cost = if quantize_f32 {
                    qf32(draft_cost + v_ms)
                } else {
                    draft_cost + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let mut exp_tau = 1.0f64;
                let mut a_pow = 1.0f64;
                for _ in 1..m_cand {
                    a_pow = if quantize_f32 {
                        qf32(a_pow * alpha_mtp)
                    } else {
                        a_pow * alpha_mtp
                    };
                    exp_tau = if quantize_f32 {
                        qf32(exp_tau + a_pow)
                    } else {
                        exp_tau + a_pow
                    };
                }
                let j_mtp = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_mtp < best_j {
                    best_j = j_mtp;
                    best_mode = SpecDraftMode::Mtp;
                    best_m = m_cand;
                    best_alpha = alpha_mtp;
                }
            }
        }

        if best_mode == SpecDraftMode::None {
            let fallback_alpha = (if suf_i >= 2 { alpha_sam } else { 0.0 }).max(alpha_mtp);
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: fallback_alpha,
                est_ms_per_tok: j_m1,
            };
        }
        HybridGateDecision {
            mode: best_mode,
            m_width: best_m,
            predicted_alpha: best_alpha,
            est_ms_per_tok: best_j,
        }
    }

    /// v3.4 `T >= 0` single-path `HybridSamMtpGate` selector (`U2-3`):
    /// - Recursive geometric `1L MTP` depth decay `alpha_j = alpha_0 * 0.78^j` (`M in {2, 3, 4}`).
    /// - Deterministic `SAM` decay `0.82^j` gated by `target_peak_prob >= 0.45` when `T > 0`.
    /// - Explicit sequential `Gated DeltaNet` `S`-state update cost `+0.32 ms * (M - 1)`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn select_v34(
        &self,
        suffix_len: f64,
        avail_sam_drafts: usize,
        top1_margin: f64,
        mtp_top1_conf: f64,
        h_gpu: f64,
        ple_hit_rate: f64,
        temperature: f32,
        target_peak_prob: f32,
        has_deltanet: bool,
        vram_pressure: bool,
        ram_pressure: bool,
        step_wcet_ms: f64,
        quantize_f32: bool,
    ) -> HybridGateDecision {
        if !suffix_len.is_finite()
            || !top1_margin.is_finite()
            || !mtp_top1_conf.is_finite()
            || !h_gpu.is_finite()
            || !ple_hit_rate.is_finite()
            || !temperature.is_finite()
            || !target_peak_prob.is_finite()
            || !step_wcet_ms.is_finite()
            || !self.mtp_draft_ms.is_finite()
            || !self.sam_rls.is_healthy()
            || !self.mtp_rls.is_healthy()
        {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: estimate_qwen4_verify_step_ms_v34(
                    1,
                    0.0,
                    0.15,
                    has_deltanet,
                    quantize_f32,
                ),
            };
        }

        let suf_i = if suffix_len <= 0.0 {
            0usize
        } else {
            suffix_len as usize
        };
        let avail_i = avail_sam_drafts.min(3);
        let mut margin = top1_margin.clamp(0.0, 1.0);
        let mut m_conf = mtp_top1_conf.clamp(0.0, 1.0);
        let mut hg = h_gpu.clamp(0.0, 1.0);
        let mut ph = ple_hit_rate.clamp(0.0, 1.0);
        let mut wcet = step_wcet_ms;
        let mut mtp_dms = self.mtp_draft_ms.max(0.0);

        if quantize_f32 {
            margin = qf32(margin);
            m_conf = qf32(m_conf);
            hg = qf32(hg);
            ph = qf32(ph);
            wcet = qf32(wcet);
            mtp_dms = qf32(mtp_dms);
        }

        let ple_net = if quantize_f32 {
            qf32(0.055 + 0.065 * (1.0 - ph))
        } else {
            0.055 + 0.065 * (1.0 - ph)
        };
        let j_m1 = estimate_qwen4_verify_step_ms_v34(1, hg, ple_net, has_deltanet, quantize_f32);

        let sam_feats = [1.0, (suf_i.min(8) as f64) / 8.0, margin, hg, ph];
        let mtp_feats = [1.0, m_conf, margin, hg, ph];
        let alpha_sam = self.sam_rls.predict(sam_feats, quantize_f32);
        let alpha_mtp = self.mtp_rls.predict(mtp_feats, quantize_f32);

        if vram_pressure || ram_pressure || wcet <= 0.0 {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: j_m1,
            };
        }

        let cz_sam = self.sam_rls.consec_zero;
        let cz_mtp = self.mtp_rls.consec_zero;
        let sam_allowed =
            sam_peak_prob_allows_draft(target_peak_prob, temperature, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB);

        let mut best_mode = SpecDraftMode::None;
        let mut best_m = 1usize;
        let mut best_alpha = 0.0f64;
        let mut best_j = if quantize_f32 {
            qf32(j_m1 * 0.975)
        } else {
            j_m1 * 0.975
        };

        // Candidate A: Peak-prob-gated 0-MiB SAM (`gamma = 0.82`)
        let min_sam_suf = if self.mtp_available && m_conf >= 0.55 {
            3
        } else {
            2
        };
        if sam_allowed
            && suf_i >= min_sam_suf
            && avail_i >= 1
            && cz_sam < CONSEC_ZERO_BACKOFF_LIMIT
            && margin >= 0.22
        {
            let cand_ms: &[usize] = if avail_i < 3 || suf_i < 4 {
                &[2]
            } else {
                &[2, 4]
            };
            for &m_cand in cand_ms {
                let v_ms = estimate_qwen4_verify_step_ms_v34(
                    m_cand,
                    hg,
                    ple_net,
                    has_deltanet,
                    quantize_f32,
                );
                let step_cost = if quantize_f32 {
                    qf32(SAM_DRAFT_MS + v_ms)
                } else {
                    SAM_DRAFT_MS + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let exp_tau = expected_accepted_tokens_geometric_decay(
                    alpha_sam,
                    m_cand,
                    f64::from(DEFAULT_SAM_DEPTH_DECAY_GAMMA),
                );
                let j_sam = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_sam < best_j {
                    best_j = j_sam;
                    best_mode = SpecDraftMode::Sam;
                    best_m = m_cand;
                    best_alpha = alpha_sam;
                }
            }
        }

        // Candidate B: 1L MTP (`alpha_j = alpha_0 * 0.78^j`, `M in {2, 3, 4}`)
        if self.mtp_available
            && cz_mtp < CONSEC_ZERO_BACKOFF_LIMIT
            && m_conf >= 0.36
            && margin >= 0.24
        {
            for m_cand in [2usize, 3usize, 4usize] {
                if m_cand >= 3 && m_conf < 0.66 {
                    continue;
                }
                let draft_cost = if quantize_f32 {
                    qf32(((m_cand - 1) as f64) * mtp_dms)
                } else {
                    ((m_cand - 1) as f64) * mtp_dms
                };
                let v_ms = estimate_qwen4_verify_step_ms_v34(
                    m_cand,
                    hg,
                    ple_net,
                    has_deltanet,
                    quantize_f32,
                );
                let step_cost = if quantize_f32 {
                    qf32(draft_cost + v_ms)
                } else {
                    draft_cost + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let exp_tau = expected_accepted_tokens_geometric_decay(
                    alpha_mtp,
                    m_cand,
                    f64::from(DEFAULT_MTP_DEPTH_DECAY_GAMMA),
                );
                let j_mtp = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_mtp < best_j {
                    best_j = j_mtp;
                    best_mode = SpecDraftMode::Mtp;
                    best_m = m_cand;
                    best_alpha = alpha_mtp;
                }
            }
        }

        if best_mode == SpecDraftMode::None {
            let fallback_alpha = (if suf_i >= 2 && sam_allowed {
                alpha_sam
            } else {
                0.0
            })
            .max(alpha_mtp);
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: fallback_alpha,
                est_ms_per_tok: j_m1,
            };
        }
        HybridGateDecision {
            mode: best_mode,
            m_width: best_m,
            predicted_alpha: best_alpha,
            est_ms_per_tok: best_j,
        }
    }
}

// ============================================================================
// 7. Clause 12 — Hc4MixReference (4-stream alpha_c + /4 scaling + GemmaRMSNorm)
// ============================================================================

/// Scalar 4-stream `HC4` verification output (`mixed`, distinct `alphas[4]`, `combined[4]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hc4ScalarOutput {
    pub mixed: f64,
    pub alphas: [f64; QWEN4_HC_COUNT],
    pub combined: [f64; QWEN4_HC_COUNT],
}

/// Pure reference implementation of `Qwen4MoeTextGatedResidual` (`hc_count = 4`, `/ 4` scaling,
/// Gemma `(1 + w)` grouped RMSNorm, and per-stream `2 * sigmoid((W_inj[c] . normed) / 4)` injection).
pub struct Hc4MixReference;

impl Hc4MixReference {
    /// 1D-per-stream verification mirror of `Qwen4MoeTextGatedResidual` (`hc_count = 4`).
    #[must_use]
    pub fn mix_and_combine_scalar_streams(
        streams4: [f64; 4],
        w_norm4: [f64; 4],
        w_down4: [f64; 4],
        w_up4: [f64; 4],
        w_inj_4x4: [[f64; 4]; 4],
        sublayer_out: f64,
    ) -> Hc4ScalarOutput {
        const EPS: f64 = 1e-6;
        let mut normed = [0.0f64; 4];
        for c in 0..4 {
            let s_val = streams4[c];
            let rrms = 1.0 / (s_val * s_val + EPS).sqrt();
            normed[c] = s_val * rrms * (1.0 + w_norm4[c]);
        }

        let mut down_sum = 0.0f64;
        for c in 0..4 {
            down_sum += w_down4[c] * normed[c];
        }
        let down_pre = down_sum / 4.0;
        let u = down_pre / (1.0 + (-down_pre).exp());

        let mut mixed = 0.0f64;
        for c in 0..4 {
            let gate_c = 1.0 / (1.0 + (-(w_up4[c] * u)).exp());
            mixed += gate_c * normed[c];
        }
        mixed /= 4.0;

        let mut alphas = [0.0f64; 4];
        let mut combined = [0.0f64; 4];
        for c in 0..4 {
            let mut inj_dot = 0.0f64;
            for j in 0..4 {
                inj_dot += w_inj_4x4[c][j] * normed[j];
            }
            let inj_logit_c = inj_dot / 4.0;
            let alpha_c = 2.0 / (1.0 + (-inj_logit_c).exp());
            alphas[c] = alpha_c;
            combined[c] = streams4[c] + alpha_c * sublayer_out;
        }

        Hc4ScalarOutput {
            mixed,
            alphas,
            combined,
        }
    }

    /// Full multi-stream `f32` `HC4` mix (`[4 * H]` -> `mixed [H]` + optional `alphas [4]`),
    /// matching `qwen4_reference_math.md` §1.2 (`GemmaRMSNorm` `(1 + w)`, `/ 4` before `SiLU`, `/ 4` mean).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_streams_f32(
        streams_flat: &[f32],
        h_dim: usize,
        lowrank: usize,
        w_norm: &[f32],
        w_down: &[f32],
        w_up: &[f32],
        w_inj: Option<&[f32]>,
        eps: f32,
        out_mixed: &mut [f32],
    ) -> Result<[f32; QWEN4_HC_COUNT], &'static str> {
        let total = QWEN4_HC_COUNT
            .checked_mul(h_dim)
            .ok_or("HC4 total dim overflow")?;
        let down_len = lowrank
            .checked_mul(total)
            .ok_or("HC4 w_down len overflow")?;
        let inj_len = QWEN4_HC_COUNT
            .checked_mul(total)
            .ok_or("HC4 w_inj len overflow")?;
        if streams_flat.len() < total
            || w_norm.len() < total
            || w_down.len() < down_len
            || w_up.len() < down_len
            || out_mixed.len() < h_dim
        {
            return Err("HC4 slice length mismatch");
        }
        if let Some(wi) = w_inj {
            if wi.len() < inj_len {
                return Err("HC4 w_inj slice too short");
            }
        }

        // 1. Per-branch grouped GemmaRMSNorm ((1 + weight), group_size = H)
        let mut normed = vec![0.0f32; total];
        for c in 0..QWEN4_HC_COUNT {
            let base = c * h_dim;
            let mut sq = 0.0f64;
            for i in 0..h_dim {
                let x = f64::from(streams_flat[base + i]);
                sq += x * x;
            }
            let rrms = 1.0 / (sq / (h_dim as f64) + f64::from(eps)).sqrt();
            for i in 0..h_dim {
                let x = f64::from(streams_flat[base + i]);
                let wn = 1.0 + f64::from(w_norm[base + i]);
                normed[base + i] = (x * rrms * wn) as f32;
            }
        }

        // 2. u = SiLU((normed @ W_down^T) / 4)
        let mut u = vec![0.0f32; lowrank];
        for r in 0..lowrank {
            let row_off = r * total;
            let mut acc = 0.0f64;
            for j in 0..total {
                acc += f64::from(w_down[row_off + j]) * f64::from(normed[j]);
            }
            let pre = acc / (QWEN4_HC_COUNT as f64);
            u[r] = (pre / (1.0 + (-pre).exp())) as f32;
        }

        // 3. G = sigmoid(u @ W_up^T), mixed[d] = (1/4) * sum_c G[c, d] * normed[c, d]
        out_mixed[..h_dim].fill(0.0);
        for c in 0..QWEN4_HC_COUNT {
            let base = c * h_dim;
            for d in 0..h_dim {
                let row_idx = base + d;
                let row_off = row_idx * lowrank;
                let mut acc = 0.0f64;
                for r in 0..lowrank {
                    acc += f64::from(w_up[row_off + r]) * f64::from(u[r]);
                }
                let g = 1.0 / (1.0 + (-acc).exp());
                out_mixed[d] += (g * f64::from(normed[row_idx]) * 0.25) as f32;
            }
        }

        // 4. Optional per-stream alpha_c = 2 * sigmoid((normed @ W_inj[c]^T) / 4)
        let mut alphas = [0.0f32; QWEN4_HC_COUNT];
        if let Some(wi) = w_inj {
            for c in 0..QWEN4_HC_COUNT {
                let row_off = c * total;
                let mut acc = 0.0f64;
                for j in 0..total {
                    acc += f64::from(wi[row_off + j]) * f64::from(normed[j]);
                }
                let logit = acc / (QWEN4_HC_COUNT as f64);
                alphas[c] = (2.0 / (1.0 + (-logit).exp())) as f32;
            }
        }
        Ok(alphas)
    }

    /// Inject `sublayer_out [H]` into unnormalized 4-stream `streams_flat [4 * H]` using `alphas [4]`.
    pub fn combine_streams_inplace_f32(
        streams_flat: &mut [f32],
        h_dim: usize,
        alphas: [f32; QWEN4_HC_COUNT],
        sublayer_out: &[f32],
    ) -> Result<(), &'static str> {
        let total = QWEN4_HC_COUNT
            .checked_mul(h_dim)
            .ok_or("HC4 total dim overflow")?;
        if streams_flat.len() < total || sublayer_out.len() < h_dim {
            return Err("HC4 combine slice length mismatch");
        }
        for c in 0..QWEN4_HC_COUNT {
            let a = alphas[c];
            let base = c * h_dim;
            for d in 0..h_dim {
                streams_flat[base + d] += a * sublayer_out[d];
            }
        }
        Ok(())
    }
}

// ============================================================================
// 8. Clause 12 — Dual-Slot DeltaNet Rollback Mirror (Qwen4 Golden Vector Kernel)
// ============================================================================

/// Clause 10 & 12 Dual-Slot `GatedDeltaNet` zero-copy rollback mirror for `SAM` & `1L MTP`.
///
/// Returns `(committed_active_state, active_slot_idx, writes_executed)`.
#[must_use]
pub fn qwen4_dual_slot_deltanet_commit(
    init_state4: [f64; 4],
    m_width: usize,
    accepted_tau: usize,
) -> ([f64; 4], usize, usize) {
    #[inline]
    fn step_one(st: [f64; 4], step_idx: usize) -> [f64; 4] {
        let s_f = step_idx as f64;
        let decay = 0.88 - 0.02 * s_f;
        let beta = 0.35 + 0.05 * s_f;
        let k0 = 0.6;
        let k1 = -0.4;
        let v0 = 0.75 - 0.1 * s_f;
        let v1 = 0.25 + 0.1 * s_f;
        let s00 = st[0] * decay;
        let s01 = st[1] * decay;
        let s10 = st[2] * decay;
        let s11 = st[3] * decay;
        let mem0 = s00 * k0 + s10 * k1;
        let mem1 = s01 * k0 + s11 * k1;
        let d0 = (v0 - mem0) * beta;
        let d1 = (v1 - mem1) * beta;
        [
            s00 + k0 * d0,
            s01 + k0 * d1,
            s10 + k1 * d0,
            s11 + k1 * d1,
        ]
    }

    let active = step_one(init_state4, 0);
    if m_width <= 1 {
        return (active, 0, 1);
    }

    let mut staging = active;
    let mut snapshots = [[0.0f64; 4]; 8];
    snapshots[0] = active;
    let m_capped = m_width.min(snapshots.len());
    let mut writes = 1usize;
    for m_idx in 1..m_capped {
        staging = step_one(staging, m_idx);
        snapshots[m_idx] = staging;
        writes += 1;
    }

    let tau = accepted_tau.clamp(1, m_capped);
    if tau == 1 {
        return (active, 0, writes);
    }
    if tau == m_capped {
        return (staging, 1, writes);
    }
    (snapshots[tau - 1], 0, writes + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_splitmix64_exact_qwen4_multipliers_and_hashes() {
        let mults = build_ple_layer_multipliers(0, 1234);
        assert_eq!(mults, PLE_QWEN4_LAYER_MULTIPLIERS);
        assert_eq!(mults, [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);

        let hasher = PleNgramHasher::qwen4_canonical();
        let rows = hasher.hash_token_16(1512, 999, 888, 0);
        // Verified against ple_hash_00_seg_start_eos_padded: heads {0, 8, 15}
        assert_eq!(
            [
                rows[0].shard_id,
                rows[0].local_row / 1024,
                rows[0].local_row % 1024,
                rows[8].shard_id,
                rows[8].local_row / 1024,
                rows[8].local_row % 1024,
                rows[15].shard_id,
                rows[15].local_row / 1024,
                rows[15].local_row % 1024,
            ],
            [6, 73, 698, 65, 888, 590, 126, 1123, 458]
        );
    }

    #[test]
    fn test_ple_ram_cache_policy_bounds_and_fail_closed() {
        let steady = PleRamCachePolicy::compute_budget(31_744.0, 22_405.12, 0.0);
        assert!((steady.budget_mib - 2048.0).abs() < 1e-6);
        assert_eq!(steady.max_cached_rows, 28_256_363);
        assert!(!steady.ram_pressure);

        let spiked = PleRamCachePolicy::compute_budget(31_744.0, 22_405.12, 4096.0);
        assert!((spiked.budget_mib - 1296.0).abs() < 1e-6);
        assert_eq!(spiked.max_cached_rows, 17_880_980);
        assert!(!spiked.ram_pressure);

        let nan_case = PleRamCachePolicy::compute_budget(f64::NAN, 22_405.12, 0.0);
        assert_eq!(nan_case.budget_mib, 0.0);
        assert_eq!(nan_case.max_cached_rows, 0);
        assert!(nan_case.ram_pressure);

        let neg_case = PleRamCachePolicy::compute_budget(-32_768.0, 22_405.12, 0.0);
        assert_eq!(neg_case.budget_mib, 0.0);
        assert!(neg_case.ram_pressure);
    }

    #[test]
    fn test_nf4_g32_quantizer_accuracy_and_extreme_fp16_clamp() {
        let mut src = [0.0f32; PLE_HEAD_DIM];
        for (i, slot) in src.iter_mut().enumerate() {
            // Smooth zero-centered normal-like embedding distribution
            let t = (i as f32) * 0.37 - 12.0;
            *slot = t.sin() * 0.45 + (t * 0.23).cos() * 0.15;
        }
        let mut packed = [0u8; PLE_NF4_G32_ROW_BYTES];
        let cos_err = Nf4G32Quantizer::quantize_row_128(&src, &mut packed);
        assert!(cos_err <= 0.01, "NF4_G32 cosine error {cos_err} exceeded 0.01");

        let mut recon = [0.0f32; PLE_HEAD_DIM];
        Nf4G32Quantizer::dequantize_row_128_default(&packed, &mut recon);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in src.iter().zip(recon.iter()) {
            assert!(b.is_finite());
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let dequant_err = 1.0 - dot / (na.sqrt() * nb.sqrt());
        assert!(
            dequant_err <= 0.01,
            "dequantized NF4_G32 cosine error {dequant_err} exceeded 0.01"
        );

        // Extreme magnitude near f32::MAX must clamp cleanly into FP16 [-65504, 65504] without Inf/NaN
        let huge = [1.0e35f32; PLE_HEAD_DIM];
        let mut huge_packed = [0u8; PLE_NF4_G32_ROW_BYTES];
        let _ = Nf4G32Quantizer::quantize_row_128(&huge, &mut huge_packed);
        let mut huge_out = [0.0f32; PLE_HEAD_DIM];
        Nf4G32Quantizer::dequantize_row_128_default(&huge_packed, &mut huge_out);
        assert!(huge_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_hybrid_sam_mtp_gate_fail_closed_and_backoff() {
        let gate = HybridSamMtpGate::default();
        let d_code = gate.select(7.0, 3, 0.88, 0.82, 0.80, 0.74, false, false, QWEN4_STEP_WCET_MS, true);
        assert_eq!(d_code.mode, SpecDraftMode::Sam);
        assert_eq!(d_code.m_width, 4);

        let d_prose = gate.select(0.0, 0, 0.76, 0.84, 0.78, 0.70, false, false, QWEN4_STEP_WCET_MS, true);
        assert_eq!(d_prose.mode, SpecDraftMode::Mtp);
        assert_eq!(d_prose.m_width, 3);

        let d_nan = gate.select(6.0, 3, f64::NAN, 0.85, 0.80, 0.72, false, false, QWEN4_STEP_WCET_MS, true);
        assert_eq!(d_nan.mode, SpecDraftMode::None);
        assert_eq!(d_nan.m_width, 1);
        assert_eq!(d_nan.predicted_alpha, 0.0);

        let mut g_backoff = HybridSamMtpGate::default();
        g_backoff.sam_rls.consec_zero = CONSEC_ZERO_BACKOFF_LIMIT;
        let d_fb = g_backoff.select(6.0, 3, 0.78, 0.80, 0.79, 0.72, false, false, QWEN4_STEP_WCET_MS, true);
        assert_eq!(d_fb.mode, SpecDraftMode::Mtp);
        assert_eq!(d_fb.m_width, 3);
    }

    #[test]
    fn test_hc4_mix_reference_scalar_and_vector_parity() {
        let w_inj = [
            [0.30, -0.10, 0.40, 0.20],
            [-0.25, 0.45, -0.15, 0.35],
            [0.50, 0.20, -0.40, -0.10],
            [-0.15, -0.30, 0.25, 0.55],
        ];
        let out = Hc4MixReference::mix_and_combine_scalar_streams(
            [0.8, -0.4, 1.2, 0.2],
            [0.05, -0.02, 0.04, 0.01],
            [0.6, -0.3, 0.5, 0.2],
            [0.4, 0.2, -0.5, 0.3],
            w_inj,
            0.75,
        );
        assert!((out.mixed - 0.265_110_299_7).abs() < 1e-7);
        assert!((out.alphas[0] - 1.128_165_827_4).abs() < 1e-7);
        assert!((out.combined[3] - 1.038_830_359_3).abs() < 1e-7);

        // H=1, lowrank=1 full-vector path MUST agree with scalar reference
        let mut streams_f32 = [0.8f32, -0.4, 1.2, 0.2];
        let w_norm_f32 = [0.05f32, -0.02, 0.04, 0.01];
        let w_down_f32 = [0.6f32, -0.3, 0.5, 0.2];
        let w_up_f32 = [0.4f32, 0.2, -0.5, 0.3];
        let w_inj_flat: Vec<f32> = w_inj.iter().flatten().map(|&v| v as f32).collect();
        let mut mixed_v = [0.0f32; 1];
        let alphas_v = Hc4MixReference::mix_streams_f32(
            &streams_f32,
            1,
            1,
            &w_norm_f32,
            &w_down_f32,
            &w_up_f32,
            Some(&w_inj_flat),
            1e-6,
            &mut mixed_v,
        )
        .expect("HC4 vector mix");
        Hc4MixReference::combine_streams_inplace_f32(&mut streams_f32, 1, alphas_v, &[0.75f32])
            .expect("HC4 vector combine");
        assert!((f64::from(mixed_v[0]) - out.mixed).abs() < 1e-5);
        for c in 0..4 {
            assert!((f64::from(alphas_v[c]) - out.alphas[c]).abs() < 1e-5);
            assert!((f64::from(streams_f32[c]) - out.combined[c]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_v34_hybrid_gate_geometric_decay_deltanet_cost_and_t_gt_0_sam_gate() {
        let base_m4 = estimate_qwen4_verify_step_ms(4, 0.85, 0.08, false);
        let v34_m4 = estimate_qwen4_verify_step_ms_v34(4, 0.85, 0.08, true, false);
        assert!(((v34_m4 - base_m4) - 0.96).abs() < 1e-9);

        // Non-MTP model at T=0.7: low target peak prob MUST gate SAM to M=1; high peak prob unlocks SAM.
        let gate_no_mtp = HybridSamMtpGate::new(false, MTP_1L_SHORTLIST_16K_DRAFT_MS);
        let d_low = gate_no_mtp.select_v34(
            7.0,
            3,
            0.88,
            0.0,
            0.85,
            0.75,
            0.7,
            0.22,
            true,
            false,
            false,
            QWEN4_STEP_WCET_MS,
            false,
        );
        assert_eq!(d_low.mode, SpecDraftMode::None);
        assert_eq!(d_low.m_width, 1);

        let d_high = gate_no_mtp.select_v34(
            7.0,
            3,
            0.88,
            0.0,
            0.85,
            0.75,
            0.7,
            0.82,
            true,
            false,
            false,
            QWEN4_STEP_WCET_MS,
            false,
        );
        assert_eq!(d_high.mode, SpecDraftMode::Sam);
        assert!(d_high.m_width >= 2);

        // With 1L MTP at T=0.7 and low peak prob, SAM is gated off while MTP still operates!
        let gate_mtp = HybridSamMtpGate::default();
        let d_mtp = gate_mtp.select_v34(
            7.0,
            3,
            0.85,
            0.85,
            0.85,
            0.75,
            0.7,
            0.25,
            true,
            false,
            false,
            QWEN4_STEP_WCET_MS,
            false,
        );
        assert_eq!(d_mtp.mode, SpecDraftMode::Mtp);
        assert!(d_mtp.m_width >= 2);
    }
}
