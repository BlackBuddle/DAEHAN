// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Runtime CPU ISA dispatcher (`AVX-512 VBMI+VNNI` -> `AVX2` -> `Scalar`) for bit-exact `Q24.40`
//! `IQ4_XS` and `Q4_K` dot products and multi-token GEMV/GEMM stripes.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use daehan_contract::{
    WeightQuantKind, IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::q24_40_to_f32;

use crate::simd_avx2::{
    try_eval_iq4_xs_rows_q8_sb_multi_token_avx2, try_eval_q4_k_rows_q8_sb_multi_token_avx2,
    try_iq4_xs_block_weighted_dot_avx2, try_iq4_xs_row_dot_q24_40_avx2,
    try_iq4_xs_row_dot_q8_sb_q24_40_avx2, try_q4_k_block_weighted_dots_avx2,
    try_q4_k_row_dot_q24_40_avx2, try_q4_k_row_dot_q8_sb_q24_40_avx2, SimdLutBackend,
};
use crate::simd_avx512::{
    host_supports_avx512_vbmi_vnni, try_eval_iq4_xs_rows_q8_sb_multi_token_avx512,
    try_eval_q4_k_rows_q8_sb_multi_token_avx512, try_iq4_xs_block_weighted_dot_avx512,
    try_iq4_xs_row_dot_q24_40_avx512, try_iq4_xs_row_dot_q8_sb_q24_40_avx512,
    try_q4_k_block_weighted_dots_avx512, try_q4_k_row_dot_q24_40_avx512,
    try_q4_k_row_dot_q8_sb_q24_40_avx512,
};

use super::iq4xs::{iq4_xs_block_weighted_dot_scalar, iq4_xs_row_dot_q24_40_scalar};
use super::q4k::{q4_k_block_weighted_dots_scalar, q4_k_row_dot_q24_40_scalar};
use crate::simd_q4_types::{
    q24_40_term_from_f16_pair, q4_packed_row_bytes, q4_superblock_bytes, Q8SuperBlock256,
    F16_ONE_BITS,
};

/// Runtime CPU ISA dispatcher for bit-exact `Q24.40` `IQ4_XS` and `Q4_K` dot products
/// (`AVX-512 VBMI+VNNI` -> `AVX2` -> `Scalar`).
#[derive(Debug)]
pub struct Q4SimdDispatcher {
    avx512_available: bool,
    avx2_available: bool,
    force_scalar: AtomicBool,
    force_avx2_max: AtomicBool,
    avx512_calls: AtomicU64,
    avx2_calls: AtomicU64,
    scalar_calls: AtomicU64,
}

impl Default for Q4SimdDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Q4SimdDispatcher {
    #[must_use]
    pub fn new() -> Self {
        let avx512_available = host_supports_avx512_vbmi_vnni();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let avx2_available = std::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let avx2_available = false;

        Self {
            avx512_available,
            avx2_available,
            force_scalar: AtomicBool::new(false),
            force_avx2_max: AtomicBool::new(false),
            avx512_calls: AtomicU64::new(0),
            avx2_calls: AtomicU64::new(0),
            scalar_calls: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub const fn avx512_available(&self) -> bool {
        self.avx512_available
    }

    #[must_use]
    pub const fn avx2_available(&self) -> bool {
        self.avx2_available
    }

    pub fn set_force_scalar(&self, force: bool) {
        self.force_scalar.store(force, Ordering::Release);
    }

    pub fn set_force_avx2_max(&self, force: bool) {
        self.force_avx2_max.store(force, Ordering::Release);
    }

    #[must_use]
    pub fn avx512_calls(&self) -> u64 {
        self.avx512_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn avx2_calls(&self) -> u64 {
        self.avx2_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn scalar_calls(&self) -> u64 {
        self.scalar_calls.load(Ordering::Acquire)
    }

    /// Dispatch one `IQ4_XS` super-block integer weighted dot product across `AVX-512` -> `AVX2` -> `Scalar`.
    #[must_use]
    pub fn iq4_xs_block_weighted_dot(
        &self,
        block: &[u8; IQ4_XS_SUPERBLOCK_BYTES],
        x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
    ) -> (i32, SimdLutBackend) {
        if !self.force_scalar.load(Ordering::Acquire) {
            if self.avx512_available && !self.force_avx2_max.load(Ordering::Acquire) {
                if let Some(v) = try_iq4_xs_block_weighted_dot_avx512(block, x_i8) {
                    self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_available {
                if let Some(v) = try_iq4_xs_block_weighted_dot_avx2(block, x_i8) {
                    self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx2);
                }
            }
        }
        self.scalar_calls.fetch_add(1, Ordering::AcqRel);
        (
            iq4_xs_block_weighted_dot_scalar(block, x_i8),
            SimdLutBackend::ScalarFallback,
        )
    }

    /// Dispatch one `Q4_K` super-block integer weighted dot pair across `AVX-512` -> `AVX2` -> `Scalar`.
    #[must_use]
    pub fn q4_k_block_weighted_dots(
        &self,
        block: &[u8; Q4_K_SUPERBLOCK_BYTES],
        x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
    ) -> ((i32, i32), SimdLutBackend) {
        if !self.force_scalar.load(Ordering::Acquire) {
            if self.avx512_available && !self.force_avx2_max.load(Ordering::Acquire) {
                if let Some(v) = try_q4_k_block_weighted_dots_avx512(block, x_i8) {
                    self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_available {
                if let Some(v) = try_q4_k_block_weighted_dots_avx2(block, x_i8) {
                    self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx2);
                }
            }
        }
        self.scalar_calls.fetch_add(1, Ordering::AcqRel);
        (
            q4_k_block_weighted_dots_scalar(block, x_i8),
            SimdLutBackend::ScalarFallback,
        )
    }

    /// Bit-exact `Q24.40` (`i64`) `IQ4_XS` row dot product (`AVX-512` -> `AVX2` -> `Scalar`).
    #[must_use]
    pub fn iq4_xs_row_dot_q24_40(
        &self,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend) {
        if !self.force_scalar.load(Ordering::Acquire) {
            if self.avx512_available && !self.force_avx2_max.load(Ordering::Acquire) {
                if let Some(v) =
                    try_iq4_xs_row_dot_q24_40_avx512(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_available {
                if let Some(v) =
                    try_iq4_xs_row_dot_q24_40_avx2(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx2);
                }
            }
        }
        self.scalar_calls.fetch_add(1, Ordering::AcqRel);
        (
            iq4_xs_row_dot_q24_40_scalar(row_blocks, x_i8, act_scale, row_scale_f16),
            SimdLutBackend::ScalarFallback,
        )
    }

    /// Bit-exact `Q24.40` (`i64`) `Q4_K` row dot product (`AVX-512` -> `AVX2` -> `Scalar`).
    #[must_use]
    pub fn q4_k_row_dot_q24_40(
        &self,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend) {
        if !self.force_scalar.load(Ordering::Acquire) {
            if self.avx512_available && !self.force_avx2_max.load(Ordering::Acquire) {
                if let Some(v) =
                    try_q4_k_row_dot_q24_40_avx512(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_available {
                if let Some(v) =
                    try_q4_k_row_dot_q24_40_avx2(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                    return (v, SimdLutBackend::Avx2);
                }
            }
        }
        self.scalar_calls.fetch_add(1, Ordering::AcqRel);
        (
            q4_k_row_dot_q24_40_scalar(row_blocks, x_i8, act_scale, row_scale_f16),
            SimdLutBackend::ScalarFallback,
        )
    }

    /// Unified bit-exact `Q24.40` (`i64`) row dot product for either `IQ4_XS` or `Q4_K`.
    #[must_use]
    pub fn q4_row_dot_q24_40(
        &self,
        quant: WeightQuantKind,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend) {
        match quant {
            WeightQuantKind::Iq4Xs => {
                self.iq4_xs_row_dot_q24_40(row_blocks, x_i8, act_scale, row_scale_f16)
            }
            WeightQuantKind::Q4K => {
                self.q4_k_row_dot_q24_40(row_blocks, x_i8, act_scale, row_scale_f16)
            }
            _ => (0, SimdLutBackend::ScalarFallback),
        }
    }

    #[inline]
    fn record_call(&self, backend: SimdLutBackend) {
        match backend {
            SimdLutBackend::Avx512VbmiVnni => {
                self.avx512_calls.fetch_add(1, Ordering::Relaxed);
            }
            SimdLutBackend::Avx2 => {
                self.avx2_calls.fetch_add(1, Ordering::Relaxed);
            }
            SimdLutBackend::ScalarFallback => {
                self.scalar_calls.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Bit-exact `Q24.40` (`i64`) row dot product against pre-quantized [`Q8SuperBlock256`] blocks.
    ///
    /// Checks ISA overrides once per row and updates dispatcher stats once (zero per-block atomics).
    #[must_use]
    pub fn q4_row_dot_q8_sb_q24_40(
        &self,
        quant: WeightQuantKind,
        row_blocks: &[u8],
        x_blocks: &[Q8SuperBlock256],
    ) -> (i64, SimdLutBackend) {
        let Some(sb) = q4_superblock_bytes(quant) else {
            return (0, SimdLutBackend::ScalarFallback);
        };
        if x_blocks.is_empty() || row_blocks.len() < x_blocks.len().saturating_mul(sb) {
            return (0, SimdLutBackend::ScalarFallback);
        }
        let force_scalar = self.force_scalar.load(Ordering::Relaxed);
        let force_avx2_max = self.force_avx2_max.load(Ordering::Relaxed);
        if !force_scalar {
            if self.avx512_available && !force_avx2_max {
                let res = match quant {
                    WeightQuantKind::Iq4Xs => {
                        try_iq4_xs_row_dot_q8_sb_q24_40_avx512(row_blocks, x_blocks)
                    }
                    WeightQuantKind::Q4K => {
                        try_q4_k_row_dot_q8_sb_q24_40_avx512(row_blocks, x_blocks)
                    }
                    _ => None,
                };
                if let Some(acc) = res {
                    self.record_call(SimdLutBackend::Avx512VbmiVnni);
                    return (acc, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_available {
                let res = match quant {
                    WeightQuantKind::Iq4Xs => {
                        try_iq4_xs_row_dot_q8_sb_q24_40_avx2(row_blocks, x_blocks)
                    }
                    WeightQuantKind::Q4K => {
                        try_q4_k_row_dot_q8_sb_q24_40_avx2(row_blocks, x_blocks)
                    }
                    _ => None,
                };
                if let Some(acc) = res {
                    self.record_call(SimdLutBackend::Avx2);
                    return (acc, SimdLutBackend::Avx2);
                }
            }
        }
        let acc = q4_row_dot_q8_sb_q24_40_scalar(quant, row_blocks, x_blocks);
        self.record_call(SimdLutBackend::ScalarFallback);
        (acc, SimdLutBackend::ScalarFallback)
    }

    /// Zero-allocation bit-exact `Q24.40 -> f32` multi-token (`m_width in 1..=4`, `token_mask`)
    /// matrix-stripe evaluation `[row_start..row_end)` against pre-quantized [`Q8SuperBlock256`]
    /// activations.
    ///
    /// Checks CPUID and dispatcher flags ONCE per call, updates stats at most ONCE per call
    /// (zero per-block atomics), broadcasts `IQ4_XS` LUT once before the row loop, and reads each
    /// weight super-block ONCE across all active tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemm_rows_q8_sb_multi_token_f32_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        cols: usize,
        row_start: usize,
        row_end: usize,
        m_width: usize,
        token_mask: u8,
        x_blocks_per_token: &[&[Q8SuperBlock256]],
        out_per_token: &mut [&mut [f32]; 4],
    ) -> SimdLutBackend {
        let Some(row_bytes) = q4_packed_row_bytes(cols, quant) else {
            return SimdLutBackend::ScalarFallback;
        };
        let need_blocks = cols / Q4_SUPERBLOCK_WEIGHTS;
        let n_rows = row_end.saturating_sub(row_start);
        let m_cap = m_width.min(4);
        if n_rows == 0 || m_cap == 0 || (token_mask & ((1u8 << m_cap) - 1)) == 0 {
            return SimdLutBackend::Avx512VbmiVnni;
        }

        let force_scalar = self.force_scalar.load(Ordering::Relaxed);
        let force_avx2_max = self.force_avx2_max.load(Ordering::Relaxed);
        if !force_scalar {
            if self.avx512_available && !force_avx2_max {
                let ok = match quant {
                    WeightQuantKind::Iq4Xs => try_eval_iq4_xs_rows_q8_sb_multi_token_avx512(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    WeightQuantKind::Q4K => try_eval_q4_k_rows_q8_sb_multi_token_avx512(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    _ => false,
                };
                if ok {
                    self.record_call(SimdLutBackend::Avx512VbmiVnni);
                    return SimdLutBackend::Avx512VbmiVnni;
                }
            }
            if self.avx2_available {
                let ok = match quant {
                    WeightQuantKind::Iq4Xs => try_eval_iq4_xs_rows_q8_sb_multi_token_avx2(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    WeightQuantKind::Q4K => try_eval_q4_k_rows_q8_sb_multi_token_avx2(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    _ => false,
                };
                if ok {
                    self.record_call(SimdLutBackend::Avx2);
                    return SimdLutBackend::Avx2;
                }
            }
        }

        for i in 0..n_rows {
            let r = row_start + i;
            let row_slice = r
                .checked_mul(row_bytes)
                .and_then(|off| off.checked_add(row_bytes).map(|end| (off, end)))
                .filter(|&(_, end)| end <= packed_matrix.len())
                .map(|(off, end)| &packed_matrix[off..end]);
            for m in 0..m_cap {
                if (token_mask & (1u8 << m)) == 0 {
                    continue;
                }
                if i >= out_per_token[m].len() {
                    continue;
                }
                if let (Some(rs), Some(xb)) = (
                    row_slice,
                    x_blocks_per_token
                        .get(m)
                        .filter(|s| s.len() >= need_blocks)
                        .map(|s| &s[..need_blocks]),
                ) {
                    let q = q4_row_dot_q8_sb_q24_40_scalar(quant, rs, xb);
                    out_per_token[m][i] = q24_40_to_f32(q);
                } else {
                    out_per_token[m][i] = 0.0;
                }
            }
        }
        self.record_call(SimdLutBackend::ScalarFallback);
        SimdLutBackend::ScalarFallback
    }

    /// Zero-allocation bit-exact `Q24.40` (`i64`) matrix-vector range evaluation `[row_start..row_end)`.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemv_rows_q24_40_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        row_scales_f16_le: Option<&[u8]>,
        cols: usize,
        row_start: usize,
        row_end: usize,
        x_i8: &[i8],
        act_scale: f32,
        out_q24_40: &mut [i64],
    ) -> SimdLutBackend {
        let Some(row_bytes) = q4_packed_row_bytes(cols, quant) else {
            return SimdLutBackend::ScalarFallback;
        };
        let n_rows = row_end.saturating_sub(row_start).min(out_q24_40.len());
        if n_rows == 0 || x_i8.len() < cols {
            return SimdLutBackend::ScalarFallback;
        }
        let x_slice = &x_i8[..cols];
        let mut weakest = SimdLutBackend::Avx512VbmiVnni;
        for i in 0..n_rows {
            let r = row_start + i;
            let Some(r_off) = r.checked_mul(row_bytes) else {
                out_q24_40[i] = 0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            let Some(r_end) = r_off.checked_add(row_bytes) else {
                out_q24_40[i] = 0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            if r_end > packed_matrix.len() {
                out_q24_40[i] = 0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            }
            let rs_f16 = match row_scales_f16_le {
                Some(rs) if (r + 1) * 2 <= rs.len() => u16::from_le_bytes([rs[r * 2], rs[r * 2 + 1]]),
                _ => F16_ONE_BITS,
            };
            let (q, b) = self.q4_row_dot_q24_40(
                quant,
                &packed_matrix[r_off..r_end],
                x_slice,
                act_scale,
                rs_f16,
            );
            out_q24_40[i] = q;
            weakest = weakest_backend(weakest, b);
        }
        weakest
    }

    /// Zero-allocation bit-exact `Q24.40 -> f32` matrix-vector range evaluation `[row_start..row_end)`.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemv_rows_f32_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        row_scales_f16_le: Option<&[u8]>,
        cols: usize,
        row_start: usize,
        row_end: usize,
        x_i8: &[i8],
        act_scale: f32,
        out_f32: &mut [f32],
    ) -> SimdLutBackend {
        let Some(row_bytes) = q4_packed_row_bytes(cols, quant) else {
            return SimdLutBackend::ScalarFallback;
        };
        let n_rows = row_end.saturating_sub(row_start).min(out_f32.len());
        if n_rows == 0 || x_i8.len() < cols {
            return SimdLutBackend::ScalarFallback;
        }
        let x_slice = &x_i8[..cols];
        let mut weakest = SimdLutBackend::Avx512VbmiVnni;
        for i in 0..n_rows {
            let r = row_start + i;
            let Some(r_off) = r.checked_mul(row_bytes) else {
                out_f32[i] = 0.0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            let Some(r_end) = r_off.checked_add(row_bytes) else {
                out_f32[i] = 0.0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            if r_end > packed_matrix.len() {
                out_f32[i] = 0.0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            }
            let rs_f16 = match row_scales_f16_le {
                Some(rs) if (r + 1) * 2 <= rs.len() => u16::from_le_bytes([rs[r * 2], rs[r * 2 + 1]]),
                _ => F16_ONE_BITS,
            };
            let (q, b) = self.q4_row_dot_q24_40(
                quant,
                &packed_matrix[r_off..r_end],
                x_slice,
                act_scale,
                rs_f16,
            );
            out_f32[i] = q24_40_to_f32(q);
            weakest = weakest_backend(weakest, b);
        }
        weakest
    }

    /// Zero-allocation bit-exact `Q24.40 -> f32` matrix-vector range evaluation `[row_start..row_end)`
    /// against pre-quantized per-256 [`Q8SuperBlock256`] activations (matching GPU `Q4_2D_*_PTX`
    /// with `0 LSB` / `0 ULP` parity).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemv_rows_q8_sb_f32_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        cols: usize,
        row_start: usize,
        row_end: usize,
        x_blocks: &[Q8SuperBlock256],
        out_f32: &mut [f32],
    ) -> SimdLutBackend {
        let n_rows = row_end.saturating_sub(row_start).min(out_f32.len());
        if n_rows == 0 {
            return SimdLutBackend::ScalarFallback;
        }
        let x_arr = [x_blocks];
        let mut empty1: [f32; 0] = [];
        let mut empty2: [f32; 0] = [];
        let mut empty3: [f32; 0] = [];
        let mut outs: [&mut [f32]; 4] = [
            &mut out_f32[..n_rows],
            &mut empty1,
            &mut empty2,
            &mut empty3,
        ];
        self.q4_gemm_rows_q8_sb_multi_token_f32_into(
            quant,
            packed_matrix,
            cols,
            row_start,
            row_start + n_rows,
            1,
            1,
            &x_arr,
            &mut outs,
        )
    }
}

#[inline]
pub(super) fn q4_row_dot_q8_sb_q24_40_scalar(
    quant: WeightQuantKind,
    row_blocks: &[u8],
    x_blocks: &[Q8SuperBlock256],
) -> i64 {
    let mut acc = 0i64;
    for (b, xb) in x_blocks.iter().enumerate() {
        match quant {
            WeightQuantKind::Iq4Xs => {
                let blk: &[u8; IQ4_XS_SUPERBLOCK_BYTES] = row_blocks
                    [b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES]
                    .try_into()
                    .unwrap();
                let w_dot = iq4_xs_block_weighted_dot_scalar(blk, &xb.qs);
                let d_w = u16::from_le_bytes([blk[0], blk[1]]);
                acc = acc.saturating_add(q24_40_term_from_f16_pair(
                    i64::from(w_dot),
                    d_w,
                    xb.d_f16_bits,
                ));
            }
            WeightQuantKind::Q4K => {
                let blk: &[u8; Q4_K_SUPERBLOCK_BYTES] = row_blocks
                    [b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES]
                    .try_into()
                    .unwrap();
                let (pos_dot, min_dot) = q4_k_block_weighted_dots_scalar(blk, &xb.qs);
                let d_w = u16::from_le_bytes([blk[0], blk[1]]);
                let dmin_w = u16::from_le_bytes([blk[2], blk[3]]);
                let pos_t = q24_40_term_from_f16_pair(i64::from(pos_dot), d_w, xb.d_f16_bits);
                let min_t = q24_40_term_from_f16_pair(i64::from(min_dot), dmin_w, xb.d_f16_bits);
                acc = acc.saturating_add(pos_t.saturating_sub(min_t));
            }
            _ => return 0,
        }
    }
    acc
}

#[inline]
pub(super) const fn weakest_backend(a: SimdLutBackend, b: SimdLutBackend) -> SimdLutBackend {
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
