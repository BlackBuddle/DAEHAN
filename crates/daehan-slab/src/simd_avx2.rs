// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Quarantined `x86_64` `AVX2` overflow-safe `i16`-split 1.58-bit ternary LUT kernels
//! and Safe Baseline Fallback circuit-breaker (`[N2]`, `[Major-3a]`).
//!
//! `unsafe` is strictly isolated to this module (and `aligned_arena.rs`).

#![allow(unsafe_code)]

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use daehan_contract::crc32c;
use daehan_core::{
    decode_trit_code, encode_trit, ternary_dot_packed_i32, vq165_dot_packed_scalar_i32,
    vq165_gemv_scalar_f32, vq165_packed_row_bytes, VQ165_BLOCK_BYTES, VQ165_BLOCK_WEIGHTS,
};

use crate::simd_avx512::{host_supports_avx512_vbmi_vnni, AVX512_SLICE_ALIGN_BYTES};
#[cfg(target_arch = "x86_64")]
use crate::simd_avx512::{vq165_dot_packed_avx512, vq165_gemv_avx512};

/// Required SIMD alignment (bytes) enforced by the checked AVX2 fast path.
pub const AVX2_SLICE_ALIGN_BYTES: usize = 32;

/// Runtime CPUID check verifying `AVX2` support (`x86` / `x86_64`).
#[must_use]
pub fn host_supports_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Runtime CPUID check verifying `AVX2 + AVX-VNNI` (`{vex} vpdpbusd`, `_mm256_dpbusd_avx_epi32`)
/// on `x86_64` (e.g. Intel 12th/13th/14th-Gen hybrid P-cores).
#[must_use]
pub fn host_supports_avx2_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Horizontal signed `i8 -> i32` vector sum using `AVX-VNNI` `{vex} vpdpbusd(1u8, x_i8)`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
pub(crate) unsafe fn sum_i8_slice_avx2_vnni(xs: &[i8]) -> i32 {
    use core::arch::x86_64::*;

    let ones_u8 = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_si256();
    let mut off = 0usize;
    let ptr = xs.as_ptr();
    while off + 32 <= xs.len() {
        let vx = _mm256_loadu_si256(ptr.add(off).cast::<__m256i>());
        acc = _mm256_dpbusd_avx_epi32(acc, ones_u8, vx);
        off += 32;
    }
    let mut total = hsum_epi32_avx2(acc);
    while off < xs.len() {
        total = total.wrapping_add(i32::from(*ptr.add(off)));
        off += 1;
    }
    total
}

/// Compute `128 * sum(activations_i8)` using `AVX-VNNI` `{vex} vpdpbusd` when available, falling
/// back to wrapping scalar `i32` accumulation (`0`-LSB exact).
#[inline]
#[must_use]
pub fn sum_i8_x128_fast(activations_i8: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID verified `avx2` + `avxvnni`.
        return unsafe { sum_i8_slice_avx2_vnni(activations_i8).wrapping_mul(128) };
    }
    let mut s = 0i32;
    for &x in activations_i8 {
        s = s.wrapping_add(i32::from(x));
    }
    s.wrapping_mul(128)
}

/// Safely prefetch `bytes` into CPU L3 cache (`_MM_HINT_T2`) at 64-byte cacheline stride.
///
/// Guarded by `#[cfg(target_arch = "x86_64")]` with a deterministic no-op fallback on other
/// architectures. Safe on empty, unaligned, or arbitrary-length slices (`0 B` heap alloc).
#[inline]
pub fn prefetch_slice_l3(bytes: &[u8]) {
    prefetch_slice_impl(bytes, false);
}

/// Safely prefetch `bytes` into CPU L2 cache (`_MM_HINT_T1`) at 64-byte cacheline stride.
///
/// Guarded by `#[cfg(target_arch = "x86_64")]` with a deterministic no-op fallback on other
/// architectures. Safe on empty, unaligned, or arbitrary-length slices (`0 B` heap alloc).
#[inline]
pub fn prefetch_slice_l2(bytes: &[u8]) {
    prefetch_slice_impl(bytes, true);
}

#[inline]
fn prefetch_slice_impl(bytes: &[u8], l2_hint: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T1, _MM_HINT_T2};
        let len = bytes.len();
        if len == 0 {
            return;
        }
        let ptr = bytes.as_ptr();
        let mut off = 0usize;
        if l2_hint {
            while off < len {
                // SAFETY: `off < len`, so `ptr.add(off)` is within the valid byte slice;
                // `_mm_prefetch` is a non-faulting architectural hint.
                unsafe {
                    _mm_prefetch(ptr.add(off).cast::<i8>(), _MM_HINT_T1);
                }
                off = off.saturating_add(64);
            }
        } else {
            while off < len {
                // SAFETY: `off < len`, so `ptr.add(off)` is within the valid byte slice;
                // `_mm_prefetch` is a non-faulting architectural hint.
                unsafe {
                    _mm_prefetch(ptr.add(off).cast::<i8>(), _MM_HINT_T2);
                }
                off = off.saturating_add(64);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (bytes, l2_hint);
    }
}

/// Checked number of tiled packed bytes required for a `(rows, cols)` ternary matrix
/// (`32`-row blocks x `ceil(cols / 4)` column groups x `32` bytes), returning `None` on overflow.
#[must_use]
pub const fn packed_gemv_tiled_len_checked(rows: usize, cols: usize) -> Option<usize> {
    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);
    match row_blocks.checked_mul(col_groups) {
        Some(blocks) => blocks.checked_mul(32),
        None => None,
    }
}

/// Number of tiled packed bytes required for a `(rows, cols)` ternary matrix
/// (`32`-row blocks x `ceil(cols / 4)` column groups x `32` bytes).
/// Saturates to `usize::MAX` on overflow instead of wrapping (`ENG-14`).
#[must_use]
pub const fn packed_gemv_tiled_len(rows: usize, cols: usize) -> usize {
    match packed_gemv_tiled_len_checked(rows, cols) {
        Some(n) => n,
        None => usize::MAX,
    }
}

/// Checked scratch buffer length (bytes) required by the zero-alloc `i16`-split 2-weight LUT GEMV.
#[must_use]
pub const fn lut_scratch_len_checked(cols: usize) -> Option<usize> {
    match cols.div_ceil(4).checked_mul(2) {
        Some(pairs) => pairs.checked_mul(32),
        None => None,
    }
}

/// Scratch buffer length (bytes) required by the zero-alloc `i16`-split 2-weight LUT GEMV.
/// Saturates to `usize::MAX` on overflow instead of wrapping (`ENG-14`).
#[must_use]
pub const fn lut_scratch_len(cols: usize) -> usize {
    match lut_scratch_len_checked(cols) {
        Some(n) => n,
        None => usize::MAX,
    }
}

/// Pack a row-major `rows x cols` trit matrix (`{-1, 0, +1}`) into the `32`-row-tiled
/// 4-trit/byte format consumed by `gemv_tiled_checked` (zero heap allocation).
pub fn pack_gemv_tiled_into(weights_row_major: &[i8], rows: usize, cols: usize, out: &mut [u8]) {
    let needed = packed_gemv_tiled_len_checked(rows, cols).expect("packed_gemv_tiled_len overflow");
    let total_weights = rows
        .checked_mul(cols)
        .expect("weights_row_major size overflow");
    assert!(
        weights_row_major.len() >= total_weights,
        "weights_row_major too small"
    );
    assert!(out.len() >= needed, "tiled output buffer too small");
    out[..needed].fill(0);

    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);

    for rb in 0..row_blocks {
        for cg in 0..col_groups {
            let block_base = (rb * col_groups + cg) * 32;
            let c_base = cg * 4;
            for r_off in 0..32 {
                let r = rb * 32 + r_off;
                if r >= rows {
                    continue;
                }
                let row_start = r * cols;
                let mut packed = 0u8;
                for j in 0..4 {
                    let c = c_base + j;
                    if c < cols {
                        packed |= encode_trit(weights_row_major[row_start + c]) << (2 * j);
                    }
                }
                out[block_base + r_off] = packed;
            }
        }
    }
}

/// Build the overflow-safe `i16`-split 2-weight LUT tables (`lut_lo`, `lut_hi`) for `activations_i8`.
///
/// Each 2-trit nibble `nib = (c1 << 2) | c0` spans `[-256, +256]`, which NEVER overflows `i16`
/// (unlike signed `i8` which overflows on `[-512, +508]`). Reserved code `0b11` maps to `0`.
#[inline]
pub fn build_i16_split_luts(activations_i8: &[i8], cols: usize, lut_scratch: &mut [u8]) {
    let col_groups = cols.div_ceil(4);
    let total_pairs = col_groups
        .checked_mul(2)
        .expect("build_i16_split_luts pair count overflow");
    let needed_lut = total_pairs
        .checked_mul(32)
        .expect("build_i16_split_luts scratch length overflow");
    assert!(lut_scratch.len() >= needed_lut, "lut_scratch too small");

    for pair_idx in 0..total_pairs {
        let c0 = pair_idx * 2;
        let c1 = c0 + 1;
        let x0: i16 = if c0 < cols {
            i16::from(activations_i8[c0])
        } else {
            0
        };
        let x1: i16 = if c1 < cols {
            i16::from(activations_i8[c1])
        } else {
            0
        };

        // 4-bit nibble index = (code1 << 2) | code0, with 0b11 -> 0 deterministically.
        let s: [i16; 16] = [
            0,        // 00_00:  0,  0
            x0,       // 00_01: +1,  0
            -x0,      // 00_10: -1,  0
            0,        // 00_11:  0,  0 (0b11 normalized)
            x1,       // 01_00:  0, +1
            x0 + x1,  // 01_01: +1, +1
            -x0 + x1, // 01_10: -1, +1
            x1,       // 01_11:  0, +1
            -x1,      // 10_00:  0, -1
            x0 - x1,  // 10_01: +1, -1
            -x0 - x1, // 10_10: -1, -1
            -x1,      // 10_11:  0, -1
            0,        // 11_00:  0,  0
            x0,       // 11_01: +1,  0
            -x0,      // 11_10: -1,  0
            0,        // 11_11:  0,  0
        ];

        let base = pair_idx * 32;
        for nib in 0..16 {
            let bits = s[nib] as u16;
            lut_scratch[base + nib] = (bits & 0x00FF) as u8;
            lut_scratch[base + 16 + nib] = (bits >> 8) as u8;
        }
    }
}

/// Zero-allocation scalar reference GEMV on the `32`-row-tiled weight layout (`0b11 -> 0`).
pub fn gemv_tiled_scalar_i32(
    packed_tiled: &[u8],
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out: &mut [i32],
) {
    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);
    let max_rows = rows.min(out.len());
    out[..max_rows].fill(0);
    let max_cols = cols.min(activations_i8.len());

    for rb in 0..row_blocks {
        let r_start = rb * 32;
        let r_count = (max_rows.saturating_sub(r_start)).min(32);
        if r_count == 0 {
            break;
        }
        for cg in 0..col_groups {
            let Some(blk_off) = rb
                .checked_mul(col_groups)
                .and_then(|n| n.checked_add(cg))
                .and_then(|n| n.checked_mul(32))
            else {
                break;
            };
            if blk_off.checked_add(32).is_none_or(|end| end > packed_tiled.len()) {
                break;
            }
            let c0 = cg * 4;
            let x0 = if c0 < max_cols { i32::from(activations_i8[c0]) } else { 0 };
            let x1 = if c0 + 1 < max_cols { i32::from(activations_i8[c0 + 1]) } else { 0 };
            let x2 = if c0 + 2 < max_cols { i32::from(activations_i8[c0 + 2]) } else { 0 };
            let x3 = if c0 + 3 < max_cols { i32::from(activations_i8[c0 + 3]) } else { 0 };

            for r_off in 0..r_count {
                let b = packed_tiled[blk_off + r_off];
                let w0 = i32::from(decode_trit_code(b));
                let w1 = i32::from(decode_trit_code(b >> 2));
                let w2 = i32::from(decode_trit_code(b >> 4));
                let w3 = i32::from(decode_trit_code(b >> 6));
                let sum = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                out[r_start + r_off] = out[r_start + r_off].wrapping_add(sum);
            }
        }
    }
}

/// Real `x86_64` `AVX2` overflow-safe single-vector 1.58-bit ternary dot product.
///
/// Uses `vpshufb` 2-bit trit decoding (`0b11 -> 0`) + `_mm256_cvtepi8_epi16` widening +
/// `_mm256_madd_epi16` direct `i32` accumulation so `w = -1, x = -128 -> +128` never overflows.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn ternary_dot_packed_avx2(packed_weights: &[u8], activations_i8: &[i8]) -> i32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let max_elems = packed_weights.len().saturating_mul(4);
    let len = activations_i8.len().min(max_elems);
    if len == 0 {
        return 0;
    }

    let w_base = packed_weights.as_ptr();
    let x_base = activations_i8.as_ptr();

    let mask_03 = _mm256_set1_epi8(0x03);
    // 4-entry trit decode LUT in both 128-bit lanes: 0b00->0, 0b01->+1, 0b10->-1, 0b11->0.
    let trit_lut = _mm256_setr_epi8(
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut idx = 0usize;

    // 128 elements (32 packed weight bytes) per loop iteration.
    while idx + 128 <= len {
        let p = _mm256_loadu_si256(w_base.add(idx >> 2) as *const __m256i);

        let t0 = _mm256_and_si256(p, mask_03);
        let t1 = _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask_03);
        let t2 = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_03);
        let t3 = _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask_03);

        let w0 = _mm256_shuffle_epi8(trit_lut, t0);
        let w1 = _mm256_shuffle_epi8(trit_lut, t1);
        let w2 = _mm256_shuffle_epi8(trit_lut, t2);
        let w3 = _mm256_shuffle_epi8(trit_lut, t3);

        let lo01 = _mm256_unpacklo_epi8(w0, w1);
        let hi01 = _mm256_unpackhi_epi8(w0, w1);
        let lo23 = _mm256_unpacklo_epi8(w2, w3);
        let hi23 = _mm256_unpackhi_epi8(w2, w3);

        // Lane 0: 0..16, 16..32, 32..48, 48..64; Lane 1: 64..80, 80..96, 96..112, 112..128.
        let q0 = _mm256_unpacklo_epi16(lo01, lo23);
        let q1 = _mm256_unpackhi_epi16(lo01, lo23);
        let q2 = _mm256_unpacklo_epi16(hi01, hi23);
        let q3 = _mm256_unpackhi_epi16(hi01, hi23);

        let xp = x_base.add(idx);

        // Lower 64 elements
        let w_00 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q0));
        let x_00 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_00, x_00));

        let w_16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q1));
        let x_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_16, x_16));

        let w_32 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q2));
        let x_32 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(32) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_32, x_32));

        let w_48 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q3));
        let x_48 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(48) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_48, x_48));

        // Upper 64 elements
        let w_64 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q0));
        let x_64 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(64) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_64, x_64));

        let w_80 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q1));
        let x_80 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(80) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_80, x_80));

        let w_96 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q2));
        let x_96 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(96) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_96, x_96));

        let w_112 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q3));
        let x_112 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(112) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_112, x_112));

        idx += 128;
    }

    // 32-element (8 packed bytes) medium-tail AVX2 loop.
    let mask_03_128 = _mm_set1_epi8(0x03);
    let trit_lut_128 = _mm_setr_epi8(0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    while idx + 32 <= len {
        let raw64 = core::ptr::read_unaligned(w_base.add(idx >> 2) as *const i64);
        let p = _mm_cvtsi64_si128(raw64);

        let t0 = _mm_and_si128(p, mask_03_128);
        let t1 = _mm_and_si128(_mm_srli_epi16::<2>(p), mask_03_128);
        let t2 = _mm_and_si128(_mm_srli_epi16::<4>(p), mask_03_128);
        let t3 = _mm_and_si128(_mm_srli_epi16::<6>(p), mask_03_128);

        let w0 = _mm_shuffle_epi8(trit_lut_128, t0);
        let w1 = _mm_shuffle_epi8(trit_lut_128, t1);
        let w2 = _mm_shuffle_epi8(trit_lut_128, t2);
        let w3 = _mm_shuffle_epi8(trit_lut_128, t3);

        let lo01 = _mm_unpacklo_epi8(w0, w1);
        let lo23 = _mm_unpacklo_epi8(w2, w3);
        let q0 = _mm_unpacklo_epi16(lo01, lo23);
        let q1 = _mm_unpackhi_epi16(lo01, lo23);

        let xp = x_base.add(idx);
        let w_a = _mm256_cvtepi8_epi16(q0);
        let x_a = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_a, x_a));

        let w_b = _mm256_cvtepi8_epi16(q1);
        let x_b = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_b, x_b));

        idx += 32;
    }

    // Horizontal reduction of acc0 + acc1 -> scalar i32.
    let sum256 = _mm256_add_epi32(acc0, acc1);
    let lo128 = _mm256_castsi256_si128(sum256);
    let hi128 = _mm256_extracti128_si256::<1>(sum256);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    let sum32 = _mm_add_epi32(sum64, shuf2);
    let mut total = _mm_cvtsi128_si32(sum32);

    // Exact non-32-multiple tail handled via scalar reference.
    if idx < len {
        total = total.wrapping_add(ternary_dot_packed_i32(
            &packed_weights[idx >> 2..],
            &activations_i8[idx..len],
        ));
    }
    total
}

/// Real `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`) overflow-safe 1.58-bit ternary dot product
/// (`0`-LSB exact vs [`ternary_dot_packed_avx2`] and scalar `ternary_dot_packed_i32`).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn ternary_dot_packed_avx2_vnni(packed_weights: &[u8], activations_i8: &[i8]) -> i32 {
    use core::arch::x86_64::*;

    let max_elems = packed_weights.len().saturating_mul(4);
    let len = activations_i8.len().min(max_elems);
    if len == 0 {
        return 0;
    }

    let simd_len = len & !127;
    let mut total = 0i32;
    if simd_len > 0 {
        let w_base = packed_weights.as_ptr();
        let x_base = activations_i8.as_ptr();
        let mask_03 = _mm256_set1_epi8(0x03);
        // +1-biased unsigned trit decode LUT: 0b00->1, 0b01->2, 0b10->0, 0b11->1.
        let trit_lut_u8 = _mm256_setr_epi8(
            1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        );
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut idx = 0usize;

        while idx + 128 <= simd_len {
            let p = _mm256_loadu_si256(w_base.add(idx >> 2).cast::<__m256i>());
            let t0 = _mm256_and_si256(p, mask_03);
            let t1 = _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask_03);
            let t2 = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_03);
            let t3 = _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask_03);

            let w0 = _mm256_shuffle_epi8(trit_lut_u8, t0);
            let w1 = _mm256_shuffle_epi8(trit_lut_u8, t1);
            let w2 = _mm256_shuffle_epi8(trit_lut_u8, t2);
            let w3 = _mm256_shuffle_epi8(trit_lut_u8, t3);

            let lo01 = _mm256_unpacklo_epi8(w0, w1);
            let hi01 = _mm256_unpackhi_epi8(w0, w1);
            let lo23 = _mm256_unpacklo_epi8(w2, w3);
            let hi23 = _mm256_unpackhi_epi8(w2, w3);

            let q0 = _mm256_unpacklo_epi16(lo01, lo23);
            let q1 = _mm256_unpackhi_epi16(lo01, lo23);
            let q2 = _mm256_unpacklo_epi16(hi01, hi23);
            let q3 = _mm256_unpackhi_epi16(hi01, hi23);

            let u0 = _mm256_permute2x128_si256::<0x20>(q0, q1);
            let u1 = _mm256_permute2x128_si256::<0x20>(q2, q3);
            let u2 = _mm256_permute2x128_si256::<0x31>(q0, q1);
            let u3 = _mm256_permute2x128_si256::<0x31>(q2, q3);

            let xp = x_base.add(idx);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, u0, _mm256_loadu_si256(xp.cast::<__m256i>()));
            acc1 = _mm256_dpbusd_avx_epi32(
                acc1,
                u1,
                _mm256_loadu_si256(xp.add(32).cast::<__m256i>()),
            );
            acc0 = _mm256_dpbusd_avx_epi32(
                acc0,
                u2,
                _mm256_loadu_si256(xp.add(64).cast::<__m256i>()),
            );
            acc1 = _mm256_dpbusd_avx_epi32(
                acc1,
                u3,
                _mm256_loadu_si256(xp.add(96).cast::<__m256i>()),
            );

            idx += 128;
        }
        let biased = hsum_epi32_avx2(_mm256_add_epi32(acc0, acc1));
        let sum_x = sum_i8_slice_avx2_vnni(&activations_i8[..simd_len]);
        total = biased.wrapping_sub(sum_x);
    }

    if simd_len < len {
        total = total.wrapping_add(ternary_dot_packed_avx2(
            &packed_weights[simd_len >> 2..],
            &activations_i8[simd_len..len],
        ));
    }
    total
}

/// Real `x86_64` `AVX2` overflow-safe `i16`-split `vpshufb` 1.58-bit ternary LUT GEMV.
///
/// Splits each 4-weight byte into two 2-weight nibbles; each nibble indexes split `lut_lo`/`lut_hi`
/// tables via `_mm256_shuffle_epi8`, reconstructs exact `i16` values via `_mm256_unpack{lo,hi}_epi8`
/// (`[-256, +256]` — zero `i8` overflow!), and flushes every `<= 64` pairs into `i32` accumulators.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn ternary_gemv_lut_avx2(
    packed_tiled: &[u8],
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out: &mut [i32],
    lut_scratch: &mut [u8],
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    if rows == 0 || cols == 0 {
        return;
    }
    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);
    let row_block_stride = col_groups
        .checked_mul(32)
        .expect("ternary_gemv_lut_avx2 row_block_stride overflow");
    let needed_weights = row_blocks
        .checked_mul(row_block_stride)
        .expect("ternary_gemv_lut_avx2 packed_tiled size overflow");
    let needed_lut = lut_scratch_len_checked(cols).expect("ternary_gemv_lut_avx2 lut_scratch overflow");
    assert!(packed_tiled.len() >= needed_weights);
    assert!(out.len() >= rows);
    assert!(activations_i8.len() >= cols);
    assert!(lut_scratch.len() >= needed_lut);

    build_i16_split_luts(activations_i8, cols, lut_scratch);

    let w_base = packed_tiled.as_ptr();
    let lut_base = lut_scratch.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);

    // 32 column groups = 64 2-weight pairs; max |acc16| <= 64 * 256 = 16,384 <= 32,767 (zero overflow).
    const CHUNK_GROUPS: usize = 32;

    for rb in 0..row_blocks {
        let mut acc32_0 = _mm256_setzero_si256(); // rows  0..8
        let mut acc32_1 = _mm256_setzero_si256(); // rows  8..16
        let mut acc32_2 = _mm256_setzero_si256(); // rows 16..24
        let mut acc32_3 = _mm256_setzero_si256(); // rows 24..32

        let rb_w_base = w_base.add(rb * row_block_stride);
        let mut cg_start = 0usize;
        while cg_start < col_groups {
            let cg_end = (cg_start + CHUNK_GROUPS).min(col_groups);
            let mut acc16_lo = _mm256_setzero_si256();
            let mut acc16_hi = _mm256_setzero_si256();

            let mut cg = cg_start;
            while cg < cg_end {
                let w = _mm256_loadu_si256(rb_w_base.add(cg * 32) as *const __m256i);
                let idx0 = _mm256_and_si256(w, mask_0f);
                let idx1 = _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask_0f);

                // Pair 0 (low nibble)
                let lp0 = lut_base.add((cg * 2) * 32);
                let t0_lo_128 = _mm_loadu_si128(lp0 as *const __m128i);
                let t0_hi_128 = _mm_loadu_si128(lp0.add(16) as *const __m128i);
                let t0_lo = _mm256_broadcastsi128_si256(t0_lo_128);
                let t0_hi = _mm256_broadcastsi128_si256(t0_hi_128);
                let p0_lo = _mm256_shuffle_epi8(t0_lo, idx0);
                let p0_hi = _mm256_shuffle_epi8(t0_hi, idx0);
                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_unpacklo_epi8(p0_lo, p0_hi));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_unpackhi_epi8(p0_lo, p0_hi));

                // Pair 1 (high nibble)
                let lp1 = lp0.add(32);
                let t1_lo_128 = _mm_loadu_si128(lp1 as *const __m128i);
                let t1_hi_128 = _mm_loadu_si128(lp1.add(16) as *const __m128i);
                let t1_lo = _mm256_broadcastsi128_si256(t1_lo_128);
                let t1_hi = _mm256_broadcastsi128_si256(t1_hi_128);
                let p1_lo = _mm256_shuffle_epi8(t1_lo, idx1);
                let p1_hi = _mm256_shuffle_epi8(t1_hi, idx1);
                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_unpacklo_epi8(p1_lo, p1_hi));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_unpackhi_epi8(p1_lo, p1_hi));

                cg += 1;
            }

            // Widen exact i16 accumulators into i32 accumulators (lane mapping preserved).
            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            acc32_2 = _mm256_add_epi32(
                acc32_2,
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16_lo)),
            );
            acc32_3 = _mm256_add_epi32(
                acc32_3,
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16_hi)),
            );

            cg_start = cg_end;
        }

        let r_start = rb * 32;
        if r_start + 32 <= rows {
            let out_ptr = out.as_mut_ptr().add(r_start);
            _mm256_storeu_si256(out_ptr as *mut __m256i, acc32_0);
            _mm256_storeu_si256(out_ptr.add(8) as *mut __m256i, acc32_1);
            _mm256_storeu_si256(out_ptr.add(16) as *mut __m256i, acc32_2);
            _mm256_storeu_si256(out_ptr.add(24) as *mut __m256i, acc32_3);
        } else {
            let mut tmp = [0i32; 32];
            let tp = tmp.as_mut_ptr();
            _mm256_storeu_si256(tp as *mut __m256i, acc32_0);
            _mm256_storeu_si256(tp.add(8) as *mut __m256i, acc32_1);
            _mm256_storeu_si256(tp.add(16) as *mut __m256i, acc32_2);
            _mm256_storeu_si256(tp.add(24) as *mut __m256i, acc32_3);
            let rem = rows - r_start;
            out[r_start..rows].copy_from_slice(&tmp[..rem]);
        }
    }
}

/// Runtime CPUID dispatcher with fail-closed Safe Baseline Fallback circuit-breaker.
///
/// Any missing AVX2 feature, corrupt CRC32C, unaligned slice (`ptr % 32 != 0`), truncated buffer,
/// or non-finite (`NaN`/`Inf`) activation scale atomically routes to scalar `daehan_core` and
/// increments `fallback_count`.
#[derive(Debug)]
pub struct TernaryLutDispatcher {
    avx2_vnni_available: bool,
    avx2_available: bool,
    force_scalar: AtomicBool,
    force_pure_avx2: AtomicBool,
    avx2_vnni_calls: AtomicU64,
    avx2_calls: AtomicU64,
    fallback_count: AtomicU64,
}

impl Default for TernaryLutDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl TernaryLutDispatcher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            avx2_vnni_available: host_supports_avx2_vnni(),
            avx2_available: host_supports_avx2(),
            force_scalar: AtomicBool::new(false),
            force_pure_avx2: AtomicBool::new(false),
            avx2_vnni_calls: AtomicU64::new(0),
            avx2_calls: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub const fn avx2_vnni_available(&self) -> bool {
        self.avx2_vnni_available
    }

    #[must_use]
    pub const fn avx2_available(&self) -> bool {
        self.avx2_available
    }

    pub fn set_force_scalar(&self, force: bool) {
        self.force_scalar.store(force, Ordering::Release);
    }

    pub fn set_force_pure_avx2(&self, force: bool) {
        self.force_pure_avx2.store(force, Ordering::Release);
    }

    #[must_use]
    pub fn avx2_vnni_calls(&self) -> u64 {
        self.avx2_vnni_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn avx2_calls(&self) -> u64 {
        self.avx2_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn fallback_count(&self) -> u64 {
        self.fallback_count.load(Ordering::Acquire)
    }

    /// Checked single-vector dot product returning `(result_i32, used_avx2)`.
    #[must_use]
    pub fn dot_packed_checked(
        &self,
        packed_weights: &[u8],
        activations_i8: &[i8],
        expected_crc32c: Option<u32>,
        activation_scale: f32,
    ) -> (i32, bool) {
        let required_bytes = activations_i8.len().div_ceil(4);
        let aligned = (packed_weights.as_ptr() as usize) % AVX2_SLICE_ALIGN_BYTES == 0;
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_weights) == exp,
            None => true,
        };
        let can_use_avx2 = self.avx2_available
            && !self.force_scalar.load(Ordering::Acquire)
            && activation_scale.is_finite()
            && packed_weights.len() >= required_bytes
            && aligned
            && crc_ok;

        if !can_use_avx2 {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            return (ternary_dot_packed_i32(packed_weights, activations_i8), false);
        }

        #[cfg(target_arch = "x86_64")]
        if self.avx2_vnni_available && !self.force_pure_avx2.load(Ordering::Acquire) {
            self.avx2_vnni_calls.fetch_add(1, Ordering::AcqRel);
            self.avx2_calls.fetch_add(1, Ordering::AcqRel);
            // SAFETY: CPUID verified `avx2` + `avxvnni`.
            let res = unsafe { ternary_dot_packed_avx2_vnni(packed_weights, activations_i8) };
            return (res, true);
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            self.avx2_calls.fetch_add(1, Ordering::AcqRel);
            // SAFETY: `self.avx2_available` was confirmed via `is_x86_feature_detected!("avx2")`.
            let res = unsafe { ternary_dot_packed_avx2(packed_weights, activations_i8) };
            (res, true)
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            (ternary_dot_packed_i32(packed_weights, activations_i8), false)
        }
    }

    /// Checked `32`-row-tiled `i16`-split LUT GEMV returning `used_avx2` (`true` = AVX2, `false` = fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_tiled_checked(
        &self,
        packed_tiled: &[u8],
        activations_i8: &[i8],
        rows: usize,
        cols: usize,
        out: &mut [i32],
        lut_scratch: &mut [u8],
        expected_crc32c: Option<u32>,
        activation_scale: f32,
    ) -> bool {
        let needed_weights = packed_gemv_tiled_len_checked(rows, cols);
        let needed_lut = lut_scratch_len_checked(cols);
        let aligned = (packed_tiled.as_ptr() as usize) % AVX2_SLICE_ALIGN_BYTES == 0;
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_tiled) == exp,
            None => true,
        };
        let can_use_avx2 = self.avx2_available
            && !self.force_scalar.load(Ordering::Acquire)
            && activation_scale.is_finite()
            && needed_weights.is_some_and(|n| packed_tiled.len() >= n)
            && activations_i8.len() >= cols
            && out.len() >= rows
            && needed_lut.is_some_and(|n| lut_scratch.len() >= n)
            && aligned
            && crc_ok;

        if !can_use_avx2 {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            gemv_tiled_scalar_i32(packed_tiled, activations_i8, rows, cols, out);
            return false;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            self.avx2_calls.fetch_add(1, Ordering::AcqRel);
            // SAFETY: `self.avx2_available` verified and all slice bounds checked above.
            unsafe {
                ternary_gemv_lut_avx2(packed_tiled, activations_i8, rows, cols, out, lut_scratch);
            }
            true
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            gemv_tiled_scalar_i32(packed_tiled, activations_i8, rows, cols, out);
            false
        }
    }
}

/// Scalar `Q4_0`-layout INT4 dequantize-FMA GEMV baseline (group size 32: low nibbles `0..16`, high nibbles `16..32`).
pub fn int4_dequant_fma_gemv_scalar(
    packed_i4: &[u8],
    block_scales: &[f32],
    acts_f32: &[f32],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    assert_eq!(cols % 32, 0, "cols must be a multiple of 32");
    if rows == 0 || cols == 0 {
        return;
    }
    let row_bytes = cols / 2;
    let blocks_per_row = cols / 32;
    let needed_i4 = rows
        .checked_mul(row_bytes)
        .expect("int4_dequant_fma_gemv_scalar packed_i4 size overflow");
    let needed_scales = rows
        .checked_mul(blocks_per_row)
        .expect("int4_dequant_fma_gemv_scalar block_scales size overflow");
    assert!(packed_i4.len() >= needed_i4);
    assert!(block_scales.len() >= needed_scales);
    assert!(acts_f32.len() >= cols);
    assert!(out_f32.len() >= rows);

    for r in 0..rows {
        let w_row = &packed_i4[r * row_bytes..(r + 1) * row_bytes];
        let s_row = &block_scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            let scale = s_row[b];
            let w_blk = &w_row[b * 16..(b + 1) * 16];
            let x_blk = &acts_f32[b * 32..(b + 1) * 32];
            let mut blk_acc = 0.0f32;
            for j in 0..16 {
                let p = w_blk[j];
                let q_lo = ((p & 0x0F) as i32) - 8;
                let q_hi = ((p >> 4) as i32) - 8;
                blk_acc += (q_lo as f32) * x_blk[j];
                blk_acc += (q_hi as f32) * x_blk[j + 16];
            }
            acc += blk_acc * scale;
        }
        out_f32[r] = acc;
    }
}

/// Equal-ISA `AVX2+FMA` `Q4_0`-layout INT4 dequantize-FMA GEMV baseline (fair comparison).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn int4_dequant_fma_gemv_avx2(
    packed_i4: &[u8],
    block_scales: &[f32],
    acts_f32: &[f32],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    assert_eq!(cols % 32, 0, "cols must be a multiple of 32");
    if rows == 0 || cols == 0 {
        return;
    }
    let row_bytes = cols / 2;
    let blocks_per_row = cols / 32;
    let needed_i4 = rows
        .checked_mul(row_bytes)
        .expect("int4_dequant_fma_gemv_avx2 packed_i4 size overflow");
    let needed_scales = rows
        .checked_mul(blocks_per_row)
        .expect("int4_dequant_fma_gemv_avx2 block_scales size overflow");
    assert!(packed_i4.len() >= needed_i4);
    assert!(block_scales.len() >= needed_scales);
    assert!(acts_f32.len() >= cols);
    assert!(out_f32.len() >= rows);

    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm_set1_epi8(8);

    let w_base = packed_i4.as_ptr();
    let s_base = block_scales.as_ptr();
    let x_base = acts_f32.as_ptr();

    for r in 0..rows {
        let w_row = w_base.add(r * row_bytes);
        let s_row = s_base.add(r * blocks_per_row);
        let mut row_acc = _mm256_setzero_ps();

        for b in 0..blocks_per_row {
            let raw = _mm_loadu_si128(w_row.add(b * 16) as *const __m128i);
            let lo16 = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), bias_8);
            let hi16 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), bias_8);

            let xp = x_base.add(b * 32);
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
            let x0 = _mm256_loadu_ps(xp);
            let mut blk = _mm256_mul_ps(w0, x0);

            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16)));
            let x1 = _mm256_loadu_ps(xp.add(8));
            blk = _mm256_fmadd_ps(w1, x1, blk);

            let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
            let x2 = _mm256_loadu_ps(xp.add(16));
            blk = _mm256_fmadd_ps(w2, x2, blk);

            let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16)));
            let x3 = _mm256_loadu_ps(xp.add(24));
            blk = _mm256_fmadd_ps(w3, x3, blk);

            let scale_v = _mm256_set1_ps(*s_row.add(b));
            row_acc = _mm256_fmadd_ps(blk, scale_v, row_acc);
        }

        // Horizontal f32 sum of 8 lanes
        let lo128 = _mm256_castps256_ps128(row_acc);
        let hi128 = _mm256_extractf128_ps::<1>(row_acc);
        let sum128 = _mm_add_ps(lo128, hi128);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let total = _mm_add_ss(sums, shuf2);
        out_f32[r] = _mm_cvtss_f32(total);
    }
}

/// Safe runtime dispatcher for the equal-ISA `AVX2+FMA` INT4 dequantize-FMA baseline.
/// Returns `true` if `AVX2+FMA` executed, `false` if scalar fallback ran.
pub fn int4_dequant_fma_gemv_checked(
    packed_i4: &[u8],
    block_scales: &[f32],
    acts_f32: &[f32],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPUID verified both `avx2` and `fma`.
            unsafe {
                int4_dequant_fma_gemv_avx2(packed_i4, block_scales, acts_f32, rows, cols, out_f32);
            }
            return true;
        }
    }
    int4_dequant_fma_gemv_scalar(packed_i4, block_scales, acts_f32, rows, cols, out_f32);
    false
}

// ============================================================================
// 1.65-bit 64-Entry VQ-LUT AVX2 Fallback + Unified AVX-512 -> AVX2 -> Scalar Ladder
// ============================================================================

/// Active SIMD ISA tier selected at runtime by [`Vq165LutDispatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLutBackend {
    Avx512VbmiVnni,
    Avx2,
    ScalarFallback,
}

/// Bit-exact `x86_64` `AVX2` `1.65-bit` 64-entry VQ-LUT single-row dot product.
///
/// Consumes the identical `192 B` (`256`-weight) canonical block layout as `AVX-512 VBMI+VNNI`
/// using 4-way `_mm256_shuffle_epi8` + `_mm256_blendv_epi8` codebook lookup and overflow-free
/// `u_half = x_u8 >> 1` (`0..127`) + `u_lsb = x_u8 & 1` (`0..1`) `_mm256_maddubs_epi16` widening
/// (`max |pair| <= 32,512 <= 32,767` -> zero `i16` saturation across all `i8 x i8` values!).
///
/// # Safety
/// Caller MUST confirm `std::is_x86_feature_detected!("avx2")` returned `true`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn vq165_dot_packed_avx2(
    packed_row: &[u8],
    codebook_64: &[i8; 64],
    activations_i8: &[i8],
) -> i32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let cols = activations_i8.len();
    if cols == 0 {
        return 0;
    }
    let num_blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let avail_blocks = packed_row.len() / VQ165_BLOCK_BYTES;
    let blocks = num_blocks.min(avail_blocks);
    if blocks == 0 {
        return 0;
    }

    let cb_ptr = codebook_64.as_ptr();
    let tbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.cast::<__m128i>()));
    let tbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.add(16).cast::<__m128i>()));
    let tbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.add(32).cast::<__m128i>()));
    let tbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.add(48).cast::<__m128i>()));

    let mask_3f = _mm256_set1_epi8(0x3F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_3c = _mm256_set1_epi8(0x3C);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let mask_7f = _mm256_set1_epi8(0x7F);
    let mask_01 = _mm256_set1_epi8(0x01);
    let bit4 = _mm256_set1_epi8(0x10);
    let bit5 = _mm256_set1_epi8(0x20);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let bias_80 = _mm256_set1_epi8(-128i8);

    let mut acc_half = _mm256_setzero_si256();
    let mut acc_lsb = _mm256_setzero_si256();
    let mut acc_w = _mm256_setzero_si256();

    let w_base = packed_row.as_ptr();
    let x_base = activations_i8.as_ptr();

    for blk in 0..blocks {
        let wp = w_base.add(blk * VQ165_BLOCK_BYTES);
        let col_base = blk * VQ165_BLOCK_WEIGHTS;

        let mut tail_buf = [0x80u8; VQ165_BLOCK_WEIGHTS];
        let full_block = col_base
            .checked_add(VQ165_BLOCK_WEIGHTS)
            .is_some_and(|end| end <= cols);
        if !full_block {
            let rem = cols - col_base;
            for k in 0..rem {
                tail_buf[k] = (activations_i8[col_base + k] as u8) ^ 0x80;
            }
        }

        for half in 0..2usize {
            let h_off = half * 32;
            let b0 = _mm256_loadu_si256(wp.add(h_off).cast::<__m256i>());
            let b1 = _mm256_loadu_si256(wp.add(64 + h_off).cast::<__m256i>());
            let b2 = _mm256_loadu_si256(wp.add(128 + h_off).cast::<__m256i>());

            let idx0 = _mm256_and_si256(b0, mask_3f);
            let idx1 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<6>(b0), mask_03),
                _mm256_and_si256(_mm256_slli_epi16::<2>(b1), mask_3c),
            );
            let idx2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(b1), mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<4>(b2), mask_30),
            );
            let idx3 = _mm256_and_si256(_mm256_srli_epi16::<2>(b2), mask_3f);

            let idxs = [idx0, idx1, idx2, idx3];
            for (q, &ix) in idxs.iter().enumerate() {
                let lo = _mm256_and_si256(ix, mask_0f);
                let r0 = _mm256_shuffle_epi8(tbl0, lo);
                let r1 = _mm256_shuffle_epi8(tbl1, lo);
                let r2 = _mm256_shuffle_epi8(tbl2, lo);
                let r3 = _mm256_shuffle_epi8(tbl3, lo);
                let m4 = _mm256_cmpeq_epi8(_mm256_and_si256(ix, bit4), bit4);
                let m5 = _mm256_cmpeq_epi8(_mm256_and_si256(ix, bit5), bit5);
                let r01 = _mm256_blendv_epi8(r0, r1, m4);
                let r23 = _mm256_blendv_epi8(r2, r3, m4);
                let w_val = _mm256_blendv_epi8(r01, r23, m5);

                let x_off = q * 64 + h_off;
                let x_u8 = if full_block {
                    _mm256_xor_si256(
                        _mm256_loadu_si256(x_base.add(col_base + x_off).cast::<__m256i>()),
                        bias_80,
                    )
                } else {
                    _mm256_loadu_si256(tail_buf.as_ptr().add(x_off).cast::<__m256i>())
                };

                let u_half = _mm256_and_si256(_mm256_srli_epi16::<1>(x_u8), mask_7f);
                let u_lsb = _mm256_and_si256(x_u8, mask_01);

                let p_half = _mm256_maddubs_epi16(u_half, w_val);
                let p_lsb = _mm256_maddubs_epi16(u_lsb, w_val);
                let p_w = _mm256_maddubs_epi16(ones_u8, w_val);

                acc_half = _mm256_add_epi32(acc_half, _mm256_madd_epi16(p_half, ones_i16));
                acc_lsb = _mm256_add_epi32(acc_lsb, _mm256_madd_epi16(p_lsb, ones_i16));
                acc_w = _mm256_add_epi32(acc_w, _mm256_madd_epi16(p_w, ones_i16));
            }
        }
    }

    let hsum256 = |v: __m256i| -> i32 {
        let lo128 = _mm256_castsi256_si128(v);
        let hi128 = _mm256_extracti128_si256::<1>(v);
        let s128 = _mm_add_epi32(lo128, hi128);
        let sh1 = _mm_shuffle_epi32::<0b01_00_11_10>(s128);
        let s64 = _mm_add_epi32(s128, sh1);
        let sh2 = _mm_shuffle_epi32::<0b00_00_00_01>(s64);
        _mm_cvtsi128_si32(_mm_add_epi32(s64, sh2))
    };

    let sum_half = hsum256(acc_half);
    let sum_lsb = hsum256(acc_lsb);
    let sum_w = hsum256(acc_w);
    let sum_xw = sum_half.wrapping_mul(2).wrapping_add(sum_lsb);
    sum_xw.wrapping_sub(sum_w.wrapping_mul(128))
}

/// Zero-allocation `x86_64` `AVX2` `1.65-bit` 64-entry VQ-LUT GEMV (`rows x cols`).
///
/// # Safety
/// Caller MUST confirm `std::is_x86_feature_detected!("avx2")` returned `true`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_avx2(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales: &[f32],
    act_scale: f32,
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    let max_rows = rows.min(out_f32.len());
    let Some(row_bytes) = cols
        .div_ceil(VQ165_BLOCK_WEIGHTS)
        .checked_mul(VQ165_BLOCK_BYTES)
    else {
        out_f32[..max_rows].fill(0.0);
        return;
    };
    let act_slice = &activations_i8[..cols.min(activations_i8.len())];

    for (r, out_slot) in out_f32.iter_mut().enumerate().take(max_rows) {
        let Some(r_off) = r.checked_mul(row_bytes) else {
            *out_slot = 0.0;
            continue;
        };
        let Some(r_end) = r_off.checked_add(row_bytes) else {
            *out_slot = 0.0;
            continue;
        };
        if r_end > packed_matrix.len() {
            *out_slot = 0.0;
            continue;
        }
        let dot = vq165_dot_packed_avx2(&packed_matrix[r_off..r_end], codebook_64, act_slice);
        let r_scale = row_scales.get(r).copied().unwrap_or(1.0);
        *out_slot = (dot as f32) * r_scale * act_scale;
    }
}

/// Shift-MSB `vpblendvb` 64-entry unsigned codebook lookup (`0` extra mask constants).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn lut64_u8_shift_blend_avx2(
    ix: core::arch::x86_64::__m256i,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    mask_0f: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let lo = _mm256_and_si256(ix, mask_0f);
    let r0 = _mm256_shuffle_epi8(utbl0, lo);
    let r1 = _mm256_shuffle_epi8(utbl1, lo);
    let m4 = _mm256_slli_epi16::<3>(ix);
    let r01 = _mm256_blendv_epi8(r0, r1, m4);
    let r2 = _mm256_shuffle_epi8(utbl2, lo);
    let r3 = _mm256_shuffle_epi8(utbl3, lo);
    let r23 = _mm256_blendv_epi8(r2, r3, m4);
    let m5 = _mm256_slli_epi16::<2>(ix);
    _mm256_blendv_epi8(r01, r23, m5)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vq165_accum_one_block_1row_avx2_vnni(
    wp: *const u8,
    xp: *const i8,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    mask_0f: core::arch::x86_64::__m256i,
    mask_3f: core::arch::x86_64::__m256i,
    acc0: &mut core::arch::x86_64::__m256i,
    acc1: &mut core::arch::x86_64::__m256i,
    acc2: &mut core::arch::x86_64::__m256i,
    acc3: &mut core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::*;

    for half in 0..2usize {
        let h_off = half * 32;
        let b0 = _mm256_loadu_si256(wp.add(h_off).cast::<__m256i>());
        let b1 = _mm256_loadu_si256(wp.add(64 + h_off).cast::<__m256i>());
        let b2 = _mm256_loadu_si256(wp.add(128 + h_off).cast::<__m256i>());

        let i0 = _mm256_and_si256(b0, mask_3f);
        let v0 = lut64_u8_shift_blend_avx2(i0, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc0 = _mm256_dpbusd_avx_epi32(
            *acc0,
            v0,
            _mm256_loadu_si256(xp.add(h_off).cast::<__m256i>()),
        );

        let m03 = _mm256_and_si256(_mm256_srli_epi16::<4>(mask_3f), mask_0f);
        let m3c = _mm256_andnot_si256(m03, mask_3f);
        let i1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(b0), m03),
            _mm256_and_si256(_mm256_slli_epi16::<2>(b1), m3c),
        );
        let v1 = lut64_u8_shift_blend_avx2(i1, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc1 = _mm256_dpbusd_avx_epi32(
            *acc1,
            v1,
            _mm256_loadu_si256(xp.add(64 + h_off).cast::<__m256i>()),
        );

        let m30 = _mm256_andnot_si256(mask_0f, mask_3f);
        let i2 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(b1), mask_0f),
            _mm256_and_si256(_mm256_slli_epi16::<4>(b2), m30),
        );
        let v2 = lut64_u8_shift_blend_avx2(i2, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc2 = _mm256_dpbusd_avx_epi32(
            *acc2,
            v2,
            _mm256_loadu_si256(xp.add(128 + h_off).cast::<__m256i>()),
        );

        let i3 = _mm256_and_si256(_mm256_srli_epi16::<2>(b2), mask_3f);
        let v3 = lut64_u8_shift_blend_avx2(i3, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc3 = _mm256_dpbusd_avx_epi32(
            *acc3,
            v3,
            _mm256_loadu_si256(xp.add(192 + h_off).cast::<__m256i>()),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vq165_dot_prebiased_blocks_avx2_vnni(
    w_base: *const u8,
    full_blocks: usize,
    tail_block_ptr: Option<*const i8>,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    x_base: *const i8,
    bias_128_sum_x: i32,
) -> i32 {
    use core::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_3f = _mm256_set1_epi8(0x3F);

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    for blk in 0..full_blocks {
        vq165_accum_one_block_1row_avx2_vnni(
            w_base.add(blk * VQ165_BLOCK_BYTES),
            x_base.add(blk * VQ165_BLOCK_WEIGHTS),
            utbl0,
            utbl1,
            utbl2,
            utbl3,
            mask_0f,
            mask_3f,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );
    }
    if let Some(tp) = tail_block_ptr {
        vq165_accum_one_block_1row_avx2_vnni(
            w_base.add(full_blocks * VQ165_BLOCK_BYTES),
            tp,
            utbl0,
            utbl1,
            utbl2,
            utbl3,
            mask_0f,
            mask_3f,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );
    }

    let sum01 = _mm256_add_epi32(acc0, acc1);
    let sum23 = _mm256_add_epi32(acc2, acc3);
    hsum_epi32_avx2(_mm256_add_epi32(sum01, sum23)).wrapping_sub(bias_128_sum_x)
}

/// Bit-exact `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`) `1.65-bit` 64-entry VQ-LUT single-row dot product
/// (`0`-LSB exact vs [`vq165_dot_packed_avx2`] and [`vq165_dot_packed_scalar_i32`]).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vq165_dot_packed_avx2_vnni(
    packed_row: &[u8],
    codebook_64: &[i8; 64],
    activations_i8: &[i8],
) -> i32 {
    use core::arch::x86_64::*;

    let cols = activations_i8.len();
    if cols == 0 {
        return 0;
    }
    let num_blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let avail_blocks = packed_row.len() / VQ165_BLOCK_BYTES;
    let blocks = num_blocks.min(avail_blocks);
    if blocks == 0 {
        return 0;
    }

    let mut lut_u8 = [0u8; 64];
    for k in 0..64 {
        lut_u8[k] = (codebook_64[k] as u8) ^ 0x80;
    }
    let lp = lut_u8.as_ptr();
    let utbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.cast::<__m128i>()));
    let utbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16).cast::<__m128i>()));
    let utbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32).cast::<__m128i>()));
    let utbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48).cast::<__m128i>()));

    let effective_cols = cols.min(blocks * VQ165_BLOCK_WEIGHTS);
    let bias_128_sum_x = sum_i8_x128_fast(&activations_i8[..effective_cols]);
    let full_blocks = effective_cols / VQ165_BLOCK_WEIGHTS;
    let rem = effective_cols % VQ165_BLOCK_WEIGHTS;
    let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
    let tail_ptr = if rem > 0 && full_blocks < blocks {
        let base = full_blocks * VQ165_BLOCK_WEIGHTS;
        tail_i8[..rem].copy_from_slice(&activations_i8[base..base + rem]);
        Some(tail_i8.as_ptr())
    } else {
        None
    };

    vq165_dot_prebiased_blocks_avx2_vnni(
        packed_row.as_ptr(),
        full_blocks,
        tail_ptr,
        utbl0,
        utbl1,
        utbl2,
        utbl3,
        activations_i8.as_ptr(),
        bias_128_sum_x,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vq165_accum_one_block_2row_avx2_vnni(
    w0_blk: *const u8,
    w1_blk: *const u8,
    xp: *const i8,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    mask_0f: core::arch::x86_64::__m256i,
    mask_3f: core::arch::x86_64::__m256i,
    acc0_a: &mut core::arch::x86_64::__m256i,
    acc0_b: &mut core::arch::x86_64::__m256i,
    acc1_a: &mut core::arch::x86_64::__m256i,
    acc1_b: &mut core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::*;

    for half in 0..2usize {
        let h_off = half * 32;
        let wp0 = w0_blk.add(h_off);
        let wp1 = w1_blk.add(h_off);

        let x0 = _mm256_loadu_si256(xp.add(h_off).cast::<__m256i>());
        let b0_0 = _mm256_loadu_si256(wp0.cast::<__m256i>());
        let b1_0 = _mm256_loadu_si256(wp1.cast::<__m256i>());
        *acc0_a = _mm256_dpbusd_avx_epi32(
            *acc0_a,
            lut64_u8_shift_blend_avx2(
                _mm256_and_si256(b0_0, mask_3f),
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
            ),
            x0,
        );
        *acc1_a = _mm256_dpbusd_avx_epi32(
            *acc1_a,
            lut64_u8_shift_blend_avx2(
                _mm256_and_si256(b1_0, mask_3f),
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
            ),
            x0,
        );

        let x1 = _mm256_loadu_si256(xp.add(64 + h_off).cast::<__m256i>());
        let b0_1 = _mm256_loadu_si256(wp0.add(64).cast::<__m256i>());
        let b1_1 = _mm256_loadu_si256(wp1.add(64).cast::<__m256i>());
        let m03 = _mm256_and_si256(_mm256_srli_epi16::<4>(mask_3f), mask_0f);
        let m3c = _mm256_andnot_si256(m03, mask_3f);
        let i01 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(b0_0), m03),
            _mm256_and_si256(_mm256_slli_epi16::<2>(b0_1), m3c),
        );
        let i11 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(b1_0), m03),
            _mm256_and_si256(_mm256_slli_epi16::<2>(b1_1), m3c),
        );
        *acc0_b = _mm256_dpbusd_avx_epi32(
            *acc0_b,
            lut64_u8_shift_blend_avx2(i01, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x1,
        );
        *acc1_b = _mm256_dpbusd_avx_epi32(
            *acc1_b,
            lut64_u8_shift_blend_avx2(i11, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x1,
        );

        let x2 = _mm256_loadu_si256(xp.add(128 + h_off).cast::<__m256i>());
        let b0_2 = _mm256_loadu_si256(wp0.add(128).cast::<__m256i>());
        let b1_2 = _mm256_loadu_si256(wp1.add(128).cast::<__m256i>());
        let m30 = _mm256_andnot_si256(mask_0f, mask_3f);
        let i02 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(b0_1), mask_0f),
            _mm256_and_si256(_mm256_slli_epi16::<4>(b0_2), m30),
        );
        let i12 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(b1_1), mask_0f),
            _mm256_and_si256(_mm256_slli_epi16::<4>(b1_2), m30),
        );
        *acc0_a = _mm256_dpbusd_avx_epi32(
            *acc0_a,
            lut64_u8_shift_blend_avx2(i02, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x2,
        );
        *acc1_a = _mm256_dpbusd_avx_epi32(
            *acc1_a,
            lut64_u8_shift_blend_avx2(i12, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x2,
        );

        let x3 = _mm256_loadu_si256(xp.add(192 + h_off).cast::<__m256i>());
        let i03 = _mm256_and_si256(_mm256_srli_epi16::<2>(b0_2), mask_3f);
        let i13 = _mm256_and_si256(_mm256_srli_epi16::<2>(b1_2), mask_3f);
        *acc0_b = _mm256_dpbusd_avx_epi32(
            *acc0_b,
            lut64_u8_shift_blend_avx2(i03, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x3,
        );
        *acc1_b = _mm256_dpbusd_avx_epi32(
            *acc1_b,
            lut64_u8_shift_blend_avx2(i13, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x3,
        );
    }
}

/// Zero-allocation register-tiled `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`) `1.65-bit` VQ-LUT GEMV.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vq165_gemv_avx2_vnni(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales: &[f32],
    act_scale: f32,
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    use core::arch::x86_64::*;

    let max_rows = rows.min(out_f32.len());
    if max_rows == 0 {
        return;
    }
    let act_slice = &activations_i8[..cols.min(activations_i8.len())];
    let eff_cols = act_slice.len();
    if eff_cols == 0 {
        out_f32[..max_rows].fill(0.0);
        return;
    }

    let Some(row_bytes) = cols
        .div_ceil(VQ165_BLOCK_WEIGHTS)
        .checked_mul(VQ165_BLOCK_BYTES)
    else {
        out_f32[..max_rows].fill(0.0);
        return;
    };
    let blocks = eff_cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let Some(req_block_bytes) = blocks.checked_mul(VQ165_BLOCK_BYTES) else {
        out_f32[..max_rows].fill(0.0);
        return;
    };
    if row_bytes == 0 || row_bytes < req_block_bytes {
        out_f32[..max_rows].fill(0.0);
        return;
    }

    let mut lut_u8 = [0u8; 64];
    for k in 0..64 {
        lut_u8[k] = (codebook_64[k] as u8) ^ 0x80;
    }
    let lp = lut_u8.as_ptr();
    let utbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.cast::<__m128i>()));
    let utbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16).cast::<__m128i>()));
    let utbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32).cast::<__m128i>()));
    let utbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48).cast::<__m128i>()));

    let bias_128_sum_x = sum_i8_x128_fast(act_slice);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_3f = _mm256_set1_epi8(0x3F);

    let full_blocks = eff_cols / VQ165_BLOCK_WEIGHTS;
    let rem_cols = eff_cols % VQ165_BLOCK_WEIGHTS;
    let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
    let tail_ptr = if rem_cols > 0 {
        let base = full_blocks * VQ165_BLOCK_WEIGHTS;
        tail_i8[..rem_cols].copy_from_slice(&act_slice[base..base + rem_cols]);
        Some(tail_i8.as_ptr())
    } else {
        None
    };

    let m_base = packed_matrix.as_ptr();
    let x_base = act_slice.as_ptr();
    let mut r = 0usize;

    while r + 2 <= max_rows
        && r.checked_add(2)
            .and_then(|r2| r2.checked_mul(row_bytes))
            .is_some_and(|end2| end2 <= packed_matrix.len())
    {
        let mut acc0_a = _mm256_setzero_si256();
        let mut acc0_b = _mm256_setzero_si256();
        let mut acc1_a = _mm256_setzero_si256();
        let mut acc1_b = _mm256_setzero_si256();

        let w0_row = m_base.add(r * row_bytes);
        let w1_row = w0_row.add(row_bytes);

        for blk in 0..full_blocks {
            if blk + 2 < blocks {
                let pf_t0 = (blk + 2) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
            }
            if blk + 4 < blocks {
                let pf_t1 = (blk + 4) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
                _mm_prefetch(w1_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
            }
            let blk_off = blk * VQ165_BLOCK_BYTES;
            vq165_accum_one_block_2row_avx2_vnni(
                w0_row.add(blk_off),
                w1_row.add(blk_off),
                x_base.add(blk * VQ165_BLOCK_WEIGHTS),
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
                mask_3f,
                &mut acc0_a,
                &mut acc0_b,
                &mut acc1_a,
                &mut acc1_b,
            );
        }
        if let Some(tp) = tail_ptr {
            let blk_off = full_blocks * VQ165_BLOCK_BYTES;
            vq165_accum_one_block_2row_avx2_vnni(
                w0_row.add(blk_off),
                w1_row.add(blk_off),
                tp,
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
                mask_3f,
                &mut acc0_a,
                &mut acc0_b,
                &mut acc1_a,
                &mut acc1_b,
            );
        }

        let d0 = hsum_epi32_avx2(_mm256_add_epi32(acc0_a, acc0_b)).wrapping_sub(bias_128_sum_x);
        let d1 = hsum_epi32_avx2(_mm256_add_epi32(acc1_a, acc1_b)).wrapping_sub(bias_128_sum_x);

        out_f32[r] = (d0 as f32) * row_scales.get(r).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 1] = (d1 as f32) * row_scales.get(r + 1).copied().unwrap_or(1.0) * act_scale;
        r += 2;
    }

    while r < max_rows {
        let valid_bounds = r.checked_mul(row_bytes).and_then(|r_off| {
            r_off
                .checked_add(row_bytes)
                .filter(|&r_end| r_end <= packed_matrix.len())
                .map(|_| r_off)
        });
        if let Some(r_off) = valid_bounds {
            let dot = vq165_dot_prebiased_blocks_avx2_vnni(
                m_base.add(r_off),
                full_blocks,
                tail_ptr,
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                x_base,
                bias_128_sum_x,
            );
            let r_scale = row_scales.get(r).copied().unwrap_or(1.0);
            out_f32[r] = (dot as f32) * r_scale * act_scale;
        } else {
            out_f32[r] = 0.0;
        }
        r += 1;
    }
}

/// Unified Runtime CPUID Dispatcher (`AVX-512 VBMI+VNNI` -> `AVX-VNNI` -> `AVX2` -> `Scalar`) for
/// `DHSLAB02` `1.65-bit` cold-cortex experts.
#[derive(Debug)]
pub struct Vq165LutDispatcher {
    avx512_vbmi_vnni_available: bool,
    avx2_vnni_available: bool,
    avx2_available: bool,
    force_scalar: AtomicBool,
    force_avx2_max: AtomicBool,
    force_pure_avx2: AtomicBool,
    avx512_calls: AtomicU64,
    avx2_vnni_calls: AtomicU64,
    avx2_calls: AtomicU64,
    fallback_count: AtomicU64,
}

impl Default for Vq165LutDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Vq165LutDispatcher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            avx512_vbmi_vnni_available: host_supports_avx512_vbmi_vnni(),
            avx2_vnni_available: host_supports_avx2_vnni(),
            avx2_available: host_supports_avx2(),
            force_scalar: AtomicBool::new(false),
            force_avx2_max: AtomicBool::new(false),
            force_pure_avx2: AtomicBool::new(false),
            avx512_calls: AtomicU64::new(0),
            avx2_vnni_calls: AtomicU64::new(0),
            avx2_calls: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub const fn avx512_available(&self) -> bool {
        self.avx512_vbmi_vnni_available
    }

    #[must_use]
    pub const fn avx2_vnni_available(&self) -> bool {
        self.avx2_vnni_available
    }

    #[inline]
    #[must_use]
    pub(crate) fn can_use_avx512(&self) -> bool {
        self.avx512_vbmi_vnni_available
            && !self.force_scalar.load(Ordering::Acquire)
            && !self.force_avx2_max.load(Ordering::Acquire)
            && !self.force_pure_avx2.load(Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub(crate) fn can_use_avx2_vnni(&self) -> bool {
        self.avx2_vnni_available
            && !self.force_scalar.load(Ordering::Acquire)
            && !self.force_pure_avx2.load(Ordering::Acquire)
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

    pub fn set_force_pure_avx2(&self, force: bool) {
        self.force_pure_avx2.store(force, Ordering::Release);
    }

    #[must_use]
    pub fn avx512_calls(&self) -> u64 {
        self.avx512_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn avx2_vnni_calls(&self) -> u64 {
        self.avx2_vnni_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn avx2_calls(&self) -> u64 {
        self.avx2_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn fallback_count(&self) -> u64 {
        self.fallback_count.load(Ordering::Acquire)
    }

    /// Checked single-row `1.65-bit` VQ dot product returning `(dot_i32, backend_used)`.
    #[must_use]
    pub fn dot_packed_checked(
        &self,
        packed_row: &[u8],
        codebook_64: &[i8; 64],
        activations_i8: &[i8],
        expected_crc32c: Option<u32>,
        activation_scale: f32,
    ) -> (i32, SimdLutBackend) {
        let needed = vq165_packed_row_bytes(activations_i8.len());
        let ptr_addr = packed_row.as_ptr() as usize;
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_row) == exp,
            None => true,
        };
        let valid = !self.force_scalar.load(Ordering::Acquire)
            && activation_scale.is_finite()
            && packed_row.len() >= needed
            && crc_ok;

        if valid && self.can_use_avx512() && ptr_addr % AVX512_SLICE_ALIGN_BYTES == 0 {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx512_vbmi_vnni_available` verified all 5 AVX-512 flags via CPUID.
                let res = unsafe { vq165_dot_packed_avx512(packed_row, codebook_64, activations_i8) };
                return (res, SimdLutBackend::Avx512VbmiVnni);
            }
        }

        if valid && self.can_use_avx2_vnni() && ptr_addr % AVX2_SLICE_ALIGN_BYTES == 0 {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx2_vnni_calls.fetch_add(1, Ordering::AcqRel);
                self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: CPUID verified `avx2` + `avxvnni`.
                let res =
                    unsafe { vq165_dot_packed_avx2_vnni(packed_row, codebook_64, activations_i8) };
                return (res, SimdLutBackend::Avx2);
            }
        }

        if valid && self.avx2_available && ptr_addr % AVX2_SLICE_ALIGN_BYTES == 0 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx2_available` verified `avx2` via CPUID.
                let res = unsafe { vq165_dot_packed_avx2(packed_row, codebook_64, activations_i8) };
                return (res, SimdLutBackend::Avx2);
            }
        }

        self.fallback_count.fetch_add(1, Ordering::AcqRel);
        (
            vq165_dot_packed_scalar_i32(packed_row, codebook_64, activations_i8),
            SimdLutBackend::ScalarFallback,
        )
    }

    /// Checked zero-allocation `1.65-bit` VQ GEMV returning the active [`SimdLutBackend`].
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_checked(
        &self,
        packed_matrix: &[u8],
        codebook_64: &[i8; 64],
        row_scales: &[f32],
        act_scale: f32,
        activations_i8: &[i8],
        rows: usize,
        cols: usize,
        out_f32: &mut [f32],
        expected_crc32c: Option<u32>,
    ) -> SimdLutBackend {
        let needed_opt = cols
            .div_ceil(VQ165_BLOCK_WEIGHTS)
            .checked_mul(VQ165_BLOCK_BYTES)
            .and_then(|rb| rows.checked_mul(rb));
        let ptr_addr = packed_matrix.as_ptr() as usize;
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_matrix) == exp,
            None => true,
        };
        let scales_ok = act_scale.is_finite()
            && row_scales.len() >= rows
            && row_scales[..rows].iter().all(|s| s.is_finite());
        let valid = !self.force_scalar.load(Ordering::Acquire)
            && scales_ok
            && needed_opt.is_some_and(|needed| packed_matrix.len() >= needed)
            && activations_i8.len() >= cols
            && out_f32.len() >= rows
            && crc_ok;

        if valid && self.can_use_avx512() && ptr_addr % AVX512_SLICE_ALIGN_BYTES == 0 {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx512_vbmi_vnni_available` verified via CPUID and bounds checked above.
                unsafe {
                    vq165_gemv_avx512(
                        packed_matrix,
                        codebook_64,
                        row_scales,
                        act_scale,
                        activations_i8,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx512VbmiVnni;
            }
        }

        if valid && self.can_use_avx2_vnni() && ptr_addr % AVX2_SLICE_ALIGN_BYTES == 0 {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx2_vnni_calls.fetch_add(1, Ordering::AcqRel);
                self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: CPUID verified `avx2` + `avxvnni` and bounds checked above.
                unsafe {
                    vq165_gemv_avx2_vnni(
                        packed_matrix,
                        codebook_64,
                        row_scales,
                        act_scale,
                        activations_i8,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx2;
            }
        }

        if valid && self.avx2_available && ptr_addr % AVX2_SLICE_ALIGN_BYTES == 0 {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx2_available` verified via CPUID and bounds checked above.
                unsafe {
                    vq165_gemv_avx2(
                        packed_matrix,
                        codebook_64,
                        row_scales,
                        act_scale,
                        activations_i8,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx2;
            }
        }

        self.fallback_count.fetch_add(1, Ordering::AcqRel);
        vq165_gemv_scalar_f32(
            packed_matrix,
            codebook_64,
            row_scales,
            act_scale,
            activations_i8,
            rows,
            cols,
            out_f32,
        );
        SimdLutBackend::ScalarFallback
    }
}

// ============================================================================
// Bit-Exact Q24.40 IQ4_XS (136 B / 256 w) & Q4_K (144 B / 256 w) AVX2 Kernels
// ============================================================================

#[inline]
fn decode_iq4_xs_subscales_i32(block: &[u8; 136]) -> [i32; 8] {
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

#[inline]
fn decode_q4_k_scales_mins_i32(block: &[u8; 144]) -> ([i32; 8], [i32; 8]) {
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

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32_avx2(v: core::arch::x86_64::__m256i) -> i32 {
    use core::arch::x86_64::*;

    let lo128 = _mm256_castsi256_si128(v);
    let hi128 = _mm256_extracti128_si256::<1>(v);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn iq4_xs_block_weighted_dot_avx2_with_lut(
    block: &[u8; 136],
    x_i8: &[i8; 256],
    lut128: core::arch::x86_64::__m128i,
) -> i32 {
    use core::arch::x86_64::*;

    let sc = decode_iq4_xs_subscales_i32(block);
    let mask_0f = _mm_set1_epi8(0x0F);
    let qs_ptr = block.as_ptr().add(8);
    let x_ptr = x_i8.as_ptr();

    let mut acc = _mm256_setzero_si256();
    for ib in 0..8 {
        let raw16 = _mm_loadu_si128(qs_ptr.add(ib * 16).cast::<__m128i>());
        let lo_idx = _mm_and_si128(raw16, mask_0f);
        let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(raw16), mask_0f);

        let w_lo_i8 = _mm_shuffle_epi8(lut128, lo_idx);
        let w_hi_i8 = _mm_shuffle_epi8(lut128, hi_idx);

        let xp = x_ptr.add(ib * 32);
        let x_lo_i8 = _mm_loadu_si128(xp.cast::<__m128i>());
        let x_hi_i8 = _mm_loadu_si128(xp.add(16).cast::<__m128i>());

        let p_lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_lo_i8), _mm256_cvtepi8_epi16(x_lo_i8));
        let p_hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w_hi_i8), _mm256_cvtepi8_epi16(x_hi_i8));
        let sub_prod = _mm256_add_epi32(p_lo, p_hi);
        let sc_v = _mm256_set1_epi32(sc[ib]);
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(sub_prod, sc_v));
    }
    hsum_epi32_avx2(acc)
}

/// Bit-exact `AVX2` integer weighted dot product for one `136 B` `IQ4_XS` super-block (`256` weights).
///
/// Computes `sum_{ib=0..8} sc[ib] * sum_{k=0..32} IQ4_XS_LUT[nib] * x_i8[ib*32 + k]` in exact
/// overflow-free `i32` (`0` ULP / `0` LSB drift vs scalar and `AVX-512` / GPU `dp4a`).
///
/// # Safety
/// Caller MUST confirm `std::is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn iq4_xs_block_weighted_dot_avx2(block: &[u8; 136], x_i8: &[i8; 256]) -> i32 {
    use core::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(
        daehan_contract::IQ4_XS_LUT_CENTROIDS_I8.as_ptr().cast::<__m128i>(),
    );
    iq4_xs_block_weighted_dot_avx2_with_lut(block, x_i8, lut128)
}

/// Bit-exact `AVX2` integer weighted dots `(pos_sum_i32, min_sum_i32)` for one `144 B` `Q4_K`
/// super-block (`256` weights).
///
/// Exploits `q_u8 in 0..=15` so `_mm256_maddubs_epi16(q_u8, x_i8)` spans `[-3840, +3810]` (zero
/// `i16` saturation possible!) and widens cleanly via `_mm256_madd_epi16(..., ones_i16)`.
///
/// # Safety
/// Caller MUST confirm `std::is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q4_k_block_weighted_dots_avx2(block: &[u8; 144], x_i8: &[i8; 256]) -> (i32, i32) {
    use core::arch::x86_64::*;

    let (sc, m) = decode_q4_k_scales_mins_i32(block);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let qs_ptr = block.as_ptr().add(16);
    let x_ptr = x_i8.as_ptr();

    let mut pos_acc = _mm256_setzero_si256();
    let mut min_acc = _mm256_setzero_si256();

    for chunk in 0..4 {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
        let q_lo = _mm256_and_si256(raw32, mask_0f);
        let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);

        let xp = x_ptr.add(chunk * 64);
        let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
        let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());

        let dot_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_i16);
        let dot_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_i16);
        pos_acc = _mm256_add_epi32(
            pos_acc,
            _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
        );
        pos_acc = _mm256_add_epi32(
            pos_acc,
            _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
        );

        let xsum_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, x_lo), ones_i16);
        let xsum_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, x_hi), ones_i16);
        min_acc = _mm256_add_epi32(
            min_acc,
            _mm256_mullo_epi32(xsum_lo, _mm256_set1_epi32(m[chunk * 2])),
        );
        min_acc = _mm256_add_epi32(
            min_acc,
            _mm256_mullo_epi32(xsum_hi, _mm256_set1_epi32(m[chunk * 2 + 1])),
        );
    }

    (hsum_epi32_avx2(pos_acc), hsum_epi32_avx2(min_acc))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq4_xs_row_dot_q24_40_avx2_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    use core::arch::x86_64::*;

    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let lut128 = _mm_loadu_si128(
        daehan_contract::IQ4_XS_LUT_CENTROIDS_I8.as_ptr().cast::<__m128i>(),
    );
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 136] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 136]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let weighted_dot = iq4_xs_block_weighted_dot_avx2_with_lut(blk_ref, x_ref, lut128);
        let d_f16 = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let term = crate::simd_q4_types::q24_40_term_from_int_dot(
            i64::from(weighted_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(term);
    }
    acc_q24_40
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_k_row_dot_q24_40_avx2_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * daehan_contract::Q4_K_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 144] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 144]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let (pos_dot, min_dot) = q4_k_block_weighted_dots_avx2(blk_ref, x_ref);
        let d_f16 = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let dmin_f16 = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
        let pos_term = crate::simd_q4_types::q24_40_term_from_int_dot(
            i64::from(pos_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        let min_term = crate::simd_q4_types::q24_40_term_from_int_dot(
            i64::from(min_dot),
            dmin_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(pos_term.saturating_sub(min_term));
    }
    acc_q24_40
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn build_iq4_xs_lut_u8_256() -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let mut lut16 = [0u8; 16];
    for k in 0..16 {
        lut16[k] = (daehan_contract::IQ4_XS_LUT_CENTROIDS_I8[k] as u8) ^ 0x80;
    }
    _mm256_broadcastsi128_si256(_mm_loadu_si128(lut16.as_ptr().cast::<__m128i>()))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn iq4_xs_block_weighted_dot_avx2_vnni_with_lut(
    block: &[u8; 136],
    x_i8: &[i8; 256],
    lut256_u8: core::arch::x86_64::__m256i,
) -> i32 {
    use core::arch::x86_64::*;

    let sc = decode_iq4_xs_subscales_i32(block);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bias128_u8 = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let qs_ptr = block.as_ptr().add(8);
    let x_ptr = x_i8.as_ptr();
    let mut acc = _mm256_setzero_si256();

    for g in 0..4usize {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
        let lo_256 = _mm256_and_si256(raw32, mask_0f);
        let hi_256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
        let w_lo_both = _mm256_shuffle_epi8(lut256_u8, lo_256);
        let w_hi_both = _mm256_shuffle_epi8(lut256_u8, hi_256);
        let w_ib0 = _mm256_permute2x128_si256::<0x20>(w_lo_both, w_hi_both);
        let w_ib1 = _mm256_permute2x128_si256::<0x31>(w_lo_both, w_hi_both);

        let xp = x_ptr.add(g * 64);
        let x0 = _mm256_loadu_si256(xp.cast::<__m256i>());
        let x1 = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());

        let d0 = _mm256_sub_epi32(
            _mm256_dpbusd_avx_epi32(zero, w_ib0, x0),
            _mm256_dpbusd_avx_epi32(zero, bias128_u8, x0),
        );
        let d1 = _mm256_sub_epi32(
            _mm256_dpbusd_avx_epi32(zero, w_ib1, x1),
            _mm256_dpbusd_avx_epi32(zero, bias128_u8, x1),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_add_epi32(
                _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc[g * 2])),
                _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc[g * 2 + 1])),
            ),
        );
    }

    hsum_epi32_avx2(acc)
}

/// Bit-exact `AVX-VNNI` (`{vex} vpdpbusd`) integer weighted dot product for one `136 B` `IQ4_XS`
/// super-block (`256` weights, `0`-LSB drift vs scalar / `AVX2` / `AVX-512`).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn iq4_xs_block_weighted_dot_avx2_vnni(block: &[u8; 136], x_i8: &[i8; 256]) -> i32 {
    let lut256_u8 = build_iq4_xs_lut_u8_256();
    iq4_xs_block_weighted_dot_avx2_vnni_with_lut(block, x_i8, lut256_u8)
}

/// Bit-exact `AVX-VNNI` (`{vex} vpdpbusd`) integer weighted dots `(pos_sum_i32, min_sum_i32)`
/// for one `144 B` `Q4_K` super-block (`0`-LSB drift vs scalar / `AVX2`).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn q4_k_block_weighted_dots_avx2_vnni(
    block: &[u8; 144],
    x_i8: &[i8; 256],
) -> (i32, i32) {
    use core::arch::x86_64::*;

    let (sc, m) = decode_q4_k_scales_mins_i32(block);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let qs_ptr = block.as_ptr().add(16);
    let x_ptr = x_i8.as_ptr();
    let mut pos_acc = _mm256_setzero_si256();
    let mut min_acc = _mm256_setzero_si256();

    for chunk in 0..4usize {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
        let q_lo = _mm256_and_si256(raw32, mask_0f);
        let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);

        let xp = x_ptr.add(chunk * 64);
        let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
        let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());

        let dot_lo = _mm256_dpbusd_avx_epi32(zero, q_lo, x_lo);
        let dot_hi = _mm256_dpbusd_avx_epi32(zero, q_hi, x_hi);
        pos_acc = _mm256_add_epi32(
            pos_acc,
            _mm256_add_epi32(
                _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
                _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
            ),
        );

        let xsum_lo = _mm256_dpbusd_avx_epi32(zero, ones_u8, x_lo);
        let xsum_hi = _mm256_dpbusd_avx_epi32(zero, ones_u8, x_hi);
        min_acc = _mm256_add_epi32(
            min_acc,
            _mm256_add_epi32(
                _mm256_mullo_epi32(xsum_lo, _mm256_set1_epi32(m[chunk * 2])),
                _mm256_mullo_epi32(xsum_hi, _mm256_set1_epi32(m[chunk * 2 + 1])),
            ),
        );
    }

    (hsum_epi32_avx2(pos_acc), hsum_epi32_avx2(min_acc))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn iq4_xs_row_dot_q24_40_avx2_vnni_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let lut256_u8 = build_iq4_xs_lut_u8_256();
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 136] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 136]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let weighted_dot =
            iq4_xs_block_weighted_dot_avx2_vnni_with_lut(blk_ref, x_ref, lut256_u8);
        let d_f16 = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let term = crate::simd_q4_types::q24_40_term_from_int_dot(
            i64::from(weighted_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(term);
    }
    acc_q24_40
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn q4_k_row_dot_q24_40_avx2_vnni_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * daehan_contract::Q4_K_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 144] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 144]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let (pos_dot, min_dot) = q4_k_block_weighted_dots_avx2_vnni(blk_ref, x_ref);
        let d_f16 = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let dmin_f16 = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
        let pos_term = crate::simd_q4_types::q24_40_term_from_int_dot(
            i64::from(pos_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        let min_term = crate::simd_q4_types::q24_40_term_from_int_dot(
            i64::from(min_dot),
            dmin_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(pos_term.saturating_sub(min_term));
    }
    acc_q24_40
}

/// Safe checked wrapper executing `IQ4_XS` block weighted dot (`AVX-VNNI` fast path -> `AVX2` fallback).
#[must_use]
pub fn try_iq4_xs_block_weighted_dot_avx2(block: &[u8; 136], x_i8: &[i8; 256]) -> Option<i32> {
    if let Some(v) = try_iq4_xs_block_weighted_dot_avx2_vnni(block, x_i8) {
        return Some(v);
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID confirmed `avx2`.
        return Some(unsafe { iq4_xs_block_weighted_dot_avx2(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

/// Safe checked wrapper executing [`iq4_xs_block_weighted_dot_avx2_vnni`] when `AVX-VNNI` is present.
#[must_use]
pub fn try_iq4_xs_block_weighted_dot_avx2_vnni(
    block: &[u8; 136],
    x_i8: &[i8; 256],
) -> Option<i32> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID confirmed `avx2` + `avxvnni`.
        return Some(unsafe { iq4_xs_block_weighted_dot_avx2_vnni(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

/// Safe checked wrapper executing `Q4_K` block weighted dots (`AVX-VNNI` fast path -> `AVX2` fallback).
#[must_use]
pub fn try_q4_k_block_weighted_dots_avx2(
    block: &[u8; 144],
    x_i8: &[i8; 256],
) -> Option<(i32, i32)> {
    if let Some(v) = try_q4_k_block_weighted_dots_avx2_vnni(block, x_i8) {
        return Some(v);
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID confirmed `avx2`.
        return Some(unsafe { q4_k_block_weighted_dots_avx2(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

/// Safe checked wrapper executing [`q4_k_block_weighted_dots_avx2_vnni`] when `AVX-VNNI` is present.
#[must_use]
pub fn try_q4_k_block_weighted_dots_avx2_vnni(
    block: &[u8; 144],
    x_i8: &[i8; 256],
) -> Option<(i32, i32)> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID confirmed `avx2` + `avxvnni`.
        return Some(unsafe { q4_k_block_weighted_dots_avx2_vnni(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

/// Safe checked row-level `IQ4_XS` `Q24.40` (`i64`) dot product (`AVX-VNNI` -> `AVX2` fallback).
#[must_use]
pub fn try_iq4_xs_row_dot_q24_40_avx2(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> Option<i64> {
    if let Some(v) = try_iq4_xs_row_dot_q24_40_avx2_vnni(row_blocks, x_i8, act_scale, row_scale_f16)
    {
        return Some(v);
    }
    if !act_scale.is_finite()
        || x_i8.is_empty()
        || x_i8.len() % daehan_contract::Q4_SUPERBLOCK_WEIGHTS != 0
    {
        return None;
    }
    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let needed = n_blocks.checked_mul(daehan_contract::IQ4_XS_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID confirmed `avx2` and `row_blocks.len() >= n_blocks * 136`, `x_i8.len() == n_blocks * 256`.
        return Some(unsafe {
            iq4_xs_row_dot_q24_40_avx2_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

/// Safe checked row-level `IQ4_XS` `Q24.40` (`i64`) dot product on `AVX-VNNI`.
#[must_use]
pub fn try_iq4_xs_row_dot_q24_40_avx2_vnni(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> Option<i64> {
    if !act_scale.is_finite()
        || x_i8.is_empty()
        || x_i8.len() % daehan_contract::Q4_SUPERBLOCK_WEIGHTS != 0
    {
        return None;
    }
    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let needed = n_blocks.checked_mul(daehan_contract::IQ4_XS_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID confirmed `avx2` + `avxvnni` and bounds verified above.
        return Some(unsafe {
            iq4_xs_row_dot_q24_40_avx2_vnni_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

/// Safe checked row-level `Q4_K` `Q24.40` (`i64`) dot product (`AVX-VNNI` -> `AVX2` fallback).
#[must_use]
pub fn try_q4_k_row_dot_q24_40_avx2(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> Option<i64> {
    if let Some(v) = try_q4_k_row_dot_q24_40_avx2_vnni(row_blocks, x_i8, act_scale, row_scale_f16) {
        return Some(v);
    }
    if !act_scale.is_finite()
        || x_i8.is_empty()
        || x_i8.len() % daehan_contract::Q4_SUPERBLOCK_WEIGHTS != 0
    {
        return None;
    }
    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let needed = n_blocks.checked_mul(daehan_contract::Q4_K_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID confirmed `avx2` and `row_blocks.len() >= n_blocks * 144`, `x_i8.len() == n_blocks * 256`.
        return Some(unsafe {
            q4_k_row_dot_q24_40_avx2_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

/// Safe checked row-level `Q4_K` `Q24.40` (`i64`) dot product on `AVX-VNNI`.
#[must_use]
pub fn try_q4_k_row_dot_q24_40_avx2_vnni(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> Option<i64> {
    if !act_scale.is_finite()
        || x_i8.is_empty()
        || x_i8.len() % daehan_contract::Q4_SUPERBLOCK_WEIGHTS != 0
    {
        return None;
    }
    let n_blocks = x_i8.len() / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let needed = n_blocks.checked_mul(daehan_contract::Q4_K_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID confirmed `avx2` + `avxvnni` and bounds verified above.
        return Some(unsafe {
            q4_k_row_dot_q24_40_avx2_vnni_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_iq4_xs_rows_q8_sb_k_avx2<const K: usize>(
    packed_matrix: &[u8],
    n_blocks: usize,
    row_start: usize,
    n_rows: usize,
    active_x: [&[crate::simd_q4_types::Q8SuperBlock256]; K],
    out_f32: &mut [&mut [f32]; K],
) {
    use core::arch::x86_64::*;

    const STACK_MAX_BLOCKS: usize = 64;
    let mut dx_mant = [[0i64; STACK_MAX_BLOCKS]; K];
    let mut dx_exp = [[0i32; STACK_MAX_BLOCKS]; K];
    let use_predecoded = n_blocks <= STACK_MAX_BLOCKS;
    if use_predecoded {
        for t in 0..K {
            for b in 0..n_blocks {
                let d_bits = active_x[t].get_unchecked(b).d_f16_bits;
                if let Some((m, e)) = crate::simd_q4_types::decode_f16_mant_exp(d_bits) {
                    dx_mant[t][b] = m;
                    dx_exp[t][b] = e;
                }
            }
        }
    }

    let lut128 = _mm_loadu_si128(
        daehan_contract::IQ4_XS_LUT_CENTROIDS_I8.as_ptr().cast::<__m128i>(),
    );
    let mask_0f = _mm_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let row_bytes = n_blocks * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES;
    let base_ptr = packed_matrix.as_ptr().add(row_start * row_bytes);

    for i in 0..n_rows {
        let row_ptr = base_ptr.add(i * row_bytes);
        let mut acc = [0i64; K];
        for b in 0..n_blocks {
            let blk_ptr = row_ptr.add(b * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES);
            let blk_ref: &[u8; 136] = &*(blk_ptr.cast::<[u8; 136]>());
            let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
            let Some((dw_m, dw_e)) = crate::simd_q4_types::decode_f16_mant_exp(d_w) else {
                continue;
            };
            if dw_m == 0 {
                continue;
            }
            let sc = decode_iq4_xs_subscales_i32(blk_ref);
            let qs_ptr = blk_ptr.add(8);

            let mut pos_acc = [zero; K];
            for ib in 0..8 {
                let raw16 = _mm_loadu_si128(qs_ptr.add(ib * 16).cast::<__m128i>());
                let lo_idx = _mm_and_si128(raw16, mask_0f);
                let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(raw16), mask_0f);
                let w_lo_i16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, lo_idx));
                let w_hi_i16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, hi_idx));
                let sc_v = _mm256_set1_epi32(sc[ib]);

                for t in 0..K {
                    let xp = active_x[t].get_unchecked(b).qs.as_ptr().add(ib * 32);
                    let x_lo_i16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>()));
                    let x_hi_i16 =
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>()));
                    let sub_prod = _mm256_add_epi32(
                        _mm256_madd_epi16(w_lo_i16, x_lo_i16),
                        _mm256_madd_epi16(w_hi_i16, x_hi_i16),
                    );
                    pos_acc[t] = _mm256_add_epi32(pos_acc[t], _mm256_mullo_epi32(sub_prod, sc_v));
                }
            }

            for t in 0..K {
                let w_dot = hsum_epi32_avx2(pos_acc[t]);
                let (dx_m, dx_e) = if use_predecoded {
                    (
                        *dx_mant.get_unchecked(t).get_unchecked(b),
                        *dx_exp.get_unchecked(t).get_unchecked(b),
                    )
                } else {
                    crate::simd_q4_types::decode_f16_mant_exp(active_x[t].get_unchecked(b).d_f16_bits)
                        .unwrap_or((0, 0))
                };
                let term = crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(
                    w_dot, dw_m, dw_e, dx_m, dx_e,
                );
                acc[t] = acc[t].saturating_add(term);
            }
        }
        for t in 0..K {
            *out_f32[t].get_unchecked_mut(i) = daehan_core::q24_40_to_f32(acc[t]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q4_k_rows_q8_sb_k_avx2<const K: usize>(
    packed_matrix: &[u8],
    n_blocks: usize,
    row_start: usize,
    n_rows: usize,
    active_x: [&[crate::simd_q4_types::Q8SuperBlock256]; K],
    out_f32: &mut [&mut [f32]; K],
) {
    use core::arch::x86_64::*;

    const STACK_MAX_BLOCKS: usize = 64;
    let mut dx_mant = [[0i64; STACK_MAX_BLOCKS]; K];
    let mut dx_exp = [[0i32; STACK_MAX_BLOCKS]; K];
    let use_predecoded = n_blocks <= STACK_MAX_BLOCKS;
    if use_predecoded {
        for t in 0..K {
            for b in 0..n_blocks {
                let d_bits = active_x[t].get_unchecked(b).d_f16_bits;
                if let Some((m, e)) = crate::simd_q4_types::decode_f16_mant_exp(d_bits) {
                    dx_mant[t][b] = m;
                    dx_exp[t][b] = e;
                }
            }
        }
    }

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    let row_bytes = n_blocks * daehan_contract::Q4_K_SUPERBLOCK_BYTES;
    let base_ptr = packed_matrix.as_ptr().add(row_start * row_bytes);

    for i in 0..n_rows {
        let row_ptr = base_ptr.add(i * row_bytes);
        let mut acc = [0i64; K];
        for b in 0..n_blocks {
            let blk_ptr = row_ptr.add(b * daehan_contract::Q4_K_SUPERBLOCK_BYTES);
            let blk_ref: &[u8; 144] = &*(blk_ptr.cast::<[u8; 144]>());
            let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
            let dmin_w = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
            let (dw_m, dw_e) = crate::simd_q4_types::decode_f16_mant_exp(d_w).unwrap_or((0, 0));
            let (dmin_m, dmin_e) = crate::simd_q4_types::decode_f16_mant_exp(dmin_w).unwrap_or((0, 0));
            if dw_m == 0 && dmin_m == 0 {
                continue;
            }
            let (sc, m_arr) = decode_q4_k_scales_mins_i32(blk_ref);
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let qs_ptr = blk_ptr.add(16);

            let mut pos_acc = [zero; K];
            if dw_m != 0 {
                for chunk in 0..4 {
                    let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                    let q_lo = _mm256_and_si256(raw32, mask_0f);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                    let sc_lo = _mm256_set1_epi32(sc[chunk * 2]);
                    let sc_hi = _mm256_set1_epi32(sc[chunk * 2 + 1]);

                    for t in 0..K {
                        let xp = active_x[t].get_unchecked(b).qs.as_ptr().add(chunk * 64);
                        let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
                        let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                        let dot_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_i16);
                        let dot_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_i16);
                        pos_acc[t] = _mm256_add_epi32(
                            pos_acc[t],
                            _mm256_add_epi32(
                                _mm256_mullo_epi32(dot_lo, sc_lo),
                                _mm256_mullo_epi32(dot_hi, sc_hi),
                            ),
                        );
                    }
                }
            }

            for t in 0..K {
                let xb = active_x[t].get_unchecked(b);
                let (dx_m, dx_e) = if use_predecoded {
                    (
                        *dx_mant.get_unchecked(t).get_unchecked(b),
                        *dx_exp.get_unchecked(t).get_unchecked(b),
                    )
                } else {
                    crate::simd_q4_types::decode_f16_mant_exp(xb.d_f16_bits).unwrap_or((0, 0))
                };
                let pos_t = if dw_m != 0 {
                    let pos_dot = hsum_epi32_avx2(pos_acc[t]);
                    crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(
                        pos_dot, dw_m, dw_e, dx_m, dx_e,
                    )
                } else {
                    0
                };
                let min_t = if dmin_m != 0 {
                    let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
                    let min_dot = hsum_epi32_avx2(_mm256_mullo_epi32(m_256, sub_256));
                    crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(
                        min_dot, dmin_m, dmin_e, dx_m, dx_e,
                    )
                } else {
                    0
                };
                acc[t] = acc[t].saturating_add(pos_t.saturating_sub(min_t));
            }
        }
        for t in 0..K {
            *out_f32[t].get_unchecked_mut(i) = daehan_core::q24_40_to_f32(acc[t]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq4_xs_row_dot_q8_sb_q24_40_avx2_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(
        daehan_contract::IQ4_XS_LUT_CENTROIDS_I8.as_ptr().cast::<__m128i>(),
    );
    let mut acc = 0i64;
    for (b, xb) in x_blocks.iter().enumerate() {
        let blk_ptr = row_blocks
            .as_ptr()
            .add(b * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES);
        let blk_ref: &[u8; 136] = &*(blk_ptr.cast::<[u8; 136]>());
        let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let Some((dw_m, dw_e)) = crate::simd_q4_types::decode_f16_mant_exp(d_w) else {
            continue;
        };
        let Some((dx_m, dx_e)) = crate::simd_q4_types::decode_f16_mant_exp(xb.d_f16_bits) else {
            continue;
        };
        if dw_m == 0 || dx_m == 0 {
            continue;
        }
        let w_dot = iq4_xs_block_weighted_dot_avx2_with_lut(blk_ref, &xb.qs, lut128);
        acc = acc.saturating_add(crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(
            w_dot, dw_m, dw_e, dx_m, dx_e,
        ));
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_k_row_dot_q8_sb_q24_40_avx2_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
    let mut acc = 0i64;
    for (b, xb) in x_blocks.iter().enumerate() {
        let blk_ptr = row_blocks
            .as_ptr()
            .add(b * daehan_contract::Q4_K_SUPERBLOCK_BYTES);
        let blk_ref: &[u8; 144] = &*(blk_ptr.cast::<[u8; 144]>());
        let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let dmin_w = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
        let (dw_m, dw_e) = crate::simd_q4_types::decode_f16_mant_exp(d_w).unwrap_or((0, 0));
        let (dmin_m, dmin_e) = crate::simd_q4_types::decode_f16_mant_exp(dmin_w).unwrap_or((0, 0));
        let Some((dx_m, dx_e)) = crate::simd_q4_types::decode_f16_mant_exp(xb.d_f16_bits) else {
            continue;
        };
        if dx_m == 0 || (dw_m == 0 && dmin_m == 0) {
            continue;
        }
        let (sc, m_arr) = decode_q4_k_scales_mins_i32(blk_ref);
        let pos_t = if dw_m != 0 {
            let qs_ptr = blk_ptr.add(16);
            let x_ptr = xb.qs.as_ptr();
            let mut pos_acc = zero;
            for chunk in 0..4 {
                let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                let q_lo = _mm256_and_si256(raw32, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                let xp = x_ptr.add(chunk * 64);
                let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
                let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                let dot_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_i16);
                let dot_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_i16);
                pos_acc = _mm256_add_epi32(
                    pos_acc,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
                        _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
                    ),
                );
            }
            let pos_dot = hsum_epi32_avx2(pos_acc);
            crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(pos_dot, dw_m, dw_e, dx_m, dx_e)
        } else {
            0
        };
        let min_t = if dmin_m != 0 {
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
            let min_dot = hsum_epi32_avx2(_mm256_mullo_epi32(m_256, sub_256));
            crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(min_dot, dmin_m, dmin_e, dx_m, dx_e)
        } else {
            0
        };
        acc = acc.saturating_add(pos_t.saturating_sub(min_t));
    }
    acc
}

/// Whole-row-stripe multi-token (`m_width in 1..=4`) `IQ4_XS` × `Q8SuperBlock256` kernel on
/// `AVX2` (`0`-LSB identical `Q24.40`, single CPUID check, hoisted `lut128`, 1x weight read
/// across all active tokens, zero per-block atomics).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn try_eval_iq4_xs_rows_q8_sb_multi_token_avx2(
    packed_matrix: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[crate::simd_q4_types::Q8SuperBlock256]],
    out_per_token: &mut [&mut [f32]; 4],
) -> bool {
    if cols == 0 || cols % daehan_contract::Q4_SUPERBLOCK_WEIGHTS != 0 || row_end < row_start {
        return false;
    }
    let n_blocks = cols / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let Some(row_bytes) = n_blocks.checked_mul(daehan_contract::IQ4_XS_SUPERBLOCK_BYTES) else {
        return false;
    };
    let Some(end_byte) = row_end.checked_mul(row_bytes) else {
        return false;
    };
    if end_byte > packed_matrix.len() {
        return false;
    }
    let n_rows = row_end - row_start;
    let m_cap = m_width.min(4);
    let mut active_m = [0usize; 4];
    let mut k_active = 0usize;
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) != 0 {
            if m >= x_blocks_per_token.len()
                || x_blocks_per_token[m].len() < n_blocks
                || out_per_token[m].len() < n_rows
            {
                return false;
            }
            active_m[k_active] = m;
            k_active += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        if n_rows == 0 || k_active == 0 {
            return true;
        }
        let [o0, o1, o2, o3] = out_per_token;
        let mut slots: [Option<&mut [f32]>; 4] = [Some(*o0), Some(*o1), Some(*o2), Some(*o3)];
        match k_active {
            1 => {
                let m0 = active_m[0];
                let mut outs = [slots[m0].take().unwrap()];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx2::<1>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0]],
                        &mut outs,
                    );
                }
            }
            2 => {
                let (m0, m1) = (active_m[0], active_m[1]);
                let mut outs = [slots[m0].take().unwrap(), slots[m1].take().unwrap()];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx2::<2>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0], x_blocks_per_token[m1]],
                        &mut outs,
                    );
                }
            }
            3 => {
                let (m0, m1, m2) = (active_m[0], active_m[1], active_m[2]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                ];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx2::<3>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                        ],
                        &mut outs,
                    );
                }
            }
            4 => {
                let (m0, m1, m2, m3) = (active_m[0], active_m[1], active_m[2], active_m[3]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                    slots[m3].take().unwrap(),
                ];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx2::<4>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                            x_blocks_per_token[m3],
                        ],
                        &mut outs,
                    );
                }
            }
            _ => return false,
        }
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (active_m, k_active, n_rows);
    false
}

/// Whole-row-stripe multi-token (`m_width in 1..=4`) `Q4_K` × `Q8SuperBlock256` kernel on
/// `AVX2` (`0`-LSB identical `Q24.40`, single CPUID check, 1x weight read across all active
/// tokens, zero per-block atomics).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn try_eval_q4_k_rows_q8_sb_multi_token_avx2(
    packed_matrix: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[crate::simd_q4_types::Q8SuperBlock256]],
    out_per_token: &mut [&mut [f32]; 4],
) -> bool {
    if cols == 0 || cols % daehan_contract::Q4_SUPERBLOCK_WEIGHTS != 0 || row_end < row_start {
        return false;
    }
    let n_blocks = cols / daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
    let Some(row_bytes) = n_blocks.checked_mul(daehan_contract::Q4_K_SUPERBLOCK_BYTES) else {
        return false;
    };
    let Some(end_byte) = row_end.checked_mul(row_bytes) else {
        return false;
    };
    if end_byte > packed_matrix.len() {
        return false;
    }
    let n_rows = row_end - row_start;
    let m_cap = m_width.min(4);
    let mut active_m = [0usize; 4];
    let mut k_active = 0usize;
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) != 0 {
            if m >= x_blocks_per_token.len()
                || x_blocks_per_token[m].len() < n_blocks
                || out_per_token[m].len() < n_rows
            {
                return false;
            }
            active_m[k_active] = m;
            k_active += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        if n_rows == 0 || k_active == 0 {
            return true;
        }
        let [o0, o1, o2, o3] = out_per_token;
        let mut slots: [Option<&mut [f32]>; 4] = [Some(*o0), Some(*o1), Some(*o2), Some(*o3)];
        match k_active {
            1 => {
                let m0 = active_m[0];
                let mut outs = [slots[m0].take().unwrap()];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx2::<1>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0]],
                        &mut outs,
                    );
                }
            }
            2 => {
                let (m0, m1) = (active_m[0], active_m[1]);
                let mut outs = [slots[m0].take().unwrap(), slots[m1].take().unwrap()];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx2::<2>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0], x_blocks_per_token[m1]],
                        &mut outs,
                    );
                }
            }
            3 => {
                let (m0, m1, m2) = (active_m[0], active_m[1], active_m[2]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                ];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx2::<3>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                        ],
                        &mut outs,
                    );
                }
            }
            4 => {
                let (m0, m1, m2, m3) = (active_m[0], active_m[1], active_m[2], active_m[3]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                    slots[m3].take().unwrap(),
                ];
                // SAFETY: CPUID verified AVX2; packed_matrix, x_blocks, and out bounds verified above.
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx2::<4>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                            x_blocks_per_token[m3],
                        ],
                        &mut outs,
                    );
                }
            }
            _ => return false,
        }
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (active_m, k_active, n_rows);
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let lut256_u8 = build_iq4_xs_lut_u8_256();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc = 0i64;
    for (b, xb) in x_blocks.iter().enumerate() {
        let blk_ptr = row_blocks
            .as_ptr()
            .add(b * daehan_contract::IQ4_XS_SUPERBLOCK_BYTES);
        let blk_ref: &[u8; 136] = &*(blk_ptr.cast::<[u8; 136]>());
        let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let Some((dw_m, dw_e)) = crate::simd_q4_types::decode_f16_mant_exp(d_w) else {
            continue;
        };
        let Some((dx_m, dx_e)) = crate::simd_q4_types::decode_f16_mant_exp(xb.d_f16_bits) else {
            continue;
        };
        if dw_m == 0 || dx_m == 0 {
            continue;
        }
        let sc = decode_iq4_xs_subscales_i32(blk_ref);
        let sc_256 = _mm256_loadu_si256(sc.as_ptr().cast::<__m256i>());
        let qs_ptr = blk_ptr.add(8);
        let x_ptr = xb.qs.as_ptr();
        let mut pos_acc = zero;
        for g in 0..4usize {
            let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
            let lo_256 = _mm256_and_si256(raw32, mask_0f);
            let hi_256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
            let w_lo_both = _mm256_shuffle_epi8(lut256_u8, lo_256);
            let w_hi_both = _mm256_shuffle_epi8(lut256_u8, hi_256);
            let w_ib0 = _mm256_permute2x128_si256::<0x20>(w_lo_both, w_hi_both);
            let w_ib1 = _mm256_permute2x128_si256::<0x31>(w_lo_both, w_hi_both);
            let x0 = _mm256_loadu_si256(x_ptr.add(g * 64).cast::<__m256i>());
            let x1 = _mm256_loadu_si256(x_ptr.add(g * 64 + 32).cast::<__m256i>());
            let d0 = _mm256_dpbusd_avx_epi32(zero, w_ib0, x0);
            let d1 = _mm256_dpbusd_avx_epi32(zero, w_ib1, x1);
            pos_acc = _mm256_add_epi32(
                pos_acc,
                _mm256_add_epi32(
                    _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc[g * 2])),
                    _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc[g * 2 + 1])),
                ),
            );
        }
        let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
        let bias_sum = hsum_epi32_avx2(_mm256_mullo_epi32(sc_256, sub_256));
        let w_dot = hsum_epi32_avx2(pos_acc) - (bias_sum << 7);
        acc = acc.saturating_add(crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(
            w_dot, dw_m, dw_e, dx_m, dx_e,
        ));
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn q4_k_row_dot_q8_sb_q24_40_avx2_vnni_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let mut acc = 0i64;
    for (b, xb) in x_blocks.iter().enumerate() {
        let blk_ptr = row_blocks
            .as_ptr()
            .add(b * daehan_contract::Q4_K_SUPERBLOCK_BYTES);
        let blk_ref: &[u8; 144] = &*(blk_ptr.cast::<[u8; 144]>());
        let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let dmin_w = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
        let (dw_m, dw_e) = crate::simd_q4_types::decode_f16_mant_exp(d_w).unwrap_or((0, 0));
        let (dmin_m, dmin_e) = crate::simd_q4_types::decode_f16_mant_exp(dmin_w).unwrap_or((0, 0));
        let Some((dx_m, dx_e)) = crate::simd_q4_types::decode_f16_mant_exp(xb.d_f16_bits) else {
            continue;
        };
        if dx_m == 0 || (dw_m == 0 && dmin_m == 0) {
            continue;
        }
        let (sc, m_arr) = decode_q4_k_scales_mins_i32(blk_ref);
        let pos_t = if dw_m != 0 {
            let qs_ptr = blk_ptr.add(16);
            let x_ptr = xb.qs.as_ptr();
            let mut pos_acc = zero;
            for chunk in 0..4usize {
                let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                let q_lo = _mm256_and_si256(raw32, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                let xp = x_ptr.add(chunk * 64);
                let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
                let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                let dot_lo = _mm256_dpbusd_avx_epi32(zero, q_lo, x_lo);
                let dot_hi = _mm256_dpbusd_avx_epi32(zero, q_hi, x_hi);
                pos_acc = _mm256_add_epi32(
                    pos_acc,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
                        _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
                    ),
                );
            }
            let pos_dot = hsum_epi32_avx2(pos_acc);
            crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(pos_dot, dw_m, dw_e, dx_m, dx_e)
        } else {
            0
        };
        let min_t = if dmin_m != 0 {
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
            let min_dot = hsum_epi32_avx2(_mm256_mullo_epi32(m_256, sub_256));
            crate::simd_q4_types::q24_40_term_from_decoded_f16_i64(min_dot, dmin_m, dmin_e, dx_m, dx_e)
        } else {
            0
        };
        acc = acc.saturating_add(pos_t.saturating_sub(min_t));
    }
    acc
}

/// Safe checked row-level `IQ4_XS` × `Q8SuperBlock256` `Q24.40` (`i64`) dot product (`AVX-VNNI` -> `AVX2`).
#[must_use]
pub fn try_iq4_xs_row_dot_q8_sb_q24_40_avx2(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> Option<i64> {
    if let Some(v) = try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni(row_blocks, x_blocks) {
        return Some(v);
    }
    if x_blocks.is_empty() {
        return None;
    }
    let needed = x_blocks
        .len()
        .checked_mul(daehan_contract::IQ4_XS_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID confirmed `avx2` and `row_blocks.len() >= x_blocks.len() * 136`.
        return Some(unsafe { iq4_xs_row_dot_q8_sb_q24_40_avx2_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

/// Safe checked row-level `IQ4_XS` × `Q8SuperBlock256` `Q24.40` (`i64`) dot product on `AVX-VNNI`.
#[must_use]
pub fn try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> Option<i64> {
    if x_blocks.is_empty() {
        return None;
    }
    let needed = x_blocks
        .len()
        .checked_mul(daehan_contract::IQ4_XS_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID confirmed `avx2` + `avxvnni` and bounds checked above.
        return Some(unsafe { iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

/// Safe checked row-level `Q4_K` × `Q8SuperBlock256` `Q24.40` (`i64`) dot product (`AVX-VNNI` -> `AVX2`).
#[must_use]
pub fn try_q4_k_row_dot_q8_sb_q24_40_avx2(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> Option<i64> {
    if let Some(v) = try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni(row_blocks, x_blocks) {
        return Some(v);
    }
    if x_blocks.is_empty() {
        return None;
    }
    let needed = x_blocks
        .len()
        .checked_mul(daehan_contract::Q4_K_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID confirmed `avx2` and `row_blocks.len() >= x_blocks.len() * 144`.
        return Some(unsafe { q4_k_row_dot_q8_sb_q24_40_avx2_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

/// Safe checked row-level `Q4_K` × `Q8SuperBlock256` `Q24.40` (`i64`) dot product on `AVX-VNNI`.
#[must_use]
pub fn try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4_types::Q8SuperBlock256],
) -> Option<i64> {
    if x_blocks.is_empty() {
        return None;
    }
    let needed = x_blocks
        .len()
        .checked_mul(daehan_contract::Q4_K_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID confirmed `avx2` + `avxvnni` and bounds checked above.
        return Some(unsafe { q4_k_row_dot_q8_sb_q24_40_avx2_vnni_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aligned_arena::AlignedArena;
    use daehan_core::{pack_trits_into, ternary_dot_i32, vq165_packed_row_bytes};

    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[test]
    fn test_avx2_dot_bit_exact_adversarial_and_randomized() {
        let disp = TernaryLutDispatcher::new();
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);

        // 1. Adversarial w=-1, x=-128 across various non-32-multiple lengths
        for &len in &[1usize, 3, 7, 15, 19, 31, 32, 33, 63, 64, 67, 127, 128, 129, 255, 513] {
            let weights = vec![-1i8; len];
            let acts = vec![-128i8; len];
            let mut arena = AlignedArena::new_cacheline_aligned(len.div_ceil(4).max(32)).unwrap();
            let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
            let packed = &arena.as_slice()[..packed_len];
            let crc = crc32c(packed);

            let expected = ternary_dot_i32(&weights, &acts);
            assert_eq!(expected, (len as i32) * 128);

            let (got, used_avx2) = disp.dot_packed_checked(packed, &acts, Some(crc), 1.0);
            assert_eq!(got, expected, "mismatch at len={len}");
            if disp.avx2_available() {
                assert!(used_avx2);
            }
        }

        // 2. Randomized fuzz vectors across lengths 1..=600
        for case in 0..64 {
            let len = 1 + ((rng.next_u64() as usize) % 600);
            let mut weights = Vec::with_capacity(len);
            let mut acts = Vec::with_capacity(len);
            for _ in 0..len {
                let w = match rng.next_u64() % 3 {
                    0 => -1i8,
                    1 => 0i8,
                    _ => 1i8,
                };
                let x = (rng.next_u64() & 0xFF) as i8;
                weights.push(w);
                acts.push(x);
            }
            let mut arena = AlignedArena::new_cacheline_aligned(len.div_ceil(4).max(32)).unwrap();
            let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
            let packed = &arena.as_slice()[..packed_len];
            let expected = ternary_dot_i32(&weights, &acts);
            let (got, _) = disp.dot_packed_checked(packed, &acts, None, 1.0);
            assert_eq!(got, expected, "random case {case} (len={len}) mismatch");
        }

        // 3. Reserved 0b11 normalization check (all 0xFF bytes -> 0)
        let mut arena = AlignedArena::new_cacheline_aligned(64).unwrap();
        arena.as_mut_slice().fill(0xFF);
        let acts = vec![-128i8; 256];
        let (got_res, _) = disp.dot_packed_checked(arena.as_slice(), &acts, None, 1.0);
        assert_eq!(got_res, 0);
    }

    #[test]
    fn test_avx2_gemv_i16_split_lut_bit_exact() {
        let disp = TernaryLutDispatcher::new();
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);

        for &(rows, cols) in &[
            (1, 5),
            (17, 33),
            (32, 64),
            (35, 131),
            (64, 256),
            (99, 300),
        ] {
            let mut weights = vec![0i8; rows * cols];
            let mut acts = vec![0i8; cols];
            for (i, w) in weights.iter_mut().enumerate() {
                *w = if i % 11 == 0 {
                    -1
                } else {
                    match rng.next_u64() % 3 {
                        0 => -1,
                        1 => 0,
                        _ => 1,
                    }
                };
            }
            for (i, x) in acts.iter_mut().enumerate() {
                *x = if i % 7 == 0 {
                    -128
                } else {
                    (rng.next_u64() & 0xFF) as i8
                };
            }

            let tiled_len = packed_gemv_tiled_len(rows, cols);
            let mut arena = AlignedArena::new_cacheline_aligned(tiled_len).unwrap();
            pack_gemv_tiled_into(&weights, rows, cols, arena.as_mut_slice());
            let mut scratch = vec![0u8; lut_scratch_len(cols)];
            let mut out_avx2 = vec![0i32; rows];

            let crc = crc32c(arena.as_slice());
            let used_avx2 = disp.gemv_tiled_checked(
                arena.as_slice(),
                &acts,
                rows,
                cols,
                &mut out_avx2,
                &mut scratch,
                Some(crc),
                1.0,
            );
            if disp.avx2_available() {
                assert!(used_avx2);
            }

            for r in 0..rows {
                let expected = ternary_dot_i32(&weights[r * cols..(r + 1) * cols], &acts);
                assert_eq!(
                    out_avx2[r], expected,
                    "GEMV mismatch at rows={rows}, cols={cols}, r={r}"
                );
            }
        }

        // Adversarial worst-case i16 accumulation test: all w=-1, x=-128 across 512 cols
        let rows = 32;
        let cols = 512;
        let weights = vec![-1i8; rows * cols];
        let acts = vec![-128i8; cols];
        let mut arena = AlignedArena::new_cacheline_aligned(packed_gemv_tiled_len(rows, cols)).unwrap();
        pack_gemv_tiled_into(&weights, rows, cols, arena.as_mut_slice());
        let mut scratch = vec![0u8; lut_scratch_len(cols)];
        let mut out = vec![0i32; rows];
        disp.gemv_tiled_checked(arena.as_slice(), &acts, rows, cols, &mut out, &mut scratch, None, 1.0);
        for &val in &out {
            assert_eq!(val, 512 * 128);
        }
    }

    #[test]
    fn test_safe_baseline_fallback_circuit_breaker() {
        let disp = TernaryLutDispatcher::new();
        let weights = vec![1i8, -1, 0, 1, -1, -1, 1, 0, 1, -1, 1, -1, 1, 1, -1, -1,
                           1, -1, 0, 1, -1, -1, 1, 0, 1, -1, 1, -1, 1, 1, -1, -1];
        let acts = vec![-128i8; 32];
        let expected = ternary_dot_i32(&weights, &acts);

        let mut arena = AlignedArena::new_cacheline_aligned(64).unwrap();
        let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
        let packed = &arena.as_slice()[..packed_len];
        let good_crc = crc32c(packed);

        let fb0 = disp.fallback_count();

        // 1. Corrupt CRC triggers fallback
        let (r_crc, used_crc) = disp.dot_packed_checked(packed, &acts, Some(good_crc ^ 1), 1.0);
        assert!(!used_crc);
        assert_eq!(r_crc, expected);
        assert_eq!(disp.fallback_count(), fb0 + 1);

        // 2. NaN activation scale triggers fallback
        let (r_nan, used_nan) = disp.dot_packed_checked(packed, &acts, Some(good_crc), f32::NAN);
        assert!(!used_nan);
        assert_eq!(r_nan, expected);
        assert_eq!(disp.fallback_count(), fb0 + 2);

        // 3. Inf activation scale triggers fallback
        let (r_inf, used_inf) = disp.dot_packed_checked(packed, &acts, Some(good_crc), f32::INFINITY);
        assert!(!used_inf);
        assert_eq!(r_inf, expected);
        assert_eq!(disp.fallback_count(), fb0 + 3);

        // 4. Unaligned slice (offset +1) triggers fallback
        arena.copy_from_slice_at(1, &packed.to_vec()).unwrap();
        let unaligned = &arena.as_slice()[1..1 + packed_len];
        let (r_unalign, used_unalign) = disp.dot_packed_checked(unaligned, &acts, None, 1.0);
        assert!(!used_unalign);
        assert_eq!(r_unalign, expected);
        assert_eq!(disp.fallback_count(), fb0 + 4);
    }

    #[test]
    fn test_int4_avx2_fma_matches_scalar() {
        let rows = 32;
        let cols = 128;
        let mut rng = XorShift64(0xABCD_EF01_2345_6789);
        let mut packed = vec![0u8; rows * (cols / 2)];
        for b in &mut packed {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        let mut scales = vec![0.0f32; rows * (cols / 32)];
        for s in &mut scales {
            *s = 0.01 + ((rng.next_u64() & 0x3F) as f32) * 0.001;
        }
        let mut acts = vec![0.0f32; cols];
        for x in &mut acts {
            *x = (((rng.next_u64() & 0xFF) as i8) as f32) * 0.05;
        }
        let mut out_scalar = vec![0.0f32; rows];
        let mut out_avx2 = vec![0.0f32; rows];
        int4_dequant_fma_gemv_scalar(&packed, &scales, &acts, rows, cols, &mut out_scalar);
        let _ = int4_dequant_fma_gemv_checked(&packed, &scales, &acts, rows, cols, &mut out_avx2);
        for r in 0..rows {
            assert!(
                (out_scalar[r] - out_avx2[r]).abs() < 1e-4,
                "INT4 AVX2/scalar mismatch at row {r}: {} vs {}",
                out_scalar[r],
                out_avx2[r]
            );
        }
    }

    #[test]
    fn test_vq165_avx512_avx2_scalar_bit_exact_parity() {
        use daehan_core::vq165_pack_row_into;

        let disp = Vq165LutDispatcher::new();
        let mut rng = XorShift64(0x165B_DAE4_A105_2026);

        // Extreme signed i8 codebook spanning full [-128, 127] range to stress i16 saturation guards
        let mut codebook = [0i8; 64];
        for (i, slot) in codebook.iter_mut().enumerate() {
            *slot = if i == 0 {
                -128
            } else if i == 63 {
                127
            } else {
                ((i as i16 * 4) - 128).clamp(-128, 127) as i8
            };
        }

        for &cols in &[1usize, 13, 63, 64, 127, 192, 255, 256, 257, 384, 512, 601] {
            let mut indices = vec![0u8; cols];
            let mut acts = vec![0i8; cols];
            for c in 0..cols {
                indices[c] = (rng.next_u64() & 0x3F) as u8;
                acts[c] = if c % 5 == 0 {
                    -128
                } else if c % 7 == 0 {
                    127
                } else {
                    (rng.next_u64() & 0xFF) as i8
                };
            }

            let row_bytes = vq165_packed_row_bytes(cols);
            let mut arena = AlignedArena::new_cacheline_aligned(row_bytes).unwrap();
            vq165_pack_row_into(&indices, cols, arena.as_mut_slice());
            let packed = &arena.as_slice()[..row_bytes];
            let crc = crc32c(packed);

            let scalar_oracle = vq165_dot_packed_scalar_i32(packed, &codebook, &acts);

            // Best available SIMD tier (AVX-512 VBMI+VNNI or AVX2)
            disp.set_force_scalar(false);
            disp.set_force_avx2_max(false);
            let (got_best, backend_best) =
                disp.dot_packed_checked(packed, &codebook, &acts, Some(crc), 1.0);
            assert_eq!(got_best, scalar_oracle, "best-tier VQ165 mismatch at cols={cols}");
            if disp.avx512_available() {
                assert_eq!(backend_best, SimdLutBackend::Avx512VbmiVnni);
            } else if disp.avx2_available() {
                assert_eq!(backend_best, SimdLutBackend::Avx2);
            }

            // Explicit AVX2 tier test (even on AVX-512 hosts!)
            disp.set_force_avx2_max(true);
            let (got_avx2, backend_avx2) =
                disp.dot_packed_checked(packed, &codebook, &acts, Some(crc), 1.0);
            assert_eq!(got_avx2, scalar_oracle, "AVX2 VQ165 mismatch at cols={cols}");
            if disp.avx2_available() {
                assert_eq!(backend_avx2, SimdLutBackend::Avx2);
            }

            // Corrupt CRC circuit-breaker fallback test
            let fb_before = disp.fallback_count();
            let (got_fb, backend_fb) =
                disp.dot_packed_checked(packed, &codebook, &acts, Some(crc ^ 0xFF), 1.0);
            assert_eq!(got_fb, scalar_oracle);
            assert_eq!(backend_fb, SimdLutBackend::ScalarFallback);
            assert_eq!(disp.fallback_count(), fb_before + 1);
        }

        // GEMV f32 multi-row parity check
        disp.set_force_avx2_max(false);
        disp.set_force_scalar(false);
        let rows = 16;
        let cols = 300;
        let row_bytes = vq165_packed_row_bytes(cols);
        let mut mat_arena = AlignedArena::new_cacheline_aligned(rows * row_bytes).unwrap();
        for r in 0..rows {
            let mut idx_row = vec![0u8; cols];
            for c in 0..cols {
                idx_row[c] = ((r * 19 + c * 7) & 0x3F) as u8;
            }
            let start = r * row_bytes;
            vq165_pack_row_into(&idx_row, cols, &mut mat_arena.as_mut_slice()[start..start + row_bytes]);
        }
        let scales: Vec<f32> = (0..rows).map(|r| 0.015625 * (1.0 + r as f32 * 0.1)).collect();
        let acts: Vec<i8> = (0..cols).map(|c| ((c as i32 * 13) % 251 - 125) as i8).collect();
        let mut out_simd = vec![0.0f32; rows];
        let mut out_ref = vec![0.0f32; rows];
        vq165_gemv_scalar_f32(
            mat_arena.as_slice(),
            &codebook,
            &scales,
            0.0625,
            &acts,
            rows,
            cols,
            &mut out_ref,
        );
        let _ = disp.gemv_checked(
            mat_arena.as_slice(),
            &codebook,
            &scales,
            0.0625,
            &acts,
            rows,
            cols,
            &mut out_simd,
            None,
        );
        for r in 0..rows {
            assert!(
                (out_simd[r] - out_ref[r]).abs() <= 1e-5,
                "VQ165 GEMV row {r} mismatch: {} vs {}",
                out_simd[r],
                out_ref[r]
            );
        }
    }

    #[test]
    fn test_eng14_simd_avx2_checked_mul_overflow_guards() {
        // 1. Checked length helpers must detect overflow instead of wrapping to small numbers!
        assert_eq!(packed_gemv_tiled_len_checked(usize::MAX / 2, 128), None);
        assert_eq!(packed_gemv_tiled_len(usize::MAX / 2, 128), usize::MAX);
        assert_eq!(lut_scratch_len_checked(usize::MAX), None);
        assert_eq!(lut_scratch_len(usize::MAX), usize::MAX);

        // 2. Safe dispatchers MUST reject overflowing (rows, cols) without entering AVX2 / UB.
        let disp_t = TernaryLutDispatcher::new();
        let arena = AlignedArena::new_cacheline_aligned(64).unwrap();
        let acts = [1i8; 64];
        let mut out_i32 = [0i32; 4];
        let mut lut_scratch = [0u8; 1024];
        let used_avx2 = disp_t.gemv_tiled_checked(
            arena.as_slice(),
            &acts,
            usize::MAX / 4,
            64,
            &mut out_i32,
            &mut lut_scratch,
            None,
            1.0,
        );
        assert!(!used_avx2, "overflowing (rows, cols) must never enter AVX2 fast path");

        let disp_v = Vq165LutDispatcher::new();
        let codebook = [0i8; 64];
        let scales = [1.0f32; 4];
        let mut out_f32 = [1.0f32; 4];
        let backend = disp_v.gemv_checked(
            arena.as_slice(),
            &codebook,
            &scales,
            1.0,
            &acts,
            4,
            usize::MAX,
            &mut out_f32,
            None,
        );
        assert_eq!(backend, SimdLutBackend::ScalarFallback);

        // 3. Direct unsafe AVX2 kernels must panic/guard BEFORE any OOB raw-pointer access!
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                let res_t = std::panic::catch_unwind(|| {
                    let mut o = [0i32; 4];
                    let mut lut = [0u8; 128];
                    // Crafted (rows, cols) whose unchecked `row_blocks * col_groups * 32` would wrap!
                    let craft_rows = (1usize << (usize::BITS - 5)) + 32;
                    let craft_cols = 128usize;
                    // SAFETY: CPUID verified avx2; overflow panic fires before pointer arithmetic.
                    unsafe {
                        ternary_gemv_lut_avx2(&[0u8; 64], &[0i8; 128], craft_rows, craft_cols, &mut o, &mut lut);
                    }
                });
                assert!(res_t.is_err(), "ternary_gemv_lut_avx2 must panic on checked_mul overflow");

                // vq165_gemv_avx2 with overflowing cols must zero out safely without OOB read.
                let mut o_vq = [7.0f32; 4];
                // SAFETY: CPUID verified avx2; checked_mul returns early and zeros output.
                unsafe {
                    vq165_gemv_avx2(&[0u8; 64], &codebook, &scales, 1.0, &acts, 4, usize::MAX, &mut o_vq);
                }
                assert_eq!(o_vq, [0.0f32; 4]);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let res_i4 = std::panic::catch_unwind(|| {
                    let mut o = [0.0f32; 4];
                    let craft_rows = (1usize << (usize::BITS - 5)) + 1;
                    // SAFETY: CPUID verified avx2+fma; overflow panic fires before pointer arithmetic.
                    unsafe {
                        int4_dequant_fma_gemv_avx2(&[0u8; 64], &[1.0f32; 4], &[0.0f32; 64], craft_rows, 64, &mut o);
                    }
                });
                assert!(res_i4.is_err(), "int4_dequant_fma_gemv_avx2 must panic on checked_mul overflow");
            }
        }
    }
}
