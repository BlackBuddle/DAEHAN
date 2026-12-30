// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust `FP32` Qwen3.6 reference forward oracle (`3:1 Gated DeltaNet + 1:3 GQA + SwiGLU MoE`
//! with decoupled `head_dim`, partial RoPE, causal `Conv1D`, `2:1` grouped-value recurrence,
//! `RMSNormGated`, and sigmoid-gated shared expert), symmetric `INT8` row-scale quantizer, and
//! 509-bin histogram-accelerated `1.65-bit` 64-entry VQ-LUT Lloyd-Max fitter
//! (`0` unsafe, `0` OS I/O, `0` external crates).

use crate::math::{vq165_pack_row_into, vq165_packed_row_bytes, VQ165_BLOCK_WEIGHTS};

const VQ165_HIST_BINS: usize = 509;

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Symmetric per-row `INT8` quantization (`scale = max(|x|) / 127.0`, fallback `1.0 / 127.0`).
pub fn quantize_row_symmetric_i8(src: &[f32], dst_i8: &mut [i8]) -> f32 {
    assert!(
        dst_i8.len() >= src.len(),
        "quantize_row_symmetric_i8: dst_i8 too small ({} < {})",
        dst_i8.len(),
        src.len()
    );
    let mut max_abs = 0.0f32;
    for &v in src {
        if v.is_finite() {
            max_abs = max_abs.max(v.abs());
        }
    }
    if max_abs <= 1e-12 {
        dst_i8[..src.len()].fill(0);
        return 1.0 / 127.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (dst, &v) in dst_i8.iter_mut().zip(src.iter()) {
        *dst = if v.is_finite() {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
    }
    scale
}

/// Symmetric per-row `INT8` matrix quantization returning `(quantized_i8, row_scales)`.
#[must_use]
pub fn quantize_matrix_symmetric_i8(src: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(
        src.len() >= rows.saturating_mul(cols),
        "quantize_matrix_symmetric_i8: src too small"
    );
    let mut q = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let base = r * cols;
        scales[r] = quantize_row_symmetric_i8(&src[base..base + cols], &mut q[base..base + cols]);
    }
    (q, scales)
}

#[inline]
fn nearest_sorted_f32(centroids: &[f32; 64], v: f32) -> usize {
    let idx = centroids.partition_point(|&c| c < v);
    if idx == 0 {
        0
    } else if idx >= 64 {
        63
    } else if (v - centroids[idx - 1]).abs() <= (centroids[idx] - v).abs() {
        idx - 1
    } else {
        idx
    }
}

#[inline]
fn nearest_sorted_i8(centroids: &[i8; 64], v: f32) -> usize {
    let idx = centroids.partition_point(|&c| f32::from(c) < v);
    if idx == 0 {
        0
    } else if idx >= 64 {
        63
    } else if (v - f32::from(centroids[idx - 1])).abs() <= (f32::from(centroids[idx]) - v).abs() {
        idx - 1
    } else {
        idx
    }
}

#[inline]
fn half_int_hist_bin(nv: f32) -> usize {
    ((nv + 127.0) * 2.0).round().clamp(0.0, 508.0) as usize
}

/// Fit a 64-entry `i8` VQ-1.65b codebook (always containing `0`) via `iters.clamp(1, 6)`
/// 509-bin half-integer histogram 1D Lloyd-Max passes and pack every row in `O(1)` per weight
/// via a `509`-entry LUT into canonical `192 B` (`256`-weight) blocks (zero `norm_weights` alloc).
///
/// Requires `cols > 0 && cols % 256 == 0`.
#[must_use]
pub fn fit_vq165_matrix_64(
    src: &[f32],
    rows: usize,
    cols: usize,
    iters: usize,
) -> ([i8; 64], Vec<f32>, Vec<u8>) {
    assert!(
        cols > 0 && cols % VQ165_BLOCK_WEIGHTS == 0,
        "fit_vq165_matrix_64: cols ({cols}) must be a positive multiple of {VQ165_BLOCK_WEIGHTS}"
    );
    assert!(
        src.len() >= rows.saturating_mul(cols),
        "fit_vq165_matrix_64: src too small"
    );

    let mut centroids_f32 = [0.0f32; 64];
    for (i, slot) in centroids_f32.iter_mut().enumerate() {
        *slot = -127.0 + (254.0 * (i as f32)) / 63.0;
    }
    centroids_f32[32] = 0.0;
    centroids_f32.sort_by(f32::total_cmp);

    if rows == 0 {
        let mut cb = [0i8; 64];
        for (dst, &c) in cb.iter_mut().zip(centroids_f32.iter()) {
            *dst = c.round().clamp(-127.0, 127.0) as i8;
        }
        return (cb, Vec::new(), Vec::new());
    }

    // Pass 1: per-row max_abs scaling + 509-bin half-integer histogram (`0` `rows * cols * 4 B` alloc).
    let mut row_scales = vec![0.0f32; rows];
    let mut hist_counts = [0u64; VQ165_HIST_BINS];
    let mut hist_sums = [0.0f64; VQ165_HIST_BINS];

    for r in 0..rows {
        let base = r * cols;
        let row = &src[base..base + cols];
        let mut max_abs = 0.0f32;
        for &v in row {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        if max_abs <= 1e-12 {
            row_scales[r] = 1.0 / 127.0;
            hist_counts[254] += cols as u64;
        } else {
            row_scales[r] = max_abs / 127.0;
            let inv_scale = 127.0 / max_abs;
            for &v in row {
                let nv = if v.is_finite() {
                    (v * inv_scale).clamp(-127.0, 127.0)
                } else {
                    0.0
                };
                let bin = half_int_hist_bin(nv);
                hist_counts[bin] += 1;
                hist_sums[bin] += f64::from(nv);
            }
        }
    }

    // 1D Lloyd-Max directly on the 509 histogram bins (`O(passes * 509 * log2(64))`).
    let passes = iters.clamp(1, 6);
    for _ in 0..passes {
        let mut sums = [0.0f64; 64];
        let mut counts = [0u64; 64];
        for bin in 0..VQ165_HIST_BINS {
            let cnt = hist_counts[bin];
            if cnt == 0 {
                continue;
            }
            let bin_val = -127.0 + 0.5 * (bin as f32);
            let k = nearest_sorted_f32(&centroids_f32, bin_val);
            sums[k] += hist_sums[bin];
            counts[k] += cnt;
        }
        for k in 0..64 {
            if counts[k] > 0 {
                centroids_f32[k] = ((sums[k] / (counts[k] as f64)) as f32).clamp(-127.0, 127.0);
            }
        }
        // Keep one centroid anchored at exact 0.0
        let mut zero_slot = 0usize;
        let mut zero_dist = f32::INFINITY;
        for (k, &c) in centroids_f32.iter().enumerate() {
            let d = c.abs();
            if d < zero_dist {
                zero_dist = d;
                zero_slot = k;
            }
        }
        centroids_f32[zero_slot] = 0.0;
        centroids_f32.sort_by(f32::total_cmp);
    }

    let mut codebook = [0i8; 64];
    for (dst, &c) in codebook.iter_mut().zip(centroids_f32.iter()) {
        *dst = c.round().clamp(-127.0, 127.0) as i8;
    }
    if !codebook.contains(&0) {
        let mut best_k = 0usize;
        let mut best_abs = i16::MAX;
        for (k, &c) in codebook.iter().enumerate() {
            let a = i16::from(c).abs();
            if a < best_abs {
                best_abs = a;
                best_k = k;
            }
        }
        codebook[best_k] = 0;
    }
    codebook.sort_unstable();

    // Build O(1) bin -> codebook index LUT (exact since integer centroids have half-integer boundaries).
    let mut bin_to_code = [0u8; VQ165_HIST_BINS];
    for (bin, slot) in bin_to_code.iter_mut().enumerate() {
        let bin_val = -127.0 + 0.5 * (bin as f32);
        *slot = nearest_sorted_i8(&codebook, bin_val) as u8;
    }

    // Pass 2: quantize and pack every row in O(1) per weight without allocating norm_weights.
    let row_bytes = vq165_packed_row_bytes(cols);
    let mut packed = vec![0u8; rows * row_bytes];
    let mut row_indices = vec![0u8; cols];
    for r in 0..rows {
        let w_base = r * cols;
        let inv_scale = 1.0 / row_scales[r];
        let row = &src[w_base..w_base + cols];
        for (dst, &v) in row_indices.iter_mut().zip(row.iter()) {
            let nv = if v.is_finite() {
                (v * inv_scale).clamp(-127.0, 127.0)
            } else {
                0.0
            };
            *dst = bin_to_code[half_int_hist_bin(nv)];
        }
        let p_base = r * row_bytes;
        vq165_pack_row_into(&row_indices, cols, &mut packed[p_base..p_base + row_bytes]);
    }

    (codebook, row_scales, packed)
}

/// Pure `FP32` RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n, "rmsnorm_f32: weight length mismatch");
    assert_eq!(out.len(), n, "rmsnorm_f32: out length mismatch");
    if n == 0 {
        return;
    }
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv_rms = (1.0 / ((sum_sq / (n as f64)) + f64::from(eps)).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Pure `FP32` per-head RMSNorm (`num_heads` heads of width `head_dim`, sharing `weight[..head_dim]`).
pub fn rmsnorm_multihead_f32(
    x: &[f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert_eq!(weight.len(), head_dim, "rmsnorm_multihead_f32: weight length mismatch");
    let total = num_heads * head_dim;
    assert!(x.len() >= total && out.len() >= total);
    for h in 0..num_heads {
        let off = h * head_dim;
        rmsnorm_f32(
            &x[off..off + head_dim],
            weight,
            eps,
            &mut out[off..off + head_dim],
        );
    }
}

/// In-place per-head RMSNorm (`num_heads` heads of width `head_dim`, sharing `weight[..head_dim]`).
pub fn rmsnorm_multihead_inplace_f32(
    vec: &mut [f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    assert_eq!(
        weight.len(),
        head_dim,
        "rmsnorm_multihead_inplace_f32: weight length mismatch"
    );
    let total = num_heads * head_dim;
    assert!(vec.len() >= total);
    if head_dim == 0 {
        return;
    }
    for h in 0..num_heads {
        let off = h * head_dim;
        let slice = &mut vec[off..off + head_dim];
        let sum_sq: f64 = slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv_rms = (1.0 / ((sum_sq / (head_dim as f64)) + f64::from(eps)).sqrt()) as f32;
        for d in 0..head_dim {
            slice[d] = slice[d] * inv_rms * weight[d];
        }
    }
}

/// Canonical Qwen3.6 interleaved `M-RoPE` sections across `32` rotary pairs (`rotary_dim = 64`):
/// `11` temporal (T) + `11` height (H) + `10` width (W) = `32` pairs.
pub const MROPE_SECTIONS_QWEN36: [usize; 3] = [11, 11, 10];

/// Derive interleaved `M-RoPE` `[T, H, W]` section counts for `half = rotary_dim / 2` pairs.
/// For `half == 32` (`rotary_dim == 64`), returns exact `[11, 11, 10]`.
#[inline]
#[must_use]
pub const fn mrope_sections_for_half(half: usize) -> [usize; 3] {
    if half == 32 {
        return MROPE_SECTIONS_QWEN36;
    }
    let w = half / 3;
    let h = (half - w) / 2;
    let t = half - h - w;
    [t, h, w]
}

/// Exact HuggingFace `recomposition_frequencies` interleaved axis selector (`0=T`, `1=H`, `2=W`)
/// for rotary pair `pair in 0..half` under `sections = [T, H, W]` (`[11, 11, 10]` on Qwen3.6).
#[inline]
#[must_use]
pub const fn mrope_pair_axis(pair: usize, sections: [usize; 3]) -> usize {
    if pair % 3 == 1 && pair < sections[1] * 3 {
        1
    } else if pair % 3 == 2 && pair < sections[2] * 3 {
        2
    } else {
        0
    }
}

/// Compute interleaved `M-RoPE [11, 11, 10]` `cos` and `sin` tables for `0..(rotary_dim / 2)`
/// from 3D multimodal coordinates `pos_thw = [pos_t, pos_h, pos_w]`.
///
/// When `pos_thw == [pos, pos, pos]`, this is bit-identical to 1D partial RoPE at `pos`.
pub fn compute_mrope_cos_sin_f32(
    rotary_dim: usize,
    pos_thw: [u32; 3],
    theta: f32,
    cos_out: &mut [f32],
    sin_out: &mut [f32],
) {
    assert!(
        rotary_dim >= 2 && rotary_dim % 2 == 0,
        "compute_mrope_cos_sin_f32: rotary_dim ({rotary_dim}) must be even and >= 2"
    );
    let half = rotary_dim / 2;
    assert!(
        cos_out.len() >= half && sin_out.len() >= half,
        "compute_mrope_cos_sin_f32: output slices too small"
    );
    let sections = mrope_sections_for_half(half);
    let rdim_f = rotary_dim as f32;
    for i in 0..half {
        let axis = mrope_pair_axis(i, sections);
        let pos_f = pos_thw[axis] as f32;
        let inv_freq = theta.powf(-((2 * i) as f32) / rdim_f);
        let (s, c) = (pos_f * inv_freq).sin_cos();
        cos_out[i] = c;
        sin_out[i] = s;
    }
}

/// In-place half-split Partial Interleaved `M-RoPE [11, 11, 10]` over `0..rotary_dim` per head
/// using 3D multimodal position `pos_thw = [pos_t, pos_h, pos_w]`.
pub fn partial_mrope_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_thw: [u32; 3],
    theta: f32,
) {
    assert!(
        rotary_dim >= 2 && rotary_dim <= head_dim && rotary_dim % 2 == 0,
        "partial_mrope_inplace_f32: rotary_dim ({rotary_dim}) must be even and in 2..={head_dim}"
    );
    assert!(
        vec.len() >= num_heads * head_dim,
        "partial_mrope_inplace_f32: vec too small"
    );
    let half = rotary_dim / 2;
    let sections = mrope_sections_for_half(half);
    let rdim_f = rotary_dim as f32;
    for i in 0..half {
        let axis = mrope_pair_axis(i, sections);
        let pos_f = pos_thw[axis] as f32;
        let inv_freq = theta.powf(-((2 * i) as f32) / rdim_f);
        let angle = pos_f * inv_freq;
        let (sin_a, cos_a) = angle.sin_cos();
        for h in 0..num_heads {
            let base = h * head_dim;
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_a - x1 * sin_a;
            vec[base + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// In-place half-split Partial Rotary Position Embedding over `0..rotary_dim` per head of width
/// `head_dim` (`inv_freq = theta.powf(-(2*i) / rotary_dim)`). Dimensions `rotary_dim..head_dim`
/// remain unchanged.
pub fn partial_rope_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
) {
    let p = pos as u32;
    partial_mrope_inplace_f32(vec, num_heads, head_dim, rotary_dim, [p, p, p], theta);
}

/// In-place full-head Rotary Position Embedding (`rotary_dim == head_dim`).
pub fn rope_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
) {
    partial_rope_inplace_f32(vec, num_heads, head_dim, head_dim, pos, theta);
}

/// Causal depthwise `Conv1D` (`kernel = kernel_dim`) + `SiLU` step for `GatedDeltaNet`.
///
/// - `qkv_raw`: `[conv_dim]` current pre-conv frame
/// - `conv_weight`: `[conv_dim, kernel_dim]` (`w[c * kernel_dim + 0]` multiplies `t - (K-1)`,
///   `w[c * kernel_dim + (K-1)]` multiplies current `qkv_raw[c]`)
/// - `conv_state`: `[(kernel_dim - 1) * conv_dim]` rolling chronological history (`[frame, channel]`)
/// - `out`: `[conv_dim]` post-`Conv1D` + `SiLU` output
pub fn deltanet_conv1d_silu_step_f32(
    qkv_raw: &[f32],
    conv_weight: &[f32],
    conv_state: &mut [f32],
    conv_dim: usize,
    kernel_dim: usize,
    out: &mut [f32],
) {
    assert!(kernel_dim >= 1, "deltanet_conv1d_silu_step_f32: kernel_dim must be >= 1");
    let hist_frames = kernel_dim - 1;
    assert!(qkv_raw.len() >= conv_dim && out.len() >= conv_dim);
    assert!(conv_weight.len() >= conv_dim * kernel_dim);
    assert!(conv_state.len() >= hist_frames * conv_dim);

    for c in 0..conv_dim {
        let w_base = c * kernel_dim;
        let mut acc = 0.0f32;
        for k in 0..hist_frames {
            acc += conv_state[k * conv_dim + c] * conv_weight[w_base + k];
        }
        let x_cur = qkv_raw[c];
        acc += x_cur * conv_weight[w_base + hist_frames];
        out[c] = silu_f32(acc);
    }

    if hist_frames > 0 {
        for k in 0..(hist_frames - 1) {
            let dst_off = k * conv_dim;
            let src_off = (k + 1) * conv_dim;
            conv_state.copy_within(src_off..src_off + conv_dim, dst_off);
        }
        let last_off = (hist_frames - 1) * conv_dim;
        conv_state[last_off..last_off + conv_dim].copy_from_slice(&qkv_raw[..conv_dim]);
    }
}

/// Zero-allocation exact Qwen3.6 `2:1` Grouped-Value recurrent `Gated DeltaNet` step with
/// `A_log`/`dt_bias` decay, L2-normalized `(Q, K)` (`Q` scaled by `delta_head_dim^-0.5`),
/// `[V_heads, D, D]` state indexed `[dk * D + dv]`, and per-V-head `RMSNormGated`
/// (`raw_weight * rmsnorm(out_hv, rms_eps) * silu(z_hv)`).
///
/// Scratch buffers required: `q_norm.len() >= head_dim`, `k_norm.len() >= head_dim`,
/// `out_hv.len() >= head_dim`.
#[allow(clippy::too_many_arguments)]
fn gated_deltanet_step_impl(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    use_sigmoid_gate: bool,
    out: &mut [f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    out_hv: &mut [f32],
) {
    assert!(
        num_k_heads > 0 && num_v_heads > 0 && num_v_heads % num_k_heads == 0 && head_dim > 0,
        "invalid Qwen3.6 GatedDeltaNet head geometry"
    );
    let k_dim = num_k_heads * head_dim;
    let v_dim = num_v_heads * head_dim;
    let conv_dim = 2 * k_dim + v_dim;
    assert!(qkv.len() >= conv_dim);
    assert!(z.len() >= v_dim && out.len() >= v_dim);
    assert!(
        b_raw.len() >= num_v_heads
            && a_raw.len() >= num_v_heads
            && a_log.len() >= num_v_heads
            && dt_bias.len() >= num_v_heads
    );
    assert!(gated_norm.len() >= head_dim);
    assert!(state.len() >= num_v_heads * head_dim * head_dim);
    assert!(q_norm.len() >= head_dim && k_norm.len() >= head_dim && out_hv.len() >= head_dim);

    let q_all = &qkv[0..k_dim];
    let k_all = &qkv[k_dim..2 * k_dim];
    let v_all = &qkv[2 * k_dim..conv_dim];
    let v_per_k = num_v_heads / num_k_heads;
    let q_scale = (head_dim as f32).sqrt().recip();

    for hv in 0..num_v_heads {
        let hk = hv / v_per_k;
        let q_hk = &q_all[hk * head_dim..(hk + 1) * head_dim];
        let k_hk = &k_all[hk * head_dim..(hk + 1) * head_dim];
        let v_hv = &v_all[hv * head_dim..(hv + 1) * head_dim];
        let z_hv = &z[hv * head_dim..(hv + 1) * head_dim];

        let q_sq: f32 = q_hk.iter().map(|&x| x * x).sum();
        let k_sq: f32 = k_hk.iter().map(|&x| x * x).sum();
        let inv_q = q_scale / (q_sq + 1e-6).sqrt();
        let inv_k = 1.0 / (k_sq + 1e-6).sqrt();
        for d in 0..head_dim {
            q_norm[d] = q_hk[d] * inv_q;
            k_norm[d] = k_hk[d] * inv_k;
        }

        let beta = sigmoid_f32(b_raw[hv]);
        let sp_a = softplus_f32(a_raw[hv] + dt_bias[hv]);
        let g = -a_log[hv].exp() * sp_a;
        let decay = g.exp();

        let s_base = hv * head_dim * head_dim;
        let s_hv = &mut state[s_base..s_base + head_dim * head_dim];

        // 1. S_hv[dk, dv] *= decay
        for elem in s_hv.iter_mut() {
            *elem *= decay;
        }

        // 2-5. For each dv: kv_mem, delta, rank-1 state update, and output readout.
        for dv in 0..head_dim {
            let mut kv_mem = 0.0f32;
            for dk in 0..head_dim {
                kv_mem += s_hv[dk * head_dim + dv] * k_norm[dk];
            }
            let delta = (v_hv[dv] - kv_mem) * beta;
            let mut o_val = 0.0f32;
            for dk in 0..head_dim {
                let idx = dk * head_dim + dv;
                let s_new = s_hv[idx] + k_norm[dk] * delta;
                s_hv[idx] = s_new;
                o_val += s_new * q_norm[dk];
            }
            out_hv[dv] = o_val;
        }

        // Per-V-head RMSNormGated: out_hv * inv_rms * raw_gated_norm * gate(z_hv)
        // (`silu(z)` for Qwen3.6, `sigmoid(z)` for Qwen4).
        let sum_sq: f64 = out_hv[..head_dim]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let inv_rms = (1.0 / ((sum_sq / (head_dim as f64)) + f64::from(rms_eps)).sqrt()) as f32;
        let dst_hv = &mut out[hv * head_dim..(hv + 1) * head_dim];
        for d in 0..head_dim {
            let g = if use_sigmoid_gate {
                sigmoid_f32(z_hv[d])
            } else {
                silu_f32(z_hv[d])
            };
            dst_hv[d] = out_hv[d] * inv_rms * gated_norm[d] * g;
        }
    }
}

/// Zero-allocation `GatedDeltaNet` (`Qwen3.6` `silu(z)` output gate) step using caller scratch.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step_f32_with_scratch(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    out: &mut [f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    out_hv: &mut [f32],
) {
    gated_deltanet_step_impl(
        qkv,
        z,
        b_raw,
        a_raw,
        a_log,
        dt_bias,
        gated_norm,
        state,
        num_k_heads,
        num_v_heads,
        head_dim,
        rms_eps,
        false,
        out,
        q_norm,
        k_norm,
        out_hv,
    );
}

/// Zero-allocation `GatedDeltaNet` (`Qwen4` `sigmoid(z)` output gate) step using caller scratch.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step_sigmoid_f32_with_scratch(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    out: &mut [f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    out_hv: &mut [f32],
) {
    gated_deltanet_step_impl(
        qkv,
        z,
        b_raw,
        a_raw,
        a_log,
        dt_bias,
        gated_norm,
        state,
        num_k_heads,
        num_v_heads,
        head_dim,
        rms_eps,
        true,
        out,
        q_norm,
        k_norm,
        out_hv,
    );
}

/// Allocating wrapper around [`gated_deltanet_step_f32_with_scratch`].
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step_f32(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    out: &mut [f32],
) {
    let mut q_norm = vec![0.0f32; head_dim];
    let mut k_norm = vec![0.0f32; head_dim];
    let mut out_hv = vec![0.0f32; head_dim];
    gated_deltanet_step_f32_with_scratch(
        qkv,
        z,
        b_raw,
        a_raw,
        a_log,
        dt_bias,
        gated_norm,
        state,
        num_k_heads,
        num_v_heads,
        head_dim,
        rms_eps,
        out,
        &mut q_norm,
        &mut k_norm,
        &mut out_hv,
    );
}

/// Zero-allocation `FP32` single-token Grouped-Query Attention step against strided
/// `[seq_len, kv_stride]` `k_cache`/`v_cache` with optional sigmoid `q_gate` output gating
/// (`attn_out[d] *= sigmoid(q_gate[d])`) using caller-provided `scores` scratch (`>= seq_len`).
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_step_f32_with_scratch(
    q: &[f32],
    q_gate: Option<&[f32]>,
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    out: &mut [f32],
    scores: &mut [f32],
) {
    assert!(num_kv_heads > 0 && num_heads % num_kv_heads == 0);
    assert!(seq_len > 0);
    assert!(kv_stride >= num_kv_heads * head_dim);
    let attn_dim = num_heads * head_dim;
    assert!(q.len() >= attn_dim && out.len() >= attn_dim);
    if let Some(qg) = q_gate {
        assert!(qg.len() >= attn_dim);
    }
    assert!(k_cache.len() >= seq_len * kv_stride && v_cache.len() >= seq_len * kv_stride);
    assert!(scores.len() >= seq_len);

    let group_size = num_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let scores_slice = &mut scores[..seq_len];

    for h in 0..num_heads {
        let kv_h = h / group_size;
        let q_h = &q[h * head_dim..(h + 1) * head_dim];

        let mut max_score = f32::NEG_INFINITY;
        for (t, score_slot) in scores_slice.iter_mut().enumerate() {
            let k_off = t * kv_stride + kv_h * head_dim;
            let k_t = &k_cache[k_off..k_off + head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_t[d];
            }
            let s = dot * scale;
            *score_slot = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut denom = 0.0f32;
        for s in scores_slice.iter_mut() {
            let e = (*s - max_score).exp();
            *s = e;
            denom += e;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        out_h.fill(0.0);
        for (t, &w) in scores_slice.iter().enumerate() {
            let prob = w * inv_denom;
            let v_off = t * kv_stride + kv_h * head_dim;
            let v_t = &v_cache[v_off..v_off + head_dim];
            for d in 0..head_dim {
                out_h[d] += prob * v_t[d];
            }
        }
        if let Some(qg) = q_gate {
            let g_h = &qg[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                out_h[d] *= sigmoid_f32(g_h[d]);
            }
        }
    }
}

/// Pure `FP32` single-token Grouped-Query Attention step against `[seq_len, num_kv_heads, head_dim]`
/// `k_cache` and `v_cache` with optional sigmoid `q_gate` output gating.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_step_f32(
    q: &[f32],
    q_gate: Option<&[f32]>,
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let kv_stride = num_kv_heads * head_dim;
    let mut scores = vec![0.0f32; seq_len];
    gqa_attention_step_f32_with_scratch(
        q,
        q_gate,
        k_cache,
        v_cache,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_stride,
        out,
        &mut scores,
    );
}

/// Element-wise SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    assert_eq!(up.len(), n, "swiglu_f32: up length mismatch");
    assert_eq!(out.len(), n, "swiglu_f32: out length mismatch");
    for i in 0..n {
        out[i] = silu_f32(gate[i]) * up[i];
    }
}

/// Zero-allocation Qwen3.6 MoE router selection: full-expert `f32` softmax over all
/// `router_logits`, select `top_k` (deterministic smaller-`expert_id` tie-break), and
/// renormalize selected probabilities to sum to `1.0` (falling back to shifted top-`k`
/// softmax if the selected probability sum underflows to `0.0`).
///
/// Shared identically by both `forward_reference_token_f32` and `daehand` (`0` drift).
pub fn moe_top_k_weights_into_f32(
    router_logits: &[f32],
    top_k: usize,
    out: &mut Vec<(usize, f32)>,
) {
    out.clear();
    let k = top_k.min(router_logits.len());
    if k == 0 {
        return;
    }

    let mut max_all = f32::NEG_INFINITY;
    for (i, &raw) in router_logits.iter().enumerate() {
        let v = if raw.is_finite() {
            raw
        } else {
            f32::NEG_INFINITY
        };
        if v > max_all {
            max_all = v;
        }
        out.push((i, v));
    }

    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(k);

    if !max_all.is_finite() {
        let uniform = 1.0 / (k as f32);
        for (_, w) in out.iter_mut() {
            *w = uniform;
        }
        return;
    }

    let mut full_sum = 0.0f32;
    for &raw in router_logits {
        if raw.is_finite() {
            full_sum += (raw - max_all).exp();
        }
    }

    if full_sum > 0.0 && full_sum.is_finite() {
        let inv_full = 1.0 / full_sum;
        let mut sel_sum = 0.0f32;
        for &(_, logit) in out.iter() {
            let p = if logit.is_finite() {
                (logit - max_all).exp() * inv_full
            } else {
                0.0
            };
            sel_sum += p;
        }
        if sel_sum > 0.0 && sel_sum.is_finite() {
            let inv_sel = 1.0 / sel_sum;
            for (_, slot) in out.iter_mut() {
                let p = if slot.is_finite() {
                    (*slot - max_all).exp() * inv_full
                } else {
                    0.0
                };
                *slot = p * inv_sel;
            }
            return;
        }
    }

    // Shifted top-k softmax fallback when full-expert probability sum underflows to 0.0.
    let max_k = out[0].1;
    let mut denom = 0.0f32;
    for (_, val) in out.iter_mut() {
        let e = if val.is_finite() && max_k.is_finite() {
            (*val - max_k).exp()
        } else {
            0.0
        };
        *val = e;
        denom += e;
    }
    let inv = if denom > 0.0 && denom.is_finite() {
        1.0 / denom
    } else {
        1.0 / (k as f32)
    };
    for (_, w) in out.iter_mut() {
        *w *= inv;
    }
}

/// Select top-`k` MoE experts via full-expert `f32` softmax + renormalization
/// (delegates to [`moe_top_k_weights_into_f32`]).
#[must_use]
pub fn moe_top_k_weights_f32(router_logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let mut out = Vec::with_capacity(router_logits.len());
    moe_top_k_weights_into_f32(router_logits, top_k, &mut out);
    out
}

/// Row-major dense matrix-vector product `out[r] = sum_c w[r * cols + c] * x[c]`.
pub fn matvec_f32(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    assert!(w.len() >= rows * cols, "matvec_f32: w too small");
    assert!(x.len() >= cols, "matvec_f32: x too small");
    assert!(out.len() >= rows, "matvec_f32: out too small");
    for (r, out_slot) in out.iter_mut().enumerate().take(rows) {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += f64::from(row[c]) * f64::from(x[c]);
        }
        *out_slot = acc as f32;
    }
}

/// Cosine similarity between two `f32` vectors (`f64` accumulation; returns `0.0` if zero norm).
#[must_use]
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let av = f64::from(a[i]);
        let bv = f64::from(b[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Deterministic token selection (`argmax` with smallest-index tie-break; divides by positive
/// `temperature` when `temperature > 1e-5`).
#[must_use]
pub fn sample_token_f32(logits: &[f32], temperature: f32) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let inv_t = if temperature.is_finite() && temperature > 1e-5 {
        1.0 / temperature
    } else {
        1.0
    };
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        let v = if raw.is_finite() {
            raw * inv_t
        } else {
            f32::NEG_INFINITY
        };
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

/// Seeded deterministic nucleus (`top_p`) + `temperature` sampler using pure `splitmix64_step`.
/// When `temperature <= 1e-5` or non-finite, delegates to [`sample_token_f32`] (`temperature = 0.0`).
#[must_use]
pub fn sample_token_top_p_f32(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if !temperature.is_finite() || temperature <= 1e-5 {
        return sample_token_f32(logits, 0.0);
    }
    let eff_top_p = if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        1.0f64
    } else {
        f64::from(top_p)
    };

    let mut max_logit = f32::NEG_INFINITY;
    for &raw in logits {
        if raw.is_finite() && raw > max_logit {
            max_logit = raw;
        }
    }
    if !max_logit.is_finite() {
        return 0;
    }

    let inv_t = 1.0f64 / f64::from(temperature);
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for (idx, &raw) in logits.iter().enumerate() {
        let w = if raw.is_finite() {
            let scaled = (f64::from(raw) - f64::from(max_logit)) * inv_t;
            let e = scaled.exp();
            if e.is_finite() && e > 0.0 {
                e
            } else {
                0.0
            }
        } else {
            0.0
        };
        if w > 0.0 {
            probs.push((idx as u32, w));
            sum += w;
        }
    }
    if !sum.is_finite() || sum <= 0.0 || probs.is_empty() {
        return sample_token_f32(logits, 0.0);
    }

    let inv_sum = 1.0 / sum;
    for (_, p) in &mut probs {
        *p *= inv_sum;
    }
    probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut nucleus_len = 0usize;
    let mut nucleus_sum = 0.0f64;
    for &(_, p) in &probs {
        nucleus_len += 1;
        nucleus_sum += p;
        if nucleus_sum >= eff_top_p {
            break;
        }
    }
    let nucleus = &probs[..nucleus_len.max(1)];

    let mixed = crate::qwen4_policy::splitmix64_step(*rng_state);
    *rng_state = mixed;
    let u = ((mixed >> 11) as f64) / ((1u64 << 53) as f64);
    let target = u * nucleus_sum;
    let mut acc = 0.0f64;
    for &(tok_id, p) in nucleus {
        acc += p;
        if acc >= target {
            return tok_id;
        }
    }
    nucleus[nucleus.len() - 1].0
}

/// Pure `FP32` SwiGLU expert FFN weights (`gate: [I, H]`, `up: [I, H]`, `down: [H, I]`).
#[derive(Debug, Clone)]
pub struct ReferenceExpertWeights {
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// Per-layer attention weights for Qwen3.6 `GatedDeltaNet` or decoupled `GQA`.
#[derive(Debug, Clone)]
pub enum ReferenceAttentionWeights {
    GatedDeltaNet {
        /// `[delta_conv_dim, H]`
        in_proj_qkv: Vec<f32>,
        /// `[delta_conv_dim, conv_kernel_dim]`
        conv1d_weight: Vec<f32>,
        /// `[delta_value_dim, H]`
        in_proj_z: Vec<f32>,
        /// `[delta_num_v_heads, H]`
        in_proj_b: Vec<f32>,
        /// `[delta_num_v_heads, H]`
        in_proj_a: Vec<f32>,
        /// `[delta_num_v_heads]`
        a_log: Vec<f32>,
        /// `[delta_num_v_heads]`
        dt_bias: Vec<f32>,
        /// `[delta_head_dim]` (raw weight for `RMSNormGated`, NOT `1 + w`)
        gated_norm: Vec<f32>,
        /// `[H, delta_value_dim]`
        out_proj: Vec<f32>,
    },
    Gqa {
        /// `[gqa_attn_dim, H]`
        q_proj: Vec<f32>,
        /// `[gqa_attn_dim, H]`
        q_gate_proj: Vec<f32>,
        /// `[gqa_kv_dim, H]`
        k_proj: Vec<f32>,
        /// `[gqa_kv_dim, H]`
        v_proj: Vec<f32>,
        /// `[head_dim]` (effective `1 + w` folded weight)
        q_norm: Vec<f32>,
        /// `[head_dim]` (effective `1 + w` folded weight)
        k_norm: Vec<f32>,
        /// `[H, gqa_attn_dim]`
        o_proj: Vec<f32>,
    },
}

/// One layer of a pure `FP32` Qwen3.6 `3:1 Gated DeltaNet + 1:3 GQA + SwiGLU MoE` reference model.
#[derive(Debug, Clone)]
pub struct ReferenceLayerWeights4L {
    pub attn_norm: Vec<f32>,
    pub attn: ReferenceAttentionWeights,
    pub post_attn_norm: Vec<f32>,
    pub moe_router_gate: Vec<f32>,
    pub shared_expert: Option<ReferenceExpertWeights>,
    /// Optional `[1, H]` scalar sigmoid gate for `shared_expert`.
    pub shared_expert_scalar_gate: Option<Vec<f32>>,
    pub experts: Vec<ReferenceExpertWeights>,
}

/// Decoupled Qwen3.6 topology configuration for [`ReferenceModelWeights4L`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceModelConfig {
    pub vocab_size: usize,
    pub num_layers: usize,
    pub deltanet_stride: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub delta_num_k_heads: usize,
    pub delta_num_v_heads: usize,
    pub delta_head_dim: usize,
    pub conv_kernel_dim: usize,
    pub experts_per_layer: usize,
    pub active_top_k: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl ReferenceModelConfig {
    #[must_use]
    pub const fn is_deltanet_layer(&self, layer_idx: usize) -> bool {
        if self.deltanet_stride <= 1 {
            return false;
        }
        (layer_idx % self.deltanet_stride) != (self.deltanet_stride - 1)
    }

    #[must_use]
    pub const fn gqa_attn_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    #[must_use]
    pub const fn gqa_kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    #[must_use]
    pub const fn delta_key_dim(&self) -> usize {
        self.delta_num_k_heads * self.delta_head_dim
    }

    #[must_use]
    pub const fn delta_value_dim(&self) -> usize {
        self.delta_num_v_heads * self.delta_head_dim
    }

    #[must_use]
    pub const fn delta_conv_dim(&self) -> usize {
        2 * self.delta_key_dim() + self.delta_value_dim()
    }
}

/// Complete pure `FP32` reference weights for multi-layer Qwen3.6 verification.
#[derive(Debug, Clone)]
pub struct ReferenceModelWeights4L {
    pub config: ReferenceModelConfig,
    pub token_embed: Vec<f32>,
    pub layers: Vec<ReferenceLayerWeights4L>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
}

/// Mutable recurrent `DeltaNet` `Conv1D` + state buffers and `GQA` KV caches for
/// [`forward_reference_token_f32`].
#[derive(Debug, Clone)]
pub struct ReferenceModelState4L {
    pub position: usize,
    pub deltanet_conv_states: Vec<Vec<f32>>,
    pub deltanet_states: Vec<Vec<f32>>,
    pub k_caches: Vec<Vec<f32>>,
    pub v_caches: Vec<Vec<f32>>,
}

impl ReferenceModelState4L {
    #[must_use]
    pub fn new(config: &ReferenceModelConfig) -> Self {
        let mut deltanet_conv_states = Vec::with_capacity(config.num_layers);
        let mut deltanet_states = Vec::with_capacity(config.num_layers);
        let mut k_caches = Vec::with_capacity(config.num_layers);
        let mut v_caches = Vec::with_capacity(config.num_layers);
        let conv_hist = config.conv_kernel_dim.saturating_sub(1) * config.delta_conv_dim();
        let rec_len = config.delta_num_v_heads * config.delta_head_dim * config.delta_head_dim;
        for l in 0..config.num_layers {
            if config.is_deltanet_layer(l) {
                deltanet_conv_states.push(vec![0.0f32; conv_hist]);
                deltanet_states.push(vec![0.0f32; rec_len]);
                k_caches.push(Vec::new());
                v_caches.push(Vec::new());
            } else {
                deltanet_conv_states.push(Vec::new());
                deltanet_states.push(Vec::new());
                k_caches.push(Vec::new());
                v_caches.push(Vec::new());
            }
        }
        Self {
            position: 0,
            deltanet_conv_states,
            deltanet_states,
            k_caches,
            v_caches,
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn fill_matrix(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_signed_f32(scale));
        }
        out
    }

    fn fill_around(&mut self, len: usize, center: f32, half_span: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(center + self.next_signed_f32(half_span));
        }
        out
    }
}

impl ReferenceModelWeights4L {
    /// Deterministically synthesize a well-conditioned decoupled Qwen3.6 `FP32` reference model.
    #[must_use]
    pub fn new_synthetic(config: ReferenceModelConfig, seed: u64) -> Self {
        assert!(config.head_dim >= 4 && config.head_dim % 4 == 0);
        assert!(
            config.rotary_dim >= 2
                && config.rotary_dim <= config.head_dim
                && config.rotary_dim % 2 == 0
        );
        assert!(config.num_heads % config.num_kv_heads == 0);
        assert!(config.delta_num_v_heads % config.delta_num_k_heads == 0);
        assert!(config.delta_head_dim >= 4 && config.delta_head_dim % 4 == 0);
        assert!(config.conv_kernel_dim >= 1 && config.conv_kernel_dim <= 16);

        let mut rng = SplitMix64(seed);
        let h = config.hidden_dim;
        let i_dim = config.intermediate_dim;
        let gqa_attn_dim = config.gqa_attn_dim();
        let gqa_kv_dim = config.gqa_kv_dim();
        let delta_v_dim = config.delta_value_dim();
        let delta_conv_dim = config.delta_conv_dim();
        let delta_v_heads = config.delta_num_v_heads;
        let k_conv = config.conv_kernel_dim;

        let w_scale = 1.0 / (h as f32).sqrt();
        let down_scale = 1.0 / (i_dim as f32).sqrt();
        let gqa_o_scale = 1.0 / (gqa_attn_dim as f32).sqrt();
        let delta_o_scale = 1.0 / (delta_v_dim as f32).sqrt();
        let conv_scale = 1.0 / (k_conv as f32).sqrt();

        let token_embed = rng.fill_matrix(config.vocab_size * h, 0.5);
        let mut layers = Vec::with_capacity(config.num_layers);

        for l in 0..config.num_layers {
            let attn_norm = rng.fill_around(h, 1.0, 0.15);
            let post_attn_norm = rng.fill_around(h, 1.0, 0.15);
            let attn = if config.is_deltanet_layer(l) {
                ReferenceAttentionWeights::GatedDeltaNet {
                    in_proj_qkv: rng.fill_matrix(delta_conv_dim * h, w_scale),
                    conv1d_weight: rng.fill_matrix(delta_conv_dim * k_conv, conv_scale),
                    in_proj_z: rng.fill_matrix(delta_v_dim * h, w_scale),
                    in_proj_b: rng.fill_matrix(delta_v_heads * h, w_scale),
                    in_proj_a: rng.fill_matrix(delta_v_heads * h, w_scale),
                    a_log: rng.fill_around(delta_v_heads, -0.5, 0.4),
                    dt_bias: rng.fill_around(delta_v_heads, -0.2, 0.3),
                    gated_norm: rng.fill_around(config.delta_head_dim, 0.9, 0.2),
                    out_proj: rng.fill_matrix(h * delta_v_dim, delta_o_scale),
                }
            } else {
                ReferenceAttentionWeights::Gqa {
                    q_proj: rng.fill_matrix(gqa_attn_dim * h, w_scale),
                    q_gate_proj: rng.fill_matrix(gqa_attn_dim * h, w_scale),
                    k_proj: rng.fill_matrix(gqa_kv_dim * h, w_scale),
                    v_proj: rng.fill_matrix(gqa_kv_dim * h, w_scale),
                    q_norm: rng.fill_around(config.head_dim, 1.0, 0.15),
                    k_norm: rng.fill_around(config.head_dim, 1.0, 0.15),
                    o_proj: rng.fill_matrix(h * gqa_attn_dim, gqa_o_scale),
                }
            };

            let moe_router_gate = rng.fill_matrix(config.experts_per_layer * h, w_scale);
            let shared_expert = Some(ReferenceExpertWeights {
                gate_proj: rng.fill_matrix(i_dim * h, w_scale),
                up_proj: rng.fill_matrix(i_dim * h, w_scale),
                down_proj: rng.fill_matrix(h * i_dim, down_scale),
            });
            let shared_expert_scalar_gate = Some(rng.fill_matrix(h, w_scale));
            let mut experts = Vec::with_capacity(config.experts_per_layer);
            for _ in 0..config.experts_per_layer {
                experts.push(ReferenceExpertWeights {
                    gate_proj: rng.fill_matrix(i_dim * h, w_scale),
                    up_proj: rng.fill_matrix(i_dim * h, w_scale),
                    down_proj: rng.fill_matrix(h * i_dim, down_scale),
                });
            }

            layers.push(ReferenceLayerWeights4L {
                attn_norm,
                attn,
                post_attn_norm,
                moe_router_gate,
                shared_expert,
                shared_expert_scalar_gate,
                experts,
            });
        }

        let final_norm = rng.fill_around(h, 1.0, 0.15);
        let lm_head = rng.fill_matrix(config.vocab_size * h, w_scale);

        Self {
            config,
            token_embed,
            layers,
            final_norm,
            lm_head,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_expert_ffn_f32(
    expert: &ReferenceExpertWeights,
    x: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    act_buf: &mut [f32],
    out_buf: &mut [f32],
) {
    matvec_f32(&expert.gate_proj, x, intermediate_dim, hidden_dim, gate_buf);
    matvec_f32(&expert.up_proj, x, intermediate_dim, hidden_dim, up_buf);
    swiglu_f32(gate_buf, up_buf, act_buf);
    matvec_f32(
        &expert.down_proj,
        act_buf,
        hidden_dim,
        intermediate_dim,
        out_buf,
    );
}

/// Execute one pure `FP32` autoregressive Qwen3.6 forward step from an explicit input hidden
/// vector (`[hidden_dim]`, e.g., token embedding OR ViT visual embedding) and 3D `M-RoPE`
/// coordinate `pos_thw = [pos_t, pos_h, pos_w]`, returning `[vocab_size]` output logits.
#[must_use]
pub fn forward_reference_hidden_f32(
    model: &ReferenceModelWeights4L,
    state: &mut ReferenceModelState4L,
    input_hidden: &[f32],
    pos_thw: [u32; 3],
) -> Vec<f32> {
    let cfg = &model.config;
    let h_dim = cfg.hidden_dim;
    assert_eq!(
        input_hidden.len(),
        h_dim,
        "forward_reference_hidden_f32: input_hidden length mismatch"
    );
    let i_dim = cfg.intermediate_dim;
    let gqa_attn_dim = cfg.gqa_attn_dim();
    let gqa_kv_dim = cfg.gqa_kv_dim();
    let delta_v_dim = cfg.delta_value_dim();
    let delta_conv_dim = cfg.delta_conv_dim();
    let delta_v_heads = cfg.delta_num_v_heads;

    let mut hidden = input_hidden.to_vec();
    let mut norm_h = vec![0.0f32; h_dim];
    let mut gqa_q_buf = vec![0.0f32; gqa_attn_dim];
    let mut gqa_q_gate_buf = vec![0.0f32; gqa_attn_dim];
    let mut gqa_k_buf = vec![0.0f32; gqa_kv_dim];
    let mut gqa_v_buf = vec![0.0f32; gqa_kv_dim];
    let mut gqa_attn_inner = vec![0.0f32; gqa_attn_dim];

    let mut delta_qkv_raw = vec![0.0f32; delta_conv_dim];
    let mut delta_conv_out = vec![0.0f32; delta_conv_dim];
    let mut delta_z_buf = vec![0.0f32; delta_v_dim];
    let mut delta_b_buf = vec![0.0f32; delta_v_heads];
    let mut delta_a_buf = vec![0.0f32; delta_v_heads];
    let mut delta_inner = vec![0.0f32; delta_v_dim];

    let mut attn_out = vec![0.0f32; h_dim];
    let mut router_logits = vec![0.0f32; cfg.experts_per_layer];
    let mut selected_scratch = Vec::with_capacity(cfg.experts_per_layer);
    let mut gate_buf = vec![0.0f32; i_dim];
    let mut up_buf = vec![0.0f32; i_dim];
    let mut act_buf = vec![0.0f32; i_dim];
    let mut exp_out = vec![0.0f32; h_dim];
    let mut moe_out = vec![0.0f32; h_dim];

    for (l, layer) in model.layers.iter().enumerate() {
        rmsnorm_f32(&hidden, &layer.attn_norm, cfg.rms_eps, &mut norm_h);

        match &layer.attn {
            ReferenceAttentionWeights::GatedDeltaNet {
                in_proj_qkv,
                conv1d_weight,
                in_proj_z,
                in_proj_b,
                in_proj_a,
                a_log,
                dt_bias,
                gated_norm,
                out_proj,
            } => {
                matvec_f32(in_proj_qkv, &norm_h, delta_conv_dim, h_dim, &mut delta_qkv_raw);
                deltanet_conv1d_silu_step_f32(
                    &delta_qkv_raw,
                    conv1d_weight,
                    &mut state.deltanet_conv_states[l],
                    delta_conv_dim,
                    cfg.conv_kernel_dim,
                    &mut delta_conv_out,
                );
                matvec_f32(in_proj_z, &norm_h, delta_v_dim, h_dim, &mut delta_z_buf);
                matvec_f32(in_proj_b, &norm_h, delta_v_heads, h_dim, &mut delta_b_buf);
                matvec_f32(in_proj_a, &norm_h, delta_v_heads, h_dim, &mut delta_a_buf);
                gated_deltanet_step_f32(
                    &delta_conv_out,
                    &delta_z_buf,
                    &delta_b_buf,
                    &delta_a_buf,
                    a_log,
                    dt_bias,
                    gated_norm,
                    &mut state.deltanet_states[l],
                    cfg.delta_num_k_heads,
                    cfg.delta_num_v_heads,
                    cfg.delta_head_dim,
                    cfg.rms_eps,
                    &mut delta_inner,
                );
                matvec_f32(out_proj, &delta_inner, h_dim, delta_v_dim, &mut attn_out);
            }
            ReferenceAttentionWeights::Gqa {
                q_proj,
                q_gate_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
            } => {
                matvec_f32(q_proj, &norm_h, gqa_attn_dim, h_dim, &mut gqa_q_buf);
                matvec_f32(q_gate_proj, &norm_h, gqa_attn_dim, h_dim, &mut gqa_q_gate_buf);
                matvec_f32(k_proj, &norm_h, gqa_kv_dim, h_dim, &mut gqa_k_buf);
                matvec_f32(v_proj, &norm_h, gqa_kv_dim, h_dim, &mut gqa_v_buf);

                rmsnorm_multihead_inplace_f32(
                    &mut gqa_q_buf,
                    q_norm,
                    cfg.num_heads,
                    cfg.head_dim,
                    cfg.rms_eps,
                );
                rmsnorm_multihead_inplace_f32(
                    &mut gqa_k_buf,
                    k_norm,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rms_eps,
                );

                partial_mrope_inplace_f32(
                    &mut gqa_q_buf,
                    cfg.num_heads,
                    cfg.head_dim,
                    cfg.rotary_dim,
                    pos_thw,
                    cfg.rope_theta,
                );
                partial_mrope_inplace_f32(
                    &mut gqa_k_buf,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rotary_dim,
                    pos_thw,
                    cfg.rope_theta,
                );

                state.k_caches[l].extend_from_slice(&gqa_k_buf);
                state.v_caches[l].extend_from_slice(&gqa_v_buf);
                gqa_attention_step_f32(
                    &gqa_q_buf,
                    Some(&gqa_q_gate_buf),
                    &state.k_caches[l],
                    &state.v_caches[l],
                    state.position + 1,
                    cfg.num_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    &mut gqa_attn_inner,
                );
                matvec_f32(o_proj, &gqa_attn_inner, h_dim, gqa_attn_dim, &mut attn_out);
            }
        }

        for i in 0..h_dim {
            hidden[i] += attn_out[i];
        }

        rmsnorm_f32(&hidden, &layer.post_attn_norm, cfg.rms_eps, &mut norm_h);
        moe_out.fill(0.0);

        if let Some(shared) = &layer.shared_expert {
            eval_expert_ffn_f32(
                shared,
                &norm_h,
                h_dim,
                i_dim,
                &mut gate_buf,
                &mut up_buf,
                &mut act_buf,
                &mut exp_out,
            );
            let shared_scale = if let Some(g_vec) = &layer.shared_expert_scalar_gate {
                let mut dot = 0.0f64;
                for i in 0..h_dim {
                    dot += f64::from(g_vec[i]) * f64::from(norm_h[i]);
                }
                sigmoid_f32(dot as f32)
            } else {
                1.0
            };
            for i in 0..h_dim {
                moe_out[i] += shared_scale * exp_out[i];
            }
        }

        matvec_f32(
            &layer.moe_router_gate,
            &norm_h,
            cfg.experts_per_layer,
            h_dim,
            &mut router_logits,
        );
        moe_top_k_weights_into_f32(&router_logits, cfg.active_top_k, &mut selected_scratch);
        for &(expert_id, weight) in &selected_scratch {
            eval_expert_ffn_f32(
                &layer.experts[expert_id],
                &norm_h,
                h_dim,
                i_dim,
                &mut gate_buf,
                &mut up_buf,
                &mut act_buf,
                &mut exp_out,
            );
            for i in 0..h_dim {
                moe_out[i] += weight * exp_out[i];
            }
        }

        for i in 0..h_dim {
            hidden[i] += moe_out[i];
        }
    }

    state.position += 1;
    rmsnorm_f32(&hidden, &model.final_norm, cfg.rms_eps, &mut norm_h);
    let mut logits = vec![0.0f32; cfg.vocab_size];
    matvec_f32(&model.lm_head, &norm_h, cfg.vocab_size, h_dim, &mut logits);
    logits
}

/// Execute one pure `FP32` autoregressive Qwen3.6 forward token step across all layers of
/// [`ReferenceModelWeights4L`] and return `[vocab_size]` output logits (`100%` bit-identical
/// to 1D RoPE since `pos_thw = [pos, pos, pos]`).
#[must_use]
pub fn forward_reference_token_f32(
    model: &ReferenceModelWeights4L,
    state: &mut ReferenceModelState4L,
    token_id: u32,
) -> Vec<f32> {
    let h_dim = model.config.hidden_dim;
    let tok = (token_id as usize).min(model.config.vocab_size.saturating_sub(1));
    let pos = state.position as u32;
    let embed = &model.token_embed[tok * h_dim..(tok + 1) * h_dim];
    forward_reference_hidden_f32(model, state, embed, [pos, pos, pos])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::vq165_gemv_scalar_f32;

    #[test]
    fn test_quantize_i8_and_vq165_509bin_fitter_accuracy() {
        let rows = 32;
        let cols = 256;
        let mut rng = SplitMix64(0xDEAD_BEEF_1234_5678);
        let w = rng.fill_matrix(rows * cols, 0.25);
        let x = rng.fill_matrix(cols, 1.0);

        let mut ref_out = vec![0.0f32; rows];
        matvec_f32(&w, &x, rows, cols, &mut ref_out);

        // I8 symmetric row-scale parity
        let (q_w, w_scales) = quantize_matrix_symmetric_i8(&w, rows, cols);
        let mut act_i8 = vec![0i8; cols];
        let act_scale = quantize_row_symmetric_i8(&x, &mut act_i8);
        let mut i8_out = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0i32;
            for c in 0..cols {
                acc += i32::from(q_w[r * cols + c]) * i32::from(act_i8[c]);
            }
            i8_out[r] = (acc as f32) * w_scales[r] * act_scale;
        }
        let cos_i8 = cosine_similarity_f32(&ref_out, &i8_out);
        assert!(cos_i8 >= 0.999, "I8 cosine_sim too low: {cos_i8}");

        // VQ-1.65b 64-entry 509-bin histogram codebook parity
        let (codebook, vq_scales, packed) = fit_vq165_matrix_64(&w, rows, cols, 4);
        assert!(codebook.contains(&0));
        assert_eq!(packed.len(), rows * vq165_packed_row_bytes(cols));
        let mut vq_out = vec![0.0f32; rows];
        vq165_gemv_scalar_f32(
            &packed,
            &codebook,
            &vq_scales,
            act_scale,
            &act_i8,
            rows,
            cols,
            &mut vq_out,
        );
        let cos_vq = cosine_similarity_f32(&ref_out, &vq_out);
        assert!(cos_vq >= 0.995, "VQ165 cosine_sim too low: {cos_vq}");
    }

    #[test]
    fn test_reference_primitives_partial_rope_and_full_softmax_moe() {
        // RMSNorm unit check
        let mut out = [0.0f32; 4];
        rmsnorm_f32(&[3.0, 4.0, 0.0, 0.0], &[1.0; 4], 0.0, &mut out);
        assert!((out[0] - 1.2).abs() < 1e-6);
        assert!((out[1] - 1.6).abs() < 1e-6);

        // Partial RoPE: rotates 0..4, leaves 4..8 untouched!
        let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.5, -6.5, 7.25, -8.75];
        let norm_rot_before: f32 = v[0..4].iter().map(|x| x * x).sum();
        partial_rope_inplace_f32(&mut v, 1, 8, 4, 7, 10_000_000.0);
        let norm_rot_after: f32 = v[0..4].iter().map(|x| x * x).sum();
        assert!((norm_rot_before - norm_rot_after).abs() < 1e-5);
        assert_eq!(&v[4..8], &[5.5, -6.5, 7.25, -8.75]);

        // MoE full-expert softmax top-k deterministic smaller-expert_id tie-break + sum = 1
        let top2 = moe_top_k_weights_f32(&[1.0, 2.0, 2.0, 2.0], 2);
        assert_eq!(top2[0].0, 1);
        assert_eq!(top2[1].0, 2);
        assert!((top2[0].1 - 0.5).abs() < 1e-6);
        assert!((top2[1].1 - 0.5).abs() < 1e-6);

        // Sample argmax tie-break
        assert_eq!(sample_token_f32(&[0.5, 1.5, 1.5, -1.0], 0.0), 1);
    }

    #[test]
    fn test_reference_4l_decoupled_qwen36_forward_and_quant_cosine() {
        let cfg = ReferenceModelConfig {
            vocab_size: 32,
            num_layers: 4,
            deltanet_stride: 4,
            hidden_dim: 256,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,   // decoupled: 4 * 128 = 512 != hidden_dim = 256
            rotary_dim: 32,  // partial_rotary_factor = 0.25
            delta_num_k_heads: 4,
            delta_num_v_heads: 8, // 2:1 grouped-value DeltaNet
            delta_head_dim: 64,
            conv_kernel_dim: 4,
            experts_per_layer: 4,
            active_top_k: 2,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
        };
        let model = ReferenceModelWeights4L::new_synthetic(cfg, 2026_12_14);
        let mut state_fp32 = ReferenceModelState4L::new(&cfg);

        for tok in [1u32, 5, 12] {
            let logits = forward_reference_token_f32(&model, &mut state_fp32, tok);
            assert_eq!(logits.len(), cfg.vocab_size);
            assert!(logits.iter().all(|v| v.is_finite()));
            let next = sample_token_f32(&logits, 0.0);
            assert!((next as usize) < cfg.vocab_size);
        }
        assert_eq!(state_fp32.position, 3);
        assert_eq!(
            state_fp32.k_caches[3].len(),
            3 * cfg.num_kv_heads * cfg.head_dim
        );

        let exp = &model.layers[0].experts[0];
        let (g_cb, g_sc, g_pk) = fit_vq165_matrix_64(&exp.gate_proj, 256, 256, 4);
        let (u_cb, u_sc, u_pk) = fit_vq165_matrix_64(&exp.up_proj, 256, 256, 4);
        let (d_cb, d_sc, d_pk) = fit_vq165_matrix_64(&exp.down_proj, 256, 256, 4);

        let x = &model.token_embed[0..256];
        let (mut g_fp, mut u_fp, mut a_fp, mut out_fp) = (
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
        );
        eval_expert_ffn_f32(
            exp,
            x,
            256,
            256,
            &mut g_fp,
            &mut u_fp,
            &mut a_fp,
            &mut out_fp,
        );

        let mut x_i8 = vec![0i8; 256];
        let x_sc = quantize_row_symmetric_i8(x, &mut x_i8);
        let (mut g_vq, mut u_vq, mut a_vq, mut out_vq) = (
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
        );
        vq165_gemv_scalar_f32(&g_pk, &g_cb, &g_sc, x_sc, &x_i8, 256, 256, &mut g_vq);
        vq165_gemv_scalar_f32(&u_pk, &u_cb, &u_sc, x_sc, &x_i8, 256, 256, &mut u_vq);
        swiglu_f32(&g_vq, &u_vq, &mut a_vq);
        let mut a_i8 = vec![0i8; 256];
        let a_sc = quantize_row_symmetric_i8(&a_vq, &mut a_i8);
        vq165_gemv_scalar_f32(&d_pk, &d_cb, &d_sc, a_sc, &a_i8, 256, 256, &mut out_vq);

        let cos = cosine_similarity_f32(&out_fp, &out_vq);
        assert!(cos >= 0.990, "cold expert VQFF cosine_sim {cos} < 0.990");
    }

    #[test]
    fn test_sample_token_top_p_deterministic_and_greedy_fallback() {
        let logits = [0.1f32, 3.0, 2.9, -5.0, f32::NAN];
        let mut s1 = 42u64;
        assert_eq!(sample_token_top_p_f32(&logits, 0.0, 0.9, &mut s1), 1);
        assert_eq!(sample_token_top_p_f32(&logits, f32::NAN, 0.9, &mut s1), 1);
        assert_eq!(s1, 42); // greedy path leaves RNG untouched

        // Seeded reproducibility & top_p truncation excludes low-prob index 3 and NaN index 4
        let mut rng_a = 12345u64;
        let mut rng_b = 12345u64;
        let mut draws_a = Vec::new();
        let mut draws_b = Vec::new();
        for _ in 0..32 {
            let ta = sample_token_top_p_f32(&logits, 0.8, 0.85, &mut rng_a);
            let tb = sample_token_top_p_f32(&logits, 0.8, 0.85, &mut rng_b);
            assert_eq!(ta, tb);
            assert!(ta == 1 || ta == 2, "unexpected tail token {ta}");
            draws_a.push(ta);
            draws_b.push(tb);
        }
        assert_eq!(draws_a, draws_b);
        assert_ne!(rng_a, 12345u64);
    }
}
