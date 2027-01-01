// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Biphasic Low-Bit (`2~4bit`) KV compression (`group_size = 32`), Split-KV online-softmax LSE
//! reference + merge, and Clause 21 PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs)
//! kernels (`0` `unsafe`).

use crate::composable_kernels::sigmoid_f32;
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec};

/// Group size for 2/3/4-bit asymmetric per-group `(scale, zero_min)` KV quantization.
pub const BIPHASIC_GROUP_SIZE: usize = 32;

/// Built-in module ID for [`GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_PTX`].
pub const BUILTIN_GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_MODULE_ID: &str =
    "__builtin_gqa_attn_split_kv_lowbit_lse_f32";
/// Entry symbol inside [`GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_PTX`].
pub const GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_ENTRY_SYMBOL: &str =
    "daehan_gqa_attn_split_kv_lowbit_lse_f32";

/// Built-in module ID for [`SPLIT_KV_LSE_MERGE_F32_PTX`].
pub const BUILTIN_SPLIT_KV_LSE_MERGE_F32_MODULE_ID: &str = "__builtin_split_kv_lse_merge_f32";
/// Entry symbol inside [`SPLIT_KV_LSE_MERGE_F32_PTX`].
pub const SPLIT_KV_LSE_MERGE_F32_ENTRY_SYMBOL: &str = "daehan_split_kv_lse_merge_f32";

/// Packed code byte length per head for `head_dim` at `bits in {2, 3, 4}` (`0` otherwise).
#[inline]
#[must_use]
pub const fn lowbit_row_code_bytes(head_dim: usize, bits: u8) -> usize {
    if head_dim == 0 || head_dim % BIPHASIC_GROUP_SIZE != 0 {
        return 0;
    }
    match bits {
        2 => head_dim / 4,
        3 => (head_dim * 3) / 8,
        4 => head_dim / 2,
        _ => 0,
    }
}

/// Group parameter count (`(scale, zero_min)` pairs = `2 * (head_dim / 32)` `f32`s) per head.
#[inline]
#[must_use]
pub const fn lowbit_row_param_f32_count(head_dim: usize) -> usize {
    (head_dim / BIPHASIC_GROUP_SIZE) * 2
}

/// Group parameter byte length (`(head_dim / 32) * 8` bytes) per head.
#[inline]
#[must_use]
pub const fn lowbit_row_param_bytes(head_dim: usize) -> usize {
    (head_dim / BIPHASIC_GROUP_SIZE) * 8
}

/// Pack `src` (`len > 0 && len % 32 == 0`) into asymmetric `bits in {2, 3, 4}` codes and
/// per-group `(f32 scale, f32 zero_min)` pairs (`params_out` has `2 * (len / 32)` elements).
pub fn pack_lowbit_group32_f32(
    src: &[f32],
    bits: u8,
    codes_out: &mut [u8],
    params_out: &mut [f32],
) -> Result<(), CortexError> {
    let d = src.len();
    let need_codes = lowbit_row_code_bytes(d, bits);
    let need_params = lowbit_row_param_f32_count(d);
    if need_codes == 0 || codes_out.len() < need_codes || params_out.len() < need_params {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let q_max = ((1u32 << bits) - 1) as f32;
    let num_groups = d / BIPHASIC_GROUP_SIZE;

    for g in 0..num_groups {
        let g_src = &src[g * BIPHASIC_GROUP_SIZE..(g + 1) * BIPHASIC_GROUP_SIZE];
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &raw in g_src {
            let v = if raw.is_finite() { raw } else { 0.0 };
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if !min_v.is_finite() || !max_v.is_finite() {
            min_v = 0.0;
            max_v = 0.0;
        }
        let span = f64::from(max_v) - f64::from(min_v);
        let scale = if span > 0.0 && span.is_finite() {
            (span / f64::from(q_max)) as f32
        } else {
            0.0
        };
        let inv_scale = if scale > 0.0 && scale.is_finite() {
            1.0f64 / f64::from(scale)
        } else {
            0.0
        };
        params_out[g * 2] = scale;
        params_out[g * 2 + 1] = min_v;

        let mut q = [0u32; BIPHASIC_GROUP_SIZE];
        for i in 0..BIPHASIC_GROUP_SIZE {
            let v = if g_src[i].is_finite() { g_src[i] } else { 0.0 };
            q[i] = if inv_scale > 0.0 {
                ((f64::from(v) - f64::from(min_v)) * inv_scale)
                    .round_ties_even()
                    .clamp(0.0, f64::from(q_max)) as u32
            } else {
                0
            };
        }

        match bits {
            2 => {
                let dst = &mut codes_out[g * 8..(g + 1) * 8];
                for c in 0..8 {
                    let b = c * 4;
                    dst[c] = (q[b] | (q[b + 1] << 2) | (q[b + 2] << 4) | (q[b + 3] << 6)) as u8;
                }
            }
            3 => {
                let dst = &mut codes_out[g * 12..(g + 1) * 12];
                for c in 0..4 {
                    let b = c * 8;
                    let w = q[b]
                        | (q[b + 1] << 3)
                        | (q[b + 2] << 6)
                        | (q[b + 3] << 9)
                        | (q[b + 4] << 12)
                        | (q[b + 5] << 15)
                        | (q[b + 6] << 18)
                        | (q[b + 7] << 21);
                    dst[c * 3] = (w & 0xFF) as u8;
                    dst[c * 3 + 1] = ((w >> 8) & 0xFF) as u8;
                    dst[c * 3 + 2] = ((w >> 16) & 0xFF) as u8;
                }
            }
            4 => {
                let dst = &mut codes_out[g * 16..(g + 1) * 16];
                for c in 0..16 {
                    let b = c * 2;
                    dst[c] = (q[b] | (q[b + 1] << 4)) as u8;
                }
            }
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        }
    }
    Ok(())
}

/// Unpack `codes` + `(scale, zero_min)` `params` (`bits in {2, 3, 4}`) back into `out`.
pub fn unpack_lowbit_group32_f32(
    codes: &[u8],
    params: &[f32],
    bits: u8,
    out: &mut [f32],
) -> Result<(), CortexError> {
    let d = out.len();
    let need_codes = lowbit_row_code_bytes(d, bits);
    let need_params = lowbit_row_param_f32_count(d);
    if need_codes == 0 || codes.len() < need_codes || params.len() < need_params {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let num_groups = d / BIPHASIC_GROUP_SIZE;

    for g in 0..num_groups {
        let sc = params[g * 2];
        let zero = params[g * 2 + 1];
        let scale = if sc.is_finite() && sc >= 0.0 { sc } else { 0.0 };
        let z = if zero.is_finite() { zero } else { 0.0 };
        let dst = &mut out[g * BIPHASIC_GROUP_SIZE..(g + 1) * BIPHASIC_GROUP_SIZE];

        let mut dst_i = |idx: usize, q: u8| {
            let val = f64::from(q) * f64::from(scale) + f64::from(z);
            dst[idx] = val.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32;
        };

        match bits {
            2 => {
                let src = &codes[g * 8..(g + 1) * 8];
                for i in 0..BIPHASIC_GROUP_SIZE {
                    dst_i(i, (src[i >> 2] >> ((i & 3) * 2)) & 0x03);
                }
            }
            3 => {
                let src = &codes[g * 12..(g + 1) * 12];
                for c in 0..4 {
                    let w = u32::from(src[c * 3])
                        | (u32::from(src[c * 3 + 1]) << 8)
                        | (u32::from(src[c * 3 + 2]) << 16);
                    for lane in 0..8 {
                        dst_i(c * 8 + lane, ((w >> (lane * 3)) & 0x07) as u8);
                    }
                }
            }
            4 => {
                let src = &codes[g * 16..(g + 1) * 16];
                for i in 0..BIPHASIC_GROUP_SIZE {
                    dst_i(i, (src[i >> 1] >> ((i & 1) * 4)) & 0x0F);
                }
            }
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        }
    }
    Ok(())
}

#[inline]
fn decode_lowbit_elem(codes: &[u8], params: &[f32], d_idx: usize, kv_bits: u8) -> f32 {
    if kv_bits == 8 {
        let sc = params[0];
        return if sc.is_finite() && sc >= 0.0 { f32::from(codes[d_idx] as i8) * sc } else { 0.0 };
    }
    let g = d_idx >> 5;
    let q = match kv_bits {
        2 => (codes[d_idx >> 2] >> ((d_idx & 3) * 2)) & 0x03,
        3 => {
            let c_off = (d_idx >> 3) * 3;
            let w = u32::from(codes[c_off])
                | (u32::from(codes[c_off + 1]) << 8)
                | (u32::from(codes[c_off + 2]) << 16);
            ((w >> ((d_idx & 7) * 3)) & 0x07) as u8
        }
        4 => (codes[d_idx >> 1] >> ((d_idx & 1) * 4)) & 0x0F,
        _ => return 0.0,
    };
    let sc = params[g * 2];
    let zero = params[g * 2 + 1];
    let scale = if sc.is_finite() && sc >= 0.0 { sc } else { 0.0 };
    let z = if zero.is_finite() { zero } else { 0.0 };
    let val = f64::from(q) * f64::from(scale) + f64::from(z);
    val.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
}

/// Pure-Rust reference online-softmax Split-KV GQA attention over `num_tokens` of
/// `kv_bits in {2, 3, 4}` (group-32 packed) or `kv_bits == 8` (planar `i8 + f32 scale`),
/// emitting normalized `out_f32[num_heads * head_dim]`, `m_out[num_heads]`, and `l_out[num_heads]`.
pub fn attend_split_kv_lowbit_lse_reference_f32(
    q_f32: &[f32],
    k_codes: &[u8],
    k_params: &[f32],
    v_codes: &[u8],
    v_params: &[f32],
    out_f32: &mut [f32],
    m_out: &mut [f32],
    l_out: &mut [f32],
    num_tokens: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_bits: u8,
) -> Result<(), CortexError> {
    if num_heads == 0
        || num_kv_heads == 0
        || num_heads % num_kv_heads != 0
        || head_dim == 0
        || head_dim > 512
        || head_dim % BIPHASIC_GROUP_SIZE != 0
        || !matches!(kv_bits, 2 | 3 | 4 | 8)
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let q_total = num_heads * head_dim;
    if q_f32.len() < q_total
        || out_f32.len() < q_total
        || m_out.len() < num_heads
        || l_out.len() < num_heads
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    if num_tokens == 0 {
        out_f32[..q_total].fill(0.0);
        m_out[..num_heads].fill(f32::NEG_INFINITY);
        l_out[..num_heads].fill(0.0);
        return Ok(());
    }
    let row_code_bytes = if kv_bits == 8 {
        head_dim
    } else {
        lowbit_row_code_bytes(head_dim, kv_bits)
    };
    let row_param_elems = if kv_bits == 8 {
        1
    } else {
        lowbit_row_param_f32_count(head_dim)
    };
    let total_kv_rows = num_tokens * num_kv_heads;
    if k_codes.len() < total_kv_rows * row_code_bytes
        || v_codes.len() < total_kv_rows * row_code_bytes
        || k_params.len() < total_kv_rows * row_param_elems
        || v_params.len() < total_kv_rows * row_param_elems
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }

    let group = num_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let mut acc = [0.0f32; 512];

    for h in 0..num_heads {
        let kh = h / group;
        let q_h = &q_f32[h * head_dim..(h + 1) * head_dim];
        acc[..head_dim].fill(0.0);
        let mut m_cur = f32::NEG_INFINITY;
        let mut l_cur = 0.0f32;

        for t in 0..num_tokens {
            let th = t * num_kv_heads + kh;
            let kc = &k_codes[th * row_code_bytes..(th + 1) * row_code_bytes];
            let kp = &k_params[th * row_param_elems..(th + 1) * row_param_elems];
            let vc = &v_codes[th * row_code_bytes..(th + 1) * row_code_bytes];
            let vp = &v_params[th * row_param_elems..(th + 1) * row_param_elems];

            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[d] * decode_lowbit_elem(kc, kp, d, kv_bits);
            }
            let s = dot * inv_sqrt_d;
            let m_new = if s > m_cur { s } else { m_cur };
            let alpha = if t == 0 { 0.0 } else { (m_cur - m_new).exp() };
            let beta = (s - m_new).exp();
            l_cur = alpha * l_cur + beta;
            m_cur = m_new;
            for d in 0..head_dim {
                let v_val = decode_lowbit_elem(vc, vp, d, kv_bits);
                acc[d] = alpha * acc[d] + beta * v_val;
            }
        }

        let out_h = &mut out_f32[h * head_dim..(h + 1) * head_dim];
        if l_cur > 0.0 && l_cur.is_finite() && m_cur.is_finite() {
            let inv_l = 1.0 / l_cur;
            for d in 0..head_dim {
                out_h[d] = acc[d] * inv_l;
            }
            m_out[h] = m_cur;
            l_out[h] = l_cur;
        } else {
            out_h.fill(0.0);
            m_out[h] = f32::NEG_INFINITY;
            l_out[h] = 0.0;
        }
    }
    Ok(())
}

/// Merge `(o_cold, m_cold, l_cold)` and `(o_hot, m_hot, l_hot)` via exact online-softmax LSE
/// weights, with empty-partition fail-safe guards and optional `sigmoid(q_gate)` output gate.
pub fn merge_split_kv_lse_f32(
    o_cold: &[f32],
    m_cold: &[f32],
    l_cold: &[f32],
    o_hot: &[f32],
    m_hot: &[f32],
    l_hot: &[f32],
    q_gate: Option<&[f32]>,
    out: &mut [f32],
    num_heads: usize,
    head_dim: usize,
) -> Result<(), CortexError> {
    let total = num_heads
        .checked_mul(head_dim)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    if num_heads == 0
        || head_dim == 0
        || o_cold.len() < total
        || o_hot.len() < total
        || out.len() < total
        || m_cold.len() < num_heads
        || l_cold.len() < num_heads
        || m_hot.len() < num_heads
        || l_hot.len() < num_heads
        || q_gate.is_some_and(|g| g.len() < total)
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }

    for h in 0..num_heads {
        let mc = m_cold[h];
        let lc = l_cold[h];
        let mh = m_hot[h];
        let lh = l_hot[h];
        let cold_ok = lc.is_finite() && lc > 0.0 && mc.is_finite();
        let hot_ok = lh.is_finite() && lh > 0.0 && mh.is_finite();

        let off = h * head_dim;
        if !cold_ok && !hot_ok {
            out[off..off + head_dim].fill(0.0);
        } else if !cold_ok {
            for d in 0..head_dim {
                let mut val = o_hot[off + d];
                if let Some(qg) = q_gate {
                    let g = qg[off + d];
                    val = if g.is_nan() { 0.0 } else { val * sigmoid_f32(g) };
                }
                out[off + d] = val;
            }
        } else if !hot_ok {
            for d in 0..head_dim {
                let mut val = o_cold[off + d];
                if let Some(qg) = q_gate {
                    let g = qg[off + d];
                    val = if g.is_nan() { 0.0 } else { val * sigmoid_f32(g) };
                }
                out[off + d] = val;
            }
        } else {
            let m_new = mc.max(mh);
            let wc = (mc - m_new).exp() * lc;
            let wh = (mh - m_new).exp() * lh;
            let denom = wc + wh;
            let (wc_eff, wh_eff) = if denom > 0.0 && denom.is_finite() {
                let inv = 1.0 / denom;
                (wc * inv, wh * inv)
            } else {
                (0.0, 0.0)
            };
            for d in 0..head_dim {
                let mut val = wc_eff * o_cold[off + d] + wh_eff * o_hot[off + d];
                if let Some(qg) = q_gate {
                    let g = qg[off + d];
                    val = if g.is_nan() { 0.0 } else { val * sigmoid_f32(g) };
                }
                out[off + d] = val;
            }
        }
    }
    Ok(())
}

/// Launch `daehan_gqa_attn_split_kv_lowbit_lse_f32` (`1` warp per query head).
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_attn_split_kv_lowbit_lse_f32(
    cortex: &mut dyn HotCortexPort,
    q_buf: DeviceBufferId,
    q_offset: usize,
    k_codes_buf: DeviceBufferId,
    k_codes_offset: usize,
    k_params_buf: DeviceBufferId,
    k_params_offset: usize,
    v_codes_buf: DeviceBufferId,
    v_codes_offset: usize,
    v_params_buf: DeviceBufferId,
    v_params_offset: usize,
    out_buf: DeviceBufferId,
    out_offset: usize,
    m_out_buf: DeviceBufferId,
    m_out_offset: usize,
    l_out_buf: DeviceBufferId,
    l_out_offset: usize,
    num_tokens: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_bits: u8,
    target_layer: usize,
) -> Result<(), CortexError> {
    if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0
        || head_dim == 0 || head_dim > 512 || head_dim % BIPHASIC_GROUP_SIZE != 0
        || !matches!(kv_bits, 2 | 3 | 4 | 8)
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| CortexError::InvalidKernelLaunchConfig);
    let (num_tokens_u32, num_heads_u32, num_kv_heads_u32, head_dim_u32) =
        (to_u32(num_tokens)?, to_u32(num_heads)?, to_u32(num_kv_heads)?, to_u32(head_dim)?);
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_MODULE_ID,
        num_heads_u32,
        32,
        target_layer,
    );
    let args = [
        KernelArg::DeviceBuffer { buffer_id: q_buf, byte_offset: q_offset },
        KernelArg::DeviceBuffer { buffer_id: k_codes_buf, byte_offset: k_codes_offset },
        KernelArg::DeviceBuffer { buffer_id: k_params_buf, byte_offset: k_params_offset },
        KernelArg::DeviceBuffer { buffer_id: v_codes_buf, byte_offset: v_codes_offset },
        KernelArg::DeviceBuffer { buffer_id: v_params_buf, byte_offset: v_params_offset },
        KernelArg::DeviceBuffer { buffer_id: out_buf, byte_offset: out_offset },
        KernelArg::DeviceBuffer { buffer_id: m_out_buf, byte_offset: m_out_offset },
        KernelArg::DeviceBuffer { buffer_id: l_out_buf, byte_offset: l_out_offset },
        KernelArg::U32(num_tokens_u32),
        KernelArg::U32(num_heads_u32),
        KernelArg::U32(num_kv_heads_u32),
        KernelArg::U32(head_dim_u32),
        KernelArg::U32(u32::from(kv_bits)),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Launch `daehan_split_kv_lse_merge_f32` (`1` warp per query head).
#[allow(clippy::too_many_arguments)]
pub fn launch_split_kv_lse_merge_f32(
    cortex: &mut dyn HotCortexPort,
    o_cold_buf: DeviceBufferId,
    o_cold_offset: usize,
    m_cold_buf: DeviceBufferId,
    m_cold_offset: usize,
    l_cold_buf: DeviceBufferId,
    l_cold_offset: usize,
    o_hot_buf: DeviceBufferId,
    o_hot_offset: usize,
    m_hot_buf: DeviceBufferId,
    m_hot_offset: usize,
    l_hot_buf: DeviceBufferId,
    l_hot_offset: usize,
    q_gate_buf: DeviceBufferId,
    q_gate_offset: usize,
    out_buf: DeviceBufferId,
    out_offset: usize,
    num_heads: usize,
    head_dim: usize,
    use_q_gate: bool,
    target_layer: usize,
) -> Result<(), CortexError> {
    if num_heads == 0 || head_dim == 0 || head_dim > 0xFFFF {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let num_heads_u32 =
        u32::try_from(num_heads).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let head_dim_u32 =
        u32::try_from(head_dim).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_SPLIT_KV_LSE_MERGE_F32_MODULE_ID,
        num_heads_u32,
        32,
        target_layer,
    );
    let dim_and_flags = (head_dim_u32 & 0xFFFF) | (if use_q_gate { 1u32 << 16 } else { 0u32 });
    let args = [
        KernelArg::DeviceBuffer { buffer_id: o_cold_buf, byte_offset: o_cold_offset },
        KernelArg::DeviceBuffer { buffer_id: m_cold_buf, byte_offset: m_cold_offset },
        KernelArg::DeviceBuffer { buffer_id: l_cold_buf, byte_offset: l_cold_offset },
        KernelArg::DeviceBuffer { buffer_id: o_hot_buf, byte_offset: o_hot_offset },
        KernelArg::DeviceBuffer { buffer_id: m_hot_buf, byte_offset: m_hot_offset },
        KernelArg::DeviceBuffer { buffer_id: l_hot_buf, byte_offset: l_hot_offset },
        KernelArg::DeviceBuffer { buffer_id: q_gate_buf, byte_offset: q_gate_offset },
        KernelArg::DeviceBuffer { buffer_id: out_buf, byte_offset: out_offset },
        KernelArg::U32(num_heads_u32),
        KernelArg::U32(dim_and_flags),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) Split-KV online-softmax
/// LSE attention kernel supporting `kv_bits in {2, 3, 4}` (group-32 `(scale, zero_min)`) and `8` (`i8`).
pub const GQA_ATTN_SPLIT_KV_LOWBIT_LSE_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_gqa_attn_split_kv_lowbit_lse_f32(\n\
    .param .u64 param_q_f32,\n    .param .u64 param_k_codes,\n    .param .u64 param_k_params,\n\
    .param .u64 param_v_codes,\n    .param .u64 param_v_params,\n    .param .u64 param_out_f32,\n\
    .param .u64 param_m_out_f32,\n    .param .u64 param_l_out_f32,\n\
    .param .u32 param_num_tokens,\n    .param .u32 param_num_heads,\n\
    .param .u32 param_num_kv_heads,\n    .param .u32 param_head_dim,\n    .param .u32 param_kv_bits\n)\n{\n\
    .shared .align 16 .f32 s_q[512];\n    .shared .align 16 .f32 s_acc[512];\n\
    .reg .pred %p<9>;\n    .reg .b32 %r<26>;\n    .reg .b64 %rd<22>;\n    .reg .f32 %f<18>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_num_tokens];\n    ld.param.u32 %r3, [param_num_heads];\n\
    ld.param.u32 %r4, [param_num_kv_heads];\n    ld.param.u32 %r5, [param_head_dim];\n\
    ld.param.u32 %r6, [param_kv_bits];\n\
    setp.ge.u32 %p0, %r0, %r3; @%p0 bra L_done;\n    setp.ge.u32 %p0, %r1, 32; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0; @%p0 bra L_done;\n    setp.eq.u32 %p0, %r5, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r5, 512; @%p0 bra L_done;\n    and.b32 %r7, %r5, 31; setp.ne.u32 %p0, %r7, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r6, 2; setp.eq.u32 %p1, %r6, 3; or.pred %p0, %p0, %p1;\n\
    setp.eq.u32 %p1, %r6, 4; or.pred %p0, %p0, %p1; setp.eq.u32 %p1, %r6, 8; or.pred %p0, %p0, %p1; @!%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_q_f32];\n    ld.param.u64 %rd1, [param_k_codes];\n    ld.param.u64 %rd2, [param_k_params];\n\
    ld.param.u64 %rd3, [param_v_codes];\n    ld.param.u64 %rd4, [param_v_params];\n    ld.param.u64 %rd5, [param_out_f32];\n\
    ld.param.u64 %rd6, [param_m_out_f32];\n    ld.param.u64 %rd7, [param_l_out_f32];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4; cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6; cvta.to.global.u64 %rd7, %rd7;\n\
    mul.wide.u32 %rd8, %r0, %r5; shl.b64 %rd8, %rd8, 2;\n\
    add.u64 %rd0, %rd0, %rd8; add.u64 %rd5, %rd5, %rd8;\n\
    mul.wide.u32 %rd9, %r0, 4; add.u64 %rd6, %rd6, %rd9; add.u64 %rd7, %rd7, %rd9;\n\
    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_nonempty;\n\
    mov.f32 %f0, 0f00000000; mov.u32 %r7, %r1;\n\
L_zout:\n    setp.ge.u32 %p0, %r7, %r5; @%p0 bra L_zml;\n\
    mul.wide.u32 %rd10, %r7, 4; add.u64 %rd11, %rd5, %rd10; st.global.f32 [%rd11], %f0;\n\
    add.u32 %r7, %r7, 32; bra L_zout;\n\
L_zml:\n    setp.eq.u32 %p0, %r1, 0; @!%p0 bra L_done;\n\
    mov.f32 %f1, 0fFF800000; st.global.f32 [%rd6], %f1; st.global.f32 [%rd7], %f0; bra L_done;\n\
L_nonempty:\n    div.u32 %r8, %r3, %r4; div.u32 %r9, %r0, %r8;\n\
    mov.u64 %rd10, s_q; mov.u64 %rd11, s_acc; mov.f32 %f0, 0f00000000; mov.u32 %r7, %r1;\n\
L_lq:\n    setp.ge.u32 %p0, %r7, %r5; @%p0 bra L_qs;\n\
    mul.wide.u32 %rd12, %r7, 4; add.u64 %rd13, %rd0, %rd12; ld.global.f32 %f1, [%rd13];\n\
    add.u64 %rd14, %rd10, %rd12; st.shared.f32 [%rd14], %f1; add.u64 %rd15, %rd11, %rd12; st.shared.f32 [%rd15], %f0;\n\
    add.u32 %r7, %r7, 32; bra L_lq;\n\
L_qs:\n    bar.warp.sync 0xffffffff;\n\
    setp.eq.u32 %p2, %r6, 2; setp.eq.u32 %p3, %r6, 3; setp.eq.u32 %p4, %r6, 4; setp.eq.u32 %p5, %r6, 8;\n\
    shr.u32 %r10, %r5, 2; mov.u32 %r11, %r10;\n\
    @!%p3 bra L_c3;\n    mul.lo.u32 %r11, %r5, 3; shr.u32 %r11, %r11, 3;\n\
L_c3:\n    @!%p4 bra L_c4;\n    shr.u32 %r11, %r5, 1;\n\
L_c4:\n    @!%p5 bra L_c8;\n    mov.u32 %r11, %r5;\n\
L_c8:\n    shr.u32 %r12, %r5, 5; shl.b32 %r12, %r12, 1;\n\
    @!%p5 bra L_p0;\n    mov.u32 %r12, 1;\n\
L_p0:\n    cvt.rn.f32.u32 %f2, %r5; sqrt.rn.f32 %f2, %f2; mov.f32 %f3, 0f3F800000; div.rn.f32 %f4, %f3, %f2;\n\
    mov.f32 %f5, 0fFF800000; mov.f32 %f6, 0f00000000; mov.u32 %r13, 0;\n\
L_tok:\n    setp.ge.u32 %p0, %r13, %r2; @%p0 bra L_norm;\n\
    mad.lo.u32 %r14, %r13, %r4, %r9;\n\
    mul.wide.u32 %rd12, %r14, %r11; mul.wide.u32 %rd13, %r14, %r12; shl.b64 %rd13, %rd13, 2;\n\
    add.u64 %rd14, %rd1, %rd12; add.u64 %rd15, %rd2, %rd13;\n\
    add.u64 %rd16, %rd3, %rd12; add.u64 %rd17, %rd4, %rd13;\n\
    mov.f32 %f7, 0f00000000; mov.u32 %r7, %r1;\n\
L_kd:\n    setp.ge.u32 %p0, %r7, %r5; @%p0 bra L_kred;\n\
    @%p5 bra L_k8;\n\
    shr.u32 %r15, %r7, 5; shl.b32 %r15, %r15, 3; cvt.u64.u32 %rd18, %r15; add.u64 %rd18, %rd15, %rd18;\n\
    ld.global.f32 %f8, [%rd18]; ld.global.f32 %f9, [%rd18+4];\n\
    testp.finite.f32 %p6, %f8; setp.ge.f32 %p7, %f8, %f0; and.pred %p6, %p6, %p7; selp.f32 %f8, %f8, %f0, %p6;\n\
    testp.finite.f32 %p6, %f9; selp.f32 %f9, %f9, %f0, %p6;\n\
    @%p2 bra L_k2;\n    @%p3 bra L_k3;\n\
    shr.u32 %r16, %r7, 1; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd14, %rd19; ld.global.u8 %r17, [%rd19];\n\
    and.b32 %r18, %r7, 1; shl.b32 %r18, %r18, 2; shr.u32 %r17, %r17, %r18; and.b32 %r17, %r17, 15; bra L_kdq;\n\
L_k2:\n    shr.u32 %r16, %r7, 2; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd14, %rd19; ld.global.u8 %r17, [%rd19];\n\
    and.b32 %r18, %r7, 3; shl.b32 %r18, %r18, 1; shr.u32 %r17, %r17, %r18; and.b32 %r17, %r17, 3; bra L_kdq;\n\
L_k3:\n    shr.u32 %r16, %r7, 3; mul.lo.u32 %r16, %r16, 3; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd14, %rd19;\n\
    ld.global.u8 %r17, [%rd19]; ld.global.u8 %r18, [%rd19+1]; ld.global.u8 %r19, [%rd19+2];\n\
    shl.b32 %r18, %r18, 8; shl.b32 %r19, %r19, 16; or.b32 %r17, %r17, %r18; or.b32 %r17, %r17, %r19;\n\
    and.b32 %r18, %r7, 7; mul.lo.u32 %r18, %r18, 3; shr.u32 %r17, %r17, %r18; and.b32 %r17, %r17, 7;\n\
L_kdq:\n    cvt.rn.f32.u32 %f10, %r17; fma.rn.f32 %f10, %f10, %f8, %f9; bra L_kacc;\n\
L_k8:\n    ld.global.f32 %f8, [%rd15]; testp.finite.f32 %p6, %f8; setp.ge.f32 %p7, %f8, %f0; and.pred %p6, %p6, %p7;\n\
    cvt.u64.u32 %rd19, %r7; add.u64 %rd19, %rd14, %rd19; ld.global.s8 %r17, [%rd19];\n\
    cvt.rn.f32.s32 %f10, %r17; mul.rn.f32 %f10, %f10, %f8; selp.f32 %f10, %f10, %f0, %p6;\n\
L_kacc:\n    mul.wide.u32 %rd20, %r7, 4; add.u64 %rd20, %rd10, %rd20; ld.shared.f32 %f11, [%rd20];\n\
    fma.rn.f32 %f7, %f11, %f10, %f7; add.u32 %r7, %r7, 32; bra L_kd;\n\
L_kred:\n    mov.u32 %r20, 16;\n\
L_kw:\n    setp.eq.u32 %p0, %r20, 0; @%p0 bra L_lse;\n\
    mov.b32 %r21, %f7;\n\
    shfl.sync.bfly.b32 %r22, %r21, %r20, 31, 0xffffffff;\n\
    mov.b32 %f11, %r22;\n\
    add.rn.f32 %f7, %f7, %f11; shr.u32 %r20, %r20, 1; bra L_kw;\n\
L_lse:\n    mul.rn.f32 %f7, %f7, %f4; testp.finite.f32 %p7, %f7; @!%p7 bra L_lse_nf;\n\
    max.f32 %f12, %f5, %f7;\n\
    mov.f32 %f13, 0f3FB8AA3B; mov.f32 %f14, 0fC2FC0000;\n\
    setp.eq.u32 %p6, %r13, 0; @%p6 bra L_a0;\n\
    sub.rn.f32 %f15, %f5, %f12; mul.rn.f32 %f15, %f15, %f13; max.f32 %f15, %f15, %f14; ex2.approx.f32 %f15, %f15; bra L_b0;\n\
L_a0:\n    mov.f32 %f15, 0f00000000;\n\
L_b0:\n    sub.rn.f32 %f16, %f7, %f12; mul.rn.f32 %f16, %f16, %f13; max.f32 %f16, %f16, %f14; ex2.approx.f32 %f16, %f16;\n\
    fma.rn.f32 %f6, %f15, %f6, %f16; mov.f32 %f5, %f12; mov.u32 %r7, %r1; bra L_vd;\n\
L_lse_nf:\n    mov.f32 %f12, 0fFF800000; setp.eq.f32 %p7, %f7, %f12;\n\
    setp.ne.u32 %p8, %r13, 0; and.pred %p7, %p7, %p8; testp.finite.f32 %p8, %f5; and.pred %p7, %p7, %p8;\n\
    @%p7 bra L_tnext; mov.f32 %f6, 0f7FC00000; bra L_tnext;\n\
L_vd:\n    setp.ge.u32 %p0, %r7, %r5; @%p0 bra L_tnext;\n\
    @%p5 bra L_v8;\n\
    shr.u32 %r15, %r7, 5; shl.b32 %r15, %r15, 3; cvt.u64.u32 %rd18, %r15; add.u64 %rd18, %rd17, %rd18;\n\
    ld.global.f32 %f8, [%rd18]; ld.global.f32 %f9, [%rd18+4];\n\
    testp.finite.f32 %p6, %f8; setp.ge.f32 %p7, %f8, %f0; and.pred %p6, %p6, %p7; selp.f32 %f8, %f8, %f0, %p6;\n\
    testp.finite.f32 %p6, %f9; selp.f32 %f9, %f9, %f0, %p6;\n\
    @%p2 bra L_v2;\n    @%p3 bra L_v3;\n\
    shr.u32 %r16, %r7, 1; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd16, %rd19; ld.global.u8 %r17, [%rd19];\n\
    and.b32 %r18, %r7, 1; shl.b32 %r18, %r18, 2; shr.u32 %r17, %r17, %r18; and.b32 %r17, %r17, 15; bra L_vdq;\n\
L_v2:\n    shr.u32 %r16, %r7, 2; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd16, %rd19; ld.global.u8 %r17, [%rd19];\n\
    and.b32 %r18, %r7, 3; shl.b32 %r18, %r18, 1; shr.u32 %r17, %r17, %r18; and.b32 %r17, %r17, 3; bra L_vdq;\n\
L_v3:\n    shr.u32 %r16, %r7, 3; mul.lo.u32 %r16, %r16, 3; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd16, %rd19;\n\
    ld.global.u8 %r17, [%rd19]; ld.global.u8 %r18, [%rd19+1]; ld.global.u8 %r19, [%rd19+2];\n\
    shl.b32 %r18, %r18, 8; shl.b32 %r19, %r19, 16; or.b32 %r17, %r17, %r18; or.b32 %r17, %r17, %r19;\n\
    and.b32 %r18, %r7, 7; mul.lo.u32 %r18, %r18, 3; shr.u32 %r17, %r17, %r18; and.b32 %r17, %r17, 7;\n\
L_vdq:\n    cvt.rn.f32.u32 %f10, %r17; fma.rn.f32 %f10, %f10, %f8, %f9; bra L_vacc;\n\
L_v8:\n    ld.global.f32 %f8, [%rd17]; testp.finite.f32 %p6, %f8; setp.ge.f32 %p7, %f8, %f0; and.pred %p6, %p6, %p7;\n\
    cvt.u64.u32 %rd19, %r7; add.u64 %rd19, %rd16, %rd19; ld.global.s8 %r17, [%rd19];\n\
    cvt.rn.f32.s32 %f10, %r17; mul.rn.f32 %f10, %f10, %f8; selp.f32 %f10, %f10, %f0, %p6;\n\
L_vacc:\n    mul.wide.u32 %rd20, %r7, 4; add.u64 %rd20, %rd11, %rd20; ld.shared.f32 %f11, [%rd20];\n\
    mul.rn.f32 %f11, %f11, %f15; fma.rn.f32 %f11, %f16, %f10, %f11; st.shared.f32 [%rd20], %f11;\n\
    add.u32 %r7, %r7, 32; bra L_vd;\n\
L_tnext:\n    add.u32 %r13, %r13, 1; bra L_tok;\n\
L_norm:\n    bar.warp.sync 0xffffffff;\n\
    testp.finite.f32 %p7, %f6; testp.finite.f32 %p8, %f5; and.pred %p7, %p7, %p8;\n\
    setp.gt.f32 %p6, %f6, %f0; and.pred %p6, %p6, %p7;\n\
    div.rn.f32 %f17, %f3, %f6; selp.f32 %f17, %f17, %f0, %p6;\n\
    mov.f32 %f12, 0fFF800000; selp.f32 %f5, %f5, %f12, %p6; selp.f32 %f6, %f6, %f0, %p6;\n\
    mov.u32 %r7, %r1;\n\
L_store:\n    setp.ge.u32 %p0, %r7, %r5; @%p0 bra L_sml;\n\
    mul.wide.u32 %rd20, %r7, 4; add.u64 %rd21, %rd11, %rd20; ld.shared.f32 %f11, [%rd21];\n\
    mul.rn.f32 %f11, %f11, %f17; selp.f32 %f11, %f11, %f0, %p6; add.u64 %rd21, %rd5, %rd20; st.global.f32 [%rd21], %f11;\n\
    add.u32 %r7, %r7, 32; bra L_store;\n\
L_sml:\n    setp.eq.u32 %p0, %r1, 0; @!%p0 bra L_done;\n\
    st.global.f32 [%rd6], %f5; st.global.f32 [%rd7], %f6;\n\
L_done:\n    ret;\n}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) Split-KV LSE merger
/// with empty-partition guards and optional `sigmoid(q_gate)` output gate.
pub const SPLIT_KV_LSE_MERGE_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_split_kv_lse_merge_f32(\n\
    .param .u64 param_o_cold,\n    .param .u64 param_m_cold,\n    .param .u64 param_l_cold,\n\
    .param .u64 param_o_hot,\n    .param .u64 param_m_hot,\n    .param .u64 param_l_hot,\n\
    .param .u64 param_q_gate,\n    .param .u64 param_out,\n\
    .param .u32 param_num_heads,\n    .param .u32 param_head_dim_and_flags\n)\n{\n\
    .reg .pred %p<7>;\n    .reg .b32 %r<12>;\n    .reg .b64 %rd<18>;\n    .reg .f32 %f<18>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_num_heads];\n    ld.param.u32 %r3, [param_head_dim_and_flags];\n\
    shr.u32 %r4, %r3, 16; and.b32 %r4, %r4, 1; and.b32 %r3, %r3, 65535;\n\
    setp.ge.u32 %p0, %r0, %r2; @%p0 bra L_done;\n    setp.ge.u32 %p0, %r1, 32; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_o_cold];\n    ld.param.u64 %rd1, [param_m_cold];\n    ld.param.u64 %rd2, [param_l_cold];\n\
    ld.param.u64 %rd3, [param_o_hot];\n    ld.param.u64 %rd4, [param_m_hot];\n    ld.param.u64 %rd5, [param_l_hot];\n\
    ld.param.u64 %rd6, [param_q_gate];\n    ld.param.u64 %rd7, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4; cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6; cvta.to.global.u64 %rd7, %rd7;\n\
    mul.wide.u32 %rd8, %r0, 4;\n\
    add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f0, [%rd9];\n\
    add.u64 %rd9, %rd2, %rd8; ld.global.f32 %f1, [%rd9];\n\
    add.u64 %rd9, %rd4, %rd8; ld.global.f32 %f2, [%rd9];\n\
    add.u64 %rd9, %rd5, %rd8; ld.global.f32 %f3, [%rd9];\n\
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f3F800000;\n\
    testp.finite.f32 %p0, %f0; testp.finite.f32 %p1, %f1; and.pred %p0, %p0, %p1;\n\
    setp.gt.f32 %p1, %f1, %f4; and.pred %p0, %p0, %p1;\n\
    testp.finite.f32 %p1, %f2; testp.finite.f32 %p2, %f3; and.pred %p1, %p1, %p2;\n\
    setp.gt.f32 %p2, %f3, %f4; and.pred %p1, %p1, %p2;\n\
    and.pred %p2, %p0, %p1; @%p2 bra L_both; bra L_apply;\n\
L_both:\n    max.f32 %f9, %f0, %f2;\n\
    mov.f32 %f10, 0f3FB8AA3B; mov.f32 %f11, 0fC2FC0000;\n\
    sub.rn.f32 %f12, %f0, %f9; mul.rn.f32 %f12, %f12, %f10; max.f32 %f12, %f12, %f11; ex2.approx.f32 %f12, %f12;\n\
    mul.rn.f32 %f12, %f12, %f1;\n\
    sub.rn.f32 %f13, %f2, %f9; mul.rn.f32 %f13, %f13, %f10; max.f32 %f13, %f13, %f11; ex2.approx.f32 %f13, %f13;\n\
    mul.rn.f32 %f13, %f13, %f3;\n\
    add.rn.f32 %f14, %f12, %f13; testp.finite.f32 %p4, %f14;\n\
    setp.gt.f32 %p3, %f14, %f4; and.pred %p3, %p3, %p4;\n\
    div.rn.f32 %f15, %f5, %f14; selp.f32 %f15, %f15, %f4, %p3;\n\
    mul.rn.f32 %f7, %f12, %f15; mul.rn.f32 %f8, %f13, %f15;\n\
L_apply:\n    mul.wide.u32 %rd10, %r0, %r3; shl.b64 %rd10, %rd10, 2;\n\
    add.u64 %rd0, %rd0, %rd10; add.u64 %rd3, %rd3, %rd10; add.u64 %rd6, %rd6, %rd10; add.u64 %rd7, %rd7, %rd10;\n\
    setp.ne.u32 %p5, %r4, 0; mov.f32 %f10, 0f3FB8AA3B; mov.f32 %f11, 0fC2FC0000; mov.f32 %f16, 0f42FC0000;\n\
    mov.u32 %r6, %r1;\n\
L_loop:\n    setp.ge.u32 %p6, %r6, %r3; @%p6 bra L_done;\n\
    mul.wide.u32 %rd11, %r6, 4;\n\
    @%p2 bra L_lboth;\n    @%p0 bra L_lcold;\n    @%p1 bra L_lhot;\n\
    mov.f32 %f14, %f4; bra L_lgate;\n\
L_lcold:\n    add.u64 %rd12, %rd0, %rd11; ld.global.f32 %f14, [%rd12]; bra L_lgate;\n\
L_lhot:\n    add.u64 %rd13, %rd3, %rd11; ld.global.f32 %f14, [%rd13]; bra L_lgate;\n\
L_lboth:\n    add.u64 %rd12, %rd0, %rd11; ld.global.f32 %f12, [%rd12];\n\
    add.u64 %rd13, %rd3, %rd11; ld.global.f32 %f13, [%rd13];\n\
    mul.rn.f32 %f14, %f7, %f12; fma.rn.f32 %f14, %f8, %f13, %f14;\n\
L_lgate:\n    @!%p5 bra L_st;\n\
    add.u64 %rd14, %rd6, %rd11; ld.global.f32 %f17, [%rd14];\n\
    testp.number.f32 %p6, %f17;\n\
    neg.f32 %f17, %f17; mul.rn.f32 %f17, %f17, %f10; max.f32 %f17, %f17, %f11; min.f32 %f17, %f17, %f16;\n\
    ex2.approx.f32 %f17, %f17; add.rn.f32 %f17, %f5, %f17; div.rn.f32 %f17, %f5, %f17;\n\
    mul.rn.f32 %f14, %f14, %f17; selp.f32 %f14, %f14, %f4, %p6;\n\
L_st:\n    add.u64 %rd15, %rd7, %rd11; st.global.f32 [%rd15], %f14; add.u32 %r6, %r6, 32; bra L_loop;\n\
L_done:\n    ret;\n}\n\0";
