// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Single-launch batched `27L ViT` vision pipeline launchers (`0` `unsafe`) executing natively on
//! `CudaDriverCortex` PTX 7.0 (`sm_80+`) with bit-accurate deterministic CPU parity on
//! `SimHotCortex`.

use crate::port::{
    CortexBackendKind, CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec,
};
use crate::vision_ptx::{
    BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID, BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
    BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
    BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
};
use crate::vision_ptx_ext::{
    BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID, BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
};

#[inline]
fn download_f32_vec(
    cortex: &mut dyn HotCortexPort,
    buf: DeviceBufferId,
    byte_off: usize,
    elems: usize,
) -> Result<Vec<f32>, CortexError> {
    let bytes_len = elems
        .checked_mul(4)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let mut raw = vec![0u8; bytes_len];
    cortex.download_device_buffer(buf, byte_off, &mut raw)?;
    let mut out = vec![0.0f32; elems];
    for (chunk, slot) in raw.chunks_exact(4).zip(out.iter_mut()) {
        *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(out)
}

#[inline]
fn upload_f32_slice(
    cortex: &mut dyn HotCortexPort,
    buf: DeviceBufferId,
    byte_off: usize,
    src: &[f32],
) -> Result<(), CortexError> {
    let bytes_len = src
        .len()
        .checked_mul(4)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let mut raw = vec![0u8; bytes_len];
    for (&v, chunk) in src.iter().zip(raw.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    cortex.upload_device_buffer(buf, byte_off, &raw)
}

/// Launch unary PyTorch tanh-GELU in-place (`BUILTIN_VIS_GELU_TANH_F32_MODULE_ID`).
pub fn launch_vis_gelu_tanh_inplace(
    cortex: &mut dyn HotCortexPort,
    scratch_buf: DeviceBufferId,
    data_off: usize,
    len: usize,
) -> Result<(), CortexError> {
    let len_u32 = u32::try_from(len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    if len_u32 == 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let threads = 128u32;
    let blocks = len_u32.div_ceil(threads);
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
        blocks,
        threads,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: data_off,
        },
        KernelArg::U32(len_u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Launch unary exact erf-GELU in-place (`BUILTIN_VIS_GELU_ERF_F32_MODULE_ID`).
pub fn launch_vis_gelu_erf_inplace(
    cortex: &mut dyn HotCortexPort,
    scratch_buf: DeviceBufferId,
    data_off: usize,
    len: usize,
) -> Result<(), CortexError> {
    let len_u32 = u32::try_from(len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    if len_u32 == 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let threads = 128u32;
    let blocks = len_u32.div_ceil(threads);
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
        blocks,
        threads,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: data_off,
        },
        KernelArg::U32(len_u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Launch single-launch 2D row-broadcast bias add (`BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID`).
pub fn launch_vis_bias_add_2d(
    cortex: &mut dyn HotCortexPort,
    out_buf: DeviceBufferId,
    out_off: usize,
    bias_buf: DeviceBufferId,
    bias_off: usize,
    num_rows: usize,
    cols: usize,
) -> Result<(), CortexError> {
    let num_rows_u32 =
        u32::try_from(num_rows).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let cols_u32 = u32::try_from(cols).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    if num_rows_u32 == 0 || cols_u32 == 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let total = num_rows_u32
        .checked_mul(cols_u32)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let threads = 128u32;
    let blocks = total.div_ceil(threads);
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
        blocks,
        threads,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: out_buf,
            byte_offset: out_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: bias_buf,
            byte_offset: bias_off,
        },
        KernelArg::U32(num_rows_u32),
        KernelArg::U32(cols_u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Single-launch fused batched QKV split + half-split 2D axial RoPE across all `seq_len` patches.
pub fn launch_vis_qkv_split_rope_2d(
    cortex: &mut dyn HotCortexPort,
    scratch_buf: DeviceBufferId,
    qkv_off: usize,
    rope_cos_off: usize,
    rope_sin_off: usize,
    q_all_off: usize,
    k_all_off: usize,
    v_all_off: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(), CortexError> {
    if seq_len == 0 || num_heads == 0 || head_dim < 2 || head_dim % 2 != 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let seq_u32 = u32::try_from(seq_len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let heads_u32 =
        u32::try_from(num_heads).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let hd_u32 = u32::try_from(head_dim).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let half_u32 = hd_u32 / 2;
    let total_pairs = seq_u32
        .checked_mul(heads_u32)
        .and_then(|v| v.checked_mul(half_u32))
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let threads = 256u32;
    let blocks = total_pairs.max(1).div_ceil(threads);
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
        blocks,
        threads,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: qkv_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: rope_cos_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: rope_sin_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: q_all_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: k_all_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: v_all_off,
        },
        KernelArg::U32(seq_u32),
        KernelArg::U32(heads_u32),
        KernelArg::U32(hd_u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)?;
    if cortex.backend_kind() == CortexBackendKind::SimFallback {
        sim_execute_vis_qkv_split_rope_2d(
            cortex,
            scratch_buf,
            qkv_off,
            rope_cos_off,
            rope_sin_off,
            q_all_off,
            k_all_off,
            v_all_off,
            seq_len,
            num_heads,
            head_dim,
        )?;
    }
    Ok(())
}

fn sim_execute_vis_qkv_split_rope_2d(
    cortex: &mut dyn HotCortexPort,
    scratch_buf: DeviceBufferId,
    qkv_off: usize,
    rope_cos_off: usize,
    rope_sin_off: usize,
    q_all_off: usize,
    k_all_off: usize,
    v_all_off: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(), CortexError> {
    let h = num_heads
        .checked_mul(head_dim)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let half = head_dim / 2;
    let qkv = download_f32_vec(cortex, scratch_buf, qkv_off, seq_len * 3 * h)?;
    let cos = download_f32_vec(cortex, scratch_buf, rope_cos_off, seq_len * half)?;
    let sin = download_f32_vec(cortex, scratch_buf, rope_sin_off, seq_len * half)?;

    let mut q_all = vec![0.0f32; seq_len * h];
    let mut k_all = vec![0.0f32; seq_len * h];
    let mut v_all = vec![0.0f32; seq_len * h];

    for t in 0..seq_len {
        let qkv_base = t * 3 * h;
        let out_base = t * h;
        let cs_base = t * half;
        for head in 0..num_heads {
            let h_off = head * head_dim;
            for pair in 0..half {
                let c = cos[cs_base + pair];
                let s = sin[cs_base + pair];

                let q0 = qkv[qkv_base + h_off + pair];
                let q1 = qkv[qkv_base + h_off + half + pair];
                q_all[out_base + h_off + pair] = q0 * c - q1 * s;
                q_all[out_base + h_off + half + pair] = q0 * s + q1 * c;

                let k0 = qkv[qkv_base + h + h_off + pair];
                let k1 = qkv[qkv_base + h + h_off + half + pair];
                k_all[out_base + h_off + pair] = k0 * c - k1 * s;
                k_all[out_base + h_off + half + pair] = k0 * s + k1 * c;

                v_all[out_base + h_off + pair] = qkv[qkv_base + 2 * h + h_off + pair];
                v_all[out_base + h_off + half + pair] = qkv[qkv_base + 2 * h + h_off + half + pair];
            }
        }
    }

    upload_f32_slice(cortex, scratch_buf, q_all_off, &q_all)?;
    upload_f32_slice(cortex, scratch_buf, k_all_off, &k_all)?;
    upload_f32_slice(cortex, scratch_buf, v_all_off, &v_all)
}

/// Single-launch batched parallel online-softmax bidirectional ViT MHA (`head_dim <= 128`, even).
pub fn launch_vis_mha_batched(
    cortex: &mut dyn HotCortexPort,
    scratch_buf: DeviceBufferId,
    q_all_off: usize,
    k_all_off: usize,
    v_all_off: usize,
    attn_inner_off: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(), CortexError> {
    if seq_len == 0 || num_heads == 0 || head_dim == 0 || head_dim > 128 || head_dim % 2 != 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let seq_u32 = u32::try_from(seq_len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let heads_u32 =
        u32::try_from(num_heads).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let hd_u32 = u32::try_from(head_dim).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let num_blocks = seq_u32
        .checked_mul(heads_u32)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
        num_blocks.max(1),
        32,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: q_all_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: k_all_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: v_all_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: attn_inner_off,
        },
        KernelArg::U32(seq_u32),
        KernelArg::U32(heads_u32),
        KernelArg::U32(hd_u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)?;
    if cortex.backend_kind() == CortexBackendKind::SimFallback {
        sim_execute_vis_mha_batched(
            cortex,
            scratch_buf,
            q_all_off,
            k_all_off,
            v_all_off,
            attn_inner_off,
            seq_len,
            num_heads,
            head_dim,
        )?;
    }
    Ok(())
}

fn sim_execute_vis_mha_batched(
    cortex: &mut dyn HotCortexPort,
    scratch_buf: DeviceBufferId,
    q_all_off: usize,
    k_all_off: usize,
    v_all_off: usize,
    attn_inner_off: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(), CortexError> {
    let h = num_heads
        .checked_mul(head_dim)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let q_all = download_f32_vec(cortex, scratch_buf, q_all_off, seq_len * h)?;
    let k_all = download_f32_vec(cortex, scratch_buf, k_all_off, seq_len * h)?;
    let v_all = download_f32_vec(cortex, scratch_buf, v_all_off, seq_len * h)?;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut out = vec![0.0f32; seq_len * h];
    let mut acc = vec![0.0f32; head_dim];

    for t in 0..seq_len {
        for head in 0..num_heads {
            let q_base = t * h + head * head_dim;
            let mut m_max = f32::NEG_INFINITY;
            let mut l_sum = 0.0f32;
            acc.fill(0.0);

            for s in 0..seq_len {
                let kv_base = s * h + head * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_all[q_base + d] * k_all[kv_base + d];
                }
                let score = dot * scale;
                let new_max = m_max.max(score);
                let alpha = (m_max - new_max).exp();
                let beta = (score - new_max).exp();
                l_sum = l_sum * alpha + beta;
                m_max = new_max;
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + beta * v_all[kv_base + d];
                }
            }
            let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
            for d in 0..head_dim {
                out[q_base + d] = acc[d] * inv_l;
            }
        }
    }
    upload_f32_slice(cortex, scratch_buf, attn_inner_off, &out)
}

/// Single-launch `M = 8` row-tiled batched `I8RowScale` `dp4a` vision GEMM.
pub fn launch_vis_dp4a_gemm_batched_dscale(
    cortex: &mut dyn HotCortexPort,
    weights_buf: DeviceBufferId,
    weights_off: usize,
    row_scales_off: usize,
    scratch_buf: DeviceBufferId,
    act_i8_off: usize,
    act_scales_off: usize,
    out_off: usize,
    rows: u32,
    cols: u32,
    num_rows: usize,
    act_stride_bytes: usize,
    out_stride_elems: u32,
) -> Result<(), CortexError> {
    let num_rows_u32 =
        u32::try_from(num_rows).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let act_stride_u32 =
        u32::try_from(act_stride_bytes).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    if rows == 0
        || cols == 0
        || cols % 4 != 0
        || num_rows_u32 == 0
        || act_stride_u32 < cols
        || out_stride_elems < rows
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let warps_per_block = if rows <= 256 { 4u32 } else { 8u32 };
    let row_blocks = rows.div_ceil(warps_per_block);
    let num_tiles = num_rows_u32.div_ceil(8);
    let grid_blocks = num_tiles
        .checked_mul(row_blocks)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
        grid_blocks,
        warps_per_block * 32,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: weights_buf,
            byte_offset: weights_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: weights_buf,
            byte_offset: row_scales_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: act_i8_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: act_scales_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: out_off,
        },
        KernelArg::U32(rows),
        KernelArg::U32(cols),
        KernelArg::U32(num_rows_u32),
        KernelArg::U32(act_stride_u32),
        KernelArg::U32(out_stride_elems),
    ];
    cortex.launch_kernel_with_args(&spec, &args)?;
    if cortex.backend_kind() == CortexBackendKind::SimFallback {
        sim_execute_vis_dp4a_gemm_batched_dscale(
            cortex,
            weights_buf,
            weights_off,
            row_scales_off,
            scratch_buf,
            act_i8_off,
            act_scales_off,
            out_off,
            rows as usize,
            cols as usize,
            num_rows,
            act_stride_bytes,
            out_stride_elems as usize,
        )?;
    }
    Ok(())
}

fn sim_execute_vis_dp4a_gemm_batched_dscale(
    cortex: &mut dyn HotCortexPort,
    weights_buf: DeviceBufferId,
    weights_off: usize,
    row_scales_off: usize,
    scratch_buf: DeviceBufferId,
    act_i8_off: usize,
    act_scales_off: usize,
    out_off: usize,
    rows: usize,
    cols: usize,
    num_rows: usize,
    act_stride_bytes: usize,
    out_stride_elems: usize,
) -> Result<(), CortexError> {
    let w_bytes = rows
        .checked_mul(cols)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let mut w_raw = vec![0u8; w_bytes];
    cortex.download_device_buffer(weights_buf, weights_off, &mut w_raw)?;
    let row_scales = download_f32_vec(cortex, weights_buf, row_scales_off, rows)?;

    let act_bytes = (num_rows - 1)
        .checked_mul(act_stride_bytes)
        .and_then(|v| v.checked_add(cols))
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let mut act_raw = vec![0u8; act_bytes];
    cortex.download_device_buffer(scratch_buf, act_i8_off, &mut act_raw)?;
    let act_scales = download_f32_vec(cortex, scratch_buf, act_scales_off, num_rows)?;

    let total_out = (num_rows - 1)
        .checked_mul(out_stride_elems)
        .and_then(|v| v.checked_add(rows))
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let mut out = if out_stride_elems == rows {
        vec![0.0f32; total_out]
    } else {
        download_f32_vec(cortex, scratch_buf, out_off, total_out)?
    };

    for m in 0..num_rows {
        let x_row = &act_raw[m * act_stride_bytes..m * act_stride_bytes + cols];
        let a_scale = act_scales[m];
        let out_row_base = m * out_stride_elems;
        for r in 0..rows {
            let w_row = &w_raw[r * cols..(r + 1) * cols];
            let mut acc: i32 = 0;
            for c in 0..cols {
                acc = acc.wrapping_add(i32::from(w_row[c] as i8) * i32::from(x_row[c] as i8));
            }
            out[out_row_base + r] = (acc as f32) * (row_scales[r] * a_scale);
        }
    }
    upload_f32_slice(cortex, scratch_buf, out_off, &out)
}

/// Single-launch `M = 8` row-tiled batched `FP32` vision GEMM.
pub fn launch_vis_f32_gemm_batched(
    cortex: &mut dyn HotCortexPort,
    weights_buf: DeviceBufferId,
    weights_off: usize,
    scratch_buf: DeviceBufferId,
    x_f32_off: usize,
    out_off: usize,
    rows: u32,
    cols: u32,
    num_rows: usize,
    x_stride_elems: u32,
    out_stride_elems: u32,
) -> Result<(), CortexError> {
    let num_rows_u32 =
        u32::try_from(num_rows).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    if rows == 0
        || cols == 0
        || num_rows_u32 == 0
        || x_stride_elems < cols
        || out_stride_elems < rows
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let warps_per_block = if rows > 256 {
        8u32
    } else if rows >= 64 {
        4u32
    } else {
        1u32
    };
    let row_blocks = rows.div_ceil(warps_per_block);
    let num_tiles = num_rows_u32.div_ceil(8);
    let grid_blocks = num_tiles
        .checked_mul(row_blocks)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
        grid_blocks,
        warps_per_block * 32,
        0,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: weights_buf,
            byte_offset: weights_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: x_f32_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scratch_buf,
            byte_offset: out_off,
        },
        KernelArg::U32(rows),
        KernelArg::U32(cols),
        KernelArg::U32(num_rows_u32),
        KernelArg::U32(x_stride_elems),
        KernelArg::U32(out_stride_elems),
    ];
    cortex.launch_kernel_with_args(&spec, &args)?;
    if cortex.backend_kind() == CortexBackendKind::SimFallback {
        sim_execute_vis_f32_gemm_batched(
            cortex,
            weights_buf,
            weights_off,
            scratch_buf,
            x_f32_off,
            out_off,
            rows as usize,
            cols as usize,
            num_rows,
            x_stride_elems as usize,
            out_stride_elems as usize,
        )?;
    }
    Ok(())
}

fn sim_execute_vis_f32_gemm_batched(
    cortex: &mut dyn HotCortexPort,
    weights_buf: DeviceBufferId,
    weights_off: usize,
    scratch_buf: DeviceBufferId,
    x_f32_off: usize,
    out_off: usize,
    rows: usize,
    cols: usize,
    num_rows: usize,
    x_stride_elems: usize,
    out_stride_elems: usize,
) -> Result<(), CortexError> {
    let w = download_f32_vec(cortex, weights_buf, weights_off, rows * cols)?;
    let total_x = (num_rows - 1)
        .checked_mul(x_stride_elems)
        .and_then(|v| v.checked_add(cols))
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let x = download_f32_vec(cortex, scratch_buf, x_f32_off, total_x)?;

    let total_out = (num_rows - 1)
        .checked_mul(out_stride_elems)
        .and_then(|v| v.checked_add(rows))
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let mut out = if out_stride_elems == rows {
        vec![0.0f32; total_out]
    } else {
        download_f32_vec(cortex, scratch_buf, out_off, total_out)?
    };

    for m in 0..num_rows {
        let x_row = &x[m * x_stride_elems..m * x_stride_elems + cols];
        let out_row_base = m * out_stride_elems;
        for r in 0..rows {
            let w_row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += w_row[c] * x_row[c];
            }
            out[out_row_base + r] = acc;
        }
    }
    upload_f32_slice(cortex, scratch_buf, out_off, &out)
}
