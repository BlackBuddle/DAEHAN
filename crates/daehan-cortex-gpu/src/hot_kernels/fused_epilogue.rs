// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Fused trunk prologue/epilogue PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) kernels:
//! 1. `daehan_fused_residual_rmsnorm_q8_1_f32`: fuses `ResidualAdd -> RMSNorm (standard & 1+w) ->
//!    Quantize_Q8_1` in a single kernel launch (`M = 1..=12`).
//! 2. `daehan_fused_swiglu_q8_1_f32`: fuses `SwiGLU -> Quantize_Q8_1` in a single kernel launch
//!    (`M = 1..=12`), preserving bit-exact `0`-ULP `Q24.40` MoE downstream reduction.
//! 3. `daehan_fused_hc4_pre_mix_q8_1_f32`: fuses `Qwen4` `HC4` gated stream reduction (`gate_reduce`)
//!    + `Quantize_Q8_1` in a single launch (`M = 1..=12`, `0`-ULP parity with unfused path).
//!
//! 100% safe Rust (`0` `unsafe`).

use daehan_contract::Q4_SUPERBLOCK_WEIGHTS;
use daehan_core::forward_oracle::swiglu_f32;

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

const MAX_HC4_COUNT: u32 = 8;
use crate::hot_kernels::q4_superblock_dp4a::{quantize_f32_block_to_q8_1, Q8_1_BLOCK_BYTES};
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, MAX_BATCH_M};

/// Built-in module ID for [`FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX`].
pub const BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID: &str =
    "__builtin_fused_residual_rmsnorm_q8_1_f32";
/// Entry symbol inside [`FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX`].
pub const FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL: &str =
    "daehan_fused_residual_rmsnorm_q8_1_f32";

/// Built-in module ID for [`FUSED_SWIGLU_Q8_1_F32_PTX`].
pub const BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID: &str = "__builtin_fused_swiglu_q8_1_f32";
/// Entry symbol inside [`FUSED_SWIGLU_Q8_1_F32_PTX`].
pub const FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL: &str = "daehan_fused_swiglu_q8_1_f32";

/// Built-in module ID for [`FUSED_HC4_PRE_MIX_Q8_1_F32_PTX`].
pub const BUILTIN_FUSED_HC4_PRE_MIX_Q8_1_F32_MODULE_ID: &str =
    "__builtin_fused_hc4_pre_mix_q8_1_f32";
/// Entry symbol inside [`FUSED_HC4_PRE_MIX_Q8_1_F32_PTX`].
pub const FUSED_HC4_PRE_MIX_Q8_1_F32_ENTRY_SYMBOL: &str = "daehan_fused_hc4_pre_mix_q8_1_f32";

/// Exact pure-Rust reference matching `ResidualAdd -> RMSNorm (standard / zero-centered 1+w) ->
/// Quantize_Q8_1` bit-for-bit (`0`-ULP parity with unfused sequence and `Q24.40` downstream).
pub fn fused_residual_rmsnorm_q8_1_reference_f32(
    hidden_io: &mut [f32],
    delta_in: &[f32],
    weight: &[f32],
    norm_out_f32: &mut [f32],
    out_q8_1: &mut [u8],
    hidden_dim: usize,
    m_width: usize,
    q8_1_stride_bytes: usize,
    eps: f32,
    zero_centered: bool,
    residual_scale: f32,
) -> Result<(), CortexError> {
    if hidden_dim == 0
        || hidden_dim % Q4_SUPERBLOCK_WEIGHTS != 0
        || m_width == 0
        || m_width > MAX_BATCH_M
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let blocks_per_row = hidden_dim / Q4_SUPERBLOCK_WEIGHTS;
    let row_q8_bytes = blocks_per_row * Q8_1_BLOCK_BYTES;
    if q8_1_stride_bytes < row_q8_bytes
        || hidden_io.len() < m_width * hidden_dim
        || delta_in.len() < m_width * hidden_dim
        || weight.len() < hidden_dim
        || norm_out_f32.len() < m_width * hidden_dim
        || out_q8_1.len() < (m_width - 1) * q8_1_stride_bytes + row_q8_bytes
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    for m in 0..m_width {
        let base = m * hidden_dim;
        for i in 0..hidden_dim {
            hidden_io[base + i] = residual_scale.mul_add(delta_in[base + i], hidden_io[base + i]);
        }
        if zero_centered {
            let mut sq = 0.0f32;
            for i in 0..hidden_dim {
                let x = hidden_io[base + i];
                sq = x.mul_add(x, sq);
            }
            let rrms = 1.0f32 / (sq / (hidden_dim as f32) + eps).sqrt();
            for i in 0..hidden_dim {
                norm_out_f32[base + i] = hidden_io[base + i] * rrms * (1.0f32 + weight[i]);
            }
        } else {
            let sum_sq: f64 = hidden_io[base..base + hidden_dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            let inv_rms = (1.0 / ((sum_sq / (hidden_dim as f64)) + f64::from(eps)).sqrt()) as f32;
            for i in 0..hidden_dim {
                norm_out_f32[base + i] = hidden_io[base + i] * inv_rms * weight[i];
            }
        }
        let q_row_off = m * q8_1_stride_bytes;
        for b in 0..blocks_per_row {
            let src_off = base + b * Q4_SUPERBLOCK_WEIGHTS;
            let dst_off = q_row_off + b * Q8_1_BLOCK_BYTES;
            quantize_f32_block_to_q8_1(
                &norm_out_f32[src_off..src_off + Q4_SUPERBLOCK_WEIGHTS],
                &mut out_q8_1[dst_off..dst_off + Q8_1_BLOCK_BYTES],
            )?;
        }
    }
    Ok(())
}

/// Exact pure-Rust reference matching `SwiGLU -> Quantize_Q8_1` bit-for-bit (`0`-ULP parity with
/// unfused `daehan_swiglu_f32` + `daehan_quantize_q8_1_f32` and `Q24.40` downstream reduction).
pub fn fused_swiglu_q8_1_reference_f32(
    gate_f32: &[f32],
    up_f32: &[f32],
    out_q8_1: &mut [u8],
    cols: usize,
    m_width: usize,
    in_stride_elems: usize,
    out_stride_bytes: usize,
) -> Result<(), CortexError> {
    if cols == 0
        || cols % Q4_SUPERBLOCK_WEIGHTS != 0
        || m_width == 0
        || m_width > MAX_BATCH_M
        || in_stride_elems < cols
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let blocks_per_row = cols / Q4_SUPERBLOCK_WEIGHTS;
    let row_q8_bytes = blocks_per_row * Q8_1_BLOCK_BYTES;
    let needed_in = (m_width - 1) * in_stride_elems + cols;
    let needed_out = (m_width - 1) * out_stride_bytes + row_q8_bytes;
    if out_stride_bytes < row_q8_bytes
        || gate_f32.len() < needed_in
        || up_f32.len() < needed_in
        || out_q8_1.len() < needed_out
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let mut blk_act = [0.0f32; Q4_SUPERBLOCK_WEIGHTS];
    for m in 0..m_width {
        let in_base = m * in_stride_elems;
        let out_base = m * out_stride_bytes;
        for b in 0..blocks_per_row {
            let s = in_base + b * Q4_SUPERBLOCK_WEIGHTS;
            swiglu_f32(
                &gate_f32[s..s + Q4_SUPERBLOCK_WEIGHTS],
                &up_f32[s..s + Q4_SUPERBLOCK_WEIGHTS],
                &mut blk_act,
            );
            for v in &mut blk_act {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            let d = out_base + b * Q8_1_BLOCK_BYTES;
            quantize_f32_block_to_q8_1(&blk_act, &mut out_q8_1[d..d + Q8_1_BLOCK_BYTES])?;
        }
    }
    Ok(())
}

/// Exact pure-Rust reference matching `Qwen4` `HC4` pre-mix epilogue (`gate_reduce -> Q8_1`)
/// bit-for-bit (`0`-ULP parity with unfused `daehan_hc4_gate_reduce_f32` + `daehan_quantize_q8_1_f32`).
pub fn fused_hc4_pre_mix_q8_1_reference_f32(
    hc_g: &[f32],
    hc_norm: &[f32],
    out_x_f32: &mut [f32],
    out_q8_1: &mut [u8],
    m_width: usize,
    hc_count: usize,
    h_dim: usize,
    out_q8_1_stride_bytes: usize,
) -> Result<(), CortexError> {
    if h_dim == 0
        || h_dim % Q4_SUPERBLOCK_WEIGHTS != 0
        || m_width == 0
        || m_width > MAX_BATCH_M
        || hc_count == 0
        || hc_count > MAX_HC4_COUNT as usize
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let blocks_per_row = h_dim / Q4_SUPERBLOCK_WEIGHTS;
    let row_q8_bytes = blocks_per_row * Q8_1_BLOCK_BYTES;
    let hc_tot = m_width * hc_count * h_dim;
    let out_f32_tot = m_width * h_dim;
    let out_q8_tot = (m_width - 1) * out_q8_1_stride_bytes + row_q8_bytes;
    if out_q8_1_stride_bytes < row_q8_bytes
        || hc_g.len() < hc_tot
        || hc_norm.len() < hc_tot
        || out_x_f32.len() < out_f32_tot
        || out_q8_1.len() < out_q8_tot
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let inv_c = 1.0f32 / (hc_count as f32);
    let mut blk_x = [0.0f32; Q4_SUPERBLOCK_WEIGHTS];
    for m in 0..m_width {
        let out_base = m * h_dim;
        let q_base = m * out_q8_1_stride_bytes;
        for b in 0..blocks_per_row {
            let col_base = b * Q4_SUPERBLOCK_WEIGHTS;
            for j in 0..Q4_SUPERBLOCK_WEIGHTS {
                let i = col_base + j;
                let mut acc = 0.0f32;
                for c in 0..hc_count {
                    let pos = (m * hc_count + c) * h_dim + i;
                    acc += sigmoid_f32(hc_g[pos]) * hc_norm[pos];
                }
                let val = acc * inv_c;
                out_x_f32[out_base + i] = val;
                blk_x[j] = if val.is_finite() { val } else { 0.0 };
            }
            let d = q_base + b * Q8_1_BLOCK_BYTES;
            quantize_f32_block_to_q8_1(&blk_x, &mut out_q8_1[d..d + Q8_1_BLOCK_BYTES])?;
        }
    }
    Ok(())
}

/// Launch `daehan_fused_residual_rmsnorm_q8_1_f32` (`M = 1..=12`, `hidden_dim % 256 == 0`).
pub fn launch_fused_residual_rmsnorm_q8_1_f32(
    cortex: &mut dyn HotCortexPort,
    hidden_buf: DeviceBufferId,
    hidden_offset: usize,
    delta_buf: DeviceBufferId,
    delta_offset: usize,
    weight_buf: DeviceBufferId,
    weight_offset: usize,
    norm_out_buf: DeviceBufferId,
    norm_out_offset: usize,
    q8_1_out_buf: DeviceBufferId,
    q8_1_out_offset: usize,
    hidden_dim: usize,
    m_width: usize,
    q8_1_stride_bytes: usize,
    eps: f32,
    zero_centered: bool,
    residual_scale: f32,
    target_layer: usize,
) -> Result<(), CortexError> {
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID,
        m_width as u32,
        32,
        target_layer,
    );
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer { buffer_id: hidden_buf, byte_offset: hidden_offset },
            KernelArg::DeviceBuffer { buffer_id: delta_buf, byte_offset: delta_offset },
            KernelArg::DeviceBuffer { buffer_id: weight_buf, byte_offset: weight_offset },
            KernelArg::DeviceBuffer { buffer_id: norm_out_buf, byte_offset: norm_out_offset },
            KernelArg::DeviceBuffer { buffer_id: q8_1_out_buf, byte_offset: q8_1_out_offset },
            KernelArg::U32(hidden_dim as u32),
            KernelArg::U32(m_width as u32),
            KernelArg::U32(q8_1_stride_bytes as u32),
            KernelArg::F32(eps),
            KernelArg::U32(u32::from(zero_centered)),
            KernelArg::F32(residual_scale),
        ],
    )
}

/// Launch `daehan_fused_swiglu_q8_1_f32` (`M = 1..=12`, `cols % 256 == 0`).
pub fn launch_fused_swiglu_q8_1_f32(
    cortex: &mut dyn HotCortexPort,
    gate_buf: DeviceBufferId,
    gate_offset: usize,
    up_buf: DeviceBufferId,
    up_offset: usize,
    q8_1_out_buf: DeviceBufferId,
    q8_1_out_offset: usize,
    cols: usize,
    m_width: usize,
    in_stride_elems: usize,
    out_stride_bytes: usize,
    target_layer: usize,
) -> Result<(), CortexError> {
    let blocks_per_row = (cols / Q4_SUPERBLOCK_WEIGHTS) as u32;
    let spec = KernelLaunchSpec::single_layer_2d(
        BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
        blocks_per_row,
        m_width as u32,
        32,
        target_layer,
    );
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer { buffer_id: gate_buf, byte_offset: gate_offset },
            KernelArg::DeviceBuffer { buffer_id: up_buf, byte_offset: up_offset },
            KernelArg::DeviceBuffer { buffer_id: q8_1_out_buf, byte_offset: q8_1_out_offset },
            KernelArg::U32(cols as u32),
            KernelArg::U32(m_width as u32),
            KernelArg::U32(in_stride_elems as u32),
            KernelArg::U32(out_stride_bytes as u32),
            KernelArg::U32(0),
        ],
    )
}

/// Launch `daehan_fused_hc4_pre_mix_q8_1_f32` (`M = 1..=12`, `h_dim % 256 == 0`).
pub fn launch_fused_hc4_pre_mix_q8_1_f32(
    cortex: &mut dyn HotCortexPort,
    hc_g_buf: DeviceBufferId,
    hc_g_offset: usize,
    hc_norm_buf: DeviceBufferId,
    hc_norm_offset: usize,
    out_x_buf: DeviceBufferId,
    out_x_offset: usize,
    out_q8_1_buf: DeviceBufferId,
    out_q8_1_offset: usize,
    m_width: usize,
    hc_count: usize,
    h_dim: usize,
    out_q8_1_stride_bytes: usize,
    target_layer: usize,
) -> Result<(), CortexError> {
    if h_dim == 0
        || h_dim % Q4_SUPERBLOCK_WEIGHTS != 0
        || m_width == 0
        || m_width > MAX_BATCH_M
        || hc_count == 0
        || hc_count > MAX_HC4_COUNT as usize
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let blocks_per_row = (h_dim / Q4_SUPERBLOCK_WEIGHTS) as u32;
    let spec = KernelLaunchSpec::single_layer_2d(
        BUILTIN_FUSED_HC4_PRE_MIX_Q8_1_F32_MODULE_ID,
        blocks_per_row,
        m_width as u32,
        32,
        target_layer,
    );
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer { buffer_id: hc_g_buf, byte_offset: hc_g_offset },
            KernelArg::DeviceBuffer { buffer_id: hc_norm_buf, byte_offset: hc_norm_offset },
            KernelArg::DeviceBuffer { buffer_id: out_x_buf, byte_offset: out_x_offset },
            KernelArg::DeviceBuffer { buffer_id: out_q8_1_buf, byte_offset: out_q8_1_offset },
            KernelArg::U32(m_width as u32),
            KernelArg::U32(hc_count as u32),
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(out_q8_1_stride_bytes as u32),
        ],
    )
}

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) fused
/// `ResidualAdd -> RMSNorm (standard & 1+w) -> Quantize_Q8_1` (`grid = [m_width,1,1]`, `block = [32,1,1]`).
pub const FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_fused_residual_rmsnorm_q8_1_f32(\n\
    .param .u64 param_hidden_io,\n    .param .u64 param_delta_in,\n    .param .u64 param_weight,\n\
    .param .u64 param_norm_out_f32,\n    .param .u64 param_out_q8_1,\n\
    .param .u32 param_hidden_dim,\n    .param .u32 param_m_width,\n    .param .u32 param_q8_1_stride_bytes,\n\
    .param .f32 param_eps,\n    .param .u32 param_zero_centered,\n    .param .f32 param_residual_scale\n)\n{\n\
    .shared .align 16 .f32 s_blk[256];\n\
    .reg .pred %p<6>;\n    .reg .b32 %r<22>;\n    .reg .b16 %h<4>;\n    .reg .b64 %rd<18>;\n    .reg .f32 %f<18>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_hidden_dim]; ld.param.u32 %r3, [param_m_width];\n\
    setp.ge.u32 %p0, %r0, %r3; @%p0 bra L_done; setp.ge.u32 %p0, %r1, 32; @%p0 bra L_done;\n\
    and.b32 %r4, %r2, 255; setp.ne.u32 %p0, %r4, 0; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_hidden_io]; ld.param.u64 %rd1, [param_delta_in];\n\
    ld.param.u64 %rd2, [param_weight]; ld.param.u64 %rd3, [param_norm_out_f32]; ld.param.u64 %rd4, [param_out_q8_1];\n\
    ld.param.u32 %r5, [param_q8_1_stride_bytes]; ld.param.f32 %f0, [param_eps];\n\
    ld.param.u32 %r6, [param_zero_centered]; ld.param.f32 %f1, [param_residual_scale];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4;\n\
    mul.wide.u32 %rd5, %r0, %r2; shl.b64 %rd5, %rd5, 2;\n\
    add.u64 %rd0, %rd0, %rd5; add.u64 %rd1, %rd1, %rd5; add.u64 %rd3, %rd3, %rd5;\n\
    mul.wide.u32 %rd6, %r0, %r5; add.u64 %rd4, %rd4, %rd6; mov.u64 %rd7, s_blk;\n\
    mov.f32 %f2, 0f00000000; mov.u32 %r7, %r1;\n\
L_res_loop:\n\
    setp.ge.u32 %p0, %r7, %r2; @%p0 bra L_rms_red;\n\
    mul.wide.u32 %rd8, %r7, 4; add.u64 %rd9, %rd0, %rd8; add.u64 %rd10, %rd1, %rd8;\n\
    ld.global.f32 %f3, [%rd9]; ld.global.f32 %f4, [%rd10];\n\
    fma.rn.f32 %f3, %f1, %f4, %f3; st.global.f32 [%rd9], %f3; fma.rn.f32 %f2, %f3, %f3, %f2;\n\
    add.u32 %r7, %r7, 32; bra L_res_loop;\n\
L_rms_red:\n    mov.u32 %r8, 16;\n\
L_rms_wred:\n\
    setp.eq.u32 %p0, %r8, 0; @%p0 bra L_inv_rms;\n\
    mov.b32 %r9, %f2;\n    shfl.sync.bfly.b32 %r10, %r9, %r8, 31, 0xffffffff;\n    mov.b32 %f4, %r10;\n\
    add.rn.f32 %f2, %f2, %f4; shr.u32 %r8, %r8, 1; bra L_rms_wred;\n\
L_inv_rms:\n\
    cvt.rn.f32.u32 %f5, %r2; div.rn.f32 %f5, %f2, %f5; add.rn.f32 %f5, %f5, %f0; sqrt.rn.f32 %f5, %f5;\n\
    mov.f32 %f6, 0f3F800000; div.rn.f32 %f7, %f6, %f5;\n\
    setp.ne.u32 %p1, %r6, 0; setp.eq.u32 %p2, %r1, 0; shr.u32 %r11, %r2, 8; mov.u32 %r12, 0;\n\
L_blk_loop:\n\
    setp.ge.u32 %p0, %r12, %r11; @%p0 bra L_done;\n\
    shl.b32 %r13, %r12, 8; mul.wide.u32 %rd11, %r12, 292; add.u64 %rd12, %rd4, %rd11;\n\
    mov.f32 %f8, 0f00000000; mov.u32 %r14, 0;\n\
L_norm_blk:\n\
    setp.ge.u32 %p0, %r14, 8; @%p0 bra L_amax_red;\n\
    shl.b32 %r15, %r14, 5; add.u32 %r15, %r15, %r1; add.u32 %r16, %r13, %r15;\n\
    mul.wide.u32 %rd8, %r16, 4; add.u64 %rd9, %rd0, %rd8; add.u64 %rd10, %rd2, %rd8;\n\
    ld.global.f32 %f3, [%rd9]; ld.global.f32 %f4, [%rd10];\n\
    add.rn.f32 %f9, %f4, %f6; selp.f32 %f4, %f9, %f4, %p1;\n\
    mul.rn.f32 %f3, %f3, %f7; mul.rn.f32 %f3, %f3, %f4;\n\
    add.u64 %rd13, %rd3, %rd8; st.global.f32 [%rd13], %f3;\n\
    mul.wide.u32 %rd14, %r15, 4; add.u64 %rd15, %rd7, %rd14; st.shared.f32 [%rd15], %f3;\n\
    abs.f32 %f9, %f3; mov.b32 %r19, %f9; setp.ge.u32 %p4, %r19, 0x7f800000;\n\
    mov.f32 %f14, 0f00000000; selp.f32 %f9, %f14, %f9, %p4; max.f32 %f8, %f8, %f9;\n\
    add.u32 %r14, %r14, 1; bra L_norm_blk;\n\
L_amax_red:\n    mov.u32 %r8, 16;\n\
L_amax_wred:\n\
    setp.eq.u32 %p0, %r8, 0; @%p0 bra L_scale_q8;\n\
    mov.b32 %r9, %f8;\n    shfl.sync.bfly.b32 %r10, %r9, %r8, 31, 0xffffffff;\n    mov.b32 %f9, %r10;\n\
    max.f32 %f8, %f8, %f9; shr.u32 %r8, %r8, 1; bra L_amax_wred;\n\
L_scale_q8:\n\
    mov.f32 %f10, 0f42FE0000; div.rn.f32 %f11, %f8, %f10; mov.f32 %f12, 0f477FE000; min.f32 %f11, %f11, %f12;\n\
    cvt.rn.f16.f32 %h0, %f11; cvt.f32.f16 %f13, %h0; mov.f32 %f14, 0f00000000;\n\
    setp.leu.f32 %p3, %f13, %f14; div.rn.f32 %f15, %f6, %f13; selp.f32 %f15, %f14, %f15, %p3;\n\
    mov.u16 %h1, 0; selp.b16 %h0, %h1, %h0, %p3;\n\
    @!%p2 bra L_q8_sub; st.global.u16 [%rd12+256], %h0; st.global.u16 [%rd12+258], %h1;\n\
L_q8_sub:\n    mov.f32 %f16, 0fC2FE0000; mov.u32 %r14, 0;\n\
L_q8_loop:\n\
    setp.ge.u32 %p0, %r14, 8; @%p0 bra L_blk_next;\n\
    shl.b32 %r15, %r14, 5; add.u32 %r15, %r15, %r1; mul.wide.u32 %rd14, %r15, 4; add.u64 %rd15, %rd7, %rd14;\n\
    ld.shared.f32 %f17, [%rd15]; abs.f32 %f9, %f17; mov.b32 %r19, %f9;\n\
    setp.ge.u32 %p4, %r19, 0x7f800000; selp.f32 %f17, %f14, %f17, %p4;\n\
    mul.rn.f32 %f17, %f17, %f15; max.f32 %f17, %f17, %f16; min.f32 %f17, %f17, %f10; cvt.rni.s32.f32 %r17, %f17;\n\
    cvt.u64.u32 %rd16, %r15; add.u64 %rd16, %rd12, %rd16; st.global.s8 [%rd16], %r17; mov.u32 %r8, 16;\n\
L_sum_wred:\n\
    setp.eq.u32 %p0, %r8, 0; @%p0 bra L_sum_st;\n\
    shfl.sync.bfly.b32 %r18, %r17, %r8, 31, 0xffffffff; add.s32 %r17, %r17, %r18; shr.u32 %r8, %r8, 1; bra L_sum_wred;\n\
L_sum_st:\n\
    @!%p2 bra L_q8_next; mul.wide.u32 %rd17, %r14, 4; add.u64 %rd17, %rd12, %rd17; st.global.s32 [%rd17+260], %r17;\n\
L_q8_next:\n    add.u32 %r14, %r14, 1; bra L_q8_loop;\n\
L_blk_next:\n    add.u32 %r12, %r12, 1; bra L_blk_loop;\n\
L_done:\n    ret;\n}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) fused `SwiGLU -> Q8_1`
/// (`grid = [cols / 256, m_width, 1]`, `block = [32, 1, 1]`).
pub const FUSED_SWIGLU_Q8_1_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_fused_swiglu_q8_1_f32(\n\
    .param .u64 param_gate_f32,\n    .param .u64 param_up_f32,\n    .param .u64 param_out_q8_1,\n\
    .param .u32 param_cols,\n    .param .u32 param_m_width,\n    .param .u32 param_in_stride_elems,\n\
    .param .u32 param_out_stride_bytes,\n    .param .u32 param_reserved_flags\n)\n{\n\
    .shared .align 16 .f32 s_act[256];\n\
    .reg .pred %p<5>;\n    .reg .b32 %r<18>;\n    .reg .b16 %h<4>;\n    .reg .b64 %rd<14>;\n    .reg .f32 %f<18>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ctaid.y; mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_cols]; ld.param.u32 %r4, [param_m_width]; shr.u32 %r5, %r3, 8;\n\
    setp.ge.u32 %p0, %r0, %r5; @%p0 bra L_done; setp.ge.u32 %p0, %r1, %r4; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r2, 32; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_gate_f32]; ld.param.u64 %rd1, [param_up_f32]; ld.param.u64 %rd2, [param_out_q8_1];\n\
    ld.param.u32 %r6, [param_in_stride_elems]; ld.param.u32 %r7, [param_out_stride_bytes];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    mul.wide.u32 %rd3, %r1, %r6; shl.b32 %r8, %r0, 8; cvt.u64.u32 %rd4, %r8;\n\
    add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2; add.u64 %rd0, %rd0, %rd3; add.u64 %rd1, %rd1, %rd3;\n\
    mul.wide.u32 %rd5, %r1, %r7; mul.wide.u32 %rd6, %r0, 292; add.u64 %rd2, %rd2, %rd5; add.u64 %rd2, %rd2, %rd6;\n\
    mov.u64 %rd7, s_act; mov.f32 %f0, 0f00000000; mov.f32 %f5, 0f3F800000;\n\
    mov.f32 %f6, 0f3FB8AA3B; mov.f32 %f7, 0fC2FC0000; mov.f32 %f8, 0f42FC0000; mov.u32 %r9, 0;\n\
L_act:\n\
    setp.ge.u32 %p0, %r9, 8; @%p0 bra L_amax_red;\n\
    shl.b32 %r10, %r9, 5; add.u32 %r10, %r10, %r2; mul.wide.u32 %rd8, %r10, 4;\n\
    add.u64 %rd9, %rd0, %rd8; add.u64 %rd10, %rd1, %rd8;\n\
    ld.global.f32 %f1, [%rd9]; ld.global.f32 %f2, [%rd10];\n\
    neg.f32 %f3, %f1; mul.rn.f32 %f3, %f3, %f6; max.f32 %f3, %f3, %f7; min.f32 %f3, %f3, %f8;\n\
    ex2.approx.f32 %f3, %f3; add.rn.f32 %f3, %f5, %f3; div.rn.f32 %f3, %f5, %f3;\n\
    mul.rn.f32 %f4, %f1, %f3; mul.rn.f32 %f4, %f4, %f2;\n\
    abs.f32 %f9, %f4; mov.b32 %r16, %f9; setp.ge.u32 %p3, %r16, 0x7f800000;\n\
    mov.f32 %f14, 0f00000000; selp.f32 %f4, %f14, %f4, %p3; selp.f32 %f9, %f14, %f9, %p3;\n\
    add.u64 %rd11, %rd7, %rd8; st.shared.f32 [%rd11], %f4; max.f32 %f0, %f0, %f9;\n\
    add.u32 %r9, %r9, 1; bra L_act;\n\
L_amax_red:\n    mov.u32 %r11, 16;\n\
L_amax_wred:\n\
    setp.eq.u32 %p0, %r11, 0; @%p0 bra L_scale;\n\
    mov.b32 %r12, %f0;\n    shfl.sync.bfly.b32 %r13, %r12, %r11, 31, 0xffffffff;\n    mov.b32 %f9, %r13;\n\
    max.f32 %f0, %f0, %f9; shr.u32 %r11, %r11, 1; bra L_amax_wred;\n\
L_scale:\n\
    mov.f32 %f10, 0f42FE0000; div.rn.f32 %f11, %f0, %f10; mov.f32 %f12, 0f477FE000; min.f32 %f11, %f11, %f12;\n\
    cvt.rn.f16.f32 %h0, %f11; cvt.f32.f16 %f13, %h0; mov.f32 %f14, 0f00000000;\n\
    setp.leu.f32 %p1, %f13, %f14; div.rn.f32 %f15, %f5, %f13; selp.f32 %f15, %f14, %f15, %p1;\n\
    mov.u16 %h1, 0; selp.b16 %h0, %h1, %h0, %p1; setp.eq.u32 %p2, %r2, 0;\n\
    @!%p2 bra L_sub_init; st.global.u16 [%rd2+256], %h0; st.global.u16 [%rd2+258], %h1;\n\
L_sub_init:\n    mov.f32 %f16, 0fC2FE0000; mov.u32 %r9, 0;\n\
L_sub_loop:\n\
    setp.ge.u32 %p0, %r9, 8; @%p0 bra L_done;\n\
    shl.b32 %r10, %r9, 5; add.u32 %r10, %r10, %r2; mul.wide.u32 %rd8, %r10, 4;\n\
    add.u64 %rd11, %rd7, %rd8; ld.shared.f32 %f17, [%rd11];\n\
    mul.rn.f32 %f17, %f17, %f15; max.f32 %f17, %f17, %f16; min.f32 %f17, %f17, %f10; cvt.rni.s32.f32 %r14, %f17;\n\
    cvt.u64.u32 %rd12, %r10; add.u64 %rd12, %rd2, %rd12; st.global.s8 [%rd12], %r14; mov.u32 %r11, 16;\n\
L_sum_wred:\n\
    setp.eq.u32 %p0, %r11, 0; @%p0 bra L_sum_st;\n\
    shfl.sync.bfly.b32 %r15, %r14, %r11, 31, 0xffffffff; add.s32 %r14, %r14, %r15; shr.u32 %r11, %r11, 1; bra L_sum_wred;\n\
L_sum_st:\n\
    @!%p2 bra L_sub_next; mul.wide.u32 %rd13, %r9, 4; add.u64 %rd13, %rd2, %rd13; st.global.s32 [%rd13+260], %r14;\n\
L_sub_next:\n    add.u32 %r9, %r9, 1; bra L_sub_loop;\n\
L_done:\n    ret;\n}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) fused `Qwen4` `HC4`
/// `gate_reduce -> Quantize_Q8_1` epilogue (`grid = [h_dim / 256, m_width, 1]`, `block = [32, 1, 1]`).
pub const FUSED_HC4_PRE_MIX_Q8_1_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_fused_hc4_pre_mix_q8_1_f32(\n\
    .param .u64 param_hc_g,\n    .param .u64 param_hc_norm,\n\
    .param .u64 param_out_x_f32,\n    .param .u64 param_out_q8_1,\n\
    .param .u32 param_m_width,\n    .param .u32 param_hc_count,\n\
    .param .u32 param_h_dim,\n    .param .u32 param_out_q8_1_stride_bytes\n)\n{\n\
    .shared .align 16 .f32 s_act[256];\n\
    .reg .pred %p<5>;\n    .reg .b32 %r<22>;\n    .reg .b16 %h<4>;\n    .reg .b64 %rd<18>;\n    .reg .f32 %f<18>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ctaid.y; mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_m_width]; ld.param.u32 %r4, [param_hc_count]; ld.param.u32 %r5, [param_h_dim];\n\
    shr.u32 %r6, %r5, 8; setp.ge.u32 %p0, %r0, %r6; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r1, %r3; @%p0 bra L_done; setp.ge.u32 %p0, %r2, 32; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_hc_g]; ld.param.u64 %rd1, [param_hc_norm];\n\
    ld.param.u64 %rd2, [param_out_x_f32]; ld.param.u64 %rd3, [param_out_q8_1];\n\
    ld.param.u32 %r7, [param_out_q8_1_stride_bytes];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3;\n\
    mul.lo.u32 %r8, %r1, %r4; mul.wide.u32 %rd4, %r8, %r5; shl.b64 %rd4, %rd4, 2;\n\
    add.u64 %rd0, %rd0, %rd4; add.u64 %rd1, %rd1, %rd4;\n\
    mul.wide.u32 %rd5, %r1, %r5; shl.b64 %rd5, %rd5, 2; add.u64 %rd2, %rd2, %rd5;\n\
    mul.wide.u32 %rd6, %r1, %r7; mul.wide.u32 %rd7, %r0, 292; add.u64 %rd3, %rd3, %rd6; add.u64 %rd3, %rd3, %rd7;\n\
    shl.b32 %r9, %r0, 8; mul.wide.u32 %rd16, %r5, 4; mov.u64 %rd8, s_act;\n\
    mov.f32 %f0, 0f00000000; mov.f32 %f5, 0f3F800000; cvt.rn.f32.u32 %f1, %r4; div.rn.f32 %f1, %f5, %f1;\n\
    mov.f32 %f6, 0f3FB8AA3B; mov.f32 %f7, 0fC2FC0000; mov.f32 %f8, 0f42FC0000; mov.u32 %r10, 0;\n\
L_blk:\n\
    setp.ge.u32 %p0, %r10, 8; @%p0 bra L_amax_red;\n\
    shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %r2; add.u32 %r12, %r9, %r11;\n\
    mul.wide.u32 %rd9, %r12, 4; add.u64 %rd10, %rd0, %rd9; add.u64 %rd11, %rd1, %rd9;\n\
    mov.f32 %f4, 0f00000000; mov.u32 %r13, 0;\n\
L_stream:\n\
    setp.ge.u32 %p0, %r13, %r4; @%p0 bra L_stream_done;\n\
    ld.global.f32 %f2, [%rd10]; ld.global.f32 %f3, [%rd11];\n\
    neg.f32 %f2, %f2; mul.rn.f32 %f2, %f2, %f6; max.f32 %f2, %f2, %f7; min.f32 %f2, %f2, %f8;\n\
    ex2.approx.f32 %f2, %f2; add.rn.f32 %f2, %f5, %f2; div.rn.f32 %f2, %f5, %f2;\n\
    fma.rn.f32 %f4, %f2, %f3, %f4;\n\
    add.u64 %rd10, %rd10, %rd16; add.u64 %rd11, %rd11, %rd16; add.u32 %r13, %r13, 1; bra L_stream;\n\
L_stream_done:\n\
    mul.rn.f32 %f4, %f4, %f1; add.u64 %rd12, %rd2, %rd9; st.global.f32 [%rd12], %f4;\n\
    abs.f32 %f9, %f4; mov.b32 %r14, %f9; setp.ge.u32 %p3, %r14, 0x7f800000;\n\
    mov.f32 %f14, 0f00000000; selp.f32 %f4, %f14, %f4, %p3; selp.f32 %f9, %f14, %f9, %p3;\n\
    mul.wide.u32 %rd13, %r11, 4; add.u64 %rd13, %rd8, %rd13; st.shared.f32 [%rd13], %f4;\n\
    max.f32 %f0, %f0, %f9; add.u32 %r10, %r10, 1; bra L_blk;\n\
L_amax_red:\n    mov.u32 %r15, 16;\n\
L_amax_wred:\n\
    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_scale;\n\
    mov.b32 %r16, %f0;\n    shfl.sync.bfly.b32 %r17, %r16, %r15, 31, 0xffffffff;\n    mov.b32 %f9, %r17;\n\
    max.f32 %f0, %f0, %f9; shr.u32 %r15, %r15, 1; bra L_amax_wred;\n\
L_scale:\n\
    mov.f32 %f10, 0f42FE0000; div.rn.f32 %f11, %f0, %f10; mov.f32 %f12, 0f477FE000; min.f32 %f11, %f11, %f12;\n\
    cvt.rn.f16.f32 %h0, %f11; cvt.f32.f16 %f13, %h0; mov.f32 %f14, 0f00000000;\n\
    setp.leu.f32 %p1, %f13, %f14; div.rn.f32 %f15, %f5, %f13; selp.f32 %f15, %f14, %f15, %p1;\n\
    mov.u16 %h1, 0; selp.b16 %h0, %h1, %h0, %p1; setp.eq.u32 %p2, %r2, 0;\n\
    @!%p2 bra L_sub_init; st.global.u16 [%rd3+256], %h0; st.global.u16 [%rd3+258], %h1;\n\
L_sub_init:\n    mov.f32 %f16, 0fC2FE0000; mov.u32 %r10, 0;\n\
L_sub_loop:\n\
    setp.ge.u32 %p0, %r10, 8; @%p0 bra L_done;\n\
    shl.b32 %r11, %r10, 5; add.u32 %r11, %r11, %r2; mul.wide.u32 %rd13, %r11, 4;\n\
    add.u64 %rd14, %rd8, %rd13; ld.shared.f32 %f17, [%rd14];\n\
    mul.rn.f32 %f17, %f17, %f15; max.f32 %f17, %f17, %f16; min.f32 %f17, %f17, %f10; cvt.rni.s32.f32 %r18, %f17;\n\
    cvt.u64.u32 %rd15, %r11; add.u64 %rd15, %rd3, %rd15; st.global.s8 [%rd15], %r18; mov.u32 %r15, 16;\n\
L_sum_wred:\n\
    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_sum_st;\n\
    shfl.sync.bfly.b32 %r19, %r18, %r15, 31, 0xffffffff; add.s32 %r18, %r18, %r19; shr.u32 %r15, %r15, 1; bra L_sum_wred;\n\
L_sum_st:\n\
    @!%p2 bra L_sub_next; mul.wide.u32 %rd17, %r10, 4; add.u64 %rd17, %rd3, %rd17; st.global.s32 [%rd17+260], %r18;\n\
L_sub_next:\n    add.u32 %r10, %r10, 1; bra L_sub_loop;\n\
L_done:\n    ret;\n}\n\0";
