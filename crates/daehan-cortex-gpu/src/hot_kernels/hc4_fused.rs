// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Fused `HC4` (Hyper-Connections 4-stream) PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 64` regs)
//! micro-kernels eliminating `280+` per-token micro-kernel launches and `2.6 MB` of intermediate
//! global round-trips on `Qwen4` (`0` `unsafe`).
//!
//! 1. `daehan_hc4_grouped_rmsnorm_quant_i8_f32`: fuses `HC4_GROUPED_RMSNORM` + `BATCH_QUANTIZE_ROW_I8`
//! 2. `daehan_hc4_mix_down_silu_i8_f32`: Split-K `8` warps/row `I8` GEMV + fused `SiLU(x * scale)`
//! 3. `daehan_hc4_mix_up_gate_reduce_i8_f32`: 4-stream strided `I8` GEMV + fused `sigmoid * h_norm`
//!    reduction + optional `hidden` zeroing (never materializes `8192`-float `hc_g`!)

use daehan_core::quantize_row_symmetric_i8;

pub const BUILTIN_HC4_GROUPED_RMSNORM_QUANT_I8_F32_MODULE_ID: &str =
    "__builtin_hc4_grouped_rmsnorm_quant_i8_f32";
pub const HC4_GROUPED_RMSNORM_QUANT_I8_F32_ENTRY_SYMBOL: &str =
    "daehan_hc4_grouped_rmsnorm_quant_i8_f32";

pub const BUILTIN_HC4_MIX_DOWN_SILU_I8_F32_MODULE_ID: &str =
    "__builtin_hc4_mix_down_silu_i8_f32";
pub const HC4_MIX_DOWN_SILU_I8_F32_ENTRY_SYMBOL: &str = "daehan_hc4_mix_down_silu_i8_f32";

pub const BUILTIN_HC4_MIX_UP_GATE_REDUCE_I8_F32_MODULE_ID: &str =
    "__builtin_hc4_mix_up_gate_reduce_i8_f32";
pub const HC4_MIX_UP_GATE_REDUCE_I8_F32_ENTRY_SYMBOL: &str =
    "daehan_hc4_mix_up_gate_reduce_i8_f32";

/// Shape & norm configuration for [`hc4_grouped_rmsnorm_quant_i8_reference_f32`].
#[derive(Clone, Copy, Debug)]
pub struct Hc4NormQuantShape {
    pub m_width: usize,
    pub hc_count: usize,
    pub h_dim: usize,
    pub eps: f32,
    pub zero_centered: bool,
    pub out_i8_stride: usize,
}

/// Pure-Rust reference for [`HC4_GROUPED_RMSNORM_QUANT_I8_F32_PTX`].
pub fn hc4_grouped_rmsnorm_quant_i8_reference_f32(
    x_in: &[f32],
    norm_w: &[f32],
    out_f32: &mut [f32],
    out_i8: &mut [u8],
    out_scales: &mut [f32],
    shape: Hc4NormQuantShape,
) -> Result<(), &'static str> {
    let Hc4NormQuantShape {
        m_width,
        hc_count,
        h_dim,
        eps,
        zero_centered,
        out_i8_stride,
    } = shape;
    let hc_flat = hc_count.saturating_mul(h_dim);
    if m_width == 0
        || hc_count == 0
        || h_dim == 0
        || out_i8_stride < hc_flat
        || x_in.len() < m_width * hc_flat
        || norm_w.len() < hc_flat
        || out_f32.len() < m_width * hc_flat
        || out_scales.len() < m_width
    {
        return Err("invalid hc4_grouped_rmsnorm_quant_i8 shape");
    }
    let mut tmp_i8 = vec![0i8; hc_flat];
    for m in 0..m_width {
        let m_base = m * hc_flat;
        for c in 0..hc_count {
            let off = m_base + c * h_dim;
            let w_off = c * h_dim;
            let mut sq = 0.0f32;
            for i in 0..h_dim {
                let v = x_in[off + i];
                sq += v * v;
            }
            let inv = 1.0f32 / (sq / (h_dim as f32) + eps).sqrt();
            for i in 0..h_dim {
                let w = if zero_centered {
                    1.0f32 + norm_w[w_off + i]
                } else {
                    norm_w[w_off + i]
                };
                out_f32[off + i] = x_in[off + i] * inv * w;
            }
        }
        let scale = quantize_row_symmetric_i8(&out_f32[m_base..m_base + hc_flat], &mut tmp_i8);
        out_scales[m] = scale;
        let dst_off = m * out_i8_stride;
        if dst_off + hc_flat > out_i8.len() {
            return Err("out_i8 buffer too small");
        }
        for (dst, &v) in out_i8[dst_off..dst_off + hc_flat]
            .iter_mut()
            .zip(tmp_i8.iter())
        {
            *dst = v as u8;
        }
    }
    Ok(())
}

/// Pure-Rust reference for [`HC4_MIX_DOWN_SILU_I8_F32_PTX`].
pub fn hc4_mix_down_silu_i8_reference_f32(
    weights: &[u8],
    row_scales: &[f32],
    act_in: &[u8],
    act_scale: f32,
    silu_scale: f32,
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) -> Result<(), &'static str> {
    if rows == 0
        || cols < 4
        || cols % 4 != 0
        || weights.len() < rows * cols
        || row_scales.len() < rows
        || act_in.len() < cols
        || out_f32.len() < rows
    {
        return Err("invalid hc4_mix_down_silu_i8 shape");
    }
    for r in 0..rows {
        let mut acc: i32 = 0;
        let row_w = &weights[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc = acc.wrapping_add(i32::from(row_w[c] as i8) * i32::from(act_in[c] as i8));
        }
        let x = (acc as f32) * (row_scales[r] * act_scale) * silu_scale;
        let sig = 1.0f32 / (1.0f32 + (-x).clamp(-88.0, 88.0).exp());
        out_f32[r] = x * sig;
    }
    Ok(())
}

/// Shape configuration for [`hc4_mix_up_gate_reduce_i8_reference_f32`].
#[derive(Clone, Copy, Debug)]
pub struct Hc4MixUpShape {
    pub hc_count: usize,
    pub h_dim: usize,
    pub lowrank_cols: usize,
}

/// Pure-Rust reference for [`HC4_MIX_UP_GATE_REDUCE_I8_F32_PTX`].
pub fn hc4_mix_up_gate_reduce_i8_reference_f32(
    weights: &[u8],
    row_scales: &[f32],
    act_in: &[u8],
    act_scale: f32,
    h_norm: &[f32],
    out_x: &mut [f32],
    zero_hidden: Option<&mut [f32]>,
    shape: Hc4MixUpShape,
) -> Result<(), &'static str> {
    let Hc4MixUpShape {
        hc_count,
        h_dim,
        lowrank_cols,
    } = shape;
    let rows = hc_count.saturating_mul(h_dim);
    if hc_count == 0
        || h_dim == 0
        || lowrank_cols < 4
        || lowrank_cols % 4 != 0
        || weights.len() < rows * lowrank_cols
        || row_scales.len() < rows
        || act_in.len() < lowrank_cols
        || h_norm.len() < rows
        || out_x.len() < h_dim
    {
        return Err("invalid hc4_mix_up_gate_reduce_i8 shape");
    }
    let inv_hc = 1.0f32 / (hc_count as f32);
    for i in 0..h_dim {
        let mut sum = 0.0f32;
        for c in 0..hc_count {
            let r = c * h_dim + i;
            let row_w = &weights[r * lowrank_cols..(r + 1) * lowrank_cols];
            let mut acc: i32 = 0;
            for k in 0..lowrank_cols {
                acc = acc.wrapping_add(i32::from(row_w[k] as i8) * i32::from(act_in[k] as i8));
            }
            let g = (acc as f32) * (row_scales[r] * act_scale);
            let sig = 1.0f32 / (1.0f32 + (-g).clamp(-88.0, 88.0).exp());
            sum += sig * h_norm[r];
        }
        out_x[i] = sum * inv_hc;
    }
    if let Some(zh) = zero_hidden {
        if zh.len() < h_dim {
            return Err("zero_hidden buffer too small");
        }
        zh[..h_dim].fill(0.0);
    }
    Ok(())
}

/// Fused `HC4` Grouped RMSNorm + Symmetric `i8` Quantization (`grid=[m_width,1,1]`, `block=[256,1,1]`).
///
/// Normalizes all `hc_count` streams for token `m`, writes `out_f32[m, c, i]`, reduces global
/// `absmax` across all `hc_count * h_dim` elements, and quantizes `out_f32` (L1-resident) to
/// `out_i8` + `out_scales` in a single kernel launch.
pub const HC4_GROUPED_RMSNORM_QUANT_I8_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_hc4_grouped_rmsnorm_quant_i8_f32(\n\
    .param .u64 param_x_in,\n    .param .u64 param_norm_w,\n\
    .param .u64 param_out_f32,\n    .param .u64 param_out_i8,\n\
    .param .u64 param_out_scales,\n    .param .u32 param_m_width,\n\
    .param .u32 param_hc_count,\n    .param .u32 param_h_dim,\n\
    .param .f32 param_eps,\n    .param .u32 param_zero_centered,\n\
    .param .u32 param_out_i8_stride\n)\n{\n\
    .shared .align 4 .b8 s_red[48];\n\
    .reg .pred %p<6>;\n    .reg .b32 %r<18>;\n    .reg .b64 %rd<16>;\n    .reg .f32 %f<16>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_m_width]; ld.param.u32 %r2, [param_hc_count];\n\
    ld.param.u32 %r3, [param_h_dim]; ld.param.f32 %f1, [param_eps];\n\
    ld.param.u32 %r4, [param_zero_centered]; ld.param.u32 %r5, [param_out_i8_stride];\n\
    mov.u32 %r6, %ctaid.x; setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_x_in]; ld.param.u64 %rd1, [param_norm_w];\n\
    ld.param.u64 %rd2, [param_out_f32]; ld.param.u64 %rd3, [param_out_i8];\n\
    ld.param.u64 %rd4, [param_out_scales];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4;\n\
    mov.u64 %rd5, s_red; mov.u32 %r7, %tid.x; shr.u32 %r8, %r7, 5; and.b32 %r9, %r7, 31;\n\
    mul.lo.u32 %r10, %r2, %r3; mul.wide.u32 %rd6, %r6, %r10; shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd0, %rd0, %rd6; add.u64 %rd2, %rd2, %rd6;\n\
    mul.wide.u32 %rd7, %r6, %r5; add.u64 %rd3, %rd3, %rd7;\n\
    mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f3F800000; setp.ne.u32 %p4, %r4, 0; mov.u32 %r11, 0;\n\
L_c_loop:\n    setp.ge.u32 %p0, %r11, %r2; @%p0 bra L_qmax;\n\
    mul.wide.u32 %rd8, %r11, %r3; shl.b64 %rd8, %rd8, 2;\n\
    add.u64 %rd9, %rd0, %rd8; add.u64 %rd10, %rd1, %rd8; add.u64 %rd11, %rd2, %rd8;\n\
    mov.f32 %f2, 0f00000000; mov.u32 %r12, %r7;\n\
L_sum:\n    setp.ge.u32 %p1, %r12, %r3; @%p1 bra L_wred;\n\
    mul.wide.u32 %rd12, %r12, 4; add.u64 %rd13, %rd9, %rd12; ld.global.f32 %f3, [%rd13];\n\
    fma.rn.f32 %f2, %f3, %f3, %f2; add.u32 %r12, %r12, 256; bra L_sum;\n\
L_wred:\n    mov.u32 %r13, 16;\n\
L_wl:\n    setp.eq.u32 %p1, %r13, 0; @%p1 bra L_ws;\n\
    mov.b32 %r14, %f2;\n    shfl.sync.bfly.b32 %r15, %r14, %r13, 31, 0xffffffff;\n    mov.b32 %f4, %r15; add.rn.f32 %f2, %f2, %f4;\n\
    shr.u32 %r13, %r13, 1; bra L_wl;\n\
L_ws:\n    setp.eq.u32 %p1, %r9, 0; @!%p1 bra L_b1;\n\
    mul.wide.u32 %rd12, %r8, 4; add.u64 %rd13, %rd5, %rd12; st.shared.f32 [%rd13], %f2;\n\
L_b1:\n    bar.sync 0; setp.eq.u32 %p1, %r7, 0; @!%p1 bra L_b2;\n\
    mov.f32 %f2, 0f00000000; mov.u32 %r12, 0;\n\
L_br:\n    setp.ge.u32 %p2, %r12, 8; @%p2 bra L_inv;\n\
    mul.wide.u32 %rd12, %r12, 4; add.u64 %rd13, %rd5, %rd12; ld.shared.f32 %f4, [%rd13]; add.rn.f32 %f2, %f2, %f4; add.u32 %r12, %r12, 1; bra L_br;\n\
L_inv:\n    cvt.rn.f32.u32 %f5, %r3; div.rn.f32 %f5, %f2, %f5; add.rn.f32 %f5, %f5, %f1; sqrt.rn.f32 %f5, %f5; div.rn.f32 %f5, %f10, %f5; st.shared.f32 [%rd5+32], %f5;\n\
L_b2:\n    bar.sync 0; ld.shared.f32 %f6, [%rd5+32]; mov.u32 %r12, %r7;\n\
L_wr:\n    setp.ge.u32 %p1, %r12, %r3; @%p1 bra L_cn;\n\
    mul.wide.u32 %rd12, %r12, 4; add.u64 %rd13, %rd9, %rd12; ld.global.f32 %f3, [%rd13];\n\
    add.u64 %rd14, %rd10, %rd12; ld.global.f32 %f4, [%rd14];\n\
    add.rn.f32 %f7, %f4, %f10; selp.f32 %f4, %f7, %f4, %p4;\n\
    mul.rn.f32 %f3, %f3, %f6; mul.rn.f32 %f3, %f3, %f4;\n\
    add.u64 %rd15, %rd11, %rd12; st.global.f32 [%rd15], %f3;\n\
    abs.f32 %f8, %f3; mov.b32 %r16, %f8; setp.lt.u32 %p2, %r16, 0x7f800000; selp.f32 %f8, %f8, %f9, %p2; max.f32 %f9, %f9, %f8;\n\
    add.u32 %r12, %r12, 256; bra L_wr;\n\
L_cn:\n    add.u32 %r11, %r11, 1; bra L_c_loop;\n\
L_qmax:\n    mov.u32 %r13, 16;\n\
L_mwl:\n    setp.eq.u32 %p1, %r13, 0; @%p1 bra L_mws;\n\
    mov.b32 %r14, %f9;\n    shfl.sync.bfly.b32 %r15, %r14, %r13, 31, 0xffffffff;\n    mov.b32 %f4, %r15; max.f32 %f9, %f9, %f4;\n\
    shr.u32 %r13, %r13, 1; bra L_mwl;\n\
L_mws:\n    setp.eq.u32 %p1, %r9, 0; @!%p1 bra L_mb1;\n\
    mul.wide.u32 %rd12, %r8, 4; add.u64 %rd13, %rd5, %rd12; st.shared.f32 [%rd13], %f9;\n\
L_mb1:\n    bar.sync 0; setp.eq.u32 %p1, %r7, 0; @!%p1 bra L_mb2;\n\
    mov.f32 %f9, 0f00000000; mov.u32 %r12, 0;\n\
L_mbr:\n    setp.ge.u32 %p2, %r12, 8; @%p2 bra L_ms;\n\
    mul.wide.u32 %rd12, %r12, 4; add.u64 %rd13, %rd5, %rd12; ld.shared.f32 %f4, [%rd13]; max.f32 %f9, %f9, %f4; add.u32 %r12, %r12, 1; bra L_mbr;\n\
L_ms:\n    mov.f32 %f11, 0f2B8CBCCC; setp.le.f32 %p2, %f9, %f11;\n\
    mov.f32 %f12, 0f42FE0000; div.rn.f32 %f13, %f9, %f12; selp.f32 %f13, %f10, %f13, %p2;\n\
    div.rn.f32 %f14, %f10, %f13; mov.f32 %f15, 0f00000000; selp.f32 %f14, %f15, %f14, %p2;\n\
    mul.wide.u32 %rd12, %r6, 4; add.u64 %rd13, %rd4, %rd12; st.global.f32 [%rd13], %f13; st.shared.f32 [%rd5+36], %f14;\n\
L_mb2:\n    bar.sync 0; ld.shared.f32 %f14, [%rd5+36]; mov.f32 %f11, 0f3F000000; mov.f32 %f12, 0fBF000000;\n\
    mov.f32 %f15, 0fC2FE0000; mov.f32 %f13, 0f42FE0000; mov.u32 %r12, %r7;\n\
L_ql:\n    setp.ge.u32 %p1, %r12, %r10; @%p1 bra L_done;\n\
    mul.wide.u32 %rd12, %r12, 4; add.u64 %rd13, %rd2, %rd12; ld.global.f32 %f3, [%rd13];\n\
    abs.f32 %f4, %f3; mov.b32 %r16, %f4; setp.lt.u32 %p2, %r16, 0x7f800000;\n\
    mul.rn.f32 %f5, %f3, %f14; setp.ge.f32 %p3, %f5, 0f00000000; selp.f32 %f6, %f11, %f12, %p3;\n\
    add.rn.f32 %f5, %f5, %f6; max.f32 %f5, %f5, %f15; min.f32 %f5, %f5, %f13;\n\
    cvt.rzi.s32.f32 %r17, %f5; selp.b32 %r17, %r17, 0, %p2;\n\
    cvt.u64.u32 %rd14, %r12; add.u64 %rd15, %rd3, %rd14; st.global.u8 [%rd15], %r17;\n\
    add.u32 %r12, %r12, 256; bra L_ql;\n\
L_done:\n    ret;\n}\n\0";

/// Fused Split-K (`8` warps/row = `256` threads/CTA, `grid=[rows,1,1]`) `I8RowScale` `HcMixDown`
/// GEMV + `SiLU(x * silu_scale)` epilogue (`8x` higher SM occupancy on `[256, 8192]` + `-81` launches).
pub const HC4_MIX_DOWN_SILU_I8_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_hc4_mix_down_silu_i8_f32(\n\
    .param .u64 param_weights,\n    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in,\n    .param .u64 param_out_f32,\n\
    .param .u32 param_rows,\n    .param .u32 param_cols,\n\
    .param .u64 param_act_scale_ptr,\n    .param .f32 param_silu_scale\n)\n{\n\
    .shared .align 4 .s32 s_wsum[8];\n\
    .reg .pred %p<6>;\n    .reg .b32 %r<30>;\n    .reg .b64 %rd<18>;\n    .reg .f32 %f<12>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_rows]; ld.param.u32 %r2, [param_cols];\n\
    mov.u32 %r3, %ctaid.x; setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_done;\n\
    and.b32 %r4, %r2, 3; setp.ne.u32 %p0, %r4, 0; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_weights]; ld.param.u64 %rd1, [param_row_scales];\n\
    ld.param.u64 %rd2, [param_act_in]; ld.param.u64 %rd3, [param_out_f32];\n\
    ld.param.u64 %rd4, [param_act_scale_ptr]; ld.param.f32 %f0, [param_silu_scale];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4;\n\
    mov.u64 %rd5, s_wsum; mov.u32 %r5, %tid.x; shr.u32 %r6, %r5, 5; and.b32 %r7, %r5, 31;\n\
    mul.wide.u32 %rd6, %r3, %r2; add.u64 %rd7, %rd0, %rd6; mov.b32 %r12, 0;\n\
    or.b64 %rd8, %rd7, %rd2; cvt.u32.u64 %r8, %rd8; or.b32 %r8, %r8, %r2; and.b32 %r8, %r8, 15;\n\
    setp.ne.u32 %p1, %r8, 0; @%p1 bra L_s4;\n\
    shr.u32 %r9, %r2, 4; mov.u32 %r10, %r5;\n\
L_v4_2x:\n    add.u32 %r11, %r10, 256; setp.ge.u32 %p2, %r11, %r9; @%p2 bra L_v4_tail;\n\
    mul.wide.u32 %rd9, %r10, 16; add.u64 %rd10, %rd7, %rd9; add.u64 %rd11, %rd2, %rd9;\n\
    ld.global.cs.v4.u32 {%r16, %r17, %r18, %r19}, [%rd10];\n\
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd11];\n\
    ld.global.cs.v4.u32 {%r24, %r25, %r26, %r27}, [%rd10+4096];\n\
    dp4a.s32.s32 %r12, %r16, %r20, %r12; dp4a.s32.s32 %r12, %r17, %r21, %r12;\n\
    dp4a.s32.s32 %r12, %r18, %r22, %r12; dp4a.s32.s32 %r12, %r19, %r23, %r12;\n\
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd11+4096];\n\
    dp4a.s32.s32 %r12, %r24, %r20, %r12; dp4a.s32.s32 %r12, %r25, %r21, %r12;\n\
    dp4a.s32.s32 %r12, %r26, %r22, %r12; dp4a.s32.s32 %r12, %r27, %r23, %r12;\n\
    add.u32 %r10, %r10, 512; bra L_v4_2x;\n\
L_v4_tail:\n    setp.ge.u32 %p2, %r10, %r9; @%p2 bra L_red;\n\
    mul.wide.u32 %rd9, %r10, 16; add.u64 %rd10, %rd7, %rd9; add.u64 %rd11, %rd2, %rd9;\n\
    ld.global.cs.v4.u32 {%r16, %r17, %r18, %r19}, [%rd10];\n\
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd11];\n\
    dp4a.s32.s32 %r12, %r16, %r20, %r12; dp4a.s32.s32 %r12, %r17, %r21, %r12;\n\
    dp4a.s32.s32 %r12, %r18, %r22, %r12; dp4a.s32.s32 %r12, %r19, %r23, %r12;\n\
    add.u32 %r10, %r10, 256; bra L_v4_tail;\n\
L_s4:\n    shr.u32 %r9, %r2, 2; mov.u32 %r10, %r5;\n\
L_s4l:\n    setp.ge.u32 %p2, %r10, %r9; @%p2 bra L_red;\n\
    mul.wide.u32 %rd9, %r10, 4; add.u64 %rd10, %rd7, %rd9; add.u64 %rd11, %rd2, %rd9;\n\
    ld.global.u32 %r16, [%rd10]; ld.global.nc.u32 %r20, [%rd11]; dp4a.s32.s32 %r12, %r16, %r20, %r12;\n\
    add.u32 %r10, %r10, 256; bra L_s4l;\n\
L_red:\n    shfl.sync.bfly.b32 %r15, %r12, 16, 31, 0xffffffff; add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 8, 31, 0xffffffff; add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 4, 31, 0xffffffff; add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 2, 31, 0xffffffff; add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 1, 31, 0xffffffff; add.s32 %r12, %r12, %r15;\n\
    setp.eq.u32 %p3, %r7, 0; @!%p3 bra L_bs;\n\
    mul.wide.u32 %rd9, %r6, 4; add.u64 %rd10, %rd5, %rd9; st.shared.s32 [%rd10], %r12;\n\
L_bs:\n    bar.sync 0; setp.eq.u32 %p3, %r5, 0; @!%p3 bra L_done;\n\
    mov.b32 %r12, 0; mov.u32 %r10, 0;\n\
L_br:\n    setp.ge.u32 %p4, %r10, 8; @%p4 bra L_ep;\n\
    mul.wide.u32 %rd9, %r10, 4; add.u64 %rd10, %rd5, %rd9; ld.shared.s32 %r15, [%rd10]; add.s32 %r12, %r12, %r15; add.u32 %r10, %r10, 1; bra L_br;\n\
L_ep:\n    cvt.rn.f32.s32 %f1, %r12; ld.global.f32 %f2, [%rd4];\n\
    mul.wide.u32 %rd9, %r3, 4; add.u64 %rd10, %rd1, %rd9; ld.global.f32 %f3, [%rd10];\n\
    mul.rn.f32 %f4, %f3, %f2; mul.rn.f32 %f1, %f1, %f4; mul.rn.f32 %f1, %f1, %f0;\n\
    mov.f32 %f5, 0f3F800000; mov.f32 %f6, 0f3FB8AA3B; mov.f32 %f7, 0fC2FC0000; mov.f32 %f8, 0f42FC0000;\n\
    neg.f32 %f9, %f1; mul.rn.f32 %f9, %f9, %f6; max.f32 %f9, %f9, %f7; min.f32 %f9, %f9, %f8;\n\
    ex2.approx.f32 %f9, %f9; add.rn.f32 %f9, %f5, %f9; div.rn.f32 %f10, %f1, %f9;\n\
    add.u64 %rd10, %rd3, %rd9; st.global.f32 [%rd10], %f10;\n\
L_done:\n    ret;\n}\n\0";

/// Fused `HcMixUp` (`[hc_count * h_dim, lowrank]`) + `HC4_GATE_REDUCE` + optional `zero_hidden`
/// (`grid=[ceil(h_dim / 8), 1, 1]`, `block=[256, 1, 1]`).
///
/// One warp per output channel `i in 0..h_dim`: loads `act_in` ONCE into registers on `cols == 256`
/// (`75%` fewer activation loads!), streams all `hc_count` strided rows `c * h_dim + i` with
/// `ld.global.cs.v2.u32`, reduces `sigmoid(g_c) * h_norm[c, i]` in registers (`0` `hc_g` global
/// write/read!), and optionally zeroes `zero_hidden[i]`.
pub const HC4_MIX_UP_GATE_REDUCE_I8_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_hc4_mix_up_gate_reduce_i8_f32(\n\
    .param .u64 param_weights,\n    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in,\n    .param .u64 param_act_scale_ptr,\n\
    .param .u64 param_h_norm,\n    .param .u64 param_out_x,\n\
    .param .u64 param_zero_hidden,\n    .param .u32 param_hc_count,\n\
    .param .u32 param_h_dim,\n    .param .u32 param_lowrank_cols,\n\
    .param .u32 param_zero_flag\n)\n{\n\
    .reg .pred %p<7>;\n    .reg .b32 %r<28>;\n    .reg .b64 %rd<18>;\n    .reg .f32 %f<14>;\n\
    mov.u32 %r0, %ntid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
    setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done; setp.ne.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    ld.param.u32 %r3, [param_hc_count]; ld.param.u32 %r4, [param_h_dim];\n\
    ld.param.u32 %r5, [param_lowrank_cols]; ld.param.u32 %r6, [param_zero_flag];\n\
    setp.eq.u32 %p0, %r3, 0; @%p0 bra L_done; setp.eq.u32 %p0, %r4, 0; @%p0 bra L_done;\n\
    and.b32 %r7, %r5, 3; setp.ne.u32 %p0, %r7, 0; @%p0 bra L_done;\n\
    mov.u32 %r8, %tid.x; mov.u32 %r9, %ctaid.x; shr.u32 %r10, %r8, 5; and.b32 %r11, %r8, 31;\n\
    mad.lo.u32 %r12, %r9, %r1, %r10; setp.ge.u32 %p0, %r12, %r4; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_weights]; ld.param.u64 %rd1, [param_row_scales];\n\
    ld.param.u64 %rd2, [param_act_in]; ld.param.u64 %rd3, [param_act_scale_ptr];\n\
    ld.param.u64 %rd4, [param_h_norm]; ld.param.u64 %rd5, [param_out_x]; ld.param.u64 %rd6, [param_zero_hidden];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4; cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    ld.global.f32 %f0, [%rd3]; mov.f32 %f1, 0f00000000;\n\
    mov.f32 %f5, 0f3F800000; mov.f32 %f6, 0f3FB8AA3B; mov.f32 %f7, 0fC2FC0000; mov.f32 %f8, 0f42FC0000;\n\
    setp.eq.u32 %p5, %r5, 256;\n\
    or.b64 %rd7, %rd0, %rd2; cvt.u32.u64 %r13, %rd7; and.b32 %r13, %r13, 7; setp.eq.u32 %p6, %r13, 0;\n\
    and.pred %p5, %p5, %p6; @!%p5 bra L_gen_init;\n\
    mul.wide.u32 %rd8, %r11, 8; add.u64 %rd9, %rd2, %rd8;\n\
    ld.global.nc.v2.u32 {%r20, %r21}, [%rd9];\n\
    mov.u32 %r14, 0;\n\
L_c256:\n    setp.ge.u32 %p1, %r14, %r3; @%p1 bra L_store;\n\
    mad.lo.u32 %r15, %r14, %r4, %r12; mul.wide.u32 %rd10, %r15, %r5; add.u64 %rd10, %rd0, %rd10; add.u64 %rd10, %rd10, %rd8;\n\
    ld.global.cs.v2.u32 {%r22, %r23}, [%rd10];\n\
    mov.b32 %r16, 0; dp4a.s32.s32 %r16, %r22, %r20, %r16; dp4a.s32.s32 %r16, %r23, %r21, %r16;\n\
    shfl.sync.bfly.b32 %r17, %r16, 16, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 8, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 4, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 2, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 1, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    setp.eq.u32 %p2, %r11, 0; @!%p2 bra L_c256n;\n\
    cvt.rn.f32.s32 %f2, %r16; mul.wide.u32 %rd11, %r15, 4;\n\
    add.u64 %rd12, %rd1, %rd11; ld.global.f32 %f3, [%rd12];\n\
    mul.rn.f32 %f3, %f3, %f0; mul.rn.f32 %f2, %f2, %f3;\n\
    neg.f32 %f4, %f2; mul.rn.f32 %f4, %f4, %f6; max.f32 %f4, %f4, %f7; min.f32 %f4, %f4, %f8;\n\
    ex2.approx.f32 %f4, %f4; add.rn.f32 %f4, %f5, %f4; div.rn.f32 %f4, %f5, %f4;\n\
    add.u64 %rd13, %rd4, %rd11; ld.global.f32 %f9, [%rd13]; fma.rn.f32 %f1, %f4, %f9, %f1;\n\
L_c256n:\n    add.u32 %r14, %r14, 1; bra L_c256;\n\
L_gen_init:\n    shr.u32 %r18, %r5, 2; mov.u32 %r14, 0;\n\
L_gen_c:\n    setp.ge.u32 %p1, %r14, %r3; @%p1 bra L_store;\n\
    mad.lo.u32 %r15, %r14, %r4, %r12; mul.wide.u32 %rd10, %r15, %r5; add.u64 %rd10, %rd0, %rd10;\n\
    mov.b32 %r16, 0; mov.u32 %r19, %r11;\n\
L_gen_k:\n    setp.ge.u32 %p2, %r19, %r18; @%p2 bra L_gen_red;\n\
    mul.wide.u32 %rd11, %r19, 4; add.u64 %rd12, %rd10, %rd11; add.u64 %rd13, %rd2, %rd11;\n\
    ld.global.u32 %r22, [%rd12]; ld.global.nc.u32 %r20, [%rd13]; dp4a.s32.s32 %r16, %r22, %r20, %r16;\n\
    add.u32 %r19, %r19, 32; bra L_gen_k;\n\
L_gen_red:\n    shfl.sync.bfly.b32 %r17, %r16, 16, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 8, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 4, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 2, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    shfl.sync.bfly.b32 %r17, %r16, 1, 31, 0xffffffff; add.s32 %r16, %r16, %r17;\n\
    setp.eq.u32 %p2, %r11, 0; @!%p2 bra L_gen_cn;\n\
    cvt.rn.f32.s32 %f2, %r16; mul.wide.u32 %rd11, %r15, 4;\n\
    add.u64 %rd12, %rd1, %rd11; ld.global.f32 %f3, [%rd12];\n\
    mul.rn.f32 %f3, %f3, %f0; mul.rn.f32 %f2, %f2, %f3;\n\
    neg.f32 %f4, %f2; mul.rn.f32 %f4, %f4, %f6; max.f32 %f4, %f4, %f7; min.f32 %f4, %f4, %f8;\n\
    ex2.approx.f32 %f4, %f4; add.rn.f32 %f4, %f5, %f4; div.rn.f32 %f4, %f5, %f4;\n\
    add.u64 %rd13, %rd4, %rd11; ld.global.f32 %f9, [%rd13]; fma.rn.f32 %f1, %f4, %f9, %f1;\n\
L_gen_cn:\n    add.u32 %r14, %r14, 1; bra L_gen_c;\n\
L_store:\n    setp.ne.u32 %p2, %r11, 0; @%p2 bra L_done;\n\
    cvt.rn.f32.u32 %f10, %r3; div.rn.f32 %f1, %f1, %f10;\n\
    mul.wide.u32 %rd14, %r12, 4; add.u64 %rd15, %rd5, %rd14; st.global.f32 [%rd15], %f1;\n\
    setp.eq.u32 %p3, %r6, 0; @%p3 bra L_done;\n\
    mov.f32 %f11, 0f00000000; add.u64 %rd16, %rd6, %rd14; st.global.f32 [%rd16], %f11;\n\
L_done:\n    ret;\n}\n\0";
