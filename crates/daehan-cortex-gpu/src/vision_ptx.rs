// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Dedicated zero-spill (`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`) PTX 7.0 (`sm_80+`) kernels
//! for GPU-resident batched `27L ViT` + `2x2` `PatchMerger` execution (`0` `unsafe`):
//! - [`BUILTIN_VIS_GELU_TANH_F32_MODULE_ID`] (`daehan_vis_gelu_tanh_inplace_f32`): unary PyTorch
//!   tanh-GELU with `|x| > 10` saturation guard (retires `ones_off` + `GeGLU` workaround).
//! - [`BUILTIN_VIS_GELU_ERF_F32_MODULE_ID`] (`daehan_vis_gelu_erf_inplace_f32`): unary exact
//!   erf-GELU via Abramowitz-Stegun 7.1.26 (`<= 2.2e-7`, `|x| > 10` saturation guard; retires
//!   `PatchMerger` host download/upload roundtrip).
//! - [`BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID`] (`daehan_vis_bias_add_2d_f32`): single-launch
//!   2D row-broadcast bias addition `out[r, c] += bias[c]` (retires per-row residual add loop).

use daehan_core::vision::{gelu_exact_f32, gelu_pytorch_tanh_f32};

/// Built-in module ID for [`VIS_GELU_TANH_F32_PTX`].
pub const BUILTIN_VIS_GELU_TANH_F32_MODULE_ID: &str = "__builtin_vis_gelu_tanh_f32";
/// Entry symbol inside [`VIS_GELU_TANH_F32_PTX`].
pub const VIS_GELU_TANH_F32_ENTRY_SYMBOL: &str = "daehan_vis_gelu_tanh_inplace_f32";

/// Built-in module ID for [`VIS_GELU_ERF_F32_PTX`].
pub const BUILTIN_VIS_GELU_ERF_F32_MODULE_ID: &str = "__builtin_vis_gelu_erf_f32";
/// Entry symbol inside [`VIS_GELU_ERF_F32_PTX`].
pub const VIS_GELU_ERF_F32_ENTRY_SYMBOL: &str = "daehan_vis_gelu_erf_inplace_f32";

/// Built-in module ID for [`VIS_BIAS_ADD_2D_F32_PTX`].
pub const BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID: &str = "__builtin_vis_bias_add_2d_f32";
/// Entry symbol inside [`VIS_BIAS_ADD_2D_F32_PTX`].
pub const VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL: &str = "daehan_vis_bias_add_2d_f32";

/// Null-terminated PTX 7.0 (`sm_80+`) unary in-place PyTorch tanh-GELU kernel (`0` local spill).
///
/// Computes `data[i] = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` with explicit
/// saturation guards (`x > 10.0 => x`, `x < -10.0 => 0.0`) so `x^3` never overflows `f32`.
pub const VIS_GELU_TANH_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_vis_gelu_tanh_inplace_f32(\n\
    .param .u64 param_data,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<7>;\n\
    .reg .b64 %rd<7>;\n\
    .reg .f32 %f<12>;\n\
\n\
    ld.param.u32 %r0, [param_len];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r4, %nctaid.x;\n\
    mad.lo.u32 %r5, %r1, %r2, %r3;\n\
    mul.lo.u32 %r6, %r4, %r2;\n\
\n\
    ld.param.u64 %rd0, [param_data];\n\
    cvta.to.global.u64 %rd1, %rd0;\n\
    cvt.u64.u32 %rd2, %r0;\n\
    cvt.u64.u32 %rd3, %r5;\n\
    cvt.u64.u32 %rd4, %r6;\n\
\n\
    mov.f32 %f2, 0f3F800000;\n\
    mov.f32 %f3, 0f3D372713;\n\
    mov.f32 %f4, 0f3F4C422A;\n\
    mov.f32 %f5, 0fC038AA3B;\n\
    mov.f32 %f6, 0fC2FC0000;\n\
    mov.f32 %f7, 0f42FC0000;\n\
    mov.f32 %f8, 0f41200000;\n\
    mov.f32 %f9, 0fC1200000;\n\
\n\
L_loop:\n\
    setp.ge.u64 %p0, %rd3, %rd2;\n\
    @%p0 bra L_done;\n\
    shl.b64 %rd5, %rd3, 2;\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    ld.global.f32 %f0, [%rd6];\n\
\n\
    setp.gt.f32 %p1, %f0, %f8;\n\
    @%p1 bra L_sat_pos;\n\
    setp.lt.f32 %p2, %f0, %f9;\n\
    @%p2 bra L_sat_neg;\n\
\n\
    mul.rn.f32 %f10, %f0, %f0;\n\
    mul.rn.f32 %f10, %f10, %f0;\n\
    fma.rn.f32 %f10, %f3, %f10, %f0;\n\
    mul.rn.f32 %f10, %f4, %f10;\n\
    mul.rn.f32 %f10, %f10, %f5;\n\
    max.f32 %f10, %f10, %f6;\n\
    min.f32 %f10, %f10, %f7;\n\
    ex2.approx.f32 %f11, %f10;\n\
    add.rn.f32 %f11, %f2, %f11;\n\
    div.rn.f32 %f1, %f0, %f11;\n\
    bra L_store;\n\
\n\
L_sat_pos:\n\
    mov.f32 %f1, %f0;\n\
    bra L_store;\n\
\n\
L_sat_neg:\n\
    mov.f32 %f1, 0f00000000;\n\
\n\
L_store:\n\
    st.global.f32 [%rd6], %f1;\n\
    add.u64 %rd3, %rd3, %rd4;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) unary in-place exact erf-GELU kernel (`0` local spill).
///
/// Computes `data[i] = 0.5 * x * (1 + erf(x / sqrt(2)))` using Abramowitz-Stegun 7.1.26
/// (`<= 2.2e-7` precision) with cancellation-free tail evaluation and `|x| > 10` saturation guards.
pub const VIS_GELU_ERF_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_vis_gelu_erf_inplace_f32(\n\
    .param .u64 param_data,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<7>;\n\
    .reg .b64 %rd<7>;\n\
    .reg .f32 %f<20>;\n\
\n\
    ld.param.u32 %r0, [param_len];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r4, %nctaid.x;\n\
    mad.lo.u32 %r5, %r1, %r2, %r3;\n\
    mul.lo.u32 %r6, %r4, %r2;\n\
\n\
    ld.param.u64 %rd0, [param_data];\n\
    cvta.to.global.u64 %rd1, %rd0;\n\
    cvt.u64.u32 %rd2, %r0;\n\
    cvt.u64.u32 %rd3, %r5;\n\
    cvt.u64.u32 %rd4, %r6;\n\
\n\
    mov.f32 %f2, 0f3F800000;\n\
    mov.f32 %f3, 0f3F000000;\n\
    mov.f32 %f4, 0f40000000;\n\
    mov.f32 %f5, 0f41200000;\n\
    mov.f32 %f6, 0fC1200000;\n\
    mov.f32 %f7, 0f3F3504F3;\n\
    mov.f32 %f8, 0f3EA7BA05;\n\
    mov.f32 %f9, 0fBFB8AA3B;\n\
    mov.f32 %f10, 0fC2FC0000;\n\
    mov.f32 %f11, 0f00000000;\n\
\n\
L_loop:\n\
    setp.ge.u64 %p0, %rd3, %rd2;\n\
    @%p0 bra L_done;\n\
    shl.b64 %rd5, %rd3, 2;\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    ld.global.f32 %f0, [%rd6];\n\
\n\
    setp.gt.f32 %p1, %f0, %f5;\n\
    @%p1 bra L_sat_pos;\n\
    setp.lt.f32 %p2, %f0, %f6;\n\
    @%p2 bra L_sat_neg;\n\
\n\
    mul.rn.f32 %f12, %f0, %f7;\n\
    abs.f32 %f13, %f12;\n\
    fma.rn.f32 %f14, %f8, %f13, %f2;\n\
    div.rn.f32 %f14, %f2, %f14;\n\
\n\
    mov.f32 %f15, 0f3F87DC22;\n\
    mov.f32 %f16, 0fBFBA00E3;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mov.f32 %f16, 0f3FB5F0E3;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mov.f32 %f16, 0fBE91A98E;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mov.f32 %f16, 0f3E827906;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
\n\
    mul.rn.f32 %f17, %f13, %f13;\n\
    mul.rn.f32 %f17, %f17, %f9;\n\
    max.f32 %f17, %f17, %f10;\n\
    min.f32 %f17, %f17, %f11;\n\
    ex2.approx.f32 %f17, %f17;\n\
    mul.rn.f32 %f18, %f15, %f17;\n\
\n\
    mul.rn.f32 %f19, %f3, %f0;\n\
    setp.lt.f32 %p3, %f0, %f11;\n\
    @%p3 bra L_neg_branch;\n\
    sub.rn.f32 %f18, %f4, %f18;\n\
    mul.rn.f32 %f1, %f19, %f18;\n\
    bra L_store;\n\
\n\
L_neg_branch:\n\
    mul.rn.f32 %f1, %f19, %f18;\n\
    bra L_store;\n\
\n\
L_sat_pos:\n\
    mov.f32 %f1, %f0;\n\
    bra L_store;\n\
\n\
L_sat_neg:\n\
    mov.f32 %f1, 0f00000000;\n\
\n\
L_store:\n\
    st.global.f32 [%rd6], %f1;\n\
    add.u64 %rd3, %rd3, %rd4;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch 2D row-broadcast bias add kernel (`0` spill).
///
/// Computes `out[row * cols + col] += bias[col]` across all `row in 0..num_rows`, `col in 0..cols`.
pub const VIS_BIAS_ADD_2D_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_vis_bias_add_2d_f32(\n\
    .param .u64 param_out,\n\
    .param .u64 param_bias,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_cols\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<8>;\n\
    .reg .b64 %rd<13>;\n\
    .reg .f32 %f<4>;\n\
\n\
    ld.param.u32 %r0, [param_num_rows];\n\
    ld.param.u32 %r1, [param_cols];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mov.u32 %r5, %nctaid.x;\n\
    mad.lo.u32 %r6, %r2, %r3, %r4;\n\
    mul.lo.u32 %r7, %r5, %r3;\n\
\n\
    ld.param.u64 %rd0, [param_out];\n\
    ld.param.u64 %rd1, [param_bias];\n\
    cvta.to.global.u64 %rd2, %rd0;\n\
    cvta.to.global.u64 %rd3, %rd1;\n\
\n\
    mul.wide.u32 %rd4, %r0, %r1;\n\
    cvt.u64.u32 %rd5, %r1;\n\
    cvt.u64.u32 %rd6, %r6;\n\
    cvt.u64.u32 %rd7, %r7;\n\
\n\
L_loop:\n\
    setp.ge.u64 %p0, %rd6, %rd4;\n\
    @%p0 bra L_done;\n\
    rem.u64 %rd8, %rd6, %rd5;\n\
    shl.b64 %rd9, %rd6, 2;\n\
    add.u64 %rd10, %rd2, %rd9;\n\
    shl.b64 %rd11, %rd8, 2;\n\
    add.u64 %rd12, %rd3, %rd11;\n\
    ld.global.f32 %f0, [%rd10];\n\
    ld.global.f32 %f1, [%rd12];\n\
    add.rn.f32 %f2, %f0, %f1;\n\
    st.global.f32 [%rd10], %f2;\n\
    add.u64 %rd6, %rd6, %rd7;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Table of the 3 dedicated vision PTX modules (`(module_id, ptx_bytes, entry_symbol)`).
pub const BUILTIN_VISION_EXTRA_PTX_MODULES: &[(&str, &[u8], &str)] = &[
    (
        BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
        VIS_GELU_TANH_F32_PTX,
        VIS_GELU_TANH_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
        VIS_GELU_ERF_F32_PTX,
        VIS_GELU_ERF_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
        VIS_BIAS_ADD_2D_F32_PTX,
        VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL,
    ),
];

/// Bit-accurate `SimHotCortex` reference for [`VIS_GELU_TANH_F32_PTX`] with `|x| > 10` saturation.
#[inline]
#[must_use]
pub fn vis_gelu_tanh_reference_f32(x: f32) -> f32 {
    if x > 10.0 {
        x
    } else if x < -10.0 {
        0.0
    } else {
        gelu_pytorch_tanh_f32(x)
    }
}

/// Bit-accurate `SimHotCortex` reference for [`VIS_GELU_ERF_F32_PTX`] with `|x| > 10` saturation.
#[inline]
#[must_use]
pub fn vis_gelu_erf_reference_f32(x: f32) -> f32 {
    if x > 10.0 {
        x
    } else if x < -10.0 {
        0.0
    } else {
        gelu_exact_f32(x)
    }
}
