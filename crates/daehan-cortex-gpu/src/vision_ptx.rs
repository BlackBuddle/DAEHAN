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
//! - [`BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID`] (`daehan_vis_qkv_split_rope_2d_f32`):
//!   single-launch fused batched QKV split + half-split 2D axial RoPE across all `seq_len` patches.
//! - [`BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID`] (`daehan_vis_mha_batched_f32`): single-launch
//!   parallel online-softmax bidirectional ViT MHA (`1` warp per `(t, head)`, `0` shared memory,
//!   `0` global `mha_scores` buffer, `head_dim <= 128`).
//! - Plus `M = 8` batched `I8RowScale` `dp4a` and `FP32` vision GEMMs in [`crate::vision_ptx_ext`].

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

/// Built-in module ID for [`VIS_QKV_SPLIT_ROPE_2D_F32_PTX`].
pub const BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID: &str =
    "__builtin_vis_qkv_split_rope_2d_f32";
/// Entry symbol inside [`VIS_QKV_SPLIT_ROPE_2D_F32_PTX`].
pub const VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL: &str = "daehan_vis_qkv_split_rope_2d_f32";

/// Built-in module ID for [`VIS_MHA_BATCHED_F32_PTX`].
pub const BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID: &str = "__builtin_vis_mha_batched_f32";
/// Entry symbol inside [`VIS_MHA_BATCHED_F32_PTX`].
pub const VIS_MHA_BATCHED_F32_ENTRY_SYMBOL: &str = "daehan_vis_mha_batched_f32";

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

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch fused batched QKV split + half-split 2D axial
/// RoPE kernel (`0` local spill, `0` shared memory).
///
/// Across all `t in 0..seq_len`, `h_idx in 0..num_heads`, `pair in 0..(head_dim / 2)`:
/// - splits `qkv[t, 0..3*H]` (`H = num_heads * head_dim`) into `q_all`, `k_all`, `v_all`,
/// - applies exact NeoX half-split RoPE (`out0 = x0 * cos - x1 * sin`, `out1 = x0 * sin + x1 * cos`)
///   to `Q` and `K` using `rope_cos[t * half + pair]` and `rope_sin[t * half + pair]`.
pub const VIS_QKV_SPLIT_ROPE_2D_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_vis_qkv_split_rope_2d_f32(\n\
    .param .u64 param_qkv,\n\
    .param .u64 param_rope_cos,\n\
    .param .u64 param_rope_sin,\n\
    .param .u64 param_q_all,\n\
    .param .u64 param_k_all,\n\
    .param .u64 param_v_all,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim\n\
)\n\
{\n\
    .reg .pred %p<3>;\n\
    .reg .b32 %r<20>;\n\
    .reg .b64 %rd<17>;\n\
    .reg .f32 %f<10>;\n\
\n\
    ld.param.u32 %r0, [param_seq_len];\n\
    ld.param.u32 %r1, [param_num_heads];\n\
    ld.param.u32 %r2, [param_head_dim];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.lt.u32 %p0, %r2, 2;\n\
    @%p0 bra L_done;\n\
    and.b32 %r3, %r2, 1;\n\
    setp.ne.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
\n\
    shr.u32 %r3, %r2, 1;\n\
    mul.lo.u32 %r4, %r1, %r2;\n\
    mul.lo.u32 %r5, %r1, %r3;\n\
    mul.lo.u32 %r6, %r0, %r5;\n\
    mul.lo.u32 %r17, %r4, 3;\n\
\n\
    mov.u32 %r7, %ctaid.x;\n\
    mov.u32 %r8, %ntid.x;\n\
    mov.u32 %r9, %tid.x;\n\
    mov.u32 %r10, %nctaid.x;\n\
    mad.lo.u32 %r11, %r7, %r8, %r9;\n\
    mul.lo.u32 %r12, %r10, %r8;\n\
    setp.eq.u32 %p0, %r12, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_qkv];\n\
    ld.param.u64 %rd1, [param_rope_cos];\n\
    ld.param.u64 %rd2, [param_rope_sin];\n\
    ld.param.u64 %rd3, [param_q_all];\n\
    ld.param.u64 %rd4, [param_k_all];\n\
    ld.param.u64 %rd5, [param_v_all];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
\n\
    mul.wide.u32 %rd6, %r3, 4;\n\
    mul.wide.u32 %rd7, %r4, 4;\n\
\n\
L_loop:\n\
    setp.ge.u32 %p1, %r11, %r6;\n\
    @%p1 bra L_done;\n\
\n\
    div.u32 %r13, %r11, %r5;\n\
    mul.lo.u32 %r14, %r13, %r5;\n\
    sub.u32 %r14, %r11, %r14;\n\
    div.u32 %r15, %r14, %r3;\n\
    mul.lo.u32 %r16, %r15, %r3;\n\
    sub.u32 %r16, %r14, %r16;\n\
\n\
    mad.lo.u32 %r18, %r13, %r3, %r16;\n\
    mul.wide.u32 %rd8, %r18, 4;\n\
    add.u64 %rd9, %rd1, %rd8;\n\
    ld.global.f32 %f0, [%rd9];\n\
    add.u64 %rd9, %rd2, %rd8;\n\
    ld.global.f32 %f1, [%rd9];\n\
\n\
    mad.lo.u32 %r19, %r15, %r2, %r16;\n\
    mul.wide.u32 %rd10, %r13, %r17;\n\
    cvt.u64.u32 %rd11, %r19;\n\
    add.u64 %rd10, %rd10, %rd11;\n\
    shl.b64 %rd10, %rd10, 2;\n\
\n\
    mul.wide.u32 %rd12, %r13, %r4;\n\
    add.u64 %rd12, %rd12, %rd11;\n\
    shl.b64 %rd12, %rd12, 2;\n\
\n\
    add.u64 %rd13, %rd0, %rd10;\n\
    add.u64 %rd14, %rd13, %rd6;\n\
    ld.global.f32 %f2, [%rd13];\n\
    ld.global.f32 %f3, [%rd14];\n\
    mul.rn.f32 %f4, %f2, %f0;\n\
    mul.rn.f32 %f5, %f3, %f1;\n\
    sub.rn.f32 %f6, %f4, %f5;\n\
    mul.rn.f32 %f4, %f2, %f1;\n\
    mul.rn.f32 %f5, %f3, %f0;\n\
    add.rn.f32 %f7, %f4, %f5;\n\
    add.u64 %rd15, %rd3, %rd12;\n\
    add.u64 %rd16, %rd15, %rd6;\n\
    st.global.f32 [%rd15], %f6;\n\
    st.global.f32 [%rd16], %f7;\n\
\n\
    add.u64 %rd13, %rd13, %rd7;\n\
    add.u64 %rd14, %rd13, %rd6;\n\
    ld.global.f32 %f2, [%rd13];\n\
    ld.global.f32 %f3, [%rd14];\n\
    mul.rn.f32 %f4, %f2, %f0;\n\
    mul.rn.f32 %f5, %f3, %f1;\n\
    sub.rn.f32 %f6, %f4, %f5;\n\
    mul.rn.f32 %f4, %f2, %f1;\n\
    mul.rn.f32 %f5, %f3, %f0;\n\
    add.rn.f32 %f7, %f4, %f5;\n\
    add.u64 %rd15, %rd4, %rd12;\n\
    add.u64 %rd16, %rd15, %rd6;\n\
    st.global.f32 [%rd15], %f6;\n\
    st.global.f32 [%rd16], %f7;\n\
\n\
    add.u64 %rd13, %rd13, %rd7;\n\
    add.u64 %rd14, %rd13, %rd6;\n\
    ld.global.f32 %f8, [%rd13];\n\
    ld.global.f32 %f9, [%rd14];\n\
    add.u64 %rd15, %rd5, %rd12;\n\
    add.u64 %rd16, %rd15, %rd6;\n\
    st.global.f32 [%rd15], %f8;\n\
    st.global.f32 [%rd16], %f9;\n\
\n\
    add.u32 %r11, %r11, %r12;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch batched parallel online-softmax bidirectional
/// ViT MHA kernel (`grid_x = seq_len * num_heads`, `block_x = 32`, `0` shared memory, `0` spill,
/// `0` global `mha_scores` buffer, `head_dim <= 128` and `head_dim % 2 == 0`).
pub const VIS_MHA_BATCHED_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_vis_mha_batched_f32(\n\
    .param .u64 param_q_all,\n\
    .param .u64 param_k_all,\n\
    .param .u64 param_v_all,\n\
    .param .u64 param_attn_inner,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim\n\
)\n\
{\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<15>;\n\
    .reg .b64 %rd<11>;\n\
    .reg .f32 %f<28>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 32;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_seq_len];\n\
    ld.param.u32 %r2, [param_num_heads];\n\
    ld.param.u32 %r3, [param_head_dim];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r3, 128;\n\
    @%p0 bra L_done;\n\
    and.b32 %r4, %r3, 1;\n\
    setp.ne.u32 %p0, %r4, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mul.lo.u32 %r4, %r1, %r2;\n\
    mov.u32 %r5, %ctaid.x;\n\
    setp.ge.u32 %p0, %r5, %r4;\n\
    @%p0 bra L_done;\n\
\n\
    div.u32 %r6, %r5, %r2;\n\
    mul.lo.u32 %r7, %r6, %r2;\n\
    sub.u32 %r7, %r5, %r7;\n\
    mov.u32 %r8, %tid.x;\n\
\n\
    setp.lt.u32 %p1, %r8, %r3;\n\
    add.u32 %r9, %r8, 32;\n\
    setp.lt.u32 %p2, %r9, %r3;\n\
    add.u32 %r9, %r8, 64;\n\
    setp.lt.u32 %p3, %r9, %r3;\n\
    add.u32 %r9, %r8, 96;\n\
    setp.lt.u32 %p4, %r9, %r3;\n\
\n\
    ld.param.u64 %rd0, [param_q_all];\n\
    ld.param.u64 %rd1, [param_k_all];\n\
    ld.param.u64 %rd2, [param_v_all];\n\
    ld.param.u64 %rd3, [param_attn_inner];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
\n\
    mul.lo.u32 %r10, %r2, %r3;\n\
    mul.wide.u32 %rd4, %r10, 4;\n\
    mad.lo.u32 %r11, %r7, %r3, %r8;\n\
    mul.wide.u32 %rd5, %r11, 4;\n\
\n\
    mul.wide.u32 %rd6, %r6, %r10;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd6, %rd6, %rd5;\n\
    add.u64 %rd7, %rd0, %rd6;\n\
    add.u64 %rd8, %rd3, %rd6;\n\
    add.u64 %rd9, %rd1, %rd5;\n\
    add.u64 %rd10, %rd2, %rd5;\n\
\n\
    cvt.rn.f32.u32 %f0, %r3;\n\
    sqrt.rn.f32 %f0, %f0;\n\
    mov.f32 %f1, 0f3F800000;\n\
    div.rn.f32 %f2, %f1, %f0;\n\
\n\
    mov.f32 %f3, 0f00000000;\n\
    mov.f32 %f4, 0f00000000;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.f32 %f6, 0f00000000;\n\
    @%p1 ld.global.f32 %f3, [%rd7];\n\
    @%p2 ld.global.f32 %f4, [%rd7+128];\n\
    @%p3 ld.global.f32 %f5, [%rd7+256];\n\
    @%p4 ld.global.f32 %f6, [%rd7+384];\n\
\n\
    mov.f32 %f7, 0f00000000;\n\
    mov.f32 %f8, 0f00000000;\n\
    mov.f32 %f9, 0f00000000;\n\
    mov.f32 %f10, 0f00000000;\n\
    mov.f32 %f11, 0f00000000;\n\
    mov.f32 %f12, 0f00000000;\n\
    mov.f32 %f13, 0f00000000;\n\
    mov.f32 %f14, 0f00000000;\n\
\n\
    mov.f32 %f15, 0f00000000;\n\
    mov.f32 %f16, 0f00000000;\n\
    mov.f32 %f17, 0f00000000;\n\
    mov.f32 %f18, 0f00000000;\n\
    mov.f32 %f19, 0fFF800000;\n\
    mov.f32 %f20, 0f00000000;\n\
    mov.f32 %f21, 0f3FB8AA3B;\n\
    mov.f32 %f22, 0fC2FC0000;\n\
    mov.f32 %f23, 0f00000000;\n\
\n\
    mov.u32 %r12, 0;\n\
L_seq_loop:\n\
    setp.ge.u32 %p5, %r12, %r1;\n\
    @%p5 bra L_epilogue;\n\
\n\
    @%p1 ld.global.nc.f32 %f7, [%rd9];\n\
    @%p2 ld.global.nc.f32 %f8, [%rd9+128];\n\
    @%p3 ld.global.nc.f32 %f9, [%rd9+256];\n\
    @%p4 ld.global.nc.f32 %f10, [%rd9+384];\n\
\n\
    mul.rn.f32 %f24, %f3, %f7;\n\
    fma.rn.f32 %f24, %f4, %f8, %f24;\n\
    fma.rn.f32 %f24, %f5, %f9, %f24;\n\
    fma.rn.f32 %f24, %f6, %f10, %f24;\n\
\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 16, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 8, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 4, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 2, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 1, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
\n\
    mul.rn.f32 %f24, %f24, %f2;\n\
    max.f32 %f25, %f19, %f24;\n\
\n\
    sub.rn.f32 %f26, %f19, %f25;\n\
    mul.rn.f32 %f26, %f26, %f21;\n\
    max.f32 %f26, %f26, %f22;\n\
    min.f32 %f26, %f26, %f23;\n\
    ex2.approx.f32 %f26, %f26;\n\
\n\
    sub.rn.f32 %f27, %f24, %f25;\n\
    mul.rn.f32 %f27, %f27, %f21;\n\
    max.f32 %f27, %f27, %f22;\n\
    min.f32 %f27, %f27, %f23;\n\
    ex2.approx.f32 %f27, %f27;\n\
\n\
    fma.rn.f32 %f20, %f20, %f26, %f27;\n\
    mov.f32 %f19, %f25;\n\
\n\
    @%p1 ld.global.nc.f32 %f11, [%rd10];\n\
    @%p2 ld.global.nc.f32 %f12, [%rd10+128];\n\
    @%p3 ld.global.nc.f32 %f13, [%rd10+256];\n\
    @%p4 ld.global.nc.f32 %f14, [%rd10+384];\n\
\n\
    mul.rn.f32 %f15, %f15, %f26;\n\
    fma.rn.f32 %f15, %f27, %f11, %f15;\n\
    mul.rn.f32 %f16, %f16, %f26;\n\
    fma.rn.f32 %f16, %f27, %f12, %f16;\n\
    mul.rn.f32 %f17, %f17, %f26;\n\
    fma.rn.f32 %f17, %f27, %f13, %f17;\n\
    mul.rn.f32 %f18, %f18, %f26;\n\
    fma.rn.f32 %f18, %f27, %f14, %f18;\n\
\n\
    add.u64 %rd9, %rd9, %rd4;\n\
    add.u64 %rd10, %rd10, %rd4;\n\
    add.u32 %r12, %r12, 1;\n\
    bra L_seq_loop;\n\
\n\
L_epilogue:\n\
    setp.gt.f32 %p5, %f20, %f23;\n\
    mov.f32 %f24, 0f00000000;\n\
    @%p5 div.rn.f32 %f24, %f1, %f20;\n\
    mul.rn.f32 %f15, %f15, %f24;\n\
    mul.rn.f32 %f16, %f16, %f24;\n\
    mul.rn.f32 %f17, %f17, %f24;\n\
    mul.rn.f32 %f18, %f18, %f24;\n\
\n\
    @%p1 st.global.f32 [%rd8], %f15;\n\
    @%p2 st.global.f32 [%rd8+128], %f16;\n\
    @%p3 st.global.f32 [%rd8+256], %f17;\n\
    @%p4 st.global.f32 [%rd8+384], %f18;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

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
