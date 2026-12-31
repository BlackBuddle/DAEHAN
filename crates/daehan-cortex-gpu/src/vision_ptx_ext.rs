// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Extended zero-spill (`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`) PTX 7.0 (`sm_80+`) `M = 8`
//! batched `I8RowScale` `dp4a` and `FP32` vision GEMM kernels (`0` `unsafe`) and unified
//! 7-kernel `27L ViT` PTX module registry.

use crate::vision_ptx::{
    BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID, BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
    BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
    BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID, VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL,
    VIS_BIAS_ADD_2D_F32_PTX, VIS_GELU_ERF_F32_ENTRY_SYMBOL, VIS_GELU_ERF_F32_PTX,
    VIS_GELU_TANH_F32_ENTRY_SYMBOL, VIS_GELU_TANH_F32_PTX, VIS_MHA_BATCHED_F32_ENTRY_SYMBOL,
    VIS_MHA_BATCHED_F32_PTX, VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL,
    VIS_QKV_SPLIT_ROPE_2D_F32_PTX,
};

/// Built-in module ID for [`VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX`].
pub const BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID: &str =
    "__builtin_vis_dp4a_gemm_batched_dscale_f32";
/// Entry symbol inside [`VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX`].
pub const VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL: &str =
    "daehan_vis_dp4a_gemm_batched_dscale_f32";

/// Built-in module ID for [`VIS_F32_GEMM_BATCHED_F32_PTX`].
pub const BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID: &str =
    "__builtin_vis_f32_gemm_batched_f32";
/// Entry symbol inside [`VIS_F32_GEMM_BATCHED_F32_PTX`].
pub const VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL: &str = "daehan_vis_f32_gemm_batched_f32";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch `M = 8` row-tiled batched `I8RowScale`
/// `dp4a.s32.s32` vision GEMM kernel (`0` shared memory, `0` local spill, `<= 128` regs).
///
/// Covers all `num_rows` activation rows in 1 launch (`tile_idx = ctaid.x / row_blocks`,
/// `row_block = ctaid.x % row_blocks`), processing up to `8` activation rows per `128-bit`
/// `ld.global.v4.u32` weight load (`2x` lower weight traffic vs `M = 4`).
pub const VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_vis_dp4a_gemm_batched_dscale_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in_batch,\n\
    .param .u64 param_act_scales,\n\
    .param .u64 param_out_batch,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_act_stride_bytes,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<12>;\n\
    .reg .b32 %r<36>;\n\
    .reg .b64 %rd<16>;\n\
    .reg .f32 %f<6>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n    shr.u32 %r1, %r0, 5;\n    and.b32 %r2, %r0, 31;\n\
    setp.eq.u32 %p0, %r1, 0;\n    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r2, 0;\n    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r3, [param_rows];\n    ld.param.u32 %r4, [param_cols];\n\
    ld.param.u32 %r5, [param_num_rows];\n    ld.param.u32 %r6, [param_act_stride_bytes];\n\
    ld.param.u32 %r7, [param_out_stride_elems];\n\
    setp.eq.u32 %p0, %r3, 0;\n    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0;\n    @%p0 bra L_done;\n\
    and.b32 %r8, %r4, 3;\n    setp.ne.u32 %p0, %r8, 0;\n    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r5, 0;\n    @%p0 bra L_done;\n\
\n\
    sub.u32 %r8, %r3, 1;\n    div.u32 %r8, %r8, %r1;\n    add.u32 %r8, %r8, 1;\n\
    mov.u32 %r11, %ctaid.x;\n    div.u32 %r9, %r11, %r8;\n\
    mul.lo.u32 %r10, %r9, %r8;\n    sub.u32 %r10, %r11, %r10;\n\
    shl.b32 %r11, %r9, 3;\n    setp.ge.u32 %p0, %r11, %r5;\n    @%p0 bra L_done;\n\
    sub.u32 %r12, %r5, %r11;\n    min.u32 %r12, %r12, 8;\n\
\n\
    mov.u32 %r15, %tid.x;\n    shr.u32 %r35, %r15, 5;\n    and.b32 %r13, %r15, 31;\n\
    mad.lo.u32 %r14, %r10, %r1, %r35;\n    setp.ge.u32 %p0, %r14, %r3;\n    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_weights];\n    ld.param.u64 %rd1, [param_row_scales];\n\
    ld.param.u64 %rd2, [param_act_in_batch];\n    ld.param.u64 %rd3, [param_act_scales];\n\
    ld.param.u64 %rd4, [param_out_batch];\n\
    cvta.to.global.u64 %rd0, %rd0;\n    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
\n\
    mul.wide.u32 %rd5, %r14, %r4;\n    add.u64 %rd5, %rd0, %rd5;\n\
    cvt.u64.u32 %rd6, %r6;\n    mul.wide.u32 %rd7, %r11, %r6;\n    add.u64 %rd7, %rd2, %rd7;\n\
    mul.wide.u32 %rd8, %r11, 4;\n    add.u64 %rd8, %rd3, %rd8;\n\
    mul.wide.u32 %rd9, %r7, 4;\n    mul.wide.u32 %rd10, %r11, %r7;\n\
    cvt.u64.u32 %rd11, %r14;\n    add.u64 %rd10, %rd10, %rd11;\n\
    shl.b64 %rd10, %rd10, 2;\n    add.u64 %rd10, %rd4, %rd10;\n\
\n\
    setp.ge.u32 %p2, %r12, 2;\n    setp.ge.u32 %p3, %r12, 3;\n\
    setp.ge.u32 %p4, %r12, 4;\n    setp.ge.u32 %p5, %r12, 5;\n\
    setp.ge.u32 %p6, %r12, 6;\n    setp.ge.u32 %p7, %r12, 7;\n    setp.ge.u32 %p8, %r12, 8;\n\
\n\
    mov.b32 %r16, 0;\n    mov.b32 %r17, 0;\n    mov.b32 %r18, 0;\n    mov.b32 %r19, 0;\n\
    mov.b32 %r20, 0;\n    mov.b32 %r21, 0;\n    mov.b32 %r22, 0;\n    mov.b32 %r23, 0;\n\
\n\
    or.b64 %rd11, %rd5, %rd7;\n    cvt.u32.u64 %r24, %rd11;\n\
    or.b32 %r24, %r24, %r4;\n    or.b32 %r24, %r24, %r6;\n\
    and.b32 %r24, %r24, 15;\n    setp.ne.u32 %p9, %r24, 0;\n    @%p9 bra L_scalar4_entry;\n\
\n\
    shr.u32 %r24, %r4, 4;\n    mov.u32 %r25, %r13;\n\
L_v4_loop:\n\
    setp.ge.u32 %p1, %r25, %r24;\n    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r25, 16;\n    add.u64 %rd12, %rd5, %rd11;\n\
    ld.global.v4.u32 {%r26, %r27, %r28, %r29}, [%rd12];\n\
\n\
    add.u64 %rd13, %rd7, %rd11;\n    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r16, %r26, %r30, %r16;\n    dp4a.s32.s32 %r16, %r27, %r31, %r16;\n\
    dp4a.s32.s32 %r16, %r28, %r32, %r16;\n    dp4a.s32.s32 %r16, %r29, %r33, %r16;\n\
\n\
    @!%p2 bra L_v4_next;\n    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r17, %r26, %r30, %r17;\n    dp4a.s32.s32 %r17, %r27, %r31, %r17;\n\
    dp4a.s32.s32 %r17, %r28, %r32, %r17;\n    dp4a.s32.s32 %r17, %r29, %r33, %r17;\n\
\n\
    @!%p3 bra L_v4_next;\n    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r18, %r26, %r30, %r18;\n    dp4a.s32.s32 %r18, %r27, %r31, %r18;\n\
    dp4a.s32.s32 %r18, %r28, %r32, %r18;\n    dp4a.s32.s32 %r18, %r29, %r33, %r18;\n\
\n\
    @!%p4 bra L_v4_next;\n    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r19, %r26, %r30, %r19;\n    dp4a.s32.s32 %r19, %r27, %r31, %r19;\n\
    dp4a.s32.s32 %r19, %r28, %r32, %r19;\n    dp4a.s32.s32 %r19, %r29, %r33, %r19;\n\
\n\
    @!%p5 bra L_v4_next;\n    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r20, %r26, %r30, %r20;\n    dp4a.s32.s32 %r20, %r27, %r31, %r20;\n\
    dp4a.s32.s32 %r20, %r28, %r32, %r20;\n    dp4a.s32.s32 %r20, %r29, %r33, %r20;\n\
\n\
    @!%p6 bra L_v4_next;\n    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r21, %r26, %r30, %r21;\n    dp4a.s32.s32 %r21, %r27, %r31, %r21;\n\
    dp4a.s32.s32 %r21, %r28, %r32, %r21;\n    dp4a.s32.s32 %r21, %r29, %r33, %r21;\n\
\n\
    @!%p7 bra L_v4_next;\n    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r22, %r26, %r30, %r22;\n    dp4a.s32.s32 %r22, %r27, %r31, %r22;\n\
    dp4a.s32.s32 %r22, %r28, %r32, %r22;\n    dp4a.s32.s32 %r22, %r29, %r33, %r22;\n\
\n\
    @!%p8 bra L_v4_next;\n    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r23, %r26, %r30, %r23;\n    dp4a.s32.s32 %r23, %r27, %r31, %r23;\n\
    dp4a.s32.s32 %r23, %r28, %r32, %r23;\n    dp4a.s32.s32 %r23, %r29, %r33, %r23;\n\
\n\
L_v4_next:\n\
    add.u32 %r25, %r25, 32;\n    bra L_v4_loop;\n\
\n\
L_scalar4_entry:\n\
    shr.u32 %r24, %r4, 2;\n    mov.u32 %r25, %r13;\n\
L_s4_loop:\n\
    setp.ge.u32 %p1, %r25, %r24;\n    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r25, 4;\n    add.u64 %rd12, %rd5, %rd11;\n\
    ld.global.u32 %r26, [%rd12];\n\
    add.u64 %rd13, %rd7, %rd11;\n    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r16, %r26, %r30, %r16;\n\
    @!%p2 bra L_s4_next;\n    add.u64 %rd13, %rd13, %rd6;\n    ld.global.nc.u32 %r30, [%rd13];\n    dp4a.s32.s32 %r17, %r26, %r30, %r17;\n\
    @!%p3 bra L_s4_next;\n    add.u64 %rd13, %rd13, %rd6;\n    ld.global.nc.u32 %r30, [%rd13];\n    dp4a.s32.s32 %r18, %r26, %r30, %r18;\n\
    @!%p4 bra L_s4_next;\n    add.u64 %rd13, %rd13, %rd6;\n    ld.global.nc.u32 %r30, [%rd13];\n    dp4a.s32.s32 %r19, %r26, %r30, %r19;\n\
    @!%p5 bra L_s4_next;\n    add.u64 %rd13, %rd13, %rd6;\n    ld.global.nc.u32 %r30, [%rd13];\n    dp4a.s32.s32 %r20, %r26, %r30, %r20;\n\
    @!%p6 bra L_s4_next;\n    add.u64 %rd13, %rd13, %rd6;\n    ld.global.nc.u32 %r30, [%rd13];\n    dp4a.s32.s32 %r21, %r26, %r30, %r21;\n\
    @!%p7 bra L_s4_next;\n    add.u64 %rd13, %rd13, %rd6;\n    ld.global.nc.u32 %r30, [%rd13];\n    dp4a.s32.s32 %r22, %r26, %r30, %r22;\n\
    @!%p8 bra L_s4_next;\n    add.u64 %rd13, %rd13, %rd6;\n    ld.global.nc.u32 %r30, [%rd13];\n    dp4a.s32.s32 %r23, %r26, %r30, %r23;\n\
L_s4_next:\n\
    add.u32 %r25, %r25, 32;\n    bra L_s4_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r34, %r16, 16, 31, 0xffffffff;\n    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 8, 31, 0xffffffff;\n    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 4, 31, 0xffffffff;\n    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 2, 31, 0xffffffff;\n    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 1, 31, 0xffffffff;\n    add.s32 %r16, %r16, %r34;\n\
    @!%p2 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r17, 16, 31, 0xffffffff;\n    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 8, 31, 0xffffffff;\n    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 4, 31, 0xffffffff;\n    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 2, 31, 0xffffffff;\n    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 1, 31, 0xffffffff;\n    add.s32 %r17, %r17, %r34;\n\
    @!%p3 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r18, 16, 31, 0xffffffff;\n    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 8, 31, 0xffffffff;\n    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 4, 31, 0xffffffff;\n    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 2, 31, 0xffffffff;\n    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 1, 31, 0xffffffff;\n    add.s32 %r18, %r18, %r34;\n\
    @!%p4 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r19, 16, 31, 0xffffffff;\n    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 8, 31, 0xffffffff;\n    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 4, 31, 0xffffffff;\n    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 2, 31, 0xffffffff;\n    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 1, 31, 0xffffffff;\n    add.s32 %r19, %r19, %r34;\n\
    @!%p5 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r20, 16, 31, 0xffffffff;\n    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 8, 31, 0xffffffff;\n    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 4, 31, 0xffffffff;\n    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 2, 31, 0xffffffff;\n    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 1, 31, 0xffffffff;\n    add.s32 %r20, %r20, %r34;\n\
    @!%p6 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r21, 16, 31, 0xffffffff;\n    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 8, 31, 0xffffffff;\n    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 4, 31, 0xffffffff;\n    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 2, 31, 0xffffffff;\n    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 1, 31, 0xffffffff;\n    add.s32 %r21, %r21, %r34;\n\
    @!%p7 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r22, 16, 31, 0xffffffff;\n    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 8, 31, 0xffffffff;\n    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 4, 31, 0xffffffff;\n    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 2, 31, 0xffffffff;\n    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 1, 31, 0xffffffff;\n    add.s32 %r22, %r22, %r34;\n\
    @!%p8 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r23, 16, 31, 0xffffffff;\n    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 8, 31, 0xffffffff;\n    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 4, 31, 0xffffffff;\n    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 2, 31, 0xffffffff;\n    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 1, 31, 0xffffffff;\n    add.s32 %r23, %r23, %r34;\n\
\n\
L_emit:\n\
    setp.ne.u32 %p10, %r13, 0;\n    @%p10 bra L_done;\n\
    mul.wide.u32 %rd14, %r14, 4;\n    add.u64 %rd15, %rd1, %rd14;\n    ld.global.f32 %f0, [%rd15];\n\
\n\
    ld.global.f32 %f1, [%rd8];\n    cvt.rn.f32.s32 %f2, %r16;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
    @!%p2 bra L_done;\n    add.u64 %rd10, %rd10, %rd9;\n    ld.global.f32 %f1, [%rd8+4];\n    cvt.rn.f32.s32 %f2, %r17;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
    @!%p3 bra L_done;\n    add.u64 %rd10, %rd10, %rd9;\n    ld.global.f32 %f1, [%rd8+8];\n    cvt.rn.f32.s32 %f2, %r18;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
    @!%p4 bra L_done;\n    add.u64 %rd10, %rd10, %rd9;\n    ld.global.f32 %f1, [%rd8+12];\n    cvt.rn.f32.s32 %f2, %r19;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
    @!%p5 bra L_done;\n    add.u64 %rd10, %rd10, %rd9;\n    ld.global.f32 %f1, [%rd8+16];\n    cvt.rn.f32.s32 %f2, %r20;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
    @!%p6 bra L_done;\n    add.u64 %rd10, %rd10, %rd9;\n    ld.global.f32 %f1, [%rd8+20];\n    cvt.rn.f32.s32 %f2, %r21;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
    @!%p7 bra L_done;\n    add.u64 %rd10, %rd10, %rd9;\n    ld.global.f32 %f1, [%rd8+24];\n    cvt.rn.f32.s32 %f2, %r22;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
    @!%p8 bra L_done;\n    add.u64 %rd10, %rd10, %rd9;\n    ld.global.f32 %f1, [%rd8+28];\n    cvt.rn.f32.s32 %f2, %r23;\n    mul.rn.f32 %f3, %f0, %f1;\n    mul.rn.f32 %f4, %f2, %f3;\n    st.global.f32 [%rd10], %f4;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch `M = 8` row-tiled batched `FP32` vision GEMM
/// kernel (`0` shared memory, `0` local spill, `<= 128` regs).
pub const VIS_F32_GEMM_BATCHED_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_vis_f32_gemm_batched_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_x,\n\
    .param .u64 param_out,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_x_stride_elems,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<12>;\n\
    .reg .b32 %r<24>;\n\
    .reg .b64 %rd<14>;\n\
    .reg .f32 %f<18>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n    shr.u32 %r1, %r0, 5;\n    and.b32 %r2, %r0, 31;\n\
    setp.eq.u32 %p0, %r1, 0;\n    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r2, 0;\n    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r3, [param_rows];\n    ld.param.u32 %r4, [param_cols];\n\
    ld.param.u32 %r5, [param_num_rows];\n    ld.param.u32 %r6, [param_x_stride_elems];\n\
    ld.param.u32 %r7, [param_out_stride_elems];\n\
    setp.eq.u32 %p0, %r3, 0;\n    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0;\n    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r5, 0;\n    @%p0 bra L_done;\n\
\n\
    sub.u32 %r8, %r3, 1;\n    div.u32 %r8, %r8, %r1;\n    add.u32 %r8, %r8, 1;\n\
    mov.u32 %r11, %ctaid.x;\n    div.u32 %r9, %r11, %r8;\n\
    mul.lo.u32 %r10, %r9, %r8;\n    sub.u32 %r10, %r11, %r10;\n\
    shl.b32 %r11, %r9, 3;\n    setp.ge.u32 %p0, %r11, %r5;\n    @%p0 bra L_done;\n\
    sub.u32 %r12, %r5, %r11;\n    min.u32 %r12, %r12, 8;\n\
\n\
    mov.u32 %r15, %tid.x;\n    shr.u32 %r16, %r15, 5;\n    and.b32 %r13, %r15, 31;\n\
    mad.lo.u32 %r14, %r10, %r1, %r16;\n    setp.ge.u32 %p0, %r14, %r3;\n    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_weights];\n    ld.param.u64 %rd1, [param_x];\n    ld.param.u64 %rd2, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0;\n    cvta.to.global.u64 %rd1, %rd1;\n    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.wide.u32 %rd3, %r14, %r4;\n    shl.b64 %rd3, %rd3, 2;\n    add.u64 %rd3, %rd0, %rd3;\n\
    mul.wide.u32 %rd4, %r6, 4;\n    mul.wide.u32 %rd5, %r11, %r6;\n    shl.b64 %rd5, %rd5, 2;\n    add.u64 %rd5, %rd1, %rd5;\n\
    mul.wide.u32 %rd6, %r7, 4;\n    mul.wide.u32 %rd7, %r11, %r7;\n    cvt.u64.u32 %rd8, %r14;\n\
    add.u64 %rd7, %rd7, %rd8;\n    shl.b64 %rd7, %rd7, 2;\n    add.u64 %rd7, %rd2, %rd7;\n\
\n\
    setp.ge.u32 %p2, %r12, 2;\n    setp.ge.u32 %p3, %r12, 3;\n\
    setp.ge.u32 %p4, %r12, 4;\n    setp.ge.u32 %p5, %r12, 5;\n\
    setp.ge.u32 %p6, %r12, 6;\n    setp.ge.u32 %p7, %r12, 7;\n    setp.ge.u32 %p8, %r12, 8;\n\
\n\
    mov.f32 %f0, 0f00000000;\n    mov.f32 %f1, 0f00000000;\n    mov.f32 %f2, 0f00000000;\n    mov.f32 %f3, 0f00000000;\n\
    mov.f32 %f4, 0f00000000;\n    mov.f32 %f5, 0f00000000;\n    mov.f32 %f6, 0f00000000;\n    mov.f32 %f7, 0f00000000;\n\
\n\
    or.b64 %rd8, %rd3, %rd5;\n    cvt.u32.u64 %r17, %rd8;\n\
    and.b32 %r18, %r4, 3;\n    and.b32 %r19, %r6, 3;\n\
    or.b32 %r17, %r17, %r18;\n    or.b32 %r17, %r17, %r19;\n\
    and.b32 %r17, %r17, 15;\n    setp.ne.u32 %p9, %r17, 0;\n    @%p9 bra L_scalar_entry;\n\
\n\
    shr.u32 %r20, %r4, 2;\n    mov.u32 %r21, %r13;\n\
L_v4_loop:\n\
    setp.ge.u32 %p1, %r21, %r20;\n    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r21, 16;\n    add.u64 %rd10, %rd3, %rd9;\n\
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd10];\n\
\n\
    add.u64 %rd11, %rd5, %rd9;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f0, %f8, %f12, %f0;\n    fma.rn.f32 %f0, %f9, %f13, %f0;\n    fma.rn.f32 %f0, %f10, %f14, %f0;\n    fma.rn.f32 %f0, %f11, %f15, %f0;\n\
    @!%p2 bra L_v4_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f1, %f8, %f12, %f1;\n    fma.rn.f32 %f1, %f9, %f13, %f1;\n    fma.rn.f32 %f1, %f10, %f14, %f1;\n    fma.rn.f32 %f1, %f11, %f15, %f1;\n\
    @!%p3 bra L_v4_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f2, %f8, %f12, %f2;\n    fma.rn.f32 %f2, %f9, %f13, %f2;\n    fma.rn.f32 %f2, %f10, %f14, %f2;\n    fma.rn.f32 %f2, %f11, %f15, %f2;\n\
    @!%p4 bra L_v4_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f3, %f8, %f12, %f3;\n    fma.rn.f32 %f3, %f9, %f13, %f3;\n    fma.rn.f32 %f3, %f10, %f14, %f3;\n    fma.rn.f32 %f3, %f11, %f15, %f3;\n\
    @!%p5 bra L_v4_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f4, %f8, %f12, %f4;\n    fma.rn.f32 %f4, %f9, %f13, %f4;\n    fma.rn.f32 %f4, %f10, %f14, %f4;\n    fma.rn.f32 %f4, %f11, %f15, %f4;\n\
    @!%p6 bra L_v4_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f5, %f8, %f12, %f5;\n    fma.rn.f32 %f5, %f9, %f13, %f5;\n    fma.rn.f32 %f5, %f10, %f14, %f5;\n    fma.rn.f32 %f5, %f11, %f15, %f5;\n\
    @!%p7 bra L_v4_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f6, %f8, %f12, %f6;\n    fma.rn.f32 %f6, %f9, %f13, %f6;\n    fma.rn.f32 %f6, %f10, %f14, %f6;\n    fma.rn.f32 %f6, %f11, %f15, %f6;\n\
    @!%p8 bra L_v4_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f7, %f8, %f12, %f7;\n    fma.rn.f32 %f7, %f9, %f13, %f7;\n    fma.rn.f32 %f7, %f10, %f14, %f7;\n    fma.rn.f32 %f7, %f11, %f15, %f7;\n\
L_v4_next:\n\
    add.u32 %r21, %r21, 32;\n    bra L_v4_loop;\n\
\n\
L_scalar_entry:\n\
    mov.u32 %r21, %r13;\n\
L_scalar_loop:\n\
    setp.ge.u32 %p1, %r21, %r4;\n    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r21, 4;\n    add.u64 %rd10, %rd3, %rd9;\n    ld.global.f32 %f8, [%rd10];\n\
    add.u64 %rd11, %rd5, %rd9;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f0, %f8, %f12, %f0;\n\
    @!%p2 bra L_scalar_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f1, %f8, %f12, %f1;\n\
    @!%p3 bra L_scalar_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f2, %f8, %f12, %f2;\n\
    @!%p4 bra L_scalar_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f3, %f8, %f12, %f3;\n\
    @!%p5 bra L_scalar_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f4, %f8, %f12, %f4;\n\
    @!%p6 bra L_scalar_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f5, %f8, %f12, %f5;\n\
    @!%p7 bra L_scalar_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f6, %f8, %f12, %f6;\n\
    @!%p8 bra L_scalar_next;\n    add.u64 %rd11, %rd11, %rd4;\n    ld.global.nc.f32 %f12, [%rd11];\n    fma.rn.f32 %f7, %f8, %f12, %f7;\n\
L_scalar_next:\n\
    add.u32 %r21, %r21, 32;\n    bra L_scalar_loop;\n\
\n\
L_reduce:\n\
    mov.b32 %r22, %f0;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f0, %f0, %f16;\n\
    @!%p2 bra L_store;\n\
    mov.b32 %r22, %f1;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f1, %f1, %f16;\n\
    @!%p3 bra L_store;\n\
    mov.b32 %r22, %f2;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f2, %f2, %f16;\n\
    @!%p4 bra L_store;\n\
    mov.b32 %r22, %f3;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f3, %f3, %f16;\n\
    @!%p5 bra L_store;\n\
    mov.b32 %r22, %f4;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f4, %f4, %f16;\n\
    @!%p6 bra L_store;\n\
    mov.b32 %r22, %f5;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f5, %f5, %f16;\n\
    @!%p7 bra L_store;\n\
    mov.b32 %r22, %f6;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f6, %f6, %f16;\n\
    @!%p8 bra L_store;\n\
    mov.b32 %r22, %f7;\n    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n    mov.b32 %f16, %r23;\n    add.rn.f32 %f7, %f7, %f16;\n\
\n\
L_store:\n\
    setp.ne.u32 %p10, %r13, 0;\n    @%p10 bra L_done;\n\
    st.global.f32 [%rd7], %f0;\n\
    @!%p2 bra L_done;\n    add.u64 %rd7, %rd7, %rd6;\n    st.global.f32 [%rd7], %f1;\n\
    @!%p3 bra L_done;\n    add.u64 %rd7, %rd7, %rd6;\n    st.global.f32 [%rd7], %f2;\n\
    @!%p4 bra L_done;\n    add.u64 %rd7, %rd7, %rd6;\n    st.global.f32 [%rd7], %f3;\n\
    @!%p5 bra L_done;\n    add.u64 %rd7, %rd7, %rd6;\n    st.global.f32 [%rd7], %f4;\n\
    @!%p6 bra L_done;\n    add.u64 %rd7, %rd7, %rd6;\n    st.global.f32 [%rd7], %f5;\n\
    @!%p7 bra L_done;\n    add.u64 %rd7, %rd7, %rd6;\n    st.global.f32 [%rd7], %f6;\n\
    @!%p8 bra L_done;\n    add.u64 %rd7, %rd7, %rd6;\n    st.global.f32 [%rd7], %f7;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Table of the 4 batched `27L ViT` acceleration PTX modules (`(module_id, ptx_bytes, entry_symbol)`).
pub const BUILTIN_VISION_BATCHED_PTX_MODULES: &[(&str, &[u8], &str)] = &[
    (
        BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
        VIS_QKV_SPLIT_ROPE_2D_F32_PTX,
        VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
        VIS_MHA_BATCHED_F32_PTX,
        VIS_MHA_BATCHED_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
        VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX,
        VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
        VIS_F32_GEMM_BATCHED_F32_PTX,
        VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL,
    ),
];

/// Unified table of all 7 dedicated batched `27L ViT` vision PTX modules.
pub const BUILTIN_VISION_ALL_7_PTX_MODULES: &[(&str, &[u8], &str)] = &[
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
    (
        BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
        VIS_QKV_SPLIT_ROPE_2D_F32_PTX,
        VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
        VIS_MHA_BATCHED_F32_PTX,
        VIS_MHA_BATCHED_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
        VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX,
        VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
        VIS_F32_GEMM_BATCHED_F32_PTX,
        VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL,
    ),
];
