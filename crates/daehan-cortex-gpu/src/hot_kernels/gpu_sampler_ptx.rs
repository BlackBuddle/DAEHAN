// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-CTA (`B <= 112` CTAs x `256` threads) PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128`
//! regs) parallel GPU sampler kernels (`0` `unsafe`, `0` `atom.*.add.s64`).
//!
//! Replaces the single-CTA (`1 x 256`) 20-pass global bisection + thread-0 serial `248K` CDF
//! bottleneck (`~7.3 ms`) with 5 coalesced multi-SM passes (`<= 0.15 ms`):
//! 1. `daehan_gpu_sample_p1_max_f32`: penalties + per-block max/argmax + histogram zeroing
//! 2. `daehan_gpu_sample_p2_exp_hist_f32`: `exp` + single-pass Shannon entropy (`e*x`) + L1 256-bin log-radix histogram
//! 3. `daehan_gpu_sample_p3_fine_hist_f32`: L2 256-bin fine log-radix histogram inside winning L1 bin
//! 4. `daehan_gpu_sample_p4_kept_f32`: exact `tau_e` resolution + per-block kept mass & last kept index
//! 5. `daehan_gpu_sample_p5_pick_f32`: block-prefix select + 256-thread parallel inclusive-scan CDF over winning block

/// Maximum number of concurrent CTAs (`2` CTAs/SM across `56` SMs on RTX 4070 SUPER).
pub const GPU_SAMPLER_MAX_CTAS: usize = 112;
/// Fixed pre-allocated device staging scratch size in bytes (`8,192 B`, `post_init_alloc_bytes == 0`).
pub const GPU_SAMPLER_STAGE_BYTES: usize = 8192;

pub const STAGE_OFF_BLK_MAX_VAL: usize = 0;
pub const STAGE_OFF_BLK_MAX_IDX: usize = 512;
pub const STAGE_OFF_BLK_SUM_E: usize = 1024;
pub const STAGE_OFF_BLK_SUM_EX: usize = 1536;
pub const STAGE_OFF_COARSE_HIST: usize = 2048;
pub const STAGE_OFF_FINE_HIST: usize = 3072;
pub const STAGE_OFF_BLK_KEPT_SUM: usize = 4096;
pub const STAGE_OFF_BLK_LAST_KEPT: usize = 4608;
pub const STAGE_OFF_SCALARS: usize = 5120;

/// Built-in module IDs & entry symbols for Multi-CTA GPU sampler stages 1..5.
pub const BUILTIN_GPU_SAMPLE_P1_MAX_F32_MODULE_ID: &str = "__builtin_gpu_sample_p1_max_f32";
pub const GPU_SAMPLE_P1_MAX_F32_ENTRY_SYMBOL: &str = "daehan_gpu_sample_p1_max_f32";

pub const BUILTIN_GPU_SAMPLE_P2_EXP_HIST_F32_MODULE_ID: &str =
    "__builtin_gpu_sample_p2_exp_hist_f32";
pub const GPU_SAMPLE_P2_EXP_HIST_F32_ENTRY_SYMBOL: &str = "daehan_gpu_sample_p2_exp_hist_f32";

pub const BUILTIN_GPU_SAMPLE_P3_FINE_HIST_F32_MODULE_ID: &str =
    "__builtin_gpu_sample_p3_fine_hist_f32";
pub const GPU_SAMPLE_P3_FINE_HIST_F32_ENTRY_SYMBOL: &str = "daehan_gpu_sample_p3_fine_hist_f32";

pub const BUILTIN_GPU_SAMPLE_P4_KEPT_F32_MODULE_ID: &str = "__builtin_gpu_sample_p4_kept_f32";
pub const GPU_SAMPLE_P4_KEPT_F32_ENTRY_SYMBOL: &str = "daehan_gpu_sample_p4_kept_f32";

pub const BUILTIN_GPU_SAMPLE_P5_PICK_F32_MODULE_ID: &str = "__builtin_gpu_sample_p5_pick_f32";
pub const GPU_SAMPLE_P5_PICK_F32_ENTRY_SYMBOL: &str = "daehan_gpu_sample_p5_pick_f32";

/// Compute optimal contiguous CTA count `B in 1..=112` for `vocab_size`.
#[inline]
#[must_use]
pub const fn sampler_cta_count(vocab_size: usize) -> u32 {
    let min_ctas = vocab_size.div_ceil(256);
    if min_ctas == 0 {
        1
    } else if min_ctas > GPU_SAMPLER_MAX_CTAS {
        GPU_SAMPLER_MAX_CTAS as u32
    } else {
        min_ctas as u32
    }
}

/// Stage 1: multi-CTA (`grid=[B,1,1]`, `block=[256,1,1]`) penalties + per-block max/argmax +
/// histogram buffer zeroing (`coarse_hist[256]` + `fine_hist[256]` by CTA 0).
pub const GPU_SAMPLE_P1_MAX_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_gpu_sample_p1_max_f32(\n\
    .param .u64 param_logits_f32,\n    .param .u64 param_token_counts_u32,\n\
    .param .u64 param_probs_out_f32,\n    .param .u64 param_stage_buf,\n\
    .param .u32 param_vocab_size,\n    .param .u32 param_num_ctas,\n\
    .param .f32 param_presence_penalty,\n    .param .f32 param_frequency_penalty,\n\
    .param .f32 param_repetition_penalty\n)\n{\n\
    .shared .align 8 .b8 s_red[64];\n\
    .reg .pred %p<10>;\n    .reg .b32 %r<20>;\n    .reg .b64 %rd<12>;\n    .reg .f32 %f<14>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size]; ld.param.u32 %r2, [param_num_ctas];\n\
    setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r2, 112; @%p0 bra L_done;\n\
    mov.u32 %r3, %ctaid.x; setp.ge.u32 %p0, %r3, %r2; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_logits_f32]; ld.param.u64 %rd1, [param_token_counts_u32];\n\
    ld.param.u64 %rd2, [param_probs_out_f32]; ld.param.u64 %rd3, [param_stage_buf];\n\
    ld.param.f32 %f3, [param_presence_penalty]; ld.param.f32 %f4, [param_frequency_penalty];\n\
    ld.param.f32 %f5, [param_repetition_penalty];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3; mov.u64 %rd4, s_red;\n\
    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
    mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f3F800000;\n\
    setp.ne.u32 %p0, %r3, 0; @%p0 bra L_skip_zero;\n\
    mul.wide.u32 %rd5, %r4, 4; add.u64 %rd6, %rd3, %rd5;\n\
    st.global.f32 [%rd6+2048], %f7; st.global.f32 [%rd6+3072], %f7;\n\
L_skip_zero:\n\
    abs.f32 %f10, %f3; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f3, %f7, %f3, %p3;\n\
    abs.f32 %f10, %f4; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f4, %f7, %f4, %p3;\n\
    abs.f32 %f10, %f5; mov.b32 %r7, %f10; setp.lt.u32 %p3, %r7, 0x7f800000;\n\
    setp.gt.f32 %p1, %f5, %f7; setp.ne.f32 %p2, %f5, %f8; and.pred %p1, %p1, %p2; and.pred %p1, %p1, %p3;\n\
    add.u32 %r8, %r1, %r2; sub.u32 %r8, %r8, 1; div.u32 %r8, %r8, %r2;\n\
    mul.lo.u32 %r9, %r3, %r8; add.u32 %r10, %r9, %r8; min.u32 %r10, %r10, %r1;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r11, 0xffffffff; add.u32 %r12, %r9, %r4;\n\
L_loop:\n    setp.ge.u32 %p0, %r12, %r10; @%p0 bra L_wred;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f9, [%rd6];\n\
    abs.f32 %f10, %f9; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_bad;\n\
    add.u64 %rd7, %rd1, %rd5; ld.global.u32 %r13, [%rd7]; setp.eq.u32 %p4, %r13, 0; @%p4 bra L_ok;\n\
    @!%p1 bra L_fp; setp.gt.f32 %p5, %f9, %f7; div.rn.f32 %f11, %f9, %f5; mul.rn.f32 %f12, %f9, %f5;\n\
    selp.f32 %f9, %f11, %f12, %p5;\n\
L_fp:\n    cvt.rn.f32.u32 %f11, %r13; mul.rn.f32 %f11, %f11, %f4; sub.rn.f32 %f9, %f9, %f11; sub.rn.f32 %f9, %f9, %f3;\n\
    abs.f32 %f10, %f9; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_bad;\n\
L_ok:\n    add.u64 %rd8, %rd2, %rd5; st.global.f32 [%rd8], %f9;\n\
    setp.gt.f32 %p6, %f9, %f6; setp.eq.f32 %p7, %f9, %f6; setp.lt.u32 %p8, %r12, %r11;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f9, %f6, %p9; selp.u32 %r11, %r12, %r11, %p9; bra L_next;\n\
L_bad:\n    mov.f32 %f13, 0f7FC00000; add.u64 %rd8, %rd2, %rd5; st.global.f32 [%rd8], %f13;\n\
L_next:\n    add.u32 %r12, %r12, 256; bra L_loop;\n\
L_wred:\n    mov.u32 %r14, 16;\n\
L_wl:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_ws;\n\
    mov.b32 %r15, %f6;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f10, %r16;\n\
    shfl.sync.bfly.b32 %r17, %r11, %r14, 31, 0xffffffff;\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r17, %r11;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r11, %r17, %r11, %p9;\n\
    shr.u32 %r14, %r14, 1; bra L_wl;\n\
L_ws:\n    setp.eq.u32 %p0, %r6, 0; @!%p0 bra L_bs;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd4, %rd5; st.shared.f32 [%rd6], %f6; st.shared.u32 [%rd6+32], %r11;\n\
L_bs:\n    bar.sync 0; setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_done;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r11, 0xffffffff; mov.u32 %r12, 0;\n\
L_br:\n    setp.ge.u32 %p0, %r12, 8; @%p0 bra L_st;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd4, %rd5; ld.shared.f32 %f10, [%rd6]; ld.shared.u32 %r17, [%rd6+32];\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r17, %r11;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r11, %r17, %r11, %p9;\n\
    add.u32 %r12, %r12, 1; bra L_br;\n\
L_st:\n    mul.wide.u32 %rd5, %r3, 4; add.u64 %rd6, %rd3, %rd5;\n\
    st.global.f32 [%rd6], %f6; st.global.u32 [%rd6+512], %r11;\n\
L_done:\n    ret;\n}\n\0";

/// Stage 2: multi-CTA (`grid=[B,1,1]`, `block=[256,1,1]`) global max reduction + `exp` + exact
/// single-pass Shannon entropy accumulator `sum(e_i * x_i)` + L1 256-bin monotonic IEEE-754
/// log-radix histogram (`[2^-32, 1.0]`).
pub const GPU_SAMPLE_P2_EXP_HIST_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_gpu_sample_p2_exp_hist_f32(\n\
    .param .u64 param_probs_inout_f32,\n    .param .u64 param_stage_buf,\n\
    .param .u32 param_vocab_size,\n    .param .u32 param_num_ctas,\n\
    .param .f32 param_temperature,\n    .param .f32 param_top_p\n)\n{\n\
    .shared .align 4 .f32 s_hist[256];\n\
    .shared .align 8 .b8 s_red[96];\n\
    .reg .pred %p<11>;\n    .reg .b32 %r<22>;\n    .reg .b64 %rd<12>;\n    .reg .f32 %f<20>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size]; ld.param.u32 %r2, [param_num_ctas];\n\
    setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r2, 112; @%p0 bra L_done;\n\
    mov.u32 %r3, %ctaid.x; setp.ge.u32 %p0, %r3, %r2; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_probs_inout_f32]; ld.param.u64 %rd1, [param_stage_buf];\n\
    ld.param.f32 %f0, [param_temperature]; ld.param.f32 %f1, [param_top_p];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    mov.u64 %rd2, s_hist; mov.u64 %rd3, s_red;\n\
    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
    mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f3F800000;\n\
    mul.wide.u32 %rd4, %r4, 4; add.u64 %rd5, %rd2, %rd4; st.shared.f32 [%rd5], %f7;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r11, 0xffffffff;\n\
    setp.lt.u32 %p0, %r4, %r2; @!%p0 bra L_gmw;\n\
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f6, [%rd6]; ld.global.u32 %r11, [%rd6+512];\n\
L_gmw:\n    mov.u32 %r14, 16;\n\
L_gmwl:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_gms;\n\
    mov.b32 %r15, %f6;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f10, %r16;\n\
    shfl.sync.bfly.b32 %r17, %r11, %r14, 31, 0xffffffff;\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r17, %r11;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r11, %r17, %r11, %p9;\n\
    shr.u32 %r14, %r14, 1; bra L_gmwl;\n\
L_gms:\n    setp.eq.u32 %p0, %r6, 0; @!%p0 bra L_gmb1;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; st.shared.f32 [%rd6], %f6; st.shared.u32 [%rd6+32], %r11;\n\
L_gmb1:\n    bar.sync 0; setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_gmb2;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r11, 0xffffffff; mov.u32 %r12, 0;\n\
L_gmbr:\n    setp.ge.u32 %p0, %r12, 8; @%p0 bra L_gmbc;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f10, [%rd6]; ld.shared.u32 %r17, [%rd6+32];\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r17, %r11;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r11, %r17, %r11, %p9;\n\
    add.u32 %r12, %r12, 1; bra L_gmbr;\n\
L_gmbc:\n    st.shared.f32 [%rd3+64], %f6; st.shared.u32 [%rd3+68], %r11;\n\
    setp.eq.u32 %p0, %r3, 0; @!%p0 bra L_gmb2;\n\
    st.global.f32 [%rd1+5120], %f6; st.global.u32 [%rd1+5124], %r11;\n\
L_gmb2:\n    bar.sync 0; ld.shared.f32 %f6, [%rd3+64]; ld.shared.u32 %r11, [%rd3+68];\n\
    setp.eq.u32 %p0, %r11, 0xffffffff; @%p0 bra L_done;\n\
    mov.f32 %f13, 0f358637BD; abs.f32 %f10, %f0; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f0, %f7, %f0, %p3;\n\
    setp.le.f32 %p1, %f0, %f13; div.rn.f32 %f14, %f8, %f0; selp.f32 %f14, %f8, %f14, %p1;\n\
    abs.f32 %f10, %f1; mov.b32 %r7, %f10; setp.lt.u32 %p3, %r7, 0x7f800000;\n\
    setp.gt.f32 %p2, %f1, %f7; setp.lt.f32 %p4, %f1, %f8; and.pred %p10, %p2, %p4; and.pred %p10, %p10, %p3;\n\
    not.pred %p5, %p1; and.pred %p10, %p10, %p5;\n\
    add.u32 %r8, %r1, %r2; sub.u32 %r8, %r8, 1; div.u32 %r8, %r8, %r2;\n\
    mul.lo.u32 %r9, %r3, %r8; add.u32 %r10, %r9, %r8; min.u32 %r10, %r10, %r1;\n\
    mov.f32 %f15, 0f3FB8AA3B; mov.f32 %f16, 0fC2B00000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000;\n\
    add.u32 %r12, %r9, %r4;\n\
L_exp:\n    setp.ge.u32 %p0, %r12, %r10; @%p0 bra L_ew;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f11, [%rd6];\n\
    abs.f32 %f10, %f11; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_ebad;\n\
    sub.rn.f32 %f11, %f11, %f6; mul.rn.f32 %f11, %f11, %f14; max.f32 %f11, %f11, %f16; min.f32 %f11, %f11, %f7;\n\
    mul.rn.f32 %f12, %f11, %f15; ex2.approx.f32 %f12, %f12; st.global.f32 [%rd6], %f12;\n\
    add.rn.f32 %f17, %f17, %f12; setp.gt.f32 %p6, %f12, %f7; @!%p6 bra L_en;\n\
    fma.rn.f32 %f18, %f12, %f11, %f18;\n\
    @!%p10 bra L_en;\n\
    mov.b32 %r18, %f12; setp.ge.u32 %p7, %r18, 0x3f800000; setp.le.u32 %p8, %r18, 0x2f800000;\n\
    sub.u32 %r19, %r18, 0x2f800000; shr.u32 %r19, %r19, 20;\n\
    selp.u32 %r19, 0, %r19, %p8; selp.u32 %r19, 255, %r19, %p7;\n\
    mul.wide.u32 %rd7, %r19, 4; add.u64 %rd8, %rd2, %rd7; atom.shared.add.f32 %f19, [%rd8], %f12; bra L_en;\n\
L_ebad:\n    st.global.f32 [%rd6], %f7;\n\
L_en:\n    add.u32 %r12, %r12, 256; bra L_exp;\n\
L_ew:\n    mov.u32 %r14, 16;\n\
L_ewl:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_es;\n\
    mov.b32 %r15, %f17;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f10, %r16; add.rn.f32 %f17, %f17, %f10;\n\
    mov.b32 %r15, %f18;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f10, %r16; add.rn.f32 %f18, %f18, %f10;\n\
    shr.u32 %r14, %r14, 1; bra L_ewl;\n\
L_es:\n    setp.eq.u32 %p0, %r6, 0; @!%p0 bra L_eb1;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; st.shared.f32 [%rd6], %f17; st.shared.f32 [%rd6+32], %f18;\n\
L_eb1:\n    bar.sync 0; setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_hg;\n\
    mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.u32 %r12, 0;\n\
L_ebr:\n    setp.ge.u32 %p0, %r12, 8; @%p0 bra L_ebc;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f10, [%rd6]; add.rn.f32 %f17, %f17, %f10;\n\
    ld.shared.f32 %f10, [%rd6+32]; add.rn.f32 %f18, %f18, %f10; add.u32 %r12, %r12, 1; bra L_ebr;\n\
L_ebc:\n    mul.wide.u32 %rd5, %r3, 4; add.u64 %rd6, %rd1, %rd5;\n\
    st.global.f32 [%rd6+1024], %f17; st.global.f32 [%rd6+1536], %f18;\n\
L_hg:\n    @!%p10 bra L_done;\n\
    add.u64 %rd5, %rd2, %rd4; ld.shared.f32 %f12, [%rd5]; setp.gt.f32 %p6, %f12, %f7; @!%p6 bra L_done;\n\
    add.u64 %rd6, %rd1, %rd4; atom.global.add.f32 %f19, [%rd6+2048], %f12;\n\
L_done:\n    ret;\n}\n\0";

/// Stage 3: multi-CTA (`grid=[B,1,1]`, `block=[256,1,1]`) L1 bin resolution + L2 256-bin fine
/// log-radix histogram inside winning L1 bin (`~0.03%` relative precision across `[2^-32, 1.0]`).
pub const GPU_SAMPLE_P3_FINE_HIST_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_gpu_sample_p3_fine_hist_f32(\n\
    .param .u64 param_probs_in_f32,\n    .param .u64 param_stage_buf,\n\
    .param .u32 param_vocab_size,\n    .param .u32 param_num_ctas,\n\
    .param .f32 param_top_p\n)\n{\n\
    .shared .align 4 .f32 s_hist[256];\n\
    .shared .align 4 .b8 s_red[64];\n\
    .reg .pred %p<9>;\n    .reg .b32 %r<22>;\n    .reg .b64 %rd<10>;\n    .reg .f32 %f<12>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size]; ld.param.u32 %r2, [param_num_ctas];\n\
    setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r2, 112; @%p0 bra L_done;\n\
    mov.u32 %r3, %ctaid.x; setp.ge.u32 %p0, %r3, %r2; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_probs_in_f32]; ld.param.u64 %rd1, [param_stage_buf];\n\
    ld.param.f32 %f1, [param_top_p];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    mov.u64 %rd2, s_hist; mov.u64 %rd3, s_red;\n\
    ld.global.u32 %r11, [%rd1+5124]; setp.eq.u32 %p0, %r11, 0xffffffff; @%p0 bra L_done;\n\
    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31; mov.f32 %f7, 0f00000000;\n\
    mul.wide.u32 %rd4, %r4, 4; add.u64 %rd5, %rd2, %rd4; st.shared.f32 [%rd5], %f7;\n\
    mov.f32 %f2, 0f00000000; setp.lt.u32 %p0, %r4, %r2; @!%p0 bra L_zw;\n\
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f2, [%rd6+1024];\n\
L_zw:\n    mov.u32 %r14, 16;\n\
L_zwl:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_zs;\n\
    mov.b32 %r15, %f2;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f3, %r16; add.rn.f32 %f2, %f2, %f3;\n\
    shr.u32 %r14, %r14, 1; bra L_zwl;\n\
L_zs:\n    setp.eq.u32 %p0, %r6, 0; @!%p0 bra L_zb1;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; st.shared.f32 [%rd6], %f2;\n\
L_zb1:\n    bar.sync 0; setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_zb2;\n\
    mov.f32 %f2, 0f00000000; mov.u32 %r12, 0;\n\
L_zbr:\n    setp.ge.u32 %p0, %r12, 8; @%p0 bra L_cscan;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f3, [%rd6]; add.rn.f32 %f2, %f2, %f3; add.u32 %r12, %r12, 1; bra L_zbr;\n\
L_cscan:\n    mul.rn.f32 %f4, %f1, %f2; mov.f32 %f5, 0f00000000; mov.u32 %r13, 255; mov.u32 %r17, 0;\n\
L_csl:\n    mul.wide.u32 %rd5, %r13, 4; add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f6, [%rd6+2048];\n\
    add.rn.f32 %f8, %f5, %f6; setp.ge.f32 %p1, %f8, %f4; @%p1 bra L_csf;\n\
    mov.f32 %f5, %f8; setp.eq.u32 %p2, %r13, 0; @%p2 bra L_csf; sub.u32 %r13, %r13, 1; bra L_csl;\n\
L_csf:\n    mov.u32 %r17, %r13; shl.b32 %r18, %r17, 20; add.u32 %r18, %r18, 0x2f800000;\n\
    st.shared.u32 [%rd3+32], %r18; st.shared.u32 [%rd3+36], %r17; st.shared.f32 [%rd3+40], %f2;\n\
    setp.eq.u32 %p0, %r3, 0; @!%p0 bra L_zb2;\n\
    st.global.u32 [%rd1+5136], %r18; st.global.f32 [%rd1+5140], %f5;\n\
L_zb2:\n    bar.sync 0; ld.shared.u32 %r18, [%rd3+32]; ld.shared.u32 %r17, [%rd3+36]; ld.shared.f32 %f2, [%rd3+40];\n\
    setp.le.f32 %p0, %f2, %f7; @%p0 bra L_done;\n\
    add.u32 %r19, %r18, 0x00100000; setp.eq.u32 %p5, %r17, 255;\n\
    add.u32 %r8, %r1, %r2; sub.u32 %r8, %r8, 1; div.u32 %r8, %r8, %r2;\n\
    mul.lo.u32 %r9, %r3, %r8; add.u32 %r10, %r9, %r8; min.u32 %r10, %r10, %r1; add.u32 %r12, %r9, %r4;\n\
L_floop:\n    setp.ge.u32 %p0, %r12, %r10; @%p0 bra L_fsync;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f9, [%rd6];\n\
    setp.gt.f32 %p1, %f9, %f7; @!%p1 bra L_fnext;\n\
    mov.b32 %r20, %f9; setp.lt.u32 %p2, %r20, %r18; @%p2 bra L_fnext;\n\
    setp.lt.u32 %p3, %r20, %r19; or.pred %p4, %p3, %p5; @!%p4 bra L_fnext;\n\
    sub.u32 %r21, %r20, %r18; shr.u32 %r21, %r21, 12; min.u32 %r21, %r21, 255;\n\
    mul.wide.u32 %rd7, %r21, 4; add.u64 %rd8, %rd2, %rd7; atom.shared.add.f32 %f10, [%rd8], %f9;\n\
L_fnext:\n    add.u32 %r12, %r12, 256; bra L_floop;\n\
L_fsync:\n    bar.sync 0; add.u64 %rd5, %rd2, %rd4; ld.shared.f32 %f9, [%rd5];\n\
    setp.gt.f32 %p1, %f9, %f7; @!%p1 bra L_done;\n\
    add.u64 %rd6, %rd1, %rd4; atom.global.add.f32 %f10, [%rd6+3072], %f9;\n\
L_done:\n    ret;\n}\n\0";

/// Stage 4: multi-CTA (`grid=[B,1,1]`, `block=[256,1,1]`) exact `tau_e` resolution + per-block
/// kept probability mass & last kept token index (`0` thread-0 full-vocab scan!).
pub const GPU_SAMPLE_P4_KEPT_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_gpu_sample_p4_kept_f32(\n\
    .param .u64 param_probs_in_f32,\n    .param .u64 param_stage_buf,\n\
    .param .u32 param_vocab_size,\n    .param .u32 param_num_ctas,\n\
    .param .f32 param_top_p,\n    .param .f32 param_min_p\n)\n{\n\
    .shared .align 4 .b8 s_red[96];\n\
    .reg .pred %p<10>;\n    .reg .b32 %r<22>;\n    .reg .b64 %rd<10>;\n    .reg .f32 %f<18>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size]; ld.param.u32 %r2, [param_num_ctas];\n\
    setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r2, 112; @%p0 bra L_done;\n\
    mov.u32 %r3, %ctaid.x; setp.ge.u32 %p0, %r3, %r2; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_probs_in_f32]; ld.param.u64 %rd1, [param_stage_buf];\n\
    ld.param.f32 %f1, [param_top_p]; ld.param.f32 %f2, [param_min_p];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; mov.u64 %rd3, s_red;\n\
    ld.global.u32 %r11, [%rd1+5124]; setp.eq.u32 %p0, %r11, 0xffffffff; @%p0 bra L_done;\n\
    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
    mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f3F800000;\n\
    mul.wide.u32 %rd4, %r4, 4;\n\
    mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000;\n\
    setp.lt.u32 %p0, %r4, %r2; @!%p0 bra L_zw;\n\
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f3, [%rd6+1024]; ld.global.f32 %f4, [%rd6+1536];\n\
L_zw:\n    mov.u32 %r14, 16;\n\
L_zwl:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_zs;\n\
    mov.b32 %r15, %f3;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f5, %r16; add.rn.f32 %f3, %f3, %f5;\n\
    mov.b32 %r15, %f4;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f5, %r16; add.rn.f32 %f4, %f4, %f5;\n\
    shr.u32 %r14, %r14, 1; bra L_zwl;\n\
L_zs:\n    setp.eq.u32 %p0, %r6, 0; @!%p0 bra L_zb1;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; st.shared.f32 [%rd6], %f3; st.shared.f32 [%rd6+32], %f4;\n\
L_zb1:\n    bar.sync 0; setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_zb2;\n\
    mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.u32 %r12, 0;\n\
L_zbr:\n    setp.ge.u32 %p0, %r12, 8; @%p0 bra L_tau;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f5, [%rd6]; add.rn.f32 %f3, %f3, %f5;\n\
    ld.shared.f32 %f5, [%rd6+32]; add.rn.f32 %f4, %f4, %f5; add.u32 %r12, %r12, 1; bra L_zbr;\n\
L_tau:\n    abs.f32 %f5, %f2; mov.b32 %r7, %f5; setp.ge.u32 %p1, %r7, 0x7f800000; selp.f32 %f2, %f7, %f2, %p1;\n\
    max.f32 %f2, %f2, %f7; min.f32 %f2, %f2, %f8; mov.f32 %f9, %f2;\n\
    abs.f32 %f5, %f1; mov.b32 %r7, %f5; setp.lt.u32 %p1, %r7, 0x7f800000;\n\
    setp.gt.f32 %p2, %f1, %f7; setp.lt.f32 %p3, %f1, %f8; and.pred %p1, %p1, %p2; and.pred %p1, %p1, %p3;\n\
    setp.gt.f32 %p4, %f3, %f7; and.pred %p1, %p1, %p4; @!%p1 bra L_taus;\n\
    ld.global.u32 %r18, [%rd1+5136]; ld.global.f32 %f10, [%rd1+5140]; mul.rn.f32 %f11, %f1, %f3; mov.u32 %r13, 255;\n\
L_fsl:\n    mul.wide.u32 %rd5, %r13, 4; add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f12, [%rd6+3072];\n\
    add.rn.f32 %f10, %f10, %f12; setp.ge.f32 %p5, %f10, %f11; @%p5 bra L_fsf;\n\
    setp.eq.u32 %p6, %r13, 0; @%p6 bra L_fsf; sub.u32 %r13, %r13, 1; bra L_fsl;\n\
L_fsf:\n    shl.b32 %r19, %r13, 12; add.u32 %r19, %r18, %r19; mov.b32 %f12, %r19; max.f32 %f9, %f9, %f12;\n\
L_taus:\n    st.shared.f32 [%rd3+64], %f9; st.shared.f32 [%rd3+68], %f3;\n\
    setp.eq.u32 %p0, %r3, 0; @!%p0 bra L_zb2;\n\
    div.rn.f32 %f13, %f8, %f3; mov.f32 %f14, 0f3F317218; mov.f32 %f15, 0f00000000;\n\
    setp.le.u32 %p1, %r1, 1; @%p1 bra L_hsto;\n\
    setp.le.f32 %p1, %f3, %f7; @%p1 bra L_hsto;\n\
    lg2.approx.f32 %f15, %f3; mul.rn.f32 %f15, %f15, %f14; mul.rn.f32 %f16, %f4, %f13; sub.rn.f32 %f15, %f15, %f16;\n\
    cvt.rn.f32.u32 %f16, %r1; lg2.approx.f32 %f16, %f16; mul.rn.f32 %f16, %f16, %f14;\n\
    div.rn.f32 %f15, %f15, %f16; max.f32 %f15, %f15, %f7; min.f32 %f15, %f15, %f8;\n\
L_hsto:\n    st.global.f32 [%rd1+5128], %f3; st.global.f32 [%rd1+5132], %f15;\n\
    st.global.f32 [%rd1+5144], %f9; st.global.f32 [%rd1+5148], %f13;\n\
L_zb2:\n    bar.sync 0; ld.shared.f32 %f9, [%rd3+64]; ld.shared.f32 %f3, [%rd3+68];\n\
    setp.le.f32 %p0, %f3, %f7; @%p0 bra L_done;\n\
    add.u32 %r8, %r1, %r2; sub.u32 %r8, %r8, 1; div.u32 %r8, %r8, %r2;\n\
    mul.lo.u32 %r9, %r3, %r8; add.u32 %r10, %r9, %r8; min.u32 %r10, %r10, %r1;\n\
    mov.f32 %f17, 0f00000000; mov.u32 %r20, 0xffffffff; add.u32 %r12, %r9, %r4;\n\
L_kloop:\n    setp.ge.u32 %p0, %r12, %r10; @%p0 bra L_kw;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f12, [%rd6];\n\
    setp.ge.f32 %p6, %f12, %f9; setp.eq.u32 %p7, %r12, %r11; or.pred %p8, %p6, %p7; @!%p8 bra L_kn;\n\
    add.rn.f32 %f17, %f17, %f12; mov.u32 %r20, %r12;\n\
L_kn:\n    add.u32 %r12, %r12, 256; bra L_kloop;\n\
L_kw:\n    mov.u32 %r14, 16;\n\
L_kwl:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_ks;\n\
    mov.b32 %r15, %f17;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f5, %r16; add.rn.f32 %f17, %f17, %f5;\n\
    shfl.sync.bfly.b32 %r21, %r20, %r14, 31, 0xffffffff;\n\
    setp.ne.u32 %p6, %r21, 0xffffffff; setp.eq.u32 %p7, %r20, 0xffffffff; setp.gt.u32 %p8, %r21, %r20;\n\
    or.pred %p9, %p7, %p8; and.pred %p9, %p6, %p9; selp.u32 %r20, %r21, %r20, %p9;\n\
    shr.u32 %r14, %r14, 1; bra L_kwl;\n\
L_ks:\n    setp.eq.u32 %p0, %r6, 0; @!%p0 bra L_kb1;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; st.shared.f32 [%rd6], %f17; st.shared.u32 [%rd6+32], %r20;\n\
L_kb1:\n    bar.sync 0; setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_done;\n\
    mov.f32 %f17, 0f00000000; mov.u32 %r20, 0xffffffff; mov.u32 %r12, 0;\n\
L_kbr:\n    setp.ge.u32 %p0, %r12, 8; @%p0 bra L_kbc;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f5, [%rd6]; add.rn.f32 %f17, %f17, %f5;\n\
    ld.shared.u32 %r21, [%rd6+32];\n\
    setp.ne.u32 %p6, %r21, 0xffffffff; setp.eq.u32 %p7, %r20, 0xffffffff; setp.gt.u32 %p8, %r21, %r20;\n\
    or.pred %p9, %p7, %p8; and.pred %p9, %p6, %p9; selp.u32 %r20, %r21, %r20, %p9;\n\
    add.u32 %r12, %r12, 1; bra L_kbr;\n\
L_kbc:\n    mul.wide.u32 %rd5, %r3, 4; add.u64 %rd6, %rd1, %rd5;\n\
    st.global.f32 [%rd6+4096], %f17; st.global.u32 [%rd6+4608], %r20;\n\
L_done:\n    ret;\n}\n\0";

/// Stage 5: single-CTA (`grid=[1,1,1]`, `block=[256,1,1]`) block-prefix select (`<= 112` blocks)
/// + 256-thread parallel inclusive-scan CDF over ONLY the unique winning block (`<= 9` iters for
/// `248,320` vocab) writing `16 B` `GpuSamplerStats16`.
pub const GPU_SAMPLE_P5_PICK_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_gpu_sample_p5_pick_f32(\n\
    .param .u64 param_probs_in_f32,\n    .param .u64 param_stage_buf,\n\
    .param .u64 param_out_stats_16b,\n    .param .u32 param_vocab_size,\n\
    .param .u32 param_num_ctas,\n    .param .f32 param_temperature,\n\
    .param .f32 param_top_p,\n    .param .u64 param_seed\n)\n{\n\
    .shared .align 4 .b8 s_buf[128];\n\
    .reg .pred %p<10>;\n    .reg .b32 %r<26>;\n    .reg .b64 %rd<16>;\n    .reg .f32 %f<22>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size]; ld.param.u32 %r2, [param_num_ctas];\n\
    setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r2, 112; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_probs_in_f32]; ld.param.u64 %rd1, [param_stage_buf];\n\
    ld.param.u64 %rd2, [param_out_stats_16b]; ld.param.u64 %rd4, [param_seed];\n\
    ld.param.f32 %f0, [param_temperature]; ld.param.f32 %f1, [param_top_p];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    mov.u64 %rd3, s_buf; mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
    mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f3F800000;\n\
    ld.global.u32 %r11, [%rd1+5124]; setp.eq.u32 %p0, %r11, 0xffffffff; @%p0 bra L_zout;\n\
    mov.f32 %f13, 0f358637BD; abs.f32 %f10, %f0; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f0, %f7, %f0, %p3;\n\
    setp.le.f32 %p1, %f0, %f13;\n\
    abs.f32 %f10, %f1; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f1, %f8, %f1, %p3;\n\
    setp.le.f32 %p2, %f1, %f7; or.pred %p1, %p1, %p2; @%p1 bra L_greedy;\n\
    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_psync;\n\
    ld.global.f32 %f2, [%rd1+5128]; ld.global.f32 %f3, [%rd1+5132];\n\
    ld.global.f32 %f9, [%rd1+5144]; ld.global.f32 %f14, [%rd1+5148];\n\
    setp.le.f32 %p3, %f2, %f7; @%p3 bra L_pdeg;\n\
    mov.f32 %f4, 0f00000000; mov.u32 %r15, %r11; mov.u32 %r12, 0;\n\
L_ksum:\n    setp.ge.u32 %p4, %r12, %r2; @%p4 bra L_kdone;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd1, %rd5;\n\
    ld.global.f32 %f5, [%rd6+4096]; ld.global.u32 %r16, [%rd6+4608];\n\
    add.rn.f32 %f4, %f4, %f5; setp.ne.u32 %p5, %r16, 0xffffffff; selp.u32 %r15, %r16, %r15, %p5;\n\
    add.u32 %r12, %r12, 1; bra L_ksum;\n\
L_kdone:\n    setp.le.f32 %p3, %f4, %f7; @%p3 bra L_pkeep;\n\
    mov.u64 %rd10, 0x9E3779B97F4A7C15; setp.eq.u64 %p4, %rd4, 0; selp.u64 %rd11, %rd10, %rd4, %p4;\n\
    shr.b64 %rd12, %rd11, 12; xor.b64 %rd11, %rd11, %rd12; shl.b64 %rd12, %rd11, 25; xor.b64 %rd11, %rd11, %rd12;\n\
    shr.b64 %rd12, %rd11, 27; xor.b64 %rd11, %rd11, %rd12; mov.u64 %rd13, 0x2545F4914F6CDD1D; mul.lo.u64 %rd11, %rd11, %rd13;\n\
    shr.b64 %rd12, %rd11, 40; cvt.u32.u64 %r14, %rd12; cvt.rn.f32.u32 %f10, %r14; mov.f32 %f11, 0f33800000; mul.rn.f32 %f10, %f10, %f11;\n\
    mul.rn.f32 %f10, %f10, %f4; mov.f32 %f6, 0f00000000; mov.u32 %r17, 0xffffffff; mov.u32 %r12, 0;\n\
L_bfind:\n    setp.ge.u32 %p4, %r12, %r2; @%p4 bra L_bfdone;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd1, %rd5; ld.global.f32 %f5, [%rd6+4096];\n\
    add.rn.f32 %f12, %f6, %f5; setp.gt.f32 %p5, %f12, %f10; @%p5 bra L_bfhit;\n\
    mov.f32 %f6, %f12; add.u32 %r12, %r12, 1; bra L_bfind;\n\
L_bfhit:\n    mov.u32 %r17, %r12;\n\
L_bfdone:\n    st.shared.u32 [%rd3+64], %r17; st.shared.f32 [%rd3+68], %f6;\n\
    st.shared.f32 [%rd3+72], %f10; st.shared.u32 [%rd3+76], %r15;\n\
    st.shared.f32 [%rd3+80], %f9; st.shared.f32 [%rd3+84], %f14; st.shared.f32 [%rd3+88], %f3; bra L_psync;\n\
L_pkeep:\n    st.global.u32 [%rd2], %r11; st.global.f32 [%rd2+4], %f14; st.global.f32 [%rd2+8], %f3; st.global.f32 [%rd2+12], %f14;\n\
    mov.u32 %r17, 0xfffffffe; st.shared.u32 [%rd3+64], %r17; bra L_psync;\n\
L_pdeg:\n    st.global.u32 [%rd2], %r11; st.global.f32 [%rd2+4], %f8; st.global.f32 [%rd2+8], %f7; st.global.f32 [%rd2+12], %f8;\n\
    mov.u32 %r17, 0xfffffffe; st.shared.u32 [%rd3+64], %r17;\n\
L_psync:\n    bar.sync 0; ld.shared.u32 %r17, [%rd3+64]; setp.eq.u32 %p0, %r17, 0xfffffffe; @%p0 bra L_done;\n\
    ld.shared.f32 %f6, [%rd3+68]; ld.shared.f32 %f10, [%rd3+72]; ld.shared.u32 %r15, [%rd3+76];\n\
    ld.shared.f32 %f9, [%rd3+80]; ld.shared.f32 %f14, [%rd3+84]; ld.shared.f32 %f3, [%rd3+88];\n\
    setp.eq.u32 %p0, %r17, 0xffffffff; @%p0 bra L_emit;\n\
    add.u32 %r8, %r1, %r2; sub.u32 %r8, %r8, 1; div.u32 %r8, %r8, %r2;\n\
    mul.lo.u32 %r9, %r17, %r8; add.u32 %r10, %r9, %r8; min.u32 %r10, %r10, %r1; mov.u32 %r12, %r9;\n\
L_chunk:\n    setp.ge.u32 %p0, %r12, %r10; @%p0 bra L_emit;\n\
    add.u32 %r18, %r12, %r4; setp.lt.u32 %p3, %r18, %r10; mov.f32 %f16, 0f00000000; setp.eq.u32 %p4, %r0, 0;\n\
    @!%p3 bra L_scw;\n\
    mul.wide.u32 %rd5, %r18, 4; add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f17, [%rd6];\n\
    setp.ge.f32 %p5, %f17, %f9; setp.eq.u32 %p6, %r18, %r11; or.pred %p4, %p5, %p6;\n\
    selp.f32 %f16, %f17, %f7, %p4;\n\
L_scw:\n    mov.f32 %f18, %f16;\n\
    mov.b32 %r19, %f18;\n    shfl.sync.up.b32 %r20, %r19, 1, 0, 0xffffffff;\n    mov.b32 %f19, %r20; setp.ge.u32 %p5, %r6, 1; selp.f32 %f19, %f19, %f7, %p5; add.rn.f32 %f18, %f18, %f19;\n\
    mov.b32 %r19, %f18;\n    shfl.sync.up.b32 %r20, %r19, 2, 0, 0xffffffff;\n    mov.b32 %f19, %r20; setp.ge.u32 %p5, %r6, 2; selp.f32 %f19, %f19, %f7, %p5; add.rn.f32 %f18, %f18, %f19;\n\
    mov.b32 %r19, %f18;\n    shfl.sync.up.b32 %r20, %r19, 4, 0, 0xffffffff;\n    mov.b32 %f19, %r20; setp.ge.u32 %p5, %r6, 4; selp.f32 %f19, %f19, %f7, %p5; add.rn.f32 %f18, %f18, %f19;\n\
    mov.b32 %r19, %f18;\n    shfl.sync.up.b32 %r20, %r19, 8, 0, 0xffffffff;\n    mov.b32 %f19, %r20; setp.ge.u32 %p5, %r6, 8; selp.f32 %f19, %f19, %f7, %p5; add.rn.f32 %f18, %f18, %f19;\n\
    mov.b32 %r19, %f18;\n    shfl.sync.up.b32 %r20, %r19, 16, 0, 0xffffffff;\n    mov.b32 %f19, %r20; setp.ge.u32 %p5, %r6, 16; selp.f32 %f19, %f19, %f7, %p5; add.rn.f32 %f18, %f18, %f19;\n\
    setp.eq.u32 %p5, %r6, 31; @!%p5 bra L_sc1;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; st.shared.f32 [%rd6], %f18;\n\
L_sc1:\n    setp.eq.u32 %p5, %r4, 0; @!%p5 bra L_sc2;\n\
    mov.u32 %r21, 0xffffffff; st.shared.u32 [%rd3+96], %r21;\n\
L_sc2:\n    bar.sync 0; setp.eq.u32 %p5, %r4, 0; @!%p5 bra L_sc3;\n\
    mov.f32 %f20, 0f00000000; mov.u32 %r22, 0;\n\
L_wpre:\n    setp.ge.u32 %p6, %r22, 8; @%p6 bra L_wpred;\n\
    mul.wide.u32 %rd5, %r22, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f21, [%rd6];\n\
    st.shared.f32 [%rd6+32], %f20; add.rn.f32 %f20, %f20, %f21; add.u32 %r22, %r22, 1; bra L_wpre;\n\
L_wpred:\n    st.shared.f32 [%rd3+100], %f20;\n\
L_sc3:\n    bar.sync 0; mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f20, [%rd6+32];\n\
    add.rn.f32 %f18, %f18, %f20; add.rn.f32 %f18, %f18, %f6;\n\
    setp.gt.f32 %p5, %f18, %f10; and.pred %p5, %p5, %p4; @!%p5 bra L_sc4;\n\
    atom.shared.min.u32 %r23, [%rd3+96], %r4;\n\
L_sc4:\n    bar.sync 0; ld.shared.u32 %r24, [%rd3+96]; setp.ne.u32 %p5, %r24, 0xffffffff; @%p5 bra L_hit;\n\
    ld.shared.f32 %f20, [%rd3+100]; add.rn.f32 %f6, %f6, %f20; add.u32 %r12, %r12, 256; bra L_chunk;\n\
L_hit:\n    add.u32 %r15, %r12, %r24;\n\
L_emit:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_done;\n\
    mul.wide.u32 %rd5, %r15, 4; add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f19, [%rd6]; mul.rn.f32 %f19, %f19, %f14;\n\
    st.global.u32 [%rd2], %r15; st.global.f32 [%rd2+4], %f14; st.global.f32 [%rd2+8], %f3; st.global.f32 [%rd2+12], %f19; bra L_done;\n\
L_greedy:\n    mul.wide.u32 %rd4, %r4, 4; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;\n\
    setp.lt.u32 %p0, %r4, %r2; @!%p0 bra L_gw;\n\
    add.u64 %rd6, %rd1, %rd4; ld.global.f32 %f2, [%rd6+1024]; ld.global.f32 %f3, [%rd6+1536];\n\
L_gw:\n    mov.u32 %r14, 16;\n\
L_gwl:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_gs;\n\
    mov.b32 %r15, %f2;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f5, %r16; add.rn.f32 %f2, %f2, %f5;\n\
    mov.b32 %r15, %f3;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f5, %r16; add.rn.f32 %f3, %f3, %f5;\n\
    shr.u32 %r14, %r14, 1; bra L_gwl;\n\
L_gs:\n    setp.eq.u32 %p0, %r6, 0; @!%p0 bra L_gb1;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd3, %rd5; st.shared.f32 [%rd6], %f2; st.shared.f32 [%rd6+32], %f3;\n\
L_gb1:\n    bar.sync 0; setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_done;\n\
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.u32 %r12, 0;\n\
L_gbr:\n    setp.ge.u32 %p0, %r12, 8; @%p0 bra L_gbc;\n\
    mul.wide.u32 %rd5, %r12, 4; add.u64 %rd6, %rd3, %rd5; ld.shared.f32 %f5, [%rd6]; add.rn.f32 %f2, %f2, %f5;\n\
    ld.shared.f32 %f5, [%rd6+32]; add.rn.f32 %f3, %f3, %f5; add.u32 %r12, %r12, 1; bra L_gbr;\n\
L_gbc:\n    setp.le.f32 %p0, %f2, %f7; @%p0 bra L_gdeg;\n\
    div.rn.f32 %f14, %f8, %f2; mov.f32 %f15, 0f00000000; setp.le.u32 %p1, %r1, 1; @%p1 bra L_gem;\n\
    mov.f32 %f16, 0f3F317218; lg2.approx.f32 %f15, %f2; mul.rn.f32 %f15, %f15, %f16; mul.rn.f32 %f17, %f3, %f14; sub.rn.f32 %f15, %f15, %f17;\n\
    cvt.rn.f32.u32 %f17, %r1; lg2.approx.f32 %f17, %f17; mul.rn.f32 %f17, %f17, %f16;\n\
    div.rn.f32 %f15, %f15, %f17; max.f32 %f15, %f15, %f7; min.f32 %f15, %f15, %f8;\n\
L_gem:\n    st.global.u32 [%rd2], %r11; st.global.f32 [%rd2+4], %f14; st.global.f32 [%rd2+8], %f15; st.global.f32 [%rd2+12], %f14; bra L_done;\n\
L_gdeg:\n    st.global.u32 [%rd2], %r11; st.global.f32 [%rd2+4], %f8; st.global.f32 [%rd2+8], %f7; st.global.f32 [%rd2+12], %f8; bra L_done;\n\
L_zout:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_done;\n\
    mov.u32 %r6, 0; st.global.u32 [%rd2], %r6; st.global.f32 [%rd2+4], %f8; st.global.f32 [%rd2+8], %f7; st.global.f32 [%rd2+12], %f8;\n\
L_done:\n    ret;\n}\n\0";

/// Legacy single-block module ID kept for backwards-compatible direct PTX launch tests.
pub const BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID: &str = "__builtin_gpu_sample_token_f32";
/// Legacy single-block entry symbol.
pub const GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL: &str = "daehan_gpu_sample_token_f32";

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) single-block (`256`
/// threads) GPU parallel sampler (kept for backwards compatibility; production
/// `GpuParallelSampler` executes the Multi-CTA `P1..P5` pipeline above).
pub const GPU_SAMPLE_TOKEN_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_gpu_sample_token_f32(\n\
    .param .u64 param_logits_f32,\n    .param .u64 param_token_counts_u32,\n\
    .param .u64 param_probs_scratch_f32,\n    .param .u64 param_out_stats_16b,\n\
    .param .u32 param_vocab_size,\n    .param .f32 param_temperature,\n\
    .param .f32 param_top_p,\n    .param .f32 param_min_p,\n\
    .param .f32 param_presence_penalty,\n    .param .f32 param_frequency_penalty,\n\
    .param .f32 param_repetition_penalty,\n    .param .u64 param_seed\n)\n{\n\
    .shared .align 8 .b8 s_red[192];\n\
    .reg .pred %p<11>;\n    .reg .b32 %r<22>;\n    .reg .b64 %rd<16>;\n    .reg .f32 %f<26>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 256; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size]; setp.eq.u32 %p0, %r1, 0; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_logits_f32]; ld.param.u64 %rd1, [param_token_counts_u32];\n\
    ld.param.u64 %rd2, [param_probs_scratch_f32]; ld.param.u64 %rd3, [param_out_stats_16b];\n\
    ld.param.f32 %f0, [param_temperature]; ld.param.f32 %f1, [param_top_p]; ld.param.f32 %f2, [param_min_p];\n\
    ld.param.f32 %f3, [param_presence_penalty]; ld.param.f32 %f4, [param_frequency_penalty];\n\
    ld.param.f32 %f5, [param_repetition_penalty]; ld.param.u64 %rd4, [param_seed];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3; mov.u64 %rd5, s_red;\n\
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r5, 0xffffffff; mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f3F800000;\n\
    abs.f32 %f10, %f3; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f3, %f7, %f3, %p3;\n\
    abs.f32 %f10, %f4; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f4, %f7, %f4, %p3;\n\
    abs.f32 %f10, %f5; mov.b32 %r7, %f10; setp.lt.u32 %p3, %r7, 0x7f800000;\n\
    setp.gt.f32 %p1, %f5, %f7; setp.ne.f32 %p2, %f5, %f8; and.pred %p1, %p1, %p2; and.pred %p1, %p1, %p3; mov.u32 %r6, %r2;\n\
L_p1:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_p1w;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd0, %rd6; ld.global.f32 %f9, [%rd7];\n\
    abs.f32 %f10, %f9; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_p1b;\n\
    add.u64 %rd8, %rd1, %rd6; ld.global.u32 %r8, [%rd8]; setp.eq.u32 %p4, %r8, 0; @%p4 bra L_p1c;\n\
    @!%p1 bra L_p1f; setp.gt.f32 %p5, %f9, %f7; div.rn.f32 %f11, %f9, %f5; mul.rn.f32 %f12, %f9, %f5;\n\
    selp.f32 %f9, %f11, %f12, %p5;\n\
L_p1f:\n    cvt.rn.f32.u32 %f11, %r8; mul.rn.f32 %f11, %f11, %f4; sub.rn.f32 %f9, %f9, %f11; sub.rn.f32 %f9, %f9, %f3;\n\
    abs.f32 %f10, %f9; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_p1b;\n\
L_p1c:\n    add.u64 %rd9, %rd2, %rd6; st.global.f32 [%rd9], %f9;\n\
    setp.gt.f32 %p6, %f9, %f6; setp.eq.f32 %p7, %f9, %f6; setp.lt.u32 %p8, %r6, %r5;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f9, %f6, %p9; selp.u32 %r5, %r6, %r5, %p9; bra L_p1n;\n\
L_p1b:\n    mov.f32 %f10, 0f7FC00000; add.u64 %rd9, %rd2, %rd6; st.global.f32 [%rd9], %f10;\n\
L_p1n:\n    add.u32 %r6, %r6, 256; bra L_p1;\n\
L_p1w:\n    mov.u32 %r9, 16;\n\
L_p1wl:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_p1s;\n\
    mov.b32 %r10, %f6;\n    shfl.sync.bfly.b32 %r11, %r10, %r9, 31, 0xffffffff;\n    mov.b32 %f10, %r11;\n\
    shfl.sync.bfly.b32 %r12, %r5, %r9, 31, 0xffffffff;\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r12, %r5;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r5, %r12, %r5, %p9;\n\
    shr.u32 %r9, %r9, 1; bra L_p1wl;\n\
L_p1s:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_p1b1;\n\
    mul.wide.u32 %rd6, %r3, 4; add.u64 %rd7, %rd5, %rd6; st.shared.f32 [%rd7], %f6; st.shared.u32 [%rd7+32], %r5;\n\
L_p1b1:\n    bar.sync 0; setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_p1b2;\n\
    mov.f32 %f6, 0fFF800000; mov.u32 %r5, 0xffffffff; mov.u32 %r6, 0;\n\
L_p1br:\n    setp.ge.u32 %p0, %r6, 8; @%p0 bra L_p1bc;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd5, %rd6; ld.shared.f32 %f10, [%rd7]; ld.shared.u32 %r12, [%rd7+32];\n\
    setp.gt.f32 %p6, %f10, %f6; setp.eq.f32 %p7, %f10, %f6; setp.lt.u32 %p8, %r12, %r5;\n\
    and.pred %p9, %p7, %p8; or.pred %p9, %p6, %p9; selp.f32 %f6, %f10, %f6, %p9; selp.u32 %r5, %r12, %r5, %p9;\n\
    add.u32 %r6, %r6, 1; bra L_p1br;\n\
L_p1bc:\n    st.shared.f32 [%rd5+64], %f6; st.shared.u32 [%rd5+68], %r5;\n\
L_p1b2:\n    bar.sync 0; ld.shared.f32 %f6, [%rd5+64]; ld.shared.u32 %r5, [%rd5+68];\n\
    setp.eq.u32 %p0, %r5, 0xffffffff; @%p0 bra L_zout;\n\
    mov.f32 %f13, 0f358637BD; abs.f32 %f10, %f0; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; selp.f32 %f0, %f7, %f0, %p3;\n\
    setp.le.f32 %p10, %f0, %f13; div.rn.f32 %f14, %f8, %f0; selp.f32 %f14, %f8, %f14, %p10;\n\
    mov.f32 %f15, 0f3FB8AA3B; mov.f32 %f16, 0fC2FC0000; mov.f32 %f17, 0f00000000; mov.u32 %r6, %r2;\n\
L_exp:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_ew;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f11, [%rd9];\n\
    abs.f32 %f10, %f11; mov.b32 %r7, %f10; setp.ge.u32 %p3, %r7, 0x7f800000; @%p3 bra L_ebad;\n\
    sub.rn.f32 %f11, %f11, %f6; mul.rn.f32 %f11, %f11, %f14; mul.rn.f32 %f11, %f11, %f15; max.f32 %f11, %f11, %f16; min.f32 %f11, %f11, %f7;\n\
    ex2.approx.f32 %f11, %f11; st.global.f32 [%rd9], %f11; add.rn.f32 %f17, %f17, %f11; bra L_en;\n\
L_ebad:\n    st.global.f32 [%rd9], %f7;\n\
L_en:\n    add.u32 %r6, %r6, 256; bra L_exp;\n\
L_ew:\n    mov.u32 %r9, 16;\n\
L_ewl:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_es;\n\
    mov.b32 %r10, %f17;\n    shfl.sync.bfly.b32 %r11, %r10, %r9, 31, 0xffffffff;\n    mov.b32 %f10, %r11; add.rn.f32 %f17, %f17, %f10; shr.u32 %r9, %r9, 1; bra L_ewl;\n\
L_es:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_eb1;\n\
    mul.wide.u32 %rd6, %r3, 4; add.u64 %rd7, %rd5, %rd6; st.shared.f32 [%rd7], %f17;\n\
L_eb1:\n    bar.sync 0; setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_eb2;\n\
    mov.f32 %f17, 0f00000000; mov.u32 %r6, 0;\n\
L_ebr:\n    setp.ge.u32 %p0, %r6, 8; @%p0 bra L_ebc;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd5, %rd6; ld.shared.f32 %f10, [%rd7]; add.rn.f32 %f17, %f17, %f10; add.u32 %r6, %r6, 1; bra L_ebr;\n\
L_ebc:\n    st.shared.f32 [%rd5+72], %f17;\n\
L_eb2:\n    bar.sync 0; ld.shared.f32 %f17, [%rd5+72]; setp.le.f32 %p0, %f17, %f7; @%p0 bra L_gdeg;\n\
    div.rn.f32 %f18, %f8, %f17; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f3F317218; mov.u32 %r6, %r2;\n\
L_nm:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_hw;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f11, [%rd9]; mul.rn.f32 %f11, %f11, %f18;\n\
    st.global.f32 [%rd9], %f11; setp.gt.f32 %p6, %f11, %f7; @!%p6 bra L_nmn;\n\
    lg2.approx.f32 %f24, %f11; mul.rn.f32 %f24, %f24, %f23; mul.rn.f32 %f24, %f11, %f24; sub.rn.f32 %f22, %f22, %f24;\n\
L_nmn:\n    add.u32 %r6, %r6, 256; bra L_nm;\n\
L_hw:\n    mov.u32 %r9, 16;\n\
L_hwl:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_hs;\n\
    mov.b32 %r10, %f22;\n    shfl.sync.bfly.b32 %r11, %r10, %r9, 31, 0xffffffff;\n    mov.b32 %f10, %r11; add.rn.f32 %f22, %f22, %f10; shr.u32 %r9, %r9, 1; bra L_hwl;\n\
L_hs:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_hb1;\n\
    mul.wide.u32 %rd6, %r3, 4; add.u64 %rd7, %rd5, %rd6; st.shared.f32 [%rd7], %f22;\n\
L_hb1:\n    bar.sync 0; setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_hb2;\n\
    mov.f32 %f22, 0f00000000; mov.u32 %r6, 0;\n\
L_hbr:\n    setp.ge.u32 %p0, %r6, 8; @%p0 bra L_hbc;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd5, %rd6; ld.shared.f32 %f10, [%rd7]; add.rn.f32 %f22, %f22, %f10; add.u32 %r6, %r6, 1; bra L_hbr;\n\
L_hbc:\n    setp.le.u32 %p0, %r1, 1; @%p0 bra L_hbz;\n\
    cvt.rn.f32.u32 %f10, %r1; lg2.approx.f32 %f10, %f10; mul.rn.f32 %f10, %f10, %f23;\n\
    div.rn.f32 %f22, %f22, %f10; max.f32 %f22, %f22, %f7; min.f32 %f22, %f22, %f8; bra L_hbs;\n\
L_hbz:\n    mov.f32 %f22, %f7;\n\
L_hbs:\n    st.shared.f32 [%rd5+80], %f22;\n\
L_hb2:\n    bar.sync 0; ld.shared.f32 %f22, [%rd5+80];\n\
    @%p10 bra L_gout;\n\
    max.f32 %f2, %f2, %f7; min.f32 %f2, %f2, %f8; mul.rn.f32 %f19, %f2, %f18; mov.f32 %f20, %f18;\n\
    setp.ge.f32 %p0, %f1, %f8; @%p0 bra L_dr; setp.le.f32 %p0, %f1, %f7; @%p0 bra L_gout; mov.u32 %r13, 0;\n\
L_bi:\n    setp.ge.u32 %p0, %r13, 20; @%p0 bra L_dr;\n\
    add.rn.f32 %f21, %f19, %f20; mov.f32 %f10, 0f3F000000; mul.rn.f32 %f21, %f21, %f10; mov.f32 %f17, 0f00000000; mov.u32 %r6, %r2;\n\
L_bs:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_bw;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f11, [%rd9];\n\
    setp.ge.f32 %p6, %f11, %f21; setp.eq.u32 %p7, %r6, %r5; or.pred %p8, %p6, %p7;\n\
    selp.f32 %f11, %f11, %f7, %p8; add.rn.f32 %f17, %f17, %f11; add.u32 %r6, %r6, 256; bra L_bs;\n\
L_bw:\n    mov.u32 %r9, 16;\n\
L_bwl:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_bsh;\n\
    mov.b32 %r10, %f17;\n    shfl.sync.bfly.b32 %r11, %r10, %r9, 31, 0xffffffff;\n    mov.b32 %f10, %r11; add.rn.f32 %f17, %f17, %f10; shr.u32 %r9, %r9, 1; bra L_bwl;\n\
L_bsh:\n    setp.eq.u32 %p0, %r4, 0; @!%p0 bra L_bb1;\n\
    mul.wide.u32 %rd6, %r3, 4; add.u64 %rd7, %rd5, %rd6; st.shared.f32 [%rd7], %f17;\n\
L_bb1:\n    bar.sync 0; setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_bb2;\n\
    mov.f32 %f17, 0f00000000; mov.u32 %r6, 0;\n\
L_bbr:\n    setp.ge.u32 %p0, %r6, 8; @%p0 bra L_bbc;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd7, %rd5, %rd6; ld.shared.f32 %f10, [%rd7]; add.rn.f32 %f17, %f17, %f10; add.u32 %r6, %r6, 1; bra L_bbr;\n\
L_bbc:\n    st.shared.f32 [%rd5+76], %f17;\n\
L_bb2:\n    bar.sync 0; ld.shared.f32 %f17, [%rd5+76]; setp.ge.f32 %p6, %f17, %f1;\n\
    selp.f32 %f19, %f21, %f19, %p6; selp.f32 %f20, %f20, %f21, %p6; add.u32 %r13, %r13, 1; bra L_bi;\n\
L_dr:\n    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_done;\n\
    mov.u64 %rd10, 0x9E3779B97F4A7C15; setp.eq.u64 %p1, %rd4, 0; selp.u64 %rd11, %rd10, %rd4, %p1;\n\
    shr.b64 %rd12, %rd11, 12; xor.b64 %rd11, %rd11, %rd12; shl.b64 %rd12, %rd11, 25; xor.b64 %rd11, %rd11, %rd12;\n\
    shr.b64 %rd12, %rd11, 27; xor.b64 %rd11, %rd11, %rd12; mov.u64 %rd13, 0x2545F4914F6CDD1D; mul.lo.u64 %rd11, %rd11, %rd13;\n\
    shr.b64 %rd12, %rd11, 40; cvt.u32.u64 %r14, %rd12; cvt.rn.f32.u32 %f10, %r14; mov.f32 %f11, 0f33800000; mul.rn.f32 %f10, %f10, %f11;\n\
    mov.f32 %f17, 0f00000000; mov.u32 %r15, %r5; mov.u32 %r6, 0;\n\
L_ks:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_ci;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f12, [%rd9];\n\
    setp.ge.f32 %p6, %f12, %f19; setp.eq.u32 %p7, %r6, %r5; or.pred %p8, %p6, %p7;\n\
    @!%p8 bra L_ksn; add.rn.f32 %f17, %f17, %f12; mov.u32 %r15, %r6;\n\
L_ksn:\n    add.u32 %r6, %r6, 1; bra L_ks;\n\
L_ci:\n    mul.rn.f32 %f10, %f10, %f17; mov.f32 %f17, 0f00000000; mov.u32 %r6, 0;\n\
L_cf:\n    setp.ge.u32 %p0, %r6, %r1; @%p0 bra L_el;\n\
    mul.wide.u32 %rd6, %r6, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f12, [%rd9];\n\
    setp.ge.f32 %p6, %f12, %f19; setp.eq.u32 %p7, %r6, %r5; or.pred %p8, %p6, %p7;\n\
    @!%p8 bra L_cfn; add.rn.f32 %f17, %f17, %f12; setp.gt.f32 %p9, %f17, %f10; @%p9 bra L_ec;\n\
L_cfn:\n    add.u32 %r6, %r6, 1; bra L_cf;\n\
L_ec:\n    mov.u32 %r15, %r6;\n\
L_el:\n    mul.wide.u32 %rd6, %r15, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f25, [%rd9];\n\
    st.global.u32 [%rd3], %r15; st.global.f32 [%rd3+4], %f18; st.global.f32 [%rd3+8], %f22; st.global.f32 [%rd3+12], %f25; bra L_done;\n\
L_gout:\n    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_done;\n\
    mul.wide.u32 %rd6, %r5, 4; add.u64 %rd9, %rd2, %rd6; ld.global.f32 %f25, [%rd9];\n\
    st.global.u32 [%rd3], %r5; st.global.f32 [%rd3+4], %f18; st.global.f32 [%rd3+8], %f22; st.global.f32 [%rd3+12], %f25; bra L_done;\n\
L_gdeg:\n    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_done;\n\
    st.global.u32 [%rd3], %r5; st.global.f32 [%rd3+4], %f8; st.global.f32 [%rd3+8], %f7; st.global.f32 [%rd3+12], %f8; bra L_done;\n\
L_zout:\n    setp.eq.u32 %p0, %r2, 0; @!%p0 bra L_done;\n\
    mov.u32 %r6, 0; st.global.u32 [%rd3], %r6; st.global.f32 [%rd3+4], %f8; st.global.f32 [%rd3+8], %f7; st.global.f32 [%rd3+12], %f8;\n\
L_done:\n    ret;\n}\n\0";
