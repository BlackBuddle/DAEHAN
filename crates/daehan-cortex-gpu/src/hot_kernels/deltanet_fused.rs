// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Single-load warp-register fused Gated DeltaNet decode (`M10`, `dim <= 256`, `0 B` `.local`
//! spill, `<= 128` regs) and `.L2::evict_first` cache-streaming MoE weight helper PTX (`M13`,
//! `sm_80+` gated with `sm_70` `.cs` fallback) (pure acyclic leaf module: `100%` safe Rust, `0` `unsafe`).
//!
//! Each recurrent state element `S[v, k]` is loaded from global VRAM **ONCE** into per-lane
//! warp registers (`%f20..%f27`, `8` regs/lane for `D <= 256`), decayed, projected against
//! `k_hat`, updated in-place with `beta * (v - sk) * k_hat`, contracted with `q_hat`, and written
//! back to global VRAM **ONCE** — fusing 4-tap causal `Conv1D + SiLU`, `L2-norm(q, k)`,
//! decay/beta, state update, query read, and output gating (`SiLU` or `Sigmoid`) in 1 launch.

use daehan_contract::GpuDeviceCaps;

/// Maximum head dimension supported by the single-load warp-register fused DeltaNet kernel.
pub const DELTANET_FUSED_MAX_HEAD_DIM: usize = 256;
/// Fixed causal Conv1D tap count (`4` taps).
pub const DELTANET_CONV_TAPS: usize = 4;
/// Output gate selector: `SiLU(z)` (`Qwen3.6` / `Qwen4` default).
pub const DELTANET_GATE_SILU: u32 = 0;
/// Output gate selector: `Sigmoid(z)` (KDA / alternate linear-attention gate).
pub const DELTANET_GATE_SIGMOID: u32 = 1;

/// Built-in module ID for [`DELTANET_FUSED_SINGLE_LOAD_F32_PTX`].
pub const BUILTIN_DELTANET_FUSED_SINGLE_LOAD_MODULE_ID: &str =
    "__builtin_deltanet_fused_single_load_f32";
/// Entry symbol inside [`DELTANET_FUSED_SINGLE_LOAD_F32_PTX`].
pub const DELTANET_FUSED_SINGLE_LOAD_ENTRY_SYMBOL: &str = "daehan_deltanet_fused_single_load_f32";

/// Built-in module ID for [`MOE_WEIGHT_STREAM_EVICT_FIRST_SM80_PTX`] / fallback.
pub const BUILTIN_MOE_WEIGHT_STREAM_EVICT_FIRST_MODULE_ID: &str =
    "__builtin_moe_weight_stream_evict_first_f32";
/// Entry symbol for the `.L2::evict_first` / `.cs` streaming MoE weight dot kernel.
pub const MOE_WEIGHT_STREAM_EVICT_FIRST_ENTRY_SYMBOL: &str =
    "daehan_moe_weight_stream_evict_first_f32";

#[inline]
fn leaf_sigmoid_f32(x: f32) -> f32 {
    if !x.is_finite() {
        0.0
    } else {
        1.0 / (1.0 + (-x.clamp(-88.0, 88.0)).exp())
    }
}

#[inline]
fn leaf_silu_f32(x: f32) -> f32 {
    x * leaf_sigmoid_f32(x)
}

/// Output gate nonlinearity for fused DeltaNet decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeltaNetOutputGate {
    #[default]
    SiLu,
    Sigmoid,
}

impl DeltaNetOutputGate {
    #[inline]
    #[must_use]
    pub const fn as_flag(self) -> u32 {
        match self {
            Self::SiLu => DELTANET_GATE_SILU,
            Self::Sigmoid => DELTANET_GATE_SIGMOID,
        }
    }

    #[inline]
    #[must_use]
    pub fn apply_gate(self, z: f32) -> f32 {
        match self {
            Self::SiLu => leaf_silu_f32(z),
            Self::Sigmoid => leaf_sigmoid_f32(z),
        }
    }
}

/// Grouped hyper-parameters for [`deltanet_fused_single_load_reference`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaNetFusedStepConfig {
    pub head_dim: usize,
    pub decay_g: f32,
    pub beta: f32,
    pub gate_mode: DeltaNetOutputGate,
    pub rms_eps: f32,
}

/// Read-only tensor views for [`deltanet_fused_single_load_reference`].
#[derive(Debug, Clone, Copy)]
pub struct DeltaNetFusedInputs<'a> {
    pub qkv_in: &'a [f32],
    pub conv_weight: &'a [f32],
    pub z: &'a [f32],
    pub norm_w: &'a [f32],
}

/// PTX 7.0 (`sm_80+`) single-load warp-register fused Gated DeltaNet decode kernel (`dim <= 256`).
///
/// Launch geometry: `grid_dim = [num_v_heads, 1, 1]`, `block_dim = [32, 1, 1]` (1 warp per V-head).
/// Uses `8` state-row registers (`%f20..%f27`) so `S[v, k]` is loaded ONCE and stored ONCE
/// (`0 B` `.local` spill, `<= 128` regs).
pub const DELTANET_FUSED_SINGLE_LOAD_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_deltanet_fused_single_load_f32(\n\
    .param .u64 param_qkv_in, .param .u64 param_conv_state, .param .u64 param_conv_w,\n\
    .param .u64 param_z, .param .u64 param_gate_params, .param .u64 param_norm_w,\n\
    .param .u64 param_state, .param .u64 param_out, .param .u32 param_num_v_heads,\n\
    .param .u32 param_head_dim, .param .u32 param_gate_mode, .param .f32 param_rms_eps\n\
)\n\
{\n\
    .shared .align 4 .f32 s_q[256]; .shared .align 4 .f32 s_k[256];\n\
    .shared .align 4 .f32 s_v[256]; .shared .align 4 .f32 s_o[256];\n\
    .reg .pred %p<12>; .reg .b32 %r<22>; .reg .b64 %rd<20>; .reg .f32 %f<42>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 32; @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_num_v_heads]; ld.param.u32 %r2, [param_head_dim];\n\
    ld.param.u32 %r3, [param_gate_mode]; ld.param.f32 %f30, [param_rms_eps];\n\
    mov.u32 %r4, %ctaid.x; mov.u32 %r5, %tid.x;\n\
    setp.ge.u32 %p0, %r4, %r1; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r2, 256; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_qkv_in]; ld.param.u64 %rd1, [param_conv_state];\n\
    ld.param.u64 %rd2, [param_conv_w]; ld.param.u64 %rd3, [param_z];\n\
    ld.param.u64 %rd4, [param_gate_params]; ld.param.u64 %rd5, [param_norm_w];\n\
    ld.param.u64 %rd6, [param_state]; ld.param.u64 %rd7, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4; cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6; cvta.to.global.u64 %rd7, %rd7;\n\
    mul.lo.u32 %r6, %r2, 3; mul.wide.u32 %rd8, %r4, %r6;\n\
    shl.b64 %rd9, %rd8, 2; add.u64 %rd0, %rd0, %rd9;\n\
    shl.b64 %rd10, %rd8, 4; add.u64 %rd1, %rd1, %rd10;\n\
    mov.f32 %f31, 0f3F800000; mov.f32 %f32, 0f3FB8AA3B;\n\
    mov.f32 %f33, 0fC2FC0000; mov.f32 %f34, 0f42FC0000;\n\
    mov.u32 %r7, %r5;\n\
L_conv_loop:\n\
    setp.ge.u32 %p1, %r7, %r6; @%p1 bra L_conv_done;\n\
    mul.wide.u32 %rd11, %r7, 4; add.u64 %rd12, %rd0, %rd11; ld.global.f32 %f3, [%rd12];\n\
    shl.b64 %rd13, %rd11, 2; add.u64 %rd14, %rd1, %rd13; add.u64 %rd15, %rd2, %rd13;\n\
    ld.global.f32 %f0, [%rd14 + 4]; ld.global.f32 %f1, [%rd14 + 8]; ld.global.f32 %f2, [%rd14 + 12];\n\
    st.global.f32 [%rd14 + 0], %f0; st.global.f32 [%rd14 + 4], %f1;\n\
    st.global.f32 [%rd14 + 8], %f2; st.global.f32 [%rd14 + 12], %f3;\n\
    ld.global.f32 %f4, [%rd15 + 0]; ld.global.f32 %f5, [%rd15 + 4];\n\
    ld.global.f32 %f6, [%rd15 + 8]; ld.global.f32 %f7, [%rd15 + 12];\n\
    mul.rn.f32 %f8, %f0, %f4; fma.rn.f32 %f8, %f1, %f5, %f8;\n\
    fma.rn.f32 %f8, %f2, %f6, %f8; fma.rn.f32 %f8, %f3, %f7, %f8;\n\
    neg.f32 %f9, %f8; mul.rn.f32 %f9, %f9, %f32; max.f32 %f9, %f9, %f33; min.f32 %f9, %f9, %f34;\n\
    ex2.approx.f32 %f9, %f9; add.rn.f32 %f9, %f9, %f31; div.rn.f32 %f9, %f31, %f9; mul.rn.f32 %f8, %f8, %f9;\n\
    setp.lt.u32 %p2, %r7, %r2; @%p2 bra L_store_sq;\n\
    sub.u32 %r8, %r7, %r2; setp.lt.u32 %p3, %r8, %r2; @%p3 bra L_store_sk;\n\
    sub.u32 %r8, %r8, %r2; shl.b32 %r9, %r8, 2; st.shared.f32 [s_v + %r9], %f8; bra L_conv_next;\n\
L_store_sq:\n\
    shl.b32 %r9, %r7, 2; st.shared.f32 [s_q + %r9], %f8; bra L_conv_next;\n\
L_store_sk:\n\
    shl.b32 %r9, %r8, 2; st.shared.f32 [s_k + %r9], %f8;\n\
L_conv_next:\n\
    add.u32 %r7, %r7, 32; bra L_conv_loop;\n\
L_conv_done:\n\
    bar.sync 0; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000; mov.u32 %r7, %r5;\n\
L_norm_loop:\n\
    setp.ge.u32 %p1, %r7, %r2; @%p1 bra L_norm_red;\n\
    shl.b32 %r9, %r7, 2; ld.shared.f32 %f0, [s_q + %r9]; ld.shared.f32 %f1, [s_k + %r9];\n\
    fma.rn.f32 %f10, %f0, %f0, %f10; fma.rn.f32 %f11, %f1, %f1, %f11;\n\
    add.u32 %r7, %r7, 32; bra L_norm_loop;\n\
L_norm_red:\n\
    mov.b32 %r10, %f10; shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f10, %f10, %f0;\n\
    mov.b32 %r10, %f10; shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f10, %f10, %f0;\n\
    mov.b32 %r10, %f10; shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f10, %f10, %f0;\n\
    mov.b32 %r10, %f10; shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f10, %f10, %f0;\n\
    mov.b32 %r10, %f10; shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f10, %f10, %f0;\n\
    mov.b32 %r10, %f11; shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff; mov.b32 %f1, %r11; add.rn.f32 %f11, %f11, %f1;\n\
    mov.b32 %r10, %f11; shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff; mov.b32 %f1, %r11; add.rn.f32 %f11, %f11, %f1;\n\
    mov.b32 %r10, %f11; shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff; mov.b32 %f1, %r11; add.rn.f32 %f11, %f11, %f1;\n\
    mov.b32 %r10, %f11; shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff; mov.b32 %f1, %r11; add.rn.f32 %f11, %f11, %f1;\n\
    mov.b32 %r10, %f11; shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff; mov.b32 %f1, %r11; add.rn.f32 %f11, %f11, %f1;\n\
    mov.f32 %f35, 0f358637BD; cvt.rn.f32.u32 %f36, %r2; sqrt.rn.f32 %f36, %f36;\n\
    add.rn.f32 %f10, %f10, %f35; sqrt.rn.f32 %f10, %f10; mul.rn.f32 %f10, %f10, %f36; div.rn.f32 %f10, %f31, %f10;\n\
    add.rn.f32 %f11, %f11, %f35; sqrt.rn.f32 %f11, %f11; div.rn.f32 %f11, %f31, %f11;\n\
    mov.u32 %r7, %r5;\n\
L_norm_apply:\n\
    setp.ge.u32 %p1, %r7, %r2; @%p1 bra L_norm_apply_done;\n\
    shl.b32 %r9, %r7, 2; ld.shared.f32 %f0, [s_q + %r9]; ld.shared.f32 %f1, [s_k + %r9];\n\
    mul.rn.f32 %f0, %f0, %f10; mul.rn.f32 %f1, %f1, %f11;\n\
    st.shared.f32 [s_q + %r9], %f0; st.shared.f32 [s_k + %r9], %f1;\n\
    add.u32 %r7, %r7, 32; bra L_norm_apply;\n\
L_norm_apply_done:\n\
    bar.sync 0; mul.wide.u32 %rd11, %r4, 8; add.u64 %rd12, %rd4, %rd11;\n\
    ld.global.f32 %f12, [%rd12 + 0]; ld.global.f32 %f13, [%rd12 + 4];\n\
    mul.wide.u32 %rd13, %r2, %r2; cvt.u64.u32 %rd14, %r4; mul.lo.u64 %rd13, %rd13, %rd14;\n\
    shl.b64 %rd13, %rd13, 2; add.u64 %rd6, %rd6, %rd13; mov.u32 %r12, 0;\n\
L_vrow_loop:\n\
    setp.ge.u32 %p4, %r12, %r2; @%p4 bra L_vrow_done;\n\
    mul.wide.u32 %rd15, %r12, %r2; shl.b64 %rd15, %rd15, 2; add.u64 %rd16, %rd6, %rd15;\n\
    mov.f32 %f14, 0f00000000; mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000;\n\
    mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000; mov.f32 %f24, 0f00000000;\n\
    mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; mov.f32 %f27, 0f00000000;\n\
    add.u32 %r13, %r5, 0; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f20, [%rd18]; @%p5 mul.rn.f32 %f20, %f20, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f20, %f0, %f14;\n\
    add.u32 %r13, %r5, 32; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f21, [%rd18]; @%p5 mul.rn.f32 %f21, %f21, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f21, %f0, %f14;\n\
    add.u32 %r13, %r5, 64; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f22, [%rd18]; @%p5 mul.rn.f32 %f22, %f22, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f22, %f0, %f14;\n\
    add.u32 %r13, %r5, 96; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f23, [%rd18]; @%p5 mul.rn.f32 %f23, %f23, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f23, %f0, %f14;\n\
    add.u32 %r13, %r5, 128; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f24, [%rd18]; @%p5 mul.rn.f32 %f24, %f24, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f24, %f0, %f14;\n\
    add.u32 %r13, %r5, 160; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f25, [%rd18]; @%p5 mul.rn.f32 %f25, %f25, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f25, %f0, %f14;\n\
    add.u32 %r13, %r5, 192; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f26, [%rd18]; @%p5 mul.rn.f32 %f26, %f26, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f26, %f0, %f14;\n\
    add.u32 %r13, %r5, 224; setp.lt.u32 %p5, %r13, %r2; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 ld.global.f32 %f27, [%rd18]; @%p5 mul.rn.f32 %f27, %f27, %f12; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 fma.rn.f32 %f14, %f27, %f0, %f14;\n\
    mov.b32 %r10, %f14; shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f14, %f14, %f0;\n\
    mov.b32 %r10, %f14; shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f14, %f14, %f0;\n\
    mov.b32 %r10, %f14; shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f14, %f14, %f0;\n\
    mov.b32 %r10, %f14; shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f14, %f14, %f0;\n\
    mov.b32 %r10, %f14; shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f14, %f14, %f0;\n\
    shl.b32 %r15, %r12, 2; ld.shared.f32 %f15, [s_v + %r15]; sub.rn.f32 %f15, %f15, %f14; mul.rn.f32 %f15, %f15, %f13; mov.f32 %f16, 0f00000000;\n\
    add.u32 %r13, %r5, 0; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f20, %f15, %f0, %f20; @%p5 fma.rn.f32 %f16, %f20, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f20;\n\
    add.u32 %r13, %r5, 32; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f21, %f15, %f0, %f21; @%p5 fma.rn.f32 %f16, %f21, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f21;\n\
    add.u32 %r13, %r5, 64; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f22, %f15, %f0, %f22; @%p5 fma.rn.f32 %f16, %f22, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f22;\n\
    add.u32 %r13, %r5, 96; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f23, %f15, %f0, %f23; @%p5 fma.rn.f32 %f16, %f23, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f23;\n\
    add.u32 %r13, %r5, 128; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f24, %f15, %f0, %f24; @%p5 fma.rn.f32 %f16, %f24, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f24;\n\
    add.u32 %r13, %r5, 160; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f25, %f15, %f0, %f25; @%p5 fma.rn.f32 %f16, %f25, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f25;\n\
    add.u32 %r13, %r5, 192; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f26, %f15, %f0, %f26; @%p5 fma.rn.f32 %f16, %f26, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f26;\n\
    add.u32 %r13, %r5, 224; setp.lt.u32 %p5, %r13, %r2; @%p5 shl.b32 %r14, %r13, 2; @%p5 ld.shared.f32 %f0, [s_k + %r14]; @%p5 ld.shared.f32 %f1, [s_q + %r14]; @%p5 fma.rn.f32 %f27, %f15, %f0, %f27; @%p5 fma.rn.f32 %f16, %f27, %f1, %f16; @%p5 mul.wide.u32 %rd17, %r13, 4; @%p5 add.u64 %rd18, %rd16, %rd17; @%p5 st.global.f32 [%rd18], %f27;\n\
    mov.b32 %r10, %f16; shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f16, %f16, %f0;\n\
    mov.b32 %r10, %f16; shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f16, %f16, %f0;\n\
    mov.b32 %r10, %f16; shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f16, %f16, %f0;\n\
    mov.b32 %r10, %f16; shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f16, %f16, %f0;\n\
    mov.b32 %r10, %f16; shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f16, %f16, %f0;\n\
    setp.eq.u32 %p6, %r5, 0; @%p6 st.shared.f32 [s_o + %r15], %f16; add.u32 %r12, %r12, 1; bra L_vrow_loop;\n\
L_vrow_done:\n\
    bar.sync 0; mov.f32 %f17, 0f00000000; mov.u32 %r7, %r5;\n\
L_orms_loop:\n\
    setp.ge.u32 %p1, %r7, %r2; @%p1 bra L_orms_red;\n\
    shl.b32 %r9, %r7, 2; ld.shared.f32 %f0, [s_o + %r9]; fma.rn.f32 %f17, %f0, %f0, %f17;\n\
    add.u32 %r7, %r7, 32; bra L_orms_loop;\n\
L_orms_red:\n\
    mov.b32 %r10, %f17; shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f17, %f17, %f0;\n\
    mov.b32 %r10, %f17; shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f17, %f17, %f0;\n\
    mov.b32 %r10, %f17; shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f17, %f17, %f0;\n\
    mov.b32 %r10, %f17; shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f17, %f17, %f0;\n\
    mov.b32 %r10, %f17; shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff; mov.b32 %f0, %r11; add.rn.f32 %f17, %f17, %f0;\n\
    cvt.rn.f32.u32 %f18, %r2; div.rn.f32 %f17, %f17, %f18; add.rn.f32 %f17, %f17, %f30;\n\
    sqrt.rn.f32 %f17, %f17; div.rn.f32 %f17, %f31, %f17;\n\
    mul.wide.u32 %rd15, %r4, %r2; shl.b64 %rd15, %rd15, 2; add.u64 %rd3, %rd3, %rd15; add.u64 %rd7, %rd7, %rd15;\n\
    setp.eq.u32 %p7, %r3, 1; mov.u32 %r7, %r5;\n\
L_out_loop:\n\
    setp.ge.u32 %p1, %r7, %r2; @%p1 bra L_done;\n\
    shl.b32 %r9, %r7, 2; ld.shared.f32 %f0, [s_o + %r9];\n\
    mul.wide.u32 %rd17, %r7, 4; add.u64 %rd18, %rd5, %rd17; ld.global.f32 %f1, [%rd18];\n\
    add.u64 %rd18, %rd3, %rd17; ld.global.f32 %f2, [%rd18];\n\
    neg.f32 %f3, %f2; mul.rn.f32 %f3, %f3, %f32; max.f32 %f3, %f3, %f33; min.f32 %f3, %f3, %f34;\n\
    ex2.approx.f32 %f3, %f3; add.rn.f32 %f3, %f3, %f31; div.rn.f32 %f3, %f31, %f3;\n\
    @!%p7 mul.rn.f32 %f3, %f2, %f3;\n\
    mul.rn.f32 %f0, %f0, %f17; mul.rn.f32 %f0, %f0, %f1; mul.rn.f32 %f0, %f0, %f3;\n\
    add.u64 %rd18, %rd7, %rd17; st.global.f32 [%rd18], %f0;\n\
    add.u32 %r7, %r7, 32; bra L_out_loop;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// PTX 7.4 (`sm_80+` gated) `.L2::evict_first` cache-streaming helper for one-shot streamed MoE
/// weights (`M13`), preventing transient expert reads from thrashing L2-pinned DeltaNet state.
pub const MOE_WEIGHT_STREAM_EVICT_FIRST_SM80_PTX: &[u8] = b"\
.version 7.4\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry daehan_moe_weight_stream_evict_first_f32(\n\
    .param .u64 param_weights, .param .u64 param_act, .param .u64 param_out,\n\
    .param .u32 param_rows, .param .u32 param_cols\n\
)\n\
{\n\
    .reg .pred %p<4>; .reg .b32 %r<12>; .reg .b64 %rd<12>; .reg .f32 %f<6>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 32; @%p0 bra L_done;\n\
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_rows]; ld.param.u32 %r4, [param_cols];\n\
    setp.ge.u32 %p0, %r1, %r3; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_weights]; ld.param.u64 %rd1, [param_act]; ld.param.u64 %rd2, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    createpolicy.fractional.L2::evict_first.b64 %rd9, 1.0;\n\
    mul.wide.u32 %rd3, %r1, %r4; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd0, %rd3;\n\
    mov.f32 %f0, 0f00000000; mov.u32 %r5, %r2;\n\
L_loop:\n\
    setp.ge.u32 %p1, %r5, %r4; @%p1 bra L_red;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd4, %rd5; add.u64 %rd7, %rd1, %rd5;\n\
    ld.global.L2::cache_hint.f32 %f1, [%rd6], %rd9; ld.global.f32 %f2, [%rd7];\n\
    fma.rn.f32 %f0, %f1, %f2, %f0; add.u32 %r5, %r5, 32; bra L_loop;\n\
L_red:\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 16, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 8, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 4, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 2, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 1, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    setp.ne.u32 %p2, %r2, 0; @%p2 bra L_done;\n\
    mul.wide.u32 %rd8, %r1, 4; add.u64 %rd8, %rd2, %rd8; st.global.f32 [%rd8], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// PTX 7.0 (`sm_70+`) fallback using `ld.global.cs.f32` cache-streaming loads for pre-Ampere GPUs.
pub const MOE_WEIGHT_STREAM_CS_SM70_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_70\n\
.address_size 64\n\
.visible .entry daehan_moe_weight_stream_evict_first_f32(\n\
    .param .u64 param_weights, .param .u64 param_act, .param .u64 param_out,\n\
    .param .u32 param_rows, .param .u32 param_cols\n\
)\n\
{\n\
    .reg .pred %p<4>; .reg .b32 %r<12>; .reg .b64 %rd<10>; .reg .f32 %f<6>;\n\
    mov.u32 %r0, %ntid.x; setp.ne.u32 %p0, %r0, 32; @%p0 bra L_done;\n\
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_rows]; ld.param.u32 %r4, [param_cols];\n\
    setp.ge.u32 %p0, %r1, %r3; @%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_weights]; ld.param.u64 %rd1, [param_act]; ld.param.u64 %rd2, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    mul.wide.u32 %rd3, %r1, %r4; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd0, %rd3;\n\
    mov.f32 %f0, 0f00000000; mov.u32 %r5, %r2;\n\
L_loop:\n\
    setp.ge.u32 %p1, %r5, %r4; @%p1 bra L_red;\n\
    mul.wide.u32 %rd5, %r5, 4; add.u64 %rd6, %rd4, %rd5; add.u64 %rd7, %rd1, %rd5;\n\
    ld.global.cs.f32 %f1, [%rd6]; ld.global.f32 %f2, [%rd7];\n\
    fma.rn.f32 %f0, %f1, %f2, %f0; add.u32 %r5, %r5, 32; bra L_loop;\n\
L_red:\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 16, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 8, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 4, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 2, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r6, %f0; shfl.sync.bfly.b32 %r7, %r6, 1, 31, 0xffffffff; mov.b32 %f3, %r7; add.rn.f32 %f0, %f0, %f3;\n\
    setp.ne.u32 %p2, %r2, 0; @%p2 bra L_done;\n\
    mul.wide.u32 %rd8, %r1, 4; add.u64 %rd8, %rd2, %rd8; st.global.f32 [%rd8], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Select `.L2::evict_first` PTX on `sm_80+` GPUs or `.cs` fallback on `sm_70..75` (`M13`).
#[inline]
#[must_use]
pub const fn select_moe_evict_first_ptx(caps: &GpuDeviceCaps) -> (&'static [u8], bool) {
    if caps.compute_capability_major >= 8 {
        (MOE_WEIGHT_STREAM_EVICT_FIRST_SM80_PTX, true)
    } else {
        (MOE_WEIGHT_STREAM_CS_SM70_PTX, false)
    }
}

/// Exact decay `g` and learning rate `beta` for one DeltaNet V-head.
#[inline]
#[must_use]
pub fn compute_deltanet_decay_beta(a_raw: f32, a_log: f32, dt_bias: f32, b_raw: f32) -> (f32, f32) {
    let x = a_raw + dt_bias;
    let softplus = if x > 20.0 {
        x
    } else {
        (1.0 + x.clamp(-88.0, 20.0).exp()).ln()
    };
    let g = (-(a_log.clamp(-20.0, 20.0).exp()) * softplus)
        .clamp(-88.0, 0.0)
        .exp();
    let beta = leaf_sigmoid_f32(b_raw);
    (g, beta)
}

/// Pure-Rust single-load reference for fused DeltaNet decode (`Conv1D + SiLU -> L2-norm(q,k) ->
/// decay/beta -> in-place state update -> S_t q_t -> RMSNormGated + SiLU/Sigmoid gate`).
pub fn deltanet_fused_single_load_reference(
    inputs: DeltaNetFusedInputs<'_>,
    cfg: DeltaNetFusedStepConfig,
    conv_state: &mut [f32],
    state: &mut [f32],
    out: &mut [f32],
) -> Result<(), &'static str> {
    let head_dim = cfg.head_dim;
    if head_dim == 0 || head_dim > DELTANET_FUSED_MAX_HEAD_DIM {
        return Err("invalid head_dim");
    }
    let qkv_len = 3 * head_dim;
    if inputs.qkv_in.len() < qkv_len
        || conv_state.len() < qkv_len * DELTANET_CONV_TAPS
        || inputs.conv_weight.len() < qkv_len * DELTANET_CONV_TAPS
        || inputs.z.len() < head_dim
        || inputs.norm_w.len() < head_dim
        || state.len() < head_dim * head_dim
        || out.len() < head_dim
    {
        return Err("buffer length mismatch");
    }

    let mut q = [0.0f32; DELTANET_FUSED_MAX_HEAD_DIM];
    let mut k = [0.0f32; DELTANET_FUSED_MAX_HEAD_DIM];
    let mut v = [0.0f32; DELTANET_FUSED_MAX_HEAD_DIM];
    for c in 0..qkv_len {
        let base = c * DELTANET_CONV_TAPS;
        let t0 = conv_state[base + 1];
        let t1 = conv_state[base + 2];
        let t2 = conv_state[base + 3];
        let t3 = inputs.qkv_in[c];
        conv_state[base] = t0;
        conv_state[base + 1] = t1;
        conv_state[base + 2] = t2;
        conv_state[base + 3] = t3;
        let conv_val = t0 * inputs.conv_weight[base]
            + t1 * inputs.conv_weight[base + 1]
            + t2 * inputs.conv_weight[base + 2]
            + t3 * inputs.conv_weight[base + 3];
        let act = leaf_silu_f32(conv_val);
        if c < head_dim {
            q[c] = act;
        } else if c < 2 * head_dim {
            k[c - head_dim] = act;
        } else {
            v[c - 2 * head_dim] = act;
        }
    }

    let q_sq: f32 = q[..head_dim].iter().map(|&x| x * x).sum();
    let k_sq: f32 = k[..head_dim].iter().map(|&x| x * x).sum();
    let q_inv = 1.0f32 / ((q_sq + 1e-6f32).sqrt() * (head_dim as f32).sqrt());
    let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();
    for i in 0..head_dim {
        q[i] *= q_inv;
        k[i] *= k_inv;
    }

    let mut o_raw = [0.0f32; DELTANET_FUSED_MAX_HEAD_DIM];
    let mut row_regs = [0.0f32; DELTANET_FUSED_MAX_HEAD_DIM];
    for r in 0..head_dim {
        let row_off = r * head_dim;
        let mut sk = 0.0f32;
        for c in 0..head_dim {
            let s_decayed = state[row_off + c] * cfg.decay_g;
            row_regs[c] = s_decayed;
            sk += s_decayed * k[c];
        }
        let delta = cfg.beta * (v[r] - sk);
        let mut sq = 0.0f32;
        for c in 0..head_dim {
            let s_new = row_regs[c] + delta * k[c];
            state[row_off + c] = s_new;
            sq += s_new * q[c];
        }
        o_raw[r] = sq;
    }

    let o_sq: f32 = o_raw[..head_dim].iter().map(|&x| x * x).sum();
    let rms_inv = 1.0f32 / (o_sq / (head_dim as f32) + cfg.rms_eps).sqrt();
    for r in 0..head_dim {
        out[r] = o_raw[r] * rms_inv * inputs.norm_w[r] * cfg.gate_mode.apply_gate(inputs.z[r]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deltanet_fused_sm_gating_and_ptx_syntax() {
        let mut caps = GpuDeviceCaps::simulated_default();
        caps.compute_capability_major = 8;
        caps.compute_capability_minor = 9;
        let (ptx89, used_evict_first) = select_moe_evict_first_ptx(&caps);
        assert!(used_evict_first);
        assert!(core::str::from_utf8(ptx89)
            .unwrap()
            .contains("L2::evict_first"));

        caps.compute_capability_major = 7;
        caps.compute_capability_minor = 5;
        let (ptx75, used_evict_75) = select_moe_evict_first_ptx(&caps);
        assert!(!used_evict_75);
        assert!(core::str::from_utf8(ptx75)
            .unwrap()
            .contains("ld.global.cs.f32"));
    }

    #[test]
    fn test_deltanet_fused_single_load_parity_silu_and_sigmoid_up_to_256() {
        for &d in &[64usize, 128, 256] {
            for &gate in &[DeltaNetOutputGate::SiLu, DeltaNetOutputGate::Sigmoid] {
                let qkv_len = 3 * d;
                let qkv_in: Vec<f32> = (0..qkv_len)
                    .map(|i| ((i as f32 * 0.137).sin()) * 0.4)
                    .collect();
                let mut conv_state_fused: Vec<f32> = (0..qkv_len * 4)
                    .map(|i| ((i as f32 * 0.071).cos()) * 0.2)
                    .collect();
                let mut conv_state_unfused = conv_state_fused.clone();
                let conv_w: Vec<f32> = (0..qkv_len * 4)
                    .map(|i| 0.25 + ((i as f32 * 0.053).sin()) * 0.1)
                    .collect();
                let z: Vec<f32> = (0..d).map(|i| ((i as f32 * 0.19).cos()) * 0.8).collect();
                let norm_w: Vec<f32> = (0..d).map(|i| 0.9 + (i % 7) as f32 * 0.03).collect();
                let (g, beta) = compute_deltanet_decay_beta(-0.4, -1.2, 0.3, 0.7);
                let mut s_fused: Vec<f32> = (0..d * d)
                    .map(|i| ((i as f32 * 0.031).sin()) * 0.05)
                    .collect();
                let mut s_unfused = s_fused.clone();
                let mut out_fused = vec![0.0f32; d];

                deltanet_fused_single_load_reference(
                    DeltaNetFusedInputs {
                        qkv_in: &qkv_in,
                        conv_weight: &conv_w,
                        z: &z,
                        norm_w: &norm_w,
                    },
                    DeltaNetFusedStepConfig {
                        head_dim: d,
                        decay_g: g,
                        beta,
                        gate_mode: gate,
                        rms_eps: 1e-6,
                    },
                    &mut conv_state_fused,
                    &mut s_fused,
                    &mut out_fused,
                )
                .expect("fused decode");

                let mut qkv_act = vec![0.0f32; qkv_len];
                for c in 0..qkv_len {
                    let b = c * 4;
                    conv_state_unfused.copy_within(b + 1..b + 4, b);
                    conv_state_unfused[b + 3] = qkv_in[c];
                    let sum: f32 = (0..4)
                        .map(|t| conv_state_unfused[b + t] * conv_w[b + t])
                        .sum();
                    qkv_act[c] = leaf_silu_f32(sum);
                }
                let qn = (qkv_act[..d].iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt()
                    * (d as f32).sqrt();
                let kn = (qkv_act[d..2 * d].iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                let qh: Vec<f32> = qkv_act[..d].iter().map(|&v| v / qn).collect();
                let kh: Vec<f32> = qkv_act[d..2 * d].iter().map(|&v| v / kn).collect();
                let vh = &qkv_act[2 * d..3 * d];
                for x in &mut s_unfused {
                    *x *= g;
                }
                let mut o_ref = vec![0.0f32; d];
                for r in 0..d {
                    let sk: f32 = (0..d).map(|c| s_unfused[r * d + c] * kh[c]).sum();
                    let delta = beta * (vh[r] - sk);
                    for c in 0..d {
                        s_unfused[r * d + c] += delta * kh[c];
                    }
                    o_ref[r] = (0..d).map(|c| s_unfused[r * d + c] * qh[c]).sum();
                }
                let rms = (o_ref.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6).sqrt();
                for r in 0..d {
                    o_ref[r] = (o_ref[r] / rms) * norm_w[r] * gate.apply_gate(z[r]);
                }

                let max_out_err = out_fused
                    .iter()
                    .zip(o_ref.iter())
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                let max_s_err = s_fused
                    .iter()
                    .zip(s_unfused.iter())
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                assert!(max_out_err < 1e-6, "d={d} gate={gate:?} out err {max_out_err}");
                assert!(max_s_err < 1e-6, "d={d} gate={gate:?} state err {max_s_err}");
                assert_eq!(conv_state_fused, conv_state_unfused);
            }
        }
    }
}
