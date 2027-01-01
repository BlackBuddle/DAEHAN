// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Expert-grouped deduplicated `Q4_2D` (`IQ4_XS` / `Q4_K`) MoE PTX 7.0 kernels (`0` `unsafe`,
//! `0` `.local` spill, `<= 128` regs, `0` `.const` bank replays via register-resident `prmt.b32`).
//!
//! Groups active `(token_m, expert_id)` pairs by unique GPU-resident `expert_id` with a `u16`
//! `token_bitmask` (`M <= 12`), loading each expert's weights ONCE from HBM per batch across all
//! matched tokens while preserving bit-exact `0-ULP` integer `Q24.40` parity vs naive dispatch.

use std::collections::BTreeMap;

use daehan_contract::{ColdExpertQ4FfnHeader, WeightQuantKind, Q4_SUPERBLOCK_WEIGHTS};
use daehan_core::general_90tps::vq165_swiglu_elem_f32;

use crate::hot_kernels::q4_superblock_dp4a::{
    q4_row_dot_q24_40_exact, quantize_f32_slice_to_q8_1, Q8_1_BLOCK_BYTES,
};
use crate::port::{
    CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, MAX_BATCH_M,
};

const Q24_40_TERM_MAX_F32: f32 = 524_288.0;

#[inline]
fn f32_to_q24_40_clamped(v: f32) -> i64 {
    if !v.is_finite() {
        return 0;
    }
    let clamped = v.clamp(-Q24_40_TERM_MAX_F32, Q24_40_TERM_MAX_F32);
    (f64::from(clamped) * ((1u64 << 40) as f64)).round_ties_even() as i64
}

#[inline]
fn q24_40_to_f32(q: i64) -> f32 {
    ((q as f64) * 2.0f64.powi(-40)) as f32
}

/// Built-in module ID for [`Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX`].
pub const BUILTIN_Q4_GROUPED_GATE_UP_SWIGLU_F32_MODULE_ID: &str =
    "__builtin_q4_grouped_gate_up_swiglu_f32";
/// Entry symbol inside [`Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX`].
pub const Q4_GROUPED_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL: &str =
    "daehan_q4_grouped_gate_up_swiglu_f32";

/// Built-in module ID for [`Q4_GROUPED_DOWN_Q24_40_ADD_MODULE_ID`].
pub const BUILTIN_Q4_GROUPED_DOWN_Q24_40_ADD_MODULE_ID: &str =
    "__builtin_q4_grouped_down_q24_40_add";
/// Entry symbol inside [`Q4_GROUPED_DOWN_Q24_40_ADD_PTX`].
pub const Q4_GROUPED_DOWN_Q24_40_ADD_ENTRY_SYMBOL: &str = "daehan_q4_grouped_down_q24_40_add";

/// One deduplicated GPU-resident expert work item covering up to [`MAX_BATCH_M`] (`<= 12`) tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupedExpertWork {
    pub expert_id: u32,
    /// Bit `m` (`0..m_width`, `m_width <= 12`) is set iff token `m` routes to `expert_id`.
    pub token_bitmask: u16,
    /// Count of matched tokens (`token_bitmask.count_ones() as u8`).
    pub active_tokens: u8,
    /// Per-token routing weight indexed by `m` (`0.0` when bit `m` is unset).
    pub router_weights: [f32; MAX_BATCH_M],
    /// Intermediate SwiGLU row slot index `[0..total_pairs)` for each active token `m` (`u16::MAX` when unset).
    pub pair_slots: [u16; MAX_BATCH_M],
}

/// Runtime telemetry verifying deduplicated unique expert weight reads `<=` naive `(m * k)` reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Q4GroupedDedupStats {
    pub naive_expert_reads: u64,
    pub unique_expert_reads: u64,
    pub grouped_batches: u64,
}

impl Q4GroupedDedupStats {
    #[inline]
    #[must_use]
    pub const fn saved_expert_reads(&self) -> u64 {
        self.naive_expert_reads.saturating_sub(self.unique_expert_reads)
    }
    #[inline]
    #[must_use]
    pub fn dedup_read_ratio(&self) -> f64 {
        if self.naive_expert_reads == 0 { 1.0 } else { (self.unique_expert_reads as f64) / (self.naive_expert_reads as f64) }
    }
}

/// Group routed `(token_m, expert_id, router_weight)` pairs by unique `expert_id` in deterministic
/// ascending order, populating `token_bitmask` (`M <= 12`), per-token weights, and dense `pair_slots`.
#[must_use]
pub fn group_routed_experts_dedup(pairs: &[(usize, u32, f32)], m_width: usize) -> Vec<GroupedExpertWork> {
    let clamped_m = m_width.min(MAX_BATCH_M);
    if clamped_m == 0 || pairs.is_empty() { return Vec::new(); }
    let mut map: BTreeMap<u32, GroupedExpertWork> = BTreeMap::new();
    for &(tok_m, expert_id, weight) in pairs {
        if tok_m >= clamped_m { continue; }
        let entry = map.entry(expert_id).or_insert(GroupedExpertWork {
            expert_id,
            token_bitmask: 0,
            active_tokens: 0,
            router_weights: [0.0f32; MAX_BATCH_M],
            pair_slots: [u16::MAX; MAX_BATCH_M],
        });
        let bit = 1u16 << tok_m;
        if (entry.token_bitmask & bit) == 0 {
            entry.token_bitmask |= bit;
            entry.active_tokens = entry.active_tokens.saturating_add(1);
            entry.router_weights[tok_m] = weight;
        } else {
            entry.router_weights[tok_m] += weight;
        }
    }
    let mut out: Vec<GroupedExpertWork> = map.into_values().collect();
    let mut next_slot: u16 = 0;
    for g in &mut out {
        for m in 0..clamped_m {
            if (g.token_bitmask & (1u16 << m)) != 0 {
                g.pair_slots[m] = next_slot;
                next_slot = next_slot.saturating_add(1);
            }
        }
    }
    out
}

/// Pure-Rust `0-ULP` reference evaluator matching grouped `Q4_2D` PTX bit-for-bit.
pub fn eval_q4_grouped_dedup_q24_40_reference(
    groups: &[GroupedExpertWork],
    expert_payloads: &BTreeMap<u32, (ColdExpertQ4FfnHeader, Vec<u8>)>,
    x_q8_1_batch: &[u8],
    x_q8_1_stride_bytes: usize,
    hidden_dim: usize,
    inter_dim: usize,
    m_width: usize,
    out_q24_40_accum: &mut [i64],
) -> Result<Q4GroupedDedupStats, CortexError> {
    if hidden_dim == 0 || hidden_dim % Q4_SUPERBLOCK_WEIGHTS != 0 || inter_dim == 0
        || inter_dim % Q4_SUPERBLOCK_WEIGHTS != 0 || m_width == 0 || m_width > MAX_BATCH_M
        || out_q24_40_accum.len() < m_width * hidden_dim
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let h_blocks = hidden_dim / Q4_SUPERBLOCK_WEIGHTS;
    let i_blocks = inter_dim / Q4_SUPERBLOCK_WEIGHTS;
    let x_row_bytes = h_blocks * Q8_1_BLOCK_BYTES;
    if x_q8_1_stride_bytes < x_row_bytes || x_q8_1_batch.len() < (m_width - 1) * x_q8_1_stride_bytes + x_row_bytes {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let mut stats = Q4GroupedDedupStats {
        naive_expert_reads: 0,
        unique_expert_reads: groups.len() as u64,
        grouped_batches: u64::from(!groups.is_empty()),
    };
    let mut act_f32 = vec![0.0f32; inter_dim];
    let mut act_q8_1 = vec![0u8; i_blocks * Q8_1_BLOCK_BYTES];
    for g in groups {
        let (hdr, payload) = expert_payloads.get(&g.expert_id).ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let quant = WeightQuantKind::from_u8(hdr.quant_kind)
            .filter(|q| q.is_unified_4bit())
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let sb_bytes = quant.superblock_bytes().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let (h_row_bytes, i_row_bytes) = (h_blocks * sb_bytes, i_blocks * sb_bytes);
        let (gu_mat_bytes, dn_mat_bytes) = (inter_dim * h_row_bytes, hidden_dim * i_row_bytes);
        let (gate_off, up_off, down_off) = (
            hdr.gate_blocks_offset as usize,
            hdr.up_blocks_offset as usize,
            hdr.down_blocks_offset as usize,
        );
        if gate_off + gu_mat_bytes > payload.len() || up_off + gu_mat_bytes > payload.len()
            || down_off + dn_mat_bytes > payload.len()
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let gate_w = &payload[gate_off..gate_off + gu_mat_bytes];
        let up_w = &payload[up_off..up_off + gu_mat_bytes];
        let down_w = &payload[down_off..down_off + dn_mat_bytes];
        for m in 0..m_width {
            if (g.token_bitmask & (1u16 << m)) == 0 { continue; }
            stats.naive_expert_reads += 1;
            let x_row = &x_q8_1_batch[m * x_q8_1_stride_bytes..m * x_q8_1_stride_bytes + x_row_bytes];
            for r in 0..inter_dim {
                let gv = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, &gate_w[r * h_row_bytes..(r + 1) * h_row_bytes], x_row, h_blocks));
                let uv = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, &up_w[r * h_row_bytes..(r + 1) * h_row_bytes], x_row, h_blocks));
                act_f32[r] = vq165_swiglu_elem_f32(gv, uv);
            }
            let _ = quantize_f32_slice_to_q8_1(&act_f32, &mut act_q8_1)?;
            let rw = g.router_weights[m];
            let acc_base = m * hidden_dim;
            for r in 0..hidden_dim {
                let y = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, &down_w[r * i_row_bytes..(r + 1) * i_row_bytes], &act_q8_1, i_blocks));
                out_q24_40_accum[acc_base + r] = out_q24_40_accum[acc_base + r].wrapping_add(f32_to_q24_40_clamped(y * rw));
            }
        }
    }
    Ok(stats)
}

/// Safe launch adapter for [`Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX`].
pub fn launch_q4_grouped_gate_up_swiglu_f32(
    cortex: &mut dyn HotCortexPort,
    gate_ptrs_buf: DeviceBufferId, gate_ptrs_off: usize,
    up_ptrs_buf: DeviceBufferId, up_ptrs_off: usize,
    x_q8_1_buf: DeviceBufferId, x_q8_1_off: usize,
    bitmasks_buf: DeviceBufferId, bitmasks_off: usize,
    pair_slots_buf: DeviceBufferId, pair_slots_off: usize,
    out_swiglu_buf: DeviceBufferId, out_swiglu_off: usize,
    inter_dim: usize, hidden_dim: usize, num_groups: usize,
    x_stride_bytes: usize, quant: WeightQuantKind, out_stride_elems: usize,
    m_width: usize, target_layer: usize,
) -> Result<(), CortexError> {
    let qcode = match quant { WeightQuantKind::Iq4Xs => 1u32, WeightQuantKind::Q4K => 2u32, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
    if inter_dim == 0 || hidden_dim == 0 || hidden_dim % Q4_SUPERBLOCK_WEIGHTS != 0 || num_groups == 0 || m_width == 0 || m_width > MAX_BATCH_M {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let warps = if inter_dim <= 512 { 2u32 } else { 4u32 };
    let spec = KernelLaunchSpec::single_layer_2d(BUILTIN_Q4_GROUPED_GATE_UP_SWIGLU_F32_MODULE_ID, (inter_dim as u32).div_ceil(warps), num_groups as u32, warps * 32, target_layer);
    cortex.launch_kernel_with_args(&spec, &[
        KernelArg::DeviceBuffer { buffer_id: gate_ptrs_buf, byte_offset: gate_ptrs_off },
        KernelArg::DeviceBuffer { buffer_id: up_ptrs_buf, byte_offset: up_ptrs_off },
        KernelArg::DeviceBuffer { buffer_id: x_q8_1_buf, byte_offset: x_q8_1_off },
        KernelArg::DeviceBuffer { buffer_id: bitmasks_buf, byte_offset: bitmasks_off },
        KernelArg::DeviceBuffer { buffer_id: pair_slots_buf, byte_offset: pair_slots_off },
        KernelArg::DeviceBuffer { buffer_id: out_swiglu_buf, byte_offset: out_swiglu_off },
        KernelArg::U32(inter_dim as u32), KernelArg::U32(hidden_dim as u32), KernelArg::U32(num_groups as u32),
        KernelArg::U32(x_stride_bytes as u32), KernelArg::U32(qcode), KernelArg::U32(out_stride_elems as u32), KernelArg::U32(m_width as u32),
    ])
}

/// Safe launch adapter for [`Q4_GROUPED_DOWN_Q24_40_ADD_PTX`].
pub fn launch_q4_grouped_down_q24_40_add(
    cortex: &mut dyn HotCortexPort,
    down_ptrs_buf: DeviceBufferId, down_ptrs_off: usize,
    act_q8_1_buf: DeviceBufferId, act_q8_1_off: usize,
    bitmasks_buf: DeviceBufferId, bitmasks_off: usize,
    pair_slots_buf: DeviceBufferId, pair_slots_off: usize,
    router_w_buf: DeviceBufferId, router_w_off: usize,
    q24_40_acc_buf: DeviceBufferId, q24_40_acc_off: usize,
    hidden_dim: usize, inter_dim: usize, num_groups: usize,
    act_stride_bytes: usize, quant: WeightQuantKind, acc_stride_elems: usize,
    m_width: usize, target_layer: usize,
) -> Result<(), CortexError> {
    let qcode = match quant { WeightQuantKind::Iq4Xs => 1u32, WeightQuantKind::Q4K => 2u32, _ => return Err(CortexError::InvalidKernelLaunchConfig) };
    if hidden_dim == 0 || inter_dim == 0 || inter_dim % Q4_SUPERBLOCK_WEIGHTS != 0 || num_groups == 0 || m_width == 0 || m_width > MAX_BATCH_M {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let warps = if hidden_dim <= 512 { 2u32 } else { 4u32 };
    let spec = KernelLaunchSpec::single_layer_2d(BUILTIN_Q4_GROUPED_DOWN_Q24_40_ADD_MODULE_ID, (hidden_dim as u32).div_ceil(warps), num_groups as u32, warps * 32, target_layer);
    cortex.launch_kernel_with_args(&spec, &[
        KernelArg::DeviceBuffer { buffer_id: down_ptrs_buf, byte_offset: down_ptrs_off },
        KernelArg::DeviceBuffer { buffer_id: act_q8_1_buf, byte_offset: act_q8_1_off },
        KernelArg::DeviceBuffer { buffer_id: bitmasks_buf, byte_offset: bitmasks_off },
        KernelArg::DeviceBuffer { buffer_id: pair_slots_buf, byte_offset: pair_slots_off },
        KernelArg::DeviceBuffer { buffer_id: router_w_buf, byte_offset: router_w_off },
        KernelArg::DeviceBuffer { buffer_id: q24_40_acc_buf, byte_offset: q24_40_acc_off },
        KernelArg::U32(hidden_dim as u32), KernelArg::U32(inter_dim as u32), KernelArg::U32(num_groups as u32),
        KernelArg::U32(act_stride_bytes as u32), KernelArg::U32(qcode), KernelArg::U32(acc_stride_elems as u32), KernelArg::U32(m_width as u32),
    ])
}

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs, `0` `.const` bank
/// replays) expert-grouped deduplicated `Q4_2D` `Gate + Up + deterministic SwiGLU` kernel:
/// loads each unique expert's super-blocks ONCE from HBM across all matched tokens in `token_bitmask`.
pub const Q4_GROUPED_GATE_UP_SWIGLU_F32_PTX: &[u8] = b"\
.version 7.4\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_q4_grouped_gate_up_swiglu_f32(\n\
    .param .u64 param_gate_ptrs,\n    .param .u64 param_up_ptrs,\n    .param .u64 param_x_q8_1_base,\n\
    .param .u64 param_token_bitmasks,\n    .param .u64 param_pair_slots,\n    .param .u64 param_out_swiglu,\n\
    .param .u32 param_inter_dim,\n    .param .u32 param_hidden_dim,\n    .param .u32 param_num_groups,\n\
    .param .u32 param_x_stride_bytes,\n    .param .u32 param_quant_kind,\n    .param .u32 param_out_stride_elems,\n\
    .param .u32 param_m_width\n)\n{\n\
    .shared .align 8 .s64 s_acc[48];\n    .shared .align 4 .f32 s_gate[48];\n\
    .reg .pred %p<12>;\n    .reg .b32 %r<56>;\n    .reg .b64 %rd<37>;\n    .reg .f32 %f<16>;\n    .reg .f64 %fd<4>;\n\
    createpolicy.fractional.L2::evict_first.b64 %rd36, 1.0;\n\
    mov.u32 %r0, %ntid.x; shr.u32 %r1, %r0, 5; setp.gt.u32 %p0, %r1, 4; @%p0 bra L_done;\n\
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
    mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y; mad.lo.u32 %r7, %r5, %r1, %r3;\n\
    ld.param.u32 %r8, [param_inter_dim]; ld.param.u32 %r9, [param_hidden_dim];\n\
    ld.param.u32 %r10, [param_num_groups]; ld.param.u32 %r50, [param_m_width];\n\
    setp.ge.u32 %p0, %r7, %r8; @%p0 bra L_done; setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r50, 0; @%p0 bra L_done; setp.gt.u32 %p0, %r50, 12; @%p0 bra L_done;\n\
    shr.u32 %r11, %r9, 8; ld.param.u32 %r12, [param_quant_kind]; setp.eq.u32 %p9, %r12, 1;\n\
    mov.u32 %r13, 144; mov.u32 %r14, 136; selp.u32 %r13, %r14, %r13, %p9;\n\
    ld.param.u64 %rd0, [param_gate_ptrs]; ld.param.u64 %rd1, [param_up_ptrs];\n\
    ld.param.u64 %rd2, [param_x_q8_1_base]; ld.param.u64 %rd3, [param_token_bitmasks];\n\
    ld.param.u64 %rd32, [param_pair_slots]; ld.param.u64 %rd4, [param_out_swiglu];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd32, %rd32; cvta.to.global.u64 %rd4, %rd4;\n\
    mul.wide.u32 %rd5, %r6, 8; add.u64 %rd6, %rd0, %rd5; ld.global.u64 %rd0, [%rd6];\n\
    add.u64 %rd6, %rd1, %rd5; ld.global.u64 %rd1, [%rd6];\n\
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd6, %rd3, %rd5; ld.global.nc.u32 %r51, [%rd6];\n\
    setp.eq.u32 %p0, %r51, 0; @%p0 bra L_done;\n\
    mul.wide.u32 %rd5, %r6, 48; add.u64 %rd32, %rd32, %rd5;\n\
    mul.lo.u32 %r15, %r11, %r13; mul.wide.u32 %rd5, %r7, %r15; add.u64 %rd0, %rd0, %rd5; add.u64 %rd1, %rd1, %rd5;\n\
    ld.param.u32 %r52, [param_x_stride_bytes]; cvt.u64.u32 %rd33, %r52;\n\
    mov.u64 %rd24, s_acc; mul.wide.u32 %rd5, %r3, 96; add.u64 %rd24, %rd24, %rd5;\n\
    mov.u64 %rd34, s_gate; mul.wide.u32 %rd5, %r3, 48; add.u64 %rd34, %rd34, %rd5;\n\
    mov.u32 %r44, 0xBFAD9881; mov.u32 %r45, 0xF6EADDCF; mov.u32 %r46, 0x26190D01; mov.u32 %r47, 0x71594535;\n\
    mov.u32 %r38, 0;\n\
L_pass:\n\
    setp.eq.u32 %p1, %r38, 0; selp.u64 %rd25, %rd0, %rd1, %p1;\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_zi_d;\n\
    mov.u32 %r53, 0; mov.s64 %rd20, 0;\n\
L_zi:\n\
    setp.ge.u32 %p2, %r53, %r50; @%p2 bra L_zi_d;\n\
    mul.wide.u32 %rd5, %r53, 8; add.u64 %rd5, %rd24, %rd5; st.shared.s64 [%rd5], %rd20;\n\
    add.u32 %r53, %r53, 1; bra L_zi;\n\
L_zi_d:\n\
    mov.u32 %r15, 0;\n\
L_blk:\n\
    setp.ge.u32 %p2, %r15, %r11; @%p2 bra L_pass_done;\n\
    mul.wide.u32 %rd6, %r15, %r13; add.u64 %rd6, %rd25, %rd6;\n\
    mul.wide.u32 %rd7, %r15, 292; add.u64 %rd8, %rd2, %rd7;\n\
    @%p9 bra L_iq4_load;\n\
    // Load & unpack 144 B Q4_K weight super-block ONCE across all active tokens in bitmask\n\
    shr.u32 %r16, %r4, 3; and.b32 %r17, %r4, 7;\n\
    shl.b32 %r18, %r16, 5; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 16;\n\
    cvt.u64.u32 %rd9, %r18; add.u64 %rd9, %rd6, %rd9; ld.global.L2::cache_hint.u32 %r20, [%rd9], %rd36;\n\
    and.b32 %r21, %r20, 0x0f0f0f0f; shr.u32 %r22, %r20, 4; and.b32 %r22, %r22, 0x0f0f0f0f;\n\
    ld.global.L2::cache_hint.u32 %r29, [%rd6+4], %rd36; ld.global.L2::cache_hint.u32 %r30, [%rd6+8], %rd36; ld.global.L2::cache_hint.u32 %r31, [%rd6+12], %rd36;\n\
    and.b32 %r32, %r16, 1; shl.b32 %r32, %r32, 4; shr.u32 %r35, %r29, %r32;\n\
    setp.lt.u32 %p2, %r16, 2; @%p2 bra L_sc_lo;\n\
    shr.u32 %r36, %r31, %r32; and.b32 %r33, %r36, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    shr.u32 %r36, %r36, 8; and.b32 %r34, %r36, 15;\n\
    shr.u32 %r37, %r35, 14; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r34, %r34, %r37;\n\
    bra L_q4k_min_dec;\n\
L_sc_lo:\n\
    and.b32 %r33, %r35, 63; shr.u32 %r34, %r35, 8; and.b32 %r34, %r34, 63;\n\
L_q4k_min_dec:\n\
    mov.s32 %r48, 0; setp.lt.u32 %p2, %r4, 8; @!%p2 bra L_q4k_m;\n\
    and.b32 %r32, %r4, 3; shl.b32 %r32, %r32, 3; shr.u32 %r35, %r30, %r32;\n\
    setp.lt.u32 %p3, %r4, 4; @%p3 bra L_m_lo;\n\
    shr.u32 %r36, %r31, %r32; shr.u32 %r48, %r36, 4; and.b32 %r48, %r48, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r48, %r48, %r37; bra L_q4k_m;\n\
L_m_lo:\n\
    and.b32 %r48, %r35, 63;\n\
L_q4k_m:\n\
    shl.b32 %r25, %r16, 6; add.u32 %r25, %r25, %r19; cvt.u64.u32 %rd14, %r25;\n\
    bra L_m_start;\n\
L_iq4_load:\n\
    // Load & unpack 136 B IQ4_XS weight super-block ONCE via prmt.b32 register LUT\n\
    shr.u32 %r16, %r4, 2; and.b32 %r17, %r4, 3;\n\
    shl.b32 %r18, %r16, 4; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 8;\n\
    cvt.u64.u32 %rd9, %r18; add.u64 %rd9, %rd6, %rd9; ld.global.L2::cache_hint.u32 %r20, [%rd9], %rd36;\n\
    and.b32 %r23, %r20, 0x07070707; shr.u32 %r24, %r23, 4; or.b32 %r23, %r23, %r24; prmt.b32 %r23, %r23, %r23, 0x0020;\n\
    prmt.b32 %r21, %r44, %r45, %r23; prmt.b32 %r24, %r46, %r47, %r23;\n\
    shr.u32 %r23, %r20, 3; and.b32 %r23, %r23, 0x01010101; mul.lo.u32 %r23, %r23, 255;\n\
    xor.b32 %r24, %r24, %r21; and.b32 %r24, %r24, %r23; xor.b32 %r21, %r21, %r24;\n\
    shr.u32 %r20, %r20, 4;\n\
    and.b32 %r23, %r20, 0x07070707; shr.u32 %r24, %r23, 4; or.b32 %r23, %r23, %r24; prmt.b32 %r23, %r23, %r23, 0x0020;\n\
    prmt.b32 %r22, %r44, %r45, %r23; prmt.b32 %r24, %r46, %r47, %r23;\n\
    shr.u32 %r23, %r20, 3; and.b32 %r23, %r23, 0x01010101; mul.lo.u32 %r23, %r23, 255;\n\
    xor.b32 %r24, %r24, %r22; and.b32 %r24, %r24, %r23; xor.b32 %r22, %r22, %r24;\n\
    ld.global.L2::cache_hint.u16 %r29, [%rd6+2], %rd36; ld.global.L2::cache_hint.u32 %r30, [%rd6+4], %rd36;\n\
    shl.b32 %r31, %r16, 2; shr.u32 %r30, %r30, %r31; and.b32 %r30, %r30, 15;\n\
    shl.b32 %r32, %r16, 1; shr.u32 %r29, %r29, %r32; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4;\n\
    or.b32 %r33, %r30, %r29; sub.s32 %r33, %r33, 32;\n\
    shl.b32 %r25, %r16, 5; add.u32 %r25, %r25, %r19; cvt.u64.u32 %rd14, %r25;\n\
L_m_start:\n\
    mov.u32 %r53, 0;\n\
L_m_loop:\n\
    setp.ge.u32 %p2, %r53, %r50; @%p2 bra L_blk_n;\n\
    shr.u32 %r54, %r51, %r53; and.b32 %r54, %r54, 1; setp.eq.u32 %p2, %r54, 0; @%p2 bra L_m_next;\n\
    mul.wide.u32 %rd10, %r53, %r52; add.u64 %rd35, %rd8, %rd10;\n\
    add.u64 %rd11, %rd35, %rd14;\n\
    @%p9 bra L_dp_iq4;\n\
    ld.global.nc.u32 %r26, [%rd11]; ld.global.nc.u32 %r27, [%rd11+32];\n\
    mov.s32 %r28, 0; dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    mov.s32 %r25, 0; dp4a.s32.s32 %r25, %r22, %r27, %r25;\n\
    mul.lo.s32 %r28, %r28, %r33; mul.lo.s32 %r25, %r25, %r34; add.s32 %r28, %r28, %r25; bra L_red;\n\
L_dp_iq4:\n\
    ld.global.nc.u32 %r26, [%rd11]; ld.global.nc.u32 %r27, [%rd11+16];\n\
    mov.s32 %r28, 0; dp4a.s32.s32 %r28, %r21, %r26, %r28; dp4a.s32.s32 %r28, %r22, %r27, %r28;\n\
    mul.lo.s32 %r28, %r28, %r33;\n\
L_red:\n\
    shfl.sync.bfly.b32 %r55, %r28, 16, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 8, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 4, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 2, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 1, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    mov.s32 %r24, 0; @%p9 bra L_sc_q;\n\
    setp.lt.u32 %p2, %r4, 8; @!%p2 bra L_mr;\n\
    mul.wide.u32 %rd10, %r4, 4; add.u64 %rd10, %rd35, %rd10; ld.global.nc.s32 %r55, [%rd10+260]; mul.lo.s32 %r24, %r48, %r55;\n\
L_mr:\n\
    shfl.sync.bfly.b32 %r55, %r24, 4, 31, 0xffffffff; add.s32 %r24, %r24, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r24, 2, 31, 0xffffffff; add.s32 %r24, %r24, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r24, 1, 31, 0xffffffff; add.s32 %r24, %r24, %r55;\n\
L_sc_q:\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_m_next;\n\
    ld.global.nc.u16 %r36, [%rd35+256];\n\
    shr.u32 %r37, %r36, 10; and.b32 %r37, %r37, 31; and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r37, 31; @%p4 bra L_m_next;\n\
    setp.eq.u32 %p5, %r37, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_m_next;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r37, 25; mov.s32 %r41, -24; selp.s32 %r37, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39; and.b32 %r40, %r36, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16; selp.s64 %rd16, %rd17, %rd16, %p7;\n\
    mov.s64 %rd20, 0; setp.eq.s32 %p3, %r28, 0; @%p3 bra L_min_q;\n\
    ld.global.L2::cache_hint.u16 %r35, [%rd6], %rd36;\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_min_q;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_min_q;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r28; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40; setp.ge.s32 %p8, %r42, 0; @%p8 bra L_qs_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_min_q;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; add.s64 %rd20, %rd20, %rd19; bra L_min_q;\n\
L_qs_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_qs_sat; shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_qs_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_qs_sgn;\n\
L_qs_sat:\n    mov.u64 %rd19, %rd27;\n\
L_qs_sgn:\n    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; add.s64 %rd20, %rd20, %rd19;\n\
L_min_q:\n\
    @%p9 bra L_acc_s; setp.eq.s32 %p3, %r24, 0; @%p3 bra L_acc_s;\n\
    ld.global.L2::cache_hint.u16 %r35, [%rd6+2], %rd36;\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_acc_s;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_acc_s;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r24; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40; setp.ge.s32 %p8, %r42, 0; @%p8 bra L_qm_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_acc_s;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; sub.s64 %rd20, %rd20, %rd19; bra L_acc_s;\n\
L_qm_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_qm_sat; shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_qm_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_qm_sgn;\n\
L_qm_sat:\n    mov.u64 %rd19, %rd27;\n\
L_qm_sgn:\n    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; sub.s64 %rd20, %rd20, %rd19;\n\
L_acc_s:\n\
    mul.wide.u32 %rd29, %r53, 8; add.u64 %rd29, %rd24, %rd29; ld.shared.s64 %rd30, [%rd29];\n\
    add.s64 %rd30, %rd30, %rd20; st.shared.s64 [%rd29], %rd30;\n\
L_m_next:\n\
    add.u32 %r53, %r53, 1; bra L_m_loop;\n\
L_blk_n:\n\
    add.u32 %r15, %r15, 1; bra L_blk;\n\
L_pass_done:\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_pass_adv;\n\
    mov.f64 %fd1, 0d3D70000000000000; setp.eq.u32 %p1, %r38, 0; mov.u32 %r53, 0;\n\
    ld.param.u32 %r42, [param_out_stride_elems];\n\
L_pd_m:\n\
    setp.ge.u32 %p2, %r53, %r50; @%p2 bra L_pass_adv;\n\
    shr.u32 %r54, %r51, %r53; and.b32 %r54, %r54, 1; setp.eq.u32 %p2, %r54, 0; @%p2 bra L_pd_next;\n\
    mul.wide.u32 %rd29, %r53, 8; add.u64 %rd29, %rd24, %rd29; ld.shared.s64 %rd30, [%rd29];\n\
    cvt.rn.f64.s64 %fd0, %rd30; mul.rn.f64 %fd0, %fd0, %fd1; cvt.rn.f32.f64 %f2, %fd0;\n\
    mul.wide.u32 %rd29, %r53, 4; add.u64 %rd30, %rd34, %rd29;\n\
    @!%p1 bra L_do_swiglu; st.shared.f32 [%rd30], %f2; bra L_pd_next;\n\
L_do_swiglu:\n\
    ld.shared.f32 %f0, [%rd30]; mov.f32 %f1, %f2;\n\
    neg.f32 %f3, %f0; max.f32 %f3, %f3, 0fC2AE0000; min.f32 %f3, %f3, 0f42AE0000;\n\
    mul.rn.f32 %f6, %f3, 0f3FB8AA3B; cvt.rni.f32.f32 %f6, %f6;\n\
    mul.rn.f32 %f7, %f6, 0fBF317200; add.rn.f32 %f7, %f3, %f7;\n\
    mul.rn.f32 %f8, %f6, 0fB5BFBE8E; add.rn.f32 %f7, %f7, %f8;\n\
    mov.f32 %f9, 0f3C088889; mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3D2AAAAB;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3E2AAAAB;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3F000000;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3F800000;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3F800000;\n\
    cvt.rzi.s32.f32 %r40, %f6; add.s32 %r40, %r40, 127; shl.b32 %r40, %r40, 23; mov.b32 %f10, %r40;\n\
    mul.rn.f32 %f10, %f10, %f9; add.rn.f32 %f10, %f10, 0f3F800000;\n\
    div.rn.f32 %f11, 0f3F800000, %f10; mul.rn.f32 %f11, %f0, %f11; mul.rn.f32 %f11, %f11, %f1;\n\
    add.u64 %rd29, %rd32, %rd29; ld.global.nc.u32 %r41, [%rd29];\n\
    mul.wide.u32 %rd30, %r41, %r42; cvt.u64.u32 %rd31, %r7; add.u64 %rd30, %rd30, %rd31;\n\
    shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd4, %rd30; st.global.f32 [%rd30], %f11;\n\
L_pd_next:\n\
    add.u32 %r53, %r53, 1; bra L_pd_m;\n\
L_pass_adv:\n\
    add.u32 %r38, %r38, 1; setp.lt.u32 %p2, %r38, 2; @%p2 bra L_pass;\n\
L_done:\n    ret;\n}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs, `0` `.const` bank
/// replays) expert-grouped deduplicated `Q4_2D` `Down + Q24.40 atomic add` kernel:
/// loads each unique expert's down super-blocks ONCE from HBM across all matched tokens.
pub const Q4_GROUPED_DOWN_Q24_40_ADD_PTX: &[u8] = b"\
.version 7.4\n.target sm_80\n.address_size 64\n\
.visible .entry daehan_q4_grouped_down_q24_40_add(\n\
    .param .u64 param_down_ptrs,\n    .param .u64 param_act_q8_1_base,\n    .param .u64 param_token_bitmasks,\n\
    .param .u64 param_pair_slots,\n    .param .u64 param_router_w_table,\n    .param .u64 param_q24_40_acc,\n\
    .param .u32 param_hidden_dim,\n    .param .u32 param_inter_dim,\n    .param .u32 param_num_groups,\n\
    .param .u32 param_act_stride_bytes,\n    .param .u32 param_quant_kind,\n    .param .u32 param_acc_stride_elems,\n\
    .param .u32 param_m_width\n)\n{\n\
    .shared .align 8 .s64 s_acc[48];\n\
    .reg .pred %p<12>;\n    .reg .b32 %r<56>;\n    .reg .b64 %rd<37>;\n    .reg .f32 %f<6>;\n    .reg .f64 %fd<6>;\n\
    createpolicy.fractional.L2::evict_first.b64 %rd36, 1.0;\n\
    mov.u32 %r0, %ntid.x; shr.u32 %r1, %r0, 5; setp.gt.u32 %p0, %r1, 4; @%p0 bra L_done;\n\
    mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
    mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ctaid.y; mad.lo.u32 %r7, %r5, %r1, %r3;\n\
    ld.param.u32 %r8, [param_hidden_dim]; ld.param.u32 %r9, [param_inter_dim];\n\
    ld.param.u32 %r10, [param_num_groups]; ld.param.u32 %r50, [param_m_width];\n\
    setp.ge.u32 %p0, %r7, %r8; @%p0 bra L_done; setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r50, 0; @%p0 bra L_done; setp.gt.u32 %p0, %r50, 12; @%p0 bra L_done;\n\
    shr.u32 %r11, %r9, 8; ld.param.u32 %r12, [param_quant_kind]; setp.eq.u32 %p9, %r12, 1;\n\
    mov.u32 %r13, 144; mov.u32 %r14, 136; selp.u32 %r13, %r14, %r13, %p9;\n\
    ld.param.u64 %rd0, [param_down_ptrs]; ld.param.u64 %rd1, [param_act_q8_1_base];\n\
    ld.param.u64 %rd2, [param_token_bitmasks]; ld.param.u64 %rd32, [param_pair_slots];\n\
    ld.param.u64 %rd3, [param_router_w_table]; ld.param.u64 %rd4, [param_q24_40_acc];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd32, %rd32; cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4;\n\
    mul.wide.u32 %rd5, %r6, 8; add.u64 %rd6, %rd0, %rd5; ld.global.u64 %rd0, [%rd6];\n\
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd6, %rd2, %rd5; ld.global.nc.u32 %r51, [%rd6];\n\
    setp.eq.u32 %p0, %r51, 0; @%p0 bra L_done;\n\
    mul.wide.u32 %rd5, %r6, 48; add.u64 %rd32, %rd32, %rd5; add.u64 %rd3, %rd3, %rd5;\n\
    mul.lo.u32 %r15, %r11, %r13; mul.wide.u32 %rd5, %r7, %r15; add.u64 %rd0, %rd0, %rd5;\n\
    ld.param.u32 %r52, [param_act_stride_bytes];\n\
    mov.u64 %rd24, s_acc; mul.wide.u32 %rd5, %r3, 96; add.u64 %rd24, %rd24, %rd5;\n\
    mov.u32 %r44, 0xBFAD9881; mov.u32 %r45, 0xF6EADDCF; mov.u32 %r46, 0x26190D01; mov.u32 %r47, 0x71594535;\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_zi_d;\n\
    mov.u32 %r53, 0; mov.s64 %rd20, 0;\n\
L_zi:\n\
    setp.ge.u32 %p2, %r53, %r50; @%p2 bra L_zi_d;\n\
    mul.wide.u32 %rd5, %r53, 8; add.u64 %rd5, %rd24, %rd5; st.shared.s64 [%rd5], %rd20;\n\
    add.u32 %r53, %r53, 1; bra L_zi;\n\
L_zi_d:\n\
    mov.u32 %r15, 0;\n\
L_blk:\n\
    setp.ge.u32 %p2, %r15, %r11; @%p2 bra L_commit;\n\
    mul.wide.u32 %rd6, %r15, %r13; add.u64 %rd6, %rd0, %rd6;\n\
    mul.wide.u32 %rd7, %r15, 292;\n\
    @%p9 bra L_iq4_load;\n\
    shr.u32 %r16, %r4, 3; and.b32 %r17, %r4, 7;\n\
    shl.b32 %r18, %r16, 5; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 16;\n\
    cvt.u64.u32 %rd9, %r18; add.u64 %rd9, %rd6, %rd9; ld.global.L2::cache_hint.u32 %r20, [%rd9], %rd36;\n\
    and.b32 %r21, %r20, 0x0f0f0f0f; shr.u32 %r22, %r20, 4; and.b32 %r22, %r22, 0x0f0f0f0f;\n\
    ld.global.L2::cache_hint.u32 %r29, [%rd6+4], %rd36; ld.global.L2::cache_hint.u32 %r30, [%rd6+8], %rd36; ld.global.L2::cache_hint.u32 %r31, [%rd6+12], %rd36;\n\
    and.b32 %r32, %r16, 1; shl.b32 %r32, %r32, 4; shr.u32 %r35, %r29, %r32;\n\
    setp.lt.u32 %p2, %r16, 2; @%p2 bra L_sc_lo;\n\
    shr.u32 %r36, %r31, %r32; and.b32 %r33, %r36, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    shr.u32 %r36, %r36, 8; and.b32 %r34, %r36, 15;\n\
    shr.u32 %r37, %r35, 14; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r34, %r34, %r37;\n\
    bra L_q4k_min_dec;\n\
L_sc_lo:\n\
    and.b32 %r33, %r35, 63; shr.u32 %r34, %r35, 8; and.b32 %r34, %r34, 63;\n\
L_q4k_min_dec:\n\
    mov.s32 %r48, 0; setp.lt.u32 %p2, %r4, 8; @!%p2 bra L_q4k_m;\n\
    and.b32 %r32, %r4, 3; shl.b32 %r32, %r32, 3; shr.u32 %r35, %r30, %r32;\n\
    setp.lt.u32 %p3, %r4, 4; @%p3 bra L_m_lo;\n\
    shr.u32 %r36, %r31, %r32; shr.u32 %r48, %r36, 4; and.b32 %r48, %r48, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r48, %r48, %r37; bra L_q4k_m;\n\
L_m_lo:\n\
    and.b32 %r48, %r35, 63;\n\
L_q4k_m:\n\
    shl.b32 %r25, %r16, 6; add.u32 %r25, %r25, %r19; cvt.u64.u32 %rd14, %r25; bra L_m_start;\n\
L_iq4_load:\n\
    shr.u32 %r16, %r4, 2; and.b32 %r17, %r4, 3;\n\
    shl.b32 %r18, %r16, 4; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 8;\n\
    cvt.u64.u32 %rd9, %r18; add.u64 %rd9, %rd6, %rd9; ld.global.L2::cache_hint.u32 %r20, [%rd9], %rd36;\n\
    and.b32 %r23, %r20, 0x07070707; shr.u32 %r24, %r23, 4; or.b32 %r23, %r23, %r24; prmt.b32 %r23, %r23, %r23, 0x0020;\n\
    prmt.b32 %r21, %r44, %r45, %r23; prmt.b32 %r24, %r46, %r47, %r23;\n\
    shr.u32 %r23, %r20, 3; and.b32 %r23, %r23, 0x01010101; mul.lo.u32 %r23, %r23, 255;\n\
    xor.b32 %r24, %r24, %r21; and.b32 %r24, %r24, %r23; xor.b32 %r21, %r21, %r24;\n\
    shr.u32 %r20, %r20, 4;\n\
    and.b32 %r23, %r20, 0x07070707; shr.u32 %r24, %r23, 4; or.b32 %r23, %r23, %r24; prmt.b32 %r23, %r23, %r23, 0x0020;\n\
    prmt.b32 %r22, %r44, %r45, %r23; prmt.b32 %r24, %r46, %r47, %r23;\n\
    shr.u32 %r23, %r20, 3; and.b32 %r23, %r23, 0x01010101; mul.lo.u32 %r23, %r23, 255;\n\
    xor.b32 %r24, %r24, %r22; and.b32 %r24, %r24, %r23; xor.b32 %r22, %r22, %r24;\n\
    ld.global.L2::cache_hint.u16 %r29, [%rd6+2], %rd36; ld.global.L2::cache_hint.u32 %r30, [%rd6+4], %rd36;\n\
    shl.b32 %r31, %r16, 2; shr.u32 %r30, %r30, %r31; and.b32 %r30, %r30, 15;\n\
    shl.b32 %r32, %r16, 1; shr.u32 %r29, %r29, %r32; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4;\n\
    or.b32 %r33, %r30, %r29; sub.s32 %r33, %r33, 32;\n\
    shl.b32 %r25, %r16, 5; add.u32 %r25, %r25, %r19; cvt.u64.u32 %rd14, %r25;\n\
L_m_start:\n\
    mov.u32 %r53, 0;\n\
L_m_loop:\n\
    setp.ge.u32 %p2, %r53, %r50; @%p2 bra L_blk_n;\n\
    shr.u32 %r54, %r51, %r53; and.b32 %r54, %r54, 1; setp.eq.u32 %p2, %r54, 0; @%p2 bra L_m_next;\n\
    mul.wide.u32 %rd10, %r53, 4; add.u64 %rd10, %rd32, %rd10; ld.global.nc.u32 %r55, [%rd10];\n\
    mul.wide.u32 %rd10, %r55, %r52; add.u64 %rd35, %rd1, %rd10; add.u64 %rd35, %rd35, %rd7;\n\
    add.u64 %rd11, %rd35, %rd14;\n\
    @%p9 bra L_dp_iq4;\n\
    ld.global.nc.u32 %r26, [%rd11]; ld.global.nc.u32 %r27, [%rd11+32];\n\
    mov.s32 %r28, 0; dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    mov.s32 %r25, 0; dp4a.s32.s32 %r25, %r22, %r27, %r25;\n\
    mul.lo.s32 %r28, %r28, %r33; mul.lo.s32 %r25, %r25, %r34; add.s32 %r28, %r28, %r25; bra L_red;\n\
L_dp_iq4:\n\
    ld.global.nc.u32 %r26, [%rd11]; ld.global.nc.u32 %r27, [%rd11+16];\n\
    mov.s32 %r28, 0; dp4a.s32.s32 %r28, %r21, %r26, %r28; dp4a.s32.s32 %r28, %r22, %r27, %r28;\n\
    mul.lo.s32 %r28, %r28, %r33;\n\
L_red:\n\
    shfl.sync.bfly.b32 %r55, %r28, 16, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 8, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 4, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 2, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r28, 1, 31, 0xffffffff; add.s32 %r28, %r28, %r55;\n\
    mov.s32 %r24, 0; @%p9 bra L_sc_q;\n\
    setp.lt.u32 %p2, %r4, 8; @!%p2 bra L_mr;\n\
    mul.wide.u32 %rd10, %r4, 4; add.u64 %rd10, %rd35, %rd10; ld.global.nc.s32 %r55, [%rd10+260]; mul.lo.s32 %r24, %r48, %r55;\n\
L_mr:\n\
    shfl.sync.bfly.b32 %r55, %r24, 4, 31, 0xffffffff; add.s32 %r24, %r24, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r24, 2, 31, 0xffffffff; add.s32 %r24, %r24, %r55;\n\
    shfl.sync.bfly.b32 %r55, %r24, 1, 31, 0xffffffff; add.s32 %r24, %r24, %r55;\n\
L_sc_q:\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_m_next;\n\
    ld.global.nc.u16 %r36, [%rd35+256];\n\
    shr.u32 %r37, %r36, 10; and.b32 %r37, %r37, 31; and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r37, 31; @%p4 bra L_m_next;\n\
    setp.eq.u32 %p5, %r37, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_m_next;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r37, 25; mov.s32 %r41, -24; selp.s32 %r37, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39; and.b32 %r40, %r36, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16; selp.s64 %rd16, %rd17, %rd16, %p7;\n\
    mov.s64 %rd20, 0; setp.eq.s32 %p3, %r28, 0; @%p3 bra L_min_q;\n\
    ld.global.L2::cache_hint.u16 %r35, [%rd6], %rd36;\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_min_q;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_min_q;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r28; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40; setp.ge.s32 %p8, %r42, 0; @%p8 bra L_qs_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_min_q;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; add.s64 %rd20, %rd20, %rd19; bra L_min_q;\n\
L_qs_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_qs_sat; shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_qs_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_qs_sgn;\n\
L_qs_sat:\n    mov.u64 %rd19, %rd27;\n\
L_qs_sgn:\n    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; add.s64 %rd20, %rd20, %rd19;\n\
L_min_q:\n\
    @%p9 bra L_acc_s; setp.eq.s32 %p3, %r24, 0; @%p3 bra L_acc_s;\n\
    ld.global.L2::cache_hint.u16 %r35, [%rd6+2], %rd36;\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_acc_s;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_acc_s;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r24; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40; setp.ge.s32 %p8, %r42, 0; @%p8 bra L_qm_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_acc_s;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; sub.s64 %rd20, %rd20, %rd19; bra L_acc_s;\n\
L_qm_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_qm_sat; shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_qm_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_qm_sgn;\n\
L_qm_sat:\n    mov.u64 %rd19, %rd27;\n\
L_qm_sgn:\n    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; sub.s64 %rd20, %rd20, %rd19;\n\
L_acc_s:\n\
    mul.wide.u32 %rd29, %r53, 8; add.u64 %rd29, %rd24, %rd29; ld.shared.s64 %rd30, [%rd29];\n\
    add.s64 %rd30, %rd30, %rd20; st.shared.s64 [%rd29], %rd30;\n\
L_m_next:\n\
    add.u32 %r53, %r53, 1; bra L_m_loop;\n\
L_blk_n:\n\
    add.u32 %r15, %r15, 1; bra L_blk;\n\
L_commit:\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_done;\n\
    mov.f64 %fd1, 0d3D70000000000000; mov.f64 %fd2, 0d4270000000000000;\n\
    ld.param.u32 %r41, [param_acc_stride_elems]; mov.u32 %r53, 0;\n\
L_cm_m:\n\
    setp.ge.u32 %p2, %r53, %r50; @%p2 bra L_done;\n\
    shr.u32 %r54, %r51, %r53; and.b32 %r54, %r54, 1; setp.eq.u32 %p2, %r54, 0; @%p2 bra L_cm_next;\n\
    mul.wide.u32 %rd29, %r53, 8; add.u64 %rd29, %rd24, %rd29; ld.shared.s64 %rd20, [%rd29];\n\
    cvt.rn.f64.s64 %fd0, %rd20; mul.rn.f64 %fd0, %fd0, %fd1; cvt.rn.f32.f64 %f0, %fd0;\n\
    mul.wide.u32 %rd29, %r53, 4; add.u64 %rd29, %rd3, %rd29; ld.global.nc.f32 %f1, [%rd29];\n\
    mul.rn.f32 %f0, %f0, %f1;\n\
    abs.f32 %f2, %f0; mov.b32 %r40, %f2; setp.ge.u32 %p3, %r40, 0x7f800000; @%p3 bra L_cm_next;\n\
    max.f32 %f0, %f0, 0fC9000000; min.f32 %f0, %f0, 0f49000000;\n\
    cvt.f64.f32 %fd0, %f0; mul.rn.f64 %fd0, %fd0, %fd2; cvt.rni.s64.f64 %rd20, %fd0;\n\
    mov.s64 %rd26, 576460752303423488; mov.s64 %rd27, -576460752303423488;\n\
    min.s64 %rd20, %rd20, %rd26; max.s64 %rd20, %rd20, %rd27;\n\
    mul.wide.u32 %rd30, %r53, %r41; cvt.u64.u32 %rd31, %r7; add.u64 %rd30, %rd30, %rd31;\n\
    shl.b64 %rd30, %rd30, 3; add.u64 %rd30, %rd4, %rd30;\n\
    atom.global.add.u64 %rd28, [%rd30], %rd20;\n\
L_cm_next:\n\
    add.u32 %r53, %r53, 1; bra L_cm_m;\n\
L_done:\n    ret;\n}\n\0";
