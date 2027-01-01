// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Persistent zero-allocation multi-threaded cold `AVX-512` / `AVX2` / `Scalar` VQ-LUT expert
//! worker pool over [`EpochSlabStore`] (`100%` safe Rust, `0` external crates).
//!
//! All shared job buffers and per-slot `[0..MAX_COLD_POOL_BATCH]` SwiGLU FFN scratch vectors are
//! pre-allocated once during [`ColdExpertWorkerPool::new`], guaranteeing `post_init_alloc_bytes == 0`
//! in steady-state [`ColdExpertWorkerPool::eval_layer_cold_experts_into`] calls and `100%`
//! bit-identical (`0.0` float diff) accumulation order relative to sequential evaluation.

use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use daehan_contract::{
    validate_hot_weights_metadata, HotTensorDtype, HotTensorRole, HotWeightsHeader,
    HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::{f32_to_q24_40, quantize_row_symmetric_i8, vq165_swiglu_elem_f32};

use crate::aligned_arena::{apply_worker_thread_affinity_and_nice, ReadOnlyFileMmap};
use crate::checkpoint_stream::{
    decode_cold_expert_header, eval_cold_expert_vq_ffn_slice,
    eval_cold_expert_vq_ffn_slice_multi_token, eval_cold_vq165_rows_range,
    eval_cold_vq165_rows_range_multi_token,
};
use crate::simd_avx2::{prefetch_slice_l3 as prefetch_slice_l3_avx2, SimdLutBackend, Vq165LutDispatcher};
use crate::simd_avx512::{
    gemm_i8_multi_token_f32_fast, host_supports_avx512_vbmi_vnni,
    prefetch_slice_l3 as prefetch_slice_l3_avx512,
};
use crate::simd_q4::{
    decode_cold_expert_q4_header, eval_cold_expert_q4_ffn_slice,
    eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token,
    eval_cold_expert_q4_ffn_slice_multi_token, eval_cold_q4_rows_range,
    eval_cold_q4_rows_range_multi_token, eval_cold_q4_rows_range_q8_sb_multi_token,
    is_cold_expert_q4_ffn_slice, quantize_f32_slice_to_q8_sb_into, FusedTokenBatch,
    Q4SimdDispatcher, Q8SuperBlock256,
};
use crate::slab_store::EpochSlabStore;

#[inline]
const fn align_up_64(n: usize) -> usize {
    (n + 63) & !63
}

/// Byte offsets of a single `I8RowScale` (`gate + up + down`) expert inside an immutable
/// `.daehan-hot` (`DHHOT002`) file.
#[derive(Debug, Clone, Copy)]
struct OffloadedI8ExpertOffsets {
    gate_data: usize,
    gate_scale: usize,
    up_data: usize,
    up_scale: usize,
    down_data: usize,
    down_scale: usize,
}

/// Read-only `mmap` backing store for legacy `I8RowScale` static hot experts inside an immutable
/// `model.daehan-hot` (`DHHOT002`) file (`0 B / 0 s` file mutation).
///
/// Enables `HotGpuModelRuntime::load_from_file_elastic_spine` to reclaim `~5.8 GiB` of GPU VRAM
/// into the unified `64 MiB` elastic `W-TinyLFU` arena while seamlessly evaluating cold `I8`
/// experts on CPU (`0` ULP bit-exact vs GPU `I8_2D` PTX) or promoting them on-demand into GPU
/// elastic chunks.
pub struct ColdI8ExpertMmapStore {
    mmap: ReadOnlyFileMmap,
    num_layers: usize,
    experts_per_layer: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    expert_count: usize,
    table: Vec<Option<OffloadedI8ExpertOffsets>>,
}

impl fmt::Debug for ColdI8ExpertMmapStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColdI8ExpertMmapStore")
            .field("num_layers", &self.num_layers)
            .field("experts_per_layer", &self.experts_per_layer)
            .field("hidden_dim", &self.hidden_dim)
            .field("intermediate_dim", &self.intermediate_dim)
            .field("expert_count", &self.expert_count)
            .finish()
    }
}

impl ColdI8ExpertMmapStore {
    /// Exact 64-byte aligned byte offsets `[gate_w, gate_s, up_w, up_s, down_w, down_s, total]`
    /// of one packed `I8RowScale` expert inside an elastic GPU cache slot.
    #[inline]
    #[must_use]
    pub const fn packed_slot_layout(hidden_dim: usize, intermediate_dim: usize) -> [usize; 7] {
        let gu_w = intermediate_dim * hidden_dim;
        let gu_s = intermediate_dim * 4;
        let dn_w = hidden_dim * intermediate_dim;
        let dn_s = hidden_dim * 4;
        let gate_w = 0;
        let gate_s = align_up_64(gate_w + gu_w);
        let up_w = align_up_64(gate_s + gu_s);
        let up_s = align_up_64(up_w + gu_w);
        let down_w = align_up_64(up_s + gu_s);
        let down_s = align_up_64(down_w + dn_w);
        let total = align_up_64(down_s + dn_s);
        [gate_w, gate_s, up_w, up_s, down_w, down_s, total]
    }

    /// Total byte size of one packed `I8RowScale` expert slot (`3,158,016 B` for `H=2048, I=512`).
    #[inline]
    #[must_use]
    pub const fn packed_slot_bytes(hidden_dim: usize, intermediate_dim: usize) -> usize {
        Self::packed_slot_layout(hidden_dim, intermediate_dim)[6]
    }

    /// Open `hot_path` read-only and index all `I8RowScale` `HotExpertGate/Up/Down` triples.
    /// Returns `Ok(None)` if `hot_path` contains `0` `I8RowScale` static hot experts.
    pub fn open(hot_path: &Path) -> Result<Option<Self>, String> {
        let mmap = ReadOnlyFileMmap::open(hot_path)?;
        let bytes = mmap.as_slice();
        if bytes.len() < HOT_WEIGHTS_HEADER_SIZE {
            return Err("DHHOT002 file shorter than 64B header".to_owned());
        }
        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        hdr_buf.copy_from_slice(&bytes[..HOT_WEIGHTS_HEADER_SIZE]);
        let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_bytes = (preview.tensor_count as usize)
            .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE)
            .ok_or_else(|| "DHHOT002 descriptor table size overflow".to_owned())?;
        let meta_end = HOT_WEIGHTS_HEADER_SIZE
            .checked_add(desc_bytes)
            .ok_or_else(|| "DHHOT002 metadata end overflow".to_owned())?;
        if meta_end > bytes.len() {
            return Err("DHHOT002 descriptor table exceeds file length".to_owned());
        }
        let (header, descriptors) = validate_hot_weights_metadata(
            bytes.len() as u64,
            &hdr_buf,
            &bytes[HOT_WEIGHTS_HEADER_SIZE..meta_end],
        )
        .map_err(|e| format!("DHHOT002 metadata validation failed: {e:?}"))?;

        let num_layers = header.num_layers as usize;
        let experts_per_layer = header.experts_per_layer as usize;
        let hidden_dim = header.hidden_dim as usize;
        let intermediate_dim = header.intermediate_dim as usize;
        if hidden_dim == 0 || intermediate_dim == 0 {
            return Err("DHHOT002 hidden_dim and intermediate_dim must be non-zero".to_owned());
        }
        let gu_w = intermediate_dim
            .checked_mul(hidden_dim)
            .ok_or_else(|| "DHHOT002 I8 gate/up weight byte size overflow".to_owned())?;
        let gu_s = intermediate_dim
            .checked_mul(4)
            .ok_or_else(|| "DHHOT002 I8 gate/up scale byte size overflow".to_owned())?;
        let dn_w = hidden_dim
            .checked_mul(intermediate_dim)
            .ok_or_else(|| "DHHOT002 I8 down weight byte size overflow".to_owned())?;
        let dn_s = hidden_dim
            .checked_mul(4)
            .ok_or_else(|| "DHHOT002 I8 down scale byte size overflow".to_owned())?;
        let align64_checked = |n: usize| -> Result<usize, String> {
            n.checked_add(63)
                .map(|v| v & !63)
                .ok_or_else(|| "DHHOT002 I8 packed_slot_layout overflow".to_owned())
        };
        let gate_s_off = align64_checked(gu_w)?;
        let up_w_off = gate_s_off
            .checked_add(gu_s)
            .ok_or_else(|| "DHHOT002 I8 packed_slot_layout overflow".to_owned())
            .and_then(align64_checked)?;
        let up_s_off = up_w_off
            .checked_add(gu_w)
            .ok_or_else(|| "DHHOT002 I8 packed_slot_layout overflow".to_owned())
            .and_then(align64_checked)?;
        let down_w_off = up_s_off
            .checked_add(gu_s)
            .ok_or_else(|| "DHHOT002 I8 packed_slot_layout overflow".to_owned())
            .and_then(align64_checked)?;
        let down_s_off = down_w_off
            .checked_add(dn_w)
            .ok_or_else(|| "DHHOT002 I8 packed_slot_layout overflow".to_owned())
            .and_then(align64_checked)?;
        let _packed_total = down_s_off
            .checked_add(dn_s)
            .ok_or_else(|| "DHHOT002 I8 packed_slot_layout overflow".to_owned())
            .and_then(align64_checked)?;

        let total = num_layers
            .checked_mul(experts_per_layer)
            .ok_or_else(|| "DHHOT002 layer*experts table size overflow".to_owned())?;

        let mut partial: Vec<[Option<(usize, usize)>; 3]> = vec![[None, None, None]; total];
        for desc in &descriptors {
            if desc.dtype_enum() != Some(HotTensorDtype::I8RowScale) {
                continue;
            }
            let (slot_idx, exp_rows, exp_cols, exp_w, exp_s) = match desc.role_enum() {
                Some(HotTensorRole::HotExpertGate) => {
                    (0usize, intermediate_dim, hidden_dim, gu_w, gu_s)
                }
                Some(HotTensorRole::HotExpertUp) => {
                    (1usize, intermediate_dim, hidden_dim, gu_w, gu_s)
                }
                Some(HotTensorRole::HotExpertDown) => {
                    (2usize, hidden_dim, intermediate_dim, dn_w, dn_s)
                }
                _ => continue,
            };
            let l = desc.layer_idx as usize;
            let e = desc.expert_id as usize;
            if l >= num_layers || e >= experts_per_layer {
                return Err(format!(
                    "DHHOT002 I8 expert index out of range: layer={l}/{num_layers} expert={e}/{experts_per_layer}"
                ));
            }
            if (desc.rows as usize, desc.cols as usize) != (exp_rows, exp_cols) {
                return Err(format!(
                    "DHHOT002 I8 expert shape mismatch at layer={l} expert={e} slot={slot_idx}: got ({}, {}), expected ({exp_rows}, {exp_cols})",
                    desc.rows, desc.cols
                ));
            }
            if usize::try_from(desc.data_len) != Ok(exp_w)
                || usize::try_from(desc.scale_len) != Ok(exp_s)
            {
                return Err(format!(
                    "DHHOT002 I8 expert byte length mismatch at layer={l} expert={e} slot={slot_idx}: got ({}, {}), expected ({exp_w}, {exp_s})",
                    desc.data_len, desc.scale_len
                ));
            }
            let d_off = usize::try_from(desc.data_offset)
                .map_err(|_| "I8 expert data_offset overflow".to_owned())?;
            let s_off = usize::try_from(desc.scale_offset)
                .map_err(|_| "I8 expert scale_offset overflow".to_owned())?;
            if !d_off.checked_add(exp_w).is_some_and(|end| end <= bytes.len())
                || !s_off.checked_add(exp_s).is_some_and(|end| end <= bytes.len())
            {
                return Err(format!(
                    "DHHOT002 I8 expert payload/scale out of file bounds at layer={l} expert={e} slot={slot_idx}"
                ));
            }
            let slot_entry = &mut partial[l * experts_per_layer + e][slot_idx];
            if slot_entry.is_some() {
                return Err(format!(
                    "DHHOT002 duplicate I8 expert descriptor at layer={l} expert={e} slot={slot_idx}"
                ));
            }
            *slot_entry = Some((d_off, s_off));
        }

        let mut table = vec![None; total];
        let mut expert_count = 0usize;
        for (idx, triple) in partial.into_iter().enumerate() {
            match triple {
                [Some((gd, gs)), Some((ud, us)), Some((dd, ds))] => {
                    table[idx] = Some(OffloadedI8ExpertOffsets {
                        gate_data: gd,
                        gate_scale: gs,
                        up_data: ud,
                        up_scale: us,
                        down_data: dd,
                        down_scale: ds,
                    });
                    expert_count += 1;
                }
                [None, None, None] => {}
                _ => {
                    return Err(format!(
                        "DHHOT002 incomplete I8 expert triple at layer={} expert={}",
                        idx / experts_per_layer,
                        idx % experts_per_layer
                    ));
                }
            }
        }
        if expert_count == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            mmap,
            num_layers,
            experts_per_layer,
            hidden_dim,
            intermediate_dim,
            expert_count,
            table,
        }))
    }

    #[inline]
    #[must_use]
    pub fn expert_count(&self) -> usize {
        self.expert_count
    }

    #[inline]
    fn get_offsets(&self, layer_idx: usize, expert_id: u32) -> Option<OffloadedI8ExpertOffsets> {
        let e = expert_id as usize;
        if layer_idx < self.num_layers && e < self.experts_per_layer {
            self.table[layer_idx * self.experts_per_layer + e]
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub fn has_expert(&self, layer_idx: usize, expert_id: u32) -> bool {
        self.get_offsets(layer_idx, expert_id).is_some()
    }

    /// Pack `[gate_w | gate_s | up_w | up_s | down_w | down_s]` for `(layer_idx, expert_id)` into
    /// pre-allocated `dst` (`0 B` heap alloc) for elastic GPU cache upload.
    pub fn pack_expert_into(
        &self,
        layer_idx: usize,
        expert_id: u32,
        dst: &mut [u8],
    ) -> Option<usize> {
        let off = self.get_offsets(layer_idx, expert_id)?;
        let layout = Self::packed_slot_layout(self.hidden_dim, self.intermediate_dim);
        let total = layout[6];
        if dst.len() < total {
            return None;
        }
        let bytes = self.mmap.as_slice();
        let gu_w = self.intermediate_dim * self.hidden_dim;
        let gu_s = self.intermediate_dim * 4;
        let dn_w = self.hidden_dim * self.intermediate_dim;
        let dn_s = self.hidden_dim * 4;
        dst[layout[0]..layout[0] + gu_w].copy_from_slice(&bytes[off.gate_data..off.gate_data + gu_w]);
        dst[layout[1]..layout[1] + gu_s].copy_from_slice(&bytes[off.gate_scale..off.gate_scale + gu_s]);
        dst[layout[2]..layout[2] + gu_w].copy_from_slice(&bytes[off.up_data..off.up_data + gu_w]);
        dst[layout[3]..layout[3] + gu_s].copy_from_slice(&bytes[off.up_scale..off.up_scale + gu_s]);
        dst[layout[4]..layout[4] + dn_w].copy_from_slice(&bytes[off.down_data..off.down_data + dn_w]);
        dst[layout[5]..layout[5] + dn_s].copy_from_slice(&bytes[off.down_scale..off.down_scale + dn_s]);
        Some(total)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_whole_multi_token(
        &self,
        layer_idx: usize,
        m_width: usize,
        spec: UnionExpertSpec,
        act_i8_per_token: &[&[i8]],
        act_scale_per_token: &[f32],
        slot: &mut ColdSlotScratch,
    ) -> Option<SimdLutBackend> {
        let off = self.get_offsets(layer_idx, spec.expert_id)?;
        let bytes = self.mmap.as_slice();
        let h = self.hidden_dim;
        let i_dim = self.intermediate_dim;
        let gu_w = i_dim * h;
        let gu_s = i_dim * 4;
        let dn_w = h * i_dim;
        let dn_s = h * 4;
        let gate_w = &bytes[off.gate_data..off.gate_data + gu_w];
        let gate_s = &bytes[off.gate_scale..off.gate_scale + gu_s];
        let up_w = &bytes[off.up_data..off.up_data + gu_w];
        let up_s = &bytes[off.up_scale..off.up_scale + gu_s];
        let down_w = &bytes[off.down_data..off.down_data + dn_w];
        let down_s = &bytes[off.down_scale..off.down_scale + dn_s];

        let mut active_ms = [0usize; 4];
        let mut k = 0usize;
        for m in 0..m_width {
            if (spec.token_mask & (1u8 << m)) != 0 {
                active_ms[k] = m;
                k += 1;
            }
        }
        if k == 0 {
            return Some(SimdLutBackend::Avx512VbmiVnni);
        }

        let in_acts: [&[i8]; 4] = [
            act_i8_per_token[active_ms[0]],
            act_i8_per_token[active_ms[1.min(k - 1)]],
            act_i8_per_token[active_ms[2.min(k - 1)]],
            act_i8_per_token[active_ms[3.min(k - 1)]],
        ];
        let in_scales = [
            act_scale_per_token[active_ms[0]],
            act_scale_per_token[active_ms[1.min(k - 1)]],
            act_scale_per_token[active_ms[2.min(k - 1)]],
            act_scale_per_token[active_ms[3.min(k - 1)]],
        ];

        let bg = {
            let (s01, s23) = slot.scratch_gate.split_at_mut(2);
            let (s0, s1) = s01.split_at_mut(1);
            let (s2, s3) = s23.split_at_mut(1);
            let mut opts: [Option<&mut [f32]>; 4] = [
                Some(&mut s0[0][..i_dim]),
                Some(&mut s1[0][..i_dim]),
                Some(&mut s2[0][..i_dim]),
                Some(&mut s3[0][..i_dim]),
            ];
            let mut d0: [f32; 0] = [];
            let mut d1: [f32; 0] = [];
            let mut d2: [f32; 0] = [];
            let mut outs: [&mut [f32]; 4] = [
                opts[active_ms[0]].take().unwrap(),
                if k > 1 { opts[active_ms[1]].take().unwrap() } else { &mut d0[..] },
                if k > 2 { opts[active_ms[2]].take().unwrap() } else { &mut d1[..] },
                if k > 3 { opts[active_ms[3]].take().unwrap() } else { &mut d2[..] },
            ];
            gemm_i8_multi_token_f32_fast(gate_w, gate_s, h, 0, i_dim, k, in_acts, in_scales, true, &mut outs)
        };
        let bu = {
            let (s01, s23) = slot.scratch_up.split_at_mut(2);
            let (s0, s1) = s01.split_at_mut(1);
            let (s2, s3) = s23.split_at_mut(1);
            let mut opts: [Option<&mut [f32]>; 4] = [
                Some(&mut s0[0][..i_dim]),
                Some(&mut s1[0][..i_dim]),
                Some(&mut s2[0][..i_dim]),
                Some(&mut s3[0][..i_dim]),
            ];
            let mut d0: [f32; 0] = [];
            let mut d1: [f32; 0] = [];
            let mut d2: [f32; 0] = [];
            let mut outs: [&mut [f32]; 4] = [
                opts[active_ms[0]].take().unwrap(),
                if k > 1 { opts[active_ms[1]].take().unwrap() } else { &mut d0[..] },
                if k > 2 { opts[active_ms[2]].take().unwrap() } else { &mut d1[..] },
                if k > 3 { opts[active_ms[3]].take().unwrap() } else { &mut d2[..] },
            ];
            gemm_i8_multi_token_f32_fast(up_w, up_s, h, 0, i_dim, k, in_acts, in_scales, true, &mut outs)
        };

        let mut mid_scales = [1.0f32; MAX_SPEC_BATCH_TOKENS];
        for t in 0..k {
            let m = active_ms[t];
            for r in 0..i_dim {
                slot.scratch_gate[m][r] =
                    vq165_swiglu_elem_f32(slot.scratch_gate[m][r], slot.scratch_up[m][r]);
            }
            mid_scales[t] = quantize_row_symmetric_i8(
                &slot.scratch_gate[m][..i_dim],
                &mut slot.scratch_act_i8[m][..i_dim],
            );
        }

        let mid_acts: [&[i8]; 4] = [
            &slot.scratch_act_i8[active_ms[0]][..i_dim],
            &slot.scratch_act_i8[active_ms[1.min(k - 1)]][..i_dim],
            &slot.scratch_act_i8[active_ms[2.min(k - 1)]][..i_dim],
            &slot.scratch_act_i8[active_ms[3.min(k - 1)]][..i_dim],
        ];
        let bd = {
            let (s01, s23) = slot.out_f32.split_at_mut(2);
            let (s0, s1) = s01.split_at_mut(1);
            let (s2, s3) = s23.split_at_mut(1);
            let mut opts: [Option<&mut [f32]>; 4] = [
                Some(&mut s0[0][..h]),
                Some(&mut s1[0][..h]),
                Some(&mut s2[0][..h]),
                Some(&mut s3[0][..h]),
            ];
            let mut d0: [f32; 0] = [];
            let mut d1: [f32; 0] = [];
            let mut d2: [f32; 0] = [];
            let mut outs: [&mut [f32]; 4] = [
                opts[active_ms[0]].take().unwrap(),
                if k > 1 { opts[active_ms[1]].take().unwrap() } else { &mut d0[..] },
                if k > 2 { opts[active_ms[2]].take().unwrap() } else { &mut d1[..] },
                if k > 3 { opts[active_ms[3]].take().unwrap() } else { &mut d2[..] },
            ];
            gemm_i8_multi_token_f32_fast(down_w, down_s, i_dim, 0, h, k, mid_acts, mid_scales, false, &mut outs)
        };
        Some(weakest_simd_backend(weakest_simd_backend(bg, bu), bd))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_row_stripe_multi_token(
        &self,
        layer_idx: usize,
        m_width: usize,
        token_mask: u8,
        task: RowStripeTask,
        act_i8_per_token: &[&[i8]],
        act_scale_per_token: &[f32],
        slot: &mut ColdSlotScratch,
    ) -> Option<SimdLutBackend> {
        let off = self.get_offsets(layer_idx, task.expert_id)?;
        let bytes = self.mmap.as_slice();
        let h = self.hidden_dim;
        let i_dim = self.intermediate_dim;
        let row_len = task.row_end.saturating_sub(task.row_start);
        let mut active_ms = [0usize; 4];
        let mut k = 0usize;
        for m in 0..m_width {
            if (token_mask & (1u8 << m)) != 0 {
                active_ms[k] = m;
                k += 1;
            }
        }
        if k == 0 {
            return Some(SimdLutBackend::Avx512VbmiVnni);
        }
        let acts: [&[i8]; 4] = [
            act_i8_per_token[active_ms[0]],
            act_i8_per_token[active_ms[1.min(k - 1)]],
            act_i8_per_token[active_ms[2.min(k - 1)]],
            act_i8_per_token[active_ms[3.min(k - 1)]],
        ];
        let scales = [
            act_scale_per_token[active_ms[0]],
            act_scale_per_token[active_ms[1.min(k - 1)]],
            act_scale_per_token[active_ms[2.min(k - 1)]],
            act_scale_per_token[active_ms[3.min(k - 1)]],
        ];
        let b = match task.matrix {
            StripeMatrixKind::Gate | StripeMatrixKind::Up => {
                let (w_slice, s_slice) = if matches!(task.matrix, StripeMatrixKind::Gate) {
                    (
                        &bytes[off.gate_data..off.gate_data + i_dim * h],
                        &bytes[off.gate_scale..off.gate_scale + i_dim * 4],
                    )
                } else {
                    (
                        &bytes[off.up_data..off.up_data + i_dim * h],
                        &bytes[off.up_scale..off.up_scale + i_dim * 4],
                    )
                };
                let (s01, s23) = slot.scratch_gate.split_at_mut(2);
                let (s0, s1) = s01.split_at_mut(1);
                let (s2, s3) = s23.split_at_mut(1);
                let mut opts: [Option<&mut [f32]>; 4] = [
                    Some(&mut s0[0][..row_len]),
                    Some(&mut s1[0][..row_len]),
                    Some(&mut s2[0][..row_len]),
                    Some(&mut s3[0][..row_len]),
                ];
                let mut d0: [f32; 0] = [];
                let mut d1: [f32; 0] = [];
                let mut d2: [f32; 0] = [];
                let mut outs: [&mut [f32]; 4] = [
                    opts[active_ms[0]].take().unwrap(),
                    if k > 1 { opts[active_ms[1]].take().unwrap() } else { &mut d0[..] },
                    if k > 2 { opts[active_ms[2]].take().unwrap() } else { &mut d1[..] },
                    if k > 3 { opts[active_ms[3]].take().unwrap() } else { &mut d2[..] },
                ];
                gemm_i8_multi_token_f32_fast(
                    w_slice,
                    s_slice,
                    h,
                    task.row_start,
                    task.row_end,
                    k,
                    acts,
                    scales,
                    true,
                    &mut outs,
                )
            }
            StripeMatrixKind::Down => {
                let (s01, s23) = slot.out_f32.split_at_mut(2);
                let (s0, s1) = s01.split_at_mut(1);
                let (s2, s3) = s23.split_at_mut(1);
                let mut opts: [Option<&mut [f32]>; 4] = [
                    Some(&mut s0[0][..row_len]),
                    Some(&mut s1[0][..row_len]),
                    Some(&mut s2[0][..row_len]),
                    Some(&mut s3[0][..row_len]),
                ];
                let mut d0: [f32; 0] = [];
                let mut d1: [f32; 0] = [];
                let mut d2: [f32; 0] = [];
                let mut outs: [&mut [f32]; 4] = [
                    opts[active_ms[0]].take().unwrap(),
                    if k > 1 { opts[active_ms[1]].take().unwrap() } else { &mut d0[..] },
                    if k > 2 { opts[active_ms[2]].take().unwrap() } else { &mut d1[..] },
                    if k > 3 { opts[active_ms[3]].take().unwrap() } else { &mut d2[..] },
                ];
                gemm_i8_multi_token_f32_fast(
                    &bytes[off.down_data..off.down_data + h * i_dim],
                    &bytes[off.down_scale..off.down_scale + h * 4],
                    i_dim,
                    task.row_start,
                    task.row_end,
                    k,
                    acts,
                    scales,
                    false,
                    &mut outs,
                )
            }
        };
        Some(b)
    }
}

/// Maximum number of cold experts dispatched in a single parallel worker-pool batch.
pub const MAX_COLD_POOL_BATCH: usize = 24;
/// Maximum speculative verification batch width (`M in 1..=4`) per inner SIMD tile.
pub const MAX_SPEC_BATCH_TOKENS: usize = 4;
/// Extended speculative verification batch width (`M in 1..=12`, tiled in `<= 4`-token passes).
pub const MAX_SPEC_BATCH_TOKENS_EXTENDED: usize = 12;
/// CPU PSI `some` percentage threshold (`>= 50%`) triggering immediate `Condvar` sleep transition.
/// Only heavy external OS contention (`>= 50%` `some_avg10`) aborts active spinning immediately;
/// self-induced 6-core `AVX-512` inference bursts (`~20-35%`) must not trigger futex thrashing.
pub const CPU_PSI_SPIN_YIELD_THRESHOLD_PCT: f64 = 50.0;
/// Hard monotonic spin ceiling in microseconds (`M20`) before transitioning to `Condvar` sleep.
pub const SPIN_CEILING_US: u64 = 80;
/// Maximum unique cold experts deduplicated across a single `M=1..4` speculative layer (`4 * Top-8 = 32`).
const MAX_UNION_EXPERTS: usize = 32;

const EPOCH_MASK_48: u64 = 0x0000_FFFF_FFFF_FFFF;
const SPIN_POLL_STRIDE: u32 = 8;

/// Physical-core RT isolation mask (`--rt-protect-cores`, `M20`) reserving specified physical
/// cores (e.g., `[0, 1]` for `100 Hz` RT gate / Tier 1 reflex / full-duplex audio) so cold
/// inference worker affinities exclude them.
///
/// Fail-safe invariant: filtering a non-empty `discovered_p_cores` list NEVER yields `0` workers;
/// if every discovered core is listed in `rt_protect_cores`, falls back to the highest physical
/// core ID.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RtCoreIsolationMask {
    pub rt_protect_cores: Vec<usize>,
}

impl RtCoreIsolationMask {
    #[must_use]
    pub fn new(mut rt_protect_cores: Vec<usize>) -> Self {
        rt_protect_cores.sort_unstable();
        rt_protect_cores.dedup();
        Self { rt_protect_cores }
    }

    #[inline]
    #[must_use]
    pub fn is_protected(&self, core_id: usize) -> bool {
        self.rt_protect_cores.binary_search(&core_id).is_ok()
    }

    /// Filter `discovered_p_cores` to exclude all `rt_protect_cores`.
    ///
    /// If `discovered_p_cores` is non-empty and all cores are protected, falls back to the
    /// highest physical core ID (`*discovered_p_cores.iter().max().unwrap()`) so the worker
    /// pool is never left with `0` eligible cores.
    #[must_use]
    pub fn filter_worker_cores(&self, discovered_p_cores: &[usize]) -> Vec<usize> {
        if discovered_p_cores.is_empty() {
            return Vec::new();
        }
        let filtered: Vec<usize> = discovered_p_cores
            .iter()
            .copied()
            .filter(|&c| !self.is_protected(c))
            .collect();
        if filtered.is_empty() {
            let highest = *discovered_p_cores.iter().max().unwrap();
            vec![highest]
        } else {
            filtered
        }
    }

    /// Deterministically select a non-protected physical core for `worker_idx` from
    /// `discovered_p_cores` (fail-safe highest physical core if all are protected).
    #[must_use]
    pub fn select_worker_core(
        &self,
        discovered_p_cores: &[usize],
        worker_idx: usize,
    ) -> Option<usize> {
        let allowed = self.filter_worker_cores(discovered_p_cores);
        if allowed.is_empty() {
            None
        } else {
            Some(allowed[worker_idx % allowed.len()])
        }
    }
}

/// Compute default `ColdExpertWorkerPool` thread count capped to `max(1, physical_cores - 2)`
/// (`6` on an 8C/16T CPU, `<= 8`) so OS / desktop foreground apps retain at least 2 physical cores
/// and avoid AVX-512 / DDR4 contention stalls.
#[must_use]
pub const fn default_cold_pool_workers_for_logical_cpus(logical_cpus: usize) -> usize {
    let physical_cores = if logical_cpus >= 4 {
        logical_cpus / 2
    } else if logical_cpus == 0 {
        1
    } else {
        logical_cpus
    };
    let reserved = physical_cores.saturating_sub(2);
    if reserved < 1 {
        1
    } else if reserved > 8 {
        8
    } else {
        reserved
    }
}

#[inline]
const fn weakest_simd_backend(a: SimdLutBackend, b: SimdLutBackend) -> SimdLutBackend {
    match (a, b) {
        (SimdLutBackend::ScalarFallback, _) | (_, SimdLutBackend::ScalarFallback) => {
            SimdLutBackend::ScalarFallback
        }
        (SimdLutBackend::Avx2, _) | (_, SimdLutBackend::Avx2) => SimdLutBackend::Avx2,
        (SimdLutBackend::Avx512VbmiVnni, SimdLutBackend::Avx512VbmiVnni) => {
            SimdLutBackend::Avx512VbmiVnni
        }
    }
}

#[derive(Clone, Copy, Default)]
struct UnionExpertSpec {
    expert_id: u32,
    token_mask: u8,
    weights: [f32; MAX_SPEC_BATCH_TOKENS],
}

struct ColdSlotScratch {
    scratch_gate: [Vec<f32>; MAX_SPEC_BATCH_TOKENS],
    scratch_up: [Vec<f32>; MAX_SPEC_BATCH_TOKENS],
    scratch_act_i8: [Vec<i8>; MAX_SPEC_BATCH_TOKENS],
    scratch_mid_q8: [Vec<Q8SuperBlock256>; MAX_SPEC_BATCH_TOKENS],
    out_f32: [Vec<f32>; MAX_SPEC_BATCH_TOKENS],
    out_q24: [Vec<i64>; MAX_SPEC_BATCH_TOKENS],
    clamp_count: usize,
    result: Option<Result<SimdLutBackend, String>>,
}

impl ColdSlotScratch {
    fn new(hidden_dim: usize, intermediate_dim: usize) -> Self {
        let i_q8_blocks = if intermediate_dim % Q4_SUPERBLOCK_WEIGHTS == 0 {
            intermediate_dim / Q4_SUPERBLOCK_WEIGHTS
        } else {
            0
        };
        Self {
            scratch_gate: core::array::from_fn(|_| vec![0.0f32; intermediate_dim]),
            scratch_up: core::array::from_fn(|_| vec![0.0f32; intermediate_dim]),
            scratch_act_i8: core::array::from_fn(|_| vec![0i8; intermediate_dim]),
            scratch_mid_q8: core::array::from_fn(|_| vec![Q8SuperBlock256::default(); i_q8_blocks]),
            out_f32: core::array::from_fn(|_| vec![0.0f32; hidden_dim]),
            out_q24: core::array::from_fn(|_| vec![0i64; hidden_dim]),
            clamp_count: 0,
            result: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColdJobMode {
    WholeExperts,
    RowStripes,
    UnionWholeExperts,
    UnionRowStripes,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum StripeMatrixKind {
    #[default]
    Gate,
    Up,
    Down,
}

#[derive(Clone, Copy, Default)]
struct RowStripeTask {
    expert_slot: u8,
    expert_id: u32,
    matrix: StripeMatrixKind,
    row_start: usize,
    row_end: usize,
}

/// Maximum unique experts eligible for multi-core 4-row-aligned striping across all workers.
const MAX_ROW_STRIPE_EXPERTS: usize = 6;

struct ColdJobBuffer {
    epoch: u64,
    layer_idx: usize,
    m_width: usize,
    batch_len: usize,
    mode: ColdJobMode,
    use_q8_sb: bool,
    expert_ids: [u32; MAX_COLD_POOL_BATCH],
    union_specs: [UnionExpertSpec; MAX_COLD_POOL_BATCH],
    batch_act_i8: [Vec<i8>; MAX_SPEC_BATCH_TOKENS],
    batch_act_scale: [f32; MAX_SPEC_BATCH_TOKENS],
    batch_act_q8: [Vec<Q8SuperBlock256>; MAX_SPEC_BATCH_TOKENS],
    stripe_tasks: [RowStripeTask; MAX_COLD_POOL_BATCH],
    batch_mid_act_i8: [[Vec<i8>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
    batch_mid_scales: [[f32; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
    batch_mid_act_q8: [[Vec<Q8SuperBlock256>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
}

struct DispatchState {
    epoch: u64,
    stripe_gate: [[Vec<f32>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
    stripe_up: [[Vec<f32>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
    caller_act_i8: [Vec<i8>; MAX_SPEC_BATCH_TOKENS],
    caller_act_scale: [f32; MAX_SPEC_BATCH_TOKENS],
    caller_act_q8: [Vec<Q8SuperBlock256>; MAX_SPEC_BATCH_TOKENS],
}

#[inline]
fn advance_epoch(epoch: &mut u64) -> u64 {
    let candidate = epoch.wrapping_add(1) & EPOCH_MASK_48;
    let next_epoch = if candidate == 0 { 1 } else { candidate };
    *epoch = next_epoch;
    next_epoch
}

/// Partition `[0..total_rows)` into up to `target_stripes` non-empty disjoint row stripes where
/// every stripe starts on a `4`-row boundary (`row_start % 4 == 0`), guaranteeing `64 B`
/// `AVX-512` alignment (`4 * 192 B = 768 B = 12 * 64 B`) even for `cols = 256`.
#[inline]
fn append_aligned_row_stripes(
    tasks: &mut [RowStripeTask; MAX_COLD_POOL_BATCH],
    count: &mut usize,
    expert_slot: u8,
    expert_id: u32,
    matrix: StripeMatrixKind,
    total_rows: usize,
    target_stripes: usize,
) {
    let full_blocks4 = total_rows / 4;
    let actual_stripes = target_stripes.clamp(1, full_blocks4.max(1));
    let base_blocks = full_blocks4 / actual_stripes;
    let rem_blocks = full_blocks4 % actual_stripes;

    let mut cur_row = 0usize;
    for s in 0..actual_stripes {
        let blocks = base_blocks + usize::from(s < rem_blocks);
        let next_row = if s + 1 == actual_stripes {
            total_rows
        } else {
            cur_row + blocks * 4
        };
        debug_assert!(cur_row % 4 == 0);
        debug_assert!(next_row > cur_row && next_row <= total_rows);
        tasks[*count] = RowStripeTask {
            expert_slot,
            expert_id,
            matrix,
            row_start: cur_row,
            row_end: next_row,
        };
        *count += 1;
        cur_row = next_row;
    }
    debug_assert_eq!(cur_row, total_rows);
}

struct WakeState {
    job_epoch: u64,
    ready_workers: usize,
    shutdown: bool,
}

struct ColdPoolShared {
    slab_store: Arc<EpochSlabStore>,
    i8_hot_store: Option<Arc<ColdI8ExpertMmapStore>>,
    dispatcher: Vq165LutDispatcher,
    q4_dispatcher: Q4SimdDispatcher,
    hidden_dim: usize,
    intermediate_dim: usize,
    job_buf: RwLock<ColdJobBuffer>,
    /// Epoch-tagged atomic work-stealing cursor: `(epoch_48 << 16) | next_slot_16`.
    /// Prevents delayed workers from a prior epoch from ever claiming slots in a newer batch.
    claim_cursor: AtomicU64,
    /// Remaining unfinished slots in the active chunk.
    remaining_slots: AtomicUsize,
    /// Refcount of active generation turns keeping workers in zero-futex atomic spin mode.
    active_turns: AtomicUsize,
    /// Lock-free epoch counter observed by spinning workers (SeqCst-paired with `sleeping_workers`).
    atomic_job_epoch: AtomicU64,
    /// Lock-free shutdown signal observed by spinning workers.
    atomic_shutdown: AtomicBool,
    /// Number of background workers currently parked (or about to park) on `wake_cv`.
    sleeping_workers: AtomicUsize,
    /// Whether the caller thread is parked (or about to park) on `done_cv`.
    caller_parked: AtomicBool,
    /// When `true` (`CPU PSI >= 20%` or non-finite), spin loops call `thread::yield_now()`
    /// and shorten spin budgets so foreground tasks are never starved.
    psi_yield_spin: AtomicBool,
    /// Monotonic counter of spin-yield / immediate-sleep transitions under `CPU PSI >= 50%`.
    psi_spin_yield_events: AtomicU64,
    /// Monotonic counter of `80 us` spin-ceiling or PSI-triggered transitions to `Condvar` sleep.
    spin_ceiling_sleep_transitions: AtomicU64,
    /// Configured physical RT-core isolation mask (`--rt-protect-cores`).
    rt_isolation: RtCoreIsolationMask,
    /// Disjoint per-slot scratch storage (`len == MAX_COLD_POOL_BATCH`).
    slots: Vec<Mutex<ColdSlotScratch>>,
    wake_mu: Mutex<WakeState>,
    wake_cv: Condvar,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

/// RAII guard keeping [`ColdExpertWorkerPool`] background workers in bounded (`<= 80 us`)
/// active-turn atomic spin mode (`M20`).
///
/// Refcounted via `active_turns`, so nested or concurrent guards are safe; active spinning uses
/// a monotonic [`Instant::now`] `80 us` hard ceiling (`SPIN_CEILING_US`) with
/// `core::hint::spin_loop()`, transitioning immediately to `Condvar` sleep on expiry, guard
/// drop, or `CPU PSI >= 50%`.
#[must_use = "dropping ColdTurnSpinGuard immediately exits active-turn spin mode"]
pub struct ColdTurnSpinGuard<'a> {
    shared: &'a ColdPoolShared,
    entered_at: Instant,
}

impl<'a> ColdTurnSpinGuard<'a> {
    /// Monotonic microseconds elapsed since this active-turn spin guard was acquired.
    #[inline]
    #[must_use]
    pub fn elapsed_us(&self) -> u64 {
        self.entered_at.elapsed().as_micros() as u64
    }

    /// Configured hard spin ceiling in microseconds (`SPIN_CEILING_US = 80`).
    #[inline]
    #[must_use]
    pub const fn spin_ceiling_us(&self) -> u64 {
        SPIN_CEILING_US
    }

    /// True iff `CPU PSI >= 50%` is currently forcing immediate `Condvar` sleep.
    #[inline]
    #[must_use]
    pub fn is_psi_sleep_forced(&self) -> bool {
        self.shared.psi_yield_spin.load(Ordering::Acquire)
    }
}

impl fmt::Debug for ColdTurnSpinGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColdTurnSpinGuard")
            .field(
                "active_turns",
                &self.shared.active_turns.load(Ordering::Relaxed),
            )
            .field("spin_ceiling_us", &SPIN_CEILING_US)
            .field("elapsed_us", &self.elapsed_us())
            .finish()
    }
}

impl Drop for ColdTurnSpinGuard<'_> {
    fn drop(&mut self) {
        self.shared.active_turns.fetch_sub(1, Ordering::AcqRel);
    }
}

struct SlotDecrementGuard<'a> {
    shared: &'a ColdPoolShared,
}

impl Drop for SlotDecrementGuard<'_> {
    fn drop(&mut self) {
        if self.shared.remaining_slots.fetch_sub(1, Ordering::SeqCst) == 1
            && self.shared.caller_parked.load(Ordering::SeqCst)
        {
            if let Ok(_done) = self.shared.done_mu.lock() {
                self.shared.done_cv.notify_all();
            }
        }
    }
}

#[inline]
fn try_claim_slot(claim_cursor: &AtomicU64, target_epoch: u64, batch_len: usize) -> Option<usize> {
    let mut cur = claim_cursor.load(Ordering::Acquire);
    loop {
        let cur_epoch = cur >> 16;
        let cur_slot = (cur & 0xFFFF) as usize;
        if cur_epoch != target_epoch || cur_slot >= batch_len {
            return None;
        }
        let next = (target_epoch << 16) | ((cur_slot + 1) as u64);
        match claim_cursor.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(cur_slot),
            Err(observed) => cur = observed,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_one_expert_in_slot(
    slab_store: &EpochSlabStore,
    dispatcher: &Vq165LutDispatcher,
    q4_dispatcher: &Q4SimdDispatcher,
    layer_idx: usize,
    expert_id: u32,
    act_i8: &[i8],
    act_scale: f32,
    slot: &mut ColdSlotScratch,
) -> Result<SimdLutBackend, String> {
    let reader = slab_store
        .acquire_reader()
        .map_err(|e| format!("failed to acquire DHSLAB02 reader: {e}"))?;
    let slab_gen = reader
        .generation()
        .ok_or_else(|| "active DHSLAB02 generation is empty".to_owned())?;
    let (_sub, cold_slice) = slab_gen
        .layer_expert_slice(layer_idx, expert_id)
        .ok_or_else(|| {
            format!("cold expert layer={layer_idx} expert_id={expert_id} not present in DHSLAB02")
        })?;
    if is_cold_expert_q4_ffn_slice(cold_slice) {
        return eval_cold_expert_q4_ffn_slice(
            cold_slice,
            q4_dispatcher,
            act_i8,
            act_scale,
            &mut slot.scratch_gate[0],
            &mut slot.scratch_up[0],
            &mut slot.scratch_act_i8[0],
            &mut slot.out_f32[0],
        );
    }
    eval_cold_expert_vq_ffn_slice(
        cold_slice,
        dispatcher,
        act_i8,
        act_scale,
        &mut slot.scratch_gate[0],
        &mut slot.scratch_up[0],
        &mut slot.scratch_act_i8[0],
        &mut slot.out_f32[0],
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_one_union_expert_in_slot(
    slab_store: &EpochSlabStore,
    i8_hot_store: Option<&ColdI8ExpertMmapStore>,
    dispatcher: &Vq165LutDispatcher,
    q4_dispatcher: &Q4SimdDispatcher,
    layer_idx: usize,
    m_width: usize,
    spec: UnionExpertSpec,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    act_q8_per_token: Option<&[&[Q8SuperBlock256]]>,
    slot: &mut ColdSlotScratch,
) -> Result<SimdLutBackend, String> {
    let reader = slab_store
        .acquire_reader()
        .map_err(|e| format!("failed to acquire DHSLAB02 reader: {e}"))?;
    let slab_gen = reader
        .generation()
        .ok_or_else(|| "active DHSLAB02 generation is empty".to_owned())?;
    if let Some((_sub, cold_slice)) = slab_gen.layer_expert_slice(layer_idx, spec.expert_id) {
        if is_cold_expert_q4_ffn_slice(cold_slice) {
            if let Some(q8_slices) = act_q8_per_token {
                let [m0, m1, m2, m3] = &mut slot.scratch_mid_q8;
                let mut mid_refs: [&mut [Q8SuperBlock256]; MAX_SPEC_BATCH_TOKENS] = [
                    m0.as_mut_slice(),
                    m1.as_mut_slice(),
                    m2.as_mut_slice(),
                    m3.as_mut_slice(),
                ];
                let [o0, o1, o2, o3] = &mut slot.out_f32;
                let mut out_refs: [&mut [f32]; MAX_SPEC_BATCH_TOKENS] = [
                    o0.as_mut_slice(),
                    o1.as_mut_slice(),
                    o2.as_mut_slice(),
                    o3.as_mut_slice(),
                ];
                return eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token(
                    cold_slice,
                    q4_dispatcher,
                    FusedTokenBatch {
                        m_width,
                        token_mask: spec.token_mask,
                        x_blocks_per_token: q8_slices,
                    },
                    &mut mid_refs[..m_width],
                    &mut out_refs[..m_width],
                );
            }
            return eval_cold_expert_q4_ffn_slice_multi_token(
                cold_slice,
                q4_dispatcher,
                m_width,
                spec.token_mask,
                act_i8_per_token,
                act_scale_per_token,
                &mut slot.scratch_gate,
                &mut slot.scratch_up,
                &mut slot.scratch_act_i8,
                &mut slot.out_f32,
            );
        }
        return eval_cold_expert_vq_ffn_slice_multi_token(
            cold_slice,
            dispatcher,
            m_width,
            spec.token_mask,
            act_i8_per_token,
            act_scale_per_token,
            &mut slot.scratch_gate,
            &mut slot.scratch_up,
            &mut slot.scratch_act_i8,
            &mut slot.out_f32,
        );
    }
    if let Some(i8_store) = i8_hot_store {
        if let Some(simd) = i8_store.eval_whole_multi_token(
            layer_idx,
            m_width,
            spec,
            act_i8_per_token,
            act_scale_per_token,
            slot,
        ) {
            return Ok(simd);
        }
    }
    Err(format!(
        "cold expert layer={layer_idx} expert_id={} not present in DHSLAB02 or offloaded DHHOT002 I8 store",
        spec.expert_id
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_one_row_stripe_in_slot(
    slab_store: &EpochSlabStore,
    dispatcher: &Vq165LutDispatcher,
    q4_dispatcher: &Q4SimdDispatcher,
    hidden_dim: usize,
    intermediate_dim: usize,
    layer_idx: usize,
    task: RowStripeTask,
    act_i8: &[i8],
    act_scale: f32,
    slot: &mut ColdSlotScratch,
) -> Result<SimdLutBackend, String> {
    let reader = slab_store
        .acquire_reader()
        .map_err(|e| format!("failed to acquire DHSLAB02 reader: {e}"))?;
    let slab_gen = reader
        .generation()
        .ok_or_else(|| "active DHSLAB02 generation is empty".to_owned())?;
    let (_sub, cold_slice) = slab_gen
        .layer_expert_slice(layer_idx, task.expert_id)
        .ok_or_else(|| {
            format!(
                "cold expert layer={layer_idx} expert_id={} not present in DHSLAB02",
                task.expert_id
            )
        })?;
    if is_cold_expert_q4_ffn_slice(cold_slice) {
        let hdr = decode_cold_expert_q4_header(cold_slice)?;
        let quant = hdr
            .weight_quant_kind()
            .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
        let h = hdr.hidden_dim as usize;
        let i_dim = hdr.intermediate_dim as usize;
        if h != hidden_dim {
            return Err(format!(
                "cold Q4 expert hidden_dim mismatch ({h} != {hidden_dim})"
            ));
        }
        if i_dim != intermediate_dim {
            return Err(format!(
                "cold Q4 expert intermediate_dim mismatch ({i_dim} != {intermediate_dim})"
            ));
        }
        let row_len = task.row_end.saturating_sub(task.row_start);
        let backend = match task.matrix {
            StripeMatrixKind::Gate => {
                if task.row_start > task.row_end || task.row_end > i_dim {
                    return Err(format!(
                        "gate row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                        task.row_start, task.row_end
                    ));
                }
                eval_cold_q4_rows_range(
                    cold_slice,
                    quant,
                    hdr.gate_blocks_offset,
                    hdr.gate_row_scales_f16_offset,
                    h,
                    task.row_start,
                    task.row_end,
                    q4_dispatcher,
                    act_i8,
                    act_scale,
                    &mut slot.scratch_gate[0][..row_len],
                )
            }
            StripeMatrixKind::Up => {
                if task.row_start > task.row_end || task.row_end > i_dim {
                    return Err(format!(
                        "up row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                        task.row_start, task.row_end
                    ));
                }
                eval_cold_q4_rows_range(
                    cold_slice,
                    quant,
                    hdr.up_blocks_offset,
                    hdr.up_row_scales_f16_offset,
                    h,
                    task.row_start,
                    task.row_end,
                    q4_dispatcher,
                    act_i8,
                    act_scale,
                    &mut slot.scratch_gate[0][..row_len],
                )
            }
            StripeMatrixKind::Down => {
                if task.row_start > task.row_end || task.row_end > h {
                    return Err(format!(
                        "down row stripe [{}..{}) out of bounds for hidden_dim={h}",
                        task.row_start, task.row_end
                    ));
                }
                eval_cold_q4_rows_range(
                    cold_slice,
                    quant,
                    hdr.down_blocks_offset,
                    hdr.down_row_scales_f16_offset,
                    i_dim,
                    task.row_start,
                    task.row_end,
                    q4_dispatcher,
                    act_i8,
                    act_scale,
                    &mut slot.out_f32[0][..row_len],
                )
            }
        };
        return Ok(backend);
    }

    let hdr = decode_cold_expert_header(cold_slice)?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    if h != hidden_dim {
        return Err(format!(
            "cold expert hidden_dim mismatch ({h} != {hidden_dim})"
        ));
    }
    if i_dim != intermediate_dim {
        return Err(format!(
            "cold expert intermediate_dim mismatch ({i_dim} != {intermediate_dim})"
        ));
    }

    let row_len = task.row_end.saturating_sub(task.row_start);
    let backend = match task.matrix {
        StripeMatrixKind::Gate => {
            if task.row_start > task.row_end || task.row_end > i_dim {
                return Err(format!(
                    "gate row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                    task.row_start, task.row_end
                ));
            }
            eval_cold_vq165_rows_range(
                cold_slice,
                hdr.gate_packed_offset,
                hdr.gate_codebook_offset,
                hdr.gate_scales_offset,
                h,
                task.row_start,
                task.row_end,
                dispatcher,
                act_i8,
                act_scale,
                &mut slot.scratch_gate[0][..row_len],
            )
        }
        StripeMatrixKind::Up => {
            if task.row_start > task.row_end || task.row_end > i_dim {
                return Err(format!(
                    "up row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                    task.row_start, task.row_end
                ));
            }
            eval_cold_vq165_rows_range(
                cold_slice,
                hdr.up_packed_offset,
                hdr.up_codebook_offset,
                hdr.up_scales_offset,
                h,
                task.row_start,
                task.row_end,
                dispatcher,
                act_i8,
                act_scale,
                &mut slot.scratch_gate[0][..row_len],
            )
        }
        StripeMatrixKind::Down => {
            if task.row_start > task.row_end || task.row_end > h {
                return Err(format!(
                    "down row stripe [{}..{}) out of bounds for hidden_dim={h}",
                    task.row_start, task.row_end
                ));
            }
            eval_cold_vq165_rows_range(
                cold_slice,
                hdr.down_packed_offset,
                hdr.down_codebook_offset,
                hdr.down_scales_offset,
                i_dim,
                task.row_start,
                task.row_end,
                dispatcher,
                act_i8,
                act_scale,
                &mut slot.out_f32[0][..row_len],
            )
        }
    };
    Ok(backend)
}

#[allow(clippy::too_many_arguments)]
fn eval_one_union_row_stripe_in_slot(
    slab_store: &EpochSlabStore,
    i8_hot_store: Option<&ColdI8ExpertMmapStore>,
    dispatcher: &Vq165LutDispatcher,
    q4_dispatcher: &Q4SimdDispatcher,
    hidden_dim: usize,
    intermediate_dim: usize,
    layer_idx: usize,
    m_width: usize,
    token_mask: u8,
    task: RowStripeTask,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    act_q8_per_token: Option<&[&[Q8SuperBlock256]]>,
    slot: &mut ColdSlotScratch,
) -> Result<SimdLutBackend, String> {
    let reader = slab_store
        .acquire_reader()
        .map_err(|e| format!("failed to acquire DHSLAB02 reader: {e}"))?;
    let slab_gen = reader
        .generation()
        .ok_or_else(|| "active DHSLAB02 generation is empty".to_owned())?;
    let cold_slice = match slab_gen.layer_expert_slice(layer_idx, task.expert_id) {
        Some((_sub, slice)) => slice,
        None => {
            if let Some(i8_store) = i8_hot_store {
                if let Some(simd) = i8_store.eval_row_stripe_multi_token(
                    layer_idx,
                    m_width,
                    token_mask,
                    task,
                    act_i8_per_token,
                    act_scale_per_token,
                    slot,
                ) {
                    return Ok(simd);
                }
            }
            return Err(format!(
                "cold expert layer={layer_idx} expert_id={} not present in DHSLAB02 or offloaded DHHOT002 I8 store",
                task.expert_id
            ));
        }
    };
    if is_cold_expert_q4_ffn_slice(cold_slice) {
        let hdr = decode_cold_expert_q4_header(cold_slice)?;
        let quant = hdr
            .weight_quant_kind()
            .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
        let h = hdr.hidden_dim as usize;
        let i_dim = hdr.intermediate_dim as usize;
        if h != hidden_dim {
            return Err(format!(
                "cold Q4 expert hidden_dim mismatch ({h} != {hidden_dim})"
            ));
        }
        if i_dim != intermediate_dim {
            return Err(format!(
                "cold Q4 expert intermediate_dim mismatch ({i_dim} != {intermediate_dim})"
            ));
        }
        let backend = match task.matrix {
            StripeMatrixKind::Gate => {
                if task.row_start > task.row_end || task.row_end > i_dim {
                    return Err(format!(
                        "gate row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                        task.row_start, task.row_end
                    ));
                }
                if let Some(q8_slices) = act_q8_per_token {
                    eval_cold_q4_rows_range_q8_sb_multi_token(
                        cold_slice,
                        quant,
                        hdr.gate_blocks_offset,
                        h,
                        task.row_start,
                        task.row_end,
                        q4_dispatcher,
                        m_width,
                        token_mask,
                        q8_slices,
                        &mut slot.scratch_gate,
                    )
                } else {
                    eval_cold_q4_rows_range_multi_token(
                        cold_slice,
                        quant,
                        hdr.gate_blocks_offset,
                        hdr.gate_row_scales_f16_offset,
                        h,
                        task.row_start,
                        task.row_end,
                        q4_dispatcher,
                        m_width,
                        token_mask,
                        act_i8_per_token,
                        act_scale_per_token,
                        &mut slot.scratch_gate,
                    )
                }
            }
            StripeMatrixKind::Up => {
                if task.row_start > task.row_end || task.row_end > i_dim {
                    return Err(format!(
                        "up row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                        task.row_start, task.row_end
                    ));
                }
                if let Some(q8_slices) = act_q8_per_token {
                    eval_cold_q4_rows_range_q8_sb_multi_token(
                        cold_slice,
                        quant,
                        hdr.up_blocks_offset,
                        h,
                        task.row_start,
                        task.row_end,
                        q4_dispatcher,
                        m_width,
                        token_mask,
                        q8_slices,
                        &mut slot.scratch_gate,
                    )
                } else {
                    eval_cold_q4_rows_range_multi_token(
                        cold_slice,
                        quant,
                        hdr.up_blocks_offset,
                        hdr.up_row_scales_f16_offset,
                        h,
                        task.row_start,
                        task.row_end,
                        q4_dispatcher,
                        m_width,
                        token_mask,
                        act_i8_per_token,
                        act_scale_per_token,
                        &mut slot.scratch_gate,
                    )
                }
            }
            StripeMatrixKind::Down => {
                if task.row_start > task.row_end || task.row_end > h {
                    return Err(format!(
                        "down row stripe [{}..{}) out of bounds for hidden_dim={h}",
                        task.row_start, task.row_end
                    ));
                }
                if let Some(q8_slices) = act_q8_per_token {
                    eval_cold_q4_rows_range_q8_sb_multi_token(
                        cold_slice,
                        quant,
                        hdr.down_blocks_offset,
                        i_dim,
                        task.row_start,
                        task.row_end,
                        q4_dispatcher,
                        m_width,
                        token_mask,
                        q8_slices,
                        &mut slot.out_f32,
                    )
                } else {
                    eval_cold_q4_rows_range_multi_token(
                        cold_slice,
                        quant,
                        hdr.down_blocks_offset,
                        hdr.down_row_scales_f16_offset,
                        i_dim,
                        task.row_start,
                        task.row_end,
                        q4_dispatcher,
                        m_width,
                        token_mask,
                        act_i8_per_token,
                        act_scale_per_token,
                        &mut slot.out_f32,
                    )
                }
            }
        };
        return Ok(backend);
    }

    let hdr = decode_cold_expert_header(cold_slice)?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    if h != hidden_dim {
        return Err(format!(
            "cold expert hidden_dim mismatch ({h} != {hidden_dim})"
        ));
    }
    if i_dim != intermediate_dim {
        return Err(format!(
            "cold expert intermediate_dim mismatch ({i_dim} != {intermediate_dim})"
        ));
    }

    let backend = match task.matrix {
        StripeMatrixKind::Gate => {
            if task.row_start > task.row_end || task.row_end > i_dim {
                return Err(format!(
                    "gate row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                    task.row_start, task.row_end
                ));
            }
            eval_cold_vq165_rows_range_multi_token(
                cold_slice,
                hdr.gate_packed_offset,
                hdr.gate_codebook_offset,
                hdr.gate_scales_offset,
                h,
                task.row_start,
                task.row_end,
                dispatcher,
                m_width,
                token_mask,
                act_i8_per_token,
                act_scale_per_token,
                &mut slot.scratch_gate,
            )
        }
        StripeMatrixKind::Up => {
            if task.row_start > task.row_end || task.row_end > i_dim {
                return Err(format!(
                    "up row stripe [{}..{}) out of bounds for intermediate_dim={i_dim}",
                    task.row_start, task.row_end
                ));
            }
            eval_cold_vq165_rows_range_multi_token(
                cold_slice,
                hdr.up_packed_offset,
                hdr.up_codebook_offset,
                hdr.up_scales_offset,
                h,
                task.row_start,
                task.row_end,
                dispatcher,
                m_width,
                token_mask,
                act_i8_per_token,
                act_scale_per_token,
                &mut slot.scratch_gate,
            )
        }
        StripeMatrixKind::Down => {
            if task.row_start > task.row_end || task.row_end > h {
                return Err(format!(
                    "down row stripe [{}..{}) out of bounds for hidden_dim={h}",
                    task.row_start, task.row_end
                ));
            }
            eval_cold_vq165_rows_range_multi_token(
                cold_slice,
                hdr.down_packed_offset,
                hdr.down_codebook_offset,
                hdr.down_scales_offset,
                i_dim,
                task.row_start,
                task.row_end,
                dispatcher,
                m_width,
                token_mask,
                act_i8_per_token,
                act_scale_per_token,
                &mut slot.out_f32,
            )
        }
    };
    Ok(backend)
}

fn execute_claimed_slots(shared: &ColdPoolShared, target_epoch: u64) {
    let Ok(job) = shared.job_buf.read() else {
        return;
    };
    if job.epoch != target_epoch {
        return;
    }

    let batch_len = job.batch_len;
    let layer_idx = job.layer_idx;

    match job.mode {
        ColdJobMode::WholeExperts => {
            let act_scale = job.batch_act_scale[0];
            let act_slice = &job.batch_act_i8[0][..shared.hidden_dim];
            while let Some(slot_idx) =
                try_claim_slot(&shared.claim_cursor, target_epoch, batch_len)
            {
                let _slot_guard = SlotDecrementGuard { shared };
                let expert_id = job.expert_ids[slot_idx];
                if let Ok(mut slot) = shared.slots[slot_idx].lock() {
                    let res = eval_one_expert_in_slot(
                        &shared.slab_store,
                        &shared.dispatcher,
                        &shared.q4_dispatcher,
                        layer_idx,
                        expert_id,
                        act_slice,
                        act_scale,
                        &mut slot,
                    );
                    slot.result = Some(res);
                }
            }
        }
        ColdJobMode::RowStripes => {
            while let Some(slot_idx) =
                try_claim_slot(&shared.claim_cursor, target_epoch, batch_len)
            {
                let _slot_guard = SlotDecrementGuard { shared };
                let task = job.stripe_tasks[slot_idx];
                let (act_slice, act_scale) = match task.matrix {
                    StripeMatrixKind::Gate | StripeMatrixKind::Up => (
                        &job.batch_act_i8[0][..shared.hidden_dim],
                        job.batch_act_scale[0],
                    ),
                    StripeMatrixKind::Down => {
                        let e = task.expert_slot as usize;
                        (
                            &job.batch_mid_act_i8[e][0][..shared.intermediate_dim],
                            job.batch_mid_scales[e][0],
                        )
                    }
                };
                if let Ok(mut slot) = shared.slots[slot_idx].lock() {
                    let res = eval_one_row_stripe_in_slot(
                        &shared.slab_store,
                        &shared.dispatcher,
                        &shared.q4_dispatcher,
                        shared.hidden_dim,
                        shared.intermediate_dim,
                        layer_idx,
                        task,
                        act_slice,
                        act_scale,
                        &mut slot,
                    );
                    slot.result = Some(res);
                }
            }
        }
        ColdJobMode::UnionWholeExperts => {
            let m_width = job.m_width;
            let act_slices: [&[i8]; MAX_SPEC_BATCH_TOKENS] =
                core::array::from_fn(|m| &job.batch_act_i8[m][..shared.hidden_dim]);
            let act_scales = &job.batch_act_scale[..m_width];
            let q8_slices: [&[Q8SuperBlock256]; MAX_SPEC_BATCH_TOKENS] =
                core::array::from_fn(|m| job.batch_act_q8[m].as_slice());
            let q8_opt = if job.use_q8_sb && !q8_slices[0].is_empty() {
                Some(&q8_slices[..m_width])
            } else {
                None
            };
            while let Some(slot_idx) =
                try_claim_slot(&shared.claim_cursor, target_epoch, batch_len)
            {
                let _slot_guard = SlotDecrementGuard { shared };
                let spec = job.union_specs[slot_idx];
                if let Ok(mut slot) = shared.slots[slot_idx].lock() {
                    let res = eval_one_union_expert_in_slot(
                        &shared.slab_store,
                        shared.i8_hot_store.as_deref(),
                        &shared.dispatcher,
                        &shared.q4_dispatcher,
                        layer_idx,
                        m_width,
                        spec,
                        &act_slices[..m_width],
                        act_scales,
                        q8_opt,
                        &mut slot,
                    );
                    if res.is_ok() {
                        let slot_ref = &mut *slot;
                        let h = shared.hidden_dim;
                        let mut clamps = 0usize;
                        for m in 0..m_width {
                            if (spec.token_mask & (1u8 << m)) == 0 {
                                continue;
                            }
                            let weight = spec.weights[m];
                            let src_arr = &slot_ref.out_f32[m][..h];
                            let dst_arr = &mut slot_ref.out_q24[m][..h];
                            for (dst, &src) in dst_arr.iter_mut().zip(src_arr.iter()) {
                                let (q, clamped) = f32_to_q24_40(weight * src);
                                *dst = q;
                                clamps += usize::from(clamped);
                            }
                        }
                        slot_ref.clamp_count = clamps;
                    } else {
                        slot.clamp_count = 0;
                    }
                    slot.result = Some(res);
                }
            }
        }
        ColdJobMode::UnionRowStripes => {
            let m_width = job.m_width;
            let act_slices_in: [&[i8]; MAX_SPEC_BATCH_TOKENS] =
                core::array::from_fn(|m| &job.batch_act_i8[m][..shared.hidden_dim]);
            let mid_slices: [[&[i8]; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS] =
                core::array::from_fn(|e| {
                    core::array::from_fn(|m| {
                        &job.batch_mid_act_i8[e][m][..shared.intermediate_dim]
                    })
                });
            let q8_slices_in: [&[Q8SuperBlock256]; MAX_SPEC_BATCH_TOKENS] =
                core::array::from_fn(|m| job.batch_act_q8[m].as_slice());
            let q8_mid_slices: [[&[Q8SuperBlock256]; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS] =
                core::array::from_fn(|e| {
                    core::array::from_fn(|m| job.batch_mid_act_q8[e][m].as_slice())
                });
            while let Some(slot_idx) =
                try_claim_slot(&shared.claim_cursor, target_epoch, batch_len)
            {
                let _slot_guard = SlotDecrementGuard { shared };
                let task = job.stripe_tasks[slot_idx];
                let e = task.expert_slot as usize;
                let token_mask = job.union_specs[e].token_mask;
                let (act_slices, act_scales, q8_opt): (
                    &[&[i8]],
                    &[f32],
                    Option<&[&[Q8SuperBlock256]]>,
                ) = match task.matrix {
                    StripeMatrixKind::Gate | StripeMatrixKind::Up => (
                        &act_slices_in[..m_width],
                        &job.batch_act_scale[..m_width],
                        if job.use_q8_sb && !q8_slices_in[0].is_empty() {
                            Some(&q8_slices_in[..m_width])
                        } else {
                            None
                        },
                    ),
                    StripeMatrixKind::Down => (
                        &mid_slices[e][..m_width],
                        &job.batch_mid_scales[e][..m_width],
                        if job.use_q8_sb && !q8_mid_slices[e][0].is_empty() {
                            Some(&q8_mid_slices[e][..m_width])
                        } else {
                            None
                        },
                    ),
                };
                if let Ok(mut slot) = shared.slots[slot_idx].lock() {
                    let res = eval_one_union_row_stripe_in_slot(
                        &shared.slab_store,
                        shared.i8_hot_store.as_deref(),
                        &shared.dispatcher,
                        &shared.q4_dispatcher,
                        shared.hidden_dim,
                        shared.intermediate_dim,
                        layer_idx,
                        m_width,
                        token_mask,
                        task,
                        act_slices,
                        act_scales,
                        q8_opt,
                        &mut slot,
                    );
                    if res.is_ok() && task.matrix == StripeMatrixKind::Down {
                        let slot_ref = &mut *slot;
                        let spec = job.union_specs[e];
                        let row_len = task.row_end - task.row_start;
                        let mut clamps = 0usize;
                        for m in 0..m_width {
                            if (spec.token_mask & (1u8 << m)) == 0 {
                                continue;
                            }
                            let weight = spec.weights[m];
                            let src_arr = &slot_ref.out_f32[m][..row_len];
                            let dst_arr = &mut slot_ref.out_q24[m][..row_len];
                            for (dst, &src) in dst_arr.iter_mut().zip(src_arr.iter()) {
                                let (q, clamped) = f32_to_q24_40(weight * src);
                                *dst = q;
                                clamps += usize::from(clamped);
                            }
                        }
                        slot_ref.clamp_count = clamps;
                    } else {
                        slot.clamp_count = 0;
                    }
                    slot.result = Some(res);
                }
            }
        }
    }
}

fn worker_loop(shared: Arc<ColdPoolShared>, worker_idx: usize, expected_workers: usize) {
    let affinity_slot = if shared.rt_isolation.rt_protect_cores.is_empty() {
        worker_idx
    } else {
        // Offset worker affinity slot past protected low-ID RT cores (e.g., [0, 1]) safely.
        let mut slot = worker_idx;
        for &prot in &shared.rt_isolation.rt_protect_cores {
            if prot <= slot {
                slot = slot.saturating_add(1);
            }
        }
        slot
    };
    let _ = apply_worker_thread_affinity_and_nice(affinity_slot, expected_workers);
    let mut last_epoch = 0u64;
    let mut signaled_ready = false;
    let spin_ceiling = Duration::from_micros(SPIN_CEILING_US);

    loop {
        let mut spun_epoch: Option<u64> = None;

        if signaled_ready && shared.active_turns.load(Ordering::Acquire) > 0 {
            if shared.psi_yield_spin.load(Ordering::Acquire) {
                // CPU PSI >= 50%: transition immediately to Condvar sleep without spinning.
                shared.psi_spin_yield_events.fetch_add(1, Ordering::Relaxed);
                shared
                    .spin_ceiling_sleep_transitions
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                let spin_start = Instant::now();
                let mut iter = 0u32;
                loop {
                    if shared.atomic_shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    let observed = shared.atomic_job_epoch.load(Ordering::Acquire);
                    if observed != last_epoch {
                        last_epoch = observed;
                        spun_epoch = Some(observed);
                        break;
                    }
                    if shared.active_turns.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    if shared.psi_yield_spin.load(Ordering::Relaxed) {
                        shared.psi_spin_yield_events.fetch_add(1, Ordering::Relaxed);
                        shared
                            .spin_ceiling_sleep_transitions
                            .fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    if iter % SPIN_POLL_STRIDE == 0 && spin_start.elapsed() >= spin_ceiling {
                        shared
                            .spin_ceiling_sleep_transitions
                            .fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    iter = iter.wrapping_add(1);
                    core::hint::spin_loop();
                }
            }
        }

        let target_epoch = if let Some(epoch) = spun_epoch {
            epoch
        } else {
            let mut wake = shared
                .wake_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !signaled_ready {
                wake.ready_workers += 1;
                signaled_ready = true;
                if wake.ready_workers == expected_workers {
                    shared.wake_cv.notify_all();
                }
            }
            shared.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            while !wake.shutdown && !shared.atomic_shutdown.load(Ordering::SeqCst) {
                let observed = shared.atomic_job_epoch.load(Ordering::SeqCst);
                if observed != last_epoch {
                    last_epoch = observed;
                    break;
                }
                wake = shared
                    .wake_cv
                    .wait(wake)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            shared.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
            if wake.shutdown || shared.atomic_shutdown.load(Ordering::SeqCst) {
                break;
            }
            last_epoch
        };

        execute_claimed_slots(&shared, target_epoch);
    }
}

/// Persistent zero-allocation multi-threaded cold-expert `VQ-1.65b` SwiGLU FFN worker pool.
///
/// The caller thread acts as worker `0` while `num_workers - 1` persistent background threads sleep
/// on a `Condvar` between layer dispatches. All scratch buffers are allocated once in
/// [`ColdExpertWorkerPool::new`] and reused across steady-state calls with zero heap allocations.
pub struct ColdExpertWorkerPool {
    shared: Arc<ColdPoolShared>,
    dispatch_state: Mutex<DispatchState>,
    workers: Vec<JoinHandle<()>>,
    num_workers: usize,
}

impl fmt::Debug for ColdExpertWorkerPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColdExpertWorkerPool")
            .field("num_workers", &self.num_workers)
            .field("hidden_dim", &self.shared.hidden_dim)
            .field("intermediate_dim", &self.shared.intermediate_dim)
            .finish()
    }
}

impl ColdExpertWorkerPool {
    /// Construct a persistent worker pool backed by `slab_store` and pre-allocate all scratch
    /// buffers for `[0..MAX_COLD_POOL_BATCH]` slots.
    ///
    /// - Rejects `hidden_dim == 0 || intermediate_dim == 0`.
    /// - When `requested_workers == 0`, defaults to the physical-core sweet spot
    ///   `available_parallelism().map(|n| (n.get() / 2).clamp(1, 8)).unwrap_or(1)`.
    /// - Clamps effective `num_workers` to `1..=MAX_COLD_POOL_BATCH`.
    pub fn new(
        slab_store: Arc<EpochSlabStore>,
        hidden_dim: usize,
        intermediate_dim: usize,
        requested_workers: usize,
    ) -> Result<Self, String> {
        Self::with_i8_hot_store(slab_store, None, hidden_dim, intermediate_dim, requested_workers)
    }

    /// Construct a persistent worker pool backed by `slab_store` plus an optional read-only
    /// [`ColdI8ExpertMmapStore`] for offloaded `DHHOT002` `I8RowScale` experts.
    pub fn with_i8_hot_store(
        slab_store: Arc<EpochSlabStore>,
        i8_hot_store: Option<Arc<ColdI8ExpertMmapStore>>,
        hidden_dim: usize,
        intermediate_dim: usize,
        requested_workers: usize,
    ) -> Result<Self, String> {
        Self::with_i8_hot_store_and_rt_isolation(
            slab_store,
            i8_hot_store,
            hidden_dim,
            intermediate_dim,
            requested_workers,
            RtCoreIsolationMask::default(),
        )
    }

    /// Construct a persistent worker pool with explicit [`RtCoreIsolationMask`] (`--rt-protect-cores`).
    pub fn with_i8_hot_store_and_rt_isolation(
        slab_store: Arc<EpochSlabStore>,
        i8_hot_store: Option<Arc<ColdI8ExpertMmapStore>>,
        hidden_dim: usize,
        intermediate_dim: usize,
        requested_workers: usize,
        rt_isolation: RtCoreIsolationMask,
    ) -> Result<Self, String> {
        if hidden_dim == 0 || intermediate_dim == 0 {
            return Err(format!(
                "ColdExpertWorkerPool requires non-zero dimensions (hidden_dim={hidden_dim}, intermediate_dim={intermediate_dim})"
            ));
        }

        let raw_workers = if requested_workers == 0 {
            thread::available_parallelism()
                .map(|n| default_cold_pool_workers_for_logical_cpus(n.get()))
                .unwrap_or(1)
        } else {
            requested_workers
        };
        let num_workers = raw_workers.clamp(1, MAX_COLD_POOL_BATCH);

        let mut slots = Vec::with_capacity(MAX_COLD_POOL_BATCH);
        for _ in 0..MAX_COLD_POOL_BATCH {
            slots.push(Mutex::new(ColdSlotScratch::new(hidden_dim, intermediate_dim)));
        }

        let h_q8_blocks = if hidden_dim % Q4_SUPERBLOCK_WEIGHTS == 0 {
            hidden_dim / Q4_SUPERBLOCK_WEIGHTS
        } else {
            0
        };
        let i_q8_blocks = if intermediate_dim % Q4_SUPERBLOCK_WEIGHTS == 0 {
            intermediate_dim / Q4_SUPERBLOCK_WEIGHTS
        } else {
            0
        };
        let shared = Arc::new(ColdPoolShared {
            slab_store,
            i8_hot_store,
            dispatcher: Vq165LutDispatcher::new(),
            q4_dispatcher: Q4SimdDispatcher::new(),
            hidden_dim,
            intermediate_dim,
            job_buf: RwLock::new(ColdJobBuffer {
                epoch: 0,
                layer_idx: 0,
                m_width: 1,
                batch_len: 0,
                mode: ColdJobMode::WholeExperts,
                use_q8_sb: false,
                expert_ids: [0u32; MAX_COLD_POOL_BATCH],
                union_specs: [UnionExpertSpec::default(); MAX_COLD_POOL_BATCH],
                batch_act_i8: core::array::from_fn(|_| vec![0i8; hidden_dim]),
                batch_act_scale: [0.0f32; MAX_SPEC_BATCH_TOKENS],
                batch_act_q8: core::array::from_fn(|_| {
                    vec![Q8SuperBlock256::default(); h_q8_blocks]
                }),
                stripe_tasks: [RowStripeTask::default(); MAX_COLD_POOL_BATCH],
                batch_mid_act_i8: core::array::from_fn(|_| {
                    core::array::from_fn(|_| vec![0i8; intermediate_dim])
                }),
                batch_mid_scales: [[0.0f32; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
                batch_mid_act_q8: core::array::from_fn(|_| {
                    core::array::from_fn(|_| vec![Q8SuperBlock256::default(); i_q8_blocks])
                }),
            }),
            claim_cursor: AtomicU64::new(0),
            remaining_slots: AtomicUsize::new(0),
            active_turns: AtomicUsize::new(0),
            atomic_job_epoch: AtomicU64::new(0),
            atomic_shutdown: AtomicBool::new(false),
            sleeping_workers: AtomicUsize::new(0),
            caller_parked: AtomicBool::new(false),
            psi_yield_spin: AtomicBool::new(false),
            psi_spin_yield_events: AtomicU64::new(0),
            spin_ceiling_sleep_transitions: AtomicU64::new(0),
            rt_isolation,
            slots,
            wake_mu: Mutex::new(WakeState {
                job_epoch: 0,
                ready_workers: 0,
                shutdown: false,
            }),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        });

        let spawn_count = num_workers.saturating_sub(1);
        let mut workers = Vec::with_capacity(spawn_count);
        for worker_idx in 0..spawn_count {
            let worker_shared = Arc::clone(&shared);
            let spawn_res = thread::Builder::new()
                .name(format!("daehan-cold-{}", worker_idx + 1))
                .spawn(move || worker_loop(worker_shared, worker_idx, spawn_count));
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(err) => {
                    shared.atomic_shutdown.store(true, Ordering::SeqCst);
                    {
                        let mut wake = shared
                            .wake_mu
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        wake.shutdown = true;
                        shared.wake_cv.notify_all();
                    }
                    for h in workers {
                        let _ = h.join();
                    }
                    return Err(format!(
                        "failed to spawn cold worker thread {}: {err}",
                        worker_idx + 1
                    ));
                }
            }
        }

        // Wait until all background threads complete startup and enter the idle Condvar wait so
        // no thread-initialization allocation can leak past `new()` into a zero-alloc hot loop.
        if spawn_count > 0 {
            let mut wake = shared
                .wake_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while wake.ready_workers < spawn_count {
                wake = shared
                    .wake_cv
                    .wait(wake)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }

        Ok(Self {
            shared,
            dispatch_state: Mutex::new(DispatchState {
                epoch: 0,
                stripe_gate: core::array::from_fn(|_| {
                    core::array::from_fn(|_| vec![0.0f32; intermediate_dim])
                }),
                stripe_up: core::array::from_fn(|_| {
                    core::array::from_fn(|_| vec![0.0f32; intermediate_dim])
                }),
                caller_act_i8: core::array::from_fn(|_| vec![0i8; hidden_dim]),
                caller_act_scale: [1.0f32; MAX_SPEC_BATCH_TOKENS],
                caller_act_q8: core::array::from_fn(|_| {
                    vec![Q8SuperBlock256::default(); h_q8_blocks]
                }),
            }),
            workers,
            num_workers,
        })
    }

    /// Total configured worker concurrency (caller thread + persistent background workers).
    #[must_use]
    pub const fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Update the live CPU PSI `some` percentage (`>= CPU_PSI_SPIN_YIELD_THRESHOLD_PCT` = `50.0%`
    /// or non-finite enables spin-wait yielding via `std::thread::yield_now()` fail-closed).
    pub fn set_cpu_psi_pct(&self, cpu_some_pct: f64) {
        let should_yield =
            !cpu_some_pct.is_finite() || cpu_some_pct >= CPU_PSI_SPIN_YIELD_THRESHOLD_PCT;
        self.set_psi_yield_spin(should_yield);
    }

    /// Explicitly toggle PSI spin-wait yield mode.
    pub fn set_psi_yield_spin(&self, yield_spin: bool) {
        self.shared
            .psi_yield_spin
            .store(yield_spin, Ordering::Release);
    }

    /// True iff `CPU PSI >= 50%` (`CPU_PSI_SPIN_YIELD_THRESHOLD_PCT`) spin-wait yield guard is active.
    #[must_use]
    pub fn is_psi_yield_spin(&self) -> bool {
        self.shared.psi_yield_spin.load(Ordering::Acquire)
    }

    /// Cumulative spin-yield / immediate-sleep events triggered while `CPU PSI >= 50%`.
    #[must_use]
    pub fn psi_spin_yield_events(&self) -> u64 {
        self.shared.psi_spin_yield_events.load(Ordering::Relaxed)
    }

    /// Cumulative transitions from active spinning to `Condvar` sleep on `80 us` expiry or PSI.
    #[must_use]
    pub fn spin_ceiling_sleep_transitions(&self) -> u64 {
        self.shared
            .spin_ceiling_sleep_transitions
            .load(Ordering::Relaxed)
    }

    /// Configured physical RT-core isolation mask (`--rt-protect-cores`).
    #[must_use]
    pub fn rt_core_isolation(&self) -> &RtCoreIsolationMask {
        &self.shared.rt_isolation
    }

    /// Compute effective worker core assignments for `discovered_p_cores` excluding protected RT cores.
    #[must_use]
    pub fn effective_worker_core_assignments(&self, discovered_p_cores: &[usize]) -> Vec<usize> {
        let allowed = self
            .rt_core_isolation()
            .filter_worker_cores(discovered_p_cores);
        if allowed.is_empty() {
            return Vec::new();
        }
        (0..self.num_workers)
            .map(|w| allowed[w % allowed.len()])
            .collect()
    }

    /// Prefetch next-layer (`next_layer_idx`) cold expert weight prefixes into CPU L3 cache
    /// (`_MM_HINT_T2`) using quarantined safe wrappers (`0 B` heap alloc).
    ///
    /// Returns the number of expert slices prefetched.
    pub fn prefetch_next_layer_cold_experts_l3(
        &self,
        next_layer_idx: usize,
        expert_ids: &[u32],
        max_bytes_per_expert: usize,
    ) -> usize {
        if expert_ids.is_empty() || max_bytes_per_expert == 0 {
            return 0;
        }
        let Ok(reader) = self.shared.slab_store.acquire_reader() else {
            return 0;
        };
        let Some(slab_gen) = reader.generation() else {
            return 0;
        };
        let use_avx512 = host_supports_avx512_vbmi_vnni();
        let mut prefetched = 0usize;
        for &eid in expert_ids {
            if let Some((_sub, cold_slice)) = slab_gen.layer_expert_slice(next_layer_idx, eid) {
                let prefix_len = cold_slice.len().min(max_bytes_per_expert);
                if use_avx512 {
                    prefetch_slice_l3_avx512(&cold_slice[..prefix_len]);
                } else {
                    prefetch_slice_l3_avx2(&cold_slice[..prefix_len]);
                }
                prefetched += 1;
            }
        }
        prefetched
    }

    /// Enter active-turn zero-futex atomic spin mode for background workers.
    ///
    /// While any returned [`ColdTurnSpinGuard`] is live, workers spin on `atomic_job_epoch`
    /// between consecutive layer dispatches (eliminating per-layer OS futex wakes) and return to
    /// `Condvar` sleep (`0.0%` idle CPU) as soon as the final guard drops or the spin budget
    /// expires.
    pub fn enter_active_turn(&self) -> ColdTurnSpinGuard<'_> {
        self.shared.active_turns.fetch_add(1, Ordering::AcqRel);
        ColdTurnSpinGuard {
            shared: &self.shared,
            entered_at: Instant::now(),
        }
    }

    fn dispatch_and_wait_epoch(&self, next_epoch: u64) -> Result<(), String> {
        // Dekker/SeqCst barrier: publish epoch before reading `sleeping_workers` so no
        // worker parking on `wake_cv` can ever miss a wakeup.
        self.shared
            .atomic_job_epoch
            .store(next_epoch, Ordering::SeqCst);
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let mut wake = self
                .shared
                .wake_mu
                .lock()
                .map_err(|_| "cold worker pool wake lock poisoned".to_owned())?;
            wake.job_epoch = next_epoch;
            self.shared.wake_cv.notify_all();
        }

        // Caller acts as worker 0 and shares the same atomic claim cursor.
        execute_claimed_slots(&self.shared, next_epoch);

        if self.shared.remaining_slots.load(Ordering::Acquire) != 0 {
            if self.is_psi_yield_spin() {
                self.shared
                    .psi_spin_yield_events
                    .fetch_add(1, Ordering::Relaxed);
                self.shared
                    .spin_ceiling_sleep_transitions
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                let spin_start = Instant::now();
                let spin_ceiling = Duration::from_micros(SPIN_CEILING_US);
                let mut iter = 0u32;
                while self.shared.remaining_slots.load(Ordering::Acquire) != 0 {
                    if self.shared.psi_yield_spin.load(Ordering::Relaxed) {
                        self.shared
                            .psi_spin_yield_events
                            .fetch_add(1, Ordering::Relaxed);
                        self.shared
                            .spin_ceiling_sleep_transitions
                            .fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    if iter % SPIN_POLL_STRIDE == 0 && spin_start.elapsed() >= spin_ceiling {
                        self.shared
                            .spin_ceiling_sleep_transitions
                            .fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    iter = iter.wrapping_add(1);
                    core::hint::spin_loop();
                }
            }
        }

        if self.shared.remaining_slots.load(Ordering::Acquire) != 0 {
            let mut done = self
                .shared
                .done_mu
                .lock()
                .map_err(|_| "cold worker pool completion lock poisoned".to_owned())?;
            self.shared.caller_parked.store(true, Ordering::SeqCst);
            let mut wait_err: Option<String> = None;
            while self.shared.remaining_slots.load(Ordering::SeqCst) > 0 {
                match self.shared.done_cv.wait(done) {
                    Ok(guard) => done = guard,
                    Err(_) => {
                        wait_err = Some("cold worker pool completion wait poisoned".to_owned());
                        break;
                    }
                }
            }
            self.shared.caller_parked.store(false, Ordering::SeqCst);
            if let Some(err) = wait_err {
                return Err(err);
            }
        }

        Ok(())
    }

    fn eval_row_striped_pair_into(
        &self,
        dispatch: &mut DispatchState,
        layer_idx: usize,
        selected_cold: &[(u32, f32)],
        act_i8: &[i8],
        act_scale: f32,
        out_accum: &mut [f32],
    ) -> Result<Option<SimdLutBackend>, String> {
        let hidden_dim = self.shared.hidden_dim;
        let intermediate_dim = self.shared.intermediate_dim;
        let num_experts = selected_cold.len();
        debug_assert!((1..=2).contains(&num_experts));

        // --- Phase 1: gate + up row stripes across all workers in 1 spin barrier ---
        let num_matrices = num_experts * 2;
        let target_p1 = self.num_workers.max(num_matrices).min(MAX_COLD_POOL_BATCH);
        let base_p1 = target_p1 / num_matrices;
        let rem_p1 = target_p1 % num_matrices;

        let mut phase1_tasks = [RowStripeTask::default(); MAX_COLD_POOL_BATCH];
        let mut phase1_count = 0usize;
        let mut mat_idx = 0usize;
        for (e, &(expert_id, _weight)) in selected_cold.iter().enumerate() {
            let gate_stripes = base_p1 + usize::from(mat_idx < rem_p1);
            mat_idx += 1;
            append_aligned_row_stripes(
                &mut phase1_tasks,
                &mut phase1_count,
                e as u8,
                expert_id,
                StripeMatrixKind::Gate,
                intermediate_dim,
                gate_stripes,
            );

            let up_stripes = base_p1 + usize::from(mat_idx < rem_p1);
            mat_idx += 1;
            append_aligned_row_stripes(
                &mut phase1_tasks,
                &mut phase1_count,
                e as u8,
                expert_id,
                StripeMatrixKind::Up,
                intermediate_dim,
                up_stripes,
            );
        }

        let epoch_p1 = advance_epoch(&mut dispatch.epoch);
        {
            let mut job = self
                .shared
                .job_buf
                .write()
                .map_err(|_| "cold worker pool job lock poisoned".to_owned())?;
            job.epoch = epoch_p1;
            job.layer_idx = layer_idx;
            job.m_width = 1;
            job.batch_act_scale[0] = act_scale;
            job.batch_len = phase1_count;
            job.mode = ColdJobMode::RowStripes;
            job.stripe_tasks[..phase1_count].copy_from_slice(&phase1_tasks[..phase1_count]);
            job.batch_act_i8[0][..hidden_dim].copy_from_slice(act_i8);
            self.shared
                .remaining_slots
                .store(phase1_count, Ordering::Release);
            self.shared
                .claim_cursor
                .store(epoch_p1 << 16, Ordering::Release);
        }

        self.dispatch_and_wait_epoch(epoch_p1)?;

        let mut merged: Option<SimdLutBackend> = None;
        let mut first_err: Option<String> = None;
        for (task_idx, task) in phase1_tasks[..phase1_count].iter().enumerate() {
            let mut slot = self.shared.slots[task_idx]
                .lock()
                .map_err(|_| "cold worker pool slot lock poisoned".to_owned())?;
            let slot_res = slot
                .result
                .take()
                .ok_or_else(|| "cold worker pool row-stripe slot missing result".to_owned())?;
            match slot_res {
                Ok(simd) => {
                    merged = Some(match merged {
                        Some(prev) => weakest_simd_backend(prev, simd),
                        None => simd,
                    });
                    if first_err.is_none() {
                        let e = task.expert_slot as usize;
                        let row_len = task.row_end - task.row_start;
                        match task.matrix {
                            StripeMatrixKind::Gate => {
                                dispatch.stripe_gate[e][0][task.row_start..task.row_end]
                                    .copy_from_slice(&slot.scratch_gate[0][..row_len]);
                            }
                            StripeMatrixKind::Up => {
                                dispatch.stripe_up[e][0][task.row_start..task.row_end]
                                    .copy_from_slice(&slot.scratch_gate[0][..row_len]);
                            }
                            StripeMatrixKind::Down => {}
                        }
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        // --- Midpoint on caller (< 0.5 us in L1): bit-exact in-place SwiGLU ---
        for e in 0..num_experts {
            let gate_buf = &mut dispatch.stripe_gate[e][0][..intermediate_dim];
            let up_buf = &dispatch.stripe_up[e][0][..intermediate_dim];
            for idx in 0..intermediate_dim {
                gate_buf[idx] = vq165_swiglu_elem_f32(gate_buf[idx], up_buf[idx]);
            }
        }

        // --- Phase 2: down [0..hidden_dim] row stripes across all workers in 1 spin barrier ---
        let target_p2 = self.num_workers.max(num_experts).min(MAX_COLD_POOL_BATCH);
        let base_p2 = target_p2 / num_experts;
        let rem_p2 = target_p2 % num_experts;

        let mut phase2_tasks = [RowStripeTask::default(); MAX_COLD_POOL_BATCH];
        let mut phase2_count = 0usize;
        for (e, &(expert_id, _weight)) in selected_cold.iter().enumerate() {
            let down_stripes = base_p2 + usize::from(e < rem_p2);
            append_aligned_row_stripes(
                &mut phase2_tasks,
                &mut phase2_count,
                e as u8,
                expert_id,
                StripeMatrixKind::Down,
                hidden_dim,
                down_stripes,
            );
        }

        let epoch_p2 = advance_epoch(&mut dispatch.epoch);
        {
            let mut job = self
                .shared
                .job_buf
                .write()
                .map_err(|_| "cold worker pool job lock poisoned".to_owned())?;
            job.epoch = epoch_p2;
            job.layer_idx = layer_idx;
            job.m_width = 1;
            job.batch_len = phase2_count;
            job.mode = ColdJobMode::RowStripes;
            job.stripe_tasks[..phase2_count].copy_from_slice(&phase2_tasks[..phase2_count]);
            for e in 0..num_experts {
                let mid_scale = quantize_row_symmetric_i8(
                    &dispatch.stripe_gate[e][0][..intermediate_dim],
                    &mut job.batch_mid_act_i8[e][0][..intermediate_dim],
                );
                job.batch_mid_scales[e][0] = mid_scale;
            }
            self.shared
                .remaining_slots
                .store(phase2_count, Ordering::Release);
            self.shared
                .claim_cursor
                .store(epoch_p2 << 16, Ordering::Release);
        }

        self.dispatch_and_wait_epoch(epoch_p2)?;

        // Accumulate in strict `0..selected_cold.len()` order (`phase2_tasks` emits all disjoint
        // stripes of expert 0 before all disjoint stripes of expert 1).
        for (task_idx, task) in phase2_tasks[..phase2_count].iter().enumerate() {
            let mut slot = self.shared.slots[task_idx]
                .lock()
                .map_err(|_| "cold worker pool slot lock poisoned".to_owned())?;
            let slot_res = slot
                .result
                .take()
                .ok_or_else(|| "cold worker pool down-stripe slot missing result".to_owned())?;
            match slot_res {
                Ok(simd) => {
                    merged = Some(match merged {
                        Some(prev) => weakest_simd_backend(prev, simd),
                        None => simd,
                    });
                    if first_err.is_none() {
                        let weight = selected_cold[task.expert_slot as usize].1;
                        let row_len = task.row_end - task.row_start;
                        for (dst, &src) in out_accum[task.row_start..task.row_end]
                            .iter_mut()
                            .zip(slot.out_f32[0][..row_len].iter())
                        {
                            *dst += weight * src;
                        }
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        Ok(merged)
    }

    /// Evaluate all `(expert_id, weight)` cold experts for `layer_idx` and accumulate their
    /// weighted SwiGLU FFN outputs into `out_accum[..hidden_dim]`.
    ///
    /// - Guarantees `0 B` heap allocation on error-free steady-state calls.
    /// - Accumulates in strict `0..selected_cold.len()` order for `100%` bit-identical (`0.0`
    ///   float diff) parity with sequential [`eval_cold_expert_vq_ffn_slice`] evaluation.
    pub fn eval_layer_cold_experts_into(
        &self,
        layer_idx: usize,
        selected_cold: &[(u32, f32)],
        act_i8: &[i8],
        act_scale: f32,
        out_accum: &mut [f32],
    ) -> Result<Option<SimdLutBackend>, String> {
        let hidden_dim = self.shared.hidden_dim;
        if act_i8.len() != hidden_dim {
            return Err(format!(
                "act_i8 length mismatch ({} != {hidden_dim})",
                act_i8.len()
            ));
        }
        if out_accum.len() < hidden_dim {
            return Err(format!(
                "out_accum length too small ({} < {hidden_dim})",
                out_accum.len()
            ));
        }

        out_accum[..hidden_dim].fill(0.0);
        if selected_cold.is_empty() {
            return Ok(None);
        }

        let mut dispatch = self
            .dispatch_state
            .lock()
            .map_err(|_| "cold worker pool dispatch lock poisoned".to_owned())?;

        // Intra-expert 4-row-aligned row-striped parallelism for 1..=2 cold miss layers:
        // saturates all `num_workers` CPU cores (e.g. 8 cores) across DDR bandwidth in 2 spin barriers.
        if self.num_workers >= 2
            && (1..=2).contains(&selected_cold.len())
            && self.shared.intermediate_dim >= 16
            && self.shared.hidden_dim >= 16
        {
            return self.eval_row_striped_pair_into(
                &mut dispatch,
                layer_idx,
                selected_cold,
                act_i8,
                act_scale,
                out_accum,
            );
        }

        // Fast-path: 0 Condvar wake overhead for 1-worker pools or tiny-dim single-expert batches.
        if selected_cold.len() == 1 || self.num_workers <= 1 {
            let mut slot = self.shared.slots[0]
                .lock()
                .map_err(|_| "cold worker pool slot 0 lock poisoned".to_owned())?;
            let mut merged: Option<SimdLutBackend> = None;
            for &(expert_id, weight) in selected_cold {
                let simd = eval_one_expert_in_slot(
                    &self.shared.slab_store,
                    &self.shared.dispatcher,
                    &self.shared.q4_dispatcher,
                    layer_idx,
                    expert_id,
                    act_i8,
                    act_scale,
                    &mut slot,
                )?;
                merged = Some(match merged {
                    Some(prev) => weakest_simd_backend(prev, simd),
                    None => simd,
                });
                for (dst, &src) in out_accum[..hidden_dim]
                    .iter_mut()
                    .zip(slot.out_f32[0].iter())
                {
                    *dst += weight * src;
                }
            }
            return Ok(merged);
        }

        let mut merged: Option<SimdLutBackend> = None;

        for chunk in selected_cold.chunks(MAX_COLD_POOL_BATCH) {
            if chunk.len() == 1 {
                let (expert_id, weight) = chunk[0];
                let mut slot = self.shared.slots[0]
                    .lock()
                    .map_err(|_| "cold worker pool slot 0 lock poisoned".to_owned())?;
                let simd = eval_one_expert_in_slot(
                    &self.shared.slab_store,
                    &self.shared.dispatcher,
                    &self.shared.q4_dispatcher,
                    layer_idx,
                    expert_id,
                    act_i8,
                    act_scale,
                    &mut slot,
                )?;
                merged = Some(match merged {
                    Some(prev) => weakest_simd_backend(prev, simd),
                    None => simd,
                });
                for (dst, &src) in out_accum[..hidden_dim]
                    .iter_mut()
                    .zip(slot.out_f32[0].iter())
                {
                    *dst += weight * src;
                }
                continue;
            }

            let next_epoch = advance_epoch(&mut dispatch.epoch);

            {
                let mut job = self
                    .shared
                    .job_buf
                    .write()
                    .map_err(|_| "cold worker pool job lock poisoned".to_owned())?;
                job.epoch = next_epoch;
                job.layer_idx = layer_idx;
                job.m_width = 1;
                job.batch_act_scale[0] = act_scale;
                job.batch_len = chunk.len();
                job.mode = ColdJobMode::WholeExperts;
                for (slot_idx, &(eid, _weight)) in chunk.iter().enumerate() {
                    job.expert_ids[slot_idx] = eid;
                }
                job.batch_act_i8[0][..hidden_dim].copy_from_slice(act_i8);
                self.shared
                    .remaining_slots
                    .store(chunk.len(), Ordering::Release);
                self.shared
                    .claim_cursor
                    .store(next_epoch << 16, Ordering::Release);
            }

            self.dispatch_and_wait_epoch(next_epoch)?;

            // Strict 0..chunk.len() order guarantees 100% bit-identical FP32 summation.
            for (slot_idx, &(_eid, weight)) in chunk.iter().enumerate() {
                let mut slot = self.shared.slots[slot_idx]
                    .lock()
                    .map_err(|_| "cold worker pool slot lock poisoned".to_owned())?;
                let slot_res = slot
                    .result
                    .take()
                    .ok_or_else(|| "cold worker pool slot missing result".to_owned())?;
                let simd = slot_res?;
                merged = Some(match merged {
                    Some(prev) => weakest_simd_backend(prev, simd),
                    None => simd,
                });
                for (dst, &src) in out_accum[..hidden_dim]
                    .iter_mut()
                    .zip(slot.out_f32[0].iter())
                {
                    *dst += weight * src;
                }
            }
        }

        Ok(merged)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_union_row_striped_pair_q24_40_into(
        &self,
        epoch_ref: &mut u64,
        stripe_gate: &mut [[Vec<f32>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
        stripe_up: &mut [[Vec<f32>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
        layer_idx: usize,
        m_width: usize,
        union_specs: &[UnionExpertSpec],
        per_token_act_i8: &[&[i8]],
        per_token_act_scale: &[f32],
        per_token_act_q8: Option<&[&[Q8SuperBlock256]]>,
        out_q24_40_per_token: &mut [&mut [i64]],
    ) -> Result<(Option<SimdLutBackend>, usize, usize), String> {
        let hidden_dim = self.shared.hidden_dim;
        let intermediate_dim = self.shared.intermediate_dim;
        let num_experts = union_specs.len();
        debug_assert!((1..=MAX_ROW_STRIPE_EXPERTS).contains(&num_experts));

        // --- Phase 1: gate + up 4-row-aligned stripes across all workers in 1 spin barrier ---
        let num_matrices = num_experts * 2;
        let target_p1 = self.num_workers.max(num_matrices).min(MAX_COLD_POOL_BATCH);
        let base_p1 = target_p1 / num_matrices;
        let rem_p1 = target_p1 % num_matrices;

        let mut phase1_tasks = [RowStripeTask::default(); MAX_COLD_POOL_BATCH];
        let mut phase1_count = 0usize;
        let mut mat_idx = 0usize;
        for (e, spec) in union_specs.iter().enumerate() {
            let gate_stripes = base_p1 + usize::from(mat_idx < rem_p1);
            mat_idx += 1;
            append_aligned_row_stripes(
                &mut phase1_tasks,
                &mut phase1_count,
                e as u8,
                spec.expert_id,
                StripeMatrixKind::Gate,
                intermediate_dim,
                gate_stripes,
            );

            let up_stripes = base_p1 + usize::from(mat_idx < rem_p1);
            mat_idx += 1;
            append_aligned_row_stripes(
                &mut phase1_tasks,
                &mut phase1_count,
                e as u8,
                spec.expert_id,
                StripeMatrixKind::Up,
                intermediate_dim,
                up_stripes,
            );
        }

        let epoch_p1 = advance_epoch(epoch_ref);
        {
            let mut job = self
                .shared
                .job_buf
                .write()
                .map_err(|_| "cold worker pool job lock poisoned".to_owned())?;
            job.epoch = epoch_p1;
            job.layer_idx = layer_idx;
            job.m_width = m_width;
            job.batch_len = phase1_count;
            job.mode = ColdJobMode::UnionRowStripes;
            job.use_q8_sb = per_token_act_q8.is_some();
            job.union_specs[..num_experts].copy_from_slice(union_specs);
            job.stripe_tasks[..phase1_count].copy_from_slice(&phase1_tasks[..phase1_count]);
            for m in 0..m_width {
                job.batch_act_i8[m][..hidden_dim].copy_from_slice(per_token_act_i8[m]);
                job.batch_act_scale[m] = per_token_act_scale[m];
                if let Some(q8_slices) = per_token_act_q8 {
                    let nb = q8_slices[m].len();
                    job.batch_act_q8[m][..nb].copy_from_slice(q8_slices[m]);
                }
            }
            self.shared
                .remaining_slots
                .store(phase1_count, Ordering::Release);
            self.shared
                .claim_cursor
                .store(epoch_p1 << 16, Ordering::Release);
        }

        self.dispatch_and_wait_epoch(epoch_p1)?;

        let mut merged: Option<SimdLutBackend> = None;
        let mut first_err: Option<String> = None;
        for (task_idx, task) in phase1_tasks[..phase1_count].iter().enumerate() {
            let mut slot = self.shared.slots[task_idx]
                .lock()
                .map_err(|_| "cold worker pool slot lock poisoned".to_owned())?;
            let slot_res = slot
                .result
                .take()
                .ok_or_else(|| "cold worker pool union row-stripe slot missing result".to_owned())?;
            match slot_res {
                Ok(simd) => {
                    merged = Some(match merged {
                        Some(prev) => weakest_simd_backend(prev, simd),
                        None => simd,
                    });
                    if first_err.is_none() {
                        let e = task.expert_slot as usize;
                        let mask = union_specs[e].token_mask;
                        let row_len = task.row_end - task.row_start;
                        for m in 0..m_width {
                            if (mask & (1u8 << m)) == 0 {
                                continue;
                            }
                            match task.matrix {
                                StripeMatrixKind::Gate => {
                                    stripe_gate[e][m][task.row_start..task.row_end]
                                        .copy_from_slice(&slot.scratch_gate[m][..row_len]);
                                }
                                StripeMatrixKind::Up => {
                                    stripe_up[e][m][task.row_start..task.row_end]
                                        .copy_from_slice(&slot.scratch_gate[m][..row_len]);
                                }
                                StripeMatrixKind::Down => {}
                            }
                        }
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        // --- Midpoint on caller: bit-exact in-place SwiGLU across active (e, m) ---
        for (e, spec) in union_specs.iter().enumerate() {
            for m in 0..m_width {
                if (spec.token_mask & (1u8 << m)) == 0 {
                    continue;
                }
                let gate_buf = &mut stripe_gate[e][m][..intermediate_dim];
                let up_buf = &stripe_up[e][m][..intermediate_dim];
                for idx in 0..intermediate_dim {
                    gate_buf[idx] = vq165_swiglu_elem_f32(gate_buf[idx], up_buf[idx]);
                }
            }
        }

        // --- Phase 2: down [0..hidden_dim] 4-row-aligned stripes across all workers ---
        let target_p2 = self.num_workers.max(num_experts).min(MAX_COLD_POOL_BATCH);
        let base_p2 = target_p2 / num_experts;
        let rem_p2 = target_p2 % num_experts;

        let mut phase2_tasks = [RowStripeTask::default(); MAX_COLD_POOL_BATCH];
        let mut phase2_count = 0usize;
        for (e, spec) in union_specs.iter().enumerate() {
            let down_stripes = base_p2 + usize::from(e < rem_p2);
            append_aligned_row_stripes(
                &mut phase2_tasks,
                &mut phase2_count,
                e as u8,
                spec.expert_id,
                StripeMatrixKind::Down,
                hidden_dim,
                down_stripes,
            );
        }

        let epoch_p2 = advance_epoch(epoch_ref);
        {
            let mut job = self
                .shared
                .job_buf
                .write()
                .map_err(|_| "cold worker pool job lock poisoned".to_owned())?;
            job.epoch = epoch_p2;
            job.layer_idx = layer_idx;
            job.m_width = m_width;
            job.batch_len = phase2_count;
            job.mode = ColdJobMode::UnionRowStripes;
            job.use_q8_sb = per_token_act_q8.is_some();
            job.union_specs[..num_experts].copy_from_slice(union_specs);
            job.stripe_tasks[..phase2_count].copy_from_slice(&phase2_tasks[..phase2_count]);
            let use_mid_q8 = per_token_act_q8.is_some()
                && intermediate_dim % Q4_SUPERBLOCK_WEIGHTS == 0;
            for (e, spec) in union_specs.iter().enumerate() {
                for m in 0..m_width {
                    if (spec.token_mask & (1u8 << m)) == 0 {
                        continue;
                    }
                    let mid_scale = quantize_row_symmetric_i8(
                        &stripe_gate[e][m][..intermediate_dim],
                        &mut job.batch_mid_act_i8[e][m][..intermediate_dim],
                    );
                    job.batch_mid_scales[e][m] = mid_scale;
                    if use_mid_q8 {
                        let nb = intermediate_dim / Q4_SUPERBLOCK_WEIGHTS;
                        let _ = quantize_f32_slice_to_q8_sb_into(
                            &stripe_gate[e][m][..intermediate_dim],
                            &mut job.batch_mid_act_q8[e][m][..nb],
                        );
                    }
                }
            }
            self.shared
                .remaining_slots
                .store(phase2_count, Ordering::Release);
            self.shared
                .claim_cursor
                .store(epoch_p2 << 16, Ordering::Release);
        }

        self.dispatch_and_wait_epoch(epoch_p2)?;

        let mut clamp_count = 0usize;
        for (task_idx, task) in phase2_tasks[..phase2_count].iter().enumerate() {
            let mut slot = self.shared.slots[task_idx]
                .lock()
                .map_err(|_| "cold worker pool slot lock poisoned".to_owned())?;
            let slot_res = slot
                .result
                .take()
                .ok_or_else(|| "cold worker pool union down-stripe slot missing result".to_owned())?;
            match slot_res {
                Ok(simd) => {
                    merged = Some(match merged {
                        Some(prev) => weakest_simd_backend(prev, simd),
                        None => simd,
                    });
                    if first_err.is_none() {
                        let e = task.expert_slot as usize;
                        let spec = union_specs[e];
                        let row_len = task.row_end - task.row_start;
                        clamp_count += slot.clamp_count;
                        for m in 0..m_width {
                            if (spec.token_mask & (1u8 << m)) == 0 {
                                continue;
                            }
                            let dst_slice = &mut out_q24_40_per_token[m][task.row_start..task.row_end];
                            for (dst, &q) in dst_slice.iter_mut().zip(slot.out_q24[m][..row_len].iter()) {
                                *dst = dst.saturating_add(q);
                            }
                        }
                    }
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        Ok((merged, num_experts, clamp_count))
    }

    /// Evaluate deduplicated union cold experts across an `M in 1..=4` speculative verification
    /// batch, accumulating per-term `±2^19`-clamped `Q24.40` (`i64`) outputs into
    /// `out_q24_40_per_token[m][..hidden_dim]`.
    ///
    /// Returns `(weakest_simd_backend, unique_experts_swept, clamp_count)`:
    /// - Reads each unique `ColdExpertVqFfnHeader` slice from `EpochSlabStore` **ONCE** across
    ///   all active tokens `m` in its bitmask (`U <= 32`).
    /// - Reuses `4`-row-aligned (`row_start % 4 == 0`) multi-core row-striping when
    ///   `U <= 2 && num_workers >= 2`, and distributes unique experts across spinning workers when
    ///   `U >= 3`.
    /// - Guarantees `0 B` steady-state heap allocation and `0 LSB` bit-exact `i64` associativity
    ///   across `1` vs `8` workers and arbitrary expert orderings.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_layer_cold_experts_union_batch_q24_40_into(
        &self,
        layer_idx: usize,
        m_width: usize,
        per_token_cold: &[&[(u32, f32)]],
        per_token_act_i8: &[&[i8]],
        per_token_act_scale: &[f32],
        out_q24_40_per_token: &mut [&mut [i64]],
    ) -> Result<(Option<SimdLutBackend>, usize, usize), String> {
        if m_width == 0 || m_width > MAX_SPEC_BATCH_TOKENS_EXTENDED {
            return Err(format!(
                "invalid m_width={m_width} (expected 1..={MAX_SPEC_BATCH_TOKENS_EXTENDED})"
            ));
        }
        let mut dispatch = self
            .dispatch_state
            .lock()
            .map_err(|_| "cold worker pool dispatch lock poisoned".to_owned())?;
        let DispatchState {
            ref mut epoch,
            ref mut stripe_gate,
            ref mut stripe_up,
            ..
        } = *dispatch;
        if m_width <= MAX_SPEC_BATCH_TOKENS {
            return self.eval_layer_cold_experts_union_batch_q24_40_inner(
                epoch,
                stripe_gate,
                stripe_up,
                layer_idx,
                m_width,
                per_token_cold,
                per_token_act_i8,
                per_token_act_scale,
                None,
                out_q24_40_per_token,
            );
        }
        let mut merged_simd: Option<SimdLutBackend> = None;
        let mut total_unique = 0usize;
        let mut total_clamps = 0usize;
        let mut start = 0usize;
        while start < m_width {
            let tile = (m_width - start).min(MAX_SPEC_BATCH_TOKENS);
            let end = start + tile;
            let (simd, uniq, clamps) = self.eval_layer_cold_experts_union_batch_q24_40_inner(
                epoch,
                stripe_gate,
                stripe_up,
                layer_idx,
                tile,
                &per_token_cold[start..end],
                &per_token_act_i8[start..end],
                &per_token_act_scale[start..end],
                None,
                &mut out_q24_40_per_token[start..end],
            )?;
            if let Some(s) = simd {
                merged_simd = Some(match merged_simd {
                    Some(prev) => weakest_simd_backend(prev, s),
                    None => s,
                });
            }
            total_unique = total_unique.saturating_add(uniq);
            total_clamps = total_clamps.saturating_add(clamps);
            start = end;
        }
        Ok((merged_simd, total_unique, total_clamps))
    }

    /// Zero-allocation union-batch `Q24.40` cold expert evaluator accepting raw `f32` `post_norm`
    /// activations and quantizing per-256 [`Q8SuperBlock256`] super-blocks on CPU so `Q4FF`
    /// (`IQ4_XS` / `Q4_K`) cold misses match GPU `Q4_2D` cache hits with **`0 LSB` / `0 ULP` drift**
    /// across `0%..100%` GPU cache hit rates (`0 B` steady-state heap allocation).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_layer_cold_experts_union_batch_q24_40_f32_into(
        &self,
        layer_idx: usize,
        m_width: usize,
        per_token_cold: &[&[(u32, f32)]],
        per_token_post_norm_f32: &[&[f32]],
        out_q24_40_per_token: &mut [&mut [i64]],
    ) -> Result<(Option<SimdLutBackend>, usize, usize), String> {
        if m_width == 0 || m_width > MAX_SPEC_BATCH_TOKENS_EXTENDED {
            return Err(format!(
                "invalid m_width={m_width} (expected 1..={MAX_SPEC_BATCH_TOKENS_EXTENDED})"
            ));
        }
        if per_token_post_norm_f32.len() < m_width {
            return Err(format!(
                "per_token_post_norm_f32 length smaller than m_width={m_width}"
            ));
        }
        let hidden_dim = self.shared.hidden_dim;
        for m in 0..m_width {
            if per_token_post_norm_f32[m].len() < hidden_dim {
                return Err(format!(
                    "per_token_post_norm_f32[{m}] length too small ({} < {hidden_dim})",
                    per_token_post_norm_f32[m].len()
                ));
            }
        }
        let mut dispatch = self
            .dispatch_state
            .lock()
            .map_err(|_| "cold worker pool dispatch lock poisoned".to_owned())?;
        let DispatchState {
            ref mut epoch,
            ref mut stripe_gate,
            ref mut stripe_up,
            ref mut caller_act_i8,
            ref mut caller_act_scale,
            ref mut caller_act_q8,
        } = *dispatch;
        let use_q8 = hidden_dim % Q4_SUPERBLOCK_WEIGHTS == 0
            && self.shared.intermediate_dim % Q4_SUPERBLOCK_WEIGHTS == 0
            && !caller_act_q8[0].is_empty();
        let h_blocks = hidden_dim / Q4_SUPERBLOCK_WEIGHTS;

        let mut merged_simd: Option<SimdLutBackend> = None;
        let mut total_unique = 0usize;
        let mut total_clamps = 0usize;
        let mut start = 0usize;
        while start < m_width {
            let tile = (m_width - start).min(MAX_SPEC_BATCH_TOKENS);
            let end = start + tile;
            for local_m in 0..tile {
                let src = &per_token_post_norm_f32[start + local_m][..hidden_dim];
                caller_act_scale[local_m] =
                    quantize_row_symmetric_i8(src, &mut caller_act_i8[local_m][..hidden_dim]);
                if use_q8 {
                    quantize_f32_slice_to_q8_sb_into(src, &mut caller_act_q8[local_m][..h_blocks])?;
                }
            }
            let act_i8_refs: [&[i8]; MAX_SPEC_BATCH_TOKENS] =
                core::array::from_fn(|m| &caller_act_i8[m][..hidden_dim]);
            let act_q8_refs: [&[Q8SuperBlock256]; MAX_SPEC_BATCH_TOKENS] =
                core::array::from_fn(|m| caller_act_q8[m].as_slice());
            let (simd, uniq, clamps) = self.eval_layer_cold_experts_union_batch_q24_40_inner(
                epoch,
                stripe_gate,
                stripe_up,
                layer_idx,
                tile,
                &per_token_cold[start..end],
                &act_i8_refs[..tile],
                &caller_act_scale[..tile],
                if use_q8 { Some(&act_q8_refs[..tile]) } else { None },
                &mut out_q24_40_per_token[start..end],
            )?;
            if let Some(s) = simd {
                merged_simd = Some(match merged_simd {
                    Some(prev) => weakest_simd_backend(prev, s),
                    None => s,
                });
            }
            total_unique = total_unique.saturating_add(uniq);
            total_clamps = total_clamps.saturating_add(clamps);
            start = end;
        }
        Ok((merged_simd, total_unique, total_clamps))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_layer_cold_experts_union_batch_q24_40_inner(
        &self,
        epoch_ref: &mut u64,
        stripe_gate: &mut [[Vec<f32>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
        stripe_up: &mut [[Vec<f32>; MAX_SPEC_BATCH_TOKENS]; MAX_ROW_STRIPE_EXPERTS],
        layer_idx: usize,
        m_width: usize,
        per_token_cold: &[&[(u32, f32)]],
        per_token_act_i8: &[&[i8]],
        per_token_act_scale: &[f32],
        per_token_act_q8: Option<&[&[Q8SuperBlock256]]>,
        out_q24_40_per_token: &mut [&mut [i64]],
    ) -> Result<(Option<SimdLutBackend>, usize, usize), String> {
        if m_width == 0 || m_width > MAX_SPEC_BATCH_TOKENS {
            return Err(format!(
                "invalid m_width={m_width} (expected 1..={MAX_SPEC_BATCH_TOKENS})"
            ));
        }
        if per_token_cold.len() < m_width
            || per_token_act_i8.len() < m_width
            || per_token_act_scale.len() < m_width
            || out_q24_40_per_token.len() < m_width
        {
            return Err(format!(
                "union batch slice length smaller than m_width={m_width}"
            ));
        }

        let hidden_dim = self.shared.hidden_dim;
        for m in 0..m_width {
            if per_token_act_i8[m].len() != hidden_dim {
                return Err(format!(
                    "per_token_act_i8[{m}] length mismatch ({} != {hidden_dim})",
                    per_token_act_i8[m].len()
                ));
            }
            if out_q24_40_per_token[m].len() < hidden_dim {
                return Err(format!(
                    "out_q24_40_per_token[{m}] length too small ({} < {hidden_dim})",
                    out_q24_40_per_token[m].len()
                ));
            }
            out_q24_40_per_token[m][..hidden_dim].fill(0);
        }

        // Stack-allocated union deduplication (`U <= 32`, `0 B` heap alloc).
        let mut union_all = [UnionExpertSpec::default(); MAX_UNION_EXPERTS];
        let mut unique_count = 0usize;
        for (m, cold_list) in per_token_cold[..m_width].iter().enumerate() {
            let bit = 1u8 << m;
            for &(expert_id, weight) in *cold_list {
                let mut found_idx: Option<usize> = None;
                for (idx, spec) in union_all[..unique_count].iter().enumerate() {
                    if spec.expert_id == expert_id && (spec.token_mask & bit) == 0 {
                        found_idx = Some(idx);
                        break;
                    }
                }
                if let Some(idx) = found_idx {
                    union_all[idx].token_mask |= bit;
                    union_all[idx].weights[m] = weight;
                } else {
                    if unique_count >= MAX_UNION_EXPERTS {
                        return Err(format!(
                            "union cold batch exceeded MAX_UNION_EXPERTS ({MAX_UNION_EXPERTS})"
                        ));
                    }
                    let mut spec = UnionExpertSpec {
                        expert_id,
                        token_mask: bit,
                        weights: [0.0f32; MAX_SPEC_BATCH_TOKENS],
                    };
                    spec.weights[m] = weight;
                    union_all[unique_count] = spec;
                    unique_count += 1;
                }
            }
        }

        if unique_count == 0 {
            return Ok((None, 0, 0));
        }

        // LPT (longest-processing-time-first) ordering: dispatch heavier I8 (3.16 MiB) and
        // multi-token shared experts first to minimize multi-core makespan (`Q24.40` `i64`
        // addition is 100% associative!).
        if unique_count > 1 && m_width > 1 {
            let i8_store = self.shared.i8_hot_store.as_deref();
            let work_cost = |spec: &UnionExpertSpec| -> u32 {
                let is_i8 = i8_store.is_some_and(|s| s.has_expert(layer_idx, spec.expert_id));
                let size_w = if is_i8 { 4u32 } else { 3u32 };
                (spec.token_mask.count_ones() + 1) * size_w
            };
            union_all[..unique_count].sort_unstable_by(|a, b| work_cost(b).cmp(&work_cost(a)));
        }

        // Mode A: 4-row-aligned multi-core row-striping across all `num_workers` for `U <= 6`
        // (eliminating single-thread straggler tails when multi-token shared experts run at `M = 4`
        // while keeping all physical+SMT AVX-512 cores saturated).
        let mode_a_cap = MAX_ROW_STRIPE_EXPERTS;
        if self.num_workers >= 2
            && unique_count <= mode_a_cap
            && (unique_count <= 2 || unique_count < self.num_workers)
            && self.shared.intermediate_dim >= 16
            && hidden_dim >= 16
        {
            return self.eval_union_row_striped_pair_q24_40_into(
                epoch_ref,
                stripe_gate,
                stripe_up,
                layer_idx,
                m_width,
                &union_all[..unique_count],
                &per_token_act_i8[..m_width],
                &per_token_act_scale[..m_width],
                per_token_act_q8,
                &mut out_q24_40_per_token[..m_width],
            );
        }

        // Fast-path: 1-worker pool or tiny-dim single unique expert (0 Condvar wake overhead).
        if unique_count == 1 || self.num_workers <= 1 {
            let mut slot = self.shared.slots[0]
                .lock()
                .map_err(|_| "cold worker pool slot 0 lock poisoned".to_owned())?;
            let mut merged: Option<SimdLutBackend> = None;
            let mut clamp_count = 0usize;
            for &spec in &union_all[..unique_count] {
                let simd = eval_one_union_expert_in_slot(
                    &self.shared.slab_store,
                    self.shared.i8_hot_store.as_deref(),
                    &self.shared.dispatcher,
                    &self.shared.q4_dispatcher,
                    layer_idx,
                    m_width,
                    spec,
                    &per_token_act_i8[..m_width],
                    &per_token_act_scale[..m_width],
                    per_token_act_q8,
                    &mut slot,
                )?;
                merged = Some(match merged {
                    Some(prev) => weakest_simd_backend(prev, simd),
                    None => simd,
                });
                for m in 0..m_width {
                    if (spec.token_mask & (1u8 << m)) == 0 {
                        continue;
                    }
                    let weight = spec.weights[m];
                    for (dst, &src) in out_q24_40_per_token[m][..hidden_dim]
                        .iter_mut()
                        .zip(slot.out_f32[m][..hidden_dim].iter())
                    {
                        let (q, clamped) = f32_to_q24_40(weight * src);
                        *dst = dst.saturating_add(q);
                        clamp_count += usize::from(clamped);
                    }
                }
            }
            return Ok((merged, unique_count, clamp_count));
        }

        // Mode B: `U >= 3` (or tiny dims) -> distribute unique experts across spinning worker threads.
        let mut merged: Option<SimdLutBackend> = None;
        let mut clamp_count = 0usize;

        for chunk in union_all[..unique_count].chunks(MAX_COLD_POOL_BATCH) {
            if chunk.len() == 1 {
                let spec = chunk[0];
                let mut slot = self.shared.slots[0]
                    .lock()
                    .map_err(|_| "cold worker pool slot 0 lock poisoned".to_owned())?;
                let simd = eval_one_union_expert_in_slot(
                    &self.shared.slab_store,
                    self.shared.i8_hot_store.as_deref(),
                    &self.shared.dispatcher,
                    &self.shared.q4_dispatcher,
                    layer_idx,
                    m_width,
                    spec,
                    &per_token_act_i8[..m_width],
                    &per_token_act_scale[..m_width],
                    per_token_act_q8,
                    &mut slot,
                )?;
                merged = Some(match merged {
                    Some(prev) => weakest_simd_backend(prev, simd),
                    None => simd,
                });
                for m in 0..m_width {
                    if (spec.token_mask & (1u8 << m)) == 0 {
                        continue;
                    }
                    let weight = spec.weights[m];
                    for (dst, &src) in out_q24_40_per_token[m][..hidden_dim]
                        .iter_mut()
                        .zip(slot.out_f32[m][..hidden_dim].iter())
                    {
                        let (q, clamped) = f32_to_q24_40(weight * src);
                        *dst = dst.saturating_add(q);
                        clamp_count += usize::from(clamped);
                    }
                }
                continue;
            }

            let next_epoch = advance_epoch(epoch_ref);
            {
                let mut job = self
                    .shared
                    .job_buf
                    .write()
                    .map_err(|_| "cold worker pool job lock poisoned".to_owned())?;
                job.epoch = next_epoch;
                job.layer_idx = layer_idx;
                job.m_width = m_width;
                job.batch_len = chunk.len();
                job.mode = ColdJobMode::UnionWholeExperts;
                job.use_q8_sb = per_token_act_q8.is_some();
                job.union_specs[..chunk.len()].copy_from_slice(chunk);
                for m in 0..m_width {
                    job.batch_act_i8[m][..hidden_dim].copy_from_slice(per_token_act_i8[m]);
                    job.batch_act_scale[m] = per_token_act_scale[m];
                    if let Some(q8_slices) = per_token_act_q8 {
                        let nb = q8_slices[m].len();
                        job.batch_act_q8[m][..nb].copy_from_slice(q8_slices[m]);
                    }
                }
                self.shared
                    .remaining_slots
                    .store(chunk.len(), Ordering::Release);
                self.shared
                    .claim_cursor
                    .store(next_epoch << 16, Ordering::Release);
            }

            self.dispatch_and_wait_epoch(next_epoch)?;

            let mut first_err: Option<String> = None;
            for (slot_idx, &spec) in chunk.iter().enumerate() {
                let mut slot = self.shared.slots[slot_idx]
                    .lock()
                    .map_err(|_| "cold worker pool slot lock poisoned".to_owned())?;
                let slot_res = slot
                    .result
                    .take()
                    .ok_or_else(|| "cold worker pool union slot missing result".to_owned())?;
                match slot_res {
                    Ok(simd) => {
                        merged = Some(match merged {
                            Some(prev) => weakest_simd_backend(prev, simd),
                            None => simd,
                        });
                        if first_err.is_none() {
                            clamp_count += slot.clamp_count;
                            for m in 0..m_width {
                                if (spec.token_mask & (1u8 << m)) == 0 {
                                    continue;
                                }
                                for (dst, &q) in out_q24_40_per_token[m][..hidden_dim]
                                    .iter_mut()
                                    .zip(slot.out_q24[m][..hidden_dim].iter())
                                {
                                    *dst = dst.saturating_add(q);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }

        Ok((merged, unique_count, clamp_count))
    }
}

impl Drop for ColdExpertWorkerPool {
    fn drop(&mut self) {
        self.shared.atomic_shutdown.store(true, Ordering::SeqCst);
        {
            let mut wake = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            wake.shutdown = true;
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_contract::QUANT_FORMAT_VQ_1_65B;

    use crate::checkpoint_stream::pack_cold_expert_vq_ffn;
    use crate::slab_store::{
        serialize_single_layer_dhslab02, ColdExpertBuildEntry, LoadedSuperSlabGeneration,
        SlabStoreError,
    };

    const TEST_HIDDEN: usize = 256;
    const TEST_INTERMEDIATE: usize = 256;

    fn assert_send_sync<T: Send + Sync>() {}

    fn synth_weight_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let norm = ((s & 0xFFFF) as f32 / 32768.0) - 1.0;
            out.push(norm * 0.25);
        }
        out
    }

    fn build_vqff_slab_arena(num_experts: u32, seed_base: u64) -> Vec<u8> {
        let mut payloads: Vec<(u32, Vec<u8>, u32)> = Vec::with_capacity(num_experts as usize);
        for eid in 0..num_experts {
            let base = seed_base.wrapping_add(u64::from(eid).wrapping_mul(1_000_003));
            let gate = synth_weight_vec(TEST_INTERMEDIATE * TEST_HIDDEN, base + 1);
            let up = synth_weight_vec(TEST_INTERMEDIATE * TEST_HIDDEN, base + 2);
            let down = synth_weight_vec(TEST_HIDDEN * TEST_INTERMEDIATE, base + 3);
            let (bytes, crc) = pack_cold_expert_vq_ffn(
                TEST_HIDDEN as u32,
                TEST_INTERMEDIATE as u32,
                &gate,
                &up,
                &down,
                2,
            )
            .expect("pack cold VQFF");
            payloads.push((eid, bytes, crc));
        }

        let entries: Vec<ColdExpertBuildEntry<'_>> = payloads
            .iter()
            .map(|(eid, bytes, crc)| ColdExpertBuildEntry {
                expert_id: *eid,
                rows: TEST_INTERMEDIATE as u32,
                cols: TEST_HIDDEN as u32,
                quant_format: QUANT_FORMAT_VQ_1_65B,
                flags: 0,
                codebook_crc32c: *crc,
                payload: bytes.as_slice(),
            })
            .collect();

        let arena = serialize_single_layer_dhslab02(&entries, num_experts, 256, 0.97)
            .expect("serialize DHSLAB02");
        arena.as_slice().to_vec()
    }

    fn eval_sequential_reference(
        slab_store: &EpochSlabStore,
        layer_idx: usize,
        selected_cold: &[(u32, f32)],
        act_i8: &[i8],
        act_scale: f32,
        out_accum: &mut [f32],
    ) -> Option<SimdLutBackend> {
        out_accum[..TEST_HIDDEN].fill(0.0);
        if selected_cold.is_empty() {
            return None;
        }
        let dispatcher = Vq165LutDispatcher::new();
        let mut scratch_gate = vec![0.0f32; TEST_INTERMEDIATE];
        let mut scratch_up = vec![0.0f32; TEST_INTERMEDIATE];
        let mut scratch_act_i8 = vec![0i8; TEST_INTERMEDIATE];
        let mut expert_out = vec![0.0f32; TEST_HIDDEN];

        let reader = slab_store.acquire_reader().expect("reader");
        let slab_gen = reader.generation().expect("generation");
        let mut merged: Option<SimdLutBackend> = None;

        for &(eid, weight) in selected_cold {
            let (_sub, cold_slice) = slab_gen
                .layer_expert_slice(layer_idx, eid)
                .expect("expert slice");
            let simd = eval_cold_expert_vq_ffn_slice(
                cold_slice,
                &dispatcher,
                act_i8,
                act_scale,
                &mut scratch_gate,
                &mut scratch_up,
                &mut scratch_act_i8,
                &mut expert_out,
            )
            .expect("sequential eval");
            merged = Some(match merged {
                Some(prev) => weakest_simd_backend(prev, simd),
                None => simd,
            });
            for i in 0..TEST_HIDDEN {
                out_accum[i] += weight * expert_out[i];
            }
        }
        merged
    }

    #[test]
    fn test_cold_pool_send_sync_and_validation() {
        assert_send_sync::<ColdExpertWorkerPool>();

        let bytes = build_vqff_slab_arena(2, 0x101);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));

        assert!(ColdExpertWorkerPool::new(Arc::clone(&store), 0, TEST_INTERMEDIATE, 2).is_err());
        assert!(ColdExpertWorkerPool::new(Arc::clone(&store), TEST_HIDDEN, 0, 2).is_err());

        let expected_default = thread::available_parallelism()
            .map(|n| default_cold_pool_workers_for_logical_cpus(n.get()))
            .unwrap_or(1);
        let pool_default =
            ColdExpertWorkerPool::new(Arc::clone(&store), TEST_HIDDEN, TEST_INTERMEDIATE, 0)
                .expect("default workers");
        assert_eq!(pool_default.num_workers(), expected_default);

        let pool_clamped = ColdExpertWorkerPool::new(
            Arc::clone(&store),
            TEST_HIDDEN,
            TEST_INTERMEDIATE,
            MAX_COLD_POOL_BATCH + 32,
        )
        .expect("clamped workers");
        assert_eq!(pool_clamped.num_workers(), MAX_COLD_POOL_BATCH);

        let act_short = vec![1i8; TEST_HIDDEN - 1];
        let mut out = vec![0.0f32; TEST_HIDDEN];
        assert!(pool_default
            .eval_layer_cold_experts_into(0, &[(0, 1.0)], &act_short, 0.1, &mut out)
            .is_err());

        let act_ok = vec![1i8; TEST_HIDDEN];
        let mut out_short = vec![0.0f32; TEST_HIDDEN - 1];
        assert!(pool_default
            .eval_layer_cold_experts_into(0, &[(0, 1.0)], &act_ok, 0.1, &mut out_short)
            .is_err());
    }

    #[test]
    fn test_cold_pool_bit_exact_parity_across_batches_and_workers() {
        const TOTAL_EXPERTS: u32 = 20;
        let bytes = build_vqff_slab_arena(TOTAL_EXPERTS, 0xA5A5_1234);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));

        let x_f32: Vec<f32> = (0..TEST_HIDDEN)
            .map(|i| ((i as f32) * 0.137).sin() * 1.75)
            .collect();
        let mut act_i8 = vec![0i8; TEST_HIDDEN];
        let act_scale = quantize_row_symmetric_i8(&x_f32, &mut act_i8);

        let batch_sizes = [0usize, 1, 4, 8, 19];

        for &workers in &[1usize, 4, 8] {
            let pool = ColdExpertWorkerPool::new(
                Arc::clone(&store),
                TEST_HIDDEN,
                TEST_INTERMEDIATE,
                workers,
            )
            .expect("create cold pool");
            assert_eq!(pool.num_workers(), workers);

            for &batch_len in &batch_sizes {
                let selected: Vec<(u32, f32)> = (0..batch_len)
                    .map(|idx| {
                        let eid = ((idx * 3 + 1) % (TOTAL_EXPERTS as usize)) as u32;
                        let weight = 0.05 + 0.03125 * ((idx + 1) as f32);
                        (eid, weight)
                    })
                    .collect();

                let mut ref_out = vec![99.0f32; TEST_HIDDEN];
                let ref_backend = eval_sequential_reference(
                    &store,
                    0,
                    &selected,
                    &act_i8,
                    act_scale,
                    &mut ref_out,
                );

                let mut pool_out = vec![-77.0f32; TEST_HIDDEN + 4];
                pool_out[TEST_HIDDEN..].fill(123.5);
                let pool_backend = pool
                    .eval_layer_cold_experts_into(0, &selected, &act_i8, act_scale, &mut pool_out)
                    .expect("pool eval");

                assert_eq!(pool_backend, ref_backend);
                assert_eq!(&pool_out[TEST_HIDDEN..], &[123.5; 4]);

                let mut max_abs_diff = 0.0f32;
                for i in 0..TEST_HIDDEN {
                    let diff = (pool_out[i] - ref_out[i]).abs();
                    if diff > max_abs_diff {
                        max_abs_diff = diff;
                    }
                    assert_eq!(
                        pool_out[i].to_bits(),
                        ref_out[i].to_bits(),
                        "bit mismatch at workers={workers} batch_len={batch_len} idx={i}: pool={} ref={}",
                        pool_out[i],
                        ref_out[i]
                    );
                }
                assert_eq!(max_abs_diff, 0.0);

                if batch_len > 0 {
                    assert!(
                        pool_out[..TEST_HIDDEN].iter().any(|&v| v != 0.0),
                        "non-empty batch should produce non-zero output"
                    );
                }
            }
        }
    }

    #[test]
    fn test_cold_pool_concurrent_hot_swap_and_clean_drop() {
        const TOTAL_EXPERTS: u32 = 8;
        let bytes_a = Arc::new(build_vqff_slab_arena(TOTAL_EXPERTS, 0x1111_2222));
        let bytes_b = Arc::new(build_vqff_slab_arena(TOTAL_EXPERTS, 0x9999_8888));

        let gen_a = LoadedSuperSlabGeneration::from_bytes(&bytes_a).expect("load gen A");
        let store = Arc::new(EpochSlabStore::new(gen_a, 32));

        let pool = ColdExpertWorkerPool::new(
            Arc::clone(&store),
            TEST_HIDDEN,
            TEST_INTERMEDIATE,
            8,
        )
        .expect("create 8-worker pool");

        let x_f32: Vec<f32> = (0..TEST_HIDDEN)
            .map(|i| ((i as f32) * 0.21).cos() * 1.25)
            .collect();
        let mut act_i8 = vec![0i8; TEST_HIDDEN];
        let act_scale = quantize_row_symmetric_i8(&x_f32, &mut act_i8);

        let selected: Vec<(u32, f32)> = (0..TOTAL_EXPERTS)
            .map(|eid| (eid, 0.125 + 0.02 * (eid as f32)))
            .collect();

        let stop = Arc::new(AtomicBool::new(false));
        let swaps_done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let swap_store = Arc::clone(&store);
        let swap_stop = Arc::clone(&stop);
        let swap_counter = Arc::clone(&swaps_done);
        let swap_a = Arc::clone(&bytes_a);
        let swap_b = Arc::clone(&bytes_b);

        let swapper = thread::spawn(move || {
            let mut swaps_ok = 0usize;
            let mut use_b = true;
            while !swap_stop.load(Ordering::Acquire) {
                let target = if use_b {
                    swap_b.as_slice()
                } else {
                    swap_a.as_slice()
                };
                match swap_store.hot_swap(target) {
                    Ok(_) => {
                        swaps_ok += 1;
                        swap_counter.fetch_add(1, Ordering::Release);
                        use_b = !use_b;
                    }
                    Err(SlabStoreError::HotSwapReadersBusy { .. }) => {
                        let _ = swap_store.try_reclaim_standby();
                        thread::yield_now();
                    }
                    Err(other) => panic!("unexpected hot_swap error: {other}"),
                }
            }
            swaps_ok
        });

        let mut out_accum = vec![0.0f32; TEST_HIDDEN];
        for iter in 0..2000 {
            let backend = pool
                .eval_layer_cold_experts_into(0, &selected, &act_i8, act_scale, &mut out_accum)
                .expect("concurrent eval during hot_swap");
            assert!(backend.is_some());
            assert!(out_accum.iter().all(|v| v.is_finite()));
            assert!(out_accum.iter().any(|&v| v != 0.0));
            if iter >= 80 && swaps_done.load(Ordering::Acquire) > 0 {
                break;
            }
            if iter >= 80 {
                thread::yield_now();
            }
        }

        stop.store(true, Ordering::Release);
        let swaps_completed = swapper.join().expect("swapper thread join");
        assert!(swaps_completed > 0, "expected at least one hot_swap during pool eval");

        assert_eq!(store.active_readers_for_slot(0), 0);
        assert_eq!(store.active_readers_for_slot(1), 0);

        // Explicit drop verifies clean shutdown and thread join with zero deadlock.
        drop(pool);
    }

    #[test]
    fn test_cold_pool_active_turn_spin_guard_200_dispatches_and_idle_return() {
        const TOTAL_EXPERTS: u32 = 8;
        let bytes = build_vqff_slab_arena(TOTAL_EXPERTS, 0x55AA_7711);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));

        let pool = ColdExpertWorkerPool::new(
            Arc::clone(&store),
            TEST_HIDDEN,
            TEST_INTERMEDIATE,
            4,
        )
        .expect("create 4-worker pool");
        let expected_bg = pool.num_workers() - 1;
        assert_eq!(expected_bg, 3);

        let x_f32: Vec<f32> = (0..TEST_HIDDEN)
            .map(|i| ((i as f32) * 0.173).sin() * 1.4)
            .collect();
        let mut act_i8 = vec![0i8; TEST_HIDDEN];
        let act_scale = quantize_row_symmetric_i8(&x_f32, &mut act_i8);

        let selected: Vec<(u32, f32)> = (0..TOTAL_EXPERTS)
            .map(|eid| (eid, 0.08 + 0.015 * (eid as f32)))
            .collect();

        let mut ref_out = vec![0.0f32; TEST_HIDDEN];
        let ref_backend =
            eval_sequential_reference(&store, 0, &selected, &act_i8, act_scale, &mut ref_out);

        let mut pool_out = vec![0.0f32; TEST_HIDDEN];
        {
            let spin_outer = pool.enter_active_turn();
            assert_eq!(pool.shared.active_turns.load(Ordering::Acquire), 1);

            {
                let spin_inner = pool.enter_active_turn();
                assert_eq!(pool.shared.active_turns.load(Ordering::Acquire), 2);

                for step in 0..100usize {
                    let backend = pool
                        .eval_layer_cold_experts_into(
                            0,
                            &selected,
                            &act_i8,
                            act_scale,
                            &mut pool_out,
                        )
                        .expect("nested active-turn eval");
                    assert_eq!(backend, ref_backend);
                    for i in 0..TEST_HIDDEN {
                        assert_eq!(
                            pool_out[i].to_bits(),
                            ref_out[i].to_bits(),
                            "bit mismatch at nested spin step={step} idx={i}"
                        );
                    }
                }
                drop(spin_inner);
            }

            assert_eq!(pool.shared.active_turns.load(Ordering::Acquire), 1);
            for step in 100..200usize {
                let backend = pool
                    .eval_layer_cold_experts_into(0, &selected, &act_i8, act_scale, &mut pool_out)
                    .expect("outer active-turn eval");
                assert_eq!(backend, ref_backend);
                for i in 0..TEST_HIDDEN {
                    assert_eq!(
                        pool_out[i].to_bits(),
                        ref_out[i].to_bits(),
                        "bit mismatch at outer spin step={step} idx={i}"
                    );
                }
            }
            drop(spin_outer);
        }

        assert_eq!(pool.shared.active_turns.load(Ordering::Acquire), 0);

        // Verify all background workers cleanly return to idle Condvar sleep after guard drop.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while pool.shared.sleeping_workers.load(Ordering::SeqCst) < expected_bg {
            assert!(
                std::time::Instant::now() < deadline,
                "workers did not return to idle sleep after ColdTurnSpinGuard drop (sleeping={}, expected={expected_bg})",
                pool.shared.sleeping_workers.load(Ordering::SeqCst)
            );
            thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(pool.shared.sleeping_workers.load(Ordering::SeqCst), expected_bg);

        // Dispatch once more from idle sleep and verify clean drop.
        let backend_after_idle = pool
            .eval_layer_cold_experts_into(0, &selected, &act_i8, act_scale, &mut pool_out)
            .expect("eval after idle return");
        assert_eq!(backend_after_idle, ref_backend);
        for i in 0..TEST_HIDDEN {
            assert_eq!(pool_out[i].to_bits(), ref_out[i].to_bits());
        }
        drop(pool);
    }

    #[test]
    fn test_cold_pool_parallel_error_propagation_no_deadlock() {
        const TOTAL_EXPERTS: u32 = 4;
        let bytes = build_vqff_slab_arena(TOTAL_EXPERTS, 0xDEAD_BEEF);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));

        let pool = ColdExpertWorkerPool::new(
            Arc::clone(&store),
            TEST_HIDDEN,
            TEST_INTERMEDIATE,
            4,
        )
        .expect("create 4-worker pool");

        let act_i8 = vec![12i8; TEST_HIDDEN];
        let mut out = vec![0.0f32; TEST_HIDDEN];

        let _spin = pool.enter_active_turn();
        // Mix valid expert IDs with a missing expert ID (999) across a multi-expert parallel batch.
        let bad_batch = [(0u32, 0.25f32), (1, 0.25), (999, 0.25), (2, 0.25)];
        let err = pool
            .eval_layer_cold_experts_into(0, &bad_batch, &act_i8, 0.05, &mut out)
            .expect_err("missing expert ID must propagate Err without deadlock");
        assert!(
            err.contains("expert_id=999"),
            "unexpected error message: {err}"
        );
        assert_eq!(pool.shared.remaining_slots.load(Ordering::SeqCst), 0);
        assert!(!pool.shared.caller_parked.load(Ordering::SeqCst));

        // Subsequent valid batch must succeed cleanly on the same pool.
        let good_batch = [(0u32, 0.25f32), (1, 0.25), (2, 0.25), (3, 0.25)];
        let backend = pool
            .eval_layer_cold_experts_into(0, &good_batch, &act_i8, 0.05, &mut out)
            .expect("subsequent valid batch after error");
        assert!(backend.is_some());
        assert!(out.iter().any(|&v| v != 0.0));
    }

    fn build_vqff_slab_arena_dims(
        num_experts: u32,
        hidden_dim: usize,
        intermediate_dim: usize,
        seed_base: u64,
    ) -> Vec<u8> {
        let mut payloads: Vec<(u32, Vec<u8>, u32)> = Vec::with_capacity(num_experts as usize);
        for eid in 0..num_experts {
            let base = seed_base.wrapping_add(u64::from(eid).wrapping_mul(1_000_003));
            let gate = synth_weight_vec(intermediate_dim * hidden_dim, base + 1);
            let up = synth_weight_vec(intermediate_dim * hidden_dim, base + 2);
            let down = synth_weight_vec(hidden_dim * intermediate_dim, base + 3);
            let (bytes, crc) = pack_cold_expert_vq_ffn(
                hidden_dim as u32,
                intermediate_dim as u32,
                &gate,
                &up,
                &down,
                2,
            )
            .expect("pack cold VQFF");
            payloads.push((eid, bytes, crc));
        }

        let entries: Vec<ColdExpertBuildEntry<'_>> = payloads
            .iter()
            .map(|(eid, bytes, crc)| ColdExpertBuildEntry {
                expert_id: *eid,
                rows: intermediate_dim as u32,
                cols: hidden_dim as u32,
                quant_format: QUANT_FORMAT_VQ_1_65B,
                flags: 0,
                codebook_crc32c: *crc,
                payload: bytes.as_slice(),
            })
            .collect();

        let arena = serialize_single_layer_dhslab02(&entries, num_experts, 256, 0.97)
            .expect("serialize DHSLAB02");
        arena.as_slice().to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_sequential_reference_dims(
        slab_store: &EpochSlabStore,
        layer_idx: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        selected_cold: &[(u32, f32)],
        act_i8: &[i8],
        act_scale: f32,
        out_accum: &mut [f32],
    ) -> Option<SimdLutBackend> {
        out_accum[..hidden_dim].fill(0.0);
        if selected_cold.is_empty() {
            return None;
        }
        let dispatcher = Vq165LutDispatcher::new();
        let mut scratch_gate = vec![0.0f32; intermediate_dim];
        let mut scratch_up = vec![0.0f32; intermediate_dim];
        let mut scratch_act_i8 = vec![0i8; intermediate_dim];
        let mut expert_out = vec![0.0f32; hidden_dim];

        let reader = slab_store.acquire_reader().expect("reader");
        let slab_gen = reader.generation().expect("generation");
        let mut merged: Option<SimdLutBackend> = None;

        for &(eid, weight) in selected_cold {
            let (_sub, cold_slice) = slab_gen
                .layer_expert_slice(layer_idx, eid)
                .expect("expert slice");
            let simd = eval_cold_expert_vq_ffn_slice(
                cold_slice,
                &dispatcher,
                act_i8,
                act_scale,
                &mut scratch_gate,
                &mut scratch_up,
                &mut scratch_act_i8,
                &mut expert_out,
            )
            .expect("sequential eval");
            merged = Some(match merged {
                Some(prev) => weakest_simd_backend(prev, simd),
                None => simd,
            });
            for i in 0..hidden_dim {
                out_accum[i] += weight * expert_out[i];
            }
        }
        merged
    }

    #[test]
    fn test_cold_pool_row_stripe_bit_exact_parity_256_and_512() {
        const TOTAL_EXPERTS: u32 = 4;

        for &(hidden_dim, intermediate_dim) in
            &[(256usize, 256usize), (512usize, 512usize), (512usize, 256usize)]
        {
            let seed = 0xC01D_0000u64 ^ ((hidden_dim as u64) << 16) ^ (intermediate_dim as u64);
            let bytes =
                build_vqff_slab_arena_dims(TOTAL_EXPERTS, hidden_dim, intermediate_dim, seed);
            let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load DHSLAB02");
            let store = Arc::new(EpochSlabStore::new(gen, 32));

            let x_f32: Vec<f32> = (0..hidden_dim)
                .map(|i| ((i as f32) * 0.193).sin() * 1.65)
                .collect();
            let mut act_i8 = vec![0i8; hidden_dim];
            let act_scale = quantize_row_symmetric_i8(&x_f32, &mut act_i8);

            let batches: [&[(u32, f32)]; 2] = [&[(1, 0.625)], &[(3, 0.375), (0, 0.4375)]];

            for &workers in &[4usize, 8usize] {
                let pool = ColdExpertWorkerPool::new(
                    Arc::clone(&store),
                    hidden_dim,
                    intermediate_dim,
                    workers,
                )
                .expect("create row-stripe pool");
                assert_eq!(pool.num_workers(), workers);

                let _spin = pool.enter_active_turn();

                for selected in batches {
                    let mut ref_out = vec![0.0f32; hidden_dim];
                    let ref_backend = eval_sequential_reference_dims(
                        &store,
                        0,
                        hidden_dim,
                        intermediate_dim,
                        selected,
                        &act_i8,
                        act_scale,
                        &mut ref_out,
                    );

                    let mut pool_out = vec![-33.0f32; hidden_dim + 4];
                    pool_out[hidden_dim..].fill(77.5);
                    let pool_backend = pool
                        .eval_layer_cold_experts_into(0, selected, &act_i8, act_scale, &mut pool_out)
                        .expect("row-stripe pool eval");

                    assert_eq!(
                        pool_backend, ref_backend,
                        "SIMD backend downgraded for dims=({hidden_dim},{intermediate_dim}) workers={workers} len={}",
                        selected.len()
                    );
                    assert_eq!(&pool_out[hidden_dim..], &[77.5; 4]);
                    assert!(pool_out[..hidden_dim].iter().any(|&v| v != 0.0));

                    for i in 0..hidden_dim {
                        assert_eq!(
                            pool_out[i].to_bits(),
                            ref_out[i].to_bits(),
                            "row-stripe bit mismatch dims=({hidden_dim},{intermediate_dim}) workers={workers} len={} idx={i}: pool={} ref={}",
                            selected.len(),
                            pool_out[i],
                            ref_out[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_cold_pool_row_stripe_error_propagation_no_deadlock() {
        const TOTAL_EXPERTS: u32 = 4;
        let bytes = build_vqff_slab_arena(TOTAL_EXPERTS, 0xCAFE_1234);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));

        let pool = ColdExpertWorkerPool::new(
            Arc::clone(&store),
            TEST_HIDDEN,
            TEST_INTERMEDIATE,
            8,
        )
        .expect("create 8-worker pool");

        let act_i8 = vec![15i8; TEST_HIDDEN];
        let mut out = vec![0.0f32; TEST_HIDDEN];

        let _spin = pool.enter_active_turn();

        let err1 = pool
            .eval_layer_cold_experts_into(0, &[(999, 1.0)], &act_i8, 0.05, &mut out)
            .expect_err("1-expert missing ID must return Err without deadlock");
        assert!(err1.contains("expert_id=999"), "unexpected error: {err1}");
        assert_eq!(pool.shared.remaining_slots.load(Ordering::SeqCst), 0);

        let err2 = pool
            .eval_layer_cold_experts_into(0, &[(0, 0.5), (999, 0.5)], &act_i8, 0.05, &mut out)
            .expect_err("2-expert missing ID must return Err without deadlock");
        assert!(err2.contains("expert_id=999"), "unexpected error: {err2}");
        assert_eq!(pool.shared.remaining_slots.load(Ordering::SeqCst), 0);

        let backend = pool
            .eval_layer_cold_experts_into(0, &[(1, 0.4), (2, 0.6)], &act_i8, 0.05, &mut out)
            .expect("valid 2-expert row-stripe after error");
        assert!(backend.is_some());
        assert!(out.iter().any(|&v| v != 0.0));
    }

    fn eval_sequential_union_q24_40_reference(
        slab_store: &EpochSlabStore,
        layer_idx: usize,
        m_width: usize,
        per_token_cold: &[&[(u32, f32)]],
        per_token_act_i8: &[&[i8]],
        per_token_act_scale: &[f32],
    ) -> (Option<SimdLutBackend>, Vec<Vec<i64>>, usize) {
        let dispatcher = Vq165LutDispatcher::new();
        let mut scratch_gate = vec![0.0f32; TEST_INTERMEDIATE];
        let mut scratch_up = vec![0.0f32; TEST_INTERMEDIATE];
        let mut scratch_act_i8 = vec![0i8; TEST_INTERMEDIATE];
        let mut expert_out = vec![0.0f32; TEST_HIDDEN];

        let reader = slab_store.acquire_reader().expect("reader");
        let slab_gen = reader.generation().expect("generation");
        let mut merged: Option<SimdLutBackend> = None;
        let mut out_q = vec![vec![0i64; TEST_HIDDEN]; m_width];
        let mut clamp_count = 0usize;

        for m in 0..m_width {
            for &(eid, weight) in per_token_cold[m] {
                let (_sub, cold_slice) = slab_gen
                    .layer_expert_slice(layer_idx, eid)
                    .expect("expert slice");
                let simd = eval_cold_expert_vq_ffn_slice(
                    cold_slice,
                    &dispatcher,
                    per_token_act_i8[m],
                    per_token_act_scale[m],
                    &mut scratch_gate,
                    &mut scratch_up,
                    &mut scratch_act_i8,
                    &mut expert_out,
                )
                .expect("sequential eval");
                merged = Some(match merged {
                    Some(prev) => weakest_simd_backend(prev, simd),
                    None => simd,
                });
                for h in 0..TEST_HIDDEN {
                    let (q, clamped) = f32_to_q24_40(weight * expert_out[h]);
                    out_q[m][h] = out_q[m][h].saturating_add(q);
                    clamp_count += usize::from(clamped);
                }
            }
        }
        (merged, out_q, clamp_count)
    }

    #[test]
    fn test_union_batch_q24_40_0_lsb_parity_across_workers_and_orders() {
        const TOTAL_EXPERTS: u32 = 20;
        let bytes = build_vqff_slab_arena(TOTAL_EXPERTS, 0x7711_8822);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));

        let mut acts_i8: Vec<Vec<i8>> = Vec::with_capacity(MAX_SPEC_BATCH_TOKENS);
        let mut act_scales: Vec<f32> = Vec::with_capacity(MAX_SPEC_BATCH_TOKENS);
        for m in 0..MAX_SPEC_BATCH_TOKENS {
            let x_f32: Vec<f32> = (0..TEST_HIDDEN)
                .map(|i| (((i + m * 17) as f32) * 0.141).sin() * (1.2 + 0.25 * (m as f32)))
                .collect();
            let mut q = vec![0i8; TEST_HIDDEN];
            let s = quantize_row_symmetric_i8(&x_f32, &mut q);
            acts_i8.push(q);
            act_scales.push(s);
        }
        let act_refs: [&[i8]; MAX_SPEC_BATCH_TOKENS] = [
            &acts_i8[0],
            &acts_i8[1],
            &acts_i8[2],
            &acts_i8[3],
        ];

        // Case 1: M=1, U=1 (row-striped on >=2 workers)
        let c1_t0: [(u32, f32); 1] = [(3, 0.75)];
        // Case 2: M=2, U=2 overlapping experts (row-striped across both active tokens)
        let c2_t0: [(u32, f32); 2] = [(2, 0.45), (5, 0.55)];
        let c2_t1: [(u32, f32); 2] = [(5, 0.30), (2, 0.70)];
        // Case 3: M=4, U=6 overlapping union experts (whole-expert parallel sweep)
        let c3_t0: [(u32, f32); 3] = [(0, 0.30), (2, 0.40), (4, 0.30)];
        let c3_t1: [(u32, f32); 3] = [(4, 0.25), (1, 0.50), (2, 0.25)];
        let c3_t2: [(u32, f32); 3] = [(3, 0.35), (0, 0.45), (5, 0.20)];
        let c3_t3: [(u32, f32); 3] = [(5, 0.40), (1, 0.35), (3, 0.25)];
        // Case 3 reversed order per token (must be 0 LSB bit-exact!)
        let c3r_t0: [(u32, f32); 3] = [(4, 0.30), (2, 0.40), (0, 0.30)];
        let c3r_t1: [(u32, f32); 3] = [(2, 0.25), (1, 0.50), (4, 0.25)];
        let c3r_t2: [(u32, f32); 3] = [(5, 0.20), (0, 0.45), (3, 0.35)];
        let c3r_t3: [(u32, f32); 3] = [(3, 0.25), (1, 0.35), (5, 0.40)];
        // Case 4: M=4, U=18 (> MAX_COLD_POOL_BATCH=16, exercises multi-chunk union dispatch)
        let c4_t0: [(u32, f32); 5] = [(0, 0.2), (1, 0.2), (2, 0.2), (3, 0.2), (4, 0.2)];
        let c4_t1: [(u32, f32); 5] = [(4, 0.2), (5, 0.2), (6, 0.2), (7, 0.2), (8, 0.2)];
        let c4_t2: [(u32, f32); 5] = [(8, 0.2), (9, 0.2), (10, 0.2), (11, 0.2), (12, 0.2)];
        let c4_t3: [(u32, f32); 6] = [(12, 0.15), (13, 0.17), (14, 0.17), (15, 0.17), (16, 0.17), (17, 0.17)];

        let cases: [(&str, usize, usize, Vec<&[(u32, f32)]>); 5] = [
            ("m1_u1", 1, 1, vec![&c1_t0]),
            ("m2_u2", 2, 2, vec![&c2_t0, &c2_t1]),
            ("m4_u6", 4, 6, vec![&c3_t0, &c3_t1, &c3_t2, &c3_t3]),
            ("m4_u6_rev", 4, 6, vec![&c3r_t0, &c3r_t1, &c3r_t2, &c3r_t3]),
            ("m4_u18", 4, 18, vec![&c4_t0, &c4_t1, &c4_t2, &c4_t3]),
        ];

        let mut c3_ref_i64: Option<Vec<Vec<i64>>> = None;

        for (name, m_width, expected_u, per_tok) in &cases {
            let (ref_backend, ref_q, ref_clamps) = eval_sequential_union_q24_40_reference(
                &store,
                0,
                *m_width,
                per_tok,
                &act_refs[..*m_width],
                &act_scales[..*m_width],
            );

            if *name == "m4_u6" {
                c3_ref_i64 = Some(ref_q.clone());
            } else if *name == "m4_u6_rev" {
                assert_eq!(
                    Some(&ref_q),
                    c3_ref_i64.as_ref(),
                    "reversed expert order must yield 0 LSB exact Q24.40 parity"
                );
            }

            for &workers in &[1usize, 4, 8] {
                let pool = ColdExpertWorkerPool::new(
                    Arc::clone(&store),
                    TEST_HIDDEN,
                    TEST_INTERMEDIATE,
                    workers,
                )
                .expect("create pool");
                let _spin = pool.enter_active_turn();

                let mut out_vecs: Vec<Vec<i64>> = (0..*m_width)
                    .map(|_| vec![-999_999i64; TEST_HIDDEN])
                    .collect();
                let mut out_slices: Vec<&mut [i64]> =
                    out_vecs.iter_mut().map(Vec::as_mut_slice).collect();

                let (backend, u_swept, clamps) = pool
                    .eval_layer_cold_experts_union_batch_q24_40_into(
                        0,
                        *m_width,
                        per_tok,
                        &act_refs[..*m_width],
                        &act_scales[..*m_width],
                        &mut out_slices,
                    )
                    .expect("union batch eval");

                assert_eq!(backend, ref_backend, "{name} workers={workers} backend mismatch");
                assert_eq!(u_swept, *expected_u, "{name} workers={workers} unique count mismatch");
                assert_eq!(clamps, ref_clamps, "{name} workers={workers} clamp count mismatch");
                for m in 0..*m_width {
                    assert_eq!(
                        out_vecs[m], ref_q[m],
                        "{name} workers={workers} token={m} Q24.40 0 LSB mismatch"
                    );
                    assert!(
                        out_vecs[m].iter().any(|&v| v != 0),
                        "{name} workers={workers} token={m} output unexpectedly all zero"
                    );
                }
            }
        }
    }

    #[test]
    fn test_union_batch_q24_40_empty_clamp_and_error_handling() {
        const TOTAL_EXPERTS: u32 = 4;
        let bytes = build_vqff_slab_arena(TOTAL_EXPERTS, 0xFACE_0101);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));
        let pool = ColdExpertWorkerPool::new(
            Arc::clone(&store),
            TEST_HIDDEN,
            TEST_INTERMEDIATE,
            4,
        )
        .expect("create 4-worker pool");

        let act = vec![24i8; TEST_HIDDEN];
        let act_refs: [&[i8]; 2] = [&act, &act];
        let scales = [0.25f32, 0.25f32];

        // Invalid m_width rejected
        let mut o0 = vec![0i64; TEST_HIDDEN];
        let mut o1 = vec![0i64; TEST_HIDDEN];
        assert!(pool
            .eval_layer_cold_experts_union_batch_q24_40_into(
                0,
                0,
                &[],
                &[],
                &[],
                &mut [],
            )
            .is_err());

        // Empty routing returns (None, 0, 0) and zeroes outputs
        o0.fill(42);
        o1.fill(-42);
        let empty: [&[(u32, f32)]; 2] = [&[], &[]];
        let (b, u, c) = pool
            .eval_layer_cold_experts_union_batch_q24_40_into(
                0,
                2,
                &empty,
                &act_refs,
                &scales,
                &mut [&mut o0, &mut o1],
            )
            .expect("empty union batch");
        assert_eq!((b, u, c), (None, 0, 0));
        assert!(o0.iter().all(|&v| v == 0) && o1.iter().all(|&v| v == 0));

        // Extreme weight triggers Q24.40 +-2^19 clamp telemetry without overflow
        let huge_t0: [(u32, f32); 1] = [(0, 1.0e12)];
        let huge_t1: [(u32, f32); 1] = [(0, -1.0e12)];
        let (_b, u_huge, c_huge) = pool
            .eval_layer_cold_experts_union_batch_q24_40_into(
                0,
                2,
                &[&huge_t0, &huge_t1],
                &act_refs,
                &scales,
                &mut [&mut o0, &mut o1],
            )
            .expect("extreme clamp batch");
        assert_eq!(u_huge, 1);
        assert!(c_huge > 0, "expected non-zero Q24.40 clamp_count on extreme weights");

        // Missing expert propagates Err without deadlock
        let bad_t0: [(u32, f32); 1] = [(999, 0.5)];
        let bad_t1: [(u32, f32); 1] = [(1, 0.5)];
        let err = pool
            .eval_layer_cold_experts_union_batch_q24_40_into(
                0,
                2,
                &[&bad_t0, &bad_t1],
                &act_refs,
                &scales,
                &mut [&mut o0, &mut o1],
            )
            .expect_err("missing expert must return Err");
        assert!(err.contains("expert_id=999"), "unexpected error: {err}");
        assert_eq!(pool.shared.remaining_slots.load(Ordering::SeqCst), 0);
    }

    fn write_test_dhhot002_i8(
        path: &std::path::Path,
        hidden_dim: u32,
        intermediate_dim: u32,
        specs: &[(u16, HotTensorRole, u32, u32, u32)],
    ) {
        let header = HotWeightsHeader::new(
            64,
            2,
            4,
            hidden_dim,
            intermediate_dim,
            4,
            2,
            8,
            4,
            2,
            4,
            8,
            4,
            4,
            2,
            10_000.0,
            1,
            specs.len() as u32,
        );
        let meta_end = align_up_64(
            HOT_WEIGHTS_HEADER_SIZE + specs.len() * HOT_TENSOR_DESCRIPTOR_SIZE,
        );
        let mut cursor = meta_end;
        let mut descs = Vec::with_capacity(specs.len());
        let mut spans: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(specs.len());

        for &(layer_idx, role, expert_id, rows, cols) in specs {
            let d_len = (rows as usize) * (cols as usize);
            let s_len = (rows as usize) * 4;
            let d_off = align_up_64(cursor);
            cursor = d_off + d_len;
            let s_off = align_up_64(cursor);
            cursor = s_off + s_len;
            let mut crc = daehan_contract::crc32c(&vec![0u8; d_len]);
            crc = daehan_contract::crc32c_update(crc, &vec![0u8; s_len]);
            descs.push(daehan_contract::HotTensorDescriptor::new(
                layer_idx,
                role,
                HotTensorDtype::I8RowScale,
                expert_id,
                rows,
                cols,
                d_off as u64,
                d_len as u64,
                s_off as u64,
                s_len as u64,
                crc,
            ));
            spans.push((d_off, d_len, s_off, s_len));
        }

        let mut img = vec![0u8; align_up_64(cursor.max(meta_end))];
        img[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
        for (i, d) in descs.iter().enumerate() {
            let off = HOT_WEIGHTS_HEADER_SIZE + i * HOT_TENSOR_DESCRIPTOR_SIZE;
            img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
        }
        let _ = spans;
        std::fs::write(path, &img).expect("write test DHHOT002 file");
    }

    #[test]
    fn test_cold_i8_mmap_store_rejects_malformed_shape_and_incomplete_triple() {
        let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let pid = std::process::id();

        // 1. Valid complete triple opens cleanly.
        let valid_path = tmp_dir.join(format!("cold_i8_valid_{pid}.daehan-hot"));
        write_test_dhhot002_i8(
            &valid_path,
            16,
            8,
            &[
                (0, HotTensorRole::HotExpertGate, 1, 8, 16),
                (0, HotTensorRole::HotExpertUp, 1, 8, 16),
                (0, HotTensorRole::HotExpertDown, 1, 16, 8),
            ],
        );
        {
            let store = ColdI8ExpertMmapStore::open(&valid_path)
                .expect("valid triple should open")
                .expect("valid triple should yield Some");
            assert_eq!(store.expert_count(), 1);
            assert!(store.has_expert(0, 1));
        }
        let _ = std::fs::remove_file(&valid_path);

        // 2. Malformed (rows, cols) on Gate (4x16 instead of 8x16) must return Err.
        let bad_shape_path = tmp_dir.join(format!("cold_i8_bad_shape_{pid}.daehan-hot"));
        write_test_dhhot002_i8(
            &bad_shape_path,
            16,
            8,
            &[
                (0, HotTensorRole::HotExpertGate, 0, 4, 16),
                (0, HotTensorRole::HotExpertUp, 0, 8, 16),
                (0, HotTensorRole::HotExpertDown, 0, 16, 8),
            ],
        );
        let shape_err = ColdI8ExpertMmapStore::open(&bad_shape_path)
            .expect_err("malformed (rows, cols) must return Err");
        assert!(
            shape_err.contains("shape mismatch"),
            "unexpected shape error: {shape_err}"
        );
        let _ = std::fs::remove_file(&bad_shape_path);

        // 3. Incomplete [Gate, Up] triple (missing Down) must return Err.
        let incomplete_path = tmp_dir.join(format!("cold_i8_incomplete_{pid}.daehan-hot"));
        write_test_dhhot002_i8(
            &incomplete_path,
            16,
            8,
            &[
                (0, HotTensorRole::HotExpertGate, 0, 8, 16),
                (0, HotTensorRole::HotExpertUp, 0, 8, 16),
            ],
        );
        let inc_err = ColdI8ExpertMmapStore::open(&incomplete_path)
            .expect_err("incomplete [Gate, Up] triple must return Err");
        assert!(
            inc_err.contains("incomplete I8 expert triple"),
            "unexpected incomplete-triple error: {inc_err}"
        );
        let _ = std::fs::remove_file(&incomplete_path);
    }

    #[test]
    fn test_m20_rt_core_isolation_mask_and_highest_core_failsafe() {
        let p_cores = [0usize, 1, 2, 3, 4, 5, 6, 7];

        // Exclude RT-protected cores [0, 1] (100 Hz gate / Tier 1 reflex / audio).
        let mask = RtCoreIsolationMask::new(vec![1, 0, 1]);
        assert_eq!(mask.rt_protect_cores, vec![0, 1]);
        assert!(mask.is_protected(0));
        assert!(mask.is_protected(1));
        assert!(!mask.is_protected(2));
        let filtered = mask.filter_worker_cores(&p_cores);
        assert_eq!(filtered, vec![2, 3, 4, 5, 6, 7]);
        assert_eq!(mask.select_worker_core(&p_cores, 0), Some(2));
        assert_eq!(mask.select_worker_core(&p_cores, 5), Some(7));

        // Fail-safe: protecting EVERY discovered physical core never leaves 0 workers;
        // falls back deterministically to the highest physical core ID (7).
        let all_protected = RtCoreIsolationMask::new(p_cores.to_vec());
        assert_eq!(all_protected.filter_worker_cores(&p_cores), vec![7]);
        assert_eq!(all_protected.select_worker_core(&p_cores, 3), Some(7));

        // Empty discovered list yields empty cleanly.
        assert!(mask.filter_worker_cores(&[]).is_empty());
    }

    #[test]
    fn test_m20_80us_spin_ceiling_and_psi_immediate_condvar_sleep() {
        let bytes = build_vqff_slab_arena(4, 0x51A0_0080);
        let gen = LoadedSuperSlabGeneration::from_bytes(&bytes).expect("load");
        let store = Arc::new(EpochSlabStore::new(gen, 32));
        let pool = ColdExpertWorkerPool::with_i8_hot_store_and_rt_isolation(
            Arc::clone(&store),
            None,
            TEST_HIDDEN,
            TEST_INTERMEDIATE,
            4,
            RtCoreIsolationMask::new(vec![0, 1]),
        )
        .expect("create isolated pool");

        let assigned = pool.effective_worker_core_assignments(&[0, 1, 2, 3, 4, 5]);
        assert_eq!(assigned, vec![2, 3, 4, 5]);

        let act_i8 = vec![10i8; TEST_HIDDEN];
        let mut out = vec![0.0f32; TEST_HIDDEN];
        let selected = [(0u32, 0.5f32), (1, 0.5)];

        // 1. Even while ColdTurnSpinGuard stays held, after >= 80 us idle workers MUST
        //    transition to Condvar sleep automatically (spin ceiling enforcement).
        {
            let guard = pool.enter_active_turn();
            assert_eq!(guard.spin_ceiling_us(), SPIN_CEILING_US);
            assert_eq!(SPIN_CEILING_US, 80);
            pool.eval_layer_cold_experts_into(0, &selected, &act_i8, 0.05, &mut out)
                .expect("dispatch under active turn");

            let deadline = Instant::now() + Duration::from_secs(2);
            while pool.shared.sleeping_workers.load(Ordering::SeqCst) < 3 {
                assert!(
                    Instant::now() < deadline,
                    "workers did not sleep after 80 us spin ceiling (sleeping={})",
                    pool.shared.sleeping_workers.load(Ordering::SeqCst)
                );
                thread::sleep(Duration::from_millis(1));
            }
            assert!(
                pool.spin_ceiling_sleep_transitions() >= 1,
                "expected >= 1 spin-ceiling sleep transition"
            );
            assert!(guard.elapsed_us() >= SPIN_CEILING_US);
        }

        // 2. Under CPU PSI >= 50%, workers skip spinning and transition immediately to Condvar.
        pool.set_cpu_psi_pct(55.0);
        {
            let guard = pool.enter_active_turn();
            assert!(guard.is_psi_sleep_forced());
            let before_psi = pool.psi_spin_yield_events();
            pool.eval_layer_cold_experts_into(0, &selected, &act_i8, 0.05, &mut out)
                .expect("dispatch under high PSI");

            let deadline = Instant::now() + Duration::from_secs(2);
            while pool.shared.sleeping_workers.load(Ordering::SeqCst) < 3 {
                assert!(Instant::now() < deadline, "workers did not sleep under PSI >= 50%");
                thread::sleep(Duration::from_millis(1));
            }
            assert!(
                pool.psi_spin_yield_events() > before_psi,
                "expected immediate PSI sleep event counter increment"
            );
        }
        pool.set_cpu_psi_pct(10.0);
    }
}
