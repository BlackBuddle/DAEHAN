// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! GPU-resident Biphasic KV partition cache (`0` flat `max_seq_len` duplication, `0` per-token
//! GPU<->Host roundtrips on steady-state non-demotion decode; demotes 1 `256`-token page via host
//! staging every 256 tokens).
//!
//! **VRAM-vs-speed tradeoff (experimental VRAM-saving mode):** Reduces long-context KV VRAM by
//! ~20-29% vs `RhtInt8` at the cost of higher decode latency (~1.8x once cold pages exist) due to
//! separate cold/hot split-KV attention launches, 2x inverse RHT transforms, and LSE merge.

use daehan_contract::v35_telemetry::BiphasicKvConfig;

use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec};

use super::biphasic_kv::{
    launch_gqa_attn_split_kv_lowbit_lse_f32, launch_split_kv_lse_merge_f32,
    lowbit_row_code_bytes, lowbit_row_param_bytes, lowbit_row_param_f32_count,
    pack_lowbit_group32_f32, unpack_lowbit_group32_f32,
};
use super::paged_kv::{BiphasicDemotionReport, PagedKvDtype, KV_PAGE_TOKENS};
use super::rht_kv::{
    launch_rht_kv_write_planar_i8_f32, launch_rht_transform_f32,
    BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID, RHT_RUNTIME_FALLBACK_SLOTS,
};

type QuadBuf = (DeviceBufferId, DeviceBufferId, DeviceBufferId, DeviceBufferId);

#[derive(Debug, Default)]
struct BiphasicLayerGpuState {
    cold_tokens: usize,
    cold_cap: usize,
    cold_k_codes: Option<(DeviceBufferId, usize)>,
    cold_k_params: Option<(DeviceBufferId, usize)>,
    cold_v_codes: Option<(DeviceBufferId, usize)>,
    cold_v_params: Option<(DeviceBufferId, usize)>,
    hot_tokens: usize,
    hot_cap: usize,
    hot_k_codes: Option<(DeviceBufferId, usize)>,
    hot_k_scales: Option<(DeviceBufferId, usize)>,
    hot_v_codes: Option<(DeviceBufferId, usize)>,
    hot_v_scales: Option<(DeviceBufferId, usize)>,
    has_sink_page: bool,
}

impl BiphasicLayerGpuState {
    #[inline]
    fn seq_len(&self) -> usize { self.cold_tokens + self.hot_tokens }

    fn hot_bufs(&self) -> Result<QuadBuf, CortexError> {
        Ok((
            self.hot_k_codes.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
            self.hot_k_scales.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
            self.hot_v_codes.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
            self.hot_v_scales.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
        ))
    }

    fn cold_bufs(&self) -> Result<QuadBuf, CortexError> {
        Ok((
            self.cold_k_codes.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
            self.cold_k_params.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
            self.cold_v_codes.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
            self.cold_v_params.ok_or(CortexError::InvalidKernelLaunchConfig)?.0,
        ))
    }

    fn allocated_bytes(&self) -> usize {
        [
            self.cold_k_codes, self.cold_k_params, self.cold_v_codes, self.cold_v_params,
            self.hot_k_codes, self.hot_k_scales, self.hot_v_codes, self.hot_v_scales,
        ]
        .into_iter()
        .flatten()
        .fold(0usize, |acc, (_, cap)| acc.saturating_add(cap))
    }

    fn release_slots(
        cortex: &mut dyn HotCortexPort,
        slots: &mut [&mut Option<(DeviceBufferId, usize)>],
    ) -> Result<(), CortexError> {
        let mut first_err = Ok(());
        for slot in slots.iter_mut() {
            if let Some((id, _)) = slot.take() {
                if let Err(e) = cortex.free_device_buffer(id) {
                    if first_err.is_ok() { first_err = Err(e); }
                }
            }
        }
        first_err
    }

    fn release(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        let res = Self::release_slots(cortex, &mut [
            &mut self.cold_k_codes, &mut self.cold_k_params, &mut self.cold_v_codes, &mut self.cold_v_params,
            &mut self.hot_k_codes, &mut self.hot_k_scales, &mut self.hot_v_codes, &mut self.hot_v_scales,
        ]);
        self.cold_tokens = 0; self.cold_cap = 0; self.hot_tokens = 0; self.hot_cap = 0; self.has_sink_page = false;
        res
    }

    fn release_cold(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        let res = Self::release_slots(cortex, &mut [&mut self.cold_k_codes, &mut self.cold_k_params, &mut self.cold_v_codes, &mut self.cold_v_params]);
        self.cold_tokens = 0; self.cold_cap = 0;
        res
    }
}

/// GPU-resident Biphasic KV cache shared across all GQA layers of `HotGpuModelRuntime`.
#[derive(Debug)]
pub(super) struct BiphasicGpuCache {
    num_kv_heads: usize,
    head_dim: usize,
    cold_dtype: PagedKvDtype,
    layers: Vec<BiphasicLayerGpuState>,
    o_cold: Option<(DeviceBufferId, usize)>,
    o_hot: Option<(DeviceBufferId, usize)>,
    m_cold: Option<(DeviceBufferId, usize)>,
    l_cold: Option<(DeviceBufferId, usize)>,
    m_hot: Option<(DeviceBufferId, usize)>,
    l_hot: Option<(DeviceBufferId, usize)>,
    demotion_count: u64,
    host_roundtrip_count: u64,
}

impl BiphasicGpuCache {
    pub(super) fn new(num_gqa_layers: usize, num_kv_heads: usize, head_dim: usize, cold_dtype: PagedKvDtype) -> Result<Self, CortexError> {
        if num_gqa_layers == 0 || num_kv_heads == 0 || head_dim == 0 || !cold_dtype.is_packed_lowbit() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        Ok(Self {
            num_kv_heads, head_dim, cold_dtype,
            layers: (0..num_gqa_layers).map(|_| BiphasicLayerGpuState::default()).collect(),
            o_cold: None, o_hot: None, m_cold: None, l_cold: None, m_hot: None, l_hot: None,
            demotion_count: 0, host_roundtrip_count: 0,
        })
    }

    #[inline]
    pub(super) fn allocated_bytes(&self) -> usize {
        let layer_sum: usize = self.layers.iter().map(BiphasicLayerGpuState::allocated_bytes).sum();
        [self.o_cold, self.o_hot, self.m_cold, self.l_cold, self.m_hot, self.l_hot]
            .into_iter().flatten().fold(layer_sum, |a, (_, c)| a.saturating_add(c))
    }

    #[inline] pub(super) fn cold_page_count(&self, idx: usize) -> usize {
        self.layers.get(idx).map_or(0, |l| l.cold_tokens / KV_PAGE_TOKENS)
    }
    #[inline] pub(super) fn layer_seq_len(&self, idx: usize) -> usize {
        self.layers.get(idx).map_or(0, BiphasicLayerGpuState::seq_len)
    }
    #[inline] pub(super) fn layer_cold_hot_tokens(&self, idx: usize) -> (usize, usize) {
        self.layers.get(idx).map_or((0, 0), |l| (l.cold_tokens, l.hot_tokens))
    }
    #[inline] pub(super) fn demotion_count(&self) -> u64 { self.demotion_count }
    #[inline] pub(super) fn host_roundtrip_count(&self) -> u64 { self.host_roundtrip_count }

    #[inline] fn hot_row_code_bytes(&self) -> usize { self.num_kv_heads * self.head_dim }
    #[inline] fn hot_row_scale_bytes(&self) -> usize { self.num_kv_heads * 4 }
    #[inline] fn cold_row_code_bytes(&self) -> usize {
        self.num_kv_heads * lowbit_row_code_bytes(self.head_dim, self.cold_dtype.cold_bits().unwrap_or(3))
    }
    #[inline] fn cold_row_param_bytes(&self) -> usize {
        self.num_kv_heads * lowbit_row_param_bytes(self.head_dim)
    }

    fn ensure_ws_buf(cortex: &mut dyn HotCortexPort, slot: &mut Option<(DeviceBufferId, usize)>, min_bytes: usize) -> Result<DeviceBufferId, CortexError> {
        let need = min_bytes.max(64);
        if let Some((id, cap)) = *slot {
            if cap >= need { return Ok(id); }
            let _ = cortex.free_device_buffer(id);
            *slot = None;
        }
        let id = cortex.alloc_device_buffer(need)?;
        *slot = Some((id, need));
        Ok(id)
    }

    fn grow_buf_preserving(
        cortex: &mut dyn HotCortexPort, slot: &mut Option<(DeviceBufferId, usize)>, new_bytes: usize, valid_bytes: usize, roundtrips: &mut u64,
    ) -> Result<DeviceBufferId, CortexError> {
        let need = new_bytes.max(64);
        if let Some((id, cap)) = *slot {
            if cap >= need { return Ok(id); }
        }
        let new_id = cortex.alloc_device_buffer(need)?;
        if let Some((old_id, _)) = *slot {
            if valid_bytes > 0 {
                let mut tmp = vec![0u8; valid_bytes];
                if let Err(e) = cortex
                    .download_device_buffer(old_id, 0, &mut tmp)
                    .and_then(|()| cortex.upload_device_buffer(new_id, 0, &tmp))
                {
                    let _ = cortex.free_device_buffer(new_id);
                    return Err(e);
                }
                *roundtrips = roundtrips.saturating_add(1);
            }
            let _ = cortex.free_device_buffer(old_id);
        }
        *slot = Some((new_id, need));
        Ok(new_id)
    }

    fn ensure_hot_cap(&mut self, cortex: &mut dyn HotCortexPort, idx: usize, min_tokens: usize) -> Result<(), CortexError> {
        let l = self.layers.get(idx).ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if l.hot_cap >= min_tokens && l.hot_k_codes.is_some() { return Ok(()); }
        let new_cap = min_tokens.max(1).next_multiple_of(KV_PAGE_TOKENS);
        let (c_row, s_row) = (self.hot_row_code_bytes(), self.hot_row_scale_bytes());
        let rt = &mut self.host_roundtrip_count;
        let l = &mut self.layers[idx];
        let (vc, vs) = (l.hot_tokens * c_row, l.hot_tokens * s_row);
        Self::grow_buf_preserving(cortex, &mut l.hot_k_codes, new_cap * c_row, vc, rt)?;
        Self::grow_buf_preserving(cortex, &mut l.hot_k_scales, new_cap * s_row, vs, rt)?;
        Self::grow_buf_preserving(cortex, &mut l.hot_v_codes, new_cap * c_row, vc, rt)?;
        Self::grow_buf_preserving(cortex, &mut l.hot_v_scales, new_cap * s_row, vs, rt)?;
        l.hot_cap = new_cap;
        Ok(())
    }

    fn ensure_cold_cap(&mut self, cortex: &mut dyn HotCortexPort, idx: usize, min_tokens: usize) -> Result<(), CortexError> {
        let l = self.layers.get(idx).ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if l.cold_cap >= min_tokens && l.cold_k_codes.is_some() { return Ok(()); }
        let new_cap = min_tokens.max(1).next_multiple_of(KV_PAGE_TOKENS);
        let (c_row, p_row) = (self.cold_row_code_bytes(), self.cold_row_param_bytes());
        let rt = &mut self.host_roundtrip_count;
        let l = &mut self.layers[idx];
        let (vc, vp) = (l.cold_tokens * c_row, l.cold_tokens * p_row);
        Self::grow_buf_preserving(cortex, &mut l.cold_k_codes, new_cap * c_row, vc, rt)?;
        Self::grow_buf_preserving(cortex, &mut l.cold_k_params, new_cap * p_row, vp, rt)?;
        Self::grow_buf_preserving(cortex, &mut l.cold_v_codes, new_cap * c_row, vc, rt)?;
        Self::grow_buf_preserving(cortex, &mut l.cold_v_params, new_cap * p_row, vp, rt)?;
        l.cold_cap = new_cap;
        Ok(())
    }

    fn quantize_rht_i8_page_to_cold(&self, i8_codes: &[u8], scales_bytes: &[u8], num_tokens: usize) -> Result<(Vec<u8>, Vec<u8>), CortexError> {
        let bits = self.cold_dtype.cold_bits().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let (h_dim, n_kv) = (self.head_dim, self.num_kv_heads);
        let (hc, hp) = (lowbit_row_code_bytes(h_dim, bits), lowbit_row_param_f32_count(h_dim));
        let mut out_codes = vec![0u8; num_tokens * n_kv * hc];
        let mut out_params = vec![0u8; num_tokens * n_kv * hp * 4];
        let (mut f_buf, mut p_buf) = (vec![0.0f32; h_dim], vec![0.0f32; hp]);
        for th in 0..(num_tokens * n_kv) {
            let sc = f32::from_le_bytes(scales_bytes[th * 4..th * 4 + 4].try_into().unwrap());
            let eff = if sc.is_finite() && sc >= 0.0 { sc } else { 0.0 };
            for (d, &b) in i8_codes[th * h_dim..(th + 1) * h_dim].iter().enumerate() {
                f_buf[d] = f32::from(b as i8) * eff;
            }
            pack_lowbit_group32_f32(&f_buf, bits, &mut out_codes[th * hc..(th + 1) * hc], &mut p_buf)?;
            let p_off = th * hp * 4;
            for (i, &pf) in p_buf.iter().enumerate() {
                out_params[p_off + i * 4..p_off + i * 4 + 4].copy_from_slice(&pf.to_le_bytes());
            }
        }
        Ok((out_codes, out_params))
    }

    fn dequantize_cold_to_rht_i8(&self, cold_codes: &[u8], cold_params: &[u8], num_tokens: usize) -> Result<(Vec<u8>, Vec<u8>), CortexError> {
        let bits = self.cold_dtype.cold_bits().ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let (h_dim, n_kv) = (self.head_dim, self.num_kv_heads);
        let (hc, hp) = (lowbit_row_code_bytes(h_dim, bits), lowbit_row_param_f32_count(h_dim));
        let mut out_codes = vec![0u8; num_tokens * n_kv * h_dim];
        let mut out_scales = vec![0u8; num_tokens * n_kv * 4];
        let (mut f_buf, mut p_buf) = (vec![0.0f32; h_dim], vec![0.0f32; hp]);
        for th in 0..(num_tokens * n_kv) {
            let p_off = th * hp * 4;
            for (i, pf) in p_buf.iter_mut().enumerate() {
                *pf = f32::from_le_bytes(cold_params[p_off + i * 4..p_off + i * 4 + 4].try_into().unwrap());
            }
            unpack_lowbit_group32_f32(&cold_codes[th * hc..(th + 1) * hc], &p_buf, bits, &mut f_buf)?;
            let amax = f_buf.iter().fold(0.0f32, |a, &x| if x.is_finite() { a.max(x.abs()) } else { a });
            let scale = if amax > 0.0 && amax.is_finite() { amax / 127.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            for (dst, &val) in out_codes[th * h_dim..(th + 1) * h_dim].iter_mut().zip(f_buf.iter()) {
                *dst = if val.is_finite() { (val * inv).round().clamp(-127.0, 127.0) as i8 as u8 } else { 0 };
            }
            out_scales[th * 4..th * 4 + 4].copy_from_slice(&scale.to_le_bytes());
        }
        Ok((out_codes, out_scales))
    }

    fn demote_one_hot_page(&mut self, cortex: &mut dyn HotCortexPort, idx: usize, has_sink_page: bool) -> Result<(), CortexError> {
        let sink_off = usize::from(has_sink_page) * KV_PAGE_TOKENS;
        let (hot_tokens, cold_tokens) = (self.layers[idx].hot_tokens, self.layers[idx].cold_tokens);
        if hot_tokens < sink_off + KV_PAGE_TOKENS { return Ok(()); }
        let (hc_row, hs_row) = (self.hot_row_code_bytes(), self.hot_row_scale_bytes());
        let (cc_row, cp_row) = (self.cold_row_code_bytes(), self.cold_row_param_bytes());
        let (hk_c, hk_s, hv_c, hv_s) = self.layers[idx].hot_bufs()?;
        let (mut pk_c, mut pk_s) = (vec![0u8; KV_PAGE_TOKENS * hc_row], vec![0u8; KV_PAGE_TOKENS * hs_row]);
        let (mut pv_c, mut pv_s) = (vec![0u8; KV_PAGE_TOKENS * hc_row], vec![0u8; KV_PAGE_TOKENS * hs_row]);
        cortex.download_device_buffer(hk_c, sink_off * hc_row, &mut pk_c)?;
        cortex.download_device_buffer(hk_s, sink_off * hs_row, &mut pk_s)?;
        cortex.download_device_buffer(hv_c, sink_off * hc_row, &mut pv_c)?;
        cortex.download_device_buffer(hv_s, sink_off * hs_row, &mut pv_s)?;

        let (ck_bytes, ck_params) = self.quantize_rht_i8_page_to_cold(&pk_c, &pk_s, KV_PAGE_TOKENS)?;
        let (cv_bytes, cv_params) = self.quantize_rht_i8_page_to_cold(&pv_c, &pv_s, KV_PAGE_TOKENS)?;
        self.ensure_cold_cap(cortex, idx, cold_tokens + KV_PAGE_TOKENS)?;
        let (ck_buf, ckp_buf, cv_buf, cvp_buf) = self.layers[idx].cold_bufs()?;
        cortex.upload_device_buffer(ck_buf, cold_tokens * cc_row, &ck_bytes)?;
        cortex.upload_device_buffer(ckp_buf, cold_tokens * cp_row, &ck_params)?;
        cortex.upload_device_buffer(cv_buf, cold_tokens * cc_row, &cv_bytes)?;
        cortex.upload_device_buffer(cvp_buf, cold_tokens * cp_row, &cv_params)?;

        let tail_tokens = hot_tokens - (sink_off + KV_PAGE_TOKENS);
        if tail_tokens > 0 {
            let (mut buf_c, mut buf_s) = (vec![0u8; tail_tokens * hc_row], vec![0u8; tail_tokens * hs_row]);
            let src_c = (sink_off + KV_PAGE_TOKENS) * hc_row;
            let src_s = (sink_off + KV_PAGE_TOKENS) * hs_row;
            cortex.download_device_buffer(hk_c, src_c, &mut buf_c)?;
            cortex.upload_device_buffer(hk_c, sink_off * hc_row, &buf_c)?;
            cortex.download_device_buffer(hk_s, src_s, &mut buf_s)?;
            cortex.upload_device_buffer(hk_s, sink_off * hs_row, &buf_s)?;
            cortex.download_device_buffer(hv_c, src_c, &mut buf_c)?;
            cortex.upload_device_buffer(hv_c, sink_off * hc_row, &buf_c)?;
            cortex.download_device_buffer(hv_s, src_s, &mut buf_s)?;
            cortex.upload_device_buffer(hv_s, sink_off * hs_row, &buf_s)?;
        }
        let l = &mut self.layers[idx];
        l.cold_tokens += KV_PAGE_TOKENS; l.hot_tokens -= KV_PAGE_TOKENS; l.has_sink_page = has_sink_page;
        self.demotion_count = self.demotion_count.saturating_add(1);
        self.host_roundtrip_count = self.host_roundtrip_count.saturating_add(1);
        Ok(())
    }

    /// Write one token's K and V directly on GPU (`0` host transfer on steady-state tokens),
    /// demoting one `256`-token page when the hot window rolls over a page boundary.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_token_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        idx: usize,
        pos: usize,
        scratch_buf: DeviceBufferId,
        k_tmp_off: usize,
        v_tmp_off: usize,
        k_fb_off: usize,
        v_fb_off: usize,
        config: BiphasicKvConfig,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        if idx >= self.layers.len() { return Err(CortexError::InvalidKernelLaunchConfig); }
        if pos < self.layers[idx].seq_len() {
            self.truncate_layer(cortex, idx, pos)?;
        }
        let hot_slot = pos.checked_sub(self.layers[idx].cold_tokens)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        self.ensure_hot_cap(cortex, idx, hot_slot + 1)?;
        let (hk_c, hk_s, hv_c, hv_s) = self.layers[idx].hot_bufs()?;
        launch_rht_kv_write_planar_i8_f32(
            cortex, scratch_buf, k_tmp_off, hk_c, 0, hk_s, 0, scratch_buf, k_fb_off,
            hot_slot, self.num_kv_heads, self.head_dim, RHT_RUNTIME_FALLBACK_SLOTS, target_layer,
        )?;
        launch_rht_kv_write_planar_i8_f32(
            cortex, scratch_buf, v_tmp_off, hv_c, 0, hv_s, 0, scratch_buf, v_fb_off,
            hot_slot, self.num_kv_heads, self.head_dim, RHT_RUNTIME_FALLBACK_SLOTS, target_layer,
        )?;
        let l = &mut self.layers[idx];
        l.hot_tokens = l.hot_tokens.max(hot_slot + 1);
        let new_seq = l.seq_len();
        let has_sink = config.sink_tokens > 0;
        let cold_end_pg = (new_seq.saturating_sub(config.hot_window_tokens) / KV_PAGE_TOKENS)
            .min(new_seq / KV_PAGE_TOKENS);
        let target_cold = cold_end_pg.saturating_sub(usize::from(has_sink));
        while self.layers[idx].cold_tokens / KV_PAGE_TOKENS < target_cold {
            self.demote_one_hot_page(cortex, idx, has_sink)?;
        }
        Ok(())
    }

    /// Execute causal GQA attention completely on GPU (`0` host roundtrips).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        idx: usize,
        scratch_buf: DeviceBufferId,
        q_rot_off: usize,
        qg_off: usize,
        inner_off: usize,
        scores_off: usize,
        k_fb_off: usize,
        v_fb_off: usize,
        seq_len: usize,
        num_heads: usize,
        use_q_gate: bool,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let l = self.layers.get(idx).ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if seq_len == 0 || seq_len > l.seq_len() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if l.cold_tokens == 0 {
            let (hk_c, hk_s, hv_c, hv_s) = l.hot_bufs()?;
            let seq_u32 = u32::try_from(seq_len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
            let heads_u32 = u32::try_from(num_heads).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
            let q_gate_flag = if use_q_gate { 1u32 << 16 } else { 0u32 };
            let spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID, heads_u32, 32, target_layer,
            );
            let args = [
                KernelArg::DeviceBuffer { buffer_id: scratch_buf, byte_offset: q_rot_off },
                KernelArg::DeviceBuffer { buffer_id: scratch_buf, byte_offset: qg_off },
                KernelArg::DeviceBuffer { buffer_id: hk_c, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: hk_s, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: scratch_buf, byte_offset: k_fb_off },
                KernelArg::DeviceBuffer { buffer_id: hv_c, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: hv_s, byte_offset: 0 },
                KernelArg::DeviceBuffer { buffer_id: scratch_buf, byte_offset: v_fb_off },
                KernelArg::DeviceBuffer { buffer_id: scratch_buf, byte_offset: inner_off },
                KernelArg::DeviceBuffer { buffer_id: scratch_buf, byte_offset: scores_off },
                KernelArg::U32(seq_u32),
                KernelArg::U32(heads_u32),
                KernelArg::U32(self.num_kv_heads as u32),
                KernelArg::U32(self.head_dim as u32),
                KernelArg::U32(q_gate_flag | (RHT_RUNTIME_FALLBACK_SLOTS as u32)),
            ];
            return cortex.launch_kernel_with_args(&spec, &args);
        }

        let cold_toks = l.cold_tokens.min(seq_len);
        let hot_toks = seq_len.saturating_sub(cold_toks);
        let (ck_c, ck_p, cv_c, cv_p) = l.cold_bufs()?;
        let (hk_c, hk_s, hv_c, hv_s) = l.hot_bufs().unwrap_or((ck_c, ck_p, cv_c, cv_p));
        let cold_bits = self.cold_dtype.cold_bits().ok_or(CortexError::InvalidKernelLaunchConfig)?;

        let (o_bytes, ml_bytes) = (num_heads * self.head_dim * 4, num_heads * 4);
        let o_cold = Self::ensure_ws_buf(cortex, &mut self.o_cold, o_bytes)?;
        let o_hot = Self::ensure_ws_buf(cortex, &mut self.o_hot, o_bytes)?;
        let m_cold = Self::ensure_ws_buf(cortex, &mut self.m_cold, ml_bytes)?;
        let l_cold = Self::ensure_ws_buf(cortex, &mut self.l_cold, ml_bytes)?;
        let m_hot = Self::ensure_ws_buf(cortex, &mut self.m_hot, ml_bytes)?;
        let l_hot = Self::ensure_ws_buf(cortex, &mut self.l_hot, ml_bytes)?;

        launch_gqa_attn_split_kv_lowbit_lse_f32(
            cortex, scratch_buf, q_rot_off, ck_c, 0, ck_p, 0, cv_c, 0, cv_p, 0,
            o_cold, 0, m_cold, 0, l_cold, 0, cold_toks, num_heads, self.num_kv_heads,
            self.head_dim, cold_bits, target_layer,
        )?;
        launch_rht_transform_f32(cortex, o_cold, 0, o_cold, 0, num_heads, self.head_dim, true, target_layer)?;
        launch_gqa_attn_split_kv_lowbit_lse_f32(
            cortex, scratch_buf, q_rot_off, hk_c, 0, hk_s, 0, hv_c, 0, hv_s, 0,
            o_hot, 0, m_hot, 0, l_hot, 0, hot_toks, num_heads, self.num_kv_heads,
            self.head_dim, 8, target_layer,
        )?;
        if hot_toks > 0 {
            launch_rht_transform_f32(cortex, o_hot, 0, o_hot, 0, num_heads, self.head_dim, true, target_layer)?;
        }
        launch_split_kv_lse_merge_f32(
            cortex, o_cold, 0, m_cold, 0, l_cold, 0, o_hot, 0, m_hot, 0, l_hot, 0,
            scratch_buf, qg_off, scratch_buf, inner_off, num_heads, self.head_dim, use_q_gate, target_layer,
        )
    }

    pub(super) fn demote_all_layers(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        config: BiphasicKvConfig,
    ) -> Result<BiphasicDemotionReport, CortexError> {
        let before = self.allocated_bytes() as u64;
        let mut rep = BiphasicDemotionReport::default();
        let has_sink = config.sink_tokens > 0;
        for i in 0..self.layers.len() {
            let seq = self.layers[i].seq_len();
            let cold_end = (seq.saturating_sub(config.hot_window_tokens) / KV_PAGE_TOKENS)
                .min(seq / KV_PAGE_TOKENS);
            let target_cold = cold_end.saturating_sub(usize::from(has_sink));
            while self.layers[i].cold_tokens / KV_PAGE_TOKENS < target_cold {
                self.demote_one_hot_page(cortex, i, has_sink)?;
                rep.demoted_pages += 1;
            }
            rep.cold_pages_total += self.layers[i].cold_tokens / KV_PAGE_TOKENS;
            rep.hot_pages_total += self.layers[i].hot_tokens.div_ceil(KV_PAGE_TOKENS);
        }
        rep.saved_bytes = before.saturating_sub(self.allocated_bytes() as u64);
        Ok(rep)
    }

    pub(super) fn truncate_all_layers(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        new_seq_len: usize,
    ) -> Result<(), CortexError> {
        for i in 0..self.layers.len() {
            if self.layers[i].seq_len() > new_seq_len {
                self.truncate_layer(cortex, i, new_seq_len)?;
            }
        }
        Ok(())
    }

    fn truncate_layer(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        idx: usize,
        new_seq_len: usize,
    ) -> Result<(), CortexError> {
        let (cold_tokens, hot_tokens, has_sink) = (
            self.layers[idx].cold_tokens, self.layers[idx].hot_tokens, self.layers[idx].has_sink_page,
        );
        if new_seq_len >= cold_tokens + hot_tokens { return Ok(()); }
        if new_seq_len == 0 { return self.layers[idx].release(cortex); }
        let sink_toks = usize::from(has_sink) * KV_PAGE_TOKENS;
        if cold_tokens == 0 {
            self.layers[idx].hot_tokens = new_seq_len;
            return Ok(());
        }
        if new_seq_len >= sink_toks + cold_tokens {
            self.layers[idx].hot_tokens = new_seq_len - cold_tokens;
            return Ok(());
        }
        if new_seq_len <= sink_toks {
            self.layers[idx].release_cold(cortex)?;
            self.layers[idx].hot_tokens = new_seq_len;
            self.layers[idx].has_sink_page = false;
            return Ok(());
        }
        // Truncate inside cold region: re-promote trailing partial cold page back to hot RhtInt8.
        let cold_rem = new_seq_len - sink_toks;
        let keep_cold_full = (cold_rem / KV_PAGE_TOKENS) * KV_PAGE_TOKENS;
        let promote_toks = cold_rem - keep_cold_full;
        if promote_toks > 0 {
            let (cc_row, cp_row) = (self.cold_row_code_bytes(), self.cold_row_param_bytes());
            let (hc_row, hs_row) = (self.hot_row_code_bytes(), self.hot_row_scale_bytes());
            let (ck_c, ck_p, cv_c, cv_p) = self.layers[idx].cold_bufs()?;
            let (mut k_c, mut k_p) = (vec![0u8; promote_toks * cc_row], vec![0u8; promote_toks * cp_row]);
            let (mut v_c, mut v_p) = (vec![0u8; promote_toks * cc_row], vec![0u8; promote_toks * cp_row]);
            cortex.download_device_buffer(ck_c, keep_cold_full * cc_row, &mut k_c)?;
            cortex.download_device_buffer(ck_p, keep_cold_full * cp_row, &mut k_p)?;
            cortex.download_device_buffer(cv_c, keep_cold_full * cc_row, &mut v_c)?;
            cortex.download_device_buffer(cv_p, keep_cold_full * cp_row, &mut v_p)?;
            let (hk_bytes, hk_scales) = self.dequantize_cold_to_rht_i8(&k_c, &k_p, promote_toks)?;
            let (hv_bytes, hv_scales) = self.dequantize_cold_to_rht_i8(&v_c, &v_p, promote_toks)?;
            self.ensure_hot_cap(cortex, idx, sink_toks + promote_toks)?;
            let (hk_buf, hks_buf, hv_buf, hvs_buf) = self.layers[idx].hot_bufs()?;
            cortex.upload_device_buffer(hk_buf, sink_toks * hc_row, &hk_bytes)?;
            cortex.upload_device_buffer(hks_buf, sink_toks * hs_row, &hk_scales)?;
            cortex.upload_device_buffer(hv_buf, sink_toks * hc_row, &hv_bytes)?;
            cortex.upload_device_buffer(hvs_buf, sink_toks * hs_row, &hv_scales)?;
            self.host_roundtrip_count = self.host_roundtrip_count.saturating_add(1);
        }
        let l = &mut self.layers[idx];
        l.cold_tokens = keep_cold_full;
        l.hot_tokens = sink_toks + promote_toks;
        if keep_cold_full == 0 { l.release_cold(cortex)?; }
        Ok(())
    }

    fn download_page_raw(&self, cortex: &mut dyn HotCortexPort, dt: PagedKvDtype, bufs: QuadBuf, tok_off: usize, n_tok: usize, c_row: usize, p_row: usize) -> Result<Vec<u8>, CortexError> {
        let mut raw = vec![0u8; dt.page_bytes_per_layer(self.num_kv_heads, self.head_dim)];
        let (d_plane, p_plane) = (KV_PAGE_TOKENS * c_row, KV_PAGE_TOKENS * p_row);
        let (dc, dp) = (n_tok * c_row, n_tok * p_row);
        cortex.download_device_buffer(bufs.0, tok_off * c_row, &mut raw[..dc])?;
        cortex.download_device_buffer(bufs.2, tok_off * c_row, &mut raw[d_plane..d_plane + dc])?;
        if dp > 0 {
            cortex.download_device_buffer(bufs.1, tok_off * p_row, &mut raw[2 * d_plane..2 * d_plane + dp])?;
            cortex.download_device_buffer(
                bufs.3, tok_off * p_row, &mut raw[2 * d_plane + p_plane..2 * d_plane + p_plane + dp],
            )?;
        }
        Ok(raw)
    }

    pub(super) fn export_layer_pages_raw(&self, cortex: &mut dyn HotCortexPort, idx: usize, seq_len: usize) -> Result<(Vec<u8>, Vec<u16>, Vec<Vec<u8>>), CortexError> {
        let l = self.layers.get(idx).ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if seq_len > l.seq_len() { return Err(CortexError::InvalidKernelLaunchConfig); }
        let (mut dtypes, mut valids, mut payloads) = (Vec::new(), Vec::new(), Vec::new());
        let (hc_row, hs_row) = (self.hot_row_code_bytes(), self.hot_row_scale_bytes());
        let (cc_row, cp_row) = (self.cold_row_code_bytes(), self.cold_row_param_bytes());
        let (mut remaining, mut hot_cur, mut cold_cur) = (seq_len, 0usize, 0usize);

        if l.has_sink_page && l.cold_tokens > 0 && remaining > 0 {
            let n = remaining.min(KV_PAGE_TOKENS);
            let raw = self.download_page_raw(cortex, PagedKvDtype::RhtInt8, l.hot_bufs()?, 0, n, hc_row, hs_row)?;
            dtypes.push(PagedKvDtype::RhtInt8 as u8);
            valids.push(n as u16);
            payloads.push(raw);
            hot_cur = n;
            remaining -= n;
        }
        while cold_cur < l.cold_tokens && remaining > 0 {
            let n = remaining.min(l.cold_tokens - cold_cur).min(KV_PAGE_TOKENS);
            let raw = self.download_page_raw(cortex, self.cold_dtype, l.cold_bufs()?, cold_cur, n, cc_row, cp_row)?;
            dtypes.push(self.cold_dtype as u8);
            valids.push(n as u16);
            payloads.push(raw);
            cold_cur += n;
            remaining -= n;
        }
        while remaining > 0 {
            let n = remaining.min(KV_PAGE_TOKENS);
            let raw = self.download_page_raw(cortex, PagedKvDtype::RhtInt8, l.hot_bufs()?, hot_cur, n, hc_row, hs_row)?;
            dtypes.push(PagedKvDtype::RhtInt8 as u8);
            valids.push(n as u16);
            payloads.push(raw);
            hot_cur += n;
            remaining -= n;
        }
        Ok((dtypes, valids, payloads))
    }

    pub(super) fn restore_layer_pages_raw(&mut self, cortex: &mut dyn HotCortexPort, idx: usize, dtypes: &[u8], valids: &[u16], payloads: &[Vec<u8>]) -> Result<(), CortexError> {
        if idx >= self.layers.len() || dtypes.len() != valids.len() || dtypes.len() != payloads.len() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let (mut cold_toks, mut hot_toks, mut first_is_hot) = (0usize, 0usize, false);
        for (i, ((&dt_raw, &vt), payload)) in dtypes.iter().zip(valids.iter()).zip(payloads.iter()).enumerate() {
            let dt = PagedKvDtype::from_u8(dt_raw).ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let n = usize::from(vt);
            if n > KV_PAGE_TOKENS || payload.len() != dt.page_bytes_per_layer(self.num_kv_heads, self.head_dim) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            if dt == self.cold_dtype && n == KV_PAGE_TOKENS {
                cold_toks += n;
            } else if dt == self.cold_dtype && n < KV_PAGE_TOKENS {
                // N-M4: re-promote trailing partial cold page to hot RhtInt8 so cold_tokens stays page-aligned.
                hot_toks += n;
            } else if dt == PagedKvDtype::RhtInt8 {
                if i == 0 { first_is_hot = true; }
                hot_toks += n;
            } else {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
        }
        let mut next = BiphasicLayerGpuState { has_sink_page: first_is_hot && cold_toks > 0, ..Default::default() };
        let (hc_row, hs_row) = (self.hot_row_code_bytes(), self.hot_row_scale_bytes());
        let (cc_row, cp_row) = (self.cold_row_code_bytes(), self.cold_row_param_bytes());
        let mut dummy_rt = 0u64;
        let build_res = (|| -> Result<(), CortexError> {
            if cold_toks > 0 {
                let cap = cold_toks.next_multiple_of(KV_PAGE_TOKENS);
                Self::grow_buf_preserving(cortex, &mut next.cold_k_codes, cap * cc_row, 0, &mut dummy_rt)?;
                Self::grow_buf_preserving(cortex, &mut next.cold_k_params, cap * cp_row, 0, &mut dummy_rt)?;
                Self::grow_buf_preserving(cortex, &mut next.cold_v_codes, cap * cc_row, 0, &mut dummy_rt)?;
                Self::grow_buf_preserving(cortex, &mut next.cold_v_params, cap * cp_row, 0, &mut dummy_rt)?;
                next.cold_cap = cap;
            }
            if hot_toks > 0 {
                let cap = hot_toks.next_multiple_of(KV_PAGE_TOKENS);
                Self::grow_buf_preserving(cortex, &mut next.hot_k_codes, cap * hc_row, 0, &mut dummy_rt)?;
                Self::grow_buf_preserving(cortex, &mut next.hot_k_scales, cap * hs_row, 0, &mut dummy_rt)?;
                Self::grow_buf_preserving(cortex, &mut next.hot_v_codes, cap * hc_row, 0, &mut dummy_rt)?;
                Self::grow_buf_preserving(cortex, &mut next.hot_v_scales, cap * hs_row, 0, &mut dummy_rt)?;
                next.hot_cap = cap;
            }
            let (mut c_off, mut h_off) = (0usize, 0usize);
            for ((&dt_raw, &vt), payload) in dtypes.iter().zip(valids.iter()).zip(payloads.iter()) {
                let dt = PagedKvDtype::from_u8(dt_raw).ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let n = usize::from(vt);
                if n == 0 { continue; }
                if dt == self.cold_dtype && n < KV_PAGE_TOKENS {
                    let (d_plane, p_plane) = (KV_PAGE_TOKENS * cc_row, KV_PAGE_TOKENS * cp_row);
                    let (dc, dp) = (n * cc_row, n * cp_row);
                    let (hk, hks) = self.dequantize_cold_to_rht_i8(&payload[..dc], &payload[2 * d_plane..2 * d_plane + dp], n)?;
                    let (hv, hvs) = self.dequantize_cold_to_rht_i8(&payload[d_plane..d_plane + dc], &payload[2 * d_plane + p_plane..2 * d_plane + p_plane + dp], n)?;
                    let bufs = next.hot_bufs()?;
                    cortex.upload_device_buffer(bufs.0, h_off * hc_row, &hk)?;
                    cortex.upload_device_buffer(bufs.1, h_off * hs_row, &hks)?;
                    cortex.upload_device_buffer(bufs.2, h_off * hc_row, &hv)?;
                    cortex.upload_device_buffer(bufs.3, h_off * hs_row, &hvs)?;
                    h_off += n;
                    continue;
                }
                let (bufs, off, c_row, p_row) = if dt == self.cold_dtype {
                    let o = c_off; c_off += n;
                    (next.cold_bufs()?, o, cc_row, cp_row)
                } else {
                    let o = h_off; h_off += n;
                    (next.hot_bufs()?, o, hc_row, hs_row)
                };
                let (d_plane, p_plane) = (KV_PAGE_TOKENS * c_row, KV_PAGE_TOKENS * p_row);
                let (dc, dp) = (n * c_row, n * p_row);
                cortex.upload_device_buffer(bufs.0, off * c_row, &payload[..dc])?;
                cortex.upload_device_buffer(bufs.2, off * c_row, &payload[d_plane..d_plane + dc])?;
                cortex.upload_device_buffer(bufs.1, off * p_row, &payload[2 * d_plane..2 * d_plane + dp])?;
                cortex.upload_device_buffer(bufs.3, off * p_row, &payload[2 * d_plane + p_plane..2 * d_plane + p_plane + dp])?;
            }
            next.cold_tokens = cold_toks;
            next.hot_tokens = hot_toks;
            Ok(())
        })();
        if let Err(e) = build_res {
            let _ = next.release(cortex);
            return Err(e);
        }
        let mut prev = core::mem::replace(&mut self.layers[idx], next);
        let _ = prev.release(cortex);
        Ok(())
    }

    pub(super) fn reset(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        let mut first_err = Ok(());
        for l in &mut self.layers {
            if let Err(e) = l.release(cortex) {
                if first_err.is_ok() { first_err = Err(e); }
            }
        }
        first_err
    }

    pub(super) fn release(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        let r0 = self.reset(cortex);
        let r1 = BiphasicLayerGpuState::release_slots(cortex, &mut [
            &mut self.o_cold, &mut self.o_hot, &mut self.m_cold,
            &mut self.l_cold, &mut self.m_hot, &mut self.l_hot,
        ]);
        r0.and(r1)
    }
}
