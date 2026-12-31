// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `256-Token` Progressive Paged KV Pool (`M12`: `RhtInt8` / `F16` / `F32` / `Fp8E4m3`),
//! pure-Rust OCP `FP8 E4M3FN` clamped encode/decode, fused output-gate sigmoid epilogue,
//! `kv_host_kv` zero-copy PCIe host-mapped placement (`X06`), and `DuoAttention` sink+window
//! D2D compaction (pure leaf module: `0` `unsafe`, `0` cyclic crate imports, `0` static prealloc).

use std::collections::HashMap;

use daehan_contract::{
    rht_sign_f32, RHT_EXTREME_EXP_THRESHOLD_F32, RHT_EXTREME_POSTSCALE_F32,
    RHT_EXTREME_PRESCALE_F32, RHT_SUPPORTED_HEAD_DIMS,
};
use daehan_core::hybrid_radix::BlockKey;
use daehan_core::qwen4_policy::f64_to_f16_clamped_bits;
use daehan_core::safetensors::{f16_le_to_f32, fp8_e4m3fn_to_f32};

/// Canonical progressive KV page granularity (`256` tokens per physical block, aligned to
/// Wave 2B `daehan_core::hybrid_radix::RADIX_BLOCK_TOKENS`).
pub const KV_PAGE_TOKENS: usize = 256;
/// Maximum finite magnitude representable in OCP `FP8 E4M3FN` (`0x7E` = `+448.0`, `0xFE` = `-448.0`).
pub const FP8_E4M3_MAX_FINITE: f32 = 448.0;
/// OCP `FP8 E4M3FN` bit pattern for `+448.0`.
pub const FP8_E4M3_POS_MAX_BITS: u8 = 0x7E;
/// OCP `FP8 E4M3FN` bit pattern for `-448.0`.
pub const FP8_E4M3_NEG_MAX_BITS: u8 = 0xFE;

/// Storage precision for [`PagedKvPool`] pages (`M12`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PagedKvDtype {
    F32 = 0,
    F16 = 1,
    #[default]
    RhtInt8 = 2,
    Fp8E4m3 = 3,
}

impl PagedKvDtype {
    #[inline] #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::RhtInt8 => "rht_int8",
            Self::Fp8E4m3 => "fp8_e4m3",
        }
    }

    #[inline] #[must_use]
    pub const fn data_elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::RhtInt8 | Self::Fp8E4m3 => 1,
        }
    }

    #[inline] #[must_use]
    pub const fn token_data_plane_bytes(self, num_kv_heads: usize, head_dim: usize) -> usize {
        num_kv_heads * head_dim * self.data_elem_bytes()
    }

    #[inline] #[must_use]
    pub const fn token_scale_plane_bytes(self, num_kv_heads: usize) -> usize {
        match self {
            Self::RhtInt8 => num_kv_heads * 4,
            Self::F32 | Self::F16 | Self::Fp8E4m3 => 0,
        }
    }

    /// Exact physical byte size of one `256-token` K+V page for a single KV layer.
    #[inline] #[must_use]
    pub const fn page_bytes_per_layer(self, num_kv_heads: usize, head_dim: usize) -> usize {
        2 * KV_PAGE_TOKENS
            * (self.token_data_plane_bytes(num_kv_heads, head_dim)
                + self.token_scale_plane_bytes(num_kv_heads))
    }
}

/// Physical backing placement for [`PagedKvPool`] pages (`X06` `kv_host_kv`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvPlacement {
    #[default]
    DeviceVram = 0,
    HostMappedZeroCopy = 1,
}

/// Opaque handle to a reference-counted `256-token` physical KV page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KvPageId(pub u32);

/// Telemetry emitted by [`PagedKvPool::compact_sink_and_window`] (`DuoAttention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DuoAttentionCompactionReport {
    pub prev_tokens: usize,
    pub retained_tokens: usize,
    pub evicted_middle_tokens: usize,
    pub freed_pages: usize,
    pub freed_bytes: u64,
}

/// Backing memory operations required by [`PagedKvPool`] (implemented for `HotCortexPort` in
/// `hot_kernels/runtime.rs` so `paged_kv.rs` remains a strictly acyclic leaf module).
pub trait PagedKvBackingStore {
    type Error;
    fn alloc_kv_page_buffer(&mut self, byte_len: usize, placement: KvPlacement) -> Result<u32, Self::Error>;
    fn free_kv_page_buffer(&mut self, raw_buf_id: u32) -> Result<(), Self::Error>;
    fn upload_kv_page_bytes(&mut self, raw_buf_id: u32, offset: usize, src: &[u8]) -> Result<(), Self::Error>;
    fn download_kv_page_bytes(&mut self, raw_buf_id: u32, offset: usize, dst: &mut [u8]) -> Result<(), Self::Error>;
    fn invalid_config_error() -> Self::Error;
    fn layer_out_of_range_error(layer_idx: usize, num_layers: usize) -> Self::Error;
}

/// Returns `true` iff `bits` encodes an OCP `FP8 E4M3FN` `NaN` (`0x7F` or `0xFF`).
#[inline] #[must_use]
pub const fn fp8_e4m3_is_nan(bits: u8) -> bool { (bits & 0x7F) == 0x7F }

/// Pure-Rust OCP `FP8 E4M3FN` encoder with fail-closed `NaN -> 0.0` and `±Inf / |x| > 448 -> ±448`
/// saturation clamps (never emits `0x7F`/`0xFF` NaN codes).
#[inline] #[must_use]
pub fn f32_to_fp8_e4m3_clamped(val: f32) -> u8 {
    if val.is_nan() { return 0x00; }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let abs = val.abs();
    if abs == 0.0 { return sign; }
    if !abs.is_finite() || abs >= FP8_E4M3_MAX_FINITE { return sign | FP8_E4M3_POS_MAX_BITS; }
    if abs < (1.0 / 64.0) {
        let scaled = (abs * 512.0).round_ties_even() as u32;
        return if scaled >= 8 { sign | 0x08 } else { sign | (scaled as u8) };
    }
    let bits = abs.to_bits();
    let mut e4 = (((bits >> 23) as i32) - 127) + 7;
    let mant23 = bits & 0x007F_FFFF;
    let (m3_raw, rem) = (mant23 >> 20, mant23 & 0x000F_FFFF);
    let mut m3 = m3_raw + u32::from(rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3_raw & 1) != 0));
    if m3 >= 8 { m3 = 0; e4 += 1; }
    if e4 > 15 || (e4 == 15 && m3 >= 7) { return sign | FP8_E4M3_POS_MAX_BITS; }
    sign | ((e4 as u8) << 3) | (m3 as u8)
}

/// Pure-Rust OCP `FP8 E4M3FN` decoder clamping `0x7F`/`0xFF` NaN encodings fail-closed to `0.0`.
#[inline] #[must_use]
pub fn fp8_e4m3_to_f32_clamped(bits: u8) -> f32 {
    if fp8_e4m3_is_nan(bits) { 0.0 } else { fp8_e4m3fn_to_f32(bits) }
}

#[inline]
fn leaf_sigmoid_f32(x: f32) -> f32 {
    if !x.is_finite() { 0.0 } else { 1.0 / (1.0 + (-x.clamp(-88.0, 88.0)).exp()) }
}

/// Fused attention output-gate epilogue (`attn_out[i] *= sigmoid(gate_logits[i])`).
pub fn apply_attn_output_gate_sigmoid(attn_out: &mut [f32], gate_logits: &[f32]) -> Result<(), &'static str> {
    if attn_out.len() != gate_logits.len() {
        return Err("attn_out and gate_logits length mismatch");
    }
    for (o, &g) in attn_out.iter_mut().zip(gate_logits.iter()) {
        *o = if o.is_finite() && g.is_finite() { *o * leaf_sigmoid_f32(g) } else { 0.0 };
    }
    Ok(())
}

/// Out-of-place fused attention output-gate epilogue (`dst[i] = attn_out[i] * sigmoid(gate[i])`).
pub fn apply_attn_output_gate_sigmoid_into(
    attn_out: &[f32], gate_logits: &[f32], dst: &mut [f32],
) -> Result<(), &'static str> {
    if attn_out.len() != gate_logits.len() || dst.len() != attn_out.len() {
        return Err("attn_out, gate_logits, and dst length mismatch");
    }
    for ((&a, &g), out) in attn_out.iter().zip(gate_logits.iter()).zip(dst.iter_mut()) {
        *out = if a.is_finite() && g.is_finite() { a * leaf_sigmoid_f32(g) } else { 0.0 };
    }
    Ok(())
}

#[inline]
const fn is_supported_rht_dim(d: usize) -> bool {
    let mut i = 0;
    while i < RHT_SUPPORTED_HEAD_DIMS.len() {
        if RHT_SUPPORTED_HEAD_DIMS[i] == d { return true; }
        i += 1;
    }
    false
}

fn leaf_wht_inplace(buf: &mut [f32]) {
    let (n, mut h) = (buf.len(), 1usize);
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let (u, v) = (buf[j], buf[j + h]);
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
}

fn leaf_rht_transform(src: &[f32], dst: &mut [f32], is_inverse: bool) {
    let d = src.len();
    let amax = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let extreme = amax >= RHT_EXTREME_EXP_THRESHOLD_F32;
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    if !is_inverse {
        for i in 0..d {
            let v = if extreme { src[i] * RHT_EXTREME_PRESCALE_F32 } else { src[i] };
            dst[i] = v * rht_sign_f32(i);
        }
        leaf_wht_inplace(&mut dst[..d]);
        for v in &mut dst[..d] {
            let s = *v * inv_sqrt_d;
            *v = if extreme { (s * RHT_EXTREME_POSTSCALE_F32).clamp(-f32::MAX, f32::MAX) } else { s };
        }
    } else {
        for i in 0..d { dst[i] = if extreme { src[i] * RHT_EXTREME_PRESCALE_F32 } else { src[i] }; }
        leaf_wht_inplace(&mut dst[..d]);
        for i in 0..d {
            let s = dst[i] * inv_sqrt_d * rht_sign_f32(i);
            dst[i] = if extreme { (s * RHT_EXTREME_POSTSCALE_F32).clamp(-f32::MAX, f32::MAX) } else { s };
        }
    }
}

#[derive(Debug, Clone)]
struct PagedKvBlock {
    id: KvPageId,
    raw_buf_id: u32,
    byte_len: usize,
    placement: KvPlacement,
    refcount: usize,
    pinned: bool,
    valid_tokens: usize,
    block_key: Option<BlockKey>,
}

/// `256-Token` Progressive Paged KV Pool (`M12` + `X06`): zero static `max_seq_len` VRAM
/// preallocation, page refcounting for Wave 2B prefix sharing, `kv_host_kv` PCIe zero-copy
/// placement, `reset()`, and `DuoAttention` sink+window compaction.
#[derive(Debug)]
pub struct PagedKvPool {
    num_kv_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    dtype: PagedKvDtype,
    placement: KvPlacement,
    page_bytes: usize,
    next_page_id: u32,
    pages: HashMap<KvPageId, PagedKvBlock>,
    layer_page_tables: Vec<Vec<KvPageId>>,
    seq_len: usize,
    allocated_vram_bytes: u64,
    allocated_host_mapped_bytes: u64,
}

impl PagedKvPool {
    /// Create an empty progressive paged KV pool (`0` pages, `0 B` upfront allocation).
    pub fn new(
        num_kv_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: PagedKvDtype,
        placement: KvPlacement,
    ) -> Result<Self, &'static str> {
        if num_kv_layers == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err("PagedKvPool dimensions must be > 0");
        }
        if dtype == PagedKvDtype::RhtInt8 && !is_supported_rht_dim(head_dim) {
            return Err("RhtInt8 requires head_dim in {64, 128, 256, 512}");
        }
        let page_bytes = dtype.page_bytes_per_layer(num_kv_heads, head_dim);
        if page_bytes == 0 {
            return Err("PagedKvPool page_bytes must be > 0");
        }
        Ok(Self {
            num_kv_layers,
            num_kv_heads,
            head_dim,
            dtype,
            placement,
            page_bytes,
            next_page_id: 1,
            pages: HashMap::new(),
            layer_page_tables: vec![Vec::new(); num_kv_layers],
            seq_len: 0,
            allocated_vram_bytes: 0,
            allocated_host_mapped_bytes: 0,
        })
    }

    #[inline] #[must_use] pub const fn num_kv_layers(&self) -> usize { self.num_kv_layers }
    #[inline] #[must_use] pub const fn num_kv_heads(&self) -> usize { self.num_kv_heads }
    #[inline] #[must_use] pub const fn head_dim(&self) -> usize { self.head_dim }
    #[inline] #[must_use] pub const fn dtype(&self) -> PagedKvDtype { self.dtype }
    #[inline] #[must_use] pub const fn placement(&self) -> KvPlacement { self.placement }
    #[inline] #[must_use] pub const fn page_bytes_per_layer(&self) -> usize { self.page_bytes }
    #[inline] #[must_use] pub const fn seq_len(&self) -> usize { self.seq_len }
    #[inline] #[must_use] pub fn allocated_pages(&self) -> usize { self.pages.len() }
    #[inline] #[must_use] pub const fn allocated_vram_bytes(&self) -> u64 { self.allocated_vram_bytes }
    #[inline] #[must_use] pub const fn allocated_host_mapped_bytes(&self) -> u64 { self.allocated_host_mapped_bytes }
    #[inline] #[must_use] pub const fn total_allocated_bytes(&self) -> u64 {
        self.allocated_vram_bytes.saturating_add(self.allocated_host_mapped_bytes)
    }
    #[must_use] pub fn page_refcount(&self, page_id: KvPageId) -> Option<usize> {
        self.pages.get(&page_id).map(|p| p.refcount)
    }
    #[must_use] pub fn page_raw_buffer_id(&self, page_id: KvPageId) -> Option<u32> {
        self.pages.get(&page_id).map(|p| p.raw_buf_id)
    }
    #[must_use] pub fn page_block_key(&self, page_id: KvPageId) -> Option<BlockKey> {
        self.pages.get(&page_id).and_then(|p| p.block_key)
    }
    #[must_use] pub fn layer_page_ids(&self, layer_idx: usize) -> &[KvPageId] {
        self.layer_page_tables.get(layer_idx).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Allocate one `256-token` physical page on `self.placement` (`refcount = 1`).
    pub fn alloc_page<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        layer_idx: usize,
        block_key: Option<BlockKey>,
    ) -> Result<KvPageId, S::Error> {
        if layer_idx >= self.num_kv_layers {
            return Err(S::layer_out_of_range_error(layer_idx, self.num_kv_layers));
        }
        let next_id = self.next_page_id.checked_add(1).ok_or_else(S::invalid_config_error)?;
        let raw_buf_id = store.alloc_kv_page_buffer(self.page_bytes, self.placement)?;
        let page_id = KvPageId(self.next_page_id);
        self.next_page_id = next_id;
        match self.placement {
            KvPlacement::DeviceVram => {
                self.allocated_vram_bytes = self.allocated_vram_bytes.saturating_add(self.page_bytes as u64);
            }
            KvPlacement::HostMappedZeroCopy => {
                self.allocated_host_mapped_bytes =
                    self.allocated_host_mapped_bytes.saturating_add(self.page_bytes as u64);
            }
        }
        self.pages.insert(
            page_id,
            PagedKvBlock {
                id: page_id,
                raw_buf_id,
                byte_len: self.page_bytes,
                placement: self.placement,
                refcount: 1,
                pinned: false,
                valid_tokens: 0,
                block_key,
            },
        );
        Ok(page_id)
    }

    /// Increment reference count on a shared prefix page (`Wave 2B` content-addressed store).
    pub fn inc_ref(&mut self, page_id: KvPageId) -> Result<usize, &'static str> {
        let page = self.pages.get_mut(&page_id).ok_or("unknown KvPageId")?;
        page.refcount = page.refcount.checked_add(1).ok_or("KvPageId refcount overflow")?;
        Ok(page.refcount)
    }

    /// Decrement reference count on `page_id`, freeing backing memory at `0` unless pinned.
    pub fn dec_ref<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        page_id: KvPageId,
    ) -> Result<usize, S::Error> {
        let should_free = {
            let page = self.pages.get_mut(&page_id).ok_or_else(S::invalid_config_error)?;
            page.refcount = page.refcount.saturating_sub(1);
            page.refcount == 0 && !page.pinned
        };
        if should_free {
            self.free_page_now(store, page_id)?;
            Ok(0)
        } else {
            Ok(self.pages.get(&page_id).map(|p| p.refcount).unwrap_or(0))
        }
    }

    /// Pin or unpin a page (pinned pages survive [`Self::reset`] for immutable system-prompt roots).
    pub fn pin_page(&mut self, page_id: KvPageId, pinned: bool) -> Result<(), &'static str> {
        let page = self.pages.get_mut(&page_id).ok_or("unknown KvPageId")?;
        page.pinned = pinned;
        Ok(())
    }

    fn free_page_now<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        page_id: KvPageId,
    ) -> Result<(), S::Error> {
        let Some(page) = self.pages.remove(&page_id) else { return Ok(()); };
        match page.placement {
            KvPlacement::DeviceVram => {
                self.allocated_vram_bytes = self.allocated_vram_bytes.saturating_sub(page.byte_len as u64);
            }
            KvPlacement::HostMappedZeroCopy => {
                self.allocated_host_mapped_bytes =
                    self.allocated_host_mapped_bytes.saturating_sub(page.byte_len as u64);
            }
        }
        store.free_kv_page_buffer(page.raw_buf_id)
    }

    /// Progressively allocate `256-token` pages on demand across all KV layers up to `token_pos`.
    pub fn ensure_capacity_for_token<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        token_pos: usize,
    ) -> Result<(), S::Error> {
        let needed_pages = (token_pos / KV_PAGE_TOKENS) + 1;
        for layer_idx in 0..self.num_kv_layers {
            while self.layer_page_tables[layer_idx].len() < needed_pages {
                let pid = self.alloc_page(store, layer_idx, None)?;
                self.layer_page_tables[layer_idx].push(pid);
            }
        }
        Ok(())
    }

    #[inline]
    fn plane_offsets(&self) -> (usize, usize, usize, usize) {
        let data_plane =
            KV_PAGE_TOKENS * self.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let scale_plane = KV_PAGE_TOKENS * self.dtype.token_scale_plane_bytes(self.num_kv_heads);
        (0, data_plane, 2 * data_plane, 2 * data_plane + scale_plane)
    }

    /// Encode and store one token's `K` and `V` vectors at `(layer_idx, token_pos)`.
    pub fn write_token_kv_f32<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        layer_idx: usize,
        token_pos: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<(), S::Error> {
        if layer_idx >= self.num_kv_layers {
            return Err(S::layer_out_of_range_error(layer_idx, self.num_kv_layers));
        }
        let kv_dim = self.num_kv_heads * self.head_dim;
        if k_f32.len() != kv_dim || v_f32.len() != kv_dim {
            return Err(S::invalid_config_error());
        }
        let (page_slot, row_in_page) = (token_pos / KV_PAGE_TOKENS, token_pos % KV_PAGE_TOKENS);
        while self.layer_page_tables[layer_idx].len() <= page_slot {
            let pid = self.alloc_page(store, layer_idx, None)?;
            self.layer_page_tables[layer_idx].push(pid);
        }
        let pid = self.layer_page_tables[layer_idx][page_slot];
        let buf_id = self.pages.get(&pid).ok_or_else(S::invalid_config_error)?.raw_buf_id;
        let (k_data_base, v_data_base, k_scale_base, v_scale_base) = self.plane_offsets();
        let row_data_bytes = self.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let row_scale_bytes = self.dtype.token_scale_plane_bytes(self.num_kv_heads);
        let (k_bytes, k_scales) = self.encode_kv_row(k_f32);
        let (v_bytes, v_scales) = self.encode_kv_row(v_f32);
        store.upload_kv_page_bytes(buf_id, k_data_base + row_in_page * row_data_bytes, &k_bytes)?;
        store.upload_kv_page_bytes(buf_id, v_data_base + row_in_page * row_data_bytes, &v_bytes)?;
        if !k_scales.is_empty() {
            store.upload_kv_page_bytes(buf_id, k_scale_base + row_in_page * row_scale_bytes, &k_scales)?;
            store.upload_kv_page_bytes(buf_id, v_scale_base + row_in_page * row_scale_bytes, &v_scales)?;
        }
        if let Some(page) = self.pages.get_mut(&pid) {
            page.valid_tokens = page.valid_tokens.max(row_in_page + 1);
        }
        self.seq_len = self.seq_len.max(token_pos + 1);
        Ok(())
    }

    /// Read and decode one token's `K` and `V` vectors from `(layer_idx, token_pos)`.
    pub fn read_token_kv_f32<S: PagedKvBackingStore + ?Sized>(
        &self,
        store: &mut S,
        layer_idx: usize,
        token_pos: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), S::Error> {
        if layer_idx >= self.num_kv_layers {
            return Err(S::layer_out_of_range_error(layer_idx, self.num_kv_layers));
        }
        let kv_dim = self.num_kv_heads * self.head_dim;
        if k_out.len() != kv_dim || v_out.len() != kv_dim {
            return Err(S::invalid_config_error());
        }
        let (page_slot, row_in_page) = (token_pos / KV_PAGE_TOKENS, token_pos % KV_PAGE_TOKENS);
        let &pid = self.layer_page_tables[layer_idx]
            .get(page_slot)
            .ok_or_else(S::invalid_config_error)?;
        let buf_id = self.pages.get(&pid).ok_or_else(S::invalid_config_error)?.raw_buf_id;
        let (k_data_base, v_data_base, k_scale_base, v_scale_base) = self.plane_offsets();
        let row_data_bytes = self.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let row_scale_bytes = self.dtype.token_scale_plane_bytes(self.num_kv_heads);
        let (mut k_raw, mut v_raw) = (vec![0u8; row_data_bytes], vec![0u8; row_data_bytes]);
        store.download_kv_page_bytes(buf_id, k_data_base + row_in_page * row_data_bytes, &mut k_raw)?;
        store.download_kv_page_bytes(buf_id, v_data_base + row_in_page * row_data_bytes, &mut v_raw)?;
        let (mut ks_raw, mut vs_raw) = (vec![0u8; row_scale_bytes], vec![0u8; row_scale_bytes]);
        if row_scale_bytes > 0 {
            store.download_kv_page_bytes(buf_id, k_scale_base + row_in_page * row_scale_bytes, &mut ks_raw)?;
            store.download_kv_page_bytes(buf_id, v_scale_base + row_in_page * row_scale_bytes, &mut vs_raw)?;
        }
        self.decode_kv_row(&k_raw, &ks_raw, k_out);
        self.decode_kv_row(&v_raw, &vs_raw, v_out);
        Ok(())
    }

    /// Causal GQA attention over paged KV blocks `0..self.seq_len` + optional fused gate epilogue.
    pub fn attend_step_f32<S: PagedKvBackingStore + ?Sized>(
        &self,
        store: &mut S,
        layer_idx: usize,
        q_f32: &[f32],
        gate_logits: Option<&[f32]>,
        num_q_heads: usize,
        out_f32: &mut [f32],
    ) -> Result<(), S::Error> {
        if num_q_heads == 0 || num_q_heads % self.num_kv_heads != 0 {
            return Err(S::invalid_config_error());
        }
        let q_dim = num_q_heads * self.head_dim;
        if q_f32.len() != q_dim || out_f32.len() != q_dim || gate_logits.is_some_and(|g| g.len() != q_dim) {
            return Err(S::invalid_config_error());
        }
        out_f32.fill(0.0);
        if self.seq_len == 0 {
            return Ok(());
        }
        let kv_dim = self.num_kv_heads * self.head_dim;
        let (mut all_k, mut all_v) = (vec![0.0f32; self.seq_len * kv_dim], vec![0.0f32; self.seq_len * kv_dim]);
        for t in 0..self.seq_len {
            let off = t * kv_dim;
            self.read_token_kv_f32(store, layer_idx, t, &mut all_k[off..off + kv_dim], &mut all_v[off..off + kv_dim])?;
        }
        let group_size = num_q_heads / self.num_kv_heads;
        let inv_sqrt_d = 1.0f32 / (self.head_dim as f32).sqrt();
        let mut scores = vec![0.0f32; self.seq_len];
        for qh in 0..num_q_heads {
            let kvh = qh / group_size;
            let q_slice = &q_f32[qh * self.head_dim..(qh + 1) * self.head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..self.seq_len {
                let k_off = t * kv_dim + kvh * self.head_dim;
                let mut dot = 0.0f32;
                for d in 0..self.head_dim { dot += q_slice[d] * all_k[k_off + d]; }
                let s = dot * inv_sqrt_d;
                scores[t] = s;
                if s > max_s { max_s = s; }
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                let e = (*s - max_s).exp();
                *s = e;
                sum_e += e;
            }
            let inv_sum = if sum_e > 0.0 && sum_e.is_finite() { 1.0 / sum_e } else { 0.0 };
            let out_slice = &mut out_f32[qh * self.head_dim..(qh + 1) * self.head_dim];
            for (t, &w) in scores.iter().enumerate() {
                let p = w * inv_sum;
                let v_off = t * kv_dim + kvh * self.head_dim;
                for d in 0..self.head_dim { out_slice[d] += p * all_v[v_off + d]; }
            }
        }
        if let Some(g) = gate_logits {
            apply_attn_output_gate_sigmoid(out_f32, g).map_err(|_| S::invalid_config_error())?;
        }
        Ok(())
    }

    /// `DuoAttention` sink + sliding-window compaction (`X06`): preserves exact `sink` and
    /// `window` rows bit-for-bit, frees middle pages immediately, and leaves `DeltaNet`/`KDA`
    /// recurrent states 100% untouched.
    pub fn compact_sink_and_window<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        sink_tokens: usize,
        window_tokens: usize,
    ) -> Result<DuoAttentionCompactionReport, S::Error> {
        let prev_tokens = self.seq_len;
        let keep_total = sink_tokens.saturating_add(window_tokens);
        if keep_total == 0 { return Err(S::invalid_config_error()); }
        if prev_tokens <= keep_total {
            return Ok(DuoAttentionCompactionReport {
                prev_tokens,
                retained_tokens: prev_tokens,
                evicted_middle_tokens: 0,
                freed_pages: 0,
                freed_bytes: 0,
            });
        }
        let window_start = prev_tokens - window_tokens;
        let kept_pages = keep_total.div_ceil(KV_PAGE_TOKENS);
        let (k_data_base, v_data_base, k_scale_base, v_scale_base) = self.plane_offsets();
        let row_data_bytes = self.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let row_scale_bytes = self.dtype.token_scale_plane_bytes(self.num_kv_heads);
        let (before_bytes, before_pages) = (self.total_allocated_bytes(), self.pages.len());
        let (mut k_tmp, mut v_tmp) = (vec![0u8; row_data_bytes], vec![0u8; row_data_bytes]);
        let (mut ks_tmp, mut vs_tmp) = (vec![0u8; row_scale_bytes], vec![0u8; row_scale_bytes]);

        for layer_idx in 0..self.num_kv_layers {
            let old_table = self.layer_page_tables[layer_idx].clone();
            if old_table.is_empty() { continue; }
            let mut new_table = Vec::with_capacity(kept_pages);
            for _ in 0..kept_pages { new_table.push(self.alloc_page(store, layer_idx, None)?); }
            for dst_tok in 0..keep_total {
                let src_tok = if dst_tok < sink_tokens { dst_tok } else { window_start + (dst_tok - sink_tokens) };
                let src_pid = old_table[src_tok / KV_PAGE_TOKENS];
                let dst_pid = new_table[dst_tok / KV_PAGE_TOKENS];
                let (src_row, dst_row) = (src_tok % KV_PAGE_TOKENS, dst_tok % KV_PAGE_TOKENS);
                let src_buf = self.pages.get(&src_pid).ok_or_else(S::invalid_config_error)?.raw_buf_id;
                let dst_buf = self.pages.get(&dst_pid).ok_or_else(S::invalid_config_error)?.raw_buf_id;
                store.download_kv_page_bytes(src_buf, k_data_base + src_row * row_data_bytes, &mut k_tmp)?;
                store.download_kv_page_bytes(src_buf, v_data_base + src_row * row_data_bytes, &mut v_tmp)?;
                store.upload_kv_page_bytes(dst_buf, k_data_base + dst_row * row_data_bytes, &k_tmp)?;
                store.upload_kv_page_bytes(dst_buf, v_data_base + dst_row * row_data_bytes, &v_tmp)?;
                if row_scale_bytes > 0 {
                    store.download_kv_page_bytes(src_buf, k_scale_base + src_row * row_scale_bytes, &mut ks_tmp)?;
                    store.download_kv_page_bytes(src_buf, v_scale_base + src_row * row_scale_bytes, &mut vs_tmp)?;
                    store.upload_kv_page_bytes(dst_buf, k_scale_base + dst_row * row_scale_bytes, &ks_tmp)?;
                    store.upload_kv_page_bytes(dst_buf, v_scale_base + dst_row * row_scale_bytes, &vs_tmp)?;
                }
                if let Some(page) = self.pages.get_mut(&dst_pid) {
                    page.valid_tokens = page.valid_tokens.max(dst_row + 1);
                }
            }
            self.layer_page_tables[layer_idx] = new_table;
            for old_pid in old_table { let _ = self.dec_ref(store, old_pid)?; }
        }
        self.seq_len = keep_total;
        Ok(DuoAttentionCompactionReport {
            prev_tokens,
            retained_tokens: keep_total,
            evicted_middle_tokens: prev_tokens.saturating_sub(keep_total),
            freed_pages: before_pages.saturating_sub(self.pages.len()),
            freed_bytes: before_bytes.saturating_sub(self.total_allocated_bytes()),
        })
    }

    /// Release all unpinned pages immediately (pinned root pages survive).
    pub fn reset<S: PagedKvBackingStore + ?Sized>(&mut self, store: &mut S) -> Result<usize, S::Error> {
        let before = self.pages.len();
        let mut to_release = Vec::new();
        for table in &mut self.layer_page_tables { to_release.extend(table.drain(..)); }
        for pid in to_release { let _ = self.dec_ref(store, pid)?; }
        let orphans: Vec<KvPageId> = self.pages.values().filter(|p| !p.pinned && p.refcount == 0).map(|p| p.id).collect();
        for pid in orphans { self.free_page_now(store, pid)?; }
        self.seq_len = 0;
        Ok(before.saturating_sub(self.pages.len()))
    }

    /// Force-unpin and release every physical page.
    pub fn release_all<S: PagedKvBackingStore + ?Sized>(&mut self, store: &mut S) -> Result<usize, S::Error> {
        let before = self.pages.len();
        for table in &mut self.layer_page_tables { table.clear(); }
        let all_ids: Vec<KvPageId> = self.pages.keys().copied().collect();
        for pid in all_ids { self.free_page_now(store, pid)?; }
        self.seq_len = 0;
        Ok(before)
    }

    fn encode_kv_row(&self, vals: &[f32]) -> (Vec<u8>, Vec<u8>) {
        match self.dtype {
            PagedKvDtype::F32 => {
                let mut out = Vec::with_capacity(vals.len() * 4);
                for &v in vals { out.extend_from_slice(&v.to_le_bytes()); }
                (out, Vec::new())
            }
            PagedKvDtype::F16 => {
                let mut out = Vec::with_capacity(vals.len() * 2);
                for &v in vals { out.extend_from_slice(&f64_to_f16_clamped_bits(f64::from(v)).to_le_bytes()); }
                (out, Vec::new())
            }
            PagedKvDtype::Fp8E4m3 => (vals.iter().map(|&v| f32_to_fp8_e4m3_clamped(v)).collect(), Vec::new()),
            PagedKvDtype::RhtInt8 => {
                let (mut codes, mut scales) = (vec![0u8; vals.len()], vec![0u8; self.num_kv_heads * 4]);
                let mut rot = vec![0.0f32; self.head_dim];
                for h in 0..self.num_kv_heads {
                    let h_off = h * self.head_dim;
                    leaf_rht_transform(&vals[h_off..h_off + self.head_dim], &mut rot, false);
                    let amax = rot.iter().fold(0.0f32, |a, &x| if x.is_finite() { a.max(x.abs()) } else { a });
                    let scale = if amax > 0.0 && amax.is_finite() { amax / 127.0 } else { 0.0 };
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    for d in 0..self.head_dim {
                        let q = if rot[d].is_finite() { (rot[d] * inv).round().clamp(-127.0, 127.0) as i8 } else { 0 };
                        codes[h_off + d] = q as u8;
                    }
                    scales[h * 4..h * 4 + 4].copy_from_slice(&scale.to_le_bytes());
                }
                (codes, scales)
            }
        }
    }

    fn decode_kv_row(&self, raw: &[u8], scale_raw: &[u8], out: &mut [f32]) {
        match self.dtype {
            PagedKvDtype::F32 => {
                for (c, dst) in raw.chunks_exact(4).zip(out.iter_mut()) {
                    *dst = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            PagedKvDtype::F16 => {
                for (c, dst) in raw.chunks_exact(2).zip(out.iter_mut()) { *dst = f16_le_to_f32([c[0], c[1]]); }
            }
            PagedKvDtype::Fp8E4m3 => {
                for (&b, dst) in raw.iter().zip(out.iter_mut()) { *dst = fp8_e4m3_to_f32_clamped(b); }
            }
            PagedKvDtype::RhtInt8 => {
                let mut rot = vec![0.0f32; self.head_dim];
                for h in 0..self.num_kv_heads {
                    let h_off = h * self.head_dim;
                    let sc = f32::from_le_bytes([scale_raw[h * 4], scale_raw[h * 4 + 1], scale_raw[h * 4 + 2], scale_raw[h * 4 + 3]]);
                    let eff = if sc.is_finite() && sc >= 0.0 { sc } else { 0.0 };
                    for d in 0..self.head_dim { rot[d] = f32::from(raw[h_off + d] as i8) * eff; }
                    leaf_rht_transform(&rot, &mut out[h_off..h_off + self.head_dim], true);
                }
            }
        }
    }
}
