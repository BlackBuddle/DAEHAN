// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `256-Token` Progressive Paged KV Pool (`M12`: `RhtInt8` / `F16` / `F32` / `Fp8E4m3`),
//! pure-Rust OCP `FP8 E4M3FN` clamped encode/decode, fused output-gate sigmoid epilogue,
//! `kv_host_kv` zero-copy PCIe host-mapped placement (`X06`), and `DuoAttention` sink+window
//! D2D compaction (pure leaf module: `0` `unsafe`, `0` cyclic crate imports, `0` static prealloc).

use std::collections::HashMap;

use super::biphasic_kv::{
    lowbit_row_code_bytes, lowbit_row_param_bytes, lowbit_row_param_f32_count,
    pack_lowbit_group32_f32, unpack_lowbit_group32_f32, BIPHASIC_GROUP_SIZE,
};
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

/// Storage precision for [`PagedKvPool`] pages (`M12` + `R2` biphasic `2~4bit`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PagedKvDtype {
    F32 = 0,
    F16 = 1,
    #[default]
    RhtInt8 = 2,
    Fp8E4m3 = 3,
    PackedQ2 = 4,
    PackedQ3 = 5,
    PackedQ4 = 6,
}

impl PagedKvDtype {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::RhtInt8),
            3 => Some(Self::Fp8E4m3),
            4 => Some(Self::PackedQ2),
            5 => Some(Self::PackedQ3),
            6 => Some(Self::PackedQ4),
            _ => None,
        }
    }

    #[inline] #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::RhtInt8 => "rht_int8",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::PackedQ2 => "packed_q2",
            Self::PackedQ3 => "packed_q3",
            Self::PackedQ4 => "packed_q4",
        }
    }

    #[inline] #[must_use]
    pub const fn cold_bits(self) -> Option<u8> {
        match self {
            Self::PackedQ2 => Some(2),
            Self::PackedQ3 => Some(3),
            Self::PackedQ4 => Some(4),
            Self::F32 | Self::F16 | Self::RhtInt8 | Self::Fp8E4m3 => None,
        }
    }

    #[inline] #[must_use]
    pub const fn is_packed_lowbit(self) -> bool {
        matches!(self, Self::PackedQ2 | Self::PackedQ3 | Self::PackedQ4)
    }

    #[inline] #[must_use]
    pub const fn data_elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::RhtInt8 | Self::Fp8E4m3 | Self::PackedQ2 | Self::PackedQ3 | Self::PackedQ4 => 1,
        }
    }

    #[inline] #[must_use]
    pub const fn token_data_plane_bytes(self, num_kv_heads: usize, head_dim: usize) -> usize {
        match self {
            Self::PackedQ2 => num_kv_heads * lowbit_row_code_bytes(head_dim, 2),
            Self::PackedQ3 => num_kv_heads * lowbit_row_code_bytes(head_dim, 3),
            Self::PackedQ4 => num_kv_heads * lowbit_row_code_bytes(head_dim, 4),
            Self::F32 | Self::F16 | Self::RhtInt8 | Self::Fp8E4m3 => {
                num_kv_heads * head_dim * self.data_elem_bytes()
            }
        }
    }

    #[inline] #[must_use]
    pub const fn token_scale_plane_bytes(self, num_kv_heads: usize) -> usize {
        match self {
            Self::RhtInt8 => num_kv_heads * 4,
            Self::F32 | Self::F16 | Self::Fp8E4m3 | Self::PackedQ2 | Self::PackedQ3 | Self::PackedQ4 => 0,
        }
    }

    #[inline] #[must_use]
    pub const fn token_param_plane_bytes(self, num_kv_heads: usize, head_dim: usize) -> usize {
        match self {
            Self::RhtInt8 => num_kv_heads * 4,
            Self::PackedQ2 | Self::PackedQ3 | Self::PackedQ4 => {
                num_kv_heads * lowbit_row_param_bytes(head_dim)
            }
            Self::F32 | Self::F16 | Self::Fp8E4m3 => 0,
        }
    }

    /// Exact physical byte size of one `256-token` K+V page for a single KV layer.
    #[inline] #[must_use]
    pub const fn page_bytes_per_layer(self, num_kv_heads: usize, head_dim: usize) -> usize {
        2 * KV_PAGE_TOKENS
            * (self.token_data_plane_bytes(num_kv_heads, head_dim)
                + self.token_param_plane_bytes(num_kv_heads, head_dim))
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

/// Telemetry emitted by [`PagedKvPool::demote_cold_pages_biphasic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BiphasicDemotionReport {
    pub demoted_pages: usize,
    pub cow_cloned_pages: usize,
    pub skipped_pinned_pages: usize,
    pub cold_pages_total: usize,
    pub hot_pages_total: usize,
    pub saved_bytes: u64,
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
    dtype: PagedKvDtype,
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
        if dtype.is_packed_lowbit() && !head_dim.is_multiple_of(BIPHASIC_GROUP_SIZE) {
            return Err("PackedQ2/Q3/Q4 requires head_dim % 32 == 0");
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
    #[must_use] pub fn page_dtype(&self, page_id: KvPageId) -> Option<PagedKvDtype> {
        self.pages.get(&page_id).map(|p| p.dtype)
    }
    #[must_use] pub fn page_valid_tokens(&self, page_id: KvPageId) -> Option<usize> {
        self.pages.get(&page_id).map(|p| p.valid_tokens)
    }
    #[must_use] pub fn layer_page_ids(&self, layer_idx: usize) -> &[KvPageId] {
        self.layer_page_tables.get(layer_idx).map(Vec::as_slice).unwrap_or(&[])
    }
    #[must_use] pub fn cold_page_count(&self, layer_idx: usize) -> usize {
        self.layer_page_ids(layer_idx)
            .iter()
            .filter(|pid| self.pages.get(pid).is_some_and(|p| p.dtype.is_packed_lowbit()))
            .count()
    }
    #[must_use] pub fn hot_page_count(&self, layer_idx: usize) -> usize {
        self.layer_page_ids(layer_idx)
            .iter()
            .filter(|pid| self.pages.get(pid).is_some_and(|p| !p.dtype.is_packed_lowbit()))
            .count()
    }

    /// Allocate one `256-token` physical page of `self.dtype` on `self.placement` (`refcount = 1`).
    pub fn alloc_page<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        layer_idx: usize,
        block_key: Option<BlockKey>,
    ) -> Result<KvPageId, S::Error> {
        self.alloc_page_with_dtype(store, layer_idx, self.dtype, block_key)
    }

    /// Allocate one `256-token` physical page with an explicit `dtype` on `self.placement`.
    pub fn alloc_page_with_dtype<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        layer_idx: usize,
        dtype: PagedKvDtype,
        block_key: Option<BlockKey>,
    ) -> Result<KvPageId, S::Error> {
        if layer_idx >= self.num_kv_layers {
            return Err(S::layer_out_of_range_error(layer_idx, self.num_kv_layers));
        }
        if dtype == PagedKvDtype::RhtInt8 && !is_supported_rht_dim(self.head_dim) {
            return Err(S::invalid_config_error());
        }
        if dtype.is_packed_lowbit() && !self.head_dim.is_multiple_of(BIPHASIC_GROUP_SIZE) {
            return Err(S::invalid_config_error());
        }
        let page_bytes = dtype.page_bytes_per_layer(self.num_kv_heads, self.head_dim);
        if page_bytes == 0 {
            return Err(S::invalid_config_error());
        }
        let next_id = self.next_page_id.checked_add(1).ok_or_else(S::invalid_config_error)?;
        let raw_buf_id = store.alloc_kv_page_buffer(page_bytes, self.placement)?;
        let page_id = KvPageId(self.next_page_id);
        self.next_page_id = next_id;
        match self.placement {
            KvPlacement::DeviceVram => {
                self.allocated_vram_bytes = self.allocated_vram_bytes.saturating_add(page_bytes as u64);
            }
            KvPlacement::HostMappedZeroCopy => {
                self.allocated_host_mapped_bytes =
                    self.allocated_host_mapped_bytes.saturating_add(page_bytes as u64);
            }
        }
        self.pages.insert(
            page_id,
            PagedKvBlock {
                id: page_id,
                raw_buf_id,
                dtype,
                byte_len: page_bytes,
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
    fn plane_offsets_for(&self, dtype: PagedKvDtype) -> (usize, usize, usize, usize) {
        let data_plane =
            KV_PAGE_TOKENS * dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let param_plane =
            KV_PAGE_TOKENS * dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
        (0, data_plane, 2 * data_plane, 2 * data_plane + param_plane)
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
        let pid = self.ensure_writable_hot_page(store, layer_idx, page_slot)?;
        let (buf_id, page_dtype) = {
            let p = self.pages.get(&pid).ok_or_else(S::invalid_config_error)?;
            (p.raw_buf_id, p.dtype)
        };
        let (k_data_base, v_data_base, k_param_base, v_param_base) =
            self.plane_offsets_for(page_dtype);
        let row_data_bytes = page_dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let row_param_bytes = page_dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
        let (k_bytes, k_params) = self
            .encode_kv_row_for(page_dtype, k_f32)
            .map_err(|()| S::invalid_config_error())?;
        let (v_bytes, v_params) = self
            .encode_kv_row_for(page_dtype, v_f32)
            .map_err(|()| S::invalid_config_error())?;
        store.upload_kv_page_bytes(buf_id, k_data_base + row_in_page * row_data_bytes, &k_bytes)?;
        store.upload_kv_page_bytes(buf_id, v_data_base + row_in_page * row_data_bytes, &v_bytes)?;
        if !k_params.is_empty() {
            store.upload_kv_page_bytes(buf_id, k_param_base + row_in_page * row_param_bytes, &k_params)?;
            store.upload_kv_page_bytes(buf_id, v_param_base + row_in_page * row_param_bytes, &v_params)?;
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
        let (buf_id, page_dtype) = {
            let p = self.pages.get(&pid).ok_or_else(S::invalid_config_error)?;
            (p.raw_buf_id, p.dtype)
        };
        let (k_data_base, v_data_base, k_param_base, v_param_base) =
            self.plane_offsets_for(page_dtype);
        let row_data_bytes = page_dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let row_param_bytes = page_dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
        let (mut k_raw, mut v_raw) = (vec![0u8; row_data_bytes], vec![0u8; row_data_bytes]);
        store.download_kv_page_bytes(buf_id, k_data_base + row_in_page * row_data_bytes, &mut k_raw)?;
        store.download_kv_page_bytes(buf_id, v_data_base + row_in_page * row_data_bytes, &mut v_raw)?;
        let (mut kp_raw, mut vp_raw) = (vec![0u8; row_param_bytes], vec![0u8; row_param_bytes]);
        if row_param_bytes > 0 {
            store.download_kv_page_bytes(buf_id, k_param_base + row_in_page * row_param_bytes, &mut kp_raw)?;
            store.download_kv_page_bytes(buf_id, v_param_base + row_in_page * row_param_bytes, &mut vp_raw)?;
        }
        self.decode_kv_row_for(page_dtype, &k_raw, &kp_raw, k_out)
            .map_err(|()| S::invalid_config_error())?;
        self.decode_kv_row_for(page_dtype, &v_raw, &vp_raw, v_out)
            .map_err(|()| S::invalid_config_error())?;
        Ok(())
    }

    /// Ensure `(layer_idx, page_slot)` is uniquely owned (`refcount == 1`) and stored in hot
    /// `self.dtype` (re-promoting demoted low-bit pages to `self.dtype` and CoW-cloning shared
    /// pages before mutation).
    fn ensure_writable_hot_page<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        layer_idx: usize,
        page_slot: usize,
    ) -> Result<KvPageId, S::Error> {
        let pid = self.layer_page_tables[layer_idx][page_slot];
        let page_snap = self.pages.get(&pid).cloned().ok_or_else(S::invalid_config_error)?;
        let needs_promote = page_snap.dtype.is_packed_lowbit() && page_snap.dtype != self.dtype;
        let needs_cow = page_snap.refcount > 1;
        if !needs_promote && !needs_cow {
            return Ok(pid);
        }
        let target_dtype = if needs_promote { self.dtype } else { page_snap.dtype };
        let new_len = target_dtype.page_bytes_per_layer(self.num_kv_heads, self.head_dim);
        let new_buf_id = store.alloc_kv_page_buffer(new_len, self.placement)?;
        let copy_res: Result<(), S::Error> = if !needs_promote {
            let mut raw = vec![0u8; page_snap.byte_len];
            store.download_kv_page_bytes(page_snap.raw_buf_id, 0, &mut raw)?;
            store.upload_kv_page_bytes(new_buf_id, 0, &raw)
        } else {
            let valid_rows = page_snap.valid_tokens.min(KV_PAGE_TOKENS);
            let (sk_b, sv_b, skp_b, svp_b) = self.plane_offsets_for(page_snap.dtype);
            let (dk_b, dv_b, dkp_b, dvp_b) = self.plane_offsets_for(target_dtype);
            let s_db = page_snap.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
            let s_pb = page_snap.dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
            let d_db = target_dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
            let d_pb = target_dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
            let kv_dim = self.num_kv_heads * self.head_dim;
            let (mut sk_raw, mut sv_raw) = (vec![0u8; s_db], vec![0u8; s_db]);
            let (mut skp_raw, mut svp_raw) = (vec![0u8; s_pb], vec![0u8; s_pb]);
            let (mut k_f32, mut v_f32) = (vec![0.0f32; kv_dim], vec![0.0f32; kv_dim]);
            (|| -> Result<(), S::Error> {
                for row in 0..valid_rows {
                    store.download_kv_page_bytes(page_snap.raw_buf_id, sk_b + row * s_db, &mut sk_raw)?;
                    store.download_kv_page_bytes(page_snap.raw_buf_id, sv_b + row * s_db, &mut sv_raw)?;
                    if s_pb > 0 {
                        store.download_kv_page_bytes(page_snap.raw_buf_id, skp_b + row * s_pb, &mut skp_raw)?;
                        store.download_kv_page_bytes(page_snap.raw_buf_id, svp_b + row * s_pb, &mut svp_raw)?;
                    }
                    self.decode_kv_row_for(page_snap.dtype, &sk_raw, &skp_raw, &mut k_f32)
                        .map_err(|()| S::invalid_config_error())?;
                    self.decode_kv_row_for(page_snap.dtype, &sv_raw, &svp_raw, &mut v_f32)
                        .map_err(|()| S::invalid_config_error())?;
                    let (dk_bytes, dk_params) = self
                        .encode_kv_row_for(target_dtype, &k_f32)
                        .map_err(|()| S::invalid_config_error())?;
                    let (dv_bytes, dv_params) = self
                        .encode_kv_row_for(target_dtype, &v_f32)
                        .map_err(|()| S::invalid_config_error())?;
                    store.upload_kv_page_bytes(new_buf_id, dk_b + row * d_db, &dk_bytes)?;
                    store.upload_kv_page_bytes(new_buf_id, dv_b + row * d_db, &dv_bytes)?;
                    if d_pb > 0 {
                        store.upload_kv_page_bytes(new_buf_id, dkp_b + row * d_pb, &dk_params)?;
                        store.upload_kv_page_bytes(new_buf_id, dvp_b + row * d_pb, &dv_params)?;
                    }
                }
                Ok(())
            })()
        };
        if let Err(e) = copy_res {
            let _ = store.free_kv_page_buffer(new_buf_id);
            return Err(e);
        }
        if needs_cow {
            let next_id = self.next_page_id.checked_add(1).ok_or_else(|| {
                let _ = store.free_kv_page_buffer(new_buf_id);
                S::invalid_config_error()
            })?;
            let new_pid = KvPageId(self.next_page_id);
            self.next_page_id = next_id;
            match self.placement {
                KvPlacement::DeviceVram => {
                    self.allocated_vram_bytes = self.allocated_vram_bytes.saturating_add(new_len as u64);
                }
                KvPlacement::HostMappedZeroCopy => {
                    self.allocated_host_mapped_bytes =
                        self.allocated_host_mapped_bytes.saturating_add(new_len as u64);
                }
            }
            self.pages.insert(
                new_pid,
                PagedKvBlock {
                    id: new_pid,
                    raw_buf_id: new_buf_id,
                    dtype: target_dtype,
                    byte_len: new_len,
                    placement: self.placement,
                    refcount: 1,
                    pinned: false,
                    valid_tokens: page_snap.valid_tokens,
                    block_key: None,
                },
            );
            self.layer_page_tables[layer_idx][page_slot] = new_pid;
            let _ = self.dec_ref(store, pid)?;
            Ok(new_pid)
        } else {
            let old_buf = page_snap.raw_buf_id;
            let old_len = page_snap.byte_len;
            if let Some(p) = self.pages.get_mut(&pid) {
                p.raw_buf_id = new_buf_id;
                p.dtype = target_dtype;
                p.byte_len = new_len;
                p.block_key = None;
            }
            match page_snap.placement {
                KvPlacement::DeviceVram => {
                    self.allocated_vram_bytes = self
                        .allocated_vram_bytes
                        .saturating_sub(old_len as u64)
                        .saturating_add(new_len as u64);
                }
                KvPlacement::HostMappedZeroCopy => {
                    self.allocated_host_mapped_bytes = self
                        .allocated_host_mapped_bytes
                        .saturating_sub(old_len as u64)
                        .saturating_add(new_len as u64);
                }
            }
            store.free_kv_page_buffer(old_buf)?;
            Ok(pid)
        }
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

    /// Demote complete cold `256`-token pages to `cold_dtype` (`PackedQ2/Q3/Q4`), preserving
    /// Page `0` when `sink_tokens > 0`, keeping any page overlapping `[hot_start .. seq_len)` hot
    /// (straddling window boundary rule), skipping `pinned` pages, and CoW-cloning `refcount > 1`.
    pub fn demote_cold_pages_biphasic<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        sink_tokens: usize,
        hot_window_tokens: usize,
        cold_dtype: PagedKvDtype,
    ) -> Result<BiphasicDemotionReport, S::Error> {
        if !cold_dtype.is_packed_lowbit() || !self.head_dim.is_multiple_of(BIPHASIC_GROUP_SIZE) {
            return Err(S::invalid_config_error());
        }
        let before_bytes = self.total_allocated_bytes();
        let hot_start = self.seq_len.saturating_sub(hot_window_tokens);
        let cold_start_page = usize::from(sink_tokens > 0);
        let cold_end_page = (hot_start / KV_PAGE_TOKENS).min(self.seq_len / KV_PAGE_TOKENS);
        let kv_dim = self.num_kv_heads * self.head_dim;
        let cold_page_bytes = cold_dtype.page_bytes_per_layer(self.num_kv_heads, self.head_dim);
        let (ck_base, cv_base, ckp_base, cvp_base) = self.plane_offsets_for(cold_dtype);
        let c_data_bytes = cold_dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let c_param_bytes = cold_dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);

        let mut report = BiphasicDemotionReport::default();
        let mut k_f32 = vec![0.0f32; kv_dim];
        let mut v_f32 = vec![0.0f32; kv_dim];

        for layer_idx in 0..self.num_kv_layers {
            let num_pages = self.layer_page_tables[layer_idx].len();
            for page_idx in 0..num_pages {
                let pid = self.layer_page_tables[layer_idx][page_idx];
                let Some(page_snap) = self.pages.get(&pid).cloned() else {
                    continue;
                };
                if page_snap.dtype == cold_dtype || page_snap.dtype.is_packed_lowbit() {
                    report.cold_pages_total += 1;
                    continue;
                }
                let in_cold_range = page_idx >= cold_start_page
                    && page_idx < cold_end_page
                    && (page_idx + 1) * KV_PAGE_TOKENS <= self.seq_len;
                if !in_cold_range {
                    report.hot_pages_total += 1;
                    continue;
                }
                if page_snap.pinned {
                    report.skipped_pinned_pages += 1;
                    report.hot_pages_total += 1;
                    continue;
                }

                let valid_rows = page_snap.valid_tokens.min(KV_PAGE_TOKENS);
                let new_buf_id = store.alloc_kv_page_buffer(cold_page_bytes, self.placement)?;
                let (sk_base, sv_base, skp_base, svp_base) =
                    self.plane_offsets_for(page_snap.dtype);
                let s_data_bytes =
                    page_snap.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
                let s_param_bytes =
                    page_snap.dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
                let (mut sk_raw, mut sv_raw) = (vec![0u8; s_data_bytes], vec![0u8; s_data_bytes]);
                let (mut skp_raw, mut svp_raw) = (vec![0u8; s_param_bytes], vec![0u8; s_param_bytes]);

                for row in 0..valid_rows {
                    if let Err(e) = (|| -> Result<(), S::Error> {
                        store.download_kv_page_bytes(
                            page_snap.raw_buf_id,
                            sk_base + row * s_data_bytes,
                            &mut sk_raw,
                        )?;
                        store.download_kv_page_bytes(
                            page_snap.raw_buf_id,
                            sv_base + row * s_data_bytes,
                            &mut sv_raw,
                        )?;
                        if s_param_bytes > 0 {
                            store.download_kv_page_bytes(
                                page_snap.raw_buf_id,
                                skp_base + row * s_param_bytes,
                                &mut skp_raw,
                            )?;
                            store.download_kv_page_bytes(
                                page_snap.raw_buf_id,
                                svp_base + row * s_param_bytes,
                                &mut svp_raw,
                            )?;
                        }
                        self.decode_kv_row_for(page_snap.dtype, &sk_raw, &skp_raw, &mut k_f32)
                            .map_err(|()| S::invalid_config_error())?;
                        self.decode_kv_row_for(page_snap.dtype, &sv_raw, &svp_raw, &mut v_f32)
                            .map_err(|()| S::invalid_config_error())?;
                        let (ck_bytes, ck_params) = self
                            .encode_kv_row_for(cold_dtype, &k_f32)
                            .map_err(|()| S::invalid_config_error())?;
                        let (cv_bytes, cv_params) = self
                            .encode_kv_row_for(cold_dtype, &v_f32)
                            .map_err(|()| S::invalid_config_error())?;
                        store.upload_kv_page_bytes(
                            new_buf_id,
                            ck_base + row * c_data_bytes,
                            &ck_bytes,
                        )?;
                        store.upload_kv_page_bytes(
                            new_buf_id,
                            cv_base + row * c_data_bytes,
                            &cv_bytes,
                        )?;
                        if c_param_bytes > 0 {
                            store.upload_kv_page_bytes(
                                new_buf_id,
                                ckp_base + row * c_param_bytes,
                                &ck_params,
                            )?;
                            store.upload_kv_page_bytes(
                                new_buf_id,
                                cvp_base + row * c_param_bytes,
                                &cv_params,
                            )?;
                        }
                        Ok(())
                    })() {
                        let _ = store.free_kv_page_buffer(new_buf_id);
                        return Err(e);
                    }
                }

                if page_snap.refcount > 1 {
                    let next_id = self.next_page_id.checked_add(1).ok_or_else(|| {
                        let _ = store.free_kv_page_buffer(new_buf_id);
                        S::invalid_config_error()
                    })?;
                    let new_pid = KvPageId(self.next_page_id);
                    self.next_page_id = next_id;
                    match self.placement {
                        KvPlacement::DeviceVram => {
                            self.allocated_vram_bytes =
                                self.allocated_vram_bytes.saturating_add(cold_page_bytes as u64);
                        }
                        KvPlacement::HostMappedZeroCopy => {
                            self.allocated_host_mapped_bytes =
                                self.allocated_host_mapped_bytes.saturating_add(cold_page_bytes as u64);
                        }
                    }
                    self.pages.insert(
                        new_pid,
                        PagedKvBlock {
                            id: new_pid,
                            raw_buf_id: new_buf_id,
                            dtype: cold_dtype,
                            byte_len: cold_page_bytes,
                            placement: self.placement,
                            refcount: 1,
                            pinned: false,
                            valid_tokens: valid_rows,
                            block_key: None,
                        },
                    );
                    self.layer_page_tables[layer_idx][page_idx] = new_pid;
                    let _ = self.dec_ref(store, pid)?;
                    report.cow_cloned_pages += 1;
                } else {
                    let old_buf = page_snap.raw_buf_id;
                    let old_len = page_snap.byte_len;
                    if let Some(p) = self.pages.get_mut(&pid) {
                        p.raw_buf_id = new_buf_id;
                        p.dtype = cold_dtype;
                        p.byte_len = cold_page_bytes;
                        p.block_key = None;
                    }
                    match page_snap.placement {
                        KvPlacement::DeviceVram => {
                            self.allocated_vram_bytes = self
                                .allocated_vram_bytes
                                .saturating_sub(old_len as u64)
                                .saturating_add(cold_page_bytes as u64);
                        }
                        KvPlacement::HostMappedZeroCopy => {
                            self.allocated_host_mapped_bytes = self
                                .allocated_host_mapped_bytes
                                .saturating_sub(old_len as u64)
                                .saturating_add(cold_page_bytes as u64);
                        }
                    }
                    store.free_kv_page_buffer(old_buf)?;
                }
                report.demoted_pages += 1;
                report.cold_pages_total += 1;
            }
        }
        report.saved_bytes = before_bytes.saturating_sub(self.total_allocated_bytes());
        Ok(report)
    }

    /// Gather cold low-bit pages and hot `RhtInt8` pages for `layer_idx` into contiguous host
    /// buffers `(k_codes, k_params, v_codes, v_params, num_tokens)` for Split-KV LSE attention.
    pub fn gather_biphasic_partitions<S: PagedKvBackingStore + ?Sized>(
        &self,
        store: &mut S,
        layer_idx: usize,
        cold_dtype: PagedKvDtype,
    ) -> Result<(BiphasicGatheredPartition, BiphasicGatheredPartition), S::Error> {
        self.gather_biphasic_partitions_up_to(store, layer_idx, cold_dtype, self.seq_len)
    }

    /// Gather cold low-bit pages and hot `RhtInt8` pages for `layer_idx` strictly over the
    /// causal prefix `0..seq_len_limit.min(self.seq_len)` (`0` future-token leak in `M > 1` batches).
    pub fn gather_biphasic_partitions_up_to<S: PagedKvBackingStore + ?Sized>(
        &self,
        store: &mut S,
        layer_idx: usize,
        cold_dtype: PagedKvDtype,
        seq_len_limit: usize,
    ) -> Result<(BiphasicGatheredPartition, BiphasicGatheredPartition), S::Error> {
        if layer_idx >= self.num_kv_layers || !cold_dtype.is_packed_lowbit() {
            return Err(S::invalid_config_error());
        }
        let eff_seq = seq_len_limit.min(self.seq_len);
        let mut cold = BiphasicGatheredPartition::default();
        let mut hot = BiphasicGatheredPartition::default();
        let c_data_bytes = cold_dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let c_param_bytes = cold_dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
        let h_data_bytes = self.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let h_param_bytes = self.dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);

        for (page_idx, &pid) in self.layer_page_tables[layer_idx].iter().enumerate() {
            let page_start_tok = page_idx * KV_PAGE_TOKENS;
            if page_start_tok >= eff_seq {
                break;
            }
            let page = self.pages.get(&pid).ok_or_else(S::invalid_config_error)?;
            let n_tok = page
                .valid_tokens
                .min(eff_seq - page_start_tok)
                .min(KV_PAGE_TOKENS);
            if n_tok == 0 {
                continue;
            }
            let (kd_base, vd_base, kp_base, vp_base) = self.plane_offsets_for(page.dtype);
            if page.dtype == cold_dtype {
                let d_len = n_tok * c_data_bytes;
                let p_len = n_tok * c_param_bytes;
                let mut tmp_d = vec![0u8; d_len];
                store.download_kv_page_bytes(page.raw_buf_id, kd_base, &mut tmp_d)?;
                cold.k_codes.extend_from_slice(&tmp_d);
                store.download_kv_page_bytes(page.raw_buf_id, vd_base, &mut tmp_d)?;
                cold.v_codes.extend_from_slice(&tmp_d);
                let mut tmp_p = vec![0u8; p_len];
                if p_len > 0 {
                    store.download_kv_page_bytes(page.raw_buf_id, kp_base, &mut tmp_p)?;
                    for c in tmp_p.chunks_exact(4) {
                        cold.k_params.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    store.download_kv_page_bytes(page.raw_buf_id, vp_base, &mut tmp_p)?;
                    for c in tmp_p.chunks_exact(4) {
                        cold.v_params.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
                cold.num_tokens += n_tok;
            } else if page.dtype == self.dtype {
                let d_len = n_tok * h_data_bytes;
                let p_len = n_tok * h_param_bytes;
                let mut tmp_d = vec![0u8; d_len];
                store.download_kv_page_bytes(page.raw_buf_id, kd_base, &mut tmp_d)?;
                hot.k_codes.extend_from_slice(&tmp_d);
                store.download_kv_page_bytes(page.raw_buf_id, vd_base, &mut tmp_d)?;
                hot.v_codes.extend_from_slice(&tmp_d);
                let mut tmp_p = vec![0u8; p_len];
                if p_len > 0 {
                    store.download_kv_page_bytes(page.raw_buf_id, kp_base, &mut tmp_p)?;
                    for c in tmp_p.chunks_exact(4) {
                        hot.k_params.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    store.download_kv_page_bytes(page.raw_buf_id, vp_base, &mut tmp_p)?;
                    for c in tmp_p.chunks_exact(4) {
                        hot.v_params.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
                hot.num_tokens += n_tok;
            } else {
                // Mixed legacy hot page (e.g. F32/F16/Fp8): transcode rows into self.dtype hot partition.
                let kv_dim = self.num_kv_heads * self.head_dim;
                let (mut k_row, mut v_row) = (vec![0.0f32; kv_dim], vec![0.0f32; kv_dim]);
                for row in 0..n_tok {
                    self.read_token_kv_f32(store, layer_idx, page_start_tok + row, &mut k_row, &mut v_row)?;
                    let (kb, kp) = self
                        .encode_kv_row_for(self.dtype, &k_row)
                        .map_err(|()| S::invalid_config_error())?;
                    let (vb, vp) = self
                        .encode_kv_row_for(self.dtype, &v_row)
                        .map_err(|()| S::invalid_config_error())?;
                    hot.k_codes.extend_from_slice(&kb);
                    hot.v_codes.extend_from_slice(&vb);
                    for c in kp.chunks_exact(4) {
                        hot.k_params.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                    for c in vp.chunks_exact(4) {
                        hot.v_params.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    }
                }
                hot.num_tokens += n_tok;
            }
        }
        Ok((cold, hot))
    }

    /// Export raw heterogeneous pages of `layer_idx` for lossless R2+R3 [`PrefixStateSnapshot`].
    pub fn export_layer_pages_raw<S: PagedKvBackingStore + ?Sized>(
        &self,
        store: &mut S,
        layer_idx: usize,
    ) -> Result<(Vec<u8>, Vec<u16>, Vec<Vec<u8>>), S::Error> {
        if layer_idx >= self.num_kv_layers {
            return Err(S::layer_out_of_range_error(layer_idx, self.num_kv_layers));
        }
        let table = &self.layer_page_tables[layer_idx];
        let mut dtypes = Vec::with_capacity(table.len());
        let mut valids = Vec::with_capacity(table.len());
        let mut payloads = Vec::with_capacity(table.len());
        for &pid in table {
            let page = self.pages.get(&pid).ok_or_else(S::invalid_config_error)?;
            let mut raw = vec![0u8; page.byte_len];
            store.download_kv_page_bytes(page.raw_buf_id, 0, &mut raw)?;
            dtypes.push(page.dtype as u8);
            valids.push(
                u16::try_from(page.valid_tokens).map_err(|_| S::invalid_config_error())?,
            );
            payloads.push(raw);
        }
        Ok((dtypes, valids, payloads))
    }

    /// Restore raw heterogeneous pages of `layer_idx` from a validated snapshot atomically
    /// (on any allocation/upload failure, releases newly allocated pages and leaves prior table intact).
    pub fn restore_layer_pages_raw<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        layer_idx: usize,
        dtypes: &[u8],
        valids: &[u16],
        payloads: &[Vec<u8>],
        seq_len: usize,
    ) -> Result<(), S::Error> {
        if layer_idx >= self.num_kv_layers
            || dtypes.len() != valids.len()
            || dtypes.len() != payloads.len()
        {
            return Err(S::invalid_config_error());
        }
        // Pre-validate every page descriptor before mutating any allocation or table.
        let mut parsed = Vec::with_capacity(dtypes.len());
        for ((&dt_raw, &vt), payload) in dtypes.iter().zip(valids.iter()).zip(payloads.iter()) {
            let dtype = PagedKvDtype::from_u8(dt_raw).ok_or_else(S::invalid_config_error)?;
            let expected_len = dtype.page_bytes_per_layer(self.num_kv_heads, self.head_dim);
            if payload.len() != expected_len || usize::from(vt) > KV_PAGE_TOKENS {
                return Err(S::invalid_config_error());
            }
            parsed.push((dtype, usize::from(vt), payload.as_slice()));
        }
        let mut next_table = Vec::with_capacity(parsed.len());
        for (dtype, vt, payload) in parsed {
            let pid = match self.alloc_page_with_dtype(store, layer_idx, dtype, None) {
                Ok(pid) => pid,
                Err(e) => {
                    for old_new in next_table {
                        let _ = self.dec_ref(store, old_new);
                    }
                    return Err(e);
                }
            };
            let raw_buf_id = self.pages.get(&pid).ok_or_else(S::invalid_config_error)?.raw_buf_id;
            if let Err(e) = store.upload_kv_page_bytes(raw_buf_id, 0, payload) {
                let _ = self.dec_ref(store, pid);
                for old_new in next_table {
                    let _ = self.dec_ref(store, old_new);
                }
                return Err(e);
            }
            if let Some(p) = self.pages.get_mut(&pid) {
                p.valid_tokens = vt;
            }
            next_table.push(pid);
        }
        let prev = core::mem::replace(&mut self.layer_page_tables[layer_idx], next_table);
        for pid in prev {
            let _ = self.dec_ref(store, pid)?;
        }
        self.seq_len = seq_len;
        Ok(())
    }

    /// Truncate `seq_len` down to `new_seq_len <= self.seq_len`, releasing tail pages and
    /// CoW-cloning any shared (`refcount > 1`) boundary page before shrinking `valid_tokens`.
    pub fn truncate_seq_len<S: PagedKvBackingStore + ?Sized>(
        &mut self,
        store: &mut S,
        new_seq_len: usize,
    ) -> Result<(), S::Error> {
        if new_seq_len > self.seq_len {
            return Err(S::invalid_config_error());
        }
        if new_seq_len == 0 {
            let _ = self.reset(store)?;
            return Ok(());
        }
        let keep_pages = new_seq_len.div_ceil(KV_PAGE_TOKENS);
        let last_valid = ((new_seq_len - 1) % KV_PAGE_TOKENS) + 1;
        for layer_idx in 0..self.num_kv_layers {
            while self.layer_page_tables[layer_idx].len() > keep_pages {
                if let Some(pid) = self.layer_page_tables[layer_idx].pop() {
                    let _ = self.dec_ref(store, pid)?;
                }
            }
            if let Some(&last_pid) = self.layer_page_tables[layer_idx].last() {
                let needs_cow = self
                    .pages
                    .get(&last_pid)
                    .is_some_and(|p| p.refcount > 1 && p.valid_tokens > last_valid);
                if needs_cow {
                    let page_snap = self.pages.get(&last_pid).cloned().ok_or_else(S::invalid_config_error)?;
                    let new_buf_id = store.alloc_kv_page_buffer(page_snap.byte_len, self.placement)?;
                    let mut raw = vec![0u8; page_snap.byte_len];
                    if let Err(e) = store
                        .download_kv_page_bytes(page_snap.raw_buf_id, 0, &mut raw)
                        .and_then(|()| store.upload_kv_page_bytes(new_buf_id, 0, &raw))
                    {
                        let _ = store.free_kv_page_buffer(new_buf_id);
                        return Err(e);
                    }
                    let next_id = self.next_page_id.checked_add(1).ok_or_else(|| {
                        let _ = store.free_kv_page_buffer(new_buf_id);
                        S::invalid_config_error()
                    })?;
                    let new_pid = KvPageId(self.next_page_id);
                    self.next_page_id = next_id;
                    match self.placement {
                        KvPlacement::DeviceVram => {
                            self.allocated_vram_bytes =
                                self.allocated_vram_bytes.saturating_add(page_snap.byte_len as u64);
                        }
                        KvPlacement::HostMappedZeroCopy => {
                            self.allocated_host_mapped_bytes =
                                self.allocated_host_mapped_bytes.saturating_add(page_snap.byte_len as u64);
                        }
                    }
                    self.pages.insert(
                        new_pid,
                        PagedKvBlock {
                            id: new_pid,
                            raw_buf_id: new_buf_id,
                            dtype: page_snap.dtype,
                            byte_len: page_snap.byte_len,
                            placement: self.placement,
                            refcount: 1,
                            pinned: false,
                            valid_tokens: page_snap.valid_tokens.min(last_valid),
                            block_key: None,
                        },
                    );
                    let last_idx = self.layer_page_tables[layer_idx].len() - 1;
                    self.layer_page_tables[layer_idx][last_idx] = new_pid;
                    let _ = self.dec_ref(store, last_pid)?;
                } else if let Some(p) = self.pages.get_mut(&last_pid) {
                    p.valid_tokens = p.valid_tokens.min(last_valid);
                }
            }
        }
        self.seq_len = new_seq_len;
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
        let (k_data_base, v_data_base, k_param_base, v_param_base) =
            self.plane_offsets_for(self.dtype);
        let row_data_bytes = self.dtype.token_data_plane_bytes(self.num_kv_heads, self.head_dim);
        let row_param_bytes = self.dtype.token_param_plane_bytes(self.num_kv_heads, self.head_dim);
        let kv_dim = self.num_kv_heads * self.head_dim;
        let (before_bytes, before_pages) = (self.total_allocated_bytes(), self.pages.len());
        let (mut k_tmp, mut v_tmp) = (vec![0u8; row_data_bytes], vec![0u8; row_data_bytes]);
        let (mut ks_tmp, mut vs_tmp) = (vec![0u8; row_param_bytes], vec![0u8; row_param_bytes]);
        let (mut k_f32, mut v_f32) = (vec![0.0f32; kv_dim], vec![0.0f32; kv_dim]);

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
                let (src_buf, src_dtype) = {
                    let p = self.pages.get(&src_pid).ok_or_else(S::invalid_config_error)?;
                    (p.raw_buf_id, p.dtype)
                };
                let dst_buf = self.pages.get(&dst_pid).ok_or_else(S::invalid_config_error)?.raw_buf_id;
                if src_dtype == self.dtype {
                    store.download_kv_page_bytes(src_buf, k_data_base + src_row * row_data_bytes, &mut k_tmp)?;
                    store.download_kv_page_bytes(src_buf, v_data_base + src_row * row_data_bytes, &mut v_tmp)?;
                    store.upload_kv_page_bytes(dst_buf, k_data_base + dst_row * row_data_bytes, &k_tmp)?;
                    store.upload_kv_page_bytes(dst_buf, v_data_base + dst_row * row_data_bytes, &v_tmp)?;
                    if row_param_bytes > 0 {
                        store.download_kv_page_bytes(src_buf, k_param_base + src_row * row_param_bytes, &mut ks_tmp)?;
                        store.download_kv_page_bytes(src_buf, v_param_base + src_row * row_param_bytes, &mut vs_tmp)?;
                        store.upload_kv_page_bytes(dst_buf, k_param_base + dst_row * row_param_bytes, &ks_tmp)?;
                        store.upload_kv_page_bytes(dst_buf, v_param_base + dst_row * row_param_bytes, &vs_tmp)?;
                    }
                } else {
                    self.read_token_kv_f32(store, layer_idx, src_tok, &mut k_f32, &mut v_f32)?;
                    let (kb, kp) = self
                        .encode_kv_row_for(self.dtype, &k_f32)
                        .map_err(|()| S::invalid_config_error())?;
                    let (vb, vp) = self
                        .encode_kv_row_for(self.dtype, &v_f32)
                        .map_err(|()| S::invalid_config_error())?;
                    store.upload_kv_page_bytes(dst_buf, k_data_base + dst_row * row_data_bytes, &kb)?;
                    store.upload_kv_page_bytes(dst_buf, v_data_base + dst_row * row_data_bytes, &vb)?;
                    if row_param_bytes > 0 {
                        store.upload_kv_page_bytes(dst_buf, k_param_base + dst_row * row_param_bytes, &kp)?;
                        store.upload_kv_page_bytes(dst_buf, v_param_base + dst_row * row_param_bytes, &vp)?;
                    }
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

    fn encode_kv_row_for(&self, dtype: PagedKvDtype, vals: &[f32]) -> Result<(Vec<u8>, Vec<u8>), ()> {
        match dtype {
            PagedKvDtype::F32 => {
                let mut out = Vec::with_capacity(vals.len() * 4);
                for &v in vals { out.extend_from_slice(&v.to_le_bytes()); }
                Ok((out, Vec::new()))
            }
            PagedKvDtype::F16 => {
                let mut out = Vec::with_capacity(vals.len() * 2);
                for &v in vals { out.extend_from_slice(&f64_to_f16_clamped_bits(f64::from(v)).to_le_bytes()); }
                Ok((out, Vec::new()))
            }
            PagedKvDtype::Fp8E4m3 => Ok((vals.iter().map(|&v| f32_to_fp8_e4m3_clamped(v)).collect(), Vec::new())),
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
                Ok((codes, scales))
            }
            PagedKvDtype::PackedQ2 | PagedKvDtype::PackedQ3 | PagedKvDtype::PackedQ4 => {
                let bits = dtype.cold_bits().ok_or(())?;
                let row_code = lowbit_row_code_bytes(self.head_dim, bits);
                let row_param_f32 = lowbit_row_param_f32_count(self.head_dim);
                let mut codes = vec![0u8; self.num_kv_heads * row_code];
                let mut params_bytes = vec![0u8; self.num_kv_heads * row_param_f32 * 4];
                let mut rot = vec![0.0f32; self.head_dim];
                let mut params_f32 = vec![0.0f32; row_param_f32];
                let use_rht = is_supported_rht_dim(self.head_dim);
                for h in 0..self.num_kv_heads {
                    let h_off = h * self.head_dim;
                    let src_h = if use_rht {
                        leaf_rht_transform(&vals[h_off..h_off + self.head_dim], &mut rot, false);
                        &rot[..self.head_dim]
                    } else {
                        &vals[h_off..h_off + self.head_dim]
                    };
                    pack_lowbit_group32_f32(
                        src_h,
                        bits,
                        &mut codes[h * row_code..(h + 1) * row_code],
                        &mut params_f32,
                    )
                    .map_err(|_| ())?;
                    let p_byte_off = h * row_param_f32 * 4;
                    for (idx, &pf) in params_f32.iter().enumerate() {
                        params_bytes[p_byte_off + idx * 4..p_byte_off + idx * 4 + 4]
                            .copy_from_slice(&pf.to_le_bytes());
                    }
                }
                Ok((codes, params_bytes))
            }
        }
    }

    fn decode_kv_row_for(
        &self,
        dtype: PagedKvDtype,
        raw: &[u8],
        param_raw: &[u8],
        out: &mut [f32],
    ) -> Result<(), ()> {
        match dtype {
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
                    let sc = f32::from_le_bytes([param_raw[h * 4], param_raw[h * 4 + 1], param_raw[h * 4 + 2], param_raw[h * 4 + 3]]);
                    let eff = if sc.is_finite() && sc >= 0.0 { sc } else { 0.0 };
                    for d in 0..self.head_dim { rot[d] = f32::from(raw[h_off + d] as i8) * eff; }
                    leaf_rht_transform(&rot, &mut out[h_off..h_off + self.head_dim], true);
                }
            }
            PagedKvDtype::PackedQ2 | PagedKvDtype::PackedQ3 | PagedKvDtype::PackedQ4 => {
                let bits = dtype.cold_bits().ok_or(())?;
                let row_code = lowbit_row_code_bytes(self.head_dim, bits);
                let row_param_f32 = lowbit_row_param_f32_count(self.head_dim);
                let mut params_f32 = vec![0.0f32; row_param_f32];
                let mut rot = vec![0.0f32; self.head_dim];
                let use_rht = is_supported_rht_dim(self.head_dim);
                for h in 0..self.num_kv_heads {
                    let h_off = h * self.head_dim;
                    let p_byte_off = h * row_param_f32 * 4;
                    for (idx, pf) in params_f32.iter_mut().enumerate() {
                        let o = p_byte_off + idx * 4;
                        *pf = f32::from_le_bytes([param_raw[o], param_raw[o + 1], param_raw[o + 2], param_raw[o + 3]]);
                    }
                    if use_rht {
                        unpack_lowbit_group32_f32(
                            &raw[h * row_code..(h + 1) * row_code],
                            &params_f32,
                            bits,
                            &mut rot,
                        )
                        .map_err(|_| ())?;
                        leaf_rht_transform(&rot, &mut out[h_off..h_off + self.head_dim], true);
                    } else {
                        unpack_lowbit_group32_f32(
                            &raw[h * row_code..(h + 1) * row_code],
                            &params_f32,
                            bits,
                            &mut out[h_off..h_off + self.head_dim],
                        )
                        .map_err(|_| ())?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Contiguous gathered KV partition (`cold` or `hot`) for Split-KV LSE execution.
#[derive(Debug, Clone, Default)]
pub struct BiphasicGatheredPartition {
    pub num_tokens: usize,
    pub k_codes: Vec<u8>,
    pub k_params: Vec<f32>,
    pub v_codes: Vec<u8>,
    pub v_params: Vec<f32>,
}
