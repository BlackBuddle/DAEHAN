#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Bounded `16K`-token (`<= 64 MiB`) Clock/LRU `TokenEmbed` hot cache backed by read-only
//! `mmap` / on-demand file reads (`-900 MiB` anonymous RSS for `248K x 2048 BF16`) plus an
//! elastic RAM budget helper targeting `NVMe miss <= 3%` under normal `MemAvailable`.
//!
//! Strictly `#![forbid(unsafe_code)]`, `0` external crates, `0 B` steady-state lookup allocation.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use daehan_core::bf16_le_to_f32;

use super::aligned_arena::ReadOnlyFileMmap;

/// Default hot token capacity (`16,384` tokens; `16K x 2048 BF16 = 64 MiB`).
pub const DEFAULT_EMBED_HOT_CACHE_TOKENS: usize = 16_384;
/// Strict default hot cache memory ceiling (`64 MiB`).
pub const DEFAULT_EMBED_HOT_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Canonical `Qwen4` / `Qwen3.6` vocabulary size (`248,320`).
pub const QWEN4_TOKEN_EMBED_VOCAB: usize = 248_320;
/// Canonical `Qwen4` / `Qwen3.6` hidden dimension (`2,048`).
pub const QWEN4_TOKEN_EMBED_HIDDEN: usize = 2_048;
/// Target NVMe cold-miss rate ceiling (`<= 3%`) under normal host `MemAvailable`.
pub const TARGET_NVME_MISS_RATE_CEILING: f64 = 0.03;

const DEFAULT_MIN_OS_HEADROOM_MIB: f64 = 4_096.0;
const PRESSURE_EMBED_CACHE_BYTES: usize = 8 * 1024 * 1024;
const EMPTY_SLOT_TOKEN: u32 = u32::MAX;

enum EmbedBacking {
    Mmap {
        mmap: ReadOnlyFileMmap,
        base_offset: usize,
        byte_len: usize,
    },
    FileOnDemand {
        file: File,
        base_offset: u64,
        byte_len: usize,
    },
    Slice(Arc<[u8]>),
}

impl EmbedBacking {
    fn byte_len(&self) -> usize {
        match self {
            Self::Mmap { byte_len, .. } => *byte_len,
            Self::FileOnDemand { byte_len, .. } => *byte_len,
            Self::Slice(s) => s.len(),
        }
    }

    fn read_row_into(&mut self, row_offset: usize, dst: &mut [u8]) -> Result<(), String> {
        let end = row_offset
            .checked_add(dst.len())
            .ok_or_else(|| "TokenEmbed row byte offset overflow".to_owned())?;
        if end > self.byte_len() {
            return Err(format!(
                "TokenEmbed row range [{row_offset}..{end}) out of bounds (len={})",
                self.byte_len()
            ));
        }
        match self {
            Self::Mmap {
                mmap, base_offset, ..
            } => {
                let s = mmap.as_slice();
                let abs_start = base_offset
                    .checked_add(row_offset)
                    .ok_or_else(|| "TokenEmbed mmap abs_start overflow".to_owned())?;
                let abs_end = abs_start
                    .checked_add(dst.len())
                    .ok_or_else(|| "TokenEmbed mmap abs_end overflow".to_owned())?;
                if abs_end > s.len() {
                    return Err("TokenEmbed mmap slice out of file bounds".to_owned());
                }
                dst.copy_from_slice(&s[abs_start..abs_end]);
                Ok(())
            }
            Self::FileOnDemand {
                file, base_offset, ..
            } => {
                let abs_off = base_offset
                    .checked_add(row_offset as u64)
                    .ok_or_else(|| "TokenEmbed file offset overflow".to_owned())?;
                file.seek(SeekFrom::Start(abs_off))
                    .map_err(|e| format!("TokenEmbed seek({abs_off}) failed: {e}"))?;
                file.read_exact(dst)
                    .map_err(|e| format!("TokenEmbed read_exact({}) failed: {e}", dst.len()))
            }
            Self::Slice(s) => {
                dst.copy_from_slice(&s[row_offset..end]);
                Ok(())
            }
        }
    }
}

/// Telemetry snapshot for [`TokenEmbedCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TokenEmbedCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub filled_slots: usize,
    pub capacity_slots: usize,
    pub payload_bytes: usize,
    pub max_cache_bytes: usize,
}

impl TokenEmbedCacheStats {
    /// Cache hit rate in `[0.0, 1.0]` (`0.0` if no lookups yet).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }

    /// Cache miss rate in `[0.0, 1.0]` (`0.0` if no lookups yet).
    #[must_use]
    pub fn miss_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.misses as f64) / (total as f64)
        }
    }
}

/// Bounded `16K`-token (`<= 64 MiB`) Clock (Second-Chance LRU) hot cache for `BF16` `TokenEmbed`.
///
/// Serves `[vocab_size, hidden_dim]` `BF16` rows on demand from read-only `mmap` or file ranges,
/// keeping resident anonymous cache memory strictly `<= max_cache_bytes` (`<= 64 MiB` default)
/// instead of eagerly allocating `~970 MiB` (`248,320 x 2048 x 2 B`) on heap.
pub struct TokenEmbedCache {
    backing: EmbedBacking,
    vocab_size: usize,
    hidden_dim: usize,
    row_bytes: usize,
    max_cache_bytes: usize,
    capacity_slots: usize,
    payload: Vec<u8>,
    slot_tokens: Vec<u32>,
    referenced: Vec<u8>,
    token_to_slot: HashMap<u32, usize>,
    filled_slots: usize,
    clock_hand: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl core::fmt::Debug for TokenEmbedCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TokenEmbedCache")
            .field("vocab_size", &self.vocab_size)
            .field("hidden_dim", &self.hidden_dim)
            .field("capacity_slots", &self.capacity_slots)
            .field("filled_slots", &self.filled_slots)
            .field("payload_bytes", &self.payload.len())
            .field("hits", &self.hits)
            .field("misses", &self.misses)
            .field("evictions", &self.evictions)
            .finish()
    }
}

impl TokenEmbedCache {
    fn build(
        backing: EmbedBacking,
        vocab_size: usize,
        hidden_dim: usize,
        max_tokens: usize,
        max_cache_bytes: usize,
    ) -> Result<Self, String> {
        if vocab_size == 0 || hidden_dim == 0 {
            return Err(format!(
                "TokenEmbedCache requires non-zero vocab_size ({vocab_size}) and hidden_dim ({hidden_dim})"
            ));
        }
        let row_bytes = hidden_dim
            .checked_mul(2)
            .ok_or_else(|| "TokenEmbedCache row_bytes overflow".to_owned())?;
        let required_backing = vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| "TokenEmbedCache total backing bytes overflow".to_owned())?;
        if backing.byte_len() < required_backing {
            return Err(format!(
                "TokenEmbedCache backing too small ({} < {required_backing})",
                backing.byte_len()
            ));
        }

        let cap_by_bytes = max_cache_bytes / row_bytes;
        let capacity_slots = cap_by_bytes.min(max_tokens).min(vocab_size);
        let payload_len = capacity_slots
            .checked_mul(row_bytes)
            .ok_or_else(|| "TokenEmbedCache payload allocation overflow".to_owned())?;

        Ok(Self {
            backing,
            vocab_size,
            hidden_dim,
            row_bytes,
            max_cache_bytes,
            capacity_slots,
            payload: vec![0u8; payload_len],
            slot_tokens: vec![EMPTY_SLOT_TOKEN; capacity_slots],
            referenced: vec![0u8; capacity_slots],
            token_to_slot: HashMap::with_capacity(capacity_slots),
            filled_slots: 0,
            clock_hand: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        })
    }

    /// Construct a `TokenEmbedCache` backed by a read-only file `mmap` subrange (`0 B` anonymous
    /// copy of the backing table; hot cache strictly capped at `<= 64 MiB` / `16K` tokens).
    pub fn from_mmap_range(
        path: &Path,
        base_offset: usize,
        byte_len: usize,
        vocab_size: usize,
        hidden_dim: usize,
    ) -> Result<Self, String> {
        Self::from_mmap_range_with_budget(
            path,
            base_offset,
            byte_len,
            vocab_size,
            hidden_dim,
            DEFAULT_EMBED_HOT_CACHE_TOKENS,
            DEFAULT_EMBED_HOT_CACHE_MAX_BYTES,
        )
    }

    /// Construct a `TokenEmbedCache` backed by a read-only `mmap` subrange with explicit budget.
    pub fn from_mmap_range_with_budget(
        path: &Path,
        base_offset: usize,
        byte_len: usize,
        vocab_size: usize,
        hidden_dim: usize,
        max_tokens: usize,
        max_cache_bytes: usize,
    ) -> Result<Self, String> {
        let mmap = ReadOnlyFileMmap::open(path)?;
        let end = base_offset
            .checked_add(byte_len)
            .ok_or_else(|| "TokenEmbedCache mmap range overflow".to_owned())?;
        if end > mmap.as_slice().len() {
            return Err(format!(
                "TokenEmbedCache mmap range [{base_offset}..{end}) exceeds file len {}",
                mmap.as_slice().len()
            ));
        }
        Self::build(
            EmbedBacking::Mmap {
                mmap,
                base_offset,
                byte_len,
            },
            vocab_size,
            hidden_dim,
            max_tokens,
            max_cache_bytes,
        )
    }

    /// Construct a `TokenEmbedCache` backed by on-demand file seeks (`0` anonymous table copy).
    pub fn from_file_range_with_budget(
        path: &Path,
        base_offset: u64,
        byte_len: usize,
        vocab_size: usize,
        hidden_dim: usize,
        max_tokens: usize,
        max_cache_bytes: usize,
    ) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("TokenEmbedCache failed to open '{}': {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("TokenEmbedCache failed to stat '{}': {e}", path.display()))?
            .len();
        let end = base_offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| "TokenEmbedCache file range overflow".to_owned())?;
        if end > file_len {
            return Err(format!(
                "TokenEmbedCache file range [{base_offset}..{end}) exceeds file len {file_len}"
            ));
        }
        Self::build(
            EmbedBacking::FileOnDemand {
                file,
                base_offset,
                byte_len,
            },
            vocab_size,
            hidden_dim,
            max_tokens,
            max_cache_bytes,
        )
    }

    /// Construct a `TokenEmbedCache` backed by an immutable `BF16` byte slice (tests / fixtures).
    pub fn from_bf16_slice(
        table_bf16: Arc<[u8]>,
        vocab_size: usize,
        hidden_dim: usize,
        max_tokens: usize,
        max_cache_bytes: usize,
    ) -> Result<Self, String> {
        Self::build(
            EmbedBacking::Slice(table_bf16),
            vocab_size,
            hidden_dim,
            max_tokens,
            max_cache_bytes,
        )
    }

    #[inline]
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    #[must_use]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    #[must_use]
    pub const fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    /// Allocated hot-cache payload size in bytes (strictly `<= max_cache_bytes`).
    #[inline]
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        self.payload.len()
    }

    /// Snapshot current hit/miss/eviction/memory statistics.
    #[must_use]
    pub fn stats(&self) -> TokenEmbedCacheStats {
        TokenEmbedCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            filled_slots: self.filled_slots,
            capacity_slots: self.capacity_slots,
            payload_bytes: self.payload.len(),
            max_cache_bytes: self.max_cache_bytes,
        }
    }

    /// Clear all cached entries and reset counters without reallocating (`0 B` alloc).
    pub fn clear(&mut self) {
        self.token_to_slot.clear();
        self.slot_tokens.fill(EMPTY_SLOT_TOKEN);
        self.referenced.fill(0);
        self.filled_slots = 0;
        self.clock_hand = 0;
        self.hits = 0;
        self.misses = 0;
        self.evictions = 0;
    }

    fn select_victim_slot(&mut self) -> usize {
        if self.filled_slots < self.capacity_slots {
            let slot = self.filled_slots;
            self.filled_slots += 1;
            return slot;
        }
        loop {
            let hand = self.clock_hand;
            self.clock_hand += 1;
            if self.clock_hand >= self.capacity_slots {
                self.clock_hand = 0;
            }
            if self.referenced[hand] == 0 {
                let evicted_tok = self.slot_tokens[hand];
                if evicted_tok != EMPTY_SLOT_TOKEN {
                    self.token_to_slot.remove(&evicted_tok);
                    self.evictions = self.evictions.saturating_add(1);
                }
                return hand;
            }
            self.referenced[hand] = 0;
        }
    }

    fn ensure_cached_slot(&mut self, token_id: u32) -> Result<(usize, bool), String> {
        let tid = token_id as usize;
        if tid >= self.vocab_size {
            return Err(format!(
                "token_id {token_id} out of range for vocab_size {}",
                self.vocab_size
            ));
        }
        if let Some(&slot) = self.token_to_slot.get(&token_id) {
            self.referenced[slot] = 1;
            self.hits = self.hits.saturating_add(1);
            return Ok((slot, true));
        }
        self.misses = self.misses.saturating_add(1);
        let slot = self.select_victim_slot();
        let dst_start = slot * self.row_bytes;
        let dst_end = dst_start + self.row_bytes;
        let src_offset = tid * self.row_bytes;
        self.backing
            .read_row_into(src_offset, &mut self.payload[dst_start..dst_end])?;
        self.slot_tokens[slot] = token_id;
        self.referenced[slot] = 1;
        self.token_to_slot.insert(token_id, slot);
        Ok((slot, false))
    }

    /// Look up raw `BF16` row bytes for `token_id` into `out_bf16[..row_bytes]`.
    ///
    /// Returns `Ok(true)` on cache hit, `Ok(false)` on cache miss.
    pub fn lookup_row_bf16_into(
        &mut self,
        token_id: u32,
        out_bf16: &mut [u8],
    ) -> Result<bool, String> {
        if out_bf16.len() < self.row_bytes {
            return Err(format!(
                "out_bf16 too small ({} < {})",
                out_bf16.len(),
                self.row_bytes
            ));
        }
        let tid = token_id as usize;
        if tid >= self.vocab_size {
            return Err(format!(
                "token_id {token_id} out of range for vocab_size {}",
                self.vocab_size
            ));
        }
        if self.capacity_slots == 0 {
            self.misses = self.misses.saturating_add(1);
            self.backing
                .read_row_into(tid * self.row_bytes, &mut out_bf16[..self.row_bytes])?;
            return Ok(false);
        }
        let (slot, hit) = self.ensure_cached_slot(token_id)?;
        let src_start = slot * self.row_bytes;
        out_bf16[..self.row_bytes]
            .copy_from_slice(&self.payload[src_start..src_start + self.row_bytes]);
        Ok(hit)
    }

    /// Look up and decode `BF16 -> f32` embedding row for `token_id` into `out_f32[..hidden_dim]`.
    ///
    /// Returns `Ok(true)` on cache hit, `Ok(false)` on cache miss (`0 B` steady-state alloc).
    pub fn lookup_row_f32_into(
        &mut self,
        token_id: u32,
        out_f32: &mut [f32],
    ) -> Result<bool, String> {
        if out_f32.len() < self.hidden_dim {
            return Err(format!(
                "out_f32 too small ({} < {})",
                out_f32.len(),
                self.hidden_dim
            ));
        }
        let tid = token_id as usize;
        if tid >= self.vocab_size {
            return Err(format!(
                "token_id {token_id} out of range for vocab_size {}",
                self.vocab_size
            ));
        }
        if self.capacity_slots == 0 {
            self.misses = self.misses.saturating_add(1);
            let mut tmp = vec![0u8; self.row_bytes];
            self.backing.read_row_into(tid * self.row_bytes, &mut tmp)?;
            for i in 0..self.hidden_dim {
                out_f32[i] = bf16_le_to_f32([tmp[i * 2], tmp[i * 2 + 1]]);
            }
            return Ok(false);
        }
        let (slot, hit) = self.ensure_cached_slot(token_id)?;
        let base = slot * self.row_bytes;
        for i in 0..self.hidden_dim {
            out_f32[i] = bf16_le_to_f32([self.payload[base + i * 2], self.payload[base + i * 2 + 1]]);
        }
        Ok(hit)
    }
}

/// Elastic host RAM budget plan balancing `TokenEmbed` hot cache (`<= 64 MiB`), warm `DHSLAB02`
/// cold-expert page cache, and `DHPLE001` RAM cache so NVMe miss stays `<= 3%` under normal RAM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticRamBudgetDecision {
    pub embed_cache_bytes: usize,
    pub cold_slab_warm_bytes: usize,
    pub ple_cache_bytes: usize,
    pub estimated_nvme_miss_rate: f64,
    pub meets_nvme_miss_target: bool,
    pub pressure_clamped: bool,
}

/// Compute elastic RAM allocations for `TokenEmbed` (`<= 64 MiB`), `DHSLAB02` cold-expert page
/// cache, and `DHPLE001` cache, targeting `NVMe miss <= 3%` (`TARGET_NVME_MISS_RATE_CEILING`)
/// under normal `MemAvailable` and clamping fail-closed under RAM pressure or non-finite telemetry.
#[must_use]
pub fn plan_elastic_ram_budget(
    mem_total_mib: f64,
    mem_available_mib: f64,
    model_cold_slab_mib: f64,
    zipf_skew: f64,
) -> ElasticRamBudgetDecision {
    if !mem_total_mib.is_finite()
        || !mem_available_mib.is_finite()
        || !model_cold_slab_mib.is_finite()
        || !zipf_skew.is_finite()
        || mem_total_mib <= 0.0
        || mem_available_mib <= 0.0
        || model_cold_slab_mib <= 0.0
    {
        return ElasticRamBudgetDecision {
            embed_cache_bytes: 0,
            cold_slab_warm_bytes: 0,
            ple_cache_bytes: 0,
            estimated_nvme_miss_rate: 1.0,
            meets_nvme_miss_target: false,
            pressure_clamped: true,
        };
    }

    let reserve_mib = (0.20 * mem_total_mib).clamp(2_048.0, DEFAULT_MIN_OS_HEADROOM_MIB);
    let usable_mib = (mem_available_mib - reserve_mib).max(0.0);
    if usable_mib < 256.0 {
        return ElasticRamBudgetDecision {
            embed_cache_bytes: PRESSURE_EMBED_CACHE_BYTES,
            cold_slab_warm_bytes: 0,
            ple_cache_bytes: 0,
            estimated_nvme_miss_rate: 1.0,
            meets_nvme_miss_target: false,
            pressure_clamped: true,
        };
    }

    let embed_mib = 64.0f64.min(0.10 * usable_mib).max(8.0);
    let embed_cache_bytes =
        ((embed_mib * 1024.0 * 1024.0) as usize).min(DEFAULT_EMBED_HOT_CACHE_MAX_BYTES);

    let remaining_mib = (usable_mib - embed_mib).max(0.0);
    let ple_mib = (0.15 * remaining_mib).min(2_048.0);
    let cold_warm_mib = (remaining_mib - ple_mib).min(model_cold_slab_mib).max(0.0);

    let coverage = (cold_warm_mib / model_cold_slab_mib).clamp(0.0, 1.0);
    let skew = zipf_skew.clamp(0.5, 2.0);
    // Zipf tail approximation: fraction of expert mass outside top `coverage` fraction.
    let estimated_nvme_miss_rate = if coverage >= 0.999_999 {
        0.0
    } else if coverage <= 1e-6 {
        1.0
    } else {
        (1.0 - coverage.powf(1.0 / (skew + 1.0))).clamp(0.0, 1.0)
    };

    ElasticRamBudgetDecision {
        embed_cache_bytes,
        cold_slab_warm_bytes: (cold_warm_mib * 1024.0 * 1024.0) as usize,
        ple_cache_bytes: (ple_mib * 1024.0 * 1024.0) as usize,
        estimated_nvme_miss_rate,
        meets_nvme_miss_target: estimated_nvme_miss_rate <= TARGET_NVME_MISS_RATE_CEILING,
        pressure_clamped: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bf16_table(vocab: usize, hidden: usize) -> Arc<[u8]> {
        let mut bytes = vec![0u8; vocab * hidden * 2];
        for tok in 0..vocab {
            for col in 0..hidden {
                let val = ((tok as f32) * 0.013 + (col as f32) * 0.007).sin();
                let bits = (val.to_bits() >> 16) as u16;
                let off = (tok * hidden + col) * 2;
                bytes[off..off + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        Arc::from(bytes)
    }

    #[test]
    fn embed_cache_exact_row_parity_and_strict_64mib_bound() {
        let vocab = 128usize;
        let hidden = 64usize;
        let table = synthetic_bf16_table(vocab, hidden);
        let row_bytes = hidden * 2;
        let max_bytes = 16 * row_bytes; // 16-slot budget

        let mut cache = TokenEmbedCache::from_bf16_slice(
            Arc::clone(&table),
            vocab,
            hidden,
            DEFAULT_EMBED_HOT_CACHE_TOKENS,
            max_bytes,
        )
        .expect("cache");
        assert_eq!(cache.capacity_slots(), 16);
        assert!(cache.payload_bytes() <= max_bytes);

        let mut out_bf16 = vec![0u8; row_bytes];
        let mut out_f32 = vec![0.0f32; hidden];
        for tok in 0..vocab as u32 {
            let hit = cache.lookup_row_bf16_into(tok, &mut out_bf16).expect("bf16");
            assert!(!hit);
            let exp_start = (tok as usize) * row_bytes;
            assert_eq!(out_bf16.as_slice(), &table[exp_start..exp_start + row_bytes]);

            let hit2 = cache.lookup_row_f32_into(tok, &mut out_f32).expect("f32 hit");
            assert!(hit2);
            for c in 0..hidden {
                let exp = bf16_le_to_f32([table[exp_start + c * 2], table[exp_start + c * 2 + 1]]);
                assert_eq!(out_f32[c].to_bits(), exp.to_bits());
            }
        }
        let st = cache.stats();
        assert_eq!(st.hits, vocab as u64);
        assert_eq!(st.misses, vocab as u64);
        assert_eq!(st.evictions, (vocab - 16) as u64);
        assert!(st.payload_bytes <= DEFAULT_EMBED_HOT_CACHE_MAX_BYTES);
    }

    #[test]
    fn elastic_ram_budget_targets_low_nvme_miss_and_clamps_on_pressure() {
        let normal = plan_elastic_ram_budget(32_768.0, 26_000.0, 18_500.0, 1.15);
        assert!(!normal.pressure_clamped);
        assert_eq!(normal.embed_cache_bytes, DEFAULT_EMBED_HOT_CACHE_MAX_BYTES);
        assert!(normal.meets_nvme_miss_target);
        assert!(normal.estimated_nvme_miss_rate <= TARGET_NVME_MISS_RATE_CEILING);

        let tight = plan_elastic_ram_budget(16_384.0, 2_000.0, 18_500.0, 1.15);
        assert!(tight.pressure_clamped);
        assert!(tight.embed_cache_bytes <= PRESSURE_EMBED_CACHE_BYTES);
        assert_eq!(tight.cold_slab_warm_bytes, 0);

        let nan_case = plan_elastic_ram_budget(f64::NAN, 16_000.0, 18_500.0, 1.15);
        assert!(nan_case.pressure_clamped);
        assert_eq!(nan_case.embed_cache_bytes, 0);
    }
}
