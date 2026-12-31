// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `PleDirectStore` for read-only `DHPLE001` (`docs/INVARIANTS.md` Clause 11):
//! - Bounded RAM `W-TinyLFU` hot cache strictly capped by `<= min(2 GiB, 25% free RAM)` via
//!   [`daehan_core::PleRamCachePolicy`] (`76 B/slot` for `NF4_G32`, `0 B` post-init hot-loop alloc).
//! - `4 KiB`-aligned cold miss batched gather via [`DirectArenaReader`] (`O_DIRECT` + `io_uring`
//!   on Linux `x86_64`, safe aligned `File` fallback on Windows; `0` `unsafe` in this file).
//! - Fail-closed CRC32C verification on every cold sector read (`validate_ple_sector_bytes`).
//! - Zero-allocation `NF4_G32` (`68 B/row`) and `I8RowScale` (`132 B/row`) row dequantization
//!   into caller-supplied scratch (`0 B` hot-loop heap allocation verified in `zero_alloc_hotloop.rs`).

use core::fmt;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use daehan_contract::{
    encode_ple_shard_table, finalize_ple_sector, finalize_ple_sector_for_head_dim,
    ple_row_disk_location, validate_ple_metadata, validate_ple_sector_bytes,
    validate_ple_sector_bytes_for_head_dim, PleFileHeader, PleFormatError, PleQuantKind,
    PleShardDescriptor, PLE_HEADER_BYTES, PLE_HEAD_DIM, PLE_I8_ROW_BYTES, PLE_NF4_G32_ROW_BYTES,
    PLE_PAYLOAD_OFFSET_BYTES, PLE_SECTOR_BYTES, PLE_SHARD_TABLE_BYTES, PLE_TOTAL_HEADS,
};
use daehan_core::{
    quantize_row_symmetric_i8, splitmix64_step, Nf4G32Quantizer, PleNgramHasher,
    PleRamBudgetDecision, PleRamCachePolicy, PLE_CACHE_SLOT_BYTES, PLE_MAX_CACHE_CAP_MIB,
};

use crate::aligned_arena::{
    AlignedArena, ArenaError, DirectArenaReader, DirectIoBackendKind, DirectIoError, DirectReadReq,
};

/// Number of associative ways per `W-TinyLFU` cache set (`4`-way set-associative).
const CACHE_WAYS: usize = 4;
/// Maximum distinct cold `4 KiB` sectors gathered in a single batched `DirectArenaReader` call.
pub const PLE_MAX_BATCH_SECTORS: usize = PLE_TOTAL_HEADS;
/// Fixed pre-allocated 4-bit frequency sketch buckets (`4096` counters = `8 KiB`, `0 B` hot alloc).
const SKETCH_BUCKETS: usize = 4096;
/// Fixed pre-allocated 1-bit Doorkeeper bitset (`4096 * 64 = 262,144` bits = `32 KiB`).
const DOORKEEPER_WORDS: usize = 4096;
/// Saturation ceiling for TinyLFU frequency counters (`0..=15`).
const WTINYLFU_MAX_FREQ: u16 = 15;

/// Fail-closed error type for [`PleDirectStore`] operations.
#[derive(Debug)]
pub enum PleStoreError {
    Format(PleFormatError),
    DirectIo(DirectIoError),
    Arena(ArenaError),
    Io(String),
    RowOutOfBounds { row_id: u64, total_rows: u64 },
    OutputBufferTooSmall { needed: usize, actual: usize },
    InvalidArgument(&'static str),
}

impl fmt::Display for PleStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(e) => write!(f, "DHPLE001 format error: {e}"),
            Self::DirectIo(e) => write!(f, "DHPLE001 DirectIo error: {e}"),
            Self::Arena(e) => write!(f, "DHPLE001 AlignedArena error: {e}"),
            Self::Io(msg) => write!(f, "DHPLE001 I/O error: {msg}"),
            Self::RowOutOfBounds { row_id, total_rows } => {
                write!(f, "PLE row_id {row_id} out of bounds (total_rows={total_rows})")
            }
            Self::OutputBufferTooSmall { needed, actual } => {
                write!(f, "PLE output buffer too small ({actual} < {needed})")
            }
            Self::InvalidArgument(reason) => write!(f, "invalid PLE store argument: {reason}"),
        }
    }
}

impl std::error::Error for PleStoreError {}

impl From<PleFormatError> for PleStoreError {
    fn from(e: PleFormatError) -> Self {
        Self::Format(e)
    }
}

impl From<DirectIoError> for PleStoreError {
    fn from(e: DirectIoError) -> Self {
        Self::DirectIo(e)
    }
}

impl From<ArenaError> for PleStoreError {
    fn from(e: ArenaError) -> Self {
        Self::Arena(e)
    }
}

/// Telemetry returned per lookup call (`0 B` heap allocation).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PleLookupStats {
    pub total_rows: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub sectors_read: usize,
    pub admissions: usize,
    pub evictions: usize,
    pub decay_shifts: u64,
}

/// Exact `8 B` metadata per cached PLE row slot (`68 B` NF4_G32 + `8 B` meta = `76 B/slot`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct PleCacheSlotMeta {
    row_id: u32,
    freq: u16,
    age: u8,
    valid: u8,
}

/// Fixed-capacity bounded `W-TinyLFU` 4-way set-associative RAM cache (`0 B` hot-loop heap alloc).
struct BoundedWTinyLfuPleCache {
    row_bytes: usize,
    allocated_sets: usize,
    active_sets: usize,
    meta: Vec<PleCacheSlotMeta>,
    payloads: Vec<u8>,
    doorkeeper: Vec<u64>,
    sketch: Vec<u16>,
    events_since_decay: usize,
    decay_shifts: u64,
    age_clock: u8,
}

impl BoundedWTinyLfuPleCache {
    fn new(row_bytes: usize, max_slots: usize) -> Result<Self, PleStoreError> {
        let allocated_sets = if max_slots < CACHE_WAYS {
            0
        } else {
            let raw_sets = max_slots / CACHE_WAYS;
            // Largest power of two <= raw_sets so set indexing is a pure bitmask with zero overflow
            1usize << (usize::BITS - 1 - raw_sets.leading_zeros())
        };
        let total_slots = allocated_sets
            .checked_mul(CACHE_WAYS)
            .ok_or(PleStoreError::InvalidArgument("cache slot count overflow"))?;
        let payload_len = total_slots
            .checked_mul(row_bytes)
            .ok_or(PleStoreError::InvalidArgument("cache payload bytes overflow"))?;
        Ok(Self {
            row_bytes,
            allocated_sets,
            active_sets: allocated_sets,
            meta: vec![PleCacheSlotMeta::default(); total_slots],
            payloads: vec![0u8; payload_len],
            doorkeeper: vec![0u64; DOORKEEPER_WORDS],
            sketch: vec![0u16; SKETCH_BUCKETS],
            events_since_decay: 0,
            decay_shifts: 0,
            age_clock: 0,
        })
    }

    #[inline]
    fn active_capacity_slots(&self) -> usize {
        self.active_sets.saturating_mul(CACHE_WAYS)
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.payloads
            .len()
            .saturating_add(self.meta.len().saturating_mul(core::mem::size_of::<PleCacheSlotMeta>()))
    }

    /// Invalidate all cached slots and zero frequency sketches / Doorkeeper bits in place (`0 B` alloc).
    fn clear_cache(&mut self) {
        for m in &mut self.meta {
            *m = PleCacheSlotMeta::default();
        }
        self.sketch.fill(0);
        self.doorkeeper.fill(0);
        self.events_since_decay = 0;
        self.age_clock = 0;
    }

    /// Bidirectionally resize backing `meta` / `payloads` `Vec`s (`allocated_sets` + `active_sets`)
    /// outside the token hot loop, releasing host RSS on shrink (`shrink_to_fit`) and restoring
    /// full capacity on wake re-expansion.
    fn resize_max_slots(&mut self, max_slots: usize) -> Result<usize, PleStoreError> {
        let target_sets = if max_slots < CACHE_WAYS {
            0
        } else {
            let raw_sets = max_slots / CACHE_WAYS;
            1usize << (usize::BITS - 1 - raw_sets.leading_zeros())
        };
        if target_sets < self.allocated_sets {
            let total_slots = target_sets
                .checked_mul(CACHE_WAYS)
                .ok_or(PleStoreError::InvalidArgument("cache slot count overflow"))?;
            let payload_len = total_slots
                .checked_mul(self.row_bytes)
                .ok_or(PleStoreError::InvalidArgument("cache payload bytes overflow"))?;
            self.clear_cache();
            self.meta.truncate(total_slots);
            self.meta.shrink_to_fit();
            self.payloads.truncate(payload_len);
            self.payloads.shrink_to_fit();
            self.allocated_sets = target_sets;
            self.active_sets = target_sets;
        } else if target_sets > self.allocated_sets {
            let total_slots = target_sets
                .checked_mul(CACHE_WAYS)
                .ok_or(PleStoreError::InvalidArgument("cache slot count overflow"))?;
            let payload_len = total_slots
                .checked_mul(self.row_bytes)
                .ok_or(PleStoreError::InvalidArgument("cache payload bytes overflow"))?;
            self.clear_cache();
            self.meta.resize(total_slots, PleCacheSlotMeta::default());
            self.payloads.resize(payload_len, 0u8);
            self.allocated_sets = target_sets;
            self.active_sets = target_sets;
        } else if self.active_sets != target_sets {
            self.clear_cache();
            self.active_sets = target_sets;
        }
        Ok(self.active_capacity_slots())
    }

    /// Resize active cache sets downward or upward within pre-allocated capacity (`0 B` heap alloc).
    fn set_active_max_slots(&mut self, max_slots: usize) {
        let target_sets = if max_slots < CACHE_WAYS || self.allocated_sets == 0 {
            0
        } else {
            let raw_sets = max_slots / CACHE_WAYS;
            let pow2 = 1usize << (usize::BITS - 1 - raw_sets.leading_zeros());
            pow2.min(self.allocated_sets)
        };
        if target_sets != self.active_sets {
            // Invalidate slots whose set index mask changes so no stale row_id collides
            for m in &mut self.meta {
                m.valid = 0;
                m.freq = 0;
            }
            self.active_sets = target_sets;
        }
    }

    #[inline]
    fn hash_row(row_id: u32) -> usize {
        let mut x = u64::from(row_id).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) as usize
    }

    #[inline]
    fn record_access(&mut self, row_id: u32) -> (u16, bool) {
        let h = Self::hash_row(row_id);
        let dk_bit_idx = h & ((DOORKEEPER_WORDS * 64) - 1);
        let dk_word = dk_bit_idx >> 6;
        let dk_mask = 1u64 << (dk_bit_idx & 63);
        let seen_before = (self.doorkeeper[dk_word] & dk_mask) != 0;
        self.doorkeeper[dk_word] |= dk_mask;

        let b0 = h & (SKETCH_BUCKETS - 1);
        let b1 = (h >> 12) & (SKETCH_BUCKETS - 1);
        if seen_before {
            self.sketch[b0] = self.sketch[b0].saturating_add(1).min(WTINYLFU_MAX_FREQ);
            self.sketch[b1] = self.sketch[b1].saturating_add(1).min(WTINYLFU_MAX_FREQ);
        }
        let est_freq = self.sketch[b0].min(self.sketch[b1]).saturating_add(1);

        let window = self.active_capacity_slots().saturating_mul(8).max(512);
        self.events_since_decay = self.events_since_decay.saturating_add(1);
        let mut shifted = false;
        if self.events_since_decay >= window {
            self.events_since_decay = 0;
            let _ = PleRamCachePolicy::wtinylfu_step(&mut self.sketch, 0, 0, false, true);
            for w in &mut self.doorkeeper {
                *w = 0;
            }
            for m in &mut self.meta {
                m.freq >>= 1;
            }
            self.decay_shifts = self.decay_shifts.saturating_add(1);
            shifted = true;
        }
        (est_freq, shifted)
    }

    #[inline]
    fn lookup(&mut self, row_id: u32) -> Option<&[u8]> {
        if self.active_sets == 0 {
            return None;
        }
        let set_idx = Self::hash_row(row_id) & (self.active_sets - 1);
        let base_slot = set_idx * CACHE_WAYS;
        for w in 0..CACHE_WAYS {
            let slot = base_slot + w;
            if self.meta[slot].valid != 0 && self.meta[slot].row_id == row_id {
                self.age_clock = self.age_clock.wrapping_add(1);
                self.meta[slot].age = self.age_clock;
                self.meta[slot].freq = self.meta[slot].freq.saturating_add(1).min(WTINYLFU_MAX_FREQ);
                let byte_off = slot * self.row_bytes;
                return Some(&self.payloads[byte_off..byte_off + self.row_bytes]);
            }
        }
        None
    }

    /// Attempt `W-TinyLFU` admission into the row's 4-way set. Returns `(admitted, evicted)`.
    #[inline]
    fn try_admit(&mut self, row_id: u32, cand_freq: u16, row_data: &[u8]) -> (bool, bool) {
        if self.active_sets == 0 || row_data.len() != self.row_bytes {
            return (false, false);
        }
        let set_idx = Self::hash_row(row_id) & (self.active_sets - 1);
        let base_slot = set_idx * CACHE_WAYS;

        // First check for duplicate or empty way (unconditional admission)
        let mut empty_slot: Option<usize> = None;
        let mut victim_slot = base_slot;
        let mut min_freq = u16::MAX;
        let mut oldest_age_dist = 0u8;

        for w in 0..CACHE_WAYS {
            let slot = base_slot + w;
            let m = self.meta[slot];
            if m.valid == 0 {
                if empty_slot.is_none() {
                    empty_slot = Some(slot);
                }
                continue;
            }
            if m.row_id == row_id {
                let off = slot * self.row_bytes;
                self.payloads[off..off + self.row_bytes].copy_from_slice(row_data);
                self.meta[slot].freq = m.freq.max(cand_freq).min(WTINYLFU_MAX_FREQ);
                return (true, false);
            }
            let age_dist = self.age_clock.wrapping_sub(m.age);
            if m.freq < min_freq || (m.freq == min_freq && age_dist >= oldest_age_dist) {
                min_freq = m.freq;
                oldest_age_dist = age_dist;
                victim_slot = slot;
            }
        }

        if let Some(slot) = empty_slot {
            self.age_clock = self.age_clock.wrapping_add(1);
            self.meta[slot] = PleCacheSlotMeta {
                row_id,
                freq: cand_freq.min(WTINYLFU_MAX_FREQ),
                age: self.age_clock,
                valid: 1,
            };
            let off = slot * self.row_bytes;
            self.payloads[off..off + self.row_bytes].copy_from_slice(row_data);
            return (true, false);
        }

        let admit = PleRamCachePolicy::wtinylfu_step(&mut [], cand_freq, min_freq, true, false);
        if !admit {
            return (false, false);
        }

        self.age_clock = self.age_clock.wrapping_add(1);
        self.meta[victim_slot] = PleCacheSlotMeta {
            row_id,
            freq: cand_freq.min(WTINYLFU_MAX_FREQ),
            age: self.age_clock,
            valid: 1,
        };
        let off = victim_slot * self.row_bytes;
        self.payloads[off..off + self.row_bytes].copy_from_slice(row_data);
        (true, true)
    }
}

/// Read-only `DHPLE001` `O_DIRECT` + bounded `W-TinyLFU` RAM cache PLE lookup store
/// (`0` `unsafe`, `0 B` hot-loop heap allocation).
pub struct PleDirectStore {
    header: PleFileHeader,
    shards: Vec<PleShardDescriptor>,
    quant: PleQuantKind,
    hasher: PleNgramHasher,
    reader: DirectArenaReader,
    io_scratch: AlignedArena,
    cache: BoundedWTinyLfuPleCache,
    last_budget_decision: PleRamBudgetDecision,
    max_cache_slots_override: Option<usize>,
}

impl PleDirectStore {
    /// Open a read-only `DHPLE001` file with bounded RAM cache strictly capped by
    /// [`PleRamCachePolicy::compute_budget`] (`<= min(2 GiB, 25% free RAM)`) and optional
    /// explicit `max_cache_slots_override` (clamped never to exceed the policy ceiling).
    pub fn open_read_only(
        path: &Path,
        require_o_direct: bool,
        ram_total_mib: f64,
        fixed_rss_mib: f64,
        desktop_extra_mib: f64,
        max_cache_slots_override: Option<usize>,
    ) -> Result<Self, PleStoreError> {
        let meta = std::fs::metadata(path)
            .map_err(|e| PleStoreError::Io(format!("stat '{}': {e}", path.display())))?;
        let file_len = meta.len();

        let mut reader = DirectArenaReader::open_read_only(
            path,
            PLE_MAX_BATCH_SECTORS as u32,
            require_o_direct,
            PLE_SECTOR_BYTES,
        )?;

        // Read header (sector 0) + 128-shard table (sector 1) via aligned 8 KiB scratch
        let mut meta_arena = AlignedArena::new_zeroed(PLE_PAYLOAD_OFFSET_BYTES as usize, PLE_SECTOR_BYTES)?;
        let reqs = [
            DirectReadReq {
                file_offset: 0,
                arena_offset: 0,
                byte_len: PLE_HEADER_BYTES,
            },
            DirectReadReq {
                file_offset: PLE_HEADER_BYTES as u64,
                arena_offset: PLE_HEADER_BYTES,
                byte_len: PLE_SHARD_TABLE_BYTES,
            },
        ];
        reader.read_batch_into_arena(&reqs, &mut meta_arena)?;

        let mut hdr_buf = [0u8; PLE_HEADER_BYTES];
        hdr_buf.copy_from_slice(&meta_arena.as_slice()[0..PLE_HEADER_BYTES]);
        let mut shard_buf = [0u8; PLE_SHARD_TABLE_BYTES];
        shard_buf.copy_from_slice(
            &meta_arena.as_slice()[PLE_HEADER_BYTES..PLE_HEADER_BYTES + PLE_SHARD_TABLE_BYTES],
        );

        let (header, shards) = validate_ple_metadata(file_len, &hdr_buf, &shard_buf)?;
        let quant = header
            .quant_kind_enum()
            .ok_or(PleFormatError::UnknownQuantKind {
                raw: header.quant_kind,
            })?;

        let row_bytes = quant
            .row_bytes_for_head_dim(header.head_dim)
            .ok_or(PleFormatError::InvalidTopology {
                reason: "unsupported generalized PLE head_dim",
            })?;
        let budget_dec = PleRamCachePolicy::compute_budget(ram_total_mib, fixed_rss_mib, desktop_extra_mib);
        // Never allow cache slots to exceed either policy ceiling or total_rows in file
        let policy_slots = if quant == PleQuantKind::Nf4G32 && header.head_dim == PLE_HEAD_DIM as u32 {
            budget_dec.max_cached_rows
        } else {
            let slot_bytes = row_bytes + core::mem::size_of::<PleCacheSlotMeta>();
            let budget_bytes = (budget_dec.budget_mib * 1024.0 * 1024.0).floor() as usize;
            budget_bytes / slot_bytes.max(PLE_CACHE_SLOT_BYTES)
        };
        let file_rows_usize = usize::try_from(header.total_rows).unwrap_or(usize::MAX);
        let mut target_slots = policy_slots.min(file_rows_usize);
        if let Some(ov) = max_cache_slots_override {
            target_slots = target_slots.min(ov);
        }

        let cache = BoundedWTinyLfuPleCache::new(row_bytes, target_slots)?;
        let io_scratch_len = PLE_MAX_BATCH_SECTORS
            .checked_mul(PLE_SECTOR_BYTES)
            .ok_or(PleStoreError::InvalidArgument("io_scratch len overflow"))?;
        let io_scratch = AlignedArena::new_zeroed(io_scratch_len, PLE_SECTOR_BYTES)?;

        let hasher = PleNgramHasher {
            eos_token_id: u64::from(header.eos_token_id),
            rows_per_shard: u64::from(header.rows_per_shard),
            layer_multipliers: header.layer_multipliers,
            head_vocab_sizes: header.head_vocab_sizes,
            head_offsets: header.head_offsets,
        };

        Ok(Self {
            header,
            shards,
            quant,
            hasher,
            reader,
            io_scratch,
            cache,
            last_budget_decision: budget_dec,
            max_cache_slots_override,
        })
    }

    #[must_use]
    pub fn header(&self) -> &PleFileHeader {
        &self.header
    }

    #[must_use]
    pub fn shards(&self) -> &[PleShardDescriptor] {
        &self.shards
    }

    #[must_use]
    pub const fn quant_kind(&self) -> PleQuantKind {
        self.quant
    }

    #[must_use]
    pub const fn hasher(&self) -> &PleNgramHasher {
        &self.hasher
    }

    #[must_use]
    pub const fn backend_kind(&self) -> DirectIoBackendKind {
        self.reader.backend_kind()
    }

    #[must_use]
    pub const fn o_direct_active(&self) -> bool {
        self.reader.o_direct_active()
    }

    #[must_use]
    pub fn active_cache_slots(&self) -> usize {
        self.cache.active_capacity_slots()
    }

    #[must_use]
    pub fn allocated_cache_bytes(&self) -> usize {
        self.cache.allocated_bytes()
    }

    #[must_use]
    pub const fn last_budget_decision(&self) -> PleRamBudgetDecision {
        self.last_budget_decision
    }

    /// Apply updated host RAM telemetry via [`PleRamCachePolicy::compute_budget`] (`0 B` hot-loop alloc),
    /// shrinking active cache capacity immediately under desktop RAM spikes or `NaN`/emergency reserve.
    pub fn apply_ram_budget(
        &mut self,
        ram_total_mib: f64,
        fixed_rss_mib: f64,
        desktop_extra_mib: f64,
    ) -> PleRamBudgetDecision {
        let dec = PleRamCachePolicy::compute_budget(ram_total_mib, fixed_rss_mib, desktop_extra_mib);
        self.last_budget_decision = dec;
        let max_slots = if self.quant == PleQuantKind::Nf4G32 {
            dec.max_cached_rows
        } else {
            let slot_bytes = self.quant.row_bytes() + core::mem::size_of::<PleCacheSlotMeta>();
            let budget_bytes = (dec.budget_mib * 1024.0 * 1024.0).floor() as usize;
            budget_bytes / slot_bytes.max(PLE_CACHE_SLOT_BYTES)
        };
        self.cache.set_active_max_slots(max_slots);
        dec
    }

    fn budget_mib_to_target_slots(&self, budget_mib: f64) -> usize {
        if !budget_mib.is_finite() || budget_mib <= 0.0 {
            return 0;
        }
        let capped_mib = budget_mib.min(PLE_MAX_CACHE_CAP_MIB);
        let slot_bytes = if self.quant == PleQuantKind::Nf4G32 {
            PLE_CACHE_SLOT_BYTES
        } else {
            (self.quant.row_bytes() + core::mem::size_of::<PleCacheSlotMeta>())
                .max(PLE_CACHE_SLOT_BYTES)
        };
        let budget_bytes = (capped_mib * 1024.0 * 1024.0).floor() as usize;
        let mut slots = budget_bytes / slot_bytes;
        let file_rows_usize = usize::try_from(self.header.total_rows).unwrap_or(usize::MAX);
        slots = slots.min(file_rows_usize);
        if let Some(ov) = self.max_cache_slots_override {
            slots = slots.min(ov);
        }
        slots
    }

    /// Bidirectionally resize the `W-TinyLFU` RAM cache (`allocated_sets` + `active_sets` + backing
    /// `meta`/`payloads` `Vec`s) to `budget_mib` MiB **outside the token hot loop**:
    /// - Non-finite or `<= 0.0` `budget_mib` clamps to `0` sets (`0` slots); finite budgets are
    ///   capped at [`PLE_MAX_CACHE_CAP_MIB`] (`2048.0 MiB`), `header.total_rows`, and
    ///   `max_cache_slots_override`.
    /// - Shrink calls `clear_cache()`, truncates, and `shrink_to_fit()`.
    /// - Wake re-expansion checks overflow, calls `clear_cache()`, and resizes backing `Vec`s.
    pub fn resize_to_budget_mib(&mut self, budget_mib: f64) -> Result<usize, PleStoreError> {
        let target_slots = self.budget_mib_to_target_slots(budget_mib);
        self.cache.resize_max_slots(target_slots)
    }

    /// Monotonic downward shrink convenience wrapper (`target_sets <= allocated_sets`): clamps
    /// requested capacity never to exceed current `allocated_sets` and delegates to
    /// [`Self::resize_to_budget_mib`], returning `self.active_cache_slots()`.
    pub fn shrink_to_budget_mib(&mut self, budget_mib: f64) -> usize {
        let current_allocated_slots = self.cache.allocated_sets.saturating_mul(CACHE_WAYS);
        let target_slots = self
            .budget_mib_to_target_slots(budget_mib)
            .min(current_allocated_slots);
        self.cache
            .resize_max_slots(target_slots)
            .unwrap_or_else(|_| self.active_cache_slots())
    }

    /// Invalidate all cached PLE slots and zero frequency sketches / Doorkeeper bits in place (`0 B` alloc).
    pub fn clear_cache(&mut self) {
        self.cache.clear_cache();
    }

    /// Zero-allocation dequantization of a single raw row slice (`68 B` NF4_G32 or `132 B` I8RowScale)
    /// into `dst_128`.
    #[inline]
    fn dequantize_row_slice(&self, raw: &[u8], dst_128: &mut [f32; PLE_HEAD_DIM]) {
        match self.quant {
            PleQuantKind::Nf4G32 => {
                let mut packed = [0u8; PLE_NF4_G32_ROW_BYTES];
                packed.copy_from_slice(&raw[..PLE_NF4_G32_ROW_BYTES]);
                Nf4G32Quantizer::dequantize_row_128(&packed, &self.header.nf4_codebook, dst_128);
            }
            PleQuantKind::I8RowScale => {
                let scale = f32::from_le_bytes([raw[128], raw[129], raw[130], raw[131]]);
                if !scale.is_finite() {
                    dst_128.fill(0.0);
                    return;
                }
                for i in 0..PLE_HEAD_DIM {
                    dst_128[i] = f32::from(raw[i] as i8) * scale;
                }
            }
        }
    }

    /// Lookup up to `16` arbitrary `row_ids` into `out_f32` (`len >= row_ids.len() * 128`) with
    /// **`0 B` heap allocation** (batched `4 KiB`-aligned cold miss gather + sector CRC32C check).
    pub fn lookup_rows_into(
        &mut self,
        row_ids: &[u64],
        out_f32: &mut [f32],
    ) -> Result<PleLookupStats, PleStoreError> {
        let count = row_ids.len();
        if count == 0 {
            return Ok(PleLookupStats::default());
        }
        if count > PLE_MAX_BATCH_SECTORS {
            return Err(PleStoreError::InvalidArgument(
                "lookup_rows_into supports at most 16 rows per zero-alloc batch",
            ));
        }
        let needed_elems = count
            .checked_mul(PLE_HEAD_DIM)
            .ok_or(PleStoreError::InvalidArgument("output element count overflow"))?;
        if out_f32.len() < needed_elems {
            return Err(PleStoreError::OutputBufferTooSmall {
                needed: needed_elems,
                actual: out_f32.len(),
            });
        }

        let mut stats = PleLookupStats {
            total_rows: count,
            ..PleLookupStats::default()
        };

        // Stack-only miss tracking (0 B heap allocation)
        #[derive(Clone, Copy, Default)]
        struct PendingMiss {
            out_idx: usize,
            row_id_u32: u32,
            cand_freq: u16,
            sector_slot: usize,
            in_sector_off: usize,
            row_bytes: usize,
        }

        let mut misses = [PendingMiss::default(); PLE_MAX_BATCH_SECTORS];
        let mut miss_count = 0usize;

        let mut unique_sector_indices = [0u64; PLE_MAX_BATCH_SECTORS];
        let mut read_reqs = [DirectReadReq {
            file_offset: 0,
            arena_offset: 0,
            byte_len: PLE_SECTOR_BYTES,
        }; PLE_MAX_BATCH_SECTORS];
        let mut unique_sectors = 0usize;

        for (idx, &row_id) in row_ids.iter().enumerate() {
            if row_id >= self.header.total_rows {
                return Err(PleStoreError::RowOutOfBounds {
                    row_id,
                    total_rows: self.header.total_rows,
                });
            }
            let row_u32 = u32::try_from(row_id)
                .map_err(|_| PleStoreError::InvalidArgument("row_id exceeds u32"))?;
            let (cand_freq, shifted) = self.cache.record_access(row_u32);
            if shifted {
                stats.decay_shifts = stats.decay_shifts.saturating_add(1);
            }

            if let Some(hit_bytes) = self.cache.lookup(row_u32) {
                let mut row_f32 = [0.0f32; PLE_HEAD_DIM];
                // Copy raw row bytes locally to avoid simultaneous borrow conflict with self
                let mut raw_copy = [0u8; PLE_I8_ROW_BYTES];
                let rlen = self.quant.row_bytes();
                raw_copy[..rlen].copy_from_slice(hit_bytes);
                self.dequantize_row_slice(&raw_copy[..rlen], &mut row_f32);
                let out_off = idx * PLE_HEAD_DIM;
                out_f32[out_off..out_off + PLE_HEAD_DIM].copy_from_slice(&row_f32);
                stats.cache_hits += 1;
            } else {
                let loc = ple_row_disk_location(&self.header, row_id)?;
                // Deduplicate sector read within this batch
                let mut found_slot: Option<usize> = None;
                for s in 0..unique_sectors {
                    if unique_sector_indices[s] == loc.sector_index {
                        found_slot = Some(s);
                        break;
                    }
                }
                let sector_slot = match found_slot {
                    Some(s) => s,
                    None => {
                        let s = unique_sectors;
                        unique_sector_indices[s] = loc.sector_index;
                        let arena_off = s
                            .checked_mul(PLE_SECTOR_BYTES)
                            .ok_or(PleStoreError::InvalidArgument("arena offset overflow"))?;
                        read_reqs[s] = DirectReadReq {
                            file_offset: loc.sector_file_offset,
                            arena_offset: arena_off,
                            byte_len: PLE_SECTOR_BYTES,
                        };
                        unique_sectors += 1;
                        s
                    }
                };
                misses[miss_count] = PendingMiss {
                    out_idx: idx,
                    row_id_u32: row_u32,
                    cand_freq,
                    sector_slot,
                    in_sector_off: loc.row_byte_offset_in_sector,
                    row_bytes: loc.row_bytes,
                };
                miss_count += 1;
                stats.cache_misses += 1;
            }
        }

        if unique_sectors > 0 {
            self.reader
                .read_batch_into_arena(&read_reqs[..unique_sectors], &mut self.io_scratch)?;
            stats.sectors_read = unique_sectors;

            // Validate every fetched sector's CRC32C fail-closed
            let scratch_slice = self.io_scratch.as_slice();
            for s in 0..unique_sectors {
                let off = s * PLE_SECTOR_BYTES;
                let mut sec_buf = [0u8; PLE_SECTOR_BYTES];
                sec_buf.copy_from_slice(&scratch_slice[off..off + PLE_SECTOR_BYTES]);
                let expected_idx = u32::try_from(unique_sector_indices[s])
                    .map_err(|_| PleFormatError::ArithmeticOverflow)?;
                let _ = validate_ple_sector_bytes(&sec_buf, expected_idx, self.quant)?;
            }

            // Dequantize each missed row into caller buffer and admit via W-TinyLFU
            for m in &misses[..miss_count] {
                let sec_off = m.sector_slot * PLE_SECTOR_BYTES;
                let row_start = sec_off
                    .checked_add(m.in_sector_off)
                    .ok_or(PleFormatError::ArithmeticOverflow)?;
                let row_end = row_start
                    .checked_add(m.row_bytes)
                    .ok_or(PleFormatError::ArithmeticOverflow)?;
                let mut raw_copy = [0u8; PLE_I8_ROW_BYTES];
                raw_copy[..m.row_bytes]
                    .copy_from_slice(&self.io_scratch.as_slice()[row_start..row_end]);

                let (admitted, evicted) =
                    self.cache
                        .try_admit(m.row_id_u32, m.cand_freq, &raw_copy[..m.row_bytes]);
                if admitted {
                    stats.admissions += 1;
                }
                if evicted {
                    stats.evictions += 1;
                }

                let mut row_f32 = [0.0f32; PLE_HEAD_DIM];
                self.dequantize_row_slice(&raw_copy[..m.row_bytes], &mut row_f32);
                let out_off = m.out_idx * PLE_HEAD_DIM;
                out_f32[out_off..out_off + PLE_HEAD_DIM].copy_from_slice(&row_f32);
            }
        }

        Ok(stats)
    }

    /// Hash `(w_curr, w_prev1, w_prev2, pos_in_segment)` into `16` `SplitMix64` PLE heads and
    /// gather/dequantize the concatenated `2048`-dim embedding directly into `out_2048` (`0 B` heap alloc).
    pub fn lookup_token_ple_into(
        &mut self,
        w_curr: u64,
        w_prev1: u64,
        w_prev2: u64,
        pos_in_segment: usize,
        out_2048: &mut [f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM],
    ) -> Result<PleLookupStats, PleStoreError> {
        let coords = self.hasher.hash_token_16(w_curr, w_prev1, w_prev2, pos_in_segment);
        let mut row_ids = [0u64; PLE_TOTAL_HEADS];
        for h in 0..PLE_TOTAL_HEADS {
            row_ids[h] = coords[h].global_row;
        }
        self.lookup_rows_into(&row_ids, out_2048)
    }

    /// Generalized `M03` PLE/Engram lookup supporting arbitrary `total_heads` (`1..=128`) and
    /// `head_dim` (`16..=1024`, multiple of `16`, e.g., `8 x 64`).
    pub fn lookup_token_ple_generic_into(
        &mut self,
        w_curr: u64,
        w_prev1: u64,
        w_prev2: u64,
        pos_in_segment: usize,
        out_f32: &mut [f32],
    ) -> Result<PleLookupStats, PleStoreError> {
        let total_heads = self.header.total_heads as usize;
        let head_dim = self.header.head_dim as usize;
        let needed = total_heads
            .checked_mul(head_dim)
            .ok_or(PleStoreError::InvalidArgument("generic PLE output overflow"))?;
        if out_f32.len() < needed {
            return Err(PleStoreError::OutputBufferTooSmall {
                needed,
                actual: out_f32.len(),
            });
        }
        let eos = u64::from(self.header.eos_token_id);
        let t_prev1 = if pos_in_segment >= 1 { w_prev1 } else { eos };
        let t_prev2 = if pos_in_segment >= 2 { w_prev2 } else { eos };
        let m0 = self.header.layer_multipliers[0];
        let m1 = self.header.layer_multipliers[1];
        let m2 = self.header.layer_multipliers[2];
        let h_bi = w_curr.wrapping_mul(m0) ^ t_prev1.wrapping_mul(m1);
        let h_tri = h_bi ^ t_prev2.wrapping_mul(m2);
        let half = total_heads / 2;

        let mut row_ids = Vec::with_capacity(total_heads);
        for h in 0..total_heads {
            let is_tri = h >= half && half > 0;
            let raw = if is_tri {
                splitmix64_step(h_tri.wrapping_add(h as u64))
            } else {
                splitmix64_step(h_bi.wrapping_add(h as u64))
            };
            let idx_slot = h % PLE_TOTAL_HEADS;
            let v_size = self.header.head_vocab_sizes[idx_slot].max(1);
            let offset = self.header.head_offsets[idx_slot];
            let global_row = (offset + (raw % v_size)) % self.header.total_rows.max(1);
            row_ids.push(global_row);
        }

        let mut stats = PleLookupStats {
            total_rows: total_heads,
            ..PleLookupStats::default()
        };
        let mut sec_buf = [0u8; PLE_SECTOR_BYTES];
        for (h, &row_id) in row_ids.iter().enumerate() {
            let loc = ple_row_disk_location(&self.header, row_id)?;
            let req = [DirectReadReq {
                file_offset: loc.sector_file_offset,
                arena_offset: 0,
                byte_len: PLE_SECTOR_BYTES,
            }];
            self.reader.read_batch_into_arena(&req, &mut self.io_scratch)?;
            sec_buf.copy_from_slice(&self.io_scratch.as_slice()[0..PLE_SECTOR_BYTES]);
            let expected_idx = u32::try_from(loc.sector_index)
                .map_err(|_| PleFormatError::ArithmeticOverflow)?;
            let trailer = validate_ple_sector_bytes_for_head_dim(
                &sec_buf,
                expected_idx,
                self.quant,
                self.header.head_dim,
            )?;
            if trailer.sector_index != expected_idx {
                return Err(PleFormatError::InvalidTopology {
                    reason: "ple sector trailer index mismatch",
                }
                .into());
            }
            stats.cache_misses += 1;
            stats.sectors_read += 1;

            let raw = &sec_buf[loc.row_byte_offset_in_sector..loc.row_byte_offset_in_sector + loc.row_bytes];
            let dst = &mut out_f32[h * head_dim..(h + 1) * head_dim];
            match self.quant {
                PleQuantKind::I8RowScale => {
                    let scale = f32::from_le_bytes([
                        raw[head_dim],
                        raw[head_dim + 1],
                        raw[head_dim + 2],
                        raw[head_dim + 3],
                    ]);
                    if scale.is_finite() {
                        for j in 0..head_dim {
                            dst[j] = f32::from(raw[j] as i8) * scale;
                        }
                    } else {
                        dst.fill(0.0);
                    }
                }
                PleQuantKind::Nf4G32 => {
                    let nibbles = head_dim / 2;
                    let super_scale =
                        daehan_core::f16_le_to_f32([raw[nibbles], raw[nibbles + 1]]);
                    let groups = head_dim.div_ceil(32);
                    for g in 0..groups {
                        let sb_byte = raw[nibbles + 2 + (g / 2)];
                        let sub_nibble = if g % 2 == 0 { sb_byte & 0x0F } else { (sb_byte >> 4) & 0x0F };
                        let g_scale = super_scale * (f32::from(sub_nibble) / 15.0);
                        let start = g * 32;
                        let end = (start + 32).min(head_dim);
                        for j in start..end {
                            let b = raw[j / 2];
                            let idx = if j % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F } as usize;
                            dst[j] = self.header.nf4_codebook[idx] * g_scale;
                        }
                    }
                }
            }
        }
        Ok(stats)
    }
}

/// Write a generalized `M03` `DHPLE001` file with arbitrary `total_heads` (`1..=128`) and
/// `head_dim` (`16..=1024`, multiple of `16`, e.g., `8 x 64`) in `I8RowScale` format.
pub fn write_dhple001_file_generic(
    path: &Path,
    ple_layer_idx: u16,
    total_heads: u32,
    head_dim: u32,
    eos_token_id: u32,
    vocab_size: u32,
    layer_multipliers: [u64; 3],
    head_vocab_sizes: [u64; PLE_TOTAL_HEADS],
    head_offsets: [u64; PLE_TOTAL_HEADS],
    rows_f32: &[Vec<f32>],
) -> Result<PleFileHeader, PleStoreError> {
    let quant = PleQuantKind::I8RowScale;
    let row_bytes = quant
        .row_bytes_for_head_dim(head_dim)
        .ok_or(PleFormatError::InvalidTopology {
            reason: "unsupported generalized head_dim",
        })?;
    let rps = quant
        .rows_per_sector_for_head_dim(head_dim)
        .ok_or(PleFormatError::InvalidTopology {
            reason: "unsupported generalized rows_per_sector",
        })? as u64;
    if rows_f32.is_empty() || rows_f32.iter().any(|r| r.len() != head_dim as usize) {
        return Err(PleStoreError::InvalidArgument(
            "rows_f32 must be non-empty and match head_dim",
        ));
    }
    let total_rows = rows_f32.len() as u64;
    let total_sectors = total_rows.div_ceil(rps);
    let shards = vec![PleShardDescriptor {
        shard_id: 0,
        row_count: total_rows as u32,
        row_start: 0,
        sector_start: 0,
        sector_count: total_sectors as u32,
        shard_crc32c: 0,
    }];
    let (shard_table_bytes, shard_table_crc) = encode_ple_shard_table(&shards)?;
    let mut header = PleFileHeader::new(
        quant,
        ple_layer_idx,
        1,
        total_rows as u32,
        total_rows,
        eos_token_id,
        vocab_size,
        layer_multipliers,
        head_vocab_sizes,
        head_offsets,
        shard_table_crc,
    );
    header.head_dim = head_dim;
    header.total_heads = total_heads;
    header.total_sectors = total_sectors;
    header.header_crc32c = header.compute_crc32c();

    let mut file = File::create(path)
        .map_err(|e| PleStoreError::Io(format!("create '{}': {e}", path.display())))?;
    file.write_all(&header.to_le_bytes())
        .map_err(|e| PleStoreError::Io(format!("write header: {e}")))?;
    file.write_all(&shard_table_bytes)
        .map_err(|e| PleStoreError::Io(format!("write shard table: {e}")))?;

    let d = head_dim as usize;
    let mut q_i8 = vec![0i8; d];
    for sec_idx in 0..total_sectors {
        let mut sector = [0u8; PLE_SECTOR_BYTES];
        let base_row = (sec_idx * rps) as usize;
        let valid_rows = ((total_rows - sec_idx * rps).min(rps)) as usize;
        for r in 0..valid_rows {
            let off = r * row_bytes;
            let scale = quantize_row_symmetric_i8(&rows_f32[base_row + r], &mut q_i8);
            for j in 0..d {
                sector[off + j] = q_i8[j] as u8;
            }
            sector[off + d..off + d + 4].copy_from_slice(&scale.to_le_bytes());
        }
        finalize_ple_sector_for_head_dim(
            &mut sector,
            sec_idx as u32,
            valid_rows as u16,
            quant,
            head_dim,
        )?;
        file.write_all(&sector)
            .map_err(|e| PleStoreError::Io(format!("write sector {sec_idx}: {e}")))?;
    }
    file.flush()
        .map_err(|e| PleStoreError::Io(format!("flush '{}': {e}", path.display())))?;
    Ok(header)
}

/// Build and write a validated `4 KiB`-aligned `DHPLE001` file on disk from `128`-dim `f32` rows
/// (`NF4_G32` `68 B/row` or `I8RowScale` `132 B/row`) with complete header, shard table, and sector CRC32Cs.
#[allow(clippy::too_many_arguments)]
pub fn write_dhple001_file(
    path: &Path,
    quant: PleQuantKind,
    ple_layer_idx: u16,
    num_shards: u32,
    rows_per_shard: u32,
    eos_token_id: u32,
    vocab_size: u32,
    layer_multipliers: [u64; 3],
    head_vocab_sizes: [u64; PLE_TOTAL_HEADS],
    head_offsets: [u64; PLE_TOTAL_HEADS],
    rows_f32: &[[f32; PLE_HEAD_DIM]],
) -> Result<PleFileHeader, PleStoreError> {
    if rows_f32.is_empty() {
        return Err(PleStoreError::InvalidArgument("rows_f32 must be non-empty"));
    }
    let total_rows = rows_f32.len() as u64;
    let rps = quant.rows_per_sector() as u64;
    let total_sectors = total_rows.div_ceil(rps);

    let mut shards = Vec::with_capacity(num_shards as usize);
    let mut assigned = 0u64;
    for s in 0..num_shards {
        let rem = total_rows.saturating_sub(assigned);
        let r_cnt = rem.min(u64::from(rows_per_shard)) as u32;
        if r_cnt == 0 {
            return Err(PleStoreError::InvalidArgument(
                "num_shards * rows_per_shard exceeds rows_f32 leaving empty shard",
            ));
        }
        let sec_start = assigned / rps;
        let sec_end = (assigned + u64::from(r_cnt)).div_ceil(rps);
        shards.push(PleShardDescriptor {
            shard_id: s,
            row_count: r_cnt,
            row_start: assigned,
            sector_start: sec_start,
            sector_count: (sec_end - sec_start) as u32,
            shard_crc32c: 0,
        });
        assigned += u64::from(r_cnt);
    }
    if assigned != total_rows {
        return Err(PleStoreError::InvalidArgument(
            "num_shards * rows_per_shard does not cover rows_f32",
        ));
    }

    let (shard_table_bytes, shard_table_crc) = encode_ple_shard_table(&shards)?;
    let header = PleFileHeader::new(
        quant,
        ple_layer_idx,
        num_shards,
        rows_per_shard,
        total_rows,
        eos_token_id,
        vocab_size,
        layer_multipliers,
        head_vocab_sizes,
        head_offsets,
        shard_table_crc,
    );

    let mut file = File::create(path)
        .map_err(|e| PleStoreError::Io(format!("create '{}': {e}", path.display())))?;
    file.write_all(&header.to_le_bytes())
        .map_err(|e| PleStoreError::Io(format!("write header: {e}")))?;
    file.write_all(&shard_table_bytes)
        .map_err(|e| PleStoreError::Io(format!("write shard table: {e}")))?;

    let row_bytes = quant.row_bytes();
    for sec_idx in 0..total_sectors {
        let mut sector = [0u8; PLE_SECTOR_BYTES];
        let base_row = (sec_idx * rps) as usize;
        let valid_rows = ((total_rows - sec_idx * rps).min(rps)) as usize;
        for r in 0..valid_rows {
            let off = r * row_bytes;
            let row_vec = &rows_f32[base_row + r];
            match quant {
                PleQuantKind::Nf4G32 => {
                    let mut packed = [0u8; PLE_NF4_G32_ROW_BYTES];
                    let _ = Nf4G32Quantizer::quantize_row_128(row_vec, &mut packed);
                    sector[off..off + PLE_NF4_G32_ROW_BYTES].copy_from_slice(&packed);
                }
                PleQuantKind::I8RowScale => {
                    let mut q_i8 = [0i8; PLE_HEAD_DIM];
                    let scale = quantize_row_symmetric_i8(row_vec, &mut q_i8);
                    for j in 0..PLE_HEAD_DIM {
                        sector[off + j] = q_i8[j] as u8;
                    }
                    sector[off + 128..off + 132].copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
        finalize_ple_sector(&mut sector, sec_idx as u32, valid_rows as u16, quant)?;
        file.write_all(&sector)
            .map_err(|e| PleStoreError::Io(format!("write sector {sec_idx}: {e}")))?;
    }
    file.flush()
        .map_err(|e| PleStoreError::Io(format!("flush '{}': {e}", path.display())))?;
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_contract::PLE_QWEN4_LAYER_MULTIPLIERS;

    struct FileCleanup(std::path::PathBuf);
    impl Drop for FileCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn test_ple_direct_store_nf4_and_i8_lookup_cache_and_ram_shrink() {
        let tmp_dir = std::env::current_dir().unwrap().join(".tmp");
        let _ = std::fs::create_dir_all(&tmp_dir);

        // 16 heads * 20 rows/head = 320 total rows (4 shards x 80 rows)
        let head_primes = [19u64; PLE_TOTAL_HEADS];
        let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
        for h in 0..PLE_TOTAL_HEADS {
            head_offsets[h] = (h as u64) * 20;
        }
        let mut rows = vec![[0.0f32; PLE_HEAD_DIM]; 320];
        for (r, row) in rows.iter_mut().enumerate() {
            for (d, slot) in row.iter_mut().enumerate() {
                let angle = ((r * 7 + d * 13) as f32) * 0.05;
                *slot = angle.sin() * 0.5 + (angle * 0.3).cos() * 0.2;
            }
        }

        for (tag, quant) in [("nf4", PleQuantKind::Nf4G32), ("i8", PleQuantKind::I8RowScale)] {
            let path = tmp_dir.join(format!(
                "ple_direct_store_{tag}_{}.daehan-ple",
                std::process::id()
            ));
            let _cleanup = FileCleanup(path.clone());

            write_dhple001_file(
                &path,
                quant,
                1,
                4,
                80,
                248_044,
                248_320,
                PLE_QWEN4_LAYER_MULTIPLIERS,
                head_primes,
                head_offsets,
                &rows,
            )
            .expect("write DHPLE001");

            let mut store = PleDirectStore::open_read_only(
                &path,
                false,
                31_744.0,
                22_405.12,
                0.0,
                Some(64),
            )
            .expect("open PleDirectStore");
            assert_eq!(store.active_cache_slots(), 64);

            let mut out1 = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
            let stats1 = store
                .lookup_token_ple_into(1512, 999, 888, 2, &mut out1)
                .expect("cold miss lookup");
            assert_eq!(stats1.total_rows, 16);
            assert_eq!(stats1.cache_misses, 16);
            assert!(stats1.sectors_read >= 1);

            // Second lookup of same token should hit warm W-TinyLFU cache
            let mut out2 = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
            let stats2 = store
                .lookup_token_ple_into(1512, 999, 888, 2, &mut out2)
                .expect("warm hit lookup");
            assert_eq!(stats2.cache_hits, 16);
            assert_eq!(stats2.cache_misses, 0);
            assert_eq!(stats2.sectors_read, 0);
            assert_eq!(out1, out2);

            // Verify cosine similarity against source rows is high (>= 0.99)
            let coords = store.hasher().hash_token_16(1512, 999, 888, 2);
            for h in 0..PLE_TOTAL_HEADS {
                let src = &rows[coords[h].global_row as usize];
                let got = &out1[h * PLE_HEAD_DIM..(h + 1) * PLE_HEAD_DIM];
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for i in 0..PLE_HEAD_DIM {
                    dot += f64::from(src[i]) * f64::from(got[i]);
                    na += f64::from(src[i]) * f64::from(src[i]);
                    nb += f64::from(got[i]) * f64::from(got[i]);
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                assert!(cos >= 0.99, "{tag} head {h} cosine {cos} < 0.99");
            }

            // Fail-closed RAM pressure (NaN) shrinks active cache slots to 0 while keeping cold reads working
            let dec = store.apply_ram_budget(f64::NAN, 22_405.12, 0.0);
            assert_eq!(dec.budget_mib, 0.0);
            assert_eq!(store.active_cache_slots(), 0);
            let mut out3 = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
            let stats3 = store
                .lookup_token_ple_into(1512, 999, 888, 2, &mut out3)
                .expect("zero-cache direct lookup");
            assert_eq!(stats3.cache_hits, 0);
            assert_eq!(stats3.cache_misses, 16);
            assert_eq!(out1, out3);

            // Bidirectional resize_to_budget_mib: physical shrink to 0, monotonic shrink_to_budget_mib,
            // and wake re-expansion back up to override cap (64 slots)
            let shrunk = store.shrink_to_budget_mib(0.0);
            assert_eq!(shrunk, 0);
            assert_eq!(store.active_cache_slots(), 0);
            assert_eq!(store.allocated_cache_bytes(), 0);
            // shrink_to_budget_mib MUST NOT grow past current allocated_sets (0)
            assert_eq!(store.shrink_to_budget_mib(256.0), 0);

            // Wake re-expansion via resize_to_budget_mib restores override-capped 64 slots
            let restored = store.resize_to_budget_mib(256.0).expect("wake re-expand");
            assert_eq!(restored, 64);
            assert_eq!(store.active_cache_slots(), 64);
            assert!(store.allocated_cache_bytes() > 0);
            // NaN budget clamps fail-closed to 0
            assert_eq!(store.resize_to_budget_mib(f64::NAN).unwrap(), 0);
            assert_eq!(store.allocated_cache_bytes(), 0);
            // Re-expand again and confirm clear_cache + warm lookup still match out1
            assert_eq!(store.resize_to_budget_mib(1024.0).unwrap(), 64);
            store.clear_cache();
            let mut out4 = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
            let s4 = store
                .lookup_token_ple_into(1512, 999, 888, 2, &mut out4)
                .expect("post-wake lookup");
            assert_eq!(s4.cache_misses, 16);
            assert_eq!(out4, out1);
            let s5 = store
                .lookup_token_ple_into(1512, 999, 888, 2, &mut out4)
                .expect("post-wake warm hit");
            assert_eq!(s5.cache_hits, 16);
        }
    }
}
