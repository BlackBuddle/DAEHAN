// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Tier-3 NVMe Asynchronous Layer-Lookahead Prefetcher (`l -> l + 3`) for `DHSLAB02` Cold Slabs.
//!
//! Pure safe Rust (`0` raw FFI blocks, `0` external crates): strictly read-only backing file or
//! raw partition (`PARTLABEL=daehan-hippocampus` or `FS_NOCOW_FL` arena), `2 MiB` / explicit `4 KiB`
//! extent alignment validation, single bounded worker thread (`sync_channel` + clean `Drop` join),
//! optional `CRC32C` verification, synchronous fallback, and `0-ULP` `Q24.40` parity helper.

use core::fmt;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use daehan_contract::crc32c;
use daehan_contract::tier3_pack::{CoActivationExtentHeader, LookaheadTelemetry};
use daehan_core::f32_to_q24_40;
use daehan_core::router_lookahead::{LookaheadDecision, RouterLookaheadPredictor};

pub const TIER3_EXTENT_ALIGN_BYTES: u64 = 2 * 1024 * 1024;
pub const TIER3_TEST_EXTENT_ALIGN_BYTES: u64 = 4 * 1024;
pub const DEFAULT_TIER3_LOOKAHEAD_LAYERS: usize = 3;
pub const DEFAULT_TIER3_MAX_CACHED_EXTENTS: usize = 32;
const MIN_TIER3_QUEUE_BOUND: usize = 16;
const MAX_TIER3_QUEUE_BOUND: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tier3PrefetchConfig {
    pub lookahead_layers: usize,
    pub max_cached_extents: usize,
    pub read_only: bool,
}

impl Default for Tier3PrefetchConfig {
    fn default() -> Self {
        Self {
            lookahead_layers: DEFAULT_TIER3_LOOKAHEAD_LAYERS,
            max_cached_extents: DEFAULT_TIER3_MAX_CACHED_EXTENTS,
            read_only: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tier3SlabExtent {
    pub layer_idx: u16,
    pub expert_id: u32,
    pub offset_bytes: u64,
    pub byte_len: usize,
    pub expected_crc32c: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tier3PrefetchTelemetry {
    pub requests_submitted: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub sync_fallbacks: u64,
    pub crc_failures: u64,
    pub bytes_prefetched: u64,
    pub last_prefetch_us: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tier3PrefetchError {
    ReadOnlyRequired,
    InvalidAlignment { align_bytes: u64 },
    UnalignedExtent { offset_bytes: u64, byte_len: usize, align_bytes: u64 },
    ExtentOutOfBounds { offset_bytes: u64, byte_len: usize, file_len: u64 },
    UnknownExtent { layer_idx: u16, expert_id: u32 },
    CrcMismatch { layer_idx: u16, expert_id: u32, expected: u32, actual: u32 },
    Io(String),
    LockPoisoned,
}

impl fmt::Display for Tier3PrefetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Tier3PrefetchError {}

#[derive(Debug)]
struct PrefetchSharedState {
    cache: HashMap<(u16, u32), Arc<Vec<u8>>>,
    fifo_order: VecDeque<(u16, u32)>,
    in_flight: HashSet<(u16, u32)>,
    max_cached_extents: usize,
    telemetry: Tier3PrefetchTelemetry,
}

impl PrefetchSharedState {
    fn new(max_cached_extents: usize) -> Self {
        let cap = max_cached_extents.max(1);
        Self {
            cache: HashMap::with_capacity(cap),
            fifo_order: VecDeque::with_capacity(cap),
            in_flight: HashSet::new(),
            max_cached_extents: cap,
            telemetry: Tier3PrefetchTelemetry::default(),
        }
    }

    fn insert_cached(&mut self, key: (u16, u32), bytes: Arc<Vec<u8>>) {
        if let Some(existing) = self.cache.get_mut(&key) {
            *existing = bytes;
            return;
        }
        while self.cache.len() >= self.max_cached_extents {
            let Some(evicted) = self.fifo_order.pop_front() else { break };
            self.cache.remove(&evicted);
        }
        self.cache.insert(key, bytes);
        self.fifo_order.push_back(key);
    }
}

enum WorkerMsg {
    Prefetch(Tier3SlabExtent),
}

fn read_exact_extent_from_file(file: &mut File, extent: Tier3SlabExtent) -> Result<Vec<u8>, Tier3PrefetchError> {
    file.seek(SeekFrom::Start(extent.offset_bytes)).map_err(|e| Tier3PrefetchError::Io(e.to_string()))?;
    let mut buf = vec![0u8; extent.byte_len];
    file.read_exact(&mut buf).map_err(|e| Tier3PrefetchError::Io(e.to_string()))?;
    if let Some(expected) = extent.expected_crc32c {
        let actual = crc32c(&buf);
        if actual != expected {
            return Err(Tier3PrefetchError::CrcMismatch {
                layer_idx: extent.layer_idx, expert_id: extent.expert_id, expected, actual,
            });
        }
    }
    Ok(buf)
}

fn resolve_backing_file_len(file: &mut File) -> Result<u64, Tier3PrefetchError> {
    let meta_len = file.metadata().map_err(|e| Tier3PrefetchError::Io(e.to_string()))?.len();
    if meta_len > 0 { return Ok(meta_len); }
    file.seek(SeekFrom::End(0)).map_err(|e| Tier3PrefetchError::Io(e.to_string()))
}

fn validate_extent(extent: Tier3SlabExtent, align_bytes: u64, file_len: u64) -> Result<(), Tier3PrefetchError> {
    if extent.byte_len == 0 || extent.offset_bytes % align_bytes != 0 {
        return Err(Tier3PrefetchError::UnalignedExtent {
            offset_bytes: extent.offset_bytes, byte_len: extent.byte_len, align_bytes,
        });
    }
    let end = extent.offset_bytes.checked_add(extent.byte_len as u64).ok_or(
        Tier3PrefetchError::ExtentOutOfBounds {
            offset_bytes: extent.offset_bytes, byte_len: extent.byte_len, file_len,
        },
    )?;
    if end > file_len {
        return Err(Tier3PrefetchError::ExtentOutOfBounds {
            offset_bytes: extent.offset_bytes, byte_len: extent.byte_len, file_len,
        });
    }
    Ok(())
}

/// Strictly read-only Tier-3 NVMe prefetcher (`l -> l + lookahead_layers`) with bounded worker
/// queue, `CRC32C` tamper rejection, and deterministic synchronous fallback.
#[derive(Debug)]
pub struct Tier3NvmePrefetcher {
    backing_path: PathBuf,
    config: Tier3PrefetchConfig,
    extent_align_bytes: u64,
    file_len: u64,
    extents_by_key: BTreeMap<(u16, u32), Tier3SlabExtent>,
    extents_by_layer: BTreeMap<u16, Vec<Tier3SlabExtent>>,
    sync_file: Mutex<File>,
    shared: Arc<(Mutex<PrefetchSharedState>, Condvar)>,
    shutdown: Arc<AtomicBool>,
    speculative_paused: Arc<AtomicBool>,
    speculative_paused_skips: Arc<AtomicU64>,
    lookahead: Option<Mutex<RouterLookaheadPredictor>>,
    tx: Option<SyncSender<WorkerMsg>>,
    worker: Option<JoinHandle<()>>,
}

impl Tier3NvmePrefetcher {
    pub fn open(path: impl AsRef<Path>, config: Tier3PrefetchConfig) -> Result<Self, Tier3PrefetchError> {
        Self::open_with_align(path, config, TIER3_EXTENT_ALIGN_BYTES)
    }

    pub fn open_with_align(
        path: impl AsRef<Path>, config: Tier3PrefetchConfig, extent_align_bytes: u64,
    ) -> Result<Self, Tier3PrefetchError> {
        if !config.read_only { return Err(Tier3PrefetchError::ReadOnlyRequired); }
        if extent_align_bytes < TIER3_TEST_EXTENT_ALIGN_BYTES || !extent_align_bytes.is_power_of_two() {
            return Err(Tier3PrefetchError::InvalidAlignment { align_bytes: extent_align_bytes });
        }
        let backing_path = path.as_ref().to_path_buf();
        let mut sync_file = File::open(&backing_path).map_err(|e| Tier3PrefetchError::Io(e.to_string()))?;
        let file_len = resolve_backing_file_len(&mut sync_file)?;
        let mut worker_file = File::open(&backing_path).map_err(|e| Tier3PrefetchError::Io(e.to_string()))?;

        let queue_bound = config.max_cached_extents.clamp(MIN_TIER3_QUEUE_BOUND, MAX_TIER3_QUEUE_BOUND);
        let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(queue_bound);
        let shared = Arc::new((Mutex::new(PrefetchSharedState::new(config.max_cached_extents)), Condvar::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (shared_w, shutdown_w) = (Arc::clone(&shared), Arc::clone(&shutdown));

        let worker = thread::Builder::new()
            .name("daehan-tier3-prefetch".to_owned())
            .spawn(move || {
                while let Ok(WorkerMsg::Prefetch(extent)) = rx.recv() {
                    if shutdown_w.load(Ordering::Acquire) { break; }
                    let key = (extent.layer_idx, extent.expert_id);
                    let t0 = Instant::now();
                    let read_res = read_exact_extent_from_file(&mut worker_file, extent);
                    let elapsed_us = t0.elapsed().as_micros() as u64;
                    let (lock, cv) = &*shared_w;
                    if let Ok(mut guard) = lock.lock() {
                        guard.in_flight.remove(&key);
                        match read_res {
                            Ok(buf) => {
                                guard.telemetry.bytes_prefetched = guard.telemetry.bytes_prefetched.saturating_add(buf.len() as u64);
                                guard.telemetry.last_prefetch_us = elapsed_us;
                                guard.insert_cached(key, Arc::new(buf));
                            }
                            Err(Tier3PrefetchError::CrcMismatch { .. }) => {
                                guard.telemetry.crc_failures = guard.telemetry.crc_failures.saturating_add(1);
                            }
                            Err(_) => {}
                        }
                        cv.notify_all();
                    }
                }
            })
            .map_err(|e| Tier3PrefetchError::Io(e.to_string()))?;

        Ok(Self {
            backing_path, config, extent_align_bytes, file_len,
            extents_by_key: BTreeMap::new(), extents_by_layer: BTreeMap::new(),
            sync_file: Mutex::new(sync_file), shared, shutdown,
            speculative_paused: Arc::new(AtomicBool::new(false)),
            speculative_paused_skips: Arc::new(AtomicU64::new(0)),
            lookahead: None,
            tx: Some(tx), worker: Some(worker),
        })
    }

    #[must_use] pub fn backing_path(&self) -> &Path { &self.backing_path }
    #[must_use] pub const fn config(&self) -> Tier3PrefetchConfig { self.config }
    #[must_use] pub const fn extent_align_bytes(&self) -> u64 { self.extent_align_bytes }
    #[must_use] pub const fn file_len(&self) -> u64 { self.file_len }

    /// Pause or resume speculative NVMe prefetching (e.g. while `game_mode_active == true`).
    pub fn set_speculative_paused(&self, paused: bool) {
        self.speculative_paused.store(paused, Ordering::Release);
        if let Some(ref pred_mtx) = self.lookahead {
            if let Ok(mut pred) = pred_mtx.lock() {
                pred.set_game_mode_active(paused);
            }
        }
    }

    #[must_use]
    pub fn is_speculative_paused(&self) -> bool {
        self.speculative_paused.load(Ordering::Acquire)
    }

    /// Game Mode alias for [`Self::set_speculative_paused`].
    pub fn set_game_mode_active(&self, active: bool) {
        self.set_speculative_paused(active);
    }

    #[must_use]
    pub fn is_game_mode_active(&self) -> bool {
        self.is_speculative_paused()
    }

    #[must_use]
    pub fn speculative_paused_skips(&self) -> u64 {
        self.speculative_paused_skips.load(Ordering::Acquire)
    }

    /// Attach an online `l -> l+3..4` [`RouterLookaheadPredictor`] for zero-alloc lookahead.
    pub fn attach_lookahead_predictor(&mut self, mut predictor: RouterLookaheadPredictor) {
        predictor.set_game_mode_active(self.is_speculative_paused());
        self.lookahead = Some(Mutex::new(predictor));
    }

    #[must_use]
    pub const fn has_lookahead_predictor(&self) -> bool {
        self.lookahead.is_some()
    }

    #[must_use]
    pub fn lookahead_telemetry(&self) -> Option<LookaheadTelemetry> {
        self.lookahead
            .as_ref()
            .and_then(|m| m.lock().ok().map(|p| p.telemetry()))
    }

    /// Validate a `DHPAK001` [`CoActivationExtentHeader`] against this prefetcher's alignment.
    pub fn validate_pack_header(&self, header: &CoActivationExtentHeader) -> Result<(), Tier3PrefetchError> {
        header.validate().map_err(|_| Tier3PrefetchError::InvalidAlignment {
            align_bytes: header.extent_align_bytes,
        })?;
        if header.extent_align_bytes != self.extent_align_bytes {
            return Err(Tier3PrefetchError::InvalidAlignment {
                align_bytes: header.extent_align_bytes,
            });
        }
        Ok(())
    }

    pub fn register_extent(&mut self, extent: Tier3SlabExtent) -> Result<(), Tier3PrefetchError> {
        validate_extent(extent, self.extent_align_bytes, self.file_len)?;
        self.extents_by_key.insert((extent.layer_idx, extent.expert_id), extent);
        let list = self.extents_by_layer.entry(extent.layer_idx).or_default();
        if let Some(slot) = list.iter_mut().find(|e| e.expert_id == extent.expert_id) {
            *slot = extent;
        } else {
            list.push(extent);
        }
        Ok(())
    }

    pub fn register_extents(&mut self, extents: &[Tier3SlabExtent]) -> Result<(), Tier3PrefetchError> {
        for &extent in extents { self.register_extent(extent)?; }
        Ok(())
    }

    pub fn submit_extent(&self, extent: Tier3SlabExtent) -> Result<bool, Tier3PrefetchError> {
        validate_extent(extent, self.extent_align_bytes, self.file_len)?;
        let Some(ref tx) = self.tx else { return Ok(false); };
        let key = (extent.layer_idx, extent.expert_id);
        let (lock, cv) = &*self.shared;
        {
            let mut guard = lock.lock().map_err(|_| Tier3PrefetchError::LockPoisoned)?;
            if guard.cache.contains_key(&key) || guard.in_flight.contains(&key) { return Ok(false); }
            guard.in_flight.insert(key);
        }
        match tx.try_send(WorkerMsg::Prefetch(extent)) {
            Ok(()) => {
                if let Ok(mut g) = lock.lock() {
                    g.telemetry.requests_submitted = g.telemetry.requests_submitted.saturating_add(1);
                }
                Ok(true)
            }
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                if let Ok(mut g) = lock.lock() { g.in_flight.remove(&key); cv.notify_all(); }
                Ok(false)
            }
        }
    }

    /// Submit non-blocking lookahead prefetches for `current_layer + 1 ..= current_layer + lookahead_layers`.
    pub fn prefetch_ahead(&self, current_layer: usize, expert_hints: &[u32]) -> usize {
        if self.is_speculative_paused() {
            self.speculative_paused_skips.fetch_add(1, Ordering::Relaxed);
            return 0;
        }
        if self.config.lookahead_layers == 0 { return 0; }
        let mut submitted = 0usize;
        for delta in 1..=self.config.lookahead_layers {
            let Some(target_u16) = current_layer.checked_add(delta).and_then(|v| u16::try_from(v).ok()) else { break };
            let Some(layer_extents) = self.extents_by_layer.get(&target_u16) else { continue };
            let mut matched_hint = false;
            for &eid in expert_hints {
                if let Some(&ext) = self.extents_by_key.get(&(target_u16, eid)) {
                    matched_hint = true;
                    if matches!(self.submit_extent(ext), Ok(true)) { submitted += 1; }
                }
            }
            if !matched_hint {
                for &ext in layer_extents {
                    if matches!(self.submit_extent(ext), Ok(true)) { submitted += 1; }
                }
            }
        }
        submitted
    }

    /// Submit explicit `(target_layer, expert_id)` lookahead targets unless speculative prefetch is paused.
    pub fn prefetch_targets(&self, targets: &[(u16, u32)]) -> usize {
        if self.is_speculative_paused() {
            self.speculative_paused_skips.fetch_add(1, Ordering::Relaxed);
            return 0;
        }
        let mut submitted = 0usize;
        for &(target_l, eid) in targets {
            if let Some(&ext) = self.extents_by_key.get(&(target_l, eid)) {
                if matches!(self.submit_extent(ext), Ok(true)) {
                    submitted += 1;
                }
            } else if let Some(layer_extents) = self.extents_by_layer.get(&target_l) {
                if let Some(&ext) = layer_extents.first() {
                    if matches!(self.submit_extent(ext), Ok(true)) {
                        submitted += 1;
                    }
                }
            }
        }
        submitted
    }

    /// Observe `current_layer` with an external [`RouterLookaheadPredictor`] (`l -> l+3..4`, `0` heap
    /// alloc) and asynchronously prefetch predicted extents unless paused or in Safe Baseline Fallback.
    pub fn prefetch_with_lookahead(
        &self,
        current_layer: usize,
        active_experts: &[(u32, f32)],
        predictor: &mut RouterLookaheadPredictor,
    ) -> (LookaheadDecision, usize) {
        let paused = self.is_speculative_paused();
        predictor.set_game_mode_active(paused);
        let mut target_buf = [(0u16, 0u32); 16];
        let dec = predictor.observe_and_predict_into(current_layer, active_experts, &mut target_buf);
        if paused || dec.fallback_triggered || dec.predicted_count == 0 {
            if paused {
                self.speculative_paused_skips.fetch_add(1, Ordering::Relaxed);
            }
            return (dec, 0);
        }
        let submitted = self.prefetch_targets(&target_buf[..dec.predicted_count]);
        (dec, submitted)
    }

    /// Run `l -> l+3..4` lookahead using the internally attached [`RouterLookaheadPredictor`], if any.
    pub fn prefetch_layer_lookahead(&self, current_layer: usize, active_experts: &[(u32, f32)]) -> usize {
        let Some(ref pred_mtx) = self.lookahead else { return 0; };
        let Ok(mut pred) = pred_mtx.lock() else { return 0; };
        let (_, submitted) = self.prefetch_with_lookahead(current_layer, active_experts, &mut pred);
        submitted
    }

    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let (lock, cv) = &*self.shared;
        let Ok(mut guard) = lock.lock() else { return false; };
        while !guard.in_flight.is_empty() {
            let now = Instant::now();
            if now >= deadline { return false; }
            let Ok((g, _)) = cv.wait_timeout(guard, deadline.saturating_duration_since(now)) else { return false; };
            guard = g;
        }
        true
    }

    pub fn fetch_extent(&self, layer_idx: u16, expert_id: u32) -> Result<Arc<Vec<u8>>, Tier3PrefetchError> {
        let extent = self.extents_by_key.get(&(layer_idx, expert_id)).copied()
            .ok_or(Tier3PrefetchError::UnknownExtent { layer_idx, expert_id })?;
        self.fetch_extent_or_fallback(extent)
    }

    pub fn fetch_extent_or_fallback(&self, extent: Tier3SlabExtent) -> Result<Arc<Vec<u8>>, Tier3PrefetchError> {
        validate_extent(extent, self.extent_align_bytes, self.file_len)?;
        let key = (extent.layer_idx, extent.expert_id);
        let (lock, _) = &*self.shared;
        {
            let mut guard = lock.lock().map_err(|_| Tier3PrefetchError::LockPoisoned)?;
            if let Some(hit) = guard.cache.get(&key).cloned() {
                if hit.len() == extent.byte_len {
                    if let Some(expected) = extent.expected_crc32c {
                        let actual = crc32c(&hit);
                        if actual != expected {
                            guard.telemetry.crc_failures = guard.telemetry.crc_failures.saturating_add(1);
                            return Err(Tier3PrefetchError::CrcMismatch {
                                layer_idx: extent.layer_idx, expert_id: extent.expert_id, expected, actual,
                            });
                        }
                    }
                    guard.telemetry.cache_hits = guard.telemetry.cache_hits.saturating_add(1);
                    return Ok(hit);
                }
            }
            guard.telemetry.cache_misses = guard.telemetry.cache_misses.saturating_add(1);
            guard.telemetry.sync_fallbacks = guard.telemetry.sync_fallbacks.saturating_add(1);
        }
        Ok(Arc::new(self.read_direct_uncached(extent)?))
    }

    pub fn read_direct_uncached(&self, extent: Tier3SlabExtent) -> Result<Vec<u8>, Tier3PrefetchError> {
        validate_extent(extent, self.extent_align_bytes, self.file_len)?;
        let mut file = self.sync_file.lock().map_err(|_| Tier3PrefetchError::LockPoisoned)?;
        match read_exact_extent_from_file(&mut file, extent) {
            Ok(buf) => Ok(buf),
            Err(err @ Tier3PrefetchError::CrcMismatch { .. }) => {
                if let Ok(mut g) = self.shared.0.lock() {
                    g.telemetry.crc_failures = g.telemetry.crc_failures.saturating_add(1);
                }
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    #[must_use]
    pub fn telemetry(&self) -> Tier3PrefetchTelemetry {
        self.shared.0.lock().map(|g| g.telemetry).unwrap_or_default()
    }

    #[must_use]
    pub fn cached_extent_count(&self) -> usize {
        self.shared.0.lock().map(|g| g.cache.len()).unwrap_or(0)
    }

    pub fn clear_cache(&self) {
        if let Ok(mut g) = self.shared.0.lock() {
            g.cache.clear();
            g.fifo_order.clear();
        }
    }
}

impl Drop for Tier3NvmePrefetcher {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        drop(self.tx.take());
        if let Some(handle) = self.worker.take() { let _ = handle.join(); }
    }
}

/// Strictly-associative `Q24.40` (`i64`) accumulator over `f32` weights (`0-ULP` parity helper).
#[must_use]
pub fn accumulate_q24_40_slice(weights: &[f32], scale: f32) -> i64 {
    weights.iter().fold(0i64, |acc, &w| acc.saturating_add(f32_to_q24_40(w * scale).0))
}

/// Decode little-endian `f32` words from a raw slab byte slice and accumulate in `Q24.40` (`i64`).
#[must_use]
pub fn accumulate_q24_40_le_f32_bytes(bytes: &[u8], scale: f32) -> i64 {
    bytes.chunks_exact(4).fold(0i64, |acc, c| {
        let w = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        acc.saturating_add(f32_to_q24_40(w * scale).0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    fn temp_slab_path(tag: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().and_then(|p| p.parent())
            .expect("root").join("target").join("test_tmp");
        let _ = fs::create_dir_all(&dir);
        dir.join(format!("tier3_{tag}_{}.slab", std::process::id()))
    }

    #[test]
    fn test_rejects_non_readonly_and_unaligned_extents() {
        let p = temp_slab_path("reject");
        fs::write(&p, vec![0u8; 16 * 1024]).expect("write");
        let rw_cfg = Tier3PrefetchConfig { read_only: false, ..Tier3PrefetchConfig::default() };
        assert_eq!(
            Tier3NvmePrefetcher::open_with_align(&p, rw_cfg, TIER3_TEST_EXTENT_ALIGN_BYTES).unwrap_err(),
            Tier3PrefetchError::ReadOnlyRequired
        );
        let mut pf = Tier3NvmePrefetcher::open_with_align(&p, Tier3PrefetchConfig::default(), TIER3_TEST_EXTENT_ALIGN_BYTES).expect("open");
        let bad = Tier3SlabExtent { layer_idx: 1, expert_id: 0, offset_bytes: 512, byte_len: 4096, expected_crc32c: None };
        assert!(matches!(pf.register_extent(bad), Err(Tier3PrefetchError::UnalignedExtent { .. })));
        drop(pf);
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn test_async_lookahead_q24_40_parity_and_crc_tamper_guard() {
        let p = temp_slab_path("parity");
        let stride = TIER3_TEST_EXTENT_ALIGN_BYTES as usize;
        let mut file_bytes = Vec::with_capacity(stride * 5);
        let mut extents = Vec::new();
        for layer in 0..5u16 {
            let mut blk = vec![0u8; stride];
            for i in 0..(stride / 4) {
                let val = ((layer as f32) + 0.125) * ((i % 17) as f32 - 8.0) * 0.0625;
                blk[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
            extents.push(Tier3SlabExtent {
                layer_idx: layer, expert_id: 7, offset_bytes: (layer as u64) * TIER3_TEST_EXTENT_ALIGN_BYTES,
                byte_len: stride, expected_crc32c: Some(crc32c(&blk)),
            });
            file_bytes.extend_from_slice(&blk);
        }
        File::create(&p).expect("create").write_all(&file_bytes).expect("write");

        let mut pf = Tier3NvmePrefetcher::open_with_align(&p, Tier3PrefetchConfig::default(), TIER3_TEST_EXTENT_ALIGN_BYTES).expect("open");
        pf.register_extents(&extents).expect("register");
        assert_eq!(pf.prefetch_ahead(0, &[7]), 3);
        assert!(pf.wait_idle(Duration::from_secs(2)));
        for layer in 1..=3u16 {
            let pref = pf.fetch_extent(layer, 7).expect("hit");
            let dir = pf.read_direct_uncached(extents[layer as usize]).expect("dir");
            let qp = accumulate_q24_40_le_f32_bytes(&pref, 0.75);
            assert_eq!(qp, accumulate_q24_40_le_f32_bytes(&dir, 0.75));
            let f32s: Vec<f32> = dir.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            assert_eq!(qp, accumulate_q24_40_slice(&f32s, 0.75));
        }
        let _fallback = pf.fetch_extent(4, 7).expect("fallback");
        let mut bad = extents[2];
        bad.expected_crc32c = bad.expected_crc32c.map(|c| c ^ 0xFFFF_FFFF);
        assert!(matches!(pf.fetch_extent_or_fallback(bad), Err(Tier3PrefetchError::CrcMismatch { .. })));
        let tel = pf.telemetry();
        assert_eq!((tel.cache_hits, tel.sync_fallbacks, tel.crc_failures), (3, 1, 1));
        assert!(tel.bytes_prefetched >= (stride * 3) as u64);

        // Game Mode pause must suppress speculative prefetching cleanly.
        pf.set_game_mode_active(true);
        assert!(pf.is_game_mode_active());
        assert_eq!(pf.prefetch_ahead(0, &[7]), 0);
        assert!(pf.speculative_paused_skips() >= 1);
        pf.set_game_mode_active(false);
        assert!(!pf.is_game_mode_active());
        drop(pf);
        let _ = fs::remove_file(&p);
    }
}
