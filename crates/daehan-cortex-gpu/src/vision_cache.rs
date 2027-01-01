// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `M28` — 8-slot SHA-256 content-hash LRU [`VisionEmbeddingCache`] (`0 B` permanent GPU VRAM),
//! aspect-preserving [`clamp_image_token_budget`] (`default 768`), and RAII
//! [`VisionBorrowCoordinator`] / [`VisionVramBorrowGuard`] ensuring `0` chunk leak even on `Err`
//! (`0` unsafe, `0` external crates).

use core::fmt;

use daehan_contract::{sha256, BorrowGuardToken, Sha256};

use crate::hot_kernels::HotGpuModelRuntime;
use crate::port::HotCortexPort;

/// Default LRU slot count for [`VisionEmbeddingCache`] (`8` recent screen/camera frames).
pub const VISION_CACHE_DEFAULT_SLOTS: usize = 8;

/// Default maximum post-merger visual token budget per image (`768` tokens).
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 768;

/// Aspect-preserving ViT grid budget computed by [`clamp_image_token_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageTokenBudget {
    pub orig_w: usize,
    pub orig_h: usize,
    pub resized_w: usize,
    pub resized_h: usize,
    pub merged_w: usize,
    pub merged_h: usize,
    pub token_count: usize,
    pub max_tokens: usize,
    pub was_clamped: bool,
}

/// Compute aspect-preserving `(resized_w, resized_h)` aligned to `patch_size * merge_size`
/// such that `merged_w * merged_h <= max_tokens` (`default 768`).
///
/// Fails closed on zero inputs or arithmetic overflow.
pub fn clamp_image_token_budget(
    w: usize,
    h: usize,
    patch_size: usize,
    merge_size: usize,
    max_tokens: usize,
) -> Result<ImageTokenBudget, String> {
    if w == 0 || h == 0 {
        return Err("image width and height must be non-zero".to_owned());
    }
    if patch_size == 0 || merge_size == 0 {
        return Err("patch_size and merge_size must be non-zero".to_owned());
    }
    if max_tokens == 0 {
        return Err("max_tokens must be >= 1".to_owned());
    }
    let grid_factor = patch_size
        .checked_mul(merge_size)
        .ok_or_else(|| "patch_size * merge_size overflow".to_owned())?;

    let nat_mw = ((w as f64) / (grid_factor as f64)).round().max(1.0) as usize;
    let nat_mh = ((h as f64) / (grid_factor as f64)).round().max(1.0) as usize;
    let nat_tokens = nat_mw.saturating_mul(nat_mh);

    let (mut mw, mut mh, was_clamped) = if nat_tokens <= max_tokens {
        (nat_mw, nat_mh, false)
    } else {
        let scale = ((max_tokens as f64) / ((nat_mw as f64) * (nat_mh as f64))).sqrt();
        let sw = ((nat_mw as f64) * scale).floor().max(1.0) as usize;
        let sh = ((nat_mh as f64) * scale).floor().max(1.0) as usize;
        (sw, sh, true)
    };

    // Strict cap guarantee even for extreme aspect ratios where one edge clamped to 1.
    while mw.saturating_mul(mh) > max_tokens {
        if mw >= mh && mw > 1 {
            mw -= 1;
        } else if mh > 1 {
            mh -= 1;
        } else {
            break;
        }
    }

    let resized_w = mw
        .checked_mul(grid_factor)
        .ok_or_else(|| "resized_w overflow".to_owned())?;
    let resized_h = mh
        .checked_mul(grid_factor)
        .ok_or_else(|| "resized_h overflow".to_owned())?;
    let token_count = mw
        .checked_mul(mh)
        .ok_or_else(|| "token_count overflow".to_owned())?;

    Ok(ImageTokenBudget {
        orig_w: w,
        orig_h: h,
        resized_w,
        resized_h,
        merged_w: mw,
        merged_h: mh,
        token_count,
        max_tokens,
        was_clamped,
    })
}

/// Compute a 256-bit SHA-256 content hash over `(width, height, max_image_tokens, rgb24)`
/// so identical frames hit the cache in `O(1)` without colliding across different token caps.
#[must_use]
pub fn compute_image_content_hash(
    width: usize,
    height: usize,
    rgb24: &[u8],
    max_image_tokens: usize,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"DHVISCACHE01");
    h.update(&(width as u64).to_le_bytes());
    h.update(&(height as u64).to_le_bytes());
    h.update(&(max_image_tokens as u64).to_le_bytes());
    h.update(rgb24);
    h.finalize()
}

/// Convenience raw-byte SHA-256 content hash for pre-encoded image payloads.
#[must_use]
pub fn compute_raw_image_sha256(bytes: &[u8]) -> [u8; 32] {
    sha256(bytes)
}

/// Host-RAM cached ViT visual embedding (`0 B` permanent GPU VRAM).
#[derive(Debug, Clone, PartialEq)]
pub struct CachedVisionEmbedding {
    pub content_hash: [u8; 32],
    pub orig_width: usize,
    pub orig_height: usize,
    pub resized_width: usize,
    pub resized_height: usize,
    pub token_count: usize,
    pub hidden_dim: usize,
    pub embeddings: Vec<f32>,
}

impl CachedVisionEmbedding {
    /// Approximate host-RAM footprint of the cached embedding tensor.
    #[inline]
    #[must_use]
    pub fn host_ram_bytes(&self) -> usize {
        self.embeddings.len().saturating_mul(core::mem::size_of::<f32>())
    }
}

/// Telemetry counters for [`VisionEmbeddingCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident_slots: usize,
    pub capacity: usize,
    pub host_ram_bytes: usize,
    /// Permanent GPU VRAM footprint (always `0` by invariant).
    pub gpu_vram_bytes: usize,
}

#[derive(Debug, Clone)]
struct CacheSlot {
    entry: CachedVisionEmbedding,
    last_used_tick: u64,
}

/// Fixed-capacity (`default 8`) SHA-256 content-hash LRU cache storing host-RAM ViT embeddings
/// (`0 ms` re-encode on identical screen/camera frames, `0 B` permanent GPU VRAM).
#[derive(Debug, Clone)]
pub struct VisionEmbeddingCache {
    capacity: usize,
    tick: u64,
    slots: Vec<CacheSlot>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for VisionEmbeddingCache {
    fn default() -> Self {
        Self::new_default()
    }
}

impl VisionEmbeddingCache {
    /// Construct an 8-slot default LRU cache.
    #[must_use]
    pub fn new_default() -> Self {
        Self::with_capacity(VISION_CACHE_DEFAULT_SLOTS)
    }

    /// Construct an LRU cache with explicit `capacity` (clamped to `>= 1`).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            tick: 0,
            slots: Vec::with_capacity(cap),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Look up `content_hash`, promoting the slot to MRU on hit.
    pub fn get(&mut self, content_hash: &[u8; 32]) -> Option<&CachedVisionEmbedding> {
        let pos = self
            .slots
            .iter()
            .position(|s| &s.entry.content_hash == content_hash);
        if let Some(idx) = pos {
            self.tick = self.tick.wrapping_add(1);
            self.slots[idx].last_used_tick = self.tick;
            self.hits = self.hits.saturating_add(1);
            return Some(&self.slots[idx].entry);
        }
        self.misses = self.misses.saturating_add(1);
        None
    }

    /// Insert or refresh a [`CachedVisionEmbedding`], evicting the least-recently-used slot when full.
    pub fn insert(&mut self, entry: CachedVisionEmbedding) -> usize {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if let Some(idx) = self
            .slots
            .iter()
            .position(|s| s.entry.content_hash == entry.content_hash)
        {
            self.slots[idx].entry = entry;
            self.slots[idx].last_used_tick = now;
            return idx;
        }
        if self.slots.len() < self.capacity {
            self.slots.push(CacheSlot {
                entry,
                last_used_tick: now,
            });
            return self.slots.len() - 1;
        }
        // Evict strictly the slot with the smallest `last_used_tick`.
        let mut lru_idx = 0usize;
        let mut min_tick = self.slots[0].last_used_tick;
        for (i, slot) in self.slots.iter().enumerate().skip(1) {
            if slot.last_used_tick < min_tick {
                min_tick = slot.last_used_tick;
                lru_idx = i;
            }
        }
        self.slots[lru_idx] = CacheSlot {
            entry,
            last_used_tick: now,
        };
        self.evictions = self.evictions.saturating_add(1);
        lru_idx
    }

    /// Return `(entry, cache_hit)`. On hit, `encode_fn` is NOT invoked (`0 ms` ViT re-encode).
    pub fn get_or_encode_with<E, F>(
        &mut self,
        content_hash: [u8; 32],
        encode_fn: F,
    ) -> Result<(&CachedVisionEmbedding, bool), E>
    where
        F: FnOnce() -> Result<CachedVisionEmbedding, E>,
    {
        if let Some(idx) = self
            .slots
            .iter()
            .position(|s| s.entry.content_hash == content_hash)
        {
            self.tick = self.tick.wrapping_add(1);
            self.slots[idx].last_used_tick = self.tick;
            self.hits = self.hits.saturating_add(1);
            return Ok((&self.slots[idx].entry, true));
        }
        self.misses = self.misses.saturating_add(1);
        let mut built = encode_fn()?;
        built.content_hash = content_hash;
        let idx = self.insert(built);
        Ok((&self.slots[idx].entry, false))
    }

    /// Snapshot cache statistics (`gpu_vram_bytes` is always `0`).
    #[must_use]
    pub fn stats(&self) -> VisionCacheStats {
        let host_ram_bytes = self
            .slots
            .iter()
            .map(|s| s.entry.host_ram_bytes())
            .sum();
        VisionCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            resident_slots: self.slots.len(),
            capacity: self.capacity,
            host_ram_bytes,
            gpu_vram_bytes: 0,
        }
    }
}

/// Coordination interface invoking `borrow_vram_begin` / `borrow_vram_end` for transient ViT passes.
pub trait VisionBorrowCoordinator {
    fn borrow_vram_begin(&mut self, needed_bytes: u64) -> Result<BorrowGuardToken, String>;
    fn borrow_vram_end(&mut self, token: BorrowGuardToken) -> Result<usize, String>;
}

/// Live adapter bridging [`HotGpuModelRuntime`] + [`HotCortexPort`] to [`VisionBorrowCoordinator`].
pub struct RuntimeVisionBorrowCoordinator<'a> {
    pub runtime: &'a mut HotGpuModelRuntime,
    pub cortex: &'a mut dyn HotCortexPort,
}

impl VisionBorrowCoordinator for RuntimeVisionBorrowCoordinator<'_> {
    fn borrow_vram_begin(&mut self, needed_bytes: u64) -> Result<BorrowGuardToken, String> {
        self.runtime.borrow_vram_begin(self.cortex, needed_bytes)
    }

    fn borrow_vram_end(&mut self, token: BorrowGuardToken) -> Result<usize, String> {
        self.runtime.borrow_vram_end(self.cortex, token)
    }
}

/// RAII guard guaranteeing `borrow_vram_end` is invoked even on `Err`, early return, or panic unwind
/// (`0` VRAM chunk leak).
pub struct VisionVramBorrowGuard<'a, C: VisionBorrowCoordinator + ?Sized> {
    coord: &'a mut C,
    token: Option<BorrowGuardToken>,
}

impl<'a, C: VisionBorrowCoordinator + ?Sized> VisionVramBorrowGuard<'a, C> {
    /// Acquire transient VRAM via `borrow_vram_begin(needed_bytes)`.
    pub fn acquire(coord: &'a mut C, needed_bytes: u64) -> Result<Self, String> {
        let token = coord.borrow_vram_begin(needed_bytes)?;
        Ok(Self {
            coord,
            token: Some(token),
        })
    }

    #[inline]
    #[must_use]
    pub fn token(&self) -> BorrowGuardToken {
        self.token.expect("VisionVramBorrowGuard token still active")
    }

    /// Explicitly release the borrowed VRAM and surface any `borrow_vram_end` error.
    pub fn release(mut self) -> Result<usize, String> {
        match self.token.take() {
            Some(tok) => self.coord.borrow_vram_end(tok),
            None => Ok(0),
        }
    }
}

impl<C: VisionBorrowCoordinator + ?Sized> Drop for VisionVramBorrowGuard<'_, C> {
    fn drop(&mut self) {
        if let Some(tok) = self.token.take() {
            let _ = self.coord.borrow_vram_end(tok);
        }
    }
}

/// Error returned by [`with_borrowed_vision_vram`] / [`encode_image_cached_with_borrow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionBorrowExecError<E> {
    BorrowBeginFailed(String),
    BorrowEndFailed(String),
    EncodeFailed {
        encode_err: E,
        borrow_end_err: Option<String>,
    },
}

impl<E: fmt::Display> fmt::Display for VisionBorrowExecError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BorrowBeginFailed(msg) => write!(f, "borrow_vram_begin failed: {msg}"),
            Self::BorrowEndFailed(msg) => write!(f, "borrow_vram_end failed: {msg}"),
            Self::EncodeFailed {
                encode_err,
                borrow_end_err: None,
            } => write!(f, "vision encode failed (VRAM cleanly returned): {encode_err}"),
            Self::EncodeFailed {
                encode_err,
                borrow_end_err: Some(end_err),
            } => write!(
                f,
                "vision encode failed ({encode_err}); borrow_vram_end also failed ({end_err})"
            ),
        }
    }
}

impl<E: fmt::Display + fmt::Debug> std::error::Error for VisionBorrowExecError<E> {}

/// Execute `op` while holding a transient `borrow_vram` lease, guaranteeing `borrow_vram_end`
/// runs on BOTH `Ok` and `Err` paths (`0` chunk leak).
pub fn with_borrowed_vision_vram<C, T, E, F>(
    coord: &mut C,
    needed_bytes: u64,
    op: F,
) -> Result<T, VisionBorrowExecError<E>>
where
    C: VisionBorrowCoordinator + ?Sized,
    F: FnOnce(BorrowGuardToken) -> Result<T, E>,
{
    let guard = VisionVramBorrowGuard::acquire(coord, needed_bytes)
        .map_err(VisionBorrowExecError::BorrowBeginFailed)?;
    let tok = guard.token();
    match op(tok) {
        Ok(val) => {
            guard
                .release()
                .map_err(VisionBorrowExecError::BorrowEndFailed)?;
            Ok(val)
        }
        Err(encode_err) => {
            let borrow_end_err = guard.release().err();
            Err(VisionBorrowExecError::EncodeFailed {
                encode_err,
                borrow_end_err,
            })
        }
    }
}

/// Combined `M28` cache + transient `borrow_vram` ViT execution:
/// - On cache HIT: returns immediately (`0` VRAM borrow, `0 ms` ViT re-encode).
/// - On cache MISS: borrows `needed_vram_bytes`, runs `encode_fn`, unconditionally releases
///   VRAM even if `encode_fn` fails (`0` leak), and stores the host-RAM embedding on success.
pub fn encode_image_cached_with_borrow<'a, C, E, F>(
    cache: &'a mut VisionEmbeddingCache,
    coord: &mut C,
    content_hash: [u8; 32],
    needed_vram_bytes: u64,
    encode_fn: F,
) -> Result<(&'a CachedVisionEmbedding, bool), VisionBorrowExecError<E>>
where
    C: VisionBorrowCoordinator + ?Sized,
    F: FnOnce(BorrowGuardToken) -> Result<CachedVisionEmbedding, E>,
{
    if let Some(idx) = cache
        .slots
        .iter()
        .position(|s| s.entry.content_hash == content_hash)
    {
        cache.tick = cache.tick.wrapping_add(1);
        cache.slots[idx].last_used_tick = cache.tick;
        cache.hits = cache.hits.saturating_add(1);
        return Ok((&cache.slots[idx].entry, true));
    }
    cache.misses = cache.misses.saturating_add(1);
    let mut built = with_borrowed_vision_vram(coord, needed_vram_bytes, encode_fn)?;
    built.content_hash = content_hash;
    let idx = cache.insert(built);
    Ok((&cache.slots[idx].entry, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBorrowCoord {
        next_id: u64,
        active_tokens: Vec<BorrowGuardToken>,
        begin_calls: u32,
        end_calls: u32,
    }

    impl MockBorrowCoord {
        fn new() -> Self {
            Self {
                next_id: 1,
                active_tokens: Vec::new(),
                begin_calls: 0,
                end_calls: 0,
            }
        }
    }

    impl VisionBorrowCoordinator for MockBorrowCoord {
        fn borrow_vram_begin(&mut self, needed_bytes: u64) -> Result<BorrowGuardToken, String> {
            self.begin_calls += 1;
            let chunks = ((needed_bytes + (64 * 1024 * 1024) - 1) / (64 * 1024 * 1024)).max(1) as usize;
            let tok = BorrowGuardToken {
                id: self.next_id,
                chunks_lent: chunks,
                bytes_lent: needed_bytes,
            };
            self.next_id += 1;
            self.active_tokens.push(tok);
            Ok(tok)
        }

        fn borrow_vram_end(&mut self, token: BorrowGuardToken) -> Result<usize, String> {
            self.end_calls += 1;
            let pos = self
                .active_tokens
                .iter()
                .position(|&t| t == token)
                .ok_or_else(|| "unknown token".to_owned())?;
            let removed = self.active_tokens.remove(pos);
            Ok(removed.chunks_lent)
        }
    }

    fn dummy_entry(hash: [u8; 32], marker: f32) -> CachedVisionEmbedding {
        CachedVisionEmbedding {
            content_hash: hash,
            orig_width: 64,
            orig_height: 64,
            resized_width: 64,
            resized_height: 64,
            token_count: 4,
            hidden_dim: 8,
            embeddings: vec![marker; 32],
        }
    }

    #[test]
    fn test_8_slot_lru_cache_eviction_and_zero_vram() {
        let mut cache = VisionEmbeddingCache::new_default();
        assert_eq!(cache.capacity(), 8);

        let hashes: Vec<[u8; 32]> = (0..10u8)
            .map(|i| compute_image_content_hash(64, 64, &[i; 64 * 64 * 3], DEFAULT_MAX_IMAGE_TOKENS))
            .collect();

        // Fill all 8 slots [0..8]
        for i in 0..8 {
            cache.insert(dummy_entry(hashes[i], i as f32));
        }
        assert_eq!(cache.len(), 8);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.stats().gpu_vram_bytes, 0);

        // Touch slot 0 so slot 1 becomes the LRU victim!
        assert!(cache.get(&hashes[0]).is_some());

        // Insert slot 8 -> must evict slot 1, NOT slot 0!
        cache.insert(dummy_entry(hashes[8], 8.0));
        assert_eq!(cache.len(), 8);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&hashes[0]).is_some(), "MRU slot 0 must survive");
        assert!(cache.get(&hashes[1]).is_none(), "LRU slot 1 must be evicted");
        assert!(cache.get(&hashes[8]).is_some(), "new slot 8 must be present");
    }

    #[test]
    fn test_clamp_image_token_budget_aspect_preserving() {
        // 4K 16:9 frame capped to 768 tokens (patch=16, merge=2 -> 32 px grid)
        let b = clamp_image_token_budget(3840, 2160, 16, 2, DEFAULT_MAX_IMAGE_TOKENS).unwrap();
        assert!(b.was_clamped);
        assert!(b.token_count <= DEFAULT_MAX_IMAGE_TOKENS);
        assert_eq!(b.resized_w % 32, 0);
        assert_eq!(b.resized_h % 32, 0);
        let orig_ar = 3840.0 / 2160.0;
        let clamped_ar = (b.resized_w as f64) / (b.resized_h as f64);
        assert!((orig_ar - clamped_ar).abs() < 0.15);

        // Small 256x256 frame (64 tokens <= 768) is NOT unnecessarily clamped
        let small = clamp_image_token_budget(256, 256, 16, 2, DEFAULT_MAX_IMAGE_TOKENS).unwrap();
        assert!(!small.was_clamped);
        assert_eq!(small.token_count, 64);

        // Invalid zero arguments fail closed
        assert!(clamp_image_token_budget(0, 256, 16, 2, 768).is_err());
        assert!(clamp_image_token_budget(256, 256, 0, 2, 768).is_err());
        assert!(clamp_image_token_budget(256, 256, 16, 2, 0).is_err());
    }

    #[test]
    fn test_borrow_vram_raii_zero_leak_on_ok_err_and_cache_hit() {
        let mut cache = VisionEmbeddingCache::new_default();
        let mut coord = MockBorrowCoord::new();
        let hash = compute_raw_image_sha256(b"camera-frame-001");

        // 1. Failing encode MUST still return borrowed VRAM (0 leak!)
        let err = encode_image_cached_with_borrow(&mut cache, &mut coord, hash, 256 * 1024 * 1024, |_| {
            Err::<CachedVisionEmbedding, &str>("simulated ViT OOM")
        });
        assert!(matches!(err, Err(VisionBorrowExecError::EncodeFailed { .. })));
        assert_eq!(coord.begin_calls, 1);
        assert_eq!(coord.end_calls, 1);
        assert!(coord.active_tokens.is_empty(), "0 chunk leak on Err!");

        // 2. Successful encode borrows once, releases once, and populates cache
        let (entry, hit1) =
            encode_image_cached_with_borrow(&mut cache, &mut coord, hash, 256 * 1024 * 1024, |_| {
                Ok::<_, &str>(dummy_entry(hash, 42.0))
            })
            .unwrap();
        assert!(!hit1);
        assert_eq!(entry.embeddings[0], 42.0);
        assert_eq!(coord.begin_calls, 2);
        assert_eq!(coord.end_calls, 2);
        assert!(coord.active_tokens.is_empty(), "0 chunk leak on Ok!");

        // 3. Repeat frame hits cache -> 0 borrow_vram calls, 0 ms ViT re-encode!
        let (entry2, hit2) = encode_image_cached_with_borrow(
            &mut cache,
            &mut coord,
            hash,
            256 * 1024 * 1024,
            |_| -> Result<CachedVisionEmbedding, &str> {
                panic!("cache hit must NOT invoke ViT encode");
            },
        )
        .unwrap();
        assert!(hit2);
        assert_eq!(entry2.embeddings[0], 42.0);
        assert_eq!(coord.begin_calls, 2, "cache hit must not borrow VRAM");
        assert_eq!(coord.end_calls, 2);
    }
}
