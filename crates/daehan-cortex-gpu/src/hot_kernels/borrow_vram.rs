// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 3-State Elastic VRAM Lifecycle (`HotBurst` / `WarmStandby` / `ColdReclaimed`),
//! `borrow_vram` coldest-chunk eviction selector & lease ledger, and top-heat refill tracking
//! (`M01` / `M04`; pure leaf module, `0` `unsafe`, `0` cyclic crate imports).

use daehan_contract::{BorrowGuardToken, VramLifecycleState};

/// Evicted hot-expert identity & heat snapshot retained for fast refill after `borrow_vram_end`
/// or `WarmStandby -> HotBurst` wake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictedHotExpertRef {
    pub layer_idx: u16,
    pub expert_id: u32,
    pub freq: u16,
    pub hits: u32,
}

impl EvictedHotExpertRef {
    #[inline]
    #[must_use]
    pub const fn heat_score(self) -> u64 {
        (self.freq as u64) * 4 + (self.hits as u64)
    }
}

/// Telemetry emitted by `HotGpuModelRuntime::transition_vram_lifecycle`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramLifecycleTransitionReport {
    pub prev_state: VramLifecycleState,
    pub new_state: VramLifecycleState,
    pub freed_chunks: usize,
    pub freed_bytes: u64,
    pub restored_chunks: usize,
    pub trunk_preserved: bool,
    pub pinned_root_preserved: bool,
    pub weight_reload_ms: f64,
}

#[derive(Debug, Clone)]
struct ActiveBorrowRecord {
    token: BorrowGuardToken,
    evicted_top_heat: Vec<EvictedHotExpertRef>,
}

/// Select `to_evict` coldest chunks from `(heat_score, chunk_idx)` pairs, returning a boolean
/// eviction mask of length `chunk_heats.len()`.
#[must_use]
pub fn select_coldest_chunk_mask(chunk_heats: &[(u64, usize)], to_evict: usize) -> Vec<bool> {
    let n_chunks = chunk_heats.len();
    let mut mask = vec![false; n_chunks];
    if to_evict == 0 || n_chunks == 0 {
        return mask;
    }
    let mut sorted = chunk_heats.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, c_idx) in sorted.iter().take(to_evict.min(n_chunks)) {
        if c_idx < n_chunks {
            mask[c_idx] = true;
        }
    }
    mask
}

/// `GD-Size`-style reload-cost density metric (`(freq*4 + hits) * reload_us * 1 MiB / byte_size`),
/// computed with overflow-safe `u128` saturating math. Higher scores are more expensive to evict.
#[inline]
#[must_use]
pub const fn reload_cost_score(freq: u16, hits: u32, reload_us: u64, byte_size: u64) -> u64 {
    let heat = (freq as u128) * 4 + (hits as u128);
    if heat == 0 || reload_us == 0 {
        return 0;
    }
    let denom = if byte_size == 0 { 1u128 } else { byte_size as u128 };
    let num = heat
        .saturating_mul(reload_us as u128)
        .saturating_mul(1u128 << 20);
    let q = num / denom;
    if q > (u64::MAX as u128) {
        u64::MAX
    } else {
        q as u64
    }
}

/// Select `to_evict` chunks with the lowest `GD-Size` reload-cost density (`heat_cost / byte_size`)
/// from `(heat_cost, byte_size, chunk_idx)` tuples, returning an eviction mask of length `chunks.len()`.
///
/// Prefers evicting cheap-to-reload large low-heat chunks over expensive-to-reload small hot chunks.
#[must_use]
pub fn select_coldest_chunks_cost_aware(
    chunks: &[(u64, u64, usize)],
    to_evict: usize,
) -> Vec<bool> {
    let n_chunks = chunks.len();
    let mut mask = vec![false; n_chunks];
    if to_evict == 0 || n_chunks == 0 {
        return mask;
    }
    let mut sorted = chunks.to_vec();
    sorted.sort_by(|a, b| {
        let lhs = (a.0 as u128).saturating_mul(b.1.max(1) as u128);
        let rhs = (b.0 as u128).saturating_mul(a.1.max(1) as u128);
        lhs.cmp(&rhs)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for &(_, _, c_idx) in sorted.iter().take(to_evict.min(n_chunks)) {
        if c_idx < n_chunks {
            mask[c_idx] = true;
        }
    }
    mask
}

/// Convert a signed arbiter `target_delta_chunks` into a bounded, critically damped eviction count.
///
/// Returns `0` for non-negative deltas (`Hold` / `Reclaim`), empty residency, or zero `max_step_chunks`.
#[inline]
#[must_use]
pub fn compute_damped_evict_count(
    target_delta_chunks: i16,
    current_chunks: usize,
    max_step_chunks: usize,
) -> usize {
    if target_delta_chunks >= 0 || current_chunks == 0 || max_step_chunks == 0 {
        return 0;
    }
    let requested = target_delta_chunks.unsigned_abs() as usize;
    requested.min(current_chunks).min(max_step_chunks)
}

/// Sort evicted hot experts descending by heat score (tie-broken deterministically by `(layer, id)`).
pub fn sort_evicted_by_heat_desc(evicted: &mut [EvictedHotExpertRef]) {
    evicted.sort_by(|a, b| {
        b.heat_score()
            .cmp(&a.heat_score())
            .then_with(|| a.layer_idx.cmp(&b.layer_idx))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });
}

/// Per-runtime 3-state elastic VRAM lifecycle and active `borrow_vram` lease state.
#[derive(Debug)]
pub struct VramLifecycleStateStore {
    state: VramLifecycleState,
    next_borrow_id: u64,
    active_borrows: Vec<ActiveBorrowRecord>,
    refill_queue: Vec<EvictedHotExpertRef>,
    pre_standby_chunk_target: usize,
    trunk_resident: bool,
    pinned_root_preserved: bool,
}

impl Default for VramLifecycleStateStore {
    fn default() -> Self {
        Self::new()
    }
}

impl VramLifecycleStateStore {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: VramLifecycleState::HotBurst,
            next_borrow_id: 1,
            active_borrows: Vec::new(),
            refill_queue: Vec::new(),
            pre_standby_chunk_target: 0,
            trunk_resident: true,
            pinned_root_preserved: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn state(&self) -> VramLifecycleState {
        self.state
    }

    #[inline]
    #[must_use]
    pub const fn trunk_resident(&self) -> bool {
        self.trunk_resident
    }

    #[inline]
    #[must_use]
    pub const fn pinned_root_preserved(&self) -> bool {
        self.pinned_root_preserved
    }

    #[inline]
    #[must_use]
    pub const fn pre_standby_chunk_target(&self) -> usize {
        self.pre_standby_chunk_target
    }

    #[inline]
    #[must_use]
    pub fn refill_queue(&self) -> &[EvictedHotExpertRef] {
        &self.refill_queue
    }

    pub fn record_enter_warm_standby(
        &mut self,
        prev_active_chunks: usize,
        evicted: Vec<EvictedHotExpertRef>,
    ) {
        self.pre_standby_chunk_target = self.pre_standby_chunk_target.max(prev_active_chunks);
        self.merge_refill_candidates(evicted);
        self.state = VramLifecycleState::WarmStandby;
        self.trunk_resident = true;
        self.pinned_root_preserved = true;
    }

    pub fn record_wake_hot_burst(&mut self) {
        self.state = VramLifecycleState::HotBurst;
        self.trunk_resident = true;
        self.pinned_root_preserved = true;
    }

    pub fn record_enter_cold_reclaimed(&mut self) {
        self.active_borrows.clear();
        self.refill_queue.clear();
        self.state = VramLifecycleState::ColdReclaimed;
        self.trunk_resident = false;
        self.pinned_root_preserved = false;
    }

    /// Issue a new unique [`BorrowGuardToken`] and record its top-heat evicted experts.
    pub fn issue_borrow_token(
        &mut self,
        chunks_lent: usize,
        bytes_lent: u64,
        evicted_top_heat: Vec<EvictedHotExpertRef>,
    ) -> Result<BorrowGuardToken, String> {
        let id = self.next_borrow_id;
        self.next_borrow_id = id
            .checked_add(1)
            .ok_or_else(|| "borrow_vram token ID counter overflow".to_string())?;
        let token = BorrowGuardToken {
            id,
            chunks_lent,
            bytes_lent,
        };
        self.active_borrows.push(ActiveBorrowRecord {
            token,
            evicted_top_heat,
        });
        Ok(token)
    }

    /// Consume a previously issued [`BorrowGuardToken`] idempotently (rejecting unknown,
    /// forged, or duplicate tokens cleanly) and merge its evicted experts into `refill_queue`.
    pub fn redeem_borrow_token(&mut self, token: BorrowGuardToken) -> Result<usize, String> {
        let Some(pos) = self
            .active_borrows
            .iter()
            .position(|rec| rec.token == token)
        else {
            return Err(format!(
                "unknown or already-returned BorrowGuardToken id={} (chunks={}, bytes={})",
                token.id, token.chunks_lent, token.bytes_lent
            ));
        };
        let rec = self.active_borrows.remove(pos);
        self.merge_refill_candidates(rec.evicted_top_heat);
        if self.state == VramLifecycleState::WarmStandby {
            self.pre_standby_chunk_target = self
                .pre_standby_chunk_target
                .saturating_add(token.chunks_lent);
        }
        Ok(token.chunks_lent)
    }

    /// Deduplicate and merge evicted top-heat experts into the refill priority queue.
    pub fn merge_refill_candidates(&mut self, incoming: Vec<EvictedHotExpertRef>) {
        for cand in incoming {
            if let Some(existing) = self
                .refill_queue
                .iter_mut()
                .find(|e| e.layer_idx == cand.layer_idx && e.expert_id == cand.expert_id)
            {
                if cand.heat_score() > existing.heat_score() {
                    *existing = cand;
                }
            } else {
                self.refill_queue.push(cand);
            }
        }
        sort_evicted_by_heat_desc(&mut self.refill_queue);
    }
}
