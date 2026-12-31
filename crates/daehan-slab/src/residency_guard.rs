// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Exclusive 3-Tier Expert Residency Guard (`M01`: `VRAM ^ HostRam ^ Disk`, `0` double-buffering)
//! for `DHSLAB02` and direct `GGUF` / `safetensors` host arenas (`0` `unsafe`, `0` external crates).

use core::fmt;
use std::collections::BTreeMap;

/// Mutually exclusive storage tier for a single `(layer_idx, expert_id)` weight slice.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidencyTier {
    /// Stored solely on disk / NVMe (`DHSLAB02`, direct `GGUF`, or direct `safetensors` shard).
    Disk = 0,
    /// Resident in an anonymous or pinned host RAM arena slot (not in VRAM).
    HostRam = 1,
    /// Resident in a GPU VRAM static or elastic sub-arena slot (not duplicated in host RAM).
    Vram = 2,
}

/// Backing loader format sharing the exclusive tier residency invariant.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArenaBackingKind {
    DhSlab02 = 0,
    DirectGguf = 1,
    DirectSafetensors = 2,
}

/// Unique `(layer_idx, expert_id)` identifier within a model topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertResidencyKey {
    pub layer_idx: u16,
    pub expert_id: u32,
}

impl ExpertResidencyKey {
    #[inline]
    #[must_use]
    pub const fn new(layer_idx: u16, expert_id: u32) -> Self {
        Self {
            layer_idx,
            expert_id,
        }
    }
}

/// Active host RAM anonymous/pinned arena slot descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostRamSlot {
    pub arena_slot_idx: usize,
    pub byte_len: usize,
    pub pinned: bool,
    pub backing: ArenaBackingKind,
}

/// Active GPU VRAM chunk/slot descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramSlot {
    pub chunk_idx: u16,
    pub slot_idx: usize,
    pub byte_len: usize,
}

/// Fail-closed invariant error emitted by [`ExclusiveResidencyGuard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidencyGuardError {
    OutOfRange {
        layer_idx: u16,
        expert_id: u32,
        num_layers: usize,
        experts_per_layer: usize,
    },
    InvalidByteLength,
    AlreadyResidentInVram(ExpertResidencyKey),
    AlreadyResidentInHostRam(ExpertResidencyKey),
    NotResidentInVram(ExpertResidencyKey),
    InvariantViolation(&'static str),
}

impl fmt::Display for ResidencyGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange {
                layer_idx,
                expert_id,
                num_layers,
                experts_per_layer,
            } => write!(
                f,
                "expert ({layer_idx}, {expert_id}) out of range ({num_layers}x{experts_per_layer})"
            ),
            Self::InvalidByteLength => write!(f, "residency slot byte_len must be > 0"),
            Self::AlreadyResidentInVram(k) => {
                write!(
                    f,
                    "exclusive residency violation: ({}, {}) is already in VRAM",
                    k.layer_idx, k.expert_id
                )
            }
            Self::AlreadyResidentInHostRam(k) => {
                write!(
                    f,
                    "exclusive residency violation: ({}, {}) is already in HostRam",
                    k.layer_idx, k.expert_id
                )
            }
            Self::NotResidentInVram(k) => {
                write!(
                    f,
                    "cannot demote ({}, {}): expert is not currently in VRAM",
                    k.layer_idx, k.expert_id
                )
            }
            Self::InvariantViolation(msg) => write!(f, "residency invariant violation: {msg}"),
        }
    }
}

impl std::error::Error for ResidencyGuardError {}

/// Live residency tally for diagnostics and verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResidencySnapshot {
    pub disk_count: usize,
    pub host_ram_count: usize,
    pub vram_count: usize,
    pub host_ram_bytes: u64,
    pub vram_bytes: u64,
    pub free_host_slot_count: usize,
}

/// Enforces `VRAM ^ HostRam ^ Disk` (`0` duplicate host/VRAM copies) across `DHSLAB02`,
/// direct `GGUF`, and direct `safetensors` loaders.
#[derive(Debug)]
pub struct ExclusiveResidencyGuard {
    num_layers: usize,
    experts_per_layer: usize,
    tiers: Vec<ResidencyTier>,
    host_ram_slots: BTreeMap<ExpertResidencyKey, HostRamSlot>,
    vram_slots: BTreeMap<ExpertResidencyKey, VramSlot>,
    free_host_slots: Vec<usize>,
    next_host_slot_idx: usize,
    host_ram_bytes: u64,
    vram_bytes: u64,
}

impl ExclusiveResidencyGuard {
    /// Construct a guard with all `num_layers * experts_per_layer` experts initially on `Disk`.
    pub fn new(num_layers: usize, experts_per_layer: usize) -> Result<Self, ResidencyGuardError> {
        let total = num_layers
            .checked_mul(experts_per_layer)
            .filter(|&n| n > 0)
            .ok_or(ResidencyGuardError::InvariantViolation(
                "topology must have >= 1 expert",
            ))?;
        Ok(Self {
            num_layers,
            experts_per_layer,
            tiers: vec![ResidencyTier::Disk; total],
            host_ram_slots: BTreeMap::new(),
            vram_slots: BTreeMap::new(),
            free_host_slots: Vec::new(),
            next_host_slot_idx: 0,
            host_ram_bytes: 0,
            vram_bytes: 0,
        })
    }

    #[inline]
    fn flat_index(&self, key: ExpertResidencyKey) -> Result<usize, ResidencyGuardError> {
        let l = usize::from(key.layer_idx);
        let e = key.expert_id as usize;
        if l >= self.num_layers || e >= self.experts_per_layer {
            return Err(ResidencyGuardError::OutOfRange {
                layer_idx: key.layer_idx,
                expert_id: key.expert_id,
                num_layers: self.num_layers,
                experts_per_layer: self.experts_per_layer,
            });
        }
        Ok(l * self.experts_per_layer + e)
    }

    #[inline]
    fn alloc_host_slot_idx(&mut self) -> usize {
        if let Some(reclaimed) = self.free_host_slots.pop() {
            reclaimed
        } else {
            let idx = self.next_host_slot_idx;
            self.next_host_slot_idx = self.next_host_slot_idx.saturating_add(1);
            idx
        }
    }

    /// Current exclusive residency tier of `key`.
    pub fn tier_of(&self, key: ExpertResidencyKey) -> Result<ResidencyTier, ResidencyGuardError> {
        let idx = self.flat_index(key)?;
        Ok(self.tiers[idx])
    }

    /// Look up active host RAM slot for `key` (`None` when in `VRAM` or `Disk`).
    #[must_use]
    pub fn host_ram_slot(&self, key: ExpertResidencyKey) -> Option<HostRamSlot> {
        self.host_ram_slots.get(&key).copied()
    }

    /// Look up active VRAM slot for `key` (`None` when in `HostRam` or `Disk`).
    #[must_use]
    pub fn vram_slot(&self, key: ExpertResidencyKey) -> Option<VramSlot> {
        self.vram_slots.get(&key).copied()
    }

    /// Stage a `Disk`-resident expert into an anonymous/pinned host RAM slot.
    ///
    /// Fails closed if `key` is already in `Vram` (preventing double-buffering) or `HostRam`.
    pub fn stage_to_host_ram(
        &mut self,
        key: ExpertResidencyKey,
        byte_len: usize,
        backing: ArenaBackingKind,
        pinned: bool,
    ) -> Result<HostRamSlot, ResidencyGuardError> {
        if byte_len == 0 {
            return Err(ResidencyGuardError::InvalidByteLength);
        }
        let idx = self.flat_index(key)?;
        match self.tiers[idx] {
            ResidencyTier::Vram => return Err(ResidencyGuardError::AlreadyResidentInVram(key)),
            ResidencyTier::HostRam => {
                return Err(ResidencyGuardError::AlreadyResidentInHostRam(key));
            }
            ResidencyTier::Disk => {}
        }
        let slot = HostRamSlot {
            arena_slot_idx: self.alloc_host_slot_idx(),
            byte_len,
            pinned,
            backing,
        };
        self.tiers[idx] = ResidencyTier::HostRam;
        self.host_ram_slots.insert(key, slot);
        self.host_ram_bytes = self.host_ram_bytes.saturating_add(byte_len as u64);
        Ok(slot)
    }

    /// Promote `key` into GPU `Vram`, atomically removing and unpinning any anonymous host RAM
    /// duplicate slot via `release_host_slot` so `host_ram_slots` and `vram_slots` stay disjoint.
    pub fn promote_to_vram<F>(
        &mut self,
        key: ExpertResidencyKey,
        vram_slot: VramSlot,
        mut release_host_slot: F,
    ) -> Result<Option<HostRamSlot>, ResidencyGuardError>
    where
        F: FnMut(HostRamSlot),
    {
        if vram_slot.byte_len == 0 {
            return Err(ResidencyGuardError::InvalidByteLength);
        }
        let idx = self.flat_index(key)?;
        if self.tiers[idx] == ResidencyTier::Vram {
            return Err(ResidencyGuardError::AlreadyResidentInVram(key));
        }

        let evicted_host = self.host_ram_slots.remove(&key);
        if let Some(mut host_slot) = evicted_host {
            self.host_ram_bytes = self.host_ram_bytes.saturating_sub(host_slot.byte_len as u64);
            self.free_host_slots.push(host_slot.arena_slot_idx);
            host_slot.pinned = false;
            release_host_slot(host_slot);
        }

        self.tiers[idx] = ResidencyTier::Vram;
        self.vram_slots.insert(key, vram_slot);
        self.vram_bytes = self.vram_bytes.saturating_add(vram_slot.byte_len as u64);
        Ok(evicted_host)
    }

    /// Demote `key` from GPU `Vram` back into an exclusive `HostRam` slot (`0` overlap).
    pub fn demote_vram_to_host_ram(
        &mut self,
        key: ExpertResidencyKey,
        backing: ArenaBackingKind,
        pinned: bool,
    ) -> Result<(VramSlot, HostRamSlot), ResidencyGuardError> {
        let idx = self.flat_index(key)?;
        if self.tiers[idx] != ResidencyTier::Vram {
            return Err(ResidencyGuardError::NotResidentInVram(key));
        }
        let vram_slot = self
            .vram_slots
            .remove(&key)
            .ok_or(ResidencyGuardError::NotResidentInVram(key))?;
        self.vram_bytes = self.vram_bytes.saturating_sub(vram_slot.byte_len as u64);

        let host_slot = HostRamSlot {
            arena_slot_idx: self.alloc_host_slot_idx(),
            byte_len: vram_slot.byte_len,
            pinned,
            backing,
        };
        self.tiers[idx] = ResidencyTier::HostRam;
        self.host_ram_slots.insert(key, host_slot);
        self.host_ram_bytes = self
            .host_ram_bytes
            .saturating_add(host_slot.byte_len as u64);
        Ok((vram_slot, host_slot))
    }

    /// Evict `key` from either `Vram` or `HostRam` back to `Disk` (reclaiming host slot if any).
    pub fn evict_to_disk<F>(
        &mut self,
        key: ExpertResidencyKey,
        mut release_host_slot: F,
    ) -> Result<ResidencyTier, ResidencyGuardError>
    where
        F: FnMut(HostRamSlot),
    {
        let idx = self.flat_index(key)?;
        let prev = self.tiers[idx];
        match prev {
            ResidencyTier::Disk => {}
            ResidencyTier::HostRam => {
                if let Some(mut host_slot) = self.host_ram_slots.remove(&key) {
                    self.host_ram_bytes =
                        self.host_ram_bytes.saturating_sub(host_slot.byte_len as u64);
                    self.free_host_slots.push(host_slot.arena_slot_idx);
                    host_slot.pinned = false;
                    release_host_slot(host_slot);
                }
            }
            ResidencyTier::Vram => {
                if let Some(vram_slot) = self.vram_slots.remove(&key) {
                    self.vram_bytes = self.vram_bytes.saturating_sub(vram_slot.byte_len as u64);
                }
            }
        }
        self.tiers[idx] = ResidencyTier::Disk;
        Ok(prev)
    }

    /// Current live residency counts and bytes across tiers.
    #[must_use]
    pub fn snapshot(&self) -> ResidencySnapshot {
        let total = self.tiers.len();
        let host_ram_count = self.host_ram_slots.len();
        let vram_count = self.vram_slots.len();
        ResidencySnapshot {
            disk_count: total.saturating_sub(host_ram_count + vram_count),
            host_ram_count,
            vram_count,
            host_ram_bytes: self.host_ram_bytes,
            vram_bytes: self.vram_bytes,
            free_host_slot_count: self.free_host_slots.len(),
        }
    }

    /// Exhaustively verify `VRAM ^ HostRam ^ Disk` (`0` duplicate copies, exact byte sums).
    pub fn assert_exclusive_invariant(&self) -> Result<(), ResidencyGuardError> {
        let mut expected_host_bytes = 0u64;
        let mut expected_vram_bytes = 0u64;
        let mut expected_host_cnt = 0usize;
        let mut expected_vram_cnt = 0usize;

        for l in 0..self.num_layers {
            for e in 0..self.experts_per_layer {
                let key = ExpertResidencyKey::new(l as u16, e as u32);
                let tier = self.tiers[l * self.experts_per_layer + e];
                let in_host = self.host_ram_slots.get(&key);
                let in_vram = self.vram_slots.get(&key);
                if in_host.is_some() && in_vram.is_some() {
                    return Err(ResidencyGuardError::InvariantViolation(
                        "expert simultaneously present in HostRam and VRAM",
                    ));
                }
                match tier {
                    ResidencyTier::Disk => {
                        if in_host.is_some() || in_vram.is_some() {
                            return Err(ResidencyGuardError::InvariantViolation(
                                "Disk-tier expert still occupies HostRam or VRAM slot",
                            ));
                        }
                    }
                    ResidencyTier::HostRam => {
                        let Some(slot) = in_host else {
                            return Err(ResidencyGuardError::InvariantViolation(
                                "HostRam-tier expert missing HostRamSlot",
                            ));
                        };
                        expected_host_cnt += 1;
                        expected_host_bytes =
                            expected_host_bytes.saturating_add(slot.byte_len as u64);
                    }
                    ResidencyTier::Vram => {
                        let Some(slot) = in_vram else {
                            return Err(ResidencyGuardError::InvariantViolation(
                                "Vram-tier expert missing VramSlot",
                            ));
                        };
                        expected_vram_cnt += 1;
                        expected_vram_bytes =
                            expected_vram_bytes.saturating_add(slot.byte_len as u64);
                    }
                }
            }
        }

        if expected_host_cnt != self.host_ram_slots.len()
            || expected_vram_cnt != self.vram_slots.len()
            || expected_host_bytes != self.host_ram_bytes
            || expected_vram_bytes != self.vram_bytes
        {
            return Err(ResidencyGuardError::InvariantViolation(
                "residency counters diverged from active slot maps",
            ));
        }
        Ok(())
    }
}

/// Safe anonymous host-RAM slot pool paired with [`ExclusiveResidencyGuard`] to release
/// duplicate anonymous RAM buffers immediately on VRAM promotion (`0 B` double-buffering).
#[derive(Debug, Default)]
pub struct HostAnonymousSlotPool {
    slots: Vec<Option<Vec<u8>>>,
    pinned_flags: Vec<bool>,
    live_bytes: usize,
}

impl HostAnonymousSlotPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Store payload bytes in `slot.arena_slot_idx` and record pin status.
    pub fn store(&mut self, slot: HostRamSlot, payload: Vec<u8>) {
        if slot.arena_slot_idx >= self.slots.len() {
            self.slots.resize_with(slot.arena_slot_idx + 1, || None);
            self.pinned_flags.resize(slot.arena_slot_idx + 1, false);
        }
        if let Some(prev) = self.slots[slot.arena_slot_idx].take() {
            self.live_bytes = self.live_bytes.saturating_sub(prev.len());
        }
        self.live_bytes = self.live_bytes.saturating_add(payload.len());
        self.slots[slot.arena_slot_idx] = Some(payload);
        self.pinned_flags[slot.arena_slot_idx] = slot.pinned;
    }

    /// Unpin and drop the anonymous host-RAM buffer for `slot`, returning freed bytes.
    pub fn release_and_unpin(&mut self, slot: HostRamSlot) -> usize {
        if slot.arena_slot_idx >= self.slots.len() {
            return 0;
        }
        self.pinned_flags[slot.arena_slot_idx] = false;
        if let Some(buf) = self.slots[slot.arena_slot_idx].take() {
            let n = buf.len();
            self.live_bytes = self.live_bytes.saturating_sub(n);
            n
        } else {
            0
        }
    }

    #[inline]
    #[must_use]
    pub const fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    #[inline]
    #[must_use]
    pub fn is_slot_pinned(&self, slot_idx: usize) -> bool {
        self.pinned_flags.get(slot_idx).copied().unwrap_or(false)
    }

    #[inline]
    #[must_use]
    pub fn slot_bytes(&self, slot_idx: usize) -> Option<&[u8]> {
        self.slots.get(slot_idx).and_then(|s| s.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exclusive_residency_promote_removes_ram_dup_and_demote_restores_exclusivity() {
        let mut guard = ExclusiveResidencyGuard::new(4, 16).expect("guard");
        let mut host_pool = HostAnonymousSlotPool::new();

        for (idx, backing) in [
            ArenaBackingKind::DhSlab02,
            ArenaBackingKind::DirectGguf,
            ArenaBackingKind::DirectSafetensors,
        ]
        .into_iter()
        .enumerate()
        {
            let key = ExpertResidencyKey::new(idx as u16, 7);
            let expert_bytes = 4096usize;

            // 1. Stage from Disk -> HostRam (pinned).
            let host_slot = guard
                .stage_to_host_ram(key, expert_bytes, backing, true)
                .expect("stage to HostRam");
            host_pool.store(host_slot, vec![0xA5u8; expert_bytes]);
            assert_eq!(guard.tier_of(key).unwrap(), ResidencyTier::HostRam);
            assert!(host_pool.is_slot_pinned(host_slot.arena_slot_idx));
            assert_eq!(host_pool.live_bytes(), expert_bytes);
            guard.assert_exclusive_invariant().unwrap();

            // 2. Promote to VRAM -> MUST atomically remove & unpin anonymous HostRam duplicate!
            let mut freed_from_pool = 0usize;
            let evicted = guard
                .promote_to_vram(
                    key,
                    VramSlot {
                        chunk_idx: 0,
                        slot_idx: idx,
                        byte_len: expert_bytes,
                    },
                    |released_slot| {
                        assert!(!released_slot.pinned, "released host slot must be unpinned");
                        freed_from_pool = host_pool.release_and_unpin(released_slot);
                    },
                )
                .expect("promote to VRAM");
            assert!(evicted.is_some());
            assert_eq!(freed_from_pool, expert_bytes);
            assert_eq!(host_pool.live_bytes(), 0);
            assert!(!host_pool.is_slot_pinned(host_slot.arena_slot_idx));
            assert!(host_pool.slot_bytes(host_slot.arena_slot_idx).is_none());
            assert_eq!(guard.tier_of(key).unwrap(), ResidencyTier::Vram);
            assert!(guard.host_ram_slot(key).is_none());
            assert!(guard.vram_slot(key).is_some());
            guard.assert_exclusive_invariant().unwrap();

            // Double-buffering attempt while resident in VRAM MUST fail closed!
            assert_eq!(
                guard.stage_to_host_ram(key, expert_bytes, backing, false),
                Err(ResidencyGuardError::AlreadyResidentInVram(key))
            );

            // 3. Demote VRAM -> HostRam restores exclusivity and reuses reclaimed slot index!
            let (old_vram, new_host) = guard
                .demote_vram_to_host_ram(key, backing, false)
                .expect("demote VRAM -> HostRam");
            assert_eq!(old_vram.byte_len, expert_bytes);
            assert_eq!(new_host.arena_slot_idx, host_slot.arena_slot_idx);
            assert_eq!(guard.tier_of(key).unwrap(), ResidencyTier::HostRam);
            assert!(guard.vram_slot(key).is_none());
            assert!(guard.host_ram_slot(key).is_some());
            host_pool.store(new_host, vec![0x5Au8; expert_bytes]);
            guard.assert_exclusive_invariant().unwrap();

            // 4. Evict HostRam -> Disk releases anonymous slot completely.
            let prev = guard
                .evict_to_disk(key, |s| {
                    let _ = host_pool.release_and_unpin(s);
                })
                .expect("evict to Disk");
            assert_eq!(prev, ResidencyTier::HostRam);
            assert_eq!(guard.tier_of(key).unwrap(), ResidencyTier::Disk);
            assert_eq!(host_pool.live_bytes(), 0);
            guard.assert_exclusive_invariant().unwrap();
        }
    }
}
