// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified detachable `GuardHarness` (`Off` | `Audit` | `Enforce`) for `daehan-gate`
//! (`#![forbid(unsafe_code)]`, `0` external crates).
//!
//! `seat0` physical `evdev` preemption and `< 0.24 s` `TxJournal` rollback live in the
//! OS core and remain permanently enabled regardless of `GuardMode`. Only policy
//! handcuffs (taint approval gating and text/risk blocks) are governed by `GuardHarness`.

use std::collections::VecDeque;
use std::time::Instant;

use daehan_contract::{
    GuardAuditEvent, GuardCheckKind, GuardMode, GuardProfile, GuardVerdict,
};

/// Maximum number of structured audit events retained in the bounded ring buffer.
pub const GUARD_AUDIT_RING_CAP: usize = 256;

/// Unified detachable policy guard with a bounded structured audit ring.
#[derive(Debug, Clone)]
pub struct GuardHarness {
    profile: GuardProfile,
    mode: GuardMode,
    audit_ring: VecDeque<GuardAuditEvent>,
    next_seq: u64,
    epoch_start: Instant,
}

impl GuardHarness {
    /// Creates a new `GuardHarness` with an explicit profile and mode.
    #[must_use]
    pub fn new(profile: GuardProfile, mode: GuardMode) -> Self {
        Self {
            profile,
            mode,
            audit_ring: VecDeque::with_capacity(GUARD_AUDIT_RING_CAP.min(64)),
            next_seq: 1,
            epoch_start: Instant::now(),
        }
    }

    /// Creates a new `GuardHarness` using the canonical default mode for `profile`
    /// (`Desktop => Audit`, `Saebyeok => Enforce`).
    #[must_use]
    pub fn for_profile(profile: GuardProfile) -> Self {
        Self::new(profile, GuardMode::default_for_profile(profile))
    }

    #[must_use]
    pub const fn mode(&self) -> GuardMode {
        self.mode
    }

    #[must_use]
    pub const fn profile(&self) -> GuardProfile {
        self.profile
    }

    pub fn set_mode(&mut self, mode: GuardMode) {
        self.mode = mode;
    }

    #[inline]
    fn now_mono_ms(&self) -> u64 {
        self.epoch_start.elapsed().as_millis() as u64
    }

    fn push_audit(
        &mut self,
        check_kind: GuardCheckKind,
        reason: String,
        detail: String,
    ) {
        if self.audit_ring.len() >= GUARD_AUDIT_RING_CAP {
            let _ = self.audit_ring.pop_front();
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.audit_ring.push_back(GuardAuditEvent {
            seq,
            mono_ms: self.now_mono_ms(),
            check_kind,
            mode: self.mode,
            reason,
            detail,
        });
    }

    /// Evaluates the monotonic taint / approval gate inside `DaehanGate`.
    ///
    /// - When `!tier_requires_approval`: always returns [`GuardVerdict::Allow`] (`0` noise).
    /// - In `GuardMode::Off`: always returns [`GuardVerdict::Allow`] (`0` audit events).
    /// - In `GuardMode::Audit`: records a [`GuardAuditEvent`] and returns
    ///   [`GuardVerdict::AuditAllow`] without blocking AI capability.
    /// - In `GuardMode::Enforce`: records a [`GuardAuditEvent`] and returns
    ///   [`GuardVerdict::Block`].
    pub fn evaluate_taint_gate(
        &mut self,
        session_tainted: bool,
        tier_requires_approval: bool,
        detail: impl Into<String>,
    ) -> GuardVerdict {
        if !tier_requires_approval {
            return GuardVerdict::Allow;
        }
        match self.mode {
            GuardMode::Off => GuardVerdict::Allow,
            GuardMode::Audit => {
                let reason = if session_tainted {
                    "tainted_session_audit_allow".to_owned()
                } else {
                    "tier_approval_audit_allow".to_owned()
                };
                self.push_audit(GuardCheckKind::TaintApproval, reason.clone(), detail.into());
                GuardVerdict::AuditAllow { reason }
            }
            GuardMode::Enforce => {
                let reason = if session_tainted {
                    "tainted_session_approval_required".to_owned()
                } else {
                    "tier_approval_required".to_owned()
                };
                self.push_audit(GuardCheckKind::TaintApproval, reason.clone(), detail.into());
                GuardVerdict::Block { reason }
            }
        }
    }

    /// Evaluates a detected text, dialog, or policy risk under the active [`GuardMode`].
    pub fn evaluate_text_risk(
        &mut self,
        check_kind: GuardCheckKind,
        detail: impl Into<String>,
    ) -> GuardVerdict {
        match self.mode {
            GuardMode::Off => GuardVerdict::Allow,
            GuardMode::Audit => {
                let reason = format!("{}_audit_allow", check_kind.as_str());
                self.push_audit(check_kind, reason.clone(), detail.into());
                GuardVerdict::AuditAllow { reason }
            }
            GuardMode::Enforce => {
                let reason = format!("{}_blocked", check_kind.as_str());
                self.push_audit(check_kind, reason.clone(), detail.into());
                GuardVerdict::Block { reason }
            }
        }
    }

    /// Returns a cloned snapshot of all retained audit events in FIFO order.
    #[must_use]
    pub fn audit_events(&self) -> Vec<GuardAuditEvent> {
        self.audit_ring.iter().cloned().collect()
    }

    /// Drains and returns all retained audit events in FIFO order.
    pub fn drain_audit_events(&mut self) -> Vec<GuardAuditEvent> {
        self.audit_ring.drain(..).collect()
    }

    /// Returns the number of retained audit events currently stored in the ring.
    #[must_use]
    pub fn audit_count(&self) -> usize {
        self.audit_ring.len()
    }
}

impl Default for GuardHarness {
    fn default() -> Self {
        Self::for_profile(GuardProfile::Desktop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_guard_harness_modes_and_bounded_ring() {
        let mut h = GuardHarness::new(GuardProfile::Desktop, GuardMode::Off);
        assert_eq!(h.profile(), GuardProfile::Desktop);
        assert_eq!(h.mode(), GuardMode::Off);
        assert_eq!(
            h.evaluate_taint_gate(true, true, "tainted write"),
            GuardVerdict::Allow
        );
        assert_eq!(
            h.evaluate_text_risk(GuardCheckKind::PromptInjection, "ignore previous"),
            GuardVerdict::Allow
        );
        assert_eq!(h.audit_count(), 0);

        h.set_mode(GuardMode::Audit);
        let v_audit = h.evaluate_taint_gate(true, true, "tainted write");
        assert!(matches!(v_audit, GuardVerdict::AuditAllow { .. }));
        assert!(v_audit.is_allowed());
        assert_eq!(h.audit_count(), 1);

        h.set_mode(GuardMode::Enforce);
        let v_block = h.evaluate_taint_gate(true, true, "tainted write");
        assert!(matches!(v_block, GuardVerdict::Block { .. }));
        assert!(v_block.is_blocked());
        assert_eq!(h.audit_count(), 2);

        // Ring stays strictly bounded at GUARD_AUDIT_RING_CAP.
        for i in 0..(GUARD_AUDIT_RING_CAP + 40) {
            let _ = h.evaluate_text_risk(GuardCheckKind::PortPolicy, format!("ev-{i}"));
        }
        assert_eq!(h.audit_count(), GUARD_AUDIT_RING_CAP);
        let drained = h.drain_audit_events();
        assert_eq!(drained.len(), GUARD_AUDIT_RING_CAP);
        assert_eq!(h.audit_count(), 0);
        assert!(drained.last().unwrap().seq > drained.first().unwrap().seq);
    }
}
