// SPDX-License-Identifier: Apache-2.0
//! P5-Lite: Fixed-Size Zero-Allocation Flight Recorder Ring Buffer & Layer-A Bit-Deterministic SIL Replay.
//!
//! Security & Reliability Invariants:
//!   1. Strict allowlist schema: stores ONLY fixed-width telemetry numbers, enum states, and
//!      32-byte image SHA-256 hashes (0 raw image bytes, 0 prompts, 0 tokens/secrets by construction).
//!   2. Zero heap allocation: fixed `FLIGHT_RING_CAPACITY = 300` slots (5 Hz x 60 s) so pre-trigger
//!      buffering has a hard compile-time RAM ceiling and can never cause OOM.
//!   3. Trigger debounce prevents dump storms / disk DoS (`TriggerKind::EStop` always bypasses debounce).
//!   4. Layer-A deterministic SIL replay feeds recorded sensor+proposal frames into a fresh
//!      `EnvelopeGuard` and verifies 100% bit-identical safety verdicts.

use crate::envelope::{EnvelopeGuard, SafetyEnvelope, TwistProposal, ValidationAction};
use crate::thermal_governor::{GovernorFault, ThermalState};
use crate::units::{Meters, SafetyError, TimestampMonoNs};

/// Fixed ring capacity: 5 Hz x 60 seconds = 300 frames (compile-time bounded RAM).
pub const FLIGHT_RING_CAPACITY: usize = 300;

/// Event classes that trigger an asynchronous blackbox dump outside this `no_std` core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggerKind {
    EStop,
    TtlExpired,
    InferenceTimeout,
    SafetyEnvelopeViolation,
    ThermalCritical,
    Manual,
}

/// Fixed-size, secret-free, raw-image-free flight recorder frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlightFrame {
    pub mono_ns: TimestampMonoNs,
    pub d_obs_m: Option<f64>,
    pub motor_temp_c: Option<f64>,
    /// SHA-256 digest of compressed camera frame (0 raw image bytes stored).
    pub image_sha256: [u8; 32],
    pub proposal: Option<TwistProposal>,
    pub total_dt_s: f64,
    pub thermal_state: ThermalState,
    pub thermal_fault: GovernorFault,
    pub recorded_action: Option<ValidationAction>,
    pub recorded_error: Option<SafetyError>,
    pub recorded_v_mps: Option<f64>,
    pub recorded_omega_rps: Option<f64>,
}

/// Fixed-capacity circular flight recorder with trigger debounce.
#[derive(Debug, Clone)]
pub struct FlightRecorder {
    slots: [Option<FlightFrame>; FLIGHT_RING_CAPACITY],
    write_idx: usize,
    len: usize,
    total_recorded: u64,
    debounce_ns: u64,
    last_dump_ns: Option<TimestampMonoNs>,
}

impl FlightRecorder {
    #[must_use]
    pub const fn new(debounce_ns: u64) -> Self {
        Self {
            slots: [None; FLIGHT_RING_CAPACITY],
            write_idx: 0,
            len: 0,
            total_recorded: 0,
            debounce_ns,
            last_dump_ns: None,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Record one frame in O(1) time with zero heap allocation.
    pub fn record(&mut self, frame: FlightFrame) {
        self.slots[self.write_idx] = Some(frame);
        self.write_idx = (self.write_idx + 1) % FLIGHT_RING_CAPACITY;
        if self.len < FLIGHT_RING_CAPACITY {
            self.len += 1;
        }
        self.total_recorded = self.total_recorded.saturating_add(1);
    }

    /// Check trigger debounce gate (`EStop` always passes immediately; other triggers respect `debounce_ns`).
    pub fn should_dump(&mut self, kind: TriggerKind, now_ns: TimestampMonoNs) -> bool {
        if kind == TriggerKind::EStop {
            self.last_dump_ns = Some(now_ns);
            return true;
        }
        if let Some(prev) = self.last_dump_ns {
            match now_ns.checked_elapsed_since(prev) {
                Ok(dt) if dt < self.debounce_ns => return false,
                Err(_) => return false,
                Ok(_) => {}
            }
        }
        self.last_dump_ns = Some(now_ns);
        true
    }

    /// Copy buffered frames into `out` in strict chronological order (oldest -> newest).
    /// Returns the number of populated frames copied.
    pub fn snapshot_ordered(
        &self,
        out: &mut [Option<FlightFrame>; FLIGHT_RING_CAPACITY],
    ) -> usize {
        let start = if self.len == FLIGHT_RING_CAPACITY {
            self.write_idx
        } else {
            0
        };
        let mut i = 0;
        while i < self.len {
            out[i] = self.slots[(start + i) % FLIGHT_RING_CAPACITY];
            i += 1;
        }
        let mut j = self.len;
        while j < FLIGHT_RING_CAPACITY {
            out[j] = None;
            j += 1;
        }
        self.len
    }
}

/// Summary of a Layer-A deterministic SIL replay pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplaySummary {
    pub total_proposal_frames: usize,
    pub matched: usize,
    pub mismatched: usize,
    pub first_mismatch_idx: Option<usize>,
}

/// Layer-A 100% bit-deterministic SIL replay: re-evaluates every recorded proposal frame
/// against a fresh `EnvelopeGuard` and checks exact verdict + `(v, omega)` bit agreement.
/// Pass `prior_accepted_seq` when replaying a wrapped ring slice that starts mid-stream.
pub fn replay_flight_frames(
    envelope: SafetyEnvelope,
    frames: &[Option<FlightFrame>],
    prior_accepted_seq: Option<u64>,
) -> Result<ReplaySummary, SafetyError> {
    let mut guard = EnvelopeGuard::new_with_initial_seq(envelope, prior_accepted_seq)?;
    let mut summary = ReplaySummary {
        total_proposal_frames: 0,
        matched: 0,
        mismatched: 0,
        first_mismatch_idx: None,
    };

    for (idx, maybe_frame) in frames.iter().enumerate() {
        let Some(frame) = maybe_frame else {
            continue;
        };
        let Some(proposal) = frame.proposal else {
            continue;
        };
        summary.total_proposal_frames += 1;
        let d_obs = match frame.d_obs_m {
            Some(d) => Some(Meters::try_new(d)?),
            None => None,
        };
        let res = guard.validate_twist_proposal(
            proposal,
            frame.mono_ns,
            frame.total_dt_s,
            d_obs,
            frame.motor_temp_c,
        );
        let matches = match res {
            Ok(v) => {
                let inner = v.into_inner();
                let v_ok = match frame.recorded_v_mps {
                    Some(rv) => rv.to_bits() == inner.v_cmd.get().to_bits(),
                    None => true,
                };
                let w_ok = match frame.recorded_omega_rps {
                    Some(rw) => rw.to_bits() == inner.omega_cmd.get().to_bits(),
                    None => true,
                };
                frame.recorded_error.is_none()
                    && frame.recorded_action == Some(v.action())
                    && v_ok
                    && w_ok
            }
            Err(e) => {
                frame.recorded_action.is_none()
                    && frame.recorded_error == Some(e)
                    && frame.recorded_v_mps.is_none()
                    && frame.recorded_omega_rps.is_none()
            }
        };
        if matches {
            summary.matched += 1;
        } else {
            summary.mismatched += 1;
            if summary.first_mismatch_idx.is_none() {
                summary.first_mismatch_idx = Some(idx);
            }
        }
    }

    Ok(summary)
}
