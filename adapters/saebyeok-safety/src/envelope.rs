// SPDX-License-Identifier: Apache-2.0
//! P2-Lite: Reject-First Kinematic & Closed-Form Braking Safety Envelope with `Validated<T>` Typestate.
//!
//! Security & Control Invariants:
//!   1. `Validated<T>` has a private inner field and can only be constructed by `EnvelopeGuard`.
//!   2. Reject-first policy: commands exceeding static or braking limits beyond a small explicit
//!      micro-tolerance (e.g. 2%) are REJECTED (never clamped to max speed), blocking unit confusion
//!      (e.g. 1500 mm/s passed as m/s) and prompt-injection extremes.
//!   3. Within micro-tolerance, differential-drive wheel saturation preserves path curvature
//!      `kappa = omega / v` by scaling `(v, omega)` jointly.
//!   4. Missing obstacle clearance (`None`) is rejected Fail-Closed (never treated as "clear").
//!   5. Strictly monotonic proposal sequence numbers and mandatory `valid_until_mono_ns` expiry.

use crate::units::{
    sqrt_f64, CoordFrame, Meters, MetersPerSec, MetersPerSecSq, RadiansPerSec, SafetyError,
    TimestampMonoNs,
};

/// Immutable platform safety envelope loaded once at boot (pinned by SHA-256 outside this crate).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafetyEnvelope {
    pub v_max: MetersPerSec,
    pub omega_max: RadiansPerSec,
    /// Maximum single-wheel linear speed for differential-drive curvature-preserving saturation (m/s).
    pub v_wheel_max: MetersPerSec,
    /// Wheel track width `B` (distance between left and right wheels, m).
    pub wheel_track_b: Meters,
    /// Worst-case guaranteed braking deceleration `a_brake > 0` (m/s^2).
    pub a_brake: MetersPerSecSq,
    /// Minimum static clearance margin subtracted from obstacle distance (m).
    pub d_margin: Meters,
    /// Explicit micro-tolerance ratio (e.g. `0.02` = 2%) within which curvature-preserving clamp
    /// is permitted instead of hard rejection. Values outside `[0.0, 0.05]` are rejected.
    pub clamp_tolerance_ratio: f64,
    /// Motor temperature (°C) above which commanded speed is scaled by 0.5.
    pub motor_temp_derate_c: f64,
    /// Motor temperature (°C) at or above which all motion proposals are rejected Fail-Closed.
    pub motor_temp_stop_c: f64,
    /// When `false` (default Fail-Closed), missing motor temperature telemetry is rejected.
    pub allow_missing_motor_temp: bool,
}

impl SafetyEnvelope {
    /// Validate envelope invariants once at construction time.
    pub fn validate(&self) -> Result<(), SafetyError> {
        if !(self.v_max.get() > 0.0)
            || !(self.omega_max.get() > 0.0)
            || !(self.v_wheel_max.get() > 0.0)
            || !(self.wheel_track_b.get() > 0.0)
            || !(self.a_brake.get() > 0.0)
            || !(self.d_margin.get() >= 0.0)
            || !self.clamp_tolerance_ratio.is_finite()
            || !(self.clamp_tolerance_ratio >= 0.0 && self.clamp_tolerance_ratio <= 0.05)
            || !self.motor_temp_derate_c.is_finite()
            || !self.motor_temp_stop_c.is_finite()
            || !(self.motor_temp_derate_c < self.motor_temp_stop_c)
        {
            return Err(SafetyError::InvalidDomain);
        }
        Ok(())
    }

    /// Closed-form 1D braking speed ceiling (m/s) given obstacle distance `d_obs` and total delay `dt_s`.
    /// `v_safe = max(0, -a_brake*dt + sqrt((a_brake*dt)^2 + 2*a_brake*d_clear))`
    pub fn braking_speed_limit(&self, d_obs: Meters, total_dt_s: f64) -> Result<f64, SafetyError> {
        if !total_dt_s.is_finite() || !(total_dt_s >= 0.0) || !(d_obs.get() >= 0.0) {
            return Err(SafetyError::InvalidDomain);
        }
        let d_clear = (d_obs.get() - self.d_margin.get()).max(0.0);
        let a = self.a_brake.get();
        let a_dt = a * total_dt_s;
        let disc = a_dt * a_dt + 2.0 * a * d_clear;
        if !disc.is_finite() || !(disc >= 0.0) {
            return Err(SafetyError::NonFiniteOrSubnormal);
        }
        let v_safe = (-a_dt + sqrt_f64(disc)).max(0.0);
        Ok(v_safe.min(self.v_max.get()))
    }
}

/// Unvalidated velocity proposal emitted by an upper layer (L3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwistProposal {
    pub seq: u64,
    pub frame: CoordFrame,
    pub v_cmd: MetersPerSec,
    pub omega_cmd: RadiansPerSec,
    pub issued_mono_ns: TimestampMonoNs,
    pub valid_until_mono_ns: TimestampMonoNs,
}

/// How the validator handled a passing proposal (recorded for audit / blackbox).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationAction {
    AcceptedAsIs,
    MicroClampedCurvaturePreserved,
    ThermalDeratedHalf,
}

/// Proof-carrying wrapper: can ONLY be minted by `EnvelopeGuard::validate_twist_proposal`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Validated<T> {
    inner: T,
    action: ValidationAction,
}

impl<T> Validated<T> {
    #[must_use]
    pub fn into_inner(self) -> T {
        self.inner
    }

    #[must_use]
    pub const fn as_ref(&self) -> &T {
        &self.inner
    }

    #[must_use]
    pub const fn action(&self) -> ValidationAction {
        self.action
    }
}

/// Stateful sequence tracker maintained by the isolated publisher/validator boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProposalState {
    last_accepted_seq: Option<u64>,
}

impl ProposalState {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_accepted_seq: None,
        }
    }

    #[must_use]
    pub const fn last_accepted_seq(&self) -> Option<u64> {
        self.last_accepted_seq
    }
}

/// Reject-first deterministic safety envelope guard.
#[derive(Debug, Clone, Copy)]
pub struct EnvelopeGuard {
    envelope: SafetyEnvelope,
    state: ProposalState,
}

impl EnvelopeGuard {
    pub fn new(envelope: SafetyEnvelope) -> Result<Self, SafetyError> {
        Self::new_with_initial_seq(envelope, None)
    }

    /// Construct an `EnvelopeGuard` seeded with a known prior accepted sequence number
    /// (used for bit-deterministic SIL replay of wrapped ring-buffer slices).
    pub fn new_with_initial_seq(
        envelope: SafetyEnvelope,
        last_accepted_seq: Option<u64>,
    ) -> Result<Self, SafetyError> {
        envelope.validate()?;
        Ok(Self {
            envelope,
            state: ProposalState { last_accepted_seq },
        })
    }

    #[must_use]
    pub const fn envelope(&self) -> &SafetyEnvelope {
        &self.envelope
    }

    #[must_use]
    pub const fn state(&self) -> ProposalState {
        self.state
    }

    /// Validate a twist proposal against expiry, monotonic sequence, frame, motor temperature,
    /// static kinematic limits, closed-form braking speed limit, and differential-drive saturation.
    pub fn validate_twist_proposal(
        &mut self,
        proposal: TwistProposal,
        now_mono_ns: TimestampMonoNs,
        total_dt_s: f64,
        d_obs: Option<Meters>,
        motor_temp_c: Option<f64>,
    ) -> Result<Validated<TwistProposal>, SafetyError> {
        // 1. Frame check: twist commands are only valid in BaseLink.
        if proposal.frame != CoordFrame::BaseLink {
            return Err(SafetyError::DisallowedFrame);
        }

        // 2. Expiry and timestamp causality checks.
        if proposal.valid_until_mono_ns < proposal.issued_mono_ns {
            return Err(SafetyError::ProposalExpired);
        }
        if now_mono_ns < proposal.issued_mono_ns {
            return Err(SafetyError::RetrogradeTimestamp);
        }
        if now_mono_ns > proposal.valid_until_mono_ns {
            return Err(SafetyError::ProposalExpired);
        }

        // 3. Strictly monotonic sequence check (blocks replay and out-of-order stale proposals).
        if let Some(prev) = self.state.last_accepted_seq {
            if proposal.seq <= prev {
                return Err(SafetyError::NonMonotonicSequence);
            }
        }

        // 4. Obstacle telemetry presence check (missing/stale != "no obstacle").
        let d_obs = d_obs.ok_or(SafetyError::MissingObstacleTelemetry)?;

        // 5. Motor temperature Fail-Closed check.
        let thermal_scale = match motor_temp_c {
            Some(t) => {
                if !t.is_finite() {
                    return Err(SafetyError::NonFiniteOrSubnormal);
                }
                if !(t < self.envelope.motor_temp_stop_c) {
                    return Err(SafetyError::MotorOverTemperature);
                }
                if !(t < self.envelope.motor_temp_derate_c) {
                    0.5
                } else {
                    1.0
                }
            }
            None => {
                if self.envelope.allow_missing_motor_temp {
                    1.0
                } else {
                    return Err(SafetyError::MissingMotorTelemetry);
                }
            }
        };

        // 6. Reject-first static kinematic limits (reject beyond micro-tolerance).
        let tol = 1.0 + self.envelope.clamp_tolerance_ratio;
        let v_limit_reject = self.envelope.v_max.get() * tol;
        let w_limit_reject = self.envelope.omega_max.get() * tol;
        if !(proposal.v_cmd.abs() <= v_limit_reject) || !(proposal.omega_cmd.abs() <= w_limit_reject)
        {
            return Err(SafetyError::EnvelopeExceeded);
        }

        // 7. Reject-first closed-form braking speed bound.
        let v_safe = self.envelope.braking_speed_limit(d_obs, total_dt_s)?;
        if !(proposal.v_cmd.abs() <= v_safe * tol) {
            return Err(SafetyError::BrakingEnvelopeExceeded);
        }

        // 8. Joint differential-drive wheel speed saturation (preserves curvature kappa = omega / v).
        let mut v_out = proposal.v_cmd.get();
        let mut w_out = proposal.omega_cmd.get();
        let mut action = ValidationAction::AcceptedAsIs;

        let wheel_req =
            v_out.abs() + 0.5 * self.envelope.wheel_track_b.get() * w_out.abs();
        let wheel_max = self.envelope.v_wheel_max.get();
        if !(wheel_req <= wheel_max * tol) {
            return Err(SafetyError::EnvelopeExceeded);
        }

        let mut scale = 1.0_f64;
        if wheel_req > wheel_max {
            scale = scale.max(wheel_req / wheel_max);
        }
        if v_out.abs() > v_safe && v_safe > 0.0 {
            scale = scale.max(v_out.abs() / v_safe);
        } else if v_safe == 0.0 && v_out.abs() > 0.0 {
            return Err(SafetyError::BrakingEnvelopeExceeded);
        }
        if w_out.abs() > self.envelope.omega_max.get() {
            scale = scale.max(w_out.abs() / self.envelope.omega_max.get());
        }

        if scale > 1.0 {
            v_out /= scale;
            w_out /= scale;
            action = ValidationAction::MicroClampedCurvaturePreserved;
        }

        if thermal_scale < 1.0 {
            v_out *= thermal_scale;
            w_out *= thermal_scale;
            action = ValidationAction::ThermalDeratedHalf;
        }

        let validated_proposal = TwistProposal {
            seq: proposal.seq,
            frame: proposal.frame,
            v_cmd: MetersPerSec::try_new(v_out)?,
            omega_cmd: RadiansPerSec::try_new(w_out)?,
            issued_mono_ns: proposal.issued_mono_ns,
            valid_until_mono_ns: proposal.valid_until_mono_ns,
        };

        self.state.last_accepted_seq = Some(proposal.seq);
        Ok(Validated {
            inner: validated_proposal,
            action,
        })
    }
}
