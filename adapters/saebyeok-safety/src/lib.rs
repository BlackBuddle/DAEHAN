// SPDX-License-Identifier: Apache-2.0
//! Cleanroom `no_std`, `#![forbid(unsafe_code)]`, zero-dependency robotics safety validator
//! for SAEBYEOK (`P2-Lite` + `P3`).
//!
//! # Architectural Boundaries
//! - Zero dependency on upstream `crates/` and zero external crates.
//! - Reject-first semantics: out-of-envelope commands (including unit confusion such as mm/s
//!   passed as m/s) are rejected rather than silently clamped to max speed.
//! - `Validated<T>` has a private inner field and can ONLY be minted by the validator.
//! - Final safety authority always resides in the robot's L0/L2 controller and hardware E-Stop.

#![no_std]
#![forbid(unsafe_code)]

pub mod aoi;
pub mod envelope;
pub mod flight_recorder;
pub mod thermal_governor;
pub mod units;

pub use aoi::{evaluate_motion_aoi_gate, MotionAoiInput, MotionAoiOutcome, MotionAoiParams};
pub use envelope::{
    EnvelopeGuard, ProposalState, SafetyEnvelope, TwistProposal, Validated, ValidationAction,
};
pub use flight_recorder::{
    replay_flight_frames, FlightFrame, FlightRecorder, ReplaySummary, TriggerKind,
    FLIGHT_RING_CAPACITY,
};
pub use thermal_governor::{
    arbitrate_spec_width, BatterySample, GovernorFault, GovernorOutput, ThermalGovernorConfig,
    ThermalPowerGovernor, ThermalState, ThermalTelemetrySample,
};
pub use units::{
    CoordFrame, Meters, MetersPerSec, MetersPerSecSq, Radians, RadiansPerSec, RadiansPerSecSq,
    SafetyError, TimestampMonoNs,
};
