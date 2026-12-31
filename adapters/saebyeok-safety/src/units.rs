// SPDX-License-Identifier: Apache-2.0
//! Finite-only SI scalar newtypes, fixed coordinate frames, and `no_std` deterministic math.

use core::f64::consts::PI;

/// Canonical Fail-Closed rejection codes returned by `saebyeok-safety`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetyError {
    /// Non-finite (`NaN`, `±Inf`) or subnormal floating-point input rejected.
    NonFiniteOrSubnormal,
    /// Value violates a strict sign or domain invariant (e.g. negative distance or non-positive accel).
    InvalidDomain,
    /// Monotonic timestamp went backward or lies in the future relative to consumer clock.
    RetrogradeTimestamp,
    /// Proposal `valid_until_mono_ns` is already expired or precedes `issued_mono_ns`.
    ProposalExpired,
    /// Proposal sequence number is not strictly monotonic (`seq <= last_accepted_seq`).
    NonMonotonicSequence,
    /// Proposal coordinate frame is not permitted for the requested operation.
    DisallowedFrame,
    /// Required obstacle clearance telemetry is missing or stale (never treated as "no obstacle").
    MissingObstacleTelemetry,
    /// Required motor temperature telemetry is missing when `allow_missing_motor_temp == false`.
    MissingMotorTelemetry,
    /// Angular uncertainty `theta_err(dt)` exceeded `theta_margin`.
    StaleHeadingUncertainty,
    /// Effective 2-axis motion uncertainty `d_err_eff(dt)` exceeded `d_margin`.
    StaleMotionUncertainty,
    /// Commanded velocity exceeds static envelope beyond micro-tolerance (reject-first; prevents unit confusion).
    EnvelopeExceeded,
    /// Commanded linear velocity exceeds closed-form braking speed bound `v_safe`.
    BrakingEnvelopeExceeded,
    /// Motor temperature reached hard stop threshold (`>= motor_temp_stop_c`).
    MotorOverTemperature,
}

/// Fixed robot coordinate frame enum (prevents arbitrary untyped frame strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoordFrame {
    Map,
    Odom,
    BaseLink,
    SensorOptical,
}

/// Monotonic clock timestamp in nanoseconds (`CLOCK_MONOTONIC` / `CLOCK_BOOTTIME` domain only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TimestampMonoNs(u64);

impl TimestampMonoNs {
    #[must_use]
    pub const fn new(ns: u64) -> Self {
        Self(ns)
    }

    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Checked elapsed nanoseconds (`self - earlier`), returning `RetrogradeTimestamp` on underflow.
    pub const fn checked_elapsed_since(self, earlier: Self) -> Result<u64, SafetyError> {
        match self.0.checked_sub(earlier.0) {
            Some(dt) => Ok(dt),
            None => Err(SafetyError::RetrogradeTimestamp),
        }
    }
}

#[inline]
fn validate_finite_normal(v: f64) -> Result<f64, SafetyError> {
    if !v.is_finite() || v.is_subnormal() {
        return Err(SafetyError::NonFiniteOrSubnormal);
    }
    // Canonicalize -0.0 to +0.0 for deterministic bit equality.
    if v == 0.0 {
        Ok(0.0)
    } else {
        Ok(v)
    }
}

macro_rules! define_si_scalar {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
        pub struct $name(f64);

        impl $name {
            /// Construct a finite, non-subnormal SI value. Rejects `NaN`, `±Inf`, and subnormals.
            pub fn try_new(value: f64) -> Result<Self, SafetyError> {
                Ok(Self(validate_finite_normal(value)?))
            }

            /// Construct a strictly non-negative (`>= 0.0`) finite SI value.
            pub fn try_non_negative(value: f64) -> Result<Self, SafetyError> {
                let v = validate_finite_normal(value)?;
                if !(v >= 0.0) {
                    return Err(SafetyError::InvalidDomain);
                }
                Ok(Self(v))
            }

            /// Construct a strictly positive (`> 0.0`) finite SI value.
            pub fn try_positive(value: f64) -> Result<Self, SafetyError> {
                let v = validate_finite_normal(value)?;
                if !(v > 0.0) {
                    return Err(SafetyError::InvalidDomain);
                }
                Ok(Self(v))
            }

            #[must_use]
            pub const fn get(self) -> f64 {
                self.0
            }

            #[must_use]
            pub fn abs(self) -> f64 {
                if self.0 < 0.0 {
                    -self.0
                } else {
                    self.0
                }
            }
        }
    };
}

define_si_scalar!(Meters, "SI distance / length in meters (m).");
define_si_scalar!(Radians, "SI angle in radians (rad).");
define_si_scalar!(MetersPerSec, "SI linear velocity in meters per second (m/s).");
define_si_scalar!(RadiansPerSec, "SI angular velocity in radians per second (rad/s).");
define_si_scalar!(MetersPerSecSq, "SI linear acceleration in meters per second squared (m/s^2).");
define_si_scalar!(RadiansPerSecSq, "SI angular acceleration in radians per second squared (rad/s^2).");

impl Radians {
    /// Wrap angle into canonical `(-pi, pi]` interval.
    #[must_use]
    pub fn wrap_pi(self) -> Self {
        let two_pi = 2.0 * PI;
        let mut x = self.0 % two_pi;
        if x > PI {
            x -= two_pi;
        } else if x <= -PI {
            x += two_pi;
        }
        if x == 0.0 {
            x = 0.0;
        }
        Self(x)
    }
}

/// Deterministic `no_std` square root for non-negative finite `f64` via Newton-Raphson.
/// Returns `0.0` for `x <= 0.0` or non-finite inputs (caller validates finiteness first).
#[must_use]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if !(x > 0.0) || !x.is_finite() {
        return 0.0;
    }
    // Initial seed using IEEE-754 exponent halving for rapid quadratic convergence.
    let bits = x.to_bits();
    let seed_bits = (bits >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1);
    let mut g = f64::from_bits(seed_bits);
    // 6 Newton iterations achieve full 53-bit IEEE-754 precision.
    let mut i = 0;
    while i < 6 {
        g = 0.5 * (g + x / g);
        i += 1;
    }
    g
}

/// Deterministic `no_std` `sin(theta / 2)` for `theta in [0, pi]` (so `u = theta / 2 in [0, pi/2]`).
/// Uses 7-term Taylor polynomial around 0 (`max error < 1e-9` across `[0, pi/2]`).
#[must_use]
pub(crate) fn sin_half_clamped(theta_rad: f64) -> f64 {
    if !(theta_rad > 0.0) || !theta_rad.is_finite() {
        return 0.0;
    }
    let clamped = if theta_rad > PI { PI } else { theta_rad };
    let u = 0.5 * clamped;
    let u2 = u * u;
    let u3 = u2 * u;
    let u5 = u3 * u2;
    let u7 = u5 * u2;
    let u9 = u7 * u2;
    let u11 = u9 * u2;
    let u13 = u11 * u2;
    let s = u
        - u3 / 6.0
        + u5 / 120.0
        - u7 / 5_040.0
        + u9 / 362_880.0
        - u11 / 39_916_800.0
        + u13 / 6_227_020_800.0;
    if s > 1.0 {
        1.0
    } else if s < 0.0 {
        0.0
    } else {
        s
    }
}
