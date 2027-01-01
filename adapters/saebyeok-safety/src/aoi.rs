// SPDX-License-Identifier: Apache-2.0
//! P3: 2-Axis Reachable-Bound Age-of-Information (AoI) & Inference Latency Gate.
//!
//! Computes worst-case translational and rotational position uncertainty across
//! `dt = (now_mono_ns - obs_mono_ns) + infer_latency_ns` with velocity saturation:
//!   - `t_acc = min(dt, max(0, v_max - |v|) / a_max)`
//!   - `d_trans(dt) = |v|*dt + 0.5*a_max*t_acc^2 + a_max*t_acc*(dt - t_acc) + v_obs_max*dt + pos_sigma`
//!   - `t_alpha = min(dt, max(0, omega_max - |omega|) / alpha_max)`
//!   - `theta_err(dt) = |omega|*dt + 0.5*alpha_max*t_alpha^2 + alpha_max*t_alpha*(dt - t_alpha)`
//!   - `d_err_eff(dt) = d_trans(dt) + 2*L_ref*sin(min(theta_err(dt), pi)/2)`
//!
//! Fail-Closed rules:
//!   - Retrograde or future `obs_mono_ns > now_mono_ns` -> `RetrogradeTimestamp`.
//!   - Missing (`None`) observed `v` or `omega` -> conservatively substitutes `v_max` / `omega_max`.
//!   - Negated comparisons `!(x <= margin)` ensure `NaN` can never pass.

use crate::units::{
    sin_half_clamped, Meters, MetersPerSec, MetersPerSecSq, Radians, RadiansPerSec,
    RadiansPerSecSq, SafetyError, TimestampMonoNs,
};

const NS_PER_SEC: f64 = 1_000_000_000.0;

/// Static platform kinematic bounds and safety margins for P3 AoI evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionAoiParams {
    pub v_max: MetersPerSec,
    pub a_max: MetersPerSecSq,
    pub omega_max: RadiansPerSec,
    pub alpha_max: RadiansPerSecSq,
    /// Worst-case dynamic obstacle speed (e.g. approaching pedestrian, m/s).
    pub v_obs_max: MetersPerSec,
    /// Reference lever arm (body circumradius for collision or target lookahead distance, m).
    pub l_ref: Meters,
    /// Localization position uncertainty upper bound `k * sigma_pos` (m).
    pub pos_sigma_bound: Meters,
    /// Maximum allowed effective 2-axis position uncertainty (m).
    pub d_margin: Meters,
    /// Maximum allowed heading uncertainty (rad, e.g. 0.26 rad ~= 15 deg).
    pub theta_margin: Radians,
}

/// Per-evaluation telemetry and consumer-measured timing inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionAoiInput {
    pub obs_mono_ns: TimestampMonoNs,
    pub now_mono_ns: TimestampMonoNs,
    /// Inference + transport latency measured by the evaluator's own monotonic clock (ns).
    pub infer_latency_ns: u64,
    /// Observed linear velocity (`None` when odom is missing/stale -> substitutes `v_max`).
    pub observed_v: Option<MetersPerSec>,
    /// Observed angular velocity (`None` when odom is missing/stale -> substitutes `omega_max`).
    pub observed_omega: Option<RadiansPerSec>,
}

/// Deterministic output of a passing P3 2-axis AoI evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionAoiOutcome {
    pub total_dt_s: f64,
    pub d_trans_m: f64,
    pub theta_err_rad: f64,
    pub d_err_eff_m: f64,
}

/// Evaluate the 2-axis reachable-bound motion uncertainty gate (Fail-Closed).
pub fn evaluate_motion_aoi_gate(
    params: &MotionAoiParams,
    input: &MotionAoiInput,
) -> Result<MotionAoiOutcome, SafetyError> {
    let v_max = params.v_max.get();
    let a_max = params.a_max.get();
    let omega_max = params.omega_max.get();
    let alpha_max = params.alpha_max.get();
    let v_obs_max = params.v_obs_max.get();
    let l_ref = params.l_ref.get();
    let pos_sigma = params.pos_sigma_bound.get();
    let d_margin = params.d_margin.get();
    let theta_margin = params.theta_margin.get();

    if !(v_max >= 0.0)
        || !(a_max > 0.0)
        || !(omega_max >= 0.0)
        || !(alpha_max > 0.0)
        || !(v_obs_max >= 0.0)
        || !(l_ref >= 0.0)
        || !(pos_sigma >= 0.0)
        || !(d_margin > 0.0)
        || !(theta_margin > 0.0)
    {
        return Err(SafetyError::InvalidDomain);
    }

    let aoi_ns = input.now_mono_ns.checked_elapsed_since(input.obs_mono_ns)?;
    let total_ns = aoi_ns
        .checked_add(input.infer_latency_ns)
        .ok_or(SafetyError::InvalidDomain)?;
    let dt = (total_ns as f64) / NS_PER_SEC;
    if !dt.is_finite() || !(dt >= 0.0) {
        return Err(SafetyError::NonFiniteOrSubnormal);
    }

    // Fail-Closed: missing velocity assumes platform maximum; observed speed exceeding
    // static platform envelope is rejected instead of clamped down (M5).
    let v_abs = match input.observed_v {
        Some(v) => {
            let a = v.abs();
            if !(a <= v_max) {
                return Err(SafetyError::EnvelopeExceeded);
            }
            a
        }
        None => v_max,
    };
    let omega_abs = match input.observed_omega {
        Some(w) => {
            let a = w.abs();
            if !(a <= omega_max) {
                return Err(SafetyError::EnvelopeExceeded);
            }
            a
        }
        None => omega_max,
    };

    // Translational reachable bound with velocity saturation at v_max.
    let dv = (v_max - v_abs).max(0.0);
    let t_acc = dt.min(dv / a_max);
    let d_trans = v_abs * dt
        + 0.5 * a_max * t_acc * t_acc
        + a_max * t_acc * (dt - t_acc)
        + v_obs_max * dt
        + pos_sigma;

    // Rotational reachable bound with angular velocity saturation at omega_max.
    let dw = (omega_max - omega_abs).max(0.0);
    let t_alpha = dt.min(dw / alpha_max);
    let theta_err =
        omega_abs * dt + 0.5 * alpha_max * t_alpha * t_alpha + alpha_max * t_alpha * (dt - t_alpha);

    // Effective 2-axis position uncertainty including chord length from heading error.
    let d_err_eff = d_trans + 2.0 * l_ref * sin_half_clamped(theta_err);

    if !d_trans.is_finite() || !theta_err.is_finite() || !d_err_eff.is_finite() {
        return Err(SafetyError::NonFiniteOrSubnormal);
    }

    if !(theta_err <= theta_margin) {
        return Err(SafetyError::StaleHeadingUncertainty);
    }
    if !(d_err_eff <= d_margin) {
        return Err(SafetyError::StaleMotionUncertainty);
    }

    Ok(MotionAoiOutcome {
        total_dt_s: dt,
        d_trans_m: d_trans,
        theta_err_rad: theta_err,
        d_err_eff_m: d_err_eff,
    })
}
