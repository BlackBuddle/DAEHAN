// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 3-Tier Demand & Lease-Pinned Resource Arbiter (`#![forbid(unsafe_code)]`, `0` OS I/O):
//! - Zero hardcoded application names.
//! - Tier 1: 4 fixed workload-state rules (`LEASE_PINNED`, `RT_ROBOT_ACTIVE`, `HARD_FLOOR < 12%`,
//!   `SEAT0_HUMAN_ACTIVE` pausing `seat0` actuation only without evicting AI VRAM).
//! - Tier 2: 4-factor causal separation (`external_gpu`, `internal_cold_miss`, `thermal_tbw`,
//!   `active_turn_urgency`) + critical damping (`ζ = 1.0`) + `200 ms` hysteresis.
//! - Tier 3: Optional external JSON override (`parse_arbiter_policy_json`).
//! - Safe Baseline Fallback on non-finite (`NaN`/`Inf`) telemetry inputs.

use daehan_contract::{
    ArbiterShmFrame, FLAG_HARD_FLOOR, FLAG_LEASE_PINNED, FLAG_POLICY_OVERRIDE,
    FLAG_RT_ROBOT_ACTIVE, FLAG_SEAT0_HUMAN_ACTIVE,
};

use crate::json_mini::{parse_json, JsonValue};

/// Canonical `64 MiB` elastic expert cache chunk size in MiB.
pub const ARBITER_CHUNK_MIB: f64 = 64.0;

/// Canonical `64 MiB` elastic expert cache chunk size in bytes.
pub const ARBITER_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

/// Default physical OOM floor (`12%` free VRAM).
pub const DEFAULT_HARD_FLOOR_VRAM_FREE_RATIO: f64 = 0.12;

/// Default soft VRAM free ratio below which external pressure is considered non-lightweight.
pub const DEFAULT_SOFT_VRAM_FREE_RATIO: f64 = 0.15;

/// Default external GPU VRAM contention threshold (`256 MiB`).
pub const DEFAULT_EXTERNAL_VRAM_TRIGGER_MIB: f64 = 256.0;

/// Default sustained contention hysteresis window (`200 ms`).
pub const DEFAULT_HYSTERESIS_MS: u64 = 200;

/// Configuration parameters for [`ResourceArbiter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArbiterConfig {
    pub external_vram_trigger_mib: f64,
    pub hysteresis_ms: u64,
    pub hard_floor_vram_free_ratio: f64,
    pub soft_vram_free_ratio: f64,
    pub chunk_size_mib: f64,
    pub max_yield_chunks_per_tick: i16,
    pub max_total_yield_chunks: i16,
    pub damping_omega_rad_s: f64,
    pub base_cpu_ai_core_pct: u8,
    pub cold_miss_boost_cpu_pct: u8,
    pub thermal_clamp_cpu_pct: u8,
}

impl Default for ArbiterConfig {
    fn default() -> Self {
        Self {
            external_vram_trigger_mib: DEFAULT_EXTERNAL_VRAM_TRIGGER_MIB,
            hysteresis_ms: DEFAULT_HYSTERESIS_MS,
            hard_floor_vram_free_ratio: DEFAULT_HARD_FLOOR_VRAM_FREE_RATIO,
            soft_vram_free_ratio: DEFAULT_SOFT_VRAM_FREE_RATIO,
            chunk_size_mib: ARBITER_CHUNK_MIB,
            max_yield_chunks_per_tick: 4,
            max_total_yield_chunks: 24,
            damping_omega_rad_s: 4.0,
            base_cpu_ai_core_pct: 60,
            cold_miss_boost_cpu_pct: 85,
            thermal_clamp_cpu_pct: 40,
        }
    }
}

/// Optional Tier-3 external override rules parsed purely from JSON via [`parse_arbiter_policy_json`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ArbiterPolicyOverride {
    pub force_pin: Option<bool>,
    pub max_yield_chunks: Option<i16>,
    pub external_vram_trigger_mib: Option<f64>,
    pub hysteresis_ms: Option<u64>,
    pub min_vram_free_ratio: Option<f64>,
    pub cpu_ai_core_pct_cap: Option<u8>,
}

/// Pure safe parser for optional Tier-3 `arbiter_policy.json` overrides (`0` IO, `0` unsafe).
pub fn parse_arbiter_policy_json(input: &str) -> Result<ArbiterPolicyOverride, String> {
    let val = parse_json(input).map_err(|e| format!("arbiter policy JSON parse error: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("arbiter policy root must be a JSON object".to_owned());
    };
    let mut ov = ArbiterPolicyOverride::default();

    if let Some(v) = obj.get("force_pin") {
        match v {
            JsonValue::Bool(b) => ov.force_pin = Some(*b),
            JsonValue::Null => {}
            _ => return Err("arbiter policy 'force_pin' must be boolean".to_owned()),
        }
    }
    if let Some(v) = obj.get("max_yield_chunks") {
        match v {
            JsonValue::Null => {}
            _ => {
                let raw = v
                    .as_i64()
                    .ok_or_else(|| "arbiter policy 'max_yield_chunks' must be integer".to_owned())?;
                if !(0..=1024).contains(&raw) {
                    return Err(
                        "arbiter policy 'max_yield_chunks' out of range [0, 1024]".to_owned()
                    );
                }
                ov.max_yield_chunks = Some(raw as i16);
            }
        }
    }
    if let Some(v) = obj.get("external_vram_trigger_mib") {
        match v {
            JsonValue::Null => {}
            _ => {
                let raw = v.as_f64().ok_or_else(|| {
                    "arbiter policy 'external_vram_trigger_mib' must be number".to_owned()
                })?;
                if !raw.is_finite() || !(64.0..=16_384.0).contains(&raw) {
                    return Err(
                        "arbiter policy 'external_vram_trigger_mib' must be finite in [64, 16384]"
                            .to_owned(),
                    );
                }
                ov.external_vram_trigger_mib = Some(raw);
            }
        }
    }
    if let Some(v) = obj.get("hysteresis_ms") {
        match v {
            JsonValue::Null => {}
            _ => {
                let raw = v
                    .as_u64()
                    .ok_or_else(|| "arbiter policy 'hysteresis_ms' must be non-negative integer".to_owned())?;
                if raw > 10_000 {
                    return Err("arbiter policy 'hysteresis_ms' exceeds 10000 ms ceiling".to_owned());
                }
                ov.hysteresis_ms = Some(raw);
            }
        }
    }
    if let Some(v) = obj.get("min_vram_free_ratio") {
        match v {
            JsonValue::Null => {}
            _ => {
                let raw = v.as_f64().ok_or_else(|| {
                    "arbiter policy 'min_vram_free_ratio' must be number".to_owned()
                })?;
                if !raw.is_finite() || !(0.05..=0.50).contains(&raw) {
                    return Err(
                        "arbiter policy 'min_vram_free_ratio' must be finite in [0.05, 0.50]"
                            .to_owned(),
                    );
                }
                ov.min_vram_free_ratio = Some(raw);
            }
        }
    }
    if let Some(v) = obj.get("cpu_ai_core_pct_cap") {
        match v {
            JsonValue::Null => {}
            _ => {
                let raw = v.as_u64().ok_or_else(|| {
                    "arbiter policy 'cpu_ai_core_pct_cap' must be non-negative integer".to_owned()
                })?;
                if raw > 100 {
                    return Err("arbiter policy 'cpu_ai_core_pct_cap' must be <= 100".to_owned());
                }
                ov.cpu_ai_core_pct_cap = Some(raw as u8);
            }
        }
    }
    Ok(ov)
}

/// Measured per-tick telemetry input supplied to [`ResourceArbiter::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArbiterTelemetryInput {
    pub dt_ms: u64,
    pub vram_free_mib: f64,
    pub vram_total_mib: f64,
    pub external_vram_delta_mib: f64,
    pub cold_miss_rate: f64,
    pub thermal_pressure: f64,
    pub tbw_pressure: f64,
    pub active_inference_turn: bool,
    pub user_pinned: bool,
    pub rt_robot_active: bool,
    pub seat0_human_active: bool,
    pub lease_ttl_ms: u32,
    pub current_evicted_chunks: usize,
    pub current_resident_chunks: usize,
    pub power_state: u8,
}

impl Default for ArbiterTelemetryInput {
    fn default() -> Self {
        Self {
            dt_ms: 10,
            vram_free_mib: 4_096.0,
            vram_total_mib: 12_288.0,
            external_vram_delta_mib: 0.0,
            cold_miss_rate: 0.0,
            thermal_pressure: 0.0,
            tbw_pressure: 0.0,
            active_inference_turn: false,
            user_pinned: false,
            rt_robot_active: false,
            seat0_human_active: false,
            lease_ttl_ms: 0,
            current_evicted_chunks: 0,
            current_resident_chunks: 32,
            power_state: 0,
        }
    }
}

/// Deterministic action classification emitted by [`ResourceArbiter::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArbiterActionKind {
    Hold,
    YieldVram,
    ReclaimVram,
    HardFloorEvict,
    BoostCpuForColdMiss,
    ThermalTbwClamp,
    SafeBaselineFallback,
}

/// Per-tick arbitration output consumed by `daehand` and mirrored to `DHARB001` SHM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArbiterDecision {
    pub action: ArbiterActionKind,
    pub flags: u32,
    pub causal_scores_q8: [u16; 4],
    pub vram_target_delta_chunks: i16,
    pub cpu_ai_core_pct: u8,
    pub power_state: u8,
    pub lease_ttl_ms: u32,
    pub evicted_bytes_last_tick: u64,
    pub fallback_used: bool,
    pub policy_override_applied: bool,
    pub sustained_contention_ms: u64,
}

/// Stateful 3-Tier Demand & Lease-Pinned Resource Arbiter (`ζ = 1.0`, `200 ms` hysteresis).
#[derive(Debug, Clone)]
pub struct ResourceArbiter {
    config: ArbiterConfig,
    policy_override: Option<ArbiterPolicyOverride>,
    sustained_ext_ms: u64,
    calm_ms: u64,
    damped_yield_x: f64,
    damped_yield_v: f64,
    last_nonzero_dir: i8,
    ms_since_dir_change: u64,
    seq_counter: u64,
}

impl Default for ResourceArbiter {
    fn default() -> Self {
        Self::new(ArbiterConfig::default())
    }
}

impl ResourceArbiter {
    #[must_use]
    pub fn new(config: ArbiterConfig) -> Self {
        Self {
            config,
            policy_override: None,
            sustained_ext_ms: 0,
            calm_ms: 0,
            damped_yield_x: 0.0,
            damped_yield_v: 0.0,
            last_nonzero_dir: 0,
            ms_since_dir_change: u64::MAX / 2,
            seq_counter: 0,
        }
    }

    pub fn set_policy_override(&mut self, policy_override: Option<ArbiterPolicyOverride>) {
        self.policy_override = policy_override;
    }

    #[must_use]
    pub const fn policy_override(&self) -> Option<ArbiterPolicyOverride> {
        self.policy_override
    }

    #[must_use]
    pub const fn config(&self) -> ArbiterConfig {
        self.config
    }

    /// Evaluate one telemetry tick and produce an [`ArbiterDecision`].
    #[must_use]
    pub fn step(&mut self, input: &ArbiterTelemetryInput) -> ArbiterDecision {
        let dt_ms = input.dt_ms.max(1);
        self.ms_since_dir_change = self.ms_since_dir_change.saturating_add(dt_ms);

        let ov = self.policy_override;
        let policy_override_applied = ov.is_some();
        let trigger_mib = ov
            .and_then(|o| o.external_vram_trigger_mib)
            .unwrap_or(self.config.external_vram_trigger_mib);
        let hysteresis_ms = ov
            .and_then(|o| o.hysteresis_ms)
            .unwrap_or(self.config.hysteresis_ms);
        let hard_floor_ratio = ov
            .and_then(|o| o.min_vram_free_ratio)
            .unwrap_or(self.config.hard_floor_vram_free_ratio)
            .clamp(0.05, 0.50);
        let soft_free_ratio = self.config.soft_vram_free_ratio.max(hard_floor_ratio + 0.03);
        let chunk_mib = if self.config.chunk_size_mib.is_finite() && self.config.chunk_size_mib > 0.0
        {
            self.config.chunk_size_mib
        } else {
            ARBITER_CHUNK_MIB
        };
        let max_step = ov
            .and_then(|o| o.max_yield_chunks)
            .unwrap_or(self.config.max_yield_chunks_per_tick)
            .max(0);
        let max_total_yield = ov
            .and_then(|o| o.max_yield_chunks)
            .map(|m| m.max(0))
            .unwrap_or(self.config.max_total_yield_chunks.max(0));
        let cpu_cap = ov.and_then(|o| o.cpu_ai_core_pct_cap).unwrap_or(100).min(100);

        let mut flags = 0u32;
        if policy_override_applied {
            flags |= FLAG_POLICY_OVERRIDE;
        }
        let lease_pinned = input.active_inference_turn
            || input.user_pinned
            || ov.and_then(|o| o.force_pin).unwrap_or(false);
        if lease_pinned {
            flags |= FLAG_LEASE_PINNED;
        }
        if input.seat0_human_active {
            flags |= FLAG_SEAT0_HUMAN_ACTIVE;
        }
        if input.rt_robot_active {
            flags |= FLAG_RT_ROBOT_ACTIVE;
        }

        // Safe Baseline Fallback: detect any non-finite float or invalid VRAM total.
        let vram_valid = input.vram_free_mib.is_finite()
            && input.vram_total_mib.is_finite()
            && input.vram_total_mib > 0.0
            && input.vram_free_mib >= 0.0;
        let all_floats_finite = vram_valid
            && input.external_vram_delta_mib.is_finite()
            && input.cold_miss_rate.is_finite()
            && input.thermal_pressure.is_finite()
            && input.tbw_pressure.is_finite();

        let vram_free_ratio = if vram_valid {
            (input.vram_free_mib / input.vram_total_mib).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let hard_floor_breached = vram_valid && (vram_free_ratio < hard_floor_ratio);
        if hard_floor_breached {
            flags |= FLAG_HARD_FLOOR;
        }

        if !all_floats_finite {
            // Safe Baseline Fallback: 0 eviction unless HARD_FLOOR is strictly breached.
            self.sustained_ext_ms = 0;
            self.calm_ms = 0;
            self.damped_yield_v = 0.0;
            let (delta_chunks, action) = if hard_floor_breached {
                let deficit_mib =
                    (hard_floor_ratio * input.vram_total_mib - input.vram_free_mib).max(0.0);
                let needed = ceil_chunks_i16(deficit_mib, chunk_mib, input.current_resident_chunks);
                (-needed, ArbiterActionKind::HardFloorEvict)
            } else {
                (0, ArbiterActionKind::SafeBaselineFallback)
            };
            let evicted_bytes = delta_to_evicted_bytes(delta_chunks);
            return ArbiterDecision {
                action,
                flags,
                causal_scores_q8: [
                    if hard_floor_breached { 255 } else { 0 },
                    0,
                    0,
                    if lease_pinned || input.rt_robot_active {
                        255
                    } else {
                        0
                    },
                ],
                vram_target_delta_chunks: delta_chunks,
                cpu_ai_core_pct: self.config.base_cpu_ai_core_pct.min(cpu_cap),
                power_state: input.power_state,
                lease_ttl_ms: input.lease_ttl_ms,
                evicted_bytes_last_tick: evicted_bytes,
                fallback_used: true,
                policy_override_applied,
                sustained_contention_ms: self.sustained_ext_ms,
            };
        }

        // 4-factor causal scores in [0.0, 1.0].
        // Gate soft_free_ratio amplification strictly on real measured external demand
        // (`external_vram_delta_mib > trigger_mib`) so normal 12.3% resident headroom on
        // 12 GiB GPUs never triggers false idle eviction; `hard_floor_breached` (< 12%)
        // continues to guard OOM unconditionally.
        let ext_excess = (input.external_vram_delta_mib - trigger_mib).max(0.0);
        let mut s_ext = (ext_excess / 768.0).clamp(0.0, 1.0);
        if input.external_vram_delta_mib > trigger_mib && vram_free_ratio < soft_free_ratio {
            let soft_s = ((soft_free_ratio - vram_free_ratio) / soft_free_ratio).clamp(0.0, 1.0);
            if soft_s > s_ext {
                s_ext = soft_s;
            }
        }
        let s_cold = input.cold_miss_rate.clamp(0.0, 1.0);
        let s_therm = input
            .thermal_pressure
            .max(input.tbw_pressure)
            .clamp(0.0, 1.0);
        let s_turn = if lease_pinned || input.rt_robot_active {
            1.0
        } else {
            0.0
        };
        let causal_scores_q8 = [
            to_q8(s_ext),
            to_q8(s_cold),
            to_q8(s_therm),
            to_q8(s_turn),
        ];

        // Hysteresis timer update for measured external GPU contention.
        let ext_contending = input.external_vram_delta_mib > trigger_mib;
        if ext_contending {
            self.sustained_ext_ms = self.sustained_ext_ms.saturating_add(dt_ms);
            self.calm_ms = 0;
        } else {
            self.sustained_ext_ms = 0;
            self.calm_ms = self.calm_ms.saturating_add(dt_ms);
        }

        let mut cpu_pct = self.config.base_cpu_ai_core_pct.min(cpu_cap);
        let mut power_state = input.power_state;
        let mut delta_chunks: i16 = 0;
        let mut action = ArbiterActionKind::Hold;

        // Tier 1 Rule 3: HARD_FLOOR (< 12% free) overrides pins to prevent OOM.
        if hard_floor_breached {
            let deficit_mib =
                (hard_floor_ratio * input.vram_total_mib - input.vram_free_mib).max(0.0);
            let needed = ceil_chunks_i16(deficit_mib, chunk_mib, input.current_resident_chunks);
            delta_chunks = -needed;
            self.damped_yield_x = (input.current_evicted_chunks + (needed as usize)) as f64;
            self.damped_yield_v = 0.0;
            self.record_direction(-1);
            action = ArbiterActionKind::HardFloorEvict;
        } else if s_cold > s_ext && s_cold >= 0.50 {
            // Tier 2 Causal Separation: Internal cold-miss dominates -> boost CPU cores, 0 VRAM eviction.
            cpu_pct = self.config.cold_miss_boost_cpu_pct.min(cpu_cap);
            delta_chunks = 0;
            action = ArbiterActionKind::BoostCpuForColdMiss;
        } else if lease_pinned || input.rt_robot_active {
            // Tier 1 Rules 1 & 2: LEASE_PINNED / RT_ROBOT_ACTIVE protect AI VRAM from voluntary yield.
            delta_chunks = 0;
            action = ArbiterActionKind::Hold;
        } else if s_therm > s_ext && s_therm >= 0.65 {
            // Tier 2 Causal Separation: Thermal/TBW dominates -> clamp CPU/power, 0 VRAM eviction.
            cpu_pct = self.config.thermal_clamp_cpu_pct.min(cpu_cap);
            if power_state == 0 {
                power_state = 1;
            }
            delta_chunks = 0;
            action = ArbiterActionKind::ThermalTbwClamp;
        } else if !ext_contending {
            // Lightweight activity (mouse/typing/<=256 MiB app launches with healthy free ratio):
            // 0 eviction! Only consider critically damped reclaim after 2x hysteresis calm window.
            if self.calm_ms >= hysteresis_ms.saturating_mul(2)
                && input.current_evicted_chunks > 0
                && vram_free_ratio >= 0.25
                && self.can_apply_direction(1, hysteresis_ms)
            {
                let target_evicted = self.step_critical_damping(0.0, dt_ms);
                if target_evicted < input.current_evicted_chunks {
                    let reclaim = (input.current_evicted_chunks - target_evicted)
                        .min(2)
                        .min(i16::MAX as usize) as i16;
                    if reclaim > 0 {
                        delta_chunks = reclaim;
                        self.record_direction(1);
                        action = ArbiterActionKind::ReclaimVram;
                    }
                }
            }
        } else if self.sustained_ext_ms >= hysteresis_ms && s_ext > 0.0 && max_step > 0 {
            // Tier 2 Sustained External Contention (>= 200 ms): critically damped zeta = 1.0 step.
            if self.can_apply_direction(-1, hysteresis_ms) {
                let target_by_ext = (ext_excess / chunk_mib).ceil();
                let target_by_soft = if vram_free_ratio < soft_free_ratio {
                    ((soft_free_ratio * input.vram_total_mib - input.vram_free_mib).max(0.0)
                        / chunk_mib)
                        .ceil()
                } else {
                    0.0
                };
                let desired_total = target_by_ext
                    .max(target_by_soft)
                    .max(1.0)
                    .min(f64::from(max_total_yield));
                let target_evicted = self.step_critical_damping(desired_total, dt_ms);
                let desired_step = if target_evicted > input.current_evicted_chunks {
                    target_evicted - input.current_evicted_chunks
                } else if (desired_total as usize) > input.current_evicted_chunks {
                    // Guarantee bounded forward progress once hysteresis has elapsed.
                    1
                } else {
                    0
                };
                let step = desired_step
                    .min(max_step as usize)
                    .min(input.current_resident_chunks)
                    .min(i16::MAX as usize) as i16;
                if step > 0 {
                    delta_chunks = -step;
                    self.record_direction(-1);
                    action = ArbiterActionKind::YieldVram;
                }
            }
        }

        // Seat0 human activity: keep VRAM protected on lightweight actions, trim CPU slightly
        // if not in cold-miss boost so desktop UI remains responsive.
        if input.seat0_human_active && action == ArbiterActionKind::Hold {
            cpu_pct = cpu_pct.min(self.config.base_cpu_ai_core_pct);
        }

        ArbiterDecision {
            action,
            flags,
            causal_scores_q8,
            vram_target_delta_chunks: delta_chunks,
            cpu_ai_core_pct: cpu_pct.min(100),
            power_state,
            lease_ttl_ms: input.lease_ttl_ms,
            evicted_bytes_last_tick: delta_to_evicted_bytes(delta_chunks),
            fallback_used: false,
            policy_override_applied,
            sustained_contention_ms: self.sustained_ext_ms,
        }
    }

    /// Evaluate one telemetry tick and build a committed even-`seq_write` [`ArbiterShmFrame`].
    #[must_use]
    pub fn step_into_shm_frame(
        &mut self,
        input: &ArbiterTelemetryInput,
    ) -> (ArbiterDecision, ArbiterShmFrame) {
        let decision = self.step(input);
        self.seq_counter = self.seq_counter.wrapping_add(2);
        let frame = ArbiterShmFrame::new_with_crc(
            decision.flags,
            self.seq_counter,
            decision.causal_scores_q8,
            decision.vram_target_delta_chunks,
            decision.cpu_ai_core_pct,
            decision.power_state,
            decision.lease_ttl_ms,
            decision.evicted_bytes_last_tick,
        );
        (decision, frame)
    }

    fn step_critical_damping(&mut self, desired_x: f64, dt_ms: u64) -> usize {
        // Symplectic Euler integration of x'' + 2*omega*x' + omega^2*(x - x_d) = 0 (zeta = 1.0).
        let dt_s = ((dt_ms as f64) / 1000.0).clamp(0.001, 0.100);
        let omega = if self.config.damping_omega_rad_s.is_finite()
            && self.config.damping_omega_rad_s > 0.0
        {
            self.config.damping_omega_rad_s.clamp(0.5, 20.0)
        } else {
            4.0
        };
        let err = desired_x - self.damped_yield_x;
        let acc = (omega * omega) * err - 2.0 * omega * self.damped_yield_v;
        self.damped_yield_v += acc * dt_s;
        self.damped_yield_x = (self.damped_yield_x + self.damped_yield_v * dt_s).max(0.0);
        if !self.damped_yield_x.is_finite() {
            self.damped_yield_x = 0.0;
            self.damped_yield_v = 0.0;
            return 0;
        }
        self.damped_yield_x.round() as usize
    }

    fn can_apply_direction(&self, dir: i8, hysteresis_ms: u64) -> bool {
        if self.last_nonzero_dir == 0 || self.last_nonzero_dir == dir {
            return true;
        }
        self.ms_since_dir_change >= hysteresis_ms
    }

    fn record_direction(&mut self, dir: i8) {
        if self.last_nonzero_dir != 0 && self.last_nonzero_dir != dir {
            self.ms_since_dir_change = 0;
        }
        self.last_nonzero_dir = dir;
    }
}

#[inline]
fn to_q8(val: f64) -> u16 {
    if !val.is_finite() {
        return 0;
    }
    (val.clamp(0.0, 1.0) * 255.0).round() as u16
}

#[inline]
fn ceil_chunks_i16(deficit_mib: f64, chunk_mib: f64, resident: usize) -> i16 {
    if resident == 0 || !deficit_mib.is_finite() || deficit_mib <= 0.0 {
        return 0;
    }
    let raw = (deficit_mib / chunk_mib).ceil();
    let count = if !raw.is_finite() || raw <= 0.0 {
        1usize
    } else if raw >= (resident as f64) {
        resident
    } else {
        (raw as usize).max(1)
    };
    count.min(resident).min(i16::MAX as usize) as i16
}

#[inline]
fn delta_to_evicted_bytes(delta_chunks: i16) -> u64 {
    if delta_chunks < 0 {
        (delta_chunks.unsigned_abs() as u64).saturating_mul(ARBITER_CHUNK_BYTES)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_arbiter_policy_json_valid_and_invalid() {
        let ok = parse_arbiter_policy_json(
            r#"{"force_pin":true,"max_yield_chunks":3,"external_vram_trigger_mib":384.0,"hysteresis_ms":300,"min_vram_free_ratio":0.14,"cpu_ai_core_pct_cap":90}"#,
        )
        .expect("valid policy json");
        assert_eq!(ok.force_pin, Some(true));
        assert_eq!(ok.max_yield_chunks, Some(3));
        assert_eq!(ok.external_vram_trigger_mib, Some(384.0));
        assert_eq!(ok.hysteresis_ms, Some(300));
        assert_eq!(ok.min_vram_free_ratio, Some(0.14));
        assert_eq!(ok.cpu_ai_core_pct_cap, Some(90));

        assert!(parse_arbiter_policy_json("[]").is_err());
        assert!(parse_arbiter_policy_json(r#"{"min_vram_free_ratio":0.95}"#).is_err());
        assert!(parse_arbiter_policy_json(r#"{"cpu_ai_core_pct_cap":101}"#).is_err());
    }

    #[test]
    fn test_nan_safe_baseline_fallback() {
        let mut arb = ResourceArbiter::default();
        let d = arb.step(&ArbiterTelemetryInput {
            external_vram_delta_mib: f64::NAN,
            ..Default::default()
        });
        assert!(d.fallback_used);
        assert_eq!(d.action, ArbiterActionKind::SafeBaselineFallback);
        assert_eq!(d.vram_target_delta_chunks, 0);
        assert_eq!(d.evicted_bytes_last_tick, 0);
    }
}
