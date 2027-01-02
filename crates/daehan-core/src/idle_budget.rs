#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Coupled User Idle / Reserve Dial (`VRAM <-> RAM <-> NVMe SSD <-> CPU/tok/s`)
//! pure domain planner and JSON codec (`0` `unsafe`, `0` OS I/O).

use crate::json_mini::parse_json;

pub const MIN_USER_RESERVE_PCT: f64 = 12.0;
pub const MAX_USER_RESERVE_PCT: f64 = 80.0;
pub const DEFAULT_USER_RESERVE_PCT: f64 = 12.0;
pub const MIN_IDLE_TIMEOUT_SECS: u64 = 5;
pub const MAX_IDLE_TIMEOUT_SECS: u64 = 86_400;
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 180;
const VQ_CHUNK_MIB: f64 = 64.0;

/// User-configured coupled resource reserve dial and idle timeout budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UserIdleBudget {
    pub reserve_pct: f64,
    pub idle_timeout_secs: u64,
}

impl Default for UserIdleBudget {
    fn default() -> Self {
        Self {
            reserve_pct: DEFAULT_USER_RESERVE_PCT,
            idle_timeout_secs: DEFAULT_IDLE_TIMEOUT_SECS,
        }
    }
}

impl UserIdleBudget {
    /// Fail-closed constructor clamping `reserve_pct` to `[12.0, 80.0]` (non-finite -> `12.0`)
    /// and `idle_timeout_secs` to `[5, 86_400]`.
    #[must_use]
    pub fn clamped(reserve_pct: f64, idle_timeout_secs: u64) -> Self {
        let safe_reserve = if reserve_pct.is_finite() {
            reserve_pct.clamp(MIN_USER_RESERVE_PCT, MAX_USER_RESERVE_PCT)
        } else {
            DEFAULT_USER_RESERVE_PCT
        };
        Self {
            reserve_pct: safe_reserve,
            idle_timeout_secs: idle_timeout_secs.clamp(MIN_IDLE_TIMEOUT_SECS, MAX_IDLE_TIMEOUT_SECS),
        }
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        Self::clamped(self.reserve_pct, self.idle_timeout_secs)
    }
}

/// Live hardware/cache telemetry fed into [`compute_coupled_idle_tier_plan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledTierInput {
    pub vram_total_mib: f64,
    pub current_vram_free_mib: f64,
    pub current_vq_chunks: usize,
    pub max_vq_chunks: usize,
    pub max_ple_mib: f64,
    pub is_idle_expired: bool,
}

/// Coupled cross-tier allocation plan across GPU VRAM, host RAM, NVMe Tier-3, and CPU cores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledTierPlan {
    pub effective_reserve_pct: f64,
    pub idle_timeout_secs: u64,
    pub is_idle_expired: bool,
    pub target_vram_free_mib: f64,
    pub target_vq_chunks: usize,
    pub target_ram_slab_reclaim: bool,
    pub target_ple_budget_mib: f64,
    pub ssd_tier3_prefetch_active: bool,
    pub ssd_lookahead_layers: usize,
    pub cpu_ai_core_pct: u8,
    pub estimated_speed_ratio: f32,
}

/// Compute a deterministic, monotonic coupled VRAM/RAM/SSD/CPU tier plan from a user dial.
#[must_use]
pub fn compute_coupled_idle_tier_plan(
    budget: UserIdleBudget,
    input: CoupledTierInput,
) -> CoupledTierPlan {
    let budget = budget.sanitized();
    let effective_reserve_pct = if input.is_idle_expired {
        budget.reserve_pct.max(MAX_USER_RESERVE_PCT)
    } else {
        budget.reserve_pct
    };
    let vram_total = if input.vram_total_mib.is_finite() { input.vram_total_mib.max(0.0) } else { 0.0 };
    let target_vram_free_mib = (vram_total * (effective_reserve_pct / 100.0)).max(0.0);

    let target_vq_chunks = if input.is_idle_expired {
        0
    } else {
        let cur_free = if input.current_vram_free_mib.is_finite() {
            input.current_vram_free_mib.max(0.0)
        } else {
            0.0
        };
        let recoverable_vram_mib = cur_free + (input.current_vq_chunks as f64) * VQ_CHUNK_MIB;
        let avail_for_chunks_mib = (recoverable_vram_mib - target_vram_free_mib).max(0.0);
        ((avail_for_chunks_mib / VQ_CHUNK_MIB).floor() as usize).min(input.max_vq_chunks)
    };

    let max_ple = if input.max_ple_mib.is_finite() { input.max_ple_mib.max(0.0) } else { 0.0 };
    let (
        target_ram_slab_reclaim,
        target_ple_budget_mib,
        ssd_tier3_prefetch_active,
        ssd_lookahead_layers,
        cpu_ai_core_pct,
    ) = if input.is_idle_expired {
        (true, 0.0, true, 3, 15)
    } else if effective_reserve_pct < 50.0 {
        let s = ((effective_reserve_pct - 12.0) / (49.0 - 12.0)).clamp(0.0, 1.0);
        let cpu_pct = (90.0 - 35.0 * s).round().clamp(55.0, 90.0) as u8;
        (false, max_ple, false, 0, cpu_pct)
    } else {
        let t = ((effective_reserve_pct - 50.0) / 30.0).clamp(0.0, 1.0);
        let ple_mib = (max_ple * (1.0 - 0.75 * t)).max(0.0);
        let lookahead = if effective_reserve_pct >= 65.0 { 4 } else { 3 };
        let cpu_pct = (55.0 - 30.0 * t).round().clamp(20.0, 55.0) as u8;
        (true, ple_mib, true, lookahead, cpu_pct)
    };

    let gpu_frac = if input.max_vq_chunks > 0 {
        (target_vq_chunks as f64 / input.max_vq_chunks as f64).clamp(0.0, 1.0)
    } else {
        (1.0 - (effective_reserve_pct - 12.0) / 88.0).clamp(0.0, 1.0)
    };
    let ram_factor = if target_ram_slab_reclaim {
        0.85 - 0.25 * ((effective_reserve_pct - 50.0).max(0.0) / 30.0).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let estimated_speed_ratio = if input.is_idle_expired {
        0.0
    } else {
        ((0.35 + 0.65 * gpu_frac) * ram_factor).clamp(0.15, 1.0) as f32
    };

    CoupledTierPlan {
        effective_reserve_pct,
        idle_timeout_secs: budget.idle_timeout_secs,
        is_idle_expired: input.is_idle_expired,
        target_vram_free_mib,
        target_vq_chunks,
        target_ram_slab_reclaim,
        target_ple_budget_mib,
        ssd_tier3_prefetch_active,
        ssd_lookahead_layers,
        cpu_ai_core_pct,
        estimated_speed_ratio,
    }
}

/// Parse a [`UserIdleBudget`] JSON object with fail-closed range clamping.
pub fn parse_user_idle_budget_json(raw: &str) -> Result<UserIdleBudget, String> {
    let val = parse_json(raw).map_err(|e| format!("invalid idle budget JSON: {e}"))?;
    let Some(obj) = val.as_object() else {
        return Err("idle budget JSON must be an object".to_owned());
    };
    let reserve_pct = match obj.get("reserve_pct") {
        None => DEFAULT_USER_RESERVE_PCT,
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite())
            .ok_or_else(|| "field 'reserve_pct' must be a finite number".to_owned())?,
    };
    let idle_timeout_secs = match obj.get("idle_timeout_secs") {
        None => DEFAULT_IDLE_TIMEOUT_SECS,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| "field 'idle_timeout_secs' must be an unsigned integer".to_owned())?,
    };
    Ok(UserIdleBudget::clamped(reserve_pct, idle_timeout_secs))
}

/// Format a [`UserIdleBudget`] as compact canonical JSON.
#[must_use]
pub fn format_user_idle_budget_json(b: UserIdleBudget) -> String {
    let b = b.sanitized();
    format!("{{\"reserve_pct\":{:.2},\"idle_timeout_secs\":{}}}", b.reserve_pct, b.idle_timeout_secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input(is_idle_expired: bool) -> CoupledTierInput {
        CoupledTierInput {
            vram_total_mib: 12_288.0,
            current_vram_free_mib: 2_048.0,
            current_vq_chunks: 100,
            max_vq_chunks: 100,
            max_ple_mib: 2_048.0,
            is_idle_expired,
        }
    }

    #[test]
    fn test_monotonic_coupled_dial_transitions_across_tiers_and_idle_expiry() {
        let mut plans: Vec<CoupledTierPlan> = [12.0, 20.0, 35.0, 50.0, 65.0, 80.0]
            .into_iter()
            .map(|pct| compute_coupled_idle_tier_plan(UserIdleBudget::clamped(pct, 180), sample_input(false)))
            .collect();
        plans.push(compute_coupled_idle_tier_plan(UserIdleBudget::clamped(12.0, 180), sample_input(true)));

        for pair in plans.windows(2) {
            let (prev, next) = (pair[0], pair[1]);
            assert!(next.effective_reserve_pct >= prev.effective_reserve_pct);
            assert!(next.target_vram_free_mib >= prev.target_vram_free_mib);
            assert!(next.target_vq_chunks <= prev.target_vq_chunks);
            assert!(next.target_ple_budget_mib <= prev.target_ple_budget_mib);
            assert!(next.cpu_ai_core_pct <= prev.cpu_ai_core_pct);
            assert!(next.estimated_speed_ratio <= prev.estimated_speed_ratio);
        }
        assert!(!plans[0].target_ram_slab_reclaim && !plans[2].ssd_tier3_prefetch_active);
        assert!(plans[3].target_ram_slab_reclaim && plans[3].ssd_tier3_prefetch_active);
        assert_eq!((plans[2].ssd_lookahead_layers, plans[3].ssd_lookahead_layers, plans[4].ssd_lookahead_layers), (0, 3, 4));
        assert!(plans[5].target_ple_budget_mib < plans[3].target_ple_budget_mib);
        let exp = plans[6];
        assert!(exp.is_idle_expired && exp.ssd_tier3_prefetch_active);
        assert_eq!((exp.target_vq_chunks, exp.ssd_lookahead_layers, exp.cpu_ai_core_pct), (0, 3, 15));
        assert_eq!((exp.target_ple_budget_mib, exp.estimated_speed_ratio), (0.0, 0.0));
    }

    #[test]
    fn test_nan_inf_fail_closed_clamping() {
        for &(r, t, er, et) in &[
            (f64::NAN, 0, DEFAULT_USER_RESERVE_PCT, MIN_IDLE_TIMEOUT_SECS),
            (f64::INFINITY, 999_999, DEFAULT_USER_RESERVE_PCT, MAX_IDLE_TIMEOUT_SECS),
            (f64::NEG_INFINITY, 30, DEFAULT_USER_RESERVE_PCT, 30),
            (-5.0, 2, MIN_USER_RESERVE_PCT, MIN_IDLE_TIMEOUT_SECS),
            (120.0, 100_000, MAX_USER_RESERVE_PCT, MAX_IDLE_TIMEOUT_SECS),
        ] {
            let b = UserIdleBudget::clamped(r, t);
            assert_eq!((b.reserve_pct, b.idle_timeout_secs), (er, et));
        }
        let plan = compute_coupled_idle_tier_plan(
            UserIdleBudget::clamped(f64::NAN, 0),
            CoupledTierInput {
                vram_total_mib: f64::NAN,
                current_vram_free_mib: f64::INFINITY,
                current_vq_chunks: 10,
                max_vq_chunks: 10,
                max_ple_mib: f64::NEG_INFINITY,
                is_idle_expired: false,
            },
        );
        assert!(plan.target_vram_free_mib.is_finite() && plan.target_ple_budget_mib.is_finite() && plan.estimated_speed_ratio.is_finite());
    }

    #[test]
    fn test_user_idle_budget_json_roundtrip() {
        let orig = UserIdleBudget::clamped(47.5, 90);
        let parsed = parse_user_idle_budget_json(&format_user_idle_budget_json(orig)).expect("round-trip");
        assert!((parsed.reserve_pct - 47.5).abs() < 1e-6 && parsed.idle_timeout_secs == 90);
        let clamped = parse_user_idle_budget_json(r#"{"reserve_pct":95.0,"idle_timeout_secs":1}"#).expect("clamped");
        assert_eq!((clamped.reserve_pct, clamped.idle_timeout_secs), (MAX_USER_RESERVE_PCT, MIN_IDLE_TIMEOUT_SECS));
        assert!(parse_user_idle_budget_json("not-json").is_err());
        assert!(parse_user_idle_budget_json(r#"{"reserve_pct":"bad"}"#).is_err());
    }
}
