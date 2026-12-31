// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Live `10 ms` brainstem endocrine tick wiring (`mem_psi_pct`, fail-closed `vram_util`,
//! measured arrival/step/TBW rates) and `IdlePowerFsmTelemetry` state tracker.

use daehan_contract::{EndocrineControlAction, GpuPowerState};
use daehan_core::{endocrine_controller_step, LyapunovDeficitQueues};
use daehan_cortex_gpu::PowerTransitionReport;

/// Computes live VRAM utilization `1.0 - free_mib / total_mib` clamped to `[0.0, 1.0]`,
/// failing closed to `1.0` on non-finite inputs or `total_mib <= 0.0`.
#[must_use]
pub fn compute_vram_util_fail_closed(free_mib: f64, total_mib: f64) -> f64 {
    if !free_mib.is_finite() || !total_mib.is_finite() || total_mib <= 0.0 {
        return 1.0;
    }
    let util = 1.0 - (free_mib / total_mib);
    if util.is_finite() {
        util.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Live per-tick telemetry snapshot supplied by `daehand` to the 10 ms brainstem endocrine loop.
#[derive(Debug, Clone, Copy)]
pub struct EndocrineLiveSample {
    pub cpu_psi_pct: f64,
    pub mem_psi_pct: f64,
    pub vram_free_mib: f64,
    pub vram_total_mib: f64,
    pub gpu_loaded: bool,
    pub mem_available_mib: f64,
    pub mem_total_mib: f64,
    pub dt_us: u64,
    pub delta_requests: u64,
    pub delta_hot_evals: u64,
    pub delta_cold_evals: u64,
    pub tbw_bytes_written_delta: u64,
    pub tbw_bytes_written_today: u64,
    pub tbw_daily_budget_bytes: u64,
}

/// Verified output of one `10 ms` brainstem endocrine tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndocrineTickOutcome {
    pub action: EndocrineControlAction,
    pub cpu_psi_pct: f64,
    pub mem_psi_pct: f64,
    pub vram_util: f64,
    pub xi_est: f64,
    pub v_weight: f64,
    pub clamped: bool,
}

/// Executes one live `10 ms` brainstem endocrine step + 4-Queue Lyapunov update using real
/// measured `mem_psi_pct`, fail-closed `vram_util`, and live queue arrival/step rates.
#[must_use]
pub fn step_live_endocrine_tick(
    queues: &mut LyapunovDeficitQueues,
    sample: &EndocrineLiveSample,
) -> EndocrineTickOutcome {
    let vram_util = if sample.gpu_loaded {
        compute_vram_util_fail_closed(sample.vram_free_mib, sample.vram_total_mib)
    } else {
        0.0
    };

    let mem_psi_arg = if sample.mem_psi_pct.is_finite() {
        sample.mem_psi_pct.clamp(0.0, 100.0)
    } else {
        f64::NAN
    };
    let cpu_psi_clamped = if sample.cpu_psi_pct.is_finite() {
        sample.cpu_psi_pct.clamp(0.0, 100.0)
    } else {
        100.0
    };

    let dt_sec = (sample.dt_us.max(1) as f64) / 1_000_000.0;
    let req_rate = (sample.delta_requests as f64) / dt_sec;
    let total_evals = sample.delta_hot_evals.saturating_add(sample.delta_cold_evals);
    let cold_ratio = if total_evals > 0 {
        (sample.delta_cold_evals as f64) / (total_evals as f64)
    } else {
        0.0
    };
    let xi_est = (0.5 + 0.25 * req_rate.min(4.0) + 0.50 * cold_ratio).clamp(0.2, 2.5);
    let v_weight = if sample.cpu_psi_pct.is_finite() {
        (16.0 * (1.0 - 0.5 * (cpu_psi_clamped / 100.0))).clamp(1.0, 16.0)
    } else {
        f64::NAN
    };

    let action = endocrine_controller_step(
        xi_est,
        queues.q_vram,
        queues.q_bus,
        queues.q_dram,
        queues.q_tbw,
        mem_psi_arg,
        vram_util,
        v_weight,
        false,
    );

    let cap_vram = (0.40 + 1.40 * (1.0 - vram_util)).clamp(0.10, 1.80);
    let cpu_headroom = if sample.cpu_psi_pct.is_finite() {
        1.0 - 0.5 * (cpu_psi_clamped / 100.0)
    } else {
        0.0
    };
    let cap_bus = (1.60 * cpu_headroom * (1.0 - 0.35 * cold_ratio)).clamp(0.20, 1.60);
    let mem_free_ratio = if sample.mem_total_mib.is_finite()
        && sample.mem_total_mib > 0.0
        && sample.mem_available_mib.is_finite()
    {
        (sample.mem_available_mib / sample.mem_total_mib).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let mem_headroom = if sample.mem_psi_pct.is_finite() {
        1.0 - (mem_psi_arg / 100.0)
    } else {
        0.0
    };
    let cap_dram = (1.80 * mem_free_ratio * mem_headroom).clamp(0.15, 1.80);
    let tbw_rem_ratio = if sample.tbw_daily_budget_bytes > 0 {
        1.0 - ((sample.tbw_bytes_written_today as f64) / (sample.tbw_daily_budget_bytes as f64))
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cap_tbw = (0.25 * tbw_rem_ratio).clamp(0.0, 0.25);
    let write_demand_gb = (sample.tbw_bytes_written_delta as f64) / (1024.0 * 1024.0 * 1024.0);
    queues.update_tick(&action, cap_vram, cap_bus, cap_dram, cap_tbw, write_demand_gb);

    let clamped = action == EndocrineControlAction::BRAINSTEM_CLAMP;
    EndocrineTickOutcome {
        action,
        cpu_psi_pct: cpu_psi_clamped,
        mem_psi_pct: if sample.mem_psi_pct.is_finite() {
            mem_psi_arg
        } else {
            100.0
        },
        vram_util,
        xi_est,
        v_weight: if v_weight.is_finite() { v_weight } else { 1.0 },
        clamped,
    }
}

/// Live daemon telemetry tracker for `evaluate_idle_power_fsm` and `wake_p0_if_needed`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdlePowerFsmTelemetry {
    pub current_state: GpuPowerState,
    pub idle_watts: f64,
    pub estimated_wake_ms: f64,
    pub p0_kick_armed: bool,
    pub transitions: u64,
    pub p0_kicks_fired: u64,
    pub d3cold_blocked_events: u64,
    pub fsm_errors: u64,
}

impl Default for IdlePowerFsmTelemetry {
    fn default() -> Self {
        Self {
            current_state: GpuPowerState::P0Active,
            idle_watts: 0.0,
            estimated_wake_ms: 0.0,
            p0_kick_armed: false,
            transitions: 0,
            p0_kicks_fired: 0,
            d3cold_blocked_events: 0,
            fsm_errors: 0,
        }
    }
}

impl IdlePowerFsmTelemetry {
    /// Consumes the result of `HeterogeneousInferenceEngine::evaluate_idle_power_fsm`,
    /// updating power-state telemetry and P0-kick readiness. Returns a transition/warning log line
    /// whenever state changes or an error occurs.
    pub fn record_transition(&mut self, res: Result<PowerTransitionReport, String>) -> Option<String> {
        match res {
            Ok(rep) => {
                self.current_state = rep.new_state;
                self.idle_watts = rep.idle_watts;
                self.estimated_wake_ms = rep.estimated_wake_ms;
                self.p0_kick_armed = rep.new_state != GpuPowerState::P0Active;
                if rep.d3cold_blocked_by_scanout {
                    self.d3cold_blocked_events = self.d3cold_blocked_events.saturating_add(1);
                }
                if rep.prev_state != rep.new_state {
                    self.transitions = self.transitions.saturating_add(1);
                    Some(format!(
                        "daehand power-fsm: {:?} -> {:?} (idle_w={:.1}W, wake_ms={:.2}, d3cold_blocked={})",
                        rep.prev_state,
                        rep.new_state,
                        rep.idle_watts,
                        rep.estimated_wake_ms,
                        rep.d3cold_blocked_by_scanout
                    ))
                } else {
                    None
                }
            }
            Err(err) => {
                self.fsm_errors = self.fsm_errors.saturating_add(1);
                Some(format!("daehand warn: evaluate_idle_power_fsm failed: {err}"))
            }
        }
    }

    /// Consumes the result of `HeterogeneousInferenceEngine::wake_p0_if_needed`,
    /// updating `P0Active` readiness and fired-kick count.
    pub fn record_wake_p0(&mut self, res: Result<bool, String>) -> Option<String> {
        match res {
            Ok(kicked) => {
                self.current_state = GpuPowerState::P0Active;
                self.p0_kick_armed = false;
                if kicked {
                    self.p0_kicks_fired = self.p0_kicks_fired.saturating_add(1);
                }
                None
            }
            Err(err) => {
                self.fsm_errors = self.fsm_errors.saturating_add(1);
                Some(format!("daehand warn: wake_p0_if_needed failed: {err}"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::psi::{compute_psi_delta_pct, PsiSample};

    #[test]
    fn test_x01_mem_psi_fault_inject_clamps_in_1_tick_even_when_cpu_psi_is_zero() {
        // Differential Red -> Green proof: CPU PSI stays 0.0% while Memory PSI spikes to 25.0%
        // (+2,500 us stall over a 10,000 us tick). Passing cpu_psi_pct (old bug) would NOT clamp,
        // whereas passing live mem_psi_pct MUST clamp to BRAINSTEM_CLAMP (3, 1, 0.85, 0) in 1 tick!
        let prev = (
            PsiSample {
                some_avg10: 0.0,
                some_total_us: 100_000,
                full_avg10: 0.0,
                full_total_us: 0,
            },
            PsiSample {
                some_avg10: 0.5,
                some_total_us: 50_000,
                full_avg10: 0.0,
                full_total_us: 0,
            },
        );
        let cur = (
            PsiSample {
                some_avg10: 0.0,
                some_total_us: 100_000, // 0 us CPU stall -> 0.0% cpu_psi_pct
                full_avg10: 0.0,
                full_total_us: 0,
            },
            PsiSample {
                some_avg10: 25.0,
                some_total_us: 52_500, // +2,500 us MEM stall in 10,000 us -> 25.0% mem_psi_pct
                full_avg10: 0.0,
                full_total_us: 0,
            },
        );
        let (cpu_pct, mem_pct) = compute_psi_delta_pct(Some(prev), Some(cur), 10_000);
        assert_eq!(cpu_pct, 0.0);
        assert!((mem_pct - 25.0).abs() < 1e-9);

        // Healthy baseline (mem_psi=2.0%, vram_util=0.50) must NOT clamp.
        let mut q_healthy = LyapunovDeficitQueues::default();
        let healthy = step_live_endocrine_tick(
            &mut q_healthy,
            &EndocrineLiveSample {
                cpu_psi_pct: 0.0,
                mem_psi_pct: 2.0,
                vram_free_mib: 6144.0,
                vram_total_mib: 12288.0,
                gpu_loaded: true,
                mem_available_mib: 16384.0,
                mem_total_mib: 32768.0,
                dt_us: 10_000,
                delta_requests: 1,
                delta_hot_evals: 20,
                delta_cold_evals: 2,
                tbw_bytes_written_delta: 0,
                tbw_bytes_written_today: 0,
                tbw_daily_budget_bytes: 10_000_000_000,
            },
        );
        assert!(!healthy.clamped);
        assert_ne!(healthy.action, EndocrineControlAction::BRAINSTEM_CLAMP);

        // Fault-injected mem_psi = 25.0% with cpu_psi = 0.0% MUST clamp in 1 tick!
        let mut q_fault = LyapunovDeficitQueues::default();
        let out = step_live_endocrine_tick(
            &mut q_fault,
            &EndocrineLiveSample {
                cpu_psi_pct: cpu_pct,
                mem_psi_pct: mem_pct,
                vram_free_mib: 6144.0,
                vram_total_mib: 12288.0,
                gpu_loaded: true,
                mem_available_mib: 16384.0,
                mem_total_mib: 32768.0,
                dt_us: 10_000,
                delta_requests: 0,
                delta_hot_evals: 0,
                delta_cold_evals: 0,
                tbw_bytes_written_delta: 0,
                tbw_bytes_written_today: 0,
                tbw_daily_budget_bytes: 10_000_000_000,
            },
        );
        assert!(out.clamped);
        assert_eq!(out.action, EndocrineControlAction::BRAINSTEM_CLAMP);
        assert_eq!(
            (
                out.action.k_active,
                out.action.b_ssd,
                out.action.tau_ret,
                out.action.sleep_flush_ok
            ),
            (3, 1, 0.85, 0)
        );
        assert_eq!(compute_psi_delta_pct(None, None, 10_000), (0.0, 0.0));
    }

    #[test]
    fn test_x01_vram_util_fault_inject_and_non_finite_fail_closed_in_1_tick() {
        // 1. Live vram_util >= 0.98 (e.g. 200 MiB free out of 12,288 MiB -> 0.9837) clamps in 1 tick!
        let util_hi = compute_vram_util_fail_closed(200.0, 12288.0);
        assert!((0.98..=1.0).contains(&util_hi));

        // 2. Non-finite or zero-total VRAM MUST fail closed to 1.0!
        assert_eq!(compute_vram_util_fail_closed(f64::NAN, 12288.0), 1.0);
        assert_eq!(compute_vram_util_fail_closed(4096.0, f64::NAN), 1.0);
        assert_eq!(compute_vram_util_fail_closed(f64::INFINITY, 12288.0), 1.0);
        assert_eq!(compute_vram_util_fail_closed(f64::NEG_INFINITY, 12288.0), 1.0);
        assert_eq!(compute_vram_util_fail_closed(0.0, 0.0), 1.0);
        assert_eq!(compute_vram_util_fail_closed(1024.0, -512.0), 1.0);

        let fault_cases: &[(f64, f64, f64, f64)] = &[
            (0.0, 0.0, 200.0, 12288.0),            // vram_util >= 0.98
            (0.0, 0.0, f64::NAN, 12288.0),         // NaN free_mib
            (0.0, 0.0, 4096.0, 0.0),               // zero total_mib
            (0.0, f64::NAN, 8192.0, 12288.0),      // NaN mem_psi
            (f64::NAN, 0.0, 8192.0, 12288.0),      // NaN cpu_psi
            (0.0, f64::INFINITY, 8192.0, 12288.0), // Inf mem_psi
        ];
        for &(cpu_psi, mem_psi, vram_free, vram_total) in fault_cases {
            let mut q = LyapunovDeficitQueues::default();
            let out = step_live_endocrine_tick(
                &mut q,
                &EndocrineLiveSample {
                    cpu_psi_pct: cpu_psi,
                    mem_psi_pct: mem_psi,
                    vram_free_mib: vram_free,
                    vram_total_mib: vram_total,
                    gpu_loaded: true,
                    mem_available_mib: 16384.0,
                    mem_total_mib: 32768.0,
                    dt_us: 10_000,
                    delta_requests: 0,
                    delta_hot_evals: 0,
                    delta_cold_evals: 0,
                    tbw_bytes_written_delta: 0,
                    tbw_bytes_written_today: 0,
                    tbw_daily_budget_bytes: 10_000_000_000,
                },
            );
            assert!(
                out.clamped,
                "expected 1-tick hard clamp for cpu={cpu_psi}, mem={mem_psi}, vram={vram_free}/{vram_total}"
            );
            assert_eq!(out.action, EndocrineControlAction::BRAINSTEM_CLAMP);
        }
    }

    #[test]
    fn test_x01_idle_power_fsm_telemetry_tracks_transitions_scanout_and_p0_kick() {
        let mut fsm = IdlePowerFsmTelemetry::default();
        assert_eq!(fsm.current_state, GpuPowerState::P0Active);
        assert!(!fsm.p0_kick_armed);
        assert_eq!(fsm.transitions, 0);

        // Transition P0 -> P8LightSleep with scanout active blocking D3cold.
        let log1 = fsm.record_transition(Ok(PowerTransitionReport {
            prev_state: GpuPowerState::P0Active,
            new_state: GpuPowerState::P8LightSleep,
            idle_watts: 12.0,
            estimated_wake_ms: 8.5,
            resident_vram_bytes: 4_000_000_000,
            d3cold_blocked_by_scanout: true,
        }));
        assert!(log1.is_some());
        assert_eq!(fsm.current_state, GpuPowerState::P8LightSleep);
        assert!(fsm.p0_kick_armed);
        assert_eq!(fsm.transitions, 1);
        assert_eq!(fsm.d3cold_blocked_events, 1);

        // Steady-state P8LightSleep -> P8LightSleep does not emit duplicate transition log.
        let log_same = fsm.record_transition(Ok(PowerTransitionReport {
            prev_state: GpuPowerState::P8LightSleep,
            new_state: GpuPowerState::P8LightSleep,
            idle_watts: 12.0,
            estimated_wake_ms: 8.5,
            resident_vram_bytes: 4_000_000_000,
            d3cold_blocked_by_scanout: false,
        }));
        assert!(log_same.is_none());
        assert_eq!(fsm.transitions, 1);

        // Wake back to P0Active clears p0_kick_armed and increments p0_kicks_fired.
        assert!(fsm.record_wake_p0(Ok(true)).is_none());
        assert_eq!(fsm.current_state, GpuPowerState::P0Active);
        assert!(!fsm.p0_kick_armed);
        assert_eq!(fsm.p0_kicks_fired, 1);

        // Error path increments fsm_errors without swallowing.
        let err_log = fsm.record_transition(Err("mock power query fault".to_owned()));
        assert!(err_log.is_some());
        assert_eq!(fsm.fsm_errors, 1);
    }
}
