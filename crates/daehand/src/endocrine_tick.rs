// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Live `10 ms` brainstem endocrine tick wiring (`mem_psi_pct`, fail-closed `vram_util`,
//! measured arrival/step/TBW rates) and `IdlePowerFsmTelemetry` state tracker.

use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use daehan_contract::{
    ArbiterShmFrame, EndocrineControlAction, GpuPowerState, ARBITER_SHM_FRAME_SIZE,
};
use daehan_core::{
    endocrine_controller_step, parse_arbiter_policy_json, ArbiterDecision, ArbiterPolicyOverride,
    ArbiterTelemetryInput, LyapunovDeficitQueues, ResourceArbiter,
};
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

/// Maximum accepted byte size for an optional Tier-3 `arbiter_policy.json` file (`64 KiB`).
pub const MAX_ARBITER_POLICY_FILE_BYTES: u64 = 64 * 1024;

/// Active inference turn & RT robotics lease guard feeding [`ResourceArbiter`] Tier-1 protection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ArbiterLeaseGuard {
    pub lease_token: u64,
    pub active_turn: bool,
    pub expires_mono_ms: u64,
    pub ttl_ms: u32,
    pub user_pinned: bool,
    pub rt_robot_active: bool,
}

impl ArbiterLeaseGuard {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lease_token: 0,
            active_turn: false,
            expires_mono_ms: 0,
            ttl_ms: 0,
            user_pinned: false,
            rt_robot_active: false,
        }
    }

    /// Construct a guard with an active turn-scoped `LEASE_PINNED` token expiring at `now_mono_ms + ttl_ms`.
    #[must_use]
    pub const fn for_turn(token: u64, now_mono_ms: u64, ttl_ms: u32) -> Self {
        Self {
            lease_token: token,
            active_turn: true,
            expires_mono_ms: now_mono_ms.saturating_add(ttl_ms as u64),
            ttl_ms,
            user_pinned: false,
            rt_robot_active: false,
        }
    }

    #[must_use]
    pub const fn is_expired(&self, now_mono_ms: u64) -> bool {
        !self.active_turn || now_mono_ms >= self.expires_mono_ms
    }

    #[must_use]
    pub const fn has_active_turn(&self, now_mono_ms: u64) -> bool {
        !self.is_expired(now_mono_ms)
    }

    #[must_use]
    pub const fn is_lease_pinned(&self, now_mono_ms: u64) -> bool {
        self.has_active_turn(now_mono_ms) || self.user_pinned
    }

    #[must_use]
    pub fn remaining_ttl_ms(&self, now_mono_ms: u64) -> u32 {
        if !self.has_active_turn(now_mono_ms) {
            return 0;
        }
        self.expires_mono_ms
            .saturating_sub(now_mono_ms)
            .min(u64::from(u32::MAX)) as u32
    }
}

/// Safe `std::fs::OpenOptions` atomic seq-locked 64-byte `DHARB001` SHM publisher (`0` `unsafe`).
#[derive(Debug)]
pub struct ArbiterShmWriter {
    path: PathBuf,
    file: File,
    last_even_seq: u64,
}

impl ArbiterShmWriter {
    /// Open or create a 64-byte `DHARB001` SHM file at `explicit_path`, or at
    /// `$XDG_RUNTIME_DIR/daehan/arbiter.shm` when `None`.
    pub fn open(explicit_path: Option<&Path>) -> Result<Self, String> {
        let path_buf = match explicit_path {
            Some(p) => p.to_path_buf(),
            None => match std::env::var("XDG_RUNTIME_DIR") {
                Ok(dir) if !dir.is_empty() => PathBuf::from(dir).join("daehan").join("arbiter.shm"),
                _ => PathBuf::from(".tmp").join("daehan").join("arbiter.shm"),
            },
        };
        if let Some(parent) = path_buf.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create arbiter shm dir {}: {e}", parent.display()))?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path_buf)
            .map_err(|e| format!("open arbiter shm {}: {e}", path_buf.display()))?;
        file.set_len(ARBITER_SHM_FRAME_SIZE as u64)
            .map_err(|e| format!("size arbiter shm {}: {e}", path_buf.display()))?;
        Ok(Self {
            path: path_buf,
            file,
            last_even_seq: 0,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Publish `frame` using a safe 2-step seq-lock protocol:
    /// 1) Write odd `seq_write` at offset `16..24` and flush (marks writer active).
    /// 2) Write complete 64-byte payload with even `seq_write` and fresh CRC32C, then flush.
    pub fn write_frame(&mut self, frame: &ArbiterShmFrame) -> Result<ArbiterShmFrame, String> {
        let next_even = self.last_even_seq.wrapping_add(2);
        let odd_seq = next_even.wrapping_sub(1);

        // Step 1: mark write-in-progress with odd seq_write at byte offset 16..24.
        self.file
            .seek(SeekFrom::Start(16))
            .map_err(|e| format!("seek odd seq_write: {e}"))?;
        self.file
            .write_all(&odd_seq.to_le_bytes())
            .map_err(|e| format!("write odd seq_write: {e}"))?;
        self.file
            .flush()
            .map_err(|e| format!("flush odd seq_write: {e}"))?;

        // Step 2: commit full 64-byte frame with even seq_write and fresh Castagnoli CRC32C.
        let committed = ArbiterShmFrame::new_with_crc(
            frame.flags,
            next_even,
            frame.causal_scores_q8,
            frame.vram_target_delta_chunks,
            frame.cpu_ai_core_pct,
            frame.power_state,
            frame.lease_ttl_ms,
            frame.evicted_bytes_last_tick,
        );
        let bytes = committed.to_le_bytes();
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("seek frame start: {e}"))?;
        self.file
            .write_all(&bytes)
            .map_err(|e| format!("write 64B arbiter frame: {e}"))?;
        self.file
            .flush()
            .map_err(|e| format!("flush 64B arbiter frame: {e}"))?;
        self.last_even_seq = next_even;
        Ok(committed)
    }
}

/// Read an optional Tier-3 `arbiter_policy.json` file and parse it via `daehan-core`.
pub fn load_arbiter_policy_file(path: &Path) -> Result<ArbiterPolicyOverride, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("stat arbiter policy {}: {e}", path.display()))?;
    if meta.len() > MAX_ARBITER_POLICY_FILE_BYTES {
        return Err(format!(
            "arbiter policy file {} exceeds {} byte ceiling",
            path.display(),
            MAX_ARBITER_POLICY_FILE_BYTES
        ));
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("read arbiter policy {}: {e}", path.display()))?;
    parse_arbiter_policy_json(&raw)
}

/// Context fields accompanying an endocrine tick when stepping [`ResourceArbiter`].
#[derive(Debug, Clone, Copy)]
pub struct ArbiterTickContext {
    pub now_mono_ms: u64,
    pub seat0_human_active: bool,
    pub external_vram_delta_mib: f64,
    pub thermal_pressure: f64,
    pub current_resident_chunks: usize,
    pub current_evicted_chunks: usize,
    pub power_state: GpuPowerState,
}

/// Wire [`EndocrineLiveSample`] + [`EndocrineTickOutcome`] + [`ArbiterLeaseGuard`] into
/// [`ResourceArbiter`], optionally publishing to [`ArbiterShmWriter`] and applying a Tier-3 override.
pub fn step_arbiter_tick(
    arbiter: &mut ResourceArbiter,
    sample: &EndocrineLiveSample,
    outcome: &EndocrineTickOutcome,
    lease: &ArbiterLeaseGuard,
    ctx: &ArbiterTickContext,
    policy_override: Option<ArbiterPolicyOverride>,
    shm_writer: Option<&mut ArbiterShmWriter>,
) -> (ArbiterDecision, ArbiterShmFrame) {
    if let Some(ov) = policy_override {
        arbiter.set_policy_override(Some(ov));
    }
    let total_evals = sample.delta_hot_evals.saturating_add(sample.delta_cold_evals);
    let cold_miss_rate = if total_evals > 0 {
        (sample.delta_cold_evals as f64) / (total_evals as f64)
    } else {
        0.0
    };
    let tbw_pressure = if sample.tbw_daily_budget_bytes > 0 {
        ((sample.tbw_bytes_written_today as f64) / (sample.tbw_daily_budget_bytes as f64))
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dt_ms = (sample.dt_us / 1_000).max(1);
    let effective_thermal = if outcome.clamped && ctx.thermal_pressure.is_finite() {
        ctx.thermal_pressure.max(0.75)
    } else {
        ctx.thermal_pressure
    };

    let input = ArbiterTelemetryInput {
        dt_ms,
        vram_free_mib: sample.vram_free_mib,
        vram_total_mib: sample.vram_total_mib,
        external_vram_delta_mib: ctx.external_vram_delta_mib,
        cold_miss_rate,
        thermal_pressure: effective_thermal,
        tbw_pressure,
        active_inference_turn: lease.has_active_turn(ctx.now_mono_ms),
        user_pinned: lease.is_lease_pinned(ctx.now_mono_ms) && lease.user_pinned,
        rt_robot_active: lease.rt_robot_active,
        seat0_human_active: ctx.seat0_human_active,
        lease_ttl_ms: lease.remaining_ttl_ms(ctx.now_mono_ms),
        current_evicted_chunks: ctx.current_evicted_chunks,
        current_resident_chunks: ctx.current_resident_chunks,
        power_state: ctx.power_state.as_code() as u8,
    };
    let (decision, mut frame) = arbiter.step_into_shm_frame(&input);
    if let Some(writer) = shm_writer {
        if let Ok(committed) = writer.write_frame(&frame) {
            frame = committed;
        }
    }
    (decision, frame)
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
