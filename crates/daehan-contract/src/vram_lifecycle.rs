// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 3-State Elastic VRAM Lifecycle (`HotBurst` / `WarmStandby` / `ColdReclaimed`),
//! `borrow_vram` guard tokens, and deterministic `100 ms` NVML/`MemAvailable` watchdog
//! guardrail evaluator (`M01` / `M04` / Layer VIII; `#![forbid(unsafe_code)]`, `0` OS/FS/net).

/// Default `100 ms` polling cadence for the NVML + `/proc/meminfo` VRAM/RAM watchdog.
pub const WATCHDOG_INTERVAL_MS: u64 = 100;

/// Canonical `64 MiB` elastic expert sub-arena chunk size in MiB.
pub const WATCHDOG_CHUNK_MIB: f64 = 64.0;

/// Severe-pressure VRAM ratio below `floor_vram_mib` that escalates `WarmStandby` -> `ColdReclaimed`.
pub const WATCHDOG_CRITICAL_FLOOR_RATIO: f64 = 0.25;

/// 3-State Elastic GPU VRAM Lifecycle (`M04` / Layer VIII).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VramLifecycleState {
    /// Active inference with dense trunk + elastic hot-expert chunks resident in VRAM.
    #[default]
    HotBurst = 0,
    /// Dense trunk + pinned root / active session state retained (`0 ms` weight-reload wake)
    /// while all elastic hot-expert chunks are immediately freed to the host desktop/apps.
    WarmStandby = 1,
    /// All GPU weights, expert chunks, and session buffers released (`0 B` model VRAM);
    /// requires full model reload before resuming GPU execution.
    ColdReclaimed = 2,
}

impl VramLifecycleState {
    /// Canonical lowercase identifier for telemetry and logs.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HotBurst => "hot_burst",
            Self::WarmStandby => "warm_standby",
            Self::ColdReclaimed => "cold_reclaimed",
        }
    }
}

/// Capability token proving ownership of an active `borrow_vram` lease (`M04` / `M28`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BorrowGuardToken {
    pub id: u64,
    pub chunks_lent: usize,
    pub bytes_lent: u64,
}

/// Point-in-time GPU VRAM + host `MemAvailable` watchdog telemetry sample (`100 ms` tick).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WatchdogSample {
    pub gpu_free_mib: f64,
    pub gpu_total_mib: f64,
    pub host_mem_avail_mib: f64,
    pub host_mem_total_mib: f64,
    pub source_nvml: bool,
}

impl WatchdogSample {
    /// Returns `true` iff all sample fields are finite, positive totals, and non-negative
    /// in-bounds free capacities (`0.0 <= free <= total`, `total > 0.0`).
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.gpu_free_mib.is_finite()
            && self.gpu_total_mib.is_finite()
            && self.host_mem_avail_mib.is_finite()
            && self.host_mem_total_mib.is_finite()
            && self.gpu_total_mib > 0.0
            && self.host_mem_total_mib > 0.0
            && self.gpu_free_mib >= 0.0
            && self.host_mem_avail_mib >= 0.0
            && self.gpu_free_mib <= self.gpu_total_mib
            && self.host_mem_avail_mib <= self.host_mem_total_mib
    }
}

/// Deterministic remediation action emitted by [`evaluate_watchdog_guardrails`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WatchdogAction {
    /// Both GPU VRAM and host RAM are above configured safety floors.
    Hold,
    /// Immediately evict `count` coldest `64 MiB` elastic expert chunks in 1 tick.
    ShedChunks { count: usize, clamp_draft_b1: bool },
    /// Shed remaining chunks and park in `WarmStandby` (trunk preserved, `0 ms` weight wake).
    EnterWarmStandby,
    /// Critical pressure or invalid telemetry with `0` elastic chunks left: release trunk VRAM.
    EnterColdReclaimed,
}

/// Pure, deterministic, fail-closed `100 ms` NVML + `MemAvailable` guardrail evaluator.
///
/// Fails closed (never returns [`WatchdogAction::Hold`]) on `NaN`, `±Inf`, non-positive totals
/// or floors (`<= 0.0`), negative/out-of-range free values, or `0.0` free memory.
#[must_use]
pub fn evaluate_watchdog_guardrails(
    sample: WatchdogSample,
    floor_vram_mib: f64,
    floor_ram_mib: f64,
    current_chunks: usize,
    current_state: VramLifecycleState,
) -> WatchdogAction {
    let floors_valid = floor_vram_mib.is_finite()
        && floor_ram_mib.is_finite()
        && floor_vram_mib > 0.0
        && floor_ram_mib > 0.0;

    if !floors_valid || !sample.is_valid() {
        return fail_closed_action(current_chunks, current_state);
    }

    // Explicit `0.0` free VRAM or host RAM triggers immediate fail-closed protection.
    if sample.gpu_free_mib <= 0.0 || sample.host_mem_avail_mib <= 0.0 {
        return fail_closed_action(current_chunks, current_state);
    }

    let vram_deficit_mib = (floor_vram_mib - sample.gpu_free_mib).max(0.0);
    let ram_deficit_mib = (floor_ram_mib - sample.host_mem_avail_mib).max(0.0);

    if vram_deficit_mib <= 0.0 && ram_deficit_mib <= 0.0 {
        return WatchdogAction::Hold;
    }

    if vram_deficit_mib > 0.0 {
        if current_chunks > 0 {
            let needed = ceil_chunks(vram_deficit_mib);
            let shed = needed.min(current_chunks).max(1);
            let clamp_draft_b1 = vram_deficit_mib >= 128.0
                || shed >= current_chunks
                || ram_deficit_mib > 0.0
                || sample.gpu_free_mib < floor_vram_mib * 0.75;
            return WatchdogAction::ShedChunks {
                count: shed,
                clamp_draft_b1,
            };
        }
        if sample.gpu_free_mib < floor_vram_mib * WATCHDOG_CRITICAL_FLOOR_RATIO
            || current_state == VramLifecycleState::WarmStandby
            || current_state == VramLifecycleState::ColdReclaimed
        {
            return WatchdogAction::EnterColdReclaimed;
        }
        return WatchdogAction::EnterWarmStandby;
    }

    // Host `MemAvailable` pressure (`ram_deficit_mib > 0.0`) with healthy GPU VRAM.
    if current_chunks > 0 {
        let needed = ceil_chunks(ram_deficit_mib);
        let shed = needed.min(current_chunks).max(1);
        return WatchdogAction::ShedChunks {
            count: shed,
            clamp_draft_b1: true,
        };
    }
    match current_state {
        VramLifecycleState::HotBurst => WatchdogAction::EnterWarmStandby,
        VramLifecycleState::WarmStandby | VramLifecycleState::ColdReclaimed => {
            WatchdogAction::EnterColdReclaimed
        }
    }
}

#[inline]
fn fail_closed_action(
    current_chunks: usize,
    current_state: VramLifecycleState,
) -> WatchdogAction {
    if current_chunks > 0 {
        WatchdogAction::ShedChunks {
            count: current_chunks,
            clamp_draft_b1: true,
        }
    } else if current_state == VramLifecycleState::HotBurst {
        WatchdogAction::EnterWarmStandby
    } else {
        WatchdogAction::EnterColdReclaimed
    }
}

#[inline]
fn ceil_chunks(deficit_mib: f64) -> usize {
    let raw = (deficit_mib / WATCHDOG_CHUNK_MIB).ceil();
    if !raw.is_finite() || raw <= 0.0 {
        return 1;
    }
    if raw >= (usize::MAX as f64) {
        usize::MAX
    } else {
        (raw as usize).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy_sample() -> WatchdogSample {
        WatchdogSample {
            gpu_free_mib: 2_048.0,
            gpu_total_mib: 12_288.0,
            host_mem_avail_mib: 12_000.0,
            host_mem_total_mib: 32_768.0,
            source_nvml: true,
        }
    }

    #[test]
    fn test_watchdog_holds_when_both_vram_and_ram_healthy() {
        let act = evaluate_watchdog_guardrails(
            healthy_sample(),
            1_474.56,
            4_096.0,
            32,
            VramLifecycleState::HotBurst,
        );
        assert_eq!(act, WatchdogAction::Hold);
    }

    #[test]
    fn test_watchdog_fails_closed_on_nan_inf_and_zero() {
        let bad_samples = [
            WatchdogSample {
                gpu_free_mib: f64::NAN,
                ..healthy_sample()
            },
            WatchdogSample {
                gpu_total_mib: f64::INFINITY,
                ..healthy_sample()
            },
            WatchdogSample {
                host_mem_avail_mib: f64::NEG_INFINITY,
                ..healthy_sample()
            },
            WatchdogSample {
                gpu_total_mib: 0.0,
                ..healthy_sample()
            },
            WatchdogSample {
                gpu_free_mib: 0.0,
                ..healthy_sample()
            },
            WatchdogSample {
                host_mem_avail_mib: 0.0,
                ..healthy_sample()
            },
            WatchdogSample {
                gpu_free_mib: 20_000.0, // > gpu_total_mib
                ..healthy_sample()
            },
        ];

        for sample in bad_samples {
            assert_eq!(
                evaluate_watchdog_guardrails(
                    sample,
                    1_536.0,
                    4_096.0,
                    18,
                    VramLifecycleState::HotBurst,
                ),
                WatchdogAction::ShedChunks {
                    count: 18,
                    clamp_draft_b1: true,
                }
            );
            assert_eq!(
                evaluate_watchdog_guardrails(
                    sample,
                    1_536.0,
                    4_096.0,
                    0,
                    VramLifecycleState::HotBurst,
                ),
                WatchdogAction::EnterWarmStandby
            );
            assert_eq!(
                evaluate_watchdog_guardrails(
                    sample,
                    1_536.0,
                    4_096.0,
                    0,
                    VramLifecycleState::WarmStandby,
                ),
                WatchdogAction::EnterColdReclaimed
            );
        }

        // Invalid floor values (`0.0`, `NaN`, `Inf`) must also fail closed.
        for bad_floor in [0.0, -64.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                evaluate_watchdog_guardrails(
                    healthy_sample(),
                    bad_floor,
                    4_096.0,
                    10,
                    VramLifecycleState::HotBurst,
                ),
                WatchdogAction::ShedChunks {
                    count: 10,
                    clamp_draft_b1: true,
                }
            );
            assert_eq!(
                evaluate_watchdog_guardrails(
                    healthy_sample(),
                    1_536.0,
                    bad_floor,
                    10,
                    VramLifecycleState::HotBurst,
                ),
                WatchdogAction::ShedChunks {
                    count: 10,
                    clamp_draft_b1: true,
                }
            );
        }
    }

    #[test]
    fn test_watchdog_1_5_gib_external_spike_sheds_in_one_tick() {
        // Floor = 2,048 MiB; external app allocates +1.5 GiB (1,536 MiB) -> gpu_free = 512 MiB.
        // Deficit = 1,536 MiB = exact 24 chunks of 64 MiB shed in a single 100 ms tick!
        let spiked = WatchdogSample {
            gpu_free_mib: 512.0,
            ..healthy_sample()
        };
        let act = evaluate_watchdog_guardrails(
            spiked,
            2_048.0,
            4_096.0,
            32,
            VramLifecycleState::HotBurst,
        );
        assert_eq!(
            act,
            WatchdogAction::ShedChunks {
                count: 24,
                clamp_draft_b1: true,
            }
        );

        // If chunks are exhausted while VRAM stays below critical 25% of floor, escalate to ColdReclaimed.
        let critical = WatchdogSample {
            gpu_free_mib: 256.0,
            ..healthy_sample()
        };
        assert_eq!(
            evaluate_watchdog_guardrails(
                critical,
                2_048.0,
                4_096.0,
                0,
                VramLifecycleState::HotBurst,
            ),
            WatchdogAction::EnterColdReclaimed
        );
    }
}
