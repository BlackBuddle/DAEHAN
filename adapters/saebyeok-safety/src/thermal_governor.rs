// SPDX-License-Identifier: Apache-2.0
//! P4: 3-State Schmitt-Trigger Thermal & Power Closed-Loop Governor (`no_std`, `#![forbid(unsafe_code)]`).
//!
//! Prevents thermal/power limit-cycle chattering across discrete speculation depths `M` via:
//!   1. 1 Hz EMA smoothing (`beta = 0.25`) on GPU/CPU temperature and power ratio.
//!   2. 6°C hysteresis deadband between escalation and recovery thresholds.
//!   3. Asymmetric dwell time: immediate escalation on overheat/brownout/sensor-fault,
//!      mandatory sustained cooldown (`15 s` Warm->Nominal, `30 s` Critical->Warm) and
//!      strict single-step recovery (never jumps directly `CriticalClamp -> Nominal`).
//!   4. Fail-Closed sensor audit: missing/non-finite/out-of-range/TTL-expired/stuck sensors
//!      immediately force `CriticalClamp`.

use crate::units::{SafetyError, TimestampMonoNs};

const PHYSICAL_TEMP_MIN_C: f64 = -40.0;
const PHYSICAL_TEMP_MAX_C: f64 = 150.0;

/// Discrete thermal/power operating regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalState {
    Nominal,
    WarmDerate,
    CriticalClamp,
}

/// Optional battery telemetry sample (from sysfs or ROS 2 BMS).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatterySample {
    /// State of Charge in `[0.0, 100.0]` percent.
    pub soc_pct: f64,
    /// Measured terminal voltage under load (`V_term = V_ocv - I_load * R_int`, V).
    pub v_term_v: f64,
    /// Minimum safe terminal voltage before brownout (`v_crit_v > 0`, V).
    pub v_crit_v: f64,
}

/// Single periodic telemetry snapshot fed into `ThermalPowerGovernor::update`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalTelemetrySample {
    pub sample_mono_ns: TimestampMonoNs,
    pub gpu_temp_c: Option<f64>,
    pub cpu_temp_c: Option<f64>,
    /// `P_gpu_w / P_cap_w` in `[0.0, 2.0]`.
    pub gpu_power_ratio: Option<f64>,
    pub battery: Option<BatterySample>,
    /// `true` while L3 inference is actively drawing load (enables stuck-sensor detection).
    pub inference_active: bool,
}

/// Static configuration for the 3-state Schmitt-trigger governor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalGovernorConfig {
    pub ema_alpha: f64,
    pub nominal_m_cap: u8,
    pub nominal_concurrency: u8,
    pub gpu_warm_c: f64,
    pub gpu_warm_exit_c: f64,
    pub gpu_crit_c: f64,
    pub gpu_crit_exit_c: f64,
    pub cpu_warm_c: f64,
    pub cpu_warm_exit_c: f64,
    pub cpu_crit_c: f64,
    pub cpu_crit_exit_c: f64,
    pub power_warm_ratio: f64,
    pub power_warm_exit_ratio: f64,
    pub soc_warm_pct: f64,
    pub soc_warm_exit_pct: f64,
    pub soc_crit_pct: f64,
    pub soc_crit_exit_pct: f64,
    pub warm_to_nominal_dwell_ns: u64,
    pub crit_to_warm_dwell_ns: u64,
    pub sensor_ttl_ns: u64,
    pub stuck_sensor_samples: u32,
}

impl Default for ThermalGovernorConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.25,
            nominal_m_cap: 12,
            nominal_concurrency: 2,
            gpu_warm_c: 78.0,
            gpu_warm_exit_c: 72.0,
            gpu_crit_c: 84.0,
            gpu_crit_exit_c: 78.0,
            cpu_warm_c: 85.0,
            cpu_warm_exit_c: 77.0,
            cpu_crit_c: 92.0,
            cpu_crit_exit_c: 84.0,
            power_warm_ratio: 0.90,
            power_warm_exit_ratio: 0.75,
            soc_warm_pct: 25.0,
            soc_warm_exit_pct: 30.0,
            soc_crit_pct: 12.0,
            soc_crit_exit_pct: 15.0,
            warm_to_nominal_dwell_ns: 15_000_000_000,
            crit_to_warm_dwell_ns: 30_000_000_000,
            sensor_ttl_ns: 5_000_000_000,
            stuck_sensor_samples: 60,
        }
    }
}

impl ThermalGovernorConfig {
    pub fn validate(&self) -> Result<(), SafetyError> {
        if !self.ema_alpha.is_finite()
            || !(self.ema_alpha > 0.0 && self.ema_alpha <= 1.0)
            || self.nominal_m_cap == 0
            || self.nominal_concurrency == 0
            || !(self.gpu_warm_exit_c < self.gpu_warm_c && self.gpu_warm_c < self.gpu_crit_c)
            || !(self.gpu_crit_exit_c < self.gpu_crit_c)
            || !(self.cpu_warm_exit_c < self.cpu_warm_c && self.cpu_warm_c < self.cpu_crit_c)
            || !(self.cpu_crit_exit_c < self.cpu_crit_c)
            || !(self.power_warm_exit_ratio < self.power_warm_ratio)
            || !(self.soc_crit_pct < self.soc_crit_exit_pct
                && self.soc_crit_exit_pct <= self.soc_warm_pct
                && self.soc_warm_pct < self.soc_warm_exit_pct)
            || self.sensor_ttl_ns == 0
            || self.stuck_sensor_samples < 2
        {
            return Err(SafetyError::InvalidDomain);
        }
        Ok(())
    }
}

/// Reason why the governor entered or stayed in a derated/clamped regime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernorFault {
    None,
    SensorMissingOrInvalid,
    SensorStaleOrRetrograde,
    SensorStuckUnderLoad,
    BatteryBrownoutOrCriticalSoc,
    ThermalOrPowerLimit,
}

/// Control caps emitted by the governor (combined with other policies via `min()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GovernorOutput {
    pub state: ThermalState,
    pub fault: GovernorFault,
    pub max_spec_width_m: u8,
    pub max_concurrency: u8,
    pub allow_sleep_consolidation: bool,
    pub reject_non_urgent_503: bool,
}

/// Single-writer arbitrator combining `OnlineCostRatioSpecGate` and `ThermalPowerGovernor`.
#[must_use]
pub const fn arbitrate_spec_width(spec_gate_m: u8, governor_m: u8) -> u8 {
    let m = if spec_gate_m < governor_m {
        spec_gate_m
    } else {
        governor_m
    };
    if m == 0 {
        1
    } else {
        m
    }
}

/// Stateful 3-state Schmitt-trigger thermal/power governor.
#[derive(Debug, Clone, Copy)]
pub struct ThermalPowerGovernor {
    cfg: ThermalGovernorConfig,
    state: ThermalState,
    ema_gpu_c: Option<f64>,
    ema_cpu_c: Option<f64>,
    ema_power_ratio: Option<f64>,
    cool_since_ns: Option<TimestampMonoNs>,
    last_raw_gpu_bits: Option<u64>,
    last_raw_pwr_bits: Option<u64>,
    identical_load_streak: u32,
}

impl ThermalPowerGovernor {
    pub fn new(cfg: ThermalGovernorConfig) -> Result<Self, SafetyError> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            state: ThermalState::Nominal,
            ema_gpu_c: None,
            ema_cpu_c: None,
            ema_power_ratio: None,
            cool_since_ns: None,
            last_raw_gpu_bits: None,
            last_raw_pwr_bits: None,
            identical_load_streak: 0,
        })
    }

    #[must_use]
    pub const fn state(&self) -> ThermalState {
        self.state
    }

    #[must_use]
    fn output(&self, fault: GovernorFault) -> GovernorOutput {
        match self.state {
            ThermalState::Nominal => GovernorOutput {
                state: ThermalState::Nominal,
                fault,
                max_spec_width_m: self.cfg.nominal_m_cap,
                max_concurrency: self.cfg.nominal_concurrency,
                allow_sleep_consolidation: true,
                reject_non_urgent_503: false,
            },
            ThermalState::WarmDerate => GovernorOutput {
                state: ThermalState::WarmDerate,
                fault,
                max_spec_width_m: 2.min(self.cfg.nominal_m_cap),
                max_concurrency: 1,
                allow_sleep_consolidation: false,
                reject_non_urgent_503: false,
            },
            ThermalState::CriticalClamp => GovernorOutput {
                state: ThermalState::CriticalClamp,
                fault,
                max_spec_width_m: 1,
                max_concurrency: 1,
                allow_sleep_consolidation: false,
                reject_non_urgent_503: true,
            },
        }
    }

    fn force_critical(&mut self, fault: GovernorFault) -> GovernorOutput {
        self.state = ThermalState::CriticalClamp;
        self.cool_since_ns = None;
        self.output(fault)
    }

    /// Process one telemetry sample at consumer monotonic time `now_mono_ns`.
    pub fn update(
        &mut self,
        sample: &ThermalTelemetrySample,
        now_mono_ns: TimestampMonoNs,
    ) -> GovernorOutput {
        // 1. Sensor TTL & retrograde timestamp check (Fail-Closed).
        let age_ns = match now_mono_ns.checked_elapsed_since(sample.sample_mono_ns) {
            Ok(age) => age,
            Err(_) => return self.force_critical(GovernorFault::SensorStaleOrRetrograde),
        };
        if age_ns > self.cfg.sensor_ttl_ns {
            return self.force_critical(GovernorFault::SensorStaleOrRetrograde);
        }

        // 2. Mandatory GPU/CPU temperature physical plausibility check.
        let (Some(raw_gpu), Some(raw_cpu)) = (sample.gpu_temp_c, sample.cpu_temp_c) else {
            return self.force_critical(GovernorFault::SensorMissingOrInvalid);
        };
        if !raw_gpu.is_finite()
            || !raw_cpu.is_finite()
            || !(raw_gpu >= PHYSICAL_TEMP_MIN_C && raw_gpu <= PHYSICAL_TEMP_MAX_C)
            || !(raw_cpu >= PHYSICAL_TEMP_MIN_C && raw_cpu <= PHYSICAL_TEMP_MAX_C)
        {
            return self.force_critical(GovernorFault::SensorMissingOrInvalid);
        }

        let raw_pwr = match sample.gpu_power_ratio {
            Some(p) if p.is_finite() && p >= 0.0 && p <= 2.5 => p,
            Some(_) => return self.force_critical(GovernorFault::SensorMissingOrInvalid),
            None => 0.0,
        };

        // 3. Stuck-sensor detection while inference load is active.
        let gpu_bits = raw_gpu.to_bits();
        let pwr_bits = raw_pwr.to_bits();
        if sample.inference_active {
            if self.last_raw_gpu_bits == Some(gpu_bits) && self.last_raw_pwr_bits == Some(pwr_bits)
            {
                self.identical_load_streak = self.identical_load_streak.saturating_add(1);
            } else {
                self.identical_load_streak = 1;
            }
            if self.identical_load_streak >= self.cfg.stuck_sensor_samples {
                return self.force_critical(GovernorFault::SensorStuckUnderLoad);
            }
        } else {
            self.identical_load_streak = 0;
        }
        self.last_raw_gpu_bits = Some(gpu_bits);
        self.last_raw_pwr_bits = Some(pwr_bits);

        // 4. Optional battery validation (instant brownout / critical SoC check).
        let (batt_crit, batt_warm, batt_cool_warm, batt_cool_nom) = match sample.battery {
            Some(b) => {
                if !b.soc_pct.is_finite()
                    || !b.v_term_v.is_finite()
                    || !b.v_crit_v.is_finite()
                    || !(b.soc_pct >= 0.0 && b.soc_pct <= 100.0)
                    || !(b.v_term_v > 0.0 && b.v_crit_v > 0.0)
                {
                    return self.force_critical(GovernorFault::SensorMissingOrInvalid);
                }
                let crit = !(b.soc_pct > self.cfg.soc_crit_pct) || !(b.v_term_v > b.v_crit_v);
                let warm = !(b.soc_pct > self.cfg.soc_warm_pct);
                let cool_w = b.soc_pct >= self.cfg.soc_crit_exit_pct && b.v_term_v > b.v_crit_v;
                let cool_n = b.soc_pct >= self.cfg.soc_warm_exit_pct && b.v_term_v > b.v_crit_v;
                (crit, warm, cool_w, cool_n)
            }
            None => (false, false, true, true),
        };

        // 5. Update 1 Hz EMA filters.
        let a = self.cfg.ema_alpha;
        let t_gpu = match self.ema_gpu_c {
            Some(prev) => a * raw_gpu + (1.0 - a) * prev,
            None => raw_gpu,
        };
        let t_cpu = match self.ema_cpu_c {
            Some(prev) => a * raw_cpu + (1.0 - a) * prev,
            None => raw_cpu,
        };
        let p_ratio = match self.ema_power_ratio {
            Some(prev) => a * raw_pwr + (1.0 - a) * prev,
            None => raw_pwr,
        };
        self.ema_gpu_c = Some(t_gpu);
        self.ema_cpu_c = Some(t_cpu);
        self.ema_power_ratio = Some(p_ratio);

        // 6. Immediate escalation checks (raw OR EMA exceeding critical triggers immediately).
        let thermal_crit = !(t_gpu < self.cfg.gpu_crit_c)
            || !(raw_gpu < self.cfg.gpu_crit_c)
            || !(t_cpu < self.cfg.cpu_crit_c)
            || !(raw_cpu < self.cfg.cpu_crit_c);
        if batt_crit {
            return self.force_critical(GovernorFault::BatteryBrownoutOrCriticalSoc);
        }
        if thermal_crit {
            return self.force_critical(GovernorFault::ThermalOrPowerLimit);
        }

        let thermal_warm = !(t_gpu < self.cfg.gpu_warm_c)
            || !(t_cpu < self.cfg.cpu_warm_c)
            || !(p_ratio < self.cfg.power_warm_ratio)
            || batt_warm;

        // 7. Schmitt-trigger + asymmetric dwell state machine (single-step recovery only).
        match self.state {
            ThermalState::Nominal => {
                if thermal_warm {
                    self.state = ThermalState::WarmDerate;
                    self.cool_since_ns = None;
                    return self.output(GovernorFault::ThermalOrPowerLimit);
                }
                self.output(GovernorFault::None)
            }
            ThermalState::WarmDerate => {
                let cool_enough = t_gpu <= self.cfg.gpu_warm_exit_c
                    && t_cpu <= self.cfg.cpu_warm_exit_c
                    && p_ratio <= self.cfg.power_warm_exit_ratio
                    && batt_cool_nom;
                if cool_enough {
                    let since = *self.cool_since_ns.get_or_insert(now_mono_ns);
                    if let Ok(dwell) = now_mono_ns.checked_elapsed_since(since) {
                        if dwell >= self.cfg.warm_to_nominal_dwell_ns {
                            self.state = ThermalState::Nominal;
                            self.cool_since_ns = None;
                            return self.output(GovernorFault::None);
                        }
                    }
                } else {
                    self.cool_since_ns = None;
                }
                self.output(GovernorFault::ThermalOrPowerLimit)
            }
            ThermalState::CriticalClamp => {
                let cool_enough = t_gpu <= self.cfg.gpu_crit_exit_c
                    && t_cpu <= self.cfg.cpu_crit_exit_c
                    && batt_cool_warm;
                if cool_enough {
                    let since = *self.cool_since_ns.get_or_insert(now_mono_ns);
                    if let Ok(dwell) = now_mono_ns.checked_elapsed_since(since) {
                        if dwell >= self.cfg.crit_to_warm_dwell_ns {
                            // Single-step recovery ONLY: CriticalClamp -> WarmDerate (never Nominal).
                            self.state = ThermalState::WarmDerate;
                            self.cool_since_ns = None;
                            return self.output(GovernorFault::ThermalOrPowerLimit);
                        }
                    }
                } else {
                    self.cool_since_ns = None;
                }
                self.output(GovernorFault::ThermalOrPowerLimit)
            }
        }
    }
}
