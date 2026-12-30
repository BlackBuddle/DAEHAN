// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
/// Declarative `systemd` 24/7 operational contract (`[SRE-M1]`, `[SRE-M3]`, `[SRE-M2]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemdServiceContract {
    pub unit_name: &'static str,
    pub service_type: &'static str,
    pub timeout_start_sec: u32,
    pub watchdog_sec: u32,
    pub start_limit_burst: u32,
    pub start_limit_interval_sec: u32,
    pub limit_nofile: u32,
    pub limit_memlock: &'static str,
    pub oom_score_adjust: i32,
    pub runtime_directory: &'static str,
    pub runtime_directory_mode: &'static str,
}

impl SystemdServiceContract {
    pub const fn daehand_contract() -> Self {
        Self {
            unit_name: "daehand.service",
            service_type: "notify",
            timeout_start_sec: 300,
            watchdog_sec: 15,
            start_limit_burst: 5,
            start_limit_interval_sec: 60,
            limit_nofile: 65536,
            limit_memlock: "infinity",
            oom_score_adjust: 300,
            runtime_directory: "daehan",
            runtime_directory_mode: "0750",
        }
    }

    pub const fn daehan_gated_contract() -> Self {
        Self {
            unit_name: "daehan-gated.service",
            service_type: "notify",
            timeout_start_sec: 30,
            watchdog_sec: 15,
            start_limit_burst: 5,
            start_limit_interval_sec: 60,
            limit_nofile: 65536,
            limit_memlock: "infinity",
            oom_score_adjust: -200,
            runtime_directory: "daehan-gate",
            runtime_directory_mode: "0700",
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.service_type != "notify" {
            return Err("Type must be notify".into());
        }
        if self.timeout_start_sec < 30 {
            return Err("TimeoutStartSec must be >= 30".into());
        }
        if self.watchdog_sec == 0 || self.watchdog_sec > 30 {
            return Err("WatchdogSec out of bounds".into());
        }
        if self.limit_nofile < 65536 {
            return Err("LimitNOFILE must be >= 65536".into());
        }
        if self.runtime_directory.contains("shm") || self.runtime_directory.contains("tmp") {
            return Err("RuntimeDirectory must not reside in /dev/shm or /tmp".into());
        }
        Ok(())
    }

    pub fn render_unit_file(&self) -> String {
        format!(
            "[Unit]\nDescription=DAEHAN {name}\nStartLimitBurst={burst}\nStartLimitIntervalSec={interval}\n\n\
             [Service]\nType={stype}\nTimeoutStartSec={tstart}s\nWatchdogSec={wd}s\nLimitNOFILE={nofile}\nLimitMEMLOCK={memlock}\n\
             OOMScoreAdjust={oom}\nRuntimeDirectory={rdir}\nRuntimeDirectoryMode={rmode}\nRestart=on-failure\n",
            name = self.unit_name,
            burst = self.start_limit_burst,
            interval = self.start_limit_interval_sec,
            stype = self.service_type,
            tstart = self.timeout_start_sec,
            wd = self.watchdog_sec,
            nofile = self.limit_nofile,
            memlock = self.limit_memlock,
            oom = self.oom_score_adjust,
            rdir = self.runtime_directory,
            rmode = self.runtime_directory_mode,
        )
    }
}

/// Validates that `daehand` will always be OOM-killed BEFORE isolated rollback gate `daehan-gated`.
pub fn validate_dual_daemon_oom_priority() -> Result<(), String> {
    let engine = SystemdServiceContract::daehand_contract();
    let gate = SystemdServiceContract::daehan_gated_contract();
    engine.validate()?;
    gate.validate()?;
    if engine.oom_score_adjust <= gate.oom_score_adjust {
        return Err(format!(
            "daehand OOMScoreAdjust ({}) must be strictly higher than daehan-gated ({})",
            engine.oom_score_adjust, gate.oom_score_adjust
        ));
    }
    Ok(())
}
