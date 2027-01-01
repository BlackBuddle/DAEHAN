// SPDX-License-Identifier: Apache-2.0
//! P4 Runtime Bridge: 1 Hz Linux sysfs (`hwmon`/`thermal_zone`) -> `ThermalPowerGovernor` -> JSON.
//!
//! Reads host CPU/GPU thermal telemetry without spawning external shells (`0` external crates,
//! `#![forbid(unsafe_code)]`) and emits Fail-Closed `GovernorOutput` caps (`M_cap`, `C_cap`,
//! `reject_non_urgent_503`) to stdout or an atomic `--output` JSON file.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use saebyeok_safety::{
    GovernorFault, GovernorOutput, ThermalGovernorConfig, ThermalPowerGovernor, ThermalState,
    ThermalTelemetrySample, TimestampMonoNs,
};

/// Read system boot-relative monotonic clock in nanoseconds from `/proc/uptime` (Linux, `#![forbid(unsafe_code)]`),
/// falling back to process-relative `Instant` only on non-Linux hosts.
fn read_system_uptime_ns(fallback_start: Instant) -> u64 {
    if let Ok(raw) = fs::read_to_string("/proc/uptime") {
        if let Some(first) = raw.split_whitespace().next() {
            if let Ok(secs) = first.parse::<f64>() {
                if secs.is_finite() && secs >= 0.0 {
                    return (secs * 1_000_000_000.0) as u64;
                }
            }
        }
    }
    fallback_start.elapsed().as_nanos() as u64
}

fn parse_f64_strict(flag: &str, raw: &str) -> f64 {
    match raw.parse::<f64>() {
        Ok(v) if v.is_finite() => v,
        _ => {
            eprintln!("[saebyeok-thermal-governor] invalid number for {flag}: '{raw}'");
            std::process::exit(2);
        }
    }
}

fn parse_u64_strict(flag: &str, raw: &str) -> u64 {
    match raw.parse::<u64>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("[saebyeok-thermal-governor] invalid uint for {flag}: '{raw}'");
            std::process::exit(2);
        }
    }
}

fn read_millidegree_c(path: &Path) -> Option<f64> {
    let raw = fs::read_to_string(path).ok()?;
    let milli: f64 = raw.trim().parse().ok()?;
    let c = milli / 1000.0;
    if c.is_finite() && (-40.0..=150.0).contains(&c) {
        Some(c)
    } else {
        None
    }
}

/// Scan Linux `/sys/class/thermal/thermal_zone*/temp` and return peak plausible CPU/package temp (°C).
fn probe_linux_cpu_temp_c() -> Option<f64> {
    let mut max_c: Option<f64> = None;
    let entries = fs::read_dir("/sys/class/thermal").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("thermal_zone") {
            continue;
        }
        if let Some(c) = read_millidegree_c(&entry.path().join("temp")) {
            max_c = Some(match max_c {
                Some(prev) if prev >= c => prev,
                _ => c,
            });
        }
    }
    max_c
}

/// Scan Linux `/sys/class/hwmon/hwmon*` and return peak GPU temperature sensor (°C).
/// Note: proprietary NVIDIA drivers do not expose hwmon temp nodes; pass `--sim-gpu-c` or wire NVML externally.
fn probe_linux_gpu_temp_c() -> Option<f64> {
    let mut max_c: Option<f64> = None;
    let entries = fs::read_dir("/sys/class/hwmon").ok()?;
    for entry in entries.flatten() {
        let dir = entry.path();
        let hwmon_name = fs::read_to_string(dir.join("name"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let is_gpu = hwmon_name.contains("nvidia")
            || hwmon_name.contains("amdgpu")
            || hwmon_name.contains("nouveau")
            || hwmon_name.contains("gpu");
        if !is_gpu {
            continue;
        }
        if let Ok(files) = fs::read_dir(&dir) {
            for f in files.flatten() {
                let fname = f.file_name();
                let s = fname.to_string_lossy();
                if s.starts_with("temp") && s.ends_with("_input") {
                    if let Some(c) = read_millidegree_c(&f.path()) {
                        max_c = Some(match max_c {
                            Some(prev) if prev >= c => prev,
                            _ => c,
                        });
                    }
                }
            }
        }
    }
    max_c
}

fn state_str(s: ThermalState) -> &'static str {
    match s {
        ThermalState::Nominal => "Nominal",
        ThermalState::WarmDerate => "WarmDerate",
        ThermalState::CriticalClamp => "CriticalClamp",
    }
}

fn fault_str(f: GovernorFault) -> &'static str {
    match f {
        GovernorFault::None => "None",
        GovernorFault::SensorMissingOrInvalid => "SensorMissingOrInvalid",
        GovernorFault::SensorStaleOrRetrograde => "SensorStaleOrRetrograde",
        GovernorFault::SensorStuckUnderLoad => "SensorStuckUnderLoad",
        GovernorFault::BatteryBrownoutOrCriticalSoc => "BatteryBrownoutOrCriticalSoc",
        GovernorFault::ThermalOrPowerLimit => "ThermalOrPowerLimit",
    }
}

fn format_json(
    seq: u64,
    mono_ns: u64,
    out: GovernorOutput,
    cpu_c: Option<f64>,
    gpu_c: Option<f64>,
) -> String {
    let cpu_s = match cpu_c {
        Some(v) => format!("{v:.2}"),
        None => "null".to_owned(),
    };
    let gpu_s = match gpu_c {
        Some(v) => format!("{v:.2}"),
        None => "null".to_owned(),
    };
    format!(
        "{{\"seq\":{},\"mono_ns\":{},\"state\":\"{}\",\"fault\":\"{}\",\"max_spec_width_m\":{},\"max_concurrency\":{},\"allow_sleep_consolidation\":{},\"reject_non_urgent_503\":{},\"cpu_temp_c\":{},\"gpu_temp_c\":{}}}",
        seq,
        mono_ns,
        state_str(out.state),
        fault_str(out.fault),
        out.max_spec_width_m,
        out.max_concurrency,
        out.allow_sleep_consolidation,
        out.reject_non_urgent_503,
        cpu_s,
        gpu_s,
    )
}

fn write_atomic(path: &Path, body: &str) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, body.as_bytes())?;
    fs::rename(&tmp, path)
}

fn main() {
    let mut once = false;
    let mut interval_ms: u64 = 1000;
    let mut output_path: Option<PathBuf> = None;
    let mut sim_gpu_c: Option<f64> = None;
    let mut sim_cpu_c: Option<f64> = None;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--once" => once = true,
            "--interval-ms" if i + 1 < args.len() => {
                i += 1;
                interval_ms = parse_u64_strict("--interval-ms", &args[i]).clamp(200, 10_000);
            }
            "--output" if i + 1 < args.len() => {
                i += 1;
                output_path = Some(PathBuf::from(&args[i]));
            }
            "--sim-gpu-c" if i + 1 < args.len() => {
                i += 1;
                sim_gpu_c = Some(parse_f64_strict("--sim-gpu-c", &args[i]));
            }
            "--sim-cpu-c" if i + 1 < args.len() => {
                i += 1;
                sim_cpu_c = Some(parse_f64_strict("--sim-cpu-c", &args[i]));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: saebyeok-thermal-governor [--once] [--interval-ms <MS>] [--output <PATH>] [--sim-gpu-c <C>] [--sim-cpu-c <C>]"
                );
                return;
            }
            other => {
                eprintln!("[saebyeok-thermal-governor] unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let mut gov = ThermalPowerGovernor::new(ThermalGovernorConfig::default())
        .expect("default ThermalGovernorConfig must be valid");
    let start = Instant::now();
    let mut seq: u64 = 0;

    loop {
        seq = seq.saturating_add(1);
        let now_u64 = read_system_uptime_ns(start);
        let now_ns = TimestampMonoNs::new(now_u64);
        let cpu_c = sim_cpu_c.or_else(probe_linux_cpu_temp_c);
        let gpu_c = sim_gpu_c.or_else(probe_linux_gpu_temp_c);

        let sample = ThermalTelemetrySample {
            sample_mono_ns: now_ns,
            gpu_temp_c: gpu_c,
            cpu_temp_c: cpu_c,
            gpu_power_ratio: None,
            battery: None,
            inference_active: false,
        };
        let out = gov.update(&sample, now_ns);
        let line = format_json(seq, now_u64, out, cpu_c, gpu_c);

        if let Some(ref p) = output_path {
            if let Err(e) = write_atomic(p, &line) {
                eprintln!("[saebyeok-thermal-governor] write failed: {e}");
                std::process::exit(1);
            }
        } else {
            println!("{line}");
        }

        if once {
            break;
        }
        thread::sleep(Duration::from_millis(interval_ms));
    }
}
