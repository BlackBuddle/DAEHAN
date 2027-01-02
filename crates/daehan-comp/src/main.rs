#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `daehan-comp` Layer 3 Air-Gapped Wayland/DRM/EGL Sovereign Compositor binary
//! (`0` external crates, `0` `std::net`, `#![forbid(unsafe_code)]` in binary entrypoint).

use std::env;
use std::process::ExitCode;

use daehan_comp::{
    probe_drm_egl_runtime, probe_nested_wayland_host, SimCompositorBackend, WORKSPACE_VERSION,
};
use daehan_contract::comp_wire::{
    json_escape_into, CompBackendKind, COMP_DEFAULT_CONTROL_SOCKET, COMP_DEFAULT_WAYLAND_DISPLAY,
};
use daehan_contract::guard_harness::GuardMode;

#[derive(Debug, Clone)]
struct CliConfig {
    sim_mode: bool,
    self_check: bool,
    backend: CompBackendKind,
    guard_mode: GuardMode,
    wayland_display: String,
    socket_path: String,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            sim_mode: false,
            self_check: false,
            backend: CompBackendKind::Sim,
            guard_mode: GuardMode::Audit,
            wayland_display: COMP_DEFAULT_WAYLAND_DISPLAY.to_owned(),
            socket_path: format!("/run/daehan/{COMP_DEFAULT_CONTROL_SOCKET}"),
        }
    }
}

fn print_usage() {
    println!(
        "daehan-comp v{WORKSPACE_VERSION} -- HPE-BrainOS Layer 3 Air-Gapped Wayland/DRM/EGL Compositor (0 TCP/HTTP networking)\n\
         Usage:\n  \
           daehan-comp --mode sim --self-check [--guard-mode off|audit|enforce]\n  \
           daehan-comp --backend sim|nested|drm-kms [--mode sim|live] [--wayland-display <NAME>] [--socket <PATH>]"
    );
}

fn parse_args(args: &[String]) -> Result<Option<CliConfig>, String> {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(None);
    }
    let mut cfg = CliConfig::default();
    let mut backend_explicit = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                let v = args.get(i).ok_or("--mode requires 'sim' or 'live'")?;
                match v.trim().to_ascii_lowercase().as_str() {
                    "sim" | "simulation" => {
                        cfg.sim_mode = true;
                        if !backend_explicit {
                            cfg.backend = CompBackendKind::Sim;
                        }
                    }
                    "live" => cfg.sim_mode = false,
                    other => return Err(format!("unsupported --mode '{other}' (expected sim|live)")),
                }
            }
            "--self-check" => cfg.self_check = true,
            "--backend" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--backend requires 'sim', 'nested', or 'drm-kms'")?;
                cfg.backend = CompBackendKind::parse_str(v)
                    .ok_or_else(|| format!("unsupported --backend '{v}' (expected sim|nested|drm-kms)"))?;
                backend_explicit = true;
            }
            "--guard-mode" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--guard-mode requires 'off', 'audit', or 'enforce'")?;
                cfg.guard_mode = GuardMode::parse_str(v)
                    .ok_or_else(|| format!("unsupported --guard-mode '{v}'"))?;
            }
            "--wayland-display" => {
                i += 1;
                let v = args.get(i).ok_or("--wayland-display requires a name")?;
                cfg.wayland_display = v.clone();
            }
            "--socket" => {
                i += 1;
                let v = args.get(i).ok_or("--socket requires a path")?;
                cfg.socket_path = v.clone();
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }
    Ok(Some(cfg))
}

fn format_unavailable_json(backend: CompBackendKind, reason: &str, probe_json: &str) -> String {
    let mut esc_reason = String::new();
    json_escape_into(reason, &mut esc_reason);
    format!(
        "{{\"status\":\"backend_unavailable\",\"attached\":false,\"backend\":\"{}\",\"available\":false,\"reason\":\"{}\",\"fallback_hint\":\"run with --mode sim --self-check for unprivileged simulation\",\"probe\":{}}}",
        backend.as_str(),
        esc_reason,
        probe_json
    )
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cfg = match parse_args(&args) {
        Ok(Some(c)) => c,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("daehan-comp argument error: {msg}");
            return ExitCode::from(2);
        }
    };

    if cfg.sim_mode || cfg.backend == CompBackendKind::Sim {
        let mut sim = SimCompositorBackend::new(cfg.guard_mode);
        sim.wayland_display = cfg.wayland_display;
        sim.socket_path = cfg.socket_path;
        if cfg.self_check {
            match sim.run_self_check() {
                Ok(report) => {
                    println!("{}", report.to_json());
                    return if report.self_check_passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    };
                }
                Err(err) => {
                    let mut esc = String::new();
                    json_escape_into(&err, &mut esc);
                    println!("{{\"self_check_passed\":false,\"error\":\"{esc}\"}}");
                    return ExitCode::from(1);
                }
            }
        }
        let _ = sim.bind_all_eight_protocols();
        println!("{}", sim.snapshot().to_json());
        return ExitCode::SUCCESS;
    }

    match cfg.backend {
        CompBackendKind::NestedWayland => {
            let nested = probe_nested_wayland_host();
            let probe = probe_drm_egl_runtime();
            if !nested.is_ready() {
                println!(
                    "{}",
                    format_unavailable_json(
                        CompBackendKind::NestedWayland,
                        &nested.reason,
                        &probe.to_json(),
                    )
                );
                return ExitCode::from(2);
            }
            let mut esc_reason = String::new();
            json_escape_into(&nested.reason, &mut esc_reason);
            println!(
                "{{\"status\":\"nested_probe_ready\",\"attached\":false,\"backend\":\"nested\",\"available\":true,\"reason\":\"{}\",\"probe\":{}}}",
                esc_reason,
                probe.to_json()
            );
            ExitCode::SUCCESS
        }
        CompBackendKind::DrmKms => {
            let probe = probe_drm_egl_runtime();
            if !probe.drm_kms_ready() {
                println!(
                    "{}",
                    format_unavailable_json(
                        CompBackendKind::DrmKms,
                        &probe.unavailable_summary(),
                        &probe.to_json(),
                    )
                );
                return ExitCode::from(2);
            }
            println!(
                "{{\"status\":\"drm_kms_probe_ready\",\"attached\":false,\"backend\":\"drm-kms\",\"available\":true,\"probe\":{}}}",
                probe.to_json()
            );
            ExitCode::SUCCESS
        }
        CompBackendKind::Sim => ExitCode::SUCCESS,
    }
}
