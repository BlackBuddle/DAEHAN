// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-PC OOBE initializer (`daehanctl init [--auto] [--dry-run | --apply]`, `U1-4`, `spec.md` §2.4):
//! - Strictly defaults to `--dry-run` (`0` filesystem mutations, `0` `sudo`).
//! - Detects [`HostProfile`], plans execution via [`plan_host_execution_with_companion`],
//!   and enforces fail-closed `HippocampusTier` (`FS_NOCOW_FL == false -> VolatileRamOnly`).
//! - On `--apply`, performs atomic `.bak` writes for `host_profile.json` (`0600`), `config.json`
//!   (`0600`), `gate_hmac.key` (`0600`, preserved if existing), `cli_sandbox/` (`0700`),
//!   `models/registry.json`, and parameterized `systemd --user` units with
//!   `RestrictAddressFamilies=AF_UNIX` on `daehand.service` (`0` hardcoded user paths).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use daehan_contract::{
    CpuIsaTier, DisplayServerKind, GpuDeviceSummary, GpuVendorKind, HippocampusTier, HostProfile,
    ModelRegistryManifest, HIPPOCAMPUS_ARENA_ALIGN_BYTES, HOST_PROFILE_SCHEMA_VERSION,
};
use daehan_core::{
    default_companion_probe_urls, is_excluded_daehan_companion_endpoint, json_escape_str,
    plan_host_execution_with_companion, CompanionVerifyVerdict, ComputeBackendPlan,
    HostExecutionPlan,
};
use daehan_cortex_gpu::{open_hot_cortex_auto, CortexBackendKind};
use daehan_gate::{fill_os_random, to_hex};
use daehand::{discover_hippocampus_device, DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME};

use crate::model_registry::{
    inspect_model_artifact, load_registry, save_registry, write_atomic_with_bak,
};
use crate::providers::local_companion::probe_companion_identity;

/// Default `256 MiB` (`2 MiB`-aligned) `NocowFileArena` size (`spec.md` §2.3).
pub const DEFAULT_NOCOW_ARENA_BYTES: u64 = 256 * 1024 * 1024;
/// Default loopback bind address for `daehanctl-bridge.service`.
pub const DEFAULT_BRIDGE_BIND_ADDR: &str = "127.0.0.1:8088";

/// Options controlling `daehanctl init`.
#[derive(Debug, Clone)]
pub struct InitOobeOptions {
    pub auto_mode: bool,
    pub apply: bool,
    pub model_path: Option<PathBuf>,
    pub companion_url: Option<String>,
    pub bind_addr: String,
    pub enable_systemd_user: bool,
    pub install_solace: bool,
    pub home_dir: Option<PathBuf>,
    pub bin_dir: Option<PathBuf>,
    pub sim_mode: bool,
}

impl Default for InitOobeOptions {
    fn default() -> Self {
        Self {
            auto_mode: false,
            apply: false, // Safety default: --dry-run (0 filesystem mutations)
            model_path: None,
            companion_url: None,
            bind_addr: DEFAULT_BRIDGE_BIND_ADDR.to_owned(),
            enable_systemd_user: false,
            install_solace: false,
            home_dir: None,
            bin_dir: None,
            sim_mode: false,
        }
    }
}

/// Resolved target paths produced by `daehanctl init`.
#[derive(Debug, Clone)]
pub struct InitTargetPaths {
    pub home_dir: PathBuf,
    pub config_dir: PathBuf,
    pub host_profile_json: PathBuf,
    pub config_json: PathBuf,
    pub gate_hmac_key: PathBuf,
    pub state_dir: PathBuf,
    pub sandbox_dir: PathBuf,
    pub gate_state_dir: PathBuf,
    pub harness_dir: PathBuf,
    pub hippocampus_dir: PathBuf,
    pub cli_sandbox_dir: PathBuf,
    pub models_dir: PathBuf,
    pub registry_json: PathBuf,
    pub systemd_user_dir: PathBuf,
    pub gated_unit: PathBuf,
    pub daehand_unit: PathBuf,
    pub bridge_unit: PathBuf,
}

impl InitTargetPaths {
    #[must_use]
    pub fn resolve(home_override: Option<&Path>) -> Self {
        let home_dir = home_override.map(Path::to_path_buf).unwrap_or_else(|| {
            env::var("HOME")
                .or_else(|_| env::var("USERPROFILE"))
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("."))
        });
        let config_base = if home_override.is_some() {
            home_dir.join(".config")
        } else {
            env::var("XDG_CONFIG_HOME")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home_dir.join(".config"))
        };
        let state_base = if home_override.is_some() {
            home_dir.join(".local").join("state")
        } else {
            env::var("XDG_STATE_HOME")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home_dir.join(".local").join("state"))
        };
        let data_base = if home_override.is_some() {
            home_dir.join(".local").join("share")
        } else {
            env::var("XDG_DATA_HOME")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| home_dir.join(".local").join("share"))
        };

        let config_dir = config_base.join("daehan");
        let state_dir = state_base.join("daehan");
        let models_dir = data_base.join("daehan").join("models");
        let systemd_user_dir = config_base.join("systemd").join("user");

        Self {
            home_dir,
            host_profile_json: config_dir.join("host_profile.json"),
            config_json: config_dir.join("config.json"),
            gate_hmac_key: config_dir.join("gate_hmac.key"),
            config_dir,
            sandbox_dir: state_dir.join("sandbox"),
            gate_state_dir: state_dir.join("state"),
            harness_dir: state_dir.join("harness"),
            hippocampus_dir: state_dir.join("hippocampus"),
            cli_sandbox_dir: state_dir.join("cli_sandbox"),
            state_dir,
            registry_json: models_dir.join("registry.json"),
            models_dir,
            gated_unit: systemd_user_dir.join("daehan-gated.service"),
            daehand_unit: systemd_user_dir.join("daehand.service"),
            bridge_unit: systemd_user_dir.join("daehanctl-bridge.service"),
            systemd_user_dir,
        }
    }
}

/// Execution summary returned by [`run_init_oobe`].
#[derive(Debug, Clone)]
pub struct InitOobeReport {
    pub applied: bool,
    pub profile: HostProfile,
    pub plan: HostExecutionPlan,
    pub paths: InitTargetPaths,
    pub files_written: Vec<PathBuf>,
    pub backups_created: Vec<PathBuf>,
    pub hmac_key_generated: bool,
    pub daehand_unit_text: String,
    pub gated_unit_text: String,
    pub bridge_unit_text: String,
}

/// Fail-closed three-tier Hippocampus policy resolver (`spec.md` §2.3):
/// `RawNvmePartition` -> `NocowFileArena` (`nocow_verified == true` AND `2 MiB`-aligned) ->
/// `VolatileRamOnly` (NEVER buffered Btrfs `pwrite`).
#[must_use]
pub fn resolve_hippocampus_tier_fail_closed(
    raw_partlabel_path: Option<&Path>,
    arena_path: &Path,
    fs_type: &str,
    fs_nocow_fl_verified: bool,
    o_direct_supported: bool,
    capacity_bytes: u64,
) -> HippocampusTier {
    if let Some(raw_dev) = raw_partlabel_path {
        if raw_dev.exists()
            && capacity_bytes >= HIPPOCAMPUS_ARENA_ALIGN_BYTES
            && capacity_bytes % HIPPOCAMPUS_ARENA_ALIGN_BYTES == 0
        {
            return HippocampusTier::RawNvmePartition {
                partlabel: "daehan-hippocampus".to_owned(),
                partuuid: String::new(),
                dev_path: raw_dev.to_string_lossy().into_owned(),
                capacity_bytes,
            }
            .enforce_fail_closed();
        }
    }

    let is_btrfs = fs_type.eq_ignore_ascii_case("btrfs");
    let effective_nocow = if is_btrfs {
        fs_nocow_fl_verified && o_direct_supported
    } else {
        fs_nocow_fl_verified && o_direct_supported
    };

    HippocampusTier::NocowFileArena {
        arena_path: arena_path.to_string_lossy().into_owned(),
        fs_type: fs_type.to_owned(),
        nocow_verified: effective_nocow,
        capacity_bytes,
    }
    .enforce_fail_closed()
}

fn read_linux_meminfo_mib() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
            let mut total_kb = 0u64;
            let mut avail_kb = 0u64;
            for line in raw.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        total_kb = v;
                    }
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        avail_kb = v;
                    }
                }
            }
            if total_kb > 0 {
                let total_mib = (total_kb / 1024).max(1024);
                let avail_mib = if avail_kb > 0 {
                    (avail_kb / 1024).max(512)
                } else {
                    total_mib / 2
                };
                return (total_mib, avail_mib);
            }
        }
    }
    (16_384, 12_288)
}

fn detect_display_server_live() -> DisplayServerKind {
    if let Ok(wl) = env::var("WAYLAND_DISPLAY") {
        if !wl.trim().is_empty() {
            let comp = env::var("XDG_CURRENT_DESKTOP")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(wl);
            return DisplayServerKind::Wayland { compositor: comp };
        }
    }
    if let Ok(disp) = env::var("DISPLAY") {
        if !disp.trim().is_empty() {
            return DisplayServerKind::X11 { display: disp };
        }
    }
    DisplayServerKind::Headless
}

/// Detect runtime [`HostProfile`] with `0` filesystem mutations and fail-closed hippocampus tier.
#[must_use]
pub fn detect_host_profile(paths: &InitTargetPaths, sim_mode: bool) -> HostProfile {
    let logical_threads = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4)
        .max(1);
    let physical_cores = (logical_threads / 2).max(1);
    let (ram_total_mib, ram_available_mib) = read_linux_meminfo_mib();
    let display_server = if sim_mode {
        DisplayServerKind::Headless
    } else {
        detect_display_server_live()
    };

    let raw_partlabel = Path::new("/dev/disk/by-partlabel/daehan-hippocampus");
    let arena_path = paths.hippocampus_dir.join("hippocampus.arena");
    let hippocampus_tier = if sim_mode {
        HippocampusTier::VolatileRamOnly
    } else {
        let raw_cap = if raw_partlabel.exists() {
            discover_hippocampus_device(None, DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME)
                .ok()
                .and_then(|info| info.capacity_bytes())
                .map(|c| (c / HIPPOCAMPUS_ARENA_ALIGN_BYTES) * HIPPOCAMPUS_ARENA_ALIGN_BYTES)
                .filter(|&c| c >= HIPPOCAMPUS_ARENA_ALIGN_BYTES)
                .unwrap_or(DEFAULT_NOCOW_ARENA_BYTES)
        } else {
            DEFAULT_NOCOW_ARENA_BYTES
        };
        // Without an active verified FS_NOCOW_FL + O_DIRECT ioctl readback in safe Rust,
        // remain strictly fail-closed to VolatileRamOnly unless Tier 1 raw PARTLABEL exists.
        resolve_hippocampus_tier_fail_closed(
            raw_partlabel.exists().then_some(raw_partlabel),
            &arena_path,
            "unknown",
            false,
            false,
            raw_cap,
        )
    };

    let mut gpus = Vec::<GpuDeviceSummary>::new();
    if !sim_mode {
        // Query nvidia-smi read-only first so `--dry-run` creates 0 `$HOME/.nv/ComputeCache`
        // files and allocates 0 MiB CUDA context VRAM.
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            if out.status.success() {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                    if parts.len() >= 5 {
                        let idx = parts[0].parse::<u32>().unwrap_or(0);
                        let name = parts[1].to_owned();
                        let total_mib = parts[2].parse::<u64>().unwrap_or(0);
                        let free_mib = parts[3].parse::<u64>().unwrap_or(0);
                        let mut cc_it = parts[4].split('.');
                        let cc_major = cc_it
                            .next()
                            .and_then(|s| s.parse::<u8>().ok())
                            .unwrap_or(0);
                        let cc_minor = cc_it
                            .next()
                            .and_then(|s| s.parse::<u8>().ok())
                            .unwrap_or(0);
                        if total_mib > 0 && cc_major > 0 {
                            gpus.push(GpuDeviceSummary {
                                device_index: idx,
                                name,
                                vendor: GpuVendorKind::NvidiaCuda {
                                    cc_major,
                                    cc_minor,
                                    driver_cuda_version: 12_000,
                                },
                                vram_total_mib: total_mib,
                                vram_free_mib: free_mib,
                                sm_or_cu_count: 0,
                                is_integrated: false,
                            });
                        }
                    }
                }
            }
        }
        if gpus.is_empty() && env::var_os("CUDA_CACHE_DISABLE").is_some() {
            if let Ok(cortex) = open_hot_cortex_auto(false, 1) {
                if cortex.backend_kind() == CortexBackendKind::CudaDriver {
                    let caps = cortex.device_caps();
                    gpus.push(GpuDeviceSummary {
                        device_index: 0,
                        name: caps.device_name.clone(),
                        vendor: GpuVendorKind::NvidiaCuda {
                            cc_major: caps.compute_capability_major as u8,
                            cc_minor: caps.compute_capability_minor as u8,
                            driver_cuda_version: 12_000,
                        },
                        vram_total_mib: caps.total_vram_bytes / (1024 * 1024),
                        vram_free_mib: caps.free_vram_bytes / (1024 * 1024),
                        sm_or_cu_count: caps.sm_count,
                        is_integrated: false,
                    });
                }
            }
        }
    }

    HostProfile {
        schema_version: HOST_PROFILE_SCHEMA_VERSION,
        os_family: env::consts::OS.to_owned(),
        cpu_isa: CpuIsaTier::detect_pure(),
        physical_cores,
        logical_threads,
        l3_cache_bytes: 16 * 1024 * 1024,
        ram_total_mib,
        ram_available_mib,
        gpus,
        display_server,
        monitors: Vec::new(),
        hippocampus_tier,
    }
    .into_fail_closed()
}

/// Render parameterized `daehan-gated.service` (`0` hardcoded local user paths).
#[must_use]
pub fn render_gated_service_unit(bin_dir: &Path, paths: &InitTargetPaths) -> String {
    let gated_bin = bin_dir.join("daehan-gated");
    let helper_bin = bin_dir.join("daehan_motor_wayland_probe");
    let landlock_helper_bin = bin_dir.join("daehan_landlock_exec");
    format!(
        "[Unit]\n\
         Description=DAEHAN Ring-3 Privileged Spinal Motor & WAL Gate (daehan-gated)\n\
         StartLimitBurst=5\n\
         StartLimitIntervalSec=60\n\
         \n\
         [Service]\n\
         Type=notify\n\
         WatchdogSec=15s\n\
         LimitNOFILE=65536\n\
         LimitMEMLOCK=infinity\n\
         OOMScoreAdjust=-200\n\
         RuntimeDirectory=daehan-gate\n\
         RuntimeDirectoryMode=0700\n\
         ExecStart={} --serve --sandbox-root {} --state-root {} --agent-sock %t/daehan-gate/agent.sock --approve-sock %t/daehan-gate/approve.sock --hmac-key-file {} --helper-bin {} --landlock-helper-bin {} --runtime-dir %t\n\
         Restart=on-failure\n\
         RestartSec=2s\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        gated_bin.display(),
        paths.sandbox_dir.display(),
        paths.gate_state_dir.display(),
        paths.gate_hmac_key.display(),
        helper_bin.display(),
        landlock_helper_bin.display(),
    )
}

/// Render parameterized `daehand.service` enforcing `RestrictAddressFamilies=AF_UNIX` air-gap.
#[must_use]
pub fn render_daehand_service_unit(bin_dir: &Path, model_dir: Option<&Path>) -> String {
    let daehand_bin = bin_dir.join("daehand");
    let model_arg = model_dir
        .map(|p| format!(" --model-dir {}", p.display()))
        .unwrap_or_else(|| " --model-dir %h/.local/share/daehan/models".to_owned());
    format!(
        "[Unit]\n\
         Description=DAEHAN Air-Gapped Local Compute & Endocrine Daemon (daehand)\n\
         After=daehan-gated.service\n\
         Wants=daehan-gated.service\n\
         StartLimitBurst=5\n\
         StartLimitIntervalSec=60\n\
         \n\
         [Service]\n\
         Type=notify\n\
         TimeoutStartSec=300s\n\
         WatchdogSec=15s\n\
         LimitNOFILE=65536\n\
         LimitMEMLOCK=infinity\n\
         OOMScoreAdjust=300\n\
         RestrictAddressFamilies=AF_UNIX\n\
         RuntimeDirectory=daehan\n\
         RuntimeDirectoryMode=0750\n\
         ExecStart={}{} --host-profile %h/.config/daehan/host_profile.json --max-seq-len 32768 --ipc-ring %t/daehan/ipc.ring --sensory-ring %t/daehan/sensory.ring --gate-sock %t/daehan-gate/agent.sock\n\
         Restart=on-failure\n\
         RestartSec=3s\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        daehand_bin.display(),
        model_arg,
    )
}

/// Render parameterized `daehanctl-bridge.service`.
#[must_use]
pub fn render_bridge_service_unit(bin_dir: &Path, bind_addr: &str) -> String {
    let ctl_bin = bin_dir.join("daehanctl");
    format!(
        "[Unit]\n\
         Description=DAEHAN Control Plane & OpenAI/Solace Bridge (daehanctl-bridge)\n\
         After=daehand.service\n\
         Wants=daehand.service\n\
         StartLimitBurst=5\n\
         StartLimitIntervalSec=60\n\
         \n\
         [Service]\n\
         Type=simple\n\
         LimitNOFILE=65536\n\
         ExecStart={} serve-openai --bind {} --max-seq-len 32768 --ipc-ring %t/daehan/ipc.ring --gate-sock %t/daehan-gate/agent.sock --hmac-key-file %h/.config/daehan/gate_hmac.key\n\
         Restart=on-failure\n\
         RestartSec=2s\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        ctl_bin.display(),
        bind_addr,
    )
}

fn render_control_config_json(
    opts: &InitOobeOptions,
    plan: &HostExecutionPlan,
) -> String {
    let backend_label = match &plan.compute_plan {
        ComputeBackendPlan::NativeCudaHeterogeneous { .. } => "NativeCudaHeterogeneous",
        ComputeBackendPlan::NativeCpuSimd { .. } => "NativeCpuSimd",
        ComputeBackendPlan::AutoExternalCompanion { .. } => "AutoExternalCompanion",
    };
    let companion_json = match &plan.compute_plan {
        ComputeBackendPlan::AutoExternalCompanion {
            companion_base_url, ..
        } => json_escape_str(companion_base_url),
        _ => "null".to_owned(),
    };
    format!(
        "{{\n\
         \x20 \"schema_version\": 1,\n\
         \x20 \"cascade_route_mode\": \"LocalOnly\",\n\
         \x20 \"bridge_bind_addr\": {},\n\
         \x20 \"max_seq_len\": 32768,\n\
         \x20 \"planned_compute_backend\": {},\n\
         \x20 \"verified_companion_url\": {},\n\
         \x20 \"headless_pointer_actuation_blocked\": {},\n\
         \x20 \"allow_clean_stall_cloud_escalate\": false,\n\
         \x20 \"subscription_cli_default_enabled\": false\n\
         }}\n",
        json_escape_str(&opts.bind_addr),
        json_escape_str(backend_label),
        companion_json,
        plan.headless_pointer_actuation_blocked,
    )
}

fn create_dir_0700(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("failed creating dir '{}': {e}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("failed chmod 0700 '{}': {e}", dir.display()))?;
    }
    Ok(())
}

/// Execute `daehanctl init` with explicit options (`--dry-run` default = `0` filesystem mutations).
pub fn run_init_oobe(
    opts: &InitOobeOptions,
    profile_override: Option<HostProfile>,
) -> Result<InitOobeReport, String> {
    if let Some(ref url) = opts.companion_url {
        if is_excluded_daehan_companion_endpoint(url, Some(opts.bind_addr.as_str())) {
            return Err(format!(
                "--companion-url '{url}' rejected fail-closed: excluded DAEHAN self-loop port (:8080/:8088/--bind) or non-loopback host"
            ));
        }
    }
    let paths = InitTargetPaths::resolve(opts.home_dir.as_deref());
    let profile = profile_override
        .map(HostProfile::into_fail_closed)
        .unwrap_or_else(|| detect_host_profile(&paths, opts.sim_mode));

    // Probe candidate loopback companions ONLY for non-NVIDIA accelerators when not in sim mode,
    // strictly excluding `:8080`, `:8088`, and `opts.bind_addr`.
    let has_non_nvidia = profile
        .gpus
        .iter()
        .any(|g| matches!(
            g.vendor,
            GpuVendorKind::AmdRocm { .. }
                | GpuVendorKind::IntelXe { .. }
                | GpuVendorKind::AppleMetal { .. }
        ));
    let mut verified_companion: Option<CompanionVerifyVerdict> = None;
    if has_non_nvidia && !opts.sim_mode {
        for cand in default_companion_probe_urls(
            opts.companion_url.as_deref(),
            Some(opts.bind_addr.as_str()),
        ) {
            let v = probe_companion_identity(
                &cand,
                Some(opts.bind_addr.as_str()),
                Duration::from_millis(500),
            );
            if v.is_verified() {
                verified_companion = Some(v);
                break;
            }
        }
    }

    let plan = plan_host_execution_with_companion(
        &profile,
        None,
        Some(opts.bind_addr.as_str()),
        opts.companion_url.as_deref(),
        verified_companion.as_ref(),
    );

    let bin_dir = opts.bin_dir.clone().unwrap_or_else(|| {
        env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("/usr/local/bin"))
    });
    let gated_unit_text = render_gated_service_unit(&bin_dir, &paths);
    let daehand_unit_text = render_daehand_service_unit(&bin_dir, opts.model_path.as_deref());
    let bridge_unit_text = render_bridge_service_unit(&bin_dir, &opts.bind_addr);

    if !opts.apply {
        return Ok(InitOobeReport {
            applied: false,
            profile,
            plan,
            paths,
            files_written: Vec::new(),
            backups_created: Vec::new(),
            hmac_key_generated: false,
            daehand_unit_text,
            gated_unit_text,
            bridge_unit_text,
        });
    }

    // `--apply`: idempotent, 0 sudo, 0700 state dirs, 0600 key/configs, atomic `.bak` writes.
    create_dir_0700(&paths.config_dir)?;
    create_dir_0700(&paths.state_dir)?;
    create_dir_0700(&paths.sandbox_dir)?;
    create_dir_0700(&paths.gate_state_dir)?;
    create_dir_0700(&paths.harness_dir)?;
    create_dir_0700(&paths.hippocampus_dir)?;
    create_dir_0700(&paths.cli_sandbox_dir)?;
    fs::create_dir_all(&paths.models_dir)
        .map_err(|e| format!("failed creating models dir: {e}"))?;
    fs::create_dir_all(&paths.systemd_user_dir)
        .map_err(|e| format!("failed creating systemd user dir: {e}"))?;

    let mut files_written = Vec::new();
    let mut backups_created = Vec::new();

    // 1. host_profile.json (0600, atomic .bak)
    let profile_json = format!("{}\n", profile.to_json_pretty());
    if write_atomic_with_bak(&paths.host_profile_json, profile_json.as_bytes(), true)? {
        backups_created.push(PathBuf::from(format!("{}.bak", paths.host_profile_json.display())));
    }
    files_written.push(paths.host_profile_json.clone());

    // 2. config.json (0600, atomic .bak)
    let cfg_json = render_control_config_json(opts, &plan);
    if write_atomic_with_bak(&paths.config_json, cfg_json.as_bytes(), true)? {
        backups_created.push(PathBuf::from(format!("{}.bak", paths.config_json.display())));
    }
    files_written.push(paths.config_json.clone());

    // 3. gate_hmac.key (0600, 32 CSPRNG bytes hex — generated ONLY if absent)
    let mut hmac_key_generated = false;
    if !paths.gate_hmac_key.exists() {
        let mut raw_key = [0u8; 32];
        fill_os_random(&mut raw_key).map_err(|e| format!("CSPRNG failed for gate_hmac.key: {e}"))?;
        let key_hex = format!("{}\n", to_hex(&raw_key));
        let _ = write_atomic_with_bak(&paths.gate_hmac_key, key_hex.as_bytes(), true)?;
        hmac_key_generated = true;
        files_written.push(paths.gate_hmac_key.clone());
    }

    // 4. models/registry.json (preserve valid entries; optionally register --model)
    let mut manifest = if paths.registry_json.exists() {
        load_registry(&paths.registry_json).unwrap_or_else(|_| ModelRegistryManifest::default())
    } else {
        ModelRegistryManifest::default()
    };
    if let Some(ref model_src) = opts.model_path {
        if model_src.exists() {
            if let Ok(entry) = inspect_model_artifact(model_src, None) {
                manifest.active_model_id = Some(entry.model_id.clone());
                manifest.models.insert(entry.model_id.clone(), entry);
            }
        }
    }
    if save_registry(&paths.registry_json, &manifest)? {
        backups_created.push(PathBuf::from(format!("{}.bak", paths.registry_json.display())));
    }
    files_written.push(paths.registry_json.clone());

    // 5. Parameterized systemd --user units (daehan-gated, air-gapped daehand, daehanctl-bridge)
    for (unit_path, body) in [
        (&paths.gated_unit, &gated_unit_text),
        (&paths.daehand_unit, &daehand_unit_text),
        (&paths.bridge_unit, &bridge_unit_text),
    ] {
        if write_atomic_with_bak(unit_path, body.as_bytes(), false)? {
            backups_created.push(PathBuf::from(format!("{}.bak", unit_path.display())));
        }
        files_written.push(unit_path.clone());
    }

    Ok(InitOobeReport {
        applied: true,
        profile,
        plan,
        paths,
        files_written,
        backups_created,
        hmac_key_generated,
        daehand_unit_text,
        gated_unit_text,
        bridge_unit_text,
    })
}

/// CLI entrypoint: `daehanctl init [--auto] [--dry-run | --apply] [--model <PATH>] [--companion-url <URL>] [--home-dir <DIR>] [--bin-dir <DIR>] [--sim]`
pub fn cmd_init(args: &[String]) -> Result<(), String> {
    let mut opts = InitOobeOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--auto" => opts.auto_mode = true,
            "--dry-run" => opts.apply = false,
            "--apply" => opts.apply = true,
            "--enable-systemd-user" => opts.enable_systemd_user = true,
            "--install-solace" => opts.install_solace = true,
            "--sim" => opts.sim_mode = true,
            "--model" => { i += 1; opts.model_path = Some(PathBuf::from(args.get(i).ok_or("--model requires a path")?)); }
            "--companion-url" => { i += 1; opts.companion_url = Some(args.get(i).ok_or("--companion-url requires a URL")?.clone()); }
            "--bind" => { i += 1; opts.bind_addr = args.get(i).ok_or("--bind requires HOST:PORT")?.clone(); }
            "--home-dir" => { i += 1; opts.home_dir = Some(PathBuf::from(args.get(i).ok_or("--home-dir requires a dir")?)); }
            "--bin-dir" => { i += 1; opts.bin_dir = Some(PathBuf::from(args.get(i).ok_or("--bin-dir requires a dir")?)); }
            other => return Err(format!("unknown init option '{other}'")),
        }
        i += 1;
    }

    let report = run_init_oobe(&opts, None)?;
    let mode_label = if report.applied { "apply" } else { "dry-run" };
    println!("daehanctl init ({mode_label}, auto={}, sudo=0)", opts.auto_mode);
    println!(
        "  host_profile.json  : {}\n  config.json        : {}\n  gate_hmac.key      : {}\n  cli_sandbox        : {}\n  models_registry    : {}\n  daehand.service    : {}\n  compute_plan       : {:?}\n  hippocampus_tier   : {:?}\n  headless_blocked   : {}",
        report.paths.host_profile_json.display(),
        report.paths.config_json.display(),
        report.paths.gate_hmac_key.display(),
        report.paths.cli_sandbox_dir.display(),
        report.paths.registry_json.display(),
        report.paths.daehand_unit.display(),
        report.plan.compute_plan,
        report.plan.hippocampus_tier,
        report.plan.headless_pointer_actuation_blocked,
    );
    println!("{}", report.profile.to_json_pretty());
    Ok(())
}
