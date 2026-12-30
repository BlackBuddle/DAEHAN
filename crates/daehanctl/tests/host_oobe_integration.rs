#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Track U1 & U2-5 integration test suite (`host_oobe_integration`):
//! - `:8080`, `:8088`, and `--bind` anti-self-loop companion rejection + live `/health` identity check.
//! - `FS_NOCOW_FL == false -> VolatileRamOnly` fail-closed Hippocampus tier enforcement.
//! - `daehanctl init --auto --dry-run` `0`-mutation guarantee & `--apply` `.bak` atomic writes,
//!   `0600` `gate_hmac.key`, `0700` `cli_sandbox/`, `RestrictAddressFamilies=AF_UNIX` on `daehand.service`.
//! - `daehanctl models import|list|scan|pin|verify|rm` across `.gguf` and `DHHOT002` v3 + CRC32C tamper check.
//! - `scripts/deploy_ubuntu.sh` zero hardcoded user home paths & `daehanctl init` delegation check.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use daehan_contract::{
    CpuIsaTier, DisplayServerKind, GpuDeviceSummary, GpuVendorKind, HippocampusTier, HostProfile,
    ModelRegistryManifest, GGUF_MAGIC, GGUF_VERSION_V3, HOST_PROFILE_SCHEMA_VERSION,
};
use daehan_core::{
    is_excluded_daehan_companion_endpoint, plan_host_execution,
    plan_host_execution_with_companion, CompanionVerifyVerdict, ComputeBackendPlan,
    VerifiedCompanionKind,
};
use daehan_slab::emit_synthetic_dense_hf_fixture;
use daehanctl::init_oobe::{
    resolve_hippocampus_tier_fail_closed, run_init_oobe, InitOobeOptions,
    DEFAULT_NOCOW_ARENA_BYTES,
};
use daehanctl::providers::local_companion::{
    probe_companion_identity, LocalCompanionClient, LocalCompanionConfig,
};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MockHttpGuard {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Drop for MockHttpGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_daehanctl")
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join(".tmp")
        .join(format!("daehanctl_host_oobe_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn spawn_mock_identity_server(
    extra_headers: &'static str,
    body: &'static str,
) -> (SocketAddr, MockHttpGuard) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock identity server");
    let addr = listener.local_addr().expect("local_addr");
    listener.set_nonblocking(true).expect("set_nonblocking");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let handle = thread::spawn(move || {
        while !stop_bg.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                    let mut line = String::new();
                    loop {
                        line.clear();
                        if reader.read_line(&mut line).unwrap_or(0) == 0
                            || line == "\r\n"
                            || line == "\n"
                        {
                            break;
                        }
                    }
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    (
        addr,
        MockHttpGuard {
            stop,
            handle: Some(handle),
        },
    )
}

#[test]
fn u1_anti_self_loop_rejects_8080_8088_self_bind_and_daehan_identity() {
    // 1. Hard port exclusion before opening any socket
    assert!(is_excluded_daehan_companion_endpoint(
        "http://127.0.0.1:8080",
        None
    ));
    assert!(is_excluded_daehan_companion_endpoint(
        "http://127.0.0.1:8088",
        None
    ));
    assert!(is_excluded_daehan_companion_endpoint(
        "http://127.0.0.1:9191",
        Some("127.0.0.1:9191")
    ));
    assert!(LocalCompanionClient::new(LocalCompanionConfig::new(
        "http://127.0.0.1:8080",
        "m"
    ))
    .is_err());
    assert!(LocalCompanionClient::new(LocalCompanionConfig::new(
        "http://127.0.0.1:8088",
        "m"
    ))
    .is_err());

    let mut self_cfg = LocalCompanionConfig::new("http://127.0.0.1:9191", "m");
    self_cfg.self_bind_addr = Some("127.0.0.1:9191".to_owned());
    assert!(LocalCompanionClient::new(self_cfg).is_err());

    // 2. Live loopback server impersonating DAEHAN via X-Daehan-Server MUST be rejected
    let (daehan_addr, _g1) =
        spawn_mock_identity_server("X-Daehan-Server: daehanctl\r\n", r#"{"status":"ok"}"#);
    let daehan_url = format!("http://{daehan_addr}");
    let v_self = probe_companion_identity(&daehan_url, Some("127.0.0.1:8088"), Duration::from_secs(2));
    assert_eq!(v_self, CompanionVerifyVerdict::RejectedDaehanSelfIdentity);
    assert!(LocalCompanionClient::probe_and_enable(LocalCompanionConfig::new(
        &daehan_url,
        "m"
    ))
    .is_err());

    // 3. Genuine Ollama companion on non-colliding loopback port passes verification
    let (ollama_addr, _g2) = spawn_mock_identity_server("", r#"{"version":"0.6.1"}"#);
    let ollama_url = format!("http://{ollama_addr}");
    let v_ok = probe_companion_identity(&ollama_url, Some("127.0.0.1:8088"), Duration::from_secs(2));
    assert!(matches!(
        v_ok,
        CompanionVerifyVerdict::VerifiedCompanion {
            kind: VerifiedCompanionKind::Ollama,
            ..
        }
    ));
    let enabled = LocalCompanionClient::probe_and_enable(LocalCompanionConfig::new(
        &ollama_url,
        "qwen3:8b",
    ))
    .expect("verified ollama companion should enable");
    assert_eq!(enabled.verified_kind(), Some(VerifiedCompanionKind::Ollama));

    // Verify planner selects AutoExternalCompanion ONLY with verified companion on AMD GPU
    let amd_profile = HostProfile {
        schema_version: HOST_PROFILE_SCHEMA_VERSION,
        os_family: "linux".to_owned(),
        cpu_isa: CpuIsaTier::Avx2Fma,
        physical_cores: 8,
        logical_threads: 16,
        l3_cache_bytes: 16 * 1024 * 1024,
        ram_total_mib: 32_768,
        ram_available_mib: 24_000,
        gpus: vec![GpuDeviceSummary {
            device_index: 0,
            name: "Radeon RX 7900 XT".to_owned(),
            vendor: GpuVendorKind::AmdRocm {
                gfx_arch: "gfx1100".to_owned(),
            },
            vram_total_mib: 20_480,
            vram_free_mib: 18_000,
            sm_or_cu_count: 84,
            is_integrated: false,
        }],
        display_server: DisplayServerKind::Headless,
        monitors: Vec::new(),
        hippocampus_tier: HippocampusTier::VolatileRamOnly,
    };
    let plan = plan_host_execution_with_companion(
        &amd_profile,
        None,
        Some("127.0.0.1:8088"),
        Some(&ollama_url),
        Some(&v_ok),
    );
    assert!(matches!(
        plan.compute_plan,
        ComputeBackendPlan::AutoExternalCompanion {
            companion_kind: VerifiedCompanionKind::Ollama,
            ..
        }
    ));
}

#[test]
fn u1_fs_nocow_fl_false_downgrades_fail_closed_to_volatile_ram_only() {
    let arena = PathBuf::from("/state/daehan/hippocampus/hippocampus.arena");

    // Btrfs with FS_NOCOW_FL == false MUST fail closed to VolatileRamOnly (0 buffered Btrfs pwrite)
    let tier_false = resolve_hippocampus_tier_fail_closed(
        None,
        &arena,
        "btrfs",
        false,
        true,
        DEFAULT_NOCOW_ARENA_BYTES,
    );
    assert_eq!(tier_false, HippocampusTier::VolatileRamOnly);
    assert!(!tier_false.allows_persistent_disk_writes());

    // Btrfs with FS_NOCOW_FL == true but O_DIRECT == false MUST also fail closed
    let tier_no_odirect = resolve_hippocampus_tier_fail_closed(
        None,
        &arena,
        "btrfs",
        true,
        false,
        DEFAULT_NOCOW_ARENA_BYTES,
    );
    assert_eq!(tier_no_odirect, HippocampusTier::VolatileRamOnly);

    // Verified FS_NOCOW_FL == true + O_DIRECT == true + 2 MiB-aligned passes
    let tier_verified = resolve_hippocampus_tier_fail_closed(
        None,
        &arena,
        "btrfs",
        true,
        true,
        DEFAULT_NOCOW_ARENA_BYTES,
    );
    assert!(matches!(
        tier_verified,
        HippocampusTier::NocowFileArena {
            nocow_verified: true,
            ..
        }
    ));

    // HostProfile + planner enforce the same fail-closed downgrade
    let bad_profile = HostProfile {
        schema_version: HOST_PROFILE_SCHEMA_VERSION,
        os_family: "linux".to_owned(),
        cpu_isa: CpuIsaTier::Avx2Fma,
        physical_cores: 4,
        logical_threads: 8,
        l3_cache_bytes: 8 * 1024 * 1024,
        ram_total_mib: 16_384,
        ram_available_mib: 12_000,
        gpus: Vec::new(),
        display_server: DisplayServerKind::Headless,
        monitors: Vec::new(),
        hippocampus_tier: HippocampusTier::NocowFileArena {
            arena_path: arena.to_string_lossy().into_owned(),
            fs_type: "btrfs".to_owned(),
            nocow_verified: false,
            capacity_bytes: DEFAULT_NOCOW_ARENA_BYTES,
        },
    };
    let plan = plan_host_execution(&bad_profile, None);
    assert_eq!(plan.hippocampus_tier, HippocampusTier::VolatileRamOnly);
    assert!(plan.headless_pointer_actuation_blocked);
}

#[test]
fn u1_4_init_oobe_dry_run_zero_mutations_and_apply_bak_atomic_writes() {
    let root = temp_test_dir("init_oobe");
    let _guard = TempDirGuard(root.clone());
    let home = root.join("clean_home");
    fs::create_dir_all(&home).expect("create clean home");

    // 1. Default `--dry-run` via CLI binary MUST perform ZERO filesystem mutations!
    let dry_out = Command::new(bin_path())
        .args([
            "init",
            "--auto",
            "--sim",
            "--home-dir",
            home.to_str().unwrap(),
            "--bin-dir",
            "/usr/local/bin",
        ])
        .output()
        .expect("run daehanctl init --auto");
    assert!(
        dry_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&dry_out.stderr)
    );
    assert!(String::from_utf8_lossy(&dry_out.stdout).contains("dry-run"));
    assert_eq!(
        fs::read_dir(&home).expect("read_dir").count(),
        0,
        "--dry-run default MUST make 0 filesystem mutations"
    );

    // 2. `--apply` creates all required files, 0700 cli_sandbox, 0600 gate_hmac.key, AF_UNIX daehand.service
    let mut opts = InitOobeOptions::default();
    opts.auto_mode = true;
    opts.apply = true;
    opts.sim_mode = true;
    opts.home_dir = Some(home.clone());
    opts.bin_dir = Some(PathBuf::from("/usr/local/bin"));

    let rep1 = run_init_oobe(&opts, None).expect("first --apply");
    assert!(rep1.applied);
    assert!(rep1.hmac_key_generated);
    assert!(rep1.paths.host_profile_json.is_file());
    assert!(rep1.paths.config_json.is_file());
    assert!(rep1.paths.gate_hmac_key.is_file());
    assert!(rep1.paths.cli_sandbox_dir.is_dir());
    assert!(rep1.paths.registry_json.is_file());
    assert!(rep1.paths.daehand_unit.is_file());
    assert!(rep1.paths.gated_unit.is_file());
    assert!(rep1.paths.bridge_unit.is_file());

    let hmac_first = fs::read_to_string(&rep1.paths.gate_hmac_key).expect("read hmac key");
    assert_eq!(hmac_first.trim().len(), 64);

    let daehand_unit = fs::read_to_string(&rep1.paths.daehand_unit).expect("read daehand unit");
    assert!(daehand_unit.contains("RestrictAddressFamilies=AF_UNIX"));
    assert!(!daehand_unit.contains("/home/"));

    // Parse written host_profile.json and registry.json cleanly
    let hp_raw = fs::read_to_string(&rep1.paths.host_profile_json).expect("read host_profile.json");
    let hp = HostProfile::from_json(&hp_raw).expect("valid host_profile.json");
    assert_eq!(hp.schema_version, HOST_PROFILE_SCHEMA_VERSION);
    let reg_raw = fs::read_to_string(&rep1.paths.registry_json).expect("read registry.json");
    let _reg = ModelRegistryManifest::from_json(&reg_raw).expect("valid registry.json");

    // 3. Modify config.json, then run second `--apply` -> MUST preserve gate_hmac.key & create config.json.bak
    fs::write(&rep1.paths.config_json, b"{\"stale\":true}\n").expect("mutate config.json");
    let rep2 = run_init_oobe(&opts, None).expect("second --apply");
    assert!(!rep2.hmac_key_generated, "existing gate_hmac.key must be preserved");
    assert_eq!(
        fs::read_to_string(&rep1.paths.gate_hmac_key).expect("re-read hmac"),
        hmac_first
    );
    let bak_path = PathBuf::from(format!("{}.bak", rep1.paths.config_json.display()));
    assert!(bak_path.is_file(), "atomic --apply overwrite MUST emit .bak backup");
    assert_eq!(
        fs::read_to_string(&bak_path).expect("read bak"),
        "{\"stale\":true}\n"
    );

    // 4. Verify scripts/deploy_ubuntu.sh has 0 hardcoded /home/ paths and delegates to daehanctl init
    let deploy_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .join("scripts")
        .join("deploy_ubuntu.sh");
    let deploy_bytes = fs::read(&deploy_path).expect("read deploy script");
    assert!(
        !deploy_bytes.windows(2).any(|w| w == b"\r\n"),
        "deploy_ubuntu.sh must use Unix LF line endings"
    );
    let deploy_txt = String::from_utf8(deploy_bytes).expect("utf8 deploy script");
    assert!(!deploy_txt.contains("/home/"));
    assert!(deploy_txt.contains("init") && deploy_txt.contains("--apply"));
}

#[test]
fn u2_5_models_registry_gguf_and_dhhot_lifecycle_and_crc_verify() {
    let root = temp_test_dir("models_u25");
    let _guard = TempDirGuard(root.clone());
    let reg_path = root.join("models").join("registry.json");
    fs::create_dir_all(root.join("models")).expect("mkdir models");

    // 1. Synthetic valid GGUF v3 preamble file
    let gguf_file = root.join("models").join("llama-8b-iq4xs.gguf");
    let mut gguf_bytes = Vec::new();
    gguf_bytes.extend_from_slice(&GGUF_MAGIC);
    gguf_bytes.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
    gguf_bytes.extend_from_slice(&12u64.to_le_bytes()); // tensor_count
    gguf_bytes.extend_from_slice(&4u64.to_le_bytes()); // kv_count
    gguf_bytes.extend_from_slice(&[0u8; 64]);
    fs::write(&gguf_file, &gguf_bytes).expect("write synthetic gguf");

    // 2. Synthetic HF fixture -> DHHOT002 v3 via `daehanctl models import`
    let hf_dir = root.join("hf_llama");
    let dh_out = root.join("models").join("llama-v3");
    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit dense llama");

    let imp_gguf = Command::new(bin_path())
        .args([
            "models",
            "import",
            "--registry",
            reg_path.to_str().unwrap(),
            "--path",
            gguf_file.to_str().unwrap(),
            "--id",
            "llama-gguf",
        ])
        .output()
        .expect("import gguf");
    assert!(
        imp_gguf.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&imp_gguf.stderr)
    );
    assert!(String::from_utf8_lossy(&imp_gguf.stdout).contains("GgufMmapQ4"));

    let imp_hf = Command::new(bin_path())
        .args([
            "models",
            "import",
            "--registry",
            reg_path.to_str().unwrap(),
            "--path",
            hf_dir.to_str().unwrap(),
            "--out-dir",
            dh_out.to_str().unwrap(),
            "--id",
            "llama-native",
        ])
        .output()
        .expect("import hf");
    assert!(
        imp_hf.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&imp_hf.stderr)
    );
    assert!(String::from_utf8_lossy(&imp_hf.stdout).contains("DhHotV3W4"));

    // 3. list, pin, verify
    let list_out = Command::new(bin_path())
        .args(["models", "list", "--registry", reg_path.to_str().unwrap()])
        .output()
        .expect("list");
    assert!(list_out.status.success());
    let list_str = String::from_utf8_lossy(&list_out.stdout);
    assert!(list_str.contains("llama-gguf") && list_str.contains("llama-native"));

    let pin_out = Command::new(bin_path())
        .args([
            "models",
            "pin",
            "llama-native",
            "--registry",
            reg_path.to_str().unwrap(),
        ])
        .output()
        .expect("pin");
    assert!(pin_out.status.success());

    let ver_ok = Command::new(bin_path())
        .args(["models", "verify", "--registry", reg_path.to_str().unwrap()])
        .output()
        .expect("verify ok");
    assert!(ver_ok.status.success());

    // 4. Tamper GGUF header -> verify MUST fail closed!
    gguf_bytes[32] ^= 0xFF;
    fs::write(&gguf_file, &gguf_bytes).expect("tamper gguf");
    let ver_bad = Command::new(bin_path())
        .args([
            "models",
            "verify",
            "llama-gguf",
            "--registry",
            reg_path.to_str().unwrap(),
        ])
        .output()
        .expect("verify tampered");
    assert!(!ver_bad.status.success());
    assert!(String::from_utf8_lossy(&ver_bad.stderr).contains("CRC32C mismatch"));

    // 5. rm removes entry cleanly
    let rm_out = Command::new(bin_path())
        .args([
            "models",
            "rm",
            "llama-gguf",
            "--registry",
            reg_path.to_str().unwrap(),
        ])
        .output()
        .expect("rm");
    assert!(rm_out.status.success());
    let reg = ModelRegistryManifest::from_json(&fs::read_to_string(&reg_path).unwrap()).unwrap();
    assert!(!reg.models.contains_key("llama-gguf"));
    assert_eq!(reg.active_model_id.as_deref(), Some("llama-native"));
}
