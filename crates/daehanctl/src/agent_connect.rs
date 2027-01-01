// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Safe, idempotent 5-agent configuration connector (`daehanctl connect`) for Antigravity,
//! OpenCode, Codex CLI, Herdr, Orca, opt-in Claude Code, and opt-in Cline (`0` external crates,
//! `#![forbid(unsafe_code)]`, `0` shell).
//!
//! - Defaults strictly to `--dry-run` (`0` disk mutations).
//! - `--apply` follows symlinks, preserves file permissions, creates a single `.bak` backup
//!   without clobbering existing `.bak` files, and atomically replaces via `rename` + `sync_dir`.
//! - `connect all` configures `[antigravity, opencode, codex, herdr]` (plus `orca` when
//!   `--workspace` is passed) and strictly excludes `claude-code` & `cline` unless invoked explicitly.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use daehan_gate::sync_dir;

pub use crate::connect_targets::{ConnectOptions, ConnectTarget};
use crate::connect_targets::{
    merge_cline_clinerules, merge_cline_mcp_json_config, merge_codex_toml, merge_mcp_json_config,
    merge_opencode_json_config, render_herdr_manifest_toml, DEFAULT_MODEL_NAME,
};
use crate::mcp_server::{LocalBridgeClient, DEFAULT_BRIDGE_URL};

static CONNECT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn backup_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".bak");
    PathBuf::from(os)
}

struct ExistingConfigSnapshot {
    resolved_path: PathBuf,
    content: Option<String>,
    mode: u32,
}

fn read_existing_config_once(path: &Path) -> Result<ExistingConfigSnapshot, String> {
    match fs::symlink_metadata(path) {
        Ok(_) => {
            let resolved_path = fs::canonicalize(path)
                .map_err(|e| format!("failed to resolve '{}': {e}", path.display()))?;
            let meta = fs::metadata(&resolved_path)
                .map_err(|e| format!("failed to stat '{}': {e}", resolved_path.display()))?;
            #[cfg(unix)]
            let mode = {
                use std::os::unix::fs::PermissionsExt;
                meta.permissions().mode() & 0o777
            };
            #[cfg(not(unix))]
            let mode = {
                let _ = meta;
                0o600u32
            };
            let content = fs::read_to_string(&resolved_path)
                .map_err(|e| format!("failed to read '{}': {e}", resolved_path.display()))?;
            Ok(ExistingConfigSnapshot { resolved_path, content: Some(content), mode })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(ExistingConfigSnapshot {
            resolved_path: path.to_path_buf(),
            content: None,
            mode: 0o600,
        }),
        Err(e) => Err(format!("failed to stat '{}': {e}", path.display())),
    }
}

fn create_new_synced_file(path: &Path, bytes: &[u8], mode: u32) -> Result<(), String> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;

    let mut f = opts
        .open(path)
        .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
    if let Err(e) = f.write_all(bytes).and_then(|()| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(path);
        return Err(format!("failed to write/sync '{}': {e}", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
    Ok(())
}

fn write_file_atomic_with_backup(
    snap: &ExistingConfigSnapshot,
    new_content: &str,
) -> Result<(bool, Option<PathBuf>), String> {
    let path = &snap.resolved_path;
    if snap.content.as_deref() == Some(new_content) {
        return Ok((false, None));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
    }

    let mut created_bak = None;
    if let Some(ref prev) = snap.content {
        let bak = backup_path_for(path);
        if fs::symlink_metadata(&bak).is_err() {
            create_new_synced_file(&bak, prev.as_bytes(), snap.mode)?;
            created_bak = Some(bak);
        }
    }

    let parent_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let base_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("config");
    let mut tmp_path_opt = None;
    for _ in 0..16 {
        let seq = CONNECT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate =
            parent_dir.join(format!(".{base_name}.daehan_tmp_{}_{seq}", std::process::id()));
        match create_new_synced_file(&candidate, new_content.as_bytes(), snap.mode) {
            Ok(()) => {
                tmp_path_opt = Some(candidate);
                break;
            }
            Err(_) if candidate.exists() => continue,
            Err(e) => return Err(e),
        }
    }
    let tmp_path = tmp_path_opt
        .ok_or_else(|| format!("failed to allocate unique temp file for '{}'", path.display()))?;

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to atomically replace '{}': {e}", path.display()));
    }
    let _ = sync_dir(parent_dir);
    Ok((true, created_bak))
}

fn process_target_file(
    label: &str,
    snap: &ExistingConfigSnapshot,
    new_content: &str,
    apply: bool,
) -> Result<(), String> {
    if !apply {
        println!("[dry-run] {label}: {}", snap.resolved_path.display());
        println!("{new_content}");
        return Ok(());
    }
    let (changed, bak) = write_file_atomic_with_backup(snap, new_content)?;
    if changed {
        if let Some(b) = bak {
            println!(
                "[applied] {label}: updated {} (backup: {})",
                snap.resolved_path.display(),
                b.display()
            );
        } else {
            println!("[applied] {label}: updated {}", snap.resolved_path.display());
        }
    } else {
        println!(
            "[applied] {label}: unchanged (idempotent) {}",
            snap.resolved_path.display()
        );
    }
    Ok(())
}

fn apply_antigravity(opts: &ConnectOptions) -> Result<(), String> {
    let global_path = opts
        .home_dir
        .join(".gemini")
        .join("config")
        .join("mcp_config.json");
    let snap = read_existing_config_once(&global_path)?;
    let merged = merge_mcp_json_config(snap.content.as_deref(), opts)?;
    process_target_file("antigravity", &snap, &merged, opts.apply)?;

    if let Some(ref ws) = opts.workspace_dir {
        let ws_path = ws.join(".agents").join("mcp_config.json");
        let ws_snap = read_existing_config_once(&ws_path)?;
        let ws_merged = merge_mcp_json_config(ws_snap.content.as_deref(), opts)?;
        process_target_file("antigravity-workspace", &ws_snap, &ws_merged, opts.apply)?;
    }
    Ok(())
}

fn apply_opencode(opts: &ConnectOptions) -> Result<(), String> {
    let global_path = opts
        .home_dir
        .join(".config")
        .join("opencode")
        .join("opencode.json");
    let snap = read_existing_config_once(&global_path)?;
    let merged = merge_opencode_json_config(snap.content.as_deref(), opts)?;
    process_target_file("opencode", &snap, &merged, opts.apply)?;

    if let Some(ref ws) = opts.workspace_dir {
        let ws_path = ws.join("opencode.json");
        let ws_snap = read_existing_config_once(&ws_path)?;
        let ws_merged = merge_opencode_json_config(ws_snap.content.as_deref(), opts)?;
        process_target_file("opencode-workspace", &ws_snap, &ws_merged, opts.apply)?;
    }
    Ok(())
}

fn apply_codex(opts: &ConnectOptions) -> Result<(), String> {
    let path = opts.home_dir.join(".codex").join("config.toml");
    let snap = read_existing_config_once(&path)?;
    let merged = merge_codex_toml(snap.content.as_deref(), opts)?;
    process_target_file("codex", &snap, &merged, opts.apply)?;
    println!("  [codex run] DAEHAN_API_KEY=daehan-local codex --profile daehan");
    Ok(())
}

fn apply_herdr(opts: &ConnectOptions) -> Result<(), String> {
    let path = opts
        .home_dir
        .join(".config")
        .join("herdr")
        .join("agent-detection")
        .join("daehan.toml");
    let snap = read_existing_config_once(&path)?;
    let rendered = render_herdr_manifest_toml(opts);
    process_target_file("herdr", &snap, &rendered, opts.apply)?;
    println!("  [herdr next] herdr server reload-agent-manifests");
    println!("  [herdr next] herdr integration install opencode");
    println!("  [herdr next] herdr agent start daehan-worker --kind opencode --pane w1:p1");
    Ok(())
}

fn apply_orca(opts: &ConnectOptions) -> Result<(), String> {
    let Some(ref ws) = opts.workspace_dir else {
        return Err(
            "daehanctl connect orca requires --workspace <DIR> (refusing to mutate CWD); \
             usage: daehanctl connect orca --workspace <DIR> [--dry-run | --apply] [--endpoint http://127.0.0.1:8080]"
                .to_owned(),
        );
    };
    let ws_path = ws.join("opencode.json");
    let ws_snap = read_existing_config_once(&ws_path)?;
    let ws_merged = merge_opencode_json_config(ws_snap.content.as_deref(), opts)?;
    process_target_file("orca-opencode", &ws_snap, &ws_merged, opts.apply)?;
    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    println!("  [orca codex] Use [profiles.daehan] with DAEHAN_API_KEY=daehan-local codex --profile daehan");
    println!("  [orca custom agent env] OPENAI_BASE_URL={base_url} OPENAI_API_KEY=daehan-local");
    Ok(())
}

fn apply_claude_code(opts: &ConnectOptions) -> Result<(), String> {
    let path = opts.home_dir.join(".claude.json");
    let snap = read_existing_config_once(&path)?;
    let merged = merge_mcp_json_config(snap.content.as_deref(), opts)?;
    process_target_file("claude-code", &snap, &merged, opts.apply)?;
    println!(
        "  [claude-code run] ANTHROPIC_BASE_URL={} ANTHROPIC_API_KEY=daehan-local claude --model {}",
        opts.endpoint, opts.model
    );
    Ok(())
}

fn cline_mcp_settings_path(home_dir: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    let base = home_dir
        .join("Library")
        .join("Application Support")
        .join("Code");
    #[cfg(target_os = "windows")]
    let base = env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir.join("AppData").join("Roaming"))
        .join("Code");
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let base = home_dir.join(".config").join("Code");

    base.join("User")
        .join("globalStorage")
        .join("saoudrizwan.claude-dev")
        .join("settings")
        .join("cline_mcp_settings.json")
}

fn apply_cline(opts: &ConnectOptions) -> Result<(), String> {
    let mcp_path = cline_mcp_settings_path(&opts.home_dir);
    let snap = read_existing_config_once(&mcp_path)?;
    let merged = merge_cline_mcp_json_config(snap.content.as_deref(), opts)?;

    // Validate & merge `.clinerules` BEFORE mutating MCP settings so partial failure leaves 0 writes.
    let rules_plan = if let Some(ref ws) = opts.workspace_dir {
        let canon_ws = fs::canonicalize(ws)
            .map_err(|e| format!("failed to resolve workspace '{}': {e}", ws.display()))?;
        let rules_path = ws.join(".clinerules");
        if fs::symlink_metadata(&rules_path).is_ok() {
            let resolved_rules = fs::canonicalize(&rules_path).map_err(|e| {
                format!(
                    "failed to resolve '{}': {e}",
                    rules_path.display()
                )
            })?;
            if !resolved_rules.starts_with(&canon_ws) {
                return Err(format!(
                    "refusing to follow '.clinerules' symlink '{}' outside workspace '{}'",
                    rules_path.display(),
                    canon_ws.display()
                ));
            }
            let meta = fs::metadata(&resolved_rules)
                .map_err(|e| format!("failed to stat '{}': {e}", resolved_rules.display()))?;
            if meta.is_dir() {
                return Err(format!(
                    "'.clinerules' at '{}' is a directory, not a file",
                    resolved_rules.display()
                ));
            }
        }
        let rules_snap = read_existing_config_once(&rules_path)?;
        let rules_merged = merge_cline_clinerules(rules_snap.content.as_deref(), opts)?;
        Some((rules_snap, rules_merged))
    } else {
        None
    };

    process_target_file("cline-mcp", &snap, &merged, opts.apply)?;
    if let Some((rules_snap, rules_merged)) = rules_plan {
        process_target_file("cline-workspace", &rules_snap, &rules_merged, opts.apply)?;
    }
    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    println!(
        "  [cline setup] API Provider=OpenAI Compatible | OPENAI_BASE_URL={base_url} | apiKey=daehan-local | apiModelId={}",
        opts.model
    );
    Ok(())
}

pub fn run_connect(opts: &ConnectOptions) -> Result<(), String> {
    let _ = LocalBridgeClient::from_url(&opts.endpoint)?;
    if let Some(ref host) = opts.ssh_host {
        if host.trim().is_empty()
            || host.starts_with('-')
            || host.bytes().any(|b| b <= 0x20 || b == 0x7F)
        {
            return Err(
                "--ssh-host must be a non-empty host alias not starting with '-' and without spaces"
                    .to_owned(),
            );
        }
    }

    let mut targets: Vec<ConnectTarget> = match opts.target {
        ConnectTarget::Antigravity => vec![ConnectTarget::Antigravity],
        ConnectTarget::OpenCode => vec![ConnectTarget::OpenCode],
        ConnectTarget::Codex => vec![ConnectTarget::Codex],
        ConnectTarget::Herdr => vec![ConnectTarget::Herdr],
        ConnectTarget::Orca => vec![ConnectTarget::Orca],
        ConnectTarget::ClaudeCode => vec![ConnectTarget::ClaudeCode],
        ConnectTarget::Cline => vec![ConnectTarget::Cline],
        ConnectTarget::All => vec![
            ConnectTarget::Antigravity,
            ConnectTarget::OpenCode,
            ConnectTarget::Codex,
            ConnectTarget::Herdr,
        ],
    };
    if opts.target == ConnectTarget::All && opts.workspace_dir.is_some() {
        targets.push(ConnectTarget::Orca);
    }

    for t in targets {
        match t {
            ConnectTarget::Antigravity => apply_antigravity(opts)?,
            ConnectTarget::OpenCode => apply_opencode(opts)?,
            ConnectTarget::Codex => apply_codex(opts)?,
            ConnectTarget::Herdr => apply_herdr(opts)?,
            ConnectTarget::Orca => apply_orca(opts)?,
            ConnectTarget::ClaudeCode => apply_claude_code(opts)?,
            ConnectTarget::Cline => apply_cline(opts)?,
            ConnectTarget::All => {}
        }
    }
    Ok(())
}

/// Entrypoint for `daehanctl connect <antigravity|opencode|codex|herdr|orca|claude-code|cline|all> ...`.
pub fn cmd_connect(args: &[String]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h") {
        println!(
            "Usage: daehanctl connect <antigravity|opencode|codex|herdr|orca|claude-code|cline|all> \
             [--dry-run | --apply] [--workspace <DIR>] [--endpoint {DEFAULT_BRIDGE_URL}] \
             [--model {DEFAULT_MODEL_NAME}] [--daehanctl-bin <PATH>] [--ssh-host <HOST>] [--home-dir <DIR>]"
        );
        return Ok(());
    }

    let target = match args[0].as_str() {
        "antigravity" => ConnectTarget::Antigravity,
        "opencode" => ConnectTarget::OpenCode,
        "codex" => ConnectTarget::Codex,
        "herdr" => ConnectTarget::Herdr,
        "orca" => ConnectTarget::Orca,
        "claude-code" => ConnectTarget::ClaudeCode,
        "cline" => ConnectTarget::Cline,
        "all" => ConnectTarget::All,
        other => {
            return Err(format!(
                "unknown connect target '{other}' (expected antigravity|opencode|codex|herdr|orca|claude-code|cline|all)"
            ));
        }
    };

    let mut apply = false;
    let mut saw_dry_run = false;
    let mut saw_apply = false;
    let mut workspace_dir: Option<PathBuf> = None;
    let mut endpoint = DEFAULT_BRIDGE_URL.to_owned();
    let mut model = DEFAULT_MODEL_NAME.to_owned();
    let mut daehanctl_bin: Option<String> = None;
    let mut ssh_host: Option<String> = None;
    let mut home_dir: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dry-run" => {
                saw_dry_run = true;
                apply = false;
            }
            "--apply" => {
                saw_apply = true;
                apply = true;
            }
            "--workspace" => {
                i += 1;
                workspace_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--workspace requires a directory path")?,
                ));
            }
            "--endpoint" => {
                i += 1;
                endpoint = args
                    .get(i)
                    .ok_or("--endpoint requires an http://127.0.0.1:<port> URL")?
                    .trim_end_matches('/')
                    .to_owned();
            }
            "--model" => {
                i += 1;
                model = args.get(i).ok_or("--model requires a model name")?.clone();
            }
            "--daehanctl-bin" => {
                i += 1;
                daehanctl_bin = Some(
                    args.get(i)
                        .ok_or("--daehanctl-bin requires a binary path")?
                        .clone(),
                );
            }
            "--ssh-host" => {
                i += 1;
                ssh_host = Some(
                    args.get(i)
                        .ok_or("--ssh-host requires an SSH host alias")?
                        .clone(),
                );
            }
            "--home-dir" => {
                i += 1;
                home_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--home-dir requires a directory path")?,
                ));
            }
            other => return Err(format!("unknown connect option '{other}'")),
        }
        i += 1;
    }

    if saw_dry_run && saw_apply {
        return Err("specify at most one of --dry-run or --apply".to_owned());
    }

    let resolved_home = match home_dir {
        Some(h) => h,
        None => env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .ok_or_else(|| "could not resolve home directory; pass --home-dir <DIR>".to_owned())?,
    };
    let resolved_bin = daehanctl_bin.unwrap_or_else(|| {
        env::current_exe()
            .ok()
            .and_then(|p| p.to_str().map(str::to_owned))
            .unwrap_or_else(|| "daehanctl".to_owned())
    });

    run_connect(&ConnectOptions {
        target,
        apply,
        workspace_dir,
        endpoint,
        model,
        daehanctl_bin: resolved_bin,
        ssh_host,
        home_dir: resolved_home,
    })
}


