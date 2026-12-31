// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Read-only `O_NOFOLLOW` + regular-file state reader for `GET /v1/ros2/state` and MCP
//! `daehan_ros2_state` / `saebyeok_ros2_state` (`#![forbid(unsafe_code)]`, `0` external crates,
//! `<= 2 MiB` cap).

use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use daehan_core::{json_escape_str, parse_json, JsonValue};

/// Hard Fail-Closed size ceiling for `ros2_state.json` (`2 MiB`).
pub const MAX_ROS2_STATE_BYTES: usize = 2 * 1024 * 1024;

/// Open a regular file using `O_NOFOLLOW` (on Unix) or `symlink_metadata` guard (on non-Unix)
/// and inspect `file.metadata()` (`fstat`) on the opened descriptor, rejecting symlinks,
/// non-regular files, and hardlinked files (`nlink > 1`).
pub fn open_regular_file_nofollow(path: &Path) -> Result<(File, fs::Metadata), String> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        const O_NOFOLLOW: i32 = 0o100_000;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "aarch64", target_arch = "arm"))
        ))]
        const O_NOFOLLOW: i32 = 0o400_000;
        #[cfg(not(target_os = "linux"))]
        const O_NOFOLLOW: i32 = 0x0100;

        fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(path)
            .map_err(|e| format!("failed to open '{}' (O_NOFOLLOW): {e}", path.display()))?
    };
    #[cfg(not(unix))]
    let file = {
        let sym = fs::symlink_metadata(path)
            .map_err(|e| format!("failed to stat '{}': {e}", path.display()))?;
        if sym.file_type().is_symlink() {
            return Err(format!("symlink forbidden at '{}'", path.display()));
        }
        File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?
    };

    let meta = file
        .metadata()
        .map_err(|e| format!("failed to fstat '{}': {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("'{}' must be a regular file", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(format!(
                "hardlinked file (nlink={}) forbidden at '{}'",
                meta.nlink(),
                path.display()
            ));
        }
    }
    Ok((file, meta))
}

/// Resolve current effective UID on Unix via `/proc/self/status` or `/proc/self` metadata.
#[must_use]
pub fn current_process_euid() -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("Uid:") {
                    let mut cols = rest.split_whitespace();
                    let _real = cols.next();
                    if let Some(eff) = cols.next().and_then(|v| v.parse::<u32>().ok()) {
                        return Some(eff);
                    }
                }
            }
        }
        fs::metadata("/proc/self").ok().map(|m| m.uid())
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Enumerate candidate read-only `ros2_state.json` paths.
///
/// Precedence:
/// 1. Explicit `override_path` (`--ros2-state-file`)
/// 2. `DAEHAN_ROS2_STATE_FILE` environment variable
/// 3. `SAEBYEOK_ROS2_STATE_FILE` environment variable
/// 4. Runtime defaults (`/run/daehan/ros2_state.json` -> `/run/saebyeok-ros2/ros2_state.json`
///    -> `/run/saebyeok/ros2_state.json`, plus `$XDG_RUNTIME_DIR` equivalents when set).
#[must_use]
pub fn candidate_ros2_state_paths(override_path: Option<&Path>) -> Vec<PathBuf> {
    if let Some(p) = override_path {
        return vec![p.to_path_buf()];
    }
    for env_key in ["DAEHAN_ROS2_STATE_FILE", "SAEBYEOK_ROS2_STATE_FILE"] {
        if let Some(val) = env::var_os(env_key).filter(|v| !v.is_empty()) {
            return vec![PathBuf::from(val)];
        }
    }
    let mut out = Vec::with_capacity(8);
    if let Some(xdg) = env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from) {
        if !xdg.as_os_str().is_empty() {
            out.push(xdg.join("daehan").join("ros2_state.json"));
            out.push(xdg.join("saebyeok-ros2").join("ros2_state.json"));
            out.push(xdg.join("saebyeok").join("ros2_state.json"));
        }
    }
    if let Some(euid) = current_process_euid() {
        let run_user = PathBuf::from(format!("/run/user/{euid}"));
        for sub in ["daehan", "saebyeok-ros2", "saebyeok"] {
            let p = run_user.join(sub).join("ros2_state.json");
            if !out.contains(&p) {
                out.push(p);
            }
        }
    }
    out.push(PathBuf::from("/run/daehan/ros2_state.json"));
    out.push(PathBuf::from("/run/saebyeok-ros2/ros2_state.json"));
    out.push(PathBuf::from("/run/saebyeok/ros2_state.json"));
    out
}

/// Read and validate `ros2_state.json` into an HTTP `(status_code, status_text, json_body)` tuple.
#[must_use]
pub fn read_ros2_state_http_response(
    override_path: Option<&Path>,
) -> (u16, &'static str, String) {
    let candidates = candidate_ros2_state_paths(override_path);
    let mut saw_security_violation: Option<String> = None;

    for candidate in &candidates {
        match fs::symlink_metadata(candidate) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                saw_security_violation =
                    Some("failed to inspect ROS 2 state file metadata".to_owned());
                break;
            }
            Ok(sym_meta) => {
                if sym_meta.file_type().is_symlink() {
                    return (
                        403,
                        "Forbidden",
                        "{\"error\":{\"code\":\"ros2_state_symlink_forbidden\",\"message\":\"symlink forbidden on ros2_state.json\"}}"
                            .to_owned(),
                    );
                }
            }
        }

        let (file, meta) = match open_regular_file_nofollow(candidate) {
            Ok(pair) => pair,
            Err(err) => {
                eprintln!("[daehanctl ros2_state rejected] {err}");
                return (
                    403,
                    "Forbidden",
                    "{\"error\":{\"code\":\"ros2_state_confinement_rejected\",\"message\":\"ros2_state.json failed O_NOFOLLOW regular-file verification\"}}"
                        .to_owned(),
                );
            }
        };

        if meta.len() > MAX_ROS2_STATE_BYTES as u64 {
            return (
                503,
                "Service Unavailable",
                format!(
                    "{{\"error\":{{\"code\":\"ros2_state_oversized\",\"message\":\"ros2_state.json exceeds {MAX_ROS2_STATE_BYTES} B limit\"}}}}"
                ),
            );
        }

        let mut buf = Vec::with_capacity((meta.len() as usize).min(65_536));
        if file
            .take((MAX_ROS2_STATE_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .is_err()
        {
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"ros2_reader_unavailable\",\"message\":\"failed to read ros2_state.json\"}}"
                    .to_owned(),
            );
        }
        if buf.len() > MAX_ROS2_STATE_BYTES {
            return (
                503,
                "Service Unavailable",
                format!(
                    "{{\"error\":{{\"code\":\"ros2_state_oversized\",\"message\":\"ros2_state.json exceeds {MAX_ROS2_STATE_BYTES} B limit\"}}}}"
                ),
            );
        }
        let Ok(text) = String::from_utf8(buf) else {
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"ros2_state_corrupt\",\"message\":\"ros2_state.json is not valid UTF-8\"}}"
                    .to_owned(),
            );
        };
        let trimmed = text.trim();
        let valid_obj = !trimmed.is_empty()
            && trimmed.starts_with('{')
            && matches!(parse_json(trimmed), Ok(JsonValue::Object(_)));
        if !valid_obj {
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"ros2_state_corrupt\",\"message\":\"ros2_state.json is not a valid JSON object\"}}"
                    .to_owned(),
            );
        }
        return (200, "OK", trimmed.to_owned());
    }

    if let Some(reason) = saw_security_violation {
        return (
            503,
            "Service Unavailable",
            format!(
                "{{\"error\":{{\"code\":\"ros2_reader_unavailable\",\"message\":{}}}}}",
                json_escape_str(&reason)
            ),
        );
    }

    (
        503,
        "Service Unavailable",
        "{\"error\":{\"code\":\"ros2_reader_unavailable\",\"message\":\"ROS 2 read-only state snapshot is not available\"}}"
            .to_owned(),
    )
}
