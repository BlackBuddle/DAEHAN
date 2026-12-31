// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Read-only `O_NOFOLLOW` + regular-file state reader for `GET /v1/ros2/state` and MCP
//! `daehan_ros2_state` / `saebyeok_ros2_state` (`#![forbid(unsafe_code)]`, `0` external crates,
//! `<= 2 MiB` cap).

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use daehan_core::{json_escape_str, parse_json, JsonValue};

use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Hard Fail-Closed size ceiling for `ros2_state.json` (`2 MiB`).
pub const MAX_ROS2_STATE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum allowed consumer-observed snapshot age before Fail-Closed `503 ros2_state_stale` (`2000 ms`).
pub const MAX_ROS2_STATE_AGE_MS: u64 = 2_000;
/// Maximum tolerated future wall-clock skew on snapshot timestamp (`500 ms`).
pub const MAX_ROS2_STATE_FUTURE_SKEW_MS: u64 = 500;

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
        let parsed = if !trimmed.is_empty() && trimmed.starts_with('{') {
            parse_json(trimmed).ok()
        } else {
            None
        };
        let Some(JsonValue::Object(map)) = parsed else {
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"ros2_state_corrupt\",\"message\":\"ros2_state.json is not a valid JSON object\"}}"
                    .to_owned(),
            );
        };
        if let Err(stale_reason) = verify_snapshot_freshness(&meta, &map) {
            return (
                503,
                "Service Unavailable",
                format!(
                    "{{\"error\":{{\"code\":\"ros2_state_stale\",\"message\":{}}}}}",
                    json_escape_str(&stale_reason)
                ),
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

fn json_as_finite_f64(val: &JsonValue) -> Option<f64> {
    let f = match val {
        JsonValue::Float(v) => *v,
        JsonValue::Int(v) => *v as f64,
        _ => return None,
    };
    if f.is_finite() {
        Some(f)
    } else {
        None
    }
}

/// Fail-Closed consumer-side freshness verification for `ros2_state.json`.
/// Rejects snapshots whose file mtime or `generated_wall_s` exceeds `MAX_ROS2_STATE_AGE_MS`
/// or exhibits future clock skew beyond `MAX_ROS2_STATE_FUTURE_SKEW_MS`, as well as
/// non-finite / negative `generated_mono_ms`.
fn verify_snapshot_freshness(
    meta: &fs::Metadata,
    map: &BTreeMap<String, JsonValue>,
) -> Result<(), String> {
    let now = SystemTime::now();
    let max_age = Duration::from_millis(MAX_ROS2_STATE_AGE_MS);
    let max_future = Duration::from_millis(MAX_ROS2_STATE_FUTURE_SKEW_MS);

    let mtime = meta
        .modified()
        .map_err(|e| format!("failed to read ros2_state.json mtime: {e}"))?;
    match now.duration_since(mtime) {
        Ok(age) => {
            if age > max_age {
                return Err(format!(
                    "ros2_state.json mtime age {} ms exceeds {} ms freshness bound",
                    age.as_millis(),
                    MAX_ROS2_STATE_AGE_MS
                ));
            }
        }
        Err(skew_err) => {
            let skew = skew_err.duration();
            if skew > max_future {
                return Err(format!(
                    "ros2_state.json mtime is {} ms in the future (limit {} ms)",
                    skew.as_millis(),
                    MAX_ROS2_STATE_FUTURE_SKEW_MS
                ));
            }
        }
    }

    if let Some(mono_val) = map.get("generated_mono_ms") {
        let Some(mono_ms) = json_as_finite_f64(mono_val) else {
            return Err("ros2_state.json generated_mono_ms is non-finite or non-numeric".to_owned());
        };
        if !(mono_ms >= 0.0) {
            return Err("ros2_state.json generated_mono_ms must be non-negative".to_owned());
        }
    }

    if let Some(wall_val) = map.get("generated_wall_s") {
        let Some(wall_s) = json_as_finite_f64(wall_val) else {
            return Err("ros2_state.json generated_wall_s is non-finite or non-numeric".to_owned());
        };
        let now_s = now
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "system wall clock predates UNIX_EPOCH".to_owned())?
            .as_secs_f64();
        let age_ms = (now_s - wall_s) * 1000.0;
        let max_age_f = MAX_ROS2_STATE_AGE_MS as f64;
        let max_future_f = MAX_ROS2_STATE_FUTURE_SKEW_MS as f64;
        if !(age_ms <= max_age_f) {
            return Err(format!(
                "ros2_state.json generated_wall_s age {age_ms:.1} ms exceeds {MAX_ROS2_STATE_AGE_MS} ms freshness bound"
            ));
        }
        if !((-age_ms) <= max_future_f) {
            return Err(format!(
                "ros2_state.json generated_wall_s is {:.1} ms in the future (limit {} ms)",
                -age_ms, MAX_ROS2_STATE_FUTURE_SKEW_MS
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p0_rejects_stale_and_future_generated_wall_s_fail_closed() {
        let base = env::temp_dir().join(format!(
            "daehan_ros2_state_p0_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&base);
        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();

        // 1. Fresh snapshot -> 200 OK
        let fresh_p = base.join("fresh.json");
        fs::write(
            &fresh_p,
            format!(
                r#"{{"generated_mono_ms":1234.5,"generated_wall_s":{:.6},"topics":{{}}}}"#,
                now_s
            ),
        )
        .unwrap();
        let (code, _, _) = read_ros2_state_http_response(Some(&fresh_p));
        assert_eq!(code, 200);

        // 2. Stale generated_wall_s (5s old) -> 503 ros2_state_stale
        let stale_p = base.join("stale.json");
        fs::write(
            &stale_p,
            format!(
                r#"{{"generated_mono_ms":1234.5,"generated_wall_s":{:.6},"topics":{{}}}}"#,
                now_s - 5.0
            ),
        )
        .unwrap();
        let (code, _, body) = read_ros2_state_http_response(Some(&stale_p));
        assert_eq!(code, 503);
        assert!(body.contains("ros2_state_stale"), "body={body}");

        // 3. Future generated_wall_s (+5s skew) -> 503 ros2_state_stale
        let future_p = base.join("future.json");
        fs::write(
            &future_p,
            format!(
                r#"{{"generated_mono_ms":1234.5,"generated_wall_s":{:.6},"topics":{{}}}}"#,
                now_s + 5.0
            ),
        )
        .unwrap();
        let (code, _, body) = read_ros2_state_http_response(Some(&future_p));
        assert_eq!(code, 503);
        assert!(body.contains("ros2_state_stale"), "body={body}");

        let _ = fs::remove_dir_all(&base);
    }
}
