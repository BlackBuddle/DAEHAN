#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `/v1/os/settings*` atomic settings persistence + live subsystem fan-out and strict
//! fixed-allowlist loopback static Web Console handler (`#![forbid(unsafe_code)]`, `0` external crates).

use std::collections::BTreeMap;
use std::io::Write;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use daehan_contract::{os_settings as cfg, GuardMode, GuardProfile, OsSettings};
use daehan_core::{
    compute_coupled_idle_tier_plan, json_escape_str, parse_json, FoveaTileSelector, JsonValue,
    UserIdleBudget,
};
use daehan_gate::GateSocketClient;

use crate::os_bus_http::OsBusState;
use crate::os_bus_http_v42::{
    default_12gb_preview_input, format_coupled_idle_telemetry_fields, handle_os_bus_v42_route,
    sync_coupled_idle_post_to_path,
};
use crate::os_events_http::handle_os_game_mode_route;

fn err_resp(status: u16, code: &str, message: &str) -> (u16, String) {
    (
        status,
        format!(
            "{{\"error\":{{\"code\":{},\"message\":{}}}}}",
            json_escape_str(code),
            json_escape_str(message)
        ),
    )
}

fn ui_json_err(status: u16, code: &str, message: &str) -> (u16, &'static str, &'static str, Vec<u8>) {
    let (_, body) = err_resp(status, code, message);
    (status, "application/json; charset=utf-8", "no-store", body.into_bytes())
}

fn is_regular_file_nofollow(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file())
}

fn clamp_guard_mode(profile: GuardProfile, mode: GuardMode) -> GuardMode {
    if profile == GuardProfile::Saebyeok && mode == GuardMode::Off {
        GuardMode::Enforce
    } else {
        mode
    }
}

/// HTTP reason phrase supporting OS bus & static console status codes.
#[must_use]
pub const fn os_http_status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

/// Default persistence path for `os_settings.json`:
/// `$XDG_CONFIG_HOME/daehan/os_settings.json` -> `$HOME/.config/daehan/os_settings.json`
/// -> `.tmp/daehan/os_settings.json`.
#[must_use]
pub fn default_os_settings_path() -> PathBuf {
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).join("daehan").join("os_settings.json");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".config").join("daehan").join("os_settings.json");
    }
    PathBuf::from(".tmp").join("daehan").join("os_settings.json")
}

/// Canonical JSON serialization of [`OsSettings`].
#[must_use]
pub fn format_os_settings_json(s: &OsSettings) -> String {
    let rp = if (s.reserve_pct * 10.0 - (s.reserve_pct * 10.0).round()).abs() < 1e-6 {
        format!("{:.1}", s.reserve_pct)
    } else {
        format!("{:.2}", s.reserve_pct)
    };
    let excluded_json: Vec<String> = s
        .sleep_excluded_apps
        .iter()
        .map(|a| json_escape_str(a))
        .collect();
    format!(
        "{{\"reserve_pct\":{rp},\"idle_timeout_secs\":{},\"lease_pinned\":{},\"power_deepsleep_sec\":{},\"guard_mode\":{},\"max_parallel_workspaces\":{},\"seat0_human_preempt\":{},\"fovea_diff_threshold\":{},\"fovea_max_tiles\":{},\"auto_sleep_enabled\":{},\"sleep_tbw_cap_gb\":{},\"kv_quant_mode\":{},\"theme_orientation\":{},\"language\":{},\"font_scale_pct\":{},\"high_contrast\":{},\"reduce_motion\":{},\"screen_reader_hints\":{},\"keyboard_hints\":{},\"ubuntu_a11y_sync\":{},\"sleep_excluded_apps\":[{}]}}",
        s.idle_timeout_secs, s.lease_pinned, s.power_deepsleep_sec,
        json_escape_str(s.guard_mode.as_str()), s.max_parallel_workspaces,
        s.seat0_human_preempt, s.fovea_diff_threshold, s.fovea_max_tiles,
        s.auto_sleep_enabled, s.sleep_tbw_cap_gb,
        json_escape_str(&s.kv_quant_mode), json_escape_str(&s.theme_orientation),
        json_escape_str(&s.language), s.font_scale_pct, s.high_contrast,
        s.reduce_motion, s.screen_reader_hints, s.keyboard_hints,
        s.ubuntu_a11y_sync, excluded_json.join(","),
    )
}

/// Load [`OsSettings`] from `path`, defaulting cleanly on missing or malformed data.
/// If `Saebyeok` loads a disk file containing `guard_mode: "off"`, clamps it fail-closed to `Enforce`.
#[must_use]
pub fn load_os_settings_from_path(path: &Path, profile: GuardProfile) -> OsSettings {
    let base = OsSettings::default_for_profile(profile);
    let Ok(raw) = std::fs::read_to_string(path) else { return base };
    let Ok(mut val) = parse_json(&raw) else { return base };
    if profile == GuardProfile::Saebyeok {
        if let JsonValue::Object(ref mut map) = val {
            if map.get("guard_mode").and_then(JsonValue::as_str).and_then(GuardMode::parse_str) == Some(GuardMode::Off) {
                map.insert("guard_mode".to_owned(), JsonValue::String("enforce".to_owned()));
            }
        }
    }
    parse_and_apply_os_settings_patch(&base, &val, profile).unwrap_or(base)
}

/// Atomically persist [`OsSettings`] via `<path>.json.tmp.<pid>` + `rename`.
pub fn save_os_settings_atomic(path: &Path, settings: &OsSettings) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("create settings dir failed: {e}"))?;
    }
    let payload = format_os_settings_json(settings);
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    std::fs::write(&tmp_path, &payload).map_err(|e| format!("write settings tmp failed: {e}"))?;
    if let Err(rename_err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        std::fs::write(path, &payload).map_err(|write_err| {
            format!("atomic rename failed ({rename_err}); fallback write failed ({write_err})")
        })?;
    }
    Ok(())
}

/// Fan out [`OsSettings`] into live `guard`, `v42.fovea_selector`, and `arbiter` state
/// (fail-closed clamping `Saebyeok` `Off` -> `Enforce`).
pub fn apply_settings_to_live_state(state: &OsBusState, loaded: &OsSettings) {
    let profile = state.guard.lock().unwrap_or_else(|e| e.into_inner()).profile();
    let effective_mode = clamp_guard_mode(profile, loaded.guard_mode);
    {
        let mut guard = state.guard.lock().unwrap_or_else(|e| e.into_inner());
        guard.set_mode(effective_mode);
        if effective_mode == GuardMode::Off {
            let _ = guard.drain_audit_events();
        }
    }
    {
        let mut sel = state.v42.fovea_selector.lock().unwrap_or_else(|e| e.into_inner());
        let mut fcfg = *sel.config();
        fcfg.diff_threshold = loaded.fovea_diff_threshold;
        fcfg.max_tiles = usize::from(loaded.fovea_max_tiles);
        *sel = FoveaTileSelector::new(fcfg);
    }
    {
        let mut snap = state.arbiter.lock().unwrap_or_else(|e| e.into_inner());
        snap.idle_budget = UserIdleBudget::clamped(loaded.reserve_pct, loaded.idle_timeout_secs);
        snap.lease_pinned = loaded.lease_pinned;
        if loaded.lease_pinned && snap.pin_reason.is_empty() {
            snap.pin_reason = "os_settings".to_owned();
        } else if !loaded.lease_pinned && snap.pin_reason == "os_settings" {
            snap.pin_reason.clear();
        }
        snap.cpu_ai_core_pct =
            compute_coupled_idle_tier_plan(snap.idle_budget, default_12gb_preview_input())
                .cpu_ai_core_pct;
    }
    if effective_mode != loaded.guard_mode {
        state.os_settings.lock().unwrap_or_else(|e| e.into_inner()).guard_mode = effective_mode;
    }
}

/// Initialize `state.os_settings` at startup (loading from disk if present, otherwise aligning
/// with CLI `cli_mode` and legacy `idle_budget.json`) and fan out to live subsystems.
pub fn apply_startup_os_settings(state: &OsBusState, profile: GuardProfile, cli_mode: GuardMode) {
    let init = if is_regular_file_nofollow(&state.os_settings_path) {
        load_os_settings_from_path(&state.os_settings_path, profile)
    } else {
        let mut s = OsSettings::default_for_profile(profile);
        s.guard_mode = clamp_guard_mode(profile, cli_mode);
        let snap = state.arbiter.lock().unwrap_or_else(|e| e.into_inner());
        s.reserve_pct = snap.idle_budget.reserve_pct;
        s.idle_timeout_secs = snap.idle_budget.idle_timeout_secs;
        s
    };
    *state.os_settings.lock().unwrap_or_else(|e| e.into_inner()) = init.clone();
    state.v42.models.set_saebyeok_profile(profile == GuardProfile::Saebyeok);
    {
        let mut gm = state.v42.game_mode.lock().unwrap_or_else(|e| e.into_inner());
        gm.active_reserve_pct = init.reserve_pct;
        gm.saved_pre_game_reserve_pct = init.reserve_pct;
    }
    apply_settings_to_live_state(state, &init);
}

/// Reverse-sync `POST /v1/os/guard` changes into `state.os_settings` and `os_settings.json`.
pub fn sync_os_settings_from_guard(state: &OsBusState, mode: GuardMode) {
    let profile = state.guard.lock().unwrap_or_else(|e| e.into_inner()).profile();
    let safe_mode = clamp_guard_mode(profile, mode);
    let next = {
        let mut cur = state.os_settings.lock().unwrap_or_else(|e| e.into_inner());
        cur.guard_mode = safe_mode;
        cur.clone()
    };
    let _ = save_os_settings_atomic(&state.os_settings_path, &next);
}

/// Reverse-sync `POST /v1/os/arbiter` coupled dial / lease-pin changes into `state.os_settings`
/// and `os_settings.json`.
pub fn sync_os_settings_from_arbiter(
    state: &OsBusState,
    idle_updated: bool,
    budget: UserIdleBudget,
    lease_pinned: Option<bool>,
) {
    if !idle_updated && lease_pinned.is_none() {
        return;
    }
    let next = {
        let mut cur = state.os_settings.lock().unwrap_or_else(|e| e.into_inner());
        if idle_updated {
            let safe = budget.sanitized();
            cur.reserve_pct = safe.reserve_pct;
            cur.idle_timeout_secs = safe.idle_timeout_secs;
        }
        if let Some(pinned) = lease_pinned {
            cur.lease_pinned = pinned;
        }
        cur.clone()
    };
    let _ = save_os_settings_atomic(&state.os_settings_path, &next);
}

fn parse_u64_range(val: &JsonValue, min: u64, max: u64, code: &str, msg: &str) -> Result<u64, (u16, String)> {
    val.as_u64().filter(|n| (min..=max).contains(n)).ok_or_else(|| err_resp(422, code, msg))
}

fn parse_bool(val: &JsonValue, code: &str, msg: &str) -> Result<bool, (u16, String)> {
    match val {
        JsonValue::Bool(b) => Ok(*b),
        _ => Err(err_resp(422, code, msg)),
    }
}

fn parse_enum(val: &JsonValue, allowed: &[&str], code: &str, msg: &str) -> Result<String, (u16, String)> {
    val.as_str()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| allowed.contains(&s.as_str()))
        .ok_or_else(|| err_resp(422, code, msg))
}

fn parse_sleep_excluded_apps(val: &JsonValue) -> Result<Vec<String>, (u16, String)> {
    let Some(arr) = val.as_array() else {
        return Err(err_resp(422, "invalid_sleep_excluded_apps", "sleep_excluded_apps must be an array of strings"));
    };
    if arr.len() > cfg::OS_SETTINGS_MAX_SLEEP_EXCLUDED_APPS {
        return Err(err_resp(422, "invalid_sleep_excluded_apps", "sleep_excluded_apps must contain at most 32 entries"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(raw) = item.as_str() else {
            return Err(err_resp(422, "invalid_sleep_excluded_apps", "sleep_excluded_apps entries must be strings"));
        };
        if raw.chars().any(char::is_control) {
            return Err(err_resp(422, "invalid_sleep_excluded_apps", "sleep_excluded_apps entries must not contain control characters"));
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.chars().count() > cfg::OS_SETTINGS_MAX_SLEEP_EXCLUDED_APP_LEN {
            return Err(err_resp(422, "invalid_sleep_excluded_apps", "sleep_excluded_apps entries must be non-empty and <= 64 chars"));
        }
        out.push(trimmed.to_owned());
    }
    Ok(out)
}

/// Parse and validate a partial or full JSON patch against `current` and `profile`.
/// Returns `403 saebyeok_guard_off_forbidden` for `GuardMode::Off` under `Saebyeok`,
/// and `422` for any invalid field name, type, range, or `seat0_human_preempt: false`.
pub fn parse_and_apply_os_settings_patch(
    current: &OsSettings,
    val: &JsonValue,
    profile: GuardProfile,
) -> Result<OsSettings, (u16, String)> {
    let Some(obj) = val.as_object() else {
        return Err(err_resp(400, "expected_object", "JSON object required"));
    };
    let mut next = current.clone();
    for (key, v) in obj {
        match key.as_str() {
            "reserve_pct" => {
                next.reserve_pct = v
                    .as_f64()
                    .filter(|f| f.is_finite() && *f >= cfg::OS_SETTINGS_MIN_RESERVE_PCT && *f <= cfg::OS_SETTINGS_MAX_RESERVE_PCT)
                    .ok_or_else(|| err_resp(422, "invalid_reserve_pct", "reserve_pct must be a finite number in 12.0..=80.0"))?;
            }
            "idle_timeout_secs" => {
                next.idle_timeout_secs = parse_u64_range(
                    v, cfg::OS_SETTINGS_MIN_IDLE_TIMEOUT_SECS, cfg::OS_SETTINGS_MAX_IDLE_TIMEOUT_SECS,
                    "invalid_idle_timeout_secs", "idle_timeout_secs must be an integer in 5..=86400",
                )?;
            }
            "lease_pinned" => {
                next.lease_pinned = parse_bool(v, "invalid_lease_pinned", "lease_pinned must be a boolean")?;
            }
            "power_deepsleep_sec" => {
                next.power_deepsleep_sec = parse_u64_range(
                    v, cfg::OS_SETTINGS_MIN_POWER_DEEPSLEEP_SEC, cfg::OS_SETTINGS_MAX_POWER_DEEPSLEEP_SEC,
                    "invalid_power_deepsleep_sec", "power_deepsleep_sec must be an integer in 30..=86400",
                )?;
            }
            "guard_mode" => {
                let mode = v.as_str().and_then(GuardMode::parse_str).ok_or_else(|| {
                    err_resp(422, "invalid_guard_mode", "guard_mode must be 'off', 'audit', or 'enforce'")
                })?;
                if profile == GuardProfile::Saebyeok && mode == GuardMode::Off {
                    return Err(err_resp(403, "saebyeok_guard_off_forbidden", "GuardMode::Off is forbidden in saebyeok robotics profile"));
                }
                next.guard_mode = mode;
            }
            "max_parallel_workspaces" => {
                next.max_parallel_workspaces = parse_u64_range(
                    v, u64::from(cfg::OS_SETTINGS_MIN_PARALLEL_WORKSPACES), u64::from(cfg::OS_SETTINGS_MAX_PARALLEL_WORKSPACES),
                    "invalid_max_parallel_workspaces", "max_parallel_workspaces must be an integer in 1..=8",
                )? as u8;
            }
            "seat0_human_preempt" => match v {
                JsonValue::Bool(true) => next.seat0_human_preempt = true,
                JsonValue::Bool(false) => {
                    return Err(err_resp(422, "seat0_human_preempt_locked", "seat0_human_preempt invariant is permanently locked to true"));
                }
                _ => return Err(err_resp(422, "invalid_seat0_human_preempt", "seat0_human_preempt must be boolean true")),
            },
            "fovea_diff_threshold" => {
                next.fovea_diff_threshold = parse_u64_range(
                    v, u64::from(cfg::OS_SETTINGS_MIN_FOVEA_DIFF_THRESHOLD), u64::from(cfg::OS_SETTINGS_MAX_FOVEA_DIFF_THRESHOLD),
                    "invalid_fovea_diff_threshold", "fovea_diff_threshold must be an integer in 1..=64",
                )? as u8;
            }
            "fovea_max_tiles" => {
                next.fovea_max_tiles = parse_u64_range(
                    v, u64::from(cfg::OS_SETTINGS_MIN_FOVEA_MAX_TILES), u64::from(cfg::OS_SETTINGS_MAX_FOVEA_MAX_TILES),
                    "invalid_fovea_max_tiles", "fovea_max_tiles must be an integer in 4..=256",
                )? as u16;
            }
            "auto_sleep_enabled" => {
                next.auto_sleep_enabled = parse_bool(v, "invalid_auto_sleep_enabled", "auto_sleep_enabled must be a boolean")?;
            }
            "sleep_tbw_cap_gb" => {
                next.sleep_tbw_cap_gb = parse_u64_range(
                    v, u64::from(cfg::OS_SETTINGS_MIN_SLEEP_TBW_CAP_GB), u64::from(cfg::OS_SETTINGS_MAX_SLEEP_TBW_CAP_GB),
                    "invalid_sleep_tbw_cap_gb", "sleep_tbw_cap_gb must be an integer in 1..=16",
                )? as u8;
            }
            "kv_quant_mode" => {
                next.kv_quant_mode = parse_enum(v, &cfg::OS_SETTINGS_KV_QUANT_MODES, "invalid_kv_quant_mode", "kv_quant_mode must be 'rht_int8' or 'f32'")?;
            }
            "theme_orientation" => {
                next.theme_orientation = parse_enum(v, &cfg::OS_SETTINGS_THEME_ORIENTATIONS, "invalid_theme_orientation", "theme_orientation must be 'landscape' or 'portrait'")?;
            }
            "language" => {
                next.language = parse_enum(v, &cfg::OS_SETTINGS_LANGUAGES, "invalid_language", "language must be 'ko' or 'en'")?;
            }
            "font_scale_pct" => {
                next.font_scale_pct = parse_u64_range(
                    v, u64::from(cfg::OS_SETTINGS_MIN_FONT_SCALE_PCT), u64::from(cfg::OS_SETTINGS_MAX_FONT_SCALE_PCT),
                    "invalid_font_scale_pct", "font_scale_pct must be an integer in 100..=150",
                )? as u16;
            }
            "high_contrast" => {
                next.high_contrast = parse_bool(v, "invalid_high_contrast", "high_contrast must be a boolean")?;
            }
            "reduce_motion" => {
                next.reduce_motion = parse_bool(v, "invalid_reduce_motion", "reduce_motion must be a boolean")?;
            }
            "screen_reader_hints" => {
                next.screen_reader_hints = parse_bool(v, "invalid_screen_reader_hints", "screen_reader_hints must be a boolean")?;
            }
            "keyboard_hints" => {
                next.keyboard_hints = parse_bool(v, "invalid_keyboard_hints", "keyboard_hints must be a boolean")?;
            }
            "ubuntu_a11y_sync" => {
                next.ubuntu_a11y_sync = parse_bool(v, "invalid_ubuntu_a11y_sync", "ubuntu_a11y_sync must be a boolean")?;
            }
            "sleep_excluded_apps" => {
                next.sleep_excluded_apps = parse_sleep_excluded_apps(v)?;
            }
            other => return Err(err_resp(422, "unknown_setting_field", &format!("unrecognized setting field '{other}'"))),
        }
    }
    if let Err(reason) = next.validate_for_profile(profile) {
        if reason == "saebyeok_guard_off_forbidden" {
            return Err(err_resp(403, "saebyeok_guard_off_forbidden", "GuardMode::Off is forbidden in saebyeok robotics profile"));
        }
        return Err(err_resp(422, "invalid_settings", reason));
    }
    Ok(next)
}

fn format_schema_bounds_json() -> String {
    format!(
        "{{\"reserve_pct\":{{\"min\":{:.1},\"max\":{:.1},\"default\":{:.1}}},\"idle_timeout_secs\":{{\"min\":{},\"max\":{},\"default\":{}}},\"power_deepsleep_sec\":{{\"min\":{},\"max\":{},\"default\":{}}},\"guard_mode\":{{\"values\":[\"off\",\"audit\",\"enforce\"],\"saebyeok_off_forbidden\":true}},\"max_parallel_workspaces\":{{\"min\":{},\"max\":{},\"default\":{}}},\"seat0_human_preempt\":{{\"locked\":true,\"value\":true}},\"fovea_diff_threshold\":{{\"min\":{},\"max\":{},\"default\":{}}},\"fovea_max_tiles\":{{\"min\":{},\"max\":{},\"default\":{}}},\"sleep_tbw_cap_gb\":{{\"min\":{},\"max\":{},\"default\":{}}},\"kv_quant_mode\":{{\"values\":[\"rht_int8\",\"f32\"],\"default\":{}}},\"theme_orientation\":{{\"values\":[\"landscape\",\"portrait\"],\"default\":{}}},\"language\":{{\"values\":[\"ko\",\"en\"],\"default\":{}}},\"font_scale_pct\":{{\"min\":{},\"max\":{},\"default\":{}}},\"high_contrast\":{{\"default\":{}}},\"reduce_motion\":{{\"default\":{}}},\"screen_reader_hints\":{{\"default\":{}}},\"keyboard_hints\":{{\"default\":{}}},\"ubuntu_a11y_sync\":{{\"default\":{}}},\"sleep_excluded_apps\":{{\"max_entries\":{},\"max_item_len\":{}}}}}",
        cfg::OS_SETTINGS_MIN_RESERVE_PCT, cfg::OS_SETTINGS_MAX_RESERVE_PCT, cfg::OS_SETTINGS_DEFAULT_RESERVE_PCT,
        cfg::OS_SETTINGS_MIN_IDLE_TIMEOUT_SECS, cfg::OS_SETTINGS_MAX_IDLE_TIMEOUT_SECS, cfg::OS_SETTINGS_DEFAULT_IDLE_TIMEOUT_SECS,
        cfg::OS_SETTINGS_MIN_POWER_DEEPSLEEP_SEC, cfg::OS_SETTINGS_MAX_POWER_DEEPSLEEP_SEC, cfg::OS_SETTINGS_DEFAULT_POWER_DEEPSLEEP_SEC,
        cfg::OS_SETTINGS_MIN_PARALLEL_WORKSPACES, cfg::OS_SETTINGS_MAX_PARALLEL_WORKSPACES, cfg::OS_SETTINGS_DEFAULT_PARALLEL_WORKSPACES,
        cfg::OS_SETTINGS_MIN_FOVEA_DIFF_THRESHOLD, cfg::OS_SETTINGS_MAX_FOVEA_DIFF_THRESHOLD, cfg::OS_SETTINGS_DEFAULT_FOVEA_DIFF_THRESHOLD,
        cfg::OS_SETTINGS_MIN_FOVEA_MAX_TILES, cfg::OS_SETTINGS_MAX_FOVEA_MAX_TILES, cfg::OS_SETTINGS_DEFAULT_FOVEA_MAX_TILES,
        cfg::OS_SETTINGS_MIN_SLEEP_TBW_CAP_GB, cfg::OS_SETTINGS_MAX_SLEEP_TBW_CAP_GB, cfg::OS_SETTINGS_DEFAULT_SLEEP_TBW_CAP_GB,
        json_escape_str(cfg::OS_SETTINGS_DEFAULT_KV_QUANT_MODE),
        json_escape_str(cfg::OS_SETTINGS_DEFAULT_THEME_ORIENTATION),
        json_escape_str(cfg::OS_SETTINGS_DEFAULT_LANGUAGE),
        cfg::OS_SETTINGS_MIN_FONT_SCALE_PCT, cfg::OS_SETTINGS_MAX_FONT_SCALE_PCT, cfg::OS_SETTINGS_DEFAULT_FONT_SCALE_PCT,
        cfg::OS_SETTINGS_DEFAULT_HIGH_CONTRAST, cfg::OS_SETTINGS_DEFAULT_REDUCE_MOTION,
        cfg::OS_SETTINGS_DEFAULT_SCREEN_READER_HINTS, cfg::OS_SETTINGS_DEFAULT_KEYBOARD_HINTS,
        cfg::OS_SETTINGS_DEFAULT_UBUNTU_A11Y_SYNC,
        cfg::OS_SETTINGS_MAX_SLEEP_EXCLUDED_APPS, cfg::OS_SETTINGS_MAX_SLEEP_EXCLUDED_APP_LEN,
    )
}

fn format_settings_envelope_json(state: &OsBusState) -> String {
    let settings = state.os_settings.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (profile_str, guard_mode_str, audit_count) = {
        let g = state.guard.lock().unwrap_or_else(|e| e.into_inner());
        (g.profile().as_str(), g.mode().as_str(), g.audit_count())
    };
    let arbiter_json = {
        let snap = state.arbiter.lock().unwrap_or_else(|e| e.into_inner());
        let coupled = format_coupled_idle_telemetry_fields(snap.idle_budget);
        format!(
            "{{\"lease_pinned\":{},\"lease_ttl_ms\":{},\"seat0_human_active\":{},\"rt_robot_active\":{},\"hard_floor_active\":{},\"policy_override_active\":{},\"cpu_ai_core_pct\":{},\"pin_reason\":{}{}}}",
            snap.lease_pinned, snap.lease_ttl_ms, snap.seat0_human_active, snap.rt_robot_active,
            snap.hard_floor_active, snap.policy_override_active, snap.cpu_ai_core_pct,
            json_escape_str(&snap.pin_reason), coupled,
        )
    };
    let workspaces_count = state.workspaces.lock().unwrap_or_else(|e| e.into_inner()).workspace_count();
    let ports_count = state.ports.lock().unwrap_or_else(|e| e.into_inner()).scan_ports().len();
    let v42_get = |r: &str| handle_os_bus_v42_route(&state.v42, "GET", r, "").map_or_else(|| "{}".to_owned(), |(_, b)| b);
    format!(
        "{{\"settings\":{},\"profile\":{},\"schema_bounds\":{},\"live\":{{\"arbiter\":{},\"guard\":{{\"mode\":{},\"profile\":{},\"audit_count\":{}}},\"workspaces_count\":{},\"ports_count\":{},\"kv_hub\":{},\"fovea\":{},\"tier3\":{}}}}}",
        format_os_settings_json(&settings), json_escape_str(profile_str), format_schema_bounds_json(),
        arbiter_json, json_escape_str(guard_mode_str), json_escape_str(profile_str), audit_count,
        workspaces_count, ports_count, v42_get("/v1/os/kv-hub"), v42_get("/v1/os/vision/fovea"), v42_get("/v1/os/tier3"),
    )
}

fn persist_and_fan_out_settings(state: &OsBusState, next: OsSettings) -> Result<(u16, String), (u16, String)> {
    if let Some(ref sock) = state.gate_approve_sock {
        if let Ok(mut cli) = GateSocketClient::connect_approve(sock, Duration::from_secs(2)) {
            if let Err(err) = cli.os_guard_set(next.guard_mode) {
                return Err(err_resp(502, "gate_guard_sync_failed", &err));
            }
        }
    }
    if let Err(err) = save_os_settings_atomic(&state.os_settings_path, &next) {
        return Err(err_resp(500, "settings_save_failed", &err));
    }
    {
        let mut idle_map = BTreeMap::new();
        idle_map.insert("reserve_pct".to_owned(), JsonValue::Float(next.reserve_pct));
        idle_map.insert("idle_timeout_secs".to_owned(), JsonValue::Int(next.idle_timeout_secs as i64));
        let mut next_budget = state.arbiter.lock().unwrap_or_else(|e| e.into_inner()).idle_budget;
        let _ = sync_coupled_idle_post_to_path(&JsonValue::Object(idle_map), &mut next_budget, &state.idle_budget_path)?;
    }
    *state.os_settings.lock().unwrap_or_else(|e| e.into_inner()) = next.clone();
    apply_settings_to_live_state(state, &next);
    Ok((200, format_settings_envelope_json(state)))
}

/// Dispatch `/v1/os/settings` (`GET`/`POST`/`PATCH`) and `/v1/os/settings/reset` (`POST`).
#[must_use]
pub fn handle_os_settings_route(state: &OsBusState, method: &str, route: &str, body: &str) -> Option<(u16, String)> {
    match route {
        "/v1/os/settings" => match method {
            "GET" => Some((200, format_settings_envelope_json(state))),
            "POST" | "PATCH" => {
                let val = match parse_json(body) {
                    Ok(v) if v.as_object().is_some() => v,
                    Ok(_) => return Some(err_resp(400, "expected_object", "JSON object required")),
                    Err(e) => return Some(err_resp(400, "invalid_json", &format!("malformed JSON: {e}"))),
                };
                let profile = state.guard.lock().unwrap_or_else(|e| e.into_inner()).profile();
                let current = state.os_settings.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let next = match parse_and_apply_os_settings_patch(&current, &val, profile) {
                    Ok(s) => s,
                    Err(e) => return Some(e),
                };
                let resp = match persist_and_fan_out_settings(state, next) { Ok(r) | Err(r) => r };
                if resp.0 == 200 {
                    state.v42.events.push("info", "settings", "OS 설정 저장 및 실시간 반영 완료", "설정 초기화 버튼으로 기본값으로 되돌릴 수 있습니다.");
                }
                Some(resp)
            }
            _ => Some(err_resp(405, "method_not_allowed", "expected GET, POST, or PATCH")),
        },
        "/v1/os/settings/reset" => {
            if method != "POST" {
                return Some(err_resp(405, "method_not_allowed", "expected POST"));
            }
            let profile = state.guard.lock().unwrap_or_else(|e| e.into_inner()).profile();
            let defaults = OsSettings::default_for_profile(profile);
            let resp = match persist_and_fan_out_settings(state, defaults) { Ok(r) | Err(r) => r };
            if resp.0 == 200 {
                state.v42.events.push("info", "settings", "OS 설정 기본값 복원 완료", "필요한 항목을 조정한 뒤 저장할 수 있습니다.");
            }
            Some(resp)
        }
        "/v1/os/game-mode" => Some(handle_os_game_mode_route(state, method, body)),
        _ => None,
    }
}

/// Returns `true` for loopback static Web Console paths (`/`, `/ui`, `/ui/*`, and root asset aliases).
#[must_use]
pub fn is_ui_console_path(path: &str) -> bool {
    let clean = path.split_once('?').map_or(path, |(p, _)| p);
    clean == "/"
        || clean == "/ui"
        || clean.starts_with("/ui/")
        || matches!(
            clean,
            "/styles.css" | "/app.js" | "/models.js" | "/console_ext.js" | "/fs_picker.js" | "/a11y_i18n.js" | "/comp_pip.js" | "/logo.png" | "/fonts/PretendardVariable.woff2" | "/fonts/JetBrainsMono-Regular.woff2"
        )
}

fn ui_console_dir_candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(3);
    if let Some(env_dir) = std::env::var_os("DAEHAN_UI_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(env_dir));
    }
    dirs.push(PathBuf::from("ui").join("os-console"));
    dirs.push(PathBuf::from("/usr/share/daehan/ui/os-console"));
    dirs
}

fn resolve_ui_asset_path(is_logo: bool, rel: &str) -> Option<PathBuf> {
    if is_logo {
        let repo_logo = PathBuf::from("branding").join("png").join("daehan-logo-256.png");
        if is_regular_file_nofollow(&repo_logo) {
            return Some(repo_logo);
        }
        if let Some(found) = ui_console_dir_candidates()
            .into_iter()
            .map(|d| d.join("logo.png"))
            .find(|p| is_regular_file_nofollow(p))
        {
            return Some(found);
        }
        let sys_logo = PathBuf::from("/usr/share/daehan/branding/png/daehan-logo-256.png");
        return is_regular_file_nofollow(&sys_logo).then_some(sys_logo);
    }
    ui_console_dir_candidates()
        .into_iter()
        .map(|d| d.join(rel))
        .find(|p| is_regular_file_nofollow(p))
}

/// Serve the fixed static allowlist for the loopback DAEHAN OS Control Console.
/// Rejects path traversal (`..`, `%2e`, arbitrary paths) and symlinks (`symlink_metadata`);
/// returns `405` on non-GET/HEAD.
#[must_use]
pub fn handle_ui_console_request(method: &str, path: &str) -> Option<(u16, &'static str, &'static str, Vec<u8>)> {
    let clean = path.split_once('?').map_or(path, |(p, _)| p);
    if clean.contains("..") || clean.contains('\\') || clean.to_ascii_lowercase().contains("%2e") {
        return None;
    }
    let (is_logo, rel, content_type, cache_control) = match clean {
        "/" | "/ui" | "/ui/" => (false, "index.html", "text/html; charset=utf-8", "no-store"),
        "/ui/styles.css" | "/styles.css" => (false, "styles.css", "text/css; charset=utf-8", "no-store"),
        "/ui/app.js" | "/app.js" => (false, "app.js", "application/javascript; charset=utf-8", "no-store"),
        "/ui/models.js" | "/models.js" => (false, "models.js", "application/javascript; charset=utf-8", "no-store"),
        "/ui/console_ext.js" | "/console_ext.js" => (false, "console_ext.js", "application/javascript; charset=utf-8", "no-store"),
        "/ui/fs_picker.js" | "/fs_picker.js" => (false, "fs_picker.js", "application/javascript; charset=utf-8", "no-store"),
        "/ui/a11y_i18n.js" | "/a11y_i18n.js" => (false, "a11y_i18n.js", "application/javascript; charset=utf-8", "no-store"),
        "/ui/comp_pip.js" | "/comp_pip.js" => (false, "comp_pip.js", "application/javascript; charset=utf-8", "no-store"),
        "/ui/fonts/PretendardVariable.woff2" | "/fonts/PretendardVariable.woff2" => {
            (false, "fonts/PretendardVariable.woff2", "font/woff2", "public, max-age=86400")
        }
        "/ui/fonts/JetBrainsMono-Regular.woff2" | "/fonts/JetBrainsMono-Regular.woff2" => {
            (false, "fonts/JetBrainsMono-Regular.woff2", "font/woff2", "public, max-age=86400")
        }
        "/ui/logo.png" | "/logo.png" => (true, "branding/png/daehan-logo-256.png", "image/png", "public, max-age=86400"),
        _ => return None,
    };
    if method != "GET" && method != "HEAD" {
        return Some(ui_json_err(405, "method_not_allowed", "expected GET or HEAD"));
    }
    let Some(resolved) = resolve_ui_asset_path(is_logo, rel) else {
        return Some(ui_json_err(404, "ui_asset_not_found", "requested UI console asset not found"));
    };
    if !is_regular_file_nofollow(&resolved) {
        return Some(ui_json_err(404, "ui_asset_not_found", "requested UI console asset not found"));
    }
    let Ok(bytes) = std::fs::read(&resolved) else {
        return Some(ui_json_err(404, "ui_asset_unreadable", "requested UI console asset unreadable"));
    };
    Some((200, content_type, cache_control, if method == "HEAD" { Vec::new() } else { bytes }))
}

/// Write a binary-safe HTTP/1.1 static asset response with exact `Content-Type`,
/// `Cache-Control`, and `Content-Length`.
pub fn write_http_static_response(
    stream: &mut TcpStream,
    status_code: u16,
    content_type: &str,
    cache_control: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let status_text = os_http_status_text(status_code);
    let header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\n\
         Content-Type: {content_type}\r\n\
         Cache-Control: {cache_control}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         X-Daehan-Server: daehanctl\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()
}
