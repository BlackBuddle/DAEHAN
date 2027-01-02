#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Bounded OS Event Log (`GET /v1/os/events`, max `64` entries, `0` secrets) and
//! 1-Click Game Mode shortcut (`GET`/`POST /v1/os/game-mode`) with automatic
//! `saved_pre_game_reserve_pct` persistence into `idle_budget.json` & `OsArbiterSnapshot`.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use daehan_core::{
    compute_coupled_idle_tier_plan, json_escape_str, parse_json, JsonValue, UserIdleBudget,
    MAX_USER_RESERVE_PCT, MIN_USER_RESERVE_PCT,
};

use crate::os_bus_http::OsBusState;
use crate::os_bus_http_v42::{
    default_12gb_preview_input, idle_budget_file_path, load_user_idle_budget_from_path,
    sync_coupled_idle_post_to_path, OsBusV42State,
};
use crate::os_settings_http::sync_os_settings_from_arbiter;

/// Hard ring capacity for `/v1/os/events` (`0` unbounded growth).
pub const MAX_OS_EVENT_ENTRIES: usize = 64;
const GAME_MODE_RESERVE_PCT: f64 = MAX_USER_RESERVE_PCT;
const DEFAULT_RESTORE_RESERVE_PCT: f64 = MIN_USER_RESERVE_PCT;
const MAX_EVENT_FIELD_CHARS: usize = 320;

/// Single bounded OS event record returned by `GET /v1/os/events`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsEventEntry {
    pub seq: u64,
    pub ts_unix_s: u64,
    pub level: String,
    pub category: String,
    pub message_ko: String,
    pub recovery_hint_ko: String,
}

/// Thread-safe bounded ring buffer (`max 64` entries, `0` secrets) for `/v1/os/events`.
pub struct OsEventLog {
    entries: Mutex<VecDeque<OsEventEntry>>,
    next_seq: AtomicU64,
}

impl Default for OsEventLog {
    fn default() -> Self { Self::new() }
}

impl OsEventLog {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(VecDeque::with_capacity(MAX_OS_EVENT_ENTRIES)),
            next_seq: AtomicU64::new(1),
        }
    }

    /// Append a sanitized Korean OS event into the bounded `64`-entry ring buffer.
    pub fn push(&self, level: &str, category: &str, message_ko: impl AsRef<str>, recovery_hint_ko: impl AsRef<str>) -> u64 {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let ts_unix_s = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let entry = OsEventEntry {
            seq, ts_unix_s,
            level: sanitize_tag(level, "info"),
            category: sanitize_tag(category, "system"),
            message_ko: sanitize_text(message_ko.as_ref()),
            recovery_hint_ko: sanitize_text(recovery_hint_ko.as_ref()),
        };
        let mut ring = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        while ring.len() >= MAX_OS_EVENT_ENTRIES { ring.pop_front(); }
        ring.push_back(entry);
        seq
    }

    /// Snapshot stored events, optionally filtered to entries with `seq > since_seq`.
    #[must_use]
    pub fn snapshot(&self, since_seq: Option<u64>) -> Vec<OsEventEntry> {
        let ring = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        match since_seq {
            Some(since) => ring.iter().filter(|e| e.seq > since).cloned().collect(),
            None => ring.iter().cloned().collect(),
        }
    }

    /// Format `{"events":[...],"count":N}` JSON payload.
    #[must_use]
    pub fn format_json(&self, since_seq: Option<u64>) -> String {
        let items: Vec<String> = self.snapshot(since_seq).iter().map(|e| {
            format!(
                "{{\"seq\":{},\"ts_unix_s\":{},\"level\":{},\"category\":{},\"message_ko\":{},\"recovery_hint_ko\":{}}}",
                e.seq, e.ts_unix_s, json_escape_str(&e.level), json_escape_str(&e.category),
                json_escape_str(&e.message_ko), json_escape_str(&e.recovery_hint_ko),
            )
        }).collect();
        format!("{{\"events\":[{}],\"count\":{}}}", items.join(","), items.len())
    }
}

/// Runtime state for the 1-Click Game Mode shortcut (`GET`/`POST /v1/os/game-mode`).
#[derive(Debug, Clone, PartialEq)]
pub struct GameModeState {
    pub enabled: bool,
    pub active_reserve_pct: f64,
    pub saved_pre_game_reserve_pct: f64,
}

impl Default for GameModeState {
    fn default() -> Self {
        Self {
            enabled: false,
            active_reserve_pct: DEFAULT_RESTORE_RESERVE_PCT,
            saved_pre_game_reserve_pct: DEFAULT_RESTORE_RESERVE_PCT,
        }
    }
}

fn sanitize_tag(raw: &str, fallback: &str) -> String {
    let s: String = raw.trim().chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-')).take(32).collect::<String>().to_ascii_lowercase();
    if s.is_empty() { fallback.to_owned() } else { s }
}

fn sanitize_text(raw: &str) -> String {
    raw.chars().filter(|&c| !c.is_control() || c == ' ').take(MAX_EVENT_FIELD_CHARS).collect::<String>().trim().to_owned()
}

fn err_resp(code: u16, err_code: &str, msg: &str) -> (u16, String) {
    (code, format!("{{\"error\":{{\"code\":{},\"message\":{}}}}}", json_escape_str(err_code), json_escape_str(msg)))
}

fn clamp_reserve(pct: f64) -> f64 {
    if pct.is_finite() { pct.clamp(MIN_USER_RESERVE_PCT, MAX_USER_RESERVE_PCT) } else { DEFAULT_RESTORE_RESERVE_PCT }
}

fn format_game_mode_json(enabled: bool, active_reserve_pct: f64, saved_pre_game_reserve_pct: f64) -> String {
    format!(
        "{{\"enabled\":{},\"active_reserve_pct\":{:.1},\"saved_pre_game_reserve_pct\":{:.1}}}",
        enabled, clamp_reserve(active_reserve_pct), clamp_reserve(saved_pre_game_reserve_pct),
    )
}

fn parse_enabled_body(body: &str) -> Result<bool, (u16, String)> {
    let val = parse_json(body).map_err(|e| err_resp(400, "invalid_json", &format!("malformed JSON: {e}")))?;
    if val.as_object().is_none() { return Err(err_resp(400, "expected_object", "JSON object required")); }
    match val.get("enabled") {
        Some(JsonValue::Bool(b)) => Ok(*b),
        _ => Err(err_resp(422, "invalid_enabled", "boolean field 'enabled' is required")),
    }
}

fn apply_game_mode_transition(
    gm: &mut GameModeState,
    budget: &mut UserIdleBudget,
    enabled: bool,
    budget_path: &Path,
) -> Result<(f64, f64), (u16, String)> {
    let target = if enabled {
        if !gm.enabled { gm.saved_pre_game_reserve_pct = clamp_reserve(budget.reserve_pct); }
        gm.enabled = true;
        GAME_MODE_RESERVE_PCT
    } else {
        gm.enabled = false;
        clamp_reserve(gm.saved_pre_game_reserve_pct)
    };
    let mut patch = BTreeMap::new();
    patch.insert("reserve_pct".to_owned(), JsonValue::Float(target));
    sync_coupled_idle_post_to_path(&JsonValue::Object(patch), budget, budget_path)?;
    gm.active_reserve_pct = target;
    Ok((target, gm.saved_pre_game_reserve_pct))
}

fn push_game_mode_event(events: &OsEventLog, enabled: bool, target_reserve: f64, saved_pct: f64) {
    if enabled {
        events.push("info", "game_mode", format!("게임 모드 활성화: VRAM 80.0% 확보 (이전 {:.1}% 저장)", saved_pct), "게임 종료 후 게임 모드를 해제하면 이전 예약 비율로 자동 복원됩니다.");
    } else {
        events.push("info", "game_mode", format!("게임 모드 해제: 예약 비율 {:.1}%로 복원", target_reserve), "필요 시 게임 모드를 다시 활성화하여 VRAM 80%를 즉시 확보할 수 있습니다.");
    }
}

/// Dispatch `GET /v1/os/events`.
#[must_use]
pub fn handle_os_events_route(events: &OsEventLog, method: &str, query: &str) -> (u16, String) {
    if method != "GET" { return err_resp(405, "method_not_allowed", "expected GET"); }
    let since = query.split('&').find_map(|p| p.split_once('=').filter(|(k, _)| *k == "since").and_then(|(_, v)| v.parse::<u64>().ok()));
    (200, events.format_json(since))
}

/// Dispatch `GET`/`POST /v1/os/game-mode` with full [`OsBusState`] synchronization
/// (`idle_budget.json`, `OsArbiterSnapshot`, `os_settings.json`, and `OsEventLog`).
#[must_use]
pub fn handle_os_game_mode_route(state: &OsBusState, method: &str, body: &str) -> (u16, String) {
    match method {
        "GET" => {
            let live_reserve = clamp_reserve(state.arbiter.lock().unwrap_or_else(|e| e.into_inner()).idle_budget.reserve_pct);
            let mut gm = state.v42.game_mode.lock().unwrap_or_else(|e| e.into_inner());
            gm.active_reserve_pct = live_reserve;
            (200, format_game_mode_json(gm.enabled, gm.active_reserve_pct, gm.saved_pre_game_reserve_pct))
        }
        "POST" => {
            let enabled = match parse_enabled_body(body) { Ok(b) => b, Err(e) => return e };
            let (target, saved, next_budget) = {
                let mut gm = state.v42.game_mode.lock().unwrap_or_else(|e| e.into_inner());
                let mut snap = state.arbiter.lock().unwrap_or_else(|e| e.into_inner());
                let mut next_budget = snap.idle_budget;
                let (target, saved) = match apply_game_mode_transition(&mut gm, &mut next_budget, enabled, &state.idle_budget_path) {
                    Ok(v) => v,
                    Err(e) => return e,
                };
                snap.idle_budget = next_budget;
                snap.cpu_ai_core_pct = compute_coupled_idle_tier_plan(snap.idle_budget, default_12gb_preview_input()).cpu_ai_core_pct;
                (target, saved, next_budget)
            };
            sync_os_settings_from_arbiter(state, true, next_budget, None);
            push_game_mode_event(&state.v42.events, enabled, target, saved);
            (200, format_game_mode_json(enabled, target, saved))
        }
        _ => err_resp(405, "method_not_allowed", "expected GET or POST"),
    }
}

/// Fallback `/v1/os/game-mode` dispatcher when invoked directly on [`OsBusV42State`].
#[must_use]
pub fn handle_os_game_mode_v42_only(state: &OsBusV42State, method: &str, body: &str) -> (u16, String) {
    let budget_path = idle_budget_file_path();
    match method {
        "GET" => {
            let gm = state.game_mode.lock().unwrap_or_else(|e| e.into_inner());
            (200, format_game_mode_json(gm.enabled, gm.active_reserve_pct, gm.saved_pre_game_reserve_pct))
        }
        "POST" => {
            let enabled = match parse_enabled_body(body) { Ok(b) => b, Err(e) => return e };
            let (target, saved) = {
                let mut gm = state.game_mode.lock().unwrap_or_else(|e| e.into_inner());
                let mut budget = load_user_idle_budget_from_path(&budget_path);
                match apply_game_mode_transition(&mut gm, &mut budget, enabled, &budget_path) {
                    Ok(v) => v,
                    Err(e) => return e,
                }
            };
            push_game_mode_event(&state.events, enabled, target, saved);
            (200, format_game_mode_json(enabled, target, saved))
        }
        _ => err_resp(405, "method_not_allowed", "expected GET or POST"),
    }
}
