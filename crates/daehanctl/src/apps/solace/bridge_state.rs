// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Solace bridge runtime state, request JSON parsers, and wire JSON serializers
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::env;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use daehan_contract::{sha256, to_hex_lower, BoundedGuiOp};
use daehan_core::{json_escape_str, parse_json, JsonValue};
use daehan_gate::{fill_os_random, load_hmac_key_file_strict};

use super::contract::{
    MonitorRect, SolaceActionIntent, SolaceActionPlan, SolaceApproveRequest, SolaceApproveResponse,
    SolaceCancelResponse, SolaceDesktopExecOp, SolaceElementRef, SolaceMode, SolaceMotionProfile,
    SolaceOverlayOp, SolacePlanRequest, SolacePlanResponse, SolaceRollbackResponse,
    SolaceStatusResponse, SOLACE_MAX_ELEMENTS, SOLACE_MAX_MONITORS, SOLACE_REDACTED_MASK,
};
use super::fast_lane::FastLaneMemory;
use super::session_fsm::SolaceSessionFsm;
use super::vlm_bridge::PreparedVlmImage;

/// TTL (`8 s`) for `POST /v1/solace/prewarm` prepared VLM image cache entries.
pub const SOLACE_PREWARM_TTL_SECS: u64 = 8;

/// Cached prewarmed VLM frame keyed by `screen_luma_hash`.
#[derive(Debug, Clone)]
pub struct PrewarmCacheEntry {
    pub screen_luma_hash: u64,
    pub prepared: PreparedVlmImage,
    pub cached_at: Instant,
}

/// Shared per-server state for `/v1/solace/*` routes inside `daehanctl serve-openai`.
pub struct SolaceBridgeState {
    pub(crate) fsm: Mutex<SolaceSessionFsm>,
    pub(crate) fast_lane_mem: Mutex<FastLaneMemory>,
    pub(crate) prewarm_cache: Mutex<Option<PrewarmCacheEntry>>,
    pub(crate) active_cancel_flag: Mutex<Option<Arc<AtomicBool>>>,
    pub(crate) cancel_epoch: AtomicU64,
    pub(crate) mono_baseline: Instant,
    pub(crate) gate_agent_sock: Option<PathBuf>,
    pub(crate) hmac_key_file: Option<PathBuf>,
    pub(crate) prefer_sim: bool,
    pub(crate) nonce_seq: AtomicU64,
    pub(crate) plan_seq: AtomicU64,
    pub(crate) last_decode_tok_s_bits: AtomicU64,
    pub(crate) last_ttft_ms_bits: AtomicU64,
}

impl SolaceBridgeState {
    #[must_use]
    pub fn new(
        gate_agent_sock: Option<PathBuf>,
        hmac_key_file: Option<PathBuf>,
        prefer_sim: bool,
    ) -> Self {
        Self {
            fsm: Mutex::new(SolaceSessionFsm::new()),
            fast_lane_mem: Mutex::new(FastLaneMemory::default()),
            prewarm_cache: Mutex::new(None),
            active_cancel_flag: Mutex::new(None),
            cancel_epoch: AtomicU64::new(1),
            mono_baseline: Instant::now(),
            gate_agent_sock,
            hmac_key_file,
            prefer_sim,
            nonce_seq: AtomicU64::new(1),
            plan_seq: AtomicU64::new(1),
            last_decode_tok_s_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_ttft_ms_bits: AtomicU64::new(0.0_f64.to_bits()),
        }
    }

    pub fn store_prewarm(&self, screen_luma_hash: u64, prepared: PreparedVlmImage) {
        if let Ok(mut g) = self.prewarm_cache.lock() {
            *g = Some(PrewarmCacheEntry {
                screen_luma_hash,
                prepared,
                cached_at: Instant::now(),
            });
        }
    }

    #[must_use]
    pub fn take_valid_prewarm(&self, screen_luma_hash: Option<u64>) -> Option<PreparedVlmImage> {
        let want = screen_luma_hash?;
        let mut g = self.prewarm_cache.lock().ok()?;
        let entry = g.as_ref()?;
        if entry.screen_luma_hash == want
            && entry.cached_at.elapsed().as_secs() < SOLACE_PREWARM_TTL_SECS
        {
            Some(entry.prepared.clone())
        } else {
            if entry.cached_at.elapsed().as_secs() >= SOLACE_PREWARM_TTL_SECS {
                *g = None;
            }
            None
        }
    }

    pub fn record_infer_telemetry(&self, ttft_ms: f64, decode_tok_s: f64) {
        let safe_ttft = if ttft_ms.is_finite() && ttft_ms >= 0.0 { ttft_ms } else { 0.0 };
        let safe_tps = if decode_tok_s.is_finite() && decode_tok_s >= 0.0 { decode_tok_s } else { 0.0 };
        self.last_ttft_ms_bits.store(safe_ttft.to_bits(), Ordering::Release);
        self.last_decode_tok_s_bits.store(safe_tps.to_bits(), Ordering::Release);
    }

    #[must_use]
    pub fn last_decode_tok_s(&self) -> f32 {
        let v = f64::from_bits(self.last_decode_tok_s_bits.load(Ordering::Acquire));
        if v.is_finite() && v >= 0.0 { v as f32 } else { 0.0 }
    }

    #[must_use]
    pub fn last_ttft_ms(&self) -> f64 {
        let v = f64::from_bits(self.last_ttft_ms_bits.load(Ordering::Acquire));
        if v.is_finite() && v >= 0.0 { v } else { 0.0 }
    }

    pub(crate) fn mono_now_ms(&self) -> u64 {
        (self.mono_baseline.elapsed().as_millis() as u64).max(1)
    }

    pub(crate) fn trigger_active_cancel(&self) {
        self.cancel_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(g) = self.active_cancel_flag.lock() {
            if let Some(flag) = g.as_ref() {
                flag.store(true, Ordering::Release);
            }
        }
    }

    pub(crate) fn next_challenge_nonce(&self, plan_sha256: &[u8; 32], now_mono_ms: u64) -> [u8; 16] {
        let seq = self.nonce_seq.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let mut os_rand = [0u8; 16];
        let _ = fill_os_random(&mut os_rand);
        let mut preimage = Vec::with_capacity(80);
        preimage.extend_from_slice(b"DHSOLACENONCE02");
        preimage.extend_from_slice(&os_rand);
        preimage.extend_from_slice(plan_sha256);
        preimage.extend_from_slice(&now_mono_ms.to_le_bytes());
        preimage.extend_from_slice(&seq.to_le_bytes());
        preimage.extend_from_slice(&pid.to_le_bytes());
        let digest = sha256(&preimage);
        let mut nonce = [0u8; 16];
        nonce.copy_from_slice(&digest[..16]);
        nonce
    }

    pub(crate) fn load_operator_hmac_key(&self) -> Result<[u8; 32], String> {
        let candidate = if let Some(ref explicit) = self.hmac_key_file {
            explicit.clone()
        } else {
            default_operator_hmac_key_path()
                .ok_or_else(|| "operator HMAC key path could not be resolved".to_owned())?
        };
        read_hmac_key_file(&candidate)
    }
}

fn default_operator_hmac_key_path() -> Option<PathBuf> {
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    Some(PathBuf::from(home).join(".config").join("daehan").join("gate_hmac.key"))
}

fn read_hmac_key_file(path: &Path) -> Result<[u8; 32], String> {
    load_hmac_key_file_strict(path)
}

pub(crate) fn parse_plan_request_with_sim(
    body: &str,
    prefer_sim: bool,
) -> Result<SolacePlanRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON request: {e}"))?;
    let session_id = root
        .get("session_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("solace-default")
        .to_owned();
    let goal = root
        .get("goal")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "missing 'goal' string in /v1/solace/plan request".to_owned())?
        .to_owned();
    let mode = root
        .get("mode")
        .and_then(JsonValue::as_str)
        .map(|s| {
            SolaceMode::parse_str(s)
                .ok_or_else(|| format!("invalid mode '{s}' (expected GuideOnly|CoPilot|Autonomous)"))
        })
        .transpose()?
        .unwrap_or(SolaceMode::GuideOnly);
    let motion_profile = root
        .get("motion_profile")
        .and_then(JsonValue::as_str)
        .map(|s| {
            SolaceMotionProfile::parse_str(s).ok_or_else(|| {
                format!("invalid motion_profile '{s}' (expected natural|fast|instant)")
            })
        })
        .transpose()?
        .unwrap_or(SolaceMotionProfile::Natural);

    let mut monitors = Vec::new();
    if let Some(arr) = root.get("monitors").and_then(JsonValue::as_array) {
        for m in arr.iter().take(SOLACE_MAX_MONITORS) {
            monitors.push(MonitorRect {
                name: m.get("name").and_then(JsonValue::as_str).unwrap_or("monitor").to_owned(),
                x: m.get("x").and_then(JsonValue::as_i64).unwrap_or(0) as i32,
                y: m.get("y").and_then(JsonValue::as_i64).unwrap_or(0) as i32,
                width: m.get("width").and_then(JsonValue::as_u64).unwrap_or(0) as u32,
                height: m.get("height").and_then(JsonValue::as_u64).unwrap_or(0) as u32,
                is_primary: matches!(m.get("is_primary"), Some(JsonValue::Bool(true))),
            });
        }
    }
    if monitors.is_empty() && prefer_sim {
        monitors = MonitorRect::reference_dual().to_vec();
    }

    let mut elements = Vec::new();
    if let Some(arr) = root.get("elements").and_then(JsonValue::as_array) {
        if arr.len() > SOLACE_MAX_ELEMENTS {
            return Err(format!(
                "elements count {} exceeds SOLACE_MAX_ELEMENTS ({SOLACE_MAX_ELEMENTS})",
                arr.len()
            ));
        }
        for el in arr {
            let raw_mark = el.get("mark_id").and_then(JsonValue::as_u64).unwrap_or(0);
            let mark_id = u8::try_from(raw_mark).map_err(|_| {
                format!("invalid element mark_id {raw_mark} (must fit in u8 0..=255)")
            })?;
            elements.push(SolaceElementRef {
                mark_id,
                app_name: el.get("app_name").and_then(JsonValue::as_str).unwrap_or("").to_owned(),
                role: el.get("role").and_then(JsonValue::as_str).unwrap_or("").to_owned(),
                label: el.get("label").and_then(JsonValue::as_str).unwrap_or("").to_owned(),
                bounds: parse_i32_arr4(el.get("bounds")).unwrap_or([0, 0, 0, 0]),
                focused: matches!(el.get("focused"), Some(JsonValue::Bool(true))),
                enabled: !matches!(el.get("enabled"), Some(JsonValue::Bool(false))),
                is_password: matches!(el.get("is_password"), Some(JsonValue::Bool(true))),
                tainted: matches!(el.get("tainted"), Some(JsonValue::Bool(true))),
            });
        }
    }

    let screen_image = match root.get("screen_image") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() { None } else { Some(trimmed.to_owned()) }
        }
        Some(_) => return Err("field 'screen_image' must be a string or null".to_owned()),
    };
    let screen_monitor = match root.get("screen_monitor") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let raw_idx = v
                .as_u64()
                .ok_or_else(|| "field 'screen_monitor' must be a non-negative integer".to_owned())?;
            let idx = usize::try_from(raw_idx)
                .map_err(|_| "field 'screen_monitor' index overflow".to_owned())?;
            Some(idx)
        }
    };

    let cursor_pos_px = parse_i32_arr2(root.get("cursor_pos_px"));
    let screen_luma_hash = root.get("screen_luma_hash").and_then(JsonValue::as_u64);
    let previous_goal = root
        .get("previous_goal")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);

    Ok(SolacePlanRequest {
        session_id,
        goal,
        mode,
        motion_profile,
        monitors,
        elements,
        solace_window_bounds: parse_i32_arr4(root.get("solace_window_bounds")),
        screen_image,
        screen_monitor,
        cursor_pos_px,
        screen_luma_hash,
        previous_goal,
    })
}

fn parse_i32_arr2(v: Option<&JsonValue>) -> Option<[i32; 2]> {
    let arr = v?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    Some([arr[0].as_i64()? as i32, arr[1].as_i64()? as i32])
}

fn parse_i32_arr4(v: Option<&JsonValue>) -> Option<[i32; 4]> {
    let arr = v?.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    Some([
        arr[0].as_i64()? as i32,
        arr[1].as_i64()? as i32,
        arr[2].as_i64()? as i32,
        arr[3].as_i64()? as i32,
    ])
}

pub(crate) fn parse_approve_request(body: &str) -> Result<SolaceApproveRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON request: {e}"))?;
    let session_id = root
        .get("session_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "missing 'session_id'".to_owned())?
        .to_owned();
    let nonce_hex = root
        .get("nonce_hex")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "missing 'nonce_hex'".to_owned())?
        .to_owned();
    let action_digest_hex = root
        .get("action_digest_hex")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "missing 'action_digest_hex'".to_owned())?
        .to_owned();
    let spoken_code = root
        .get("spoken_code")
        .and_then(JsonValue::as_u64)
        .and_then(|v| u8::try_from(v).ok());
    let spoken_transcript = root
        .get("spoken_transcript")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let provided_hmac_hex = match root.get("provided_hmac_hex").and_then(JsonValue::as_str) {
        Some(s) => s.to_owned(),
        None if spoken_code.is_some() || spoken_transcript.is_some() => String::new(),
        None => return Err("missing 'provided_hmac_hex'".to_owned()),
    };
    Ok(SolaceApproveRequest {
        session_id,
        nonce_hex,
        action_digest_hex,
        provided_hmac_hex,
        spoken_code,
        spoken_transcript,
    })
}

fn opt_str_json(s: Option<&str>) -> String {
    s.map_or_else(|| "null".to_owned(), json_escape_str)
}

fn opt_u8_json(v: Option<u8>) -> String {
    v.map_or_else(|| "null".to_owned(), |x| x.to_string())
}

fn opt_u64_json(v: Option<u64>) -> String {
    v.map_or_else(|| "null".to_owned(), |x| x.to_string())
}

fn serialize_bounded_gui_op(op: &BoundedGuiOp) -> String {
    match *op {
        BoundedGuiOp::PointerMove { x_px, y_px } => {
            format!("{{\"op\":\"PointerMove\",\"x_px\":{x_px},\"y_px\":{y_px}}}")
        }
        BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
            format!("{{\"op\":\"ButtonClick\",\"button\":{button},\"x_px\":{x_px},\"y_px\":{y_px}}}")
        }
        BoundedGuiOp::KeyTap { keycode } => format!("{{\"op\":\"KeyTap\",\"keycode\":{keycode}}}"),
        BoundedGuiOp::ReleaseAll => "{\"op\":\"ReleaseAll\"}".to_owned(),
    }
}

fn serialize_desktop_exec_op(op: &SolaceDesktopExecOp) -> String {
    match op {
        SolaceDesktopExecOp::Spinal(g) => {
            format!("{{\"kind\":\"Spinal\",\"op\":{}}}", serialize_bounded_gui_op(g))
        }
        SolaceDesktopExecOp::Drag { start_x_px, start_y_px, end_x_px, end_y_px, button } => format!(
            "{{\"kind\":\"Drag\",\"start_x_px\":{start_x_px},\"start_y_px\":{start_y_px},\"end_x_px\":{end_x_px},\"end_y_px\":{end_y_px},\"button\":{button}}}"
        ),
        SolaceDesktopExecOp::KeyCombo { modifiers, keycode } => {
            let mods = modifiers.iter().map(u16::to_string).collect::<Vec<_>>().join(",");
            format!("{{\"kind\":\"KeyCombo\",\"modifiers\":[{mods}],\"keycode\":{keycode}}}")
        }
        SolaceDesktopExecOp::TypeText { mark_id, text_utf8, password_field } => format!(
            "{{\"kind\":\"TypeText\",\"mark_id\":{},\"text_utf8\":{},\"password_field\":{password_field}}}",
            opt_u8_json(*mark_id),
            json_escape_str(text_utf8),
        ),
        SolaceDesktopExecOp::Scroll { x_px, y_px, delta_x, delta_y } => format!(
            "{{\"kind\":\"Scroll\",\"x_px\":{x_px},\"y_px\":{y_px},\"delta_x\":{delta_x},\"delta_y\":{delta_y}}}"
        ),
        SolaceDesktopExecOp::SemanticAtspiAct { mark_id, action_kind, value_utf8 } => format!(
            "{{\"kind\":\"SemanticAtspiAct\",\"mark_id\":{mark_id},\"action_kind\":{},\"value_utf8\":{}}}",
            json_escape_str(action_kind),
            opt_str_json(value_utf8.as_deref()),
        ),
        SolaceDesktopExecOp::PathStroke { points_px, button, duration_ms } => {
            let pts = points_px.iter().map(|[x, y]| format!("[{x},{y}]")).collect::<Vec<_>>().join(",");
            format!("{{\"kind\":\"PathStroke\",\"points_px\":[{pts}],\"button\":{button},\"duration_ms\":{duration_ms}}}")
        }
        SolaceDesktopExecOp::KeyHold { keycode, duration_ms } => format!(
            "{{\"kind\":\"KeyHold\",\"keycode\":{keycode},\"duration_ms\":{duration_ms}}}"
        ),
        SolaceDesktopExecOp::WindowManage { op, rect_px } => {
            let r = rect_px.map_or_else(|| "null".to_owned(), |[x, y, w, h]| format!("[{x},{y},{w},{h}]"));
            format!("{{\"kind\":\"WindowManage\",\"op\":{},\"rect_px\":{r}}}", json_escape_str(op))
        }
        SolaceDesktopExecOp::PasswordHandoff { mark_id, prompt_ko } => format!(
            "{{\"kind\":\"PasswordHandoff\",\"mark_id\":{},\"prompt_ko\":{}}}",
            opt_u8_json(*mark_id),
            json_escape_str(prompt_ko),
        ),
    }
}

fn serialize_element_ref(el: &SolaceElementRef) -> String {
    format!(
        "{{\"mark_id\":{},\"app_name\":{},\"role\":{},\"label\":{},\"bounds\":[{},{},{},{}],\"focused\":{},\"enabled\":{},\"is_password\":{},\"tainted\":{}}}",
        el.mark_id,
        json_escape_str(&el.app_name),
        json_escape_str(&el.role),
        json_escape_str(&el.label),
        el.bounds[0], el.bounds[1], el.bounds[2], el.bounds[3],
        el.focused, el.enabled, el.is_password, el.tainted,
    )
}

fn serialize_overlay_op(op: &SolaceOverlayOp) -> String {
    match op {
        SolaceOverlayOp::ClearAll => "{\"op\":\"ClearAll\"}".to_owned(),
        SolaceOverlayOp::ShowMarks { marks } => {
            let items = marks.iter().map(serialize_element_ref).collect::<Vec<_>>().join(",");
            format!("{{\"op\":\"ShowMarks\",\"marks\":[{items}]}}")
        }
        SolaceOverlayOp::Spotlight { mark_id, bounds, caption, step_ordinal } => format!(
            "{{\"op\":\"Spotlight\",\"mark_id\":{},\"bounds\":[{},{},{},{}],\"caption\":{},\"step_ordinal\":{step_ordinal}}}",
            opt_u8_json(*mark_id), bounds[0], bounds[1], bounds[2], bounds[3], json_escape_str(caption),
        ),
        SolaceOverlayOp::Arrow { from_px, to_px, label } => format!(
            "{{\"op\":\"Arrow\",\"from_px\":[{},{}],\"to_px\":[{},{}],\"label\":{}}}",
            from_px[0], from_px[1], to_px[0], to_px[1], opt_str_json(label.as_deref()),
        ),
        SolaceOverlayOp::CursorEvent { actor_id, kind, coord, bounds, label, password } => {
            let coord_js = coord.map_or_else(|| "null".to_owned(), |[x, y]| format!("[{x},{y}]"));
            let bounds_js = bounds
                .map_or_else(|| "null".to_owned(), |[x, y, w, h]| format!("[{x},{y},{w},{h}]"));
            format!(
                "{{\"op\":\"CursorEvent\",\"actor_id\":{},\"kind\":{},\"coord\":{coord_js},\"bounds\":{bounds_js},\"label\":{},\"password\":{password}}}",
                opt_str_json(actor_id.as_deref()), json_escape_str(kind), opt_str_json(label.as_deref()),
            )
        }
    }
}

fn serialize_intent(intent: &SolaceActionIntent) -> String {
    match intent {
        SolaceActionIntent::Annotate { mark_id, bounds, caption } => format!(
            "{{\"intent\":\"Annotate\",\"mark_id\":{},\"bounds\":[{},{},{},{}],\"caption\":{}}}",
            opt_u8_json(*mark_id), bounds[0], bounds[1], bounds[2], bounds[3], json_escape_str(caption),
        ),
        SolaceActionIntent::ClearOverlay => "{\"intent\":\"ClearOverlay\"}".to_owned(),
        SolaceActionIntent::PointerMove { x_px, y_px } => {
            format!("{{\"intent\":\"PointerMove\",\"x_px\":{x_px},\"y_px\":{y_px}}}")
        }
        SolaceActionIntent::Click { mark_id, x_px, y_px, button, tap_count } => format!(
            "{{\"intent\":\"Click\",\"mark_id\":{},\"x_px\":{x_px},\"y_px\":{y_px},\"button\":{button},\"tap_count\":{tap_count}}}",
            opt_u8_json(*mark_id),
        ),
        SolaceActionIntent::Drag { start_x_px, start_y_px, end_x_px, end_y_px, button } => format!(
            "{{\"intent\":\"Drag\",\"start_x_px\":{start_x_px},\"start_y_px\":{start_y_px},\"end_x_px\":{end_x_px},\"end_y_px\":{end_y_px},\"button\":{button}}}"
        ),
        SolaceActionIntent::KeyTap { keycode } => {
            format!("{{\"intent\":\"KeyTap\",\"keycode\":{keycode}}}")
        }
        SolaceActionIntent::KeyCombo { modifiers, keycode } => {
            let mods = modifiers.iter().map(u16::to_string).collect::<Vec<_>>().join(",");
            format!("{{\"intent\":\"KeyCombo\",\"modifiers\":[{mods}],\"keycode\":{keycode}}}")
        }
        SolaceActionIntent::TypeText { mark_id, text_utf8, password_field } => format!(
            "{{\"intent\":\"TypeText\",\"mark_id\":{},\"text_utf8\":{},\"password_field\":{password_field}}}",
            opt_u8_json(*mark_id),
            json_escape_str(if *password_field { SOLACE_REDACTED_MASK } else { text_utf8 }),
        ),
        SolaceActionIntent::Scroll { x_px, y_px, delta_x, delta_y } => format!(
            "{{\"intent\":\"Scroll\",\"x_px\":{x_px},\"y_px\":{y_px},\"delta_x\":{delta_x},\"delta_y\":{delta_y}}}"
        ),
        SolaceActionIntent::ReleaseAll => "{\"intent\":\"ReleaseAll\"}".to_owned(),
        SolaceActionIntent::Rollback { reason } => {
            format!("{{\"intent\":\"Rollback\",\"reason\":{}}}", json_escape_str(reason))
        }
        SolaceActionIntent::ClickVisualPoint { x_px, y_px, button, tap_count, label } => format!(
            "{{\"intent\":\"ClickVisualPoint\",\"x_px\":{x_px},\"y_px\":{y_px},\"button\":{button},\"tap_count\":{tap_count},\"label\":{}}}",
            json_escape_str(label),
        ),
        SolaceActionIntent::SemanticAtspiAct { mark_id, action_kind, value_utf8 } => format!(
            "{{\"intent\":\"SemanticAtspiAct\",\"mark_id\":{mark_id},\"action_kind\":{},\"value_utf8\":{}}}",
            json_escape_str(action_kind),
            opt_str_json(value_utf8.as_deref()),
        ),
        SolaceActionIntent::PathStroke { points_px, button, duration_ms } => {
            let pts = points_px.iter().map(|[x, y]| format!("[{x},{y}]")).collect::<Vec<_>>().join(",");
            format!("{{\"intent\":\"PathStroke\",\"points_px\":[{pts}],\"button\":{button},\"duration_ms\":{duration_ms}}}")
        }
        SolaceActionIntent::KeyHold { keycode, duration_ms } => format!(
            "{{\"intent\":\"KeyHold\",\"keycode\":{keycode},\"duration_ms\":{duration_ms}}}"
        ),
        SolaceActionIntent::WindowManage { op, rect_px } => {
            let r = rect_px.map_or_else(|| "null".to_owned(), |[x, y, w, h]| format!("[{x},{y},{w},{h}]"));
            format!("{{\"intent\":\"WindowManage\",\"op\":{},\"rect_px\":{r}}}", json_escape_str(op))
        }
        SolaceActionIntent::PasswordHandoff { mark_id, prompt_ko } => format!(
            "{{\"intent\":\"PasswordHandoff\",\"mark_id\":{},\"prompt_ko\":{}}}",
            opt_u8_json(*mark_id),
            json_escape_str(prompt_ko),
        ),
    }
}

fn serialize_plan(plan: &SolaceActionPlan) -> String {
    let intents = plan.intents.iter().map(serialize_intent).collect::<Vec<_>>().join(",");
    let overlay_ops = plan.overlay_ops.iter().map(serialize_overlay_op).collect::<Vec<_>>().join(",");
    let bounded_gui_ops = plan.bounded_gui_ops.iter().map(serialize_bounded_gui_op).collect::<Vec<_>>().join(",");
    let desktop_exec_ops = plan.desktop_exec_ops.iter().map(serialize_desktop_exec_op).collect::<Vec<_>>().join(",");
    format!(
        "{{\"plan_id\":{},\"session_id\":{},\"mode\":{},\"motion_profile\":{},\"risk_tier\":{},\"requires_approval\":{},\"tainted_context\":{},\"decision_tier\":{},\"goal_hijack_flagged\":{},\"password_handoff_required\":{},\"spoken_challenge_code\":{},\"assistant_message_ko\":{},\"intents\":[{intents}],\"overlay_ops\":[{overlay_ops}],\"bounded_gui_ops\":[{bounded_gui_ops}],\"desktop_exec_ops\":[{desktop_exec_ops}],\"plan_sha256\":{}}}",
        json_escape_str(&plan.plan_id),
        json_escape_str(&plan.session_id),
        json_escape_str(plan.mode.as_str()),
        json_escape_str(plan.motion_profile.wire_id()),
        json_escape_str(plan.risk_tier.as_str()),
        plan.requires_approval,
        plan.tainted_context,
        json_escape_str(&plan.decision_tier),
        plan.goal_hijack_flagged,
        plan.password_handoff_required,
        opt_u8_json(plan.spoken_challenge_code),
        json_escape_str(&plan.assistant_message_ko),
        json_escape_str(&to_hex_lower(&plan.plan_sha256)),
    )
}

pub(crate) fn serialize_plan_response(resp: &SolacePlanResponse) -> String {
    let safe = |v: f64| if v.is_finite() && v >= 0.0 { v } else { 0.0 };
    format!(
        "{{\"state\":{},\"plan\":{},\"approval_nonce_hex\":{},\"approval_session_id\":{},\"action_digest_hex\":{},\"approval_expires_unix_ms\":{},\"model_id\":{},\"elapsed_ms\":{:.3},\"tokens_per_sec\":{:.2},\"reasoning_summary\":{},\"ttft_ms\":{:.3},\"decode_tok_s\":{:.2},\"vlm_used\":{},\"decision_tier\":{},\"goal_hijack_flagged\":{},\"password_handoff_required\":{},\"spoken_challenge_code\":{}}}",
        json_escape_str(resp.state.as_str()),
        serialize_plan(&resp.plan),
        opt_str_json(resp.approval_nonce_hex.as_deref()),
        opt_str_json(resp.approval_session_id.as_deref()),
        opt_str_json(resp.action_digest_hex.as_deref()),
        opt_u64_json(resp.approval_expires_unix_ms),
        json_escape_str(&resp.model_id),
        safe(resp.elapsed_ms),
        safe(resp.tokens_per_sec),
        json_escape_str(&resp.reasoning_summary),
        safe(resp.ttft_ms),
        safe(resp.decode_tok_s),
        resp.vlm_used,
        json_escape_str(&resp.decision_tier),
        resp.goal_hijack_flagged,
        resp.password_handoff_required,
        opt_u8_json(resp.spoken_challenge_code),
    )
}

pub(crate) fn serialize_approve_response(resp: &SolaceApproveResponse) -> String {
    let bounded = resp.bounded_gui_ops.iter().map(serialize_bounded_gui_op).collect::<Vec<_>>().join(",");
    let desktop = resp.desktop_exec_ops.iter().map(serialize_desktop_exec_op).collect::<Vec<_>>().join(",");
    let overlay = resp.overlay_ops.iter().map(serialize_overlay_op).collect::<Vec<_>>().join(",");
    format!(
        "{{\"state\":{},\"plan_id\":{},\"action_digest_hex\":{},\"bounded_gui_ops\":[{bounded}],\"desktop_exec_ops\":[{desktop}],\"overlay_ops\":[{overlay}]}}",
        json_escape_str(resp.state.as_str()),
        json_escape_str(&resp.plan_id),
        json_escape_str(&resp.action_digest_hex),
    )
}

pub(crate) fn serialize_cancel_response(resp: &SolaceCancelResponse) -> String {
    let rel = resp.release_ops.iter().map(serialize_bounded_gui_op).collect::<Vec<_>>().join(",");
    let ov = resp.overlay_ops.iter().map(serialize_overlay_op).collect::<Vec<_>>().join(",");
    format!(
        "{{\"state\":{},\"release_all\":{},\"release_ops\":[{rel}],\"overlay_ops\":[{ov}]}}",
        json_escape_str(resp.state.as_str()),
        resp.release_all,
    )
}

pub(crate) fn serialize_status_response(resp: &SolaceStatusResponse) -> String {
    let kv_free = if resp.kv_free_pct.is_finite() { resp.kv_free_pct.clamp(0.0, 100.0) } else { 0.0 };
    let psi = if resp.psi_10ms_pct.is_finite() { resp.psi_10ms_pct.clamp(0.0, 100.0) } else { 0.0 };
    let tps = if resp.decode_tok_s.is_finite() && resp.decode_tok_s >= 0.0 { resp.decode_tok_s } else { 0.0 };
    let ttft = if resp.ttft_ms.is_finite() && resp.ttft_ms >= 0.0 { resp.ttft_ms } else { 0.0 };
    let vram = if resp.vram_free_pct.is_finite() { resp.vram_free_pct } else { -1.0 };
    format!(
        "{{\"state\":{},\"mode\":{},\"motion_profile\":{},\"effective_motion_profile\":{},\"human_yield_remaining_ms\":{},\"model_id\":{},\"backend_kind\":{},\"vram_free_pct\":{:.2},\"has_pending_approval\":{},\"ready\":{},\"kv_free_pct\":{:.2},\"psi_10ms_pct\":{:.2},\"decode_tok_s\":{:.2},\"ttft_ms\":{:.3},\"free_slots\":{},\"queued_requests\":{},\"generation_epoch\":{},\"vlm_capable\":{},\"solace_version\":{}}}",
        json_escape_str(resp.state.as_str()),
        json_escape_str(resp.mode.as_str()),
        json_escape_str(resp.motion_profile.wire_id()),
        json_escape_str(resp.effective_motion_profile.wire_id()),
        resp.human_yield_remaining_ms,
        json_escape_str(&resp.model_id),
        json_escape_str(&resp.backend_kind),
        vram,
        resp.has_pending_approval,
        resp.ready,
        kv_free,
        psi,
        tps,
        ttft,
        resp.free_slots,
        resp.queued_requests,
        resp.generation_epoch,
        resp.vlm_capable,
        json_escape_str(&resp.solace_version),
    )
}

pub(crate) fn serialize_rollback_response_with_spinal(
    resp: &SolaceRollbackResponse,
    spinal_ack: bool,
    spinal_error: Option<&str>,
) -> String {
    let rel = resp.release_ops.iter().map(serialize_bounded_gui_op).collect::<Vec<_>>().join(",");
    let err_field = spinal_error
        .map(|msg| format!(",\"spinal_error\":{}", json_escape_str(msg)))
        .unwrap_or_default();
    format!(
        "{{\"rolled_back\":{},\"spinal_ack\":{spinal_ack}{err_field},\"state\":{},\"elapsed_ms\":{:.3},\"release_ops\":[{rel}]}}",
        resp.rolled_back,
        json_escape_str(resp.state.as_str()),
        resp.elapsed_ms,
    )
}
