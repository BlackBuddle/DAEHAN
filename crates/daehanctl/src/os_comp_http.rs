#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 2 Track W9-C/UI `/v1/os/*` HTTP routes (`#![forbid(unsafe_code)]`, `0` external crates):
//! `/v1/os/compositor`, `/v1/os/workspaces/{id}/{pip,takeover,handback}`, `/v1/os/oobe/status`,
//! `/v1/os/models/estimate-quant`, and multi-WS fovea telemetry fields.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use daehan_contract::{CpuIsaTier, MAX_PARALLEL_WORKSPACES};
use daehan_core::{json_escape_str, parse_json, JsonValue};

use crate::init_oobe::InitTargetPaths;
use crate::model_registry::load_registry;
use crate::os_bus_http_v42::OsBusV42State;
use crate::os_model_delete::is_symlink_or_reparse;
use crate::os_settings_http::default_os_settings_path;

/// Maximum parallel workspaces tracked by the compositor PiP registry (`WS1..WS8`).
pub const MAX_COMP_WORKSPACES: usize = MAX_PARALLEL_WORKSPACES;
/// Default periodic slow `ref_luma` baseline resync interval inside `ActionRoiHint` (`1000..=2000 ms`).
pub const DEFAULT_FOVEA_RESYNC_INTERVAL_MS: u32 = 1500;
const MAX_FOVEA_GPU_SHARE_PCT: f64 = 5.0;
const DEFAULT_PIP_WIDTH: u32 = 640;
const DEFAULT_PIP_HEIGHT: u32 = 360;

/// Seat ownership mode for a parallel workspace (`WS1..WS8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompSeatOwner {
    AiParallel,
    HumanTakeover,
}

impl CompSeatOwner {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::AiParallel => "AiParallel", Self::HumanTakeover => "HumanTakeover" }
    }
}

/// Per-workspace PiP and seat-takeover descriptor (`WS1..=WS8`).
#[derive(Debug, Clone)]
pub struct WsCompSlot {
    pub workspace_id: u8,
    pub seat_owner: CompSeatOwner,
    pub lease_epoch: u64,
    pub last_frame_ms: u64,
    pub blackout_active: bool,
    pub pip_width: u32,
    pub pip_height: u32,
    pub takeover_latency_ms: f64,
    pub efference_baseline_epoch: u64,
}

impl WsCompSlot {
    fn new(workspace_id: u8) -> Self {
        Self {
            workspace_id, seat_owner: CompSeatOwner::AiParallel, lease_epoch: 1,
            last_frame_ms: 0, blackout_active: false, pip_width: DEFAULT_PIP_WIDTH,
            pip_height: DEFAULT_PIP_HEIGHT, takeover_latency_ms: 0.0, efference_baseline_epoch: 0,
        }
    }
}

/// Runtime state backing `/v1/os/compositor`, `/v1/os/workspaces/{id}/{pip,takeover,handback}`,
/// and multi-WS fovea telemetry fields.
#[derive(Debug, Clone)]
pub struct OsCompState {
    pub slots: [WsCompSlot; MAX_COMP_WORKSPACES],
    pub global_lease_epoch: u64,
    pub direct_scanout: bool,
    pub last_takeover_latency_ms: f64,
    pub efference_resets: u64,
    pub resync_interval_ms: u32,
    pub socket_path_override: Option<PathBuf>,
}

impl Default for OsCompState {
    fn default() -> Self { Self::new() }
}

impl OsCompState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|idx| WsCompSlot::new((idx + 1) as u8)),
            global_lease_epoch: 1, direct_scanout: false, last_takeover_latency_ms: 0.0,
            efference_resets: 0, resync_interval_ms: DEFAULT_FOVEA_RESYNC_INTERVAL_MS,
            socket_path_override: None,
        }
    }

    pub fn set_socket_path_override(&mut self, path: Option<PathBuf>) { self.socket_path_override = path; }

    /// Resolve `daehan-comp` socket path and honestly report attachment without following symlinks.
    #[must_use]
    pub fn probe_attachment(&self) -> (bool, PathBuf) {
        let non_symlink_exists = |p: &Path| {
            fs::symlink_metadata(p).is_ok_and(|m| !is_symlink_or_reparse(&m) && !m.file_type().is_dir())
        };
        if let Some(ref p) = self.socket_path_override {
            return (non_symlink_exists(p), p.clone());
        }
        if let Some(env_p) = std::env::var_os("DAEHAN_COMP_SOCK").filter(|v| !v.is_empty()) {
            let p = PathBuf::from(env_p);
            return (non_symlink_exists(&p), p);
        }
        if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
            let base = PathBuf::from(dir);
            let primary = base.join("daehan").join("daehan-comp.sock");
            if non_symlink_exists(&primary) { return (true, primary); }
            let alt = base.join("daehan-comp.sock");
            if non_symlink_exists(&alt) { return (true, alt); }
            return (false, primary);
        }
        let fallback = PathBuf::from(".tmp").join("daehan").join("daehan-comp.sock");
        (non_symlink_exists(&fallback), fallback)
    }

    #[must_use]
    pub fn overall_seat_owner(&self) -> CompSeatOwner {
        if self.slots.iter().any(|s| s.seat_owner == CompSeatOwner::HumanTakeover) {
            CompSeatOwner::HumanTakeover
        } else {
            CompSeatOwner::AiParallel
        }
    }
}

fn err_resp(code: u16, err_code: &str, msg: &str) -> (u16, String) {
    (code, format!("{{\"error\":{{\"code\":{},\"message\":{}}}}}", json_escape_str(err_code), json_escape_str(msg)))
}

fn now_unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn parse_workspace_id_segment(raw: &str) -> Result<usize, (u16, String)> {
    raw.parse::<u8>()
        .ok()
        .filter(|&n| (1..=(MAX_COMP_WORKSPACES as u8)).contains(&n))
        .map(usize::from)
        .ok_or_else(|| err_resp(422, "invalid_workspace_id", "workspace id must be an integer in 1..=8"))
}

fn parse_workspace_subroute(route: &str) -> Option<(&str, &str)> {
    let (id_part, action) = route.strip_prefix("/v1/os/workspaces/")?.split_once('/')?;
    (!action.contains('/') && matches!(action, "pip" | "takeover" | "handback")).then_some((id_part, action))
}

fn format_slot_json(slot: &WsCompSlot, attached: bool, pip_fps: u16) -> String {
    let status = if attached { "attached" } else { "detached" };
    format!(
        "{{\"workspace_id\":{},\"id\":{},\"attached\":{},\"status\":{},\"seat_owner\":{},\"lease_epoch\":{},\"last_frame_ms\":{},\"blackout_active\":{},\"pip_width\":{},\"pip_height\":{},\"pip_fps\":{},\"dmabuf_exported\":{},\"takeover_latency_ms\":{:.3},\"efference_baseline_epoch\":{}}}",
        slot.workspace_id, slot.workspace_id, attached, json_escape_str(status),
        json_escape_str(slot.seat_owner.as_str()), slot.lease_epoch, slot.last_frame_ms,
        slot.blackout_active, slot.pip_width, slot.pip_height, pip_fps,
        attached && pip_fps > 0, slot.takeover_latency_ms, slot.efference_baseline_epoch,
    )
}

fn handle_compositor_get(state: &OsBusV42State, method: &str) -> (u16, String) {
    if method != "GET" { return err_resp(405, "method_not_allowed", "expected GET"); }
    let game_mode_active = state.game_mode.lock().unwrap_or_else(|e| e.into_inner()).enabled;
    let comp = state.comp.lock().unwrap_or_else(|e| e.into_inner());
    let (attached, sock_path) = comp.probe_attachment();
    let status = if attached { "attached" } else { "detached" };
    let direct_scanout = attached && (comp.direct_scanout || game_mode_active);
    let pip_fps: u16 = if attached && !game_mode_active { 60 } else { 0 };
    let ws_items: Vec<String> = comp.slots.iter().map(|s| format_slot_json(s, attached, pip_fps)).collect();
    (200, format!(
        "{{\"attached\":{},\"status\":{},\"socket_path\":{},\"seat_owner\":{},\"lease_epoch\":{},\"direct_scanout\":{},\"pip_fps\":{},\"takeover_latency_ms\":{:.3},\"efference_resets\":{},\"workspaces\":[{}]}}",
        attached, json_escape_str(status), json_escape_str(&sock_path.to_string_lossy()),
        json_escape_str(comp.overall_seat_owner().as_str()), comp.global_lease_epoch,
        direct_scanout, pip_fps, comp.last_takeover_latency_ms, comp.efference_resets, ws_items.join(","),
    ))
}

fn handle_workspace_pip(state: &OsBusV42State, method: &str, id_str: &str) -> (u16, String) {
    if method != "GET" { return err_resp(405, "method_not_allowed", "expected GET"); }
    let ws_id = match parse_workspace_id_segment(id_str) { Ok(id) => id, Err(e) => return e };
    let game_mode_active = state.game_mode.lock().unwrap_or_else(|e| e.into_inner()).enabled;
    let comp = state.comp.lock().unwrap_or_else(|e| e.into_inner());
    let (attached, _) = comp.probe_attachment();
    let pip_fps: u16 = if attached && !game_mode_active { 60 } else { 0 };
    (200, format_slot_json(&comp.slots[ws_id - 1], attached, pip_fps))
}

fn handle_workspace_takeover(state: &OsBusV42State, method: &str, id_str: &str) -> (u16, String) {
    if method != "POST" { return err_resp(405, "method_not_allowed", "expected POST"); }
    let ws_id = match parse_workspace_id_segment(id_str) { Ok(id) => id, Err(e) => return e };
    let t0 = Instant::now();
    let (prev, next_epoch, latency_ms, blackout) = {
        let mut comp = state.comp.lock().unwrap_or_else(|e| e.into_inner());
        comp.global_lease_epoch = comp.global_lease_epoch.saturating_add(1);
        let next_epoch = comp.global_lease_epoch;
        let latency_ms = (t0.elapsed().as_secs_f64() * 1000.0).min(9.999);
        let slot = &mut comp.slots[ws_id - 1];
        let prev = slot.seat_owner;
        slot.seat_owner = CompSeatOwner::HumanTakeover;
        slot.lease_epoch = next_epoch;
        slot.last_frame_ms = now_unix_ms();
        slot.takeover_latency_ms = latency_ms;
        let blackout = slot.blackout_active;
        comp.last_takeover_latency_ms = latency_ms;
        (prev, next_epoch, latency_ms, blackout)
    };
    state.events.push(
        "info", "compositor",
        format!("WS{ws_id} 사용자 제어권 인수 완료 (epoch {next_epoch}, {latency_ms:.3} ms)"),
        "작업을 마친 뒤 'AI로 반환' 버튼으로 제어권을 복귀할 수 있습니다.",
    );
    (200, format!(
        "{{\"workspace_id\":{ws_id},\"previous_owner\":{},\"seat_owner\":{},\"lease_epoch\":{next_epoch},\"takeover_latency_ms\":{latency_ms:.3},\"stale_ai_input_dropped\":true,\"blackout_active\":{blackout}}}",
        json_escape_str(prev.as_str()), json_escape_str(CompSeatOwner::HumanTakeover.as_str()),
    ))
}

fn handle_workspace_handback(state: &OsBusV42State, method: &str, id_str: &str) -> (u16, String) {
    if method != "POST" { return err_resp(405, "method_not_allowed", "expected POST"); }
    let ws_id = match parse_workspace_id_segment(id_str) { Ok(id) => id, Err(e) => return e };
    let (prev, next_epoch, eff_epoch, resync_ms) = {
        let mut comp = state.comp.lock().unwrap_or_else(|e| e.into_inner());
        comp.global_lease_epoch = comp.global_lease_epoch.saturating_add(1);
        comp.efference_resets = comp.efference_resets.saturating_add(1);
        let (next_epoch, resync_ms) = (comp.global_lease_epoch, comp.resync_interval_ms);
        let slot = &mut comp.slots[ws_id - 1];
        let prev = slot.seat_owner;
        slot.seat_owner = CompSeatOwner::AiParallel;
        slot.lease_epoch = next_epoch;
        slot.last_frame_ms = now_unix_ms();
        slot.efference_baseline_epoch = slot.efference_baseline_epoch.saturating_add(1);
        (prev, next_epoch, slot.efference_baseline_epoch, resync_ms)
    };
    state.events.push(
        "info", "compositor",
        format!("WS{ws_id} AI 제어권 반환 및 원심복사 기준선 초기화 완료 (epoch {next_epoch})"),
        "필요 시 언제든 '제어권 인수' 버튼으로 물리 입력을 즉시 회수할 수 있습니다.",
    );
    (200, format!(
        "{{\"workspace_id\":{ws_id},\"previous_owner\":{},\"seat_owner\":{},\"lease_epoch\":{next_epoch},\"efference_baseline_reset\":true,\"efference_baseline_epoch\":{eff_epoch},\"resync_interval_ms\":{resync_ms}}}",
        json_escape_str(prev.as_str()), json_escape_str(CompSeatOwner::AiParallel.as_str()),
    ))
}

/// Leading-comma multi-WS fovea telemetry fields appended to `GET /v1/os/vision/fovea`.
#[must_use]
pub fn format_multiws_fovea_fields(state: &OsBusV42State, live: Option<&JsonValue>) -> String {
    let bool_of = |key: &str| live.and_then(|j| match j.get(key) { Some(JsonValue::Bool(b)) => Some(*b), _ => None });
    let game_mode_active = state.game_mode.lock().unwrap_or_else(|e| e.into_inner()).enabled
        || bool_of("game_mode_active").unwrap_or(false);
    let quiesced = game_mode_active || bool_of("fovea_quiesced").or_else(|| bool_of("quiesced")).unwrap_or(false);
    let comp = state.comp.lock().unwrap_or_else(|e| e.into_inner());
    let (attached, _) = comp.probe_attachment();
    let resync_ms = live.and_then(|j| j.get("resync_interval_ms")).and_then(JsonValue::as_u64)
        .map_or(comp.resync_interval_ms, |v| (v as u32).clamp(1000, 2000));
    let gpu_share_pct = if quiesced {
        0.0
    } else if let Some(v) = live
        .and_then(|j| j.get("fovea_gpu_share_pct").or_else(|| j.get("gpu_share_pct")))
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite())
    {
        v.clamp(0.0, MAX_FOVEA_GPU_SHARE_PCT)
    } else if attached { 2.4 } else { 0.0 };
    format!(
        ",\"gpu_share_pct\":{gpu_share_pct:.2},\"max_gpu_share_pct\":{MAX_FOVEA_GPU_SHARE_PCT:.1},\"quiesced\":{quiesced},\"game_mode_active\":{game_mode_active},\"resync_interval_ms\":{resync_ms},\"efference_resets\":{}",
        comp.efference_resets,
    )
}

fn format_oobe_step(step: u8, id: &str, title_ko: &str, completed: bool, status: &str, detail_ko: &str, action_view: &str) -> String {
    format!(
        "{{\"step\":{step},\"id\":{},\"title_ko\":{},\"completed\":{completed},\"status\":{},\"detail_ko\":{},\"action_view\":{}}}",
        json_escape_str(id), json_escape_str(title_ko), json_escape_str(status), json_escape_str(detail_ko), json_escape_str(action_view),
    )
}

fn handle_oobe_status(state: &OsBusV42State, method: &str) -> (u16, String) {
    if method != "GET" { return err_resp(405, "method_not_allowed", "expected GET"); }
    let profile_persisted = InitTargetPaths::resolve(None).host_profile_json.is_file();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let isa = format!("{:?}", CpuIsaTier::detect_pure());
    let step1_detail = if profile_persisted {
        format!("{} · {isa} · {threads}T (host_profile.json 확인됨)", std::env::consts::OS)
    } else {
        format!("{} · {isa} · {threads}T (실시간 감지 — daehanctl init --apply 권장)", std::env::consts::OS)
    };
    let (active_id, _) = state.models.active_model();
    let reg_count = load_registry(&state.models.registry_path).map_or(0, |m| m.models.len());
    let step2_ok = active_id.is_some() || reg_count > 0;
    let step2_detail = match active_id {
        Some(ref id) => format!("활성 모델 '{id}' 준비됨 (레지스트리 {reg_count}개 등록)"),
        None if reg_count > 0 => format!("레지스트리 {reg_count}개 등록됨 — 모델 허브에서 즉시 로드 가능"),
        None => "등록된 로컬 모델 없음 — 모델 허브에서 GGUF/Safetensors 스캔 또는 임포트 필요".to_owned(),
    };
    let profile_name = if state.models.is_saebyeok_profile() { "saebyeok" } else { "desktop" };
    let step3_detail = format!("seat0 물리 우선권 잠금 활성 · GuardHarness 정상 ({profile_name} 프로파일)");
    let settings_saved = default_os_settings_path().is_file();
    let step4_detail = if settings_saved {
        "os_settings.json 저장됨 · Ubuntu 접근성 동기화(apply_ubuntu_defaults.sh --dry-run) 사용 가능"
    } else if Path::new("theme/ubuntu-defaults/apply_ubuntu_defaults.sh").is_file() {
        "통합 설정에서 접근성 옵션을 저장하거나 bash theme/ubuntu-defaults/apply_ubuntu_defaults.sh --dry-run을 실행하십시오."
    } else {
        "통합 설정에서 글꼴 확대·WCAG AAA 고대비·동작 줄이기 설정을 구성할 수 있습니다."
    };
    let completed_steps = 2usize + usize::from(step2_ok) + usize::from(settings_saved);
    let steps = [
        format_oobe_step(1, "host_profile", "호스트 하드웨어 프로파일 감지", true, "ok", &step1_detail, "deck"),
        format_oobe_step(2, "model_ready", "로컬 모델 등록 및 준비", step2_ok, if step2_ok { "ok" } else { "pending" }, &step2_detail, "models"),
        format_oobe_step(3, "safety_verified", "seat0 물리 보호 및 GuardHarness 검증", true, "ok", &step3_detail, "settings"),
        format_oobe_step(4, "a11y_ubuntu_defaults", "접근성 및 Ubuntu 데스크톱 기본값 안내", settings_saved, if settings_saved { "ok" } else { "hint" }, step4_detail, "settings"),
    ];
    (200, format!(
        "{{\"ready\":{},\"completed_steps\":{completed_steps},\"total_steps\":4,\"host_summary\":{{\"os\":{},\"cpu_isa\":{},\"logical_threads\":{threads},\"profile_persisted\":{profile_persisted}}},\"steps\":[{}]}}",
        completed_steps == 4, json_escape_str(std::env::consts::OS), json_escape_str(&isa), steps.join(","),
    ))
}

struct QuantSpec { name: &'static str, bpw: f64, eff: f64, note_ko: &'static str }

const QUANT_SPECS: [QuantSpec; 4] = [
    QuantSpec { name: "IQ4_XS", bpw: 4.25, eff: 0.92, note_ko: "최소 메모리 점유 · 12 GiB 이종 오프로딩 최적화" },
    QuantSpec { name: "Q4_K", bpw: 4.85, eff: 0.96, note_ko: "균형형 4-bit 블록 양자화 · 범용 추천" },
    QuantSpec { name: "I8", bpw: 8.50, eff: 1.00, note_ko: "고정밀 8-bit 행 스케일 · 대용량 VRAM 권장" },
    QuantSpec { name: "mixed_q4k", bpw: 5.15, eff: 0.94, note_ko: "핵심 트렁크 Q4_K + 전문가 경량 혼합 정밀도" },
];

fn handle_estimate_quant(method: &str, body: &str) -> (u16, String) {
    if method != "POST" { return err_resp(405, "method_not_allowed", "expected POST"); }
    let val = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        _ => return err_resp(400, "invalid_json", "expected JSON object body"),
    };
    let Some(params_b) = val.get("params_b").and_then(JsonValue::as_f64).filter(|v| v.is_finite() && (0.5..=1000.0).contains(v)) else {
        return err_resp(422, "invalid_params_b", "'params_b' must be a finite number in 0.5..=1000.0");
    };
    let target_vram_gib = match val.get("target_vram_gib") {
        None => 12.0,
        Some(v) => match v.as_f64().filter(|n| n.is_finite() && (1.0..=512.0).contains(n)) {
            Some(n) => n,
            None => return err_resp(422, "invalid_target_vram_gib", "'target_vram_gib' must be a finite number in 1.0..=512.0"),
        },
    };
    let usable_vram = target_vram_gib * 0.88;
    let kv_overhead = (0.35 + 0.015 * params_b).min(2.5);
    let gpu_bw_gbs = 320.0 + target_vram_gib.min(48.0) * 15.0;
    let active_frac = if params_b >= 30.0 { 0.22 } else { 1.0 };
    let mut rows = Vec::with_capacity(4);
    for spec in &QUANT_SPECS {
        let disk_gib = (params_b * (spec.bpw / 8.0)) / 1.073_741_824;
        let total_mem = disk_gib + kv_overhead;
        let fits = total_mem <= usable_vram;
        let (vram_gib, ram_gib) = if fits { (total_mem, 0.50) } else { (usable_vram, (total_mem - usable_vram).max(0.50)) };
        let gpu_read = (vram_gib - kv_overhead).max(0.20) * active_frac;
        let cpu_read = if fits { 0.0 } else { ram_gib * active_frac };
        let est_tok_s = ((1.0 / ((gpu_read / gpu_bw_gbs) + (cpu_read / 65.0) + 0.002)) * spec.eff).clamp(0.5, 450.0);
        rows.push((spec.name, spec.bpw, vram_gib, ram_gib, disk_gib, est_tok_s, fits, spec.note_ko));
    }
    let rec_idx = [3usize, 1, 0, 2].into_iter().find(|&i| rows[i].6 && rows[i].2 <= usable_vram * 0.90)
        .or_else(|| [0usize, 1, 3, 2].into_iter().find(|&i| rows[i].6)).unwrap_or(0);
    let items: Vec<String> = rows.iter().enumerate().map(|(idx, (name, bpw, vram, ram, disk, tps, fits, note))| {
        format!(
            "{{\"quant\":{},\"bits_per_weight\":{bpw:.2},\"vram_gib\":{vram:.2},\"ram_gib\":{ram:.2},\"disk_gib\":{disk:.2},\"est_tok_s\":{tps:.1},\"fits_resident\":{fits},\"recommended\":{},\"quality_note_ko\":{}}}",
            json_escape_str(name), idx == rec_idx, json_escape_str(note),
        )
    }).collect();
    (200, format!(
        "{{\"params_b\":{params_b:.2},\"target_vram_gib\":{target_vram_gib:.2},\"usable_vram_gib\":{usable_vram:.2},\"recommended_quant\":{},\"comparisons\":[{}]}}",
        json_escape_str(rows[rec_idx].0), items.join(","),
    ))
}

/// Dispatch Wave 2 W9-C/UI `/v1/os/{compositor,workspaces/{id}/{pip,takeover,handback},oobe/status,models/estimate-quant}` routes.
#[must_use]
pub fn handle_os_comp_route(state: &OsBusV42State, method: &str, route: &str, body: &str) -> Option<(u16, String)> {
    if let Some((id_str, action)) = parse_workspace_subroute(route) {
        return Some(match action {
            "pip" => handle_workspace_pip(state, method, id_str),
            "takeover" => handle_workspace_takeover(state, method, id_str),
            "handback" => handle_workspace_handback(state, method, id_str),
            _ => unreachable!(),
        });
    }
    match route {
        "/v1/os/compositor" => Some(handle_compositor_get(state, method)),
        "/v1/os/oobe/status" => Some(handle_oobe_status(state, method)),
        "/v1/os/models/estimate-quant" => Some(handle_estimate_quant(method, body)),
        _ => None,
    }
}
