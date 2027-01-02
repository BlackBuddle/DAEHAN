#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Companion `/v1/os/*` HTTP routes for DAEHAN v4.2 Wave 8-2:
//! - `GET /v1/os/kv-hub` & `POST /v1/os/kv-hub/branch` (`SharedKvHub` + speculative branching)
//! - `GET /v1/os/vision/fovea` (`FoveaTileSelector` + `DmabufZeroCopyImporter` telemetry)
//! - `GET /v1/os/tier3` (`Tier3PrefetchTelemetry` + raw hippocampus readiness)

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use daehan_core::{
    compute_coupled_idle_tier_plan, format_user_idle_budget_json, json_escape_str, parse_json,
    parse_user_idle_budget_json, BlockKey, CoupledTierInput, FoveaConfig, FoveaTileSelector,
    JsonValue, SharedKvHub, UserIdleBudget, MAX_IDLE_TIMEOUT_SECS, MAX_USER_RESERVE_PCT,
    MIN_IDLE_TIMEOUT_SECS, MIN_USER_RESERVE_PCT,
};
use daehan_cortex_gpu::DmabufZeroCopyImporter;
use daehan_slab::Tier3PrefetchTelemetry;

use crate::model_registry::default_registry_path;
use crate::os_comp_http::{format_multiws_fovea_fields, handle_os_comp_route, OsCompState};
use crate::os_events_http::{
    handle_os_events_route, handle_os_game_mode_v42_only, GameModeState, OsEventLog,
};
use crate::os_fs_browse_http::handle_os_fs_route;
use crate::os_models_http::{handle_os_models_route, OsModelsState};

const RAW_HIPPOCAMPUS_PARTLABEL_PATH: &str = "/dev/disk/by-partlabel/daehan-hippocampus";

/// Runtime state for Wave 8-2 `/v1/os/{kv-hub,kv-hub/branch,vision/fovea,tier3}` routes.
pub struct OsBusV42State {
    pub kv_hub: Mutex<SharedKvHub>,
    pub fovea_selector: Mutex<FoveaTileSelector>,
    pub dmabuf_importer: Mutex<DmabufZeroCopyImporter>,
    pub tier3_telemetry: Mutex<Tier3PrefetchTelemetry>,
    pub last_fovea_savings_pct: Mutex<f32>,
    pub events: Arc<OsEventLog>,
    pub game_mode: Mutex<GameModeState>,
    pub models: OsModelsState,
    pub comp: Mutex<OsCompState>,
}

impl Default for OsBusV42State {
    fn default() -> Self {
        Self::new()
    }
}

impl OsBusV42State {
    #[must_use]
    pub fn new() -> Self {
        let events = Arc::new(OsEventLog::new());
        Self {
            kv_hub: Mutex::new(SharedKvHub::new()),
            fovea_selector: Mutex::new(FoveaTileSelector::new(FoveaConfig::default())),
            dmabuf_importer: Mutex::new(DmabufZeroCopyImporter::new()),
            tier3_telemetry: Mutex::new(Tier3PrefetchTelemetry::default()),
            last_fovea_savings_pct: Mutex::new(0.0),
            models: OsModelsState::with_registry_path_and_events(
                default_registry_path(None),
                Arc::clone(&events),
            ),
            events,
            game_mode: Mutex::new(GameModeState::default()),
            comp: Mutex::new(OsCompState::new()),
        }
    }
}

fn err_resp(code: u16, err_code: &str, msg: &str) -> (u16, String) {
    (
        code,
        format!(
            "{{\"error\":{{\"code\":{},\"message\":{}}}}}",
            json_escape_str(err_code),
            json_escape_str(msg),
        ),
    )
}

fn parse_u32_vec(val: &JsonValue) -> Result<Vec<u32>, (u16, String)> {
    let Some(arr) = val.as_array() else {
        return Err(err_resp(422, "invalid_tokens", "expected integer token array"));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(n) = item.as_u64() else {
            return Err(err_resp(422, "invalid_tokens", "token ids must be unsigned integers"));
        };
        out.push(n.min(u64::from(u32::MAX)) as u32);
    }
    Ok(out)
}

fn parse_u64_exact(val: Option<&JsonValue>) -> u64 {
    let Some(v) = val else {
        return 0;
    };
    if let Some(s) = v.as_str() {
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16).unwrap_or(0)
        } else {
            s.parse::<u64>().unwrap_or(0)
        }
    } else {
        v.as_u64().unwrap_or(0)
    }
}

fn handle_kv_hub(state: &OsBusV42State, method: &str) -> (u16, String) {
    if method != "GET" {
        return err_resp(405, "method_not_allowed", "expected GET");
    }
    let hub = state.kv_hub.lock().unwrap_or_else(|e| e.into_inner());
    let t = hub.telemetry();
    (
        200,
        format!(
            "{{\"registered_clients\":{},\"unique_blocks\":{},\"duplicate_blocks\":{},\"shared_blocks\":{},\"total_ref_count\":{},\"shared_hits\":{},\"total_attachments\":{},\"active_branches\":{},\"committed_branches\":{},\"pruned_branches\":{}}}",
            t.registered_clients,
            t.unique_blocks,
            t.duplicate_blocks,
            t.shared_blocks,
            t.total_ref_count,
            t.shared_hits,
            t.total_attachments,
            t.active_branches,
            t.committed_branches,
            t.pruned_branches,
        ),
    )
}

fn handle_kv_hub_branch(state: &OsBusV42State, method: &str, body: &str) -> (u16, String) {
    if method != "POST" {
        return err_resp(405, "method_not_allowed", "expected POST");
    }
    let val = match parse_json(body) {
        Ok(v) if v.as_object().is_some() => v,
        _ => return err_resp(400, "invalid_json", "expected JSON object body"),
    };
    let action = val
        .get("action")
        .and_then(JsonValue::as_str)
        .unwrap_or("fork");
    let mut hub = state.kv_hub.lock().unwrap_or_else(|e| e.into_inner());

    match action {
        "attach" => {
            let client_id = val
                .get("client_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("default");
            let _ = hub.register_client(client_id);
            let Some(blocks_val) = val.get("blocks").and_then(JsonValue::as_array) else {
                return err_resp(422, "missing_blocks", "'blocks' array of token arrays required");
            };
            let mut blocks: Vec<Vec<u32>> = Vec::with_capacity(blocks_val.len());
            for b in blocks_val {
                match parse_u32_vec(b) {
                    Ok(v) => blocks.push(v),
                    Err(e) => return e,
                }
            }
            match hub.attach_prefix(client_id, &blocks) {
                Ok(keys) => {
                    let t = hub.telemetry();
                    let last = keys.last().copied().unwrap_or(BlockKey::ROOT);
                    (
                        200,
                        format!(
                            "{{\"client_id\":{},\"attached_blocks\":{},\"tip_hi\":{},\"tip_lo\":{},\"tip_hi_hex\":\"0x{:016x}\",\"tip_lo_hex\":\"0x{:016x}\",\"shared_hits\":{},\"duplicate_blocks\":{}}}",
                            json_escape_str(client_id),
                            keys.len(),
                            last.0,
                            last.1,
                            last.0,
                            last.1,
                            t.shared_hits,
                            t.duplicate_blocks,
                        ),
                    )
                }
                Err(e) => err_resp(422, "attach_failed", e),
            }
        }
        "fork" => {
            let client_id = val
                .get("client_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("default");
            let _ = hub.register_client(client_id);
            let branch_count = val
                .get("branch_count")
                .and_then(JsonValue::as_u64)
                .unwrap_or(2) as usize;
            let parent_key = BlockKey(
                parse_u64_exact(val.get("parent_hi_hex").or_else(|| val.get("parent_hi"))),
                parse_u64_exact(val.get("parent_lo_hex").or_else(|| val.get("parent_lo"))),
            );
            match hub.fork_branches(client_id, parent_key, branch_count) {
                Ok(handles) => {
                    let ids: Vec<String> = handles.iter().map(|h| h.branch_id.to_string()).collect();
                    let gid = handles.first().map_or(0, |h| h.group_id);
                    (
                        201,
                        format!(
                            "{{\"group_id\":{gid},\"branch_ids\":[{}],\"count\":{}}}",
                            ids.join(","),
                            handles.len(),
                        ),
                    )
                }
                Err(e) => err_resp(422, "fork_failed", e),
            }
        }
        "append" => {
            let Some(branch_id) = val.get("branch_id").and_then(JsonValue::as_u64) else {
                return err_resp(422, "missing_branch_id", "'branch_id' required");
            };
            let Some(toks_val) = val.get("tokens") else {
                return err_resp(422, "missing_tokens", "'tokens' array required");
            };
            let tokens = match parse_u32_vec(toks_val) {
                Ok(v) => v,
                Err(e) => return e,
            };
            match hub.append_branch_block(branch_id, &tokens) {
                Ok(key) => (
                    200,
                    format!(
                        "{{\"branch_id\":{branch_id},\"block_hi\":{},\"block_lo\":{}}}",
                        key.0, key.1,
                    ),
                ),
                Err(e) => err_resp(422, "append_failed", e),
            }
        }
        "commit" => {
            let Some(winner_id) = val.get("winner_branch_id").and_then(JsonValue::as_u64) else {
                return err_resp(422, "missing_winner", "'winner_branch_id' required");
            };
            match hub.commit_branch(winner_id) {
                Ok(rep) => (
                    200,
                    format!(
                        "{{\"winner_branch_id\":{},\"group_id\":{},\"promoted_blocks\":{},\"pruned_branches\":{},\"freed_blocks\":{},\"copy_bytes\":{}}}",
                        rep.winner_branch_id,
                        rep.group_id,
                        rep.promoted_blocks.len(),
                        rep.pruned_branches,
                        rep.freed_blocks,
                        rep.copy_bytes,
                    ),
                ),
                Err(e) => err_resp(422, "commit_failed", e),
            }
        }
        _ => err_resp(422, "invalid_action", "expected action 'attach', 'fork', 'append', or 'commit'"),
    }
}

fn read_daemon_v42_telemetry_json() -> Option<JsonValue> {
    let p = match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir).join("daehan").join("v42_telemetry.json"),
        _ => PathBuf::from(".tmp").join("daehan").join("v42_telemetry.json"),
    };
    let raw = std::fs::read_to_string(p).ok()?;
    parse_json(&raw).ok()
}

/// Load persisted [`UserIdleBudget`] from `path`, defaulting cleanly on missing or invalid data.
#[must_use]
pub fn load_user_idle_budget_from_path(path: &Path) -> UserIdleBudget {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| parse_user_idle_budget_json(&raw).ok())
        .unwrap_or_default()
}

/// Runtime path for the coupled user idle/reserve dial JSON (`idle_budget.json`).
#[must_use]
pub fn idle_budget_file_path() -> PathBuf {
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir).join("daehan").join("idle_budget.json"),
        _ => PathBuf::from(".tmp").join("daehan").join("idle_budget.json"),
    }
}

/// Baseline 12 GiB preview telemetry input used when `daehand` is offline or has not yet applied a
/// newly posted coupled dial update.
#[must_use]
pub const fn default_12gb_preview_input() -> CoupledTierInput {
    CoupledTierInput {
        vram_total_mib: 12_282.0,
        current_vram_free_mib: 1_515.0,
        current_vq_chunks: 64,
        max_vq_chunks: 100,
        max_ple_mib: 2_048.0,
        is_idle_expired: false,
    }
}

/// Validate optional `reserve_pct` / `idle_timeout_secs` fields on `POST /v1/os/arbiter` and
/// atomically persist `$XDG_RUNTIME_DIR/daehan/idle_budget.json` when updated.
pub fn sync_coupled_idle_post(
    val: &JsonValue,
    current: &mut UserIdleBudget,
) -> Result<bool, (u16, String)> {
    sync_coupled_idle_post_to_path(val, current, &idle_budget_file_path())
}

/// Validate optional `reserve_pct` / `idle_timeout_secs` fields on `POST /v1/os/arbiter` and
/// atomically persist `path` when updated.
pub fn sync_coupled_idle_post_to_path(
    val: &JsonValue,
    current: &mut UserIdleBudget,
    path: &Path,
) -> Result<bool, (u16, String)> {
    let mut updated = false;
    let mut next = *current;
    if let Some(rp_val) = val.get("reserve_pct") {
        let Some(rp) = rp_val
            .as_f64()
            .filter(|v| v.is_finite() && *v >= MIN_USER_RESERVE_PCT && *v <= MAX_USER_RESERVE_PCT)
        else {
            return Err(err_resp(
                422,
                "invalid_reserve_pct",
                "reserve_pct must be a finite number in 12.0..=80.0",
            ));
        };
        next.reserve_pct = rp;
        updated = true;
    }
    if let Some(to_val) = val.get("idle_timeout_secs") {
        let Some(to) = to_val
            .as_u64()
            .filter(|v| (MIN_IDLE_TIMEOUT_SECS..=MAX_IDLE_TIMEOUT_SECS).contains(v))
        else {
            return Err(err_resp(
                422,
                "invalid_idle_timeout_secs",
                "idle_timeout_secs must be an integer in 5..=86400",
            ));
        };
        next.idle_timeout_secs = to;
        updated = true;
    }
    if updated {
        *current = next;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let payload = format_user_idle_budget_json(next);
        let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
        if std::fs::write(&tmp_path, &payload).is_ok() {
            if std::fs::rename(&tmp_path, &path).is_err() {
                let _ = std::fs::write(&path, &payload);
                let _ = std::fs::remove_file(&tmp_path);
            }
        } else {
            let _ = std::fs::write(&path, &payload);
        }
    }
    Ok(updated)
}

/// Format leading-comma coupled idle-dial telemetry fields for `GET/POST /v1/os/arbiter`.
#[must_use]
pub fn format_coupled_idle_telemetry_fields(budget: UserIdleBudget) -> String {
    let budget = budget.sanitized();
    let preview = compute_coupled_idle_tier_plan(budget, default_12gb_preview_input());
    let live = read_daemon_v42_telemetry_json();
    let live_vram_free_mib = live
        .as_ref()
        .and_then(|j| j.get("live_vram_free_mib"))
        .and_then(JsonValue::as_f64)
        .unwrap_or(1_515.0);
    let active_vq_chunks = live
        .as_ref()
        .and_then(|j| j.get("active_vq_chunks"))
        .and_then(JsonValue::as_u64)
        .map_or(preview.target_vq_chunks, |v| v as usize);
    let telemetry_matches = live.as_ref().is_some_and(|j| {
        let rp_ok = j
            .get("reserve_pct")
            .and_then(JsonValue::as_f64)
            .is_some_and(|rp| (rp - budget.reserve_pct).abs() <= 0.1);
        let to_ok = j
            .get("idle_timeout_secs")
            .and_then(JsonValue::as_u64)
            .is_some_and(|to| to == budget.idle_timeout_secs);
        rp_ok && to_ok
    });
    let tier3_attached = live
        .as_ref()
        .and_then(|j| match j.get("tier3_attached") {
            Some(JsonValue::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);

    let (
        is_idle_expired,
        target_vram_free_mib,
        target_vq_chunks,
        target_ram_slab_reclaim,
        target_ple_budget_mib,
        ssd_tier3_prefetch_active,
        ssd_lookahead_layers,
        estimated_speed_ratio,
    ) = if telemetry_matches {
        let j = live.as_ref().expect("checked");
        let bool_or = |k: &str, d: bool| match j.get(k) {
            Some(JsonValue::Bool(b)) => *b,
            _ => d,
        };
        (
            bool_or("is_idle_expired", preview.is_idle_expired),
            j.get("target_vram_free_mib")
                .and_then(JsonValue::as_f64)
                .unwrap_or(preview.target_vram_free_mib),
            j.get("target_vq_chunks")
                .and_then(JsonValue::as_u64)
                .map_or(preview.target_vq_chunks, |v| v as usize),
            bool_or("target_ram_slab_reclaim", preview.target_ram_slab_reclaim),
            j.get("target_ple_budget_mib")
                .and_then(JsonValue::as_f64)
                .unwrap_or(preview.target_ple_budget_mib),
            bool_or(
                "ssd_tier3_prefetch_active",
                preview.ssd_tier3_prefetch_active,
            ),
            j.get("ssd_lookahead_layers")
                .and_then(JsonValue::as_u64)
                .map_or(preview.ssd_lookahead_layers, |v| v as usize),
            j.get("estimated_speed_ratio")
                .and_then(JsonValue::as_f64)
                .map_or(preview.estimated_speed_ratio, |v| v as f32),
        )
    } else {
        (
            preview.is_idle_expired,
            preview.target_vram_free_mib,
            preview.target_vq_chunks,
            preview.target_ram_slab_reclaim,
            preview.target_ple_budget_mib,
            preview.ssd_tier3_prefetch_active,
            preview.ssd_lookahead_layers,
            preview.estimated_speed_ratio,
        )
    };

    format!(
        ",\"reserve_pct\":{:.1},\"idle_timeout_secs\":{},\"is_idle_expired\":{},\"target_vram_free_mib\":{:.1},\"live_vram_free_mib\":{:.1},\"active_vq_chunks\":{},\"target_vq_chunks\":{},\"target_ram_slab_reclaim\":{},\"target_ple_budget_mib\":{:.1},\"ssd_tier3_prefetch_active\":{},\"ssd_tier3_attached\":{},\"ssd_lookahead_layers\":{},\"estimated_speed_ratio\":{:.3}",
        budget.reserve_pct,
        budget.idle_timeout_secs,
        is_idle_expired,
        target_vram_free_mib,
        live_vram_free_mib,
        active_vq_chunks,
        target_vq_chunks,
        target_ram_slab_reclaim,
        target_ple_budget_mib,
        ssd_tier3_prefetch_active,
        tier3_attached,
        ssd_lookahead_layers,
        estimated_speed_ratio,
    )
}

fn handle_vision_fovea(state: &OsBusV42State, method: &str) -> (u16, String) {
    if method != "GET" {
        return err_resp(405, "method_not_allowed", "expected GET");
    }
    let sel = state.fovea_selector.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = sel.config();
    let imp = state.dmabuf_importer.lock().unwrap_or_else(|e| e.into_inner());
    let tel = imp.telemetry();
    let live = read_daemon_v42_telemetry_json();
    let last_savings = live
        .as_ref()
        .and_then(|j| j.get("fovea_savings_pct"))
        .and_then(JsonValue::as_f64)
        .map(|v| v as f32)
        .unwrap_or_else(|| *state.last_fovea_savings_pct.lock().unwrap_or_else(|e| e.into_inner()));
    let dmabuf_supported = live
        .as_ref()
        .and_then(|j| j.get("dmabuf_cuda_supported"))
        .and_then(|v| match v {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or_else(|| imp.supports_zero_copy());
    let last_err = match tel.last_error.as_deref() {
        Some(e) => json_escape_str(e),
        None => "null".to_owned(),
    };
    let multiws = format_multiws_fovea_fields(state, live.as_ref());
    (
        200,
        format!(
            "{{\"tile_size\":{},\"diff_threshold\":{},\"high_motion_fallback_ratio\":{:.2},\"max_tiles\":{},\"last_savings_pct\":{:.2},\"dmabuf_cuda_supported\":{},\"imports_attempted\":{},\"zero_copy_succeeded\":{},\"fallback_count\":{},\"last_error\":{}{}}}",
            cfg.tile_size,
            cfg.diff_threshold,
            cfg.high_motion_fallback_ratio,
            cfg.max_tiles,
            last_savings,
            dmabuf_supported,
            tel.imports_attempted,
            tel.zero_copy_succeeded,
            tel.fallback_count,
            last_err,
            multiws,
        ),
    )
}

fn handle_tier3(state: &OsBusV42State, method: &str) -> (u16, String) {
    if method != "GET" {
        return err_resp(405, "method_not_allowed", "expected GET");
    }
    let tel = state.tier3_telemetry.lock().unwrap_or_else(|e| e.into_inner());
    let live = read_daemon_v42_telemetry_json();
    let partlabel_present = Path::new(RAW_HIPPOCAMPUS_PARTLABEL_PATH).exists();
    let live_requests = live
        .as_ref()
        .and_then(|j| j.get("tier3_requests_submitted"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(tel.requests_submitted);
    let live_hits = live
        .as_ref()
        .and_then(|j| j.get("tier3_cache_hits"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(tel.cache_hits);
    let live_lookahead = live
        .as_ref()
        .and_then(|j| j.get("ssd_lookahead_layers"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let tier3_attached = live
        .as_ref()
        .and_then(|j| match j.get("tier3_attached") {
            Some(JsonValue::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    (
        200,
        format!(
            "{{\"raw_partlabel_present\":{},\"attached\":{},\"lookahead_layers\":{},\"requests_submitted\":{},\"cache_hits\":{},\"cache_misses\":{},\"sync_fallbacks\":{},\"crc_failures\":{},\"bytes_prefetched\":{},\"last_prefetch_us\":{}}}",
            partlabel_present,
            tier3_attached,
            live_lookahead,
            live_requests,
            live_hits,
            tel.cache_misses,
            tel.sync_fallbacks,
            tel.crc_failures,
            tel.bytes_prefetched,
            tel.last_prefetch_us,
        ),
    )
}

/// Dispatches Wave 8-2 `/v1/os/{kv-hub,kv-hub/branch,vision/fovea,tier3,models*,fs/*}` routes with query.
#[must_use]
pub fn handle_os_bus_v42_route_q(
    state: &OsBusV42State,
    method: &str,
    route: &str,
    query: &str,
    body: &str,
) -> Option<(u16, String)> {
    if let Some(resp) = handle_os_models_route(&state.models, method, route, query, body) {
        return Some(resp);
    }
    if let Some(resp) = handle_os_fs_route(&state.models, method, route, query, body) {
        return Some(resp);
    }
    if let Some(resp) = handle_os_comp_route(state, method, route, body) {
        return Some(resp);
    }
    match route {
        "/v1/os/kv-hub" => Some(handle_kv_hub(state, method)),
        "/v1/os/kv-hub/branch" => Some(handle_kv_hub_branch(state, method, body)),
        "/v1/os/vision/fovea" => Some(handle_vision_fovea(state, method)),
        "/v1/os/tier3" => Some(handle_tier3(state, method)),
        "/v1/os/events" => Some(handle_os_events_route(&state.events, method, query)),
        "/v1/os/game-mode" => Some(handle_os_game_mode_v42_only(state, method, body)),
        _ => None,
    }
}

/// Dispatches Wave 8-2 `/v1/os/{kv-hub,kv-hub/branch,vision/fovea,tier3,models*}` routes.
#[must_use]
pub fn handle_os_bus_v42_route(
    state: &OsBusV42State,
    method: &str,
    route: &str,
    body: &str,
) -> Option<(u16, String)> {
    handle_os_bus_v42_route_q(state, method, route, "", body)
}
