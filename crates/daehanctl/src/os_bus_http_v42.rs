#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Companion `/v1/os/*` HTTP routes for DAEHAN v4.2 Wave 8-2:
//! - `GET /v1/os/kv-hub` & `POST /v1/os/kv-hub/branch` (`SharedKvHub` + speculative branching)
//! - `GET /v1/os/vision/fovea` (`FoveaTileSelector` + `DmabufZeroCopyImporter` telemetry)
//! - `GET /v1/os/tier3` (`Tier3PrefetchTelemetry` + raw hippocampus readiness)

use std::path::Path;
use std::sync::Mutex;

use daehan_core::{
    json_escape_str, parse_json, BlockKey, FoveaConfig, FoveaTileSelector, JsonValue, SharedKvHub,
};
use daehan_cortex_gpu::DmabufZeroCopyImporter;
use daehan_slab::Tier3PrefetchTelemetry;

const RAW_HIPPOCAMPUS_PARTLABEL_PATH: &str = "/dev/disk/by-partlabel/daehan-hippocampus";

/// Runtime state for Wave 8-2 `/v1/os/{kv-hub,kv-hub/branch,vision/fovea,tier3}` routes.
pub struct OsBusV42State {
    pub kv_hub: Mutex<SharedKvHub>,
    pub fovea_selector: Mutex<FoveaTileSelector>,
    pub dmabuf_importer: Mutex<DmabufZeroCopyImporter>,
    pub tier3_telemetry: Mutex<Tier3PrefetchTelemetry>,
    pub last_fovea_savings_pct: Mutex<f32>,
}

impl Default for OsBusV42State {
    fn default() -> Self {
        Self::new()
    }
}

impl OsBusV42State {
    #[must_use]
    pub fn new() -> Self {
        Self {
            kv_hub: Mutex::new(SharedKvHub::new()),
            fovea_selector: Mutex::new(FoveaTileSelector::new(FoveaConfig::default())),
            dmabuf_importer: Mutex::new(DmabufZeroCopyImporter::new()),
            tier3_telemetry: Mutex::new(Tier3PrefetchTelemetry::default()),
            last_fovea_savings_pct: Mutex::new(0.0),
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
                            "{{\"client_id\":{},\"attached_blocks\":{},\"tip_hi\":{},\"tip_lo\":{},\"shared_hits\":{},\"duplicate_blocks\":{}}}",
                            json_escape_str(client_id),
                            keys.len(),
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
                val.get("parent_hi").and_then(JsonValue::as_u64).unwrap_or(0),
                val.get("parent_lo").and_then(JsonValue::as_u64).unwrap_or(0),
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
        Some(dir) if !dir.is_empty() => std::path::PathBuf::from(dir).join("daehan").join("v42_telemetry.json"),
        _ => std::path::PathBuf::from(".tmp").join("daehan").join("v42_telemetry.json"),
    };
    let raw = std::fs::read_to_string(p).ok()?;
    parse_json(&raw).ok()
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
    (
        200,
        format!(
            "{{\"tile_size\":{},\"diff_threshold\":{},\"high_motion_fallback_ratio\":{:.2},\"max_tiles\":{},\"last_savings_pct\":{:.2},\"dmabuf_cuda_supported\":{},\"imports_attempted\":{},\"zero_copy_succeeded\":{},\"fallback_count\":{},\"last_error\":{}}}",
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
    (
        200,
        format!(
            "{{\"raw_partlabel_present\":{},\"lookahead_layers\":3,\"requests_submitted\":{},\"cache_hits\":{},\"cache_misses\":{},\"sync_fallbacks\":{},\"crc_failures\":{},\"bytes_prefetched\":{},\"last_prefetch_us\":{}}}",
            partlabel_present,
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

/// Dispatches Wave 8-2 `/v1/os/{kv-hub,kv-hub/branch,vision/fovea,tier3}` routes.
#[must_use]
pub fn handle_os_bus_v42_route(
    state: &OsBusV42State,
    method: &str,
    route: &str,
    body: &str,
) -> Option<(u16, String)> {
    match route {
        "/v1/os/kv-hub" => Some(handle_kv_hub(state, method)),
        "/v1/os/kv-hub/branch" => Some(handle_kv_hub_branch(state, method, body)),
        "/v1/os/vision/fovea" => Some(handle_vision_fovea(state, method)),
        "/v1/os/tier3" => Some(handle_tier3(state, method)),
        _ => None,
    }
}
