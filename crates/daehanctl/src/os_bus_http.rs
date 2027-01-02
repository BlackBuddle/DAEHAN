// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Self-contained `/v1/os/*` HTTP route handler and runtime state (`OsBusState`) for
//! DAEHAN v4.2 parallel workspaces, concurrent input dispatch, OS port scanning/allocation/
//! proxying, app surface discovery, unified `GuardHarness` toggling, and arbiter status
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use daehan_contract::{
    GuardAuditEvent, GuardMode, GuardProfile, OsAppSurface, OsPortAllocRequest, OsPortAllocResult,
    OsPortEntry, OsPortProxyRequest, OsSettings, ParallelInputBatch, ParallelInputOp, ParallelInputResult,
    ParallelWorkspaceId, ParallelWorkspaceSpec, ParallelWorkspaceStatus, WorkspaceBackendKind,
    MAX_PARALLEL_WORKSPACES,
};
use daehan_core::{
    compute_coupled_idle_tier_plan, json_escape_str, parse_json, JsonValue, UserIdleBudget,
};
use daehan_gate::{GateSocketClient, GuardHarness, OsPortController, ParallelWorkspacePool};

use crate::os_bus_http_v42::{
    default_12gb_preview_input, format_coupled_idle_telemetry_fields, handle_os_bus_v42_route_q,
    idle_budget_file_path, load_user_idle_budget_from_path, sync_coupled_idle_post_to_path,
    OsBusV42State,
};
use crate::os_settings_http::{apply_startup_os_settings, default_os_settings_path, handle_os_settings_route, sync_os_settings_from_arbiter, sync_os_settings_from_guard};

/// Shared runtime snapshot for `/v1/os/arbiter` (wired to live `daehand` telemetry by coordinator).
#[derive(Debug, Clone, PartialEq)]
pub struct OsArbiterSnapshot {
    pub lease_pinned: bool,
    pub lease_ttl_ms: u32,
    pub seat0_human_active: bool,
    pub rt_robot_active: bool,
    pub hard_floor_active: bool,
    pub policy_override_active: bool,
    pub cpu_ai_core_pct: u8,
    pub vram_target_delta_chunks: i16,
    pub evicted_bytes_last_tick: u64,
    pub pin_reason: String,
    pub idle_budget: UserIdleBudget,
}

impl Default for OsArbiterSnapshot {
    fn default() -> Self {
        Self {
            lease_pinned: false,
            lease_ttl_ms: 0,
            seat0_human_active: false,
            rt_robot_active: false,
            hard_floor_active: false,
            policy_override_active: false,
            cpu_ai_core_pct: 50,
            vram_target_delta_chunks: 0,
            evicted_bytes_last_tick: 0,
            pin_reason: String::new(),
            idle_budget: UserIdleBudget::default(),
        }
    }
}

/// Shared state backing all `/v1/os/*` HTTP routes inside `daehanctl`.
pub struct OsBusState {
    pub workspaces: Mutex<ParallelWorkspacePool>,
    pub ports: Mutex<OsPortController>,
    pub guard: Mutex<GuardHarness>,
    pub arbiter: Arc<Mutex<OsArbiterSnapshot>>,
    pub idle_budget_path: PathBuf,
    pub gate_agent_sock: Option<PathBuf>,
    pub gate_approve_sock: Option<PathBuf>,
    pub v42: OsBusV42State,
    pub os_settings: Mutex<OsSettings>,
    pub os_settings_path: PathBuf,
}

impl OsBusState {
    #[must_use]
    pub fn new(profile: GuardProfile, mode: GuardMode) -> Self {
        let pool = match std::env::var_os("DAEHAN_PARALLEL_SEAT_HELPER") {
            Some(p) if !p.is_empty() => ParallelWorkspacePool::with_helper_bin(PathBuf::from(p)),
            _ => ParallelWorkspacePool::new(),
        };
        let gate_agent_sock = std::env::var_os("DAEHAN_GATE_AGENT_SOCK")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let gate_approve_sock = std::env::var_os("DAEHAN_GATE_APPROVE_SOCK")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let budget_path = idle_budget_file_path();
        let os_settings_path = default_os_settings_path();
        let initial_snap = OsArbiterSnapshot {
            idle_budget: load_user_idle_budget_from_path(&budget_path),
            ..OsArbiterSnapshot::default()
        };
        let state = Self {
            workspaces: Mutex::new(pool),
            ports: Mutex::new(OsPortController::new()),
            guard: Mutex::new(GuardHarness::new(profile, mode)),
            arbiter: Arc::new(Mutex::new(initial_snap)),
            idle_budget_path: budget_path,
            gate_agent_sock,
            gate_approve_sock,
            v42: OsBusV42State::new(),
            os_settings: Mutex::new(OsSettings::default_for_profile(profile)),
            os_settings_path,
        };
        apply_startup_os_settings(&state, profile, mode);
        state
    }

    #[must_use]
    pub fn desktop_default() -> Self {
        Self::new(
            GuardProfile::Desktop,
            GuardMode::default_for_profile(GuardProfile::Desktop),
        )
    }

    #[must_use]
    pub fn saebyeok_default() -> Self {
        Self::new(
            GuardProfile::Saebyeok,
            GuardMode::default_for_profile(GuardProfile::Saebyeok),
        )
    }
}

impl Default for OsBusState {
    fn default() -> Self {
        Self::desktop_default()
    }
}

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

fn parse_obj(body: &str) -> Result<JsonValue, (u16, String)> {
    let val = parse_json(body)
        .map_err(|e| err_resp(400, "invalid_json", &format!("malformed JSON: {e}")))?;
    if val.as_object().is_none() {
        return Err(err_resp(400, "expected_object", "JSON object required"));
    }
    Ok(val)
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key && !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn format_workspace_status_json(ws: &ParallelWorkspaceStatus) -> String {
    format!(
        "{{\"id\":{},\"label\":{},\"backend\":{},\"wayland_display\":{},\"seat_id\":{},\"pid\":{},\"alive\":{},\"seat0_isolated\":{},\"inputs_dispatched\":{},\"last_output_preview\":{}}}",
        ws.id.get(),
        json_escape_str(&ws.label),
        json_escape_str(ws.backend.as_str()),
        json_escape_str(&ws.wayland_display),
        json_escape_str(&ws.seat_id),
        ws.pid,
        ws.alive,
        ws.seat0_isolated,
        ws.inputs_dispatched,
        json_escape_str(&ws.last_output_preview),
    )
}

fn format_input_result_json(res: &ParallelInputResult) -> String {
    let err_json = res
        .error
        .as_deref()
        .map_or_else(|| "null".to_owned(), json_escape_str);
    format!(
        "{{\"workspace_id\":{},\"ok\":{},\"output\":{},\"error\":{err_json},\"elapsed_us\":{}}}",
        res.workspace_id.get(),
        res.ok,
        json_escape_str(&res.output),
        res.elapsed_us,
    )
}

fn format_port_entry_json(p: &OsPortEntry) -> String {
    let pid_json = p.pid.map_or_else(|| "null".to_owned(), |v| v.to_string());
    format!(
        "{{\"proto\":{},\"local_addr\":{},\"local_port\":{},\"state\":{},\"pid\":{pid_json},\"managed_by_daehan\":{}}}",
        json_escape_str(&p.proto),
        json_escape_str(&p.local_addr),
        p.local_port,
        json_escape_str(&p.state),
        p.managed_by_daehan,
    )
}

fn format_port_alloc_json(r: &OsPortAllocResult) -> String {
    let pref_json = r
        .preferred_port
        .map_or_else(|| "null".to_owned(), |v| v.to_string());
    format!(
        "{{\"allocated_port\":{},\"preferred_port\":{pref_json},\"conflict_avoided\":{},\"label\":{}}}",
        r.allocated_port,
        r.conflict_avoided,
        json_escape_str(&r.label),
    )
}

fn format_app_surface_json(s: &OsAppSurface) -> String {
    let disp_json = s
        .wayland_display
        .as_deref()
        .map_or_else(|| "null".to_owned(), json_escape_str);
    let pid_json = s.pid.map_or_else(|| "null".to_owned(), |v| v.to_string());
    let affs: Vec<String> = s.affordances.iter().map(|a| json_escape_str(a)).collect();
    format!(
        "{{\"id\":{},\"kind\":{},\"title\":{},\"wayland_display\":{disp_json},\"pid\":{pid_json},\"affordances\":[{}]}}",
        json_escape_str(&s.id),
        json_escape_str(&s.kind),
        json_escape_str(&s.title),
        affs.join(","),
    )
}

fn format_audit_event_json(ev: &GuardAuditEvent) -> String {
    format!(
        "{{\"seq\":{},\"mono_ms\":{},\"check_kind\":{},\"mode\":{},\"reason\":{},\"detail\":{}}}",
        ev.seq,
        ev.mono_ms,
        json_escape_str(ev.check_kind.as_str()),
        json_escape_str(ev.mode.as_str()),
        json_escape_str(&ev.reason),
        json_escape_str(&ev.detail),
    )
}

fn format_arbiter_snapshot_json(snap: &OsArbiterSnapshot) -> String {
    let coupled = format_coupled_idle_telemetry_fields(snap.idle_budget);
    format!(
        "{{\"lease_pinned\":{},\"lease_ttl_ms\":{},\"seat0_human_active\":{},\"rt_robot_active\":{},\"hard_floor_active\":{},\"policy_override_active\":{},\"cpu_ai_core_pct\":{},\"vram_target_delta_chunks\":{},\"evicted_bytes_last_tick\":{},\"pin_reason\":{}{}}}",
        snap.lease_pinned,
        snap.lease_ttl_ms,
        snap.seat0_human_active,
        snap.rt_robot_active,
        snap.hard_floor_active,
        snap.policy_override_active,
        snap.cpu_ai_core_pct,
        snap.vram_target_delta_chunks,
        snap.evicted_bytes_last_tick,
        json_escape_str(&snap.pin_reason),
        coupled,
    )
}

fn parse_workspace_spec(body: &str) -> Result<ParallelWorkspaceSpec, (u16, String)> {
    let val = parse_obj(body)?;
    let obj = val.as_object().expect("checked object");
    let raw_id = obj
        .get("id")
        .and_then(JsonValue::as_u64)
        .and_then(|v| u8::try_from(v).ok())
        .and_then(ParallelWorkspaceId::new)
        .ok_or_else(|| err_resp(422, "invalid_workspace_id", "field 'id' must be 1..=8"))?;
    let program = obj
        .get("program")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| err_resp(422, "missing_program", "non-empty 'program' string required"))?
        .to_owned();
    let label = obj.get("label").and_then(JsonValue::as_str).unwrap_or(&program).to_owned();
    let backend = match obj.get("backend").and_then(JsonValue::as_str) {
        None => WorkspaceBackendKind::PipedInteractive,
        Some(raw) => WorkspaceBackendKind::parse_str(raw).ok_or_else(|| {
            err_resp(422, "invalid_backend", "expected piped_interactive, pty, or headless_wayland")
        })?,
    };
    let mut args = Vec::new();
    if let Some(arr) = obj.get("args").and_then(JsonValue::as_array) {
        for item in arr {
            args.push(
                item.as_str()
                    .ok_or_else(|| err_resp(422, "invalid_args", "'args' entries must be strings"))?
                    .to_owned(),
            );
        }
    }
    let mut env_pairs = Vec::new();
    if let Some(env_obj) = obj.get("env").and_then(JsonValue::as_object) {
        for (k, v) in env_obj {
            let sv = v
                .as_str()
                .ok_or_else(|| err_resp(422, "invalid_env", "'env' values must be strings"))?;
            env_pairs.push((k.clone(), sv.to_owned()));
        }
    }
    let wayland_display = obj.get("wayland_display").and_then(JsonValue::as_str).map(ToOwned::to_owned);
    Ok(ParallelWorkspaceSpec { id: raw_id, label, backend, program, args, env_pairs, wayland_display })
}

fn parse_parallel_batch(body: &str) -> Result<ParallelInputBatch, (u16, String)> {
    let val = parse_obj(body)?;
    let obj = val.as_object().expect("checked object");
    let seat0_human_active = matches!(obj.get("seat0_human_active"), Some(JsonValue::Bool(true)));
    let raw_ops = obj
        .get("ops")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| err_resp(422, "missing_ops", "'ops' array is required"))?;
    let mut ops = Vec::with_capacity(raw_ops.len());
    for entry in raw_ops {
        let item = entry
            .as_object()
            .ok_or_else(|| err_resp(422, "invalid_op", "each op must be an object"))?;
        let ws_id = item
            .get("workspace_id")
            .or_else(|| item.get("id"))
            .and_then(JsonValue::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .and_then(ParallelWorkspaceId::new)
            .ok_or_else(|| err_resp(422, "invalid_workspace_id", "op 'workspace_id' must be 1..=8"))?;
        let op_kind = item.get("op").and_then(JsonValue::as_str).unwrap_or("send_line").to_ascii_lowercase();
        let op = match op_kind.as_str() {
            "send_line" => ParallelInputOp::SendLine {
                text: item
                    .get("text")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| err_resp(422, "missing_text", "send_line requires 'text'"))?
                    .to_owned(),
            },
            "send_bytes" => ParallelInputOp::SendBytes {
                data_hex: item
                    .get("data_hex")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| err_resp(422, "missing_data_hex", "send_bytes requires 'data_hex'"))?
                    .to_owned(),
            },
            "key_chord" => {
                let arr = item
                    .get("keys")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| err_resp(422, "missing_keys", "key_chord requires 'keys'"))?;
                let mut keys = Vec::with_capacity(arr.len());
                for k in arr {
                    keys.push(
                        k.as_str()
                            .ok_or_else(|| err_resp(422, "invalid_keys", "keys must be strings"))?
                            .to_owned(),
                    );
                }
                ParallelInputOp::KeyChord { keys }
            }
            "wait_read" => ParallelInputOp::WaitRead {
                timeout_ms: item.get("timeout_ms").and_then(JsonValue::as_u64).unwrap_or(250),
            },
            other => return Err(err_resp(422, "invalid_op_kind", &format!("unknown input op '{other}'"))),
        };
        ops.push((ws_id, op));
    }
    Ok(ParallelInputBatch { ops, seat0_human_active })
}

fn extract_u16_target(query: &str, body: &str, key: &str) -> Option<u16> {
    if let Some(raw) = query_param(query, key) {
        if let Ok(v) = raw.parse::<u16>() {
            return Some(v);
        }
    }
    if !body.trim().is_empty() {
        if let Ok(val) = parse_json(body) {
            if let Some(v) = val.get(key).and_then(JsonValue::as_u64) {
                return u16::try_from(v).ok();
            }
        }
    }
    None
}

fn handle_workspaces(state: &OsBusState, method: &str, query: &str, body: &str) -> (u16, String) {
    match method {
        "GET" => {
            if query_param(query, "source") == Some("gate") {
                if let Some(ref sock) = state.gate_agent_sock {
                    if let Ok(mut cli) = GateSocketClient::connect_agent(sock, Duration::from_secs(2)) {
                        if let Ok(json) = cli.os_workspace_list() {
                            return (200, json);
                        }
                    }
                }
            }
            let mut pool = state.workspaces.lock().unwrap_or_else(|e| e.into_inner());
            let items: Vec<String> = pool.list_workspaces().iter().map(format_workspace_status_json).collect();
            (200, format!("{{\"workspaces\":[{}],\"count\":{},\"max_workspaces\":{MAX_PARALLEL_WORKSPACES}}}", items.join(","), items.len()))
        }
        "POST" => {
            let spec = match parse_workspace_spec(body) {
                Ok(s) => s,
                Err(resp) => return resp,
            };
            let mut pool = state.workspaces.lock().unwrap_or_else(|e| e.into_inner());
            match pool.spawn_workspace(spec) {
                Ok(status) => (201, format_workspace_status_json(&status)),
                Err(err) => err_resp(400, "workspace_spawn_failed", &err.to_string()),
            }
        }
        "DELETE" => {
            let Some(raw_id) = extract_u16_target(query, body, "id")
                .and_then(|v| u8::try_from(v).ok())
                .and_then(ParallelWorkspaceId::new)
            else {
                return err_resp(400, "invalid_workspace_id", "provide valid workspace id (1..=8)");
            };
            let mut pool = state.workspaces.lock().unwrap_or_else(|e| e.into_inner());
            let closed = pool.close_workspace(raw_id);
            let remaining = pool.workspace_count();
            (if closed { 200 } else { 404 }, format!("{{\"closed\":{closed},\"id\":{},\"remaining_workspaces\":{remaining}}}", raw_id.get()))
        }
        _ => err_resp(405, "method_not_allowed", "expected GET, POST, or DELETE"),
    }
}

fn handle_ports(state: &OsBusState, method: &str, query: &str, body: &str) -> (u16, String) {
    match method {
        "GET" => {
            if query_param(query, "source") == Some("gate") {
                if let Some(ref sock) = state.gate_agent_sock {
                    if let Ok(mut cli) = GateSocketClient::connect_agent(sock, Duration::from_secs(2)) {
                        if let Ok(json) = cli.os_port_scan() {
                            return (200, json);
                        }
                    }
                }
            }
            let ctrl = state.ports.lock().unwrap_or_else(|e| e.into_inner());
            let items: Vec<String> = ctrl.scan_ports().iter().map(format_port_entry_json).collect();
            (200, format!("{{\"ports\":[{}],\"count\":{}}}", items.join(","), items.len()))
        }
        "POST" => {
            let val = match parse_obj(body) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let obj = val.as_object().expect("checked object");
            let action = obj.get("action").and_then(JsonValue::as_str).unwrap_or("alloc").to_ascii_lowercase();
            let label = obj.get("label").and_then(JsonValue::as_str).unwrap_or("daehan-os-bus").to_owned();
            let mut ctrl = state.ports.lock().unwrap_or_else(|e| e.into_inner());
            match action.as_str() {
                "alloc" => {
                    let preferred_port = obj.get("preferred_port").and_then(JsonValue::as_u64).and_then(|v| u16::try_from(v).ok());
                    match ctrl.allocate_free_port(OsPortAllocRequest { preferred_port, label }) {
                        Ok(res) => (201, format_port_alloc_json(&res)),
                        Err(e) => err_resp(500, "port_alloc_failed", &e.to_string()),
                    }
                }
                "proxy" => {
                    let listen_port = obj.get("listen_port").and_then(JsonValue::as_u64).and_then(|v| u16::try_from(v).ok());
                    let Some(target_port) = obj
                        .get("target_port")
                        .and_then(JsonValue::as_u64)
                        .and_then(|v| u16::try_from(v).ok())
                        .filter(|&p| p > 0)
                    else {
                        return err_resp(422, "invalid_target_port", "'target_port' must be in 1..=65535");
                    };
                    match ctrl.start_proxy(OsPortProxyRequest { listen_port, target_port, label }) {
                        Ok(entry) => (201, format_port_entry_json(&entry)),
                        Err(e) => err_resp(400, "proxy_start_failed", &e.to_string()),
                    }
                }
                other => err_resp(422, "invalid_action", &format!("unknown ports action '{other}'")),
            }
        }
        "DELETE" => {
            let Some(port) = extract_u16_target(query, body, "port").filter(|&p| p > 0) else {
                return err_resp(400, "invalid_port", "provide valid port (1..=65535)");
            };
            let mut ctrl = state.ports.lock().unwrap_or_else(|e| e.into_inner());
            let stopped = ctrl.stop_proxy(port);
            (if stopped { 200 } else { 404 }, format!("{{\"stopped\":{stopped},\"port\":{port}}}"))
        }
        _ => err_resp(405, "method_not_allowed", "expected GET, POST, or DELETE"),
    }
}

fn handle_guard(state: &OsBusState, method: &str, body: &str) -> (u16, String) {
    match method {
        "GET" => {
            if let Some(ref sock) = state.gate_agent_sock {
                if let Ok(mut cli) = GateSocketClient::connect_agent(sock, Duration::from_secs(2)) {
                    if let Ok((mode, _, _)) = cli.os_guard_get() {
                        let mut guard = state.guard.lock().unwrap_or_else(|e| e.into_inner());
                        guard.set_mode(mode);
                    }
                }
            }
            let guard = state.guard.lock().unwrap_or_else(|e| e.into_inner());
            let events = guard.audit_events();
            let ev_json: Vec<String> = events.iter().map(format_audit_event_json).collect();
            (200, format!("{{\"mode\":{},\"profile\":{},\"audit_count\":{},\"audit_events\":[{}]}}", json_escape_str(guard.mode().as_str()), json_escape_str(guard.profile().as_str()), events.len(), ev_json.join(",")))
        }
        "POST" => {
            let val = match parse_obj(body) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let Some(mode) = val.get("mode").and_then(JsonValue::as_str).and_then(GuardMode::parse_str) else {
                return err_resp(422, "invalid_guard_mode", "'mode' must be 'off', 'audit', or 'enforce'");
            };
            {
                let guard = state.guard.lock().unwrap_or_else(|e| e.into_inner());
                if guard.profile() == GuardProfile::Saebyeok && mode == GuardMode::Off {
                    return err_resp(
                        403,
                        "saebyeok_guard_off_forbidden",
                        "GuardMode::Off is forbidden in saebyeok robotics profile",
                    );
                }
            }
            if let Some(ref sock) = state.gate_approve_sock {
                if let Ok(mut cli) = GateSocketClient::connect_approve(sock, Duration::from_secs(2)) {
                    if let Err(err) = cli.os_guard_set(mode) {
                        return err_resp(502, "gate_guard_sync_failed", &err);
                    }
                }
            }
            let mut guard = state.guard.lock().unwrap_or_else(|e| e.into_inner());
            guard.set_mode(mode);
            if mode == GuardMode::Off || matches!(val.get("drain"), Some(JsonValue::Bool(true))) {
                let _ = guard.drain_audit_events();
            }
            let resp = format!("{{\"mode\":{},\"profile\":{},\"audit_count\":{}}}", json_escape_str(guard.mode().as_str()), json_escape_str(guard.profile().as_str()), guard.audit_count());
            drop(guard); sync_os_settings_from_guard(state, mode);
            (200, resp)
        }
        _ => err_resp(405, "method_not_allowed", "expected GET or POST"),
    }
}

fn handle_arbiter(state: &OsBusState, method: &str, body: &str) -> (u16, String) {
    match method {
        "GET" => {
            let snap = state.arbiter.lock().unwrap_or_else(|e| e.into_inner());
            (200, format_arbiter_snapshot_json(&snap))
        }
        "POST" => {
            let val = match parse_obj(body) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let obj = val.as_object().expect("checked object");
            let mut snap = state.arbiter.lock().unwrap_or_else(|e| e.into_inner());
            let mut next_budget = snap.idle_budget;
            let idle_updated =
                match sync_coupled_idle_post_to_path(&val, &mut next_budget, &state.idle_budget_path)
                {
                    Ok(u) => u,
                    Err(e) => return e,
                };
            snap.idle_budget = next_budget;
            if let Some(JsonValue::Bool(b)) = obj.get("lease_pinned") { snap.lease_pinned = *b; }
            if let Some(v) = obj.get("lease_ttl_ms").and_then(JsonValue::as_u64) { snap.lease_ttl_ms = v.min(u64::from(u32::MAX)) as u32; }
            if let Some(JsonValue::Bool(b)) = obj.get("seat0_human_active") { snap.seat0_human_active = *b; }
            if let Some(JsonValue::Bool(b)) = obj.get("rt_robot_active") { snap.rt_robot_active = *b; }
            if let Some(JsonValue::Bool(b)) = obj.get("policy_override_active") { snap.policy_override_active = *b; }
            if let Some(v) = obj.get("cpu_ai_core_pct").and_then(JsonValue::as_u64) {
                snap.cpu_ai_core_pct = v.min(100) as u8;
            } else if idle_updated {
                snap.cpu_ai_core_pct = compute_coupled_idle_tier_plan(snap.idle_budget, default_12gb_preview_input()).cpu_ai_core_pct;
            }
            if let Some(s) = obj.get("pin_reason").and_then(JsonValue::as_str) { snap.pin_reason = s.to_owned(); }
            let (ib, lp, lease_set) = (snap.idle_budget, snap.lease_pinned, matches!(obj.get("lease_pinned"), Some(JsonValue::Bool(_))));
            let resp = format_arbiter_snapshot_json(&snap); drop(snap);
            if idle_updated || lease_set { sync_os_settings_from_arbiter(state, idle_updated, ib, lease_set.then_some(lp)); }
            (200, resp)
        }
        _ => err_resp(405, "method_not_allowed", "expected GET or POST"),
    }
}

/// Dispatches any `/v1/os/*` HTTP request against [`OsBusState`].
/// Returns `None` for any path not starting with `/v1/os/` so `openai_server.rs`
/// can route cleanly in two lines.
#[must_use]
pub fn handle_os_bus_http_request(
    state: &OsBusState,
    method: &str,
    path: &str,
    body: &str,
) -> Option<(u16, String)> {
    if !path.starts_with("/v1/os/") {
        return None;
    }
    let (route, query) = path.split_once('?').unwrap_or((path, ""));
    let resp = match route {
        "/v1/os/workspaces" => handle_workspaces(state, method, query, body),
        "/v1/os/input/parallel" => {
            if method != "POST" {
                err_resp(405, "method_not_allowed", "expected POST")
            } else {
                match parse_parallel_batch(body) {
                    Err(e) => e,
                    Ok(batch) => {
                        let seat0_flag = batch.seat0_human_active;
                        let mut pool = state.workspaces.lock().unwrap_or_else(|e| e.into_inner());
                        let items: Vec<String> = pool.dispatch_parallel_batch(batch).iter().map(format_input_result_json).collect();
                        (200, format!("{{\"seat0_human_active\":{seat0_flag},\"results\":[{}]}}", items.join(",")))
                    }
                }
            }
        }
        "/v1/os/ports" => handle_ports(state, method, query, body),
        "/v1/os/apps" => {
            if method != "GET" {
                err_resp(405, "method_not_allowed", "expected GET")
            } else {
                let pool = state.workspaces.lock().unwrap_or_else(|e| e.into_inner());
                let items: Vec<String> = pool.discover_os_app_surfaces().iter().map(format_app_surface_json).collect();
                (200, format!("{{\"surfaces\":[{}],\"count\":{}}}", items.join(","), items.len()))
            }
        }
        "/v1/os/guard" => handle_guard(state, method, body),
        "/v1/os/arbiter" => handle_arbiter(state, method, body),
        other => match handle_os_settings_route(state, method, other, body)
            .or_else(|| handle_os_bus_v42_route_q(&state.v42, method, other, query, body))
        {
            Some(r) => r,
            None => err_resp(404, "not_found", "unknown /v1/os route"),
        },
    };
    Some(resp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_os_bus_http_routes_guard_ports_arbiter_and_non_os_passthrough() {
        let mut state = OsBusState::desktop_default();
        state.os_settings_path = PathBuf::from(".tmp").join(format!("test_os_bus_s_{}.json", std::process::id()));
        assert!(handle_os_bus_http_request(&state, "GET", "/v1/models", "").is_none());

        let (code, body) = handle_os_bus_http_request(&state, "GET", "/v1/os/guard", "").unwrap();
        assert_eq!(code, 200);
        assert!(body.contains("\"mode\":\"audit\""));

        let (code, body) =
            handle_os_bus_http_request(&state, "POST", "/v1/os/guard", r#"{"mode":"off"}"#)
                .unwrap();
        assert_eq!(code, 200);
        assert!(body.contains("\"mode\":\"off\""));

        let (code, body) = handle_os_bus_http_request(
            &state,
            "POST",
            "/v1/os/ports",
            r#"{"action":"alloc","label":"unit-test"}"#,
        )
        .unwrap();
        assert_eq!(code, 201);
        let parsed = parse_json(&body).unwrap();
        let port = parsed.get("allocated_port").and_then(JsonValue::as_u64).unwrap();
        assert!(port > 0);

        let (code, body) = handle_os_bus_http_request(
            &state,
            "DELETE",
            &format!("/v1/os/ports?port={port}"),
            "",
        )
        .unwrap();
        assert_eq!(code, 200);
        assert!(body.contains("\"stopped\":true"));

        let (code, body) = handle_os_bus_http_request(
            &state,
            "POST",
            "/v1/os/arbiter",
            r#"{"lease_pinned":true,"lease_ttl_ms":1500,"pin_reason":"active_gen"}"#,
        )
        .unwrap();
        assert_eq!(code, 200);
        assert!(body.contains("\"lease_pinned\":true"));
        assert!(body.contains("\"pin_reason\":\"active_gen\""));

        let (code, body) = handle_os_bus_http_request(&state, "GET", "/v1/os/apps", "").unwrap();
        assert_eq!(code, 200);
        assert!(body.contains("\"surfaces\":")); let _ = std::fs::remove_file(&state.os_settings_path);
    }

    #[test]
    fn test_os_bus_arbiter_coupled_idle_dial_and_validation() {
        let mut state = OsBusState::desktop_default();
        let tmp_path = std::path::PathBuf::from(".tmp").join(format!("test_idle_budget_{}.json", std::process::id()));
        state.idle_budget_path = tmp_path.clone(); state.os_settings_path = tmp_path.with_extension("settings.json");
        let _ = std::fs::remove_file(&tmp_path); let _ = std::fs::remove_file(&state.os_settings_path);
        let (code, body45) = handle_os_bus_http_request(&state, "POST", "/v1/os/arbiter", r#"{"reserve_pct":45.0,"idle_timeout_secs":60}"#).unwrap();
        assert_eq!(code, 200);
        let j45 = parse_json(&body45).unwrap();
        assert!((j45.get("reserve_pct").and_then(JsonValue::as_f64).unwrap() - 45.0).abs() < 1e-6);
        assert_eq!(j45.get("ssd_tier3_prefetch_active"), Some(&JsonValue::Bool(false)));
        let vq45 = j45.get("target_vq_chunks").and_then(JsonValue::as_u64).unwrap();
        let spd45 = j45.get("estimated_speed_ratio").and_then(JsonValue::as_f64).unwrap();
        let (code, body65) = handle_os_bus_http_request(&state, "POST", "/v1/os/arbiter", r#"{"reserve_pct":65.0}"#).unwrap();
        assert_eq!(code, 200);
        let j65 = parse_json(&body65).unwrap();
        assert_eq!(j65.get("ssd_tier3_prefetch_active"), Some(&JsonValue::Bool(true)));
        assert!(j65.get("target_vq_chunks").and_then(JsonValue::as_u64).unwrap() < vq45);
        assert!(j65.get("estimated_speed_ratio").and_then(JsonValue::as_f64).unwrap() < spd45);
        for (body, key) in [(r#"{"reserve_pct":5.0}"#, "invalid_reserve_pct"), (r#"{"reserve_pct":95.0}"#, "invalid_reserve_pct"), (r#"{"idle_timeout_secs":1}"#, "invalid_idle_timeout_secs")] {
            let (code, err) = handle_os_bus_http_request(&state, "POST", "/v1/os/arbiter", body).unwrap();
            assert_eq!(code, 422);
            assert!(err.contains(key));
        }
        let reloaded = load_user_idle_budget_from_path(&tmp_path);
        assert!((reloaded.reserve_pct - 65.0).abs() < 1e-6);
        assert_eq!(reloaded.idle_timeout_secs, 60);
        let _ = std::fs::remove_file(&tmp_path); let _ = std::fs::remove_file(&state.os_settings_path);
    }
}
