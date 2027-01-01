// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Localhost-only `/v1/solace/*` HTTP route handlers mounted inside `daehanctl serve-openai`
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use daehan_contract::{BoundedGuiOp, OpenAiErrorCode, TaintLevel};
use daehan_core::{
    json_escape_str, parse_json, BackendFinishReason, InferenceBackendPort, JsonValue,
    StreamTokenChunk,
};
use daehan_gate::{ActionPacket, GateSocketClient, GuiMotorSpec, DEFAULT_HOLDOFF_COOLDOWN_MS};

use crate::apps::vlm::MAX_MULTIMODAL_BODY_BYTES;
use crate::http_gateway_util::validate_gateway_infer_request;
use crate::openai_wire::{
    check_json_nesting_depth, format_wire_error_json, http_status_text, map_backend_error_to_wire,
    split_non_stream_reasoning, MAX_JSON_NESTING_DEPTH,
};
use crate::providers::{CascadeDispatchError, RoutedTurnRequest};

use super::bridge_state::{
    parse_approve_request, parse_plan_request_with_sim, serialize_approve_response,
    serialize_cancel_response, serialize_plan_response, serialize_rollback_response_with_spinal,
    serialize_status_response, SolaceBridgeState,
};
use super::contract::{
    SolaceActionPlan, SolacePlanResponse, SolaceRiskTier, SolaceRollbackResponse,
    SolaceSessionState, SolaceStatusResponse, SOLACE_VERSION,
};
use super::goal_hijack::detect_prompt_injection_signals;
use super::http_prewarm::{
    build_cancelled_plan_http_response, handle_prewarm, try_handle_l0_or_l1_plan,
};
use super::lowering::parse_solace_tool_calls_with_monitor;
use super::plan_compile::compile_solace_action_plan_with_guard_mode;
use super::prompt_plan::{
    build_solace_infer_request, rank_set_of_mark_elements, SolaceApprovalError,
};
use super::vlm_bridge::{
    attach_vlm_image_to_infer_req, has_sensitive_or_password_element, prepare_solace_vlm_image,
    resolve_screen_monitor, summarize_reasoning, SolaceRuntimeContext,
};

struct ActiveCancelGuard<'a> {
    slot: &'a Mutex<Option<Arc<AtomicBool>>>,
    flag: Arc<AtomicBool>,
}

impl Drop for ActiveCancelGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.slot.lock() {
            if g.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &self.flag)) {
                *g = None;
            }
        }
    }
}

fn err_json(msg: &str) -> String {
    format!("{{\"error\":{{\"message\":{}}}}}", json_escape_str(msg))
}

/// Dispatch `/v1/solace/*` routes if `path` matches. Enforces loopback-only peer verification (`403`).
pub fn handle_solace_route(
    method: &str,
    path: &str,
    body_str: &str,
    peer_addr: Option<SocketAddr>,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    solace: &SolaceBridgeState,
    ctx: &SolaceRuntimeContext<'_>,
) -> Option<(u16, &'static str, String)> {
    if !path.starts_with("/v1/solace/") {
        return None;
    }
    if !peer_addr.is_some_and(|addr| addr.ip().is_loopback()) {
        return Some((
            403,
            "Forbidden",
            err_json("solace endpoints are restricted to loopback peers (127.0.0.1 / ::1)"),
        ));
    }
    match (method, path) {
        ("GET", "/v1/solace/status") => Some(handle_status(backend, default_model_id, solace, ctx)),
        ("POST", "/v1/solace/prewarm") => {
            Some(handle_prewarm(body_str, backend, default_model_id, solace, ctx))
        }
        ("POST", "/v1/solace/plan") => {
            Some(handle_plan(body_str, backend, default_model_id, solace, ctx))
        }
        ("POST", "/v1/solace/approve") => Some(handle_approve(body_str, solace)),
        ("POST", "/v1/solace/cancel") => Some(handle_cancel(body_str, solace)),
        ("POST", "/v1/solace/rollback") => Some(handle_rollback(body_str, solace)),
        _ => Some((404, "Not Found", err_json("solace endpoint not found"))),
    }
}

fn handle_status(
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    solace: &SolaceBridgeState,
    ctx: &SolaceRuntimeContext<'_>,
) -> (u16, &'static str, String) {
    let now_ms = solace.mono_now_ms();
    let model_id = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| "daehan".to_owned());
    let backend_kind = format!("{:?}", backend.backend_kind());
    let backend_healthy = backend.health_check().is_ok();
    let snap = ctx.admission.health_snapshot(backend_healthy);
    let kv_free_pct = if ctx.kv_free_pct.is_finite() {
        ctx.kv_free_pct.clamp(0.0, 100.0)
    } else {
        snap.kv_free_pct
    };
    let vram_free_pct = if ctx.vram_free_pct.is_finite() {
        f64::from(ctx.vram_free_pct)
    } else {
        -1.0
    };
    let psi_10ms_pct = if ctx.psi_10ms_pct.is_finite() {
        ctx.psi_10ms_pct.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let Ok(fsm) = solace.fsm.lock() else {
        return (500, "Internal Server Error", err_json("solace FSM lock poisoned"));
    };
    let status = SolaceStatusResponse {
        state: fsm.state(),
        mode: fsm.mode(),
        motion_profile: fsm.motion_profile(),
        effective_motion_profile: fsm.effective_motion_profile(now_ms),
        human_yield_remaining_ms: fsm.human_yield_remaining_ms(now_ms),
        model_id,
        backend_kind,
        vram_free_pct,
        has_pending_approval: fsm.has_pending_approval(),
        ready: snap.ready,
        kv_free_pct,
        psi_10ms_pct,
        decode_tok_s: solace.last_decode_tok_s(),
        ttft_ms: solace.last_ttft_ms(),
        free_slots: snap.free_slots,
        queued_requests: snap.queued_requests,
        generation_epoch: snap.generation_epoch,
        vlm_capable: backend.capabilities().supports_vision,
        solace_version: SOLACE_VERSION.to_owned(),
    };
    (200, "OK", serialize_status_response(&status))
}

struct PlanTelemetry {
    model_id: String,
    elapsed_ms: f64,
    ttft_ms: f64,
    decode_tok_s: f64,
    vlm_used: bool,
}

fn dispatch_plan_infer(
    backend: &dyn InferenceBackendPort,
    ctx: &SolaceRuntimeContext<'_>,
    session_id: &str,
    infer_req: daehan_core::BackendInferRequest,
    tainted_context: bool,
    sensitive_input_active: bool,
    stream_cb: &mut dyn FnMut(&StreamTokenChunk) -> bool,
) -> Result<daehan_core::BackendInferResponse, CascadeDispatchError> {
    if let Some(router) = ctx.router {
        let chars: usize = infer_req.messages.iter().map(|m| m.content.len()).sum();
        let routed = RoutedTurnRequest {
            session_id: session_id.to_owned(),
            mode_override: None,
            infer_req,
            prompt_tokens_est: ((chars / 4) as u32).max(1),
            user_confirmed_context_overflow: false,
            explicit_cloud_prefix: false,
            explicit_interactive_cli_opt_in: None,
            is_unattended_background: true,
            react_stall_streak: 0,
            sensitive_input_active,
            caller_taint_hint: if tainted_context { TaintLevel::UntrustedRead } else { TaintLevel::Clean },
        };
        router.dispatch(backend, &routed, Some(stream_cb)).map(|r| r.response)
    } else {
        backend.infer_stream(&infer_req, stream_cb).map_err(CascadeDispatchError::Backend)
    }
}

fn handle_plan(
    body_str: &str,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    solace: &SolaceBridgeState,
    ctx: &SolaceRuntimeContext<'_>,
) -> (u16, &'static str, String) {
    if body_str.len() > MAX_MULTIMODAL_BODY_BYTES {
        return (413, "Payload Too Large", err_json("solace plan body exceeds 32 MiB multimodal limit"));
    }
    if let Err(wire_err) = check_json_nesting_depth(body_str, MAX_JSON_NESTING_DEPTH) {
        return (400, "Bad Request", err_json(&wire_err.message));
    }
    let disconnect_probe = || ctx.is_disconnected();
    let _slot_guard = match ctx.admission.try_acquire_infer(ctx.queue_timeout, &disconnect_probe) {
        Ok(g) => g,
        Err(wire_err) => {
            return (
                503,
                "Service Unavailable",
                format_wire_error_json(OpenAiErrorCode::CapacityExhausted, &wire_err.message),
            );
        }
    };

    let req = match parse_plan_request_with_sim(body_str, solace.prefer_sim) {
        Ok(r) => r,
        Err(msg) => return (400, "Bad Request", err_json(&msg)),
    };
    let model_id = default_model_id.read().map(|g| g.clone()).unwrap_or_else(|_| "daehan".to_owned());
    let ranked = rank_set_of_mark_elements(&req.elements, &req.monitors, req.solace_window_bounds, &req.goal);

    // v3.7 L0 Fast Lane (0 LLM tokens) -> L1 1-Token Calibrated Chow Decider -> L2 Multimodal
    if let Some(fast_resp) = try_handle_l0_or_l1_plan(&req, &ranked, backend, &model_id, solace) {
        return fast_resp;
    }

    let prepared_vlm = if let Some(mut cached) = solace.take_valid_prewarm(req.screen_luma_hash) {
        if let Err(msg) = super::vlm_bridge::blackout_password_element_rois(
            &mut cached.image,
            &cached.monitor,
            &req.elements,
        ) {
            return (400, "Bad Request", err_json(&msg));
        }
        Some(cached)
    } else {
        match prepare_solace_vlm_image(&req, backend.capabilities().supports_vision, ctx.sensory_dir) {
            Ok(v) => v,
            Err((code, status, msg)) => return (code, status, err_json(&msg)),
        }
    };
    let vlm_used = prepared_vlm.is_some();
    let target_monitor = prepared_vlm
        .as_ref()
        .map(|v| v.monitor.clone())
        .or_else(|| resolve_screen_monitor(&req.monitors, req.screen_monitor).ok().cloned());
    let sensitive_input_active = has_sensitive_or_password_element(&req.elements);

    let mut infer_req = build_solace_infer_request(&model_id, &req, &ranked);
    if let Some(vlm) = prepared_vlm {
        attach_vlm_image_to_infer_req(&mut infer_req, vlm);
    }
    if let Err(err) = validate_gateway_infer_request(&infer_req) {
        return (400, "Bad Request", err_json(&err.to_string()));
    }

    let cancel_flag = Arc::new(AtomicBool::new(false));
    if let Ok(mut slot) = solace.active_cancel_flag.lock() {
        if let Some(prev) = slot.as_ref() {
            prev.store(true, Ordering::Release);
        }
        *slot = Some(Arc::clone(&cancel_flag));
    }
    let _cancel_guard = ActiveCancelGuard { slot: &solace.active_cancel_flag, flag: Arc::clone(&cancel_flag) };
    let plan_cancel_epoch = solace.cancel_epoch.load(Ordering::Acquire);
    if let Ok(mut fsm) = solace.fsm.lock() {
        fsm.begin_planning(req.mode, req.motion_profile);
    }

    let t0 = Instant::now();
    let mut first_token_ms: Option<f64> = None;
    let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
        if first_token_ms.is_none() && !chunk.text_delta.is_empty() {
            first_token_ms = Some((t0.elapsed().as_secs_f64() * 1000.0).max(0.001));
        }
        !cancel_flag.load(Ordering::Acquire)
    };
    let infer_res = dispatch_plan_infer(
        backend, ctx, &req.session_id, infer_req,
        ranked.iter().any(|e| e.tainted), sensitive_input_active, &mut stream_cb,
    );
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);

    let infer_resp = match infer_res {
        Ok(r) => r,
        Err(err) => {
            if let Ok(mut fsm) = solace.fsm.lock() {
                if !matches!(fsm.state(), SolaceSessionState::Preempted | SolaceSessionState::EStop) {
                    fsm.rollback_reset();
                }
            }
            return match err {
                CascadeDispatchError::Rejected { http_status, reason, .. } => {
                    (http_status, http_status_text(http_status), err_json(&reason))
                }
                CascadeDispatchError::RequireUserOverflowConfirm { .. } => {
                    (409, "Conflict", err_json("off-host context overflow requires confirmation"))
                }
                CascadeDispatchError::Backend(be) => {
                    let (_, code, text, json) = map_backend_error_to_wire(&be);
                    (code, text, json)
                }
            };
        }
    };

    let ttft_ms = first_token_ms.unwrap_or(elapsed_ms);
    let decode_tok_s = if infer_resp.tokens_per_sec.is_finite() && infer_resp.tokens_per_sec > 0.0 {
        infer_resp.tokens_per_sec
    } else if infer_resp.completion_tokens > 0 {
        f64::from(infer_resp.completion_tokens) * 1000.0 / elapsed_ms
    } else {
        0.0
    };
    solace.record_infer_telemetry(ttft_ms, decode_tok_s);
    let tel = PlanTelemetry { model_id: infer_resp.model_id, elapsed_ms, ttft_ms, decode_tok_s, vlm_used };
    let plan_id = format!("solace-plan-{}", solace.plan_seq.fetch_add(1, Ordering::Relaxed));
    let is_cancelled = || {
        cancel_flag.load(Ordering::Acquire) || solace.cancel_epoch.load(Ordering::Acquire) != plan_cancel_epoch
    };

    let injection_tainted =
        detect_prompt_injection_signals(&req.elements) || detect_prompt_injection_signals(&ranked);
    if infer_resp.finish_reason == BackendFinishReason::Cancelled || is_cancelled() {
        let cur = solace.fsm.lock().map(|g| g.state()).unwrap_or(SolaceSessionState::Preempted);
        return build_cancelled_plan_http_response(
            cur, plan_id, req.session_id, req.mode, req.motion_profile, injection_tainted,
            tel.model_id, tel.elapsed_ms, tel.ttft_ms, tel.decode_tok_s, tel.vlm_used,
        );
    }

    let (reasoning_raw, visible_after_think) = split_non_stream_reasoning(&infer_resp.content);
    let reasoning_summary = summarize_reasoning(&reasoning_raw, 512);
    let (assistant_msg_ko, intents) = match parse_solace_tool_calls_with_monitor(
        &infer_resp.tool_calls, &visible_after_think, &ranked, target_monitor.as_ref(),
    ) {
        Ok((vis, intents)) => (if vis.is_empty() { "계획을 준비했습니다.".to_owned() } else { vis }, intents),
        Err(err) => {
            let blocked = SolaceActionPlan {
                plan_id: plan_id.clone(),
                session_id: req.session_id.clone(),
                mode: req.mode,
                motion_profile: req.motion_profile,
                risk_tier: SolaceRiskTier::Blocked,
                requires_approval: false,
                tainted_context: injection_tainted,
                decision_tier: "L2_Multimodal".to_owned(),
                goal_hijack_flagged: injection_tainted,
                password_handoff_required: false,
                spoken_challenge_code: None,
                assistant_message_ko: format!("안전 검증 실패로 차단됨: {err}"),
                intents: Vec::new(),
                overlay_ops: Vec::new(),
                bounded_gui_ops: Vec::new(),
                desktop_exec_ops: Vec::new(),
                plan_sha256: SolaceActionPlan::compute_plan_sha256(&req.session_id, req.mode, &[], &[], &[]),
            };
            if let Ok(mut fsm) = solace.fsm.lock() {
                if is_cancelled() {
                    return build_cancelled_plan_http_response(
                        fsm.state(), plan_id, req.session_id, req.mode, req.motion_profile,
                        injection_tainted, tel.model_id, tel.elapsed_ms, tel.ttft_ms,
                        tel.decode_tok_s, tel.vlm_used,
                    );
                }
                let _ = fsm.submit_plan(blocked.clone(), solace.mono_now_ms(), [0u8; 16]);
            }
            return (200, "OK", serialize_plan_response(&SolacePlanResponse {
                state: SolaceSessionState::Error,
                plan: blocked,
                approval_nonce_hex: None,
                approval_session_id: None,
                action_digest_hex: None,
                approval_expires_unix_ms: None,
                model_id: tel.model_id,
                elapsed_ms: tel.elapsed_ms,
                tokens_per_sec: tel.decode_tok_s,
                reasoning_summary,
                ttft_ms: tel.ttft_ms,
                decode_tok_s: tel.decode_tok_s,
                vlm_used: tel.vlm_used,
                decision_tier: "L2_Multimodal".to_owned(),
                goal_hijack_flagged: injection_tainted,
                password_handoff_required: false,
                spoken_challenge_code: None,
            }));
        }
    };

    let compiled = compile_solace_action_plan_with_guard_mode(
        plan_id.clone(),
        &req,
        &ranked,
        assistant_msg_ko,
        intents,
        "L2_Multimodal",
        ctx.guard_mode,
    );
    let now_ms = solace.mono_now_ms();
    let nonce = solace.next_challenge_nonce(&compiled.plan_sha256, now_ms);
    let outcome = match solace.fsm.lock() {
        Ok(mut fsm) => {
            if is_cancelled() {
                return build_cancelled_plan_http_response(
                    fsm.state(), plan_id, req.session_id, req.mode, req.motion_profile,
                    injection_tainted, tel.model_id, tel.elapsed_ms, tel.ttft_ms,
                    tel.decode_tok_s, tel.vlm_used,
                );
            }
            fsm.submit_plan(compiled, now_ms, nonce)
        }
        Err(_) => return (500, "Internal Server Error", err_json("solace FSM lock poisoned")),
    };
    let goal_hijack_flagged = outcome.wire_plan.goal_hijack_flagged;
    let password_handoff_required = outcome.wire_plan.password_handoff_required;
    let spoken_challenge_code = outcome.spoken_challenge_code;
    let decision_tier = outcome.wire_plan.decision_tier.clone();
    (200, "OK", serialize_plan_response(&SolacePlanResponse {
        state: outcome.state,
        plan: outcome.wire_plan,
        approval_nonce_hex: outcome.approval_nonce_hex,
        approval_session_id: outcome.approval_session_id,
        action_digest_hex: outcome.action_digest_hex,
        approval_expires_unix_ms: outcome.approval_expires_unix_ms,
        model_id: tel.model_id,
        elapsed_ms: tel.elapsed_ms,
        tokens_per_sec: tel.decode_tok_s,
        reasoning_summary,
        ttft_ms: tel.ttft_ms,
        decode_tok_s: tel.decode_tok_s,
        vlm_used: tel.vlm_used,
        decision_tier,
        goal_hijack_flagged,
        password_handoff_required,
        spoken_challenge_code,
    }))
}

fn handle_approve(body_str: &str, solace: &SolaceBridgeState) -> (u16, &'static str, String) {
    let req = match parse_approve_request(body_str) {
        Ok(r) => r,
        Err(msg) => return (400, "Bad Request", err_json(&msg)),
    };
    // Hardened deployments with an operator HMAC key MUST always verify HMAC.
    let key_opt = if solace.hmac_key_file.is_some()
        || !(req.provided_hmac_hex.trim().is_empty() && (req.spoken_code.is_some() || req.spoken_transcript.is_some()))
    {
        match solace.load_operator_hmac_key() {
            Ok(k) => Some(k),
            Err(msg) => return (403, "Forbidden", err_json(&msg)),
        }
    } else {
        None
    };
    let now_ms = solace.mono_now_ms();
    let (approved, rollback_snapshot) = {
        let Ok(mut fsm) = solace.fsm.lock() else {
            return (500, "Internal Server Error", err_json("solace FSM lock poisoned"));
        };
        let snap = fsm.clone_armed_plan();
        match fsm.approve_with_spoken(&req, key_opt.as_ref().map(|k| k.as_slice()), now_ms) {
            Ok(resp) => (resp, snap),
            Err(err @ SolaceApprovalError::MalformedHex(_)) => return (400, "Bad Request", err_json(&err.to_string())),
            Err(err) => return (403, "Forbidden", err_json(&err.to_string())),
        }
    };
    if !solace.prefer_sim && !approved.bounded_gui_ops.is_empty() {
        if let Some(ref sock) = solace.gate_agent_sock {
            let err_msg = match GateSocketClient::connect_agent(sock, Duration::from_millis(200)) {
                Err(err) => Some(format!("daehan-gated spinal hook connect failed: {err}")),
                Ok(mut client) => {
                    let spec = GuiMotorSpec::shared_primary("x11-solace", approved.bounded_gui_ops.clone(), DEFAULT_HOLDOFF_COOLDOWN_MS);
                    client.submit_action(&req.session_id, ActionPacket::GuiMotorAct { spec }, None, now_ms)
                        .err()
                        .map(|err| format!("daehan-gated spinal actuation hook rejected: {err}"))
                }
            };
            if let Some(msg) = err_msg {
                if let (Ok(mut fsm), Some((plan, code))) = (solace.fsm.lock(), rollback_snapshot) {
                    fsm.restore_unconsumed_approval(plan, code);
                }
                return (503, "Service Unavailable", err_json(&msg));
            }
        }
    }
    (200, "OK", serialize_approve_response(&approved))
}

fn handle_cancel(body_str: &str, solace: &SolaceBridgeState) -> (u16, &'static str, String) {
    solace.trigger_active_cancel();
    let reason = parse_json(body_str)
        .ok()
        .and_then(|v| v.get("reason").and_then(JsonValue::as_str).map(str::to_owned))
        .unwrap_or_else(|| "user_button".to_owned());
    let now_ms = solace.mono_now_ms();
    let resp = match solace.fsm.lock() {
        Ok(mut fsm) => fsm.cancel(&reason, now_ms),
        Err(_) => return (500, "Internal Server Error", err_json("solace FSM lock poisoned")),
    };
    (200, "OK", serialize_cancel_response(&resp))
}

fn handle_rollback(body_str: &str, solace: &SolaceBridgeState) -> (u16, &'static str, String) {
    let t0 = Instant::now();
    solace.trigger_active_cancel();
    let session_id = parse_json(body_str)
        .ok()
        .and_then(|v| v.get("session_id").and_then(JsonValue::as_str).map(str::to_owned))
        .unwrap_or_else(|| "solace".to_owned());
    if let Ok(mut fsm) = solace.fsm.lock() {
        fsm.rollback_reset();
    }

    let mut spinal_ack = true;
    let mut spinal_err: Option<String> = None;
    if !solace.prefer_sim {
        if let Some(ref sock) = solace.gate_agent_sock {
            let spec = GuiMotorSpec::shared_primary(
                "x11-solace",
                vec![BoundedGuiOp::ReleaseAll],
                DEFAULT_HOLDOFF_COOLDOWN_MS,
            );
            match GateSocketClient::connect_agent(sock, Duration::from_millis(200)).and_then(
                |mut client| {
                    client.submit_action(
                        &session_id,
                        ActionPacket::GuiMotorAct { spec },
                        None,
                        solace.mono_now_ms(),
                    )
                },
            ) {
                Ok(_) => spinal_ack = true,
                Err(err) => {
                    spinal_ack = false;
                    spinal_err = Some(err);
                }
            }
        }
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
    let resp = SolaceRollbackResponse {
        rolled_back: spinal_ack,
        state: SolaceSessionState::Idle,
        elapsed_ms,
        release_ops: vec![BoundedGuiOp::ReleaseAll],
    };
    let json = serialize_rollback_response_with_spinal(&resp, spinal_ack, spinal_err.as_deref());
    if spinal_ack { (200, "OK", json) } else { (503, "Service Unavailable", json) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::net::{IpAddr, Ipv4Addr};
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    use daehan_contract::{to_hex_lower, KvQuantMode, PendingApproval};
    use daehan_core::{
        BackendCapabilities, BackendError, BackendInferRequest, BackendInferResponse, BackendKind,
        ModelDescriptor, StreamTokenChunk,
    };

    use crate::apps::solace::contract::{parse_hex_16, parse_hex_32, SOLACE_MAX_ELEMENTS};
    use crate::openai_wire::GatewayAdmissionControl;

    struct SlowSolaceMockBackend {
        reply: String,
        delay_per_chunk_ms: u64,
        emitted: Arc<AtomicUsize>,
    }

    impl InferenceBackendPort for SlowSolaceMockBackend {
        fn backend_kind(&self) -> BackendKind { BackendKind::NativeDaehan }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> { Ok(vec![]) }
        fn capabilities(&self) -> BackendCapabilities { BackendCapabilities::default() }
        fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            Ok(BackendInferResponse {
                model_id: req.model_id.clone(),
                content: self.reply.clone(),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 16,
                completion_tokens: 16,
                elapsed_ms: 5.0,
                tokens_per_sec: 3200.0,
                first_token_logprobs: Vec::new(),
            })
        }
        fn infer_stream(
            &self,
            req: &BackendInferRequest,
            on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
        ) -> Result<BackendInferResponse, BackendError> {
            if self.delay_per_chunk_ms == 0 {
                return self.infer(req);
            }
            let mut full = String::new();
            for step in 0..20u32 {
                std::thread::sleep(Duration::from_millis(self.delay_per_chunk_ms));
                self.emitted.fetch_add(1, Ordering::AcqRel);
                let delta = if step == 0 { "안내 " } else { "토큰 " };
                full.push_str(delta);
                if !on_chunk(&StreamTokenChunk {
                    token_id: Some(step),
                    text_delta: delta.to_owned(),
                    is_final: false,
                    finish_reason: None,
                    prompt_tokens: 16,
                    completion_tokens: step + 1,
                }) {
                    return Ok(BackendInferResponse {
                        model_id: req.model_id.clone(),
                        content: full,
                        tool_calls: Vec::new(),
                        finish_reason: BackendFinishReason::Cancelled,
                        prompt_tokens: 16,
                        completion_tokens: step + 1,
                        elapsed_ms: 5.0,
                        tokens_per_sec: 100.0,
                        first_token_logprobs: Vec::new(),
                    });
                }
            }
            self.infer(req)
        }
        fn health_check(&self) -> Result<(), BackendError> { Ok(()) }
    }

    #[test]
    fn loopback_guard_concurrent_cancel_hmac_and_bounds() {
        let backend = SlowSolaceMockBackend {
            reply: "클릭<tool_call>{\"name\":\"solace_click\",\"arguments\":{\"x_px\":1400,\"y_px\":400}}</tool_call>".to_owned(),
            delay_per_chunk_ms: 0,
            emitted: Arc::new(AtomicUsize::new(0)),
        };
        let model = RwLock::new("qwen4".to_owned());
        let remote = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 55)), 50000);
        let solace_sim = SolaceBridgeState::new(None, None, true);
        let admission = GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8);
        let ctx = SolaceRuntimeContext {
            admission: &admission,
            queue_timeout: Duration::from_secs(1),
            router: None,
            kv_free_pct: 92.0,
            vram_free_pct: -1.0,
            psi_10ms_pct: 0.0,
            sensory_dir: None,
            disconnected_fn: None,
            guard_mode: daehan_contract::GuardMode::Enforce,
        };
        assert_eq!(
            handle_solace_route(
                "GET", "/v1/solace/status", "", Some(remote), &backend, &model, &solace_sim, &ctx
            )
            .unwrap()
            .0,
            403
        );

        let tmp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.tmp");
        let _ = fs::create_dir_all(&tmp_dir);
        let key_path = tmp_dir.join(format!("solace_routes_hmac_{}.key", std::process::id()));
        let key_bytes = [0x3Cu8; 32];
        fs::write(&key_path, to_hex_lower(&key_bytes)).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).unwrap();
        }
        let solace = SolaceBridgeState::new(None, Some(key_path.clone()), true);
        let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 51001);
        let (code, _, resp_body) = handle_solace_route(
            "POST",
            "/v1/solace/plan",
            r#"{"session_id":"sess-hmac","goal":"버튼 클릭","mode":"CoPilot"}"#,
            Some(loopback),
            &backend,
            &model,
            &solace,
            &ctx,
        )
        .unwrap();
        assert_eq!(code, 200);
        let v = parse_json(&resp_body).unwrap();
        let nonce_hex = v.get("approval_nonce_hex").and_then(JsonValue::as_str).unwrap().to_owned();
        let digest_hex = v.get("action_digest_hex").and_then(JsonValue::as_str).unwrap().to_owned();
        let expires_ms = v.get("approval_expires_unix_ms").and_then(JsonValue::as_u64).unwrap();
        let pending = PendingApproval {
            session_id: "sess-hmac".to_owned(),
            challenge_nonce: parse_hex_16(&nonce_hex).unwrap(),
            action_sha256: parse_hex_32(&digest_hex).unwrap(),
            expires_mono_ms: expires_ms,
            consumed: false,
        };
        let valid_hmac = to_hex_lower(&pending.compute_hmac(&key_bytes));
        let ok_req = format!(
            "{{\"session_id\":\"sess-hmac\",\"nonce_hex\":\"{nonce_hex}\",\"action_digest_hex\":\"{digest_hex}\",\"provided_hmac_hex\":\"{valid_hmac}\"}}"
        );
        assert_eq!(
            handle_solace_route(
                "POST", "/v1/solace/approve", &ok_req, Some(loopback), &backend, &model, &solace, &ctx
            )
            .unwrap()
            .0,
            200
        );
        assert_eq!(
            handle_solace_route(
                "POST", "/v1/solace/approve", &ok_req, Some(loopback), &backend, &model, &solace, &ctx
            )
            .unwrap()
            .0,
            403
        );
        let _ = fs::remove_file(&key_path);

        assert!(parse_plan_request_with_sim(r#"{"goal":"test","elements":[{"mark_id":256}]}"#, false).is_err());
        let too_many = vec![r#"{"mark_id":1}"#; SOLACE_MAX_ELEMENTS + 1].join(",");
        assert!(parse_plan_request_with_sim(&format!("{{\"goal\":\"t\",\"elements\":[{too_many}]}}"), false).is_err());
    }
}
