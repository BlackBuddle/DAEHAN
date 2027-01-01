// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `DAEHAN Solace v3.7` `POST /v1/solace/prewarm` handler and `L0` Fast-Lane / `L1` 1-Token
//! fast-path plan dispatchers (`#![forbid(unsafe_code)]`, `0` external crates).

use std::sync::atomic::Ordering;
use std::sync::RwLock;
use std::time::Instant;

use daehan_contract::{crc32c, OpenAiErrorCode};
use daehan_core::{
    json_escape_str, parse_json, BackendChatMessage, BackendChatRole, BackendInferRequest,
    InferenceBackendPort, JsonValue, ToolChoicePolicy,
};

use crate::apps::vlm::MAX_MULTIMODAL_BODY_BYTES;
use crate::openai_wire::{
    check_json_nesting_depth, format_wire_error_json, MAX_JSON_NESTING_DEPTH,
};

use super::bridge_state::{
    parse_plan_request_with_sim, serialize_plan_response, SolaceBridgeState,
};
use super::contract::{
    SolaceActionPlan, SolaceElementRef, SolaceMode, SolaceMotionProfile, SolaceOverlayOp,
    SolacePlanRequest, SolacePlanResponse, SolaceRiskTier, SolaceSessionState,
};
use super::decide_1tok::{
    build_1tok_infer_request, evaluate_1tok_response, is_eligible_for_1tok, select_1tok_candidates,
};
use super::fast_lane::try_match_fast_lane;
use super::plan_compile::compile_solace_action_plan_with_tier;
use super::prompt_plan::{build_solace_system_prompt, build_solace_tool_defs};
use super::vlm_bridge::{
    attach_vlm_image_to_infer_req, prepare_solace_vlm_image, SolaceRuntimeContext,
};

fn err_json(msg: &str) -> String {
    format!("{{\"error\":{{\"message\":{}}}}}", json_escape_str(msg))
}

/// Handle `POST /v1/solace/prewarm` (loopback only): masks & prepares `sensory://screen`
/// (or explicit data URI), runs a warm `max_tokens: 1` prefill on `backend` to populate
/// `PrefixStateSnapshot`, and caches the prepared frame for `8 s` keyed by `screen_luma_hash`.
pub(crate) fn handle_prewarm(
    body_str: &str,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    solace: &SolaceBridgeState,
    ctx: &SolaceRuntimeContext<'_>,
) -> (u16, &'static str, String) {
    if body_str.len() > MAX_MULTIMODAL_BODY_BYTES {
        return (413, "Payload Too Large", err_json("solace prewarm body exceeds 32 MiB limit"));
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

    // Normalize body so `goal` defaults cleanly to "prewarm" and `screen_image` defaults to `sensory://screen`.
    let patched_body = match parse_json(if body_str.trim().is_empty() { "{}" } else { body_str }) {
        Ok(JsonValue::Object(mut map)) => {
            if !map.contains_key("goal") {
                map.insert("goal".to_owned(), JsonValue::String("prewarm".to_owned()));
            }
            if !map.contains_key("screen_image") {
                map.insert(
                    "screen_image".to_owned(),
                    JsonValue::String("sensory://screen".to_owned()),
                );
            }
            JsonValue::Object(map).to_json_string()
        }
        Ok(_) => return (400, "Bad Request", err_json("prewarm body must be a JSON object")),
        Err(e) => return (400, "Bad Request", err_json(&format!("invalid JSON: {e}"))),
    };

    let req = match parse_plan_request_with_sim(&patched_body, solace.prefer_sim) {
        Ok(r) => r,
        Err(msg) => return (400, "Bad Request", err_json(&msg)),
    };

    let t0 = Instant::now();
    let prepared = match prepare_solace_vlm_image(
        &req,
        backend.capabilities().supports_vision,
        ctx.sensory_dir,
    ) {
        Ok(Some(v)) => v,
        Ok(None) => {
            return (
                200,
                "OK",
                format!(
                    "{{\"prewarmed\":false,\"reason\":\"vision_unavailable\",\"elapsed_ms\":{:.3}}}",
                    (t0.elapsed().as_secs_f64() * 1000.0).max(0.001)
                ),
            );
        }
        Err((code, status, msg)) => return (code, status, err_json(&msg)),
    };

    let luma_hash = req.screen_luma_hash.unwrap_or_else(|| {
        let lo = u64::from(crc32c(&prepared.image.data));
        let hi = ((prepared.image.width as u64) << 16) ^ (prepared.image.height as u64);
        (hi << 32) | lo
    });
    let vit_tokens = prepared.meta.merged_token_count();

    let model_id = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| "daehan".to_owned());
    let mut warm_req = BackendInferRequest {
        model_id,
        messages: vec![
            BackendChatMessage::new(BackendChatRole::System, build_solace_system_prompt()),
            BackendChatMessage::new(BackendChatRole::User, "prewarm"),
        ],
        max_tokens: 1,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: build_solace_tool_defs(),
        tool_choice: ToolChoicePolicy::Auto,
        seed: Some(42),
        enable_thinking: false,
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar: None,
    };
    attach_vlm_image_to_infer_req(&mut warm_req, prepared.clone());
    let _ = backend.infer(&warm_req);

    solace.store_prewarm(luma_hash, prepared);
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
    (
        200,
        "OK",
        format!(
            "{{\"prewarmed\":true,\"screen_luma_hash\":{luma_hash},\"vit_tokens\":{vit_tokens},\"elapsed_ms\":{elapsed_ms:.3}}}"
        ),
    )
}

fn finalize_fast_tier_plan(
    req: &SolacePlanRequest,
    ranked: &[SolaceElementRef],
    solace: &SolaceBridgeState,
    model_id: String,
    assistant_msg_ko: String,
    intents: Vec<super::contract::SolaceActionIntent>,
    decision_tier: &str,
    elapsed_ms: f64,
    decode_tok_s: f64,
    reasoning_summary: String,
) -> (u16, &'static str, String) {
    let plan_id = format!("solace-plan-{}", solace.plan_seq.fetch_add(1, Ordering::Relaxed));
    let compiled = compile_solace_action_plan_with_tier(
        plan_id,
        req,
        ranked,
        assistant_msg_ko,
        intents,
        decision_tier,
    );
    let now_ms = solace.mono_now_ms();
    let nonce = solace.next_challenge_nonce(&compiled.plan_sha256, now_ms);
    let outcome = match solace.fsm.lock() {
        Ok(mut fsm) => fsm.submit_plan(compiled, now_ms, nonce),
        Err(_) => return (500, "Internal Server Error", err_json("solace FSM lock poisoned")),
    };
    let goal_hijack_flagged = outcome.wire_plan.goal_hijack_flagged;
    let password_handoff_required = outcome.wire_plan.password_handoff_required;
    let spoken_challenge_code = outcome.spoken_challenge_code;
    let tier_str = outcome.wire_plan.decision_tier.clone();
    (
        200,
        "OK",
        serialize_plan_response(&SolacePlanResponse {
            state: outcome.state,
            plan: outcome.wire_plan,
            approval_nonce_hex: outcome.approval_nonce_hex,
            approval_session_id: outcome.approval_session_id,
            action_digest_hex: outcome.action_digest_hex,
            approval_expires_unix_ms: outcome.approval_expires_unix_ms,
            model_id,
            elapsed_ms,
            tokens_per_sec: decode_tok_s,
            reasoning_summary,
            ttft_ms: elapsed_ms,
            decode_tok_s,
            vlm_used: false,
            decision_tier: tier_str,
            goal_hijack_flagged,
            password_handoff_required,
            spoken_challenge_code,
        }),
    )
}

/// Attempt `L0` Zero-LLM Fast Lane first, then `L1` TF-1 1-Token Calibrated Chow Decider.
/// Returns `None` if neither tier resolves the goal so caller proceeds to `L2_Multimodal`.
pub(crate) fn try_handle_l0_or_l1_plan(
    req: &SolacePlanRequest,
    ranked: &[SolaceElementRef],
    backend: &dyn InferenceBackendPort,
    model_id: &str,
    solace: &SolaceBridgeState,
) -> Option<(u16, &'static str, String)> {
    let t0 = Instant::now();
    let now_ms = solace.mono_now_ms();

    // 1. L0 Fast Lane (0 LLM tokens!)
    let mem_snapshot = solace
        .fast_lane_mem
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    if let Some(m) = try_match_fast_lane(req, ranked, &mem_snapshot, now_ms) {
        if let Some(delta) = m.scroll_delta {
            if let Ok(mut g) = solace.fast_lane_mem.lock() {
                g.last_scroll_delta = Some(delta);
                g.last_scroll_at_ms = now_ms;
            }
        }
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        return Some(finalize_fast_tier_plan(
            req,
            ranked,
            solace,
            "fast-lane-l0".to_owned(),
            m.assistant_message_ko,
            m.intents,
            "L0_FastLane",
            elapsed_ms,
            0.0,
            format!("L0:{}", m.matched_rule),
        ));
    }

    // 2. L1 1-Token Calibrated Chow Decider (max_tokens = 1, top_logprobs = 20)
    if is_eligible_for_1tok(req, ranked) {
        let cands = select_1tok_candidates(ranked);
        let req_1tok = build_1tok_infer_request(model_id, &req.goal, &cands);
        if let Ok(resp) = backend.infer(&req_1tok) {
            if let Some(choice) = evaluate_1tok_response(&req.goal, &cands, &resp) {
                let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
                let msg = format!("'{}' 요소를 선택합니다.", choice.label);
                let summary = format!(
                    "L1:{} p={:.3} margin={:.3}",
                    choice.letter, choice.top1_prob, choice.margin
                );
                return Some(finalize_fast_tier_plan(
                    req,
                    ranked,
                    solace,
                    resp.model_id,
                    msg,
                    vec![choice.intent],
                    "L1_OneToken",
                    elapsed_ms,
                    resp.tokens_per_sec,
                    summary,
                ));
            }
        }
    }

    None
}

pub(crate) fn build_cancelled_plan_http_response(
    state: SolaceSessionState,
    plan_id: String,
    session_id: String,
    mode: SolaceMode,
    motion_profile: SolaceMotionProfile,
    tainted_context: bool,
    model_id: String,
    elapsed_ms: f64,
    ttft_ms: f64,
    decode_tok_s: f64,
    vlm_used: bool,
) -> (u16, &'static str, String) {
    let plan_sha256 = SolaceActionPlan::compute_plan_sha256(&session_id, mode, &[], &[], &[]);
    let cancelled_plan = SolaceActionPlan {
        plan_id,
        session_id,
        mode,
        motion_profile,
        risk_tier: SolaceRiskTier::ReadOnly,
        requires_approval: false,
        tainted_context,
        decision_tier: "L2_Multimodal".to_owned(),
        goal_hijack_flagged: false,
        password_handoff_required: false,
        spoken_challenge_code: None,
        assistant_message_ko: "사용자 요청으로 계획 수립이 즉시 중단되었습니다.".to_owned(),
        intents: Vec::new(),
        overlay_ops: vec![SolaceOverlayOp::ClearAll],
        bounded_gui_ops: Vec::new(),
        desktop_exec_ops: Vec::new(),
        plan_sha256,
    };
    (
        200,
        "OK",
        serialize_plan_response(&SolacePlanResponse {
            state,
            plan: cancelled_plan,
            approval_nonce_hex: None,
            approval_session_id: None,
            action_digest_hex: None,
            approval_expires_unix_ms: None,
            model_id,
            elapsed_ms,
            tokens_per_sec: decode_tok_s,
            reasoning_summary: String::new(),
            ttft_ms,
            decode_tok_s,
            vlm_used,
            decision_tier: "L2_Multimodal".to_owned(),
            goal_hijack_flagged: false,
            password_handoff_required: false,
            spoken_challenge_code: None,
        }),
    )
}
