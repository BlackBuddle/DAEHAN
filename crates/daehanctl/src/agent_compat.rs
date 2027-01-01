// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Standard agent-CLI HTTP wire protocols mounted inside `daehanctl serve-openai`:
//! - `POST /v1/messages` (Anthropic Messages API) — implemented here
//! - `POST /v1/responses` (OpenAI Responses API) — implemented in [`crate::agent_compat_responses`]
//!
//! Strictly `#![forbid(unsafe_code)]`, `0` external crates, unified body/depth bounds,
//! `GatewayAdmissionControl` FIFO slot queue + `Drain`, and `CascadeRouter` (`OutboundLeakGuard`).

use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use daehan_core::{
    check_stop_sequences, json_escape_str, parse_json, parse_structured_tool_calls_with_policy,
    BackendChatMessage, BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, BackendToolCall, BackendToolDef, InferenceBackendPort, JsonValue,
    StopMatchOutcome, StreamTokenChunk,
};

use crate::apps::vlm::wire_images::{
    decode_anthropic_image_block, MAX_IMAGES_PER_REQUEST, VISION_PLACEHOLDER,
};
use crate::http_gateway_util::{
    build_routed_turn_request, extract_content_text, map_backend_err_status, unix_epoch_secs,
    validate_gateway_infer_request, write_http_json, ParsedHttpHead, ToolCallSseHoldback,
};
use crate::openai_wire::{
    http_status_text, parse_tool_choice_policy, sanitize_external_error_message,
    split_non_stream_reasoning, validate_http_json_body_bounds, OpenAiWireError,
    MAX_OPENAI_BODY_BYTES,
};
use crate::providers::{CascadeDispatchError, CascadeRouter};

pub(crate) fn extract_text_from_blocks(val: &JsonValue) -> String {
    extract_content_text(val)
}

pub(crate) fn parse_tool_input_json(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "{}".to_owned();
    }
    match parse_json(trimmed) {
        Ok(val @ JsonValue::Object(_)) => val.to_json_string(),
        _ => "{}".to_owned(),
    }
}

pub(crate) fn normalize_response_tools(
    infer_req: &BackendInferRequest,
    resp: &mut BackendInferResponse,
) {
    let (_, visible) = split_non_stream_reasoning(&resp.content);
    if resp.tool_calls.is_empty()
        && (!infer_req.tools.is_empty()
            || visible.contains("<tool_call>")
            || visible.contains("<|tool_call|>"))
    {
        let (cleaned, parsed) = parse_structured_tool_calls_with_policy(
            &visible,
            &infer_req.tools,
            &infer_req.tool_choice,
        );
        if !parsed.is_empty() {
            resp.content = cleaned;
            resp.tool_calls = parsed;
            if resp.finish_reason != BackendFinishReason::Cancelled {
                resp.finish_reason = BackendFinishReason::ToolCalls;
            }
        }
    }
}

// =============================================================================
// 1. Anthropic Messages API (`POST /v1/messages`)
// =============================================================================

pub fn parse_anthropic_messages_request_v36(
    body: &str,
    default_model_id: &str,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<(BackendInferRequest, bool), OpenAiWireError> {
    validate_http_json_body_bounds(body, supports_vision)?;
    let root = parse_json(body).map_err(|e| {
        OpenAiWireError::new(
            daehan_contract::OpenAiErrorCode::InvalidRequest,
            format!("invalid JSON request body: {e}"),
        )
    })?;
    let model_id = root
        .get("model")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_model_id)
        .to_owned();

    let mut messages = Vec::new();
    if let Some(sys_val) = root.get("system") {
        let sys_text = extract_text_from_blocks(sys_val);
        if !sys_text.trim().is_empty() {
            messages.push(BackendChatMessage::new(BackendChatRole::System, sys_text));
        }
    }

    let raw_msgs = root.get("messages").and_then(JsonValue::as_array).ok_or_else(|| {
        OpenAiWireError::new(
            daehan_contract::OpenAiErrorCode::InvalidRequest,
            "request missing 'messages' array",
        )
    })?;

    let mut total_images = 0usize;
    for item in raw_msgs {
        let role = match item.get("role").and_then(JsonValue::as_str).unwrap_or("user") {
            "assistant" => BackendChatRole::Assistant,
            "system" => BackendChatRole::System,
            _ => BackendChatRole::User,
        };
        match item.get("content") {
            Some(JsonValue::String(s)) => {
                messages.push(BackendChatMessage::new(role, s.clone()));
            }
            Some(JsonValue::Array(blocks)) => {
                let mut text_parts = Vec::new();
                let mut images = Vec::new();
                let mut tool_results: Vec<(Option<String>, String)> = Vec::new();
                for block in blocks {
                    let btype = block.get("type").and_then(JsonValue::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                                text_parts.push(t.to_owned());
                            }
                        }
                        "image" => {
                            if total_images >= MAX_IMAGES_PER_REQUEST {
                                return Err(OpenAiWireError::new(
                                    daehan_contract::OpenAiErrorCode::InvalidRequest,
                                    format!(
                                        "request exceeds maximum allowed images per request ({MAX_IMAGES_PER_REQUEST})"
                                    ),
                                ));
                            }
                            let rgb = decode_anthropic_image_block(
                                block,
                                supports_vision,
                                sensory_ring_path,
                            )?;
                            total_images += 1;
                            images.push(rgb);
                            text_parts.push(VISION_PLACEHOLDER.to_owned());
                        }
                        "tool_use" => {
                            let id = block.get("id").and_then(JsonValue::as_str).unwrap_or("toolu_0");
                            let name = block.get("name").and_then(JsonValue::as_str).unwrap_or("unknown");
                            let input_json = block
                                .get("input")
                                .map(JsonValue::to_json_string)
                                .unwrap_or_else(|| "{}".to_owned());
                            text_parts.push(format!(
                                "<tool_call>{{\"id\":{},\"name\":{},\"arguments\":{input_json}}}</tool_call>",
                                json_escape_str(id),
                                json_escape_str(name),
                            ));
                        }
                        "tool_result" => {
                            let tool_use_id = block
                                .get("tool_use_id")
                                .and_then(JsonValue::as_str)
                                .map(str::to_owned);
                            let content = block
                                .get("content")
                                .map(extract_text_from_blocks)
                                .unwrap_or_default();
                            tool_results.push((tool_use_id, content));
                        }
                        _ => {
                            if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                                text_parts.push(t.to_owned());
                            }
                        }
                    }
                }
                for (tool_id, content) in tool_results {
                    let mut m = BackendChatMessage::new(BackendChatRole::Tool, content);
                    m.tool_call_id = tool_id;
                    messages.push(m);
                }
                if !text_parts.is_empty() || !images.is_empty() {
                    let mut m = BackendChatMessage::new(role, text_parts.join("\n"));
                    m.images = images;
                    messages.push(m);
                } else if messages.is_empty() {
                    messages.push(BackendChatMessage::new(role, String::new()));
                }
            }
            _ => messages.push(BackendChatMessage::new(role, String::new())),
        }
    }
    if body.len() > MAX_OPENAI_BODY_BYTES && total_images == 0 {
        return Err(OpenAiWireError::with_status(
            daehan_contract::OpenAiErrorCode::InvalidRequest,
            413,
            format!(
                "text-only request body ({} B) exceeds {} B (4 MiB) limit",
                body.len(),
                MAX_OPENAI_BODY_BYTES
            ),
        ));
    }

    let max_tokens = root
        .get("max_tokens")
        .and_then(JsonValue::as_u64)
        .unwrap_or(1024)
        .min(u64::from(u32::MAX)) as u32;
    let temperature = root.get("temperature").and_then(JsonValue::as_f64).unwrap_or(0.0) as f32;
    let top_p = root.get("top_p").and_then(JsonValue::as_f64).unwrap_or(1.0) as f32;
    let stream = matches!(root.get("stream"), Some(JsonValue::Bool(true)));

    let mut stop_sequences = Vec::new();
    if let Some(arr) = root.get("stop_sequences").and_then(JsonValue::as_array) {
        for entry in arr {
            if let Some(s) = entry.as_str() {
                if !s.is_empty() {
                    stop_sequences.push(s.to_owned());
                }
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(arr) = root.get("tools").and_then(JsonValue::as_array) {
        for entry in arr {
            let name = entry.get("name").and_then(JsonValue::as_str).unwrap_or("").to_owned();
            let description = entry
                .get("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters_json = entry
                .get("input_schema")
                .or_else(|| entry.get("parameters"))
                .map(JsonValue::to_json_string)
                .unwrap_or_else(|| "{}".to_owned());
            if !name.is_empty() {
                tools.push(BackendToolDef { name, description, parameters_json });
            }
        }
    }
    let tool_choice = parse_tool_choice_policy(root.get("tool_choice"))?;

    Ok((
        BackendInferRequest {
            model_id,
            messages,
            max_tokens,
            temperature,
            top_p,
            stop_sequences,
            tools,
            tool_choice,
            seed: None,
            enable_thinking: false,
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar: None,
        },
        stream,
    ))
}

fn anthropic_stop_reason(
    reason: BackendFinishReason,
    tool_calls: &[BackendToolCall],
    matched_stop_sequence: Option<&str>,
) -> &'static str {
    if !tool_calls.is_empty() || reason == BackendFinishReason::ToolCalls {
        "tool_use"
    } else if matched_stop_sequence.is_some() {
        "stop_sequence"
    } else if reason == BackendFinishReason::Length {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn format_anthropic_stop_sequence_json(matched_stop_sequence: Option<&str>) -> String {
    matched_stop_sequence.map_or_else(|| "null".to_owned(), json_escape_str)
}

fn format_anthropic_message_json(
    msg_id: &str,
    resp: &BackendInferResponse,
    matched_stop_sequence: Option<&str>,
) -> String {
    let mut blocks = Vec::new();
    if !resp.content.is_empty() || resp.tool_calls.is_empty() {
        blocks.push(format!("{{\"type\":\"text\",\"text\":{}}}", json_escape_str(&resp.content)));
    }
    for tc in &resp.tool_calls {
        let input_json = parse_tool_input_json(&tc.arguments_json);
        blocks.push(format!(
            "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{input_json}}}",
            json_escape_str(&tc.id),
            json_escape_str(&tc.name),
        ));
    }
    let stop_reason =
        anthropic_stop_reason(resp.finish_reason, &resp.tool_calls, matched_stop_sequence);
    let stop_seq_json = format_anthropic_stop_sequence_json(matched_stop_sequence);
    format!(
        "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":{stop_seq_json},\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}",
        json_escape_str(msg_id),
        json_escape_str(&resp.model_id),
        blocks.join(","),
        json_escape_str(stop_reason),
        resp.prompt_tokens,
        resp.completion_tokens,
    )
}

fn anthropic_error_type(err: &BackendError) -> &'static str {
    match err {
        BackendError::InvalidRequest(_) => "invalid_request_error",
        BackendError::ModelNotFound(_) => "not_found_error",
        BackendError::RateLimited { .. } => "rate_limit_error",
        BackendError::BackendUnavailable(_) | BackendError::Timeout { .. } => "overloaded_error",
        BackendError::InferenceFailed(_) => "api_error",
    }
}

fn write_anthropic_err(stream: &mut TcpStream, code: u16, status: &str, err_type: &str, msg: &str) {
    let json = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
        json_escape_str(err_type),
        json_escape_str(msg),
    );
    let _ = write_http_json(stream, code, status, &json);
}

fn write_cascade_anthropic_err(stream: &mut TcpStream, err: CascadeDispatchError) {
    match err {
        CascadeDispatchError::Rejected { http_status, reason, .. } => {
            write_anthropic_err(
                stream,
                http_status,
                http_status_text(http_status),
                "permission_error",
                &reason,
            );
        }
        CascadeDispatchError::RequireUserOverflowConfirm {
            prompt_tokens,
            local_max_context_tokens,
        } => {
            write_anthropic_err(
                stream,
                409,
                "Conflict",
                "invalid_request_error",
                &format!(
                    "explicit user confirmation required before off-host context-overflow escalation (prompt_tokens={prompt_tokens} > local_max_context_tokens={local_max_context_tokens})"
                ),
            );
        }
        CascadeDispatchError::Backend(be) => {
            let (code, status) = map_backend_err_status(&be);
            let safe_msg = sanitize_external_error_message(code, &be.to_string());
            write_anthropic_err(stream, code, status, anthropic_error_type(&be), &safe_msg);
        }
    }
}

pub(crate) fn handle_anthropic_messages_routed(
    stream: &mut TcpStream,
    head: &ParsedHttpHead,
    body_str: &str,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    router: &CascadeRouter,
    sensory_ring_path: Option<&Path>,
    infer_req_and_stream: Option<(BackendInferRequest, bool)>,
) -> Result<(), String> {
    let cur_default = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| "daehan".to_owned());
    let (infer_req, want_stream) = match infer_req_and_stream {
        Some(pair) => pair,
        None => match parse_anthropic_messages_request_v36(
            body_str,
            &cur_default,
            backend.capabilities().supports_vision,
            sensory_ring_path,
        ) {
            Ok(v) => v,
            Err(wire_err) => {
                write_anthropic_err(
                    stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    "invalid_request_error",
                    &wire_err.message,
                );
                return Ok(());
            }
        },
    };
    if let Err(err) = validate_gateway_infer_request(&infer_req) {
        let (code, status) = map_backend_err_status(&err);
        write_anthropic_err(stream, code, status, anthropic_error_type(&err), &err.to_string());
        return Ok(());
    }

    let seq = req_counter.fetch_add(1, Ordering::Relaxed);
    let msg_id = format!("msg_daehan_{seq}");
    let user_stop_seqs = infer_req.stop_sequences.clone();
    let mut backend_req = infer_req.clone();
    if !user_stop_seqs.is_empty() {
        backend_req.stop_sequences.clear();
    }
    let routed_req = match build_routed_turn_request(head, body_str, backend_req, router) {
        Ok(r) => r,
        Err(err) => {
            write_cascade_anthropic_err(stream, err);
            return Ok(());
        }
    };

    if want_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let start_ev = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n",
            json_escape_str(&msg_id),
            json_escape_str(&infer_req.model_id),
        );
        let blk_start = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
        let (mut sse_started, mut write_failed) = (false, false);
        let mut tool_holdback = ToolCallSseHoldback::new();
        let mut accumulated = String::new();
        let mut emitted_stop_len = 0usize;
        let mut matched_stop: Option<String> = None;

        let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
            if !sse_started {
                if stream.write_all(header.as_bytes()).is_err()
                    || stream.write_all(start_ev.as_bytes()).is_err()
                    || stream.write_all(blk_start.as_bytes()).is_err()
                    || stream.flush().is_err()
                {
                    write_failed = true;
                    return false;
                }
                sse_started = true;
            }
            if chunk.text_delta.is_empty() {
                return true;
            }
            let raw_piece: String = if user_stop_seqs.is_empty() {
                chunk.text_delta.clone()
            } else {
                accumulated.push_str(&chunk.text_delta);
                match check_stop_sequences(&accumulated, &user_stop_seqs) {
                    StopMatchOutcome::Continue { safe_emit_len } => {
                        if safe_emit_len > emitted_stop_len {
                            let s = accumulated[emitted_stop_len..safe_emit_len].to_owned();
                            emitted_stop_len = safe_emit_len;
                            s
                        } else {
                            String::new()
                        }
                    }
                    StopMatchOutcome::Matched { prefix_len, matched_stop: m } => {
                        matched_stop = Some(m);
                        let s = if prefix_len > emitted_stop_len {
                            let piece = accumulated[emitted_stop_len..prefix_len].to_owned();
                            emitted_stop_len = prefix_len;
                            piece
                        } else {
                            String::new()
                        };
                        accumulated.truncate(prefix_len);
                        let safe_delta = tool_holdback.push(&s);
                        if !safe_delta.is_empty() {
                            let ev = format!(
                                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                                json_escape_str(&safe_delta),
                            );
                            if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                                write_failed = true;
                            }
                        }
                        return false;
                    }
                }
            };
            let safe_delta = tool_holdback.push(&raw_piece);
            if !safe_delta.is_empty() {
                let ev = format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                    json_escape_str(&safe_delta),
                );
                if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                    return false;
                }
            }
            true
        };

        match router.dispatch(backend, &routed_req, Some(&mut stream_cb)) {
            Ok(routed_resp) => {
                let mut resp = routed_resp.response;
                if !write_failed {
                    if !sse_started {
                        if stream.write_all(header.as_bytes()).is_err()
                            || stream.write_all(start_ev.as_bytes()).is_err()
                            || stream.write_all(blk_start.as_bytes()).is_err()
                        {
                            return Ok(());
                        }
                    }
                    if !user_stop_seqs.is_empty() && matched_stop.is_none() && accumulated.len() > emitted_stop_len {
                        let safe = tool_holdback.push(&accumulated[emitted_stop_len..]);
                        if !safe.is_empty() {
                            let ev = format!(
                                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                                json_escape_str(&safe),
                            );
                            let _ = stream.write_all(ev.as_bytes());
                        }
                    }
                    let tail = tool_holdback.finish();
                    if !tail.is_empty() {
                        let ev = format!(
                            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                            json_escape_str(&tail),
                        );
                        let _ = stream.write_all(ev.as_bytes());
                    }
                    if matched_stop.is_some() {
                        resp.content = accumulated;
                        resp.finish_reason = BackendFinishReason::Stop;
                    }
                    normalize_response_tools(&infer_req, &mut resp);
                    let blk_stop = "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n";
                    if stream.write_all(blk_stop.as_bytes()).is_err() {
                        return Ok(());
                    }
                    for (idx, tc) in resp.tool_calls.iter().enumerate() {
                        let block_idx = idx + 1;
                        let input_json = parse_tool_input_json(&tc.arguments_json);
                        let t_start = format!(
                            "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{block_idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}\n\n",
                            json_escape_str(&tc.id),
                            json_escape_str(&tc.name),
                        );
                        let t_delta = format!(
                            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}\n\n",
                            json_escape_str(&input_json),
                        );
                        let t_stop = format!(
                            "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{block_idx}}}\n\n"
                        );
                        if stream.write_all(t_start.as_bytes()).is_err()
                            || stream.write_all(t_delta.as_bytes()).is_err()
                            || stream.write_all(t_stop.as_bytes()).is_err()
                        {
                            return Ok(());
                        }
                    }
                    let stop_reason =
                        anthropic_stop_reason(resp.finish_reason, &resp.tool_calls, matched_stop.as_deref());
                    let stop_seq_json = format_anthropic_stop_sequence_json(matched_stop.as_deref());
                    let msg_delta = format!(
                        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":{stop_seq_json}}},\"usage\":{{\"output_tokens\":{}}}}}\n\n",
                        json_escape_str(stop_reason),
                        resp.completion_tokens,
                    );
                    let _ = stream.write_all(msg_delta.as_bytes());
                    let _ = stream.write_all(b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
                    let _ = stream.flush();
                }
            }
            Err(err) => {
                if !write_failed {
                    if !sse_started {
                        write_cascade_anthropic_err(stream, err);
                    } else if let CascadeDispatchError::Backend(be) = err {
                        let (code, _) = map_backend_err_status(&be);
                        let safe_msg = sanitize_external_error_message(code, &be.to_string());
                        let err_ev = format!(
                            "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}\n\n",
                            json_escape_str(anthropic_error_type(&be)),
                            json_escape_str(&safe_msg),
                        );
                        let _ = stream.write_all(err_ev.as_bytes());
                        let _ = stream.flush();
                    }
                }
            }
        }
    } else if !user_stop_seqs.is_empty() {
        let mut accumulated = String::new();
        let mut matched_stop: Option<String> = None;
        let mut cb = |chunk: &StreamTokenChunk| -> bool {
            if !chunk.text_delta.is_empty() {
                accumulated.push_str(&chunk.text_delta);
                if let StopMatchOutcome::Matched { prefix_len, matched_stop: m } =
                    check_stop_sequences(&accumulated, &user_stop_seqs)
                {
                    accumulated.truncate(prefix_len);
                    matched_stop = Some(m);
                    return false;
                }
            }
            true
        };
        match router.dispatch(backend, &routed_req, Some(&mut cb)) {
            Ok(routed_resp) => {
                let mut resp = routed_resp.response;
                if matched_stop.is_some() {
                    resp.content = accumulated;
                    resp.finish_reason = BackendFinishReason::Stop;
                }
                normalize_response_tools(&infer_req, &mut resp);
                let json = format_anthropic_message_json(&msg_id, &resp, matched_stop.as_deref());
                let _ = write_http_json(stream, 200, "OK", &json);
            }
            Err(err) => write_cascade_anthropic_err(stream, err),
        }
    } else {
        match router.dispatch(backend, &routed_req, None) {
            Ok(routed_resp) => {
                let mut resp = routed_resp.response;
                normalize_response_tools(&infer_req, &mut resp);
                let json = format_anthropic_message_json(&msg_id, &resp, None);
                let _ = write_http_json(stream, 200, "OK", &json);
            }
            Err(err) => write_cascade_anthropic_err(stream, err),
        }
    }
    let _ = unix_epoch_secs();
    Ok(())
}
