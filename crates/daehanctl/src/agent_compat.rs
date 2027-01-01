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

use daehan_contract::TurnTimingsReport;
use daehan_core::{
    check_stop_sequences, json_escape_str, parse_json, BackendChatMessage, BackendChatRole,
    BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendToolCall,
    BackendToolDef, InferenceBackendPort, JsonValue, StopMatchOutcome, StreamTokenChunk,
    ToolChoicePolicy,
};

use crate::apps::vlm::wire_images::{
    decode_anthropic_image_block, MAX_IMAGES_PER_REQUEST, VISION_PLACEHOLDER,
};
use crate::http_gateway_util::{
    build_routed_turn_request, extract_content_text, map_backend_err_status, unix_epoch_secs,
    validate_gateway_infer_request, write_http_json, ParsedHttpHead,
};
use crate::openai_wire::{
    http_status_text, parse_bare_xml_tool_calls_with_declared_tools,
    parse_structured_tool_calls_safe, parse_tool_choice_policy, sanitize_external_error_message,
    split_non_stream_reasoning, validate_http_json_body_bounds, OpenAiWireError,
    SseReasoningAndToolSplitter, MAX_OPENAI_BODY_BYTES,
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
    let (thinking, visible) = split_non_stream_reasoning(&resp.content);
    if resp.tool_calls.is_empty()
        && !infer_req.tools.is_empty()
        && !matches!(infer_req.tool_choice, ToolChoicePolicy::None)
    {
        let (mut cleaned, mut parsed) = parse_structured_tool_calls_safe(
            &visible,
            &infer_req.tools,
            &infer_req.tool_choice,
        );
        if parsed.is_empty() && visible.contains("<function=") {
            (cleaned, parsed) = parse_bare_xml_tool_calls_with_declared_tools(
                &visible,
                &infer_req.tools,
                &infer_req.tool_choice,
            );
        }
        if !parsed.is_empty() {
            resp.content = if thinking.is_empty() {
                cleaned
            } else if cleaned.is_empty() {
                format!("<think>{thinking}</think>")
            } else {
                format!("<think>{thinking}</think>\n{cleaned}")
            };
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
    let enable_thinking = matches!(root.get("enable_thinking"), Some(JsonValue::Bool(true)))
        || root
            .get("thinking")
            .and_then(|v| v.get("type"))
            .and_then(JsonValue::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("enabled"));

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
            enable_thinking,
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
    cached_input_tokens: u32,
) -> String {
    let (thinking, visible) = split_non_stream_reasoning(&resp.content);
    let mut blocks = Vec::new();
    if !thinking.is_empty() {
        blocks.push(format!(
            "{{\"type\":\"thinking\",\"thinking\":{},\"signature\":\"\"}}",
            json_escape_str(&thinking)
        ));
    }
    if !visible.is_empty() || (thinking.is_empty() && resp.tool_calls.is_empty()) {
        blocks.push(format!(
            "{{\"type\":\"text\",\"text\":{}}}",
            json_escape_str(&visible)
        ));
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
    let safe_cached = cached_input_tokens.min(resp.prompt_tokens);
    let uncached_input = resp.prompt_tokens.saturating_sub(safe_cached);
    format!(
        "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":{stop_seq_json},\"usage\":{{\"input_tokens\":{uncached_input},\"output_tokens\":{},\"cache_read_input_tokens\":{safe_cached}}}}}",
        json_escape_str(msg_id),
        json_escape_str(&resp.model_id),
        blocks.join(","),
        json_escape_str(stop_reason),
        resp.completion_tokens,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnthropicBlockKind {
    Thinking,
    Text,
}

struct AnthropicStreamBlocks {
    next_idx: usize,
    active: Option<(usize, AnthropicBlockKind)>,
}

impl AnthropicStreamBlocks {
    fn new() -> Self {
        Self {
            next_idx: 0,
            active: None,
        }
    }

    fn ensure_block(
        &mut self,
        kind: AnthropicBlockKind,
        stream: &mut TcpStream,
    ) -> Result<usize, ()> {
        if let Some((idx, cur_kind)) = self.active {
            if cur_kind == kind {
                return Ok(idx);
            }
            if cur_kind == AnthropicBlockKind::Thinking {
                let sig_ev = format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"\"}}}}\n\n"
                );
                if stream.write_all(sig_ev.as_bytes()).is_err() {
                    return Err(());
                }
            }
            let stop_ev = format!(
                "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{idx}}}\n\n"
            );
            if stream.write_all(stop_ev.as_bytes()).is_err() {
                return Err(());
            }
            self.active = None;
        }
        let idx = self.next_idx;
        self.next_idx += 1;
        let start_ev = match kind {
            AnthropicBlockKind::Thinking => format!(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}}}\n\n"
            ),
            AnthropicBlockKind::Text => format!(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n"
            ),
        };
        if stream.write_all(start_ev.as_bytes()).is_err() {
            return Err(());
        }
        self.active = Some((idx, kind));
        Ok(idx)
    }

    fn close_active(&mut self, stream: &mut TcpStream) -> Result<(), ()> {
        if let Some((idx, cur_kind)) = self.active.take() {
            if cur_kind == AnthropicBlockKind::Thinking {
                let sig_ev = format!(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"\"}}}}\n\n"
                );
                if stream.write_all(sig_ev.as_bytes()).is_err() {
                    return Err(());
                }
            }
            let stop_ev = format!(
                "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{idx}}}\n\n"
            );
            if stream.write_all(stop_ev.as_bytes()).is_err() {
                return Err(());
            }
        }
        Ok(())
    }

    fn emit_split_deltas(
        &mut self,
        thinking: &str,
        content: &str,
        stream: &mut TcpStream,
    ) -> Result<(), ()> {
        if !thinking.is_empty() {
            let idx = self.ensure_block(AnthropicBlockKind::Thinking, stream)?;
            let ev = format!(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}\n\n",
                json_escape_str(thinking),
            );
            if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                return Err(());
            }
        }
        if !content.is_empty() {
            let idx = self.ensure_block(AnthropicBlockKind::Text, stream)?;
            let ev = format!(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}\n\n",
                json_escape_str(content),
            );
            if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                return Err(());
            }
        }
        Ok(())
    }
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
    handle_anthropic_messages_routed_with_timings(
        stream,
        head,
        body_str,
        backend,
        default_model_id,
        req_counter,
        router,
        sensory_ring_path,
        infer_req_and_stream,
        None,
    )
}

pub(crate) fn handle_anthropic_messages_routed_with_timings(
    stream: &mut TcpStream,
    head: &ParsedHttpHead,
    body_str: &str,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    router: &CascadeRouter,
    sensory_ring_path: Option<&Path>,
    infer_req_and_stream: Option<(BackendInferRequest, bool)>,
    get_timings: Option<&dyn Fn() -> TurnTimingsReport>,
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
        let build_start_ev = |input_tokens: u32| -> String {
            format!(
                "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{input_tokens},\"output_tokens\":0}}}}}}\n\n",
                json_escape_str(&msg_id),
                json_escape_str(&infer_req.model_id),
            )
        };
        let (mut sse_started, mut write_failed) = (false, false);
        let holdback_tools = !infer_req.tools.is_empty()
            && !matches!(infer_req.tool_choice, ToolChoicePolicy::None);
        let mut splitter = SseReasoningAndToolSplitter::with_tool_holdback(holdback_tools);
        let mut blocks = AnthropicStreamBlocks::new();
        let mut accumulated = String::new();
        let mut emitted_stop_len = 0usize;
        let mut matched_stop: Option<String> = None;

        let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
            if !sse_started {
                let start_ev = build_start_ev(chunk.prompt_tokens);
                if stream.write_all(header.as_bytes()).is_err()
                    || stream.write_all(start_ev.as_bytes()).is_err()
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
                        let (r_delta, c_delta) = splitter.push(&s);
                        if blocks.emit_split_deltas(&r_delta, &c_delta, stream).is_err() {
                            write_failed = true;
                        }
                        return false;
                    }
                }
            };
            let (r_delta, c_delta) = splitter.push(&raw_piece);
            if blocks.emit_split_deltas(&r_delta, &c_delta, stream).is_err() {
                write_failed = true;
                return false;
            }
            true
        };

        match router.dispatch(backend, &routed_req, Some(&mut stream_cb)) {
            Ok(routed_resp) => {
                let mut resp = routed_resp.response;
                if !write_failed {
                    if !sse_started {
                        let start_ev = build_start_ev(resp.prompt_tokens);
                        if stream.write_all(header.as_bytes()).is_err()
                            || stream.write_all(start_ev.as_bytes()).is_err()
                        {
                            return Ok(());
                        }
                    }
                    if !user_stop_seqs.is_empty() && matched_stop.is_none() && accumulated.len() > emitted_stop_len {
                        let (r_delta, c_delta) = splitter.push(&accumulated[emitted_stop_len..]);
                        if blocks.emit_split_deltas(&r_delta, &c_delta, stream).is_err() {
                            return Ok(());
                        }
                    }
                    let (r_tail, c_tail) = splitter.finish();
                    if blocks.emit_split_deltas(&r_tail, &c_tail, stream).is_err() {
                        return Ok(());
                    }
                    if matched_stop.is_some() {
                        resp.content = accumulated;
                        resp.finish_reason = BackendFinishReason::Stop;
                    }
                    normalize_response_tools(&infer_req, &mut resp);
                    if resp.tool_calls.is_empty() {
                        let suppressed = splitter.take_suppressed_blocks();
                        if !suppressed.is_empty()
                            && blocks.emit_split_deltas("", &suppressed, stream).is_err()
                        {
                            return Ok(());
                        }
                    }
                    if blocks.close_active(stream).is_err() {
                        return Ok(());
                    }
                    if blocks.next_idx == 0 && resp.tool_calls.is_empty() {
                        if blocks.ensure_block(AnthropicBlockKind::Text, stream).is_err()
                            || blocks.close_active(stream).is_err()
                        {
                            return Ok(());
                        }
                    }
                    for tc in &resp.tool_calls {
                        let block_idx = blocks.next_idx;
                        blocks.next_idx += 1;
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
                    let timings = get_timings.map_or_else(TurnTimingsReport::default, |f| f());
                    let cached_tokens = timings.cached_prompt_tokens.min(resp.prompt_tokens);
                    let uncached_input = resp.prompt_tokens.saturating_sub(cached_tokens);
                    let stop_reason =
                        anthropic_stop_reason(resp.finish_reason, &resp.tool_calls, matched_stop.as_deref());
                    let stop_seq_json = format_anthropic_stop_sequence_json(matched_stop.as_deref());
                    let msg_delta = format!(
                        "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":{stop_seq_json}}},\"usage\":{{\"input_tokens\":{uncached_input},\"output_tokens\":{},\"cache_read_input_tokens\":{cached_tokens}}}}}\n\n",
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
                let timings = get_timings.map_or_else(TurnTimingsReport::default, |f| f());
                let json = format_anthropic_message_json(
                    &msg_id,
                    &resp,
                    matched_stop.as_deref(),
                    timings.cached_prompt_tokens,
                );
                let _ = write_http_json(stream, 200, "OK", &json);
            }
            Err(err) => write_cascade_anthropic_err(stream, err),
        }
    } else {
        match router.dispatch(backend, &routed_req, None) {
            Ok(routed_resp) => {
                let mut resp = routed_resp.response;
                normalize_response_tools(&infer_req, &mut resp);
                let timings = get_timings.map_or_else(TurnTimingsReport::default, |f| f());
                let json = format_anthropic_message_json(
                    &msg_id,
                    &resp,
                    None,
                    timings.cached_prompt_tokens,
                );
                let _ = write_http_json(stream, 200, "OK", &json);
            }
            Err(err) => write_cascade_anthropic_err(stream, err),
        }
    }
    let _ = unix_epoch_secs();
    Ok(())
}
