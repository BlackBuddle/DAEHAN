// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! OpenAI Responses API (`POST /v1/responses`) mounted inside `daehanctl serve-openai`
//! (`#![forbid(unsafe_code)]`, `0` external crates, unified body/depth bounds, `tool_choice`,
//! multimodal `data:image/*` + `sensory://<slot>`, and `CascadeRouter` / `OutboundLeakGuard`).

use std::io::Write;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use daehan_contract::{OpenAiErrorCode, TurnTimingsReport};
use daehan_core::{
    json_escape_str, parse_json, BackendChatMessage, BackendChatRole, BackendInferRequest,
    BackendInferResponse, BackendToolDef, InferenceBackendPort, JsonValue, StreamTokenChunk,
    ToolChoicePolicy,
};

use crate::agent_compat::{
    extract_text_from_blocks, normalize_response_tools, parse_tool_input_json,
};
use crate::apps::vlm::wire_images::{
    decode_wire_image_url, MAX_IMAGES_PER_REQUEST, VISION_PLACEHOLDER,
};
use crate::http_gateway_util::{
    build_routed_turn_request, format_openai_error_json, map_backend_err_status, unix_epoch_secs,
    validate_gateway_infer_request, write_http_json, ParsedHttpHead,
};
use crate::openai_wire::{
    estimate_reasoning_tokens, http_status_text, parse_tool_choice_policy,
    sanitize_external_error_message, split_non_stream_reasoning, validate_http_json_body_bounds,
    OpenAiWireError, SseReasoningAndToolSplitter, MAX_OPENAI_BODY_BYTES,
};
use crate::providers::{CascadeDispatchError, CascadeRouter};

pub fn parse_openai_responses_request_v36(
    body: &str,
    default_model_id: &str,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<(BackendInferRequest, bool), OpenAiWireError> {
    validate_http_json_body_bounds(body, supports_vision)?;
    let root = parse_json(body).map_err(|e| {
        OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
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
    if let Some(inst) = root.get("instructions").and_then(JsonValue::as_str) {
        if !inst.trim().is_empty() {
            messages.push(BackendChatMessage::new(BackendChatRole::System, inst.to_owned()));
        }
    }

    let mut total_images = 0usize;
    match root.get("input") {
        Some(JsonValue::String(s)) => {
            messages.push(BackendChatMessage::new(BackendChatRole::User, s.clone()));
        }
        Some(JsonValue::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    messages.push(BackendChatMessage::new(BackendChatRole::User, s.to_owned()));
                    continue;
                }
                let item_type = item.get("type").and_then(JsonValue::as_str).unwrap_or("");
                if item_type == "reasoning" {
                    continue;
                }
                if item_type == "function_call_output" {
                    let call_id = item.get("call_id").and_then(JsonValue::as_str).map(str::to_owned);
                    let output_str = match item.get("output") {
                        Some(JsonValue::String(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => String::new(),
                    };
                    let mut m = BackendChatMessage::new(BackendChatRole::Tool, output_str);
                    m.tool_call_id = call_id;
                    messages.push(m);
                    continue;
                }
                if item_type == "function_call" {
                    let name = item.get("name").and_then(JsonValue::as_str).unwrap_or("unknown");
                    let args = item.get("arguments").and_then(JsonValue::as_str).unwrap_or("{}");
                    let call_id = item.get("call_id").and_then(JsonValue::as_str).unwrap_or("call_0");
                    let content = format!(
                        "<tool_call>{{\"id\":{},\"name\":{},\"arguments\":{}}}</tool_call>",
                        json_escape_str(call_id),
                        json_escape_str(name),
                        parse_tool_input_json(args),
                    );
                    messages.push(BackendChatMessage::new(BackendChatRole::Assistant, content));
                    continue;
                }
                let role = match item.get("role").and_then(JsonValue::as_str).unwrap_or("user") {
                    "system" | "developer" => BackendChatRole::System,
                    "assistant" => BackendChatRole::Assistant,
                    "tool" => BackendChatRole::Tool,
                    _ => BackendChatRole::User,
                };
                let (content, images) = match item.get("content") {
                    Some(JsonValue::String(s)) => (s.clone(), Vec::new()),
                    Some(JsonValue::Array(blocks)) => {
                        let mut parts = Vec::new();
                        let mut imgs = Vec::new();
                        for block in blocks {
                            if let Some(s) = block.as_str() {
                                parts.push(s.to_owned());
                                continue;
                            }
                            let btype = block.get("type").and_then(JsonValue::as_str).unwrap_or("");
                            if matches!(btype, "input_image" | "image_url") {
                                if total_images >= MAX_IMAGES_PER_REQUEST {
                                    return Err(OpenAiWireError::new(
                                        OpenAiErrorCode::InvalidRequest,
                                        format!(
                                            "request exceeds maximum allowed images per request ({MAX_IMAGES_PER_REQUEST})"
                                        ),
                                    ));
                                }
                                let url = block
                                    .get("image_url")
                                    .and_then(|v| {
                                        v.as_str().or_else(|| v.get("url").and_then(JsonValue::as_str))
                                    })
                                    .or_else(|| block.get("url").and_then(JsonValue::as_str))
                                    .ok_or_else(|| {
                                        OpenAiWireError::new(
                                            OpenAiErrorCode::InvalidRequest,
                                            "input_image content block missing string 'image_url'",
                                        )
                                    })?;
                                let rgb =
                                    decode_wire_image_url(url, supports_vision, sensory_ring_path)?;
                                total_images += 1;
                                imgs.push(rgb);
                                parts.push(VISION_PLACEHOLDER.to_owned());
                            } else if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                                parts.push(t.to_owned());
                            }
                        }
                        (parts.join("\n"), imgs)
                    }
                    Some(other) => (extract_text_from_blocks(other), Vec::new()),
                    None => (String::new(), Vec::new()),
                };
                let mut msg = BackendChatMessage::new(role, content);
                msg.images = images;
                messages.push(msg);
            }
        }
        None => {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "request missing 'input' string or array",
            ));
        }
        Some(_) => {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "'input' must be a string or array",
            ));
        }
    }
    if body.len() > MAX_OPENAI_BODY_BYTES && total_images == 0 {
        return Err(OpenAiWireError::with_status(
            OpenAiErrorCode::InvalidRequest,
            413,
            format!(
                "text-only request body ({} B) exceeds {} B (4 MiB) limit",
                body.len(),
                MAX_OPENAI_BODY_BYTES
            ),
        ));
    }

    let max_tokens = root
        .get("max_output_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(1024)
        .min(u64::from(u32::MAX)) as u32;
    let temperature = root.get("temperature").and_then(JsonValue::as_f64).unwrap_or(0.0) as f32;
    let top_p = root.get("top_p").and_then(JsonValue::as_f64).unwrap_or(1.0) as f32;
    let stream = matches!(root.get("stream"), Some(JsonValue::Bool(true)));
    let reasoning_enabled = match root.get("reasoning") {
        None | Some(JsonValue::Null) | Some(JsonValue::Bool(false)) => false,
        Some(JsonValue::Bool(true)) => true,
        Some(JsonValue::String(s)) => {
            let low = s.trim().to_ascii_lowercase();
            !matches!(low.as_str(), "" | "none" | "off" | "disabled" | "false")
        }
        Some(JsonValue::Object(map)) => {
            if matches!(map.get("enabled"), Some(JsonValue::Bool(false))) {
                false
            } else if let Some(effort) = map.get("effort").and_then(JsonValue::as_str) {
                let low = effort.trim().to_ascii_lowercase();
                !matches!(low.as_str(), "" | "none" | "off" | "disabled")
            } else {
                !map.is_empty()
            }
        }
        Some(_) => false,
    };
    let enable_thinking =
        matches!(root.get("enable_thinking"), Some(JsonValue::Bool(true))) || reasoning_enabled;

    let mut tools = Vec::new();
    if let Some(arr) = root.get("tools").and_then(JsonValue::as_array) {
        for entry in arr {
            let func = entry.get("function").unwrap_or(entry);
            let name = func.get("name").and_then(JsonValue::as_str).unwrap_or("").to_owned();
            let description = func
                .get("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters_json = func
                .get("parameters")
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
            stop_sequences: Vec::new(),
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

fn format_openai_response_json(
    resp_id: &str,
    msg_id: &str,
    created_at: u64,
    resp: &BackendInferResponse,
    timings: &TurnTimingsReport,
) -> String {
    let (thinking, visible) = split_non_stream_reasoning(&resp.content);
    let mut output_items = Vec::new();
    if !thinking.is_empty() {
        let rs_id = format!("rs_{resp_id}");
        output_items.push(format!(
            "{{\"id\":{},\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[{{\"type\":\"summary_text\",\"text\":{}}}]}}",
            json_escape_str(&rs_id),
            json_escape_str(&thinking),
        ));
    }
    if !visible.is_empty() || (thinking.is_empty() && resp.tool_calls.is_empty()) {
        output_items.push(format!(
            "{{\"id\":{},\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":{},\"annotations\":[]}}]}}",
            json_escape_str(msg_id),
            json_escape_str(&visible),
        ));
    }
    for (idx, tc) in resp.tool_calls.iter().enumerate() {
        let fc_id = format!("fc_{resp_id}_{idx}");
        output_items.push(format!(
            "{{\"id\":{},\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":{},\"name\":{},\"arguments\":{}}}",
            json_escape_str(&fc_id),
            json_escape_str(&tc.id),
            json_escape_str(&tc.name),
            json_escape_str(&tc.arguments_json),
        ));
    }
    let total_tokens = resp.prompt_tokens.saturating_add(resp.completion_tokens);
    let cached_tokens = timings.cached_prompt_tokens.min(resp.prompt_tokens);
    let reasoning_tokens = estimate_reasoning_tokens(&thinking, timings.reasoning_tokens)
        .min(resp.completion_tokens);
    format!(
        "{{\"id\":{},\"object\":\"response\",\"created_at\":{created_at},\"status\":\"completed\",\"model\":{},\"output\":[{}],\"output_text\":{},\"usage\":{{\"input_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{cached_tokens}}},\"output_tokens\":{},\"output_tokens_details\":{{\"reasoning_tokens\":{reasoning_tokens}}},\"total_tokens\":{total_tokens}}}}}",
        json_escape_str(resp_id),
        json_escape_str(&resp.model_id),
        output_items.join(","),
        json_escape_str(&visible),
        resp.prompt_tokens,
        resp.completion_tokens,
    )
}

struct ResponsesStreamTracker {
    next_output_idx: usize,
    reasoning_idx: Option<usize>,
    reasoning_closed: bool,
    reasoning_id: String,
    reasoning_text: String,
    msg_idx: Option<usize>,
    msg_id_js: String,
}

impl ResponsesStreamTracker {
    fn new(resp_id: &str, msg_id: &str) -> Self {
        Self {
            next_output_idx: 0,
            reasoning_idx: None,
            reasoning_closed: false,
            reasoning_id: format!("rs_{resp_id}"),
            reasoning_text: String::new(),
            msg_idx: None,
            msg_id_js: json_escape_str(msg_id),
        }
    }

    fn ensure_reasoning_open(&mut self, stream: &mut TcpStream) -> Result<usize, ()> {
        if let Some(idx) = self.reasoning_idx {
            return Ok(idx);
        }
        let idx = self.next_output_idx;
        self.next_output_idx += 1;
        let rs_id_js = json_escape_str(&self.reasoning_id);
        let ev = format!(
            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":{idx},\"item\":{{\"id\":{rs_id_js},\"type\":\"reasoning\",\"status\":\"in_progress\",\"summary\":[]}}}}\n\n"
        );
        if stream.write_all(ev.as_bytes()).is_err() {
            return Err(());
        }
        self.reasoning_idx = Some(idx);
        Ok(idx)
    }

    fn close_reasoning_if_open(&mut self, stream: &mut TcpStream) -> Result<(), ()> {
        let Some(idx) = self.reasoning_idx else {
            return Ok(());
        };
        if self.reasoning_closed {
            return Ok(());
        }
        let rs_id_js = json_escape_str(&self.reasoning_id);
        let rs_text_js = json_escape_str(&self.reasoning_text);
        let summary_done = format!(
            "event: response.reasoning_summary_text.done\ndata: {{\"type\":\"response.reasoning_summary_text.done\",\"item_id\":{rs_id_js},\"output_index\":{idx},\"summary_index\":0,\"text\":{rs_text_js}}}\n\n"
        );
        let item_done = format!(
            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":{idx},\"item\":{{\"id\":{rs_id_js},\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[{{\"type\":\"summary_text\",\"text\":{rs_text_js}}}]}}}}\n\n"
        );
        if stream.write_all(summary_done.as_bytes()).is_err()
            || stream.write_all(item_done.as_bytes()).is_err()
        {
            return Err(());
        }
        self.reasoning_closed = true;
        Ok(())
    }

    fn ensure_message_open(&mut self, stream: &mut TcpStream) -> Result<usize, ()> {
        self.close_reasoning_if_open(stream)?;
        if let Some(idx) = self.msg_idx {
            return Ok(idx);
        }
        let idx = self.next_output_idx;
        self.next_output_idx += 1;
        let ev = format!(
            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":{idx},\"item\":{{\"id\":{},\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}}}\n\n",
            self.msg_id_js,
        );
        if stream.write_all(ev.as_bytes()).is_err() {
            return Err(());
        }
        self.msg_idx = Some(idx);
        Ok(idx)
    }

    fn emit_deltas(
        &mut self,
        reasoning_delta: &str,
        content_delta: &str,
        stream: &mut TcpStream,
    ) -> Result<(), ()> {
        if !reasoning_delta.is_empty() {
            let idx = self.ensure_reasoning_open(stream)?;
            self.reasoning_text.push_str(reasoning_delta);
            let rs_id_js = json_escape_str(&self.reasoning_id);
            let ev = format!(
                "event: response.reasoning_summary_text.delta\ndata: {{\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":{rs_id_js},\"output_index\":{idx},\"summary_index\":0,\"delta\":{}}}\n\n",
                json_escape_str(reasoning_delta),
            );
            if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                return Err(());
            }
        }
        if !content_delta.is_empty() {
            let idx = self.ensure_message_open(stream)?;
            let ev = format!(
                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":{},\"output_index\":{idx},\"content_index\":0,\"delta\":{}}}\n\n",
                self.msg_id_js,
                json_escape_str(content_delta),
            );
            if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                return Err(());
            }
        }
        Ok(())
    }
}

fn write_cascade_responses_err(stream: &mut TcpStream, err: CascadeDispatchError) {
    match err {
        CascadeDispatchError::Rejected { http_status, verdict, reason } => {
            let json = format!(
                "{{\"error\":{{\"message\":{},\"verdict\":{}}}}}",
                json_escape_str(&reason),
                json_escape_str(&format!("{verdict:?}")),
            );
            let _ = write_http_json(stream, http_status, http_status_text(http_status), &json);
        }
        CascadeDispatchError::RequireUserOverflowConfirm {
            prompt_tokens,
            local_max_context_tokens,
        } => {
            let json = format!(
                "{{\"error\":{{\"code\":\"require_user_overflow_confirm\",\"verdict\":\"RequireUserOverflowConfirm\",\"prompt_tokens\":{prompt_tokens},\"local_max_context_tokens\":{local_max_context_tokens},\"message\":\"explicit user confirmation required before off-host context-overflow escalation\"}}}}"
            );
            let _ = write_http_json(stream, 409, "Conflict", &json);
        }
        CascadeDispatchError::Backend(be) => {
            let (code, status) = map_backend_err_status(&be);
            let json = format_openai_error_json(&be);
            let _ = write_http_json(stream, code, status, &json);
        }
    }
}

pub(crate) fn handle_openai_responses_routed(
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
    handle_openai_responses_routed_with_timings(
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

pub(crate) fn handle_openai_responses_routed_with_timings(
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
        None => match parse_openai_responses_request_v36(
            body_str,
            &cur_default,
            backend.capabilities().supports_vision,
            sensory_ring_path,
        ) {
            Ok(v) => v,
            Err(wire_err) => {
                let _ = write_http_json(
                    stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    &wire_err.to_json(),
                );
                return Ok(());
            }
        },
    };
    if let Err(err) = validate_gateway_infer_request(&infer_req) {
        let (code, status) = map_backend_err_status(&err);
        let json = format_openai_error_json(&err);
        let _ = write_http_json(stream, code, status, &json);
        return Ok(());
    }

    let routed_req = match build_routed_turn_request(head, body_str, infer_req.clone(), router) {
        Ok(r) => r,
        Err(err) => {
            write_cascade_responses_err(stream, err);
            return Ok(());
        }
    };

    let seq = req_counter.fetch_add(1, Ordering::Relaxed);
    let created_at = unix_epoch_secs();
    let resp_id = format!("resp_daehan_{seq}");
    let msg_id = format!("msg_daehan_{seq}");

    if want_stream {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let created_ev = format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":{},\"object\":\"response\",\"created_at\":{created_at},\"status\":\"in_progress\",\"model\":{},\"output\":[]}}}}\n\n",
            json_escape_str(&resp_id),
            json_escape_str(&infer_req.model_id),
        );
        let (mut sse_started, mut write_failed) = (false, false);
        let holdback_tools = !infer_req.tools.is_empty()
            && !matches!(infer_req.tool_choice, ToolChoicePolicy::None);
        let mut splitter = SseReasoningAndToolSplitter::with_tool_holdback(holdback_tools);
        let mut tracker = ResponsesStreamTracker::new(&resp_id, &msg_id);
        let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
            if !sse_started {
                if stream.write_all(header.as_bytes()).is_err()
                    || stream.write_all(created_ev.as_bytes()).is_err()
                    || stream.flush().is_err()
                {
                    write_failed = true;
                    return false;
                }
                sse_started = true;
            }
            let (r_delta, c_delta) = splitter.push(&chunk.text_delta);
            if tracker.emit_deltas(&r_delta, &c_delta, stream).is_err() {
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
                        if stream.write_all(header.as_bytes()).is_err()
                            || stream.write_all(created_ev.as_bytes()).is_err()
                        {
                            return Ok(());
                        }
                    }
                    let (r_tail, c_tail) = splitter.finish();
                    if tracker.emit_deltas(&r_tail, &c_tail, stream).is_err() {
                        return Ok(());
                    }
                    normalize_response_tools(&infer_req, &mut resp);
                    if resp.tool_calls.is_empty() {
                        let suppressed = splitter.take_suppressed_blocks();
                        if !suppressed.is_empty()
                            && tracker.emit_deltas("", &suppressed, stream).is_err()
                        {
                            return Ok(());
                        }
                    }
                    if tracker.close_reasoning_if_open(stream).is_err() {
                        return Ok(());
                    }
                    let (_, visible_content) = split_non_stream_reasoning(&resp.content);
                    if tracker.msg_idx.is_some()
                        || !visible_content.is_empty()
                        || (tracker.reasoning_idx.is_none() && resp.tool_calls.is_empty())
                    {
                        let Ok(m_idx) = tracker.ensure_message_open(stream) else {
                            return Ok(());
                        };
                        let vis_js = json_escape_str(&visible_content);
                        let done_ev = format!(
                            "event: response.output_text.done\ndata: {{\"type\":\"response.output_text.done\",\"item_id\":{},\"output_index\":{m_idx},\"content_index\":0,\"text\":{vis_js}}}\n\n",
                            tracker.msg_id_js,
                        );
                        let msg_done_ev = format!(
                            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":{m_idx},\"item\":{{\"id\":{},\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":{vis_js},\"annotations\":[]}}]}}}}\n\n",
                            tracker.msg_id_js,
                        );
                        let _ = stream.write_all(done_ev.as_bytes());
                        let _ = stream.write_all(msg_done_ev.as_bytes());
                    }
                    for (idx, tc) in resp.tool_calls.iter().enumerate() {
                        let out_idx = tracker.next_output_idx;
                        tracker.next_output_idx += 1;
                        let fc_id = format!("fc_{resp_id}_{idx}");
                        let added_ev = format!(
                            "event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"output_index\":{out_idx},\"item\":{{\"id\":{},\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":{},\"name\":{},\"arguments\":\"\"}}}}\n\n",
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.id),
                            json_escape_str(&tc.name),
                        );
                        let args_delta_ev = format!(
                            "event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":{},\"output_index\":{out_idx},\"delta\":{}}}\n\n",
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.arguments_json),
                        );
                        let args_done_ev = format!(
                            "event: response.function_call_arguments.done\ndata: {{\"type\":\"response.function_call_arguments.done\",\"item_id\":{},\"output_index\":{out_idx},\"arguments\":{}}}\n\n",
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.arguments_json),
                        );
                        let item_done_ev = format!(
                            "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"output_index\":{out_idx},\"item\":{{\"id\":{},\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":{},\"name\":{},\"arguments\":{}}}}}\n\n",
                            json_escape_str(&fc_id),
                            json_escape_str(&tc.id),
                            json_escape_str(&tc.name),
                            json_escape_str(&tc.arguments_json),
                        );
                        let _ = stream.write_all(added_ev.as_bytes());
                        let _ = stream.write_all(args_delta_ev.as_bytes());
                        let _ = stream.write_all(args_done_ev.as_bytes());
                        let _ = stream.write_all(item_done_ev.as_bytes());
                    }
                    let timings = get_timings.map_or_else(TurnTimingsReport::default, |f| f());
                    let final_resp = format_openai_response_json(
                        &resp_id,
                        &msg_id,
                        created_at,
                        &resp,
                        &timings,
                    );
                    let completed_ev = format!(
                        "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{final_resp}}}\n\n"
                    );
                    let _ = stream.write_all(completed_ev.as_bytes());
                    let _ = stream.flush();
                }
            }
            Err(err) => {
                if !write_failed {
                    if !sse_started {
                        write_cascade_responses_err(stream, err);
                    } else if let CascadeDispatchError::Backend(be) = err {
                        let (code, _) = map_backend_err_status(&be);
                        let safe_msg = sanitize_external_error_message(code, &be.to_string());
                        let err_ev = format!(
                            "event: response.failed\ndata: {{\"type\":\"response.failed\",\"error\":{{\"message\":{}}}}}\n\n",
                            json_escape_str(&safe_msg),
                        );
                        let _ = stream.write_all(err_ev.as_bytes());
                        let _ = stream.flush();
                    }
                }
            }
        }
    } else {
        match router.dispatch(backend, &routed_req, None) {
            Ok(routed_resp) => {
                let mut resp = routed_resp.response;
                normalize_response_tools(&infer_req, &mut resp);
                let timings = get_timings.map_or_else(TurnTimingsReport::default, |f| f());
                let json = format_openai_response_json(
                    &resp_id,
                    &msg_id,
                    created_at,
                    &resp,
                    &timings,
                );
                let _ = write_http_json(stream, 200, "OK", &json);
            }
            Err(err) => write_cascade_responses_err(stream, err),
        }
    }
    Ok(())
}
