// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O wire codecs (`OpenAI`/`OpenRouter`, `Anthropic`, `Gemini` JSON request builders
//! and incremental SSE + `tool_calls` stream decoders) for `daehanctl` external providers
//! (`docs/INVARIANTS.md` Clause 19; `#![forbid(unsafe_code)]`, `0` OS/network imports, `0` external crates).

use std::collections::BTreeMap;

use crate::backend_port::{
    BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse,
    BackendToolCall, BackendToolDef,
};
use crate::json_mini::{json_escape_str, parse_json, JsonValue};

/// Wire protocol dialect spoken by an external HTTPS or loopback companion endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderWireDialect {
    /// OpenAI `/v1/chat/completions` (`OpenAI`, `OpenRouter`, `Ollama`, `llama-server`).
    OpenAiChatCompletions,
    /// Anthropic `/v1/messages` (`content_block_start`/`content_block_delta`/`message_delta`).
    AnthropicMessages,
    /// Google Gemini `generateContent` / `streamGenerateContent?alt=sse`.
    GeminiGenerateContent,
}

/// Incremental event emitted as each SSE line (`event:` / `data:`) is fed into [`ProviderSseDecoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderSseEvent {
    TextDelta(String),
    ToolCall(BackendToolCall),
    Usage {
        prompt_tokens: u32,
        completion_tokens: u32,
    },
    Done {
        finish_reason: BackendFinishReason,
    },
    KeepAlive,
}

/// Encode a validated [`BackendInferRequest`] into an OpenAI `/v1/chat/completions` JSON body.
pub fn encode_openai_chat_request(
    req: &BackendInferRequest,
    stream: bool,
) -> Result<String, BackendError> {
    req.validate()?;
    let mut root = BTreeMap::new();
    root.insert(
        "model".to_owned(),
        JsonValue::String(req.model_id.clone()),
    );
    root.insert("stream".to_owned(), JsonValue::Bool(stream));
    root.insert(
        "max_tokens".to_owned(),
        JsonValue::Int(i64::from(req.max_tokens)),
    );
    root.insert(
        "temperature".to_owned(),
        JsonValue::Float(f64::from(req.temperature)),
    );
    root.insert("top_p".to_owned(), JsonValue::Float(f64::from(req.top_p)));

    let mut msgs = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        let mut obj = BTreeMap::new();
        obj.insert(
            "role".to_owned(),
            JsonValue::String(m.role.as_str().to_owned()),
        );
        obj.insert("content".to_owned(), JsonValue::String(m.content.clone()));
        if let Some(name) = &m.name {
            obj.insert("name".to_owned(), JsonValue::String(name.clone()));
        }
        if let Some(tc_id) = &m.tool_call_id {
            obj.insert("tool_call_id".to_owned(), JsonValue::String(tc_id.clone()));
        }
        msgs.push(JsonValue::Object(obj));
    }
    root.insert("messages".to_owned(), JsonValue::Array(msgs));

    if !req.stop_sequences.is_empty() {
        root.insert(
            "stop".to_owned(),
            JsonValue::Array(
                req.stop_sequences
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
    }
    if let Some(seed) = req.seed {
        if let Ok(seed_i64) = i64::try_from(seed) {
            root.insert("seed".to_owned(), JsonValue::Int(seed_i64));
        }
    }
    if !req.tools.is_empty() {
        root.insert("tools".to_owned(), encode_openai_tools(&req.tools)?);
    }

    Ok(JsonValue::Object(root).to_json_string())
}

fn encode_openai_tools(tools: &[BackendToolDef]) -> Result<JsonValue, BackendError> {
    let mut arr = Vec::with_capacity(tools.len());
    for t in tools {
        let schema = parse_tool_schema_or_empty(&t.parameters_json, &t.name)?;
        let mut fn_obj = BTreeMap::new();
        fn_obj.insert("name".to_owned(), JsonValue::String(t.name.clone()));
        fn_obj.insert(
            "description".to_owned(),
            JsonValue::String(t.description.clone()),
        );
        fn_obj.insert("parameters".to_owned(), schema);

        let mut wrapper = BTreeMap::new();
        wrapper.insert("type".to_owned(), JsonValue::String("function".to_owned()));
        wrapper.insert("function".to_owned(), JsonValue::Object(fn_obj));
        arr.push(JsonValue::Object(wrapper));
    }
    Ok(JsonValue::Array(arr))
}

/// Encode a validated [`BackendInferRequest`] into an Anthropic `/v1/messages` JSON body.
pub fn encode_anthropic_messages_request(
    req: &BackendInferRequest,
    stream: bool,
) -> Result<String, BackendError> {
    req.validate()?;
    let mut root = BTreeMap::new();
    root.insert(
        "model".to_owned(),
        JsonValue::String(req.model_id.clone()),
    );
    root.insert("stream".to_owned(), JsonValue::Bool(stream));
    root.insert(
        "max_tokens".to_owned(),
        JsonValue::Int(i64::from(req.max_tokens)),
    );
    root.insert(
        "temperature".to_owned(),
        JsonValue::Float(f64::from(req.temperature)),
    );
    root.insert("top_p".to_owned(), JsonValue::Float(f64::from(req.top_p)));

    let mut system_parts = Vec::new();
    let mut msgs = Vec::new();
    for m in &req.messages {
        match m.role {
            BackendChatRole::System => {
                if !m.content.is_empty() {
                    system_parts.push(m.content.as_str());
                }
            }
            BackendChatRole::User => {
                let mut obj = BTreeMap::new();
                obj.insert("role".to_owned(), JsonValue::String("user".to_owned()));
                obj.insert("content".to_owned(), JsonValue::String(m.content.clone()));
                msgs.push(JsonValue::Object(obj));
            }
            BackendChatRole::Assistant => {
                let mut obj = BTreeMap::new();
                obj.insert("role".to_owned(), JsonValue::String("assistant".to_owned()));
                obj.insert("content".to_owned(), JsonValue::String(m.content.clone()));
                msgs.push(JsonValue::Object(obj));
            }
            BackendChatRole::Tool => {
                let mut tr = BTreeMap::new();
                tr.insert(
                    "type".to_owned(),
                    JsonValue::String("tool_result".to_owned()),
                );
                tr.insert(
                    "tool_use_id".to_owned(),
                    JsonValue::String(
                        m.tool_call_id
                            .clone()
                            .unwrap_or_else(|| "tool_call_0".to_owned()),
                    ),
                );
                tr.insert("content".to_owned(), JsonValue::String(m.content.clone()));
                let mut obj = BTreeMap::new();
                obj.insert("role".to_owned(), JsonValue::String("user".to_owned()));
                obj.insert(
                    "content".to_owned(),
                    JsonValue::Array(vec![JsonValue::Object(tr)]),
                );
                msgs.push(JsonValue::Object(obj));
            }
        }
    }
    if msgs.is_empty() {
        return Err(BackendError::InvalidRequest(
            "Anthropic request requires at least one non-system message".to_owned(),
        ));
    }
    if !system_parts.is_empty() {
        root.insert(
            "system".to_owned(),
            JsonValue::String(system_parts.join("\n\n")),
        );
    }
    root.insert("messages".to_owned(), JsonValue::Array(msgs));

    if !req.stop_sequences.is_empty() {
        root.insert(
            "stop_sequences".to_owned(),
            JsonValue::Array(
                req.stop_sequences
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
    }
    if !req.tools.is_empty() {
        let mut tool_arr = Vec::with_capacity(req.tools.len());
        for t in &req.tools {
            let schema = parse_tool_schema_or_empty(&t.parameters_json, &t.name)?;
            let mut tobj = BTreeMap::new();
            tobj.insert("name".to_owned(), JsonValue::String(t.name.clone()));
            tobj.insert(
                "description".to_owned(),
                JsonValue::String(t.description.clone()),
            );
            tobj.insert("input_schema".to_owned(), schema);
            tool_arr.push(JsonValue::Object(tobj));
        }
        root.insert("tools".to_owned(), JsonValue::Array(tool_arr));
    }

    Ok(JsonValue::Object(root).to_json_string())
}

/// Encode a validated [`BackendInferRequest`] into a Google Gemini `generateContent` JSON body.
pub fn encode_gemini_generate_content_request(
    req: &BackendInferRequest,
) -> Result<String, BackendError> {
    req.validate()?;
    let mut root = BTreeMap::new();

    let mut system_parts = Vec::new();
    let mut contents = Vec::new();
    for m in &req.messages {
        match m.role {
            BackendChatRole::System => {
                if !m.content.is_empty() {
                    let mut p = BTreeMap::new();
                    p.insert("text".to_owned(), JsonValue::String(m.content.clone()));
                    system_parts.push(JsonValue::Object(p));
                }
            }
            BackendChatRole::User | BackendChatRole::Tool => {
                let mut part = BTreeMap::new();
                part.insert("text".to_owned(), JsonValue::String(m.content.clone()));
                let mut c = BTreeMap::new();
                c.insert("role".to_owned(), JsonValue::String("user".to_owned()));
                c.insert("parts".to_owned(), JsonValue::Array(vec![JsonValue::Object(part)]));
                contents.push(JsonValue::Object(c));
            }
            BackendChatRole::Assistant => {
                let mut part = BTreeMap::new();
                part.insert("text".to_owned(), JsonValue::String(m.content.clone()));
                let mut c = BTreeMap::new();
                c.insert("role".to_owned(), JsonValue::String("model".to_owned()));
                c.insert("parts".to_owned(), JsonValue::Array(vec![JsonValue::Object(part)]));
                contents.push(JsonValue::Object(c));
            }
        }
    }
    if contents.is_empty() {
        return Err(BackendError::InvalidRequest(
            "Gemini request requires at least one user/assistant content turn".to_owned(),
        ));
    }
    if !system_parts.is_empty() {
        let mut sys_obj = BTreeMap::new();
        sys_obj.insert("parts".to_owned(), JsonValue::Array(system_parts));
        root.insert("systemInstruction".to_owned(), JsonValue::Object(sys_obj));
    }
    root.insert("contents".to_owned(), JsonValue::Array(contents));

    let mut gen_cfg = BTreeMap::new();
    gen_cfg.insert(
        "maxOutputTokens".to_owned(),
        JsonValue::Int(i64::from(req.max_tokens)),
    );
    gen_cfg.insert(
        "temperature".to_owned(),
        JsonValue::Float(f64::from(req.temperature)),
    );
    gen_cfg.insert("topP".to_owned(), JsonValue::Float(f64::from(req.top_p)));
    if !req.stop_sequences.is_empty() {
        gen_cfg.insert(
            "stopSequences".to_owned(),
            JsonValue::Array(
                req.stop_sequences
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
    }
    root.insert("generationConfig".to_owned(), JsonValue::Object(gen_cfg));

    if !req.tools.is_empty() {
        let mut fn_decls = Vec::with_capacity(req.tools.len());
        for t in &req.tools {
            let schema = parse_tool_schema_or_empty(&t.parameters_json, &t.name)?;
            let mut decl = BTreeMap::new();
            decl.insert("name".to_owned(), JsonValue::String(t.name.clone()));
            decl.insert(
                "description".to_owned(),
                JsonValue::String(t.description.clone()),
            );
            decl.insert("parameters".to_owned(), schema);
            fn_decls.push(JsonValue::Object(decl));
        }
        let mut tool_obj = BTreeMap::new();
        tool_obj.insert(
            "functionDeclarations".to_owned(),
            JsonValue::Array(fn_decls),
        );
        root.insert(
            "tools".to_owned(),
            JsonValue::Array(vec![JsonValue::Object(tool_obj)]),
        );
    }

    Ok(JsonValue::Object(root).to_json_string())
}

fn parse_tool_schema_or_empty(raw: &str, tool_name: &str) -> Result<JsonValue, BackendError> {
    if raw.trim().is_empty() {
        let mut empty = BTreeMap::new();
        empty.insert("type".to_owned(), JsonValue::String("object".to_owned()));
        return Ok(JsonValue::Object(empty));
    }
    match parse_json(raw) {
        Ok(v @ JsonValue::Object(_)) => Ok(v),
        Ok(_) => Err(BackendError::InvalidRequest(format!(
            "tool '{tool_name}' schema must be JSON object"
        ))),
        Err(e) => Err(BackendError::InvalidRequest(format!(
            "tool '{tool_name}' invalid JSON schema: {e}"
        ))),
    }
}

#[derive(Debug, Default, Clone)]
struct PartialToolCall {
    id: String,
    name: String,
    args_buf: String,
    emitted: bool,
}

/// Stateful incremental SSE stream decoder for `OpenAI`, `Anthropic`, and `Gemini` (`U3-2`).
///
/// Accumulates fragmented `tool_calls` / `input_json_delta` / `functionCall` arguments across
/// chunks without loss and assembles a final [`BackendInferResponse`].
#[derive(Debug, Clone)]
pub struct ProviderSseDecoder {
    dialect: ProviderWireDialect,
    model_id: String,
    content_acc: String,
    partial_tools: BTreeMap<usize, PartialToolCall>,
    completed_tools: Vec<BackendToolCall>,
    finish_reason: BackendFinishReason,
    prompt_tokens: u32,
    completion_tokens: u32,
    finished: bool,
}

impl ProviderSseDecoder {
    #[must_use]
    pub fn new(dialect: ProviderWireDialect, model_id: impl Into<String>) -> Self {
        Self {
            dialect,
            model_id: model_id.into(),
            content_acc: String::new(),
            partial_tools: BTreeMap::new(),
            completed_tools: Vec::new(),
            finish_reason: BackendFinishReason::Stop,
            prompt_tokens: 0,
            completion_tokens: 0,
            finished: false,
        }
    }

    /// Feed one line from an unbuffered HTTP/1.1 SSE stream (`ChildStdout` or loopback socket).
    pub fn feed_line(&mut self, raw_line: &str) -> Result<Vec<ProviderSseEvent>, BackendError> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') || trimmed.starts_with("event:") {
            return Ok(vec![ProviderSseEvent::KeepAlive]);
        }
        let Some(data_raw) = trimmed.strip_prefix("data:") else {
            return Ok(vec![ProviderSseEvent::KeepAlive]);
        };
        let payload = data_raw.trim();
        if payload.is_empty() {
            return Ok(vec![ProviderSseEvent::KeepAlive]);
        }
        if payload == "[DONE]" {
            let mut events = self.flush_all_pending_tools();
            if !self.finished {
                self.finished = true;
                if !self.completed_tools.is_empty() {
                    self.finish_reason = BackendFinishReason::ToolCalls;
                }
                events.push(ProviderSseEvent::Done {
                    finish_reason: self.finish_reason,
                });
            }
            return Ok(events);
        }

        let val = parse_json(payload).map_err(|e| {
            BackendError::InferenceFailed(format!(
                "invalid SSE JSON payload ({}): {e}",
                json_escape_str(&payload[..payload.len().min(96)])
            ))
        })?;

        if let Some(err_obj) = val.get("error") {
            let msg = err_obj
                .get("message")
                .and_then(JsonValue::as_str)
                .unwrap_or("upstream provider SSE error");
            return Err(BackendError::InferenceFailed(msg.to_owned()));
        }

        match self.dialect {
            ProviderWireDialect::OpenAiChatCompletions => self.decode_openai_chunk(&val),
            ProviderWireDialect::AnthropicMessages => self.decode_anthropic_chunk(&val),
            ProviderWireDialect::GeminiGenerateContent => self.decode_gemini_chunk(&val),
        }
    }

    fn flush_all_pending_tools(&mut self) -> Vec<ProviderSseEvent> {
        let mut events = Vec::new();
        let indices: Vec<usize> = self.partial_tools.keys().copied().collect();
        for idx in indices {
            if let Some(ev) = self.finalize_tool_slot(idx) {
                events.push(ev);
            }
        }
        events
    }

    fn finalize_tool_slot(&mut self, idx: usize) -> Option<ProviderSseEvent> {
        let entry = self.partial_tools.get_mut(&idx)?;
        if entry.emitted || entry.name.is_empty() {
            return None;
        }
        entry.emitted = true;
        let id = if entry.id.is_empty() {
            format!("call_{idx}")
        } else {
            entry.id.clone()
        };
        let args = if entry.args_buf.trim().is_empty() {
            "{}".to_owned()
        } else {
            entry.args_buf.clone()
        };
        let tc = BackendToolCall {
            id,
            name: entry.name.clone(),
            arguments_json: args,
        };
        self.completed_tools.push(tc.clone());
        Some(ProviderSseEvent::ToolCall(tc))
    }

    fn decode_openai_chunk(
        &mut self,
        val: &JsonValue,
    ) -> Result<Vec<ProviderSseEvent>, BackendError> {
        let mut events = Vec::new();
        if let Some(model) = val.get("model").and_then(JsonValue::as_str) {
            if !model.is_empty() {
                self.model_id = model.to_owned();
            }
        }
        if let Some(usage) = val.get("usage") {
            if let Some(pt) = usage.get("prompt_tokens").and_then(JsonValue::as_u64) {
                self.prompt_tokens = pt as u32;
            }
            if let Some(ct) = usage.get("completion_tokens").and_then(JsonValue::as_u64) {
                self.completion_tokens = ct as u32;
            }
            events.push(ProviderSseEvent::Usage {
                prompt_tokens: self.prompt_tokens,
                completion_tokens: self.completion_tokens,
            });
        }

        if let Some(choices) = val.get("choices").and_then(JsonValue::as_array) {
            if let Some(choice0) = choices.first() {
                if let Some(delta) = choice0.get("delta") {
                    if let Some(txt) = delta.get("content").and_then(JsonValue::as_str) {
                        if !txt.is_empty() {
                            self.content_acc.push_str(txt);
                            events.push(ProviderSseEvent::TextDelta(txt.to_owned()));
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(JsonValue::as_array) {
                        for (pos, tc) in tcs.iter().enumerate() {
                            let idx = tc
                                .get("index")
                                .and_then(JsonValue::as_u64)
                                .map(|n| n as usize)
                                .unwrap_or(pos);
                            let slot = self.partial_tools.entry(idx).or_default();
                            if let Some(id) = tc.get("id").and_then(JsonValue::as_str) {
                                if !id.is_empty() {
                                    slot.id = id.to_owned();
                                }
                            }
                            if let Some(fn_obj) = tc.get("function") {
                                if let Some(name) = fn_obj.get("name").and_then(JsonValue::as_str) {
                                    if !name.is_empty() {
                                        slot.name.push_str(name);
                                    }
                                }
                                if let Some(args) =
                                    fn_obj.get("arguments").and_then(JsonValue::as_str)
                                {
                                    slot.args_buf.push_str(args);
                                }
                            }
                        }
                    }
                }
                if let Some(fr) = choice0.get("finish_reason").and_then(JsonValue::as_str) {
                    self.finish_reason = map_finish_reason_str(fr);
                    events.extend(self.flush_all_pending_tools());
                    if !self.completed_tools.is_empty() {
                        self.finish_reason = BackendFinishReason::ToolCalls;
                    }
                }
            }
        }
        Ok(events)
    }

    fn decode_anthropic_chunk(
        &mut self,
        val: &JsonValue,
    ) -> Result<Vec<ProviderSseEvent>, BackendError> {
        let mut events = Vec::new();
        let ev_type = val.get("type").and_then(JsonValue::as_str).unwrap_or("");
        match ev_type {
            "message_start" => {
                if let Some(msg) = val.get("message") {
                    if let Some(m) = msg.get("model").and_then(JsonValue::as_str) {
                        self.model_id = m.to_owned();
                    }
                    if let Some(u) = msg.get("usage") {
                        if let Some(it) = u.get("input_tokens").and_then(JsonValue::as_u64) {
                            self.prompt_tokens = it as u32;
                        }
                    }
                }
            }
            "content_block_start" => {
                let idx = val
                    .get("index")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as usize;
                if let Some(cb) = val.get("content_block") {
                    if cb.get("type").and_then(JsonValue::as_str) == Some("tool_use") {
                        let slot = self.partial_tools.entry(idx).or_default();
                        if let Some(id) = cb.get("id").and_then(JsonValue::as_str) {
                            slot.id = id.to_owned();
                        }
                        if let Some(name) = cb.get("name").and_then(JsonValue::as_str) {
                            slot.name = name.to_owned();
                        }
                    }
                }
            }
            "content_block_delta" => {
                let idx = val
                    .get("index")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as usize;
                if let Some(delta) = val.get("delta") {
                    match delta.get("type").and_then(JsonValue::as_str) {
                        Some("text_delta") => {
                            if let Some(txt) = delta.get("text").and_then(JsonValue::as_str) {
                                if !txt.is_empty() {
                                    self.content_acc.push_str(txt);
                                    events.push(ProviderSseEvent::TextDelta(txt.to_owned()));
                                }
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(part) =
                                delta.get("partial_json").and_then(JsonValue::as_str)
                            {
                                let slot = self.partial_tools.entry(idx).or_default();
                                slot.args_buf.push_str(part);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "content_block_stop" => {
                let idx = val
                    .get("index")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as usize;
                if let Some(ev) = self.finalize_tool_slot(idx) {
                    events.push(ev);
                }
            }
            "message_delta" => {
                if let Some(delta) = val.get("delta") {
                    if let Some(sr) = delta.get("stop_reason").and_then(JsonValue::as_str) {
                        self.finish_reason = map_finish_reason_str(sr);
                    }
                }
                if let Some(u) = val.get("usage") {
                    if let Some(ot) = u.get("output_tokens").and_then(JsonValue::as_u64) {
                        self.completion_tokens = ot as u32;
                        events.push(ProviderSseEvent::Usage {
                            prompt_tokens: self.prompt_tokens,
                            completion_tokens: self.completion_tokens,
                        });
                    }
                }
            }
            "message_stop" => {
                events.extend(self.flush_all_pending_tools());
                if !self.completed_tools.is_empty() {
                    self.finish_reason = BackendFinishReason::ToolCalls;
                }
                if !self.finished {
                    self.finished = true;
                    events.push(ProviderSseEvent::Done {
                        finish_reason: self.finish_reason,
                    });
                }
            }
            "error" => {
                return Err(BackendError::InferenceFailed(
                    "Anthropic SSE stream error event".to_owned(),
                ));
            }
            _ => {}
        }
        Ok(events)
    }

    fn decode_gemini_chunk(
        &mut self,
        val: &JsonValue,
    ) -> Result<Vec<ProviderSseEvent>, BackendError> {
        let mut events = Vec::new();
        if let Some(um) = val.get("usageMetadata") {
            if let Some(pt) = um.get("promptTokenCount").and_then(JsonValue::as_u64) {
                self.prompt_tokens = pt as u32;
            }
            if let Some(ct) = um.get("candidatesTokenCount").and_then(JsonValue::as_u64) {
                self.completion_tokens = ct as u32;
            }
            events.push(ProviderSseEvent::Usage {
                prompt_tokens: self.prompt_tokens,
                completion_tokens: self.completion_tokens,
            });
        }
        if let Some(cands) = val.get("candidates").and_then(JsonValue::as_array) {
            if let Some(c0) = cands.first() {
                if let Some(parts) = c0
                    .get("content")
                    .and_then(|c| c.get("parts"))
                    .and_then(JsonValue::as_array)
                {
                    for part in parts {
                        if let Some(txt) = part.get("text").and_then(JsonValue::as_str) {
                            if !txt.is_empty() {
                                self.content_acc.push_str(txt);
                                events.push(ProviderSseEvent::TextDelta(txt.to_owned()));
                            }
                        }
                        if let Some(fc) = part.get("functionCall") {
                            let name = fc
                                .get("name")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("")
                                .to_owned();
                            if !name.is_empty() {
                                let args_json = fc
                                    .get("args")
                                    .map(JsonValue::to_json_string)
                                    .unwrap_or_else(|| "{}".to_owned());
                                let tc = BackendToolCall {
                                    id: format!("gemini_call_{}", self.completed_tools.len()),
                                    name,
                                    arguments_json: args_json,
                                };
                                self.completed_tools.push(tc.clone());
                                events.push(ProviderSseEvent::ToolCall(tc));
                            }
                        }
                    }
                }
                if let Some(fr) = c0.get("finishReason").and_then(JsonValue::as_str) {
                    self.finish_reason = map_finish_reason_str(fr);
                    if !self.completed_tools.is_empty() {
                        self.finish_reason = BackendFinishReason::ToolCalls;
                    }
                    events.push(ProviderSseEvent::Done {
                        finish_reason: self.finish_reason,
                    });
                }
            }
        }
        Ok(events)
    }

    /// Finalize accumulated SSE stream into a complete [`BackendInferResponse`].
    #[must_use]
    pub fn into_response(mut self, elapsed_ms: f64) -> BackendInferResponse {
        let _ = self.flush_all_pending_tools();
        if !self.completed_tools.is_empty() {
            self.finish_reason = BackendFinishReason::ToolCalls;
        }
        let secs = (elapsed_ms / 1000.0).max(1e-6);
        let tps = f64::from(self.completion_tokens) / secs;
        BackendInferResponse {
            model_id: self.model_id,
            content: self.content_acc,
            tool_calls: self.completed_tools,
            finish_reason: self.finish_reason,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            elapsed_ms,
            tokens_per_sec: tps,
            first_token_logprobs: Vec::new(),
        }
    }
}

fn map_finish_reason_str(raw: &str) -> BackendFinishReason {
    match raw.trim().to_ascii_lowercase().as_str() {
        "length" | "max_tokens" | "max_output_tokens" => BackendFinishReason::Length,
        "tool_calls" | "tool_use" | "function_call" => BackendFinishReason::ToolCalls,
        "cancelled" | "canceled" => BackendFinishReason::Cancelled,
        _ => BackendFinishReason::Stop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend_port::BackendChatMessage;

    fn sample_req() -> BackendInferRequest {
        BackendInferRequest {
            model_id: "test-model".to_owned(),
            messages: vec![
                BackendChatMessage::new(BackendChatRole::System, "Be concise."),
                BackendChatMessage::new(BackendChatRole::User, "Read config."),
            ],
            max_tokens: 128,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: vec!["STOP".to_owned()],
            tools: vec![BackendToolDef {
                name: "fs_inspect".to_owned(),
                description: "Inspect file".to_owned(),
                parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"}}}"#
                    .to_owned(),
            }],
            tool_choice: crate::backend_port::ToolChoicePolicy::Auto,
            seed: Some(7),
            enable_thinking: false,
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar: None,
        }
    }

    #[test]
    fn test_openai_anthropic_gemini_request_encoders_and_sse_tool_calls() {
        let req = sample_req();
        let oai_json = encode_openai_chat_request(&req, true).expect("openai req");
        assert!(parse_json(&oai_json).is_ok());
        assert!(oai_json.contains("\"stream\":true"));

        let anth_json = encode_anthropic_messages_request(&req, true).expect("anthropic req");
        assert!(parse_json(&anth_json).is_ok());
        assert!(anth_json.contains("\"input_schema\""));

        let gem_json = encode_gemini_generate_content_request(&req).expect("gemini req");
        assert!(parse_json(&gem_json).is_ok());
        assert!(gem_json.contains("\"functionDeclarations\""));

        // 1. OpenAI fragmented tool_calls SSE
        let mut oai_dec =
            ProviderSseDecoder::new(ProviderWireDialect::OpenAiChatCompletions, "gpt-4o");
        oai_dec
            .feed_line(r#"data: {"choices":[{"delta":{"content":"Checking "}}]}"#)
            .unwrap();
        oai_dec
            .feed_line(r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"fs_inspect","arguments":"{\"path\":"}}]}}]}"#)
            .unwrap();
        oai_dec
            .feed_line(r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Cargo.toml\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":12,"completion_tokens":8}}"#)
            .unwrap();
        oai_dec.feed_line("data: [DONE]").unwrap();
        let oai_resp = oai_dec.into_response(50.0);
        assert_eq!(oai_resp.content, "Checking ");
        assert_eq!(oai_resp.finish_reason, BackendFinishReason::ToolCalls);
        assert_eq!(oai_resp.tool_calls.len(), 1);
        assert_eq!(oai_resp.tool_calls[0].name, "fs_inspect");
        assert_eq!(
            oai_resp.tool_calls[0].arguments_json,
            r#"{"path":"Cargo.toml"}"#
        );

        // 2. Anthropic SSE tool_use + text_delta
        let mut anth_dec =
            ProviderSseDecoder::new(ProviderWireDialect::AnthropicMessages, "claude");
        anth_dec
            .feed_line(r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"fs_inspect"}}"#)
            .unwrap();
        anth_dec
            .feed_line(r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"README.md\"}"}}"#)
            .unwrap();
        anth_dec
            .feed_line(r#"data: {"type":"content_block_stop","index":0}"#)
            .unwrap();
        anth_dec
            .feed_line(r#"data: {"type":"message_stop"}"#)
            .unwrap();
        let anth_resp = anth_dec.into_response(40.0);
        assert_eq!(anth_resp.finish_reason, BackendFinishReason::ToolCalls);
        assert_eq!(anth_resp.tool_calls[0].id, "toolu_1");
        assert_eq!(
            anth_resp.tool_calls[0].arguments_json,
            r#"{"path":"README.md"}"#
        );

        // 3. Gemini SSE functionCall
        let mut gem_dec =
            ProviderSseDecoder::new(ProviderWireDialect::GeminiGenerateContent, "gemini-2.5-pro");
        gem_dec
            .feed_line(r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"fs_inspect","args":{"path":"docs/INVARIANTS.md"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}"#)
            .unwrap();
        let gem_resp = gem_dec.into_response(25.0);
        assert_eq!(gem_resp.finish_reason, BackendFinishReason::ToolCalls);
        assert_eq!(gem_resp.tool_calls[0].name, "fs_inspect");
        assert!(gem_resp.tool_calls[0].arguments_json.contains("INVARIANTS.md"));
    }
}
