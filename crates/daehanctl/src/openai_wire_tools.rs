// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! OpenAI/Anthropic/Responses tool-call wire helpers (`v3.6`, `#![forbid(unsafe_code)]`, `0` external crates):
//! - `parse_tool_choice_policy` (`"none"`, `"auto"`, `"required"`, named function/tool object)
//! - Multi-turn `assistant.tool_calls` restoration into `<tool_call>` blocks when `content` is `null`/empty
//! - Multimodal message content parser delegating `image_url`/`input_image` to `apps::vlm::wire_images`
//! - `SseReasoningAndToolSplitter` separating `<think>...</think>` and holding back `<tool_call>` blocks

use std::path::Path;

use daehan_contract::OpenAiErrorCode;
use daehan_core::{
    json_escape_str, parse_json, parse_qwen_xml_tool_call, BackendToolCall, BackendToolDef,
    JsonValue, RgbImage, ThinkingStreamSplitter, ToolChoicePolicy, TOOL_CALL_CLOSE,
    TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN, TOOL_CALL_OPEN_XML,
};

const FUNCTION_OPEN_XML: &str = "<function=";
const FUNCTION_CLOSE_XML: &str = "</function>";
const PARAM_OPEN_XML: &str = "<parameter=";
const PARAM_CLOSE_XML: &str = "</parameter>";

use crate::apps::vlm::wire_images::{
    decode_wire_image_url, WireImageError, MAX_IMAGES_PER_REQUEST, VISION_PLACEHOLDER,
};

/// Structured OpenAI wire error pairing canonical [`OpenAiErrorCode`] with HTTP status & message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiWireError {
    pub code: OpenAiErrorCode,
    pub http_status: u16,
    pub message: String,
}

impl OpenAiWireError {
    #[must_use]
    pub fn new(code: OpenAiErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            http_status: code.http_status(),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn with_status(code: OpenAiErrorCode, http_status: u16, message: impl Into<String>) -> Self {
        Self {
            code,
            http_status,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        format_wire_error_json(self.code, &self.message)
    }
}

impl From<WireImageError> for OpenAiWireError {
    fn from(err: WireImageError) -> Self {
        Self {
            code: err.code,
            http_status: err.http_status,
            message: err.message,
        }
    }
}

/// Canonical OpenAI error `type` string paired with [`OpenAiErrorCode`].
#[must_use]
pub const fn error_type_for_code(code: OpenAiErrorCode) -> &'static str {
    match code {
        OpenAiErrorCode::ContextLengthExceeded
        | OpenAiErrorCode::InvalidRequest
        | OpenAiErrorCode::UnsupportedModality => "invalid_request_error",
        OpenAiErrorCode::ModelNotFound => "not_found_error",
        OpenAiErrorCode::CapacityExhausted | OpenAiErrorCode::DaemonUnavailable => "server_error",
    }
}

/// Format canonical OpenAI error JSON `{"error":{"message":...,"type":...,"code":"<code_str>"}}`.
#[must_use]
pub fn format_wire_error_json(code: OpenAiErrorCode, message: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"code\":{}}}}}",
        json_escape_str(message),
        json_escape_str(error_type_for_code(code)),
        json_escape_str(code.as_str()),
    )
}

/// Parse OpenAI / Anthropic / Responses `tool_choice` into [`ToolChoicePolicy`].
pub fn parse_tool_choice_policy(val: Option<&JsonValue>) -> Result<ToolChoicePolicy, OpenAiWireError> {
    let Some(v) = val else {
        return Ok(ToolChoicePolicy::Auto);
    };
    match v {
        JsonValue::Null => Ok(ToolChoicePolicy::Auto),
        JsonValue::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(ToolChoicePolicy::Auto),
            "none" => Ok(ToolChoicePolicy::None),
            "required" | "any" => Ok(ToolChoicePolicy::Required),
            other => Err(OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                format!("unsupported tool_choice string '{other}' (expected none|auto|required)"),
            )),
        },
        JsonValue::Object(map) => {
            let kind = map
                .get("type")
                .and_then(JsonValue::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default();
            match kind.as_str() {
                "auto" => Ok(ToolChoicePolicy::Auto),
                "none" => Ok(ToolChoicePolicy::None),
                "required" | "any" => Ok(ToolChoicePolicy::Required),
                "function" | "tool" | "" => {
                    let name = map
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(JsonValue::as_str)
                        .or_else(|| map.get("name").and_then(JsonValue::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            OpenAiWireError::new(
                                OpenAiErrorCode::InvalidRequest,
                                "tool_choice object requires non-empty function/tool 'name'",
                            )
                        })?;
                    Ok(ToolChoicePolicy::Named(name.to_owned()))
                }
                other => Err(OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    format!("unsupported tool_choice object type '{other}'"),
                )),
            }
        }
        _ => Err(OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            "tool_choice must be a string, object, or null",
        )),
    }
}

/// Restore multi-turn OpenAI `assistant` message `tool_calls` array into canonical
/// `<tool_call>{"id":...,"name":...,"arguments":...}</tool_call>` blocks inside `content`
/// (including when `content` is `null` or empty).
pub fn restore_assistant_tool_calls_content(
    mut content: String,
    tool_calls_val: Option<&JsonValue>,
) -> Result<String, OpenAiWireError> {
    let Some(tc_val) = tool_calls_val else {
        return Ok(content);
    };
    if matches!(tc_val, JsonValue::Null) {
        return Ok(content);
    }
    let arr = tc_val.as_array().ok_or_else(|| {
        OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            "assistant 'tool_calls' field must be an array",
        )
    })?;
    if arr.is_empty() {
        return Ok(content);
    }

    let mut blocks = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "each assistant tool_calls entry must be a JSON object",
            )
        })?;
        let id = obj
            .get("id")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("call_{}", idx + 1), str::to_owned);
        let func = obj
            .get("function")
            .and_then(JsonValue::as_object)
            .unwrap_or(obj);
        let name = func
            .get("name")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    "assistant tool_calls entry missing non-empty function 'name'",
                )
            })?;
        let args_json = match func.get("arguments") {
            Some(JsonValue::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    "{}".to_owned()
                } else if parse_json(trimmed).is_ok() {
                    trimmed.to_owned()
                } else {
                    json_escape_str(trimmed)
                }
            }
            Some(val) => val.to_json_string(),
            None => "{}".to_owned(),
        };
        blocks.push(format!(
            "<tool_call>{{\"id\":{},\"name\":{},\"arguments\":{args_json}}}</tool_call>",
            json_escape_str(&id),
            json_escape_str(name),
        ));
    }

    if !content.is_empty() && !content.ends_with('\n') {
        content.push('\n');
    }
    content.push_str(&blocks.join("\n"));
    Ok(content)
}

/// Parse an OpenAI chat message `content` field (string, `null`, or multimodal array of parts),
/// enforcing the request-wide [`MAX_IMAGES_PER_REQUEST`] cap before decoding each image.
pub(crate) fn parse_chat_message_content_bounded(
    val: &JsonValue,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
    total_images: &mut usize,
) -> Result<(String, Vec<RgbImage>), OpenAiWireError> {
    match val {
        JsonValue::String(s) => Ok((s.clone(), Vec::new())),
        JsonValue::Null => Ok((String::new(), Vec::new())),
        JsonValue::Array(parts) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    if !s.is_empty() {
                        texts.push(s.to_owned());
                    }
                    continue;
                }
                let Some(kind) = part.get("type").and_then(JsonValue::as_str) else {
                    return Err(OpenAiWireError::new(
                        OpenAiErrorCode::UnsupportedModality,
                        "content part missing required 'type' field",
                    ));
                };
                match kind {
                    "text" | "input_text" | "output_text" => {
                        if let Some(txt) = part.get("text").and_then(JsonValue::as_str) {
                            if !txt.is_empty() {
                                texts.push(txt.to_owned());
                            }
                        }
                    }
                    "image_url" | "input_image" => {
                        if *total_images >= MAX_IMAGES_PER_REQUEST {
                            return Err(OpenAiWireError::new(
                                OpenAiErrorCode::InvalidRequest,
                                format!(
                                    "request exceeds maximum allowed images per request ({MAX_IMAGES_PER_REQUEST})"
                                ),
                            ));
                        }
                        let url = part
                            .get("image_url")
                            .and_then(|v| {
                                v.as_str().or_else(|| v.get("url").and_then(JsonValue::as_str))
                            })
                            .or_else(|| part.get("url").and_then(JsonValue::as_str))
                            .ok_or_else(|| {
                                OpenAiWireError::new(
                                    OpenAiErrorCode::InvalidRequest,
                                    "image_url content part missing string 'url'",
                                )
                            })?;
                        let rgb = decode_wire_image_url(url, supports_vision, sensory_ring_path)?;
                        *total_images += 1;
                        images.push(rgb);
                        texts.push(VISION_PLACEHOLDER.to_owned());
                    }
                    other => {
                        return Err(OpenAiWireError::new(
                            OpenAiErrorCode::UnsupportedModality,
                            format!("unsupported content modality part type '{other}'"),
                        ));
                    }
                }
            }
            Ok((texts.join("\n"), images))
        }
        _ => Err(OpenAiWireError::new(
            OpenAiErrorCode::UnsupportedModality,
            "message content must be a string, null, or array of text/image parts",
        )),
    }
}

/// Parse an OpenAI chat message `content` field (string, `null`, or multimodal array of parts).
pub fn parse_chat_message_content(
    val: &JsonValue,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<(String, Vec<RgbImage>), OpenAiWireError> {
    let mut total_images = 0usize;
    parse_chat_message_content_bounded(val, supports_vision, sensory_ring_path, &mut total_images)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveToolTag {
    ToolCallXml,
    ToolCallPipe,
    BareFunctionXml,
}

/// Find the earliest closing tag in `close_tags` appearing strictly OUTSIDE `<parameter=...>`
/// XML values and OUTSIDE JSON string literals (preventing parameter payloads containing
/// `</tool_call>` or `</function>` from truncating the tool call or leaking tail text).
fn find_close_tag_outside_values(haystack: &str, close_tags: &[&str]) -> Option<(usize, usize)> {
    let bytes = haystack.as_bytes();
    let is_json_mode = haystack.trim_start().starts_with('{');
    let mut i = 0usize;
    let mut in_json_str = false;
    let mut escaped = false;
    let mut in_param = false;

    while i < bytes.len() {
        if is_json_mode {
            if in_json_str {
                if escaped {
                    escaped = false;
                } else if bytes[i] == b'\\' {
                    escaped = true;
                } else if bytes[i] == b'"' {
                    in_json_str = false;
                }
                i += 1;
                continue;
            }
            if bytes[i] == b'"' {
                in_json_str = true;
                i += 1;
                continue;
            }
            let tail = &haystack[i..];
            for tag in close_tags {
                if tail.starts_with(tag) {
                    return Some((i, tag.len()));
                }
            }
            i += 1;
        } else {
            let tail = &haystack[i..];
            if in_param {
                if tail.starts_with(PARAM_CLOSE_XML) {
                    in_param = false;
                    i += PARAM_CLOSE_XML.len();
                    continue;
                }
                i += 1;
                continue;
            }
            if tail.starts_with(PARAM_OPEN_XML) {
                in_param = true;
                i += PARAM_OPEN_XML.len();
                continue;
            }
            for tag in close_tags {
                if tail.starts_with(tag) {
                    return Some((i, tag.len()));
                }
            }
            i += 1;
        }
    }
    None
}

impl ActiveToolTag {
    fn find_close(self, haystack: &str) -> Option<(usize, usize)> {
        match self {
            Self::ToolCallXml => find_close_tag_outside_values(haystack, &[TOOL_CALL_CLOSE]),
            Self::ToolCallPipe => find_close_tag_outside_values(haystack, &[TOOL_CALL_CLOSE_ALT]),
            Self::BareFunctionXml => find_close_tag_outside_values(
                haystack,
                &[FUNCTION_CLOSE_XML, TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ALT],
            ),
        }
    }
}

/// Compute byte ranges `[start, end)` covered by fenced markdown code blocks (` ``` ` / `~~~`).
fn markdown_code_fence_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut active_fence: Option<(u8, usize, usize)> = None; // (char, fence_len, start_byte)
    let mut offset = 0usize;

    for raw_line in text.split_inclusive('\n') {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim_start();
        let first_b = trimmed.as_bytes().first().copied();
        if let Some(ch @ (b'`' | b'~')) = first_b {
            let run_len = trimmed.bytes().take_while(|&b| b == ch).count();
            if run_len >= 3 {
                if let Some((f_ch, f_len, start)) = active_fence {
                    if f_ch == ch && run_len >= f_len && trimmed[run_len..].trim().is_empty() {
                        ranges.push((start, offset + raw_line.len()));
                        active_fence = None;
                    }
                } else {
                    active_fence = Some((ch, run_len, offset));
                }
            }
        }
        offset += raw_line.len();
    }
    if let Some((_, _, start)) = active_fence {
        ranges.push((start, text.len()));
    }
    ranges
}

#[inline]
fn is_inside_ranges(pos: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(s, e)| pos >= s && pos < e)
}

fn parse_json_tool_call_inner(inner: &str, default_id: &str) -> Option<BackendToolCall> {
    let JsonValue::Object(map) = parse_json(inner).ok()? else {
        return None;
    };
    let target_obj = map
        .get("function")
        .and_then(JsonValue::as_object)
        .unwrap_or(&map);
    let name = target_obj.get("name").and_then(JsonValue::as_str)?.trim();
    if name.is_empty() {
        return None;
    }
    let id = map
        .get("id")
        .and_then(JsonValue::as_str)
        .or_else(|| target_obj.get("id").and_then(JsonValue::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_id)
        .to_owned();
    let arguments_json = match target_obj.get("arguments") {
        Some(JsonValue::String(s)) => {
            if s.trim().is_empty() {
                "{}".to_owned()
            } else {
                s.clone()
            }
        }
        Some(val) => val.to_json_string(),
        None => "{}".to_owned(),
    };
    Some(BackendToolCall {
        id,
        name: name.to_owned(),
        arguments_json,
    })
}

/// Extract structured `<tool_call>...</tool_call>` / `<|tool_call|>...</|tool_call|>` blocks
/// recognizing closing tags strictly outside `<parameter>` values and JSON string literals,
/// and never fabricating `daehan_exec` for malformed/quoted payloads.
#[must_use]
pub fn parse_structured_tool_calls_safe(
    assistant_text: &str,
    declared_tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
) -> (String, Vec<BackendToolCall>) {
    if declared_tools.is_empty() || matches!(tool_choice, ToolChoicePolicy::None) {
        return (assistant_text.to_owned(), Vec::new());
    }
    let fence_ranges = markdown_code_fence_ranges(assistant_text);
    let mut visible = String::with_capacity(assistant_text.len());
    let mut calls = Vec::new();
    let mut cursor = 0usize;

    while cursor < assistant_text.len() {
        let rest = &assistant_text[cursor..];
        let a = rest.find(TOOL_CALL_OPEN).map(|i| (i, TOOL_CALL_OPEN.len(), false));
        let b = rest
            .find(TOOL_CALL_OPEN_XML)
            .map(|i| (i, TOOL_CALL_OPEN_XML.len(), true));
        let next_open = match (a, b) {
            (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        };
        let Some((rel_open, open_len, is_xml_tag)) = next_open else {
            visible.push_str(rest);
            break;
        };
        let abs_open = cursor + rel_open;
        visible.push_str(&assistant_text[cursor..abs_open]);
        if is_inside_ranges(abs_open, &fence_ranges) {
            visible.push_str(&assistant_text[abs_open..abs_open + open_len]);
            cursor = abs_open + open_len;
            continue;
        }
        let after_open = &assistant_text[abs_open + open_len..];
        let close_tags: &[&str] = if is_xml_tag {
            &[TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ALT]
        } else {
            &[TOOL_CALL_CLOSE_ALT, TOOL_CALL_CLOSE]
        };
        let Some((rel_close, close_len)) = find_close_tag_outside_values(after_open, close_tags)
        else {
            visible.push_str(&assistant_text[abs_open..]);
            break;
        };
        let inner = after_open[..rel_close].trim();
        let default_id = format!("call_{}", calls.len() + 1);
        let parsed = parse_json_tool_call_inner(inner, &default_id)
            .or_else(|| parse_qwen_xml_tool_call(inner, &default_id));
        if let Some(call) = parsed {
            let in_declared = declared_tools.iter().any(|t| t.name.trim() == call.name);
            let allowed = in_declared
                && match tool_choice {
                    ToolChoicePolicy::Named(required) => call.name == required.trim(),
                    ToolChoicePolicy::Auto | ToolChoicePolicy::Required => true,
                    ToolChoicePolicy::None => false,
                };
            if allowed {
                calls.push(call);
            }
            cursor = abs_open + open_len + rel_close + close_len;
        } else {
            // Preserve unparseable block verbatim as visible content rather than swallowing or fabricating.
            let end = abs_open + open_len + rel_close + close_len;
            visible.push_str(&assistant_text[abs_open..end]);
            cursor = end;
        }
    }

    (visible.trim().to_owned(), calls)
}

/// Extract bare `<function=NAME>...</function>` tool calls when `<tool_call>` wrappers were omitted:
/// - Never runs when `declared_tools` is empty or `tool_choice` is `None`.
/// - Only promotes blocks outside markdown code fences (` ``` ` / `~~~`) and forming a contiguous
///   trailing sequence at the end of `assistant_text`.
/// - Rejects undeclared tool names and respects [`ToolChoicePolicy`].
#[must_use]
pub fn parse_bare_xml_tool_calls_with_declared_tools(
    assistant_text: &str,
    declared_tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
) -> (String, Vec<BackendToolCall>) {
    if declared_tools.is_empty() || matches!(tool_choice, ToolChoicePolicy::None) {
        return (assistant_text.to_owned(), Vec::new());
    }
    let fence_ranges = markdown_code_fence_ranges(assistant_text);
    let mut candidates: Vec<(usize, usize, BackendToolCall)> = Vec::new();
    let mut cursor = 0usize;

    while cursor < assistant_text.len() {
        let rest = &assistant_text[cursor..];
        let Some(rel_open) = rest.find(FUNCTION_OPEN_XML) else {
            break;
        };
        let abs_open = cursor + rel_open;
        if is_inside_ranges(abs_open, &fence_ranges) {
            cursor = abs_open + FUNCTION_OPEN_XML.len();
            continue;
        }
        let after_open = &assistant_text[abs_open..];
        let Some((rel_close, close_len)) =
            find_close_tag_outside_values(after_open, &[FUNCTION_CLOSE_XML])
        else {
            break;
        };
        let block_end = abs_open + rel_close + close_len;
        let block = &assistant_text[abs_open..block_end];
        let default_id = format!("call_{}", candidates.len() + 1);
        if let Some(call) = parse_qwen_xml_tool_call(block, &default_id) {
            let in_declared = declared_tools.iter().any(|t| t.name.trim() == call.name);
            let allowed = in_declared
                && match tool_choice {
                    ToolChoicePolicy::Named(required) => call.name == required.trim(),
                    ToolChoicePolicy::Auto | ToolChoicePolicy::Required => true,
                    ToolChoicePolicy::None => false,
                };
            if allowed {
                candidates.push((abs_open, block_end, call));
            }
            cursor = block_end;
        } else {
            cursor = abs_open + FUNCTION_OPEN_XML.len();
        }
    }

    if candidates.is_empty() {
        return (assistant_text.to_owned(), Vec::new());
    }
    // Only promote bare `<function=...>` blocks that sit at the trailing end of the response
    // (only whitespace after the last block and between consecutive promoted blocks).
    let last_end = candidates[candidates.len() - 1].1;
    if !assistant_text[last_end..].trim().is_empty() {
        return (assistant_text.to_owned(), Vec::new());
    }
    let mut promote_from = candidates.len() - 1;
    while promote_from > 0 {
        let prev_end = candidates[promote_from - 1].1;
        let cur_start = candidates[promote_from].0;
        if assistant_text[prev_end..cur_start].trim().is_empty() {
            promote_from -= 1;
        } else {
            break;
        }
    }

    let first_promoted_start = candidates[promote_from].0;
    let visible = assistant_text[..first_promoted_start].trim().to_owned();
    let calls: Vec<BackendToolCall> = candidates
        .into_iter()
        .skip(promote_from)
        .enumerate()
        .map(|(idx, (_, _, mut c))| {
            c.id = format!("call_{}", idx + 1);
            c
        })
        .collect();
    (visible, calls)
}

/// Incremental SSE splitter combining [`ThinkingStreamSplitter`] with optional `<tool_call>` /
/// `<|tool_call|>` / bare `<function=` holdback.
///
/// When holdback is disabled (`tools` empty or `tool_choice == "none"`), all non-thinking text
/// streams immediately without buffering. When holdback is enabled, raw held-back text is
/// preserved so unclosed tags (`max_tokens` truncation or prose mentioning `<function=`) flush
/// intact on EOF instead of disappearing.
#[derive(Debug, Clone)]
pub struct SseReasoningAndToolSplitter {
    thinking: ThinkingStreamSplitter,
    enable_tool_holdback: bool,
    tool_pending: String,
    inside_tool_tag: Option<(ActiveToolTag, usize)>,
    suppressed_blocks: Vec<String>,
    accumulated_reasoning: String,
}

impl Default for SseReasoningAndToolSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl SseReasoningAndToolSplitter {
    #[must_use]
    pub const fn new() -> Self {
        Self::with_tool_holdback(true)
    }

    #[must_use]
    pub const fn with_tool_holdback(enable_tool_holdback: bool) -> Self {
        Self {
            thinking: ThinkingStreamSplitter::new(),
            enable_tool_holdback,
            tool_pending: String::new(),
            inside_tool_tag: None,
            suppressed_blocks: Vec::new(),
            accumulated_reasoning: String::new(),
        }
    }

    #[inline]
    fn longest_open_prefix(s: &str) -> usize {
        let mut best = 0usize;
        for tag in [TOOL_CALL_OPEN_XML, TOOL_CALL_OPEN, FUNCTION_OPEN_XML] {
            let max_p = s.len().min(tag.len().saturating_sub(1));
            for len in (1..=max_p).rev() {
                if len <= best {
                    break;
                }
                if s.is_char_boundary(s.len() - len) && tag.starts_with(&s[s.len() - len..]) {
                    best = len;
                    break;
                }
            }
        }
        best
    }

    fn filter_tool_calls(&mut self, text: &str, out_content: &mut String) {
        if text.is_empty() {
            return;
        }
        if !self.enable_tool_holdback {
            out_content.push_str(text);
            return;
        }
        self.tool_pending.push_str(text);
        loop {
            if let Some((active_tag, open_len)) = self.inside_tool_tag {
                let search_slice = &self.tool_pending[open_len..];
                if let Some((rel_pos, close_len)) = active_tag.find_close(search_slice) {
                    let end = open_len + rel_pos + close_len;
                    let raw_block = self.tool_pending[..end].to_owned();
                    self.tool_pending.drain(..end);
                    self.inside_tool_tag = None;
                    self.suppressed_blocks.push(raw_block);
                    continue;
                }
                // Keep raw held-back bytes intact so finish() can flush them if EOF hits unclosed.
                break;
            }
            let candidates = [
                (
                    self.tool_pending.find(TOOL_CALL_OPEN_XML),
                    TOOL_CALL_OPEN_XML.len(),
                    ActiveToolTag::ToolCallXml,
                ),
                (
                    self.tool_pending.find(TOOL_CALL_OPEN),
                    TOOL_CALL_OPEN.len(),
                    ActiveToolTag::ToolCallPipe,
                ),
                (
                    self.tool_pending.find(FUNCTION_OPEN_XML),
                    FUNCTION_OPEN_XML.len(),
                    ActiveToolTag::BareFunctionXml,
                ),
            ];
            let mut earliest: Option<(usize, usize, ActiveToolTag)> = None;
            for (pos_opt, open_len, tag) in candidates {
                if let Some(pos) = pos_opt {
                    if earliest.is_none_or(|(bp, _, _)| pos < bp) {
                        earliest = Some((pos, open_len, tag));
                    }
                }
            }
            if let Some((pos, open_len, tag)) = earliest {
                out_content.push_str(&self.tool_pending[..pos]);
                self.tool_pending.drain(..pos);
                self.inside_tool_tag = Some((tag, open_len));
                continue;
            }
            let emit_len = self.tool_pending.len() - Self::longest_open_prefix(&self.tool_pending);
            if emit_len > 0 {
                out_content.push_str(&self.tool_pending[..emit_len]);
                self.tool_pending.drain(..emit_len);
            }
            break;
        }
    }

    /// Push one streamed text delta and return `(reasoning_delta, visible_content_delta)`.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        let split = self.thinking.push_chunk(delta);
        if !split.reasoning.is_empty() {
            self.accumulated_reasoning.push_str(&split.reasoning);
        }
        let mut content = String::new();
        self.filter_tool_calls(&split.content, &mut content);
        (split.reasoning, content)
    }

    /// Flush buffered partial or unclosed tags at stream EOF (`(reasoning_tail, visible_content_tail)`).
    pub fn finish(&mut self) -> (String, String) {
        let tail = self.thinking.finish();
        if !tail.reasoning.is_empty() {
            self.accumulated_reasoning.push_str(&tail.reasoning);
        }
        let mut content = String::new();
        self.filter_tool_calls(&tail.content, &mut content);
        if !self.tool_pending.is_empty() {
            content.push_str(&self.tool_pending);
            self.tool_pending.clear();
            self.inside_tool_tag = None;
        }
        (tail.reasoning, content)
    }

    /// Drain raw closed blocks that were held back during streaming so callers can flush them as
    /// normal content on EOF when no valid tool call was parsed (e.g., quoted XML in code fence).
    pub fn take_suppressed_blocks(&mut self) -> String {
        self.suppressed_blocks.drain(..).collect()
    }

    #[must_use]
    pub fn accumulated_reasoning(&self) -> &str {
        &self.accumulated_reasoning
    }
}
