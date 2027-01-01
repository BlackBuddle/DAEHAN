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
    json_escape_str, parse_json, parse_qwen_xml_tool_call, parse_structured_tool_calls_with_policy,
    tool_call_codec::{
        find_close_tag_outside_values, has_closing_backticks_outside_values, ProseMarkdownTracker,
    },
    BackendToolCall, BackendToolDef, JsonValue, RgbImage, ThinkingStreamSplitter, ToolChoicePolicy,
    TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN, TOOL_CALL_OPEN_XML,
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

impl ActiveToolTag {
    const XML_CLOSE: &'static [&'static [u8]] = &[TOOL_CALL_CLOSE.as_bytes()];
    const PIPE_CLOSE: &'static [&'static [u8]] = &[TOOL_CALL_CLOSE_ALT.as_bytes()];
    const BARE_CLOSE: &'static [&'static [u8]] = &[
        FUNCTION_CLOSE_XML.as_bytes(),
        TOOL_CALL_CLOSE.as_bytes(),
        TOOL_CALL_CLOSE_ALT.as_bytes(),
    ];

    const fn close_tags_bytes(self) -> &'static [&'static [u8]] {
        match self {
            Self::ToolCallXml => Self::XML_CLOSE,
            Self::ToolCallPipe => Self::PIPE_CLOSE,
            Self::BareFunctionXml => Self::BARE_CLOSE,
        }
    }
}

/// Incremental O(N) byte-level closing-tag scanner that resumes from `cursor` on each appended
/// chunk (avoiding O(N^2) rescans on large tool arguments) and never slices `&str` at arbitrary
/// byte offsets (avoiding UTF-8 char-boundary panics on multi-byte payloads).
#[derive(Debug, Clone, Copy, Default)]
struct CloseTagScanner {
    cursor: usize,
    json_mode: Option<bool>,
    in_json_str: bool,
    escaped: bool,
    in_param: bool,
}

impl CloseTagScanner {
    fn scan(&mut self, buf: &[u8], close_tags: &[&[u8]]) -> Option<(usize, usize)> {
        if self.json_mode.is_none() {
            while self.cursor < buf.len() && buf[self.cursor].is_ascii_whitespace() {
                self.cursor += 1;
            }
            if self.cursor >= buf.len() {
                return None;
            }
            self.json_mode = Some(buf[self.cursor] == b'{');
        }
        let is_json = self.json_mode.unwrap_or(false);
        let param_open = PARAM_OPEN_XML.as_bytes();
        let param_close = PARAM_CLOSE_XML.as_bytes();

        while self.cursor < buf.len() {
            if is_json {
                if self.in_json_str {
                    if self.escaped {
                        self.escaped = false;
                    } else if buf[self.cursor] == b'\\' {
                        self.escaped = true;
                    } else if buf[self.cursor] == b'"' {
                        self.in_json_str = false;
                    }
                    self.cursor += 1;
                    continue;
                }
                if buf[self.cursor] == b'"' {
                    self.in_json_str = true;
                    self.cursor += 1;
                    continue;
                }
                let tail = &buf[self.cursor..];
                for &tag in close_tags {
                    if tail.starts_with(tag) {
                        return Some((self.cursor, tag.len()));
                    }
                    if tail.len() < tag.len() && tag.starts_with(tail) {
                        return None;
                    }
                }
                self.cursor += 1;
            } else {
                let tail = &buf[self.cursor..];
                if self.in_param {
                    if tail.starts_with(param_close) {
                        self.in_param = false;
                        self.cursor += param_close.len();
                        continue;
                    }
                    if tail.len() < param_close.len() && param_close.starts_with(tail) {
                        return None;
                    }
                    self.cursor += 1;
                    continue;
                }
                if tail.starts_with(param_open) {
                    self.in_param = true;
                    self.cursor += param_open.len();
                    continue;
                }
                if tail.len() < param_open.len() && param_open.starts_with(tail) {
                    return None;
                }
                for &tag in close_tags {
                    if tail.starts_with(tag) {
                        return Some((self.cursor, tag.len()));
                    }
                    if tail.len() < tag.len() && tag.starts_with(tail) {
                        return None;
                    }
                }
                self.cursor += 1;
            }
        }
        None
    }
}

/// Returns `true` if `s` contains only whitespace and/or stray unmatched closing tags
/// (`</tool_call>`, `</|tool_call|>`), so bare `<function=...></function>\n</tool_call>`
/// still parses as a trailing bare tool call.
#[inline]
fn is_ignorable_bare_xml_gap(s: &str) -> bool {
    let mut rest = s.trim();
    while !rest.is_empty() {
        if let Some(after) = rest
            .strip_prefix(TOOL_CALL_CLOSE)
            .or_else(|| rest.strip_prefix(TOOL_CALL_CLOSE_ALT))
        {
            rest = after.trim();
        } else {
            return false;
        }
    }
    true
}

/// Returns `true` if `s` is whitespace + zero or more stray close tags + a non-empty proper
/// prefix of `</tool_call>` or `</|tool_call|>` (so streaming waits for the next byte).
#[inline]
fn is_partial_ignorable_bare_xml_gap(s: &str) -> bool {
    let mut rest = s.trim();
    while !rest.is_empty() {
        if let Some(after) = rest
            .strip_prefix(TOOL_CALL_CLOSE)
            .or_else(|| rest.strip_prefix(TOOL_CALL_CLOSE_ALT))
        {
            rest = after.trim();
        } else {
            return TOOL_CALL_CLOSE.starts_with(rest) || TOOL_CALL_CLOSE_ALT.starts_with(rest);
        }
    }
    false
}

/// Extract structured `<tool_call>...</tool_call>` / `<|tool_call|>...</|tool_call|>` blocks
/// via the unified safe `daehan-core` parser (recognizing closing tags strictly outside
/// `<parameter>` values and JSON strings, ignoring markdown code contexts, and never fabricating
/// `daehan_exec` or promoting quoted XML when `declared_tools` is empty).
#[must_use]
pub fn parse_structured_tool_calls_safe(
    assistant_text: &str,
    declared_tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
) -> (String, Vec<BackendToolCall>) {
    parse_structured_tool_calls_with_policy(assistant_text, declared_tools, tool_choice)
}

/// Extract bare `<function=NAME>...</function>` tool calls when `<tool_call>` wrappers were omitted:
/// - Never runs when `declared_tools` is empty or `tool_choice` is `None`.
/// - Only promotes blocks outside markdown code contexts (fences, backticks, blockquotes,
///   4-space code blocks) and forming a contiguous trailing sequence at the end of `assistant_text`
///   (treating stray unmatched `</tool_call>` / `</|tool_call|>` as ignorable trailing whitespace).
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
    let mut md_tracker = ProseMarkdownTracker::new();
    let mut candidates: Vec<(usize, usize, BackendToolCall)> = Vec::new();
    let mut cursor = 0usize;

    while cursor < assistant_text.len() {
        let rest = &assistant_text[cursor..];
        let Some(rel_open) = rest.find(FUNCTION_OPEN_XML) else {
            break;
        };
        let abs_open = cursor + rel_open;
        md_tracker.feed_prose(&assistant_text[cursor..abs_open]);
        if md_tracker.is_in_line_code_or_quote() {
            md_tracker.feed_prose(&assistant_text[abs_open..abs_open + FUNCTION_OPEN_XML.len()]);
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
        if md_tracker.is_quoted_tool_open(&assistant_text[block_end..]) {
            md_tracker.feed_prose(&assistant_text[abs_open..abs_open + FUNCTION_OPEN_XML.len()]);
            cursor = abs_open + FUNCTION_OPEN_XML.len();
            continue;
        }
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
                md_tracker.note_tool_call_consumed();
            } else {
                md_tracker.feed_prose(block);
            }
            cursor = block_end;
        } else {
            md_tracker.feed_prose(&assistant_text[abs_open..abs_open + FUNCTION_OPEN_XML.len()]);
            cursor = abs_open + FUNCTION_OPEN_XML.len();
        }
    }

    if candidates.is_empty() {
        return (assistant_text.to_owned(), Vec::new());
    }
    // Only promote bare `<function=...>` blocks that sit at the trailing end of the response
    // (only whitespace or stray `</tool_call>` after the last block and between consecutive blocks).
    let last_end = candidates[candidates.len() - 1].1;
    if !is_ignorable_bare_xml_gap(&assistant_text[last_end..]) {
        return (assistant_text.to_owned(), Vec::new());
    }
    let mut promote_from = candidates.len() - 1;
    while promote_from > 0 {
        let prev_end = candidates[promote_from - 1].1;
        let cur_start = candidates[promote_from].0;
        if is_ignorable_bare_xml_gap(&assistant_text[prev_end..cur_start]) {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolHoldbackMode {
    Disabled,
    /// Hold back only `<tool_call>` / `<|tool_call|>` JSON blocks (when `tools` is empty and
    /// `tool_choice != None`, preserving `v35_sse` while streaming bare `<function=>` intact).
    StructuredJsonOnly,
    /// Hold back `<tool_call>`, `<|tool_call|>`, and bare `<function=>`.
    All,
}

/// Incremental SSE splitter combining [`ThinkingStreamSplitter`] with optional `<tool_call>` /
/// `<|tool_call|>` / bare `<function=` holdback.
///
/// - Uses an O(N) incremental byte-level scanner (`CloseTagScanner`) with zero UTF-8 panics.
/// - Flushes invalid or non-trailing closed blocks IN-PLACE immediately instead of deferring
///   to EOF so inline prose (`A <function=foo>x</function> B`) preserves exact original order.
#[derive(Debug, Clone)]
pub struct SseReasoningAndToolSplitter {
    thinking: ThinkingStreamSplitter,
    holdback_mode: ToolHoldbackMode,
    allowed_tool_names: Option<Vec<String>>,
    tool_pending: String,
    inside_tool_tag: Option<(ActiveToolTag, usize, CloseTagScanner)>,
    pending_backtick_block: Option<(usize, ActiveToolTag, String)>,
    pending_bare_closed: String,
    suppressed_blocks: Vec<String>,
    accumulated_reasoning: String,
    md_tracker: ProseMarkdownTracker,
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
            holdback_mode: if enable_tool_holdback {
                ToolHoldbackMode::All
            } else {
                ToolHoldbackMode::Disabled
            },
            allowed_tool_names: None,
            tool_pending: String::new(),
            inside_tool_tag: None,
            pending_backtick_block: None,
            pending_bare_closed: String::new(),
            suppressed_blocks: Vec::new(),
            accumulated_reasoning: String::new(),
            md_tracker: ProseMarkdownTracker::new(),
        }
    }

    /// Construct a splitter calibrated to the request's declared `tools` and `tool_choice`:
    /// - `ToolChoicePolicy::None` -> holdback disabled
    /// - Empty `declared_tools` -> holds back only valid JSON `<tool_call>` blocks
    /// - Non-empty `declared_tools` -> holds back `<tool_call>` and bare `<function=>`, validating
    ///   declared tool names immediately on block close to flush prose in-place.
    #[must_use]
    pub fn with_tool_policy(
        declared_tools: &[BackendToolDef],
        tool_choice: &ToolChoicePolicy,
    ) -> Self {
        if matches!(tool_choice, ToolChoicePolicy::None) {
            return Self::with_tool_holdback(false);
        }
        if declared_tools.is_empty() {
            return Self {
                holdback_mode: ToolHoldbackMode::StructuredJsonOnly,
                ..Self::with_tool_holdback(false)
            };
        }
        let names: Vec<String> = match tool_choice {
            ToolChoicePolicy::Named(req) => declared_tools
                .iter()
                .map(|t| t.name.trim().to_owned())
                .filter(|n| n == req.trim())
                .collect(),
            _ => declared_tools
                .iter()
                .map(|t| t.name.trim().to_owned())
                .collect(),
        };
        Self {
            holdback_mode: ToolHoldbackMode::All,
            allowed_tool_names: Some(names),
            ..Self::with_tool_holdback(true)
        }
    }

    fn emit_visible(&mut self, s: &str, out_content: &mut String) {
        if s.is_empty() {
            return;
        }
        self.md_tracker.feed_prose(s);
        out_content.push_str(s);
    }

    fn is_allowed_tool_name(&self, name: &str) -> bool {
        match &self.allowed_tool_names {
            Some(list) => list.iter().any(|n| n == name),
            None => true,
        }
    }

    fn is_valid_closed_block(&self, tag: ActiveToolTag, raw_block: &str) -> bool {
        if self.md_tracker.is_in_line_code_or_quote() {
            return false;
        }
        match tag {
            ActiveToolTag::ToolCallXml | ActiveToolTag::ToolCallPipe => {
                let defs: Vec<BackendToolDef> = self
                    .allowed_tool_names
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|n| BackendToolDef {
                        name: n.clone(),
                        description: String::new(),
                        parameters_json: "{}".to_owned(),
                    })
                    .collect();
                let (_, calls) = match self.holdback_mode {
                    ToolHoldbackMode::StructuredJsonOnly => {
                        parse_structured_tool_calls_with_policy(
                            raw_block,
                            &[],
                            &ToolChoicePolicy::Auto,
                        )
                    }
                    ToolHoldbackMode::All if self.allowed_tool_names.is_some() => {
                        parse_structured_tool_calls_with_policy(
                            raw_block,
                            &defs,
                            &ToolChoicePolicy::Auto,
                        )
                    }
                    ToolHoldbackMode::All => {
                        // Legacy `with_tool_holdback(true)` without explicit tool list:
                        // accept valid JSON or valid Qwen XML inside `<tool_call>`.
                        let inner = raw_block
                            .strip_prefix(TOOL_CALL_OPEN_XML)
                            .and_then(|s| s.strip_suffix(TOOL_CALL_CLOSE))
                            .or_else(|| {
                                raw_block
                                    .strip_prefix(TOOL_CALL_OPEN)
                                    .and_then(|s| s.strip_suffix(TOOL_CALL_CLOSE_ALT))
                            })
                            .unwrap_or("")
                            .trim();
                        let ok = parse_qwen_xml_tool_call(inner, "c").is_some()
                            || parse_structured_tool_calls_with_policy(
                                raw_block,
                                &[],
                                &ToolChoicePolicy::Auto,
                            )
                            .1
                            .first()
                            .is_some();
                        return ok;
                    }
                    ToolHoldbackMode::Disabled => return false,
                };
                !calls.is_empty()
            }
            ActiveToolTag::BareFunctionXml => {
                if self.holdback_mode != ToolHoldbackMode::All {
                    return false;
                }
                let Some(call) = parse_qwen_xml_tool_call(raw_block, "c") else {
                    return false;
                };
                self.is_allowed_tool_name(&call.name)
            }
        }
    }

    #[inline]
    fn longest_open_prefix(&self, s: &str) -> usize {
        let tags: &[&str] = match self.holdback_mode {
            ToolHoldbackMode::Disabled => return 0,
            ToolHoldbackMode::StructuredJsonOnly => &[TOOL_CALL_OPEN_XML, TOOL_CALL_OPEN],
            ToolHoldbackMode::All => &[TOOL_CALL_OPEN_XML, TOOL_CALL_OPEN, FUNCTION_OPEN_XML],
        };
        let bytes = s.as_bytes();
        let mut best = 0usize;
        for &tag in tags {
            let tb = tag.as_bytes();
            let max_p = bytes.len().min(tb.len().saturating_sub(1));
            for len in (1..=max_p).rev() {
                if len <= best {
                    break;
                }
                if tb.starts_with(&bytes[bytes.len() - len..]) {
                    best = len;
                    break;
                }
            }
        }
        best
    }

    fn flush_pending_bare_in_place(&mut self, out_content: &mut String) {
        if !self.pending_bare_closed.is_empty() {
            let raw = std::mem::take(&mut self.pending_bare_closed);
            self.emit_visible(&raw, out_content);
        }
    }

    fn handle_gap_before_emit(&mut self, segment: &str, out_content: &mut String) {
        if segment.is_empty() {
            return;
        }
        if self.pending_bare_closed.is_empty() {
            self.emit_visible(segment, out_content);
            return;
        }
        if is_ignorable_bare_xml_gap(segment) {
            self.pending_bare_closed.push_str(segment);
        } else {
            self.flush_pending_bare_in_place(out_content);
            self.emit_visible(segment, out_content);
        }
    }

    fn commit_suppressed_block(&mut self, active_tag: ActiveToolTag, raw_block: String) {
        self.md_tracker.note_tool_call_consumed();
        if active_tag == ActiveToolTag::BareFunctionXml {
            self.pending_bare_closed.push_str(&raw_block);
        } else {
            if !self.pending_bare_closed.is_empty() {
                let bare = std::mem::take(&mut self.pending_bare_closed);
                self.suppressed_blocks.push(bare);
            }
            self.suppressed_blocks.push(raw_block);
        }
    }

    fn scan_pending_backtick_tail(tail: &str, open_ticks: usize, at_eof: bool) -> Option<bool> {
        // Returns Some(true) if a matching closing backtick run appears in this paragraph before
        // any next tool open tag, Some(false) if paragraph ends / another tool tag starts without
        // closing, or None if we need more streamed bytes to decide.
        let bytes = tail.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'\n' {
                let mut j = i + 1;
                while j < bytes.len()
                    && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r')
                {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\n' {
                    return Some(false);
                }
            }
            if bytes[i..].starts_with(TOOL_CALL_OPEN_XML.as_bytes())
                || bytes[i..].starts_with(TOOL_CALL_OPEN.as_bytes())
                || bytes[i..].starts_with(FUNCTION_OPEN_XML.as_bytes())
            {
                return Some(false);
            }
            if bytes[i] == b'`' {
                let mut run = 0usize;
                while i + run < bytes.len() && bytes[i + run] == b'`' {
                    run += 1;
                }
                if i + run == bytes.len() && !at_eof && run <= open_ticks {
                    return None;
                }
                if run == open_ticks {
                    return Some(true);
                }
                i += run;
                continue;
            }
            i += 1;
        }
        if at_eof {
            Some(false)
        } else {
            None
        }
    }

    fn filter_tool_calls(&mut self, text: &str, out_content: &mut String) {
        if text.is_empty() {
            return;
        }
        if self.holdback_mode == ToolHoldbackMode::Disabled {
            self.emit_visible(text, out_content);
            return;
        }
        self.tool_pending.push_str(text);
        loop {
            if let Some((open_ticks, active_tag, raw_block)) = self.pending_backtick_block.take() {
                match Self::scan_pending_backtick_tail(&self.tool_pending, open_ticks, false) {
                    None => {
                        self.pending_backtick_block = Some((open_ticks, active_tag, raw_block));
                        break;
                    }
                    Some(true) => {
                        // Closing backticks matched in same paragraph: inline-quoted -> flush IN-PLACE.
                        self.flush_pending_bare_in_place(out_content);
                        self.emit_visible(&raw_block, out_content);
                    }
                    Some(false) => {
                        // Unmatched lone backtick in prose: real tool call -> suppress.
                        self.commit_suppressed_block(active_tag, raw_block);
                    }
                }
                continue;
            }

            if let Some((active_tag, open_len, mut scanner)) = self.inside_tool_tag {
                let search_bytes = &self.tool_pending.as_bytes()[open_len..];
                if let Some(open_ticks) = self.md_tracker.effective_inline_backticks() {
                    // Exclude any trailing backticks at the end of the current chunk so we don't
                    // split a multi-backtick run across 1-byte chunks.
                    let trailing_ticks = search_bytes
                        .iter()
                        .rev()
                        .take_while(|&&b| b == b'`')
                        .count();
                    let stable_end = self.tool_pending.len() - trailing_ticks;
                    if stable_end > open_len
                        && has_closing_backticks_outside_values(
                            &self.tool_pending[open_len..stable_end],
                            open_ticks,
                        )
                    {
                        let open_txt = self.tool_pending[..open_len].to_owned();
                        self.tool_pending.drain(..open_len);
                        self.inside_tool_tag = None;
                        self.flush_pending_bare_in_place(out_content);
                        self.emit_visible(&open_txt, out_content);
                        continue;
                    }
                }
                if let Some((rel_pos, close_len)) =
                    scanner.scan(search_bytes, active_tag.close_tags_bytes())
                {
                    let end = open_len + rel_pos + close_len;
                    let raw_block = self.tool_pending[..end].to_owned();
                    self.tool_pending.drain(..end);
                    self.inside_tool_tag = None;
                    if self.is_valid_closed_block(active_tag, &raw_block) {
                        if let Some(open_ticks) = self.md_tracker.effective_inline_backticks() {
                            self.pending_backtick_block = Some((open_ticks, active_tag, raw_block));
                        } else {
                            self.commit_suppressed_block(active_tag, raw_block);
                        }
                    } else {
                        // Invalid / fenced / undeclared block: flush IN-PLACE immediately.
                        self.flush_pending_bare_in_place(out_content);
                        self.emit_visible(&raw_block, out_content);
                    }
                    continue;
                }
                self.inside_tool_tag = Some((active_tag, open_len, scanner));
                break;
            }

            let mut earliest: Option<(usize, usize, ActiveToolTag)> = None;
            let mut consider = |pos_opt: Option<usize>, open_len: usize, tag: ActiveToolTag| {
                if let Some(pos) = pos_opt {
                    if earliest.is_none_or(|(bp, _, _)| pos < bp) {
                        earliest = Some((pos, open_len, tag));
                    }
                }
            };
            consider(
                self.tool_pending.find(TOOL_CALL_OPEN_XML),
                TOOL_CALL_OPEN_XML.len(),
                ActiveToolTag::ToolCallXml,
            );
            consider(
                self.tool_pending.find(TOOL_CALL_OPEN),
                TOOL_CALL_OPEN.len(),
                ActiveToolTag::ToolCallPipe,
            );
            if self.holdback_mode == ToolHoldbackMode::All {
                consider(
                    self.tool_pending.find(FUNCTION_OPEN_XML),
                    FUNCTION_OPEN_XML.len(),
                    ActiveToolTag::BareFunctionXml,
                );
            }

            if let Some((pos, open_len, tag)) = earliest {
                let prefix = self.tool_pending[..pos].to_owned();
                self.tool_pending.drain(..pos);
                self.handle_gap_before_emit(&prefix, out_content);
                if self.md_tracker.is_in_line_code_or_quote() {
                    let open_txt = self.tool_pending[..open_len].to_owned();
                    self.tool_pending.drain(..open_len);
                    self.emit_visible(&open_txt, out_content);
                    continue;
                }
                self.inside_tool_tag = Some((tag, open_len, CloseTagScanner::default()));
                continue;
            }

            // If we have a closed bare `<function=...>` waiting to see whether prose or EOF follows,
            // pause if `tool_pending` could still complete a stray `</tool_call>` close tag.
            if !self.pending_bare_closed.is_empty()
                && is_partial_ignorable_bare_xml_gap(&self.tool_pending)
            {
                break;
            }

            let emit_len = self.tool_pending.len() - self.longest_open_prefix(&self.tool_pending);
            if emit_len > 0 {
                let seg = self.tool_pending[..emit_len].to_owned();
                self.tool_pending.drain(..emit_len);
                self.handle_gap_before_emit(&seg, out_content);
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
        if let Some((open_ticks, active_tag, raw_block)) = self.pending_backtick_block.take() {
            if Self::scan_pending_backtick_tail(&self.tool_pending, open_ticks, true) == Some(true)
            {
                self.flush_pending_bare_in_place(&mut content);
                self.emit_visible(&raw_block, &mut content);
            } else {
                self.commit_suppressed_block(active_tag, raw_block);
            }
        }
        if !self.tool_pending.is_empty() {
            let pending = std::mem::take(&mut self.tool_pending);
            let was_open = self.inside_tool_tag.take().is_some();
            if !was_open
                && !self.pending_bare_closed.is_empty()
                && is_ignorable_bare_xml_gap(&pending)
            {
                self.pending_bare_closed.push_str(&pending);
            } else {
                self.flush_pending_bare_in_place(&mut content);
                self.emit_visible(&pending, &mut content);
            }
        }
        if !self.pending_bare_closed.is_empty() {
            let bare = std::mem::take(&mut self.pending_bare_closed);
            self.suppressed_blocks.push(bare);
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
