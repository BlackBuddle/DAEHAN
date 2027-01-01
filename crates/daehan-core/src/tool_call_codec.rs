// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-turn Qwen3.6 ChatML formatter and structured tool-call codec (`v3.6`, `0` unsafe,
//! `0` OS I/O, `0` external crates):
//! - JSON `<tool_call>` / `<|tool_call|>` decoding with existing `"id"` preservation
//! - Qwen3.6 XML `<tool_call><function=NAME><parameter=KEY>VAL</parameter>...</function></tool_call>`
//! - `ToolChoicePolicy` enforcement blocking fabricated `"daehan_exec"` when tools are declared
//! - Balanced multi-turn ChatML formatting preserving `<|im_end|>\n<|im_start|>` and `<tool_response>`

use std::collections::BTreeMap;

use crate::backend_port::{
    BackendChatMessage, BackendChatRole, BackendToolCall, BackendToolDef, ToolChoicePolicy,
};
use crate::json_mini::{json_escape_str, parse_json, JsonValue};

/// Canonical ChatML turn start marker.
pub const CHATML_IM_START: &str = "<|im_start|>";
/// Canonical ChatML turn end marker.
pub const CHATML_IM_END: &str = "<|im_end|>";
/// Canonical legacy/pipe tool-call opening tag.
pub const TOOL_CALL_OPEN: &str = "<|tool_call|>";
/// Canonical Qwen3.6 XML tool-call opening tag.
pub const TOOL_CALL_OPEN_XML: &str = "<tool_call>";
/// Canonical tool-call closing tag.
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// Alternative pipe-delimited tool-call closing tag.
pub const TOOL_CALL_CLOSE_ALT: &str = "</|tool_call|>";
/// Canonical Qwen3.6 tool response opening tag prefix.
pub const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
/// Canonical Qwen3.6 tool response closing tag.
pub const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";

const PARAM_OPEN_XML: &str = "<parameter=";
const PARAM_CLOSE_XML: &str = "</parameter>";

/// Find the earliest closing tag in `close_tags` appearing strictly OUTSIDE `<parameter=...>`
/// XML values and OUTSIDE JSON string literals, using byte-slice comparisons so multi-byte
/// UTF-8 payloads (e.g. Hangul, emoji) never panic on char boundaries.
#[must_use]
pub fn find_close_tag_outside_values(haystack: &str, close_tags: &[&str]) -> Option<(usize, usize)> {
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
            let tail = &bytes[i..];
            for tag in close_tags {
                let tb = tag.as_bytes();
                if tail.starts_with(tb) {
                    return Some((i, tb.len()));
                }
            }
            i += 1;
        } else {
            let tail = &bytes[i..];
            if in_param {
                if tail.starts_with(PARAM_CLOSE_XML.as_bytes()) {
                    in_param = false;
                    i += PARAM_CLOSE_XML.len();
                    continue;
                }
                i += 1;
                continue;
            }
            if tail.starts_with(PARAM_OPEN_XML.as_bytes()) {
                in_param = true;
                i += PARAM_OPEN_XML.len();
                continue;
            }
            for tag in close_tags {
                let tb = tag.as_bytes();
                if tail.starts_with(tb) {
                    return Some((i, tb.len()));
                }
            }
            i += 1;
        }
    }
    None
}

/// Incremental O(N) tracker of markdown code/quote state over *prose outside tool-call blocks*.
/// Never fed bytes from inside parsed tool-call arguments, so backticks or unclosed code fences
/// inside tool arguments cannot bleed across to swallow subsequent tool calls.
#[derive(Debug, Clone)]
pub struct ProseMarkdownTracker {
    active_fence: Option<(u8, usize)>,
    prev_line_blank: bool,
    in_indented_code: bool,
    inline_backticks: Option<usize>,
    pending_ticks: usize,
    line_buf: Vec<u8>,
}

impl Default for ProseMarkdownTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ProseMarkdownTracker {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active_fence: None,
            prev_line_blank: true,
            in_indented_code: false,
            inline_backticks: None,
            pending_ticks: 0,
            line_buf: Vec::new(),
        }
    }

    #[inline]
    fn flush_pending_ticks(&mut self) {
        let k = self.pending_ticks;
        if k == 0 {
            return;
        }
        self.pending_ticks = 0;
        if self.active_fence.is_some() || self.is_current_line_code_or_quote() {
            return;
        }
        match self.inline_backticks {
            Some(open) if open == k => self.inline_backticks = None,
            None => self.inline_backticks = Some(k),
            Some(_) => {}
        }
    }

    fn is_current_line_code_or_quote(&self) -> bool {
        let line = self.line_buf.as_slice();
        let leading_spaces = line.iter().take_while(|&&b| b == b' ').count();
        let after_lead = &line[leading_spaces..];
        if leading_spaces <= 3 && after_lead.first() == Some(&b'>') {
            return true;
        }
        if (leading_spaces >= 4 || line.first() == Some(&b'\t'))
            && (self.prev_line_blank || self.in_indented_code)
        {
            return true;
        }
        false
    }

    /// Feed prose bytes that sit *outside* any parsed tool-call block.
    pub fn feed_prose(&mut self, prose: &str) {
        for &b in prose.as_bytes() {
            if b == b'`' {
                self.pending_ticks += 1;
                if self.line_buf.len() < 128 {
                    self.line_buf.push(b);
                }
                continue;
            }
            if self.pending_ticks > 0 {
                // Only treat a backtick run as inline code if it isn't a line-leading fence.
                let prefix_len = self.line_buf.len().saturating_sub(self.pending_ticks);
                let is_fence_prefix = self.pending_ticks >= 3
                    && self.line_buf[..prefix_len]
                        .iter()
                        .all(|&x| x == b' ' || x == b'>');
                if !is_fence_prefix {
                    self.flush_pending_ticks();
                } else {
                    self.pending_ticks = 0;
                }
            }
            if b == b'\n' {
                let line = self
                    .line_buf
                    .strip_suffix(b"\r")
                    .unwrap_or(self.line_buf.as_slice());
                let leading_spaces = line.iter().take_while(|&&x| x == b' ').count();
                let after_lead = &line[leading_spaces..];
                let is_blank = line.iter().all(|&x| x == b' ' || x == b'\t');
                let is_blockquote = leading_spaces <= 3 && after_lead.first() == Some(&b'>');

                let mut fence_probe = after_lead;
                if is_blockquote {
                    while let Some(rest) = fence_probe.strip_prefix(b">") {
                        let sp = rest.iter().take_while(|&&x| x == b' ').count();
                        fence_probe = &rest[sp..];
                    }
                }
                let mut toggled_fence = false;
                if let Some(&ch @ (b'`' | b'~')) = fence_probe.first() {
                    let run_len = fence_probe.iter().take_while(|&&x| x == ch).count();
                    if run_len >= 3 {
                        if let Some((f_ch, f_len)) = self.active_fence {
                            let trailing_blank = fence_probe[run_len..]
                                .iter()
                                .all(|&x| x == b' ' || x == b'\t');
                            if f_ch == ch && run_len >= f_len && trailing_blank {
                                self.active_fence = None;
                                toggled_fence = true;
                            }
                        } else if ch != b'`' || !fence_probe[run_len..].contains(&b'`') {
                            // CommonMark: backtick fence info strings cannot contain backticks
                            // (so ` ``` inline ``` ` on one line is an inline code span, not a fence).
                            self.active_fence = Some((ch, run_len));
                            self.inline_backticks = None;
                            toggled_fence = true;
                        }
                    }
                }

                if is_blank {
                    self.inline_backticks = None;
                    self.in_indented_code = false;
                } else if !toggled_fence && self.active_fence.is_none() {
                    self.in_indented_code = !is_blockquote
                        && (leading_spaces >= 4 || line.first() == Some(&b'\t'))
                        && (self.prev_line_blank || self.in_indented_code);
                }
                self.prev_line_blank = is_blank;
                self.line_buf.clear();
            } else if self.line_buf.len() < 128 {
                self.line_buf.push(b);
            }
        }
    }

    /// Notify tracker that a non-blank tool-call block was consumed on the current line so
    /// a following indented tool-call line is not misclassified as preceded by a blank line.
    pub fn note_tool_call_consumed(&mut self) {
        self.flush_pending_ticks();
        if self.line_buf.len() < 128 {
            self.line_buf.push(b'x');
        }
    }

    /// Effective unclosed inline backtick count (including any trailing `pending_ticks` run).
    /// Note: when a tool tag appears immediately after ` ``` ` on the same line (before `\n`),
    /// it is an inline 3-backtick code span rather than a fenced code block (R1).
    #[must_use]
    pub fn effective_inline_backticks(&self) -> Option<usize> {
        if self.pending_ticks == 0 {
            return self.inline_backticks;
        }
        if self.active_fence.is_some() || self.is_current_line_code_or_quote() {
            return self.inline_backticks;
        }
        match self.inline_backticks {
            Some(open) if open == self.pending_ticks => None,
            None => Some(self.pending_ticks),
            Some(open) => Some(open),
        }
    }

    /// True if the current prose position is inside a fenced code block, blockquote line,
    /// or blank-line-preceded 4-space/tab indented code block.
    #[must_use]
    pub fn is_in_line_code_or_quote(&self) -> bool {
        self.active_fence.is_some() || self.is_current_line_code_or_quote()
    }

    /// True if prose currently has an unclosed inline backtick span.
    #[must_use]
    pub fn has_open_inline_backtick(&self) -> bool {
        self.effective_inline_backticks().is_some()
    }

    /// Non-streaming check at a tool-call opening tag: returns `true` when the tag sits inside
    /// a fenced code block, blockquote, indented code block, or an inline backtick span whose
    /// matching closing backticks appear in `after_block` before the next blank line.
    #[must_use]
    pub fn is_quoted_tool_open(&self, after_block: &str) -> bool {
        if self.is_in_line_code_or_quote() {
            return true;
        }
        let Some(ticks) = self.effective_inline_backticks() else {
            return false;
        };
        has_closing_backticks_in_paragraph(after_block, ticks)
    }
}

fn has_closing_backticks_in_paragraph(text: &str, ticks: usize) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'\n' {
                return false;
            }
        }
        if bytes[i] == b'`' {
            let mut run = 0usize;
            while i + run < bytes.len() && bytes[i + run] == b'`' {
                run += 1;
            }
            if run == ticks {
                return true;
            }
            i += run;
            continue;
        }
        i += 1;
    }
    false
}

/// Returns `true` if a matching `ticks`-backtick run closes an inline code span inside `text`
/// *outside* `<parameter=...>...</parameter>` values and JSON string literals (and before a
/// paragraph break `\n\n`). Used to recognize prose mentions like `` `<tool_call> tags` `` or
/// `` `<function=name>` `` without false-triggering on backticks inside tool arguments.
#[must_use]
pub fn has_closing_backticks_outside_values(text: &str, ticks: usize) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut in_param = false;
    let mut in_json_str = false;
    let mut json_escape = false;
    while i < bytes.len() {
        if in_param {
            if bytes[i..].starts_with(b"</parameter>") {
                in_param = false;
                i += b"</parameter>".len();
            } else {
                i += 1;
            }
        } else if in_json_str {
            if json_escape {
                json_escape = false;
            } else if bytes[i] == b'\\' {
                json_escape = true;
            } else if bytes[i] == b'"' {
                in_json_str = false;
            }
            i += 1;
        } else {
            if bytes[i] == b'\n' {
                let mut j = i + 1;
                while j < bytes.len()
                    && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r')
                {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\n' {
                    return false;
                }
            }
            if bytes[i..].starts_with(b"<parameter=") {
                if let Some(gt) = bytes[i..].iter().position(|&b| b == b'>') {
                    in_param = true;
                    i += gt + 1;
                    continue;
                }
            }
            if bytes[i] == b'"' {
                in_json_str = true;
                i += 1;
                continue;
            }
            if bytes[i] == b'`' {
                let mut run = 0usize;
                while i + run < bytes.len() && bytes[i + run] == b'`' {
                    run += 1;
                }
                if run == ticks {
                    return true;
                }
                i += run;
                continue;
            }
            i += 1;
        }
    }
    false
}

fn parse_json_tool_call(inner: &str, default_id: &str) -> Option<BackendToolCall> {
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

fn parse_xml_param_value(raw: &str) -> JsonValue {
    let trimmed = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    let trimmed = trimmed
        .strip_suffix("\r\n")
        .or_else(|| trimmed.strip_suffix('\n'))
        .unwrap_or(trimmed);
    let probe = trimmed.trim();
    if probe.is_empty() {
        return JsonValue::String(String::new());
    }
    if matches!(probe, "true" | "false" | "null")
        || probe.starts_with('{')
        || probe.starts_with('[')
        || probe
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_digit() || b == b'-')
    {
        if let Ok(parsed) = parse_json(probe) {
            return parsed;
        }
    }
    JsonValue::String(trimmed.to_owned())
}

/// Parse a single Qwen3.6 XML `<function=NAME><parameter=KEY>VAL</parameter>...</function>` body
/// into a canonical [`BackendToolCall`] with deterministic sorted JSON object `arguments_json`.
#[must_use]
pub fn parse_qwen_xml_tool_call(inner: &str, default_id: &str) -> Option<BackendToolCall> {
    let trimmed = inner.trim();
    let fn_start = trimmed.find("<function=")?;
    let after_fn = &trimmed[fn_start + "<function=".len()..];
    let gt_idx = after_fn.find('>')?;
    let raw_name = after_fn[..gt_idx].trim().trim_matches(['"', '\'']);
    if raw_name.is_empty() {
        return None;
    }
    let body_start = &after_fn[gt_idx + 1..];
    let (close_idx, _) = find_close_tag_outside_values(body_start, &["</function>"])?;
    let mut param_rest = &body_start[..close_idx];

    let mut params = BTreeMap::new();
    while let Some(p_start) = param_rest.find("<parameter=") {
        let after_p = &param_rest[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else {
            return None;
        };
        let key = after_p[..p_gt].trim().trim_matches(['"', '\'']);
        if key.is_empty() {
            return None;
        }
        let val_start = &after_p[p_gt + 1..];
        let Some(p_end) = val_start.find("</parameter>") else {
            return None;
        };
        let val_raw = &val_start[..p_end];
        params.insert(key.to_owned(), parse_xml_param_value(val_raw));
        param_rest = &val_start[p_end + "</parameter>".len()..];
    }

    Some(BackendToolCall {
        id: default_id.to_owned(),
        name: raw_name.to_owned(),
        arguments_json: JsonValue::Object(params).to_json_string(),
    })
}

fn parse_structured_tool_calls_inner(
    assistant_text: &str,
    declared_tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
    allow_daehan_exec_fallback: bool,
) -> (String, Vec<BackendToolCall>) {
    if matches!(tool_choice, ToolChoicePolicy::None) {
        return (assistant_text.to_owned(), Vec::new());
    }

    let mut md_tracker = ProseMarkdownTracker::new();
    let mut visible = String::with_capacity(assistant_text.len());
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    // R4: Cache next occurrence of each open tag so absent tags are scanned only once (O(N)).
    let mut next_pipe = assistant_text.find(TOOL_CALL_OPEN);
    let mut next_xml = assistant_text.find(TOOL_CALL_OPEN_XML);

    while cursor < assistant_text.len() {
        if let Some(p) = next_pipe {
            if p < cursor {
                next_pipe = assistant_text[cursor..]
                    .find(TOOL_CALL_OPEN)
                    .map(|r| cursor + r);
            }
        }
        if let Some(x) = next_xml {
            if x < cursor {
                next_xml = assistant_text[cursor..]
                    .find(TOOL_CALL_OPEN_XML)
                    .map(|r| cursor + r);
            }
        }
        let Some((abs_open, open_len, is_xml_tag)) = (match (next_pipe, next_xml) {
            (Some(p), Some(x)) => Some(if p <= x {
                (p, TOOL_CALL_OPEN.len(), false)
            } else {
                (x, TOOL_CALL_OPEN_XML.len(), true)
            }),
            (Some(p), None) => Some((p, TOOL_CALL_OPEN.len(), false)),
            (None, Some(x)) => Some((x, TOOL_CALL_OPEN_XML.len(), true)),
            (None, None) => None,
        }) else {
            visible.push_str(&assistant_text[cursor..]);
            break;
        };
        let prose_before = &assistant_text[cursor..abs_open];
        md_tracker.feed_prose(prose_before);
        visible.push_str(prose_before);

        // N3: Check line-level fence/quote/indented-code BEFORE scanning for closing tag (O(N)).
        if md_tracker.is_in_line_code_or_quote() {
            let open_slice = &assistant_text[abs_open..abs_open + open_len];
            md_tracker.feed_prose(open_slice);
            visible.push_str(open_slice);
            cursor = abs_open + open_len;
            continue;
        }

        let after_open = &assistant_text[abs_open + open_len..];
        // N1 / B1 / B2: Fast O(1) early exit when an inline backtick span closes immediately
        // after `<tool_call>` (e.g. `` `<tool_call>` ``), before scanning for closing tags.
        if md_tracker.has_open_inline_backtick() && after_open.starts_with('`') {
            let open_slice = &assistant_text[abs_open..abs_open + open_len];
            md_tracker.feed_prose(open_slice);
            visible.push_str(open_slice);
            cursor = abs_open + open_len;
            continue;
        }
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
        let block_end = abs_open + open_len + rel_close + close_len;
        // N1/R2: If an inline backtick span is open and closes *before* `</tool_call>` outside
        // parameter/JSON values (e.g. `` `<tool_call> tags` `` or `` `<tool_call><function=name>` ``),
        // or closes after `</tool_call>` in the same paragraph, treat this open tag as prose.
        let closed_inside_inline = md_tracker
            .effective_inline_backticks()
            .is_some_and(|ticks| has_closing_backticks_outside_values(&after_open[..rel_close], ticks));
        if closed_inside_inline || md_tracker.is_quoted_tool_open(&assistant_text[block_end..]) {
            let open_slice = &assistant_text[abs_open..abs_open + open_len];
            md_tracker.feed_prose(open_slice);
            visible.push_str(open_slice);
            cursor = abs_open + open_len;
            continue;
        }
        let inner = after_open[..rel_close].trim();
        let default_id = format!("call_{}", calls.len() + 1);
        let parsed = if inner.is_empty() {
            None
        } else if declared_tools.is_empty() && !allow_daehan_exec_fallback {
            // When no tools are declared in policy mode, never promote quoted XML or fabricate
            // daehan_exec; only accept explicit structured JSON outside markdown code contexts.
            parse_json_tool_call(inner, &default_id)
        } else {
            parse_json_tool_call(inner, &default_id)
                .or_else(|| parse_qwen_xml_tool_call(inner, &default_id))
        };

        if let Some(call) = parsed {
            let in_declared = declared_tools.is_empty()
                || declared_tools.iter().any(|t| t.name.trim() == call.name);
            let allowed = in_declared
                && match tool_choice {
                    ToolChoicePolicy::Named(required) => call.name == required.trim(),
                    ToolChoicePolicy::Auto | ToolChoicePolicy::Required => true,
                    ToolChoicePolicy::None => false,
                };
            if allowed {
                calls.push(call);
                md_tracker.note_tool_call_consumed();
            } else {
                let block = &assistant_text[abs_open..block_end];
                md_tracker.feed_prose(block);
                visible.push_str(block);
            }
        } else if allow_daehan_exec_fallback
            && declared_tools.is_empty()
            && !inner.is_empty()
            && !matches!(tool_choice, ToolChoicePolicy::Named(_))
        {
            let arguments_json = format!("{{\"cmd\":{}}}", json_escape_str(inner));
            calls.push(BackendToolCall {
                id: default_id,
                name: "daehan_exec".to_owned(),
                arguments_json,
            });
        } else {
            // Preserve unparseable or quoted block verbatim instead of swallowing or fabricating.
            let block = &assistant_text[abs_open..block_end];
            md_tracker.feed_prose(block);
            visible.push_str(block);
        }
        cursor = block_end;
    }

    (visible.trim().to_owned(), calls)
}

/// Extract structured [`BackendToolCall`] records from `<tool_call>` / `<|tool_call|>` blocks
/// honoring `declared_tools` and [`ToolChoicePolicy`]:
/// - [`ToolChoicePolicy::None`]: suppresses all tool-call parsing and returns `(assistant_text, [])`.
/// - Ignores blocks inside markdown code fences, inline backticks, blockquotes, and 4-space code blocks.
/// - Ignores closing tags appearing inside `<parameter=...>` values or JSON string literals.
/// - Never fabricates `"daehan_exec"` and never promotes quoted XML when `declared_tools` is empty.
/// - [`ToolChoicePolicy::Named(target)`]: accepts only calls whose `name == target`.
#[must_use]
pub fn parse_structured_tool_calls_with_policy(
    assistant_text: &str,
    declared_tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
) -> (String, Vec<BackendToolCall>) {
    parse_structured_tool_calls_inner(assistant_text, declared_tools, tool_choice, false)
}

/// Legacy 1-argument structured tool-call extractor preserving backward compatibility with
/// `"daehan_exec"` fallback when `declared_tools` is empty (`Auto` policy).
#[must_use]
pub fn parse_structured_tool_calls(assistant_text: &str) -> (String, Vec<BackendToolCall>) {
    parse_structured_tool_calls_inner(assistant_text, &[], &ToolChoicePolicy::Auto, true)
}

fn format_tool_response_block(msg: &BackendChatMessage) -> String {
    match msg.tool_call_id.as_deref().map(str::trim) {
        Some(id) if !id.is_empty() => {
            format!("<tool_response tool_call_id=\"{id}\">\n{}\n{TOOL_RESPONSE_CLOSE}", msg.content)
        }
        _ => format!("{TOOL_RESPONSE_OPEN}\n{}\n{TOOL_RESPONSE_CLOSE}", msg.content),
    }
}

/// Format a multi-turn [`BackendChatMessage`] conversation into `(system, user_turns_body)` so
/// passing them directly to [`crate::tokenizer::format_chatml_prompt_with_thinking`] yields exact,
/// balanced Qwen3.6 ChatML with preserved `User`, `Assistant` (`<tool_call>`), and `Tool`
/// (`<tool_response tool_call_id="...">`) turn boundaries (`<|im_end|>\n<|im_start|>...`).
#[must_use]
pub fn format_multiturn_chatml_messages(messages: &[BackendChatMessage]) -> (Option<String>, String) {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut turns: Vec<&BackendChatMessage> = Vec::new();

    for msg in messages {
        if msg.role == BackendChatRole::System {
            if !msg.content.is_empty() {
                system_parts.push(msg.content.as_str());
            }
        } else {
            turns.push(msg);
        }
    }

    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    let mut body = String::new();
    let mut prev_role: Option<BackendChatRole> = None;

    for (idx, msg) in turns.iter().enumerate() {
        match msg.role {
            BackendChatRole::User => {
                if idx > 0 {
                    body.push_str(CHATML_IM_END);
                    body.push('\n');
                    body.push_str(CHATML_IM_START);
                    body.push_str("user\n");
                }
                body.push_str(&msg.content);
                prev_role = Some(BackendChatRole::User);
            }
            BackendChatRole::Assistant => {
                body.push_str(CHATML_IM_END);
                body.push('\n');
                body.push_str(CHATML_IM_START);
                body.push_str("assistant\n");
                body.push_str(&msg.content);
                prev_role = Some(BackendChatRole::Assistant);
            }
            BackendChatRole::Tool => {
                let block = format_tool_response_block(msg);
                if idx == 0 {
                    body.push_str(&block);
                } else if prev_role == Some(BackendChatRole::Tool) {
                    body.push('\n');
                    body.push_str(&block);
                } else {
                    body.push_str(CHATML_IM_END);
                    body.push('\n');
                    body.push_str(CHATML_IM_START);
                    body.push_str("user\n");
                    body.push_str(&block);
                }
                prev_role = Some(BackendChatRole::Tool);
            }
            BackendChatRole::System => {}
        }
    }

    (system, body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools() -> Vec<BackendToolDef> {
        vec![BackendToolDef {
            name: "read_file".to_owned(),
            description: "Read file contents".to_owned(),
            parameters_json: r#"{"type":"object","properties":{"path":{"type":"string"}}}"#.to_owned(),
        }]
    }

    #[test]
    fn test_json_id_preservation_and_qwen_xml_tool_call_parsing() {
        let text = concat!(
            "Inspecting workspace.\n",
            "<tool_call>{\"id\":\"call_custom_7\",\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>\n",
            "<tool_call>\n",
            "<function=read_file>\n",
            "<parameter=path>docs/ARCHITECTURE.md</parameter>\n",
            "<parameter=limit>40</parameter>\n",
            "<parameter=strict>true</parameter>\n",
            "</function>\n",
            "</tool_call>"
        );
        let tools = sample_tools();
        let (visible, calls) =
            parse_structured_tool_calls_with_policy(text, &tools, &ToolChoicePolicy::Auto);
        assert_eq!(visible, "Inspecting workspace.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_custom_7");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments_json, r#"{"path":"Cargo.toml"}"#);
        assert_eq!(calls[1].id, "call_2");
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(
            calls[1].arguments_json,
            r#"{"limit":40,"path":"docs/ARCHITECTURE.md","strict":true}"#
        );
    }

    #[test]
    fn test_policy_none_named_and_blocks_fabricated_daehan_exec() {
        let raw = "Checking <tool_call>ls -la</tool_call>";
        let tools = sample_tools();

        // 1. Declared tools non-empty -> malformed text MUST NOT fabricate "daehan_exec"
        //    and preserves raw text verbatim instead of silently swallowing it.
        let (vis_blocked, calls_blocked) =
            parse_structured_tool_calls_with_policy(raw, &tools, &ToolChoicePolicy::Auto);
        assert_eq!(vis_blocked, raw);
        assert!(calls_blocked.is_empty());

        // 1b. Empty declared tools MUST NOT fabricate "daehan_exec" or promote quoted XML
        let (vis_empty, calls_empty) =
            parse_structured_tool_calls_with_policy(raw, &[], &ToolChoicePolicy::Auto);
        assert_eq!(vis_empty, raw);
        assert!(calls_empty.is_empty());
        let quoted_xml = "Example: <tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call>";
        let (vis_qxml, calls_qxml) =
            parse_structured_tool_calls_with_policy(quoted_xml, &[], &ToolChoicePolicy::Auto);
        assert_eq!(vis_qxml, quoted_xml);
        assert!(calls_qxml.is_empty());

        // 1c. Markdown code fences, inline backticks, blockquotes, and 4-space code blocks are ignored
        let md_cases = [
            "```xml\n<tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call>\n```",
            "Run `<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>` carefully.",
            "> <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>",
            "    <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>",
        ];
        for case in md_cases {
            let (_, calls_md) =
                parse_structured_tool_calls_with_policy(case, &tools, &ToolChoicePolicy::Auto);
            assert!(calls_md.is_empty(), "markdown context must not promote: {case}");
        }

        // 1d. Multi-byte UTF-8 (Hangul + emoji) inside XML parameters never panics
        let utf8_xml = "<tool_call><function=read_file><parameter=path>\u{C548}\u{B155}\u{D558}\u{C138}\u{C694} \u{2705}</parameter></function></tool_call>";
        let (vis_u8, calls_u8) =
            parse_structured_tool_calls_with_policy(utf8_xml, &tools, &ToolChoicePolicy::Auto);
        assert!(vis_u8.is_empty());
        assert_eq!(calls_u8.len(), 1);
        assert!(calls_u8[0].arguments_json.contains("\u{2705}"));

        // 2. ToolChoicePolicy::None suppresses all tool-call parsing verbatim
        let xml = "Hi <tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call>";
        let (vis_none, calls_none) =
            parse_structured_tool_calls_with_policy(xml, &tools, &ToolChoicePolicy::None);
        assert_eq!(vis_none, xml);
        assert!(calls_none.is_empty());

        // 3. ToolChoicePolicy::Named filters strictly to the requested tool name
        let (_, calls_wrong) = parse_structured_tool_calls_with_policy(
            xml,
            &tools,
            &ToolChoicePolicy::Named("other_tool".to_owned()),
        );
        assert!(calls_wrong.is_empty());
        let (_, calls_match) = parse_structured_tool_calls_with_policy(
            xml,
            &tools,
            &ToolChoicePolicy::Named("read_file".to_owned()),
        );
        assert_eq!(calls_match.len(), 1);
        assert_eq!(calls_match[0].name, "read_file");
    }

    #[test]
    fn test_format_multiturn_chatml_messages_balanced_with_tool_response() {
        let mut tool_msg = BackendChatMessage::new(BackendChatRole::Tool, "version = \"0.3.6\"");
        tool_msg.tool_call_id = Some("call_42".to_owned());

        let msgs = vec![
            BackendChatMessage::new(BackendChatRole::System, "You are DAEHAN."),
            BackendChatMessage::new(BackendChatRole::User, "Read Cargo.toml"),
            BackendChatMessage::new(
                BackendChatRole::Assistant,
                "<tool_call>{\"id\":\"call_42\",\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}</tool_call>",
            ),
            tool_msg,
        ];

        let (sys, body) = format_multiturn_chatml_messages(&msgs);
        assert_eq!(sys.as_deref(), Some("You are DAEHAN."));
        let full = format!(
            "{CHATML_IM_START}system\n{}{CHATML_IM_END}\n{CHATML_IM_START}user\n{body}{CHATML_IM_END}\n{CHATML_IM_START}assistant\n<think>\n\n</think>\n\n",
            sys.as_deref().unwrap()
        );

        assert_eq!(full.matches(CHATML_IM_START).count(), 5);
        assert_eq!(full.matches(CHATML_IM_END).count(), 4);
        assert!(full.contains("<|im_start|>assistant\n<tool_call>"));
        assert!(full.contains("<|im_end|>\n<|im_start|>user\n<tool_response tool_call_id=\"call_42\">\nversion = \"0.3.6\"\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
}
