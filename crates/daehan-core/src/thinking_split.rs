// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O streaming `<think>...</think>` splitter across arbitrary UTF-8 SSE chunk
//! boundaries while leaving `<tool_call>...</tool_call>` and `<|tool_call|>...</|tool_call|>`
//! payloads completely untouched (`#![forbid(unsafe_code)]`, `0` OS/FS/net/FFI imports).

use crate::tokenizer::{
    THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN,
    TOOL_CALL_OPEN_XML,
};

const FUNCTION_OPEN_XML: &str = "<function=";
const FUNCTION_CLOSE_XML: &str = "</function>";
const PARAM_OPEN_XML: &str = "<parameter=";
const PARAM_CLOSE_XML: &str = "</parameter>";

/// Incremental reasoning/content output delta produced by [`ThinkingStreamSplitter`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ThinkingSplitDelta {
    pub reasoning: String,
    pub content: String,
}

impl ThinkingSplitDelta {
    /// True iff both `reasoning` and `content` are empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SplitState {
    #[default]
    Content,
    InsideThink,
    InsideToolCallXml,
    InsideToolCallPipe,
    InsideBareFunctionXml,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContentTagKind {
    ThinkOpen,
    ToolCallXmlOpen,
    ToolCallPipeOpen,
    BareFunctionXmlOpen,
}

#[inline]
fn longest_suffix_matching_prefix(s: &str, tags: &[&str]) -> usize {
    let bytes = s.as_bytes();
    let max_tag_prefix = tags
        .iter()
        .map(|t| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let max_check = bytes.len().min(max_tag_prefix);
    for len in (1..=max_check).rev() {
        let start = bytes.len() - len;
        if !s.is_char_boundary(start) {
            continue;
        }
        let suffix = &bytes[start..];
        if tags.iter().any(|tag| tag.as_bytes().starts_with(suffix)) {
            return len;
        }
    }
    0
}

#[inline]
fn earliest_content_tag(haystack: &str) -> Option<(usize, ContentTagKind)> {
    let candidates = [
        (haystack.find(THINK_OPEN), ContentTagKind::ThinkOpen),
        (
            haystack.find(TOOL_CALL_OPEN_XML),
            ContentTagKind::ToolCallXmlOpen,
        ),
        (
            haystack.find(TOOL_CALL_OPEN),
            ContentTagKind::ToolCallPipeOpen,
        ),
        (
            haystack.find(FUNCTION_OPEN_XML),
            ContentTagKind::BareFunctionXmlOpen,
        ),
    ];
    let mut best: Option<(usize, ContentTagKind)> = None;
    for (pos_opt, kind) in candidates {
        if let Some(pos) = pos_opt {
            best = Some(match best {
                Some((prev, prev_kind)) if prev <= pos => (prev, prev_kind),
                _ => (pos, kind),
            });
        }
    }
    best
}

/// Streaming `<think>...</think>` parser tolerant of arbitrary UTF-8 chunk boundaries that
/// preserves `<tool_call>...</tool_call>`, `<|tool_call|>...</|tool_call|>`, and bare
/// `<function=...>...</function>` blocks verbatim inside `content`.
#[derive(Debug, Clone, Default)]
pub struct ThinkingStreamSplitter {
    state: SplitState,
    in_param: bool,
    pending: String,
}

impl ThinkingStreamSplitter {
    /// Create a new splitter starting in normal `content` mode.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: SplitState::Content,
            in_param: false,
            pending: String::new(),
        }
    }

    /// Create a splitter starting inside an already-opened `<think>` block (e.g. when the prompt
    /// template pre-seeded `<think>\n`).
    #[must_use]
    pub const fn new_in_thinking() -> Self {
        Self {
            state: SplitState::InsideThink,
            in_param: false,
            pending: String::new(),
        }
    }

    /// Reset parser state and clear any held partial-tag prefix.
    #[inline]
    pub fn reset(&mut self) {
        self.state = SplitState::Content;
        self.in_param = false;
        self.pending.clear();
    }

    /// True iff the parser is currently inside `<think>...</think>`.
    #[inline]
    #[must_use]
    pub const fn is_inside_thinking(&self) -> bool {
        matches!(self.state, SplitState::InsideThink)
    }

    /// True iff the parser is currently inside `<tool_call>...</tool_call>`, `<|tool_call|>...`,
    /// or bare `<function=...>...</function>`.
    #[inline]
    #[must_use]
    pub const fn is_inside_tool_call(&self) -> bool {
        matches!(
            self.state,
            SplitState::InsideToolCallXml
                | SplitState::InsideToolCallPipe
                | SplitState::InsideBareFunctionXml
        )
    }

    /// Feed an incremental UTF-8 SSE delta and return the newly resolved `(reasoning, content)`.
    pub fn push_chunk(&mut self, delta: &str) -> ThinkingSplitDelta {
        let mut out = ThinkingSplitDelta::default();
        if delta.is_empty() {
            return out;
        }
        self.pending.push_str(delta);

        loop {
            match self.state {
                SplitState::Content => {
                    if let Some((idx, kind)) = earliest_content_tag(&self.pending) {
                        if idx > 0 {
                            out.content.push_str(&self.pending[..idx]);
                        }
                        match kind {
                            ContentTagKind::ThinkOpen => {
                                self.pending.drain(..idx + THINK_OPEN.len());
                                self.state = SplitState::InsideThink;
                            }
                            ContentTagKind::ToolCallXmlOpen => {
                                out.content.push_str(TOOL_CALL_OPEN_XML);
                                self.pending.drain(..idx + TOOL_CALL_OPEN_XML.len());
                                self.state = SplitState::InsideToolCallXml;
                                self.in_param = false;
                            }
                            ContentTagKind::ToolCallPipeOpen => {
                                out.content.push_str(TOOL_CALL_OPEN);
                                self.pending.drain(..idx + TOOL_CALL_OPEN.len());
                                self.state = SplitState::InsideToolCallPipe;
                                self.in_param = false;
                            }
                            ContentTagKind::BareFunctionXmlOpen => {
                                out.content.push_str(FUNCTION_OPEN_XML);
                                self.pending.drain(..idx + FUNCTION_OPEN_XML.len());
                                self.state = SplitState::InsideBareFunctionXml;
                                self.in_param = false;
                            }
                        }
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(
                        &self.pending,
                        &[
                            THINK_OPEN,
                            TOOL_CALL_OPEN_XML,
                            TOOL_CALL_OPEN,
                            FUNCTION_OPEN_XML,
                        ],
                    );
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                SplitState::InsideThink => {
                    if let Some(idx) = self.pending.find(THINK_CLOSE) {
                        if idx > 0 {
                            out.reasoning.push_str(&self.pending[..idx]);
                        }
                        self.pending.drain(..idx + THINK_CLOSE.len());
                        self.state = SplitState::Content;
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(&self.pending, &[THINK_CLOSE]);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.reasoning.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                SplitState::InsideToolCallXml => {
                    if self.in_param {
                        if let Some(idx) = self.pending.find(PARAM_CLOSE_XML) {
                            let end = idx + PARAM_CLOSE_XML.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.in_param = false;
                            continue;
                        }
                        let hold =
                            longest_suffix_matching_prefix(&self.pending, &[PARAM_CLOSE_XML]);
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            out.content.push_str(&self.pending[..emit_len]);
                            self.pending.drain(..emit_len);
                        }
                        break;
                    }
                    let p_open = self.pending.find(PARAM_OPEN_XML);
                    let tc_close = self.pending.find(TOOL_CALL_CLOSE);
                    match (p_open, tc_close) {
                        (Some(p), Some(c)) if p < c => {
                            let end = p + PARAM_OPEN_XML.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.in_param = true;
                            continue;
                        }
                        (Some(p), None) => {
                            let end = p + PARAM_OPEN_XML.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.in_param = true;
                            continue;
                        }
                        (_, Some(c)) => {
                            let end = c + TOOL_CALL_CLOSE.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.state = SplitState::Content;
                            continue;
                        }
                        (None, None) => {
                            let hold = longest_suffix_matching_prefix(
                                &self.pending,
                                &[PARAM_OPEN_XML, TOOL_CALL_CLOSE],
                            );
                            let emit_len = self.pending.len() - hold;
                            if emit_len > 0 {
                                out.content.push_str(&self.pending[..emit_len]);
                                self.pending.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
                SplitState::InsideToolCallPipe => {
                    if let Some(idx) = self.pending.find(TOOL_CALL_CLOSE_ALT) {
                        let end = idx + TOOL_CALL_CLOSE_ALT.len();
                        out.content.push_str(&self.pending[..end]);
                        self.pending.drain(..end);
                        self.state = SplitState::Content;
                        continue;
                    }
                    let hold =
                        longest_suffix_matching_prefix(&self.pending, &[TOOL_CALL_CLOSE_ALT]);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.pending[..emit_len]);
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                SplitState::InsideBareFunctionXml => {
                    if self.in_param {
                        if let Some(idx) = self.pending.find(PARAM_CLOSE_XML) {
                            let end = idx + PARAM_CLOSE_XML.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.in_param = false;
                            continue;
                        }
                        let hold =
                            longest_suffix_matching_prefix(&self.pending, &[PARAM_CLOSE_XML]);
                        let emit_len = self.pending.len() - hold;
                        if emit_len > 0 {
                            out.content.push_str(&self.pending[..emit_len]);
                            self.pending.drain(..emit_len);
                        }
                        break;
                    }
                    let p_open = self.pending.find(PARAM_OPEN_XML);
                    let fn_close = self.pending.find(FUNCTION_CLOSE_XML);
                    match (p_open, fn_close) {
                        (Some(p), Some(c)) if p < c => {
                            let end = p + PARAM_OPEN_XML.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.in_param = true;
                            continue;
                        }
                        (Some(p), None) => {
                            let end = p + PARAM_OPEN_XML.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.in_param = true;
                            continue;
                        }
                        (_, Some(c)) => {
                            let end = c + FUNCTION_CLOSE_XML.len();
                            out.content.push_str(&self.pending[..end]);
                            self.pending.drain(..end);
                            self.state = SplitState::Content;
                            continue;
                        }
                        (None, None) => {
                            let hold = longest_suffix_matching_prefix(
                                &self.pending,
                                &[PARAM_OPEN_XML, FUNCTION_CLOSE_XML],
                            );
                            let emit_len = self.pending.len() - hold;
                            if emit_len > 0 {
                                out.content.push_str(&self.pending[..emit_len]);
                                self.pending.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// Flush any buffered trailing bytes at end-of-stream into the active channel.
    pub fn finish(&mut self) -> ThinkingSplitDelta {
        let mut out = ThinkingSplitDelta::default();
        if self.pending.is_empty() {
            return out;
        }
        match self.state {
            SplitState::InsideThink => out.reasoning.push_str(&self.pending),
            SplitState::Content
            | SplitState::InsideToolCallXml
            | SplitState::InsideToolCallPipe
            | SplitState::InsideBareFunctionXml => out.content.push_str(&self.pending),
        }
        self.pending.clear();
        out
    }
}

/// Batch-separate `<think>...</think>` into `(reasoning_content, content)` without altering
/// `<tool_call>...</tool_call>` blocks.
#[must_use]
pub fn split_thinking_and_content(text: &str) -> (String, String) {
    let mut splitter = ThinkingStreamSplitter::new();
    let mut first = splitter.push_chunk(text);
    let tail = splitter.finish();
    first.reasoning.push_str(&tail.reasoning);
    first.content.push_str(&tail.content);
    (first.reasoning, first.content)
}
