// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Stateless HTTP/1.1 gateway helpers shared across `openai_server`, `agent_compat`,
//! `agent_compat_responses`, and `apps::solace::http_routes` (`#![forbid(unsafe_code)]`,
//! `0` external crates). Breaks cyclic module imports so `openai_server` stays strictly at the
//! top of the `daehanctl` dependency DAG.

use std::io::Write;
use std::net::TcpStream;
use std::time::{SystemTime, UNIX_EPOCH};

use daehan_contract::{CascadeRouteMode, EgressVerdict, ProviderKind, ProviderOrigin, TaintLevel};
use daehan_core::{parse_json, BackendError, BackendInferRequest, JsonValue};

use crate::openai_wire::map_backend_error_to_wire;
use crate::providers::{
    compute_http_approval_request_digest, route_mode_egress_rank, CascadeDispatchError,
    CascadeRouter, InteractiveApprovalOp, RoutedTurnRequest, HEADER_APPROVAL_TOKEN,
};

/// Parsed HTTP/1.1 request head with security/routing headers.
#[derive(Debug)]
pub(crate) struct ParsedHttpHead {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) content_length: usize,
    pub(crate) is_chunked: bool,
    pub(crate) session_id: Option<String>,
    pub(crate) caller_taint: TaintLevel,
    pub(crate) raw_overflow_confirm_header: Option<String>,
    pub(crate) raw_interactive_cli_header: Option<String>,
    pub(crate) explicit_unattended_header: Option<bool>,
    pub(crate) raw_route_mode_header: Option<String>,
    pub(crate) approval_token_header: Option<String>,
}

/// Fail-closed gateway validation enforcing `temperature <= 2.0` alongside core invariants.
pub(crate) fn validate_gateway_infer_request(req: &BackendInferRequest) -> Result<(), BackendError> {
    req.validate()?;
    if !req.temperature.is_finite() || req.temperature > 2.0 {
        return Err(BackendError::InvalidRequest(
            "temperature must be finite and in [0.0, 2.0]".to_owned(),
        ));
    }
    Ok(())
}

/// Classify backend error messages so `exceeds max_seq_len` returns HTTP `400`
/// (`context_length_exceeded`) and offline/starting daemon errors return HTTP `503`
/// (`BackendUnavailable`) instead of HTTP `500`.
pub(crate) fn classify_ipc_backend_error(raw: &str) -> BackendError {
    let cleaned = raw
        .strip_prefix("ERROR:")
        .map(str::trim)
        .unwrap_or_else(|| raw.trim())
        .to_owned();
    let lower = cleaned.to_ascii_lowercase();
    if lower.contains("exceeds max_seq_len")
        || lower.contains("context_length_exceeded")
        || lower.contains("context length")
    {
        BackendError::InvalidRequest(cleaned)
    } else if lower.contains("daemon_unavailable")
        || lower.contains("daehand_offline")
        || lower.contains("daehand_starting")
    {
        BackendError::BackendUnavailable(cleaned)
    } else {
        BackendError::InferenceFailed(cleaned)
    }
}

pub(crate) fn format_openai_error_json(err: &BackendError) -> String {
    map_backend_error_to_wire(err).3
}

pub(crate) fn map_backend_err_status(err: &BackendError) -> (u16, &'static str) {
    let (_, status, text, _) = map_backend_error_to_wire(err);
    (status, text)
}

/// Extract text from either a JSON string or OpenAI/Anthropic content block array (`GATE-23`).
pub(crate) fn extract_content_text(val: &JsonValue) -> String {
    if let Some(s) = val.as_str() {
        return s.to_owned();
    }
    if let Some(arr) = val.as_array() {
        let mut parts = Vec::new();
        for block in arr {
            if let Some(s) = block.as_str() {
                parts.push(s.to_owned());
            } else if let Some(t) = block.get("text").and_then(JsonValue::as_str) {
                parts.push(t.to_owned());
            }
        }
        return parts.join("\n");
    }
    String::new()
}

/// Incremental SSE holdback filter preventing raw `<tool_call>...</tool_call>` and
/// `<|tool_call|>...</|tool_call|>` markup from leaking into text deltas (`GATE-23`).
pub(crate) struct ToolCallSseHoldback {
    pending: String,
    in_tool_call: bool,
}

impl ToolCallSseHoldback {
    const OPEN_TAGS: [&'static str; 2] = ["<tool_call>", "<|tool_call|>"];
    const CLOSE_TAGS: [&'static str; 2] = ["</tool_call>", "</|tool_call|>"];

    pub(crate) fn new() -> Self {
        Self {
            pending: String::new(),
            in_tool_call: false,
        }
    }

    pub(crate) fn push(&mut self, delta: &str) -> String {
        if delta.is_empty() {
            return String::new();
        }
        self.pending.push_str(delta);
        let mut emit = String::new();

        loop {
            if !self.in_tool_call {
                let mut earliest: Option<(usize, usize)> = None;
                for tag in Self::OPEN_TAGS {
                    if let Some(pos) = self.pending.find(tag) {
                        if earliest.is_none_or(|(best, _)| pos < best) {
                            earliest = Some((pos, tag.len()));
                        }
                    }
                }
                if let Some((pos, tag_len)) = earliest {
                    emit.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + tag_len);
                    self.in_tool_call = true;
                    continue;
                }
                let hold = trailing_tag_prefix_len(&self.pending, &Self::OPEN_TAGS);
                let safe_end = self.pending.len().saturating_sub(hold);
                if safe_end > 0 {
                    emit.push_str(&self.pending[..safe_end]);
                    self.pending.drain(..safe_end);
                }
                break;
            } else {
                let mut earliest: Option<(usize, usize)> = None;
                for tag in Self::CLOSE_TAGS {
                    if let Some(pos) = self.pending.find(tag) {
                        if earliest.is_none_or(|(best, _)| pos < best) {
                            earliest = Some((pos, tag.len()));
                        }
                    }
                }
                if let Some((pos, tag_len)) = earliest {
                    self.pending.drain(..pos + tag_len);
                    self.in_tool_call = false;
                    continue;
                }
                let max_keep = Self::CLOSE_TAGS.iter().map(|t| t.len()).max().unwrap_or(16);
                if self.pending.len() > max_keep {
                    let mut cut = self.pending.len() - max_keep;
                    while cut < self.pending.len() && !self.pending.is_char_boundary(cut) {
                        cut += 1;
                    }
                    self.pending.drain(..cut);
                }
                break;
            }
        }
        emit
    }

    pub(crate) fn finish(&mut self) -> String {
        if self.in_tool_call {
            self.pending.clear();
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
}

fn trailing_tag_prefix_len(text: &str, tags: &[&str]) -> usize {
    let bytes = text.as_bytes();
    let mut best = 0usize;
    for tag in tags {
        let tb = tag.as_bytes();
        let max_k = (tb.len().saturating_sub(1)).min(bytes.len());
        for k in (1..=max_k).rev() {
            if k <= best {
                break;
            }
            if &bytes[bytes.len() - k..] == &tb[..k] {
                best = k;
                break;
            }
        }
    }
    best
}

pub(crate) fn unix_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(crate) fn write_http_json(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    json_body: &str,
) -> std::io::Result<()> {
    write_http_json_with_origin(stream, status_code, status_text, json_body, None, None)
}

pub(crate) fn write_http_json_with_origin(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    json_body: &str,
    origin: Option<ProviderOrigin>,
    hippo_persist_allowed: Option<bool>,
) -> std::io::Result<()> {
    let bytes = json_body.as_bytes();
    let origin_hdr = match origin {
        Some(ProviderOrigin::LocalAirGapped) => "X-Daehan-Provider-Origin: LocalAirGapped\r\n",
        Some(ProviderOrigin::LocalCompanion) => "X-Daehan-Provider-Origin: LocalCompanion\r\n",
        Some(ProviderOrigin::ExternalUntrusted) => "X-Daehan-Provider-Origin: ExternalUntrusted\r\n",
        None => "",
    };
    let persist_hdr = match hippo_persist_allowed {
        Some(true) => "X-Daehan-Hippocampus-Persist: true\r\n",
        Some(false) => "X-Daehan-Hippocampus-Persist: false\r\n",
        None => "",
    };
    let header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         X-Daehan-Server: daehanctl\r\n\
         {origin_hdr}{persist_hdr}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        bytes.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()
}

pub(crate) fn build_routed_turn_request(
    head: &ParsedHttpHead,
    body_str: &str,
    infer_req: BackendInferRequest,
    router: &CascadeRouter,
) -> Result<RoutedTurnRequest, CascadeDispatchError> {
    let parsed_root = parse_json(body_str).ok();
    let json_session = parsed_root
        .as_ref()
        .and_then(|v| v.get("session_id").and_then(JsonValue::as_str))
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    let session_id = head
        .session_id
        .clone()
        .or(json_session)
        .unwrap_or_else(|| "default".to_owned());

    let json_overflow = parsed_root
        .as_ref()
        .and_then(|v| v.get("user_confirmed_context_overflow"))
        .is_some_and(|v| matches!(v, JsonValue::Bool(true)));
    let json_unattended = parsed_root
        .as_ref()
        .and_then(|v| v.get("is_unattended"))
        .is_some_and(|v| matches!(v, JsonValue::Bool(true)));
    let json_sensitive_ctx = parsed_root
        .as_ref()
        .and_then(|v| {
            v.get("sensitive_input_active")
                .or_else(|| v.get("solace_password_context_active"))
        })
        .is_some_and(|v| matches!(v, JsonValue::Bool(true)));
    let json_stall = parsed_root
        .as_ref()
        .and_then(|v| v.get("react_stall_streak").and_then(JsonValue::as_u64))
        .unwrap_or(0)
        .min(8) as u8;
    let json_taint = parsed_root
        .as_ref()
        .and_then(|v| v.get("taint_level").and_then(JsonValue::as_str))
        .map(|s| match s.trim().to_ascii_lowercase().as_str() {
            "untrusted" | "untrustedread" | "untrusted_read" | "tainted" => TaintLevel::UntrustedRead,
            "blocked" | "blockedexternal" | "blocked_external" => TaintLevel::BlockedExternal,
            _ => TaintLevel::Clean,
        })
        .unwrap_or(TaintLevel::Clean);
    let explicit_cloud_prefix = parsed_root
        .as_ref()
        .and_then(|v| v.get("explicit_cloud_prefix"))
        .is_some_and(|v| matches!(v, JsonValue::Bool(true)))
        || infer_req
            .messages
            .last()
            .is_some_and(|m| m.content.trim_start().starts_with("@cloud"));
    let prompt_tokens_est = parsed_root
        .as_ref()
        .and_then(|v| v.get("prompt_tokens_override").and_then(JsonValue::as_u64))
        .map(|n| n.min(u64::from(u32::MAX)) as u32)
        .unwrap_or_else(|| {
            let chars: usize = infer_req.messages.iter().map(|m| m.content.len()).sum();
            ((chars / 4) as u32).max(1)
        });

    let request_digest = compute_http_approval_request_digest(&session_id, body_str.as_bytes());
    let verified_op = if let Some(ref raw_tok) = head.approval_token_header {
        match router.verify_interactive_approval(raw_tok, &request_digest, unix_epoch_secs()) {
            Ok(op) => Some(op),
            Err(reason) => {
                return Err(CascadeDispatchError::Rejected {
                    http_status: 403,
                    verdict: EgressVerdict::DenyManualCliOnly,
                    reason: format!("invalid {HEADER_APPROVAL_TOKEN}: {reason}"),
                });
            }
        }
    } else {
        None
    };

    let explicit_interactive_cli_opt_in = if let Some(ref raw_cli) = head.raw_interactive_cli_header
    {
        let Some(InteractiveApprovalOp::ManualCli(approved_kind)) = verified_op else {
            return Err(CascadeDispatchError::Rejected {
                http_status: 403,
                verdict: EgressVerdict::DenyManualCliOnly,
                reason: format!(
                    "unsigned X-Daehan-Interactive-Cli header rejected (single-use HMAC {HEADER_APPROVAL_TOKEN} required)"
                ),
            });
        };
        if let Some(parsed_hdr) = ProviderKind::parse_str(raw_cli).filter(|k| k.is_subscription_cli())
        {
            if parsed_hdr != approved_kind {
                return Err(CascadeDispatchError::Rejected {
                    http_status: 403,
                    verdict: EgressVerdict::DenyManualCliOnly,
                    reason: "X-Daehan-Interactive-Cli vendor mismatches signed HMAC approval token"
                        .to_owned(),
                });
            }
        }
        Some(approved_kind)
    } else if let Some(InteractiveApprovalOp::ManualCli(approved_kind)) = verified_op {
        Some(approved_kind)
    } else {
        None
    };

    let claimed_overflow_hdr = head.raw_overflow_confirm_header.as_deref().is_some_and(|v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "false" | "0" | "no")
    });
    let user_confirmed_context_overflow = if claimed_overflow_hdr || json_overflow {
        if verified_op != Some(InteractiveApprovalOp::OverflowConfirm) {
            return Err(CascadeDispatchError::Rejected {
                http_status: 403,
                verdict: EgressVerdict::DenyManualCliOnly,
                reason: format!(
                    "unsigned overflow confirmation header/JSON rejected (single-use HMAC {HEADER_APPROVAL_TOKEN} required)"
                ),
            });
        }
        true
    } else {
        verified_op == Some(InteractiveApprovalOp::OverflowConfirm)
    };

    let server_mode = router.policy().default_mode;
    let mode_override = if let Some(ref raw_mode) = head.raw_route_mode_header {
        let Some(req_mode) = CascadeRouteMode::parse_str(raw_mode) else {
            return Err(CascadeDispatchError::Rejected {
                http_status: 403,
                verdict: EgressVerdict::DenyManualCliOnly,
                reason: format!("unrecognized X-Daehan-Route-Mode value '{raw_mode}' rejected"),
            });
        };
        if route_mode_egress_rank(req_mode) > route_mode_egress_rank(server_mode) {
            if verified_op != Some(InteractiveApprovalOp::RouteModeOverride(req_mode)) {
                return Err(CascadeDispatchError::Rejected {
                    http_status: 403,
                    verdict: EgressVerdict::DenyManualCliOnly,
                    reason: format!(
                        "unsigned X-Daehan-Route-Mode '{req_mode:?}' cannot widen server egress policy '{server_mode:?}'"
                    ),
                });
            }
        }
        Some(req_mode)
    } else if let Some(InteractiveApprovalOp::RouteModeOverride(approved_mode)) = verified_op {
        Some(approved_mode)
    } else {
        None
    };

    let explicit_unattended = head.explicit_unattended_header.unwrap_or(false) || json_unattended;
    let is_unattended_background = explicit_unattended || verified_op.is_none();

    Ok(RoutedTurnRequest {
        session_id,
        mode_override,
        infer_req,
        prompt_tokens_est,
        user_confirmed_context_overflow,
        explicit_cloud_prefix,
        explicit_interactive_cli_opt_in,
        is_unattended_background,
        react_stall_streak: json_stall,
        sensitive_input_active: json_sensitive_ctx,
        caller_taint_hint: head.caller_taint.join(json_taint),
    })
}

#[cfg(test)]
mod tests {
    use super::{classify_ipc_backend_error, map_backend_err_status};
    use daehan_core::BackendError;

    #[test]
    fn classify_ipc_backend_error_maps_daemon_unavailable_to_503() {
        for raw in [
            "DAEMON_UNAVAILABLE: daehand_offline: IPC ring '/run/daehan/ipc.ring' is not ready",
            "ERROR: daehand_offline: ring missing",
            "ERROR: daehand_starting: IPC ring is initializing (0 bytes)",
        ] {
            let err = classify_ipc_backend_error(raw);
            assert!(
                matches!(err, BackendError::BackendUnavailable(_)),
                "expected BackendUnavailable for '{raw}', got {err:?}"
            );
            assert_eq!(map_backend_err_status(&err).0, 503);
        }
    }
}
