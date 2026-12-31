// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wire protocol codecs, SSRF-guarded loopback endpoint validation, prompt content block
//! translation, and cancellable framing readers for `daehanctl acp` (`ACP v1`,
//! `#![forbid(unsafe_code)]`, `0` external crates).

use std::env;
use std::io::{self, BufRead};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use daehan_core::{json_escape_str, JsonValue};

use super::model_pin::SAEBYEOK_CANONICAL_MODEL_ALIAS;
use super::token_store::load_bearer_token_file_strict;

/// Canonical CLI `--version` banner satisfying ACP `>= 2.0.14` semver probes.
pub const ACP_CLI_VERSION_BANNER: &str = "daehan-saebyeok 2.1.0 (daehanctl, acp-1)";
/// Canonical semantic version reported in ACP `initialize.agentInfo.version`.
pub const ACP_AGENT_VERSION: &str = "2.1.0";
/// Canonical machine identifier reported in ACP `initialize.agentInfo.name`.
pub const ACP_AGENT_NAME: &str = "daehan-saebyeok";
/// Human-readable brand title reported in ACP `initialize.agentInfo.title`.
pub const BRAND_DISPLAY_NAME: &str = "DAEHAN-SAEBYEOK";
/// Default loopback gateway endpoint used by `daehanctl acp`.
pub const DEFAULT_ACP_ENDPOINT: &str = "http://127.0.0.1:8080";
/// Default resident model alias advertised by `daehanctl acp`.
pub const DEFAULT_RESIDENT_MODEL_ID: &str = SAEBYEOK_CANONICAL_MODEL_ALIAS;
/// Hard upper bound on a single inbound ACP NDJSON line (`16 MiB` for base64 VLM images).
pub const MAX_ACP_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Validated configuration for `daehanctl acp`.
#[derive(Debug, Clone)]
pub struct AcpConfig {
    pub endpoint_url: String,
    pub host_header: String,
    pub gateway_addr: SocketAddr,
    pub default_model: String,
    pub bearer_token: Option<String>,
}

impl AcpConfig {
    /// Parse and fail-closed validate a loopback-only HTTP gateway URL (`127.0.0.1`, `localhost`, `[::1]`).
    pub fn from_endpoint(
        raw_url: &str,
        default_model: String,
        bearer_token: Option<String>,
    ) -> Result<Self, String> {
        let (endpoint_url, host_header, gateway_addr) = parse_loopback_http_endpoint(raw_url)?;
        let model = if default_model.trim().is_empty() {
            DEFAULT_RESIDENT_MODEL_ID.to_owned()
        } else {
            default_model.trim().to_owned()
        };
        Ok(Self {
            endpoint_url,
            host_header,
            gateway_addr,
            default_model: model,
            bearer_token,
        })
    }
}

/// Fail-closed loopback-only HTTP endpoint parser preventing SSRF.
pub(crate) fn parse_loopback_http_endpoint(
    raw_url: &str,
) -> Result<(String, String, SocketAddr), String> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err("endpoint URL must not be empty or contain control characters".to_owned());
    }
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("endpoint URL must use http:// loopback scheme (got '{trimmed}')"))?;
    if rest.contains('@') || rest.contains('?') || rest.contains('#') {
        return Err(format!(
            "endpoint URL contains forbidden userinfo/query/fragment: '{trimmed}'"
        ));
    }
    let (authority, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if !path_part.is_empty() && path_part != "/" {
        return Err(format!(
            "endpoint URL must not include a non-root path: '{trimmed}'"
        ));
    }
    if authority.is_empty() {
        return Err("endpoint URL missing host".to_owned());
    }
    let (host_str, port_str) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let close_idx = after_bracket
            .find(']')
            .ok_or_else(|| format!("malformed IPv6 host in endpoint URL: '{trimmed}'"))?;
        let host = &after_bracket[..close_idx];
        let rem = &after_bracket[close_idx + 1..];
        let port = match rem {
            "" => None,
            s if s.starts_with(':') => Some(&s[1..]),
            _ => return Err(format!("malformed port in endpoint URL: '{trimmed}'")),
        };
        (host, port)
    } else if let Some((h, p)) = authority.split_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };

    let ip = match host_str.to_ascii_lowercase().as_str() {
        "127.0.0.1" | "localhost" => IpAddr::V4(Ipv4Addr::LOCALHOST),
        "::1" => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => {
            return Err(format!(
                "SSRF guard: non-loopback endpoint host '{other}' rejected (only 127.0.0.1, localhost, ::1 allowed)"
            ));
        }
    };
    let port = match port_str {
        Some(p) => {
            let parsed = p
                .parse::<u16>()
                .map_err(|_| format!("invalid port '{p}' in endpoint URL"))?;
            if parsed == 0 {
                return Err("endpoint URL port must be >= 1".to_owned());
            }
            parsed
        }
        None => 80,
    };
    let host_header = if ip.is_ipv6() {
        format!("[::1]:{port}")
    } else {
        format!("127.0.0.1:{port}")
    };
    let base_url = format!("http://{host_header}");
    Ok((base_url, host_header, SocketAddr::new(ip, port)))
}

fn sanitize_env_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn default_acp_token_candidates() -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(4);
    if let Some(xdg_state) = env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
        out.push(PathBuf::from(&xdg_state).join("daehan").join("acp_token"));
        out.push(PathBuf::from(xdg_state).join("saebyeok").join("acp_token"));
    }
    if let Some(home) = env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .filter(|v| !v.is_empty())
    {
        let h = PathBuf::from(home);
        out.push(h.join(".local").join("state").join("daehan").join("acp_token"));
        out.push(h.join(".local").join("state").join("saebyeok").join("acp_token"));
        if let Some(xdg_cfg) = env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            out.push(PathBuf::from(xdg_cfg).join("saebyeok").join("acp_token"));
        }
        out.push(h.join(".config").join("saebyeok").join("acp_token"));
    }
    out
}

/// Resolve Bearer token without exposing secrets on CLI `argv`.
pub fn resolve_acp_bearer_token(explicit_token_file: Option<&Path>) -> Result<Option<String>, String> {
    if let Some(path) = explicit_token_file {
        return Ok(Some(load_bearer_token_file_strict(path)?));
    }
    for key in ["DAEHAN_API_KEY", "SAEBYEOK_API_KEY", "OPENAI_API_KEY"] {
        if let Ok(val) = env::var(key) {
            if let Some(tok) = sanitize_env_token(&val) {
                return Ok(Some(tok));
            }
        }
    }
    for cand in default_acp_token_candidates() {
        if cand.exists() {
            return Ok(Some(load_bearer_token_file_strict(&cand)?));
        }
    }
    Ok(None)
}

#[must_use]
pub(crate) fn jsonrpc_ok(id_json: &str, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"result\":{result_json}}}")
}

#[must_use]
pub(crate) fn jsonrpc_err(id_json: &str, code: i32, message: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"error\":{{\"code\":{code},\"message\":{}}}}}",
        json_escape_str(message)
    )
}

/// Build canonical ACP v1 `initialize` result payload (`protocolVersion: 1` integer).
#[must_use]
pub fn build_initialize_result_json() -> String {
    format!(
        "{{\"protocolVersion\":1,\
          \"agentCapabilities\":{{\"loadSession\":false,\"promptCapabilities\":{{\"image\":true,\"embeddedContext\":true}}}},\
          \"agentInfo\":{{\"name\":{},\"title\":{},\"version\":{}}}}}",
        json_escape_str(ACP_AGENT_NAME),
        json_escape_str(BRAND_DISPLAY_NAME),
        json_escape_str(ACP_AGENT_VERSION),
    )
}

#[must_use]
pub(crate) fn build_session_new_result_json(
    session_id: &str,
    current_model: &str,
    extra_models: &[String],
) -> String {
    let mut model_entries = Vec::new();
    let mut seen = Vec::new();

    let push_entry = |id: &str, entries: &mut Vec<String>, seen_ids: &mut Vec<String>| {
        if seen_ids.iter().any(|s| s == id) {
            return;
        }
        seen_ids.push(id.to_owned());
        let display_name = if id == DEFAULT_RESIDENT_MODEL_ID {
            BRAND_DISPLAY_NAME.to_owned()
        } else {
            format!("{BRAND_DISPLAY_NAME} - {id}")
        };
        entries.push(format!(
            "{{\"modelId\":{},\"name\":{},\"description\":{}}}",
            json_escape_str(id),
            json_escape_str(&display_name),
            json_escape_str("Local resident DAEHAN-SAEBYEOK inference engine (0-Cloud Loopback)")
        ));
    };

    push_entry(current_model, &mut model_entries, &mut seen);
    push_entry(DEFAULT_RESIDENT_MODEL_ID, &mut model_entries, &mut seen);
    for m in extra_models {
        push_entry(m, &mut model_entries, &mut seen);
    }

    format!(
        "{{\"sessionId\":{},\"models\":{{\"currentModelId\":{},\"availableModels\":[{}]}}}}",
        json_escape_str(session_id),
        json_escape_str(current_model),
        model_entries.join(",")
    )
}

/// Convert ACP `session/prompt` content blocks into an OpenAI `/v1/chat/completions` `content` JSON value.
pub fn convert_acp_prompt_blocks_to_openai_content(prompt_val: &JsonValue) -> Result<String, String> {
    if let Some(s) = prompt_val.as_str() {
        if s.trim().is_empty() {
            return Err("session/prompt text must not be empty".to_owned());
        }
        return Ok(json_escape_str(s));
    }
    let blocks = prompt_val
        .as_array()
        .ok_or_else(|| "session/prompt 'prompt' must be an array of content blocks".to_owned())?;
    if blocks.is_empty() {
        return Err("session/prompt 'prompt' array must not be empty".to_owned());
    }

    let mut text_segments = Vec::new();
    let mut parts_json = Vec::new();
    let mut has_image = false;

    for (idx, blk) in blocks.iter().enumerate() {
        let btype = blk.get("type").and_then(JsonValue::as_str).unwrap_or("text");
        match btype {
            "text" => {
                if let Some(t) = blk.get("text").and_then(JsonValue::as_str) {
                    if !t.is_empty() {
                        text_segments.push(t.to_owned());
                        parts_json.push(format!("{{\"type\":\"text\",\"text\":{}}}", json_escape_str(t)));
                    }
                }
            }
            "resource" => {
                if let Some(res) = blk.get("resource") {
                    let uri = res.get("uri").and_then(JsonValue::as_str).unwrap_or("");
                    if let Some(txt) = res.get("text").and_then(JsonValue::as_str) {
                        let formatted = if uri.is_empty() {
                            txt.to_owned()
                        } else {
                            format!("[Context: {uri}]\n{txt}")
                        };
                        text_segments.push(formatted.clone());
                        parts_json.push(format!("{{\"type\":\"text\",\"text\":{}}}", json_escape_str(&formatted)));
                    } else if let (Some(blob), Some(mime)) = (
                        res.get("blob").and_then(JsonValue::as_str),
                        res.get("mimeType").and_then(JsonValue::as_str),
                    ) {
                        if mime.starts_with("image/") {
                            has_image = true;
                            let data_uri = format!("data:{};base64,{}", mime.trim(), blob.trim());
                            parts_json.push(format!(
                                "{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}}",
                                json_escape_str(&data_uri)
                            ));
                        }
                    }
                }
            }
            "resource_link" => {
                let uri = blk.get("uri").and_then(JsonValue::as_str).unwrap_or("");
                let name = blk.get("name").and_then(JsonValue::as_str).unwrap_or(uri);
                if !uri.is_empty() {
                    let note = format!("[Referenced resource: {name} ({uri})]");
                    text_segments.push(note.clone());
                    parts_json.push(format!("{{\"type\":\"text\",\"text\":{}}}", json_escape_str(&note)));
                }
            }
            "image" => {
                has_image = true;
                let url = if let Some(uri) = blk
                    .get("uri")
                    .and_then(JsonValue::as_str)
                    .filter(|s| s.starts_with("data:") || s.starts_with("sensory://"))
                {
                    uri.to_owned()
                } else {
                    let data = blk
                        .get("data")
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| format!("session/prompt image block[{idx}] missing base64 'data'"))?;
                    let mime = blk
                        .get("mimeType")
                        .or_else(|| blk.get("media_type"))
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("image/png");
                    format!("data:{};base64,{}", mime.trim(), data.trim())
                };
                parts_json.push(format!(
                    "{{\"type\":\"image_url\",\"image_url\":{{\"url\":{}}}}}",
                    json_escape_str(&url)
                ));
            }
            other => {
                return Err(format!("unsupported ACP prompt block type '{other}' at index {idx}"));
            }
        }
    }

    if parts_json.is_empty() {
        return Err("session/prompt contained no usable text or image blocks".to_owned());
    }
    if !has_image {
        Ok(json_escape_str(&text_segments.join("\n")))
    } else {
        Ok(format!("[{}]", parts_json.join(",")))
    }
}

/// Read a single bounded UTF-8 NDJSON line (`<= max_bytes`) without tearing multi-byte sequences.
pub(crate) fn read_bounded_utf8_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<Result<String, String>>, String> {
    let mut buf = Vec::new();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|e| format!("ACP stdin read failed: {e}"))?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take_len = nl_pos + 1;
            if buf.len().saturating_add(take_len) > max_bytes {
                reader.consume(take_len);
                return Ok(Some(Err(format!("ACP NDJSON line exceeds {max_bytes}-byte limit"))));
            }
            buf.extend_from_slice(&available[..take_len]);
            reader.consume(take_len);
            break;
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            loop {
                let rem = reader
                    .fill_buf()
                    .map_err(|e| format!("ACP stdin drain failed: {e}"))?;
                if rem.is_empty() {
                    break;
                }
                if let Some(pos) = rem.iter().position(|&b| b == b'\n') {
                    reader.consume(pos + 1);
                    break;
                }
                let n = rem.len();
                reader.consume(n);
            }
            return Ok(Some(Err(format!("ACP NDJSON line exceeds {max_bytes}-byte limit"))));
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }

    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    match String::from_utf8(buf) {
        Ok(s) => Ok(Some(Ok(s))),
        Err(_) => Ok(Some(Err("ACP NDJSON line is not valid UTF-8".to_owned()))),
    }
}

pub(crate) enum SocketLineOutcome {
    Line(String),
    Eof,
    Cancelled,
}

/// Cancellable socket line reader waking within `<= 25 ms` on `session/cancel`.
pub(crate) fn read_cancellable_socket_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    cancel_flag: &AtomicBool,
    idle_timeout: Duration,
) -> Result<SocketLineOutcome, String> {
    let mut buf = Vec::new();
    let mut last_activity = Instant::now();
    loop {
        if cancel_flag.load(Ordering::Acquire) {
            return Ok(SocketLineOutcome::Cancelled);
        }
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok(SocketLineOutcome::Cancelled);
                }
                if last_activity.elapsed() >= idle_timeout {
                    return Err(format!(
                        "gateway HTTP/SSE read timed out after {} s",
                        idle_timeout.as_secs()
                    ));
                }
                continue;
            }
            Err(e) => {
                if cancel_flag.load(Ordering::Acquire) {
                    return Ok(SocketLineOutcome::Cancelled);
                }
                return Err(format!("gateway socket read failed: {e}"));
            }
        };
        if available.is_empty() {
            if cancel_flag.load(Ordering::Acquire) {
                return Ok(SocketLineOutcome::Cancelled);
            }
            if buf.is_empty() {
                return Ok(SocketLineOutcome::Eof);
            }
            break;
        }
        last_activity = Instant::now();
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let take_len = nl_pos + 1;
            if buf.len().saturating_add(take_len) > max_bytes {
                reader.consume(take_len);
                return Err(format!("gateway line exceeds {max_bytes}-byte limit"));
            }
            buf.extend_from_slice(&available[..take_len]);
            reader.consume(take_len);
            break;
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            return Err(format!("gateway line exceeds {max_bytes}-byte limit"));
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }

    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(SocketLineOutcome::Line)
        .map_err(|_| "gateway line is not valid UTF-8".to_owned())
}
