// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust stdlib MCP JSON-RPC 2.0 stdio server (`daehanctl mcp-serve`) for Antigravity,
//! Claude Code, and Codex CLI (`0` external crates, `#![forbid(unsafe_code)]`, `0` shell).
//!
//! - Auto-detects both newline-delimited JSON-RPC (NDJSON) and LSP-style `Content-Length`
//!   framing on stdin, replying with matching framing on stdout.
//! - Strictly validates `--bridge-url` to loopback hosts (`127.0.0.1`, `localhost`, `[::1]`)
//!   so SSRF is structurally impossible.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use daehan_core::{json_escape_str, parse_json, JsonValue};

use crate::apps::saebyeok::{
    resolve_acp_bearer_token, scrub_token_secrets, GatewayProfile,
};

pub const DEFAULT_BRIDGE_URL: &str = "http://127.0.0.1:8080";
const MAX_MCP_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_MCP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    Ndjson,
    ContentLength,
}

/// Strictly validated loopback-only HTTP/1.1 client targeting `daehanctl serve-openai`.
#[derive(Debug, Clone)]
pub struct LocalBridgeClient {
    base_url: String,
    host_header: String,
    addr: SocketAddr,
    bearer_token: Option<String>,
    profile: GatewayProfile,
}

impl LocalBridgeClient {
    /// Parse and fail-closed validate a loopback-only `http://` bridge URL.
    pub fn from_url(raw_url: &str) -> Result<Self, String> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7F) {
            return Err("bridge URL must not be empty or contain whitespace/control chars".to_owned());
        }
        let rest = trimmed
            .strip_prefix("http://")
            .ok_or_else(|| format!("bridge URL must use http:// loopback scheme (got '{trimmed}')"))?;
        if rest.contains('@') || rest.contains('?') || rest.contains('#') {
            return Err(format!("bridge URL contains forbidden userinfo/query/fragment: '{trimmed}'"));
        }
        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if !path_part.is_empty() && path_part != "/" {
            return Err(format!("bridge URL must not contain a non-root path: '{trimmed}'"));
        }
        if authority.is_empty() {
            return Err("bridge URL missing host".to_owned());
        }

        let (host_str, port_str) = if let Some(after_bracket) = authority.strip_prefix('[') {
            let close_idx = after_bracket
                .find(']')
                .ok_or_else(|| format!("malformed IPv6 host in bridge URL: '{trimmed}'"))?;
            let host = &after_bracket[..close_idx];
            let rem = &after_bracket[close_idx + 1..];
            let port = match rem {
                "" => None,
                s if s.starts_with(':') => Some(&s[1..]),
                _ => return Err(format!("malformed port in bridge URL: '{trimmed}'")),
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
                    "SSRF guard: non-loopback bridge host '{other}' rejected (only 127.0.0.1, localhost, or ::1 allowed)"
                ));
            }
        };

        let port = match port_str {
            Some(p) => {
                let parsed = p
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port '{p}' in bridge URL"))?;
                if parsed == 0 {
                    return Err("bridge URL port must be >= 1".to_owned());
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
        Ok(Self {
            base_url,
            host_header,
            addr: SocketAddr::new(ip, port),
            bearer_token: None,
            profile: GatewayProfile::Desktop,
        })
    }

    #[must_use]
    pub fn with_bearer_token(mut self, token: Option<String>) -> Self {
        self.bearer_token = token;
        self
    }

    #[must_use]
    pub fn with_profile(mut self, profile: GatewayProfile) -> Self {
        self.profile = profile;
        self
    }

    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub(crate) fn request_json(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
        timeout: Duration,
    ) -> Result<(u16, String), String> {
        if !path.starts_with('/') || path.bytes().any(|b| b <= 0x20 || b == 0x7F) {
            return Err(format!("invalid HTTP path '{path}'"));
        }
        let mut stream = TcpStream::connect_timeout(&self.addr, Duration::from_secs(3))
            .map_err(|e| format!("failed to connect to local bridge {}: {e}", self.base_url))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

        let body_str = body.unwrap_or("");
        let auth_hdr = self
            .bearer_token
            .as_deref()
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let req = format!(
            "{method} {path} HTTP/1.1\r\n\
             Host: {}\r\n\
             {auth_hdr}\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body_str}",
            self.host_header,
            body_str.len()
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("HTTP write failed: {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("HTTP flush failed: {e}"))?;

        let mut raw = Vec::new();
        stream
            .take((MAX_HTTP_RESPONSE_BYTES + 1) as u64)
            .read_to_end(&mut raw)
            .map_err(|e| format!("HTTP read failed: {e}"))?;
        if raw.len() > MAX_HTTP_RESPONSE_BYTES {
            return Err("bridge HTTP response exceeded 8 MiB limit".to_owned());
        }

        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| "malformed HTTP response from bridge (missing header separator)".to_owned())?;
        let head_str = String::from_utf8_lossy(&raw[..sep]);
        let status = head_str
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| "malformed HTTP status line from bridge".to_owned())?;

        let is_chunked = head_str.lines().any(|l| {
            l.split_once(':').is_some_and(|(k, v)| {
                k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            })
        });
        let raw_body = &raw[sep + 4..];
        let body_bytes = if is_chunked {
            decode_chunked_body(raw_body)?
        } else {
            raw_body.to_vec()
        };
        let body_out = String::from_utf8_lossy(&body_bytes).into_owned();
        Ok((status, body_out))
    }
}

fn decode_chunked_body(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut saw_terminator = false;
    while pos < input.len() {
        let Some(rel_end) = input[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("malformed chunked response (missing chunk size CRLF)".to_owned());
        };
        let size_line = std::str::from_utf8(&input[pos..pos + rel_end])
            .map_err(|_| "invalid UTF-8 in chunk size".to_owned())?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() {
            return Err("empty chunk size".to_owned());
        }
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunk size '{size_hex}'"))?;
        pos = pos
            .checked_add(rel_end)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| "chunked response offset overflow".to_owned())?;
        if chunk_len == 0 {
            saw_terminator = true;
            break;
        }
        // GATE-06: Checked arithmetic + trailing CRLF validation prevents overflow/slice panic.
        let chunk_end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| "chunked response length overflow".to_owned())?;
        let next_pos = chunk_end
            .checked_add(2)
            .ok_or_else(|| "chunked response delimiter overflow".to_owned())?;
        if next_pos > input.len() {
            return Err("truncated chunked response body".to_owned());
        }
        if &input[chunk_end..next_pos] != b"\r\n" {
            return Err("malformed chunked response (missing trailing CRLF after chunk)".to_owned());
        }
        let new_total = out
            .len()
            .checked_add(chunk_len)
            .ok_or_else(|| "chunked response size overflow".to_owned())?;
        if new_total > MAX_HTTP_RESPONSE_BYTES {
            return Err("chunked HTTP response exceeded 8 MiB limit".to_owned());
        }
        out.extend_from_slice(&input[pos..chunk_end]);
        pos = next_pos;
    }
    if !saw_terminator {
        return Err("truncated chunked response (missing 0-length terminating chunk)".to_owned());
    }
    Ok(out)
}

fn read_mcp_message<R: BufRead>(reader: &mut R) -> Result<Option<(Framing, String)>, String> {
    let mut raw_buf = Vec::new();
    loop {
        raw_buf.clear();
        // GATE-13: Read raw bytes bounded to MAX_MCP_MESSAGE_BYTES + 1 BEFORE UTF-8
        // decoding so multi-byte UTF-8 (e.g. >8 KiB Korean NDJSON) is NEVER split at 8 KiB!
        let n = reader
            .by_ref()
            .take((MAX_MCP_MESSAGE_BYTES + 1) as u64)
            .read_until(b'\n', &mut raw_buf)
            .map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        if raw_buf.len() > MAX_MCP_MESSAGE_BYTES {
            return Err("MCP NDJSON message exceeds 4 MiB limit".to_owned());
        }
        let first_non_ws = raw_buf
            .iter()
            .copied()
            .find(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'));
        let Some(first_byte) = first_non_ws else {
            continue;
        };

        if first_byte == b'{' || first_byte == b'[' {
            if !raw_buf.ends_with(b"\n") {
                return Err(
                    "MCP NDJSON message missing trailing newline (truncated or EOF)".to_owned(),
                );
            }
            let text = String::from_utf8(std::mem::take(&mut raw_buf))
                .map_err(|_| "stdin read error: stream did not contain valid UTF-8".to_owned())?;
            return Ok(Some((Framing::Ndjson, text.trim().to_owned())));
        }

        // LSP-style Content-Length framing: enforce strict 8 KiB header-line cap & trailing newline.
        if raw_buf.len() > MAX_MCP_HEADER_LINE_BYTES {
            return Err("MCP framing header line exceeds 8 KiB limit".to_owned());
        }
        if !raw_buf.ends_with(b"\n") {
            return Err("MCP framing header line truncated before newline".to_owned());
        }
        let first_line = String::from_utf8(std::mem::take(&mut raw_buf))
            .map_err(|_| "MCP framing header is not valid UTF-8".to_owned())?;

        let mut content_length: Option<usize> = None;
        if let Some((k, v)) = first_line.trim().split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = Some(
                    v.trim()
                        .parse::<usize>()
                        .map_err(|_| format!("invalid Content-Length header: '{}'", first_line.trim()))?,
                );
            }
        }
        // Read remaining headers until blank line
        let mut hdr_count = 1usize;
        let mut hdr_buf = Vec::new();
        loop {
            hdr_buf.clear();
            let hn = reader
                .by_ref()
                .take((MAX_MCP_HEADER_LINE_BYTES + 1) as u64)
                .read_until(b'\n', &mut hdr_buf)
                .map_err(|e| format!("stdin header read error: {e}"))?;
            if hn == 0 {
                return Ok(None);
            }
            if hdr_buf.len() > MAX_MCP_HEADER_LINE_BYTES {
                return Err("MCP framing header line exceeds 8 KiB limit".to_owned());
            }
            if !hdr_buf.ends_with(b"\n") {
                return Err("MCP framing header truncated before newline".to_owned());
            }
            if hdr_buf == b"\r\n" || hdr_buf == b"\n" {
                break;
            }
            hdr_count += 1;
            if hdr_count > 32 {
                return Err("too many MCP framing headers".to_owned());
            }
            let line = String::from_utf8(std::mem::take(&mut hdr_buf))
                .map_err(|_| "MCP framing header is not valid UTF-8".to_owned())?;
            if let Some((k, v)) = line.trim().split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    if content_length.is_some() {
                        return Err("duplicate Content-Length header in MCP framing".to_owned());
                    }
                    content_length = Some(
                        v.trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid Content-Length header: '{}'", line.trim()))?,
                    );
                }
            }
        }
        let len = content_length.ok_or_else(|| "missing Content-Length header".to_owned())?;
        if len > MAX_MCP_MESSAGE_BYTES {
            return Err(format!("MCP Content-Length {len} exceeds 4 MiB limit"));
        }
        let mut body = vec![0u8; len];
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("unexpected EOF reading MCP Content-Length body: {e}"))?;
        let text = String::from_utf8(body)
            .map_err(|_| "MCP message body is not valid UTF-8".to_owned())?;
        return Ok(Some((Framing::ContentLength, text)));
    }
}

fn write_mcp_message<W: Write>(writer: &mut W, framing: Framing, payload: &str) -> Result<(), String> {
    match framing {
        Framing::Ndjson => {
            writer
                .write_all(payload.as_bytes())
                .and_then(|()| writer.write_all(b"\n"))
                .and_then(|()| writer.flush())
                .map_err(|e| format!("stdout write error: {e}"))
        }
        Framing::ContentLength => {
            let frame = format!("Content-Length: {}\r\n\r\n{}", payload.len(), payload);
            writer
                .write_all(frame.as_bytes())
                .and_then(|()| writer.flush())
                .map_err(|e| format!("stdout write error: {e}"))
        }
    }
}

fn jsonrpc_ok(id_json: &str, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"result\":{result_json}}}")
}

fn jsonrpc_err(id_json: &str, code: i32, message: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id_json},\"error\":{{\"code\":{code},\"message\":{}}}}}",
        json_escape_str(message)
    )
}

fn mcp_tool_result(text: &str, is_error: bool) -> String {
    let scrubbed = scrub_token_secrets(text);
    format!(
        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":{is_error}}}",
        json_escape_str(&scrubbed)
    )
}

fn tools_list_result_json(include_saebyeok_ros2_tool: bool) -> String {
    let base = r#"{"tools":[{"name":"daehan_status","description":"Query DAEHAN local gateway health, loaded models, and Solace safety FSM status.","inputSchema":{"type":"object","properties":{},"additionalProperties":false}},{"name":"daehan_infer","description":"Run non-streaming inference against the local DAEHAN OpenAI-compatible bridge.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"User prompt text"},"system":{"type":"string","description":"Optional system instruction"},"max_tokens":{"type":"integer","minimum":1,"maximum":16384,"default":256},"temperature":{"type":"number","minimum":0.0,"maximum":2.0,"default":0.0},"model":{"type":"string","description":"Optional model override"}},"required":["prompt"],"additionalProperties":false}},{"name":"daehan_solace_plan","description":"Generate a Solace desktop guidance or approval-gated action plan (fail-closed; defaults to GuideOnly).","inputSchema":{"type":"object","properties":{"goal":{"type":"string","description":"User goal description"},"mode":{"type":"string","enum":["GuideOnly","CoPilot","Autonomous"],"default":"GuideOnly"},"session_id":{"type":"string","default":"mcp-solace"},"motion_profile":{"type":"string","enum":["natural","fast","instant"],"default":"natural"},"monitors":{"type":"array","items":{"type":"object"}},"elements":{"type":"array","items":{"type":"object"}}},"required":["goal"],"additionalProperties":false}},{"name":"daehan_solace_cancel","description":"Preempt active Solace planning/actuation in <10 ms and emit ReleaseAll.","inputSchema":{"type":"object","properties":{"reason":{"type":"string","default":"mcp_cancel"}},"additionalProperties":false}},{"name":"daehan_solace_rollback","description":"Reset Solace FSM to Idle and dispatch ReleaseAll rollback hook.","inputSchema":{"type":"object","properties":{"session_id":{"type":"string","default":"mcp-solace"}},"additionalProperties":false}},{"name":"daehan_models_manage","description":"List, unload, or hot-swap models on the local DAEHAN bridge.","inputSchema":{"type":"object","properties":{"action":{"type":"string","enum":["list","unload","swap"]},"model_dir":{"type":"string","description":"Target model directory (required when action is swap)"}},"required":["action"],"additionalProperties":false}}"#;
    let ros2_suffix = if include_saebyeok_ros2_tool {
        r#",{"name":"daehan_ros2_state","description":"Read latest local ROS 2 telemetry snapshot (/v1/ros2/state, O_NOFOLLOW bounded reader; alias: saebyeok_ros2_state).","inputSchema":{"type":"object","properties":{},"additionalProperties":false}}"#
    } else {
        ""
    };
    format!(
        "{base}{ros2_suffix}{}]}}",
        crate::mcp_solace_tools::SOLACE_MCP_TOOLS_JSON_SUFFIX
    )
}

fn raw_or_string_json(body: &str) -> String {
    if parse_json(body).is_ok() {
        body.to_owned()
    } else {
        json_escape_str(body)
    }
}

fn exec_tool_call(
    bridge: &LocalBridgeClient,
    name: &str,
    args: Option<&JsonValue>,
) -> Result<(String, bool), String> {
    match name {
        "daehan_status" => {
            let health = match bridge.request_json("GET", "/v1/health", None, Duration::from_secs(5)) {
                Ok((code, body)) => format!("{{\"http_status\":{code},\"body\":{}}}", raw_or_string_json(&body)),
                Err(e) => format!("{{\"error\":{}}}", json_escape_str(&e)),
            };
            let models = match bridge.request_json("GET", "/v1/models", None, Duration::from_secs(5)) {
                Ok((code, body)) => format!("{{\"http_status\":{code},\"body\":{}}}", raw_or_string_json(&body)),
                Err(e) => format!("{{\"error\":{}}}", json_escape_str(&e)),
            };
            let solace = match bridge.request_json("GET", "/v1/solace/status", None, Duration::from_secs(5)) {
                Ok((code, body)) => format!("{{\"http_status\":{code},\"body\":{}}}", raw_or_string_json(&body)),
                Err(e) => format!("{{\"error\":{}}}", json_escape_str(&e)),
            };
            let combined = format!(
                "{{\"bridge_url\":{},\"health\":{health},\"models\":{models},\"solace\":{solace}}}",
                json_escape_str(bridge.base_url())
            );
            Ok((combined, false))
        }
        "daehan_ros2_state" | "saebyeok_ros2_state" => {
            match bridge.request_json("GET", "/v1/ros2/state", None, Duration::from_secs(5)) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "daehan_infer" => {
            let prompt = args
                .and_then(|a| a.get("prompt"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "daehan_infer requires non-empty 'prompt' string".to_owned())?;
            let system = args
                .and_then(|a| a.get("system"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty());
            let max_tokens = args
                .and_then(|a| a.get("max_tokens"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(256)
                .clamp(1, 16_384);
            let temperature = args
                .and_then(|a| a.get("temperature"))
                .and_then(JsonValue::as_f64)
                .unwrap_or(0.0);
            if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
                return Err("daehan_infer 'temperature' must be finite in 0.0..=2.0".to_owned());
            }
            let model_field = args
                .and_then(|a| a.get("model"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|m| format!("\"model\":{},", json_escape_str(m)))
                .unwrap_or_default();

            let mut msgs = Vec::new();
            if let Some(sys) = system {
                msgs.push(format!(
                    "{{\"role\":\"system\",\"content\":{}}}",
                    json_escape_str(sys)
                ));
            }
            msgs.push(format!(
                "{{\"role\":\"user\",\"content\":{}}}",
                json_escape_str(prompt)
            ));
            let payload = format!(
                "{{{model_field}\"messages\":[{}],\"max_tokens\":{max_tokens},\"temperature\":{temperature},\"stream\":false}}",
                msgs.join(",")
            );
            match bridge.request_json(
                "POST",
                "/v1/chat/completions",
                Some(&payload),
                Duration::from_secs(120),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "daehan_solace_plan" => {
            let goal = args
                .and_then(|a| a.get("goal"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "daehan_solace_plan requires non-empty 'goal' string".to_owned())?;
            let mode = args
                .and_then(|a| a.get("mode"))
                .and_then(JsonValue::as_str)
                .unwrap_or("GuideOnly");
            if !matches!(mode, "GuideOnly" | "CoPilot" | "Autonomous") {
                return Err(format!(
                    "daehan_solace_plan rejected invalid mode '{mode}' (expected GuideOnly|CoPilot|Autonomous)"
                ));
            }
            let motion_profile = args
                .and_then(|a| a.get("motion_profile"))
                .and_then(JsonValue::as_str)
                .unwrap_or("natural");
            if !matches!(motion_profile, "natural" | "fast" | "instant") {
                return Err(format!(
                    "daehan_solace_plan rejected invalid motion_profile '{motion_profile}'"
                ));
            }
            let session_id = args
                .and_then(|a| a.get("session_id"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp-solace");
            let mut fields = vec![
                format!("\"session_id\":{}", json_escape_str(session_id)),
                format!("\"goal\":{}", json_escape_str(goal)),
                format!("\"mode\":{}", json_escape_str(mode)),
                format!("\"motion_profile\":{}", json_escape_str(motion_profile)),
            ];
            if let Some(monitors) = args.and_then(|a| a.get("monitors")) {
                if !monitors.as_array().is_some() {
                    return Err("daehan_solace_plan 'monitors' must be an array".to_owned());
                }
                fields.push(format!("\"monitors\":{}", monitors.to_json_string()));
            }
            if let Some(elements) = args.and_then(|a| a.get("elements")) {
                if !elements.as_array().is_some() {
                    return Err("daehan_solace_plan 'elements' must be an array".to_owned());
                }
                fields.push(format!("\"elements\":{}", elements.to_json_string()));
            }
            let payload = format!("{{{}}}", fields.join(","));
            match bridge.request_json(
                "POST",
                "/v1/solace/plan",
                Some(&payload),
                Duration::from_secs(120),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "daehan_solace_cancel" => {
            let reason = args
                .and_then(|a| a.get("reason"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp_cancel");
            let payload = format!("{{\"reason\":{}}}", json_escape_str(reason));
            match bridge.request_json(
                "POST",
                "/v1/solace/cancel",
                Some(&payload),
                Duration::from_secs(5),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "daehan_solace_rollback" => {
            let session_id = args
                .and_then(|a| a.get("session_id"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp-solace");
            let payload = format!("{{\"session_id\":{}}}", json_escape_str(session_id));
            match bridge.request_json(
                "POST",
                "/v1/solace/rollback",
                Some(&payload),
                Duration::from_secs(5),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            }
        }
        "daehan_models_manage" => {
            let action = args
                .and_then(|a| a.get("action"))
                .and_then(JsonValue::as_str)
                .ok_or_else(|| "daehan_models_manage requires 'action' (list|unload|swap)".to_owned())?;
            match action {
                "list" => match bridge.request_json("GET", "/v1/models", None, Duration::from_secs(5)) {
                    Ok((code, body)) => Ok((body, code >= 400)),
                    Err(e) => Ok((e, true)),
                },
                "unload" => match bridge.request_json(
                    "POST",
                    "/v1/models/unload",
                    Some("{}"),
                    Duration::from_secs(30),
                ) {
                    Ok((code, body)) => Ok((body, code >= 400)),
                    Err(e) => Ok((e, true)),
                },
                "swap" => {
                    let model_dir = args
                        .and_then(|a| a.get("model_dir"))
                        .and_then(JsonValue::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            "daehan_models_manage action='swap' requires non-empty 'model_dir'".to_owned()
                        })?;
                    let payload = format!("{{\"model_dir\":{}}}", json_escape_str(model_dir));
                    match bridge.request_json(
                        "POST",
                        "/v1/models/load",
                        Some(&payload),
                        Duration::from_secs(240),
                    ) {
                        Ok((code, body)) => Ok((body, code >= 400)),
                        Err(e) => Ok((e, true)),
                    }
                }
                other => Err(format!(
                    "daehan_models_manage invalid action '{other}' (expected list|unload|swap)"
                )),
            }
        }
        other => {
            if let Some(res) = crate::mcp_solace_tools::try_exec_solace_mcp_tool(
                |method, path, body, timeout| bridge.request_json(method, path, body, timeout),
                other,
                args,
            ) {
                return res;
            }
            Err(format!("unknown MCP tool '{other}'"))
        }
    }
}

fn dispatch_jsonrpc_request(raw: &str, bridge: &LocalBridgeClient) -> Option<String> {
    let root = match parse_json(raw) {
        Ok(v) => v,
        Err(e) => return Some(jsonrpc_err("null", -32700, &format!("Parse error: {e}"))),
    };
    let id_opt = root.get("id").map(JsonValue::to_json_string);
    let method = match root.get("method").and_then(JsonValue::as_str) {
        Some(m) => m,
        None => {
            let id_json = id_opt.as_deref().unwrap_or("null");
            return Some(jsonrpc_err(id_json, -32600, "Invalid Request: missing method"));
        }
    };
    let params = root.get("params");

    // Notifications (no `id`) receive no response unless invalid.
    if method == "notifications/initialized" || method.starts_with("notifications/") {
        if let Some(id_json) = id_opt {
            return Some(jsonrpc_ok(&id_json, "{}"));
        }
        return None;
    }

    let id_json = id_opt.as_deref().unwrap_or("null");
    let response = match method {
        "initialize" => jsonrpc_ok(
            id_json,
            &format!(
                "{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"daehanctl\",\"version\":\"{}\"}}}}",
                env!("CARGO_PKG_VERSION")
            ),
        ),
        "ping" => jsonrpc_ok(id_json, "{}"),
        "tools/list" => {
            let include_ros2 = bridge.profile.is_saebyeok()
                || bridge.bearer_token.is_some()
                || std::env::var_os("DAEHAN_ROS2_STATE_FILE").is_some_and(|v| !v.is_empty())
                || std::env::var_os("SAEBYEOK_ROS2_STATE_FILE").is_some_and(|v| !v.is_empty());
            jsonrpc_ok(id_json, &tools_list_result_json(include_ros2))
        }
        "tools/call" => {
            let tool_name = match params.and_then(|p| p.get("name")).and_then(JsonValue::as_str) {
                Some(n) => n,
                None => return Some(jsonrpc_err(id_json, -32602, "tools/call missing params.name")),
            };
            let tool_args = params.and_then(|p| p.get("arguments"));
            match exec_tool_call(bridge, tool_name, tool_args) {
                Ok((text, is_error)) => jsonrpc_ok(id_json, &mcp_tool_result(&text, is_error)),
                Err(msg) => jsonrpc_err(id_json, -32602, &msg),
            }
        }
        _ => jsonrpc_err(id_json, -32601, &format!("Method not found: {method}")),
    };
    Some(response)
}

pub fn run_mcp_stdio_loop<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    bridge: &LocalBridgeClient,
) -> Result<(), String> {
    while let Some((framing, body)) = read_mcp_message(reader)? {
        if let Some(reply) = dispatch_jsonrpc_request(&body, bridge) {
            write_mcp_message(writer, framing, &reply)?;
        }
    }
    Ok(())
}

/// Entrypoint for `daehanctl mcp-serve [--bridge-url http://127.0.0.1:8080] [--profile desktop|saebyeok] [--token-file <0600 PATH>]`.
pub fn cmd_mcp_serve(args: &[String]) -> Result<(), String> {
    let mut bridge_url = DEFAULT_BRIDGE_URL.to_owned();
    let mut profile = GatewayProfile::Desktop;
    let mut token_file: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bridge-url" | "--endpoint" => {
                i += 1;
                bridge_url = args
                    .get(i)
                    .ok_or("--bridge-url requires an http://127.0.0.1:<port> URL")?
                    .clone();
            }
            "--profile" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--profile requires 'desktop' or 'saebyeok'")?;
                profile = GatewayProfile::parse_str(v)?;
            }
            "--token-file" => {
                i += 1;
                token_file = Some(PathBuf::from(
                    args.get(i)
                        .ok_or("--token-file requires a 0600 token file path")?,
                ));
            }
            "--token" | "--api-key" => {
                return Err(
                    "plaintext token flag on CLI argv is forbidden; use --token-file <0600 PATH>"
                        .to_owned(),
                );
            }
            "--help" | "-h" => {
                println!(
                    "Usage: daehanctl mcp-serve [--bridge-url {DEFAULT_BRIDGE_URL}] [--profile desktop|saebyeok] [--token-file <0600 PATH>]\n\
                     Pure-Rust MCP JSON-RPC 2.0 stdio server exposing local DAEHAN & ROS 2 tools."
                );
                return Ok(());
            }
            other => return Err(format!("unknown mcp-serve option '{other}'")),
        }
        i += 1;
    }

    let token = if let Some(ref tf) = token_file {
        resolve_acp_bearer_token(Some(tf.as_path()))?
    } else if profile.is_saebyeok() {
        resolve_acp_bearer_token(None)?
    } else {
        None
    };
    let bridge = LocalBridgeClient::from_url(&bridge_url)?
        .with_profile(profile)
        .with_bearer_token(token);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    run_mcp_stdio_loop(&mut reader, &mut writer, &bridge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn bridge_url_enforces_strict_loopback_ssrf_guard() {
        assert!(LocalBridgeClient::from_url("http://127.0.0.1:8080").is_ok());
        assert!(LocalBridgeClient::from_url("http://localhost:8088/").is_ok());
        assert!(LocalBridgeClient::from_url("http://[::1]:8080").is_ok());

        assert!(LocalBridgeClient::from_url("http://169.254.169.254/latest").is_err());
        assert!(LocalBridgeClient::from_url("http://192.168.1.10:8080").is_err());
        assert!(LocalBridgeClient::from_url("http://example.com:8080").is_err());
        assert!(LocalBridgeClient::from_url("https://127.0.0.1:8080").is_err());
        assert!(LocalBridgeClient::from_url("http://127.0.0.1@evil.com:8080").is_err());
    }

    #[test]
    fn mcp_stdio_handles_ndjson_and_content_length_framing() {
        let bridge = LocalBridgeClient::from_url("http://127.0.0.1:1").unwrap();
        // NDJSON initialize + notification + tools/list + ping
        let ndjson_in = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":\"p1\",\"method\":\"ping\"}\n"
        );
        let mut r = BufReader::new(Cursor::new(ndjson_in.as_bytes()));
        let mut out = Vec::new();
        run_mcp_stdio_loop(&mut r, &mut out, &bridge).expect("ndjson loop");
        let out_str = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 3, "notification must not emit a response: {out_str}");
        let v1 = parse_json(lines[0]).unwrap();
        assert_eq!(
            v1.get("result")
                .and_then(|r| r.get("protocolVersion"))
                .and_then(JsonValue::as_str),
            Some("2024-11-05")
        );
        let v2 = parse_json(lines[1]).unwrap();
        assert_eq!(
            v2.get("result")
                .and_then(|r| r.get("tools"))
                .and_then(JsonValue::as_array)
                .map(|a| a.len()),
            Some(10)
        );

        // Content-Length framing
        let body = r#"{"jsonrpc":"2.0","id":7,"method":"initialize","params":{}}"#;
        let framed = format!("Content-Length: {}\r\n\r\n{}", body.len(), body);
        let mut r2 = BufReader::new(Cursor::new(framed.as_bytes()));
        let mut out2 = Vec::new();
        run_mcp_stdio_loop(&mut r2, &mut out2, &bridge).expect("content-length loop");
        let out2_str = String::from_utf8(out2).unwrap();
        assert!(out2_str.starts_with("Content-Length: "), "expected Content-Length reply: {out2_str}");
        let (_, json_part) = out2_str.split_once("\r\n\r\n").unwrap();
        let parsed = parse_json(json_part).unwrap();
        assert_eq!(parsed.get("id").and_then(JsonValue::as_u64), Some(7));
    }

    #[test]
    fn solace_plan_and_models_manage_fail_closed_on_invalid_args() {
        let bridge = LocalBridgeClient::from_url("http://127.0.0.1:1").unwrap();
        let bad_mode = parse_json(r#"{"goal":"test","mode":"UnsafeMode"}"#).unwrap();
        assert!(exec_tool_call(&bridge, "daehan_solace_plan", Some(&bad_mode)).is_err());

        let missing_dir = parse_json(r#"{"action":"swap"}"#).unwrap();
        assert!(exec_tool_call(&bridge, "daehan_models_manage", Some(&missing_dir)).is_err());
    }

    #[test]
    fn gate06_decode_chunked_body_rejects_usize_overflow_and_bad_crlf() {
        // Crafted usize::MAX / fffffffffffffffe overflow payload must return Err (NEVER panic!)
        let max_hex = format!("{:x}\r\nabcd\r\n0\r\n\r\n", usize::MAX);
        assert!(decode_chunked_body(max_hex.as_bytes()).is_err());
        let near_max = format!("{:x}\r\nabcd\r\n0\r\n\r\n", usize::MAX - 1);
        assert!(decode_chunked_body(near_max.as_bytes()).is_err());
        let wrap_case = format!("{:x}\r\nabcd\r\n0\r\n\r\n", usize::MAX - 10);
        assert!(decode_chunked_body(wrap_case.as_bytes()).is_err());

        // Missing trailing CRLF after chunk payload must fail closed
        assert!(decode_chunked_body(b"4\r\nabcdXX0\r\n\r\n").is_err());
        // Missing 0-length terminating chunk must fail closed
        assert!(decode_chunked_body(b"4\r\nabcd\r\n").is_err());
        // Valid chunked response decodes cleanly
        assert_eq!(
            decode_chunked_body(b"5\r\nHello\r\n6\r\n World\r\n0\r\n\r\n").unwrap(),
            b"Hello World"
        );
    }

    #[test]
    fn gate13_large_korean_utf8_ndjson_over_8kib_succeeds_and_truncated_rejected() {
        // Construct >13 KiB valid Korean NDJSON whose 3-byte Hangul char straddles byte 8192/8193!
        let kr_chunk = "대한뇌형운영체제링버퍼트랜잭션검증";
        let repeated = kr_chunk.repeat(260); // > 13,000 bytes
        let ndjson = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":42,\"method\":\"initialize\",\"params\":{{\"note\":{}}}}}\n",
            json_escape_str(&repeated)
        );
        assert!(ndjson.len() > 12_000, "test payload must exceed 8 KiB");

        let mut reader = BufReader::new(Cursor::new(ndjson.as_bytes()));
        let (framing, body) = read_mcp_message(&mut reader)
            .expect("read >8 KiB Korean NDJSON must succeed")
            .expect("some msg");
        assert_eq!(framing, Framing::Ndjson);
        let parsed = parse_json(&body).expect("valid JSON");
        assert_eq!(parsed.get("id").and_then(JsonValue::as_u64), Some(42));

        // Missing trailing newline at EOF MUST be rejected
        let no_nl = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let mut r_bad = BufReader::new(Cursor::new(no_nl.as_bytes()));
        assert!(read_mcp_message(&mut r_bad).is_err());
    }

    #[test]
    fn fuzz_decode_chunked_body_and_read_mcp_message_xorshift64_1500_iters() {
        let mut state: u64 = 0xC401_F022_7711_3344;
        let mut next_u64 = || -> u64 {
            let mut x = state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state = x;
            x
        };

        for iter in 0..1_500usize {
            let len = (next_u64() as usize) % 256;
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = (next_u64() & 0xFF) as u8;
            }
            if iter % 3 == 0 && len >= 6 {
                // Inject hex digits + CRLF to explore chunked parser paths deeply
                buf[0] = b'f';
                buf[1] = b'f';
                buf[2] = b'\r';
                buf[3] = b'\n';
            } else if iter % 3 == 1 && !buf.is_empty() {
                buf[0] = b'{';
                if let Some(last) = buf.last_mut() {
                    *last = b'\n';
                }
            }
            let _ = decode_chunked_body(&buf);
            let mut r = BufReader::new(Cursor::new(&buf));
            let _ = read_mcp_message(&mut r);
        }
    }
}
