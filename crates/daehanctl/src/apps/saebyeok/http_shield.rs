// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Always-on Pre-Body HTTP/1.1 security shield (`#![forbid(unsafe_code)]`, `0` external crates).
//!
//! Runs across ALL security profiles (`desktop` and `saebyeok`) BEFORE reading a single byte of
//! the HTTP request body:
//! 1. `Transfer-Encoding` header present -> `411 Length Required`
//! 2. Untrusted `Host` header (allows `127.0.0.0/8`, `localhost`, `[::1]` with optional `:port`,
//!    plus explicit `--allow-host`) -> `421 Misdirected Request`
//! 3. Cross-origin `Origin` (non-loopback unless explicitly allowed) or
//!    `Sec-Fetch-Site: cross-site` / `same-site` -> `403 Forbidden`
//! 4. Query secrets (`?api_key=`, `?token=`, `?access_token=`, `?key=`) -> `400 Bad Request`
//!    with ZERO secret echo in the error response.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use super::token_store::{ScopeMask, SCOPE_ADMIN, SCOPE_INFER, SCOPE_READ};

/// Borrowed HTTP/1.1 request head fields inspected prior to reading any body bytes.
#[derive(Debug, Clone, Copy)]
pub struct PreBodyHead<'a> {
    pub raw_query: Option<&'a str>,
    pub has_transfer_encoding: bool,
    pub host: Option<&'a str>,
    pub origin: Option<&'a str>,
    pub sec_fetch_site: Option<&'a str>,
}

/// Deterministic HTTP rejection emitted by [`evaluate_pre_body_shield`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShieldRejection {
    pub status_code: u16,
    pub status_text: &'static str,
    pub json_body: String,
}

/// Validates that `bind_addr` resolves strictly to a loopback IP (`127.0.0.0/8` or `::1`),
/// rejecting `0.0.0.0`, `[::]`, LAN, and external interfaces fail-closed.
pub fn validate_loopback_bind_addr(bind_addr: &str) -> Result<SocketAddr, String> {
    let trimmed = bind_addr.trim();
    if trimmed.is_empty() {
        return Err("bind address must not be empty".to_owned());
    }
    if let Some(port_str) = trimmed.strip_prefix("localhost:") {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port in loopback bind address '{trimmed}'"))?;
        return Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port));
    }
    let addr: SocketAddr = trimmed.parse().map_err(|_| {
        format!(
            "invalid loopback bind address '{trimmed}' (expected 127.0.0.1:<port> or [::1]:<port>)"
        )
    })?;
    if !addr.ip().is_loopback() {
        return Err(format!(
            "non-loopback bind address '{}' rejected fail-closed (only loopback 127.0.0.1 or [::1] allowed)",
            addr.ip()
        ));
    }
    Ok(addr)
}

/// Check whether `authority` (`host` or `host:port`) is loopback (`127.0.0.0/8`, `localhost`,
/// `[::1]`) or matches an explicit `--allow-host` entry.
#[must_use]
pub fn is_allowed_host_authority(authority: &str, allowed_hosts: &[String]) -> bool {
    let trimmed = authority.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7F || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#'))
    {
        return false;
    }
    if allowed_hosts
        .iter()
        .any(|h| h.trim().eq_ignore_ascii_case(trimmed))
    {
        return true;
    }
    if let Some(after_bracket) = trimmed.strip_prefix('[') {
        let Some(close_idx) = after_bracket.find(']') else {
            return false;
        };
        let host_part = &after_bracket[..close_idx];
        let rem = &after_bracket[close_idx + 1..];
        if !rem.is_empty() {
            let Some(port_str) = rem.strip_prefix(':') else {
                return false;
            };
            let Ok(port) = port_str.parse::<u16>() else {
                return false;
            };
            if port == 0 {
                return false;
            }
        }
        return host_part
            .parse::<Ipv6Addr>()
            .is_ok_and(|ipv6| ipv6.is_loopback());
    }

    let (host_part, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };
    if host_part.is_empty() || host_part.contains(':') {
        return false;
    }
    if let Some(port_str) = port_opt {
        let Ok(port) = port_str.parse::<u16>() else {
            return false;
        };
        if port == 0 {
            return false;
        }
    }
    if host_part.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ipv4) = host_part.parse::<Ipv4Addr>() {
        return ipv4.is_loopback();
    }
    allowed_hosts
        .iter()
        .any(|h| h.trim().eq_ignore_ascii_case(host_part))
}

/// Verify an HTTP `Host` header against loopback + explicit `--allow-host` entries.
#[must_use]
pub fn is_allowed_host_header(raw_host: Option<&str>, allowed_hosts: &[String]) -> bool {
    raw_host.is_some_and(|h| is_allowed_host_authority(h, allowed_hosts))
}

/// Verify an HTTP `Origin` header (`http://` or `https://` scheme + allowed authority only).
#[must_use]
pub fn is_allowed_origin_header(raw_origin: &str, allowed_hosts: &[String]) -> bool {
    let trimmed = raw_origin.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("null")
        || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7F)
    {
        return false;
    }
    let Some(authority) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    is_allowed_host_authority(authority, allowed_hosts)
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_query_key(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (
                decode_hex_nibble(bytes[i + 1]),
                decode_hex_nibble(bytes[i + 2]),
            ) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).trim().to_ascii_lowercase()
}

/// Detect forbidden credential query keys (`api_key`, `token`, `access_token`, `key`),
/// splitting on both `&` and `;` and percent-decoding (`%XX`) keys before lowercasing.
#[must_use]
pub fn query_contains_forbidden_secret_param(query: &str) -> bool {
    query.split(['&', ';']).any(|pair| {
        let raw_key = pair.split('=').next().unwrap_or("").trim();
        let decoded_key = percent_decode_query_key(raw_key);
        matches!(
            decoded_key.as_str(),
            "api_key" | "token" | "access_token" | "key"
        )
    })
}

/// Evaluate all 4 always-on Pre-Body shield stages prior to reading any request body bytes.
pub fn evaluate_pre_body_shield(
    head: &PreBodyHead<'_>,
    allowed_hosts: &[String],
) -> Result<(), ShieldRejection> {
    if head.has_transfer_encoding {
        return Err(ShieldRejection {
            status_code: 411,
            status_text: "Length Required",
            json_body: "{\"error\":{\"code\":\"transfer_encoding_rejected\",\"message\":\"Transfer-Encoding is forbidden; explicit Content-Length required\"}}".to_owned(),
        });
    }
    if !is_allowed_host_header(head.host, allowed_hosts) {
        return Err(ShieldRejection {
            status_code: 421,
            status_text: "Misdirected Request",
            json_body: "{\"error\":{\"code\":\"misdirected_host\",\"message\":\"Host header rejected: only loopback or allowed hosts permitted\"}}".to_owned(),
        });
    }
    if head.sec_fetch_site.is_some_and(|s| {
        s.eq_ignore_ascii_case("cross-site") || s.eq_ignore_ascii_case("same-site")
    }) {
        return Err(ShieldRejection {
            status_code: 403,
            status_text: "Forbidden",
            json_body: "{\"error\":{\"code\":\"cross_origin_rejected\",\"message\":\"cross-origin browser fetch blocked\"}}".to_owned(),
        });
    }
    if let Some(orig) = head.origin {
        if !is_allowed_origin_header(orig, allowed_hosts) {
            return Err(ShieldRejection {
                status_code: 403,
                status_text: "Forbidden",
                json_body: "{\"error\":{\"code\":\"cross_origin_rejected\",\"message\":\"Origin header rejected by loopback guard\"}}".to_owned(),
            });
        }
    }
    if let Some(q) = head.raw_query {
        if query_contains_forbidden_secret_param(q) {
            return Err(ShieldRejection {
                status_code: 400,
                status_text: "Bad Request",
                json_body: "{\"error\":{\"code\":\"query_token_forbidden\",\"message\":\"credentials must be passed via Authorization Bearer or x-api-key header, never in URL query\"}}".to_owned(),
            });
        }
    }
    Ok(())
}

/// 4-bit RBAC scope requirement enforced per HTTP route in `GatewayProfile::Saebyeok`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteScopeRequirement {
    Unauthenticated,
    AllOf(u8),
}

impl RouteScopeRequirement {
    #[must_use]
    pub const fn is_satisfied_by(self, mask: ScopeMask) -> bool {
        match self {
            Self::Unauthenticated => true,
            Self::AllOf(req) => mask.has_all(req),
        }
    }

    #[must_use]
    pub const fn required_bits(self) -> u8 {
        match self {
            Self::Unauthenticated => 0,
            Self::AllOf(b) => b,
        }
    }
}

/// Map `(method, path)` to its required 4-bit RBAC scope mask in `--profile saebyeok`.
#[must_use]
pub fn required_scope_for_route(method: &str, path: &str) -> RouteScopeRequirement {
    if method == "GET" && path == "/healthz" {
        return RouteScopeRequirement::Unauthenticated;
    }
    if method == "POST" && (path == "/v1/shutdown" || path == "/shutdown") {
        return RouteScopeRequirement::Unauthenticated;
    }
    match (method, path) {
        ("GET", "/health")
        | ("GET", "/v1/health")
        | ("GET", "/v1/models")
        | ("GET", "/v1/ros2/state") => RouteScopeRequirement::AllOf(SCOPE_READ),
        ("POST", "/v1/chat/completions")
        | ("POST", "/v1/messages")
        | ("POST", "/v1/responses") => RouteScopeRequirement::AllOf(SCOPE_INFER),
        ("POST", "/v1/models/load") | ("POST", "/v1/models/unload") => {
            RouteScopeRequirement::AllOf(SCOPE_ADMIN)
        }
        (_, p) if p.starts_with("/v1/solace/") => RouteScopeRequirement::AllOf(SCOPE_ADMIN),
        (_, p) if p == "/v1/handoff" || p.starts_with("/v1/handoff/") => {
            RouteScopeRequirement::AllOf(SCOPE_ADMIN)
        }
        _ => RouteScopeRequirement::AllOf(SCOPE_READ),
    }
}
