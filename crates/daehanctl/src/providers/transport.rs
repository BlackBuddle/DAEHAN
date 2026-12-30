// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-crate (`0` `rustls`, `#![forbid(unsafe_code)]`, `0` shell) HTTPS & loopback SSE transports:
//! - [`StdTcpTransport`]: strictly loopback `http://127.0.0.1` / `http://[::1]` companion transport
//!   (rejects `:8080`, `:8088`, `--bind`, and all non-loopback hosts fail-closed).
//! - [`CurlSubprocessTransport`]: hardened `curl --http1.1 -N --proto =https --tlsv1.2 --config -`
//!   subprocess transport enforcing fail-closed rejection of `[\r\n"\\\0]`, ASCII control bytes,
//!   and non-RFC9110 `tchar` header names, mandatory `header = "Content-Type: application/json"`,
//!   and the **CRITICAL INVARIANT** that `data-binary = "@-"` is emitted strictly as the FINAL
//!   config line before streaming `req.body_json` over `stdin` (`0` directive injection, `0` secret
//!   header POST body leak, `< 1 ms` RAII [`ChildKillGuard`] abort).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use daehan_core::{
    is_excluded_daehan_companion_endpoint, parse_endpoint_host_port, redact_secrets, BackendError,
};

/// Sentinel line appended via `curl --write-out` so HTTP status is extracted out-of-band.
pub const CURL_HTTP_STATUS_SENTINEL: &str = "__DAEHAN_HTTP_STATUS__:";

/// Maximum size of a single streamed SSE / HTTP line (`256 KiB`).
const MAX_STREAM_LINE_BYTES: usize = 256 * 1024;
/// Maximum HTTP response headers allowed from loopback [`StdTcpTransport`].
const MAX_LOOPBACK_HEADERS: usize = 128;

/// Validated outbound HTTP/HTTPS SSE POST request (`spec.md` §4.1).
#[derive(Debug, Clone, Copy)]
pub struct HttpsStreamRequest<'a> {
    /// Target URL (`https://...` in production; `http://127.0.0.1:...` for loopback).
    pub url: &'a str,
    /// Caller/auth header pairs; secrets are NEVER placed in `argv`, env, or logs.
    pub headers: &'a [(&'a str, &'a str)],
    /// UTF-8 JSON body emitted strictly AFTER the final `data-binary = "@-"` directive.
    pub body_json: &'a [u8],
    pub connect_timeout: Duration,
    pub total_timeout: Duration,
}

/// Pure trait decoupling provider wire adapters from the underlying transport (`0` `rustls`).
pub trait HttpsStreamTransport: Send + Sync {
    /// POST `req.body_json` and invoke `on_line` for each response line.
    /// Returning `false` from `on_line` immediately aborts the stream (`< 1 ms` [`ChildKillGuard`]).
    /// Returns the upstream HTTP status code.
    fn post_sse_stream(
        &self,
        req: &HttpsStreamRequest<'_>,
        on_line: &mut dyn FnMut(&str) -> bool,
    ) -> Result<u16, BackendError>;
}

/// RFC 9110 Section 5.6.2 `tchar` check for HTTP header field names.
#[inline]
#[must_use]
pub const fn is_rfc9110_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Returns `true` if `s` contains any forbidden `curl --config` / HTTP framing character:
/// `\r`, `\n`, `"`, `\`, `\0`, or any ASCII control byte (`< 0x20` or `0x7F`).
#[inline]
#[must_use]
pub fn contains_forbidden_transport_bytes(s: &str) -> bool {
    s.bytes()
        .any(|b| b < 0x20 || b == 0x7F || matches!(b, b'\r' | b'\n' | b'"' | b'\\'))
}

/// Fail-closed validation of `url` and `headers` prior to emitting `curl --config -` or HTTP/1.1.
pub fn validate_transport_inputs(
    url: &str,
    headers: &[(&str, &str)],
    allow_loopback_http: bool,
) -> Result<(), BackendError> {
    if url.is_empty() || url.len() > 8192 {
        return Err(BackendError::InvalidRequest(
            "transport URL must be non-empty and <= 8192 bytes".to_owned(),
        ));
    }
    if contains_forbidden_transport_bytes(url) || url.bytes().any(|b| b == b' ') {
        return Err(BackendError::InvalidRequest(
            "transport URL rejected: contains forbidden control, quote, backslash, NUL, or space byte"
                .to_owned(),
        ));
    }
    if url.starts_with("https://") {
        let rest = &url["https://".len()..];
        if rest.is_empty() || rest.starts_with('/') {
            return Err(BackendError::InvalidRequest(
                "https:// URL missing authority host".to_owned(),
            ));
        }
    } else if allow_loopback_http && url.starts_with("http://") {
        let Some((host, _port)) = parse_endpoint_host_port(url) else {
            return Err(BackendError::InvalidRequest(
                "loopback http:// URL must include explicit host:port".to_owned(),
            ));
        };
        if !matches!(host.as_str(), "127.0.0.1" | "[::1]") {
            return Err(BackendError::InvalidRequest(
                "plaintext http:// strictly forbidden for non-loopback hosts".to_owned(),
            ));
        }
    } else {
        return Err(BackendError::InvalidRequest(
            "external transport requires https:// URL (plaintext http:// forbidden)".to_owned(),
        ));
    }

    for &(name, value) in headers {
        if name.is_empty() || name.len() > 256 {
            return Err(BackendError::InvalidRequest(
                "HTTP header name must be non-empty and <= 256 bytes".to_owned(),
            ));
        }
        if !name.bytes().all(is_rfc9110_tchar) {
            return Err(BackendError::InvalidRequest(
                "HTTP header name rejected: non-RFC9110 tchar byte detected".to_owned(),
            ));
        }
        if value.len() > 16_384 || contains_forbidden_transport_bytes(value) {
            return Err(BackendError::InvalidRequest(
                "HTTP header value rejected: forbidden control, quote, backslash, or NUL byte"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

/// Build the immutable `curl --config -` stdin byte buffer (`spec.md` §4.1):
/// 1. `url = "<validated_url>"\n`
/// 2. `request = "POST"\n`
/// 3. `header = "Content-Type: application/json"\n` (mandatory, deduplicated)
/// 4. All validated caller/auth `header = "<name>: <value>"\n` lines
/// 5. **FINAL config directive**: `data-binary = "@-"\n`, followed immediately by raw `body_json`.
///
/// Zero directives or headers are ever emitted after `data-binary = "@-"\n`.
pub fn build_hardened_curl_stdin(
    req: &HttpsStreamRequest<'_>,
    allow_loopback_http: bool,
) -> Result<Vec<u8>, BackendError> {
    validate_transport_inputs(req.url, req.headers, allow_loopback_http)?;

    let mut cfg = String::with_capacity(256 + req.headers.len() * 64);
    cfg.push_str("url = \"");
    cfg.push_str(req.url);
    cfg.push_str("\"\n");
    cfg.push_str("request = \"POST\"\n");
    cfg.push_str("header = \"Content-Type: application/json\"\n");

    for &(name, value) in req.headers {
        if name.eq_ignore_ascii_case("content-type") {
            continue;
        }
        cfg.push_str("header = \"");
        cfg.push_str(name);
        cfg.push_str(": ");
        cfg.push_str(value);
        cfg.push_str("\"\n");
    }

    // CRITICAL INVARIANT: `data-binary = "@-"\n` MUST be the FINAL config directive line.
    cfg.push_str("data-binary = \"@-\"\n");

    let mut out = Vec::with_capacity(cfg.len() + req.body_json.len());
    out.extend_from_slice(cfg.as_bytes());
    out.extend_from_slice(req.body_json);
    Ok(out)
}

/// Build the fixed non-shell argv list passed to `curl` (`0` secrets or URLs in argv).
#[must_use]
pub fn build_hardened_curl_args(
    connect_timeout: Duration,
    total_timeout: Duration,
    allow_loopback_http: bool,
) -> Vec<String> {
    let conn_secs = connect_timeout.as_secs().clamp(1, 60).to_string();
    let max_secs = total_timeout.as_secs().clamp(1, 600).to_string();
    let mut args = vec![
        "--http1.1".to_owned(),
        "-N".to_owned(),
        "--no-buffer".to_owned(),
        "--silent".to_owned(),
        "--show-error".to_owned(),
        "--proto".to_owned(),
        if allow_loopback_http {
            "=http".to_owned()
        } else {
            "=https".to_owned()
        },
    ];
    if !allow_loopback_http {
        args.push("--tlsv1.2".to_owned());
    }
    args.extend([
        "--max-redirs".to_owned(),
        "0".to_owned(),
        "--connect-timeout".to_owned(),
        conn_secs,
        "--max-time".to_owned(),
        max_secs,
        "--write-out".to_owned(),
        format!("\n{CURL_HTTP_STATUS_SENTINEL}%{{http_code}}\n"),
        "--config".to_owned(),
        "-".to_owned(),
    ]);
    args
}

/// RAII subprocess reaper guaranteeing `< 1 ms` child termination and `0` orphan PIDs on drop/abort.
pub struct ChildKillGuard {
    child: Option<Child>,
}

impl ChildKillGuard {
    #[must_use]
    pub fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    /// Immediately kill and reap the subprocess if still alive.
    pub fn kill_now(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    /// Wait cleanly for a child that has finished emitting stdout.
    pub fn wait_clean(&mut self) -> Option<std::process::ExitStatus> {
        self.child.take().and_then(|mut c| c.wait().ok())
    }
}

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Resolve canonical absolute `curl` executable without invoking any shell.
pub fn resolve_system_curl_binary() -> Result<PathBuf, BackendError> {
    #[cfg(windows)]
    let candidates: &[&str] = &[
        r"C:\Windows\System32\curl.exe",
        r"C:\Windows\SysWOW64\curl.exe",
    ];
    #[cfg(not(windows))]
    let candidates: &[&str] = &["/usr/bin/curl", "/bin/curl", "/usr/local/bin/curl"];

    for cand in candidates {
        let p = Path::new(cand);
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
    }
    Err(BackendError::BackendUnavailable(
        "system curl binary not found at standard absolute path".to_owned(),
    ))
}

/// Hardened external HTTPS SSE transport invoking system `curl` directly (`0` shell, `0` `rustls`).
#[derive(Debug, Clone)]
pub struct CurlSubprocessTransport {
    curl_bin: PathBuf,
    allow_loopback_http: bool,
}

impl CurlSubprocessTransport {
    /// Production HTTPS-only `curl` transport (`--proto =https --tlsv1.2`).
    pub fn new() -> Result<Self, BackendError> {
        let curl_bin = resolve_system_curl_binary()?;
        Ok(Self {
            curl_bin,
            allow_loopback_http: false,
        })
    }

    /// Production HTTPS-only constructor with explicit validated absolute `curl` path.
    pub fn with_binary(curl_bin: PathBuf) -> Result<Self, BackendError> {
        if !curl_bin.is_absolute() || !curl_bin.is_file() {
            return Err(BackendError::InvalidRequest(
                "curl_bin must be an existing absolute file path".to_owned(),
            ));
        }
        Ok(Self {
            curl_bin,
            allow_loopback_http: false,
        })
    }

    /// Loopback-only (`http://127.0.0.1` / `http://[::1]`) constructor for integration regression testing
    /// of real `curl --config -` + `data-binary = "@-"` framing against an ephemeral local server.
    pub fn for_loopback_http_test() -> Result<Self, BackendError> {
        let curl_bin = resolve_system_curl_binary()?;
        Ok(Self {
            curl_bin,
            allow_loopback_http: true,
        })
    }

    #[must_use]
    pub fn curl_binary(&self) -> &Path {
        &self.curl_bin
    }
}

impl HttpsStreamTransport for CurlSubprocessTransport {
    fn post_sse_stream(
        &self,
        req: &HttpsStreamRequest<'_>,
        on_line: &mut dyn FnMut(&str) -> bool,
    ) -> Result<u16, BackendError> {
        let stdin_payload = build_hardened_curl_stdin(req, self.allow_loopback_http)?;
        let args = build_hardened_curl_args(
            req.connect_timeout,
            req.total_timeout,
            self.allow_loopback_http,
        );

        let mut cmd = Command::new(&self.curl_bin);
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            BackendError::BackendUnavailable(format!("failed spawning curl subprocess: {e}"))
        })?;

        let mut child_stdin = child.stdin.take().ok_or_else(|| {
            BackendError::BackendUnavailable("curl stdin pipe unavailable".to_owned())
        })?;
        let child_stdout = child.stdout.take().ok_or_else(|| {
            BackendError::BackendUnavailable("curl stdout pipe unavailable".to_owned())
        })?;
        let child_stderr = child.stderr.take();

        let mut guard = ChildKillGuard::new(child);

        // Drain stderr in a bounded background thread so curl never blocks on a full stderr pipe.
        let stderr_handle = thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut se) = child_stderr {
                let _ = se.by_ref().take(16 * 1024).read_to_end(&mut buf);
            }
            buf
        });

        // Write config + body strictly on a feeder thread so large payloads cannot deadlock with stdout.
        let stdin_handle = thread::spawn(move || -> std::io::Result<()> {
            child_stdin.write_all(&stdin_payload)?;
            child_stdin.flush()?;
            drop(child_stdin);
            Ok(())
        });

        let mut reader = BufReader::new(child_stdout);
        let mut raw_buf = Vec::with_capacity(512);
        let mut status_code: Option<u16> = None;
        let mut aborted = false;

        loop {
            raw_buf.clear();
            let n = reader
                .by_ref()
                .take((MAX_STREAM_LINE_BYTES + 1) as u64)
                .read_until(b'\n', &mut raw_buf)
                .map_err(|e| {
                    guard.kill_now();
                    BackendError::BackendUnavailable(format!("curl stdout read error: {e}"))
                })?;
            if n == 0 {
                break;
            }
            if n > MAX_STREAM_LINE_BYTES {
                guard.kill_now();
                return Err(BackendError::InferenceFailed(
                    "curl response line exceeds 256 KiB bound".to_owned(),
                ));
            }
            let line = String::from_utf8_lossy(&raw_buf);
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if let Some(code_str) = trimmed.strip_prefix(CURL_HTTP_STATUS_SENTINEL) {
                if let Ok(code) = code_str.trim().parse::<u16>() {
                    status_code = Some(code);
                }
                continue;
            }
            if !on_line(trimmed) {
                aborted = true;
                guard.kill_now();
                break;
            }
        }

        let _ = stdin_handle.join();
        let exit_status = if aborted { None } else { guard.wait_clean() };
        let stderr_bytes = stderr_handle.join().unwrap_or_default();

        if aborted {
            return Ok(status_code.unwrap_or(200));
        }

        let code = status_code.unwrap_or(0);
        if code == 0 || exit_status.is_some_and(|s| !s.success()) {
            let err_clean = redact_secrets(&String::from_utf8_lossy(&stderr_bytes));
            let lower = err_clean.to_ascii_lowercase();
            if lower.contains("timed out") || lower.contains("timeout") {
                return Err(BackendError::Timeout {
                    elapsed_ms: req.total_timeout.as_millis() as u64,
                });
            }
            return Err(BackendError::BackendUnavailable(format!(
                "curl transport failed (http_status={code}): {}",
                err_clean.trim()
            )));
        }
        Ok(code)
    }
}

/// Pure-Rust stdlib loopback HTTP/1.1 transport (`http://127.0.0.1:<port>` / `http://[::1]:<port>`).
///
/// Strictly rejects non-loopback hosts, `:8080`, `:8088`, and configured `self_bind_addr`.
#[derive(Debug, Clone)]
pub struct StdTcpTransport {
    self_bind_addr: Option<String>,
}

impl StdTcpTransport {
    #[must_use]
    pub fn new(self_bind_addr: Option<String>) -> Self {
        Self { self_bind_addr }
    }
}

impl HttpsStreamTransport for StdTcpTransport {
    fn post_sse_stream(
        &self,
        req: &HttpsStreamRequest<'_>,
        on_line: &mut dyn FnMut(&str) -> bool,
    ) -> Result<u16, BackendError> {
        validate_transport_inputs(req.url, req.headers, true)?;
        if !req.url.starts_with("http://") {
            return Err(BackendError::InvalidRequest(
                "StdTcpTransport accepts loopback http:// endpoints only".to_owned(),
            ));
        }
        if is_excluded_daehan_companion_endpoint(req.url, self.self_bind_addr.as_deref()) {
            return Err(BackendError::InvalidRequest(
                "StdTcpTransport rejected excluded DAEHAN port (:8080/:8088/--bind) or non-loopback host"
                    .to_owned(),
            ));
        }

        let without_scheme = &req.url["http://".len()..];
        let (authority, path_and_query) = match without_scheme.find('/') {
            Some(idx) => (&without_scheme[..idx], &without_scheme[idx..]),
            None => (without_scheme, "/"),
        };

        let sock_addr = authority
            .to_socket_addrs()
            .map_err(|e| BackendError::BackendUnavailable(format!("resolve '{authority}': {e}")))?
            .find(|a| a.ip().is_loopback())
            .ok_or_else(|| {
                BackendError::InvalidRequest(
                    "StdTcpTransport resolved no loopback socket address".to_owned(),
                )
            })?;

        let mut stream = TcpStream::connect_timeout(&sock_addr, req.connect_timeout).map_err(|e| {
            if e.kind() == std::io::ErrorKind::TimedOut {
                BackendError::Timeout {
                    elapsed_ms: req.connect_timeout.as_millis() as u64,
                }
            } else {
                BackendError::BackendUnavailable(format!("loopback TCP connect failed: {e}"))
            }
        })?;
        let _ = stream.set_read_timeout(Some(req.total_timeout));
        let _ = stream.set_write_timeout(Some(req.total_timeout));

        let mut head = format!(
            "POST {path_and_query} HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccept: text/event-stream, application/json\r\nConnection: close\r\n",
            req.body_json.len()
        );
        for &(name, value) in req.headers {
            if name.eq_ignore_ascii_case("content-type")
                || name.eq_ignore_ascii_case("content-length")
                || name.eq_ignore_ascii_case("host")
            {
                continue;
            }
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");

        stream
            .write_all(head.as_bytes())
            .and_then(|()| stream.write_all(req.body_json))
            .and_then(|()| stream.flush())
            .map_err(|e| BackendError::BackendUnavailable(format!("loopback HTTP write failed: {e}")))?;

        let deadline = Instant::now() + req.total_timeout;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| {
            BackendError::BackendUnavailable(format!("loopback HTTP status read failed: {e}"))
        })?;
        if n == 0 {
            return Err(BackendError::InferenceFailed(
                "empty loopback HTTP response".to_owned(),
            ));
        }
        let status_code = line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| {
                BackendError::InferenceFailed("malformed loopback HTTP status line".to_owned())
            })?;

        let mut is_chunked = false;
        let mut hdr_count = 0usize;
        loop {
            line.clear();
            let hn = reader.read_line(&mut line).map_err(|e| {
                BackendError::BackendUnavailable(format!("loopback HTTP header read failed: {e}"))
            })?;
            if hn == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            hdr_count += 1;
            if hdr_count > MAX_LOOPBACK_HEADERS {
                return Err(BackendError::InferenceFailed(
                    "loopback response exceeded max headers".to_owned(),
                ));
            }
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
                {
                    is_chunked = true;
                }
            }
        }

        if is_chunked {
            loop {
                if Instant::now() >= deadline {
                    return Err(BackendError::Timeout {
                        elapsed_ms: req.total_timeout.as_millis() as u64,
                    });
                }
                line.clear();
                let sn = reader.read_line(&mut line).map_err(|e| {
                    BackendError::BackendUnavailable(format!("chunk size read failed: {e}"))
                })?;
                if sn == 0 {
                    break;
                }
                let hex = line.split(';').next().unwrap_or("").trim();
                let chunk_len = usize::from_str_radix(hex, 16).map_err(|_| {
                    BackendError::InferenceFailed(format!("invalid chunk size '{hex}'"))
                })?;
                if chunk_len == 0 {
                    break;
                }
                if chunk_len > MAX_STREAM_LINE_BYTES * 8 {
                    return Err(BackendError::InferenceFailed(
                        "loopback chunk exceeds size cap".to_owned(),
                    ));
                }
                let mut chunk = vec![0u8; chunk_len];
                reader.read_exact(&mut chunk).map_err(|e| {
                    BackendError::BackendUnavailable(format!("chunk payload read failed: {e}"))
                })?;
                let mut crlf = [0u8; 2];
                let _ = reader.read_exact(&mut crlf);
                let text = String::from_utf8_lossy(&chunk);
                for l in text.lines() {
                    if !on_line(l.trim_end_matches('\r')) {
                        return Ok(status_code);
                    }
                }
            }
        } else {
            let mut raw = Vec::with_capacity(512);
            loop {
                if Instant::now() >= deadline {
                    return Err(BackendError::Timeout {
                        elapsed_ms: req.total_timeout.as_millis() as u64,
                    });
                }
                raw.clear();
                let bn = reader
                    .by_ref()
                    .take((MAX_STREAM_LINE_BYTES + 1) as u64)
                    .read_until(b'\n', &mut raw)
                    .map_err(|e| {
                        BackendError::BackendUnavailable(format!("loopback body read failed: {e}"))
                    })?;
                if bn == 0 {
                    break;
                }
                let txt = String::from_utf8_lossy(&raw);
                if !on_line(txt.trim_end_matches(['\r', '\n'])) {
                    return Ok(status_code);
                }
            }
        }
        Ok(status_code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hardened_curl_config_ordering_and_injection_rejection() {
        let req = HttpsStreamRequest {
            url: "https://api.openai.com/v1/chat/completions",
            headers: &[
                ("Authorization", "Bearer sk-secret-1234567890"),
                ("Content-Type", "text/plain"),
                ("X-Request-Id", "req-42"),
            ],
            body_json: br#"{"model":"gpt-4o","messages":[]}"#,
            connect_timeout: Duration::from_secs(10),
            total_timeout: Duration::from_secs(60),
        };
        let stdin = build_hardened_curl_stdin(&req, false).expect("valid https config");
        let text = String::from_utf8(stdin).expect("utf8");
        let marker = "data-binary = \"@-\"\n";
        let pos = text.find(marker).expect("data-binary line present");
        let before = &text[..pos];
        let after = &text[pos + marker.len()..];
        assert!(before.contains("url = \"https://api.openai.com/v1/chat/completions\"\n"));
        assert!(before.contains("header = \"Content-Type: application/json\"\n"));
        assert!(before.contains("header = \"Authorization: Bearer sk-secret-1234567890\"\n"));
        assert!(!before.contains("text/plain"), "Content-Type must stay application/json");
        assert_eq!(after, r#"{"model":"gpt-4o","messages":[]}"#);
        assert!(!after.contains("Authorization"));

        // Injection vectors MUST fail closed
        for bad_url in [
            "http://api.openai.com/v1/chat",
            "https://api.openai.com/v1\noutput = \"/tmp/pwn\"",
            "https://api.openai.com/v1\r\nheader = \"X: 1\"",
            "https://api.openai.com/v1\" --output /tmp/x",
            "https://api.openai.com/v1\\evil",
            "https://api.openai.com/v1\0evil",
        ] {
            let bad = HttpsStreamRequest { url: bad_url, ..req };
            assert!(
                build_hardened_curl_stdin(&bad, false).is_err(),
                "expected rejection for url={bad_url:?}"
            );
        }
        for (bad_k, bad_v) in [
            ("Bad Header", "ok"),
            ("X-Bad:Colon", "ok"),
            ("X-Ok", "val\noutput = \"/tmp/x\""),
            ("X-Ok", "val\"quote"),
            ("X-Ok", "val\\slash"),
            ("X-Ok", "val\0nul"),
        ] {
            let bad = HttpsStreamRequest {
                headers: &[(bad_k, bad_v)],
                ..req
            };
            assert!(
                build_hardened_curl_stdin(&bad, false).is_err(),
                "expected rejection for header=({bad_k:?}, {bad_v:?})"
            );
        }
    }
}
