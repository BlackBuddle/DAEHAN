// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Migrated loopback companion client (`U3-1`, formerly `ExternalOpenAiBackend` in `daehand`):
//! - Lives strictly inside `daehanctl` (`0` `std::net` inside `daehand`, `docs/INVARIANTS.md` Clause 19).
//! - Unconditionally excludes DAEHAN reserved ports (`:8080`, `:8088`), configured `--bind`,
//!   and all non-loopback hosts BEFORE opening any TCP socket.
//! - Calls [`verify_non_daehan_companion_identity`] on `/api/version` (Ollama) or `/health`
//!   (`llama-server` / vLLM) before enabling automatic companion routing.

use std::collections::BTreeMap;
use std::env;
use std::fmt;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use daehan_contract::ProviderOrigin;
use daehan_core::{
    encode_openai_chat_request, is_excluded_daehan_companion_endpoint, parse_endpoint_host_port,
    parse_json, parse_structured_tool_calls_with_policy, verify_non_daehan_companion_identity,
    BackendCapabilities, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, BackendKind, BackendToolCall, CompanionVerifyVerdict,
    InferenceBackendPort, JsonValue, ModelDescriptor, ProviderSseDecoder, ProviderSseEvent,
    ProviderWireDialect, StreamTokenChunk, VerifiedCompanionKind, DEFAULT_OLLAMA_COMPANION_PORT,
};

const MAX_HTTP_HEADER_LINE_BYTES: usize = 16 * 1024;
const MAX_HTTP_HEADER_COUNT: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Configuration for [`LocalCompanionClient`] (Ollama / `llama-server` / vLLM loopback companion).
#[derive(Debug, Clone)]
pub struct LocalCompanionConfig {
    pub endpoint: String,
    pub default_model: String,
    pub api_key_env: String,
    pub self_bind_addr: Option<String>,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
}

impl LocalCompanionConfig {
    #[must_use]
    pub fn new(endpoint: impl Into<String>, default_model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            default_model: default_model.into(),
            api_key_env: "DAEHAN_OPENAI_API_KEY".to_owned(),
            self_bind_addr: None,
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedLoopbackEndpoint {
    host: String,
    port: u16,
    base_path: String,
}

impl ParsedLoopbackEndpoint {
    fn parse(raw_url: &str, self_bind_addr: Option<&str>) -> Result<Self, BackendError> {
        if is_excluded_daehan_companion_endpoint(raw_url, self_bind_addr) {
            return Err(BackendError::InvalidRequest(format!(
                "companion endpoint '{raw_url}' rejected: excluded DAEHAN port (:8080/:8088/--bind) or non-loopback host"
            )));
        }
        let trimmed = raw_url.trim().trim_end_matches('/');
        let (host, port) = parse_endpoint_host_port(trimmed).ok_or_else(|| {
            BackendError::InvalidRequest(format!("invalid loopback companion URL '{raw_url}'"))
        })?;
        let without_scheme = trimmed.strip_prefix("http://").unwrap_or(trimmed);
        let raw_path = match without_scheme.find('/') {
            Some(idx) => &without_scheme[idx..],
            None => "",
        };
        let base_path = raw_path
            .trim_end_matches('/')
            .strip_suffix("/v1")
            .unwrap_or(raw_path.trim_end_matches('/'))
            .to_owned();
        Ok(Self {
            host,
            port,
            base_path,
        })
    }

    fn path_for(&self, api_path: &str) -> String {
        if self.base_path.is_empty() {
            api_path.to_owned()
        } else {
            format!("{}{api_path}", self.base_path)
        }
    }

    fn authority(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

#[derive(Debug)]
struct RawHttpResponse {
    status_code: u16,
    headers: Vec<(String, String)>,
    body: String,
    retry_after_ms: Option<u64>,
}

/// Probe a candidate loopback companion endpoint over TCP and validate its non-DAEHAN identity
/// via [`verify_non_daehan_companion_identity`] (`spec.md` §2.2 anti-self-loop gate).
pub fn probe_companion_identity(
    candidate_url: &str,
    self_bind_addr: Option<&str>,
    timeout: Duration,
) -> CompanionVerifyVerdict {
    if is_excluded_daehan_companion_endpoint(candidate_url, self_bind_addr) {
        return verify_non_daehan_companion_identity(candidate_url, self_bind_addr, 0, &[], "");
    }
    let Ok(parsed) = ParsedLoopbackEndpoint::parse(candidate_url, self_bind_addr) else {
        return CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort {
            reason: "unparseable companion endpoint",
        };
    };

    let probe_paths: &[&str] = if parsed.port == DEFAULT_OLLAMA_COMPANION_PORT {
        &["/api/version", "/health"]
    } else {
        &["/health", "/api/version"]
    };

    for probe_path in probe_paths {
        let Ok(resp) = raw_loopback_http_request(
            &parsed,
            "GET",
            probe_path,
            None,
            None,
            timeout,
        ) else {
            continue;
        };
        let hdr_refs: Vec<(&str, &str)> = resp
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let probe_url = format!("http://{}:{}{probe_path}", parsed.host, parsed.port);
        let verdict = verify_non_daehan_companion_identity(
            &probe_url,
            self_bind_addr,
            resp.status_code,
            &hdr_refs,
            &resp.body,
        );
        if matches!(
            verdict,
            CompanionVerifyVerdict::VerifiedCompanion { .. }
                | CompanionVerifyVerdict::RejectedDaehanSelfIdentity
                | CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort { .. }
                | CompanionVerifyVerdict::RejectedNonLoopbackHost
        ) {
            return verdict;
        }
    }
    CompanionVerifyVerdict::RejectedUnrecognizedIdentity
}

/// Verified loopback OpenAI-compatible companion client (`Ollama`, `llama-server`, `vLLM`)
/// strictly inside `daehanctl` (`0` `std::net` in `daehand`).
pub struct LocalCompanionClient {
    endpoint: ParsedLoopbackEndpoint,
    config: LocalCompanionConfig,
    verified_kind: Option<VerifiedCompanionKind>,
}

impl fmt::Debug for LocalCompanionClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalCompanionClient")
            .field("host", &self.endpoint.host)
            .field("port", &self.endpoint.port)
            .field("default_model", &self.config.default_model)
            .field("verified_kind", &self.verified_kind)
            .finish()
    }
}

impl LocalCompanionClient {
    /// Construct a loopback companion client after enforcing hard `:8080`/`:8088`/`--bind` exclusion.
    pub fn new(config: LocalCompanionConfig) -> Result<Self, BackendError> {
        let endpoint =
            ParsedLoopbackEndpoint::parse(&config.endpoint, config.self_bind_addr.as_deref())?;
        Ok(Self {
            endpoint,
            config,
            verified_kind: None,
        })
    }

    /// Probe `/api/version` or `/health` via [`verify_non_daehan_companion_identity`] and return
    /// an enabled [`LocalCompanionClient`] ONLY if the server proves genuine non-DAEHAN identity.
    pub fn probe_and_enable(config: LocalCompanionConfig) -> Result<Self, BackendError> {
        let mut client = Self::new(config)?;
        let verdict = probe_companion_identity(
            &client.config.endpoint,
            client.config.self_bind_addr.as_deref(),
            client.config.connect_timeout,
        );
        match verdict {
            CompanionVerifyVerdict::VerifiedCompanion { kind, .. } => {
                client.verified_kind = Some(kind);
                Ok(client)
            }
            other => Err(BackendError::BackendUnavailable(format!(
                "companion identity verification failed: {other:?}"
            ))),
        }
    }

    #[must_use]
    pub const fn verified_kind(&self) -> Option<VerifiedCompanionKind> {
        self.verified_kind
    }

    #[must_use]
    pub const fn provider_origin(&self) -> ProviderOrigin {
        ProviderOrigin::LocalCompanion
    }

    fn optional_api_key(&self) -> Option<String> {
        if self.config.api_key_env.trim().is_empty() {
            return None;
        }
        env::var(&self.config.api_key_env)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    }
}

fn raw_loopback_http_request(
    ep: &ParsedLoopbackEndpoint,
    method: &str,
    api_path: &str,
    json_body: Option<&str>,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<RawHttpResponse, BackendError> {
    let authority = ep.authority();
    let sock_addr = authority
        .to_socket_addrs()
        .map_err(|e| BackendError::BackendUnavailable(format!("resolve '{authority}': {e}")))?
        .find(|a| a.ip().is_loopback())
        .ok_or_else(|| {
            BackendError::InvalidRequest("companion host did not resolve to loopback".to_owned())
        })?;

    let mut stream = TcpStream::connect_timeout(&sock_addr, timeout).map_err(|e| {
        if e.kind() == std::io::ErrorKind::TimedOut {
            BackendError::Timeout {
                elapsed_ms: timeout.as_millis() as u64,
            }
        } else {
            BackendError::BackendUnavailable(format!("companion connect '{authority}': {e}"))
        }
    })?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let path = ep.path_for(api_path);
    let body_bytes = json_body.map(str::as_bytes).unwrap_or(&[]);
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {authority}\r\nUser-Agent: daehanctl-companion/{}\r\nAccept: application/json\r\nConnection: close\r\n",
        daehan_core::WORKSPACE_VERSION
    );
    if json_body.is_some() {
        head.push_str("Content-Type: application/json\r\n");
        head.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    if let Some(key) = api_key {
        head.push_str("Authorization: Bearer ");
        head.push_str(key);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");

    stream
        .write_all(head.as_bytes())
        .and_then(|()| {
            if !body_bytes.is_empty() {
                stream.write_all(body_bytes)?;
            }
            stream.flush()
        })
        .map_err(|e| BackendError::BackendUnavailable(format!("companion write failed: {e}")))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let sn = reader
        .by_ref()
        .take(MAX_HTTP_HEADER_LINE_BYTES as u64)
        .read_line(&mut status_line)
        .map_err(|e| BackendError::BackendUnavailable(format!("companion status read: {e}")))?;
    if sn == 0 {
        return Err(BackendError::InferenceFailed(
            "empty HTTP status from companion".to_owned(),
        ));
    }
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            BackendError::InferenceFailed("malformed HTTP status line from companion".to_owned())
        })?;

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut retry_after_ms: Option<u64> = None;
    let mut line = String::new();
    for _ in 0..=MAX_HTTP_HEADER_COUNT {
        line.clear();
        let hn = reader
            .by_ref()
            .take(MAX_HTTP_HEADER_LINE_BYTES as u64)
            .read_line(&mut line)
            .map_err(|e| BackendError::BackendUnavailable(format!("companion header read: {e}")))?;
        if hn == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kt = k.trim();
            let vt = v.trim();
            if kt.eq_ignore_ascii_case("content-length") {
                if let Ok(len) = vt.parse::<usize>() {
                    content_length = Some(len);
                }
            } else if kt.eq_ignore_ascii_case("transfer-encoding")
                && vt.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if kt.eq_ignore_ascii_case("retry-after") {
                if let Ok(secs) = vt.parse::<u64>() {
                    retry_after_ms = Some(secs.saturating_mul(1000));
                }
            }
            headers.push((kt.to_owned(), vt.to_owned()));
        }
    }

    let raw_body = if is_chunked {
        let mut out = Vec::new();
        loop {
            line.clear();
            let cn = reader.read_line(&mut line).map_err(|e| {
                BackendError::BackendUnavailable(format!("companion chunk read: {e}"))
            })?;
            if cn == 0 {
                break;
            }
            let hex = line.split(';').next().unwrap_or("").trim();
            let len = usize::from_str_radix(hex, 16)
                .map_err(|_| BackendError::InferenceFailed("invalid companion chunk size".to_owned()))?;
            if len == 0 {
                break;
            }
            if out.len().saturating_add(len) > MAX_HTTP_BODY_BYTES {
                return Err(BackendError::InferenceFailed(
                    "companion response exceeded body limit".to_owned(),
                ));
            }
            let start = out.len();
            out.resize(start + len, 0);
            reader.read_exact(&mut out[start..]).map_err(|e| {
                BackendError::BackendUnavailable(format!("companion chunk payload: {e}"))
            })?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
        out
    } else if let Some(len) = content_length {
        if len > MAX_HTTP_BODY_BYTES {
            return Err(BackendError::InferenceFailed(
                "companion Content-Length exceeds body limit".to_owned(),
            ));
        }
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| BackendError::BackendUnavailable(format!("companion body read: {e}")))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take((MAX_HTTP_BODY_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| BackendError::BackendUnavailable(format!("companion body EOF read: {e}")))?;
        buf
    };

    let body = String::from_utf8(raw_body)
        .map_err(|_| BackendError::InferenceFailed("companion body is not valid UTF-8".to_owned()))?;
    Ok(RawHttpResponse {
        status_code,
        headers,
        body,
        retry_after_ms,
    })
}

fn check_no_daehan_self_header(headers: &[(String, String)]) -> Result<(), BackendError> {
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("x-daehan-server") || v.to_ascii_lowercase().contains("daehanctl")
        {
            return Err(BackendError::InvalidRequest(
                "companion self-loop detected via X-Daehan-Server header".to_owned(),
            ));
        }
    }
    Ok(())
}

fn parse_openai_completion_response(
    body: &str,
    fallback_model: &str,
    elapsed_ms: f64,
) -> Result<BackendInferResponse, BackendError> {
    let parsed = parse_json(body)
        .map_err(|e| BackendError::InferenceFailed(format!("invalid companion JSON: {e}")))?;
    let choice0 = parsed
        .get("choices")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| BackendError::InferenceFailed("companion response missing choices[0]".to_owned()))?;
    let msg0 = choice0.get("message");
    let content = msg0
        .and_then(|m| m.get("content"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_owned();
    let mut tool_calls = Vec::new();
    if let Some(arr) = msg0
        .and_then(|m| m.get("tool_calls"))
        .and_then(JsonValue::as_array)
    {
        for (idx, tc) in arr.iter().enumerate() {
            let id = tc
                .get("id")
                .and_then(JsonValue::as_str)
                .map_or_else(|| format!("call_comp_{idx}"), str::to_owned);
            let func = tc.get("function").unwrap_or(tc);
            let name = func
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let arguments_json = match func.get("arguments") {
                Some(JsonValue::String(s)) => s.clone(),
                Some(other) => other.to_json_string(),
                None => "{}".to_owned(),
            };
            if !name.is_empty() {
                tool_calls.push(BackendToolCall {
                    id,
                    name,
                    arguments_json,
                });
            }
        }
    }
    let finish_reason = match choice0.get("finish_reason").and_then(JsonValue::as_str) {
        Some("length") => BackendFinishReason::Length,
        Some("tool_calls") => BackendFinishReason::ToolCalls,
        _ if !tool_calls.is_empty() => BackendFinishReason::ToolCalls,
        _ => BackendFinishReason::Stop,
    };
    let prompt_tokens = parsed
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(0) as u32;
    let completion_tokens = parsed
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(JsonValue::as_u64)
        .unwrap_or_else(|| content.split_whitespace().count() as u64) as u32;
    let model_id = parsed
        .get("model")
        .and_then(JsonValue::as_str)
        .unwrap_or(fallback_model)
        .to_owned();
    let safe_ms = elapsed_ms.max(0.001);
    Ok(BackendInferResponse {
        model_id,
        content,
        tool_calls,
        finish_reason,
        prompt_tokens,
        completion_tokens,
        elapsed_ms: safe_ms,
        tokens_per_sec: f64::from(completion_tokens) * 1000.0 / safe_ms,
        first_token_logprobs: Vec::new(),
    })
}

impl InferenceBackendPort for LocalCompanionClient {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::ExternalOpenAi
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        let key = self.optional_api_key();
        let resp = raw_loopback_http_request(
            &self.endpoint,
            "GET",
            "/v1/models",
            None,
            key.as_deref(),
            self.config.connect_timeout,
        )?;
        check_no_daehan_self_header(&resp.headers)?;
        if resp.status_code != 200 {
            return Err(BackendError::BackendUnavailable(format!(
                "companion /v1/models HTTP {}",
                resp.status_code
            )));
        }
        let mut out = Vec::new();
        if let Ok(parsed) = parse_json(&resp.body) {
            if let Some(arr) = parsed.get("data").and_then(JsonValue::as_array) {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                        out.push(ModelDescriptor {
                            id: id.to_owned(),
                            display_name: format!("{id} (Loopback Companion)"),
                            backend: BackendKind::ExternalOpenAi,
                            arch_spec: None,
                            capabilities: self.capabilities(),
                            quantization_label: "companion".to_owned(),
                        });
                    }
                }
            }
        }
        if out.is_empty() {
            out.push(ModelDescriptor {
                id: self.config.default_model.clone(),
                display_name: format!("{} (Loopback Companion)", self.config.default_model),
                backend: BackendKind::ExternalOpenAi,
                arch_spec: None,
                capabilities: self.capabilities(),
                quantization_label: "companion".to_owned(),
            });
        }
        Ok(out)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: false,
            supports_speculative: false,
            supports_ple: false,
            max_context_tokens: 32_768,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        let mut eff = req.clone();
        if eff.model_id.trim().is_empty() {
            eff.model_id = self.config.default_model.clone();
        }
        let body = encode_openai_chat_request(&eff, false)?;
        let key = self.optional_api_key();
        let t0 = Instant::now();
        let resp = raw_loopback_http_request(
            &self.endpoint,
            "POST",
            "/v1/chat/completions",
            Some(&body),
            key.as_deref(),
            self.config.request_timeout,
        )?;
        check_no_daehan_self_header(&resp.headers)?;
        match resp.status_code {
            200..=299 => parse_openai_completion_response(
                &resp.body,
                &eff.model_id,
                t0.elapsed().as_secs_f64() * 1000.0,
            ),
            429 => Err(BackendError::RateLimited {
                retry_after_ms: resp.retry_after_ms.unwrap_or(1000),
            }),
            code => Err(BackendError::BackendUnavailable(format!(
                "companion HTTP {code}"
            ))),
        }
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        let mut eff = req.clone();
        if eff.model_id.trim().is_empty() {
            eff.model_id = self.config.default_model.clone();
        }
        let body = encode_openai_chat_request(&eff, true)?;
        let key = self.optional_api_key();
        let t0 = Instant::now();

        let authority = self.endpoint.authority();
        let sock_addr = authority
            .to_socket_addrs()
            .map_err(|e| BackendError::BackendUnavailable(format!("resolve '{authority}': {e}")))?
            .find(|a| a.ip().is_loopback())
            .ok_or_else(|| {
                BackendError::InvalidRequest("companion host did not resolve to loopback".to_owned())
            })?;

        let mut stream =
            TcpStream::connect_timeout(&sock_addr, self.config.connect_timeout).map_err(|e| {
                BackendError::BackendUnavailable(format!("companion stream connect: {e}"))
            })?;
        let _ = stream.set_read_timeout(Some(self.config.request_timeout));
        let _ = stream.set_write_timeout(Some(self.config.request_timeout));

        let path = self.endpoint.path_for("/v1/chat/completions");
        let mut head = format!(
            "POST {path} HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccept: text/event-stream\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(k) = key.as_deref() {
            head.push_str("Authorization: Bearer ");
            head.push_str(k);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");
        stream
            .write_all(head.as_bytes())
            .and_then(|()| stream.write_all(body.as_bytes()))
            .and_then(|()| stream.flush())
            .map_err(|e| BackendError::BackendUnavailable(format!("companion stream write: {e}")))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        let _ = reader.read_line(&mut status_line);
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(500);

        let mut hdrs = Vec::new();
        let mut line = String::new();
        for _ in 0..=MAX_HTTP_HEADER_COUNT {
            line.clear();
            let n = reader.read_line(&mut line).unwrap_or(0);
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                hdrs.push((k.trim().to_owned(), v.trim().to_owned()));
            }
        }
        check_no_daehan_self_header(&hdrs)?;
        if !(200..=299).contains(&status_code) {
            return Err(BackendError::BackendUnavailable(format!(
                "companion stream HTTP {status_code}"
            )));
        }

        let mut decoder =
            ProviderSseDecoder::new(ProviderWireDialect::OpenAiChatCompletions, &eff.model_id);
        let mut completion_tokens = 0u32;
        let mut cancelled = false;
        let mut _seen_chunks: BTreeMap<usize, usize> = BTreeMap::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap_or(0);
            if n == 0 {
                break;
            }
            let events = decoder.feed_line(&line)?;
            for ev in events {
                if let ProviderSseEvent::TextDelta(txt) = ev {
                    completion_tokens = completion_tokens.saturating_add(1);
                    let chunk = StreamTokenChunk {
                        token_id: None,
                        text_delta: txt,
                        is_final: false,
                        finish_reason: None,
                        prompt_tokens: 0,
                        completion_tokens,
                    };
                    if !on_chunk(&chunk) {
                        cancelled = true;
                        break;
                    }
                }
            }
            if cancelled {
                break;
            }
        }

        let mut resp = decoder.into_response(t0.elapsed().as_secs_f64() * 1000.0);
        if cancelled {
            resp.finish_reason = BackendFinishReason::Cancelled;
        } else if resp.tool_calls.is_empty()
            && (resp.content.contains("<tool_call>") || resp.content.contains("<|tool_call|>"))
        {
            let (cleaned, parsed_tcs) =
                parse_structured_tool_calls_with_policy(&resp.content, &req.tools, &req.tool_choice);
            if !parsed_tcs.is_empty() {
                resp.content = cleaned;
                resp.tool_calls = parsed_tcs;
                resp.finish_reason = BackendFinishReason::ToolCalls;
            }
        }
        Ok(resp)
    }

    fn health_check(&self) -> Result<(), BackendError> {
        let verdict = probe_companion_identity(
            &self.config.endpoint,
            self.config.self_bind_addr.as_deref(),
            self.config.connect_timeout,
        );
        if verdict.is_verified() {
            return Ok(());
        }
        if matches!(verdict, CompanionVerifyVerdict::RejectedDaehanSelfIdentity) {
            return Err(BackendError::InvalidRequest(
                "companion health_check rejected DAEHAN self-loop".to_owned(),
            ));
        }
        // Fallback check on `/v1/models` for explicit non-DAEHAN OpenAI-compatible mock servers.
        let _ = self.list_models()?;
        Ok(())
    }
}
