// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Native Agent Client Protocol (`ACP v1`) NDJSON JSON-RPC 2.0 `stdio` bridge (`daehanctl acp`)
//! connecting ACP clients directly to the local loopback gateway (`#![forbid(unsafe_code)]`,
//! `0` external crates, `0` shell invocations, `0` cloud fallback).

use std::collections::BTreeMap;
use std::io::{self, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use daehan_core::{json_escape_str, parse_json, JsonValue};

use super::acp_protocol::{
    build_initialize_result_json, build_session_new_result_json,
    convert_acp_prompt_blocks_to_openai_content, jsonrpc_err, jsonrpc_ok, read_bounded_utf8_line,
    read_cancellable_socket_line, resolve_acp_bearer_token, AcpConfig, SocketLineOutcome,
    ACP_CLI_VERSION_BANNER, BRAND_DISPLAY_NAME, DEFAULT_ACP_ENDPOINT, DEFAULT_RESIDENT_MODEL_ID,
    MAX_ACP_LINE_BYTES,
};

const MAX_SESSION_HISTORY_MESSAGES: usize = 64;
static ACP_SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
struct SessionTurnMessage {
    role: &'static str,
    content_json: String,
}

#[derive(Debug, Clone)]
struct AcpSessionState {
    model_id: String,
    reasoning_effort: Option<String>,
    history: Vec<SessionTurnMessage>,
}

struct ActivePromptHandle {
    request_id_json: String,
    cancel_flag: Arc<AtomicBool>,
    stream_slot: Arc<Mutex<Option<TcpStream>>>,
}

impl ActivePromptHandle {
    fn trigger_cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Ok(guard) = self.stream_slot.lock() {
            if let Some(ref sock) = *guard {
                let _ = sock.shutdown(Shutdown::Both);
            }
        }
    }
}

struct SharedStdoutWriter<W: Write + Send> {
    inner: Mutex<W>,
}

impl<W: Write + Send> SharedStdoutWriter<W> {
    fn new(writer: W) -> Self {
        Self { inner: Mutex::new(writer) }
    }

    fn write_ndjson_line(&self, json_line: &str) -> Result<(), String> {
        let mut guard = self.inner.lock().map_err(|_| "ACP stdout writer mutex poisoned".to_owned())?;
        guard
            .write_all(json_line.as_bytes())
            .and_then(|()| guard.write_all(b"\n"))
            .and_then(|()| guard.flush())
            .map_err(|e| format!("ACP stdout write error: {e}"))
    }
}

fn probe_gateway_models(cfg: &AcpConfig) -> Vec<String> {
    let Ok(mut stream) = TcpStream::connect_timeout(&cfg.gateway_addr, Duration::from_millis(800)) else {
        return Vec::new();
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(1200)));
    let auth_hdr = cfg.bearer_token.as_deref().map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
    let req = format!("GET /v1/models HTTP/1.1\r\nHost: {}\r\n{auth_hdr}Connection: close\r\n\r\n", cfg.host_header);
    if stream.write_all(req.as_bytes()).is_err() { return Vec::new(); }
    let mut raw = Vec::new();
    if stream.take(256 * 1024).read_to_end(&mut raw).is_err() { return Vec::new(); }
    let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") else { return Vec::new(); };
    let ok_200 = String::from_utf8_lossy(&raw[..sep])
        .lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|s| s.parse::<u16>().ok()) == Some(200);
    if !ok_200 { return Vec::new(); }
    let Ok(body_str) = std::str::from_utf8(&raw[sep + 4..]) else { return Vec::new(); };
    let Ok(parsed) = parse_json(body_str.trim()) else { return Vec::new(); };
    let Some(arr) = parsed.get("data").and_then(JsonValue::as_array) else { return Vec::new(); };
    let mut ids = Vec::new();
    for item in arr {
        if let Some(id) = item.get("id").and_then(JsonValue::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            if !ids.iter().any(|existing| existing == id) {
                ids.push(id.to_owned());
            }
        }
    }
    ids
}

struct PromptStreamOutcome {
    assistant_text: String,
    stop_reason: &'static str,
    input_tokens: u64,
    output_tokens: u64,
}

impl PromptStreamOutcome {
    fn cancelled(assistant_text: String, input_tokens: u64, output_tokens: u64) -> Self {
        Self { assistant_text, stop_reason: "cancelled", input_tokens, output_tokens }
    }
}

fn emit_session_chunk<W: Write + Send>(
    out: &SharedStdoutWriter<W>,
    session_id: &str,
    update_kind: &str,
    text: &str,
) -> Result<(), String> {
    if text.is_empty() { return Ok(()); }
    let msg = format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{{\"sessionId\":{},\"update\":{{\"sessionUpdate\":{},\"content\":{{\"type\":\"text\",\"text\":{}}}}}}}}}",
        json_escape_str(session_id), json_escape_str(update_kind), json_escape_str(text),
    );
    out.write_ndjson_line(&msg)
}

fn execute_streaming_prompt<W: Write + Send>(
    cfg: &AcpConfig,
    session_id: &str,
    model_id: &str,
    reasoning_effort: Option<&str>,
    history_snapshot: &[SessionTurnMessage],
    user_content_json: &str,
    handle: &ActivePromptHandle,
    out: &SharedStdoutWriter<W>,
) -> Result<PromptStreamOutcome, String> {
    if handle.cancel_flag.load(Ordering::Acquire) {
        return Ok(PromptStreamOutcome::cancelled(String::new(), 0, 0));
    }
    let mut messages_json: Vec<String> = history_snapshot
        .iter()
        .map(|m| format!("{{\"role\":{},\"content\":{}}}", json_escape_str(m.role), m.content_json))
        .collect();
    messages_json.push(format!("{{\"role\":\"user\",\"content\":{user_content_json}}}"));
    let effort_field = reasoning_effort
        .filter(|e| !e.trim().is_empty())
        .map(|e| format!("\"reasoning_effort\":{},", json_escape_str(e)))
        .unwrap_or_default();
    let body = format!(
        "{{\"model\":{},{effort_field}\"messages\":[{}],\"stream\":true,\"stream_options\":{{\"include_usage\":true}}}}",
        json_escape_str(model_id), messages_json.join(",")
    );

    let stream = TcpStream::connect_timeout(&cfg.gateway_addr, Duration::from_secs(3))
        .map_err(|e| format!("failed to connect to local gateway {}: {e}", cfg.endpoint_url))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));
    if let Ok(cloned) = stream.try_clone() {
        if let Ok(mut slot) = handle.stream_slot.lock() { *slot = Some(cloned); }
    }
    if handle.cancel_flag.load(Ordering::Acquire) {
        let _ = stream.shutdown(Shutdown::Both);
        return Ok(PromptStreamOutcome::cancelled(String::new(), 0, 0));
    }

    let auth_hdr = cfg.bearer_token.as_deref().map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\n{auth_hdr}Content-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        cfg.host_header, body.len()
    );
    let mut writer_sock = stream.try_clone().map_err(|e| format!("socket clone failed: {e}"))?;
    if let Err(e) = writer_sock.write_all(req.as_bytes()).and_then(|()| writer_sock.flush()) {
        return if handle.cancel_flag.load(Ordering::Acquire) {
            Ok(PromptStreamOutcome::cancelled(String::new(), 0, 0))
        } else {
            Err(format!("gateway HTTP write failed: {e}"))
        };
    }
    drop(writer_sock);

    let idle_limit = Duration::from_secs(300);
    let mut reader = BufReader::new(stream);
    let status_line = match read_cancellable_socket_line(&mut reader, 16 * 1024, &handle.cancel_flag, idle_limit)? {
        SocketLineOutcome::Cancelled => return Ok(PromptStreamOutcome::cancelled(String::new(), 0, 0)),
        SocketLineOutcome::Eof => return Err("gateway closed connection before sending HTTP status".to_owned()),
        SocketLineOutcome::Line(s) => s,
    };
    let status_code = status_line
        .split_whitespace().nth(1).and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line from gateway: '{}'", status_line.trim()))?;

    let mut content_length: Option<usize> = None;
    loop {
        match read_cancellable_socket_line(&mut reader, 16 * 1024, &handle.cancel_flag, Duration::from_secs(30))? {
            SocketLineOutcome::Cancelled => return Ok(PromptStreamOutcome::cancelled(String::new(), 0, 0)),
            SocketLineOutcome::Eof => break,
            SocketLineOutcome::Line(hdr) if hdr.is_empty() => break,
            SocketLineOutcome::Line(hdr) => {
                if let Some((k, v)) = hdr.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_length = v.trim().parse::<usize>().ok();
                    }
                }
            }
        }
    }

    if status_code != 200 {
        let _ = reader.get_mut().set_read_timeout(Some(Duration::from_secs(3)));
        let mut err_buf = Vec::new();
        let _ = reader.take(content_length.unwrap_or(65_536).min(65_536) as u64).read_to_end(&mut err_buf);
        return Err(format!("gateway returned HTTP {status_code}: {}", String::from_utf8_lossy(&err_buf).trim()));
    }

    let (mut assistant_text, mut stop_reason, mut input_tokens, mut output_tokens) = (String::new(), "end_turn", 0u64, 0u64);
    loop {
        let next_line = match read_cancellable_socket_line(&mut reader, 1024 * 1024, &handle.cancel_flag, idle_limit) {
            Ok(SocketLineOutcome::Line(line)) => line,
            Ok(SocketLineOutcome::Cancelled) => return Ok(PromptStreamOutcome::cancelled(assistant_text, input_tokens, output_tokens)),
            Ok(SocketLineOutcome::Eof) => break,
            Err(e) => {
                return if handle.cancel_flag.load(Ordering::Acquire) {
                    Ok(PromptStreamOutcome::cancelled(assistant_text, input_tokens, output_tokens))
                } else {
                    Err(e)
                };
            }
        };
        let trimmed = next_line.trim();
        let Some(payload) = trimmed.strip_prefix("data:").map(str::trim) else { continue; };
        if payload == "[DONE]" { break; }
        let Ok(chunk_json) = parse_json(payload) else { continue; };
        if let Some(err_obj) = chunk_json.get("error") {
            let msg = err_obj.get("message").and_then(JsonValue::as_str).unwrap_or("gateway stream error");
            return Err(format!("gateway stream error: {msg}"));
        }
        if let Some(usage) = chunk_json.get("usage") {
            if let Some(p) = usage.get("prompt_tokens").and_then(JsonValue::as_u64) { input_tokens = p; }
            if let Some(c) = usage.get("completion_tokens").and_then(JsonValue::as_u64) { output_tokens = c; }
        }
        if let Some(choices) = chunk_json.get("choices").and_then(JsonValue::as_array) {
            for choice in choices {
                if let Some(delta) = choice.get("delta") {
                    if let Some(thought) = delta.get("reasoning_content").and_then(JsonValue::as_str).filter(|s| !s.is_empty()) {
                        emit_session_chunk(out, session_id, "agent_thought_chunk", thought)?;
                    }
                    if let Some(txt) = delta.get("content").and_then(JsonValue::as_str).filter(|s| !s.is_empty()) {
                        assistant_text.push_str(txt);
                        emit_session_chunk(out, session_id, "agent_message_chunk", txt)?;
                    }
                }
                if choice.get("finish_reason").and_then(JsonValue::as_str) == Some("length") {
                    stop_reason = "max_tokens";
                }
            }
        }
    }
    if handle.cancel_flag.load(Ordering::Acquire) { stop_reason = "cancelled"; }
    Ok(PromptStreamOutcome { assistant_text, stop_reason, input_tokens, output_tokens })
}

/// Run the ACP v1 NDJSON JSON-RPC 2.0 loop over arbitrary `Read` / `Write` streams.
pub fn run_acp_stdio_with_io<R, W>(reader: R, writer: W, cfg: AcpConfig) -> Result<(), String>
where
    R: Read + Send + 'static,
    W: Write + Send + 'static,
{
    let cfg = Arc::new(cfg);
    let out = Arc::new(SharedStdoutWriter::new(writer));
    let sessions: Arc<Mutex<BTreeMap<String, AcpSessionState>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let active_prompts: Arc<Mutex<BTreeMap<String, Arc<ActivePromptHandle>>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let prompt_threads: Arc<Mutex<Vec<thread::JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));

    let mut buf_reader = BufReader::new(reader);
    while let Some(line_res) = read_bounded_utf8_line(&mut buf_reader, MAX_ACP_LINE_BYTES)? {
        let raw_line = match line_res {
            Ok(s) => s,
            Err(err_msg) => { out.write_ndjson_line(&jsonrpc_err("null", -32600, &err_msg))?; continue; }
        };
        let trimmed = raw_line.trim();
        if trimmed.is_empty() { continue; }
        let root = match parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => { out.write_ndjson_line(&jsonrpc_err("null", -32700, &format!("Parse error: {e}")))?; continue; }
        };
        let id_opt = root.get("id").map(JsonValue::to_json_string);
        let Some(method) = root.get("method").and_then(JsonValue::as_str) else {
            out.write_ndjson_line(&jsonrpc_err(id_opt.as_deref().unwrap_or("null"), -32600, "Invalid Request: missing method"))?;
            continue;
        };
        let params = root.get("params");

        if method == "session/cancel" || method == "notifications/cancelled" {
            let target_sid = params.and_then(|p| p.get("sessionId")).and_then(JsonValue::as_str);
            if let Ok(guard) = active_prompts.lock() {
                if let Some(sid) = target_sid {
                    if let Some(h) = guard.get(sid) { h.trigger_cancel(); }
                } else {
                    for h in guard.values() { h.trigger_cancel(); }
                }
            }
            if let Some(id_json) = id_opt { out.write_ndjson_line(&jsonrpc_ok(&id_json, "{}"))?; }
            continue;
        }
        if method.starts_with("notifications/") || id_opt.is_none() { continue; }
        let id_json = id_opt.unwrap_or_else(|| "null".to_owned());

        match method {
            "initialize" => out.write_ndjson_line(&jsonrpc_ok(&id_json, &build_initialize_result_json()))?,
            "authenticate" | "ping" => out.write_ndjson_line(&jsonrpc_ok(&id_json, "{}"))?,
            "session/new" => {
                let sid = format!("dh_acp_{}_{}", std::process::id(), ACP_SESSION_SEQ.fetch_add(1, Ordering::Relaxed));
                let extra_models = probe_gateway_models(&cfg);
                if let Ok(mut g) = sessions.lock() {
                    g.insert(sid.clone(), AcpSessionState { model_id: cfg.default_model.clone(), reasoning_effort: None, history: Vec::new() });
                }
                let res_json = build_session_new_result_json(&sid, &cfg.default_model, &extra_models);
                out.write_ndjson_line(&jsonrpc_ok(&id_json, &res_json))?;
            }
            "session/set_model" | "session/setModel" => {
                let sid = params.and_then(|p| p.get("sessionId")).and_then(JsonValue::as_str);
                let new_model = params.and_then(|p| p.get("modelId")).and_then(JsonValue::as_str).map(str::trim).filter(|s| !s.is_empty());
                match (sid, new_model) {
                    (Some(s), Some(m)) => {
                        let ok = sessions.lock().is_ok_and(|mut g| g.get_mut(s).is_some_and(|st| { st.model_id = m.to_owned(); true }));
                        let reply = if ok { jsonrpc_ok(&id_json, "{}") } else { jsonrpc_err(&id_json, -32602, &format!("unknown ACP sessionId '{s}'")) };
                        out.write_ndjson_line(&reply)?;
                    }
                    _ => out.write_ndjson_line(&jsonrpc_err(&id_json, -32602, "session/set_model requires 'sessionId' and 'modelId'"))?,
                }
            }
            "session/set_config_option" | "session/set_mode" => {
                let Some(sid) = params.and_then(|p| p.get("sessionId")).and_then(JsonValue::as_str) else {
                    out.write_ndjson_line(&jsonrpc_err(&id_json, -32602, "missing 'sessionId'"))?;
                    continue;
                };
                let cfg_id = params.and_then(|p| p.get("configId").or_else(|| p.get("modeId"))).and_then(JsonValue::as_str).unwrap_or("");
                let val_opt = params.and_then(|p| p.get("value")).and_then(JsonValue::as_str);
                let found = sessions.lock().is_ok_and(|mut g| g.get_mut(sid).is_some_and(|st| {
                    if matches!(cfg_id, "reasoning_effort" | "effort" | "thinking") {
                        if let Some(norm) = val_opt.map(|v| v.trim().to_ascii_lowercase()) {
                            if matches!(norm.as_str(), "low" | "medium" | "high" | "none") {
                                st.reasoning_effort = (norm != "none").then_some(norm);
                            }
                        }
                    }
                    true
                }));
                let reply = if !found {
                    jsonrpc_err(&id_json, -32602, &format!("unknown ACP sessionId '{sid}'"))
                } else if method == "session/set_config_option" {
                    jsonrpc_ok(&id_json, "{\"configOptions\":[]}")
                } else {
                    jsonrpc_ok(&id_json, "{}")
                };
                out.write_ndjson_line(&reply)?;
            }
            "session/prompt" => {
                let (Some(sid), Some(prompt_val)) = (
                    params.and_then(|p| p.get("sessionId")).and_then(JsonValue::as_str).map(str::to_owned),
                    params.and_then(|p| p.get("prompt")),
                ) else {
                    out.write_ndjson_line(&jsonrpc_err(&id_json, -32602, "session/prompt requires 'sessionId' and 'prompt'"))?;
                    continue;
                };
                let user_content_json = match convert_acp_prompt_blocks_to_openai_content(prompt_val) {
                    Ok(c) => c,
                    Err(msg) => { out.write_ndjson_line(&jsonrpc_err(&id_json, -32602, &msg))?; continue; }
                };
                let session_snapshot = {
                    let mut g = sessions.lock().map_err(|_| "ACP sessions mutex poisoned".to_owned())?;
                    g.entry(sid.clone()).or_insert_with(|| AcpSessionState {
                        model_id: cfg.default_model.clone(), reasoning_effort: None, history: Vec::new(),
                    }).clone()
                };
                let handle = Arc::new(ActivePromptHandle {
                    request_id_json: id_json.clone(),
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                    stream_slot: Arc::new(Mutex::new(None)),
                });
                if let Ok(mut active) = active_prompts.lock() {
                    if let Some(prev) = active.insert(sid.clone(), Arc::clone(&handle)) { prev.trigger_cancel(); }
                }
                let (cfg_c, out_c, sessions_c, active_c, handle_c) = (
                    Arc::clone(&cfg), Arc::clone(&out), Arc::clone(&sessions), Arc::clone(&active_prompts), Arc::clone(&handle),
                );
                let jh = thread::spawn(move || {
                    let res = execute_streaming_prompt(
                        &cfg_c, &sid, &session_snapshot.model_id, session_snapshot.reasoning_effort.as_deref(),
                        &session_snapshot.history, &user_content_json, &handle_c, &out_c,
                    );
                    if let Ok(mut active) = active_c.lock() {
                        if active.get(&sid).is_some_and(|cur| Arc::ptr_eq(cur, &handle_c)) { active.remove(&sid); }
                    }
                    match res {
                        Ok(outcome) => {
                            if outcome.stop_reason != "cancelled" {
                                if let Ok(mut g) = sessions_c.lock() {
                                    if let Some(st) = g.get_mut(&sid) {
                                        st.history.push(SessionTurnMessage { role: "user", content_json: user_content_json });
                                        st.history.push(SessionTurnMessage { role: "assistant", content_json: json_escape_str(&outcome.assistant_text) });
                                        if st.history.len() > MAX_SESSION_HISTORY_MESSAGES {
                                            let excess = st.history.len() - MAX_SESSION_HISTORY_MESSAGES;
                                            st.history.drain(0..excess);
                                        }
                                    }
                                }
                            }
                            let rj = if outcome.stop_reason == "cancelled" {
                                "{\"stopReason\":\"cancelled\"}".to_owned()
                            } else {
                                format!("{{\"stopReason\":{},\"usage\":{{\"inputTokens\":{},\"outputTokens\":{}}}}}",
                                    json_escape_str(outcome.stop_reason), outcome.input_tokens, outcome.output_tokens)
                            };
                            let _ = out_c.write_ndjson_line(&jsonrpc_ok(&handle_c.request_id_json, &rj));
                        }
                        Err(err_msg) => {
                            let line = if handle_c.cancel_flag.load(Ordering::Acquire) {
                                jsonrpc_ok(&handle_c.request_id_json, "{\"stopReason\":\"cancelled\"}")
                            } else {
                                jsonrpc_err(&handle_c.request_id_json, -32000, &err_msg)
                            };
                            let _ = out_c.write_ndjson_line(&line);
                        }
                    }
                });
                if let Ok(mut list) = prompt_threads.lock() {
                    let mut rem = Vec::with_capacity(list.len() + 1);
                    for old in list.drain(..) {
                        if old.is_finished() { let _ = old.join(); } else { rem.push(old); }
                    }
                    rem.push(jh);
                    *list = rem;
                }
            }
            other => out.write_ndjson_line(&jsonrpc_err(&id_json, -32601, &format!("Method not found: {other}")))?,
        }
    }

    if let Ok(mut list) = prompt_threads.lock() {
        for jh in list.drain(..) { let _ = jh.join(); }
    }
    Ok(())
}

/// CLI entrypoint for `daehanctl acp [--endpoint http://127.0.0.1:8080] [--token-file <0600 PATH>] [--model daehan-saebyeok]`.
pub fn cmd_acp(args: &[String]) -> Result<(), String> {
    let mut endpoint = DEFAULT_ACP_ENDPOINT.to_owned();
    let mut token_file: Option<PathBuf> = None;
    let mut model = DEFAULT_RESIDENT_MODEL_ID.to_owned();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" | "--bridge-url" => {
                i += 1;
                endpoint = args.get(i).ok_or("--endpoint requires an http://127.0.0.1:<port> URL")?.clone();
            }
            "--token-file" => {
                i += 1;
                token_file = Some(PathBuf::from(args.get(i).ok_or("--token-file requires a 0600 token file path")?));
            }
            "--token" | "--api-key" => {
                return Err("plaintext token flag on CLI argv is forbidden; use --token-file <0600 PATH>".to_owned());
            }
            "--model" => {
                i += 1;
                model = args.get(i).ok_or("--model requires a model identifier")?.clone();
            }
            "--version" | "-V" => { println!("{ACP_CLI_VERSION_BANNER}"); return Ok(()); }
            "--help" | "-h" => {
                println!("Usage: daehanctl acp [--endpoint {DEFAULT_ACP_ENDPOINT}] [--token-file <0600 PATH>] [--model {DEFAULT_RESIDENT_MODEL_ID}]\nNative ACP v1 NDJSON JSON-RPC 2.0 stdio agent ({BRAND_DISPLAY_NAME}).");
                return Ok(());
            }
            "--stdio" => {}
            other => return Err(format!("unknown acp option '{other}'")),
        }
        i += 1;
    }
    let bearer_token = resolve_acp_bearer_token(token_file.as_deref())?;
    let cfg = AcpConfig::from_endpoint(&endpoint, model, bearer_token)?;
    run_acp_stdio_with_io(io::stdin(), io::stdout(), cfg)
}
