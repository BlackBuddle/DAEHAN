// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust stdlib bounded multi-threaded HTTP/1.1 OpenAI-compatible server (`daehanctl serve-openai`):
//! - Bounded worker concurrency (`<= 16` concurrent threads; `503` on saturation) so `GET /v1/models`,
//!   `GET /v1/health`, `POST /v1/models/load`, and `POST /v1/models/unload` NEVER block behind active decode.
//! - True per-token SSE streaming (`stream: true`) via [`InferenceBackendPort::infer_stream`] with
//!   immediate TCP write-error / disconnect cancellation (`on_chunk -> false`).
//! - Supports `top_p`, UTF-8-safe `stop` sequences, and OpenAI `tools` / `tool_calls`.
//! - Strictly `#![forbid(unsafe_code)]`, `0` external dependencies (`std::net::TcpListener` +
//!   `daehan_core::json_mini`).

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use daehan_contract::{
    IpcControlOp, IpcControlPacket, IpcLargePromptPayload, KvQuantMode, OpenAiErrorCode,
    ProviderKind, ProviderOrigin, TaintLevel, TurnTimingsReport, IPC_FINISH_REASON_ERROR,
    IPC_MAX_GBNF_GRAMMAR_BYTES,
};
use daehan_core::{
    allows_hippocampus_or_sleep_write, format_multiturn_chatml_messages, json_escape_str,
    json_schema_gbnf::compile_response_format_to_gbnf_source, parse_json, BackendCapabilities,
    BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    BackendToolCall, BackendToolDef, CascadeRouteDecision, CascadeRouterPolicy,
    ExtendedSamplingParams, GbnfGrammar, InferenceBackendPort, JsonValue, ModelDescriptor,
    StreamTokenChunk, TokenLogprobEntry, ToolChoicePolicy,
};
use crate::apps::saebyeok::{
    compute_healthz_hmac, evaluate_pre_body_shield, load_bearer_token_file_strict,
    load_or_create_health_hmac_key, now_unix_secs, read_ros2_state_http_response,
    required_scope_for_route, resolve_wire_model_alias, validate_loopback_bind_addr, AuthFailure,
    AuthFailureLimiter, GatewayProfile, ModelPinError, ModelPinRegistry, PerTokenRateLimiter,
    PreBodyHead, RouteScopeRequirement, ScopeMask, TokenRecord, TokenStore, TokenStoreSnapshot,
    SCOPE_ADMIN, SCOPE_INFER, TOKEN_PREFIX_DAEHAN, TOKEN_PREFIX_SAEBYEOK, TOKEN_WIRE_LEN,
};
use crate::apps::vlm::{
    smart_resize_for_slot_cap, MAX_IMAGES_PER_REQUEST, MAX_MULTIMODAL_BODY_BYTES,
};
use crate::openai_wire::{
    estimate_reasoning_tokens, format_health_json, format_logprobs_openai_json,
    format_timings_json, format_tool_call_sse_delta_chunks, format_usage_json,
    format_wire_error_json, http_status_text, map_backend_error_to_wire,
    parse_bare_xml_tool_calls_with_declared_tools, parse_chat_request_v36,
    parse_structured_tool_calls_safe, probe_tcp_peer_disconnected, resolve_coding_model_alias,
    split_non_stream_reasoning, validate_http_json_body_bounds, GatewayAdmissionControl,
    SseReasoningAndToolSplitter, CODING_MODEL_ALIASES, DEFAULT_QUEUE_TIMEOUT_SECS,
    MAX_OPENAI_BODY_BYTES,
};
use daehan_gate::{
    sha256, ActionPacket, ApprovalToken, ChannelKind, DaehanGate, GateError, GateOutcome,
    TaintSource,
};
use daehand::{
    derive_multi_sensory_ring_path, send_control_over_shared_ipc,
    send_large_prompt_over_shared_ipc, send_large_prompt_stream_over_shared_ipc,
    MultiSlotSensoryRing, NativeDaehanBackend, SharedIpcRing, DEFAULT_SHARED_RING_SLOTS,
};

/// Default environment variable read by `daehanctl` for optional companion/OpenAI bearer auth
/// (strictly owned by `daehanctl`; never passed to air-gapped `daehand`).
pub const DEFAULT_OPENAI_API_KEY_ENV: &str = "DAEHAN_OPENAI_API_KEY";

/// Control-plane backend selector for `daehanctl serve-openai`.
///
/// Air-gapped `daehand` supports only local native compute (`DaemonBackendMode::Native`);
/// optional loopback companion forwarding (`--backend openai`) lives strictly in `daehanctl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OpenAiServerBackendMode {
    #[default]
    Native,
    LocalCompanion,
}

impl OpenAiServerBackendMode {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "daehan" => Ok(Self::Native),
            "openai" | "companion" | "local-companion" => Ok(Self::LocalCompanion),
            other => Err(format!(
                "invalid --backend '{other}' (expected 'native' or 'openai')"
            )),
        }
    }
}

use crate::agent_compat::{
    handle_anthropic_messages_routed_with_timings, parse_anthropic_messages_request_v36,
};
use crate::agent_compat_responses::{
    handle_openai_responses_routed_with_timings, parse_openai_responses_request_v36,
};
use crate::apps::solace::{
    handle_solace_route, query_live_vram_free_pct, read_linux_psi_10ms_pct, SolaceBridgeState,
    SolaceRuntimeContext,
};
use crate::handoff_cmd::{
    handle_http_handoff_export, handle_http_handoff_import, HandoffHttpContext,
};
use crate::http_gateway_util::{
    build_routed_turn_request, classify_ipc_backend_error, format_openai_error_json,
    map_backend_err_status, unix_epoch_secs, validate_gateway_infer_request, write_http_json,
    write_http_json_with_origin, ParsedHttpHead,
};
use crate::providers::local_companion::{LocalCompanionClient, LocalCompanionConfig};
use crate::providers::{CascadeDispatchError, CascadeRouter, HEADER_APPROVAL_TOKEN};
use crate::systemone_http::{
    default_gateway_latent_shm, handle_embeddings_http, handle_systemone_http,
    handle_vla_latent_http,
};

/// Maximum concurrent HTTP worker threads allowed by `serve-openai` (Clause 14 bounded pool).
pub const MAX_CONCURRENT_HTTP_WORKERS: usize = 16;

/// Configuration for `daehanctl serve-openai`.
#[derive(Debug, Clone)]
pub struct OpenAiServerConfig {
    pub bind_addr: String,
    pub backend_mode: OpenAiServerBackendMode,
    pub model_dir: Option<PathBuf>,
    pub ipc_ring_path: Option<PathBuf>,
    pub sensory_ring_path: Option<PathBuf>,
    pub openai_endpoint: Option<String>,
    pub openai_model: Option<String>,
    pub openai_api_key_env: String,
    pub prefer_sim: bool,
    pub max_seq_len: usize,
    pub max_requests: Option<u64>,
    pub gate_agent_sock: Option<PathBuf>,
    pub hmac_key_file: Option<PathBuf>,
    pub cascade_policy: CascadeRouterPolicy,
    pub workspace_root: Option<PathBuf>,
    /// Bounded wait-queue timeout in seconds when inference slots are saturated (`0` = immediate `503`).
    pub queue_timeout_secs: u64,
    /// Active KV cache quantization mode (`rht_int8` default or `f32` opt-out).
    pub kv_quant_mode: KvQuantMode,
    /// Maximum concurrent active inference slots guarded by the FIFO admission queue.
    pub max_infer_slots: u32,
    /// Gateway security profile (`desktop` default; `saebyeok` hardened robotics/gateway mode).
    pub profile: GatewayProfile,
    /// Optional path to `0600` `dht_`/`sbt_` token store JSON (enables `saebyeok` profile + RBAC).
    pub token_store_path: Option<PathBuf>,
    /// Optional path to a `0600` bearer token file (`dht_`/`sbt_`) or `TokenStore` JSON file used
    /// strictly to authenticate `SCOPE_ADMIN` requests on `/v1/handoff/{export,import}` without
    /// switching `desktop`/`coding` profile into `saebyeok`.
    pub handoff_token_file: Option<PathBuf>,
    /// Optional path to `models.toml` SHA-256 artifact pin registry verified at startup & load.
    pub models_pin_path: Option<PathBuf>,
    /// Optional path override for read-only `GET /v1/ros2/state` snapshot file.
    pub ros2_state_file: Option<PathBuf>,
    /// Explicit `--allow-host` hostnames/authorities permitted by the Pre-Body `Host`/`Origin` shield.
    pub allowed_hosts: Vec<String>,
    /// Optional `0600` 32-byte HMAC key file for `/healthz?n=<nonce>` proofs.
    pub health_hmac_key_file: Option<PathBuf>,
    /// Optional per-token sliding-window request rate limit (requests per 60 s window).
    pub rate_limit_per_min: Option<usize>,
    /// Enable coding-agent DX defaults (`include_usage` default ON in SSE, coding aliases,
    /// coding profile metadata in `/v1/models`) while keeping `Desktop` security invariants.
    pub coding_dx: bool,
}

impl Default for OpenAiServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_owned(),
            backend_mode: OpenAiServerBackendMode::Native,
            model_dir: None,
            ipc_ring_path: None,
            sensory_ring_path: None,
            openai_endpoint: None,
            openai_model: None,
            openai_api_key_env: DEFAULT_OPENAI_API_KEY_ENV.to_owned(),
            prefer_sim: false,
            max_seq_len: 32_768,
            max_requests: None,
            gate_agent_sock: None,
            hmac_key_file: None,
            cascade_policy: CascadeRouterPolicy::default(),
            workspace_root: None,
            queue_timeout_secs: DEFAULT_QUEUE_TIMEOUT_SECS,
            kv_quant_mode: KvQuantMode::RhtInt8,
            max_infer_slots: 1,
            profile: GatewayProfile::Desktop,
            token_store_path: None,
            handoff_token_file: None,
            models_pin_path: None,
            ros2_state_file: None,
            allowed_hosts: Vec::new(),
            health_hmac_key_file: None,
            rate_limit_per_min: None,
            coding_dx: false,
        }
    }
}

/// Enforce `U3-5` zero-escape `ExternalUntrusted` tool-call confinement inside `daehan-gated`:
/// raises the gate's monotonic taint lattice before submitting `packet`, unconditionally requiring
/// single-use physical-click HMAC approval on `approve.sock` and `TxJournal` rollback on `Tier 2+`.
pub fn submit_routed_tool_call_to_gate(
    origin: ProviderOrigin,
    gate: &mut DaehanGate,
    session_id: &str,
    channel: ChannelKind,
    packet: &ActionPacket,
    approval: Option<&ApprovalToken>,
    now_mono_ms: u64,
) -> Result<GateOutcome, GateError> {
    if origin == ProviderOrigin::ExternalUntrusted {
        gate.record_untrusted_read(session_id, TaintSource::ExternalNetworkRead, now_mono_ms);
    }
    gate.submit_action(session_id, channel, packet, approval, now_mono_ms)
}

fn serialize_tool_defs_json(tools: &[BackendToolDef]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let items: Vec<String> = tools
        .iter()
        .map(|t| {
            let params = if t.parameters_json.trim().is_empty() {
                "{}"
            } else {
                t.parameters_json.trim()
            };
            format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{params}}}}}",
                json_escape_str(&t.name),
                json_escape_str(&t.description),
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn parse_tool_calls_from_ipc_json(raw: &str) -> Vec<BackendToolCall> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Ok(JsonValue::Array(arr)) = parse_json(trimmed) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("call_ipc_{idx}"), str::to_owned);
        let name = item
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let arguments_json = match item.get("arguments") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(other) => other.to_json_string(),
            None => "{}".to_owned(),
        };
        if !name.is_empty() {
            out.push(BackendToolCall {
                id,
                name,
                arguments_json,
            });
        }
    }
    out
}

fn finish_code_to_reason(code: u8) -> BackendFinishReason {
    match code {
        2 => BackendFinishReason::Length,
        3 => BackendFinishReason::ToolCalls,
        4 => BackendFinishReason::Cancelled,
        _ => BackendFinishReason::Stop,
    }
}

/// Thin [`InferenceBackendPort`] bridge forwarding OpenAI requests to a resident `daehand` daemon
/// over `MAP_SHARED` `SharedIpcRing` (`--ipc-ring <PATH>`) using `DHFR` (`<= 4 MiB`), `DHST`
/// per-token streaming, and live `HotSwapModel` / `UnloadModel` control ops.
pub struct IpcRingOpenAiBackend {
    ipc_ring_path: PathBuf,
    model_id: RwLock<String>,
    req_seq: AtomicU64,
    multimodal_stage_lock: Mutex<()>,
    last_turn_timings: RwLock<TurnTimingsReport>,
    last_kv_free_pct: RwLock<f32>,
}

impl IpcRingOpenAiBackend {
    #[must_use]
    pub fn new(ipc_ring_path: PathBuf, model_id: impl Into<String>) -> Self {
        Self {
            ipc_ring_path,
            model_id: RwLock::new(model_id.into()),
            req_seq: AtomicU64::new(1),
            multimodal_stage_lock: Mutex::new(()),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
        }
    }

    #[must_use]
    pub fn last_turn_timings(&self) -> TurnTimingsReport {
        self.last_turn_timings
            .read()
            .map(|g| *g)
            .unwrap_or_default()
    }

    #[must_use]
    pub fn last_kv_free_pct(&self) -> f32 {
        self.last_kv_free_pct.read().map(|g| *g).unwrap_or(100.0)
    }

    #[must_use]
    pub fn ipc_ring_path(&self) -> &Path {
        &self.ipc_ring_path
    }

    fn current_model_id(&self) -> String {
        self.model_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "daehan-resident".to_owned())
    }

    /// Stage any multimodal `RgbImage`s attached to `req.messages` into temporary `ipc_0..ipc_7`
    /// slots of `<ipc_ring_dir>/sensory_multi.ring` so `--ipc-ring` shares the exact same
    /// multimodal vision pipeline as `--model-dir`.
    pub fn stage_multimodal_images(
        &self,
        req: &BackendInferRequest,
    ) -> Result<Vec<String>, BackendError> {
        let images: Vec<&daehan_core::RgbImage> =
            req.messages.iter().flat_map(|m| m.images.iter()).collect();
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() > MAX_IMAGES_PER_REQUEST {
            return Err(BackendError::InvalidRequest(format!(
                "too many images ({}) for IPC sensory_multi.ring staging (max {MAX_IMAGES_PER_REQUEST})",
                images.len()
            )));
        }
        let _stage_guard = self
            .multimodal_stage_lock
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("multimodal stage lock poisoned".to_owned()))?;
        let sensory_path = derive_multi_sensory_ring_path(&self.ipc_ring_path);
        let ring = MultiSlotSensoryRing::create_or_open_default(&sensory_path).map_err(|e| {
            BackendError::BackendUnavailable(format!(
                "failed to open sensory_multi.ring for IPC image staging: {e}"
            ))
        })?;
        let now_ns = unix_epoch_secs().saturating_mul(1_000_000_000);
        let cap = ring.slot_payload_cap();
        // v3.7 zero-copy fast path: reuse sensory://screen when identical without ipc_0 re-copy.
        if images.len() == 1 {
            let img = images[0];
            if let Ok(snap) = ring.read_rgb24("screen") {
                if snap.width as usize == img.width
                    && snap.height as usize == img.height
                    && snap.rgb24 == img.data
                {
                    return Ok(vec!["screen".to_owned()]);
                }
            }
        }
        let mut slot_names = Vec::with_capacity(images.len());
        for (idx, img) in images.into_iter().enumerate() {
            let slot_name = format!("ipc_{idx}");
            if img.data.len() <= cap {
                ring.publish_rgb_image(&slot_name, img, now_ns)
                    .map_err(|e| BackendError::InvalidRequest(format!("stage {slot_name}: {e}")))?;
            } else {
                let (resized, _) = smart_resize_for_slot_cap(img, cap)
                    .map_err(|e| BackendError::InvalidRequest(format!("resize {slot_name}: {e}")))?;
                ring.publish_rgb_image(&slot_name, &resized, now_ns)
                    .map_err(|e| BackendError::InvalidRequest(format!("stage {slot_name}: {e}")))?;
            }
            slot_names.push(slot_name);
        }
        Ok(slot_names)
    }

    /// Build a framed `IpcLargePromptPayload` preserving `<tool_call>` / `<tool_response>` and
    /// ChatML multi-turn boundaries via `format_multiturn_chatml_messages`, with separated
    /// `system_utf8` (for `PrefixStateSnapshot` cache parity) and `tool_choice_utf8`.
    #[must_use]
    pub fn build_large_prompt(
        &self,
        req: &BackendInferRequest,
        stream: bool,
        sensory_slots: Vec<String>,
    ) -> IpcLargePromptPayload {
        let (sys_opt, body) = format_multiturn_chatml_messages(&req.messages);
        let system_utf8 = sys_opt.unwrap_or_default();
        let tool_choice_utf8 = match &req.tool_choice {
            ToolChoicePolicy::Auto => String::new(),
            ToolChoicePolicy::None => "none".to_owned(),
            ToolChoicePolicy::Required => "required".to_owned(),
            ToolChoicePolicy::Named(name) => format!("named:{}", name.trim()),
        };
        let temp_milli = (req.temperature.clamp(0.0, 2.0) * 1000.0).round() as u16;
        let top_p_milli = (req.top_p.clamp(0.0, 1.0) * 1000.0).round() as u16;
        IpcLargePromptPayload {
            request_id: self.req_seq.fetch_add(1, Ordering::Relaxed),
            max_new_tokens: req.max_tokens.max(1),
            temperature_milli: temp_milli,
            top_p_milli,
            tainted: false,
            stream,
            enable_thinking: req.enable_thinking,
            seed: req.seed,
            model_id: req.model_id.clone(),
            prompt_utf8: body,
            stop_sequences: req.stop_sequences.clone(),
            tools_json: serialize_tool_defs_json(&req.tools),
            sensory_slots,
            system_utf8,
            tool_choice_utf8,
            top_logprobs: req.top_logprobs,
            allowed_token_ids: req.allowed_token_ids.clone(),
            gbnf_grammar_utf8: req.gbnf_grammar.clone().unwrap_or_default(),
        }
    }
}

impl InferenceBackendPort for IpcRingOpenAiBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        let id = self.current_model_id();
        Ok(vec![ModelDescriptor {
            id: id.clone(),
            display_name: format!("{id} (Resident daehand IPC)"),
            backend: BackendKind::NativeDaehan,
            arch_spec: None,
            capabilities: self.capabilities(),
            quantization_label: "daehand-ipc".to_owned(),
        }])
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: true,
            supports_speculative: true,
            supports_ple: true,
            max_context_tokens: 32_768,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        validate_gateway_infer_request(req)?;
        let t0 = Instant::now();
        let sensory_slots = self.stage_multimodal_images(req)?;
        let payload = self.build_large_prompt(req, false, sensory_slots);
        let (resp, rtt_ms) =
            send_large_prompt_over_shared_ipc(&self.ipc_ring_path, &payload, Duration::from_secs(180))
                .map_err(BackendError::BackendUnavailable)?;
        // GATE-20: Prefer explicit out-of-band error flag; only apply legacy "ERROR:" fallback
        // for daehand's zero-token cancelled error sentinel so normal LLM text starting with "ERROR:" passes through!
        let is_legacy_err = resp.finish_reason_code == 4
            && resp.prompt_tokens == 0
            && resp.completion_tokens == 0
            && resp.text_utf8.starts_with("ERROR:");
        if resp.is_error() || is_legacy_err {
            return Err(classify_ipc_backend_error(&resp.text_utf8));
        }
        if let Some(timings) = resp.timings {
            if let Ok(mut g) = self.last_turn_timings.write() {
                *g = timings;
            }
            if let Ok(mut g) = self.last_kv_free_pct.write() {
                *g = resp.kv_free_pct;
            }
        }
        let tool_calls = parse_tool_calls_from_ipc_json(&resp.tool_calls_json);
        let finish_reason = if !tool_calls.is_empty() {
            BackendFinishReason::ToolCalls
        } else {
            finish_code_to_reason(resp.finish_reason_code)
        };
        let elapsed_ms = rtt_ms.max(t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let tps = f64::from(resp.completion_tokens) * 1000.0 / elapsed_ms;
        let first_token_logprobs = resp
            .first_token_logprobs
            .into_iter()
            .map(|e| TokenLogprobEntry {
                token_id: e.token_id,
                token_utf8: String::from_utf8_lossy(&e.token_bytes).into_owned(),
                logprob: e.logprob_f32,
            })
            .collect();
        Ok(BackendInferResponse {
            model_id: self.current_model_id(),
            content: resp.text_utf8,
            tool_calls,
            finish_reason,
            prompt_tokens: resp.prompt_tokens,
            completion_tokens: resp.completion_tokens,
            elapsed_ms,
            tokens_per_sec: tps,
            first_token_logprobs,
        })
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        validate_gateway_infer_request(req)?;
        let t0 = Instant::now();
        let sensory_slots = self.stage_multimodal_images(req)?;
        let payload = self.build_large_prompt(req, true, sensory_slots);
        let mut content = String::new();
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;
        let mut finish_reason = BackendFinishReason::Stop;
        let mut error_msg: Option<String> = None;

        send_large_prompt_stream_over_shared_ipc(
            &self.ipc_ring_path,
            &payload,
            Duration::from_secs(180),
            |delta| {
                // GATE-20: Prefer explicit IPC_FINISH_REASON_ERROR flag; narrow legacy sentinel fallback.
                let is_legacy_err = delta.is_final
                    && delta.finish_reason_code == 4
                    && delta.prompt_tokens == 0
                    && delta.completion_tokens == 0
                    && delta.text_delta.starts_with("ERROR:");
                if delta.is_error() || delta.finish_reason_code == IPC_FINISH_REASON_ERROR || is_legacy_err {
                    error_msg = Some(delta.text_delta.clone());
                    return false;
                }
                if !delta.text_delta.is_empty() {
                    content.push_str(&delta.text_delta);
                }
                if delta.prompt_tokens > 0 {
                    prompt_tokens = delta.prompt_tokens;
                }
                if delta.completion_tokens > 0 {
                    completion_tokens = delta.completion_tokens;
                }
                if delta.is_final {
                    finish_reason = finish_code_to_reason(delta.finish_reason_code);
                }
                let chunk = StreamTokenChunk {
                    token_id: delta.token_id,
                    text_delta: delta.text_delta.clone(),
                    is_final: delta.is_final,
                    finish_reason: if delta.is_final {
                        Some(finish_reason.as_str().to_owned())
                    } else {
                        None
                    },
                    prompt_tokens,
                    completion_tokens,
                };
                let keep = on_chunk(&chunk);
                if !keep && !delta.is_final {
                    finish_reason = BackendFinishReason::Cancelled;
                }
                keep
            },
        )
        .map_err(BackendError::BackendUnavailable)?;

        if let Some(err) = error_msg {
            return Err(classify_ipc_backend_error(&err));
        }

        let (thinking, visible) = split_non_stream_reasoning(&content);
        let (cleaned_visible, tool_calls) = if !matches!(req.tool_choice, ToolChoicePolicy::None) {
            let (mut cleaned, mut parsed) =
                parse_structured_tool_calls_safe(&visible, &req.tools, &req.tool_choice);
            if parsed.is_empty() && !req.tools.is_empty() && visible.contains("<function=") {
                (cleaned, parsed) = parse_bare_xml_tool_calls_with_declared_tools(
                    &visible,
                    &req.tools,
                    &req.tool_choice,
                );
            }
            (cleaned, parsed)
        } else {
            (visible, Vec::new())
        };
        let final_content = if tool_calls.is_empty() {
            content
        } else if thinking.is_empty() {
            cleaned_visible
        } else if cleaned_visible.is_empty() {
            format!("<think>{thinking}</think>")
        } else {
            format!("<think>{thinking}</think>\n{cleaned_visible}")
        };
        if !tool_calls.is_empty() && finish_reason != BackendFinishReason::Cancelled {
            finish_reason = BackendFinishReason::ToolCalls;
        }

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let tps = f64::from(completion_tokens) * 1000.0 / elapsed_ms;
        Ok(BackendInferResponse {
            model_id: self.current_model_id(),
            content: final_content,
            tool_calls,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
            tokens_per_sec: tps,
            first_token_logprobs: Vec::new(),
        })
    }

    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let pkt = IpcControlPacket {
            op: IpcControlOp::HotSwapModel,
            request_id: self.req_seq.fetch_add(1, Ordering::Relaxed),
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: model_dir.to_owned(),
            image_path_utf8: String::new(),
        };
        let (resp, _) =
            send_control_over_shared_ipc(&self.ipc_ring_path, &pkt, Duration::from_secs(240))
                .map_err(BackendError::BackendUnavailable)?;
        if resp.text_utf8.starts_with("ERROR:") {
            return Err(BackendError::InferenceFailed(resp.text_utf8));
        }
        let new_id = parse_json(&resp.text_utf8)
            .ok()
            .and_then(|v| v.get("model").and_then(JsonValue::as_str).map(str::to_owned))
            .unwrap_or_else(|| {
                PathBuf::from(model_dir)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("daehan-resident")
                    .to_owned()
            });
        if let Ok(mut g) = self.model_id.write() {
            *g = new_id.clone();
        }
        Ok(ModelDescriptor {
            id: new_id.clone(),
            display_name: format!("{new_id} (Resident daehand IPC)"),
            backend: BackendKind::NativeDaehan,
            arch_spec: None,
            capabilities: self.capabilities(),
            quantization_label: "daehand-ipc".to_owned(),
        })
    }

    fn unload_model(&self) -> Result<(), BackendError> {
        let pkt = IpcControlPacket {
            op: IpcControlOp::UnloadModel,
            request_id: self.req_seq.fetch_add(1, Ordering::Relaxed),
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        };
        let (resp, _) =
            send_control_over_shared_ipc(&self.ipc_ring_path, &pkt, Duration::from_secs(30))
                .map_err(BackendError::BackendUnavailable)?;
        if resp.text_utf8.starts_with("ERROR:") {
            return Err(BackendError::InferenceFailed(resp.text_utf8));
        }
        Ok(())
    }

    fn embed_hidden_state(&self, text: &str) -> Result<Vec<f32>, BackendError> {
        let pkt = IpcControlPacket {
            op: IpcControlOp::EmbedLatentSubgoal,
            request_id: self.req_seq.fetch_add(1, Ordering::Relaxed),
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: text.to_owned(),
            image_path_utf8: String::new(),
        };
        let (resp, _) =
            send_control_over_shared_ipc(&self.ipc_ring_path, &pkt, Duration::from_secs(60))
                .map_err(BackendError::BackendUnavailable)?;
        if resp.text_utf8.starts_with("ERROR:") {
            return Err(BackendError::InferenceFailed(resp.text_utf8));
        }
        let val = parse_json(&resp.text_utf8).map_err(|e| {
            BackendError::InferenceFailed(format!("EmbedLatentSubgoal invalid JSON: {e}"))
        })?;
        let arr = val
            .get("h_lang_f32")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                BackendError::InferenceFailed(
                    "EmbedLatentSubgoal response missing h_lang_f32".to_owned(),
                )
            })?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let f = item.as_f64().ok_or_else(|| {
                BackendError::InferenceFailed("EmbedLatentSubgoal non-numeric vector".to_owned())
            })?;
            out.push(f as f32);
        }
        Ok(out)
    }

    fn health_check(&self) -> Result<(), BackendError> {
        // Non-blocking lock-free shared-ring header check so `/v1/health` NEVER stalls behind
        // an active generation in `daehand`!
        let ring = SharedIpcRing::open_client(&self.ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
            .map_err(|e| BackendError::BackendUnavailable(e.to_string()))?;
        if ring.daemon_pid() == 0 || ring.shutdown_requested() {
            return Err(BackendError::BackendUnavailable(
                "resident daehand not active".to_owned(),
            ));
        }
        #[cfg(target_os = "linux")]
        {
            let pid = ring.daemon_pid();
            if !Path::new(&format!("/proc/{pid}")).exists() {
                return Err(BackendError::BackendUnavailable(
                    "DAEMON_UNAVAILABLE: resident daehand process is not running".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

fn build_backend_with_native(
    cfg: &OpenAiServerConfig,
) -> Result<
    (
        Arc<dyn InferenceBackendPort>,
        Option<Arc<NativeDaehanBackend>>,
        Option<Arc<IpcRingOpenAiBackend>>,
        String,
    ),
    String,
> {
    if (cfg.profile.is_saebyeok() || cfg.token_store_path.is_some())
        && cfg.backend_mode != OpenAiServerBackendMode::Native
    {
        return Err(
            "saebyeok profile rejects external/companion --backend openai fail-closed; use local --model-dir or --ipc-ring"
                .to_owned(),
        );
    }
    if cfg.backend_mode == OpenAiServerBackendMode::LocalCompanion {
        let ep = cfg
            .openai_endpoint
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or("--openai-endpoint <URL> is required with --backend openai")?;
        let model = cfg
            .openai_model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or("--openai-model <NAME> is required with --backend openai")?;
        let mut comp_cfg = LocalCompanionConfig::new(ep, model);
        comp_cfg.api_key_env = cfg.openai_api_key_env.clone();
        comp_cfg.self_bind_addr = Some(cfg.bind_addr.clone());
        let backend = LocalCompanionClient::new(comp_cfg).map_err(|e| e.to_string())?;
        return Ok((Arc::new(backend), None, None, model.to_owned()));
    }

    if let Some(ref model_dir) = cfg.model_dir {
        let backend = Arc::new(NativeDaehanBackend::load_with_options(
            model_dir,
            cfg.prefer_sim,
            cfg.max_seq_len,
            daehan_core::DEFAULT_VRAM_HEADROOM_PCT,
            cfg.kv_quant_mode,
        )?);
        let default_id = backend.model_id();
        let dyn_port: Arc<dyn InferenceBackendPort> = backend.clone();
        return Ok((dyn_port, Some(backend), None, default_id));
    }

    if let Some(ref ipc_ring) = cfg.ipc_ring_path {
        let backend = Arc::new(IpcRingOpenAiBackend::new(
            ipc_ring.clone(),
            "daehan-resident",
        ));
        let dyn_port: Arc<dyn InferenceBackendPort> = backend.clone();
        return Ok((dyn_port, None, Some(backend), "daehan-resident".to_owned()));
    }

    Err("serve-openai requires --model-dir <DIR>, --ipc-ring <PATH>, or --backend openai --openai-endpoint <URL> --openai-model <NAME>".to_owned())
}

fn format_tool_calls_openai_json(tool_calls: &[BackendToolCall]) -> String {
    let items: Vec<String> = tool_calls
        .iter()
        .enumerate()
        .map(|(idx, tc)| {
            format!(
                "{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                json_escape_str(&tc.id),
                json_escape_str(&tc.name),
                json_escape_str(&tc.arguments_json),
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

/// Strict HTTP DoS defense caps for `daehanctl serve-openai` (`docs/INVARIANTS.md` Clause 11).
const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADERS: usize = 128;
const MAX_TOTAL_HEADER_BYTES: usize = 64 * 1024;
const MAX_REQUEST_BODY_BYTES: usize = MAX_OPENAI_BODY_BYTES;
const CLIENT_READ_TIMEOUT_SECS: u64 = 15;
const CLIENT_WRITE_TIMEOUT_SECS: u64 = 60;
const BUSY_503_WRITE_TIMEOUT_MS: u64 = 250;

struct DeadlineTcpReader {
    stream: TcpStream,
    deadline: Instant,
}

impl DeadlineTcpReader {
    fn new(stream: TcpStream, deadline: Instant) -> Self {
        Self { stream, deadline }
    }
}

impl Read for DeadlineTcpReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let now = Instant::now();
        if now >= self.deadline {
            return Err(std::io::Error::new(
                ErrorKind::TimedOut,
                "HTTP request exceeded total wall-clock read deadline",
            ));
        }
        let rem = self
            .deadline
            .saturating_duration_since(now)
            .max(Duration::from_millis(1));
        let _ = self.stream.set_read_timeout(Some(rem));
        self.stream.read(buf)
    }
}

#[derive(Debug)]
enum HttpHeadError {
    HeaderTooLarge(&'static str),
    BadRequest(String),
    Forbidden(String),
    TimedOut,
    Io(String),
}

fn read_bounded_http_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    context: &str,
) -> Result<Option<(usize, String)>, HttpHeadError> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(|e| {
            if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                HttpHeadError::TimedOut
            } else {
                HttpHeadError::Io(format!("{context}: {e}"))
            }
        })?;
    if n == 0 {
        return Ok(None);
    }
    if n > max_bytes {
        return Err(HttpHeadError::HeaderTooLarge(
            "HTTP request line or header exceeds 8 KiB limit",
        ));
    }
    if !buf.ends_with(b"\n") {
        return Err(HttpHeadError::BadRequest(format!(
            "{context}: unexpected EOF before line terminator"
        )));
    }
    let line = String::from_utf8(buf)
        .map_err(|_| HttpHeadError::BadRequest(format!("{context}: invalid UTF-8")))?;
    Ok(Some((n, line)))
}

struct HttpHeadEnvelope {
    head: ParsedHttpHead,
    raw_query: Option<String>,
    has_transfer_encoding: bool,
    host: Option<String>,
    origin: Option<String>,
    sec_fetch_site: Option<String>,
    authorization: Option<String>,
    x_api_key: Option<String>,
    x_goog_api_key: Option<String>,
}

fn write_http_json_with_extra_headers(
    stream: &mut TcpStream,
    status_code: u16,
    status_text: &str,
    extra_headers: &[(&str, String)],
    json_body: &str,
) -> std::io::Result<()> {
    let bytes = json_body.as_bytes();
    let mut header = format!(
        "HTTP/1.1 {status_code} {status_text}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         X-Daehan-Server: daehanctl\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n",
        bytes.len()
    );
    for (k, v) in extra_headers {
        header.push_str(k);
        header.push_str(": ");
        header.push_str(v);
        header.push_str("\r\n");
    }
    header.push_str("Connection: close\r\n\r\n");
    stream.write_all(header.as_bytes())?;
    stream.write_all(bytes)?;
    stream.flush()
}

fn read_http_request_head_envelope<R: BufRead>(
    reader: &mut R,
) -> Result<Option<HttpHeadEnvelope>, HttpHeadError> {
    let Some((req_n, req_line)) =
        read_bounded_http_line(reader, MAX_REQUEST_LINE_BYTES, "read HTTP request line")?
    else {
        return Ok(None);
    };

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let raw_target = parts.next().unwrap_or("/");
    let (path, raw_query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_owned(), Some(q.to_owned())),
        None => (raw_target.to_owned(), None),
    };
    if method.is_empty() {
        return Err(HttpHeadError::BadRequest("empty HTTP request method".to_owned()));
    }

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut has_transfer_encoding = false;
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;
    let mut authorization: Option<String> = None;
    let mut x_api_key: Option<String> = None;
    let mut x_goog_api_key: Option<String> = None;
    let mut session_id: Option<String> = None;
    let mut caller_taint = TaintLevel::Clean;
    let mut raw_overflow_confirm_header: Option<String> = None;
    let mut raw_interactive_cli_header: Option<String> = None;
    let mut explicit_unattended_header: Option<bool> = None;
    let mut raw_route_mode_header: Option<String> = None;
    let mut approval_token_header: Option<String> = None;
    let mut header_count = 0usize;
    let mut total_header_bytes = req_n;
    if total_header_bytes > MAX_TOTAL_HEADER_BYTES {
        return Err(HttpHeadError::HeaderTooLarge(
            "HTTP headers exceed 64 KiB total limit",
        ));
    }

    let mut saw_end_of_headers = false;
    loop {
        let Some((n, line)) =
            read_bounded_http_line(reader, MAX_REQUEST_LINE_BYTES, "read HTTP header")?
        else {
            break;
        };
        if line == "\r\n" || line == "\n" {
            saw_end_of_headers = true;
            break;
        }
        header_count = header_count.saturating_add(1);
        if header_count > MAX_HEADERS {
            return Err(HttpHeadError::HeaderTooLarge(
                "HTTP header count exceeds 128 limit",
            ));
        }
        total_header_bytes = total_header_bytes.saturating_add(n);
        if total_header_bytes > MAX_TOTAL_HEADER_BYTES {
            return Err(HttpHeadError::HeaderTooLarge(
                "HTTP headers exceed 64 KiB total limit",
            ));
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                if content_length.is_some() {
                    return Err(HttpHeadError::BadRequest(
                        "duplicate Content-Length header rejected".to_owned(),
                    ));
                }
                let parsed = val.parse::<usize>().map_err(|_| {
                    HttpHeadError::BadRequest("invalid Content-Length header".to_owned())
                })?;
                content_length = Some(parsed);
            } else if key.eq_ignore_ascii_case("transfer-encoding") {
                has_transfer_encoding = true;
                if val.eq_ignore_ascii_case("chunked") {
                    is_chunked = true;
                }
            } else if key.eq_ignore_ascii_case("host") {
                if host.is_some() {
                    return Err(HttpHeadError::BadRequest(
                        "duplicate Host header rejected".to_owned(),
                    ));
                }
                host = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("origin") {
                if origin.is_some() {
                    return Err(HttpHeadError::BadRequest(
                        "duplicate Origin header rejected".to_owned(),
                    ));
                }
                origin = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("sec-fetch-site") {
                if sec_fetch_site.is_some() {
                    return Err(HttpHeadError::Forbidden(
                        "duplicate Sec-Fetch-Site header rejected".to_owned(),
                    ));
                }
                sec_fetch_site = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("authorization") {
                if authorization.is_some() {
                    return Err(HttpHeadError::BadRequest(
                        "duplicate Authorization header rejected".to_owned(),
                    ));
                }
                authorization = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("x-api-key") {
                if x_api_key.is_some() {
                    return Err(HttpHeadError::BadRequest(
                        "duplicate x-api-key header rejected".to_owned(),
                    ));
                }
                x_api_key = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("x-goog-api-key") {
                if x_goog_api_key.is_some() {
                    return Err(HttpHeadError::BadRequest(
                        "duplicate x-goog-api-key header rejected".to_owned(),
                    ));
                }
                x_goog_api_key = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("x-daehan-session-id") {
                if !val.is_empty() && val.len() <= 128 {
                    session_id = Some(val.to_owned());
                }
            } else if key.eq_ignore_ascii_case("x-daehan-taint") {
                match val.to_ascii_lowercase().as_str() {
                    "untrusted" | "untrustedread" | "untrusted_read" | "tainted" => {
                        caller_taint = caller_taint.join(TaintLevel::UntrustedRead);
                    }
                    "blocked" | "blockedexternal" | "blocked_external" => {
                        caller_taint = caller_taint.join(TaintLevel::BlockedExternal);
                    }
                    _ => {}
                }
            } else if key.eq_ignore_ascii_case("x-daehan-overflow-confirm") {
                raw_overflow_confirm_header = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("x-daehan-interactive-cli") {
                raw_interactive_cli_header = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case("x-daehan-unattended") {
                let lv = val.to_ascii_lowercase();
                explicit_unattended_header = Some(matches!(lv.as_str(), "true" | "1" | "yes"));
            } else if key.eq_ignore_ascii_case("x-daehan-route-mode") {
                raw_route_mode_header = Some(val.to_owned());
            } else if key.eq_ignore_ascii_case(HEADER_APPROVAL_TOKEN) {
                if approval_token_header.is_some() {
                    return Err(HttpHeadError::BadRequest(
                        "duplicate X-Daehan-Approval-Token header rejected".to_owned(),
                    ));
                }
                if !val.is_empty() && val.len() <= 512 {
                    approval_token_header = Some(val.to_owned());
                } else {
                    approval_token_header = Some(String::new());
                }
            }
        }
    }

    // GATE-11: Reject premature EOF before `\r\n\r\n` header terminator!
    if !saw_end_of_headers {
        return Err(HttpHeadError::BadRequest(
            "incomplete HTTP request headers (EOF before blank line)".to_owned(),
        ));
    }

    Ok(Some(HttpHeadEnvelope {
        head: ParsedHttpHead {
            method,
            path,
            content_length: content_length.unwrap_or(0),
            is_chunked,
            session_id,
            caller_taint,
            raw_overflow_confirm_header,
            raw_interactive_cli_header,
            explicit_unattended_header,
            raw_route_mode_header,
            approval_token_header,
        },
        raw_query,
        has_transfer_encoding,
        host,
        origin,
        sec_fetch_site,
        authorization,
        x_api_key,
        x_goog_api_key,
    }))
}

#[cfg(test)]
fn read_http_request_head<R: BufRead>(
    reader: &mut R,
) -> Result<Option<ParsedHttpHead>, HttpHeadError> {
    read_http_request_head_envelope(reader).map(|opt| opt.map(|e| e.head))
}

fn read_chunked_request_body<R: BufRead>(
    reader: &mut R,
    max_body_bytes: usize,
) -> Result<Vec<u8>, (u16, &'static str, String)> {
    let mut out = Vec::new();
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = reader
            .by_ref()
            .take((MAX_REQUEST_LINE_BYTES + 1) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|e| {
                if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                    (408, "Request Timeout", "chunked body read timed out".to_owned())
                } else {
                    (400, "Bad Request", format!("chunked body read error: {e}"))
                }
            })?;
        if n == 0 || n > MAX_REQUEST_LINE_BYTES || !line.ends_with(b"\n") {
            return Err((400, "Bad Request", "malformed chunk size line".to_owned()));
        }
        let line_str = std::str::from_utf8(&line)
            .map_err(|_| (400, "Bad Request", "invalid UTF-8 in chunk size".to_owned()))?;
        let size_hex = line_str
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if size_hex.is_empty() {
            return Err((400, "Bad Request", "empty chunk size".to_owned()));
        }
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| (400, "Bad Request", format!("invalid chunk size '{size_hex}'")))?;
        if chunk_len == 0 {
            // Drain trailer lines up to final blank line (bounded to MAX_HEADERS).
            for _ in 0..=MAX_HEADERS {
                line.clear();
                let tn = reader
                    .by_ref()
                    .take((MAX_REQUEST_LINE_BYTES + 1) as u64)
                    .read_until(b'\n', &mut line)
                    .map_err(|e| (400, "Bad Request", format!("chunk trailer read error: {e}")))?;
                if tn == 0 || line == b"\r\n" || line == b"\n" {
                    break;
                }
            }
            return Ok(out);
        }
        let next_total = out
            .len()
            .checked_add(chunk_len)
            .ok_or_else(|| (413, "Payload Too Large", "chunked body overflow".to_owned()))?;
        if next_total > max_body_bytes {
            return Err((
                413,
                "Payload Too Large",
                format!("chunked request body exceeds {max_body_bytes} B limit"),
            ));
        }
        let start_len = out.len();
        out.resize(next_total, 0);
        reader
            .read_exact(&mut out[start_len..next_total])
            .map_err(|e| (400, "Bad Request", format!("truncated chunk payload: {e}")))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|e| (400, "Bad Request", format!("truncated chunk CRLF: {e}")))?;
        if crlf != *b"\r\n" {
            return Err((
                400,
                "Bad Request",
                "malformed chunked body (missing trailing CRLF)".to_owned(),
            ));
        }
    }
}

/// Runtime L4 `apps::saebyeok` security state shared across HTTP worker threads.
pub struct SaebyeokGatewaySecurity {
    pub profile: GatewayProfile,
    pub allowed_hosts: Vec<String>,
    pub token_store: Option<Arc<TokenStore>>,
    pub auth_limiter: Arc<AuthFailureLimiter>,
    pub token_rate_limiter: Arc<PerTokenRateLimiter>,
    pub model_pins: Option<Arc<ModelPinRegistry>>,
    pub health_hmac_key: Option<[u8; 32]>,
    pub ros2_state_file: Option<PathBuf>,
    pub multimodal_stage_lock: Arc<Mutex<()>>,
}

impl SaebyeokGatewaySecurity {
    #[must_use]
    pub fn desktop_default() -> Self {
        Self {
            profile: GatewayProfile::Desktop,
            allowed_hosts: Vec::new(),
            token_store: None,
            auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
            token_rate_limiter: Arc::new(PerTokenRateLimiter::default_config()),
            model_pins: None,
            health_hmac_key: None,
            ros2_state_file: None,
            multimodal_stage_lock: Arc::new(Mutex::new(())),
        }
    }
}

struct ServerState {
    backend: Arc<dyn InferenceBackendPort>,
    native_backend: Option<Arc<NativeDaehanBackend>>,
    ipc_backend: Option<Arc<IpcRingOpenAiBackend>>,
    sensory_ring_path: Option<PathBuf>,
    default_model_id: RwLock<String>,
    req_counter: AtomicU64,
    active_workers: AtomicUsize,
    shutdown_flag: Arc<AtomicBool>,
    solace: Arc<SolaceBridgeState>,
    router: Arc<CascadeRouter>,
    admission: Arc<GatewayAdmissionControl>,
    queue_timeout: Duration,
    security: Arc<SaebyeokGatewaySecurity>,
    workspace_root: Option<PathBuf>,
    coding_dx: bool,
}

struct WorkerSlotGuard {
    counter: Arc<ServerState>,
}

impl Drop for WorkerSlotGuard {
    fn drop(&mut self) {
        self.counter.active_workers.fetch_sub(1, Ordering::AcqRel);
    }
}

fn is_control_peer_allowed(peer_addr: Option<SocketAddr>) -> bool {
    peer_addr.is_some_and(|a| a.ip().is_loopback())
}

/// Dispatch a `/v1/chat/completions` turn (streaming or non-streaming) while enforcing
/// [`CascadeRouter`] policy, taint latching, `403`/`422`/`409` gates, and
/// `allows_hippocampus_or_sleep_write` BEFORE invoking `NativeDaehanBackend`'s extended sampling.
pub(crate) fn dispatch_chat_turn_with_extended_sampling(
    router: &CascadeRouter,
    backend: &dyn InferenceBackendPort,
    native_backend: Option<&NativeDaehanBackend>,
    routed_req: &crate::providers::RoutedTurnRequest,
    extended_sampling: ExtendedSamplingParams,
    stream_cb: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
) -> Result<crate::providers::RoutedTurnResponse, CascadeDispatchError> {
    let has_ext_params = extended_sampling.min_p > 0.0
        || extended_sampling.presence_penalty != 0.0
        || extended_sampling.frequency_penalty != 0.0
        || (extended_sampling.repetition_penalty - 1.0).abs() > 1e-6;
    if has_ext_params && routed_req.mode_override.is_none() {
        if let Some(nb) = native_backend {
            let _ = router.record_session_taint(&routed_req.session_id, routed_req.caller_taint_hint);
            match router.plan_route(routed_req) {
                CascadeRouteDecision::RejectExplicitExternal {
                    http_status,
                    verdict,
                    reason,
                } => {
                    return Err(CascadeDispatchError::Rejected {
                        http_status,
                        verdict,
                        reason,
                    });
                }
                CascadeRouteDecision::RequireUserOverflowConfirm {
                    prompt_tokens,
                    local_max_context_tokens,
                    ..
                } => {
                    return Err(CascadeDispatchError::RequireUserOverflowConfirm {
                        prompt_tokens,
                        local_max_context_tokens,
                    });
                }
                CascadeRouteDecision::DispatchLocalDaehand {
                    clamped_from_external,
                    ..
                } => {
                    let response = nb
                        .infer_with_extended_sampling(
                            &routed_req.infer_req,
                            Some(extended_sampling),
                            stream_cb,
                        )
                        .map_err(CascadeDispatchError::Backend)?;
                    let taint_after = router.session_taint(&routed_req.session_id);
                    return Ok(crate::providers::RoutedTurnResponse {
                        provider_kind: ProviderKind::LocalDaehand,
                        origin: ProviderOrigin::LocalAirGapped,
                        session_taint_after: taint_after,
                        clamped_from_external,
                        hippocampus_or_sleep_write_allowed: allows_hippocampus_or_sleep_write(
                            ProviderOrigin::LocalAirGapped,
                            taint_after,
                        ),
                        response,
                    });
                }
                CascadeRouteDecision::DispatchCloudHttps { .. }
                | CascadeRouteDecision::DispatchManualCli { .. } => {
                    // Fall through to full CascadeRouter::dispatch (cloud/CLI + failover).
                }
            }
        }
    }
    router.dispatch(backend, routed_req, stream_cb)
}

#[allow(dead_code)]
fn handle_http_connection(
    stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    shutdown_flag: &AtomicBool,
    solace: &SolaceBridgeState,
) -> Result<(), String> {
    let local_router = CascadeRouter::local_only();
    handle_http_connection_routed(
        stream,
        backend,
        default_model_id,
        req_counter,
        shutdown_flag,
        solace,
        &local_router,
    )
}

/// Handle one HTTP/1.1 client connection through the [`CascadeRouter`] + `OutboundLeakGuard`.
pub fn handle_http_connection_routed(
    stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    shutdown_flag: &AtomicBool,
    solace: &SolaceBridgeState,
    router: &CascadeRouter,
) -> Result<(), String> {
    let admission = GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8);
    handle_http_connection_v35(
        stream,
        backend,
        None,
        default_model_id,
        req_counter,
        shutdown_flag,
        solace,
        router,
        &admission,
        Duration::from_secs(DEFAULT_QUEUE_TIMEOUT_SECS),
    )
}

/// Full DAEHAN v3.5 HTTP/1.1 handler wrapper delegating to [`handle_http_connection_v36`].
pub fn handle_http_connection_v35(
    stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    native_backend: Option<&NativeDaehanBackend>,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    shutdown_flag: &AtomicBool,
    solace: &SolaceBridgeState,
    router: &CascadeRouter,
    admission: &GatewayAdmissionControl,
    queue_timeout: Duration,
) -> Result<(), String> {
    handle_http_connection_v36(
        stream,
        backend,
        native_backend,
        None,
        None,
        default_model_id,
        req_counter,
        shutdown_flag,
        solace,
        router,
        admission,
        queue_timeout,
    )
}

/// Full DAEHAN v3.6 HTTP/1.1 handler wrapper delegating to [`handle_http_connection_v38`]
/// under the default `desktop` profile (Pre-Body shield ON, zero-config loopback UX preserved).
pub fn handle_http_connection_v36(
    stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    native_backend: Option<&NativeDaehanBackend>,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    sensory_ring_path: Option<&Path>,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    shutdown_flag: &AtomicBool,
    solace: &SolaceBridgeState,
    router: &CascadeRouter,
    admission: &GatewayAdmissionControl,
    queue_timeout: Duration,
) -> Result<(), String> {
    let security = SaebyeokGatewaySecurity::desktop_default();
    handle_http_connection_v38(
        stream,
        backend,
        native_backend,
        ipc_backend,
        sensory_ring_path,
        default_model_id,
        req_counter,
        shutdown_flag,
        solace,
        router,
        admission,
        queue_timeout,
        &security,
    )
}

/// Full DAEHAN v3.8 HTTP/1.1 handler with always-on Pre-Body shield (`411/421/403/400`),
/// dual security profiles (`desktop` | `saebyeok`), `dht_`/`sbt_` RBAC + rate limiter,
/// `/v1/ros2/state`, `models.toml` pin checks, wire aliases, and serialized VLM staging.
pub fn handle_http_connection_v38(
    stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    native_backend: Option<&NativeDaehanBackend>,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    sensory_ring_path: Option<&Path>,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    shutdown_flag: &AtomicBool,
    solace: &SolaceBridgeState,
    router: &CascadeRouter,
    admission: &GatewayAdmissionControl,
    queue_timeout: Duration,
    security: &SaebyeokGatewaySecurity,
) -> Result<(), String> {
    handle_http_connection_v4(
        stream,
        backend,
        native_backend,
        ipc_backend,
        sensory_ring_path,
        default_model_id,
        req_counter,
        shutdown_flag,
        solace,
        router,
        admission,
        queue_timeout,
        security,
        false,
    )
}

/// Full DAEHAN v4.0 HTTP/1.1 handler extending [`handle_http_connection_v38`] with
/// coding-agent DX defaults (`coding_dx`).
#[allow(clippy::too_many_arguments)]
pub fn handle_http_connection_v4(
    stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    native_backend: Option<&NativeDaehanBackend>,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    sensory_ring_path: Option<&Path>,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    shutdown_flag: &AtomicBool,
    solace: &SolaceBridgeState,
    router: &CascadeRouter,
    admission: &GatewayAdmissionControl,
    queue_timeout: Duration,
    security: &SaebyeokGatewaySecurity,
    coding_dx: bool,
) -> Result<(), String> {
    handle_http_connection_v4_with_workspace(
        stream,
        backend,
        native_backend,
        ipc_backend,
        sensory_ring_path,
        default_model_id,
        req_counter,
        shutdown_flag,
        solace,
        router,
        admission,
        queue_timeout,
        security,
        coding_dx,
        None,
    )
}

/// Full DAEHAN v4.0 HTTP/1.1 handler extending [`handle_http_connection_v4`] with explicit
/// `workspace_root` confinement for `/v1/handoff/{export,import}`.
#[allow(clippy::too_many_arguments)]
pub fn handle_http_connection_v4_with_workspace(
    mut stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    native_backend: Option<&NativeDaehanBackend>,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    sensory_ring_path: Option<&Path>,
    default_model_id: &RwLock<String>,
    req_counter: &AtomicU64,
    shutdown_flag: &AtomicBool,
    solace: &SolaceBridgeState,
    router: &CascadeRouter,
    admission: &GatewayAdmissionControl,
    queue_timeout: Duration,
    security: &SaebyeokGatewaySecurity,
    coding_dx: bool,
    workspace_root: Option<&Path>,
) -> Result<(), String> {
    let res = (|| -> Result<(), String> {
    let peer_addr = stream.peer_addr().ok();
    let is_loopback_peer = is_control_peer_allowed(peer_addr);
    let read_deadline = Instant::now() + Duration::from_secs(CLIENT_READ_TIMEOUT_SECS);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(CLIENT_READ_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(CLIENT_WRITE_TIMEOUT_SECS)));

    // GATE-11: Enforce total header+body wall-clock deadline against Slowloris trickles.
    let deadline_stream = DeadlineTcpReader::new(
        stream
            .try_clone()
            .map_err(|e| format!("TcpStream clone failed: {e}"))?,
        read_deadline,
    );
    let mut reader = BufReader::new(deadline_stream);
    let env_head = match read_http_request_head_envelope(&mut reader) {
        Ok(Some(h)) => h,
        Ok(None) => return Ok(()),
        Err(HttpHeadError::HeaderTooLarge(msg)) => {
            let json = format_wire_error_json(OpenAiErrorCode::InvalidRequest, msg);
            let _ = write_http_json(&mut stream, 431, "Request Header Fields Too Large", &json);
            return Ok(());
        }
        Err(HttpHeadError::BadRequest(msg)) => {
            let json = format_wire_error_json(OpenAiErrorCode::InvalidRequest, &msg);
            let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
            return Ok(());
        }
        Err(HttpHeadError::Forbidden(msg)) => {
            let json = format!(
                "{{\"error\":{{\"code\":\"cross_origin_rejected\",\"message\":{}}}}}",
                json_escape_str(&msg),
            );
            let _ = write_http_json(&mut stream, 403, "Forbidden", &json);
            return Ok(());
        }
        Err(HttpHeadError::TimedOut) => {
            let _ = stream.set_write_timeout(Some(Duration::from_millis(BUSY_503_WRITE_TIMEOUT_MS)));
            let json = format_wire_error_json(
                OpenAiErrorCode::InvalidRequest,
                "HTTP header read timed out",
            );
            let _ = write_http_json(&mut stream, 408, "Request Timeout", &json);
            return Ok(());
        }
        Err(HttpHeadError::Io(msg)) => return Err(msg),
    };
    let head = env_head.head;
    let method = head.method.as_str();
    let path = head.path.as_str();
    let content_length = head.content_length;

    // Always-on Pre-Body HTTP Shield across ALL profiles (0 body bytes read!).
    if let Err(rej) = evaluate_pre_body_shield(
        &PreBodyHead {
            raw_query: env_head.raw_query.as_deref(),
            has_transfer_encoding: env_head.has_transfer_encoding,
            host: env_head.host.as_deref(),
            origin: env_head.origin.as_deref(),
            sec_fetch_site: env_head.sec_fetch_site.as_deref(),
        },
        &security.allowed_hosts,
    ) {
        let _ = write_http_json(&mut stream, rej.status_code, rej.status_text, &rej.json_body);
        return Ok(());
    }

    // Unauthenticated liveness probe `/healthz` + optional `?n=<nonce>` HMAC-SHA256 proof.
    if method == "GET" && path == "/healthz" {
        match env_head.raw_query.as_deref() {
            None | Some("") => {
                let json = format!(
                    "{{\"status\":\"alive\",\"service\":\"daehan-gateway\",\"profile\":{},\"proto_version\":1}}",
                    json_escape_str(security.profile.as_str())
                );
                let _ = write_http_json(&mut stream, 200, "OK", &json);
            }
            Some(q) => {
                let Some(nonce_raw) = q.strip_prefix("n=").filter(|v| !v.contains('&')) else {
                    let _ = write_http_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        "{\"error\":{\"code\":\"invalid_nonce\",\"message\":\"expected single query parameter n=<32..64 hex>\"}}",
                    );
                    return Ok(());
                };
                let Some(ref key) = security.health_hmac_key else {
                    let _ = write_http_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "{\"error\":{\"code\":\"health_hmac_not_configured\",\"message\":\"health HMAC key is not configured\"}}",
                    );
                    return Ok(());
                };
                match compute_healthz_hmac(key, nonce_raw) {
                    Ok((norm_nonce, proof)) => {
                        let json = format!(
                            "{{\"status\":\"alive\",\"service\":\"daehan-gateway\",\"profile\":{},\"nonce\":{},\"proof\":{}}}",
                            json_escape_str(security.profile.as_str()),
                            json_escape_str(&norm_nonce),
                            json_escape_str(&proof),
                        );
                        let _ = write_http_json(&mut stream, 200, "OK", &json);
                    }
                    Err(code) => {
                        let json = format!(
                            "{{\"error\":{{\"code\":{},\"message\":\"nonce must be 32..=64 ASCII hex chars\"}}}}",
                            json_escape_str(code)
                        );
                        let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
                    }
                }
            }
        }
        return Ok(());
    }

    // In `--profile saebyeok`, `/v1/shutdown` and `/shutdown` are permanently disabled (404).
    if security.profile.is_saebyeok()
        && method == "POST"
        && (path == "/v1/shutdown" || path == "/shutdown")
    {
        let _ = write_http_json(
            &mut stream,
            404,
            "Not Found",
            "{\"error\":{\"code\":\"endpoint_removed\",\"message\":\"shutdown endpoint is disabled in saebyeok profile\"}}",
        );
        return Ok(());
    }

    // Pre-Body `dht_`/`sbt_` Bearer RBAC + per-token sliding-window rate limiter in `saebyeok` profile.
    if security.profile.is_saebyeok() {
        let req_scope = match (method, path) {
            ("POST", "/v1/systemone")
            | ("POST", "/v1/embeddings")
            | ("POST", "/v1/vla/latent") => RouteScopeRequirement::AllOf(SCOPE_INFER),
            _ => required_scope_for_route(method, path),
        };
        if req_scope != RouteScopeRequirement::Unauthenticated {
            let Some(ref store) = security.token_store else {
                let _ = write_http_json_with_extra_headers(
                    &mut stream,
                    401,
                    "Unauthorized",
                    &[(
                        "WWW-Authenticate",
                        "Bearer realm=\"daehan-saebyeok\"".to_owned(),
                    )],
                    "{\"error\":{\"code\":\"token_store_unconfigured\",\"message\":\"authentication required: saebyeok profile has no token store configured\"}}",
                );
                return Ok(());
            };
            let now_s = now_unix_secs();
            match store.authenticate_headers(
                &security.auth_limiter,
                env_head.authorization.as_deref(),
                env_head.x_api_key.as_deref(),
                env_head.x_goog_api_key.as_deref(),
                now_s,
            ) {
                Ok(principal) => {
                    if !req_scope.is_satisfied_by(principal.scope_mask) {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"insufficient_scope\",\"message\":\"token lacks required 4-bit RBAC scope\",\"required_mask\":{},\"token_mask\":{}}}}}",
                            req_scope.required_bits(),
                            principal.scope_mask.bits()
                        );
                        let _ = write_http_json(&mut stream, 403, "Forbidden", &json);
                        return Ok(());
                    }
                    if let Err(retry_after_s) = security.token_rate_limiter.check_and_record(
                        &principal.token_id,
                        principal.rate_limit_per_window,
                        now_s,
                    ) {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"token_rate_limited\",\"retryable\":true,\"retry_after_s\":{retry_after_s},\"message\":\"per-token rate limit exceeded\"}}}}"
                        );
                        let _ = write_http_json_with_extra_headers(
                            &mut stream,
                            429,
                            "Too Many Requests",
                            &[("Retry-After", retry_after_s.to_string())],
                            &json,
                        );
                        return Ok(());
                    }
                }
                Err(AuthFailure::RateLimited { retry_after_s }) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"auth_rate_limited\",\"retryable\":true,\"retry_after_s\":{retry_after_s},\"message\":\"too many failed authentication attempts\"}}}}"
                    );
                    let _ = write_http_json_with_extra_headers(
                        &mut stream,
                        429,
                        "Too Many Requests",
                        &[("Retry-After", retry_after_s.to_string())],
                        &json,
                    );
                    return Ok(());
                }
                Err(err) => {
                    let (code, text) = err.http_status();
                    let json = format!(
                        "{{\"error\":{{\"code\":{},\"message\":\"authentication required\"}}}}",
                        json_escape_str(err.error_code())
                    );
                    let _ = write_http_json_with_extra_headers(
                        &mut stream,
                        code,
                        text,
                        &[(
                            "WWW-Authenticate",
                            "Bearer realm=\"daehan-saebyeok\"".to_owned(),
                        )],
                        &json,
                    );
                    return Ok(());
                }
            }
        }
    }

    let is_solace_plan = method == "POST" && path == "/v1/solace/plan";
    let is_infer_route = method == "POST"
        && matches!(
            path,
            "/v1/chat/completions" | "/v1/messages" | "/v1/responses"
        );
    let max_transport_body =
        if is_solace_plan || (is_infer_route && backend.capabilities().supports_vision) {
            MAX_MULTIMODAL_BODY_BYTES
        } else {
            MAX_REQUEST_BODY_BYTES
        };
    let body_bytes = if head.is_chunked {
        match read_chunked_request_body(&mut reader, max_transport_body) {
            Ok(b) => b,
            Err((code, status, msg)) => {
                let json = format_wire_error_json(OpenAiErrorCode::InvalidRequest, &msg);
                let _ = write_http_json(&mut stream, code, status, &json);
                return Ok(());
            }
        }
    } else {
        if content_length > max_transport_body {
            let limit_label = if max_transport_body == MAX_MULTIMODAL_BODY_BYTES {
                "32 MiB"
            } else {
                "4 MiB"
            };
            let json = format_wire_error_json(
                OpenAiErrorCode::InvalidRequest,
                &format!("request body exceeds {limit_label} limit"),
            );
            let _ = write_http_json(&mut stream, 413, "Payload Too Large", &json);
            return Ok(());
        }
        let mut buf = Vec::with_capacity(content_length.min(4096));
        if content_length > 0 {
            let read_n = reader
                .by_ref()
                .take(content_length as u64)
                .read_to_end(&mut buf)
                .map_err(|e| format!("read HTTP body: {e}"))?;
            if read_n < content_length {
                let _ = write_http_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    "{\"error\":{\"message\":\"unexpected EOF reading HTTP request body\"}}",
                );
                return Ok(());
            }
        }
        buf
    };
    let body_str = match std::str::from_utf8(&body_bytes) {
        Ok(s) => s,
        Err(_) => {
            let json = format_wire_error_json(
                OpenAiErrorCode::InvalidRequest,
                "HTTP request body must be valid UTF-8",
            );
            let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
            return Ok(());
        }
    };

    if path.starts_with("/v1/solace/") {
        let kv_free_pct = if let Some(nb) = native_backend {
            let pct = nb.last_kv_free_pct();
            admission.update_kv_free_pct(pct);
            pct
        } else if let Some(ib) = ipc_backend {
            let pct = ib.last_kv_free_pct();
            admission.update_kv_free_pct(pct);
            pct
        } else {
            admission.health_snapshot(true).kv_free_pct
        };
        let wait_stream_clone = stream.try_clone().ok();
        let disconnected_fn = || {
            wait_stream_clone
                .as_ref()
                .is_some_and(probe_tcp_peer_disconnected)
        };
        let solace_ctx = SolaceRuntimeContext {
            admission,
            queue_timeout,
            router: Some(router),
            kv_free_pct,
            vram_free_pct: query_live_vram_free_pct(),
            psi_10ms_pct: read_linux_psi_10ms_pct(),
            sensory_dir: sensory_ring_path,
            disconnected_fn: Some(&disconnected_fn),
        };
        if let Some((code, status_text, json_body)) = handle_solace_route(
            method,
            path,
            &body_str,
            peer_addr,
            backend,
            default_model_id,
            solace,
            &solace_ctx,
        ) {
            if let Some(nb) = native_backend {
                admission.update_kv_free_pct(nb.last_kv_free_pct());
            } else if let Some(ib) = ipc_backend {
                admission.update_kv_free_pct(ib.last_kv_free_pct());
            }
            let _ = write_http_json(&mut stream, code, status_text, &json_body);
            return Ok(());
        }
    }

    match (method, path) {
        ("GET", "/health") | ("GET", "/v1/health") => {
            if let Some(nb) = native_backend {
                admission.update_kv_free_pct(nb.last_kv_free_pct());
            } else if let Some(ib) = ipc_backend {
                admission.update_kv_free_pct(ib.last_kv_free_pct());
            }
            let status_ok = backend.health_check().is_ok();
            let snap = admission.health_snapshot(status_ok);
            let json = format_health_json(&snap);
            if snap.ready {
                let _ = write_http_json(&mut stream, 200, "OK", &json);
            } else {
                let _ = write_http_json(&mut stream, 503, "Service Unavailable", &json);
            }
        }
        ("POST", "/v1/shutdown") | ("POST", "/shutdown") => {
            // GATE-12: Restrict control endpoints strictly to loopback peers!
            if !is_loopback_peer {
                let _ = write_http_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    "{\"error\":{\"message\":\"control endpoint restricted to loopback peers (127.0.0.1 / ::1)\"}}",
                );
                return Ok(());
            }
            shutdown_flag.store(true, Ordering::Release);
            let _ = write_http_json(&mut stream, 200, "OK", "{\"shutdown\":true}");
        }
        ("GET", "/v1/models") => match backend.list_models() {
            Ok(models) => {
                let created = unix_epoch_secs();
                let aliases_allowed =
                    !security.profile.is_saebyeok() && security.model_pins.is_none();
                let effective_coding_dx = coding_dx && aliases_allowed;
                let profile_label = if effective_coding_dx {
                    "coding"
                } else {
                    security.profile.as_str()
                };
                let aliases_json = if aliases_allowed {
                    let items: Vec<String> =
                        CODING_MODEL_ALIASES.iter().map(|a| json_escape_str(a)).collect();
                    format!("[{}]", items.join(","))
                } else {
                    "[]".to_owned()
                };
                let entries: Vec<String> = models
                    .iter()
                    .map(|m| {
                        format!(
                            "{{\"id\":{},\"object\":\"model\",\"created\":{created},\"owned_by\":\"daehan\",\"backend\":{},\"quantization\":{},\"profile\":{},\"coding_dx\":{effective_coding_dx},\"coding_aliases\":{aliases_json}}}",
                            json_escape_str(&m.id),
                            json_escape_str(&format!("{:?}", m.backend)),
                            json_escape_str(&m.quantization_label),
                            json_escape_str(profile_label),
                        )
                    })
                    .collect();
                let json = format!(
                    "{{\"object\":\"list\",\"profile\":{},\"coding_dx\":{effective_coding_dx},\"coding_aliases\":{aliases_json},\"data\":[{}]}}",
                    json_escape_str(profile_label),
                    entries.join(",")
                );
                let _ = write_http_json(&mut stream, 200, "OK", &json);
            }
            Err(err) => {
                let (_, code, text, json) = map_backend_error_to_wire(&err);
                let _ = write_http_json(&mut stream, code, text, &json);
            }
        },
        ("GET", "/v1/ros2/state") => {
            let (code, text, json) =
                read_ros2_state_http_response(security.ros2_state_file.as_deref());
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("POST", "/v1/systemone") => {
            if let Err(wire_err) = validate_http_json_body_bounds(body_str, false) {
                let _ = write_http_json(
                    &mut stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    &wire_err.to_json(),
                );
                return Ok(());
            }
            let wait_stream_clone = stream.try_clone().ok();
            let disconnected_fn = || {
                wait_stream_clone
                    .as_ref()
                    .is_some_and(probe_tcp_peer_disconnected)
            };
            let _slot_guard = match admission.try_acquire_infer(queue_timeout, &disconnected_fn) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(
                        BUSY_503_WRITE_TIMEOUT_MS,
                    )));
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let cur_default = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "daehan".to_owned());
            let (code, text, json) = handle_systemone_http(
                body_str,
                &cur_default,
                backend,
                security.profile.is_saebyeok(),
            );
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("POST", "/v1/embeddings") => {
            if let Err(wire_err) = validate_http_json_body_bounds(body_str, false) {
                let _ = write_http_json(
                    &mut stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    &wire_err.to_json(),
                );
                return Ok(());
            }
            let wait_stream_clone = stream.try_clone().ok();
            let disconnected_fn = || {
                wait_stream_clone
                    .as_ref()
                    .is_some_and(probe_tcp_peer_disconnected)
            };
            let _slot_guard = match admission.try_acquire_infer(queue_timeout, &disconnected_fn) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(
                        BUSY_503_WRITE_TIMEOUT_MS,
                    )));
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let cur_default = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "daehan".to_owned());
            let (code, text, json) = handle_embeddings_http(
                body_str,
                &cur_default,
                backend,
                security.profile.is_saebyeok(),
            );
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("POST", "/v1/vla/latent") => {
            if let Err(wire_err) = validate_http_json_body_bounds(body_str, false) {
                let _ = write_http_json(
                    &mut stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    &wire_err.to_json(),
                );
                return Ok(());
            }
            let wait_stream_clone = stream.try_clone().ok();
            let disconnected_fn = || {
                wait_stream_clone
                    .as_ref()
                    .is_some_and(probe_tcp_peer_disconnected)
            };
            let _slot_guard = match admission.try_acquire_infer(queue_timeout, &disconnected_fn) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(
                        BUSY_503_WRITE_TIMEOUT_MS,
                    )));
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let shm_bridge = match default_gateway_latent_shm() {
                Ok(b) => b,
                Err(msg) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"shm_open_failed\",\"message\":{}}}}}",
                        json_escape_str(msg),
                    );
                    let _ = write_http_json(&mut stream, 503, "Service Unavailable", &json);
                    return Ok(());
                }
            };
            let cur_default = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "daehan".to_owned());
            let (code, text, json) = handle_vla_latent_http(
                body_str,
                &cur_default,
                backend,
                Some(shm_bridge),
                security.profile.is_saebyeok(),
            );
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("POST", "/v1/handoff/export") => {
            if !enforce_handoff_http_security(
                &mut stream,
                is_loopback_peer,
                security,
                workspace_root,
                env_head.authorization.as_deref(),
                env_head.x_api_key.as_deref(),
                env_head.x_goog_api_key.as_deref(),
                body_str,
            ) {
                return Ok(());
            }
            let ctx = HandoffHttpContext {
                is_loopback_peer,
                security,
                native_backend,
                ipc_ring_path: ipc_backend.map(IpcRingOpenAiBackend::ipc_ring_path),
                workspace_root,
                admission,
                queue_timeout,
            };
            return handle_http_handoff_export(&mut stream, body_str, &ctx);
        }
        ("POST", "/v1/handoff/import") => {
            if !enforce_handoff_http_security(
                &mut stream,
                is_loopback_peer,
                security,
                workspace_root,
                env_head.authorization.as_deref(),
                env_head.x_api_key.as_deref(),
                env_head.x_goog_api_key.as_deref(),
                body_str,
            ) {
                return Ok(());
            }
            let ctx = HandoffHttpContext {
                is_loopback_peer,
                security,
                native_backend,
                ipc_ring_path: ipc_backend.map(IpcRingOpenAiBackend::ipc_ring_path),
                workspace_root,
                admission,
                queue_timeout,
            };
            return handle_http_handoff_import(&mut stream, body_str, &ctx);
        }
        ("POST", "/v1/models/load") => {
            // GATE-12: Restrict model loading strictly to loopback peers!
            if !is_loopback_peer {
                let _ = write_http_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    "{\"error\":{\"message\":\"/v1/models/load restricted to loopback peers (127.0.0.1 / ::1)\"}}",
                );
                return Ok(());
            }
            let raw_model_req = parse_json(&body_str)
                .ok()
                .and_then(|v| {
                    v.get("model_id")
                        .or_else(|| v.get("model_dir"))
                        .and_then(JsonValue::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            if raw_model_req.trim().is_empty() {
                let _ = write_http_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    "{\"error\":{\"message\":\"missing 'model_dir' string in request body\"}}",
                );
                return Ok(());
            }
            let model_dir = if let Some(ref pins) = security.model_pins {
                match pins.verify_model_load(&raw_model_req) {
                    Ok(pinned) => pinned.path.to_string_lossy().into_owned(),
                    Err(err @ (ModelPinError::NotAllowlisted(_) | ModelPinError::HashMismatch { .. })) => {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"model_pin_rejected\",\"message\":{}}}}}",
                            json_escape_str(&err.public_http_message())
                        );
                        let _ = write_http_json(&mut stream, 403, "Forbidden", &json);
                        return Ok(());
                    }
                    Err(err @ ModelPinError::Io(_)) => {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"model_pin_io_error\",\"message\":{}}}}}",
                            json_escape_str(&err.public_http_message())
                        );
                        let _ = write_http_json(&mut stream, 503, "Service Unavailable", &json);
                        return Ok(());
                    }
                }
            } else {
                raw_model_req
            };
            let drain_guard = admission.begin_drain_and_wait(Duration::from_secs(30));
            if !drain_guard.drained_cleanly() {
                drop(drain_guard);
                let json = format_wire_error_json(
                    OpenAiErrorCode::CapacityExhausted,
                    "active inference requests did not drain before model swap deadline",
                );
                let _ = write_http_json(&mut stream, 503, "Service Unavailable", &json);
                return Ok(());
            }
            let swap_res = backend.hot_swap_model(&model_dir);
            match swap_res {
                Ok(desc) => {
                    let next_kv = native_backend.map(NativeDaehanBackend::kv_quant_mode);
                    let epoch = drain_guard.finish_swap(next_kv);
                    if let Ok(mut g) = default_model_id.write() {
                        *g = desc.id.clone();
                    }
                    let json = format!(
                        "{{\"loaded\":true,\"id\":{},\"display_name\":{},\"backend\":{},\"quantization\":{},\"generation_epoch\":{epoch}}}",
                        json_escape_str(&desc.id),
                        json_escape_str(&desc.display_name),
                        json_escape_str(&format!("{:?}", desc.backend)),
                        json_escape_str(&desc.quantization_label),
                    );
                    let _ = write_http_json(&mut stream, 200, "OK", &json);
                }
                Err(err) => {
                    drop(drain_guard);
                    let (_, code, text, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(&mut stream, code, text, &json);
                }
            }
        }
        ("POST", "/v1/models/unload") => {
            // GATE-12: Restrict model unloading strictly to loopback peers!
            if !is_loopback_peer {
                let _ = write_http_json(
                    &mut stream,
                    403,
                    "Forbidden",
                    "{\"error\":{\"message\":\"/v1/models/unload restricted to loopback peers (127.0.0.1 / ::1)\"}}",
                );
                return Ok(());
            }
            let drain_guard = admission.begin_drain_and_wait(Duration::from_secs(30));
            if !drain_guard.drained_cleanly() {
                drop(drain_guard);
                let json = format_wire_error_json(
                    OpenAiErrorCode::CapacityExhausted,
                    "active inference requests did not drain before model unload deadline",
                );
                let _ = write_http_json(&mut stream, 503, "Service Unavailable", &json);
                return Ok(());
            }
            let unload_res = backend.unload_model();
            match unload_res {
                Ok(()) => {
                    let epoch = drain_guard.finish_swap(None);
                    let json = format!("{{\"unloaded\":true,\"generation_epoch\":{epoch}}}");
                    let _ = write_http_json(&mut stream, 200, "OK", &json);
                }
                Err(err) => {
                    drop(drain_guard);
                    let (_, code, text, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(&mut stream, code, text, &json);
                }
            }
        }
        ("POST", "/v1/messages") => {
            let supports_vision = backend.capabilities().supports_vision;
            if let Err(wire_err) = validate_http_json_body_bounds(body_str, supports_vision) {
                let json = format!(
                    "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":{}}}}}",
                    json_escape_str(&wire_err.message),
                );
                let _ = write_http_json(
                    &mut stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    &json,
                );
                return Ok(());
            }
            let wait_stream_clone = stream.try_clone().ok();
            let disconnected_fn = || {
                wait_stream_clone
                    .as_ref()
                    .is_some_and(probe_tcp_peer_disconnected)
            };
            let _slot_guard = match admission.try_acquire_infer(queue_timeout, &disconnected_fn) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(
                        BUSY_503_WRITE_TIMEOUT_MS,
                    )));
                    let json = format!(
                        "{{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":{}}}}}",
                        json_escape_str(&wire_err.message),
                    );
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &json,
                    );
                    return Ok(());
                }
            };
            let cur_default = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "daehan".to_owned());
            let (mut infer_req, want_stream) = match parse_anthropic_messages_request_v36(
                body_str,
                &cur_default,
                supports_vision,
                sensory_ring_path,
            ) {
                Ok(v) => v,
                Err(wire_err) => {
                    let json = format!(
                        "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":{}}}}}",
                        json_escape_str(&wire_err.message),
                    );
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &json,
                    );
                    return Ok(());
                }
            };
            let _multimodal_stage_guard = match apply_saebyeok_infer_guards(
                security,
                &mut infer_req,
                &cur_default,
                backend.backend_kind(),
            ) {
                Ok(g) => g,
                Err((status, text, err_type, msg)) => {
                    let json = format!(
                        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
                        json_escape_str(err_type),
                        json_escape_str(msg),
                    );
                    let _ = write_http_json(&mut stream, status, text, &json);
                    return Ok(());
                }
            };
            let get_timings = || -> TurnTimingsReport {
                native_backend
                    .map(NativeDaehanBackend::last_turn_timings)
                    .or_else(|| ipc_backend.map(IpcRingOpenAiBackend::last_turn_timings))
                    .unwrap_or_default()
            };
            return handle_anthropic_messages_routed_with_timings(
                &mut stream,
                &head,
                body_str,
                backend,
                default_model_id,
                req_counter,
                router,
                sensory_ring_path,
                Some((infer_req, want_stream)),
                Some(&get_timings),
            );
        }
        ("POST", "/v1/responses") => {
            let supports_vision = backend.capabilities().supports_vision;
            if let Err(wire_err) = validate_http_json_body_bounds(body_str, supports_vision) {
                let _ = write_http_json(
                    &mut stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    &wire_err.to_json(),
                );
                return Ok(());
            }
            let wait_stream_clone = stream.try_clone().ok();
            let disconnected_fn = || {
                wait_stream_clone
                    .as_ref()
                    .is_some_and(probe_tcp_peer_disconnected)
            };
            let _slot_guard = match admission.try_acquire_infer(queue_timeout, &disconnected_fn) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(
                        BUSY_503_WRITE_TIMEOUT_MS,
                    )));
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let cur_default = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "daehan".to_owned());
            let (mut infer_req, want_stream) = match parse_openai_responses_request_v36(
                body_str,
                &cur_default,
                supports_vision,
                sensory_ring_path,
            ) {
                Ok(v) => v,
                Err(wire_err) => {
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let _multimodal_stage_guard = match apply_saebyeok_infer_guards(
                security,
                &mut infer_req,
                &cur_default,
                backend.backend_kind(),
            ) {
                Ok(g) => g,
                Err((status, text, code, msg)) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":{},\"message\":{}}}}}",
                        json_escape_str(code),
                        json_escape_str(msg),
                    );
                    let _ = write_http_json(&mut stream, status, text, &json);
                    return Ok(());
                }
            };
            let get_timings = || -> TurnTimingsReport {
                native_backend
                    .map(NativeDaehanBackend::last_turn_timings)
                    .or_else(|| ipc_backend.map(IpcRingOpenAiBackend::last_turn_timings))
                    .unwrap_or_default()
            };
            return handle_openai_responses_routed_with_timings(
                &mut stream,
                &head,
                body_str,
                backend,
                default_model_id,
                req_counter,
                router,
                sensory_ring_path,
                Some((infer_req, want_stream)),
                Some(&get_timings),
            );
        }
        ("POST", "/v1/chat/completions") => {
            let supports_vision = backend.capabilities().supports_vision;
            if let Err(wire_err) = validate_http_json_body_bounds(body_str, supports_vision) {
                let _ = write_http_json(
                    &mut stream,
                    wire_err.http_status,
                    http_status_text(wire_err.http_status),
                    &wire_err.to_json(),
                );
                return Ok(());
            }

            let wait_stream_clone = stream.try_clone().ok();
            let disconnected_fn = || {
                wait_stream_clone
                    .as_ref()
                    .is_some_and(probe_tcp_peer_disconnected)
            };
            let _slot_guard = match admission.try_acquire_infer(queue_timeout, &disconnected_fn) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(
                        BUSY_503_WRITE_TIMEOUT_MS,
                    )));
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let cur_default = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "daehan".to_owned());
            let parsed = match parse_chat_request_v36(
                body_str,
                &cur_default,
                supports_vision,
                sensory_ring_path,
            ) {
                Ok(v) => v,
                Err(wire_err) => {
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let compiled_response_gbnf_src = match parsed
                .response_format
                .as_ref()
                .map(compile_response_format_to_gbnf_source)
                .transpose()
            {
                Ok(src_opt) => src_opt.flatten(),
                Err(e) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"invalid_request\",\"message\":{}}}}}",
                        json_escape_str(&format!(
                            "failed to compile 'response_format' to GBNF: {e}"
                        )),
                    );
                    let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
                    return Ok(());
                }
            };
            if let Some(ref src) = compiled_response_gbnf_src {
                if src.len() > IPC_MAX_GBNF_GRAMMAR_BYTES {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"invalid_request\",\"message\":{}}}}}",
                        json_escape_str(&format!(
                            "compiled response_format GBNF ({} B) exceeds IPC limit ({IPC_MAX_GBNF_GRAMMAR_BYTES} B)",
                            src.len()
                        )),
                    );
                    let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
                    return Ok(());
                }
            }
            let compiled_response_gbnf = match compiled_response_gbnf_src
                .as_deref()
                .map(GbnfGrammar::parse)
                .transpose()
            {
                Ok(g) => g,
                Err(e) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"invalid_request\",\"message\":{}}}}}",
                        json_escape_str(&format!("failed to parse compiled GBNF grammar: {e}")),
                    );
                    let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
                    return Ok(());
                }
            };
            let mut infer_req = parsed.infer_req;
            infer_req.gbnf_grammar = compiled_response_gbnf_src;
            let want_stream = parsed.stream;
            let include_usage = parsed
                .include_usage_explicit
                .unwrap_or(coding_dx && !security.profile.is_saebyeok());
            let extended_sampling = parsed.extended_sampling;
            let _multimodal_stage_guard = match apply_saebyeok_infer_guards(
                security,
                &mut infer_req,
                &cur_default,
                backend.backend_kind(),
            ) {
                Ok(g) => g,
                Err((status, text, code, msg)) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":{},\"message\":{}}}}}",
                        json_escape_str(code),
                        json_escape_str(msg),
                    );
                    let _ = write_http_json(&mut stream, status, text, &json);
                    return Ok(());
                }
            };
            if let Err(err) = validate_gateway_infer_request(&infer_req) {
                let (_, code, text, json) = map_backend_error_to_wire(&err);
                let _ = write_http_json(&mut stream, code, text, &json);
                return Ok(());
            }
            let req_t0 = Instant::now();

            let seq = req_counter.fetch_add(1, Ordering::Relaxed);
            let created = unix_epoch_secs();
            let chat_id = format!("chatcmpl-daehan-{seq}");
            let routed_req = match build_routed_turn_request(&head, &body_str, infer_req, router) {
                Ok(req) => req,
                Err(CascadeDispatchError::Rejected {
                    http_status,
                    verdict,
                    reason,
                }) => {
                    let status_text = if http_status == 403 {
                        "Forbidden"
                    } else {
                        "Unprocessable Entity"
                    };
                    let json = format!(
                        "{{\"error\":{{\"message\":{},\"verdict\":{}}}}}",
                        json_escape_str(&reason),
                        json_escape_str(&format!("{verdict:?}")),
                    );
                    let _ = write_http_json(&mut stream, http_status, status_text, &json);
                    return Ok(());
                }
                Err(CascadeDispatchError::RequireUserOverflowConfirm {
                    prompt_tokens,
                    local_max_context_tokens,
                }) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"require_user_overflow_confirm\",\"verdict\":\"RequireUserOverflowConfirm\",\"prompt_tokens\":{prompt_tokens},\"local_max_context_tokens\":{local_max_context_tokens},\"message\":\"explicit user confirmation required before off-host context-overflow escalation\"}}}}"
                    );
                    let _ = write_http_json(&mut stream, 409, "Conflict", &json);
                    return Ok(());
                }
                Err(CascadeDispatchError::Backend(err)) => {
                    let (code, text) = map_backend_err_status(&err);
                    let json = format_openai_error_json(&err);
                    let _ = write_http_json(&mut stream, code, text, &json);
                    return Ok(());
                }
            };

            if want_stream {
                // Defer flushing `HTTP/1.1 200 OK` SSE headers until the first token/stream-start
                // callback fires so pre-stream backend/routing errors return proper HTTP 400/403/409/422/503 JSON!
                let id_js = json_escape_str(&chat_id);
                let model_js = json_escape_str(&routed_req.infer_req.model_id);
                let header = "HTTP/1.1 200 OK\r\n\
                              Content-Type: text/event-stream; charset=utf-8\r\n\
                              Cache-Control: no-cache\r\n\
                              X-Daehan-Server: daehanctl\r\n\
                              Connection: close\r\n\r\n";
                let role_ev = format!(
                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n"
                );

                let mut sse_started = false;
                let mut write_failed = false;
                let mut first_token_ms: Option<f64> = None;
                let mut splitter = SseReasoningAndToolSplitter::with_tool_policy(
                    &routed_req.infer_req.tools,
                    &routed_req.infer_req.tool_choice,
                );

                let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
                    if !sse_started {
                        if stream.write_all(header.as_bytes()).is_err()
                            || stream.write_all(role_ev.as_bytes()).is_err()
                            || stream.flush().is_err()
                        {
                            write_failed = true;
                            return false;
                        }
                        sse_started = true;
                    }
                    let (reasoning_delta, content_delta) = splitter.push(&chunk.text_delta);
                    if !reasoning_delta.is_empty() {
                        if first_token_ms.is_none() {
                            first_token_ms = Some(req_t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        let ev = format!(
                            "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_escape_str(&reasoning_delta),
                        );
                        if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                            write_failed = true;
                            return false;
                        }
                    }
                    if !content_delta.is_empty() {
                        if first_token_ms.is_none() {
                            first_token_ms = Some(req_t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        let ev = format!(
                            "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_escape_str(&content_delta),
                        );
                        if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                            write_failed = true;
                            return false;
                        }
                    }
                    true
                };

                let dispatch_res = dispatch_chat_turn_with_extended_sampling(
                    router,
                    backend,
                    native_backend,
                    &routed_req,
                    extended_sampling,
                    Some(&mut stream_cb),
                );

                match dispatch_res {
                    Ok(mut routed_resp) => {
                        if !write_failed {
                            if !sse_started {
                                if stream.write_all(header.as_bytes()).is_err()
                                    || stream.write_all(role_ev.as_bytes()).is_err()
                                {
                                    return Ok(());
                                }
                            }
                            let (reasoning_tail, content_tail) = splitter.finish();
                            if !reasoning_tail.is_empty() {
                                let ev = format!(
                                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                    json_escape_str(&reasoning_tail),
                                );
                                let _ = stream.write_all(ev.as_bytes());
                            }
                            if !content_tail.is_empty() {
                                let ev = format!(
                                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                    json_escape_str(&content_tail),
                                );
                                let _ = stream.write_all(ev.as_bytes());
                            }
                            let resp = &mut routed_resp.response;
                            let (_, visible_content) = split_non_stream_reasoning(&resp.content);
                            if resp.tool_calls.is_empty()
                                && !matches!(routed_req.infer_req.tool_choice, ToolChoicePolicy::None)
                            {
                                let (_, mut parsed_tc) = parse_structured_tool_calls_safe(
                                    &visible_content,
                                    &routed_req.infer_req.tools,
                                    &routed_req.infer_req.tool_choice,
                                );
                                if parsed_tc.is_empty()
                                    && !routed_req.infer_req.tools.is_empty()
                                    && visible_content.contains("<function=")
                                {
                                    (_, parsed_tc) = parse_bare_xml_tool_calls_with_declared_tools(
                                        &visible_content,
                                        &routed_req.infer_req.tools,
                                        &routed_req.infer_req.tool_choice,
                                    );
                                }
                                if !parsed_tc.is_empty() {
                                    resp.tool_calls = parsed_tc;
                                    if resp.finish_reason != BackendFinishReason::Cancelled {
                                        resp.finish_reason = BackendFinishReason::ToolCalls;
                                    }
                                }
                            }
                            if resp.tool_calls.is_empty() {
                                let suppressed = splitter.take_suppressed_blocks();
                                if !suppressed.is_empty() {
                                    let ev = format!(
                                        "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                        json_escape_str(&suppressed),
                                    );
                                    let _ = stream.write_all(ev.as_bytes());
                                }
                            }
                            let resp_model_js = json_escape_str(&resp.model_id);
                            if !resp.tool_calls.is_empty() {
                                for tc_ev in format_tool_call_sse_delta_chunks(
                                    &id_js,
                                    created,
                                    &resp_model_js,
                                    &resp.tool_calls,
                                ) {
                                    let _ = stream.write_all(tc_ev.as_bytes());
                                }
                            }
                            let mut timings = native_backend
                                .map(NativeDaehanBackend::last_turn_timings)
                                .or_else(|| ipc_backend.map(IpcRingOpenAiBackend::last_turn_timings))
                                .unwrap_or_else(|| TurnTimingsReport {
                                    ttft_ms: first_token_ms.unwrap_or(resp.elapsed_ms),
                                    prefill_tok_s: if resp.elapsed_ms > 0.0 {
                                        (resp.prompt_tokens as f64) * 1000.0 / resp.elapsed_ms
                                    } else {
                                        0.0
                                    },
                                    decode_tok_s: resp.tokens_per_sec,
                                    spec_proposed: 0,
                                    spec_accepted: 0,
                                    gpu_hit_pct: 100.0,
                                    sol_pct: 0.0,
                                    cached_prompt_tokens: 0,
                                    reasoning_tokens: 0,
                                });
                            if let Some(nb) = native_backend {
                                admission.update_kv_free_pct(nb.last_kv_free_pct());
                            } else if let Some(ib) = ipc_backend {
                                admission.update_kv_free_pct(ib.last_kv_free_pct());
                            }
                            if timings.ttft_ms <= 0.0 {
                                timings.ttft_ms = first_token_ms.unwrap_or(resp.elapsed_ms);
                            }
                            let reasoning_tokens = estimate_reasoning_tokens(
                                splitter.accumulated_reasoning(),
                                timings.reasoning_tokens,
                            );
                            timings.reasoning_tokens = reasoning_tokens;
                            let timings_json = format_timings_json(&timings);
                            let usage_field = if include_usage {
                                format!(
                                    ",\"usage\":{}",
                                    format_usage_json(
                                        resp.prompt_tokens,
                                        timings.cached_prompt_tokens,
                                        resp.completion_tokens,
                                        reasoning_tokens,
                                    )
                                )
                            } else {
                                String::new()
                            };
                            let done_ev = format!(
                                "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{resp_model_js},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]{usage_field},\"timings\":{timings_json}}}\n\n\
                                 data: [DONE]\n\n",
                                json_escape_str(resp.finish_reason.as_str()),
                            );
                            let _ = stream.write_all(done_ev.as_bytes());
                            let _ = stream.flush();
                        }
                    }
                    Err(CascadeDispatchError::Rejected {
                        http_status,
                        verdict,
                        reason,
                    }) => {
                        let status_text = if http_status == 403 {
                            "Forbidden"
                        } else {
                            "Unprocessable Entity"
                        };
                        let json = format!(
                            "{{\"error\":{{\"message\":{},\"verdict\":{}}}}}",
                            json_escape_str(&reason),
                            json_escape_str(&format!("{verdict:?}")),
                        );
                        let _ = write_http_json(&mut stream, http_status, status_text, &json);
                    }
                    Err(CascadeDispatchError::RequireUserOverflowConfirm {
                        prompt_tokens,
                        local_max_context_tokens,
                    }) => {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"require_user_overflow_confirm\",\"verdict\":\"RequireUserOverflowConfirm\",\"prompt_tokens\":{prompt_tokens},\"local_max_context_tokens\":{local_max_context_tokens},\"message\":\"explicit user confirmation required before off-host context-overflow escalation\"}}}}"
                        );
                        let _ = write_http_json(&mut stream, 409, "Conflict", &json);
                    }
                    Err(CascadeDispatchError::Backend(err)) => {
                        if !write_failed {
                            if !sse_started {
                                // Pre-stream failure -> standard HTTP 400/503/500 JSON error!
                                let (code, text) = map_backend_err_status(&err);
                                let json = format_openai_error_json(&err);
                                let _ = write_http_json(&mut stream, code, text, &json);
                            } else {
                                let err_ev = format!(
                                    "data: {}\n\ndata: [DONE]\n\n",
                                    format_openai_error_json(&err),
                                );
                                let _ = stream.write_all(err_ev.as_bytes());
                                let _ = stream.flush();
                            }
                        }
                    }
                }
            } else {
                let dispatch_res = dispatch_chat_turn_with_extended_sampling(
                    router,
                    backend,
                    native_backend,
                    &routed_req,
                    extended_sampling,
                    None,
                );
                match dispatch_res {
                    Ok(routed_resp) => {
                        let mut resp = routed_resp.response;
                        let (reasoning_text, mut visible_content) =
                            split_non_stream_reasoning(&resp.content);
                        if let Some(ref grammar) = compiled_response_gbnf {
                            let mut pda = grammar.start_pda();
                            let ok = pda.is_alive()
                                && pda.feed_bytes(visible_content.as_bytes())
                                && pda.can_terminate();
                            if !ok {
                                let json = "{\"error\":{\"code\":\"response_format_gbnf_violation\",\"message\":\"completion violated requested response_format GBNF grammar\"}}";
                                let _ = write_http_json(
                                    &mut stream,
                                    422,
                                    "Unprocessable Entity",
                                    json,
                                );
                                return Ok(());
                            }
                        }
                        if resp.tool_calls.is_empty()
                            && !matches!(routed_req.infer_req.tool_choice, ToolChoicePolicy::None)
                        {
                            let (mut cleaned_vis, mut parsed_tc) = parse_structured_tool_calls_safe(
                                &visible_content,
                                &routed_req.infer_req.tools,
                                &routed_req.infer_req.tool_choice,
                            );
                            if parsed_tc.is_empty()
                                && !routed_req.infer_req.tools.is_empty()
                                && visible_content.contains("<function=")
                            {
                                (cleaned_vis, parsed_tc) =
                                    parse_bare_xml_tool_calls_with_declared_tools(
                                        &visible_content,
                                        &routed_req.infer_req.tools,
                                        &routed_req.infer_req.tool_choice,
                                    );
                            }
                            if !parsed_tc.is_empty() {
                                visible_content = cleaned_vis;
                                resp.tool_calls = parsed_tc;
                                if resp.finish_reason != BackendFinishReason::Cancelled {
                                    resp.finish_reason = BackendFinishReason::ToolCalls;
                                }
                            }
                        }
                        let finish = resp.finish_reason.as_str();
                        let mut timings = native_backend
                            .map(NativeDaehanBackend::last_turn_timings)
                            .or_else(|| ipc_backend.map(IpcRingOpenAiBackend::last_turn_timings))
                            .unwrap_or_else(|| TurnTimingsReport {
                                ttft_ms: resp.elapsed_ms,
                                prefill_tok_s: if resp.elapsed_ms > 0.0 {
                                    (resp.prompt_tokens as f64) * 1000.0 / resp.elapsed_ms
                                } else {
                                    0.0
                                },
                                decode_tok_s: resp.tokens_per_sec,
                                spec_proposed: 0,
                                spec_accepted: 0,
                                gpu_hit_pct: 100.0,
                                sol_pct: 0.0,
                                cached_prompt_tokens: 0,
                                reasoning_tokens: 0,
                            });
                        if let Some(nb) = native_backend {
                            admission.update_kv_free_pct(nb.last_kv_free_pct());
                        } else if let Some(ib) = ipc_backend {
                            admission.update_kv_free_pct(ib.last_kv_free_pct());
                        }
                        let reasoning_tokens =
                            estimate_reasoning_tokens(&reasoning_text, timings.reasoning_tokens);
                        timings.reasoning_tokens = reasoning_tokens;
                        let reasoning_field = if reasoning_text.is_empty() {
                            String::new()
                        } else {
                            format!(",\"reasoning_content\":{}", json_escape_str(&reasoning_text))
                        };
                        let tool_calls_field = if resp.tool_calls.is_empty() {
                            String::new()
                        } else {
                            format!(",\"tool_calls\":{}", format_tool_calls_openai_json(&resp.tool_calls))
                        };
                        let origin_str = match routed_resp.origin {
                            ProviderOrigin::LocalAirGapped => "LocalAirGapped",
                            ProviderOrigin::LocalCompanion => "LocalCompanion",
                            ProviderOrigin::ExternalUntrusted => "ExternalUntrusted",
                        };
                        let usage_json = format_usage_json(
                            resp.prompt_tokens,
                            timings.cached_prompt_tokens,
                            resp.completion_tokens,
                            reasoning_tokens,
                        );
                        let timings_json = format_timings_json(&timings);
                        let logprobs_prefix = if resp.first_token_logprobs.is_empty() {
                            String::new()
                        } else {
                            format!(
                                "\"logprobs\":{},",
                                format_logprobs_openai_json(&resp.first_token_logprobs)
                            )
                        };
                        let json = format!(
                            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"provider_origin\":{},\"hippocampus_persist_allowed\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{reasoning_field}{tool_calls_field}}},{logprobs_prefix}\"finish_reason\":{}}}],\"usage\":{usage_json},\"timings\":{timings_json}}}",
                            json_escape_str(&chat_id),
                            json_escape_str(&resp.model_id),
                            json_escape_str(origin_str),
                            routed_resp.hippocampus_or_sleep_write_allowed,
                            json_escape_str(&visible_content),
                            json_escape_str(finish),
                        );
                        let _ = write_http_json_with_origin(
                            &mut stream,
                            200,
                            "OK",
                            &json,
                            Some(routed_resp.origin),
                            Some(routed_resp.hippocampus_or_sleep_write_allowed),
                        );
                    }
                    Err(CascadeDispatchError::Rejected {
                        http_status,
                        verdict,
                        reason,
                    }) => {
                        let status_text = if http_status == 403 {
                            "Forbidden"
                        } else {
                            "Unprocessable Entity"
                        };
                        let json = format!(
                            "{{\"error\":{{\"message\":{},\"verdict\":{}}}}}",
                            json_escape_str(&reason),
                            json_escape_str(&format!("{verdict:?}")),
                        );
                        let _ = write_http_json(&mut stream, http_status, status_text, &json);
                    }
                    Err(CascadeDispatchError::RequireUserOverflowConfirm {
                        prompt_tokens,
                        local_max_context_tokens,
                    }) => {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"require_user_overflow_confirm\",\"verdict\":\"RequireUserOverflowConfirm\",\"prompt_tokens\":{prompt_tokens},\"local_max_context_tokens\":{local_max_context_tokens},\"message\":\"explicit user confirmation required before off-host context-overflow escalation\"}}}}"
                        );
                        let _ = write_http_json(&mut stream, 409, "Conflict", &json);
                    }
                    Err(CascadeDispatchError::Backend(err)) => {
                        let (code, text) = map_backend_err_status(&err);
                        let json = format_openai_error_json(&err);
                        let _ = write_http_json(&mut stream, code, text, &json);
                    }
                }
            }
        }
        _ => {
            let _ = write_http_json(
                &mut stream,
                404,
                "Not Found",
                "{\"error\":{\"message\":\"endpoint not found\"}}",
            );
        }
    }
    Ok(())
    })();
    let _ = stream.shutdown(std::net::Shutdown::Write);
    res
}

/// Enforce fail-closed security on `/v1/handoff/{export,import}` when exposed outside `saebyeok`:
/// 1. Require loopback peer.
/// 2. Require `SCOPE_ADMIN` bearer authentication via `security.token_store`.
/// 3. Require explicit `--workspace-root` confinement.
/// 4. Reject non-boolean `"tainted"` JSON values with HTTP 400.
#[allow(clippy::too_many_arguments)]
fn enforce_handoff_http_security(
    stream: &mut TcpStream,
    is_loopback_peer: bool,
    security: &SaebyeokGatewaySecurity,
    workspace_root: Option<&Path>,
    authorization: Option<&str>,
    x_api_key: Option<&str>,
    x_goog_api_key: Option<&str>,
    body_str: &str,
) -> bool {
    if security.profile.is_saebyeok() {
        return true;
    }
    if !is_loopback_peer {
        let _ = write_http_json(
            stream,
            403,
            "Forbidden",
            "{\"error\":{\"code\":\"loopback_required\",\"message\":\"/v1/handoff/* restricted to loopback peers (127.0.0.1 / ::1)\"}}",
        );
        return false;
    }
    let Some(ref store) = security.token_store else {
        let _ = write_http_json_with_extra_headers(
            stream,
            401,
            "Unauthorized",
            &[("WWW-Authenticate", "Bearer realm=\"daehan-handoff\"".to_owned())],
            "{\"error\":{\"code\":\"handoff_auth_required\",\"message\":\"/v1/handoff/* requires bearer authentication with SCOPE_ADMIN\"}}",
        );
        return false;
    };
    let now_s = now_unix_secs();
    match store.authenticate_headers(
        &security.auth_limiter,
        authorization,
        x_api_key,
        x_goog_api_key,
        now_s,
    ) {
        Ok(principal) => {
            if !RouteScopeRequirement::AllOf(SCOPE_ADMIN).is_satisfied_by(principal.scope_mask) {
                let json = format!(
                    "{{\"error\":{{\"code\":\"insufficient_scope\",\"message\":\"token lacks required SCOPE_ADMIN for /v1/handoff/*\",\"required_mask\":{},\"token_mask\":{}}}}}",
                    SCOPE_ADMIN,
                    principal.scope_mask.bits()
                );
                let _ = write_http_json(stream, 403, "Forbidden", &json);
                return false;
            }
        }
        Err(AuthFailure::RateLimited { retry_after_s }) => {
            let json = format!(
                "{{\"error\":{{\"code\":\"auth_rate_limited\",\"retryable\":true,\"retry_after_s\":{retry_after_s},\"message\":\"too many failed authentication attempts\"}}}}"
            );
            let _ = write_http_json_with_extra_headers(
                stream,
                429,
                "Too Many Requests",
                &[("Retry-After", retry_after_s.to_string())],
                &json,
            );
            return false;
        }
        Err(err) => {
            let (code, text) = err.http_status();
            let json = format!(
                "{{\"error\":{{\"code\":{},\"message\":\"authentication required for /v1/handoff/*\"}}}}",
                json_escape_str(err.error_code())
            );
            let _ = write_http_json_with_extra_headers(
                stream,
                code,
                text,
                &[("WWW-Authenticate", "Bearer realm=\"daehan-handoff\"".to_owned())],
                &json,
            );
            return false;
        }
    }
    if workspace_root.is_none() {
        let _ = write_http_json(
            stream,
            403,
            "Forbidden",
            "{\"error\":{\"code\":\"workspace_root_required\",\"message\":\"/v1/handoff/* requires explicit --workspace-root confinement\"}}",
        );
        return false;
    }
    if let Ok(root) = parse_json(body_str) {
        if let Some(t_val) = root.get("tainted") {
            if !matches!(t_val, JsonValue::Bool(_)) {
                let json = format_wire_error_json(
                    OpenAiErrorCode::InvalidRequest,
                    "'tainted' field must be a JSON boolean",
                );
                let _ = write_http_json(stream, 400, "Bad Request", &json);
                return false;
            }
        }
    }
    true
}

/// Enforce shared `saebyeok` profile inference guards across `/v1/chat/completions`,
/// `/v1/messages`, and `/v1/responses`:
/// 1. Hard-reject `cloud/` & `sub/` external escalation (`403 Forbidden`).
/// 2. Resolve `"daehan-saebyeok"` / `"saebyeok-resident"` wire aliases to active resident model,
///    and coding-agent aliases ONLY on local native/IPC backends (never on companion `--backend openai`).
/// 3. Acquire `multimodal_stage_lock` fail-closed (`503 Service Unavailable` on `PoisonError`).
fn apply_saebyeok_infer_guards<'a>(
    security: &'a SaebyeokGatewaySecurity,
    infer_req: &mut BackendInferRequest,
    cur_default: &str,
    backend_kind: BackendKind,
) -> Result<Option<std::sync::MutexGuard<'a, ()>>, (u16, &'static str, &'static str, &'static str)> {
    let low_model = infer_req.model_id.trim().to_ascii_lowercase();
    if security.profile.is_saebyeok()
        && (low_model.starts_with("cloud/") || low_model.starts_with("sub/"))
    {
        return Err((
            403,
            "Forbidden",
            "cloud_fallback_disabled",
            "cloud/external escalation is hard-disabled in saebyeok profile",
        ));
    }
    infer_req.model_id = resolve_wire_model_alias(&infer_req.model_id, cur_default).to_owned();
    if !security.profile.is_saebyeok()
        && security.model_pins.is_none()
        && matches!(backend_kind, BackendKind::NativeDaehan)
    {
        infer_req.model_id =
            resolve_coding_model_alias(&infer_req.model_id, cur_default).to_owned();
    }
    if security.profile.is_saebyeok() && infer_req.messages.iter().any(|m| !m.images.is_empty()) {
        match security.multimodal_stage_lock.lock() {
            Ok(guard) => Ok(Some(guard)),
            Err(_) => Err((
                503,
                "Service Unavailable",
                "multimodal_stage_lock_poisoned",
                "multimodal stage lock poisoned; failing closed",
            )),
        }
    } else {
        Ok(None)
    }
}

/// Load a `TokenStore` for `/v1/handoff/{export,import}` authentication in `desktop`/`coding`
/// profile from either a `0600` raw bearer token file (`dht_`/`sbt_`) or a `0600` `TokenStore` JSON file.
fn load_handoff_token_store(path: &Path) -> Result<TokenStore, String> {
    if let Ok(raw) = load_bearer_token_file_strict(path) {
        let ok_pfx =
            raw.starts_with(TOKEN_PREFIX_DAEHAN) || raw.starts_with(TOKEN_PREFIX_SAEBYEOK);
        if raw.len() == TOKEN_WIRE_LEN && ok_pfx {
            let rec = TokenRecord {
                token_id: raw[..12].to_owned(),
                device_label: "handoff-admin".to_owned(),
                scope_mask: ScopeMask::new(SCOPE_ADMIN),
                token_sha256: sha256(raw.as_bytes()),
                created_unix_s: now_unix_secs(),
                expires_unix_s: None,
                revoked_unix_s: None,
                rate_limit_per_window: None,
            };
            return Ok(TokenStore::in_memory(TokenStoreSnapshot {
                schema_version: 1,
                auth_epoch: 1,
                tokens: vec![rec],
            }));
        }
    }
    TokenStore::load_from_file(path, false).map_err(|e| {
        format!(
            "--handoff-token-file '{}' must be a 0600 dht_/sbt_ bearer token file or TokenStore JSON: {e}",
            path.display()
        )
    })
}

/// Bind and serve OpenAI-compatible HTTP/1.1 requests on a bounded multi-threaded worker pool
/// (`<= 16` concurrent worker threads) until `shutdown_flag` or `max_requests`.
pub fn run_openai_server(
    cfg: &OpenAiServerConfig,
    shutdown_flag: Arc<AtomicBool>,
) -> Result<(SocketAddr, u64), String> {
    if let Some(ref ws) = cfg.workspace_root {
        if !ws.is_dir() {
            return Err(format!(
                "--workspace-root '{}' does not exist or is not a directory",
                ws.display()
            ));
        }
    }
    let effective_profile = if cfg.token_store_path.is_some() {
        GatewayProfile::Saebyeok
    } else {
        cfg.profile
    };
    if effective_profile.is_saebyeok() {
        let _ = validate_loopback_bind_addr(&cfg.bind_addr)?;
        if cfg.token_store_path.is_none() {
            return Err("saebyeok profile requires --token-store <PATH>".to_owned());
        }
        if cfg.backend_mode != OpenAiServerBackendMode::Native {
            return Err(
                "saebyeok profile rejects external/companion --backend openai fail-closed; use local --model-dir or --ipc-ring"
                    .to_owned(),
            );
        }
    }

    let model_pins = if let Some(ref pin_path) = cfg.models_pin_path {
        let reg = ModelPinRegistry::load_from_file(pin_path)?;
        reg.verify_all_pins()
            .map_err(|e| format!("models-pin startup verification failed: {e}"))?;
        if let Some(ref model_dir) = cfg.model_dir {
            let model_dir_str = model_dir.to_string_lossy();
            reg.verify_model_load(&model_dir_str).map_err(|e| {
                format!(
                    "models-pin startup verification failed for --model-dir '{}': {e}",
                    model_dir.display()
                )
            })?;
        }
        Some(Arc::new(reg))
    } else {
        None
    };

    let token_store = if let Some(ref ts_path) = cfg.token_store_path {
        Some(Arc::new(TokenStore::load_from_file(ts_path, false)?))
    } else if let Some(ref ht_path) = cfg.handoff_token_file {
        Some(Arc::new(load_handoff_token_store(ht_path)?))
    } else {
        None
    };

    let health_hmac_key = if let Some(ref hk_path) = cfg.health_hmac_key_file {
        Some(load_or_create_health_hmac_key(hk_path)?)
    } else {
        None
    };

    let token_rate_limiter = match cfg.rate_limit_per_min {
        Some(rpm) => Arc::new(PerTokenRateLimiter::new(60, rpm.max(1))),
        None => Arc::new(PerTokenRateLimiter::default_config()),
    };

    let security = Arc::new(SaebyeokGatewaySecurity {
        profile: effective_profile,
        allowed_hosts: cfg.allowed_hosts.clone(),
        token_store,
        auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
        token_rate_limiter,
        model_pins,
        health_hmac_key,
        ros2_state_file: cfg.ros2_state_file.clone(),
        multimodal_stage_lock: Arc::new(Mutex::new(())),
    });

    let (backend, native_backend, ipc_backend, default_model_id) = build_backend_with_native(cfg)?;
    if let Some(ref nb) = native_backend {
        nb.set_strict_model_pin(effective_profile.is_saebyeok() || security.model_pins.is_some());
    }
    let sensory_ring_path = cfg.sensory_ring_path.clone().or_else(|| {
        cfg.ipc_ring_path
            .as_deref()
            .map(derive_multi_sensory_ring_path)
    });
    let listener = TcpListener::bind(&cfg.bind_addr)
        .map_err(|e| format!("failed to bind '{}': {e}", cfg.bind_addr))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking failed: {e}"))?;

    let effective_coding_dx = cfg.coding_dx && !effective_profile.is_saebyeok();
    let profile_banner = if effective_coding_dx {
        "coding"
    } else {
        effective_profile.as_str()
    };
    println!(
        "daehanctl serve-openai listening on http://{local_addr} (profile={profile_banner}, model={default_model_id}, backend={:?}, max_workers={MAX_CONCURRENT_HTTP_WORKERS}, kv_quant={}, queue_timeout={}s, coding_dx={effective_coding_dx})",
        backend.backend_kind(),
        cfg.kv_quant_mode.as_str(),
        cfg.queue_timeout_secs,
    );
    let _ = std::io::stdout().flush();

    let router = if effective_profile.is_saebyeok() {
        // Hard-disable CascadeRouter / cloud fallback (0 cloud escalation in saebyeok profile).
        Arc::new(CascadeRouter::local_only())
    } else {
        let r = Arc::new(CascadeRouter::new(
            cfg.cascade_policy.clone(),
            cfg.workspace_root.clone(),
        ));
        if let Some(ref key_file) = cfg.hmac_key_file {
            r.set_approval_hmac_key_file(key_file.clone());
        }
        r
    };
    let admission = Arc::new(GatewayAdmissionControl::new(
        cfg.max_infer_slots.max(1),
        cfg.kv_quant_mode,
    ));
    let state = Arc::new(ServerState {
        backend,
        native_backend,
        ipc_backend,
        sensory_ring_path,
        default_model_id: RwLock::new(default_model_id),
        req_counter: AtomicU64::new(1),
        active_workers: AtomicUsize::new(0),
        shutdown_flag: Arc::clone(&shutdown_flag),
        solace: Arc::new(SolaceBridgeState::new(
            cfg.gate_agent_sock.clone(),
            cfg.hmac_key_file.clone(),
            cfg.prefer_sim,
        )),
        router,
        admission,
        queue_timeout: Duration::from_secs(cfg.queue_timeout_secs),
        security,
        workspace_root: cfg.workspace_root.clone(),
        coding_dx: effective_coding_dx,
    });

    let mut served = 0u64;

    while !shutdown_flag.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                let _ = stream.set_nonblocking(false);
                // Bounded worker admission (cap <= MAX_CONCURRENT_HTTP_WORKERS).
                let prev = state.active_workers.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_HTTP_WORKERS {
                    state.active_workers.fetch_sub(1, Ordering::AcqRel);
                    // GATE-11: Short write timeout prevents accept-loop hang on saturated pool!
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(
                        BUSY_503_WRITE_TIMEOUT_MS,
                    )));
                    let _ = write_http_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "{\"error\":{\"message\":\"server busy: max concurrent HTTP workers reached\"}}",
                    );
                    continue;
                }
                let st = Arc::clone(&state);
                let spawn_res = std::thread::Builder::new()
                    .name("daehan-openai-worker".to_owned())
                    .spawn(move || {
                        let _guard = WorkerSlotGuard {
                            counter: Arc::clone(&st),
                        };
                        if let Err(err) = handle_http_connection_v4_with_workspace(
                            stream,
                            st.backend.as_ref(),
                            st.native_backend.as_deref(),
                            st.ipc_backend.as_deref(),
                            st.sensory_ring_path.as_deref(),
                            &st.default_model_id,
                            &st.req_counter,
                            &st.shutdown_flag,
                            st.solace.as_ref(),
                            st.router.as_ref(),
                            st.admission.as_ref(),
                            st.queue_timeout,
                            st.security.as_ref(),
                            st.coding_dx,
                            st.workspace_root.as_deref(),
                        ) {
                            eprintln!("daehanctl serve-openai connection error: {err}");
                        }
                    });
                if let Err(err) = spawn_res {
                    state.active_workers.fetch_sub(1, Ordering::AcqRel);
                    eprintln!("daehanctl serve-openai worker spawn failed: {err}");
                    continue;
                }
                served += 1;
                if let Some(limit) = cfg.max_requests {
                    if served >= limit {
                        break;
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                return Err(format!("serve-openai accept error: {e}"));
            }
        }
    }

    // Graceful Drain: stop accepting new inference (`ready = false`, `503 capacity_exhausted`)
    // and let all active in-flight prefill/decode turns finish cleanly before exiting.
    // Keep `draining = true` permanently even if shutdown drain times out.
    let drain_guard = state.admission.begin_drain_and_wait(Duration::from_secs(5));
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while state.active_workers.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    drain_guard.finish_permanent_shutdown();

    Ok((local_addr, served))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct DummyBackend;

    impl InferenceBackendPort for DummyBackend {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::NativeDaehan
        }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(vec![ModelDescriptor {
                id: "dummy-model".to_owned(),
                display_name: "Dummy".to_owned(),
                backend: BackendKind::NativeDaehan,
                arch_spec: None,
                capabilities: BackendCapabilities::default(),
                quantization_label: "test".to_owned(),
            }])
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::default()
        }
        fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            Err(BackendError::BackendUnavailable("dummy".to_owned()))
        }
        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    struct SlowStreamingBackend {
        chunks_emitted: Arc<AtomicUsize>,
    }

    impl InferenceBackendPort for SlowStreamingBackend {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::NativeDaehan
        }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(vec![ModelDescriptor {
                id: "slow-stream".to_owned(),
                display_name: "Slow Stream".to_owned(),
                backend: BackendKind::NativeDaehan,
                arch_spec: None,
                capabilities: BackendCapabilities::default(),
                quantization_label: "test".to_owned(),
            }])
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::default()
        }
        fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            Ok(BackendInferResponse {
                model_id: "slow-stream".to_owned(),
                content: "one two three".to_owned(),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 4,
                completion_tokens: 3,
                elapsed_ms: 10.0,
                tokens_per_sec: 300.0,
                first_token_logprobs: Vec::new(),
            })
        }
        fn infer_stream(
            &self,
            _req: &BackendInferRequest,
            on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
        ) -> Result<BackendInferResponse, BackendError> {
            let pieces = ["tok0 ", "tok1 ", "tok2 ", "tok3 ", "tok4 "];
            let mut full = String::new();
            for (idx, p) in pieces.iter().enumerate() {
                std::thread::sleep(Duration::from_millis(60));
                full.push_str(p);
                self.chunks_emitted.fetch_add(1, Ordering::AcqRel);
                let chunk = StreamTokenChunk {
                    token_id: Some(idx as u32),
                    text_delta: (*p).to_owned(),
                    is_final: false,
                    finish_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: (idx + 1) as u32,
                };
                if !on_chunk(&chunk) {
                    return Ok(BackendInferResponse {
                        model_id: "slow-stream".to_owned(),
                        content: full,
                        tool_calls: Vec::new(),
                        finish_reason: BackendFinishReason::Cancelled,
                        prompt_tokens: 4,
                        completion_tokens: (idx + 1) as u32,
                        elapsed_ms: 60.0,
                        tokens_per_sec: 16.0,
                        first_token_logprobs: Vec::new(),
                    });
                }
            }
            Ok(BackendInferResponse {
                model_id: "slow-stream".to_owned(),
                content: full,
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 4,
                completion_tokens: pieces.len() as u32,
                elapsed_ms: 300.0,
                tokens_per_sec: 16.0,
                first_token_logprobs: Vec::new(),
            })
        }
        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    #[test]
    fn http_head_rejects_oversized_request_line_and_headers() {
        let long_path = "a".repeat(MAX_REQUEST_LINE_BYTES + 32);
        let raw_req = format!("GET /{long_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let mut r1 = BufReader::new(Cursor::new(raw_req.into_bytes()));
        assert!(matches!(
            read_http_request_head(&mut r1),
            Err(HttpHeadError::HeaderTooLarge(_))
        ));

        let big_hdr = "x".repeat(MAX_REQUEST_LINE_BYTES + 32);
        let raw_hdr = format!("GET /health HTTP/1.1\r\nX-Huge: {big_hdr}\r\n\r\n");
        let mut r2 = BufReader::new(Cursor::new(raw_hdr.into_bytes()));
        assert!(matches!(
            read_http_request_head(&mut r2),
            Err(HttpHeadError::HeaderTooLarge(_))
        ));

        let mut many = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..=MAX_HEADERS {
            many.push_str(&format!("X-H-{i}: 1\r\n"));
        }
        many.push_str("\r\n");
        let mut r3 = BufReader::new(Cursor::new(many.into_bytes()));
        assert!(matches!(
            read_http_request_head(&mut r3),
            Err(HttpHeadError::HeaderTooLarge(_))
        ));
    }

    #[test]
    fn handle_http_connection_returns_431_on_oversized_header() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback");
        let addr = listener.local_addr().expect("local_addr");
        let client_handle = std::thread::spawn(move || {
            let mut client = TcpStream::connect(addr).expect("connect");
            let big = "Z".repeat(MAX_REQUEST_LINE_BYTES + 128);
            let req = format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: {big}\r\n\r\n");
            let _ = client.write_all(req.as_bytes());
            let _ = client.flush();
            let mut resp = String::new();
            let _ = client.read_to_string(&mut resp);
            resp
        });

        let (server_stream, _) = listener.accept().expect("accept");
        let backend = DummyBackend;
        let def_model = RwLock::new("dummy".to_owned());
        let counter = AtomicU64::new(0);
        let shutdown = AtomicBool::new(false);
        let solace = SolaceBridgeState::new(None, None, true);
        handle_http_connection(server_stream, &backend, &def_model, &counter, &shutdown, &solace)
            .expect("oversized header should return 431 cleanly");

        let resp = client_handle.join().expect("client thread");
        assert!(
            resp.starts_with("HTTP/1.1 431 Request Header Fields Too Large"),
            "expected HTTP 431 response, got: {resp}"
        );
    }

    #[test]
    fn true_per_token_sse_ttft_before_completion_and_concurrent_models() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let chunks_emitted = Arc::new(AtomicUsize::new(0));
        let backend: Arc<dyn InferenceBackendPort> = Arc::new(SlowStreamingBackend {
            chunks_emitted: Arc::clone(&chunks_emitted),
        });
        let state = Arc::new(ServerState {
            backend,
            native_backend: None,
            ipc_backend: None,
            sensory_ring_path: None,
            workspace_root: None,
            default_model_id: RwLock::new("slow-stream".to_owned()),
            req_counter: AtomicU64::new(1),
            active_workers: AtomicUsize::new(0),
            shutdown_flag: Arc::new(AtomicBool::new(false)),
            solace: Arc::new(SolaceBridgeState::new(None, None, true)),
            router: Arc::new(CascadeRouter::local_only()),
            admission: Arc::new(GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8)),
            queue_timeout: Duration::from_secs(DEFAULT_QUEUE_TIMEOUT_SECS),
            security: Arc::new(SaebyeokGatewaySecurity::desktop_default()),
            coding_dx: false,
        });

        // Accept 2 concurrent connections: (1) slow streaming completion, (2) concurrent /v1/models
        let st_srv = Arc::clone(&state);
        let srv = std::thread::spawn(move || {
            let mut handles = Vec::new();
            for _ in 0..2 {
                let (stream, _) = listener.accept().expect("accept");
                let st = Arc::clone(&st_srv);
                handles.push(std::thread::spawn(move || {
                    let _ = handle_http_connection(
                        stream,
                        st.backend.as_ref(),
                        &st.default_model_id,
                        &st.req_counter,
                        &st.shutdown_flag,
                        st.solace.as_ref(),
                    );
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });

        let t0 = Instant::now();
        let mut sse_client = TcpStream::connect(addr).expect("connect sse");
        let body = r#"{"model":"slow-stream","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        sse_client.write_all(req.as_bytes()).expect("write sse req");
        sse_client.flush().expect("flush");

        // Read first content chunk BEFORE total 300ms stream completes!
        let mut reader = BufReader::new(sse_client);
        let mut first_token_ms = None;
        let mut saw_done = false;
        let mut models_concurrent_ms = None;

        let mut line = String::new();
        while reader.read_line(&mut line).expect("read sse line") > 0 {
            if line.contains("\"content\":\"tok0 \"") && first_token_ms.is_none() {
                first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                // While SSE stream is STILL running (~240ms remaining), fire concurrent GET /v1/models!
                let tm = Instant::now();
                let mut m_client = TcpStream::connect(addr).expect("connect /v1/models");
                m_client
                    .write_all(b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                    .expect("write models");
                let mut m_resp = String::new();
                m_client.read_to_string(&mut m_resp).expect("read models");
                assert!(m_resp.contains("HTTP/1.1 200 OK"), "unexpected /v1/models: {m_resp}");
                assert!(m_resp.contains("slow-stream"));
                models_concurrent_ms = Some(tm.elapsed().as_secs_f64() * 1000.0);
            }
            if line.contains("[DONE]") {
                saw_done = true;
            }
            line.clear();
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        srv.join().expect("server join");

        let ttft = first_token_ms.expect("must receive tok0 delta");
        let models_ms = models_concurrent_ms.expect("concurrent /v1/models must run during stream");
        assert!(saw_done);
        assert!(
            ttft + 100.0 < total_ms,
            "true per-token SSE TTFT ({ttft:.1} ms) must arrive well before completion ({total_ms:.1} ms)"
        );
        assert!(
            models_ms < 100.0,
            "concurrent /v1/models must not block behind decode ({models_ms:.1} ms)"
        );
    }

    struct FinalChunkWithBodyAndToolBackend;

    impl InferenceBackendPort for FinalChunkWithBodyAndToolBackend {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::NativeDaehan
        }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(vec![ModelDescriptor {
                id: "final-delta-model".to_owned(),
                display_name: "Final Delta Model".to_owned(),
                backend: BackendKind::NativeDaehan,
                arch_spec: None,
                capabilities: BackendCapabilities::default(),
                quantization_label: "test".to_owned(),
            }])
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::default()
        }
        fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            // Uses default `InferenceBackendPort::infer_stream`, which emits ONE chunk with
            // `is_final: true` AND non-empty `text_delta` containing `<tool_call>`.
            Ok(BackendInferResponse {
                model_id: "final-delta-model".to_owned(),
                content: "Checking weather <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}</tool_call>".to_owned(),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 5,
                completion_tokens: 12,
                elapsed_ms: 4.0,
                tokens_per_sec: 3000.0,
                first_token_logprobs: Vec::new(),
            })
        }
        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    #[test]
    fn sse_preserves_is_final_non_empty_text_delta_and_emits_streaming_tool_calls() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let client_handle = std::thread::spawn(move || {
            let mut client = TcpStream::connect(addr).expect("connect");
            let body = r#"{"model":"final-delta-model","messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}}],"stream":true}"#;
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            client.write_all(req.as_bytes()).expect("write req");
            client.flush().expect("flush");
            let mut resp = String::new();
            client.read_to_string(&mut resp).expect("read resp");
            resp
        });

        let (server_stream, _) = listener.accept().expect("accept");
        let backend = FinalChunkWithBodyAndToolBackend;
        let def_model = RwLock::new("final-delta-model".to_owned());
        let counter = AtomicU64::new(1);
        let shutdown = AtomicBool::new(false);
        let solace = SolaceBridgeState::new(None, None, true);
        handle_http_connection(server_stream, &backend, &def_model, &counter, &shutdown, &solace)
            .expect("handle_http_connection");

        let resp = client_handle.join().expect("client join");
        assert!(
            resp.contains("Checking weather"),
            "is_final=true non-empty text_delta MUST NOT be dropped: {resp}"
        );
        let tc_pos = resp
            .find("\"tool_calls\":[")
            .expect("SSE delta.tool_calls chunk must be emitted");
        let finish_pos = resp
            .find("\"finish_reason\":\"tool_calls\"")
            .expect("SSE finish_reason must be tool_calls");
        assert!(
            tc_pos < finish_pos,
            "delta.tool_calls chunk must precede finish_reason: tool_calls: {resp}"
        );
        assert!(resp.contains("\"name\":\"get_weather\""), "missing tool name: {resp}");
        assert!(
            !resp.contains("<tool_call>"),
            "GATE-23: raw <tool_call> markup must not leak into SSE text delta: {resp}"
        );
        assert!(resp.contains("data: [DONE]"), "missing [DONE]: {resp}");
    }

    #[test]
    fn phase2_gate11_gate23_http_hardening_and_deferred_sse() {
        // 1. GATE-11: Reject premature EOF mid-headers & duplicate Content-Length
        let mut r_eof = BufReader::new(Cursor::new(b"POST /v1/shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\n".as_slice()));
        assert!(matches!(
            read_http_request_head(&mut r_eof),
            Err(HttpHeadError::BadRequest(_))
        ));

        let mut r_dup = BufReader::new(Cursor::new(
            b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n"
                .as_slice(),
        ));
        assert!(matches!(
            read_http_request_head(&mut r_dup),
            Err(HttpHeadError::BadRequest(_))
        ));

        // 2. GATE-11: Bounded Transfer-Encoding: chunked request decoding
        let mut r_chk = BufReader::new(Cursor::new(
            b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n4\r\n{\"a\"\r\n3\r\n:1}\r\n0\r\n\r\n"
                .as_slice(),
        ));
        let h_chk = read_http_request_head(&mut r_chk).expect("chunked head").unwrap();
        assert!(h_chk.is_chunked);
        let body_chk = read_chunked_request_body(&mut r_chk, 1024).expect("chunked body");
        assert_eq!(body_chk, b"{\"a\":1}");

        // 3. GATE-23: max_tokens 2^32 clamps to u32::MAX instead of truncating to 0; array content extracted
        let req_big = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"text","text":"world"}]}],"max_tokens":4294967296}"#;
        let parsed = parse_chat_request_v36(req_big, "m", false, None)
            .expect("parse")
            .infer_req;
        assert_eq!(parsed.max_tokens, u32::MAX);
        assert_eq!(parsed.messages[0].content, "hello\nworld");

        // 4. temperature > 2.0 (e.g. 999.0) MUST return 400 invalid_request!
        let req_hot = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":999.0}"#;
        let hot_err = parse_chat_request_v36(req_hot, "m", false, None).expect_err("reject 999.0");
        assert_eq!(hot_err.http_status, 400);
        assert_eq!(hot_err.code, OpenAiErrorCode::InvalidRequest);

        // 5. exceeds max_seq_len classifies as InvalidRequest (HTTP 400 context_length_exceeded)
        let ctx_err = classify_ipc_backend_error("ERROR: encoded prompt length 5013 exceeds max_seq_len 4096");
        assert_eq!(map_backend_err_status(&ctx_err).0, 400);
        assert!(format_openai_error_json(&ctx_err).contains("context_length_exceeded"));

        // 6. Deferred SSE 200 returns HTTP 503 JSON on pre-stream BackendUnavailable!
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client_h = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).expect("connect");
            let b = r#"{"model":"dummy","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{b}",
                b.len()
            );
            c.write_all(req.as_bytes()).unwrap();
            c.flush().unwrap();
            let mut resp = String::new();
            c.read_to_string(&mut resp).unwrap();
            resp
        });
        let (srv_stream, _) = listener.accept().expect("accept");
        let backend = DummyBackend; // returns BackendUnavailable before any token!
        let def_model = RwLock::new("dummy".to_owned());
        let counter = AtomicU64::new(1);
        let shutdown = AtomicBool::new(false);
        let solace = SolaceBridgeState::new(None, None, true);
        handle_http_connection(srv_stream, &backend, &def_model, &counter, &shutdown, &solace)
            .expect("handle deferred sse error");
        let resp = client_h.join().unwrap();
        assert!(
            resp.starts_with("HTTP/1.1 503 Service Unavailable"),
            "pre-stream failure MUST return HTTP 503 JSON, not HTTP 200 SSE! got: {resp}"
        );

        // 7. GATE-12: Loopback control guard helper rejects non-loopback peer
        assert!(is_control_peer_allowed(Some(SocketAddr::from(([127, 0, 0, 1], 12345)))));
        assert!(!is_control_peer_allowed(Some(SocketAddr::from(([192, 168, 1, 50], 12345)))));
        assert!(!is_control_peer_allowed(None));
    }

    #[test]
    fn fuzz_read_http_request_head_xorshift64_1500_iters() {
        let mut state: u64 = 0x4779_F022_1234_5678;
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
            if iter % 3 == 0 && len >= 32 {
                let prefix = b"POST /v1/chat HTTP/1.1\r\n";
                buf[..prefix.len()].copy_from_slice(prefix);
            }
            let mut r = BufReader::new(Cursor::new(&buf));
            let _ = read_http_request_head(&mut r);
        }
    }
}
