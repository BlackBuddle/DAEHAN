// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Air-gapped external routing plane strictly inside `daehanctl` (`U3-1`–`U3-5`):
//! - [`local_companion`]: Anti-self-loop verified loopback companion (`Ollama`/`llama-server`).
//! - [`transport`]: Zero-crate (`0` `rustls`) hardened `CurlSubprocessTransport` + `StdTcpTransport`.
//! - [`cloud_adapter`]: OpenAI / Anthropic / Gemini / OpenRouter SSE adapter + circuit breaker.
//! - [`cli_bridge`]: Manual-`@cli`-only `daehan-gated` Landlock-confined subscription CLI bridge.
//! - [`CascadeRouter`]: Coordinates [`CascadeRouterPolicy`], [`OutboundLeakGuard`], per-session
//!   monotonic [`TaintLevel`], `< 5 ms` failover to local `daehand`, and zero-escape
//!   [`ProviderOrigin::ExternalUntrusted`] confinement.

pub mod cli_bridge;
pub mod cloud_adapter;
pub mod local_companion;
pub mod transport;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use daehan_contract::{
    CascadeRouteMode, EgressVerdict, ProviderKind, ProviderOrigin, TaintLevel,
};
use daehan_core::{
    allows_hippocampus_or_sleep_write, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, CascadeRouteDecision, CascadeRouterPolicy, CascadeTurnInput,
    InferenceBackendPort, StreamTokenChunk,
};
use daehan_gate::{ct_eq_32, from_hex_32, hmac_sha256, load_hmac_key_file_strict, sha256, to_hex};

use crate::providers::cli_bridge::{CliInvocationContext, SubscriptionCliBridge};
use crate::providers::cloud_adapter::CloudProviderAdapter;

/// Canonical HTTP header carrying a single-use HMAC-SHA256 interactive user approval token (`B-02`).
pub const HEADER_APPROVAL_TOKEN: &str = "X-Daehan-Approval-Token";
/// Maximum permitted lifetime (`300 s`) for an interactive HTTP approval token.
pub const MAX_INTERACTIVE_APPROVAL_TTL_SECS: u64 = 300;
/// Maximum tracked non-expired replay entries before failing closed.
const MAX_APPROVAL_REPLAY_ENTRIES: usize = 4096;

/// Privileged operation scope authorized by a single-use HMAC-SHA256 HTTP approval token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InteractiveApprovalOp {
    ManualCli(ProviderKind),
    OverflowConfirm,
    RouteModeOverride(CascadeRouteMode),
}

impl InteractiveApprovalOp {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ManualCli(ProviderKind::ClaudeCli) => "cli:claude",
            Self::ManualCli(ProviderKind::CodexCli) => "cli:codex",
            Self::ManualCli(ProviderKind::GeminiCli) => "cli:gemini",
            Self::ManualCli(_) => "cli:invalid",
            Self::OverflowConfirm => "overflow_confirm",
            Self::RouteModeOverride(CascadeRouteMode::LocalOnly) => "route_mode:LocalOnly",
            Self::RouteModeOverride(CascadeRouteMode::PerModelAlias) => "route_mode:PerModelAlias",
            Self::RouteModeOverride(CascadeRouteMode::LocalFirstEscalate) => {
                "route_mode:LocalFirstEscalate"
            }
            Self::RouteModeOverride(CascadeRouteMode::CloudPrimaryLocalFallback) => {
                "route_mode:CloudPrimaryLocalFallback"
            }
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "cli:claude" => Some(Self::ManualCli(ProviderKind::ClaudeCli)),
            "cli:codex" => Some(Self::ManualCli(ProviderKind::CodexCli)),
            "cli:gemini" => Some(Self::ManualCli(ProviderKind::GeminiCli)),
            "overflow_confirm" => Some(Self::OverflowConfirm),
            other => {
                let mode_str = other.strip_prefix("route_mode:")?;
                CascadeRouteMode::parse_str(mode_str).map(Self::RouteModeOverride)
            }
        }
    }
}

/// Monotonic egress-permissiveness rank used to prevent unsigned `X-Daehan-Route-Mode` widening.
#[must_use]
pub const fn route_mode_egress_rank(mode: CascadeRouteMode) -> u8 {
    match mode {
        CascadeRouteMode::LocalOnly => 0,
        CascadeRouteMode::PerModelAlias => 1,
        CascadeRouteMode::LocalFirstEscalate => 2,
        CascadeRouteMode::CloudPrimaryLocalFallback => 3,
    }
}

/// Computes canonical SHA-256 request digest binding `session_id` and raw HTTP body bytes.
#[must_use]
pub fn compute_http_approval_request_digest(session_id: &str, body_bytes: &[u8]) -> [u8; 32] {
    let mut pre = Vec::with_capacity(16 + session_id.len() + body_bytes.len());
    pre.extend_from_slice(b"DHHTTPREQ01\0");
    pre.extend_from_slice(session_id.as_bytes());
    pre.push(0);
    pre.extend_from_slice(body_bytes);
    sha256(&pre)
}

/// Mints a canonical single-use HMAC-SHA256 HTTP interactive approval token signed with `gate_hmac.key`:
/// `v1.<op>.<nonce_hex>.<expires_unix_secs>.<hmac_hex>`.
#[must_use]
pub fn mint_interactive_approval_token(
    hmac_key: &[u8; 32],
    op: InteractiveApprovalOp,
    request_digest: &[u8; 32],
    nonce_hex: &str,
    expires_unix_secs: u64,
) -> String {
    let digest_hex = to_hex(request_digest);
    let msg = format!(
        "DHHTTPAPPROVAL01\0{}\0{}\0{}\0{}",
        op.as_str(),
        digest_hex,
        nonce_hex,
        expires_unix_secs,
    );
    let mac = hmac_sha256(hmac_key, msg.as_bytes());
    format!(
        "v1.{}.{}.{}.{}",
        op.as_str(),
        nonce_hex,
        expires_unix_secs,
        to_hex(&mac),
    )
}

#[derive(Debug, Clone)]
enum ApprovalKeySource {
    Unconfigured,
    StaticKey([u8; 32]),
    KeyFile(PathBuf),
}

/// Constant-time single-use HMAC-SHA256 verifier with bounded replay protection (`B-02`).
pub struct InteractiveApprovalVerifier {
    key_source: Mutex<ApprovalKeySource>,
    consumed_nonces: Mutex<BTreeMap<String, u64>>,
}

impl InteractiveApprovalVerifier {
    #[must_use]
    pub fn unconfigured() -> Self {
        Self {
            key_source: Mutex::new(ApprovalKeySource::Unconfigured),
            consumed_nonces: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn set_static_key(&self, key: [u8; 32]) {
        if let Ok(mut g) = self.key_source.lock() {
            *g = ApprovalKeySource::StaticKey(key);
        }
    }

    pub fn set_key_file(&self, path: PathBuf) {
        if let Ok(mut g) = self.key_source.lock() {
            *g = ApprovalKeySource::KeyFile(path);
        }
    }

    fn resolve_key(&self) -> Result<[u8; 32], String> {
        let src = self
            .key_source
            .lock()
            .map_err(|_| "approval key lock poisoned".to_owned())?
            .clone();
        match src {
            ApprovalKeySource::Unconfigured => Err(
                "interactive approval HMAC key is not configured on serve-openai (fail-closed)"
                    .to_owned(),
            ),
            ApprovalKeySource::StaticKey(k) => Ok(k),
            ApprovalKeySource::KeyFile(p) => load_hmac_key_file_strict(&p)
                .map_err(|e| format!("failed to load gate_hmac.key fail-closed: {e}")),
        }
    }

    /// Constant-time verify and atomically consume a single-use HMAC-SHA256 approval token.
    pub fn verify_and_consume(
        &self,
        raw_token: &str,
        request_digest: &[u8; 32],
        now_unix_secs: u64,
    ) -> Result<InteractiveApprovalOp, String> {
        let key = self.resolve_key()?;
        let trimmed = raw_token.trim();
        let parts: Vec<&str> = trimmed.split('.').collect();
        if parts.len() != 5 || parts[0] != "v1" {
            return Err("malformed interactive approval token".to_owned());
        }
        let op = InteractiveApprovalOp::parse_str(parts[1])
            .ok_or_else(|| "unsupported interactive approval token op".to_owned())?;
        let nonce_hex = parts[2];
        if nonce_hex.len() < 16
            || nonce_hex.len() > 64
            || !nonce_hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("invalid interactive approval token nonce".to_owned());
        }
        let expires_unix_secs = parts[3]
            .parse::<u64>()
            .map_err(|_| "invalid interactive approval token expiry".to_owned())?;
        if now_unix_secs > expires_unix_secs {
            return Err("interactive approval token has expired".to_owned());
        }
        if expires_unix_secs.saturating_sub(now_unix_secs) > MAX_INTERACTIVE_APPROVAL_TTL_SECS {
            return Err("interactive approval token TTL exceeds 300s maximum".to_owned());
        }
        let provided_mac = from_hex_32(parts[4])
            .ok_or_else(|| "invalid interactive approval token HMAC hex".to_owned())?;

        let digest_hex = to_hex(request_digest);
        let msg = format!(
            "DHHTTPAPPROVAL01\0{}\0{}\0{}\0{}",
            op.as_str(),
            digest_hex,
            nonce_hex,
            expires_unix_secs,
        );
        let expected_mac = hmac_sha256(&key, msg.as_bytes());
        if !ct_eq_32(&provided_mac, &expected_mac) {
            return Err("interactive approval token HMAC verification failed".to_owned());
        }

        let replay_key = format!(
            "{}:{}:{}",
            op.as_str(),
            nonce_hex.to_ascii_lowercase(),
            parts[4].to_ascii_lowercase(),
        );
        let mut used = self
            .consumed_nonces
            .lock()
            .map_err(|_| "approval replay cache lock poisoned".to_owned())?;
        used.retain(|_, &mut exp| exp >= now_unix_secs);
        if used.contains_key(&replay_key) {
            return Err("interactive approval token replay rejected (single-use only)".to_owned());
        }
        if used.len() >= MAX_APPROVAL_REPLAY_ENTRIES {
            return Err("interactive approval replay cache saturated (fail-closed)".to_owned());
        }
        used.insert(replay_key, expires_unix_secs);
        Ok(op)
    }
}

/// Per-request routing context supplied by `serve-openai` or interactive CLI callers.
#[derive(Debug, Clone)]
pub struct RoutedTurnRequest {
    pub session_id: String,
    pub mode_override: Option<CascadeRouteMode>,
    pub infer_req: BackendInferRequest,
    pub prompt_tokens_est: u32,
    pub user_confirmed_context_overflow: bool,
    pub explicit_cloud_prefix: bool,
    pub explicit_interactive_cli_opt_in: Option<ProviderKind>,
    pub is_unattended_background: bool,
    pub react_stall_streak: u8,
    pub sensitive_input_active: bool,
    pub caller_taint_hint: TaintLevel,
}

/// Completed routed inference response carrying mandatory [`ProviderOrigin`] and persistence gate.
#[derive(Debug, Clone)]
pub struct RoutedTurnResponse {
    pub response: BackendInferResponse,
    pub provider_kind: ProviderKind,
    pub origin: ProviderOrigin,
    pub session_taint_after: TaintLevel,
    pub clamped_from_external: bool,
    pub hippocampus_or_sleep_write_allowed: bool,
}

/// Fail-closed routing error mapped directly to HTTP status codes in `serve-openai`.
#[derive(Debug, Clone)]
pub enum CascadeDispatchError {
    Rejected {
        http_status: u16,
        verdict: EgressVerdict,
        reason: String,
    },
    RequireUserOverflowConfirm {
        prompt_tokens: u32,
        local_max_context_tokens: u32,
    },
    Backend(BackendError),
}

/// Live hybrid cascade router wired into `daehanctl serve-openai` (`spec.md` §4.3).
pub struct CascadeRouter {
    policy: CascadeRouterPolicy,
    workspace_root: Option<PathBuf>,
    cloud_adapters: BTreeMap<ProviderKind, Arc<CloudProviderAdapter>>,
    cli_bridges: BTreeMap<ProviderKind, Arc<SubscriptionCliBridge>>,
    session_taints: Mutex<BTreeMap<String, TaintLevel>>,
    approval_verifier: InteractiveApprovalVerifier,
}

impl CascadeRouter {
    #[must_use]
    pub fn new(policy: CascadeRouterPolicy, workspace_root: Option<PathBuf>) -> Self {
        Self {
            policy,
            workspace_root,
            cloud_adapters: BTreeMap::new(),
            cli_bridges: BTreeMap::new(),
            session_taints: Mutex::new(BTreeMap::new()),
            approval_verifier: InteractiveApprovalVerifier::unconfigured(),
        }
    }

    #[must_use]
    pub fn local_only() -> Self {
        Self::new(CascadeRouterPolicy::default(), None)
    }

    /// Configure an in-memory 32-byte operator HMAC key for single-use HTTP approval tokens.
    pub fn set_approval_hmac_key(&self, key: [u8; 32]) {
        self.approval_verifier.set_static_key(key);
    }

    /// Configure a strict `0600` `gate_hmac.key` path for single-use HTTP approval tokens.
    pub fn set_approval_hmac_key_file(&self, path: PathBuf) {
        self.approval_verifier.set_key_file(path);
    }

    /// Constant-time verify and consume a single-use HMAC-SHA256 interactive HTTP approval token.
    pub fn verify_interactive_approval(
        &self,
        raw_token: &str,
        request_digest: &[u8; 32],
        now_unix_secs: u64,
    ) -> Result<InteractiveApprovalOp, String> {
        self.approval_verifier
            .verify_and_consume(raw_token, request_digest, now_unix_secs)
    }

    pub fn register_cloud_adapter(&mut self, adapter: Arc<CloudProviderAdapter>) {
        self.cloud_adapters.insert(adapter.provider_kind(), adapter);
    }

    pub fn register_cli_bridge(&mut self, bridge: Arc<SubscriptionCliBridge>) {
        let kind = bridge.provider_kind();
        if bridge.is_enabled() && !self.policy.enabled_cli_providers.contains(&kind) {
            self.policy.enabled_cli_providers.push(kind);
        }
        self.cli_bridges.insert(kind, bridge);
    }

    #[must_use]
    pub fn policy(&self) -> &CascadeRouterPolicy {
        &self.policy
    }

    /// Monotonically raise `session_id`'s taint floor (`Clean -> UntrustedRead -> BlockedExternal`).
    pub fn record_session_taint(&self, session_id: &str, taint: TaintLevel) -> TaintLevel {
        if let Ok(mut map) = self.session_taints.lock() {
            let entry = map.entry(session_id.to_owned()).or_insert(TaintLevel::Clean);
            *entry = entry.join(taint);
            return *entry;
        }
        taint
    }

    #[must_use]
    pub fn session_taint(&self, session_id: &str) -> TaintLevel {
        self.session_taints
            .lock()
            .ok()
            .and_then(|m| m.get(session_id).copied())
            .unwrap_or(TaintLevel::Clean)
    }

    #[must_use]
    pub fn workspace_has_airgap_sentinel(&self) -> bool {
        self.workspace_root
            .as_ref()
            .is_some_and(|root| root.join(".daehan-airgap").exists())
    }

    /// Evaluate routing policy without executing inference.
    #[must_use]
    pub fn plan_route(&self, turn: &RoutedTurnRequest) -> CascadeRouteDecision {
        let effective_taint = self
            .session_taint(&turn.session_id)
            .join(turn.caller_taint_hint);
        let primary_circuit_open = self
            .policy
            .primary_cloud_provider
            .and_then(|k| self.cloud_adapters.get(&k))
            .is_some_and(|a| a.is_circuit_open());

        let input = CascadeTurnInput {
            mode_override: turn.mode_override,
            requested_model_alias: &turn.infer_req.model_id,
            messages: &turn.infer_req.messages,
            session_taint: effective_taint,
            workspace_has_airgap_sentinel: self.workspace_has_airgap_sentinel(),
            sensitive_input_active: turn.sensitive_input_active,
            prompt_tokens: turn.prompt_tokens_est,
            user_confirmed_context_overflow: turn.user_confirmed_context_overflow,
            explicit_cloud_prefix: turn.explicit_cloud_prefix,
            explicit_interactive_cli_opt_in: turn.explicit_interactive_cli_opt_in,
            is_unattended_background: turn.is_unattended_background,
            react_stall_streak: turn.react_stall_streak,
            primary_cloud_circuit_open: primary_circuit_open,
        };
        self.policy.decide_route(&input)
    }

    /// Execute a routed turn (streaming or non-streaming) enforcing:
    /// - `OutboundLeakGuard` blocking ANY `UntrustedRead` / secrets / `.daehan-airgap`.
    /// - Manual-`@cli` `HTTP 403` guard on unattended/cascade calls.
    /// - Context-overflow confirmation gate (`0` silent off-host overflow).
    /// - Automatic `< 5 ms` failover to local `daehand` on cloud circuit-open/429/timeout.
    /// - Mandatory [`ProviderOrigin::ExternalUntrusted`] tagging, monotonic `UntrustedRead`
    ///   taint latch, and `hippocampus_or_sleep_write_allowed == false` on all external outputs.
    pub fn dispatch(
        &self,
        local_backend: &dyn InferenceBackendPort,
        turn: &RoutedTurnRequest,
        stream_cb: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
    ) -> Result<RoutedTurnResponse, CascadeDispatchError> {
        let _ = self.record_session_taint(&turn.session_id, turn.caller_taint_hint);
        let decision = self.plan_route(turn);

        match decision {
            CascadeRouteDecision::RejectExplicitExternal {
                http_status,
                verdict,
                reason,
            } => Err(CascadeDispatchError::Rejected {
                http_status,
                verdict,
                reason,
            }),
            CascadeRouteDecision::RequireUserOverflowConfirm {
                prompt_tokens,
                local_max_context_tokens,
                ..
            } => Err(CascadeDispatchError::RequireUserOverflowConfirm {
                prompt_tokens,
                local_max_context_tokens,
            }),
            CascadeRouteDecision::DispatchLocalDaehand {
                clamped_from_external,
                ..
            } => {
                let resp = match stream_cb {
                    Some(cb) => local_backend.infer_stream(&turn.infer_req, cb),
                    None => local_backend.infer(&turn.infer_req),
                }
                .map_err(CascadeDispatchError::Backend)?;
                let taint_after = self.session_taint(&turn.session_id);
                Ok(RoutedTurnResponse {
                    response: resp,
                    provider_kind: ProviderKind::LocalDaehand,
                    origin: ProviderOrigin::LocalAirGapped,
                    session_taint_after: taint_after,
                    clamped_from_external,
                    hippocampus_or_sleep_write_allowed: allows_hippocampus_or_sleep_write(
                        ProviderOrigin::LocalAirGapped,
                        taint_after,
                    ),
                })
            }
            CascadeRouteDecision::DispatchCloudHttps {
                provider,
                remote_model_id,
            } => {
                let mut req = turn.infer_req.clone();
                if let Some(m) = remote_model_id {
                    req.model_id = m;
                }
                if let Some(adapter) = self.cloud_adapters.get(&provider) {
                    let cloud_res = match stream_cb {
                        Some(cb) => {
                            let mut cloud_emitted_any = false;
                            let cloud_attempt = {
                                let mut wrapped_cb = |chunk: &StreamTokenChunk| -> bool {
                                    if !chunk.text_delta.is_empty() {
                                        cloud_emitted_any = true;
                                    }
                                    cb(chunk)
                                };
                                adapter.infer_stream(&req, &mut wrapped_cb)
                            };
                            match cloud_attempt {
                                Ok(r) => Ok(r),
                                Err(cloud_err) => {
                                    if cloud_emitted_any {
                                        return Err(CascadeDispatchError::Backend(cloud_err));
                                    }
                                    // Pre-first-token failover to air-gapped local `daehand` in < 5 ms,
                                    // forwarding `stream_cb` so SSE clients receive every fallback chunk!
                                    let local_r = local_backend
                                        .infer_stream(&turn.infer_req, cb)
                                        .map_err(CascadeDispatchError::Backend)?;
                                    let taint_after = self.session_taint(&turn.session_id);
                                    return Ok(RoutedTurnResponse {
                                        response: local_r,
                                        provider_kind: ProviderKind::LocalDaehand,
                                        origin: ProviderOrigin::LocalAirGapped,
                                        session_taint_after: taint_after,
                                        clamped_from_external: true,
                                        hippocampus_or_sleep_write_allowed:
                                            allows_hippocampus_or_sleep_write(
                                                ProviderOrigin::LocalAirGapped,
                                                taint_after,
                                            ),
                                    });
                                }
                            }
                        }
                        None => adapter.infer(&req),
                    };
                    match cloud_res {
                        Ok(resp) => {
                            let origin = ProviderOrigin::ExternalUntrusted;
                            let taint_after = self.record_session_taint(
                                &turn.session_id,
                                origin.inbound_taint_floor(),
                            );
                            Ok(RoutedTurnResponse {
                                response: resp,
                                provider_kind: provider,
                                origin,
                                session_taint_after: taint_after,
                                clamped_from_external: false,
                                hippocampus_or_sleep_write_allowed:
                                    allows_hippocampus_or_sleep_write(origin, taint_after),
                            })
                        }
                        Err(_) => {
                            let local_r = local_backend
                                .infer(&turn.infer_req)
                                .map_err(CascadeDispatchError::Backend)?;
                            let taint_after = self.session_taint(&turn.session_id);
                            Ok(RoutedTurnResponse {
                                response: local_r,
                                provider_kind: ProviderKind::LocalDaehand,
                                origin: ProviderOrigin::LocalAirGapped,
                                session_taint_after: taint_after,
                                clamped_from_external: true,
                                hippocampus_or_sleep_write_allowed:
                                    allows_hippocampus_or_sleep_write(
                                        ProviderOrigin::LocalAirGapped,
                                        taint_after,
                                    ),
                            })
                        }
                    }
                } else {
                    // No cloud adapter registered for target vendor -> fail over to local `daehand`.
                    let resp = match stream_cb {
                        Some(cb) => local_backend.infer_stream(&turn.infer_req, cb),
                        None => local_backend.infer(&turn.infer_req),
                    }
                    .map_err(CascadeDispatchError::Backend)?;
                    let taint_after = self.session_taint(&turn.session_id);
                    Ok(RoutedTurnResponse {
                        response: resp,
                        provider_kind: ProviderKind::LocalDaehand,
                        origin: ProviderOrigin::LocalAirGapped,
                        session_taint_after: taint_after,
                        clamped_from_external: true,
                        hippocampus_or_sleep_write_allowed: allows_hippocampus_or_sleep_write(
                            ProviderOrigin::LocalAirGapped,
                            taint_after,
                        ),
                    })
                }
            }
            CascadeRouteDecision::DispatchManualCli { provider } => {
                let Some(bridge) = self.cli_bridges.get(&provider) else {
                    return Err(CascadeDispatchError::Rejected {
                        http_status: 403,
                        verdict: EgressVerdict::DenyManualCliOnly,
                        reason: format!(
                            "manual @cli bridge '{}' is not configured/enabled",
                            provider.as_str()
                        ),
                    });
                };
                let prompt = turn
                    .infer_req
                    .messages
                    .iter()
                    .map(|m| m.content.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                let ctx = CliInvocationContext {
                    is_interactive_user_opt_in: turn.explicit_interactive_cli_opt_in
                        == Some(provider),
                    explicit_cli_prefix: true,
                    is_unattended_background: turn.is_unattended_background,
                    react_loop_auto_escalation: false,
                };
                let cli_out = bridge
                    .invoke_manual_turn(&turn.session_id, ctx, &prompt)
                    .map_err(|e| CascadeDispatchError::Rejected {
                        http_status: 403,
                        verdict: EgressVerdict::DenyManualCliOnly,
                        reason: e.to_string(),
                    })?;

                let origin = ProviderOrigin::ExternalUntrusted;
                let taint_after =
                    self.record_session_taint(&turn.session_id, origin.inbound_taint_floor());
                let content = cli_out.result.redacted_stdout_utf8;
                let comp_tokens = content.split_whitespace().count() as u32;
                if let Some(cb) = stream_cb {
                    let _ = cb(&StreamTokenChunk {
                        token_id: None,
                        text_delta: content.clone(),
                        is_final: true,
                        finish_reason: Some("stop".to_owned()),
                        prompt_tokens: turn.prompt_tokens_est,
                        completion_tokens: comp_tokens,
                    });
                }
                Ok(RoutedTurnResponse {
                    response: BackendInferResponse {
                        model_id: format!("sub/{}", provider.as_str()),
                        content,
                        tool_calls: Vec::new(),
                        finish_reason: BackendFinishReason::Stop,
                        prompt_tokens: turn.prompt_tokens_est,
                        completion_tokens: comp_tokens,
                        elapsed_ms: 1.0,
                        tokens_per_sec: f64::from(comp_tokens) * 1000.0,
                        first_token_logprobs: Vec::new(),
                    },
                    provider_kind: provider,
                    origin,
                    session_taint_after: taint_after,
                    clamped_from_external: false,
                    hippocampus_or_sleep_write_allowed: allows_hippocampus_or_sleep_write(
                        origin,
                        taint_after,
                    ),
                })
            }
        }
    }
}
