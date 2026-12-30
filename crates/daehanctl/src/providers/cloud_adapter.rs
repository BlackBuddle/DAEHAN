// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-crate (`0` `rustls`, `#![forbid(unsafe_code)]`) HTTPS cloud provider adapter (`U3-3`)
//! supporting `OpenAI`, `Anthropic`, `Gemini`, and `OpenRouter` over [`HttpsStreamTransport`]
//! with [`ProviderSseDecoder`], [`ProviderCircuitBreaker`], [`redact_secrets`], and mandatory
//! [`ProviderOrigin::ExternalUntrusted`] provenance tagging.

use std::env;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use daehan_contract::{ProviderKind, ProviderOrigin};
use daehan_core::{
    encode_anthropic_messages_request, encode_gemini_generate_content_request,
    encode_openai_chat_request, redact_secrets, BackendCapabilities, BackendError,
    BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    InferenceBackendPort, ModelDescriptor, ProviderCircuitBreaker, ProviderSseDecoder,
    ProviderSseEvent, ProviderWireDialect, StreamTokenChunk,
};

use crate::providers::transport::{
    CurlSubprocessTransport, HttpsStreamRequest, HttpsStreamTransport,
};

/// Configuration for an external HTTPS API-key [`CloudProviderAdapter`].
#[derive(Debug, Clone)]
pub struct CloudProviderConfig {
    pub provider_kind: ProviderKind,
    pub endpoint_url: String,
    pub default_model: String,
    pub api_key_env: String,
    /// Optional in-memory key for isolated unit/integration tests (NEVER logged).
    pub inline_api_key_override: Option<String>,
    pub connect_timeout: Duration,
    pub total_timeout: Duration,
}

impl CloudProviderConfig {
    /// Construct canonical default HTTPS endpoint and API-key env var for a cloud provider.
    pub fn canonical(provider_kind: ProviderKind, default_model: impl Into<String>) -> Result<Self, BackendError> {
        let model = default_model.into();
        let (endpoint_url, api_key_env) = match provider_kind {
            ProviderKind::OpenAiApi => (
                "https://api.openai.com/v1/chat/completions".to_owned(),
                "DAEHAN_OPENAI_API_KEY".to_owned(),
            ),
            ProviderKind::AnthropicApi => (
                "https://api.anthropic.com/v1/messages".to_owned(),
                "ANTHROPIC_API_KEY".to_owned(),
            ),
            ProviderKind::GeminiApi => (
                format!(
                    "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
                ),
                "GEMINI_API_KEY".to_owned(),
            ),
            ProviderKind::OpenRouterApi => (
                "https://openrouter.ai/api/v1/chat/completions".to_owned(),
                "OPENROUTER_API_KEY".to_owned(),
            ),
            other => {
                return Err(BackendError::InvalidRequest(format!(
                    "CloudProviderAdapter supports HTTPS API providers only, got {:?}",
                    other
                )));
            }
        };
        Ok(Self {
            provider_kind,
            endpoint_url,
            default_model: model,
            api_key_env,
            inline_api_key_override: None,
            connect_timeout: Duration::from_secs(10),
            total_timeout: Duration::from_secs(120),
        })
    }

    #[must_use]
    pub const fn wire_dialect(&self) -> ProviderWireDialect {
        match self.provider_kind {
            ProviderKind::AnthropicApi => ProviderWireDialect::AnthropicMessages,
            ProviderKind::GeminiApi => ProviderWireDialect::GeminiGenerateContent,
            _ => ProviderWireDialect::OpenAiChatCompletions,
        }
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Hardened API-key cloud adapter built strictly over [`HttpsStreamTransport`].
pub struct CloudProviderAdapter {
    config: CloudProviderConfig,
    transport: Arc<dyn HttpsStreamTransport>,
    circuit: Mutex<ProviderCircuitBreaker>,
}

impl CloudProviderAdapter {
    /// Construct a production adapter backed by hardened [`CurlSubprocessTransport`].
    pub fn new(config: CloudProviderConfig) -> Result<Self, BackendError> {
        if !config.provider_kind.is_cloud_https_api() {
            return Err(BackendError::InvalidRequest(format!(
                "provider {:?} is not an HTTPS API-key cloud adapter",
                config.provider_kind
            )));
        }
        let transport = Arc::new(CurlSubprocessTransport::new()?);
        Ok(Self {
            config,
            transport,
            circuit: Mutex::new(ProviderCircuitBreaker::new()),
        })
    }

    /// Construct with an explicit [`HttpsStreamTransport`] (e.g. loopback regression or mock).
    pub fn with_transport(
        config: CloudProviderConfig,
        transport: Arc<dyn HttpsStreamTransport>,
    ) -> Result<Self, BackendError> {
        if !config.provider_kind.is_cloud_https_api() {
            return Err(BackendError::InvalidRequest(format!(
                "provider {:?} is not an HTTPS API-key cloud adapter",
                config.provider_kind
            )));
        }
        Ok(Self {
            config,
            transport,
            circuit: Mutex::new(ProviderCircuitBreaker::new()),
        })
    }

    #[must_use]
    pub const fn provider_kind(&self) -> ProviderKind {
        self.config.provider_kind
    }

    #[must_use]
    pub const fn provider_origin(&self) -> ProviderOrigin {
        ProviderOrigin::ExternalUntrusted
    }

    #[must_use]
    pub fn is_circuit_open(&self) -> bool {
        self.circuit
            .lock()
            .map(|cb| cb.is_open_at(now_epoch_ms()))
            .unwrap_or(false)
    }

    fn resolve_api_key(&self) -> Result<String, BackendError> {
        if let Some(ref k) = self.config.inline_api_key_override {
            let trimmed = k.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_owned());
            }
        }
        env::var(&self.config.api_key_env)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                BackendError::BackendUnavailable(format!(
                    "cloud provider {} missing API key env '{}'",
                    self.config.provider_kind.as_str(),
                    self.config.api_key_env
                ))
            })
    }

    fn encode_request_body(&self, req: &BackendInferRequest) -> Result<String, BackendError> {
        match self.config.wire_dialect() {
            ProviderWireDialect::OpenAiChatCompletions => encode_openai_chat_request(req, true),
            ProviderWireDialect::AnthropicMessages => encode_anthropic_messages_request(req, true),
            ProviderWireDialect::GeminiGenerateContent => encode_gemini_generate_content_request(req),
        }
    }

    fn build_auth_headers(&self, api_key: &str) -> Vec<(&'static str, String)> {
        match self.config.provider_kind {
            ProviderKind::AnthropicApi => vec![
                ("x-api-key", api_key.to_owned()),
                ("anthropic-version", "2023-06-01".to_owned()),
            ],
            ProviderKind::GeminiApi => vec![("x-goog-api-key", api_key.to_owned())],
            _ => vec![("Authorization", format!("Bearer {api_key}"))],
        }
    }
}

impl InferenceBackendPort for CloudProviderAdapter {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::ExternalOpenAi
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        Ok(vec![ModelDescriptor {
            id: self.config.default_model.clone(),
            display_name: format!(
                "{} ({})",
                self.config.default_model,
                self.config.provider_kind.as_str()
            ),
            backend: BackendKind::ExternalOpenAi,
            arch_spec: None,
            capabilities: self.capabilities(),
            quantization_label: "cloud-https".to_owned(),
        }])
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: false,
            supports_speculative: false,
            supports_ple: false,
            max_context_tokens: 128_000,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        self.infer_stream(req, &mut |_| true)
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        let now_ms = now_epoch_ms();
        if let Ok(mut cb) = self.circuit.lock() {
            if !cb.allows_dispatch(now_ms) {
                return Err(BackendError::BackendUnavailable(format!(
                    "cloud provider {} circuit breaker is open",
                    self.config.provider_kind.as_str()
                )));
            }
        }

        let mut eff = req.clone();
        if eff.model_id.trim().is_empty() {
            eff.model_id = self.config.default_model.clone();
        }
        let body_json = self.encode_request_body(&eff)?;
        let api_key = self.resolve_api_key()?;
        let owned_headers = self.build_auth_headers(&api_key);
        let header_refs: Vec<(&str, &str)> = owned_headers
            .iter()
            .map(|(k, v)| (*k, v.as_str()))
            .collect();

        let transport_req = HttpsStreamRequest {
            url: &self.config.endpoint_url,
            headers: &header_refs,
            body_json: body_json.as_bytes(),
            connect_timeout: self.config.connect_timeout,
            total_timeout: self.config.total_timeout,
        };

        let mut decoder = ProviderSseDecoder::new(self.config.wire_dialect(), &eff.model_id);
        let mut completion_tokens = 0u32;
        let mut cancelled = false;
        let mut decode_err: Option<BackendError> = None;
        let mut non_sse_lines = Vec::new();
        let t0 = Instant::now();

        let status = match self.transport.post_sse_stream(&transport_req, &mut |line| {
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && !trimmed.starts_with("data:")
                && !trimmed.starts_with("event:")
                && !trimmed.starts_with(':')
                && non_sse_lines.len() < 8
            {
                non_sse_lines.push(redact_secrets(trimmed));
            }
            match decoder.feed_line(line) {
                Ok(events) => {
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
                                return false;
                            }
                        }
                    }
                    true
                }
                Err(e) => {
                    decode_err = Some(BackendError::InferenceFailed(redact_secrets(&e.to_string())));
                    false
                }
            }
        }) {
            Ok(code) => code,
            Err(BackendError::Timeout { elapsed_ms }) => {
                if let Ok(mut cb) = self.circuit.lock() {
                    cb.record_ttfb_timeout(now_epoch_ms());
                }
                return Err(BackendError::Timeout { elapsed_ms });
            }
            Err(e) => {
                return Err(BackendError::BackendUnavailable(redact_secrets(&e.to_string())));
            }
        };

        if let Ok(mut cb) = self.circuit.lock() {
            cb.record_http_status(status, None, now_epoch_ms());
        }

        if status == 429 {
            return Err(BackendError::RateLimited {
                retry_after_ms: 30_000,
            });
        }
        if !(200..=299).contains(&status) {
            let detail = redact_secrets(&non_sse_lines.join(" "));
            return Err(BackendError::BackendUnavailable(format!(
                "cloud provider {} returned HTTP {status}: {detail}",
                self.config.provider_kind.as_str()
            )));
        }
        if let Some(err) = decode_err {
            return Err(err);
        }

        let mut resp = decoder.into_response(t0.elapsed().as_secs_f64() * 1000.0);
        if cancelled {
            resp.finish_reason = BackendFinishReason::Cancelled;
        }
        Ok(resp)
    }

    fn health_check(&self) -> Result<(), BackendError> {
        if self.is_circuit_open() {
            return Err(BackendError::BackendUnavailable(
                "cloud provider circuit breaker is open".to_owned(),
            ));
        }
        let _ = self.resolve_api_key()?;
        Ok(())
    }
}
