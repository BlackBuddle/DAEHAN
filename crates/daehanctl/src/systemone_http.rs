// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `X08` + `M27` HTTP endpoint handlers for `daehanctl serve-openai`:
//! - `POST /v1/systemone` (Jev-compatible `noul` / `choice` / `score`, entropy, `422`, single-option fast-path)
//! - `POST /v1/embeddings` (`0`-token deterministic `h_lang` embedding vector)
//! - `POST /v1/vla/latent` (`0`-token `VlaLatentFrame` SHM publish + JSON response)
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use daehan_contract::{
    clamp_vla_control_scalar, decode_h_lang_f32, encode_frame, project_hidden_to_h_lang, sha256,
    VlaLatentFrame, VLA_LATENT_CRC_OFFSET, VLA_LATENT_DIM,
};
use daehan_core::{
    evaluate_systemone_with_scorer, format_systemone_response_json, json_escape_str,
    parse_json_strict_unique, parse_systemone_request_json, BackendChatMessage, BackendChatRole,
    BackendInferRequest, InferenceBackendPort, JsonValue, SystemOneRequest,
    SystemOneValidationError, ToolChoicePolicy,
};
use daehand::LatentShmBridge;

use crate::apps::saebyeok::resolve_wire_model_alias;
use crate::openai_wire::map_backend_error_to_wire;

/// Maximum input strings accepted in a single `POST /v1/embeddings` batch request.
const MAX_EMBEDDING_INPUTS: usize = 64;

static GATEWAY_LATENT_SHM: OnceLock<Result<LatentShmBridge, String>> = OnceLock::new();

/// Process-wide `LatentShmBridge` used by `POST /v1/vla/latent`.
/// On Linux, fails closed if `/dev/shm/daehan_h_lang` cannot be opened/verified (`0600`, matching
/// euid, non-symlink, no group/other write) rather than silently falling back to an isolated ring.
pub fn default_gateway_latent_shm() -> Result<&'static LatentShmBridge, &'static str> {
    let res = GATEWAY_LATENT_SHM.get_or_init(|| LatentShmBridge::open_default().map_err(|e| e.to_string()));
    match res {
        Ok(b) => Ok(b),
        Err(e) => Err(e.as_str()),
    }
}

fn monotonic_like_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
}

fn check_saebyeok_model_guard(
    raw_model: Option<&str>,
    default_model: &str,
    saebyeok_profile: bool,
) -> Result<String, (u16, &'static str, String)> {
    let requested = raw_model.unwrap_or(default_model);
    let low = requested.trim().to_ascii_lowercase();
    if saebyeok_profile && (low.starts_with("cloud/") || low.starts_with("sub/")) {
        return Err((
            403,
            "Forbidden",
            "{\"error\":{\"code\":\"cloud_fallback_disabled\",\"message\":\"cloud/external escalation is hard-disabled in saebyeok profile\"}}".to_owned(),
        ));
    }
    Ok(resolve_wire_model_alias(requested, default_model).to_owned())
}

fn task_hash_from_text(text: &str) -> u64 {
    let d = sha256(text.as_bytes());
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

fn build_systemone_infer_prompt(req: &SystemOneRequest, labels: &[String]) -> String {
    let mut prompt = String::new();
    if let Some(ref ctx) = req.context {
        if !ctx.trim().is_empty() {
            prompt.push_str("Context: ");
            prompt.push_str(ctx.trim());
            prompt.push('\n');
        }
    }
    prompt.push_str("Question: ");
    prompt.push_str(&req.prompt);
    prompt.push_str("\nOptions: ");
    for (i, label) in labels.iter().enumerate() {
        if i > 0 {
            prompt.push_str(" | ");
        }
        prompt.push_str(label);
    }
    prompt.push_str("\nAnswer with exactly one option:");
    prompt
}

fn score_systemone_labels_via_backend(
    req: &SystemOneRequest,
    resolved_model: &str,
    labels: &[String],
    backend: &dyn InferenceBackendPort,
) -> Result<Vec<Vec<f64>>, (u16, &'static str, String)> {
    let infer_req = BackendInferRequest {
        model_id: resolved_model.to_owned(),
        messages: vec![BackendChatMessage::new(
            BackendChatRole::User,
            build_systemone_infer_prompt(req, labels),
        )],
        max_tokens: 1,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoicePolicy::None,
        seed: Some(0),
        enable_thinking: false,
        top_logprobs: labels.len().min(20) as u8,
        allowed_token_ids: Vec::new(),
        gbnf_grammar: None,
    };

    let resp = backend.infer(&infer_req).map_err(|err| {
        let (_, code, text, json) = map_backend_error_to_wire(&err);
        (code, text, json)
    })?;

    // Prefer calibrated `first_token_logprobs` from the backend when available.
    if !resp.first_token_logprobs.is_empty() {
        let floor_lp = resp
            .first_token_logprobs
            .iter()
            .map(|e| f64::from(e.logprob))
            .filter(|v| v.is_finite())
            .fold(0.0f64, f64::min)
            - 2.0;
        let mut out = Vec::with_capacity(labels.len());
        for (idx, label) in labels.iter().enumerate() {
            let norm_label = label.trim().to_ascii_lowercase();
            let idx_str = (idx + 1).to_string();
            let matched = resp.first_token_logprobs.iter().find(|e| {
                let tok = e.token_utf8.trim().to_ascii_lowercase();
                !tok.is_empty()
                    && (tok == norm_label
                        || norm_label.starts_with(&tok)
                        || tok == idx_str)
            });
            let lp = matched
                .map(|e| f64::from(e.logprob))
                .filter(|v| v.is_finite())
                .unwrap_or(floor_lp);
            out.push(vec![lp]);
        }
        return Ok(out);
    }

    // Deterministic fallback when backend omits `first_token_logprobs`: match generated content.
    let answer_norm = resp.content.trim().to_ascii_lowercase();
    let mut matched_idx: Option<usize> = None;
    for (idx, label) in labels.iter().enumerate() {
        let norm_label = label.trim().to_ascii_lowercase();
        if answer_norm == norm_label || answer_norm.starts_with(&norm_label) {
            matched_idx = Some(idx);
            break;
        }
    }
    let out: Vec<Vec<f64>> = (0..labels.len())
        .map(|idx| {
            if matched_idx == Some(idx) {
                vec![-0.05]
            } else if matched_idx.is_some() {
                vec![-4.5]
            } else {
                // Unknown response -> near-uniform high entropy so escalation triggers safely!
                vec![-1.0]
            }
        })
        .collect();
    Ok(out)
}

/// Handle `POST /v1/systemone`: Jev-compatible `noul` / `choice` / `score` decision endpoint.
pub fn handle_systemone_http(
    body_str: &str,
    default_model: &str,
    backend: &dyn InferenceBackendPort,
    saebyeok_profile: bool,
) -> (u16, &'static str, String) {
    let req = match parse_systemone_request_json(body_str) {
        Ok(r) => r,
        Err(err) => return (422, "Unprocessable Entity", err.to_json_422()),
    };
    let resolved_model =
        match check_saebyeok_model_guard(req.model.as_deref(), default_model, saebyeok_profile) {
            Ok(m) => m,
            Err(resp) => return resp,
        };

    match evaluate_systemone_with_scorer(&req, &resolved_model, |labels| {
        score_systemone_labels_via_backend(&req, &resolved_model, labels, backend)
    }) {
        Ok(resp) => (200, "OK", format_systemone_response_json(&resp)),
        Err((code, text, json)) => (code, text, json),
    }
}

/// Handle `POST /v1/embeddings`: `0`-token `lm_head`-bypass real hidden-state embedding endpoint (`M27`).
/// Fails closed if the active backend does not support real `embed_hidden_state` extraction.
pub fn handle_embeddings_http(
    body_str: &str,
    default_model: &str,
    backend: &dyn InferenceBackendPort,
    saebyeok_profile: bool,
) -> (u16, &'static str, String) {
    let root = match parse_json_strict_unique(body_str) {
        Ok(v) => v,
        Err(e) => {
            let err = SystemOneValidationError::new(
                "body",
                "invalid_json",
                format!("malformed JSON: {e}"),
            );
            return (422, "Unprocessable Entity", err.to_json_422());
        }
    };
    let Some(obj) = root.as_object() else {
        let err = SystemOneValidationError::new(
            "body",
            "expected_object",
            "request body must be a JSON object",
        );
        return (422, "Unprocessable Entity", err.to_json_422());
    };

    let raw_model = obj.get("model").and_then(JsonValue::as_str);
    let resolved_model = match check_saebyeok_model_guard(raw_model, default_model, saebyeok_profile)
    {
        Ok(m) => m,
        Err(resp) => return resp,
    };

    if let Some(fmt_val) = obj.get("encoding_format") {
        let ok = fmt_val
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("float"));
        if !ok {
            let err = SystemOneValidationError::new(
                "encoding_format",
                "unsupported_encoding_format",
                "only 'float' encoding_format is supported",
            );
            return (422, "Unprocessable Entity", err.to_json_422());
        }
    }

    let inputs: Vec<String> = match obj.get("input") {
        Some(JsonValue::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonValue::Array(arr)) if !arr.is_empty() && arr.len() <= MAX_EMBEDDING_INPUTS => {
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                match item.as_str() {
                    Some(s) if !s.is_empty() => out.push(s.to_owned()),
                    _ => {
                        let err = SystemOneValidationError::new(
                            "input",
                            "invalid_input_item",
                            format!("input[{idx}] must be a non-empty string"),
                        );
                        return (422, "Unprocessable Entity", err.to_json_422());
                    }
                }
            }
            out
        }
        _ => {
            let err = SystemOneValidationError::new(
                "input",
                "missing_input",
                "missing non-empty 'input' string or array of strings (max 64)",
            );
            return (422, "Unprocessable Entity", err.to_json_422());
        }
    };

    let mut prompt_tokens = 0usize;
    let mut items_json = Vec::with_capacity(inputs.len());
    for (idx, text) in inputs.iter().enumerate() {
        prompt_tokens = prompt_tokens.saturating_add(text.split_whitespace().count().max(1));
        let hidden = match backend.embed_hidden_state(text) {
            Ok(h) if !h.is_empty() => h,
            Ok(_) => {
                let json = "{\"error\":{\"code\":\"empty_hidden_state\",\"message\":\"backend returned an empty hidden state\"}}".to_owned();
                return (503, "Service Unavailable", json);
            }
            Err(err) => {
                let (_, code, status_text, json) = map_backend_error_to_wire(&err);
                return (code, status_text, json);
            }
        };
        let h_fp16 = project_hidden_to_h_lang(&hidden);
        let h_f32 = decode_h_lang_f32(&h_fp16);
        let vec_str: Vec<String> = h_f32.iter().map(|v| format!("{v:.6}")).collect();
        items_json.push(format!(
            "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":[{}]}}",
            vec_str.join(",")
        ));
    }

    let json = format!(
        "{{\"object\":\"list\",\"data\":[{}],\"model\":{},\"generated_tokens\":0,\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}",
        items_json.join(","),
        json_escape_str(&resolved_model),
    );
    (200, "OK", json)
}

/// Handle `POST /v1/vla/latent`: `0`-token `lm_head`-bypass real VLA latent subgoal endpoint + SHM
/// Seqlock publisher (`M27`). Fails closed when the backend lacks real `embed_hidden_state`.
pub fn handle_vla_latent_http(
    body_str: &str,
    default_model: &str,
    backend: &dyn InferenceBackendPort,
    latent_shm: Option<&LatentShmBridge>,
    saebyeok_profile: bool,
) -> (u16, &'static str, String) {
    let root = match parse_json_strict_unique(body_str) {
        Ok(v) => v,
        Err(e) => {
            let err = SystemOneValidationError::new(
                "body",
                "invalid_json",
                format!("malformed JSON: {e}"),
            );
            return (422, "Unprocessable Entity", err.to_json_422());
        }
    };
    let Some(obj) = root.as_object() else {
        let err = SystemOneValidationError::new(
            "body",
            "expected_object",
            "request body must be a JSON object",
        );
        return (422, "Unprocessable Entity", err.to_json_422());
    };

    let raw_model = obj.get("model").and_then(JsonValue::as_str);
    let resolved_model = match check_saebyeok_model_guard(raw_model, default_model, saebyeok_profile)
    {
        Ok(m) => m,
        Err(resp) => return resp,
    };

    let instruction = match obj
        .get("instruction")
        .or_else(|| obj.get("prompt"))
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(s) => s,
        None => {
            let err = SystemOneValidationError::new(
                "instruction",
                "missing_instruction",
                "missing non-empty 'instruction' (or 'prompt') string",
            );
            return (422, "Unprocessable Entity", err.to_json_422());
        }
    };

    let raw_stiffness = match obj.get("stiffness").or_else(|| obj.get("recommended_stiffness")) {
        None | Some(JsonValue::Null) => 0.5f32,
        Some(v) => match v.as_f64() {
            Some(f) => f as f32,
            None => {
                let err = SystemOneValidationError::new(
                    "stiffness",
                    "invalid_type",
                    "'stiffness' must be a number",
                );
                return (422, "Unprocessable Entity", err.to_json_422());
            }
        },
    };
    let raw_vel_scale = match obj.get("vel_scale").or_else(|| obj.get("recommended_vel_scale")) {
        None | Some(JsonValue::Null) => 0.5f32,
        Some(v) => match v.as_f64() {
            Some(f) => f as f32,
            None => {
                let err = SystemOneValidationError::new(
                    "vel_scale",
                    "invalid_type",
                    "'vel_scale' must be a number",
                );
                return (422, "Unprocessable Entity", err.to_json_422());
            }
        },
    };

    let stiffness = clamp_vla_control_scalar(raw_stiffness);
    let vel_scale = clamp_vla_control_scalar(raw_vel_scale);
    let task_hash = obj
        .get("task_hash")
        .and_then(JsonValue::as_u64)
        .unwrap_or_else(|| task_hash_from_text(instruction));
    let publish_shm = match obj.get("publish_shm") {
        None | Some(JsonValue::Null) => true,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => {
            let err = SystemOneValidationError::new(
                "publish_shm",
                "invalid_type",
                "'publish_shm' must be a boolean",
            );
            return (422, "Unprocessable Entity", err.to_json_422());
        }
    };

    let hidden = match backend.embed_hidden_state(instruction) {
        Ok(h) if !h.is_empty() => h,
        Ok(_) => {
            let json = "{\"error\":{\"code\":\"empty_hidden_state\",\"message\":\"backend returned an empty hidden state\"}}".to_owned();
            return (503, "Service Unavailable", json);
        }
        Err(err) => {
            let (_, code, status_text, json) = map_backend_error_to_wire(&err);
            return (code, status_text, json);
        }
    };
    let h_fp16 = project_hidden_to_h_lang(&hidden);
    let mono_ns = monotonic_like_ns();

    let (seq_version, published_shm) = if publish_shm {
        if let Some(bridge) = latent_shm {
            match bridge.publish_frame(mono_ns, task_hash, stiffness, vel_scale, h_fp16) {
                Ok(seq) => (seq, true),
                Err(e) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"shm_publish_failed\",\"message\":{}}}}}",
                        json_escape_str(&e.to_string())
                    );
                    return (503, "Service Unavailable", json);
                }
            }
        } else {
            (2u64, false)
        }
    } else {
        (2u64, false)
    };

    let frame = VlaLatentFrame::new(seq_version, mono_ns, task_hash, stiffness, vel_scale, h_fp16);
    let wire = encode_frame(&frame);
    let crc = u32::from_le_bytes([
        wire[VLA_LATENT_CRC_OFFSET],
        wire[VLA_LATENT_CRC_OFFSET + 1],
        wire[VLA_LATENT_CRC_OFFSET + 2],
        wire[VLA_LATENT_CRC_OFFSET + 3],
    ]);
    let h_f32 = decode_h_lang_f32(&h_fp16);
    let vec_str: Vec<String> = h_f32.iter().map(|v| format!("{v:.6}")).collect();

    let json = format!(
        "{{\"object\":\"vla.latent\",\"model\":{},\"seq_version\":{seq_version},\"monotonic_ns\":{mono_ns},\"task_hash\":{task_hash},\"recommended_stiffness\":{stiffness:.6},\"recommended_vel_scale\":{vel_scale:.6},\"crc32c\":{crc},\"published_shm\":{published_shm},\"generated_tokens\":0,\"h_lang_dim\":{VLA_LATENT_DIM},\"h_lang_f32\":[{}]}}",
        json_escape_str(&resolved_model),
        vec_str.join(","),
    );
    (200, "OK", json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_core::{
        parse_json, BackendCapabilities, BackendError, BackendFinishReason, BackendInferResponse,
        BackendKind, ModelDescriptor, StreamTokenChunk, TokenLogprobEntry,
    };
    use std::sync::atomic::{AtomicU32, Ordering};

    struct MockSystemOneBackend {
        calls: AtomicU32,
        logprobs: Vec<TokenLogprobEntry>,
    }

    impl InferenceBackendPort for MockSystemOneBackend {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::NativeDaehan
        }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(Vec::new())
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::default()
        }
        fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(BackendInferResponse {
                model_id: req.model_id.clone(),
                content: "yes".to_owned(),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 8,
                completion_tokens: 1,
                elapsed_ms: 1.0,
                tokens_per_sec: 1000.0,
                first_token_logprobs: self.logprobs.clone(),
            })
        }
        fn infer_stream(
            &self,
            req: &BackendInferRequest,
            _on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
        ) -> Result<BackendInferResponse, BackendError> {
            self.infer(req)
        }
        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
        fn embed_hidden_state(&self, text: &str) -> Result<Vec<f32>, BackendError> {
            let mut out = vec![0.0f32; 256];
            let d = sha256(text.as_bytes());
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = (f32::from(d[i % 32]) / 255.0) - 0.5;
            }
            Ok(out)
        }
    }

    struct NoEmbedBackend;
    impl InferenceBackendPort for NoEmbedBackend {
        fn backend_kind(&self) -> BackendKind { BackendKind::NativeDaehan }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> { Ok(Vec::new()) }
        fn capabilities(&self) -> BackendCapabilities { BackendCapabilities::default() }
        fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            Err(BackendError::BackendUnavailable("unused".to_owned()))
        }
        fn health_check(&self) -> Result<(), BackendError> { Ok(()) }
    }

    #[test]
    fn test_systemone_http_noul_choice_score_422_and_fast_path() {
        let backend = MockSystemOneBackend {
            calls: AtomicU32::new(0),
            logprobs: vec![
                TokenLogprobEntry {
                    token_id: 1,
                    token_utf8: "yes".to_owned(),
                    logprob: -0.05,
                },
                TokenLogprobEntry {
                    token_id: 2,
                    token_utf8: "no".to_owned(),
                    logprob: -3.2,
                },
            ],
        };

        // 1. Noul -> 200 OK
        let (code, _, body) = handle_systemone_http(
            r#"{"mode":"noul","prompt":"Is gripper closed?"}"#,
            "daehan-test",
            &backend,
            false,
        );
        assert_eq!(code, 200);
        let v = parse_json(&body).unwrap();
        assert!(v.get("p_yes").unwrap().as_f64().unwrap() > 0.95);
        assert_eq!(backend.calls.load(Ordering::Relaxed), 1);

        // 2. Single-option fast-path -> 0 additional backend calls!
        let (code, _, body) = handle_systemone_http(
            r#"{"mode":"choice","prompt":"Only path","options":["proceed"]}"#,
            "daehan-test",
            &backend,
            false,
        );
        assert_eq!(code, 200);
        let v = parse_json(&body).unwrap();
        assert_eq!(v.get("fast_path"), Some(&JsonValue::Bool(true)));
        assert_eq!(backend.calls.load(Ordering::Relaxed), 1);

        // 3. Malformed question -> 422 Unprocessable Entity
        let (code, _, body) = handle_systemone_http(
            r#"{"mode":"choice","prompt":"Empty","options":[]}"#,
            "daehan-test",
            &backend,
            false,
        );
        assert_eq!(code, 422);
        assert!(body.contains("invalid_option_count"));

        // 4. Saebyeok blocks cloud/ escalation -> 403 Forbidden
        let (code, _, _) = handle_systemone_http(
            r#"{"mode":"noul","model":"cloud/gpt","prompt":"hi"}"#,
            "daehan-test",
            &backend,
            true,
        );
        assert_eq!(code, 403);
    }

    #[test]
    fn test_embeddings_and_vla_latent_http_zero_tokens_and_shm_bridge() {
        let backend = MockSystemOneBackend {
            calls: AtomicU32::new(0),
            logprobs: Vec::new(),
        };
        let (code, _, body) = handle_embeddings_http(
            r#"{"input":["pick red mug","place on tray"]}"#,
            "daehan-test",
            &backend,
            false,
        );
        assert_eq!(code, 200);
        let v = parse_json(&body).unwrap();
        assert_eq!(v.get("generated_tokens").and_then(JsonValue::as_u64), Some(0));
        assert_eq!(v.get("data").and_then(JsonValue::as_array).unwrap().len(), 2);

        let shm = LatentShmBridge::in_memory();
        let (code, _, body) = handle_vla_latent_http(
            r#"{"instruction":"grasp handle gently","stiffness":0.01,"vel_scale":9.0}"#,
            "daehan-test",
            &backend,
            Some(&shm),
            false,
        );
        assert_eq!(code, 200);
        let v = parse_json(&body).unwrap();
        assert_eq!(v.get("generated_tokens").and_then(JsonValue::as_u64), Some(0));
        assert_eq!(v.get("published_shm"), Some(&JsonValue::Bool(true)));
        let latest = shm.read_latest(64).expect("frame published to SHM");
        assert_eq!(latest.recommended_stiffness, 0.1);
        assert_eq!(latest.recommended_vel_scale, 1.0);
        assert_eq!(latest.seq_version, 2);

        // Fail-closed: backend without real embed_hidden_state must NEVER return synthetic vectors!
        let (no_emb_code, _, _) = handle_embeddings_http(
            r#"{"input":"hello"}"#,
            "daehan-test",
            &NoEmbedBackend,
            false,
        );
        assert_eq!(no_emb_code, 503);
        let (no_vla_code, _, _) = handle_vla_latent_http(
            r#"{"instruction":"move"}"#,
            "daehan-test",
            &NoEmbedBackend,
            Some(&shm),
            false,
        );
        assert_eq!(no_vla_code, 503);
    }

    #[test]
    fn test_e2_spine_tcp_routes_shield_and_saebyeok_auth() {
        use crate::apps::saebyeok::GatewayProfile;
        use crate::apps::solace::SolaceBridgeState;
        use crate::openai_server::{handle_http_connection_v38, SaebyeokGatewaySecurity};
        use crate::openai_wire::GatewayAdmissionControl;
        use crate::providers::CascadeRouter;
        use daehan_contract::KvQuantMode;
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, AtomicU64};
        use std::sync::RwLock;
        use std::time::Duration;

        let send_raw = |raw_req: &str, saebyeok: bool| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
            let addr = listener.local_addr().unwrap();
            let h = std::thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let backend = MockSystemOneBackend {
                    calls: AtomicU32::new(0),
                    logprobs: vec![
                        TokenLogprobEntry {
                            token_id: 1,
                            token_utf8: "yes".to_owned(),
                            logprob: -0.02,
                        },
                        TokenLogprobEntry {
                            token_id: 2,
                            token_utf8: "no".to_owned(),
                            logprob: -4.0,
                        },
                    ],
                };
                let model = RwLock::new("daehan-e2".to_owned());
                let cnt = AtomicU64::new(0);
                let stop = AtomicBool::new(false);
                let solace = SolaceBridgeState::new(None, None, true);
                let router = CascadeRouter::local_only();
                let adm = GatewayAdmissionControl::new(1, KvQuantMode::RhtInt8);
                let mut sec = SaebyeokGatewaySecurity::desktop_default();
                if saebyeok {
                    sec.profile = GatewayProfile::Saebyeok;
                }
                let _ = handle_http_connection_v38(
                    stream,
                    &backend,
                    None,
                    None,
                    None,
                    &model,
                    &cnt,
                    &stop,
                    &solace,
                    &router,
                    &adm,
                    Duration::from_secs(2),
                    &sec,
                );
            });
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(raw_req.as_bytes()).unwrap();
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            h.join().unwrap();
            resp
        };

        // 1. Live POST /v1/systemone over TCP -> 200 OK
        let body = r#"{"mode":"noul","prompt":"Safe?"}"#;
        let req = format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let resp = send_raw(&req, false);
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "got: {resp}");
        assert!(resp.contains("\"systemone.decision\""));

        // 2. Pre-Body HTTP shield (421 bad Host) remains active on /v1/systemone!
        let bad_host = format!(
            "POST /v1/systemone HTTP/1.1\r\nHost: evil.example\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        assert!(send_raw(&bad_host, false).starts_with("HTTP/1.1 421"));

        // 3. --profile saebyeok auth blocks unauthenticated /v1/vla/latent with 401!
        let vla_body = r#"{"instruction":"move left"}"#;
        let vla_req = format!(
            "POST /v1/vla/latent HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{vla_body}",
            vla_body.len()
        );
        assert!(send_raw(&vla_req, true).starts_with("HTTP/1.1 401"));
        assert!(send_raw(&vla_req, false).starts_with("HTTP/1.1 200 OK"));

        // 4. Live POST /v1/embeddings over TCP -> 200 OK
        let emb_body = r#"{"input":"hello robot"}"#;
        let emb_req = format!(
            "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{emb_body}",
            emb_body.len()
        );
        let emb_resp = send_raw(&emb_req, false);
        assert!(emb_resp.starts_with("HTTP/1.1 200 OK"), "got: {emb_resp}");
        assert!(emb_resp.contains("\"generated_tokens\":0"));
    }
}
