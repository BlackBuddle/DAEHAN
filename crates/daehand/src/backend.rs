// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Air-Gapped Local Native `InferenceBackendPort` adapter (`docs/INVARIANTS.md` Clauses 11 & 19;
//! `#![forbid(unsafe_code)]`, zero TCP/HTTP network I/O, pure local GPU+CPU compute + Unix/SHM IPC):
//! - [`NativeDaehanBackend`]: single-path wrapper around [`UnifiedComposableEngine`] serving
//!   `DHHOT002` v2 (`Qwen3.6`), `DHHOT002` v3 GPU+CPU `Qwen4` MoE (`W4` + `4.25-4.50b` `IQ4_XS`/`Q4_K`
//!   + `HC4` + `QSA` + `DHPLE001` + `1L MTP`), and `DHHOT002` v3 `GQA Dense` (`Llama`, `Qwen2.5/3`,
//!   `Gemma`, `Mistral`) with unload-before-load `0 B` VRAM leak live cross-family hot-swap.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock};

use std::time::{SystemTime, UNIX_EPOCH};

use daehan_contract::{to_hex_lower, ChatTemplateKind, KvQuantMode, ModelArchSpec, TurnTimingsReport};
use daehan_core::{
    format_multiturn_chatml_messages, parse_structured_tool_calls_with_policy,
    propagate_handoff_taint, split_thinking_and_content, BackendCapabilities, BackendChatMessage,
    BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse,
    BackendKind, BackendToolDef, ExtendedSamplingParams, InferenceBackendPort, ModelDescriptor,
    RgbImage, StreamTokenChunk, ToolChoicePolicy, DEFAULT_VRAM_HEADROOM_PCT,
};

fn sanitize_backend_internal_err(raw: String) -> String {
    let low = raw.to_ascii_lowercase();
    let has_path = low.contains(".daehan-slab")
        || low.contains(".daehan-hot")
        || raw.contains("\\\\")
        || raw.as_bytes().windows(3).any(|w| {
            w[0].is_ascii_alphabetic() && w[1] == b':' && matches!(w[2], b'\\' | b'/')
        })
        || ["/home/", "/root/", "/var/", "/tmp/", "/etc/", "/mnt/", "/opt/", "/usr/", "/users/", "/data/"]
            .iter()
            .any(|p| low.contains(p));
    if has_path {
        eprintln!("[daehand backend masked error] {raw}");
        "internal backend error; check daemon logs for details".to_owned()
    } else {
        raw
    }
}

use crate::composable_engine::{ComposableV3Telemetry, UnifiedComposableEngine};
use crate::inference::{HeterogeneousInferenceEngine, PromptTurnOptions};
use crate::radix_store::{
    read_handoff_packet_verified_confined, write_handoff_packet_atomic_confined,
    HandoffExportOptions, HandoffFileSummary, RadixStoreError,
};

/// Summary returned after fail-closed `DHHAND01` import into [`NativeDaehanBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffImportSummary {
    pub path: PathBuf,
    pub seq_len: usize,
    pub model_fingerprint_crc32c: u32,
    pub kv_quant_mode: KvQuantMode,
    pub cold_kv_bits: u8,
    pub gqa_layer_count: u32,
    pub deltanet_layer_count: u32,
    pub tainted: bool,
    pub payload_sha256_hex: String,
    pub deltanet_digest_sha256_hex: String,
}

/// Air-gapped local backend mode for `daehand` (`Clause 19`: `daehand` is strictly local compute
/// + Unix/SHM IPC with zero TCP/HTTP networking; external/cloud/companion HTTP routing lives in `daehanctl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DaemonBackendMode {
    #[default]
    Native,
}

impl DaemonBackendMode {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "daehan" => Ok(Self::Native),
            other => Err(format!(
                "invalid --backend '{other}': daehand is strictly air-gapped local native compute ('native'); configure external/companion routing in daehanctl"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
        }
    }
}

/// Format multi-turn chat messages according to the model's [`ChatTemplateKind`].
#[must_use]
pub fn format_messages_for_template(
    template: ChatTemplateKind,
    messages: &[BackendChatMessage],
) -> (Option<String>, String) {
    match template {
        ChatTemplateKind::Qwen | ChatTemplateKind::ChatMl => {
            format_multiturn_chatml_messages(messages)
        }
        ChatTemplateKind::Llama3 => {
            let mut out = String::new();
            for m in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(m.role.as_str());
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&m.content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            (None, out)
        }
        ChatTemplateKind::Gemma => {
            let mut out = String::new();
            for m in messages {
                let role_lbl = match m.role {
                    BackendChatRole::Assistant => "model",
                    _ => "user",
                };
                out.push_str("<start_of_turn>");
                out.push_str(role_lbl);
                out.push('\n');
                out.push_str(&m.content);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
            (None, out)
        }
        ChatTemplateKind::Raw => {
            let joined = messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            (None, joined)
        }
    }
}

#[must_use]
pub fn build_tools_system_prompt(
    existing_sys: Option<String>,
    tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
) -> Option<String> {
    if matches!(tool_choice, ToolChoicePolicy::None) || tools.is_empty() {
        return existing_sys;
    }
    let mut block = String::from(
        "You have access to the following tools. To invoke a tool, emit <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>:\n",
    );
    for t in tools {
        block.push_str("- ");
        block.push_str(&t.name);
        if !t.description.trim().is_empty() {
            block.push_str(": ");
            block.push_str(t.description.trim());
        }
        let params = if t.parameters_json.trim().is_empty() {
            "{}"
        } else {
            t.parameters_json.trim()
        };
        block.push_str(" | parameters=");
        block.push_str(params);
        block.push('\n');
    }
    match tool_choice {
        ToolChoicePolicy::Required => {
            block.push_str("You MUST invoke at least one of the declared tools above via <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>.\n");
        }
        ToolChoicePolicy::Named(name) => {
            let trimmed = name.trim();
            block.push_str("You MUST invoke the tool \"");
            block.push_str(trimmed);
            block.push_str("\" via <tool_call>{\"name\":\"");
            block.push_str(trimmed);
            block.push_str("\",\"arguments\":{...}}</tool_call>.\n");
        }
        ToolChoicePolicy::Auto | ToolChoicePolicy::None => {}
    }
    match existing_sys {
        Some(mut sys) => {
            if !sys.is_empty() {
                sys.push('\n');
            }
            sys.push_str(&block);
            Some(sys)
        }
        None => Some(block),
    }
}

/// Air-gapped local native DAEHAN adapter implementing [`InferenceBackendPort`] through the single
/// converged [`UnifiedComposableEngine`] (`DHHOT002` v2 `Qwen3.6`, `DHHOT002` v3 `Qwen4` MoE, and
/// `DHHOT002` v3 `GQA Dense`).
///
/// Metadata (`list_models`, `capabilities`, `health_check`) is served via `RwLock` so concurrent
/// `/v1/models` and `/v1/health` checks NEVER block behind an active generation.
pub struct NativeDaehanBackend {
    model_id: RwLock<String>,
    descriptor: RwLock<Option<ModelDescriptor>>,
    last_model_dir: RwLock<Option<PathBuf>>,
    is_loaded: AtomicBool,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    kv_quant_mode: RwLock<KvQuantMode>,
    last_turn_timings: RwLock<TurnTimingsReport>,
    last_kv_free_pct: RwLock<f32>,
    strict_model_pin: AtomicBool,
    inner: Mutex<Option<UnifiedComposableEngine>>,
}

impl NativeDaehanBackend {
    /// Wrap an already-loaded [`HeterogeneousInferenceEngine`] inside [`UnifiedComposableEngine`].
    #[must_use]
    pub fn from_qwen36_engine(
        model_id: impl Into<String>,
        engine: HeterogeneousInferenceEngine,
        max_context_tokens: u32,
    ) -> Self {
        let id = model_id.into();
        let headroom = engine.vram_headroom_pct();
        let unified = UnifiedComposableEngine::from_heterogeneous(
            id.clone(),
            PathBuf::new(),
            engine,
            max_context_tokens as usize,
        );
        let desc = unified.descriptor().clone();
        Self {
            model_id: RwLock::new(id),
            descriptor: RwLock::new(Some(desc)),
            last_model_dir: RwLock::new(None),
            is_loaded: AtomicBool::new(true),
            prefer_sim: false,
            max_seq_len: max_context_tokens as usize,
            vram_headroom_pct: headroom,
            kv_quant_mode: RwLock::new(KvQuantMode::RhtInt8),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
            strict_model_pin: AtomicBool::new(false),
            inner: Mutex::new(Some(unified)),
        }
    }

    /// Auto-detect `DHHOT002` ABI version (`2` vs `3`, Dense vs MoE) in `model_dir` and load
    /// [`UnifiedComposableEngine`] cleanly with default `50%` free-VRAM headroom (`<= 50%` active).
    pub fn load(model_dir: &Path, prefer_sim: bool, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_headroom(model_dir, prefer_sim, max_seq_len, DEFAULT_VRAM_HEADROOM_PCT)
    }

    /// Load with explicit proportional `--vram-headroom-pct` floor (`>= 12.0`).
    pub fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        Self::load_with_options(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            KvQuantMode::RhtInt8,
        )
    }

    /// Load with explicit proportional VRAM headroom floor and [`KvQuantMode`] (`rht_int8` | `f32`).
    pub fn load_with_options(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        kv_quant_mode: KvQuantMode,
    ) -> Result<Self, String> {
        let unified = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            kv_quant_mode,
        )?;
        let active_kv = unified.kv_quant_mode();
        let dir_id = unified.model_id().to_owned();
        let descriptor = unified.descriptor().clone();
        Ok(Self {
            model_id: RwLock::new(dir_id),
            descriptor: RwLock::new(Some(descriptor)),
            last_model_dir: RwLock::new(Some(model_dir.to_path_buf())),
            is_loaded: AtomicBool::new(true),
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            kv_quant_mode: RwLock::new(active_kv),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
            strict_model_pin: AtomicBool::new(false),
            inner: Mutex::new(Some(unified)),
        })
    }

    /// Active KV cache quantization mode (`rht_int8` or `f32`; non-blocking read).
    #[must_use]
    pub fn kv_quant_mode(&self) -> KvQuantMode {
        self.kv_quant_mode
            .read()
            .map(|g| *g)
            .unwrap_or(KvQuantMode::RhtInt8)
    }

    /// Switch active KV cache quantization mode on the underlying engine cleanly.
    pub fn set_kv_quant_mode(&self, mode: KvQuantMode) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        if let Some(eng) = guard.as_mut() {
            eng.set_kv_quant_mode(mode)
                .map_err(BackendError::InferenceFailed)?;
        }
        if let Ok(mut g) = self.kv_quant_mode.write() {
            *g = mode;
        }
        Ok(())
    }

    /// Live per-turn telemetry from the most recent completed inference turn (non-blocking read).
    #[must_use]
    pub fn last_turn_timings(&self) -> TurnTimingsReport {
        self.last_turn_timings
            .read()
            .map(|g| *g)
            .unwrap_or_default()
    }

    /// Live remaining KV cache capacity percentage (non-blocking read).
    #[must_use]
    pub fn last_kv_free_pct(&self) -> f32 {
        self.last_kv_free_pct.read().map(|g| *g).unwrap_or(100.0)
    }

    /// Run an inference turn with optional v3.5 [`ExtendedSamplingParams`] (`min_p`, penalties).
    pub fn infer_with_extended_sampling(
        &self,
        req: &BackendInferRequest,
        extended_sampling: Option<ExtendedSamplingParams>,
        on_chunk: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
    ) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl_with_ext(req, extended_sampling, on_chunk)
    }

    #[must_use]
    pub fn model_id(&self) -> String {
        self.model_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "daehan-native".to_owned())
    }

    #[must_use]
    pub fn descriptor(&self) -> Option<ModelDescriptor> {
        self.descriptor.read().ok().and_then(|g| g.clone())
    }

    #[must_use]
    pub fn is_model_loaded(&self) -> bool {
        self.is_loaded.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn arch_spec(&self) -> Option<ModelArchSpec> {
        self.descriptor
            .read()
            .ok()
            .and_then(|g| g.as_ref().and_then(|d| d.arch_spec.clone()))
    }

    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(UnifiedComposableEngine::allocated_device_bytes))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn last_midpoint_swap_vram_bytes(&self) -> u64 {
        self.inner
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .map(UnifiedComposableEngine::last_midpoint_swap_vram_bytes)
            })
            .unwrap_or(0)
    }

    /// Enable or disable speculative decoding on the underlying [`UnifiedComposableEngine`].
    pub fn set_speculative_enabled(&self, enabled: bool) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        match guard.as_mut() {
            Some(eng) => eng.set_speculative_enabled(enabled),
            None => {
                return Err(BackendError::BackendUnavailable(
                    "native model is currently unloaded".to_owned(),
                ))
            }
        }
        Ok(())
    }

    /// Snapshot composable telemetry (`None` when running the `HeterogeneousGpu` fast path or unloaded).
    #[must_use]
    pub fn composable_v3_telemetry(&self) -> Option<ComposableV3Telemetry> {
        let guard = self.inner.lock().ok()?;
        let eng = guard.as_ref()?;
        if eng.is_heterogeneous_gpu() {
            None
        } else {
            Some(eng.telemetry().clone())
        }
    }

    /// Enable or disable strict `saebyeok` model-pin allowlist mode (disables coding aliases).
    pub fn set_strict_model_pin(&self, strict: bool) {
        self.strict_model_pin.store(strict, Ordering::Release);
    }

    /// Export live KV + `30L` DeltaNet + PLE/QSA/MTP session state into a SHA-256 `DHHAND01` file
    /// confined to `default_handoff_state_dir()`.
    pub fn export_session_handoff(
        &self,
        path: &Path,
        tainted_override: bool,
        source_session_hash: u64,
    ) -> Result<HandoffFileSummary, BackendError> {
        self.export_session_handoff_in_root(path, None, tainted_override, source_session_hash)
    }

    /// Export live session state into a SHA-256 `DHHAND01` file confined to `allowed_root`
    /// (or `default_handoff_state_dir()` when `None`).
    pub fn export_session_handoff_in_root(
        &self,
        path: &Path,
        allowed_root: Option<&Path>,
        tainted_override: bool,
        source_session_hash: u64,
    ) -> Result<HandoffFileSummary, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let eng = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native model is currently unloaded".to_owned())
        })?;
        let het = eng.as_heterogeneous_mut().ok_or_else(|| {
            BackendError::InvalidRequest(
                "session handoff export requires heterogeneous GPU engine".to_owned(),
            )
        })?;
        let snap = het
            .export_live_prefix_snapshot_for_handoff()
            .map_err(|e| BackendError::InvalidRequest(sanitize_backend_internal_err(e)))?;
        let effective_tainted = propagate_handoff_taint(het.is_handoff_tainted(), tainted_override);
        let created_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        write_handoff_packet_atomic_confined(
            path,
            allowed_root,
            &snap,
            &HandoffExportOptions {
                tainted: effective_tainted,
                source_session_hash,
                created_unix_secs,
                boundary_deviations_q16: Vec::new(),
            },
        )
        .map_err(|e| match e {
            RadixStoreError::ConfinedPathRejected(msg) => BackendError::InvalidRequest(msg),
            other => BackendError::InferenceFailed(sanitize_backend_internal_err(other.to_string())),
        })
    }

    /// Import and fail-closed SHA-256 verify a `DHHAND01` handoff file for `0`-prefill restoration.
    /// Unauthenticated external files default to tainted (`Clause 20`).
    pub fn import_session_handoff(&self, path: &Path) -> Result<HandoffImportSummary, BackendError> {
        self.import_session_handoff_in_root(path, None, false)
    }

    /// Import and fail-closed SHA-256 verify a `DHHAND01` handoff file with monotonic `tainted_override`.
    /// Unauthenticated external files default to tainted (`Clause 20`).
    pub fn import_session_handoff_with_taint(
        &self,
        path: &Path,
        tainted_override: bool,
    ) -> Result<HandoffImportSummary, BackendError> {
        self.import_session_handoff_in_root(path, None, tainted_override)
    }

    /// Import and fail-closed SHA-256 verify a `DHHAND01` handoff file confined to `allowed_root`
    /// (or `default_handoff_state_dir()` when `None`). Because unkeyed SHA-256 only detects
    /// accidental corruption and cannot authenticate untrusted external files against tampering,
    /// external file imports always propagate taint (`Clause 20`).
    pub fn import_session_handoff_in_root(
        &self,
        path: &Path,
        allowed_root: Option<&Path>,
        tainted_override: bool,
    ) -> Result<HandoffImportSummary, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let eng = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native model is currently unloaded".to_owned())
        })?;
        let het = eng.as_heterogeneous_mut().ok_or_else(|| {
            BackendError::InvalidRequest(
                "session handoff import requires heterogeneous GPU engine".to_owned(),
            )
        })?;
        let expected_fp = het.model_fingerprint_crc32c();
        let decoded = read_handoff_packet_verified_confined(
            path,
            allowed_root,
            Some(expected_fp),
            None,
        )
        .map_err(|e| match e {
            RadixStoreError::ConfinedPathRejected(msg) => BackendError::InvalidRequest(msg),
            other => BackendError::InvalidRequest(sanitize_backend_internal_err(
                format!("DHHAND01 verification failed: {other}"),
            )),
        })?;
        // Unkeyed SHA-256 cannot authenticate untrusted external files against local tampering;
        // fail-closed to tainted unless verified under a trusted keyed HMAC.
        let unauthenticated_external = true;
        let packet_tainted = propagate_handoff_taint(
            propagate_handoff_taint(decoded.header.is_tainted(), tainted_override),
            unauthenticated_external,
        );
        let payload_sha256_hex = to_hex_lower(&decoded.header.payload_sha256);
        let deltanet_digest_sha256_hex = to_hex_lower(&decoded.header.deltanet_digest_sha256);
        let gqa_layer_count = decoded.header.gqa_layer_count;
        let deltanet_layer_count = decoded.header.deltanet_layer_count;
        let cold_kv_bits = decoded.header.cold_kv_bits;
        let seq_len = decoded.snapshot.seq_len;
        let fp = decoded.snapshot.model_fingerprint_crc32c;

        let res = het.import_prefix_snapshot_for_handoff(decoded.snapshot, packet_tainted);
        let new_kv = het.kv_quant_mode();
        if let Ok(mut g) = self.kv_quant_mode.write() {
            *g = new_kv;
        }
        res.map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e)))?;

        let effective_tainted = het.is_handoff_tainted();
        Ok(HandoffImportSummary {
            path: path.to_path_buf(),
            seq_len,
            model_fingerprint_crc32c: fp,
            kv_quant_mode: new_kv,
            cold_kv_bits,
            gqa_layer_count,
            deltanet_layer_count,
            tainted: effective_tainted,
            payload_sha256_hex,
            deltanet_digest_sha256_hex,
        })
    }

    fn accepts_model_id(&self, req_id: &str) -> bool {
        let trimmed = req_id.trim();
        let cur_id = self.model_id();
        if trimmed == cur_id
            || trimmed == "default"
            || trimmed == "daehan"
            || trimmed == "daehan-resident"
            || self
                .descriptor
                .read()
                .ok()
                .and_then(|g| {
                    g.as_ref().and_then(|d| {
                        d.arch_spec
                            .as_ref()
                            .map(|s| s.arch_name.eq_ignore_ascii_case(trimmed))
                    })
                })
                .unwrap_or(false)
        {
            return true;
        }
        if self.strict_model_pin.load(Ordering::Acquire) {
            return false;
        }
        let low = trimmed.to_ascii_lowercase();
        matches!(
            low.as_str(),
            "local" | "auto" | "qwen4" | "qwen4-35b-a3b" | "daehan-coding"
        ) || low.starts_with("claude-")
            || low.starts_with("gpt-")
            || low.starts_with("o1")
            || low.starts_with("o3")
            || low.starts_with("o4")
            || low.starts_with("codex-")
            || low.starts_with("qwen4")
    }

    fn infer_impl(
        &self,
        req: &BackendInferRequest,
        on_chunk: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
    ) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl_with_ext(req, None, on_chunk)
    }

    fn infer_impl_with_ext(
        &self,
        req: &BackendInferRequest,
        extended_sampling: Option<ExtendedSamplingParams>,
        mut on_chunk: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
    ) -> Result<BackendInferResponse, BackendError> {
        req.validate()?;
        if !self.accepts_model_id(&req.model_id) {
            return Err(BackendError::ModelNotFound(req.model_id.clone()));
        }

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;

        // Lazy reload if previously unloaded via `unload_model()`.
        if guard.is_none() {
            let reload_dir = self
                .last_model_dir
                .read()
                .ok()
                .and_then(|g| g.clone())
                .ok_or_else(|| {
                    BackendError::BackendUnavailable(
                        "no model loaded (call POST /v1/models/load)".to_owned(),
                    )
                })?;
            let desired_kv = self.kv_quant_mode();
            let unified = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
                &reload_dir,
                self.prefer_sim,
                self.max_seq_len,
                self.vram_headroom_pct,
                desired_kv,
            )
            .map_err(|e| BackendError::BackendUnavailable(sanitize_backend_internal_err(e)))?;
            let desc = unified.descriptor().clone();
            let id = unified.model_id().to_owned();
            if let Ok(mut d) = self.descriptor.write() {
                *d = Some(desc);
            }
            if let Ok(mut mid) = self.model_id.write() {
                *mid = id;
            }
            self.is_loaded.store(true, Ordering::Release);
            *guard = Some(unified);
        }

        let cur_model_id = self.model_id();
        let template = self
            .descriptor
            .read()
            .ok()
            .and_then(|g| g.as_ref().and_then(|d| d.arch_spec.as_ref().map(|s| s.chat_template)))
            .unwrap_or(ChatTemplateKind::Qwen);
        let (sys_opt, prompt_body) = format_messages_for_template(template, &req.messages);
        let sys_opt = build_tools_system_prompt(sys_opt, &req.tools, &req.tool_choice);
        let all_images: Vec<RgbImage> = req
            .messages
            .iter()
            .flat_map(|m| m.images.iter().cloned())
            .collect();
        if !all_images.is_empty() && !self.capabilities().supports_vision {
            return Err(BackendError::InvalidRequest(
                "active model does not support vision inputs".to_owned(),
            ));
        }

        let engine = guard.as_mut().expect("engine loaded");
        engine.set_pending_extended_sampling(extended_sampling);
        let opts = PromptTurnOptions {
            top_p: req.top_p,
            stop_sequences: &req.stop_sequences,
            seed: req.seed,
            enable_thinking: req.enable_thinking,
            top_logprobs: req.top_logprobs,
            allowed_token_ids: &req.allowed_token_ids,
            gbnf_grammar: req.gbnf_grammar.as_deref(),
        };
        let has_stream_cb = on_chunk.is_some();
        let mut stream_adapter =
            |tok_id: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                if let Some(cb) = on_chunk.as_mut() {
                    let chunk = StreamTokenChunk {
                        token_id: Some(tok_id),
                        text_delta: delta.to_owned(),
                        is_final: false,
                        finish_reason: None,
                        prompt_tokens: p_toks as u32,
                        completion_tokens: g_toks as u32,
                    };
                    cb(&chunk)
                } else {
                    true
                }
            };
        let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> = if has_stream_cb {
            Some(&mut stream_adapter)
        } else {
            None
        };

        let rep = engine
            .run_prompt_turn_multimodal_unified(
                sys_opt.as_deref(),
                &prompt_body,
                &all_images,
                req.max_tokens as usize,
                req.temperature,
                false,
                &opts,
                cb_opt,
            )
            .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e)))?;

        let (reasoning_part, visible_part) = split_thinking_and_content(&rep.response_text);
        let (cleaned_visible, tool_calls) = parse_structured_tool_calls_with_policy(
            &visible_part,
            &req.tools,
            &req.tool_choice,
        );
        let content = if tool_calls.is_empty() {
            rep.response_text
        } else if reasoning_part.is_empty() {
            cleaned_visible
        } else {
            format!("<think>{reasoning_part}</think>{cleaned_visible}")
        };
        let has_legacy_validated = matches!(req.tool_choice, ToolChoicePolicy::Auto)
            && req.tools.is_empty()
            && !rep.validated_tool_calls.is_empty();
        let finish_reason = if rep.cancelled {
            BackendFinishReason::Cancelled
        } else if !tool_calls.is_empty() || has_legacy_validated {
            BackendFinishReason::ToolCalls
        } else if rep.finish_by_stop {
            BackendFinishReason::Stop
        } else {
            BackendFinishReason::Length
        };

        if !rep.cancelled {
            if let Some(cb) = on_chunk.as_mut() {
                let final_chunk = StreamTokenChunk {
                    token_id: None,
                    text_delta: String::new(),
                    is_final: true,
                    finish_reason: Some(finish_reason.as_str().to_owned()),
                    prompt_tokens: rep.prompt_tokens as u32,
                    completion_tokens: rep.generated_tokens as u32,
                };
                let _ = cb(&final_chunk);
            }
        }

        let elapsed_ms = rep.elapsed_ms.max(0.001);
        let tps = if rep.decode_ms > 0.0 {
            (rep.generated_tokens as f64) * 1000.0 / rep.decode_ms
        } else {
            (rep.generated_tokens as f64) * 1000.0 / elapsed_ms
        };
        if let Ok(mut g) = self.last_turn_timings.write() {
            *g = rep.timings;
        }
        if let Ok(mut g) = self.last_kv_free_pct.write() {
            *g = rep.kv_free_pct;
        }
        Ok(BackendInferResponse {
            model_id: cur_model_id,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens: rep.prompt_tokens as u32,
            completion_tokens: rep.generated_tokens as u32,
            elapsed_ms,
            tokens_per_sec: tps,
            first_token_logprobs: rep.first_token_logprobs,
        })
    }
}

impl InferenceBackendPort for NativeDaehanBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeDaehan
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        let guard = self
            .descriptor
            .read()
            .map_err(|_| BackendError::BackendUnavailable("descriptor lock poisoned".to_owned()))?;
        Ok(guard.iter().cloned().collect())
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.descriptor
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|d| d.capabilities))
            .unwrap_or_default()
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl(req, None)
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl(req, Some(on_chunk))
    }

    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let trimmed = model_dir.trim();
        if trimmed.is_empty() {
            return Err(BackendError::InvalidRequest(
                "model_dir cannot be empty".to_owned(),
            ));
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let path = PathBuf::from(trimmed);
        let new_desc = if let Some(eng) = guard.as_mut() {
            // Unload-before-load hot-swap enforcing 0 B midpoint VRAM leak!
            self.is_loaded.store(false, Ordering::Release);
            match eng.hot_swap_model(&path) {
                Ok(desc) => desc,
                Err(e) => {
                    *guard = None;
                    if let Ok(mut d) = self.descriptor.write() {
                        *d = None;
                    }
                    return Err(BackendError::InferenceFailed(sanitize_backend_internal_err(e)));
                }
            }
        } else {
            let unified = UnifiedComposableEngine::load_with_headroom(
                &path,
                self.prefer_sim,
                self.max_seq_len,
                self.vram_headroom_pct,
            )
            .map_err(|e| {
                if let Ok(mut d) = self.descriptor.write() {
                    *d = None;
                }
                BackendError::InferenceFailed(sanitize_backend_internal_err(e))
            })?;
            let desc = unified.descriptor().clone();
            *guard = Some(unified);
            desc
        };

        let new_id = guard
            .as_ref()
            .map(|e| e.model_id().to_owned())
            .unwrap_or_else(|| "daehan-native".to_owned());
        if let Ok(mut d) = self.descriptor.write() {
            *d = Some(new_desc.clone());
        }
        if let Ok(mut mid) = self.model_id.write() {
            *mid = new_id;
        }
        if let Ok(mut ldir) = self.last_model_dir.write() {
            *ldir = Some(path);
        }
        self.is_loaded.store(true, Ordering::Release);
        Ok(new_desc)
    }

    fn unload_model(&self) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        if let Some(mut eng) = guard.take() {
            let rem = eng
                .release_gpu_resources()
                .map_err(BackendError::InferenceFailed)?;
            if rem != 0 {
                return Err(BackendError::InferenceFailed(format!(
                    "unload_model leaked {rem} B GPU VRAM"
                )));
            }
        }
        self.is_loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn embed_hidden_state(&self, text: &str) -> Result<Vec<f32>, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let Some(eng) = guard.as_mut() else {
            return Err(BackendError::BackendUnavailable(
                "no resident native model loaded for embed_hidden_state".to_owned(),
            ));
        };
        eng.embed_hidden_state(text)
            .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e)))
    }

    fn health_check(&self) -> Result<(), BackendError> {
        if self.inner.is_poisoned() {
            return Err(BackendError::BackendUnavailable(
                "native engine mutex poisoned".to_owned(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_daehand_backend_mode_air_gap_rejects_external_network_modes() {
        assert_eq!(DaemonBackendMode::parse_str("native"), Ok(DaemonBackendMode::Native));
        assert_eq!(DaemonBackendMode::parse_str("daehan"), Ok(DaemonBackendMode::Native));
        assert!(DaemonBackendMode::parse_str("openai").is_err());
        assert!(DaemonBackendMode::parse_str("external").is_err());
        assert!(DaemonBackendMode::parse_str("ollama").is_err());
    }
}
