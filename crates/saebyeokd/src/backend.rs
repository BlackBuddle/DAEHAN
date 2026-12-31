// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Universal `InferenceBackendPort` adapters (`docs/ETHOS.md` Clause 11; `#![forbid(unsafe_code)]`):
//! - [`NativeSaebyeokBackend`]: wraps `HeterogeneousInferenceEngine` (`DHHOT002` v2 `Qwen3.6` fast
//!   path, zero regression) AND `ComposableV3Engine` (`DHHOT002` v3 `GQA Dense` & `Qwen4` `HC4` +
//!   `QSA` + `DHPLE001` `PleDirectStore` + `1L MTP` + `HybridSamMtpGate`).
//! - [`ExternalOpenAiBackend`]: zero-bloat pure-Rust `std::net::TcpStream` HTTP/1.1 client for
//!   `Ollama` (`http://127.0.0.1:11434`), `llama-server`, `saebyeokctl serve-openai`, or any
//!   OpenAI-compatible `/v1/chat/completions` & `/v1/models` endpoint.
//!   Reads optional API key ONLY from an environment variable (default `SAEBYEOK_OPENAI_API_KEY`;
//!   never hardcoded, persisted, or logged).

use core::fmt;
use std::collections::BTreeMap;
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use saebyeok_contract::{ChatTemplateKind, KvQuantMode, ModelArchSpec, TurnTimingsReport};
use saebyeok_core::{
    format_multiturn_chatml_messages, json_escape_str, parse_json, parse_structured_tool_calls,
    parse_structured_tool_calls_with_policy, split_thinking_and_content, BackendCapabilities,
    BackendChatMessage, BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, BackendKind, BackendToolCall, BackendToolDef, ExtendedSamplingParams,
    InferenceBackendPort, JsonValue, ModelDescriptor, RgbImage, StreamTokenChunk, ToolChoicePolicy,
    MIN_VRAM_HEADROOM_PCT,
};
use saebyeok_slab::with_scoped_ple_budget_cap_mib;

use crate::composable_engine::{ComposableV3Telemetry, UnifiedComposableEngine};
use crate::inference::{
    read_host_meminfo_mib, BackgroundReclaimReport, HeterogeneousInferenceEngine, PromptTurnOptions,
};
use crate::lm_head_lora::LmHeadLoraAdapter;

/// Default environment variable consulted by [`ExternalOpenAiBackend`] for an optional Bearer key.
pub const DEFAULT_OPENAI_API_KEY_ENV: &str = "SAEBYEOK_OPENAI_API_KEY";

/// Legacy environment variable fallback consulted when [`DEFAULT_OPENAI_API_KEY_ENV`] is unset.
pub const LEGACY_OPENAI_API_KEY_ENV: &str = "DAEHAN_OPENAI_API_KEY";

/// Primary environment variable for optional `lm_head` LoRA adapter auto-attach on native load.
pub const DEFAULT_LM_HEAD_LORA_ENV: &str = "SAEBYEOK_LM_HEAD_LORA";

/// Legacy environment variable fallback for optional `lm_head` LoRA adapter auto-attach.
pub const LEGACY_LM_HEAD_LORA_ENV: &str = "DAEHAN_LM_HEAD_LORA";

fn resolve_env_lm_head_lora_path() -> Option<PathBuf> {
    env::var(DEFAULT_LM_HEAD_LORA_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            env::var(LEGACY_LM_HEAD_LORA_ENV)
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
        .map(|v| PathBuf::from(v.trim()))
}

fn sanitize_backend_internal_err(raw: String) -> String {
    let low = raw.to_ascii_lowercase();
    let has_path = low.contains(".saebyeok-slab")
        || low.contains(".saebyeok-hot")
        || low.contains(".daehan-slab")
        || low.contains(".daehan-hot")
        || raw.contains("\\\\")
        || raw.as_bytes().windows(3).any(|w| {
            w[0].is_ascii_alphabetic() && w[1] == b':' && matches!(w[2], b'\\' | b'/')
        })
        || [
            "/home/", "/root/", "/var/", "/tmp/", "/etc/", "/mnt/", "/opt/", "/usr/", "/users/",
            "/data/",
        ]
        .iter()
        .any(|p| low.contains(p));
    if has_path {
        eprintln!("[saebyeokd backend masked error] {raw}");
        "internal backend error; check daemon logs for details".to_owned()
    } else {
        raw
    }
}

/// Strict HTTP DoS defense caps for [`ExternalOpenAiBackend`] (`docs/ETHOS.md` Clause 11).
const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADER_COUNT: usize = 128;
const MAX_HTTP_TOTAL_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Selectable backend mode for `saebyeokd` and `saebyeokctl serve-openai`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DaemonBackendMode {
    #[default]
    Native,
    ExternalOpenAi,
}

impl DaemonBackendMode {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "saebyeok" | "daehan" => Ok(Self::Native),
            "openai" | "external" | "ollama" => Ok(Self::ExternalOpenAi),
            other => Err(format!(
                "invalid --backend '{other}' (expected 'native' or 'openai')"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::ExternalOpenAi => "openai",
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

/// Native SAEBYEOK adapter implementing [`InferenceBackendPort`] through the single converged
/// [`UnifiedComposableEngine`] (`DHHOT002` v2 `Qwen3.6`, `DHHOT002` v3 `Qwen4` MoE with GPU fused
/// `LmHead` LoRA + `HC4` `M=2..4`, and `DHHOT002` v3 `GQA Dense`).
///
/// Metadata (`list_models`, `capabilities`, `health_check`) is served lock-free / `RwLock`-only so
/// concurrent `/v1/models` and `/v1/health` requests NEVER block behind an active generation.
pub struct NativeSaebyeokBackend {
    model_id: RwLock<String>,
    descriptor: RwLock<Option<ModelDescriptor>>,
    last_model_dir: RwLock<Option<PathBuf>>,
    configured_lora_path: RwLock<Option<PathBuf>>,
    is_loaded: AtomicBool,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    ple_cache_mib: Option<f64>,
    kv_quant_mode: RwLock<KvQuantMode>,
    last_turn_timings: RwLock<TurnTimingsReport>,
    last_kv_free_pct: RwLock<f32>,
    boot_instant: Instant,
    active_turns: AtomicUsize,
    turn_epoch: AtomicU64,
    last_activity_mono_ms: AtomicU64,
    idle_reclaim_events: AtomicU64,
    inner: Mutex<Option<UnifiedComposableEngine>>,
}

struct ActiveTurnActivityGuard<'a> {
    backend: &'a NativeSaebyeokBackend,
}

impl Drop for ActiveTurnActivityGuard<'_> {
    fn drop(&mut self) {
        self.backend.record_activity_now();
        self.backend.turn_epoch.fetch_add(1, Ordering::AcqRel);
        self.backend.active_turns.fetch_sub(1, Ordering::AcqRel);
    }
}

impl NativeSaebyeokBackend {
    /// Wrap an already-loaded [`HeterogeneousInferenceEngine`] inside [`UnifiedComposableEngine`].
    #[must_use]
    pub fn from_qwen36_engine(
        model_id: impl Into<String>,
        engine: HeterogeneousInferenceEngine,
        max_context_tokens: u32,
    ) -> Self {
        let id = model_id.into();
        let headroom = engine.vram_headroom_pct();
        let ple_cap = engine.ple_cache_mib_cap();
        let mut unified = UnifiedComposableEngine::from_heterogeneous(
            id.clone(),
            PathBuf::new(),
            engine,
            max_context_tokens as usize,
        );
        let env_lora = resolve_env_lm_head_lora_path();
        if !unified.has_lm_head_lora() {
            if let Some(ref lp) = env_lora {
                let _ = unified.load_lm_head_lora(lp);
            }
        }
        let desc = unified.descriptor().clone();
        Self {
            model_id: RwLock::new(id),
            descriptor: RwLock::new(Some(desc)),
            last_model_dir: RwLock::new(None),
            configured_lora_path: RwLock::new(env_lora),
            is_loaded: AtomicBool::new(true),
            prefer_sim: false,
            max_seq_len: max_context_tokens as usize,
            vram_headroom_pct: headroom,
            ple_cache_mib: ple_cap,
            kv_quant_mode: RwLock::new(KvQuantMode::RhtInt8),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
            boot_instant: Instant::now(),
            active_turns: AtomicUsize::new(0),
            turn_epoch: AtomicU64::new(1),
            last_activity_mono_ms: AtomicU64::new(0),
            idle_reclaim_events: AtomicU64::new(0),
            inner: Mutex::new(Some(unified)),
        }
    }

    /// Auto-detect `DHHOT002` ABI version (`2` vs `3`) in `model_dir` and load
    /// [`UnifiedComposableEngine`] cleanly with default `>= 12%` free-VRAM headroom.
    pub fn load(model_dir: &Path, prefer_sim: bool, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_headroom(model_dir, prefer_sim, max_seq_len, MIN_VRAM_HEADROOM_PCT)
    }

    /// Load with explicit `--vram-headroom-pct` floor (`>= 12.0`).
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
        Self::load_with_runtime_options(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            kv_quant_mode,
            None,
        )
    }

    /// Load with explicit VRAM headroom floor, [`KvQuantMode`], and optional `--ple-cache-mib` cap.
    /// Automatically attaches `SAEBYEOK_LM_HEAD_LORA` (falling back to `DAEHAN_LM_HEAD_LORA`) if set.
    pub fn load_with_runtime_options(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        kv_quant_mode: KvQuantMode,
        ple_cache_mib: Option<f64>,
    ) -> Result<Self, String> {
        if let Some(cap) = ple_cache_mib {
            if !cap.is_finite() || cap < 0.0 {
                return Err(format!("invalid ple_cache_mib '{cap}': must be finite and >= 0"));
            }
        }
        let _ple_cap_guard = ple_cache_mib.map(|c| with_scoped_ple_budget_cap_mib(Some(c)));
        let mut unified = UnifiedComposableEngine::load_with_headroom_kv_quant_and_ple_cap(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            kv_quant_mode,
            ple_cache_mib,
        )?;
        let env_lora = resolve_env_lm_head_lora_path();
        if let Some(ref lora_path) = env_lora {
            unified.load_lm_head_lora(lora_path)?;
        }
        let active_kv = unified.kv_quant_mode();
        let dir_id = unified.model_id().to_owned();
        let descriptor = unified.descriptor().clone();
        Ok(Self {
            model_id: RwLock::new(dir_id),
            descriptor: RwLock::new(Some(descriptor)),
            last_model_dir: RwLock::new(Some(model_dir.to_path_buf())),
            configured_lora_path: RwLock::new(env_lora),
            is_loaded: AtomicBool::new(true),
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            ple_cache_mib,
            kv_quant_mode: RwLock::new(active_kv),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
            boot_instant: Instant::now(),
            active_turns: AtomicUsize::new(0),
            turn_epoch: AtomicU64::new(1),
            last_activity_mono_ms: AtomicU64::new(0),
            idle_reclaim_events: AtomicU64::new(0),
            inner: Mutex::new(Some(unified)),
        })
    }

    #[inline]
    fn record_activity_now(&self) {
        let ms = self
            .boot_instant
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        self.last_activity_mono_ms.store(ms, Ordering::Release);
    }

    #[must_use]
    pub const fn ple_cache_mib(&self) -> Option<f64> {
        self.ple_cache_mib
    }

    #[must_use]
    pub fn ple_cache_allocated_bytes(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(UnifiedComposableEngine::ple_cache_allocated_bytes))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn active_turns(&self) -> usize {
        self.active_turns.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn turn_epoch(&self) -> u64 {
        self.turn_epoch.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn elapsed_since_last_activity(&self) -> Duration {
        let now_ms = self
            .boot_instant
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        let last_ms = self.last_activity_mono_ms.load(Ordering::Acquire);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }

    #[must_use]
    pub fn idle_reclaim_events(&self) -> u64 {
        self.idle_reclaim_events.load(Ordering::Acquire)
    }

    pub fn record_idle_reclaim_event(&self) -> u64 {
        self.idle_reclaim_events.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Explicitly reclaim dynamic VRAM VQ chunks, cold `DHSLAB02` mmap page cache (`MADV_DONTNEED`),
    /// prefix cache, and `DHPLE001` RAM cache (`POST /v1/reclaim`).
    pub fn reclaim_memory(&self) -> Result<BackgroundReclaimReport, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        match guard.as_mut() {
            Some(eng) => eng
                .reclaim_memory_now()
                .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e))),
            None => Ok(BackgroundReclaimReport {
                triggered: false,
                reason: "unloaded",
                mem_available_mib: read_host_meminfo_mib().1,
                ..BackgroundReclaimReport::default()
            }),
        }
    }

    /// Lightweight idle page-cache drop: reclaims ONLY cold `DHSLAB02` file-backed mmap pages via
    /// `MADV_DONTNEED` without evicting warm GPU VQ/MTP chunks, prefix snapshots, or `DHPLE001` RAM slots.
    pub fn reclaim_cold_slab_pages(&self) -> Result<BackgroundReclaimReport, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        match guard.as_mut() {
            Some(eng) => eng
                .reclaim_cold_slab_pages()
                .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e))),
            None => Ok(BackgroundReclaimReport {
                triggered: false,
                reason: "unloaded",
                mem_available_mib: read_host_meminfo_mib().1,
                ..BackgroundReclaimReport::default()
            }),
        }
    }

    /// Load and attach a PEFT `lm_head` LoRA adapter (file or PEFT directory) onto the active engine.
    pub fn load_lm_head_lora(&self, path: &Path) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let eng = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native model is currently unloaded".to_owned())
        })?;
        eng.load_lm_head_lora(path)
            .map_err(BackendError::InvalidRequest)?;
        if let Ok(mut lp) = self.configured_lora_path.write() {
            *lp = Some(path.to_path_buf());
        }
        Ok(())
    }

    /// Attach or detach an in-memory `LmHeadLoraAdapter` on the active engine.
    pub fn set_lm_head_lora(
        &self,
        adapter: Option<LmHeadLoraAdapter>,
    ) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let eng = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native model is currently unloaded".to_owned())
        })?;
        if adapter.is_none() {
            if let Ok(mut lp) = self.configured_lora_path.write() {
                *lp = None;
            }
        }
        eng.set_lm_head_lora(adapter)
            .map_err(BackendError::InvalidRequest)
    }

    #[must_use]
    pub fn has_lm_head_lora(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(UnifiedComposableEngine::has_lm_head_lora))
            .unwrap_or(false)
    }

    #[must_use]
    pub fn kv_quant_mode(&self) -> KvQuantMode {
        self.kv_quant_mode
            .read()
            .map(|g| *g)
            .unwrap_or(KvQuantMode::RhtInt8)
    }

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
            .unwrap_or_else(|_| "saebyeok-native".to_owned())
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

    /// Enable or disable speculative decoding on the underlying native engine.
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

    /// Snapshot composable v3 telemetry (`None` when running the `HeterogeneousGpu` fast path or unloaded).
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

    fn accepts_model_id(&self, req_id: &str) -> bool {
        let cur_id = self.model_id();
        req_id == cur_id
            || req_id == "daehan-saebyeok"
            || req_id == "saebyeok/daehan-saebyeok"
            || req_id == "default"
            || req_id == "saebyeok"
            || req_id == "daehan"
            || req_id == "saebyeok-resident"
            || req_id == "daehan-resident"
            || self
                .descriptor
                .read()
                .ok()
                .and_then(|g| {
                    g.as_ref().and_then(|d| {
                        d.arch_spec
                            .as_ref()
                            .map(|s| s.arch_name.eq_ignore_ascii_case(req_id))
                    })
                })
                .unwrap_or(false)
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

        self.active_turns.fetch_add(1, Ordering::AcqRel);
        self.record_activity_now();
        let _turn_guard = ActiveTurnActivityGuard { backend: self };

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
            let _ple_cap_guard = self
                .ple_cache_mib
                .map(|c| with_scoped_ple_budget_cap_mib(Some(c)));
            let mut unified = UnifiedComposableEngine::load_with_headroom_kv_quant_and_ple_cap(
                &reload_dir,
                self.prefer_sim,
                self.max_seq_len,
                self.vram_headroom_pct,
                desired_kv,
                self.ple_cache_mib,
            )
            .map_err(|e| BackendError::BackendUnavailable(sanitize_backend_internal_err(e)))?;
            let lora_opt = self
                .configured_lora_path
                .read()
                .ok()
                .and_then(|g| g.clone())
                .or_else(resolve_env_lm_head_lora_path);
            if let Some(ref lp) = lora_opt {
                unified
                    .load_lm_head_lora(lp)
                    .map_err(|e| BackendError::BackendUnavailable(sanitize_backend_internal_err(e)))?;
            }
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

        let engine = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native engine failed to initialize".to_owned())
        })?;
        engine.set_pending_extended_sampling(extended_sampling);
        let opts = PromptTurnOptions {
            top_p: req.top_p,
            stop_sequences: &req.stop_sequences,
            seed: req.seed,
            enable_thinking: req.enable_thinking,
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
        } else if rep.finish_by_stop || rep.generated_tokens < (req.max_tokens as usize) {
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
        })
    }
}

impl InferenceBackendPort for NativeSaebyeokBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeSaebyeok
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
            return Err(BackendError::InvalidRequest("model_dir cannot be empty".to_owned()));
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let path = PathBuf::from(trimmed);
        let desired_kv = self.kv_quant_mode();
        let _ple_cap_guard = self
            .ple_cache_mib
            .map(|c| with_scoped_ple_budget_cap_mib(Some(c)));
        let lora_opt = self
            .configured_lora_path
            .read()
            .ok()
            .and_then(|g| g.clone())
            .or_else(resolve_env_lm_head_lora_path);

        let swap_res: Result<(ModelDescriptor, String), String> = if let Some(ref mut eng) = *guard {
            match eng.hot_swap_model(&path) {
                Ok(_) => {
                    if let Some(ref lp) = lora_opt {
                        let _ = eng.load_lm_head_lora(lp);
                    }
                    let _ = eng.set_kv_quant_mode(desired_kv);
                    let desc = eng.descriptor().clone();
                    let id = eng.model_id().to_owned();
                    Ok((desc, id))
                }
                Err(e) => Err(e),
            }
        } else {
            UnifiedComposableEngine::load_with_headroom_kv_quant_and_ple_cap(
                &path,
                self.prefer_sim,
                self.max_seq_len,
                self.vram_headroom_pct,
                desired_kv,
                self.ple_cache_mib,
            )
            .and_then(|mut eng| {
                if let Some(ref lp) = lora_opt {
                    eng.load_lm_head_lora(lp)?;
                }
                let desc = eng.descriptor().clone();
                let id = eng.model_id().to_owned();
                *guard = Some(eng);
                Ok((desc, id))
            })
        };

        let (new_desc, new_id) = swap_res.map_err(|e| {
            self.is_loaded.store(false, Ordering::Release);
            *guard = None;
            if let Ok(mut d) = self.descriptor.write() {
                *d = None;
            }
            BackendError::InferenceFailed(sanitize_backend_internal_err(e))
        })?;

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
        self.record_activity_now();
        self.turn_epoch.fetch_add(1, Ordering::AcqRel);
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
                .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e)))?;
            if rem != 0 {
                return Err(BackendError::InferenceFailed(format!(
                    "unload_model VRAM leak detected: {rem} B remaining"
                )));
            }
        }
        self.is_loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn health_check(&self) -> Result<(), BackendError> {
        // Non-blocking health check: never blocks on the active generation mutex!
        if self.inner.is_poisoned() {
            return Err(BackendError::BackendUnavailable(
                "native engine mutex poisoned".to_owned(),
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Pure-Rust std::net HTTP/1.1 ExternalOpenAiBackend (Rule 3 Secret-Safe)
// ============================================================================

/// Configuration for [`ExternalOpenAiBackend`].
///
/// Rule 3 (Secrets): `api_key_env` holds ONLY the environment variable *name* (default
/// `SAEBYEOK_OPENAI_API_KEY`); secret values are never stored, serialized, or logged.
#[derive(Debug, Clone)]
pub struct ExternalOpenAiConfig {
    pub endpoint: String,
    pub default_model: String,
    pub api_key_env: String,
    pub timeout: Duration,
}

impl ExternalOpenAiConfig {
    #[must_use]
    pub fn new(endpoint: impl Into<String>, default_model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            default_model: default_model.into(),
            api_key_env: DEFAULT_OPENAI_API_KEY_ENV.to_owned(),
            timeout: Duration::from_secs(120),
        }
    }
}

#[derive(Debug, Clone)]
struct ParsedHttpEndpoint {
    host: String,
    port: u16,
    base_path: String,
}

fn is_loopback_endpoint_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Some(ipv6_inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return ipv6_inner
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

impl ParsedHttpEndpoint {
    fn parse(raw_url: &str) -> Result<Self, BackendError> {
        let trimmed = raw_url.trim().trim_end_matches('/');
        let rest = if let Some(r) = trimmed.strip_prefix("http://") {
            r
        } else if trimmed.starts_with("https://") {
            return Err(BackendError::InvalidRequest(
                "ExternalOpenAiBackend pure-Rust stdlib TCP supports http:// endpoints (use a local TLS proxy for https://)".to_owned(),
            ));
        } else {
            trimmed
        };

        let (host_port, raw_path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if host_port.is_empty() {
            return Err(BackendError::InvalidRequest(
                "empty host in OpenAI endpoint URL".to_owned(),
            ));
        }
        if host_port
            .bytes()
            .any(|b| b.is_ascii_control() || matches!(b, b'@' | b'?' | b'#' | b'\\' | b' '))
        {
            return Err(BackendError::InvalidRequest(format!(
                "invalid authority characters in OpenAI endpoint URL '{raw_url}'"
            )));
        }

        let (host, port) = if host_port.starts_with('[') {
            // IPv6 literal `[::1]:8080`
            let bracket_end = host_port.find(']').ok_or_else(|| {
                BackendError::InvalidRequest(format!("unclosed IPv6 bracket in '{raw_url}'"))
            })?;
            let h = host_port[..=bracket_end].to_owned();
            let after = &host_port[bracket_end + 1..];
            let p = if after.is_empty() {
                80
            } else if let Some(p_str) = after.strip_prefix(':') {
                p_str.parse::<u16>().map_err(|_| {
                    BackendError::InvalidRequest(format!("invalid port in '{raw_url}'"))
                })?
            } else {
                return Err(BackendError::InvalidRequest(format!(
                    "unexpected trailing authority characters in '{raw_url}'"
                )));
            };
            (h, p)
        } else if let Some(colon) = host_port.rfind(':') {
            let h = host_port[..colon].to_owned();
            let p = host_port[colon + 1..].parse::<u16>().map_err(|_| {
                BackendError::InvalidRequest(format!("invalid port in '{raw_url}'"))
            })?;
            (h, p)
        } else {
            (host_port.to_owned(), 80)
        };

        // SPEC-07 §3.1 & SPEC-03 §6.1: Permanently block non-loopback / cloud / LAN upstream hosts.
        if !is_loopback_endpoint_host(&host) {
            return Err(BackendError::InvalidRequest(format!(
                "non-loopback upstream endpoint permanently forbidden: '{raw_url}' (only 127.0.0.1, [::1], and localhost are permitted)"
            )));
        }

        // Anti-self-loop guard: block targeting the local saebyeokctl gateway's own listening port.
        if let Some(self_bind) = env::var("SAEBYEOK_GATEWAY_BIND_ADDR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                env::var("DAEHAN_GATEWAY_BIND_ADDR")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
            })
        {
            if let Some(self_port) = self_bind
                .trim()
                .rsplit(':')
                .next()
                .and_then(|p| p.parse::<u16>().ok())
            {
                if self_port == port {
                    return Err(BackendError::InvalidRequest(format!(
                        "self-loop upstream endpoint forbidden: '{raw_url}' targets local gateway port {port}"
                    )));
                }
            }
        }

        // Normalize trailing `/v1` so joining `/v1/chat/completions` never duplicates `/v1/v1`.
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

    fn host_header(&self) -> String {
        if self.port == 80 {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }
}

#[derive(Debug)]
struct HttpResponse {
    status_code: u16,
    body: String,
    retry_after_ms: Option<u64>,
}

/// Pure-Rust HTTP/1.1 `InferenceBackendPort` adapter for `Ollama`, `llama-server`,
/// `saebyeokctl serve-openai`, or any OpenAI-compatible server (`0` `unsafe`, `0` external crates).
pub struct ExternalOpenAiBackend {
    endpoint: ParsedHttpEndpoint,
    config: ExternalOpenAiConfig,
}

impl fmt::Debug for ExternalOpenAiBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalOpenAiBackend")
            .field("host", &self.endpoint.host)
            .field("port", &self.endpoint.port)
            .field("default_model", &self.config.default_model)
            .field("api_key_env", &self.config.api_key_env)
            .finish()
    }
}

impl ExternalOpenAiBackend {
    pub fn new(config: ExternalOpenAiConfig) -> Result<Self, BackendError> {
        let endpoint = ParsedHttpEndpoint::parse(&config.endpoint)?;
        Ok(Self { endpoint, config })
    }

    #[must_use]
    pub fn default_model(&self) -> &str {
        &self.config.default_model
    }

    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.config.endpoint
    }

    /// Rule 3: Read optional API key ONLY from the configured environment variable (with legacy
    /// `DAEHAN_OPENAI_API_KEY` fallback when using the default env name); never log it.
    fn optional_api_key(&self) -> Option<String> {
        let env_name = self.config.api_key_env.trim();
        if env_name.is_empty() {
            return None;
        }
        let primary = env::var(env_name)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty());
        if primary.is_some() {
            return primary;
        }
        if env_name == DEFAULT_OPENAI_API_KEY_ENV {
            return env::var(LEGACY_OPENAI_API_KEY_ENV)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty());
        }
        None
    }

    fn http_request(
        &self,
        method: &str,
        api_path: &str,
        json_body: Option<&str>,
        timeout: Duration,
    ) -> Result<HttpResponse, BackendError> {
        let addr_str = format!("{}:{}", self.endpoint.host, self.endpoint.port);
        let sock_addr = addr_str
            .to_socket_addrs()
            .map_err(|e| {
                BackendError::BackendUnavailable(format!("DNS/address resolve '{addr_str}': {e}"))
            })?
            .find(|addr| addr.ip().is_loopback())
            .ok_or_else(|| {
                BackendError::InvalidRequest(format!(
                    "non-loopback resolved socket address forbidden for '{addr_str}'"
                ))
            })?;

        let mut stream = TcpStream::connect_timeout(&sock_addr, timeout).map_err(|e| {
            if e.kind() == std::io::ErrorKind::TimedOut {
                BackendError::Timeout {
                    elapsed_ms: timeout.as_millis() as u64,
                }
            } else {
                BackendError::BackendUnavailable(format!("TCP connect '{addr_str}' failed: {e}"))
            }
        })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let path = self.endpoint.path_for(api_path);
        let body_bytes = json_body.map(str::as_bytes).unwrap_or(&[]);

        let mut req_head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: saebyeokd/{}\r\nAccept: application/json\r\nConnection: close\r\n",
            self.endpoint.host_header(),
            saebyeok_core::WORKSPACE_VERSION,
        );
        if json_body.is_some() {
            req_head.push_str("Content-Type: application/json\r\n");
            req_head.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
        }
        if let Some(key) = self.optional_api_key() {
            // Security invariant: never format or log this header; write directly to socket.
            req_head.push_str("Authorization: Bearer ");
            req_head.push_str(&key);
            req_head.push_str("\r\n");
        }
        req_head.push_str("\r\n");

        stream.write_all(req_head.as_bytes()).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP write header failed: {e}"))
        })?;
        if !body_bytes.is_empty() {
            stream.write_all(body_bytes).map_err(|e| {
                BackendError::BackendUnavailable(format!("HTTP write body failed: {e}"))
            })?;
        }
        let _ = stream.flush();

        let mut reader = BufReader::new(stream);
        parse_http_response(&mut reader, timeout)
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    timeout: Option<Duration>,
    context: &str,
) -> Result<(usize, String), BackendError> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(|e| {
            if let Some(t) = timeout {
                if e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::WouldBlock
                {
                    return BackendError::Timeout {
                        elapsed_ms: t.as_millis() as u64,
                    };
                }
            }
            BackendError::BackendUnavailable(format!("{context}: {e}"))
        })?;
    if n > max_bytes {
        return Err(BackendError::InferenceFailed(format!(
            "{context}: line exceeds {max_bytes} B limit"
        )));
    }
    let line = String::from_utf8(buf).map_err(|_| {
        BackendError::InferenceFailed(format!("{context}: line is not valid UTF-8"))
    })?;
    Ok((n, line))
}

fn parse_http_response<R: BufRead>(
    reader: &mut R,
    timeout: Duration,
) -> Result<HttpResponse, BackendError> {
    let (status_n, status_line) = read_bounded_line(
        reader,
        MAX_HTTP_HEADER_LINE_BYTES,
        Some(timeout),
        "HTTP read status failed",
    )?;
    if status_n == 0 {
        return Err(BackendError::InferenceFailed(
            "malformed HTTP status line: empty response".to_owned(),
        ));
    }

    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| {
            BackendError::InferenceFailed(format!(
                "malformed HTTP status line: '{}'",
                status_line.trim()
            ))
        })?;

    let mut content_length: Option<usize> = None;
    let mut saw_transfer_encoding = false;
    let mut is_chunked = false;
    let mut retry_after_ms: Option<u64> = None;
    let mut header_count: usize = 0;
    let mut total_header_bytes: usize = status_n;
    if total_header_bytes > MAX_HTTP_TOTAL_HEADER_BYTES {
        return Err(BackendError::InferenceFailed(format!(
            "HTTP response headers exceed {MAX_HTTP_TOTAL_HEADER_BYTES} B limit"
        )));
    }

    loop {
        let (n, line) = read_bounded_line(
            reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            Some(timeout),
            "HTTP read header line failed",
        )?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_count = header_count.saturating_add(1);
        if header_count > MAX_HTTP_HEADER_COUNT {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP response header count exceeds {MAX_HTTP_HEADER_COUNT} limit"
            )));
        }
        total_header_bytes = total_header_bytes.saturating_add(n);
        if total_header_bytes > MAX_HTTP_TOTAL_HEADER_BYTES {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP response total headers exceed {MAX_HTTP_TOTAL_HEADER_BYTES} B limit"
            )));
        }
        if let Some((k, v)) = line.split_once(':') {
            let k_low = k.trim().to_ascii_lowercase();
            let v_trim = v.trim();
            match k_low.as_str() {
                "content-length" => {
                    if saw_transfer_encoding {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked: simultaneous Transfer-Encoding and Content-Length headers".to_owned(),
                        ));
                    }
                    if content_length.is_some() {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked: duplicate Content-Length headers".to_owned(),
                        ));
                    }
                    let parsed_len = v_trim.parse::<usize>().map_err(|_| {
                        BackendError::InferenceFailed(format!(
                            "invalid HTTP Content-Length header '{v_trim}'"
                        ))
                    })?;
                    if parsed_len > MAX_HTTP_BODY_BYTES {
                        return Err(BackendError::InferenceFailed(format!(
                            "HTTP Content-Length {parsed_len} B exceeds {MAX_HTTP_BODY_BYTES} B limit"
                        )));
                    }
                    content_length = Some(parsed_len);
                }
                "transfer-encoding" => {
                    if content_length.is_some() {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked: simultaneous Content-Length and Transfer-Encoding headers".to_owned(),
                        ));
                    }
                    saw_transfer_encoding = true;
                    if v_trim
                        .split(',')
                        .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
                    {
                        is_chunked = true;
                    }
                }
                "retry-after" => {
                    if let Ok(secs) = v_trim.parse::<u64>() {
                        retry_after_ms = Some(secs.saturating_mul(1000));
                    }
                }
                _ => {}
            }
        }
    }

    if saw_transfer_encoding && content_length.is_some() {
        return Err(BackendError::InferenceFailed(
            "HTTP response smuggling blocked: simultaneous Content-Length and Transfer-Encoding headers".to_owned(),
        ));
    }
    if saw_transfer_encoding && !is_chunked {
        return Err(BackendError::InferenceFailed(
            "unsupported HTTP Transfer-Encoding (only chunked is permitted)".to_owned(),
        ));
    }

    let raw_body = if is_chunked {
        read_chunked_body(reader, timeout)?
    } else if let Some(len) = content_length {
        if len > MAX_HTTP_BODY_BYTES {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP Content-Length {len} B exceeds {MAX_HTTP_BODY_BYTES} B limit"
            )));
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP read body ({len} B) failed: {e}"))
        })?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .by_ref()
            .take((MAX_HTTP_BODY_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| {
                BackendError::BackendUnavailable(format!("HTTP read body to EOF failed: {e}"))
            })?;
        if buf.len() > MAX_HTTP_BODY_BYTES {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP response body exceeds {MAX_HTTP_BODY_BYTES} B limit"
            )));
        }
        buf
    };

    let body = String::from_utf8(raw_body)
        .map_err(|_| BackendError::InferenceFailed("HTTP response body is not valid UTF-8".to_owned()))?;

    Ok(HttpResponse {
        status_code,
        body,
        retry_after_ms,
    })
}

fn read_chunked_body<R: BufRead>(
    reader: &mut R,
    timeout: Duration,
) -> Result<Vec<u8>, BackendError> {
    let mut out = Vec::new();
    loop {
        let (n, size_line) = read_bounded_line(
            reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            Some(timeout),
            "HTTP chunked size read failed",
        )?;
        if n == 0 {
            break;
        }
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16).map_err(|_| {
            BackendError::InferenceFailed(format!("invalid HTTP chunk size '{hex_part}'"))
        })?;
        if chunk_len == 0 {
            // Drain optional trailer lines bounded by header caps.
            let mut trailer_count: usize = 0;
            let mut trailer_bytes: usize = 0;
            loop {
                let (tn, trailer) = read_bounded_line(
                    reader,
                    MAX_HTTP_HEADER_LINE_BYTES,
                    Some(timeout),
                    "HTTP chunked trailer read failed",
                )?;
                if tn == 0 || trailer == "\r\n" || trailer == "\n" {
                    break;
                }
                trailer_count = trailer_count.saturating_add(1);
                trailer_bytes = trailer_bytes.saturating_add(tn);
                if trailer_count > MAX_HTTP_HEADER_COUNT
                    || trailer_bytes > MAX_HTTP_TOTAL_HEADER_BYTES
                {
                    return Err(BackendError::InferenceFailed(
                        "HTTP chunked trailers exceed header limits".to_owned(),
                    ));
                }
            }
            break;
        }
        if !out
            .len()
            .checked_add(chunk_len)
            .is_some_and(|total| total <= MAX_HTTP_BODY_BYTES)
        {
            return Err(BackendError::InferenceFailed(format!(
                "HTTP chunked body exceeds {MAX_HTTP_BODY_BYTES} B limit"
            )));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0u8);
        reader.read_exact(&mut out[start..]).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP chunked payload read failed: {e}"))
        })?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP chunked CRLF read failed: {e}"))
        })?;
        if crlf != *b"\r\n" {
            return Err(BackendError::InferenceFailed(
                "malformed HTTP chunked body: missing trailing CRLF".to_owned(),
            ));
        }
    }
    Ok(out)
}

fn map_http_error(resp: &HttpResponse, requested_model: &str) -> BackendError {
    let preview: String = resp.body.chars().take(240).collect();
    match resp.status_code {
        404 => BackendError::ModelNotFound(requested_model.to_owned()),
        429 => BackendError::RateLimited {
            retry_after_ms: resp.retry_after_ms.unwrap_or(1000),
        },
        400 | 422 => BackendError::InvalidRequest(format!("HTTP {}: {preview}", resp.status_code)),
        401 | 403 => BackendError::BackendUnavailable(format!(
            "HTTP {} authentication/authorization rejected",
            resp.status_code
        )),
        500..=599 => BackendError::BackendUnavailable(format!(
            "HTTP {}: {preview}",
            resp.status_code
        )),
        other => BackendError::InferenceFailed(format!("HTTP {other}: {preview}")),
    }
}

impl InferenceBackendPort for ExternalOpenAiBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::ExternalOpenAi
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        let resp = self.http_request("GET", "/v1/models", None, self.config.timeout)?;
        if !(200..300).contains(&resp.status_code) {
            return Err(map_http_error(&resp, &self.config.default_model));
        }
        let parsed = parse_json(&resp.body)
            .map_err(|e| BackendError::InferenceFailed(format!("invalid /v1/models JSON: {e}")))?;
        let mut models = Vec::new();
        if let Some(arr) = parsed.get("data").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                    models.push(ModelDescriptor {
                        id: id.to_owned(),
                        display_name: id.to_owned(),
                        backend: BackendKind::ExternalOpenAi,
                        arch_spec: None,
                        capabilities: self.capabilities(),
                        quantization_label: "external-openai".to_owned(),
                    });
                }
            }
        }
        if models.is_empty() && !self.config.default_model.is_empty() {
            models.push(ModelDescriptor {
                id: self.config.default_model.clone(),
                display_name: self.config.default_model.clone(),
                backend: BackendKind::ExternalOpenAi,
                arch_spec: None,
                capabilities: self.capabilities(),
                quantization_label: "external-openai".to_owned(),
            });
        }
        Ok(models)
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: false,
            supports_speculative: false,
            supports_ple: false,
            max_context_tokens: 131_072,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        req.validate()?;
        let t0 = Instant::now();
        let target_model = if req.model_id == "default" || req.model_id.trim().is_empty() {
            self.config.default_model.as_str()
        } else {
            req.model_id.as_str()
        };

        let mut msgs_json = Vec::with_capacity(req.messages.len());
        for m in &req.messages {
            let mut obj = format!(
                "{{\"role\":{},\"content\":{}",
                json_escape_str(m.role.as_str()),
                json_escape_str(&m.content),
            );
            if let Some(ref name) = m.name {
                obj.push_str(",\"name\":");
                obj.push_str(&json_escape_str(name));
            }
            if let Some(ref tc_id) = m.tool_call_id {
                obj.push_str(",\"tool_call_id\":");
                obj.push_str(&json_escape_str(tc_id));
            }
            obj.push('}');
            msgs_json.push(obj);
        }

        let mut payload = format!(
            "{{\"model\":{},\"messages\":[{}],\"max_tokens\":{},\"temperature\":{:.6},\"top_p\":{:.6},\"stream\":false",
            json_escape_str(target_model),
            msgs_json.join(","),
            req.max_tokens,
            req.temperature,
            req.top_p,
        );
        if !req.stop_sequences.is_empty() {
            let stops: Vec<String> = req
                .stop_sequences
                .iter()
                .map(|s| json_escape_str(s))
                .collect();
            payload.push_str(",\"stop\":[");
            payload.push_str(&stops.join(","));
            payload.push(']');
        }
        if !req.tools.is_empty() {
            let tools_json: Vec<String> = req
                .tools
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
            payload.push_str(",\"tools\":[");
            payload.push_str(&tools_json.join(","));
            payload.push(']');
        }
        if let Some(seed) = req.seed {
            payload.push_str(&format!(",\"seed\":{seed}"));
        }
        payload.push('}');

        let resp = self.http_request(
            "POST",
            "/v1/chat/completions",
            Some(&payload),
            self.config.timeout,
        )?;
        if !(200..300).contains(&resp.status_code) {
            return Err(map_http_error(&resp, target_model));
        }

        let parsed = parse_json(&resp.body).map_err(|e| {
            BackendError::InferenceFailed(format!("invalid /v1/chat/completions JSON: {e}"))
        })?;
        let choice0 = parsed
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|arr| arr.first())
            .ok_or_else(|| {
                BackendError::InferenceFailed("OpenAI response missing choices[0]".to_owned())
            })?;
        let msg0 = choice0.get("message");
        let content = msg0
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let mut tool_calls = Vec::new();
        if let Some(arr) = msg0.and_then(|m| m.get("tool_calls")).and_then(JsonValue::as_array) {
            for (idx, tc) in arr.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(JsonValue::as_str)
                    .map_or_else(|| format!("call_ext_{idx}"), str::to_owned);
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
            .unwrap_or(target_model)
            .to_owned();

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let tokens_per_sec = (f64::from(completion_tokens)) * 1000.0 / elapsed_ms;

        Ok(BackendInferResponse {
            model_id,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
            tokens_per_sec,
        })
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        req.validate()?;
        let t0 = Instant::now();
        let target_model = if req.model_id == "default" || req.model_id.trim().is_empty() {
            self.config.default_model.as_str()
        } else {
            req.model_id.as_str()
        };

        let mut msgs_json = Vec::with_capacity(req.messages.len());
        for m in &req.messages {
            let mut obj = format!(
                "{{\"role\":{},\"content\":{}",
                json_escape_str(m.role.as_str()),
                json_escape_str(&m.content),
            );
            if let Some(ref name) = m.name {
                obj.push_str(",\"name\":");
                obj.push_str(&json_escape_str(name));
            }
            if let Some(ref tc_id) = m.tool_call_id {
                obj.push_str(",\"tool_call_id\":");
                obj.push_str(&json_escape_str(tc_id));
            }
            obj.push('}');
            msgs_json.push(obj);
        }
        let mut payload = format!(
            "{{\"model\":{},\"messages\":[{}],\"max_tokens\":{},\"temperature\":{:.6},\"top_p\":{:.6},\"stream\":true",
            json_escape_str(target_model),
            msgs_json.join(","),
            req.max_tokens,
            req.temperature,
            req.top_p,
        );
        if !req.stop_sequences.is_empty() {
            let stops: Vec<String> = req.stop_sequences.iter().map(|s| json_escape_str(s)).collect();
            payload.push_str(",\"stop\":[");
            payload.push_str(&stops.join(","));
            payload.push(']');
        }
        if !req.tools.is_empty() {
            let tools_json: Vec<String> = req
                .tools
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
            payload.push_str(",\"tools\":[");
            payload.push_str(&tools_json.join(","));
            payload.push(']');
        }
        if let Some(seed) = req.seed {
            payload.push_str(&format!(",\"seed\":{seed}"));
        }
        payload.push('}');

        let addr_str = format!("{}:{}", self.endpoint.host, self.endpoint.port);
        let sock_addr = addr_str
            .to_socket_addrs()
            .map_err(|e| BackendError::BackendUnavailable(format!("DNS resolve '{addr_str}': {e}")))?
            .find(|addr| addr.ip().is_loopback())
            .ok_or_else(|| {
                BackendError::InvalidRequest(format!(
                    "non-loopback resolved socket address forbidden for '{addr_str}'"
                ))
            })?;
        let mut stream = TcpStream::connect_timeout(&sock_addr, self.config.timeout)
            .map_err(|e| BackendError::BackendUnavailable(format!("TCP connect '{addr_str}': {e}")))?;
        let _ = stream.set_read_timeout(Some(self.config.timeout));
        let _ = stream.set_write_timeout(Some(self.config.timeout));

        let path = self.endpoint.path_for("/v1/chat/completions");
        let body_bytes = payload.as_bytes();
        let mut req_head = format!(
            "POST {path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: saebyeokd/{}\r\nAccept: text/event-stream\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.endpoint.host_header(),
            saebyeok_core::WORKSPACE_VERSION,
            body_bytes.len(),
        );
        if let Some(key) = self.optional_api_key() {
            req_head.push_str("Authorization: Bearer ");
            req_head.push_str(&key);
            req_head.push_str("\r\n");
        }
        req_head.push_str("\r\n");
        stream.write_all(req_head.as_bytes()).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP stream write header failed: {e}"))
        })?;
        stream.write_all(body_bytes).map_err(|e| {
            BackendError::BackendUnavailable(format!("HTTP stream write body failed: {e}"))
        })?;
        let _ = stream.flush();

        let mut reader = BufReader::new(stream);
        let (status_n, status_line) = read_bounded_line(
            &mut reader,
            MAX_HTTP_HEADER_LINE_BYTES,
            Some(self.config.timeout),
            "HTTP stream status",
        )?;
        if status_n == 0 {
            return Err(BackendError::InferenceFailed("empty SSE HTTP response".to_owned()));
        }
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(500);

        let mut is_sse = false;
        let mut saw_content_length = false;
        let mut saw_transfer_encoding = false;
        let mut header_count = 0usize;
        loop {
            let (n, line) = read_bounded_line(
                &mut reader,
                MAX_HTTP_HEADER_LINE_BYTES,
                Some(self.config.timeout),
                "HTTP stream header",
            )?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            header_count += 1;
            if header_count > MAX_HTTP_HEADER_COUNT {
                return Err(BackendError::InferenceFailed("SSE headers exceeded cap".to_owned()));
            }
            if let Some((k, v)) = line.split_once(':') {
                let k_trim = k.trim();
                if k_trim.eq_ignore_ascii_case("content-type")
                    && v.to_ascii_lowercase().contains("text/event-stream")
                {
                    is_sse = true;
                } else if k_trim.eq_ignore_ascii_case("content-length") {
                    if saw_transfer_encoding || saw_content_length {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked in SSE headers".to_owned(),
                        ));
                    }
                    saw_content_length = true;
                } else if k_trim.eq_ignore_ascii_case("transfer-encoding") {
                    if saw_content_length {
                        return Err(BackendError::InferenceFailed(
                            "HTTP response smuggling blocked in SSE headers".to_owned(),
                        ));
                    }
                    saw_transfer_encoding = true;
                }
            }
        }
        if !(200..300).contains(&status_code) {
            return Err(BackendError::BackendUnavailable(format!(
                "HTTP {status_code} streaming request rejected"
            )));
        }
        if !is_sse {
            // Non-SSE server fallback: delegate cleanly to non-streaming `infer`.
            drop(reader);
            let mut resp = self.infer(req)?;
            let chunk = StreamTokenChunk {
                token_id: None,
                text_delta: resp.content.clone(),
                is_final: true,
                finish_reason: Some(resp.finish_reason.as_str().to_owned()),
                prompt_tokens: resp.prompt_tokens,
                completion_tokens: resp.completion_tokens,
            };
            if !on_chunk(&chunk) {
                resp.finish_reason = BackendFinishReason::Cancelled;
            }
            return Ok(resp);
        }

        let mut content = String::new();
        let mut completion_tokens = 0u32;
        let mut finish_reason = BackendFinishReason::Stop;
        let mut cancelled = false;
        let mut model_id = target_model.to_owned();
        let mut streamed_tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();

        loop {
            let (n, line) = read_bounded_line(
                &mut reader,
                64 * 1024,
                Some(self.config.timeout),
                "HTTP SSE line",
            )?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if let Some(data) = trimmed.strip_prefix("data:") {
                let payload_str = data.trim();
                if payload_str == "[DONE]" {
                    break;
                }
                if let Ok(val) = parse_json(payload_str) {
                    if let Some(m) = val.get("model").and_then(JsonValue::as_str) {
                        model_id = m.to_owned();
                    }
                    if let Some(c0) = val
                        .get("choices")
                        .and_then(JsonValue::as_array)
                        .and_then(|a| a.first())
                    {
                        if let Some(fr) = c0.get("finish_reason").and_then(JsonValue::as_str) {
                            finish_reason = match fr {
                                "length" => BackendFinishReason::Length,
                                "tool_calls" => BackendFinishReason::ToolCalls,
                                _ => BackendFinishReason::Stop,
                            };
                        }
                        if let Some(delta_obj) = c0.get("delta") {
                            if let Some(delta_txt) = delta_obj
                                .get("content")
                                .and_then(JsonValue::as_str)
                            {
                                if !delta_txt.is_empty() {
                                    content.push_str(delta_txt);
                                    completion_tokens = completion_tokens.saturating_add(1);
                                    let chunk = StreamTokenChunk {
                                        token_id: None,
                                        text_delta: delta_txt.to_owned(),
                                        is_final: false,
                                        finish_reason: None,
                                        prompt_tokens: 0,
                                        completion_tokens,
                                    };
                                    if !on_chunk(&chunk) {
                                        cancelled = true;
                                        finish_reason = BackendFinishReason::Cancelled;
                                        break;
                                    }
                                }
                            }
                            if let Some(tc_arr) = delta_obj
                                .get("tool_calls")
                                .and_then(JsonValue::as_array)
                            {
                                for (fallback_idx, item) in tc_arr.iter().enumerate() {
                                    let tc_idx = item
                                        .get("index")
                                        .and_then(JsonValue::as_i64)
                                        .and_then(|v| usize::try_from(v).ok())
                                        .unwrap_or(fallback_idx);
                                    let entry = streamed_tool_calls
                                        .entry(tc_idx)
                                        .or_insert_with(|| {
                                            (format!("call_{tc_idx}"), String::new(), String::new())
                                        });
                                    if let Some(id_s) = item.get("id").and_then(JsonValue::as_str) {
                                        if !id_s.is_empty() {
                                            entry.0 = id_s.to_owned();
                                        }
                                    }
                                    if let Some(fn_obj) = item.get("function") {
                                        if let Some(n_s) =
                                            fn_obj.get("name").and_then(JsonValue::as_str)
                                        {
                                            entry.1.push_str(n_s);
                                        }
                                        if let Some(a_s) =
                                            fn_obj.get("arguments").and_then(JsonValue::as_str)
                                        {
                                            entry.2.push_str(a_s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut tool_calls: Vec<BackendToolCall> = streamed_tool_calls
            .into_values()
            .filter(|(_, name, _)| !name.trim().is_empty())
            .map(|(id, name, args)| BackendToolCall {
                id,
                name,
                arguments_json: if args.trim().is_empty() {
                    "{}".to_owned()
                } else {
                    args
                },
            })
            .collect();
        if tool_calls.is_empty()
            && (!req.tools.is_empty()
                || content.contains("<tool_call>")
                || content.contains("<|tool_call|>"))
        {
            let (cleaned, parsed) = parse_structured_tool_calls(&content);
            if !parsed.is_empty() {
                content = cleaned;
                tool_calls = parsed;
            }
        }
        if !tool_calls.is_empty() && !cancelled {
            finish_reason = BackendFinishReason::ToolCalls;
        }
        if !cancelled {
            let final_chunk = StreamTokenChunk {
                token_id: None,
                text_delta: String::new(),
                is_final: true,
                finish_reason: Some(finish_reason.as_str().to_owned()),
                prompt_tokens: 0,
                completion_tokens,
            };
            let _ = on_chunk(&final_chunk);
        }
        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let tokens_per_sec = f64::from(completion_tokens) * 1000.0 / elapsed_ms;
        Ok(BackendInferResponse {
            model_id,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens: 0,
            completion_tokens,
            elapsed_ms,
            tokens_per_sec,
        })
    }

    fn health_check(&self) -> Result<(), BackendError> {
        let short_timeout = self.config.timeout.min(Duration::from_secs(5));
        let resp = self.http_request("GET", "/v1/models", None, short_timeout)?;
        if (200..300).contains(&resp.status_code) {
            Ok(())
        } else {
            Err(map_http_error(&resp, &self.config.default_model))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn http_response_rejects_oversized_header_line() {
        let big_val = "A".repeat(MAX_HTTP_HEADER_LINE_BYTES + 64);
        let raw = format!("HTTP/1.1 200 OK\r\nX-Big: {big_val}\r\n\r\n{{}}");
        let mut reader = BufReader::new(Cursor::new(raw.into_bytes()));
        let err = parse_http_response(&mut reader, Duration::from_secs(5))
            .expect_err("oversized header line must fail closed");
        assert!(
            matches!(err, BackendError::InferenceFailed(ref msg) if msg.contains("exceeds")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn http_response_rejects_oversized_header_count_and_total_bytes() {
        let mut raw = String::from("HTTP/1.1 200 OK\r\n");
        for i in 0..=MAX_HTTP_HEADER_COUNT {
            raw.push_str(&format!("X-H-{i}: v\r\n"));
        }
        raw.push_str("\r\n{}");
        let mut reader = BufReader::new(Cursor::new(raw.into_bytes()));
        assert!(parse_http_response(&mut reader, Duration::from_secs(5)).is_err());

        let mut raw_total = String::from("HTTP/1.1 200 OK\r\n");
        let line_val = "B".repeat(4000);
        for i in 0..20 {
            raw_total.push_str(&format!("X-T-{i}: {line_val}\r\n"));
        }
        raw_total.push_str("\r\n{}");
        let mut reader2 = BufReader::new(Cursor::new(raw_total.into_bytes()));
        assert!(parse_http_response(&mut reader2, Duration::from_secs(5)).is_err());
    }

    #[test]
    fn http_response_rejects_oversized_content_length_without_allocating() {
        let huge_len = MAX_HTTP_BODY_BYTES + 1;
        let raw = format!("HTTP/1.1 200 OK\r\nContent-Length: {huge_len}\r\n\r\n");
        let mut reader = BufReader::new(Cursor::new(raw.into_bytes()));
        let err = parse_http_response(&mut reader, Duration::from_secs(5))
            .expect_err("oversized Content-Length must fail closed before allocation");
        assert!(
            matches!(err, BackendError::InferenceFailed(ref msg) if msg.contains("Content-Length")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn http_response_rejects_oversized_chunked_body_without_allocating() {
        // Single declared chunk exceeding MAX_HTTP_BODY_BYTES (16 MiB + 1 = 0x1000001).
        let raw = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1000001\r\n";
        let mut reader = BufReader::new(Cursor::new(raw.as_bytes()));
        let err = parse_http_response(&mut reader, Duration::from_secs(5))
            .expect_err("oversized chunked body must fail closed before allocation");
        assert!(
            matches!(err, BackendError::InferenceFailed(ref msg) if msg.contains("chunked body exceeds")),
            "unexpected error: {err:?}"
        );

        // Two chunks whose cumulative size exceeds MAX_HTTP_BODY_BYTES.
        let half_plus = vec![b'x'; (MAX_HTTP_BODY_BYTES / 2) + 1];
        let mut cumulative = Vec::new();
        cumulative.extend_from_slice(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n");
        cumulative.extend_from_slice(format!("{:x}\r\n", half_plus.len()).as_bytes());
        cumulative.extend_from_slice(&half_plus);
        cumulative.extend_from_slice(b"\r\n");
        cumulative.extend_from_slice(format!("{:x}\r\n", half_plus.len()).as_bytes());
        let mut reader2 = BufReader::new(Cursor::new(cumulative));
        assert!(parse_http_response(&mut reader2, Duration::from_secs(5)).is_err());
    }

    #[test]
    fn http_response_parses_valid_content_length_and_chunked() {
        let raw = "HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}";
        let mut r1 = BufReader::new(Cursor::new(raw.as_bytes()));
        let ok1 = parse_http_response(&mut r1, Duration::from_secs(5)).expect("valid CL");
        assert_eq!(ok1.status_code, 200);
        assert_eq!(ok1.body, "{\"ok\":true}");

        let raw_chunked = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"ok\"\r\n6\r\n:true}\r\n0\r\n\r\n";
        let mut r2 = BufReader::new(Cursor::new(raw_chunked.as_bytes()));
        let ok2 = parse_http_response(&mut r2, Duration::from_secs(5)).expect("valid chunked");
        assert_eq!(ok2.status_code, 200);
        assert_eq!(ok2.body, "{\"ok\":true}");
    }

    #[test]
    fn external_openai_backend_blocks_non_loopback_urls() {
        for allowed in [
            "http://127.0.0.1:11434",
            "http://127.0.0.1:8081/v1",
            "http://localhost:11434/v1",
            "http://LOCALHOST:18080",
            "http://[::1]:11434/v1",
        ] {
            let cfg = ExternalOpenAiConfig::new(allowed, "local-model");
            assert!(
                ExternalOpenAiBackend::new(cfg).is_ok(),
                "loopback URL '{allowed}' should be permitted"
            );
        }

        for forbidden in [
            "http://api.openai.com/v1",
            "http://192.168.1.10:11434",
            "http://10.0.0.5:8000/v1",
            "http://8.8.8.8:80",
            "http://0.0.0.0:11434",
            "http://[::]:11434",
            "http://[2001:db8::1]:8080",
            "http://localhost.evil.example:11434",
            "http://127.0.0.1@evil.example:11434",
            "http://[::1]@evil.example:11434",
        ] {
            let cfg = ExternalOpenAiConfig::new(forbidden, "remote-model");
            let err = ExternalOpenAiBackend::new(cfg)
                .expect_err("non-loopback URL must be blocked fail-closed");
            assert!(
                matches!(err, BackendError::InvalidRequest(_)),
                "unexpected error for '{forbidden}': {err:?}"
            );
        }
    }

    #[test]
    fn http_response_rejects_cl_te_smuggling_and_malformed_chunk_crlf() {
        // 1. Content-Length followed by Transfer-Encoding: chunked
        let cl_te = "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let mut r1 = BufReader::new(Cursor::new(cl_te.as_bytes()));
        let err1 = parse_http_response(&mut r1, Duration::from_secs(5))
            .expect_err("CL+TE response smuggling must fail closed");
        assert!(
            matches!(err1, BackendError::InferenceFailed(ref m) if m.contains("smuggling")),
            "unexpected CL+TE error: {err1:?}"
        );

        // 2. Transfer-Encoding: chunked followed by Content-Length
        let te_cl = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n0\r\n\r\n";
        let mut r2 = BufReader::new(Cursor::new(te_cl.as_bytes()));
        let err2 = parse_http_response(&mut r2, Duration::from_secs(5))
            .expect_err("TE+CL response smuggling must fail closed");
        assert!(
            matches!(err2, BackendError::InferenceFailed(ref m) if m.contains("smuggling")),
            "unexpected TE+CL error: {err2:?}"
        );

        // 3. Duplicate Content-Length headers
        let dup_cl = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}";
        let mut r3 = BufReader::new(Cursor::new(dup_cl.as_bytes()));
        assert!(parse_http_response(&mut r3, Duration::from_secs(5)).is_err());

        // 4. Malformed chunk terminator (missing \r\n after chunk bytes)
        let bad_crlf = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n";
        let mut r4 = BufReader::new(Cursor::new(bad_crlf.as_bytes()));
        assert!(parse_http_response(&mut r4, Duration::from_secs(5)).is_err());
    }
}
