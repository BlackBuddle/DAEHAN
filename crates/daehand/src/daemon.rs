// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified Resident `daehand` OS Service Loop (`0` `unsafe`, `0` per-request model reload):
//! - Loads native `DHHOT002` v2 (`Qwen3.6`), `DHHOT002` v3 (`Qwen4` / Dense), OR external OpenAI
//!   backend under one unified Sentinel / Sleep / Power FSM / Background-Reclamation loop (`0`
//!   `dummy_hidden` bypass).
//! - Services cross-process `MAP_SHARED` [`SharedIpcRing`] RPCs:
//!   - Legacy `<= 4 KiB` `DHPR` (`IpcPromptPacket`) & `DHCT` (`IpcControlPacket`, ops `1..=10`)
//!   - Framed `<= 4 MiB` `DHFR` (`IpcFramePacket` + `IpcLargePromptPayload` / `IpcLargeResponsePayload`)
//!   - True per-token streaming `DHST` (`IpcStreamDeltaPacket`) with instant disconnect cancellation
//! - Runs `10 ms` `PSI` + 4-Queue Lyapunov endocrine ticks + `2-Stage P8 / DPMS-Off DeepSleep`
//!   power FSM (`0` `D3cold` while `scanout_active == 1`)
//! - Runs `500 ms` periodic background `PSI` / `MemAvailable` / GPU VRAM / idle reclamation even
//!   when `0` inference requests arrive (`cuMemFree` -> `0` chunks, `MADV_DONTNEED`, PLE shrink).

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use daehan_contract::{
    decode_h_lang_f32, encode_message_frames, peek_ipc_magic, project_hidden_to_h_lang, sha256,
    BoundedGuiOp, GpuPowerState, IpcControlOp, IpcControlPacket, IpcFrameAssembler, IpcFrameKind,
    IpcFramePacket, IpcLargePromptPayload, IpcLargeResponsePayload, IpcPromptPacket,
    IpcResponsePacket, IpcStreamDeltaPacket, KvQuantMode, MotorSurfaceMode, ProviderOrigin,
    TaintLevel, TurnTimingsReport, DAEHAN_VIRTUAL_INPUT_PID, DAEHAN_VIRTUAL_INPUT_VID,
    DEFAULT_SLEEP_MICRO_RANK, FLAG_HARD_FLOOR, FLAG_LEASE_PINNED, FLAG_RT_ROBOT_ACTIVE,
    IPC_CONTROL_MAGIC,
    IPC_FRAME_FLAG_CANCELLED, IPC_FRAME_FLAG_ERROR,
    IPC_FRAME_FLAG_HAS_TOOL_CALL, IPC_FRAME_FLAG_TAINTED, IPC_FRAME_MAGIC, IPC_PACKET_MAX_BYTES,
    IPC_PROMPT_MAGIC, IPC_STREAM_CHUNK_MAGIC, IPC_STREAM_DELTA_MAX_BYTES, MAX_SLEEP_MICRO_EXPERTS,
};
use daehan_core::{
    compute_coupled_idle_tier_plan, evaluate_motor_reflex_step, json_escape_str, parse_json,
    parse_structured_tool_calls_with_policy, parse_user_idle_budget_json,
    split_thinking_and_content, BackendFinishReason, BackendToolCall, BackendToolDef,
    BackgroundReclaimPolicy, CoupledTierInput, CoupledTierPlan, JsonValue, LyapunovDeficitQueues,
    ReclaimSignals, RgbImage, ToolChoicePolicy, UserIdleBudget, DEFAULT_VRAM_HEADROOM_PCT,
    MAX_VRAM_HEADROOM_PCT, MIN_USER_RESERVE_PCT, MIN_VRAM_HEADROOM_PCT,
};
use daehan_gate::{
    parse_safe_exec_request, sd_notify_state, to_hex, ActionPacket, ActionTier, FileMutationOp,
    GateSocketClient, GuiMotorSpec, TaintTag, DEFAULT_HOLDOFF_COOLDOWN_MS,
    DEFAULT_VIRT_WAYLAND_DISPLAY,
};

use crate::backend::{build_tools_system_prompt, DaemonBackendMode};
use crate::composable_engine::{UnifiedComposableEngine, UnifiedTurnReport};
use daehan_core::arbiter::{ArbiterConfig, ArbiterPolicyOverride, ResourceArbiter};
use daehan_core::{FoveaConfig, FoveaTileSelector, SharedKvHub};
use daehan_cortex_gpu::DmabufZeroCopyImporter;
use crate::endocrine_tick::{
    load_arbiter_policy_file, step_arbiter_tick, step_live_endocrine_tick, ArbiterLeaseGuard,
    ArbiterShmWriter, ArbiterTickContext, EndocrineLiveSample, IdlePowerFsmTelemetry,
};
use crate::hippocampus::MAX_DAILY_NVME_WRITE_BYTES;
use crate::inference::{
    active_ple_overlap_worker_count, read_host_meminfo_mib, validate_tool_calls_in_text,
    BackgroundReclaimReport, PromptTurnOptions,
};
use crate::ipc_ring::{
    is_ipc_client_pid_alive, next_logical_ipc_client_id, SharedIpcRing, StreamClientAction,
    DEFAULT_IPC_RING_PATH, DEFAULT_SHARED_RING_SLOTS,
};
use crate::psi::{compute_psi_delta_pct, read_live_linux_psi};
use crate::sensory_slots::{derive_multi_sensory_ring_path, MultiSlotSensoryRing};
use crate::sentinel::{
    SensorySentinel, SentinelDecision, SharedSensoryRing, DEFAULT_SENSORY_FRAME_CAPACITY,
};
use crate::sleep_loop::{ClosedLoopSleepCoordinator, ROLLBACK_SLA_MS};
use crate::turn_helpers::{evaluate_resident_idle_reclaim, TurnExecutionHooks};
use crate::watchdog_progress::ProgressWatchdog;

/// Configuration for running the air-gapped resident [`run_resident_daemon`] service loop.
#[derive(Debug, Clone)]
pub struct ResidentDaemonConfig {
    pub backend_mode: DaemonBackendMode,
    pub model_dir: PathBuf,
    pub ipc_ring_path: PathBuf,
    pub sensory_ring_path: Option<PathBuf>,
    /// Optional explicit path for the `DHSENS02` multi-slot sensory ring (`sensory://<slot>`).
    /// When `None`, automatically derives `<ipc_ring_dir>/sensory_multi.ring`.
    pub multi_sensory_ring_path: Option<PathBuf>,
    pub gate_agent_sock: Option<PathBuf>,
    pub prefer_sim: bool,
    pub max_seq_len: usize,
    pub l3_bytes: u64,
    pub idle_deepsleep_sec: f64,
    pub scanout_active: bool,
    pub num_slots: usize,
    pub max_requests: Option<u64>,
    /// Proportional free-VRAM headroom floor percentage (Clause 8/13; clamped `>= 12.0`).
    pub vram_headroom_pct: f64,
    /// Idle seconds before periodic background reclamation releases VQ chunks & cold slab pages.
    pub idle_reclaim_secs: u64,
    /// Optional path to a PEFT `lm_head` LoRA directory or `.safetensors` file (`--lm-head-lora` /
    /// `DAEHAN_LM_HEAD_LORA`). Applied orthogonally after final RMSNorm (`0 B` base weight mutation).
    pub lm_head_lora_path: Option<PathBuf>,
    /// Active GQA/QSA KV cache storage mode (`rht_int8` default or `f32` opt-out).
    pub kv_quant_mode: KvQuantMode,
    /// Optional path to Tier-3 `arbiter_policy.json` override file (zero hardcoded app names).
    pub arbiter_policy_path: Option<PathBuf>,
    /// Optional explicit path for the 64-byte `DHARB001` SHM frame (`$XDG_RUNTIME_DIR/daehan/arbiter.shm` default).
    pub arbiter_shm_path: Option<PathBuf>,
    /// Pin AI workload resources via Tier-1 `LEASE_PINNED` protection (`--pin`).
    pub arbiter_pinned: bool,
}

impl Default for ResidentDaemonConfig {
    fn default() -> Self {
        Self {
            backend_mode: DaemonBackendMode::Native,
            model_dir: PathBuf::new(),
            ipc_ring_path: PathBuf::from(DEFAULT_IPC_RING_PATH),
            sensory_ring_path: None,
            multi_sensory_ring_path: None,
            gate_agent_sock: None,
            prefer_sim: false,
            max_seq_len: 32768,
            l3_bytes: 16 * 1024 * 1024,
            idle_deepsleep_sec: 1800.0,
            scanout_active: true,
            num_slots: DEFAULT_SHARED_RING_SLOTS,
            max_requests: None,
            vram_headroom_pct: DEFAULT_VRAM_HEADROOM_PCT,
            idle_reclaim_secs: 180,
            lm_head_lora_path: None,
            kv_quant_mode: KvQuantMode::RhtInt8,
            arbiter_policy_path: None,
            arbiter_shm_path: None,
            arbiter_pinned: false,
        }
    }
}

/// Summary emitted when the resident daemon exits cleanly (`daemon-stop` or `max_requests`).
#[derive(Debug, Clone)]
pub struct ResidentDaemonSummary {
    pub uptime_ms: u64,
    pub requests_served: u64,
    pub hot_expert_evals: u64,
    pub cold_expert_evals: u64,
    pub sentinel_suppressed_frames: u64,
    pub sentinel_wakeup_frames: u64,
    pub sensory_killed: bool,
    pub vision_loaded: bool,
    pub sleep_epoch: u64,
    pub sleep_active_slots: u16,
    pub sleep_hits: u64,
    pub gate_actions_dispatched: u64,
    pub gate_rollbacks_triggered: u64,
    pub gate_challenges_issued: u64,
    pub sleep_anchors_recorded: u64,
}

/// Hard DoS/memory-leak bounds for resident `DHFR` reassembly & pending multi-frame response state.
const IPC_FRAME_STATE_MAX_ENTRIES: usize = 8;
const IPC_FRAME_STATE_MAX_BYTES: usize = 16 * 1024 * 1024;
const IPC_FRAME_STATE_TTL: Duration = Duration::from_secs(30);

struct TimedFrameAssembler {
    assembler: IpcFrameAssembler,
    last_touched: Instant,
}

struct TimedPendingResponse {
    frames: VecDeque<Vec<u8>>,
    total_bytes: usize,
    last_touched: Instant,
}

/// Bounded fail-closed IPC frame state tracker (`<= 8` concurrent entries per table,
/// `<= 16 MiB` total buffered bytes, `30 s` stale TTL eviction on background tick & ingress).
struct BoundedIpcFrameState {
    frame_assemblers: HashMap<(u32, u64), TimedFrameAssembler>,
    pending_resp_frames: HashMap<(u32, u64), TimedPendingResponse>,
    max_entries: usize,
    max_total_bytes: usize,
    ttl: Duration,
}

impl BoundedIpcFrameState {
    fn new(max_entries: usize, max_total_bytes: usize, ttl: Duration) -> Self {
        Self {
            frame_assemblers: HashMap::new(),
            pending_resp_frames: HashMap::new(),
            max_entries,
            max_total_bytes,
            ttl,
        }
    }

    fn default_bounded() -> Self {
        Self::new(
            IPC_FRAME_STATE_MAX_ENTRIES,
            IPC_FRAME_STATE_MAX_BYTES,
            IPC_FRAME_STATE_TTL,
        )
    }

    fn total_buffered_bytes(&self) -> usize {
        let asm_bytes: usize = self
            .frame_assemblers
            .values()
            .map(|e| e.assembler.buffered_bytes())
            .sum();
        let resp_bytes: usize = self
            .pending_resp_frames
            .values()
            .map(|e| e.total_bytes)
            .sum();
        asm_bytes.saturating_add(resp_bytes)
    }

    fn evict_expired(&mut self, now: Instant) -> usize {
        let before = self.frame_assemblers.len() + self.pending_resp_frames.len();
        let ttl = self.ttl;
        self.frame_assemblers
            .retain(|_, e| now.saturating_duration_since(e.last_touched) < ttl);
        self.pending_resp_frames
            .retain(|_, e| now.saturating_duration_since(e.last_touched) < ttl);
        let after = self.frame_assemblers.len() + self.pending_resp_frames.len();
        before.saturating_sub(after)
    }

    fn push_prompt_frame(
        &mut self,
        key: (u32, u64),
        frame: &IpcFramePacket,
        now: Instant,
    ) -> Result<Option<Vec<u8>>, String> {
        let _ = self.evict_expired(now);
        let incoming = frame.payload.len();
        let exists = self.frame_assemblers.contains_key(&key);
        if !exists && self.frame_assemblers.len() >= self.max_entries {
            return Err(format!(
                "DHFR assembler capacity saturated (max {} concurrent entries)",
                self.max_entries
            ));
        }
        if self.total_buffered_bytes().saturating_add(incoming) > self.max_total_bytes {
            return Err(format!(
                "DHFR buffered byte limit exceeded (max {} bytes)",
                self.max_total_bytes
            ));
        }
        let entry = self
            .frame_assemblers
            .entry(key)
            .or_insert_with(|| TimedFrameAssembler {
                assembler: IpcFrameAssembler::new(frame.header.msg_id, IpcFrameKind::Prompt),
                last_touched: now,
            });
        match entry.assembler.push_frame(frame) {
            Ok(false) => {
                entry.last_touched = now;
                Ok(None)
            }
            Ok(true) => {
                let finished = self
                    .frame_assemblers
                    .remove(&key)
                    .expect("assembler present")
                    .assembler
                    .finish()
                    .map_err(|e| format!("DHFR finish failed: {e}"))?;
                Ok(Some(finished.1))
            }
            Err(e) => {
                self.frame_assemblers.remove(&key);
                Err(format!("DHFR reassembly failed: {e}"))
            }
        }
    }

    fn queue_pending_response(
        &mut self,
        key: (u32, u64),
        frames: VecDeque<Vec<u8>>,
        now: Instant,
    ) -> Result<(), String> {
        let _ = self.evict_expired(now);
        let added_bytes: usize = frames.iter().map(Vec::len).sum();
        if added_bytes > self.max_total_bytes {
            return Err(format!(
                "DHFR pending response exceeds max {} bytes",
                self.max_total_bytes
            ));
        }
        self.pending_resp_frames.remove(&key);
        while self.pending_resp_frames.len() >= self.max_entries
            || self.total_buffered_bytes().saturating_add(added_bytes) > self.max_total_bytes
        {
            let oldest_key = self
                .pending_resp_frames
                .iter()
                .min_by_key(|(_, e)| e.last_touched)
                .map(|(&k, _)| k);
            let Some(evict_k) = oldest_key else {
                break;
            };
            self.pending_resp_frames.remove(&evict_k);
        }
        if self.pending_resp_frames.len() >= self.max_entries
            || self.total_buffered_bytes().saturating_add(added_bytes) > self.max_total_bytes
        {
            return Err("DHFR pending response buffer saturated".to_owned());
        }
        self.pending_resp_frames.insert(
            key,
            TimedPendingResponse {
                frames,
                total_bytes: added_bytes,
                last_touched: now,
            },
        );
        Ok(())
    }

    fn pop_pending_response(&mut self, key: (u32, u64), now: Instant) -> Option<Vec<u8>> {
        let _ = self.evict_expired(now);
        let mut should_remove = false;
        let wire = if let Some(entry) = self.pending_resp_frames.get_mut(&key) {
            let next = entry.frames.pop_front();
            if let Some(ref w) = next {
                entry.total_bytes = entry.total_bytes.saturating_sub(w.len());
                entry.last_touched = now;
            }
            if entry.frames.is_empty() {
                should_remove = true;
            }
            next
        } else {
            None
        };
        if should_remove {
            self.pending_resp_frames.remove(&key);
        }
        wire
    }
}

/// Load a pure-Rust PPM (`P6`/`P3`) or square raw RGB24 image from disk.
pub fn load_rgb_image_file(path: &Path) -> Result<RgbImage, String> {
    let raw = fs::read(path)
        .map_err(|e| format!("failed to read image file '{}': {e}", path.display()))?;
    if raw.len() >= 2 && (raw.starts_with(b"P6") || raw.starts_with(b"P3")) {
        return RgbImage::from_ppm_bytes(&raw);
    }
    if raw.len() % 3 == 0 && !raw.is_empty() {
        let pixels = raw.len() / 3;
        let side = (pixels as f64).sqrt().round() as usize;
        if side > 0 && side * side == pixels {
            return RgbImage::from_raw_rgb24(side, side, raw);
        }
    }
    Err(format!(
        "unsupported image format for '{}' (expected Netpbm P6/P3 PPM or square raw RGB24)",
        path.display()
    ))
}

fn power_state_label(state: GpuPowerState) -> &'static str {
    match state {
        GpuPowerState::P0Active => "P0Active",
        GpuPowerState::P8LightSleep => "P8LightSleep",
        GpuPowerState::DeepSleep => "DeepSleep",
    }
}

fn clamp_headroom_pct(pct: f64) -> f64 {
    if !pct.is_finite() || pct < MIN_VRAM_HEADROOM_PCT {
        MIN_VRAM_HEADROOM_PCT
    } else if pct > MAX_VRAM_HEADROOM_PCT {
        MAX_VRAM_HEADROOM_PCT
    } else {
        pct
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

fn truncated_error_response(request_id: u64, tainted: bool, msg: &str) -> IpcResponsePacket {
    IpcResponsePacket {
        request_id,
        tokens_generated: 0,
        reflection_turns: 0,
        tainted,
        text_utf8: truncate_utf8_bytes(msg, IPC_PACKET_MAX_BYTES - 48),
        tool_call_cmd: None,
    }
}

fn encode_response_packet_safe(resp: &IpcResponsePacket) -> Result<Vec<u8>, String> {
    match encode_response_packet(resp) {
        Ok(wire) => Ok(wire),
        Err(_) => {
            // Fallback: clamp `tool_call_cmd` and `text_utf8` strictly within `IPC_PACKET_MAX_BYTES - 48`.
            let tool = resp
                .tool_call_cmd
                .as_deref()
                .map(|t| truncate_utf8_bytes(t, 256));
            let tool_len = tool.as_ref().map_or(0, String::len);
            let max_text = IPC_PACKET_MAX_BYTES
                .saturating_sub(48)
                .saturating_sub(tool_len);
            let clamped = IpcResponsePacket {
                request_id: resp.request_id,
                tokens_generated: resp.tokens_generated,
                reflection_turns: resp.reflection_turns,
                tainted: resp.tainted,
                text_utf8: truncate_utf8_bytes(&resp.text_utf8, max_text),
                tool_call_cmd: tool,
            };
            encode_response_packet(&clamped)
        }
    }
}

fn encode_response_packet(resp: &IpcResponsePacket) -> Result<Vec<u8>, String> {
    let mut wire = vec![0u8; IPC_PACKET_MAX_BYTES];
    let n = resp
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcResponsePacket encode failed: {e}"))?;
    wire.truncate(n);
    Ok(wire)
}

fn encode_frame_packet(frame: &IpcFramePacket) -> Result<Vec<u8>, String> {
    let mut wire = vec![0u8; IPC_PACKET_MAX_BYTES];
    let n = frame
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcFramePacket encode failed: {e}"))?;
    wire.truncate(n);
    Ok(wire)
}

fn encode_stream_delta_packet(pkt: &IpcStreamDeltaPacket) -> Result<Vec<u8>, String> {
    let mut wire = vec![0u8; IPC_PACKET_MAX_BYTES];
    let n = pkt
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcStreamDeltaPacket encode failed: {e}"))?;
    wire.truncate(n);
    Ok(wire)
}

fn unix_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn finish_reason_to_code(fr: BackendFinishReason) -> u8 {
    match fr {
        BackendFinishReason::Stop => 1,
        BackendFinishReason::Length => 2,
        BackendFinishReason::ToolCalls => 3,
        BackendFinishReason::Cancelled => 4,
    }
}

fn serialize_tool_calls_json(tool_calls: &[BackendToolCall]) -> String {
    if tool_calls.is_empty() {
        return String::new();
    }
    let items: Vec<String> = tool_calls
        .iter()
        .map(|tc| {
            format!(
                "{{\"id\":{},\"name\":{},\"arguments\":{}}}",
                json_escape_str(&tc.id),
                json_escape_str(&tc.name),
                json_escape_str(&tc.arguments_json),
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn parse_tools_json_defs(tools_json: &str) -> Vec<BackendToolDef> {
    let trimmed = tools_json.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Ok(JsonValue::Array(arr)) = parse_json(trimmed) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in &arr {
        let func = entry.get("function").unwrap_or(entry);
        let Some(name) = func.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        if name.trim().is_empty() {
            continue;
        }
        let description = func
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters_json = func
            .get("parameters")
            .map(JsonValue::to_json_string)
            .unwrap_or_else(|| "{}".to_owned());
        out.push(BackendToolDef {
            name: name.to_owned(),
            description,
            parameters_json,
        });
    }
    out
}

struct ParsedGateAction {
    session_override: Option<String>,
    packet: ActionPacket,
    force_fault_rollback: bool,
    label: String,
}

fn extract_xml_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let rest = &attrs[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn collect_turn_gate_actions(
    model_response_utf8: &str,
    validated_tool_calls: &[String],
    tainted: bool,
) -> Vec<ParsedGateAction> {
    // ENG-02: NEVER extract `<action_mutate>`, `<action_gui>`, or `<tool_call>` from raw
    // untrusted `prompt_utf8`. Only inspect model-emitted output (`model_response_utf8` and
    // `validated_tool_calls`) while enforcing `tainted` fail-closed.
    let taint_tag = if tainted {
        TaintTag::Tainted
    } else {
        TaintTag::Clean
    };
    let mut actions = Vec::new();
    let mut seen_cmds: Vec<String> = Vec::new();

    for cmd in validated_tool_calls {
        let lower = cmd.to_ascii_lowercase();
        let requests_mutate = lower.starts_with("mutate")
            || lower.contains("write")
            || lower.contains("delete")
            || lower.contains("rm ");
        if let Ok(spec) = parse_safe_exec_request(cmd) {
            let packet = ActionPacket::ExecDirectSpec { spec };
            let taint_blocked = taint_tag.is_tainted()
                && (requests_mutate
                    || matches!(
                        packet.tier(),
                        ActionTier::Tier2SystemMutate | ActionTier::Tier3ExternalSensitive
                    ));
            if taint_blocked {
                continue;
            }
            seen_cmds.push(cmd.clone());
            actions.push(ParsedGateAction {
                session_override: None,
                packet,
                force_fault_rollback: false,
                label: cmd.clone(),
            });
        }
    }

    let (model_tools, _) = validate_tool_calls_in_text(model_response_utf8, tainted);
    for cmd in model_tools {
        if seen_cmds.contains(&cmd) {
            continue;
        }
        if let Ok(spec) = parse_safe_exec_request(&cmd) {
            seen_cmds.push(cmd.clone());
            actions.push(ParsedGateAction {
                session_override: None,
                packet: ActionPacket::ExecDirectSpec { spec },
                force_fault_rollback: false,
                label: cmd,
            });
        }
    }

    let mut rest = model_response_utf8;
    while let Some(open_idx) = rest.find("<action_mutate ") {
        let after_open = &rest[open_idx + "<action_mutate ".len()..];
        let Some(gt_idx) = after_open.find('>') else {
            break;
        };
        let attrs = &after_open[..gt_idx];
        let body_start = &after_open[gt_idx + 1..];
        let Some(close_idx) = body_start.find("</action_mutate>") else {
            break;
        };
        let body = &body_start[..close_idx];
        if let Some(rel_path) = extract_xml_attr(attrs, "path") {
            let force_fault = extract_xml_attr(attrs, "fault")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            let session_override = extract_xml_attr(attrs, "session")
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let packet = ActionPacket::MutateFiles {
                ops: vec![FileMutationOp::WriteFile {
                    rel_path: rel_path.to_owned(),
                    contents: body.as_bytes().to_vec(),
                    mode: Some(0o644),
                }],
            };
            if packet.validate_syntax().is_ok() {
                actions.push(ParsedGateAction {
                    session_override,
                    packet,
                    force_fault_rollback: force_fault,
                    label: format!("mutate:{rel_path}"),
                });
            }
        }
        rest = &body_start[close_idx + "</action_mutate>".len()..];
    }

    let mut gui_rest = model_response_utf8;
    while let Some(open_idx) = gui_rest.find("<action_gui ") {
        let after_open = &gui_rest[open_idx + "<action_gui ".len()..];
        let Some(close_idx) = after_open.find("/>") else {
            break;
        };
        let attrs = &after_open[..close_idx];
        let surface_str = extract_xml_attr(attrs, "surface").unwrap_or("virt-wayland");
        let op_str = extract_xml_attr(attrs, "op").unwrap_or("release-all");
        let x_px = extract_xml_attr(attrs, "x")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(0);
        let y_px = extract_xml_attr(attrs, "y")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(0);
        let button = extract_xml_attr(attrs, "button")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(1);
        let keycode = extract_xml_attr(attrs, "keycode")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(0);
        let gui_op = match op_str {
            "release-all" => Some(BoundedGuiOp::ReleaseAll),
            "pointer-move" => Some(BoundedGuiOp::PointerMove { x_px, y_px }),
            "button-click" => Some(BoundedGuiOp::ButtonClick { button, x_px, y_px }),
            "key-tap" if keycode > 0 => Some(BoundedGuiOp::KeyTap { keycode }),
            _ => None,
        };
        if let Some(op) = gui_op {
            let spec = match surface_str {
                "shared-primary" => {
                    let disp = extract_xml_attr(attrs, "display").unwrap_or("wayland-0");
                    Some(GuiMotorSpec::shared_primary(
                        disp,
                        vec![op],
                        DEFAULT_HOLDOFF_COOLDOWN_MS,
                    ))
                }
                "virt-wayland" => {
                    let disp =
                        extract_xml_attr(attrs, "display").unwrap_or(DEFAULT_VIRT_WAYLAND_DISPLAY);
                    Some(GuiMotorSpec::virt_wayland(disp, vec![op]))
                }
                _ => None,
            };
            if let Some(valid_spec) = spec.filter(|s| s.validate().is_ok()) {
                let session_override = extract_xml_attr(attrs, "session")
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let force_fault = extract_xml_attr(attrs, "fault")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                actions.push(ParsedGateAction {
                    session_override,
                    packet: ActionPacket::GuiMotorAct { spec: valid_spec },
                    force_fault_rollback: force_fault,
                    label: format!("gui:{surface_str}:{op_str}"),
                });
            }
        }
        gui_rest = &after_open[close_idx + "/>".len()..];
    }

    actions
}

struct TurnGateExecutionOutcome {
    any_faulted: bool,
    metadata_lines: Vec<String>,
    first_action_label: Option<String>,
    dispatched: u64,
    rollbacks: u64,
    challenges: u64,
}

#[allow(clippy::too_many_arguments)]
fn execute_turn_actions_over_gate_with_hidden(
    gate_agent_sock: &Path,
    sleep_coord: &mut ClosedLoopSleepCoordinator,
    hidden_post_norm: Option<&[f32]>,
    request_id: u64,
    tainted: bool,
    model_response_utf8: &str,
    validated_tool_calls: &[String],
) -> TurnGateExecutionOutcome {
    let actions = collect_turn_gate_actions(model_response_utf8, validated_tool_calls, tainted);
    let mut out = TurnGateExecutionOutcome {
        any_faulted: false,
        metadata_lines: Vec::new(),
        first_action_label: actions.first().map(|a| a.label.clone()),
        dispatched: 0,
        rollbacks: 0,
        challenges: 0,
    };
    if actions.is_empty() {
        return out;
    }

    let now_ms = unix_epoch_ms();
    let default_session = format!("daehand-req-{request_id}");
    let hidden_slice = hidden_post_norm.unwrap_or(&[]);

    for (idx, act) in actions.into_iter().enumerate() {
        let session_id = act
            .session_override
            .as_deref()
            .unwrap_or(&default_session);
        let seed_label = format!("{}:{request_id}:{idx}", act.label);
        out.dispatched += 1;

        match sleep_coord.dispatch_action_over_gate_sock(
            gate_agent_sock,
            session_id,
            act.packet,
            tainted,
            act.force_fault_rollback,
            hidden_slice,
            &seed_label,
            now_ms,
        ) {
            Ok(rec) => {
                if let Some(chal) = rec.approval_challenge {
                    out.challenges += 1;
                    out.metadata_lines.push(format!(
                        "APPROVAL_REQUIRED nonce={} session={} action_sha256={}",
                        to_hex(&chal.challenge_nonce),
                        chal.session_id,
                        to_hex(&chal.action_sha256),
                    ));
                } else if rec.faulted {
                    out.any_faulted = true;
                    if let Some(rb) = rec.rollback_receipt {
                        if rb.rolled_back {
                            out.rollbacks += 1;
                        }
                        out.metadata_lines.push(format!(
                            "GATE_ROLLBACK rolled_back={} ms={:.3} within_240ms={} episode_enqueued={}",
                            rb.rolled_back,
                            rb.rollback_elapsed_ms,
                            rb.within_240ms_sla,
                            rec.episode_enqueued,
                        ));
                    } else if let Some(err) = rec.error_message {
                        out.metadata_lines.push(format!("GATE_FAULT {err}"));
                    }
                }
            }
            Err(err) => {
                out.metadata_lines.push(format!("GATE_ERROR {err}"));
            }
        }
    }

    out
}

fn probe_live_gate_connection(gate_agent_sock: Option<&Path>) -> (bool, String) {
    match gate_agent_sock {
        Some(path) => {
            let ok = GateSocketClient::connect_agent(path, Duration::from_millis(500))
                .and_then(|mut client| client.ping_status())
                .is_ok();
            let path_json = json_escape_str(&path.to_string_lossy());
            (ok, path_json)
        }
        None => (false, "null".to_owned()),
    }
}

enum DaemonRuntimeSlot {
    Loaded {
        engine: Box<UnifiedComposableEngine>,
        model_id: String,
        model_dir: PathBuf,
    },
    Unloaded {
        last_model_dir: Option<PathBuf>,
    },
}

fn load_native_runtime_slot(
    model_dir: &Path,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    lm_head_lora_path: Option<&Path>,
    kv_quant_mode: KvQuantMode,
) -> Result<DaemonRuntimeSlot, String> {
    let mut eng = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
        model_dir,
        prefer_sim,
        max_seq_len,
        vram_headroom_pct,
        kv_quant_mode,
    )?;
    if let Some(lora_path) = lm_head_lora_path {
        eng.load_lm_head_lora(lora_path)?;
    }
    let model_id = eng.model_id().to_owned();
    Ok(DaemonRuntimeSlot::Loaded {
        engine: Box::new(eng),
        model_id,
        model_dir: model_dir.to_path_buf(),
    })
}

/// Build a [`ClosedLoopSleepCoordinator`] from a loaded [`UnifiedComposableEngine`] using
/// `arch_spec()` so headerless `UniversalGraphRuntime` checkpoints never panic.
pub fn build_sleep_coordinator_for_engine(
    engine: &UnifiedComposableEngine,
    model_dir: &Path,
) -> Result<ClosedLoopSleepCoordinator, String> {
    let h = engine.arch_spec().hidden_dim.max(1);
    let (sleep_rank, sleep_max_slots) = match engine.sleep_generation() {
        Some(g) => (g.header().rank, g.header().max_slots),
        None => (
            DEFAULT_SLEEP_MICRO_RANK.min(h).max(1),
            MAX_SLEEP_MICRO_EXPERTS,
        ),
    };
    ClosedLoopSleepCoordinator::new(
        model_dir,
        u32::from(engine.arch_spec().num_layers).max(1),
        h,
        sleep_rank,
        sleep_max_slots,
    )
}

fn build_sleep_coordinator_for_slot(
    slot: &DaemonRuntimeSlot,
    fallback_dir: &Path,
) -> Result<ClosedLoopSleepCoordinator, String> {
    match slot {
        DaemonRuntimeSlot::Loaded {
            engine, model_dir, ..
        } => build_sleep_coordinator_for_engine(engine, model_dir),
        DaemonRuntimeSlot::Unloaded { .. } => {
            ClosedLoopSleepCoordinator::new(fallback_dir, 40, 16, 4, 4)
        }
    }
}

struct TurnPostProcessResult {
    metadata_lines: Vec<String>,
    first_action_label: Option<String>,
}

/// Canonical single-path post-turn Gate action execution and untainted non-faulting sleep anchor
/// recording shared across streaming `DHFR`, non-streaming `DHFR`, legacy `DHPR`, and multimodal turns.
#[allow(clippy::too_many_arguments)]
fn finalize_turn_gate_and_sleep_anchors(
    slot: &DaemonRuntimeSlot,
    gate_agent_sock: Option<&Path>,
    sleep_coord: &mut ClosedLoopSleepCoordinator,
    gate_actions_dispatched: &mut u64,
    gate_rollbacks_triggered: &mut u64,
    gate_challenges_issued: &mut u64,
    request_id: u64,
    tainted: bool,
    model_response_utf8: &str,
    validated_tools: &[String],
) -> TurnPostProcessResult {
    let mut turn_faulted = false;
    let mut metadata_lines = Vec::new();
    let mut first_action_label = None;

    if let Some(gate_sock) = gate_agent_sock {
        let hidden_opt = match slot {
            DaemonRuntimeSlot::Loaded { engine, .. } => Some(engine.last_hidden_single()),
            DaemonRuntimeSlot::Unloaded { .. } => None,
        };
        let gate_exec = execute_turn_actions_over_gate_with_hidden(
            gate_sock,
            sleep_coord,
            hidden_opt,
            request_id,
            tainted,
            model_response_utf8,
            validated_tools,
        );
        *gate_actions_dispatched += gate_exec.dispatched;
        *gate_rollbacks_triggered += gate_exec.rollbacks;
        *gate_challenges_issued += gate_exec.challenges;
        turn_faulted = gate_exec.any_faulted;
        first_action_label = gate_exec.first_action_label;
        metadata_lines = gate_exec.metadata_lines;
    }

    // Record real non-faulting untainted hidden anchors guarded by U3-5 origin/taint firewall.
    if !tainted && !turn_faulted {
        if let DaemonRuntimeSlot::Loaded { engine, .. } = slot {
            let (trace, count, h_dim) = engine.turn_final_post_norms();
            for idx in 0..count {
                let off = idx * h_dim;
                let _ = sleep_coord.record_anchor_hidden_checked(
                    ProviderOrigin::LocalAirGapped,
                    TaintLevel::Clean,
                    &trace[off..off + h_dim],
                );
            }
        }
    }

    TurnPostProcessResult {
        metadata_lines,
        first_action_label,
    }
}

struct UnifiedTurnOutcome {
    prompt_tokens: u32,
    completion_tokens: u32,
    reflection_turns: u8,
    finish_reason: BackendFinishReason,
    response_text: String,
    validated_tools: Vec<String>,
    structured_tool_calls: Vec<BackendToolCall>,
    timings: TurnTimingsReport,
    kv_free_pct: f32,
    first_token_logprobs: Vec<daehan_core::TokenLogprobEntry>,
}

fn ensure_slot_loaded(
    slot: &mut DaemonRuntimeSlot,
    config: &ResidentDaemonConfig,
    headroom_pct: f64,
) -> Result<(), String> {
    let reload_dir = match slot {
        DaemonRuntimeSlot::Unloaded { last_model_dir } => last_model_dir.clone(),
        _ => return Ok(()),
    };
    let Some(dir) = reload_dir else {
        return Err("no model loaded (send HotSwapModel control op first)".to_owned());
    };
    *slot = load_native_runtime_slot(
        &dir,
        config.prefer_sim,
        config.max_seq_len,
        headroom_pct,
        config.lm_head_lora_path.as_deref(),
        config.kv_quant_mode,
    )?;
    Ok(())
}

fn decode_tool_choice_ipc(raw: &str) -> Result<ToolChoicePolicy, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        Ok(ToolChoicePolicy::Auto)
    } else if trimmed.eq_ignore_ascii_case("none") {
        Ok(ToolChoicePolicy::None)
    } else if trimmed.eq_ignore_ascii_case("required") {
        Ok(ToolChoicePolicy::Required)
    } else if let Some(name) = trimmed.strip_prefix("named:") {
        let name = name.trim();
        if name.is_empty() {
            Err("invalid IPC tool_choice 'named:' with empty function name".to_owned())
        } else {
            Ok(ToolChoicePolicy::Named(name.to_owned()))
        }
    } else {
        Err(format!(
            "unsupported IPC tool_choice '{trimmed}' (expected \"\", \"none\", \"required\", or \"named:<fn>\")"
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_unified_turn(
    slot: &mut DaemonRuntimeSlot,
    config: &ResidentDaemonConfig,
    headroom_pct: f64,
    system: Option<&str>,
    prompt_utf8: &str,
    images: &[RgbImage],
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
    stop_sequences: &[String],
    tools_json: &str,
    tool_choice: &ToolChoicePolicy,
    seed: Option<u64>,
    enable_thinking: bool,
    tainted: bool,
    top_logprobs: u8,
    allowed_token_ids: &[u32],
    gbnf_grammar: Option<&str>,
    hooks: TurnExecutionHooks<'_>,
    mut on_delta: Option<&mut dyn FnMut(Option<u32>, &str, u32, u32) -> bool>,
) -> Result<UnifiedTurnOutcome, String> {
    ensure_slot_loaded(slot, config, headroom_pct)?;
    let tools_defs = parse_tools_json_defs(tools_json);

    let sys_with_tools = build_tools_system_prompt(system.map(str::to_owned), &tools_defs, tool_choice);

    match slot {
        DaemonRuntimeSlot::Loaded { engine, .. } => {
            if !images.is_empty() && !engine.has_vision_encoder() {
                return Err("active model does not support vision inputs".to_owned());
            }
            let opts = PromptTurnOptions {
                top_p,
                stop_sequences,
                seed,
                enable_thinking,
                top_logprobs,
                allowed_token_ids,
                gbnf_grammar,
            };
            let has_delta_cb = on_delta.is_some();
            let mut adapter = |tok_id: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                if hooks.poll_cancelled_and_progress() {
                    return false;
                }
                if let Some(cb) = on_delta.as_mut() {
                    cb(Some(tok_id), delta, p_toks as u32, g_toks as u32)
                } else {
                    true
                }
            };
            let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                if has_delta_cb {
                    Some(&mut adapter)
                } else {
                    None
                };
            let rep = if let Some(hetero) = engine.as_heterogeneous_mut() {
                let hrep = hetero.run_prompt_turn_multimodal_with_hooks(
                    sys_with_tools.as_deref(),
                    prompt_utf8,
                    images,
                    max_new_tokens,
                    temperature,
                    tainted,
                    &opts,
                    hooks,
                    cb_opt,
                )?;
                let timings = hetero.last_turn_timings();
                let kv_free_pct = hetero.last_kv_free_pct();
                let first_token_logprobs = crate::logprob_capture::build_first_token_logprobs(
                    &hrep.first_token_logits,
                    opts.allowed_token_ids,
                    opts.top_logprobs,
                    hetero.tokenizer(),
                );
                UnifiedTurnReport {
                    prompt_tokens: hrep.prompt_tokens + hrep.vision_tokens_injected,
                    generated_tokens: hrep.generated_tokens,
                    generated_token_ids: hrep.generated_ids,
                    response_text: hrep.response_text,
                    elapsed_ms: (hrep.prefill_ms + hrep.decode_ms).max(0.001),
                    decode_ms: hrep.decode_ms,
                    reflection_turns_used: hrep.reflection_turns,
                    finish_by_stop: hrep.finish_by_stop,
                    cancelled: hrep.cancelled,
                    validated_tool_calls: hrep.validated_tool_calls,
                    timings,
                    kv_free_pct,
                    first_token_logprobs,
                }
            } else {
                engine.run_prompt_turn_multimodal_unified(
                    sys_with_tools.as_deref(),
                    prompt_utf8,
                    images,
                    max_new_tokens,
                    temperature,
                    tainted,
                    &opts,
                    cb_opt,
                )?
            };
            let validated_tools = if matches!(tool_choice, ToolChoicePolicy::None) {
                Vec::new()
            } else if rep.validated_tool_calls.is_empty() && !engine.is_heterogeneous_gpu() {
                validate_tool_calls_in_text(&rep.response_text, tainted).0
            } else {
                rep.validated_tool_calls
            };
            let (reasoning_part, visible_part) = split_thinking_and_content(&rep.response_text);
            let (cleaned_visible, structured_tool_calls) = parse_structured_tool_calls_with_policy(
                &visible_part,
                &tools_defs,
                tool_choice,
            );
            let response_text = if structured_tool_calls.is_empty() {
                rep.response_text
            } else if reasoning_part.is_empty() {
                cleaned_visible
            } else {
                format!("<think>{reasoning_part}</think>{cleaned_visible}")
            };
            let has_legacy_validated = matches!(tool_choice, ToolChoicePolicy::Auto)
                && tools_defs.is_empty()
                && !validated_tools.is_empty();
            let finish_reason = if rep.cancelled {
                BackendFinishReason::Cancelled
            } else if !structured_tool_calls.is_empty() || has_legacy_validated {
                BackendFinishReason::ToolCalls
            } else if rep.finish_by_stop {
                BackendFinishReason::Stop
            } else {
                BackendFinishReason::Length
            };
            Ok(UnifiedTurnOutcome {
                prompt_tokens: rep.prompt_tokens as u32,
                completion_tokens: rep.generated_tokens as u32,
                reflection_turns: rep.reflection_turns_used,
                finish_reason,
                response_text,
                validated_tools,
                structured_tool_calls,
                timings: rep.timings,
                kv_free_pct: rep.kv_free_pct,
                first_token_logprobs: rep.first_token_logprobs,
            })
        }
        DaemonRuntimeSlot::Unloaded { .. } => {
            Err("model is unloaded and no model_dir is configured".to_owned())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_v42_telemetry_json(
    path: &Path,
    fovea_tile_size: u32,
    dmabuf_cuda_supported: bool,
    kv_hub_clients: usize,
    budget: UserIdleBudget,
    plan: &CoupledTierPlan,
    live_vram_free_mib: f64,
    live_vram_total_mib: f64,
    active_vq_chunks: usize,
    tier3_attached: bool,
    tier3_requests_submitted: u64,
    tier3_cache_hits: u64,
) {
    let eff_ssd_active = plan.ssd_tier3_prefetch_active && tier3_attached;
    let eff_lookahead = if eff_ssd_active { plan.ssd_lookahead_layers } else { 0 };
    let payload = format!(
        "{{\"fovea_tile_size\":{},\"fovea_savings_pct\":0.0,\"dmabuf_cuda_supported\":{},\"kv_hub_clients\":{},\"tier3_attached\":{},\"tier3_requests_submitted\":{},\"tier3_cache_hits\":{},\"reserve_pct\":{:.1},\"idle_timeout_secs\":{},\"is_idle_expired\":{},\"target_vram_free_mib\":{:.1},\"live_vram_free_mib\":{:.1},\"live_vram_total_mib\":{:.1},\"active_vq_chunks\":{},\"target_vq_chunks\":{},\"target_ram_slab_reclaim\":{},\"target_ple_budget_mib\":{:.1},\"ssd_tier3_prefetch_active\":{},\"ssd_lookahead_layers\":{},\"cpu_ai_core_pct\":{},\"estimated_speed_ratio\":{:.3}}}",
        fovea_tile_size,
        dmabuf_cuda_supported,
        kv_hub_clients,
        tier3_attached,
        tier3_requests_submitted,
        tier3_cache_hits,
        budget.reserve_pct,
        budget.idle_timeout_secs,
        plan.is_idle_expired,
        plan.target_vram_free_mib,
        live_vram_free_mib,
        live_vram_total_mib,
        active_vq_chunks,
        plan.target_vq_chunks,
        plan.target_ram_slab_reclaim,
        plan.target_ple_budget_mib,
        eff_ssd_active,
        eff_lookahead,
        plan.cpu_ai_core_pct,
        plan.estimated_speed_ratio,
    );
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if fs::write(&tmp_path, &payload).is_ok() {
        if fs::rename(&tmp_path, path).is_err() {
            let _ = fs::write(path, &payload);
            let _ = fs::remove_file(&tmp_path);
        }
    } else {
        let _ = fs::write(path, &payload);
    }
}

/// Run the unified air-gapped resident `daehand` service loop, loading model weights ONCE and
/// servicing cross-process `MAP_SHARED` `SharedIpcRing` requests (legacy `<= 4 KiB` + framed
/// `<= 4 MiB` + true per-token `DHST` streaming), `10 ms` PSI/endocrine ticks, `500 ms` periodic
/// background `PSI`/VRAM/idle reclamation, 2-Stage GPU power FSM, unload-before-load live model
/// hot-swap/unload (`0 B` VRAM leak), and `L3` `1.58-bit` sensory sentinel until `daemon-stop`.
pub fn run_resident_daemon(
    config: &ResidentDaemonConfig,
) -> Result<ResidentDaemonSummary, String> {
    if let Some(parent) = config.ipc_ring_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create IPC ring directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    let headroom_pct = clamp_headroom_pct(config.vram_headroom_pct);
    // Extend systemd startup timeout before loading multi-GB checkpoints.
    let _ = sd_notify_state("EXTEND_TIMEOUT_USEC=240000000");

    let mut slot = load_native_runtime_slot(
        &config.model_dir,
        config.prefer_sim,
        config.max_seq_len,
        headroom_pct,
        config.lm_head_lora_path.as_deref(),
        config.kv_quant_mode,
    )?;

    let mut ipc_ring = SharedIpcRing::create_daemon(&config.ipc_ring_path, config.num_slots)
        .map_err(|e| format!("failed to initialize SharedIpcRing: {e}"))?;
    let sensory_shm = match &config.sensory_ring_path {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!(
                            "failed to create sensory ring directory '{}': {e}",
                            parent.display()
                        )
                    })?;
                }
            }
            Some(SharedSensoryRing::create_or_open(
                p,
                DEFAULT_SENSORY_FRAME_CAPACITY,
            )?)
        }
        None => None,
    };
    let multi_sensory_path = config
        .multi_sensory_ring_path
        .clone()
        .unwrap_or_else(|| derive_multi_sensory_ring_path(&config.ipc_ring_path));
    if let Some(parent) = multi_sensory_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create multi-slot sensory ring directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }
    let multi_sensory_shm = MultiSlotSensoryRing::create_or_open_default(&multi_sensory_path)
        .map_err(|e| {
            format!(
                "failed to initialize MultiSlotSensoryRing '{}': {e}",
                multi_sensory_path.display()
            )
        })?;

    let _ = sd_notify_state("READY=1");

    // Progress-gated `sd_notify("WATCHDOG=1")` supervisor (`4 s` tick, `60 s` long-op stall cap):
    // legitimate multi-minute prefills/generations advance `progress_epoch` continuously while
    // genuine hangs cease pinging after the stall ceiling so `systemd` recovers the service.
    let watchdog = ProgressWatchdog::spawn_default();
    let wd_state = std::sync::Arc::clone(watchdog.state());

    let fallback_dir = if config.model_dir.as_os_str().is_empty() {
        config
            .ipc_ring_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        config.model_dir.clone()
    };
    let mut sleep_coord = build_sleep_coordinator_for_slot(&slot, &fallback_dir)?;
    let mut sentinel = SensorySentinel::new(config.l3_bytes);
    let fovea_selector = FoveaTileSelector::new(FoveaConfig::default());
    let dmabuf_importer = DmabufZeroCopyImporter::new();
    let mut shared_kv_hub = SharedKvHub::new();
    let _ = shared_kv_hub.register_client("daehand-resident");
    let v42_telemetry_path = match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir).join("daehan").join("v42_telemetry.json"),
        _ => PathBuf::from(".tmp").join("daehan").join("v42_telemetry.json"),
    };
    let idle_budget_path = match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir).join("daehan").join("idle_budget.json"),
        _ => PathBuf::from(".tmp").join("daehan").join("idle_budget.json"),
    };
    let mut active_idle_budget = UserIdleBudget::default();
    let mut last_applied_reserve_pct: f64 = active_idle_budget.reserve_pct;
    let mut last_applied_idle_timeout_secs: u64 = active_idle_budget.idle_timeout_secs;
    let mut last_idle_expired = false;
    let mut coupled_plan_initialized = false;
    let mut last_coupled_plan = compute_coupled_idle_tier_plan(
        active_idle_budget,
        CoupledTierInput {
            vram_total_mib: 0.0,
            current_vram_free_mib: 0.0,
            current_vq_chunks: 0,
            max_vq_chunks: 0,
            max_ple_mib: 0.0,
            is_idle_expired: false,
        },
    );
    last_coupled_plan.cpu_ai_core_pct = ArbiterConfig::default().base_cpu_ai_core_pct;
    let mut last_live_vram_free_mib: f64 = 0.0;
    let mut last_live_vram_total_mib: f64 = 0.0;
    let mut last_active_vq_chunks: usize = 0;
    let mut last_tier3_attached = false;
    let mut last_tier3_requests_submitted: u64 = 0;
    let mut last_tier3_cache_hits: u64 = 0;
    let mut v42_telemetry_published = false;
    let mut queues = LyapunovDeficitQueues::default();
    let mut resource_arbiter = ResourceArbiter::new(ArbiterConfig::default());
    let arbiter_policy_override: Option<ArbiterPolicyOverride> = config
        .arbiter_policy_path
        .as_deref()
        .and_then(|p| match load_arbiter_policy_file(p) {
            Ok(ov) => Some(ov),
            Err(err) => {
                eprintln!("daehand warn: failed to load arbiter policy '{}': {err}", p.display());
                None
            }
        });
    if arbiter_policy_override.is_some() {
        resource_arbiter.set_policy_override(arbiter_policy_override);
    }
    let mut arbiter_shm_writer = match ArbiterShmWriter::open(config.arbiter_shm_path.as_deref()) {
        Ok(w) => Some(w),
        Err(err) => {
            eprintln!("daehand warn: arbiter shm writer unavailable: {err}");
            None
        }
    };
    let mut arbiter_lease = ArbiterLeaseGuard::new();
    arbiter_lease.user_pinned = config.arbiter_pinned;
    let mut baseline_vram_free_mib = 0.0f64;
    let mut last_arbiter_evicted_chunks = 0usize;
    let reclaim_policy = BackgroundReclaimPolicy {
        idle_reclaim_after_secs: config.idle_reclaim_secs as f64,
        ..BackgroundReclaimPolicy::default()
    };

    let mut ipc_frame_state = BoundedIpcFrameState::default_bounded();

    let mut last_sensory_seq = 0u64;
    let mut requests_served = 0u64;
    let mut gate_actions_dispatched = 0u64;
    let mut gate_rollbacks_triggered = 0u64;
    let mut gate_challenges_issued = 0u64;
    let mut reclaim_events = 0u64;
    let mut already_idle_reclaimed = false;
    let mut sensory_killed = false;
    let mut prev_psi = read_live_linux_psi();
    let mut prev_tick_requests = 0u64;
    let mut prev_tick_hot_evals = 0u64;
    let mut prev_tick_cold_evals = 0u64;
    let mut prev_tick_tbw_bytes = sleep_coord.tbw_guard().bytes_written_today();
    let mut last_cpu_psi_pct = 0.0f64;
    let mut last_mem_psi_pct = 0.0f64;
    let mut last_vram_util = 0.0f64;
    let mut last_endocrine_clamped = false;
    let mut power_fsm_telemetry = IdlePowerFsmTelemetry::default();
    let start_time = Instant::now();
    let mut last_activity = Instant::now();
    let mut last_tick = Instant::now();
    let mut last_reclaim_check = Instant::now();
    let mut last_watchdog = Instant::now();
    let mut stop_requested = false;

    while !stop_requested {
        let now = Instant::now();
        let uptime_ms = now.duration_since(start_time).as_millis() as u64;
        ipc_ring.update_daemon_heartbeat(uptime_ms);
        wd_state.record_loop_beat();

        // 1. 10 ms PSI + 4-Queue Lyapunov endocrine tick + 2-Stage GPU Sleep Power FSM
        if now.duration_since(last_tick) >= Duration::from_millis(10) {
            let dt_us = now.duration_since(last_tick).as_micros().max(1) as u64;
            last_tick = now;

            if now.duration_since(last_watchdog) >= Duration::from_secs(5) {
                last_watchdog = now;
                let _ = sd_notify_state("WATCHDOG=1");
            }

            let cur_psi = read_live_linux_psi();
            let (cpu_psi_pct, mem_psi_pct) = compute_psi_delta_pct(prev_psi, cur_psi, dt_us);
            if cur_psi.is_some() {
                prev_psi = cur_psi;
            }

            let (gpu_loaded, vram_free_mib, vram_total_mib, cur_hot_evals, cur_cold_evals) =
                match &mut slot {
                    DaemonRuntimeSlot::Loaded { engine, .. } => {
                        if let Some(hetero) = engine.as_heterogeneous_mut() {
                            let (tot, free, _) = hetero.query_effective_free_vram_mib();
                            (
                                true,
                                free,
                                tot,
                                hetero.total_hot_expert_evals(),
                                hetero.total_cold_expert_evals(),
                            )
                        } else {
                            let (free, tot) = engine.query_vram_free_and_total_mib();
                            (
                                true,
                                free,
                                tot,
                                engine.total_hot_expert_evals(),
                                engine.total_cold_expert_evals(),
                            )
                        }
                    }
                    DaemonRuntimeSlot::Unloaded { .. } => (false, 0.0, 0.0, 0, 0),
                };
            let (mem_total_mib, mem_available_mib) = read_host_meminfo_mib();
            let cur_tbw_bytes = sleep_coord.tbw_guard().bytes_written_today();
            let delta_requests = requests_served.saturating_sub(prev_tick_requests);
            let delta_hot_evals = cur_hot_evals.saturating_sub(prev_tick_hot_evals);
            let delta_cold_evals = cur_cold_evals.saturating_sub(prev_tick_cold_evals);
            let tbw_bytes_written_delta = cur_tbw_bytes.saturating_sub(prev_tick_tbw_bytes);
            prev_tick_requests = requests_served;
            prev_tick_hot_evals = cur_hot_evals;
            prev_tick_cold_evals = cur_cold_evals;
            prev_tick_tbw_bytes = cur_tbw_bytes;

            let tick_out = step_live_endocrine_tick(
                &mut queues,
                &EndocrineLiveSample {
                    cpu_psi_pct,
                    mem_psi_pct,
                    vram_free_mib,
                    vram_total_mib,
                    gpu_loaded,
                    mem_available_mib,
                    mem_total_mib,
                    dt_us,
                    delta_requests,
                    delta_hot_evals,
                    delta_cold_evals,
                    tbw_bytes_written_delta,
                    tbw_bytes_written_today: cur_tbw_bytes,
                    tbw_daily_budget_bytes: MAX_DAILY_NVME_WRITE_BYTES,
                },
            );
            last_cpu_psi_pct = tick_out.cpu_psi_pct;
            last_mem_psi_pct = tick_out.mem_psi_pct;
            last_vram_util = tick_out.vram_util;
            last_endocrine_clamped = tick_out.clamped;
            let action = tick_out.action;
            let tau_ret = action.tau_ret.clamp(0.05, 0.95);

            // Step v4.2 3-tier causal ResourceArbiter and publish 64-byte DHARB001 SHM frame.
            // Measure recoverable VRAM (`free + elastic_vq_chunks * 64 MiB`) so DAEHAN's own
            // reserve-dial shrink/restore transitions NEVER masquerade as external contention.
            if let DaemonRuntimeSlot::Loaded { ref engine, .. } = slot {
                if let Some(hetero) = engine.as_heterogeneous() {
                    last_active_vq_chunks = hetero.vq_cache_active_chunks();
                    last_tier3_attached = hetero.tier3_prefetcher().is_some();
                    if let Some(pf) = hetero.tier3_prefetcher() {
                        let t = pf.telemetry();
                        last_tier3_requests_submitted = t.requests_submitted;
                        last_tier3_cache_hits = t.cache_hits;
                    }
                }
            }
            let recoverable_vram_free_mib = if gpu_loaded {
                vram_free_mib + (last_active_vq_chunks as f64) * 64.0
            } else {
                0.0
            };
            if gpu_loaded && baseline_vram_free_mib <= 0.0 {
                baseline_vram_free_mib = recoverable_vram_free_mib;
            }
            let external_vram_delta_mib = if gpu_loaded && baseline_vram_free_mib > 0.0 {
                (baseline_vram_free_mib - recoverable_vram_free_mib).max(0.0)
            } else {
                0.0
            };
            if gpu_loaded && recoverable_vram_free_mib > baseline_vram_free_mib {
                baseline_vram_free_mib = recoverable_vram_free_mib;
            }
            let current_resident_chunks = if gpu_loaded && vram_total_mib > vram_free_mib {
                (((vram_total_mib - vram_free_mib) / 64.0).floor() as usize).max(1)
            } else {
                0
            };
            let now_mono_ms = now.duration_since(start_time).as_millis() as u64;
            let active_turn_recently = now.duration_since(last_activity).as_millis() < 250;
            if active_turn_recently {
                let mut refreshed = ArbiterLeaseGuard::for_turn(
                    arbiter_lease.lease_token.wrapping_add(1).max(1),
                    now_mono_ms,
                    1_000,
                );
                refreshed.user_pinned = arbiter_lease.user_pinned;
                refreshed.rt_robot_active = arbiter_lease.rt_robot_active;
                arbiter_lease = refreshed;
            }
            let (arb_dec, mut arb_frame) = step_arbiter_tick(
                &mut resource_arbiter,
                &EndocrineLiveSample {
                    cpu_psi_pct,
                    mem_psi_pct,
                    vram_free_mib,
                    vram_total_mib,
                    gpu_loaded,
                    mem_available_mib,
                    mem_total_mib,
                    dt_us,
                    delta_requests,
                    delta_hot_evals,
                    delta_cold_evals,
                    tbw_bytes_written_delta,
                    tbw_bytes_written_today: cur_tbw_bytes,
                    tbw_daily_budget_bytes: MAX_DAILY_NVME_WRITE_BYTES,
                },
                &tick_out,
                &arbiter_lease,
                &ArbiterTickContext {
                    now_mono_ms,
                    seat0_human_active: false,
                    external_vram_delta_mib,
                    thermal_pressure: (cpu_psi_pct / 100.0).clamp(0.0, 1.0),
                    current_resident_chunks,
                    current_evicted_chunks: last_arbiter_evicted_chunks,
                    power_state: power_fsm_telemetry.current_state,
                },
                None,
                None,
            );
            if coupled_plan_initialized
                && (active_idle_budget.reserve_pct > MIN_USER_RESERVE_PCT || last_idle_expired)
                && (arb_frame.flags
                    & (FLAG_HARD_FLOOR | FLAG_LEASE_PINNED | FLAG_RT_ROBOT_ACTIVE))
                    == 0
            {
                arb_frame.cpu_ai_core_pct =
                    arb_frame.cpu_ai_core_pct.min(last_coupled_plan.cpu_ai_core_pct);
            }
            if let Some(ref mut writer) = arbiter_shm_writer {
                let _ = writer.write_frame(&arb_frame);
            }
            let damped_evict = daehan_cortex_gpu::hot_kernels::compute_damped_evict_count(
                arb_dec.vram_target_delta_chunks,
                current_resident_chunks,
                4,
            );
            if damped_evict > 0 {
                if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                    if let Some(hetero) = engine.as_heterogeneous_mut() {
                        let _ = hetero.reclaim_memory_now();
                    }
                }
                last_arbiter_evicted_chunks =
                    last_arbiter_evicted_chunks.saturating_add(damped_evict);
            }
            if gpu_loaded {
                last_live_vram_free_mib = vram_free_mib;
                last_live_vram_total_mib = vram_total_mib;
            }
            if !v42_telemetry_published || delta_requests > 0 {
                v42_telemetry_published = true;
                let kv_tel = shared_kv_hub.telemetry();
                let fovea_cfg = fovea_selector.config();
                write_v42_telemetry_json(
                    &v42_telemetry_path,
                    fovea_cfg.tile_size,
                    dmabuf_importer.supports_zero_copy(),
                    kv_tel.registered_clients,
                    active_idle_budget,
                    &last_coupled_plan,
                    last_live_vram_free_mib,
                    last_live_vram_total_mib,
                    last_active_vq_chunks,
                    last_tier3_attached,
                    last_tier3_requests_submitted,
                    last_tier3_cache_hits,
                );
            }

            let idle_sec = now.duration_since(last_activity).as_secs_f64();
            if idle_sec >= 0.05 {
                if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                    if let Some(hetero) = engine.as_heterogeneous_mut() {
                        let pwr_res = hetero.evaluate_idle_power_fsm(
                            idle_sec,
                            config.scanout_active,
                            config.idle_deepsleep_sec,
                        );
                        if let Some(log_line) = power_fsm_telemetry.record_transition(pwr_res) {
                            eprintln!("{log_line}");
                        }
                        if action.sleep_flush_ok == 1 && sleep_coord.queued_episodes() > 0 {
                            if let Err(err) = sleep_coord.consolidate_queued_episodes_checked(
                                ProviderOrigin::LocalAirGapped,
                                TaintLevel::Clean,
                                hetero,
                                Some(&action),
                                false,
                                None,
                            ) {
                                eprintln!("daehand warn: idle sleep consolidation skipped: {err}");
                            }
                        }
                    }
                }
            }
            let _ = ipc_ring.reap_stuck_slots(now.duration_since(start_time).as_nanos() as u64);

            // Propagate external kill-switch from co-located MultiSlotSensoryRing
            if multi_sensory_shm.is_kill_switch_engaged() && !sentinel.is_killed() {
                sentinel.engage_kill_switch();
                sensory_killed = true;
                if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                    if let Some(hetero) = engine.as_heterogeneous_mut() {
                        hetero.engage_sensory_kill_switch();
                    }
                }
                if let Some(ref sring) = sensory_shm {
                    sring.engage_kill_switch();
                }
                ipc_ring.set_sensory_killed(true);
            }

            // Poll volatile SharedSensoryRing through L3 1.58-bit Ternary Sentinel
            if let Some(ref sring) = sensory_shm {
                if sring.is_killed() && !sentinel.is_killed() {
                    sentinel.engage_kill_switch();
                    sensory_killed = true;
                    if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                        if let Some(hetero) = engine.as_heterogeneous_mut() {
                            hetero.engage_sensory_kill_switch();
                        }
                    }
                    ipc_ring.set_sensory_killed(true);
                } else if let Ok(Some((seq, frame))) = sring.read_latest_frame(last_sensory_seq) {
                    last_sensory_seq = seq;
                    if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                        if let Some(hetero) = engine.as_heterogeneous_mut() {
                            let num_layers = hetero.header().num_layers as usize;
                            let decision = sentinel.evaluate_frame(
                                &frame.data,
                                frame.width,
                                frame.height,
                                tau_ret,
                                None,
                                hetero.lookahead_policy(),
                                num_layers,
                            );
                            if let SentinelDecision::WakeSurprise { .. } = decision {
                                last_activity = Instant::now();
                                already_idle_reclaimed = false;
                                if let Some(warn_line) =
                                    power_fsm_telemetry.record_wake_p0(hetero.wake_p0_if_needed())
                                {
                                    eprintln!("{warn_line}");
                                }
                                if hetero.has_vision_encoder() {
                                    let _ = hetero.run_multimodal_prompt_turn(
                                        None,
                                        "Describe the salient visual change.",
                                        Some(&frame),
                                        8,
                                        0.0,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Clause 13: Periodic 500 ms pressure-gated PSI / MemAvailable / VRAM / Idle reclamation
        //    + stale IPC frame state TTL eviction (preserves warm GPU VQ & PLE caches across
        //    `180 s+` idle pauses whenever VRAM >= max(12%, 768 MiB) and host RAM are healthy).
        if now.duration_since(last_reclaim_check) >= Duration::from_millis(500) {
            last_reclaim_check = now;
            let _ = ipc_frame_state.evict_expired(now);
            let idle_secs = now.duration_since(last_activity).as_secs_f64();

            // Poll runtime coupled user idle/reserve dial file (`idle_budget.json`) directly
            // to avoid coarse tmpfs mtime collisions on rapid slider updates.
            if let Ok(raw) = fs::read_to_string(&idle_budget_path) {
                if let Ok(parsed) = parse_user_idle_budget_json(&raw) {
                    active_idle_budget = parsed;
                }
            }
            let is_idle_expired = idle_secs >= active_idle_budget.idle_timeout_secs as f64;
            let dial_changed = !coupled_plan_initialized
                || (active_idle_budget.reserve_pct - last_applied_reserve_pct).abs() > 1e-6
                || active_idle_budget.idle_timeout_secs != last_applied_idle_timeout_secs
                || is_idle_expired != last_idle_expired;
            if dial_changed {
                if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                    if let Some(hetero) = engine.as_heterogeneous_mut() {
                        let input = hetero.coupled_tier_input(is_idle_expired);
                        let vq_before = input.current_vq_chunks;
                        let plan = compute_coupled_idle_tier_plan(active_idle_budget, input);
                        match hetero.apply_coupled_tier_plan(&plan) {
                            Ok(rep) => {
                                eprintln!(
                                    "daehand idle-dial: reserve={:.1}% expired={} vq={}->{}/{} vram_free={:.0}MiB ple={:.0}MiB ssd_tier3={} speed_est={:.2}",
                                    plan.effective_reserve_pct,
                                    plan.is_idle_expired,
                                    vq_before,
                                    rep.active_vq_chunks,
                                    input.max_vq_chunks,
                                    rep.vram_free_mib,
                                    plan.target_ple_budget_mib,
                                    rep.ssd_tier3_active,
                                    plan.estimated_speed_ratio,
                                );
                                last_applied_reserve_pct = active_idle_budget.reserve_pct;
                                last_applied_idle_timeout_secs =
                                    active_idle_budget.idle_timeout_secs;
                                last_idle_expired = is_idle_expired;
                                coupled_plan_initialized = true;
                                last_coupled_plan = plan;
                                last_live_vram_free_mib = rep.vram_free_mib;
                                last_live_vram_total_mib = rep.vram_total_mib;
                                last_active_vq_chunks = rep.active_vq_chunks;
                                last_tier3_attached = rep.ssd_tier3_attached;
                                baseline_vram_free_mib =
                                    rep.vram_free_mib + (rep.active_vq_chunks as f64) * 64.0;
                                let kv_tel = shared_kv_hub.telemetry();
                                write_v42_telemetry_json(
                                    &v42_telemetry_path,
                                    fovea_selector.config().tile_size,
                                    dmabuf_importer.supports_zero_copy(),
                                    kv_tel.registered_clients,
                                    active_idle_budget,
                                    &last_coupled_plan,
                                    last_live_vram_free_mib,
                                    last_live_vram_total_mib,
                                    last_active_vq_chunks,
                                    last_tier3_attached,
                                    last_tier3_requests_submitted,
                                    last_tier3_cache_hits,
                                );
                                v42_telemetry_published = true;
                            }
                            Err(err) => {
                                eprintln!("daehand warn: apply_coupled_tier_plan failed: {err}");
                            }
                        }
                    }
                }
            }

            let coupled_dial_managing =
                active_idle_budget.reserve_pct > MIN_USER_RESERVE_PCT || is_idle_expired;
            match slot {
                DaemonRuntimeSlot::Loaded { ref mut engine, .. } => {
                    if let Some(hetero) = engine.as_heterogeneous_mut() {
                        let dec =
                            hetero.evaluate_resident_background_reclaim(&reclaim_policy, idle_secs, 0);
                        let is_idle_slab = dec.reason == "idle_slab_reclaim";
                        let is_emergency_ram = matches!(
                            dec.reason,
                            "non_finite_telemetry_fail_closed"
                                | "psi_critical_clamp"
                                | "host_ram_and_vram_pressure"
                                | "host_ram_psi_or_low_memavailable"
                        );
                        let should_run = if coupled_dial_managing {
                            is_emergency_ram
                        } else {
                            dec.release_vram_chunks
                                || (dec.reason != "healthy_steady_state"
                                    && (!is_idle_slab || !already_idle_reclaimed))
                        };
                        if should_run {
                            let rep_res = if is_idle_slab {
                                hetero.reclaim_cold_slab_pages()
                            } else {
                                hetero.apply_background_reclaim(&dec)
                            };
                            if let Ok(rep) = rep_res {
                                if rep.triggered {
                                    reclaim_events = reclaim_events.saturating_add(1);
                                    if is_idle_slab {
                                        already_idle_reclaimed = true;
                                    }
                                }
                            }
                        }
                    } else {
                        let psi_mem = read_live_linux_psi().map_or(0.0, |(_, m)| m.some_avg10);
                        let (mem_total_mib, mem_available_mib) = read_host_meminfo_mib();
                        let sig = ReclaimSignals {
                            psi_mem_some_avg10: psi_mem,
                            mem_available_mib,
                            mem_total_mib,
                            vram_free_mib: 0.0,
                            vram_total_mib: 0.0,
                            idle_secs,
                            headroom_pct,
                        };
                        let dec = evaluate_resident_idle_reclaim(&reclaim_policy, &sig, 0, 0);
                        let is_idle_slab = dec.reason == "idle_slab_reclaim";
                        let should_run = dec.reason != "healthy_steady_state"
                            && (!is_idle_slab || !already_idle_reclaimed);
                        if should_run {
                            if let Ok(rep) = engine.apply_background_reclaim(&dec) {
                                if rep.triggered {
                                    reclaim_events = reclaim_events.saturating_add(1);
                                    if is_idle_slab {
                                        already_idle_reclaimed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                DaemonRuntimeSlot::Unloaded { .. } => {}
            }
        }

        // 3. Service incoming MAP_SHARED IPC request (`DHPR`, `DHCT`, or framed `DHFR`)
        match ipc_ring.daemon_try_consume_next() {
            Ok(Some(msg)) => {
                let _op_guard = wd_state.enter_long_op();
                let magic = peek_ipc_magic(&msg.payload).ok();
                // Do not reset idle activity timer on passive ReclaimMemoryNow / Ping / UnloadModel.
                let resets_idle = match magic {
                    Some(m) if m == IPC_PROMPT_MAGIC || m == IPC_FRAME_MAGIC => true,
                    Some(m) if m == IPC_CONTROL_MAGIC => {
                        IpcControlPacket::decode_from(&msg.payload).is_ok_and(|c| {
                            matches!(
                                c.op,
                                IpcControlOp::MultimodalInfer
                                    | IpcControlOp::HotSwapModel
                                    | IpcControlOp::EmbedLatentSubgoal
                            )
                        })
                    }
                    _ => false,
                };
                if resets_idle {
                    last_activity = Instant::now();
                    already_idle_reclaimed = false;
                    if last_idle_expired {
                        last_idle_expired = false;
                        last_coupled_plan.is_idle_expired = false;
                    }
                    if power_fsm_telemetry.p0_kick_armed {
                        if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                            if let Some(hetero) = engine.as_heterogeneous_mut() {
                                if let Some(warn_line) =
                                    power_fsm_telemetry.record_wake_p0(hetero.wake_p0_if_needed())
                                {
                                    eprintln!("{warn_line}");
                                }
                            }
                        }
                    }
                }

                // ---- Branch A: Framed Large IPC (`DHFR`, <= 4 MiB) & Streaming (`DHST`) ----
                if magic == Some(IPC_FRAME_MAGIC) {
                    let key_cid = msg.client_id;
                    let mut published_already = false;
                    let resp_wire_res: Result<Vec<u8>, String> =
                        match IpcFramePacket::decode_from(&msg.payload) {
                            Ok(frame) => match frame.header.kind {
                                IpcFrameKind::Control if frame.payload == b"NEXT" => {
                                    let k = (key_cid, frame.header.msg_id);
                                    if let Some(next_wire) =
                                        ipc_frame_state.pop_pending_response(k, Instant::now())
                                    {
                                        Ok(next_wire)
                                    } else {
                                        encode_response_packet_safe(&truncated_error_response(
                                            frame.header.msg_id,
                                            false,
                                            "ERROR: unknown or expired framed response msg_id",
                                        ))
                                    }
                                }
                                IpcFrameKind::Prompt => {
                                    let k = (key_cid, frame.header.msg_id);
                                    match ipc_frame_state.push_prompt_frame(k, &frame, Instant::now())
                                    {
                                        Ok(None) => encode_response_packet_safe(
                                            &IpcResponsePacket {
                                                request_id: frame.header.msg_id,
                                                tokens_generated: 0,
                                                reflection_turns: 0,
                                                tainted: false,
                                                text_utf8: "FRAME_ACK".to_owned(),
                                                tool_call_cmd: None,
                                            },
                                        ),
                                        Ok(Some(raw)) => match IpcLargePromptPayload::decode_bytes(
                                            &raw,
                                        ) {
                                            Ok(large) => {
                                                // ENG-18: Fail closed on invalid `max_new_tokens == 0`
                                                // or `top_p_milli` outside `1..=1000`.
                                                let parsed_tool_choice =
                                                    decode_tool_choice_ipc(&large.tool_choice_utf8);
                                                let validation_err: Option<String> =
                                                    if large.max_new_tokens == 0 {
                                                        Some(
                                                            "max_new_tokens must be >= 1"
                                                                .to_owned(),
                                                        )
                                                    } else if large.top_p_milli == 0
                                                        || large.top_p_milli > 1000
                                                    {
                                                        Some(format!(
                                                            "top_p_milli ({}) must be in 1..=1000",
                                                            large.top_p_milli
                                                        ))
                                                    } else if let Err(ref tc_err) =
                                                        parsed_tool_choice
                                                    {
                                                        Some(tc_err.clone())
                                                    } else {
                                                        None
                                                    };
                                                let tool_choice_policy = parsed_tool_choice
                                                    .unwrap_or(ToolChoicePolicy::Auto);
                                                let system_opt = if large.system_utf8.is_empty() {
                                                    None
                                                } else {
                                                    Some(large.system_utf8.as_str())
                                                };
                                                let temp =
                                                    f32::from(large.temperature_milli) / 1000.0;
                                                let top_p = f32::from(large.top_p_milli) / 1000.0;
                                                let slot_images_res: Result<Vec<RgbImage>, String> =
                                                    if let Some(verr) = validation_err {
                                                        Err(verr)
                                                    } else if large.sensory_slots.is_empty() {
                                                        Ok(Vec::new())
                                                    } else {
                                                        let is_killed_now = sensory_killed
                                                            || sentinel.is_killed()
                                                            || multi_sensory_shm
                                                                .is_kill_switch_engaged()
                                                            || matches!(
                                                                &slot,
                                                                DaemonRuntimeSlot::Loaded { engine, .. }
                                                                    if engine
                                                                        .as_heterogeneous()
                                                                        .is_some_and(|h| h.sensory_ring().is_killed())
                                                            );
                                                        if is_killed_now {
                                                            sensory_killed = true;
                                                            Err("sensory kill-switch is engaged; multimodal sensory_slots blocked".to_owned())
                                                        } else {
                                                            multi_sensory_shm
                                                                .read_rgb_images_for_slots(
                                                                    &large.sensory_slots,
                                                                )
                                                                .map_err(|e| {
                                                                    format!(
                                                                        "multi-slot sensory read failed: {e}"
                                                                    )
                                                                })
                                                        }
                                                    };
                                                if large.stream {
                                                    // True per-token DHST streaming over paired slot!
                                                    let mut stream_ep = msg.epoch;
                                                    let mut chunk_seq = 0u32;
                                                    let mut client_cancelled = false;
                                                    let req_id = large.request_id;
                                                    let ipc_ring_ref = &ipc_ring;
                                                    let wd_prog_fn = || {
                                                        let _ = wd_state.record_progress();
                                                    };
                                                    let is_cancelled_fn = || -> bool {
                                                        ipc_ring_ref
                                                            .is_slot_cancelled(
                                                                msg.slot_idx,
                                                                msg.epoch,
                                                            )
                                                            .unwrap_or(false)
                                                            || ipc_ring_ref.shutdown_requested()
                                                            || (msg.client_pid != 0
                                                                && !is_ipc_client_pid_alive(
                                                                    msg.client_pid,
                                                                    msg.pid_start_ticks,
                                                                ))
                                                    };
                                                    let turn_hooks = TurnExecutionHooks {
                                                        is_cancelled: Some(&is_cancelled_fn),
                                                        on_progress: Some(&wd_prog_fn),
                                                    };
                                                    let mut on_delta =
                                                        |tok_id: Option<u32>,
                                                         delta: &str,
                                                         p_toks: u32,
                                                         g_toks: u32|
                                                         -> bool {
                                                            let _ = wd_state.record_progress();
                                                            if delta.is_empty() {
                                                                return !is_cancelled_fn();
                                                            }
                                                            // Split very large deltas to stay <= IPC_STREAM_DELTA_MAX_BYTES.
                                                            let mut start = 0usize;
                                                            while start < delta.len() {
                                                                let mut end = (start
                                                                    + IPC_STREAM_DELTA_MAX_BYTES)
                                                                    .min(delta.len());
                                                                while end > start
                                                                    && !delta.is_char_boundary(end)
                                                                {
                                                                    end -= 1;
                                                                }
                                                                let piece = &delta[start..end];
                                                                let dpkt = IpcStreamDeltaPacket {
                                                                    request_id: req_id,
                                                                    chunk_seq,
                                                                    token_id: tok_id,
                                                                    is_final: false,
                                                                    finish_reason_code: 0,
                                                                    prompt_tokens: p_toks,
                                                                    completion_tokens: g_toks,
                                                                    text_delta: piece.to_owned(),
                                                                };
                                                                chunk_seq =
                                                                    chunk_seq.saturating_add(1);
                                                                let Ok(wire) =
                                                                    encode_stream_delta_packet(
                                                                        &dpkt,
                                                                    )
                                                                else {
                                                                    client_cancelled = true;
                                                                    return false;
                                                                };
                                                                match ipc_ring_ref
                                                                    .daemon_publish_stream_chunk(
                                                                        msg.slot_idx,
                                                                        &mut stream_ep,
                                                                        &wire,
                                                                        Duration::from_secs(5),
                                                                    ) {
                                                                    Ok(true) => {}
                                                                    _ => {
                                                                        client_cancelled = true;
                                                                        return false;
                                                                    }
                                                                }
                                                                start = end;
                                                            }
                                                            true
                                                        };

                                                    let turn_res = slot_images_res.and_then(|imgs| {
                                                        run_unified_turn(
                                                            &mut slot,
                                                            config,
                                                            headroom_pct,
                                                            system_opt,
                                                            &large.prompt_utf8,
                                                            &imgs,
                                                            large.max_new_tokens as usize,
                                                            temp,
                                                            top_p,
                                                            &large.stop_sequences,
                                                            &large.tools_json,
                                                            &tool_choice_policy,
                                                            large.seed,
                                                            large.enable_thinking,
                                                            large.tainted,
                                                            large.top_logprobs,
                                                            &large.allowed_token_ids,
                                                            if large.gbnf_grammar_utf8.is_empty() {
                                                                None
                                                            } else {
                                                                Some(large.gbnf_grammar_utf8.as_str())
                                                            },
                                                            turn_hooks,
                                                            Some(&mut on_delta),
                                                        )
                                                    });
                                                    published_already = true;
                                                    match turn_res {
                                                        Ok(out) => {
                                                            requests_served += 1;
                                                            let cancelled = client_cancelled
                                                                || out.finish_reason
                                                                    == BackendFinishReason::Cancelled;
                                                            if !cancelled {
                                                                let post =
                                                                    finalize_turn_gate_and_sleep_anchors(
                                                                        &slot,
                                                                        config
                                                                            .gate_agent_sock
                                                                            .as_deref(),
                                                                        &mut sleep_coord,
                                                                        &mut gate_actions_dispatched,
                                                                        &mut gate_rollbacks_triggered,
                                                                        &mut gate_challenges_issued,
                                                                        large.request_id,
                                                                        large.tainted,
                                                                        &out.response_text,
                                                                        &out.validated_tools,
                                                                    );
                                                                let final_meta = if post
                                                                    .metadata_lines
                                                                    .is_empty()
                                                                {
                                                                    String::new()
                                                                } else {
                                                                    truncate_utf8_bytes(
                                                                        &format!(
                                                                            "\n{}",
                                                                            post.metadata_lines
                                                                                .join("\n")
                                                                        ),
                                                                        IPC_STREAM_DELTA_MAX_BYTES,
                                                                    )
                                                                };
                                                                let final_pkt =
                                                                    IpcStreamDeltaPacket {
                                                                        request_id: req_id,
                                                                        chunk_seq,
                                                                        token_id: None,
                                                                        is_final: true,
                                                                        finish_reason_code:
                                                                            finish_reason_to_code(
                                                                                out.finish_reason,
                                                                            ),
                                                                        prompt_tokens: out
                                                                            .prompt_tokens,
                                                                        completion_tokens: out
                                                                            .completion_tokens,
                                                                        text_delta: final_meta,
                                                                    };
                                                                match encode_stream_delta_packet(
                                                                    &final_pkt,
                                                                ) {
                                                                    Ok(wire) => {
                                                                        if let Err(e) = ipc_ring
                                                                            .daemon_publish_final_stream_chunk(
                                                                                msg.slot_idx,
                                                                                msg.epoch,
                                                                                stream_ep,
                                                                                &wire,
                                                                            )
                                                                        {
                                                                            eprintln!("daehand warn: publish final DHST failed (req={req_id}): {e}");
                                                                            let _ = ipc_ring
                                                                                .daemon_recycle_req_slot(
                                                                                    msg.slot_idx,
                                                                                    msg.epoch,
                                                                                );
                                                                        }
                                                                    }
                                                                    Err(e) => {
                                                                        eprintln!("daehand warn: encode final DHST failed (req={req_id}): {e}");
                                                                        let _ = ipc_ring
                                                                            .daemon_recycle_req_slot(
                                                                                msg.slot_idx,
                                                                                msg.epoch,
                                                                            );
                                                                    }
                                                                }
                                                            } else {
                                                                let _ = ipc_ring
                                                                    .daemon_recycle_req_slot(
                                                                        msg.slot_idx,
                                                                        msg.epoch,
                                                                    );
                                                            }
                                                        }
                                                        Err(err) => {
                                                            if !client_cancelled {
                                                                let err_pkt =
                                                                    IpcStreamDeltaPacket::new_error(
                                                                        req_id,
                                                                        chunk_seq,
                                                                        truncate_utf8_bytes(
                                                                            &format!(
                                                                                "ERROR: {err}"
                                                                            ),
                                                                            IPC_STREAM_DELTA_MAX_BYTES,
                                                                        ),
                                                                    );
                                                                match encode_stream_delta_packet(
                                                                    &err_pkt,
                                                                ) {
                                                                    Ok(wire) => {
                                                                        if let Err(e) = ipc_ring
                                                                            .daemon_publish_final_stream_chunk(
                                                                                msg.slot_idx,
                                                                                msg.epoch,
                                                                                stream_ep,
                                                                                &wire,
                                                                            )
                                                                        {
                                                                            eprintln!("daehand warn: publish err DHST failed (req={req_id}): {e}");
                                                                            let _ = ipc_ring
                                                                                .daemon_recycle_req_slot(
                                                                                    msg.slot_idx,
                                                                                    msg.epoch,
                                                                                );
                                                                        }
                                                                    }
                                                                    Err(e) => {
                                                                        eprintln!("daehand warn: encode err DHST failed (req={req_id}): {e}");
                                                                        let _ = ipc_ring
                                                                            .daemon_recycle_req_slot(
                                                                                msg.slot_idx,
                                                                                msg.epoch,
                                                                            );
                                                                    }
                                                                }
                                                            } else {
                                                                let _ = ipc_ring
                                                                    .daemon_recycle_req_slot(
                                                                        msg.slot_idx,
                                                                        msg.epoch,
                                                                    );
                                                            }
                                                        }
                                                    }
                                                    Ok(Vec::new())
                                                } else {
                                                    // Non-streaming framed large prompt -> framed large response!
                                                    let wd_prog_fn = || {
                                                        let _ = wd_state.record_progress();
                                                    };
                                                    let is_cancelled_fn = || -> bool {
                                                        ipc_ring
                                                            .is_slot_cancelled(
                                                                msg.slot_idx,
                                                                msg.epoch,
                                                            )
                                                            .unwrap_or(false)
                                                            || ipc_ring.shutdown_requested()
                                                            || (msg.client_pid != 0
                                                                && !is_ipc_client_pid_alive(
                                                                    msg.client_pid,
                                                                    msg.pid_start_ticks,
                                                                ))
                                                    };
                                                    let turn_hooks = TurnExecutionHooks {
                                                        is_cancelled: Some(&is_cancelled_fn),
                                                        on_progress: Some(&wd_prog_fn),
                                                    };
                                                    let large_resp = match slot_images_res.and_then(|imgs| {
                                                        run_unified_turn(
                                                            &mut slot,
                                                            config,
                                                            headroom_pct,
                                                            system_opt,
                                                            &large.prompt_utf8,
                                                            &imgs,
                                                            large.max_new_tokens as usize,
                                                            temp,
                                                            top_p,
                                                            &large.stop_sequences,
                                                            &large.tools_json,
                                                            &tool_choice_policy,
                                                            large.seed,
                                                            large.enable_thinking,
                                                            large.tainted,
                                                            large.top_logprobs,
                                                            &large.allowed_token_ids,
                                                            if large.gbnf_grammar_utf8.is_empty() {
                                                                None
                                                            } else {
                                                                Some(large.gbnf_grammar_utf8.as_str())
                                                            },
                                                            turn_hooks,
                                                            None,
                                                        )
                                                    }) {
                                                        Ok(out) => {
                                                            requests_served += 1;
                                                            let mut response_text =
                                                                out.response_text;
                                                            let post =
                                                                finalize_turn_gate_and_sleep_anchors(
                                                                    &slot,
                                                                    config
                                                                        .gate_agent_sock
                                                                        .as_deref(),
                                                                    &mut sleep_coord,
                                                                    &mut gate_actions_dispatched,
                                                                    &mut gate_rollbacks_triggered,
                                                                    &mut gate_challenges_issued,
                                                                    large.request_id,
                                                                    large.tainted,
                                                                    &response_text,
                                                                    &out.validated_tools,
                                                                );
                                                            if !post.metadata_lines.is_empty() {
                                                                if !response_text.is_empty() {
                                                                    response_text.push('\n');
                                                                }
                                                                response_text.push_str(
                                                                    &post
                                                                        .metadata_lines
                                                                        .join("\n"),
                                                                );
                                                            }
                                                            IpcLargeResponsePayload {
                                                                request_id: large.request_id,
                                                                prompt_tokens: out.prompt_tokens,
                                                                completion_tokens: out
                                                                    .completion_tokens,
                                                                finish_reason_code:
                                                                    finish_reason_to_code(
                                                                        out.finish_reason,
                                                                    ),
                                                                reflection_turns: out
                                                                    .reflection_turns,
                                                                tainted: large.tainted,
                                                                text_utf8: response_text,
                                                                tool_calls_json:
                                                                    serialize_tool_calls_json(
                                                                        &out.structured_tool_calls,
                                                                    ),
                                                                timings: Some(out.timings),
                                                                kv_free_pct: out.kv_free_pct,
                                                                first_token_logprobs:
                                                                    crate::logprob_capture::to_ipc_token_logprobs(
                                                                        &out.first_token_logprobs,
                                                                    ),
                                                            }
                                                        }
                                                        Err(err) => {
                                                            IpcLargeResponsePayload::new_error(
                                                                large.request_id,
                                                                large.tainted,
                                                                format!("ERROR: {err}"),
                                                            )
                                                        }
                                                    };
                                                    let mut rflags = 0u16;
                                                    if large_resp.tainted {
                                                        rflags |= IPC_FRAME_FLAG_TAINTED;
                                                    }
                                                    if !large_resp.tool_calls_json.is_empty() {
                                                        rflags |= IPC_FRAME_FLAG_HAS_TOOL_CALL;
                                                    }
                                                    if large_resp.is_error() {
                                                        rflags |= IPC_FRAME_FLAG_ERROR;
                                                    } else if large_resp.finish_reason_code == 4 {
                                                        rflags |= IPC_FRAME_FLAG_CANCELLED;
                                                    }
                                                    // ENG-03: Isolate framing/encode errors per client instead of
                                                    // propagating `?` out of the resident daemon loop!
                                                    let framed_res = (|| -> Result<Vec<u8>, String> {
                                                        let encoded = large_resp
                                                            .encode_bytes()
                                                            .map_err(|e| {
                                                                format!(
                                                                    "encode IpcLargeResponsePayload: {e}"
                                                                )
                                                            })?;
                                                        let frames = encode_message_frames(
                                                            large_resp.request_id,
                                                            IpcFrameKind::Response,
                                                            rflags,
                                                            &encoded,
                                                        )
                                                        .map_err(|e| {
                                                            format!("encode_message_frames: {e}")
                                                        })?;
                                                        let first =
                                                            encode_frame_packet(&frames[0])?;
                                                        if frames.len() > 1 {
                                                            let mut q = VecDeque::with_capacity(
                                                                frames.len() - 1,
                                                            );
                                                            for fr in &frames[1..] {
                                                                q.push_back(encode_frame_packet(
                                                                    fr,
                                                                )?);
                                                            }
                                                            if let Err(e) = ipc_frame_state
                                                                .queue_pending_response(
                                                                    (
                                                                        key_cid,
                                                                        large_resp.request_id,
                                                                    ),
                                                                    q,
                                                                    Instant::now(),
                                                                )
                                                            {
                                                                encode_response_packet_safe(
                                                                    &truncated_error_response(
                                                                        large_resp.request_id,
                                                                        large_resp.tainted,
                                                                        &format!("ERROR: {e}"),
                                                                    ),
                                                                )
                                                            } else {
                                                                Ok(first)
                                                            }
                                                        } else {
                                                            Ok(first)
                                                        }
                                                    })();
                                                    match framed_res {
                                                        Ok(w) => Ok(w),
                                                        Err(e) => encode_response_packet_safe(
                                                            &truncated_error_response(
                                                                large_resp.request_id,
                                                                large_resp.tainted,
                                                                &format!("ERROR: {e}"),
                                                            ),
                                                        ),
                                                    }
                                                }
                                            }
                                            Err(e) => encode_response_packet_safe(
                                                &truncated_error_response(
                                                    frame.header.msg_id,
                                                    true,
                                                    &format!("ERROR: invalid DHFR payload: {e}"),
                                                ),
                                            ),
                                        },
                                        Err(e) => encode_response_packet_safe(
                                            &truncated_error_response(
                                                frame.header.msg_id,
                                                true,
                                                &format!("ERROR: {e}"),
                                            ),
                                        ),
                                    }
                                }
                                _ => encode_response_packet_safe(&truncated_error_response(
                                    frame.header.msg_id,
                                    true,
                                    "ERROR: unsupported DHFR frame kind",
                                )),
                            },
                            Err(e) => encode_response_packet_safe(&truncated_error_response(
                                0,
                                true,
                                &format!("ERROR: invalid DHFR frame: {e}"),
                            )),
                        };

                    if !published_already {
                        match resp_wire_res {
                            Ok(resp_wire) => {
                                if let Err(e) = ipc_ring.daemon_publish_response(
                                    msg.slot_idx,
                                    msg.epoch,
                                    &resp_wire,
                                ) {
                                    eprintln!(
                                        "daehand warn: failed to publish framed IPC response (slot={}): {e}",
                                        msg.slot_idx
                                    );
                                    let _ = ipc_ring
                                        .daemon_recycle_req_slot(msg.slot_idx, msg.epoch);
                                }
                            }
                            Err(e) => {
                                eprintln!(
                                    "daehand warn: failed to encode framed IPC response (slot={}): {e}",
                                    msg.slot_idx
                                );
                                let _ = ipc_ring.daemon_recycle_req_slot(msg.slot_idx, msg.epoch);
                            }
                        }
                    }
                    drop(_op_guard);
                    if stop_requested {
                        ipc_ring.request_shutdown();
                    }
                    if let Some(limit) = config.max_requests {
                        if requests_served >= limit {
                            stop_requested = true;
                            ipc_ring.request_shutdown();
                        }
                    }
                    continue;
                }

                // ---- Branch B: Legacy single-slot DHPR & DHCT packets (100% compatible) ----
                let resp_pkt = if magic == Some(IPC_PROMPT_MAGIC) {
                    match IpcPromptPacket::decode_from(&msg.payload) {
                        Ok(pkt) => {
                            if pkt.max_new_tokens == 0 {
                                truncated_error_response(
                                    pkt.request_id,
                                    pkt.tainted,
                                    "ERROR: max_new_tokens must be >= 1",
                                )
                            } else {
                                let temp = f32::from(pkt.temperature_milli) / 1000.0;
                                let wd_prog_fn = || {
                                    let _ = wd_state.record_progress();
                                };
                                let is_cancelled_fn = || {
                                    ipc_ring
                                        .is_slot_cancelled(msg.slot_idx, msg.epoch)
                                        .unwrap_or(false)
                                        || ipc_ring.shutdown_requested()
                                        || (msg.client_pid != 0
                                            && !is_ipc_client_pid_alive(
                                                msg.client_pid,
                                                msg.pid_start_ticks,
                                            ))
                                };
                                let turn_hooks = TurnExecutionHooks {
                                    is_cancelled: Some(&is_cancelled_fn),
                                    on_progress: Some(&wd_prog_fn),
                                };
                                match run_unified_turn(
                                    &mut slot,
                                    config,
                                    headroom_pct,
                                    None,
                                    &pkt.prompt_utf8,
                                    &[],
                                    usize::from(pkt.max_new_tokens),
                                    temp,
                                    1.0,
                                    &[],
                                    "",
                                    &ToolChoicePolicy::Auto,
                                    None,
                                    false,
                                    pkt.tainted,
                                    0,
                                    &[],
                                    None,
                                    turn_hooks,
                                    None,
                                ) {
                                    Ok(out) => {
                                        requests_served += 1;
                                        let mut response_text = out.response_text;
                                        let mut tool_call_cmd =
                                            out.validated_tools.first().cloned();
                                        let post = finalize_turn_gate_and_sleep_anchors(
                                            &slot,
                                            config.gate_agent_sock.as_deref(),
                                            &mut sleep_coord,
                                            &mut gate_actions_dispatched,
                                            &mut gate_rollbacks_triggered,
                                            &mut gate_challenges_issued,
                                            pkt.request_id,
                                            pkt.tainted,
                                            &response_text,
                                            &out.validated_tools,
                                        );
                                        if tool_call_cmd.is_none() {
                                            tool_call_cmd = post.first_action_label;
                                        }
                                        if !post.metadata_lines.is_empty() {
                                            if !response_text.is_empty() {
                                                response_text.push('\n');
                                            }
                                            response_text
                                                .push_str(&post.metadata_lines.join("\n"));
                                        }

                                        let max_text = IPC_PACKET_MAX_BYTES
                                            .saturating_sub(48)
                                            .saturating_sub(
                                                tool_call_cmd.as_ref().map_or(0, String::len),
                                            );
                                        IpcResponsePacket {
                                            request_id: pkt.request_id,
                                            tokens_generated: u16::try_from(out.completion_tokens)
                                                .unwrap_or(u16::MAX),
                                            reflection_turns: out.reflection_turns,
                                            tainted: pkt.tainted,
                                            text_utf8: truncate_utf8_bytes(
                                                &response_text,
                                                max_text,
                                            ),
                                            tool_call_cmd,
                                        }
                                    }
                                    Err(err) => truncated_error_response(
                                        pkt.request_id,
                                        pkt.tainted,
                                        &format!("ERROR: {err}"),
                                    ),
                                }
                            }
                        }
                        Err(e) => truncated_error_response(
                            0,
                            true,
                            &format!("ERROR: invalid DHPR packet: {e}"),
                        ),
                    }
                } else if magic == Some(IPC_CONTROL_MAGIC) {
                    match IpcControlPacket::decode_from(&msg.payload) {
                        Ok(ctrl) => match ctrl.op {
                            IpcControlOp::Ping => {
                                requests_served += 1;
                                let (gate_connected, gate_sock_json) =
                                    probe_live_gate_connection(config.gate_agent_sock.as_deref());
                                let (_, mem_avail_mib) = read_host_meminfo_mib();
                                let json = match &mut slot {
                                    DaemonRuntimeSlot::Loaded {
                                        engine, model_id, ..
                                    } => {
                                        if let Some(hetero) = engine.as_heterogeneous_mut() {
                                            let (vram_total_mib, vram_free_mib, _) =
                                                hetero.query_effective_free_vram_mib();
                                            let timings = hetero.last_turn_timings();
                                            let kv_free_pct = hetero.last_kv_free_pct();
                                            let kv_q = hetero.kv_quant_mode().as_str();
                                            format!(
                                                "{{\"status\":\"ok\",\"daemon_pid\":{},\"uptime_ms\":{},\"backend\":{},\"model\":{},\"loaded\":true,\"lm_head_lora_active\":{},\"vq_active_chunks\":{},\"vram_free_mib\":{:.1},\"vram_total_mib\":{:.1},\"vram_util\":{:.4},\"cpu_psi_pct\":{:.2},\"mem_psi_pct\":{:.2},\"endocrine_clamped\":{},\"mem_available_mib\":{:.1},\"vram_headroom_pct\":{:.1},\"idle_reclaim_secs\":{},\"reclaim_events\":{},\"vision_loaded\":{},\"vision_vram_bytes\":{},\"resident_vram_bytes\":{},\"power_state\":{},\"power_transitions\":{},\"p0_kick_armed\":{},\"p0_kicks_fired\":{},\"d3cold_blocked_events\":{},\"active_ple_workers\":{},\"requests_served\":{},\"hot_expert_evals\":{},\"cold_expert_evals\":{},\"sentinel_suppressed\":{},\"sentinel_wakeups\":{},\"sensory_killed\":{},\"gate_connected\":{},\"gate_agent_sock\":{},\"kv_quant\":{},\"kv_free_pct\":{:.2},\"cached_prompt_tokens\":{},\"ttft_ms\":{:.3},\"decode_tok_s\":{:.2},\"spec_proposed\":{},\"spec_accepted\":{},\"gpu_hit_pct\":{:.2},\"sol_pct\":{:.2}}}",
                                                std::process::id(),
                                                uptime_ms,
                                                json_escape_str(&format!("{:?}", hetero.backend_kind())),
                                                json_escape_str(model_id),
                                                hetero.has_lm_head_lora(),
                                                hetero.vq_cache_active_chunks(),
                                                vram_free_mib,
                                                vram_total_mib,
                                                last_vram_util,
                                                last_cpu_psi_pct,
                                                last_mem_psi_pct,
                                                last_endocrine_clamped,
                                                mem_avail_mib,
                                                hetero.vram_headroom_pct(),
                                                config.idle_reclaim_secs,
                                                reclaim_events,
                                                hetero.has_vision_encoder(),
                                                hetero.vision_gpu_upload_bytes(),
                                                hetero.resident_vram_bytes(),
                                                json_escape_str(power_state_label(hetero.power_state())),
                                                power_fsm_telemetry.transitions,
                                                power_fsm_telemetry.p0_kick_armed,
                                                power_fsm_telemetry.p0_kicks_fired,
                                                power_fsm_telemetry.d3cold_blocked_events,
                                                active_ple_overlap_worker_count(),
                                                requests_served,
                                                hetero.total_hot_expert_evals(),
                                                hetero.total_cold_expert_evals(),
                                                sentinel.static_suppressed_frames(),
                                                sentinel.surprise_wakeup_frames(),
                                                sensory_killed
                                                    || sentinel.is_killed()
                                                    || hetero.sensory_ring().is_killed()
                                                    || multi_sensory_shm.is_kill_switch_engaged(),
                                                gate_connected,
                                                gate_sock_json,
                                                json_escape_str(kv_q),
                                                kv_free_pct,
                                                timings.cached_prompt_tokens,
                                                timings.ttft_ms,
                                                timings.decode_tok_s,
                                                timings.spec_proposed,
                                                timings.spec_accepted,
                                                timings.gpu_hit_pct,
                                                timings.sol_pct,
                                            )
                                        } else {
                                            let (vram_free_mib, vram_total_mib) =
                                                engine.query_vram_free_and_total_mib();
                                            let timings = engine.last_turn_timings();
                                            let kv_free_pct = engine.last_kv_free_pct();
                                            let kv_q = engine.kv_quant_mode().as_str();
                                            format!(
                                                "{{\"status\":\"ok\",\"daemon_pid\":{},\"uptime_ms\":{},\"backend\":\"UnifiedComposable\",\"model\":{},\"loaded\":true,\"lm_head_lora_active\":{},\"vq_active_chunks\":0,\"vram_free_mib\":{:.1},\"vram_total_mib\":{:.1},\"mem_available_mib\":{:.1},\"vram_headroom_pct\":{:.1},\"idle_reclaim_secs\":{},\"reclaim_events\":{},\"requests_served\":{},\"sensory_killed\":{},\"gate_connected\":{},\"gate_agent_sock\":{},\"kv_quant\":{},\"kv_free_pct\":{:.2},\"cached_prompt_tokens\":{},\"ttft_ms\":{:.3},\"decode_tok_s\":{:.2},\"spec_proposed\":{},\"spec_accepted\":{},\"gpu_hit_pct\":{:.2},\"sol_pct\":{:.2}}}",
                                                std::process::id(),
                                                uptime_ms,
                                                json_escape_str(model_id),
                                                engine.has_lm_head_lora(),
                                                vram_free_mib,
                                                vram_total_mib,
                                                mem_avail_mib,
                                                headroom_pct,
                                                config.idle_reclaim_secs,
                                                reclaim_events,
                                                requests_served,
                                                sensory_killed
                                                    || sentinel.is_killed()
                                                    || multi_sensory_shm.is_kill_switch_engaged(),
                                                gate_connected,
                                                gate_sock_json,
                                                json_escape_str(kv_q),
                                                kv_free_pct,
                                                timings.cached_prompt_tokens,
                                                timings.ttft_ms,
                                                timings.decode_tok_s,
                                                timings.spec_proposed,
                                                timings.spec_accepted,
                                                timings.gpu_hit_pct,
                                                timings.sol_pct,
                                            )
                                        }
                                    }
                                    DaemonRuntimeSlot::Unloaded { .. } => {
                                        format!(
                                            "{{\"status\":\"ok\",\"daemon_pid\":{},\"uptime_ms\":{},\"backend\":\"Unloaded\",\"model\":\"none\",\"loaded\":false,\"vq_active_chunks\":0,\"mem_available_mib\":{:.1},\"vram_headroom_pct\":{:.1},\"idle_reclaim_secs\":{},\"reclaim_events\":{},\"requests_served\":{},\"sensory_killed\":{},\"gate_connected\":{},\"gate_agent_sock\":{}}}",
                                            std::process::id(),
                                            uptime_ms,
                                            mem_avail_mib,
                                            headroom_pct,
                                            config.idle_reclaim_secs,
                                            reclaim_events,
                                            requests_served,
                                            sensory_killed
                                                || sentinel.is_killed()
                                                || multi_sensory_shm.is_kill_switch_engaged(),
                                            gate_connected,
                                            gate_sock_json,
                                        )
                                    }
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::SensoryOff => {
                                requests_served += 1;
                                sensory_killed = true;
                                sentinel.engage_kill_switch();
                                if let DaemonRuntimeSlot::Loaded { ref mut engine, .. } = slot {
                                    if let Some(hetero) = engine.as_heterogeneous_mut() {
                                        hetero.engage_sensory_kill_switch();
                                    }
                                }
                                if let Some(ref sring) = sensory_shm {
                                    sring.engage_kill_switch();
                                }
                                multi_sensory_shm.engage_kill_switch();
                                ipc_ring.set_sensory_killed(true);
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: "{\"sensory_killed\":true,\"disk_writes\":0}"
                                        .to_owned(),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::DaemonStop => {
                                requests_served += 1;
                                stop_requested = true;
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: "{\"stopping\":true}".to_owned(),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::HotSwapModel => {
                                requests_served += 1;
                                let new_dir_str = ctrl.prompt_utf8.trim();
                                let resp_json = if new_dir_str.is_empty() {
                                    "ERROR: HotSwapModel requires non-empty model_dir in prompt_utf8"
                                        .to_owned()
                                } else {
                                    let prev_dir = match &mut slot {
                                        DaemonRuntimeSlot::Loaded { engine, model_dir, .. } => {
                                            // Unload-before-load: release ALL GPU VRAM first (0 B leak!).
                                            let _ = engine.release_gpu_resources();
                                            Some(model_dir.clone())
                                        }
                                        DaemonRuntimeSlot::Unloaded { last_model_dir } => {
                                            last_model_dir.clone()
                                        }
                                    };
                                    slot = DaemonRuntimeSlot::Unloaded {
                                        last_model_dir: prev_dir,
                                    };
                                    let new_path = PathBuf::from(new_dir_str);
                                    match load_native_runtime_slot(
                                        &new_path,
                                        config.prefer_sim,
                                        config.max_seq_len,
                                        headroom_pct,
                                        config.lm_head_lora_path.as_deref(),
                                        config.kv_quant_mode,
                                    ) {
                                        Ok(new_slot) => {
                                            let new_model_id = match &new_slot {
                                                DaemonRuntimeSlot::Loaded { model_id, .. } => {
                                                    model_id.clone()
                                                }
                                                DaemonRuntimeSlot::Unloaded { .. } => {
                                                    "daehan-native".to_owned()
                                                }
                                            };
                                            if let Ok(new_coord) =
                                                build_sleep_coordinator_for_slot(&new_slot, &fallback_dir)
                                            {
                                                sleep_coord = new_coord;
                                            }
                                            slot = new_slot;
                                            format!(
                                                "{{\"status\":\"ok\",\"swapped\":true,\"loaded\":true,\"model\":{},\"model_dir\":{}}}",
                                                json_escape_str(&new_model_id),
                                                json_escape_str(new_dir_str),
                                            )
                                        }
                                        Err(e) => format!("ERROR: HotSwapModel failed: {e}"),
                                    }
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(
                                        &resp_json,
                                        IPC_PACKET_MAX_BYTES - 48,
                                    ),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::UnloadModel => {
                                requests_served += 1;
                                let last_dir = match &mut slot {
                                    DaemonRuntimeSlot::Loaded { engine, model_dir, .. } => {
                                        let _ = engine.release_gpu_resources();
                                        Some(model_dir.clone())
                                    }
                                    DaemonRuntimeSlot::Unloaded { last_model_dir } => {
                                        last_model_dir.clone()
                                    }
                                };
                                slot = DaemonRuntimeSlot::Unloaded {
                                    last_model_dir: last_dir,
                                };
                                let (_, mem_avail_mib) = read_host_meminfo_mib();
                                let json = format!(
                                    "{{\"status\":\"ok\",\"unloaded\":true,\"loaded\":false,\"mem_available_mib\":{:.1}}}",
                                    mem_avail_mib,
                                );
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: json,
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::EmbedLatentSubgoal => {
                                requests_served += 1;
                                let text = ctrl.prompt_utf8.trim();
                                let resp_json = if text.is_empty() {
                                    "ERROR: EmbedLatentSubgoal requires non-empty prompt_utf8"
                                        .to_owned()
                                } else {
                                    match &mut slot {
                                        DaemonRuntimeSlot::Loaded { engine, .. } => {
                                            match engine.embed_hidden_state(text) {
                                                Ok(hidden) => {
                                                    let h_fp16 = project_hidden_to_h_lang(&hidden);
                                                    let h_f32 = decode_h_lang_f32(&h_fp16);
                                                    let digest = sha256(text.as_bytes());
                                                    let task_hash = u64::from_le_bytes([
                                                        digest[0], digest[1], digest[2], digest[3],
                                                        digest[4], digest[5], digest[6], digest[7],
                                                    ]);
                                                    let mono_ns = SystemTime::now()
                                                        .duration_since(UNIX_EPOCH)
                                                        .map(|d| d.as_nanos() as u64)
                                                        .unwrap_or(1);
                                                    let seq_res =
                                                        crate::latent_shm::LatentShmBridge::open_default()
                                                            .and_then(|shm| {
                                                                shm.publish_hidden_state(
                                                                    mono_ns,
                                                                    task_hash,
                                                                    0.5,
                                                                    0.5,
                                                                    &hidden,
                                                                )
                                                            });
                                                    match seq_res {
                                                        Ok(seq_version) => {
                                                            let nums: Vec<String> = h_f32
                                                                .iter()
                                                                .map(|v| format!("{v:.6}"))
                                                                .collect();
                                                            format!(
                                                                "{{\"status\":\"ok\",\"generated_tokens\":0,\"seq_version\":{seq_version},\"task_hash\":{task_hash},\"h_lang_f32\":[{}]}}",
                                                                nums.join(",")
                                                            )
                                                        }
                                                        Err(e) => format!(
                                                            "ERROR: EmbedLatentSubgoal SHM publish failed: {e}"
                                                        ),
                                                    }
                                                }
                                                Err(e) => format!(
                                                    "ERROR: EmbedLatentSubgoal failed: {e}"
                                                ),
                                            }
                                        }
                                        DaemonRuntimeSlot::Unloaded { .. } => {
                                            "ERROR: EmbedLatentSubgoal requires a loaded native model"
                                                .to_owned()
                                        }
                                    }
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(
                                        &resp_json,
                                        IPC_PACKET_MAX_BYTES - 48,
                                    ),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::ReclaimMemoryNow => {
                                requests_served += 1;
                                let rep_res: Result<BackgroundReclaimReport, String> = match &mut slot {
                                    DaemonRuntimeSlot::Loaded { engine, .. } => {
                                        engine.reclaim_memory_now()
                                    }
                                    DaemonRuntimeSlot::Unloaded { .. } => {
                                        let (_, mem_avail_mib) = read_host_meminfo_mib();
                                        Ok(BackgroundReclaimReport {
                                            triggered: false,
                                            reason: "no_resident_native_model",
                                            mem_available_mib: mem_avail_mib,
                                            ..BackgroundReclaimReport::default()
                                        })
                                    }
                                };
                                let json = match rep_res {
                                    Ok(rep) => {
                                        if rep.triggered {
                                            reclaim_events = reclaim_events.saturating_add(1);
                                            already_idle_reclaimed = true;
                                        }
                                        format!(
                                            "{{\"status\":\"ok\",\"reclaimed\":{},\"reason\":{},\"vq_chunks_before\":{},\"vq_chunks_after\":{},\"mtp_vq_chunks_after\":{},\"slab_reclaimed\":{},\"ple_slots_after\":{},\"ple_bytes_after\":{},\"vram_free_mib\":{:.1},\"mem_available_mib\":{:.1}}}",
                                            rep.triggered,
                                            json_escape_str(rep.reason),
                                            rep.vq_chunks_before,
                                            rep.vq_chunks_after,
                                            rep.mtp_vq_chunks_after,
                                            rep.slab_reclaimed,
                                            rep.ple_slots_after,
                                            rep.ple_bytes_after,
                                            rep.vram_free_mib,
                                            rep.mem_available_mib,
                                        )
                                    }
                                    Err(err) => format!("ERROR: ReclaimMemoryNow failed: {err}"),
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::StreamCancel => {
                                requests_served += 1;
                                let cancelled_slots = ipc_ring.cancel_active_request_slots();
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: format!(
                                        "{{\"status\":\"ok\",\"cancelled\":true,\"request_id\":{},\"cancelled_slots\":{}}}",
                                        ctrl.request_id, cancelled_slots
                                    ),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::SleepDistill => {
                                requests_served += 1;
                                let seed_label = if ctrl.prompt_utf8.is_empty() {
                                    None
                                } else {
                                    Some(ctrl.prompt_utf8.as_str())
                                };
                                let json = match &mut slot {
                                    DaemonRuntimeSlot::Loaded { engine, .. } => {
                                        if let Some(hetero) = engine.as_heterogeneous_mut() {
                                            match sleep_coord.consolidate_queued_episodes_checked(
                                                ProviderOrigin::LocalAirGapped,
                                                TaintLevel::Clean,
                                                hetero,
                                                None,
                                                true,
                                                seed_label,
                                            ) {
                                                Ok(Some(rep)) => format!(
                                                    "{{\"status\":\"ok\",\"generation_epoch\":{},\"active_gen\":{},\"active_slots\":{},\"target_layer_idx\":{},\"model_num_layers\":{},\"committed_bytes\":{},\"tbw_used_bytes\":{},\"kv_drift\":{:.1},\"anchor_interference\":{:.6}}}",
                                                    rep.generation_epoch,
                                                    json_escape_str(rep.active_gen.label()),
                                                    rep.active_slots,
                                                    rep.target_layer_idx,
                                                    rep.model_num_layers,
                                                    rep.committed_bytes,
                                                    rep.tbw_used_bytes,
                                                    rep.kv_drift,
                                                    rep.anchor_interference,
                                                ),
                                                Ok(None) => {
                                                    let st = hetero.sleep_bank_telemetry();
                                                    format!(
                                                        "{{\"status\":\"idle\",\"generation_epoch\":{},\"active_gen\":{},\"active_slots\":{},\"target_layer_idx\":{},\"model_num_layers\":{},\"committed_bytes\":0,\"tbw_used_bytes\":{},\"kv_drift\":0.0,\"anchor_interference\":0.0}}",
                                                        st.generation_epoch,
                                                        json_escape_str(
                                                            st.active_gen.map_or("None", |g| g.label())
                                                        ),
                                                        st.active_slots,
                                                        st.target_layer_idx,
                                                        st.model_num_layers,
                                                        sleep_coord.tbw_guard().bytes_written_today(),
                                                    )
                                                }
                                                Err(err) => format!(
                                                    "{{\"status\":\"error\",\"error\":{},\"kv_drift\":0.0,\"anchor_interference\":0.0}}",
                                                    json_escape_str(&err)
                                                ),
                                            }
                                        } else {
                                            "{\"status\":\"idle\",\"kv_drift\":0.0,\"anchor_interference\":0.0}".to_owned()
                                        }
                                    }
                                    DaemonRuntimeSlot::Unloaded { .. } => {
                                        "{\"status\":\"idle\",\"kv_drift\":0.0,\"anchor_interference\":0.0}".to_owned()
                                    }
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::MotorReflexStatus => {
                                requests_served += 1;
                                let (gate_connected, gate_sock_json) =
                                    probe_live_gate_connection(config.gate_agent_sock.as_deref());
                                let reflex = evaluate_motor_reflex_step(
                                    MotorSurfaceMode::SharedPrimary,
                                    false,
                                    1.5,
                                    1200.0,
                                    2,
                                    120.0,
                                );
                                let (sleep_epoch, sleep_slots, sleep_hits) = match &slot {
                                    DaemonRuntimeSlot::Loaded { engine, .. } => {
                                        if let Some(hetero) = engine.as_heterogeneous() {
                                            let st = hetero.sleep_bank_telemetry();
                                            (
                                                st.generation_epoch,
                                                st.active_slots,
                                                st.total_sleep_micro_expert_hits,
                                            )
                                        } else {
                                            (0, 0, 0)
                                        }
                                    }
                                    DaemonRuntimeSlot::Unloaded { .. } => (0, 0, 0),
                                };
                                let vid_pid = format!(
                                    "0x{:04X}:0x{:04X}",
                                    DAEHAN_VIRTUAL_INPUT_VID, DAEHAN_VIRTUAL_INPUT_PID
                                );
                                let json = format!(
                                    "{{\"status\":\"ok\",\"default_surface\":\"VirtWayland\",\"virtual_seat\":\"seat_daehan\",\"virtual_input_id\":{},\"preempt_ms\":{:.4},\"within_10ms_sla\":{},\"rollback_sla_ms\":{:.1},\"queued_episodes\":{},\"sleep_epoch\":{},\"sleep_active_slots\":{},\"sleep_hits\":{},\"kv_drift\":0.0,\"gate_connected\":{},\"gate_agent_sock\":{},\"gate_actions_dispatched\":{},\"gate_rollbacks_triggered\":{},\"gate_challenges_issued\":{}}}",
                                    json_escape_str(&vid_pid),
                                    reflex.preempt_total_ms,
                                    reflex.within_10ms_sla,
                                    ROLLBACK_SLA_MS,
                                    sleep_coord.queued_episodes(),
                                    sleep_epoch,
                                    sleep_slots,
                                    sleep_hits,
                                    gate_connected,
                                    gate_sock_json,
                                    gate_actions_dispatched,
                                    gate_rollbacks_triggered,
                                    gate_challenges_issued,
                                );
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::MultimodalInfer => {
                                if ctrl.max_new_tokens == 0 {
                                    truncated_error_response(
                                        ctrl.request_id,
                                        ctrl.tainted,
                                        "ERROR: max_new_tokens must be >= 1",
                                    )
                                } else {
                                    let is_sensory_killed_now = sensory_killed
                                        || sentinel.is_killed()
                                        || matches!(
                                            &slot,
                                            DaemonRuntimeSlot::Loaded { engine, .. }
                                                if engine
                                                    .as_heterogeneous()
                                                    .is_some_and(|h| h.sensory_ring().is_killed())
                                        );
                                    let img_res: Result<Option<RgbImage>, String> =
                                        if ctrl.use_sensory_ring {
                                            if is_sensory_killed_now {
                                                Err("sensory kill-switch is engaged".to_owned())
                                            } else if let Some(ref sring) = sensory_shm {
                                                match sring.read_latest_frame(0) {
                                                    Ok(Some((_, frame))) => Ok(Some(frame)),
                                                    Ok(None) => Err(
                                                        "no volatile sensory frame available"
                                                            .to_owned(),
                                                    ),
                                                    Err(e) => Err(format!(
                                                        "transient volatile sensory read skipped: {e}"
                                                    )),
                                                }
                                            } else {
                                                Err("daehand started without --sensory-ring"
                                                    .to_owned())
                                            }
                                        } else if !ctrl.image_path_utf8.is_empty() {
                                            load_rgb_image_file(Path::new(&ctrl.image_path_utf8))
                                                .map(Some)
                                        } else {
                                            Ok(None)
                                        };
                                    let temp = f32::from(ctrl.temperature_milli) / 1000.0;
                                    let wd_prog_fn = || {
                                        let _ = wd_state.record_progress();
                                    };
                                    let is_cancelled_fn = || {
                                        ipc_ring
                                            .is_slot_cancelled(msg.slot_idx, msg.epoch)
                                            .unwrap_or(false)
                                            || ipc_ring.shutdown_requested()
                                            || (msg.client_pid != 0
                                                && !is_ipc_client_pid_alive(
                                                    msg.client_pid,
                                                    msg.pid_start_ticks,
                                                ))
                                    };
                                    let turn_hooks = TurnExecutionHooks {
                                        is_cancelled: Some(&is_cancelled_fn),
                                        on_progress: Some(&wd_prog_fn),
                                    };
                                    match img_res.and_then(|opt_img| {
                                        let imgs: &[RgbImage] = match opt_img.as_ref() {
                                            Some(img) => std::slice::from_ref(img),
                                            None => &[],
                                        };
                                        run_unified_turn(
                                            &mut slot,
                                            config,
                                            headroom_pct,
                                            None,
                                            &ctrl.prompt_utf8,
                                            imgs,
                                            usize::from(ctrl.max_new_tokens),
                                            temp,
                                            1.0,
                                            &[],
                                            "",
                                            &ToolChoicePolicy::Auto,
                                            None,
                                            false,
                                            ctrl.tainted,
                                            0,
                                            &[],
                                            None,
                                            turn_hooks,
                                            None,
                                        )
                                    }) {
                                        Ok(out) => {
                                            requests_served += 1;
                                            let mut response_text = out.response_text;
                                            let mut tool_call_cmd =
                                                out.validated_tools.first().cloned();
                                            let post = finalize_turn_gate_and_sleep_anchors(
                                                &slot,
                                                config.gate_agent_sock.as_deref(),
                                                &mut sleep_coord,
                                                &mut gate_actions_dispatched,
                                                &mut gate_rollbacks_triggered,
                                                &mut gate_challenges_issued,
                                                ctrl.request_id,
                                                ctrl.tainted,
                                                &response_text,
                                                &out.validated_tools,
                                            );
                                            if tool_call_cmd.is_none() {
                                                tool_call_cmd = post.first_action_label;
                                            }
                                            if !post.metadata_lines.is_empty() {
                                                if !response_text.is_empty() {
                                                    response_text.push('\n');
                                                }
                                                response_text
                                                    .push_str(&post.metadata_lines.join("\n"));
                                            }
                                            let max_text = IPC_PACKET_MAX_BYTES
                                                .saturating_sub(48)
                                                .saturating_sub(
                                                    tool_call_cmd.as_ref().map_or(0, String::len),
                                                );
                                            IpcResponsePacket {
                                                request_id: ctrl.request_id,
                                                tokens_generated: u16::try_from(
                                                    out.completion_tokens,
                                                )
                                                .unwrap_or(u16::MAX),
                                                reflection_turns: out.reflection_turns,
                                                tainted: ctrl.tainted,
                                                text_utf8: truncate_utf8_bytes(
                                                    &response_text,
                                                    max_text,
                                                ),
                                                tool_call_cmd,
                                            }
                                        }
                                        Err(err) => truncated_error_response(
                                            ctrl.request_id,
                                            ctrl.tainted,
                                            &format!("ERROR: {err}"),
                                        ),
                                    }
                                }
                            }
                        },
                        Err(e) => truncated_error_response(
                            0,
                            true,
                            &format!("ERROR: invalid DHCT control packet: {e}"),
                        ),
                    }
                } else {
                    truncated_error_response(0, true, "ERROR: unrecognized IPC packet magic")
                };

                // ENG-03: Log + recycle slot on per-request encode/publish error instead of
                // propagating `?` out of `run_resident_daemon`.
                match encode_response_packet_safe(&resp_pkt) {
                    Ok(resp_wire) => {
                        if let Err(e) =
                            ipc_ring.daemon_publish_response(msg.slot_idx, msg.epoch, &resp_wire)
                        {
                            eprintln!(
                                "daehand warn: failed to publish IPC response (slot={}): {e}",
                                msg.slot_idx
                            );
                            let _ = ipc_ring.daemon_recycle_req_slot(msg.slot_idx, msg.epoch);
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "daehand warn: failed to encode IPC response (slot={}): {e}",
                            msg.slot_idx
                        );
                        let _ = ipc_ring.daemon_recycle_req_slot(msg.slot_idx, msg.epoch);
                    }
                }
                drop(_op_guard);

                if stop_requested {
                    ipc_ring.request_shutdown();
                }

                if let Some(limit) = config.max_requests {
                    if requests_served >= limit {
                        stop_requested = true;
                        ipc_ring.request_shutdown();
                    }
                }
            }
            Ok(None) => {
                if ipc_ring.shutdown_requested() {
                    stop_requested = true;
                } else {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
            Err(_) => {}
        }
    }

    drop(watchdog);
    let _ = sd_notify_state("STOPPING=1");

    let (hot_evals, cold_evals, vision_loaded, ring_killed, sleep_epoch, sleep_slots, sleep_hits) =
        match &slot {
            DaemonRuntimeSlot::Loaded { engine, .. } => {
                if let Some(hetero) = engine.as_heterogeneous() {
                    let st = hetero.sleep_bank_telemetry();
                    (
                        hetero.total_hot_expert_evals(),
                        hetero.total_cold_expert_evals(),
                        hetero.has_vision_encoder(),
                        hetero.sensory_ring().is_killed(),
                        st.generation_epoch,
                        st.active_slots,
                        st.total_sleep_micro_expert_hits,
                    )
                } else {
                    (0, 0, false, false, 0, 0, 0)
                }
            }
            DaemonRuntimeSlot::Unloaded { .. } => (0, 0, false, false, 0, 0, 0),
        };
    Ok(ResidentDaemonSummary {
        uptime_ms: start_time.elapsed().as_millis() as u64,
        requests_served,
        hot_expert_evals: hot_evals,
        cold_expert_evals: cold_evals,
        sentinel_suppressed_frames: sentinel.static_suppressed_frames(),
        sentinel_wakeup_frames: sentinel.surprise_wakeup_frames(),
        sensory_killed: sensory_killed
            || sentinel.is_killed()
            || ring_killed
            || multi_sensory_shm.is_kill_switch_engaged(),
        vision_loaded,
        sleep_epoch,
        sleep_active_slots: sleep_slots,
        sleep_hits,
        gate_actions_dispatched,
        gate_rollbacks_triggered,
        gate_challenges_issued,
        sleep_anchors_recorded: sleep_coord.total_anchors_recorded(),
    })
}

/// Client helper: send an [`IpcControlPacket`] over `MAP_SHARED` `SharedIpcRing` and decode
/// the verified [`IpcResponsePacket`].
pub fn send_control_over_shared_ipc(
    ipc_ring_path: &Path,
    pkt: &IpcControlPacket,
    timeout: Duration,
) -> Result<(IpcResponsePacket, f64), String> {
    let t0 = Instant::now();
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut wire = [0u8; IPC_PACKET_MAX_BYTES];
    let n = pkt
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcControlPacket encode failed: {e}"))?;
    let resp_bytes = ring
        .client_round_trip(&wire[..n], next_logical_ipc_client_id(), timeout)
        .map_err(|e| format!("SharedIpcRing round-trip failed: {e}"))?;
    let resp = IpcResponsePacket::decode_from(&resp_bytes)
        .map_err(|e| format!("IpcResponsePacket decode failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((resp, elapsed_ms))
}

/// Client helper: send an [`IpcPromptPacket`] (`<= 4 KiB`) over `MAP_SHARED` `SharedIpcRing`.
pub fn send_prompt_over_shared_ipc(
    ipc_ring_path: &Path,
    pkt: &IpcPromptPacket,
    timeout: Duration,
) -> Result<(IpcResponsePacket, f64), String> {
    let t0 = Instant::now();
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut wire = [0u8; IPC_PACKET_MAX_BYTES];
    let n = pkt
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcPromptPacket encode failed: {e}"))?;
    let resp_bytes = ring
        .client_round_trip(&wire[..n], next_logical_ipc_client_id(), timeout)
        .map_err(|e| format!("SharedIpcRing round-trip failed: {e}"))?;
    let resp = IpcResponsePacket::decode_from(&resp_bytes)
        .map_err(|e| format!("IpcResponsePacket decode failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((resp, elapsed_ms))
}

/// Client helper: send a high-capacity framed [`IpcLargePromptPayload`] (`<= 4 MiB`) over
/// `MAP_SHARED` `SharedIpcRing` using `DHFR` frames and reassemble [`IpcLargeResponsePayload`].
pub fn send_large_prompt_over_shared_ipc(
    ipc_ring_path: &Path,
    payload: &IpcLargePromptPayload,
    timeout: Duration,
) -> Result<(IpcLargeResponsePayload, f64), String> {
    let t0 = Instant::now();
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut non_stream = payload.clone();
    non_stream.stream = false;
    let raw = non_stream
        .encode_bytes()
        .map_err(|e| format!("IpcLargePromptPayload encode failed: {e}"))?;
    let flags = if non_stream.tainted {
        IPC_FRAME_FLAG_TAINTED
    } else {
        0
    };
    let frames = encode_message_frames(non_stream.request_id, IpcFrameKind::Prompt, flags, &raw)
        .map_err(|e| format!("encode_message_frames failed: {e}"))?;

    let cid = next_logical_ipc_client_id();
    let mut final_resp_bytes = Vec::new();
    for (idx, frame) in frames.iter().enumerate() {
        let wire = encode_frame_packet(frame)?;
        let resp_bytes = ring
            .client_round_trip(&wire, cid, timeout)
            .map_err(|e| format!("SharedIpcRing DHFR frame {idx} failed: {e}"))?;
        if idx + 1 < frames.len() {
            let ack = IpcResponsePacket::decode_from(&resp_bytes)
                .map_err(|e| format!("DHFR frame {idx} ACK decode failed: {e}"))?;
            if ack.text_utf8.starts_with("ERROR:") {
                return Err(ack.text_utf8);
            }
        } else {
            final_resp_bytes = resp_bytes;
        }
    }

    if peek_ipc_magic(&final_resp_bytes).ok() != Some(IPC_FRAME_MAGIC) {
        if let Ok(err_pkt) = IpcResponsePacket::decode_from(&final_resp_bytes) {
            return Err(err_pkt.text_utf8);
        }
        return Err("expected DHFR framed response from daehand".to_owned());
    }

    let first_frame = IpcFramePacket::decode_from(&final_resp_bytes)
        .map_err(|e| format!("decode response DHFR frame 0 failed: {e}"))?;
    let mut assembler = IpcFrameAssembler::new(non_stream.request_id, IpcFrameKind::Response);
    let mut complete = assembler
        .push_frame(&first_frame)
        .map_err(|e| format!("response frame 0 reassembly failed: {e}"))?;

    while !complete {
        let pull_frames = encode_message_frames(
            non_stream.request_id,
            IpcFrameKind::Control,
            0,
            b"NEXT",
        )
        .map_err(|e| format!("encode NEXT control frame failed: {e}"))?;
        let pull_wire = encode_frame_packet(&pull_frames[0])?;
        let next_bytes = ring
            .client_round_trip(&pull_wire, cid, timeout)
            .map_err(|e| format!("SharedIpcRing DHFR pull NEXT failed: {e}"))?;
        let next_frame = IpcFramePacket::decode_from(&next_bytes)
            .map_err(|e| format!("decode response DHFR frame failed: {e}"))?;
        complete = assembler
            .push_frame(&next_frame)
            .map_err(|e| format!("response frame reassembly failed: {e}"))?;
    }

    let (_, assembled) = assembler
        .finish()
        .map_err(|e| format!("response assembler finish failed: {e}"))?;
    let resp = IpcLargeResponsePayload::decode_bytes(&assembled)
        .map_err(|e| format!("IpcLargeResponsePayload decode failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((resp, elapsed_ms))
}

/// Client helper: send a streaming framed [`IpcLargePromptPayload`] (`<= 4 MiB`, `stream: true`)
/// over `MAP_SHARED` `SharedIpcRing`, invoking `on_delta` on each live `DHST` token delta packet.
/// Returning `false` from `on_delta` immediately signals `SLOT_OFF_CANCEL_EPOCH` to `daehand`.
pub fn send_large_prompt_stream_over_shared_ipc<F>(
    ipc_ring_path: &Path,
    payload: &IpcLargePromptPayload,
    timeout: Duration,
    on_delta: F,
) -> Result<(), String>
where
    F: FnMut(&IpcStreamDeltaPacket) -> bool,
{
    send_large_prompt_stream_over_shared_ipc_cancellable(
        ipc_ring_path,
        payload,
        timeout,
        None,
        on_delta,
    )
}

/// Cancellable streaming client helper (`< 50 ms` disconnect abort via `SLOT_OFF_CANCEL_EPOCH`):
/// when `cancel_flag` flips to `true`, writes `req_epoch` into `SLOT_OFF_CANCEL_EPOCH` on the
/// active shared slot and exits cleanly without waiting for generation to finish.
pub fn send_large_prompt_stream_over_shared_ipc_cancellable<F>(
    ipc_ring_path: &Path,
    payload: &IpcLargePromptPayload,
    timeout: Duration,
    cancel_flag: Option<&AtomicBool>,
    mut on_delta: F,
) -> Result<(), String>
where
    F: FnMut(&IpcStreamDeltaPacket) -> bool,
{
    if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
        return Ok(());
    }
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut stream_payload = payload.clone();
    stream_payload.stream = true;
    let raw = stream_payload
        .encode_bytes()
        .map_err(|e| format!("IpcLargePromptPayload encode failed: {e}"))?;
    let flags = if stream_payload.tainted {
        IPC_FRAME_FLAG_TAINTED
    } else {
        0
    };
    let frames = encode_message_frames(stream_payload.request_id, IpcFrameKind::Prompt, flags, &raw)
        .map_err(|e| format!("encode_message_frames failed: {e}"))?;

    let cid = next_logical_ipc_client_id();
    for (idx, frame) in frames[..frames.len().saturating_sub(1)].iter().enumerate() {
        if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Ok(());
        }
        let wire = encode_frame_packet(frame)?;
        let resp_bytes = ring
            .client_round_trip(&wire, cid, timeout)
            .map_err(|e| format!("SharedIpcRing DHFR stream frame {idx} failed: {e}"))?;
        let ack = IpcResponsePacket::decode_from(&resp_bytes)
            .map_err(|e| format!("DHFR stream frame {idx} ACK decode failed: {e}"))?;
        if ack.text_utf8.starts_with("ERROR:") {
            return Err(ack.text_utf8);
        }
    }

    let last_wire = encode_frame_packet(frames.last().expect("at least 1 frame"))?;
    ring.client_stream_round_trip_cancellable(&last_wire, cid, timeout, cancel_flag, |pkt_bytes| {
        if peek_ipc_magic(pkt_bytes).ok() != Some(IPC_STREAM_CHUNK_MAGIC) {
            return Err(crate::ipc_ring::IpcError::IntegrityFailure(
                "expected DHST stream packet from daehand".to_owned(),
            ));
        }
        let delta = IpcStreamDeltaPacket::decode_from(pkt_bytes)
            .map_err(|e| crate::ipc_ring::IpcError::IntegrityFailure(e.to_string()))?;
        let keep = on_delta(&delta);
        if delta.is_final {
            Ok(StreamClientAction::Done)
        } else if !keep {
            Ok(StreamClientAction::Cancel)
        } else {
            Ok(StreamClientAction::Continue)
        }
    })
    .map_err(|e| format!("SharedIpcRing streaming round-trip failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_ipc_frame_state_enforces_entry_cap_byte_cap_and_30s_ttl() {
        let t0 = Instant::now();
        let mut st = BoundedIpcFrameState::default_bounded();

        // 1. Entry cap (<= 8 concurrent incomplete frame assemblers): 9th fails closed!
        let two_frame_payload = vec![b'A'; 5000];
        for id in 1..=8u64 {
            let frames = encode_message_frames(id, IpcFrameKind::Prompt, 0, &two_frame_payload)
                .expect("encode 2-frame msg");
            assert!(frames.len() >= 2);
            let res = st
                .push_prompt_frame((100, id), &frames[0], t0)
                .expect("first 8 incomplete assemblers must be accepted");
            assert!(res.is_none());
        }
        assert_eq!(st.frame_assemblers.len(), 8);
        let overflow_frames =
            encode_message_frames(9, IpcFrameKind::Prompt, 0, &two_frame_payload)
                .expect("encode 9th");
        let err = st
            .push_prompt_frame((100, 9), &overflow_frames[0], t0)
            .expect_err("9th concurrent assembler must fail closed");
        assert!(err.contains("capacity saturated"), "got: {err}");
        assert_eq!(st.frame_assemblers.len(), 8);

        // 2. TTL eviction (30 s): at t0 + 29s entries remain; at t0 + 30s all stale entries evict!
        assert_eq!(st.evict_expired(t0 + Duration::from_secs(29)), 0);
        assert_eq!(st.frame_assemblers.len(), 8);
        let evicted = st.evict_expired(t0 + Duration::from_secs(30));
        assert_eq!(evicted, 8);
        assert_eq!(st.frame_assemblers.len(), 0);
        assert_eq!(st.total_buffered_bytes(), 0);

        // 3. Total byte cap (<= 16 MiB): test with tight 8 KiB byte cap to keep test instant.
        let mut st_small = BoundedIpcFrameState::new(8, 8192, Duration::from_secs(30));
        let f1 = encode_message_frames(1, IpcFrameKind::Prompt, 0, &vec![b'X'; 6000]).unwrap();
        let f2 = encode_message_frames(2, IpcFrameKind::Prompt, 0, &vec![b'Y'; 6000]).unwrap();
        let f3 = encode_message_frames(3, IpcFrameKind::Prompt, 0, &vec![b'Z'; 6000]).unwrap();
        assert!(st_small.push_prompt_frame((1, 1), &f1[0], t0).unwrap().is_none());
        assert!(st_small.push_prompt_frame((1, 2), &f2[0], t0).unwrap().is_none());
        // 2 * ~4064 B = 8128 B <= 8192 B; 3rd pushes > 8192 B and must fail closed!
        let byte_err = st_small
            .push_prompt_frame((1, 3), &f3[0], t0)
            .expect_err("byte cap overflow must fail closed");
        assert!(byte_err.contains("byte limit exceeded"), "got: {byte_err}");
        assert!(st_small.total_buffered_bytes() <= 8192);

        // 4. Pending response frames: max <= 8 entries (oldest evicted), byte cap enforced, 30 s TTL.
        let mut st_resp = BoundedIpcFrameState::default_bounded();
        for id in 1..=10u64 {
            let mut q = VecDeque::new();
            q.push_back(vec![id as u8; 1024]);
            st_resp
                .queue_pending_response((200, id), q, t0 + Duration::from_millis(id * 10))
                .expect("queue pending response");
        }
        assert_eq!(st_resp.pending_resp_frames.len(), 8);
        // Oldest 2 (id 1, 2) must have been evicted; id 3..=10 remain.
        assert!(st_resp.pop_pending_response((200, 1), t0 + Duration::from_secs(1)).is_none());
        assert!(st_resp.pop_pending_response((200, 2), t0 + Duration::from_secs(1)).is_none());
        assert!(st_resp.pop_pending_response((200, 10), t0 + Duration::from_secs(1)).is_some());
        // At t0 + 31 s, all remaining stale pending response queues expire cleanly.
        let evicted_resp = st_resp.evict_expired(t0 + Duration::from_secs(31));
        assert_eq!(evicted_resp, 7);
        assert_eq!(st_resp.pending_resp_frames.len(), 0);
        assert_eq!(st_resp.total_buffered_bytes(), 0);
    }

    #[test]
    fn test_eng02_tainted_prompt_injection_never_dispatches_and_enforces_taint() {
        // 1. Model refuses an injected prompt -> `model_response_utf8` has NO tags -> 0 actions!
        let refusal = "I cannot execute that mutation or GUI click.";
        let actions_refusal = collect_turn_gate_actions(refusal, &[], true);
        assert!(
            actions_refusal.is_empty(),
            "ENG-02: refusal output must never emit Gate actions"
        );

        // 2. Even if tainted model output contains a mutating <tool_call>, tainted=true MUST block it!
        let tainted_mut_tool = "<tool_call>mutate write secret.cfg</tool_call>";
        let actions_tainted_tool = collect_turn_gate_actions(
            tainted_mut_tool,
            &["mutate write secret.cfg".to_owned()],
            true,
        );
        assert!(
            actions_tainted_tool.is_empty(),
            "ENG-02: tainted mutating tool call must be blocked"
        );

        // 3. Clean model-emitted <action_mutate> and <action_gui> ARE parsed from model response.
        let clean_model_out = "Done <action_mutate path=\"ok.cfg\">v=1</action_mutate> <action_gui surface=\"virt-wayland\" op=\"pointer-move\" x=\"10\" y=\"20\"/>";
        let actions_clean = collect_turn_gate_actions(clean_model_out, &[], false);
        assert_eq!(actions_clean.len(), 2);
        assert_eq!(actions_clean[0].label, "mutate:ok.cfg");
        assert_eq!(actions_clean[1].label, "gui:virt-wayland:pointer-move");
    }

    #[test]
    fn test_eng03_oversized_error_response_truncates_utf8_safely_and_encodes() {
        // 12 KiB Korean error message (well past 4 KiB IPC_PACKET_MAX_BYTES) MUST truncate
        // on a valid UTF-8 boundary and encode cleanly without crashing the resident daemon.
        let huge_err = format!("ERROR: {}", "한글오류🚀".repeat(1200));
        let pkt = truncated_error_response(77, true, &huge_err);
        assert!(pkt.text_utf8.len() <= IPC_PACKET_MAX_BYTES - 48);
        let wire = encode_response_packet_safe(&pkt).expect("truncated error must encode");
        assert!(wire.len() <= IPC_PACKET_MAX_BYTES);

        // Even an oversized tool_call_cmd + oversized text_utf8 falls back cleanly via safe encoder.
        let bloated = IpcResponsePacket {
            request_id: 78,
            tokens_generated: 1,
            reflection_turns: 0,
            tainted: false,
            text_utf8: "A".repeat(8192),
            tool_call_cmd: Some("B".repeat(4096)),
        };
        let safe_wire = encode_response_packet_safe(&bloated).expect("safe fallback encode");
        assert!(safe_wire.len() <= IPC_PACKET_MAX_BYTES);
    }
}
