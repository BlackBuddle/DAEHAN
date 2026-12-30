// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! CRC32C-framed dual-socket `daehan-gated --serve` RPC server/client (`DHG1` magic,
//! `<= 65,536 B`, `5 s` socket timeout, `0700` dir / `0600` Unix sockets or `127.0.0.1`
//! loopback transport on non-Unix) and 100%-safe `sd_notify` helper (`#![forbid(unsafe_code)]`).

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{
    BoundedGuiOp, FailureEpisodeRecord, IpcGateOp, MotorSurfaceMode,
    SpawnConfinedReadOnlyCliPayload, SpawnConfinedReadOnlyCliResult,
};
use daehan_core::{json_escape_str, MetacognitiveRollbackDecision, MotorReflexDecision};

use crate::cfg::{
    ActionPacket, AllowedDbusMethod, AllowedDbusService, DirectExecOutput, FileMutationOp,
    SafeExecSpec, TelemetryKind,
};
use crate::channel::{
    AgentChannel, ApprovalToken, ApproveChannel, ChannelKind, PendingApproval,
};
use crate::crypto::crc32c;
use crate::error::GateError;
use crate::gate::{DaehanGate, GateOutcome};
use crate::journal::CommitReceipt;
use crate::motor::{
    ActionOutcomeTelemetry, ActuatorHelperBridge, EvdevInputEvent, GuiMotorSpec,
    MetacognitiveRollbackReport, MotorExecReceipt, PreemptEventReceipt,
    DEFAULT_HOLDOFF_COOLDOWN_MS, DEFAULT_VIRT_WAYLAND_DISPLAY,
};
use crate::storage::QuotaPolicy;
use crate::taint::TaintTag;

/// 4-byte wire magic prefix for `daehan-gated` IPC frames.
pub const GATE_IPC_MAGIC: [u8; 4] = *b"DHG1";
/// Maximum allowed serialized payload size (`65,536 B`).
pub const GATE_IPC_MAX_PAYLOAD_BYTES: usize = 65_536;
/// Default socket read/write timeout (`5,000 ms`) preventing hung clients from stalling the daemon.
pub const GATE_IPC_DEFAULT_TIMEOUT_MS: u64 = 5_000;
/// Non-blocking dual-socket poll tick interval (`10 ms`).
pub const GATE_IPC_TICK_MS: u64 = 10;
/// `systemd` `WATCHDOG=1` keepalive period (`5,000 ms`).
pub const GATE_IPC_WATCHDOG_INTERVAL_MS: u64 = 5_000;

/// Canonical rollback execution receipt transmitted over `GateRpcResponse::RollbackOutcome`.
pub type RollbackExecutionReceipt = MetacognitiveRollbackReport;

/// Sends a pure-safe `sd_notify(3)` datagram (`READY=1`, `WATCHDOG=1`, `STOPPING=1`)
/// to `$NOTIFY_SOCKET` (`@` abstract Linux socket or filesystem Unix datagram path).
/// Returns `Ok(true)` when delivered, `Ok(false)` when `NOTIFY_SOCKET` is unset/empty or non-Unix.
pub fn sd_notify_state(state: &str) -> Result<bool, String> {
    if state.is_empty() {
        return Err("sd_notify state payload must not be empty".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::net::UnixDatagram;

        let raw = match std::env::var_os("NOTIFY_SOCKET") {
            Some(v) if !v.is_empty() => v,
            _ => return Ok(false),
        };
        let bytes = raw.as_bytes();
        let sock = UnixDatagram::unbound()
            .map_err(|e| format!("sd_notify UnixDatagram::unbound failed: {e}"))?;

        if bytes.starts_with(b"@") {
            #[cfg(target_os = "linux")]
            {
                use std::os::linux::net::SocketAddrExt;
                use std::os::unix::net::SocketAddr;
                let addr = SocketAddr::from_abstract_name(&bytes[1..])
                    .map_err(|e| format!("sd_notify invalid abstract NOTIFY_SOCKET: {e}"))?;
                sock.send_to_addr(state.as_bytes(), &addr)
                    .map_err(|e| format!("sd_notify send_to_addr failed: {e}"))?;
                return Ok(true);
            }
            #[cfg(not(target_os = "linux"))]
            {
                return Err("abstract NOTIFY_SOCKET is only supported on Linux".into());
            }
        }

        let target = Path::new(&raw);
        sock.send_to(state.as_bytes(), target)
            .map_err(|e| format!("sd_notify send_to '{}' failed: {e}", target.display()))?;
        Ok(true)
    }
    #[cfg(not(unix))]
    {
        let _ = state;
        Ok(false)
    }
}

/// RPC request envelope received on either `agent.sock` or `approve.sock`.
#[derive(Debug, Clone, PartialEq)]
pub enum GateRpcRequest {
    PingStatus,
    SubmitAction {
        session_id: String,
        packet: ActionPacket,
        approval: Option<ApprovalToken>,
        now_mono_ms: u64,
    },
    EvaluateAndRollback {
        tx_id: String,
        snapshot_id: String,
        session_id: String,
        model_num_layers: u32,
        cluster_tag: u32,
        outcome: ActionOutcomeTelemetry,
        hidden_post_norm: Vec<f32>,
        correction_dir: Vec<f32>,
    },
    IssueChallenge {
        session_id: String,
        packet: ActionPacket,
        now_mono_ms: u64,
        ttl_ms: u64,
    },
    /// Permitted ONLY on `approve.sock`; rejected with `PermissionDenied` (`EPERM`) on `agent.sock`.
    ListPendingChallenges,
    /// Permitted ONLY on `approve.sock`; rejected with `PermissionDenied` (`EPERM`) on `agent.sock`.
    ApproveAndSubmit {
        session_id: String,
        packet: ActionPacket,
        token: ApprovalToken,
        now_mono_ms: u64,
    },
    InjectPhysicalEvdev {
        event: EvdevInputEvent,
    },
    DaemonStop,
    /// `IpcGateOp::SpawnConfinedReadOnlyCli` (`9`): Landlock-confined manual `@cli` execution.
    SpawnConfinedReadOnlyCli {
        session_id: String,
        payload: SpawnConfinedReadOnlyCliPayload,
    },
}

/// RPC response envelope returned by `daehan-gated --serve`.
#[derive(Debug, Clone, PartialEq)]
pub enum GateRpcResponse {
    StatusJson(String),
    ActionOutcome(Result<GateOutcome, String>),
    RollbackOutcome(Result<RollbackExecutionReceipt, String>),
    ChallengeIssued(Result<PendingApproval, String>),
    PendingChallenges(Vec<PendingApproval>),
    PreemptOutcome(PreemptEventReceipt),
    Stopping,
    Error(String),
    ConfinedCliOutcome(Result<SpawnConfinedReadOnlyCliResult, String>),
}

/// Runtime configuration for [`run_gate_server`].
#[derive(Debug, Clone)]
pub struct GateServerConfig {
    pub sandbox_root: PathBuf,
    pub state_root: PathBuf,
    pub agent_sock: PathBuf,
    pub approve_sock: PathBuf,
    pub daemon_hmac_key: [u8; 32],
    pub quota_policy: QuotaPolicy,
    pub helper_bin: Option<PathBuf>,
    pub landlock_helper_bin: Option<PathBuf>,
    /// Explicit test/simulation opt-in (`false` by default — FAIL-CLOSED in production!).
    pub allow_sim_cli_without_landlock: bool,
    pub runtime_dir: Option<PathBuf>,
    pub wayland_display: String,
    pub socket_timeout: Duration,
    pub tick_interval: Duration,
    pub watchdog_interval: Duration,
    pub max_requests: Option<u64>,
    pub escalate_tainted_virt_wayland: bool,
}

impl GateServerConfig {
    pub fn new(
        sandbox_root: impl Into<PathBuf>,
        state_root: impl Into<PathBuf>,
        agent_sock: impl Into<PathBuf>,
        approve_sock: impl Into<PathBuf>,
        daemon_hmac_key: [u8; 32],
    ) -> Self {
        Self {
            sandbox_root: sandbox_root.into(),
            state_root: state_root.into(),
            agent_sock: agent_sock.into(),
            approve_sock: approve_sock.into(),
            daemon_hmac_key,
            quota_policy: QuotaPolicy::default(),
            helper_bin: None,
            landlock_helper_bin: None,
            allow_sim_cli_without_landlock: false,
            runtime_dir: None,
            wayland_display: DEFAULT_VIRT_WAYLAND_DISPLAY.to_string(),
            socket_timeout: Duration::from_millis(GATE_IPC_DEFAULT_TIMEOUT_MS),
            tick_interval: Duration::from_millis(GATE_IPC_TICK_MS),
            watchdog_interval: Duration::from_millis(GATE_IPC_WATCHDOG_INTERVAL_MS),
            max_requests: None,
            escalate_tainted_virt_wayland: false,
        }
    }
}

/// Clean-shutdown summary returned by [`run_gate_server`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateServerSummary {
    pub daemon_pid: u32,
    pub agent_sock: String,
    pub approve_sock: String,
    pub requests_handled: u64,
    pub agent_requests: u64,
    pub approve_requests: u64,
    pub rejected_smuggling_attempts: u64,
    pub preemptions: u64,
    pub rollbacks: u64,
    pub seat0_uinput_opens: u64,
    pub helper_active: bool,
    pub wayland_display: String,
    pub evdev_watched_fds: u64,
    pub sd_notify_ready_sent: bool,
    pub sd_notify_watchdog_count: u64,
    pub sd_notify_stopping_sent: bool,
    pub stopped_cleanly: bool,
}

// =============================================================================
// DHG1 CRC32C Wire Framing (`[b"DHG1", len_le(u32 <= 65536), payload, crc32c_le]`)
// =============================================================================

/// Writes one CRC32C-framed `DHG1` packet onto `stream`.
pub fn write_ipc_frame<W: Write>(stream: &mut W, payload: &[u8]) -> Result<(), String> {
    if payload.is_empty() || payload.len() > GATE_IPC_MAX_PAYLOAD_BYTES {
        return Err(format!(
            "DHG1 frame payload length {} out of bounds (1..={})",
            payload.len(),
            GATE_IPC_MAX_PAYLOAD_BYTES
        ));
    }
    let len_le = (payload.len() as u32).to_le_bytes();
    let mut framed = Vec::with_capacity(8 + payload.len() + 4);
    framed.extend_from_slice(&GATE_IPC_MAGIC);
    framed.extend_from_slice(&len_le);
    framed.extend_from_slice(payload);
    let checksum = crc32c(&framed);
    framed.extend_from_slice(&checksum.to_le_bytes());

    stream
        .write_all(&framed)
        .map_err(|e| format!("DHG1 write failed: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("DHG1 flush failed: {e}"))?;
    Ok(())
}

/// Reads and CRC32C-verifies one `DHG1` packet from `stream`.
pub fn read_ipc_frame<R: Read>(stream: &mut R) -> Result<Vec<u8>, String> {
    let mut hdr = [0u8; 8];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("DHG1 header read failed: {e}"))?;
    if hdr[0..4] != GATE_IPC_MAGIC {
        return Err("DHG1 magic mismatch".into());
    }
    let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if payload_len == 0 || payload_len > GATE_IPC_MAX_PAYLOAD_BYTES {
        return Err(format!(
            "DHG1 payload length {payload_len} exceeds limit {GATE_IPC_MAX_PAYLOAD_BYTES}"
        ));
    }

    let mut body_and_crc = vec![0u8; payload_len + 4];
    stream
        .read_exact(&mut body_and_crc)
        .map_err(|e| format!("DHG1 payload read failed: {e}"))?;

    let payload = &body_and_crc[..payload_len];
    let expected_crc = u32::from_le_bytes([
        body_and_crc[payload_len],
        body_and_crc[payload_len + 1],
        body_and_crc[payload_len + 2],
        body_and_crc[payload_len + 3],
    ]);

    let mut crc_input = Vec::with_capacity(8 + payload_len);
    crc_input.extend_from_slice(&hdr);
    crc_input.extend_from_slice(payload);
    let actual_crc = crc32c(&crc_input);
    if actual_crc != expected_crc {
        return Err(format!(
            "DHG1 CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
        ));
    }

    Ok(payload.to_vec())
}

// =============================================================================
// Deterministic Pure-Rust Binary Codec (`0` External Crates, Lossless Bit Parity)
// =============================================================================

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }

    fn fixed(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let len = u32::try_from(bytes.len()).map_err(|_| "byte slice too large".to_string())?;
        self.u32(len);
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    fn str(&mut self, s: &str) -> Result<(), String> {
        self.bytes(s.as_bytes())
    }

    fn vec_f32(&mut self, vals: &[f32]) -> Result<(), String> {
        let len = u32::try_from(vals.len()).map_err(|_| "f32 vec too large".to_string())?;
        self.u32(len);
        for &v in vals {
            self.f32(v);
        }
        Ok(())
    }

    fn finish(self) -> Vec<u8> {
        self.buf
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.remaining() < n {
            return Err(format!(
                "truncated DHG1 payload: need {n} bytes, have {}",
                self.remaining()
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("invalid bool tag {other}")),
        }
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn array_16(&mut self) -> Result<[u8; 16], String> {
        let mut out = [0u8; 16];
        out.copy_from_slice(self.take(16)?);
        Ok(out)
    }

    fn array_32(&mut self) -> Result<[u8; 32], String> {
        let mut out = [0u8; 32];
        out.copy_from_slice(self.take(32)?);
        Ok(out)
    }

    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.u32()? as usize;
        if len > self.remaining() {
            return Err(format!(
                "DHG1 byte field length {len} exceeds remaining {}",
                self.remaining()
            ));
        }
        Ok(self.take(len)?.to_vec())
    }

    fn string(&mut self) -> Result<String, String> {
        let raw = self.bytes()?;
        String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in DHG1 string: {e}"))
    }

    fn vec_f32(&mut self) -> Result<Vec<f32>, String> {
        let len = self.u32()? as usize;
        let bytes_needed = len
            .checked_mul(4)
            .ok_or_else(|| "f32 vec size overflow".to_string())?;
        if bytes_needed > self.remaining() {
            return Err(format!(
                "DHG1 f32 vec ({bytes_needed} B) exceeds remaining {}",
                self.remaining()
            ));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.f32()?);
        }
        Ok(out)
    }

    fn ensure_eof(&self) -> Result<(), String> {
        if self.remaining() != 0 {
            return Err(format!("{} trailing bytes in DHG1 payload", self.remaining()));
        }
        Ok(())
    }
}

fn encode_bounded_gui_op(w: &mut BinWriter, op: &BoundedGuiOp) {
    match *op {
        BoundedGuiOp::PointerMove { x_px, y_px } => {
            w.u8(1);
            w.u16(x_px);
            w.u16(y_px);
        }
        BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
            w.u8(2);
            w.u8(button);
            w.u16(x_px);
            w.u16(y_px);
        }
        BoundedGuiOp::KeyTap { keycode } => {
            w.u8(3);
            w.u16(keycode);
        }
        BoundedGuiOp::ReleaseAll => {
            w.u8(4);
        }
    }
}

fn decode_bounded_gui_op(r: &mut BinReader<'_>) -> Result<BoundedGuiOp, String> {
    match r.u8()? {
        1 => Ok(BoundedGuiOp::PointerMove {
            x_px: r.u16()?,
            y_px: r.u16()?,
        }),
        2 => Ok(BoundedGuiOp::ButtonClick {
            button: r.u8()?,
            x_px: r.u16()?,
            y_px: r.u16()?,
        }),
        3 => Ok(BoundedGuiOp::KeyTap { keycode: r.u16()? }),
        4 => Ok(BoundedGuiOp::ReleaseAll),
        tag => Err(format!("unknown BoundedGuiOp tag {tag}")),
    }
}

fn encode_gui_motor_spec(w: &mut BinWriter, spec: &GuiMotorSpec) -> Result<(), String> {
    w.u8(spec.surface_mode.as_u8());
    w.str(&spec.wayland_display)?;
    w.str(&spec.seat_id)?;
    w.u64(spec.holdoff_cooldown_ms);
    let op_len = u32::try_from(spec.ops.len()).map_err(|_| "ops count overflow".to_string())?;
    w.u32(op_len);
    for op in &spec.ops {
        encode_bounded_gui_op(w, op);
    }
    Ok(())
}

fn decode_gui_motor_spec(r: &mut BinReader<'_>) -> Result<GuiMotorSpec, String> {
    let raw_mode = r.u8()?;
    let surface_mode = MotorSurfaceMode::from_u8(raw_mode)
        .ok_or_else(|| format!("unknown MotorSurfaceMode {raw_mode}"))?;
    let wayland_display = r.string()?;
    let seat_id = r.string()?;
    let holdoff_cooldown_ms = r.u64()?;
    let op_len = r.u32()? as usize;
    if op_len > r.remaining() {
        return Err("GuiMotorSpec ops length exceeds remaining bytes".into());
    }
    let mut ops = Vec::with_capacity(op_len);
    for _ in 0..op_len {
        ops.push(decode_bounded_gui_op(r)?);
    }
    Ok(GuiMotorSpec {
        surface_mode,
        ops,
        wayland_display,
        seat_id,
        holdoff_cooldown_ms,
    })
}

fn encode_action_packet(w: &mut BinWriter, pkt: &ActionPacket) -> Result<(), String> {
    match pkt {
        ActionPacket::ReadTelemetry { kind } => {
            w.u8(1);
            let k = match kind {
                TelemetryKind::CpuPsi => 0,
                TelemetryKind::MemPsi => 1,
                TelemetryKind::HugePagePool => 2,
                TelemetryKind::RingStats => 3,
            };
            w.u8(k);
        }
        ActionPacket::ScratchWrite { rel_path, contents } => {
            w.u8(2);
            w.str(rel_path)?;
            w.bytes(contents)?;
        }
        ActionPacket::MutateFiles { ops } => {
            w.u8(3);
            let len = u32::try_from(ops.len()).map_err(|_| "mutate ops overflow".to_string())?;
            w.u32(len);
            for op in ops {
                match op {
                    FileMutationOp::WriteFile {
                        rel_path,
                        contents,
                        mode,
                    } => {
                        w.u8(1);
                        w.str(rel_path)?;
                        w.bytes(contents)?;
                        match mode {
                            Some(m) => {
                                w.bool(true);
                                w.u32(*m);
                            }
                            None => w.bool(false),
                        }
                    }
                    FileMutationOp::DeleteFile { rel_path } => {
                        w.u8(2);
                        w.str(rel_path)?;
                    }
                }
            }
        }
        ActionPacket::ExecDirectSpec { spec } => {
            w.u8(4);
            match spec {
                SafeExecSpec::GitStatus { repo_rel_dir } => {
                    w.u8(1);
                    w.str(repo_rel_dir)?;
                }
                SafeExecSpec::GitDiff {
                    repo_rel_dir,
                    file_rel_path,
                } => {
                    w.u8(2);
                    w.str(repo_rel_dir)?;
                    match file_rel_path {
                        Some(f) => {
                            w.bool(true);
                            w.str(f)?;
                        }
                        None => w.bool(false),
                    }
                }
                SafeExecSpec::DfLocal { target_rel_dir } => {
                    w.u8(3);
                    w.str(target_rel_dir)?;
                }
                SafeExecSpec::UnameKernel => {
                    w.u8(4);
                }
            }
        }
        ActionPacket::DbusCall {
            service,
            method,
            unit,
        } => {
            w.u8(5);
            w.u8(match service {
                AllowedDbusService::Systemd1 => 0,
                AllowedDbusService::NetworkManager => 1,
            });
            w.u8(match method {
                AllowedDbusMethod::GetUnitState => 0,
                AllowedDbusMethod::ReloadUnit => 1,
                AllowedDbusMethod::GetConnectivity => 2,
            });
            w.str(unit)?;
        }
        ActionPacket::AtSpiQuery {
            app_id,
            role_filter,
        } => {
            w.u8(6);
            w.str(app_id)?;
            w.str(role_filter)?;
        }
        ActionPacket::ExternalSend {
            endpoint,
            payload_sha256,
        } => {
            w.u8(7);
            w.str(endpoint)?;
            w.fixed(payload_sha256);
        }
        ActionPacket::GuiMotorAct { spec } => {
            w.u8(8);
            encode_gui_motor_spec(w, spec)?;
        }
    }
    Ok(())
}

fn decode_action_packet(r: &mut BinReader<'_>) -> Result<ActionPacket, String> {
    match r.u8()? {
        1 => {
            let kind = match r.u8()? {
                0 => TelemetryKind::CpuPsi,
                1 => TelemetryKind::MemPsi,
                2 => TelemetryKind::HugePagePool,
                3 => TelemetryKind::RingStats,
                t => return Err(format!("unknown TelemetryKind tag {t}")),
            };
            Ok(ActionPacket::ReadTelemetry { kind })
        }
        2 => Ok(ActionPacket::ScratchWrite {
            rel_path: r.string()?,
            contents: r.bytes()?,
        }),
        3 => {
            let len = r.u32()? as usize;
            if len > r.remaining() {
                return Err("MutateFiles op count exceeds remaining bytes".into());
            }
            let mut ops = Vec::with_capacity(len);
            for _ in 0..len {
                match r.u8()? {
                    1 => {
                        let rel_path = r.string()?;
                        let contents = r.bytes()?;
                        let mode = if r.bool()? { Some(r.u32()?) } else { None };
                        ops.push(FileMutationOp::WriteFile {
                            rel_path,
                            contents,
                            mode,
                        });
                    }
                    2 => ops.push(FileMutationOp::DeleteFile {
                        rel_path: r.string()?,
                    }),
                    t => return Err(format!("unknown FileMutationOp tag {t}")),
                }
            }
            Ok(ActionPacket::MutateFiles { ops })
        }
        4 => {
            let spec = match r.u8()? {
                1 => SafeExecSpec::GitStatus {
                    repo_rel_dir: r.string()?,
                },
                2 => {
                    let repo_rel_dir = r.string()?;
                    let file_rel_path = if r.bool()? { Some(r.string()?) } else { None };
                    SafeExecSpec::GitDiff {
                        repo_rel_dir,
                        file_rel_path,
                    }
                }
                3 => SafeExecSpec::DfLocal {
                    target_rel_dir: r.string()?,
                },
                4 => SafeExecSpec::UnameKernel,
                t => return Err(format!("unknown SafeExecSpec tag {t}")),
            };
            Ok(ActionPacket::ExecDirectSpec { spec })
        }
        5 => {
            let service = match r.u8()? {
                0 => AllowedDbusService::Systemd1,
                1 => AllowedDbusService::NetworkManager,
                t => return Err(format!("unknown AllowedDbusService tag {t}")),
            };
            let method = match r.u8()? {
                0 => AllowedDbusMethod::GetUnitState,
                1 => AllowedDbusMethod::ReloadUnit,
                2 => AllowedDbusMethod::GetConnectivity,
                t => return Err(format!("unknown AllowedDbusMethod tag {t}")),
            };
            let unit = r.string()?;
            Ok(ActionPacket::DbusCall {
                service,
                method,
                unit,
            })
        }
        6 => Ok(ActionPacket::AtSpiQuery {
            app_id: r.string()?,
            role_filter: r.string()?,
        }),
        7 => Ok(ActionPacket::ExternalSend {
            endpoint: r.string()?,
            payload_sha256: r.array_32()?,
        }),
        8 => Ok(ActionPacket::GuiMotorAct {
            spec: decode_gui_motor_spec(r)?,
        }),
        t => Err(format!("unknown ActionPacket tag {t}")),
    }
}

fn encode_approval_token(w: &mut BinWriter, tok: &ApprovalToken) -> Result<(), String> {
    w.str(&tok.session_id)?;
    w.fixed(&tok.challenge_nonce);
    w.fixed(&tok.action_sha256);
    w.u64(tok.expires_mono_ms);
    w.fixed(&tok.hmac_sha256);
    Ok(())
}

fn decode_approval_token(r: &mut BinReader<'_>) -> Result<ApprovalToken, String> {
    Ok(ApprovalToken {
        session_id: r.string()?,
        challenge_nonce: r.array_16()?,
        action_sha256: r.array_32()?,
        expires_mono_ms: r.u64()?,
        hmac_sha256: r.array_32()?,
    })
}

fn encode_pending_approval(w: &mut BinWriter, p: &PendingApproval) -> Result<(), String> {
    w.str(&p.session_id)?;
    w.fixed(&p.challenge_nonce);
    w.fixed(&p.action_sha256);
    w.u64(p.expires_mono_ms);
    w.bool(p.consumed);
    Ok(())
}

fn decode_pending_approval(r: &mut BinReader<'_>) -> Result<PendingApproval, String> {
    Ok(PendingApproval {
        session_id: r.string()?,
        challenge_nonce: r.array_16()?,
        action_sha256: r.array_32()?,
        expires_mono_ms: r.u64()?,
        consumed: r.bool()?,
    })
}

fn encode_evdev_event(w: &mut BinWriter, ev: &EvdevInputEvent) {
    w.u16(ev.bus_type);
    w.u16(ev.vendor_id);
    w.u16(ev.product_id);
    w.u64(ev.event_mono_ms);
    w.u64(ev.epoll_dispatch_us);
}

fn decode_evdev_event(r: &mut BinReader<'_>) -> Result<EvdevInputEvent, String> {
    Ok(EvdevInputEvent {
        bus_type: r.u16()?,
        vendor_id: r.u16()?,
        product_id: r.u16()?,
        event_mono_ms: r.u64()?,
        epoll_dispatch_us: r.u64()?,
    })
}

fn encode_action_outcome_telemetry(
    w: &mut BinWriter,
    t: &ActionOutcomeTelemetry,
) -> Result<(), String> {
    w.str(&t.session_id)?;
    w.str(&t.tx_id)?;
    w.str(&t.snapshot_id)?;
    w.i32(t.exit_code);
    w.f64(t.visual_prediction_err);
    w.f64(t.tau_vis_err);
    w.f64(t.logit_norm_entropy);
    w.f64(t.hippocampus_grounded_sim);
    w.f64(t.estimated_wal_restore_ms);
    w.u32(t.model_num_layers);
    w.u32(t.cluster_tag);
    w.vec_f32(&t.hidden_post_norm)?;
    w.vec_f32(&t.correction_dir)?;
    Ok(())
}

fn decode_action_outcome_telemetry(r: &mut BinReader<'_>) -> Result<ActionOutcomeTelemetry, String> {
    Ok(ActionOutcomeTelemetry {
        session_id: r.string()?,
        tx_id: r.string()?,
        snapshot_id: r.string()?,
        exit_code: r.i32()?,
        visual_prediction_err: r.f64()?,
        tau_vis_err: r.f64()?,
        logit_norm_entropy: r.f64()?,
        hippocampus_grounded_sim: r.f64()?,
        estimated_wal_restore_ms: r.f64()?,
        model_num_layers: r.u32()?,
        cluster_tag: r.u32()?,
        hidden_post_norm: r.vec_f32()?,
        correction_dir: r.vec_f32()?,
    })
}

fn encode_gate_outcome(w: &mut BinWriter, out: &GateOutcome) -> Result<(), String> {
    match out {
        GateOutcome::TelemetryAllowed { summary } => {
            w.u8(1);
            w.str(summary)?;
        }
        GateOutcome::ScratchWritten {
            rel_path,
            bytes_written,
        } => {
            w.u8(2);
            w.str(rel_path)?;
            w.u64(*bytes_written as u64);
        }
        GateOutcome::TxCommitted(r) => {
            w.u8(3);
            w.str(&r.tx_id)?;
            w.str(&r.snapshot_id)?;
            w.u64(r.snapshot_bytes);
            w.u64(r.mutated_count as u64);
        }
        GateOutcome::ExecCompleted(e) => {
            w.u8(4);
            w.i32(e.exit_code);
            w.str(&e.stdout)?;
            w.str(&e.stderr)?;
        }
        GateOutcome::DbusDispatched { unit } => {
            w.u8(5);
            w.str(unit)?;
        }
        GateOutcome::AtSpiReturnedTainted {
            app_id,
            session_taint,
        } => {
            w.u8(6);
            w.str(app_id)?;
            w.u8(match session_taint {
                TaintTag::Clean => 0,
                TaintTag::Tainted => 1,
            });
        }
        GateOutcome::ExternalSendAuthorized { endpoint } => {
            w.u8(7);
            w.str(endpoint)?;
        }
        GateOutcome::GuiMotorExecuted(m) => {
            w.u8(8);
            w.u8(m.surface_mode.as_u8());
            w.str(&m.wayland_display)?;
            w.str(&m.seat_id)?;
            w.u64(m.ops_executed as u64);
            w.bool(m.preempted);
            w.bool(m.release_all_emitted);
            w.u64(m.stuck_keys as u64);
            w.bool(m.seat0_uinput_accessed);
            w.bool(m.seat0_interference);
            w.u64(m.holdoff_until_mono_ms);
            w.u64(m.preempt_total_us);
            w.bool(m.within_10ms_sla);
        }
    }
    Ok(())
}

fn decode_gate_outcome(r: &mut BinReader<'_>) -> Result<GateOutcome, String> {
    match r.u8()? {
        1 => Ok(GateOutcome::TelemetryAllowed {
            summary: r.string()?,
        }),
        2 => Ok(GateOutcome::ScratchWritten {
            rel_path: r.string()?,
            bytes_written: r.u64()? as usize,
        }),
        3 => Ok(GateOutcome::TxCommitted(CommitReceipt {
            tx_id: r.string()?,
            snapshot_id: r.string()?,
            snapshot_bytes: r.u64()?,
            mutated_count: r.u64()? as usize,
        })),
        4 => Ok(GateOutcome::ExecCompleted(DirectExecOutput {
            exit_code: r.i32()?,
            stdout: r.string()?,
            stderr: r.string()?,
        })),
        5 => Ok(GateOutcome::DbusDispatched { unit: r.string()? }),
        6 => {
            let app_id = r.string()?;
            let session_taint = match r.u8()? {
                0 => TaintTag::Clean,
                1 => TaintTag::Tainted,
                t => return Err(format!("unknown TaintTag {t}")),
            };
            Ok(GateOutcome::AtSpiReturnedTainted {
                app_id,
                session_taint,
            })
        }
        7 => Ok(GateOutcome::ExternalSendAuthorized {
            endpoint: r.string()?,
        }),
        8 => {
            let raw_mode = r.u8()?;
            let surface_mode = MotorSurfaceMode::from_u8(raw_mode)
                .ok_or_else(|| format!("unknown MotorSurfaceMode {raw_mode}"))?;
            Ok(GateOutcome::GuiMotorExecuted(MotorExecReceipt {
                surface_mode,
                wayland_display: r.string()?,
                seat_id: r.string()?,
                ops_executed: r.u64()? as usize,
                preempted: r.bool()?,
                release_all_emitted: r.bool()?,
                stuck_keys: r.u64()? as usize,
                seat0_uinput_accessed: r.bool()?,
                seat0_interference: r.bool()?,
                holdoff_until_mono_ms: r.u64()?,
                preempt_total_us: r.u64()?,
                within_10ms_sla: r.bool()?,
            }))
        }
        t => Err(format!("unknown GateOutcome tag {t}")),
    }
}

fn encode_failure_episode(w: &mut BinWriter, ep: &FailureEpisodeRecord) -> Result<(), String> {
    w.str(&ep.tx_id)?;
    w.str(&ep.session_id)?;
    w.u32(ep.target_layer_idx);
    w.u32(ep.model_num_layers);
    w.u32(ep.cluster_tag);
    w.i32(ep.exit_code);
    w.u32(ep.rollback_elapsed_ms);
    w.u16(ep.sleep_priority_q16);
    w.vec_f32(&ep.hidden_post_norm)?;
    w.vec_f32(&ep.correction_dir)?;
    w.u32(ep.record_crc32c);
    Ok(())
}

fn decode_failure_episode(r: &mut BinReader<'_>) -> Result<FailureEpisodeRecord, String> {
    let ep = FailureEpisodeRecord {
        tx_id: r.string()?,
        session_id: r.string()?,
        target_layer_idx: r.u32()?,
        model_num_layers: r.u32()?,
        cluster_tag: r.u32()?,
        exit_code: r.i32()?,
        rollback_elapsed_ms: r.u32()?,
        sleep_priority_q16: r.u16()?,
        hidden_post_norm: r.vec_f32()?,
        correction_dir: r.vec_f32()?,
        record_crc32c: r.u32()?,
    };
    if !ep.verify_crc32c() {
        return Err("FailureEpisodeRecord failed CRC32C/finite invariant check".into());
    }
    Ok(ep)
}

fn encode_rollback_receipt(w: &mut BinWriter, rb: &RollbackExecutionReceipt) -> Result<(), String> {
    w.bool(rb.decision.trigger_rollback);
    w.bool(rb.decision.within_240ms_sla);
    w.bool(rb.decision.emit_sleep_episode);
    w.u16(rb.decision.sleep_priority_q16);
    w.bool(rb.rolled_back);
    w.u64(rb.terminated_processes as u64);
    w.u64(rb.restored_existed as u64);
    w.u64(rb.unlinked_created as u64);
    w.u64(rb.preimage_sha256_verified as u64);
    w.u64(rb.orphan_tombstones as u64);
    w.f64(rb.rollback_elapsed_ms);
    w.bool(rb.within_240ms_sla);
    match &rb.failure_episode {
        Some(ep) => {
            w.bool(true);
            encode_failure_episode(w, ep)?;
        }
        None => w.bool(false),
    }
    Ok(())
}

fn decode_rollback_receipt(r: &mut BinReader<'_>) -> Result<RollbackExecutionReceipt, String> {
    let decision = MetacognitiveRollbackDecision {
        trigger_rollback: r.bool()?,
        within_240ms_sla: r.bool()?,
        emit_sleep_episode: r.bool()?,
        sleep_priority_q16: r.u16()?,
    };
    let rolled_back = r.bool()?;
    let terminated_processes = r.u64()? as usize;
    let restored_existed = r.u64()? as usize;
    let unlinked_created = r.u64()? as usize;
    let preimage_sha256_verified = r.u64()? as usize;
    let orphan_tombstones = r.u64()? as usize;
    let rollback_elapsed_ms = r.f64()?;
    let within_240ms_sla = r.bool()?;
    let failure_episode = if r.bool()? {
        Some(decode_failure_episode(r)?)
    } else {
        None
    };
    Ok(RollbackExecutionReceipt {
        decision,
        rolled_back,
        terminated_processes,
        restored_existed,
        unlinked_created,
        preimage_sha256_verified,
        orphan_tombstones,
        rollback_elapsed_ms,
        within_240ms_sla,
        failure_episode,
    })
}

fn encode_preempt_receipt(w: &mut BinWriter, rec: &PreemptEventReceipt) -> Result<(), String> {
    w.u8(rec.surface_mode.as_u8());
    w.bool(rec.is_virtual_self_event);
    w.bool(rec.preempted);
    w.u64(rec.released_key_count as u64);
    w.u64(rec.remaining_stuck_keys as u64);
    let len = u32::try_from(rec.emitted_ops.len()).map_err(|_| "emitted_ops overflow".to_string())?;
    w.u32(len);
    for op in &rec.emitted_ops {
        encode_bounded_gui_op(w, op);
    }
    w.u64(rec.holdoff_until_mono_ms);
    w.u64(rec.preempt_total_us);
    w.bool(rec.within_10ms_sla);
    w.bool(rec.decision.allow_actuation);
    w.bool(rec.decision.yield_active);
    w.bool(rec.decision.emit_all_keys_up);
    w.f64(rec.decision.preempt_total_ms);
    w.bool(rec.decision.within_10ms_sla);
    w.bool(rec.decision.seat0_interference);
    Ok(())
}

fn decode_preempt_receipt(r: &mut BinReader<'_>) -> Result<PreemptEventReceipt, String> {
    let raw_mode = r.u8()?;
    let surface_mode = MotorSurfaceMode::from_u8(raw_mode)
        .ok_or_else(|| format!("unknown MotorSurfaceMode {raw_mode}"))?;
    let is_virtual_self_event = r.bool()?;
    let preempted = r.bool()?;
    let released_key_count = r.u64()? as usize;
    let remaining_stuck_keys = r.u64()? as usize;
    let op_len = r.u32()? as usize;
    if op_len > r.remaining() {
        return Err("PreemptEventReceipt emitted_ops length exceeds remaining bytes".into());
    }
    let mut emitted_ops = Vec::with_capacity(op_len);
    for _ in 0..op_len {
        emitted_ops.push(decode_bounded_gui_op(r)?);
    }
    let holdoff_until_mono_ms = r.u64()?;
    let preempt_total_us = r.u64()?;
    let within_10ms_sla = r.bool()?;
    let decision = MotorReflexDecision {
        allow_actuation: r.bool()?,
        yield_active: r.bool()?,
        emit_all_keys_up: r.bool()?,
        preempt_total_ms: r.f64()?,
        within_10ms_sla: r.bool()?,
        seat0_interference: r.bool()?,
    };
    Ok(PreemptEventReceipt {
        surface_mode,
        is_virtual_self_event,
        preempted,
        released_key_count,
        remaining_stuck_keys,
        emitted_ops,
        holdoff_until_mono_ms,
        preempt_total_us,
        within_10ms_sla,
        decision,
    })
}

pub fn encode_rpc_request(req: &GateRpcRequest) -> Result<Vec<u8>, String> {
    let mut w = BinWriter::new();
    match req {
        GateRpcRequest::PingStatus => w.u8(1),
        GateRpcRequest::SubmitAction {
            session_id,
            packet,
            approval,
            now_mono_ms,
        } => {
            w.u8(2);
            w.str(session_id)?;
            encode_action_packet(&mut w, packet)?;
            match approval {
                Some(tok) => {
                    w.bool(true);
                    encode_approval_token(&mut w, tok)?;
                }
                None => w.bool(false),
            }
            w.u64(*now_mono_ms);
        }
        GateRpcRequest::EvaluateAndRollback {
            tx_id,
            snapshot_id,
            session_id,
            model_num_layers,
            cluster_tag,
            outcome,
            hidden_post_norm,
            correction_dir,
        } => {
            w.u8(3);
            w.str(tx_id)?;
            w.str(snapshot_id)?;
            w.str(session_id)?;
            w.u32(*model_num_layers);
            w.u32(*cluster_tag);
            encode_action_outcome_telemetry(&mut w, outcome)?;
            w.vec_f32(hidden_post_norm)?;
            w.vec_f32(correction_dir)?;
        }
        GateRpcRequest::IssueChallenge {
            session_id,
            packet,
            now_mono_ms,
            ttl_ms,
        } => {
            w.u8(4);
            w.str(session_id)?;
            encode_action_packet(&mut w, packet)?;
            w.u64(*now_mono_ms);
            w.u64(*ttl_ms);
        }
        GateRpcRequest::ListPendingChallenges => w.u8(5),
        GateRpcRequest::ApproveAndSubmit {
            session_id,
            packet,
            token,
            now_mono_ms,
        } => {
            w.u8(6);
            w.str(session_id)?;
            encode_action_packet(&mut w, packet)?;
            encode_approval_token(&mut w, token)?;
            w.u64(*now_mono_ms);
        }
        GateRpcRequest::InjectPhysicalEvdev { event } => {
            w.u8(7);
            encode_evdev_event(&mut w, event);
        }
        GateRpcRequest::DaemonStop => w.u8(8),
        GateRpcRequest::SpawnConfinedReadOnlyCli {
            session_id,
            payload,
        } => {
            w.u8(IpcGateOp::SpawnConfinedReadOnlyCli.as_u8());
            w.str(session_id)?;
            let encoded = payload
                .encode_bytes()
                .map_err(|e| format!("SpawnConfinedReadOnlyCli encode failed: {e}"))?;
            w.bytes(&encoded)?;
        }
    }
    Ok(w.finish())
}

pub fn decode_rpc_request(bytes: &[u8]) -> Result<GateRpcRequest, String> {
    let mut r = BinReader::new(bytes);
    let req = match r.u8()? {
        1 => GateRpcRequest::PingStatus,
        2 => {
            let session_id = r.string()?;
            let packet = decode_action_packet(&mut r)?;
            let approval = if r.bool()? {
                Some(decode_approval_token(&mut r)?)
            } else {
                None
            };
            let now_mono_ms = r.u64()?;
            GateRpcRequest::SubmitAction {
                session_id,
                packet,
                approval,
                now_mono_ms,
            }
        }
        3 => GateRpcRequest::EvaluateAndRollback {
            tx_id: r.string()?,
            snapshot_id: r.string()?,
            session_id: r.string()?,
            model_num_layers: r.u32()?,
            cluster_tag: r.u32()?,
            outcome: decode_action_outcome_telemetry(&mut r)?,
            hidden_post_norm: r.vec_f32()?,
            correction_dir: r.vec_f32()?,
        },
        4 => GateRpcRequest::IssueChallenge {
            session_id: r.string()?,
            packet: decode_action_packet(&mut r)?,
            now_mono_ms: r.u64()?,
            ttl_ms: r.u64()?,
        },
        5 => GateRpcRequest::ListPendingChallenges,
        6 => GateRpcRequest::ApproveAndSubmit {
            session_id: r.string()?,
            packet: decode_action_packet(&mut r)?,
            token: decode_approval_token(&mut r)?,
            now_mono_ms: r.u64()?,
        },
        7 => GateRpcRequest::InjectPhysicalEvdev {
            event: decode_evdev_event(&mut r)?,
        },
        8 => GateRpcRequest::DaemonStop,
        9 => {
            let session_id = r.string()?;
            let raw_payload = r.bytes()?;
            let payload = SpawnConfinedReadOnlyCliPayload::decode_bytes(&raw_payload)
                .map_err(|e| format!("SpawnConfinedReadOnlyCli decode failed: {e}"))?;
            GateRpcRequest::SpawnConfinedReadOnlyCli {
                session_id,
                payload,
            }
        }
        tag => return Err(format!("unknown GateRpcRequest tag {tag}")),
    };
    r.ensure_eof()?;
    Ok(req)
}

pub fn encode_rpc_response(resp: &GateRpcResponse) -> Result<Vec<u8>, String> {
    let mut w = BinWriter::new();
    match resp {
        GateRpcResponse::StatusJson(s) => {
            w.u8(1);
            w.str(s)?;
        }
        GateRpcResponse::ActionOutcome(res) => {
            w.u8(2);
            match res {
                Ok(out) => {
                    w.bool(true);
                    encode_gate_outcome(&mut w, out)?;
                }
                Err(msg) => {
                    w.bool(false);
                    w.str(msg)?;
                }
            }
        }
        GateRpcResponse::RollbackOutcome(res) => {
            w.u8(3);
            match res {
                Ok(rb) => {
                    w.bool(true);
                    encode_rollback_receipt(&mut w, rb)?;
                }
                Err(msg) => {
                    w.bool(false);
                    w.str(msg)?;
                }
            }
        }
        GateRpcResponse::ChallengeIssued(res) => {
            w.u8(4);
            match res {
                Ok(pending) => {
                    w.bool(true);
                    encode_pending_approval(&mut w, pending)?;
                }
                Err(msg) => {
                    w.bool(false);
                    w.str(msg)?;
                }
            }
        }
        GateRpcResponse::PendingChallenges(items) => {
            w.u8(5);
            let len = u32::try_from(items.len()).map_err(|_| "pending list overflow".to_string())?;
            w.u32(len);
            for item in items {
                encode_pending_approval(&mut w, item)?;
            }
        }
        GateRpcResponse::PreemptOutcome(rec) => {
            w.u8(6);
            encode_preempt_receipt(&mut w, rec)?;
        }
        GateRpcResponse::Stopping => {
            w.u8(7);
        }
        GateRpcResponse::Error(msg) => {
            w.u8(8);
            w.str(msg)?;
        }
        GateRpcResponse::ConfinedCliOutcome(res) => {
            w.u8(9);
            match res {
                Ok(out) => {
                    w.bool(true);
                    w.u64(out.request_id);
                    w.i32(out.exit_code);
                    w.bool(out.landlock_enforced);
                    w.str(&out.redacted_stdout_utf8)?;
                    w.str(&out.redacted_stderr_utf8)?;
                }
                Err(msg) => {
                    w.bool(false);
                    w.str(msg)?;
                }
            }
        }
    }
    Ok(w.finish())
}

pub fn decode_rpc_response(bytes: &[u8]) -> Result<GateRpcResponse, String> {
    let mut r = BinReader::new(bytes);
    let resp = match r.u8()? {
        1 => GateRpcResponse::StatusJson(r.string()?),
        2 => {
            if r.bool()? {
                GateRpcResponse::ActionOutcome(Ok(decode_gate_outcome(&mut r)?))
            } else {
                GateRpcResponse::ActionOutcome(Err(r.string()?))
            }
        }
        3 => {
            if r.bool()? {
                GateRpcResponse::RollbackOutcome(Ok(decode_rollback_receipt(&mut r)?))
            } else {
                GateRpcResponse::RollbackOutcome(Err(r.string()?))
            }
        }
        4 => {
            if r.bool()? {
                GateRpcResponse::ChallengeIssued(Ok(decode_pending_approval(&mut r)?))
            } else {
                GateRpcResponse::ChallengeIssued(Err(r.string()?))
            }
        }
        5 => {
            let len = r.u32()? as usize;
            if len > r.remaining() {
                return Err("PendingChallenges count exceeds remaining bytes".into());
            }
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(decode_pending_approval(&mut r)?);
            }
            GateRpcResponse::PendingChallenges(items)
        }
        6 => GateRpcResponse::PreemptOutcome(decode_preempt_receipt(&mut r)?),
        7 => GateRpcResponse::Stopping,
        8 => GateRpcResponse::Error(r.string()?),
        9 => {
            if r.bool()? {
                GateRpcResponse::ConfinedCliOutcome(Ok(SpawnConfinedReadOnlyCliResult {
                    request_id: r.u64()?,
                    exit_code: r.i32()?,
                    landlock_enforced: r.bool()?,
                    redacted_stdout_utf8: r.string()?,
                    redacted_stderr_utf8: r.string()?,
                }))
            } else {
                GateRpcResponse::ConfinedCliOutcome(Err(r.string()?))
            }
        }
        tag => return Err(format!("unknown GateRpcResponse tag {tag}")),
    };
    r.ensure_eof()?;
    Ok(resp)
}

// =============================================================================
// Platform Transport Abstraction (`AF_UNIX` 0700/0600 on Unix; `127.0.0.1` on Windows)
// =============================================================================

#[cfg(unix)]
mod transport {
    use std::fs::{self, DirBuilder, Permissions};
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    pub struct BoundEndpoint {
        listener: UnixListener,
        path: PathBuf,
    }

    fn current_euid() -> Option<u32> {
        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("Uid:") {
                    let mut cols = rest.split_whitespace();
                    let _real = cols.next();
                    if let Some(eff) = cols.next().and_then(|v| v.parse::<u32>().ok()) {
                        return Some(eff);
                    }
                }
            }
        }
        fs::metadata("/proc/self").ok().map(|m| m.uid())
    }

    impl BoundEndpoint {
        pub fn bind(path: &Path) -> Result<Self, String> {
            let parent = path
                .parent()
                .ok_or_else(|| format!("socket path '{}' has no parent dir", path.display()))?;
            if let Ok(pmeta) = fs::symlink_metadata(parent) {
                if pmeta.file_type().is_symlink() {
                    return Err(format!(
                        "refusing symlinked socket parent dir '{}'",
                        parent.display()
                    ));
                }
            }
            // GATE-09: Create parent directory with 0700 atomically via DirBuilderExt so
            // bind() never exposes a socket inside a world-traversable directory.
            DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)
                .map_err(|e| format!("failed to create socket dir '{}': {e}", parent.display()))?;
            fs::set_permissions(parent, Permissions::from_mode(0o700)).map_err(|e| {
                format!(
                    "failed to set 0700 permissions on socket dir '{}': {e}",
                    parent.display()
                )
            })?;
            let pmeta = fs::symlink_metadata(parent)
                .map_err(|e| format!("failed to stat socket dir '{}': {e}", parent.display()))?;
            if pmeta.file_type().is_symlink() || !pmeta.file_type().is_dir() {
                return Err(format!(
                    "socket parent '{}' is not a real directory",
                    parent.display()
                ));
            }
            if let Some(euid) = current_euid() {
                if pmeta.uid() != euid {
                    return Err(format!(
                        "socket parent '{}' owner UID {} does not match process UID {}",
                        parent.display(),
                        pmeta.uid(),
                        euid
                    ));
                }
            }

            match fs::symlink_metadata(path) {
                Ok(meta) => {
                    if !meta.file_type().is_socket() {
                        return Err(format!(
                            "refusing to remove non-socket path '{}'",
                            path.display()
                        ));
                    }
                    // GATE-09: Unlink stale socket ONLY on ECONNREFUSED (never on EAGAIN / full backlog!).
                    match UnixStream::connect(path) {
                        Ok(_) => {
                            return Err(format!(
                                "socket '{}' is already bound by an active daemon",
                                path.display()
                            ));
                        }
                        Err(e) if e.kind() == ErrorKind::ConnectionRefused => {
                            fs::remove_file(path).map_err(|re| {
                                format!("failed to unlink stale socket '{}': {re}", path.display())
                            })?;
                        }
                        Err(e) => {
                            return Err(format!(
                                "socket '{}' is active or busy (refusing unlink on non-ECONNREFUSED error: {e})",
                                path.display()
                            ));
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(format!(
                        "failed to stat socket path '{}': {e}",
                        path.display()
                    ));
                }
            }

            let listener = UnixListener::bind(path)
                .map_err(|e| format!("UnixListener::bind('{}') failed: {e}", path.display()))?;
            fs::set_permissions(path, Permissions::from_mode(0o600)).map_err(|e| {
                let _ = fs::remove_file(path);
                format!(
                    "failed to set 0600 permissions on socket '{}': {e}",
                    path.display()
                )
            })?;
            listener
                .set_nonblocking(true)
                .map_err(|e| format!("set_nonblocking failed on '{}': {e}", path.display()))?;
            Ok(Self {
                listener,
                path: path.to_path_buf(),
            })
        }

        pub fn try_accept(&self, timeout: Duration) -> Result<Option<EndpointStream>, String> {
            match self.listener.accept() {
                Ok((stream, _addr)) => {
                    stream
                        .set_nonblocking(false)
                        .map_err(|e| format!("accepted socket set_nonblocking(false) failed: {e}"))?;
                    stream
                        .set_read_timeout(Some(timeout))
                        .map_err(|e| format!("accepted socket set_read_timeout failed: {e}"))?;
                    stream
                        .set_write_timeout(Some(timeout))
                        .map_err(|e| format!("accepted socket set_write_timeout failed: {e}"))?;
                    Ok(Some(EndpointStream { inner: stream }))
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
                Err(e) => Err(format!(
                    "accept failed on '{}': {e}",
                    self.path.display()
                )),
            }
        }
    }

    impl Drop for BoundEndpoint {
        fn drop(&mut self) {
            if let Ok(meta) = fs::symlink_metadata(&self.path) {
                if meta.file_type().is_socket() {
                    let _ = fs::remove_file(&self.path);
                }
            }
        }
    }

    pub struct EndpointStream {
        inner: UnixStream,
    }

    impl EndpointStream {
        pub fn connect(path: &Path, timeout: Duration) -> Result<Self, String> {
            let stream = UnixStream::connect(path)
                .map_err(|e| format!("UnixStream::connect('{}') failed: {e}", path.display()))?;
            stream
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("client set_read_timeout failed: {e}"))?;
            stream
                .set_write_timeout(Some(timeout))
                .map_err(|e| format!("client set_write_timeout failed: {e}"))?;
            Ok(Self { inner: stream })
        }

        pub fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
            self.inner.set_read_timeout(timeout)
        }
    }

    impl Read for EndpointStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl Write for EndpointStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    pub fn verify_endpoint_ready(path: &Path) -> Result<(), String> {
        let meta = fs::symlink_metadata(path).map_err(|e| {
            format!(
                "gate socket '{}' not ready: {e}",
                path.display()
            )
        })?;
        if !meta.file_type().is_socket() {
            return Err(format!("'{}' is not a Unix domain socket", path.display()));
        }
        Ok(())
    }
}

#[cfg(not(unix))]
mod transport {
    use std::fs::{self, OpenOptions};
    use std::io::{ErrorKind, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use crate::crypto::{ct_eq_32, from_hex_32, generate_ephemeral_key_32, to_hex};

    static DESC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    pub struct BoundEndpoint {
        listener: TcpListener,
        descriptor_path: PathBuf,
        auth_secret: [u8; 32],
    }

    impl BoundEndpoint {
        pub fn bind(path: &Path) -> Result<Self, String> {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!(
                            "failed to create loopback descriptor dir '{}': {e}",
                            parent.display()
                        )
                    })?;
                }
            }
            let auth_secret = generate_ephemeral_key_32()?;
            let listener = TcpListener::bind("127.0.0.1:0")
                .map_err(|e| format!("TcpListener::bind(127.0.0.1:0) failed: {e}"))?;
            let local_addr = listener
                .local_addr()
                .map_err(|e| format!("local_addr failed: {e}"))?;
            listener
                .set_nonblocking(true)
                .map_err(|e| format!("TcpListener set_nonblocking failed: {e}"))?;

            let seq = DESC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
            {
                let mut f = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)
                    .map_err(|e| {
                        format!(
                            "failed creating loopback descriptor '{}': {e}",
                            tmp_path.display()
                        )
                    })?;
                if let Err(e) = f.write_all(format!("{local_addr} {}\n", to_hex(&auth_secret)).as_bytes()) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(format!(
                        "failed writing loopback descriptor '{}': {e}",
                        tmp_path.display()
                    ));
                }
            }
            let _ = fs::remove_file(path);
            fs::rename(&tmp_path, path).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                format!(
                    "failed publishing loopback descriptor '{}': {e}",
                    path.display()
                )
            })?;

            Ok(Self {
                listener,
                descriptor_path: path.to_path_buf(),
                auth_secret,
            })
        }

        pub fn try_accept(&self, timeout: Duration) -> Result<Option<EndpointStream>, String> {
            match self.listener.accept() {
                Ok((mut stream, peer)) => {
                    if !peer.ip().is_loopback() {
                        return Ok(None);
                    }
                    stream
                        .set_nonblocking(false)
                        .map_err(|e| format!("accepted tcp set_nonblocking(false) failed: {e}"))?;
                    let _ = stream.set_nodelay(true);
                    // GATE-09: Verify per-boot CSPRNG loopback secret before accepting any frame.
                    let hs_timeout = timeout.min(Duration::from_millis(500));
                    let _ = stream.set_read_timeout(Some(hs_timeout));
                    let mut provided = [0u8; 32];
                    if stream.read_exact(&mut provided).is_err()
                        || !ct_eq_32(&provided, &self.auth_secret)
                    {
                        return Ok(None);
                    }
                    stream
                        .set_read_timeout(Some(timeout))
                        .map_err(|e| format!("accepted tcp set_read_timeout failed: {e}"))?;
                    stream
                        .set_write_timeout(Some(timeout))
                        .map_err(|e| format!("accepted tcp set_write_timeout failed: {e}"))?;
                    Ok(Some(EndpointStream { inner: stream }))
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
                Err(e) => Err(format!(
                    "tcp accept failed on '{}': {e}",
                    self.descriptor_path.display()
                )),
            }
        }
    }

    impl Drop for BoundEndpoint {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.descriptor_path);
        }
    }

    pub struct EndpointStream {
        inner: TcpStream,
    }

    fn read_loopback_endpoint(path: &Path) -> Result<(SocketAddr, [u8; 32]), String> {
        let raw = fs::read_to_string(path).map_err(|e| {
            format!(
                "failed reading loopback endpoint descriptor '{}': {e}",
                path.display()
            )
        })?;
        let trimmed = raw.trim();
        let mut parts = trimmed.split_whitespace();
        let addr_str = parts.next().ok_or_else(|| {
            format!("empty loopback endpoint descriptor '{}'", path.display())
        })?;
        let secret_hex = parts.next().ok_or_else(|| {
            format!(
                "loopback endpoint descriptor '{}' missing auth secret",
                path.display()
            )
        })?;
        let addr: SocketAddr = addr_str.parse().map_err(|e| {
            format!(
                "invalid loopback address '{}' in '{}': {e}",
                addr_str,
                path.display()
            )
        })?;
        if !addr.ip().is_loopback() {
            return Err(format!(
                "refusing non-loopback gate endpoint address '{}'",
                addr
            ));
        }
        let secret = from_hex_32(secret_hex).ok_or_else(|| {
            format!(
                "invalid loopback auth secret in '{}'",
                path.display()
            )
        })?;
        Ok((addr, secret))
    }

    impl EndpointStream {
        pub fn connect(path: &Path, timeout: Duration) -> Result<Self, String> {
            let (addr, secret) = read_loopback_endpoint(path)?;
            let mut stream = TcpStream::connect_timeout(&addr, timeout)
                .map_err(|e| format!("TcpStream::connect_timeout({addr}) failed: {e}"))?;
            let _ = stream.set_nodelay(true);
            stream
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("client set_read_timeout failed: {e}"))?;
            stream
                .set_write_timeout(Some(timeout))
                .map_err(|e| format!("client set_write_timeout failed: {e}"))?;
            stream
                .write_all(&secret)
                .and_then(|()| stream.flush())
                .map_err(|e| format!("loopback auth secret write failed: {e}"))?;
            Ok(Self { inner: stream })
        }

        pub fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
            self.inner.set_read_timeout(timeout)
        }
    }

    impl Read for EndpointStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl Write for EndpointStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.inner.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    pub fn verify_endpoint_ready(path: &Path) -> Result<(), String> {
        let _ = read_loopback_endpoint(path)?;
        Ok(())
    }
}

// =============================================================================
// Client (`GateSocketClient`)
// =============================================================================

/// Typed CRC32C-framed RPC client bound to either `agent.sock` or `approve.sock`.
#[derive(Debug, Clone)]
pub struct GateSocketClient {
    channel: ChannelKind,
    endpoint_path: PathBuf,
    timeout: Duration,
}

impl GateSocketClient {
    /// Connects a typed client to the unprivileged `agent.sock` endpoint.
    pub fn connect_agent(path: impl AsRef<Path>, timeout: Duration) -> Result<Self, String> {
        let p = path.as_ref();
        let _ = AgentChannel::with_path(p.to_string_lossy().into_owned())
            .map_err(|e| e.to_string())?;
        transport::verify_endpoint_ready(p)?;
        Ok(Self {
            channel: ChannelKind::AgentSock,
            endpoint_path: p.to_path_buf(),
            timeout,
        })
    }

    /// Connects a typed client to the privileged operator `approve.sock` endpoint.
    pub fn connect_approve(path: impl AsRef<Path>, timeout: Duration) -> Result<Self, String> {
        let p = path.as_ref();
        let _ = ApproveChannel::new(p.to_string_lossy().into_owned(), [0u8; 32])
            .map_err(|e| e.to_string())?;
        transport::verify_endpoint_ready(p)?;
        Ok(Self {
            channel: ChannelKind::ApproveSock,
            endpoint_path: p.to_path_buf(),
            timeout,
        })
    }

    #[must_use]
    pub const fn channel_kind(&self) -> ChannelKind {
        self.channel
    }

    #[must_use]
    pub fn endpoint_path(&self) -> &Path {
        &self.endpoint_path
    }

    /// Sends one `DHG1` CRC32C-framed [`GateRpcRequest`] and decodes [`GateRpcResponse`].
    pub fn send_request(&mut self, req: &GateRpcRequest) -> Result<GateRpcResponse, String> {
        let payload = encode_rpc_request(req)?;
        let mut stream = transport::EndpointStream::connect(&self.endpoint_path, self.timeout)?;
        write_ipc_frame(&mut stream, &payload)?;
        let resp_bytes = read_ipc_frame(&mut stream)?;
        decode_rpc_response(&resp_bytes)
    }

    pub fn ping_status(&mut self) -> Result<String, String> {
        match self.send_request(&GateRpcRequest::PingStatus)? {
            GateRpcResponse::StatusJson(s) => Ok(s),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected PingStatus response: {other:?}")),
        }
    }

    pub fn submit_action(
        &mut self,
        session_id: impl Into<String>,
        packet: ActionPacket,
        approval: Option<ApprovalToken>,
        now_mono_ms: u64,
    ) -> Result<GateOutcome, String> {
        let req = GateRpcRequest::SubmitAction {
            session_id: session_id.into(),
            packet,
            approval,
            now_mono_ms,
        };
        match self.send_request(&req)? {
            GateRpcResponse::ActionOutcome(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected SubmitAction response: {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_and_rollback(
        &mut self,
        tx_id: impl Into<String>,
        snapshot_id: impl Into<String>,
        session_id: impl Into<String>,
        model_num_layers: u32,
        cluster_tag: u32,
        outcome: ActionOutcomeTelemetry,
        hidden_post_norm: Vec<f32>,
        correction_dir: Vec<f32>,
    ) -> Result<RollbackExecutionReceipt, String> {
        let req = GateRpcRequest::EvaluateAndRollback {
            tx_id: tx_id.into(),
            snapshot_id: snapshot_id.into(),
            session_id: session_id.into(),
            model_num_layers,
            cluster_tag,
            outcome,
            hidden_post_norm,
            correction_dir,
        };
        match self.send_request(&req)? {
            GateRpcResponse::RollbackOutcome(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected EvaluateAndRollback response: {other:?}")),
        }
    }

    pub fn issue_challenge(
        &mut self,
        session_id: impl Into<String>,
        packet: ActionPacket,
        now_mono_ms: u64,
        ttl_ms: u64,
    ) -> Result<PendingApproval, String> {
        let req = GateRpcRequest::IssueChallenge {
            session_id: session_id.into(),
            packet,
            now_mono_ms,
            ttl_ms,
        };
        match self.send_request(&req)? {
            GateRpcResponse::ChallengeIssued(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected IssueChallenge response: {other:?}")),
        }
    }

    pub fn list_pending_challenges(&mut self) -> Result<Vec<PendingApproval>, String> {
        match self.send_request(&GateRpcRequest::ListPendingChallenges)? {
            GateRpcResponse::PendingChallenges(items) => Ok(items),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!(
                "unexpected ListPendingChallenges response: {other:?}"
            )),
        }
    }

    pub fn approve_and_submit(
        &mut self,
        session_id: impl Into<String>,
        packet: ActionPacket,
        token: ApprovalToken,
        now_mono_ms: u64,
    ) -> Result<GateOutcome, String> {
        let req = GateRpcRequest::ApproveAndSubmit {
            session_id: session_id.into(),
            packet,
            token,
            now_mono_ms,
        };
        match self.send_request(&req)? {
            GateRpcResponse::ActionOutcome(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected ApproveAndSubmit response: {other:?}")),
        }
    }

    pub fn inject_physical_evdev(
        &mut self,
        event: EvdevInputEvent,
    ) -> Result<PreemptEventReceipt, String> {
        let req = GateRpcRequest::InjectPhysicalEvdev { event };
        match self.send_request(&req)? {
            GateRpcResponse::PreemptOutcome(rec) => Ok(rec),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected InjectPhysicalEvdev response: {other:?}")),
        }
    }

    pub fn request_stop(&mut self) -> Result<(), String> {
        match self.send_request(&GateRpcRequest::DaemonStop)? {
            GateRpcResponse::Stopping => Ok(()),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected DaemonStop response: {other:?}")),
        }
    }

    pub fn spawn_confined_readonly_cli(
        &mut self,
        session_id: impl Into<String>,
        payload: SpawnConfinedReadOnlyCliPayload,
    ) -> Result<SpawnConfinedReadOnlyCliResult, String> {
        let req = GateRpcRequest::SpawnConfinedReadOnlyCli {
            session_id: session_id.into(),
            payload,
        };
        match self.send_request(&req)? {
            GateRpcResponse::ConfinedCliOutcome(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected SpawnConfinedReadOnlyCli response: {other:?}")),
        }
    }
}

// =============================================================================
// Resident Dual-Socket Server (`run_gate_server`)
// =============================================================================

const MAX_TRACKED_TX_OWNERS: usize = 512;

struct ServerCounters {
    requests_handled: u64,
    agent_requests: u64,
    approve_requests: u64,
    rejected_smuggling_attempts: u64,
    rollbacks: u64,
    stop_requested: bool,
    /// Maps `tx_id` -> `(origin_channel, session_id)` to enforce `GATE-04` channel separation on
    /// `EvaluateAndRollback` (agents may only roll back their own agent-originated transactions).
    tx_owners: HashMap<String, (ChannelKind, String)>,
    tx_owner_order: VecDeque<String>,
}

impl ServerCounters {
    fn record_tx_owner(&mut self, tx_id: &str, channel: ChannelKind, session_id: &str) {
        if !self.tx_owners.contains_key(tx_id) {
            while self.tx_owners.len() >= MAX_TRACKED_TX_OWNERS {
                if let Some(oldest) = self.tx_owner_order.pop_front() {
                    self.tx_owners.remove(&oldest);
                } else {
                    break;
                }
            }
            self.tx_owner_order.push_back(tx_id.to_owned());
        }
        self.tx_owners
            .insert(tx_id.to_owned(), (channel, session_id.to_owned()));
    }
}

fn daemon_now_mono_ms(epoch_start: Instant) -> u64 {
    (epoch_start.elapsed().as_millis() as u64).max(1)
}

fn build_status_json(
    cfg: &GateServerConfig,
    gate: &mut DaehanGate,
    counters: &ServerCounters,
) -> String {
    let mut helper_active = false;
    let mut wayland_display = cfg.wayland_display.clone();
    let mut evdev_watched_fds = 0u64;
    let mut helper_preempts = 0u64;
    let mut helper_seat0_opens = 0u64;

    if let Some(helper) = gate.actuator_helper_mut() {
        helper_active = true;
        if let Ok(st) = helper.ping() {
            wayland_display = st.display_path;
            evdev_watched_fds = st.evdev_fds;
            helper_preempts = st.preempt_events;
            helper_seat0_opens = st.seat0_uinput_opens;
        } else {
            let st = helper.status();
            wayland_display = st.display_path.clone();
            evdev_watched_fds = st.evdev_fds;
            helper_preempts = st.preempt_events;
            helper_seat0_opens = st.seat0_uinput_opens;
        }
    }

    let preemptions = gate
        .motor()
        .total_preemptions()
        .saturating_add(helper_preempts);
    let seat0_uinput_opens = gate
        .motor()
        .uinput_seat0_opens()
        .saturating_add(helper_seat0_opens);
    let agent_str = cfg.agent_sock.to_string_lossy();
    let approve_str = cfg.approve_sock.to_string_lossy();

    format!(
        "{{\"daemon\":\"daehan-gated\",\"daemon_pid\":{},\"agent_sock\":{},\"approve_sock\":{},\"helper_active\":{},\"wayland_display\":{},\"evdev_watched_fds\":{},\"preemptions\":{},\"rollbacks\":{},\"seat0_uinput_opens\":{},\"requests_handled\":{},\"pending_challenges\":{},\"forbid_unsafe\":true}}",
        std::process::id(),
        json_escape_str(&agent_str),
        json_escape_str(&approve_str),
        helper_active,
        json_escape_str(&wayland_display),
        evdev_watched_fds,
        preemptions,
        counters.rollbacks,
        seat0_uinput_opens,
        counters.requests_handled,
        gate.list_pending_challenges().len(),
    )
}

fn dispatch_request(
    cfg: &GateServerConfig,
    gate: &mut DaehanGate,
    counters: &mut ServerCounters,
    channel: ChannelKind,
    req: GateRpcRequest,
    daemon_now_ms: u64,
) -> GateRpcResponse {
    counters.requests_handled = counters.requests_handled.saturating_add(1);
    match channel {
        ChannelKind::AgentSock => {
            counters.agent_requests = counters.agent_requests.saturating_add(1);
        }
        ChannelKind::ApproveSock => {
            counters.approve_requests = counters.approve_requests.saturating_add(1);
        }
    }

    match req {
        GateRpcRequest::PingStatus => {
            GateRpcResponse::StatusJson(build_status_json(cfg, gate, counters))
        }
        GateRpcRequest::SubmitAction {
            session_id,
            packet,
            approval,
            now_mono_ms: _untrusted_client_now,
        } => {
            if channel == ChannelKind::AgentSock && approval.is_some() {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::ActionOutcome(Err(GateError::PermissionDenied(
                    "approval token smuggled on agent.sock rejected".into(),
                )
                .to_string()));
            }
            // GATE-03: Always use daemon-owned monotonic clock, never client-supplied now_mono_ms!
            let res = gate
                .submit_action(&session_id, channel, &packet, approval.as_ref(), daemon_now_ms)
                .map_err(|e| e.to_string());
            if let Ok(GateOutcome::TxCommitted(ref commit)) = res {
                counters.record_tx_owner(&commit.tx_id, channel, &session_id);
            }
            GateRpcResponse::ActionOutcome(res)
        }
        GateRpcRequest::EvaluateAndRollback {
            tx_id,
            snapshot_id,
            session_id,
            model_num_layers,
            cluster_tag,
            outcome,
            hidden_post_norm,
            correction_dir,
        } => {
            let mut effective = outcome;
            if !tx_id.is_empty() {
                effective.tx_id = tx_id;
            }
            if !snapshot_id.is_empty() {
                effective.snapshot_id = snapshot_id;
            }
            if !session_id.is_empty() {
                effective.session_id = session_id;
            }
            if model_num_layers > 0 {
                effective.model_num_layers = model_num_layers;
            }
            if cluster_tag != 0 {
                effective.cluster_tag = cluster_tag;
            }
            if !hidden_post_norm.is_empty() {
                effective.hidden_post_norm = hidden_post_norm;
            }
            if !correction_dir.is_empty() {
                effective.correction_dir = correction_dir;
            }

            // GATE-04: Prevent agent.sock from rolling back operator-approved or non-agent-owned transactions.
            if channel != ChannelKind::ApproveSock {
                let allowed_agent_self = counters
                    .tx_owners
                    .get(&effective.tx_id)
                    .is_some_and(|(orig_ch, orig_sess)| {
                        *orig_ch == ChannelKind::AgentSock && orig_sess == &effective.session_id
                    });
                if !allowed_agent_self {
                    counters.rejected_smuggling_attempts =
                        counters.rejected_smuggling_attempts.saturating_add(1);
                    return GateRpcResponse::RollbackOutcome(Err(GateError::PermissionDenied(
                        "operator-scoped EvaluateAndRollback is only permitted on approve.sock"
                            .into(),
                    )
                    .to_string()));
                }
            }

            match gate.evaluate_and_rollback_action(&effective) {
                Ok(receipt) => {
                    if receipt.rolled_back {
                        counters.rollbacks = counters.rollbacks.saturating_add(1);
                    }
                    GateRpcResponse::RollbackOutcome(Ok(receipt))
                }
                Err(e) => GateRpcResponse::RollbackOutcome(Err(e.to_string())),
            }
        }
        GateRpcRequest::IssueChallenge {
            session_id,
            packet,
            now_mono_ms: _untrusted_client_now,
            ttl_ms,
        } => {
            // GATE-03: Ignore untrusted client now_mono_ms and clamp ttl_ms to 1..=60_000.
            let clamped_ttl = ttl_ms.clamp(1, 60_000);
            let res = gate
                .request_approval_challenge(&session_id, &packet, daemon_now_ms, clamped_ttl)
                .map_err(|e| e.to_string());
            GateRpcResponse::ChallengeIssued(res)
        }
        GateRpcRequest::ListPendingChallenges => {
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::Error(
                    GateError::PermissionDenied(
                        "ListPendingChallenges is only permitted on approve.sock".into(),
                    )
                    .to_string(),
                );
            }
            GateRpcResponse::PendingChallenges(gate.list_pending_challenges())
        }
        GateRpcRequest::ApproveAndSubmit {
            session_id,
            packet,
            token,
            now_mono_ms: _untrusted_client_now,
        } => {
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::ActionOutcome(Err(GateError::PermissionDenied(
                    "ApproveAndSubmit is only permitted on approve.sock".into(),
                )
                .to_string()));
            }
            // GATE-03: Always verify approval expiry against daemon-owned monotonic clock.
            let res = gate
                .submit_action(
                    &session_id,
                    ChannelKind::ApproveSock,
                    &packet,
                    Some(&token),
                    daemon_now_ms,
                )
                .map_err(|e| e.to_string());
            if let Ok(GateOutcome::TxCommitted(ref commit)) = res {
                counters.record_tx_owner(&commit.tx_id, ChannelKind::ApproveSock, &session_id);
            }
            GateRpcResponse::ActionOutcome(res)
        }
        GateRpcRequest::InjectPhysicalEvdev { mut event } => {
            // GATE-04: Reject InjectPhysicalEvdev on agent.sock!
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::Error(
                    GateError::PermissionDenied(
                        "InjectPhysicalEvdev is only permitted on approve.sock".into(),
                    )
                    .to_string(),
                );
            }
            // GATE-03: Stamp event_mono_ms from daemon monotonic clock to match SubmitAction holdoff checks
            // and prevent u64::MAX permanent holdoff DoS.
            event.event_mono_ms = daemon_now_ms;
            let rec = gate.on_evdev_event(
                MotorSurfaceMode::SharedPrimary,
                event,
                DEFAULT_HOLDOFF_COOLDOWN_MS,
            );
            GateRpcResponse::PreemptOutcome(rec)
        }
        GateRpcRequest::DaemonStop => {
            // GATE-04: Reject DaemonStop on agent.sock!
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::Error(
                    GateError::PermissionDenied(
                        "DaemonStop is only permitted on approve.sock".into(),
                    )
                    .to_string(),
                );
            }
            counters.stop_requested = true;
            GateRpcResponse::Stopping
        }
        GateRpcRequest::SpawnConfinedReadOnlyCli {
            session_id,
            payload,
        } => {
            let res = gate
                .spawn_confined_readonly_cli(&session_id, &payload, daemon_now_ms)
                .map_err(|e| e.to_string());
            GateRpcResponse::ConfinedCliOutcome(res)
        }
    }
}

enum FrameReadError {
    TimeoutOrEof,
    Protocol(String),
}

fn read_exact_with_deadline(
    stream: &mut transport::EndpointStream,
    buf: &mut [u8],
    deadline: Instant,
) -> Result<(), FrameReadError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let now = Instant::now();
        if now >= deadline {
            return Err(FrameReadError::TimeoutOrEof);
        }
        let rem = deadline.saturating_duration_since(now).max(Duration::from_millis(1));
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(&mut buf[filled..]) {
            Ok(0) => return Err(FrameReadError::TimeoutOrEof),
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::TimedOut | ErrorKind::WouldBlock | ErrorKind::UnexpectedEof
                ) =>
            {
                return Err(FrameReadError::TimeoutOrEof);
            }
            Err(_) => return Err(FrameReadError::TimeoutOrEof),
        }
    }
    Ok(())
}

fn read_ipc_frame_with_deadline(
    stream: &mut transport::EndpointStream,
    deadline: Instant,
) -> Result<Vec<u8>, FrameReadError> {
    let mut hdr = [0u8; 8];
    read_exact_with_deadline(stream, &mut hdr, deadline)?;
    if hdr[0..4] != GATE_IPC_MAGIC {
        return Err(FrameReadError::Protocol("DHG1 magic mismatch".into()));
    }
    let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if payload_len == 0 || payload_len > GATE_IPC_MAX_PAYLOAD_BYTES {
        return Err(FrameReadError::Protocol(format!(
            "DHG1 payload length {payload_len} exceeds limit {GATE_IPC_MAX_PAYLOAD_BYTES}"
        )));
    }

    let mut body_and_crc = vec![0u8; payload_len + 4];
    read_exact_with_deadline(stream, &mut body_and_crc, deadline)?;

    let payload = &body_and_crc[..payload_len];
    let expected_crc = u32::from_le_bytes([
        body_and_crc[payload_len],
        body_and_crc[payload_len + 1],
        body_and_crc[payload_len + 2],
        body_and_crc[payload_len + 3],
    ]);

    let mut crc_input = Vec::with_capacity(8 + payload_len);
    crc_input.extend_from_slice(&hdr);
    crc_input.extend_from_slice(payload);
    let actual_crc = crc32c(&crc_input);
    if actual_crc != expected_crc {
        return Err(FrameReadError::Protocol(format!(
            "DHG1 CRC32C mismatch (expected {expected_crc:#010x}, got {actual_crc:#010x})"
        )));
    }
    Ok(payload.to_vec())
}

fn handle_stream(
    cfg: &GateServerConfig,
    gate: &mut DaehanGate,
    counters: &mut ServerCounters,
    channel: ChannelKind,
    stream: &mut transport::EndpointStream,
    epoch_start: Instant,
) {
    // GATE-08: Total per-frame wall-clock deadline; timed-out/EOF clients are dropped immediately
    // without blocking on error replies.
    let deadline = Instant::now() + cfg.socket_timeout.min(Duration::from_secs(5));
    let response = match read_ipc_frame_with_deadline(stream, deadline) {
        Ok(raw) => match decode_rpc_request(&raw) {
            Ok(req) => dispatch_request(
                cfg,
                gate,
                counters,
                channel,
                req,
                daemon_now_mono_ms(epoch_start),
            ),
            Err(err) => GateRpcResponse::Error(format!("DHG1 decode error: {err}")),
        },
        Err(FrameReadError::TimeoutOrEof) => return,
        Err(FrameReadError::Protocol(err)) => {
            GateRpcResponse::Error(format!("DHG1 frame error: {err}"))
        }
    };

    // GATE-24: Never silently drop oversized (> 64 KiB) responses; return explicit Error frame instead!
    match encode_rpc_response(&response) {
        Ok(encoded) if encoded.len() <= GATE_IPC_MAX_PAYLOAD_BYTES => {
            let _ = write_ipc_frame(stream, &encoded);
        }
        Ok(encoded) => {
            let fallback = GateRpcResponse::Error(format!(
                "DHG1 response size {} exceeds {} B limit",
                encoded.len(),
                GATE_IPC_MAX_PAYLOAD_BYTES
            ));
            if let Ok(err_enc) = encode_rpc_response(&fallback) {
                let _ = write_ipc_frame(stream, &err_enc);
            }
        }
        Err(err) => {
            let fallback = GateRpcResponse::Error(format!("DHG1 response encode error: {err}"));
            if let Ok(err_enc) = encode_rpc_response(&fallback) {
                let _ = write_ipc_frame(stream, &err_enc);
            }
        }
    }
}

/// Runs the resident dual-socket `daehan-gated --serve` loop until `DaemonStop` or `max_requests`.
pub fn run_gate_server(cfg: &GateServerConfig) -> Result<GateServerSummary, String> {
    run_gate_server_with_shutdown(cfg, None)
}

/// Runs the resident dual-socket `daehan-gated --serve` loop with an optional external shutdown signal.
pub fn run_gate_server_with_shutdown(
    cfg: &GateServerConfig,
    shutdown_flag: Option<Arc<AtomicBool>>,
) -> Result<GateServerSummary, String> {
    if cfg.agent_sock == cfg.approve_sock {
        return Err("agent_sock and approve_sock MUST be physically separated paths".into());
    }
    let agent_path_str = cfg.agent_sock.to_string_lossy().into_owned();
    let approve_path_str = cfg.approve_sock.to_string_lossy().into_owned();
    let agent_channel = AgentChannel::with_path(&agent_path_str).map_err(|e| e.to_string())?;
    let _approve_channel =
        ApproveChannel::new(&approve_path_str, cfg.daemon_hmac_key).map_err(|e| e.to_string())?;

    fs::create_dir_all(&cfg.sandbox_root).map_err(|e| {
        format!(
            "failed to create sandbox_root '{}': {e}",
            cfg.sandbox_root.display()
        )
    })?;
    fs::create_dir_all(&cfg.state_root).map_err(|e| {
        format!(
            "failed to create state_root '{}': {e}",
            cfg.state_root.display()
        )
    })?;

    let mut gate = DaehanGate::with_agent_channel(
        &cfg.sandbox_root,
        &cfg.state_root,
        cfg.daemon_hmac_key,
        cfg.quota_policy.clone(),
        agent_channel,
    )
    .map_err(|e| e.to_string())?;
    gate.set_escalate_tainted_virt_wayland(cfg.escalate_tainted_virt_wayland);
    gate.set_cli_exec_options(crate::confinement::ConfinedCliExecOptions {
        landlock_helper_bin: cfg.landlock_helper_bin.clone(),
        allow_sim_without_kernel_landlock: cfg.allow_sim_cli_without_landlock,
    });

    if let Some(ref helper_bin) = cfg.helper_bin {
        let runtime_dir = cfg
            .runtime_dir
            .clone()
            .unwrap_or_else(|| cfg.state_root.join("runtime"));
        let bridge = ActuatorHelperBridge::spawn(helper_bin, &runtime_dir, &cfg.wayland_display)
            .map_err(|e| e.to_string())?;
        gate.attach_actuator_helper(bridge);
    }

    // Bind BOTH physically separated listeners before notifying systemd READY=1.
    let agent_endpoint = transport::BoundEndpoint::bind(&cfg.agent_sock)?;
    let approve_endpoint = transport::BoundEndpoint::bind(&cfg.approve_sock)?;

    let sd_notify_ready_sent = sd_notify_state("READY=1")?;
    let mut sd_notify_watchdog_count = 0u64;
    let daemon_epoch_start = Instant::now();
    let mut last_watchdog = Instant::now();

    let mut counters = ServerCounters {
        requests_handled: 0,
        agent_requests: 0,
        approve_requests: 0,
        rejected_smuggling_attempts: 0,
        rollbacks: 0,
        stop_requested: false,
        tx_owners: HashMap::new(),
        tx_owner_order: VecDeque::new(),
    };

    let tick_interval = if cfg.tick_interval.is_zero() {
        Duration::from_millis(GATE_IPC_TICK_MS)
    } else {
        cfg.tick_interval
    };
    let watchdog_interval = if cfg.watchdog_interval.is_zero() {
        Duration::from_millis(GATE_IPC_WATCHDOG_INTERVAL_MS)
    } else {
        cfg.watchdog_interval
    };

    loop {
        if let Some(ref flag) = shutdown_flag {
            if flag.load(Ordering::Relaxed) {
                break;
            }
        }

        let mut handled_any = false;

        // GATE-08: Fair bounded per-tick polling (at most 1 approve.sock + 1 agent.sock per tick,
        // prioritizing operator approve.sock so agent.sock floods can never starve operator or watchdog!).
        if let Some(mut stream) = approve_endpoint.try_accept(cfg.socket_timeout)? {
            handled_any = true;
            handle_stream(
                cfg,
                &mut gate,
                &mut counters,
                ChannelKind::ApproveSock,
                &mut stream,
                daemon_epoch_start,
            );
            if let Some(limit) = cfg.max_requests {
                if counters.requests_handled >= limit {
                    counters.stop_requested = true;
                }
            }
        }

        if counters.stop_requested {
            break;
        }

        if let Some(mut stream) = agent_endpoint.try_accept(cfg.socket_timeout)? {
            handled_any = true;
            handle_stream(
                cfg,
                &mut gate,
                &mut counters,
                ChannelKind::AgentSock,
                &mut stream,
                daemon_epoch_start,
            );
            if let Some(limit) = cfg.max_requests {
                if counters.requests_handled >= limit {
                    counters.stop_requested = true;
                }
            }
        }

        if counters.stop_requested {
            break;
        }

        if last_watchdog.elapsed() >= watchdog_interval {
            if let Ok(true) = sd_notify_state("WATCHDOG=1") {
                sd_notify_watchdog_count = sd_notify_watchdog_count.saturating_add(1);
            }
            last_watchdog = Instant::now();
        }

        if !handled_any {
            thread::sleep(tick_interval);
        }
    }

    let sd_notify_stopping_sent = sd_notify_state("STOPPING=1").unwrap_or(false);

    let (helper_active, wayland_display, evdev_watched_fds, helper_preempts, helper_seat0_opens) =
        if let Some(helper) = gate.actuator_helper() {
            let st = helper.status();
            (
                true,
                st.display_path.clone(),
                st.evdev_fds,
                st.preempt_events,
                st.seat0_uinput_opens,
            )
        } else {
            (false, cfg.wayland_display.clone(), 0, 0, 0)
        };

    let summary = GateServerSummary {
        daemon_pid: std::process::id(),
        agent_sock: agent_path_str,
        approve_sock: approve_path_str,
        requests_handled: counters.requests_handled,
        agent_requests: counters.agent_requests,
        approve_requests: counters.approve_requests,
        rejected_smuggling_attempts: counters.rejected_smuggling_attempts,
        preemptions: gate
            .motor()
            .total_preemptions()
            .saturating_add(helper_preempts),
        rollbacks: counters.rollbacks,
        seat0_uinput_opens: gate
            .motor()
            .uinput_seat0_opens()
            .saturating_add(helper_seat0_opens),
        helper_active,
        wayland_display,
        evdev_watched_fds,
        sd_notify_ready_sent,
        sd_notify_watchdog_count,
        sd_notify_stopping_sent,
        stopped_cleanly: true,
    };

    // Explicitly drop listeners & gate (helper RAII QUIT + socket unlink) before returning.
    drop(agent_endpoint);
    drop(approve_endpoint);
    drop(gate);

    // Suppress unused import warning on ErrorKind if platform branch does not reference it directly.
    let _ = ErrorKind::WouldBlock;

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn dhg1_frame_roundtrip_and_corruption_rejected() {
        let req = GateRpcRequest::SubmitAction {
            session_id: "sess-codec".into(),
            packet: ActionPacket::GuiMotorAct {
                spec: GuiMotorSpec::virt_wayland(
                    DEFAULT_VIRT_WAYLAND_DISPLAY,
                    vec![
                        BoundedGuiOp::PointerMove { x_px: 320, y_px: 240 },
                        BoundedGuiOp::ButtonClick {
                            button: 1,
                            x_px: 320,
                            y_px: 240,
                        },
                        BoundedGuiOp::KeyTap { keycode: 30 },
                        BoundedGuiOp::ReleaseAll,
                    ],
                ),
            },
            approval: None,
            now_mono_ms: 42_000,
        };
        let payload = encode_rpc_request(&req).expect("encode req");
        let mut wire = Vec::new();
        write_ipc_frame(&mut wire, &payload).expect("write frame");
        assert_eq!(&wire[0..4], b"DHG1");

        let decoded_bytes = read_ipc_frame(&mut Cursor::new(&wire)).expect("read frame");
        let decoded_req = decode_rpc_request(&decoded_bytes).expect("decode req");
        assert_eq!(decoded_req, req);

        // Flip a payload bit -> CRC32C MUST fail closed!
        let mut corrupted = wire.clone();
        corrupted[10] ^= 0xFF;
        assert!(read_ipc_frame(&mut Cursor::new(&corrupted)).is_err());

        // Oversized payload (> 65,536 B) MUST fail closed!
        let too_big = vec![0xABu8; GATE_IPC_MAX_PAYLOAD_BYTES + 1];
        assert!(write_ipc_frame(&mut Vec::new(), &too_big).is_err());
    }

    #[test]
    fn sd_notify_state_empty_rejected_and_unset_returns_false() {
        assert!(sd_notify_state("").is_err());
        if std::env::var_os("NOTIFY_SOCKET").is_none() {
            assert_eq!(sd_notify_state("READY=1").unwrap(), false);
        }
    }

    #[test]
    fn fuzz_dhg1_framing_and_rpc_codecs_xorshift64_1500_iters() {
        let mut state: u64 = 0xD461_F022_BEEF_9901;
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
            let mut raw = vec![0u8; len];
            for b in &mut raw {
                *b = (next_u64() & 0xFF) as u8;
            }
            let _ = read_ipc_frame(&mut Cursor::new(&raw));
            let _ = decode_rpc_request(&raw);
            let _ = decode_rpc_response(&raw);

            // Also test valid DHG1 framing wrapping arbitrary fuzzed RPC payload bytes
            if !raw.is_empty() && iter % 2 == 0 {
                let mut framed = Vec::new();
                if write_ipc_frame(&mut framed, &raw).is_ok() {
                    let dec = read_ipc_frame(&mut Cursor::new(&framed)).expect("valid DHG1");
                    assert_eq!(dec, raw);
                    let _ = decode_rpc_request(&dec);
                    let _ = decode_rpc_response(&dec);
                }
            }
        }
    }
}
