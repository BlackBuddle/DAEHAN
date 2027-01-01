// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust binary codec for `GateRpcRequest` / `GateRpcResponse` (`#![forbid(unsafe_code)]`):
//! - Deduplicated `ActionOutcomeTelemetry` / `EvaluateAndRollback` serialization
//! - `IpcGateOp::SpawnConfinedReadOnlyCli` (`9`) request/response support
//! - Low-level `BinWriter` / `BinReader` primitives shared with `codec_types`

use daehan_contract::{
    GuardMode, GuardProfile, IpcGateOp, SpawnConfinedReadOnlyCliPayload,
    SpawnConfinedReadOnlyCliResult,
};

use crate::motor::ActionOutcomeTelemetry;

use super::codec_types::{
    decode_action_outcome_telemetry, decode_action_packet, decode_approval_token,
    decode_evdev_event, decode_gate_outcome, decode_pending_approval, decode_preempt_receipt,
    decode_rollback_receipt, encode_action_outcome_telemetry, encode_action_packet,
    encode_approval_token, encode_evdev_event, encode_gate_outcome, encode_pending_approval,
    encode_preempt_receipt, encode_rollback_receipt,
};
use super::{GateRpcRequest, GateRpcResponse};

pub(super) struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    pub(super) fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(super) fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub(super) fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    pub(super) fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }

    pub(super) fn fixed(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let len = u32::try_from(bytes.len()).map_err(|_| "byte slice too large".to_string())?;
        self.u32(len);
        self.buf.extend_from_slice(bytes);
        Ok(())
    }

    pub(super) fn str(&mut self, s: &str) -> Result<(), String> {
        self.bytes(s.as_bytes())
    }

    pub(super) fn vec_f32(&mut self, vals: &[f32]) -> Result<(), String> {
        let len = u32::try_from(vals.len()).map_err(|_| "f32 vec too large".to_string())?;
        self.u32(len);
        for &v in vals {
            self.f32(v);
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Vec<u8> {
        self.buf
    }
}

pub(super) struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(super) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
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

    pub(super) fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("invalid bool tag {other}")),
        }
    }

    pub(super) fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(super) fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(super) fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(super) fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(super) fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub(super) fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub(super) fn array_16(&mut self) -> Result<[u8; 16], String> {
        let mut out = [0u8; 16];
        out.copy_from_slice(self.take(16)?);
        Ok(out)
    }

    pub(super) fn array_32(&mut self) -> Result<[u8; 32], String> {
        let mut out = [0u8; 32];
        out.copy_from_slice(self.take(32)?);
        Ok(out)
    }

    pub(super) fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.u32()? as usize;
        if len > self.remaining() {
            return Err(format!(
                "DHG1 byte field length {len} exceeds remaining {}",
                self.remaining()
            ));
        }
        Ok(self.take(len)?.to_vec())
    }

    pub(super) fn string(&mut self) -> Result<String, String> {
        let raw = self.bytes()?;
        String::from_utf8(raw).map_err(|e| format!("invalid UTF-8 in DHG1 string: {e}"))
    }

    pub(super) fn vec_f32(&mut self) -> Result<Vec<f32>, String> {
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

    pub(super) fn ensure_eof(&self) -> Result<(), String> {
        if self.remaining() != 0 {
            return Err(format!(
                "{} trailing bytes in DHG1 payload",
                self.remaining()
            ));
        }
        Ok(())
    }
}

pub(super) fn normalize_rollback_telemetry(
    tx_id: &str,
    snapshot_id: &str,
    session_id: &str,
    model_num_layers: u32,
    cluster_tag: u32,
    outcome: &ActionOutcomeTelemetry,
    hidden_post_norm: &[f32],
    correction_dir: &[f32],
) -> ActionOutcomeTelemetry {
    let mut effective = outcome.clone();
    if !tx_id.is_empty() {
        effective.tx_id = tx_id.to_owned();
    }
    if !snapshot_id.is_empty() {
        effective.snapshot_id = snapshot_id.to_owned();
    }
    if !session_id.is_empty() {
        effective.session_id = session_id.to_owned();
    }
    if model_num_layers > 0 {
        effective.model_num_layers = model_num_layers;
    }
    if cluster_tag != 0 {
        effective.cluster_tag = cluster_tag;
    }
    if !hidden_post_norm.is_empty() {
        effective.hidden_post_norm = hidden_post_norm.to_vec();
    }
    if !correction_dir.is_empty() {
        effective.correction_dir = correction_dir.to_vec();
    }
    effective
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
            let merged = normalize_rollback_telemetry(
                tx_id,
                snapshot_id,
                session_id,
                *model_num_layers,
                *cluster_tag,
                outcome,
                hidden_post_norm,
                correction_dir,
            );
            encode_action_outcome_telemetry(&mut w, &merged)?;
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
        GateRpcRequest::OsGuardGet => w.u8(10),
        GateRpcRequest::OsGuardSet { mode } => {
            w.u8(11);
            w.u8(mode.as_u8());
        }
        GateRpcRequest::OsWorkspaceList => w.u8(12),
        GateRpcRequest::OsPortScan => w.u8(13),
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
        3 => {
            let outcome = decode_action_outcome_telemetry(&mut r)?;
            GateRpcRequest::EvaluateAndRollback {
                tx_id: outcome.tx_id.clone(),
                snapshot_id: outcome.snapshot_id.clone(),
                session_id: outcome.session_id.clone(),
                model_num_layers: outcome.model_num_layers,
                cluster_tag: outcome.cluster_tag,
                hidden_post_norm: outcome.hidden_post_norm.clone(),
                correction_dir: outcome.correction_dir.clone(),
                outcome,
            }
        }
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
        10 => GateRpcRequest::OsGuardGet,
        11 => {
            let raw = r.u8()?;
            let mode =
                GuardMode::from_u8(raw).ok_or_else(|| format!("unknown GuardMode tag {raw}"))?;
            GateRpcRequest::OsGuardSet { mode }
        }
        12 => GateRpcRequest::OsWorkspaceList,
        13 => GateRpcRequest::OsPortScan,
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
            let len =
                u32::try_from(items.len()).map_err(|_| "pending list overflow".to_string())?;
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
        GateRpcResponse::OsGuardStatus {
            mode,
            profile,
            audit_count,
        } => {
            w.u8(10);
            w.u8(mode.as_u8());
            w.u8(profile.as_u8());
            w.u64(*audit_count);
        }
        GateRpcResponse::OsJsonPayload(json) => {
            w.u8(11);
            w.str(json)?;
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
        10 => {
            let raw_mode = r.u8()?;
            let mode = GuardMode::from_u8(raw_mode)
                .ok_or_else(|| format!("unknown GuardMode tag {raw_mode}"))?;
            let raw_profile = r.u8()?;
            let profile = GuardProfile::from_u8(raw_profile)
                .ok_or_else(|| format!("unknown GuardProfile tag {raw_profile}"))?;
            let audit_count = r.u64()?;
            GateRpcResponse::OsGuardStatus {
                mode,
                profile,
                audit_count,
            }
        }
        11 => GateRpcResponse::OsJsonPayload(r.string()?),
        tag => return Err(format!("unknown GateRpcResponse tag {tag}")),
    };
    r.ensure_eof()?;
    Ok(resp)
}
