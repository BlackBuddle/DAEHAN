// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Nested domain-type binary codecs for `daehan-gated` IPC (`ActionPacket`, `GateOutcome`,
//! `RollbackExecutionReceipt`, `PendingApproval`, `PreemptEventReceipt`, and CRC32C-verified
//! `FailureEpisodeRecord`).

use daehan_contract::{BoundedGuiOp, FailureEpisodeRecord, MotorSurfaceMode};
use daehan_core::{MetacognitiveRollbackDecision, MotorReflexDecision};

use crate::cfg::{
    ActionPacket, AllowedDbusMethod, AllowedDbusService, DirectExecOutput, FileMutationOp,
    SafeExecSpec, TelemetryKind,
};
use crate::channel::{ApprovalToken, PendingApproval};
use crate::gate::GateOutcome;
use crate::journal::CommitReceipt;
use crate::motor::{
    ActionOutcomeTelemetry, EvdevInputEvent, GuiMotorSpec, MotorExecReceipt, PreemptEventReceipt,
};
use crate::taint::TaintTag;

use super::codec::{BinReader, BinWriter};
use super::RollbackExecutionReceipt;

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

pub(super) fn encode_action_packet(w: &mut BinWriter, pkt: &ActionPacket) -> Result<(), String> {
    match pkt {
        ActionPacket::ReadTelemetry { kind } => {
            w.u8(1);
            w.u8(match kind {
                TelemetryKind::CpuPsi => 0,
                TelemetryKind::MemPsi => 1,
                TelemetryKind::HugePagePool => 2,
                TelemetryKind::RingStats => 3,
            });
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

pub(super) fn decode_action_packet(r: &mut BinReader<'_>) -> Result<ActionPacket, String> {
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

pub(super) fn encode_approval_token(w: &mut BinWriter, tok: &ApprovalToken) -> Result<(), String> {
    w.str(&tok.session_id)?;
    w.fixed(&tok.challenge_nonce);
    w.fixed(&tok.action_sha256);
    w.u64(tok.expires_mono_ms);
    w.fixed(&tok.hmac_sha256);
    Ok(())
}

pub(super) fn decode_approval_token(r: &mut BinReader<'_>) -> Result<ApprovalToken, String> {
    Ok(ApprovalToken {
        session_id: r.string()?,
        challenge_nonce: r.array_16()?,
        action_sha256: r.array_32()?,
        expires_mono_ms: r.u64()?,
        hmac_sha256: r.array_32()?,
    })
}

pub(super) fn encode_pending_approval(
    w: &mut BinWriter,
    p: &PendingApproval,
) -> Result<(), String> {
    w.str(&p.session_id)?;
    w.fixed(&p.challenge_nonce);
    w.fixed(&p.action_sha256);
    w.u64(p.expires_mono_ms);
    w.bool(p.consumed);
    Ok(())
}

pub(super) fn decode_pending_approval(r: &mut BinReader<'_>) -> Result<PendingApproval, String> {
    Ok(PendingApproval {
        session_id: r.string()?,
        challenge_nonce: r.array_16()?,
        action_sha256: r.array_32()?,
        expires_mono_ms: r.u64()?,
        consumed: r.bool()?,
    })
}

pub(super) fn encode_evdev_event(w: &mut BinWriter, ev: &EvdevInputEvent) {
    w.u16(ev.bus_type);
    w.u16(ev.vendor_id);
    w.u16(ev.product_id);
    w.u64(ev.event_mono_ms);
    w.u64(ev.epoll_dispatch_us);
}

pub(super) fn decode_evdev_event(r: &mut BinReader<'_>) -> Result<EvdevInputEvent, String> {
    Ok(EvdevInputEvent {
        bus_type: r.u16()?,
        vendor_id: r.u16()?,
        product_id: r.u16()?,
        event_mono_ms: r.u64()?,
        epoll_dispatch_us: r.u64()?,
    })
}

pub(super) fn encode_action_outcome_telemetry(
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

pub(super) fn decode_action_outcome_telemetry(
    r: &mut BinReader<'_>,
) -> Result<ActionOutcomeTelemetry, String> {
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

pub(super) fn encode_gate_outcome(w: &mut BinWriter, out: &GateOutcome) -> Result<(), String> {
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

pub(super) fn decode_gate_outcome(r: &mut BinReader<'_>) -> Result<GateOutcome, String> {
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
        return Err("FailureEpisodeRecord failed internal CRC32C verification".into());
    }
    Ok(ep)
}

pub(super) fn encode_rollback_receipt(
    w: &mut BinWriter,
    rb: &RollbackExecutionReceipt,
) -> Result<(), String> {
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

pub(super) fn decode_rollback_receipt(
    r: &mut BinReader<'_>,
) -> Result<RollbackExecutionReceipt, String> {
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

pub(super) fn encode_preempt_receipt(
    w: &mut BinWriter,
    rec: &PreemptEventReceipt,
) -> Result<(), String> {
    w.u8(rec.surface_mode.as_u8());
    w.bool(rec.is_virtual_self_event);
    w.bool(rec.preempted);
    w.u64(rec.released_key_count as u64);
    w.u64(rec.remaining_stuck_keys as u64);
    let len =
        u32::try_from(rec.emitted_ops.len()).map_err(|_| "emitted_ops overflow".to_string())?;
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

pub(super) fn decode_preempt_receipt(r: &mut BinReader<'_>) -> Result<PreemptEventReceipt, String> {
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
