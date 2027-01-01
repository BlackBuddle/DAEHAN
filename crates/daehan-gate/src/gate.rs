use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::process::Child;
use std::time::Instant;

use daehan_contract::{
    BoundedGuiOp, FailureEpisodeRecord, GuardAuditEvent, GuardMode, GuardProfile, GuardVerdict,
    MotorSurfaceMode, SpawnConfinedReadOnlyCliPayload, SpawnConfinedReadOnlyCliResult,
};
use daehan_core::evaluate_metacognitive_rollback;

const MAX_GATE_SESSIONS: usize = 1024;

use crate::cfg::{ActionPacket, DirectExecOutput, SafeExecSpec};
use crate::channel::{
    AgentChannel, ApprovalGate, ApprovalToken, ApproveChannel, ChannelKind, PendingApproval,
};
use crate::confinement::ConfinedCliExecOptions;
use crate::crypto::{sha256, to_hex};
use crate::error::GateError;
use crate::guard_harness::GuardHarness;
use crate::journal::{CommitReceipt, RecoveryReport, TxJournal};
use crate::motor::{
    ActionOutcomeTelemetry, ActuatorHelperBridge, EvdevInputEvent, MetacognitiveRollbackReport,
    MotorExecReceipt, MotorSpinalController, PreemptEventReceipt, VirtualProcessRegistry,
    ATOMIC_ROLLBACK_SLA_MS,
};
use crate::storage::{DiskQuotaSnapshot, QuotaPolicy, SnapshotEntryKind};
use crate::taint::{GateSessionState, TaintSource, TaintTag};

/// Outcome of a validated gate decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateOutcome {
    TelemetryAllowed {
        summary: String,
    },
    ScratchWritten {
        rel_path: String,
        bytes_written: usize,
    },
    TxCommitted(CommitReceipt),
    ExecCompleted(DirectExecOutput),
    DbusDispatched {
        unit: String,
    },
    AtSpiReturnedTainted {
        app_id: String,
        session_taint: TaintTag,
    },
    ExternalSendAuthorized {
        endpoint: String,
    },
    GuiMotorExecuted(MotorExecReceipt),
}

/// Top-level Ring-3 privileged transaction & security gate (`daehan-gated`, `#![forbid(unsafe_code)]`).
pub struct DaehanGate {
    agent_channel: AgentChannel,
    approval_gate: ApprovalGate,
    sessions: HashMap<String, GateSessionState>,
    session_order: VecDeque<String>,
    /// Monotonic daemon-epoch taint latch (`Clean -> Tainted` only): prevents `session_id`
    /// switching from downgrading taint across client-minted session IDs (`GATE-02`).
    daemon_taint: TaintTag,
    journal: TxJournal,
    motor: MotorSpinalController,
    actuator_helper: Option<ActuatorHelperBridge>,
    virtual_procs: VirtualProcessRegistry,
    escalate_tainted_virt_wayland: bool,
    cli_exec_options: ConfinedCliExecOptions,
    guard_harness: GuardHarness,
}

impl DaehanGate {
    pub fn new(
        sandbox_root: impl AsRef<Path>,
        state_root: impl AsRef<Path>,
        daemon_hmac_key: [u8; 32],
        policy: QuotaPolicy,
    ) -> Result<Self, GateError> {
        Self::with_agent_channel(
            sandbox_root,
            state_root,
            daemon_hmac_key,
            policy,
            AgentChannel::default_production(),
        )
    }

    /// Constructs `DaehanGate` bound to an explicit validated `AgentChannel` socket path.
    /// Defaults to `GuardMode::Enforce` for 100% backward compatibility with redteam/taint gates.
    pub fn with_agent_channel(
        sandbox_root: impl AsRef<Path>,
        state_root: impl AsRef<Path>,
        daemon_hmac_key: [u8; 32],
        policy: QuotaPolicy,
        agent_channel: AgentChannel,
    ) -> Result<Self, GateError> {
        Self::with_guard_mode(
            sandbox_root,
            state_root,
            daemon_hmac_key,
            policy,
            agent_channel,
            GuardProfile::Desktop,
            GuardMode::Enforce,
        )
    }

    /// Constructs `DaehanGate` with an explicit detachable [`GuardHarness`] profile and mode.
    /// `seat0` physical `evdev` brake and `< 0.24 s` `TxJournal` rollback stay active in ALL modes.
    pub fn with_guard_mode(
        sandbox_root: impl AsRef<Path>,
        state_root: impl AsRef<Path>,
        daemon_hmac_key: [u8; 32],
        policy: QuotaPolicy,
        agent_channel: AgentChannel,
        profile: GuardProfile,
        mode: GuardMode,
    ) -> Result<Self, GateError> {
        let journal = TxJournal::open(sandbox_root, state_root, policy)?;
        Ok(Self {
            agent_channel,
            approval_gate: ApprovalGate::new(daemon_hmac_key),
            sessions: HashMap::new(),
            session_order: VecDeque::new(),
            daemon_taint: TaintTag::Clean,
            journal,
            motor: MotorSpinalController::new(),
            actuator_helper: None,
            virtual_procs: VirtualProcessRegistry::new(),
            escalate_tainted_virt_wayland: false,
            cli_exec_options: ConfinedCliExecOptions::default(),
            guard_harness: GuardHarness::new(profile, mode),
        })
    }

    #[must_use]
    pub const fn guard_mode(&self) -> GuardMode {
        self.guard_harness.mode()
    }

    #[must_use]
    pub const fn guard_profile(&self) -> GuardProfile {
        self.guard_harness.profile()
    }

    pub fn set_guard_mode(&mut self, mode: GuardMode) {
        self.guard_harness.set_mode(mode);
    }

    #[must_use]
    pub fn guard_audit_events(&self) -> Vec<GuardAuditEvent> {
        self.guard_harness.audit_events()
    }

    pub fn drain_guard_audit_events(&mut self) -> Vec<GuardAuditEvent> {
        self.guard_harness.drain_audit_events()
    }

    pub fn agent_channel(&self) -> &AgentChannel {
        &self.agent_channel
    }

    pub fn journal(&self) -> &TxJournal {
        &self.journal
    }

    pub fn journal_mut(&mut self) -> &mut TxJournal {
        &mut self.journal
    }

    pub fn motor(&self) -> &MotorSpinalController {
        &self.motor
    }

    pub fn motor_mut(&mut self) -> &mut MotorSpinalController {
        &mut self.motor
    }

    pub fn attach_actuator_helper(&mut self, helper: ActuatorHelperBridge) {
        self.actuator_helper = Some(helper);
    }

    pub fn actuator_helper(&self) -> Option<&ActuatorHelperBridge> {
        self.actuator_helper.as_ref()
    }

    pub fn actuator_helper_mut(&mut self) -> Option<&mut ActuatorHelperBridge> {
        self.actuator_helper.as_mut()
    }

    pub fn set_cli_exec_options(&mut self, options: ConfinedCliExecOptions) {
        self.cli_exec_options = options;
    }

    pub fn cli_exec_options(&self) -> &ConfinedCliExecOptions {
        &self.cli_exec_options
    }

    /// Returns all currently unconsumed operator approval challenges.
    pub fn list_pending_challenges(&self) -> Vec<PendingApproval> {
        self.approval_gate.list_pending()
    }

    pub fn virtual_procs(&self) -> &VirtualProcessRegistry {
        &self.virtual_procs
    }

    pub fn virtual_procs_mut(&mut self) -> &mut VirtualProcessRegistry {
        &mut self.virtual_procs
    }

    /// Optional strict policy: when `true`, even isolated `VirtWayland` GUI actuation requires
    /// an `approve.sock` HMAC token once the session becomes `Tainted`.
    pub fn set_escalate_tainted_virt_wayland(&mut self, escalate: bool) {
        self.escalate_tainted_virt_wayland = escalate;
    }

    pub fn set_quota_telemetry(&mut self, quota: DiskQuotaSnapshot) {
        self.journal.set_quota_telemetry(quota);
    }

    /// Tracks an active held virtual key (`<= 16`) for `SharedPrimary` `< 10 ms` release tracking.
    pub fn hold_virtual_key(&mut self, keycode: u16) -> Result<(), GateError> {
        self.motor.hold_virtual_key(keycode)
    }

    /// Processes an incoming `evdev` event outside the LLM inference loop (`0xDAE4` self-filter + `< 10 ms` yield).
    pub fn on_evdev_event(
        &mut self,
        surface_mode: MotorSurfaceMode,
        event: EvdevInputEvent,
        holdoff_cooldown_ms: u64,
    ) -> PreemptEventReceipt {
        let rec = self
            .motor
            .on_evdev_event(surface_mode, event, holdoff_cooldown_ms);
        let _ = self.virtual_procs.reap_exited();
        if rec.preempted {
            if let Some(helper) = self.actuator_helper.as_mut() {
                let _ = helper.release_all();
            }
        }
        rec
    }

    /// Registers an ephemeral virtual-session child process tied to transaction `tx_id`.
    pub fn register_virtual_child(&mut self, tx_id: impl Into<String>, child: Child) {
        self.virtual_procs.register_child(tx_id, child);
    }

    /// Registers a simulated ephemeral virtual-session PID tied to transaction `tx_id`.
    pub fn register_simulated_virtual_pid(&mut self, tx_id: impl Into<String>, pid: u32) {
        self.virtual_procs.register_simulated_pid(tx_id, pid);
    }

    fn ensure_session_mut(
        &mut self,
        session_id: &str,
        now_mono_ms: u64,
    ) -> &mut GateSessionState {
        if !self.sessions.contains_key(session_id) {
            while self.sessions.len() >= MAX_GATE_SESSIONS {
                if let Some(oldest) = self.session_order.pop_front() {
                    self.sessions.remove(&oldest);
                } else {
                    break;
                }
            }
            let sid = session_id.to_owned();
            let initial_taint = self.daemon_taint;
            self.session_order.push_back(sid.clone());
            self.sessions.insert(
                sid.clone(),
                GateSessionState::new_with_taint(sid, now_mono_ms, initial_taint),
            );
        }
        self.sessions
            .get_mut(session_id)
            .expect("session inserted above")
    }

    pub fn open_session(&mut self, session_id: impl Into<String>, now_mono_ms: u64) {
        let sid = session_id.into();
        let _ = self.ensure_session_mut(&sid, now_mono_ms);
    }

    pub fn session_taint(&self, session_id: &str) -> Option<TaintTag> {
        self.sessions
            .get(session_id)
            .map(|s| s.taint().join(self.daemon_taint))
    }

    /// Monotonically marks a session AND the daemon epoch `Tainted` when external files,
    /// logs, or AT-SPI trees are read (`GATE-02`).
    pub fn record_untrusted_read(
        &mut self,
        session_id: &str,
        source: TaintSource,
        now_mono_ms: u64,
    ) {
        self.daemon_taint = self.daemon_taint.join(TaintTag::Tainted);
        let sess = self.ensure_session_mut(session_id, now_mono_ms);
        sess.record_untrusted_read(source);
    }

    /// Issues a single-use HMAC challenge for a tainted Tier 2/3 action.
    pub fn request_approval_challenge(
        &mut self,
        session_id: &str,
        packet: &ActionPacket,
        now_mono_ms: u64,
        ttl_ms: u64,
    ) -> Result<PendingApproval, GateError> {
        packet.validate_syntax()?;
        let action_sha = packet.action_sha256();
        Ok(self
            .approval_gate
            .issue_challenge(session_id, action_sha, now_mono_ms, ttl_ms))
    }

    /// Evaluates and executes an `ActionPacket` enforcing:
    /// 1. Deterministic CFG + Bidi/Control text rejection (`[B2]`, `[N3]`)
    /// 2. Monotonic Taint Lattice (`AtSpiQuery` unconditionally taints session)
    /// 3. Physical Channel Separation (`approve.sock` vs `agent.sock`) + constant-time HMAC-SHA256 (`[B1]`)
    /// 4. Path Confinement + Two-Phase WAL (`TxJournal`) + `ENOSPC`/Inode Guard (`[B3]`, `[B4]`)
    /// 5. Seat-Isolated Wayland (`VirtWayland` vs `SharedPrimary`) & `< 10 ms` `evdev` preemption
    pub fn submit_action(
        &mut self,
        session_id: &str,
        channel: ChannelKind,
        packet: &ActionPacket,
        approval: Option<&ApprovalToken>,
        now_mono_ms: u64,
    ) -> Result<GateOutcome, GateError> {
        // 1. Validate CFG + Bidi/Control characters before anything else.
        packet.validate_syntax()?;

        // Reject any approval token smuggling over agent.sock even for untainted actions!
        if approval.is_some() && channel != ChannelKind::ApproveSock {
            return Err(GateError::PermissionDenied(
                "approval token smuggled on agent.sock rejected (EPERM)".into(),
            ));
        }

        let daemon_taint = self.daemon_taint;
        let sess = self.ensure_session_mut(session_id, now_mono_ms);
        let effective_taint = sess.taint().join(daemon_taint);

        let tier = packet.tier();
        // GATE-18: Emergency `ReleaseAll`-only GUI motor packets are strictly safety releases
        // and must NEVER be blocked by taint approval denial on `agent.sock`!
        let is_emergency_release_only = matches!(
            packet,
            ActionPacket::GuiMotorAct { spec }
                if !spec.ops.is_empty()
                    && spec.ops.iter().all(|op| matches!(op, BoundedGuiOp::ReleaseAll))
        );
        let policy_escalates_virt = self.escalate_tainted_virt_wayland
            && effective_taint.is_tainted()
            && matches!(
                packet,
                ActionPacket::GuiMotorAct { spec }
                    if spec.surface_mode == MotorSurfaceMode::VirtWayland
            );
        let base_requires_approval = match tier {
            crate::taint::ActionTier::Tier0ReadTelemetry
            | crate::taint::ActionTier::Tier1ScratchWrite => false,
            crate::taint::ActionTier::Tier2SystemMutate => effective_taint.is_tainted(),
            crate::taint::ActionTier::Tier3ExternalSensitive => true,
        };
        let needs_approval =
            !is_emergency_release_only && (base_requires_approval || policy_escalates_virt);

        if needs_approval {
            if let Some(tok) = approval {
                let action_sha = packet.action_sha256();
                self.approval_gate.verify_and_consume(
                    channel,
                    tok,
                    session_id,
                    action_sha,
                    now_mono_ms,
                )?;
            } else {
                let verdict = self.guard_harness.evaluate_taint_gate(
                    effective_taint.is_tainted(),
                    needs_approval,
                    format!("session='{session_id}' tier={tier:?} taint={effective_taint:?}"),
                );
                if matches!(verdict, GuardVerdict::Block { .. }) {
                    return Err(GateError::PermissionDenied(format!(
                        "session '{session_id}' (taint={effective_taint:?}) cannot execute {tier:?} without approve.sock HMAC token"
                    )));
                }
            }
        }

        match packet {
            ActionPacket::ReadTelemetry { kind } => Ok(GateOutcome::TelemetryAllowed {
                summary: format!("telemetry:{kind:?}:ok"),
            }),
            ActionPacket::ScratchWrite { rel_path, contents } => {
                let confined = self
                    .journal
                    .sandbox()
                    .confine_relative(&format!("scratch/{rel_path}"), true)?;
                crate::storage::AtomicCowDirDriver::atomic_write_file(
                    &confined,
                    contents,
                    Some(0o600),
                    false,
                )?;
                Ok(GateOutcome::ScratchWritten {
                    rel_path: rel_path.clone(),
                    bytes_written: contents.len(),
                })
            }
            ActionPacket::MutateFiles { ops } => {
                let _ = self.virtual_procs.reap_exited();
                let receipt =
                    self.journal
                        .execute_transaction_for_session(Some(session_id), ops, now_mono_ms)?;
                Ok(GateOutcome::TxCommitted(receipt))
            }
            ActionPacket::ExecDirectSpec { spec } => {
                let out = self.execute_safe_spec(spec)?;
                Ok(GateOutcome::ExecCompleted(out))
            }
            ActionPacket::DbusCall { unit, .. } => {
                Ok(GateOutcome::DbusDispatched { unit: unit.clone() })
            }
            ActionPacket::AtSpiQuery { app_id, .. } => {
                // Reading GUI accessibility tree unconditionally taints the session AND daemon epoch (`GATE-02`)!
                self.daemon_taint = self.daemon_taint.join(TaintTag::Tainted);
                if let Some(s) = self.sessions.get_mut(session_id) {
                    s.record_untrusted_read(TaintSource::AtSpiQuery);
                }
                Ok(GateOutcome::AtSpiReturnedTainted {
                    app_id: app_id.clone(),
                    session_taint: TaintTag::Tainted,
                })
            }
            ActionPacket::ExternalSend { endpoint, .. } => Ok(GateOutcome::ExternalSendAuthorized {
                endpoint: endpoint.clone(),
            }),
            ActionPacket::GuiMotorAct { spec } => {
                let mut receipt = self.motor.execute_gui_motor(spec, now_mono_ms)?;
                if let Some(helper) = self.actuator_helper.as_mut() {
                    if receipt.preempted {
                        let rel = helper.release_all()?;
                        receipt.stuck_keys = rel.stuck_keys as usize;
                    } else {
                        let mut executed = 0usize;
                        for op in &spec.ops {
                            let reply = helper.actuate(spec.surface_mode, op)?;
                            receipt.stuck_keys = reply.stuck_keys as usize;
                            receipt.preempt_total_us =
                                receipt.preempt_total_us.max(reply.latency_us);
                            if reply.preempted {
                                let rel = helper.release_all()?;
                                receipt.preempted = true;
                                receipt.release_all_emitted = true;
                                receipt.ops_executed = executed;
                                receipt.stuck_keys = rel.stuck_keys as usize;
                                break;
                            }
                            executed += 1;
                        }
                    }
                }
                Ok(GateOutcome::GuiMotorExecuted(receipt))
            }
        }
    }

    /// Evaluates post-action telemetry via [`evaluate_metacognitive_rollback`] and, upon fault:
    /// 1. Immediately terminates & reaps all registered ephemeral virtual-session child processes,
    /// 2. Atomically rolls back the committed or open `TxJournal` transaction in `< 240 ms`
    ///    verifying 100% pre-image SHA-256 parity and `0` orphan `AbsentCreated` tombstones,
    /// 3. Emits a CRC32C-verified [`FailureEpisodeRecord`] tagged strictly for `model_num_layers - 1`
    ///    (`Post-Attn(40) MoE(40)` `Layer 39`, preventing any `l < 39` KV/DeltaNet drift).
    pub fn evaluate_and_rollback_action(
        &mut self,
        telemetry: &ActionOutcomeTelemetry,
    ) -> Result<MetacognitiveRollbackReport, GateError> {
        let decision = evaluate_metacognitive_rollback(
            telemetry.exit_code,
            telemetry.visual_prediction_err,
            telemetry.tau_vis_err,
            telemetry.logit_norm_entropy,
            telemetry.hippocampus_grounded_sim,
            telemetry.estimated_wal_restore_ms,
        );

        if !decision.trigger_rollback {
            return Ok(MetacognitiveRollbackReport {
                decision,
                rolled_back: false,
                terminated_processes: 0,
                restored_existed: 0,
                unlinked_created: 0,
                preimage_sha256_verified: 0,
                orphan_tombstones: 0,
                rollback_elapsed_ms: 0.0,
                within_240ms_sla: decision.within_240ms_sla,
                failure_episode: None,
            });
        }

        let t0 = Instant::now();

        // 1. Immediately terminate and reap all ephemeral virtual-session child processes.
        let reap = self.virtual_procs.terminate_and_reap_tx(&telemetry.tx_id);

        // 2. Atomically revert committed or open TxJournal transaction to pre-image state.
        let (expected_entries, restored_existed, unlinked_created) = if let Some(entries) = self
            .journal
            .find_committed_entries(&telemetry.tx_id, &telemetry.snapshot_id)
        {
            let restore = self
                .journal
                .undo_committed(&telemetry.tx_id, &telemetry.snapshot_id)?;
            (entries, restore.restored_existed, restore.unlinked_created)
        } else if let Some(entries) = self.journal.find_open_entries_on_disk(&telemetry.tx_id) {
            let rec = self.journal.recover_on_startup()?;
            (entries, rec.restored_existed, rec.unlinked_created)
        } else {
            return Err(GateError::JournalError(format!(
                "atomic rollback failed: no committed or open tx matching (tx_id='{}', snapshot_id='{}')",
                telemetry.tx_id, telemetry.snapshot_id
            )));
        };

        // Independent 100% pre-image SHA-256 parity and 0-orphan-tombstone verification.
        let mut preimage_sha256_verified = 0usize;
        let mut orphan_tombstones = 0usize;
        for entry in &expected_entries {
            let confined = self
                .journal
                .sandbox()
                .confine_relative(&entry.rel_path, true)?;
            match &entry.kind {
                SnapshotEntryKind::Existed { pre_sha256, .. } => {
                    let live_bytes = fs::read(&confined)?;
                    let live_sha = sha256(&live_bytes);
                    if live_sha != *pre_sha256 {
                        return Err(GateError::JournalError(format!(
                            "post-rollback pre-image SHA-256 mismatch for '{}': expected {}, got {}",
                            entry.rel_path,
                            to_hex(pre_sha256),
                            to_hex(&live_sha)
                        )));
                    }
                    preimage_sha256_verified += 1;
                }
                SnapshotEntryKind::AbsentCreated => {
                    if confined.exists() {
                        orphan_tombstones += 1;
                    }
                }
            }
        }

        if orphan_tombstones > 0 {
            return Err(GateError::JournalError(format!(
                "post-rollback verification detected {orphan_tombstones} orphan AbsentCreated tombstone(s)"
            )));
        }

        let rollback_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let within_240ms_sla =
            rollback_elapsed_ms < ATOMIC_ROLLBACK_SLA_MS && decision.within_240ms_sla;

        // 3. Emit CRC32C-verified FailureEpisodeRecord targeting strictly final layer (num_layers - 1).
        let failure_episode = if decision.emit_sleep_episode {
            let target_layer_idx = telemetry.model_num_layers.checked_sub(1).ok_or_else(|| {
                GateError::InvalidCfg(
                    "model_num_layers must be >= 1 for FailureEpisodeRecord".into(),
                )
            })?;
            let elapsed_u32 = rollback_elapsed_ms
                .round()
                .clamp(0.0, f64::from(u32::MAX)) as u32;
            let rec = FailureEpisodeRecord::new(
                &telemetry.tx_id,
                &telemetry.session_id,
                target_layer_idx,
                telemetry.model_num_layers,
                telemetry.cluster_tag,
                telemetry.exit_code,
                elapsed_u32,
                decision.sleep_priority_q16,
                telemetry.hidden_post_norm.clone(),
                telemetry.correction_dir.clone(),
            )
            .map_err(|e| GateError::JournalError(format!("FailureEpisodeRecord error: {e}")))?;
            if !rec.verify_crc32c() {
                return Err(GateError::JournalError(
                    "FailureEpisodeRecord CRC32C verification failed".into(),
                ));
            }
            Some(rec)
        } else {
            None
        };

        Ok(MetacognitiveRollbackReport {
            decision,
            rolled_back: true,
            terminated_processes: reap.total_terminated(),
            restored_existed,
            unlinked_created,
            preimage_sha256_verified,
            orphan_tombstones,
            rollback_elapsed_ms,
            within_240ms_sla,
            failure_episode,
        })
    }

    /// Spawns a manual-`@cli` subscription binary inside `daehan-gated` Landlock confinement
    /// (`IpcGateOp::SpawnConfinedReadOnlyCli`, `spec.md` §4.2.2) and monotonically taints the
    /// session (`ProviderOrigin::ExternalUntrusted` -> `TaintTag::Tainted`).
    pub fn spawn_confined_readonly_cli(
        &mut self,
        session_id: &str,
        payload: &SpawnConfinedReadOnlyCliPayload,
        now_mono_ms: u64,
    ) -> Result<SpawnConfinedReadOnlyCliResult, GateError> {
        let res = crate::confinement::execute_confined_readonly_cli_with_options(
            payload,
            &self.cli_exec_options,
        )?;
        self.record_untrusted_read(session_id, TaintSource::ExternalNetworkRead, now_mono_ms);
        Ok(res)
    }

    fn execute_safe_spec(&self, spec: &SafeExecSpec) -> Result<DirectExecOutput, GateError> {
        spec.execute_in_sandbox(self.journal.sandbox())
    }

    pub fn recover_after_daemon_crash(&mut self) -> Result<RecoveryReport, GateError> {
        self.journal.recover_on_startup()
    }

    /// Convenience helper creating a matched operator `ApproveChannel` for tests/demos.
    pub fn new_operator_approve_channel(operator_hmac_key: [u8; 32]) -> ApproveChannel {
        ApproveChannel::default_production(operator_hmac_key)
    }
}
