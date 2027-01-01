#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Isolated Ring-3 privileged transaction gate (`daehan-gated`):
//! physical channel separation, monotonic taint lattice, closed `SafeExecSpec` CFG & Bidi guard,
//! seat-isolated Wayland & `< 10 ms` `evdev` spinal preemption, `< 240 ms` atomic process+WAL
//! metacognitive rollback with `Layer 39` `FailureEpisodeRecord` emission, two-phase `TxJournal`
//! WAL with safe undo, bounded snapshot ring, dual `ENOSPC`/inode guard, canonical path
//! confinement, and `RollbackStorage` drivers.

pub use daehan_contract::{
    BoundedGuiOp, FailureEpisodeRecord, GuardAuditEvent, GuardCheckKind, GuardMode, GuardProfile,
    GuardVerdict, MotorSurfaceMode, OsAppSurface, OsPortAllocRequest, OsPortAllocResult,
    OsPortEntry, OsPortProxyRequest, ParallelInputBatch, ParallelInputOp, ParallelInputResult,
    ParallelWorkspaceId, ParallelWorkspaceSpec, ParallelWorkspaceStatus, WorkspaceBackendKind,
    DAEHAN_PARALLEL_DISPLAY_PREFIX, DAEHAN_PARALLEL_SEAT_ID, DAEHAN_VIRTUAL_INPUT_PID,
    DAEHAN_VIRTUAL_INPUT_VID, LINUX_BUS_VIRTUAL, MAX_PARALLEL_WORKSPACES,
};
pub use daehan_core::WORKSPACE_VERSION;

pub mod cfg;
pub mod channel;
pub mod confinement;
pub mod crypto;
pub mod error;
pub mod gate;
pub mod guard_harness;
pub mod ipc_server;
pub mod journal;
pub mod motor;
pub mod parallel_workspace;
pub mod port_ctl;
pub mod redteam;
pub mod storage;
pub mod taint;

pub use cfg::{
    parse_safe_exec_request, validate_cfg_arg_token, validate_safe_text, ActionPacket,
    AllowedDbusMethod, AllowedDbusService, DirectExecOutput, DirectExecPlan, FileMutationOp,
    SafeExecSpec, TelemetryKind,
};
pub use channel::{
    AgentChannel, ApprovalGate, ApprovalToken, ApproveChannel, ChannelKind, PendingApproval,
    AGENT_SOCK_PATH, APPROVE_SOCK_PATH,
};
pub use confinement::{
    execute_confined_readonly_cli, execute_confined_readonly_cli_with_options,
    is_path_denied_by_cli_landlock, strip_suid_sgid, sync_dir, validate_confined_cli_payload,
    verify_file_security_info, ConfinedCliExecOptions, FileSecurityInfo, SandboxRoot,
    CLI_LANDLOCK_DENIED_SUBSTRINGS,
};
pub use crypto::{
    crc32c, ct_eq, ct_eq_32, fill_os_random, from_hex_32, generate_ephemeral_key_32, hmac_sha256,
    load_hmac_key_file_strict, sha256, to_hex, Sha256,
};
pub use error::GateError;
pub use gate::{DaehanGate, GateOutcome};
pub use guard_harness::{GuardHarness, GUARD_AUDIT_RING_CAP};
pub use parallel_workspace::ParallelWorkspacePool;
pub use port_ctl::{parse_proc_net_table, OsPortController};
pub use ipc_server::{
    decode_rpc_request, decode_rpc_response, encode_rpc_request, encode_rpc_response,
    read_ipc_frame, run_gate_server, run_gate_server_with_shutdown, sd_notify_state,
    write_ipc_frame, GateRpcRequest, GateRpcResponse, GateServerConfig, GateServerSummary,
    GateSocketClient, RollbackExecutionReceipt, GATE_IPC_DEFAULT_TIMEOUT_MS, GATE_IPC_MAGIC,
    GATE_IPC_MAX_PAYLOAD_BYTES, GATE_IPC_SERVER_FRAME_DEADLINE_MS, GATE_IPC_TICK_MS,
    GATE_IPC_WATCHDOG_INTERVAL_MS,
};
pub use journal::{
    CommitReceipt, PostImageRecord, RecoveryReport, SimulatedCrashPoint, TxJournal, TxPhase,
    TxRecord,
};
pub use motor::{
    ActionOutcomeTelemetry, ActuatorHelperActuationReply, ActuatorHelperBridge,
    ActuatorHelperStatus, EvdevInputEvent, GuiMotorSpec, MetacognitiveRollbackReport,
    MotorExecReceipt, MotorSpinalController, PreemptEventReceipt, ProcessReapReport,
    VirtualProcessRegistry, ATOMIC_ROLLBACK_SLA_MS, DEFAULT_HOLDOFF_COOLDOWN_MS,
    DEFAULT_VIRT_WAYLAND_DISPLAY, HELPER_MAX_LINE_BYTES, HELPER_RPC_TIMEOUT, MAX_GUI_MOTOR_OPS,
    MAX_HOLDOFF_COOLDOWN_MS, MAX_TRACKED_PRESSED_KEYS, MOTOR_PREEMPT_SLA_MS,
    SHARED_PRIMARY_SEAT_ID, VIRT_WAYLAND_DISPLAY_PREFIX, VIRT_WAYLAND_SEAT_ID,
};
pub use redteam::{run_redteam_100_suite, RedTeamReport};
pub use storage::{
    check_enospc_and_inode_guard, AtomicCowDirDriver, BtrfsCommandSpec, DiskQuotaSnapshot,
    HostStorageCaps, OverlayFsSpec, QuotaPolicy, RestoreReport, RollbackStorage, SnapshotEntry,
    SnapshotEntryKind, SnapshotHandle, StagingCleanupGuard, StorageDriverKind,
    DEFAULT_MAX_PINNED_SNAPSHOTS, DEFAULT_MAX_SNAPSHOTS, DEFAULT_MAX_SNAPSHOT_BYTES, MIN_FREE_PCT,
};
pub use taint::{ActionTier, GateSessionState, TaintSource, TaintTag};
