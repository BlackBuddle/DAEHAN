// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]
//! Unmocked `E2-Spine` tests for non-blocking `daehan-gate` IPC actor modularization:
//! - Concurrent health/status (`PingStatus`) and `approve.sock` preemption responsiveness
//!   while silent slow clients occupy `agent.sock` and concurrent motor + WAL ops execute.
//! - `DHG1` CRC32C wire framing + `SpawnConfinedReadOnlyCli` codec parity.
//! - `TxJournal` mid-batch rollback, durable `PINNED=1`, `.corrupt` quarantine, and `recover_one`.
//! - `MotorSpinalController` seat isolation, `0xDAE4:0x0001` self-event filtering, and holdoff.

use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{
    BoundedGuiOp, MotorSurfaceMode, SpawnConfinedReadOnlyCliPayload,
    SpawnConfinedReadOnlyCliResult,
};
use daehan_gate::{
    decode_rpc_request, decode_rpc_response, encode_rpc_request, encode_rpc_response,
    read_ipc_frame, run_gate_server_with_shutdown, sd_notify_state, write_ipc_frame, ActionPacket,
    EvdevInputEvent, FileMutationOp, GateError, GateOutcome, GateRpcRequest, GateRpcResponse,
    GateServerConfig, GateSocketClient, GuiMotorSpec, MotorSpinalController, QuotaPolicy,
    SimulatedCrashPoint, TxJournal, DEFAULT_VIRT_WAYLAND_DISPLAY, GATE_IPC_MAX_PAYLOAD_BYTES,
    GATE_IPC_SERVER_FRAME_DEADLINE_MS, HELPER_MAX_LINE_BYTES, HELPER_RPC_TIMEOUT,
    MAX_GUI_MOTOR_OPS,
};

static GATE_E2_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = GATE_E2_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("b2_gate_actor_{tag}_{}_{}", std::process::id(), seq));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn wait_for_gate_ready(approve_sock: &Path) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(mut client) =
            GateSocketClient::connect_approve(approve_sock, Duration::from_millis(500))
        {
            if let Ok(status) = client.ping_status() {
                if status.contains("\"daemon\":\"daehan-gated\"") {
                    return;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for daehan-gated at {}",
            approve_sock.display()
        );
        thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
fn open_silent_connection(endpoint: &Path) -> Option<std::os::unix::net::UnixStream> {
    std::os::unix::net::UnixStream::connect(endpoint).ok()
}

#[cfg(not(unix))]
fn open_silent_connection(endpoint: &Path) -> Option<std::net::TcpStream> {
    let raw = fs::read_to_string(endpoint).ok()?;
    let addr_str = raw.split_whitespace().next()?;
    let addr: std::net::SocketAddr = addr_str.parse().ok()?;
    std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()
}

#[test]
fn nonblocking_actor_serves_health_and_preempt_while_silent_clients_and_motor_wal_ops_run() {
    assert_eq!(GATE_IPC_SERVER_FRAME_DEADLINE_MS, 500);
    assert_eq!(HELPER_MAX_LINE_BYTES, 4096);
    assert_eq!(HELPER_RPC_TIMEOUT, Duration::from_millis(500));

    let tmp = TempDirGuard::new("nonblocking_actor");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    let run_dir = tmp.path().join("run");
    let agent_sock = run_dir.join("agent.sock");
    let approve_sock = run_dir.join("approve.sock");

    let mut cfg = GateServerConfig::new(
        &sandbox,
        &state,
        &agent_sock,
        &approve_sock,
        [0x5Au8; 32],
    );
    cfg.socket_timeout = Duration::from_millis(400);

    let shutdown = Arc::new(AtomicBool::new(false));
    let server_shutdown = Arc::clone(&shutdown);
    let server_cfg = cfg.clone();
    let server_handle =
        thread::spawn(move || run_gate_server_with_shutdown(&server_cfg, Some(server_shutdown)));
    wait_for_gate_ready(&approve_sock);

    // 1. Open 12 silent slow-loris connections on `agent.sock` (writing 0 bytes / partial header).
    let mut silent_conns = Vec::new();
    for i in 0..12 {
        if let Some(mut conn) = open_silent_connection(&agent_sock) {
            if i % 2 == 0 {
                let _ = conn.write_all(b"DH");
            }
            silent_conns.push(conn);
        }
    }
    assert_eq!(silent_conns.len(), 12, "all 12 silent connections must connect");

    // 2. Launch concurrent WAL (`MutateFiles`) + GUI Motor (`VirtWayland`) worker threads on `agent.sock`.
    let agent_for_wal = agent_sock.clone();
    let wal_worker = thread::spawn(move || {
        let mut client =
            GateSocketClient::connect_agent(&agent_for_wal, Duration::from_secs(3)).expect("wal client");
        for i in 0..4u32 {
            let outcome = client
                .submit_action(
                    "sess-wal",
                    ActionPacket::MutateFiles {
                        ops: vec![FileMutationOp::WriteFile {
                            rel_path: format!("notes_{i}.txt"),
                            contents: format!("wal-payload-{i}").into_bytes(),
                            mode: Some(0o644),
                        }],
                    },
                    None,
                    1_000 + u64::from(i),
                )
                .expect("WAL MutateFiles must succeed concurrently");
            assert!(matches!(outcome, GateOutcome::TxCommitted(_)));
        }
    });

    let agent_for_motor = agent_sock.clone();
    let motor_worker = thread::spawn(move || {
        let mut client =
            GateSocketClient::connect_agent(&agent_for_motor, Duration::from_secs(3))
                .expect("motor client");
        for i in 0..4u16 {
            let spec = GuiMotorSpec::virt_wayland(
                DEFAULT_VIRT_WAYLAND_DISPLAY,
                vec![
                    BoundedGuiOp::PointerMove {
                        x_px: 100 + i * 10,
                        y_px: 120,
                    },
                    BoundedGuiOp::ReleaseAll,
                ],
            );
            let outcome = client
                .submit_action(
                    "sess-motor",
                    ActionPacket::GuiMotorAct { spec },
                    None,
                    2_000 + u64::from(i),
                )
                .expect("VirtWayland motor op must succeed concurrently");
            assert!(matches!(outcome, GateOutcome::GuiMotorExecuted(_)));
        }
    });

    // 3. Concurrently issue `PingStatus` AND `InjectPhysicalEvdev` on `approve.sock`:
    //    MUST NOT stall behind the 12 silent `agent.sock` clients!
    let mut approve_client =
        GateSocketClient::connect_approve(&approve_sock, Duration::from_secs(2))
            .expect("connect approve");
    let t_ping = Instant::now();
    for _ in 0..5 {
        let status = approve_client.ping_status().expect("approve PingStatus");
        assert!(status.contains("\"daemon\":\"daehan-gated\""));
        assert!(status.contains("\"forbid_unsafe\":true"));
    }
    let ping_5x_ms = t_ping.elapsed().as_secs_f64() * 1000.0;
    assert!(
        ping_5x_ms < 300.0,
        "approve.sock PingStatus stalled behind silent agent clients: {ping_5x_ms:.2} ms"
    );

    let t_preempt = Instant::now();
    let preempt = approve_client
        .inject_physical_evdev(EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 5_000, 120))
        .expect("approve InjectPhysicalEvdev");
    assert!(preempt.preempted);
    assert!(preempt.within_10ms_sla);
    assert!(
        t_preempt.elapsed() < Duration::from_millis(200),
        "approve preempt RTT stalled: {:?}",
        t_preempt.elapsed()
    );

    wal_worker.join().expect("wal worker join");
    motor_worker.join().expect("motor worker join");

    // 4. Clean shutdown via `approve.sock` `DaemonStop` while silent connections are still open.
    approve_client.request_stop().expect("request_stop");
    drop(silent_conns);

    let summary = server_handle
        .join()
        .expect("server join")
        .expect("server clean exit");
    assert!(summary.stopped_cleanly);
    assert!(summary.agent_requests >= 8);
    assert!(summary.approve_requests >= 7);
    assert!(summary.preemptions >= 1);
}

#[test]
fn dhg1_frame_codec_roundtrip_including_confined_cli_and_corruption_rejection() {
    assert!(sd_notify_state("").is_err());

    let req = GateRpcRequest::SpawnConfinedReadOnlyCli {
        session_id: "sess-cli".into(),
        payload: SpawnConfinedReadOnlyCliPayload {
            request_id: 42,
            vendor_id: "codex".into(),
            resolved_binary_path: "/usr/bin/codex".into(),
            fixed_flags_argv: vec!["exec".into(), "--read-only".into()],
            empty_temp_cwd: "/run/daehan/cli_cwd_42".into(),
            isolated_home_dir: "/run/daehan/cli_home_42".into(),
            stdin_prompt_utf8: "audit status".into(),
            ttfb_timeout_ms: 2_000,
            turn_timeout_ms: 5_000,
        },
    };
    let payload = encode_rpc_request(&req).expect("encode confined cli req");
    let mut wire = Vec::new();
    write_ipc_frame(&mut wire, &payload).expect("write frame");
    assert_eq!(&wire[0..4], b"DHG1");
    let decoded_payload = read_ipc_frame(&mut Cursor::new(&wire)).expect("read frame");
    assert_eq!(decode_rpc_request(&decoded_payload).expect("decode"), req);

    let resp = GateRpcResponse::ConfinedCliOutcome(Ok(SpawnConfinedReadOnlyCliResult {
        request_id: 42,
        exit_code: 0,
        landlock_enforced: true,
        redacted_stdout_utf8: "ok".into(),
        redacted_stderr_utf8: String::new(),
    }));
    let r_bytes = encode_rpc_response(&resp).expect("encode resp");
    assert_eq!(decode_rpc_response(&r_bytes).expect("decode resp"), resp);

    // Corrupted CRC32C and oversized frames fail closed.
    let mut corrupted = wire;
    corrupted[10] ^= 0xFF;
    assert!(read_ipc_frame(&mut Cursor::new(&corrupted)).is_err());
    assert!(write_ipc_frame(&mut Vec::new(), &vec![0xABu8; GATE_IPC_MAX_PAYLOAD_BYTES + 1]).is_err());
}

#[test]
fn tx_journal_durable_pin_corrupt_quarantine_and_surgical_recover_one() {
    let tmp = TempDirGuard::new("journal_mod");
    let sandbox = tmp.path().join("sandbox");
    let state = tmp.path().join("state");
    fs::create_dir_all(&sandbox).expect("mkdir sandbox");
    fs::write(sandbox.join("alpha.txt"), b"v0").expect("seed alpha");

    let mut journal = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).expect("open");
    journal.set_strict_fsync(false);
    assert!(!journal.is_faulted());

    // 1. Committed tx with durable `PINNED=1` survives reopen.
    let c1 = journal
        .execute_transaction_for_session(
            Some("sess-a"),
            &[FileMutationOp::WriteFile {
                rel_path: "alpha.txt".into(),
                contents: b"v1".to_vec(),
                mode: Some(0o644),
            }],
            100,
        )
        .expect("commit c1");
    assert_eq!(journal.tx_owner_session(&c1.tx_id).as_deref(), Some("sess-a"));
    journal.pin_snapshot(&c1.tx_id).expect("pin c1");
    assert_eq!(journal.pinned_snapshot_count(), 1);

    // 2. Crash after half mutate leaves `.open` WAL; surgical `recover_one` reverts it cleanly.
    let _ = journal.execute_transaction_with_fault(
        &[
            FileMutationOp::WriteFile {
                rel_path: "alpha.txt".into(),
                contents: b"corrupted-half".to_vec(),
                mode: Some(0o644),
            },
            FileMutationOp::WriteFile {
                rel_path: "beta.txt".into(),
                contents: b"second".to_vec(),
                mode: Some(0o644),
            },
        ],
        200,
        Some(SimulatedCrashPoint::AfterHalfMutateBeforeCommit),
    );
    let open_tx = fs::read_dir(journal.journal_dir())
        .expect("readdir journal")
        .filter_map(Result::ok)
        .find_map(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.strip_suffix(".open").map(str::to_owned)
        })
        .expect("expected .open WAL");
    let rep = journal.recover_one(&open_tx).expect("recover_one");
    assert!(rep.restored_existed >= 1);
    assert_eq!(fs::read(sandbox.join("alpha.txt")).expect("read alpha"), b"v1");

    // 3. Corrupt `.open` WAL is quarantined to `.open.corrupt` on startup without bricking open().
    let corrupt_path = journal.journal_dir().join("tx_999_000999.open");
    fs::write(&corrupt_path, "TX_ID=tx_999_000999\nCRC32C=deadbeef\n").expect("write corrupt");
    drop(journal);

    let reopened = TxJournal::open(&sandbox, &state, QuotaPolicy::default()).expect("reopen");
    assert_eq!(reopened.pinned_snapshot_count(), 1);
    assert_eq!(reopened.tx_owner_session(&c1.tx_id).as_deref(), Some("sess-a"));
    assert!(reopened.journal_dir().join("tx_999_000999.open.corrupt").is_file());
}

#[test]
fn motor_spinal_controller_seat_isolation_and_preemption_sla() {
    let ok_virt = GuiMotorSpec::virt_wayland(
        DEFAULT_VIRT_WAYLAND_DISPLAY,
        vec![BoundedGuiOp::PointerMove { x_px: 320, y_px: 240 }],
    );
    assert!(ok_virt.validate().is_ok());

    let mut bad_seat = ok_virt.clone();
    bad_seat.seat_id = "seat0".into();
    assert!(matches!(bad_seat.validate(), Err(GateError::ConfinementViolation(_))));

    let too_many = GuiMotorSpec::virt_wayland(
        DEFAULT_VIRT_WAYLAND_DISPLAY,
        vec![BoundedGuiOp::ReleaseAll; MAX_GUI_MOTOR_OPS + 1],
    );
    assert!(matches!(too_many.validate(), Err(GateError::InvalidCfg(_))));

    let mut ctrl = MotorSpinalController::new();
    ctrl.hold_virtual_key(30).unwrap();
    let self_rec = ctrl.on_evdev_event(
        MotorSurfaceMode::SharedPrimary,
        EvdevInputEvent::daehan_virtual_self(10_000, 120),
        1_500,
    );
    assert!(self_rec.is_virtual_self_event);
    assert!(!self_rec.preempted);
    assert_eq!(self_rec.remaining_stuck_keys, 1);

    let human_rec = ctrl.on_evdev_event(
        MotorSurfaceMode::SharedPrimary,
        EvdevInputEvent::physical_usb_human(0x046D, 0xC52B, 10_050, 180),
        1_500,
    );
    assert!(human_rec.preempted);
    assert_eq!(human_rec.remaining_stuck_keys, 0);
    assert!(human_rec.within_10ms_sla);

    // Emergency ReleaseAll bypasses holdoff cleanly.
    let release_only =
        GuiMotorSpec::shared_primary("wayland-0", vec![BoundedGuiOp::ReleaseAll], 1_500);
    assert!(release_only.is_emergency_release_only());
    let rel_res = ctrl.execute_gui_motor(&release_only, 10_200).unwrap();
    assert!(!rel_res.preempted);
    assert!(rel_res.release_all_emitted);
}
