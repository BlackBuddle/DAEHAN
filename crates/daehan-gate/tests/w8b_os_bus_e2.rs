#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked `E2-Spine` closed-loop verification for Track `W8-1B`:
//! 1. 3 concurrent isolated workspaces (`id = 1, 2, 3`) executing `ParallelInputBatch`
//!    simultaneously with `seat0_human_active = true` (`0` `seat0` pause/interference)
//! 2. `OsPortController` busy-port conflict avoidance (`conflict_avoided == true`)
//! 3. Live localhost TCP forwarding proxy roundtrip + clean shutdown
//! 4. Unified detachable `GuardHarness` inside `DaehanGate` (`Enforce` / `Audit` / `Off`)
//!    with `< 0.24 s` `TxJournal` rollback & `seat0` `evdev` preemption active in ALL 3 modes
//! 5. `DHG1` IPC codec + dual-socket `OsGuardGet`/`OsGuardSet`/`OsWorkspaceList`/`OsPortScan`

use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use daehan_contract::{
    GuardCheckKind, GuardMode, GuardProfile, MotorSurfaceMode, OsPortAllocRequest,
    OsPortProxyRequest, ParallelInputBatch, ParallelInputOp, ParallelWorkspaceId,
    ParallelWorkspaceSpec, WorkspaceBackendKind,
};
use daehan_gate::{
    decode_rpc_request, decode_rpc_response, encode_rpc_request, encode_rpc_response,
    run_gate_server_with_shutdown, sha256, ActionOutcomeTelemetry, ActionPacket, ChannelKind,
    DaehanGate, EvdevInputEvent, FileMutationOp, GateError, GateOutcome, GateRpcRequest,
    GateRpcResponse, GateServerConfig, GateSocketClient, OsPortController, ParallelWorkspacePool,
    QuotaPolicy,
};

const PYTHON_ECHO_SCRIPT: &str = "\
import os, sys
wid = os.environ.get('DAEHAN_WORKSPACE_ID', '?')
seat = os.environ.get('ID_SEAT', '?')
disp = os.environ.get('WAYLAND_DISPLAY', '?')
for line in sys.stdin:
    sys.stdout.write(f'ws{wid}|{seat}|{disp}|{line.strip()}\\n')
    sys.stdout.flush()
";

fn find_python_binary() -> String {
    for candidate in ["python", "python3"] {
        if let Ok(out) = Command::new(candidate)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            if out.success() {
                return candidate.to_owned();
            }
        }
    }
    panic!("python or python3 binary is required for unmocked E2 workspace child test");
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1);
        let dir = std::env::temp_dir().join(format!(
            "daehan_w8b_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn test_e2_parallel_three_workspaces_concurrent_seat0_immune() {
    let py = find_python_binary();
    let mut pool = ParallelWorkspacePool::new();

    for id_num in 1u8..=3 {
        let status = pool
            .spawn_workspace(ParallelWorkspaceSpec {
                id: ParallelWorkspaceId::new(id_num).unwrap(),
                label: format!("worker-{id_num}"),
                backend: WorkspaceBackendKind::PipedInteractive,
                program: py.clone(),
                args: vec![
                    "-u".to_owned(),
                    "-c".to_owned(),
                    PYTHON_ECHO_SCRIPT.to_owned(),
                ],
                env_pairs: vec![("DAEHAN_TEST_TAG".to_owned(), format!("t{id_num}"))],
                wayland_display: None,
            })
            .expect("spawn isolated workspace");
        assert!(status.alive);
        assert!(status.seat0_isolated);
        assert_eq!(status.seat_id, "seat_daehan");
        assert_eq!(status.wayland_display, format!("daehan-virt-{id_num}"));
        assert!(status.pid > 0);
    }

    let batch = ParallelInputBatch {
        ops: vec![
            (
                ParallelWorkspaceId(1),
                ParallelInputOp::SendLine {
                    text: "alpha-job".to_owned(),
                },
            ),
            (
                ParallelWorkspaceId(2),
                ParallelInputOp::SendLine {
                    text: "beta-job".to_owned(),
                },
            ),
            (
                ParallelWorkspaceId(3),
                ParallelInputOp::SendLine {
                    text: "gamma-job".to_owned(),
                },
            ),
        ],
        seat0_human_active: true,
    };

    let results = pool.dispatch_parallel_batch(batch);
    assert_eq!(results.len(), 3);
    assert!(results.iter().all(|r| r.ok && r.error.is_none()));
    assert_eq!(
        results[0].output,
        "ws1|seat_daehan|daehan-virt-1|alpha-job"
    );
    assert_eq!(
        results[1].output,
        "ws2|seat_daehan|daehan-virt-2|beta-job"
    );
    assert_eq!(
        results[2].output,
        "ws3|seat_daehan|daehan-virt-3|gamma-job"
    );

    let live = pool.list_workspaces();
    assert_eq!(live.len(), 3);
    assert!(live.iter().all(|ws| ws.alive && ws.inputs_dispatched == 1));

    let surfaces = pool.discover_os_app_surfaces();
    assert!(surfaces.len() >= 3);
    assert!(surfaces.iter().any(|s| s.id == "ws-1"));
    assert!(surfaces.iter().any(|s| s.id == "ws-2"));
    assert!(surfaces.iter().any(|s| s.id == "ws-3"));

    pool.shutdown_all();
    assert_eq!(pool.workspace_count(), 0);
}

#[test]
fn test_e2_port_controller_conflict_avoidance_and_live_tcp_proxy() {
    let mut ctrl = OsPortController::new();

    // 1. Occupy a real localhost TCP port and confirm conflict avoidance.
    let busy_listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind busy listener");
    let busy_port = busy_listener.local_addr().unwrap().port();

    let alloc = ctrl
        .allocate_free_port(OsPortAllocRequest {
            preferred_port: Some(busy_port),
            label: "busy-avoidance".to_owned(),
        })
        .expect("allocate free port");
    assert!(alloc.conflict_avoided);
    assert_ne!(alloc.allocated_port, busy_port);
    assert!(alloc.allocated_port > 0);
    drop(busy_listener);

    // 2. Start a real TCP echo server on an ephemeral port and proxy traffic through OsPortController.
    let echo_listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind echo server");
    let echo_port = echo_listener.local_addr().unwrap().port();
    let echo_stop = Arc::new(AtomicBool::new(false));
    let echo_stop_bg = Arc::clone(&echo_stop);
    echo_listener.set_nonblocking(true).unwrap();

    let echo_handle = thread::spawn(move || {
        while !echo_stop_bg.load(Ordering::Acquire) {
            match echo_listener.accept() {
                Ok((mut conn, _)) => {
                    let _ = conn.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 1024];
                    loop {
                        match conn.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                if conn.write_all(&buf[..n]).is_err() {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
                Err(_) => thread::sleep(Duration::from_millis(5)),
            }
        }
    });

    let proxy_entry = ctrl
        .start_proxy(OsPortProxyRequest {
            listen_port: None,
            target_port: echo_port,
            label: "echo-proxy".to_owned(),
        })
        .expect("start localhost tcp proxy");
    assert!(proxy_entry.managed_by_daehan);
    let proxy_port = proxy_entry.local_port;
    assert_ne!(proxy_port, echo_port);

    let scanned = ctrl.scan_ports();
    assert!(scanned
        .iter()
        .any(|e| e.local_port == proxy_port && e.managed_by_daehan));

    // Real TCP roundtrip across the proxy.
    let payload = b"daehan-v42-os-bus-proxy-roundtrip-ok";
    let mut client =
        TcpStream::connect(("127.0.0.1", proxy_port)).expect("connect to proxy listener");
    client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    client.write_all(payload).expect("write proxy payload");
    let _ = client.shutdown(Shutdown::Write);
    let mut echoed = Vec::new();
    client.read_to_end(&mut echoed).expect("read echoed bytes");
    assert_eq!(echoed.as_slice(), payload);

    assert!(ctrl.stop_proxy(proxy_port));
    ctrl.shutdown_all();
    echo_stop.store(true, Ordering::Release);
    let _ = echo_handle.join();
}

#[test]
fn test_e2_guard_harness_modes_taint_toggle_and_tx_rollback_preserved() {
    let tmp = TempDirGuard::new("guard_modes");
    let sandbox = tmp.0.join("sandbox");
    let state = tmp.0.join("state");
    fs::create_dir_all(&sandbox).unwrap();
    fs::create_dir_all(&state).unwrap();

    let original_bytes = b"initial-clean-state\n";
    fs::write(sandbox.join("target.txt"), original_bytes).unwrap();

    let key = sha256(b"w8b-e2-guard-key");
    let mut gate = DaehanGate::new(&sandbox, &state, key, QuotaPolicy::default()).unwrap();
    gate.journal_mut().set_strict_fsync(false);
    assert_eq!(gate.guard_mode(), GuardMode::Enforce);

    // Taint session via AtSpiQuery.
    let taint_res = gate
        .submit_action(
            "sess-w8b",
            ChannelKind::AgentSock,
            &ActionPacket::AtSpiQuery {
                app_id: "firefox".to_owned(),
                role_filter: "button".to_owned(),
            },
            None,
            100,
        )
        .unwrap();
    assert!(matches!(taint_res, GateOutcome::AtSpiReturnedTainted { .. }));

    let mutate_pkt = ActionPacket::MutateFiles {
        ops: vec![FileMutationOp::WriteFile {
            rel_path: "target.txt".to_owned(),
            contents: b"mutated-in-audit-mode\n".to_vec(),
            mode: Some(0o600),
        }],
    };

    // 1. Enforce mode: tainted Tier2SystemMutate MUST be blocked without HMAC token.
    let err = gate
        .submit_action("sess-w8b", ChannelKind::AgentSock, &mutate_pkt, None, 110)
        .expect_err("Enforce mode must block tainted Tier2SystemMutate");
    assert!(matches!(err, GateError::PermissionDenied(_)));

    // 2. Audit mode: tainted Tier2SystemMutate SUCCEEDS and records a GuardAuditEvent.
    let _ = gate.drain_guard_audit_events();
    gate.set_guard_mode(GuardMode::Audit);
    let audit_out = gate
        .submit_action("sess-w8b", ChannelKind::AgentSock, &mutate_pkt, None, 120)
        .expect("Audit mode must unlock tainted Tier2SystemMutate");
    let commit_audit = match audit_out {
        GateOutcome::TxCommitted(r) => r,
        other => panic!("expected TxCommitted, got {other:?}"),
    };
    let events = gate.guard_audit_events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].check_kind, GuardCheckKind::TaintApproval);
    assert_eq!(events[0].mode, GuardMode::Audit);
    assert_eq!(
        fs::read(sandbox.join("target.txt")).unwrap(),
        b"mutated-in-audit-mode\n"
    );

    // TxJournal rollback remains 100% active in Audit mode!
    let rb_audit = gate
        .evaluate_and_rollback_action(&ActionOutcomeTelemetry {
            session_id: "sess-w8b".to_owned(),
            tx_id: commit_audit.tx_id,
            snapshot_id: commit_audit.snapshot_id,
            exit_code: 1,
            visual_prediction_err: 0.9,
            tau_vis_err: 0.3,
            logit_norm_entropy: 0.8,
            hippocampus_grounded_sim: 0.2,
            estimated_wal_restore_ms: 5.0,
            model_num_layers: 40,
            cluster_tag: 7,
            hidden_post_norm: vec![0.1; 8],
            correction_dir: vec![0.2; 8],
        })
        .expect("TxJournal rollback must work in Audit mode");
    assert!(rb_audit.rolled_back);
    assert!(rb_audit.within_240ms_sla);
    assert_eq!(fs::read(sandbox.join("target.txt")).unwrap(), original_bytes);

    // 3. Off mode: tainted Tier2SystemMutate SUCCEEDS with 0 audit events.
    let _ = gate.drain_guard_audit_events();
    gate.set_guard_mode(GuardMode::Off);
    let off_out = gate
        .submit_action("sess-w8b", ChannelKind::AgentSock, &mutate_pkt, None, 130)
        .expect("Off mode must unlock tainted Tier2SystemMutate");
    let commit_off = match off_out {
        GateOutcome::TxCommitted(r) => r,
        other => panic!("expected TxCommitted, got {other:?}"),
    };
    assert!(gate.guard_audit_events().is_empty());

    // TxJournal rollback AND seat0 evdev preemption remain active in Off mode!
    let rb_off = gate
        .evaluate_and_rollback_action(&ActionOutcomeTelemetry {
            session_id: "sess-w8b".to_owned(),
            tx_id: commit_off.tx_id,
            snapshot_id: commit_off.snapshot_id,
            exit_code: 2,
            visual_prediction_err: 0.8,
            tau_vis_err: 0.3,
            logit_norm_entropy: 0.7,
            hippocampus_grounded_sim: 0.1,
            estimated_wal_restore_ms: 5.0,
            model_num_layers: 40,
            cluster_tag: 9,
            hidden_post_norm: vec![0.1; 8],
            correction_dir: vec![0.2; 8],
        })
        .expect("TxJournal rollback must work in Off mode");
    assert!(rb_off.rolled_back);
    assert_eq!(fs::read(sandbox.join("target.txt")).unwrap(), original_bytes);

    gate.hold_virtual_key(30).unwrap();
    let preempt = gate.on_evdev_event(
        MotorSurfaceMode::SharedPrimary,
        EvdevInputEvent {
            bus_type: 0x0003,
            vendor_id: 0x046D,
            product_id: 0xC52B,
            event_mono_ms: 200,
            epoll_dispatch_us: 120,
        },
        500,
    );
    assert!(preempt.preempted);
    assert_eq!(preempt.remaining_stuck_keys, 0);
}

#[test]
fn test_e2_ipc_os_bus_and_guard_channel_isolation() {
    // 1. Wire codec roundtrip for all 4 new IPC opcodes.
    for req in [
        GateRpcRequest::OsGuardGet,
        GateRpcRequest::OsGuardSet {
            mode: GuardMode::Audit,
        },
        GateRpcRequest::OsWorkspaceList,
        GateRpcRequest::OsPortScan,
    ] {
        let enc = encode_rpc_request(&req).unwrap();
        let dec = decode_rpc_request(&enc).unwrap();
        assert_eq!(dec, req);
    }
    for resp in [
        GateRpcResponse::OsGuardStatus {
            mode: GuardMode::Audit,
            profile: GuardProfile::Desktop,
            audit_count: 3,
        },
        GateRpcResponse::OsJsonPayload("{\"count\":0}".to_owned()),
    ] {
        let enc = encode_rpc_response(&resp).unwrap();
        let dec = decode_rpc_response(&enc).unwrap();
        assert_eq!(dec, resp);
    }

    // 2. Live dual-socket server test: agent.sock cannot mutate GuardMode; approve.sock can!
    let tmp = TempDirGuard::new("ipc_guard");
    let sandbox = tmp.0.join("sandbox");
    let state = tmp.0.join("state");
    let agent_sock = tmp.0.join("agent.sock");
    let approve_sock = tmp.0.join("approve.sock");
    let key = sha256(b"w8b-ipc-test-key");

    let cfg = GateServerConfig::new(&sandbox, &state, &agent_sock, &approve_sock, key);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let srv_handle = thread::spawn(move || run_gate_server_with_shutdown(&cfg, Some(stop_srv)));

    // Wait for both endpoints to become ready.
    let mut agent_cli = None;
    let mut approve_cli = None;
    for _ in 0..80 {
        if agent_cli.is_none() {
            agent_cli = GateSocketClient::connect_agent(&agent_sock, Duration::from_secs(2)).ok();
        }
        if approve_cli.is_none() {
            approve_cli =
                GateSocketClient::connect_approve(&approve_sock, Duration::from_secs(2)).ok();
        }
        if agent_cli.is_some() && approve_cli.is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    let mut agent_cli = agent_cli.expect("connect agent client");
    let mut approve_cli = approve_cli.expect("connect approve client");

    assert_eq!(
        agent_cli.os_guard_get().unwrap(),
        (GuardMode::Enforce, GuardProfile::Desktop, 0)
    );
    // agent.sock MUST NOT be allowed to weaken GuardMode!
    assert!(agent_cli.os_guard_set(GuardMode::Off).is_err());

    // approve.sock CAN switch GuardMode cleanly.
    assert_eq!(
        approve_cli.os_guard_set(GuardMode::Audit).unwrap(),
        (GuardMode::Audit, GuardProfile::Desktop, 0)
    );
    assert_eq!(
        agent_cli.os_guard_get().unwrap(),
        (GuardMode::Audit, GuardProfile::Desktop, 0)
    );
    assert!(agent_cli.os_workspace_list().unwrap().contains("\"workspaces\""));
    assert!(agent_cli.os_port_scan().unwrap().contains("\"ports\""));

    approve_cli.request_stop().unwrap();
    let summary = srv_handle.join().unwrap().expect("clean server exit");
    assert!(summary.stopped_cleanly);
    assert!(summary.rejected_smuggling_attempts >= 1);
}
