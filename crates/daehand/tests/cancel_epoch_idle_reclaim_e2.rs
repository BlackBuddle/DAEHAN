// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#![forbid(unsafe_code)]
//! Unmocked `E2-Spine` tests for `< 50 ms` `SLOT_OFF_CANCEL_EPOCH` disconnect cancellation,
//! KV prefix cache integrity after mid-turn cancel, `180 s` pressure-gated warm-cache retention,
//! and progress-gated `ProgressWatchdog`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{IpcControlOp, IpcControlPacket, IpcLargePromptPayload};
use daehan_core::{BackgroundReclaimPolicy, ReclaimSignals};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::{
    evaluate_resident_idle_reclaim, next_logical_ipc_client_id, run_resident_daemon,
    send_control_over_shared_ipc, send_large_prompt_stream_over_shared_ipc_cancellable,
    HeterogeneousInferenceEngine, IpcError, IpcRing, ProgressWatchdog, PromptTurnOptions,
    ResidentDaemonConfig, SharedIpcRing, StreamClientAction, TurnExecutionHooks,
    SLOT_OFF_CANCEL_EPOCH,
};

static E2_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = E2_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("b2_cancel_reclaim_{tag}_{}_{}", std::process::id(), seq));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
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

fn wait_for_daemon_ready(ring_path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if ring_path.is_file() {
            if let Ok((resp, _)) = send_control_over_shared_ipc(
                ring_path,
                &IpcControlPacket {
                    op: IpcControlOp::Ping,
                    request_id: 1,
                    max_new_tokens: 0,
                    temperature_milli: 0,
                    tainted: false,
                    use_sensory_ring: false,
                    prompt_utf8: String::new(),
                    image_path_utf8: String::new(),
                },
                Duration::from_millis(500),
            ) {
                if resp.text_utf8.contains("\"status\":\"ok\"") {
                    return;
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for resident daehand at {}",
            ring_path.display()
        );
        thread::sleep(Duration::from_millis(10));
    }
}

fn stop_daemon_cleanly(ring_path: &Path) {
    let _ = send_control_over_shared_ipc(
        ring_path,
        &IpcControlPacket {
            op: IpcControlOp::DaemonStop,
            request_id: 999_999,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(5),
    );
}

#[test]
fn slot_cancel_epoch_atomic_helpers_and_logical_client_ids() {
    assert_eq!(SLOT_OFF_CANCEL_EPOCH, 32);

    // Logical client IDs are non-zero and distinct across consecutive calls.
    let id1 = next_logical_ipc_client_id();
    let id2 = next_logical_ipc_client_id();
    assert_ne!(id1, 0);
    assert_ne!(id2, 0);
    assert_ne!(id1, id2);

    // In-memory IpcRing cancel_epoch read/write/clear/check.
    let mut mem_ring = IpcRing::new(4);
    let ticket = mem_ring.claim_slot(1, 1001, 55, 1_000).expect("claim");
    assert_eq!(mem_ring.read_slot_cancel_epoch(ticket.slot_idx), Ok(0));
    assert_eq!(mem_ring.is_slot_cancelled(ticket.slot_idx, ticket.epoch), Ok(false));
    mem_ring
        .write_slot_cancel_epoch(ticket.slot_idx, ticket.epoch)
        .expect("write cancel_epoch");
    assert_eq!(
        mem_ring.read_slot_cancel_epoch(ticket.slot_idx),
        Ok(ticket.epoch)
    );
    assert_eq!(mem_ring.is_slot_cancelled(ticket.slot_idx, ticket.epoch), Ok(true));
    assert_eq!(mem_ring.is_slot_cancelled(ticket.slot_idx, ticket.epoch + 1), Ok(false));
    mem_ring
        .clear_slot_cancel_epoch(ticket.slot_idx)
        .expect("clear cancel_epoch");
    assert_eq!(mem_ring.read_slot_cancel_epoch(ticket.slot_idx), Ok(0));
    assert_eq!(mem_ring.read_slot_cancel_epoch(99), Err(IpcError::InvalidSlot(99)));

    // Cross-handle SharedIpcRing SLOT_OFF_CANCEL_EPOCH visibility + recycle clear.
    let tmp = TempDirGuard::new("slot_cancel_helpers");
    let ring_path = tmp.path().join("cancel_helpers.ring");
    let mut daemon = SharedIpcRing::create_daemon(&ring_path, 4).expect("create daemon ring");
    let client = SharedIpcRing::open_client(&ring_path, 4).expect("open client ring");

    assert_eq!(daemon.read_slot_cancel_epoch(0), Ok(0));
    client
        .write_slot_cancel_epoch(0, 42)
        .expect("client write cancel_epoch");
    assert_eq!(daemon.read_slot_cancel_epoch(0), Ok(42));
    assert_eq!(daemon.is_slot_cancelled(0, 42), Ok(true));
    assert_eq!(daemon.is_slot_cancelled(0, 43), Ok(false));
    daemon.daemon_recycle_req_slot(0, 42).expect("recycle slot 0");
    assert_eq!(client.read_slot_cancel_epoch(0), Ok(0));
    assert_eq!(client.clear_slot_cancel_epoch(0), Ok(()));
    assert_eq!(client.write_slot_cancel_epoch(4, 1), Err(IpcError::InvalidSlot(4)));
}

#[test]
fn sub_50ms_slot_cancel_epoch_aborts_active_stream_and_recycles_slot() {
    let tmp = TempDirGuard::new("cancel_50ms");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let ring_path = tmp.path().join("ipc.ring");
    let dcfg = ResidentDaemonConfig {
        model_dir,
        ipc_ring_path: ring_path.clone(),
        prefer_sim: true,
        max_seq_len: 256,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let daemon_handle = thread::spawn(move || run_resident_daemon(&dcfg));
    wait_for_daemon_ready(&ring_path);

    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_trigger = Arc::clone(&cancel_flag);
    let first_chunk_seen = Arc::new(AtomicBool::new(false));
    let first_chunk_notify = Arc::clone(&first_chunk_seen);

    let canceller = thread::spawn(move || -> Instant {
        while !first_chunk_notify.load(Ordering::Acquire) {
            thread::sleep(Duration::from_micros(100));
        }
        let t_cancel = Instant::now();
        cancel_trigger.store(true, Ordering::Release);
        t_cancel
    });

    let stream_req = IpcLargePromptPayload {
        request_id: 7001,
        max_new_tokens: 96,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: true,
        enable_thinking: false,
        seed: None,
        model_id: "default".to_owned(),
        system_utf8: String::new(),
        prompt_utf8: "DAEHAN stream cancel latency probe".to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        tool_choice_utf8: String::new(),
        sensory_slots: Vec::new(),
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar_utf8: String::new(),
    };

    let mut received_chunks = 0usize;
    send_large_prompt_stream_over_shared_ipc_cancellable(
        &ring_path,
        &stream_req,
        Duration::from_secs(15),
        Some(cancel_flag.as_ref()),
        |delta| {
            if !delta.is_final {
                received_chunks += 1;
                if received_chunks == 1 {
                    first_chunk_seen.store(true, Ordering::Release);
                    thread::sleep(Duration::from_millis(2));
                }
            }
            true
        },
    )
    .expect("cancellable stream must return cleanly on cancel_flag");

    let t_client_returned = Instant::now();
    let t_cancel = canceller.join().expect("join canceller");
    let client_abort_ms = t_client_returned.saturating_duration_since(t_cancel).as_secs_f64() * 1000.0;

    let (ping_resp, _) = send_control_over_shared_ipc(
        &ring_path,
        &IpcControlPacket {
            op: IpcControlOp::Ping,
            request_id: 7002,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(2),
    )
    .expect("daemon ping immediately after stream cancel");
    let daemon_recover_ms = t_cancel.elapsed().as_secs_f64() * 1000.0;
    assert!(ping_resp.text_utf8.contains("\"status\":\"ok\""));
    assert!(
        received_chunks < 32,
        "expected stream to abort well before 96 tokens, got {received_chunks}"
    );
    assert!(
        client_abort_ms < 50.0,
        "client cancel propagation exceeded 50 ms budget: {client_abort_ms:.3} ms"
    );
    assert!(
        daemon_recover_ms < 50.0,
        "daemon slot recovery + Ping RTT exceeded 50 ms budget: {daemon_recover_ms:.3} ms"
    );

    stop_daemon_cleanly(&ring_path);
    let _ = daemon_handle.join().expect("daemon join").expect("daemon exit");
}

#[test]
fn stream_publish_chunk_unblocks_under_50ms_on_cancel_epoch_without_5s_stall() {
    let tmp = TempDirGuard::new("publish_chunk_cancel");
    let ring_path = tmp.path().join("raw_stream.ring");
    let mut daemon_ring = SharedIpcRing::create_daemon(&ring_path, 8).expect("create ring");
    let client_ring = SharedIpcRing::open_client(&ring_path, 8).expect("open client ring");

    let ring_path_bg = ring_path.clone();
    let cancel_now = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&cancel_now);
    let client_thread = thread::spawn(move || {
        let client = SharedIpcRing::open_client(&ring_path_bg, 8).expect("open bg client");
        let _ = client.client_stream_round_trip_cancellable(
            b"REQ_STREAM",
            next_logical_ipc_client_id(),
            Duration::from_secs(5),
            Some(cancel_bg.as_ref()),
            |_pkt| {
                thread::sleep(Duration::from_millis(3));
                Ok(StreamClientAction::Cancel)
            },
        );
    });

    let deadline = Instant::now() + Duration::from_secs(2);
    let msg = loop {
        if let Some(m) = daemon_ring.daemon_try_consume_next().expect("consume") {
            break m;
        }
        assert!(Instant::now() < deadline, "wait submitted slot");
        thread::sleep(Duration::from_micros(200));
    };

    let mut stream_ep = msg.epoch;
    cancel_now.store(true, Ordering::Release);
    let _cancelled_count = client_ring.cancel_active_request_slots();
    let t0 = Instant::now();
    let cont = daemon_ring
        .daemon_publish_stream_chunk(msg.slot_idx, &mut stream_ep, b"CHUNK_0", Duration::from_secs(5))
        .expect("publish stream chunk");
    let unblock_ms = t0.elapsed().as_secs_f64() * 1000.0;
    daemon_ring
        .daemon_recycle_req_slot(msg.slot_idx, msg.epoch)
        .expect("recycle req slot");
    let _ = client_thread.join();

    assert!(!cont, "cancelled stream chunk must return Ok(false)");
    assert!(
        unblock_ms < 50.0,
        "daemon_publish_stream_chunk blocked for {unblock_ms:.3} ms (must be < 50 ms)"
    );
}

#[test]
fn mid_prefill_cancel_preserves_kv_prefix_cache_bit_exact_integrity() {
    let tmp = TempDirGuard::new("prefix_cancel_integrity");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let mut engine =
        HeterogeneousInferenceEngine::load(&model_dir, true, 256).expect("load 4L engine");
    let sys = Some("You are DAEHAN system assistant. Keep answers deterministic and concise.");
    let prompt_a = "Explain memory hierarchy latency in one sentence.";
    let prompt_b = "Long divergent prompt that will be cancelled mid-prefill before finishing.";

    // Turn 1: Warm KV/DeltaNet prefix cache with (sys, prompt_a) and capture baseline greedy tokens.
    let baseline = engine
        .run_prompt_turn_multimodal_with_hooks(
            sys,
            prompt_a,
            &[],
            8,
            0.0,
            false,
            &PromptTurnOptions::default(),
            TurnExecutionHooks::none(),
            None,
        )
        .expect("baseline turn");
    assert!(!baseline.cancelled);
    assert!(!baseline.generated_ids.is_empty());

    // Turn 2: Cancel mid-prefill after 2 hook polls; must abort cleanly with 0 generated tokens
    // and MUST NOT corrupt the cached KV prefix snapshot!
    let polls = AtomicUsize::new(0);
    let progress_bumps = AtomicUsize::new(0);
    let is_cancelled = || polls.fetch_add(1, Ordering::AcqRel) >= 2;
    let on_progress = || {
        progress_bumps.fetch_add(1, Ordering::AcqRel);
    };
    let cancelled_rep = engine
        .run_prompt_turn_multimodal_with_hooks(
            sys,
            prompt_b,
            &[],
            16,
            0.0,
            false,
            &PromptTurnOptions::default(),
            TurnExecutionHooks {
                is_cancelled: Some(&is_cancelled),
                on_progress: Some(&on_progress),
            },
            None,
        )
        .expect("cancelled mid-prefill turn");
    assert!(cancelled_rep.cancelled, "mid-prefill turn must report cancelled=true");
    assert_eq!(cancelled_rep.generated_tokens, 0);
    assert!(progress_bumps.load(Ordering::Acquire) >= 2);

    // Turn 3: Re-run (sys, prompt_a) against the warm prefix cache -> MUST match baseline bit-for-bit!
    let after_cancel = engine
        .run_prompt_turn_multimodal_with_hooks(
            sys,
            prompt_a,
            &[],
            8,
            0.0,
            false,
            &PromptTurnOptions::default(),
            TurnExecutionHooks::none(),
            None,
        )
        .expect("post-cancel turn");
    assert!(!after_cancel.cancelled);
    assert!(
        after_cancel.prefix_cache_hit_tokens > 0,
        "prefix cache must remain warm and hit after mid-prefill cancel"
    );
    assert_eq!(
        after_cancel.generated_ids, baseline.generated_ids,
        "KV prefix cache must remain 100% bit-exact uncorrupted after mid-turn cancel"
    );
}

#[test]
fn resident_180s_idle_reclaim_honors_clause8_pressure_gating_and_preserves_warm_cache() {
    let policy = BackgroundReclaimPolicy {
        idle_reclaim_after_secs: 180.0,
        ..BackgroundReclaimPolicy::default()
    };
    let healthy_idle = ReclaimSignals {
        psi_mem_some_avg10: 0.0,
        mem_available_mib: 18_432.0,
        mem_total_mib: 31_744.0,
        vram_free_mib: 2_400.0,
        vram_total_mib: 12_282.0,
        idle_secs: 600.0, // 10 minutes idle (> 180 s)
        headroom_pct: 12.0,
    };

    // 1. Healthy host past 180s preserves 100% of warm GPU VQ chunks & PLE slots.
    let dec_keep = evaluate_resident_idle_reclaim(&policy, &healthy_idle, 24, 0);
    assert_eq!(dec_keep.reason, "healthy_steady_state");
    assert!(!dec_keep.release_vram_chunks);
    assert!(!dec_keep.madvise_slab_dontneed);
    assert_eq!(dec_keep.ple_target_mib, None);

    // 2. Low host MemAvailable past 180s reclaims ONLY cold slab pages; GPU VQ & PLE stay warm.
    let low_ram_idle = ReclaimSignals {
        mem_available_mib: 2_048.0,
        ..healthy_idle
    };
    let dec_low_ram = evaluate_resident_idle_reclaim(&policy, &low_ram_idle, 24, 0);
    assert_eq!(dec_low_ram.reason, "idle_slab_reclaim");
    assert!(!dec_low_ram.release_vram_chunks);
    assert!(dec_low_ram.madvise_slab_dontneed);
    assert_eq!(dec_low_ram.ple_target_mib, None);

    // 3. Clause 8 VRAM floor breach (`< max(12%, 768 MiB)`) evicts GPU VQ chunks immediately.
    let vram_tight = ReclaimSignals {
        vram_free_mib: 512.0,
        ..healthy_idle
    };
    let dec_vram = evaluate_resident_idle_reclaim(&policy, &vram_tight, 24, 0);
    assert_eq!(dec_vram.reason, "vram_headroom_floor_breach");
    assert!(dec_vram.release_vram_chunks);

    // 4. Critical PSI (>= 25%) clamps fail-closed.
    let psi_crit = ReclaimSignals {
        psi_mem_some_avg10: 30.0,
        ..healthy_idle
    };
    let dec_crit = evaluate_resident_idle_reclaim(&policy, &psi_crit, 24, 0);
    assert_eq!(dec_crit.reason, "psi_critical_clamp");
    assert!(dec_crit.release_vram_chunks);
    assert!(dec_crit.madvise_slab_dontneed);
    assert_eq!(dec_crit.ple_target_mib, Some(0.0));

    // 5. Unmocked engine check: `reclaim_cold_slab_pages()` preserves warm GPU VQ chunks.
    let tmp = TempDirGuard::new("engine_idle_reclaim");
    let fix_dir = tmp.path().join("fix_4l");
    let model_dir = tmp.path().join("model_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L");
    convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");

    let mut engine =
        HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load 4L engine");
    let _ = engine
        .run_prompt_turn(None, "warm cache", 4, 0.0, false)
        .expect("warmup turn");
    let _eval_dec = engine.evaluate_resident_background_reclaim(&policy, 600.0, 0);
    let slab_rep = engine
        .reclaim_cold_slab_pages()
        .expect("reclaim_cold_slab_pages");
    assert_eq!(
        slab_rep.vq_chunks_after, slab_rep.vq_chunks_before,
        "reclaim_cold_slab_pages must preserve 100% of warm GPU VQ chunks"
    );
}

#[test]
fn progress_watchdog_protects_advancing_long_ops_and_stops_on_true_deadlock() {
    let ping_count = Arc::new(AtomicU64::new(0));
    let ping_c = Arc::clone(&ping_count);
    let wd = ProgressWatchdog::spawn_with_notifier(
        Duration::from_millis(25),
        Duration::from_millis(60),
        Duration::from_millis(110),
        move || {
            ping_c.fetch_add(1, Ordering::AcqRel);
        },
    );

    let guard = wd.state().enter_long_op();
    for _ in 0..8 {
        thread::sleep(Duration::from_millis(25));
        guard.record_progress();
    }
    assert!(!wd.state().is_stall_latched());
    let active_pings = ping_count.load(Ordering::Acquire);
    assert!(active_pings >= 4, "expected ongoing pings, got {active_pings}");
    assert!(wd.state().progress_epoch() >= 9);
    assert!(wd.state().pings_emitted() >= 4);

    // Deadlock inside long op (> 110 ms without progress): must latch stall and stop pinging.
    thread::sleep(Duration::from_millis(180));
    assert!(wd.state().is_stall_latched());
    let frozen_pings = ping_count.load(Ordering::Acquire);
    thread::sleep(Duration::from_millis(80));
    assert_eq!(ping_count.load(Ordering::Acquire), frozen_pings);

    // Resuming progress clears stall latch immediately.
    guard.record_progress();
    thread::sleep(Duration::from_millis(50));
    assert!(!wd.state().is_stall_latched());
    assert!(ping_count.load(Ordering::Acquire) > frozen_pings);
    drop(guard);
}
