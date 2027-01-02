// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked `E2-Spine` closed-loop tests for DAEHAN v4.2 Track W8-1A:
//! 3-Tier Demand & Lease-Pinned ResourceArbiter, `64 B` `DHARB001` SHM wire & seqlock writer,
//! Tier-3 `arbiter_policy.json` override, Safe Baseline Fallback, and `GD-Size` cost-aware `borrow_vram`.

use std::fs;
use std::path::PathBuf;

use daehan_contract::{
    ArbiterShmFrame, GpuPowerState, ARBITER_SHM_FRAME_SIZE, ARBITER_SHM_MAGIC,
    ARBITER_SHM_VERSION, FLAG_HARD_FLOOR, FLAG_LEASE_PINNED, FLAG_POLICY_OVERRIDE,
    FLAG_RT_ROBOT_ACTIVE, FLAG_SEAT0_HUMAN_ACTIVE,
};
use daehan_core::{
    compute_coupled_idle_tier_plan, format_user_idle_budget_json, parse_arbiter_policy_json,
    parse_user_idle_budget_json, ArbiterActionKind, ArbiterConfig, ArbiterTelemetryInput,
    CoupledTierInput, LyapunovDeficitQueues, ResourceArbiter, UserIdleBudget,
};
use daehan_cortex_gpu::hot_kernels::{
    compute_damped_evict_count, reload_cost_score, select_coldest_chunks_cost_aware,
};
use daehand::{
    load_arbiter_policy_file, step_arbiter_tick, step_live_endocrine_tick, ArbiterLeaseGuard,
    ArbiterShmWriter, ArbiterTickContext, EndocrineLiveSample,
};

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(".tmp")
        .join(format!("w8a_e2_{}_{}", tag, std::process::id()));
    let _ = fs::create_dir_all(&dir);
    dir
}

fn base_sample() -> EndocrineLiveSample {
    EndocrineLiveSample {
        cpu_psi_pct: 1.5,
        mem_psi_pct: 1.0,
        vram_free_mib: 4_096.0,
        vram_total_mib: 12_288.0,
        gpu_loaded: true,
        mem_available_mib: 16_384.0,
        mem_total_mib: 32_768.0,
        dt_us: 10_000,
        delta_requests: 1,
        delta_hot_evals: 40,
        delta_cold_evals: 2,
        tbw_bytes_written_delta: 0,
        tbw_bytes_written_today: 100_000_000,
        tbw_daily_budget_bytes: 10_000_000_000,
    }
}

#[test]
fn test_w8a_01_lightweight_mouse_typing_and_150mib_burst_zero_eviction() {
    let mut arbiter = ResourceArbiter::new(ArbiterConfig::default());
    let mut queues = LyapunovDeficitQueues::default();
    let lease = ArbiterLeaseGuard::new();
    let sample = base_sample();

    // 1) Mouse moves + prompt typing (30 ticks = 300 ms)
    for tick in 0..30u64 {
        let out = step_live_endocrine_tick(&mut queues, &sample);
        let ctx = ArbiterTickContext {
            now_mono_ms: tick * 10,
            seat0_human_active: true,
            external_vram_delta_mib: 16.0,
            thermal_pressure: 0.10,
            current_resident_chunks: 32,
            current_evicted_chunks: 0,
            power_state: GpuPowerState::P0Active,
        };
        let (dec, frame) = step_arbiter_tick(&mut arbiter, &sample, &out, &lease, &ctx, None, None);
        assert_eq!(dec.vram_target_delta_chunks, 0);
        assert_eq!(dec.evicted_bytes_last_tick, 0);
        assert_eq!(frame.vram_target_delta_chunks, 0);
        assert_eq!(frame.evicted_bytes_last_tick, 0);
        assert_ne!(frame.flags & FLAG_SEAT0_HUMAN_ACTIVE, 0);
        assert!(frame.is_valid());
    }

    // 2) Lightweight browser-like +150 MiB burst sustained for 400 ms (40 ticks)
    for tick in 30..70u64 {
        let out = step_live_endocrine_tick(&mut queues, &sample);
        let ctx = ArbiterTickContext {
            now_mono_ms: tick * 10,
            seat0_human_active: tick % 2 == 0,
            external_vram_delta_mib: 150.0,
            thermal_pressure: 0.12,
            current_resident_chunks: 32,
            current_evicted_chunks: 0,
            power_state: GpuPowerState::P0Active,
        };
        let (dec, frame) = step_arbiter_tick(&mut arbiter, &sample, &out, &lease, &ctx, None, None);
        assert_eq!(dec.vram_target_delta_chunks, 0);
        assert_eq!(dec.evicted_bytes_last_tick, 0);
        assert_eq!(frame.evicted_bytes_last_tick, 0);
    }
}

#[test]
fn test_w8a_02_lease_pinned_and_rt_robot_protect_vram() {
    let mut arbiter = ResourceArbiter::default();
    let mut queues = LyapunovDeficitQueues::default();
    let sample = base_sample();

    // Active inference turn lease protects VRAM even under sustained > 512 MiB external delta.
    let mut lease = ArbiterLeaseGuard::for_turn(9001, 1_000, 5_000);
    assert!(lease.is_lease_pinned(1_500));
    assert!(!lease.is_expired(1_500));
    assert!(lease.is_expired(6_000));

    for tick in 0..40u64 {
        let now = 1_000 + tick * 10;
        let out = step_live_endocrine_tick(&mut queues, &sample);
        let ctx = ArbiterTickContext {
            now_mono_ms: now,
            seat0_human_active: false,
            external_vram_delta_mib: 640.0,
            thermal_pressure: 0.15,
            current_resident_chunks: 32,
            current_evicted_chunks: 0,
            power_state: GpuPowerState::P0Active,
        };
        let (dec, frame) = step_arbiter_tick(&mut arbiter, &sample, &out, &lease, &ctx, None, None);
        assert!(dec.vram_target_delta_chunks >= 0);
        assert_eq!(dec.evicted_bytes_last_tick, 0);
        assert_ne!(frame.flags & FLAG_LEASE_PINNED, 0);
        assert!(frame.lease_ttl_ms > 0);
    }
    lease.active_turn = false;
    assert!(!lease.is_lease_pinned(2_000));

    // RT robotics flag (`Saebyeok`) protects AI/RT VRAM identically.
    lease.rt_robot_active = true;
    for tick in 0..35u64 {
        let now = 2_000 + tick * 10;
        let out = step_live_endocrine_tick(&mut queues, &sample);
        let ctx = ArbiterTickContext {
            now_mono_ms: now,
            seat0_human_active: false,
            external_vram_delta_mib: 700.0,
            thermal_pressure: 0.15,
            current_resident_chunks: 32,
            current_evicted_chunks: 0,
            power_state: GpuPowerState::P0Active,
        };
        let (dec, frame) = step_arbiter_tick(&mut arbiter, &sample, &out, &lease, &ctx, None, None);
        assert!(dec.vram_target_delta_chunks >= 0);
        assert_eq!(dec.evicted_bytes_last_tick, 0);
        assert_ne!(frame.flags & FLAG_RT_ROBOT_ACTIVE, 0);
    }
}

#[test]
fn test_w8a_03_hard_floor_overrides_pin_to_prevent_oom() {
    let mut arbiter = ResourceArbiter::default();
    let mut queues = LyapunovDeficitQueues::default();
    let mut lease = ArbiterLeaseGuard::for_turn(77, 0, 10_000);
    lease.user_pinned = true;
    lease.rt_robot_active = true;

    // VRAM free = 900 / 12,288 = 7.32% (< 12% HARD_FLOOR!)
    let mut low_sample = base_sample();
    low_sample.vram_free_mib = 900.0;
    let out = step_live_endocrine_tick(&mut queues, &low_sample);

    let ctx = ArbiterTickContext {
        now_mono_ms: 50,
        seat0_human_active: false,
        external_vram_delta_mib: 512.0,
        thermal_pressure: 0.10,
        current_resident_chunks: 32,
        current_evicted_chunks: 0,
        power_state: GpuPowerState::P0Active,
    };
    let (dec, frame) = step_arbiter_tick(&mut arbiter, &low_sample, &out, &lease, &ctx, None, None);
    assert_eq!(dec.action, ArbiterActionKind::HardFloorEvict);
    assert_ne!(dec.flags & FLAG_HARD_FLOOR, 0);
    assert_ne!(dec.flags & FLAG_LEASE_PINNED, 0);
    assert!(dec.vram_target_delta_chunks < 0);
    assert!(dec.evicted_bytes_last_tick > 0);
    assert_eq!(frame.vram_target_delta_chunks, dec.vram_target_delta_chunks);
    assert!(frame.is_valid());
}

#[test]
fn test_w8a_04_seat0_human_active_sets_flag_and_zero_vram_evicted() {
    let mut arbiter = ResourceArbiter::default();
    let dec = arbiter.step(&ArbiterTelemetryInput {
        seat0_human_active: true,
        external_vram_delta_mib: 64.0,
        vram_free_mib: 4_096.0,
        vram_total_mib: 12_288.0,
        ..Default::default()
    });
    assert_ne!(dec.flags & FLAG_SEAT0_HUMAN_ACTIVE, 0);
    assert_eq!(dec.vram_target_delta_chunks, 0);
    assert_eq!(dec.evicted_bytes_last_tick, 0);
}

#[test]
fn test_w8a_05_sustained_external_contention_damped_and_zero_oscillation() {
    let mut arbiter = ResourceArbiter::default();
    let mut resident = 32usize;
    let mut evicted = 0usize;

    // 1) First 190 ms (< 200 ms hysteresis) of > 256 MiB contention -> 0 eviction.
    for _ in 0..19 {
        let dec = arbiter.step(&ArbiterTelemetryInput {
            dt_ms: 10,
            vram_free_mib: 3_072.0,
            vram_total_mib: 12_288.0,
            external_vram_delta_mib: 640.0,
            current_resident_chunks: resident,
            current_evicted_chunks: evicted,
            ..Default::default()
        });
        assert_eq!(dec.vram_target_delta_chunks, 0);
    }

    // 2) Cross 200 ms hysteresis -> critically damped bounded step (<= max_step_chunks=4).
    let mut total_yielded = 0usize;
    for _ in 0..15 {
        let dec = arbiter.step(&ArbiterTelemetryInput {
            dt_ms: 10,
            vram_free_mib: 3_072.0,
            vram_total_mib: 12_288.0,
            external_vram_delta_mib: 640.0,
            current_resident_chunks: resident,
            current_evicted_chunks: evicted,
            ..Default::default()
        });
        assert!(dec.vram_target_delta_chunks <= 0);
        let evict_n = compute_damped_evict_count(dec.vram_target_delta_chunks, resident, 4);
        assert!(evict_n <= 4);
        resident -= evict_n;
        evicted += evict_n;
        total_yielded += evict_n;
    }
    assert!(total_yielded > 0, "expected damped yield after >= 200 ms");

    // 3) Alternating bursty ticks (every 40 ms on/off) -> 0 oscillation sign reversals!
    let mut last_dir = -1i8;
    let mut reversals = 0usize;
    for tick in 0..40 {
        let burst = (tick / 4) % 2 == 0;
        let dec = arbiter.step(&ArbiterTelemetryInput {
            dt_ms: 10,
            vram_free_mib: if burst { 3_072.0 } else { 4_096.0 },
            vram_total_mib: 12_288.0,
            external_vram_delta_mib: if burst { 480.0 } else { 40.0 },
            current_resident_chunks: resident,
            current_evicted_chunks: evicted,
            ..Default::default()
        });
        let dir = dec.vram_target_delta_chunks.signum() as i8;
        if dir != 0 && dir != last_dir {
            reversals += 1;
            last_dir = dir;
        }
    }
    assert_eq!(reversals, 0, "expected 0 oscillation reversals under bursty contention");
}

#[test]
fn test_w8a_06_internal_cold_miss_burst_raises_cpu_zero_vram_eviction() {
    let mut arbiter = ResourceArbiter::default();
    let mut queues = LyapunovDeficitQueues::default();
    let lease = ArbiterLeaseGuard::new();

    let mut cold_sample = base_sample();
    cold_sample.delta_hot_evals = 5;
    cold_sample.delta_cold_evals = 45; // 90% cold misses
    let out = step_live_endocrine_tick(&mut queues, &cold_sample);

    let ctx = ArbiterTickContext {
        now_mono_ms: 100,
        seat0_human_active: false,
        external_vram_delta_mib: 32.0,
        thermal_pressure: 0.10,
        current_resident_chunks: 32,
        current_evicted_chunks: 0,
        power_state: GpuPowerState::P0Active,
    };
    let (dec, frame) = step_arbiter_tick(&mut arbiter, &cold_sample, &out, &lease, &ctx, None, None);
    assert_eq!(dec.action, ArbiterActionKind::BoostCpuForColdMiss);
    assert_eq!(dec.vram_target_delta_chunks, 0);
    assert_eq!(dec.evicted_bytes_last_tick, 0);
    assert!(dec.cpu_ai_core_pct > arbiter.config().base_cpu_ai_core_pct);
    assert_eq!(frame.cpu_ai_core_pct, dec.cpu_ai_core_pct);
    assert!(frame.causal_scores_q8[1] > frame.causal_scores_q8[0]);
}

#[test]
fn test_w8a_07_policy_json_and_file_override_roundtrip() {
    let dir = unique_tmp_dir("policy");
    let policy_path = dir.join("arbiter_policy.json");
    let json = r#"{
        "force_pin": true,
        "max_yield_chunks": 2,
        "external_vram_trigger_mib": 512.0,
        "hysteresis_ms": 300,
        "min_vram_free_ratio": 0.14,
        "cpu_ai_core_pct_cap": 72
    }"#;
    fs::write(&policy_path, json).expect("write policy file");

    let parsed_direct = parse_arbiter_policy_json(json).expect("direct parse");
    let parsed_file = load_arbiter_policy_file(&policy_path).expect("file parse");
    assert_eq!(parsed_direct, parsed_file);

    let mut arbiter = ResourceArbiter::new(ArbiterConfig::default());
    arbiter.set_policy_override(Some(parsed_file));
    let dec = arbiter.step(&ArbiterTelemetryInput {
        external_vram_delta_mib: 600.0,
        cold_miss_rate: 0.85,
        ..Default::default()
    });
    assert!(dec.policy_override_applied);
    assert_ne!(dec.flags & FLAG_POLICY_OVERRIDE, 0);
    assert_ne!(dec.flags & FLAG_LEASE_PINNED, 0);
    assert!(dec.cpu_ai_core_pct <= 72);
    assert_eq!(dec.vram_target_delta_chunks, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_w8a_08_shm_writer_64b_roundtrip_crc32c_and_field_parity() {
    let dir = unique_tmp_dir("shm");
    let shm_path = dir.join("arbiter.shm");
    let mut writer = ArbiterShmWriter::open(Some(&shm_path)).expect("open shm writer");
    let mut arbiter = ResourceArbiter::default();
    let mut queues = LyapunovDeficitQueues::default();
    let lease = ArbiterLeaseGuard::for_turn(55, 1_000, 2_500);
    let mut sample = base_sample();
    sample.delta_hot_evals = 10;
    sample.delta_cold_evals = 30;
    let out = step_live_endocrine_tick(&mut queues, &sample);

    let ctx = ArbiterTickContext {
        now_mono_ms: 1_000,
        seat0_human_active: true,
        external_vram_delta_mib: 20.0,
        thermal_pressure: 0.10,
        current_resident_chunks: 32,
        current_evicted_chunks: 0,
        power_state: GpuPowerState::P0Active,
    };
    let (_dec, committed) =
        step_arbiter_tick(&mut arbiter, &sample, &out, &lease, &ctx, None, Some(&mut writer));

    let raw = fs::read(&shm_path).expect("read raw shm bytes");
    assert_eq!(raw.len(), ARBITER_SHM_FRAME_SIZE);
    let fixed: [u8; ARBITER_SHM_FRAME_SIZE] = raw.try_into().expect("exact 64 bytes");
    let decoded = ArbiterShmFrame::from_le_bytes(&fixed).expect("valid CRC32C decode");

    assert_eq!(decoded, committed);
    assert_eq!(decoded.magic, ARBITER_SHM_MAGIC);
    assert_eq!(decoded.version, ARBITER_SHM_VERSION);
    assert_eq!(decoded.seq_write, 2);
    assert_eq!(decoded.seq_write % 2, 0);
    assert_ne!(decoded.flags & FLAG_LEASE_PINNED, 0);
    assert_ne!(decoded.flags & FLAG_SEAT0_HUMAN_ACTIVE, 0);
    assert_eq!(decoded.lease_ttl_ms, 2_500);
    assert!(decoded.is_valid());

    // Second write advances seq_write monotonically by +2 (even).
    let committed2 = writer.write_frame(&committed).expect("second write");
    assert_eq!(committed2.seq_write, 4);
    let raw2: [u8; ARBITER_SHM_FRAME_SIZE] = fs::read(&shm_path)
        .expect("read 2nd")
        .try_into()
        .expect("exact 64 bytes");
    assert_eq!(
        ArbiterShmFrame::from_le_bytes(&raw2).expect("decode 2nd"),
        committed2
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_w8a_09_nan_and_inf_telemetry_triggers_safe_baseline_fallback() {
    let mut arbiter = ResourceArbiter::default();
    let bad_inputs = [
        ArbiterTelemetryInput {
            external_vram_delta_mib: f64::NAN,
            ..Default::default()
        },
        ArbiterTelemetryInput {
            vram_free_mib: f64::INFINITY,
            ..Default::default()
        },
        ArbiterTelemetryInput {
            cold_miss_rate: f64::NEG_INFINITY,
            ..Default::default()
        },
        ArbiterTelemetryInput {
            thermal_pressure: f64::NAN,
            ..Default::default()
        },
        ArbiterTelemetryInput {
            tbw_pressure: f64::INFINITY,
            ..Default::default()
        },
    ];
    for inp in &bad_inputs {
        let dec = arbiter.step(inp);
        assert!(dec.fallback_used);
        assert_eq!(dec.action, ArbiterActionKind::SafeBaselineFallback);
        assert_eq!(dec.vram_target_delta_chunks, 0);
        assert_eq!(dec.evicted_bytes_last_tick, 0);
    }

    // Even when another field is NaN, a strict HARD_FLOOR breach (< 12% finite free/total) still protects against OOM.
    let floor_with_nan = arbiter.step(&ArbiterTelemetryInput {
        vram_free_mib: 800.0,
        vram_total_mib: 12_288.0,
        thermal_pressure: f64::NAN,
        current_resident_chunks: 24,
        ..Default::default()
    });
    assert!(floor_with_nan.fallback_used);
    assert_eq!(floor_with_nan.action, ArbiterActionKind::HardFloorEvict);
    assert_ne!(floor_with_nan.flags & FLAG_HARD_FLOOR, 0);
    assert!(floor_with_nan.vram_target_delta_chunks < 0);
}

#[test]
fn test_w8a_10_borrow_vram_cost_aware_prefers_evicting_cheap_large_over_expensive_small() {
    let mib = 1024u64 * 1024;
    // Chunk 0: Small hot NVMe/recompute-expensive chunk (16 MiB, freq=25, hits=20, reload=35,000 us)
    let score_small_hot = reload_cost_score(25, 20, 35_000, 16 * mib);
    // Chunk 1: Large cold pinned-RAM cheap chunk (96 MiB, freq=4, hits=2, reload=1,500 us)
    let score_large_cold = reload_cost_score(4, 2, 1_500, 96 * mib);
    // Chunk 2: Medium warm chunk (64 MiB, freq=10, hits=5, reload=8,000 us)
    let score_med_warm = reload_cost_score(10, 5, 8_000, 64 * mib);

    assert!(score_small_hot > score_med_warm);
    assert!(score_med_warm > score_large_cold);
    assert!(score_large_cold > 0);

    // Overflow safety check on extreme values
    assert_eq!(reload_cost_score(u16::MAX, u32::MAX, u64::MAX, 1), u64::MAX);

    let chunks = [
        (score_small_hot, 16 * mib, 0usize),
        (score_large_cold, 96 * mib, 1usize),
        (score_med_warm, 64 * mib, 2usize),
    ];
    let mask_1 = select_coldest_chunks_cost_aware(&chunks, 1);
    assert_eq!(mask_1, vec![false, true, false]);

    let mask_2 = select_coldest_chunks_cost_aware(&chunks, 2);
    assert_eq!(mask_2, vec![false, true, true]);

    assert_eq!(compute_damped_evict_count(0, 16, 4), 0);
    assert_eq!(compute_damped_evict_count(3, 16, 4), 0);
    assert_eq!(compute_damped_evict_count(-6, 16, 4), 4);
    assert_eq!(compute_damped_evict_count(-6, 2, 4), 2);
}

#[test]
fn test_w8a_11_idle_12_34_pct_headroom_and_150mib_chrome_zero_eviction() {
    let mut arb = ResourceArbiter::new(ArbiterConfig::default());
    // Exact daehan-4070s steady-state: 1,515 MiB free / 12,282 MiB total (12.34% free >= 12% floor).
    for _ in 0..40 {
        let dec = arb.step(&ArbiterTelemetryInput {
            dt_ms: 10,
            vram_free_mib: 1_515.0,
            vram_total_mib: 12_282.0,
            external_vram_delta_mib: 0.0,
            current_resident_chunks: 168,
            ..Default::default()
        });
        assert_eq!(dec.vram_target_delta_chunks, 0);
        assert_eq!(dec.evicted_bytes_last_tick, 0);
    }
    // Opening Chrome (+150 MiB <= 256 MiB trigger) while staying >= 12% free must still evict 0 B.
    for _ in 0..40 {
        let dec = arb.step(&ArbiterTelemetryInput {
            dt_ms: 10,
            vram_free_mib: 1_490.0,
            vram_total_mib: 12_282.0,
            external_vram_delta_mib: 150.0,
            current_resident_chunks: 168,
            ..Default::default()
        });
        assert_eq!(dec.vram_target_delta_chunks, 0);
        assert_eq!(dec.evicted_bytes_last_tick, 0);
    }
}

#[test]
fn test_w8a_12_coupled_user_idle_dial_monotonic_vram_ram_ssd_and_wake_restore() {
    let base_input = |is_idle_expired: bool| CoupledTierInput {
        vram_total_mib: 12_282.0,
        current_vram_free_mib: 1_515.0,
        current_vq_chunks: 100,
        max_vq_chunks: 100,
        max_ple_mib: 2_048.0,
        is_idle_expired,
    };

    let b12 = UserIdleBudget::clamped(12.0, 180);
    let b35 = UserIdleBudget::clamped(35.0, 120);
    let b65 = UserIdleBudget::clamped(65.0, 60);

    // JSON round-trip verification for idle_budget.json wire format.
    for &b in &[b12, b35, b65] {
        let raw = format_user_idle_budget_json(b);
        let parsed = parse_user_idle_budget_json(&raw).expect("idle_budget json round-trip");
        assert!((parsed.reserve_pct - b.reserve_pct).abs() < 1e-6);
        assert_eq!(parsed.idle_timeout_secs, b.idle_timeout_secs);
    }

    let p12 = compute_coupled_idle_tier_plan(b12, base_input(false));
    let p35 = compute_coupled_idle_tier_plan(b35, base_input(false));
    let p65 = compute_coupled_idle_tier_plan(b65, base_input(false));
    let p_exp = compute_coupled_idle_tier_plan(b12, base_input(true));
    let p_wake = compute_coupled_idle_tier_plan(b12, base_input(false));

    // Monotonic descent across 12% -> 35% -> 65% -> idle_expired.
    assert!(p12.target_vq_chunks > p35.target_vq_chunks);
    assert!(p35.target_vq_chunks > p65.target_vq_chunks);
    assert_eq!(p_exp.target_vq_chunks, 0);

    assert!(!p12.target_ram_slab_reclaim);
    assert!(!p35.target_ram_slab_reclaim);
    assert!(p65.target_ram_slab_reclaim);
    assert!(p_exp.target_ram_slab_reclaim);

    assert_eq!(p12.target_ple_budget_mib, 2_048.0);
    assert_eq!(p35.target_ple_budget_mib, 2_048.0);
    assert!(p65.target_ple_budget_mib < p35.target_ple_budget_mib);
    assert_eq!(p_exp.target_ple_budget_mib, 0.0);

    assert!(!p12.ssd_tier3_prefetch_active);
    assert!(!p35.ssd_tier3_prefetch_active);
    assert!(p65.ssd_tier3_prefetch_active);
    assert_eq!(p65.ssd_lookahead_layers, 4);
    assert!(p_exp.ssd_tier3_prefetch_active);
    assert_eq!(p_exp.ssd_lookahead_layers, 3);

    assert!(p12.cpu_ai_core_pct > p35.cpu_ai_core_pct);
    assert!(p35.cpu_ai_core_pct > p65.cpu_ai_core_pct);
    assert!(p65.cpu_ai_core_pct > p_exp.cpu_ai_core_pct);
    assert_eq!(p_exp.cpu_ai_core_pct, 15);

    assert!(p12.estimated_speed_ratio > p35.estimated_speed_ratio);
    assert!(p35.estimated_speed_ratio > p65.estimated_speed_ratio);
    assert!(p65.estimated_speed_ratio > p_exp.estimated_speed_ratio);
    assert_eq!(p_exp.estimated_speed_ratio, 0.0);

    // Wake back to 12% restores exact pre-expiry full-speed allocation.
    assert_eq!(p_wake, p12);
}
