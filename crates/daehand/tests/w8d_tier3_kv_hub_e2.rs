// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Track W8-2B (`w8d-tier3-kv-hub`) Unmocked Closed-Loop `E2` Integration Verification:
//! 1. `Tier3NvmePrefetcher`: real `2 MiB`-aligned 5-layer slab file, `l -> l + 3` async lookahead,
//!    `cache_hits > 0`, `bytes_prefetched > 0`, `0-ULP` `Q24.40` parity vs direct sync read,
//!    `CRC32C` tamper rejection, and Safe Baseline Fallback on unprefetched/missing extents.
//! 2. `SharedKvHub`: 3 clients (`solace`, `ide`, `saebyeok`) sharing identical + divergent prefix
//!    blocks (`duplicate_blocks == 0`, `shared_hits > 0`), 3-way speculative fork + `Deferred
//!    Collapse` (`pruned_branches == 2`, `copy_bytes == 0`, `0` leaked ref-counts).
//! 3. `HierarchicalHippocampusIndex`: `256` episodes across 16 sessions, `O(log N)` query
//!    (`nodes_visited < total_episodes`) matching linear top-K ground truth + causal light-cone
//!    cutoff rejecting stale frames beyond `max_bus_latency_ms`.
//! 4. `NvmeRadixSpilloverStore` integration round-trip + `HeterogeneousInferenceEngine` `None`
//!    fast-path zero-regression parity and live `l -> l + 3` prefetcher hook verification.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use daehan_contract::{crc32c, KvQuantMode, ProviderOrigin, TaintLevel};
use daehan_core::{
    BlockKey, HierarchicalHippocampusIndex, HippocampusEpisode, SharedKvHub,
};
use daehan_cortex_gpu::PrefixStateSnapshot;
use daehan_slab::{
    accumulate_q24_40_le_f32_bytes, accumulate_q24_40_slice, convert_safetensors_to_daehan,
    emit_deterministic_4l_fixture, Tier3NvmePrefetcher, Tier3PrefetchConfig, Tier3PrefetchError,
    Tier3SlabExtent, TIER3_EXTENT_ALIGN_BYTES, TIER3_TEST_EXTENT_ALIGN_BYTES,
};
use daehand::{
    DailyTbwBudgetGuard, HeterogeneousInferenceEngine, NvmeRadixSpilloverStore, PromptTurnOptions,
    SpillWriteParams,
};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("w8d_e2_{tag}_{}", std::process::id()));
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

fn build_4l_model_dir(root: &Path) -> PathBuf {
    let fix_dir = root.join("fixture_4l");
    let model_dir = root.join("model_4l");
    fs::create_dir_all(&model_dir).expect("mkdir model");
    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");
    model_dir
}

#[test]
fn e2_tier3_nvme_prefetcher_2mib_aligned_q24_40_parity_and_tamper_fallback() {
    let tmp = TempDirGuard::new("tier3_2mib");
    let slab_path = tmp.path().join("tier3_5layer_2mib.slab");

    let align = TIER3_EXTENT_ALIGN_BYTES as usize;
    let payload_len = 16 * 1024usize;
    let num_layers = 5u16;
    let mut extents = Vec::with_capacity(num_layers as usize);
    {
        let mut f = File::create(&slab_path).expect("create 2MiB slab");
        let mut page = vec![0u8; align];
        for layer in 0..num_layers {
            page.fill(0);
            for i in 0..(payload_len / 4) {
                let v = ((layer as f32) + 0.5) * (((i % 31) as f32) - 15.0) * 0.03125;
                page[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            let digest = crc32c(&page[..payload_len]);
            extents.push(Tier3SlabExtent {
                layer_idx: layer,
                expert_id: 11,
                offset_bytes: (layer as u64) * TIER3_EXTENT_ALIGN_BYTES,
                byte_len: payload_len,
                expected_crc32c: Some(digest),
            });
            f.write_all(&page).expect("write aligned layer");
        }
        f.sync_data().expect("sync slab");
    }

    let cfg = Tier3PrefetchConfig {
        lookahead_layers: 3,
        max_cached_extents: 16,
        read_only: true,
    };
    let mut pf = Tier3NvmePrefetcher::open(&slab_path, cfg).expect("open 2MiB Tier-3");
    assert_eq!(pf.extent_align_bytes(), TIER3_EXTENT_ALIGN_BYTES);
    pf.register_extents(&extents).expect("register extents");

    // Layer 0 triggers l -> l+3 asynchronous lookahead prefetch (layers 1, 2, 3).
    assert_eq!(pf.prefetch_ahead(0, &[11]), 3);
    assert!(pf.wait_idle(Duration::from_secs(3)));

    for layer in 1..=3u16 {
        let prefetched = pf.fetch_extent(layer, 11).expect("prefetched cache hit");
        let direct = pf
            .read_direct_uncached(extents[layer as usize])
            .expect("direct sync read");
        assert_eq!(&*prefetched, &direct, "raw byte mismatch at layer {layer}");

        let q_pref = accumulate_q24_40_le_f32_bytes(&prefetched, 0.375);
        let q_direct = accumulate_q24_40_le_f32_bytes(&direct, 0.375);
        assert_eq!(q_pref, q_direct, "0-ULP Q24.40 parity violated at layer {layer}");

        let f32_slice: Vec<f32> = direct
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(q_pref, accumulate_q24_40_slice(&f32_slice, 0.375));
    }

    // Layer 4 was never prefetched -> Safe Baseline Fallback synchronous read succeeds.
    let fallback_bytes = pf.fetch_extent(4, 11).expect("graceful sync fallback");
    let direct_l4 = pf.read_direct_uncached(extents[4]).expect("direct l4");
    assert_eq!(&*fallback_bytes, &direct_l4);

    // Unregistered expert returns UnknownExtent fail-closed.
    assert!(matches!(
        pf.fetch_extent(4, 999),
        Err(Tier3PrefetchError::UnknownExtent {
            layer_idx: 4,
            expert_id: 999
        })
    ));

    // Tampered CRC32C rejected fail-closed both via fetch_extent_or_fallback and direct read.
    let mut tampered = extents[2];
    tampered.expected_crc32c = tampered.expected_crc32c.map(|c| c ^ 0x00FF_00FF);
    assert!(matches!(
        pf.fetch_extent_or_fallback(tampered),
        Err(Tier3PrefetchError::CrcMismatch { .. })
    ));

    let tel = pf.telemetry();
    assert_eq!(tel.requests_submitted, 3);
    assert_eq!(tel.cache_hits, 3);
    assert_eq!(tel.cache_misses, 1);
    assert_eq!(tel.sync_fallbacks, 1);
    assert_eq!(tel.crc_failures, 1);
    assert_eq!(tel.bytes_prefetched, (payload_len * 3) as u64);
}

#[test]
fn e2_shared_kv_hub_multi_client_dedup_and_deferred_collapse() {
    let mut hub = SharedKvHub::new();
    hub.register_client("solace").expect("register solace");
    hub.register_client("ide").expect("register ide");
    hub.register_client("saebyeok").expect("register saebyeok");

    let shared_sys: Vec<u32> = (100..356).collect();
    let shared_ctx: Vec<u32> = (500..756).collect();
    let div_solace: Vec<u32> = (1000..1256).collect();
    let div_ide: Vec<u32> = (2000..2256).collect();
    let div_saebyeok: Vec<u32> = (3000..3256).collect();

    let ks_sol = hub
        .attach_prefix("solace", &[&shared_sys, &shared_ctx, &div_solace])
        .expect("attach solace");
    let ks_ide = hub
        .attach_prefix("ide", &[&shared_sys, &shared_ctx, &div_ide])
        .expect("attach ide");
    let ks_sae = hub
        .attach_prefix("saebyeok", &[&shared_sys, &shared_ctx, &div_saebyeok])
        .expect("attach saebyeok");

    assert_eq!(ks_sol[0], ks_ide[0]);
    assert_eq!(ks_sol[0], ks_sae[0]);
    assert_eq!(ks_sol[1], ks_ide[1]);
    assert_eq!(ks_sol[1], ks_sae[1]);
    assert_ne!(ks_sol[2], ks_ide[2]);
    assert_ne!(ks_ide[2], ks_sae[2]);

    let pre_tel = hub.telemetry();
    assert_eq!(pre_tel.registered_clients, 3);
    assert_eq!(pre_tel.duplicate_blocks, 0);
    assert_eq!(pre_tel.unique_blocks, 5);
    assert_eq!(pre_tel.shared_blocks, 2);
    assert!(pre_tel.shared_hits >= 4);
    assert_eq!(hub.block_ref_count(ks_sol[0]), 3);
    assert_eq!(hub.block_ref_count(ks_sol[1]), 3);

    // Fork 3 speculative branches from solace's tip, append distinct blocks, commit branch 1.
    let handles = hub
        .fork_branches("solace", ks_sol[2], 3)
        .expect("fork 3 branches");
    assert_eq!(handles.len(), 3);
    let b0_k = hub
        .append_branch_block(handles[0].branch_id, &[4001, 4002, 4003])
        .expect("b0");
    let b1_k = hub
        .append_branch_block(handles[1].branch_id, &[5001, 5002, 5003])
        .expect("b1");
    let b2_k = hub
        .append_branch_block(handles[2].branch_id, &[6001, 6002, 6003])
        .expect("b2");

    let commit = hub
        .commit_branch(handles[1].branch_id)
        .expect("commit winner branch");
    assert_eq!(commit.winner_branch_id, handles[1].branch_id);
    assert_eq!(commit.pruned_branches, 2);
    assert_eq!(commit.freed_blocks, 2);
    assert_eq!(commit.copy_bytes, 0);
    assert_eq!(commit.promoted_blocks, vec![b1_k]);
    assert!(!hub.contains_block(b0_k));
    assert!(hub.contains_block(b1_k));
    assert!(!hub.contains_block(b2_k));
    assert_eq!(hub.block_ref_count(ks_sol[2]), 1);
    assert_eq!(hub.block_ref_count(b1_k), 1);

    // Unregister all clients and verify 0 leaked ref-counts.
    hub.unregister_client("solace").expect("unreg solace");
    hub.unregister_client("ide").expect("unreg ide");
    hub.unregister_client("saebyeok").expect("unreg saebyeok");
    let post_tel = hub.telemetry();
    assert_eq!(post_tel.registered_clients, 0);
    assert_eq!(post_tel.unique_blocks, 0);
    assert_eq!(post_tel.total_ref_count, 0);
    assert_eq!(post_tel.active_branches, 0);
    assert_eq!(post_tel.duplicate_blocks, 0);
    assert_eq!(post_tel.pruned_branches, 2);
}

#[test]
fn e2_hierarchical_hippocampus_index_log_n_and_causal_light_cone() {
    let mut index = HierarchicalHippocampusIndex::new();
    let now_mono_ms = 50_000u64;
    let max_bus_latency_ms = 250u64;

    for i in 0..256u64 {
        let session = i / 16;
        let offset = (i % 16) as i8 - 8;
        let center = ((session as i32) * 15 - 115).clamp(-120, 120) as i8;
        let sketch = [
            center.saturating_add(offset),
            center.saturating_sub(offset / 2),
            ((session as i8).wrapping_mul(11)).saturating_add(offset / 2),
            offset.wrapping_mul(2),
            center / 2,
            (-center) / 3,
            offset.saturating_add(4),
            center.saturating_sub(3),
        ];
        // First 4 sessions (64 episodes) are stale outside the causal light-cone; remaining 192 are fresh.
        let frame_mono_ms = if session < 4 {
            now_mono_ms - 5_000 + i
        } else {
            now_mono_ms - 180 + (i % 160)
        };
        index.insert_episode(HippocampusEpisode {
            episode_id: i,
            session_id: session,
            block_key: BlockKey(session, i),
            frame_mono_ms,
            token_count: 256,
            sketch,
        });
    }

    assert_eq!(index.total_episodes(), 256);
    assert!(index.mid_cluster_count() >= 16);
    assert!(index.far_epoch_count() >= 1);

    // Query near session 11 (fresh) -> O(log N) visits + exact linear top-K parity.
    let target_session = 11i32;
    let c = (target_session * 15 - 115).clamp(-120, 120) as i8;
    let query = [
        c,
        c,
        (target_session as i8).wrapping_mul(11),
        0,
        c / 2,
        (-c) / 3,
        4,
        c.saturating_sub(3),
    ];

    let report = index.query_top_k(query, 5, now_mono_ms, max_bus_latency_ms);
    let linear = index.query_linear_reference(query, 5, now_mono_ms, max_bus_latency_ms);
    assert_eq!(report.hits.len(), 5);
    assert_eq!(report.hits[0], linear[0], "top-1 must match linear ground truth");
    assert_eq!(report.hits, linear, "top-K must match linear ground truth");
    assert!(
        report.nodes_visited < report.total_episodes,
        "expected O(log N) traversal ({} < {})",
        report.nodes_visited,
        report.total_episodes
    );
    assert!(
        report
            .hits
            .iter()
            .all(|h| now_mono_ms.saturating_sub(h.frame_mono_ms) <= max_bus_latency_ms),
        "all hits must satisfy causal light-cone cutoff"
    );

    // Query centered directly on stale session 1 -> stale episodes MUST be rejected!
    let stale_c = (15 - 115) as i8;
    let stale_query = [stale_c, stale_c, 11, 0, stale_c / 2, (-stale_c) / 3, 4, stale_c - 3];
    let stale_report = index.query_top_k(stale_query, 3, now_mono_ms, max_bus_latency_ms);
    assert!(stale_report.rejected_stale_frames > 0);
    assert!(
        stale_report.hits.iter().all(|h| h.session_id >= 4),
        "causal light-cone must reject all stale sessions 0..4"
    );
}

#[test]
fn e2_radix_store_integration_and_inference_none_fast_path_non_regression() {
    let tmp = TempDirGuard::new("radix_inf");

    // 1. NvmeRadixSpilloverStore round-trip with SharedKvHub & HierarchicalHippocampusIndex.
    let spill_dir = tmp.path().join("spill");
    let mut store = NvmeRadixSpilloverStore::open(spill_dir.clone()).expect("open spill store");
    store
        .shared_kv_hub_mut()
        .register_client("solace")
        .expect("reg solace");
    store
        .shared_kv_hub_mut()
        .register_client("ws-1")
        .expect("reg ws-1");
    let shared_b0: Vec<u32> = (0..256).collect();
    let shared_b1: Vec<u32> = (256..512).collect();
    let k1 = store
        .shared_kv_hub_mut()
        .attach_prefix("solace", &[&shared_b0, &shared_b1])
        .expect("attach solace");
    let k2 = store
        .shared_kv_hub_mut()
        .attach_prefix("ws-1", &[&shared_b0, &shared_b1])
        .expect("attach ws-1");
    assert_eq!(k1, k2);
    assert_eq!(store.shared_kv_hub().telemetry().duplicate_blocks, 0);
    assert!(store.shared_kv_hub().telemetry().shared_hits >= 2);

    store
        .hippocampus_index_mut()
        .insert_episode(HippocampusEpisode {
            episode_id: 1,
            session_id: 7,
            block_key: k1[0],
            frame_mono_ms: 10_000,
            token_count: 256,
            sketch: [10, 20, 30, 40, -10, -20, 5, 15],
        });
    let hippo_rep = store
        .hippocampus_index()
        .query_top_k([10, 20, 30, 40, -10, -20, 5, 15], 1, 10_050, 100);
    assert_eq!(hippo_rep.hits.len(), 1);
    assert_eq!(hippo_rep.hits[0].block_key, k1[0]);

    // Also confirm existing NvmeRadixSpilloverStore disk persistence works intact.
    let mut snap = PrefixStateSnapshot {
        model_fingerprint_crc32c: 0xABCD_1234,
        seq_len: 4,
        token_ids: vec![1, 2, 3, 4],
        kv_quant_mode: KvQuantMode::RhtInt8,
        gqa_kv_layers: vec![(0, vec![1, 2], vec![3, 4])],
        gqa_kv_scales: vec![],
        gqa_kv_fallback: vec![],
        deltanet_layers: vec![(1, vec![5], vec![6])],
        ple_conv_state: vec![],
        qsa_k_blocks: vec![],
        last_hidden_bytes: vec![0u8; 16],
        mtp_seq_pos: 0,
        mtp_companion: None,
        snapshot_crc32c: 0,
    };
    snap.snapshot_crc32c = snap.compute_crc32c();
    let mut tbw = DailyTbwBudgetGuard::default();
    store
        .spill_snapshot(
            &snap,
            SpillWriteParams {
                session_id: "solace",
                clean_token_len: 4,
                last_batch_len: 1,
                is_pinned_root: false,
                origin: ProviderOrigin::LocalAirGapped,
                taint: TaintLevel::Clean,
            },
            &mut tbw,
        )
        .expect("spill snapshot");
    assert_eq!(store.active_slot_count(), 1);

    // 2. HeterogeneousInferenceEngine `None` fast-path zero-regression & live hook activation.
    let model_dir = build_4l_model_dir(tmp.path());
    let mut eng_none =
        HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load baseline engine");
    eng_none.set_speculative_decoding_enabled(false);
    assert!(
        eng_none.tier3_prefetcher().is_none(),
        "default tier3_prefetcher must be None for zero-cost Qwen4 fast path"
    );
    let rep_none = eng_none
        .run_prompt_turn_with_options(
            Some("System prompt"),
            "Hello Tier3",
            None,
            4,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("baseline turn");

    // Prepare a real 4-layer slab fixture for the engine hook and compare parity.
    let hook_slab = tmp.path().join("hook_4l.slab");
    let stride = TIER3_TEST_EXTENT_ALIGN_BYTES as usize;
    fs::write(&hook_slab, vec![0x5Au8; stride * 4]).expect("write hook slab");
    let mut pf = Tier3NvmePrefetcher::open_with_align(
        &hook_slab,
        Tier3PrefetchConfig::default(),
        TIER3_TEST_EXTENT_ALIGN_BYTES,
    )
    .expect("open hook prefetcher");
    for layer in 0..4u16 {
        pf.register_extent(Tier3SlabExtent {
            layer_idx: layer,
            expert_id: 0,
            offset_bytes: (layer as u64) * TIER3_TEST_EXTENT_ALIGN_BYTES,
            byte_len: stride,
            expected_crc32c: None,
        })
        .expect("register hook extent");
    }

    let mut eng_hook =
        HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load hooked engine");
    eng_hook.set_speculative_decoding_enabled(false);
    eng_hook.set_tier3_prefetcher(Some(pf));
    eng_hook
        .enable_radix_spillover_dir(tmp.path().join("eng_spill"))
        .expect("enable spill dir");
    assert!(eng_hook.radix_spill_store().is_some());

    let rep_hook = eng_hook
        .run_prompt_turn_with_options(
            Some("System prompt"),
            "Hello Tier3",
            None,
            4,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("hooked turn");

    assert_eq!(
        rep_none.generated_ids, rep_hook.generated_ids,
        "tier3 prefetcher hook must not alter generated token ids"
    );
    assert_eq!(
        rep_none.first_token_logits, rep_hook.first_token_logits,
        "tier3 prefetcher hook must preserve 0-regression logits"
    );
    let prefetcher_ref = eng_hook.tier3_prefetcher().expect("attached prefetcher");
    assert!(prefetcher_ref.wait_idle(Duration::from_secs(2)));
    let hook_tel = prefetcher_ref.telemetry();
    assert!(
        hook_tel.requests_submitted >= 3,
        "expected live layer loop to trigger l->l+3 prefetches, got {}",
        hook_tel.requests_submitted
    );
    assert!(hook_tel.bytes_prefetched >= (stride * 3) as u64);

    // 3. Coupled idle/reserve dial engine state-transition verification (Blocker 2 + Major 1):
    //    60% active -> idle_expired (80% standby) -> prepare_for_turn_wake() must restore 60%
    //    (never stuck at 80%), and <50% dial must gate tier3_prefetcher off honestly.
    let b60 = daehan_core::UserIdleBudget::clamped(60.0, 60);
    let p60 = daehan_core::compute_coupled_idle_tier_plan(b60, eng_hook.coupled_tier_input(false));
    let rep60 = eng_hook.apply_coupled_tier_plan(&p60).expect("apply 60%");
    assert!(rep60.ssd_tier3_attached);
    assert!(rep60.ssd_tier3_active);
    assert!((eng_hook.vram_headroom_pct() - 60.0).abs() < 1e-6);

    let p_exp = daehan_core::compute_coupled_idle_tier_plan(b60, eng_hook.coupled_tier_input(true));
    let _ = eng_hook.apply_coupled_tier_plan(&p_exp).expect("apply expired");
    assert!((eng_hook.vram_headroom_pct() - 80.0).abs() < 1e-6);

    eng_hook.prepare_for_turn_wake().expect("wake from expired");
    assert!(
        (eng_hook.vram_headroom_pct() - 60.0).abs() < 1e-6,
        "wake must restore active 60% reserve instead of staying stuck at 80%, got {}",
        eng_hook.vram_headroom_pct()
    );

    let b20 = daehan_core::UserIdleBudget::clamped(20.0, 180);
    let p20 = daehan_core::compute_coupled_idle_tier_plan(b20, eng_hook.coupled_tier_input(false));
    let rep20 = eng_hook.apply_coupled_tier_plan(&p20).expect("apply 20%");
    assert!(!rep20.ssd_tier3_active);
    let reqs_before = eng_hook.tier3_prefetcher().unwrap().telemetry().requests_submitted;
    let _ = eng_hook
        .run_prompt_turn_with_options(
            Some("System prompt"),
            "Hello Gated",
            None,
            2,
            0.0,
            false,
            &PromptTurnOptions::default(),
            None,
        )
        .expect("gated turn");
    let reqs_after = eng_hook.tier3_prefetcher().unwrap().telemetry().requests_submitted;
    assert_eq!(reqs_after, reqs_before, "20% dial must genuinely gate off tier3 prefetch");

    // Verify unattached prefetcher reports ssd_tier3_attached=false & ssd_tier3_active=false.
    let rep_unattached = eng_none.apply_coupled_tier_plan(&p60).expect("apply 60% unattached");
    assert!(!rep_unattached.ssd_tier3_attached);
    assert!(!rep_unattached.ssd_tier3_active);
}
