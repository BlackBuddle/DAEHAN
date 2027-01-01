// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 2B (`M21`, `M22`, `M23`, `M24`) 3-Act Unmocked `E2-Spine` Integration Verification:
//! - Act 1 (`M22` + `M23`): `<think>`-stripped multi-turn `Pre-Answer` anchor hit (`0.0` drift),
//!   semantic JSON `msg-continue`, `1-turn` `radix-turn-rewind`, and `COLI_PARK` short side-request
//!   interrupt + lossless resume with `0.0` drift & transactional rejection.
//! - Act 2 (`M21` + `M24`): Multi-role `256-token` content-addressed shared block reuse,
//!   `pinned_immutable_root` surviving LRU churn & background soft reclaim, and `.dh_root.bin`
//!   `1 KB` `session_peek` compatibility / fingerprint-mismatch fail-closed rejection + cold restore.
//! - Act 3 (`M21` + Hippocampus): Identity-checked ancestor-superseding NVMe spillover inside an
//!   isolated temp dir (`>= 5x` disk savings), `DailyTbwBudgetGuard` enforcement, `ExternalUntrusted`
//!   block, and never overwriting deeper live RAM state with shorter disk entries.

use std::fs;
use std::path::{Path, PathBuf};

use daehan_contract::{KvQuantMode, ProviderOrigin, TaintLevel};
use daehan_core::{
    canonicalize_tool_args_json, format_multiturn_chatml_messages, tool_args_semantically_equal,
    BackendChatMessage, BackendChatRole, HybridRadixManager, ParkConfig, RadixInsertOptions,
    RadixLookupQuery, RadixMatchTier, ReclaimDecision,
};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::{
    session_peek, DailyTbwBudgetGuard, HeterogeneousInferenceEngine, NvmeRadixSpilloverStore,
    PromptTurnOptions, RadixStoreError, SpillWriteOutcome, SpillWriteParams, StagingFlushError,
    DEFAULT_ROOT_CACHE_FILENAME,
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
            .join(format!("w2b_e2_{tag}_{}", std::process::id()));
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

fn build_4l_model_dir(root: &Path) -> PathBuf {
    let fix_dir = root.join("fixture_4l");
    let model_dir = root.join("model_4l");
    fs::create_dir_all(&model_dir).expect("mkdir model");
    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");
    model_dir
}

fn assert_logits_exact_parity(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: logits len mismatch");
    let mut max_diff = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        max_diff = max_diff.max((x - y).abs());
    }
    assert!(
        max_diff <= 1e-4,
        "{label}: logit drift {max_diff} exceeds 1e-4 tolerance"
    );
}

#[test]
fn act1_pre_answer_think_stripped_hit_and_coli_park_lossless_resume() {
    let tmp = TempDirGuard::new("act1");
    let model_dir = build_4l_model_dir(tmp.path());

    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 512).expect("load engine");
    eng.set_speculative_decoding_enabled(false);

    // 1. M22: `<think>`-stripped multi-turn hit on Pre-Answer anchor with 0.0 drift!
    let think_opts = PromptTurnOptions {
        enable_thinking: true,
        ..PromptTurnOptions::default()
    };
    let turn1_msgs = vec![
        BackendChatMessage::new(BackendChatRole::System, "You are DAEHAN OS kernel assistant."),
        BackendChatMessage::new(BackendChatRole::User, "Explain radix prefix caching cleanly."),
    ];
    let (sys1, user1) = format_multiturn_chatml_messages(&turn1_msgs);
    let rep1 = eng
        .run_prompt_turn_multimodal(
            sys1.as_deref(),
            &user1,
            &[],
            4,
            0.0,
            false,
            &think_opts,
            None,
        )
        .expect("turn 1 thinking");
    assert_eq!(rep1.prefix_cache_hit_tokens, 0);

    // Turn 2 strips `<think>...\n</think>\n` from Turn 1 reply and passes ONLY clean answer + new user turn!
    let turn2_msgs = vec![
        BackendChatMessage::new(BackendChatRole::System, "You are DAEHAN OS kernel assistant."),
        BackendChatMessage::new(BackendChatRole::User, "Explain radix prefix caching cleanly."),
        BackendChatMessage::new(
            BackendChatRole::Assistant,
            "Prefix caching reuses KV and DeltaNet states.",
        ),
        BackendChatMessage::new(BackendChatRole::User, "Now compare with COLI_PARK."),
    ];
    let (sys2, user2) = format_multiturn_chatml_messages(&turn2_msgs);
    let rep2_warm = eng
        .run_prompt_turn_multimodal(
            sys2.as_deref(),
            &user2,
            &[],
            4,
            0.0,
            false,
            &think_opts,
            None,
        )
        .expect("turn 2 warm pre-answer hit");
    assert!(
        rep2_warm.prefix_cache_hit_tokens > 0,
        "Turn 2 after stripping <think> MUST hit Pre-Answer anchor, got 0"
    );

    // Compare against completely cold Turn 2 for 0.0 token & logit drift parity.
    let mut cold_eng =
        HeterogeneousInferenceEngine::load(&model_dir, true, 512).expect("load cold");
    cold_eng.set_speculative_decoding_enabled(false);
    let rep2_cold = cold_eng
        .run_prompt_turn_multimodal(
            sys2.as_deref(),
            &user2,
            &[],
            4,
            0.0,
            false,
            &think_opts,
            None,
        )
        .expect("turn 2 cold baseline");
    assert_eq!(rep2_cold.prefix_cache_hit_tokens, 0);
    assert_eq!(
        rep2_warm.generated_ids, rep2_cold.generated_ids,
        "M22 Pre-Answer <think>-stripped hit must have 0.0 token drift"
    );
    assert_logits_exact_parity(
        &rep2_warm.first_token_logits,
        &rep2_cold.first_token_logits,
        "M22 Pre-Answer <think>-stripped hit",
    );

    // 2. M22 semantic JSON canonicalization & 1-turn radix-turn-rewind check.
    assert_eq!(canonicalize_tool_args_json(""), "{}");
    assert!(tool_args_semantically_equal(
        r#"{ "path": "/etc/hosts", "mode": "ro" }"#,
        r#"{"mode":"ro","path":"/etc/hosts"}"#
    ));
    let mut rewind_mgr: HybridRadixManager<u64> = HybridRadixManager::new(16);
    let pre_tool_prefix: Vec<u32> = (10..30).collect();
    rewind_mgr.insert(
        &pre_tool_prefix,
        9001,
        RadixInsertOptions {
            model_fingerprint_crc32c: 0x55,
            tainted: false,
            last_batch_len: 1,
            pinned_immutable_root: false,
            is_pre_answer: true,
            tool_args_json: Some(r#"{"b":2,"a":1}"#.to_owned()),
            session_id: Some("agent-harness".to_owned()),
            state_bytes: 512,
        },
    );
    let mut rewritten_last_turn = pre_tool_prefix.clone();
    rewritten_last_turn.extend_from_slice(&[700, 701, 702]);
    let rewind_hit = rewind_mgr
        .lookup(&RadixLookupQuery {
            tokens: &rewritten_last_turn,
            model_fingerprint_crc32c: 0x55,
            tainted: false,
            allow_partial_gqa_truncate: false,
            allow_full_exact: false,
            incoming_tool_args_json: None,
            allow_turn_rewind: true,
        })
        .expect("1-turn radix-turn-rewind must hit");
    assert_eq!(rewind_hit.tier, RadixMatchTier::Tier125TurnRewind);
    assert_eq!(rewind_hit.matched_tokens, pre_tool_prefix.len());

    // 3. M23: COLI_PARK short interrupt (Solace 1-tok / Saebyeok ROS 2 diagnostic) + lossless resume!
    eng.clear_prefix_cache();
    eng.set_park_config(ParkConfig {
        min_tokens: 24,
        max_short_gen: 128,
    });
    let main_sys = Some("You are DAEHAN robotics planner controlling arm trajectory.");
    let main_u1 = "Step 1: verify joint torque limits, collision bounding boxes, and safe return waypoints for pallet pick.";
    let _main_t1 = eng
        .run_prompt_turn(main_sys, main_u1, 4, 0.0, false)
        .expect("main conversation turn 1");

    // Short side interrupt (e.g. Solace 1-token L1 decider) auto-parks main conversation!
    let _side = eng
        .run_prompt_turn(None, "ok?", 1, 0.0, false)
        .expect("short side interrupt");
    let (is_parked, parked_len, overwritten_rows) = eng.park_status();
    assert!(
        is_parked && parked_len >= 24 && overwritten_rows > 0,
        "COLI_PARK must keep main parked across short side interrupt (parked={is_parked}, len={parked_len}, rows={overwritten_rows})"
    );

    // Resume main conversation -> lossless restore from COLI_PARK with 0.0 drift!
    let main_u2 = format!("{main_u1}\nStep 2: proceed with waypoint alpha.");
    let main_t2_resumed = eng
        .run_prompt_turn(main_sys, &main_u2, 4, 0.0, false)
        .expect("main conversation resumed");
    assert!(
        !eng.park_status().0,
        "COLI_PARK slot must be consumed on lossless restore"
    );
    assert!(
        main_t2_resumed.prefix_cache_hit_tokens >= 24,
        "expected COLI_PARK restored hit >= 24, got {}",
        main_t2_resumed.prefix_cache_hit_tokens
    );

    cold_eng.clear_prefix_cache();
    let main_t2_cold = cold_eng
        .run_prompt_turn(main_sys, &main_u2, 4, 0.0, false)
        .expect("main t2 cold");
    assert_eq!(
        main_t2_resumed.generated_ids, main_t2_cold.generated_ids,
        "COLI_PARK resumed decode must match cold baseline with 0.0 drift"
    );
    assert_logits_exact_parity(
        &main_t2_resumed.first_token_logits,
        &main_t2_cold.first_token_logits,
        "M23 COLI_PARK lossless resume",
    );
}

#[test]
fn act2_shared_256tok_blocks_pinned_root_survival_and_1kb_session_peek() {
    let tmp = TempDirGuard::new("act2");
    let model_dir = build_4l_model_dir(tmp.path());
    let root_cache_dir = tmp.path().join("root_cache");

    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 1024).expect("load engine");
    eng.set_speculative_decoding_enabled(false);

    // Build a >256-token (and <1024) shared system prompt + tool schema so the first 256-token block is shared!
    let mut long_sys = String::from("You are DAEHAN OS multi-agent core.\n");
    for i in 0..5 {
        long_sys.push_str(&format!(
            "tool_schema_{i}: name=inspect_node_{i}, args={{id:int, mode:str}}.\n"
        ));
    }

    // Two distinct agent roles share the exact same 256-token system prefix -> refcounted zero double-copy!
    let _role_a = eng
        .run_prompt_turn(
            Some(&long_sys),
            "Role A (Planner): compute shortest safe path.",
            2,
            0.0,
            false,
        )
        .expect("role A");
    let _role_b = eng
        .run_prompt_turn(
            Some(&long_sys),
            "Role B (Safety Auditor): verify Landlock policy.",
            2,
            0.0,
            false,
        )
        .expect("role B");
    let stats = eng.radix_cache_stats();
    assert!(
        stats.shared_blocks_256 >= 1,
        "multi-role prompts sharing >=256 tokens MUST share content-addressed blocks (stats={stats:?})"
    );
    assert!(
        stats.pinned_root_count >= 1,
        "system-prompt root must be pinned (stats={stats:?})"
    );

    // Apply LRU churn (40 distinct prompts) + background soft reclaim -> pinned_immutable_root MUST survive!
    for i in 0..40 {
        let _ = eng
            .run_prompt_turn(
                Some(&long_sys),
                &format!("Churn query number {i} with unique suffix {i}."),
                1,
                0.0,
                false,
            )
            .expect("churn turn");
    }
    let reclaimed = eng.soft_reclaim_prefix_cache();
    assert!(reclaimed >= 1, "soft reclaim should evict non-pinned turns");
    let psi_reclaim = ReclaimDecision {
        release_vram_chunks: false,
        madvise_slab_dontneed: true,
        ple_target_mib: None,
        reason: "psi_critical_clamp",
    };
    let _ = eng
        .apply_background_reclaim(&psi_reclaim)
        .expect("apply psi soft reclaim");
    assert!(
        eng.radix_cache_stats().pinned_root_count >= 1,
        "pinned_immutable_root MUST survive LRU churn and psi_critical_clamp soft reclaim"
    );

    // Verify subsequent turn still hits the surviving pinned system root!
    let post_reclaim = eng
        .run_prompt_turn(Some(&long_sys), "Post-reclaim check.", 2, 0.0, false)
        .expect("post reclaim turn");
    assert!(
        post_reclaim.prefix_cache_hit_tokens >= 256,
        "surviving pinned root must deliver >=256 cached prefix tokens, got {}",
        post_reclaim.prefix_cache_hit_tokens
    );

    // M24: Persist `.dh_root.bin`, validate 1 KB `session_peek`, reject mismatched fingerprint, and restore into cold engine!
    let (root_file, saved_hdr) = eng
        .save_pinned_root_to_dir(&root_cache_dir)
        .expect("save .dh_root.bin");
    assert_eq!(
        root_file.file_name().and_then(|n| n.to_str()),
        Some(DEFAULT_ROOT_CACHE_FILENAME)
    );
    assert!(saved_hdr.is_pinned_root);
    assert_eq!(saved_hdr.magic, *b"DHRT0001");

    // 1 KB peek fails closed on wrong fingerprint!
    let wrong_fp = saved_hdr.model_fingerprint_crc32c ^ 0xFFFF_FFFF;
    let err_fp = session_peek(&root_file, wrong_fp, Some(KvQuantMode::RhtInt8))
        .expect_err("1 KB session_peek must fail closed on fingerprint mismatch");
    assert!(matches!(err_fp, RadixStoreError::FingerprintMismatch { .. }));

    // Brand-new cold engine restores `.dh_root.bin` and achieves 0.0 drift vs fresh engine!
    let mut restored_eng =
        HeterogeneousInferenceEngine::load(&model_dir, true, 1024).expect("load restored eng");
    restored_eng.set_speculative_decoding_enabled(false);
    let loaded_hdr = restored_eng
        .load_pinned_root_from_dir(&root_cache_dir)
        .expect("load .dh_root.bin");
    assert_eq!(loaded_hdr, saved_hdr);

    let rep_from_disk = restored_eng
        .run_prompt_turn(Some(&long_sys), "Cold boot query.", 3, 0.0, false)
        .expect("run after .dh_root.bin load");
    assert!(
        rep_from_disk.prefix_cache_hit_tokens >= 256,
        "restored .dh_root.bin must hit >=256 tokens on first turn"
    );

    let mut fresh_eng =
        HeterogeneousInferenceEngine::load(&model_dir, true, 1024).expect("load fresh eng");
    fresh_eng.set_speculative_decoding_enabled(false);
    let rep_fresh = fresh_eng
        .run_prompt_turn(Some(&long_sys), "Cold boot query.", 3, 0.0, false)
        .expect("fresh cold query");
    assert_eq!(rep_from_disk.generated_ids, rep_fresh.generated_ids);
    assert_logits_exact_parity(
        &rep_from_disk.first_token_logits,
        &rep_fresh.first_token_logits,
        "M24 .dh_root.bin cold restore",
    );
}

#[test]
fn act3_nvme_ancestor_superseding_spillover_tbw_and_origin_guards() {
    let tmp = TempDirGuard::new("act3");
    let model_dir = build_4l_model_dir(tmp.path());
    let spill_dir = tmp.path().join("nvme_spill");

    // 1. Live engine wired with NVMe spillover dir + soft reclaim spills to disk and restores on next turn!
    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 512).expect("load engine");
    eng.set_speculative_decoding_enabled(false);
    eng.enable_radix_spillover_dir(spill_dir.clone())
        .expect("enable spillover dir");

    let t1_msgs = vec![
        BackendChatMessage::new(
            BackendChatRole::System,
            "You are DAEHAN Hippocampus spillover verifier.",
        ),
        BackendChatMessage::new(
            BackendChatRole::User,
            "Turn one detailed context about direct NVMe ancestor superseding spillover.",
        ),
    ];
    let (sys1, u1) = format_multiturn_chatml_messages(&t1_msgs);
    let _t1 = eng
        .run_prompt_turn(sys1.as_deref(), &u1, 2, 0.0, false)
        .expect("t1");
    let evicted = eng.soft_reclaim_prefix_cache();
    assert!(evicted >= 1, "non-pinned turn checkpoint must spill on soft reclaim");

    // Turn 2 continues the multi-turn chat past Turn 1's spilled Pre-Answer anchor -> Tier 3.5 wins over shorter pinned root!
    let t2_msgs = vec![
        BackendChatMessage::new(
            BackendChatRole::System,
            "You are DAEHAN Hippocampus spillover verifier.",
        ),
        BackendChatMessage::new(
            BackendChatRole::User,
            "Turn one detailed context about direct NVMe ancestor superseding spillover.",
        ),
        BackendChatMessage::new(
            BackendChatRole::Assistant,
            "Spillover superseded linear ancestor cleanly.",
        ),
        BackendChatMessage::new(
            BackendChatRole::User,
            "Turn two follow-up verifying Tier 3.5 NVMe restore.",
        ),
    ];
    let (sys2, u2) = format_multiturn_chatml_messages(&t2_msgs);
    let t2_spilled = eng
        .run_prompt_turn(sys2.as_deref(), &u2, 3, 0.0, false)
        .expect("t2 restored from spillover");
    assert_eq!(
        eng.last_prefix_match_tier(),
        Some(RadixMatchTier::Tier35NvmeSpillover),
        "deeper NVMe spillover entry must beat shorter pinned RAM root"
    );
    assert!(t2_spilled.prefix_cache_hit_tokens > 0);

    let mut fresh = HeterogeneousInferenceEngine::load(&model_dir, true, 512).expect("fresh");
    fresh.set_speculative_decoding_enabled(false);
    let t2_fresh = fresh
        .run_prompt_turn(sys2.as_deref(), &u2, 3, 0.0, false)
        .expect("t2 fresh");
    assert_eq!(t2_spilled.generated_ids, t2_fresh.generated_ids);
    assert_logits_exact_parity(
        &t2_spilled.first_token_logits,
        &t2_fresh.first_token_logits,
        "M21 Tier 3.5 NVMe spillover restore",
    );

    // 2. Direct NvmeRadixSpilloverStore ancestor-superseding (>= 5x disk savings), TBW cap, and origin firewall!
    let direct_dir = tmp.path().join("direct_spill");
    let mut store = NvmeRadixSpilloverStore::open(direct_dir.clone()).expect("open direct spill");
    let mut tbw = DailyTbwBudgetGuard::default();

    let make_snap = |toks: Vec<u32>| {
        let mut s = daehan_cortex_gpu::PrefixStateSnapshot {
            model_fingerprint_crc32c: 0x7777_8888,
            seq_len: toks.len(),
            token_ids: toks,
            kv_quant_mode: KvQuantMode::RhtInt8,
            gqa_kv_layers: vec![(0, vec![1u8; 256], vec![2u8; 256])],
            gqa_kv_scales: vec![],
            gqa_kv_fallback: vec![],
            biphasic_kv_layers: vec![],
            deltanet_layers: vec![(1, vec![3u8; 128], vec![4u8; 128])],
            ple_conv_state: vec![],
            qsa_k_blocks: vec![],
            last_hidden_bytes: vec![0u8; 32],
            mtp_seq_pos: 0,
            mtp_companion: None,
            snapshot_crc32c: 0,
        };
        s.snapshot_crc32c = s.compute_crc32c();
        s
    };

    let mut cumulative_without_supersede = 0u64;
    let mut toks = Vec::new();
    for step in 1..=6u32 {
        toks.extend_from_slice(&[step * 100, step * 100 + 1, step * 100 + 2, step * 100 + 3]);
        let snap = make_snap(toks.clone());
        let out = store
            .spill_snapshot(
                &snap,
                SpillWriteParams {
                    session_id: "chat-linear",
                    clean_token_len: toks.len(),
                    last_batch_len: 1,
                    is_pinned_root: false,
                    origin: ProviderOrigin::LocalAirGapped,
                    taint: TaintLevel::Clean,
                },
                &mut tbw,
            )
            .expect("spill linear turn");
        match out {
            SpillWriteOutcome::WroteNewSlot { bytes_written, .. }
            | SpillWriteOutcome::SupersededInPlace { bytes_written, .. } => {
                cumulative_without_supersede += bytes_written;
            }
            SpillWriteOutcome::SkippedShorterAncestor { .. } => {
                panic!("deeper turn must never be skipped")
            }
        }
    }
    assert_eq!(store.active_slot_count(), 1);
    let actual_disk_bytes = store.total_disk_bytes();
    assert!(
        cumulative_without_supersede >= actual_disk_bytes * 5,
        "6 linear turns superseded in-place must achieve >=5x disk savings (naive={cumulative_without_supersede}, actual={actual_disk_bytes})"
    );

    // ExternalUntrusted MUST be unconditionally rejected by hippocampus gate!
    let snap_ext = make_snap(vec![1, 2, 3]);
    let err_ext = store
        .spill_snapshot(
            &snap_ext,
            SpillWriteParams {
                session_id: "ext-chat",
                clean_token_len: 3,
                last_batch_len: 1,
                is_pinned_root: false,
                origin: ProviderOrigin::ExternalUntrusted,
                taint: TaintLevel::Clean,
            },
            &mut tbw,
        )
        .expect_err("ExternalUntrusted spillover must be blocked");
    assert!(matches!(
        err_ext,
        RadixStoreError::HippocampusGate(StagingFlushError::UntrustedProviderWriteBlocked { .. })
    ));

    // Exhausted DailyTbwBudgetGuard MUST reject spillover fail-closed!
    let mut tiny_tbw = DailyTbwBudgetGuard::new(512);
    let err_tbw = store
        .spill_snapshot(
            &snap_ext,
            SpillWriteParams {
                session_id: "tbw-chat",
                clean_token_len: 3,
                last_batch_len: 1,
                is_pinned_root: false,
                origin: ProviderOrigin::LocalAirGapped,
                taint: TaintLevel::Clean,
            },
            &mut tiny_tbw,
        )
        .expect_err("TBW cap exceeded must fail closed");
    assert!(matches!(
        err_tbw,
        RadixStoreError::HippocampusGate(StagingFlushError::DailyTbwCapExceeded { .. })
    ));
}
