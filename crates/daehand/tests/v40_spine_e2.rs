#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 5 Cross-Wave Unmocked `E2-Spine` Integration Verification (`v40_spine_e2.rs`).
//!
//! Verifies real cross-crate closed-loop trigger -> execution -> read-back state delta +
//! fault-recovery across ALL 5 v4.0 domains (`M01`–`M28`, `X01`–`X08`, ZERO internal mocks):
//! 1. Endocrine + `borrow_vram` + `ExclusiveResidencyGuard` + `WarmStandby` (`X01`, `M01`, `M04`)
//! 2. Universal `NeuralGraphSpec` + Direct Mount + `FamilyRegistry` (`M02`, `M03`, `X04`, `X05`)
//! 3. 5-Tier Hybrid Radix + `<think>` Pre-Answer + `COLI_PARK` + 1-Turn Rewind + NVMe Spill (`M21`–`M24`)
//! 4. `GBNF-PDA` + `response_format` + `SpeculativeMissGate` + `draft_vocab` + `DFlash2` (`M25`, `M26`)
//! 5. `VlaLatentFrame` Seqlock SHM + `systemone` + `K`-Row Subspace `lm_head` + EXIF + Vision LRU (`M27`, `M28`, `X08`)

use std::fs;
use std::path::{Path, PathBuf};

use daehan_contract::{
    ColdExpertVqFfnHeader, GgmlType, KvQuantMode, ProviderOrigin, TaintLevel, VramLifecycleState,
    VLA_LATENT_DIM,
};
use daehan_core::{
    apply_exif_orientation_rgb24, build_exif_app1_payload, compile_response_format_to_gbnf,
    evaluate_systemone_with_scorer, format_multiturn_chatml_messages, parse_exif_app1_orientation,
    parse_json, parse_response_format_value, parse_systemone_request_json, BackendChatMessage,
    BackendChatRole, DraftVocabError, DraftVocabTracker, ExifOrientation, FamilyRegistry,
    HybridRadixManager, LyapunovDeficitQueues, ParkConfig, RadixInsertOptions, RadixLookupQuery,
    RadixMatchTier, SpeculativeMissGate, SYSTEMONE_ESCALATION_ENTROPY_THRESHOLD,
};
use daehan_cortex_gpu::{
    compute_image_content_hash, encode_image_cached_with_borrow, score_lm_head_subspace_rows_f32,
    with_borrowed_vision_vram, CachedVisionEmbedding, HotCortexPort, HotGpuModelRuntime,
    PrefixStateSnapshot, RuntimeVisionBorrowCoordinator, SimHotCortex, VisionBorrowExecError,
    VisionEmbeddingCache, VISION_CACHE_DEFAULT_SLOTS,
};
use daehan_slab::{
    build_synthetic_gguf_bytes, convert_safetensors_to_daehan, emit_deterministic_4l_fixture,
    emit_synthetic_dense_hf_fixture, inspect_header_only, ArenaBackingKind,
    ExclusiveResidencyGuard, ExpertResidencyKey, LoadedSuperSlabGeneration, ResidencyGuardError,
    ResidencyTier, SyntheticGgufSpec, VramSlot,
};
use daehand::{
    apply_slab_miss_gate_to_width, read_latest_from_shm_file, session_peek,
    step_live_endocrine_tick, DFlash2BlockDrafter, DFlash2BypassReason, DFlash2Candidate,
    DFlash2CondConvBlock, DFlash2Config, DFlash2DraftOutcome, DailyTbwBudgetGuard,
    EndocrineLiveSample, HeterogeneousInferenceEngine, LatentShmBridge, NvmeRadixSpilloverStore,
    PromptTurnOptions, SpillWriteOutcome, SpillWriteParams, TargetHiddenReduction, TargetLayerTap,
    UnifiedComposableEngine, DEFAULT_ROOT_CACHE_FILENAME, DEFAULT_SEQLOCK_MAX_SPINS,
    MAX_DAILY_NVME_WRITE_BYTES,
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
            .join(format!("v40_spine_e2_{tag}_{}", std::process::id()));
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
    fs::create_dir_all(&model_dir).expect("mkdir model_dir");
    let _ = emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    let _ = convert_safetensors_to_daehan(&fix_dir, &model_dir, 0.5).expect("convert 4L");
    model_dir
}

fn assert_logits_parity(a: &[f32], b: &[f32], tol: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: logits len mismatch");
    let mut max_diff = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        max_diff = max_diff.max((x - y).abs());
    }
    assert!(max_diff <= tol, "{label}: max diff {max_diff} > {tol}");
}

#[test]
fn act1_endocrine_borrow_vram_residency_guard_and_warm_standby() {
    let tmp = TempDirGuard::new("act1");
    let model_dir = build_4l_model_dir(tmp.path());

    // 1. X01: Real 10 ms endocrine tick clamps in 1 tick on mem_psi >= 25 OR vram >= 0.98.
    let mut queues = LyapunovDeficitQueues::default();
    let healthy_sample = |mem_psi: f64, vram_free: f64| EndocrineLiveSample {
        cpu_psi_pct: 10.0, mem_psi_pct: mem_psi, vram_free_mib: vram_free, vram_total_mib: 12288.0,
        gpu_loaded: true, mem_available_mib: 32768.0, mem_total_mib: 65536.0, dt_us: 10_000,
        delta_requests: 1, delta_hot_evals: 24, delta_cold_evals: 8,
        tbw_bytes_written_delta: 0, tbw_bytes_written_today: 0,
        tbw_daily_budget_bytes: MAX_DAILY_NVME_WRITE_BYTES,
    };
    let healthy = step_live_endocrine_tick(&mut queues, &healthy_sample(2.0, 6144.0));
    assert!(!healthy.clamped && (healthy.vram_util - 0.5).abs() < 1e-6);

    let psi_spike = step_live_endocrine_tick(&mut queues, &healthy_sample(28.0, 6144.0));
    assert!(psi_spike.clamped && psi_spike.action.sleep_flush_ok == 0);

    let vram_spike = step_live_endocrine_tick(&mut queues, &healthy_sample(3.0, 120.0));
    assert!(vram_spike.vram_util >= 0.98 && vram_spike.clamped && vram_spike.action.sleep_flush_ok == 0);

    // 2. M04: borrow_vram_begin -> simulated Err -> RAII drop restores 100% chunks (0 leak) + WarmStandby.
    let mut sim = SimHotCortex::new(4).expect("SimHotCortex");
    sim.wake_p0_if_needed().expect("wake P0");
    let mut rt = HotGpuModelRuntime::load_from_file(&mut sim, &model_dir.join("model.daehan-hot"), 64)
        .expect("load hot runtime");
    let vq_hdr = ColdExpertVqFfnHeader::canonical_layout(256, 256).expect("vq header");
    let vq_bytes = vq_hdr.total_payload_bytes as usize;
    let chunk_bytes = (vq_bytes + 63) & !63;
    assert_eq!(
        rt.init_elastic_vq_expert_cache(&mut sim, vq_bytes, chunk_bytes, 3)
            .expect("init elastic cache"),
        3
    );
    let dev_bytes_before = sim.allocated_device_bytes();
    {
        let mut coord = RuntimeVisionBorrowCoordinator {
            runtime: &mut rt,
            cortex: &mut sim,
        };
        let err_res: Result<(), VisionBorrowExecError<&'static str>> =
            with_borrowed_vision_vram(&mut coord, chunk_bytes as u64, |_tok| {
                Err("simulated_vit_decode_fault")
            });
        assert!(matches!(
            err_res,
            Err(VisionBorrowExecError::EncodeFailed {
                encode_err: "simulated_vit_decode_fault",
                borrow_end_err: None,
            })
        ));
    }
    assert_eq!(
        rt.vq_cache_active_chunks(),
        3,
        "RAII borrow_vram guard must restore all chunks on Err (0 leaked chunks)"
    );
    assert_eq!(sim.allocated_device_bytes(), dev_bytes_before);

    let standby = rt
        .transition_vram_lifecycle(&mut sim, VramLifecycleState::WarmStandby)
        .expect("enter WarmStandby");
    assert_eq!(standby.new_state, VramLifecycleState::WarmStandby);
    assert!(standby.trunk_preserved);
    assert_eq!(rt.vq_cache_active_chunks(), 0);
    let wake_burst = rt
        .transition_vram_lifecycle(&mut sim, VramLifecycleState::HotBurst)
        .expect("wake back to HotBurst");
    assert_eq!(wake_burst.new_state, VramLifecycleState::HotBurst);
    assert_eq!(wake_burst.weight_reload_ms, 0.0);

    // 3. M01: ExclusiveResidencyGuard populated from real DHSLAB02 rejects duplicate hot+cold registration.
    let slab_gen = LoadedSuperSlabGeneration::from_file(&model_dir.join("model.daehan-slab"))
        .expect("load DHSLAB02");
    let mut guard = ExclusiveResidencyGuard::new(4, 8).expect("create exclusive residency guard");
    for l in 0..4usize {
        for e in 0..8u32 {
            if let Some((_sub, slice)) = slab_gen.layer_expert_slice(l, e) {
                if !slice.is_empty() {
                    let _ = guard
                        .stage_to_host_ram(
                            ExpertResidencyKey::new(l as u16, e),
                            slice.len(),
                            ArenaBackingKind::DhSlab02,
                            false,
                        )
                        .expect("stage DHSLAB02 cold expert");
                }
            }
        }
    }
    let snap = guard.snapshot();
    assert!(snap.host_ram_count > 0 && snap.vram_count == 0);

    let mut first_cold = None;
    for e in 0..8u32 {
        let k = ExpertResidencyKey::new(0, e);
        if guard.tier_of(k).unwrap() == ResidencyTier::HostRam {
            first_cold = Some(k);
            break;
        }
    }
    let cold_key = first_cold.expect("at least one cold expert in layer 0");
    assert_eq!(
        guard.stage_to_host_ram(cold_key, 4096, ArenaBackingKind::DhSlab02, false),
        Err(ResidencyGuardError::AlreadyResidentInHostRam(cold_key))
    );
    let mut released_host = false;
    let evicted = guard
        .promote_to_vram(
            cold_key,
            VramSlot {
                chunk_idx: 0,
                slot_idx: 0,
                byte_len: 4096,
            },
            |_| released_host = true,
        )
        .expect("atomic promote to VRAM");
    assert!(evicted.is_some() && released_host);
    assert_eq!(
        guard.stage_to_host_ram(cold_key, 4096, ArenaBackingKind::DhSlab02, false),
        Err(ResidencyGuardError::AlreadyResidentInVram(cold_key)),
        "duplicate hot+cold registration MUST fail closed"
    );
}

#[test]
fn act2_universal_neural_graph_direct_mount_and_family_registry() {
    let tmp = TempDirGuard::new("act2");

    // 1. X05 + M02: Valid synthetic GGUF header inspection (0 payload reads) + corrupt magic reject.
    let gguf_path = tmp.path().join("llama_tiny.gguf");
    let gguf_bytes = build_synthetic_gguf_bytes(&SyntheticGgufSpec {
        version: 3,
        arch: "llama".to_owned(),
        name: "tiny-llama-w5".to_owned(),
        num_layers: 2,
        hidden_dim: 32,
        intermediate_dim: 64,
        num_heads: 4,
        num_kv_heads: 2,
        experts_per_layer: 0,
        active_top_k: 0,
        weight_type: GgmlType::F32,
        include_tokenizer: true,
    });
    fs::write(&gguf_path, &gguf_bytes).expect("write GGUF");
    let gguf_rep = inspect_header_only(&gguf_path, 256, 64, 2).expect("inspect valid GGUF");
    assert_eq!(gguf_rep.payload_bytes_read, 0);
    assert_eq!(gguf_rep.neural_graph.layers.len(), 2);

    let bad_gguf_path = tmp.path().join("corrupt_magic.gguf");
    let mut corrupt_gguf = gguf_bytes.clone();
    corrupt_gguf[0..4].copy_from_slice(b"XXXX");
    fs::write(&bad_gguf_path, &corrupt_gguf).expect("write corrupt GGUF");
    assert!(
        inspect_header_only(&bad_gguf_path, 256, 64, 2).is_err(),
        "corrupt GGUF magic must fail closed"
    );

    // 2. X05 + X04: Valid Safetensors directory -> inspect_header_only + FamilyRegistry + UniversalGraphRuntime.
    let hf_dir = tmp.path().join("hf_llama_dense");
    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit dense llama safetensors fixture");
    let raw_cfg = fs::read_to_string(hf_dir.join("config.json")).expect("read dense config");
    if !raw_cfg.contains("max_position_embeddings") {
        let patched = raw_cfg.replacen('{', r#"{"max_position_embeddings":256,"#, 1);
        fs::write(hf_dir.join("config.json"), patched).expect("patch max_position_embeddings");
    }
    let st_rep = inspect_header_only(&hf_dir, 128, 32, 2).expect("inspect valid safetensors dir");
    assert_eq!(st_rep.payload_bytes_read, 0);
    assert_eq!(st_rep.neural_graph.family_id, "llama");

    let bad_st_dir = tmp.path().join("hf_truncated_st");
    fs::create_dir_all(&bad_st_dir).expect("mkdir bad_st_dir");
    fs::copy(hf_dir.join("config.json"), bad_st_dir.join("config.json")).expect("copy config");
    fs::write(bad_st_dir.join("model.safetensors"), &[0xFF, 0x00, 0x00, 0x00]).expect("write trunc");
    assert!(
        inspect_header_only(&bad_st_dir, 128, 32, 2).is_err(),
        "truncated safetensors header must fail closed"
    );

    let cfg_text = fs::read_to_string(hf_dir.join("config.json")).expect("read config.json");
    let reg_spec =
        FamilyRegistry::resolve_from_hf_config_json(&cfg_text).expect("FamilyRegistry resolve");
    assert_eq!(reg_spec.family_id, "llama");
    let mut eng = UnifiedComposableEngine::load(&hf_dir, true, 256).expect("load universal runtime");
    let loaded_spec = eng.neural_graph_spec().expect("neural_graph_spec");
    assert_eq!(loaded_spec.family_id, reg_spec.family_id);
    assert_eq!(loaded_spec.layers.len(), reg_spec.layers.len());
    let turn = eng
        .run_prompt_turn_unified(None, "hello", None, 3, 0.0, false, &PromptTurnOptions::default(), None)
        .expect("universal forward turn");
    assert!(!turn.generated_token_ids.is_empty());
    assert!(turn.generated_tokens >= 1 && turn.elapsed_ms.is_finite());
}

#[test]
fn act3_five_tier_radix_pre_answer_coli_park_rewind_and_nvme_spill() {
    let tmp = TempDirGuard::new("act3");
    let model_dir = build_4l_model_dir(tmp.path());
    let root_cache_dir = tmp.path().join("root_cache");
    let spill_dir = tmp.path().join("nvme_spill");

    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 512).expect("load engine");
    eng.set_speculative_decoding_enabled(false);
    let mut cold = HeterogeneousInferenceEngine::load(&model_dir, true, 512).expect("load cold");
    cold.set_speculative_decoding_enabled(false);

    // 1. M24: Pinned root survives soft_reclaim + .dh_root.bin 1 KB session_peek verification.
    let sys_prompt = "You are DAEHAN OS v4.0 kernel supervisor managing realtime robotics tasks.";
    let _ = eng
        .run_prompt_turn(Some(sys_prompt), "Initialize motor telemetry.", 2, 0.0, false)
        .expect("pin root turn");
    let _ = eng.soft_reclaim_prefix_cache();
    assert!(
        eng.radix_cache_stats().pinned_root_count >= 1,
        "pinned immutable root must survive soft reclaim"
    );
    let (root_file, saved_peek) = eng
        .save_pinned_root_to_dir(&root_cache_dir)
        .expect("save .dh_root.bin");
    assert_eq!(
        root_file.file_name().and_then(|s| s.to_str()),
        Some(DEFAULT_ROOT_CACHE_FILENAME)
    );
    let peeked = session_peek(&root_file, saved_peek.model_fingerprint_crc32c, None)
        .expect("1KB session_peek");
    assert_eq!(peeked.model_fingerprint_crc32c, saved_peek.model_fingerprint_crc32c);
    assert_eq!(peeked.token_len, saved_peek.token_len);

    // 2. M22: <think>-stripped multi-turn Pre-Answer anchor hit (0.0 drift) + 1-turn rewind.
    let think_opts = PromptTurnOptions {
        enable_thinking: true,
        ..PromptTurnOptions::default()
    };
    let t1_msgs = vec![
        BackendChatMessage::new(BackendChatRole::System, sys_prompt),
        BackendChatMessage::new(BackendChatRole::User, "Summarize hybrid radix tiers."),
    ];
    let (sys1, u1) = format_multiturn_chatml_messages(&t1_msgs);
    let _ = eng
        .run_prompt_turn_multimodal(sys1.as_deref(), &u1, &[], 3, 0.0, false, &think_opts, None)
        .expect("turn 1");

    let t2_msgs = vec![
        BackendChatMessage::new(BackendChatRole::System, sys_prompt),
        BackendChatMessage::new(BackendChatRole::User, "Summarize hybrid radix tiers."),
        BackendChatMessage::new(BackendChatRole::Assistant, "Five tiers span RAM and NVMe."),
        BackendChatMessage::new(BackendChatRole::User, "Add COLI_PARK details."),
    ];
    let (sys2, u2) = format_multiturn_chatml_messages(&t2_msgs);
    let warm_t2 = eng
        .run_prompt_turn_multimodal(sys2.as_deref(), &u2, &[], 3, 0.0, false, &think_opts, None)
        .expect("warm turn 2");
    let cold_t2 = cold
        .run_prompt_turn_multimodal(sys2.as_deref(), &u2, &[], 3, 0.0, false, &think_opts, None)
        .expect("cold turn 2");
    assert!(warm_t2.prefix_cache_hit_tokens > 0, "Pre-Answer hit expected");
    assert_eq!(warm_t2.generated_ids, cold_t2.generated_ids);
    assert_logits_parity(&warm_t2.first_token_logits, &cold_t2.first_token_logits, 1e-4, "M22");

    let mut mgr: HybridRadixManager<u32> = HybridRadixManager::new(8);
    let base_prefix: Vec<u32> = (100..124).collect();
    mgr.insert(
        &base_prefix,
        77,
        RadixInsertOptions {
            model_fingerprint_crc32c: 0xAA,
            tainted: false,
            last_batch_len: 1,
            pinned_immutable_root: false,
            is_pre_answer: true,
            tool_args_json: None,
            session_id: Some("w5-rewind".to_owned()),
            state_bytes: 256,
        },
    );
    let mut edited = base_prefix.clone();
    edited.extend_from_slice(&[901, 902]);
    let hit = mgr
        .lookup(&RadixLookupQuery {
            tokens: &edited,
            model_fingerprint_crc32c: 0xAA,
            tainted: false,
            allow_partial_gqa_truncate: false,
            allow_full_exact: false,
            incoming_tool_args_json: None,
            allow_turn_rewind: true,
        })
        .expect("1-turn rewind hit");
    assert_eq!(hit.tier, RadixMatchTier::Tier125TurnRewind);
    assert_eq!(hit.matched_tokens, base_prefix.len());

    // 3. M23: COLI_PARK short interrupt & lossless resume (0.0 drift).
    eng.clear_prefix_cache();
    eng.set_park_config(ParkConfig {
        min_tokens: 20,
        max_short_gen: 128,
    });
    let main_u1 = "Plan collision-free joint waypoints for pick-and-place arm verification with torque bounds.";
    let _ = eng.run_prompt_turn(Some(sys_prompt), main_u1, 3, 0.0, false).expect("main t1");
    let _ = eng.run_prompt_turn(None, "ping?", 1, 0.0, false).expect("short interrupt");
    assert!(eng.park_status().0, "main conversation must be parked");

    let main_u2 = format!("{main_u1}\nContinue waypoint beta.");
    let resumed = eng
        .run_prompt_turn(Some(sys_prompt), &main_u2, 3, 0.0, false)
        .expect("resumed main");
    cold.clear_prefix_cache();
    let cold_main = cold
        .run_prompt_turn(Some(sys_prompt), &main_u2, 3, 0.0, false)
        .expect("cold main");
    assert!(!eng.park_status().0, "park slot consumed on resume");
    assert!(resumed.prefix_cache_hit_tokens >= 20);
    assert_eq!(resumed.generated_ids, cold_main.generated_ids);
    assert_logits_parity(&resumed.first_token_logits, &cold_main.first_token_logits, 1e-4, "M23");

    // 4. M21: Ancestor-superseding NVMe spillover + CRC32C verification.
    let mut store = NvmeRadixSpilloverStore::open(spill_dir).expect("open spill store");
    let mut tbw = DailyTbwBudgetGuard::default();
    let make_snap = |toks: Vec<u32>| {
        let mut s = PrefixStateSnapshot {
            model_fingerprint_crc32c: 0xDEAD_BEEF,
            seq_len: toks.len(),
            token_ids: toks,
            kv_quant_mode: KvQuantMode::RhtInt8,
            gqa_kv_layers: vec![(0, vec![0x3Cu8; 256], vec![0x5Au8; 256])],
            gqa_kv_scales: vec![],
            gqa_kv_fallback: vec![],
            biphasic_kv_layers: vec![],
            deltanet_layers: vec![(1, vec![0x11u8; 128], vec![0x22u8; 128])],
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
    let anc_tokens: Vec<u32> = (1..33).collect();
    let mut desc_tokens = anc_tokens.clone();
    desc_tokens.extend(33..65);
    let snap_anc = make_snap(anc_tokens.clone());
    let snap_desc = make_snap(desc_tokens.clone());
    let out1 = store
        .spill_snapshot(
            &snap_anc,
            SpillWriteParams {
                session_id: "w5-linear",
                clean_token_len: anc_tokens.len(),
                last_batch_len: 1,
                is_pinned_root: false,
                origin: ProviderOrigin::LocalAirGapped,
                taint: TaintLevel::Clean,
            },
            &mut tbw,
        )
        .expect("write ancestor");
    assert!(matches!(out1, SpillWriteOutcome::WroteNewSlot { .. }));
    let out2 = store
        .spill_snapshot(
            &snap_desc,
            SpillWriteParams {
                session_id: "w5-linear",
                clean_token_len: desc_tokens.len(),
                last_batch_len: 1,
                is_pinned_root: false,
                origin: ProviderOrigin::LocalAirGapped,
                taint: TaintLevel::Clean,
            },
            &mut tbw,
        )
        .expect("write descendant superseding ancestor");
    assert!(matches!(out2, SpillWriteOutcome::SupersededInPlace { .. }));
    assert_eq!(store.active_slot_count(), 1);
    let mut query_desc = desc_tokens.clone();
    query_desc.push(999);
    let (_, loaded) = store
        .lookup_deepest_matching(&query_desc, 0, 0xDEAD_BEEF, KvQuantMode::RhtInt8, false)
        .expect("lookup verified")
        .expect("matching spilled descendant");
    assert!(loaded.verify_crc32c());
    assert_eq!(loaded.token_ids, desc_tokens);
}

#[test]
fn act4_gbnf_pda_response_format_spec_miss_gate_draft_vocab_and_dflash2() {
    // 1. M25: OpenAI response_format -> GbnfGrammar -> forced_span deterministic JSON prefix (0 FLOPs).
    let raw_rf = parse_json(
        r#"{"type":"json_schema","json_schema":{"name":"robot_cmd","strict":true,"schema":{"type":"object","properties":{"status":{"type":"string","enum":["ok","halt"]},"code":{"type":"integer"}},"required":["status","code"],"additionalProperties":false}}}"#,
    )
    .expect("parse response_format json");
    let rf_spec = parse_response_format_value(&raw_rf).expect("parse ResponseFormatSpec");
    let grammar = compile_response_format_to_gbnf(&rf_spec)
        .expect("compile GBNF")
        .expect("json_schema produces GBNF");
    let mut pda = grammar.start_pda();
    assert!(pda.feed_bytes(b"{\"s"), "opening object + key prefix must be legal");
    let prefix = pda.forced_span(64);
    assert!(
        prefix == b"tatus\"" || prefix == b"ode\"",
        "forced_span must emit deterministic JSON key bytes, got {:?}",
        String::from_utf8_lossy(&prefix)
    );
    for &b in &prefix {
        assert!(pda.feed_byte(b), "forced_span byte must advance PDA legally");
    }
    assert!(pda.is_alive());

    // 2. M26: SpeculativeMissGate (<0.78 -> M<=2, <0.60 -> M=1) + DFlash2 bypass & warm propose.
    let mut gate = SpeculativeMissGate::with_initial_and_alpha(0.92, 1.0);
    assert_eq!(apply_slab_miss_gate_to_width(6, &gate), 6);
    assert!(gate.allows_block_drafter());

    let cfg = DFlash2Config {
        enabled: true,
        target_layer_ids: vec![1, 3],
        target_hidden_reduction: TargetHiddenReduction::NextLayerMix,
        block_size: 4,
        hidden_dim: 16,
        draft_vocab_size: 128,
        min_slab_hit_ratio: 0.78,
    };
    let conv = DFlash2CondConvBlock::identity_like(16).expect("conv block");
    let drafter = DFlash2BlockDrafter::new(cfg, 4, conv).expect("DFlash2BlockDrafter");
    let h1 = vec![0.25f32; 16];
    let h3 = vec![0.50f32; 16];
    let taps = [
        TargetLayerTap { layer_id: 1, hidden: &h1 },
        TargetLayerTap { layer_id: 3, hidden: &h3 },
    ];
    let slots = vec![vec![0.1f32; 16]; 4];
    let prev = vec![0.05f32; 16];
    let candidates: Vec<DFlash2Candidate> = (0..16)
        .map(|i| DFlash2Candidate {
            tokens: vec![(i + 1) as u32, (i + 2) as u32, (i + 3) as u32, (i + 4) as u32],
            probs: vec![0.5 + 0.02 * (i as f64); 4],
            predecessor_score: 0.1 * (i as f32),
            context_alignment: 0.2 * (i as f32),
        })
        .collect();

    let warm_out = drafter
        .propose_block(&gate, &taps, &slots, &prev, &candidates)
        .expect("warm DFlash2 propose");
    assert!(matches!(
        warm_out,
        DFlash2DraftOutcome::Proposed { effective_width_m: 5, .. }
    ));

    gate.observe_ratio(0.72);
    assert_eq!(apply_slab_miss_gate_to_width(6, &gate), 2);
    assert!(!gate.allows_block_drafter());
    let cold_bypass = drafter
        .propose_block(&gate, &taps, &slots, &prev, &candidates)
        .expect("cold DFlash2 bypass");
    assert!(matches!(
        cold_bypass,
        DFlash2DraftOutcome::Bypassed(DFlash2BypassReason::ColdSlabMissGate { capped_m: 2, .. })
    ));

    gate.observe_ratio(0.50);
    assert_eq!(apply_slab_miss_gate_to_width(6, &gate), 1);

    // 3. M26: AdaptiveDraftVocab halving at 1,024 tokens + corrupt trailer fail-closed reject.
    let mut tracker = DraftVocabTracker::new(256).expect("DraftVocabTracker");
    for _ in 0..1024 {
        tracker.observe_token(42);
    }
    assert_eq!(tracker.halving_epochs(), 1);
    let vocab = tracker.select_draft_vocab(16, &[200, 201]);
    assert!(vocab.contains_token(42) && vocab.contains_token(200) && vocab.contains_token(201));

    let blob = tracker.to_dh_vocab_usage_bytes();
    let restored = DraftVocabTracker::from_dh_vocab_usage_bytes(&blob, 256).expect("round-trip");
    assert_eq!(restored.halving_epochs(), 1);
    let mut bad_trailer = blob.clone();
    let n = bad_trailer.len();
    bad_trailer[n - 1] ^= 0xFF;
    assert!(matches!(
        DraftVocabTracker::from_dh_vocab_usage_bytes(&bad_trailer, 256),
        Err(DraftVocabError::CorruptTrailer(_))
    ));
}

#[test]
fn act5_vla_latent_shm_systemone_subspace_head_exif_and_vision_lru() {
    let tmp = TempDirGuard::new("act5");

    // 1. M27: VlaLatentFrame Seqlock SHM (NaN stiffness clamped -> 0.1, CRC32C read-back).
    let shm_path = tmp.path().join("daehan_h_lang.shm");
    let bridge = LatentShmBridge::open_path(&shm_path).expect("open latent shm");
    let reader = bridge.reader();
    let hidden = [0.25f32; VLA_LATENT_DIM];
    let seq = bridge
        .publish_hidden_state(123_456, 0xCAFE_BABE, f32::NAN, 1.5, &hidden)
        .expect("publish frame with NaN stiffness");
    assert!(seq > 0 && seq % 2 == 0);

    let frame = reader
        .read_latest(DEFAULT_SEQLOCK_MAX_SPINS)
        .expect("read back Seqlock frame");
    assert_eq!(frame.seq_version, seq);
    assert!((frame.recommended_stiffness - 0.1).abs() < 1e-6, "NaN stiffness must clamp to 0.1");
    assert!((frame.recommended_vel_scale - 1.0).abs() < 1e-6);
    let file_frame = read_latest_from_shm_file(&shm_path, DEFAULT_SEQLOCK_MAX_SPINS)
        .expect("read back SHM file");
    assert_eq!(file_frame, frame);

    // 2. X08: SystemOne noul/choice/score + entropy escalation (> 0.8) + K-row subspace lm_head parity.
    let noul_req = parse_systemone_request_json(r#"{"mode":"noul","prompt":"Is the workspace clear?"}"#)
        .expect("parse noul");
    let noul_high_ent = evaluate_systemone_with_scorer(&noul_req, "daehan", |_| {
        Ok::<_, ()>(vec![vec![-0.7], vec![-0.7]])
    })
    .expect("eval uniform noul");
    assert!(noul_high_ent.entropy > SYSTEMONE_ESCALATION_ENTROPY_THRESHOLD);
    assert!(noul_high_ent.needs_human_escalation);

    let choice_req = parse_systemone_request_json(
        r#"{"mode":"choice","prompt":"Pick lane","options":["left","center","right"]}"#,
    )
    .expect("parse choice");
    let choice_peaked = evaluate_systemone_with_scorer(&choice_req, "daehan", |_| {
        Ok::<_, ()>(vec![vec![-0.05], vec![-6.0], vec![-6.0]])
    })
    .expect("eval choice");
    assert_eq!(choice_peaked.answer, "left");
    assert!(!choice_peaked.needs_human_escalation);

    let score_req = parse_systemone_request_json(
        r#"{"mode":"score","prompt":"Rate safety","levels":5,"min_value":1}"#,
    )
    .expect("parse score");
    let score_resp = evaluate_systemone_with_scorer(&score_req, "daehan", |_| {
        Ok::<_, ()>(vec![vec![-5.0], vec![-4.0], vec![-3.0], vec![-0.2], vec![-1.0]])
    })
    .expect("eval score");
    assert!(score_resp.expected_value.is_some());

    let (vocab, hidden_dim, k_rows) = (1024usize, 64usize, 8usize);
    let weights: Vec<f32> = (0..vocab * hidden_dim)
        .map(|i| (((i * 37 + 13) % 199) as f32 - 99.0) * 0.01)
        .collect();
    let h_vec: Vec<f32> = (0..hidden_dim).map(|j| ((j as f32) - 31.5) * 0.03).collect();
    let allowed: Vec<u32> = vec![3, 17, 128, 255, 512, 777, 900, 1023];
    let sub = score_lm_head_subspace_rows_f32(&weights, &h_vec, &allowed)
        .expect("score K-row subspace");
    assert_eq!(sub.rows_computed, k_rows);
    assert!(sub.ops_reduction_factor >= 100.0);
    for (idx, &tid) in allowed.iter().enumerate() {
        let row = &weights[(tid as usize) * hidden_dim..(tid as usize + 1) * hidden_dim];
        let full_dot: f32 = row.iter().zip(h_vec.iter()).map(|(&w, &x)| w * x).sum();
        assert!(
            (sub.logits[idx] - full_dot).abs() <= 1e-6,
            "K-row subspace logit parity mismatch at tid={tid}"
        );
    }

    // 3. M28: EXIF orientation 1..=8 + corrupt APP1 safe fallback + 8-slot Vision LRU hit/eviction.
    let src_rgb: Vec<u8> = (0..(3 * 2 * 3)).map(|i| (i * 11 + 7) as u8).collect();
    for code in 1u16..=8u16 {
        let orient = ExifOrientation::from_u16(code).expect("valid orientation");
        let app1 = build_exif_app1_payload(orient, true);
        assert_eq!(parse_exif_app1_orientation(&app1), Some(orient));
        let (out_w, out_h, rotated) =
            apply_exif_orientation_rgb24(3, 2, src_rgb.clone(), orient).expect("apply exif");
        if code >= 5 {
            assert_eq!((out_w, out_h), (2, 3));
        } else {
            assert_eq!((out_w, out_h), (3, 2));
        }
        assert_eq!(rotated.len(), src_rgb.len());
    }
    assert_eq!(parse_exif_app1_orientation(b"Exif\0\0CORRUPT"), None);

    let mut lru = VisionEmbeddingCache::with_capacity(VISION_CACHE_DEFAULT_SLOTS);
    let mut encode_calls = 0usize;
    let mut hashes = Vec::new();
    for i in 0..9u8 {
        let img = vec![i; 48];
        let h = compute_image_content_hash(4, 4, &img, 768);
        hashes.push(h);
        if i < 8 {
            let (_entry, hit) = lru
                .get_or_encode_with(h, || -> Result<CachedVisionEmbedding, &'static str> {
                    encode_calls += 1;
                    Ok(CachedVisionEmbedding {
                        content_hash: h,
                        orig_width: 4,
                        orig_height: 4,
                        resized_width: 4,
                        resized_height: 4,
                        token_count: 1,
                        hidden_dim: 8,
                        embeddings: vec![f32::from(i); 8],
                    })
                })
                .expect("fill 8 slots");
            assert!(!hit);
        }
    }
    assert_eq!(encode_calls, 8);
    let mut dummy_sim = SimHotCortex::new(4).expect("sim");
    dummy_sim.wake_p0_if_needed().expect("wake");
    let model_dir = build_4l_model_dir(tmp.path());
    let mut rt = HotGpuModelRuntime::load_from_file(&mut dummy_sim, &model_dir.join("model.daehan-hot"), 64)
        .expect("load rt");
    let mut coord = RuntimeVisionBorrowCoordinator {
        runtime: &mut rt,
        cortex: &mut dummy_sim,
    };
    let (_cached0, hit0) = encode_image_cached_with_borrow(
        &mut lru,
        &mut coord,
        hashes[0],
        64 * 1024,
        |_tok| -> Result<CachedVisionEmbedding, &'static str> {
            encode_calls += 1;
            unreachable!("LRU hit must not re-encode or borrow VRAM");
        },
    )
    .expect("LRU hit slot 0");
    assert!(hit0 && encode_calls == 8);
    let (_e8, hit8) = lru
        .get_or_encode_with(hashes[8], || -> Result<CachedVisionEmbedding, &'static str> {
            encode_calls += 1;
            Ok(CachedVisionEmbedding {
                content_hash: hashes[8],
                orig_width: 4,
                orig_height: 4,
                resized_width: 4,
                resized_height: 4,
                token_count: 1,
                hidden_dim: 8,
                embeddings: vec![8.0; 8],
            })
        })
        .expect("insert 9th image");
    assert!(!hit8 && encode_calls == 9);
    assert!(lru.get(&hashes[0]).is_some(), "refreshed slot 0 must survive");
    assert!(lru.get(&hashes[1]).is_none(), "oldest slot 1 must be evicted");
    assert_eq!(lru.stats().evictions, 1);
    assert_eq!(lru.stats().gpu_vram_bytes, 0);
}
