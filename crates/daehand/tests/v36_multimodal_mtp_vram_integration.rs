#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked integration verification for `v3.6` `daehand` (`<= 750 LOC`, `.tmp/` only):
//! 1. Cold -> Warm multimodal `HeterogeneousInferenceEngine` + `DHPLE001` + `1L MTP`:
//!    system-prompt prefix-cache hit (`prefix_cache_hit_tokens > 0`), single `PLE` advance, and
//!    strict `mtp_pos + 1 == seq_pos` invariant across cold & warm turns (Audit Fix #1).
//! 2. Zero-byte (`0 B`) VRAM leak after multimodal inference on `unload_model()` and
//!    `hot_swap_model()` across BOTH `HeterogeneousInferenceEngine` and `ComposableV3Engine`
//!    plus dimension-mismatch `rt.release` fail-closed guard (Audit Fix #2).
//! 3. Multi-slot `MultiSlotSensoryRing` (`ext`, `wrist`) -> resident `daehand` IPC multimodal turn
//!    with live `TurnTimingsReport` & `kv_free_pct` -> `engage_kill_switch()` zeroization & fail-closed.
//! 4. Multi-turn ChatML `<tool_call>`/`<tool_response>` boundary preservation, `ToolChoicePolicy`
//!    enforcement, text-only vision `InvalidRequest`, and `32768` default `max_seq_len`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, ChatTemplateKind, HotTensorDescriptor, HotTensorDtype,
    HotTensorRole, HotTensorRoleExt, HotWeightsHeader, IpcControlOp, IpcControlPacket,
    IpcLargePromptPayload, KvQuantMode, ModelTopologySpec, PleQuantKind, HOT_LAYER_GLOBAL,
    HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, PLE_HEAD_DIM, PLE_TOTAL_HEADS,
};
use daehan_core::{
    build_ple_layer_multipliers, parse_structured_tool_calls_with_policy, BackendChatMessage,
    BackendChatRole, BackendError, BackendInferRequest, BackendToolDef, InferenceBackendPort,
    RgbImage, ToolChoicePolicy,
};
use daehan_slab::{
    convert_safetensors_to_daehan, convert_safetensors_vision_to_daehan,
    emit_deterministic_4l_fixture, emit_deterministic_vision_fixture,
    emit_synthetic_dense_hf_fixture, import_huggingface_model, pack_cold_expert_vq_ffn,
    serialize_dhslab02_with_topology, slab_store::ColdExpertBuildEntry, write_dhple001_file,
    LayerSuperSlabBuildEntry, PleDirectStore, UniversalImportOptions, DEFAULT_MTP_HOT_FILENAME,
    DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
};
use daehand::{
    build_tools_system_prompt, derive_multi_sensory_ring_path, format_messages_for_template,
    inference::active_ple_overlap_worker_count, resolve_sensory_slot_name, run_resident_daemon,
    send_control_over_shared_ipc, send_large_prompt_over_shared_ipc,
    send_large_prompt_stream_over_shared_ipc, ComposableV3Engine, HeterogeneousInferenceEngine,
    MultiSlotSensoryRing, NativeDaehanBackend, PromptTurnOptions, ResidentDaemonConfig,
    SensoryRingError,
};

static PLE_WORKER_TEST_LOCK: Mutex<()> = Mutex::new(());

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct ProjectTmpDir(PathBuf);

impl ProjectTmpDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.tmp/v36_integration_tests")
            .join(format!("{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create project .tmp test dir");
        Self(dir)
    }
}

impl Drop for ProjectTmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn infer_req(model_id: String, messages: Vec<BackendChatMessage>, max_tokens: u32) -> BackendInferRequest {
    BackendInferRequest {
        model_id,
        messages,
        max_tokens,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoicePolicy::Auto,
        seed: None,
        enable_thinking: false,
    }
}

fn large_ipc_req(request_id: u64, prompt: &str, sensory_slots: Vec<String>) -> IpcLargePromptPayload {
    IpcLargePromptPayload {
        request_id,
        max_new_tokens: 3,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: false,
        enable_thinking: false,
        seed: Some(7),
        model_id: "default".to_owned(),
        prompt_utf8: prompt.to_owned(),
        stop_sequences: Vec::new(),
        tools_json: String::new(),
        sensory_slots,
        system_utf8: String::new(),
        tool_choice_utf8: String::new(),
    }
}

fn ping_daemon_until_ready(ipc_ring_path: &PathBuf, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok((resp, _)) = send_control_over_shared_ipc(
            ipc_ring_path,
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
            Duration::from_secs(1),
        ) {
            if resp.text_utf8.contains("\"status\":\"ok\"") {
                return;
            }
        }
        assert!(Instant::now() < deadline, "resident daemon startup timeout");
        thread::sleep(Duration::from_millis(25));
    }
}

fn build_hc4_ple_mtp_vision_fixture(model_dir: &PathBuf, vis_hf_dir: &PathBuf) {
    let (vocab_size, h_dim, i_dim) = (64usize, 64usize, 64usize);
    let (num_heads, num_kv_heads, head_dim, rotary_dim) = (2usize, 1usize, 32usize, 16usize);
    let (gqa_attn_dim, gqa_kv_dim) = (num_heads * head_dim, num_kv_heads * head_dim);
    let (experts_per_layer, hc_count, hc_lowrank) = (4usize, 4usize, 16usize);
    let hc_flat = hc_count * h_dim;
    let align64 = |v: usize| (v + 63) & !63;
    let fill_f32 = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for _ in 0..n {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            out.extend_from_slice(&((((st & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.08).to_le_bytes());
        }
        out
    };
    let build_hot = |num_layers: usize, is_mtp: bool, seed_base: usize| -> Vec<u8> {
        let mut entries: Vec<(u16, Option<HotTensorRole>, Option<HotTensorRoleExt>, u32, usize, usize, Vec<u8>)> = Vec::new();
        let mut push = |l: u16, b: Option<HotTensorRole>, e: Option<HotTensorRoleExt>, eid: u32, r: usize, c: usize, sd: usize| {
            entries.push((l, b, e, eid, r, c, fill_f32(r * c, sd)));
        };
        if !is_mtp {
            push(HOT_LAYER_GLOBAL, Some(HotTensorRole::TokenEmbed), None, 0, vocab_size, h_dim, seed_base + 1);
            push(HOT_LAYER_GLOBAL, Some(HotTensorRole::LmHead), None, 0, vocab_size, h_dim, seed_base + 2);
        } else {
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormEmbed), 0, h_dim, 1, seed_base + 6);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormHidden), 0, hc_flat, 1, seed_base + 7);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcEmbed), 0, h_dim, h_dim, seed_base + 8);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcHidden), 0, h_dim, h_dim, seed_base + 9);
        }
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, seed_base + 3);
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, seed_base + 4);
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, seed_base + 5);
        for l in 0..num_layers as u16 {
            let s = seed_base + (l as usize + 1) * 100;
            for sub in 0..2u32 {
                let off = (sub as usize) * 4;
                push(l, None, Some(HotTensorRoleExt::HcNorm), sub, hc_flat, 1, s + off);
                push(l, None, Some(HotTensorRoleExt::HcMixDown), sub, hc_lowrank, hc_flat, s + off + 1);
                push(l, None, Some(HotTensorRoleExt::HcMixUp), sub, hc_flat, hc_lowrank, s + off + 2);
                push(l, None, Some(HotTensorRoleExt::HcBlockInject), sub, hc_count, hc_flat, s + off + 3);
            }
            if !is_mtp && l == 1 {
                push(l, None, Some(HotTensorRoleExt::PleKeyProj), 0, hc_flat, h_dim, s + 8);
                push(l, None, Some(HotTensorRoleExt::PleValueProj), 0, h_dim, h_dim, s + 9);
                push(l, None, Some(HotTensorRoleExt::PleConv1d), 0, hc_flat, 4, s + 10);
                push(l, None, Some(HotTensorRoleExt::PleNormConv), 0, hc_flat, 1, s + 11);
                push(l, None, Some(HotTensorRoleExt::PleNormKey), 0, hc_flat, 1, s + 12);
                push(l, None, Some(HotTensorRoleExt::PleNormQuery), 0, hc_flat, 1, s + 13);
            }
            push(l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
            push(l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
            push(l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
            push(l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
            push(l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
            push(l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
            push(l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
            push(l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
            for eid in 0..experts_per_layer as u32 {
                push(l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
                push(l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
                push(l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
            }
        }
        let tc = entries.len();
        let hdr = HotWeightsHeader::new(
            vocab_size as u32, num_layers as u16, 1, h_dim as u32, i_dim as u32,
            num_heads as u16, num_kv_heads as u16, head_dim as u16, rotary_dim as u16,
            1, 2, 16, 4, experts_per_layer as u16, 2, 10_000.0, 1, tc as u32,
        )
        .with_abi_version_v3();
        let mut cursor = align64(HOT_WEIGHTS_HEADER_SIZE + tc * HOT_TENSOR_DESCRIPTOR_SIZE);
        let mut descs = Vec::with_capacity(tc);
        let mut spans = Vec::with_capacity(tc);
        for (l, b, e, eid, r, c, data) in entries {
            let off = cursor;
            cursor = align64(cursor + data.len());
            let crc = compute_hot_tensor_payload_crc32c(&data, &[]);
            let d = match (b, e) {
                (Some(role), None) => HotTensorDescriptor::new(l, role, HotTensorDtype::F32, eid, r as u32, c as u32, off as u64, data.len() as u64, 0, 0, crc),
                (None, Some(role)) => HotTensorDescriptor::new_ext(l, role, HotTensorDtype::F32, eid, r as u32, c as u32, off as u64, data.len() as u64, 0, 0, crc),
                _ => unreachable!(),
            };
            descs.push(d);
            spans.push((off, data));
        }
        let mut img = vec![0u8; cursor];
        img[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());
        for (idx, d) in descs.iter().enumerate() {
            let o = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
            img[o..o + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
        }
        for (off, data) in spans {
            img[off..off + data.len()].copy_from_slice(&data);
        }
        img
    };

    fs::write(model_dir.join("model.daehan-hot"), build_hot(2, false, 10)).expect("write hot");
    fs::write(model_dir.join(DEFAULT_MTP_HOT_FILENAME), build_hot(1, true, 5000)).expect("write mtp hot");
    let topo = ModelTopologySpec {
        hidden_dim: h_dim as u32,
        intermediate_dim: i_dim as u32,
        ..ModelTopologySpec::default_for_experts(experts_per_layer as u32)
    };
    let trunk_slab = serialize_dhslab02_with_topology(
        &[LayerSuperSlabBuildEntry::new(false, &[]), LayerSuperSlabBuildEntry::new(false, &[])],
        experts_per_layer as u32, 0, 0.5, 0, topo,
    )
    .expect("trunk slab");
    fs::write(model_dir.join("model.daehan-slab"), trunk_slab.as_slice()).expect("write slab");
    let mtp_slab = serialize_dhslab02_with_topology(
        &[LayerSuperSlabBuildEntry::new(false, &[])],
        experts_per_layer as u32, 0, 0.5, 0, topo,
    )
    .expect("mtp slab");
    fs::write(model_dir.join(DEFAULT_MTP_SLAB_FILENAME), mtp_slab.as_slice()).expect("write mtp slab");

    // Real DHPLE001 table (`16 heads * 16 rows = 256 rows`, 4 shards)
    let mut head_sizes = [16u64; PLE_TOTAL_HEADS];
    let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
    let mut acc = 0u64;
    for h in 0..PLE_TOTAL_HEADS {
        head_offsets[h] = acc;
        head_sizes[h] = 16;
        acc += 16;
    }
    let ple_rows = vec![[0.01f32; PLE_HEAD_DIM]; acc as usize];
    write_dhple001_file(
        &model_dir.join(DEFAULT_PLE_FILENAME), PleQuantKind::Nf4G32, 1, 4, 64, 0,
        vocab_size as u32, build_ple_layer_multipliers(1, 2), head_sizes, head_offsets, &ple_rows,
    )
    .expect("write DHPLE001");

    // Minimal byte-level + ChatML/Vision tokenizer (`vocab_size = 64`)
    let mut vocab = vec![
        "\"<|endoftext|>\":0".to_owned(),
        "\"<|im_start|>\":1".to_owned(),
        "\"<|im_end|>\":2".to_owned(),
        "\"<think>\":3".to_owned(),
        "\"</think>\":4".to_owned(),
        "\"<|vision_start|>\":5".to_owned(),
        "\"<|vision_end|>\":6".to_owned(),
        "\"<|image_pad|>\":7".to_owned(),
    ];
    let chars = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .";
    for (idx, &ch) in chars.iter().take(vocab_size - 8).enumerate() {
        vocab.push(format!("\"{}\":{}", ch as char, idx + 8));
    }
    let tok_json = format!(
        "{{\"added_tokens\":[{{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true}},{{\"id\":1,\"content\":\"<|im_start|>\",\"special\":true}},{{\"id\":2,\"content\":\"<|im_end|>\",\"special\":true}},{{\"id\":3,\"content\":\"<think>\",\"special\":true}},{{\"id\":4,\"content\":\"</think>\",\"special\":true}},{{\"id\":5,\"content\":\"<|vision_start|>\",\"special\":true}},{{\"id\":6,\"content\":\"<|vision_end|>\",\"special\":true}},{{\"id\":7,\"content\":\"<|image_pad|>\",\"special\":true}}],\"model\":{{\"vocab\":{{{}}},\"merges\":[]}}}}",
        vocab.join(",")
    );
    fs::write(model_dir.join("tokenizer.json"), tok_json).expect("write tokenizer");

    emit_deterministic_vision_fixture(vis_hf_dir, 2, h_dim).expect("emit 2L ViT");
    convert_safetensors_vision_to_daehan(vis_hf_dir, model_dir).expect("convert vision");
}

#[test]
fn test_cold_to_warm_multimodal_ple_and_1l_mtp_invariant() {
    let _ple_lock = PLE_WORKER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = ProjectTmpDir::new("mm_ple_mtp_warm");
    let hf_vis = tmp.0.join("hf_vis");
    let model_dir = tmp.0.join("daehan_hc4_ple_mtp_vis");
    fs::create_dir_all(&hf_vis).unwrap();
    fs::create_dir_all(&model_dir).unwrap();

    build_hc4_ple_mtp_vision_fixture(&model_dir, &hf_vis);

    let mut engine =
        HeterogeneousInferenceEngine::load(&model_dir, true, 512).expect("load hc4+ple+mtp+vis");
    assert!(engine.has_ple(), "expected DHPLE001 loaded");
    assert!(engine.has_mtp(), "expected 1L MTP loaded");
    assert!(engine.has_vision_encoder(), "expected DHVIS001 present");

    let img1 = RgbImage::deterministic_test_pattern(32, 32, 7);
    let img2 = RgbImage::deterministic_test_pattern(32, 32, 42);
    let img3 = RgbImage::deterministic_test_pattern(32, 32, 99);
    let sys_prompt = "You are a concise multimodal robotics perception assistant.";

    // Turn 1 (Cold, 2 images, prefill-only): captures system-only prefix snapshot, batched M=4 visual grid
    let rep1 = engine
        .run_prompt_turn_multimodal(
            Some(sys_prompt), "Compare <|image_pad|> and <|image_pad|>.",
            &[img1, img2.clone()], 0, 0.0, false, &PromptTurnOptions::default(), None,
        )
        .expect("cold dual-image prefill turn");
    let total_prefill1 = rep1.prompt_tokens + rep1.vision_tokens_injected;
    assert_eq!(rep1.prefix_cache_hit_tokens, 0);
    assert!(rep1.vision_tokens_injected >= 2);
    assert_eq!(engine.seq_pos(), total_prefill1);
    assert_eq!(engine.ple_seg_pos(), total_prefill1, "PLE seg_pos single-advance (cold)");
    assert_eq!(engine.mtp_pos() + 1, engine.seq_pos(), "Cold multimodal mtp_pos + 1 == seq_pos");

    // Turn 2 (Warm, SAME system prompt + DIFFERENT image, prefill-only): Audit Fix #1 exact check!
    let rep2 = engine
        .run_prompt_turn_multimodal(
            Some(sys_prompt), "Inspect single wrist camera.",
            std::slice::from_ref(&img2), 0, 0.0, false, &PromptTurnOptions::default(), None,
        )
        .expect("warm multimodal prefill turn");
    let total_prefill2 = rep2.prompt_tokens + rep2.vision_tokens_injected;
    assert!(rep2.prefix_cache_hit_tokens >= 4, "warm system prefix cache hit");
    assert_eq!(engine.seq_pos(), total_prefill2);
    assert_eq!(engine.ple_seg_pos(), total_prefill2, "PLE seg_pos single-advance (warm)");
    assert_eq!(
        engine.mtp_pos() + 1, engine.seq_pos(),
        "Audit Fix #1: Warm multimodal prefill mtp_pos + 1 == seq_pos (mtp_pos={}, pos={})",
        engine.mtp_pos(), engine.seq_pos()
    );

    // Turn 3 (Warm + streaming decode): verify streaming total_prefill_tokens + mtp_pos + PLE parity
    let mut streamed_prompt_tokens = 0usize;
    let mut cb = |_tok: u32, _delta: &str, p_toks: usize, _g_toks: usize| -> bool {
        streamed_prompt_tokens = p_toks;
        true
    };
    let rep3 = engine
        .run_prompt_turn_multimodal(
            Some(sys_prompt), "Locate object in frame.",
            std::slice::from_ref(&img3), 4, 0.0, false, &PromptTurnOptions::default(), Some(&mut cb),
        )
        .expect("warm multimodal decode turn");
    let total_prefill3 = rep3.prompt_tokens + rep3.vision_tokens_injected;
    assert!(rep3.prefix_cache_hit_tokens >= 4);
    let expected_forwarded3 = total_prefill3 + rep3.generated_tokens.saturating_sub(1);
    assert_eq!(engine.seq_pos(), expected_forwarded3);
    assert_eq!(engine.ple_seg_pos(), expected_forwarded3);
    assert_eq!(
        engine.mtp_pos() + 1, engine.seq_pos(),
        "Warm multimodal decode mtp_pos + 1 == seq_pos (mtp_pos={}, pos={})",
        engine.mtp_pos(), engine.seq_pos()
    );
    if rep3.generated_tokens > 0 && streamed_prompt_tokens > 0 {
        assert_eq!(streamed_prompt_tokens, total_prefill3);
    }

    // Explicit GPU release leaves 0 B VRAM allocated (including vision + MTP + trunk)
    assert_eq!(engine.release_gpu_resources().expect("release hetero GPU"), 0);
    assert_eq!(engine.allocated_device_bytes(), 0);
}

#[test]
fn test_multimodal_unload_and_hot_swap_zero_byte_vram_leak_both_engines() {
    let tmp = ProjectTmpDir::new("mm_zero_vram_leak");
    let hf_dense = tmp.0.join("hf_dense");
    let hf_4l = tmp.0.join("hf_4l");
    let hf_vis_64 = tmp.0.join("hf_vis_64");
    let hf_vis_128 = tmp.0.join("hf_vis_128");
    let hf_vis_256 = tmp.0.join("hf_vis_256");
    let dense_dir = tmp.0.join("daehan_dense_vis");
    let dense_bad_vis_dir = tmp.0.join("daehan_dense_bad_vis");
    let hetero_dir = tmp.0.join("daehan_4l_vis");
    for d in [
        &hf_dense,
        &hf_4l,
        &hf_vis_64,
        &hf_vis_128,
        &hf_vis_256,
        &dense_dir,
        &dense_bad_vis_dir,
        &hetero_dir,
    ] {
        fs::create_dir_all(d).unwrap();
    }

    // 1. Pure-GQA Dense V3 (`H=64`) + matching 2L ViT (`out_H=64`) + mismatched ViT (`out_H=128`)
    emit_synthetic_dense_hf_fixture(&hf_dense, false).expect("emit dense");
    import_huggingface_model(&hf_dense, &dense_dir, UniversalImportOptions::default())
        .expect("import dense");
    import_huggingface_model(&hf_dense, &dense_bad_vis_dir, UniversalImportOptions::default())
        .expect("import dense bad vis");
    emit_deterministic_vision_fixture(&hf_vis_64, 2, 64).expect("emit vis 64");
    emit_deterministic_vision_fixture(&hf_vis_128, 2, 128).expect("emit vis 128");
    convert_safetensors_vision_to_daehan(&hf_vis_64, &dense_dir).expect("convert vis 64");
    convert_safetensors_vision_to_daehan(&hf_vis_128, &dense_bad_vis_dir).expect("convert vis 128");

    // 2. 4L MoE (`H=256`, HeterogeneousGpu) + matching 2L ViT (`out_H=256`)
    emit_deterministic_4l_fixture(&hf_4l).expect("emit 4L");
    convert_safetensors_to_daehan(&hf_4l, &hetero_dir, 4.0).expect("convert 4L");
    emit_deterministic_vision_fixture(&hf_vis_256, 2, 256).expect("emit vis 256");
    convert_safetensors_vision_to_daehan(&hf_vis_256, &hetero_dir).expect("convert vis 256");

    let img_a = RgbImage::deterministic_test_pattern(32, 32, 5);
    let img_b = RgbImage::deterministic_test_pattern(32, 32, 77);

    // Audit Fix #2a: Mismatched vision encoder dim on ComposableV3Engine fails closed & frees vision VRAM!
    {
        let mut bad_eng =
            ComposableV3Engine::load(&dense_bad_vis_dir, true, 256).expect("load dense bad vis");
        let bytes_before = bad_eng.allocated_device_bytes();
        let err = bad_eng
            .generate_multimodal_turn_with_options(
                "<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n",
                std::slice::from_ref(&img_a), 2, 0.0, 1.0, &[], None, false, None,
            )
            .expect_err("mismatched vision out_hidden_size must fail closed");
        assert!(err.contains("out_hidden_size"), "unexpected err: {err}");
        assert_eq!(bad_eng.allocated_device_bytes(), bytes_before, "0 B leak on failed vision load");
        assert_eq!(bad_eng.release_gpu_resources().expect("release"), 0);
        assert_eq!(bad_eng.allocated_device_bytes(), 0);
    }

    // Pure-GQA ComposableV3Engine vis_tag prefix-cache isolation + 0 B VRAM release
    {
        let mut v3 = ComposableV3Engine::load(&dense_dir, true, 256).expect("load pure-GQA + vis");
        let prompt = "<|im_start|>system\nObserver.<|im_end|>\n<|im_start|>user\nLook.<|im_end|>\n<|im_start|>assistant\n";
        let r1 = v3
            .generate_multimodal_turn_with_options(prompt, std::slice::from_ref(&img_a), 3, 0.0, 1.0, &[], None, false, None)
            .expect("v3 mm turn 1");
        let r2 = v3
            .generate_multimodal_turn_with_options(prompt, std::slice::from_ref(&img_a), 3, 0.0, 1.0, &[], None, false, None)
            .expect("v3 mm turn 2 same img");
        assert_eq!(r2.telemetry.prefix_cache_hits, 1);
        assert_eq!(r2.telemetry.prefix_cache_reused_tokens, r1.prompt_tokens as u64);
        assert_eq!(r2.generated_ids, r1.generated_ids);

        let reused_before_t3 = r2.telemetry.prefix_cache_reused_tokens;
        let r3 = v3
            .generate_multimodal_turn_with_options(prompt, std::slice::from_ref(&img_b), 3, 0.0, 1.0, &[], None, false, None)
            .expect("v3 mm turn 3 diff img");
        let reused_delta = r3.telemetry.prefix_cache_reused_tokens - reused_before_t3;
        assert!(reused_delta > 0 && reused_delta < r1.prompt_tokens as u64);
        assert_eq!(v3.release_gpu_resources().expect("v3 release"), 0);
        assert_eq!(v3.allocated_device_bytes(), 0);
    }

    // Audit Fix #2b: NativeDaehanBackend multimodal -> hot_swap (Compact <-> Hetero) -> unload (0 B leak!)
    let backend = NativeDaehanBackend::load(&dense_dir, true, 256).expect("load dense backend");
    assert!(backend.capabilities().supports_vision);
    let mut mm_msg = BackendChatMessage::new(BackendChatRole::User, "Describe this scene.");
    mm_msg.images.push(img_a.clone());
    let resp_dense = backend
        .infer(&infer_req(backend.model_id(), vec![mm_msg.clone()], 3))
        .expect("dense multimodal infer");
    assert!(resp_dense.prompt_tokens > 4);
    assert!(backend.allocated_device_bytes() > 0);

    // Hot-swap ComposableV3 (with loaded vision_runtime) -> HeterogeneousGpu: midpoint MUST be 0 B!
    backend.hot_swap_model(&hetero_dir.to_string_lossy()).expect("hot_swap dense -> hetero");
    assert_eq!(backend.last_midpoint_swap_vram_bytes(), 0, "ComposableV3 hot_swap 0 B midpoint");

    let resp_hetero = backend
        .infer(&infer_req(backend.model_id(), vec![mm_msg.clone()], 3))
        .expect("hetero multimodal infer");
    assert!(resp_hetero.prompt_tokens > 4);

    // Hot-swap HeterogeneousGpu (with loaded vision) -> ComposableV3: midpoint MUST be 0 B!
    backend.hot_swap_model(&dense_dir.to_string_lossy()).expect("hot_swap hetero -> dense");
    assert_eq!(backend.last_midpoint_swap_vram_bytes(), 0, "Hetero hot_swap 0 B midpoint");

    // Run multimodal again on ComposableV3 then unload_model() -> 0 B VRAM allocated!
    let _ = backend
        .infer(&infer_req(backend.model_id(), vec![mm_msg], 3))
        .expect("dense multimodal infer 2");
    backend.unload_model().expect("unload ComposableV3+vis");
    assert_eq!(backend.allocated_device_bytes(), 0, "unload_model 0 B VRAM leak");
}

#[test]
fn test_multi_slot_sensory_ring_ipc_multimodal_timings_and_kill_switch() {
    assert_eq!(
        ResidentDaemonConfig::default().max_seq_len,
        32768,
        "default max_seq_len must be 32768 (32K)"
    );

    let tmp = ProjectTmpDir::new("ipc_multi_sensory_test");
    let hf_4l = tmp.0.join("hf_4l");
    let hf_vis = tmp.0.join("hf_vis");
    let model_dir = tmp.0.join("daehan_4l_vis");
    fs::create_dir_all(&hf_4l).unwrap();
    fs::create_dir_all(&hf_vis).unwrap();
    fs::create_dir_all(&model_dir).unwrap();

    emit_deterministic_4l_fixture(&hf_4l).expect("emit 4L");
    convert_safetensors_to_daehan(&hf_4l, &model_dir, 4.0).expect("convert 4L");
    emit_deterministic_vision_fixture(&hf_vis, 2, 256).expect("emit 2L ViT");
    convert_safetensors_vision_to_daehan(&hf_vis, &model_dir).expect("convert vision");

    let ipc_ring = tmp.0.join("ipc.ring");
    let multi_ring_path = derive_multi_sensory_ring_path(&ipc_ring);
    let ipc_client = ipc_ring.clone();

    let cfg = ResidentDaemonConfig {
        model_dir,
        ipc_ring_path: ipc_ring,
        prefer_sim: true,
        max_seq_len: 512,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let daemon_handle = thread::spawn(move || run_resident_daemon(&cfg));
    ping_daemon_until_ready(&ipc_client, Duration::from_secs(15));

    // Attach to auto-created `<DIR>/sensory_multi.ring` and publish `ext` + `wrist` frames
    assert_eq!(resolve_sensory_slot_name("sensory://ext"), Ok("ext"));
    assert_eq!(resolve_sensory_slot_name("wrist"), Ok("wrist"));
    assert!(resolve_sensory_slot_name("sensory://").is_err());
    let sensory_ring =
        MultiSlotSensoryRing::open_existing_auto(&multi_ring_path).expect("attach multi-slot ring");
    let ext_img = RgbImage::deterministic_test_pattern(32, 32, 13);
    let wrist_img = RgbImage::deterministic_test_pattern(32, 32, 37);
    let seq_ext = sensory_ring
        .publish_rgb_image("sensory://ext", &ext_img, 10_000)
        .expect("publish ext");
    let seq_wrist = sensory_ring
        .publish_rgb_image("wrist", &wrist_img, 20_000)
        .expect("publish wrist");
    assert_eq!(seq_ext, 2);
    assert_eq!(seq_wrist, 2);

    // Text-only baseline turn for prompt_tokens comparison
    let text_req = large_ipc_req(201, "Compare ext and wrist.", Vec::new());
    let (text_resp, _) =
        send_large_prompt_over_shared_ipc(&ipc_client, &text_req, Duration::from_secs(20))
            .expect("text IPC turn");
    assert!(!text_resp.is_error(), "unexpected err: {}", text_resp.text_utf8);
    let timings_text = text_resp
        .timings
        .expect("IpcLargeResponsePayload.timings must be populated");
    assert!(timings_text.gpu_hit_pct.is_finite() && timings_text.sol_pct.is_finite());
    assert!((0.0..=100.0).contains(&text_resp.kv_free_pct));

    // Multi-slot IPC multimodal turn reading BOTH `ext` and `wrist` from `sensory_multi.ring`
    let mm_req = large_ipc_req(
        202,
        "Compare ext and wrist.",
        vec!["ext".to_owned(), "wrist".to_owned()],
    );
    let (mm_resp, _) =
        send_large_prompt_over_shared_ipc(&ipc_client, &mm_req, Duration::from_secs(20))
            .expect("multimodal IPC turn");
    assert!(
        !mm_resp.is_error(),
        "multimodal sensory_slots turn failed: {}",
        mm_resp.text_utf8
    );
    assert!(
        mm_resp.prompt_tokens > text_resp.prompt_tokens,
        "dual-slot multimodal turn must count injected vision tokens ({} vs {})",
        mm_resp.prompt_tokens,
        text_resp.prompt_tokens
    );
    let mm_timings = mm_resp
        .timings
        .expect("multimodal IpcLargeResponsePayload.timings must be Some");
    assert!(mm_timings.gpu_hit_pct.is_finite() && mm_timings.sol_pct.is_finite());
    assert!((0.0..=100.0).contains(&mm_resp.kv_free_pct));

    // Streaming DHST multimodal turn with sensory_slots also succeeds
    let mut stream_mm_req = mm_req.clone();
    stream_mm_req.request_id = 203;
    stream_mm_req.stream = true;
    let mut saw_final = false;
    send_large_prompt_stream_over_shared_ipc(
        &ipc_client,
        &stream_mm_req,
        Duration::from_secs(20),
        |delta| {
            if delta.is_final {
                saw_final = true;
            }
            true
        },
    )
    .expect("streaming multimodal sensory_slots turn");
    assert!(saw_final);

    // Engage atomic kill switch -> zeroizes all slots & blocks direct reads/publishes AND IPC turns!
    sensory_ring.engage_kill_switch();
    assert!(sensory_ring.is_kill_switch_engaged());
    assert_eq!(
        sensory_ring.read_rgb_image("ext"),
        Err(SensoryRingError::KillSwitchEngaged)
    );
    assert_eq!(
        sensory_ring.publish_rgb_image("wrist", &wrist_img, 30_000),
        Err(SensoryRingError::KillSwitchEngaged)
    );

    let mut killed_req = mm_req;
    killed_req.request_id = 204;
    let (killed_resp, _) =
        send_large_prompt_over_shared_ipc(&ipc_client, &killed_req, Duration::from_secs(10))
            .expect("kill-switch rejection IPC round-trip");
    assert!(
        killed_resp.is_error(),
        "IPC multimodal turn MUST fail closed after engage_kill_switch()"
    );
    assert!(
        killed_resp.text_utf8.to_ascii_lowercase().contains("kill"),
        "expected kill-switch error message, got: {}",
        killed_resp.text_utf8
    );

    // Cleanly stop resident daemon
    let _ = send_control_over_shared_ipc(
        &ipc_client,
        &IpcControlPacket {
            op: IpcControlOp::DaemonStop,
            request_id: 299,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(5),
    )
    .expect("stop resident daemon");
    let summary = daemon_handle
        .join()
        .expect("join daemon thread")
        .expect("clean daemon exit");
    assert!(summary.sensory_killed);
    assert!(summary.requests_served >= 3);
}

#[test]
fn test_multiturn_chatml_tool_choice_and_text_only_vision_fail_closed() {
    // 1. Multi-turn ChatML preserves Assistant <tool_call> and Tool <tool_response tool_call_id="...">
    let mut tool_msg = BackendChatMessage::new(BackendChatRole::Tool, r#"{"temp_c":21}"#);
    tool_msg.tool_call_id = Some("call_99".to_owned());
    let msgs = vec![
        BackendChatMessage::new(BackendChatRole::System, "You are DAEHAN."),
        BackendChatMessage::new(BackendChatRole::User, "Check sensor."),
        BackendChatMessage::new(
            BackendChatRole::Assistant,
            r#"<tool_call>{"id":"call_99","name":"read_sensor","arguments":{"id":"s1"}}</tool_call>"#,
        ),
        tool_msg,
    ];
    let (sys, body) = format_messages_for_template(ChatTemplateKind::Qwen, &msgs);
    assert_eq!(sys.as_deref(), Some("You are DAEHAN."));
    assert!(!body.contains("[assistant]:"));
    assert!(!body.contains("[tool]:"));
    assert!(body.contains("<|im_end|>\n<|im_start|>assistant\n<tool_call>"));
    assert!(body.contains("<tool_response tool_call_id=\"call_99\">"));

    // 2. ToolChoicePolicy prompt injection & parser (blocks fabricated "daehan_exec")
    let tools = vec![BackendToolDef {
        name: "read_sensor".to_owned(),
        description: "Read thermal sensor".to_owned(),
        parameters_json: r#"{"type":"object","properties":{"id":{"type":"string"}}}"#.to_owned(),
    }];
    assert_eq!(
        build_tools_system_prompt(Some("Base".to_owned()), &tools, &ToolChoicePolicy::None).as_deref(),
        Some("Base")
    );
    let req_sys = build_tools_system_prompt(None, &tools, &ToolChoicePolicy::Required).unwrap();
    assert!(req_sys.contains("MUST invoke at least one"));
    let named_sys = build_tools_system_prompt(None, &tools, &ToolChoicePolicy::Named("read_sensor".to_owned())).unwrap();
    assert!(named_sys.contains("MUST invoke the tool \"read_sensor\""));
    let (_, fabricated) = parse_structured_tool_calls_with_policy(
        "Oops <tool_call>not valid json</tool_call>",
        &tools,
        &ToolChoicePolicy::Auto,
    );
    assert!(
        fabricated.is_empty(),
        "declared tools must block fabricated daehan_exec calls"
    );
    let (vis_none, calls_none) = parse_structured_tool_calls_with_policy(
        r#"Text <tool_call>{"name":"read_sensor","arguments":{"id":"s1"}}</tool_call>"#,
        &tools,
        &ToolChoicePolicy::None,
    );
    assert!(calls_none.is_empty());
    assert!(vis_none.contains("<tool_call>"));

    // 3. Text-only NativeDaehanBackend rejects vision inputs with BackendError::InvalidRequest
    let tmp = ProjectTmpDir::new("text_only_vision_reject");
    let hf_dense = tmp.0.join("hf_dense");
    let model_dir = tmp.0.join("daehan_text_only");
    fs::create_dir_all(&hf_dense).unwrap();
    fs::create_dir_all(&model_dir).unwrap();
    emit_synthetic_dense_hf_fixture(&hf_dense, false).expect("emit dense");
    import_huggingface_model(&hf_dense, &model_dir, UniversalImportOptions::default())
        .expect("import dense");

    let backend = NativeDaehanBackend::load(&model_dir, true, 256).expect("load text-only");
    assert!(!backend.capabilities().supports_vision);
    let mut bad_msg = BackendChatMessage::new(BackendChatRole::User, "Describe this.");
    bad_msg
        .images
        .push(RgbImage::deterministic_test_pattern(16, 16, 1));
    let bad_req = infer_req(backend.model_id(), vec![bad_msg], 4);
    let err = backend
        .infer(&bad_req)
        .expect_err("text-only backend must fail closed on image inputs");
    assert!(matches!(err, BackendError::InvalidRequest(_)), "got {err:?}");
}

#[test]
fn test_batched_zero_sync_mtp_kv_prefill_parity_and_ple_overlap_worker_clean_drop() {
    let _ple_lock = PLE_WORKER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        active_ple_overlap_worker_count(),
        0,
        "0 PLE overlap worker threads before load"
    );

    let tmp = ProjectTmpDir::new("mm_batched_mtp_kv_and_ple_worker");
    let hf_vis = tmp.0.join("hf_vis");
    let model_dir = tmp.0.join("daehan_hc4_ple_mtp_cold_vis");
    fs::create_dir_all(&hf_vis).unwrap();
    fs::create_dir_all(&model_dir).unwrap();

    // Build a 256-dim (`VQ165_BLOCK_WEIGHTS = 256`) HC4 + row-distinct DHPLE001 + 1L MTP
    // (`2` hot + `2` cold VQ experts) + 2L ViT fixture so `advance_mtp_kv_batch` exercises BOTH
    // the initial warm-fill router batch AND subsequent zero-DtoH KV-only batches!
    let (vocab_size, h_dim, i_dim, experts_per_layer) = (64usize, 256usize, 256usize, 4usize);
    let (num_heads, num_kv_heads, head_dim, rotary_dim) = (4usize, 2usize, 64usize, 32usize);
    let (gqa_attn_dim, gqa_kv_dim) = (num_heads * head_dim, num_kv_heads * head_dim);
    let (hc_count, hc_lowrank) = (4usize, 16usize);
    let hc_flat = hc_count * h_dim;
    let align64 = |v: usize| (v + 63) & !63;
    let fill_vec = |n: usize, seed: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for _ in 0..n {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            out.push((((st & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.04);
        }
        out
    };
    let to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };
    let build_hot_256 = |num_layers: usize, is_mtp: bool, hot_eids: u32, seed_base: usize| -> Vec<u8> {
        let mut entries: Vec<(u16, Option<HotTensorRole>, Option<HotTensorRoleExt>, HotTensorDtype, u32, usize, usize, Vec<u8>, Vec<u8>)> = Vec::new();
        if !is_mtp {
            let lm_f32 = fill_vec(vocab_size * h_dim, seed_base + 2);
            let mut lm_i8 = vec![0u8; vocab_size * h_dim];
            let mut lm_sc = Vec::with_capacity(vocab_size * 4);
            for r in 0..vocab_size {
                let mut row_i8 = vec![0i8; h_dim];
                let sc = daehan_core::quantize_row_symmetric_i8(&lm_f32[r * h_dim..(r + 1) * h_dim], &mut row_i8);
                for (j, &q) in row_i8.iter().enumerate() {
                    lm_i8[r * h_dim + j] = q as u8;
                }
                lm_sc.extend_from_slice(&sc.to_le_bytes());
            }
            entries.push((
                HOT_LAYER_GLOBAL,
                Some(HotTensorRole::LmHead),
                None,
                HotTensorDtype::I8RowScale,
                0,
                vocab_size,
                h_dim,
                lm_i8,
                lm_sc,
            ));
        }
        let mut push = |l: u16, b: Option<HotTensorRole>, e: Option<HotTensorRoleExt>, eid: u32, r: usize, c: usize, sd: usize| {
            entries.push((l, b, e, HotTensorDtype::F32, eid, r, c, to_bytes(&fill_vec(r * c, sd)), Vec::new()));
        };
        if !is_mtp {
            push(HOT_LAYER_GLOBAL, Some(HotTensorRole::TokenEmbed), None, 0, vocab_size, h_dim, seed_base + 1);
        } else {
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormEmbed), 0, h_dim, 1, seed_base + 6);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormHidden), 0, hc_flat, 1, seed_base + 7);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcEmbed), 0, h_dim, h_dim, seed_base + 8);
            push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcHidden), 0, h_dim, h_dim, seed_base + 9);
        }
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, seed_base + 3);
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, seed_base + 4);
        push(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, seed_base + 5);
        for l in 0..num_layers as u16 {
            let s = seed_base + (l as usize + 1) * 100;
            for sub in 0..2u32 {
                let off = (sub as usize) * 4;
                push(l, None, Some(HotTensorRoleExt::HcNorm), sub, hc_flat, 1, s + off);
                push(l, None, Some(HotTensorRoleExt::HcMixDown), sub, hc_lowrank, hc_flat, s + off + 1);
                push(l, None, Some(HotTensorRoleExt::HcMixUp), sub, hc_flat, hc_lowrank, s + off + 2);
                push(l, None, Some(HotTensorRoleExt::HcBlockInject), sub, hc_count, hc_flat, s + off + 3);
            }
            if !is_mtp && l == 1 {
                push(l, None, Some(HotTensorRoleExt::PleKeyProj), 0, hc_flat, h_dim, s + 8);
                push(l, None, Some(HotTensorRoleExt::PleValueProj), 0, h_dim, h_dim, s + 9);
                push(l, None, Some(HotTensorRoleExt::PleConv1d), 0, hc_flat, 4, s + 10);
                push(l, None, Some(HotTensorRoleExt::PleNormConv), 0, hc_flat, 1, s + 11);
                push(l, None, Some(HotTensorRoleExt::PleNormKey), 0, hc_flat, 1, s + 12);
                push(l, None, Some(HotTensorRoleExt::PleNormQuery), 0, hc_flat, 1, s + 13);
            }
            push(l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
            push(l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
            push(l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
            push(l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
            push(l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
            push(l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
            push(l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
            push(l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
            for eid in 0..hot_eids {
                push(l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
                push(l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
                push(l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
            }
        }
        let tc = entries.len();
        let hdr = HotWeightsHeader::new(
            vocab_size as u32, num_layers as u16, 1, h_dim as u32, i_dim as u32,
            num_heads as u16, num_kv_heads as u16, head_dim as u16, rotary_dim as u16,
            1, 2, 16, 4, experts_per_layer as u16, 2, 10_000.0, 1, tc as u32,
        )
        .with_abi_version_v3();
        let mut cursor = align64(HOT_WEIGHTS_HEADER_SIZE + tc * HOT_TENSOR_DESCRIPTOR_SIZE);
        let mut descs = Vec::with_capacity(tc);
        let mut spans = Vec::with_capacity(tc);
        for (l, b, e, dt, eid, r, c, data, scales) in entries {
            let off = cursor;
            cursor = align64(cursor + data.len());
            let (sc_off, sc_len) = if scales.is_empty() {
                (0u64, 0u64)
            } else {
                let so = cursor;
                cursor = align64(cursor + scales.len());
                (so as u64, scales.len() as u64)
            };
            let crc = compute_hot_tensor_payload_crc32c(&data, &scales);
            let d = match (b, e) {
                (Some(role), None) => HotTensorDescriptor::new(l, role, dt, eid, r as u32, c as u32, off as u64, data.len() as u64, sc_off, sc_len, crc),
                (None, Some(role)) => HotTensorDescriptor::new_ext(l, role, dt, eid, r as u32, c as u32, off as u64, data.len() as u64, sc_off, sc_len, crc),
                _ => unreachable!(),
            };
            descs.push(d);
            spans.push((off, data));
            if !scales.is_empty() {
                spans.push((sc_off as usize, scales));
            }
        }
        let mut img = vec![0u8; cursor];
        img[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());
        for (idx, d) in descs.iter().enumerate() {
            let o = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
            img[o..o + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
        }
        for (off, data) in spans {
            img[off..off + data.len()].copy_from_slice(&data);
        }
        img
    };

    fs::write(model_dir.join("model.daehan-hot"), build_hot_256(2, false, 4, 10)).unwrap();
    fs::write(model_dir.join(DEFAULT_MTP_HOT_FILENAME), build_hot_256(1, true, 2, 5000)).unwrap();
    let topo = ModelTopologySpec {
        hidden_dim: h_dim as u32,
        intermediate_dim: i_dim as u32,
        ..ModelTopologySpec::default_for_experts(experts_per_layer as u32)
    };
    let trunk_slab = serialize_dhslab02_with_topology(
        &[LayerSuperSlabBuildEntry::new(false, &[]), LayerSuperSlabBuildEntry::new(false, &[])],
        experts_per_layer as u32, 0, 0.5, 0, topo,
    )
    .unwrap();
    fs::write(model_dir.join("model.daehan-slab"), trunk_slab.as_slice()).unwrap();

    let mut cold_payloads = Vec::new();
    for eid in 2..4u32 {
        let s = 5100usize;
        let gw = fill_vec(i_dim * h_dim, s + 30 + eid as usize);
        let uw = fill_vec(i_dim * h_dim, s + 40 + eid as usize);
        let dw = fill_vec(h_dim * i_dim, s + 50 + eid as usize);
        let (payload, crc) = pack_cold_expert_vq_ffn(h_dim as u32, i_dim as u32, &gw, &uw, &dw, 2)
            .expect("pack cold mtp expert");
        cold_payloads.push((eid, crc, payload));
    }
    let cold_entries: Vec<ColdExpertBuildEntry<'_>> = cold_payloads
        .iter()
        .map(|(eid, crc, p)| {
            let mut e = ColdExpertBuildEntry::vq165(*eid, h_dim as u32, i_dim as u32, p);
            e.codebook_crc32c = *crc;
            e
        })
        .collect();
    let mtp_slab = serialize_dhslab02_with_topology(
        &[LayerSuperSlabBuildEntry::new(false, &cold_entries)],
        experts_per_layer as u32, 0, 0.5, 0, topo,
    )
    .expect("serialize mtp cold slab");
    fs::write(model_dir.join(DEFAULT_MTP_SLAB_FILENAME), mtp_slab.as_slice()).unwrap();

    let mut head_sizes = [16u64; PLE_TOTAL_HEADS];
    let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
    let mut acc = 0u64;
    for h in 0..PLE_TOTAL_HEADS {
        head_offsets[h] = acc;
        head_sizes[h] = 16;
        acc += 16;
    }
    let ple_rows: Vec<[f32; PLE_HEAD_DIM]> = (0..acc as usize)
        .map(|row_idx| {
            core::array::from_fn(|d| (((row_idx * 31 + d * 7) % 97) as f32 - 48.0) * 0.0025)
        })
        .collect();
    let ple_path = model_dir.join(DEFAULT_PLE_FILENAME);
    write_dhple001_file(
        &ple_path, PleQuantKind::Nf4G32, 1, 4, 64, 0,
        vocab_size as u32, build_ple_layer_multipliers(1, 2), head_sizes, head_offsets, &ple_rows,
    )
    .expect("write row-distinct DHPLE001");

    let mut vocab = vec![
        "\"<|endoftext|>\":0".to_owned(), "\"<|im_start|>\":1".to_owned(),
        "\"<|im_end|>\":2".to_owned(), "\"<think>\":3".to_owned(),
        "\"</think>\":4".to_owned(), "\"<|vision_start|>\":5".to_owned(),
        "\"<|vision_end|>\":6".to_owned(), "\"<|image_pad|>\":7".to_owned(),
    ];
    let chars = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .";
    for (idx, &ch) in chars.iter().take(vocab_size - 8).enumerate() {
        vocab.push(format!("\"{}\":{}", ch as char, idx + 8));
    }
    let tok_json = format!(
        "{{\"added_tokens\":[{{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true}},{{\"id\":1,\"content\":\"<|im_start|>\",\"special\":true}},{{\"id\":2,\"content\":\"<|im_end|>\",\"special\":true}},{{\"id\":3,\"content\":\"<think>\",\"special\":true}},{{\"id\":4,\"content\":\"</think>\",\"special\":true}},{{\"id\":5,\"content\":\"<|vision_start|>\",\"special\":true}},{{\"id\":6,\"content\":\"<|vision_end|>\",\"special\":true}},{{\"id\":7,\"content\":\"<|image_pad|>\",\"special\":true}}],\"model\":{{\"vocab\":{{{}}},\"merges\":[]}}}}",
        vocab.join(",")
    );
    fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();
    emit_deterministic_vision_fixture(&hf_vis, 2, h_dim).unwrap();
    convert_safetensors_vision_to_daehan(&hf_vis, &model_dir).unwrap();

    // Verify both KvQuantMode::RhtInt8 and KvQuantMode::F32 produce 100% identical greedy tokens,
    // first_token_logits, and 1L MTP draft stats between batched zero-sync KV-only prefill and
    // legacy single-step M=1 MTP prefill across multimodal (text + visual_grid + text) turns!
    let img_a = RgbImage::deterministic_test_pattern(64, 64, 17);
    let img_b = RgbImage::deterministic_test_pattern(64, 64, 53);
    let sys_prompt = "Vision robotics controller.";

    for kv_mode in [KvQuantMode::RhtInt8, KvQuantMode::F32] {
        let mut eng_batched =
            HeterogeneousInferenceEngine::load_with_headroom_and_ple_cap(&model_dir, true, 512, 12.0, Some(0.02))
                .expect("load eng_batched");
        let mut eng_single =
            HeterogeneousInferenceEngine::load_with_headroom_and_ple_cap(&model_dir, true, 512, 12.0, Some(0.02))
                .expect("load eng_single");
        assert_eq!(
            active_ple_overlap_worker_count(),
            2,
            "exactly 2 persistent PleOverlapWorker threads while 2 engines live"
        );
        assert!(
            eng_batched.ple_cache_allocated_bytes() <= 32 * 1024,
            "ple_cache_mib cap respected at boot ({} B)",
            eng_batched.ple_cache_allocated_bytes()
        );

        eng_batched.set_kv_quant_mode(kv_mode).expect("set kv mode batched");
        eng_single.set_kv_quant_mode(kv_mode).expect("set kv mode single");
        eng_single.set_mtp_batched_kv_prefill_enabled(false);
        assert!(eng_batched.mtp_batched_kv_prefill_enabled());
        assert!(!eng_single.mtp_batched_kv_prefill_enabled());

        // Check 0-ULP PLE lookup parity through PleOverlapWorker vs direct PleDirectStore
        let mut ref_ple =
            PleDirectStore::open_read_only(&ple_path, false, 31_744.0, 1024.0, 0.0, None)
                .expect("open standalone PleDirectStore");
        for &(tc, p1, p2, sp) in &[(9u32, 8u32, 1u32, 3usize), (7, 7, 7, 12), (22, 7, 7, 25)] {
            let mut worker_out = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
            let mut direct_out = [0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM];
            assert!(eng_batched
                .debug_lookup_ple_token(tc, p1, p2, sp, &mut worker_out)
                .expect("worker PLE lookup"));
            ref_ple
                .lookup_token_ple_into(u64::from(tc), u64::from(p1), u64::from(p2), sp, &mut direct_out)
                .expect("direct PLE lookup");
            assert_eq!(worker_out, direct_out, "0-ULP PLE lookup parity mismatch");
        }

        // Turn 1 (Cold multimodal: text + 16 visual grid tokens + text + 8 greedy decode tokens)
        let rep_b1 = eng_batched
            .run_prompt_turn_multimodal(
                Some(sys_prompt),
                "Inspect <|image_pad|> frame now.",
                std::slice::from_ref(&img_a),
                8,
                0.0,
                false,
                &PromptTurnOptions::default(),
                None,
            )
            .expect("batched mm turn 1");
        let rep_s1 = eng_single
            .run_prompt_turn_multimodal(
                Some(sys_prompt),
                "Inspect <|image_pad|> frame now.",
                std::slice::from_ref(&img_a),
                8,
                0.0,
                false,
                &PromptTurnOptions::default(),
                None,
            )
            .expect("single mm turn 1");

        let (kv_only_batches, warm_router_batches) = eng_batched.mtp_prefill_batch_stats();
        assert!(
            warm_router_batches >= 1 && kv_only_batches >= 4,
            "expected warm-fill transition -> zero-sync KV-only batches, got warm={warm_router_batches}, kv_only={kv_only_batches}"
        );
        assert_eq!(eng_single.mtp_prefill_batch_stats(), (0, 0));
        assert_eq!(rep_b1.vision_tokens_injected, rep_s1.vision_tokens_injected);
        assert!(rep_b1.vision_tokens_injected >= 8);
        assert_eq!(
            rep_b1.first_token_logits, rep_s1.first_token_logits,
            "first_token_logits parity mismatch ({kv_mode:?})"
        );
        assert_eq!(
            rep_b1.generated_ids, rep_s1.generated_ids,
            "100% greedy token parity mismatch ({kv_mode:?})"
        );
        assert_eq!(
            eng_batched.turn_mtp_stats(),
            eng_single.turn_mtp_stats(),
            "100% 1L MTP draft/accept parity mismatch ({kv_mode:?})"
        );
        assert!(
            eng_batched.turn_mtp_stats().1 > 0,
            "1L MTP must propose >= 1 draft token during decode ({kv_mode:?})"
        );
        assert_eq!(eng_batched.mtp_pos(), eng_single.mtp_pos());
        assert_eq!(eng_batched.mtp_pos() + 1, eng_batched.seq_pos());

        // Turn 2 (Warm system-prefix hit + different image + text + 8 greedy decode tokens)
        let rep_b2 = eng_batched
            .run_prompt_turn_multimodal(
                Some(sys_prompt),
                "Track second <|image_pad|> target.",
                std::slice::from_ref(&img_b),
                8,
                0.0,
                false,
                &PromptTurnOptions::default(),
                None,
            )
            .expect("batched mm turn 2");
        let rep_s2 = eng_single
            .run_prompt_turn_multimodal(
                Some(sys_prompt),
                "Track second <|image_pad|> target.",
                std::slice::from_ref(&img_b),
                8,
                0.0,
                false,
                &PromptTurnOptions::default(),
                None,
            )
            .expect("single mm turn 2");
        assert!(rep_b2.prefix_cache_hit_tokens > 0);
        assert_eq!(rep_b2.prefix_cache_hit_tokens, rep_s2.prefix_cache_hit_tokens);
        assert_eq!(rep_b2.generated_ids, rep_s2.generated_ids);
        assert_eq!(eng_batched.turn_mtp_stats(), eng_single.turn_mtp_stats());
        assert_eq!(eng_batched.mtp_pos() + 1, eng_batched.seq_pos());

        drop(eng_single);
        assert_eq!(
            active_ple_overlap_worker_count(),
            1,
            "dropping 1 engine must cleanly join its PleOverlapWorker"
        );
        drop(eng_batched);
        assert_eq!(
            active_ple_overlap_worker_count(),
            0,
            "dropping all engines must leave 0 leaked PleOverlapWorker threads"
        );
    }
}
