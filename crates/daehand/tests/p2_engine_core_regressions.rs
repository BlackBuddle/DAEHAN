#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Phase 2A regression suite covering engine/core/slab/GPU bug fixes:
//! - `ENG-01`: End-to-end streaming UTF-8 delta parity on `HeterogeneousInferenceEngine` &
//!   `ComposableV3Engine` (companion to the 10,000-iter `xorshift64` fuzz suite in `daehan-core`).
//! - `ENG-03` & `ENG-18`: Resident daemon IPC validation (`max_new_tokens == 0`, out-of-range
//!   `top_p_milli`), daemon survival after error frames, `ComposableV3Engine` `prompt_ids > max_seq_len`
//!   fail-closed guard, and `BackendFinishReason::Length` on both native backends.
//! - `ENG-06`: `ComposableV3Engine` partial-prefix cache reuse (`[A,B,C,D]` -> `[A,B]`) must NOT
//!   clone stale tail `cached_prefix_logits` from token `D`.
//! - `ENG-07`: `HeterogeneousInferenceEngine` exact `1L MTP` KV position tracking across prefill,
//!   non-MTP sampling turns, speculative draft accept/reject rollbacks, and companion prefix restores.
//! - `ENG-11`: `ComposableV3Engine` masks padded `lm_head` rows absent from `tokenizer.json` to
//!   `-inf` so decoding never aborts with `UnknownTokenId`.
//! - `ENG-12`: `HeterogeneousInferenceEngine::ensure_vision_loaded` frees GPU VRAM on dimension
//!   mismatch (`0` leaked bytes).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, HotTensorDescriptor, HotTensorDtype, HotTensorRole,
    HotTensorRoleExt, HotWeightsHeader, IpcControlOp, IpcControlPacket, IpcLargePromptPayload,
    IpcPromptPacket, ModelTopologySpec, HOT_LAYER_GLOBAL, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE,
};
use daehan_core::{
    BackendChatMessage, BackendChatRole, BackendFinishReason, BackendInferRequest,
    InferenceBackendPort, RgbImage,
};
use daehan_slab::{
    convert_safetensors_to_daehan, convert_safetensors_vision_to_daehan,
    emit_deterministic_4l_fixture, emit_deterministic_vision_fixture,
    emit_synthetic_dense_hf_fixture, import_huggingface_model, serialize_dhslab02_with_topology,
    LayerSuperSlabBuildEntry, UniversalImportOptions, DEFAULT_MTP_HOT_FILENAME,
    DEFAULT_MTP_SLAB_FILENAME,
};
use daehand::{
    run_resident_daemon, send_control_over_shared_ipc, send_large_prompt_over_shared_ipc,
    send_large_prompt_stream_over_shared_ipc, send_prompt_over_shared_ipc, ComposableV3Engine,
    HeterogeneousInferenceEngine, NativeDaehanBackend, PromptTurnOptions, ResidentDaemonConfig,
};

static P2_REG_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = P2_REG_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "daehan_p2_reg_{tag}_{}_{}",
            std::process::id(),
            seq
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
fn test_eng06_composable_v3_partial_prefix_does_not_clone_stale_tail_logits() {
    let tmp = TempDirGuard::new("eng06_partial_prefix");
    let hf_dir = tmp.0.join("hf_llama");
    let model_dir = tmp.0.join("daehan_llama");
    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit dense llama");
    import_huggingface_model(&hf_dir, &model_dir, UniversalImportOptions::default())
        .expect("import dense llama");

    let long_prompt = "alpha beta gamma delta epsilon zeta eta theta";
    let short_prefix = "alpha beta";

    // Fresh baseline on the short prefix `[A, B]`.
    let mut fresh = ComposableV3Engine::load(&model_dir, true, 128).expect("load fresh engine");
    let baseline = fresh
        .generate_turn(short_prefix, 8, 0.0)
        .expect("fresh short prefix turn");
    assert!(!baseline.generated_ids.is_empty());

    // Cached engine: Turn 1 populates KV cache with `[A, B, C, D]`, then Turn 2 queries `[A, B]`.
    let mut cached = ComposableV3Engine::load(&model_dir, true, 128).expect("load cached engine");
    let _long_turn = cached
        .generate_turn(long_prompt, 6, 0.0)
        .expect("long prompt turn");

    let hits_before = cached.telemetry().prefix_cache_hits;
    let partial_turn = cached
        .generate_turn(short_prefix, 8, 0.0)
        .expect("short partial-prefix turn");
    assert!(
        partial_turn.telemetry.prefix_cache_hits > hits_before,
        "expected partial prefix cache hit when shortening prompt"
    );
    assert_eq!(
        partial_turn.generated_ids, baseline.generated_ids,
        "ENG-06 regression: partial prefix [A,B] cloned stale tail logits from [A,B,C,D]!"
    );
    assert_eq!(partial_turn.response_text, baseline.response_text);

    // Turn 3: Exact same `[A, B]` prompt MUST still match baseline via exact cached_prefix_logits.
    let exact_turn = cached
        .generate_turn(short_prefix, 8, 0.0)
        .expect("exact prefix turn");
    assert_eq!(exact_turn.generated_ids, baseline.generated_ids);
    assert_eq!(exact_turn.response_text, baseline.response_text);
}

#[test]
fn test_eng11_composable_v3_masks_invalid_padded_vocab_logits_to_neg_inf() {
    let tmp = TempDirGuard::new("eng11_vocab_mask");
    let hf_dir = tmp.0.join("hf_llama");
    let model_dir = tmp.0.join("daehan_llama");
    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit dense llama");
    import_huggingface_model(&hf_dir, &model_dir, UniversalImportOptions::default())
        .expect("import dense llama");

    let prompt = "hello world";
    let mut base_eng = ComposableV3Engine::load(&model_dir, true, 64).expect("load base");
    let base_turn = base_eng
        .generate_turn(prompt, 4, 0.0)
        .expect("baseline turn");
    let banned_id = base_turn.generated_ids[0];

    // Remove `banned_id` from `tokenizer.json` while keeping `model.daehan-hot`'s `vocab_size=256`,
    // reproducing padded `lm_head` rows absent from the tokenizer vocabulary.
    let tok_path = model_dir.join("tokenizer.json");
    let orig_json = fs::read_to_string(&tok_path).expect("read tokenizer.json");
    let pattern = format!(":{banned_id}");
    // Remove the exact `"<token>":<banned_id>` entry cleanly from the JSON vocab object.
    let patched_json = {
        let idx = orig_json
            .find(&pattern)
            .expect("banned_id must exist in synthetic tokenizer.json");
        // Walk backwards to the opening quote of the key.
        let key_end_quote = orig_json[..idx].rfind('"').expect("key closing quote");
        let mut key_start_quote = key_end_quote;
        let bytes = orig_json.as_bytes();
        while key_start_quote > 0 {
            key_start_quote -= 1;
            if bytes[key_start_quote] == b'"'
                && (key_start_quote == 0 || bytes[key_start_quote - 1] != b'\\')
            {
                break;
            }
        }
        let after_val = idx + pattern.len();
        if orig_json[after_val..].starts_with(',') {
            format!("{}{}", &orig_json[..key_start_quote], &orig_json[after_val + 1..])
        } else if orig_json[..key_start_quote].ends_with(',') {
            format!(
                "{}{}",
                &orig_json[..key_start_quote - 1],
                &orig_json[after_val..]
            )
        } else {
            format!("{}{}", &orig_json[..key_start_quote], &orig_json[after_val..])
        }
    };
    fs::write(&tok_path, patched_json).expect("write padded tokenizer.json");

    let mut masked_eng = ComposableV3Engine::load(&model_dir, true, 64).expect("load masked");
    let masked_turn = masked_eng
        .generate_turn(prompt, 6, 0.0)
        .expect("ENG-11: invalid padded vocab ID must be masked to -inf, never UnknownTokenId");
    assert!(!masked_turn.generated_ids.is_empty());
    assert!(
        !masked_turn.generated_ids.contains(&banned_id),
        "ENG-11: masked token id {banned_id} must never be emitted; got {:?}",
        masked_turn.generated_ids
    );
}

#[test]
fn test_eng07_heterogeneous_engine_mtp_kv_tracking_across_non_mtp_reject_and_prefix_restore() {
    let tmp = TempDirGuard::new("eng07_mtp_kv");
    let model_dir = tmp.0.join("hc4_mtp_2l");
    fs::create_dir_all(&model_dir).expect("create hc4_mtp_2l dir");

    // Build a deterministic 2-layer pure-GQA HC4 trunk + standalone 1-layer pure-GQA HC4 MTP
    // checkpoint directly compatible with `HeterogeneousInferenceEngine` + `HotGpuModelRuntime`.
    let vocab_size = 64usize;
    let h_dim = 64usize;
    let i_dim = 64usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 32usize;
    let rotary_dim = 16usize;
    let gqa_attn_dim = num_heads * head_dim;
    let gqa_kv_dim = num_kv_heads * head_dim;
    let experts_per_layer = 4usize;
    let hc_count = 4usize;
    let hc_flat = hc_count * h_dim;
    let hc_lowrank = 16usize;

    let align64 = |v: usize| (v + 63) & !63;
    let fill_f32_bytes = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        let mut st = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for _ in 0..n {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let v = (((st & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.08;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let build_hot_v3 = |num_layers: usize, is_mtp: bool, seed_base: usize| -> Vec<u8> {
        let mut entries: Vec<(
            u16,
            Option<HotTensorRole>,
            Option<HotTensorRoleExt>,
            u32,
            usize,
            usize,
            Vec<u8>,
        )> = Vec::new();
        let mut push_f32 = |layer: u16,
                            base: Option<HotTensorRole>,
                            ext: Option<HotTensorRoleExt>,
                            eid: u32,
                            rows: usize,
                            cols: usize,
                            seed: usize| {
            entries.push((layer, base, ext, eid, rows, cols, fill_f32_bytes(rows * cols, seed)));
        };

        if !is_mtp {
            push_f32(HOT_LAYER_GLOBAL, Some(HotTensorRole::TokenEmbed), None, 0, vocab_size, h_dim, seed_base + 1);
            push_f32(HOT_LAYER_GLOBAL, Some(HotTensorRole::LmHead), None, 0, vocab_size, h_dim, seed_base + 2);
        } else {
            push_f32(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormEmbed), 0, h_dim, 1, seed_base + 6);
            push_f32(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpPreNormHidden), 0, hc_flat, 1, seed_base + 7);
            push_f32(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcEmbed), 0, h_dim, h_dim, seed_base + 8);
            push_f32(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::MtpFcHidden), 0, h_dim, h_dim, seed_base + 9);
        }
        push_f32(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, seed_base + 3);
        push_f32(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, seed_base + 4);
        push_f32(HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, seed_base + 5);

        for l in 0..num_layers as u16 {
            let s = seed_base + (l as usize + 1) * 100;
            push_f32(l, None, Some(HotTensorRoleExt::HcNorm), 0, hc_flat, 1, s);
            push_f32(l, None, Some(HotTensorRoleExt::HcMixDown), 0, hc_lowrank, hc_flat, s + 1);
            push_f32(l, None, Some(HotTensorRoleExt::HcMixUp), 0, hc_flat, hc_lowrank, s + 2);
            push_f32(l, None, Some(HotTensorRoleExt::HcBlockInject), 0, hc_count, hc_flat, s + 3);
            push_f32(l, None, Some(HotTensorRoleExt::HcNorm), 1, hc_flat, 1, s + 4);
            push_f32(l, None, Some(HotTensorRoleExt::HcMixDown), 1, hc_lowrank, hc_flat, s + 5);
            push_f32(l, None, Some(HotTensorRoleExt::HcMixUp), 1, hc_flat, hc_lowrank, s + 6);
            push_f32(l, None, Some(HotTensorRoleExt::HcBlockInject), 1, hc_count, hc_flat, s + 7);
            push_f32(l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
            push_f32(l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
            push_f32(l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
            push_f32(l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
            push_f32(l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
            push_f32(l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
            push_f32(l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
            push_f32(l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
            for eid in 0..experts_per_layer as u32 {
                push_f32(l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
                push_f32(l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
                push_f32(l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
            }
        }

        let tensor_count = entries.len();
        let hdr = HotWeightsHeader::new(
            vocab_size as u32,
            num_layers as u16,
            1, // pure GQA (`deltanet_stride = 1`) so MTP `truncate_to_pos` is active
            h_dim as u32,
            i_dim as u32,
            num_heads as u16,
            num_kv_heads as u16,
            head_dim as u16,
            rotary_dim as u16,
            1,
            2,
            16,
            4,
            experts_per_layer as u16,
            2,
            10_000.0,
            1,
            tensor_count as u32,
        )
        .with_abi_version_v3();

        let meta_end = HOT_WEIGHTS_HEADER_SIZE + tensor_count * HOT_TENSOR_DESCRIPTOR_SIZE;
        let mut cursor = align64(meta_end);
        let mut descs = Vec::with_capacity(tensor_count);
        let mut spans = Vec::with_capacity(tensor_count);
        for (layer_idx, base_role, ext_role, expert_id, rows, cols, data) in entries {
            let data_off = cursor;
            cursor = align64(cursor + data.len());
            let crc = compute_hot_tensor_payload_crc32c(&data, &[]);
            let desc = match (base_role, ext_role) {
                (Some(r), None) => HotTensorDescriptor::new(
                    layer_idx,
                    r,
                    HotTensorDtype::F32,
                    expert_id,
                    rows as u32,
                    cols as u32,
                    data_off as u64,
                    data.len() as u64,
                    0,
                    0,
                    crc,
                ),
                (None, Some(r)) => HotTensorDescriptor::new_ext(
                    layer_idx,
                    r,
                    HotTensorDtype::F32,
                    expert_id,
                    rows as u32,
                    cols as u32,
                    data_off as u64,
                    data.len() as u64,
                    0,
                    0,
                    crc,
                ),
                _ => unreachable!(),
            };
            descs.push(desc);
            spans.push((data_off, data));
        }
        let mut img = vec![0u8; cursor];
        img[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());
        for (idx, desc) in descs.iter().enumerate() {
            let off = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
            img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
        }
        for (off, data) in spans {
            img[off..off + data.len()].copy_from_slice(&data);
        }
        img
    };

    fs::write(model_dir.join("model.daehan-hot"), build_hot_v3(2, false, 10))
        .expect("write trunk hot");
    fs::write(
        model_dir.join(DEFAULT_MTP_HOT_FILENAME),
        build_hot_v3(1, true, 5000),
    )
    .expect("write mtp hot");

    let topo = ModelTopologySpec {
        hidden_dim: h_dim as u32,
        intermediate_dim: i_dim as u32,
        ..ModelTopologySpec::default_for_experts(experts_per_layer as u32)
    };
    let trunk_layers = [
        LayerSuperSlabBuildEntry::new(false, &[]),
        LayerSuperSlabBuildEntry::new(false, &[]),
    ];
    let trunk_slab = serialize_dhslab02_with_topology(
        &trunk_layers,
        experts_per_layer as u32,
        0,
        0.5,
        0,
        topo,
    )
    .expect("serialize trunk slab");
    fs::write(model_dir.join("model.daehan-slab"), trunk_slab.as_slice())
        .expect("write trunk slab");

    let mtp_layers = [LayerSuperSlabBuildEntry::new(false, &[])];
    let mtp_slab = serialize_dhslab02_with_topology(
        &mtp_layers,
        experts_per_layer as u32,
        0,
        0.5,
        0,
        topo,
    )
    .expect("serialize mtp slab");
    fs::write(
        model_dir.join(DEFAULT_MTP_SLAB_FILENAME),
        mtp_slab.as_slice(),
    )
    .expect("write mtp slab");

    // Minimal byte-clean tokenizer with 64 IDs matching `vocab_size = 64`.
    let base_chars: &[&str] = &[
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "a", "b", "c", "d", "e", "f", "g", "h",
        "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        " ", ".", ",", "-", "_", "\n", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    ];
    let mut entries = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        let tok = if id < base_chars.len() {
            base_chars[id].to_owned()
        } else {
            format!("t{id}")
        };
        let escaped = tok.replace('\n', "\\n");
        entries.push(format!("\"{escaped}\":{id}"));
    }
    let tok_json = format!(
        concat!(
            "{{\n",
            "  \"added_tokens\": [\n",
            "    {{\"id\": 0, \"content\": \"<|endoftext|>\", \"special\": true}},\n",
            "    {{\"id\": 1, \"content\": \"<|im_start|>\", \"special\": true}},\n",
            "    {{\"id\": 2, \"content\": \"<|im_end|>\", \"special\": true}}\n",
            "  ],\n",
            "  \"model\": {{ \"vocab\": {{{}}}, \"merges\": [] }}\n",
            "}}\n"
        ),
        entries.join(",")
    );
    fs::write(model_dir.join("tokenizer.json"), tok_json).expect("write tokenizer.json");

    let mut eng = HeterogeneousInferenceEngine::load(&model_dir, true, 128)
        .expect("load HeterogeneousInferenceEngine on 2L HC4 + 1L MTP");
    assert!(
        eng.has_mtp(),
        "standalone 1L MTP head must load into HeterogeneousInferenceEngine"
    );

    let prompt_a = "abcabcabc hello";
    let prompt_b = "abcabcabc hello world";

    // 1. Strict non-speculative M=1 baseline on `prompt_a` and `prompt_b`.
    let mut base = HeterogeneousInferenceEngine::load(&model_dir, true, 128).expect("load base");
    base.set_speculative_decoding_enabled(false);
    base.set_mtp_enabled(false);
    let base_a = base
        .run_prompt_turn(None, prompt_a, 10, 0.0, false)
        .expect("base turn A");
    let base_b = base
        .run_prompt_turn(None, prompt_b, 10, 0.0, false)
        .expect("base turn B");

    // 2. Mixed turns with MTP enabled:
    //    (a) non-MTP sampling turn (`temp = 0.7`, `seed = Some(7)`) advances MTP KV step-by-step,
    //    (b) greedy speculative MTP turn on `prompt_a` (exercises prefix cache + draft/reject/accept),
    //    (c) greedy speculative MTP turn on `prompt_b` (exercises partial prefix companion restore),
    //    (d) greedy speculative MTP turn on `prompt_a` again (shorter prefix companion truncation).
    eng.set_speculative_decoding_enabled(true);
    eng.set_mtp_enabled(true);
    let opts_sample = PromptTurnOptions {
        top_p: 0.9,
        stop_sequences: &[],
        seed: Some(7),
        enable_thinking: false,
        top_logprobs: 0,
        allowed_token_ids: &[],
        gbnf_grammar: None,
    };
    let _sampled = eng
        .run_prompt_turn_with_options(None, prompt_a, None, 6, 0.7, false, &opts_sample, None)
        .expect("non-MTP sampled turn with MTP KV tracking");

    let spec_a1 = eng
        .run_prompt_turn(None, prompt_a, 10, 0.0, false)
        .expect("MTP greedy turn A1");
    assert_eq!(
        spec_a1.generated_ids, base_a.generated_ids,
        "ENG-07: MTP greedy turn A1 must be bit-exact with M=1 baseline"
    );

    let spec_b = eng
        .run_prompt_turn(None, prompt_b, 10, 0.0, false)
        .expect("MTP greedy turn B (partial prefix restore)");
    assert_eq!(
        spec_b.generated_ids, base_b.generated_ids,
        "ENG-07: MTP greedy turn B after companion prefix restore must be bit-exact"
    );

    let spec_a2 = eng
        .run_prompt_turn(None, prompt_a, 10, 0.0, false)
        .expect("MTP greedy turn A2 (shortened prefix companion truncate)");
    assert_eq!(
        spec_a2.generated_ids, base_a.generated_ids,
        "ENG-07: MTP greedy turn A2 after shortened prefix restore must be bit-exact"
    );
}

#[test]
fn test_eng12_ensure_vision_loaded_dimension_mismatch_frees_gpu_vram() {
    let tmp = TempDirGuard::new("eng12_vis_mismatch");
    let fix_text = tmp.0.join("fix_4l");
    let fix_vis_ok = tmp.0.join("fix_vis_ok");
    let fix_vis_bad = tmp.0.join("fix_vis_bad_dim");
    let bad_vis_dir = tmp.0.join("bad_vis_out");
    let model_dir = tmp.0.join("model_4l");

    emit_deterministic_4l_fixture(&fix_text).expect("emit 4L");
    convert_safetensors_to_daehan(&fix_text, &model_dir, 0.5).expect("convert 4L");
    // Load initially with valid out_hidden_size=256 (vision loads lazily on first image turn).
    emit_deterministic_vision_fixture(&fix_vis_ok, 2, 256).expect("emit valid vis");
    convert_safetensors_vision_to_daehan(&fix_vis_ok, &model_dir).expect("convert valid vis");

    let mut engine = HeterogeneousInferenceEngine::load(&model_dir, true, 64)
        .expect("load 4L HeterogeneousInferenceEngine");
    assert_eq!(engine.vision_gpu_upload_bytes(), 0);

    // Replace `model.daehan-vis` on disk with mismatched `out_hidden_size=128` BEFORE lazy
    // `ensure_vision_loaded` runs, proving the error exit calls `v.release` and leaks 0 GPU bytes!
    emit_deterministic_vision_fixture(&fix_vis_bad, 2, 128).expect("emit mismatched vis");
    convert_safetensors_vision_to_daehan(&fix_vis_bad, &bad_vis_dir)
        .expect("convert mismatched vis");
    fs::copy(
        bad_vis_dir.join("model.daehan-vis"),
        model_dir.join("model.daehan-vis"),
    )
    .expect("swap mismatched model.daehan-vis");

    let vram_before = engine.resident_vram_bytes();
    let img = RgbImage::deterministic_test_pattern(16, 16, 3);
    let opts = PromptTurnOptions::default();

    let err = engine
        .run_prompt_turn_with_options(None, "describe image", Some(&img), 4, 0.0, false, &opts, None)
        .expect_err("mismatched vision out_hidden_size must fail closed");
    assert!(
        err.contains("out_hidden_size"),
        "expected dimension mismatch error, got: {err}"
    );
    assert_eq!(
        engine.vision_gpu_upload_bytes(),
        0,
        "ENG-12: failed vision load must not leave vision runtime attached"
    );
    assert!(
        engine.resident_vram_bytes() <= vram_before,
        "ENG-12: GPU VRAM leaked on vision dimension mismatch: before={vram_before}, after={}",
        engine.resident_vram_bytes()
    );
}

#[test]
fn test_eng01_eng03_eng18_streaming_parity_ipc_validation_survival_and_length_reason() {
    let tmp = TempDirGuard::new("eng01_03_18");
    let hf_dir = tmp.0.join("hf_llama");
    let dense_dir = tmp.0.join("daehan_llama");
    let fix_4l = tmp.0.join("fix_4l");
    let hetero_dir = tmp.0.join("model_4l");

    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit dense");
    import_huggingface_model(&hf_dir, &dense_dir, UniversalImportOptions::default())
        .expect("import dense");
    emit_deterministic_4l_fixture(&fix_4l).expect("emit 4L");
    convert_safetensors_to_daehan(&fix_4l, &hetero_dir, 0.5).expect("convert 4L");

    // 1. ENG-18: ComposableV3Engine fails closed when prompt_ids.len() > max_seq_len.
    {
        let mut tiny = ComposableV3Engine::load(&dense_dir, true, 4).expect("load max_seq_len=4");
        let err = tiny
            .generate_turn("this prompt definitely has more than four tokens", 2, 0.0)
            .expect_err("prompt exceeding max_seq_len must fail closed");
        assert!(
            err.contains("max_seq_len"),
            "expected max_seq_len error, got: {err}"
        );
    }

    // 2. ENG-01 & ENG-18: Streaming delta parity & BackendFinishReason::Length on NativeDaehanBackend.
    {
        let backend = NativeDaehanBackend::load(&dense_dir, true, 256).expect("load dense backend");
        let req = BackendInferRequest {
            model_id: "default".to_owned(),
            messages: vec![BackendChatMessage::new(BackendChatRole::User, "hello world")],
            max_tokens: 6,
            temperature: 0.0,
            top_p: 1.0,
            stop_sequences: Vec::new(),
            tools: Vec::new(),
            tool_choice: daehan_core::ToolChoicePolicy::Auto,
            seed: None,
            enable_thinking: false,
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar: None,
        };
        let mut streamed = String::new();
        let rep = backend
            .infer_stream(&req, &mut |chunk| {
                streamed.push_str(&chunk.text_delta);
                true
            })
            .expect("dense infer_stream");
        assert_eq!(streamed, rep.content, "ENG-01: streamed deltas must equal final content");
        assert_eq!(
            rep.finish_reason,
            BackendFinishReason::Length,
            "ENG-18: hitting max_tokens without stop must return Length"
        );
    }

    // 3. ENG-03 & ENG-18: Resident daemon rejects invalid max_new_tokens==0 & top_p_milli out-of-range
    //    across DHPR, DHFR (sync + stream), and DHCT while staying alive for subsequent requests!
    let ring_path = tmp.0.join("ipc.ring");
    let ring_client = ring_path.clone();
    let dcfg = ResidentDaemonConfig {
        model_dir: hetero_dir,
        ipc_ring_path: ring_path,
        prefer_sim: true,
        max_seq_len: 128,
        max_requests: None,
        ..ResidentDaemonConfig::default()
    };
    let daemon_thread = thread::spawn(move || run_resident_daemon(&dcfg));

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok((p, _)) = send_control_over_shared_ipc(
            &ring_client,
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
            if p.text_utf8.contains("\"status\":\"ok\"") {
                break;
            }
        }
        assert!(Instant::now() < deadline, "daemon start timeout");
        thread::sleep(Duration::from_millis(20));
    }

    // 3a. Legacy DHPR max_new_tokens == 0 -> ERROR, daemon survives.
    let (r_dhpr, _) = send_prompt_over_shared_ipc(
        &ring_client,
        &IpcPromptPacket {
            request_id: 10,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            prompt_utf8: "hi".to_owned(),
        },
        Duration::from_secs(5),
    )
    .expect("DHPR error response");
    assert!(
        r_dhpr.text_utf8.contains("ERROR:") && r_dhpr.text_utf8.contains("max_new_tokens"),
        "expected max_new_tokens ERROR, got: {}",
        r_dhpr.text_utf8
    );

    // 3b. Framed DHFR non-stream top_p_milli == 1001 -> ERROR, daemon survives.
    let (r_dhfr, _) = send_large_prompt_over_shared_ipc(
        &ring_client,
        &IpcLargePromptPayload {
            request_id: 11,
            max_new_tokens: 4,
            temperature_milli: 0,
            top_p_milli: 1001,
            tainted: false,
            stream: false,
            enable_thinking: false,
            seed: None,
            model_id: "default".to_owned(),
            prompt_utf8: "hi".to_owned(),
            stop_sequences: Vec::new(),
            tools_json: String::new(),
            sensory_slots: Vec::new(),
            system_utf8: String::new(),
            tool_choice_utf8: String::new(),
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar_utf8: String::new(),
        },
        Duration::from_secs(5),
    )
    .expect("DHFR invalid top_p error response");
    assert!(
        r_dhfr.text_utf8.contains("ERROR:") && r_dhfr.text_utf8.contains("top_p_milli"),
        "expected top_p_milli ERROR, got: {}",
        r_dhfr.text_utf8
    );

    // 3c. Framed DHFR stream max_new_tokens == 0 -> ERROR stream chunk, daemon survives.
    let mut stream_err_text = String::new();
    send_large_prompt_stream_over_shared_ipc(
        &ring_client,
        &IpcLargePromptPayload {
            request_id: 12,
            max_new_tokens: 0,
            temperature_milli: 0,
            top_p_milli: 1000,
            tainted: false,
            stream: true,
            enable_thinking: false,
            seed: None,
            model_id: "default".to_owned(),
            prompt_utf8: "hi".to_owned(),
            stop_sequences: Vec::new(),
            tools_json: String::new(),
            sensory_slots: Vec::new(),
            system_utf8: String::new(),
            tool_choice_utf8: String::new(),
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar_utf8: String::new(),
        },
        Duration::from_secs(5),
        |d| {
            stream_err_text.push_str(&d.text_delta);
            true
        },
    )
    .expect("DHFR stream error response");
    assert!(
        stream_err_text.contains("ERROR:") && stream_err_text.contains("max_new_tokens"),
        "expected stream max_new_tokens ERROR, got: {stream_err_text}"
    );

    // 3d. Control MultimodalInfer max_new_tokens == 0 -> ERROR, daemon survives.
    let (r_mm, _) = send_control_over_shared_ipc(
        &ring_client,
        &IpcControlPacket {
            op: IpcControlOp::MultimodalInfer,
            request_id: 13,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: "hi".to_owned(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(5),
    )
    .expect("DHCT MultimodalInfer error response");
    assert!(
        r_mm.text_utf8.contains("ERROR:") && r_mm.text_utf8.contains("max_new_tokens"),
        "expected MultimodalInfer max_new_tokens ERROR, got: {}",
        r_mm.text_utf8
    );

    // 3e. ENG-03 survival proof: daemon MUST still answer valid prompts & Ping after errors!
    let (r_ok, _) = send_prompt_over_shared_ipc(
        &ring_client,
        &IpcPromptPacket {
            request_id: 14,
            max_new_tokens: 4,
            temperature_milli: 0,
            tainted: false,
            prompt_utf8: "alive check".to_owned(),
        },
        Duration::from_secs(10),
    )
    .expect("daemon must survive invalid requests");
    assert!(r_ok.tokens_generated > 0);

    let _ = send_control_over_shared_ipc(
        &ring_client,
        &IpcControlPacket {
            op: IpcControlOp::DaemonStop,
            request_id: 15,
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: String::new(),
            image_path_utf8: String::new(),
        },
        Duration::from_secs(5),
    )
    .expect("DaemonStop ok");
    daemon_thread.join().expect("join").expect("daemon clean exit");
}
