// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2 integration tests for Wave 1A (`M02`, `M03`, `X04`, `X05`):
//! universal `NeuralGraphSpec`, 17-family `FamilyRegistry`, `PlannerGeometry`,
//! `UniversalTokenizer`, `TensorLayoutTag`, `pack12`, and `4096 B` sector alignment.

use daehan_contract::{
    align_payload_offset_for_abi, bytes_for_elements, pack12, residency_bitmap_words, unpack12,
    validate_raw_tensor_layout, validate_tensor_layout, ChannelMixerKind, ChatDialect,
    LayoutMismatchError, ResidualBusKind, RouterScoringKind, SequenceMixerKind, SparseTableKind,
    TensorLayoutTag, DAEHAN_HOT_ABI_VERSION, DAEHAN_HOT_ABI_VERSION_V3, DAEHAN_HOT_ABI_VERSION_V4,
    HOT_PAYLOAD_ALIGN_V4_SECTOR,
};
use daehan_core::{
    format_chat_prompt, FamilyRegistry, PlannerGeometry, SentencePieceUnigramCodec, TableBpeCodec,
    TokenizerCodec, UniversalTokenizer, UniversalTokenizerKind,
};

#[test]
fn test_family_registry_all_17_families_and_planner_geometry() {
    // 1. qwen4_moe (nested text_config + vision_config + HC4 + QSA + DeltaNet + PLE + MTP)
    let qwen4_json = r#"{
        "model_type": "qwen4_moe",
        "vision_config": {"depth": 27},
        "text_config": {
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 8,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "qsa_indexer_budget": 2048,
            "qsa_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_indices": [1],
            "num_nextn_predict_layers": 1,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }
    }"#;
    let (q4, q4_geom) =
        PlannerGeometry::compute_from_hf_config_json(qwen4_json, 262_144, 128, 2).expect("q4 geom");
    assert!(q4.has_vision);
    assert!(q4.has_mtp);
    assert_eq!(q4.chat_dialect, ChatDialect::QwenXmlTools);
    assert_eq!(
        q4.residual_bus,
        ResidualBusKind::HyperConnections {
            streams: 4,
            lowrank: 256
        }
    );
    assert!(q4.layers[1].has_ple_or_engram);
    assert!(matches!(
        q4.layers[0].sequence_mixer,
        SequenceMixerKind::GatedDeltaNet { .. }
    ));
    assert!(matches!(
        q4.layers[3].sequence_mixer,
        SequenceMixerKind::SparseIndexedGqa { budget: 2048, .. }
    ));
    let q4_geom_128 = PlannerGeometry::compute(&q4, 128, 128, 2).expect("q4 geom 128");
    assert_eq!(q4_geom.workspace_bytes, q4_geom_128.workspace_bytes);
    assert_eq!(q4_geom.fixed_state_bytes, q4_geom_128.fixed_state_bytes);

    // 2. qwen4_exp with explicit layer_types
    let qwen4_exp = r#"{
        "model_type": "qwen4_exp",
        "hidden_size": 2048,
        "num_hidden_layers": 2,
        "vocab_size": 151936,
        "max_position_embeddings": 131072,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "layer_types": ["linear_attention", "full_attention"],
        "num_experts": 64,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 512
    }"#;
    let q4e = FamilyRegistry::resolve_from_hf_config_json(qwen4_exp).expect("qwen4_exp");
    assert_eq!(q4e.family_id, "qwen4_exp");
    assert!(matches!(q4e.layers[0].sequence_mixer, SequenceMixerKind::GatedDeltaNet { .. }));
    assert!(matches!(q4e.layers[1].sequence_mixer, SequenceMixerKind::FullGqa { .. }));

    // 3. qwen3_5_moe
    let q35 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "qwen3_5_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512
        }"#,
    )
    .expect("qwen3_5_moe");
    assert_eq!(residency_bitmap_words(q35.layers.len(), q35.max_experts_per_layer()), 16);

    // 4. qwen3_moe & 5. qwen3
    let q3_moe = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": 151936,
            "max_position_embeddings": 32768,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 768
        }"#,
    )
    .expect("qwen3_moe");
    assert_eq!(q3_moe.chat_dialect, ChatDialect::ChatMlQwen);

    let q3_dense = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "qwen3",
            "hidden_size": 2560,
            "num_hidden_layers": 4,
            "vocab_size": 151936,
            "max_position_embeddings": 40960,
            "num_attention_heads": 20,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 9728
        }"#,
    )
    .expect("qwen3");
    assert!(PlannerGeometry::compute(&q3_dense, 4096, 128, 2).expect("g").is_dense);

    // 6. llama & 7. llama4
    let llama = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "vocab_size": 128256,
            "max_position_embeddings": 131072,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336
        }"#,
    )
    .expect("llama");
    assert_eq!(llama.chat_dialect, ChatDialect::Llama3);

    let llama4 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "llama4",
            "vision_config": {"image_size": 336},
            "text_config": {
                "model_type": "llama4_text",
                "hidden_size": 5120,
                "num_hidden_layers": 4,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "num_attention_heads": 40,
                "num_key_value_heads": 8,
                "num_local_experts": 16,
                "num_experts_per_tok": 1,
                "intermediate_size": 8192,
                "shared_expert_intermediate_size": 8192
            }
        }"#,
    )
    .expect("llama4");
    assert!(llama4.has_vision);
    assert!(matches!(
        llama4.layers[0].channel_mixer,
        ChannelMixerKind::RoutedMoE {
            n_experts: 16,
            scoring: RouterScoringKind::SigmoidGroupNorm,
            ..
        }
    ));

    // 8. gemma2 & 9. gemma3_text (nested text_config + softcap + sliding window)
    let gemma2 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "gemma2",
            "hidden_size": 3584,
            "num_hidden_layers": 4,
            "vocab_size": 256000,
            "max_position_embeddings": 8192,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "intermediate_size": 14336,
            "sliding_window": 4096,
            "attn_logit_softcapping": 50.0
        }"#,
    )
    .expect("gemma2");
    assert_eq!(gemma2.chat_dialect, ChatDialect::Gemma);
    assert_eq!(gemma2.layers[0].softcap, Some(50.0));
    assert!(matches!(gemma2.layers[0].sequence_mixer, SequenceMixerKind::SlidingGqa { window: 4096, .. }));
    assert!(matches!(gemma2.layers[1].sequence_mixer, SequenceMixerKind::FullGqa { .. }));

    let gemma3 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "gemma3",
            "vision_config": {"patch_size": 14},
            "text_config": {
                "model_type": "gemma3_text",
                "hidden_size": 2560,
                "num_hidden_layers": 6,
                "vocab_size": 262208,
                "max_position_embeddings": 131072,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "intermediate_size": 10240,
                "sliding_window": 1024,
                "sliding_window_pattern": 6
            }
        }"#,
    )
    .expect("gemma3_text");
    assert!(gemma3.has_vision);
    assert!(matches!(gemma3.layers[4].sequence_mixer, SequenceMixerKind::SlidingGqa { window: 1024, .. }));
    assert!(matches!(gemma3.layers[5].sequence_mixer, SequenceMixerKind::FullGqa { .. }));

    // 10. mistral
    let mistral = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "mistral",
            "hidden_size": 4096,
            "num_hidden_layers": 4,
            "vocab_size": 32768,
            "max_position_embeddings": 32768,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "sliding_window": 4096
        }"#,
    )
    .expect("mistral");
    assert_eq!(mistral.chat_dialect, ChatDialect::MistralInst);
    let m_4k = PlannerGeometry::compute(&mistral, 4096, 128, 2).expect("m4k");
    let m_64k = PlannerGeometry::compute(&mistral, 65536, 128, 2).expect("m64k");
    assert_eq!(m_4k.context_state_bytes, m_64k.context_state_bytes);

    // 11. deepseek_v3 & 12. deepseek_v4 (MLA + first_k_dense_replace + engram)
    let ds3 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "deepseek_v3",
            "hidden_size": 7168,
            "num_hidden_layers": 6,
            "vocab_size": 129280,
            "max_position_embeddings": 163840,
            "num_attention_heads": 128,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 3,
            "num_nextn_predict_layers": 1
        }"#,
    )
    .expect("deepseek_v3");
    assert_eq!(ds3.chat_dialect, ChatDialect::DeepSeekDsml);
    assert!(ds3.has_mtp);
    assert!(matches!(ds3.layers[0].sequence_mixer, SequenceMixerKind::MlaAbsorbedLatent { kv_lora: 512, .. }));
    assert!(matches!(ds3.layers[2].channel_mixer, ChannelMixerKind::DenseAsSharedExpert { intermediate: 18432 }));
    assert!(matches!(ds3.layers[3].channel_mixer, ChannelMixerKind::RoutedMoE { n_experts: 256, .. }));

    let ds4 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "deepseek_v4",
            "hidden_size": 7168,
            "num_hidden_layers": 4,
            "vocab_size": 129280,
            "max_position_embeddings": 262144,
            "num_attention_heads": 128,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 512,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 1,
            "engram_layer_indices": [1, 3]
        }"#,
    )
    .expect("deepseek_v4");
    assert!(ds4.layers[1].has_ple_or_engram);
    assert!(ds4.layers[3].has_ple_or_engram);
    assert_eq!(residency_bitmap_words(ds4.layers.len(), ds4.max_experts_per_layer()), 32);

    // 13. kimi_k3 (KDA + MLA hybrid)
    let kimi = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "kimi_k3",
            "hidden_size": 4096,
            "num_hidden_layers": 4,
            "vocab_size": 163840,
            "max_position_embeddings": 262144,
            "num_attention_heads": 32,
            "full_attention_interval": 4,
            "kda_num_heads": 32,
            "kda_head_dim": 128,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048
        }"#,
    )
    .expect("kimi_k3");
    assert!(matches!(kimi.layers[0].sequence_mixer, SequenceMixerKind::KdaLinearAttn { .. }));
    assert!(matches!(kimi.layers[3].sequence_mixer, SequenceMixerKind::MlaAbsorbedLatent { .. }));

    // 14. glm5_next, 15. olmoe, 16. lfm3 (ShortGatedConv + FullGqa), 17. inkling (LoopPass)
    let glm5 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "glm5_next",
            "hidden_size": 4096,
            "num_hidden_layers": 4,
            "vocab_size": 151552,
            "max_position_embeddings": 131072,
            "num_attention_heads": 32,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1536
        }"#,
    )
    .expect("glm5_next");
    assert!(matches!(glm5.layers[0].sequence_mixer, SequenceMixerKind::MlaAbsorbedLatent { .. }));

    let olmoe = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "olmoe",
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "vocab_size": 50304,
            "max_position_embeddings": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "num_experts": 64,
            "num_experts_per_tok": 8,
            "intermediate_size": 1024
        }"#,
    )
    .expect("olmoe");
    assert_eq!(olmoe.max_experts_per_layer(), 64);

    let lfm3 = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "lfm3",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": 65536,
            "max_position_embeddings": 32768,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "full_attention_interval": 4,
            "conv_taps": 3,
            "intermediate_size": 6144
        }"#,
    )
    .expect("lfm3");
    assert!(matches!(lfm3.layers[0].sequence_mixer, SequenceMixerKind::ShortGatedConv { taps: 3, .. }));
    assert!(matches!(lfm3.layers[3].sequence_mixer, SequenceMixerKind::FullGqa { .. }));

    let inkling = FamilyRegistry::resolve_from_hf_config_json(
        r#"{
            "model_type": "inkling",
            "hidden_size": 1024,
            "num_hidden_layers": 8,
            "vocab_size": 65536,
            "max_position_embeddings": 32768,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "intermediate_size": 4096,
            "loop_start_layer": 2,
            "loop_end_layer": 5,
            "loop_passes": 4
        }"#,
    )
    .expect("inkling");
    assert_eq!(
        inkling.residual_bus,
        ResidualBusKind::LoopPass {
            start: 2,
            end: 5,
            passes: 4
        }
    );
}

#[test]
fn test_family_registry_fail_closed_on_missing_or_invalid_dimensions() {
    // Missing hidden_size -> MUST fail closed (never invent Qwen4 defaults!)
    assert!(FamilyRegistry::resolve_from_hf_config_json(
        r#"{"model_type": "qwen4_moe", "num_hidden_layers": 40, "vocab_size": 248320}"#
    )
    .is_err());

    // Unknown model_type -> fail closed
    assert!(FamilyRegistry::resolve_from_hf_config_json(
        r#"{"model_type": "alien_transformer_9000", "hidden_size": 1024, "num_hidden_layers": 4, "vocab_size": 32000, "max_position_embeddings": 4096, "num_attention_heads": 8, "intermediate_size": 2048}"#
    )
    .is_err());

    // Zero hidden_size / zero vocab_size / negative rms_norm_eps -> fail closed
    assert!(FamilyRegistry::resolve_from_hf_config_json(
        r#"{"model_type": "llama", "hidden_size": 0, "num_hidden_layers": 4, "vocab_size": 32000, "max_position_embeddings": 4096, "num_attention_heads": 8, "intermediate_size": 2048}"#
    )
    .is_err());
    assert!(FamilyRegistry::resolve_from_hf_config_json(
        r#"{"model_type": "llama", "hidden_size": 1024, "num_hidden_layers": 4, "vocab_size": 32000, "max_position_embeddings": 4096, "num_attention_heads": 8, "intermediate_size": 2048, "rms_norm_eps": -1e-6}"#
    )
    .is_err());

    // Mismatched layer_types length -> fail closed
    assert!(FamilyRegistry::resolve_from_hf_config_json(
        r#"{"model_type": "llama", "hidden_size": 1024, "num_hidden_layers": 4, "vocab_size": 32000, "max_position_embeddings": 4096, "num_attention_heads": 8, "intermediate_size": 2048, "layer_types": ["full_attention"]}"#
    )
    .is_err());
}

#[test]
fn test_format_chat_prompt_all_7_dialects() {
    let history = [("user", "ping"), ("assistant", "pong"), ("tool", "ok=1")];
    let all = [
        ChatDialect::ChatMlQwen,
        ChatDialect::QwenXmlTools,
        ChatDialect::Llama3,
        ChatDialect::Gemma,
        ChatDialect::MistralInst,
        ChatDialect::DeepSeekDsml,
        ChatDialect::Raw,
    ];
    for dialect in all {
        let p_fast = format_chat_prompt(dialect, Some("sys"), &history, "next?", false);
        let p_think = format_chat_prompt(dialect, Some("sys"), &history, "next?", true);
        assert!(p_fast.contains("sys"));
        assert!(p_fast.contains("next?"));
        assert!(p_think.contains("next?"));
        if dialect != ChatDialect::Raw {
            assert!(p_think.contains("<think>\n"));
        }
    }
    let xml = format_chat_prompt(ChatDialect::QwenXmlTools, None, &history, "go", false);
    assert!(xml.contains("<tool_response>\nok=1\n</tool_response>"));
    let ds = format_chat_prompt(ChatDialect::DeepSeekDsml, None, &history, "go", false);
    assert!(ds.contains("<｜DSML｜function_response>ok=1</｜DSML｜function_response>"));
    let l3 = format_chat_prompt(ChatDialect::Llama3, Some("s"), &[], "hi", false);
    assert!(l3.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>"));
    let gm = format_chat_prompt(ChatDialect::Gemma, Some("s"), &[], "hi", false);
    assert!(gm.contains("<start_of_turn>user\ns\n\nhi<end_of_turn>\n<start_of_turn>model\n"));
    let ms = format_chat_prompt(ChatDialect::MistralInst, Some("s"), &[], "hi", false);
    assert_eq!(ms, "<s>[INST] s\n\nhi [/INST]");
}

#[test]
fn test_m02_m03_and_universal_tokenizer_cross_crate_contracts() {
    // M02: 4096 B v4 alignment + TensorLayoutTag + pack12 round-trip
    assert_eq!(HOT_PAYLOAD_ALIGN_V4_SECTOR, 4096);
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION, 1), Some(64));
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION_V3, 65), Some(128));
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION_V4, 65), Some(4096));
    assert_eq!(bytes_for_elements(TensorLayoutTag::Pack12Bf16Hi, 100), Ok(150));
    assert!(matches!(
        validate_tensor_layout(TensorLayoutTag::Q4K, TensorLayoutTag::Iq4Xs, "w"),
        Err(LayoutMismatchError::LayoutUnsupported { .. })
    ));
    assert!(matches!(
        validate_raw_tensor_layout(TensorLayoutTag::Q4K, 99, "w"),
        Err(LayoutMismatchError::UnknownLayoutTag { raw_tag: 99, .. })
    ));
    let vals = [0x3F80u16, 0xC000, 0x4120, 0x8000];
    assert_eq!(unpack12(&pack12(&vals).expect("p")).expect("u"), vals);

    // M03: SparseTableKind
    assert_ne!(SparseTableKind::HashedNgramPle, SparseTableKind::DeepSeekEngram);

    // X05: All 3 UniversalTokenizer backends (ByteLevelBpe, SentencePieceUnigram, TableBpe)
    let bpe_json = r#"{
        "model": {
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2},
            "merges": ["a b"]
        }
    }"#;
    let bpe = UniversalTokenizer::ByteLevelBpe(
        TokenizerCodec::from_tokenizer_json(bpe_json).expect("bpe"),
    );
    assert_eq!(bpe.kind(), UniversalTokenizerKind::ByteLevelBpe);
    assert_eq!(bpe.decode(&bpe.encode("ab")).expect("bpe dec"), "ab");

    let sp = UniversalTokenizer::SentencePieceUnigram(
        SentencePieceUnigramCodec::from_pieces(
            vec![
                ("<unk>".to_owned(), 0.0),
                ("\u{2581}daehan".to_owned(), -0.5),
            ],
            0,
            true,
        )
        .expect("sp"),
    );
    assert_eq!(sp.kind(), UniversalTokenizerKind::SentencePieceUnigram);
    assert_eq!(sp.decode(&sp.encode("daehan")).expect("sp dec"), "daehan");

    let tb = UniversalTokenizer::TableBpe(
        TableBpeCodec::from_rank_table(
            vec![(b"x".to_vec(), 0), (b"y".to_vec(), 1), (b"xy".to_vec(), 2)],
            vec![],
        )
        .expect("tb"),
    );
    assert_eq!(tb.kind(), UniversalTokenizerKind::TableBpe);
    assert_eq!(tb.encode("xy"), vec![2]);
    assert_eq!(tb.decode(&[2]).expect("tb dec"), "xy");
}

#[test]
fn resolve_nested_qwen4_moe_text_and_qwen4_exp_text_aliases() {
    let cfg_json = r#"{
        "model_type": "qwen4_moe",
        "vision_config": {"hidden_size": 1152},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "vocab_size": 248320,
            "max_position_embeddings": 32768,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "full_attention_interval": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }
    }"#;
    let spec = FamilyRegistry::resolve_from_hf_config_json(cfg_json)
        .expect("nested text_config.model_type = qwen4_moe_text must resolve");
    assert_eq!(spec.family_id, "qwen4_moe");
    assert_eq!(spec.model_type, "qwen4_moe_text");
    assert_eq!(spec.chat_dialect, ChatDialect::QwenXmlTools);
    assert!(spec.has_vision);

    let exp_json = cfg_json.replace("qwen4_moe_text", "qwen4_exp_text");
    let exp_spec = FamilyRegistry::resolve_from_hf_config_json(&exp_json)
        .expect("nested text_config.model_type = qwen4_exp_text must resolve");
    assert_eq!(exp_spec.family_id, "qwen4_exp");
    assert_eq!(exp_spec.model_type, "qwen4_exp_text");
}
