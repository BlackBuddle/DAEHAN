// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2-Spine 6-Family Universal Conformance Suite (`X04`, `X05`, `M02`, `M03`):
//! 1. `Qwen4-Hybrid-HC4-PLE` (`3:1` DeltaNet + QSA + `HC4` + generalized `M03` `8x64` `DHPLE001`)
//! 2. `Llama3-Dense-GQA` (unified `DenseAsSharedExpert` + `FullGqa`)
//! 3. `Gemma2-Sliding-Softcap` (`SlidingGqa { window, sink_tokens }` + softcap + `GeGLU`)
//! 4. `DeepSeek-MLA-MoE` (`MlaAbsorbedLatent` + `SigmoidGroupNorm` MoE)
//! 5. `Kimi-KDA-MLA` (`KdaLinearAttn` + `MlaAbsorbedLatent`)
//! 6. `LFM-ShortConv-Loop` (`ShortGatedConv` + `LoopPass`)
//! Plus `Mamba2Ssm`, zero-conversion `models check-header`, fail-closed `LAYOUT_UNSUPPORTED`,
//! and dynamic `48L x 512E` GPU PTX `ResidencyBitmap` fastpath verification.

#[path = "common/conformance_helpers.rs"]
mod helpers;

use std::collections::BTreeMap;
use std::fs;

use daehan_contract::{
    GgmlType, GgufValueType, ResidualBusKind, SequenceMixerKind, TensorLayoutTag,
    PLE_QWEN4_LAYER_MULTIPLIERS, PLE_TOTAL_HEADS,
};
use daehan_core::{
    deltanet_conv1d_silu_step_f32, f32_to_bf16_le, FamilyRegistry, PlannerGeometry,
};
use daehan_cortex_gpu::{
    load_builtin_hot_kernels, AllGpuFastPathFlag, GpuFfnOp, GpuLayerBlockConfig, HotCortexPort,
    KernelArg, KernelLaunchSpec, ResidencyBitmap, SimHotCortex, ALL_GPU_FASTPATH_FLAG_BYTES,
    BUILTIN_CHECK_RESIDENCY_BITMAP_FASTPATH_U32_MODULE_ID, ROUTER_TOPK_RECORD_BYTES,
};
use daehan_slab::{inspect_header_only, write_dhple001_file_generic, DEFAULT_PLE_FILENAME};
use daehand::graph_ops::{matvec_f32_rowmajor, rmsnorm_f32_mode, sigmoid_f32, silu_f32, softplus_f32};
use daehand::graph_ops_ssm::{mamba2_ssm_step_f32, Mamba2SsmState, Mamba2SsmWeights};
use daehand::UnifiedComposableEngine;
use helpers::{
    add_dense_mlp, add_gqa_layer, add_mla_layer, det_ones_plus, det_weights, max_abs_err,
    push_gguf_str, ref_dense_ffn, ref_gqa_step, ref_mla_step, ref_qwen4_hc_ple_step,
    tiny_bpe_tokenizer_json, verify_corrupt_layout_tag_rejected, verify_snapshot_zero_drift,
    write_safetensors_f32, TempDirGuard,
};

#[test]
fn test_family_1_qwen4_hybrid_hc4_ple_m03_8x64() {
    let dir = TempDirGuard::new("qwen4_hc4_ple");
    let (h, inter, vocab) = (16usize, 24usize, 32usize);
    let (nh, nkv, hd) = (2usize, 1usize, 8usize);
    let (dn_kh, dn_vh, dn_hd, conv_k) = (2usize, 4usize, 4usize, 3usize);
    let (hc_c, hc_r) = (4usize, 8usize);
    let (ple_heads, ple_hd) = (8u32, 64u32); // Non-default M03 geometry!
    let cfg = format!(
        r#"{{"model_type":"qwen4_moe","hidden_size":{h},"num_hidden_layers":4,"vocab_size":{vocab},"max_position_embeddings":64,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"full_attention_interval":4,"linear_num_key_heads":{dn_kh},"linear_num_value_heads":{dn_vh},"linear_key_head_dim":{dn_hd},"linear_conv_kernel_dim":{conv_k},"qsa_indexer_budget":16,"qsa_compress_ratio":2,"hc_count":{hc_c},"hc_lowrank":{hc_r},"ple_layer_indices":[1],"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":{inter},"shared_expert_intermediate_size":{inter}}}"#
    );
    fs::write(dir.path().join("config.json"), &cfg).unwrap();
    fs::write(dir.path().join("tokenizer.json"), tiny_bpe_tokenizer_json(vocab)).unwrap();

    let head_primes = [7u64; PLE_TOTAL_HEADS];
    let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
    for (i, slot) in head_offsets.iter_mut().enumerate() {
        *slot = ((i % 8) as u64) * 8;
    }
    let ple_rows: Vec<Vec<f32>> = (0..64)
        .map(|r| det_weights(700 + r, ple_hd as usize, 0.25))
        .collect();
    let ple_hdr = write_dhple001_file_generic(
        &dir.path().join(DEFAULT_PLE_FILENAME), 1, ple_heads, ple_hd, 0, vocab as u32,
        PLE_QWEN4_LAYER_MULTIPLIERS, head_primes, head_offsets, &ple_rows,
    ).expect("write M03 8x64 DHPLE001");
    assert_eq!((ple_hdr.total_heads, ple_hdr.head_dim), (8, 64));

    let mut t = BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), (vec![vocab, h], det_weights(1, vocab * h, 0.2)));
    t.insert("model.norm.weight".into(), (vec![h], det_weights(2, h, 0.05)));
    t.insert("lm_head.weight".into(), (vec![vocab, h], det_weights(3, vocab * h, 0.2)));
    t.insert("model.hc_final.norm.weight".into(), (vec![h], det_weights(4, h, 0.05)));
    t.insert("model.hc_final.down.weight".into(), (vec![hc_r, hc_c * h], det_weights(5, hc_r * hc_c * h, 0.1)));
    t.insert("model.hc_final.up.weight".into(), (vec![hc_c, hc_r], det_weights(6, hc_c * hc_r, 0.1)));
    for l in 0..4usize {
        let lp = format!("model.layers.{l}");
        let s = 100 + l * 40;
        t.insert(format!("{lp}.input_layernorm.weight"), (vec![h], det_weights(s, h, 0.05)));
        t.insert(format!("{lp}.post_attention_layernorm.weight"), (vec![h], det_weights(s + 1, h, 0.05)));
        for sub in ["hc_attn", "hc_ffn"] {
            t.insert(format!("{lp}.{sub}.norm.weight"), (vec![h], det_weights(s + 2, h, 0.05)));
            t.insert(format!("{lp}.{sub}.down.weight"), (vec![hc_r, hc_c * h], det_weights(s + 3, hc_r * hc_c * h, 0.1)));
            t.insert(format!("{lp}.{sub}.up.weight"), (vec![hc_c, hc_r], det_weights(s + 4, hc_c * hc_r, 0.1)));
            t.insert(format!("{lp}.{sub}.inject.weight"), (vec![hc_c, h], det_weights(s + 5, hc_c * h, 0.1)));
        }
        if l < 3 {
            let conv_dim = (2 * dn_kh + dn_vh) * dn_hd;
            let v_dim = dn_vh * dn_hd;
            t.insert(format!("{lp}.linear_attn.in_proj_qkv.weight"), (vec![conv_dim, h], det_weights(s + 6, conv_dim * h, 0.12)));
            t.insert(format!("{lp}.linear_attn.conv1d.weight"), (vec![conv_dim, conv_k], det_weights(s + 7, conv_dim * conv_k, 0.2)));
            t.insert(format!("{lp}.linear_attn.in_proj_z.weight"), (vec![v_dim, h], det_weights(s + 8, v_dim * h, 0.12)));
            t.insert(format!("{lp}.linear_attn.in_proj_b.weight"), (vec![dn_vh, h], det_weights(s + 9, dn_vh * h, 0.12)));
            t.insert(format!("{lp}.linear_attn.in_proj_a.weight"), (vec![dn_vh, h], det_weights(s + 10, dn_vh * h, 0.12)));
            t.insert(format!("{lp}.linear_attn.A_log"), (vec![dn_vh], det_weights(s + 11, dn_vh, 0.2)));
            t.insert(format!("{lp}.linear_attn.dt_bias"), (vec![dn_vh], det_weights(s + 12, dn_vh, 0.1)));
            t.insert(format!("{lp}.linear_attn.norm.weight"), (vec![dn_hd], det_ones_plus(s + 13, dn_hd, 0.05)));
            t.insert(format!("{lp}.linear_attn.out_proj.weight"), (vec![h, v_dim], det_weights(s + 14, h * v_dim, 0.12)));
        } else {
            add_gqa_layer(&mut t, &lp, h, nh, nkv, hd, s + 6);
        }
        if l == 1 {
            t.insert(format!("{lp}.ple.proj.weight"), (vec![h, (ple_heads * ple_hd) as usize], det_weights(s + 15, h * (ple_heads * ple_hd) as usize, 0.05)));
        }
        t.insert(format!("{lp}.mlp.gate.weight"), (vec![4, h], det_weights(s + 16, 4 * h, 0.2)));
        for e in 0..4usize {
            t.insert(format!("{lp}.mlp.experts.{e}.gate_proj.weight"), (vec![inter, h], det_weights(s + 20 + e * 3, inter * h, 0.12)));
            t.insert(format!("{lp}.mlp.experts.{e}.up_proj.weight"), (vec![inter, h], det_weights(s + 21 + e * 3, inter * h, 0.12)));
            t.insert(format!("{lp}.mlp.experts.{e}.down_proj.weight"), (vec![h, inter], det_weights(s + 22 + e * 3, h * inter, 0.12)));
        }
        t.insert(format!("{lp}.mlp.shared_expert.gate_proj.weight"), (vec![inter, h], det_weights(s + 35, inter * h, 0.12)));
        t.insert(format!("{lp}.mlp.shared_expert.up_proj.weight"), (vec![inter, h], det_weights(s + 36, inter * h, 0.12)));
        t.insert(format!("{lp}.mlp.shared_expert.down_proj.weight"), (vec![h, inter], det_weights(s + 37, h * inter, 0.12)));
    }
    write_safetensors_f32(&dir.path().join("model.safetensors"), &t, None);

    let mut eng = UnifiedComposableEngine::load(dir.path(), true, 32).expect("load Qwen4");
    let graph = eng.neural_graph_spec().expect("graph");
    assert_eq!(graph.family_id, "qwen4_moe");
    assert_eq!(graph.residual_bus, ResidualBusKind::HyperConnections { streams: 4, lowrank: 8 });
    assert!(matches!(graph.layers[0].sequence_mixer, SequenceMixerKind::GatedDeltaNet { .. }));
    assert!(matches!(graph.layers[3].sequence_mixer, SequenceMixerKind::SparseIndexedGqa { .. }));
    assert!(graph.layers[1].has_ple_or_engram);
    let geom = eng.planner_geometry().expect("geom");
    assert!(!geom.is_dense && geom.configured_experts == 16);
    assert!(geom.fixed_state_bytes > 0 && geom.context_state_bytes > 0);

    // Verify M03 8x64 PLE read + independent scalar f32 parity across 5 tokens + zero-drift snapshot
    let mut ple_ref = daehan_slab::PleDirectStore::open_read_only(
        &dir.path().join(DEFAULT_PLE_FILENAME), false, 16_384.0, 2048.0, 0.0, Some(32),
    ).unwrap();
    let seq = [3u32, 5, 7, 11, 13];
    let conv_dim = (2 * dn_kh + dn_vh) * dn_hd;
    let mut conv_st = vec![vec![0.0f32; (conv_k - 1) * conv_dim]; 3];
    let mut rec_st = vec![vec![0.0f32; dn_vh * dn_hd * dn_hd]; 3];
    let mut k_ring = vec![0.0f32; 32 * nkv * hd];
    let mut v_ring = vec![0.0f32; 32 * nkv * hd];
    let (mut p1, mut p2) = (0u64, 0u64);
    for (pos, &tok) in seq.iter().enumerate() {
        let mut ple_buf = vec![0.0f32; (ple_heads * ple_hd) as usize];
        ple_ref.lookup_token_ple_generic_into(u64::from(tok), p1, p2, pos, &mut ple_buf).unwrap();
        assert!(ple_buf.iter().any(|&v| v.abs() > 1e-4));
        let got = eng.forward_token_logits(tok, pos).expect("qwen4 step");
        let exp = ref_qwen4_hc_ple_step(tok, pos, &ple_buf, &t, &mut conv_st, &mut rec_st, &mut k_ring, &mut v_ring);
        assert!(max_abs_err(&got, &exp) <= 1e-4, "Qwen4 pos={pos} err={}", max_abs_err(&got, &exp));
        p2 = p1;
        p1 = u64::from(tok);
    }
    verify_snapshot_zero_drift(&mut eng, &seq);
    verify_corrupt_layout_tag_rejected(dir.path());
}

#[test]
fn test_family_2_llama3_dense_gqa() {
    let dir = TempDirGuard::new("llama3_dense");
    let (h, inter, vocab, nh, nkv, hd) = (16, 32, 32, 4, 2, 4);
    let cfg = format!(
        r#"{{"model_type":"llama","hidden_size":{h},"num_hidden_layers":2,"vocab_size":{vocab},"max_position_embeddings":64,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"intermediate_size":{inter}}}"#
    );
    fs::write(dir.path().join("config.json"), &cfg).unwrap();
    fs::write(dir.path().join("tokenizer.json"), tiny_bpe_tokenizer_json(vocab)).unwrap();

    let mut t = BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), (vec![vocab, h], det_weights(10, vocab * h, 0.2)));
    t.insert("model.norm.weight".into(), (vec![h], det_ones_plus(11, h, 0.05)));
    t.insert("lm_head.weight".into(), (vec![vocab, h], det_weights(12, vocab * h, 0.2)));
    for l in 0..2 {
        let lp = format!("model.layers.{l}");
        t.insert(format!("{lp}.input_layernorm.weight"), (vec![h], det_ones_plus(20 + l * 10, h, 0.05)));
        t.insert(format!("{lp}.post_attention_layernorm.weight"), (vec![h], det_ones_plus(21 + l * 10, h, 0.05)));
        add_gqa_layer(&mut t, &lp, h, nh, nkv, hd, 22 + l * 10);
        add_dense_mlp(&mut t, &lp, h, inter, 26 + l * 10);
    }
    write_safetensors_f32(&dir.path().join("model.safetensors"), &t, None);

    let mut eng = UnifiedComposableEngine::load(dir.path(), true, 32).expect("load Llama3");
    let geom = eng.planner_geometry().unwrap();
    assert!(geom.is_dense && geom.configured_experts == 0 && geom.fixed_state_bytes == 0);

    let seq = [2u32, 4, 6, 8, 10];
    let mut k_rings = vec![vec![0.0f32; 32 * nkv * hd]; 2];
    let mut v_rings = vec![vec![0.0f32; 32 * nkv * hd]; 2];
    for (pos, &tok) in seq.iter().enumerate() {
        let got = eng.forward_token_logits(tok, pos).expect("llama step");
        let mut hidden = t["model.embed_tokens.weight"].1[tok as usize * h..(tok as usize + 1) * h].to_vec();
        let mut normed = vec![0.0f32; h];
        for l in 0..2 {
            let lp = format!("model.layers.{l}");
            rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.input_layernorm.weight")].1, 1e-6, false, &mut normed);
            let attn = ref_gqa_step(&normed, &t, &lp, h, nh, nkv, hd, pos, 32, 0, None, &mut k_rings[l], &mut v_rings[l]);
            for i in 0..h { hidden[i] += attn[i]; }
            rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.post_attention_layernorm.weight")].1, 1e-6, false, &mut normed);
            let ffn = ref_dense_ffn(&normed, &t, &lp, h, inter, false);
            for i in 0..h { hidden[i] += ffn[i]; }
        }
        rmsnorm_f32_mode(&hidden, &t["model.norm.weight"].1, 1e-6, false, &mut normed);
        let mut exp = vec![0.0f32; vocab];
        matvec_f32_rowmajor(&t["lm_head.weight"].1, vocab, h, &normed, &mut exp);
        assert!(max_abs_err(&got, &exp) <= 1e-4, "Llama3 pos={pos} err={}", max_abs_err(&got, &exp));
    }
    verify_snapshot_zero_drift(&mut eng, &seq);
    verify_corrupt_layout_tag_rejected(dir.path());
}

#[test]
fn test_family_3_gemma2_sliding_softcap() {
    let dir = TempDirGuard::new("gemma2_sliding");
    let (h, inter, vocab, nh, nkv, hd, win, sink) = (16, 24, 32, 4, 2, 4, 3usize, 1usize);
    let softcap = 30.0f32;
    let cfg = format!(
        r#"{{"model_type":"gemma2","hidden_size":{h},"num_hidden_layers":2,"vocab_size":{vocab},"max_position_embeddings":64,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"intermediate_size":{inter},"sliding_window":{win},"sink_tokens":{sink},"attn_logit_softcapping":{softcap}}}"#
    );
    fs::write(dir.path().join("config.json"), &cfg).unwrap();
    fs::write(dir.path().join("tokenizer.json"), tiny_bpe_tokenizer_json(vocab)).unwrap();

    let mut t = BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), (vec![vocab, h], det_weights(40, vocab * h, 0.25)));
    t.insert("model.norm.weight".into(), (vec![h], det_weights(41, h, 0.05)));
    t.insert("lm_head.weight".into(), (vec![vocab, h], det_weights(42, vocab * h, 0.2)));
    for l in 0..2 {
        let lp = format!("model.layers.{l}");
        t.insert(format!("{lp}.input_layernorm.weight"), (vec![h], det_weights(50 + l * 10, h, 0.05)));
        t.insert(format!("{lp}.post_attention_layernorm.weight"), (vec![h], det_weights(51 + l * 10, h, 0.05)));
        add_gqa_layer(&mut t, &lp, h, nh, nkv, hd, 52 + l * 10);
        add_dense_mlp(&mut t, &lp, h, inter, 56 + l * 10);
    }
    write_safetensors_f32(&dir.path().join("model.safetensors"), &t, None);

    let mut eng = UnifiedComposableEngine::load(dir.path(), true, 32).expect("load Gemma2");
    let spec = eng.neural_graph_spec().unwrap();
    assert!(matches!(spec.layers[0].sequence_mixer, SequenceMixerKind::SlidingGqa { window: 3, sink_tokens: 1, .. }));
    let g_seg = PlannerGeometry::compute(spec, 16, 16, 2).unwrap();
    let g_long = PlannerGeometry::compute(spec, 1024, 16, 2).unwrap();
    assert_eq!(g_seg.workspace_bytes, g_long.workspace_bytes);
    assert!(g_long.is_dense);

    let seq = [1u32, 3, 5, 7, 9, 11];
    let mut k_rings = vec![vec![0.0f32; 32 * nkv * hd]; 2];
    let mut v_rings = vec![vec![0.0f32; 32 * nkv * hd]; 2];
    for (pos, &tok) in seq.iter().enumerate() {
        let got = eng.forward_token_logits(tok, pos).expect("gemma step");
        let mut hidden = t["model.embed_tokens.weight"].1[tok as usize * h..(tok as usize + 1) * h].to_vec();
        let mut normed = vec![0.0f32; h];
        for l in 0..2 {
            let lp = format!("model.layers.{l}");
            let (lw, ls) = if l == 0 { (win, sink) } else { (32, 0) };
            rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.input_layernorm.weight")].1, 1e-6, true, &mut normed);
            let attn = ref_gqa_step(&normed, &t, &lp, h, nh, nkv, hd, pos, lw, ls, Some(softcap), &mut k_rings[l], &mut v_rings[l]);
            for i in 0..h { hidden[i] += attn[i]; }
            rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.post_attention_layernorm.weight")].1, 1e-6, true, &mut normed);
            let ffn = ref_dense_ffn(&normed, &t, &lp, h, inter, true);
            for i in 0..h { hidden[i] += ffn[i]; }
        }
        rmsnorm_f32_mode(&hidden, &t["model.norm.weight"].1, 1e-6, true, &mut normed);
        let mut exp = vec![0.0f32; vocab];
        matvec_f32_rowmajor(&t["lm_head.weight"].1, vocab, h, &normed, &mut exp);
        assert!(max_abs_err(&got, &exp) <= 1e-4, "Gemma2 pos={pos} err={}", max_abs_err(&got, &exp));
    }
    verify_snapshot_zero_drift(&mut eng, &seq);
    verify_corrupt_layout_tag_rejected(dir.path());
}

#[test]
fn test_family_4_deepseek_mla_moe() {
    let dir = TempDirGuard::new("deepseek_mla_moe");
    let (h, inter, vocab) = (16, 20, 32);
    let (nh, q_lora, kv_lora, qk_nope, qk_rope, v_head) = (2, 8, 6, 4, 4, 4);
    let cfg = format!(
        r#"{{"model_type":"deepseek_v3","hidden_size":{h},"num_hidden_layers":1,"vocab_size":{vocab},"max_position_embeddings":64,"num_attention_heads":{nh},"q_lora_rank":{q_lora},"kv_lora_rank":{kv_lora},"qk_nope_head_dim":{qk_nope},"qk_rope_head_dim":{qk_rope},"v_head_dim":{v_head},"n_routed_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":{inter},"n_shared_experts":1,"shared_expert_intermediate_size":{inter},"scoring_func":"sigmoid"}}"#
    );
    fs::write(dir.path().join("config.json"), &cfg).unwrap();
    fs::write(dir.path().join("tokenizer.json"), tiny_bpe_tokenizer_json(vocab)).unwrap();

    let mut t = BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), (vec![vocab, h], det_weights(80, vocab * h, 0.2)));
    t.insert("model.norm.weight".into(), (vec![h], det_ones_plus(81, h, 0.05)));
    t.insert("lm_head.weight".into(), (vec![vocab, h], det_weights(82, vocab * h, 0.2)));
    let lp = "model.layers.0";
    t.insert(format!("{lp}.input_layernorm.weight"), (vec![h], det_ones_plus(83, h, 0.05)));
    t.insert(format!("{lp}.post_attention_layernorm.weight"), (vec![h], det_ones_plus(84, h, 0.05)));
    add_mla_layer(&mut t, lp, h, nh, q_lora, kv_lora, qk_nope, qk_rope, v_head, 90);
    t.insert(format!("{lp}.mlp.gate.weight"), (vec![4, h], det_weights(100, 4 * h, 0.25)));
    for e in 0..4usize {
        t.insert(format!("{lp}.mlp.experts.{e}.gate_proj.weight"), (vec![inter, h], det_weights(105 + e * 3, inter * h, 0.15)));
        t.insert(format!("{lp}.mlp.experts.{e}.up_proj.weight"), (vec![inter, h], det_weights(106 + e * 3, inter * h, 0.15)));
        t.insert(format!("{lp}.mlp.experts.{e}.down_proj.weight"), (vec![h, inter], det_weights(107 + e * 3, h * inter, 0.15)));
    }
    t.insert(format!("{lp}.mlp.shared_expert.gate_proj.weight"), (vec![inter, h], det_weights(120, inter * h, 0.15)));
    t.insert(format!("{lp}.mlp.shared_expert.up_proj.weight"), (vec![inter, h], det_weights(121, inter * h, 0.15)));
    t.insert(format!("{lp}.mlp.shared_expert.down_proj.weight"), (vec![h, inter], det_weights(122, h * inter, 0.15)));
    write_safetensors_f32(&dir.path().join("model.safetensors"), &t, None);

    let mut eng = UnifiedComposableEngine::load(dir.path(), true, 32).expect("load DeepSeek MLA");
    let geom = eng.planner_geometry().unwrap();
    assert!(!geom.is_dense && geom.configured_experts == 4);
    assert_eq!(geom.context_state_bytes, 32 * ((kv_lora + qk_rope) as u64) * 2);

    let seq = [1u32, 4, 7, 12, 15];
    let lat_dim = kv_lora + qk_rope;
    let mut lat_cache = vec![0.0f32; 32 * lat_dim];
    for (pos, &tok) in seq.iter().enumerate() {
        let got = eng.forward_token_logits(tok, pos).expect("ds step");
        let mut hidden = t["model.embed_tokens.weight"].1[tok as usize * h..(tok as usize + 1) * h].to_vec();
        let mut normed = vec![0.0f32; h];
        rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.input_layernorm.weight")].1, 1e-6, false, &mut normed);
        let attn = ref_mla_step(&normed, &t, lp, h, nh, q_lora, kv_lora, qk_nope, qk_rope, v_head, pos, &mut lat_cache);
        for i in 0..h { hidden[i] += attn[i]; }

        rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.post_attention_layernorm.weight")].1, 1e-6, false, &mut normed);
        let mut rlog = vec![0.0; 4];
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.gate.weight")].1, 4, h, &normed, &mut rlog);
        let mut scored: Vec<(usize, f32)> = rlog.iter().enumerate().map(|(i, &v)| (i, sigmoid_f32(v))).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(2);
        let ssum: f32 = scored.iter().map(|&(_, v)| v).sum();
        for (eid, sc) in scored {
            let mut g = vec![0.0; inter]; let mut u = vec![0.0; inter]; let mut a = vec![0.0; inter]; let mut o = vec![0.0; h];
            matvec_f32_rowmajor(&t[&format!("{lp}.mlp.experts.{eid}.gate_proj.weight")].1, inter, h, &normed, &mut g);
            matvec_f32_rowmajor(&t[&format!("{lp}.mlp.experts.{eid}.up_proj.weight")].1, inter, h, &normed, &mut u);
            for i in 0..inter { a[i] = silu_f32(g[i]) * u[i]; }
            matvec_f32_rowmajor(&t[&format!("{lp}.mlp.experts.{eid}.down_proj.weight")].1, h, inter, &a, &mut o);
            for i in 0..h { hidden[i] += o[i] * (sc / ssum); }
        }
        let mut sg = vec![0.0; inter]; let mut su = vec![0.0; inter]; let mut sa = vec![0.0; inter]; let mut so = vec![0.0; h];
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.shared_expert.gate_proj.weight")].1, inter, h, &normed, &mut sg);
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.shared_expert.up_proj.weight")].1, inter, h, &normed, &mut su);
        for i in 0..inter { sa[i] = silu_f32(sg[i]) * su[i]; }
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.shared_expert.down_proj.weight")].1, h, inter, &sa, &mut so);
        for i in 0..h { hidden[i] += so[i]; }

        rmsnorm_f32_mode(&hidden, &t["model.norm.weight"].1, 1e-6, false, &mut normed);
        let mut exp = vec![0.0f32; vocab];
        matvec_f32_rowmajor(&t["lm_head.weight"].1, vocab, h, &normed, &mut exp);
        assert!(max_abs_err(&got, &exp) <= 1e-4, "DeepSeek MLA pos={pos} err={}", max_abs_err(&got, &exp));
    }
    verify_snapshot_zero_drift(&mut eng, &seq);
    verify_corrupt_layout_tag_rejected(dir.path());
}

#[test]
fn test_family_5_kimi_kda_mla() {
    let dir = TempDirGuard::new("kimi_kda_mla");
    let (h, inter, vocab, kh, khd, conv_k) = (16, 24, 32, 2, 4, 3);
    let (nh, kv_lora, qk_nope, qk_rope, v_head) = (2, 6, 4, 4, 4);
    let cfg = format!(
        r#"{{"model_type":"kimi_k3","hidden_size":{h},"num_hidden_layers":2,"vocab_size":{vocab},"max_position_embeddings":64,"full_attention_interval":2,"kda_num_heads":{kh},"kda_head_dim":{khd},"kda_conv_kernel_dim":{conv_k},"num_attention_heads":{nh},"kv_lora_rank":{kv_lora},"qk_nope_head_dim":{qk_nope},"qk_rope_head_dim":{qk_rope},"v_head_dim":{v_head},"intermediate_size":{inter}}}"#
    );
    fs::write(dir.path().join("config.json"), &cfg).unwrap();
    fs::write(dir.path().join("tokenizer.json"), tiny_bpe_tokenizer_json(vocab)).unwrap();

    let mut t = BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), (vec![vocab, h], det_weights(140, vocab * h, 0.2)));
    t.insert("model.norm.weight".into(), (vec![h], det_ones_plus(141, h, 0.05)));
    t.insert("lm_head.weight".into(), (vec![vocab, h], det_weights(142, vocab * h, 0.2)));
    let d_in = kh * khd;
    t.insert("model.layers.0.input_layernorm.weight".into(), (vec![h], det_ones_plus(143, h, 0.05)));
    t.insert("model.layers.0.post_attention_layernorm.weight".into(), (vec![h], det_ones_plus(144, h, 0.05)));
    t.insert("model.layers.0.kda_attn.in_proj_qkv.weight".into(), (vec![3 * d_in, h], det_weights(145, 3 * d_in * h, 0.15)));
    t.insert("model.layers.0.kda_attn.conv1d.weight".into(), (vec![3 * d_in, conv_k], det_weights(146, 3 * d_in * conv_k, 0.2)));
    t.insert("model.layers.0.kda_attn.in_proj_decay.weight".into(), (vec![d_in, h], det_weights(147, d_in * h, 0.15)));
    t.insert("model.layers.0.kda_attn.in_proj_z.weight".into(), (vec![d_in, h], det_weights(148, d_in * h, 0.15)));
    t.insert("model.layers.0.kda_attn.A_log".into(), (vec![kh], det_weights(149, kh, 0.2)));
    t.insert("model.layers.0.kda_attn.dt_bias".into(), (vec![d_in], det_weights(150, d_in, 0.1)));
    t.insert("model.layers.0.kda_attn.norm.weight".into(), (vec![khd], det_ones_plus(151, khd, 0.05)));
    t.insert("model.layers.0.kda_attn.out_proj.weight".into(), (vec![h, d_in], det_weights(152, h * d_in, 0.15)));
    add_dense_mlp(&mut t, "model.layers.0", h, inter, 155);
    t.insert("model.layers.1.input_layernorm.weight".into(), (vec![h], det_ones_plus(160, h, 0.05)));
    t.insert("model.layers.1.post_attention_layernorm.weight".into(), (vec![h], det_ones_plus(161, h, 0.05)));
    add_mla_layer(&mut t, "model.layers.1", h, nh, 0, kv_lora, qk_nope, qk_rope, v_head, 162);
    add_dense_mlp(&mut t, "model.layers.1", h, inter, 175);
    write_safetensors_f32(&dir.path().join("model.safetensors"), &t, None);

    let mut eng = UnifiedComposableEngine::load(dir.path(), true, 32).expect("load Kimi KDA+MLA");
    let spec = eng.neural_graph_spec().unwrap();
    assert!(matches!(spec.layers[0].sequence_mixer, SequenceMixerKind::KdaLinearAttn { .. }));
    assert!(matches!(spec.layers[1].sequence_mixer, SequenceMixerKind::MlaAbsorbedLatent { .. }));
    let geom = eng.planner_geometry().unwrap();
    assert!(geom.fixed_state_bytes > 0 && geom.context_state_bytes > 0);

    let seq = [3u32, 6, 9, 12, 15];
    let mut kda_conv = vec![0.0f32; (conv_k - 1) * 3 * d_in];
    let mut kda_s = vec![0.0f32; kh * khd * khd];
    let lat_dim = kv_lora + qk_rope;
    let mut mla_cache = vec![0.0f32; 32 * lat_dim];
    for (pos, &tok) in seq.iter().enumerate() {
        let got = eng.forward_token_logits(tok, pos).expect("kimi step");
        let mut hidden = t["model.embed_tokens.weight"].1[tok as usize * h..(tok as usize + 1) * h].to_vec();
        let mut normed = vec![0.0f32; h];
        rmsnorm_f32_mode(&hidden, &t["model.layers.0.input_layernorm.weight"].1, 1e-6, false, &mut normed);
        let mut qkv_raw = vec![0.0; 3 * d_in];
        matvec_f32_rowmajor(&t["model.layers.0.kda_attn.in_proj_qkv.weight"].1, 3 * d_in, h, &normed, &mut qkv_raw);
        let mut qkv = vec![0.0; 3 * d_in];
        deltanet_conv1d_silu_step_f32(&qkv_raw, &t["model.layers.0.kda_attn.conv1d.weight"].1, &mut kda_conv, 3 * d_in, conv_k, &mut qkv);
        let mut dec = vec![0.0; d_in];
        let mut z = vec![0.0; d_in];
        matvec_f32_rowmajor(&t["model.layers.0.kda_attn.in_proj_decay.weight"].1, d_in, h, &normed, &mut dec);
        matvec_f32_rowmajor(&t["model.layers.0.kda_attn.in_proj_z.weight"].1, d_in, h, &normed, &mut z);
        let mut oh = vec![0.0; d_in];
        for hi in 0..kh {
            let qh = &qkv[hi * khd..(hi + 1) * khd];
            let kh_v = &qkv[d_in + hi * khd..d_in + (hi + 1) * khd];
            let vh = &qkv[2 * d_in + hi * khd..2 * d_in + (hi + 1) * khd];
            let qinv = (1.0 / (khd as f32).sqrt()) / (qh.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let kinv = 1.0 / (kh_v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let a_e = t["model.layers.0.kda_attn.A_log"].1[hi].exp();
            let mut ot = vec![0.0; khd];
            for dk in 0..khd {
                let g = (-a_e * softplus_f32(dec[hi * khd + dk] + t["model.layers.0.kda_attn.dt_bias"].1[hi * khd + dk])).exp();
                for dv in 0..khd {
                    let idx = hi * khd * khd + dk * khd + dv;
                    kda_s[idx] = kda_s[idx] * g + (kh_v[dk] * kinv) * vh[dv];
                    ot[dv] += (qh[dk] * qinv) * kda_s[idx];
                }
            }
            let mut on = vec![0.0; khd];
            rmsnorm_f32_mode(&ot, &t["model.layers.0.kda_attn.norm.weight"].1, 1e-6, false, &mut on);
            for dv in 0..khd { oh[hi * khd + dv] = on[dv] * silu_f32(z[hi * khd + dv]); }
        }
        let mut a0 = vec![0.0; h];
        matvec_f32_rowmajor(&t["model.layers.0.kda_attn.out_proj.weight"].1, h, d_in, &oh, &mut a0);
        for i in 0..h { hidden[i] += a0[i]; }
        rmsnorm_f32_mode(&hidden, &t["model.layers.0.post_attention_layernorm.weight"].1, 1e-6, false, &mut normed);
        let f0 = ref_dense_ffn(&normed, &t, "model.layers.0", h, inter, false);
        for i in 0..h { hidden[i] += f0[i]; }

        rmsnorm_f32_mode(&hidden, &t["model.layers.1.input_layernorm.weight"].1, 1e-6, false, &mut normed);
        let a1 = ref_mla_step(&normed, &t, "model.layers.1", h, nh, 0, kv_lora, qk_nope, qk_rope, v_head, pos, &mut mla_cache);
        for i in 0..h { hidden[i] += a1[i]; }
        rmsnorm_f32_mode(&hidden, &t["model.layers.1.post_attention_layernorm.weight"].1, 1e-6, false, &mut normed);
        let f1 = ref_dense_ffn(&normed, &t, "model.layers.1", h, inter, false);
        for i in 0..h { hidden[i] += f1[i]; }
        rmsnorm_f32_mode(&hidden, &t["model.norm.weight"].1, 1e-6, false, &mut normed);
        let mut exp = vec![0.0; vocab];
        matvec_f32_rowmajor(&t["lm_head.weight"].1, vocab, h, &normed, &mut exp);
        assert!(max_abs_err(&got, &exp) <= 1e-4, "Kimi pos={pos} err={}", max_abs_err(&got, &exp));
    }
    verify_snapshot_zero_drift(&mut eng, &seq);
    verify_corrupt_layout_tag_rejected(dir.path());
}

#[test]
fn test_family_6_lfm_shortconv_looppass_and_mamba2_operator() {
    let dir = TempDirGuard::new("lfm_shortconv_loop");
    let (h, inter, vocab, taps, passes) = (16, 24, 32, 3usize, 2usize);
    let cfg = format!(
        r#"{{"model_type":"lfm3","hidden_size":{h},"num_hidden_layers":2,"vocab_size":{vocab},"max_position_embeddings":64,"layer_types":["short_conv","short_conv"],"conv_taps":{taps},"intermediate_size":{inter},"loop_passes":{passes},"loop_start_layer":0,"loop_end_layer":1}}"#
    );
    fs::write(dir.path().join("config.json"), &cfg).unwrap();
    fs::write(dir.path().join("tokenizer.json"), tiny_bpe_tokenizer_json(vocab)).unwrap();

    let mut t = BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), (vec![vocab, h], det_weights(200, vocab * h, 0.2)));
    t.insert("model.norm.weight".into(), (vec![h], det_ones_plus(201, h, 0.05)));
    t.insert("lm_head.weight".into(), (vec![vocab, h], det_weights(202, vocab * h, 0.2)));
    for l in 0..2 {
        let lp = format!("model.layers.{l}");
        t.insert(format!("{lp}.input_layernorm.weight"), (vec![h], det_ones_plus(210 + l * 10, h, 0.05)));
        t.insert(format!("{lp}.post_attention_layernorm.weight"), (vec![h], det_ones_plus(211 + l * 10, h, 0.05)));
        t.insert(format!("{lp}.short_conv.in_proj.weight"), (vec![2 * h, h], det_weights(212 + l * 10, 2 * h * h, 0.15)));
        t.insert(format!("{lp}.short_conv.conv.weight"), (vec![h, taps], det_weights(213 + l * 10, h * taps, 0.25)));
        t.insert(format!("{lp}.short_conv.out_proj.weight"), (vec![h, h], det_weights(214 + l * 10, h * h, 0.15)));
        add_dense_mlp(&mut t, &lp, h, inter, 215 + l * 10);
    }
    write_safetensors_f32(&dir.path().join("model.safetensors"), &t, None);

    let mut eng = UnifiedComposableEngine::load(dir.path(), true, 32).expect("load LFM LoopPass");
    let spec = eng.neural_graph_spec().unwrap();
    assert_eq!(spec.residual_bus, ResidualBusKind::LoopPass { start: 0, end: 1, passes: 2 });
    let geom = eng.planner_geometry().unwrap();
    assert_eq!(geom.context_state_bytes, 0);
    assert!(geom.fixed_state_bytes > 0 && geom.is_dense);

    let seq = [4u32, 8, 12, 16, 20];
    let mut conv_states = vec![vec![0.0f32; (taps - 1) * h]; passes * 2];
    for (pos, &tok) in seq.iter().enumerate() {
        let got = eng.forward_token_logits(tok, pos).expect("lfm step");
        let mut hidden = t["model.embed_tokens.weight"].1[tok as usize * h..(tok as usize + 1) * h].to_vec();
        let mut normed = vec![0.0; h];
        for p in 0..passes {
            for l in 0..2 {
                let lp = format!("model.layers.{l}");
                let slot = p * 2 + l;
                rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.input_layernorm.weight")].1, 1e-6, false, &mut normed);
                let mut gv = vec![0.0; 2 * h];
                matvec_f32_rowmajor(&t[&format!("{lp}.short_conv.in_proj.weight")].1, 2 * h, h, &normed, &mut gv);
                let gated: Vec<f32> = (0..h).map(|i| gv[h + i] * silu_f32(gv[i])).collect();
                let mut co = vec![0.0; h];
                let kw = &t[&format!("{lp}.short_conv.conv.weight")].1;
                for c in 0..h {
                    co[c] = conv_states[slot][c] * kw[c * taps]
                        + conv_states[slot][h + c] * kw[c * taps + 1]
                        + gated[c] * kw[c * taps + 2];
                }
                conv_states[slot].copy_within(h..2 * h, 0);
                conv_states[slot][h..2 * h].copy_from_slice(&gated);
                let mut ao = vec![0.0; h];
                matvec_f32_rowmajor(&t[&format!("{lp}.short_conv.out_proj.weight")].1, h, h, &co, &mut ao);
                for i in 0..h { hidden[i] += ao[i]; }
                rmsnorm_f32_mode(&hidden, &t[&format!("{lp}.post_attention_layernorm.weight")].1, 1e-6, false, &mut normed);
                let ff = ref_dense_ffn(&normed, &t, &lp, h, inter, false);
                for i in 0..h { hidden[i] += ff[i]; }
            }
        }
        rmsnorm_f32_mode(&hidden, &t["model.norm.weight"].1, 1e-6, false, &mut normed);
        let mut exp = vec![0.0; vocab];
        matvec_f32_rowmajor(&t["lm_head.weight"].1, vocab, h, &normed, &mut exp);
        assert!(max_abs_err(&got, &exp) <= 1e-4, "LFM LoopPass pos={pos} err={}", max_abs_err(&got, &exp));
    }
    verify_snapshot_zero_drift(&mut eng, &seq);
    verify_corrupt_layout_tag_rejected(dir.path());

    let mut m_st = Mamba2SsmState::new(8, 4, 2, 3);
    let m_w = Mamba2SsmWeights {
        d_inner: 8, d_state: 4, n_heads: 2, conv_k: 3,
        in_proj: &det_weights(300, (16 + 16 + 2) * 8, 0.15),
        conv1d_w: &det_weights(301, (8 + 16) * 3, 0.2),
        a_log: &det_weights(302, 2, 0.1),
        dt_bias: &det_weights(303, 2, 0.1),
        d_skip: &det_ones_plus(304, 2, 0.05),
        out_proj: &det_weights(305, 8 * 8, 0.15),
    };
    let mut out1 = vec![0.0; 8];
    let mut out2 = vec![0.0; 8];
    mamba2_ssm_step_f32(&det_weights(306, 8, 0.5), &m_w, &mut m_st, &mut out1).unwrap();
    let snap_m = m_st.clone();
    mamba2_ssm_step_f32(&det_weights(307, 8, 0.5), &m_w, &mut m_st, &mut out2).unwrap();
    assert!(out1.iter().any(|&v| v.abs() > 1e-6) && out2.iter().all(|v| v.is_finite()));
    let mut out2_replay = vec![0.0; 8];
    let mut m_st_restore = snap_m;
    mamba2_ssm_step_f32(&det_weights(307, 8, 0.5), &m_w, &mut m_st_restore, &mut out2_replay).unwrap();
    assert_eq!(max_abs_err(&out2, &out2_replay), 0.0);
}

#[test]
fn test_x05_direct_mount_check_header_gguf_fp8_and_dynamic_48x512_residency_bitmap() {
    let st_dir = TempDirGuard::new("fp8_check_hdr");
    fs::write(
        st_dir.path().join("config.json"),
        r#"{"model_type":"llama","hidden_size":256,"num_hidden_layers":2,"vocab_size":512,"max_position_embeddings":4096,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"intermediate_size":512,"quantization_config":{"weight_block_size":[128,128]}}"#,
    ).unwrap();
    let mut s1_pay = vec![0x38u8; 256 * 256];
    let s1_w_end = s1_pay.len();
    for _ in 0..4 { s1_pay.extend_from_slice(&1.0f32.to_le_bytes()); }
    let s1_s_end = s1_pay.len();
    let s1_hdr = format!(
        r#"{{"w.weight":{{"dtype":"F8_E4M3","shape":[256,256],"data_offsets":[0,{s1_w_end}]}},"w.weight_scale_inv":{{"dtype":"F32","shape":[2,2],"data_offsets":[{s1_w_end},{s1_s_end}]}}}}"#
    );
    let mut f1 = Vec::new();
    f1.extend_from_slice(&(s1_hdr.len() as u64).to_le_bytes());
    f1.extend_from_slice(s1_hdr.as_bytes());
    f1.extend_from_slice(&s1_pay);
    fs::write(st_dir.path().join("model-00001-of-00002.safetensors"), &f1).unwrap();

    let mut s2_pay = Vec::new();
    for _ in 0..256 { s2_pay.extend_from_slice(&f32_to_bf16_le(1.0)); }
    let s2_hdr = format!(r#"{{"norm.weight":{{"dtype":"BF16","shape":[256],"data_offsets":[0,{}]}}}}"#, s2_pay.len());
    let mut f2 = Vec::new();
    f2.extend_from_slice(&(s2_hdr.len() as u64).to_le_bytes());
    f2.extend_from_slice(s2_hdr.as_bytes());
    f2.extend_from_slice(&s2_pay);
    fs::write(st_dir.path().join("model-00002-of-00002.safetensors"), &f2).unwrap();

    let st_rep = inspect_header_only(st_dir.path(), 4096, 128, 2).expect("fp8 header check");
    assert_eq!((st_rep.payload_bytes_read, st_rep.shard_count), (0, 2));
    assert_eq!(st_rep.layout_tag_counts.get("Rht128Fp8E4m3"), Some(&1));
    assert_eq!(st_rep.layout_tag_counts.get("Bf16RowMajor"), Some(&1));

    // Direct GGUF header-only check: Ollama per-layer head_count_kv array, ssm_dt alias, GSQ-RCO
    let gguf_path = st_dir.path().join("hybrid_ollama_gsq.gguf");
    let mut g = Vec::<u8>::new();
    g.extend_from_slice(b"GGUF");
    g.extend_from_slice(&3u32.to_le_bytes());
    g.extend_from_slice(&4u64.to_le_bytes());
    g.extend_from_slice(&6u64.to_le_bytes());
    push_gguf_str(&mut g, "general.architecture");
    g.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
    push_gguf_str(&mut g, "llama");
    push_gguf_str(&mut g, "llama.block_count");
    g.extend_from_slice(&(GgufValueType::UInt32 as u32).to_le_bytes());
    g.extend_from_slice(&4u32.to_le_bytes());
    push_gguf_str(&mut g, "llama.embedding_length");
    g.extend_from_slice(&(GgufValueType::UInt32 as u32).to_le_bytes());
    g.extend_from_slice(&256u32.to_le_bytes());
    push_gguf_str(&mut g, "llama.attention.head_count");
    g.extend_from_slice(&(GgufValueType::UInt32 as u32).to_le_bytes());
    g.extend_from_slice(&4u32.to_le_bytes());
    push_gguf_str(&mut g, "llama.attention.head_count_kv");
    g.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
    g.extend_from_slice(&(GgufValueType::UInt32 as u32).to_le_bytes());
    g.extend_from_slice(&4u64.to_le_bytes());
    for kv in [4u32, 0, 2, 0] { g.extend_from_slice(&kv.to_le_bytes()); }
    push_gguf_str(&mut g, "llama.feed_forward_length");
    g.extend_from_slice(&(GgufValueType::UInt32 as u32).to_le_bytes());
    g.extend_from_slice(&512u32.to_le_bytes());

    let mut rel_off = 0u64;
    for (name, gtype, dims) in [
        ("blk.0.attn_q.weight", GgmlType::Iq2S, vec![256u64, 1]),
        ("blk.1.ssm_dt.weight", GgmlType::Iq3Xxs, vec![256u64, 1]),
        ("blk.2.attn_k.weight", GgmlType::Iq3S, vec![256u64, 1]),
        ("blk.3.ssm_dt.bias", GgmlType::F32, vec![16u64]),
    ] {
        push_gguf_str(&mut g, name);
        g.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in &dims { g.extend_from_slice(&d.to_le_bytes()); }
        g.extend_from_slice(&(gtype.as_u32()).to_le_bytes());
        g.extend_from_slice(&rel_off.to_le_bytes());
        rel_off += gtype.checked_tensor_bytes(&dims).unwrap();
    }
    let aligned_data = (g.len() + 31) & !31;
    g.resize(aligned_data + rel_off as usize, 0);
    fs::write(&gguf_path, &g).unwrap();

    let g_rep = inspect_header_only(&gguf_path, 2048, 128, 2).expect("gguf header check");
    assert_eq!(g_rep.payload_bytes_read, 0);
    assert_eq!(g_rep.per_layer_kv_heads, vec![4, 0, 2, 0]);
    assert!(g_rep.ssm_alias_tensors.iter().any(|s| s == "blk.1.ssm_dt.weight"));
    assert_eq!(g_rep.layout_tag_counts.get(TensorLayoutTag::GsqRcoIq2S.as_str()), Some(&1));
    assert_eq!(g_rep.layout_tag_counts.get(TensorLayoutTag::GsqRcoIq3Xxs.as_str()), Some(&1));
    assert_eq!(g_rep.layout_tag_counts.get(TensorLayoutTag::GsqRcoIq3S.as_str()), Some(&1));
    assert!(matches!(g_rep.neural_graph.layers[1].sequence_mixer, SequenceMixerKind::Mamba2Ssm { .. }));

    // Dynamic > 40L (48L x 512E) ResidencyBitmap + GPU PTX fastpath + NeuralGraphSpec GpuLayerBlockConfig!
    let mut bm = ResidencyBitmap::new_dynamic(48, 512).expect("48x512 dynamic bitmap");
    assert_eq!((bm.words_per_layer(), bm.byte_len()), (8, 48 * 8 * 8));
    let mut cortex = SimHotCortex::new(48).expect("48L SimHotCortex");
    cortex.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut cortex).unwrap();
    let target_layer = 47usize;
    let routed_ids = [0u32, 63, 64, 255, 256, 384, 510, 511];
    let mut router_raw = vec![0u8; ROUTER_TOPK_RECORD_BYTES];
    for (k, &eid) in routed_ids.iter().enumerate() {
        router_raw[k * 4..(k + 1) * 4].copy_from_slice(&eid.to_le_bytes());
        assert!(bm.update_residency_bitmap_bit(target_layer, eid, true).is_some());
    }
    let b_router = cortex.alloc_device_buffer(router_raw.len()).unwrap();
    let b_bm = cortex.alloc_device_buffer(bm.byte_len()).unwrap();
    let b_flag = cortex.alloc_device_buffer(ALL_GPU_FASTPATH_FLAG_BYTES).unwrap();
    cortex.upload_device_buffer(b_router, 0, &router_raw).unwrap();
    cortex.upload_device_buffer(b_bm, 0, &bm.to_le_bytes()).unwrap();
    let spec_launch = KernelLaunchSpec::single_layer_1d(
        BUILTIN_CHECK_RESIDENCY_BITMAP_FASTPATH_U32_MODULE_ID, 1, 32, target_layer,
    );
    let args = [
        KernelArg::DeviceBuffer { buffer_id: b_router, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_bm, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: b_flag, byte_offset: 0 },
        KernelArg::U32(target_layer as u32),
        KernelArg::U32(1),
        KernelArg::U32(routed_ids.len() as u32),
        KernelArg::U32(bm.num_layers() as u32),
        KernelArg::U32(bm.max_experts_per_layer() as u32),
        KernelArg::U32(bm.words_per_layer() as u32),
    ];
    cortex.launch_kernel_with_args(&spec_launch, &args).unwrap();
    let mut raw_flag = [0u8; ALL_GPU_FASTPATH_FLAG_BYTES];
    cortex.download_device_buffer(b_flag, 0, &mut raw_flag).unwrap();
    assert!(AllGpuFastPathFlag::from_le_bytes(raw_flag).is_all_gpu());

    bm.update_residency_bitmap_bit(target_layer, 511, false).unwrap();
    cortex.upload_device_buffer(b_bm, 0, &bm.to_le_bytes()).unwrap();
    cortex.launch_kernel_with_args(&spec_launch, &args).unwrap();
    cortex.download_device_buffer(b_flag, 0, &mut raw_flag).unwrap();
    assert!(!AllGpuFastPathFlag::from_le_bytes(raw_flag).is_all_gpu());
    cortex.free_device_buffer(b_flag).unwrap();
    cortex.free_device_buffer(b_bm).unwrap();
    cortex.free_device_buffer(b_router).unwrap();

    let llama_spec = FamilyRegistry::resolve_from_hf_config_json(
        r#"{"model_type":"llama","hidden_size":256,"num_hidden_layers":2,"vocab_size":512,"max_position_embeddings":4096,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"intermediate_size":512}"#,
    ).unwrap();
    let cfgs = GpuLayerBlockConfig::from_neural_graph_spec(&llama_spec, false);
    assert_eq!(cfgs.len(), 2);
    assert_eq!(cfgs[0].ffn, GpuFfnOp::DenseSwiGlu);
}
