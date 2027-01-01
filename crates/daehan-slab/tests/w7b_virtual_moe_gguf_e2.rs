#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked `E2` Spine Tests for Wave 7 Option A (`w7b-virtual-moe-gguf`):
//! 1. Virtual-MoE `K=4` lossless `top_k=4` round-trip (`0-ULP` float identity + `DHSLAB02` read-back
//!    + Q4 parity + opt-in `top_k < K` metadata + fail-closed divisibility/alignment).
//! 2. `Q5_0`/`Q5_1`/`Q4_1`/`Q5_K`/`Q8_0`/`Q4_K`/`Q6_K` + mixed `Q4_K_M` GGUF `check-header`
//!    (`0` payload reads, `TensorLayoutTag::Q8_0 == 16`) and `--mode native` streaming transcode.
//! 3. Atomic `.tmp` + `rename` rollback leaving `0` orphan partial files on corrupt or failing GGUF.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use daehan_contract::{
    validate_hot_weights_metadata, FfnKind, GgmlType, GgufValueType, HotTensorRole,
    HotTensorRoleV3, HotWeightsHeader, TensorLayoutTag, WeightQuantKind, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC, GGUF_VERSION_V3, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
};
use daehan_core::{f32_to_bf16_le, json_escape_str, quantize_row_symmetric_i8};
use daehan_slab::{
    apply_permutation_to_dense_ffn, build_synthetic_gguf_bytes, compute_cosine_cluster_permutation,
    eval_cold_expert_q4_ffn_slice, eval_dense_ffn_f32_exact, eval_dense_ffn_f32_permuted_order,
    eval_virtual_moe_f32_exact, eval_virtual_moe_f32_raw_sum, import_gguf_model,
    import_huggingface_model, inspect_gguf_file_header_only, ColdExpertWorkerPool, EpochSlabStore,
    GgufImportMode, GgufImportOptions, LoadedSuperSlabGeneration, ModelArchSidecar,
    Q4SimdDispatcher, SafetensorsDirectoryStreamer, SyntheticGgufSpec, UniversalImportOptions,
    MODEL_ARCH_SIDECAR_FILENAME,
};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::current_dir()
            .expect("cwd")
            .join(".tmp")
            .join(format!("w7b_e2_{tag}_{}", std::process::id()));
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

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn emit_q4_aligned_dense_llama_fixture(dir: &Path, h: usize, inter: usize, num_layers: usize) {
    fs::create_dir_all(dir).expect("mkdir fixture");
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = h / heads;
    let vocab = 256usize;
    let cfg = format!(
        concat!(
            "{{\n",
            "  \"model_type\": \"llama\",\n",
            "  \"architectures\": [\"LlamaForCausalLM\"],\n",
            "  \"vocab_size\": {},\n",
            "  \"num_hidden_layers\": {},\n",
            "  \"hidden_size\": {},\n",
            "  \"intermediate_size\": {},\n",
            "  \"num_attention_heads\": {},\n",
            "  \"num_key_value_heads\": {},\n",
            "  \"head_dim\": {},\n",
            "  \"rms_norm_eps\": 1e-6,\n",
            "  \"rope_theta\": 10000.0,\n",
            "  \"eos_token_id\": 2,\n",
            "  \"tie_word_embeddings\": false\n",
            "}}\n"
        ),
        vocab, num_layers, h, inter, heads, kv_heads, head_dim
    );
    fs::write(dir.join("config.json"), cfg).expect("write config.json");

    let mut raw_data = Vec::with_capacity(4 * 1024 * 1024);
    let mut entries = Vec::new();
    let mut push_bf16 = |name: &str, shape: &[usize], vals: &[f32]| {
        let begin = raw_data.len() as u64;
        for &v in vals {
            raw_data.extend_from_slice(&f32_to_bf16_le(v));
        }
        let end = raw_data.len() as u64;
        let shape_s = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "{}:{{\"dtype\":\"BF16\",\"shape\":[{shape_s}],\"data_offsets\":[{begin},{end}]}}",
            json_escape_str(name)
        ));
    };

    push_bf16("model.embed_tokens.weight", &[vocab, h], &det_vec(vocab * h, 11, 0.2));
    push_bf16("model.norm.weight", &[h], &vec![1.0f32; h]);
    push_bf16("lm_head.weight", &[vocab, h], &det_vec(vocab * h, 12, 0.2));

    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    for l in 0..num_layers {
        let lp = format!("model.layers.{l}");
        let ls = 1000 + (l as u64) * 100;
        push_bf16(&format!("{lp}.input_layernorm.weight"), &[h], &vec![1.0f32; h]);
        push_bf16(
            &format!("{lp}.post_attention_layernorm.weight"),
            &[h],
            &vec![1.0f32; h],
        );
        push_bf16(&format!("{lp}.self_attn.q_proj.weight"), &[q_dim, h], &det_vec(q_dim * h, ls + 1, 0.15));
        push_bf16(&format!("{lp}.self_attn.k_proj.weight"), &[kv_dim, h], &det_vec(kv_dim * h, ls + 2, 0.15));
        push_bf16(&format!("{lp}.self_attn.v_proj.weight"), &[kv_dim, h], &det_vec(kv_dim * h, ls + 3, 0.15));
        push_bf16(&format!("{lp}.self_attn.o_proj.weight"), &[h, q_dim], &det_vec(h * q_dim, ls + 4, 0.15));
        push_bf16(&format!("{lp}.mlp.gate_proj.weight"), &[inter, h], &det_vec(inter * h, ls + 5, 0.18));
        push_bf16(&format!("{lp}.mlp.up_proj.weight"), &[inter, h], &det_vec(inter * h, ls + 6, 0.18));
        push_bf16(&format!("{lp}.mlp.down_proj.weight"), &[h, inter], &det_vec(h * inter, ls + 7, 0.18));
    }

    let header_json = format!("{{{}}}", entries.join(","));
    let header_bytes = header_json.as_bytes();
    let mut f = File::create(dir.join("model.safetensors")).expect("create safetensors");
    f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header_bytes).unwrap();
    f.write_all(&raw_data).unwrap();
    f.flush().unwrap();
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn list_dir_entries(dir: &Path) -> Vec<String> {
    if !dir.exists() {
        return Vec::new();
    }
    fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect()
}

#[test]
fn e2_virtual_moe_k4_lossless_roundtrip_0_ulp_and_dhslab02_readback() {
    let tmp = TempDirGuard::new("vmoe_k4");
    let hf_dir = tmp.path().join("hf_dense_256x1024");
    let out_lossless = tmp.path().join("out_vmoe_k4_lossless");
    let out_sparse = tmp.path().join("out_vmoe_k4_topk2");
    let h = 256usize;
    let inter = 1024usize;
    let k = 4u16;
    let slice_inter = inter / usize::from(k);

    emit_q4_aligned_dense_llama_fixture(&hf_dir, h, inter, 2);

    // 1. Default top_k == 0 resolves to lossless top_k == K == 4.
    let rep = import_huggingface_model(
        &hf_dir,
        &out_lossless,
        UniversalImportOptions {
            weight_quant: Some(WeightQuantKind::Iq4Xs),
            virtual_moe_experts: k,
            virtual_moe_topk: 0,
            ..Default::default()
        },
    )
    .expect("Virtual-MoE K=4 import must succeed");

    assert_eq!(rep.arch_spec.ffn_kind, FfnKind::SparseMoe);
    assert_eq!(rep.arch_spec.experts_per_layer, 4);
    assert_eq!(rep.arch_spec.active_top_k, 4);
    assert_eq!(rep.arch_spec.intermediate_dim, slice_inter as u32);
    assert!(rep.slab_file_bytes.unwrap_or(0) > 0);
    assert!(out_lossless.join("model.daehan-hot").is_file());
    assert!(out_lossless.join("model.daehan-slab").is_file());
    assert!(
        !list_dir_entries(&out_lossless)
            .iter()
            .any(|n| n.contains(".tmp.")),
        "no .tmp orphan files allowed"
    );

    // Validate model_arch.json Virtual-MoE metadata round-trip.
    let sidecar_raw = fs::read_to_string(out_lossless.join(MODEL_ARCH_SIDECAR_FILENAME)).unwrap();
    let sidecar = ModelArchSidecar::from_json(&sidecar_raw).expect("parse sidecar");
    assert!(sidecar.virtual_moe_enabled);
    assert_eq!(sidecar.virtual_moe_experts, 4);
    assert_eq!(sidecar.virtual_moe_topk, 4);

    // Validate DHHOT002 header + MoeRouterGate descriptors `[4, 256]` per layer.
    let hot_raw = fs::read(out_lossless.join("model.daehan-hot")).unwrap();
    let mut hdr_b = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    hdr_b.copy_from_slice(&hot_raw[..HOT_WEIGHTS_HEADER_SIZE]);
    let preview = HotWeightsHeader::from_le_bytes(&hdr_b);
    let desc_end =
        HOT_WEIGHTS_HEADER_SIZE + (preview.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
    let (vhdr, descs) = validate_hot_weights_metadata(
        hot_raw.len() as u64,
        &hdr_b,
        &hot_raw[HOT_WEIGHTS_HEADER_SIZE..desc_end],
    )
    .expect("validate Virtual-MoE DHHOT002");
    assert_eq!(vhdr.experts_per_layer, 4);
    assert_eq!(vhdr.active_top_k, 4);
    let router_descs: Vec<_> = descs
        .iter()
        .filter(|d| d.role_v3_enum() == Some(HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate)))
        .collect();
    assert_eq!(router_descs.len(), 2, "one MoeRouterGate per layer");
    for rd in &router_descs {
        assert_eq!(rd.rows, 4);
        assert_eq!(rd.cols, h as u32);
    }

    // 2. Prove 0-ULP float mathematical identity + Q4 DHSLAB02 read-back parity on Layer 0.
    let streamer = SafetensorsDirectoryStreamer::open_all(&hf_dir).unwrap();
    let mut w_gate = vec![0.0f32; inter * h];
    let mut w_up = vec![0.0f32; inter * h];
    let mut w_down = vec![0.0f32; h * inter];
    streamer
        .read_tensor_f32("model.layers.0.mlp.gate_proj.weight", &mut w_gate)
        .unwrap();
    streamer
        .read_tensor_f32("model.layers.0.mlp.up_proj.weight", &mut w_up)
        .unwrap();
    streamer
        .read_tensor_f32("model.layers.0.mlp.down_proj.weight", &mut w_down)
        .unwrap();

    let perm = compute_cosine_cluster_permutation(&w_gate, inter, h, k).unwrap();
    let sliced = apply_permutation_to_dense_ffn(&w_gate, &w_up, &w_down, h, inter, &perm).unwrap();
    let x = det_vec(h, 9999, 0.75);

    let ref_exact = eval_dense_ffn_f32_exact(&x, &w_gate, &w_up, &w_down, h, inter, false);
    let vmoe_exact =
        eval_virtual_moe_f32_exact(&x, &sliced, &perm.centroids, h, slice_inter, 4, false);
    for (idx, (&a, &b)) in ref_exact.iter().zip(vmoe_exact.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "0-ULP identity mismatch at dim {idx}: {a} vs {b}"
        );
    }
    let ref_perm_f32 =
        eval_dense_ffn_f32_permuted_order(&x, &w_gate, &w_up, &w_down, h, &perm, false);
    let vmoe_raw_f32 = eval_virtual_moe_f32_raw_sum(&x, &sliced, h, slice_inter, false);
    for (idx, (&a, &b)) in ref_perm_f32.iter().zip(vmoe_raw_f32.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "pure f32 0-ULP mismatch at dim {idx}");
    }

    // Read back all 4 Q4FF experts from emitted `model.daehan-slab` and sum their outputs!
    let slab_gen =
        LoadedSuperSlabGeneration::from_file(&out_lossless.join("model.daehan-slab"))
            .expect("load Virtual-MoE DHSLAB02");
    let dispatcher = Q4SimdDispatcher::new();
    let mut act_i8 = vec![0i8; h];
    let act_scale = quantize_row_symmetric_i8(&x, &mut act_i8);
    let mut q4_sum = vec![0.0f32; h];
    let mut scratch_gate = vec![0.0f32; slice_inter];
    let mut scratch_up = vec![0.0f32; slice_inter];
    let mut scratch_act_i8 = vec![0i8; slice_inter];
    let mut exp_out = vec![0.0f32; h];
    for eid in 0..4u32 {
        let (_meta, payload) = slab_gen
            .layer_expert_slice(0, eid)
            .expect("expert slice present in DHSLAB02");
        let _ = eval_cold_expert_q4_ffn_slice(
            payload,
            &dispatcher,
            &act_i8,
            act_scale,
            &mut scratch_gate,
            &mut scratch_up,
            &mut scratch_act_i8,
            &mut exp_out,
        )
        .expect("eval Q4FF virtual expert");
        for i in 0..h {
            q4_sum[i] += exp_out[i];
        }
    }
    let cos = cosine_sim(&ref_exact, &q4_sum);
    assert!(
        cos > 0.96,
        "DHSLAB02 IQ4_XS Virtual-MoE sum must closely match Dense FFN (cosine={cos:.4})"
    );

    // Also verify ColdExpertWorkerPool 1-worker == 4-worker deterministic Q24.40 read-back parity.
    let store = Arc::new(EpochSlabStore::new(slab_gen, 8));
    let pool1 = ColdExpertWorkerPool::new(Arc::clone(&store), h, slice_inter, 1).unwrap();
    let pool4 = ColdExpertWorkerPool::new(Arc::clone(&store), h, slice_inter, 4).unwrap();
    let sel_all: [(u32, f32); 4] = [(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)];
    let mut out1 = vec![0i64; h];
    let mut out4 = vec![0i64; h];
    pool1
        .eval_layer_cold_experts_union_batch_q24_40_into(
            0,
            1,
            &[&sel_all[..]],
            &[&act_i8[..]],
            &[act_scale],
            &mut [&mut out1[..]],
        )
        .unwrap();
    pool4
        .eval_layer_cold_experts_union_batch_q24_40_into(
            0,
            1,
            &[&sel_all[..]],
            &[&act_i8[..]],
            &[act_scale],
            &mut [&mut out4[..]],
        )
        .unwrap();
    assert_eq!(out1, out4, "1-worker == 4-worker Q24.40 Virtual-MoE parity");

    // 3. Opt-in sparse top_k=2 records explicit Virtual-MoE metadata.
    let rep_sparse = import_huggingface_model(
        &hf_dir,
        &out_sparse,
        UniversalImportOptions {
            weight_quant: Some(WeightQuantKind::Q4K),
            virtual_moe_experts: 4,
            virtual_moe_topk: 2,
            ..Default::default()
        },
    )
    .expect("Virtual-MoE opt-in top_k=2 import must succeed");
    assert_eq!(rep_sparse.arch_spec.active_top_k, 2);
    let sidecar_sp = ModelArchSidecar::from_json(
        &fs::read_to_string(out_sparse.join(MODEL_ARCH_SIDECAR_FILENAME)).unwrap(),
    )
    .unwrap();
    assert!(sidecar_sp.virtual_moe_enabled);
    assert_eq!(sidecar_sp.virtual_moe_experts, 4);
    assert_eq!(sidecar_sp.virtual_moe_topk, 2);

    // 4. Fail-closed checks: non-divisible K=3 and top_k > K must error cleanly.
    assert!(import_huggingface_model(
        &hf_dir,
        &tmp.path().join("bad_k3"),
        UniversalImportOptions {
            virtual_moe_experts: 3,
            ..Default::default()
        }
    )
    .is_err());
    assert!(import_huggingface_model(
        &hf_dir,
        &tmp.path().join("bad_topk5"),
        UniversalImportOptions {
            virtual_moe_experts: 4,
            virtual_moe_topk: 5,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn e2_gguf_q5_0_q5_1_q4_1_q5_k_q8_0_check_header_and_native_transcode() {
    let tmp = TempDirGuard::new("gguf_quants");

    // Verify TensorLayoutTag::Q8_0 wire value == 16 and 1..=15 intact.
    assert_eq!(TensorLayoutTag::Q8_0.as_u8(), 16);
    assert_eq!(TensorLayoutTag::from_u8(16), Some(TensorLayoutTag::Q8_0));
    assert_eq!(TensorLayoutTag::Nf4G32.as_u8(), 15);

    let quants = [
        (GgmlType::Q5_0, "Q5_0"),
        (GgmlType::Q5_1, "Q5_1"),
        (GgmlType::Q4_1, "Q4_1"),
        (GgmlType::Q5K, "Q5K"),
        (GgmlType::Q8_0, "Q8_0"),
        (GgmlType::Q4K, "Q4K"),
        (GgmlType::Q6K, "Q6K"),
    ];

    for (ggml_type, tag_name) in quants {
        let spec = SyntheticGgufSpec {
            version: GGUF_VERSION_V3,
            arch: "llama".to_owned(),
            name: format!("synth-llama-{tag_name}"),
            num_layers: 1,
            hidden_dim: 256,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 2,
            experts_per_layer: 0,
            active_top_k: 0,
            weight_type: ggml_type,
            include_tokenizer: true,
        };
        let gguf_path = tmp.path().join(format!("model_{tag_name}.gguf"));
        fs::write(&gguf_path, build_synthetic_gguf_bytes(&spec)).unwrap();

        // 1. Header-only `check-header` must succeed with 0 payload bytes read.
        let hdr_rep = inspect_gguf_file_header_only(&gguf_path, 4096, 256, 2)
            .unwrap_or_else(|e| panic!("check-header failed for {tag_name}: {e}"));
        assert_eq!(hdr_rep.payload_bytes_read, 0, "0 payload bytes read for {tag_name}");
        assert!(hdr_rep.header_bytes_read > 0);
        assert!(
            hdr_rep.layout_tag_counts.contains_key(tag_name),
            "expected layout tag '{tag_name}' in {:?}",
            hdr_rep.layout_tag_counts
        );

        // 2. `--mode native` streaming transcode must succeed cleanly with 0 `.tmp` orphans.
        let out_dir = tmp.path().join(format!("native_{tag_name}"));
        let imp_rep = import_gguf_model(
            &gguf_path,
            &out_dir,
            GgufImportOptions {
                mode: GgufImportMode::Native,
                target_quant: WeightQuantKind::Iq4Xs,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("--mode native failed for {tag_name}: {e}"));
        assert!(imp_rep.hot_file_bytes.unwrap_or(0) > 0);
        assert!(imp_rep.synthesized_tokenizer_json);
        assert!(out_dir.join("model.daehan-hot").is_file());
        assert!(out_dir.join(MODEL_ARCH_SIDECAR_FILENAME).is_file());
        assert!(out_dir.join("tokenizer.json").is_file());
        assert!(
            !list_dir_entries(&out_dir).iter().any(|n| n.contains(".tmp.")),
            "no .tmp orphans allowed after {tag_name} native import"
        );

        // Verify emitted DHHOT002 CRC & metadata integrity.
        let hot_raw = fs::read(out_dir.join("model.daehan-hot")).unwrap();
        let mut hdr_b = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        hdr_b.copy_from_slice(&hot_raw[..HOT_WEIGHTS_HEADER_SIZE]);
        let preview = HotWeightsHeader::from_le_bytes(&hdr_b);
        let desc_end =
            HOT_WEIGHTS_HEADER_SIZE + (preview.tensor_count as usize) * HOT_TENSOR_DESCRIPTOR_SIZE;
        validate_hot_weights_metadata(
            hot_raw.len() as u64,
            &hdr_b,
            &hot_raw[HOT_WEIGHTS_HEADER_SIZE..desc_end],
        )
        .unwrap_or_else(|e| panic!("invalid DHHOT002 after {tag_name} transcode: {e}"));
    }

    // Also test Dense GGUF -> Virtual-MoE K=4 native transcode (`I=1024, H=256`).
    let vmoe_gguf_spec = SyntheticGgufSpec {
        version: GGUF_VERSION_V3,
        arch: "llama".to_owned(),
        name: "dense-q5_0-vmoe".to_owned(),
        num_layers: 1,
        hidden_dim: 256,
        intermediate_dim: 1024,
        num_heads: 4,
        num_kv_heads: 2,
        experts_per_layer: 0,
        active_top_k: 0,
        weight_type: GgmlType::Q5_0,
        include_tokenizer: true,
    };
    let vmoe_gguf_path = tmp.path().join("dense_q5_0_vmoe.gguf");
    fs::write(&vmoe_gguf_path, build_synthetic_gguf_bytes(&vmoe_gguf_spec)).unwrap();
    let vmoe_out = tmp.path().join("out_gguf_vmoe");
    let vmoe_rep = import_gguf_model(
        &vmoe_gguf_path,
        &vmoe_out,
        GgufImportOptions {
            mode: GgufImportMode::Native,
            target_quant: WeightQuantKind::Iq4Xs,
            virtual_moe_experts: 4,
            virtual_moe_topk: 4,
            ..Default::default()
        },
    )
    .expect("Q5_0 Dense GGUF -> Virtual-MoE K=4 native transcode");
    assert_eq!(vmoe_rep.summary.arch_spec.ffn_kind, FfnKind::SparseMoe);
    assert_eq!(vmoe_rep.summary.arch_spec.experts_per_layer, 4);
    assert_eq!(vmoe_rep.summary.arch_spec.active_top_k, 4);
    assert!(vmoe_rep.slab_file_bytes.unwrap_or(0) > 0);
    assert!(vmoe_out.join("model.daehan-slab").is_file());
    let _ = LoadedSuperSlabGeneration::from_file(&vmoe_out.join("model.daehan-slab"))
        .expect("load GGUF Virtual-MoE DHSLAB02");
}

/// Build a syntactically valid GGUF v3 file whose weight tensor uses `Q2K` (valid GGUF header,
/// fails mid-stream inside `--mode native` AFTER `.tmp` file creation) to prove atomic rollback!
fn build_midstream_failing_q2k_gguf() -> Vec<u8> {
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
        push_str(buf, k);
        buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        push_str(buf, v);
    };
    let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
        push_str(buf, k);
        buf.extend_from_slice(&(GgufValueType::UInt32 as u32).to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    };

    let mut kv = Vec::new();
    push_kv_str(&mut kv, "general.architecture", "llama");
    push_kv_str(&mut kv, "general.name", "midstream-fail-q2k");
    push_kv_u32(&mut kv, "general.alignment", GGUF_DEFAULT_ALIGNMENT as u32);
    push_kv_u32(&mut kv, "llama.block_count", 1);
    push_kv_u32(&mut kv, "llama.embedding_length", 256);
    push_kv_u32(&mut kv, "llama.feed_forward_length", 256);
    push_kv_u32(&mut kv, "llama.attention.head_count", 4);
    push_kv_u32(&mut kv, "llama.attention.head_count_kv", 4);
    push_kv_u32(&mut kv, "llama.vocab_size", 32);

    // Tensor 0: valid F32 output_norm (gets written to `.model.daehan-hot.tmp.*`!).
    // Tensor 1: unsupported Q2K output.weight (triggers mid-stream transcode failure!).
    let norm_bytes = vec![0u8; 256 * 4];
    let q2k_bytes = vec![0u8; 32 * 84]; // 32 rows * (256/256)*84 B
    let align_up = |v: u64| (v + 31) & !31;
    let off0 = 0u64;
    let off1 = align_up(norm_bytes.len() as u64);

    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    out.extend_from_slice(&9u64.to_le_bytes());
    out.extend_from_slice(&kv);

    push_str(&mut out, "output_norm.weight");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&256u64.to_le_bytes());
    out.extend_from_slice(&(GgmlType::F32.as_u32()).to_le_bytes());
    out.extend_from_slice(&off0.to_le_bytes());

    push_str(&mut out, "output.weight");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&256u64.to_le_bytes());
    out.extend_from_slice(&32u64.to_le_bytes());
    out.extend_from_slice(&(GgmlType::Q2K.as_u32()).to_le_bytes());
    out.extend_from_slice(&off1.to_le_bytes());

    let data_base = align_up(out.len() as u64) as usize;
    out.resize(data_base, 0);
    out.extend_from_slice(&norm_bytes);
    let t1_start = data_base + (off1 as usize);
    out.resize(t1_start, 0);
    out.extend_from_slice(&q2k_bytes);
    out
}

#[test]
fn e2_gguf_atomic_rollback_zero_orphans_on_corrupt_or_failed_import() {
    let tmp = TempDirGuard::new("gguf_atomic_rollback");

    // Case 1: Truncated / corrupt GGUF file -> fails and leaves 0 files in output_dir.
    let spec = SyntheticGgufSpec {
        version: GGUF_VERSION_V3,
        arch: "llama".to_owned(),
        name: "corrupt-trunc".to_owned(),
        num_layers: 1,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 4,
        experts_per_layer: 0,
        active_top_k: 0,
        weight_type: GgmlType::Q5_0,
        include_tokenizer: true,
    };
    let mut corrupt = build_synthetic_gguf_bytes(&spec);
    corrupt.truncate(corrupt.len() / 2);
    let corrupt_path = tmp.path().join("corrupt.gguf");
    fs::write(&corrupt_path, &corrupt).unwrap();
    let out_corrupt = tmp.path().join("out_corrupt");
    let err1 = import_gguf_model(
        &corrupt_path,
        &out_corrupt,
        GgufImportOptions {
            mode: GgufImportMode::Native,
            target_quant: WeightQuantKind::Iq4Xs,
            ..Default::default()
        },
    )
    .expect_err("corrupt truncated GGUF must fail");
    assert!(!err1.to_string().is_empty());
    assert!(
        list_dir_entries(&out_corrupt).is_empty(),
        "corrupt GGUF import must leave 0 files, found: {:?}",
        list_dir_entries(&out_corrupt)
    );

    // Case 2: Valid header, mid-stream transcode failure AFTER opening `.tmp` -> 0 orphan files!
    let midfail_path = tmp.path().join("midfail_q2k.gguf");
    fs::write(&midfail_path, build_midstream_failing_q2k_gguf()).unwrap();
    let out_midfail = tmp.path().join("out_midfail");
    let err2 = import_gguf_model(
        &midfail_path,
        &out_midfail,
        GgufImportOptions {
            mode: GgufImportMode::Native,
            target_quant: WeightQuantKind::Iq4Xs,
            ..Default::default()
        },
    )
    .expect_err("unsupported Q2K mid-stream must fail");
    assert!(err2.to_string().contains("Q2K"));
    assert!(
        list_dir_entries(&out_midfail).is_empty(),
        "mid-stream failed GGUF import must leave 0 orphan files, found: {:?}",
        list_dir_entries(&out_midfail)
    );
}
