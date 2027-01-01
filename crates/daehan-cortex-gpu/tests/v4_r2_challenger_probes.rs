#![deny(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Gate 2 Empirical Challenger probes for R2 (`Biphasic` low-bit KV & Split-KV LSE).

use daehan_contract::{
    compute_hot_tensor_payload_crc32c, BiphasicKvConfig, HotTensorDescriptor,
    HotTensorDtype, HotTensorRole, HotWeightsHeader, KvQuantMode, HOT_LAYER_GLOBAL,
    HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
};

fn align_up_64(n: usize) -> Option<usize> {
    n.checked_add(63).map(|v| v & !63)
}
use daehan_core::forward_oracle::{
    quantize_matrix_symmetric_i8, ReferenceAttentionWeights, ReferenceModelConfig,
    ReferenceModelWeights4L,
};
use daehan_cortex_gpu::{
    attend_split_kv_lowbit_lse_reference_f32, launch_split_kv_lse_merge_f32,
    load_builtin_hot_kernels, lowbit_row_code_bytes, lowbit_row_param_f32_count,
    merge_split_kv_lse_f32, open_hot_cortex_auto, pack_lowbit_group32_f32,
    unpack_lowbit_group32_f32, HotCortexPort, HotGpuModelRuntime, KvPlacement, PagedKvDtype,
    PagedKvPool, SimHotCortex, KV_PAGE_TOKENS,
};

fn write_f32_slice_le(src: &[f32], dst: &mut [u8]) {
    for (v, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

fn build_2l_pure_gqa_hot_image(cfg: &ReferenceModelConfig) -> Vec<u8> {
    let model = ReferenceModelWeights4L::new_synthetic(cfg.clone(), 0x4242_BEEF);
    let h = cfg.hidden_dim;
    let i_dim = cfg.intermediate_dim;
    let gqa_attn_dim = cfg.gqa_attn_dim();
    let gqa_kv_dim = cfg.gqa_kv_dim();

    let mut entries: Vec<(u16, HotTensorRole, HotTensorDtype, u32, u32, u32, Vec<u8>, Vec<u8>)> =
        Vec::new();
    let push_f32 = |entries: &mut Vec<_>,
                    layer: u16,
                    role: HotTensorRole,
                    eid: u32,
                    rows: usize,
                    cols: usize,
                    vals: &[f32]| {
        let mut data = vec![0u8; vals.len() * 4];
        write_f32_slice_le(vals, &mut data);
        entries.push((
            layer,
            role,
            HotTensorDtype::F32,
            eid,
            rows as u32,
            cols as u32,
            data,
            Vec::new(),
        ));
    };
    let push_i8 = |entries: &mut Vec<_>,
                   layer: u16,
                   role: HotTensorRole,
                   eid: u32,
                   rows: usize,
                   cols: usize,
                   vals: &[f32]| {
        let (q, scales) = quantize_matrix_symmetric_i8(vals, rows, cols);
        let data: Vec<u8> = q.into_iter().map(|v| v as u8).collect();
        let mut s_bytes = vec![0u8; scales.len() * 4];
        write_f32_slice_le(&scales, &mut s_bytes);
        entries.push((
            layer,
            role,
            HotTensorDtype::I8RowScale,
            eid,
            rows as u32,
            cols as u32,
            data,
            s_bytes,
        ));
    };

    push_f32(&mut entries, HOT_LAYER_GLOBAL, HotTensorRole::FinalNorm, 0, 1, h, &model.final_norm);
    push_i8(&mut entries, HOT_LAYER_GLOBAL, HotTensorRole::LmHead, 0, cfg.vocab_size, h, &model.lm_head);
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let l = l_idx as u16;
        push_f32(&mut entries, l, HotTensorRole::LayerAttnNorm, 0, 1, h, &layer.attn_norm);
        push_f32(&mut entries, l, HotTensorRole::LayerPostAttnNorm, 0, 1, h, &layer.post_attn_norm);
        if let ReferenceAttentionWeights::Gqa {
            q_proj,
            q_gate_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            o_proj,
        } = &layer.attn
        {
            push_i8(&mut entries, l, HotTensorRole::GqaQProj, 0, gqa_attn_dim, h, q_proj);
            push_i8(&mut entries, l, HotTensorRole::GqaQGateProj, 0, gqa_attn_dim, h, q_gate_proj);
            push_i8(&mut entries, l, HotTensorRole::GqaKProj, 0, gqa_kv_dim, h, k_proj);
            push_i8(&mut entries, l, HotTensorRole::GqaVProj, 0, gqa_kv_dim, h, v_proj);
            push_f32(&mut entries, l, HotTensorRole::GqaQNorm, 0, 1, cfg.head_dim, q_norm);
            push_f32(&mut entries, l, HotTensorRole::GqaKNorm, 0, 1, cfg.head_dim, k_norm);
            push_i8(&mut entries, l, HotTensorRole::GqaOProj, 0, h, gqa_attn_dim, o_proj);
        }
        push_f32(
            &mut entries,
            l,
            HotTensorRole::MoeRouterGate,
            0,
            cfg.experts_per_layer,
            h,
            &layer.moe_router_gate,
        );
        if let Some(shared) = &layer.shared_expert {
            push_i8(&mut entries, l, HotTensorRole::SharedExpertGate, 0, i_dim, h, &shared.gate_proj);
            push_i8(&mut entries, l, HotTensorRole::SharedExpertUp, 0, i_dim, h, &shared.up_proj);
            push_i8(&mut entries, l, HotTensorRole::SharedExpertDown, 0, h, i_dim, &shared.down_proj);
        }
        if let Some(sg) = &layer.shared_expert_scalar_gate {
            push_f32(&mut entries, l, HotTensorRole::SharedExpertScalarGate, 0, 1, h, sg);
        }
        for (eid, exp) in layer.experts.iter().enumerate() {
            push_i8(&mut entries, l, HotTensorRole::HotExpertGate, eid as u32, i_dim, h, &exp.gate_proj);
            push_i8(&mut entries, l, HotTensorRole::HotExpertUp, eid as u32, i_dim, h, &exp.up_proj);
            push_i8(&mut entries, l, HotTensorRole::HotExpertDown, eid as u32, h, i_dim, &exp.down_proj);
        }
    }
    push_f32(&mut entries, HOT_LAYER_GLOBAL, HotTensorRole::TokenEmbed, 0, cfg.vocab_size, h, &model.token_embed);

    let tensor_count = entries.len();
    let header = HotWeightsHeader::new(
        cfg.vocab_size as u32,
        cfg.num_layers as u16,
        cfg.deltanet_stride as u16,
        cfg.hidden_dim as u32,
        cfg.intermediate_dim as u32,
        cfg.num_heads as u16,
        cfg.num_kv_heads as u16,
        cfg.head_dim as u16,
        cfg.rotary_dim as u16,
        cfg.delta_num_k_heads as u16,
        cfg.delta_num_v_heads as u16,
        cfg.delta_head_dim as u16,
        cfg.conv_kernel_dim as u16,
        cfg.experts_per_layer as u16,
        cfg.active_top_k as u16,
        cfg.rope_theta,
        ((cfg.rms_eps * 1e6).round() as u32).max(1),
        tensor_count as u32,
    );
    let meta_end = HOT_WEIGHTS_HEADER_SIZE + tensor_count * HOT_TENSOR_DESCRIPTOR_SIZE;
    let mut cursor = align_up_64(meta_end).unwrap();
    let mut descs = Vec::with_capacity(tensor_count);
    let mut spans = Vec::with_capacity(tensor_count);
    for (layer_idx, role, dtype, expert_id, rows, cols, data, scales) in entries {
        let data_off = cursor;
        cursor = align_up_64(cursor + data.len()).unwrap();
        let (scale_off, scale_len) = if scales.is_empty() {
            (0usize, 0u64)
        } else {
            let s_off = cursor;
            cursor = align_up_64(cursor + scales.len()).unwrap();
            (s_off, scales.len() as u64)
        };
        let crc = compute_hot_tensor_payload_crc32c(&data, &scales);
        descs.push(HotTensorDescriptor::new(
            layer_idx,
            role,
            dtype,
            expert_id,
            rows,
            cols,
            data_off as u64,
            data.len() as u64,
            scale_off as u64,
            scale_len,
            crc,
        ));
        spans.push((data_off, data, scale_off, scales));
    }
    let mut img = vec![0u8; cursor];
    img[0..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (idx, desc) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
        img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
    }
    for (data_off, data, scale_off, scales) in spans {
        img[data_off..data_off + data.len()].copy_from_slice(&data);
        if !scales.is_empty() {
            img[scale_off..scale_off + scales.len()].copy_from_slice(&scales);
        }
    }
    img
}

#[test]
fn probe_r2_pack_adversarial_nan_inf_all_equal_and_extreme_span() {
    // 1. All NaN / Inf -> must sanitize to 0.0 without NaN propagation
    let mut nan_inf = [f32::NAN; 64];
    nan_inf[0] = f32::INFINITY;
    nan_inf[1] = f32::NEG_INFINITY;
    for bits in [2u8, 3, 4] {
        let mut codes = vec![0u8; lowbit_row_code_bytes(64, bits)];
        let mut params = vec![0.0f32; lowbit_row_param_f32_count(64)];
        pack_lowbit_group32_f32(&nan_inf, bits, &mut codes, &mut params).unwrap();
        let mut dec = [1.0f32; 64];
        unpack_lowbit_group32_f32(&codes, &params, bits, &mut dec).unwrap();
        assert!(dec.iter().all(|&v| v == 0.0), "bits={bits} dec={dec:?}");
    }

    // 2. All-equal vector -> exact reconstruction
    let eq = [3.1415927f32; 64];
    for bits in [2u8, 3, 4] {
        let mut codes = vec![0u8; lowbit_row_code_bytes(64, bits)];
        let mut params = vec![0.0f32; lowbit_row_param_f32_count(64)];
        pack_lowbit_group32_f32(&eq, bits, &mut codes, &mut params).unwrap();
        let mut dec = [0.0f32; 64];
        unpack_lowbit_group32_f32(&codes, &params, bits, &mut dec).unwrap();
        assert!(dec.iter().all(|&v| (v - eq[0]).abs() < 1e-6));
    }

    // 3. Extreme finite range [-3e38, +3e38]: `max_v - min_v` overflows `f32` to `+Inf`,
    // causing `scale = 0.0` and collapsing `+3e38` to `-3e38`!
    let mut extreme = [-3.0e38f32; 32];
    extreme[31] = 3.0e38f32;
    let mut codes = vec![0u8; lowbit_row_code_bytes(32, 4)];
    let mut params = vec![0.0f32; lowbit_row_param_f32_count(32)];
    pack_lowbit_group32_f32(&extreme, 4, &mut codes, &mut params).unwrap();
    let mut dec = [0.0f32; 32];
    unpack_lowbit_group32_f32(&codes, &params, 4, &mut dec).unwrap();
    assert!(
        dec[31] > 0.0,
        "extreme finite range [-3e38, +3e38] overflowed f32 span and collapsed +3e38 to {} (scale={})",
        dec[31],
        params[0]
    );
}

#[test]
fn probe_r2_decode_lowbit_elem_nan_param_parity() {
    // Compare unpack_lowbit_group32_f32 vs attend_split_kv_lowbit_lse_reference_f32 when params contain NaN or negative scale
    let q = [1.0f32; 32];
    let k_codes = vec![0xAAu8; lowbit_row_code_bytes(32, 2)];
    let v_codes = vec![0xFFu8; lowbit_row_code_bytes(32, 2)];
    let bad_params = [f32::NAN, 1.0f32];
    let (mut out, mut m, mut l) = (vec![0.0f32; 32], vec![0.0f32; 1], vec![0.0f32; 1]);
    attend_split_kv_lowbit_lse_reference_f32(
        &q, &k_codes, &bad_params, &v_codes, &bad_params, &mut out, &mut m, &mut l, 1, 1, 1, 32, 2,
    )
    .unwrap();
    assert!(
        out.iter().all(|v| v.is_finite()),
        "NaN scale/zero_min in params leaked NaN into attend_split_kv_lowbit_lse_reference_f32: {out:?}"
    );
}

#[test]
fn probe_r2_non_aligned_seq_lens_and_sink_0_vs_4() {
    let mut sim = SimHotCortex::new(1).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let kv_dim = kv_heads * head_dim;

    for &sink_tokens in &[0usize, 4] {
        for &seq_len in &[511usize, 512, 768, 1024, 1025, 1280] {
            let mut pool = PagedKvPool::new(
                1,
                kv_heads,
                head_dim,
                PagedKvDtype::RhtInt8,
                KvPlacement::DeviceVram,
            )
            .unwrap();
            for pos in 0..seq_len {
                let k = vec![((pos % 17) as f32 - 8.0) * 0.1; kv_dim];
                let v = vec![((pos % 13) as f32 - 6.0) * 0.1; kv_dim];
                pool.write_token_kv_f32(&mut sim, 0, pos, &k, &v).unwrap();
            }
            let _rep = pool
                .demote_cold_pages_biphasic(&mut sim, sink_tokens, 512, PagedKvDtype::PackedQ3)
                .unwrap();
            let (cold, hot) = pool
                .gather_biphasic_partitions(&mut sim, 0, PagedKvDtype::PackedQ3)
                .unwrap();
            assert_eq!(
                cold.num_tokens + hot.num_tokens,
                seq_len,
                "sink={sink_tokens} seq_len={seq_len}: partition sum {} != {seq_len}",
                cold.num_tokens + hot.num_tokens
            );
            // Hot partition must always cover the last page
            assert!(hot.num_tokens > 0, "sink={sink_tokens} seq_len={seq_len}: empty hot");
            if sink_tokens == 0 && seq_len >= 768 {
                assert!(cold.num_tokens >= KV_PAGE_TOKENS);
            }
            if sink_tokens == 4 && seq_len == 768 {
                assert_eq!(cold.num_tokens, 0, "Page 0 must stay hot when sink_tokens=4");
            }
            pool.release_all(&mut sim).unwrap();
        }
    }
}

#[test]
fn probe_r2_ptx_empty_cold_and_empty_hot_partitions() {
    let mut sim = SimHotCortex::new(1).unwrap();
    sim.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut sim).unwrap();

    let (num_heads, head_dim) = (2usize, 64usize);
    let n = num_heads * head_dim;
    let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let alloc_up = |cx: &mut SimHotCortex, b: &[u8]| {
        let id = cx.alloc_device_buffer(b.len().max(64)).unwrap();
        cx.upload_device_buffer(id, 0, b).unwrap();
        id
    };

    // Pass NaN inside the empty side's o_buf to verify empty-partition guard doesn't do `0.0 * NaN = NaN`
    let o_valid = vec![1.5f32; n];
    let o_nan = vec![f32::NAN; n];
    let m_valid = vec![0.5f32; num_heads];
    let l_valid = vec![2.0f32; num_heads];
    let m_empty = vec![f32::NEG_INFINITY; num_heads];
    let l_empty = vec![0.0f32; num_heads];
    let q_gate = vec![0.0f32; n];

    let mut cpu_out = vec![0.0f32; n];
    merge_split_kv_lse_f32(
        &o_nan, &m_empty, &l_empty, &o_valid, &m_valid, &l_valid, None, &mut cpu_out, num_heads, head_dim,
    )
    .unwrap();
    assert!(cpu_out.iter().all(|v| v.is_finite()), "CPU merge leaked NaN from empty cold o_cold: {cpu_out:?}");

    let b_oc = alloc_up(&mut sim, &f32_to_bytes(&o_nan));
    let b_mc = alloc_up(&mut sim, &f32_to_bytes(&m_empty));
    let b_lc = alloc_up(&mut sim, &f32_to_bytes(&l_empty));
    let b_oh = alloc_up(&mut sim, &f32_to_bytes(&o_valid));
    let b_mh = alloc_up(&mut sim, &f32_to_bytes(&m_valid));
    let b_lh = alloc_up(&mut sim, &f32_to_bytes(&l_valid));
    let b_qg = alloc_up(&mut sim, &f32_to_bytes(&q_gate));
    let b_out = sim.alloc_device_buffer(n * 4).unwrap();

    launch_split_kv_lse_merge_f32(
        &mut sim, b_oc, 0, b_mc, 0, b_lc, 0, b_oh, 0, b_mh, 0, b_lh, 0, b_qg, 0, b_out, 0,
        num_heads, head_dim, false, 0,
    )
    .unwrap();
    let mut raw = vec![0u8; n * 4];
    sim.download_device_buffer(b_out, 0, &mut raw).unwrap();
    let gpu_out: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(gpu_out.iter().all(|v| v.is_finite()), "PTX merge leaked NaN from empty cold: {gpu_out:?}");
}

#[test]
fn probe_r2_multilayer_gqa_batched_forward_bypasses_biphasic_split_kv() {
    // 2 pure-GQA layers (`deltanet_stride = 1`), hidden_dim = 256, head_dim = 64.
    let cfg = ReferenceModelConfig {
        vocab_size: 48,
        num_layers: 2,
        deltanet_stride: 1,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 8,
        active_top_k: 4,
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
    };
    let hot = build_2l_pure_gqa_hot_image(&cfg);

    let run_seq_and_batch = |batch_tail: bool| -> Vec<Vec<f32>> {
        let mut sim = SimHotCortex::new(2).unwrap();
        sim.wake_p0_if_needed().unwrap();
        let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 1280).unwrap();
        rt.set_kv_quant_mode(&mut sim, KvQuantMode::BiphasicQ2).unwrap();
        rt.set_biphasic_kv_config(BiphasicKvConfig::new(4, 512, 2, 32));
        rt.reset_state(&mut sim).unwrap();

        let step_one = |sim: &mut SimHotCortex, rt: &mut HotGpuModelRuntime, pos: usize, tok: u32| {
            let mut h_in = vec![0.0f32; cfg.hidden_dim];
            rt.begin_token_hidden(tok, &mut h_in).unwrap();
            rt.begin_token_batch_on_device(sim, &[&h_in[..]], &[[pos as u32; 3]], 1)
                .unwrap();
            let mut topk_ids = [[0u32; 16]; 4];
            let mut topk_w = [[0.0f32; 16]; 4];
            let mut disp = [0.0f32; 4];
            for l in 0..cfg.num_layers {
                rt.run_layer_attn_and_router_topk_batch_on_device(
                    sim, l, pos, 1, cfg.active_top_k, &mut topk_ids, &mut topk_w, &mut disp,
                )
                .unwrap();
                let pairs: [(u32, f32); 2] = [(0, 0.5), (1, 0.5)];
                rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(sim, l, 1, &[&pairs[..]], true)
                    .unwrap();
                rt.enqueue_commit_layer_q24_40_on_device(sim, l, 1, None, 0).unwrap();
            }
            let mut logits = vec![0.0f32; cfg.vocab_size];
            rt.run_final_lm_head_on_device(sim, &mut logits).unwrap();
            logits
        };

        // Prefill 768 tokens (with sink=4, hot_window=512: hot_start=256, so at pos=768 cur_seq=769,
        // wait: for cold_end_pg = (hot_start / 256) >= 2 (Page 1 demoted), we need hot_start >= 512 => seq_len >= 1024!).
        // Let's use 1024 tokens sequentially so Page 1 [256..512) is demoted to PackedQ2!
        for pos in 0..1024usize {
            let _ = step_one(&mut sim, &mut rt, pos, (pos % 40) as u32);
        }

        let tail_toks = [11u32, 22, 33, 44];
        let mut out_logits = Vec::new();
        if !batch_tail {
            for (idx, &tok) in tail_toks.iter().enumerate() {
                out_logits.push(step_one(&mut sim, &mut rt, 1024 + idx, tok));
            }
        } else {
            let mut h_vecs = vec![vec![0.0f32; cfg.hidden_dim]; 4];
            let mut h_refs: Vec<&[f32]> = Vec::new();
            for (m, &tok) in tail_toks.iter().enumerate() {
                rt.begin_token_hidden(tok, &mut h_vecs[m]).unwrap();
            }
            for h in &h_vecs {
                h_refs.push(h.as_slice());
            }
            let pos_thws = [
                [1024u32; 3],
                [1025u32; 3],
                [1026u32; 3],
                [1027u32; 3],
            ];
            rt.begin_token_batch_on_device(&mut sim, &h_refs, &pos_thws, 4).unwrap();
            let mut topk_ids = [[0u32; 16]; 4];
            let mut topk_w = [[0.0f32; 16]; 4];
            let mut disp = [0.0f32; 4];
            for l in 0..cfg.num_layers {
                rt.run_layer_attn_and_router_topk_batch_on_device(
                    &mut sim, l, 1024, 4, cfg.active_top_k, &mut topk_ids, &mut topk_w, &mut disp,
                )
                .unwrap();
                let pairs: [(u32, f32); 2] = [(0, 0.5), (1, 0.5)];
                let p_refs: [&[(u32, f32)]; 4] = [&pairs, &pairs, &pairs, &pairs];
                rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut sim, l, 4, &p_refs, true)
                    .unwrap();
                rt.enqueue_commit_layer_q24_40_on_device(&mut sim, l, 4, None, 0).unwrap();
            }
            let mut logits_batch = vec![0.0f32; 4 * cfg.vocab_size];
            rt.run_final_lm_head_batch_logits_on_device(&mut sim, 4, &mut logits_batch)
                .unwrap();
            for m in 0..4 {
                out_logits.push(logits_batch[m * cfg.vocab_size..(m + 1) * cfg.vocab_size].to_vec());
            }
        }
        out_logits
    };

    let seq_logits = run_seq_and_batch(false);
    let batch_logits = run_seq_and_batch(true);
    for m in 0..4 {
        let max_diff = seq_logits[m]
            .iter()
            .zip(batch_logits[m].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "BiphasicQ2 M=4 batched forward diverged from M=1 sequential at m={m} (max_diff={max_diff}) because layer 1+ skipped Split-KV biphasic attention!"
        );
    }
}

#[test]
fn probe_r2_speculative_rejection_truncates_paged_kv_and_keeps_split_kv_active() {
    let cfg = ReferenceModelConfig {
        vocab_size: 48,
        num_layers: 2,
        deltanet_stride: 1,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 8,
        active_top_k: 4,
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
    };
    let hot = build_2l_pure_gqa_hot_image(&cfg);

    let step_one = |sim: &mut SimHotCortex, rt: &mut HotGpuModelRuntime, pos: usize, tok: u32| {
        let mut h_in = vec![0.0f32; cfg.hidden_dim];
        rt.begin_token_hidden(tok, &mut h_in).unwrap();
        rt.begin_token_batch_on_device(sim, &[&h_in[..]], &[[pos as u32; 3]], 1)
            .unwrap();
        let mut topk_ids = [[0u32; 16]; 4];
        let mut topk_w = [[0.0f32; 16]; 4];
        let mut disp = [0.0f32; 4];
        for l in 0..cfg.num_layers {
            rt.run_layer_attn_and_router_topk_batch_on_device(
                sim, l, pos, 1, cfg.active_top_k, &mut topk_ids, &mut topk_w, &mut disp,
            )
            .unwrap();
            let pairs: [(u32, f32); 2] = [(0, 0.5), (1, 0.5)];
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(sim, l, 1, &[&pairs[..]], true)
                .unwrap();
            rt.enqueue_commit_layer_q24_40_on_device(sim, l, 1, None, 0).unwrap();
        }
        let mut logits = vec![0.0f32; cfg.vocab_size];
        rt.run_final_lm_head_on_device(sim, &mut logits).unwrap();
        logits
    };

    // Reference: pure sequential 1024 + 2 accepted + 1 follow-up token under BiphasicQ2
    let mut sim_ref = SimHotCortex::new(2).unwrap();
    sim_ref.wake_p0_if_needed().unwrap();
    let mut rt_ref = HotGpuModelRuntime::load_from_bytes(&mut sim_ref, &hot, 1280).unwrap();
    rt_ref.set_kv_quant_mode(&mut sim_ref, KvQuantMode::BiphasicQ2).unwrap();
    rt_ref.set_biphasic_kv_config(BiphasicKvConfig::new(4, 512, 2, 32));
    rt_ref.reset_state(&mut sim_ref).unwrap();
    for pos in 0..1024usize {
        let _ = step_one(&mut sim_ref, &mut rt_ref, pos, (pos % 40) as u32);
    }
    let _ = step_one(&mut sim_ref, &mut rt_ref, 1024, 11);
    let _ = step_one(&mut sim_ref, &mut rt_ref, 1025, 22);
    let ref_next_logits = step_one(&mut sim_ref, &mut rt_ref, 1026, 37);

    // Speculative: prefill 1024, run m_width=4 batch at pos=1024, commit accepted_tau=2 (< 4),
    // verify paged_kv.seq_len() truncates to 1026 and Split-KV remains active for pos=1026!
    let mut sim = SimHotCortex::new(2).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 1280).unwrap();
    rt.set_kv_quant_mode(&mut sim, KvQuantMode::BiphasicQ2).unwrap();
    rt.set_biphasic_kv_config(BiphasicKvConfig::new(4, 512, 2, 32));
    rt.reset_state(&mut sim).unwrap();
    for pos in 0..1024usize {
        let _ = step_one(&mut sim, &mut rt, pos, (pos % 40) as u32);
    }

    let draft_toks = [11u32, 22, 33, 44];
    let mut h_vecs = vec![vec![0.0f32; cfg.hidden_dim]; 4];
    for (m, &tok) in draft_toks.iter().enumerate() {
        rt.begin_token_hidden(tok, &mut h_vecs[m]).unwrap();
    }
    let h_refs: Vec<&[f32]> = h_vecs.iter().map(Vec::as_slice).collect();
    let pos_thws = [[1024u32; 3], [1025u32; 3], [1026u32; 3], [1027u32; 3]];
    rt.begin_token_batch_on_device(&mut sim, &h_refs, &pos_thws, 4).unwrap();
    let mut topk_ids = [[0u32; 16]; 4];
    let mut topk_w = [[0.0f32; 16]; 4];
    let mut disp = [0.0f32; 4];
    for l in 0..cfg.num_layers {
        rt.run_layer_attn_and_router_topk_batch_on_device(
            &mut sim, l, 1024, 4, cfg.active_top_k, &mut topk_ids, &mut topk_w, &mut disp,
        )
        .unwrap();
        let pairs: [(u32, f32); 2] = [(0, 0.5), (1, 0.5)];
        let p_refs: [&[(u32, f32)]; 4] = [&pairs, &pairs, &pairs, &pairs];
        rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut sim, l, 4, &p_refs, true)
            .unwrap();
        rt.enqueue_commit_layer_q24_40_on_device(&mut sim, l, 4, None, 0).unwrap();
    }
    let mut logits_batch = vec![0.0f32; 4 * cfg.vocab_size];
    rt.run_final_lm_head_batch_logits_on_device(&mut sim, 4, &mut logits_batch)
        .unwrap();
    assert_eq!(rt.biphasic_seq_len(0), 1028);

    // Partial acceptance tau=2 < m_width=4 must truncate biphasic cache back to 1026
    rt.commit_speculative_deltanet_step_on_device(&mut sim, 4, 2).unwrap();
    assert_eq!(
        rt.biphasic_seq_len(0),
        1026,
        "accepted_tau=2 < m_width=4 must truncate biphasic_seq_len from 1028 to 1026"
    );

    // Cold PackedQ2 pages must still exist and subsequent Split-KV step at pos=1026 must match ref
    let (cold_toks, hot_toks) = rt.biphasic_partition_tokens(0);
    assert!(cold_toks >= KV_PAGE_TOKENS, "cold demoted pages lost after truncation");
    assert_eq!(cold_toks + hot_toks, 1026);
    // N-M1: host_roundtrip_count increments on demotion, and adds 0 on steady-state non-demotion decode.
    let rt_before_decode = rt.biphasic_host_roundtrip_count();
    assert!(rt_before_decode > 0, "expected host_roundtrip_count > 0 after cold page demotions");

    let got_next_logits = step_one(&mut sim, &mut rt, 1026, 37);
    assert_eq!(rt.biphasic_seq_len(0), 1027);
    assert_eq!(
        rt.biphasic_host_roundtrip_count(),
        rt_before_decode,
        "steady-state non-demotion decode must incur 0 host roundtrips"
    );
    let max_diff = ref_next_logits
        .iter()
        .zip(got_next_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "post-truncation biphasic Split-KV logits diverged from clean reference (max_diff={max_diff})"
    );
}

#[test]
fn probe_r2_cuda_long_seq_vram_reduction_zero_host_roundtrip_and_snapshot_integrity() {
    let cfg = ReferenceModelConfig {
        vocab_size: 48,
        num_layers: 2,
        deltanet_stride: 1,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 128,
        rotary_dim: 64,
        delta_num_k_heads: 2,
        delta_num_v_heads: 2,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 8,
        active_top_k: 4,
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
    };
    let hot = build_2l_pure_gqa_hot_image(&cfg);
    let max_seq_len = 2048usize;
    let run_tokens = 1536usize;

    let step_one = |cx: &mut dyn HotCortexPort, rt: &mut HotGpuModelRuntime, pos: usize, tok: u32| {
        let mut h_in = vec![0.0f32; cfg.hidden_dim];
        rt.begin_token_hidden(tok, &mut h_in).unwrap();
        rt.begin_token_batch_on_device(cx, &[&h_in[..]], &[[pos as u32; 3]], 1)
            .unwrap();
        let mut topk_ids = [[0u32; 16]; 4];
        let mut topk_w = [[0.0f32; 16]; 4];
        let mut disp = [0.0f32; 4];
        for l in 0..cfg.num_layers {
            rt.run_layer_attn_and_router_topk_batch_on_device(
                cx, l, pos, 1, cfg.active_top_k, &mut topk_ids, &mut topk_w, &mut disp,
            )
            .unwrap();
            let pairs: [(u32, f32); 2] = [(0, 0.5), (1, 0.5)];
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(cx, l, 1, &[&pairs[..]], true)
                .unwrap();
            rt.enqueue_commit_layer_q24_40_on_device(cx, l, 1, None, 0).unwrap();
        }
        let mut logits = vec![0.0f32; cfg.vocab_size];
        rt.run_final_lm_head_on_device(cx, &mut logits).unwrap();
        logits
    };

    // N-M1: run on real CUDA when available (prefer_sim = false); fallback to Sim only if CUDA absent.
    let mut cortex = open_hot_cortex_auto(false, 2).unwrap_or_else(|_| {
        Box::new(SimHotCortex::new(2).expect("SimHotCortex"))
    });
    cortex.wake_p0_if_needed().unwrap();

    // Baseline RhtInt8 allocated KV VRAM
    let mut rt_i8 = HotGpuModelRuntime::load_from_bytes(cortex.as_mut(), &hot, max_seq_len).unwrap();
    rt_i8.set_kv_quant_mode(cortex.as_mut(), KvQuantMode::RhtInt8).unwrap();
    let i8_kv_bytes = rt_i8.kv_cache_allocated_bytes();
    rt_i8.release(cortex.as_mut()).unwrap();

    // BiphasicQ2 over 1536 tokens (>1024 -> 3 cold PackedQ2 pages per layer)
    let mut rt_bi = HotGpuModelRuntime::load_from_bytes(cortex.as_mut(), &hot, max_seq_len).unwrap();
    rt_bi.set_kv_quant_mode(cortex.as_mut(), KvQuantMode::BiphasicQ2).unwrap();
    rt_bi.set_biphasic_kv_config(BiphasicKvConfig::new(4, 512, 2, 32));
    rt_bi.reset_state(cortex.as_mut()).unwrap();

    let mut token_ids = Vec::with_capacity(run_tokens);
    for pos in 0..run_tokens {
        let tok = (pos % 40) as u32;
        token_ids.push(tok);
        let _ = step_one(cortex.as_mut(), &mut rt_bi, pos, tok);
    }

    // H4: Biphasic KV VRAM MUST be strictly less than RhtInt8 at 1536 tokens
    let bi_kv_bytes = rt_bi.kv_cache_allocated_bytes();
    assert!(
        bi_kv_bytes < i8_kv_bytes,
        "H4: BiphasicQ2 KV VRAM ({bi_kv_bytes} B) must be strictly less than RhtInt8 ({i8_kv_bytes} B)"
    );

    // H5 / N-M1: 3 cold pages demoted per layer; demotions increment host_roundtrip_count,
    // while steady-state non-demotion decode adds 0 host roundtrips.
    assert_eq!(rt_bi.biphasic_cold_page_count(0), 3);
    assert_eq!(rt_bi.biphasic_cold_page_count(1), 3);
    let rt_after_demotions = rt_bi.biphasic_host_roundtrip_count();
    assert!(
        rt_after_demotions >= 6,
        "N-M1: expected host_roundtrip_count >= 6 after 6 cold page demotions, got {rt_after_demotions}"
    );

    // L4: snapshot has 0 flat int8 KV duplication and full biphasic_kv_layers
    let snap = rt_bi
        .snapshot_prefix_state(cortex.as_mut(), &token_ids, &[], &[])
        .unwrap();
    assert_eq!(snap.gqa_kv_layers.len(), 2);
    assert!(snap.gqa_kv_layers.iter().all(|(_, k, v)| k.is_empty() && v.is_empty()));
    assert!(snap.gqa_kv_scales.is_empty());
    assert!(snap.gqa_kv_fallback.is_empty());
    assert_eq!(snap.biphasic_kv_layers.len(), 2);
    for bl in &snap.biphasic_kv_layers {
        let sum_toks: usize = bl.page_valid_tokens.iter().map(|&v| usize::from(v)).sum();
        assert_eq!(sum_toks, run_tokens);
    }

    // Reference next-token logits before restore (steady-state non-demotion decode -> 0 new roundtrips)
    let ref_next = step_one(cortex.as_mut(), &mut rt_bi, run_tokens, 37);
    assert_eq!(
        rt_bi.biphasic_host_roundtrip_count(),
        rt_after_demotions,
        "N-M1: steady-state non-demotion decode must incur 0 host roundtrips"
    );

    // H3: empty biphasic_kv_layers must be REJECTED
    let mut empty_snap = snap.clone();
    empty_snap.biphasic_kv_layers.clear();
    empty_snap.snapshot_crc32c = empty_snap.compute_crc32c();
    assert!(
        rt_bi.restore_prefix_state(cortex.as_mut(), &empty_snap).is_err(),
        "H3: restore_prefix_state must reject empty biphasic_kv_layers in biphasic mode"
    );

    // H3: mismatched valid_tokens sum must be REJECTED
    let mut bad_sum_snap = snap.clone();
    bad_sum_snap.biphasic_kv_layers[0].page_valid_tokens[0] = 200;
    bad_sum_snap.snapshot_crc32c = bad_sum_snap.compute_crc32c();
    assert!(
        rt_bi.restore_prefix_state(cortex.as_mut(), &bad_sum_snap).is_err(),
        "H3: restore_prefix_state must reject biphasic_kv_layers not covering seq_len"
    );

    // Valid restore into fresh runtime must reproduce next-token logits bit-for-bit
    let mut rt_restored =
        HotGpuModelRuntime::load_from_bytes(cortex.as_mut(), &hot, max_seq_len).unwrap();
    rt_restored
        .set_kv_quant_mode(cortex.as_mut(), KvQuantMode::BiphasicQ2)
        .unwrap();
    rt_restored.set_biphasic_kv_config(BiphasicKvConfig::new(4, 512, 2, 32));
    rt_restored
        .restore_prefix_state(cortex.as_mut(), &snap)
        .unwrap();
    let got_next = step_one(cortex.as_mut(), &mut rt_restored, run_tokens, 37);
    let max_diff = ref_next
        .iter()
        .zip(got_next.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "restored >1024-token demoted biphasic runtime diverged (max_diff={max_diff})"
    );

    // N-M4: restoring a snapshot ending in a partial cold page (valid_tokens < 256), writing more
    // tokens, and re-exporting must succeed (trailing partial cold page re-promoted to hot RhtInt8).
    let mut partial_cold_snap = snap.clone();
    partial_cold_snap.seq_len = 300;
    partial_cold_snap.token_ids.truncate(300);
    for bl in &mut partial_cold_snap.biphasic_kv_layers {
        // Keep page 0 (hot sink, 256) and truncate page 1 (cold PackedQ2) to 44 valid tokens.
        bl.page_dtypes.truncate(2);
        bl.page_valid_tokens = vec![256, 44];
        bl.page_payloads.truncate(2);
    }
    partial_cold_snap.snapshot_crc32c = partial_cold_snap.compute_crc32c();
    rt_restored
        .restore_prefix_state(cortex.as_mut(), &partial_cold_snap)
        .expect("N-M4: restore partial trailing cold page must succeed");
    let _ = step_one(cortex.as_mut(), &mut rt_restored, 300, 19);
    let mut extended_toks = partial_cold_snap.token_ids.clone();
    extended_toks.push(19);
    let reexported = rt_restored
        .snapshot_prefix_state(cortex.as_mut(), &extended_toks, &[], &[])
        .expect("N-M4: re-export after writing past partial cold page must succeed");
    rt_restored
        .restore_prefix_state(cortex.as_mut(), &reexported)
        .expect("N-M4: re-restoring re-exported snapshot must succeed");

    rt_bi.release(cortex.as_mut()).unwrap();
    rt_restored.release(cortex.as_mut()).unwrap();
}
