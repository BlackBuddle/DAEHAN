// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Declarative zero-conversion [`UniversalGraphRuntime`] executing arbitrary
//! [`daehan_contract::NeuralGraphSpec`] backbones directly from `.safetensors` + `config.json` +
//! `tokenizer.json` + optional generalized `M03` `DHPLE001` (`X04`/`X05`; `0` unsafe, network air-gapped).

use std::fs;
use std::path::Path;
use std::time::Instant;

use daehan_contract::{NeuralGraphSpec, ResidualBusKind};
use daehan_core::{
    check_stop_sequences, deltanet_conv1d_silu_step_f32, format_chat_prompt,
    gated_deltanet_step_f32, gated_deltanet_step_sigmoid_f32_with_scratch, parse_json,
    sample_token_f32, sample_token_top_p_f32, JsonValue, PlannerGeometry, StopMatchOutcome,
    UniversalTokenizer,
};
use daehan_slab::{DirectSafetensorsMount, PleDirectStore, DEFAULT_PLE_FILENAME};

use crate::graph_ops::{
    build_layer_pass_schedule, eval_channel_mixer_f32, matvec_f32_rowmajor,
    mla_absorbed_latent_step_f32, rmsnorm_f32_mode, sigmoid_f32, silu_f32, sliding_gqa_step_f32,
    GqaWeights, MlaAbsorbedWeights,
};
use crate::graph_ops_ssm::{
    kda_linear_attn_step_f32, mamba2_ssm_step_f32, short_gated_conv_step_f32, KdaLinearAttnWeights,
    Mamba2SsmWeights, ShortGatedConvWeights,
};
use crate::universal_runtime_loader::{
    allocate_slot_states, load_universal_layers, req_vec, HcFinalWeights, HcSublayerWeights,
    SeqMixerWeights, UniversalLayerWeights,
};

pub use crate::universal_runtime_loader::{UniversalGraphStateSnapshot, UniversalSlotState};

/// Turn output returned by [`UniversalGraphRuntime::generate_turn_with_options`] (decoupled from
/// `composable_engine` so module dependency remains strictly unidirectional).
#[derive(Debug, Clone)]
pub struct UniversalTurnOutput {
    pub prompt_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub response_text: String,
    pub elapsed_ms: f64,
    pub finish_by_stop: bool,
    pub first_token_logits: Vec<f32>,
}

fn hc_pre_mix_f32(
    streams: &[f32],
    w: &HcSublayerWeights,
    c: usize,
    h: usize,
    r: usize,
    eps: f32,
    zero_centered: bool,
) -> Vec<f32> {
    let flat = c * h;
    let mut normed = vec![0.0f32; flat];
    for s in 0..c {
        rmsnorm_f32_mode(
            &streams[s * h..(s + 1) * h],
            &w.norm_w,
            eps,
            zero_centered,
            &mut normed[s * h..(s + 1) * h],
        );
    }
    let mut low = vec![0.0f32; r];
    matvec_f32_rowmajor(&w.w_down, r, flat, &normed, &mut low);
    for v in &mut low {
        *v = silu_f32(*v);
    }
    let mut alpha = vec![0.0f32; c];
    matvec_f32_rowmajor(&w.w_up, c, r, &low, &mut alpha);
    for v in &mut alpha {
        *v = sigmoid_f32(*v);
    }
    let mut mixed = vec![0.0f32; h];
    for s in 0..c {
        let a = alpha[s];
        for i in 0..h {
            mixed[i] += a * streams[s * h + i];
        }
    }
    mixed
}

fn hc_post_inject_f32(streams: &mut [f32], sub_out: &[f32], w: &HcSublayerWeights, c: usize, h: usize) {
    let mut beta = vec![0.0f32; c];
    matvec_f32_rowmajor(&w.w_inject, c, h, sub_out, &mut beta);
    for s in 0..c {
        let b = sigmoid_f32(beta[s]);
        for i in 0..h {
            streams[s * h + i] += b * sub_out[i];
        }
    }
}

const CANONICAL_EOS_MARKERS: &[&str] = &[
    "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "</s>", "<end_of_turn>", "<|end|>",
];

fn push_json_eos_ids(val: &JsonValue, out: &mut Vec<u32>) {
    match val {
        JsonValue::Int(i) if *i >= 0 => {
            if let Ok(id) = u32::try_from(*i) { out.push(id); }
        }
        JsonValue::Array(arr) => {
            for elem in arr {
                if let JsonValue::Int(i) = elem {
                    if let Ok(id) = u32::try_from(*i) { out.push(id); }
                }
            }
        }
        _ => {}
    }
}

fn collect_eos_token_ids(model_dir: &Path, tok_json: &str, tokenizer: &UniversalTokenizer) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    let mut markers: Vec<String> = CANONICAL_EOS_MARKERS.iter().map(|&s| s.to_owned()).collect();
    for fname in ["config.json", "generation_config.json", "tokenizer_config.json"] {
        let Ok(raw) = fs::read_to_string(model_dir.join(fname)) else { continue };
        let Ok(root) = parse_json(&raw) else { continue };
        for cont in [Some(&root), root.get("text_config")].into_iter().flatten() {
            for key in ["eos_token_id", "eos_token_ids"] {
                if let Some(v) = cont.get(key) { push_json_eos_ids(v, &mut ids); }
            }
            match cont.get("eos_token") {
                Some(JsonValue::String(s)) if !s.is_empty() => markers.push(s.clone()),
                Some(JsonValue::Object(_)) => {
                    if let Some(s) = cont.get("eos_token").and_then(|o| o.get("content")).and_then(JsonValue::as_str) {
                        if !s.is_empty() { markers.push(s.to_owned()); }
                    }
                }
                _ => {}
            }
        }
    }
    if let UniversalTokenizer::ByteLevelBpe(ref codec) = tokenizer {
        for m in &markers {
            if let Some(id) = codec.token_to_id(m) { ids.push(id); }
        }
    }
    if let Ok(root) = parse_json(tok_json) {
        if let Some(JsonValue::Array(added)) = root.get("added_tokens") {
            for item in added {
                if let (Some(c), Some(JsonValue::Int(i))) = (item.get("content").and_then(JsonValue::as_str), item.get("id")) {
                    if let Ok(id) = u32::try_from(*i) {
                        if markers.iter().any(|m| m == c) { ids.push(id); }
                    }
                }
            }
        }
        match root.get("model").and_then(|m| m.get("vocab")) {
            Some(JsonValue::Object(entries)) => {
                for (tok, v) in entries {
                    if let JsonValue::Int(i) = v {
                        if let Ok(id) = u32::try_from(*i) {
                            if markers.iter().any(|m| m == tok) { ids.push(id); }
                        }
                    }
                }
            }
            Some(JsonValue::Array(entries)) => {
                for (idx, item) in entries.iter().enumerate() {
                    if let JsonValue::Array(pair) = item {
                        if pair.first().and_then(JsonValue::as_str).is_some_and(|t| markers.iter().any(|m| m == t)) {
                            if let Ok(id) = u32::try_from(idx) { ids.push(id); }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Declarative zero-conversion runtime executing arbitrary [`NeuralGraphSpec`] checkpoints.
pub struct UniversalGraphRuntime {
    spec: NeuralGraphSpec,
    planner_geometry: PlannerGeometry,
    tokenizer: UniversalTokenizer,
    eos_token_ids: Vec<u32>,
    embed_tokens: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    hc_final: Option<HcFinalWeights>,
    layers: Vec<UniversalLayerWeights>,
    schedule: Vec<(usize, usize)>,
    slot_states: Vec<UniversalSlotState>,
    ple_store: Option<PleDirectStore>,
    rope_theta: f32,
    zero_centered_rms: bool,
    use_geglu: bool,
    deltanet_sigmoid_gate: bool,
    max_seq_len: usize,
    pos: usize,
    prev_tok1: u64,
    prev_tok2: u64,
    seg_pos: usize,
    last_hidden: Vec<f32>,
}

impl UniversalGraphRuntime {
    /// Zero-conversion load directly from a HF-style directory (`config.json` + `.safetensors` +
    /// `tokenizer.json` + optional generalized `M03` `model.daehan-ple`).
    pub fn load_from_dir(model_dir: &Path, max_seq_len: usize) -> Result<Self, String> {
        if max_seq_len == 0 {
            return Err("max_seq_len must be >= 1".to_owned());
        }
        let mount = DirectSafetensorsMount::open(model_dir, max_seq_len, 128.min(max_seq_len), 2)
            .map_err(|e| e.to_string())?;
        let spec = mount.neural_graph().clone();
        let planner_geometry = mount.report().planner_geometry;

        let tok_path = model_dir.join("tokenizer.json");
        let tok_json = fs::read_to_string(&tok_path)
            .map_err(|e| format!("read '{}': {e}", tok_path.display()))?;
        let tokenizer = UniversalTokenizer::from_tokenizer_json(&tok_json)
            .map_err(|e| format!("parse '{}': {e}", tok_path.display()))?;
        let eos_token_ids = collect_eos_token_ids(model_dir, &tok_json, &tokenizer);

        let embed_tokens = req_vec(&mount, "model.embed_tokens.weight")?;
        let final_norm = req_vec(&mount, "model.norm.weight")?;
        let lm_head = if mount.has_tensor("lm_head.weight") {
            req_vec(&mount, "lm_head.weight")?
        } else {
            embed_tokens.clone()
        };
        let hc_final = if mount.has_tensor("model.hc_final.norm.weight") {
            Some(HcFinalWeights {
                norm_w: req_vec(&mount, "model.hc_final.norm.weight")?,
                w_down: req_vec(&mount, "model.hc_final.down.weight")?,
                w_up: req_vec(&mount, "model.hc_final.up.weight")?,
            })
        } else {
            None
        };

        let zero_centered_rms = matches!(
            spec.family_id.as_str(),
            "qwen4_moe" | "qwen4_exp" | "gemma2" | "gemma3_text"
        );
        let use_geglu = matches!(spec.family_id.as_str(), "gemma2" | "gemma3_text");
        let deltanet_sigmoid_gate = matches!(spec.family_id.as_str(), "qwen4_moe" | "qwen4_exp");

        let layers = load_universal_layers(&mount, &spec)?;
        let schedule = build_layer_pass_schedule(spec.layers.len(), spec.residual_bus);
        let slot_states = allocate_slot_states(&spec, &schedule, max_seq_len);

        let ple_path = model_dir.join(DEFAULT_PLE_FILENAME);
        let ple_store = if ple_path.is_file() {
            Some(
                PleDirectStore::open_read_only(&ple_path, false, 16_384.0, 2048.0, 0.0, Some(64))
                    .map_err(|e| format!("open DHPLE001 '{}': {e}", ple_path.display()))?,
            )
        } else {
            None
        };

        let h_dim = spec.hidden_size as usize;
        Ok(Self {
            spec,
            planner_geometry,
            tokenizer,
            eos_token_ids,
            embed_tokens,
            final_norm,
            lm_head,
            hc_final,
            layers,
            schedule,
            slot_states,
            ple_store,
            rope_theta: 10_000.0,
            zero_centered_rms,
            use_geglu,
            deltanet_sigmoid_gate,
            max_seq_len,
            pos: 0,
            prev_tok1: 0,
            prev_tok2: 0,
            seg_pos: 0,
            last_hidden: vec![0.0f32; h_dim],
        })
    }

    #[must_use]
    pub fn neural_graph(&self) -> &NeuralGraphSpec {
        &self.spec
    }

    #[must_use]
    pub fn planner_geometry(&self) -> &PlannerGeometry {
        &self.planner_geometry
    }

    #[must_use]
    pub fn tokenizer(&self) -> &UniversalTokenizer {
        &self.tokenizer
    }

    /// Resolved EOS stop token IDs loaded from tokenizer/config metadata.
    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    #[must_use]
    pub fn last_hidden(&self) -> &[f32] {
        &self.last_hidden
    }

    pub fn reset_state(&mut self) {
        for s in &mut self.slot_states {
            s.clear();
        }
        self.pos = 0;
        self.prev_tok1 = 0;
        self.prev_tok2 = 0;
        self.seg_pos = 0;
        self.last_hidden.fill(0.0);
    }

    /// Capture an exact CRC32C-sealed snapshot of all recurrent/KV/conv states (`0.0` drift).
    #[must_use]
    pub fn snapshot_state(&self) -> UniversalGraphStateSnapshot {
        let mut snap = UniversalGraphStateSnapshot {
            pos: self.pos,
            prev_tok1: self.prev_tok1,
            prev_tok2: self.prev_tok2,
            seg_pos: self.seg_pos,
            slot_states: self.slot_states.clone(),
            snapshot_crc32c: 0,
        };
        snap.snapshot_crc32c = snap.compute_crc32c();
        snap
    }

    /// Restore a previously captured [`UniversalGraphStateSnapshot`] fail-closed.
    pub fn restore_state(&mut self, snap: &UniversalGraphStateSnapshot) -> Result<(), String> {
        if !snap.verify_crc32c() {
            return Err("UniversalGraphStateSnapshot CRC32C mismatch".to_owned());
        }
        if snap.slot_states.len() != self.slot_states.len() {
            return Err("UniversalGraphStateSnapshot slot count mismatch".to_owned());
        }
        self.slot_states = snap.slot_states.clone();
        self.pos = snap.pos;
        self.prev_tok1 = snap.prev_tok1;
        self.prev_tok2 = snap.prev_tok2;
        self.seg_pos = snap.seg_pos;
        Ok(())
    }

    /// Execute one full-graph forward step for `token_id` at causal `seq_pos`, returning logits.
    pub fn forward_token_logits(&mut self, token_id: u32, seq_pos: usize) -> Result<Vec<f32>, String> {
        if seq_pos >= self.max_seq_len {
            return Err(format!("seq_pos {seq_pos} >= max_seq_len {}", self.max_seq_len));
        }
        let h_dim = self.spec.hidden_size as usize;
        let vocab = self.spec.vocab_size as usize;
        let tid = (token_id as usize).min(vocab.saturating_sub(1));
        let mut hidden = self.embed_tokens[tid * h_dim..(tid + 1) * h_dim].to_vec();

        let (hc_streams_cnt, hc_lowrank) = match self.spec.residual_bus {
            ResidualBusKind::HyperConnections { streams, lowrank } => {
                (usize::from(streams), usize::from(lowrank))
            }
            _ => (1, 0),
        };
        let mut hc_streams = if hc_streams_cnt > 1 {
            let mut s = vec![0.0f32; hc_streams_cnt * h_dim];
            for c in 0..hc_streams_cnt {
                s[c * h_dim..(c + 1) * h_dim].copy_from_slice(&hidden);
            }
            s
        } else {
            Vec::new()
        };

        let ple_vec = if let Some(ref mut ple_store) = self.ple_store {
            let n = (ple_store.header().total_heads as usize) * (ple_store.header().head_dim as usize);
            let mut buf = vec![0.0f32; n];
            ple_store
                .lookup_token_ple_generic_into(
                    u64::from(token_id),
                    self.prev_tok1,
                    self.prev_tok2,
                    self.seg_pos,
                    &mut buf,
                )
                .map_err(|e| format!("M03 PLE lookup failed: {e}"))?;
            Some(buf)
        } else {
            None
        };

        let mut normed = vec![0.0f32; h_dim];
        let mut sub_out = vec![0.0f32; h_dim];
        let mut ffn_out = vec![0.0f32; h_dim];

        for slot_idx in 0..self.schedule.len() {
            let (_pass_idx, l_idx) = self.schedule[slot_idx];
            let ld = self.spec.layers[l_idx];
            let lw = &self.layers[l_idx];

            if ld.has_ple_or_engram {
                if let (Some(ref pv), Some(ref pproj)) = (&ple_vec, &lw.ple_proj) {
                    let mut ple_delta = vec![0.0f32; h_dim];
                    matvec_f32_rowmajor(pproj, h_dim, pv.len(), pv, &mut ple_delta);
                    if hc_streams_cnt > 1 {
                        for c in 0..hc_streams_cnt {
                            for i in 0..h_dim {
                                hc_streams[c * h_dim + i] += ple_delta[i];
                            }
                        }
                    } else {
                        for i in 0..h_dim {
                            hidden[i] += ple_delta[i];
                        }
                    }
                }
            }

            let seq_in = if hc_streams_cnt > 1 {
                lw.hc_attn.as_ref().map_or_else(
                    || hc_streams[0..h_dim].to_vec(),
                    |w| hc_pre_mix_f32(&hc_streams, w, hc_streams_cnt, h_dim, hc_lowrank, ld.norm_eps, self.zero_centered_rms),
                )
            } else {
                hidden.clone()
            };
            rmsnorm_f32_mode(&seq_in, &lw.attn_norm, ld.norm_eps, self.zero_centered_rms, &mut normed);

            sub_out.fill(0.0);
            eval_seq_mixer_slot(
                &lw.seq_mixer,
                &mut self.slot_states[slot_idx],
                &normed,
                seq_pos,
                self.rope_theta,
                ld.norm_eps,
                self.zero_centered_rms,
                self.deltanet_sigmoid_gate,
                ld.softcap,
                &mut sub_out,
            )?;

            if hc_streams_cnt > 1 {
                if let Some(ref w) = lw.hc_attn {
                    hc_post_inject_f32(&mut hc_streams, &sub_out, w, hc_streams_cnt, h_dim);
                } else {
                    for c in 0..hc_streams_cnt {
                        for i in 0..h_dim {
                            hc_streams[c * h_dim + i] += sub_out[i];
                        }
                    }
                }
            } else {
                for i in 0..h_dim {
                    hidden[i] += sub_out[i];
                }
            }

            let ffn_in = if hc_streams_cnt > 1 {
                lw.hc_ffn.as_ref().map_or_else(
                    || hc_streams[0..h_dim].to_vec(),
                    |w| hc_pre_mix_f32(&hc_streams, w, hc_streams_cnt, h_dim, hc_lowrank, ld.norm_eps, self.zero_centered_rms),
                )
            } else {
                hidden.clone()
            };
            rmsnorm_f32_mode(&ffn_in, &lw.post_attn_norm, ld.norm_eps, self.zero_centered_rms, &mut normed);
            eval_channel_mixer_f32(
                ld.channel_mixer,
                &normed,
                self.use_geglu,
                lw.router_gate.as_deref(),
                &lw.experts,
                lw.shared_expert.as_ref(),
                &mut ffn_out,
            )?;

            if hc_streams_cnt > 1 {
                if let Some(ref w) = lw.hc_ffn {
                    hc_post_inject_f32(&mut hc_streams, &ffn_out, w, hc_streams_cnt, h_dim);
                } else {
                    for c in 0..hc_streams_cnt {
                        for i in 0..h_dim {
                            hc_streams[c * h_dim + i] += ffn_out[i];
                        }
                    }
                }
            } else {
                for i in 0..h_dim {
                    hidden[i] += ffn_out[i];
                }
            }
        }

        if hc_streams_cnt > 1 {
            if let Some(ref hcf) = self.hc_final {
                let tmp_w = HcSublayerWeights {
                    norm_w: hcf.norm_w.clone(),
                    w_down: hcf.w_down.clone(),
                    w_up: hcf.w_up.clone(),
                    w_inject: vec![0.0f32; hc_streams_cnt * h_dim],
                };
                hidden = hc_pre_mix_f32(
                    &hc_streams, &tmp_w, hc_streams_cnt, h_dim, hc_lowrank,
                    self.spec.layers[0].norm_eps, self.zero_centered_rms,
                );
            } else {
                hidden.fill(0.0);
                let inv_c = 1.0f32 / (hc_streams_cnt as f32);
                for c in 0..hc_streams_cnt {
                    for i in 0..h_dim {
                        hidden[i] += hc_streams[c * h_dim + i] * inv_c;
                    }
                }
            }
        }

        self.prev_tok2 = self.prev_tok1;
        self.prev_tok1 = u64::from(token_id);
        self.seg_pos = self.seg_pos.saturating_add(1);
        self.pos = seq_pos + 1;

        rmsnorm_f32_mode(&hidden, &self.final_norm, self.spec.layers[0].norm_eps, self.zero_centered_rms, &mut normed);
        self.last_hidden.copy_from_slice(&normed);
        let mut logits = vec![0.0f32; vocab];
        matvec_f32_rowmajor(&self.lm_head, vocab, h_dim, &normed, &mut logits);
        Ok(logits)
    }

    /// Execute a formatted prompt turn using [`format_chat_prompt`] and [`UniversalTokenizer`].
    pub fn generate_turn_with_options(
        &mut self,
        system_prompt: Option<&str>,
        user_prompt: &str,
        enable_thinking: bool,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_sequences: &[String],
        seed: Option<u64>,
        mut on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<UniversalTurnOutput, String> {
        let t0 = Instant::now();
        self.reset_state();
        let formatted = format_chat_prompt(
            self.spec.chat_dialect, system_prompt, &[], user_prompt, enable_thinking,
        );
        let mut prompt_ids = self.tokenizer.encode(&formatted);
        if prompt_ids.is_empty() {
            prompt_ids.push(0);
        }
        let prompt_len = prompt_ids.len();
        let mut logits = Vec::new();
        for (idx, &tok) in prompt_ids.iter().enumerate() {
            logits = self.forward_token_logits(tok, idx)?;
        }
        let first_token_logits = logits.clone();
        let mut generated_ids = Vec::with_capacity(max_new_tokens);
        let mut rng_state = seed.unwrap_or(0xDAE4_A101_0000_0001).max(1);
        let mut finish_by_stop = false;
        let mut stop_truncated_text: Option<String> = None;

        for step in 0..max_new_tokens {
            let next_tok = if temperature <= 0.0 {
                sample_token_f32(&logits, 0.0)
            } else {
                sample_token_top_p_f32(&logits, temperature, top_p, &mut rng_state)
            };
            if self.eos_token_ids.contains(&next_tok) {
                finish_by_stop = true;
                break;
            }
            generated_ids.push(next_tok);
            let decoded_all = self.tokenizer.decode(&generated_ids).unwrap_or_default();
            if let StopMatchOutcome::Matched { prefix_len, .. } =
                check_stop_sequences(&decoded_all, stop_sequences)
            {
                let cut = prefix_len.min(decoded_all.len());
                stop_truncated_text = Some(decoded_all[..cut].to_owned());
                finish_by_stop = true;
                break;
            }
            if let Some(cb) = on_token.as_mut() {
                let piece = self.tokenizer.decode(&[next_tok]).unwrap_or_default();
                if !cb(next_tok, &piece, prompt_len, step + 1) {
                    break;
                }
            }
            if step + 1 < max_new_tokens {
                logits = self.forward_token_logits(next_tok, prompt_len + step)?;
            }
        }
        let response_text = stop_truncated_text
            .unwrap_or_else(|| self.tokenizer.decode(&generated_ids).unwrap_or_default());
        Ok(UniversalTurnOutput {
            prompt_tokens: prompt_len,
            generated_ids,
            response_text,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            finish_by_stop,
            first_token_logits,
        })
    }
}

fn eval_seq_mixer_slot(
    weights: &SeqMixerWeights,
    state: &mut UniversalSlotState,
    normed: &[f32],
    seq_pos: usize,
    rope_theta: f32,
    eps: f32,
    zero_centered: bool,
    deltanet_sigmoid_gate: bool,
    softcap: Option<f32>,
    sub_out: &mut [f32],
) -> Result<(), String> {
    let h_dim = normed.len();
    match (weights, state) {
        (
            SeqMixerWeights::Gqa {
                n_heads, n_kv_heads, head_dim, rotary_dim, q_proj, q_gate_proj, k_proj, v_proj,
                o_proj, q_norm, k_norm,
            },
            UniversalSlotState::Gqa(st),
        ) => sliding_gqa_step_f32(
            normed,
            &GqaWeights {
                n_heads: *n_heads, n_kv_heads: *n_kv_heads, head_dim: *head_dim,
                rotary_dim: *rotary_dim, q_proj, q_gate_proj: q_gate_proj.as_deref(),
                k_proj, v_proj, o_proj, q_norm: q_norm.as_deref(), k_norm: k_norm.as_deref(),
            },
            st, seq_pos, rope_theta, eps, zero_centered, softcap, sub_out,
        ),
        (
            SeqMixerWeights::Mla {
                n_heads, q_lora, kv_lora, qk_nope, qk_rope, v_head, q_proj, q_a_norm, q_b_proj,
                kv_a_proj, kv_a_norm, w_uk, w_uv, o_proj,
            },
            UniversalSlotState::Mla(st),
        ) => mla_absorbed_latent_step_f32(
            normed,
            &MlaAbsorbedWeights {
                n_heads: *n_heads, q_lora: *q_lora, kv_lora: *kv_lora, qk_nope: *qk_nope,
                qk_rope: *qk_rope, v_head: *v_head, q_proj, q_a_norm: q_a_norm.as_deref(),
                q_b_proj: q_b_proj.as_deref(), kv_a_proj, kv_a_norm, w_uk, w_uv, o_proj,
            },
            st, seq_pos, rope_theta, eps, softcap, sub_out,
        ),
        (
            SeqMixerWeights::DeltaNet {
                n_k_heads, n_v_heads, head_dim, conv_k, in_proj_qkv, conv1d_w, in_proj_z,
                in_proj_b, in_proj_a, a_log, dt_bias, gated_norm, o_proj,
            },
            UniversalSlotState::DeltaNet { conv_state, recurrent_state },
        ) => {
            let conv_dim = (2 * n_k_heads + n_v_heads) * head_dim;
            let v_dim = n_v_heads * head_dim;
            let mut qkv = vec![0.0f32; conv_dim];
            matvec_f32_rowmajor(in_proj_qkv, conv_dim, h_dim, normed, &mut qkv);
            let mut conv_out = vec![0.0f32; conv_dim];
            deltanet_conv1d_silu_step_f32(&qkv, conv1d_w, conv_state, conv_dim, *conv_k, &mut conv_out);
            let mut z = vec![0.0f32; v_dim];
            let mut b_p = vec![0.0f32; *n_v_heads];
            let mut a_p = vec![0.0f32; *n_v_heads];
            matvec_f32_rowmajor(in_proj_z, v_dim, h_dim, normed, &mut z);
            matvec_f32_rowmajor(in_proj_b, *n_v_heads, h_dim, normed, &mut b_p);
            matvec_f32_rowmajor(in_proj_a, *n_v_heads, h_dim, normed, &mut a_p);
            let mut dn_out = vec![0.0f32; v_dim];
            if deltanet_sigmoid_gate {
                let mut qn = vec![0.0f32; *head_dim];
                let mut kn = vec![0.0f32; *head_dim];
                let mut oh = vec![0.0f32; *head_dim];
                gated_deltanet_step_sigmoid_f32_with_scratch(
                    &conv_out, &z, &b_p, &a_p, a_log, dt_bias, gated_norm, recurrent_state,
                    *n_k_heads, *n_v_heads, *head_dim, eps, &mut dn_out, &mut qn, &mut kn, &mut oh,
                );
            } else {
                gated_deltanet_step_f32(
                    &conv_out, &z, &b_p, &a_p, a_log, dt_bias, gated_norm, recurrent_state,
                    *n_k_heads, *n_v_heads, *head_dim, eps, &mut dn_out,
                );
            }
            matvec_f32_rowmajor(o_proj, h_dim, v_dim, &dn_out, sub_out);
            Ok(())
        }
        (
            SeqMixerWeights::Kda {
                n_heads, head_dim, conv_k, in_proj_qkv, conv1d_w, in_proj_decay, in_proj_z,
                a_log, dt_bias, gated_norm, o_proj,
            },
            UniversalSlotState::Kda(st),
        ) => kda_linear_attn_step_f32(
            normed,
            &KdaLinearAttnWeights {
                n_heads: *n_heads, head_dim: *head_dim, conv_k: *conv_k, in_proj_qkv, conv1d_w,
                in_proj_decay, in_proj_z, a_log, dt_bias, gated_norm, o_proj,
            },
            st, eps, sub_out,
        ),
        (
            SeqMixerWeights::Mamba2 {
                d_inner, d_state, n_heads, conv_k, in_proj, conv1d_w, a_log, dt_bias, d_skip, out_proj,
            },
            UniversalSlotState::Mamba2(st),
        ) => mamba2_ssm_step_f32(
            normed,
            &Mamba2SsmWeights {
                d_inner: *d_inner, d_state: *d_state, n_heads: *n_heads, conv_k: *conv_k,
                in_proj, conv1d_w, a_log, dt_bias, d_skip, out_proj,
            },
            st, sub_out,
        ),
        (
            SeqMixerWeights::ShortConv { hidden, taps, in_proj, conv_w, out_proj },
            UniversalSlotState::ShortConv(st),
        ) => short_gated_conv_step_f32(
            normed,
            &ShortGatedConvWeights { hidden: *hidden, taps: *taps, in_proj, conv_w, out_proj },
            st, sub_out,
        ),
        _ => Err("sequence mixer weight/state variant mismatch".to_owned()),
    }
}
