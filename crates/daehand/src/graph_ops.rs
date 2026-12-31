// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Executable CPU/reference forward kernels for universal [`daehan_contract::NeuralGraphSpec`]
//! operators (`X04`; `0` unsafe, network air-gapped, `0` external crates):
//! - `MlaAbsorbedLatent` (`absorbed kv_b_proj` latent cache `[kv_lora + qk_rope]` per token)
//! - `SlidingGqa { window, sink_tokens }` (ring-buffer KV cache + optional softcap)
//! - `LoopPass` (shared-weight recurrent pass schedule with per-pass state indexing)
//! - `DenseAsSharedExpert` (`routed = 0` unified SwiGLU/GeGLU) & `RoutedMoE` (`SoftmaxTopK` / `SigmoidGroupNorm`)

use daehan_contract::{ChannelMixerKind, ResidualBusKind, RouterScoringKind};
use daehan_core::{moe_top_k_weights_f32, swiglu_f32};

/// Pure row-major `f32` matrix-vector product `out[r] = dot(w[r, :], x)`.
#[inline]
pub fn matvec_f32_rowmajor(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += f64::from(row[c]) * f64::from(x[c]);
        }
        out[r] = acc as f32;
    }
}

/// Pure `f32` RMSNorm supporting standard (`w`) and Gemma/Qwen4 zero-centered (`1 + w`) scaling.
#[inline]
pub fn rmsnorm_f32_mode(x: &[f32], w: &[f32], eps: f32, zero_centered: bool, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    if n == 0 {
        return;
    }
    let mut sq = 0.0f64;
    for &v in &x[..n] {
        sq += f64::from(v) * f64::from(v);
    }
    let inv_rms = (1.0 / ((sq / (n as f64)) + f64::from(eps)).sqrt()) as f32;
    for i in 0..n {
        let scale = if zero_centered { 1.0 + w[i] } else { w[i] };
        out[i] = x[i] * inv_rms * scale;
    }
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    let k = (2.0f32 / core::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

#[inline]
pub fn apply_softcap_f32(score: f32, softcap: Option<f32>) -> f32 {
    match softcap {
        Some(cap) if cap > 0.0 && cap.is_finite() => cap * (score / cap).tanh(),
        _ => score,
    }
}

/// Apply standard half-split 1D RoPE in-place to `n_heads` vectors of width `head_dim`.
pub fn apply_rope_1d_inplace(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
) {
    let half = (rotary_dim.min(head_dim)) / 2;
    if half == 0 {
        return;
    }
    let pos_f = pos as f64;
    let theta_f = f64::from(theta);
    let rdim_f = (half * 2) as f64;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / theta_f.powf((2.0 * (i as f64)) / rdim_f);
            let angle = pos_f * freq;
            let (sin_a, cos_a) = (angle.sin() as f32, angle.cos() as f32);
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_a - x1 * sin_a;
            vec[base + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// Build the ordered `(pass_idx, layer_idx)` execution schedule for `num_layers` under
/// [`ResidualBusKind`]. For `LoopPass { start, end, passes }`, `start..=end` is executed `passes`
/// times with independent `pass_idx` state slots (`0..passes`).
#[must_use]
pub fn build_layer_pass_schedule(num_layers: usize, bus: ResidualBusKind) -> Vec<(usize, usize)> {
    match bus {
        ResidualBusKind::Single | ResidualBusKind::HyperConnections { .. } => {
            (0..num_layers).map(|l| (0, l)).collect()
        }
        ResidualBusKind::LoopPass { start, end, passes } => {
            let s = usize::from(start).min(num_layers);
            let e = usize::from(end).min(num_layers.saturating_sub(1));
            let p_cnt = usize::from(passes.max(1));
            let mut sched = Vec::with_capacity(num_layers + (e.saturating_sub(s) + 1) * p_cnt);
            for l in 0..s {
                sched.push((0, l));
            }
            for pass in 0..p_cnt {
                for l in s..=e {
                    sched.push((pass, l));
                }
            }
            for l in (e + 1)..num_layers {
                sched.push((0, l));
            }
            sched
        }
    }
}

/// Absorbed MLA latent cache state storing `[c_kv (kv_lora) || k_pe (qk_rope)]` per token.
#[derive(Debug, Clone, PartialEq)]
pub struct MlaLatentCacheState {
    pub latent_dim: usize,
    pub cache: Vec<f32>,
    pub len: usize,
}

impl MlaLatentCacheState {
    #[must_use]
    pub fn new(kv_lora: usize, qk_rope: usize, max_seq_len: usize) -> Self {
        let latent_dim = kv_lora + qk_rope;
        Self {
            latent_dim,
            cache: vec![0.0f32; max_seq_len * latent_dim],
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.cache.fill(0.0);
        self.len = 0;
    }
}

/// Weights for [`mla_absorbed_latent_step_f32`].
pub struct MlaAbsorbedWeights<'a> {
    pub n_heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,
    pub q_proj: &'a [f32],
    pub q_a_norm: Option<&'a [f32]>,
    pub q_b_proj: Option<&'a [f32]>,
    pub kv_a_proj: &'a [f32],
    pub kv_a_norm: &'a [f32],
    pub w_uk: &'a [f32],
    pub w_uv: &'a [f32],
    pub o_proj: &'a [f32],
}

/// Real absorbed Multi-head Latent Attention step caching only `[kv_lora + qk_rope]` per token.
pub fn mla_absorbed_latent_step_f32(
    normed: &[f32],
    w: &MlaAbsorbedWeights<'_>,
    state: &mut MlaLatentCacheState,
    seq_pos: usize,
    rope_theta: f32,
    eps: f32,
    softcap: Option<f32>,
    out_attn: &mut [f32],
) -> Result<(), String> {
    let h_dim = normed.len();
    let latent_dim = w.kv_lora + w.qk_rope;
    let q_head_dim = w.qk_nope + w.qk_rope;
    if state.latent_dim != latent_dim || (seq_pos + 1) * latent_dim > state.cache.len() {
        return Err("MLA latent cache overflow or geometry mismatch".to_owned());
    }

    let mut kv_raw = vec![0.0f32; latent_dim];
    matvec_f32_rowmajor(w.kv_a_proj, latent_dim, h_dim, normed, &mut kv_raw);
    let mut c_kv = vec![0.0f32; w.kv_lora];
    rmsnorm_f32_mode(&kv_raw[..w.kv_lora], w.kv_a_norm, eps, false, &mut c_kv);
    let mut k_pe = kv_raw[w.kv_lora..latent_dim].to_vec();
    apply_rope_1d_inplace(&mut k_pe, 1, w.qk_rope, w.qk_rope, seq_pos, rope_theta);

    let slot_off = seq_pos * latent_dim;
    state.cache[slot_off..slot_off + w.kv_lora].copy_from_slice(&c_kv);
    state.cache[slot_off + w.kv_lora..slot_off + latent_dim].copy_from_slice(&k_pe);
    state.len = state.len.max(seq_pos + 1);

    let mut q_all = vec![0.0f32; w.n_heads * q_head_dim];
    if w.q_lora > 0 {
        let mut q_lat = vec![0.0f32; w.q_lora];
        matvec_f32_rowmajor(w.q_proj, w.q_lora, h_dim, normed, &mut q_lat);
        if let Some(qn) = w.q_a_norm {
            let mut q_lat_norm = vec![0.0f32; w.q_lora];
            rmsnorm_f32_mode(&q_lat, qn, eps, false, &mut q_lat_norm);
            q_lat = q_lat_norm;
        }
        let qb = w.q_b_proj.ok_or("MLA q_lora > 0 requires q_b_proj")?;
        matvec_f32_rowmajor(qb, w.n_heads * q_head_dim, w.q_lora, &q_lat, &mut q_all);
    } else {
        matvec_f32_rowmajor(w.q_proj, w.n_heads * q_head_dim, h_dim, normed, &mut q_all);
    }

    let cur_len = seq_pos + 1;
    let scale = 1.0f32 / (q_head_dim as f32).sqrt();
    let mut o_v_concat = vec![0.0f32; w.n_heads * w.v_head];
    let mut scores = vec![0.0f32; cur_len];
    let mut q_abs = vec![0.0f32; w.kv_lora];
    let mut o_lat = vec![0.0f32; w.kv_lora];

    for h in 0..w.n_heads {
        let q_h = &q_all[h * q_head_dim..(h + 1) * q_head_dim];
        let q_nope = &q_h[..w.qk_nope];
        let mut q_rope = q_h[w.qk_nope..q_head_dim].to_vec();
        apply_rope_1d_inplace(&mut q_rope, 1, w.qk_rope, w.qk_rope, seq_pos, rope_theta);

        let uk_base = h * w.qk_nope * w.kv_lora;
        q_abs.fill(0.0);
        for d in 0..w.qk_nope {
            let qv = q_nope[d];
            let uk_row = &w.w_uk[uk_base + d * w.kv_lora..uk_base + (d + 1) * w.kv_lora];
            for l in 0..w.kv_lora {
                q_abs[l] += qv * uk_row[l];
            }
        }

        let mut max_s = f32::NEG_INFINITY;
        for t in 0..cur_len {
            let c_t = &state.cache[t * latent_dim..t * latent_dim + w.kv_lora];
            let kp_t = &state.cache[t * latent_dim + w.kv_lora..(t + 1) * latent_dim];
            let mut dot = 0.0f64;
            for l in 0..w.kv_lora {
                dot += f64::from(q_abs[l]) * f64::from(c_t[l]);
            }
            for r in 0..w.qk_rope {
                dot += f64::from(q_rope[r]) * f64::from(kp_t[r]);
            }
            let sc = apply_softcap_f32((dot as f32) * scale, softcap);
            scores[t] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum = 0.0f64;
        for sc in &mut scores {
            let e = f64::from(*sc - max_s).exp();
            *sc = e as f32;
            sum += e;
        }
        let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };

        o_lat.fill(0.0);
        for t in 0..cur_len {
            let prob = scores[t] * inv;
            let c_t = &state.cache[t * latent_dim..t * latent_dim + w.kv_lora];
            for l in 0..w.kv_lora {
                o_lat[l] += prob * c_t[l];
            }
        }

        let uv_base = h * w.v_head * w.kv_lora;
        let out_h = &mut o_v_concat[h * w.v_head..(h + 1) * w.v_head];
        matvec_f32_rowmajor(
            &w.w_uv[uv_base..uv_base + w.v_head * w.kv_lora],
            w.v_head,
            w.kv_lora,
            &o_lat,
            out_h,
        );
    }

    matvec_f32_rowmajor(w.o_proj, h_dim, w.n_heads * w.v_head, &o_v_concat, out_attn);
    Ok(())
}

/// Ring-buffer KV state for [`sliding_gqa_step_f32`] preserving `[0..sink_tokens]` + most recent
/// `window - sink_tokens` tokens (`O(window)` bounded memory).
#[derive(Debug, Clone, PartialEq)]
pub struct SlidingKvRingState {
    pub window: usize,
    pub sink_tokens: usize,
    pub kv_dim: usize,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub active_len: usize,
    pub total_seen: usize,
}

impl SlidingKvRingState {
    #[must_use]
    pub fn new(window: usize, sink_tokens: usize, kv_dim: usize) -> Self {
        let eff_win = window.max(1);
        let eff_sink = sink_tokens.min(eff_win.saturating_sub(1));
        Self {
            window: eff_win,
            sink_tokens: eff_sink,
            kv_dim,
            k_buf: vec![0.0f32; eff_win * kv_dim],
            v_buf: vec![0.0f32; eff_win * kv_dim],
            active_len: 0,
            total_seen: 0,
        }
    }

    pub fn clear(&mut self) {
        self.k_buf.fill(0.0);
        self.v_buf.fill(0.0);
        self.active_len = 0;
        self.total_seen = 0;
    }

    pub fn push(&mut self, seq_pos: usize, k: &[f32], v: &[f32]) {
        let slot = if seq_pos < self.window {
            seq_pos
        } else {
            let ring_cap = (self.window - self.sink_tokens).max(1);
            self.sink_tokens + ((seq_pos - self.sink_tokens) % ring_cap)
        };
        let off = slot * self.kv_dim;
        self.k_buf[off..off + self.kv_dim].copy_from_slice(k);
        self.v_buf[off..off + self.kv_dim].copy_from_slice(v);
        self.total_seen = self.total_seen.max(seq_pos + 1);
        self.active_len = self.total_seen.min(self.window);
    }
}

/// Weights for [`sliding_gqa_step_f32`] (also handles `FullGqa` when `window >= max_seq_len`).
pub struct GqaWeights<'a> {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub q_proj: &'a [f32],
    pub q_gate_proj: Option<&'a [f32]>,
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    pub o_proj: &'a [f32],
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
}

/// Real `FullGqa` / `SlidingGqa { window, sink_tokens }` step with ring-buffer KV + softcap.
pub fn sliding_gqa_step_f32(
    normed: &[f32],
    w: &GqaWeights<'_>,
    state: &mut SlidingKvRingState,
    seq_pos: usize,
    rope_theta: f32,
    eps: f32,
    zero_centered: bool,
    softcap: Option<f32>,
    out_attn: &mut [f32],
) -> Result<(), String> {
    let h_dim = normed.len();
    let q_dim = w.n_heads * w.head_dim;
    let kv_dim = w.n_kv_heads * w.head_dim;
    let mut q = vec![0.0f32; q_dim];
    let mut k = vec![0.0f32; kv_dim];
    let mut v = vec![0.0f32; kv_dim];
    matvec_f32_rowmajor(w.q_proj, q_dim, h_dim, normed, &mut q);
    matvec_f32_rowmajor(w.k_proj, kv_dim, h_dim, normed, &mut k);
    matvec_f32_rowmajor(w.v_proj, kv_dim, h_dim, normed, &mut v);

    let q_gate = w.q_gate_proj.map(|qgp| {
        let mut qg = vec![0.0f32; q_dim];
        matvec_f32_rowmajor(qgp, q_dim, h_dim, normed, &mut qg);
        qg
    });

    if let (Some(qn), Some(kn)) = (w.q_norm, w.k_norm) {
        let mut tmp = vec![0.0f32; w.head_dim];
        for h in 0..w.n_heads {
            let s = &mut q[h * w.head_dim..(h + 1) * w.head_dim];
            rmsnorm_f32_mode(s, qn, eps, zero_centered, &mut tmp);
            s.copy_from_slice(&tmp);
        }
        for h in 0..w.n_kv_heads {
            let s = &mut k[h * w.head_dim..(h + 1) * w.head_dim];
            rmsnorm_f32_mode(s, kn, eps, zero_centered, &mut tmp);
            s.copy_from_slice(&tmp);
        }
    }

    apply_rope_1d_inplace(&mut q, w.n_heads, w.head_dim, w.rotary_dim, seq_pos, rope_theta);
    apply_rope_1d_inplace(&mut k, w.n_kv_heads, w.head_dim, w.rotary_dim, seq_pos, rope_theta);
    state.push(seq_pos, &k, &v);

    let active = state.active_len;
    let scale = 1.0f32 / (w.head_dim as f32).sqrt();
    let heads_per_kv = (w.n_heads / w.n_kv_heads).max(1);
    let mut attn_concat = vec![0.0f32; q_dim];
    let mut scores = vec![0.0f32; active];

    for h in 0..w.n_heads {
        let kv_h = h / heads_per_kv;
        let q_h = &q[h * w.head_dim..(h + 1) * w.head_dim];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..active {
            let k_h = &state.k_buf
                [t * kv_dim + kv_h * w.head_dim..t * kv_dim + (kv_h + 1) * w.head_dim];
            let mut dot = 0.0f64;
            for d in 0..w.head_dim {
                dot += f64::from(q_h[d]) * f64::from(k_h[d]);
            }
            let sc = apply_softcap_f32((dot as f32) * scale, softcap);
            scores[t] = sc;
            if sc > max_s {
                max_s = sc;
            }
        }
        let mut sum = 0.0f64;
        for sc in &mut scores {
            let e = f64::from(*sc - max_s).exp();
            *sc = e as f32;
            sum += e;
        }
        let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
        let out_h = &mut attn_concat[h * w.head_dim..(h + 1) * w.head_dim];
        for t in 0..active {
            let wt = scores[t] * inv;
            let v_h = &state.v_buf
                [t * kv_dim + kv_h * w.head_dim..t * kv_dim + (kv_h + 1) * w.head_dim];
            for d in 0..w.head_dim {
                out_h[d] += wt * v_h[d];
            }
        }
    }

    if let Some(ref qg) = q_gate {
        for i in 0..q_dim {
            attn_concat[i] *= sigmoid_f32(qg[i]);
        }
    }
    matvec_f32_rowmajor(w.o_proj, h_dim, q_dim, &attn_concat, out_attn);
    Ok(())
}

/// Owned `f32` SwiGLU/GeGLU expert triplet `[gate, up, down]`.
#[derive(Debug, Clone)]
pub struct FfnTripletF32 {
    pub inter: usize,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Evaluate one `f32` SwiGLU or GeGLU FFN triplet into `out[h_dim]`.
pub fn eval_ffn_triplet_f32(
    t: &FfnTripletF32,
    normed: &[f32],
    use_geglu: bool,
    out: &mut [f32],
) {
    let h_dim = normed.len();
    let mut g = vec![0.0f32; t.inter];
    let mut u = vec![0.0f32; t.inter];
    let mut act = vec![0.0f32; t.inter];
    matvec_f32_rowmajor(&t.gate, t.inter, h_dim, normed, &mut g);
    matvec_f32_rowmajor(&t.up, t.inter, h_dim, normed, &mut u);
    if use_geglu {
        for i in 0..t.inter {
            act[i] = gelu_tanh_f32(g[i]) * u[i];
        }
    } else {
        swiglu_f32(&g, &u, &mut act);
    }
    matvec_f32_rowmajor(&t.down, h_dim, t.inter, &act, out);
}

/// Select top-`k` routed experts using either `SoftmaxTopK` or DeepSeek `SigmoidGroupNorm`.
#[must_use]
pub fn route_experts_f32(
    logits: &[f32],
    top_k: usize,
    scoring: RouterScoringKind,
) -> Vec<(usize, f32)> {
    match scoring {
        RouterScoringKind::SoftmaxTopK => moe_top_k_weights_f32(logits, top_k),
        RouterScoringKind::SigmoidGroupNorm => {
            let k = top_k.min(logits.len());
            if k == 0 {
                return Vec::new();
            }
            let mut scored: Vec<(usize, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i, sigmoid_f32(v)))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored.truncate(k);
            let sum: f64 = scored.iter().map(|&(_, s)| f64::from(s)).sum();
            let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 1.0 / (k as f32) };
            for (_, w) in &mut scored {
                *w *= inv;
            }
            scored
        }
    }
}

/// Unified channel mixer supporting both `DenseAsSharedExpert` (`routed = 0`) and `RoutedMoE`
/// (`SoftmaxTopK` or `SigmoidGroupNorm` + optional shared expert).
pub fn eval_channel_mixer_f32(
    kind: ChannelMixerKind,
    normed: &[f32],
    use_geglu: bool,
    router_gate: Option<&[f32]>,
    experts: &[FfnTripletF32],
    shared_expert: Option<&FfnTripletF32>,
    delta_out: &mut [f32],
) -> Result<(), String> {
    let h_dim = normed.len();
    delta_out.fill(0.0);
    match kind {
        ChannelMixerKind::DenseAsSharedExpert { .. } => {
            let shared = shared_expert.ok_or("DenseAsSharedExpert missing unified shared FFN")?;
            eval_ffn_triplet_f32(shared, normed, use_geglu, delta_out);
            Ok(())
        }
        ChannelMixerKind::RoutedMoE {
            n_experts,
            top_k,
            scoring,
            ..
        } => {
            let rg = router_gate.ok_or("RoutedMoE missing router_gate")?;
            let n_exp = usize::from(n_experts);
            let mut logits = vec![0.0f32; n_exp];
            matvec_f32_rowmajor(rg, n_exp, h_dim, normed, &mut logits);
            let routed = route_experts_f32(&logits, usize::from(top_k), scoring);
            let mut tmp = vec![0.0f32; h_dim];
            for (eid, wt) in routed {
                let exp = experts
                    .get(eid)
                    .ok_or_else(|| format!("RoutedMoE missing expert[{eid}]"))?;
                eval_ffn_triplet_f32(exp, normed, use_geglu, &mut tmp);
                for j in 0..h_dim {
                    delta_out[j] += tmp[j] * wt;
                }
            }
            if let Some(shared) = shared_expert {
                eval_ffn_triplet_f32(shared, normed, use_geglu, &mut tmp);
                for j in 0..h_dim {
                    delta_out[j] += tmp[j];
                }
            }
            Ok(())
        }
    }
}
