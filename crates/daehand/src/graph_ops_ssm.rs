// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Recurrent, SSM, and causal gated-conv forward kernels for [`daehan_contract::NeuralGraphSpec`]
//! (`KdaLinearAttn`, `Mamba2Ssm`, `ShortGatedConv`; `0` unsafe, network air-gapped, `0` external crates).

use daehan_core::deltanet_conv1d_silu_step_f32;

use crate::graph_ops::{matvec_f32_rowmajor, rmsnorm_f32_mode, silu_f32, softplus_f32};

/// Recurrent state for [`kda_linear_attn_step_f32`] (`Kimi` key-wise/head-wise decay linear attention).
#[derive(Debug, Clone, PartialEq)]
pub struct KdaLinearAttnState {
    pub conv_state: Vec<f32>,
    pub recurrent_state: Vec<f32>,
}

impl KdaLinearAttnState {
    #[must_use]
    pub fn new(n_heads: usize, head_dim: usize, conv_k: usize) -> Self {
        let qkv_dim = 3 * n_heads * head_dim;
        Self {
            conv_state: vec![0.0f32; conv_k.saturating_sub(1) * qkv_dim],
            recurrent_state: vec![0.0f32; n_heads * head_dim * head_dim],
        }
    }

    pub fn clear(&mut self) {
        self.conv_state.fill(0.0);
        self.recurrent_state.fill(0.0);
    }
}

/// Weights for [`kda_linear_attn_step_f32`].
pub struct KdaLinearAttnWeights<'a> {
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_k: usize,
    pub in_proj_qkv: &'a [f32],
    pub conv1d_w: &'a [f32],
    pub in_proj_decay: &'a [f32],
    pub in_proj_z: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub gated_norm: &'a [f32],
    pub o_proj: &'a [f32],
}

/// Real key-wise/head-wise decay linear attention recurrence (`Kimi-KDA`).
pub fn kda_linear_attn_step_f32(
    normed: &[f32],
    w: &KdaLinearAttnWeights<'_>,
    state: &mut KdaLinearAttnState,
    eps: f32,
    out_attn: &mut [f32],
) -> Result<(), String> {
    let h_dim = normed.len();
    let d_inner = w.n_heads * w.head_dim;
    let qkv_dim = 3 * d_inner;

    let mut qkv_raw = vec![0.0f32; qkv_dim];
    matvec_f32_rowmajor(w.in_proj_qkv, qkv_dim, h_dim, normed, &mut qkv_raw);
    let mut qkv = vec![0.0f32; qkv_dim];
    deltanet_conv1d_silu_step_f32(
        &qkv_raw,
        w.conv1d_w,
        &mut state.conv_state,
        qkv_dim,
        w.conv_k,
        &mut qkv,
    );

    let mut decay_raw = vec![0.0f32; d_inner];
    matvec_f32_rowmajor(w.in_proj_decay, d_inner, h_dim, normed, &mut decay_raw);
    let mut z = vec![0.0f32; d_inner];
    matvec_f32_rowmajor(w.in_proj_z, d_inner, h_dim, normed, &mut z);

    let mut out_heads = vec![0.0f32; d_inner];
    let inv_sqrt_d = 1.0f32 / (w.head_dim as f32).sqrt();
    let mut o_tmp = vec![0.0f32; w.head_dim];
    let mut o_norm = vec![0.0f32; w.head_dim];

    for h in 0..w.n_heads {
        let q_h = &qkv[h * w.head_dim..(h + 1) * w.head_dim];
        let k_h = &qkv[d_inner + h * w.head_dim..d_inner + (h + 1) * w.head_dim];
        let v_h = &qkv[2 * d_inner + h * w.head_dim..2 * d_inner + (h + 1) * w.head_dim];

        let q_norm_inv = inv_sqrt_d / (q_h.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
        let k_norm_inv = 1.0 / (k_h.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
        let a_exp = w.a_log[h].exp();
        let s_base = h * w.head_dim * w.head_dim;

        o_tmp.fill(0.0);
        for dk in 0..w.head_dim {
            let decay_logit = decay_raw[h * w.head_dim + dk] + w.dt_bias[h * w.head_dim + dk];
            let g_dk = (-a_exp * softplus_f32(decay_logit)).exp();
            let k_val = k_h[dk] * k_norm_inv;
            let q_val = q_h[dk] * q_norm_inv;
            let row_off = s_base + dk * w.head_dim;
            for dv in 0..w.head_dim {
                let s_new = state.recurrent_state[row_off + dv] * g_dk + k_val * v_h[dv];
                state.recurrent_state[row_off + dv] = s_new;
                o_tmp[dv] += q_val * s_new;
            }
        }
        rmsnorm_f32_mode(&o_tmp, w.gated_norm, eps, false, &mut o_norm);
        for dv in 0..w.head_dim {
            out_heads[h * w.head_dim + dv] = o_norm[dv] * silu_f32(z[h * w.head_dim + dv]);
        }
    }

    matvec_f32_rowmajor(w.o_proj, h_dim, d_inner, &out_heads, out_attn);
    Ok(())
}

/// Recurrent state for [`mamba2_ssm_step_f32`] (causal conv1d + selective SSM scan state).
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2SsmState {
    pub conv_state: Vec<f32>,
    pub ssm_state: Vec<f32>,
}

impl Mamba2SsmState {
    #[must_use]
    pub fn new(d_inner: usize, d_state: usize, n_heads: usize, conv_k: usize) -> Self {
        let conv_width = d_inner + 2 * n_heads * d_state;
        Self {
            conv_state: vec![0.0f32; conv_k.saturating_sub(1) * conv_width],
            ssm_state: vec![0.0f32; d_inner * d_state],
        }
    }

    pub fn clear(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm_state.fill(0.0);
    }
}

/// Weights for [`mamba2_ssm_step_f32`].
pub struct Mamba2SsmWeights<'a> {
    pub d_inner: usize,
    pub d_state: usize,
    pub n_heads: usize,
    pub conv_k: usize,
    pub in_proj: &'a [f32],
    pub conv1d_w: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    pub d_skip: &'a [f32],
    pub out_proj: &'a [f32],
}

/// Real Mamba-2 selective SSM causal conv1d + recurrence step.
pub fn mamba2_ssm_step_f32(
    normed: &[f32],
    w: &Mamba2SsmWeights<'_>,
    state: &mut Mamba2SsmState,
    out_attn: &mut [f32],
) -> Result<(), String> {
    let h_dim = normed.len();
    let bc_dim = w.n_heads * w.d_state;
    let conv_width = w.d_inner + 2 * bc_dim;
    let total_in = w.d_inner + conv_width + w.n_heads;

    let mut proj = vec![0.0f32; total_in];
    matvec_f32_rowmajor(w.in_proj, total_in, h_dim, normed, &mut proj);
    let z = &proj[0..w.d_inner];
    let xbc_raw = &proj[w.d_inner..w.d_inner + conv_width];
    let dt_raw = &proj[w.d_inner + conv_width..total_in];

    let mut xbc = vec![0.0f32; conv_width];
    deltanet_conv1d_silu_step_f32(
        xbc_raw,
        w.conv1d_w,
        &mut state.conv_state,
        conv_width,
        w.conv_k,
        &mut xbc,
    );
    let x = &xbc[0..w.d_inner];
    let b_vec = &xbc[w.d_inner..w.d_inner + bc_dim];
    let c_vec = &xbc[w.d_inner + bc_dim..conv_width];

    let headdim = w.d_inner / w.n_heads;
    let mut y = vec![0.0f32; w.d_inner];
    for h in 0..w.n_heads {
        let dt = softplus_f32(dt_raw[h] + w.dt_bias[h]);
        let d_a = (dt * (-w.a_log[h].exp())).exp();
        let d_skip = w.d_skip[h];
        let bh = &b_vec[h * w.d_state..(h + 1) * w.d_state];
        let ch = &c_vec[h * w.d_state..(h + 1) * w.d_state];
        for p in 0..headdim {
            let chan = h * headdim + p;
            let x_c = x[chan];
            let s_off = chan * w.d_state;
            let mut acc = 0.0f64;
            for s in 0..w.d_state {
                let h_new = state.ssm_state[s_off + s] * d_a + dt * bh[s] * x_c;
                state.ssm_state[s_off + s] = h_new;
                acc += f64::from(h_new) * f64::from(ch[s]);
            }
            y[chan] = ((acc as f32) + d_skip * x_c) * silu_f32(z[chan]);
        }
    }

    matvec_f32_rowmajor(w.out_proj, h_dim, w.d_inner, &y, out_attn);
    Ok(())
}

/// Causal tap state for [`short_gated_conv_step_f32`] (LFM-style short gated convolution).
#[derive(Debug, Clone, PartialEq)]
pub struct ShortGatedConvState {
    pub conv_state: Vec<f32>,
}

impl ShortGatedConvState {
    #[must_use]
    pub fn new(hidden: usize, taps: usize) -> Self {
        Self {
            conv_state: vec![0.0f32; taps.saturating_sub(1) * hidden],
        }
    }

    pub fn clear(&mut self) {
        self.conv_state.fill(0.0);
    }
}

/// Weights for [`short_gated_conv_step_f32`].
pub struct ShortGatedConvWeights<'a> {
    pub hidden: usize,
    pub taps: usize,
    pub in_proj: &'a [f32],
    pub conv_w: &'a [f32],
    pub out_proj: &'a [f32],
}

/// Real LFM-style causal short gated depthwise convolution step.
pub fn short_gated_conv_step_f32(
    normed: &[f32],
    w: &ShortGatedConvWeights<'_>,
    state: &mut ShortGatedConvState,
    out_attn: &mut [f32],
) -> Result<(), String> {
    let h_dim = normed.len();
    let mut gv = vec![0.0f32; 2 * w.hidden];
    matvec_f32_rowmajor(w.in_proj, 2 * w.hidden, h_dim, normed, &mut gv);
    let mut gated = vec![0.0f32; w.hidden];
    for i in 0..w.hidden {
        gated[i] = gv[w.hidden + i] * silu_f32(gv[i]);
    }

    let hist_len = w.taps.saturating_sub(1);
    let mut conv_out = vec![0.0f32; w.hidden];
    for c in 0..w.hidden {
        let kw = &w.conv_w[c * w.taps..(c + 1) * w.taps];
        let mut acc = 0.0f64;
        for t in 0..hist_len {
            acc += f64::from(state.conv_state[t * w.hidden + c]) * f64::from(kw[t]);
        }
        acc += f64::from(gated[c]) * f64::from(kw[hist_len]);
        conv_out[c] = acc as f32;
    }
    if hist_len > 0 {
        for t in 0..(hist_len - 1) {
            let src_start = (t + 1) * w.hidden;
            let dst_start = t * w.hidden;
            state
                .conv_state
                .copy_within(src_start..src_start + w.hidden, dst_start);
        }
        let last_off = (hist_len - 1) * w.hidden;
        state.conv_state[last_off..last_off + w.hidden].copy_from_slice(&gated);
    }

    matvec_f32_rowmajor(w.out_proj, h_dim, w.hidden, &conv_out, out_attn);
    Ok(())
}
