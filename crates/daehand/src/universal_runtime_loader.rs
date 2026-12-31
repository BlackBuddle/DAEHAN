// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Weight/state schema and zero-conversion `.safetensors` loader for [`crate::universal_runtime::UniversalGraphRuntime`]
//! (`X04`/`X05`; `0` unsafe, network air-gapped, `0` external crates).

use daehan_contract::{crc32c_update, ChannelMixerKind, NeuralGraphSpec, SequenceMixerKind};
use daehan_slab::DirectSafetensorsMount;

use crate::graph_ops::{FfnTripletF32, MlaLatentCacheState, SlidingKvRingState};
use crate::graph_ops_ssm::{KdaLinearAttnState, Mamba2SsmState, ShortGatedConvState};

/// Exact CRC32C-sealed snapshot of [`crate::universal_runtime::UniversalGraphRuntime`] causal state (`0.0` drift restore).
#[derive(Debug, Clone, PartialEq)]
pub struct UniversalGraphStateSnapshot {
    pub pos: usize,
    pub prev_tok1: u64,
    pub prev_tok2: u64,
    pub seg_pos: usize,
    pub slot_states: Vec<UniversalSlotState>,
    pub snapshot_crc32c: u32,
}

impl UniversalGraphStateSnapshot {
    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let mut crc = crc32c_update(0, b"DHUGSN01");
        crc = crc32c_update(crc, &(self.pos as u64).to_le_bytes());
        crc = crc32c_update(crc, &self.prev_tok1.to_le_bytes());
        crc = crc32c_update(crc, &self.prev_tok2.to_le_bytes());
        crc = crc32c_update(crc, &(self.seg_pos as u64).to_le_bytes());
        for s in &self.slot_states {
            crc = s.fold_crc32c(crc);
        }
        crc
    }

    #[must_use]
    pub fn verify_crc32c(&self) -> bool {
        self.snapshot_crc32c == self.compute_crc32c()
    }
}

/// Per-`(pass_idx, layer_idx)` sequence mixer causal state.
#[derive(Debug, Clone, PartialEq)]
pub enum UniversalSlotState {
    Gqa(SlidingKvRingState),
    Mla(MlaLatentCacheState),
    DeltaNet {
        conv_state: Vec<f32>,
        recurrent_state: Vec<f32>,
    },
    Kda(KdaLinearAttnState),
    Mamba2(Mamba2SsmState),
    ShortConv(ShortGatedConvState),
}

impl UniversalSlotState {
    pub(crate) fn clear(&mut self) {
        match self {
            Self::Gqa(s) => s.clear(),
            Self::Mla(s) => s.clear(),
            Self::DeltaNet {
                conv_state,
                recurrent_state,
            } => {
                conv_state.fill(0.0);
                recurrent_state.fill(0.0);
            }
            Self::Kda(s) => s.clear(),
            Self::Mamba2(s) => s.clear(),
            Self::ShortConv(s) => s.clear(),
        }
    }

    pub(crate) fn fold_crc32c(&self, mut crc: u32) -> u32 {
        fn fold_f32s(mut c: u32, xs: &[f32]) -> u32 {
            c = crc32c_update(c, &(xs.len() as u64).to_le_bytes());
            for &v in xs {
                c = crc32c_update(c, &v.to_bits().to_le_bytes());
            }
            c
        }
        match self {
            Self::Gqa(s) => {
                crc = crc32c_update(crc, &[1]);
                crc = crc32c_update(crc, &(s.active_len as u64).to_le_bytes());
                crc = crc32c_update(crc, &(s.total_seen as u64).to_le_bytes());
                crc = fold_f32s(crc, &s.k_buf);
                crc = fold_f32s(crc, &s.v_buf);
            }
            Self::Mla(s) => {
                crc = crc32c_update(crc, &[2]);
                crc = crc32c_update(crc, &(s.len as u64).to_le_bytes());
                crc = fold_f32s(crc, &s.cache);
            }
            Self::DeltaNet {
                conv_state,
                recurrent_state,
            } => {
                crc = crc32c_update(crc, &[3]);
                crc = fold_f32s(crc, conv_state);
                crc = fold_f32s(crc, recurrent_state);
            }
            Self::Kda(s) => {
                crc = crc32c_update(crc, &[4]);
                crc = fold_f32s(crc, &s.conv_state);
                crc = fold_f32s(crc, &s.recurrent_state);
            }
            Self::Mamba2(s) => {
                crc = crc32c_update(crc, &[5]);
                crc = fold_f32s(crc, &s.conv_state);
                crc = fold_f32s(crc, &s.ssm_state);
            }
            Self::ShortConv(s) => {
                crc = crc32c_update(crc, &[6]);
                crc = fold_f32s(crc, &s.conv_state);
            }
        }
        crc
    }
}

pub(crate) struct HcSublayerWeights {
    pub(crate) norm_w: Vec<f32>,
    pub(crate) w_down: Vec<f32>,
    pub(crate) w_up: Vec<f32>,
    pub(crate) w_inject: Vec<f32>,
}

pub(crate) struct HcFinalWeights {
    pub(crate) norm_w: Vec<f32>,
    pub(crate) w_down: Vec<f32>,
    pub(crate) w_up: Vec<f32>,
}

pub(crate) enum SeqMixerWeights {
    Gqa {
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        q_proj: Vec<f32>,
        q_gate_proj: Option<Vec<f32>>,
        k_proj: Vec<f32>,
        v_proj: Vec<f32>,
        o_proj: Vec<f32>,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
    },
    Mla {
        n_heads: usize,
        q_lora: usize,
        kv_lora: usize,
        qk_nope: usize,
        qk_rope: usize,
        v_head: usize,
        q_proj: Vec<f32>,
        q_a_norm: Option<Vec<f32>>,
        q_b_proj: Option<Vec<f32>>,
        kv_a_proj: Vec<f32>,
        kv_a_norm: Vec<f32>,
        w_uk: Vec<f32>,
        w_uv: Vec<f32>,
        o_proj: Vec<f32>,
    },
    DeltaNet {
        n_k_heads: usize,
        n_v_heads: usize,
        head_dim: usize,
        conv_k: usize,
        in_proj_qkv: Vec<f32>,
        conv1d_w: Vec<f32>,
        in_proj_z: Vec<f32>,
        in_proj_b: Vec<f32>,
        in_proj_a: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        gated_norm: Vec<f32>,
        o_proj: Vec<f32>,
    },
    Kda {
        n_heads: usize,
        head_dim: usize,
        conv_k: usize,
        in_proj_qkv: Vec<f32>,
        conv1d_w: Vec<f32>,
        in_proj_decay: Vec<f32>,
        in_proj_z: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        gated_norm: Vec<f32>,
        o_proj: Vec<f32>,
    },
    Mamba2 {
        d_inner: usize,
        d_state: usize,
        n_heads: usize,
        conv_k: usize,
        in_proj: Vec<f32>,
        conv1d_w: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        d_skip: Vec<f32>,
        out_proj: Vec<f32>,
    },
    ShortConv {
        hidden: usize,
        taps: usize,
        in_proj: Vec<f32>,
        conv_w: Vec<f32>,
        out_proj: Vec<f32>,
    },
}

pub(crate) struct UniversalLayerWeights {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) post_attn_norm: Vec<f32>,
    pub(crate) seq_mixer: SeqMixerWeights,
    pub(crate) router_gate: Option<Vec<f32>>,
    pub(crate) experts: Vec<FfnTripletF32>,
    pub(crate) shared_expert: Option<FfnTripletF32>,
    pub(crate) hc_attn: Option<HcSublayerWeights>,
    pub(crate) hc_ffn: Option<HcSublayerWeights>,
    pub(crate) ple_proj: Option<Vec<f32>>,
}

pub(crate) fn req_vec(mount: &DirectSafetensorsMount, name: &str) -> Result<Vec<f32>, String> {
    mount
        .read_tensor_f32_vec(name)
        .map(|(_, v)| v)
        .map_err(|e| format!("universal mount tensor '{name}': {e}"))
}

pub(crate) fn opt_vec(mount: &DirectSafetensorsMount, name: &str) -> Result<Option<Vec<f32>>, String> {
    if mount.has_tensor(name) {
        Ok(Some(req_vec(mount, name)?))
    } else {
        Ok(None)
    }
}

fn load_hc_sub(mount: &DirectSafetensorsMount, prefix: &str) -> Result<Option<HcSublayerWeights>, String> {
    let norm_name = format!("{prefix}.norm.weight");
    if !mount.has_tensor(&norm_name) {
        return Ok(None);
    }
    Ok(Some(HcSublayerWeights {
        norm_w: req_vec(mount, &norm_name)?,
        w_down: req_vec(mount, &format!("{prefix}.down.weight"))?,
        w_up: req_vec(mount, &format!("{prefix}.up.weight"))?,
        w_inject: req_vec(mount, &format!("{prefix}.inject.weight"))?,
    }))
}

pub(crate) fn load_universal_layers(
    mount: &DirectSafetensorsMount,
    spec: &NeuralGraphSpec,
) -> Result<Vec<UniversalLayerWeights>, String> {
    let mut layers = Vec::with_capacity(spec.layers.len());
    for ld in &spec.layers {
        let lp = format!("model.layers.{}", ld.layer_idx);
        let attn_norm = req_vec(mount, &format!("{lp}.input_layernorm.weight"))?;
        let post_attn_norm = req_vec(mount, &format!("{lp}.post_attention_layernorm.weight"))?;

        let seq_mixer = match ld.sequence_mixer {
            SequenceMixerKind::FullGqa { n_heads, n_kv_heads, head_dim }
            | SequenceMixerKind::SlidingGqa { n_heads, n_kv_heads, head_dim, .. }
            | SequenceMixerKind::SparseIndexedGqa { n_heads, n_kv_heads, head_dim, .. } => {
                SeqMixerWeights::Gqa {
                    n_heads: usize::from(n_heads),
                    n_kv_heads: usize::from(n_kv_heads),
                    head_dim: usize::from(head_dim),
                    rotary_dim: usize::from(head_dim),
                    q_proj: req_vec(mount, &format!("{lp}.self_attn.q_proj.weight"))?,
                    q_gate_proj: opt_vec(mount, &format!("{lp}.self_attn.q_gate_proj.weight"))?,
                    k_proj: req_vec(mount, &format!("{lp}.self_attn.k_proj.weight"))?,
                    v_proj: req_vec(mount, &format!("{lp}.self_attn.v_proj.weight"))?,
                    o_proj: req_vec(mount, &format!("{lp}.self_attn.o_proj.weight"))?,
                    q_norm: opt_vec(mount, &format!("{lp}.self_attn.q_norm.weight"))?,
                    k_norm: opt_vec(mount, &format!("{lp}.self_attn.k_norm.weight"))?,
                }
            }
            SequenceMixerKind::MlaAbsorbedLatent {
                n_heads, q_lora, kv_lora, qk_nope, qk_rope, v_head,
            } => {
                let (q_proj, q_a_norm, q_b_proj) = if q_lora > 0 {
                    (
                        req_vec(mount, &format!("{lp}.self_attn.q_a_proj.weight"))?,
                        opt_vec(mount, &format!("{lp}.self_attn.q_a_layernorm.weight"))?,
                        Some(req_vec(mount, &format!("{lp}.self_attn.q_b_proj.weight"))?),
                    )
                } else {
                    (req_vec(mount, &format!("{lp}.self_attn.q_proj.weight"))?, None, None)
                };
                SeqMixerWeights::Mla {
                    n_heads: usize::from(n_heads),
                    q_lora: usize::from(q_lora),
                    kv_lora: usize::from(kv_lora),
                    qk_nope: usize::from(qk_nope),
                    qk_rope: usize::from(qk_rope),
                    v_head: usize::from(v_head),
                    q_proj,
                    q_a_norm,
                    q_b_proj,
                    kv_a_proj: req_vec(mount, &format!("{lp}.self_attn.kv_a_proj.weight"))?,
                    kv_a_norm: req_vec(mount, &format!("{lp}.self_attn.kv_a_layernorm.weight"))?,
                    w_uk: req_vec(mount, &format!("{lp}.self_attn.w_uk.weight"))?,
                    w_uv: req_vec(mount, &format!("{lp}.self_attn.w_uv.weight"))?,
                    o_proj: req_vec(mount, &format!("{lp}.self_attn.o_proj.weight"))?,
                }
            }
            SequenceMixerKind::GatedDeltaNet {
                n_k_heads, n_v_heads, k_dim, conv_k, ..
            } => SeqMixerWeights::DeltaNet {
                n_k_heads: usize::from(n_k_heads),
                n_v_heads: usize::from(n_v_heads),
                head_dim: usize::from(k_dim),
                conv_k: usize::from(conv_k),
                in_proj_qkv: req_vec(mount, &format!("{lp}.linear_attn.in_proj_qkv.weight"))?,
                conv1d_w: req_vec(mount, &format!("{lp}.linear_attn.conv1d.weight"))?,
                in_proj_z: req_vec(mount, &format!("{lp}.linear_attn.in_proj_z.weight"))?,
                in_proj_b: req_vec(mount, &format!("{lp}.linear_attn.in_proj_b.weight"))?,
                in_proj_a: req_vec(mount, &format!("{lp}.linear_attn.in_proj_a.weight"))?,
                a_log: req_vec(mount, &format!("{lp}.linear_attn.A_log"))?,
                dt_bias: req_vec(mount, &format!("{lp}.linear_attn.dt_bias"))?,
                gated_norm: req_vec(mount, &format!("{lp}.linear_attn.norm.weight"))?,
                o_proj: req_vec(mount, &format!("{lp}.linear_attn.out_proj.weight"))?,
            },
            SequenceMixerKind::KdaLinearAttn { n_heads, head_dim, conv_k } => SeqMixerWeights::Kda {
                n_heads: usize::from(n_heads),
                head_dim: usize::from(head_dim),
                conv_k: usize::from(conv_k),
                in_proj_qkv: req_vec(mount, &format!("{lp}.kda_attn.in_proj_qkv.weight"))?,
                conv1d_w: req_vec(mount, &format!("{lp}.kda_attn.conv1d.weight"))?,
                in_proj_decay: req_vec(mount, &format!("{lp}.kda_attn.in_proj_decay.weight"))?,
                in_proj_z: req_vec(mount, &format!("{lp}.kda_attn.in_proj_z.weight"))?,
                a_log: req_vec(mount, &format!("{lp}.kda_attn.A_log"))?,
                dt_bias: req_vec(mount, &format!("{lp}.kda_attn.dt_bias"))?,
                gated_norm: req_vec(mount, &format!("{lp}.kda_attn.norm.weight"))?,
                o_proj: req_vec(mount, &format!("{lp}.kda_attn.out_proj.weight"))?,
            },
            SequenceMixerKind::Mamba2Ssm { d_inner, d_state, n_heads, conv_k } => {
                SeqMixerWeights::Mamba2 {
                    d_inner: d_inner as usize,
                    d_state: usize::from(d_state),
                    n_heads: usize::from(n_heads),
                    conv_k: usize::from(conv_k),
                    in_proj: req_vec(mount, &format!("{lp}.mamba.in_proj.weight"))?,
                    conv1d_w: req_vec(mount, &format!("{lp}.mamba.conv1d.weight"))?,
                    a_log: req_vec(mount, &format!("{lp}.mamba.A_log"))?,
                    dt_bias: req_vec(mount, &format!("{lp}.mamba.dt_bias"))?,
                    d_skip: req_vec(mount, &format!("{lp}.mamba.D"))?,
                    out_proj: req_vec(mount, &format!("{lp}.mamba.out_proj.weight"))?,
                }
            }
            SequenceMixerKind::ShortGatedConv { hidden, taps } => SeqMixerWeights::ShortConv {
                hidden: hidden as usize,
                taps: usize::from(taps),
                in_proj: req_vec(mount, &format!("{lp}.short_conv.in_proj.weight"))?,
                conv_w: req_vec(mount, &format!("{lp}.short_conv.conv.weight"))?,
                out_proj: req_vec(mount, &format!("{lp}.short_conv.out_proj.weight"))?,
            },
        };

        let (router_gate, experts, shared_expert) = match ld.channel_mixer {
            ChannelMixerKind::DenseAsSharedExpert { intermediate } => (
                None,
                Vec::new(),
                Some(FfnTripletF32 {
                    inter: intermediate as usize,
                    gate: req_vec(mount, &format!("{lp}.mlp.gate_proj.weight"))?,
                    up: req_vec(mount, &format!("{lp}.mlp.up_proj.weight"))?,
                    down: req_vec(mount, &format!("{lp}.mlp.down_proj.weight"))?,
                }),
            ),
            ChannelMixerKind::RoutedMoE {
                n_experts, intermediate, shared_experts, shared_intermediate, ..
            } => {
                let rg = req_vec(mount, &format!("{lp}.mlp.gate.weight"))?;
                let mut exps = Vec::with_capacity(usize::from(n_experts));
                for e in 0..n_experts {
                    exps.push(FfnTripletF32 {
                        inter: intermediate as usize,
                        gate: req_vec(mount, &format!("{lp}.mlp.experts.{e}.gate_proj.weight"))?,
                        up: req_vec(mount, &format!("{lp}.mlp.experts.{e}.up_proj.weight"))?,
                        down: req_vec(mount, &format!("{lp}.mlp.experts.{e}.down_proj.weight"))?,
                    });
                }
                let shared = if shared_experts > 0 {
                    Some(FfnTripletF32 {
                        inter: shared_intermediate as usize,
                        gate: req_vec(mount, &format!("{lp}.mlp.shared_expert.gate_proj.weight"))?,
                        up: req_vec(mount, &format!("{lp}.mlp.shared_expert.up_proj.weight"))?,
                        down: req_vec(mount, &format!("{lp}.mlp.shared_expert.down_proj.weight"))?,
                    })
                } else {
                    None
                };
                (Some(rg), exps, shared)
            }
        };

        layers.push(UniversalLayerWeights {
            attn_norm,
            post_attn_norm,
            seq_mixer,
            router_gate,
            experts,
            shared_expert,
            hc_attn: load_hc_sub(mount, &format!("{lp}.hc_attn"))?,
            hc_ffn: load_hc_sub(mount, &format!("{lp}.hc_ffn"))?,
            ple_proj: opt_vec(mount, &format!("{lp}.ple.proj.weight"))?,
        });
    }
    Ok(layers)
}

pub(crate) fn allocate_slot_states(
    spec: &NeuralGraphSpec,
    schedule: &[(usize, usize)],
    max_seq_len: usize,
) -> Vec<UniversalSlotState> {
    let mut slot_states = Vec::with_capacity(schedule.len());
    for &(_pass, l_idx) in schedule {
        let st = match spec.layers[l_idx].sequence_mixer {
            SequenceMixerKind::FullGqa { n_kv_heads, head_dim, .. }
            | SequenceMixerKind::SparseIndexedGqa { n_kv_heads, head_dim, .. } => {
                UniversalSlotState::Gqa(SlidingKvRingState::new(
                    max_seq_len, 0, usize::from(n_kv_heads) * usize::from(head_dim),
                ))
            }
            SequenceMixerKind::SlidingGqa { n_kv_heads, head_dim, window, sink_tokens, .. } => {
                UniversalSlotState::Gqa(SlidingKvRingState::new(
                    (window as usize).min(max_seq_len),
                    usize::from(sink_tokens),
                    usize::from(n_kv_heads) * usize::from(head_dim),
                ))
            }
            SequenceMixerKind::MlaAbsorbedLatent { kv_lora, qk_rope, .. } => {
                UniversalSlotState::Mla(MlaLatentCacheState::new(
                    usize::from(kv_lora), usize::from(qk_rope), max_seq_len,
                ))
            }
            SequenceMixerKind::GatedDeltaNet { n_k_heads, n_v_heads, k_dim, conv_k, .. } => {
                let conv_dim = (2 * usize::from(n_k_heads) + usize::from(n_v_heads)) * usize::from(k_dim);
                UniversalSlotState::DeltaNet {
                    conv_state: vec![0.0f32; usize::from(conv_k).saturating_sub(1) * conv_dim],
                    recurrent_state: vec![
                        0.0f32; usize::from(n_v_heads) * usize::from(k_dim) * usize::from(k_dim)
                    ],
                }
            }
            SequenceMixerKind::KdaLinearAttn { n_heads, head_dim, conv_k } => {
                UniversalSlotState::Kda(KdaLinearAttnState::new(
                    usize::from(n_heads), usize::from(head_dim), usize::from(conv_k),
                ))
            }
            SequenceMixerKind::Mamba2Ssm { d_inner, d_state, n_heads, conv_k } => {
                UniversalSlotState::Mamba2(Mamba2SsmState::new(
                    d_inner as usize, usize::from(d_state), usize::from(n_heads), usize::from(conv_k),
                ))
            }
            SequenceMixerKind::ShortGatedConv { hidden, taps } => {
                UniversalSlotState::ShortConv(ShortGatedConvState::new(
                    hidden as usize, usize::from(taps),
                ))
            }
        };
        slot_states.push(st);
    }
    slot_states
}
