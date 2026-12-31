// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Declarative universal `NeuralGraphSpec` and dynamic `(L, E)` residency bitmap geometry
//! (`X04`, `<= 256` layers x `<= 1024` experts; `0` unsafe, `0` OS I/O, `0` external crates).

use crate::hot_format::{AttentionKind, ChatTemplateKind, FfnKind, ModelArchSpec, ResidualKind};

/// Hard ceiling on transformer/recurrent layer count supported by dynamic residency bitmaps.
pub const MAX_GRAPH_LAYERS: usize = 256;
/// Hard ceiling on routed experts per layer supported by dynamic residency bitmaps.
pub const MAX_GRAPH_EXPERTS_PER_LAYER: usize = 1024;
/// Number of residency bits packed into each `u64` bitmap word.
pub const RESIDENCY_BITMAP_BITS_PER_WORD: usize = 64;

/// Prompt formatting dialect across supported universal model families (`X04` / `X05`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChatDialect {
    ChatMlQwen = 1,
    QwenXmlTools = 2,
    Llama3 = 3,
    Gemma = 4,
    MistralInst = 5,
    DeepSeekDsml = 6,
    Raw = 7,
}

impl ChatDialect {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChatMlQwen => "ChatMlQwen",
            Self::QwenXmlTools => "QwenXmlTools",
            Self::Llama3 => "Llama3",
            Self::Gemma => "Gemma",
            Self::MistralInst => "MistralInst",
            Self::DeepSeekDsml => "DeepSeekDsml",
            Self::Raw => "Raw",
        }
    }
}

/// Inter-layer residual stream topology (`Single`, `HyperConnections`, or `LoopPass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualBusKind {
    Single,
    HyperConnections { streams: u8, lowrank: u16 },
    LoopPass { start: u16, end: u16, passes: u8 },
}

/// Per-layer token/sequence mixing operator across attention, latent, recurrent, SSM, and conv families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SequenceMixerKind {
    FullGqa {
        n_heads: u16,
        n_kv_heads: u16,
        head_dim: u16,
    },
    SlidingGqa {
        n_heads: u16,
        n_kv_heads: u16,
        head_dim: u16,
        window: u32,
        sink_tokens: u16,
    },
    SparseIndexedGqa {
        n_heads: u16,
        n_kv_heads: u16,
        head_dim: u16,
        budget: u32,
        ratio: u16,
        idx_heads: u16,
        idx_head_dim: u16,
    },
    MlaAbsorbedLatent {
        n_heads: u16,
        q_lora: u16,
        kv_lora: u16,
        qk_nope: u16,
        qk_rope: u16,
        v_head: u16,
    },
    GatedDeltaNet {
        n_k_heads: u16,
        n_v_heads: u16,
        k_dim: u16,
        v_dim: u16,
        conv_k: u8,
    },
    KdaLinearAttn {
        n_heads: u16,
        head_dim: u16,
        conv_k: u8,
    },
    Mamba2Ssm {
        d_inner: u32,
        d_state: u16,
        n_heads: u16,
        conv_k: u8,
    },
    ShortGatedConv {
        hidden: u32,
        taps: u8,
    },
}

impl SequenceMixerKind {
    /// Returns `true` if this mixer maintains an O(1)-in-context recurrent/SSM/conv state.
    #[must_use]
    pub const fn is_fixed_state(self) -> bool {
        matches!(
            self,
            Self::GatedDeltaNet { .. }
                | Self::KdaLinearAttn { .. }
                | Self::Mamba2Ssm { .. }
                | Self::ShortGatedConv { .. }
        )
    }
}

/// MoE router gating activation & normalization rule.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RouterScoringKind {
    SoftmaxTopK = 1,
    SigmoidGroupNorm = 2,
}

/// Per-layer feed-forward / channel mixing topology (dense unified as shared-expert path or routed MoE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChannelMixerKind {
    DenseAsSharedExpert {
        intermediate: u32,
    },
    RoutedMoE {
        n_experts: u16,
        top_k: u8,
        intermediate: u32,
        shared_experts: u8,
        shared_intermediate: u32,
        scoring: RouterScoringKind,
    },
}

impl ChannelMixerKind {
    /// Number of routed experts configured in this layer (`0` for dense layers).
    #[must_use]
    pub const fn routed_experts(self) -> u16 {
        match self {
            Self::DenseAsSharedExpert { .. } => 0,
            Self::RoutedMoE { n_experts, .. } => n_experts,
        }
    }
}

/// Declarative per-layer compute graph node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerDescriptor {
    pub layer_idx: u16,
    pub sequence_mixer: SequenceMixerKind,
    pub channel_mixer: ChannelMixerKind,
    pub softcap: Option<f32>,
    pub norm_eps: f32,
    pub has_ple_or_engram: bool,
}

/// Universal declarative neural graph specification driving Dense, MoE, Hybrid, MLA, KDA,
/// Mamba2, ShortConv, LoopPass, and VLM backbones through a single runtime contract (`X04`).
#[derive(Debug, Clone, PartialEq)]
pub struct NeuralGraphSpec {
    pub family_id: String,
    pub model_type: String,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub max_position_embeddings: u32,
    pub residual_bus: ResidualBusKind,
    pub layers: Vec<LayerDescriptor>,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub chat_dialect: ChatDialect,
}

impl NeuralGraphSpec {
    /// Maximum routed experts per layer across all layers (`0` if dense-only).
    #[must_use]
    pub fn max_experts_per_layer(&self) -> usize {
        self.layers
            .iter()
            .map(|l| usize::from(l.channel_mixer.routed_experts()))
            .max()
            .unwrap_or(0)
    }

    /// Total `u64` words required for this graph's dynamic GPU expert residency bitmap.
    #[must_use]
    pub fn residency_bitmap_words(&self) -> usize {
        residency_bitmap_words(self.layers.len(), self.max_experts_per_layer())
    }

    /// Fail-closed structural and numerical invariant check for [`NeuralGraphSpec`].
    pub fn validate(&self) -> Result<(), String> {
        if self.family_id.trim().is_empty() {
            return Err("NeuralGraphSpec.family_id must be non-empty".to_owned());
        }
        if self.model_type.trim().is_empty() {
            return Err("NeuralGraphSpec.model_type must be non-empty".to_owned());
        }
        if self.hidden_size == 0 {
            return Err("NeuralGraphSpec.hidden_size must be > 0".to_owned());
        }
        if self.vocab_size == 0 {
            return Err("NeuralGraphSpec.vocab_size must be > 0".to_owned());
        }
        if self.max_position_embeddings == 0 {
            return Err("NeuralGraphSpec.max_position_embeddings must be > 0".to_owned());
        }
        if self.layers.is_empty() || self.layers.len() > MAX_GRAPH_LAYERS {
            return Err(format!(
                "NeuralGraphSpec.layers count {} must be in 1..={MAX_GRAPH_LAYERS}",
                self.layers.len()
            ));
        }

        match self.residual_bus {
            ResidualBusKind::Single => {}
            ResidualBusKind::HyperConnections { streams, lowrank } => {
                if streams < 2 || lowrank == 0 {
                    return Err(format!(
                        "HyperConnections requires streams >= 2 and lowrank > 0 (got streams={streams}, lowrank={lowrank})"
                    ));
                }
            }
            ResidualBusKind::LoopPass { start, end, passes } => {
                if passes == 0 || start > end || usize::from(end) >= self.layers.len() {
                    return Err(format!(
                        "LoopPass invalid bounds start={start}, end={end}, passes={passes} for {} layers",
                        self.layers.len()
                    ));
                }
            }
        }

        for (idx, layer) in self.layers.iter().enumerate() {
            if usize::from(layer.layer_idx) != idx {
                return Err(format!(
                    "layer[{idx}] carries non-canonical layer_idx {}",
                    layer.layer_idx
                ));
            }
            if !layer.norm_eps.is_finite() || layer.norm_eps <= 0.0 {
                return Err(format!(
                    "layer[{idx}] norm_eps must be finite and > 0.0 (got {})",
                    layer.norm_eps
                ));
            }
            if let Some(cap) = layer.softcap {
                if !cap.is_finite() || cap <= 0.0 {
                    return Err(format!(
                        "layer[{idx}] softcap must be finite and > 0.0 (got {cap})"
                    ));
                }
            }
            validate_sequence_mixer(idx, layer.sequence_mixer)?;
            validate_channel_mixer(idx, layer.channel_mixer)?;
        }
        Ok(())
    }

    /// Upcast a legacy `v3.x` [`ModelArchSpec`] into a universal [`NeuralGraphSpec`].
    #[must_use]
    pub fn from_model_arch_spec(spec: &ModelArchSpec) -> Self {
        let is_qwen_hybrid = spec
            .layer_attention
            .iter()
            .any(|a| matches!(a, AttentionKind::GatedDeltaNet | AttentionKind::Qsa));

        let (gqa_heads, gqa_kv_heads, gqa_head_dim) =
            if is_qwen_hybrid && spec.hidden_dim == 2048 {
                (16u16, 2u16, 256u16)
            } else {
                let hd = if spec.hidden_dim >= 128 && spec.hidden_dim % 128 == 0 {
                    128u16
                } else if spec.hidden_dim >= 64 && spec.hidden_dim % 64 == 0 {
                    64u16
                } else {
                    (spec.hidden_dim.clamp(1, u32::from(u16::MAX))) as u16
                };
                let nh = ((spec.hidden_dim / u32::from(hd)).max(1)).min(u32::from(u16::MAX)) as u16;
                let nkv = if nh >= 4 && nh % 4 == 0 {
                    nh / 4
                } else if nh >= 2 && nh % 2 == 0 {
                    nh / 2
                } else {
                    nh
                };
                (nh, nkv, hd)
            };

        let residual_bus = match spec.residual_kind {
            ResidualKind::Standard => ResidualBusKind::Single,
            ResidualKind::HyperConnection4 => ResidualBusKind::HyperConnections {
                streams: spec.hc_count.min(u16::from(u8::MAX)) as u8,
                lowrank: spec.hc_lowrank,
            },
        };

        let channel_mixer = match spec.ffn_kind {
            FfnKind::DenseSwiGlu | FfnKind::DenseGeGlu => ChannelMixerKind::DenseAsSharedExpert {
                intermediate: spec.intermediate_dim,
            },
            FfnKind::SparseMoe => ChannelMixerKind::RoutedMoE {
                n_experts: spec.experts_per_layer,
                top_k: spec.active_top_k.min(u16::from(u8::MAX)) as u8,
                intermediate: spec.intermediate_dim,
                shared_experts: 1,
                shared_intermediate: spec.intermediate_dim,
                scoring: RouterScoringKind::SoftmaxTopK,
            },
        };

        let chat_dialect = match spec.chat_template {
            ChatTemplateKind::Qwen => {
                if is_qwen_hybrid {
                    ChatDialect::QwenXmlTools
                } else {
                    ChatDialect::ChatMlQwen
                }
            }
            ChatTemplateKind::Llama3 => ChatDialect::Llama3,
            ChatTemplateKind::Gemma => ChatDialect::Gemma,
            ChatTemplateKind::ChatMl => ChatDialect::ChatMlQwen,
            ChatTemplateKind::Raw => ChatDialect::Raw,
        };

        let layers = spec
            .layer_attention
            .iter()
            .enumerate()
            .map(|(idx, &attn)| {
                let layer_idx = idx as u16;
                let sequence_mixer = match attn {
                    AttentionKind::Gqa => SequenceMixerKind::FullGqa {
                        n_heads: gqa_heads,
                        n_kv_heads: gqa_kv_heads,
                        head_dim: gqa_head_dim,
                    },
                    AttentionKind::GatedDeltaNet => SequenceMixerKind::GatedDeltaNet {
                        n_k_heads: 16,
                        n_v_heads: 32,
                        k_dim: 128,
                        v_dim: 128,
                        conv_k: 4,
                    },
                    AttentionKind::Qsa => SequenceMixerKind::SparseIndexedGqa {
                        n_heads: gqa_heads,
                        n_kv_heads: gqa_kv_heads,
                        head_dim: gqa_head_dim,
                        budget: spec.qsa_indexer_budget,
                        ratio: spec.qsa_compress_ratio,
                        idx_heads: gqa_kv_heads,
                        idx_head_dim: 128,
                    },
                    AttentionKind::Mla => SequenceMixerKind::MlaAbsorbedLatent {
                        n_heads: gqa_heads,
                        q_lora: 1536,
                        kv_lora: 512,
                        qk_nope: 128,
                        qk_rope: 64,
                        v_head: 128,
                    },
                };
                let has_ple_or_engram =
                    spec.has_ple && spec.ple_layer_indices.contains(&layer_idx);
                LayerDescriptor {
                    layer_idx,
                    sequence_mixer,
                    channel_mixer,
                    softcap: None,
                    norm_eps: 1e-6,
                    has_ple_or_engram,
                }
            })
            .collect();

        let model_type = if spec.has_ple || spec.residual_kind == ResidualKind::HyperConnection4 {
            "qwen4_moe".to_owned()
        } else if is_qwen_hybrid {
            "qwen3_5_moe".to_owned()
        } else if spec.ffn_kind == FfnKind::DenseGeGlu {
            "gemma2".to_owned()
        } else if spec.ffn_kind == FfnKind::DenseSwiGlu && spec.chat_template == ChatTemplateKind::Llama3 {
            "llama".to_owned()
        } else {
            spec.arch_name.to_ascii_lowercase()
        };

        Self {
            family_id: spec.arch_name.clone(),
            model_type,
            hidden_size: spec.hidden_dim,
            vocab_size: spec.vocab_size,
            max_position_embeddings: if is_qwen_hybrid { 262_144 } else { 131_072 },
            residual_bus,
            layers,
            has_mtp: spec.mtp_num_layers > 0,
            has_vision: is_qwen_hybrid,
            chat_dialect,
        }
    }
}

fn validate_sequence_mixer(idx: usize, mixer: SequenceMixerKind) -> Result<(), String> {
    match mixer {
        SequenceMixerKind::FullGqa {
            n_heads,
            n_kv_heads,
            head_dim,
        } => {
            if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || n_heads % n_kv_heads != 0 {
                return Err(format!(
                    "layer[{idx}] FullGqa invalid head geometry ({n_heads}/{n_kv_heads}x{head_dim})"
                ));
            }
        }
        SequenceMixerKind::SlidingGqa {
            n_heads,
            n_kv_heads,
            head_dim,
            window,
            sink_tokens,
        } => {
            if n_heads == 0
                || n_kv_heads == 0
                || head_dim == 0
                || n_heads % n_kv_heads != 0
                || window == 0
                || u32::from(sink_tokens) >= window
            {
                return Err(format!(
                    "layer[{idx}] SlidingGqa invalid geometry ({n_heads}/{n_kv_heads}x{head_dim}, window={window}, sink={sink_tokens})"
                ));
            }
        }
        SequenceMixerKind::SparseIndexedGqa {
            n_heads,
            n_kv_heads,
            head_dim,
            budget,
            ratio,
            idx_heads,
            idx_head_dim,
        } => {
            if n_heads == 0
                || n_kv_heads == 0
                || head_dim == 0
                || n_heads % n_kv_heads != 0
                || budget == 0
                || ratio == 0
                || idx_heads == 0
                || idx_head_dim == 0
            {
                return Err(format!("layer[{idx}] SparseIndexedGqa invalid geometry"));
            }
        }
        SequenceMixerKind::MlaAbsorbedLatent {
            n_heads,
            kv_lora,
            qk_nope,
            qk_rope,
            v_head,
            ..
        } => {
            if n_heads == 0 || kv_lora == 0 || qk_nope == 0 || qk_rope == 0 || v_head == 0 {
                return Err(format!("layer[{idx}] MlaAbsorbedLatent requires non-zero head/lora dims"));
            }
        }
        SequenceMixerKind::GatedDeltaNet {
            n_k_heads,
            n_v_heads,
            k_dim,
            v_dim,
            conv_k,
        } => {
            if n_k_heads == 0
                || n_v_heads == 0
                || n_v_heads % n_k_heads != 0
                || k_dim == 0
                || v_dim == 0
                || conv_k == 0
            {
                return Err(format!("layer[{idx}] GatedDeltaNet invalid geometry"));
            }
        }
        SequenceMixerKind::KdaLinearAttn {
            n_heads,
            head_dim,
            conv_k,
        } => {
            if n_heads == 0 || head_dim == 0 || conv_k == 0 {
                return Err(format!("layer[{idx}] KdaLinearAttn invalid geometry"));
            }
        }
        SequenceMixerKind::Mamba2Ssm {
            d_inner,
            d_state,
            n_heads,
            conv_k,
        } => {
            if d_inner == 0
                || d_state == 0
                || n_heads == 0
                || conv_k == 0
                || d_inner % u32::from(n_heads) != 0
            {
                return Err(format!("layer[{idx}] Mamba2Ssm invalid geometry"));
            }
        }
        SequenceMixerKind::ShortGatedConv { hidden, taps } => {
            if hidden == 0 || taps == 0 {
                return Err(format!("layer[{idx}] ShortGatedConv invalid geometry"));
            }
        }
    }
    Ok(())
}

fn validate_channel_mixer(idx: usize, mixer: ChannelMixerKind) -> Result<(), String> {
    match mixer {
        ChannelMixerKind::DenseAsSharedExpert { intermediate } => {
            if intermediate == 0 {
                return Err(format!("layer[{idx}] DenseAsSharedExpert intermediate must be > 0"));
            }
        }
        ChannelMixerKind::RoutedMoE {
            n_experts,
            top_k,
            intermediate,
            shared_experts,
            shared_intermediate,
            ..
        } => {
            if n_experts == 0 || usize::from(n_experts) > MAX_GRAPH_EXPERTS_PER_LAYER {
                return Err(format!(
                    "layer[{idx}] RoutedMoE n_experts {n_experts} must be in 1..={MAX_GRAPH_EXPERTS_PER_LAYER}"
                ));
            }
            if top_k == 0 || u16::from(top_k) > n_experts {
                return Err(format!(
                    "layer[{idx}] RoutedMoE top_k {top_k} must be in 1..={n_experts}"
                ));
            }
            if intermediate == 0 {
                return Err(format!("layer[{idx}] RoutedMoE intermediate must be > 0"));
            }
            if shared_experts > 0 && shared_intermediate == 0 {
                return Err(format!(
                    "layer[{idx}] RoutedMoE shared_intermediate must be > 0 when shared_experts > 0"
                ));
            }
        }
    }
    Ok(())
}

/// Number of `u64` words per layer for `max_experts_per_layer` (`ceil(E / 64)`).
#[inline]
#[must_use]
pub const fn residency_bitmap_words_per_layer(max_experts_per_layer: usize) -> usize {
    if max_experts_per_layer == 0 {
        0
    } else {
        max_experts_per_layer.div_ceil(RESIDENCY_BITMAP_BITS_PER_WORD)
    }
}

/// Total `u64` words for a dynamic `(num_layers, max_experts_per_layer)` GPU residency bitmap,
/// supporting up to `256` layers x `1024` experts (`40 x 256 -> 160`, `256 x 1024 -> 4096`).
#[inline]
#[must_use]
pub const fn residency_bitmap_words(num_layers: usize, max_experts_per_layer: usize) -> usize {
    if num_layers == 0 || max_experts_per_layer == 0 {
        return 0;
    }
    num_layers.saturating_mul(residency_bitmap_words_per_layer(max_experts_per_layer))
}

/// Fail-closed dynamic residency bitmap word count enforcing `1..=256` layers and `1..=1024` experts.
pub fn checked_residency_bitmap_words(
    num_layers: usize,
    max_experts_per_layer: usize,
) -> Result<usize, String> {
    if num_layers == 0 || num_layers > MAX_GRAPH_LAYERS {
        return Err(format!(
            "residency bitmap num_layers {num_layers} out of 1..={MAX_GRAPH_LAYERS}"
        ));
    }
    if max_experts_per_layer == 0 || max_experts_per_layer > MAX_GRAPH_EXPERTS_PER_LAYER {
        return Err(format!(
            "residency bitmap max_experts_per_layer {max_experts_per_layer} out of 1..={MAX_GRAPH_EXPERTS_PER_LAYER}"
        ));
    }
    Ok(residency_bitmap_words(num_layers, max_experts_per_layer))
}

/// Total byte size of a dynamic `(num_layers, max_experts_per_layer)` `u64` residency bitmap.
#[inline]
#[must_use]
pub const fn residency_bitmap_bytes(num_layers: usize, max_experts_per_layer: usize) -> usize {
    residency_bitmap_words(num_layers, max_experts_per_layer).saturating_mul(8)
}

/// Compute `(word_idx, bit_mask)` for `(layer_idx, expert_id)` in a dynamic residency bitmap.
#[inline]
#[must_use]
pub const fn residency_bitmap_bit_slot(
    layer_idx: usize,
    expert_id: usize,
    num_layers: usize,
    max_experts_per_layer: usize,
) -> Option<(usize, u64)> {
    if layer_idx >= num_layers || expert_id >= max_experts_per_layer {
        return None;
    }
    let wpl = residency_bitmap_words_per_layer(max_experts_per_layer);
    let word_idx = layer_idx * wpl + (expert_id >> 6);
    let mask = 1u64 << (expert_id & 63);
    Some((word_idx, mask))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_model_arch_spec_presets_validate() {
        let q36 = NeuralGraphSpec::from_model_arch_spec(&ModelArchSpec::qwen36_35b_a3b());
        q36.validate().expect("Qwen3.6 upcast valid");
        assert_eq!(q36.layers.len(), 40);
        assert_eq!(q36.residency_bitmap_words(), 160);
        assert!(matches!(
            q36.layers[0].sequence_mixer,
            SequenceMixerKind::GatedDeltaNet { .. }
        ));
        assert!(matches!(
            q36.layers[3].sequence_mixer,
            SequenceMixerKind::FullGqa { .. }
        ));

        let q4 = NeuralGraphSpec::from_model_arch_spec(&ModelArchSpec::qwen4_35b_a3b());
        q4.validate().expect("Qwen4 upcast valid");
        assert_eq!(
            q4.residual_bus,
            ResidualBusKind::HyperConnections {
                streams: 4,
                lowrank: 256
            }
        );
        assert!(q4.layers[1].has_ple_or_engram);
        assert!(matches!(
            q4.layers[3].sequence_mixer,
            SequenceMixerKind::SparseIndexedGqa { budget: 2048, ratio: 4, .. }
        ));
        assert!(q4.has_mtp);

        let llama = NeuralGraphSpec::from_model_arch_spec(&ModelArchSpec::dense_llama3_like(
            "Llama3-8B",
            32,
            4096,
            14_336,
            128_256,
        ));
        llama.validate().expect("Llama3 upcast valid");
        assert_eq!(llama.max_experts_per_layer(), 0);
        assert_eq!(llama.residency_bitmap_words(), 0);
        assert_eq!(llama.chat_dialect, ChatDialect::Llama3);
    }

    #[test]
    fn test_dynamic_residency_bitmap_scales_to_256x1024() {
        assert_eq!(residency_bitmap_words(40, 256), 160);
        assert_eq!(residency_bitmap_bytes(40, 256), 1280);
        assert_eq!(residency_bitmap_words(61, 256), 244);
        assert_eq!(residency_bitmap_words(80, 512), 640);
        assert_eq!(residency_bitmap_words(256, 1024), 4096);
        assert_eq!(residency_bitmap_bytes(256, 1024), 32_768);
        assert_eq!(residency_bitmap_words(0, 256), 0);
        assert_eq!(residency_bitmap_words(40, 0), 0);

        assert_eq!(checked_residency_bitmap_words(256, 1024), Ok(4096));
        assert!(checked_residency_bitmap_words(257, 1024).is_err());
        assert!(checked_residency_bitmap_words(256, 1025).is_err());

        let (w, m) = residency_bitmap_bit_slot(255, 1023, 256, 1024).expect("max slot");
        assert_eq!(w, 4095);
        assert_eq!(m, 1u64 << 63);
        assert_eq!(residency_bitmap_bit_slot(256, 0, 256, 1024), None);
    }

    #[test]
    fn test_neural_graph_validation_rejects_nan_and_zero_bounds() {
        let mut spec = NeuralGraphSpec::from_model_arch_spec(&ModelArchSpec::qwen36_35b_a3b());
        spec.layers[0].norm_eps = f32::NAN;
        assert!(spec.validate().is_err());

        spec.layers[0].norm_eps = 1e-6;
        spec.layers[0].softcap = Some(f32::INFINITY);
        assert!(spec.validate().is_err());

        spec.layers[0].softcap = Some(-1.0);
        assert!(spec.validate().is_err());

        spec.layers[0].softcap = Some(50.0);
        spec.hidden_size = 0;
        assert!(spec.validate().is_err());

        spec.hidden_size = 2048;
        spec.residual_bus = ResidualBusKind::LoopPass {
            start: 10,
            end: 40, // out of bounds for 40 layers
            passes: 2,
        };
        assert!(spec.validate().is_err());

        spec.residual_bus = ResidualBusKind::LoopPass {
            start: 4,
            end: 12,
            passes: 3,
        };
        spec.validate().expect("valid LoopPass bounds");
    }
}
