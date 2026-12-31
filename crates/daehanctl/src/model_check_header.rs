// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Header-only `daehanctl models check-header <path>` helper and [`NeuralGraphSpec`] ->
//! [`ModelArchSpec`] adapter (`X05`; `0` payload reads, `0` unsafe, `0` external crates).

use std::path::Path;

use daehan_contract::{
    AttentionKind, ChannelMixerKind, ChatDialect, ChatTemplateKind, FfnKind, ModelArchSpec,
    NeuralGraphSpec, ResidualBusKind, ResidualKind, SequenceMixerKind,
};
use daehan_core::json_escape_str;
use daehan_slab::{inspect_header_only, DirectHeaderCheckReport};

/// Project an authoritative [`NeuralGraphSpec`] into a [`ModelArchSpec`] registry summary.
#[must_use]
pub fn arch_spec_from_graph(spec: &NeuralGraphSpec) -> ModelArchSpec {
    let layer_attention = spec
        .layers
        .iter()
        .map(|l| match l.sequence_mixer {
            SequenceMixerKind::GatedDeltaNet { .. }
            | SequenceMixerKind::KdaLinearAttn { .. }
            | SequenceMixerKind::Mamba2Ssm { .. }
            | SequenceMixerKind::ShortGatedConv { .. } => AttentionKind::GatedDeltaNet,
            SequenceMixerKind::SparseIndexedGqa { .. } => AttentionKind::Qsa,
            SequenceMixerKind::MlaAbsorbedLatent { .. } => AttentionKind::Mla,
            SequenceMixerKind::FullGqa { .. } | SequenceMixerKind::SlidingGqa { .. } => {
                AttentionKind::Gqa
            }
        })
        .collect();
    let (residual_kind, hc_count, hc_lowrank) = match spec.residual_bus {
        ResidualBusKind::HyperConnections { streams, lowrank } => {
            (ResidualKind::HyperConnection4, u16::from(streams), lowrank)
        }
        _ => (ResidualKind::Standard, 1, 0),
    };
    let (ffn_kind, intermediate_dim, experts_per_layer, active_top_k) = spec
        .layers
        .iter()
        .find_map(|l| match l.channel_mixer {
            ChannelMixerKind::RoutedMoE {
                n_experts,
                top_k,
                intermediate,
                ..
            } => Some((FfnKind::SparseMoe, intermediate, n_experts, u16::from(top_k))),
            ChannelMixerKind::DenseAsSharedExpert { .. } => None,
        })
        .unwrap_or_else(|| {
            let inter = match spec.layers[0].channel_mixer {
                ChannelMixerKind::DenseAsSharedExpert { intermediate } => intermediate,
                ChannelMixerKind::RoutedMoE { intermediate, .. } => intermediate,
            };
            let fk = if matches!(spec.family_id.as_str(), "gemma2" | "gemma3_text") {
                FfnKind::DenseGeGlu
            } else {
                FfnKind::DenseSwiGlu
            };
            (fk, inter, 0, 0)
        });
    let chat_template = match spec.chat_dialect {
        ChatDialect::ChatMlQwen | ChatDialect::QwenXmlTools => ChatTemplateKind::Qwen,
        ChatDialect::Llama3 => ChatTemplateKind::Llama3,
        ChatDialect::Gemma => ChatTemplateKind::Gemma,
        ChatDialect::MistralInst | ChatDialect::DeepSeekDsml => ChatTemplateKind::ChatMl,
        ChatDialect::Raw => ChatTemplateKind::Raw,
    };
    ModelArchSpec {
        arch_name: spec.family_id.clone(),
        num_layers: spec.layers.len() as u16,
        hidden_dim: spec.hidden_size,
        intermediate_dim,
        vocab_size: spec.vocab_size,
        layer_attention,
        residual_kind,
        hc_count,
        hc_lowrank,
        ffn_kind,
        experts_per_layer,
        active_top_k,
        has_ple: spec.layers.iter().any(|l| l.has_ple_or_engram),
        ple_layer_indices: spec
            .layers
            .iter()
            .filter(|l| l.has_ple_or_engram)
            .map(|l| l.layer_idx)
            .collect(),
        qsa_indexer_budget: 2048,
        qsa_compress_ratio: 4,
        mtp_num_layers: u16::from(spec.has_mtp),
        chat_template,
        gemma_rms_norm_offset: matches!(
            spec.family_id.as_str(),
            "qwen4_moe" | "qwen4_exp" | "gemma2" | "gemma3_text"
        ),
        deltanet_output_gate_sigmoid: matches!(spec.family_id.as_str(), "qwen4_moe" | "qwen4_exp"),
    }
}

/// Header-only model compatibility & segment-bounded memory check (`X05`; `0` payload reads).
pub fn check_model_header(
    path: &Path,
    context_len: usize,
    prefill_segment_rows: usize,
    kv_bytes_per_elem: usize,
) -> Result<DirectHeaderCheckReport, String> {
    inspect_header_only(path, context_len, prefill_segment_rows, kv_bytes_per_elem).map_err(|e| {
        format!(
            "{{\"status\":\"error\",\"supported\":false,\"error\":{}}}",
            json_escape_str(&e.to_string())
        )
    })
}
