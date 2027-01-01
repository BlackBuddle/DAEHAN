// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Authoritative HuggingFace `config.json` -> [`daehan_contract::NeuralGraphSpec`] family registry
//! (`17` families + nested `text_config` + fail-closed dimension checks) and universal multi-dialect
//! chat prompt formatting (`X05`; `0` unsafe, `0` OS I/O, `0` external crates).

pub use daehan_contract::ChatDialect;

use daehan_contract::{
    ChannelMixerKind, LayerDescriptor, NeuralGraphSpec, ResidualBusKind, RouterScoringKind,
    SequenceMixerKind,
};

use crate::json_mini::{parse_json, JsonValue};
use crate::tokenizer::{CHATML_IM_END, CHATML_IM_START, THINK_CLOSE, THINK_OPEN};
use crate::tool_call_codec::{TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN};

/// Authoritative universal model family resolver (`X05`).
pub struct FamilyRegistry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FamilyTag {
    Qwen4Moe,
    Qwen4Exp,
    Qwen35Moe,
    Qwen3Moe,
    Qwen3,
    Llama,
    Llama4,
    Gemma2,
    Gemma3Text,
    Mistral,
    DeepSeekV3,
    DeepSeekV4,
    KimiK3,
    Glm5Next,
    Olmoe,
    Lfm3,
    Inkling,
}

impl FamilyTag {
    fn parse(model_type: &str) -> Option<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "qwen4_moe" | "qwen4_moe_text" => Some(Self::Qwen4Moe),
            "qwen4_exp" | "qwen4_exp_text" => Some(Self::Qwen4Exp),
            "qwen3_5_moe" | "qwen3_6_moe" | "qwen3_next" => Some(Self::Qwen35Moe),
            "qwen3_moe" => Some(Self::Qwen3Moe),
            "qwen3" => Some(Self::Qwen3),
            "llama" => Some(Self::Llama),
            "llama4" | "llama4_text" => Some(Self::Llama4),
            "gemma2" => Some(Self::Gemma2),
            "gemma3_text" | "gemma3" => Some(Self::Gemma3Text),
            "mistral" => Some(Self::Mistral),
            "deepseek_v3" => Some(Self::DeepSeekV3),
            "deepseek_v4" => Some(Self::DeepSeekV4),
            "kimi_k3" => Some(Self::KimiK3),
            "glm5_next" => Some(Self::Glm5Next),
            "olmoe" => Some(Self::Olmoe),
            "lfm3" => Some(Self::Lfm3),
            "inkling" => Some(Self::Inkling),
            _ => None,
        }
    }

    const fn canonical_family_id(self) -> &'static str {
        match self {
            Self::Qwen4Moe => "qwen4_moe",
            Self::Qwen4Exp => "qwen4_exp",
            Self::Qwen35Moe => "qwen3_5_moe",
            Self::Qwen3Moe => "qwen3_moe",
            Self::Qwen3 => "qwen3",
            Self::Llama => "llama",
            Self::Llama4 => "llama4",
            Self::Gemma2 => "gemma2",
            Self::Gemma3Text => "gemma3_text",
            Self::Mistral => "mistral",
            Self::DeepSeekV3 => "deepseek_v3",
            Self::DeepSeekV4 => "deepseek_v4",
            Self::KimiK3 => "kimi_k3",
            Self::Glm5Next => "glm5_next",
            Self::Olmoe => "olmoe",
            Self::Lfm3 => "lfm3",
            Self::Inkling => "inkling",
        }
    }

    const fn default_chat_dialect(self) -> ChatDialect {
        match self {
            Self::Qwen4Moe | Self::Qwen4Exp | Self::Qwen35Moe => ChatDialect::QwenXmlTools,
            Self::Qwen3Moe
            | Self::Qwen3
            | Self::KimiK3
            | Self::Glm5Next
            | Self::Olmoe
            | Self::Lfm3
            | Self::Inkling => ChatDialect::ChatMlQwen,
            Self::Llama | Self::Llama4 => ChatDialect::Llama3,
            Self::Gemma2 | Self::Gemma3Text => ChatDialect::Gemma,
            Self::Mistral => ChatDialect::MistralInst,
            Self::DeepSeekV3 | Self::DeepSeekV4 => ChatDialect::DeepSeekDsml,
        }
    }

    const fn prefers_sigmoid_router(self) -> bool {
        matches!(self, Self::DeepSeekV3 | Self::DeepSeekV4 | Self::Glm5Next | Self::Llama4)
    }
}

impl FamilyRegistry {
    /// Parse a HuggingFace `config.json` into a validated universal [`NeuralGraphSpec`].
    ///
    /// Handles nested `text_config`, explicit `layer_types`, `full_attention_interval`, `linear_*`
    /// keys, MLA keys, and MoE/Dense fallback — failing closed on missing or invalid dimensions.
    pub fn resolve_from_hf_config_json(json_str: &str) -> Result<NeuralGraphSpec, String> {
        let root = parse_json(json_str).map_err(|e| format!("invalid config.json: {e}"))?;
        if root.as_object().is_none() {
            return Err("config.json root must be a JSON object".to_owned());
        }
        let has_vision = root.get("vision_config").is_some();
        let cfg = root.get("text_config").unwrap_or(&root);
        if cfg.as_object().is_none() {
            return Err("config.json text_config must be a JSON object".to_owned());
        }

        let raw_model_type = get_str(cfg, &root, "model_type")
            .ok_or_else(|| "config.json missing required 'model_type'".to_owned())?;
        let family = FamilyTag::parse(raw_model_type)
            .ok_or_else(|| format!("unsupported HF model_type '{raw_model_type}'"))?;

        let hidden_size = req_u32(cfg, &root, "hidden_size")?;
        let num_layers = req_u16(cfg, &root, "num_hidden_layers")?;
        let vocab_size = req_u32(cfg, &root, "vocab_size")?;
        let max_position_embeddings = req_u32(cfg, &root, "max_position_embeddings")?;

        let norm_eps = match get_f64(cfg, &root, "rms_norm_eps")
            .or_else(|| get_f64(cfg, &root, "layer_norm_eps"))
        {
            Some(v) if v.is_finite() && v > 0.0 => v as f32,
            Some(v) => return Err(format!("invalid norm_eps {v}")),
            None => 1e-6,
        };
        let softcap = match get_f64(cfg, &root, "attn_logit_softcapping") {
            Some(v) if v.is_finite() && v > 0.0 => Some(v as f32),
            Some(v) => return Err(format!("invalid attn_logit_softcapping {v}")),
            None => None,
        };

        let residual_bus = resolve_residual_bus(cfg, &root, num_layers)?;
        let ple_layers = parse_u16_array(cfg, &root, "ple_layer_indices")
            .or_else(|| parse_u16_array(cfg, &root, "engram_layer_indices"))
            .unwrap_or_default();
        let has_mtp = opt_u32(cfg, &root, "num_nextn_predict_layers").unwrap_or(0) > 0
            || opt_u32(cfg, &root, "mtp_num_hidden_layers").unwrap_or(0) > 0
            || matches!(get_val(cfg, &root, "has_mtp"), Some(JsonValue::Bool(true)));

        let seq_mixers = resolve_sequence_mixers(family, cfg, &root, num_layers, hidden_size)?;
        let chan_mixers = resolve_channel_mixers(family, cfg, &root, num_layers)?;

        let layers = (0..num_layers)
            .map(|idx| LayerDescriptor {
                layer_idx: idx,
                sequence_mixer: seq_mixers[usize::from(idx)],
                channel_mixer: chan_mixers[usize::from(idx)],
                softcap,
                norm_eps,
                has_ple_or_engram: ple_layers.contains(&idx),
            })
            .collect();

        let spec = NeuralGraphSpec {
            family_id: family.canonical_family_id().to_owned(),
            model_type: raw_model_type.to_owned(),
            hidden_size,
            vocab_size,
            max_position_embeddings,
            residual_bus,
            layers,
            has_mtp,
            has_vision,
            chat_dialect: family.default_chat_dialect(),
        };
        spec.validate()?;
        Ok(spec)
    }
}

fn resolve_residual_bus(
    cfg: &JsonValue,
    root: &JsonValue,
    num_layers: u16,
) -> Result<ResidualBusKind, String> {
    if let Some(passes) = opt_u16(cfg, root, "loop_passes") {
        let start = opt_u16(cfg, root, "loop_start_layer").unwrap_or(0);
        let end = opt_u16(cfg, root, "loop_end_layer")
            .unwrap_or_else(|| num_layers.saturating_sub(1));
        let p = u8::try_from(passes).map_err(|_| "loop_passes overflows u8".to_owned())?;
        return Ok(ResidualBusKind::LoopPass { start, end, passes: p });
    }
    if let Some(s) = opt_u16(cfg, root, "hc_count")
        .or_else(|| opt_u16(cfg, root, "hyper_connection_streams"))
    {
        if s > 1 {
            let streams = u8::try_from(s).map_err(|_| "hc_count overflows u8".to_owned())?;
            let lowrank = opt_u16(cfg, root, "hc_lowrank")
                .or_else(|| opt_u16(cfg, root, "hyper_connection_lowrank"))
                .ok_or_else(|| "HyperConnections requires 'hc_lowrank' when hc_count > 1".to_owned())?;
            return Ok(ResidualBusKind::HyperConnections { streams, lowrank });
        }
    }
    Ok(ResidualBusKind::Single)
}

fn resolve_gqa_dims(
    cfg: &JsonValue,
    root: &JsonValue,
    hidden_size: u32,
) -> Result<(u16, u16, u16), String> {
    let n_heads = req_u16(cfg, root, "num_attention_heads")?;
    let n_kv_heads = opt_u16(cfg, root, "num_key_value_heads").unwrap_or(n_heads);
    let head_dim = match opt_u16(cfg, root, "head_dim") {
        Some(hd) => hd,
        None => {
            if n_heads == 0 || hidden_size % u32::from(n_heads) != 0 {
                return Err("missing 'head_dim' and hidden_size indivisible by num_attention_heads".to_owned());
            }
            u16::try_from(hidden_size / u32::from(n_heads))
                .map_err(|_| "derived head_dim overflows u16".to_owned())?
        }
    };
    Ok((n_heads, n_kv_heads, head_dim))
}

fn build_deltanet_mixer(cfg: &JsonValue, root: &JsonValue) -> Result<SequenceMixerKind, String> {
    let n_k_heads = req_u16(cfg, root, "linear_num_key_heads")?;
    let n_v_heads = req_u16(cfg, root, "linear_num_value_heads")?;
    let k_dim = req_u16(cfg, root, "linear_key_head_dim")?;
    let v_dim = opt_u16(cfg, root, "linear_value_head_dim").unwrap_or(k_dim);
    let conv_k = u8::try_from(opt_u16(cfg, root, "linear_conv_kernel_dim").unwrap_or(4))
        .map_err(|_| "linear_conv_kernel_dim overflows u8".to_owned())?;
    Ok(SequenceMixerKind::GatedDeltaNet { n_k_heads, n_v_heads, k_dim, v_dim, conv_k })
}

fn build_mla_mixer(cfg: &JsonValue, root: &JsonValue) -> Result<SequenceMixerKind, String> {
    Ok(SequenceMixerKind::MlaAbsorbedLatent {
        n_heads: req_u16(cfg, root, "num_attention_heads")?,
        q_lora: opt_u16(cfg, root, "q_lora_rank").unwrap_or(0),
        kv_lora: req_u16(cfg, root, "kv_lora_rank")?,
        qk_nope: req_u16(cfg, root, "qk_nope_head_dim")?,
        qk_rope: req_u16(cfg, root, "qk_rope_head_dim")?,
        v_head: req_u16(cfg, root, "v_head_dim")?,
    })
}

fn build_kda_mixer(
    cfg: &JsonValue,
    root: &JsonValue,
    hidden_size: u32,
) -> Result<SequenceMixerKind, String> {
    let n_heads = opt_u16(cfg, root, "kda_num_heads")
        .or_else(|| opt_u16(cfg, root, "linear_num_key_heads"))
        .or_else(|| opt_u16(cfg, root, "num_attention_heads"))
        .ok_or_else(|| "KDA layer missing head count".to_owned())?;
    let head_dim = opt_u16(cfg, root, "kda_head_dim")
        .or_else(|| opt_u16(cfg, root, "linear_key_head_dim"))
        .or_else(|| opt_u16(cfg, root, "head_dim"))
        .or_else(|| {
            (n_heads > 0 && hidden_size % u32::from(n_heads) == 0)
                .then(|| u16::try_from(hidden_size / u32::from(n_heads)).ok())
                .flatten()
        })
        .ok_or_else(|| "KDA layer missing head_dim".to_owned())?;
    let conv_k = u8::try_from(
        opt_u16(cfg, root, "kda_conv_kernel_dim")
            .or_else(|| opt_u16(cfg, root, "linear_conv_kernel_dim"))
            .unwrap_or(4),
    )
    .map_err(|_| "kda conv_k overflows u8".to_owned())?;
    Ok(SequenceMixerKind::KdaLinearAttn { n_heads, head_dim, conv_k })
}

fn build_mamba2_mixer(
    cfg: &JsonValue,
    root: &JsonValue,
    hidden_size: u32,
) -> Result<SequenceMixerKind, String> {
    let d_inner = opt_u32(cfg, root, "mamba_d_inner")
        .or_else(|| opt_u32(cfg, root, "d_inner"))
        .unwrap_or(hidden_size.saturating_mul(2));
    let d_state = opt_u16(cfg, root, "mamba_d_state")
        .or_else(|| opt_u16(cfg, root, "d_state"))
        .ok_or_else(|| "Mamba2Ssm missing mamba_d_state/d_state".to_owned())?;
    let n_heads = opt_u16(cfg, root, "mamba_n_heads")
        .or_else(|| opt_u16(cfg, root, "num_attention_heads"))
        .ok_or_else(|| "Mamba2Ssm missing mamba_n_heads".to_owned())?;
    let conv_k = u8::try_from(
        opt_u16(cfg, root, "mamba_d_conv")
            .or_else(|| opt_u16(cfg, root, "linear_conv_kernel_dim"))
            .unwrap_or(4),
    )
    .map_err(|_| "mamba_d_conv overflows u8".to_owned())?;
    Ok(SequenceMixerKind::Mamba2Ssm { d_inner, d_state, n_heads, conv_k })
}

fn build_short_conv_mixer(
    cfg: &JsonValue,
    root: &JsonValue,
    hidden_size: u32,
) -> Result<SequenceMixerKind, String> {
    let taps_u16 = opt_u16(cfg, root, "conv_taps")
        .or_else(|| opt_u16(cfg, root, "short_conv_taps"))
        .or_else(|| opt_u16(cfg, root, "linear_conv_kernel_dim"))
        .ok_or_else(|| "ShortGatedConv missing conv_taps/short_conv_taps".to_owned())?;
    let taps = u8::try_from(taps_u16).map_err(|_| "conv_taps overflows u8".to_owned())?;
    Ok(SequenceMixerKind::ShortGatedConv { hidden: hidden_size, taps })
}

fn build_sparse_gqa_mixer(
    cfg: &JsonValue,
    root: &JsonValue,
    hidden_size: u32,
) -> Result<SequenceMixerKind, String> {
    let (n_heads, n_kv_heads, head_dim) = resolve_gqa_dims(cfg, root, hidden_size)?;
    let budget = opt_u32(cfg, root, "qsa_indexer_budget")
        .or_else(|| opt_u32(cfg, root, "sparse_budget"))
        .ok_or_else(|| "SparseIndexedGqa missing qsa_indexer_budget/sparse_budget".to_owned())?;
    let ratio = opt_u16(cfg, root, "qsa_compress_ratio")
        .or_else(|| opt_u16(cfg, root, "sparse_ratio"))
        .unwrap_or(4);
    let idx_heads = opt_u16(cfg, root, "qsa_idx_heads").unwrap_or(n_kv_heads);
    let idx_head_dim = opt_u16(cfg, root, "qsa_idx_head_dim").unwrap_or(128.min(head_dim));
    Ok(SequenceMixerKind::SparseIndexedGqa {
        n_heads,
        n_kv_heads,
        head_dim,
        budget,
        ratio,
        idx_heads,
        idx_head_dim,
    })
}

fn full_gqa(cfg: &JsonValue, root: &JsonValue, hidden_size: u32) -> Result<SequenceMixerKind, String> {
    let (n_heads, n_kv_heads, head_dim) = resolve_gqa_dims(cfg, root, hidden_size)?;
    Ok(SequenceMixerKind::FullGqa { n_heads, n_kv_heads, head_dim })
}

fn sliding_gqa(
    cfg: &JsonValue,
    root: &JsonValue,
    hidden_size: u32,
    window: u32,
) -> Result<SequenceMixerKind, String> {
    let (n_heads, n_kv_heads, head_dim) = resolve_gqa_dims(cfg, root, hidden_size)?;
    let sink_tokens = opt_u16(cfg, root, "sink_tokens").unwrap_or(0);
    Ok(SequenceMixerKind::SlidingGqa { n_heads, n_kv_heads, head_dim, window, sink_tokens })
}

fn resolve_sequence_mixers(
    family: FamilyTag,
    cfg: &JsonValue,
    root: &JsonValue,
    num_layers: u16,
    hidden_size: u32,
) -> Result<Vec<SequenceMixerKind>, String> {
    let n = usize::from(num_layers);
    if let Some(arr) = get_val(cfg, root, "layer_types").and_then(JsonValue::as_array) {
        if arr.len() != n {
            return Err(format!(
                "layer_types length {} != num_hidden_layers {num_layers}",
                arr.len()
            ));
        }
        let mut out = Vec::with_capacity(n);
        for (i, item) in arr.iter().enumerate() {
            let kind = item.as_str().ok_or_else(|| format!("layer_types[{i}] must be string"))?;
            let mixer = match kind.trim().to_ascii_lowercase().as_str() {
                "full_attention" | "full_gqa" | "attention" => full_gqa(cfg, root, hidden_size)?,
                "sliding_attention" | "sliding_window" => {
                    let w = req_u32(cfg, root, "sliding_window")?;
                    sliding_gqa(cfg, root, hidden_size, w)?
                }
                "sparse_attention" | "qsa" | "sparse_indexed" => build_sparse_gqa_mixer(cfg, root, hidden_size)?,
                "mla" | "mla_attention" => build_mla_mixer(cfg, root)?,
                "linear_attention" | "gated_deltanet" | "deltanet" => build_deltanet_mixer(cfg, root)?,
                "kda" | "kda_linear_attention" => build_kda_mixer(cfg, root, hidden_size)?,
                "mamba" | "mamba2" | "ssm" => build_mamba2_mixer(cfg, root, hidden_size)?,
                "conv" | "short_conv" | "short_gated_conv" => build_short_conv_mixer(cfg, root, hidden_size)?,
                other => return Err(format!("unknown layer_types[{i}] '{other}'")),
            };
            out.push(mixer);
        }
        return Ok(out);
    }

    let interval = opt_u16(cfg, root, "full_attention_interval").unwrap_or(0);
    let has_mla = opt_u16(cfg, root, "kv_lora_rank").is_some();
    let has_linear = opt_u16(cfg, root, "linear_num_key_heads").is_some();
    let has_qsa = opt_u32(cfg, root, "qsa_indexer_budget").is_some();
    let sliding_window = opt_u32(cfg, root, "sliding_window");

    match family {
        FamilyTag::DeepSeekV3 | FamilyTag::DeepSeekV4 | FamilyTag::Glm5Next if has_mla => {
            Ok(vec![build_mla_mixer(cfg, root)?; n])
        }
        FamilyTag::Qwen4Moe | FamilyTag::Qwen4Exp | FamilyTag::Qwen35Moe
            if interval > 1 && has_linear =>
        {
            let delta = build_deltanet_mixer(cfg, root)?;
            let attn = if has_qsa {
                build_sparse_gqa_mixer(cfg, root, hidden_size)?
            } else {
                full_gqa(cfg, root, hidden_size)?
            };
            Ok((0..num_layers).map(|l| if (l + 1) % interval == 0 { attn } else { delta }).collect())
        }
        FamilyTag::KimiK3 if interval > 1 => {
            let kda = build_kda_mixer(cfg, root, hidden_size)?;
            let attn = if has_mla { build_mla_mixer(cfg, root)? } else { full_gqa(cfg, root, hidden_size)? };
            Ok((0..num_layers).map(|l| if (l + 1) % interval == 0 { attn } else { kda }).collect())
        }
        FamilyTag::Lfm3 if interval > 1 => {
            let conv = build_short_conv_mixer(cfg, root, hidden_size)?;
            let attn = full_gqa(cfg, root, hidden_size)?;
            Ok((0..num_layers).map(|l| if (l + 1) % interval == 0 { attn } else { conv }).collect())
        }
        FamilyTag::Gemma2 if sliding_window.is_some() => {
            let full = full_gqa(cfg, root, hidden_size)?;
            let slide = sliding_gqa(cfg, root, hidden_size, sliding_window.unwrap())?;
            Ok((0..num_layers).map(|l| if l % 2 == 0 { slide } else { full }).collect())
        }
        FamilyTag::Gemma3Text if sliding_window.is_some() => {
            let full = full_gqa(cfg, root, hidden_size)?;
            let slide = sliding_gqa(cfg, root, hidden_size, sliding_window.unwrap())?;
            let pat = opt_u16(cfg, root, "sliding_window_pattern").unwrap_or(6).max(1);
            Ok((0..num_layers).map(|l| if (l + 1) % pat == 0 { full } else { slide }).collect())
        }
        FamilyTag::Mistral if sliding_window.is_some() => {
            Ok(vec![sliding_gqa(cfg, root, hidden_size, sliding_window.unwrap())?; n])
        }
        _ => Ok(vec![full_gqa(cfg, root, hidden_size)?; n]),
    }
}

fn resolve_channel_mixers(
    family: FamilyTag,
    cfg: &JsonValue,
    root: &JsonValue,
    num_layers: u16,
) -> Result<Vec<ChannelMixerKind>, String> {
    let n_experts_opt = opt_u16(cfg, root, "num_experts")
        .or_else(|| opt_u16(cfg, root, "n_routed_experts"))
        .or_else(|| opt_u16(cfg, root, "num_local_experts"));
    let dense_inter_opt = opt_u32(cfg, root, "intermediate_size");

    if let Some(n_experts) = n_experts_opt.filter(|&e| e > 0) {
        let top_k = u8::try_from(req_u16(cfg, root, "num_experts_per_tok")?)
            .map_err(|_| "num_experts_per_tok overflows u8".to_owned())?;
        let moe_inter = opt_u32(cfg, root, "moe_intermediate_size")
            .or(dense_inter_opt)
            .ok_or_else(|| "MoE config missing moe_intermediate_size/intermediate_size".to_owned())?;
        let shared_inter_opt = opt_u32(cfg, root, "shared_expert_intermediate_size");
        let shared_experts = u8::try_from(
            opt_u16(cfg, root, "n_shared_experts")
                .unwrap_or_else(|| if shared_inter_opt.unwrap_or(0) > 0 { 1 } else { 0 }),
        )
        .map_err(|_| "n_shared_experts overflows u8".to_owned())?;
        let shared_intermediate = if shared_experts > 0 {
            shared_inter_opt.unwrap_or(moe_inter)
        } else {
            0
        };
        let scoring = match get_str(cfg, root, "scoring_func") {
            Some(s) if s.eq_ignore_ascii_case("sigmoid") => RouterScoringKind::SigmoidGroupNorm,
            Some(s) if s.eq_ignore_ascii_case("softmax") => RouterScoringKind::SoftmaxTopK,
            _ if family.prefers_sigmoid_router() => RouterScoringKind::SigmoidGroupNorm,
            _ => RouterScoringKind::SoftmaxTopK,
        };
        let first_k_dense = opt_u16(cfg, root, "first_k_dense_replace").unwrap_or(0);
        let mlp_only = parse_u16_array(cfg, root, "mlp_only_layers").unwrap_or_default();
        let moe = ChannelMixerKind::RoutedMoE {
            n_experts,
            top_k,
            intermediate: moe_inter,
            shared_experts,
            shared_intermediate,
            scoring,
        };
        let mut out = Vec::with_capacity(usize::from(num_layers));
        for l in 0..num_layers {
            if l < first_k_dense || mlp_only.contains(&l) {
                let di = dense_inter_opt
                    .ok_or_else(|| "MoE hybrid dense layer missing 'intermediate_size'".to_owned())?;
                out.push(ChannelMixerKind::DenseAsSharedExpert { intermediate: di });
            } else {
                out.push(moe);
            }
        }
        return Ok(out);
    }

    let dense_inter =
        dense_inter_opt.ok_or_else(|| "dense config missing required 'intermediate_size'".to_owned())?;
    Ok(vec![ChannelMixerKind::DenseAsSharedExpert { intermediate: dense_inter }; usize::from(num_layers)])
}

/// Format system prompt, multi-turn `(role, content)` history, and active user message across
/// all supported [`ChatDialect`]s (`X05`).
#[must_use]
pub fn format_chat_prompt(
    dialect: ChatDialect,
    system: Option<&str>,
    history: &[(&str, &str)],
    user_msg: &str,
    enable_thinking: bool,
) -> String {
    let sys_opt = system.filter(|s| !s.is_empty());
    let mut out = String::new();
    match dialect {
        ChatDialect::ChatMlQwen | ChatDialect::QwenXmlTools => {
            if let Some(sys) = sys_opt {
                out.push_str(&format!("{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n"));
            }
            for &(role, content) in history {
                if dialect == ChatDialect::QwenXmlTools && role.eq_ignore_ascii_case("tool") {
                    out.push_str(&format!(
                        "{CHATML_IM_START}user\n{TOOL_RESPONSE_OPEN}\n{content}\n{TOOL_RESPONSE_CLOSE}{CHATML_IM_END}\n"
                    ));
                } else {
                    out.push_str(&format!("{CHATML_IM_START}{role}\n{content}{CHATML_IM_END}\n"));
                }
            }
            out.push_str(&format!("{CHATML_IM_START}user\n{user_msg}{CHATML_IM_END}\n{CHATML_IM_START}assistant\n"));
            if enable_thinking {
                out.push_str(&format!("{THINK_OPEN}\n"));
            } else {
                out.push_str(&format!("{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"));
            }
        }
        ChatDialect::Llama3 => {
            out.push_str("<|begin_of_text|>");
            if let Some(sys) = sys_opt {
                out.push_str(&format!("<|start_header_id|>system<|end_header_id|>\n\n{sys}<|eot_id|>"));
            }
            for &(role, content) in history {
                out.push_str(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"));
            }
            out.push_str(&format!(
                "<|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            ));
            if enable_thinking {
                out.push_str(&format!("{THINK_OPEN}\n"));
            }
        }
        ChatDialect::Gemma => {
            out.push_str("<bos>");
            let mut pending_sys = sys_opt;
            for &(role, content) in history {
                let gr = if role.eq_ignore_ascii_case("assistant") { "model" } else { "user" };
                out.push_str(&format!("<start_of_turn>{gr}\n"));
                if gr == "user" {
                    if let Some(sys) = pending_sys.take() {
                        out.push_str(&format!("{sys}\n\n"));
                    }
                }
                out.push_str(&format!("{content}<end_of_turn>\n"));
            }
            out.push_str("<start_of_turn>user\n");
            if let Some(sys) = pending_sys.take() {
                out.push_str(&format!("{sys}\n\n"));
            }
            out.push_str(&format!("{user_msg}<end_of_turn>\n<start_of_turn>model\n"));
            if enable_thinking {
                out.push_str(&format!("{THINK_OPEN}\n"));
            }
        }
        ChatDialect::MistralInst => {
            out.push_str("<s>");
            let mut pending_sys = sys_opt;
            for &(role, content) in history {
                if role.eq_ignore_ascii_case("assistant") {
                    out.push_str(&format!(" {content}</s>"));
                } else {
                    out.push_str("[INST] ");
                    if let Some(sys) = pending_sys.take() {
                        out.push_str(&format!("{sys}\n\n"));
                    }
                    out.push_str(&format!("{content} [/INST]"));
                }
            }
            out.push_str("[INST] ");
            if let Some(sys) = pending_sys.take() {
                out.push_str(&format!("{sys}\n\n"));
            }
            out.push_str(&format!("{user_msg} [/INST]"));
            if enable_thinking {
                out.push_str(&format!("{THINK_OPEN}\n"));
            }
        }
        ChatDialect::DeepSeekDsml => {
            out.push_str("<｜begin▁of▁sentence｜>");
            if let Some(sys) = sys_opt {
                out.push_str(sys);
            }
            for &(role, content) in history {
                if role.eq_ignore_ascii_case("assistant") {
                    out.push_str(&format!("<｜Assistant｜>{content}<｜end▁of▁sentence｜>"));
                } else if role.eq_ignore_ascii_case("tool") {
                    out.push_str(&format!("<｜DSML｜function_response>{content}</｜DSML｜function_response>"));
                } else {
                    out.push_str(&format!("<｜User｜>{content}"));
                }
            }
            out.push_str(&format!("<｜User｜>{user_msg}<｜Assistant｜>"));
            if enable_thinking {
                out.push_str(&format!("{THINK_OPEN}\n"));
            } else {
                out.push_str(THINK_CLOSE);
            }
        }
        ChatDialect::Raw => {
            if let Some(sys) = sys_opt {
                out.push_str(&format!("{sys}\n"));
            }
            for &(_, content) in history {
                out.push_str(&format!("{content}\n"));
            }
            out.push_str(user_msg);
        }
    }
    out
}

fn get_val<'a>(cfg: &'a JsonValue, root: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    cfg.get(key).or_else(|| root.get(key))
}

fn get_str<'a>(cfg: &'a JsonValue, root: &'a JsonValue, key: &str) -> Option<&'a str> {
    get_val(cfg, root, key).and_then(JsonValue::as_str)
}

fn get_f64(cfg: &JsonValue, root: &JsonValue, key: &str) -> Option<f64> {
    get_val(cfg, root, key).and_then(JsonValue::as_f64)
}

fn opt_u32(cfg: &JsonValue, root: &JsonValue, key: &str) -> Option<u32> {
    get_val(cfg, root, key).and_then(JsonValue::as_u64).and_then(|v| u32::try_from(v).ok())
}

fn opt_u16(cfg: &JsonValue, root: &JsonValue, key: &str) -> Option<u16> {
    get_val(cfg, root, key).and_then(JsonValue::as_u64).and_then(|v| u16::try_from(v).ok())
}

fn req_u32(cfg: &JsonValue, root: &JsonValue, key: &str) -> Result<u32, String> {
    let v = get_val(cfg, root, key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("config.json missing or non-integer required field '{key}'"))?;
    let val = u32::try_from(v).map_err(|_| format!("field '{key}' overflows u32"))?;
    if val == 0 {
        return Err(format!("required field '{key}' must be > 0"));
    }
    Ok(val)
}

fn req_u16(cfg: &JsonValue, root: &JsonValue, key: &str) -> Result<u16, String> {
    let v = get_val(cfg, root, key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("config.json missing or non-integer required field '{key}'"))?;
    let val = u16::try_from(v).map_err(|_| format!("field '{key}' overflows u16"))?;
    if val == 0 {
        return Err(format!("required field '{key}' must be > 0"));
    }
    Ok(val)
}

fn parse_u16_array(cfg: &JsonValue, root: &JsonValue, key: &str) -> Option<Vec<u16>> {
    let arr = get_val(cfg, root, key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(u16::try_from(item.as_u64()?).ok()?);
    }
    Some(out)
}
