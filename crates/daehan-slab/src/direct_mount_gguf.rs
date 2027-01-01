// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Header-only `.gguf` direct-mount validator (`0` payload weight reads; supports Ollama
//! per-layer `attention.head_count_kv` arrays, `ssm_dt` aliases, `Q8_0` / `Q4_K_M` mixed quant
//! layouts (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q5_K`/`Q6_K`/`Q8_0`), and `GSQ-RCO` `IQ2_S` /
//! `IQ3_XXS` / `IQ3_S` validated through `TensorLayoutTag`; `0` unsafe, `0` external crates).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use daehan_contract::{
    bytes_for_elements, crc32c_update, validate_gguf_header_preamble, ChannelMixerKind,
    ChatDialect, GgmlType, GgufArchFamily, GgufValueType, LayerDescriptor, LayoutMismatchError,
    NeuralGraphSpec, ResidualBusKind, RouterScoringKind, SequenceMixerKind, TensorLayoutTag,
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAX_STRING_BYTES, GGUF_MAX_TENSOR_DIMS,
};
use daehan_core::PlannerGeometry;

use crate::direct_mount_types::{
    ggml_type_to_layout_tag, DirectHeaderCheckReport, DirectMountError, DirectSourceKind,
};

const GGUF_MAX_ARRAY_DEPTH: u8 = 4;
const HEADER_GGUF_MAX_ARRAY_ELEMENTS: u64 = 1_048_576;

enum HeaderGgufValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool,
    String(String),
    Array(Vec<HeaderGgufValue>),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl HeaderGgufValue {
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::UInt8(v) => Some(u64::from(v)),
            Self::UInt16(v) => Some(u64::from(v)),
            Self::UInt32(v) => Some(u64::from(v)),
            Self::UInt64(v) => Some(v),
            Self::Int8(v) => u64::try_from(v).ok(),
            Self::Int16(v) => u64::try_from(v).ok(),
            Self::Int32(v) => u64::try_from(v).ok(),
            Self::Int64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float32(v) => Some(f64::from(v)),
            Self::Float64(v) => Some(v),
            _ => self.as_u64().map(|u| u as f64),
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[HeaderGgufValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

struct CountingReader<R: Read> {
    inner: R,
    bytes_read: u64,
    crc: u32,
}

impl<R: Read> CountingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            bytes_read: 0,
            crc: 0,
        }
    }

    fn read_exact_counted(&mut self, buf: &mut [u8], ctx: &str) -> Result<(), DirectMountError> {
        self.inner
            .read_exact(buf)
            .map_err(|e| DirectMountError::InvalidFormat(format!("EOF reading {ctx}: {e}")))?;
        self.bytes_read = self.bytes_read.saturating_add(buf.len() as u64);
        self.crc = crc32c_update(self.crc, buf);
        Ok(())
    }

    fn read_u8(&mut self, ctx: &str) -> Result<u8, DirectMountError> {
        let mut b = [0u8; 1];
        self.read_exact_counted(&mut b, ctx)?;
        Ok(b[0])
    }

    fn read_u16(&mut self, ctx: &str) -> Result<u16, DirectMountError> {
        let mut b = [0u8; 2];
        self.read_exact_counted(&mut b, ctx)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self, ctx: &str) -> Result<u32, DirectMountError> {
        let mut b = [0u8; 4];
        self.read_exact_counted(&mut b, ctx)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self, ctx: &str) -> Result<u64, DirectMountError> {
        let mut b = [0u8; 8];
        self.read_exact_counted(&mut b, ctx)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_string(&mut self, ctx: &str) -> Result<String, DirectMountError> {
        let len = self.read_u64(ctx)?;
        if len > GGUF_MAX_STRING_BYTES {
            return Err(DirectMountError::InvalidFormat(format!(
                "GGUF string length {len} exceeds ceiling {GGUF_MAX_STRING_BYTES}"
            )));
        }
        let n = usize::try_from(len)
            .map_err(|_| DirectMountError::InvalidFormat("GGUF string length overflow".to_owned()))?;
        let mut buf = vec![0u8; n];
        self.read_exact_counted(&mut buf, ctx)?;
        String::from_utf8(buf)
            .map_err(|_| DirectMountError::InvalidFormat(format!("invalid UTF-8 in {ctx}")))
    }

    fn read_value(&mut self, vtype: GgufValueType, depth: u8) -> Result<HeaderGgufValue, DirectMountError> {
        match vtype {
            GgufValueType::UInt8 => Ok(HeaderGgufValue::UInt8(self.read_u8("kv u8")?)),
            GgufValueType::Int8 => Ok(HeaderGgufValue::Int8(self.read_u8("kv i8")? as i8)),
            GgufValueType::UInt16 => Ok(HeaderGgufValue::UInt16(self.read_u16("kv u16")?)),
            GgufValueType::Int16 => Ok(HeaderGgufValue::Int16(self.read_u16("kv i16")? as i16)),
            GgufValueType::UInt32 => Ok(HeaderGgufValue::UInt32(self.read_u32("kv u32")?)),
            GgufValueType::Int32 => Ok(HeaderGgufValue::Int32(self.read_u32("kv i32")? as i32)),
            GgufValueType::Float32 => {
                Ok(HeaderGgufValue::Float32(f32::from_bits(self.read_u32("kv f32")?)))
            }
            GgufValueType::Bool => {
                let _raw = self.read_u8("kv bool")?;
                Ok(HeaderGgufValue::Bool)
            }
            GgufValueType::String => Ok(HeaderGgufValue::String(self.read_string("kv str")?)),
            GgufValueType::UInt64 => Ok(HeaderGgufValue::UInt64(self.read_u64("kv u64")?)),
            GgufValueType::Int64 => Ok(HeaderGgufValue::Int64(self.read_u64("kv i64")? as i64)),
            GgufValueType::Float64 => {
                Ok(HeaderGgufValue::Float64(f64::from_bits(self.read_u64("kv f64")?)))
            }
            GgufValueType::Array => {
                if depth >= GGUF_MAX_ARRAY_DEPTH {
                    return Err(DirectMountError::InvalidFormat("GGUF array nesting too deep".to_owned()));
                }
                let tag = self.read_u32("kv array elem_type")?;
                let elem_type = GgufValueType::from_u32(tag)
                    .ok_or_else(|| DirectMountError::InvalidFormat(format!("invalid array elem tag {tag}")))?;
                let count = self.read_u64("kv array len")?;
                if count > HEADER_GGUF_MAX_ARRAY_ELEMENTS {
                    return Err(DirectMountError::InvalidFormat(format!(
                        "GGUF array length {count} exceeds ceiling {HEADER_GGUF_MAX_ARRAY_ELEMENTS}"
                    )));
                }
                let cap = usize::try_from(count).unwrap_or(0);
                let mut vals = Vec::with_capacity(cap.min(4096));
                for _ in 0..cap {
                    vals.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(HeaderGgufValue::Array(vals))
            }
        }
    }
}

/// Strictly header-only `.gguf` inspection (`0` payload weight bytes read!):
/// supports Ollama per-layer `attention.head_count_kv` arrays, `ssm_dt` aliases, and `GSQ-RCO`
/// (`IQ2_S`/`IQ3_XXS`/`IQ3_S`) validated through [`TensorLayoutTag`].
pub fn inspect_gguf_file_header_only(
    path: &Path,
    context_len: usize,
    prefill_segment_rows: usize,
    kv_bytes_per_elem: usize,
) -> Result<DirectHeaderCheckReport, DirectMountError> {
    let f = File::open(path)
        .map_err(|e| DirectMountError::Io(format!("open '{}': {e}", path.display())))?;
    let file_size = f
        .metadata()
        .map_err(|e| DirectMountError::Io(format!("stat '{}': {e}", path.display())))?
        .len();
    let mut rdr = CountingReader::new(BufReader::with_capacity(64 * 1024, f));

    let mut preamble = [0u8; 24];
    rdr.read_exact_counted(&mut preamble, "gguf preamble")?;
    let (_ver, tensor_count, kv_count) = validate_gguf_header_preamble(&preamble)
        .map_err(|e| DirectMountError::InvalidFormat(e.to_string()))?;

    let mut metadata = BTreeMap::<String, HeaderGgufValue>::new();
    for _ in 0..kv_count {
        let key = rdr.read_string("gguf kv key")?;
        let vtag = rdr.read_u32("gguf kv type")?;
        let vtype = GgufValueType::from_u32(vtag)
            .ok_or_else(|| DirectMountError::InvalidFormat(format!("invalid GGUF kv type {vtag}")))?;
        let val = rdr.read_value(vtype, 0)?;
        metadata.insert(key, val);
    }

    if let Some(raw_tag_val) = metadata.get("daehan.tensor_layout_tag") {
        let raw_u8 = raw_tag_val
            .as_u64()
            .and_then(|v| u8::try_from(v).ok())
            .unwrap_or(0xFF);
        if TensorLayoutTag::from_u8(raw_u8).is_none() {
            return Err(DirectMountError::LayoutUnsupported(
                LayoutMismatchError::UnknownLayoutTag {
                    tensor: "daehan.tensor_layout_tag".to_owned(),
                    raw_tag: raw_u8,
                },
            ));
        }
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(HeaderGgufValue::as_u64)
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(DirectMountError::InvalidFormat(format!(
            "invalid GGUF alignment {alignment}"
        )));
    }

    let mut layout_tag_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut ssm_alias_tensors: Vec<String> = Vec::new();
    let mut layer_has_ssm: BTreeMap<u16, bool> = BTreeMap::new();
    let mut tensor_spans: Vec<(String, u64, u64)> = Vec::with_capacity(tensor_count as usize);

    for _ in 0..(tensor_count as usize) {
        let name = rdr.read_string("gguf tensor name")?;
        let n_dims = rdr.read_u32("gguf n_dims")?;
        if n_dims == 0 || n_dims > GGUF_MAX_TENSOR_DIMS {
            return Err(DirectMountError::InvalidFormat(format!(
                "GGUF tensor '{name}' invalid n_dims={n_dims}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(rdr.read_u64("gguf dim")?);
        }
        let gtag = rdr.read_u32("gguf ggml_type")?;
        let ggml_type = GgmlType::from_u32(gtag).ok_or_else(|| {
            DirectMountError::LayoutUnsupported(LayoutMismatchError::UnknownLayoutTag {
                tensor: name.clone(),
                raw_tag: (gtag & 0xFF) as u8,
            })
        })?;
        let rel_offset = rdr.read_u64("gguf rel_offset")?;
        let byte_len = ggml_type.checked_tensor_bytes(&dims).ok_or_else(|| {
            DirectMountError::InvalidFormat(format!(
                "GGUF tensor '{name}' dims {:?} invalid for {ggml_type:?}",
                dims
            ))
        })?;

        let tag = ggml_type_to_layout_tag(&name, ggml_type)?;
        let elem_count = dims
            .iter()
            .try_fold(1usize, |acc, &d| usize::try_from(d).ok().and_then(|u| acc.checked_mul(u)))
            .ok_or_else(|| DirectMountError::InvalidFormat(format!("tensor '{name}' elem overflow")))?;
        let tag_bytes = bytes_for_elements(tag, elem_count)?;
        if tag_bytes as u64 != byte_len {
            return Err(DirectMountError::LayoutUnsupported(
                LayoutMismatchError::BufferLengthMismatch {
                    expected: tag_bytes,
                    actual: byte_len as usize,
                },
            ));
        }
        *layout_tag_counts.entry(tag.as_str().to_owned()).or_insert(0) += 1;

        if name.contains("ssm_dt")
            || name.contains("ssm_a")
            || name.contains("ssm_conv1d")
            || name.contains("ssm_in")
            || name.contains("ssm_out")
        {
            ssm_alias_tensors.push(name.clone());
            if let Some(lidx) = parse_gguf_blk_layer_idx(&name) {
                layer_has_ssm.insert(lidx, true);
            }
        }
        tensor_spans.push((name, rel_offset, byte_len));
    }

    let header_bytes_read = rdr.bytes_read;
    let header_crc32c = rdr.crc;
    let mask = alignment - 1;
    let data_offset = header_bytes_read
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| DirectMountError::InvalidFormat("GGUF data_offset overflow".to_owned()))?;
    if data_offset > file_size {
        return Err(DirectMountError::InvalidFormat(format!(
            "GGUF data_offset {data_offset} > file_size {file_size}"
        )));
    }
    for (name, rel_offset, byte_len) in &tensor_spans {
        let abs_end = data_offset
            .checked_add(*rel_offset)
            .and_then(|v| v.checked_add(*byte_len))
            .ok_or_else(|| DirectMountError::InvalidFormat("GGUF tensor end overflow".to_owned()))?;
        if abs_end > file_size {
            return Err(DirectMountError::InvalidFormat(format!(
                "GGUF tensor '{name}' ends at {abs_end} > file_size {file_size}"
            )));
        }
    }

    let (spec, per_layer_kv_heads) =
        build_neural_graph_from_gguf_metadata(&metadata, &layer_has_ssm)?;
    let geom = PlannerGeometry::compute(&spec, context_len, prefill_segment_rows, kv_bytes_per_elem)
        .map_err(DirectMountError::InvalidFormat)?;

    Ok(DirectHeaderCheckReport {
        source_kind: DirectSourceKind::Gguf,
        path: path.to_string_lossy().into_owned(),
        family_id: spec.family_id.clone(),
        model_type: spec.model_type.clone(),
        chat_dialect: spec.chat_dialect,
        neural_graph: spec,
        planner_geometry: geom,
        context_len,
        prefill_segment_rows,
        kv_bytes_per_elem,
        shard_count: 1,
        tensor_count: tensor_spans.len(),
        header_bytes_read,
        payload_bytes_read: 0,
        header_crc32c,
        layout_tag_counts,
        per_layer_kv_heads,
        ssm_alias_tensors,
    })
}

fn parse_gguf_blk_layer_idx(name: &str) -> Option<u16> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, _) = rest.split_once('.')?;
    idx_str.parse::<u16>().ok()
}

fn build_neural_graph_from_gguf_metadata(
    meta: &BTreeMap<String, HeaderGgufValue>,
    layer_has_ssm: &BTreeMap<u16, bool>,
) -> Result<(NeuralGraphSpec, Vec<u16>), DirectMountError> {
    let raw_arch = meta
        .get("general.architecture")
        .and_then(HeaderGgufValue::as_str)
        .ok_or_else(|| {
            DirectMountError::InvalidFormat("GGUF missing 'general.architecture'".to_owned())
        })?;
    let low_arch = raw_arch.trim().to_ascii_lowercase();
    let arch_family = GgufArchFamily::parse_arch_str(&low_arch);

    let get_u64 = |suffix: &str| -> Option<u64> {
        meta.get(&format!("{raw_arch}.{suffix}"))
            .or_else(|| arch_family.and_then(|f| meta.get(&format!("{}.{suffix}", f.as_str()))))
            .and_then(HeaderGgufValue::as_u64)
    };
    let get_f64 = |suffix: &str| -> Option<f64> {
        meta.get(&format!("{raw_arch}.{suffix}"))
            .or_else(|| arch_family.and_then(|f| meta.get(&format!("{}.{suffix}", f.as_str()))))
            .and_then(HeaderGgufValue::as_f64)
    };

    let num_layers = get_u64("block_count")
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            DirectMountError::InvalidFormat(format!("GGUF missing '{raw_arch}.block_count'"))
        })?;
    let hidden_size = get_u64("embedding_length")
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            DirectMountError::InvalidFormat(format!("GGUF missing '{raw_arch}.embedding_length'"))
        })?;
    let vocab_size = get_u64("vocab_size")
        .or_else(|| {
            meta.get("tokenizer.ggml.tokens")
                .and_then(HeaderGgufValue::as_array)
                .map(|a| a.len() as u64)
        })
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(32_000);
    let max_pos = get_u64("context_length")
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(32_768);
    let n_heads = get_u64("attention.head_count")
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or_else(|| (hidden_size / 64).max(1) as u16);
    let head_dim = get_u64("attention.key_length")
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or_else(|| ((hidden_size / u32::from(n_heads)).max(1)) as u16);

    let kv_heads_key = format!("{raw_arch}.attention.head_count_kv");
    let per_layer_kv_heads: Vec<u16> = match meta.get(&kv_heads_key) {
        Some(HeaderGgufValue::Array(arr)) => {
            if arr.len() != usize::from(num_layers) {
                return Err(DirectMountError::InvalidFormat(format!(
                    "GGUF '{kv_heads_key}' array len {} != block_count {num_layers}",
                    arr.len()
                )));
            }
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let kv = v.as_u64().and_then(|u| u16::try_from(u).ok()).ok_or_else(|| {
                    DirectMountError::InvalidFormat(format!(
                        "GGUF '{kv_heads_key}' array contains non-u16 entry"
                    ))
                })?;
                out.push(kv);
            }
            out
        }
        Some(scalar) => {
            let kv = scalar.as_u64().and_then(|u| u16::try_from(u).ok()).unwrap_or(n_heads);
            vec![kv; usize::from(num_layers)]
        }
        None => vec![n_heads; usize::from(num_layers)],
    };

    let sliding_window = get_u64("attention.sliding_window").and_then(|v| u32::try_from(v).ok());
    let kv_lora_rank = get_u64("attention.kv_lora_rank").and_then(|v| u16::try_from(v).ok());
    let q_lora_rank = get_u64("attention.q_lora_rank")
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or(0);
    let ssm_d_inner = get_u64("ssm.inner_size")
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(hidden_size.saturating_mul(2));
    let ssm_d_state = get_u64("ssm.state_size")
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or(16);
    let ssm_conv_k = get_u64("ssm.conv_kernel")
        .and_then(|v| u8::try_from(v).ok())
        .unwrap_or(4);
    let ssm_n_heads = get_u64("ssm.group_count")
        .or_else(|| get_u64("ssm.time_step_rank"))
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0 && ssm_d_inner % u32::from(v) == 0)
        .unwrap_or(1);

    let experts = get_u64("expert_count").and_then(|v| u16::try_from(v).ok()).unwrap_or(0);
    let top_k = get_u64("expert_used_count").and_then(|v| u8::try_from(v).ok()).unwrap_or(2);
    let ff_len = get_u64("expert_feed_forward_length")
        .or_else(|| get_u64("feed_forward_length"))
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(hidden_size.saturating_mul(2));
    let channel_mixer = if experts > 0 {
        ChannelMixerKind::RoutedMoE {
            n_experts: experts,
            top_k: top_k.clamp(1, experts.min(u16::from(u8::MAX)) as u8),
            intermediate: ff_len,
            shared_experts: u8::from(get_u64("expert_shared_count").unwrap_or(0) > 0),
            shared_intermediate: ff_len,
            scoring: if low_arch.contains("deepseek") {
                RouterScoringKind::SigmoidGroupNorm
            } else {
                RouterScoringKind::SoftmaxTopK
            },
        }
    } else {
        ChannelMixerKind::DenseAsSharedExpert { intermediate: ff_len }
    };

    let norm_eps = get_f64("attention.layer_norm_rms_epsilon")
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let softcap = get_f64("attention.logit_softcapping")
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v as f32);
    let full_attn_interval = get_u64("full_attention_interval").unwrap_or(0) as u16;

    let mut layers = Vec::with_capacity(usize::from(num_layers));
    for l in 0..num_layers {
        let kv_h = per_layer_kv_heads[usize::from(l)];
        let is_ssm_layer = layer_has_ssm.get(&l).copied().unwrap_or(false)
            || (kv_h == 0 && !layer_has_ssm.is_empty());
        let sequence_mixer = if is_ssm_layer {
            SequenceMixerKind::Mamba2Ssm {
                d_inner: ssm_d_inner,
                d_state: ssm_d_state,
                n_heads: ssm_n_heads,
                conv_k: ssm_conv_k,
            }
        } else if let Some(kvl) = kv_lora_rank.filter(|&r| r > 0) {
            SequenceMixerKind::MlaAbsorbedLatent {
                n_heads,
                q_lora: q_lora_rank,
                kv_lora: kvl,
                qk_nope: head_dim.min(128),
                qk_rope: 64.min(head_dim),
                v_head: head_dim.min(128),
            }
        } else if full_attn_interval > 1 && (l + 1) % full_attn_interval != 0 {
            SequenceMixerKind::GatedDeltaNet {
                n_k_heads: kv_h.max(1),
                n_v_heads: n_heads.max(kv_h.max(1)),
                k_dim: head_dim,
                v_dim: head_dim,
                conv_k: ssm_conv_k,
            }
        } else if let Some(win) = sliding_window.filter(|&w| w > 0) {
            let eff_kv = if kv_h > 0 && n_heads % kv_h == 0 { kv_h } else { n_heads };
            SequenceMixerKind::SlidingGqa {
                n_heads,
                n_kv_heads: eff_kv,
                head_dim,
                window: win,
                sink_tokens: 0,
            }
        } else {
            let eff_kv = if kv_h > 0 && n_heads % kv_h == 0 { kv_h } else { n_heads };
            SequenceMixerKind::FullGqa {
                n_heads,
                n_kv_heads: eff_kv,
                head_dim,
            }
        };
        layers.push(LayerDescriptor {
            layer_idx: l,
            sequence_mixer,
            channel_mixer,
            softcap,
            norm_eps,
            has_ple_or_engram: false,
        });
    }

    let chat_dialect = if low_arch.contains("qwen4") || low_arch.contains("qwen3") {
        ChatDialect::QwenXmlTools
    } else if low_arch.contains("llama") {
        ChatDialect::Llama3
    } else if low_arch.contains("gemma") {
        ChatDialect::Gemma
    } else if low_arch.contains("mistral") {
        ChatDialect::MistralInst
    } else if low_arch.contains("deepseek") {
        ChatDialect::DeepSeekDsml
    } else {
        ChatDialect::ChatMlQwen
    };

    let family_id = arch_family
        .map(|f| f.as_str().to_owned())
        .unwrap_or_else(|| low_arch.clone());
    let spec = NeuralGraphSpec {
        family_id,
        model_type: raw_arch.to_owned(),
        hidden_size,
        vocab_size,
        max_position_embeddings: max_pos,
        residual_bus: ResidualBusKind::Single,
        layers,
        has_mtp: false,
        has_vision: false,
        chat_dialect,
    };
    spec.validate().map_err(DirectMountError::InvalidFormat)?;
    Ok((spec, per_layer_kv_heads))
}
