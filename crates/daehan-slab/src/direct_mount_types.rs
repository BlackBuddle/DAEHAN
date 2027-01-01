// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Shared zero-conversion header inspection report, error, and layout-tag mapping types (`X05`;
//! `0` unsafe, `0` external crates, leaf module).

use core::fmt;
use std::collections::BTreeMap;

use daehan_contract::{
    ChatDialect, GgmlType, LayoutMismatchError, NeuralGraphSpec, TensorLayoutTag,
};
use daehan_core::{json_escape_str, PlannerGeometry, SafetensorsDtype};

/// Discovered source container format for zero-conversion direct mount (`X05`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DirectSourceKind {
    Safetensors,
    Gguf,
    DhHot,
}

impl DirectSourceKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Safetensors => "safetensors",
            Self::Gguf => "gguf",
            Self::DhHot => "dhhot",
        }
    }
}

/// Fail-closed error type for direct header checks and zero-conversion mounts (`X05`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DirectMountError {
    Io(String),
    LayoutUnsupported(LayoutMismatchError),
    InvalidFormat(String),
    UnsupportedArchitecture(String),
}

impl fmt::Display for DirectMountError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "direct mount I/O error: {msg}"),
            Self::LayoutUnsupported(err) => write!(f, "{err}"),
            Self::InvalidFormat(msg) => write!(f, "invalid container header: {msg}"),
            Self::UnsupportedArchitecture(msg) => write!(f, "unsupported architecture: {msg}"),
        }
    }
}

impl std::error::Error for DirectMountError {}

impl From<LayoutMismatchError> for DirectMountError {
    fn from(value: LayoutMismatchError) -> Self {
        Self::LayoutUnsupported(value)
    }
}

/// Header-only compatibility and segment-bounded memory report (`0` payload bytes read).
#[derive(Debug, Clone, PartialEq)]
pub struct DirectHeaderCheckReport {
    pub source_kind: DirectSourceKind,
    pub path: String,
    pub family_id: String,
    pub model_type: String,
    pub chat_dialect: ChatDialect,
    pub neural_graph: NeuralGraphSpec,
    pub planner_geometry: PlannerGeometry,
    pub context_len: usize,
    pub prefill_segment_rows: usize,
    pub kv_bytes_per_elem: usize,
    pub shard_count: usize,
    pub tensor_count: usize,
    pub header_bytes_read: u64,
    pub payload_bytes_read: u64,
    pub header_crc32c: u32,
    pub layout_tag_counts: BTreeMap<String, usize>,
    pub per_layer_kv_heads: Vec<u16>,
    pub ssm_alias_tensors: Vec<String>,
}

impl DirectHeaderCheckReport {
    /// Deterministic JSON summary emitted by `daehanctl models check-header <path>`.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        let layout_entries: Vec<String> = self
            .layout_tag_counts
            .iter()
            .map(|(k, v)| format!("    {}: {}", json_escape_str(k), v))
            .collect();
        let kv_heads_str: Vec<String> = self.per_layer_kv_heads.iter().map(u16::to_string).collect();
        let ssm_aliases_str: Vec<String> =
            self.ssm_alias_tensors.iter().map(|s| json_escape_str(s)).collect();
        let total_runtime = self.planner_geometry.total_runtime_bytes().unwrap_or(u64::MAX);
        format!(
            concat!(
                "{{\n",
                "  \"status\": \"ok\",\n",
                "  \"supported\": true,\n",
                "  \"source_kind\": {},\n",
                "  \"path\": {},\n",
                "  \"family_id\": {},\n",
                "  \"model_type\": {},\n",
                "  \"chat_dialect\": {},\n",
                "  \"num_layers\": {},\n",
                "  \"hidden_size\": {},\n",
                "  \"vocab_size\": {},\n",
                "  \"max_experts_per_layer\": {},\n",
                "  \"residency_bitmap_words\": {},\n",
                "  \"shard_count\": {},\n",
                "  \"tensor_count\": {},\n",
                "  \"header_bytes_read\": {},\n",
                "  \"payload_bytes_read\": {},\n",
                "  \"header_crc32c\": \"0x{:08x}\",\n",
                "  \"per_layer_kv_heads\": [{}],\n",
                "  \"ssm_alias_tensors\": [{}],\n",
                "  \"layout_tags\": {{\n{}\n  }},\n",
                "  \"planner_geometry\": {{\n",
                "    \"context_len\": {},\n",
                "    \"prefill_segment_rows\": {},\n",
                "    \"kv_bytes_per_elem\": {},\n",
                "    \"context_state_bytes\": {},\n",
                "    \"fixed_state_bytes\": {},\n",
                "    \"workspace_bytes\": {},\n",
                "    \"halved_kv_bytes\": {},\n",
                "    \"total_runtime_bytes\": {},\n",
                "    \"configured_experts\": {},\n",
                "    \"is_dense\": {}\n",
                "  }}\n",
                "}}"
            ),
            json_escape_str(self.source_kind.as_str()),
            json_escape_str(&self.path),
            json_escape_str(&self.family_id),
            json_escape_str(&self.model_type),
            json_escape_str(self.chat_dialect.as_str()),
            self.neural_graph.layers.len(),
            self.neural_graph.hidden_size,
            self.neural_graph.vocab_size,
            self.neural_graph.max_experts_per_layer(),
            self.neural_graph.residency_bitmap_words(),
            self.shard_count,
            self.tensor_count,
            self.header_bytes_read,
            self.payload_bytes_read,
            self.header_crc32c,
            kv_heads_str.join(", "),
            ssm_aliases_str.join(", "),
            layout_entries.join(",\n"),
            self.context_len,
            self.prefill_segment_rows,
            self.kv_bytes_per_elem,
            self.planner_geometry.context_state_bytes,
            self.planner_geometry.fixed_state_bytes,
            self.planner_geometry.workspace_bytes,
            self.planner_geometry.halved_kv_bytes,
            total_runtime,
            self.planner_geometry.configured_experts,
            self.planner_geometry.is_dense,
        )
    }
}

/// Map a `.safetensors` dtype into an explicit [`TensorLayoutTag`], failing closed on unsupported types.
pub fn safetensors_dtype_to_layout_tag(
    tensor_name: &str,
    dtype: SafetensorsDtype,
) -> Result<TensorLayoutTag, LayoutMismatchError> {
    match dtype {
        SafetensorsDtype::BF16 => Ok(TensorLayoutTag::Bf16RowMajor),
        SafetensorsDtype::F16 => Ok(TensorLayoutTag::F16RowMajor),
        SafetensorsDtype::F32 => Ok(TensorLayoutTag::F32RowMajor),
        SafetensorsDtype::F8_E4M3 => Ok(TensorLayoutTag::Rht128Fp8E4m3),
        SafetensorsDtype::I8 => Ok(TensorLayoutTag::I8RowScale),
        _ => Err(LayoutMismatchError::UnknownLayoutTag {
            tensor: tensor_name.to_owned(),
            raw_tag: 0xFF,
        }),
    }
}

/// Map a `.gguf` [`GgmlType`] into an explicit [`TensorLayoutTag`], covering `F32`/`F16`/`BF16`/
/// `I8`, `Q8_0`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`, `Q5_K`/`Q6_K`, unified `IQ4_XS`/`Q4_K`, and
/// `GSQ-RCO` `IQ2_S`/`IQ3_XXS`/`IQ3_S`.
pub fn ggml_type_to_layout_tag(
    tensor_name: &str,
    ggml_type: GgmlType,
) -> Result<TensorLayoutTag, LayoutMismatchError> {
    match ggml_type {
        GgmlType::F32 => Ok(TensorLayoutTag::F32RowMajor),
        GgmlType::F16 => Ok(TensorLayoutTag::F16RowMajor),
        GgmlType::Bf16 => Ok(TensorLayoutTag::Bf16RowMajor),
        GgmlType::I8 => Ok(TensorLayoutTag::I8RowScale),
        GgmlType::Q8_0 => Ok(TensorLayoutTag::Q8_0),
        GgmlType::Q4_0 => Ok(TensorLayoutTag::Q4_0),
        GgmlType::Q4_1 => Ok(TensorLayoutTag::Q4_1),
        GgmlType::Q5_0 => Ok(TensorLayoutTag::Q5_0),
        GgmlType::Q5_1 => Ok(TensorLayoutTag::Q5_1),
        GgmlType::Q5K => Ok(TensorLayoutTag::Q5K),
        GgmlType::Q6K => Ok(TensorLayoutTag::Q6K),
        GgmlType::Iq4Xs => Ok(TensorLayoutTag::Iq4Xs),
        GgmlType::Q4K => Ok(TensorLayoutTag::Q4K),
        GgmlType::Iq2S => Ok(TensorLayoutTag::GsqRcoIq2S),
        GgmlType::Iq3Xxs => Ok(TensorLayoutTag::GsqRcoIq3Xxs),
        GgmlType::Iq3S => Ok(TensorLayoutTag::GsqRcoIq3S),
        other => Err(LayoutMismatchError::UnknownLayoutTag {
            tensor: format!("{tensor_name} ({other:?})"),
            raw_tag: (other.as_u32() & 0xFF) as u8,
        }),
    }
}
