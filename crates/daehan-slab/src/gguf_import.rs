// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Safe (`0` raw-pointer blocks, `0` external crates) `GGUF` v2/v3 parser, embedded
//! `tokenizer.ggml.*` synthesizer, `--mode mmap` zero-copy `ReadOnlyFileMmap` loader (`IQ4_XS` /
//! `Q4_K`), and `--mode native` bounded `<= 256 MiB` streaming transcoder into `DHHOT002` v3 `W4`
//! trunk + `DHSLAB02` `Q4FF` cold experts (`0` `VQ165`, `0` `Q6_K`, `0` custom 3.5-bit packing).

use core::fmt;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use daehan_contract::{
    compute_hot_gpu_upload_end, compute_hot_tensor_payload_crc32c, crc32c, crc32c_update,
    validate_gguf_header_preamble, validate_hot_weights_metadata, AttentionKind, FfnKind,
    GgmlType, GgufArchFamily, GgufContractError, GgufFileSummary, GgufTensorSummary,
    GgufValueType, HotTensorDescriptor, HotTensorDtypeV3, HotTensorRole, HotTensorRoleV3,
    HotWeightsHeader, ModelArchSpec, ModelRegistryEntry, ModelSourceFormat, ModelTopologySpec,
    ResidualKind, WeightQuantKind, DAEHAN_HOT_ABI_VERSION_V3, GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAX_STRING_BYTES, GGUF_MAX_TENSOR_DIMS, GGUF_VERSION_V2, GGUF_VERSION_V3,
    HOT_LAYER_GLOBAL, HOT_PAYLOAD_ALIGN, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
    IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS,
};
use daehan_core::{
    bf16_le_to_f32, f16_le_to_f32, f32_to_bf16_le, json_escape_str, quantize_row_symmetric_i8,
    TokenizerCodec,
};

use crate::aligned_arena::{ArenaError, ReadOnlyFileMmap};
use crate::simd_q4::{
    iq4_xs_dequantize_block_256, pack_cold_expert_q4_ffn, pack_cold_expert_q4_ffn_prequantized,
    q4_k_dequantize_block_256, q4_packed_row_bytes, q4_quantize_rows_into,
};
use crate::slab_store::{
    serialize_dhslab02_with_topology, ColdExpertBuildEntry, LayerSuperSlabBuildEntry,
    LoadedSuperSlabGeneration,
};
use crate::universal_import::{ModelArchSidecar, MODEL_ARCH_SIDECAR_FILENAME};
use crate::virtual_moe::{slice_and_pack_virtual_moe_layer_q4, VirtualMoeConfig};

/// RAII temporary artifact guard: writes into a hidden `.tmp` sibling and promotes via atomic
/// `std::fs::rename` only on explicit `commit()`; deletes the `.tmp` file on Drop if uncommitted.
struct AtomicTempFile {
    tmp_path: PathBuf,
    final_path: PathBuf,
    committed: bool,
}

impl AtomicTempFile {
    fn new(final_path: PathBuf) -> Self {
        let name = final_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact");
        let tmp_path = final_path.with_file_name(format!(".{name}.tmp.{}", std::process::id()));
        Self {
            tmp_path,
            final_path,
            committed: false,
        }
    }

    fn tmp_path(&self) -> &Path {
        &self.tmp_path
    }

    fn commit(mut self) -> Result<(), GgufImportError> {
        fs::rename(&self.tmp_path, &self.final_path).map_err(|e| {
            GgufImportError::Io(format!(
                "atomic rename '{}' -> '{}': {e}",
                self.tmp_path.display(),
                self.final_path.display()
            ))
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for AtomicTempFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Hard bounded streaming working-set RAM ceiling (`256 MiB`) for `--mode native` transcode.
pub const MAX_GGUF_STREAM_RAM_BYTES: usize = 256 * 1024 * 1024;
/// Maximum array element count accepted in a single GGUF metadata KV array (`1,048,576`).
pub const GGUF_MAX_ARRAY_ELEMENTS: u64 = 1_048_576;
/// Maximum nested array depth accepted while decoding GGUF metadata values.
const GGUF_MAX_ARRAY_DEPTH: u8 = 4;

/// Fail-closed errors returned by GGUF parsing, tokenizer synthesis, mmap loading, and transcode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufImportError {
    Contract(GgufContractError),
    Arena(ArenaError),
    Io(String),
    UnexpectedEof { context: &'static str },
    InvalidUtf8 { context: &'static str },
    InvalidValueType(u32),
    InvalidGgmlType(u32),
    InvalidTensorDims { name: String, n_dims: u32 },
    InvalidTensorByteSize { name: String, ggml_type: GgmlType },
    ArrayLengthExceedsCeiling { len: u64, max: u64 },
    ArrayNestingTooDeep,
    UnsupportedArchitecture(String),
    MissingMetadataKey(String),
    TensorBoundsViolation {
        name: String,
        abs_end: u64,
        file_size: u64,
    },
    DuplicateTensorName(String),
    IncompatibleMmapQuant {
        name: String,
        ggml_type: GgmlType,
    },
    UnsupportedTargetQuant(WeightQuantKind),
    TokenizerSynthesis(String),
    Transcode(String),
}

impl fmt::Display for GgufImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contract(e) => write!(f, "GGUF contract error: {e}"),
            Self::Arena(e) => write!(f, "GGUF mmap arena error: {e}"),
            Self::Io(msg) => write!(f, "GGUF I/O error: {msg}"),
            Self::UnexpectedEof { context } => {
                write!(f, "unexpected EOF while parsing GGUF ({context})")
            }
            Self::InvalidUtf8 { context } => {
                write!(f, "invalid UTF-8 string while parsing GGUF ({context})")
            }
            Self::InvalidValueType(v) => write!(f, "unknown GGUF metadata value type tag {v}"),
            Self::InvalidGgmlType(v) => write!(f, "unknown GGUF ggml_type tag {v}"),
            Self::InvalidTensorDims { name, n_dims } => {
                write!(f, "GGUF tensor '{name}' has invalid n_dims={n_dims}")
            }
            Self::InvalidTensorByteSize { name, ggml_type } => {
                write!(
                    f,
                    "GGUF tensor '{name}' dims incompatible with {ggml_type:?} block geometry"
                )
            }
            Self::ArrayLengthExceedsCeiling { len, max } => {
                write!(f, "GGUF metadata array length {len} exceeds ceiling {max}")
            }
            Self::ArrayNestingTooDeep => {
                write!(f, "GGUF metadata nested array depth exceeds {GGUF_MAX_ARRAY_DEPTH}")
            }
            Self::UnsupportedArchitecture(arch) => {
                write!(f, "unsupported GGUF general.architecture '{arch}'")
            }
            Self::MissingMetadataKey(k) => {
                write!(f, "GGUF missing required metadata key '{k}'")
            }
            Self::TensorBoundsViolation {
                name,
                abs_end,
                file_size,
            } => write!(
                f,
                "GGUF tensor '{name}' ends at {abs_end} > file_size {file_size}"
            ),
            Self::DuplicateTensorName(name) => {
                write!(f, "GGUF contains duplicate tensor name '{name}'")
            }
            Self::IncompatibleMmapQuant { name, ggml_type } => write!(
                f,
                "GGUF tensor '{name}' uses {ggml_type:?}, which is incompatible with zero-copy --mode mmap (allowed: IQ4_XS, Q4_K, F16, F32; use --mode native to transcode)"
            ),
            Self::UnsupportedTargetQuant(q) => write!(
                f,
                "GGUF --mode native requires unified 4-bit target quant (Iq4Xs or Q4K), got {q:?}"
            ),
            Self::TokenizerSynthesis(msg) => write!(f, "GGUF tokenizer synthesis error: {msg}"),
            Self::Transcode(msg) => write!(f, "GGUF transcode error: {msg}"),
        }
    }
}

impl std::error::Error for GgufImportError {}

impl From<GgufContractError> for GgufImportError {
    fn from(value: GgufContractError) -> Self {
        Self::Contract(value)
    }
}

impl From<ArenaError> for GgufImportError {
    fn from(value: ArenaError) -> Self {
        Self::Arena(value)
    }
}

/// Decoded `GGUF` metadata KV value covering all 13 `GgufValueType` variants.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetadataValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::UInt8(v) => Some(u64::from(v)),
            Self::UInt16(v) => Some(u64::from(v)),
            Self::UInt32(v) => Some(u64::from(v)),
            Self::UInt64(v) => Some(v),
            Self::Int8(v) if v >= 0 => Some(v as u64),
            Self::Int16(v) if v >= 0 => Some(v as u64),
            Self::Int32(v) if v >= 0 => Some(v as u64),
            Self::Int64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::UInt8(v) => Some(i64::from(v)),
            Self::Int8(v) => Some(i64::from(v)),
            Self::UInt16(v) => Some(i64::from(v)),
            Self::Int16(v) => Some(i64::from(v)),
            Self::UInt32(v) => Some(i64::from(v)),
            Self::Int32(v) => Some(i64::from(v)),
            Self::Int64(v) => Some(v),
            Self::UInt64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float32(v) => Some(f64::from(v)),
            Self::Float64(v) => Some(v),
            Self::UInt32(v) => Some(f64::from(v)),
            Self::Int32(v) => Some(f64::from(v)),
            Self::UInt64(v) => Some(v as f64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[GgufMetadataValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

/// Complete parsed GGUF v2/v3 header, metadata KV dictionary, and validated tensor directory.
#[derive(Debug, Clone)]
pub struct GgufParsedHeader {
    pub summary: GgufFileSummary,
    pub raw_arch_key: String,
    pub metadata: BTreeMap<String, GgufMetadataValue>,
    pub tensors: Vec<GgufTensorSummary>,
    pub tensor_index: BTreeMap<String, usize>,
    pub header_crc32c: u32,
}

impl GgufParsedHeader {
    #[must_use]
    pub fn get_tensor(&self, name: &str) -> Option<&GgufTensorSummary> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    #[must_use]
    pub fn get_meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_u64)
    }

    #[must_use]
    pub fn get_meta_f64(&self, key: &str) -> Option<f64> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_f64)
    }

    #[must_use]
    pub fn get_meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufMetadataValue::as_str)
    }

    #[must_use]
    pub fn get_arch_u64(&self, suffix: &str) -> Option<u64> {
        let primary = format!("{}.{suffix}", self.raw_arch_key);
        self.get_meta_u64(&primary).or_else(|| {
            let canonical = format!("{}.{suffix}", self.summary.arch_family.as_str());
            self.get_meta_u64(&canonical)
        })
    }

    #[must_use]
    pub fn get_arch_f64(&self, suffix: &str) -> Option<f64> {
        let primary = format!("{}.{suffix}", self.raw_arch_key);
        self.get_meta_f64(&primary).or_else(|| {
            let canonical = format!("{}.{suffix}", self.summary.arch_family.as_str());
            self.get_meta_f64(&canonical)
        })
    }
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize, context: &'static str) -> Result<&'a [u8], GgufImportError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufImportError::UnexpectedEof { context })?;
        if end > self.bytes.len() {
            return Err(GgufImportError::UnexpectedEof { context });
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self, ctx: &'static str) -> Result<u8, GgufImportError> {
        Ok(self.take(1, ctx)?[0])
    }

    fn read_u16(&mut self, ctx: &'static str) -> Result<u16, GgufImportError> {
        let s = self.take(2, ctx)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self, ctx: &'static str) -> Result<u32, GgufImportError> {
        let s = self.take(4, ctx)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64(&mut self, ctx: &'static str) -> Result<u64, GgufImportError> {
        let s = self.take(8, ctx)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_string(&mut self, ctx: &'static str) -> Result<String, GgufImportError> {
        let len = self.read_u64(ctx)?;
        if len > GGUF_MAX_STRING_BYTES {
            return Err(GgufImportError::Contract(
                GgufContractError::StringLengthExceedsCeiling {
                    len,
                    max: GGUF_MAX_STRING_BYTES,
                },
            ));
        }
        let len_usize = usize::try_from(len).map_err(|_| {
            GgufImportError::Contract(GgufContractError::StringLengthExceedsCeiling {
                len,
                max: GGUF_MAX_STRING_BYTES,
            })
        })?;
        let raw = self.take(len_usize, ctx)?;
        let s = core::str::from_utf8(raw).map_err(|_| GgufImportError::InvalidUtf8 {
            context: ctx,
        })?;
        Ok(s.to_owned())
    }

    fn read_value(&mut self, vtype: GgufValueType, depth: u8) -> Result<GgufMetadataValue, GgufImportError> {
        match vtype {
            GgufValueType::UInt8 => Ok(GgufMetadataValue::UInt8(self.read_u8("kv u8")?)),
            GgufValueType::Int8 => Ok(GgufMetadataValue::Int8(self.read_u8("kv i8")? as i8)),
            GgufValueType::UInt16 => Ok(GgufMetadataValue::UInt16(self.read_u16("kv u16")?)),
            GgufValueType::Int16 => Ok(GgufMetadataValue::Int16(self.read_u16("kv i16")? as i16)),
            GgufValueType::UInt32 => Ok(GgufMetadataValue::UInt32(self.read_u32("kv u32")?)),
            GgufValueType::Int32 => Ok(GgufMetadataValue::Int32(self.read_u32("kv i32")? as i32)),
            GgufValueType::Float32 => {
                Ok(GgufMetadataValue::Float32(f32::from_bits(self.read_u32("kv f32")?)))
            }
            GgufValueType::Bool => Ok(GgufMetadataValue::Bool(self.read_u8("kv bool")? != 0)),
            GgufValueType::String => Ok(GgufMetadataValue::String(self.read_string("kv string")?)),
            GgufValueType::UInt64 => Ok(GgufMetadataValue::UInt64(self.read_u64("kv u64")?)),
            GgufValueType::Int64 => Ok(GgufMetadataValue::Int64(self.read_u64("kv i64")? as i64)),
            GgufValueType::Float64 => {
                Ok(GgufMetadataValue::Float64(f64::from_bits(self.read_u64("kv f64")?)))
            }
            GgufValueType::Array => {
                if depth >= GGUF_MAX_ARRAY_DEPTH {
                    return Err(GgufImportError::ArrayNestingTooDeep);
                }
                let elem_tag = self.read_u32("kv array elem_type")?;
                let elem_type = GgufValueType::from_u32(elem_tag)
                    .ok_or(GgufImportError::InvalidValueType(elem_tag))?;
                let count = self.read_u64("kv array len")?;
                if count > GGUF_MAX_ARRAY_ELEMENTS {
                    return Err(GgufImportError::ArrayLengthExceedsCeiling {
                        len: count,
                        max: GGUF_MAX_ARRAY_ELEMENTS,
                    });
                }
                let cap = usize::try_from(count).map_err(|_| {
                    GgufImportError::ArrayLengthExceedsCeiling {
                        len: count,
                        max: GGUF_MAX_ARRAY_ELEMENTS,
                    }
                })?;
                let mut vals = Vec::with_capacity(cap);
                for _ in 0..cap {
                    vals.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(GgufMetadataValue::Array(vals))
            }
        }
    }
}

#[inline]
fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

fn resolve_gguf_arch_family(raw_arch: &str) -> Result<GgufArchFamily, GgufImportError> {
    if let Some(f) = GgufArchFamily::parse_arch_str(raw_arch) {
        return Ok(f);
    }
    match raw_arch.trim().to_ascii_lowercase().as_str() {
        "mixtral" => Ok(GgufArchFamily::Mistral),
        "qwen3_5_moe" | "qwen3_6_moe" | "qwen35moe" | "qwen36moe" => Ok(GgufArchFamily::Qwen3Moe),
        "gemma" | "gemma4" => Ok(GgufArchFamily::Gemma3),
        "command-r" | "commandr" | "cohere" | "cohere2" => Ok(GgufArchFamily::Llama),
        other => Err(GgufImportError::UnsupportedArchitecture(other.to_owned())),
    }
}

/// Parse and fail-closed validate a `GGUF` v2/v3 file header + metadata KV + tensor directory
/// from an in-memory byte slice representing the entire file (`file_size_bytes == bytes.len()`).
pub fn parse_gguf_header(bytes: &[u8]) -> Result<GgufParsedHeader, GgufImportError> {
    parse_gguf_header_with_file_size(bytes, bytes.len() as u64)
}

/// Parse and validate a `GGUF` v2/v3 header from a prefix/mmap slice with explicit `file_size_bytes`.
pub fn parse_gguf_header_with_file_size(
    bytes: &[u8],
    file_size_bytes: u64,
) -> Result<GgufParsedHeader, GgufImportError> {
    let (gguf_version, tensor_count, metadata_kv_count) = validate_gguf_header_preamble(bytes)?;
    let mut cur = ByteCursor::new(bytes);
    let _ = cur.take(24, "preamble")?;

    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_kv_count {
        let key = cur.read_string("metadata key")?;
        let vtag = cur.read_u32("metadata value_type")?;
        let vtype =
            GgufValueType::from_u32(vtag).ok_or(GgufImportError::InvalidValueType(vtag))?;
        let val = cur.read_value(vtype, 0)?;
        metadata.insert(key, val);
    }

    let alignment = match metadata.get("general.alignment").and_then(GgufMetadataValue::as_u64) {
        Some(a) => a,
        None => GGUF_DEFAULT_ALIGNMENT,
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufImportError::Contract(GgufContractError::InvalidAlignment(
            alignment,
        )));
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut tensor_index = BTreeMap::new();
    for idx in 0..(tensor_count as usize) {
        let name = cur.read_string("tensor name")?;
        let n_dims = cur.read_u32("tensor n_dims")?;
        if n_dims == 0 || n_dims > GGUF_MAX_TENSOR_DIMS {
            return Err(GgufImportError::InvalidTensorDims { name, n_dims });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(cur.read_u64("tensor dim")?);
        }
        let gtag = cur.read_u32("tensor ggml_type")?;
        let ggml_type =
            GgmlType::from_u32(gtag).ok_or(GgufImportError::InvalidGgmlType(gtag))?;
        let rel_offset = cur.read_u64("tensor rel_offset")?;
        let byte_len = ggml_type
            .checked_tensor_bytes(&dims)
            .ok_or(GgufImportError::InvalidTensorByteSize {
                name: name.clone(),
                ggml_type,
            })?;

        if tensor_index.insert(name.clone(), idx).is_some() {
            return Err(GgufImportError::DuplicateTensorName(name));
        }
        tensors.push(GgufTensorSummary {
            name,
            dimensions: dims,
            ggml_type,
            rel_offset,
            byte_len,
        });
    }

    let header_end_bytes = cur.pos;
    let header_crc32c = crc32c(&bytes[..header_end_bytes]);
    let data_offset = align_up_u64(header_end_bytes as u64, alignment).ok_or(
        GgufImportError::Contract(GgufContractError::DataOffsetOutOfBounds {
            data_offset: u64::MAX,
            file_size: file_size_bytes,
        }),
    )?;
    if data_offset > file_size_bytes {
        return Err(GgufImportError::Contract(
            GgufContractError::DataOffsetOutOfBounds {
                data_offset,
                file_size: file_size_bytes,
            },
        ));
    }

    // Bounds-check every tensor span against file_size_bytes and check direct mmap compatibility.
    let mut direct_mmap_compatible = true;
    let mut quant_counts: BTreeMap<u32, usize> = BTreeMap::new();
    for t in &tensors {
        let abs_end = data_offset
            .checked_add(t.rel_offset)
            .and_then(|s| s.checked_add(t.byte_len))
            .ok_or_else(|| GgufImportError::TensorBoundsViolation {
                name: t.name.clone(),
                abs_end: u64::MAX,
                file_size: file_size_bytes,
            })?;
        if abs_end > file_size_bytes {
            return Err(GgufImportError::TensorBoundsViolation {
                name: t.name.clone(),
                abs_end,
                file_size: file_size_bytes,
            });
        }
        if !t.ggml_type.is_direct_mmap_q4_compatible() {
            direct_mmap_compatible = false;
        }
        if t.dimensions.len() >= 2 {
            *quant_counts.entry(t.ggml_type.as_u32()).or_insert(0) += 1;
        }
    }

    let dominant_weight_type = quant_counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .and_then(|(tag, _)| GgmlType::from_u32(tag))
        .unwrap_or(GgmlType::F32);

    let raw_arch_key = metadata
        .get("general.architecture")
        .and_then(GgufMetadataValue::as_str)
        .ok_or_else(|| GgufImportError::MissingMetadataKey("general.architecture".to_owned()))?
        .to_owned();
    let arch_family = resolve_gguf_arch_family(&raw_arch_key)?;
    let general_name = metadata
        .get("general.name")
        .and_then(GgufMetadataValue::as_str)
        .map(str::to_owned);

    let embedded_tokenizer_vocab_size = metadata
        .get("tokenizer.ggml.tokens")
        .and_then(GgufMetadataValue::as_array)
        .map(|a| a.len() as u32)
        .unwrap_or(0);

    let arch_spec = build_arch_spec_from_gguf_meta(
        arch_family,
        &raw_arch_key,
        general_name.as_deref(),
        embedded_tokenizer_vocab_size,
        &metadata,
        &tensors,
    )?;

    let summary = GgufFileSummary {
        gguf_version,
        tensor_count,
        metadata_kv_count,
        alignment,
        data_offset,
        file_size_bytes,
        arch_family,
        general_name,
        dominant_weight_type,
        direct_mmap_compatible,
        embedded_tokenizer_vocab_size,
        arch_spec,
    };
    summary.validate()?;

    Ok(GgufParsedHeader {
        summary,
        raw_arch_key,
        metadata,
        tensors,
        tensor_index,
        header_crc32c,
    })
}

fn build_arch_spec_from_gguf_meta(
    family: GgufArchFamily,
    raw_arch: &str,
    general_name: Option<&str>,
    tok_vocab_size: u32,
    meta: &BTreeMap<String, GgufMetadataValue>,
    tensors: &[GgufTensorSummary],
) -> Result<ModelArchSpec, GgufImportError> {
    let get_u64 = |suffix: &str| -> Option<u64> {
        meta.get(&format!("{raw_arch}.{suffix}"))
            .or_else(|| meta.get(&format!("{}.{suffix}", family.as_str())))
            .and_then(GgufMetadataValue::as_u64)
    };

    let num_layers = get_u64("block_count")
        .and_then(|v| u16::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| GgufImportError::MissingMetadataKey(format!("{raw_arch}.block_count")))?;
    let hidden_dim = get_u64("embedding_length")
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            GgufImportError::MissingMetadataKey(format!("{raw_arch}.embedding_length"))
        })?;

    let experts_per_layer = get_u64("expert_count")
        .and_then(|v| u16::try_from(v).ok())
        .unwrap_or(0);
    let is_moe = experts_per_layer > 0 || family.is_moe();
    let active_top_k = if experts_per_layer > 0 {
        get_u64("expert_used_count")
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(2)
            .clamp(1, experts_per_layer)
    } else {
        0
    };

    let intermediate_dim = if experts_per_layer > 0 {
        get_u64("expert_feed_forward_length")
            .or_else(|| get_u64("feed_forward_length"))
    } else {
        get_u64("feed_forward_length")
    }
    .and_then(|v| u32::try_from(v).ok())
    .filter(|&v| v > 0)
    .ok_or_else(|| {
        GgufImportError::MissingMetadataKey(format!("{raw_arch}.feed_forward_length"))
    })?;

    let vocab_size = get_u64("vocab_size")
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .or_else(|| (tok_vocab_size > 0).then_some(tok_vocab_size))
        .or_else(|| {
            tensors
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .and_then(|t| t.dimensions.get(1).copied())
                .and_then(|v| u32::try_from(v).ok())
        })
        .unwrap_or(32_000);

    let full_attn_interval = get_u64("full_attention_interval").unwrap_or(0) as u16;
    let layer_attention: Vec<AttentionKind> = (0..num_layers)
        .map(|l| match family {
            GgufArchFamily::DeepSeek2 => AttentionKind::Mla,
            GgufArchFamily::Qwen4Moe => {
                if full_attn_interval > 1 && (l % full_attn_interval) != (full_attn_interval - 1) {
                    AttentionKind::GatedDeltaNet
                } else {
                    AttentionKind::Qsa
                }
            }
            GgufArchFamily::Qwen3Moe => {
                if full_attn_interval > 1 && (l % full_attn_interval) != (full_attn_interval - 1) {
                    AttentionKind::GatedDeltaNet
                } else {
                    AttentionKind::Gqa
                }
            }
            _ => family.default_attention_kind(),
        })
        .collect();

    let residual_kind = if family == GgufArchFamily::Qwen4Moe {
        ResidualKind::HyperConnection4
    } else {
        ResidualKind::Standard
    };
    let (hc_count, hc_lowrank) = if residual_kind == ResidualKind::HyperConnection4 {
        (4u16, 256u16)
    } else {
        (1u16, 0u16)
    };
    let ffn_kind = if is_moe && experts_per_layer > 0 {
        FfnKind::SparseMoe
    } else if matches!(family, GgufArchFamily::Gemma2 | GgufArchFamily::Gemma3) {
        FfnKind::DenseGeGlu
    } else {
        FfnKind::DenseSwiGlu
    };
    let gemma_rms_norm_offset = matches!(
        family,
        GgufArchFamily::Gemma2 | GgufArchFamily::Gemma3 | GgufArchFamily::Qwen4Moe
    );
    let deltanet_output_gate_sigmoid = family == GgufArchFamily::Qwen4Moe;

    let arch_name = general_name
        .map(str::to_owned)
        .unwrap_or_else(|| format!("{}-{num_layers}L", family.as_str()));

    let spec = ModelArchSpec {
        arch_name,
        num_layers,
        hidden_dim,
        intermediate_dim,
        vocab_size,
        layer_attention,
        residual_kind,
        hc_count,
        hc_lowrank,
        ffn_kind,
        experts_per_layer,
        active_top_k,
        has_ple: false,
        ple_layer_indices: Vec::new(),
        qsa_indexer_budget: if family == GgufArchFamily::Qwen4Moe { 2048 } else { 0 },
        qsa_compress_ratio: if family == GgufArchFamily::Qwen4Moe { 4 } else { 0 },
        mtp_num_layers: 0,
        chat_template: family.default_chat_template(),
        gemma_rms_norm_offset,
        deltanet_output_gate_sigmoid,
    };
    spec.validate()
        .map_err(|e| GgufImportError::Contract(GgufContractError::InvalidArchSpec(e.to_string())))?;
    Ok(spec)
}

/// Parse a `.gguf` file on disk via zero-copy `ReadOnlyFileMmap`.
pub fn parse_gguf_file(path: &Path) -> Result<GgufParsedHeader, GgufImportError> {
    let mmap = ReadOnlyFileMmap::open(path).map_err(GgufImportError::Io)?;
    parse_gguf_header(mmap.as_slice())
}

// ============================================================================
// Embedded `tokenizer.ggml.*` -> HuggingFace `tokenizer.json` / `TokenizerCodec`
// ============================================================================

/// Synthesize a canonical HuggingFace `tokenizer.json` string directly from GGUF embedded
/// `tokenizer.ggml.tokens` / `tokenizer.ggml.merges` / `tokenizer.ggml.token_type` metadata.
pub fn synthesize_tokenizer_json_from_gguf(
    parsed: &GgufParsedHeader,
) -> Result<String, GgufImportError> {
    let tokens_arr = parsed
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(GgufMetadataValue::as_array)
        .ok_or_else(|| {
            GgufImportError::TokenizerSynthesis(
                "GGUF missing required 'tokenizer.ggml.tokens' array".to_owned(),
            )
        })?;
    if tokens_arr.is_empty() {
        return Err(GgufImportError::TokenizerSynthesis(
            "GGUF 'tokenizer.ggml.tokens' array is empty".to_owned(),
        ));
    }

    let token_types = parsed
        .metadata
        .get("tokenizer.ggml.token_type")
        .and_then(GgufMetadataValue::as_array);
    let merges_arr = parsed
        .metadata
        .get("tokenizer.ggml.merges")
        .and_then(GgufMetadataValue::as_array);
    let bos_id = parsed.get_meta_u64("tokenizer.ggml.bos_token_id");
    let eos_id = parsed.get_meta_u64("tokenizer.ggml.eos_token_id");
    let tok_model = parsed
        .get_meta_str("tokenizer.ggml.model")
        .unwrap_or("gpt2");
    let is_spm = tok_model.eq_ignore_ascii_case("llama");

    let mut out = String::with_capacity(tokens_arr.len().saturating_mul(24) + 256);
    out.push_str("{\n  \"version\": \"1.0\",\n  \"added_tokens\": [");

    let mut first_added = true;
    let mut vocab_entries: Vec<(String, usize)> = Vec::with_capacity(tokens_arr.len());

    for (idx, val) in tokens_arr.iter().enumerate() {
        let raw_tok = val.as_str().ok_or_else(|| {
            GgufImportError::TokenizerSynthesis(format!(
                "tokenizer.ggml.tokens[{idx}] is not a UTF-8 string"
            ))
        })?;
        // For SentencePiece (`llama`) vocabs, map leading U+2581 (`▁`) to GPT-2 space marker `Ġ`
        // so byte-level BPE `TokenizerCodec` decodes spaces identically.
        let norm_tok = if is_spm {
            raw_tok.replace('\u{2581}', "\u{0120}")
        } else {
            raw_tok.to_owned()
        };

        let ttype = token_types
            .and_then(|arr| arr.get(idx))
            .and_then(GgufMetadataValue::as_i64)
            .unwrap_or(1);
        let is_special = ttype == 3
            || bos_id == Some(idx as u64)
            || eos_id == Some(idx as u64);
        let is_added = is_special || ttype == 4;

        if is_added {
            if !first_added {
                out.push(',');
            }
            first_added = false;
            out.push_str("\n    {\"id\": ");
            out.push_str(&idx.to_string());
            out.push_str(", \"content\": ");
            out.push_str(&json_escape_str(raw_tok));
            out.push_str(", \"special\": ");
            out.push_str(if is_special { "true" } else { "false" });
            out.push('}');
        }

        vocab_entries.push((norm_tok, idx));
    }

    out.push_str("\n  ],\n  \"model\": {\n    \"type\": \"BPE\",\n    \"vocab\": {");
    for (i, (tok, id)) in vocab_entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n      ");
        out.push_str(&json_escape_str(tok));
        out.push_str(": ");
        out.push_str(&id.to_string());
    }

    out.push_str("\n    },\n    \"merges\": [");
    if let Some(merges) = merges_arr {
        let mut first_m = true;
        for (idx, mval) in merges.iter().enumerate() {
            let mstr = mval.as_str().ok_or_else(|| {
                GgufImportError::TokenizerSynthesis(format!(
                    "tokenizer.ggml.merges[{idx}] is not a UTF-8 string"
                ))
            })?;
            let norm_m = if is_spm {
                mstr.replace('\u{2581}', "\u{0120}")
            } else {
                mstr.to_owned()
            };
            if !first_m {
                out.push(',');
            }
            first_m = false;
            out.push_str("\n      ");
            out.push_str(&json_escape_str(&norm_m));
        }
    }
    out.push_str("\n    ]\n  }\n}\n");
    Ok(out)
}

/// Synthesize and immediately construct a validated [`TokenizerCodec`] from embedded GGUF metadata.
pub fn synthesize_tokenizer_codec_from_gguf(
    parsed: &GgufParsedHeader,
) -> Result<TokenizerCodec, GgufImportError> {
    let json = synthesize_tokenizer_json_from_gguf(parsed)?;
    TokenizerCodec::from_tokenizer_json(&json)
        .map_err(|e| GgufImportError::TokenizerSynthesis(e.to_string()))
}

// ============================================================================
// `--mode mmap` Zero-Copy `ReadOnlyFileMmap` GGUF Model
// ============================================================================

/// Zero-copy read-only `mmap` handle over a validated `.gguf` v2/v3 file (`0` weight bytes copied).
pub struct GgufMmapModel {
    path: PathBuf,
    mmap: ReadOnlyFileMmap,
    parsed: GgufParsedHeader,
}

impl fmt::Debug for GgufMmapModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufMmapModel")
            .field("path", &self.path)
            .field("summary", &self.parsed.summary)
            .finish()
    }
}

impl GgufMmapModel {
    /// Open `path` via zero-copy `ReadOnlyFileMmap` and enforce strict unified 4-bit `--mode mmap`
    /// compatibility (`IQ4_XS` / `Q4_K` + structural `F16`/`F32`; rejects `Q6_K`, `Q4_0`, `Q8_0`, etc.).
    pub fn open_checked(path: &Path) -> Result<Self, GgufImportError> {
        let model = Self::open_any(path)?;
        for t in &model.parsed.tensors {
            if !t.ggml_type.is_direct_mmap_q4_compatible() {
                return Err(GgufImportError::IncompatibleMmapQuant {
                    name: t.name.clone(),
                    ggml_type: t.ggml_type,
                });
            }
        }
        Ok(model)
    }

    /// Open any valid `.gguf` v2/v3 file via `ReadOnlyFileMmap` (used by inspection and `--mode native`).
    pub fn open_any(path: &Path) -> Result<Self, GgufImportError> {
        let mmap = ReadOnlyFileMmap::open(path).map_err(GgufImportError::Io)?;
        let parsed = parse_gguf_header(mmap.as_slice())?;
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            parsed,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn parsed(&self) -> &GgufParsedHeader {
        &self.parsed
    }

    #[must_use]
    pub fn summary(&self) -> &GgufFileSummary {
        &self.parsed.summary
    }

    /// Zero-copy tensor byte slice directly inside the read-only OS file mapping.
    #[must_use]
    pub fn tensor_bytes(&self, name: &str) -> Option<(&GgufTensorSummary, &[u8])> {
        let t = self.parsed.get_tensor(name)?;
        let abs_start = usize::try_from(self.parsed.summary.data_offset.checked_add(t.rel_offset)?).ok()?;
        let len = usize::try_from(t.byte_len).ok()?;
        let abs_end = abs_start.checked_add(len)?;
        let slice = self.mmap.as_slice().get(abs_start..abs_end)?;
        Some((t, slice))
    }

    /// Release cold OS page-table / page-cache mappings (`madvise` + `posix_fadvise` on Linux).
    pub fn reclaim_cold_pages(&self) -> Result<(), GgufImportError> {
        self.mmap.reclaim_cold_pages()?;
        Ok(())
    }

    /// Build a validated [`ModelRegistryEntry`] for `$XDG_DATA_HOME/daehan/models/registry.json`.
    pub fn to_model_registry_entry(&self, model_id: &str) -> Result<ModelRegistryEntry, GgufImportError> {
        let file_mib = self.parsed.summary.file_size_bytes.div_ceil(1024 * 1024).max(1);
        let entry = ModelRegistryEntry {
            model_id: model_id.to_owned(),
            family: self.parsed.summary.arch_family.as_str().to_owned(),
            source_format: ModelSourceFormat::GgufMmapQ4,
            path: self.path.to_string_lossy().into_owned(),
            arch_spec: self.parsed.summary.arch_spec.clone(),
            min_vram_mib: (file_mib / 2).max(1),
            min_ram_mib: file_mib,
            header_crc32c: self.parsed.header_crc32c,
        };
        entry.validate()?;
        Ok(entry)
    }
}

// ============================================================================
// `--mode native` Bounded Streaming Transcoder (`<= 256 MiB` RAM)
// ============================================================================

/// Ingestion mode for [`import_gguf_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufImportMode {
    /// Zero-copy `ReadOnlyFileMmap` registration (`IQ4_XS` / `Q4_K` + `F16`/`F32` only; `0 B` weight copy).
    Mmap,
    /// Bounded `<= 256 MiB` streaming transcode into native `DHHOT002` v3 `W4` trunk + `DHSLAB02` `Q4FF` experts.
    Native,
}

/// Options controlling [`import_gguf_model`].
#[derive(Debug, Clone)]
pub struct GgufImportOptions {
    pub mode: GgufImportMode,
    /// Unified 4-bit target quantization for `--mode native` (`Iq4Xs` or `Q4K`; default `Iq4Xs`).
    pub target_quant: WeightQuantKind,
    /// Peak streaming working-set ceiling in bytes (clamped to `<= MAX_GGUF_STREAM_RAM_BYTES = 256 MiB`).
    pub max_stream_ram_bytes: usize,
    /// Optional explicit registry `model_id` (defaults to file stem or `general.name`).
    pub model_id: Option<String>,
    /// Optional Virtual-MoE expert count `K` for Dense `--mode native` slicing (`0` = standard Dense).
    pub virtual_moe_experts: u16,
    /// Optional Virtual-MoE active `top_k` (`0` defaults to `K`, lossless).
    pub virtual_moe_topk: u16,
}

impl Default for GgufImportOptions {
    fn default() -> Self {
        Self {
            mode: GgufImportMode::Mmap,
            target_quant: WeightQuantKind::Iq4Xs,
            max_stream_ram_bytes: 32 * 1024 * 1024,
            model_id: None,
            virtual_moe_experts: 0,
            virtual_moe_topk: 0,
        }
    }
}

/// Summary report emitted by [`import_gguf_model`].
#[derive(Debug, Clone)]
pub struct GgufImportReport {
    pub mode: GgufImportMode,
    pub source_format: ModelSourceFormat,
    pub target_quant: WeightQuantKind,
    pub summary: GgufFileSummary,
    pub registry_entry: ModelRegistryEntry,
    pub hot_file_bytes: Option<u64>,
    pub hot_gpu_upload_bytes: Option<u64>,
    pub slab_file_bytes: Option<u64>,
    pub copied_weight_bytes: u64,
    pub synthesized_tokenizer_json: bool,
    pub peak_stream_buffer_bytes: usize,
}

/// Dequantize a single row of `cols` elements from supported GGUF wire types into `dst_f32[..cols]`.
fn dequantize_gguf_row_to_f32(
    ggml_type: GgmlType,
    row_bytes: &[u8],
    cols: usize,
    dst_f32: &mut [f32],
) -> Result<(), GgufImportError> {
    if dst_f32.len() < cols {
        return Err(GgufImportError::Transcode(
            "dequantize_gguf_row_to_f32 destination buffer too small".to_owned(),
        ));
    }
    match ggml_type {
        GgmlType::F32 => {
            if row_bytes.len() < cols * 4 {
                return Err(GgufImportError::Transcode("F32 row truncated".to_owned()));
            }
            for c in 0..cols {
                let off = c * 4;
                dst_f32[c] = f32::from_le_bytes([
                    row_bytes[off],
                    row_bytes[off + 1],
                    row_bytes[off + 2],
                    row_bytes[off + 3],
                ]);
            }
        }
        GgmlType::F16 => {
            if row_bytes.len() < cols * 2 {
                return Err(GgufImportError::Transcode("F16 row truncated".to_owned()));
            }
            for c in 0..cols {
                dst_f32[c] = f16_le_to_f32([row_bytes[c * 2], row_bytes[c * 2 + 1]]);
            }
        }
        GgmlType::Bf16 => {
            if row_bytes.len() < cols * 2 {
                return Err(GgufImportError::Transcode("BF16 row truncated".to_owned()));
            }
            for c in 0..cols {
                dst_f32[c] = bf16_le_to_f32([row_bytes[c * 2], row_bytes[c * 2 + 1]]);
            }
        }
        GgmlType::Q8_0 => {
            if cols % 32 != 0 || row_bytes.len() < (cols / 32) * 34 {
                return Err(GgufImportError::Transcode("Q8_0 row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / 32) {
                let blk = &row_bytes[b * 34..(b + 1) * 34];
                let d = f16_le_to_f32([blk[0], blk[1]]);
                for k in 0..32 {
                    dst_f32[b * 32 + k] = d * f32::from(blk[2 + k] as i8);
                }
            }
        }
        GgmlType::Q4_0 => {
            if cols % 32 != 0 || row_bytes.len() < (cols / 32) * 18 {
                return Err(GgufImportError::Transcode("Q4_0 row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / 32) {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16_le_to_f32([blk[0], blk[1]]);
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst_f32[b * 32 + j] = d * (((byte & 0x0F) as i32 - 8) as f32);
                    dst_f32[b * 32 + 16 + j] = d * (((byte >> 4) as i32 - 8) as f32);
                }
            }
        }
        GgmlType::Q4_1 => {
            // Standard ggml block_q4_1 (20 B / 32 w): d[2] | m[2] | qs[16].
            if cols % 32 != 0 || row_bytes.len() < (cols / 32) * 20 {
                return Err(GgufImportError::Transcode("Q4_1 row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / 32) {
                let blk = &row_bytes[b * 20..(b + 1) * 20];
                let d = f16_le_to_f32([blk[0], blk[1]]);
                let m = f16_le_to_f32([blk[2], blk[3]]);
                for j in 0..16 {
                    let byte = blk[4 + j];
                    dst_f32[b * 32 + j] = d * f32::from(byte & 0x0F) + m;
                    dst_f32[b * 32 + 16 + j] = d * f32::from(byte >> 4) + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            // Standard ggml block_q5_0 (22 B / 32 w): d[2] | qh[4] | qs[16].
            if cols % 32 != 0 || row_bytes.len() < (cols / 32) * 22 {
                return Err(GgufImportError::Transcode("Q5_0 row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / 32) {
                let blk = &row_bytes[b * 22..(b + 1) * 22];
                let d = f16_le_to_f32([blk[0], blk[1]]);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for j in 0..16 {
                    let byte = blk[6 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as u8;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let q0 = i32::from((byte & 0x0F) | xh0) - 16;
                    let q1 = i32::from((byte >> 4) | xh1) - 16;
                    dst_f32[b * 32 + j] = d * (q0 as f32);
                    dst_f32[b * 32 + 16 + j] = d * (q1 as f32);
                }
            }
        }
        GgmlType::Q5_1 => {
            // Standard ggml block_q5_1 (24 B / 32 w): d[2] | m[2] | qh[4] | qs[16].
            if cols % 32 != 0 || row_bytes.len() < (cols / 32) * 24 {
                return Err(GgufImportError::Transcode("Q5_1 row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / 32) {
                let blk = &row_bytes[b * 24..(b + 1) * 24];
                let d = f16_le_to_f32([blk[0], blk[1]]);
                let m = f16_le_to_f32([blk[2], blk[3]]);
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                for j in 0..16 {
                    let byte = blk[8 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as u8;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let q0 = (byte & 0x0F) | xh0;
                    let q1 = (byte >> 4) | xh1;
                    dst_f32[b * 32 + j] = d * f32::from(q0) + m;
                    dst_f32[b * 32 + 16 + j] = d * f32::from(q1) + m;
                }
            }
        }
        GgmlType::Q5K => {
            // Standard ggml block_q5_K (176 B / 256 w): d[2] | dmin[2] | scales[12] | qh[32] | qs[128].
            if cols % 256 != 0 || row_bytes.len() < (cols / 256) * 176 {
                return Err(GgufImportError::Transcode("Q5_K row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / 256) {
                let blk = &row_bytes[b * 176..(b + 1) * 176];
                let d = f16_le_to_f32([blk[0], blk[1]]);
                let dmin = f16_le_to_f32([blk[2], blk[3]]);
                let s = &blk[4..16];
                let qh = &blk[16..48];
                let ql = &blk[48..176];

                let mut sc = [0u8; 8];
                let mut m = [0u8; 8];
                for j in 0..4 {
                    sc[j] = s[j] & 63;
                    m[j] = s[j + 4] & 63;
                }
                for j in 4..8 {
                    sc[j] = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
                    m[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
                }

                let base = b * 256;
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let u1 = 1u8 << (2 * chunk);
                    let u2 = 1u8 << (2 * chunk + 1);
                    let d1 = d * f32::from(sc[is]);
                    let m1 = dmin * f32::from(m[is]);
                    let d2 = d * f32::from(sc[is + 1]);
                    let m2 = dmin * f32::from(m[is + 1]);
                    let ql_c = &ql[chunk * 32..(chunk + 1) * 32];
                    let w_off = base + chunk * 64;
                    for l in 0..32 {
                        let q_lo = (ql_c[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q_hi = (ql_c[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst_f32[w_off + l] = d1 * f32::from(q_lo) - m1;
                        dst_f32[w_off + 32 + l] = d2 * f32::from(q_hi) - m2;
                    }
                }
            }
        }
        GgmlType::Iq4Xs => {
            if cols % Q4_SUPERBLOCK_WEIGHTS != 0
                || row_bytes.len() < (cols / Q4_SUPERBLOCK_WEIGHTS) * IQ4_XS_SUPERBLOCK_BYTES
            {
                return Err(GgufImportError::Transcode("IQ4_XS row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / Q4_SUPERBLOCK_WEIGHTS) {
                let blk: &[u8; IQ4_XS_SUPERBLOCK_BYTES] = row_bytes
                    [b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES]
                    .try_into()
                    .unwrap();
                let dst_blk: &mut [f32; Q4_SUPERBLOCK_WEIGHTS] = (&mut dst_f32
                    [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS])
                    .try_into()
                    .unwrap();
                iq4_xs_dequantize_block_256(blk, dst_blk);
            }
        }
        GgmlType::Q4K => {
            if cols % Q4_SUPERBLOCK_WEIGHTS != 0
                || row_bytes.len() < (cols / Q4_SUPERBLOCK_WEIGHTS) * Q4_K_SUPERBLOCK_BYTES
            {
                return Err(GgufImportError::Transcode("Q4_K row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / Q4_SUPERBLOCK_WEIGHTS) {
                let blk: &[u8; Q4_K_SUPERBLOCK_BYTES] = row_bytes
                    [b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES]
                    .try_into()
                    .unwrap();
                let dst_blk: &mut [f32; Q4_SUPERBLOCK_WEIGHTS] = (&mut dst_f32
                    [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS])
                    .try_into()
                    .unwrap();
                q4_k_dequantize_block_256(blk, dst_blk);
            }
        }
        GgmlType::Q6K => {
            // Standard ggml block_q6_K (210 B / 256 w): ql[128] | qh[64] | scales[16] | d[2].
            if cols % 256 != 0 || row_bytes.len() < (cols / 256) * 210 {
                return Err(GgufImportError::Transcode("Q6_K row shape/len invalid".to_owned()));
            }
            for b in 0..(cols / 256) {
                let blk = &row_bytes[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_le_to_f32([blk[208], blk[209]]);
                let base = b * 256;
                for n in 0..2 {
                    let ql_n = &ql[n * 64..(n + 1) * 64];
                    let qh_n = &qh[n * 32..(n + 1) * 32];
                    let sc_n = &sc[n * 8..(n + 1) * 8];
                    let y_off = base + n * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_n[l] & 0x0F) | ((qh_n[l] & 0x03) << 4)) as i32) - 32;
                        let q2 = (((ql_n[l + 32] & 0x0F) | (((qh_n[l] >> 2) & 0x03) << 4)) as i32) - 32;
                        let q3 = (((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 0x03) << 4)) as i32) - 32;
                        dst_f32[y_off + l] = d * f32::from(sc_n[is] as i8) * (q1 as f32);
                        dst_f32[y_off + l + 32] = d * f32::from(sc_n[is + 2] as i8) * (q2 as f32);
                        dst_f32[y_off + l + 64] = d * f32::from(sc_n[is + 4] as i8) * (q3 as f32);
                        dst_f32[y_off + l + 96] = d * f32::from(sc_n[is + 6] as i8) * (q4 as f32);
                    }
                }
            }
        }
        other => {
            return Err(GgufImportError::Transcode(format!(
                "unsupported source GGUF ggml_type {other:?} during native transcode"
            )));
        }
    }
    Ok(())
}

/// Returns `true` for GGUF architecture families whose `attn_q`/`attn_k` rows are stored in
/// `ggml` interleaved (`NORM`) RoPE order rather than split-half (`NEOX`) order.
#[must_use]
pub const fn gguf_uses_interleaved_rope(arch: GgufArchFamily) -> bool {
    matches!(arch, GgufArchFamily::Llama | GgufArchFamily::Mistral)
}

/// Maps a destination `NEOX` (split-half) row index back to its source `NORM` (interleaved
/// even/odd) row index inside a GGUF `attn_q`/`attn_k` projection matrix.
/// Unrotated tail dimensions (`offset >= rotary_dim`) are left unchanged.
#[must_use]
pub const fn gguf_norm_to_neox_src_row(
    dst_row: usize,
    head_dim: usize,
    rotary_dim: usize,
) -> usize {
    if head_dim == 0 {
        return dst_row;
    }
    let head_base = (dst_row / head_dim) * head_dim;
    let offset = dst_row % head_dim;
    let half = rotary_dim / 2;
    if offset < half {
        head_base + 2 * offset
    } else if offset < rotary_dim {
        head_base + 2 * (offset - half) + 1
    } else {
        dst_row
    }
}

/// Bounded streaming `DHHOT002` v3 `W4` file writer used by `--mode native` GGUF transcode.
struct NativeHotV3W4Writer {
    file: BufWriter<File>,
    descriptors: Vec<HotTensorDescriptor>,
    cursor: u64,
    payload_start: u64,
    peak_stream_buffer_bytes: usize,
}

impl NativeHotV3W4Writer {
    fn create(path: &Path, max_descriptors: usize) -> Result<Self, GgufImportError> {
        let raw_file = File::create(path)
            .map_err(|e| GgufImportError::Io(format!("create '{}': {e}", path.display())))?;
        let mut file = BufWriter::with_capacity(4 * 1024 * 1024, raw_file);
        let raw_meta = (HOT_WEIGHTS_HEADER_SIZE
            + max_descriptors.saturating_mul(HOT_TENSOR_DESCRIPTOR_SIZE)) as u64;
        let payload_start = align_up_u64(raw_meta, HOT_PAYLOAD_ALIGN as u64)
            .ok_or_else(|| GgufImportError::Transcode("DHHOT002 metadata align overflow".to_owned()))?;
        let zeros = vec![0u8; payload_start as usize];
        file.write_all(&zeros)
            .map_err(|e| GgufImportError::Io(format!("reserve DHHOT002 header: {e}")))?;
        Ok(Self {
            file,
            descriptors: Vec::with_capacity(max_descriptors),
            cursor: payload_start,
            payload_start,
            peak_stream_buffer_bytes: 0,
        })
    }

    fn pad_to_align(&mut self) -> Result<u64, GgufImportError> {
        let aligned = align_up_u64(self.cursor, HOT_PAYLOAD_ALIGN as u64)
            .ok_or_else(|| GgufImportError::Transcode("DHHOT002 cursor align overflow".to_owned()))?;
        let pad = (aligned - self.cursor) as usize;
        if pad > 0 {
            let zeros = [0u8; HOT_PAYLOAD_ALIGN];
            self.file
                .write_all(&zeros[..pad])
                .map_err(|e| GgufImportError::Io(format!("write padding: {e}")))?;
            self.cursor = aligned;
        }
        Ok(self.cursor)
    }

    fn write_f32_from_gguf(
        &mut self,
        layer_idx: u16,
        role: u16,
        expert_id: u32,
        t: &GgufTensorSummary,
        raw: &[u8],
    ) -> Result<(), GgufImportError> {
        let len = t.dimensions[0] as usize;
        let mut vals = vec![0.0f32; len];
        dequantize_gguf_row_to_f32(t.ggml_type, raw, len, &mut vals)?;
        let data_offset = self.pad_to_align()?;
        let mut out_bytes = Vec::with_capacity(len * 4);
        for &v in &vals {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let crc = compute_hot_tensor_payload_crc32c(&out_bytes, &[]);
        self.file
            .write_all(&out_bytes)
            .map_err(|e| GgufImportError::Io(format!("write F32 tensor: {e}")))?;
        self.cursor += out_bytes.len() as u64;
        self.descriptors.push(HotTensorDescriptor::new_v3_w4(
            layer_idx,
            role,
            HotTensorDtypeV3::F32,
            expert_id,
            len as u32,
            1,
            data_offset,
            out_bytes.len() as u64,
            0,
            0,
            crc,
        ));
        Ok(())
    }

    /// Stream a 2D GGUF weight tensor `[cols=dims[0], rows=dims[1]]` in bounded row chunks
    /// (`<= stream_budget_bytes`) into `HotTensorDtypeV3::Iq4Xs` / `Q4K` (or `I8RowScale` when
    /// `force_i8` or `cols % 256 != 0`). When `rope_deinterleave` is `Some((head_dim, rotary_dim))`,
    /// rows are un-permuted from GGUF interleaved (`NORM`) RoPE order into `NEOX` split-half order.
    #[allow(clippy::too_many_arguments)]
    fn stream_matrix_from_gguf(
        &mut self,
        layer_idx: u16,
        role: u16,
        expert_id: u32,
        t: &GgufTensorSummary,
        raw: &[u8],
        target_quant: WeightQuantKind,
        force_i8: bool,
        stream_budget_bytes: usize,
        rope_deinterleave: Option<(usize, usize)>,
    ) -> Result<(), GgufImportError> {
        if t.dimensions.len() != 2 {
            return Err(GgufImportError::Transcode(format!(
                "expected 2D GGUF tensor '{}', got {:?}",
                t.name, t.dimensions
            )));
        }
        let cols = t.dimensions[0] as usize;
        let rows = t.dimensions[1] as usize;
        if let Some((hd, rd)) = rope_deinterleave {
            if hd == 0 || rd > hd || rd % 2 != 0 || rows % hd != 0 {
                return Err(GgufImportError::Transcode(format!(
                    "invalid RoPE de-interleave geometry for '{}': rows={rows}, head_dim={hd}, rotary_dim={rd}",
                    t.name
                )));
            }
        }
        let use_w4 = !force_i8 && cols % Q4_SUPERBLOCK_WEIGHTS == 0 && target_quant.is_unified_4bit();
        let (src_be, src_bb) = t.ggml_type.block_geometry();
        let src_row_bytes = ((cols as u64) / src_be * src_bb) as usize;

        if use_w4 {
            let dst_dtype = match target_quant {
                WeightQuantKind::Iq4Xs => HotTensorDtypeV3::Iq4Xs,
                WeightQuantKind::Q4K => HotTensorDtypeV3::Q4K,
                _ => return Err(GgufImportError::UnsupportedTargetQuant(target_quant)),
            };
            let dst_row_bytes = q4_packed_row_bytes(cols, target_quant)
                .ok_or_else(|| GgufImportError::Transcode("invalid Q4 cols".to_owned()))?;
            let data_offset = self.pad_to_align()?;

            // Direct zero-requantization fast path when source matches target quant.
            let direct_copy = (t.ggml_type == GgmlType::Iq4Xs && target_quant == WeightQuantKind::Iq4Xs)
                || (t.ggml_type == GgmlType::Q4K && target_quant == WeightQuantKind::Q4K);
            if direct_copy {
                let total_bytes = rows * dst_row_bytes;
                let crc = if let Some((hd, rd)) = rope_deinterleave {
                    let mut c = 0u32;
                    for dst_row_idx in 0..rows {
                        let src_row_idx = gguf_norm_to_neox_src_row(dst_row_idx, hd, rd);
                        let src_slice =
                            &raw[src_row_idx * dst_row_bytes..(src_row_idx + 1) * dst_row_bytes];
                        c = crc32c_update(c, src_slice);
                        self.file.write_all(src_slice).map_err(|e| {
                            GgufImportError::Io(format!("write direct W4 tensor: {e}"))
                        })?;
                    }
                    c
                } else {
                    let c = compute_hot_tensor_payload_crc32c(&raw[..total_bytes], &[]);
                    self.file
                        .write_all(&raw[..total_bytes])
                        .map_err(|e| GgufImportError::Io(format!("write direct W4 tensor: {e}")))?;
                    c
                };
                self.cursor += total_bytes as u64;
                self.descriptors.push(HotTensorDescriptor::new_v3_w4(
                    layer_idx,
                    role,
                    dst_dtype,
                    expert_id,
                    rows as u32,
                    cols as u32,
                    data_offset,
                    total_bytes as u64,
                    0,
                    0,
                    crc,
                ));
                return Ok(());
            }

            let per_row_work = cols.saturating_mul(4).saturating_add(dst_row_bytes).max(1);
            let chunk_rows = (stream_budget_bytes / per_row_work).clamp(1, rows.max(1));
            let mut f32_chunk = vec![0.0f32; chunk_rows * cols];
            let mut q4_chunk = vec![0u8; chunk_rows * dst_row_bytes];
            self.peak_stream_buffer_bytes = self
                .peak_stream_buffer_bytes
                .max(f32_chunk.len() * 4 + q4_chunk.len());

            let mut crc = 0u32;
            let mut r_pos = 0usize;
            while r_pos < rows {
                let take = (rows - r_pos).min(chunk_rows);
                for r in 0..take {
                    let dst_row_idx = r_pos + r;
                    let src_row_idx = match rope_deinterleave {
                        Some((hd, rd)) => gguf_norm_to_neox_src_row(dst_row_idx, hd, rd),
                        None => dst_row_idx,
                    };
                    let src_r = &raw[src_row_idx * src_row_bytes..(src_row_idx + 1) * src_row_bytes];
                    dequantize_gguf_row_to_f32(
                        t.ggml_type,
                        src_r,
                        cols,
                        &mut f32_chunk[r * cols..(r + 1) * cols],
                    )?;
                }
                let q_bytes = take * dst_row_bytes;
                q4_quantize_rows_into(
                    &f32_chunk[..take * cols],
                    take,
                    cols,
                    target_quant,
                    &mut q4_chunk[..q_bytes],
                )
                .map_err(GgufImportError::Transcode)?;
                crc = crc32c_update(crc, &q4_chunk[..q_bytes]);
                self.file
                    .write_all(&q4_chunk[..q_bytes])
                    .map_err(|e| GgufImportError::Io(format!("stream W4 tensor: {e}")))?;
                self.cursor += q_bytes as u64;
                r_pos += take;
            }

            self.descriptors.push(HotTensorDescriptor::new_v3_w4(
                layer_idx,
                role,
                dst_dtype,
                expert_id,
                rows as u32,
                cols as u32,
                data_offset,
                (rows * dst_row_bytes) as u64,
                0,
                0,
                crc,
            ));
            Ok(())
        } else {
            let data_offset = self.pad_to_align()?;
            let per_row_work = cols.saturating_mul(5).max(1);
            let chunk_rows = (stream_budget_bytes / per_row_work).clamp(1, rows.max(1));
            let mut f32_row = vec![0.0f32; cols];
            let mut i8_row = vec![0i8; cols];
            let mut q_chunk = vec![0u8; chunk_rows * cols];
            let mut scale_bytes = Vec::with_capacity(rows * 4);
            self.peak_stream_buffer_bytes = self
                .peak_stream_buffer_bytes
                .max(f32_row.len() * 4 + i8_row.len() + q_chunk.len() + rows * 4);

            let mut crc = 0u32;
            let mut r_pos = 0usize;
            while r_pos < rows {
                let take = (rows - r_pos).min(chunk_rows);
                for r in 0..take {
                    let dst_row_idx = r_pos + r;
                    let src_row_idx = match rope_deinterleave {
                        Some((hd, rd)) => gguf_norm_to_neox_src_row(dst_row_idx, hd, rd),
                        None => dst_row_idx,
                    };
                    let src_r = &raw[src_row_idx * src_row_bytes..(src_row_idx + 1) * src_row_bytes];
                    dequantize_gguf_row_to_f32(t.ggml_type, src_r, cols, &mut f32_row)?;
                    let s = quantize_row_symmetric_i8(&f32_row, &mut i8_row);
                    for c in 0..cols {
                        q_chunk[r * cols + c] = i8_row[c] as u8;
                    }
                    scale_bytes.extend_from_slice(&s.to_le_bytes());
                }
                let q_len = take * cols;
                crc = crc32c_update(crc, &q_chunk[..q_len]);
                self.file
                    .write_all(&q_chunk[..q_len])
                    .map_err(|e| GgufImportError::Io(format!("stream I8 tensor: {e}")))?;
                self.cursor += q_len as u64;
                r_pos += take;
            }
            crc = crc32c_update(crc, &scale_bytes);
            let scale_offset = self.pad_to_align()?;
            self.file
                .write_all(&scale_bytes)
                .map_err(|e| GgufImportError::Io(format!("write I8 scales: {e}")))?;
            self.cursor += scale_bytes.len() as u64;

            self.descriptors.push(HotTensorDescriptor::new_v3_w4(
                layer_idx,
                role,
                HotTensorDtypeV3::I8RowScale,
                expert_id,
                rows as u32,
                cols as u32,
                data_offset,
                (rows * cols) as u64,
                scale_offset,
                scale_bytes.len() as u64,
                crc,
            ));
            Ok(())
        }
    }

    fn stream_host_tail_bf16_embed(
        &mut self,
        t: &GgufTensorSummary,
        raw: &[u8],
        stream_budget_bytes: usize,
    ) -> Result<(), GgufImportError> {
        let cols = t.dimensions[0] as usize;
        let rows = t.dimensions[1] as usize;
        let (src_be, src_bb) = t.ggml_type.block_geometry();
        let src_row_bytes = ((cols as u64) / src_be * src_bb) as usize;

        let data_offset = self.pad_to_align()?;
        let per_row = cols.saturating_mul(6).max(1);
        let chunk_rows = (stream_budget_bytes / per_row).clamp(1, rows.max(1));
        let mut f32_row = vec![0.0f32; cols];
        let mut bf16_chunk = vec![0u8; chunk_rows * cols * 2];
        self.peak_stream_buffer_bytes = self
            .peak_stream_buffer_bytes
            .max(f32_row.len() * 4 + bf16_chunk.len());

        let mut crc = 0u32;
        let mut r_pos = 0usize;
        while r_pos < rows {
            let take = (rows - r_pos).min(chunk_rows);
            for r in 0..take {
                let src_r = &raw[(r_pos + r) * src_row_bytes..(r_pos + r + 1) * src_row_bytes];
                dequantize_gguf_row_to_f32(t.ggml_type, src_r, cols, &mut f32_row)?;
                let dst_r = &mut bf16_chunk[r * cols * 2..(r + 1) * cols * 2];
                for c in 0..cols {
                    let b = f32_to_bf16_le(f32_row[c]);
                    dst_r[c * 2] = b[0];
                    dst_r[c * 2 + 1] = b[1];
                }
            }
            let bytes = take * cols * 2;
            crc = crc32c_update(crc, &bf16_chunk[..bytes]);
            self.file
                .write_all(&bf16_chunk[..bytes])
                .map_err(|e| GgufImportError::Io(format!("stream BF16 embed: {e}")))?;
            self.cursor += bytes as u64;
            r_pos += take;
        }

        self.descriptors.push(HotTensorDescriptor::new_v3_w4(
            HOT_LAYER_GLOBAL,
            HotTensorRoleV3::Base(HotTensorRole::TokenEmbed).as_u16(),
            HotTensorDtypeV3::BF16,
            0,
            rows as u32,
            cols as u32,
            data_offset,
            (rows * cols * 2) as u64,
            0,
            0,
            crc,
        ));
        Ok(())
    }

    fn write_i8_rowscale_from_f32(
        &mut self,
        layer_idx: u16,
        role: u16,
        expert_id: u32,
        rows: u32,
        cols: u32,
        values: &[f32],
    ) -> Result<(), GgufImportError> {
        let r_usize = rows as usize;
        let c_usize = cols as usize;
        let expected = r_usize
            .checked_mul(c_usize)
            .ok_or_else(|| GgufImportError::Transcode("I8RowScale shape overflow".to_owned()))?;
        if values.len() != expected {
            return Err(GgufImportError::Transcode(format!(
                "I8RowScale len {} != {}x{}",
                values.len(),
                rows,
                cols
            )));
        }
        let data_offset = self.pad_to_align()?;
        let mut q_bytes = vec![0u8; expected];
        let mut scale_bytes = Vec::with_capacity(r_usize * 4);
        let mut i8_row = vec![0i8; c_usize];
        for r in 0..r_usize {
            let s = quantize_row_symmetric_i8(&values[r * c_usize..(r + 1) * c_usize], &mut i8_row);
            for c in 0..c_usize {
                q_bytes[r * c_usize + c] = i8_row[c] as u8;
            }
            scale_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let crc = compute_hot_tensor_payload_crc32c(&q_bytes, &scale_bytes);
        self.file
            .write_all(&q_bytes)
            .map_err(|e| GgufImportError::Io(format!("write I8 weights: {e}")))?;
        self.cursor += q_bytes.len() as u64;
        let scale_offset = self.pad_to_align()?;
        self.file
            .write_all(&scale_bytes)
            .map_err(|e| GgufImportError::Io(format!("write I8 scales: {e}")))?;
        self.cursor += scale_bytes.len() as u64;
        self.descriptors.push(HotTensorDescriptor::new_v3_w4(
            layer_idx,
            role,
            HotTensorDtypeV3::I8RowScale,
            expert_id,
            rows,
            cols,
            data_offset,
            q_bytes.len() as u64,
            scale_offset,
            scale_bytes.len() as u64,
            crc,
        ));
        Ok(())
    }

    fn finish(mut self, mut header: HotWeightsHeader) -> Result<(u64, u64, u32, usize), GgufImportError> {
        let actual_count = u32::try_from(self.descriptors.len())
            .map_err(|_| GgufImportError::Transcode("descriptor count overflow".to_owned()))?;
        let needed_meta = (HOT_WEIGHTS_HEADER_SIZE
            + self.descriptors.len() * HOT_TENSOR_DESCRIPTOR_SIZE) as u64;
        if needed_meta > self.payload_start {
            return Err(GgufImportError::Transcode(format!(
                "DHHOT002 descriptor table ({needed_meta} B) exceeded reserved prefix ({} B)",
                self.payload_start
            )));
        }
        header.abi_version = DAEHAN_HOT_ABI_VERSION_V3;
        header.tensor_count = actual_count;
        header.header_crc32c = header.compute_crc32c();

        let hdr_bytes = header.to_le_bytes();
        let mut desc_bytes =
            Vec::with_capacity(self.descriptors.len() * HOT_TENSOR_DESCRIPTOR_SIZE);
        for d in &self.descriptors {
            desc_bytes.extend_from_slice(&d.to_le_bytes());
        }
        let file_len = self.cursor;
        validate_hot_weights_metadata(file_len, &hdr_bytes, &desc_bytes)
            .map_err(|e| GgufImportError::Transcode(format!("DHHOT002 v3 validation failed: {e}")))?;

        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| GgufImportError::Io(format!("seek DHHOT002 header: {e}")))?;
        self.file
            .write_all(&hdr_bytes)
            .map_err(|e| GgufImportError::Io(format!("write DHHOT002 header: {e}")))?;
        self.file
            .write_all(&desc_bytes)
            .map_err(|e| GgufImportError::Io(format!("write DHHOT002 descriptors: {e}")))?;
        self.file
            .flush()
            .map_err(|e| GgufImportError::Io(format!("flush DHHOT002: {e}")))?;

        let meta_end = (HOT_WEIGHTS_HEADER_SIZE
            + self.descriptors.len() * HOT_TENSOR_DESCRIPTOR_SIZE) as u64;
        let gpu_upload_end = compute_hot_gpu_upload_end(meta_end, &self.descriptors);
        Ok((file_len, gpu_upload_end, header.header_crc32c, self.peak_stream_buffer_bytes))
    }
}

/// Ingest a `.gguf` v2/v3 checkpoint in either:
/// - `GgufImportMode::Mmap` (zero-copy `ReadOnlyFileMmap` registration; enforces `IQ4_XS`/`Q4_K` + `F16`/`F32`), or
/// - `GgufImportMode::Native` (bounded `<= 256 MiB` streaming transcode into `DHHOT002` v3 `W4` trunk
///   + `DHSLAB02` `Q4FF` `IQ4_XS`/`Q4_K` cold experts, retiring `VQ165` cleanly).
pub fn import_gguf_model(
    gguf_path: &Path,
    output_dir: &Path,
    opts: GgufImportOptions,
) -> Result<GgufImportReport, GgufImportError> {
    if !opts.target_quant.is_unified_4bit() {
        return Err(GgufImportError::UnsupportedTargetQuant(opts.target_quant));
    }
    fs::create_dir_all(output_dir)
        .map_err(|e| GgufImportError::Io(format!("create_dir_all '{}': {e}", output_dir.display())))?;

    let stream_budget = opts
        .max_stream_ram_bytes
        .clamp(1024 * 1024, MAX_GGUF_STREAM_RAM_BYTES);

    match opts.mode {
        GgufImportMode::Mmap => {
            let model = GgufMmapModel::open_checked(gguf_path)?;
            let parsed = model.parsed();
            let model_id = opts.model_id.unwrap_or_else(|| {
                parsed
                    .summary
                    .general_name
                    .clone()
                    .or_else(|| {
                        gguf_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(str::to_owned)
                    })
                    .unwrap_or_else(|| "gguf-model".to_owned())
            });
            let sidecar = build_sidecar_from_gguf(parsed);
            fs::write(
                output_dir.join(MODEL_ARCH_SIDECAR_FILENAME),
                sidecar.to_json(),
            )
            .map_err(|e| GgufImportError::Io(format!("write model_arch.json: {e}")))?;

            let synthesized_tokenizer_json =
                if parsed.metadata.contains_key("tokenizer.ggml.tokens") {
                    let tok_json = synthesize_tokenizer_json_from_gguf(parsed)?;
                    let _ = TokenizerCodec::from_tokenizer_json(&tok_json)
                        .map_err(|e| GgufImportError::TokenizerSynthesis(e.to_string()))?;
                    fs::write(output_dir.join("tokenizer.json"), tok_json)
                        .map_err(|e| GgufImportError::Io(format!("write tokenizer.json: {e}")))?;
                    true
                } else {
                    false
                };

            let registry_entry = model.to_model_registry_entry(&model_id)?;
            Ok(GgufImportReport {
                mode: GgufImportMode::Mmap,
                source_format: ModelSourceFormat::GgufMmapQ4,
                target_quant: opts.target_quant,
                summary: parsed.summary.clone(),
                registry_entry,
                hot_file_bytes: None,
                hot_gpu_upload_bytes: None,
                slab_file_bytes: None,
                copied_weight_bytes: 0,
                synthesized_tokenizer_json,
                peak_stream_buffer_bytes: 0,
            })
        }
        GgufImportMode::Native => {
            let model = GgufMmapModel::open_any(gguf_path)?;
            let parsed = model.parsed();
            let orig_spec = &parsed.summary.arch_spec;
            let num_layers = orig_spec.num_layers;
            let hidden_dim = orig_spec.hidden_dim;
            let orig_intermediate_dim = orig_spec.intermediate_dim;
            let vocab_size = orig_spec.vocab_size;

            let is_native_moe =
                orig_spec.ffn_kind == FfnKind::SparseMoe && orig_spec.experts_per_layer > 0;
            let vmoe_plan = if !is_native_moe {
                VirtualMoeConfig {
                    num_experts: opts.virtual_moe_experts,
                    active_top_k: opts.virtual_moe_topk,
                }
                .resolve_and_validate(hidden_dim, orig_intermediate_dim, true)
                .map_err(GgufImportError::Transcode)?
            } else {
                if opts.virtual_moe_experts > 0 || opts.virtual_moe_topk > 0 {
                    return Err(GgufImportError::Transcode(
                        "--virtual-moe-experts/--virtual-moe-topk applies only to Dense models"
                            .to_owned(),
                    ));
                }
                None
            };

            let mut effective_spec = orig_spec.clone();
            if let Some((vk, vtopk, slice_inter)) = vmoe_plan {
                effective_spec.ffn_kind = FfnKind::SparseMoe;
                effective_spec.experts_per_layer = vk;
                effective_spec.active_top_k = vtopk;
                effective_spec.intermediate_dim = slice_inter;
                effective_spec
                    .validate()
                    .map_err(|e| GgufImportError::Transcode(format!("Virtual-MoE arch_spec invalid: {e}")))?;
            }
            let spec = &effective_spec;
            let intermediate_dim = spec.intermediate_dim;
            let is_moe = is_native_moe || vmoe_plan.is_some();

            let num_heads = parsed
                .get_arch_u64("attention.head_count")
                .unwrap_or(8) as u16;
            let num_kv_heads = parsed
                .get_arch_u64("attention.head_count_kv")
                .unwrap_or(u64::from(num_heads)) as u16;
            let head_dim = parsed
                .get_arch_u64("attention.key_length")
                .unwrap_or_else(|| u64::from(hidden_dim) / u64::from(num_heads.max(1)))
                as u16;
            let rope_theta = parsed.get_arch_f64("rope.freq_base").unwrap_or(10_000.0) as f32;
            let rotary_dim = parsed
                .get_arch_u64("rope.dimension_count")
                .unwrap_or(u64::from(head_dim)) as u16;
            let rms_eps = parsed
                .get_arch_f64("attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6);
            let rms_eps_micro = (rms_eps * 1_000_000.0).round().clamp(1.0, u32::MAX as f64) as u32;

            // Declare atomic temp guards BEFORE open file handles so handles drop & close before
            // Drop removes `.tmp` on any error (zero orphan partial files on Windows & Linux).
            let hot_guard = AtomicTempFile::new(output_dir.join("model.daehan-hot"));
            let slab_guard = if is_moe {
                Some(AtomicTempFile::new(output_dir.join("model.daehan-slab")))
            } else {
                None
            };
            let sidecar_guard = AtomicTempFile::new(output_dir.join(MODEL_ARCH_SIDECAR_FILENAME));
            let tok_guard = if parsed.metadata.contains_key("tokenizer.ggml.tokens") {
                Some(AtomicTempFile::new(output_dir.join("tokenizer.json")))
            } else {
                None
            };

            let max_descs = (num_layers as usize) * 18 + 8;
            let mut moe_layer_payloads: Vec<Vec<(u32, Vec<u8>, u32)>> = Vec::new();
            let mut peak_buf = 0usize;

            let (hot_file_bytes, hot_gpu_upload_bytes, header_crc32c) = {
                let mut writer = NativeHotV3W4Writer::create(hot_guard.tmp_path(), max_descs)?;

                // Global FinalNorm + LmHead
                if let Some((t, raw)) = model.tensor_bytes("output_norm.weight") {
                    writer.write_f32_from_gguf(
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Base(HotTensorRole::FinalNorm).as_u16(),
                        0,
                        t,
                        raw,
                    )?;
                }
                if let Some((t, raw)) = model
                    .tensor_bytes("output.weight")
                    .or_else(|| model.tensor_bytes("token_embd.weight"))
                {
                    writer.stream_matrix_from_gguf(
                        HOT_LAYER_GLOBAL,
                        HotTensorRoleV3::Base(HotTensorRole::LmHead).as_u16(),
                        0,
                        t,
                        raw,
                        opts.target_quant,
                        false,
                        stream_budget,
                        None,
                    )?;
                }

                for l in 0..num_layers {
                    let p = format!("blk.{l}");
                    if let Some((t, raw)) = model.tensor_bytes(&format!("{p}.attn_norm.weight")) {
                        writer.write_f32_from_gguf(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm).as_u16(),
                            0,
                            t,
                            raw,
                        )?;
                    }
                    if let Some((t, raw)) = model.tensor_bytes(&format!("{p}.ffn_norm.weight")) {
                        writer.write_f32_from_gguf(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm).as_u16(),
                            0,
                            t,
                            raw,
                        )?;
                    }

                    // Attention projections: MLA roles (DeepSeek2) or standard GQA roles.
                    if spec.layer_attention[l as usize] == AttentionKind::Mla {
                        let mla_pairs: [(&str, u16); 6] = [
                            ("attn_q_a.weight", HotTensorRole::ROLE_MLA_Q_A_PROJ),
                            ("attn_q_a_norm.weight", HotTensorRole::ROLE_MLA_Q_A_NORM),
                            ("attn_q_b.weight", HotTensorRole::ROLE_MLA_Q_B_PROJ),
                            ("attn_kv_a_mqa.weight", HotTensorRole::ROLE_MLA_KV_A_PROJ),
                            ("attn_kv_a_norm.weight", HotTensorRole::ROLE_MLA_KV_A_NORM),
                            ("attn_kv_b.weight", HotTensorRole::ROLE_MLA_KV_B_PROJ),
                        ];
                        for (suffix, role) in mla_pairs {
                            if let Some((t, raw)) = model.tensor_bytes(&format!("{p}.{suffix}")) {
                                if t.dimensions.len() == 1 {
                                    writer.write_f32_from_gguf(l, role, 0, t, raw)?;
                                } else {
                                    writer.stream_matrix_from_gguf(
                                        l,
                                        role,
                                        0,
                                        t,
                                        raw,
                                        opts.target_quant,
                                        false,
                                        stream_budget,
                                        None,
                                    )?;
                                }
                            }
                        }
                        if let Some((t, raw)) =
                            model.tensor_bytes(&format!("{p}.attn_output.weight"))
                        {
                            writer.stream_matrix_from_gguf(
                                l,
                                HotTensorRoleV3::Base(HotTensorRole::GqaOProj).as_u16(),
                                0,
                                t,
                                raw,
                                opts.target_quant,
                                false,
                                stream_budget,
                                None,
                            )?;
                        }
                    } else {
                        let gqa_pairs: [(&str, HotTensorRole); 4] = [
                            ("attn_q.weight", HotTensorRole::GqaQProj),
                            ("attn_k.weight", HotTensorRole::GqaKProj),
                            ("attn_v.weight", HotTensorRole::GqaVProj),
                            ("attn_output.weight", HotTensorRole::GqaOProj),
                        ];
                        let use_interleaved_rope =
                            gguf_uses_interleaved_rope(parsed.summary.arch_family);
                        for (suffix, role) in gqa_pairs {
                            if let Some((t, raw)) = model.tensor_bytes(&format!("{p}.{suffix}")) {
                                let rope_deinterleave = if use_interleaved_rope
                                    && matches!(
                                        role,
                                        HotTensorRole::GqaQProj | HotTensorRole::GqaKProj
                                    ) {
                                    Some((usize::from(head_dim), usize::from(rotary_dim)))
                                } else {
                                    None
                                };
                                writer.stream_matrix_from_gguf(
                                    l,
                                    HotTensorRoleV3::Base(role).as_u16(),
                                    0,
                                    t,
                                    raw,
                                    opts.target_quant,
                                    false,
                                    stream_budget,
                                    rope_deinterleave,
                                )?;
                            }
                        }
                        if let Some((t, raw)) =
                            model.tensor_bytes(&format!("{p}.attn_q_norm.weight"))
                        {
                            writer.write_f32_from_gguf(
                                l,
                                HotTensorRoleV3::Base(HotTensorRole::GqaQNorm).as_u16(),
                                0,
                                t,
                                raw,
                            )?;
                        }
                        if let Some((t, raw)) =
                            model.tensor_bytes(&format!("{p}.attn_k_norm.weight"))
                        {
                            writer.write_f32_from_gguf(
                                l,
                                HotTensorRoleV3::Base(HotTensorRole::GqaKNorm).as_u16(),
                                0,
                                t,
                                raw,
                            )?;
                        }
                    }

                    // FFN: Native Sparse MoE vs Dense Virtual-MoE vs Standard Dense (`DHHOT002` v3 `W4`).
                    if is_native_moe {
                        if let Some((t, raw)) =
                            model.tensor_bytes(&format!("{p}.ffn_gate_inp.weight"))
                        {
                            writer.stream_matrix_from_gguf(
                                l,
                                HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate).as_u16(),
                                0,
                                t,
                                raw,
                                opts.target_quant,
                                true, // router gate stays high-precision I8RowScale
                                stream_budget,
                                None,
                            )?;
                        }
                        let (layer_exps, exp_peak) = transcode_gguf_moe_layer_experts_q4(
                            &model,
                            l,
                            spec.experts_per_layer,
                            hidden_dim,
                            intermediate_dim,
                            opts.target_quant,
                        )?;
                        peak_buf = peak_buf.max(exp_peak);
                        moe_layer_payloads.push(layer_exps);
                    } else if let Some((vk, _vtopk, _slice_inter)) = vmoe_plan {
                        let (tg, rg) = model
                            .tensor_bytes(&format!("{p}.ffn_gate.weight"))
                            .ok_or_else(|| {
                                GgufImportError::Transcode(format!(
                                    "missing Dense tensor '{p}.ffn_gate.weight' for Virtual-MoE"
                                ))
                            })?;
                        let (tu, ru) = model
                            .tensor_bytes(&format!("{p}.ffn_up.weight"))
                            .ok_or_else(|| {
                                GgufImportError::Transcode(format!(
                                    "missing Dense tensor '{p}.ffn_up.weight' for Virtual-MoE"
                                ))
                            })?;
                        let (td, rd) = model
                            .tensor_bytes(&format!("{p}.ffn_down.weight"))
                            .ok_or_else(|| {
                                GgufImportError::Transcode(format!(
                                    "missing Dense tensor '{p}.ffn_down.weight' for Virtual-MoE"
                                ))
                            })?;
                        let h_usize = hidden_dim as usize;
                        let i_usize = orig_intermediate_dim as usize;
                        let mut g_f32 = vec![0.0f32; i_usize * h_usize];
                        let mut u_f32 = vec![0.0f32; i_usize * h_usize];
                        let mut d_f32 = vec![0.0f32; h_usize * i_usize];
                        peak_buf = peak_buf.max((g_f32.len() + u_f32.len() + d_f32.len()) * 4);
                        dequantize_gguf_matrix_to_f32(tg.ggml_type, rg, i_usize, h_usize, &mut g_f32)?;
                        dequantize_gguf_matrix_to_f32(tu.ggml_type, ru, i_usize, h_usize, &mut u_f32)?;
                        dequantize_gguf_matrix_to_f32(td.ggml_type, rd, h_usize, i_usize, &mut d_f32)?;
                        let packed = slice_and_pack_virtual_moe_layer_q4(
                            &g_f32,
                            &u_f32,
                            &d_f32,
                            hidden_dim,
                            orig_intermediate_dim,
                            vk,
                            opts.target_quant,
                        )
                        .map_err(GgufImportError::Transcode)?;
                        writer.write_i8_rowscale_from_f32(
                            l,
                            HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate).as_u16(),
                            0,
                            u32::from(vk),
                            hidden_dim,
                            &packed.centroids,
                        )?;
                        moe_layer_payloads.push(packed.packed_experts);
                    } else {
                        let ffn_pairs: [(&str, HotTensorRole); 3] = [
                            ("ffn_gate.weight", HotTensorRole::SharedExpertGate),
                            ("ffn_up.weight", HotTensorRole::SharedExpertUp),
                            ("ffn_down.weight", HotTensorRole::SharedExpertDown),
                        ];
                        for (suffix, role) in ffn_pairs {
                            if let Some((t, raw)) = model.tensor_bytes(&format!("{p}.{suffix}")) {
                                writer.stream_matrix_from_gguf(
                                    l,
                                    HotTensorRoleV3::Base(role).as_u16(),
                                    0,
                                    t,
                                    raw,
                                    opts.target_quant,
                                    false,
                                    stream_budget,
                                    None,
                                )?;
                            }
                        }
                    }
                }

                // Host-tail TokenEmbed at the very end so GPU upload excludes vocab embedding table.
                if let Some((t, raw)) = model.tensor_bytes("token_embd.weight") {
                    writer.stream_host_tail_bf16_embed(t, raw, stream_budget)?;
                }

                let hot_header = HotWeightsHeader::new(
                    vocab_size,
                    num_layers,
                    1,
                    hidden_dim,
                    intermediate_dim,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    0,
                    0,
                    0,
                    0,
                    spec.experts_per_layer,
                    spec.active_top_k,
                    rope_theta,
                    rms_eps_micro,
                    0,
                )
                .with_abi_version_v3();
                let (h_bytes, h_gpu, h_crc, hot_peak) = writer.finish(hot_header)?;
                peak_buf = peak_buf.max(hot_peak);
                (h_bytes, h_gpu, h_crc)
            };

            // Emit DHSLAB02 Q4FF cold experts to `.tmp` first and verify before atomic rename.
            let slab_file_bytes = if let Some(ref sguard) = slab_guard {
                let mut layer_entries = Vec::with_capacity(moe_layer_payloads.len());
                let mut ce_storage: Vec<Vec<ColdExpertBuildEntry<'_>>> =
                    Vec::with_capacity(moe_layer_payloads.len());
                for exps in &moe_layer_payloads {
                    let mut v = Vec::with_capacity(exps.len());
                    for (eid, payload, crc) in exps {
                        let entry = match opts.target_quant {
                            WeightQuantKind::Iq4Xs => ColdExpertBuildEntry::iq4_xs(
                                *eid,
                                intermediate_dim,
                                hidden_dim,
                                *crc,
                                payload.as_slice(),
                            ),
                            WeightQuantKind::Q4K => ColdExpertBuildEntry::q4_k(
                                *eid,
                                intermediate_dim,
                                hidden_dim,
                                *crc,
                                payload.as_slice(),
                            ),
                            _ => {
                                return Err(GgufImportError::UnsupportedTargetQuant(
                                    opts.target_quant,
                                ))
                            }
                        };
                        v.push(entry);
                    }
                    ce_storage.push(v);
                }
                for (l_idx, ce_slice) in ce_storage.iter().enumerate() {
                    let is_dn = spec.layer_attention[l_idx] == AttentionKind::GatedDeltaNet;
                    layer_entries.push(LayerSuperSlabBuildEntry::new(is_dn, ce_slice));
                }
                let topo = ModelTopologySpec::new(
                    hidden_dim,
                    intermediate_dim,
                    if spec
                        .layer_attention
                        .iter()
                        .any(|&a| a == AttentionKind::GatedDeltaNet)
                    {
                        4
                    } else {
                        1
                    },
                    spec.active_top_k,
                );
                let slab_arena = serialize_dhslab02_with_topology(
                    &layer_entries,
                    u32::from(spec.experts_per_layer),
                    0,
                    0.97,
                    0,
                    topo,
                )
                .map_err(|e| GgufImportError::Transcode(format!("serialize DHSLAB02: {e}")))?;
                let slab_len = slab_arena.len() as u64;
                fs::write(sguard.tmp_path(), slab_arena.as_slice())
                    .map_err(|e| GgufImportError::Io(format!("write model.daehan-slab.tmp: {e}")))?;
                // Self-validate loaded DHSLAB02 image fail-closed before commit.
                let _ = LoadedSuperSlabGeneration::from_aligned_arena(slab_arena)
                    .map_err(|e| GgufImportError::Transcode(format!("verify DHSLAB02: {e}")))?;
                Some(slab_len)
            } else {
                None
            };

            let mut sidecar = build_sidecar_from_gguf(parsed);
            sidecar.spec = spec.clone();
            if let Some((vk, vtopk, _)) = vmoe_plan {
                sidecar.virtual_moe_enabled = true;
                sidecar.virtual_moe_experts = vk;
                sidecar.virtual_moe_topk = vtopk;
            }
            fs::write(sidecar_guard.tmp_path(), sidecar.to_json())
                .map_err(|e| GgufImportError::Io(format!("write model_arch.json.tmp: {e}")))?;

            let synthesized_tokenizer_json = if let Some(ref tguard) = tok_guard {
                let tok_json = synthesize_tokenizer_json_from_gguf(parsed)?;
                let _ = TokenizerCodec::from_tokenizer_json(&tok_json)
                    .map_err(|e| GgufImportError::TokenizerSynthesis(e.to_string()))?;
                fs::write(tguard.tmp_path(), tok_json)
                    .map_err(|e| GgufImportError::Io(format!("write tokenizer.json.tmp: {e}")))?;
                true
            } else {
                false
            };

            let total_written = hot_file_bytes + slab_file_bytes.unwrap_or(0);
            let model_id = opts.model_id.unwrap_or_else(|| {
                parsed
                    .summary
                    .general_name
                    .clone()
                    .or_else(|| {
                        gguf_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(str::to_owned)
                    })
                    .unwrap_or_else(|| "gguf-native-model".to_owned())
            });
            let registry_entry = ModelRegistryEntry {
                model_id,
                family: parsed.summary.arch_family.as_str().to_owned(),
                source_format: ModelSourceFormat::DhHotV3W4,
                path: output_dir.to_string_lossy().into_owned(),
                arch_spec: spec.clone(),
                min_vram_mib: hot_gpu_upload_bytes.div_ceil(1024 * 1024).max(1),
                min_ram_mib: total_written.div_ceil(1024 * 1024).max(1),
                header_crc32c,
            };
            registry_entry.validate()?;

            // All artifacts validated cleanly -> commit atomically via std::fs::rename!
            hot_guard.commit()?;
            if let Some(sguard) = slab_guard {
                sguard.commit()?;
            }
            sidecar_guard.commit()?;
            if let Some(tguard) = tok_guard {
                tguard.commit()?;
            }

            let mut out_summary = parsed.summary.clone();
            out_summary.arch_spec = spec.clone();

            Ok(GgufImportReport {
                mode: GgufImportMode::Native,
                source_format: ModelSourceFormat::DhHotV3W4,
                target_quant: opts.target_quant,
                summary: out_summary,
                registry_entry,
                hot_file_bytes: Some(hot_file_bytes),
                hot_gpu_upload_bytes: Some(hot_gpu_upload_bytes),
                slab_file_bytes,
                copied_weight_bytes: total_written,
                synthesized_tokenizer_json,
                peak_stream_buffer_bytes: peak_buf,
            })
        }
    }
}

fn transcode_gguf_moe_layer_experts_q4(
    model: &GgufMmapModel,
    layer_idx: u16,
    experts_per_layer: u16,
    hidden_dim: u32,
    intermediate_dim: u32,
    target_quant: WeightQuantKind,
) -> Result<(Vec<(u32, Vec<u8>, u32)>, usize), GgufImportError> {
    let h = hidden_dim as usize;
    let i_dim = intermediate_dim as usize;
    let p = format!("blk.{layer_idx}");
    let mut out = Vec::with_capacity(experts_per_layer as usize);
    let mut peak = 0usize;

    // Support stacked 3D `blk.{l}.ffn_{gate,up,down}_exps.weight` OR per-expert `blk.{l}.ffn_{gate,up,down}.{e}.weight`.
    let stacked = (
        model.tensor_bytes(&format!("{p}.ffn_gate_exps.weight")),
        model.tensor_bytes(&format!("{p}.ffn_up_exps.weight")),
        model.tensor_bytes(&format!("{p}.ffn_down_exps.weight")),
    );

    if let (Some((tg, rg)), Some((tu, ru)), Some((td, rd))) = stacked {
        let gu_slice_bytes = (rg.len()) / (experts_per_layer as usize).max(1);
        let dn_slice_bytes = (rd.len()) / (experts_per_layer as usize).max(1);
        let direct = matches!(
            (tg.ggml_type, target_quant),
            (GgmlType::Iq4Xs, WeightQuantKind::Iq4Xs) | (GgmlType::Q4K, WeightQuantKind::Q4K)
        ) && tg.ggml_type == tu.ggml_type
            && tg.ggml_type == td.ggml_type;

        for e in 0..experts_per_layer {
            let eu = e as usize;
            let g_raw = &rg[eu * gu_slice_bytes..(eu + 1) * gu_slice_bytes];
            let u_raw = &ru[eu * gu_slice_bytes..(eu + 1) * gu_slice_bytes];
            let d_raw = &rd[eu * dn_slice_bytes..(eu + 1) * dn_slice_bytes];
            let (payload, crc) = if direct {
                pack_cold_expert_q4_ffn_prequantized(
                    hidden_dim,
                    intermediate_dim,
                    target_quant,
                    g_raw,
                    u_raw,
                    d_raw,
                )
                .map_err(GgufImportError::Transcode)?
            } else {
                let mut g_f32 = vec![0.0f32; i_dim * h];
                let mut u_f32 = vec![0.0f32; i_dim * h];
                let mut d_f32 = vec![0.0f32; h * i_dim];
                peak = peak.max((g_f32.len() + u_f32.len() + d_f32.len()) * 4);
                dequantize_gguf_matrix_to_f32(tg.ggml_type, g_raw, i_dim, h, &mut g_f32)?;
                dequantize_gguf_matrix_to_f32(tu.ggml_type, u_raw, i_dim, h, &mut u_f32)?;
                dequantize_gguf_matrix_to_f32(td.ggml_type, d_raw, h, i_dim, &mut d_f32)?;
                pack_cold_expert_q4_ffn(
                    hidden_dim,
                    intermediate_dim,
                    target_quant,
                    &g_f32,
                    &u_f32,
                    &d_f32,
                )
                .map_err(GgufImportError::Transcode)?
            };
            out.push((u32::from(e), payload, crc));
        }
        return Ok((out, peak));
    }

    for e in 0..experts_per_layer {
        let (tg, g_raw) = model
            .tensor_bytes(&format!("{p}.ffn_gate.{e}.weight"))
            .ok_or_else(|| {
                GgufImportError::Transcode(format!("missing MoE tensor '{p}.ffn_gate.{e}.weight'"))
            })?;
        let (tu, u_raw) = model
            .tensor_bytes(&format!("{p}.ffn_up.{e}.weight"))
            .ok_or_else(|| {
                GgufImportError::Transcode(format!("missing MoE tensor '{p}.ffn_up.{e}.weight'"))
            })?;
        let (td, d_raw) = model
            .tensor_bytes(&format!("{p}.ffn_down.{e}.weight"))
            .ok_or_else(|| {
                GgufImportError::Transcode(format!("missing MoE tensor '{p}.ffn_down.{e}.weight'"))
            })?;
        let direct = matches!(
            (tg.ggml_type, target_quant),
            (GgmlType::Iq4Xs, WeightQuantKind::Iq4Xs) | (GgmlType::Q4K, WeightQuantKind::Q4K)
        ) && tg.ggml_type == tu.ggml_type
            && tg.ggml_type == td.ggml_type;

        let (payload, crc) = if direct {
            pack_cold_expert_q4_ffn_prequantized(
                hidden_dim,
                intermediate_dim,
                target_quant,
                g_raw,
                u_raw,
                d_raw,
            )
            .map_err(GgufImportError::Transcode)?
        } else {
            let mut g_f32 = vec![0.0f32; i_dim * h];
            let mut u_f32 = vec![0.0f32; i_dim * h];
            let mut d_f32 = vec![0.0f32; h * i_dim];
            peak = peak.max((g_f32.len() + u_f32.len() + d_f32.len()) * 4);
            dequantize_gguf_matrix_to_f32(tg.ggml_type, g_raw, i_dim, h, &mut g_f32)?;
            dequantize_gguf_matrix_to_f32(tu.ggml_type, u_raw, i_dim, h, &mut u_f32)?;
            dequantize_gguf_matrix_to_f32(td.ggml_type, d_raw, h, i_dim, &mut d_f32)?;
            pack_cold_expert_q4_ffn(
                hidden_dim,
                intermediate_dim,
                target_quant,
                &g_f32,
                &u_f32,
                &d_f32,
            )
            .map_err(GgufImportError::Transcode)?
        };
        out.push((u32::from(e), payload, crc));
    }

    Ok((out, peak))
}

fn dequantize_gguf_matrix_to_f32(
    ggml_type: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    dst: &mut [f32],
) -> Result<(), GgufImportError> {
    let (be, bb) = ggml_type.block_geometry();
    let row_bytes = ((cols as u64) / be * bb) as usize;
    for r in 0..rows {
        dequantize_gguf_row_to_f32(
            ggml_type,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            cols,
            &mut dst[r * cols..(r + 1) * cols],
        )?;
    }
    Ok(())
}

fn build_sidecar_from_gguf(parsed: &GgufParsedHeader) -> ModelArchSidecar {
    let eos = parsed
        .get_meta_u64("tokenizer.ggml.eos_token_id")
        .unwrap_or(2) as u32;
    let has_qk_norm = parsed.get_tensor("blk.0.attn_q_norm.weight").is_some();
    ModelArchSidecar {
        model_type: parsed.summary.arch_family.as_str().to_owned(),
        spec: parsed.summary.arch_spec.clone(),
        has_q_gate_proj: false,
        has_qk_norm,
        tie_word_embeddings: parsed.get_tensor("output.weight").is_none(),
        eos_token_id: eos,
        qsa_indexer_heads: 4,
        qsa_indexer_head_dim: 16,
        virtual_moe_enabled: false,
        virtual_moe_experts: 0,
        virtual_moe_topk: 0,
    }
}

// ============================================================================
// Synthetic GGUF v2/v3 Fixture Writer (for Self-Verification & Integration Tests)
// ============================================================================

/// Specification for generating deterministic synthetic `.gguf` v2/v3 fixtures.
#[derive(Debug, Clone)]
pub struct SyntheticGgufSpec {
    pub version: u32,
    pub arch: String,
    pub name: String,
    pub num_layers: u16,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub num_heads: u16,
    pub num_kv_heads: u16,
    pub experts_per_layer: u16,
    pub active_top_k: u16,
    pub weight_type: GgmlType,
    pub include_tokenizer: bool,
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_gguf_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
    push_gguf_str(buf, val);
}

fn push_gguf_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&(GgufValueType::UInt32 as u32).to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_gguf_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&(GgufValueType::Float32 as u32).to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_gguf_kv_str_array(buf: &mut Vec<u8>, key: &str, vals: &[&str]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
    buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_gguf_str(buf, v);
    }
}

fn push_gguf_kv_i32_array(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
    buf.extend_from_slice(&(GgufValueType::Int32 as u32).to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn synth_matrix_bytes(rows: usize, cols: usize, ggml_type: GgmlType, seed: u64) -> Vec<u8> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut f32_vals = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        f32_vals.push((((s & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.15);
    }
    match ggml_type {
        GgmlType::Iq4Xs => {
            let row_b = q4_packed_row_bytes(cols, WeightQuantKind::Iq4Xs).unwrap();
            let mut out = vec![0u8; rows * row_b];
            q4_quantize_rows_into(&f32_vals, rows, cols, WeightQuantKind::Iq4Xs, &mut out).unwrap();
            out
        }
        GgmlType::Q4K => {
            let row_b = q4_packed_row_bytes(cols, WeightQuantKind::Q4K).unwrap();
            let mut out = vec![0u8; rows * row_b];
            q4_quantize_rows_into(&f32_vals, rows, cols, WeightQuantKind::Q4K, &mut out).unwrap();
            out
        }
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(rows * cols * 4);
            for v in f32_vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for v in f32_vals {
                let bits = daehan_core::f64_to_f16_clamped_bits(f64::from(v));
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        }
        GgmlType::Q8_0 => {
            let blocks = (rows * cols) / 32;
            let mut out = vec![0u8; blocks * 34];
            for b in 0..blocks {
                let src = &f32_vals[b * 32..(b + 1) * 32];
                let amax = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 127.0;
                let d_bits = daehan_core::f64_to_f16_clamped_bits(f64::from(d));
                let d_eff = f16_le_to_f32(d_bits.to_le_bytes());
                let blk = &mut out[b * 34..(b + 1) * 34];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                for k in 0..32 {
                    let q = if d_eff > 0.0 {
                        (src[k] / d_eff).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    blk[2 + k] = q as u8;
                }
            }
            out
        }
        GgmlType::Q4_0 => {
            let blocks = (rows * cols) / 32;
            let mut out = vec![0u8; blocks * 18];
            for b in 0..blocks {
                let src = &f32_vals[b * 32..(b + 1) * 32];
                let amax = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 7.0;
                let d_bits = daehan_core::f64_to_f16_clamped_bits(f64::from(d));
                let d_eff = f16_le_to_f32(d_bits.to_le_bytes());
                let blk = &mut out[b * 18..(b + 1) * 18];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..16 {
                    let q0 = if d_eff > 0.0 {
                        ((src[j] / d_eff).round() + 8.0).clamp(0.0, 15.0) as u8
                    } else {
                        8
                    };
                    let q1 = if d_eff > 0.0 {
                        ((src[16 + j] / d_eff).round() + 8.0).clamp(0.0, 15.0) as u8
                    } else {
                        8
                    };
                    blk[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
            out
        }
        GgmlType::Q4_1 => {
            let blocks = (rows * cols) / 32;
            let mut out = vec![0u8; blocks * 20];
            for b in 0..blocks {
                let src = &f32_vals[b * 32..(b + 1) * 32];
                let vmin = src.iter().copied().fold(f32::INFINITY, f32::min);
                let vmax = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let d = (vmax - vmin) / 15.0;
                let d_bits = daehan_core::f64_to_f16_clamped_bits(f64::from(d));
                let m_bits = daehan_core::f64_to_f16_clamped_bits(f64::from(vmin));
                let d_eff = f16_le_to_f32(d_bits.to_le_bytes());
                let m_eff = f16_le_to_f32(m_bits.to_le_bytes());
                let blk = &mut out[b * 20..(b + 1) * 20];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&m_bits.to_le_bytes());
                for j in 0..16 {
                    let q0 = if d_eff > 0.0 {
                        ((src[j] - m_eff) / d_eff).round().clamp(0.0, 15.0) as u8
                    } else {
                        0
                    };
                    let q1 = if d_eff > 0.0 {
                        ((src[16 + j] - m_eff) / d_eff).round().clamp(0.0, 15.0) as u8
                    } else {
                        0
                    };
                    blk[4 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
            }
            out
        }
        GgmlType::Q5_0 => {
            let blocks = (rows * cols) / 32;
            let mut out = vec![0u8; blocks * 22];
            for b in 0..blocks {
                let src = &f32_vals[b * 32..(b + 1) * 32];
                let amax = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 15.0;
                let d_bits = daehan_core::f64_to_f16_clamped_bits(f64::from(d));
                let d_eff = f16_le_to_f32(d_bits.to_le_bytes());
                let blk = &mut out[b * 22..(b + 1) * 22];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                let mut qh = 0u32;
                for j in 0..16 {
                    let q0 = if d_eff > 0.0 {
                        ((src[j] / d_eff).round() + 16.0).clamp(0.0, 31.0) as u8
                    } else {
                        16
                    };
                    let q1 = if d_eff > 0.0 {
                        ((src[16 + j] / d_eff).round() + 16.0).clamp(0.0, 31.0) as u8
                    } else {
                        16
                    };
                    if (q0 & 0x10) != 0 {
                        qh |= 1u32 << j;
                    }
                    if (q1 & 0x10) != 0 {
                        qh |= 1u32 << (j + 16);
                    }
                    blk[6 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
                blk[2..6].copy_from_slice(&qh.to_le_bytes());
            }
            out
        }
        GgmlType::Q5_1 => {
            let blocks = (rows * cols) / 32;
            let mut out = vec![0u8; blocks * 24];
            for b in 0..blocks {
                let src = &f32_vals[b * 32..(b + 1) * 32];
                let vmin = src.iter().copied().fold(f32::INFINITY, f32::min);
                let vmax = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let d = (vmax - vmin) / 31.0;
                let d_bits = daehan_core::f64_to_f16_clamped_bits(f64::from(d));
                let m_bits = daehan_core::f64_to_f16_clamped_bits(f64::from(vmin));
                let d_eff = f16_le_to_f32(d_bits.to_le_bytes());
                let m_eff = f16_le_to_f32(m_bits.to_le_bytes());
                let blk = &mut out[b * 24..(b + 1) * 24];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&m_bits.to_le_bytes());
                let mut qh = 0u32;
                for j in 0..16 {
                    let q0 = if d_eff > 0.0 {
                        ((src[j] - m_eff) / d_eff).round().clamp(0.0, 31.0) as u8
                    } else {
                        0
                    };
                    let q1 = if d_eff > 0.0 {
                        ((src[16 + j] - m_eff) / d_eff).round().clamp(0.0, 31.0) as u8
                    } else {
                        0
                    };
                    if (q0 & 0x10) != 0 {
                        qh |= 1u32 << j;
                    }
                    if (q1 & 0x10) != 0 {
                        qh |= 1u32 << (j + 16);
                    }
                    blk[8 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
                blk[4..8].copy_from_slice(&qh.to_le_bytes());
            }
            out
        }
        GgmlType::Q5K => {
            // Deterministic valid Q5_K block payload (176 B / 256 w) matching ggml block_q5_K.
            let blocks = (rows * cols) / 256;
            let mut out = vec![0u8; blocks * 176];
            for b in 0..blocks {
                let src = &f32_vals[b * 256..(b + 1) * 256];
                let blk = &mut out[b * 176..(b + 1) * 176];
                let mut sub_scales = [0.0f32; 8];
                let mut sub_mins = [0.0f32; 8];
                let mut max_s = 0.0f32;
                let mut max_m = 0.0f32;
                for ib in 0..8 {
                    let seg = &src[ib * 32..(ib + 1) * 32];
                    let w_min = seg.iter().copied().fold(0.0f32, f32::min);
                    let w_max = seg.iter().copied().fold(0.0f32, f32::max);
                    sub_scales[ib] = (w_max - w_min) / 31.0;
                    sub_mins[ib] = -w_min;
                    max_s = max_s.max(sub_scales[ib]);
                    max_m = max_m.max(sub_mins[ib]);
                }
                let d_bits = if max_s > 0.0 {
                    daehan_core::f64_to_f16_clamped_bits(f64::from(max_s) / 63.0)
                } else {
                    0
                };
                let dm_bits = if max_m > 0.0 {
                    daehan_core::f64_to_f16_clamped_bits(f64::from(max_m) / 63.0)
                } else {
                    0
                };
                let d_eff = f16_le_to_f32(d_bits.to_le_bytes());
                let dm_eff = f16_le_to_f32(dm_bits.to_le_bytes());
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                let mut sc = [0u8; 8];
                let mut m = [0u8; 8];
                for ib in 0..8 {
                    sc[ib] = if d_eff > 0.0 {
                        (sub_scales[ib] / d_eff).round().clamp(0.0, 63.0) as u8
                    } else {
                        0
                    };
                    m[ib] = if dm_eff > 0.0 {
                        (sub_mins[ib] / dm_eff).round().clamp(0.0, 63.0) as u8
                    } else {
                        0
                    };
                }
                for j in 0..4 {
                    blk[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
                    blk[4 + j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
                    blk[4 + j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
                }
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let u1 = 1u8 << (2 * chunk);
                    let u2 = 1u8 << (2 * chunk + 1);
                    let d1 = d_eff * f32::from(sc[is]);
                    let m1 = dm_eff * f32::from(m[is]);
                    let d2 = d_eff * f32::from(sc[is + 1]);
                    let m2 = dm_eff * f32::from(m[is + 1]);
                    for l in 0..32 {
                        let q0 = if d1 > 0.0 {
                            ((src[chunk * 64 + l] + m1) / d1).round().clamp(0.0, 31.0) as u8
                        } else {
                            0
                        };
                        let q1 = if d2 > 0.0 {
                            ((src[chunk * 64 + 32 + l] + m2) / d2).round().clamp(0.0, 31.0) as u8
                        } else {
                            0
                        };
                        if (q0 & 0x10) != 0 {
                            blk[16 + l] |= u1;
                        }
                        if (q1 & 0x10) != 0 {
                            blk[16 + l] |= u2;
                        }
                        blk[48 + chunk * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    }
                }
            }
            out
        }
        GgmlType::Q6K => {
            // Deterministic valid Q6_K block payload (210 B / 256 w) with d = 0.015625 (0x2200).
            let blocks = (rows * cols) / 256;
            let mut out = vec![0u8; blocks * 210];
            for b in 0..blocks {
                let blk = &mut out[b * 210..(b + 1) * 210];
                for i in 0..128 {
                    blk[i] = ((b + i * 7) & 0xFF) as u8;
                }
                for i in 0..16 {
                    blk[192 + i] = 1u8;
                }
                blk[208..210].copy_from_slice(&0x2200u16.to_le_bytes());
            }
            out
        }
        _ => {
            let (be, bb) = ggml_type.block_geometry();
            let bytes = ((rows * cols) as u64 / be * bb) as usize;
            vec![0u8; bytes]
        }
    }
}

/// Build an in-memory deterministic `.gguf` v2/v3 file image matching `spec` (for tests and integration fixtures).
pub fn build_synthetic_gguf_bytes(spec: &SyntheticGgufSpec) -> Vec<u8> {
    assert!(spec.version == GGUF_VERSION_V2 || spec.version == GGUF_VERSION_V3);
    let h = spec.hidden_dim as usize;
    let i_dim = spec.intermediate_dim as usize;
    let is_moe = spec.experts_per_layer > 0;
    let is_mla = spec.arch.eq_ignore_ascii_case("deepseek2");

    // Minimal GPT-2 byte-level vocab covering printable ASCII + special BOS/EOS tokens (260 tokens).
    let byte_map = daehan_core::build_byte_to_unicode();
    let mut vocab_owned: Vec<String> = Vec::with_capacity(262);
    for &ch in &byte_map {
        vocab_owned.push(ch.to_string());
    }
    vocab_owned.push("<|bos|>".to_owned());
    vocab_owned.push("<|eos|>".to_owned());
    vocab_owned.push("hi".to_owned());
    vocab_owned.push("daehan".to_owned());
    let vocab_refs: Vec<&str> = vocab_owned.iter().map(String::as_str).collect();
    let vocab_size = vocab_owned.len() as u32;
    let mut tok_types = vec![1i32; vocab_owned.len()];
    tok_types[256] = 3;
    tok_types[257] = 3;
    let merges = ["h i"];

    let mut kv_buf = Vec::new();
    let mut kv_count = 0u64;

    push_gguf_kv_str(&mut kv_buf, "general.architecture", &spec.arch);
    kv_count += 1;
    push_gguf_kv_str(&mut kv_buf, "general.name", &spec.name);
    kv_count += 1;
    push_gguf_kv_u32(&mut kv_buf, "general.alignment", GGUF_DEFAULT_ALIGNMENT as u32);
    kv_count += 1;
    push_gguf_kv_u32(
        &mut kv_buf,
        &format!("{}.block_count", spec.arch),
        u32::from(spec.num_layers),
    );
    kv_count += 1;
    push_gguf_kv_u32(
        &mut kv_buf,
        &format!("{}.embedding_length", spec.arch),
        spec.hidden_dim,
    );
    kv_count += 1;
    push_gguf_kv_u32(
        &mut kv_buf,
        &format!("{}.feed_forward_length", spec.arch),
        spec.intermediate_dim,
    );
    kv_count += 1;
    push_gguf_kv_u32(
        &mut kv_buf,
        &format!("{}.attention.head_count", spec.arch),
        u32::from(spec.num_heads),
    );
    kv_count += 1;
    push_gguf_kv_u32(
        &mut kv_buf,
        &format!("{}.attention.head_count_kv", spec.arch),
        u32::from(spec.num_kv_heads),
    );
    kv_count += 1;
    push_gguf_kv_u32(&mut kv_buf, &format!("{}.vocab_size", spec.arch), vocab_size);
    kv_count += 1;
    push_gguf_kv_f32(&mut kv_buf, &format!("{}.rope.freq_base", spec.arch), 10_000.0);
    kv_count += 1;
    push_gguf_kv_f32(
        &mut kv_buf,
        &format!("{}.attention.layer_norm_rms_epsilon", spec.arch),
        1e-6,
    );
    kv_count += 1;
    if is_moe {
        push_gguf_kv_u32(
            &mut kv_buf,
            &format!("{}.expert_count", spec.arch),
            u32::from(spec.experts_per_layer),
        );
        kv_count += 1;
        push_gguf_kv_u32(
            &mut kv_buf,
            &format!("{}.expert_used_count", spec.arch),
            u32::from(spec.active_top_k),
        );
        kv_count += 1;
        push_gguf_kv_u32(
            &mut kv_buf,
            &format!("{}.expert_feed_forward_length", spec.arch),
            spec.intermediate_dim,
        );
        kv_count += 1;
    }
    if spec.include_tokenizer {
        push_gguf_kv_str(&mut kv_buf, "tokenizer.ggml.model", "gpt2");
        kv_count += 1;
        push_gguf_kv_u32(&mut kv_buf, "tokenizer.ggml.bos_token_id", 256);
        kv_count += 1;
        push_gguf_kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", 257);
        kv_count += 1;
        push_gguf_kv_str_array(&mut kv_buf, "tokenizer.ggml.tokens", &vocab_refs);
        kv_count += 1;
        push_gguf_kv_i32_array(&mut kv_buf, "tokenizer.ggml.token_type", &tok_types);
        kv_count += 1;
        push_gguf_kv_str_array(&mut kv_buf, "tokenizer.ggml.merges", &merges);
        kv_count += 1;
    }

    // Assemble tensors (name, dims, ggml_type, payload)
    let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    let norm_ones = |len: usize| -> Vec<u8> {
        let mut b = Vec::with_capacity(len * 4);
        for _ in 0..len {
            b.extend_from_slice(&1.0f32.to_le_bytes());
        }
        b
    };

    tensors.push((
        "token_embd.weight".to_owned(),
        vec![h as u64, u64::from(vocab_size)],
        GgmlType::F16,
        synth_matrix_bytes(vocab_size as usize, h, GgmlType::F16, 1001),
    ));
    tensors.push((
        "output_norm.weight".to_owned(),
        vec![h as u64],
        GgmlType::F32,
        norm_ones(h),
    ));
    tensors.push((
        "output.weight".to_owned(),
        vec![h as u64, u64::from(vocab_size)],
        spec.weight_type,
        synth_matrix_bytes(vocab_size as usize, h, spec.weight_type, 1002),
    ));

    for l in 0..spec.num_layers {
        let lp = format!("blk.{l}");
        let seed_base = 2000 + u64::from(l) * 100;
        tensors.push((format!("{lp}.attn_norm.weight"), vec![h as u64], GgmlType::F32, norm_ones(h)));
        tensors.push((format!("{lp}.ffn_norm.weight"), vec![h as u64], GgmlType::F32, norm_ones(h)));

        if is_mla {
            let latent = h;
            tensors.push((
                format!("{lp}.attn_q_a.weight"),
                vec![h as u64, latent as u64],
                spec.weight_type,
                synth_matrix_bytes(latent, h, spec.weight_type, seed_base + 1),
            ));
            tensors.push((
                format!("{lp}.attn_q_a_norm.weight"),
                vec![latent as u64],
                GgmlType::F32,
                norm_ones(latent),
            ));
            tensors.push((
                format!("{lp}.attn_q_b.weight"),
                vec![latent as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, latent, spec.weight_type, seed_base + 2),
            ));
            tensors.push((
                format!("{lp}.attn_kv_a_mqa.weight"),
                vec![h as u64, latent as u64],
                spec.weight_type,
                synth_matrix_bytes(latent, h, spec.weight_type, seed_base + 3),
            ));
            tensors.push((
                format!("{lp}.attn_kv_a_norm.weight"),
                vec![latent as u64],
                GgmlType::F32,
                norm_ones(latent),
            ));
            tensors.push((
                format!("{lp}.attn_kv_b.weight"),
                vec![latent as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, latent, spec.weight_type, seed_base + 4),
            ));
            tensors.push((
                format!("{lp}.attn_output.weight"),
                vec![h as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, h, spec.weight_type, seed_base + 5),
            ));
        } else {
            tensors.push((
                format!("{lp}.attn_q.weight"),
                vec![h as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, h, spec.weight_type, seed_base + 1),
            ));
            tensors.push((
                format!("{lp}.attn_k.weight"),
                vec![h as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, h, spec.weight_type, seed_base + 2),
            ));
            tensors.push((
                format!("{lp}.attn_v.weight"),
                vec![h as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, h, spec.weight_type, seed_base + 3),
            ));
            tensors.push((
                format!("{lp}.attn_output.weight"),
                vec![h as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, h, spec.weight_type, seed_base + 4),
            ));
        }

        if is_moe {
            tensors.push((
                format!("{lp}.ffn_gate_inp.weight"),
                vec![h as u64, u64::from(spec.experts_per_layer)],
                GgmlType::F32,
                synth_matrix_bytes(spec.experts_per_layer as usize, h, GgmlType::F32, seed_base + 10),
            ));
            for e in 0..spec.experts_per_layer {
                let eseed = seed_base + 20 + u64::from(e) * 7;
                tensors.push((
                    format!("{lp}.ffn_gate.{e}.weight"),
                    vec![h as u64, i_dim as u64],
                    spec.weight_type,
                    synth_matrix_bytes(i_dim, h, spec.weight_type, eseed + 1),
                ));
                tensors.push((
                    format!("{lp}.ffn_up.{e}.weight"),
                    vec![h as u64, i_dim as u64],
                    spec.weight_type,
                    synth_matrix_bytes(i_dim, h, spec.weight_type, eseed + 2),
                ));
                tensors.push((
                    format!("{lp}.ffn_down.{e}.weight"),
                    vec![i_dim as u64, h as u64],
                    spec.weight_type,
                    synth_matrix_bytes(h, i_dim, spec.weight_type, eseed + 3),
                ));
            }
        } else {
            tensors.push((
                format!("{lp}.ffn_gate.weight"),
                vec![h as u64, i_dim as u64],
                spec.weight_type,
                synth_matrix_bytes(i_dim, h, spec.weight_type, seed_base + 11),
            ));
            tensors.push((
                format!("{lp}.ffn_up.weight"),
                vec![h as u64, i_dim as u64],
                spec.weight_type,
                synth_matrix_bytes(i_dim, h, spec.weight_type, seed_base + 12),
            ));
            tensors.push((
                format!("{lp}.ffn_down.weight"),
                vec![i_dim as u64, h as u64],
                spec.weight_type,
                synth_matrix_bytes(h, i_dim, spec.weight_type, seed_base + 13),
            ));
        }
    }

    // Lay out aligned tensor data offsets.
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut data_cursor = 0u64;
    for (_, _, _, payload) in &tensors {
        data_cursor = align_up_u64(data_cursor, GGUF_DEFAULT_ALIGNMENT).unwrap();
        rel_offsets.push(data_cursor);
        data_cursor += payload.len() as u64;
    }

    let mut out = Vec::new();
    out.extend_from_slice(&daehan_contract::GGUF_MAGIC);
    out.extend_from_slice(&spec.version.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out.extend_from_slice(&kv_buf);

    for ((name, dims, gtype, _), rel_off) in tensors.iter().zip(rel_offsets.iter()) {
        push_gguf_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&gtype.as_u32().to_le_bytes());
        out.extend_from_slice(&rel_off.to_le_bytes());
    }

    let aligned_header = align_up_u64(out.len() as u64, GGUF_DEFAULT_ALIGNMENT).unwrap() as usize;
    out.resize(aligned_header, 0);
    let data_base = out.len();
    for ((_, _, _, payload), &rel_off) in tensors.iter().zip(rel_offsets.iter()) {
        let target_start = data_base + (rel_off as usize);
        if out.len() < target_start {
            out.resize(target_start, 0);
        }
        out.extend_from_slice(payload);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use crate::cold_pool::ColdExpertWorkerPool;
    use crate::slab_store::EpochSlabStore;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::current_dir()
            .unwrap()
            .join(".tmp")
            .join(format!("gguf_test_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_parse_gguf_v2_and_v3_all_arch_families_and_tokenizer_synthesis() {
        let families = [
            ("llama", GgufArchFamily::Llama, 0u16, 0u16),
            ("qwen2", GgufArchFamily::Qwen2, 0, 0),
            ("qwen2moe", GgufArchFamily::Qwen2Moe, 4, 2),
            ("qwen3", GgufArchFamily::Qwen3, 0, 0),
            ("qwen3moe", GgufArchFamily::Qwen3Moe, 4, 2),
            ("qwen4moe", GgufArchFamily::Qwen4Moe, 4, 2),
            ("gemma2", GgufArchFamily::Gemma2, 0, 0),
            ("gemma3", GgufArchFamily::Gemma3, 0, 0),
            ("mistral", GgufArchFamily::Mistral, 0, 0),
            ("deepseek2", GgufArchFamily::DeepSeek2, 4, 2),
            ("phi3", GgufArchFamily::Phi3, 0, 0),
            ("mixtral", GgufArchFamily::Mistral, 4, 2),
            ("command-r", GgufArchFamily::Llama, 0, 0),
        ];

        for (idx, &(arch, expected_family, n_exp, top_k)) in families.iter().enumerate() {
            let version = if idx % 2 == 0 {
                GGUF_VERSION_V3
            } else {
                GGUF_VERSION_V2
            };
            let spec = SyntheticGgufSpec {
                version,
                arch: arch.to_owned(),
                name: format!("synth-{arch}"),
                num_layers: 1,
                hidden_dim: 256,
                intermediate_dim: 256,
                num_heads: 4,
                num_kv_heads: 4,
                experts_per_layer: n_exp,
                active_top_k: top_k,
                weight_type: if idx % 2 == 0 {
                    GgmlType::Iq4Xs
                } else {
                    GgmlType::Q4K
                },
                include_tokenizer: true,
            };
            let raw = build_synthetic_gguf_bytes(&spec);
            let parsed = parse_gguf_header(&raw).expect("parse synthetic GGUF");
            assert_eq!(parsed.summary.gguf_version, version);
            assert_eq!(parsed.summary.arch_family, expected_family);
            assert!(parsed.summary.direct_mmap_compatible);
            assert_eq!(parsed.summary.embedded_tokenizer_vocab_size, 260);
            if expected_family == GgufArchFamily::DeepSeek2 {
                assert_eq!(parsed.summary.arch_spec.layer_attention[0], AttentionKind::Mla);
            }
            if n_exp > 0 {
                assert_eq!(parsed.summary.arch_spec.ffn_kind, FfnKind::SparseMoe);
                assert_eq!(parsed.summary.arch_spec.experts_per_layer, n_exp);
            }

            // Synthesize TokenizerCodec from embedded GGUF tokenizer.ggml.* and verify encode/decode!
            let codec = synthesize_tokenizer_codec_from_gguf(&parsed)
                .expect("synthesize TokenizerCodec");
            let ids = codec.encode("hi daehan");
            assert!(!ids.is_empty());
            let decoded = codec.decode(&ids).expect("decode roundtrip");
            assert_eq!(decoded, "hi daehan");
        }
    }

    #[test]
    fn test_gguf_parser_fail_closed_bounds_and_malformed_inputs() {
        // 1. Truncated / bad magic / unsupported version
        assert!(matches!(
            parse_gguf_header(b"GGU"),
            Err(GgufImportError::Contract(GgufContractError::TruncatedPreamble { .. }))
        ));
        let mut bad_magic = [0u8; 24];
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert!(matches!(
            parse_gguf_header(&bad_magic),
            Err(GgufImportError::Contract(GgufContractError::InvalidMagic))
        ));

        let mut bad_ver = [0u8; 24];
        bad_ver[0..4].copy_from_slice(b"GGUF");
        bad_ver[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            parse_gguf_header(&bad_ver),
            Err(GgufImportError::Contract(GgufContractError::UnsupportedVersion(4)))
        ));

        // 2. tensor_count exceeding 65,536
        let mut huge_t = [0u8; 24];
        huge_t[0..4].copy_from_slice(b"GGUF");
        huge_t[4..8].copy_from_slice(&3u32.to_le_bytes());
        huge_t[8..16].copy_from_slice(&(daehan_contract::GGUF_MAX_TENSOR_COUNT + 1).to_le_bytes());
        assert!(matches!(
            parse_gguf_header(&huge_t),
            Err(GgufImportError::Contract(GgufContractError::TensorCountExceedsCeiling { .. }))
        ));

        // 3. Truncated tensor data section MUST fail closed with TensorBoundsViolation.
        let spec = SyntheticGgufSpec {
            version: GGUF_VERSION_V3,
            arch: "llama".to_owned(),
            name: "trunc-test".to_owned(),
            num_layers: 1,
            hidden_dim: 256,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 4,
            experts_per_layer: 0,
            active_top_k: 0,
            weight_type: GgmlType::Iq4Xs,
            include_tokenizer: false,
        };
        let mut valid = build_synthetic_gguf_bytes(&spec);
        valid.truncate(valid.len() - 64);
        assert!(matches!(
            parse_gguf_header(&valid),
            Err(GgufImportError::TensorBoundsViolation { .. })
        ));
    }

    #[test]
    fn test_gguf_mmap_zero_copy_and_q6k_rejection_plus_native_w4_transcode_and_cold_pool() {
        let dir = temp_dir("mmap_and_native");

        // 1. IQ4_XS MoE GGUF -> `--mode mmap` zero-copy succeeds with 0 copied weight bytes.
        let moe_spec = SyntheticGgufSpec {
            version: GGUF_VERSION_V3,
            arch: "qwen3moe".to_owned(),
            name: "qwen3moe-iq4xs-test".to_owned(),
            num_layers: 1,
            hidden_dim: 256,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 4,
            experts_per_layer: 4,
            active_top_k: 2,
            weight_type: GgmlType::Iq4Xs,
            include_tokenizer: true,
        };
        let gguf_iq4_path = dir.join("qwen3moe_iq4xs.gguf");
        fs::write(&gguf_iq4_path, build_synthetic_gguf_bytes(&moe_spec)).unwrap();

        let mmap_out = dir.join("out_mmap");
        let mmap_rep = import_gguf_model(
            &gguf_iq4_path,
            &mmap_out,
            GgufImportOptions {
                mode: GgufImportMode::Mmap,
                ..Default::default()
            },
        )
        .expect("IQ4_XS --mode mmap import ok");
        assert_eq!(mmap_rep.source_format, ModelSourceFormat::GgufMmapQ4);
        assert_eq!(mmap_rep.copied_weight_bytes, 0);
        assert!(mmap_rep.synthesized_tokenizer_json);
        assert!(mmap_out.join("model_arch.json").is_file());
        assert!(mmap_out.join("tokenizer.json").is_file());

        // Direct zero-copy ReadOnlyFileMmap tensor lookup
        let mm = GgufMmapModel::open_checked(&gguf_iq4_path).expect("open_checked ok");
        let (tmeta, tbytes) = mm.tensor_bytes("blk.0.ffn_gate.0.weight").expect("tensor present");
        assert_eq!(tmeta.ggml_type, GgmlType::Iq4Xs);
        assert_eq!(tbytes.len(), 256 * IQ4_XS_SUPERBLOCK_BYTES);
        drop(mm);

        // 2. Q6_K GGUF MUST be rejected by `--mode mmap`, and cleanly transcoded by `--mode native` into IQ4_XS!
        let q6k_spec = SyntheticGgufSpec {
            weight_type: GgmlType::Q6K,
            name: "qwen3moe-q6k-test".to_owned(),
            ..moe_spec.clone()
        };
        let gguf_q6k_path = dir.join("qwen3moe_q6k.gguf");
        fs::write(&gguf_q6k_path, build_synthetic_gguf_bytes(&q6k_spec)).unwrap();

        assert!(matches!(
            import_gguf_model(
                &gguf_q6k_path,
                &dir.join("out_q6k_mmap"),
                GgufImportOptions {
                    mode: GgufImportMode::Mmap,
                    ..Default::default()
                },
            ),
            Err(GgufImportError::IncompatibleMmapQuant {
                ggml_type: GgmlType::Q6K,
                ..
            })
        ));

        // `--mode native` bounded streaming transcode into DHHOT002 v3 W4 + DHSLAB02 Q4FF (`0` VQ165, `0` Q6_K)!
        let native_out = dir.join("out_native_iq4xs");
        let nat_rep = import_gguf_model(
            &gguf_q6k_path,
            &native_out,
            GgufImportOptions {
                mode: GgufImportMode::Native,
                target_quant: WeightQuantKind::Iq4Xs,
                max_stream_ram_bytes: 16 * 1024 * 1024,
                model_id: Some("qwen3moe-native-w4".to_owned()),
                ..Default::default()
            },
        )
        .expect("Q6_K -> native IQ4_XS transcode ok");
        assert_eq!(nat_rep.source_format, ModelSourceFormat::DhHotV3W4);
        assert!(nat_rep.hot_file_bytes.unwrap() > 0);
        assert!(nat_rep.slab_file_bytes.unwrap() > 0);
        assert!(nat_rep.peak_stream_buffer_bytes <= MAX_GGUF_STREAM_RAM_BYTES);
        assert!(nat_rep.synthesized_tokenizer_json);

        // Load transcoded DHSLAB02 Q4FF experts into ColdExpertWorkerPool and verify 1-worker == 4-worker Q24.40 parity!
        let slab_gen =
            LoadedSuperSlabGeneration::from_file(&native_out.join("model.daehan-slab"))
                .expect("load transcoded DHSLAB02");
        let store = Arc::new(EpochSlabStore::new(slab_gen, 8));
        let pool1 = ColdExpertWorkerPool::new(Arc::clone(&store), 256, 256, 1).unwrap();
        let pool4 = ColdExpertWorkerPool::new(Arc::clone(&store), 256, 256, 4).unwrap();

        let act0: Vec<i8> = (0..256).map(|i| (i as i32 * 11 - 120) as i8).collect();
        let act1: Vec<i8> = (0..256).map(|i| (i as i32 * 7 - 80) as i8).collect();
        let sel0: [(u32, f32); 2] = [(0, 0.6), (2, 0.4)];
        let sel1: [(u32, f32); 2] = [(1, 0.5), (2, 0.5)];
        let mut q1_0 = vec![0i64; 256];
        let mut q1_1 = vec![0i64; 256];
        let mut q4_0 = vec![0i64; 256];
        let mut q4_1 = vec![0i64; 256];

        pool1
            .eval_layer_cold_experts_union_batch_q24_40_into(
                0,
                2,
                &[&sel0[..], &sel1[..]],
                &[&act0[..], &act1[..]],
                &[0.025, 0.03125],
                &mut [&mut q1_0[..], &mut q1_1[..]],
            )
            .expect("1-worker union Q4FF eval");
        pool4
            .eval_layer_cold_experts_union_batch_q24_40_into(
                0,
                2,
                &[&sel0[..], &sel1[..]],
                &[&act0[..], &act1[..]],
                &[0.025, 0.03125],
                &mut [&mut q4_0[..], &mut q4_1[..]],
            )
            .expect("4-worker union Q4FF eval");

        assert_eq!(q4_0, q1_0, "Q4FF 4-worker vs 1-worker token 0 Q24.40 parity");
        assert_eq!(q4_1, q1_1, "Q4FF 4-worker vs 1-worker token 1 Q24.40 parity");
        assert!(q4_0.iter().any(|&v| v != 0));

        // 3. DeepSeek2 MLA + Q4_K native transcode test
        let ds_spec = SyntheticGgufSpec {
            version: GGUF_VERSION_V3,
            arch: "deepseek2".to_owned(),
            name: "deepseek2-mla-q4k".to_owned(),
            num_layers: 1,
            hidden_dim: 256,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 4,
            experts_per_layer: 4,
            active_top_k: 2,
            weight_type: GgmlType::Q4K,
            include_tokenizer: true,
        };
        let ds_path = dir.join("deepseek2_q4k.gguf");
        fs::write(&ds_path, build_synthetic_gguf_bytes(&ds_spec)).unwrap();
        let ds_rep = import_gguf_model(
            &ds_path,
            &dir.join("out_deepseek2_q4k"),
            GgufImportOptions {
                mode: GgufImportMode::Native,
                target_quant: WeightQuantKind::Q4K,
                ..Default::default()
            },
        )
        .expect("DeepSeek2 MLA Q4_K native transcode ok");
        assert_eq!(ds_rep.summary.arch_family, GgufArchFamily::DeepSeek2);
        assert_eq!(ds_rep.summary.arch_spec.layer_attention[0], AttentionKind::Mla);
        assert!(ds_rep.hot_file_bytes.unwrap() > 0);
        assert!(ds_rep.slab_file_bytes.unwrap() > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_gguf_rope_deinterleave_bijection_partial_tail_and_all_write_branches() {
        // 1. Architecture classification: only Llama and Mistral use interleaved NORM RoPE in GGUF.
        assert!(gguf_uses_interleaved_rope(GgufArchFamily::Llama));
        assert!(gguf_uses_interleaved_rope(GgufArchFamily::Mistral));
        for neox_arch in [
            GgufArchFamily::Qwen2,
            GgufArchFamily::Qwen2Moe,
            GgufArchFamily::Qwen3,
            GgufArchFamily::Qwen3Moe,
            GgufArchFamily::Qwen4Moe,
            GgufArchFamily::Gemma2,
            GgufArchFamily::Gemma3,
            GgufArchFamily::DeepSeek2,
            GgufArchFamily::Phi3,
        ] {
            assert!(!gguf_uses_interleaved_rope(neox_arch), "{neox_arch:?} must stay NeoX");
        }

        // 2. Interleaved [r0, r2, r1, r3] -> NeoX [r0, r1, r2, r3] across 2 heads.
        let interleaved = ["r0", "r2", "r1", "r3", "h1_r0", "h1_r2", "h1_r1", "h1_r3"];
        let neox: Vec<&str> = (0..8)
            .map(|dst| interleaved[gguf_norm_to_neox_src_row(dst, 4, 4)])
            .collect();
        assert_eq!(neox, vec!["r0", "r1", "r2", "r3", "h1_r0", "h1_r1", "h1_r2", "h1_r3"]);

        // 3. Partial RoPE tail (head_dim=6, rotary_dim=4): unrotated tail dims 4,5 & 10,11 unchanged.
        let partial_in = [0, 2, 1, 3, 4, 5, 6, 8, 7, 9, 10, 11];
        let partial_out: Vec<usize> = (0..12)
            .map(|dst| partial_in[gguf_norm_to_neox_src_row(dst, 6, 4)])
            .collect();
        assert_eq!(partial_out, (0..12).collect::<Vec<_>>());

        // 4. Bijection check across realistic head_dim/rotary_dim geometries (including head_dim=0 guard).
        assert_eq!(gguf_norm_to_neox_src_row(7, 0, 0), 7);
        for (rows, hd, rd) in [(256, 64, 64), (192, 64, 32), (128, 32, 16)] {
            let mut seen = vec![false; rows];
            for dst in 0..rows {
                let src = gguf_norm_to_neox_src_row(dst, hd, rd);
                assert!(src < rows && !seen[src], "duplicate or OOB src={src}");
                seen[src] = true;
            }
            assert!(seen.into_iter().all(|v| v));
        }

        // 5. Exercise all 3 NativeHotV3W4Writer::stream_matrix_from_gguf branches + fail-closed checks.
        let dir = temp_dir("rope_deinterleave_branches");
        let cols = 256usize;
        let rows = 8usize;
        let hd = 4usize;
        let rd = 4usize;

        // Build row-tagged F32 matrix where source row i has value (i as f32 + 1.0) in col 0.
        let mut f32_raw = vec![0u8; rows * cols * 4];
        for r in 0..rows {
            let v = (r as f32 + 1.0).to_le_bytes();
            f32_raw[r * cols * 4..r * cols * 4 + 4].copy_from_slice(&v);
        }
        let f32_t = GgufTensorSummary {
            name: "blk.0.attn_q.weight".to_owned(),
            dimensions: vec![cols as u64, rows as u64],
            ggml_type: GgmlType::F32,
            rel_offset: 0,
            byte_len: f32_raw.len() as u64,
        };

        // Quantize the exact same matrix to IQ4_XS for branch 1 (direct_copy).
        let row_b = q4_packed_row_bytes(cols, WeightQuantKind::Iq4Xs).unwrap();
        let mut f32_vals = vec![0.0f32; rows * cols];
        for r in 0..rows {
            f32_vals[r * cols] = r as f32 + 1.0;
        }
        let mut iq4_raw = vec![0u8; rows * row_b];
        q4_quantize_rows_into(&f32_vals, rows, cols, WeightQuantKind::Iq4Xs, &mut iq4_raw).unwrap();
        let iq4_t = GgufTensorSummary {
            name: "blk.0.attn_k.weight".to_owned(),
            dimensions: vec![cols as u64, rows as u64],
            ggml_type: GgmlType::Iq4Xs,
            rel_offset: 0,
            byte_len: iq4_raw.len() as u64,
        };

        let hot_path = dir.join("rope_branches.daehan-hot");
        let mut writer = NativeHotV3W4Writer::create(&hot_path, 8).unwrap();
        // Fail-closed geometry rejections before indexing:
        for bad in [(0, 4), (4, 6), (4, 3), (6, 4)] {
            assert!(writer
                .stream_matrix_from_gguf(
                    0,
                    HotTensorRoleV3::Base(HotTensorRole::GqaQProj).as_u16(),
                    0,
                    &f32_t,
                    &f32_raw,
                    WeightQuantKind::Iq4Xs,
                    false,
                    1024 * 1024,
                    Some(bad),
                )
                .is_err());
        }
        // Branch 1: direct_copy (IQ4_XS -> IQ4_XS)
        writer
            .stream_matrix_from_gguf(
                0,
                HotTensorRoleV3::Base(HotTensorRole::GqaKProj).as_u16(),
                0,
                &iq4_t,
                &iq4_raw,
                WeightQuantKind::Iq4Xs,
                false,
                1024 * 1024,
                Some((hd, rd)),
            )
            .unwrap();
        // Branch 2: chunked W4 transcode (F32 -> IQ4_XS)
        writer
            .stream_matrix_from_gguf(
                0,
                HotTensorRoleV3::Base(HotTensorRole::GqaQProj).as_u16(),
                0,
                &f32_t,
                &f32_raw,
                WeightQuantKind::Iq4Xs,
                false,
                1024 * 1024,
                Some((hd, rd)),
            )
            .unwrap();
        // Branch 3: I8RowScale (force_i8 = true)
        writer
            .stream_matrix_from_gguf(
                1,
                HotTensorRoleV3::Base(HotTensorRole::GqaQProj).as_u16(),
                0,
                &f32_t,
                &f32_raw,
                WeightQuantKind::Iq4Xs,
                true,
                1024 * 1024,
                Some((hd, rd)),
            )
            .unwrap();

        let descs = writer.descriptors.clone();
        let hdr = HotWeightsHeader::new(
            260, 2, 1, 256, 256, 2, 2, 4, 4, 0, 0, 0, 0, 0, 0, 10_000.0, 1, 0,
        )
        .with_abi_version_v3();
        writer.finish(hdr).unwrap();

        let file_bytes = fs::read(&hot_path).unwrap();
        // Verify CRC and exact row order [0, 2, 1, 3, 4, 6, 5, 7] for all 3 branches!
        let expected_src = [0usize, 2, 1, 3, 4, 6, 5, 7];

        // Branch 1 (direct_copy): exact byte match per row + CRC check.
        let d0 = &descs[0];
        let s0 = &file_bytes[d0.data_offset as usize..(d0.data_offset + d0.data_len) as usize];
        assert_eq!(compute_hot_tensor_payload_crc32c(s0, &[]), d0.payload_crc32c);
        for (dst_r, &src_r) in expected_src.iter().enumerate() {
            assert_eq!(
                &s0[dst_r * row_b..(dst_r + 1) * row_b],
                &iq4_raw[src_r * row_b..(src_r + 1) * row_b]
            );
        }

        // Branch 2 (chunked W4 transcode): identical de-interleaved payload as Branch 1.
        let d1 = &descs[1];
        let s1 = &file_bytes[d1.data_offset as usize..(d1.data_offset + d1.data_len) as usize];
        assert_eq!(compute_hot_tensor_payload_crc32c(s1, &[]), d1.payload_crc32c);
        assert_eq!(s1, s0);

        // Branch 3 (I8RowScale): dequantized col 0 matches (src_r + 1.0) in NeoX order + CRC check.
        let d2 = &descs[2];
        let q2 = &file_bytes[d2.data_offset as usize..(d2.data_offset + d2.data_len) as usize];
        let sc2 =
            &file_bytes[d2.scale_offset as usize..(d2.scale_offset + d2.scale_len) as usize];
        assert_eq!(compute_hot_tensor_payload_crc32c(q2, sc2), d2.payload_crc32c);
        for (dst_r, &src_r) in expected_src.iter().enumerate() {
            let scale = f32::from_le_bytes(sc2[dst_r * 4..dst_r * 4 + 4].try_into().unwrap());
            let val = f32::from(q2[dst_r * cols] as i8) * scale;
            assert!((val - (src_r as f32 + 1.0)).abs() < 0.1, "dst_r={dst_r} val={val}");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
