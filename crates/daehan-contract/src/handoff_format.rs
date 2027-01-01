// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Portable `DHHAND01` zero-prefill state handoff wire contract (`160 B` header + `64 B`
//! `DeltaNetFooterSummary` table + SHA-256 verified payload; `0` `unsafe`, `0` OS/FS/net I/O).

use core::fmt;

use crate::crypto::{crc32c, ct_eq, hmac_sha256, sha256, Sha256};
use crate::slab_format::{DeltaNetFooterSummary, DELTANET_FOOTER_MAGIC, DELTANET_FOOTER_SIZE};
use crate::v35_telemetry::KvQuantMode;

/// 8-byte file/packet magic for portable state handoff (`DHHAND01`).
pub const HANDOFF_MAGIC: [u8; 8] = *b"DHHAND01";
/// Canonical `DHHAND01` format version (`1`).
pub const HANDOFF_VERSION: u32 = 1;
/// Fixed serialized byte size of [`HandoffHeader`].
pub const HANDOFF_HEADER_BYTES: usize = 160;
/// Alias for [`HANDOFF_HEADER_BYTES`] (`160 B`).
pub const HANDOFF_HEADER_SIZE: usize = HANDOFF_HEADER_BYTES;
/// Hard ceiling on serialized handoff payload bytes (`512 MiB`).
pub const HANDOFF_MAX_PAYLOAD_BYTES: u64 = 512 * 1024 * 1024;
/// Hard ceiling on per-layer DeltaNet footer entries (`1024`).
pub const HANDOFF_MAX_DELTANET_LAYERS: u32 = 1024;

/// `HandoffHeader::flags` bit 0: session is tainted (monotonically propagated; never persisted clean).
pub const HANDOFF_FLAG_TAINTED: u32 = 1 << 0;
/// `HandoffHeader::flags` bit 1: payload includes synchronized `1L MTP` companion state.
pub const HANDOFF_FLAG_HAS_MTP: u32 = 1 << 1;
/// `HandoffHeader::flags` bit 2: payload includes `PLE` Conv1D state.
pub const HANDOFF_FLAG_HAS_PLE: u32 = 1 << 2;
/// `HandoffHeader::flags` bit 3: payload includes `QSA` compressed K-block indexer cache.
pub const HANDOFF_FLAG_HAS_QSA: u32 = 1 << 3;
/// `HandoffHeader::flags` bit 4: payload includes biphasic `2~4bit` paged KV state.
pub const HANDOFF_FLAG_BIPHASIC_KV: u32 = 1 << 4;
/// Exhaustive mask of valid `DHHAND01` header flags.
pub const HANDOFF_VALID_FLAGS_MASK: u32 = HANDOFF_FLAG_TAINTED
    | HANDOFF_FLAG_HAS_MTP
    | HANDOFF_FLAG_HAS_PLE
    | HANDOFF_FLAG_HAS_QSA
    | HANDOFF_FLAG_BIPHASIC_KV;

/// Fail-closed validation errors for `DHHAND01` portable handoff packets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandoffFormatError {
    Truncated { expected: usize, actual: usize },
    InvalidMagic([u8; 8]),
    UnsupportedVersion { got: u32, expected: u32 },
    HeaderCrcMismatch { expected: u32, actual: u32 },
    InvalidHeaderField(&'static str),
    LengthMismatch { expected: usize, actual: usize },
    FingerprintMismatch { expected: u32, actual: u32 },
    DeltaNetTableDigestMismatch,
    PayloadDigestMismatch,
    DeltaNetFooterMagicInvalid { index: usize, got: u32 },
    DeltaNetFooterCrcMismatch { index: usize, expected: u32, actual: u32 },
    DeltaNetFooterSeqPosMismatch { index: usize, expected: u64, actual: u64 },
    DeltaNetLayerCountMismatch { header: usize, payload: usize },
    DeltaNetLayerIndexMismatch { index: usize, expected: u32, actual: u32 },
    DeltaNetLayerDigestMismatch { index: usize, layer_index: u32 },
}

impl fmt::Display for HandoffFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { expected, actual } => {
                write!(f, "DHHAND01 packet truncated (expected >= {expected} B, got {actual} B)")
            }
            Self::InvalidMagic(m) => write!(f, "invalid DHHAND01 magic: {m:?}"),
            Self::UnsupportedVersion { got, expected } => {
                write!(f, "unsupported DHHAND01 version {got} (expected {expected})")
            }
            Self::HeaderCrcMismatch { expected, actual } => {
                write!(
                    f,
                    "DHHAND01 header CRC32C mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
            Self::InvalidHeaderField(field) => {
                write!(f, "invalid DHHAND01 header field '{field}'")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, "DHHAND01 packet length mismatch (expected {expected} B, got {actual} B)")
            }
            Self::FingerprintMismatch { expected, actual } => {
                write!(
                    f,
                    "DHHAND01 model_fingerprint_crc32c mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
            Self::DeltaNetTableDigestMismatch => {
                write!(f, "DHHAND01 deltanet_digest_sha256 verification failed")
            }
            Self::PayloadDigestMismatch => {
                write!(f, "DHHAND01 payload_sha256 verification failed")
            }
            Self::DeltaNetFooterMagicInvalid { index, got } => {
                write!(f, "DeltaNet footer[{index}] invalid magic 0x{got:08x}")
            }
            Self::DeltaNetFooterCrcMismatch { index, expected, actual } => {
                write!(
                    f,
                    "DeltaNet footer[{index}] layer_crc32c mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
            Self::DeltaNetFooterSeqPosMismatch { index, expected, actual } => {
                write!(
                    f,
                    "DeltaNet footer[{index}] state_sequence_pos mismatch (expected {expected}, got {actual})"
                )
            }
            Self::DeltaNetLayerCountMismatch { header, payload } => {
                write!(
                    f,
                    "DeltaNet layer count mismatch (header {header} != payload {payload})"
                )
            }
            Self::DeltaNetLayerIndexMismatch { index, expected, actual } => {
                write!(
                    f,
                    "DeltaNet footer[{index}] layer_index mismatch (footer {expected} != payload {actual})"
                )
            }
            Self::DeltaNetLayerDigestMismatch { index, layer_index } => {
                write!(
                    f,
                    "DeltaNet footer[{index}] (layer {layer_index}) recurrent_state_sha256 mismatch"
                )
            }
        }
    }
}

/// Fixed `160 B` little-endian `DHHAND01` header (`[0..160]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandoffHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub model_fingerprint_crc32c: u32,
    pub kv_quant_mode: u8,
    pub cold_kv_bits: u8,
    pub reserved: u16,
    pub seq_len: u64,
    pub gqa_layer_count: u32,
    pub deltanet_layer_count: u32,
    pub footer_table_offset: u64,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub deltanet_digest_sha256: [u8; 32],
    pub payload_sha256: [u8; 32],
    pub source_session_hash: u64,
    pub created_unix_secs: u64,
    pub reserved_tail: [u8; 12],
    pub header_crc32c: u32,
}

/// Decode a raw `u8` into [`KvQuantMode`].
#[must_use]
pub const fn decode_handoff_kv_quant_mode(raw: u8) -> Option<KvQuantMode> {
    if raw == KvQuantMode::RhtInt8 as u8 {
        Some(KvQuantMode::RhtInt8)
    } else if raw == KvQuantMode::F32 as u8 {
        Some(KvQuantMode::F32)
    } else if raw == KvQuantMode::BiphasicQ2 as u8 {
        Some(KvQuantMode::BiphasicQ2)
    } else if raw == KvQuantMode::BiphasicQ3 as u8 {
        Some(KvQuantMode::BiphasicQ3)
    } else if raw == KvQuantMode::BiphasicQ4 as u8 {
        Some(KvQuantMode::BiphasicQ4)
    } else {
        None
    }
}

/// Parameters for building a sealed [`HandoffHeader`].
#[derive(Debug, Clone, Copy)]
pub struct HandoffHeaderParams {
    pub flags: u32,
    pub model_fingerprint_crc32c: u32,
    pub kv_quant_mode: KvQuantMode,
    pub seq_len: u64,
    pub gqa_layer_count: u32,
    pub deltanet_layer_count: u32,
    pub payload_bytes: u64,
    pub deltanet_digest_sha256: [u8; 32],
    pub payload_sha256: [u8; 32],
    pub source_session_hash: u64,
    pub created_unix_secs: u64,
}

impl HandoffHeader {
    /// Construct and CRC32C-seal a `160 B` [`HandoffHeader`].
    pub fn new_sealed(params: HandoffHeaderParams) -> Result<Self, HandoffFormatError> {
        if (params.flags & !HANDOFF_VALID_FLAGS_MASK) != 0 {
            return Err(HandoffFormatError::InvalidHeaderField("flags"));
        }
        if params.seq_len == 0 {
            return Err(HandoffFormatError::InvalidHeaderField("seq_len"));
        }
        if params.deltanet_layer_count > HANDOFF_MAX_DELTANET_LAYERS {
            return Err(HandoffFormatError::InvalidHeaderField("deltanet_layer_count"));
        }
        if params.payload_bytes == 0 || params.payload_bytes > HANDOFF_MAX_PAYLOAD_BYTES {
            return Err(HandoffFormatError::InvalidHeaderField("payload_bytes"));
        }
        let footer_bytes = u64::from(params.deltanet_layer_count) * (DELTANET_FOOTER_SIZE as u64);
        let payload_offset = (HANDOFF_HEADER_BYTES as u64)
            .checked_add(footer_bytes)
            .ok_or(HandoffFormatError::InvalidHeaderField("payload_offset"))?;
        let mut flags = params.flags;
        if params.kv_quant_mode.is_biphasic() {
            flags |= HANDOFF_FLAG_BIPHASIC_KV;
        } else if (flags & HANDOFF_FLAG_BIPHASIC_KV) != 0 {
            return Err(HandoffFormatError::InvalidHeaderField("flags_biphasic_kv"));
        }
        let mut hdr = Self {
            magic: HANDOFF_MAGIC,
            version: HANDOFF_VERSION,
            flags,
            model_fingerprint_crc32c: params.model_fingerprint_crc32c,
            kv_quant_mode: params.kv_quant_mode as u8,
            cold_kv_bits: params.kv_quant_mode.cold_bits().unwrap_or(0),
            reserved: 0,
            seq_len: params.seq_len,
            gqa_layer_count: params.gqa_layer_count,
            deltanet_layer_count: params.deltanet_layer_count,
            footer_table_offset: HANDOFF_HEADER_BYTES as u64,
            payload_offset,
            payload_bytes: params.payload_bytes,
            deltanet_digest_sha256: params.deltanet_digest_sha256,
            payload_sha256: params.payload_sha256,
            source_session_hash: params.source_session_hash,
            created_unix_secs: params.created_unix_secs,
            reserved_tail: [0u8; 12],
            header_crc32c: 0,
        };
        let raw = hdr.to_le_bytes();
        hdr.header_crc32c = u32::from_le_bytes([raw[156], raw[157], raw[158], raw[159]]);
        Ok(hdr)
    }

    /// Serialize to fixed `160 B` little-endian layout with computed `header_crc32c`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; HANDOFF_HEADER_BYTES] {
        let mut buf = [0u8; HANDOFF_HEADER_BYTES];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..20].copy_from_slice(&self.model_fingerprint_crc32c.to_le_bytes());
        buf[20] = self.kv_quant_mode;
        buf[21] = self.cold_kv_bits;
        buf[22..24].copy_from_slice(&self.reserved.to_le_bytes());
        buf[24..32].copy_from_slice(&self.seq_len.to_le_bytes());
        buf[32..36].copy_from_slice(&self.gqa_layer_count.to_le_bytes());
        buf[36..40].copy_from_slice(&self.deltanet_layer_count.to_le_bytes());
        buf[40..48].copy_from_slice(&self.footer_table_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&self.payload_offset.to_le_bytes());
        buf[56..64].copy_from_slice(&self.payload_bytes.to_le_bytes());
        buf[64..96].copy_from_slice(&self.deltanet_digest_sha256);
        buf[96..128].copy_from_slice(&self.payload_sha256);
        buf[128..136].copy_from_slice(&self.source_session_hash.to_le_bytes());
        buf[136..144].copy_from_slice(&self.created_unix_secs.to_le_bytes());
        buf[144..156].copy_from_slice(&self.reserved_tail);
        let crc = crc32c(&buf[..156]);
        buf[156..160].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Deserialize and fail-closed validate a `160 B` `DHHAND01` header.
    pub fn from_le_bytes(buf: &[u8; HANDOFF_HEADER_BYTES]) -> Result<Self, HandoffFormatError> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        if magic != HANDOFF_MAGIC {
            return Err(HandoffFormatError::InvalidMagic(magic));
        }
        let stored_crc = u32::from_le_bytes([buf[156], buf[157], buf[158], buf[159]]);
        let actual_crc = crc32c(&buf[..156]);
        if stored_crc != actual_crc {
            return Err(HandoffFormatError::HeaderCrcMismatch {
                expected: stored_crc,
                actual: actual_crc,
            });
        }
        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if version != HANDOFF_VERSION {
            return Err(HandoffFormatError::UnsupportedVersion {
                got: version,
                expected: HANDOFF_VERSION,
            });
        }
        let flags = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        if (flags & !HANDOFF_VALID_FLAGS_MASK) != 0 {
            return Err(HandoffFormatError::InvalidHeaderField("flags"));
        }
        let model_fingerprint_crc32c = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let kv_quant_mode = buf[20];
        let cold_kv_bits = buf[21];
        let reserved = u16::from_le_bytes([buf[22], buf[23]]);
        if reserved != 0 {
            return Err(HandoffFormatError::InvalidHeaderField("reserved"));
        }
        let mode = decode_handoff_kv_quant_mode(kv_quant_mode)
            .ok_or(HandoffFormatError::InvalidHeaderField("kv_quant_mode"))?;
        if cold_kv_bits != mode.cold_bits().unwrap_or(0) {
            return Err(HandoffFormatError::InvalidHeaderField("cold_kv_bits"));
        }
        if mode.is_biphasic() != ((flags & HANDOFF_FLAG_BIPHASIC_KV) != 0) {
            return Err(HandoffFormatError::InvalidHeaderField("flags_biphasic_kv"));
        }
        let seq_len = u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]);
        if seq_len == 0 {
            return Err(HandoffFormatError::InvalidHeaderField("seq_len"));
        }
        let gqa_layer_count = u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]);
        let deltanet_layer_count = u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]);
        if deltanet_layer_count > HANDOFF_MAX_DELTANET_LAYERS {
            return Err(HandoffFormatError::InvalidHeaderField("deltanet_layer_count"));
        }
        let footer_table_offset = u64::from_le_bytes([
            buf[40], buf[41], buf[42], buf[43], buf[44], buf[45], buf[46], buf[47],
        ]);
        if footer_table_offset != HANDOFF_HEADER_BYTES as u64 {
            return Err(HandoffFormatError::InvalidHeaderField("footer_table_offset"));
        }
        let expected_payload_offset = (HANDOFF_HEADER_BYTES as u64)
            + u64::from(deltanet_layer_count) * (DELTANET_FOOTER_SIZE as u64);
        let payload_offset = u64::from_le_bytes([
            buf[48], buf[49], buf[50], buf[51], buf[52], buf[53], buf[54], buf[55],
        ]);
        if payload_offset != expected_payload_offset {
            return Err(HandoffFormatError::InvalidHeaderField("payload_offset"));
        }
        let payload_bytes = u64::from_le_bytes([
            buf[56], buf[57], buf[58], buf[59], buf[60], buf[61], buf[62], buf[63],
        ]);
        if payload_bytes == 0 || payload_bytes > HANDOFF_MAX_PAYLOAD_BYTES {
            return Err(HandoffFormatError::InvalidHeaderField("payload_bytes"));
        }
        let mut deltanet_digest_sha256 = [0u8; 32];
        deltanet_digest_sha256.copy_from_slice(&buf[64..96]);
        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&buf[96..128]);
        let source_session_hash = u64::from_le_bytes([
            buf[128], buf[129], buf[130], buf[131], buf[132], buf[133], buf[134], buf[135],
        ]);
        let created_unix_secs = u64::from_le_bytes([
            buf[136], buf[137], buf[138], buf[139], buf[140], buf[141], buf[142], buf[143],
        ]);
        let mut reserved_tail = [0u8; 12];
        reserved_tail.copy_from_slice(&buf[144..156]);
        if reserved_tail != [0u8; 12] {
            return Err(HandoffFormatError::InvalidHeaderField("reserved_tail"));
        }

        Ok(Self {
            magic,
            version,
            flags,
            model_fingerprint_crc32c,
            kv_quant_mode,
            cold_kv_bits,
            reserved,
            seq_len,
            gqa_layer_count,
            deltanet_layer_count,
            footer_table_offset,
            payload_offset,
            payload_bytes,
            deltanet_digest_sha256,
            payload_sha256,
            source_session_hash,
            created_unix_secs,
            reserved_tail,
            header_crc32c: stored_crc,
        })
    }

    #[must_use]
    pub const fn is_tainted(&self) -> bool {
        (self.flags & HANDOFF_FLAG_TAINTED) != 0
    }

    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        (self.flags & HANDOFF_FLAG_HAS_MTP) != 0
    }

    #[must_use]
    pub const fn has_ple(&self) -> bool {
        (self.flags & HANDOFF_FLAG_HAS_PLE) != 0
    }

    #[must_use]
    pub const fn has_qsa(&self) -> bool {
        (self.flags & HANDOFF_FLAG_HAS_QSA) != 0
    }

    #[must_use]
    pub const fn is_biphasic_kv(&self) -> bool {
        (self.flags & HANDOFF_FLAG_BIPHASIC_KV) != 0
    }

    #[must_use]
    pub const fn kv_quant_mode_enum(&self) -> Option<KvQuantMode> {
        decode_handoff_kv_quant_mode(self.kv_quant_mode)
    }
}

/// Canonical per-layer DeltaNet state SHA-256 digest:
/// `sha256(conv_len_le(u64) || conv_bytes || state_len_le(u64) || state_bytes)`.
#[must_use]
pub fn compute_deltanet_layer_sha256(conv_bytes: &[u8], state_bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&(conv_bytes.len() as u64).to_le_bytes());
    h.update(conv_bytes);
    h.update(&(state_bytes.len() as u64).to_le_bytes());
    h.update(state_bytes);
    h.finalize()
}

/// Compute bounded unsigned Q16 L2 norm summary (`round(l2 * 65536)` clamped to `u32::MAX`)
/// over `state_bytes` (`f32` LE elements when 4-byte aligned, else raw byte norm).
#[must_use]
pub fn compute_deltanet_layer_l2_q16(state_bytes: &[u8]) -> u32 {
    if state_bytes.is_empty() {
        return 0;
    }
    let mut sum_sq = 0.0f64;
    if state_bytes.len() % 4 == 0 {
        for chunk in state_bytes.chunks_exact(4) {
            let v = f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            if v.is_finite() {
                sum_sq += v * v;
            }
        }
    } else {
        for &b in state_bytes {
            let v = f64::from(b) / 255.0;
            sum_sq += v * v;
        }
    }
    let l2 = sum_sq.sqrt();
    if !l2.is_finite() || l2 <= 0.0 {
        return 0;
    }
    let q16 = (l2 * 65_536.0).round();
    if q16 >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        q16 as u32
    }
}

/// Construct and seal a `64 B` [`DeltaNetFooterSummary`] (unchanged `slab_format.rs` layout)
/// binding `conv_bytes` + `state_bytes` with SHA-256 and `layer_crc32c`.
#[must_use]
pub fn build_deltanet_footer(
    state_sequence_pos: u64,
    layer_index: u32,
    is_deltanet_layer: bool,
    conv_bytes: &[u8],
    state_bytes: &[u8],
    boundary_deviation_q16: u32,
) -> DeltaNetFooterSummary {
    let digest = compute_deltanet_layer_sha256(conv_bytes, state_bytes);
    let l2_q16 = compute_deltanet_layer_l2_q16(state_bytes);
    let mut footer = DeltaNetFooterSummary::new(
        state_sequence_pos,
        layer_index,
        is_deltanet_layer,
        digest,
        l2_q16,
        boundary_deviation_q16,
    );
    let raw = footer.to_le_bytes();
    footer.layer_crc32c = crc32c(&raw[..56]);
    footer
}

/// Verify a `64 B` [`DeltaNetFooterSummary`] against its magic, `layer_crc32c`, `state_sequence_pos`,
/// optional `layer_index`, and `recurrent_state_sha256` (`ct_eq`).
pub fn verify_deltanet_footer(
    index: usize,
    footer: &DeltaNetFooterSummary,
    expected_seq_len: u64,
    expected_layer_index: Option<u32>,
    conv_bytes: &[u8],
    state_bytes: &[u8],
) -> Result<(), HandoffFormatError> {
    if footer.footer_magic != DELTANET_FOOTER_MAGIC {
        return Err(HandoffFormatError::DeltaNetFooterMagicInvalid {
            index,
            got: footer.footer_magic,
        });
    }
    let raw = footer.to_le_bytes();
    let actual_crc = crc32c(&raw[..56]);
    if actual_crc != footer.layer_crc32c {
        return Err(HandoffFormatError::DeltaNetFooterCrcMismatch {
            index,
            expected: footer.layer_crc32c,
            actual: actual_crc,
        });
    }
    if footer.state_sequence_pos != expected_seq_len {
        return Err(HandoffFormatError::DeltaNetFooterSeqPosMismatch {
            index,
            expected: expected_seq_len,
            actual: footer.state_sequence_pos,
        });
    }
    if let Some(exp_layer) = expected_layer_index {
        if footer.layer_index != exp_layer {
            return Err(HandoffFormatError::DeltaNetLayerIndexMismatch {
                index,
                expected: footer.layer_index,
                actual: exp_layer,
            });
        }
    }
    let actual_sha = compute_deltanet_layer_sha256(conv_bytes, state_bytes);
    if !ct_eq(&actual_sha, &footer.recurrent_state_sha256) {
        return Err(HandoffFormatError::DeltaNetLayerDigestMismatch {
            index,
            layer_index: footer.layer_index,
        });
    }
    Ok(())
}

/// Compute canonical domain-separated SHA-256 binding all non-digest `HandoffHeader` fields
/// (`[0..96]` + `[128..156]`: `magic`, `version`, `flags`, `model_fingerprint_crc32c`,
/// `kv_quant_mode`, `cold_kv_bits`, `seq_len`, layer counts, offsets, `deltanet_digest_sha256`,
/// `source_session_hash`, `created_unix_secs`, `reserved_tail`) together with `payload`.
#[must_use]
pub fn compute_handoff_envelope_payload_sha256(
    header_bytes: &[u8; HANDOFF_HEADER_BYTES],
    payload: &[u8],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"DHHAND01-ENV-SHA256");
    h.update(&header_bytes[..96]);
    h.update(&header_bytes[128..156]);
    h.update(payload);
    h.finalize()
}

/// Compute keyed HMAC-SHA256 authentication tag over a complete `DHHAND01` wire packet.
/// Unkeyed SHA-256 only detects corruption; external files without a verified HMAC tag
/// must be imported as tainted (`Clause 20`).
#[must_use]
pub fn compute_handoff_packet_hmac_sha256(key: &[u8], packet: &[u8]) -> [u8; 32] {
    hmac_sha256(key, packet)
}

/// Constant-time verify a keyed HMAC-SHA256 authentication tag over a complete `DHHAND01` packet.
#[must_use]
pub fn verify_handoff_packet_hmac_sha256(
    key: &[u8],
    packet: &[u8],
    expected_tag: &[u8; 32],
) -> bool {
    if key.is_empty() {
        return false;
    }
    let actual = hmac_sha256(key, packet);
    ct_eq(&actual, expected_tag)
}

/// Assemble a complete `DHHAND01` wire packet from a header template input, DeltaNet footers, and payload.
#[allow(clippy::too_many_arguments)]
pub fn assemble_handoff_packet(
    flags: u32,
    model_fingerprint_crc32c: u32,
    kv_quant_mode: KvQuantMode,
    seq_len: u64,
    gqa_layer_count: u32,
    deltanet_footers: &[DeltaNetFooterSummary],
    payload: &[u8],
    source_session_hash: u64,
    created_unix_secs: u64,
) -> Result<(HandoffHeader, Vec<u8>), HandoffFormatError> {
    let dn_count = u32::try_from(deltanet_footers.len())
        .map_err(|_| HandoffFormatError::InvalidHeaderField("deltanet_layer_count"))?;
    if dn_count > HANDOFF_MAX_DELTANET_LAYERS {
        return Err(HandoffFormatError::InvalidHeaderField("deltanet_layer_count"));
    }
    if payload.is_empty() || (payload.len() as u64) > HANDOFF_MAX_PAYLOAD_BYTES {
        return Err(HandoffFormatError::InvalidHeaderField("payload_bytes"));
    }

    let footer_table_bytes = deltanet_footers.len() * DELTANET_FOOTER_SIZE;
    let total_len = HANDOFF_HEADER_BYTES
        .checked_add(footer_table_bytes)
        .and_then(|n| n.checked_add(payload.len()))
        .ok_or(HandoffFormatError::InvalidHeaderField("total_len"))?;
    let mut out = vec![0u8; total_len];
    for (idx, footer) in deltanet_footers.iter().enumerate() {
        let off = HANDOFF_HEADER_BYTES + idx * DELTANET_FOOTER_SIZE;
        out[off..off + DELTANET_FOOTER_SIZE].copy_from_slice(&footer.to_le_bytes());
    }
    let payload_off = HANDOFF_HEADER_BYTES + footer_table_bytes;
    out[payload_off..].copy_from_slice(payload);

    let deltanet_digest_sha256 = sha256(&out[HANDOFF_HEADER_BYTES..payload_off]);
    let pre_hdr = HandoffHeader::new_sealed(HandoffHeaderParams {
        flags,
        model_fingerprint_crc32c,
        kv_quant_mode,
        seq_len,
        gqa_layer_count,
        deltanet_layer_count: dn_count,
        payload_bytes: payload.len() as u64,
        deltanet_digest_sha256,
        payload_sha256: [0u8; 32],
        source_session_hash,
        created_unix_secs,
    })?;
    let pre_raw = pre_hdr.to_le_bytes();
    let payload_sha256 = compute_handoff_envelope_payload_sha256(&pre_raw, &out[payload_off..]);
    let hdr = HandoffHeader::new_sealed(HandoffHeaderParams {
        flags,
        model_fingerprint_crc32c,
        kv_quant_mode,
        seq_len,
        gqa_layer_count,
        deltanet_layer_count: dn_count,
        payload_bytes: payload.len() as u64,
        deltanet_digest_sha256,
        payload_sha256,
        source_session_hash,
        created_unix_secs,
    })?;
    out[..HANDOFF_HEADER_BYTES].copy_from_slice(&hdr.to_le_bytes());
    Ok((hdr, out))
}

/// Fail-closed validation of `DHHAND01` header, DeltaNet footer table (`magic`/`layer_crc32c`/
/// `state_sequence_pos` + `deltanet_digest_sha256` via `ct_eq`), and `payload_sha256` (`ct_eq`).
pub fn validate_handoff_packet_envelope(
    packet: &[u8],
    expected_fingerprint: Option<u32>,
) -> Result<(HandoffHeader, Vec<DeltaNetFooterSummary>, &[u8]), HandoffFormatError> {
    if packet.len() < HANDOFF_HEADER_BYTES {
        return Err(HandoffFormatError::Truncated {
            expected: HANDOFF_HEADER_BYTES,
            actual: packet.len(),
        });
    }
    let mut hdr_buf = [0u8; HANDOFF_HEADER_BYTES];
    hdr_buf.copy_from_slice(&packet[..HANDOFF_HEADER_BYTES]);
    let hdr = HandoffHeader::from_le_bytes(&hdr_buf)?;
    if let Some(exp_fp) = expected_fingerprint {
        if hdr.model_fingerprint_crc32c != exp_fp {
            return Err(HandoffFormatError::FingerprintMismatch {
                expected: exp_fp,
                actual: hdr.model_fingerprint_crc32c,
            });
        }
    }
    let payload_off = usize::try_from(hdr.payload_offset)
        .map_err(|_| HandoffFormatError::InvalidHeaderField("payload_offset"))?;
    let payload_len = usize::try_from(hdr.payload_bytes)
        .map_err(|_| HandoffFormatError::InvalidHeaderField("payload_bytes"))?;
    let expected_total = payload_off
        .checked_add(payload_len)
        .ok_or(HandoffFormatError::InvalidHeaderField("total_len"))?;
    if packet.len() != expected_total {
        return Err(HandoffFormatError::LengthMismatch {
            expected: expected_total,
            actual: packet.len(),
        });
    }

    let footer_table = &packet[HANDOFF_HEADER_BYTES..payload_off];
    let actual_dn_digest = sha256(footer_table);
    if !ct_eq(&actual_dn_digest, &hdr.deltanet_digest_sha256) {
        return Err(HandoffFormatError::DeltaNetTableDigestMismatch);
    }

    let payload = &packet[payload_off..expected_total];
    let actual_payload_digest = compute_handoff_envelope_payload_sha256(&hdr_buf, payload);
    if !ct_eq(&actual_payload_digest, &hdr.payload_sha256) {
        return Err(HandoffFormatError::PayloadDigestMismatch);
    }

    let dn_count = hdr.deltanet_layer_count as usize;
    let mut footers = Vec::with_capacity(dn_count);
    for idx in 0..dn_count {
        let off = idx * DELTANET_FOOTER_SIZE;
        let mut f_buf = [0u8; DELTANET_FOOTER_SIZE];
        f_buf.copy_from_slice(&footer_table[off..off + DELTANET_FOOTER_SIZE]);
        let footer = DeltaNetFooterSummary::from_le_bytes(&f_buf);
        if footer.footer_magic != DELTANET_FOOTER_MAGIC {
            return Err(HandoffFormatError::DeltaNetFooterMagicInvalid {
                index: idx,
                got: footer.footer_magic,
            });
        }
        let actual_crc = crc32c(&f_buf[..56]);
        if actual_crc != footer.layer_crc32c {
            return Err(HandoffFormatError::DeltaNetFooterCrcMismatch {
                index: idx,
                expected: footer.layer_crc32c,
                actual: actual_crc,
            });
        }
        if footer.state_sequence_pos != hdr.seq_len {
            return Err(HandoffFormatError::DeltaNetFooterSeqPosMismatch {
                index: idx,
                expected: hdr.seq_len,
                actual: footer.state_sequence_pos,
            });
        }
        footers.push(footer);
    }

    Ok((hdr, footers, payload))
}

/// Verify decoded DeltaNet layer buffers `(layer_idx, conv_bytes, state_bytes)` against every
/// `DeltaNetFooterSummary` entry (`ct_eq` SHA-256 + `layer_index` + `state_sequence_pos`).
pub fn verify_deltanet_layers_against_footers(
    hdr: &HandoffHeader,
    footers: &[DeltaNetFooterSummary],
    deltanet_layers: &[(u16, Vec<u8>, Vec<u8>)],
) -> Result<(), HandoffFormatError> {
    if footers.len() != deltanet_layers.len() || footers.len() != hdr.deltanet_layer_count as usize
    {
        return Err(HandoffFormatError::DeltaNetLayerCountMismatch {
            header: hdr.deltanet_layer_count as usize,
            payload: deltanet_layers.len(),
        });
    }
    for (idx, (footer, (layer_idx, conv_bytes, state_bytes))) in
        footers.iter().zip(deltanet_layers.iter()).enumerate()
    {
        verify_deltanet_footer(
            idx,
            footer,
            hdr.seq_len,
            Some(u32::from(*layer_idx)),
            conv_bytes,
            state_bytes,
        )?;
    }
    Ok(())
}
