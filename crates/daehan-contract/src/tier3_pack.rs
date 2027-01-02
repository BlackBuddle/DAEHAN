// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 9-A Tier-3 NVMe `2 MiB` Co-Activation Extent Packing wire contract (`DHPAK001`),
//! `PackSlabSummary`, and `LookaheadTelemetry` (`0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;

use crate::crypto::crc32c;
use crate::slab_format::{decode_q16, encode_q16, MAX_EXPERTS_PER_LAYER, MAX_LAYERS};

/// 8-byte wire magic for canonical Tier-3 NVMe co-activation extent pack manifests.
pub const DAEHAN_PACK_MAGIC: [u8; 8] = *b"DHPAK001";
/// Canonical `DHPAK001` ABI version (`1`).
pub const DAEHAN_PACK_ABI_VERSION: u32 = 1;
/// Exact serialized byte size of [`CoActivationExtentHeader`] (`64 B`, single cacheline).
pub const PACK_EXTENT_HEADER_SIZE: usize = 64;
/// Exact serialized byte size of [`CoActivationExtentEntry`] (`16 B`).
pub const PACK_EXTENT_ENTRY_SIZE: usize = 16;
/// Required `2 MiB` `O_DIRECT` / HugePage alignment for production Tier-3 NVMe extents.
pub const PACK_EXTENT_ALIGN_BYTES: u64 = 2 * 1024 * 1024;
/// Minimum allowed alignment (`4 KiB`) for explicit non-default alignment validation helpers.
pub const PACK_MIN_ALIGN_BYTES: u64 = 4 * 1024;
/// Hard ceiling on layer count matching `DHSLAB02` (`128`).
pub const PACK_MAX_LAYERS: u32 = MAX_LAYERS;
/// Hard ceiling on routed experts per layer matching `DHSLAB02` (`512`).
pub const PACK_MAX_EXPERTS_PER_LAYER: u32 = MAX_EXPERTS_PER_LAYER;
/// Default number of co-activated experts clustered per `2 MiB`-aligned super-extent.
pub const PACK_DEFAULT_EXPERTS_PER_EXTENT: u16 = 4;

/// Flag bit 0: output slab was written atomically via `.tmp` + rename (never mutated in place).
pub const PACK_FLAG_ATOMIC_REPACKED: u32 = 1 << 0;
/// Flag bit 1: experts were physically ordered by Ochiai co-activation similarity clustering.
pub const PACK_FLAG_OCHIAI_CLUSTERED: u32 = 1 << 1;
/// Flag bit 2: `Q24.40` `0-ULP` payload parity verified before atomic commit.
pub const PACK_FLAG_Q24_40_PARITY_VERIFIED: u32 = 1 << 2;

/// Fail-closed validation errors for `DHPAK001` extent headers and `2 MiB` span checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tier3PackError {
    InvalidMagic,
    UnsupportedAbiVersion { got: u32, expected: u32 },
    InvalidAlignment { got: u64, expected: u64 },
    HeaderCrcMismatch { expected: u32, actual: u32 },
    InvalidDimensions {
        layer_count: u32,
        experts_per_layer: u32,
        experts_per_extent: u16,
    },
    NonZeroReserved(u32),
    UnalignedExtent {
        offset_bytes: u64,
        byte_len: u64,
        align_bytes: u64,
    },
    ExtentOutOfBounds {
        offset_bytes: u64,
        byte_len: u64,
        file_len: u64,
    },
}

impl fmt::Display for Tier3PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid DHPAK001 magic bytes"),
            Self::UnsupportedAbiVersion { got, expected } => {
                write!(f, "unsupported DHPAK001 abi_version {got} (expected {expected})")
            }
            Self::InvalidAlignment { got, expected } => {
                write!(f, "invalid extent_align_bytes {got} (expected {expected})")
            }
            Self::HeaderCrcMismatch { expected, actual } => {
                write!(
                    f,
                    "DHPAK001 header CRC32C mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
            Self::InvalidDimensions {
                layer_count,
                experts_per_layer,
                experts_per_extent,
            } => write!(
                f,
                "invalid DHPAK001 dimensions (layers={layer_count}, experts={experts_per_layer}, per_extent={experts_per_extent})"
            ),
            Self::NonZeroReserved(v) => write!(f, "DHPAK001 reserved field must be zero (got {v})"),
            Self::UnalignedExtent {
                offset_bytes,
                byte_len,
                align_bytes,
            } => write!(
                f,
                "unaligned Tier-3 extent offset={offset_bytes} len={byte_len} align={align_bytes}"
            ),
            Self::ExtentOutOfBounds {
                offset_bytes,
                byte_len,
                file_len,
            } => write!(
                f,
                "Tier-3 extent [{offset_bytes}..+{byte_len}] exceeds file_len {file_len}"
            ),
        }
    }
}

impl std::error::Error for Tier3PackError {}

/// Exact 64-byte (`#[repr(C)]`, zero implicit padding) `DHPAK001` co-activation extent pack header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoActivationExtentHeader {
    pub magic: [u8; 8],
    pub abi_version: u32,
    pub flags: u32,
    pub extent_align_bytes: u64,
    pub layer_count: u32,
    pub experts_per_layer: u32,
    pub extent_count: u32,
    pub experts_per_extent: u16,
    pub mean_ochiai_q16: u16,
    pub source_slab_crc32c: u32,
    pub packed_slab_crc32c: u32,
    pub mapping_table_crc32c: u32,
    pub sequential_hit_gain_bps: i32,
    pub reserved: u32,
    pub header_crc32c: u32,
}

const _: () = assert!(core::mem::size_of::<CoActivationExtentHeader>() == PACK_EXTENT_HEADER_SIZE);

impl CoActivationExtentHeader {
    /// Construct a `2 MiB`-aligned `DHPAK001` header and populate its `header_crc32c`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_count: u32,
        experts_per_layer: u32,
        extent_count: u32,
        experts_per_extent: u16,
        mean_ochiai: f64,
        source_slab_crc32c: u32,
        packed_slab_crc32c: u32,
        mapping_table_crc32c: u32,
        sequential_hit_gain_pct: f64,
        flags: u32,
    ) -> Self {
        let gain_bps = if sequential_hit_gain_pct.is_finite() {
            (sequential_hit_gain_pct.clamp(-10_000.0, 10_000.0) * 100.0).round() as i32
        } else {
            0
        };
        let mut hdr = Self {
            magic: DAEHAN_PACK_MAGIC,
            abi_version: DAEHAN_PACK_ABI_VERSION,
            flags,
            extent_align_bytes: PACK_EXTENT_ALIGN_BYTES,
            layer_count,
            experts_per_layer,
            extent_count,
            experts_per_extent,
            mean_ochiai_q16: encode_q16(mean_ochiai),
            source_slab_crc32c,
            packed_slab_crc32c,
            mapping_table_crc32c,
            sequential_hit_gain_bps: gain_bps,
            reserved: 0,
            header_crc32c: 0,
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        hdr
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; PACK_EXTENT_HEADER_SIZE] {
        let mut buf = [0u8; PACK_EXTENT_HEADER_SIZE];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.extent_align_bytes.to_le_bytes());
        buf[24..28].copy_from_slice(&self.layer_count.to_le_bytes());
        buf[28..32].copy_from_slice(&self.experts_per_layer.to_le_bytes());
        buf[32..36].copy_from_slice(&self.extent_count.to_le_bytes());
        buf[36..38].copy_from_slice(&self.experts_per_extent.to_le_bytes());
        buf[38..40].copy_from_slice(&self.mean_ochiai_q16.to_le_bytes());
        buf[40..44].copy_from_slice(&self.source_slab_crc32c.to_le_bytes());
        buf[44..48].copy_from_slice(&self.packed_slab_crc32c.to_le_bytes());
        buf[48..52].copy_from_slice(&self.mapping_table_crc32c.to_le_bytes());
        buf[52..56].copy_from_slice(&self.sequential_hit_gain_bps.to_le_bytes());
        buf[56..60].copy_from_slice(&self.reserved.to_le_bytes());
        buf[60..64].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; PACK_EXTENT_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        Self {
            magic,
            abi_version: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            flags: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            extent_align_bytes: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            layer_count: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            experts_per_layer: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            extent_count: u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]),
            experts_per_extent: u16::from_le_bytes([buf[36], buf[37]]),
            mean_ochiai_q16: u16::from_le_bytes([buf[38], buf[39]]),
            source_slab_crc32c: u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]),
            packed_slab_crc32c: u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]),
            mapping_table_crc32c: u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            sequential_hit_gain_bps: i32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
            reserved: u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
            header_crc32c: u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]),
        }
    }

    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let bytes = self.to_le_bytes();
        crc32c(&bytes[0..60])
    }

    #[must_use]
    pub fn verify_crc32c(&self) -> bool {
        self.header_crc32c == self.compute_crc32c()
    }

    /// Fail-closed validation enforcing magic `b"DHPAK001"`, `2 MiB` alignment, bounds, and CRC32C.
    pub fn validate(&self) -> Result<(), Tier3PackError> {
        if self.magic != DAEHAN_PACK_MAGIC {
            return Err(Tier3PackError::InvalidMagic);
        }
        if self.abi_version != DAEHAN_PACK_ABI_VERSION {
            return Err(Tier3PackError::UnsupportedAbiVersion {
                got: self.abi_version,
                expected: DAEHAN_PACK_ABI_VERSION,
            });
        }
        if self.extent_align_bytes != PACK_EXTENT_ALIGN_BYTES {
            return Err(Tier3PackError::InvalidAlignment {
                got: self.extent_align_bytes,
                expected: PACK_EXTENT_ALIGN_BYTES,
            });
        }
        if self.reserved != 0 {
            return Err(Tier3PackError::NonZeroReserved(self.reserved));
        }
        let actual_crc = self.compute_crc32c();
        if self.header_crc32c != actual_crc {
            return Err(Tier3PackError::HeaderCrcMismatch {
                expected: self.header_crc32c,
                actual: actual_crc,
            });
        }
        if self.layer_count == 0
            || self.layer_count > PACK_MAX_LAYERS
            || self.experts_per_layer == 0
            || self.experts_per_layer > PACK_MAX_EXPERTS_PER_LAYER
            || self.experts_per_extent == 0
            || u32::from(self.experts_per_extent) > self.experts_per_layer
        {
            return Err(Tier3PackError::InvalidDimensions {
                layer_count: self.layer_count,
                experts_per_layer: self.experts_per_layer,
                experts_per_extent: self.experts_per_extent,
            });
        }
        Ok(())
    }

    #[must_use]
    pub fn mean_ochiai(&self) -> f64 {
        decode_q16(self.mean_ochiai_q16)
    }

    #[must_use]
    pub fn sequential_hit_gain_pct(&self) -> f64 {
        f64::from(self.sequential_hit_gain_bps) / 100.0
    }
}

/// Compact 16-byte extent descriptor stored after [`CoActivationExtentHeader`] in a `.dhpak` manifest.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoActivationExtentEntry {
    pub layer_idx: u16,
    pub extent_idx: u16,
    pub expert_count: u16,
    pub ochiai_cohesion_q16: u16,
    pub offset_2mib_units: u32,
    pub payload_crc32c: u32,
}

const _: () = assert!(core::mem::size_of::<CoActivationExtentEntry>() == PACK_EXTENT_ENTRY_SIZE);

impl CoActivationExtentEntry {
    #[must_use]
    pub fn new(
        layer_idx: u16,
        extent_idx: u16,
        expert_count: u16,
        ochiai_cohesion: f64,
        offset_2mib_units: u32,
        payload_crc32c: u32,
    ) -> Self {
        Self {
            layer_idx,
            extent_idx,
            expert_count,
            ochiai_cohesion_q16: encode_q16(ochiai_cohesion),
            offset_2mib_units,
            payload_crc32c,
        }
    }

    #[must_use]
    pub const fn offset_bytes(&self) -> u64 {
        (self.offset_2mib_units as u64) * PACK_EXTENT_ALIGN_BYTES
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; PACK_EXTENT_ENTRY_SIZE] {
        let mut buf = [0u8; PACK_EXTENT_ENTRY_SIZE];
        buf[0..2].copy_from_slice(&self.layer_idx.to_le_bytes());
        buf[2..4].copy_from_slice(&self.extent_idx.to_le_bytes());
        buf[4..6].copy_from_slice(&self.expert_count.to_le_bytes());
        buf[6..8].copy_from_slice(&self.ochiai_cohesion_q16.to_le_bytes());
        buf[8..12].copy_from_slice(&self.offset_2mib_units.to_le_bytes());
        buf[12..16].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; PACK_EXTENT_ENTRY_SIZE]) -> Self {
        Self {
            layer_idx: u16::from_le_bytes([buf[0], buf[1]]),
            extent_idx: u16::from_le_bytes([buf[2], buf[3]]),
            expert_count: u16::from_le_bytes([buf[4], buf[5]]),
            ochiai_cohesion_q16: u16::from_le_bytes([buf[6], buf[7]]),
            offset_2mib_units: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            payload_crc32c: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
        }
    }
}

/// Validate a Tier-3 NVMe extent span against `align_bytes` (must be power-of-two `>= 4 KiB`) and `file_len`.
pub fn validate_extent_span(
    offset_bytes: u64,
    byte_len: u64,
    file_len: u64,
    align_bytes: u64,
) -> Result<(), Tier3PackError> {
    if align_bytes < PACK_MIN_ALIGN_BYTES || !align_bytes.is_power_of_two() {
        return Err(Tier3PackError::InvalidAlignment {
            got: align_bytes,
            expected: PACK_EXTENT_ALIGN_BYTES,
        });
    }
    if byte_len == 0 || offset_bytes % align_bytes != 0 {
        return Err(Tier3PackError::UnalignedExtent {
            offset_bytes,
            byte_len,
            align_bytes,
        });
    }
    let end = offset_bytes
        .checked_add(byte_len)
        .ok_or(Tier3PackError::ExtentOutOfBounds {
            offset_bytes,
            byte_len,
            file_len,
        })?;
    if end > file_len {
        return Err(Tier3PackError::ExtentOutOfBounds {
            offset_bytes,
            byte_len,
            file_len,
        });
    }
    Ok(())
}

/// Validate a production `2 MiB`-aligned Tier-3 NVMe extent span against `file_len`.
pub fn validate_2mib_extent_span(
    offset_bytes: u64,
    byte_len: u64,
    file_len: u64,
) -> Result<(), Tier3PackError> {
    validate_extent_span(offset_bytes, byte_len, file_len, PACK_EXTENT_ALIGN_BYTES)
}

/// Summary report emitted after atomic offline Ochiai `2 MiB` `DHSLAB02` extent repacking.
#[derive(Debug, Clone, PartialEq)]
pub struct PackSlabSummary {
    pub layer_count: u32,
    pub experts_per_layer: u32,
    pub experts_per_extent: u16,
    pub total_cold_experts: u32,
    pub extent_count: u32,
    pub extent_align_bytes: u64,
    pub mean_ochiai_similarity: f64,
    pub baseline_contiguous_ratio: f64,
    pub packed_contiguous_ratio: f64,
    pub sequential_hit_gain_pct: f64,
    pub q24_40_parity_verified: bool,
    pub source_bytes: u64,
    pub packed_bytes: u64,
    pub header_crc32c: u32,
}

impl PackSlabSummary {
    #[must_use]
    pub fn to_json(&self) -> String {
        let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
        format!(
            "{{\"magic\":\"DHPAK001\",\"layer_count\":{},\"experts_per_layer\":{},\"experts_per_extent\":{},\"total_cold_experts\":{},\"extent_count\":{},\"extent_align_bytes\":{},\"mean_ochiai_similarity\":{:.6},\"baseline_contiguous_ratio\":{:.6},\"packed_contiguous_ratio\":{:.6},\"sequential_hit_gain_pct\":{:.2},\"q24_40_parity_verified\":{},\"source_bytes\":{},\"packed_bytes\":{},\"header_crc32c\":\"0x{:08x}\"}}",
            self.layer_count,
            self.experts_per_layer,
            self.experts_per_extent,
            self.total_cold_experts,
            self.extent_count,
            self.extent_align_bytes,
            fin(self.mean_ochiai_similarity),
            fin(self.baseline_contiguous_ratio),
            fin(self.packed_contiguous_ratio),
            fin(self.sequential_hit_gain_pct),
            self.q24_40_parity_verified,
            self.source_bytes,
            self.packed_bytes,
            self.header_crc32c,
        )
    }
}

/// Telemetry emitted by the `l -> l+3..4` online Markov/co-activation router lookahead engine.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LookaheadTelemetry {
    pub predictions_issued: u64,
    pub predictions_suppressed_entropy: u64,
    pub predictions_suppressed_precision: u64,
    pub predictions_suppressed_game_mode: u64,
    pub predictions_suppressed_nan_fallback: u64,
    pub shadow_evals: u64,
    pub shadow_hits: u64,
    pub shadow_total_predicted: u64,
    pub shadow_precision_ema: f32,
    pub entropy_norm_ema: f32,
    pub fallback_active: bool,
    pub last_horizon_layers: u8,
}

impl LookaheadTelemetry {
    /// Cumulative shadow lookahead hit rate in `[0.0, 1.0]`.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.shadow_total_predicted == 0 {
            0.0
        } else {
            (self.shadow_hits as f64) / (self.shadow_total_predicted as f64)
        }
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let f32_clean = |v: f32| if v.is_finite() { v } else { 0.0 };
        format!(
            "{{\"predictions_issued\":{},\"predictions_suppressed_entropy\":{},\"predictions_suppressed_precision\":{},\"predictions_suppressed_game_mode\":{},\"predictions_suppressed_nan_fallback\":{},\"shadow_evals\":{},\"shadow_hits\":{},\"shadow_total_predicted\":{},\"shadow_hit_rate\":{:.4},\"shadow_precision_ema\":{:.4},\"entropy_norm_ema\":{:.4},\"fallback_active\":{},\"last_horizon_layers\":{}}}",
            self.predictions_issued,
            self.predictions_suppressed_entropy,
            self.predictions_suppressed_precision,
            self.predictions_suppressed_game_mode,
            self.predictions_suppressed_nan_fallback,
            self.shadow_evals,
            self.shadow_hits,
            self.shadow_total_predicted,
            self.hit_rate(),
            f32_clean(self.shadow_precision_ema),
            f32_clean(self.entropy_norm_ema),
            self.fallback_active,
            self.last_horizon_layers,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coactivation_header_64b_roundtrip_and_crc_tamper_guard() {
        assert_eq!(core::mem::size_of::<CoActivationExtentHeader>(), 64);
        assert_eq!(core::mem::size_of::<CoActivationExtentEntry>(), 16);

        let hdr = CoActivationExtentHeader::new(
            64,
            256,
            4096,
            4,
            0.848,
            0x1122_3344,
            0x5566_7788,
            0x99AA_BBCC,
            25.63,
            PACK_FLAG_ATOMIC_REPACKED | PACK_FLAG_OCHIAI_CLUSTERED | PACK_FLAG_Q24_40_PARITY_VERIFIED,
        );
        assert_eq!(&hdr.magic, b"DHPAK001");
        assert!(hdr.verify_crc32c());
        assert!(hdr.validate().is_ok());
        assert!((hdr.mean_ochiai() - 0.848).abs() < 1e-4);
        assert!((hdr.sequential_hit_gain_pct() - 25.63).abs() < 1e-6);

        let raw = hdr.to_le_bytes();
        let decoded = CoActivationExtentHeader::from_le_bytes(&raw);
        assert_eq!(hdr, decoded);
        assert!(decoded.validate().is_ok());

        let mut bad_crc = decoded;
        bad_crc.header_crc32c ^= 0x0001_0000;
        assert!(matches!(
            bad_crc.validate(),
            Err(Tier3PackError::HeaderCrcMismatch { .. })
        ));

        let mut bad_align = decoded;
        bad_align.extent_align_bytes = 4096;
        bad_align.header_crc32c = bad_align.compute_crc32c();
        assert!(matches!(
            bad_align.validate(),
            Err(Tier3PackError::InvalidAlignment { got: 4096, .. })
        ));

        let mut bad_magic = decoded;
        bad_magic.magic = *b"BADPAK01";
        assert_eq!(bad_magic.validate(), Err(Tier3PackError::InvalidMagic));
    }

    #[test]
    fn test_2mib_extent_span_and_summary_telemetry_json() {
        let two_mib = PACK_EXTENT_ALIGN_BYTES;
        assert!(validate_2mib_extent_span(two_mib, 65_536, two_mib * 2).is_ok());
        assert!(matches!(
            validate_2mib_extent_span(4096, 65_536, two_mib * 2),
            Err(Tier3PackError::UnalignedExtent { .. })
        ));
        assert!(matches!(
            validate_2mib_extent_span(two_mib * 2, 65_536, two_mib * 2),
            Err(Tier3PackError::ExtentOutOfBounds { .. })
        ));

        let summary = PackSlabSummary {
            layer_count: 4,
            experts_per_layer: 16,
            experts_per_extent: 4,
            total_cold_experts: 64,
            extent_count: 16,
            extent_align_bytes: two_mib,
            mean_ochiai_similarity: 0.91,
            baseline_contiguous_ratio: 0.25,
            packed_contiguous_ratio: 0.95,
            sequential_hit_gain_pct: 70.0,
            q24_40_parity_verified: true,
            source_bytes: two_mib * 5,
            packed_bytes: two_mib * 5,
            header_crc32c: 0xABCD_1234,
        };
        let sjson = summary.to_json();
        assert!(sjson.contains("\"magic\":\"DHPAK001\""));
        assert!(sjson.contains("\"sequential_hit_gain_pct\":70.00"));
        assert!(sjson.contains("\"q24_40_parity_verified\":true"));

        let tel = LookaheadTelemetry {
            predictions_issued: 10,
            shadow_evals: 10,
            shadow_hits: 9,
            shadow_total_predicted: 10,
            shadow_precision_ema: 0.9,
            entropy_norm_ema: 0.35,
            last_horizon_layers: 3,
            ..LookaheadTelemetry::default()
        };
        assert!((tel.hit_rate() - 0.9).abs() < 1e-6);
        assert!(tel.to_json().contains("\"shadow_hit_rate\":0.9000"));
    }
}
