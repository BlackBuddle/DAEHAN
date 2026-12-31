// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Compile-time contract & binary provenance anchor (`0` unsafe, `0` OS I/O, `0` external crates).

use core::hint::black_box;

use crate::arch_spec::IQ4_XS_LUT_CENTROIDS_I8;
use crate::crypto::{ct_eq, to_hex_lower, Sha256};
use crate::hot_format::DAEHAN_HOT_MAGIC;
use crate::ple_format::DAEHAN_PLE_MAGIC;
use crate::slab_format::DAEHAN_SLAB_MAGIC;
use crate::sleep_format::DAEHAN_SLEEP_MAGIC;
use crate::vision_format::DAEHAN_VIS_MAGIC;

/// Canonical upstream author and repository attribution string.
pub const DAEHAN_ORIGIN_AUTHOR: &str = "BlackBuddle (https://github.com/BlackBuddle/DAEHAN)";

/// Canonical lineage identifier embedded in contracts and compiled binaries.
pub const DAEHAN_LINEAGE_ID: &str = "HPE-BrainOS/DAEHAN-v3.8-7Crate-DAG";

/// Six canonical 8-byte binary wire format watermarks anchored into every DAEHAN artifact.
pub const DAEHAN_FORMAT_WATERMARKS: [&[u8; 8]; 6] = [
    b"DHHOT002",
    b"DHSLAB02",
    b"DHVIS001",
    b"DHPLE001",
    b"DHSLEEP1",
    b"DHSENS02",
];

const PROVENANCE_DOMAIN_SEP: &[u8] = b"DAEHAN-PROVENANCE-V1\0";

/// Contiguous two's-complement byte representation of `IQ4_XS_LUT_CENTROIDS_I8`
/// retained verbatim in compiled `.rodata`/`.rdata` for binary lineage verification.
const IQ4_XS_LUT_WATERMARK_BYTES: [u8; 16] = [
    IQ4_XS_LUT_CENTROIDS_I8[0] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[1] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[2] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[3] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[4] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[5] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[6] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[7] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[8] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[9] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[10] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[11] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[12] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[13] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[14] as u8,
    IQ4_XS_LUT_CENTROIDS_I8[15] as u8,
];

/// Compute the deterministic pure-Rust SHA-256 contract provenance fingerprint over
/// [`DAEHAN_ORIGIN_AUTHOR`], [`DAEHAN_LINEAGE_ID`], [`DAEHAN_FORMAT_WATERMARKS`],
/// and [`IQ4_XS_LUT_CENTROIDS_I8`].
#[must_use]
pub fn compute_contract_fingerprint_sha256() -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(black_box(PROVENANCE_DOMAIN_SEP));
    hasher.update(black_box(DAEHAN_ORIGIN_AUTHOR.as_bytes()));
    hasher.update(b"\0");
    hasher.update(black_box(DAEHAN_LINEAGE_ID.as_bytes()));
    hasher.update(b"\0");
    for watermark in DAEHAN_FORMAT_WATERMARKS {
        hasher.update(black_box(watermark.as_slice()));
    }
    hasher.update(b"\0");
    hasher.update(black_box(IQ4_XS_LUT_WATERMARK_BYTES.as_slice()));
    hasher.finalize()
}

/// Lowercase 64-character hexadecimal encoding of [`compute_contract_fingerprint_sha256`].
#[must_use]
pub fn compute_contract_fingerprint_hex() -> String {
    to_hex_lower(&compute_contract_fingerprint_sha256())
}

/// Fail-closed runtime verification of the compile-time provenance anchor:
/// validates attribution, lineage ID, all 6 format watermarks against canonical contract
/// magics, monotonic `IQ4_XS` centroid LUT parity, and non-zero SHA-256 determinism.
pub fn verify_contract_provenance() -> Result<[u8; 32], &'static str> {
    let author = black_box(DAEHAN_ORIGIN_AUTHOR);
    if author.is_empty() || !author.contains("BlackBuddle") {
        return Err("invalid DAEHAN_ORIGIN_AUTHOR provenance constant");
    }

    let lineage = black_box(DAEHAN_LINEAGE_ID);
    if lineage.is_empty() || !lineage.starts_with("HPE-BrainOS/DAEHAN") {
        return Err("invalid DAEHAN_LINEAGE_ID provenance constant");
    }

    let expected_watermarks: [&[u8; 8]; 6] = [
        &DAEHAN_HOT_MAGIC,
        &DAEHAN_SLAB_MAGIC,
        &DAEHAN_VIS_MAGIC,
        &DAEHAN_PLE_MAGIC,
        &DAEHAN_SLEEP_MAGIC,
        b"DHSENS02",
    ];

    for (idx, watermark) in DAEHAN_FORMAT_WATERMARKS.iter().enumerate() {
        let actual = black_box(*watermark);
        if actual != expected_watermarks[idx] {
            return Err("DAEHAN_FORMAT_WATERMARKS diverges from canonical wire magic");
        }
        if actual[0] != b'D' || actual[1] != b'H' {
            return Err("DAEHAN_FORMAT_WATERMARKS entry missing DH prefix");
        }
        if !actual
            .iter()
            .all(|&b| b.is_ascii_uppercase() || b.is_ascii_digit())
        {
            return Err("DAEHAN_FORMAT_WATERMARKS entry contains non-canonical bytes");
        }
        for other in &DAEHAN_FORMAT_WATERMARKS[..idx] {
            if *other == actual {
                return Err("duplicate entry in DAEHAN_FORMAT_WATERMARKS");
            }
        }
    }

    let centroids = black_box(&IQ4_XS_LUT_CENTROIDS_I8);
    let lut_bytes = black_box(&IQ4_XS_LUT_WATERMARK_BYTES);
    for idx in 0..centroids.len() {
        if lut_bytes[idx] != centroids[idx] as u8 {
            return Err("IQ4_XS_LUT_WATERMARK_BYTES mismatch with IQ4_XS_LUT_CENTROIDS_I8");
        }
        if idx > 0 && centroids[idx] <= centroids[idx - 1] {
            return Err("IQ4_XS_LUT_CENTROIDS_I8 is not strictly increasing");
        }
    }

    let digest_a = compute_contract_fingerprint_sha256();
    let digest_b = compute_contract_fingerprint_sha256();
    if !ct_eq(&digest_a, &digest_b) {
        return Err("contract provenance SHA-256 digest is non-deterministic");
    }
    if !digest_a.iter().any(|&b| b != 0) {
        return Err("contract provenance SHA-256 digest is all-zero");
    }
    Ok(digest_a)
}
