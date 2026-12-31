// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2 contract tests for compile-time provenance anchor and deterministic SHA-256 lineage hash.

use daehan_contract::{
    compute_contract_fingerprint_hex, compute_contract_fingerprint_sha256, sha256, to_hex_lower,
    verify_contract_provenance, DAEHAN_FORMAT_WATERMARKS, DAEHAN_HOT_MAGIC, DAEHAN_LINEAGE_ID,
    DAEHAN_ORIGIN_AUTHOR, DAEHAN_PLE_MAGIC, DAEHAN_SLAB_MAGIC, DAEHAN_SLEEP_MAGIC,
    DAEHAN_VIS_MAGIC, IQ4_XS_LUT_CENTROIDS_I8,
};

#[test]
fn provenance_constants_and_watermarks_match_canonical_contract() {
    assert_eq!(
        DAEHAN_ORIGIN_AUTHOR,
        "BlackBuddle (https://github.com/BlackBuddle/DAEHAN)"
    );
    assert_eq!(DAEHAN_LINEAGE_ID, "HPE-BrainOS/DAEHAN-v3.8-7Crate-DAG");
    assert_eq!(DAEHAN_FORMAT_WATERMARKS.len(), 6);
    assert_eq!(DAEHAN_FORMAT_WATERMARKS[0], &DAEHAN_HOT_MAGIC);
    assert_eq!(DAEHAN_FORMAT_WATERMARKS[1], &DAEHAN_SLAB_MAGIC);
    assert_eq!(DAEHAN_FORMAT_WATERMARKS[2], &DAEHAN_VIS_MAGIC);
    assert_eq!(DAEHAN_FORMAT_WATERMARKS[3], &DAEHAN_PLE_MAGIC);
    assert_eq!(DAEHAN_FORMAT_WATERMARKS[4], &DAEHAN_SLEEP_MAGIC);
    assert_eq!(DAEHAN_FORMAT_WATERMARKS[5], b"DHSENS02");
}

#[test]
fn provenance_fingerprint_is_deterministic_non_zero_and_matches_reference_sha256() {
    let mut reference_payload = Vec::new();
    reference_payload.extend_from_slice(b"DAEHAN-PROVENANCE-V1\0");
    reference_payload.extend_from_slice(DAEHAN_ORIGIN_AUTHOR.as_bytes());
    reference_payload.push(0);
    reference_payload.extend_from_slice(DAEHAN_LINEAGE_ID.as_bytes());
    reference_payload.push(0);
    for wm in DAEHAN_FORMAT_WATERMARKS {
        reference_payload.extend_from_slice(wm.as_slice());
    }
    reference_payload.push(0);
    for &c in &IQ4_XS_LUT_CENTROIDS_I8 {
        reference_payload.push(c as u8);
    }

    let expected_bytes = sha256(&reference_payload);
    let expected_hex = to_hex_lower(&expected_bytes);

    let got_bytes = compute_contract_fingerprint_sha256();
    let got_hex = compute_contract_fingerprint_hex();
    let verified = verify_contract_provenance().expect("verify_contract_provenance must succeed");

    assert!(got_bytes.iter().any(|&b| b != 0));
    assert_eq!(got_bytes, expected_bytes);
    assert_eq!(verified, expected_bytes);
    assert_eq!(got_hex, expected_hex);
    assert_eq!(got_hex.len(), 64);
    assert!(got_hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
}
