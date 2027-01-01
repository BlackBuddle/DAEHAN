#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Gate 2 Empirical Challenger probes for R3 (`DHHAND01`) and R4 (`PromptLookupRing` + gates).

use std::path::Path;

use daehan_contract::{
    assemble_handoff_packet, build_deltanet_footer, crc32c, decode_handoff_kv_quant_mode,
    validate_handoff_packet_envelope,
    verify_deltanet_layers_against_footers, HandoffFormatError, HandoffHeader, KvQuantMode,
    ProviderOrigin, TaintLevel, HANDOFF_FLAG_BIPHASIC_KV,
    HANDOFF_MAX_PAYLOAD_BYTES,
};
use daehan_core::{
    handoff_allows_clean_persistence, propagate_handoff_taint,
    speculative_verify_sam_point_mass_exact, PromptLookupRing,
    SpeculativeMissGate, PROMPT_LOOKUP_WINDOW,
};
use daehand::radix_store::{
    decode_handoff_packet, validate_confined_handoff_path, RadixStoreError,
};

#[test]
fn probe_r3_adversarial_packets_truncated_trailing_flags_payload_cap_and_conv1d_bitflip() {
    let fp = 0x1357_2468;
    let deltanet_layers: Vec<(u16, Vec<u8>, Vec<u8>)> = (0..30u16)
        .map(|l| (l, vec![(l as u8).wrapping_add(1); 32], vec![(l as u8).wrapping_add(2); 64]))
        .collect();
    let footers: Vec<_> = deltanet_layers
        .iter()
        .map(|(l, c, s)| build_deltanet_footer(128, u32::from(*l), true, c, s, 0))
        .collect();

    let (hdr, pkt) = assemble_handoff_packet(
        HANDOFF_FLAG_BIPHASIC_KV,
        fp,
        KvQuantMode::BiphasicQ3,
        128,
        10,
        &footers,
        b"payload-bytes-ok",
        7,
        100,
    )
    .unwrap();
    assert_eq!(hdr.deltanet_layer_count, 30);

    // 1. Truncated sizes (0, 8, 159, 160, inside footer table, inside payload)
    for len in [0usize, 8, 159, 160, 160 + 32, pkt.len() - 1] {
        assert!(
            validate_handoff_packet_envelope(&pkt[..len], Some(fp)).is_err(),
            "truncated len={len} must fail"
        );
    }

    // 2. Trailing garbage bytes
    let mut with_trailer = pkt.clone();
    with_trailer.push(0xAA);
    assert!(matches!(
        validate_handoff_packet_envelope(&with_trailer, Some(fp)),
        Err(HandoffFormatError::LengthMismatch { .. })
    ));

    // Helper to re-seal header CRC32C after mutating header fields directly
    let reseal_hdr = |buf: &mut [u8]| {
        let c = crc32c(&buf[..156]);
        buf[156..160].copy_from_slice(&c.to_le_bytes());
    };

    // 3. Flipped version = 2
    let mut bad_ver = pkt.clone();
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    reseal_hdr(&mut bad_ver);
    assert!(matches!(
        validate_handoff_packet_envelope(&bad_ver, Some(fp)),
        Err(HandoffFormatError::UnsupportedVersion { got: 2, expected: 1 })
    ));

    // 4. Unknown flags bit (1 << 5)
    let mut bad_flags = pkt.clone();
    bad_flags[12..16].copy_from_slice(&(1u32 << 5).to_le_bytes());
    reseal_hdr(&mut bad_flags);
    assert!(matches!(
        validate_handoff_packet_envelope(&bad_flags, Some(fp)),
        Err(HandoffFormatError::InvalidHeaderField("flags"))
    ));

    // 5. Biphasic mode with HANDOFF_FLAG_BIPHASIC_KV cleared
    let mut missing_bi_flag = pkt.clone();
    missing_bi_flag[12..16].copy_from_slice(&0u32.to_le_bytes());
    reseal_hdr(&mut missing_bi_flag);
    assert!(matches!(
        validate_handoff_packet_envelope(&missing_bi_flag, Some(fp)),
        Err(HandoffFormatError::InvalidHeaderField("flags_biphasic_kv"))
    ));

    // 5b. Non-biphasic mode (RhtInt8) with HANDOFF_FLAG_BIPHASIC_KV set -> rejected (Haiku L2)
    let (_, rht_pkt) = assemble_handoff_packet(
        0,
        fp,
        KvQuantMode::RhtInt8,
        128,
        10,
        &footers,
        b"payload-bytes-ok",
        7,
        100,
    )
    .unwrap();
    let mut spurious_bi_flag = rht_pkt;
    spurious_bi_flag[12..16].copy_from_slice(&HANDOFF_FLAG_BIPHASIC_KV.to_le_bytes());
    reseal_hdr(&mut spurious_bi_flag);
    assert!(matches!(
        validate_handoff_packet_envelope(&spurious_bi_flag, Some(fp)),
        Err(HandoffFormatError::InvalidHeaderField("flags_biphasic_kv"))
    ));

    // 6. seq_len = 0
    let mut zero_seq = pkt.clone();
    zero_seq[24..32].copy_from_slice(&0u64.to_le_bytes());
    reseal_hdr(&mut zero_seq);
    assert!(matches!(
        validate_handoff_packet_envelope(&zero_seq, Some(fp)),
        Err(HandoffFormatError::InvalidHeaderField("seq_len"))
    ));

    // 7. payload_bytes > HANDOFF_MAX_PAYLOAD_BYTES
    let mut huge_payload = pkt.clone();
    huge_payload[56..64].copy_from_slice(&(HANDOFF_MAX_PAYLOAD_BYTES + 1).to_le_bytes());
    reseal_hdr(&mut huge_payload);
    assert!(matches!(
        validate_handoff_packet_envelope(&huge_payload, Some(fp)),
        Err(HandoffFormatError::InvalidHeaderField("payload_bytes"))
    ));

    // 8. Mismatched deltanet_layer_count (29 in payload vs 30 in header)
    let (vhdr, vfooters, _) = validate_handoff_packet_envelope(&pkt, Some(fp)).unwrap();
    let short_layers = &deltanet_layers[..29];
    assert!(matches!(
        verify_deltanet_layers_against_footers(&vhdr, &vfooters, short_layers),
        Err(HandoffFormatError::DeltaNetLayerCountMismatch { header: 30, payload: 29 })
    ));

    // 9. Single bit flip inside 1 of 30 DeltaNet Conv1D states!
    let mut flipped_conv = deltanet_layers.clone();
    flipped_conv[27].1[11] ^= 0x01;
    assert!(matches!(
        verify_deltanet_layers_against_footers(&vhdr, &vfooters, &flipped_conv),
        Err(HandoffFormatError::DeltaNetLayerDigestMismatch { index: 27, layer_index: 27 })
    ));

    // 10. Tainted handoff -> clean persistence attempt must be blocked
    assert!(propagate_handoff_taint(false, true));
    assert!(!handoff_allows_clean_persistence(
        ProviderOrigin::LocalAirGapped,
        TaintLevel::Clean,
        true
    ));

    // 11. Path traversal & confinement variants: unconstrained //etc/passwd and //proc/self must fail
    assert!(matches!(
        validate_confined_handoff_path(Path::new("//etc/passwd"), None),
        Err(RadixStoreError::ConfinedPathRejected(_))
    ));
    assert!(matches!(
        validate_confined_handoff_path(Path::new("//proc/self/environ"), None),
        Err(RadixStoreError::ConfinedPathRejected(_))
    ));
    assert!(matches!(
        validate_confined_handoff_path(Path::new("a/../../b.dhhand"), None),
        Err(RadixStoreError::ConfinedPathRejected(_))
    ));
    let _ = (HandoffHeader::from_le_bytes, decode_handoff_kv_quant_mode, decode_handoff_packet);
}

#[test]
fn probe_r4_adversarial_empty_min_ngram_identical_flood_oscillation_and_t_gt_0_support() {
    // 1. Empty ring
    let empty = PromptLookupRing::new();
    let p_empty = empty.propose_with_confidence(2, 6);
    assert_eq!(p_empty.len, 0);

    // 2. min_ngram > seq_len
    let mut short = PromptLookupRing::new();
    short.ingest_slice(&[1, 2, 3]);
    let p_short = short.propose_with_confidence(6, 4);
    assert_eq!(p_short.len, 0);

    // 3. All-identical token flood wrapping past 16K ring
    let mut flood = PromptLookupRing::new();
    for _ in 0..(PROMPT_LOOKUP_WINDOW + 2048) {
        flood.push_token(42);
    }
    let p_flood = flood.propose_with_confidence(2, 8);
    assert!(p_flood.len >= 1);
    assert!(p_flood.as_slice().iter().all(|&t| t == 42));
    assert!(p_flood.probs_slice().iter().all(|&p| p.is_finite() && p > 0.0 && p <= 1.0));

    // 4. SpeculativeMissGate oscillation across 0.78 and 0.60
    let mut mg = SpeculativeMissGate::with_initial_and_alpha(0.78, 1.0);
    assert_eq!(mg.max_verify_width(12), 12);
    mg.observe_ratio(0.7799);
    assert_eq!(mg.max_verify_width(12), 2);
    mg.observe_ratio(0.60);
    assert_eq!(mg.max_verify_width(12), 2);
    mg.observe_ratio(0.5999);
    assert_eq!(mg.max_verify_width(12), 1);
    mg.observe_ratio(0.78);
    assert_eq!(mg.max_verify_width(12), 12);

    // 5. T > 0 PointMass exact verification when draft has 0 probability under target
    // (draft = 0, target = [0.0, 0.5, 0.5, 0.0]) -> must reject draft 100% and sample 1 or 2!
    let p_zero_support = [0.0f64, 0.5, 0.5, 0.0];
    let p_next = [0.25f64; 4];
    let mut rng = 0x9988_7766_5544_3322u64;
    let mut c1 = 0usize;
    let mut c2 = 0usize;
    for _ in 0..2000 {
        let out = speculative_verify_sam_point_mass_exact(&[0], &[&p_zero_support, &p_next], 0.9, &mut rng)
            .unwrap();
        assert_eq!(out.accepted_drafts, 0);
        assert_eq!(out.emitted_tokens.len(), 1);
        match out.emitted_tokens[0] {
            1 => c1 += 1,
            2 => c2 += 1,
            other => panic!("impossible token {other} emitted with 0 target prob"),
        }
    }
    assert!(c1 > 800 && c2 > 800, "c1={c1} c2={c2}");
}
