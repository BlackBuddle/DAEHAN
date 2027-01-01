#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Black-box acceptance suite for DAEHAN v4.0 R3 (Portable State Handoff `DHHAND01`):
//! - `assemble_handoff_packet` / `validate_handoff_packet_envelope` / `encode_handoff_packet` /
//!   `decode_handoff_packet` round-trip (`KV` + biphasic pages + `30L Gated DeltaNet` +
//!   `DeltaNetFooterSummary` + `token_ids`)
//! - SHA-256 tamper rejection across header, DeltaNet footer table, DeltaNet layer state, and KV payload
//! - `0`-prefill continuation round-trip via `NativeDaehanBackend` & `HeterogeneousInferenceEngine`
//!   (restored `seq_pos`, seeded `PromptLookupRing`, exact-prefix & suffix continuation, monotonic `tainted`)
//! - Confined path traversal rejection (`..` segments)

use std::fs;
use std::path::{Path, PathBuf};

use daehan_contract::{
    assemble_handoff_packet, build_deltanet_footer, validate_handoff_packet_envelope,
    verify_deltanet_layers_against_footers, HandoffFormatError, KvQuantMode, HANDOFF_FLAG_TAINTED,
    HANDOFF_HEADER_BYTES, HANDOFF_MAGIC,
};
use daehan_core::{BackendChatMessage, BackendChatRole, BackendInferRequest};
use daehan_cortex_gpu::{BiphasicPagedLayerSnapshot, PrefixStateSnapshot};
use daehan_slab::{convert_safetensors_to_daehan, emit_deterministic_4l_fixture};
use daehand::radix_store::{
    decode_handoff_packet, encode_handoff_packet, read_handoff_packet_verified,
    validate_confined_handoff_path, write_handoff_packet_atomic, HandoffExportOptions,
    RadixStoreError,
};
use daehand::{HeterogeneousInferenceEngine, NativeDaehanBackend};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("v4_r3_handoff_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn build_4l_model_dir(root: &Path) -> PathBuf {
    let fix_dir = root.join("fix_4l");
    let mod_dir = root.join("mod_4l");
    emit_deterministic_4l_fixture(&fix_dir).expect("emit 4L fixture");
    convert_safetensors_to_daehan(&fix_dir, &mod_dir, 0.5).expect("convert 4L");
    mod_dir
}

fn make_30l_biphasic_snapshot(fp: u32, seq_len: usize) -> PrefixStateSnapshot {
    let deltanet_layers = (0..30u16)
        .map(|l| {
            let conv = vec![(l as u8).wrapping_add(0x11); 64];
            let state = vec![(l as u8).wrapping_add(0x41); 256];
            (l, conv, state)
        })
        .collect();
    let gqa_kv_layers = (0..10u16)
        .map(|l| (l, vec![(l as u8) + 1; 128], vec![(l as u8) + 2; 128]))
        .collect();
    let biphasic_kv_layers = vec![BiphasicPagedLayerSnapshot {
        layer_idx: 3,
        page_dtypes: vec![1, 5],
        page_valid_tokens: vec![256, 64],
        page_payloads: vec![vec![0xAAu8; 64], vec![0xBBu8; 32]],
    }];
    let mut s = PrefixStateSnapshot {
        model_fingerprint_crc32c: fp,
        seq_len,
        token_ids: (100..100 + seq_len as u32).collect(),
        kv_quant_mode: KvQuantMode::BiphasicQ3,
        gqa_kv_layers,
        gqa_kv_scales: vec![(0, vec![0x10; 16], vec![0x20; 16])],
        gqa_kv_fallback: vec![],
        biphasic_kv_layers,
        deltanet_layers,
        ple_conv_state: vec![0x55; 32],
        qsa_k_blocks: vec![0x66; 24],
        last_hidden_bytes: vec![0x77; 128],
        mtp_seq_pos: 0,
        mtp_companion: None,
        snapshot_crc32c: 0,
    };
    s.snapshot_crc32c = s.compute_crc32c();
    s
}

#[test]
fn r3_dhhand01_wire_roundtrip_30l_deltanet_and_biphasic_kv() {
    let fp = 0xDEAD_BEEF;
    let seq_len = 320;
    let snap = make_30l_biphasic_snapshot(fp, seq_len);
    let opts = HandoffExportOptions {
        tainted: false,
        source_session_hash: 0x0102_0304_0506_0708,
        created_unix_secs: 1_770_000_000,
        boundary_deviations_q16: vec![42; 30],
    };
    let (hdr, packet) = encode_handoff_packet(&snap, &opts).expect("encode DHHAND01");
    assert_eq!(hdr.magic, HANDOFF_MAGIC);
    assert_eq!(hdr.deltanet_layer_count, 30);
    assert_eq!(hdr.gqa_layer_count, 10);
    assert_eq!(hdr.seq_len, seq_len as u64);
    assert!(hdr.is_biphasic_kv());
    assert!(hdr.has_ple());
    assert!(hdr.has_qsa());
    assert!(!hdr.is_tainted());
    assert!(packet.len() > HANDOFF_HEADER_BYTES + 30 * 64);

    let (env_hdr, env_footers, _) =
        validate_handoff_packet_envelope(&packet, Some(fp)).expect("validate envelope");
    assert_eq!(env_hdr, hdr);
    assert_eq!(env_footers.len(), 30);

    let decoded = decode_handoff_packet(&packet, Some(fp), Some(KvQuantMode::BiphasicQ3))
        .expect("decode DHHAND01");
    assert_eq!(decoded.snapshot, snap);
    assert_eq!(decoded.deltanet_footers.len(), 30);
}

#[test]
fn r3_dhhand01_sha256_tamper_rejection_across_all_regions() {
    let fp = 0xCAFE_BABE;
    let snap = make_30l_biphasic_snapshot(fp, 64);
    let (_, packet) = encode_handoff_packet(&snap, &HandoffExportOptions::default()).unwrap();

    // 1. Mutate 1 byte in header -> must fail closed (HeaderCrcMismatch)
    let mut bad_hdr = packet.clone();
    bad_hdr[25] ^= 0x01;
    assert!(decode_handoff_packet(&bad_hdr, Some(fp), None).is_err());

    // 2. Mutate 1 byte in DeltaNet footer table -> must fail closed (DeltaNetTableDigestMismatch)
    let mut bad_footer = packet.clone();
    bad_footer[HANDOFF_HEADER_BYTES + 8] ^= 0x80;
    assert!(matches!(
        decode_handoff_packet(&bad_footer, Some(fp), None),
        Err(RadixStoreError::HandoffFormat(
            HandoffFormatError::DeltaNetTableDigestMismatch
        ))
    ));

    // 3. Mutate 1 byte in payload (covers KV / DeltaNet state bytes) -> PayloadDigestMismatch
    let payload_off = HANDOFF_HEADER_BYTES + 30 * 64;
    let mut bad_kv_payload = packet.clone();
    bad_kv_payload[payload_off + 24] ^= 0x01;
    assert!(matches!(
        decode_handoff_packet(&bad_kv_payload, Some(fp), None),
        Err(RadixStoreError::HandoffFormat(
            HandoffFormatError::PayloadDigestMismatch
        ))
    ));

    // Mutate tail of payload (DeltaNet region in encoded snapshot) -> PayloadDigestMismatch
    let mut bad_dn_payload = packet.clone();
    let tail_idx = bad_dn_payload.len() - 40;
    bad_dn_payload[tail_idx] ^= 0x40;
    assert!(matches!(
        decode_handoff_packet(&bad_dn_payload, Some(fp), None),
        Err(RadixStoreError::HandoffFormat(
            HandoffFormatError::PayloadDigestMismatch
        ))
    ));

    // 4. Even with a re-sealed packet SHA-256, mutating 1 byte of a DeltaNet layer's state must
    // fail per-layer SHA-256 check (`DeltaNetLayerDigestMismatch`)!
    let mut tampered_dn_layers = snap.deltanet_layers.clone();
    tampered_dn_layers[14].2[5] ^= 0x01;
    let footers: Vec<_> = snap
        .deltanet_layers
        .iter()
        .map(|(l, c, s)| build_deltanet_footer(64, u32::from(*l), true, c, s, 0))
        .collect();
    let (hdr_direct, pkt_direct) = assemble_handoff_packet(
        HANDOFF_FLAG_TAINTED,
        fp,
        KvQuantMode::BiphasicQ3,
        64,
        10,
        &footers,
        b"synthetic-payload",
        1,
        1,
    )
    .unwrap();
    let (vhdr, vfooters, _) = validate_handoff_packet_envelope(&pkt_direct, Some(fp)).unwrap();
    assert_eq!(vhdr, hdr_direct);
    assert!(matches!(
        verify_deltanet_layers_against_footers(&vhdr, &vfooters, &tampered_dn_layers),
        Err(HandoffFormatError::DeltaNetLayerDigestMismatch {
            index: 14,
            layer_index: 14
        })
    ));

    // 5. Wrong fingerprint or pinned KV mode -> rejected
    assert!(decode_handoff_packet(&packet, Some(0x1234_5678), None).is_err());
    assert!(decode_handoff_packet(&packet, Some(fp), Some(KvQuantMode::RhtInt8)).is_err());
}

#[test]
fn r3_zero_prefill_continuation_and_prompt_lookup_seeding() {
    let tmp = TempDirGuard::new("zero_prefill");
    let mod_dir = build_4l_model_dir(tmp.path());
    let handoff_file = tmp.path().join("session.dhhand");

    let mut eng_a = HeterogeneousInferenceEngine::load(&mod_dir, true, 256).unwrap();
    eng_a.set_speculative_decoding_enabled(false);
    let rep_prompt = "alpha beta gamma delta alpha beta gamma delta alpha beta gamma";
    let t_a = eng_a
        .run_prompt_turn(Some("sys"), rep_prompt, 4, 0.0, false)
        .expect("eng_a turn");
    assert!(t_a.generated_tokens >= 1);

    let snap = eng_a
        .export_live_prefix_snapshot_for_handoff()
        .expect("export live prefix snapshot");
    let expected_seq_len = snap.seq_len;
    assert!(expected_seq_len > 0);
    assert_eq!(snap.token_ids.len(), expected_seq_len);

    let sum = write_handoff_packet_atomic(
        &handoff_file,
        &snap,
        &HandoffExportOptions {
            tainted: false,
            source_session_hash: 0xAA55,
            created_unix_secs: 1_770_000_123,
            boundary_deviations_q16: vec![],
        },
    )
    .expect("write handoff file");
    assert_eq!(sum.seq_len, expected_seq_len);
    assert!(!sum.tainted);

    let decoded =
        read_handoff_packet_verified(&handoff_file, Some(eng_a.model_fingerprint_crc32c()), None)
            .expect("verify handoff file");

    let mut eng_b = HeterogeneousInferenceEngine::load(&mod_dir, true, 256).unwrap();
    eng_b.set_speculative_decoding_enabled(false);
    eng_b
        .import_prefix_snapshot_for_handoff(decoded.snapshot, false)
        .expect("import handoff snapshot into eng_b");
    let reexported_snap = eng_b
        .export_live_prefix_snapshot_for_handoff()
        .expect("re-export live snapshot from eng_b");
    assert_eq!(reexported_snap.seq_len, expected_seq_len);
    assert!(!eng_b.is_handoff_tainted());
    let pl_prop = eng_b.prompt_lookup_ring().propose_with_confidence(2, 4);
    assert!(
        eng_b.prompt_lookup_ring().total_ingested() >= expected_seq_len as u64,
        "PromptLookupRing must be seeded from imported snapshot"
    );
    let _ = pl_prop;

    let cont_a = eng_a
        .run_prompt_turn(Some("sys"), rep_prompt, 3, 0.0, false)
        .expect("cont_a");
    let cont_b = eng_b
        .run_prompt_turn(Some("sys"), rep_prompt, 3, 0.0, false)
        .expect("cont_b");
    assert_eq!(cont_b.generated_ids, cont_a.generated_ids);

    let ext_prompt = format!("{rep_prompt} epsilon zeta");
    let suf_a = eng_a
        .run_prompt_turn(Some("sys"), &ext_prompt, 3, 0.0, false)
        .expect("suf_a");
    let suf_b = eng_b
        .run_prompt_turn(Some("sys"), &ext_prompt, 3, 0.0, false)
        .expect("suf_b");
    assert_eq!(suf_b.generated_ids, suf_a.generated_ids);
}

#[test]
fn r3_native_backend_handoff_and_taint_monotonicity() {
    let tmp = TempDirGuard::new("taint_mono");
    let mod_dir = build_4l_model_dir(tmp.path());
    let rep_prompt = "alpha beta gamma delta alpha beta gamma delta alpha beta gamma";

    let backend_a = NativeDaehanBackend::load(&mod_dir, true, 256).unwrap();
    let backend_b = NativeDaehanBackend::load(&mod_dir, true, 256).unwrap();
    let req = BackendInferRequest {
        model_id: "default".to_owned(),
        messages: vec![BackendChatMessage::new(BackendChatRole::User, rep_prompt)],
        max_tokens: 3,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: vec![],
        tools: vec![],
        tool_choice: Default::default(),
        seed: None,
        enable_thinking: false,
        top_logprobs: 0,
        allowed_token_ids: vec![],
        gbnf_grammar: None,
    };
    let _ = daehan_core::InferenceBackendPort::infer(&backend_a, &req).expect("backend_a infer");
    let tainted_file = tmp.path().join("tainted.dhhand");
    let exp_tainted = backend_a
        .export_session_handoff(&tainted_file, true, 99)
        .expect("export tainted");
    assert!(exp_tainted.tainted);

    let imp_tainted = backend_b
        .import_session_handoff(&tainted_file)
        .expect("import tainted");
    assert!(imp_tainted.tainted);

    let reexported_file = tmp.path().join("reexported.dhhand");
    let reexp = backend_b
        .export_session_handoff(&reexported_file, false, 100)
        .expect("reexport");
    assert!(
        reexp.tainted,
        "taint must propagate monotonically across handoff re-export"
    );
}

#[test]
fn r3_biphasic_q3_handoff_roundtrip() {
    let tmp = TempDirGuard::new("biphasic_handoff");
    let mod_dir = build_4l_model_dir(tmp.path());
    let rep_prompt = "alpha beta gamma delta alpha beta gamma delta alpha beta gamma";

    let mut eng_bi = HeterogeneousInferenceEngine::load(&mod_dir, true, 256).unwrap();
    eng_bi.set_kv_quant_mode(KvQuantMode::BiphasicQ3).unwrap();
    eng_bi.run_prompt_turn(None, rep_prompt, 4, 0.0, false).unwrap();
    let bi_snap = eng_bi.export_live_prefix_snapshot_for_handoff().unwrap();
    assert_eq!(bi_snap.kv_quant_mode, KvQuantMode::BiphasicQ3);
    let (bi_hdr, bi_pkt) = encode_handoff_packet(&bi_snap, &HandoffExportOptions::default()).unwrap();
    assert!(bi_hdr.is_biphasic_kv());
    let bi_dec = decode_handoff_packet(&bi_pkt, Some(eng_bi.model_fingerprint_crc32c()), None).unwrap();
    let mut eng_bi2 = HeterogeneousInferenceEngine::load(&mod_dir, true, 256).unwrap();
    eng_bi2.import_prefix_snapshot_for_handoff(bi_dec.snapshot, false).unwrap();
    assert_eq!(eng_bi2.kv_quant_mode(), KvQuantMode::BiphasicQ3);
}

#[test]
fn r3_confined_path_traversal_rejection() {
    assert!(validate_confined_handoff_path(Path::new("../escape.dhhand"), None).is_err());
    assert!(validate_confined_handoff_path(Path::new("sub/../../escape.dhhand"), None).is_err());
    assert!(validate_confined_handoff_path(Path::new(""), None).is_err());

    let tmp = TempDirGuard::new("confined");
    let snap = make_30l_biphasic_snapshot(0x1111_2222, 8);
    let outside = PathBuf::from("../outside_escape.dhhand");
    assert!(matches!(
        write_handoff_packet_atomic(&outside, &snap, &HandoffExportOptions::default()),
        Err(RadixStoreError::ConfinedPathRejected(_))
    ));
    let _ = tmp.path();
}
