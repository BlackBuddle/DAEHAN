// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2 integration tests for `M02` (`DHHOT002` v4 `4096 B` sector alignment) and `M03`
//! (generalized `DHPLE001` `head_dim`/`total_heads` + `SparseTableKind`).

use daehan_contract::{
    align_payload_offset_for_abi, compute_hot_tensor_payload_crc32c, encode_ple_shard_table,
    finalize_ple_sector_for_head_dim, ple_row_disk_location, validate_hot_weights_image,
    validate_ple_image, validate_ple_metadata, HotFormatError, HotTensorDescriptor, HotTensorDtype,
    HotTensorRole, HotWeightsHeader, PleFileHeader, PleFormatError, PleQuantKind,
    PleShardDescriptor, SparseTableKind, DAEHAN_HOT_ABI_VERSION, DAEHAN_HOT_ABI_VERSION_V3,
    DAEHAN_HOT_ABI_VERSION_V4, HOT_LAYER_GLOBAL, HOT_PAYLOAD_ALIGN_V4_SECTOR, PLE_HEADER_BYTES,
    PLE_PAYLOAD_OFFSET_BYTES, PLE_QWEN4_HEAD_OFFSETS, PLE_QWEN4_HEAD_VOCAB_SIZES,
    PLE_QWEN4_LAYER_MULTIPLIERS, PLE_SECTOR_BYTES, PLE_SECTOR_TRAILER_OFFSET,
    PLE_SHARD_TABLE_BYTES,
};

#[test]
fn test_hot_weights_v4_sector_4096_alignment_mode() {
    assert_eq!(HOT_PAYLOAD_ALIGN_V4_SECTOR, 4096);
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION, 65), Some(128));
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION_V3, 128), Some(128));
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION_V4, 128), Some(4096));
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION_V4, 4096), Some(4096));
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION_V4, 4097), Some(8192));
    assert_eq!(align_payload_offset_for_abi(DAEHAN_HOT_ABI_VERSION_V4, u64::MAX), None);

    let f32_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut hdr_v4 = HotWeightsHeader::new(
        248_320, 40, 4, 2048, 512, 16, 2, 256, 64, 16, 32, 128, 4, 256, 8, 10_000_000.0, 1, 1,
    );
    hdr_v4.abi_version = DAEHAN_HOT_ABI_VERSION_V4;
    hdr_v4.header_crc32c = hdr_v4.compute_crc32c();

    let desc_ok = HotTensorDescriptor::new(
        HOT_LAYER_GLOBAL,
        HotTensorRole::FinalNorm,
        HotTensorDtype::F32,
        0,
        1,
        4,
        4096,
        f32_data.len() as u64,
        0,
        0,
        compute_hot_tensor_payload_crc32c(&f32_data, &[]),
    );
    let mut img = vec![0u8; 4096 + 64];
    img[0..64].copy_from_slice(&hdr_v4.to_le_bytes());
    img[64..128].copy_from_slice(&desc_ok.to_le_bytes());
    img[4096..4096 + f32_data.len()].copy_from_slice(&f32_data);
    let (parsed_hdr, parsed_descs) =
        validate_hot_weights_image(&img).expect("v4 4096B-aligned image valid");
    assert_eq!(parsed_hdr.abi_version, DAEHAN_HOT_ABI_VERSION_V4);
    assert_eq!(parsed_descs.len(), 1);

    let desc_bad = HotTensorDescriptor::new(
        HOT_LAYER_GLOBAL,
        HotTensorRole::FinalNorm,
        HotTensorDtype::F32,
        0,
        1,
        4,
        128,
        f32_data.len() as u64,
        0,
        0,
        compute_hot_tensor_payload_crc32c(&f32_data, &[]),
    );
    img[64..128].copy_from_slice(&desc_bad.to_le_bytes());
    assert!(matches!(
        validate_hot_weights_image(&img),
        Err(HotFormatError::UnalignedPayload {
            index: 0,
            offset: 128,
            align: 4096,
        })
    ));
}

#[test]
fn test_dhple001_generic_heads_head_dim_and_sparse_table_kind() {
    assert_eq!(SparseTableKind::from_u8(1), Some(SparseTableKind::HashedNgramPle));
    assert_eq!(SparseTableKind::from_u8(2), Some(SparseTableKind::DeepSeekEngram));
    assert_eq!(SparseTableKind::from_u8(9), None);
    assert_eq!(SparseTableKind::DeepSeekEngram.as_str(), "DeepSeekEngram");

    let quant = PleQuantKind::Nf4G32;
    let head_dim = 256u32;
    let total_heads = 64u32;
    let rps = quant.rows_per_sector_for_head_dim(head_dim).expect("rps") as u64;
    let row_bytes = quant.row_bytes_for_head_dim(head_dim).expect("row_bytes");
    assert_eq!(row_bytes, 128 + 2 + 4);
    assert_eq!(rps, (PLE_SECTOR_TRAILER_OFFSET / row_bytes) as u64);

    let total_rows = 50u64;
    let total_sectors = total_rows.div_ceil(rps);
    let shards = vec![PleShardDescriptor {
        shard_id: 0,
        row_count: total_rows as u32,
        row_start: 0,
        sector_start: 0,
        sector_count: total_sectors as u32,
        shard_crc32c: 0x1234,
    }];
    let (table_bytes, table_crc) = encode_ple_shard_table(&shards).expect("encode");
    let mut hdr = PleFileHeader::new(
        quant,
        2,
        1,
        total_rows as u32,
        total_rows,
        2,
        128_000,
        PLE_QWEN4_LAYER_MULTIPLIERS,
        PLE_QWEN4_HEAD_VOCAB_SIZES,
        PLE_QWEN4_HEAD_OFFSETS,
        table_crc,
    );
    hdr.head_dim = head_dim;
    hdr.total_heads = total_heads;
    hdr.total_sectors = total_sectors;
    hdr.header_crc32c = hdr.compute_crc32c();

    let mut img = vec![
        0u8;
        PLE_PAYLOAD_OFFSET_BYTES as usize + (total_sectors as usize) * PLE_SECTOR_BYTES
    ];
    img[0..PLE_HEADER_BYTES].copy_from_slice(&hdr.to_le_bytes());
    img[PLE_HEADER_BYTES..PLE_HEADER_BYTES + PLE_SHARD_TABLE_BYTES].copy_from_slice(&table_bytes);
    for s in 0..total_sectors {
        let valid = if s + 1 < total_sectors {
            rps as u16
        } else {
            (total_rows - s * rps) as u16
        };
        let mut sec = [0u8; PLE_SECTOR_BYTES];
        finalize_ple_sector_for_head_dim(&mut sec, s as u32, valid, quant, head_dim)
            .expect("finalize generic sector");
        let off = PLE_PAYLOAD_OFFSET_BYTES as usize + (s as usize) * PLE_SECTOR_BYTES;
        img[off..off + PLE_SECTOR_BYTES].copy_from_slice(&sec);
    }

    let (parsed, _) = validate_ple_image(&img).expect("generic DHPLE001 image valid");
    assert_eq!(parsed.head_dim, 256);
    assert_eq!(parsed.total_heads, 64);
    let loc = ple_row_disk_location(&parsed, 49).expect("generic row loc");
    assert_eq!(loc.row_bytes, row_bytes);

    // Invalid generalized geometries MUST fail closed in validate_ple_metadata
    for (bad_dim, bad_heads) in [(24u32, 16u32), (0, 16), (2048, 16), (128, 0), (128, 129)] {
        let mut bad_hdr = hdr.clone();
        bad_hdr.head_dim = bad_dim;
        bad_hdr.total_heads = bad_heads;
        bad_hdr.header_crc32c = bad_hdr.compute_crc32c();
        assert!(matches!(
            validate_ple_metadata(img.len() as u64, &bad_hdr.to_le_bytes(), &table_bytes),
            Err(PleFormatError::InvalidTopology { .. })
        ));
    }
}
