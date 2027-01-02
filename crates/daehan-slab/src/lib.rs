#![deny(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `2 MiB` `MADV_HUGEPAGE` SuperSlab arena, canonical `DHSLAB02` loader ($O(1)$ `ExpertSubSlice`,
//! `PleLookupPort`, `DeltaNetFooterSummary`), reader-refcounted `EpochSlabStore` hot-swap,
//! `L3SentinelBudget`, zero-alloc `KvPrefixRing`, and quarantined `AVX-512 VBMI+VNNI` -> `AVX2` ->
//! `Scalar` `1.65-bit` 64-entry VQ-LUT & `1.58-bit` ternary sentinel LUT kernels.
//!
//! `#[allow(unsafe_code)]` is strictly quarantined to `aligned_arena.rs`, `simd_avx2.rs`, and `simd_avx512.rs`.

pub use daehan_contract;
pub use daehan_core;
pub use daehan_core::WORKSPACE_VERSION;

pub mod aligned_arena;
pub mod checkpoint_stream;
pub mod cold_pool;
pub mod compact_arena;
pub mod dense_ffn;
pub mod direct_mount;
pub mod direct_mount_gguf;
pub mod direct_mount_types;
pub mod embed_cache;
pub mod fp8_stream;
pub mod gguf_import;
pub mod gsq_iq;
pub mod nocow_arena;
pub mod nvme_tier3_prefetch;
pub mod pack_slab;
pub mod ple_store;
pub mod residency_guard;
pub mod reuse_artifacts;
pub mod sensory_multi_ring;
pub mod simd_avx2;
pub mod simd_avx512;
pub mod simd_q4;
pub mod simd_q4_types;
pub mod slab_store;
pub mod sleep_bank;
pub mod universal_import;
pub mod virtual_moe;
pub mod vision_stream;

pub use aligned_arena::{
    apply_worker_thread_affinity_and_nice, probe_and_prepare_nocow_arena_os,
    read_linux_anon_hugepages_kb, read_linux_vma_anon_hugepages_kb, AlignedArena, ArenaError,
    DirectArenaReader, DirectArenaWriter, DirectBatchReadTelemetry, DirectBatchWriteTelemetry,
    DirectIoBackendKind, DirectIoError, DirectReadReq, DirectWriteReq, NocowArenaOsProbeReport,
    ReadOnlyFileMmap, SharedMemoryArena, SharedMemoryError, WorkerThreadControlReport,
    CACHELINE_ALIGN, HUGEPAGE_ALIGN, MAX_DIRECT_READ_BYTES,
};
pub use checkpoint_stream::{
    convert_safetensors_to_daehan, convert_safetensors_to_daehan_with_options,
    emit_deterministic_4l_fixture, eval_cold_expert_vq_ffn_slice, pack_cold_expert_vq_ffn,
    CheckpointModelConfig, ConversionReport, ConvertQuantOptions, SafetensorsDirectoryStreamer,
    TrunkQuantPolicy, MIXED_Q4K_MIN_ELEMS, STREAM_READ_CHUNK_BYTES,
};
pub use cold_pool::{
    default_cold_pool_workers_for_logical_cpus, ColdExpertWorkerPool, ColdI8ExpertMmapStore,
    ColdTurnSpinGuard, RtCoreIsolationMask, CPU_PSI_SPIN_YIELD_THRESHOLD_PCT, MAX_COLD_POOL_BATCH,
    MAX_SPEC_BATCH_TOKENS, MAX_SPEC_BATCH_TOKENS_EXTENDED, SPIN_CEILING_US,
};
pub use compact_arena::{
    eval_compact_expert_record_into, eval_raw_i8_expert_reference_into,
    pack_compact_expert_record, validate_compact_expert_record, CompactArenaError,
    CompactExpertArena, CompactExpertHeader, CompactExpertRecord, RawI8ExpertView,
    COMPACT_EXPERT_HEADER_SIZE, COMPACT_EXPERT_MAGIC, COMPACT_EXPERT_VERSION,
    COMPACT_FLAG_SCALE_IDX_U16,
};
pub use gsq_iq::{
    gsq_iq_row_dot_q8_sb_f32, gsq_iq_row_dot_q8_sb_q24_40, iq2_s_block_weighted_dot_i32,
    iq2_s_dequantize_block_256, iq2_s_grid_entry, iq2_s_quantize_block_256,
    iq3_s_block_weighted_dot_i32, iq3_s_dequantize_block_256, iq3_s_grid_entry,
    iq3_s_quantize_block_256, iq3_xxs_block_weighted_dot_i32, iq3_xxs_dequantize_block_256,
    iq3_xxs_grid_entry, iq3_xxs_quantize_block_256, ksigns_from_7bit, GsqIqFormat,
    GSQ_SUPERBLOCK_WEIGHTS, IQ2_S_SUPERBLOCK_BYTES, IQ3_S_SUPERBLOCK_BYTES,
    IQ3_XXS_SUPERBLOCK_BYTES,
};
pub use embed_cache::{
    plan_elastic_ram_budget, ElasticRamBudgetDecision, TokenEmbedCache, TokenEmbedCacheStats,
    DEFAULT_EMBED_HOT_CACHE_MAX_BYTES, DEFAULT_EMBED_HOT_CACHE_TOKENS, QWEN4_TOKEN_EMBED_HIDDEN,
    QWEN4_TOKEN_EMBED_VOCAB, TARGET_NVME_MISS_RATE_CEILING,
};
pub use dense_ffn::{
    eval_dense_ffn_i8_into, eval_dense_ffn_multi_token_i8_into, eval_dense_geglu_i8_into,
    eval_dense_swiglu_i8_into, DenseFfnError, DenseFfnScratch, DenseI8MatrixView,
};
pub use direct_mount::{
    ggml_type_to_layout_tag, inspect_dhhot_dir_header_only, inspect_gguf_file_header_only,
    inspect_header_only, inspect_safetensors_dir_header_only, safetensors_dtype_to_layout_tag,
    DirectHeaderCheckReport, DirectMountError, DirectSafetensorsMount, DirectSourceKind,
};
pub use fp8_stream::{
    apply_fp8_scales_to_subrange, parse_optional_fp8_weight_block_size, resolve_fp8_block_size,
    resolve_ple_shared_scale_name, validate_fp8_scale_meta, Fp8ScaleCache,
};
pub use gguf_import::{
    build_synthetic_gguf_bytes, import_gguf_model, parse_gguf_file, parse_gguf_header,
    parse_gguf_header_with_file_size, synthesize_tokenizer_codec_from_gguf,
    synthesize_tokenizer_json_from_gguf, GgufImportError, GgufImportMode, GgufImportOptions,
    GgufImportReport, GgufMetadataValue, GgufMmapModel, GgufParsedHeader, SyntheticGgufSpec,
    GGUF_MAX_ARRAY_ELEMENTS, MAX_GGUF_STREAM_RAM_BYTES,
};
pub use nocow_arena::{
    probe_report_permits_persistent_nocow, resolve_xdg_hippocampus_dir, DailyTbwBudgetGuard,
    DiscoveredRawPartition, HippocampusDiscoveryConfig, HippocampusDiscoveryReport,
    HippocampusProbeBackend, HippocampusWriteOutcome, NocowArenaError, OsHippocampusProbeBackend,
    SharedDailyTbwBudgetGuard, TieredHippocampusArena, DEFAULT_HIPPOCAMPUS_PARTLABEL,
    DEFAULT_NOCOW_ARENA_CAPACITY_BYTES, DEFAULT_NOCOW_ARENA_FILENAME, DEFAULT_VOLATILE_RAM_SLOTS,
    MAX_DAILY_NVME_WRITE_BYTES,
};
pub use nvme_tier3_prefetch::{
    accumulate_q24_40_le_f32_bytes, accumulate_q24_40_slice, Tier3NvmePrefetcher,
    Tier3PrefetchConfig, Tier3PrefetchError, Tier3PrefetchTelemetry, Tier3SlabExtent,
    DEFAULT_TIER3_LOOKAHEAD_LAYERS, DEFAULT_TIER3_MAX_CACHED_EXTENTS, TIER3_EXTENT_ALIGN_BYTES,
    TIER3_TEST_EXTENT_ALIGN_BYTES,
};
pub use ple_store::{
    write_dhple001_file, write_dhple001_file_generic, PleDirectStore, PleLookupStats,
    PleStoreError, PLE_MAX_BATCH_SECTORS,
};
pub use residency_guard::{
    ArenaBackingKind, ExclusiveResidencyGuard, ExpertResidencyKey, HostAnonymousSlotPool,
    HostRamSlot, ResidencyGuardError, ResidencySnapshot, ResidencyTier, VramSlot,
};
pub use reuse_artifacts::{
    hardlink_or_copy_verified, verify_and_reuse_dhple001, verify_and_reuse_dhslab02,
    verify_and_reuse_dhvis001_if_present, SlabReuseSpec, DEFAULT_VISION_FILENAME,
};
pub use sensory_multi_ring::{
    parse_sensory_uri, validate_sensory_slot_name, MultiSlotSensoryRing, SensoryFrameSnapshot,
    SensoryRingError, DEFAULT_SENSORY_SLOT_NAMES, SENSORY_MAX_SLOT_PAYLOAD_BYTES,
    SENSORY_MULTI_MAX_SLOTS, SENSORY_MULTI_RING_MAGIC, SENSORY_MULTI_RING_VERSION,
    SENSORY_SLOT_NAME_MAX_BYTES,
};
pub use simd_avx2::{
    build_i16_split_luts, gemv_tiled_scalar_i32, int4_dequant_fma_gemv_checked,
    int4_dequant_fma_gemv_scalar, lut_scratch_len, pack_gemv_tiled_into, packed_gemv_tiled_len,
    prefetch_slice_l2, prefetch_slice_l3, try_iq4_xs_block_weighted_dot_avx2,
    try_iq4_xs_row_dot_q24_40_avx2, try_q4_k_block_weighted_dots_avx2,
    try_q4_k_row_dot_q24_40_avx2, SimdLutBackend, TernaryLutDispatcher, Vq165LutDispatcher,
    AVX2_SLICE_ALIGN_BYTES,
};
pub use simd_avx512::{
    host_supports_avx512_vbmi_vnni, prefetch_slice_l2 as prefetch_slice_l2_avx512,
    prefetch_slice_l3 as prefetch_slice_l3_avx512, try_iq4_xs_block_weighted_dot_avx512,
    try_iq4_xs_row_dot_q24_40_avx512, try_q4_k_block_weighted_dots_avx512,
    try_q4_k_row_dot_q24_40_avx512, AVX512_SLICE_ALIGN_BYTES,
};
pub use simd_q4::{
    decode_cold_expert_q4_header, decode_f16_mant_exp, decode_f32_mant_exp,
    decode_iq4_xs_subscales, decode_q4_k_scales_mins, eval_cold_expert_q4_ffn_slice,
    eval_cold_expert_q4_ffn_slice_fused_q8_sb_multi_token,
    eval_cold_expert_q4_ffn_slice_multi_token, eval_cold_expert_q4_ffn_slice_q8_sb_multi_token,
    eval_cold_q4_rows_range, eval_cold_q4_rows_range_multi_token, eval_cold_q4_rows_range_q8_sb,
    eval_cold_q4_rows_range_q8_sb_multi_token, eval_fused_gate_up_swiglu_q8_sb_multi_token,
    eval_fused_gate_up_swiglu_q8_sb_shared_scales, iq4_xs_block_weighted_dot_scalar,
    iq4_xs_dequantize_block_256, iq4_xs_quantize_block_256, iq4_xs_quantize_matrix,
    iq4_xs_row_dot_q24_40_scalar, is_cold_expert_q4_ffn_slice, pack_cold_expert_q4_ffn,
    pack_cold_expert_q4_ffn_prequantized, q24_40_term_from_f16_pair, q24_40_term_from_int_dot,
    q4_k_block_weighted_dots_scalar, q4_k_dequantize_block_256, q4_k_quantize_block_256,
    q4_k_quantize_matrix, q4_k_row_dot_q24_40_scalar, q4_packed_row_bytes, q4_quantize_rows_into,
    q4_superblock_bytes, quantize_f32_slice_to_q8_sb_into, scale_i128_to_q24_40_clamped,
    Q4SimdDispatcher, Q8SuperBlock256, FusedGateUpWeights, FusedTokenBatch, F16_ONE_BITS,
    FUSED_ROW_TILE, MAX_FUSED_BATCH_TOKENS,
};
pub use slab_store::{
    deserialize_dhslab02, serialize_dhslab02, serialize_dhslab02_with_topology,
    serialize_single_layer_dhslab02, ColdExpertBuildEntry, ElasticPoolController, EpochSlabStore,
    KvPrefixRing, L3SentinelBudget, LayerSuperSlabBuildEntry, LoadedSuperSlabGeneration,
    PoolDecision, SlabReadGuard, SlabStoreError, DEFAULT_SUPERSLAB_PLE_BYTES,
};
pub use sleep_bank::{
    decode_sleep_slot_payload, deserialize_dhsleep1_generation, encode_sleep_slot_payload_into,
    serialize_dhsleep1_generation, upsert_sleep_slot, EpochSleepBankStore, LoadedSleepGeneration,
    SleepBankAbFile, SleepBankError, SleepCommitReport, SleepGenerationSlot, SleepSlotUpsertOutcome,
    DEFAULT_SLEEP_BANK_FILENAME,
};
pub use universal_import::{
    detect_hf_model_family, emit_synthetic_dense_hf_fixture, emit_synthetic_qwen4_hf_fixture,
    import_huggingface_model, import_universal_source, DetectedModelFamily, ModelArchSidecar,
    UniversalImportOptions, UniversalImportReport, UniversalSourceReport,
    DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
    MODEL_ARCH_SIDECAR_FILENAME,
};
pub use virtual_moe::{
    apply_permutation_to_dense_ffn, compute_cosine_cluster_permutation, eval_dense_ffn_f32_exact,
    eval_dense_ffn_f32_permuted_order, eval_virtual_moe_f32_exact, eval_virtual_moe_f32_raw_sum,
    route_virtual_moe_cosine_topk, slice_and_pack_virtual_moe_layer_q4, VirtualMoeConfig,
    VirtualMoePackedLayer, VirtualMoePermutation, VirtualMoeSlicedExpert,
};
pub use vision_stream::{
    build_vision_image_from_oracle_weights, convert_safetensors_vision_to_daehan,
    emit_deterministic_vision_fixture, VisionConversionReport, VisionModelConfig,
};
