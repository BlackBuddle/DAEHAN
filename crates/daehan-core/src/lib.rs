#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure domain math (HPE-BrainOS v3.1 `36` golden vectors, `10 ms` 4-Queue Lyapunov endocrine
//! solver, Brainstem Hard Clamp, `CacheBlend` stitching, 2-Stage `P8/DeepSleep` GPU Power FSM,
//! scalar `1.65-bit` 64-entry VQ-LUT & `1.58-bit` ternary LUT), deterministic CFG `ActionPacket`
//! validator, and minimal JSON parser (`0` unsafe, `0` OS I/O).

pub use daehan_contract;
pub use daehan_contract::WORKSPACE_VERSION;

pub mod arbiter;
pub mod backend_port;
pub mod cfg_validator;
pub mod colipark;
pub mod deflate;
pub mod draft_vocab;
pub mod family_registry;
pub mod forward_oracle;
pub mod fovea_tiles;
pub mod gbnf_parser;
pub mod gbnf_pda;
pub mod general_90tps;
pub mod host_planner;
pub mod hybrid_radix;
pub mod idle_budget;
pub mod image_codec;
pub mod jpeg_codec;
pub mod json_mini;
pub mod json_schema_gbnf;
pub mod logprob_subspace;
pub mod math;
pub mod motor_sleep;
pub mod multiws_fovea_sched;
pub mod planner_geometry;
pub mod prompt_lookup;
pub mod provider_wire;
pub mod qwen4_policy;
pub mod rht_math;
pub mod route_predictor;
pub mod router_lookahead;
pub mod routing;
pub mod safetensors;
pub mod shared_kv_hub;
pub mod shortlist;
pub mod speculation;
pub mod speculation_gate;
pub mod speculation_sampling;
pub mod systemone;
pub mod thinking_budget;
pub mod thinking_split;
pub mod tokenizer;
pub mod tokenizer_universal;
pub mod tool_call_codec;
pub mod usage_placement;
pub mod vision;

pub use arbiter::{
    parse_arbiter_policy_json, ArbiterActionKind, ArbiterConfig, ArbiterDecision,
    ArbiterPolicyOverride, ArbiterTelemetryInput, ResourceArbiter, ARBITER_CHUNK_BYTES,
    ARBITER_CHUNK_MIB, DEFAULT_EXTERNAL_VRAM_TRIGGER_MIB, DEFAULT_HARD_FLOOR_VRAM_FREE_RATIO,
    DEFAULT_HYSTERESIS_MS, DEFAULT_SOFT_VRAM_FREE_RATIO,
};
pub use idle_budget::{
    compute_coupled_idle_tier_plan, format_user_idle_budget_json, parse_user_idle_budget_json,
    CoupledTierInput, CoupledTierPlan, UserIdleBudget, DEFAULT_IDLE_TIMEOUT_SECS,
    DEFAULT_USER_RESERVE_PCT, MAX_IDLE_TIMEOUT_SECS, MAX_USER_RESERVE_PCT,
    MIN_IDLE_TIMEOUT_SECS, MIN_USER_RESERVE_PCT,
};
pub use backend_port::{
    BackendCapabilities, BackendChatMessage, BackendChatRole, BackendError, BackendFinishReason,
    BackendInferRequest, BackendInferResponse, BackendKind, BackendToolCall, BackendToolDef,
    InferenceBackendPort, ModelDescriptor, StreamTokenChunk, TokenLogprobEntry, ToolChoicePolicy,
};
pub use logprob_subspace::{extract_top_logprobs_subspace, softmax_temp_probs};
pub use cfg_validator::{
    validate_action_packet, CfgValidationError, MAX_MUTATE_PAYLOAD_BYTES,
    MAX_SCRATCH_PAYLOAD_BYTES,
};
pub use forward_oracle::{
    compute_mrope_cos_sin_f32, cosine_similarity_f32, deltanet_conv1d_silu_step_f32,
    fit_vq165_matrix_64, forward_reference_hidden_f32, forward_reference_token_f32,
    gated_deltanet_step_f32, gated_deltanet_step_f32_with_scratch,
    gated_deltanet_step_sigmoid_f32_with_scratch, gqa_attention_step_f32,
    gqa_attention_step_f32_with_scratch, matvec_f32, moe_top_k_weights_f32,
    moe_top_k_weights_into_f32, mrope_pair_axis, mrope_sections_for_half,
    partial_mrope_inplace_f32, partial_rope_inplace_f32, quantize_matrix_symmetric_i8,
    quantize_row_symmetric_i8, rmsnorm_f32, rmsnorm_multihead_f32, rmsnorm_multihead_inplace_f32,
    rope_inplace_f32, sample_token_f32, sample_token_top_p_f32, swiglu_f32,
    ReferenceAttentionWeights,
    ReferenceExpertWeights, ReferenceLayerWeights4L, ReferenceModelConfig, ReferenceModelState4L,
    ReferenceModelWeights4L, MROPE_SECTIONS_QWEN36,
};
pub use general_90tps::{
    chunks_to_global_vq_slots, chunks_to_global_vq_slots_dynamic,
    compute_elastic_active_vram_cap_mib, compute_free_vram_floor_mib,
    compute_free_vram_floor_mib_pct, deltanet_step_2x2, dual_slot_deltanet_verify_and_commit_2x2,
    f32_to_q24_40, plan_dual_slot_deltanet_commit, plan_elastic_chunks, plan_elastic_chunks_capped,
    plan_elastic_chunks_dynamic, plan_elastic_chunks_v37, q24_40_cross_tier_reduce, q24_40_to_f32,
    round_robin_start_layer, static_hot_experts_dynamic, static_hot_experts_per_layer,
    vq165_exp_deterministic_f32, vq165_swiglu_elem_f32, wtinylfu_decay_shift_slice,
    wtinylfu_decay_window, wtinylfu_should_admit, BackgroundReclaimPolicy, CausalOnlineRidgeGate,
    CausalSuffixAutomatonDrafter, DeltaNetCommitAction, ElasticVramPlanInput,
    ElasticVramRetreatDecision, GlobalWTinyLfuTracker, ReclaimDecision, ReclaimSignals,
    CHUNK_BYTES, CHUNK_MIB,
    CPU_ONLY_STEP_WCET_MS, DEFAULT_STATIC_HOT_EXPERTS_PER_LAYER, DEFAULT_VRAM_HEADROOM_PCT,
    GENERAL_90TPS_EXPERTS_PER_LAYER, GENERAL_90TPS_NUM_LAYERS, GENERAL_90TPS_TOTAL_ROUTED_EXPERTS,
    MAX_SLAB_CHUNKS, MAX_VRAM_HEADROOM_PCT, MIN_VRAM_FLOOR_MIB, MIN_VRAM_HEADROOM_PCT,
    PRESSURE_RETREAT_ACTIVE_VRAM_FLOOR_PCT, Q24_40_FRAC_BITS, Q24_40_INV_SCALE_F64,
    Q24_40_MAX_TERMS, Q24_40_SCALE_F64, Q24_40_TERM_MAX_F32, Q24_40_TERM_MAX_I64,
    SAM_BIGRAM_BUCKET_DEPTH, SAM_DEFAULT_MAX_RING, SAM_DEFAULT_MAX_STATES,
    SLOTS_PER_CHUNK_GLOBAL, STEP_WCET_MS, VQFF_CANONICAL_2048_512_BYTES,
};
pub use json_mini::{
    json_escape_str, parse_json, parse_json_strict_unique, JsonError, JsonValue,
};
pub use image_codec::{
    decode_base64, decode_bmp_to_rgb24, decode_data_uri_image, decode_data_uri_payload,
    decode_image_auto, decode_image_bytes, decode_png_to_rgb24, encode_base64, encode_bmp_24,
    encode_png_rgb8, MAX_CODEC_IMAGE_DIM, MAX_PNG_DECOMPRESSED_BYTES,
};
pub use jpeg_codec::{
    apply_exif_orientation_rgb24, build_exif_app1_payload, decode_jpeg_rgb8, decode_jpeg_to_rgb24,
    encode_baseline_jpeg_rgb24, extract_jpeg_exif_orientation, parse_exif_app1_orientation,
    ExifOrientation, EXIF_TAG_ORIENTATION, JPEG_SOI_MAGIC,
};
pub use safetensors::{
    bf16_le_to_f32, decode_tensor_bytes_to_f32, f16_le_to_f32, f32_to_bf16_le, fp8_e4m3fn_to_f32,
    parse_safetensors_header_bytes, parse_safetensors_header_prefix, SafetensorsDtype,
    SafetensorsError, SafetensorsManifest, SafetensorsTensorMeta, MAX_SAFETENSORS_HEADER_BYTES,
};
pub use tokenizer::{
    build_byte_to_unicode, build_unicode_to_byte, check_stop_sequences, extract_tool_calls,
    format_chatml_prompt, format_chatml_prompt_with_thinking, has_unclosed_tool_call,
    parse_structured_tool_calls, safe_utf8_slice, StopMatchOutcome, TokenizerCodec, TokenizerError,
    CHATML_ENDOFTEXT, CHATML_IM_END, CHATML_IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE,
    TOOL_CALL_CLOSE_ALT, TOOL_CALL_OPEN, TOOL_CALL_OPEN_XML,
};
pub use tool_call_codec::{
    format_multiturn_chatml_messages, parse_qwen_xml_tool_call,
    parse_structured_tool_calls_with_policy, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
};
pub use fovea_tiles::{
    ActionRoiHint, FoveaConfig, FoveaTileSelector, TileRect, TileSelectionReport,
    DEFAULT_FOVEA_DIFF_THRESHOLD, DEFAULT_FOVEA_MAX_TILES, DEFAULT_FOVEA_TILE_SIZE,
    DEFAULT_HIGH_MOTION_FALLBACK_RATIO,
};
pub use vision::{
    add_bilinear_pos_embed_f32, apply_vision_rope_token_inplace_f32,
    compute_vision_2d_rope_cos_sin, erf_approx_f64, forward_vision_oracle_f32, gelu_exact_f32,
    gelu_pytorch_tanh_f32, layer_norm_f32, preprocess_image_to_patches,
    PreprocessedVisionPatches, RgbImage, VisionEncodedOutput, VisionOracleBlockWeights,
    VisionOracleConfig, VisionOracleWeights, MAX_PPM_IMAGE_DIM, MAX_PPM_IMAGE_PIXELS,
    VISION_LAYERNORM_EPS, VISION_ROPE_THETA,
};
pub use math::{
    cacheblend_gpu_cost_ms, cacheblend_stitched_recall, cacheblend_stitching,
    colab_marginal_kl_distortion, decode_trit_code, dhslab_layout_efficiency, encode_trit,
    endocrine_controller_step, expected_accepted_tokens, gpu_sleep_power_fsm_step,
    gpu_sleep_power_fsm_step_with_params, l3_budget_clamp, l3_spill_ms, nvme_flush_fraction,
    pack_trits, pack_trits_into, page_read_fraction, pass_latency_ms, psi_yield_schedule,
    retina_emission_fraction, ridge_optimal_k, ternary_dot_i32, ternary_dot_packed_i32,
    unpack_trits_into, vq165_dot_packed_scalar_i32, vq165_gemv_scalar_f32, vq165_pack_row_into,
    vq165_packed_row_bytes, vq165_unpack_row_into, zipf_vram_hit_rate, CacheBlendMetrics,
    DhslabLayoutEfficiency, GpuSleepFsmDecision, LyapunovDeficitQueues, CACHELINE_BYTES_U64, DHSLAB02_DESC_TABLE_BYTES,
    DHSLAB02_PLE_SLOT_BYTES, DHSLAB_MAX_SLABS_CEILING, HUGEPAGE_BYTES_U64, QWEN36_NUM_EXPERTS,
    QWEN36_NUM_LAYERS, QWEN36_ROUTED_TOTAL_PARAMS, TRIT_NEG1, TRIT_POS1, TRIT_RESERVED, TRIT_ZERO,
    VQ165_BLOCK_BYTES, VQ165_BLOCK_WEIGHTS,
};
pub use motor_sleep::{
    calibrate_conformal_anchor_tau_f32, contrastive_margin_loss_and_grad, cosine_margin_gate_f32,
    dhsleep1_geometry_triple, distill_sleep_micro_expert_slot_i8, eval_sleep_micro_expert_into_f32,
    evaluate_metacognitive_rollback, evaluate_motor_reflex_step, is_daehan_virtual_self_device,
    score_sleep_slot_utility, DistilledSleepSlotI8, MetacognitiveRollbackDecision,
    MotorReflexDecision,
};
pub use qwen4_policy::{
    build_ple_layer_multipliers, estimate_qwen4_verify_step_ms, f64_to_f16_clamped_bits,
    qsa_selected_token_count, qwen4_dual_slot_deltanet_commit, splitmix64_step, Hc4MixReference,
    Hc4ScalarOutput, HybridGateDecision, HybridSamMtpGate, Nf4G32Quantizer, PleNgramHasher,
    PleNgramRowCoord, PleRamBudgetDecision, PleRamCachePolicy, Qwen4OnlineRidgePredictor,
    SpecDraftMode, CONSEC_ZERO_BACKOFF_LIMIT, FP16_MAX_F32, FP16_MAX_F64,
    MTP_1L_SHORTLIST_16K_DRAFT_MS, NF4_CODEBOOK_F64, OS_EMERGENCY_RESERVE_MIB,
    PLE_CACHE_SLOT_BYTES, PLE_HEADS_PER_NGRAM, PLE_MAX_CACHE_CAP_MIB, PLE_NGRAM_SIZE,
    PLE_PADDED_VOCAB_ROWS, PLE_ROWS_PER_SHARD, PLE_SHARDS, PLE_SUBARENA_QUANT_MIB,
    QSA_COMPRESS_RATIO, QSA_INDEXER_BUDGET, QWEN4_EOS_TOKEN_ID, QWEN4_HC_COUNT, QWEN4_HC_LOWRANK,
    QWEN4_HIDDEN_DIM, QWEN4_NUM_LAYERS, QWEN4_STEP_WCET_MS, QWEN4_TOP_K, QWEN4_VOCAB_SIZE,
    SAM_DRAFT_MS, SPLITMIX64_GAMMA,
};
pub use host_planner::{
    default_companion_probe_urls, is_excluded_daehan_companion_endpoint, parse_endpoint_host_port,
    plan_host_execution, plan_host_execution_with_companion, verify_non_daehan_companion_identity,
    CompanionVerifyVerdict, ComputeBackendPlan, HostExecutionPlan, VerifiedCompanionKind,
    DAEHAN_RESERVED_BRIDGE_PORT, DAEHAN_RESERVED_OPENAI_PORT,
    DEFAULT_LLAMA_SERVER_COMPANION_PORT, DEFAULT_OLLAMA_COMPANION_PORT,
    MAX_CPU_SIMD_RAM_AVAIL_PCT, MIN_CUDA_HETEROGENEOUS_VRAM_MIB,
};
pub use provider_wire::{
    encode_anthropic_messages_request, encode_gemini_generate_content_request,
    encode_openai_chat_request, ProviderSseDecoder, ProviderSseEvent, ProviderWireDialect,
};
pub use route_predictor::{
    plan_two_phase_promotions, PilotRouterHook, PromotionHysteresisConfig, PromotionPlan,
    PromotionSwap, RoutePredictor, Wmp1Weights, DEFAULT_MISS_DEMAND_GATE_THRESHOLD,
    DEFAULT_MISS_WINDOW_TOKENS, DEFAULT_PROMOTION_HYSTERESIS_MARGIN,
    DEFAULT_PROMOTION_HYSTERESIS_RATIO, DEFAULT_ROUTE_EMA_ALPHA,
};
pub use usage_placement::{
    CheckpointIdentity, ExpertUsageEntry, TopicPrewarmer, UsageFileError, UsageStats,
    DH_USAGE_MAGIC, DH_USAGE_VERSION, PLACE_BY_CONV_MIN_CONVS, USAGE_HEAT_DECAY_PER_TOKEN,
    USAGE_HEAT_HALF_LIFE_TOKENS,
};
pub use routing::{
    allows_hippocampus_or_sleep_write, detect_secret_or_credential_pattern, redact_secrets,
    CascadeRouteDecision, CascadeRouterPolicy, CascadeTurnInput, CircuitState, CircuitTripReason,
    OutboundBlockReason, OutboundLeakGuard, OutboundTurnInspection, ProviderCircuitBreaker,
    CIRCUIT_COOLDOWN_STEP0_MS, CIRCUIT_COOLDOWN_STEP1_MS, CIRCUIT_COOLDOWN_STEP2_MS,
    CIRCUIT_MAX_CONSECUTIVE_TTFB_TIMEOUTS, REDACTED_INPUT_MASK, SECRET_REDACTION_MARKER,
};
pub use shortlist::{
    build_universal_shortlist, build_universal_shortlist_for_tokenizer, SessionShortlistRing,
    ShortlistCap, UniversalShortlist, UniversalShortlistSpec, SESSION_SHORTLIST_DECAY_WINDOW,
    SHORTLIST_CAP_16K_SESSION_RING, SHORTLIST_CAP_16K_STATIC, SHORTLIST_CAP_16K_TOTAL,
    SHORTLIST_CAP_32K_SESSION_RING, SHORTLIST_CAP_32K_STATIC, SHORTLIST_CAP_32K_TOTAL,
};
pub use prompt_lookup::{
    prompt_lookup_stats, PromptLookupRing, PromptLookupStats, PROMPT_LOOKUP_MAX_DRAFT,
    PROMPT_LOOKUP_MAX_NGRAM, PROMPT_LOOKUP_MIN_NGRAM, PROMPT_LOOKUP_WINDOW,
};
pub use rht_math::{
    is_supported_rht_head_dim, planar_rht_kv_stats, rht_dequant_kv_slot_f32,
    rht_forward_inplace_f32, rht_inverse_inplace_f32, rht_push_kv_slot_f32,
    rht_rotated_gqa_step_f32, PlanarRhtKvLayer, PlanarRhtKvStats, RhtError, RhtSlotEncoding,
    RHT_FALLBACK_SCALE_SENTINEL,
};
pub use speculation::{
    argmax_logits_f32, argmax_probs_f64, compose_gbnf_or_fallback_drafts,
    expected_accepted_tokens_geometric_decay,
    leviathan_chen_emitted_distribution, leviathan_chen_residual_distribution,
    propose_next_speculative_drafts, propose_speculative_drafts,
    propose_speculative_drafts_with_gbnf, sam_peak_prob_allows_draft, sample_categorical_f64,
    sample_logits_extended_f32, sample_logits_extended_seeded_f32, softmax_probs_f64,
    softmax_probs_top_p_f64, spec_gate_deeper_p, spec_gate_pick_p, speculative_accept_prob,
    speculative_verify_sam_point_mass_exact, speculative_verify_step_exact, xorshift64_unit_f64,
    CompositeDraftKind, CompositeDraftProposal, ConfidenceSpecGate, DraftProposal,
    ExtendedSamplingParams, GbnfDraftSource, OnlineCostRatioSpecGate, SpeculationConfig,
    SpeculationDraftSource, SpeculativeMissGate, SpeculativeStepOutcome,
    DEFAULT_MTP_DEPTH_DECAY_GAMMA, DEFAULT_SAM_DEPTH_DECAY_GAMMA,
    DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB, EXPLORE_INTERVAL_ROUNDS, MAX_SPECULATIVE_VERIFY_WIDTH,
    SLAB_MISS_GATE_EMA_ALPHA, SLAB_MISS_GATE_SEVERE_RATIO, SLAB_MISS_GATE_WARN_RATIO,
    SPEC_CONFIDENCE_BINS, SPEC_EMA_NEW_WEIGHT, SPEC_EMA_OLD_WEIGHT, SPEC_MIN_ROUND_MS,
    SPEC_T1_PROBE_INTERVAL, SPEC_ZERO_ACCEPT_STREAK_LIMIT,
};
pub use gbnf_pda::{
    ByteSet, GbnfArmMode, GbnfDraftController, GbnfError, GbnfGrammar, GbnfPdaState,
    GBNF_ADAPTIVE_MIN_ACCEPTANCE, GBNF_ADAPTIVE_MIN_WINDOW, GBNF_ADAPTIVE_WINDOW_CAP,
    GR_MAX_DEPTH, GR_MAX_RULES, GR_MAX_STACKS, GR_MAX_WORK,
};
pub use json_schema_gbnf::{
    compile_json_schema_to_gbnf, compile_json_schema_to_gbnf_source,
    compile_response_format_to_gbnf, parse_response_format_value, JsonSchemaGbnfError,
    ResponseFormatSpec, MAX_JSON_SCHEMA_NESTING, MAX_RESPONSE_FORMAT_BYTES,
};
pub use draft_vocab::{
    AdaptiveDraftVocab, DraftVocabError, DraftVocabTracker, DH_VOCAB_USAGE_MAGIC,
    DH_VOCAB_USAGE_TRAILER_MAGIC, DH_VOCAB_USAGE_VERSION, DRAFT_VOCAB_HALVING_INTERVAL,
    DRAFT_VOCAB_TARGET_SIZE,
};
pub use systemone::{
    aggregate_option_logprobs, evaluate_systemone_with_scorer, format_systemone_response_json,
    normalized_shannon_entropy, parse_systemone_request_json, peak_confidence,
    softmax_logprobs_f64, LogprobNormalization, SystemOneKind, SystemOneOptionProb,
    SystemOneRequest, SystemOneResponse, SystemOneValidationError,
    SYSTEMONE_ESCALATION_ENTROPY_THRESHOLD, SYSTEMONE_MAX_OPTIONS,
};
pub use thinking_budget::{
    ThinkCloseReason, ThinkingBudgetAction, ThinkingBudgetConfig, ThinkingBudgetScheduler,
    TopKEscalationDecision, TopKFallbackReason, UncertaintyTopKConfig, UncertaintyTopKController,
    DEFAULT_BASE_TOP_K, DEFAULT_ESCALATED_TOP_K, DEFAULT_TOPK_ENTER_DISPERSION_ABOVE,
    DEFAULT_TOPK_ENTER_ENTROPY, DEFAULT_TOPK_ENTER_TOP1_BELOW, DEFAULT_TOPK_EXIT_ENTROPY,
    DEFAULT_TOPK_LATENCY_GUARD_MS, DEFAULT_TOPK_MAX_ESCALATED_PER_TURN,
    DEFAULT_TOPK_OVERRUN_COOLDOWN_TOKENS,
};
pub use family_registry::{format_chat_prompt, ChatDialect, FamilyRegistry};
pub use planner_geometry::PlannerGeometry;
pub use tokenizer_universal::{
    encode_unigram, parse_sp_byte_token, SentencePieceUnigramCodec, TableBpeCodec,
    UnigramViterbiOpts, UniversalTokenizer, UniversalTokenizerKind, SENTENCEPIECE_SPACE,
};
pub use thinking_split::{
    split_thinking_and_content, ThinkingSplitDelta, ThinkingStreamSplitter,
};
pub use colipark::{
    HybridConversationPark, ParkConfig, ParkDecision, ParkError, ParkRequest, ParkStats,
    ParkedConversation, DEFAULT_PARK_MAX_SHORT_GEN, DEFAULT_PARK_MIN_TOKENS,
};
pub use hybrid_radix::{
    canonicalize_tool_args_json, compute_chained_block_key, compute_prefix_hash64,
    find_pre_answer_anchor, should_promote_disk_entry, tool_args_semantically_equal, BlockKey,
    BlockStoreEntry, ContentAddressedBlockStore, DiskSpillDescriptor, EvictedRadixEntry,
    HybridRadixManager, RadixCacheStats, RadixCheckpoint, RadixInsertOptions, RadixLookupQuery,
    RadixMatch, RadixMatchTier, SpilloverPlan, TurnAnchorRecord, DEFAULT_MAX_RAM_CHECKPOINTS,
    MAX_TURN_ANCHORS, PROTECTED_FRESH_TURNS, RADIX_BLOCK_TOKENS,
};
pub use shared_kv_hub::{
    BranchCommitReport, BranchHandle, HierarchicalHippocampusIndex, HippocampusEpisode,
    HippocampusHit, HippocampusQueryReport, QuantizedSketch, SharedKvBlock, SharedKvHub,
    SharedKvHubTelemetry, HIPPO_CLUSTER_FANOUT, HIPPO_SKETCH_DIM, MAX_SPECULATIVE_BRANCHES,
    MIN_SPECULATIVE_BRANCHES,
};
