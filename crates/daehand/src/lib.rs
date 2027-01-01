#![forbid(unsafe_code)]
//! Unprivileged Ring-3 inference & PSI adaptive scheduler daemon (`daehand`):
//! cacheline-aligned epoch-guarded IPC ring (`daehan-ipc`), sub-50 ms `PSI` closed-loop scheduler
//! with `ElasticHugePagePolicy`, Option A dual-daemon crash isolation, and 10,000-cycle soak engine.

pub use daehan_core::WORKSPACE_VERSION;

pub mod backend;
pub mod composable_engine;
pub mod daemon;
pub mod dflash2;
pub mod dual_daemon;
pub mod endocrine_tick;
pub mod graph_ops;
pub mod graph_ops_ssm;
pub mod hippocampus;
pub mod inference;
pub mod ipc_ring;
pub mod latent_shm;
pub mod lm_head_lora;
pub mod logprob_capture;
pub mod ppl_eval;
pub mod psi;
pub mod radix_store;
pub mod sensory_slots;
pub mod sentinel;
pub mod sleep_loop;
pub mod soak;
pub mod spec_t_gt_0;
pub mod spec_width_policy;
pub mod systemd_contract;
pub mod turn_helpers;
pub mod universal_runtime;
pub mod universal_runtime_loader;
pub mod watchdog_progress;

pub use backend::{
    build_tools_system_prompt, format_messages_for_template, DaemonBackendMode,
    HandoffImportSummary, NativeDaehanBackend,
};
pub use composable_engine::{
    ComposableTurnResult, ComposableV3Engine, ComposableV3Telemetry, UnifiedComposableEngine,
    UnifiedTurnReport,
};
pub use universal_runtime::{
    UniversalGraphRuntime, UniversalGraphStateSnapshot, UniversalSlotState,
};
pub use daemon::{
    load_rgb_image_file, run_resident_daemon, send_control_over_shared_ipc,
    send_large_prompt_over_shared_ipc, send_large_prompt_stream_over_shared_ipc,
    send_large_prompt_stream_over_shared_ipc_cancellable, send_prompt_over_shared_ipc,
    ResidentDaemonConfig, ResidentDaemonSummary,
};
pub use dflash2::{
    select_best_candidate_16, validate_and_reduce_context_taps, DFlash2BlockDrafter,
    DFlash2BypassReason, DFlash2Candidate, DFlash2CondConvBlock, DFlash2Config,
    DFlash2DraftOutcome, DFlash2Error, SelectedDFlash2Candidate, TargetHiddenReduction,
    TargetLayerTap, DFLASH2_CONV_TAPS, DFLASH2_MAX_BLOCK_SIZE, DFLASH2_MIN_BLOCK_SIZE,
    DFLASH2_NUM_CANDIDATES,
};
pub use dual_daemon::{run_dual_daemon_crash_isolation, CrashIsolationReport};
pub use hippocampus::{
    authorize_radix_spillover_write, decode_and_verify_staged_record, default_nocow_arena_path,
    detect_mount_fs_type, discover_hippocampus_device, ensure_device_not_mounted_or_swap,
    execute_full_brain_token_step, execute_heterogeneous_token_step, prefetch_lookahead_pair,
    prefetch_lookahead_window, resolve_hippocampus_tier, resolve_hippocampus_tier_default,
    validate_raw_hippocampus_device_path, verify_hippocampus_write_origin,
    AdaptiveLookaheadPolicy, CoalescingWriteStagingRing, DailyTbwBudgetGuard, FullBrainStepError,
    FullBrainStepReport, HeterogeneousStepReport, HippocampusDeviceInfo,
    HippocampusTierResolution, StagingFlushError, VolatileSensoryRing, COALESCE_EXTENT_BYTES,
    DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME, DEFAULT_NOCOW_ARENA_SUBPATH,
    DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL, MAX_DAILY_NVME_WRITE_BYTES, MAX_LOOKAHEAD_FANOUT,
    MAX_REFLECTION_TURNS,
};
pub use inference::{
    active_ple_overlap_worker_count, read_host_meminfo_mib, serve_ipc_ring_turn,
    submit_prompt_over_ipc_ring, validate_tool_calls_in_text, BackgroundReclaimReport,
    HeterogeneousInferenceEngine, IncrementalUtf8StreamDecoder, InferenceTurnReport,
    PromptTurnOptions, SleepBankTelemetry, TurnPhaseTimings,
};
pub use ipc_ring::{
    next_logical_ipc_client_id, pack_state_epoch, shared_ipc_ring_byte_len, unpack_state_epoch,
    validate_production_ring_path, ConsumedMessage, DaemonSlotLease, IpcError, IpcRing,
    IpcSlotHeader, ReapReport, SharedIpcRing, SlotState, SlotTicket, StreamClientAction,
    DEFAULT_IPC_RING_PATH, DEFAULT_SHARED_RING_SLOTS, MAX_SLOT_PAYLOAD, SHARED_IPC_RING_MAGIC,
    SUBMIT_DEADLINE_NS,
};
pub use lm_head_lora::{LmHeadLoraAdapter, LmHeadLoraConfig, DEFAULT_LM_HEAD_LORA_ENV};
pub use latent_shm::{
    read_latest_from_shm_file, LatentShmBridge, LatentShmError, LatentShmReader,
    DEFAULT_SEQLOCK_MAX_SPINS, DEFAULT_VLA_LATENT_SHM_PATH,
};
pub use logprob_capture::{
    build_first_token_logprobs, decode_bounded_token_utf8, pick_constrained_argmax,
    to_ipc_token_logprobs,
};
pub use ppl_eval::{
    compare_models_ppl_kld, eval_model_ppl, eval_model_ppl_with_kv_quant,
    kl_divergence_from_log_probs, ModelPplReport, PplCompareDomainMetrics, PplCompareReport,
    PplDomainMetrics, DEFAULT_PPL_EVAL_CORPUS, DEFAULT_PPL_MAX_TOKENS_PER_DOMAIN,
    V34_PPL_DELTA_GATE_PCT,
};
pub use endocrine_tick::{
    compute_vram_util_fail_closed, step_live_endocrine_tick, EndocrineLiveSample,
    EndocrineTickOutcome, IdlePowerFsmTelemetry,
};
pub use psi::{
    compute_psi_delta_pct, fg_p99_tail_inflation_ms, parse_proc_pressure, read_live_linux_psi,
    ElasticHugePagePolicy, PsiControlDecision, PsiSample, PsiScheduler,
    CPU_PSI_SPIN_YIELD_THRESHOLD_PCT,
};
pub use radix_store::{
    decode_handoff_packet, decode_mtp_companion, decode_prefix_snapshot, encode_handoff_packet,
    encode_mtp_companion, encode_prefix_snapshot, load_pinned_root, read_handoff_packet_verified,
    save_pinned_root, session_peek, validate_confined_handoff_path, write_handoff_packet_atomic,
    DecodedHandoffPacket, HandoffExportOptions, HandoffFileSummary, NvmeRadixSpilloverStore,
    RadixStoreError, SessionPeekHeader, SessionPeekMeta, SpillWriteOutcome, SpillWriteParams,
    DEFAULT_ROOT_CACHE_FILENAME, MAX_RADIX_SNAPSHOT_PAYLOAD_BYTES, SESSION_PEEK_HEADER_BYTES,
    SESSION_PEEK_MAGIC, SESSION_PEEK_VERSION,
};
pub use sensory_slots::{
    derive_multi_sensory_ring_path, parse_sensory_uri, resolve_sensory_slot_name,
    validate_sensory_slot_name, MultiSlotSensoryRing, SensoryFrameSnapshot, SensoryRingError,
    DEFAULT_MULTI_SENSORY_FRAME_CAPACITY, DEFAULT_MULTI_SENSORY_RING_FILENAME,
    DEFAULT_SENSORY_SLOT_NAMES, SENSORY_MULTI_RING_MAGIC,
};
pub use sentinel::{
    FovealRoi, SensorySentinel, SentinelDecision, SharedSensoryRing,
    DEFAULT_SENSORY_FRAME_CAPACITY, SHARED_SENSORY_RING_MAGIC,
};
pub use sleep_loop::{
    is_sleep_write_allowed, verify_sleep_write_origin, ClosedLoopSleepCoordinator,
    LiveGateDispatchReceipt, MotorRollbackExecutionReport, MotorStepRequest,
    SleepConsolidationReport, DEFAULT_ANCHOR_CAPACITY, DEFAULT_EPISODE_QUEUE_CAPACITY,
    ROLLBACK_SLA_MS,
};
pub use soak::{run_soak_test, SoakConfig, SoakReport};
pub use spec_t_gt_0::{
    can_use_compact_gpu_sampler_path, verify_mtp_t_gt_0_exact,
    BuiltinDeviceGpuSamplerStats16Provider, CompactGpuSamplerProvider,
    CompactGpuSamplerStats16, MtpDraftDist, COMPACT_GPU_SAMPLER_STATS_BYTES,
};
pub use spec_width_policy::{
    allow_t_gt_0_mtp_spec, apply_slab_miss_gate_to_width, cap_lookup_spec_width,
    query_lookup_drafts_decoupled_with_gates, query_lookup_drafts_with_match_len,
    resolve_spec_gate_cap, update_spec_accept_ema, DEFAULT_INITIAL_SPEC_ACCEPT_EMA,
};
pub use daehan_contract::SLOT_OFF_CANCEL_EPOCH;
pub use systemd_contract::{validate_dual_daemon_oom_priority, SystemdServiceContract};
pub use turn_helpers::{
    evaluate_resident_idle_reclaim, TurnExecutionHooks,
};
pub use watchdog_progress::{LongOpProgressGuard, ProgressWatchdog, ProgressWatchdogState};
