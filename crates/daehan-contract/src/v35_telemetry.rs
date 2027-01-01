// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! DAEHAN v3.5 Lightning Assimilation `TopPlug` cross-crate contract (`docs/INVARIANTS.md`
//! Clauses 21–22; `#![forbid(unsafe_code)]`, `0` OS/FS/net/FFI imports).
//!
//! Defines the immutable 512-bit Walsh-Hadamard sign mask and extreme-exponent guard constants,
//! planar `RHT_INT8` KV mode, `0`-spill `<= 128`-reg PTX JIT attribute gate, `SOL%` roofline
//! telemetry, online cost-ratio speculation width buckets, canonical OpenAI wire error codes,
//! per-turn timings, and gateway capacity/drain health snapshots.

/// Canonical 512-bit signed Walsh-Hadamard diagonal mask shared across CPU (`daehan-core`),
/// GPU PTX (`daehan-cortex-gpu`), and numerical golden verification vectors.
pub const RHT_SIGN_MASK_512: [u64; 8] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
    0xA5A3_5625_E79F_C31D,
    0x517C_C1B7_2722_0A95,
    0x2545_F491_4F6C_DD1D,
    0xC6BC_2796_92B5_C323,
];

/// Power-of-two head dimensions supported by planar `RHT_INT8` Walsh-Hadamard KV rotation.
pub const RHT_SUPPORTED_HEAD_DIMS: [usize; 4] = [64, 128, 256, 512];

/// Deterministic diagonal sign `S[index] in {-1.0, +1.0}` for `index in 0..512`.
///
/// Bit `1` maps to `-1.0`, bit `0` maps to `+1.0`.
#[must_use]
pub const fn rht_sign_f32(index: usize) -> f32 {
    assert!(index < 512, "rht_sign_f32 index out of range 0..512");
    if ((RHT_SIGN_MASK_512[index >> 6] >> (index & 63)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Extreme-exponent prescale trigger (`f32::from_bits(0x7A00_0000)`): guards all `|x| >= 2^119`
/// (and `2^117..2^119`) so unnormalized 512-point butterfly sums stay strictly finite in `f32`.
pub const RHT_EXTREME_EXP_THRESHOLD_F32: f32 = f32::from_bits(0x7A00_0000);

/// Pre-butterfly scaling factor (`2^-9`) applied when `max(|x_i|) >= RHT_EXTREME_EXP_THRESHOLD_F32`.
pub const RHT_EXTREME_PRESCALE_F32: f32 = 1.0 / 512.0;

/// Post-butterfly scaling factor (`2^9`) paired with finite clamp after extreme-exponent prescaling.
pub const RHT_EXTREME_POSTSCALE_F32: f32 = 512.0;

/// Hard register ceiling per hot PTX kernel enforced by Clause 21 `cuFuncGetAttribute` gate.
pub const MAX_HOT_PTX_KERNEL_REGS: u32 = 128;

/// Active KV-cache storage format (`RhtInt8`, `F32`, or biphasic `2~4bit` cold + active hot window).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvQuantMode {
    /// Planar 16B-aligned `int8[Slots][D]` + `f32[Slots]` scale rotated via `RHT_SIGN_MASK_512`.
    #[default]
    RhtInt8 = 1,
    /// Unquantized `f32[Slots][D]` reference / atomic fail-closed fallback mode.
    F32 = 2,
    /// Active `512..=1024`-token hot window (`RhtInt8`, `8 + 32/D` bpe) + cold `256`-token pages
    /// demoted to `2-bit` codes (`4.0` effective bpe including `group_size=32` `f32` `(scale, zero_min)`).
    BiphasicQ2 = 3,
    /// Active `512..=1024`-token hot window (`RhtInt8`, `8 + 32/D` bpe) + cold `256`-token pages
    /// demoted to `3-bit` codes (`5.0` effective bpe including `group_size=32` `f32` `(scale, zero_min)`).
    BiphasicQ3 = 4,
    /// Active `512..=1024`-token hot window (`RhtInt8`, `8 + 32/D` bpe) + cold `256`-token pages
    /// demoted to `4-bit` codes (`6.0` effective bpe including `group_size=32` `f32` `(scale, zero_min)`).
    BiphasicQ4 = 5,
}

impl KvQuantMode {
    /// Parse canonical CLI/wire string (`"rht_int8"`, `"f32"`, `"biphasic_q2"`, `"biphasic_q3"`, `"biphasic_q4"`).
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "rht_int8" => Ok(Self::RhtInt8),
            "f32" => Ok(Self::F32),
            "biphasic_q2" => Ok(Self::BiphasicQ2),
            "biphasic_q3" => Ok(Self::BiphasicQ3),
            "biphasic_q4" => Ok(Self::BiphasicQ4),
            other => Err(format!(
                "invalid kv_quant mode '{other}': expected 'rht_int8', 'f32', 'biphasic_q2', 'biphasic_q3', or 'biphasic_q4'"
            )),
        }
    }

    /// Canonical lowercase wire/CLI identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RhtInt8 => "rht_int8",
            Self::F32 => "f32",
            Self::BiphasicQ2 => "biphasic_q2",
            Self::BiphasicQ3 => "biphasic_q3",
            Self::BiphasicQ4 => "biphasic_q4",
        }
    }

    /// Returns `true` iff this mode keeps an active hot window at high precision and demotes
    /// older `256`-token KV pages to `2..=4` bits.
    #[must_use]
    pub const fn is_biphasic(self) -> bool {
        matches!(self, Self::BiphasicQ2 | Self::BiphasicQ3 | Self::BiphasicQ4)
    }

    /// Cold-tier bit-width (`2`, `3`, or `4`) for biphasic modes, or `None` for single-tier modes.
    #[must_use]
    pub const fn cold_bits(self) -> Option<u8> {
        match self {
            Self::BiphasicQ2 => Some(2),
            Self::BiphasicQ3 => Some(3),
            Self::BiphasicQ4 => Some(4),
            Self::RhtInt8 | Self::F32 => None,
        }
    }
}

/// Configuration for biphasic KV compression (`sink` + `512..=1024` hot window + `2..=4`-bit cold pages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BiphasicKvConfig {
    pub sink_tokens: usize,
    pub hot_window_tokens: usize,
    pub cold_bits: u8,
    pub group_size: usize,
}

impl BiphasicKvConfig {
    pub const DEFAULT_SINK_TOKENS: usize = 4;
    /// Maximum supported sink tokens (Page 0 holds 256 tokens; `sink_tokens > 256` would allow
    /// `cold_start_page = 1` to demote sink tokens).
    pub const MAX_SINK_TOKENS: usize = 256;
    pub const MIN_HOT_WINDOW_TOKENS: usize = 512;
    pub const MAX_HOT_WINDOW_TOKENS: usize = 1024;
    pub const DEFAULT_HOT_WINDOW_TOKENS: usize = 1024;
    pub const DEFAULT_COLD_BITS: u8 = 3;
    pub const DEFAULT_GROUP_SIZE: usize = 32;

    /// Construct a normalized [`BiphasicKvConfig`], clamping `sink_tokens` to `0..=256`,
    /// `hot_window_tokens` to `512..=1024`, `cold_bits` to `2..=4`, and enforcing `group_size == 32`.
    #[must_use]
    pub const fn new(
        sink_tokens: usize,
        hot_window_tokens: usize,
        cold_bits: u8,
        _group_size: usize,
    ) -> Self {
        let clamped_sink = if sink_tokens > Self::MAX_SINK_TOKENS {
            Self::MAX_SINK_TOKENS
        } else {
            sink_tokens
        };
        let clamped_win = if hot_window_tokens < Self::MIN_HOT_WINDOW_TOKENS {
            Self::MIN_HOT_WINDOW_TOKENS
        } else if hot_window_tokens > Self::MAX_HOT_WINDOW_TOKENS {
            Self::MAX_HOT_WINDOW_TOKENS
        } else {
            hot_window_tokens
        };
        let clamped_bits = if cold_bits < 2 {
            2
        } else if cold_bits > 4 {
            4
        } else {
            cold_bits
        };
        Self {
            sink_tokens: clamped_sink,
            hot_window_tokens: clamped_win,
            cold_bits: clamped_bits,
            group_size: Self::DEFAULT_GROUP_SIZE,
        }
    }

    /// Strictly validate and construct a [`BiphasicKvConfig`], rejecting unsupported
    /// `group_size != 32`, `sink_tokens > 256`, `hot_window_tokens` outside `512..=1024`,
    /// or `cold_bits` outside `2..=4`.
    pub const fn try_new(
        sink_tokens: usize,
        hot_window_tokens: usize,
        cold_bits: u8,
        group_size: usize,
    ) -> Result<Self, &'static str> {
        if sink_tokens > Self::MAX_SINK_TOKENS {
            return Err("BiphasicKvConfig sink_tokens must be <= 256");
        }
        if hot_window_tokens < Self::MIN_HOT_WINDOW_TOKENS
            || hot_window_tokens > Self::MAX_HOT_WINDOW_TOKENS
        {
            return Err("BiphasicKvConfig hot_window_tokens must be in 512..=1024");
        }
        if cold_bits < 2 || cold_bits > 4 {
            return Err("BiphasicKvConfig cold_bits must be in 2..=4");
        }
        if group_size != Self::DEFAULT_GROUP_SIZE {
            return Err("BiphasicKvConfig only supports group_size == 32");
        }
        Ok(Self {
            sink_tokens,
            hot_window_tokens,
            cold_bits,
            group_size,
        })
    }

    /// Derive default [`BiphasicKvConfig`] for a given [`KvQuantMode`], or `None` if not biphasic.
    #[must_use]
    pub const fn from_kv_quant_mode(mode: KvQuantMode) -> Option<Self> {
        match mode.cold_bits() {
            Some(bits) => Some(Self::new(
                Self::DEFAULT_SINK_TOKENS,
                Self::DEFAULT_HOT_WINDOW_TOKENS,
                bits,
                Self::DEFAULT_GROUP_SIZE,
            )),
            None => None,
        }
    }
}

impl Default for BiphasicKvConfig {
    fn default() -> Self {
        Self {
            sink_tokens: Self::DEFAULT_SINK_TOKENS,
            hot_window_tokens: Self::DEFAULT_HOT_WINDOW_TOKENS,
            cold_bits: Self::DEFAULT_COLD_BITS,
            group_size: Self::DEFAULT_GROUP_SIZE,
        }
    }
}

/// CUDA JIT attributes queried via `cuFuncGetAttribute` for hot-path PTX modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxKernelJitAttr {
    pub module_name: String,
    pub num_regs: u32,
    pub local_size_bytes: u32,
    pub shared_size_bytes: u32,
    pub max_threads_per_block: u32,
}

impl PtxKernelJitAttr {
    /// True iff the compiled kernel incurs `0 B` local spill, uses `<= 128` registers,
    /// and reports a valid positive block thread ceiling.
    #[must_use]
    pub const fn passes_zero_spill_gate(&self) -> bool {
        self.local_size_bytes == 0
            && self.num_regs <= MAX_HOT_PTX_KERNEL_REGS
            && self.max_threads_per_block > 0
    }
}

/// Speed-of-Light (`SOL%`) hardware roofline utilization snapshot for a kernel or turn.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SolPctReport {
    pub achieved_gbps: f64,
    pub peak_bw_gbps: f64,
    pub achieved_tflops: f64,
    pub peak_tflops: f64,
    pub bw_sol_pct: f64,
    pub compute_sol_pct: f64,
    pub effective_sol_pct: f64,
}

/// Compute bandwidth, compute, and effective roofline `SOL%` fail-closed (non-finite or
/// non-positive `elapsed_s` / peaks yield `0.0` instead of `NaN`/`Inf`).
#[must_use]
pub fn compute_sol_pct(
    bytes_moved: u64,
    flops: u64,
    elapsed_s: f64,
    peak_bw_gbps: f64,
    peak_tflops: f64,
) -> SolPctReport {
    let safe_peak_bw = if peak_bw_gbps.is_finite() && peak_bw_gbps > 0.0 {
        peak_bw_gbps
    } else {
        0.0
    };
    let safe_peak_tflops = if peak_tflops.is_finite() && peak_tflops > 0.0 {
        peak_tflops
    } else {
        0.0
    };
    if !elapsed_s.is_finite() || elapsed_s <= 0.0 {
        return SolPctReport {
            achieved_gbps: 0.0,
            peak_bw_gbps: safe_peak_bw,
            achieved_tflops: 0.0,
            peak_tflops: safe_peak_tflops,
            bw_sol_pct: 0.0,
            compute_sol_pct: 0.0,
            effective_sol_pct: 0.0,
        };
    }

    let raw_gbps = (bytes_moved as f64) / (elapsed_s * 1.0e9);
    let achieved_gbps = if raw_gbps.is_finite() && raw_gbps >= 0.0 {
        raw_gbps
    } else {
        0.0
    };
    let raw_tflops = (flops as f64) / (elapsed_s * 1.0e12);
    let achieved_tflops = if raw_tflops.is_finite() && raw_tflops >= 0.0 {
        raw_tflops
    } else {
        0.0
    };

    let bw_sol_pct = if safe_peak_bw > 0.0 {
        let pct = (achieved_gbps / safe_peak_bw) * 100.0;
        if pct.is_finite() && pct >= 0.0 {
            pct
        } else {
            0.0
        }
    } else {
        0.0
    };
    let compute_sol_pct = if safe_peak_tflops > 0.0 {
        let pct = (achieved_tflops / safe_peak_tflops) * 100.0;
        if pct.is_finite() && pct >= 0.0 {
            pct
        } else {
            0.0
        }
    } else {
        0.0
    };
    let effective_sol_pct = bw_sol_pct.max(compute_sol_pct);

    SolPctReport {
        achieved_gbps,
        peak_bw_gbps: safe_peak_bw,
        achieved_tflops,
        peak_tflops: safe_peak_tflops,
        bw_sol_pct,
        compute_sol_pct,
        effective_sol_pct,
    }
}

/// Online cost-ratio EMA speculation width buckets (`M in {1, 2, 4, 8, 12}`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpecWidthBucket {
    #[default]
    M1 = 1,
    M2 = 2,
    M4 = 4,
    M8 = 8,
    M12 = 12,
}

impl SpecWidthBucket {
    /// Total number of supported speculation width buckets (`{M1, M2, M4, M8, M12}`).
    pub const NUM_BUCKETS: usize = 5;

    /// Ordered canonical bucket slice (`[M1, M2, M4, M8, M12]`).
    pub const ALL: [Self; Self::NUM_BUCKETS] =
        [Self::M1, Self::M2, Self::M4, Self::M8, Self::M12];

    /// Verification batch width `M in {1, 2, 4, 8, 12}`.
    #[must_use]
    pub const fn as_width(self) -> usize {
        self as usize
    }

    /// Dense array index `0..5` for EMA tables.
    #[must_use]
    pub const fn as_index(self) -> usize {
        match self {
            Self::M1 => 0,
            Self::M2 => 1,
            Self::M4 => 2,
            Self::M8 => 3,
            Self::M12 => 4,
        }
    }

    /// Reverse map from EMA table index (`0..=4`, out-of-range => `M1`).
    #[must_use]
    pub const fn from_index(index: usize) -> Self {
        match index {
            0 => Self::M1,
            1 => Self::M2,
            2 => Self::M4,
            3 => Self::M8,
            4 => Self::M12,
            _ => Self::M1,
        }
    }

    /// Map an arbitrary batch width `m` to the largest bucket `<= m` (fail-closed to `M1`).
    #[must_use]
    pub const fn from_width_floor(width: usize) -> Self {
        if width >= 12 {
            Self::M12
        } else if width >= 8 {
            Self::M8
        } else if width >= 4 {
            Self::M4
        } else if width >= 2 {
            Self::M2
        } else {
            Self::M1
        }
    }

    /// Clamp this bucket to a runtime `max_batch_m` ceiling (`M1` when `max_batch_m <= 1`).
    #[must_use]
    pub const fn clamp_to_max_width(self, max_batch_m: usize) -> Self {
        let w = self.as_width();
        let capped = if w < max_batch_m { w } else { max_batch_m };
        Self::from_width_floor(capped)
    }

    /// Count of active buckets whose width is `<= max_batch_m` (`1..=5`).
    #[must_use]
    pub const fn active_count_for_max_width(max_batch_m: usize) -> usize {
        if max_batch_m >= 12 {
            5
        } else if max_batch_m >= 8 {
            4
        } else if max_batch_m >= 4 {
            3
        } else if max_batch_m >= 2 {
            2
        } else {
            1
        }
    }
}

/// Canonical machine-readable `error.code` values emitted by `daehanctl serve-openai`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpenAiErrorCode {
    ContextLengthExceeded,
    CapacityExhausted,
    ModelNotFound,
    DaemonUnavailable,
    InvalidRequest,
    UnsupportedModality,
}

impl OpenAiErrorCode {
    /// Exact snake-case JSON `error.code` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContextLengthExceeded => "context_length_exceeded",
            Self::CapacityExhausted => "capacity_exhausted",
            Self::ModelNotFound => "model_not_found",
            Self::DaemonUnavailable => "daemon_unavailable",
            Self::InvalidRequest => "invalid_request",
            Self::UnsupportedModality => "unsupported_modality",
        }
    }

    /// Canonical HTTP status code paired with this error code.
    #[must_use]
    pub const fn http_status(self) -> u16 {
        match self {
            Self::ContextLengthExceeded => 400,
            Self::CapacityExhausted => 503,
            Self::ModelNotFound => 404,
            Self::DaemonUnavailable => 503,
            Self::InvalidRequest => 400,
            Self::UnsupportedModality => 400,
        }
    }
}

/// Structured per-turn latency, throughput, speculation, cache, and `SOL%` telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TurnTimingsReport {
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub spec_proposed: u32,
    pub spec_accepted: u32,
    pub gpu_hit_pct: f64,
    pub sol_pct: f64,
    pub cached_prompt_tokens: u32,
    pub reasoning_tokens: u32,
}

/// Gateway capacity, KV-headroom, active epoch, and graceful-drain snapshot for `GET /v1/health`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GatewayHealthSnapshot {
    pub ready: bool,
    pub draining: bool,
    pub free_slots: u32,
    pub total_slots: u32,
    pub kv_free_pct: f32,
    pub queued_requests: u32,
    pub generation_epoch: u64,
    pub kv_quant: KvQuantMode,
}
