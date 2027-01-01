#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `COLI_PARK` (`M23`): 3-way interrupt state parking with exact `Colibri park.h` semantics
//! (`0` `unsafe`, `0` OS/FS/net I/O, `0` external crates).
//!
//! Parks an active long conversation's recurrent/KV snapshot and `1L MTP` companion mirror while
//! short side requests (`Solace` 1-token L1 deciders, `/v1/systemone`, title summaries, `Saebyeok`
//! ROS 2 emergency diagnostics) execute without evicting the main session. Restores transactionally
//! only when fingerprint, layout, taint, prefix overwrite bounds, and MTP companion CRC32C all hold.

use daehan_contract::handoff_format::HandoffHeader;
use daehan_contract::{crc32c, KvQuantMode, ProviderOrigin, TaintLevel};

use crate::hybrid_radix::compute_prefix_hash64;
use crate::routing::allows_hippocampus_or_sleep_write;

/// Default minimum main-conversation token length eligible for `COLI_PARK` (`Colibri park.h`).
pub const DEFAULT_PARK_MIN_TOKENS: usize = 1024;
/// Default maximum total tokens (prompt + generated) permitted for an interleaved short side request.
pub const DEFAULT_PARK_MAX_SHORT_GEN: usize = 4096;

/// Configuration governing `COLI_PARK` admission and short side-request budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParkConfig {
    /// Minimum committed token count required before parking a main conversation (default `1024`).
    pub min_tokens: usize,
    /// Maximum prompt + decode token rows an interleaved short side request may consume (default `4096`).
    pub max_short_gen: usize,
}

impl Default for ParkConfig {
    fn default() -> Self {
        Self {
            min_tokens: DEFAULT_PARK_MIN_TOKENS,
            max_short_gen: DEFAULT_PARK_MAX_SHORT_GEN,
        }
    }
}

/// Exact 3-way `Colibri park.h` routing decision for an incoming request while a main session is parked.
#[repr(i8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParkDecision {
    /// `1`: Incoming request resumes/extends the parked main conversation cleanly -> restore!
    RestoreParkedMain = 1,
    /// `0`: Incoming request is a bounded short side request -> keep main parked and execute side request!
    KeepParkedForShortSideRequest = 0,
    /// `-1`: Incoming request starts a new long session or invalidates park bounds -> drop parked state!
    DropParkedForNewLongSession = -1,
}

impl ParkDecision {
    /// Signed integer code matching `Colibri park.h` (`1`, `0`, `-1`).
    #[must_use]
    pub const fn code(self) -> i8 {
        self as i8
    }
}

/// Fail-closed transactional errors emitted by [`HybridConversationPark`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParkError {
    EmptyParkTokens,
    BelowMinParkTokens {
        tokens: usize,
        min_tokens: usize,
    },
    NoParkedConversation,
    FingerprintMismatch {
        expected: u32,
        actual: u32,
    },
    LayoutChanged {
        expected: u64,
        actual: u64,
    },
    TaintMismatch {
        parked_tainted: bool,
        request_tainted: bool,
    },
    PrefixMismatch {
        parked_len: usize,
        incoming_len: usize,
    },
    SideRequestExceededPrefixRows {
        overwritten_rows: usize,
        backed_up_rows: usize,
        max_short_gen: usize,
    },
    MtpCompanionCorrupt {
        expected_crc32c: u32,
        actual_crc32c: u32,
    },
}

/// Cumulative telemetry counters for [`HybridConversationPark`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParkStats {
    pub total_parks: u64,
    pub total_restores: u64,
    pub total_short_side_bypasses: u64,
    pub total_drops: u64,
    pub total_transactional_rejects: u64,
}

/// Parked main-conversation state including recurrent/KV snapshot and optional `1L MTP` mirror bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedConversation<S> {
    pub model_fingerprint_crc32c: u32,
    pub layout_signature: u64,
    pub tainted: bool,
    pub parked_tokens: Vec<u32>,
    /// Number of prefix rows safely backed up in `recurrent_state` (default `parked_tokens.len()`).
    pub backed_up_prefix_rows: usize,
    /// High-water mark of prefix KV rows overwritten by interleaved short side requests.
    pub overwritten_prefix_rows: usize,
    pub side_request_count: u32,
    pub total_side_tokens_executed: usize,
    pub last_batch_len: usize,
    pub recurrent_state: S,
    /// Serialized `1L MTP` companion state mirror so restored turns never expose stale draft rows.
    pub mtp_companion_state: Option<Vec<u8>>,
    pub mtp_companion_crc32c: u32,
}

/// Parameters for parking an active main conversation in [`HybridConversationPark`].
#[derive(Debug, Clone)]
pub struct ParkRequest<S> {
    pub parked_tokens: Vec<u32>,
    pub backed_up_prefix_rows: Option<usize>,
    pub model_fingerprint_crc32c: u32,
    pub layout_signature: u64,
    pub tainted: bool,
    pub last_batch_len: usize,
    pub recurrent_state: S,
    pub mtp_companion_state: Option<Vec<u8>>,
}

/// 3-way interrupt conversation parker (`COLI_PARK`) with transactional restore validation.
#[derive(Debug, Clone)]
pub struct HybridConversationPark<S> {
    config: ParkConfig,
    parked: Option<ParkedConversation<S>>,
    stats: ParkStats,
}

impl<S> Default for HybridConversationPark<S> {
    fn default() -> Self {
        Self::with_defaults()
    }
}

impl<S> HybridConversationPark<S> {
    #[must_use]
    pub const fn new(config: ParkConfig) -> Self {
        Self {
            config,
            parked: None,
            stats: ParkStats {
                total_parks: 0,
                total_restores: 0,
                total_short_side_bypasses: 0,
                total_drops: 0,
                total_transactional_rejects: 0,
            },
        }
    }

    #[must_use]
    pub fn with_defaults() -> Self {
        Self::new(ParkConfig::default())
    }

    #[must_use]
    pub const fn config(&self) -> ParkConfig {
        self.config
    }

    pub fn set_config(&mut self, config: ParkConfig) {
        self.config = config;
    }

    #[must_use]
    pub const fn is_parked(&self) -> bool {
        self.parked.is_some()
    }

    #[must_use]
    pub fn parked_len(&self) -> usize {
        self.parked.as_ref().map_or(0, |p| p.parked_tokens.len())
    }

    #[must_use]
    pub fn overwritten_prefix_rows(&self) -> usize {
        self.parked
            .as_ref()
            .map_or(0, |p| p.overwritten_prefix_rows)
    }

    #[must_use]
    pub const fn parked_ref(&self) -> Option<&ParkedConversation<S>> {
        self.parked.as_ref()
    }

    #[must_use]
    pub const fn stats(&self) -> ParkStats {
        self.stats
    }

    /// Park an active main conversation (with optional explicit `backed_up_prefix_rows` window).
    ///
    /// If any interleaved side request writes more than `backed_up_prefix_rows` (or `config.max_short_gen`),
    /// [`Self::try_restore`] rejects restoration transactionally.
    pub fn park(&mut self, req: ParkRequest<S>) -> Result<(), ParkError> {
        if req.parked_tokens.is_empty() {
            return Err(ParkError::EmptyParkTokens);
        }
        if req.parked_tokens.len() < self.config.min_tokens {
            return Err(ParkError::BelowMinParkTokens {
                tokens: req.parked_tokens.len(),
                min_tokens: self.config.min_tokens,
            });
        }
        let backed_up = req
            .backed_up_prefix_rows
            .unwrap_or(req.parked_tokens.len())
            .min(req.parked_tokens.len());
        let mtp_crc = req.mtp_companion_state.as_deref().map_or(0, crc32c);
        self.parked = Some(ParkedConversation {
            model_fingerprint_crc32c: req.model_fingerprint_crc32c,
            layout_signature: req.layout_signature,
            tainted: req.tainted,
            backed_up_prefix_rows: backed_up,
            parked_tokens: req.parked_tokens,
            overwritten_prefix_rows: 0,
            side_request_count: 0,
            total_side_tokens_executed: 0,
            last_batch_len: req.last_batch_len.max(1),
            recurrent_state: req.recurrent_state,
            mtp_companion_state: req.mtp_companion_state,
            mtp_companion_crc32c: mtp_crc,
        });
        self.stats.total_parks = self.stats.total_parks.saturating_add(1);
        Ok(())
    }

    /// Classify an incoming request into the exact 3-way `COLI_PARK` decision (`1`, `0`, `-1`).
    #[must_use]
    pub fn classify_incoming(
        &self,
        incoming_tokens: &[u32],
        expected_gen_tokens: usize,
        model_fingerprint_crc32c: u32,
        layout_signature: u64,
        tainted: bool,
    ) -> ParkDecision {
        let Some(ref p) = self.parked else {
            return ParkDecision::DropParkedForNewLongSession;
        };

        // Incompatible model or layout invalidates the parked slot immediately.
        if p.model_fingerprint_crc32c != model_fingerprint_crc32c
            || p.layout_signature != layout_signature
        {
            return ParkDecision::DropParkedForNewLongSession;
        }

        // Case 1 (`1`): Incoming prompt resumes/extends the parked main conversation.
        let resumes_main = p.tainted == tainted
            && incoming_tokens.len() >= p.parked_tokens.len()
            && incoming_tokens.starts_with(&p.parked_tokens);
        if resumes_main {
            let within_overwrite_cap = p.overwritten_prefix_rows <= p.backed_up_prefix_rows
                && p.overwritten_prefix_rows <= self.config.max_short_gen;
            return if within_overwrite_cap {
                ParkDecision::RestoreParkedMain
            } else {
                ParkDecision::DropParkedForNewLongSession
            };
        }

        // Case 0 (`0`): Bounded short side request keeps the main conversation parked.
        let projected_side_rows = incoming_tokens.len().saturating_add(expected_gen_tokens);
        let fits_short_side_budget = incoming_tokens.len() < self.config.min_tokens
            && projected_side_rows <= self.config.max_short_gen
            && projected_side_rows <= p.backed_up_prefix_rows;
        if fits_short_side_budget {
            ParkDecision::KeepParkedForShortSideRequest
        } else {
            // Case -1 (`-1`): Divergent long session drops the parked main conversation.
            ParkDecision::DropParkedForNewLongSession
        }
    }

    /// Record rows touched by an interleaved short side request while keeping the main state parked.
    pub fn record_side_request_rows(&mut self, rows_written: usize, total_side_tokens: usize) {
        if let Some(ref mut p) = self.parked {
            p.overwritten_prefix_rows = p.overwritten_prefix_rows.max(rows_written);
            p.side_request_count = p.side_request_count.saturating_add(1);
            p.total_side_tokens_executed = p
                .total_side_tokens_executed
                .saturating_add(total_side_tokens);
            self.stats.total_short_side_bypasses =
                self.stats.total_short_side_bypasses.saturating_add(1);
        }
    }

    /// Transactionally validate and take the parked main conversation for lossless restoration.
    ///
    /// Rejects fail-closed (and drops unrecoverable state on layout/overwrite/corruption violations)
    /// without returning stale KV, DeltaNet, or `mtp_gpu` companion rows.
    pub fn try_restore(
        &mut self,
        incoming_tokens: &[u32],
        model_fingerprint_crc32c: u32,
        layout_signature: u64,
        tainted: bool,
    ) -> Result<ParkedConversation<S>, ParkError> {
        let Some(ref p) = self.parked else {
            return Err(ParkError::NoParkedConversation);
        };

        if p.model_fingerprint_crc32c != model_fingerprint_crc32c {
            let err = ParkError::FingerprintMismatch {
                expected: p.model_fingerprint_crc32c,
                actual: model_fingerprint_crc32c,
            };
            self.parked = None;
            self.stats.total_transactional_rejects =
                self.stats.total_transactional_rejects.saturating_add(1);
            return Err(err);
        }
        if p.layout_signature != layout_signature {
            let err = ParkError::LayoutChanged {
                expected: p.layout_signature,
                actual: layout_signature,
            };
            self.parked = None;
            self.stats.total_transactional_rejects =
                self.stats.total_transactional_rejects.saturating_add(1);
            return Err(err);
        }
        if p.tainted != tainted {
            self.stats.total_transactional_rejects =
                self.stats.total_transactional_rejects.saturating_add(1);
            return Err(ParkError::TaintMismatch {
                parked_tainted: p.tainted,
                request_tainted: tainted,
            });
        }
        if incoming_tokens.len() < p.parked_tokens.len()
            || !incoming_tokens.starts_with(&p.parked_tokens)
        {
            self.stats.total_transactional_rejects =
                self.stats.total_transactional_rejects.saturating_add(1);
            return Err(ParkError::PrefixMismatch {
                parked_len: p.parked_tokens.len(),
                incoming_len: incoming_tokens.len(),
            });
        }
        if p.overwritten_prefix_rows > p.backed_up_prefix_rows
            || p.overwritten_prefix_rows > self.config.max_short_gen
        {
            let err = ParkError::SideRequestExceededPrefixRows {
                overwritten_rows: p.overwritten_prefix_rows,
                backed_up_rows: p.backed_up_prefix_rows,
                max_short_gen: self.config.max_short_gen,
            };
            self.parked = None;
            self.stats.total_transactional_rejects =
                self.stats.total_transactional_rejects.saturating_add(1);
            return Err(err);
        }
        if let Some(ref mtp_bytes) = p.mtp_companion_state {
            let actual_crc = crc32c(mtp_bytes);
            if actual_crc != p.mtp_companion_crc32c {
                let err = ParkError::MtpCompanionCorrupt {
                    expected_crc32c: p.mtp_companion_crc32c,
                    actual_crc32c: actual_crc,
                };
                self.parked = None;
                self.stats.total_transactional_rejects =
                    self.stats.total_transactional_rejects.saturating_add(1);
                return Err(err);
            }
        }

        let restored = self.parked.take().expect("parked checked above");
        self.stats.total_restores = self.stats.total_restores.saturating_add(1);
        Ok(restored)
    }

    /// Explicitly drop any parked conversation (e.g., on `-1` `DropParkedForNewLongSession`).
    pub fn drop_parked(&mut self) -> Option<ParkedConversation<S>> {
        let prev = self.parked.take();
        if prev.is_some() {
            self.stats.total_drops = self.stats.total_drops.saturating_add(1);
        }
        prev
    }

    /// Clear parked state without recording a drop (used on full cache reset).
    pub fn clear(&mut self) {
        self.parked = None;
    }
}

/// Portable `DHHAND01` handoff envelope metadata used for pre-restore taint, model fingerprint,
/// and prefix identity checks before loading KV + `30L` DeltaNet state (`0` OS I/O).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandoffEnvelopeMeta {
    pub model_fingerprint_crc32c: u32,
    pub kv_quant_mode: KvQuantMode,
    pub seq_len: usize,
    pub tainted: bool,
    pub source_session_hash: u64,
    pub created_unix_secs: u64,
    pub token_prefix_hash: u64,
    pub gqa_layer_count: u32,
    pub deltanet_layer_count: u32,
}

impl HandoffEnvelopeMeta {
    /// Extract portable envelope metadata from a verified [`HandoffHeader`].
    #[must_use]
    pub fn from_header(hdr: &HandoffHeader, token_prefix_hash: u64) -> Option<Self> {
        let kv_quant_mode = hdr.kv_quant_mode_enum()?;
        let seq_len = usize::try_from(hdr.seq_len).ok()?;
        Some(Self {
            model_fingerprint_crc32c: hdr.model_fingerprint_crc32c,
            kv_quant_mode,
            seq_len,
            tainted: hdr.is_tainted(),
            source_session_hash: hdr.source_session_hash,
            created_unix_secs: hdr.created_unix_secs,
            token_prefix_hash,
            gqa_layer_count: hdr.gqa_layer_count,
            deltanet_layer_count: hdr.deltanet_layer_count,
        })
    }
}

/// Fail-closed validation errors for portable handoff envelope/taint checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HandoffVerificationError {
    EmptySequence,
    FingerprintMismatch { expected: u32, actual: u32 },
    KvQuantModeMismatch { expected: KvQuantMode, actual: KvQuantMode },
    TaintedStateRejected,
    TokenPrefixHashMismatch { expected: u64, actual: u64 },
}

impl core::fmt::Display for HandoffVerificationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptySequence => write!(f, "handoff seq_len must be >= 1"),
            Self::FingerprintMismatch { expected, actual } => {
                write!(f, "handoff model fingerprint mismatch (expected 0x{expected:08x}, got 0x{actual:08x})")
            }
            Self::KvQuantModeMismatch { expected, actual } => {
                write!(f, "handoff kv_quant_mode mismatch (expected {expected:?}, got {actual:?})")
            }
            Self::TaintedStateRejected => {
                write!(f, "tainted handoff state rejected by clean-session policy")
            }
            Self::TokenPrefixHashMismatch { expected, actual } => {
                write!(f, "handoff token prefix hash mismatch (expected 0x{expected:016x}, got 0x{actual:016x})")
            }
        }
    }
}

/// Validate portable handoff envelope metadata fail-closed prior to restoring GPU/DeltaNet state.
pub fn verify_handoff_envelope_meta(
    meta: &HandoffEnvelopeMeta,
    expected_fingerprint_crc32c: u32,
    pinned_kv_quant_mode: Option<KvQuantMode>,
    reject_tainted: bool,
) -> Result<(), HandoffVerificationError> {
    if meta.seq_len == 0 {
        return Err(HandoffVerificationError::EmptySequence);
    }
    if meta.model_fingerprint_crc32c != expected_fingerprint_crc32c {
        return Err(HandoffVerificationError::FingerprintMismatch {
            expected: expected_fingerprint_crc32c,
            actual: meta.model_fingerprint_crc32c,
        });
    }
    if let Some(pinned) = pinned_kv_quant_mode {
        if meta.kv_quant_mode != pinned {
            return Err(HandoffVerificationError::KvQuantModeMismatch {
                expected: pinned,
                actual: meta.kv_quant_mode,
            });
        }
    }
    if reject_tainted && meta.tainted {
        return Err(HandoffVerificationError::TaintedStateRejected);
    }
    Ok(())
}

/// Monotonic Clause 20 taint propagation across handoff export/import boundaries.
#[must_use]
pub const fn propagate_handoff_taint(session_tainted: bool, packet_tainted: bool) -> bool {
    session_tainted || packet_tainted
}

/// Join a session's [`TaintLevel`] with an imported packet's taint flag monotonically.
#[must_use]
pub const fn effective_handoff_taint_level(
    session_taint: TaintLevel,
    packet_tainted: bool,
) -> TaintLevel {
    if packet_tainted {
        session_taint.join(TaintLevel::UntrustedRead)
    } else {
        session_taint
    }
}

/// Return `true` iff a handoff state may be persisted as clean long-term hippocampus/sleep memory.
#[must_use]
pub const fn handoff_allows_clean_persistence(
    origin: ProviderOrigin,
    session_taint: TaintLevel,
    packet_tainted: bool,
) -> bool {
    allows_hippocampus_or_sleep_write(
        origin,
        effective_handoff_taint_level(session_taint, packet_tainted),
    )
}

/// Deterministic prefix hash for `DHHAND01` handoff token-ID binding.
#[must_use]
pub fn compute_handoff_token_prefix_hash(tokens: &[u32]) -> u64 {
    compute_prefix_hash64(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coli_park_three_way_decisions_and_transactional_restore() {
        let mut park: HybridConversationPark<Vec<u8>> = HybridConversationPark::with_defaults();
        assert_eq!(park.config().min_tokens, 1024);
        assert_eq!(park.config().max_short_gen, 4096);

        let main_tokens: Vec<u32> = (1..=1024).collect();
        let mtp_bytes = vec![0xAA, 0xBB, 0xCC, 0xDD];
        park.park(ParkRequest {
            parked_tokens: main_tokens.clone(),
            backed_up_prefix_rows: None,
            model_fingerprint_crc32c: 0x1234_5678,
            layout_signature: 0xABCD_0001,
            tainted: false,
            last_batch_len: 2,
            recurrent_state: vec![1, 2, 3, 4],
            mtp_companion_state: Some(mtp_bytes.clone()),
        })
        .expect("park 1024-token main session");

        // 1. Short Solace 1-token side request -> KeepParkedForShortSideRequest (0)
        let side_tokens = vec![9001, 9002, 9003];
        let dec_side = park.classify_incoming(&side_tokens, 1, 0x1234_5678, 0xABCD_0001, false);
        assert_eq!(dec_side, ParkDecision::KeepParkedForShortSideRequest);
        assert_eq!(dec_side.code(), 0);
        park.record_side_request_rows(4, 4);
        assert!(park.is_parked());
        assert_eq!(park.overwritten_prefix_rows(), 4);

        // 2. Main conversation returns with follow-up tokens -> RestoreParkedMain (1)
        let mut resumed_tokens = main_tokens.clone();
        resumed_tokens.extend_from_slice(&[5001, 5002]);
        let dec_resume =
            park.classify_incoming(&resumed_tokens, 64, 0x1234_5678, 0xABCD_0001, false);
        assert_eq!(dec_resume, ParkDecision::RestoreParkedMain);
        assert_eq!(dec_resume.code(), 1);

        let restored = park
            .try_restore(&resumed_tokens, 0x1234_5678, 0xABCD_0001, false)
            .expect("lossless restore");
        assert_eq!(restored.recurrent_state, vec![1, 2, 3, 4]);
        assert_eq!(restored.mtp_companion_state, Some(mtp_bytes));
        assert!(!park.is_parked());

        // 3. New long divergent session -> DropParkedForNewLongSession (-1)
        park.park(ParkRequest {
            parked_tokens: main_tokens,
            backed_up_prefix_rows: None,
            model_fingerprint_crc32c: 0x1234_5678,
            layout_signature: 0xABCD_0001,
            tainted: false,
            last_batch_len: 1,
            recurrent_state: vec![9],
            mtp_companion_state: None,
        })
        .expect("re-park");
        let new_long: Vec<u32> = (10_000..11_200).collect();
        let dec_drop = park.classify_incoming(&new_long, 128, 0x1234_5678, 0xABCD_0001, false);
        assert_eq!(dec_drop, ParkDecision::DropParkedForNewLongSession);
        assert_eq!(dec_drop.code(), -1);
    }

    #[test]
    fn test_coli_park_rejects_restore_on_prefix_overwrite_or_layout_change() {
        let mut park: HybridConversationPark<u32> = HybridConversationPark::new(ParkConfig {
            min_tokens: 16,
            max_short_gen: 64,
        });
        let main_tokens: Vec<u32> = (1..=32).collect();

        // Reject when side request exceeds backed_up_prefix_rows
        park.park(ParkRequest {
            parked_tokens: main_tokens.clone(),
            backed_up_prefix_rows: Some(16),
            model_fingerprint_crc32c: 0x42,
            layout_signature: 0x11,
            tainted: false,
            last_batch_len: 1,
            recurrent_state: 777,
            mtp_companion_state: None,
        })
        .expect("park with 16-row backup window");
        park.record_side_request_rows(20, 20);
        let err = park
            .try_restore(&main_tokens, 0x42, 0x11, false)
            .expect_err("must reject when overwritten_prefix_rows > backed_up_prefix_rows");
        assert!(matches!(
            err,
            ParkError::SideRequestExceededPrefixRows {
                overwritten_rows: 20,
                backed_up_rows: 16,
                ..
            }
        ));
        assert!(!park.is_parked(), "transactional reject clears corrupt park");

        // Reject when layout_signature changes (e.g. KvQuantMode switch)
        park.park(ParkRequest {
            parked_tokens: main_tokens.clone(),
            backed_up_prefix_rows: None,
            model_fingerprint_crc32c: 0x42,
            layout_signature: 0x11,
            tainted: false,
            last_batch_len: 1,
            recurrent_state: 888,
            mtp_companion_state: None,
        })
        .expect("park again");
        let err_layout = park
            .try_restore(&main_tokens, 0x42, 0x22, false)
            .expect_err("layout change must reject restore");
        assert_eq!(
            err_layout,
            ParkError::LayoutChanged {
                expected: 0x11,
                actual: 0x22
            }
        );
        assert!(!park.is_parked());
    }
}
