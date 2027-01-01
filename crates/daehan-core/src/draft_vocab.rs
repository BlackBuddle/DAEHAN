// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Adaptive `16K` speculative draft vocabulary (`M26`, `#![forbid(unsafe_code)]`, `0` OS/FS/net):
//! - Dynamic per-token frequency table halving all counts every `1,024` observed tokens.
//! - Active draft vocab selection: top `16,000` tokens + every token with count `>= 3/4` of the
//!   `16,000`th token + **100% of current conversation tokens** (immediately appending any missing
//!   picked token).
//! - Integrity-checked `.dh_vocab_usage` binary serialization rejecting `vocab_size` mismatch or
//!   corrupt trailers fail-closed.

use core::fmt;

use daehan_contract::{crc32c, crc32c_update};

/// Default target core size for the adaptive speculative draft vocabulary (`16,000`).
pub const DRAFT_VOCAB_TARGET_SIZE: usize = 16_000;
/// Periodic token observation interval at which all frequency counts halve (`>>= 1`).
pub const DRAFT_VOCAB_HALVING_INTERVAL: u64 = 1_024;
/// Binary header magic for `.dh_vocab_usage` files.
pub const DH_VOCAB_USAGE_MAGIC: [u8; 8] = *b"DHVUSG01";
/// Binary trailer magic for `.dh_vocab_usage` files.
pub const DH_VOCAB_USAGE_TRAILER_MAGIC: [u8; 8] = *b"DHVEND01";
/// Binary wire version for `.dh_vocab_usage`.
pub const DH_VOCAB_USAGE_VERSION: u16 = 1;

const HEADER_BYTES: usize = 40;
const TRAILER_BYTES: usize = 12;
const UNMAPPED_DRAFT_IDX: u32 = u32::MAX;

/// Fail-closed validation and binary decoding errors for `.dh_vocab_usage` and [`DraftVocabTracker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftVocabError {
    InvalidVocabSize(usize),
    Truncated { expected_min: usize, actual: usize },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u16),
    VocabSizeMismatch { expected: usize, actual: usize },
    LengthMismatch { expected: usize, actual: usize },
    CorruptTrailer([u8; 8]),
    CrcMismatch { expected: u32, actual: u32 },
}

impl fmt::Display for DraftVocabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVocabSize(n) => write!(f, "invalid vocab_size: {n}"),
            Self::Truncated {
                expected_min,
                actual,
            } => write!(
                f,
                "truncated .dh_vocab_usage payload: expected >= {expected_min} B, got {actual} B"
            ),
            Self::InvalidMagic(m) => write!(f, "invalid .dh_vocab_usage magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .dh_vocab_usage version: {v}"),
            Self::VocabSizeMismatch { expected, actual } => write!(
                f,
                ".dh_vocab_usage vocab_size mismatch: expected {expected}, got {actual}"
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                ".dh_vocab_usage length mismatch: expected {expected} B, got {actual} B"
            ),
            Self::CorruptTrailer(t) => write!(f, "corrupt .dh_vocab_usage trailer: {t:?}"),
            Self::CrcMismatch { expected, actual } => write!(
                f,
                ".dh_vocab_usage CRC32C mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
        }
    }
}

impl std::error::Error for DraftVocabError {}

/// Active speculative draft vocabulary projection with `O(1)` full-vocab <-> draft-index mapping
/// and immediate append of any missing picked conversation token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdaptiveDraftVocab {
    vocab_size: usize,
    draft_to_vocab: Vec<u32>,
    vocab_to_draft: Vec<u32>,
    core_threshold_count: u32,
    borderline_included: usize,
    conversation_appended: usize,
}

impl AdaptiveDraftVocab {
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.draft_to_vocab.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.draft_to_vocab.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    #[must_use]
    pub fn token_ids(&self) -> &[u32] {
        &self.draft_to_vocab
    }

    #[inline]
    #[must_use]
    pub const fn core_threshold_count(&self) -> u32 {
        self.core_threshold_count
    }

    #[inline]
    #[must_use]
    pub const fn borderline_included(&self) -> usize {
        self.borderline_included
    }

    #[inline]
    #[must_use]
    pub const fn conversation_appended(&self) -> usize {
        self.conversation_appended
    }

    #[inline]
    #[must_use]
    pub fn contains_token(&self, token_id: u32) -> bool {
        self.draft_index_of(token_id).is_some()
    }

    #[inline]
    #[must_use]
    pub fn draft_index_of(&self, token_id: u32) -> Option<usize> {
        self.vocab_to_draft
            .get(token_id as usize)
            .copied()
            .filter(|&idx| idx != UNMAPPED_DRAFT_IDX)
            .map(|idx| idx as usize)
    }

    /// Immediately append a picked/emitted token if it is valid and absent from the active draft
    /// vocabulary, preserving 100% coverage of current conversation tokens.
    ///
    /// Returns `true` iff the token was newly appended.
    pub fn ensure_picked_token(&mut self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return false;
        }
        if self.vocab_to_draft[idx] != UNMAPPED_DRAFT_IDX {
            return false;
        }
        let draft_idx = self.draft_to_vocab.len() as u32;
        self.draft_to_vocab.push(token_id);
        self.vocab_to_draft[idx] = draft_idx;
        self.conversation_appended = self.conversation_appended.saturating_add(1);
        true
    }
}

/// Dynamic token frequency tracker with periodic `1,024`-token halving and `.dh_vocab_usage`
/// binary serialization (`M26`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftVocabTracker {
    counts: Vec<u32>,
    halving_interval: u64,
    tokens_since_halving: u64,
    total_observations: u64,
    halving_epochs: u64,
}

impl DraftVocabTracker {
    pub fn new(vocab_size: usize) -> Result<Self, DraftVocabError> {
        Self::with_halving_interval(vocab_size, DRAFT_VOCAB_HALVING_INTERVAL)
    }

    pub fn with_halving_interval(
        vocab_size: usize,
        halving_interval: u64,
    ) -> Result<Self, DraftVocabError> {
        if vocab_size == 0 || vocab_size > (u32::MAX as usize) {
            return Err(DraftVocabError::InvalidVocabSize(vocab_size));
        }
        Ok(Self {
            counts: vec![0u32; vocab_size],
            halving_interval: halving_interval.max(1),
            tokens_since_halving: 0,
            total_observations: 0,
            halving_epochs: 0,
        })
    }

    #[inline]
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.counts.len()
    }

    #[inline]
    #[must_use]
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }

    #[inline]
    #[must_use]
    pub fn count_of(&self, token_id: u32) -> u32 {
        self.counts.get(token_id as usize).copied().unwrap_or(0)
    }

    #[inline]
    #[must_use]
    pub const fn total_observations(&self) -> u64 {
        self.total_observations
    }

    #[inline]
    #[must_use]
    pub const fn halving_epochs(&self) -> u64 {
        self.halving_epochs
    }

    /// Observe one committed token; halves all counts (`>>= 1`) every `halving_interval` (`1,024`) tokens.
    pub fn observe_token(&mut self, token_id: u32) {
        let idx = token_id as usize;
        if idx >= self.counts.len() {
            return;
        }
        self.counts[idx] = self.counts[idx].saturating_add(1);
        self.total_observations = self.total_observations.saturating_add(1);
        self.tokens_since_halving = self.tokens_since_halving.saturating_add(1);
        if self.tokens_since_halving >= self.halving_interval {
            self.tokens_since_halving = 0;
            self.halving_epochs = self.halving_epochs.saturating_add(1);
            for c in &mut self.counts {
                *c >>= 1;
            }
        }
    }

    /// Observe a slice of tokens in sequence.
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.observe_token(tok);
        }
    }

    /// Build an [`AdaptiveDraftVocab`] containing:
    /// 1. Top `target_size` (`16,000`) tokens by descending frequency count,
    /// 2. Every additional token with `count >= 3/4` of the `target_size`-th token's count,
    /// 3. **100%** of `conversation_tokens` (appending any not already present).
    #[must_use]
    pub fn select_draft_vocab(
        &self,
        target_size: usize,
        conversation_tokens: &[u32],
    ) -> AdaptiveDraftVocab {
        let vocab_size = self.counts.len();
        let mut order: Vec<u32> = (0..vocab_size).map(|i| i as u32).collect();
        order.sort_by(|&a, &b| {
            self.counts[b as usize]
                .cmp(&self.counts[a as usize])
                .then_with(|| a.cmp(&b))
        });

        let core_k = target_size.min(vocab_size);
        let threshold_count = if core_k > 0 {
            self.counts[order[core_k - 1] as usize]
        } else {
            0
        };

        let mut vocab_to_draft = vec![UNMAPPED_DRAFT_IDX; vocab_size];
        let mut draft_to_vocab = Vec::with_capacity(core_k + conversation_tokens.len().min(2048));

        for &tok in &order[..core_k] {
            let d_idx = draft_to_vocab.len() as u32;
            draft_to_vocab.push(tok);
            vocab_to_draft[tok as usize] = d_idx;
        }

        // Include every token with count >= (3/4) * threshold_count (exact integer check: 4*c >= 3*T).
        let mut borderline_included = 0usize;
        if threshold_count > 0 {
            let min_scaled = u64::from(threshold_count) * 3;
            for &tok in &order[core_k..] {
                let c = u64::from(self.counts[tok as usize]);
                if c * 4 >= min_scaled {
                    let d_idx = draft_to_vocab.len() as u32;
                    draft_to_vocab.push(tok);
                    vocab_to_draft[tok as usize] = d_idx;
                    borderline_included += 1;
                } else {
                    break; // `order` is descending by count
                }
            }
        }

        let mut vocab = AdaptiveDraftVocab {
            vocab_size,
            draft_to_vocab,
            vocab_to_draft,
            core_threshold_count: threshold_count,
            borderline_included,
            conversation_appended: 0,
        };
        for &tok in conversation_tokens {
            vocab.ensure_picked_token(tok);
        }
        vocab
    }

    /// Serialize into `.dh_vocab_usage` binary wire format with header, counts, CRC32C, and trailer.
    #[must_use]
    pub fn to_dh_vocab_usage_bytes(&self) -> Vec<u8> {
        let body_bytes = self.counts.len() * 4;
        let mut buf = Vec::with_capacity(HEADER_BYTES + body_bytes + TRAILER_BYTES);
        buf.extend_from_slice(&DH_VOCAB_USAGE_MAGIC);
        buf.extend_from_slice(&DH_VOCAB_USAGE_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&(self.counts.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.total_observations.to_le_bytes());
        buf.extend_from_slice(&self.tokens_since_halving.to_le_bytes());
        buf.extend_from_slice(&self.halving_epochs.to_le_bytes());
        debug_assert_eq!(buf.len(), HEADER_BYTES);

        for &c in &self.counts {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        let crc = crc32c_update(crc32c(&buf[..HEADER_BYTES]), &buf[HEADER_BYTES..]);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&DH_VOCAB_USAGE_TRAILER_MAGIC);
        buf
    }

    /// Deserialize `.dh_vocab_usage` bytes, rejecting mismatched `vocab_size`, corrupt trailers, or
    /// CRC mismatches fail-closed.
    pub fn from_dh_vocab_usage_bytes(
        bytes: &[u8],
        expected_vocab_size: usize,
    ) -> Result<Self, DraftVocabError> {
        if expected_vocab_size == 0 || expected_vocab_size > (u32::MAX as usize) {
            return Err(DraftVocabError::InvalidVocabSize(expected_vocab_size));
        }
        let min_len = HEADER_BYTES + TRAILER_BYTES;
        if bytes.len() < min_len {
            return Err(DraftVocabError::Truncated {
                expected_min: min_len,
                actual: bytes.len(),
            });
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != DH_VOCAB_USAGE_MAGIC {
            return Err(DraftVocabError::InvalidMagic(magic));
        }
        let version = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
        if version != DH_VOCAB_USAGE_VERSION {
            return Err(DraftVocabError::UnsupportedVersion(version));
        }
        let vocab_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if vocab_size != expected_vocab_size {
            return Err(DraftVocabError::VocabSizeMismatch {
                expected: expected_vocab_size,
                actual: vocab_size,
            });
        }
        let expected_len = HEADER_BYTES
            .checked_add(vocab_size.saturating_mul(4))
            .and_then(|n| n.checked_add(TRAILER_BYTES))
            .ok_or(DraftVocabError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
        if bytes.len() != expected_len {
            return Err(DraftVocabError::LengthMismatch {
                expected: expected_len,
                actual: bytes.len(),
            });
        }

        let trailer_off = bytes.len() - TRAILER_BYTES;
        let mut trailer_magic = [0u8; 8];
        trailer_magic.copy_from_slice(&bytes[trailer_off + 4..]);
        if trailer_magic != DH_VOCAB_USAGE_TRAILER_MAGIC {
            return Err(DraftVocabError::CorruptTrailer(trailer_magic));
        }
        let stored_crc = u32::from_le_bytes(bytes[trailer_off..trailer_off + 4].try_into().unwrap());
        let calc_crc = crc32c_update(
            crc32c(&bytes[..HEADER_BYTES]),
            &bytes[HEADER_BYTES..trailer_off],
        );
        if stored_crc != calc_crc {
            return Err(DraftVocabError::CrcMismatch {
                expected: stored_crc,
                actual: calc_crc,
            });
        }

        let total_observations = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let tokens_since_halving = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let halving_epochs = u64::from_le_bytes(bytes[32..40].try_into().unwrap());

        let mut counts = Vec::with_capacity(vocab_size);
        for i in 0..vocab_size {
            let off = HEADER_BYTES + i * 4;
            counts.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        }

        Ok(Self {
            counts,
            halving_interval: DRAFT_VOCAB_HALVING_INTERVAL,
            tokens_since_halving: tokens_since_halving % DRAFT_VOCAB_HALVING_INTERVAL,
            total_observations,
            halving_epochs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_halving_every_1024_tokens_and_three_quarter_borderline_and_conv_coverage() {
        let mut tracker = DraftVocabTracker::new(64).expect("tracker");
        // Observe 1,024 tokens: token 0 gets 100 hits, tokens 1..=3 get 40 hits, token 4 gets 30 (3/4 of 40),
        // token 5 gets 29 (< 3/4 of 40), remaining hits on token 6.
        for _ in 0..100 {
            tracker.observe_token(0);
        }
        for tok in 1..=3u32 {
            for _ in 0..40 {
                tracker.observe_token(tok);
            }
        }
        for _ in 0..30 {
            tracker.observe_token(4);
        }
        for _ in 0..29 {
            tracker.observe_token(5);
        }
        assert_eq!(tracker.halving_epochs(), 0);
        assert_eq!(tracker.count_of(0), 100);

        // Push observations up to exactly 1,024 -> triggers halving (`>>= 1`).
        let rem = (DRAFT_VOCAB_HALVING_INTERVAL - tracker.total_observations()) as usize;
        for _ in 0..rem {
            tracker.observe_token(6);
        }
        assert_eq!(tracker.halving_epochs(), 1);
        assert_eq!(tracker.count_of(0), 50);
        assert_eq!(tracker.count_of(1), 20);
        assert_eq!(tracker.count_of(4), 15); // 15 == 3/4 of 20!
        assert_eq!(tracker.count_of(5), 14); // 14 < 3/4 of 20!

        // Select top 5 tokens ([6, 0, 1, 2, 3] where 5th token has count=20) + >=3/4 borderline (token 4=15)
        // + 100% conversation tokens ([55, 60]).
        let mut active = tracker.select_draft_vocab(5, &[55, 60]);
        assert_eq!(active.core_threshold_count(), 20);
        assert_eq!(active.borderline_included(), 1);
        assert!(active.contains_token(4), "token 4 (>= 3/4 of 5th) must be included");
        assert!(!active.contains_token(5), "token 5 (< 3/4 of 5th) must be excluded");
        assert!(active.contains_token(55) && active.contains_token(60));
        assert_eq!(active.conversation_appended(), 2);

        // Immediate append of a newly picked conversation token.
        assert!(!active.contains_token(63));
        assert!(active.ensure_picked_token(63));
        assert!(active.contains_token(63));
        assert!(!active.ensure_picked_token(63));
    }

    #[test]
    fn test_dh_vocab_usage_serialization_rejects_mismatch_and_corrupt_trailer() {
        let mut tracker = DraftVocabTracker::new(32).expect("tracker");
        tracker.observe_tokens(&[0, 1, 1, 7, 7, 7, 31]);
        let bytes = tracker.to_dh_vocab_usage_bytes();

        let restored = DraftVocabTracker::from_dh_vocab_usage_bytes(&bytes, 32).expect("roundtrip");
        assert_eq!(restored, tracker);

        // Mismatched vocab_size -> clean error.
        assert!(matches!(
            DraftVocabTracker::from_dh_vocab_usage_bytes(&bytes, 64),
            Err(DraftVocabError::VocabSizeMismatch {
                expected: 64,
                actual: 32
            })
        ));

        // Corrupt trailer magic -> clean error.
        let mut bad_trailer = bytes.clone();
        let last = bad_trailer.len() - 1;
        bad_trailer[last] ^= 0xFF;
        assert!(matches!(
            DraftVocabTracker::from_dh_vocab_usage_bytes(&bad_trailer, 32),
            Err(DraftVocabError::CorruptTrailer(_))
        ));

        // Corrupt body byte -> CRC mismatch error.
        let mut bad_body = bytes.clone();
        bad_body[HEADER_BYTES + 2] ^= 0x01;
        assert!(matches!(
            DraftVocabTracker::from_dh_vocab_usage_bytes(&bad_body, 32),
            Err(DraftVocabError::CrcMismatch { .. })
        ));
    }
}
