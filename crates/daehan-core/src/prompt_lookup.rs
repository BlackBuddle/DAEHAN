// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O `16K`-window `O(1)` N-gram `PromptLookupRing` (`n = 2..=6`, longest-match
//! priority `6 -> 2`, `0` VRAM, `0` heap allocations after construction; `#![forbid(unsafe_code)]`).

/// Fixed circular token history window capacity (`16,384` tokens, power of two).
pub const PROMPT_LOOKUP_WINDOW: usize = 16_384;
/// Minimum indexed N-gram length.
pub const PROMPT_LOOKUP_MIN_NGRAM: usize = 2;
/// Maximum indexed N-gram length.
pub const PROMPT_LOOKUP_MAX_NGRAM: usize = 6;
/// Maximum speculative draft tokens proposed per lookup (`M = 12` => `K <= 11`).
pub const PROMPT_LOOKUP_MAX_DRAFT: usize = 11;

const RING_MASK: usize = PROMPT_LOOKUP_WINDOW - 1;
const NUM_ORDERS: usize = PROMPT_LOOKUP_MAX_NGRAM - PROMPT_LOOKUP_MIN_NGRAM + 1;
const BUCKETS_PER_ORDER: usize = 8_192;
const BUCKET_MASK: usize = BUCKETS_PER_ORDER - 1;

#[derive(Debug, Clone, Copy, Default)]
struct LookupWay {
    hash: u64,
    /// 1-based monotonic sequence index (`pos + 1`) of the newest occurrence (`0` = empty).
    latest_seq: u64,
    /// 1-based monotonic sequence index (`pos + 1`) of the prior occurrence (`0` = empty).
    prev_seq: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct LookupBucket {
    ways: [LookupWay; 2],
}

#[inline]
const fn mix_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_ring_suffix(ring: &[u32], end_pos: u64, n: usize) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ ((n as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let start_pos = end_pos + 1 - (n as u64);
    for k in 0..n {
        let tok = ring[((start_pos + (k as u64)) as usize) & RING_MASK];
        h = mix_u64(h.wrapping_add(u64::from(tok).wrapping_add(0x517C_C1B7_2722_0A95)));
    }
    h
}

/// Pre-allocated fixed-capacity `16K` circular token ring + `O(1)` 2-way hash index for
/// N-grams `n = 2..=6` (longest-match `6 -> 2`, zero post-init heap allocation).
#[derive(Debug, Clone)]
pub struct PromptLookupRing {
    ring: Vec<u32>,
    tables: [Vec<LookupBucket>; NUM_ORDERS],
    total_len: u64,
    epoch_start: u64,
}

impl Default for PromptLookupRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptLookupRing {
    /// Construct a pre-allocated `PromptLookupRing`. Performs all heap allocations upfront so
    /// steady-state `push_token`, `ingest_slice`, `propose_continuation`, and `reset` allocate `0 B`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: vec![0u32; PROMPT_LOOKUP_WINDOW],
            tables: core::array::from_fn(|_| vec![LookupBucket::default(); BUCKETS_PER_ORDER]),
            total_len: 0,
            epoch_start: 0,
        }
    }

    /// Logical `O(1)` reset advancing the live epoch without reallocating or scanning tables.
    #[inline]
    pub fn reset(&mut self) {
        self.epoch_start = self.total_len;
    }

    /// Number of currently live tokens in the circular window (`0..=PROMPT_LOOKUP_WINDOW`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        let active = self.total_len.saturating_sub(self.epoch_start);
        active.min(PROMPT_LOOKUP_WINDOW as u64) as usize
    }

    /// True iff no tokens have been ingested since construction or the last [`Self::reset`].
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_len == self.epoch_start
    }

    /// Total tokens ingested in the current epoch (may exceed `PROMPT_LOOKUP_WINDOW` on wrap).
    #[inline]
    #[must_use]
    pub const fn total_ingested(&self) -> u64 {
        self.total_len.saturating_sub(self.epoch_start)
    }

    /// Fixed resident host memory footprint in bytes (constant across arbitrarily long streams).
    #[inline]
    #[must_use]
    pub fn fixed_memory_bytes(&self) -> usize {
        let ring_bytes = self.ring.capacity() * core::mem::size_of::<u32>();
        let table_bytes: usize = self
            .tables
            .iter()
            .map(|t| t.capacity() * core::mem::size_of::<LookupBucket>())
            .sum();
        ring_bytes + table_bytes
    }

    #[inline]
    const fn min_live_pos(&self) -> u64 {
        let window_floor = self.total_len.saturating_sub(PROMPT_LOOKUP_WINDOW as u64);
        if self.epoch_start > window_floor {
            self.epoch_start
        } else {
            window_floor
        }
    }

    /// Push one token into the circular ring and update `O(1)` `n = 2..=6` suffix tables.
    #[inline]
    pub fn push_token(&mut self, tok: u32) {
        let pos = self.total_len;
        self.ring[(pos as usize) & RING_MASK] = tok;
        self.total_len += 1;

        let active = self.total_len - self.epoch_start;
        let seq = pos + 1;
        let epoch = self.epoch_start;

        for order_idx in 0..NUM_ORDERS {
            let n = PROMPT_LOOKUP_MIN_NGRAM + order_idx;
            if active < (n as u64) {
                break;
            }
            let h = hash_ring_suffix(&self.ring, pos, n);
            let bucket = &mut self.tables[order_idx][(h as usize) & BUCKET_MASK];

            // Update existing live way if hash matches (preserving prior occurrence for lookup).
            if bucket.ways[0].latest_seq > epoch && bucket.ways[0].hash == h {
                bucket.ways[0].prev_seq = bucket.ways[0].latest_seq;
                bucket.ways[0].latest_seq = seq;
                continue;
            }
            if bucket.ways[1].latest_seq > epoch && bucket.ways[1].hash == h {
                bucket.ways[1].prev_seq = bucket.ways[1].latest_seq;
                bucket.ways[1].latest_seq = seq;
                continue;
            }

            // Otherwise replace an empty/stale way or the least-recently updated way.
            let target_way = if bucket.ways[0].latest_seq <= epoch {
                0
            } else if bucket.ways[1].latest_seq <= epoch {
                1
            } else if bucket.ways[0].latest_seq <= bucket.ways[1].latest_seq {
                0
            } else {
                1
            };
            bucket.ways[target_way] = LookupWay {
                hash: h,
                latest_seq: seq,
                prev_seq: 0,
            };
        }
    }

    /// Ingest a slice of prompt or committed tokens sequentially (`0 B` heap allocation).
    #[inline]
    pub fn ingest_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_token(tok);
        }
    }

    #[inline]
    fn exact_ngram_match(&self, cand_end_pos: u64, cur_end_pos: u64, n: usize) -> bool {
        let min_live = self.min_live_pos();
        let n_u64 = n as u64;
        if cand_end_pos + 1 < n_u64 || cand_end_pos >= cur_end_pos {
            return false;
        }
        let cand_start = cand_end_pos + 1 - n_u64;
        if cand_start < min_live {
            return false;
        }
        let cur_start = cur_end_pos + 1 - n_u64;
        for k in 0..n_u64 {
            let a = self.ring[((cand_start + k) as usize) & RING_MASK];
            let b = self.ring[((cur_start + k) as usize) & RING_MASK];
            if a != b {
                return false;
            }
        }
        true
    }

    #[inline]
    fn find_best_match_for_order(&self, cur_end_pos: u64, n: usize) -> (Option<u64>, Option<u64>) {
        let order_idx = n - PROMPT_LOOKUP_MIN_NGRAM;
        let h = hash_ring_suffix(&self.ring, cur_end_pos, n);
        let bucket = &self.tables[order_idx][(h as usize) & BUCKET_MASK];

        let mut best_cand_pos: Option<u64> = None;
        let mut second_cand_pos: Option<u64> = None;
        for way in &bucket.ways {
            if way.hash != h {
                continue;
            }
            for seq in [way.latest_seq, way.prev_seq] {
                if seq == 0 {
                    continue;
                }
                let cand_pos = seq - 1;
                if cand_pos + 1 >= self.total_len {
                    continue;
                }
                if self.exact_ngram_match(cand_pos, cur_end_pos, n) {
                    match best_cand_pos {
                        None => best_cand_pos = Some(cand_pos),
                        Some(prev) if cand_pos > prev => {
                            second_cand_pos = Some(prev);
                            best_cand_pos = Some(cand_pos);
                        }
                        Some(prev) if cand_pos < prev => {
                            if second_cand_pos.is_none_or(|s| cand_pos > s) {
                                second_cand_pos = Some(cand_pos);
                            }
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        (best_cand_pos, second_cand_pos)
    }

    /// Propose up to `max_draft.min(11)` continuation tokens from the longest matching N-gram
    /// suffix (`6 -> min_ngram`), returning `(draft_count, matched_ngram_len)`.
    #[must_use]
    pub fn propose_continuation_with_match_len(
        &self,
        min_ngram: usize,
        max_draft: usize,
        out: &mut [u32],
    ) -> (usize, usize) {
        let limit = max_draft.min(PROMPT_LOOKUP_MAX_DRAFT).min(out.len());
        let min_n = min_ngram.clamp(PROMPT_LOOKUP_MIN_NGRAM, PROMPT_LOOKUP_MAX_NGRAM);
        let active = self.total_len.saturating_sub(self.epoch_start);
        if limit == 0 || active < (min_n as u64) + 1 {
            return (0, 0);
        }

        let cur_end_pos = self.total_len - 1;
        let max_n = (active as usize).min(PROMPT_LOOKUP_MAX_NGRAM);

        for n in (min_n..=max_n).rev() {
            let (best_cand_pos, _) = self.find_best_match_for_order(cur_end_pos, n);
            if let Some(cand_pos) = best_cand_pos {
                let avail = (cur_end_pos - cand_pos) as usize;
                let count = avail.min(limit);
                for (j, slot) in out.iter_mut().take(count).enumerate() {
                    let src_pos = cand_pos + 1 + (j as u64);
                    *slot = self.ring[(src_pos as usize) & RING_MASK];
                }
                return (count, n);
            }
        }
        (0, 0)
    }

    /// Propose up to `max_draft.min(11)` continuation tokens with calibrated predicted-acceptance
    /// priors `probs[j]` for [`ConfidenceSpecGate`] width scheduling (`0 B` heap allocation).
    ///
    /// Note: `probs` drives verification width scheduling ONLY; `T > 0` speculative verification
    /// MUST still use exact `MtpDraftDist::PointMass` (`q = 1.0`) to preserve 0 TVD.
    #[must_use]
    pub fn propose_with_confidence(
        &self,
        min_ngram: usize,
        max_draft: usize,
    ) -> PromptLookupProposal {
        let limit = max_draft.min(PROMPT_LOOKUP_MAX_DRAFT);
        let min_n = min_ngram.clamp(PROMPT_LOOKUP_MIN_NGRAM, PROMPT_LOOKUP_MAX_NGRAM);
        let active = self.total_len.saturating_sub(self.epoch_start);
        if limit == 0 || active < (min_n as u64) + 1 {
            return PromptLookupProposal::default();
        }

        let cur_end_pos = self.total_len - 1;
        let max_n = (active as usize).min(PROMPT_LOOKUP_MAX_NGRAM);

        for n in (min_n..=max_n).rev() {
            let (best_cand_pos, second_cand_pos) = self.find_best_match_for_order(cur_end_pos, n);
            if let Some(cand_pos) = best_cand_pos {
                let avail = (cur_end_pos - cand_pos) as usize;
                let count = avail.min(limit);
                let mut tokens = [0u32; PROMPT_LOOKUP_MAX_DRAFT];
                let mut probs = [0.0f64; PROMPT_LOOKUP_MAX_DRAFT];
                let c0 = (0.50 + 0.08 * (n as f64)).clamp(0.55, 0.96);
                let mut decay = 1.0f64;
                for j in 0..count {
                    let src_pos = cand_pos + 1 + (j as u64);
                    let tok = self.ring[(src_pos as usize) & RING_MASK];
                    tokens[j] = tok;
                    let mut p = (c0 * decay).clamp(0.05, 0.96);
                    if let Some(prev_pos) = second_cand_pos {
                        let prev_src = prev_pos + 1 + (j as u64);
                        if prev_src <= cur_end_pos
                            && self.ring[(prev_src as usize) & RING_MASK] == tok
                        {
                            p = (p + 0.12 * (1.0 - p)).clamp(0.05, 0.98);
                        }
                    }
                    probs[j] = p;
                    decay *= 0.85;
                }
                return PromptLookupProposal {
                    tokens,
                    probs,
                    len: count,
                    matched_ngram_len: n,
                };
            }
        }
        PromptLookupProposal::default()
    }

    /// Propose up to `max_draft.min(11)` continuation tokens using longest-match priority `6 -> 2`.
    #[inline]
    #[must_use]
    pub fn propose_continuation(&self, max_draft: usize, out: &mut [u32]) -> usize {
        self.propose_continuation_with_match_len(PROMPT_LOOKUP_MIN_NGRAM, max_draft, out)
            .0
    }
}

/// Zero-allocation N-gram draft proposal with calibrated predicted-acceptance priors for width scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PromptLookupProposal {
    pub tokens: [u32; PROMPT_LOOKUP_MAX_DRAFT],
    pub probs: [f64; PROMPT_LOOKUP_MAX_DRAFT],
    pub len: usize,
    pub matched_ngram_len: usize,
}

impl PromptLookupProposal {
    /// Active proposed draft tokens (`len in 0..=PROMPT_LOOKUP_MAX_DRAFT`).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }

    /// Calibrated predicted-acceptance priors corresponding to [`Self::as_slice`].
    #[inline]
    #[must_use]
    pub fn probs_slice(&self) -> &[f64] {
        &self.probs[..self.len]
    }
}

/// Resident memory and window telemetry snapshot for [`PromptLookupRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptLookupStats {
    pub window_len: usize,
    pub total_ingested: u64,
    pub fixed_memory_bytes: usize,
}

/// Collect fixed-memory and ingestion telemetry for a [`PromptLookupRing`].
#[must_use]
pub fn prompt_lookup_stats(ring: &PromptLookupRing) -> PromptLookupStats {
    PromptLookupStats {
        window_len: ring.len(),
        total_ingested: ring.total_ingested(),
        fixed_memory_bytes: ring.fixed_memory_bytes(),
    }
}
