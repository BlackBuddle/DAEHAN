// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Conversation-aware expert placement (`place_by_conv`), exponentially decayed usage tracking
//! (half-life `50` tokens), background `EMA + IDF` `TopicPrewarmer`, and identity-verified
//! `.dh_usage` binary serialization (`M17`, `#![forbid(unsafe_code)]`, `0` OS/FS/net).

use core::fmt;

use daehan_contract::{crc32c, sha256};

/// Exponential heat decay half-life in tokens (`heat *= 0.5^(1/50)` per token step).
pub const USAGE_HEAT_HALF_LIFE_TOKENS: f64 = 50.0;
/// Exact per-token exponential decay multiplier `2^(-1/50)`.
pub const USAGE_HEAT_DECAY_PER_TOKEN: f64 = 0.986_232_704_493_359_2;
/// Minimum conversation count threshold for `place_by_conv` frequency-priority ordering.
pub const PLACE_BY_CONV_MIN_CONVS: u32 = 8;
/// Binary magic for `.dh_usage` identity-verified persistence blobs.
pub const DH_USAGE_MAGIC: [u8; 8] = *b"DHUSAG01";
/// Binary wire version for `.dh_usage`.
pub const DH_USAGE_VERSION: u16 = 1;
const DH_USAGE_HEADER_BYTES: usize = 80;
const DH_USAGE_ENTRY_BYTES: usize = 28;

/// Fail-closed validation errors for `.dh_usage` serialization and [`UsageStats`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UsageFileError {
    InvalidDimensions { num_layers: u32, experts_per_layer: u32 },
    Truncated { expected_min: usize, actual: usize },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u16),
    CrcMismatch { expected: u32, actual: u32 },
    IdentityMismatch(&'static str),
    LengthMismatch { expected: usize, actual: usize },
    CorruptEntryHeat { index: usize },
}

impl fmt::Display for UsageFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { num_layers, experts_per_layer } => {
                write!(f, "invalid usage dimensions layers={num_layers} experts={experts_per_layer}")
            }
            Self::Truncated { expected_min, actual } => {
                write!(f, "truncated .dh_usage payload: expected >= {expected_min} B, got {actual} B")
            }
            Self::InvalidMagic(m) => write!(f, "invalid .dh_usage magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .dh_usage version: {v}"),
            Self::CrcMismatch { expected, actual } => {
                write!(f, ".dh_usage CRC32C mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")
            }
            Self::IdentityMismatch(reason) => {
                write!(f, "stale .dh_usage rejected (checkpoint identity mismatch: {reason})")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, ".dh_usage payload length mismatch: expected {expected} B, got {actual} B")
            }
            Self::CorruptEntryHeat { index } => {
                write!(f, ".dh_usage entry[{index}] carries non-finite or negative heat")
            }
        }
    }
}

impl std::error::Error for UsageFileError {}

/// Cryptographic + geometric checkpoint identity bound into every `.dh_usage` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointIdentity {
    pub num_layers: u32,
    pub experts_per_layer: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub layout_tag: u8,
    pub sample_expert_sha256: [u8; 32],
}

impl CheckpointIdentity {
    /// Construct a [`CheckpointIdentity`] hashing `sample_expert_bytes` via pure-Rust SHA-256.
    #[must_use]
    pub fn from_sample_bytes(
        num_layers: u32,
        experts_per_layer: u32,
        hidden_dim: u32,
        intermediate_dim: u32,
        layout_tag: u8,
        sample_expert_bytes: &[u8],
    ) -> Self {
        Self {
            num_layers,
            experts_per_layer,
            hidden_dim,
            intermediate_dim,
            layout_tag,
            sample_expert_sha256: sha256(sample_expert_bytes),
        }
    }
}

/// Per-expert usage counters tracked by [`UsageStats`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ExpertUsageEntry {
    pub total_hits: u64,
    pub conv_count: u32,
    pub heat: f64,
    pub last_conv_id: u64,
}

/// Per-expert usage tracker with half-life `50`-token heat decay, `place_by_conv` placement
/// ordering, and identity-verified `.dh_usage` binary persistence.
#[derive(Debug, Clone, PartialEq)]
pub struct UsageStats {
    identity: CheckpointIdentity,
    entries: Vec<ExpertUsageEntry>,
    token_step: u64,
    completed_convs: u32,
}

impl UsageStats {
    pub fn new(identity: CheckpointIdentity) -> Result<Self, UsageFileError> {
        let total = (identity.num_layers as usize)
            .checked_mul(identity.experts_per_layer as usize)
            .filter(|&n| n > 0 && n <= u32::MAX as usize)
            .ok_or(UsageFileError::InvalidDimensions {
                num_layers: identity.num_layers,
                experts_per_layer: identity.experts_per_layer,
            })?;
        Ok(Self {
            identity,
            entries: vec![ExpertUsageEntry::default(); total],
            token_step: 0,
            completed_convs: 0,
        })
    }

    #[inline]
    #[must_use]
    pub const fn identity(&self) -> &CheckpointIdentity {
        &self.identity
    }

    #[inline]
    #[must_use]
    pub const fn token_step(&self) -> u64 {
        self.token_step
    }

    #[inline]
    #[must_use]
    pub const fn completed_convs(&self) -> u32 {
        self.completed_convs
    }

    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[ExpertUsageEntry] {
        &self.entries
    }

    #[inline]
    #[must_use]
    pub fn global_index(&self, layer: usize, expert_id: usize) -> Option<usize> {
        let nl = self.identity.num_layers as usize;
        let ne = self.identity.experts_per_layer as usize;
        if layer < nl && expert_id < ne {
            Some(layer * ne + expert_id)
        } else {
            None
        }
    }

    /// Advance one token step, applying exact `50`-token half-life exponential decay to all heats.
    pub fn decay_token_step(&mut self) {
        self.decay_n_tokens(1);
    }

    /// Advance `n` token steps using exact exponential decay `0.5^(n / 50)`.
    pub fn decay_n_tokens(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        self.token_step = self.token_step.saturating_add(n);
        let factor = if n == 1 {
            USAGE_HEAT_DECAY_PER_TOKEN
        } else {
            0.5f64.powf((n as f64) / USAGE_HEAT_HALF_LIFE_TOKENS)
        };
        for e in &mut self.entries {
            e.heat *= factor;
            if e.heat < 1e-12 {
                e.heat = 0.0;
            }
        }
    }

    /// Record one routing hit for `(layer, expert_id)` during `conv_id` (`conv_id > 0`).
    ///
    /// Deduplicates `conv_count` within the same `conv_id` so multiple tokens in one conversation
    /// increment `conv_count` at most once.
    pub fn record_hit(&mut self, layer: usize, expert_id: usize, conv_id: u64) {
        if let Some(idx) = self.global_index(layer, expert_id) {
            let e = &mut self.entries[idx];
            e.total_hits = e.total_hits.saturating_add(1);
            e.heat += 1.0;
            if conv_id != 0 && e.last_conv_id != conv_id {
                e.last_conv_id = conv_id;
                e.conv_count = e.conv_count.saturating_add(1);
            }
        }
    }

    pub fn record_conversation_end(&mut self) {
        self.completed_convs = self.completed_convs.saturating_add(1);
    }

    /// Compute deterministic `place_by_conv` global expert placement order:
    /// - Experts with `conv_count >= 8` are placed first, sorted by `(conv_count desc, total_hits desc, global_id asc)`.
    /// - Experts with `conv_count < 8` follow in strictly ascending global ID order.
    #[must_use]
    pub fn place_by_conv(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by(|&a, &b| {
            let ea = &self.entries[a];
            let eb = &self.entries[b];
            let qa = ea.conv_count >= PLACE_BY_CONV_MIN_CONVS;
            let qb = eb.conv_count >= PLACE_BY_CONV_MIN_CONVS;
            match (qa, qb) {
                (true, true) => eb
                    .conv_count
                    .cmp(&ea.conv_count)
                    .then_with(|| eb.total_hits.cmp(&ea.total_hits))
                    .then_with(|| a.cmp(&b)),
                (true, false) => core::cmp::Ordering::Less,
                (false, true) => core::cmp::Ordering::Greater,
                (false, false) => a.cmp(&b),
            }
        });
        order
    }

    /// Serialize into identity-verified `.dh_usage` binary format with CRC32C integrity check.
    #[must_use]
    pub fn to_dh_usage_bytes(&self) -> Vec<u8> {
        let payload_len = self.entries.len() * DH_USAGE_ENTRY_BYTES;
        let mut buf = vec![0u8; DH_USAGE_HEADER_BYTES + payload_len];

        for (i, e) in self.entries.iter().enumerate() {
            let off = DH_USAGE_HEADER_BYTES + i * DH_USAGE_ENTRY_BYTES;
            buf[off..off + 8].copy_from_slice(&e.total_hits.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&e.conv_count.to_le_bytes());
            let clean_heat = if e.heat.is_finite() && e.heat >= 0.0 { e.heat } else { 0.0 };
            buf[off + 12..off + 20].copy_from_slice(&clean_heat.to_bits().to_le_bytes());
            buf[off + 20..off + 28].copy_from_slice(&e.last_conv_id.to_le_bytes());
        }

        buf[0..8].copy_from_slice(&DH_USAGE_MAGIC);
        buf[8..10].copy_from_slice(&DH_USAGE_VERSION.to_le_bytes());
        buf[10] = self.identity.layout_tag;
        buf[11] = 0;
        buf[12..16].copy_from_slice(&self.identity.num_layers.to_le_bytes());
        buf[16..20].copy_from_slice(&self.identity.experts_per_layer.to_le_bytes());
        buf[20..24].copy_from_slice(&self.identity.hidden_dim.to_le_bytes());
        buf[24..28].copy_from_slice(&self.identity.intermediate_dim.to_le_bytes());
        buf[28..60].copy_from_slice(&self.identity.sample_expert_sha256);
        buf[60..68].copy_from_slice(&self.token_step.to_le_bytes());
        buf[68..72].copy_from_slice(&self.completed_convs.to_le_bytes());
        buf[72..76].copy_from_slice(&(self.entries.len() as u32).to_le_bytes());
        let mut crc = crc32c(&buf[0..76]);
        crc = daehan_contract::crc32c_update(crc, &buf[DH_USAGE_HEADER_BYTES..]);
        buf[76..80].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Deserialize `.dh_usage` bytes, rejecting corrupt CRCs or stale checkpoint identities fail-closed.
    pub fn from_dh_usage_bytes(
        bytes: &[u8],
        expected_identity: &CheckpointIdentity,
    ) -> Result<Self, UsageFileError> {
        if bytes.len() < DH_USAGE_HEADER_BYTES {
            return Err(UsageFileError::Truncated {
                expected_min: DH_USAGE_HEADER_BYTES,
                actual: bytes.len(),
            });
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != DH_USAGE_MAGIC {
            return Err(UsageFileError::InvalidMagic(magic));
        }
        let version = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
        if version != DH_USAGE_VERSION {
            return Err(UsageFileError::UnsupportedVersion(version));
        }

        let stored_crc = u32::from_le_bytes(bytes[76..80].try_into().unwrap());
        let mut calc_crc = crc32c(&bytes[0..76]);
        calc_crc = daehan_contract::crc32c_update(calc_crc, &bytes[DH_USAGE_HEADER_BYTES..]);
        if stored_crc != calc_crc {
            return Err(UsageFileError::CrcMismatch {
                expected: stored_crc,
                actual: calc_crc,
            });
        }

        let layout_tag = bytes[10];
        let num_layers = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let experts_per_layer = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let hidden_dim = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let intermediate_dim = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        let mut sample_sha = [0u8; 32];
        sample_sha.copy_from_slice(&bytes[28..60]);

        if layout_tag != expected_identity.layout_tag {
            return Err(UsageFileError::IdentityMismatch("layout_tag"));
        }
        if num_layers != expected_identity.num_layers
            || experts_per_layer != expected_identity.experts_per_layer
            || hidden_dim != expected_identity.hidden_dim
            || intermediate_dim != expected_identity.intermediate_dim
        {
            return Err(UsageFileError::IdentityMismatch("checkpoint geometry"));
        }
        if sample_sha != expected_identity.sample_expert_sha256 {
            return Err(UsageFileError::IdentityMismatch("sample_expert_sha256"));
        }

        let token_step = u64::from_le_bytes(bytes[60..68].try_into().unwrap());
        let completed_convs = u32::from_le_bytes(bytes[68..72].try_into().unwrap());
        let entry_count = u32::from_le_bytes(bytes[72..76].try_into().unwrap()) as usize;
        let expected_entries = (num_layers as usize)
            .checked_mul(experts_per_layer as usize)
            .ok_or(UsageFileError::InvalidDimensions {
                num_layers,
                experts_per_layer,
            })?;
        if entry_count != expected_entries {
            return Err(UsageFileError::IdentityMismatch("entry_count"));
        }
        let expected_bytes = DH_USAGE_HEADER_BYTES
            .checked_add(entry_count.saturating_mul(DH_USAGE_ENTRY_BYTES))
            .ok_or(UsageFileError::LengthMismatch {
                expected: usize::MAX,
                actual: bytes.len(),
            })?;
        if bytes.len() != expected_bytes {
            return Err(UsageFileError::LengthMismatch {
                expected: expected_bytes,
                actual: bytes.len(),
            });
        }

        let mut entries = Vec::with_capacity(entry_count);
        for i in 0..entry_count {
            let off = DH_USAGE_HEADER_BYTES + i * DH_USAGE_ENTRY_BYTES;
            let total_hits = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            let conv_count = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap());
            let heat = f64::from_bits(u64::from_le_bytes(bytes[off + 12..off + 20].try_into().unwrap()));
            let last_conv_id = u64::from_le_bytes(bytes[off + 20..off + 28].try_into().unwrap());
            if !heat.is_finite() || heat < 0.0 {
                return Err(UsageFileError::CorruptEntryHeat { index: i });
            }
            entries.push(ExpertUsageEntry {
                total_hits,
                conv_count,
                heat,
                last_conv_id,
            });
        }

        Ok(Self {
            identity: *expected_identity,
            entries,
            token_step,
            completed_convs,
        })
    }
}

#[derive(Debug, Clone)]
struct TopicCluster {
    centroid: Vec<f32>,
    expert_weights: Vec<(u32, f32)>,
    turn_count: u32,
}

/// Background online `EMA + IDF` topic clusterer that pre-warms domain experts between turns
/// with zero decode hot-path work.
#[derive(Debug, Clone)]
pub struct TopicPrewarmer {
    feature_dim: usize,
    max_clusters: usize,
    ema_alpha: f32,
    similarity_threshold: f32,
    doc_freq: Vec<u32>,
    total_docs: u32,
    clusters: Vec<TopicCluster>,
}

impl TopicPrewarmer {
    pub fn new(
        feature_dim: usize,
        max_clusters: usize,
        ema_alpha: f32,
        similarity_threshold: f32,
    ) -> Result<Self, String> {
        if feature_dim == 0 || max_clusters == 0 {
            return Err("TopicPrewarmer requires non-zero feature_dim and max_clusters".to_owned());
        }
        Ok(Self {
            feature_dim,
            max_clusters,
            ema_alpha: if ema_alpha.is_finite() {
                ema_alpha.clamp(0.05, 1.0)
            } else {
                0.25
            },
            similarity_threshold: if similarity_threshold.is_finite() {
                similarity_threshold.clamp(0.0, 1.0)
            } else {
                0.45
            },
            doc_freq: vec![0u32; feature_dim],
            total_docs: 0,
            clusters: Vec::new(),
        })
    }

    #[must_use]
    pub fn cluster_count(&self) -> usize {
        self.clusters.len()
    }

    fn build_tfidf_unit_vec(&self, features: &[(usize, f32)]) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.feature_dim];
        let docs = (self.total_docs.max(1) as f32) + 1.0;
        for &(raw_idx, raw_tf) in features {
            if !raw_tf.is_finite() || raw_tf <= 0.0 {
                continue;
            }
            let idx = raw_idx % self.feature_dim;
            let df = (self.doc_freq[idx] as f32) + 1.0;
            let idf = (docs / df).ln() + 1.0;
            vec[idx] += raw_tf * idf;
        }
        normalize_l2(&mut vec);
        vec
    }

    /// Background turn observation (off the decode hot path): updates IDF document frequencies,
    /// assigns or creates an EMA topic cluster, and records domain expert affinities.
    pub fn observe_turn_background(
        &mut self,
        feature_counts: &[(usize, f32)],
        active_experts: &[u32],
    ) {
        self.total_docs = self.total_docs.saturating_add(1);
        let mut seen = vec![false; self.feature_dim];
        for &(raw_idx, raw_tf) in feature_counts {
            if raw_tf.is_finite() && raw_tf > 0.0 {
                let idx = raw_idx % self.feature_dim;
                if !seen[idx] {
                    seen[idx] = true;
                    self.doc_freq[idx] = self.doc_freq[idx].saturating_add(1);
                }
            }
        }

        let topic_vec = self.build_tfidf_unit_vec(feature_counts);
        if topic_vec.iter().all(|&v| v == 0.0) {
            return;
        }

        let best = self
            .clusters
            .iter()
            .enumerate()
            .map(|(i, c)| (i, dot_f32(&c.centroid, &topic_vec)))
            .max_by(|a, b| a.1.total_cmp(&b.1));

        let target_idx = match best {
            Some((idx, sim)) if sim >= self.similarity_threshold => idx,
            _ if self.clusters.len() < self.max_clusters => {
                self.clusters.push(TopicCluster {
                    centroid: topic_vec.clone(),
                    expert_weights: Vec::new(),
                    turn_count: 0,
                });
                self.clusters.len() - 1
            }
            Some((idx, _)) => idx,
            None => return,
        };

        let alpha = self.ema_alpha;
        let cluster = &mut self.clusters[target_idx];
        if cluster.turn_count > 0 {
            for (c, &t) in cluster.centroid.iter_mut().zip(topic_vec.iter()) {
                *c = (1.0 - alpha) * *c + alpha * t;
            }
            normalize_l2(&mut cluster.centroid);
        }
        cluster.turn_count = cluster.turn_count.saturating_add(1);

        // Decay existing expert affinities and reinforce active experts for this topic cluster.
        for &mut (_, ref mut score) in &mut cluster.expert_weights {
            *score *= 1.0 - alpha;
        }
        for &eid in active_experts {
            if let Some((_, score)) = cluster.expert_weights.iter_mut().find(|(e, _)| *e == eid) {
                *score += alpha;
            } else {
                cluster.expert_weights.push((eid, alpha));
            }
        }
        cluster
            .expert_weights
            .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cluster.expert_weights.truncate(64);
    }

    /// Recommend up to `max_experts` domain expert IDs to pre-warm for an incoming prompt's
    /// topic features.
    #[must_use]
    pub fn recommend_prewarm_experts(
        &self,
        query_features: &[(usize, f32)],
        max_experts: usize,
    ) -> Vec<u32> {
        if max_experts == 0 || self.clusters.is_empty() {
            return Vec::new();
        }
        let q = self.build_tfidf_unit_vec(query_features);
        if q.iter().all(|&v| v == 0.0) {
            return Vec::new();
        }
        let Some((best_idx, best_sim)) = self
            .clusters
            .iter()
            .enumerate()
            .map(|(i, c)| (i, dot_f32(&c.centroid, &q)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return Vec::new();
        };
        if best_sim < self.similarity_threshold * 0.5 {
            return Vec::new();
        }
        self.clusters[best_idx]
            .expert_weights
            .iter()
            .take(max_experts)
            .map(|&(eid, _)| eid)
            .collect()
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn normalize_l2(v: &mut [f32]) {
    let norm = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt() as f32;
    if norm > 1e-12 && norm.is_finite() {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_identity(sample: &[u8]) -> CheckpointIdentity {
        CheckpointIdentity::from_sample_bytes(2, 4, 2048, 512, 8, sample)
    }

    #[test]
    fn test_usage_heat_half_life_50_tokens_and_place_by_conv() {
        let id = test_identity(b"checkpoint-v40-sample-expert");
        let mut stats = UsageStats::new(id).unwrap();

        // Heat half-life verification: 1.0 decays to 0.5 after exactly 50 token steps.
        stats.record_hit(0, 2, 1);
        for _ in 0..50 {
            stats.decay_token_step();
        }
        let heat_50 = stats.entries()[2].heat;
        assert!(
            (heat_50 - 0.5).abs() < 1e-6,
            "expected heat=0.5 after 50 tokens, got {heat_50}"
        );

        // With < 8 conversations on all experts, place_by_conv returns ascending global IDs.
        assert_eq!(stats.place_by_conv(), vec![0, 1, 2, 3, 4, 5, 6, 7]);

        // Promote expert 5 (`conv_count = 9`, `total_hits = 18`) and expert 3 (`conv_count = 9`, `total_hits = 30`)
        // and expert 7 (`conv_count = 8`, `total_hits = 100`).
        for c in 1..=9u64 {
            stats.record_hit(1, 1, c); // global 5
            stats.record_hit(1, 1, c); // same conv_id deduplicates conv_count!
            for _ in 0..3 {
                stats.record_hit(0, 3, c); // global 3 -> 27 hits, 9 convs
            }
            if c <= 8 {
                for _ in 0..10 {
                    stats.record_hit(1, 3, c); // global 7 -> 80 hits, 8 convs
                }
            }
        }
        assert_eq!(stats.entries()[5].conv_count, 9);
        assert_eq!(stats.entries()[5].total_hits, 18);
        assert_eq!(stats.entries()[3].conv_count, 9);
        assert_eq!(stats.entries()[3].total_hits, 27);
        assert_eq!(stats.entries()[7].conv_count, 8);

        // Expected order: [3 (9c, 27h), 5 (9c, 18h), 7 (8c, 80h), then <8 convs ascending: 0,1,2,4,6].
        assert_eq!(stats.place_by_conv(), vec![3, 5, 7, 0, 1, 2, 4, 6]);
    }

    #[test]
    fn test_dh_usage_binary_roundtrip_and_identity_mismatch_rejection() {
        let id = test_identity(b"sample-weights-alpha");
        let mut stats = UsageStats::new(id).unwrap();
        for c in 1..=10u64 {
            stats.record_hit(0, 1, c);
            stats.decay_token_step();
        }
        stats.record_conversation_end();

        let blob = stats.to_dh_usage_bytes();
        let restored = UsageStats::from_dh_usage_bytes(&blob, &id).expect("valid roundtrip");
        assert_eq!(restored, stats);

        // Different sample-expert SHA-256 -> clean IdentityMismatch rejection.
        let stale_hash_id = test_identity(b"sample-weights-beta");
        assert!(matches!(
            UsageStats::from_dh_usage_bytes(&blob, &stale_hash_id),
            Err(UsageFileError::IdentityMismatch("sample_expert_sha256"))
        ));

        // Different layout tag -> clean IdentityMismatch rejection.
        let mut wrong_layout = id;
        wrong_layout.layout_tag = 9;
        assert!(matches!(
            UsageStats::from_dh_usage_bytes(&blob, &wrong_layout),
            Err(UsageFileError::IdentityMismatch("layout_tag"))
        ));

        // Corrupted payload byte -> CrcMismatch rejection.
        let mut corrupt = blob.clone();
        corrupt[DH_USAGE_HEADER_BYTES + 2] ^= 0x40;
        assert!(matches!(
            UsageStats::from_dh_usage_bytes(&corrupt, &id),
            Err(UsageFileError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn test_topic_prewarmer_clusters_distinct_domains() {
        let mut pw = TopicPrewarmer::new(16, 4, 0.3, 0.5).unwrap();
        // Coding domain turns (features 1, 2, 3) -> experts [10, 11]
        for _ in 0..3 {
            pw.observe_turn_background(&[(1, 3.0), (2, 2.0), (3, 1.0)], &[10, 11]);
        }
        // Math domain turns (features 10, 11, 12) -> experts [42, 43]
        for _ in 0..3 {
            pw.observe_turn_background(&[(10, 4.0), (11, 2.0), (12, 1.0)], &[42, 43]);
        }
        assert_eq!(pw.cluster_count(), 2);

        let coding_rec = pw.recommend_prewarm_experts(&[(1, 2.0), (2, 1.0)], 2);
        assert_eq!(coding_rec, vec![10, 11]);

        let math_rec = pw.recommend_prewarm_experts(&[(10, 3.0), (11, 1.5)], 2);
        assert_eq!(math_rec, vec![42, 43]);
    }
}
