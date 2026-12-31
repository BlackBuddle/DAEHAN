#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 5-Tier Compressed-Edge Hybrid Radix Trie (`M21`), Chained `256-Token` Content-Addressed Block
//! Store, `Pre-Answer / Post-Think` Anchor & Semantic JSON `msg-continue` (`M22`), and Pinned
//! Immutable System-Prompt Root protection (`M24`) (`0` unsafe, `0` OS/FS/net, `0` external crates).

use std::collections::{BTreeMap, HashMap, VecDeque};

use daehan_contract::sha256;

use crate::json_mini::parse_json;

pub const RADIX_BLOCK_TOKENS: usize = 256;
pub const MAX_TURN_ANCHORS: usize = 8;
pub const PROTECTED_FRESH_TURNS: usize = 3;
pub const DEFAULT_MAX_RAM_CHECKPOINTS: usize = 32;

/// 128-bit chained content-addressed block key (`SHA-256(parent_key || tokens[0..N])`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct BlockKey(pub u64, pub u64);
impl BlockKey {
    pub const ROOT: Self = Self(0, 0);
}

#[must_use]
pub fn compute_prefix_hash64(tokens: &[u32]) -> u64 {
    let mut buf = Vec::with_capacity(16 + tokens.len() * 4);
    buf.extend_from_slice(b"DHPRX001");
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    let d = sha256(&buf);
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

#[must_use]
pub fn compute_chained_block_key(parent_key: BlockKey, block_tokens: &[u32]) -> BlockKey {
    let mut buf = Vec::with_capacity(32 + block_tokens.len() * 4);
    buf.extend_from_slice(b"DHBLK256");
    buf.extend_from_slice(&parent_key.0.to_le_bytes());
    buf.extend_from_slice(&parent_key.1.to_le_bytes());
    buf.extend_from_slice(&(block_tokens.len() as u64).to_le_bytes());
    for &t in block_tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    let d = sha256(&buf);
    BlockKey(
        u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]),
        u64::from_le_bytes([d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]]),
    )
}

/// Deterministic key-sorted whitespace-normalized JSON comparison (`"" == "{}"`).
#[must_use]
pub fn canonicalize_tool_args_json(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() { return "{}".to_owned(); }
    if let Ok(parsed) = parse_json(trimmed) { return parsed.to_json_string(); }
    let mut out = String::with_capacity(trimmed.len());
    let (mut in_str, mut esc, mut prev_ws) = (false, false, false);
    for ch in trimmed.chars() {
        if in_str {
            out.push(ch);
            if esc { esc = false; } else if ch == '\\' { esc = true; } else if ch == '"' { in_str = false; }
        } else if ch == '"' {
            in_str = true; prev_ws = false; out.push(ch);
        } else if ch.is_ascii_whitespace() {
            if !prev_ws && !out.is_empty() { out.push(' '); prev_ws = true; }
        } else {
            prev_ws = false; out.push(ch);
        }
    }
    out.trim().to_owned()
}

#[must_use]
pub fn tool_args_semantically_equal(a: &str, b: &str) -> bool {
    canonicalize_tool_args_json(a) == canonicalize_tool_args_json(b)
}

/// Anchor right after `<|im_start|>assistant\n` and strictly BEFORE `<think>` (`M22`).
#[must_use]
pub fn find_pre_answer_anchor(
    tokens: &[u32],
    assistant_open_tokens: &[u32],
    think_open_token: Option<u32>,
) -> Option<usize> {
    let nlen = assistant_open_tokens.len();
    if nlen == 0 || tokens.len() < nlen {
        return None;
    }
    let mut last_anchor = None;
    for start in (0..=(tokens.len() - nlen)).rev() {
        if &tokens[start..start + nlen] == assistant_open_tokens {
            let anchor = start + nlen;
            last_anchor.get_or_insert(anchor);
            match think_open_token {
                Some(tid) if tokens.get(anchor) == Some(&tid) => return Some(anchor),
                Some(_) => {}
                None => return Some(anchor),
            }
        }
    }
    last_anchor
}

#[must_use]
pub const fn should_promote_disk_entry(disk_token_len: usize, live_ram_best_len: usize) -> bool {
    disk_token_len > live_ram_best_len
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockStoreEntry {
    pub key: BlockKey,
    pub parent_key: BlockKey,
    pub tokens: Vec<u32>,
    pub refcount: usize,
    pub pinned_refs: usize,
}

/// Chained `256-Token` Content-Addressed Block Store deduplicating identical prefix blocks.
#[derive(Debug, Clone, Default)]
pub struct ContentAddressedBlockStore {
    blocks: HashMap<BlockKey, BlockStoreEntry>,
}

impl ContentAddressedBlockStore {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    pub fn intern_sequence(&mut self, tokens: &[u32], pinned: bool) -> Vec<BlockKey> {
        let mut keys = Vec::with_capacity(tokens.len().div_ceil(RADIX_BLOCK_TOKENS));
        let mut parent = BlockKey::ROOT;
        for chunk in tokens.chunks(RADIX_BLOCK_TOKENS) {
            let key = compute_chained_block_key(parent, chunk);
            let e = self.blocks.entry(key).or_insert_with(|| BlockStoreEntry {
                key, parent_key: parent, tokens: chunk.to_vec(), refcount: 0, pinned_refs: 0,
            });
            e.refcount = e.refcount.saturating_add(1);
            if pinned { e.pinned_refs = e.pinned_refs.saturating_add(1); }
            keys.push(key);
            parent = key;
        }
        keys
    }

    pub fn release_blocks(&mut self, keys: &[BlockKey], was_pinned: bool) {
        for &key in keys {
            let drop_it = self.blocks.get_mut(&key).is_some_and(|e| {
                e.refcount = e.refcount.saturating_sub(1);
                if was_pinned { e.pinned_refs = e.pinned_refs.saturating_sub(1); }
                e.refcount == 0 && e.pinned_refs == 0
            });
            if drop_it { self.blocks.remove(&key); }
        }
    }

    #[must_use]
    pub fn get(&self, key: BlockKey) -> Option<&BlockStoreEntry> { self.blocks.get(&key) }
    #[must_use]
    pub fn unique_block_count(&self) -> usize { self.blocks.len() }
    #[must_use]
    pub fn shared_block_count(&self) -> usize { self.blocks.values().filter(|b| b.refcount > 1).count() }
    #[must_use]
    pub fn total_block_refs(&self) -> usize { self.blocks.values().map(|b| b.refcount).sum() }
    pub fn clear(&mut self) { self.blocks.clear(); }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadixMatchTier {
    Tier1MsgContinue,
    Tier125TurnRewind,
    Tier2ExactPrefix,
    Tier3CompressedRadix,
    Tier35NvmeSpillover,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnAnchorRecord {
    pub node_id: u64,
    pub turn_seq: u64,
    pub token_len: usize,
    pub prefix_hash: u64,
    pub is_pre_answer: bool,
    pub canonical_tool_sig: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RadixInsertOptions {
    pub model_fingerprint_crc32c: u32,
    pub tainted: bool,
    pub last_batch_len: usize,
    pub pinned_immutable_root: bool,
    pub is_pre_answer: bool,
    pub tool_args_json: Option<String>,
    pub session_id: Option<String>,
    pub state_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct RadixLookupQuery<'a> {
    pub tokens: &'a [u32],
    pub model_fingerprint_crc32c: u32,
    pub tainted: bool,
    pub allow_partial_gqa_truncate: bool,
    pub allow_full_exact: bool,
    pub incoming_tool_args_json: Option<&'a str>,
    pub allow_turn_rewind: bool,
}

#[derive(Debug, Clone)]
pub struct RadixCheckpoint<S> {
    pub state: S,
    pub model_fingerprint_crc32c: u32,
    pub tainted: bool,
    pub last_batch_len: usize,
    pub pinned_immutable_root: bool,
    pub is_pre_answer: bool,
    pub canonical_tool_sig: Option<String>,
    pub session_id: Option<String>,
    pub turn_seq: u64,
    pub access_tick: u64,
    pub state_bytes: usize,
    pub block_keys: Vec<BlockKey>,
}

#[derive(Debug, Clone)]
pub struct RadixMatch<S> {
    pub node_id: u64,
    pub tier: RadixMatchTier,
    pub matched_tokens: usize,
    pub checkpoint_tokens: usize,
    pub needs_truncate: bool,
    pub last_batch_len: usize,
    pub pinned_immutable_root: bool,
    pub is_pre_answer: bool,
    pub state: S,
}

#[derive(Debug, Clone)]
pub struct EvictedRadixEntry<S> {
    pub node_id: u64,
    pub tokens: Vec<u32>,
    pub model_fingerprint_crc32c: u32,
    pub tainted: bool,
    pub last_batch_len: usize,
    pub session_id: Option<String>,
    pub state: S,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskSpillDescriptor {
    pub slot_id: u64,
    pub session_id: String,
    pub model_fingerprint_crc32c: u32,
    pub tainted: bool,
    pub token_len: usize,
    pub prefix_hash: u64,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpilloverPlan {
    SkipShorterAncestor { existing_slot_id: u64 },
    WriteAndSupersede { supersede_slot_ids: Vec<u64> },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadixCacheStats {
    pub node_count: usize,
    pub checkpoint_count: usize,
    pub pinned_root_count: usize,
    pub fork_node_count: usize,
    pub recent_turn_anchor_count: usize,
    pub unique_blocks_256: usize,
    pub shared_blocks_256: usize,
    pub total_block_refs: usize,
    pub disk_index_entries: usize,
}

#[derive(Debug, Clone)]
struct RadixNode<S> {
    id: u64,
    parent: Option<u64>,
    edge_tokens: Vec<u32>,
    children: Vec<u64>,
    depth_tokens: usize,
    checkpoint: Option<RadixCheckpoint<S>>,
}

/// 5-Tier Compressed-Edge Hybrid Radix Trie (`M21`/`M22`/`M24`).
#[derive(Debug, Clone)]
pub struct HybridRadixManager<S> {
    nodes: BTreeMap<u64, RadixNode<S>>,
    next_node_id: u64,
    max_ram_checkpoints: usize,
    turn_clock: u64,
    access_clock: u64,
    recent_turn_anchors: VecDeque<TurnAnchorRecord>,
    block_store: ContentAddressedBlockStore,
    disk_index: BTreeMap<u64, DiskSpillDescriptor>,
}

impl<S: Clone> Default for HybridRadixManager<S> {
    fn default() -> Self { Self::new(DEFAULT_MAX_RAM_CHECKPOINTS) }
}

impl<S: Clone> HybridRadixManager<S> {
    #[must_use]
    pub fn new(max_ram_checkpoints: usize) -> Self {
        let mut mgr = Self {
            nodes: BTreeMap::new(),
            next_node_id: 1,
            max_ram_checkpoints: max_ram_checkpoints.max(1),
            turn_clock: 0,
            access_clock: 0,
            recent_turn_anchors: VecDeque::with_capacity(MAX_TURN_ANCHORS),
            block_store: ContentAddressedBlockStore::new(),
            disk_index: BTreeMap::new(),
        };
        mgr.insert_root_node();
        mgr
    }

    fn insert_root_node(&mut self) {
        self.nodes.insert(0, RadixNode {
            id: 0, parent: None, edge_tokens: Vec::new(), children: Vec::new(),
            depth_tokens: 0, checkpoint: None,
        });
    }

    #[must_use]
    pub const fn max_ram_checkpoints(&self) -> usize { self.max_ram_checkpoints }
    #[must_use]
    pub fn checkpoint_count(&self) -> usize { self.nodes.values().filter(|n| n.checkpoint.is_some()).count() }
    #[must_use]
    pub fn pinned_root_count(&self) -> usize {
        self.nodes.values().filter(|n| n.checkpoint.as_ref().is_some_and(|c| c.pinned_immutable_root)).count()
    }
    #[must_use]
    pub const fn block_store(&self) -> &ContentAddressedBlockStore { &self.block_store }
    #[must_use]
    pub const fn recent_turn_anchors(&self) -> &VecDeque<TurnAnchorRecord> { &self.recent_turn_anchors }

    #[must_use]
    pub fn stats(&self) -> RadixCacheStats {
        RadixCacheStats {
            node_count: self.nodes.len(),
            checkpoint_count: self.checkpoint_count(),
            pinned_root_count: self.pinned_root_count(),
            fork_node_count: self.nodes.values().filter(|n| n.id != 0 && n.children.len() > 1).count(),
            recent_turn_anchor_count: self.recent_turn_anchors.len(),
            unique_blocks_256: self.block_store.unique_block_count(),
            shared_blocks_256: self.block_store.shared_block_count(),
            total_block_refs: self.block_store.total_block_refs(),
            disk_index_entries: self.disk_index.len(),
        }
    }

    #[must_use]
    pub fn reconstruct_tokens(&self, node_id: u64) -> Vec<u32> {
        let mut segs: Vec<&[u32]> = Vec::new();
        let (mut cur, mut total) = (node_id, 0usize);
        while let Some(node) = self.nodes.get(&cur) {
            if !node.edge_tokens.is_empty() {
                total += node.edge_tokens.len();
                segs.push(&node.edge_tokens);
            }
            match node.parent { Some(p) => cur = p, None => break }
        }
        let mut out = Vec::with_capacity(total);
        for seg in segs.into_iter().rev() {
            out.extend_from_slice(seg);
        }
        out
    }

    pub fn insert(&mut self, tokens: &[u32], state: S, opts: RadixInsertOptions) -> (u64, Vec<EvictedRadixEntry<S>>) {
        if tokens.is_empty() { return (0, Vec::new()); }
        let node_id = self.ensure_node_for_tokens(tokens);
        self.turn_clock = self.turn_clock.saturating_add(1);
        self.access_clock = self.access_clock.saturating_add(1);
        let (turn_seq, access_tick) = (self.turn_clock, self.access_clock);
        if let Some(old) = self.nodes.get_mut(&node_id).and_then(|n| n.checkpoint.take()) {
            self.block_store.release_blocks(&old.block_keys, old.pinned_immutable_root);
        }
        let block_keys = self.block_store.intern_sequence(tokens, opts.pinned_immutable_root);
        let canonical_tool_sig = opts.tool_args_json.as_deref().map(canonicalize_tool_args_json);
        if let Some(node) = self.nodes.get_mut(&node_id) {
            node.checkpoint = Some(RadixCheckpoint {
                state, model_fingerprint_crc32c: opts.model_fingerprint_crc32c, tainted: opts.tainted,
                last_batch_len: opts.last_batch_len.max(1), pinned_immutable_root: opts.pinned_immutable_root,
                is_pre_answer: opts.is_pre_answer, canonical_tool_sig: canonical_tool_sig.clone(),
                session_id: opts.session_id, turn_seq, access_tick, state_bytes: opts.state_bytes, block_keys,
            });
        }
        self.recent_turn_anchors.retain(|a| a.node_id != node_id);
        if self.recent_turn_anchors.len() >= MAX_TURN_ANCHORS { self.recent_turn_anchors.pop_front(); }
        self.recent_turn_anchors.push_back(TurnAnchorRecord {
            node_id, turn_seq, token_len: tokens.len(), prefix_hash: compute_prefix_hash64(tokens),
            is_pre_answer: opts.is_pre_answer, canonical_tool_sig,
        });
        let evicted = self.enforce_ram_cap(Some(node_id));
        (node_id, evicted)
    }

    pub fn lookup(&mut self, q: &RadixLookupQuery<'_>) -> Option<RadixMatch<S>> {
        let min_len = if q.allow_full_exact { 1 } else { 2 };
        if q.tokens.len() < min_len { return None; }
        let cmp_cap = if q.allow_full_exact { q.tokens.len() } else { q.tokens.len().saturating_sub(1) };
        if cmp_cap == 0 { return None; }
        let best_t1 = self.match_tier1_msg_continue(q, cmp_cap);
        let (best_exact, best_trunc) = self.walk_compressed_trie(q, cmp_cap);
        let best_rewind = if q.allow_turn_rewind { self.match_tier125_rewind(q, cmp_cap) } else { None };
        let mut chosen: Option<(u64, usize, bool, RadixMatchTier)> =
            best_t1.map(|(nid, len)| (nid, len, false, RadixMatchTier::Tier1MsgContinue));
        if let Some((nid, len)) = best_exact {
            let tier = if len == cmp_cap { RadixMatchTier::Tier2ExactPrefix } else { RadixMatchTier::Tier3CompressedRadix };
            if chosen.is_none_or(|(_, cl, _, _)| len > cl) { chosen = Some((nid, len, false, tier)); }
        }
        if let Some((nid, len)) = best_rewind {
            if chosen.is_none_or(|(_, cl, _, ct)| len > cl || (len == cl && ct == RadixMatchTier::Tier3CompressedRadix && len < cmp_cap)) {
                chosen = Some((nid, len, false, RadixMatchTier::Tier125TurnRewind));
            }
        }
        if let Some((nid, len)) = best_trunc {
            if chosen.is_none_or(|(_, cl, _, _)| len > cl) { chosen = Some((nid, len, true, RadixMatchTier::Tier3CompressedRadix)); }
        }
        let (nid, matched_tokens, needs_truncate, tier) = chosen?;
        self.access_clock = self.access_clock.saturating_add(1);
        let tick = self.access_clock;
        let node = self.nodes.get_mut(&nid)?;
        let depth = node.depth_tokens;
        let cp = node.checkpoint.as_mut()?;
        cp.access_tick = tick;
        Some(RadixMatch {
            node_id: nid, tier, matched_tokens, checkpoint_tokens: depth, needs_truncate,
            last_batch_len: cp.last_batch_len, pinned_immutable_root: cp.pinned_immutable_root,
            is_pre_answer: cp.is_pre_answer, state: cp.state.clone(),
        })
    }

    fn match_tier1_msg_continue(&self, q: &RadixLookupQuery<'_>, cmp_cap: usize) -> Option<(u64, usize)> {
        let canon = canonicalize_tool_args_json(q.incoming_tool_args_json?);
        let mut best: Option<(u64, usize)> = None;
        for node in self.nodes.values() {
            let Some(ref cp) = node.checkpoint else { continue };
            if cp.model_fingerprint_crc32c == q.model_fingerprint_crc32c
                && cp.tainted == q.tainted
                && node.depth_tokens <= cmp_cap
                && cp.canonical_tool_sig.as_deref() == Some(canon.as_str())
            {
                let toks = self.reconstruct_tokens(node.id);
                if q.tokens[..cmp_cap].starts_with(&toks) && best.is_none_or(|(_, l)| toks.len() > l) {
                    best = Some((node.id, toks.len()));
                }
            }
        }
        best
    }

    fn walk_compressed_trie(&self, q: &RadixLookupQuery<'_>, cmp_cap: usize) -> (Option<(u64, usize)>, Option<(u64, usize)>) {
        let (mut cur, mut matched) = (0u64, 0usize);
        let (mut best_exact, mut best_trunc) = (None, None);
        while matched < cmp_cap {
            let Some(cid) = self.find_child_starting_with(cur, q.tokens[matched]) else { break };
            let edge = &self.nodes[&cid].edge_tokens;
            let cmp_len = edge.len().min(cmp_cap - matched);
            let mut k = 0usize;
            while k < cmp_len && edge[k] == q.tokens[matched + k] { k += 1; }
            if k == edge.len() {
                matched += edge.len();
                cur = cid;
                if self.nodes[&cid].checkpoint.as_ref().is_some_and(|cp| cp.model_fingerprint_crc32c == q.model_fingerprint_crc32c && cp.tainted == q.tainted) {
                    best_exact = Some((cid, matched));
                }
            } else {
                if q.allow_partial_gqa_truncate && matched + k > 0 {
                    if let Some(did) = self.find_compatible_descendant(cid, q.model_fingerprint_crc32c, q.tainted) {
                        best_trunc = Some((did, matched + k));
                    }
                }
                break;
            }
        }
        if q.allow_partial_gqa_truncate && matched > 0 && best_exact.is_none_or(|(_, l)| l < matched) {
            if let Some(did) = self.find_compatible_descendant(cur, q.model_fingerprint_crc32c, q.tainted) {
                if best_trunc.is_none_or(|(_, l)| matched > l) { best_trunc = Some((did, matched)); }
            }
        }
        (best_exact, best_trunc)
    }

    fn match_tier125_rewind(&self, q: &RadixLookupQuery<'_>, cmp_cap: usize) -> Option<(u64, usize)> {
        let mut best: Option<(u64, usize)> = None;
        for a in self.recent_turn_anchors.iter().rev() {
            if a.token_len == 0 || a.token_len > cmp_cap { continue; }
            let ok = self.nodes.get(&a.node_id).and_then(|n| n.checkpoint.as_ref())
                .is_some_and(|cp| cp.model_fingerprint_crc32c == q.model_fingerprint_crc32c && cp.tainted == q.tainted);
            if ok {
                let toks = self.reconstruct_tokens(a.node_id);
                if q.tokens[..cmp_cap].starts_with(&toks) && best.is_none_or(|(_, l)| toks.len() > l) {
                    best = Some((a.node_id, toks.len()));
                }
            }
        }
        best
    }

    /// Background soft reclaim preserving `100%` of `pinned_immutable_root` checkpoints (`M24`).
    pub fn soft_reclaim(&mut self) -> Vec<EvictedRadixEntry<S>> {
        let victims: Vec<u64> = self.nodes.values()
            .filter_map(|n| n.checkpoint.as_ref().filter(|c| !c.pinned_immutable_root).map(|_| n.id))
            .collect();
        victims.into_iter().filter_map(|nid| self.evict_node_checkpoint(nid)).collect()
    }

    pub fn clear_all(&mut self) {
        self.nodes.clear();
        self.insert_root_node();
        self.next_node_id = 1;
        self.recent_turn_anchors.clear();
        self.block_store.clear();
        self.disk_index.clear();
    }

    #[must_use]
    pub fn find_pinned_root(&self, fp: u32, tainted: bool) -> Option<(Vec<u32>, &RadixCheckpoint<S>)> {
        let best = self.nodes.values().filter_map(|n| {
            let cp = n.checkpoint.as_ref()?;
            (cp.pinned_immutable_root && cp.model_fingerprint_crc32c == fp && cp.tainted == tainted)
                .then_some((n.id, n.depth_tokens, cp))
        }).max_by_key(|&(_, d, _)| d)?;
        Some((self.reconstruct_tokens(best.0), best.2))
    }

    pub fn plan_disk_spillover_supersede(
        &mut self, new_slot_id: u64, session_id: &str, tokens: &[u32], fp: u32, tainted: bool,
    ) -> SpilloverPlan {
        let mut supersede_slot_ids = Vec::new();
        for (&sid, d) in &self.disk_index {
            if d.session_id != session_id || d.model_fingerprint_crc32c != fp || d.tainted != tainted { continue; }
            if d.token_len >= tokens.len() && d.tokens.starts_with(tokens) {
                return SpilloverPlan::SkipShorterAncestor { existing_slot_id: sid };
            }
            if d.token_len < tokens.len() && tokens.starts_with(&d.tokens) { supersede_slot_ids.push(sid); }
        }
        for &old_id in &supersede_slot_ids { self.disk_index.remove(&old_id); }
        self.disk_index.insert(new_slot_id, DiskSpillDescriptor {
            slot_id: new_slot_id, session_id: session_id.to_owned(), model_fingerprint_crc32c: fp,
            tainted, token_len: tokens.len(), prefix_hash: compute_prefix_hash64(tokens), tokens: tokens.to_vec(),
        });
        SpilloverPlan::WriteAndSupersede { supersede_slot_ids }
    }

    #[must_use]
    pub fn lookup_disk_index(
        &self, incoming_tokens: &[u32], live_ram_best_len: usize, fp: u32, tainted: bool,
    ) -> Option<&DiskSpillDescriptor> {
        self.disk_index.values().filter(|d| {
            d.model_fingerprint_crc32c == fp && d.tainted == tainted
                && should_promote_disk_entry(d.token_len, live_ram_best_len)
                && d.token_len < incoming_tokens.len() && incoming_tokens.starts_with(&d.tokens)
        }).max_by_key(|d| d.token_len)
    }

    fn find_child_starting_with(&self, parent_id: u64, first_tok: u32) -> Option<u64> {
        self.nodes.get(&parent_id)?.children.iter().copied()
            .find(|&cid| self.nodes.get(&cid).and_then(|c| c.edge_tokens.first()).copied() == Some(first_tok))
    }

    fn ensure_node_for_tokens(&mut self, tokens: &[u32]) -> u64 {
        let (mut cur, mut pos) = (0u64, 0usize);
        while pos < tokens.len() {
            let Some(cid) = self.find_child_starting_with(cur, tokens[pos]) else {
                let nid = self.alloc_node(Some(cur), tokens[pos..].to_vec(), tokens.len());
                self.nodes.get_mut(&cur).expect("cur").children.push(nid);
                return nid;
            };
            let edge = self.nodes[&cid].edge_tokens.clone();
            let rem = &tokens[pos..];
            let mut k = 0usize;
            while k < edge.len().min(rem.len()) && edge[k] == rem[k] { k += 1; }
            if k == edge.len() { pos += k; cur = cid; continue; }
            let split_depth = pos + k;
            let fork_id = self.alloc_node(Some(cur), edge[..k].to_vec(), split_depth);
            if let Some(s) = self.nodes.get_mut(&cur).and_then(|p| p.children.iter_mut().find(|c| **c == cid)) { *s = fork_id; }
            if let Some(child) = self.nodes.get_mut(&cid) { child.parent = Some(fork_id); child.edge_tokens = edge[k..].to_vec(); }
            self.nodes.get_mut(&fork_id).expect("fork").children.push(cid);
            if split_depth == tokens.len() { return fork_id; }
            let leaf_id = self.alloc_node(Some(fork_id), tokens[split_depth..].to_vec(), tokens.len());
            self.nodes.get_mut(&fork_id).expect("fork").children.push(leaf_id);
            return leaf_id;
        }
        cur
    }

    fn alloc_node(&mut self, parent: Option<u64>, edge_tokens: Vec<u32>, depth_tokens: usize) -> u64 {
        let id = self.next_node_id;
        self.next_node_id = self.next_node_id.saturating_add(1);
        self.nodes.insert(id, RadixNode {
            id, parent, edge_tokens, children: Vec::new(), depth_tokens, checkpoint: None,
        });
        id
    }

    fn find_compatible_descendant(&self, start_id: u64, fp: u32, tainted: bool) -> Option<u64> {
        let mut stack = vec![start_id];
        while let Some(nid) = stack.pop() {
            let Some(node) = self.nodes.get(&nid) else { continue };
            if node.checkpoint.as_ref().is_some_and(|cp| cp.model_fingerprint_crc32c == fp && cp.tainted == tainted) {
                return Some(nid);
            }
            stack.extend_from_slice(&node.children);
        }
        None
    }

    fn enforce_ram_cap(&mut self, protect_new_id: Option<u64>) -> Vec<EvictedRadixEntry<S>> {
        let mut evicted = Vec::new();
        while self.checkpoint_count() > self.max_ram_checkpoints {
            let Some(vid) = self.select_eviction_victim(protect_new_id) else { break };
            match self.evict_node_checkpoint(vid) { Some(e) => evicted.push(e), None => break }
        }
        evicted
    }

    fn select_eviction_victim(&self, protect_new_id: Option<u64>) -> Option<u64> {
        let mut turns: Vec<(u64, u64)> = self.nodes.values()
            .filter_map(|n| n.checkpoint.as_ref().map(|c| (c.turn_seq, n.id))).collect();
        turns.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let fresh: Vec<u64> = turns.into_iter().take(PROTECTED_FRESH_TURNS).map(|(_, id)| id).collect();
        self.nodes.values().filter_map(|n| {
            let cp = n.checkpoint.as_ref()?;
            let protected = n.id == 0 || cp.pinned_immutable_root || n.children.len() > 1
                || fresh.contains(&n.id) || protect_new_id == Some(n.id);
            (!protected).then_some((cp.access_tick, n.id))
        }).min_by_key(|&(t, _)| t).map(|(_, nid)| nid)
    }

    fn evict_node_checkpoint(&mut self, nid: u64) -> Option<EvictedRadixEntry<S>> {
        if nid == 0 { return None; }
        let tokens = self.reconstruct_tokens(nid);
        let cp = self.nodes.get_mut(&nid)?.checkpoint.take()?;
        self.block_store.release_blocks(&cp.block_keys, cp.pinned_immutable_root);
        self.recent_turn_anchors.retain(|a| a.node_id != nid);
        self.prune_empty_leaves(nid);
        Some(EvictedRadixEntry {
            node_id: nid, tokens, model_fingerprint_crc32c: cp.model_fingerprint_crc32c,
            tainted: cp.tainted, last_batch_len: cp.last_batch_len, session_id: cp.session_id,
            state: cp.state,
        })
    }

    fn prune_empty_leaves(&mut self, start_id: u64) {
        let mut cur = start_id;
        while cur != 0 {
            if !self.nodes.get(&cur).is_some_and(|n| n.checkpoint.is_none() && n.children.is_empty()) {
                break;
            }
            let Some(pid) = self.nodes.remove(&cur).and_then(|n| n.parent) else { break };
            if let Some(pnode) = self.nodes.get_mut(&pid) { pnode.children.retain(|&c| c != cur); }
            cur = pid;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(pinned: bool) -> RadixInsertOptions {
        RadixInsertOptions {
            model_fingerprint_crc32c: 0xAA55_1234, tainted: false, last_batch_len: 1,
            pinned_immutable_root: pinned, is_pre_answer: false, tool_args_json: None,
            session_id: Some("chat-1".to_owned()), state_bytes: 1024,
        }
    }

    #[test]
    fn canonicalize_json_and_pre_answer_anchor() {
        assert_eq!(canonicalize_tool_args_json(""), "{}");
        assert!(tool_args_semantically_equal("", "{ }"));
        assert!(tool_args_semantically_equal(
            r#"{ "b": 2, "a": { "y": true, "x": 1 } }"#, r#"{"a":{"x":1,"y":true},"b":2}"#
        ));
        assert_eq!(find_pre_answer_anchor(&[1, 2, 3, 100, 101, 102, 103, 7], &[100, 101, 102], Some(103)), Some(6));
    }

    #[test]
    fn shared_256_token_blocks_and_pinned_root_protection() {
        let mut mgr: HybridRadixManager<u32> = HybridRadixManager::new(4);
        let sys_300: Vec<u32> = (1000..1300).collect();
        mgr.insert(&sys_300, 1, opts(true));
        let (mut ra, mut rb) = (sys_300.clone(), sys_300.clone());
        ra.extend(2000..2064);
        rb.extend(3000..3064);
        mgr.insert(&ra, 2, opts(false));
        mgr.insert(&rb, 3, opts(false));
        assert!(mgr.block_store().shared_block_count() >= 1);
        for i in 0..10u32 {
            let mut t = sys_300.clone();
            t.extend_from_slice(&[5000 + i, 6000 + i]);
            mgr.insert(&t, 10 + i, opts(false));
        }
        assert_eq!(mgr.pinned_root_count(), 1);
        let _ = mgr.soft_reclaim();
        assert_eq!((mgr.pinned_root_count(), mgr.checkpoint_count()), (1, 1));
    }

    #[test]
    fn five_tier_lookup_and_ancestor_supersede() {
        let mut mgr: HybridRadixManager<u32> = HybridRadixManager::new(16);
        let mut o = opts(false);
        o.is_pre_answer = true;
        o.tool_args_json = Some(r#"{"z": 1, "a": 2}"#.to_owned());
        mgr.insert(&[1, 2, 3, 4, 5, 6], 42, o);
        let m1 = mgr.lookup(&RadixLookupQuery {
            tokens: &[1, 2, 3, 4, 5, 6, 99, 100], model_fingerprint_crc32c: 0xAA55_1234, tainted: false,
            allow_partial_gqa_truncate: false, allow_full_exact: false,
            incoming_tool_args_json: Some(r#"{ "a": 2, "z": 1 }"#), allow_turn_rewind: true,
        }).expect("tier 1");
        assert_eq!((m1.tier, m1.state), (RadixMatchTier::Tier1MsgContinue, 42));
        let m2 = mgr.lookup(&RadixLookupQuery {
            tokens: &[1, 2, 3, 4, 5, 6, 777, 888], model_fingerprint_crc32c: 0xAA55_1234, tainted: false,
            allow_partial_gqa_truncate: false, allow_full_exact: false,
            incoming_tool_args_json: None, allow_turn_rewind: true,
        }).expect("tier 1.25");
        assert_eq!(m2.tier, RadixMatchTier::Tier125TurnRewind);
        assert_eq!(mgr.plan_disk_spillover_supersede(1, "c1", &[1, 2, 3], 0xAA55_1234, false),
            SpilloverPlan::WriteAndSupersede { supersede_slot_ids: vec![] });
        assert_eq!(mgr.plan_disk_spillover_supersede(2, "c1", &[1, 2, 3, 4, 5], 0xAA55_1234, false),
            SpilloverPlan::WriteAndSupersede { supersede_slot_ids: vec![1] });
        assert!(!should_promote_disk_entry(5, 6) && should_promote_disk_entry(7, 6));
    }
}
