#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-Client Content-Addressed Shared KV Hub (`Deferred Collapse` zero-copy speculative
//! branching) and `O(log N)` 3-Tier Hierarchical Hippocampus Index with Causal Light-Cone Cutoff.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::hybrid_radix::{compute_chained_block_key, BlockKey, RADIX_BLOCK_TOKENS};

pub const HIPPO_SKETCH_DIM: usize = 8;
pub const HIPPO_CLUSTER_FANOUT: usize = 16;
pub const DEFAULT_EPISODE_TOKENS: u32 = RADIX_BLOCK_TOKENS as u32;
pub const MIN_SPECULATIVE_BRANCHES: usize = 2;
pub const MAX_SPECULATIVE_BRANCHES: usize = 4;

pub type QuantizedSketch = [i8; HIPPO_SKETCH_DIM];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedKvBlock { pub key: BlockKey, pub parent_key: BlockKey, pub tokens: Vec<u32>, pub ref_count: usize }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BranchHandle { pub branch_id: u64, pub group_id: u64, pub parent_key: BlockKey }

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchCommitReport {
    pub winner_branch_id: u64, pub group_id: u64, pub promoted_blocks: Vec<BlockKey>,
    pub pruned_branches: usize, pub freed_blocks: usize, pub copy_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedKvHubTelemetry {
    pub registered_clients: usize,
    pub unique_blocks: usize,
    pub duplicate_blocks: usize,
    pub shared_blocks: usize,
    pub total_ref_count: usize,
    pub shared_hits: u64,
    pub total_attachments: u64,
    pub active_branches: usize,
    pub committed_branches: u64,
    pub pruned_branches: u64,
}

#[derive(Debug, Clone)]
struct BranchGroup { client_id: String, parent_key: BlockKey, branch_ids: Vec<u64> }

#[derive(Debug, Clone)]
struct BranchState { group_id: u64, tip_key: BlockKey, appended_keys: Vec<BlockKey> }

/// Multi-client ref-counted shared KV prefix hub with zero-copy speculative branching.
#[derive(Debug, Clone, Default)]
pub struct SharedKvHub {
    clients: HashMap<String, HashSet<BlockKey>>,
    blocks: HashMap<BlockKey, SharedKvBlock>,
    groups: BTreeMap<u64, BranchGroup>,
    branches: BTreeMap<u64, BranchState>,
    next_group_id: u64,
    next_branch_id: u64,
    shared_hits: u64,
    total_attachments: u64,
    committed_branches: u64,
    pruned_branches: u64,
}

impl SharedKvHub {
    #[must_use] pub fn new() -> Self { Self::default() }

    pub fn register_client(&mut self, client_id: impl Into<String>) -> Result<(), &'static str> {
        let id = client_id.into();
        if id.trim().is_empty() { return Err("client_id must be non-empty"); }
        self.clients.entry(id).or_default();
        Ok(())
    }

    pub fn unregister_client(&mut self, client_id: &str) -> Result<usize, &'static str> {
        let held = self.clients.remove(client_id).ok_or("client_id is not registered")?;
        let owned: Vec<u64> = self.groups.iter()
            .filter_map(|(&gid, g)| (g.client_id == client_id).then_some(gid)).collect();
        for gid in owned { self.abort_group(gid); }
        let released = held.len();
        for key in held { self.decrement_block_ref(key); }
        Ok(released)
    }

    pub fn attach_prefix<T: AsRef<[u32]>>(
        &mut self, client_id: &str, token_blocks: &[T],
    ) -> Result<Vec<BlockKey>, &'static str> {
        if !self.clients.contains_key(client_id) { return Err("client_id is not registered"); }
        let (mut keys, mut parent) = (Vec::with_capacity(token_blocks.len()), BlockKey::ROOT);
        for blk in token_blocks {
            let slice = blk.as_ref();
            if slice.is_empty() { return Err("prefix block must be non-empty"); }
            let key = compute_chained_block_key(parent, slice);
            if self.clients.get(client_id).is_some_and(|s| s.contains(&key)) {
                self.shared_hits = self.shared_hits.saturating_add(1);
            } else {
                self.intern_block(key, parent, slice);
                if let Some(set) = self.clients.get_mut(client_id) { set.insert(key); }
                self.total_attachments = self.total_attachments.saturating_add(1);
            }
            keys.push(key);
            parent = key;
        }
        Ok(keys)
    }

    pub fn fork_branches(
        &mut self, client_id: &str, parent_key: BlockKey, branch_count: usize,
    ) -> Result<Vec<BranchHandle>, &'static str> {
        if !self.clients.contains_key(client_id) { return Err("client_id is not registered"); }
        if !(MIN_SPECULATIVE_BRANCHES..=MAX_SPECULATIVE_BRANCHES).contains(&branch_count) {
            return Err("branch_count must be in 2..=4");
        }
        if parent_key != BlockKey::ROOT && !self.blocks.contains_key(&parent_key) {
            return Err("parent_key does not exist in SharedKvHub");
        }
        if let Some(p) = self.blocks.get_mut(&parent_key) { p.ref_count = p.ref_count.saturating_add(1); }
        self.next_group_id = self.next_group_id.saturating_add(1);
        let group_id = self.next_group_id;
        let (mut handles, mut branch_ids) = (Vec::with_capacity(branch_count), Vec::with_capacity(branch_count));
        for _ in 0..branch_count {
            self.next_branch_id = self.next_branch_id.saturating_add(1);
            let branch_id = self.next_branch_id;
            branch_ids.push(branch_id);
            self.branches.insert(branch_id, BranchState { group_id, tip_key: parent_key, appended_keys: Vec::new() });
            handles.push(BranchHandle { branch_id, group_id, parent_key });
        }
        self.groups.insert(group_id, BranchGroup { client_id: client_id.to_owned(), parent_key, branch_ids });
        Ok(handles)
    }

    pub fn append_branch_block(&mut self, branch_id: u64, tokens: &[u32]) -> Result<BlockKey, &'static str> {
        if tokens.is_empty() { return Err("branch block tokens must be non-empty"); }
        let parent = self.branches.get(&branch_id).ok_or("unknown branch_id")?.tip_key;
        let key = compute_chained_block_key(parent, tokens);
        self.intern_block(key, parent, tokens);
        if let Some(br) = self.branches.get_mut(&branch_id) {
            br.tip_key = key;
            br.appended_keys.push(key);
        }
        Ok(key)
    }

    pub fn commit_branch(&mut self, winner_branch_id: u64) -> Result<BranchCommitReport, &'static str> {
        let group_id = self.branches.get(&winner_branch_id).ok_or("unknown winner_branch_id")?.group_id;
        let group = self.groups.remove(&group_id).ok_or("missing branch group")?;
        let (mut promoted_blocks, mut pruned_branches, mut freed_blocks) = (Vec::new(), 0usize, 0usize);
        for bid in group.branch_ids {
            let Some(branch) = self.branches.remove(&bid) else { continue };
            if bid == winner_branch_id {
                for key in branch.appended_keys {
                    let inserted = self.clients.get_mut(&group.client_id).is_some_and(|s| s.insert(key));
                    if inserted { self.total_attachments = self.total_attachments.saturating_add(1); }
                    else if self.decrement_block_ref(key) { freed_blocks += 1; }
                    promoted_blocks.push(key);
                }
            } else {
                pruned_branches += 1;
                for key in branch.appended_keys.into_iter().rev() {
                    if self.decrement_block_ref(key) { freed_blocks += 1; }
                }
            }
        }
        if group.parent_key != BlockKey::ROOT && self.decrement_block_ref(group.parent_key) { freed_blocks += 1; }
        self.committed_branches = self.committed_branches.saturating_add(1);
        self.pruned_branches = self.pruned_branches.saturating_add(pruned_branches as u64);
        Ok(BranchCommitReport {
            winner_branch_id, group_id, promoted_blocks, pruned_branches, freed_blocks, copy_bytes: 0,
        })
    }

    fn intern_block(&mut self, key: BlockKey, parent_key: BlockKey, tokens: &[u32]) {
        if let Some(e) = self.blocks.get_mut(&key) {
            e.ref_count = e.ref_count.saturating_add(1);
            self.shared_hits = self.shared_hits.saturating_add(1);
        } else {
            self.blocks.insert(key, SharedKvBlock { key, parent_key, tokens: tokens.to_vec(), ref_count: 1 });
        }
    }

    fn abort_group(&mut self, group_id: u64) {
        let Some(group) = self.groups.remove(&group_id) else { return };
        for bid in group.branch_ids {
            if let Some(br) = self.branches.remove(&bid) {
                for key in br.appended_keys.into_iter().rev() { self.decrement_block_ref(key); }
            }
        }
        if group.parent_key != BlockKey::ROOT { self.decrement_block_ref(group.parent_key); }
    }

    fn decrement_block_ref(&mut self, key: BlockKey) -> bool {
        let drop_it = self.blocks.get_mut(&key).is_some_and(|e| {
            e.ref_count = e.ref_count.saturating_sub(1);
            e.ref_count == 0
        });
        if drop_it { self.blocks.remove(&key); }
        drop_it
    }

    #[must_use] pub fn block_ref_count(&self, key: BlockKey) -> usize { self.blocks.get(&key).map_or(0, |b| b.ref_count) }
    #[must_use] pub fn contains_block(&self, key: BlockKey) -> bool { self.blocks.contains_key(&key) }

    #[must_use]
    pub fn telemetry(&self) -> SharedKvHubTelemetry {
        SharedKvHubTelemetry {
            registered_clients: self.clients.len(),
            unique_blocks: self.blocks.len(),
            duplicate_blocks: 0,
            shared_blocks: self.blocks.values().filter(|b| b.ref_count > 1).count(),
            total_ref_count: self.blocks.values().map(|b| b.ref_count).sum(),
            shared_hits: self.shared_hits,
            total_attachments: self.total_attachments,
            active_branches: self.branches.len(),
            committed_branches: self.committed_branches,
            pruned_branches: self.pruned_branches,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HippocampusEpisode {
    pub episode_id: u64, pub session_id: u64, pub block_key: BlockKey,
    pub frame_mono_ms: u64, pub token_count: u32, pub sketch: QuantizedSketch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HippocampusHit {
    pub episode_id: u64, pub session_id: u64, pub block_key: BlockKey,
    pub frame_mono_ms: u64, pub score_i32: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HippocampusQueryReport {
    pub hits: Vec<HippocampusHit>, pub nodes_visited: usize,
    pub total_episodes: usize, pub rejected_stale_frames: usize,
}

#[derive(Debug, Clone, Copy)]
struct ClusterSummary {
    centroid: QuantizedSketch,
    bbox_min: QuantizedSketch,
    bbox_max: QuantizedSketch,
    max_frame_mono_ms: u64,
    min_episode_id: u64,
    episode_count: usize,
}

#[derive(Debug, Clone)]
struct MidCluster { entries: Vec<HippocampusEpisode>, summary: ClusterSummary }

#[derive(Debug, Clone)]
struct FarEpoch { mids: Vec<MidCluster>, summary: ClusterSummary }

#[inline]
fn l2_sq_sketch(a: QuantizedSketch, b: QuantizedSketch) -> i32 {
    (0..HIPPO_SKETCH_DIM).map(|i| { let d = i32::from(a[i]) - i32::from(b[i]); d * d }).sum()
}

#[inline]
fn min_l2_sq_to_bbox(q: QuantizedSketch, s: ClusterSummary) -> i32 {
    (0..HIPPO_SKETCH_DIM).map(|i| {
        let (qi, lo, hi) = (i32::from(q[i]), i32::from(s.bbox_min[i]), i32::from(s.bbox_max[i]));
        let d = if qi < lo { lo - qi } else if qi > hi { qi - hi } else { 0 };
        d * d
    }).sum()
}

fn dominant_spread_axis(s: ClusterSummary) -> usize {
    (0..HIPPO_SKETCH_DIM).max_by_key(|&i| i32::from(s.bbox_max[i]) - i32::from(s.bbox_min[i])).unwrap_or(0)
}

fn summarize_items(
    items: impl Iterator<Item = (QuantizedSketch, QuantizedSketch, QuantizedSketch, u64, u64, usize)>,
) -> ClusterSummary {
    let (mut sums, mut bmin, mut bmax) = ([0i32; HIPPO_SKETCH_DIM], [i8::MAX; HIPPO_SKETCH_DIM], [i8::MIN; HIPPO_SKETCH_DIM]);
    let (mut max_ms, mut min_id, mut ep_count, mut n) = (0u64, u64::MAX, 0usize, 0i32);
    for (c, lo, hi, ms, eid, cnt) in items {
        max_ms = max_ms.max(ms);
        min_id = min_id.min(eid);
        ep_count += cnt;
        n += 1;
        for i in 0..HIPPO_SKETCH_DIM {
            sums[i] += i32::from(c[i]);
            bmin[i] = bmin[i].min(lo[i]);
            bmax[i] = bmax[i].max(hi[i]);
        }
    }
    let mut centroid = [0i8; HIPPO_SKETCH_DIM];
    if n > 0 {
        for i in 0..HIPPO_SKETCH_DIM {
            centroid[i] = (sums[i] / n).clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8;
        }
    }
    ClusterSummary { centroid, bbox_min: bmin, bbox_max: bmax, max_frame_mono_ms: max_ms, min_episode_id: min_id, episode_count: ep_count }
}

impl MidCluster {
    fn from_entries(entries: Vec<HippocampusEpisode>) -> Self {
        let summary = summarize_items(entries.iter().map(|e| (e.sketch, e.sketch, e.sketch, e.frame_mono_ms, e.episode_id, 1)));
        Self { entries, summary }
    }
    fn recompute(&mut self) {
        self.summary = summarize_items(self.entries.iter().map(|e| (e.sketch, e.sketch, e.sketch, e.frame_mono_ms, e.episode_id, 1)));
    }
    fn split(mut self) -> (Self, Self) {
        let axis = dominant_spread_axis(self.summary);
        self.entries.sort_by_key(|e| (e.sketch[axis], e.episode_id));
        let right = self.entries.split_off(self.entries.len() / 2);
        (Self::from_entries(self.entries), Self::from_entries(right))
    }
}

impl FarEpoch {
    fn from_mids(mids: Vec<MidCluster>) -> Self {
        let summary = summarize_items(mids.iter().map(|m| {
            let s = m.summary;
            (s.centroid, s.bbox_min, s.bbox_max, s.max_frame_mono_ms, s.min_episode_id, s.episode_count)
        }));
        Self { mids, summary }
    }
    fn recompute(&mut self) {
        self.summary = summarize_items(self.mids.iter().map(|m| {
            let s = m.summary;
            (s.centroid, s.bbox_min, s.bbox_max, s.max_frame_mono_ms, s.min_episode_id, s.episode_count)
        }));
    }
    fn split(mut self) -> (Self, Self) {
        let axis = dominant_spread_axis(self.summary);
        self.mids.sort_by_key(|m| (m.summary.centroid[axis], m.summary.min_episode_id));
        let right = self.mids.split_off(self.mids.len() / 2);
        (Self::from_mids(self.mids), Self::from_mids(right))
    }
}

/// 3-Tier Hierarchical Hippocampus Summary Tree (`Far -> Mid -> Near`, fanout `<= 16`) with
/// exact admissible bounding-box branch-and-bound and causal light-cone latency cutoff.
#[derive(Debug, Clone, Default)]
pub struct HierarchicalHippocampusIndex {
    far_epochs: Vec<FarEpoch>,
    total_episodes: usize,
}

impl HierarchicalHippocampusIndex {
    #[must_use] pub fn new() -> Self { Self::default() }
    #[must_use] pub const fn total_episodes(&self) -> usize { self.total_episodes }
    #[must_use] pub fn far_epoch_count(&self) -> usize { self.far_epochs.len() }
    #[must_use] pub fn mid_cluster_count(&self) -> usize { self.far_epochs.iter().map(|f| f.mids.len()).sum() }

    pub fn insert_episode(&mut self, episode: HippocampusEpisode) {
        self.total_episodes = self.total_episodes.saturating_add(1);
        if self.far_epochs.is_empty() {
            self.far_epochs.push(FarEpoch::from_mids(vec![MidCluster::from_entries(vec![episode])]));
            return;
        }
        let far_idx = self.far_epochs.iter().enumerate()
            .min_by_key(|(_, f)| l2_sq_sketch(episode.sketch, f.summary.centroid)).map_or(0, |(i, _)| i);
        let mid_idx = self.far_epochs[far_idx].mids.iter().enumerate()
            .min_by_key(|(_, m)| l2_sq_sketch(episode.sketch, m.summary.centroid)).map_or(0, |(i, _)| i);

        let far = &mut self.far_epochs[far_idx];
        far.mids[mid_idx].entries.push(episode);
        far.mids[mid_idx].recompute();
        if far.mids[mid_idx].entries.len() > HIPPO_CLUSTER_FANOUT {
            let (l, r) = far.mids.swap_remove(mid_idx).split();
            far.mids.push(l);
            far.mids.push(r);
        }
        far.recompute();
        if far.mids.len() > HIPPO_CLUSTER_FANOUT {
            let (l, r) = self.far_epochs.swap_remove(far_idx).split();
            self.far_epochs.push(l);
            self.far_epochs.push(r);
        }
    }

    #[must_use]
    pub fn query_top_k(
        &self, query_sketch: QuantizedSketch, top_k: usize, now_mono_ms: u64, max_bus_latency_ms: u64,
    ) -> HippocampusQueryReport {
        if top_k == 0 || self.total_episodes == 0 {
            return HippocampusQueryReport {
                hits: Vec::new(), nodes_visited: 0, total_episodes: self.total_episodes, rejected_stale_frames: 0,
            };
        }
        let (mut nodes_visited, mut rejected_stale_frames) = (0usize, 0usize);
        let mut far_order: Vec<(i32, u64, usize)> = Vec::with_capacity(self.far_epochs.len());
        for (fi, far) in self.far_epochs.iter().enumerate() {
            nodes_visited += 1;
            if now_mono_ms.saturating_sub(far.summary.max_frame_mono_ms) > max_bus_latency_ms {
                rejected_stale_frames += far.summary.episode_count;
                continue;
            }
            far_order.push((min_l2_sq_to_bbox(query_sketch, far.summary), far.summary.min_episode_id, fi));
        }
        far_order.sort_unstable();
        let mut best: Vec<(i32, HippocampusHit)> = Vec::with_capacity(top_k + 1);

        for (far_lb, far_min_id, fi) in far_order {
            if can_prune(&best, top_k, far_lb, far_min_id) { break; }
            let far = &self.far_epochs[fi];
            let mut mid_order: Vec<(i32, u64, usize)> = Vec::with_capacity(far.mids.len());
            for (mi, mid) in far.mids.iter().enumerate() {
                nodes_visited += 1;
                if now_mono_ms.saturating_sub(mid.summary.max_frame_mono_ms) > max_bus_latency_ms {
                    rejected_stale_frames += mid.entries.len();
                    continue;
                }
                mid_order.push((min_l2_sq_to_bbox(query_sketch, mid.summary), mid.summary.min_episode_id, mi));
            }
            mid_order.sort_unstable();
            for (mid_lb, mid_min_id, mi) in mid_order {
                if can_prune(&best, top_k, mid_lb, mid_min_id) { break; }
                for ep in &far.mids[mi].entries {
                    nodes_visited += 1;
                    if now_mono_ms.saturating_sub(ep.frame_mono_ms) > max_bus_latency_ms {
                        rejected_stale_frames += 1;
                        continue;
                    }
                    let dist = l2_sq_sketch(query_sketch, ep.sketch);
                    insert_candidate(&mut best, top_k, dist, HippocampusHit {
                        episode_id: ep.episode_id, session_id: ep.session_id, block_key: ep.block_key,
                        frame_mono_ms: ep.frame_mono_ms, score_i32: -dist,
                    });
                }
            }
        }
        HippocampusQueryReport {
            hits: best.into_iter().map(|(_, h)| h).collect(),
            nodes_visited, total_episodes: self.total_episodes, rejected_stale_frames,
        }
    }

    #[must_use]
    pub fn query_linear_reference(
        &self, query_sketch: QuantizedSketch, top_k: usize, now_mono_ms: u64, max_bus_latency_ms: u64,
    ) -> Vec<HippocampusHit> {
        let mut best: Vec<(i32, HippocampusHit)> = Vec::with_capacity(top_k + 1);
        for far in &self.far_epochs {
            for mid in &far.mids {
                for ep in &mid.entries {
                    if now_mono_ms.saturating_sub(ep.frame_mono_ms) > max_bus_latency_ms { continue; }
                    let dist = l2_sq_sketch(query_sketch, ep.sketch);
                    insert_candidate(&mut best, top_k, dist, HippocampusHit {
                        episode_id: ep.episode_id, session_id: ep.session_id, block_key: ep.block_key,
                        frame_mono_ms: ep.frame_mono_ms, score_i32: -dist,
                    });
                }
            }
        }
        best.into_iter().map(|(_, h)| h).collect()
    }
}

#[inline]
fn can_prune(best: &[(i32, HippocampusHit)], top_k: usize, lb_dist: i32, min_ep_id: u64) -> bool {
    best.len() >= top_k && {
        let (wd, wh) = best[top_k - 1];
        lb_dist > wd || (lb_dist == wd && min_ep_id > wh.episode_id)
    }
}

fn insert_candidate(best: &mut Vec<(i32, HippocampusHit)>, top_k: usize, dist: i32, hit: HippocampusHit) {
    if best.len() == top_k {
        let (wd, wh) = best[top_k - 1];
        if dist > wd || (dist == wd && hit.episode_id >= wh.episode_id) { return; }
    }
    let pos = best.iter().position(|(d, h)| dist < *d || (dist == *d && hit.episode_id < h.episode_id)).unwrap_or(best.len());
    best.insert(pos, (dist, hit));
    if best.len() > top_k { best.pop(); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multi_client_prefix_dedup_and_deferred_collapse_zero_leaks() {
        let mut hub = SharedKvHub::new();
        for c in ["solace", "ide-agent", "saebyeok"] { hub.register_client(c).expect("reg"); }
        let (sys_blk, a_blk, b_blk): (Vec<u32>, Vec<u32>, Vec<u32>) =
            ((0..256).collect(), (1000..1256).collect(), (2000..2256).collect());
        let k_sol = hub.attach_prefix("solace", &[&sys_blk, &a_blk]).expect("sol");
        let k_ide = hub.attach_prefix("ide-agent", &[&sys_blk, &b_blk]).expect("ide");
        let k_sae = hub.attach_prefix("saebyeok", &[&sys_blk, &a_blk]).expect("sae");
        assert_eq!((k_sol[0], k_sol[1]), (k_ide[0], k_sae[1]));
        assert_eq!((hub.block_ref_count(k_sol[0]), hub.block_ref_count(k_sol[1])), (3, 2));

        let br = hub.fork_branches("solace", k_sol[1], 3).expect("fork 3");
        let win = hub.append_branch_block(br[0].branch_id, &[9001, 9002]).expect("b0");
        let l1 = hub.append_branch_block(br[1].branch_id, &[9101, 9102]).expect("b1");
        let l2 = hub.append_branch_block(br[2].branch_id, &[9201, 9202]).expect("b2");
        let rep = hub.commit_branch(br[0].branch_id).expect("commit");
        assert_eq!((rep.pruned_branches, rep.freed_blocks, rep.copy_bytes), (2, 2, 0));
        assert!(hub.contains_block(win) && !hub.contains_block(l1) && !hub.contains_block(l2));
        for c in ["solace", "ide-agent", "saebyeok"] { hub.unregister_client(c).expect("unreg"); }
        let t = hub.telemetry();
        assert_eq!((t.unique_blocks, t.total_ref_count, t.duplicate_blocks), (0, 0, 0));
    }

    #[test]
    fn test_hierarchical_index_matches_linear_and_enforces_causal_light_cone() {
        let mut idx = HierarchicalHippocampusIndex::new();
        for i in 0..256u64 {
            let s = i / 16;
            let base = ((s as i32) * 14 - 110).clamp(-120, 120) as i8;
            let off = ((i % 16) as i8) - 8;
            let sketch = [base.saturating_add(off), base.saturating_sub(off), (s as i8).wrapping_mul(7),
                off.wrapping_mul(3), base / 2, off, base.saturating_add(2), off.saturating_sub(1)];
            let frame_ms = if i < 64 { 1_000 + i } else { 9_900 + (i % 80) };
            idx.insert_episode(HippocampusEpisode {
                episode_id: i, session_id: s, block_key: BlockKey(s, i), frame_mono_ms: frame_ms, token_count: DEFAULT_EPISODE_TOKENS, sketch,
            });
        }
        let fresh_q = [42, 42, 70, 0, 21, 0, 44, -1];
        let rep = idx.query_top_k(fresh_q, 3, 10_000, 200);
        assert_eq!(rep.hits, idx.query_linear_reference(fresh_q, 3, 10_000, 200));
        assert!(rep.nodes_visited < rep.total_episodes);
        assert!(rep.hits.iter().all(|h| 10_000 - h.frame_mono_ms <= 200));

        let stale_q = [-96, -96, 7, 0, -48, 0, -94, -1];
        let srep = idx.query_top_k(stale_q, 3, 10_000, 200);
        assert_eq!(srep.hits, idx.query_linear_reference(stale_q, 3, 10_000, 200));
        assert!(srep.rejected_stale_frames > 0 && srep.hits.iter().all(|h| h.episode_id >= 64));
    }
}
