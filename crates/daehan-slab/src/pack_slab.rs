// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 9-A Offline `2 MiB`-Aligned Ochiai Co-Activation Extent Packer for `DHSLAB02` Slabs.
//!
//! Pure safe Rust (`0` unsafe, `0` external crates):
//! - Complete-linkage Ochiai similarity clustering ($S_{ij} = c_{ij}/\sqrt{f_i f_j}$)
//! - Physical cold-expert layout inside `2 MiB`-aligned `DHSLAB02` Layer SuperSlabs preserving
//!   $O(1)$ direct-indexed `ExpertSubSlice[expert_id]` lookup
//! - Mandatory pre-commit `Q24.40` `0-ULP` payload parity verification before atomic `.tmp` + rename
//! - Fail-closed rejection on tampered CRC32C, unaligned offsets, or symlinks (`0 B` source mutation)

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use daehan_contract::tier3_pack::{
    validate_2mib_extent_span, CoActivationExtentEntry, CoActivationExtentHeader, PackSlabSummary,
    Tier3PackError, PACK_DEFAULT_EXPERTS_PER_EXTENT, PACK_EXTENT_ALIGN_BYTES,
    PACK_EXTENT_ENTRY_SIZE, PACK_EXTENT_HEADER_SIZE, PACK_FLAG_ATOMIC_REPACKED,
    PACK_FLAG_OCHIAI_CLUSTERED, PACK_FLAG_Q24_40_PARITY_VERIFIED,
};
use daehan_contract::{crc32c, crc32c_update, DeltaNetFooterSummary, ExpertSubSlice};

use crate::nvme_tier3_prefetch::{accumulate_q24_40_le_f32_bytes, Tier3SlabExtent};
use crate::slab_store::{
    deserialize_dhslab02, serialize_dhslab02_with_topology, ColdExpertBuildEntry,
    LayerSuperSlabBuildEntry, LoadedSuperSlabGeneration, SlabStoreError,
};

static PACK_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Configuration for [`pack_dhslab02_file`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackSlabConfig {
    pub experts_per_extent: u16,
    pub extent_align_bytes: u64,
    pub min_ochiai_edge: f64,
    pub write_sidecar_manifest: bool,
    pub verify_q24_40_parity: bool,
}

impl Default for PackSlabConfig {
    fn default() -> Self {
        Self {
            experts_per_extent: PACK_DEFAULT_EXPERTS_PER_EXTENT,
            extent_align_bytes: PACK_EXTENT_ALIGN_BYTES,
            min_ochiai_edge: 0.15,
            write_sidecar_manifest: true,
            verify_q24_40_parity: true,
        }
    }
}

/// Per-layer Ochiai clustering layout plan and sequential hit metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct OchiaiClusterPlan {
    pub layer_idx: usize,
    pub ordered_expert_ids: Vec<u32>,
    pub extents: Vec<Vec<u32>>,
    pub mean_ochiai: f64,
    pub baseline_contiguous_ratio: f64,
    pub packed_contiguous_ratio: f64,
}

/// Complete verified result returned by [`pack_dhslab02_file`].
#[derive(Debug, Clone, PartialEq)]
pub struct PackSlabOutput {
    pub header: CoActivationExtentHeader,
    pub summary: PackSlabSummary,
    pub layer_plans: Vec<OchiaiClusterPlan>,
    pub output_slab_path: PathBuf,
    pub manifest_path: Option<PathBuf>,
}

/// Fail-closed errors returned by offline `DHSLAB02` Ochiai extent packing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackSlabError {
    InvalidConfig(&'static str),
    SymlinkForbidden(PathBuf),
    SourceNotRegularFile(PathBuf),
    SlabStore(SlabStoreError),
    PackContract(Tier3PackError),
    PayloadByteMismatch { layer: usize, expert_id: u32 },
    Q2440ParityMismatch { layer: usize, expert_id: u32, before: i64, after: i64 },
    ManifestCorrupt(&'static str),
    Io(String),
}

impl fmt::Display for PackSlabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for PackSlabError {}
impl From<SlabStoreError> for PackSlabError { fn from(e: SlabStoreError) -> Self { Self::SlabStore(e) } }
impl From<Tier3PackError> for PackSlabError { fn from(e: Tier3PackError) -> Self { Self::PackContract(e) } }

/// Exact Ochiai co-activation similarity $S(i, j) = c_{ij} / \sqrt{f_i \cdot f_j} \in [0, 1]$.
#[must_use]
pub fn compute_ochiai_similarity(co_count: u64, freq_a: u64, freq_b: u64) -> f64 {
    if co_count == 0 || freq_a == 0 || freq_b == 0 { return 0.0; }
    let denom = ((freq_a as f64) * (freq_b as f64)).sqrt();
    if !denom.is_finite() || denom <= 0.0 { 0.0 } else { ((co_count as f64) / denom).clamp(0.0, 1.0) }
}

/// Measure fraction of co-activated cold expert fetches landing in multi-expert contiguous extents.
#[must_use]
pub fn evaluate_contiguous_hit_ratio(
    slot_of_expert: &BTreeMap<u32, usize>,
    traces: &[Vec<u32>],
    experts_per_extent: usize,
) -> f64 {
    let ext_sz = experts_per_extent.max(1);
    let (mut total_hits, mut coalesced_hits) = (0u64, 0u64);
    for step in traces {
        let mut slots: Vec<usize> = step.iter().filter_map(|e| slot_of_expert.get(e).copied()).collect();
        slots.sort_unstable();
        slots.dedup();
        if slots.is_empty() { continue; }
        total_hits += slots.len() as u64;
        for (i, &s) in slots.iter().enumerate() {
            let ext_id = s / ext_sz;
            let prev_ok = i > 0 && (s == slots[i - 1] + 1 || slots[i - 1] / ext_sz == ext_id);
            let next_ok = i + 1 < slots.len() && (slots[i + 1] == s + 1 || slots[i + 1] / ext_sz == ext_id);
            if prev_ok || next_ok { coalesced_hits += 1; }
        }
    }
    if total_hits == 0 { 0.0 } else { (coalesced_hits as f64) / (total_hits as f64) }
}

/// Complete-linkage Ochiai co-activation clustering over `cold_expert_ids` into extents of size
/// `experts_per_extent`. Preserves every cold expert ID exactly once (`bijection`).
#[must_use]
pub fn cluster_layer_ochiai(
    layer_idx: usize,
    cold_expert_ids: &[u32],
    traces: &[Vec<u32>],
    experts_per_extent: usize,
    min_edge: f64,
) -> OchiaiClusterPlan {
    let ext_sz = experts_per_extent.max(1);
    let min_e = if min_edge.is_finite() { min_edge.clamp(0.0, 1.0) } else { 0.15 };
    let cold_set: BTreeSet<u32> = cold_expert_ids.iter().copied().collect();
    let baseline_slots: BTreeMap<u32, usize> = cold_expert_ids.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let baseline_contiguous_ratio = evaluate_contiguous_hit_ratio(&baseline_slots, traces, ext_sz);

    let (mut freq, mut coact): (BTreeMap<u32, u64>, BTreeMap<(u32, u32), u64>) = (BTreeMap::new(), BTreeMap::new());
    for step in traces {
        let mut uniq: Vec<u32> = step.iter().copied().filter(|e| cold_set.contains(e)).collect();
        uniq.sort_unstable();
        uniq.dedup();
        for i in 0..uniq.len() {
            *freq.entry(uniq[i]).or_insert(0) += 1;
            for &ej in &uniq[i + 1..] { *coact.entry((uniq[i], ej)).or_insert(0) += 1; }
        }
    }

    let mut sim_adj: BTreeMap<u32, BTreeMap<u32, f64>> = BTreeMap::new();
    let mut edges: Vec<(f64, u32, u32)> = Vec::new();
    for (&(u, v), &cnt) in &coact {
        let sc = compute_ochiai_similarity(cnt, *freq.get(&u).unwrap_or(&0), *freq.get(&v).unwrap_or(&0));
        if sc > 0.0 {
            sim_adj.entry(u).or_default().insert(v, sc);
            sim_adj.entry(v).or_default().insert(u, sc);
            if sc >= min_e { edges.push((sc, u, v)); }
        }
    }
    edges.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

    let mut unplaced = cold_set;
    let mut extents: Vec<Vec<u32>> = Vec::new();
    for &(_sc, u, v) in &edges {
        if !unplaced.contains(&u) || !unplaced.contains(&v) { continue; }
        let mut members = Vec::with_capacity(ext_sz);
        members.push(u); unplaced.remove(&u);
        if members.len() < ext_sz { members.push(v); unplaced.remove(&v); }
        while members.len() < ext_sz && !unplaced.is_empty() {
            let mut cands: BTreeSet<u32> = BTreeSet::new();
            for &m in &members {
                if let Some(nbs) = sim_adj.get(&m) {
                    for &nb in nbs.keys() { if unplaced.contains(&nb) { cands.insert(nb); } }
                }
            }
            let best_e = if cands.is_empty() {
                *unplaced.iter().next().expect("non-empty")
            } else {
                let score_cand = |x: u32| -> (f64, f64) {
                    let mut mn = f64::INFINITY;
                    let mut sm = 0.0;
                    for m in &members {
                        let v = sim_adj.get(&x).and_then(|r| r.get(m)).copied().unwrap_or(0.0);
                        mn = mn.min(v); sm += v;
                    }
                    (mn, sm)
                };
                *cands.iter().max_by(|&&a, &&b| {
                    let ((ma, sa), (mb, sb)) = (score_cand(a), score_cand(b));
                    ma.total_cmp(&mb).then_with(|| sa.total_cmp(&sb)).then_with(|| b.cmp(&a))
                }).expect("cands non-empty")
            };
            members.push(best_e);
            unplaced.remove(&best_e);
        }
        extents.push(members);
    }

    let mut rem: Vec<u32> = unplaced.into_iter().collect();
    rem.sort_by(|a, b| freq.get(b).copied().unwrap_or(0).cmp(&freq.get(a).copied().unwrap_or(0)).then_with(|| a.cmp(b)));
    for chunk in rem.chunks(ext_sz) { extents.push(chunk.to_vec()); }

    let ordered_expert_ids: Vec<u32> = extents.iter().flatten().copied().collect();
    let packed_slots: BTreeMap<u32, usize> = ordered_expert_ids.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let packed_contiguous_ratio = evaluate_contiguous_hit_ratio(&packed_slots, traces, ext_sz);

    let (mut pair_sim_sum, mut pair_count) = (0.0f64, 0u64);
    for ext in &extents {
        for i in 0..ext.len() {
            for j in (i + 1)..ext.len() {
                pair_sim_sum += sim_adj.get(&ext[i]).and_then(|r| r.get(&ext[j])).copied().unwrap_or(0.0);
                pair_count += 1;
            }
        }
    }
    let mean_ochiai = if pair_count == 0 { 0.0 } else { (pair_sim_sum / (pair_count as f64)).clamp(0.0, 1.0) };

    OchiaiClusterPlan {
        layer_idx, ordered_expert_ids, extents, mean_ochiai,
        baseline_contiguous_ratio, packed_contiguous_ratio,
    }
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() { return true; }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if (meta.file_attributes() & 0x0400) != 0 { return true; }
    }
    false
}

fn write_file_atomic(dest_path: &Path, bytes: &[u8]) -> Result<(), PackSlabError> {
    if fs::symlink_metadata(dest_path).is_ok_and(|m| is_symlink_or_reparse(&m)) {
        return Err(PackSlabError::SymlinkForbidden(dest_path.to_path_buf()));
    }
    if let Some(parent) = dest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| PackSlabError::Io(e.to_string()))?;
    }
    let seq = PACK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = PathBuf::from(format!("{}.pack.tmp.{}.{seq}", dest_path.display(), std::process::id()));
    {
        let mut f = File::create(&tmp_path).map_err(|e| PackSlabError::Io(e.to_string()))?;
        f.write_all(bytes).and_then(|()| f.sync_all()).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            PackSlabError::Io(e.to_string())
        })?;
    }
    #[cfg(unix)]
    {
        fs::rename(&tmp_path, dest_path).map_err(|e| { let _ = fs::remove_file(&tmp_path); PackSlabError::Io(e.to_string()) })?;
    }
    #[cfg(not(unix))]
    {
        if dest_path.exists() {
            let bak_path = PathBuf::from(format!("{}.pack.old.{}.{seq}", dest_path.display(), std::process::id()));
            if let Err(e) = fs::rename(dest_path, &bak_path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(PackSlabError::Io(e.to_string()));
            }
            if let Err(e) = fs::rename(&tmp_path, dest_path) {
                let _ = fs::rename(&bak_path, dest_path);
                let _ = fs::remove_file(&tmp_path);
                return Err(PackSlabError::Io(e.to_string()));
            }
            let _ = fs::remove_file(&bak_path);
        } else {
            fs::rename(&tmp_path, dest_path).map_err(|e| { let _ = fs::remove_file(&tmp_path); PackSlabError::Io(e.to_string()) })?;
        }
    }
    Ok(())
}

fn verify_q24_40_generation_parity(
    src_gen: &LoadedSuperSlabGeneration,
    dst_gen: &LoadedSuperSlabGeneration,
    num_layers: usize,
    epl: u32,
) -> Result<(), PackSlabError> {
    for l in 0..num_layers {
        for eid in 0..epl {
            match (src_gen.layer_expert_slice(l, eid), dst_gen.layer_expert_slice(l, eid)) {
                (Some((s_sub, s_raw)), Some((d_sub, d_raw))) => {
                    if s_raw != d_raw || s_sub.sub_crc32c != d_sub.sub_crc32c {
                        return Err(PackSlabError::PayloadByteMismatch { layer: l, expert_id: eid });
                    }
                    for scale in [1.0f32, 0.375f32] {
                        let (qb, qa) = (accumulate_q24_40_le_f32_bytes(s_raw, scale), accumulate_q24_40_le_f32_bytes(d_raw, scale));
                        if qb != qa {
                            return Err(PackSlabError::Q2440ParityMismatch { layer: l, expert_id: eid, before: qb, after: qa });
                        }
                    }
                }
                (None, None) => {}
                _ => return Err(PackSlabError::PayloadByteMismatch { layer: l, expert_id: eid }),
            }
        }
    }
    Ok(())
}

/// Offline Ochiai `2 MiB` co-activation repack of a verified `DHSLAB02` file into `dest_path`.
/// Fail-closed (`0 B` source mutation on tamper/unaligned), `Q24.40` `0-ULP` verified, atomic `.tmp` + rename.
pub fn pack_dhslab02_file(
    source_path: &Path,
    dest_path: &Path,
    layer_traces: &[Vec<Vec<u32>>],
    config: &PackSlabConfig,
) -> Result<PackSlabOutput, PackSlabError> {
    if config.experts_per_extent == 0 {
        return Err(PackSlabError::InvalidConfig("experts_per_extent must be >= 1"));
    }
    if config.extent_align_bytes != PACK_EXTENT_ALIGN_BYTES {
        return Err(PackSlabError::PackContract(Tier3PackError::InvalidAlignment {
            got: config.extent_align_bytes, expected: PACK_EXTENT_ALIGN_BYTES,
        }));
    }
    let src_meta = fs::symlink_metadata(source_path).map_err(|e| PackSlabError::Io(e.to_string()))?;
    if is_symlink_or_reparse(&src_meta) { return Err(PackSlabError::SymlinkForbidden(source_path.to_path_buf())); }
    if !src_meta.file_type().is_file() { return Err(PackSlabError::SourceNotRegularFile(source_path.to_path_buf())); }
    if fs::symlink_metadata(dest_path).is_ok_and(|m| is_symlink_or_reparse(&m)) {
        return Err(PackSlabError::SymlinkForbidden(dest_path.to_path_buf()));
    }

    let src_bytes = fs::read(source_path).map_err(|e| PackSlabError::Io(e.to_string()))?;
    let (src_hdr, src_layers) = deserialize_dhslab02(&src_bytes)?;
    for ld in &src_layers { validate_2mib_extent_span(ld.layer_offset, ld.layer_span_bytes, src_bytes.len() as u64)?; }
    let src_gen = LoadedSuperSlabGeneration::from_bytes(&src_bytes)?;

    let (epl, num_layers) = (src_hdr.experts_per_layer, src_layers.len());
    let ext_sz = usize::from(config.experts_per_extent).min(epl as usize).max(1);
    let mut layer_plans = Vec::with_capacity(num_layers);
    let mut owned_cold: Vec<Vec<(ExpertSubSlice, Vec<u8>)>> = Vec::with_capacity(num_layers);
    let mut owned_ple: Vec<Vec<u8>> = Vec::with_capacity(num_layers);
    let mut owned_footers: Vec<DeltaNetFooterSummary> = Vec::with_capacity(num_layers);
    let mut total_cold_experts = 0u32;

    for l in 0..num_layers {
        let mut physical: Vec<(u64, ExpertSubSlice, Vec<u8>)> = (0..epl)
            .filter_map(|eid| src_gen.layer_expert_slice(l, eid).map(|(sub, raw)| (sub.rel_offset_bytes(), sub, raw.to_vec())))
            .collect();
        physical.sort_by_key(|(off, _, _)| *off);
        let baseline_order: Vec<u32> = physical.iter().map(|(_, s, _)| s.expert_id).collect();
        let plan = cluster_layer_ochiai(l, &baseline_order, layer_traces.get(l).map_or(&[][..], Vec::as_slice), ext_sz, config.min_ochiai_edge);
        let mut by_id: BTreeMap<u32, (ExpertSubSlice, Vec<u8>)> = physical.into_iter().map(|(_, s, d)| (s.expert_id, (s, d))).collect();
        let reordered: Vec<_> = plan.ordered_expert_ids.iter().filter_map(|eid| by_id.remove(eid)).collect();
        total_cold_experts = total_cold_experts.saturating_add(reordered.len() as u32);
        owned_cold.push(reordered);
        owned_ple.push(src_gen.layer_ple_slot(l).unwrap_or(&[]).to_vec());
        owned_footers.push(src_gen.layer_deltanet_footer(l).ok_or(PackSlabError::ManifestCorrupt("missing footer"))?);
        layer_plans.push(plan);
    }

    let build_cold: Vec<Vec<ColdExpertBuildEntry<'_>>> = owned_cold.iter().map(|items| {
        items.iter().map(|(s, d)| ColdExpertBuildEntry {
            expert_id: s.expert_id, rows: s.rows, cols: s.cols, quant_format: s.quant_format,
            flags: s.flags, codebook_crc32c: s.codebook_crc32c, payload: d.as_slice(),
        }).collect()
    }).collect();
    let build_layers: Vec<LayerSuperSlabBuildEntry<'_>> = (0..num_layers).map(|l| {
        let f = &owned_footers[l];
        LayerSuperSlabBuildEntry {
            is_deltanet_layer: f.is_deltanet_layer != 0, state_sequence_pos: f.state_sequence_pos,
            recurrent_state_sha256: f.recurrent_state_sha256, l2_norm_q16: f.l2_norm_q16,
            boundary_deviation_q16: f.boundary_deviation_q16,
            cold_experts: build_cold[l].as_slice(), ple_data: owned_ple[l].as_slice(),
        }
    }).collect();

    let mean_ochiai = if layer_plans.is_empty() { 0.0 } else { layer_plans.iter().map(|p| p.mean_ochiai).sum::<f64>() / (layer_plans.len() as f64) };
    let packed_arena = serialize_dhslab02_with_topology(
        &build_layers, epl, src_hdr.ple_slot_bytes, mean_ochiai.max(src_hdr.cohesion_f64()), src_hdr.flags, src_hdr.topology(),
    )?;
    let packed_bytes = packed_arena.as_slice();
    let (dst_hdr, dst_layers) = deserialize_dhslab02(packed_bytes)?;
    let dst_gen = LoadedSuperSlabGeneration::from_bytes(packed_bytes)?;
    if config.verify_q24_40_parity { verify_q24_40_generation_parity(&src_gen, &dst_gen, num_layers, epl)?; }

    let mut entries = Vec::new();
    let mut mapping_crc = 0u32;
    for (l, (plan, ld)) in layer_plans.iter().zip(dst_layers.iter()).enumerate() {
        let base_2mib = (ld.layer_offset / PACK_EXTENT_ALIGN_BYTES) as u32;
        for (ei, ext_members) in plan.extents.iter().enumerate() {
            let mut ext_crc = 0u32;
            for &eid in ext_members {
                mapping_crc = crc32c_update(mapping_crc, &eid.to_le_bytes());
                if let Some((_, slice)) = dst_gen.layer_expert_slice(l, eid) { ext_crc = crc32c_update(ext_crc, slice); }
            }
            entries.push(CoActivationExtentEntry::new(l as u16, ei as u16, ext_members.len() as u16, plan.mean_ochiai, base_2mib, ext_crc));
        }
    }

    let avg = |f: fn(&OchiaiClusterPlan) -> f64| if layer_plans.is_empty() { 0.0 } else { layer_plans.iter().map(f).sum::<f64>() / (layer_plans.len() as f64) };
    let baseline_ratio = avg(|p| p.baseline_contiguous_ratio);
    let packed_ratio = avg(|p| p.packed_contiguous_ratio);
    let sequential_hit_gain_pct = (packed_ratio - baseline_ratio) * 100.0;
    let flags = PACK_FLAG_ATOMIC_REPACKED | PACK_FLAG_OCHIAI_CLUSTERED
        | if config.verify_q24_40_parity { PACK_FLAG_Q24_40_PARITY_VERIFIED } else { 0 };
    let header = CoActivationExtentHeader::new(
        num_layers as u32, epl, entries.len() as u32, ext_sz as u16, mean_ochiai,
        src_hdr.header_crc32c, dst_hdr.header_crc32c, mapping_crc, sequential_hit_gain_pct, flags,
    );
    header.validate()?;

    write_file_atomic(dest_path, packed_bytes)?;
    let manifest_path = if config.write_sidecar_manifest {
        let mpath = PathBuf::from(format!("{}.dhpak", dest_path.display()));
        let mut mbuf = Vec::with_capacity(PACK_EXTENT_HEADER_SIZE + entries.len() * PACK_EXTENT_ENTRY_SIZE + 4);
        mbuf.extend_from_slice(&header.to_le_bytes());
        for ent in &entries { mbuf.extend_from_slice(&ent.to_le_bytes()); }
        let entries_crc = crc32c(&mbuf[PACK_EXTENT_HEADER_SIZE..]);
        mbuf.extend_from_slice(&entries_crc.to_le_bytes());
        write_file_atomic(&mpath, &mbuf)?;
        Some(mpath)
    } else { None };

    let summary = PackSlabSummary {
        layer_count: num_layers as u32, experts_per_layer: epl, experts_per_extent: ext_sz as u16,
        total_cold_experts, extent_count: entries.len() as u32, extent_align_bytes: PACK_EXTENT_ALIGN_BYTES,
        mean_ochiai_similarity: mean_ochiai, baseline_contiguous_ratio: baseline_ratio,
        packed_contiguous_ratio: packed_ratio, sequential_hit_gain_pct,
        q24_40_parity_verified: config.verify_q24_40_parity,
        source_bytes: src_bytes.len() as u64, packed_bytes: packed_bytes.len() as u64,
        header_crc32c: header.header_crc32c,
    };
    Ok(PackSlabOutput { header, summary, layer_plans, output_slab_path: dest_path.to_path_buf(), manifest_path })
}

/// Read and fail-closed verify a `.dhpak` (`DHPAK001`) sidecar manifest.
pub fn read_verified_pack_manifest(path: &Path) -> Result<(CoActivationExtentHeader, Vec<CoActivationExtentEntry>), PackSlabError> {
    let meta = fs::symlink_metadata(path).map_err(|e| PackSlabError::Io(e.to_string()))?;
    if is_symlink_or_reparse(&meta) { return Err(PackSlabError::SymlinkForbidden(path.to_path_buf())); }
    let raw = fs::read(path).map_err(|e| PackSlabError::Io(e.to_string()))?;
    if raw.len() < PACK_EXTENT_HEADER_SIZE + 4 { return Err(PackSlabError::ManifestCorrupt("manifest shorter than 68 B")); }
    let mut hbuf = [0u8; PACK_EXTENT_HEADER_SIZE];
    hbuf.copy_from_slice(&raw[..PACK_EXTENT_HEADER_SIZE]);
    let hdr = CoActivationExtentHeader::from_le_bytes(&hbuf);
    hdr.validate()?;
    let expected_len = PACK_EXTENT_HEADER_SIZE
        .checked_add((hdr.extent_count as usize).saturating_mul(PACK_EXTENT_ENTRY_SIZE))
        .and_then(|v| v.checked_add(4))
        .ok_or(PackSlabError::ManifestCorrupt("manifest size overflow"))?;
    if raw.len() != expected_len { return Err(PackSlabError::ManifestCorrupt("manifest byte length mismatch")); }
    let body_end = raw.len() - 4;
    let stored_crc = u32::from_le_bytes([raw[body_end], raw[body_end + 1], raw[body_end + 2], raw[body_end + 3]]);
    if crc32c(&raw[PACK_EXTENT_HEADER_SIZE..body_end]) != stored_crc {
        return Err(PackSlabError::ManifestCorrupt("manifest entries CRC32C mismatch"));
    }
    let mut entries = Vec::with_capacity(hdr.extent_count as usize);
    for i in 0..(hdr.extent_count as usize) {
        let off = PACK_EXTENT_HEADER_SIZE + i * PACK_EXTENT_ENTRY_SIZE;
        let mut ebuf = [0u8; PACK_EXTENT_ENTRY_SIZE];
        ebuf.copy_from_slice(&raw[off..off + PACK_EXTENT_ENTRY_SIZE]);
        entries.push(CoActivationExtentEntry::from_le_bytes(&ebuf));
    }
    Ok((hdr, entries))
}

/// Extract `2 MiB`-aligned layer-level [`Tier3SlabExtent`] descriptors from a `DHSLAB02` file.
pub fn build_tier3_extents_from_dhslab02(path: &Path) -> Result<Vec<Tier3SlabExtent>, PackSlabError> {
    let raw = fs::read(path).map_err(|e| PackSlabError::Io(e.to_string()))?;
    let (_hdr, layers) = deserialize_dhslab02(&raw)?;
    let mut out = Vec::with_capacity(layers.len());
    for ld in &layers {
        validate_2mib_extent_span(ld.layer_offset, ld.layer_span_bytes, raw.len() as u64)?;
        let (start, len) = (ld.layer_offset as usize, ld.layer_span_bytes as usize);
        out.push(Tier3SlabExtent {
            layer_idx: ld.layer_index as u16, expert_id: 0,
            offset_bytes: ld.layer_offset, byte_len: len,
            expected_crc32c: Some(crc32c(&raw[start..start + len])),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slab_store::serialize_dhslab02;

    #[test]
    fn test_ochiai_clustering_2mib_repack_parity_and_tamper_guard() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().and_then(|p| p.parent())
            .expect("root").join("target").join("test_tmp").join(format!("pack_slab_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let (src_path, dst_path) = (dir.join("src.daehan-slab"), dir.join("packed.daehan-slab"));

        let epl = 8u32;
        let payloads: Vec<Vec<u8>> = (0..epl).map(|e| {
            let mut buf = vec![0u8; 256];
            for i in 0..64 {
                let v = ((e as f32) + 0.25) * ((i as f32) - 31.5) * 0.0625;
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            buf
        }).collect();
        let cold: Vec<_> = payloads.iter().enumerate().map(|(e, p)| ColdExpertBuildEntry::vq165(e as u32, 16, 16, p)).collect();
        let arena = serialize_dhslab02(&[LayerSuperSlabBuildEntry::new(true, &cold), LayerSuperSlabBuildEntry::new(false, &cold)], epl, 64, 0.5, 0).expect("ser");
        fs::write(&src_path, arena.as_slice()).expect("write src");

        let trace_l = vec![vec![0, 5], vec![0, 5], vec![2, 7], vec![2, 7], vec![1, 4], vec![1, 4], vec![3, 6], vec![3, 6]];
        let cfg = PackSlabConfig { experts_per_extent: 2, ..PackSlabConfig::default() };
        let out = pack_dhslab02_file(&src_path, &dst_path, &[trace_l.clone(), trace_l], &cfg).expect("pack");
        assert!(out.summary.q24_40_parity_verified && out.summary.sequential_hit_gain_pct > 50.0 && out.header.validate().is_ok());
        let (mhdr, mentries) = read_verified_pack_manifest(out.manifest_path.as_ref().unwrap()).expect("manifest");
        assert_eq!((mhdr, mentries.len()), (out.header, out.summary.extent_count as usize));

        let mut tampered = fs::read(&src_path).expect("read");
        let flip = (PACK_EXTENT_ALIGN_BYTES as usize) + 300;
        tampered[flip] ^= 0xFF;
        let bad_src = dir.join("tampered.daehan-slab");
        fs::write(&bad_src, &tampered).expect("write tampered");
        assert!(pack_dhslab02_file(&bad_src, &bad_src, &[], &cfg).is_err());
        assert_eq!(fs::read(&bad_src).expect("re-read"), tampered);
        let _ = fs::remove_dir_all(&dir);
    }
}
