// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pinned `.dh_root.bin` `1 KB` `session_peek` (`M24`) and Identity-Checked Ancestor-Superseding
//! NVMe Radix Spillover Store (`M21`) (`#![forbid(unsafe_code)]`, air-gapped `0` sockets, `0` external crates).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use daehan_contract::handoff_format::{
    assemble_handoff_packet, build_deltanet_footer, decode_handoff_kv_quant_mode,
    validate_handoff_packet_envelope, verify_deltanet_layers_against_footers, HandoffFormatError,
    HandoffHeader, HANDOFF_FLAG_BIPHASIC_KV, HANDOFF_FLAG_HAS_MTP, HANDOFF_FLAG_HAS_PLE,
    HANDOFF_FLAG_HAS_QSA, HANDOFF_FLAG_TAINTED, HANDOFF_HEADER_BYTES, HANDOFF_MAGIC,
    HANDOFF_MAX_DELTANET_LAYERS, HANDOFF_MAX_PAYLOAD_BYTES,
};
use daehan_contract::{
    crc32c, to_hex_lower, DeltaNetFooterSummary, KvQuantMode, ProviderOrigin, TaintLevel,
    DELTANET_FOOTER_SIZE,
};
use daehan_core::colipark::{
    compute_handoff_token_prefix_hash, verify_handoff_envelope_meta, HandoffEnvelopeMeta,
};
use daehan_core::hybrid_radix::{compute_prefix_hash64, should_promote_disk_entry};
use daehan_cortex_gpu::hot_kernels::BiphasicPagedLayerSnapshot;
use daehan_cortex_gpu::{MtpPrefixCompanion, PrefixStateSnapshot};

use crate::hippocampus::{authorize_radix_spillover_write, DailyTbwBudgetGuard, StagingFlushError};

pub const SESSION_PEEK_HEADER_BYTES: usize = 1024;
pub const SESSION_PEEK_MAGIC: [u8; 8] = *b"DHRT0001";
/// Bumped to `2` when `biphasic_kv_layers` was added to the binary snapshot payload codec;
/// legacy `v1` files are rejected cleanly with `RadixStoreError::UnsupportedVersion(1)`.
pub const SESSION_PEEK_VERSION: u32 = 2;
pub const DEFAULT_ROOT_CACHE_FILENAME: &str = ".dh_root.bin";
pub const MAX_RADIX_SNAPSHOT_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RadixStoreError {
    Io(String),
    BadMagic([u8; 8]),
    UnsupportedVersion(u32),
    InvalidHeaderField(&'static str),
    HeaderCrcMismatch { expected: u32, actual: u32 },
    FingerprintMismatch { expected: u32, actual: u32 },
    KvQuantModeMismatch { expected: u8, actual: u8 },
    FileLengthMismatch { expected: u64, actual: u64 },
    PayloadCrcMismatch { expected: u32, actual: u32 },
    CodecCorrupt(String),
    SnapshotVerificationFailed,
    HippocampusGate(StagingFlushError),
    HandoffFormat(HandoffFormatError),
    ConfinedPathRejected(String),
}

impl core::fmt::Display for RadixStoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { write!(f, "{self:?}") }
}

/// Fixed `1024 B` header validated by reading ONLY the first `1 KB` before restoring `.dh_root.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionPeekHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub model_fingerprint_crc32c: u32,
    pub token_len: u64,
    pub clean_token_len: u64,
    pub prefix_hash: u64,
    pub state_bytes: u64,
    pub is_pinned_root: bool,
    pub tainted: bool,
    pub kv_quant_mode: u8,
    pub last_batch_len: u32,
    pub payload_crc32c: u32,
    pub session_id_hash: u64,
    pub crc32c: u32,
}

/// Input metadata for sealing a [`SessionPeekHeader`].
#[derive(Debug, Clone, Copy)]
pub struct SessionPeekMeta {
    pub model_fingerprint_crc32c: u32,
    pub token_len: u64,
    pub clean_token_len: u64,
    pub prefix_hash: u64,
    pub state_bytes: u64,
    pub is_pinned_root: bool,
    pub tainted: bool,
    pub kv_quant_mode: KvQuantMode,
    pub last_batch_len: u32,
    pub payload_crc32c: u32,
    pub session_id_hash: u64,
}

impl SessionPeekHeader {
    #[must_use]
    pub fn new_sealed(meta: SessionPeekMeta) -> Self {
        let mut hdr = Self {
            magic: SESSION_PEEK_MAGIC,
            version: SESSION_PEEK_VERSION,
            model_fingerprint_crc32c: meta.model_fingerprint_crc32c,
            token_len: meta.token_len,
            clean_token_len: meta.clean_token_len,
            prefix_hash: meta.prefix_hash,
            state_bytes: meta.state_bytes,
            is_pinned_root: meta.is_pinned_root,
            tainted: meta.tainted,
            kv_quant_mode: meta.kv_quant_mode as u8,
            last_batch_len: meta.last_batch_len.max(1),
            payload_crc32c: meta.payload_crc32c,
            session_id_hash: meta.session_id_hash,
            crc32c: 0,
        };
        let b = hdr.to_bytes_with_crc();
        hdr.crc32c = u32::from_le_bytes([b[1020], b[1021], b[1022], b[1023]]);
        hdr
    }

    #[must_use]
    pub fn to_bytes_with_crc(&self) -> [u8; SESSION_PEEK_HEADER_BYTES] {
        let mut buf = [0u8; SESSION_PEEK_HEADER_BYTES];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.model_fingerprint_crc32c.to_le_bytes());
        buf[16..24].copy_from_slice(&self.token_len.to_le_bytes());
        buf[24..32].copy_from_slice(&self.clean_token_len.to_le_bytes());
        buf[32..40].copy_from_slice(&self.prefix_hash.to_le_bytes());
        buf[40..48].copy_from_slice(&self.state_bytes.to_le_bytes());
        buf[48] = u8::from(self.is_pinned_root);
        buf[49] = u8::from(self.tainted);
        buf[50] = self.kv_quant_mode;
        buf[52..56].copy_from_slice(&self.last_batch_len.to_le_bytes());
        buf[56..60].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[60..68].copy_from_slice(&self.session_id_hash.to_le_bytes());
        let sum = crc32c(&buf[..1020]);
        buf[1020..1024].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; SESSION_PEEK_HEADER_BYTES]) -> Result<Self, RadixStoreError> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        if magic != SESSION_PEEK_MAGIC { return Err(RadixStoreError::BadMagic(magic)); }
        let stored_crc = u32::from_le_bytes([buf[1020], buf[1021], buf[1022], buf[1023]]);
        let actual_crc = crc32c(&buf[..1020]);
        if stored_crc != actual_crc {
            return Err(RadixStoreError::HeaderCrcMismatch { expected: stored_crc, actual: actual_crc });
        }
        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if version != SESSION_PEEK_VERSION { return Err(RadixStoreError::UnsupportedVersion(version)); }
        let is_pinned_root = match buf[48] { 0 => false, 1 => true, _ => return Err(RadixStoreError::InvalidHeaderField("is_pinned_root")) };
        let tainted = match buf[49] { 0 => false, 1 => true, _ => return Err(RadixStoreError::InvalidHeaderField("tainted")) };
        if decode_kv_quant_mode(buf[50]).is_none() { return Err(RadixStoreError::InvalidHeaderField("kv_quant_mode")); }
        let token_len = u64::from_le_bytes(buf[16..24].try_into().expect("8B"));
        let state_bytes = u64::from_le_bytes(buf[40..48].try_into().expect("8B"));
        if token_len == 0 || state_bytes == 0 || state_bytes > MAX_RADIX_SNAPSHOT_PAYLOAD_BYTES as u64 {
            return Err(RadixStoreError::InvalidHeaderField("token_len/state_bytes"));
        }
        Ok(Self {
            magic, version,
            model_fingerprint_crc32c: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            token_len,
            clean_token_len: u64::from_le_bytes(buf[24..32].try_into().expect("8B")),
            prefix_hash: u64::from_le_bytes(buf[32..40].try_into().expect("8B")),
            state_bytes, is_pinned_root, tainted, kv_quant_mode: buf[50],
            last_batch_len: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]).max(1),
            payload_crc32c: u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
            session_id_hash: u64::from_le_bytes(buf[60..68].try_into().expect("8B")),
            crc32c: stored_crc,
        })
    }
}

const fn decode_kv_quant_mode(raw: u8) -> Option<KvQuantMode> {
    decode_handoff_kv_quant_mode(raw)
}

/// Validate compatibility by reading ONLY the first `1 KB` (`1024 B`) before restoring (`M24`).
pub fn session_peek(
    path: &Path,
    expected_fp: u32,
    expected_kv_mode: Option<KvQuantMode>,
) -> Result<SessionPeekHeader, RadixStoreError> {
    let mut f = File::open(path).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    let file_len = f.metadata().map_err(|e| RadixStoreError::Io(e.to_string()))?.len();
    if file_len < SESSION_PEEK_HEADER_BYTES as u64 {
        return Err(RadixStoreError::FileLengthMismatch { expected: SESSION_PEEK_HEADER_BYTES as u64, actual: file_len });
    }
    let mut hdr_buf = [0u8; SESSION_PEEK_HEADER_BYTES];
    f.read_exact(&mut hdr_buf).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    let hdr = SessionPeekHeader::from_bytes(&hdr_buf)?;
    if hdr.model_fingerprint_crc32c != expected_fp {
        return Err(RadixStoreError::FingerprintMismatch { expected: expected_fp, actual: hdr.model_fingerprint_crc32c });
    }
    if let Some(m) = expected_kv_mode {
        if hdr.kv_quant_mode != m as u8 {
            return Err(RadixStoreError::KvQuantModeMismatch { expected: m as u8, actual: hdr.kv_quant_mode });
        }
    }
    let expected_len = (SESSION_PEEK_HEADER_BYTES as u64)
        .checked_add(hdr.state_bytes).ok_or(RadixStoreError::InvalidHeaderField("file_len_overflow"))?;
    if file_len != expected_len {
        return Err(RadixStoreError::FileLengthMismatch { expected: expected_len, actual: file_len });
    }
    Ok(hdr)
}

fn push_bytes(out: &mut Vec<u8>, slice: &[u8]) {
    out.extend_from_slice(&(slice.len() as u64).to_le_bytes());
    out.extend_from_slice(slice);
}

fn push_layer_pairs(out: &mut Vec<u8>, layers: &[(u16, Vec<u8>, Vec<u8>)]) {
    out.extend_from_slice(&(layers.len() as u64).to_le_bytes());
    for (l, a, b) in layers {
        out.extend_from_slice(&l.to_le_bytes());
        push_bytes(out, a);
        push_bytes(out, b);
    }
}

fn push_biphasic_layers(out: &mut Vec<u8>, layers: &[BiphasicPagedLayerSnapshot]) {
    out.extend_from_slice(&(layers.len() as u64).to_le_bytes());
    for bl in layers {
        out.extend_from_slice(&bl.layer_idx.to_le_bytes());
        push_bytes(out, &bl.page_dtypes);
        out.extend_from_slice(&(bl.page_valid_tokens.len() as u64).to_le_bytes());
        for &vt in &bl.page_valid_tokens {
            out.extend_from_slice(&vt.to_le_bytes());
        }
        out.extend_from_slice(&(bl.page_payloads.len() as u64).to_le_bytes());
        for payload in &bl.page_payloads {
            push_bytes(out, payload);
        }
    }
}

struct BinCursor<'a> { data: &'a [u8], pos: usize }
impl<'a> BinCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], RadixStoreError> {
        let end = self.pos.checked_add(n).ok_or_else(|| RadixStoreError::CodecCorrupt("overflow".to_owned()))?;
        if end > self.data.len() { return Err(RadixStoreError::CodecCorrupt("EOF".to_owned())); }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, RadixStoreError> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16, RadixStoreError> { let b = self.take(2)?; Ok(u16::from_le_bytes([b[0], b[1]])) }
    fn u32(&mut self) -> Result<u32, RadixStoreError> { let b = self.take(4)?; Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]])) }
    fn u64(&mut self) -> Result<u64, RadixStoreError> { Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8B"))) }
    fn bytes(&mut self) -> Result<Vec<u8>, RadixStoreError> {
        let len = usize::try_from(self.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("len".to_owned()))?;
        Ok(self.take(len)?.to_vec())
    }
    fn pairs(&mut self) -> Result<Vec<(u16, Vec<u8>, Vec<u8>)>, RadixStoreError> {
        let n = usize::try_from(self.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("layers".to_owned()))?;
        if n > 4096 { return Err(RadixStoreError::CodecCorrupt("layers>4096".to_owned())); }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n { out.push((self.u16()?, self.bytes()?, self.bytes()?)); }
        Ok(out)
    }
    fn biphasic_layers(&mut self) -> Result<Vec<BiphasicPagedLayerSnapshot>, RadixStoreError> {
        let n = usize::try_from(self.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("biphasic_layers".to_owned()))?;
        if n > 4096 { return Err(RadixStoreError::CodecCorrupt("biphasic_layers>4096".to_owned())); }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let layer_idx = self.u16()?;
            let page_dtypes = self.bytes()?;
            let vt_len = usize::try_from(self.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("vt_len".to_owned()))?;
            if vt_len > 65_536 { return Err(RadixStoreError::CodecCorrupt("vt_len>65536".to_owned())); }
            let mut page_valid_tokens = Vec::with_capacity(vt_len);
            for _ in 0..vt_len { page_valid_tokens.push(self.u16()?); }
            let p_len = usize::try_from(self.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("p_len".to_owned()))?;
            if p_len > 65_536 { return Err(RadixStoreError::CodecCorrupt("p_len>65536".to_owned())); }
            let mut page_payloads = Vec::with_capacity(p_len);
            for _ in 0..p_len { page_payloads.push(self.bytes()?); }
            out.push(BiphasicPagedLayerSnapshot {
                layer_idx,
                page_dtypes,
                page_valid_tokens,
                page_payloads,
            });
        }
        Ok(out)
    }
}

pub fn encode_prefix_snapshot(snap: &PrefixStateSnapshot) -> Result<Vec<u8>, RadixStoreError> {
    if !snap.verify_crc32c() { return Err(RadixStoreError::SnapshotVerificationFailed); }
    let mut out = Vec::with_capacity(256 + snap.token_ids.len() * 4);
    encode_snap_into(snap, &mut out, 0)?;
    Ok(out)
}

fn encode_snap_into(snap: &PrefixStateSnapshot, out: &mut Vec<u8>, depth: u8) -> Result<(), RadixStoreError> {
    if depth > 2 { return Err(RadixStoreError::CodecCorrupt("depth>2".to_owned())); }
    out.extend_from_slice(&snap.model_fingerprint_crc32c.to_le_bytes());
    out.extend_from_slice(&(snap.seq_len as u64).to_le_bytes());
    out.extend_from_slice(&(snap.token_ids.len() as u64).to_le_bytes());
    for &tok in &snap.token_ids { out.extend_from_slice(&tok.to_le_bytes()); }
    out.push(snap.kv_quant_mode as u8);
    push_layer_pairs(out, &snap.gqa_kv_layers);
    push_layer_pairs(out, &snap.gqa_kv_scales);
    push_layer_pairs(out, &snap.gqa_kv_fallback);
    push_biphasic_layers(out, &snap.biphasic_kv_layers);
    push_layer_pairs(out, &snap.deltanet_layers);
    push_bytes(out, &snap.ple_conv_state);
    push_bytes(out, &snap.qsa_k_blocks);
    push_bytes(out, &snap.last_hidden_bytes);
    out.extend_from_slice(&(snap.mtp_seq_pos as u64).to_le_bytes());
    match &snap.mtp_companion {
        None => out.push(0),
        Some(c) => { out.push(1); encode_mtp_into(c, out, depth + 1)?; }
    }
    out.extend_from_slice(&snap.snapshot_crc32c.to_le_bytes());
    Ok(())
}

fn encode_mtp_into(c: &MtpPrefixCompanion, out: &mut Vec<u8>, depth: u8) -> Result<(), RadixStoreError> {
    out.extend_from_slice(&(c.mtp_seq_pos as u64).to_le_bytes());
    match &c.mtp_snapshot {
        None => out.push(0),
        Some(inner) => { out.push(1); encode_snap_into(inner, out, depth)?; }
    }
    Ok(())
}

pub fn encode_mtp_companion(comp: &MtpPrefixCompanion) -> Result<Vec<u8>, RadixStoreError> {
    let mut out = Vec::with_capacity(64);
    encode_mtp_into(comp, &mut out, 1)?;
    Ok(out)
}

pub fn decode_mtp_companion(bytes: &[u8]) -> Result<MtpPrefixCompanion, RadixStoreError> {
    let mut cur = BinCursor { data: bytes, pos: 0 };
    let comp = decode_mtp_from(&mut cur, 1)?;
    if cur.pos != bytes.len() { return Err(RadixStoreError::CodecCorrupt("trailing MTP".to_owned())); }
    Ok(comp)
}

fn decode_mtp_from(cur: &mut BinCursor<'_>, depth: u8) -> Result<MtpPrefixCompanion, RadixStoreError> {
    let mtp_seq_pos = usize::try_from(cur.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("mtp_pos".to_owned()))?;
    let mtp_snapshot = match cur.u8()? {
        0 => None,
        1 => Some(Box::new(decode_snap_from(cur, depth)?)),
        _ => return Err(RadixStoreError::CodecCorrupt("mtp_tag".to_owned())),
    };
    Ok(MtpPrefixCompanion { mtp_seq_pos, mtp_snapshot })
}

pub fn decode_prefix_snapshot(bytes: &[u8]) -> Result<PrefixStateSnapshot, RadixStoreError> {
    let mut cur = BinCursor { data: bytes, pos: 0 };
    let snap = decode_snap_from(&mut cur, 0)?;
    if cur.pos != bytes.len() { return Err(RadixStoreError::CodecCorrupt("trailing snap".to_owned())); }
    if !snap.verify_crc32c() { return Err(RadixStoreError::SnapshotVerificationFailed); }
    Ok(snap)
}

fn decode_snap_from(cur: &mut BinCursor<'_>, depth: u8) -> Result<PrefixStateSnapshot, RadixStoreError> {
    if depth > 2 { return Err(RadixStoreError::CodecCorrupt("depth>2".to_owned())); }
    let model_fingerprint_crc32c = cur.u32()?;
    let seq_len = usize::try_from(cur.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("seq".to_owned()))?;
    let tok_len = usize::try_from(cur.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("toks".to_owned()))?;
    if tok_len != seq_len || tok_len > 1_048_576 { return Err(RadixStoreError::CodecCorrupt("bad toks".to_owned())); }
    let mut token_ids = Vec::with_capacity(tok_len);
    for _ in 0..tok_len { token_ids.push(cur.u32()?); }
    let kv_quant_mode = decode_kv_quant_mode(cur.u8()?)
        .ok_or_else(|| RadixStoreError::CodecCorrupt("kv_mode".to_owned()))?;
    let (gqa_kv_layers, gqa_kv_scales, gqa_kv_fallback) =
        (cur.pairs()?, cur.pairs()?, cur.pairs()?);
    let biphasic_kv_layers = cur.biphasic_layers()?;
    let deltanet_layers = cur.pairs()?;
    let (ple_conv_state, qsa_k_blocks, last_hidden_bytes) = (cur.bytes()?, cur.bytes()?, cur.bytes()?);
    let mtp_seq_pos = usize::try_from(cur.u64()?).map_err(|_| RadixStoreError::CodecCorrupt("mtp_pos".to_owned()))?;
    let mtp_companion = match cur.u8()? {
        0 => None,
        1 => Some(decode_mtp_from(cur, depth + 1)?),
        _ => return Err(RadixStoreError::CodecCorrupt("mtp_comp_tag".to_owned())),
    };
    let snapshot_crc32c = cur.u32()?;
    Ok(PrefixStateSnapshot {
        model_fingerprint_crc32c, token_ids, seq_len, kv_quant_mode, gqa_kv_layers, gqa_kv_scales,
        gqa_kv_fallback, biphasic_kv_layers, deltanet_layers, ple_conv_state, qsa_k_blocks,
        last_hidden_bytes, mtp_seq_pos, mtp_companion, snapshot_crc32c,
    })
}

fn session_id_hash64(session_id: &str) -> u64 {
    let mut b = Vec::with_capacity(8 + session_id.len());
    b.extend_from_slice(b"DHSES001");
    b.extend_from_slice(session_id.as_bytes());
    let d = daehan_contract::sha256(&b);
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

/// Parameters for atomic `.dh_root.bin` or NVMe spillover snapshot persistence.
#[derive(Debug, Clone, Copy)]
pub struct SpillWriteParams<'a> {
    pub session_id: &'a str,
    pub clean_token_len: usize,
    pub last_batch_len: usize,
    pub is_pinned_root: bool,
    pub origin: ProviderOrigin,
    pub taint: TaintLevel,
}

fn write_radix_file_atomic(
    target_path: &Path,
    snap: &PrefixStateSnapshot,
    params: SpillWriteParams<'_>,
    tbw_guard: &mut DailyTbwBudgetGuard,
) -> Result<(SessionPeekHeader, u64), RadixStoreError> {
    let payload = encode_prefix_snapshot(snap)?;
    let payload_crc = authorize_radix_spillover_write(
        params.origin,
        params.taint,
        &payload,
        SESSION_PEEK_HEADER_BYTES,
        tbw_guard,
    )
    .map_err(RadixStoreError::HippocampusGate)?;
    let hdr = SessionPeekHeader::new_sealed(SessionPeekMeta {
        model_fingerprint_crc32c: snap.model_fingerprint_crc32c,
        token_len: snap.token_ids.len() as u64,
        clean_token_len: params.clean_token_len as u64,
        prefix_hash: compute_prefix_hash64(&snap.token_ids),
        state_bytes: payload.len() as u64,
        is_pinned_root: params.is_pinned_root,
        tainted: params.taint != TaintLevel::Clean,
        kv_quant_mode: snap.kv_quant_mode,
        last_batch_len: params.last_batch_len.max(1) as u32,
        payload_crc32c: payload_crc,
        session_id_hash: session_id_hash64(params.session_id),
    });
    if let Some(p) = target_path.parent() {
        fs::create_dir_all(p).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    }
    let tmp = target_path.with_extension("tmp");
    {
        let mut f = File::create(&tmp).map_err(|e| RadixStoreError::Io(e.to_string()))?;
        f.write_all(&hdr.to_bytes_with_crc())
            .and_then(|()| f.write_all(&payload))
            .and_then(|()| f.sync_data())
            .map_err(|e| RadixStoreError::Io(e.to_string()))?;
    }
    fs::rename(&tmp, target_path).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    Ok((hdr, (SESSION_PEEK_HEADER_BYTES + payload.len()) as u64))
}

fn read_radix_file_verified(
    path: &Path, expected_fp: u32, expected_kv_mode: KvQuantMode,
) -> Result<(SessionPeekHeader, PrefixStateSnapshot), RadixStoreError> {
    let hdr = session_peek(path, expected_fp, Some(expected_kv_mode))?;
    let mut f = File::open(path).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    let mut skip = [0u8; SESSION_PEEK_HEADER_BYTES];
    f.read_exact(&mut skip).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    let plen = usize::try_from(hdr.state_bytes).map_err(|_| RadixStoreError::InvalidHeaderField("state_bytes"))?;
    let mut payload = vec![0u8; plen];
    f.read_exact(&mut payload).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    let actual_crc = crc32c(&payload);
    if actual_crc != hdr.payload_crc32c {
        return Err(RadixStoreError::PayloadCrcMismatch { expected: hdr.payload_crc32c, actual: actual_crc });
    }
    let snap = decode_prefix_snapshot(&payload)?;
    if compute_prefix_hash64(&snap.token_ids) != hdr.prefix_hash {
        return Err(RadixStoreError::InvalidHeaderField("prefix_hash_mismatch"));
    }
    Ok((hdr, snap))
}

pub fn save_pinned_root(
    dir: &Path, snap: &PrefixStateSnapshot, clean_token_len: usize, last_batch_len: usize,
    tainted: bool, tbw_guard: &mut DailyTbwBudgetGuard,
) -> Result<(PathBuf, SessionPeekHeader), RadixStoreError> {
    let path = dir.join(DEFAULT_ROOT_CACHE_FILENAME);
    let taint = if tainted { TaintLevel::UntrustedRead } else { TaintLevel::Clean };
    let (hdr, _) = write_radix_file_atomic(
        &path,
        snap,
        SpillWriteParams {
            session_id: "pinned-root",
            clean_token_len,
            last_batch_len,
            is_pinned_root: true,
            origin: ProviderOrigin::LocalAirGapped,
            taint,
        },
        tbw_guard,
    )?;
    Ok((path, hdr))
}

pub fn load_pinned_root(
    dir: &Path, expected_fp: u32, expected_kv_mode: KvQuantMode,
) -> Result<(SessionPeekHeader, PrefixStateSnapshot), RadixStoreError> {
    let (hdr, snap) = read_radix_file_verified(&dir.join(DEFAULT_ROOT_CACHE_FILENAME), expected_fp, expected_kv_mode)?;
    if !hdr.is_pinned_root { return Err(RadixStoreError::InvalidHeaderField("not_pinned_root")); }
    Ok((hdr, snap))
}

#[derive(Debug, Clone)]
struct SpillSlotMeta {
    path: PathBuf,
    session_id: String,
    model_fingerprint_crc32c: u32,
    kv_quant_mode: u8,
    tainted: bool,
    token_ids: Vec<u32>,
    bytes_on_disk: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpillWriteOutcome {
    SkippedShorterAncestor { existing_slot_id: u64 },
    WroteNewSlot { slot_id: u64, path: PathBuf, bytes_written: u64 },
    SupersededInPlace { slot_id: u64, path: PathBuf, superseded_count: usize, bytes_written: u64 },
}

/// Identity-Checked Ancestor-Superseding NVMe Spillover Store (`Tier 1.5 / 3.5`).
#[derive(Debug)]
pub struct NvmeRadixSpilloverStore {
    root_dir: PathBuf,
    next_slot_id: u64,
    slots: BTreeMap<u64, SpillSlotMeta>,
}

impl NvmeRadixSpilloverStore {
    pub fn open(root_dir: PathBuf) -> Result<Self, RadixStoreError> {
        fs::create_dir_all(&root_dir).map_err(|e| RadixStoreError::Io(e.to_string()))?;
        Ok(Self { root_dir, next_slot_id: 1, slots: BTreeMap::new() })
    }

    #[must_use]
    pub fn root_dir(&self) -> &Path { &self.root_dir }
    #[must_use]
    pub fn active_slot_count(&self) -> usize { self.slots.len() }
    #[must_use]
    pub fn total_disk_bytes(&self) -> u64 { self.slots.values().map(|s| s.bytes_on_disk).sum() }

    pub fn spill_snapshot(
        &mut self,
        snap: &PrefixStateSnapshot,
        params: SpillWriteParams<'_>,
        tbw_guard: &mut DailyTbwBudgetGuard,
    ) -> Result<SpillWriteOutcome, RadixStoreError> {
        let tainted = params.taint != TaintLevel::Clean;
        let mut ancestors = Vec::new();
        for (&sid, m) in &self.slots {
            if m.session_id != params.session_id
                || m.model_fingerprint_crc32c != snap.model_fingerprint_crc32c
                || m.kv_quant_mode != snap.kv_quant_mode as u8
                || m.tainted != tainted
            {
                continue;
            }
            if m.token_ids.len() >= snap.token_ids.len() && m.token_ids.starts_with(&snap.token_ids) {
                return Ok(SpillWriteOutcome::SkippedShorterAncestor { existing_slot_id: sid });
            }
            if m.token_ids.len() < snap.token_ids.len() && snap.token_ids.starts_with(&m.token_ids) {
                ancestors.push(sid);
            }
        }
        let (slot_id, target_path, superseded_count) = if let Some(&reuse_id) = ancestors.first() {
            (reuse_id, self.slots[&reuse_id].path.clone(), ancestors.len())
        } else {
            let sid = self.next_slot_id;
            self.next_slot_id = self.next_slot_id.saturating_add(1);
            (sid, self.root_dir.join(format!("spill_{sid:06}.dhrt")), 0)
        };
        let (_, bytes_written) = write_radix_file_atomic(
            &target_path,
            snap,
            SpillWriteParams { is_pinned_root: false, ..params },
            tbw_guard,
        )?;
        for &extra_id in ancestors.iter().skip(1) {
            if let Some(old) = self.slots.remove(&extra_id) { let _ = fs::remove_file(&old.path); }
        }
        self.slots.insert(slot_id, SpillSlotMeta {
            path: target_path.clone(), session_id: params.session_id.to_owned(),
            model_fingerprint_crc32c: snap.model_fingerprint_crc32c,
            kv_quant_mode: snap.kv_quant_mode as u8, tainted, token_ids: snap.token_ids.clone(),
            bytes_on_disk: bytes_written,
        });
        if superseded_count > 0 {
            Ok(SpillWriteOutcome::SupersededInPlace { slot_id, path: target_path, superseded_count, bytes_written })
        } else {
            Ok(SpillWriteOutcome::WroteNewSlot { slot_id, path: target_path, bytes_written })
        }
    }

    pub fn lookup_deepest_matching(
        &self, incoming_tokens: &[u32], live_ram_best_len: usize, expected_fp: u32,
        expected_kv_mode: KvQuantMode, tainted: bool,
    ) -> Result<Option<(SessionPeekHeader, PrefixStateSnapshot)>, RadixStoreError> {
        let best = self.slots.values().filter(|m| {
            m.model_fingerprint_crc32c == expected_fp && m.kv_quant_mode == expected_kv_mode as u8
                && m.tainted == tainted && should_promote_disk_entry(m.token_ids.len(), live_ram_best_len)
                && m.token_ids.len() < incoming_tokens.len() && incoming_tokens.starts_with(&m.token_ids)
        }).max_by_key(|m| m.token_ids.len());
        match best {
            Some(meta) => Ok(Some(read_radix_file_verified(&meta.path, expected_fp, expected_kv_mode)?)),
            None => Ok(None),
        }
    }
}

/// Options controlling `DHHAND01` portable state handoff serialization.
#[derive(Debug, Clone, Default)]
pub struct HandoffExportOptions {
    pub tainted: bool,
    pub source_session_hash: u64,
    pub created_unix_secs: u64,
    pub boundary_deviations_q16: Vec<u32>,
}

/// Fully SHA-256 and `DeltaNetFooterSummary`-verified `DHHAND01` handoff packet.
#[derive(Debug, Clone)]
pub struct DecodedHandoffPacket {
    pub header: HandoffHeader,
    pub deltanet_footers: Vec<DeltaNetFooterSummary>,
    pub snapshot: PrefixStateSnapshot,
    pub envelope_meta: HandoffEnvelopeMeta,
}

/// Summary metadata returned after exporting or inspecting a `DHHAND01` handoff file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandoffFileSummary {
    pub path: PathBuf,
    pub seq_len: usize,
    pub model_fingerprint_crc32c: u32,
    pub kv_quant_mode: KvQuantMode,
    pub cold_kv_bits: u8,
    pub gqa_layer_count: u32,
    pub deltanet_layer_count: u32,
    pub tainted: bool,
    pub bytes_written: u64,
    pub payload_sha256_hex: String,
    pub deltanet_digest_sha256_hex: String,
}

static HANDOFF_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Default confined directory for portable `DHHAND01` handoff files when no explicit
/// `allowed_root` is supplied (`DAEHAN_HANDOFF_DIR` env override, else
/// `$HOME/.local/state/daehan/handoff`, else `<temp_dir>/daehan_handoff`).
#[must_use]
pub fn default_handoff_state_dir() -> PathBuf {
    if let Some(env_dir) = std::env::var_os("DAEHAN_HANDOFF_DIR") {
        if !env_dir.is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".local")
                .join("state")
                .join("daehan")
                .join("handoff");
        }
    }
    std::env::temp_dir().join("daehan_handoff")
}

fn is_forbidden_pseudo_fs_path(path: &Path) -> bool {
    let mut comps = path.components();
    if matches!(comps.next(), Some(Component::RootDir)) {
        if let Some(Component::Normal(first)) = comps.next() {
            if first == "proc" || first == "sys" || first == "dev" {
                return true;
            }
        }
    }
    false
}

fn canonicalize_allowing_missing_tail(path: &Path) -> Result<PathBuf, RadixStoreError> {
    let mut existing = path.to_path_buf();
    let mut tail = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Err(RadixStoreError::ConfinedPathRejected(
                "handoff path has no existing ancestor directory".to_owned(),
            ));
        };
        tail.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            return Err(RadixStoreError::ConfinedPathRejected(
                "handoff path has no existing ancestor directory".to_owned(),
            ));
        };
        if parent.as_os_str().is_empty() {
            existing = PathBuf::from(".");
            break;
        }
        existing = parent.to_path_buf();
    }
    let mut canon = fs::canonicalize(&existing).map_err(|e| {
        RadixStoreError::ConfinedPathRejected(format!("handoff ancestor canonicalize failed: {e}"))
    })?;
    for seg in tail.into_iter().rev() {
        canon.push(seg);
    }
    Ok(canon)
}

/// Validate a handoff file path against traversal (`..`), NUL bytes, special OS pseudo-FS
/// prefixes (including `//proc`, `//sys`, `//dev` and symlinks into them), and strict root
/// confinement. When `allowed_root` is `None`, paths are confined to [`default_handoff_state_dir`]
/// so arbitrary absolute filesystem paths (e.g. `//etc/passwd`) are never accepted unconstrained.
pub fn validate_confined_handoff_path(
    raw: &Path,
    allowed_root: Option<&Path>,
) -> Result<PathBuf, RadixStoreError> {
    let raw_str = raw.to_str().ok_or_else(|| {
        RadixStoreError::ConfinedPathRejected("handoff path must be valid UTF-8".to_owned())
    })?;
    let trimmed = raw_str.trim();
    if trimmed.is_empty() {
        return Err(RadixStoreError::ConfinedPathRejected(
            "handoff path must not be empty".to_owned(),
        ));
    }
    if trimmed.bytes().any(|b| b == 0) {
        return Err(RadixStoreError::ConfinedPathRejected(
            "handoff path contains forbidden NUL byte".to_owned(),
        ));
    }
    let clean = Path::new(trimmed);
    for comp in clean.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(RadixStoreError::ConfinedPathRejected(
                "handoff path traversal '..' is forbidden".to_owned(),
            ));
        }
    }
    if is_forbidden_pseudo_fs_path(clean) {
        return Err(RadixStoreError::ConfinedPathRejected(
            "special OS device/proc/sys paths are forbidden for handoff".to_owned(),
        ));
    }

    let canon_root = if let Some(root) = allowed_root {
        fs::canonicalize(root).map_err(|e| {
            RadixStoreError::ConfinedPathRejected(format!("allowed_root canonicalize failed: {e}"))
        })?
    } else {
        canonicalize_allowing_missing_tail(&default_handoff_state_dir())?
    };

    let candidate = if clean.is_absolute() {
        clean.to_path_buf()
    } else {
        canon_root.join(clean)
    };
    let parent = candidate.parent().ok_or_else(|| {
        RadixStoreError::ConfinedPathRejected("handoff path missing parent directory".to_owned())
    })?;
    let file_name = candidate.file_name().ok_or_else(|| {
        RadixStoreError::ConfinedPathRejected("handoff path missing file name".to_owned())
    })?;
    let canon_target = if candidate.symlink_metadata().is_ok() {
        fs::canonicalize(&candidate).map_err(|e| {
            RadixStoreError::ConfinedPathRejected(format!("handoff target canonicalize failed: {e}"))
        })?
    } else {
        let canon_parent = canonicalize_allowing_missing_tail(parent)?;
        canon_parent.join(file_name)
    };
    if is_forbidden_pseudo_fs_path(&canon_target) {
        return Err(RadixStoreError::ConfinedPathRejected(
            "canonical handoff path resolves into forbidden OS pseudo-FS".to_owned(),
        ));
    }
    if !canon_target.starts_with(&canon_root) || canon_target == canon_root {
        return Err(RadixStoreError::ConfinedPathRejected(
            "handoff path escapes confined workspace/state root".to_owned(),
        ));
    }
    Ok(canon_target)
}

/// Encode a [`PrefixStateSnapshot`] (KV + biphasic pages + `30L` DeltaNet + PLE/QSA/MTP) into
/// a SHA-256 and `DeltaNetFooterSummary`-sealed `DHHAND01` wire packet.
pub fn encode_handoff_packet(
    snap: &PrefixStateSnapshot,
    opts: &HandoffExportOptions,
) -> Result<(HandoffHeader, Vec<u8>), RadixStoreError> {
    if snap.seq_len == 0 || snap.seq_len != snap.token_ids.len() {
        return Err(RadixStoreError::SnapshotVerificationFailed);
    }
    let payload = encode_prefix_snapshot(snap)?;
    let mut flags = 0u32;
    if opts.tainted {
        flags |= HANDOFF_FLAG_TAINTED;
    }
    if snap.mtp_companion.is_some() || snap.mtp_seq_pos > 0 {
        flags |= HANDOFF_FLAG_HAS_MTP;
    }
    if !snap.ple_conv_state.is_empty() {
        flags |= HANDOFF_FLAG_HAS_PLE;
    }
    if !snap.qsa_k_blocks.is_empty() {
        flags |= HANDOFF_FLAG_HAS_QSA;
    }
    if snap.kv_quant_mode.is_biphasic() {
        flags |= HANDOFF_FLAG_BIPHASIC_KV;
    } else if !snap.biphasic_kv_layers.is_empty() {
        return Err(RadixStoreError::InvalidHeaderField("flags_biphasic_kv"));
    }

    let mut footers = Vec::with_capacity(snap.deltanet_layers.len());
    for (idx, (layer_idx, conv_bytes, state_bytes)) in snap.deltanet_layers.iter().enumerate() {
        let boundary_dev = opts.boundary_deviations_q16.get(idx).copied().unwrap_or(0);
        footers.push(build_deltanet_footer(
            snap.seq_len as u64,
            u32::from(*layer_idx),
            true,
            conv_bytes,
            state_bytes,
            boundary_dev,
        ));
    }
    let gqa_layers = u32::try_from(snap.gqa_kv_layers.len())
        .map_err(|_| RadixStoreError::InvalidHeaderField("gqa_layer_count"))?;
    assemble_handoff_packet(
        flags,
        snap.model_fingerprint_crc32c,
        snap.kv_quant_mode,
        snap.seq_len as u64,
        gqa_layers,
        &footers,
        &payload,
        opts.source_session_hash,
        opts.created_unix_secs,
    )
    .map_err(RadixStoreError::HandoffFormat)
}

/// Fail-closed decode and SHA-256 verification of a `DHHAND01` wire packet BEFORE returning state.
pub fn decode_handoff_packet(
    packet: &[u8],
    expected_fp: Option<u32>,
    pinned_kv: Option<KvQuantMode>,
) -> Result<DecodedHandoffPacket, RadixStoreError> {
    let (header, deltanet_footers, payload) =
        validate_handoff_packet_envelope(packet, expected_fp)
            .map_err(RadixStoreError::HandoffFormat)?;
    let hdr_kv = header
        .kv_quant_mode_enum()
        .ok_or(RadixStoreError::InvalidHeaderField("kv_quant_mode"))?;
    if let Some(pinned) = pinned_kv {
        if hdr_kv != pinned {
            return Err(RadixStoreError::KvQuantModeMismatch {
                expected: pinned as u8,
                actual: header.kv_quant_mode,
            });
        }
    }

    let snapshot = decode_prefix_snapshot(payload)?;
    if snapshot.model_fingerprint_crc32c != header.model_fingerprint_crc32c {
        return Err(RadixStoreError::FingerprintMismatch {
            expected: header.model_fingerprint_crc32c,
            actual: snapshot.model_fingerprint_crc32c,
        });
    }
    if snapshot.seq_len as u64 != header.seq_len {
        return Err(RadixStoreError::InvalidHeaderField("seq_len_mismatch"));
    }
    if snapshot.kv_quant_mode as u8 != header.kv_quant_mode {
        return Err(RadixStoreError::KvQuantModeMismatch {
            expected: header.kv_quant_mode,
            actual: snapshot.kv_quant_mode as u8,
        });
    }
    if snapshot.gqa_kv_layers.len() != header.gqa_layer_count as usize {
        return Err(RadixStoreError::InvalidHeaderField("gqa_layer_count_mismatch"));
    }
    let payload_has_mtp = snapshot.mtp_companion.is_some() || snapshot.mtp_seq_pos > 0;
    if header.has_mtp() != payload_has_mtp {
        return Err(RadixStoreError::InvalidHeaderField("flags_has_mtp"));
    }
    if header.has_ple() != !snapshot.ple_conv_state.is_empty() {
        return Err(RadixStoreError::InvalidHeaderField("flags_has_ple"));
    }
    if header.has_qsa() != !snapshot.qsa_k_blocks.is_empty() {
        return Err(RadixStoreError::InvalidHeaderField("flags_has_qsa"));
    }
    if header.is_biphasic_kv() != snapshot.kv_quant_mode.is_biphasic() {
        return Err(RadixStoreError::InvalidHeaderField("flags_biphasic_kv"));
    }
    if !snapshot.kv_quant_mode.is_biphasic() && !snapshot.biphasic_kv_layers.is_empty() {
        return Err(RadixStoreError::InvalidHeaderField("biphasic_kv_layers_unexpected"));
    }

    verify_deltanet_layers_against_footers(&header, &deltanet_footers, &snapshot.deltanet_layers)
        .map_err(RadixStoreError::HandoffFormat)?;

    let token_prefix_hash = compute_handoff_token_prefix_hash(&snapshot.token_ids);
    let envelope_meta = HandoffEnvelopeMeta::from_header(&header, token_prefix_hash)
        .ok_or(RadixStoreError::InvalidHeaderField("envelope_meta"))?;
    verify_handoff_envelope_meta(
        &envelope_meta,
        header.model_fingerprint_crc32c,
        pinned_kv,
        false,
    )
    .map_err(|e| RadixStoreError::CodecCorrupt(e.to_string()))?;

    Ok(DecodedHandoffPacket {
        header,
        deltanet_footers,
        snapshot,
        envelope_meta,
    })
}

fn unique_handoff_tmp_suffix() -> String {
    let seq = HANDOFF_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut seed = [0u8; 28];
    seed[0..4].copy_from_slice(&pid.to_le_bytes());
    seed[4..12].copy_from_slice(&seq.to_le_bytes());
    seed[12..28].copy_from_slice(&nanos.to_le_bytes());
    let digest = daehan_contract::sha256(&seed);
    to_hex_lower(&digest[..8])
}

#[cfg(unix)]
fn open_readonly_nonblock(path: &Path) -> std::io::Result<File> {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    const O_NONBLOCK: i32 = 0x0004;
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd"
    )))]
    const O_NONBLOCK: i32 = 0x0800;
    OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(path)
}

#[cfg(not(unix))]
fn open_readonly_nonblock(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

fn create_dir_all_restricted(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
    }
}

/// Atomically serialize and fsync a `DHHAND01` handoff packet to `path` confined to
/// `allowed_root` (or [`default_handoff_state_dir`] when `None`). Refuses to overwrite existing
/// non-`DHHAND01` files or symlinks, and creates temp files with `create_new` + `0o600` + random suffix.
pub fn write_handoff_packet_atomic_confined(
    path: &Path,
    allowed_root: Option<&Path>,
    snap: &PrefixStateSnapshot,
    opts: &HandoffExportOptions,
) -> Result<HandoffFileSummary, RadixStoreError> {
    let confined = validate_confined_handoff_path(path, allowed_root)?;
    if let Ok(existing_meta) = fs::symlink_metadata(&confined) {
        if existing_meta.file_type().is_symlink() || !existing_meta.is_file() {
            return Err(RadixStoreError::ConfinedPathRejected(
                "refusing to overwrite symlink or non-regular file".to_owned(),
            ));
        }
        let mut existing =
            open_readonly_nonblock(&confined).map_err(|e| RadixStoreError::Io(e.to_string()))?;
        let mut magic = [0u8; 8];
        if existing.read_exact(&mut magic).is_err() || magic != HANDOFF_MAGIC {
            return Err(RadixStoreError::ConfinedPathRejected(
                "refusing to overwrite existing non-DHHAND01 file".to_owned(),
            ));
        }
    }

    let (hdr, packet) = encode_handoff_packet(snap, opts)?;
    if let Some(parent) = confined.parent().filter(|p| !p.as_os_str().is_empty()) {
        if allowed_root.is_none() {
            create_dir_all_restricted(parent).map_err(|e| RadixStoreError::Io(e.to_string()))?;
        } else {
            fs::create_dir_all(parent).map_err(|e| RadixStoreError::Io(e.to_string()))?;
        }
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        confined
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("handoff"),
        unique_handoff_tmp_suffix()
    );
    let tmp_path = match confined.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    let mut open_opts = OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    open_opts.mode(0o600);
    let mut f = open_opts
        .open(&tmp_path)
        .map_err(|e| RadixStoreError::Io(e.to_string()))?;
    if let Err(e) = f.write_all(&packet).and_then(|()| f.sync_data()) {
        drop(f);
        let _ = fs::remove_file(&tmp_path);
        return Err(RadixStoreError::Io(e.to_string()));
    }
    drop(f);
    fs::rename(&tmp_path, &confined).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        RadixStoreError::Io(e.to_string())
    })?;
    let kv_mode = hdr.kv_quant_mode_enum().unwrap_or(snap.kv_quant_mode);
    Ok(HandoffFileSummary {
        path: confined,
        seq_len: snap.seq_len,
        model_fingerprint_crc32c: hdr.model_fingerprint_crc32c,
        kv_quant_mode: kv_mode,
        cold_kv_bits: hdr.cold_kv_bits,
        gqa_layer_count: hdr.gqa_layer_count,
        deltanet_layer_count: hdr.deltanet_layer_count,
        tainted: hdr.is_tainted(),
        bytes_written: packet.len() as u64,
        payload_sha256_hex: to_hex_lower(&hdr.payload_sha256),
        deltanet_digest_sha256_hex: to_hex_lower(&hdr.deltanet_digest_sha256),
    })
}

/// Atomically serialize and fsync a `DHHAND01` handoff packet to `path` confined to
/// [`default_handoff_state_dir`].
pub fn write_handoff_packet_atomic(
    path: &Path,
    snap: &PrefixStateSnapshot,
    opts: &HandoffExportOptions,
) -> Result<HandoffFileSummary, RadixStoreError> {
    write_handoff_packet_atomic_confined(path, None, snap, opts)
}

/// Bounded TOCTOU-safe read and fail-closed SHA-256 verification of a `DHHAND01` handoff packet
/// confined to `allowed_root` (or [`default_handoff_state_dir`] when `None`).
pub fn read_handoff_packet_verified_confined(
    path: &Path,
    allowed_root: Option<&Path>,
    expected_fp: Option<u32>,
    pinned_kv: Option<KvQuantMode>,
) -> Result<DecodedHandoffPacket, RadixStoreError> {
    let confined = validate_confined_handoff_path(path, allowed_root)?;
    let f = open_readonly_nonblock(&confined).map_err(|e| RadixStoreError::Io(e.to_string()))?;
    let meta = f.metadata().map_err(|e| RadixStoreError::Io(e.to_string()))?;
    if !meta.is_file() {
        return Err(RadixStoreError::ConfinedPathRejected(
            "handoff source path must be a regular file".to_owned(),
        ));
    }
    let max_file_bytes = (HANDOFF_HEADER_BYTES as u64)
        + u64::from(HANDOFF_MAX_DELTANET_LAYERS) * (DELTANET_FOOTER_SIZE as u64)
        + HANDOFF_MAX_PAYLOAD_BYTES;
    if meta.len() < HANDOFF_HEADER_BYTES as u64 || meta.len() > max_file_bytes {
        return Err(RadixStoreError::FileLengthMismatch {
            expected: max_file_bytes.min(meta.len().max(HANDOFF_HEADER_BYTES as u64)),
            actual: meta.len(),
        });
    }
    let mut bytes = Vec::with_capacity((meta.len() as usize).min(16 * 1024 * 1024));
    f.take(max_file_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| RadixStoreError::Io(e.to_string()))?;
    if (bytes.len() as u64) < HANDOFF_HEADER_BYTES as u64 || (bytes.len() as u64) > max_file_bytes {
        return Err(RadixStoreError::FileLengthMismatch {
            expected: max_file_bytes,
            actual: bytes.len() as u64,
        });
    }
    decode_handoff_packet(&bytes, expected_fp, pinned_kv)
}

/// Bounded TOCTOU-safe read and fail-closed SHA-256 verification of a `DHHAND01` handoff packet
/// confined to [`default_handoff_state_dir`].
pub fn read_handoff_packet_verified(
    path: &Path,
    expected_fp: Option<u32>,
    pinned_kv: Option<KvQuantMode>,
) -> Result<DecodedHandoffPacket, RadixStoreError> {
    read_handoff_packet_verified_confined(path, None, expected_fp, pinned_kv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snapshot(fp: u32, tokens: Vec<u32>) -> PrefixStateSnapshot {
        let mut s = PrefixStateSnapshot {
            model_fingerprint_crc32c: fp, seq_len: tokens.len(), token_ids: tokens,
            kv_quant_mode: KvQuantMode::RhtInt8, gqa_kv_layers: vec![(0, vec![1, 2], vec![3, 4])],
            gqa_kv_scales: vec![], gqa_kv_fallback: vec![], biphasic_kv_layers: vec![], deltanet_layers: vec![(1, vec![5], vec![6])],
            ple_conv_state: vec![], qsa_k_blocks: vec![], last_hidden_bytes: vec![0u8; 16],
            mtp_seq_pos: 0, mtp_companion: None, snapshot_crc32c: 0,
        };
        s.snapshot_crc32c = s.compute_crc32c();
        s
    }

    #[test]
    fn session_peek_1kb_validates_and_rejects_mismatch_or_corruption() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().and_then(|p| p.parent())
            .expect("root").join("target").join("test_tmp").join(format!("radix_peek_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let snap = dummy_snapshot(0xDEAD_BEEF, vec![10, 20, 30, 40]);
        let mut tbw = DailyTbwBudgetGuard::default();
        let (path, hdr) = save_pinned_root(&dir, &snap, 4, 2, false, &mut tbw).expect("save");
        assert_eq!(session_peek(&path, 0xDEAD_BEEF, Some(KvQuantMode::RhtInt8)).expect("ok"), hdr);
        assert!(matches!(session_peek(&path, 0x1111_2222, Some(KvQuantMode::RhtInt8)), Err(RadixStoreError::FingerprintMismatch { .. })));
        let mut raw = fs::read(&path).expect("read");
        raw[20] ^= 0xFF;
        fs::write(&path, &raw).expect("corrupt");
        assert!(matches!(session_peek(&path, 0xDEAD_BEEF, Some(KvQuantMode::RhtInt8)), Err(RadixStoreError::HeaderCrcMismatch { .. })));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvme_ancestor_superseding_spillover_respects_live_ram() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().and_then(|p| p.parent())
            .expect("root").join("target").join("test_tmp").join(format!("radix_spill_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut store = NvmeRadixSpilloverStore::open(dir.clone()).expect("open");
        let mut tbw = DailyTbwBudgetGuard::default();
        let mut toks = Vec::new();
        for t in 1..=8u32 {
            toks.extend_from_slice(&[t * 10, t * 10 + 1, t * 10 + 2]);
            let snap = dummy_snapshot(0xCAFE_BABE, toks.clone());
            let out = store.spill_snapshot(&snap, SpillWriteParams {
                session_id: "s1", clean_token_len: toks.len(), last_batch_len: 1,
                is_pinned_root: false, origin: ProviderOrigin::LocalAirGapped, taint: TaintLevel::Clean,
            }, &mut tbw).expect("spill");
            if t > 1 { assert!(matches!(out, SpillWriteOutcome::SupersededInPlace { superseded_count: 1, .. })); }
        }
        assert_eq!(store.active_slot_count(), 1);
        let mut inc = toks.clone();
        inc.push(901);
        assert!(store.lookup_deepest_matching(&inc, 10, 0xCAFE_BABE, KvQuantMode::RhtInt8, false).expect("ok").is_some());
        assert!(store.lookup_deepest_matching(&inc, toks.len(), 0xCAFE_BABE, KvQuantMode::RhtInt8, false).expect("ok").is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
