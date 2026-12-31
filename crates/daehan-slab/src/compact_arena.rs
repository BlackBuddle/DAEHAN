// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Lossless dead-hidden-unit pruned `CompactExpertRecord` (`b"DHCE0002"`, `X07`) and direct
//! zero-expansion [`CompactExpertArena`] (`100%` safe Rust, `0` external crates).
//!
//! Dead hidden units (all-zero `W_gate` row, all-zero `W_up` row, or all-zero `W_down` column)
//! are pruned losslessly and unique per-unit `f16` scales are deduplicated into a compact scale
//! palette, preserving bit-exact `0-ULP` `Q24.40` output without expanding back to raw layout.

use core::fmt;

use daehan_contract::{crc32c, TensorLayoutTag};
use daehan_core::{q24_40_to_f32, vq165_swiglu_elem_f32};

use crate::simd_q4::{decode_f16_mant_exp, q24_40_term_from_int_dot, F16_ONE_BITS};

pub const COMPACT_EXPERT_MAGIC: [u8; 8] = *b"DHCE0002";
pub const COMPACT_EXPERT_VERSION: u16 = 2;
pub const COMPACT_EXPERT_HEADER_SIZE: usize = 64;
pub const COMPACT_FLAG_SCALE_IDX_U16: u8 = 0x01;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompactArenaError {
    InvalidDimensions { hidden_dim: usize, intermediate_dim: usize },
    BufferLengthMismatch { field: &'static str, expected: usize, actual: usize },
    TruncatedHeader { actual: usize },
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u16),
    InvalidLayoutTag(u8),
    InvalidFlags(u8),
    HeaderCrcMismatch { expected: u32, actual: u32 },
    PayloadCrcMismatch { expected: u32, actual: u32 },
    InvalidSectionLayout(&'static str),
    UnsortedOrOutOfRangeUnitId { index: usize, unit_id: u32, intermediate_dim: u32 },
    InvalidScaleIndex { index: usize, scale_idx: u16, palette_len: u32 },
    PaletteOverflow { count: usize },
    ArenaRecordNotFound { layer_idx: usize, expert_id: u32 },
}

impl fmt::Display for CompactArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CompactArenaError::{self:?}")
    }
}
impl std::error::Error for CompactArenaError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactExpertHeader {
    pub version: u16,
    pub layout_tag: u8,
    pub flags: u8,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub live_units: u32,
    pub palette_len: u32,
    pub unit_ids_offset: u32,
    pub palette_offset: u32,
    pub scale_indices_offset: u32,
    pub gate_weights_offset: u32,
    pub up_weights_offset: u32,
    pub down_weights_offset: u32,
    pub total_bytes: u32,
    pub payload_crc32c: u32,
    pub header_crc32c: u32,
}

impl CompactExpertHeader {
    #[inline]
    #[must_use]
    pub const fn uses_u16_scale_indices(&self) -> bool {
        (self.flags & COMPACT_FLAG_SCALE_IDX_U16) != 0
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; COMPACT_EXPERT_HEADER_SIZE] {
        let mut buf = [0u8; COMPACT_EXPERT_HEADER_SIZE];
        buf[0..8].copy_from_slice(&COMPACT_EXPERT_MAGIC);
        buf[8..10].copy_from_slice(&self.version.to_le_bytes());
        (buf[10], buf[11]) = (self.layout_tag, self.flags);
        let fields = [
            self.hidden_dim, self.intermediate_dim, self.live_units, self.palette_len,
            self.unit_ids_offset, self.palette_offset, self.scale_indices_offset,
            self.gate_weights_offset, self.up_weights_offset, self.down_weights_offset,
            self.total_bytes, self.payload_crc32c,
        ];
        for (i, v) in fields.iter().enumerate() {
            buf[12 + i * 4..16 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let hcrc = crc32c(&buf[0..60]);
        buf[60..64].copy_from_slice(&hcrc.to_le_bytes());
        buf
    }

    pub fn from_le_bytes(buf: &[u8; COMPACT_EXPERT_HEADER_SIZE]) -> Result<Self, CompactArenaError> {
        let magic: [u8; 8] = buf[0..8].try_into().unwrap();
        if magic != COMPACT_EXPERT_MAGIC {
            return Err(CompactArenaError::InvalidMagic(magic));
        }
        let stored_hdr_crc = u32::from_le_bytes(buf[60..64].try_into().unwrap());
        let calc_hdr_crc = crc32c(&buf[0..60]);
        if stored_hdr_crc != calc_hdr_crc {
            return Err(CompactArenaError::HeaderCrcMismatch { expected: stored_hdr_crc, actual: calc_hdr_crc });
        }
        let version = u16::from_le_bytes(buf[8..10].try_into().unwrap());
        if version != COMPACT_EXPERT_VERSION {
            return Err(CompactArenaError::UnsupportedVersion(version));
        }
        if buf[10] != TensorLayoutTag::CompactExpertV2.as_u8() {
            return Err(CompactArenaError::InvalidLayoutTag(buf[10]));
        }
        if (buf[11] & !COMPACT_FLAG_SCALE_IDX_U16) != 0 {
            return Err(CompactArenaError::InvalidFlags(buf[11]));
        }
        let u32_at = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        Ok(Self {
            version,
            layout_tag: buf[10],
            flags: buf[11],
            hidden_dim: u32_at(12),
            intermediate_dim: u32_at(16),
            live_units: u32_at(20),
            palette_len: u32_at(24),
            unit_ids_offset: u32_at(28),
            palette_offset: u32_at(32),
            scale_indices_offset: u32_at(36),
            gate_weights_offset: u32_at(40),
            up_weights_offset: u32_at(44),
            down_weights_offset: u32_at(48),
            total_bytes: u32_at(52),
            payload_crc32c: u32_at(56),
            header_crc32c: stored_hdr_crc,
        })
    }
}

/// Unpruned per-unit `i8` SwiGLU expert view (`gate[I×H]`, `up[I×H]`, `down_cols[I×H]`).
#[derive(Debug, Clone, Copy)]
pub struct RawI8ExpertView<'a> {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub gate_rows: &'a [i8],
    pub gate_scales_f16: &'a [u16],
    pub up_rows: &'a [i8],
    pub up_scales_f16: &'a [u16],
    pub down_cols: &'a [i8],
    pub down_col_scales_f16: &'a [u16],
}

impl<'a> RawI8ExpertView<'a> {
    #[must_use]
    pub const fn raw_byte_size(&self) -> usize {
        3 * self.intermediate_dim * self.hidden_dim + 3 * self.intermediate_dim * 2
    }

    pub fn validate_shapes(&self) -> Result<(), CompactArenaError> {
        if self.hidden_dim == 0 || self.intermediate_dim == 0 {
            return Err(CompactArenaError::InvalidDimensions {
                hidden_dim: self.hidden_dim,
                intermediate_dim: self.intermediate_dim,
            });
        }
        let w_len = self
            .intermediate_dim
            .checked_mul(self.hidden_dim)
            .ok_or(CompactArenaError::InvalidSectionLayout("raw weight length overflow"))?;
        for (field, len) in [
            ("gate_rows", self.gate_rows.len()),
            ("up_rows", self.up_rows.len()),
            ("down_cols", self.down_cols.len()),
        ] {
            if len != w_len {
                return Err(CompactArenaError::BufferLengthMismatch { field, expected: w_len, actual: len });
            }
        }
        for (field, len) in [
            ("gate_scales_f16", self.gate_scales_f16.len()),
            ("up_scales_f16", self.up_scales_f16.len()),
            ("down_col_scales_f16", self.down_col_scales_f16.len()),
        ] {
            if len != self.intermediate_dim {
                return Err(CompactArenaError::BufferLengthMismatch {
                    field, expected: self.intermediate_dim, actual: len,
                });
            }
        }
        Ok(())
    }
}

#[inline]
fn f16_is_zero_or_nonfinite(bits: u16) -> bool {
    decode_f16_mant_exp(bits).map_or(true, |(m, _)| m == 0)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactExpertRecord {
    header: CompactExpertHeader,
    bytes: Vec<u8>,
}

impl CompactExpertRecord {
    pub fn pack_from_raw(raw: &RawI8ExpertView<'_>) -> Result<Self, CompactArenaError> {
        let bytes = pack_compact_expert_record(raw)?;
        let header = validate_compact_expert_record(&bytes)?;
        Ok(Self { header, bytes })
    }
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CompactArenaError> {
        let header = validate_compact_expert_record(&bytes)?;
        Ok(Self { header, bytes })
    }
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &CompactExpertHeader { &self.header }
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] { &self.bytes }
    #[must_use]
    pub fn compression_ratio(&self, raw_bytes: usize) -> f64 {
        if self.bytes.is_empty() { 0.0 } else { raw_bytes as f64 / self.bytes.len() as f64 }
    }
    pub fn eval_into(&self, act_i8: &[i8], act_scale: f32, out_f32: &mut [f32]) -> Result<(), CompactArenaError> {
        eval_compact_expert_record_into(&self.bytes, act_i8, act_scale, out_f32)
    }
}

/// Pack a [`RawI8ExpertView`] into canonical `DHCE0002` bytes by pruning dead hidden units and
/// palette-encoding unique per-unit `f16` scales.
pub fn pack_compact_expert_record(raw: &RawI8ExpertView<'_>) -> Result<Vec<u8>, CompactArenaError> {
    raw.validate_shapes()?;
    let (h, i_dim) = (raw.hidden_dim, raw.intermediate_dim);
    let mut live_ids: Vec<u32> = Vec::with_capacity(i_dim);
    let mut palette: Vec<u16> = Vec::new();
    let mut scale_triples: Vec<[u16; 3]> = Vec::with_capacity(i_dim);

    let intern = |pal: &mut Vec<u16>, bits: u16| -> Result<u16, CompactArenaError> {
        if let Some(pos) = pal.iter().position(|&b| b == bits) {
            return Ok(pos as u16);
        }
        if pal.len() > usize::from(u16::MAX) {
            return Err(CompactArenaError::PaletteOverflow { count: pal.len() + 1 });
        }
        pal.push(bits);
        Ok((pal.len() - 1) as u16)
    };

    for u in 0..i_dim {
        let g_row = &raw.gate_rows[u * h..(u + 1) * h];
        let u_row = &raw.up_rows[u * h..(u + 1) * h];
        let d_col = &raw.down_cols[u * h..(u + 1) * h];
        if f16_is_zero_or_nonfinite(raw.gate_scales_f16[u]) || g_row.iter().all(|&w| w == 0)
            || f16_is_zero_or_nonfinite(raw.up_scales_f16[u]) || u_row.iter().all(|&w| w == 0)
            || f16_is_zero_or_nonfinite(raw.down_col_scales_f16[u]) || d_col.iter().all(|&w| w == 0)
        {
            continue;
        }
        let gs = intern(&mut palette, raw.gate_scales_f16[u])?;
        let us = intern(&mut palette, raw.up_scales_f16[u])?;
        let ds = intern(&mut palette, raw.down_col_scales_f16[u])?;
        live_ids.push(u as u32);
        scale_triples.push([gs, us, ds]);
    }

    let live = live_ids.len();
    let use_u16 = palette.len() > 256;
    let flags = if use_u16 { COMPACT_FLAG_SCALE_IDX_U16 } else { 0 };
    let idx_bytes = if use_u16 { 2usize } else { 1usize };

    let uid_off = COMPACT_EXPERT_HEADER_SIZE;
    let pal_off = uid_off + live * 4;
    let sidx_off = pal_off + palette.len() * 2;
    let w_len = live.checked_mul(h).ok_or(CompactArenaError::InvalidSectionLayout("w_len overflow"))?;
    let gate_off = sidx_off + live * 3 * idx_bytes;
    let up_off = gate_off.checked_add(w_len).ok_or(CompactArenaError::InvalidSectionLayout("up_off overflow"))?;
    let down_off = up_off.checked_add(w_len).ok_or(CompactArenaError::InvalidSectionLayout("down_off overflow"))?;
    let total_bytes = down_off.checked_add(w_len).ok_or(CompactArenaError::InvalidSectionLayout("total overflow"))?;
    let total_u32 = u32::try_from(total_bytes)
        .map_err(|_| CompactArenaError::InvalidSectionLayout("total_bytes > u32::MAX"))?;

    let mut buf = vec![0u8; total_bytes];
    for (k, &uid) in live_ids.iter().enumerate() {
        buf[uid_off + k * 4..uid_off + k * 4 + 4].copy_from_slice(&uid.to_le_bytes());
    }
    for (p, &bits) in palette.iter().enumerate() {
        buf[pal_off + p * 2..pal_off + p * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    for (k, &[gs, us, ds]) in scale_triples.iter().enumerate() {
        let off = sidx_off + k * 3 * idx_bytes;
        if use_u16 {
            buf[off..off + 2].copy_from_slice(&gs.to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&us.to_le_bytes());
            buf[off + 4..off + 6].copy_from_slice(&ds.to_le_bytes());
        } else {
            (buf[off], buf[off + 1], buf[off + 2]) = (gs as u8, us as u8, ds as u8);
        }
    }
    for (k, &uid) in live_ids.iter().enumerate() {
        let u = uid as usize;
        for j in 0..h {
            buf[gate_off + k * h + j] = raw.gate_rows[u * h + j] as u8;
            buf[up_off + k * h + j] = raw.up_rows[u * h + j] as u8;
            buf[down_off + k * h + j] = raw.down_cols[u * h + j] as u8;
        }
    }

    let hdr = CompactExpertHeader {
        version: COMPACT_EXPERT_VERSION,
        layout_tag: TensorLayoutTag::CompactExpertV2.as_u8(),
        flags,
        hidden_dim: h as u32,
        intermediate_dim: i_dim as u32,
        live_units: live as u32,
        palette_len: palette.len() as u32,
        unit_ids_offset: uid_off as u32,
        palette_offset: pal_off as u32,
        scale_indices_offset: sidx_off as u32,
        gate_weights_offset: gate_off as u32,
        up_weights_offset: up_off as u32,
        down_weights_offset: down_off as u32,
        total_bytes: total_u32,
        payload_crc32c: crc32c(&buf[COMPACT_EXPERT_HEADER_SIZE..]),
        header_crc32c: 0,
    };
    buf[..COMPACT_EXPERT_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());
    Ok(buf)
}

/// Fail-closed `O(n)` structural + CRC32C validator for `DHCE0002` compact expert bytes.
pub fn validate_compact_expert_record(bytes: &[u8]) -> Result<CompactExpertHeader, CompactArenaError> {
    if bytes.len() < COMPACT_EXPERT_HEADER_SIZE {
        return Err(CompactArenaError::TruncatedHeader { actual: bytes.len() });
    }
    let hdr = CompactExpertHeader::from_le_bytes(bytes[..COMPACT_EXPERT_HEADER_SIZE].try_into().unwrap())?;
    if hdr.total_bytes as usize != bytes.len() {
        return Err(CompactArenaError::InvalidSectionLayout("total_bytes != slice len"));
    }
    let (h, i_dim, live, pal_len) = (
        hdr.hidden_dim as usize, hdr.intermediate_dim as usize,
        hdr.live_units as usize, hdr.palette_len as usize,
    );
    if h == 0 || i_dim == 0 {
        return Err(CompactArenaError::InvalidDimensions { hidden_dim: h, intermediate_dim: i_dim });
    }
    if live > i_dim {
        return Err(CompactArenaError::InvalidSectionLayout("live_units > intermediate_dim"));
    }
    if !hdr.uses_u16_scale_indices() && pal_len > 256 {
        return Err(CompactArenaError::InvalidSectionLayout("palette_len > 256 with u8 indices"));
    }
    let idx_bytes = if hdr.uses_u16_scale_indices() { 2usize } else { 1usize };
    let w_len = live.checked_mul(h).ok_or(CompactArenaError::InvalidSectionLayout("w_len overflow"))?;
    let sections = [
        (hdr.unit_ids_offset as usize, live.checked_mul(4)),
        (hdr.palette_offset as usize, pal_len.checked_mul(2)),
        (hdr.scale_indices_offset as usize, live.checked_mul(3).and_then(|v| v.checked_mul(idx_bytes))),
        (hdr.gate_weights_offset as usize, Some(w_len)),
        (hdr.up_weights_offset as usize, Some(w_len)),
        (hdr.down_weights_offset as usize, Some(w_len)),
    ];
    let mut cursor = COMPACT_EXPERT_HEADER_SIZE;
    for &(off, len_opt) in &sections {
        let len = len_opt.ok_or(CompactArenaError::InvalidSectionLayout("section len overflow"))?;
        let end = off.checked_add(len).ok_or(CompactArenaError::InvalidSectionLayout("section end overflow"))?;
        if off < cursor || end > bytes.len() {
            return Err(CompactArenaError::InvalidSectionLayout("corrupt or overlapping section offset"));
        }
        cursor = end;
    }

    let calc_crc = crc32c(&bytes[COMPACT_EXPERT_HEADER_SIZE..]);
    if calc_crc != hdr.payload_crc32c {
        return Err(CompactArenaError::PayloadCrcMismatch { expected: hdr.payload_crc32c, actual: calc_crc });
    }

    let uid_off = hdr.unit_ids_offset as usize;
    let mut prev_uid: Option<u32> = None;
    for k in 0..live {
        let uid = u32::from_le_bytes(bytes[uid_off + k * 4..uid_off + k * 4 + 4].try_into().unwrap());
        if uid >= hdr.intermediate_dim || prev_uid.is_some_and(|p| uid <= p) {
            return Err(CompactArenaError::UnsortedOrOutOfRangeUnitId {
                index: k, unit_id: uid, intermediate_dim: hdr.intermediate_dim,
            });
        }
        prev_uid = Some(uid);
    }

    let sidx_off = hdr.scale_indices_offset as usize;
    for idx in 0..live * 3 {
        let s_idx = if hdr.uses_u16_scale_indices() {
            u16::from_le_bytes([bytes[sidx_off + idx * 2], bytes[sidx_off + idx * 2 + 1]])
        } else {
            u16::from(bytes[sidx_off + idx])
        };
        if u32::from(s_idx) >= hdr.palette_len {
            return Err(CompactArenaError::InvalidScaleIndex {
                index: idx, scale_idx: s_idx, palette_len: hdr.palette_len,
            });
        }
    }
    Ok(hdr)
}

/// Direct zero-expansion evaluation over a validated `DHCE0002` byte slice using exact `Q24.40`.
pub fn eval_compact_expert_record_into(
    record_bytes: &[u8],
    act_i8: &[i8],
    act_scale: f32,
    out_f32: &mut [f32],
) -> Result<(), CompactArenaError> {
    let hdr = validate_compact_expert_record(record_bytes)?;
    let (h, live) = (hdr.hidden_dim as usize, hdr.live_units as usize);
    if act_i8.len() < h {
        return Err(CompactArenaError::BufferLengthMismatch { field: "act_i8", expected: h, actual: act_i8.len() });
    }
    if out_f32.len() < h {
        return Err(CompactArenaError::BufferLengthMismatch { field: "out_f32", expected: h, actual: out_f32.len() });
    }

    let mut out_q24 = vec![0i64; h];
    let (pal_off, sidx_off) = (hdr.palette_offset as usize, hdr.scale_indices_offset as usize);
    let (g_off, u_off, d_off) = (
        hdr.gate_weights_offset as usize,
        hdr.up_weights_offset as usize,
        hdr.down_weights_offset as usize,
    );
    let pal_f16 = |idx: u16| u16::from_le_bytes([record_bytes[pal_off + usize::from(idx) * 2], record_bytes[pal_off + usize::from(idx) * 2 + 1]]);

    for k in 0..live {
        let (gs_i, us_i, ds_i) = if hdr.uses_u16_scale_indices() {
            let o = sidx_off + k * 6;
            (
                u16::from_le_bytes([record_bytes[o], record_bytes[o + 1]]),
                u16::from_le_bytes([record_bytes[o + 2], record_bytes[o + 3]]),
                u16::from_le_bytes([record_bytes[o + 4], record_bytes[o + 5]]),
            )
        } else {
            let o = sidx_off + k * 3;
            (u16::from(record_bytes[o]), u16::from(record_bytes[o + 1]), u16::from(record_bytes[o + 2]))
        };
        let (gs_f16, us_f16, ds_f16) = (pal_f16(gs_i), pal_f16(us_i), pal_f16(ds_i));
        let (g_row, u_row, d_col) = (
            &record_bytes[g_off + k * h..g_off + (k + 1) * h],
            &record_bytes[u_off + k * h..u_off + (k + 1) * h],
            &record_bytes[d_off + k * h..d_off + (k + 1) * h],
        );
        let (mut g_dot, mut u_dot) = (0i64, 0i64);
        for j in 0..h {
            let x = i64::from(act_i8[j]);
            g_dot += i64::from(g_row[j] as i8) * x;
            u_dot += i64::from(u_row[j] as i8) * x;
        }
        let g_f32 = q24_40_to_f32(q24_40_term_from_int_dot(g_dot, gs_f16, F16_ONE_BITS, act_scale));
        let u_f32 = q24_40_to_f32(q24_40_term_from_int_dot(u_dot, us_f16, F16_ONE_BITS, act_scale));
        let mid_u = vq165_swiglu_elem_f32(g_f32, u_f32);
        for j in 0..h {
            out_q24[j] = out_q24[j].saturating_add(q24_40_term_from_int_dot(
                i64::from(d_col[j] as i8), ds_f16, F16_ONE_BITS, mid_u,
            ));
        }
    }
    for j in 0..h {
        out_f32[j] = q24_40_to_f32(out_q24[j]);
    }
    Ok(())
}

/// Reference unpruned evaluation over [`RawI8ExpertView`] (`0-ULP` bit-exact oracle).
pub fn eval_raw_i8_expert_reference_into(
    raw: &RawI8ExpertView<'_>,
    act_i8: &[i8],
    act_scale: f32,
    out_f32: &mut [f32],
) -> Result<(), CompactArenaError> {
    raw.validate_shapes()?;
    let (h, i_dim) = (raw.hidden_dim, raw.intermediate_dim);
    if act_i8.len() < h {
        return Err(CompactArenaError::BufferLengthMismatch { field: "act_i8", expected: h, actual: act_i8.len() });
    }
    if out_f32.len() < h {
        return Err(CompactArenaError::BufferLengthMismatch { field: "out_f32", expected: h, actual: out_f32.len() });
    }
    let mut out_q24 = vec![0i64; h];
    for u in 0..i_dim {
        let (g_row, u_row, d_col) = (
            &raw.gate_rows[u * h..(u + 1) * h],
            &raw.up_rows[u * h..(u + 1) * h],
            &raw.down_cols[u * h..(u + 1) * h],
        );
        let (mut g_dot, mut u_dot) = (0i64, 0i64);
        for j in 0..h {
            let x = i64::from(act_i8[j]);
            g_dot += i64::from(g_row[j]) * x;
            u_dot += i64::from(u_row[j]) * x;
        }
        let g_f32 = q24_40_to_f32(q24_40_term_from_int_dot(g_dot, raw.gate_scales_f16[u], F16_ONE_BITS, act_scale));
        let u_f32 = q24_40_to_f32(q24_40_term_from_int_dot(u_dot, raw.up_scales_f16[u], F16_ONE_BITS, act_scale));
        let mid_u = vq165_swiglu_elem_f32(g_f32, u_f32);
        for j in 0..h {
            out_q24[j] = out_q24[j].saturating_add(q24_40_term_from_int_dot(
                i64::from(d_col[j]), raw.down_col_scales_f16[u], F16_ONE_BITS, mid_u,
            ));
        }
    }
    for j in 0..h {
        out_f32[j] = q24_40_to_f32(out_q24[j]);
    }
    Ok(())
}

/// Contiguous read-only arena holding variable-length `DHCE0002` compact expert records.
#[derive(Debug, Clone)]
pub struct CompactExpertArena {
    num_layers: usize,
    experts_per_layer: usize,
    slots: Vec<Option<(usize, usize)>>,
    storage: Vec<u8>,
    raw_bytes_total: usize,
}

impl CompactExpertArena {
    #[must_use]
    pub fn new(num_layers: usize, experts_per_layer: usize) -> Self {
        Self {
            num_layers, experts_per_layer,
            slots: vec![None; num_layers.saturating_mul(experts_per_layer)],
            storage: Vec::new(), raw_bytes_total: 0,
        }
    }

    pub fn insert_from_raw(
        &mut self,
        layer_idx: usize,
        expert_id: u32,
        raw: &RawI8ExpertView<'_>,
    ) -> Result<usize, CompactArenaError> {
        let slot_idx = self.slot_index(layer_idx, expert_id)?;
        let record_bytes = pack_compact_expert_record(raw)?;
        let _ = validate_compact_expert_record(&record_bytes)?;
        let (off, len) = (self.storage.len(), record_bytes.len());
        self.storage.extend_from_slice(&record_bytes);
        self.slots[slot_idx] = Some((off, len));
        self.raw_bytes_total = self.raw_bytes_total.saturating_add(raw.raw_byte_size());
        Ok(len)
    }

    fn slot_index(&self, layer_idx: usize, expert_id: u32) -> Result<usize, CompactArenaError> {
        let e = expert_id as usize;
        if layer_idx >= self.num_layers || e >= self.experts_per_layer {
            return Err(CompactArenaError::ArenaRecordNotFound { layer_idx, expert_id });
        }
        Ok(layer_idx * self.experts_per_layer + e)
    }

    #[must_use]
    pub fn record_bytes(&self, layer_idx: usize, expert_id: u32) -> Option<&[u8]> {
        let (off, len) = self.slots[self.slot_index(layer_idx, expert_id).ok()?]?;
        self.storage.get(off..off + len)
    }
    #[must_use]
    pub fn compact_bytes_total(&self) -> usize { self.storage.len() }
    #[must_use]
    pub fn raw_bytes_total(&self) -> usize { self.raw_bytes_total }
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        if self.storage.is_empty() { 0.0 } else { self.raw_bytes_total as f64 / self.storage.len() as f64 }
    }

    pub fn eval_expert_into(
        &self, layer_idx: usize, expert_id: u32, act_i8: &[i8], act_scale: f32, out_f32: &mut [f32],
    ) -> Result<(), CompactArenaError> {
        let bytes = self.record_bytes(layer_idx, expert_id)
            .ok_or(CompactArenaError::ArenaRecordNotFound { layer_idx, expert_id })?;
        eval_compact_expert_record_into(bytes, act_i8, act_scale, out_f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_core::f64_to_f16_clamped_bits;

    fn make_sparse_raw(h: usize, i_dim: usize, live_mod: usize) -> (Vec<i8>, Vec<u16>, Vec<i8>, Vec<u16>, Vec<i8>, Vec<u16>) {
        let (mut g, mut u, mut d) = (vec![0i8; i_dim * h], vec![0i8; i_dim * h], vec![0i8; i_dim * h]);
        let (mut gs, mut us, mut ds) = (vec![0u16; i_dim], vec![0u16; i_dim], vec![0u16; i_dim]);
        let pal: [u16; 8] = core::array::from_fn(|k| f64_to_f16_clamped_bits(0.01 * (k as f64 + 1.0)));
        for unit in 0..i_dim {
            (gs[unit], us[unit], ds[unit]) = (pal[unit % 8], pal[(unit + 3) % 8], pal[(unit + 5) % 8]);
            for j in 0..h {
                g[unit * h + j] = (((unit * 17 + j * 31) % 200) as i32 - 100) as i8;
                u[unit * h + j] = (((unit * 29 + j * 13) % 200) as i32 - 100) as i8;
                d[unit * h + j] = (((unit * 43 + j * 7) % 200) as i32 - 100) as i8;
            }
            match unit % live_mod {
                1 => g[unit * h..(unit + 1) * h].fill(0),
                2 => u[unit * h..(unit + 1) * h].fill(0),
                3 => d[unit * h..(unit + 1) * h].fill(0),
                _ => {}
            }
        }
        (g, gs, u, us, d, ds)
    }

    #[test]
    fn test_compact_expert_zero_ulp_parity_and_compression_ratio() {
        let (h, i_dim) = (256usize, 128usize);
        let (g, gs, u, us, d, ds) = make_sparse_raw(h, i_dim, 4); // 75% dead units
        let raw = RawI8ExpertView {
            hidden_dim: h, intermediate_dim: i_dim,
            gate_rows: &g, gate_scales_f16: &gs, up_rows: &u, up_scales_f16: &us,
            down_cols: &d, down_col_scales_f16: &ds,
        };
        let mut arena = CompactExpertArena::new(2, 4);
        let compact_len = arena.insert_from_raw(0, 2, &raw).unwrap();
        let raw_len = raw.raw_byte_size();
        let ratio = arena.compression_ratio();
        let saved_pct = (1.0 - (compact_len as f64 / raw_len as f64)) * 100.0;
        eprintln!("[W3A-COMPACT] 75% dead (256x128): {raw_len} B -> {compact_len} B ({ratio:.3}x, -{saved_pct:.2}%)");
        assert!(ratio > 3.85);
        let hdr = validate_compact_expert_record(arena.record_bytes(0, 2).unwrap()).unwrap();
        assert_eq!(hdr.live_units, 32);
        assert!(!hdr.uses_u16_scale_indices());

        let act: Vec<i8> = (0..h).map(|j| (((j * 19) % 251) as i32 - 125) as i8).collect();
        let (mut ref_out, mut cmp_out) = (vec![0.0f32; h], vec![0.0f32; h]);
        eval_raw_i8_expert_reference_into(&raw, &act, 0.04125, &mut ref_out).unwrap();
        arena.eval_expert_into(0, 2, &act, 0.04125, &mut cmp_out).unwrap();
        assert!(ref_out.iter().any(|&v| v != 0.0));
        for j in 0..h {
            assert_eq!(cmp_out[j].to_bits(), ref_out[j].to_bits(), "0-ULP mismatch at h={j}");
        }
    }

    #[test]
    fn test_compact_expert_validator_rejects_corrupt_offsets_and_crc_fail_closed() {
        let (h, i_dim) = (64usize, 32usize);
        let (g, gs, u, us, d, ds) = make_sparse_raw(h, i_dim, 2);
        let raw = RawI8ExpertView {
            hidden_dim: h, intermediate_dim: i_dim,
            gate_rows: &g, gate_scales_f16: &gs, up_rows: &u, up_scales_f16: &us,
            down_cols: &d, down_col_scales_f16: &ds,
        };
        let valid = pack_compact_expert_record(&raw).unwrap();
        let hdr = validate_compact_expert_record(&valid).unwrap();

        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(validate_compact_expert_record(&bad_magic), Err(CompactArenaError::InvalidMagic(_))));

        let mut bad_payload = valid.clone();
        *bad_payload.last_mut().unwrap() ^= 0x01;
        assert!(matches!(validate_compact_expert_record(&bad_payload), Err(CompactArenaError::PayloadCrcMismatch { .. })));

        let mut bad_off = valid.clone();
        bad_off[40..44].copy_from_slice(&0u32.to_le_bytes());
        let hcrc = crc32c(&bad_off[0..60]);
        bad_off[60..64].copy_from_slice(&hcrc.to_le_bytes());
        assert!(matches!(validate_compact_expert_record(&bad_off), Err(CompactArenaError::InvalidSectionLayout(_))));

        let mut bad_sidx = valid.clone();
        bad_sidx[hdr.scale_indices_offset as usize] = 250;
        let pcrc = crc32c(&bad_sidx[COMPACT_EXPERT_HEADER_SIZE..]);
        bad_sidx[56..60].copy_from_slice(&pcrc.to_le_bytes());
        let hcrc2 = crc32c(&bad_sidx[0..60]);
        bad_sidx[60..64].copy_from_slice(&hcrc2.to_le_bytes());
        assert!(matches!(validate_compact_expert_record(&bad_sidx), Err(CompactArenaError::InvalidScaleIndex { .. })));
        assert!(matches!(validate_compact_expert_record(&valid[..32]), Err(CompactArenaError::TruncatedHeader { actual: 32 })));
    }

    #[test]
    fn test_compact_expert_u16_palette_and_all_dead_edge_case() {
        let (h, i_dim) = (32usize, 16usize);
        let (zw, zs) = (vec![0i8; i_dim * h], vec![0u16; i_dim]);
        let raw_dead = RawI8ExpertView {
            hidden_dim: h, intermediate_dim: i_dim,
            gate_rows: &zw, gate_scales_f16: &zs, up_rows: &zw, up_scales_f16: &zs,
            down_cols: &zw, down_col_scales_f16: &zs,
        };
        let rec = CompactExpertRecord::pack_from_raw(&raw_dead).unwrap();
        assert_eq!(rec.header().live_units, 0);
        let act = vec![42i8; h];
        let mut out = vec![99.0f32; h];
        rec.eval_into(&act, 0.5, &mut out).unwrap();
        assert!(out.iter().all(|&v| v.to_bits() == 0));

        let i_big = 100usize;
        let (g, u, d) = (vec![5i8; i_big * h], vec![-3i8; i_big * h], vec![7i8; i_big * h]);
        let gs: Vec<u16> = (0..i_big).map(|k| 0x2000 + k as u16).collect();
        let us: Vec<u16> = (0..i_big).map(|k| 0x2400 + k as u16).collect();
        let ds: Vec<u16> = (0..i_big).map(|k| 0x2800 + k as u16).collect();
        let raw_big = RawI8ExpertView {
            hidden_dim: h, intermediate_dim: i_big,
            gate_rows: &g, gate_scales_f16: &gs, up_rows: &u, up_scales_f16: &us,
            down_cols: &d, down_col_scales_f16: &ds,
        };
        let rec_big = CompactExpertRecord::pack_from_raw(&raw_big).unwrap();
        assert!(rec_big.header().uses_u16_scale_indices());
        assert_eq!(rec_big.header().palette_len, 300);
        let (mut ro, mut co) = (vec![0.0f32; h], vec![0.0f32; h]);
        eval_raw_i8_expert_reference_into(&raw_big, &act, 0.02, &mut ro).unwrap();
        rec_big.eval_into(&act, 0.02, &mut co).unwrap();
        for j in 0..h {
            assert_eq!(co[j].to_bits(), ro[j].to_bits());
        }
    }
}
