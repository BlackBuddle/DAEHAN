// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust Baseline DCT JPEG (`ITU-T T.81` `SOF0` + `JFIF`) decoder and encoder
//! (`0` unsafe, `0` OS I/O, `0` external crates):
//! - `SOI`/`EOI`, `APPn`/`COM` skipping, 8/16-bit `DQT`, canonical MSB-first `DHT` with 8-bit `O(1)` LUT
//! - `SOF0` YCbCr `4:4:4`, `4:2:0`, `4:2:2`, `4:4:0` & 1-channel Grayscale (`1..=4096` pre-alloc guard)
//! - `DRI` / `RST0..=RST7` restart markers and `SOS` `0xFF 0x00` byte-stuffing entropy reader
//! - Separable even/odd butterfly 8x8 2D IDCT & JFIF Q16 YCbCr -> RGB24 conversion
//! - Explicit fail-closed rejection on Progressive DCT (`SOF2`) and malformed streams

pub mod exif;
mod huffman_idct;

pub use exif::{
    apply_exif_orientation_rgb24, build_exif_app1_payload, extract_jpeg_exif_orientation,
    parse_exif_app1_orientation, ExifOrientation, EXIF_TAG_ORIENTATION,
};

use huffman_idct::{
    build_huff_encode_lut, decode_block_8x8, encode_block_zz, fdct_8x8_quantize, ycbcr_to_rgb_pixel,
    EntropyBitReader, EntropyBitWriter, JpegHuffmanTable, STD_AC_LUMA_COUNTS, STD_AC_LUMA_SYMS,
    STD_DC_LUMA_COUNTS, STD_DC_LUMA_SYMS, STD_LUMA_QTABLE_NATURAL, ZIGZAG_TO_NATURAL,
};

/// Maximum width or height accepted by the JPEG, PNG, and BMP decoders (`4096x4096`).
pub const MAX_CODEC_IMAGE_DIM: usize = 4096;

/// 2-byte JPEG Start-of-Image signature (`0xFF 0xD8`).
pub const JPEG_SOI_MAGIC: [u8; 2] = [0xFF, 0xD8];

#[derive(Clone, Copy)]
struct ComponentSpec {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qtable_id: usize,
    plane_w: usize,
}

/// Decode a pure-Rust Baseline DCT (`SOF0`) JFIF/JPEG byte slice (`4:4:4`, `4:2:0`, `4:2:2`,
/// `4:4:0`, or 1-channel Grayscale; `width <= 4096 && height <= 4096`) into `(width, height, rgb24)`.
///
/// Progressive DCT (`SOF2`) and malformed headers return an explicit `Err` fail-closed before
/// unbounded allocation.
pub fn decode_jpeg_rgb8(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if bytes.len() < 4 || bytes[0..2] != JPEG_SOI_MAGIC {
        return Err("invalid JPEG SOI header (expected 0xFFD8)".to_owned());
    }

    let mut pos = 2usize;
    let mut qtables: [Option<[i32; 64]>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<JpegHuffmanTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffmanTable>; 4] = [None, None, None, None];
    let mut restart_interval: usize = 0;

    let mut frame_dims: Option<(usize, usize, usize, usize)> = None;
    let mut components: Vec<ComponentSpec> = Vec::new();
    let mut planes: Vec<Vec<u8>> = Vec::new();
    let mut comp_decoded = [false; 3];
    let mut saw_eoi = false;
    let mut exif_orientation = ExifOrientation::Normal;
    let mut saw_exif_orientation = false;

    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        match marker {
            0x00 | 0x01 | 0xD0..=0xD7 => continue,
            0xD8 => return Err("unexpected duplicate SOI marker inside JPEG".to_owned()),
            0xD9 => {
                saw_eoi = true;
                break;
            }
            0xC2 => return Err("Progressive JPEG (SOF2) is unsupported; expected Baseline DCT (SOF0)".to_owned()),
            0xC1 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(format!("unsupported non-baseline JPEG SOF marker 0xFF{marker:02X}"));
            }
            _ => {}
        }

        if pos + 2 > bytes.len() {
            return Err(format!("truncated JPEG segment length for marker 0xFF{marker:02X}"));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(format!("invalid JPEG segment length {seg_len} for marker 0xFF{marker:02X}"));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xE1 => {
                if !saw_exif_orientation {
                    if let Some(orient) = parse_exif_app1_orientation(seg) {
                        exif_orientation = orient;
                        saw_exif_orientation = true;
                    }
                }
            }
            0xE0 | 0xE2..=0xEF | 0xFE => {}
            0xDD => {
                if seg.len() != 2 {
                    return Err("invalid JPEG DRI segment length".to_owned());
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xDB => {
                let mut cur = 0usize;
                while cur < seg.len() {
                    let pq_tq = seg[cur];
                    cur += 1;
                    let pq = pq_tq >> 4;
                    let tq = usize::from(pq_tq & 0x0F);
                    if pq > 1 || tq >= 4 {
                        return Err(format!("invalid JPEG DQT precision={pq} id={tq}"));
                    }
                    let elem_bytes = if pq == 0 { 1 } else { 2 };
                    if cur + 64 * elem_bytes > seg.len() {
                        return Err("truncated JPEG DQT quantization table".to_owned());
                    }
                    let mut qt = [0i32; 64];
                    for z in 0..64 {
                        let qv = if pq == 0 {
                            i32::from(seg[cur + z])
                        } else {
                            i32::from(u16::from_be_bytes([
                                seg[cur + 2 * z],
                                seg[cur + 2 * z + 1],
                            ]))
                        };
                        if qv <= 0 {
                            return Err("invalid zero quantization entry in JPEG DQT".to_owned());
                        }
                        qt[ZIGZAG_TO_NATURAL[z]] = qv;
                    }
                    cur += 64 * elem_bytes;
                    qtables[tq] = Some(qt);
                }
            }
            0xC4 => {
                let mut cur = 0usize;
                while cur < seg.len() {
                    if cur + 17 > seg.len() {
                        return Err("truncated JPEG DHT Huffman header".to_owned());
                    }
                    let tc_th = seg[cur];
                    let tc = tc_th >> 4;
                    let th = usize::from(tc_th & 0x0F);
                    if tc > 1 || th >= 4 {
                        return Err(format!("invalid JPEG DHT class={tc} id={th}"));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[cur + 1..cur + 17]);
                    cur += 17;
                    let total_syms: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    if total_syms > 256 || cur + total_syms > seg.len() {
                        return Err("invalid or truncated JPEG DHT symbol table".to_owned());
                    }
                    let tbl = JpegHuffmanTable::from_counts_and_symbols(
                        &counts,
                        &seg[cur..cur + total_syms],
                    )?;
                    cur += total_syms;
                    if tc == 0 {
                        dc_tables[th] = Some(tbl);
                    } else {
                        ac_tables[th] = Some(tbl);
                    }
                }
            }
            0xC0 => {
                if frame_dims.is_some() {
                    return Err("duplicate JPEG SOF0 header".to_owned());
                }
                if seg.len() < 6 {
                    return Err("truncated JPEG SOF0 header".to_owned());
                }
                let precision = seg[0];
                if precision != 8 {
                    return Err(format!("unsupported JPEG sample precision {precision} (expected 8-bit)"));
                }
                let height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                let width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                if width == 0 || height == 0 || width > MAX_CODEC_IMAGE_DIM || height > MAX_CODEC_IMAGE_DIM {
                    return Err(format!("JPEG dimensions {width}x{height} outside supported 1..={MAX_CODEC_IMAGE_DIM}"));
                }
                let nf = usize::from(seg[5]);
                if nf != 1 && nf != 3 {
                    return Err(format!("unsupported JPEG component count {nf} (expected 1 Grayscale or 3 YCbCr)"));
                }
                if seg.len() != 6 + 3 * nf {
                    return Err("JPEG SOF0 component descriptor length mismatch".to_owned());
                }

                let mut raw_specs = Vec::with_capacity(nf);
                let mut max_h = 1usize;
                let mut max_v = 1usize;
                for i in 0..nf {
                    let cid = seg[6 + 3 * i];
                    if raw_specs.iter().any(|&(prev_id, _, _, _)| prev_id == cid) {
                        return Err("duplicate component ID in JPEG SOF0".to_owned());
                    }
                    let hv = seg[7 + 3 * i];
                    let (mut hs, mut vs) = (usize::from(hv >> 4), usize::from(hv & 0x0F));
                    let tq = usize::from(seg[8 + 3 * i]);
                    if hs == 0 || hs > 2 || vs == 0 || vs > 2 || tq >= 4 {
                        return Err(format!(
                            "unsupported JPEG component sampling {hs}x{vs} or qtable {tq}"
                        ));
                    }
                    if nf == 1 {
                        hs = 1;
                        vs = 1;
                    }
                    max_h = max_h.max(hs);
                    max_v = max_v.max(vs);
                    raw_specs.push((cid, hs, vs, tq));
                }
                for &(_, hs, vs, _) in &raw_specs {
                    if max_h % hs != 0 || max_v % vs != 0 {
                        return Err("unsupported non-divisible JPEG chroma subsampling".to_owned());
                    }
                }
                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                let mcu_cols = width.div_ceil(mcu_w);
                let mcu_rows = height.div_ceil(mcu_h);

                for (cid, hs, vs, tq) in raw_specs {
                    let pw = mcu_cols * hs * 8;
                    let ph = mcu_rows * vs * 8;
                    components.push(ComponentSpec {
                        id: cid,
                        h_samp: hs,
                        v_samp: vs,
                        qtable_id: tq,
                        plane_w: pw,
                    });
                    planes.push(vec![128u8; pw * ph]);
                }
                frame_dims = Some((width, height, max_h, max_v));
            }
            0xDA => {
                let (width, height, max_h, max_v) =
                    frame_dims.ok_or_else(|| "JPEG SOS encountered before SOF0".to_owned())?;
                if seg.is_empty() {
                    return Err("truncated JPEG SOS header".to_owned());
                }
                let ns = usize::from(seg[0]);
                if (ns != components.len() && ns != 1) || seg.len() != 1 + 2 * ns + 3 {
                    return Err("invalid or unsupported JPEG SOS component count".to_owned());
                }
                let ss = seg[1 + 2 * ns];
                let se = seg[2 + 2 * ns];
                let ah_al = seg[3 + 2 * ns];
                if ss != 0 || se != 63 || ah_al != 0 {
                    return Err("non-baseline spectral selection in JPEG SOS".to_owned());
                }

                let mut scan_comps: Vec<(usize, usize, usize)> = Vec::with_capacity(ns);
                for i in 0..ns {
                    let cs = seg[1 + 2 * i];
                    let td_ta = seg[2 + 2 * i];
                    let td = usize::from(td_ta >> 4);
                    let ta = usize::from(td_ta & 0x0F);
                    if td >= 4 || ta >= 4 {
                        return Err("JPEG SOS Huffman table index out of range".to_owned());
                    }
                    let c_idx = components
                        .iter()
                        .position(|c| c.id == cs)
                        .ok_or_else(|| format!("unknown component ID {cs} in JPEG SOS"))?;
                    if dc_tables[td].is_none()
                        || ac_tables[ta].is_none()
                        || qtables[components[c_idx].qtable_id].is_none()
                    {
                        return Err("missing DQT or DHT table referenced by JPEG SOS".to_owned());
                    }
                    scan_comps.push((c_idx, td, ta));
                }

                let mut reader = EntropyBitReader::new(bytes, pos);
                let mut dc_preds = [0i32; 3];
                let mut block_px = [0u8; 64];
                let mut expected_rst = 0u8;

                if ns == 1 {
                    let (c_idx, td, ta) = scan_comps[0];
                    let comp = components[c_idx];
                    let blocks_x = width.div_ceil(8 * (max_h / comp.h_samp));
                    let blocks_y = height.div_ceil(8 * (max_v / comp.v_samp));
                    let total_mcus = blocks_x * blocks_y;
                    let (dc_t, ac_t, qt) = (
                        dc_tables[td].as_ref().ok_or("missing DC table")?,
                        ac_tables[ta].as_ref().ok_or("missing AC table")?,
                        qtables[comp.qtable_id].as_ref().ok_or("missing QTable")?,
                    );
                    let mut mcu_idx = 0usize;
                    for by in 0..blocks_y {
                        for bx in 0..blocks_x {
                            decode_block_8x8(&mut reader, dc_t, ac_t, qt, &mut dc_preds[0], &mut block_px)?;
                            let plane = &mut planes[c_idx];
                            for r in 0..8 {
                                let dst_row = (by * 8 + r) * comp.plane_w + bx * 8;
                                plane[dst_row..dst_row + 8].copy_from_slice(&block_px[r * 8..r * 8 + 8]);
                            }
                            mcu_idx += 1;
                            if restart_interval > 0 && mcu_idx < total_mcus && mcu_idx % restart_interval == 0 {
                                reader.consume_restart_marker(expected_rst)?;
                                expected_rst = (expected_rst + 1) & 7;
                                dc_preds = [0; 3];
                            }
                        }
                    }
                    comp_decoded[c_idx] = true;
                } else {
                    let (mcu_cols, mcu_rows) = (width.div_ceil(max_h * 8), height.div_ceil(max_v * 8));
                    let total_mcus = mcu_cols * mcu_rows;
                    let mut mcu_idx = 0usize;
                    for my in 0..mcu_rows {
                        for mx in 0..mcu_cols {
                            for (s_slot, &(c_idx, td, ta)) in scan_comps.iter().enumerate() {
                                let comp = components[c_idx];
                                let (dc_t, ac_t, qt) = (
                                    dc_tables[td].as_ref().ok_or("missing DC table")?,
                                    ac_tables[ta].as_ref().ok_or("missing AC table")?,
                                    qtables[comp.qtable_id].as_ref().ok_or("missing QTable")?,
                                );
                                for vy in 0..comp.v_samp {
                                    for hx in 0..comp.h_samp {
                                        decode_block_8x8(&mut reader, dc_t, ac_t, qt, &mut dc_preds[s_slot], &mut block_px)?;
                                        let (bx, by) = (mx * comp.h_samp + hx, my * comp.v_samp + vy);
                                        let plane = &mut planes[c_idx];
                                        for r in 0..8 {
                                            let dst_row = (by * 8 + r) * comp.plane_w + bx * 8;
                                            plane[dst_row..dst_row + 8].copy_from_slice(&block_px[r * 8..r * 8 + 8]);
                                        }
                                    }
                                }
                            }
                            mcu_idx += 1;
                            if restart_interval > 0 && mcu_idx < total_mcus && mcu_idx % restart_interval == 0 {
                                reader.consume_restart_marker(expected_rst)?;
                                expected_rst = (expected_rst + 1) & 7;
                                dc_preds = [0; 3];
                            }
                        }
                    }
                    for &(c_idx, _, _) in &scan_comps {
                        comp_decoded[c_idx] = true;
                    }
                }
                pos = reader.pos;
            }
            _ => {}
        }
    }

    let (width, height, max_h, max_v) =
        frame_dims.ok_or_else(|| "JPEG stream missing SOF0 frame header".to_owned())?;
    if !saw_eoi {
        return Err("truncated JPEG stream (missing 0xFFD9 EOI marker)".to_owned());
    }
    for &decoded in comp_decoded.iter().take(components.len()) {
        if !decoded {
            return Err("JPEG stream missing SOS scan data for declared component".to_owned());
        }
    }

    let mut rgb = vec![0u8; width * height * 3];
    if components.len() == 1 {
        let pw = components[0].plane_w;
        let y_plane = &planes[0];
        for y in 0..height {
            let row_off = y * pw;
            let dst_off = y * width * 3;
            for x in 0..width {
                let g = y_plane[row_off + x];
                rgb[dst_off + x * 3] = g;
                rgb[dst_off + x * 3 + 1] = g;
                rgb[dst_off + x * 3 + 2] = g;
            }
        }
    } else {
        let (c0, c1, c2) = (components[0], components[1], components[2]);
        let (y_plane, cb_plane, cr_plane) = (&planes[0], &planes[1], &planes[2]);
        let sample_plane_bilinear = |plane: &[u8], comp: ComponentSpec, x: usize, y: usize| -> u8 {
            let (h_div, v_div) = (max_h / comp.h_samp, max_v / comp.v_samp);
            if h_div == 1 && v_div == 1 {
                return plane[y * comp.plane_w + x];
            }
            let (eff_cw, eff_ch) = (width.div_ceil(h_div), height.div_ceil(v_div));
            let (cx0, cx1) = if h_div == 2 {
                let b = (x >> 1).min(eff_cw - 1);
                (b, if (x & 1) == 0 { b.saturating_sub(1) } else { (b + 1).min(eff_cw - 1) })
            } else {
                let b = x.min(eff_cw - 1);
                (b, b)
            };
            let (cy0, cy1) = if v_div == 2 {
                let b = (y >> 1).min(eff_ch - 1);
                (b, if (y & 1) == 0 { b.saturating_sub(1) } else { (b + 1).min(eff_ch - 1) })
            } else {
                let b = y.min(eff_ch - 1);
                (b, b)
            };
            let (r0, r1) = (cy0 * comp.plane_w, cy1 * comp.plane_w);
            let (p00, p01, p10, p11) = (
                u32::from(plane[r0 + cx0]), u32::from(plane[r0 + cx1]),
                u32::from(plane[r1 + cx0]), u32::from(plane[r1 + cx1]),
            );
            ((9 * p00 + 3 * p01 + 3 * p10 + p11 + 8) >> 4) as u8
        };

        for y in 0..height {
            let dst_row = y * width * 3;
            for x in 0..width {
                let yy = sample_plane_bilinear(y_plane, c0, x, y);
                let cb = sample_plane_bilinear(cb_plane, c1, x, y);
                let cr = sample_plane_bilinear(cr_plane, c2, x, y);
                let px = ycbcr_to_rgb_pixel(yy, cb, cr);
                let dp = dst_row + x * 3;
                rgb[dp..dp + 3].copy_from_slice(&px);
            }
        }
    }
    apply_exif_orientation_rgb24(width, height, rgb, exif_orientation)
}

/// Alias for [`decode_jpeg_rgb8`] preserving `decode_jpeg_to_rgb24` compatibility.
pub fn decode_jpeg_to_rgb24(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    decode_jpeg_rgb8(bytes)
}

/// Encode raw row-major `RGB24` pixels into a standard JFIF Baseline DCT (`SOF0`, `4:4:4`) JPEG
/// (`quality` in `1..=100`, `0` unsafe, `0` external crates).
pub fn encode_baseline_jpeg_rgb24(
    width: usize,
    height: usize,
    rgb24: &[u8],
    quality: u8,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > MAX_CODEC_IMAGE_DIM || height > MAX_CODEC_IMAGE_DIM {
        return Err(format!(
            "JPEG encode dimensions {width}x{height} outside 1..={MAX_CODEC_IMAGE_DIM}"
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "JPEG encode byte length overflow".to_owned())?;
    if rgb24.len() != expected {
        return Err(format!(
            "JPEG encode RGB24 length mismatch: got {}, expected {expected}",
            rgb24.len()
        ));
    }

    let q = quality.clamp(1, 100) as i32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut qtable_nat = [1u8; 64];
    for i in 0..64 {
        let v = (i32::from(STD_LUMA_QTABLE_NATURAL[i]) * scale + 50) / 100;
        qtable_nat[i] = v.clamp(1, 255) as u8;
    }

    let mut out = Vec::with_capacity(512 + expected / 2);
    out.extend_from_slice(&JPEG_SOI_MAGIC);
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00,
        0x01, 0x00, 0x00,
    ]);
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    for &nat_idx in &ZIGZAG_TO_NATURAL {
        out.push(qtable_nat[nat_idx]);
    }

    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.extend_from_slice(&[3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);

    let dc_seg_len = 2 + 1 + 16 + STD_DC_LUMA_SYMS.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dc_seg_len as u16).to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&STD_DC_LUMA_COUNTS);
    out.extend_from_slice(&STD_DC_LUMA_SYMS);

    let ac_seg_len = 2 + 1 + 16 + STD_AC_LUMA_SYMS.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(ac_seg_len as u16).to_be_bytes());
    out.push(0x10);
    out.extend_from_slice(&STD_AC_LUMA_COUNTS);
    out.extend_from_slice(&STD_AC_LUMA_SYMS);

    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 63, 0x00,
    ]);

    let dc_lut = build_huff_encode_lut(&STD_DC_LUMA_COUNTS, &STD_DC_LUMA_SYMS);
    let ac_lut = build_huff_encode_lut(&STD_AC_LUMA_COUNTS, &STD_AC_LUMA_SYMS);
    let mut bw = EntropyBitWriter::new();
    let mut dc_preds = [0i32; 3];
    let mcu_cols = width.div_ceil(8);
    let mcu_rows = height.div_ceil(8);

    let mut y_blk = [0u8; 64];
    let mut cb_blk = [0u8; 64];
    let mut cr_blk = [0u8; 64];

    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            for r in 0..8 {
                let py = (my * 8 + r).min(height - 1);
                for c in 0..8 {
                    let px = (mx * 8 + c).min(width - 1);
                    let off = (py * width + px) * 3;
                    let (rf, gf, bf) = (
                        f32::from(rgb24[off]),
                        f32::from(rgb24[off + 1]),
                        f32::from(rgb24[off + 2]),
                    );
                    let yv = (0.299 * rf + 0.587 * gf + 0.114 * bf)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let cbv = (-0.168_736 * rf - 0.331_264 * gf + 0.5 * bf + 128.0)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let crv = (0.5 * rf - 0.418_688 * gf - 0.081_312 * bf + 128.0)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    y_blk[r * 8 + c] = yv;
                    cb_blk[r * 8 + c] = cbv;
                    cr_blk[r * 8 + c] = crv;
                }
            }
            let y_zz = fdct_8x8_quantize(&y_blk, &qtable_nat);
            let cb_zz = fdct_8x8_quantize(&cb_blk, &qtable_nat);
            let cr_zz = fdct_8x8_quantize(&cr_blk, &qtable_nat);
            encode_block_zz(&mut bw, &y_zz, &mut dc_preds[0], &dc_lut, &ac_lut);
            encode_block_zz(&mut bw, &cb_zz, &mut dc_preds[1], &dc_lut, &ac_lut);
            encode_block_zz(&mut bw, &cr_zz, &mut dc_preds[2], &dc_lut, &ac_lut);
        }
    }

    out.extend_from_slice(&bw.finish());
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}
