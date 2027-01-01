// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `M28` — Pure-Rust EXIF APP1 (`Exif\0\0` TIFF `II`/`MM`) orientation tag (`0x0112`, values
//! `1..=8`) parser and lossless RGB24 orientation uprighting (`#![forbid(unsafe_code)]`, `0` OS I/O).

/// EXIF TIFF tag `0x0112` (Orientation).
pub const EXIF_TAG_ORIENTATION: u16 = 0x0112;

/// EXIF TIFF field type `SHORT` (`u16`).
const TIFF_TYPE_SHORT: u16 = 3;

/// Maximum IFD0 entries inspected per APP1 segment (bounded DoS guard).
const MAX_IFD_ENTRIES: usize = 512;

/// Standard EXIF Orientation values (`1..=8`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ExifOrientation {
    /// `1`: Normal upright (identity).
    #[default]
    Normal = 1,
    /// `2`: Mirror horizontal (flip X).
    FlipHorizontal = 2,
    /// `3`: Rotate 180 degrees.
    Rotate180 = 3,
    /// `4`: Mirror vertical (flip Y).
    FlipVertical = 4,
    /// `5`: Transpose across main diagonal (swap X/Y).
    Transpose = 5,
    /// `6`: Rotate 90 degrees clockwise to upright.
    Rotate90Cw = 6,
    /// `7`: Transverse across anti-diagonal.
    Transverse = 7,
    /// `8`: Rotate 270 degrees clockwise (90 CCW) to upright.
    Rotate270Cw = 8,
}

impl ExifOrientation {
    /// Convert a raw TIFF `SHORT` value (`1..=8`) into [`ExifOrientation`].
    #[inline]
    #[must_use]
    pub const fn from_u16(val: u16) -> Option<Self> {
        match val {
            1 => Some(Self::Normal),
            2 => Some(Self::FlipHorizontal),
            3 => Some(Self::Rotate180),
            4 => Some(Self::FlipVertical),
            5 => Some(Self::Transpose),
            6 => Some(Self::Rotate90Cw),
            7 => Some(Self::Transverse),
            8 => Some(Self::Rotate270Cw),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Returns `true` for orientations `5..=8` which swap output width and height.
    #[inline]
    #[must_use]
    pub const fn swaps_dimensions(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rotate90Cw | Self::Transverse | Self::Rotate270Cw
        )
    }
}

#[inline]
fn read_u16_endian(bytes: &[u8], off: usize, little_endian: bool) -> Option<u16> {
    let b0 = *bytes.get(off)?;
    let b1 = *bytes.get(off + 1)?;
    Some(if little_endian {
        u16::from_le_bytes([b0, b1])
    } else {
        u16::from_be_bytes([b0, b1])
    })
}

#[inline]
fn read_u32_endian(bytes: &[u8], off: usize, little_endian: bool) -> Option<u32> {
    let b0 = *bytes.get(off)?;
    let b1 = *bytes.get(off + 1)?;
    let b2 = *bytes.get(off + 2)?;
    let b3 = *bytes.get(off + 3)?;
    Some(if little_endian {
        u32::from_le_bytes([b0, b1, b2, b3])
    } else {
        u32::from_be_bytes([b0, b1, b2, b3])
    })
}

/// Parse an EXIF orientation tag (`0x0112`, values `1..=8`) from the payload of a JPEG `APP1`
/// (`0xFFE1`) segment (excluding the 2-byte marker and 2-byte length).
///
/// Supports both Intel (`II` little-endian) and Motorola (`MM` big-endian) TIFF headers.
/// Returns `None` on non-EXIF APP1 segments, truncated/corrupt payloads, or out-of-range tags
/// so callers fail safely to [`ExifOrientation::Normal`] (`1`).
#[must_use]
pub fn parse_exif_app1_orientation(app1_payload: &[u8]) -> Option<ExifOrientation> {
    if app1_payload.len() < 14 || &app1_payload[0..6] != b"Exif\0\0" {
        return None;
    }
    let tiff = &app1_payload[6..];
    let little_endian = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    if read_u16_endian(tiff, 2, little_endian)? != 42 {
        return None;
    }
    let ifd0_off = read_u32_endian(tiff, 4, little_endian)? as usize;
    if ifd0_off < 8 || ifd0_off.checked_add(2)? > tiff.len() {
        return None;
    }

    let entry_count = (read_u16_endian(tiff, ifd0_off, little_endian)? as usize).min(MAX_IFD_ENTRIES);
    let entries_base = ifd0_off + 2;
    for idx in 0..entry_count {
        let off = entries_base.checked_add(idx.checked_mul(12)?)?;
        if off.checked_add(12)? > tiff.len() {
            return None;
        }
        let tag = read_u16_endian(tiff, off, little_endian)?;
        if tag != EXIF_TAG_ORIENTATION {
            continue;
        }
        let field_type = read_u16_endian(tiff, off + 2, little_endian)?;
        let count = read_u32_endian(tiff, off + 4, little_endian)?;
        if field_type != TIFF_TYPE_SHORT || count != 1 {
            return None;
        }
        // TIFF 6.0: single SHORT value is stored left-justified in bytes 8..10 of the 12-byte entry.
        let val = read_u16_endian(tiff, off + 8, little_endian)?;
        return ExifOrientation::from_u16(val);
    }
    None
}

/// Scan a raw JPEG byte stream for the first valid EXIF APP1 orientation tag (`1..=8`),
/// failing safely to [`ExifOrientation::Normal`] (`1`) on missing, truncated, or corrupt EXIF.
#[must_use]
pub fn extract_jpeg_exif_orientation(jpeg_bytes: &[u8]) -> ExifOrientation {
    if jpeg_bytes.len() < 4 || jpeg_bytes[0] != 0xFF || jpeg_bytes[1] != 0xD8 {
        return ExifOrientation::Normal;
    }
    let mut pos = 2usize;
    while pos < jpeg_bytes.len() {
        while pos < jpeg_bytes.len() && jpeg_bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < jpeg_bytes.len() && jpeg_bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= jpeg_bytes.len() {
            break;
        }
        let marker = jpeg_bytes[pos];
        pos += 1;
        match marker {
            0x00 | 0x01 | 0xD0..=0xD7 => continue,
            0xD9 | 0xDA => break, // EOI or SOS (metadata complete)
            _ => {}
        }
        if pos + 2 > jpeg_bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([jpeg_bytes[pos], jpeg_bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > jpeg_bytes.len() {
            break;
        }
        if marker == 0xE1 {
            let payload = &jpeg_bytes[pos + 2..pos + seg_len];
            if let Some(orient) = parse_exif_app1_orientation(payload) {
                return orient;
            }
        }
        pos += seg_len;
    }
    ExifOrientation::Normal
}

/// Apply a lossless EXIF orientation uprighting transform (`1..=8`) to a row-major `RGB24` buffer.
///
/// Orientation `1` is a zero-copy pass-through. Orientations `5..=8` swap `(width, height)`.
pub fn apply_exif_orientation_rgb24(
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    orientation: ExifOrientation,
) -> Result<(usize, usize, Vec<u8>), String> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "EXIF upright RGB24 byte length overflow".to_owned())?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(format!(
            "EXIF upright RGB24 buffer mismatch: dims={width}x{height}, len={}, expected={expected}",
            rgb.len()
        ));
    }
    if orientation == ExifOrientation::Normal {
        return Ok((width, height, rgb));
    }

    let (dst_w, dst_h) = if orientation.swaps_dimensions() {
        (height, width)
    } else {
        (width, height)
    };
    let mut out = vec![0u8; expected];

    for sy in 0..height {
        let src_row = sy * width;
        for sx in 0..width {
            let (dx, dy) = match orientation {
                ExifOrientation::Normal => (sx, sy),
                ExifOrientation::FlipHorizontal => (width - 1 - sx, sy),
                ExifOrientation::Rotate180 => (width - 1 - sx, height - 1 - sy),
                ExifOrientation::FlipVertical => (sx, height - 1 - sy),
                ExifOrientation::Transpose => (sy, sx),
                ExifOrientation::Rotate90Cw => (height - 1 - sy, sx),
                ExifOrientation::Transverse => (height - 1 - sy, width - 1 - sx),
                ExifOrientation::Rotate270Cw => (sy, width - 1 - sx),
            };
            let sp = (src_row + sx) * 3;
            let dp = (dy * dst_w + dx) * 3;
            out[dp] = rgb[sp];
            out[dp + 1] = rgb[sp + 1];
            out[dp + 2] = rgb[sp + 2];
        }
    }
    Ok((dst_w, dst_h, out))
}

/// Build a minimal valid EXIF APP1 payload (`Exif\0\0` + TIFF header + 1-entry IFD0) for tests
/// and EXIF metadata injection.
#[must_use]
pub fn build_exif_app1_payload(orientation: ExifOrientation, little_endian: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"Exif\0\0");
    if little_endian {
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
        out.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
        out.extend_from_slice(&EXIF_TAG_ORIENTATION.to_le_bytes());
        out.extend_from_slice(&TIFF_TYPE_SHORT.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&orientation.as_u16().to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    } else {
        out.extend_from_slice(b"MM");
        out.extend_from_slice(&42u16.to_be_bytes());
        out.extend_from_slice(&8u32.to_be_bytes());
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&EXIF_TAG_ORIENTATION.to_be_bytes());
        out.extend_from_slice(&TIFF_TYPE_SHORT.to_be_bytes());
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&orientation.as_u16().to_be_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&0u32.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jpeg_codec::{decode_jpeg_rgb8, encode_baseline_jpeg_rgb24};

    fn inject_app1_after_soi(jpeg: &[u8], app1_payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(jpeg.len() + app1_payload.len() + 4);
        out.extend_from_slice(&jpeg[0..2]); // SOI
        out.extend_from_slice(&[0xFF, 0xE1]);
        let seg_len = (app1_payload.len() + 2) as u16;
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.extend_from_slice(app1_payload);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    #[test]
    fn test_parse_exif_orientations_1_to_8_both_endiannesses() {
        for raw in 1u16..=8 {
            let orient = ExifOrientation::from_u16(raw).unwrap();
            for little_endian in [true, false] {
                let payload = build_exif_app1_payload(orient, little_endian);
                assert_eq!(
                    parse_exif_app1_orientation(&payload),
                    Some(orient),
                    "orientation={raw} little_endian={little_endian}"
                );
            }
        }
    }

    #[test]
    fn test_corrupt_and_truncated_app1_fails_safely_to_normal() {
        let cases: &[&[u8]] = &[
            b"",
            b"Exif\0\0",
            b"Exif\0\0II",
            b"Exif\0\0XX\x2A\x00\x08\x00\x00\x00",
            b"Exif\0\0II\x99\x00\x08\x00\x00\x00", // bad TIFF magic
            b"Exif\0\0II\x2A\x00\xFF\xFF\x00\x00", // OOB IFD offset
            b"http://ns.adobe.com/xap/1.0/\0",    // XMP APP1, not EXIF
        ];
        for payload in cases {
            assert_eq!(parse_exif_app1_orientation(payload), None);
        }

        // Out-of-range orientation value (9) must fail safely to None -> Normal(1).
        let mut bad_val = build_exif_app1_payload(ExifOrientation::Rotate90Cw, true);
        bad_val[24..26].copy_from_slice(&9u16.to_le_bytes());
        assert_eq!(parse_exif_app1_orientation(&bad_val), None);

        // Corrupt APP1 injected into a valid JPEG must still decode safely as orientation 1.
        let rgb = vec![120u8; 16 * 8 * 3];
        let base_jpg = encode_baseline_jpeg_rgb24(16, 8, &rgb, 90).unwrap();
        let corrupt_jpg = inject_app1_after_soi(&base_jpg, b"Exif\0\0II\x2A\x00\xFF");
        assert_eq!(
            extract_jpeg_exif_orientation(&corrupt_jpg),
            ExifOrientation::Normal
        );
        let (dw, dh, _) = decode_jpeg_rgb8(&corrupt_jpg).expect("corrupt APP1 degrades safely");
        assert_eq!((dw, dh), (16, 8));
    }

    #[test]
    fn test_all_8_rgb24_upright_transforms_and_jpeg_integration() {
        // 3x2 distinct pixels:
        // Row 0: A(0,0), B(1,0), C(2,0)
        // Row 1: D(0,1), E(1,1), F(2,1)
        let px = |id: u8| [id, id + 10, id + 20];
        let mut src = Vec::new();
        for id in [1u8, 2, 3, 4, 5, 6] {
            src.extend_from_slice(&px(id));
        }

        // 1: Normal -> 3x2: [1,2,3 / 4,5,6]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::Normal).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(out, src);

        // 2: FlipHorizontal -> 3x2: [3,2,1 / 6,5,4]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::FlipHorizontal)
                .unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(&out[0..3], &px(3));
        assert_eq!(&out[9..12], &px(6));

        // 3: Rotate180 -> 3x2: [6,5,4 / 3,2,1]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::Rotate180).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(&out[0..3], &px(6));
        assert_eq!(&out[15..18], &px(1));

        // 4: FlipVertical -> 3x2: [4,5,6 / 1,2,3]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::FlipVertical).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(&out[0..3], &px(4));
        assert_eq!(&out[9..12], &px(1));

        // 5: Transpose -> 2x3: [1,4 / 2,5 / 3,6]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::Transpose).unwrap();
        assert_eq!((w, h), (2, 3));
        assert_eq!(&out[0..3], &px(1));
        assert_eq!(&out[3..6], &px(4));
        assert_eq!(&out[15..18], &px(6));

        // 6: Rotate90Cw -> 2x3: [4,1 / 5,2 / 6,3]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::Rotate90Cw).unwrap();
        assert_eq!((w, h), (2, 3));
        assert_eq!(&out[0..3], &px(4));
        assert_eq!(&out[3..6], &px(1));
        assert_eq!(&out[15..18], &px(3));

        // 7: Transverse -> 2x3: [6,3 / 5,2 / 4,1]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::Transverse).unwrap();
        assert_eq!((w, h), (2, 3));
        assert_eq!(&out[0..3], &px(6));
        assert_eq!(&out[3..6], &px(3));
        assert_eq!(&out[15..18], &px(1));

        // 8: Rotate270Cw -> 2x3: [3,6 / 2,5 / 1,4]
        let (w, h, out) =
            apply_exif_orientation_rgb24(3, 2, src.clone(), ExifOrientation::Rotate270Cw).unwrap();
        assert_eq!((w, h), (2, 3));
        assert_eq!(&out[0..3], &px(3));
        assert_eq!(&out[3..6], &px(6));
        assert_eq!(&out[15..18], &px(4));

        // Full JPEG decode end-to-end with EXIF Orientation 6 (16x8 -> 8x16 upright!)
        let mut img16x8 = vec![0u8; 16 * 8 * 3];
        for y in 0..8 {
            for x in 0..16 {
                let p = (y * 16 + x) * 3;
                img16x8[p] = if y < 4 { 220 } else { 30 };
                img16x8[p + 1] = 100;
                img16x8[p + 2] = 50;
            }
        }
        let base_jpg = encode_baseline_jpeg_rgb24(16, 8, &img16x8, 95).unwrap();
        let rotated_jpg = inject_app1_after_soi(
            &base_jpg,
            &build_exif_app1_payload(ExifOrientation::Rotate90Cw, false),
        );
        let (uw, uh, upright_rgb) = decode_jpeg_rgb8(&rotated_jpg).unwrap();
        assert_eq!((uw, uh), (8, 16));
        // Original bottom rows (y=4..7, R=30) become left columns (x=0..3) after 90 CW!
        let left_r = upright_rgb[(0 * 8 + 1) * 3];
        let right_r = upright_rgb[(0 * 8 + 6) * 3];
        assert!(right_r > left_r + 100, "left_r={left_r}, right_r={right_r}");
    }
}
