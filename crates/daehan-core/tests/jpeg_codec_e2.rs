// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked E2-Spine integration & adversarial tests for the pure-Rust Baseline DCT JPEG decoder
//! (`daehan-core::jpeg_codec` & `daehan-core::image_codec::{decode_image_auto, decode_data_uri_image}`).

use daehan_core::{
    decode_data_uri_image, decode_image_auto, decode_image_bytes, decode_jpeg_rgb8,
    decode_jpeg_to_rgb24, encode_base64, encode_baseline_jpeg_rgb24, encode_bmp_24,
    encode_png_rgb8, JPEG_SOI_MAGIC, MAX_CODEC_IMAGE_DIM,
};

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const DC_COUNTS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_SYMS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_COUNTS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const AC_SYMS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

fn build_test_huff_lut(counts: &[u8; 16], syms: &[u8]) -> [(u16, u8); 256] {
    let mut lut = [(0u16, 0u8); 256];
    let mut code = 0u32;
    let mut idx = 0usize;
    for bits in 1..=16 {
        let cnt = usize::from(counts[bits - 1]);
        for _ in 0..cnt {
            lut[usize::from(syms[idx])] = (code as u16, bits as u8);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }
    lut
}

fn test_fdct_8x8_q1(pixels: &[u8; 64]) -> [i32; 64] {
    let mut nat = [0i32; 64];
    for v in 0..8 {
        let cv = if v == 0 {
            core::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        for u in 0..8 {
            let cu = if u == 0 {
                core::f64::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            let mut sum = 0.0f64;
            for y in 0..8 {
                let cos_v = (((2 * y + 1) * v) as f64 * core::f64::consts::PI / 16.0).cos();
                for x in 0..8 {
                    let cos_u = (((2 * x + 1) * u) as f64 * core::f64::consts::PI / 16.0).cos();
                    sum += (f64::from(pixels[y * 8 + x]) - 128.0) * cos_u * cos_v;
                }
            }
            nat[v * 8 + u] = (0.25 * cu * cv * sum).round() as i32;
        }
    }
    let mut zz = [0i32; 64];
    for z in 0..64 {
        zz[z] = nat[ZIGZAG[z]];
    }
    zz
}

struct TestBw {
    out: Vec<u8>,
    buf: u32,
    cnt: u8,
}

impl TestBw {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            cnt: 0,
        }
    }

    fn push(&mut self, bits: u16, len: u8) {
        if len == 0 {
            return;
        }
        let mask = (1u32 << len) - 1;
        self.buf = (self.buf << len) | (u32::from(bits) & mask);
        self.cnt += len;
        while self.cnt >= 8 {
            self.cnt -= 8;
            let b = ((self.buf >> self.cnt) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn emit_rst(&mut self, rst: u8) {
        if self.cnt > 0 {
            let pad = 8 - self.cnt;
            self.push((1u16 << pad) - 1, pad);
        }
        self.out.push(0xFF);
        self.out.push(0xD0 + (rst & 7));
    }

    fn finish(mut self) -> Vec<u8> {
        if self.cnt > 0 {
            let pad = 8 - self.cnt;
            self.push((1u16 << pad) - 1, pad);
        }
        self.out
    }
}

fn cat_bits(v: i32) -> (u8, u16) {
    if v == 0 {
        return (0, 0);
    }
    let abs_v = v.unsigned_abs();
    let cat = (32 - abs_v.leading_zeros()) as u8;
    let bits = if v > 0 {
        abs_v as u16
    } else {
        (abs_v as u16) ^ ((1u16 << cat) - 1)
    };
    (cat, bits)
}

fn encode_test_block(
    bw: &mut TestBw,
    zz: &[i32; 64],
    dc_pred: &mut i32,
    dc_lut: &[(u16, u8); 256],
    ac_lut: &[(u16, u8); 256],
) {
    let diff = zz[0] - *dc_pred;
    *dc_pred = zz[0];
    let (dc_cat, dc_bits) = cat_bits(diff);
    let (hc, hl) = dc_lut[usize::from(dc_cat)];
    bw.push(hc, hl);
    bw.push(dc_bits, dc_cat);

    let mut run = 0u8;
    for &c in &zz[1..] {
        if c == 0 {
            run += 1;
        } else {
            while run >= 16 {
                let (zc, zl) = ac_lut[0xF0];
                bw.push(zc, zl);
                run -= 16;
            }
            let (cat, bits) = cat_bits(c);
            let sym = (run << 4) | cat;
            let (ac, al) = ac_lut[usize::from(sym)];
            bw.push(ac, al);
            bw.push(bits, cat);
            run = 0;
        }
    }
    if run > 0 {
        let (ec, el) = ac_lut[0x00];
        bw.push(ec, el);
    }
}

fn build_subsampled_jpeg(
    width: usize,
    height: usize,
    rgb24: &[u8],
    y_hs: u8,
    y_vs: u8,
    grayscale: bool,
    dri: u16,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&JPEG_SOI_MAGIC);
    out.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x06, b't', b'e', b's', b't']);
    if dri > 0 {
        out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
        out.extend_from_slice(&dri.to_be_bytes());
    }
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    out.extend_from_slice(&[1u8; 64]);

    if grayscale {
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8]);
        out.extend_from_slice(&(height as u16).to_be_bytes());
        out.extend_from_slice(&(width as u16).to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0]);
    } else {
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 17, 8]);
        out.extend_from_slice(&(height as u16).to_be_bytes());
        out.extend_from_slice(&(width as u16).to_be_bytes());
        out.extend_from_slice(&[3, 1, (y_hs << 4) | y_vs, 0, 2, 0x11, 0, 3, 0x11, 0]);
    }

    let dc_len = 2 + 1 + 16 + DC_SYMS.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(dc_len as u16).to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&DC_COUNTS);
    out.extend_from_slice(&DC_SYMS);

    let ac_len = 2 + 1 + 16 + AC_SYMS.len();
    out.extend_from_slice(&[0xFF, 0xC4]);
    out.extend_from_slice(&(ac_len as u16).to_be_bytes());
    out.push(0x10);
    out.extend_from_slice(&AC_COUNTS);
    out.extend_from_slice(&AC_SYMS);

    if grayscale {
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0x00, 63, 0x00]);
    } else {
        out.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 63, 0x00,
        ]);
    }

    let dc_lut = build_test_huff_lut(&DC_COUNTS, &DC_SYMS);
    let ac_lut = build_test_huff_lut(&AC_COUNTS, &AC_SYMS);
    let mut bw = TestBw::new();
    let mut dc_preds = [0i32; 3];
    let hs = usize::from(if grayscale { 1 } else { y_hs });
    let vs = usize::from(if grayscale { 1 } else { y_vs });
    let mcu_cols = width.div_ceil(hs * 8);
    let mcu_rows = height.div_ceil(vs * 8);
    let total_mcus = mcu_cols * mcu_rows;
    let mut mcu_idx = 0usize;
    let mut rst = 0u8;

    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            for vy in 0..vs {
                for hx in 0..hs {
                    let mut y_blk = [0u8; 64];
                    for r in 0..8 {
                        let py = ((my * vs + vy) * 8 + r).min(height - 1);
                        for c in 0..8 {
                            let px = ((mx * hs + hx) * 8 + c).min(width - 1);
                            let off = (py * width + px) * 3;
                            let (rf, gf, bf) = (
                                f32::from(rgb24[off]),
                                f32::from(rgb24[off + 1]),
                                f32::from(rgb24[off + 2]),
                            );
                            y_blk[r * 8 + c] =
                                (0.299 * rf + 0.587 * gf + 0.114 * bf).round().clamp(0.0, 255.0)
                                    as u8;
                        }
                    }
                    let zz = test_fdct_8x8_q1(&y_blk);
                    encode_test_block(&mut bw, &zz, &mut dc_preds[0], &dc_lut, &ac_lut);
                }
            }
            if !grayscale {
                let mut cb_blk = [128u8; 64];
                let mut cr_blk = [128u8; 64];
                for r in 0..8 {
                    for c in 0..8 {
                        let mut cb_acc = 0.0f32;
                        let mut cr_acc = 0.0f32;
                        for dy in 0..vs {
                            let py = (my * vs * 8 + r * vs + dy).min(height - 1);
                            for dx in 0..hs {
                                let px = (mx * hs * 8 + c * hs + dx).min(width - 1);
                                let off = (py * width + px) * 3;
                                let (rf, gf, bf) = (
                                    f32::from(rgb24[off]),
                                    f32::from(rgb24[off + 1]),
                                    f32::from(rgb24[off + 2]),
                                );
                                cb_acc += -0.168_736 * rf - 0.331_264 * gf + 0.5 * bf + 128.0;
                                cr_acc += 0.5 * rf - 0.418_688 * gf - 0.081_312 * bf + 128.0;
                            }
                        }
                        let inv_area = 1.0 / ((hs * vs) as f32);
                        cb_blk[r * 8 + c] = (cb_acc * inv_area).round().clamp(0.0, 255.0) as u8;
                        cr_blk[r * 8 + c] = (cr_acc * inv_area).round().clamp(0.0, 255.0) as u8;
                    }
                }
                let cb_zz = test_fdct_8x8_q1(&cb_blk);
                let cr_zz = test_fdct_8x8_q1(&cr_blk);
                encode_test_block(&mut bw, &cb_zz, &mut dc_preds[1], &dc_lut, &ac_lut);
                encode_test_block(&mut bw, &cr_zz, &mut dc_preds[2], &dc_lut, &ac_lut);
            }
            mcu_idx += 1;
            if dri > 0 && mcu_idx < total_mcus && mcu_idx % usize::from(dri) == 0 {
                bw.emit_rst(rst);
                rst = (rst + 1) & 7;
                dc_preds = [0; 3];
            }
        }
    }
    out.extend_from_slice(&bw.finish());
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[test]
fn test_jpeg_roundtrip_444_420_422_440_grayscale_and_dri_wraparound() {
    let (w, h) = (33usize, 19usize);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 3;
            rgb[off] = ((x * 255) / w) as u8;
            rgb[off + 1] = ((y * 255) / h) as u8;
            rgb[off + 2] = (((x + y) * 7) % 256) as u8;
        }
    }

    // 1. Standard 4:4:4 JFIF roundtrip + magic check (`0xFF 0xD8 0xFF`)
    let jpg_444 = encode_baseline_jpeg_rgb24(w, h, &rgb, 95).expect("encode 4:4:4");
    assert_eq!(&jpg_444[0..3], &[0xFF, 0xD8, 0xFF]);
    let (dw, dh, dec_444) = decode_jpeg_rgb8(&jpg_444).expect("decode 4:4:4");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(
        decode_jpeg_to_rgb24(&jpg_444).expect("alias decode"),
        (dw, dh, dec_444.clone())
    );
    let mae_444: f64 = rgb
        .iter()
        .zip(dec_444.iter())
        .map(|(&a, &b)| f64::from(a.abs_diff(b)))
        .sum::<f64>()
        / (rgb.len() as f64);
    assert!(mae_444 < 2.5, "4:4:4 JPEG MAE too high: {mae_444}");

    // 2. 4:2:0 subsampling + DRI=1 (exercises RST0..RST7 wraparound)
    let jpg_420 = build_subsampled_jpeg(w, h, &rgb, 2, 2, false, 1);
    let (dw2, dh2, dec_420) = decode_jpeg_rgb8(&jpg_420).expect("decode 4:2:0 + DRI=1");
    assert_eq!((dw2, dh2), (w, h));
    let mae_420: f64 = rgb
        .iter()
        .zip(dec_420.iter())
        .map(|(&a, &b)| f64::from(a.abs_diff(b)))
        .sum::<f64>()
        / (rgb.len() as f64);
    assert!(mae_420 < 4.5, "4:2:0 JPEG MAE too high: {mae_420}");

    // 3. 4:2:2 horizontal and 4:4:0 vertical chroma subsampling
    let jpg_422 = build_subsampled_jpeg(w, h, &rgb, 2, 1, false, 0);
    let (dw3, dh3, dec_422) = decode_jpeg_rgb8(&jpg_422).expect("decode 4:2:2");
    assert_eq!((dw3, dh3, dec_422.len()), (w, h, w * h * 3));

    let jpg_440 = build_subsampled_jpeg(w, h, &rgb, 1, 2, false, 0);
    let (dw4, dh4, dec_440) = decode_jpeg_rgb8(&jpg_440).expect("decode 4:4:0");
    assert_eq!((dw4, dh4, dec_440.len()), (w, h, w * h * 3));

    // 4. 1-channel Grayscale + DRI=3 + exact f64 DCT oracle precision
    let mut gray_rgb = vec![0u8; 16 * 16 * 3];
    for i in 0..(16 * 16) {
        let v = (i as u8).wrapping_mul(17);
        gray_rgb[i * 3] = v;
        gray_rgb[i * 3 + 1] = v;
        gray_rgb[i * 3 + 2] = v;
    }
    let jpg_gray = build_subsampled_jpeg(16, 16, &gray_rgb, 1, 1, true, 3);
    let (gw, gh, dec_gray) = decode_jpeg_rgb8(&jpg_gray).expect("decode Grayscale");
    assert_eq!((gw, gh), (16, 16));
    let max_gray_diff = gray_rgb
        .iter()
        .zip(dec_gray.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(max_gray_diff <= 2, "Grayscale Q=1 max diff {max_gray_diff} > 2");

    // 5. 1x1 edge dimension roundtrip
    let px1 = vec![200u8, 40, 110];
    let jpg_1x1 = encode_baseline_jpeg_rgb24(1, 1, &px1, 95).expect("encode 1x1");
    let (w1, h1, dec_1x1) = decode_jpeg_rgb8(&jpg_1x1).expect("decode 1x1");
    assert_eq!((w1, h1), (1, 1));
    assert!(dec_1x1[0].abs_diff(200) <= 3 && dec_1x1[1].abs_diff(40) <= 3 && dec_1x1[2].abs_diff(110) <= 3);
}

#[test]
fn test_decode_image_auto_and_data_uri_jpeg_png_bmp_spine() {
    let rgb = vec![120u8; 8 * 8 * 3];
    let jpg = encode_baseline_jpeg_rgb24(8, 8, &rgb, 95).expect("encode jpeg");
    let (w, h, dec) = decode_image_auto(&jpg).expect("decode_image_auto JPEG");
    assert_eq!((w, h), (8, 8));
    assert!(dec.iter().all(|&v| v.abs_diff(120) <= 2));
    assert_eq!(decode_image_bytes(&jpg).expect("decode_image_bytes"), (w, h, dec.clone()));

    let uri_jpeg = format!("data:image/jpeg;base64,{}", encode_base64(&jpg));
    assert_eq!(
        decode_data_uri_image(&uri_jpeg).expect("data:image/jpeg"),
        (w, h, dec.clone())
    );
    let uri_jpg = format!("data:image/jpg;base64,{}", encode_base64(&jpg));
    assert_eq!(decode_data_uri_image(&uri_jpg).expect("data:image/jpg"), (w, h, dec));

    // Verify PNG & BMP continue working cleanly through decode_image_auto + decode_data_uri_image
    let small_rgb = vec![10, 20, 30, 40, 50, 60];
    let png = encode_png_rgb8(2, 1, &small_rgb);
    assert_eq!(decode_image_auto(&png).expect("auto PNG"), (2, 1, small_rgb.clone()));
    let png_uri = format!("data:image/png;base64,{}", encode_base64(&png));
    assert_eq!(decode_data_uri_image(&png_uri).expect("URI PNG"), (2, 1, small_rgb.clone()));

    let bmp = encode_bmp_24(2, 1, &small_rgb);
    assert_eq!(decode_image_auto(&bmp).expect("auto BMP"), (2, 1, small_rgb.clone()));
    let bmp_uri = format!("data:image/bmp;base64,{}", encode_base64(&bmp));
    assert_eq!(decode_data_uri_image(&bmp_uri).expect("URI BMP"), (2, 1, small_rgb));
}

#[test]
fn test_jpeg_adversarial_malformed_truncated_oversized_zero_dim_fail_closed() {
    // 1. Empty / invalid magic
    assert!(decode_jpeg_rgb8(&[]).is_err());
    assert!(decode_jpeg_rgb8(&[0xFF, 0xD8]).is_err());
    assert!(decode_jpeg_rgb8(&[0x89, b'P', b'N', b'G', 0, 0, 0, 0]).is_err());

    // 2. Progressive SOF2 (0xFFC2) explicitly rejected fail-closed
    let prog = [
        0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x0B, 8, 0x00, 16, 0x00, 16, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    let err_prog = decode_jpeg_rgb8(&prog).unwrap_err();
    assert!(err_prog.contains("SOF2"), "expected SOF2 error, got: {err_prog}");

    // 3. Zero dimensions (`0x16` and `16x0`) rejected fail-closed
    let zero_h = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x00, 0x00, 0x00, 16, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    let zero_w = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x00, 16, 0x00, 0x00, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    assert!(decode_jpeg_rgb8(&zero_h).unwrap_err().contains("outside supported"));
    assert!(decode_jpeg_rgb8(&zero_w).unwrap_err().contains("outside supported"));

    // 4. Oversized > 4096x4096 (`4097x16`, `16x4097`) rejected fail-closed before allocation
    let over = (MAX_CODEC_IMAGE_DIM + 1) as u16;
    let [oh, ol] = over.to_be_bytes();
    let huge_h = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, oh, ol, 0x00, 16, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    let huge_w = [
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x00, 16, oh, ol, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    assert!(decode_jpeg_rgb8(&huge_h).unwrap_err().contains("outside supported"));
    assert!(decode_jpeg_rgb8(&huge_w).unwrap_err().contains("outside supported"));

    // 5. Truncated streams at every critical offset (missing EOI, truncated entropy, truncated header)
    let valid = encode_baseline_jpeg_rgb24(8, 8, &[90u8; 8 * 8 * 3], 85).expect("valid jpeg");
    for cut in [3usize, 10, 40, valid.len() - 4, valid.len() - 2, valid.len() - 1] {
        assert!(
            decode_jpeg_rgb8(&valid[..cut]).is_err(),
            "truncated JPEG at byte {cut} must fail closed"
        );
    }

    // 6. Oversubscribed DHT Huffman table (3 codes of length 1 > 2^1)
    let bad_dht = [
        0xFF, 0xD8, 0xFF, 0xC4, 0x00, 22, 0x00, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        2, 3, 0xFF, 0xD9,
    ];
    assert!(decode_jpeg_rgb8(&bad_dht).unwrap_err().contains("oversubscribed"));

    // 7. Zero quantization entry in DQT rejected fail-closed
    let mut bad_dqt = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00];
    bad_dqt.extend_from_slice(&[0u8; 64]);
    bad_dqt.extend_from_slice(&[0xFF, 0xD9]);
    assert!(decode_jpeg_rgb8(&bad_dqt).unwrap_err().contains("zero quantization"));

    // 8. Non-base64 / bad MIME data URI rejected fail-closed
    assert!(decode_data_uri_image("data:image/jpeg,notbase64").is_err());
    assert!(decode_data_uri_image("data:text/plain;base64,SGVsbG8=").is_err());
    assert!(encode_baseline_jpeg_rgb24(0, 8, &[], 90).is_err());
    assert!(encode_baseline_jpeg_rgb24(8, 8, &[0u8; 10], 90).is_err());

    // 9. RgbImage::from_image_bytes & from_data_uri route Baseline JPEG via canonical decode_image_auto
    let rgb_img = daehan_core::RgbImage::from_image_bytes(&valid).expect("RgbImage::from_image_bytes(JPEG)");
    assert_eq!((rgb_img.width, rgb_img.height), (8, 8));
    let uri = format!("data:image/jpeg;base64,{}", daehan_core::encode_base64(&valid));
    let uri_img = daehan_core::RgbImage::from_data_uri(&uri).expect("RgbImage::from_data_uri(JPEG)");
    assert_eq!((uri_img.width, uri_img.height), (8, 8));
}
