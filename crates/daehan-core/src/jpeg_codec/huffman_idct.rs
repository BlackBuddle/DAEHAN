// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust Baseline DCT JPEG (`ITU-T T.81`) Huffman tables, byte-stuffed entropy reader/writer,
//! separable 8x8 2D IDCT/FDCT butterflies, and JFIF Q16 YCbCr -> RGB24 conversion (`0` unsafe).

/// Zig-zag scan index (`0..64`) -> row-major natural `8x8` DCT coefficient index (`row * 8 + col`).
pub(super) const ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub(super) const STD_LUMA_QTABLE_NATURAL: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

pub(super) const STD_DC_LUMA_COUNTS: [u8; 16] =
    [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
pub(super) const STD_DC_LUMA_SYMS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

pub(super) const STD_AC_LUMA_COUNTS: [u8; 16] =
    [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
pub(super) const STD_AC_LUMA_SYMS: [u8; 162] = [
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

const C_INV_2SQRT2: f32 = 0.353_553_38; // 0.5 * cos(4*pi/16) = 1 / (2*sqrt(2))
const C1: f32 = 0.490_392_63; // 0.5 * cos(1*pi/16)
const C2: f32 = 0.461_939_75; // 0.5 * cos(2*pi/16)
const C3: f32 = 0.415_734_8; // 0.5 * cos(3*pi/16)
const C5: f32 = 0.277_785_12; // 0.5 * cos(5*pi/16)
const C6: f32 = 0.191_341_71; // 0.5 * cos(6*pi/16)
const C7: f32 = 0.097_545_16; // 0.5 * cos(7*pi/16)

#[inline]
fn idct_1d_8(f: [f32; 8]) -> [f32; 8] {
    if f[1..].iter().all(|&v| v == 0.0) {
        return [f[0] * C_INV_2SQRT2; 8];
    }
    let (t0, t4) = (f[0] * C_INV_2SQRT2, f[4] * C_INV_2SQRT2);
    let (p0, p1) = (t0 + t4, t0 - t4);
    let (q0, q1) = (C2 * f[2] + C6 * f[6], C6 * f[2] - C2 * f[6]);
    let (e0, e1, e2, e3) = (p0 + q0, p1 + q1, p1 - q1, p0 - q0);

    let o0 = C1 * f[1] + C3 * f[3] + C5 * f[5] + C7 * f[7];
    let o1 = C3 * f[1] - C7 * f[3] - C1 * f[5] - C5 * f[7];
    let o2 = C5 * f[1] - C1 * f[3] + C7 * f[5] + C3 * f[7];
    let o3 = C7 * f[1] - C5 * f[3] + C3 * f[5] - C1 * f[7];

    [e0 + o0, e1 + o1, e2 + o2, e3 + o3, e3 - o3, e2 - o2, e1 - o1, e0 - o0]
}

pub(super) fn idct_8x8_to_u8(coeffs: &[i32; 64], out_block: &mut [u8; 64]) {
    let mut tmp = [[0.0f32; 8]; 8];
    for r in 0..8 {
        let b = r * 8;
        let row_in = [
            coeffs[b] as f32, coeffs[b + 1] as f32, coeffs[b + 2] as f32, coeffs[b + 3] as f32,
            coeffs[b + 4] as f32, coeffs[b + 5] as f32, coeffs[b + 6] as f32, coeffs[b + 7] as f32,
        ];
        tmp[r] = idct_1d_8(row_in);
    }
    for c in 0..8 {
        let col_in = [
            tmp[0][c], tmp[1][c], tmp[2][c], tmp[3][c], tmp[4][c], tmp[5][c], tmp[6][c], tmp[7][c],
        ];
        let col_out = idct_1d_8(col_in);
        for r in 0..8 {
            out_block[r * 8 + c] = (col_out[r] + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[derive(Clone)]
pub(super) struct JpegHuffmanTable {
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_offset: [i32; 17],
    symbols: Vec<u8>,
    /// Fast 8-bit MSB lookup: `(symbol, code_bit_len)`; `code_bit_len == 0` means `> 8` bits.
    fast_lut: [(u8, u8); 256],
}

impl JpegHuffmanTable {
    pub(super) fn from_counts_and_symbols(
        counts_1_to_16: &[u8; 16],
        syms: &[u8],
    ) -> Result<Self, String> {
        let mut min_code = [-1i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0i32; 17];
        let mut fast_lut = [(0u8, 0u8); 256];

        let mut code: u32 = 0;
        let mut idx = 0usize;
        for bits in 1..=16 {
            let cnt = usize::from(counts_1_to_16[bits - 1]);
            if cnt > 0 {
                if code.saturating_add(cnt as u32) > (1u32 << bits) {
                    return Err("oversubscribed JPEG DHT Huffman table".to_owned());
                }
                min_code[bits] = code as i32;
                max_code[bits] = (code + (cnt as u32) - 1) as i32;
                val_offset[bits] = (idx as i32) - (code as i32);
                if bits <= 8 {
                    let pad = 8 - bits;
                    for k in 0..cnt {
                        let c = (code + (k as u32)) as usize;
                        let sym = syms[idx + k];
                        let base = c << pad;
                        for fill in 0..(1usize << pad) {
                            fast_lut[base + fill] = (sym, bits as u8);
                        }
                    }
                }
                code += cnt as u32;
                idx += cnt;
            }
            code <<= 1;
        }
        Ok(Self {
            min_code,
            max_code,
            val_offset,
            symbols: syms.to_vec(),
            fast_lut,
        })
    }
}

pub(super) struct EntropyBitReader<'a> {
    data: &'a [u8],
    pub(super) pos: usize,
    bit_buf: u64,
    bit_count: u32,
    hit_marker: Option<u8>,
}

impl<'a> EntropyBitReader<'a> {
    pub(super) fn new(data: &'a [u8], start_pos: usize) -> Self {
        Self {
            data,
            pos: start_pos,
            bit_buf: 0,
            bit_count: 0,
            hit_marker: None,
        }
    }

    fn refill(&mut self, min_bits: u32) -> Result<(), String> {
        while self.bit_count < min_bits && self.hit_marker.is_none() {
            if self.pos >= self.data.len() {
                break;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b != 0xFF {
                self.bit_buf = (self.bit_buf << 8) | u64::from(b);
                self.bit_count += 8;
            } else {
                while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                    self.pos += 1;
                }
                if self.pos >= self.data.len() {
                    return Err("truncated 0xFF escape in JPEG entropy stream".to_owned());
                }
                let next = self.data[self.pos];
                if next == 0x00 {
                    self.pos += 1;
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_count += 8;
                } else {
                    self.pos -= 1;
                    self.hit_marker = Some(next);
                    break;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.refill(n)?;
        if self.bit_count < n {
            return Err("unexpected end of JPEG entropy scan data".to_owned());
        }
        self.bit_count -= n;
        let val = ((self.bit_buf >> self.bit_count) & ((1u64 << n) - 1)) as u32;
        Ok(val)
    }

    #[inline]
    fn decode_huffman(&mut self, tbl: &JpegHuffmanTable) -> Result<u8, String> {
        self.refill(16)?;
        if self.bit_count >= 8 {
            let peek8 = ((self.bit_buf >> (self.bit_count - 8)) & 0xFF) as usize;
            let (sym, len) = tbl.fast_lut[peek8];
            if len > 0 {
                self.bit_count -= u32::from(len);
                return Ok(sym);
            }
        }
        let mut code: i32 = 0;
        for bits in 1..=16 {
            let bit = self.read_bits(1)? as i32;
            code = (code << 1) | bit;
            let max_c = tbl.max_code[bits];
            if max_c >= 0 && code <= max_c && code >= tbl.min_code[bits] {
                let sym_idx = (code + tbl.val_offset[bits]) as usize;
                return Ok(tbl.symbols[sym_idx]);
            }
        }
        Err("invalid Huffman code in JPEG scan".to_owned())
    }

    pub(super) fn consume_restart_marker(&mut self, expected_rst: u8) -> Result<(), String> {
        self.bit_buf = 0;
        self.bit_count = 0;
        self.hit_marker = None;
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err("missing expected JPEG RSTm restart marker".to_owned());
        }
        let marker = self.data[self.pos];
        self.pos += 1;
        if !(0xD0..=0xD7).contains(&marker) || (marker - 0xD0) != expected_rst {
            return Err(format!(
                "JPEG restart marker mismatch: got 0xFF{marker:02X}, expected RST{expected_rst}"
            ));
        }
        Ok(())
    }
}

#[inline]
fn receive_extend(raw_bits: u32, size: u32) -> i32 {
    if size == 0 {
        return 0;
    }
    let half = 1i32 << (size - 1);
    let v = raw_bits as i32;
    if v < half {
        v - ((1i32 << size) - 1)
    } else {
        v
    }
}

pub(super) fn decode_block_8x8(
    reader: &mut EntropyBitReader<'_>,
    dc_tbl: &JpegHuffmanTable,
    ac_tbl: &JpegHuffmanTable,
    qtable: &[i32; 64],
    dc_pred: &mut i32,
    out_pixels: &mut [u8; 64],
) -> Result<(), String> {
    let mut coeffs = [0i32; 64];
    let dc_cat = reader.decode_huffman(dc_tbl)?;
    if dc_cat > 11 {
        return Err(format!("invalid Baseline JPEG DC category {dc_cat} > 11"));
    }
    let dc_bits = reader.read_bits(u32::from(dc_cat))?;
    let dc_diff = receive_extend(dc_bits, u32::from(dc_cat));
    *dc_pred = dc_pred.wrapping_add(dc_diff);
    coeffs[0] = dc_pred.saturating_mul(qtable[0]);

    let mut k = 1usize;
    while k < 64 {
        let rs = reader.decode_huffman(ac_tbl)?;
        if rs == 0x00 {
            break;
        }
        if rs == 0xF0 {
            k += 16;
            if k > 64 {
                return Err("JPEG ZRL run overflows 64 DCT coefficients".to_owned());
            }
            continue;
        }
        let run = usize::from(rs >> 4);
        let size = u32::from(rs & 0x0F);
        if size == 0 || size > 10 {
            return Err(format!("invalid Baseline JPEG AC symbol 0x{rs:02X}"));
        }
        k += run;
        if k >= 64 {
            return Err("JPEG AC zero-run overflows 64 DCT coefficients".to_owned());
        }
        let ac_bits = reader.read_bits(size)?;
        let ac_val = receive_extend(ac_bits, size);
        let nat_idx = ZIGZAG_TO_NATURAL[k];
        coeffs[nat_idx] = ac_val.saturating_mul(qtable[nat_idx]);
        k += 1;
    }

    idct_8x8_to_u8(&coeffs, out_pixels);
    Ok(())
}

#[inline]
pub(super) fn ycbcr_to_rgb_pixel(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let yy = i32::from(y) << 16;
    let cbi = i32::from(cb) - 128;
    let cri = i32::from(cr) - 128;
    let r = ((yy + 91_881 * cri + 32_768) >> 16).clamp(0, 255) as u8;
    let g = ((yy - 22_554 * cbi - 46_802 * cri + 32_768) >> 16).clamp(0, 255) as u8;
    let b = ((yy + 116_130 * cbi + 32_768) >> 16).clamp(0, 255) as u8;
    [r, g, b]
}

pub(super) fn build_huff_encode_lut(counts: &[u8; 16], syms: &[u8]) -> [(u16, u8); 256] {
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

fn fdct_1d_8(s: [f32; 8]) -> [f32; 8] {
    let (s07, s16, s25, s34) = (s[0] + s[7], s[1] + s[6], s[2] + s[5], s[3] + s[4]);
    let (d07, d16, d25, d34) = (s[0] - s[7], s[1] - s[6], s[2] - s[5], s[3] - s[4]);
    let (e0, e3, e1, e2) = (s07 + s34, s07 - s34, s16 + s25, s16 - s25);
    let (f0, f4) = (C_INV_2SQRT2 * (e0 + e1), C_INV_2SQRT2 * (e0 - e1));
    let (f2, f6) = (C2 * e3 + C6 * e2, C6 * e3 - C2 * e2);
    let f1 = C1 * d07 + C3 * d16 + C5 * d25 + C7 * d34;
    let f3 = C3 * d07 - C7 * d16 - C1 * d25 - C5 * d34;
    let f5 = C5 * d07 - C1 * d16 + C7 * d25 + C3 * d34;
    let f7 = C7 * d07 - C5 * d16 + C3 * d25 - C1 * d34;
    [f0, f1, f2, f3, f4, f5, f6, f7]
}

pub(super) fn fdct_8x8_quantize(pixels: &[u8; 64], qtable_nat: &[u8; 64]) -> [i32; 64] {
    let mut tmp = [[0.0f32; 8]; 8];
    for r in 0..8 {
        let b = r * 8;
        tmp[r] = fdct_1d_8([
            f32::from(pixels[b]) - 128.0, f32::from(pixels[b + 1]) - 128.0,
            f32::from(pixels[b + 2]) - 128.0, f32::from(pixels[b + 3]) - 128.0,
            f32::from(pixels[b + 4]) - 128.0, f32::from(pixels[b + 5]) - 128.0,
            f32::from(pixels[b + 6]) - 128.0, f32::from(pixels[b + 7]) - 128.0,
        ]);
    }
    let mut nat = [0i32; 64];
    for c in 0..8 {
        let col = fdct_1d_8([
            tmp[0][c], tmp[1][c], tmp[2][c], tmp[3][c], tmp[4][c], tmp[5][c], tmp[6][c], tmp[7][c],
        ]);
        for r in 0..8 {
            let idx = r * 8 + c;
            nat[idx] = (col[r] / f32::from(qtable_nat[idx])).round() as i32;
        }
    }
    let mut zz = [0i32; 64];
    for z in 0..64 {
        zz[z] = nat[ZIGZAG_TO_NATURAL[z]];
    }
    zz
}

pub(super) struct EntropyBitWriter {
    out: Vec<u8>,
    bit_buf: u32,
    bit_count: u8,
}

impl EntropyBitWriter {
    pub(super) fn new() -> Self {
        Self {
            out: Vec::new(),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    pub(super) fn push_bits(&mut self, bits: u16, len: u8) {
        if len == 0 {
            return;
        }
        let mask = (1u32 << len) - 1;
        self.bit_buf = (self.bit_buf << len) | (u32::from(bits) & mask);
        self.bit_count += len;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            let byte = ((self.bit_buf >> self.bit_count) & 0xFF) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    pub(super) fn finish(mut self) -> Vec<u8> {
        if self.bit_count > 0 {
            let pad = 8 - self.bit_count;
            self.push_bits((1u16 << pad) - 1, pad);
        }
        self.out
    }
}

#[inline]
fn magnitude_category_and_bits(v: i32) -> (u8, u16) {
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

pub(super) fn encode_block_zz(
    bw: &mut EntropyBitWriter,
    zz: &[i32; 64],
    dc_pred: &mut i32,
    dc_lut: &[(u16, u8); 256],
    ac_lut: &[(u16, u8); 256],
) {
    let diff = zz[0] - *dc_pred;
    *dc_pred = zz[0];
    let (dc_cat, dc_bits) = magnitude_category_and_bits(diff);
    let (hc, hl) = dc_lut[usize::from(dc_cat)];
    bw.push_bits(hc, hl);
    bw.push_bits(dc_bits, dc_cat);

    let mut zero_run = 0u8;
    for &coef in &zz[1..] {
        if coef == 0 {
            zero_run += 1;
        } else {
            while zero_run >= 16 {
                let (zc, zl) = ac_lut[0xF0];
                bw.push_bits(zc, zl);
                zero_run -= 16;
            }
            let (cat, bits) = magnitude_category_and_bits(coef);
            let sym = (zero_run << 4) | cat;
            let (ac, al) = ac_lut[usize::from(sym)];
            bw.push_bits(ac, al);
            bw.push_bits(bits, cat);
            zero_run = 0;
        }
    }
    if zero_run > 0 {
        let (ec, el) = ac_lut[0x00];
        bw.push_bits(ec, el);
    }
}
