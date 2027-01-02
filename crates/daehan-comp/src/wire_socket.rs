// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust Wayland binary wire framing (`8 B` header + 4-byte aligned payload),
//! `DHC1` CRC32C control framing, and `AF_UNIX` / in-memory `SimWireBus` transport
//! (`0` unsafe, `0` `std::net`, `0` external crates).

use core::fmt;
use std::collections::VecDeque;

use daehan_contract::comp_wire::{COMP_WIRE_MAGIC, COMP_WIRE_VERSION};
use daehan_contract::crypto::crc32c;

/// Fixed Wayland wire header byte size (`object_id: u32` + `size_and_opcode: u32`).
pub const WAYLAND_WIRE_HEADER_BYTES: usize = 8;
/// Maximum allowed Wayland wire message byte size (aligned to 4 bytes, `< 64 KiB`).
pub const WAYLAND_WIRE_MAX_MSG_BYTES: usize = 65_532;
/// Maximum string length decoded from a single Wayland wire argument.
pub const WAYLAND_WIRE_MAX_STRING_BYTES: usize = 4_096;
/// Maximum `DHC1` control frame payload size (`64 KiB`).
pub const DHC1_MAX_PAYLOAD_BYTES: usize = 65_536;

/// Fail-closed errors from Wayland wire or `DHC1` frame encoding/decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    MessageTooLarge { bytes: usize, max: usize },
    TruncatedHeader { available: usize },
    InvalidLength { size: usize },
    UnalignedLength { size: usize },
    TruncatedPayload { expected: usize, available: usize },
    InvalidUtf8,
    MissingNulTerminator,
    StringTooLong { len: usize, max: usize },
    InvalidMagic { got: [u8; 4] },
    UnsupportedVersion { got: u16 },
    CrcMismatch { expected: u32, actual: u32 },
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MessageTooLarge { bytes, max } => {
                write!(f, "wire message too large ({bytes} > {max})")
            }
            Self::TruncatedHeader { available } => {
                write!(f, "truncated wire header ({available} < {WAYLAND_WIRE_HEADER_BYTES} B)")
            }
            Self::InvalidLength { size } => write!(f, "invalid wire message length ({size} B)"),
            Self::UnalignedLength { size } => {
                write!(f, "unaligned wire message length ({size} B not multiple of 4)")
            }
            Self::TruncatedPayload {
                expected,
                available,
            } => write!(f, "truncated wire payload ({available} < {expected} B)"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 string in wire argument"),
            Self::MissingNulTerminator => write!(f, "Wayland wire string missing NUL terminator"),
            Self::StringTooLong { len, max } => {
                write!(f, "Wayland wire string too long ({len} > {max})")
            }
            Self::InvalidMagic { got } => write!(f, "invalid DHC1 frame magic {got:?}"),
            Self::UnsupportedVersion { got } => write!(f, "unsupported DHC1 version {got}"),
            Self::CrcMismatch { expected, actual } => {
                write!(f, "DHC1 CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})")
            }
        }
    }
}

impl std::error::Error for WireError {}

/// Single Wayland binary wire message with optional attached file descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireMessage {
    pub object_id: u32,
    pub opcode: u16,
    pub payload: Vec<u8>,
    pub fds: Vec<i32>,
}

impl WireMessage {
    #[must_use]
    pub fn new(object_id: u32, opcode: u16, payload: Vec<u8>) -> Self {
        Self {
            object_id,
            opcode,
            payload,
            fds: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_fds(object_id: u32, opcode: u16, payload: Vec<u8>, fds: Vec<i32>) -> Self {
        Self {
            object_id,
            opcode,
            payload,
            fds,
        }
    }

    /// Encodes into canonical 4-byte aligned Wayland wire bytes (`[obj_id][size<<16|op][payload+pad]`).
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        let padded_payload = align4(self.payload.len());
        let total = WAYLAND_WIRE_HEADER_BYTES
            .checked_add(padded_payload)
            .ok_or(WireError::MessageTooLarge {
                bytes: usize::MAX,
                max: WAYLAND_WIRE_MAX_MSG_BYTES,
            })?;
        if total > WAYLAND_WIRE_MAX_MSG_BYTES {
            return Err(WireError::MessageTooLarge {
                bytes: total,
                max: WAYLAND_WIRE_MAX_MSG_BYTES,
            });
        }
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&self.object_id.to_le_bytes());
        let size_and_opcode = ((total as u32) << 16) | u32::from(self.opcode);
        out.extend_from_slice(&size_and_opcode.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out.resize(total, 0u8);
        Ok(out)
    }

    /// Decodes a single Wayland wire message from `bytes`, returning `(message, consumed_bytes)`.
    pub fn decode_one(bytes: &[u8], fds: Vec<i32>) -> Result<(Self, usize), WireError> {
        if bytes.len() < WAYLAND_WIRE_HEADER_BYTES {
            return Err(WireError::TruncatedHeader {
                available: bytes.len(),
            });
        }
        let object_id = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let size_and_op = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let total_size = (size_and_op >> 16) as usize;
        let opcode = (size_and_op & 0xFFFF) as u16;
        if total_size < WAYLAND_WIRE_HEADER_BYTES || total_size > WAYLAND_WIRE_MAX_MSG_BYTES {
            return Err(WireError::InvalidLength { size: total_size });
        }
        if total_size % 4 != 0 {
            return Err(WireError::UnalignedLength { size: total_size });
        }
        if bytes.len() < total_size {
            return Err(WireError::TruncatedPayload {
                expected: total_size,
                available: bytes.len(),
            });
        }
        let payload = bytes[WAYLAND_WIRE_HEADER_BYTES..total_size].to_vec();
        Ok((
            Self {
                object_id,
                opcode,
                payload,
                fds,
            },
            total_size,
        ))
    }
}

/// Safe builder for 4-byte aligned Wayland wire arguments.
#[derive(Debug, Default, Clone)]
pub struct WirePayloadWriter {
    buf: Vec<u8>,
}

impl WirePayloadWriter {
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn put_u32(&mut self, v: u32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn put_i32(&mut self, v: i32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn put_u64(&mut self, v: u64) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// Appends a Wayland string (`u32 len_with_nul` + UTF-8 bytes + `\0` + 4-byte padding).
    pub fn put_str(&mut self, s: &str) -> &mut Self {
        let len_with_nul = (s.len() + 1) as u32;
        self.put_u32(len_with_nul);
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0u8);
        let pad = align4(self.buf.len()) - self.buf.len();
        self.buf.resize(self.buf.len() + pad, 0u8);
        self
    }

    /// Appends a Wayland byte array (`u32 len` + bytes + 4-byte padding).
    pub fn put_array(&mut self, data: &[u8]) -> &mut Self {
        self.put_u32(data.len() as u32);
        self.buf.extend_from_slice(data);
        let pad = align4(self.buf.len()) - self.buf.len();
        self.buf.resize(self.buf.len() + pad, 0u8);
        self
    }

    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

/// Safe reader for 4-byte aligned Wayland wire arguments.
#[derive(Debug, Clone)]
pub struct WirePayloadReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WirePayloadReader<'a> {
    #[must_use]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn get_u32(&mut self) -> Result<u32, WireError> {
        let end = self.pos.saturating_add(4);
        if end > self.buf.len() {
            return Err(WireError::TruncatedPayload {
                expected: end,
                available: self.buf.len(),
            });
        }
        let v = u32::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos = end;
        Ok(v)
    }

    pub fn get_i32(&mut self) -> Result<i32, WireError> {
        Ok(self.get_u32()? as i32)
    }

    pub fn get_u64(&mut self) -> Result<u64, WireError> {
        let lo = u64::from(self.get_u32()?);
        let hi = u64::from(self.get_u32()?);
        Ok(lo | (hi << 32))
    }

    pub fn get_str(&mut self) -> Result<String, WireError> {
        let len_with_nul = self.get_u32()? as usize;
        if len_with_nul == 0 {
            return Ok(String::new());
        }
        if len_with_nul > WAYLAND_WIRE_MAX_STRING_BYTES {
            return Err(WireError::StringTooLong {
                len: len_with_nul,
                max: WAYLAND_WIRE_MAX_STRING_BYTES,
            });
        }
        let padded = align4(len_with_nul);
        let end = self.pos.saturating_add(padded);
        if end > self.buf.len() {
            return Err(WireError::TruncatedPayload {
                expected: end,
                available: self.buf.len(),
            });
        }
        let raw = &self.buf[self.pos..self.pos + len_with_nul];
        if *raw.last().unwrap_or(&1) != 0 {
            return Err(WireError::MissingNulTerminator);
        }
        let s = core::str::from_utf8(&raw[..len_with_nul - 1])
            .map_err(|_| WireError::InvalidUtf8)?
            .to_owned();
        self.pos = end;
        Ok(s)
    }

    pub fn get_array(&mut self) -> Result<Vec<u8>, WireError> {
        let len = self.get_u32()? as usize;
        if len > WAYLAND_WIRE_MAX_MSG_BYTES {
            return Err(WireError::MessageTooLarge {
                bytes: len,
                max: WAYLAND_WIRE_MAX_MSG_BYTES,
            });
        }
        let padded = align4(len);
        let end = self.pos.saturating_add(padded);
        if end > self.buf.len() {
            return Err(WireError::TruncatedPayload {
                expected: end,
                available: self.buf.len(),
            });
        }
        let data = self.buf[self.pos..self.pos + len].to_vec();
        self.pos = end;
        Ok(data)
    }
}

/// `DHC1` CRC32C-authenticated control frame for `daehanctl <-> daehan-comp` local IPC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dhc1ControlFrame {
    pub op: u16,
    pub payload: Vec<u8>,
}

impl Dhc1ControlFrame {
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        if self.payload.len() > DHC1_MAX_PAYLOAD_BYTES {
            return Err(WireError::MessageTooLarge {
                bytes: self.payload.len(),
                max: DHC1_MAX_PAYLOAD_BYTES,
            });
        }
        let mut out = Vec::with_capacity(16 + self.payload.len());
        out.extend_from_slice(&COMP_WIRE_MAGIC);
        out.extend_from_slice(&COMP_WIRE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.op.to_le_bytes());
        out.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.payload);
        let checksum = crc32c(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < 16 {
            return Err(WireError::TruncatedHeader {
                available: bytes.len(),
            });
        }
        let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != COMP_WIRE_MAGIC {
            return Err(WireError::InvalidMagic { got: magic });
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != COMP_WIRE_VERSION {
            return Err(WireError::UnsupportedVersion { got: ver });
        }
        let op = u16::from_le_bytes([bytes[6], bytes[7]]);
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if len > DHC1_MAX_PAYLOAD_BYTES {
            return Err(WireError::MessageTooLarge {
                bytes: len,
                max: DHC1_MAX_PAYLOAD_BYTES,
            });
        }
        let total = 12 + len + 4;
        if bytes.len() < total {
            return Err(WireError::TruncatedPayload {
                expected: total,
                available: bytes.len(),
            });
        }
        let expected_crc = u32::from_le_bytes([
            bytes[12 + len],
            bytes[13 + len],
            bytes[14 + len],
            bytes[15 + len],
        ]);
        let actual_crc = crc32c(&bytes[..12 + len]);
        if expected_crc != actual_crc {
            return Err(WireError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }
        Ok(Self {
            op,
            payload: bytes[12..12 + len].to_vec(),
        })
    }
}

/// Deterministic in-memory Wayland wire socket bus carrying serialized binary frames + virtual FDs
/// for unprivileged `--mode sim` E2 verification (`0` `std::net`, `0` unsafe).
#[derive(Debug, Default)]
pub struct SimWireBus {
    c2s_frames: VecDeque<(Vec<u8>, Vec<i32>)>,
    s2c_frames: VecDeque<(Vec<u8>, Vec<i32>)>,
    total_c2s_bytes: u64,
    total_s2c_bytes: u64,
}

impl SimWireBus {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn send_client_to_server(&mut self, msg: &WireMessage) -> Result<usize, WireError> {
        let raw = msg.encode()?;
        let n = raw.len();
        self.total_c2s_bytes = self.total_c2s_bytes.saturating_add(n as u64);
        self.c2s_frames.push_back((raw, msg.fds.clone()));
        Ok(n)
    }

    pub fn recv_client_to_server(&mut self) -> Result<Option<WireMessage>, WireError> {
        let Some((raw, fds)) = self.c2s_frames.pop_front() else {
            return Ok(None);
        };
        let (msg, consumed) = WireMessage::decode_one(&raw, fds)?;
        if consumed != raw.len() {
            return Err(WireError::InvalidLength { size: raw.len() });
        }
        Ok(Some(msg))
    }

    pub fn send_server_to_client(&mut self, msg: &WireMessage) -> Result<usize, WireError> {
        let raw = msg.encode()?;
        let n = raw.len();
        self.total_s2c_bytes = self.total_s2c_bytes.saturating_add(n as u64);
        self.s2c_frames.push_back((raw, msg.fds.clone()));
        Ok(n)
    }

    pub fn recv_server_to_client(&mut self) -> Result<Option<WireMessage>, WireError> {
        let Some((raw, fds)) = self.s2c_frames.pop_front() else {
            return Ok(None);
        };
        let (msg, consumed) = WireMessage::decode_one(&raw, fds)?;
        if consumed != raw.len() {
            return Err(WireError::InvalidLength { size: raw.len() });
        }
        Ok(Some(msg))
    }

    #[must_use]
    pub const fn total_c2s_bytes(&self) -> u64 {
        self.total_c2s_bytes
    }

    #[must_use]
    pub const fn total_s2c_bytes(&self) -> u64 {
        self.total_s2c_bytes
    }
}

#[inline]
#[must_use]
const fn align4(len: usize) -> usize {
    (len + 3) & !3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wayland_wire_roundtrip_and_dhc1_crc_guard() {
        let mut w = WirePayloadWriter::new();
        w.put_u32(7)
            .put_str("xdg_wm_base")
            .put_i32(-42)
            .put_array(&[1, 2, 3, 4, 5]);
        let msg = WireMessage::with_fds(1, 0, w.into_bytes(), vec![11]);
        let mut bus = SimWireBus::new();
        let sent = bus.send_client_to_server(&msg).expect("encode/send");
        assert_eq!(sent % 4, 0);
        let got = bus.recv_client_to_server().expect("decode").unwrap();
        assert_eq!(got, msg);
        let mut r = WirePayloadReader::new(&got.payload);
        assert_eq!(r.get_u32().unwrap(), 7);
        assert_eq!(r.get_str().unwrap(), "xdg_wm_base");
        assert_eq!(r.get_i32().unwrap(), -42);
        assert_eq!(r.get_array().unwrap(), vec![1, 2, 3, 4, 5]);

        let frame = Dhc1ControlFrame {
            op: 3,
            payload: b"{\"status\":\"ok\"}".to_vec(),
        };
        let mut raw = frame.encode().expect("dhc1 encode");
        assert_eq!(Dhc1ControlFrame::decode(&raw).unwrap(), frame);
        raw[14] ^= 0xFF;
        assert!(matches!(
            Dhc1ControlFrame::decode(&raw),
            Err(WireError::CrcMismatch { .. })
        ));
    }
}
