// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cacheline-aligned (`64 B`) epoch-guarded IPC ring slot header (`[B5]`, `[M2]`).

use core::fmt;
use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::crypto::{crc32c, crc32c_update};

/// Maximum wire size in bytes for [`IpcPromptPacket`] and [`IpcResponsePacket`] (`4 KiB` slot limit).
pub const IPC_PACKET_MAX_BYTES: usize = 4096;
/// Maximum assembled multi-frame IPC payload size (`4 MiB = 4,194,304 B`).
pub const IPC_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
/// 4-byte wire magic for [`IpcPromptPacket`].
pub const IPC_PROMPT_MAGIC: [u8; 4] = *b"DHPR";
/// 4-byte wire magic for [`IpcResponsePacket`].
pub const IPC_RESPONSE_MAGIC: [u8; 4] = *b"DHRS";
/// 4-byte wire magic for [`IpcControlPacket`] (daemon ping, sensory-off, stop, multimodal infer).
pub const IPC_CONTROL_MAGIC: [u8; 4] = *b"DHCT";
/// 4-byte wire magic for multi-frame segmented messages (`IpcFramePacket`).
pub const IPC_FRAME_MAGIC: [u8; 4] = *b"DHFR";
/// 4-byte wire magic for per-token streaming delta packets (`IpcStreamDeltaPacket`).
pub const IPC_STREAM_CHUNK_MAGIC: [u8; 4] = *b"DHST";
/// Wire ABI version for IPC wire packets.
pub const IPC_PACKET_VERSION: u8 = 1;

/// Fixed wire byte size of [`IpcFrameHeader`] (`28 B`, `DHFR` only).
pub const IPC_FRAME_HEADER_BYTES: usize = 28;
/// Maximum payload bytes carried in a single [`IpcFramePacket`] (`4096 - 28 = 4068 B`).
pub const IPC_FRAME_MAX_PAYLOAD_BYTES: usize = IPC_PACKET_MAX_BYTES - IPC_FRAME_HEADER_BYTES;
/// Maximum frame count per assembled `4 MiB` message (`ceil(4,194,304 / 4068) = 1032`).
pub const IPC_MAX_FRAMES_PER_MESSAGE: u16 = 1032;

/// Fixed wire header size of standalone [`IpcStreamDeltaPacket`] (`36 B`, `DHST` only).
pub const IPC_STREAM_DELTA_HEADER_BYTES: usize = 36;
/// Maximum UTF-8 `text_delta` bytes in one [`IpcStreamDeltaPacket`] (`4096 - 36 - 4 = 4056 B`).
pub const IPC_STREAM_DELTA_MAX_BYTES: usize =
    IPC_PACKET_MAX_BYTES - IPC_STREAM_DELTA_HEADER_BYTES - 4;
/// Stream delta bitflag: final chunk of a streaming generation.
pub const IPC_STREAM_FLAG_IS_FINAL: u8 = 1 << 0;
/// Stream delta bitflag: `token_id` field carries `Some(token_id)`.
pub const IPC_STREAM_FLAG_HAS_TOKEN_ID: u8 = 1 << 1;
/// Stream delta bitflag: explicit out-of-band backend error (replaces fragile `"ERROR:"` prefix parsing).
pub const IPC_STREAM_FLAG_ERROR: u8 = 1 << 2;
/// Valid bitmask for [`IpcStreamDeltaPacket`] flags (`flags: u8`).
pub const IPC_STREAM_VALID_FLAGS_MASK: u8 = 0x07;

/// Explicit out-of-band `finish_reason_code` indicating a backend error on `IpcLargeResponsePayload`
/// or final `IpcStreamDeltaPacket` (additive, 100% source-compatible with `1..=4`).
pub const IPC_FINISH_REASON_ERROR: u8 = 0x80;

/// Large response bitflag: tainted response payload (`DHLR` only).
pub const LARGE_RESPONSE_FLAG_TAINTED: u8 = 1 << 0;
/// Large response bitflag: explicit out-of-band backend error (`DHLR` only).
pub const LARGE_RESPONSE_FLAG_ERROR: u8 = 1 << 1;
/// Large response bitflag: trailing `v3.5` [`crate::v35_telemetry::TurnTimingsReport`] + `kv_free_pct` (`DHLR` only).
pub const LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS: u8 = 1 << 2;
/// Large response bitflag: trailing `first_token_logprobs` (`DHLR` only, `v3.7` backward-compatible).
pub const LARGE_RESPONSE_FLAG_HAS_FIRST_LOGPROBS: u8 = 1 << 3;
/// Valid bitmask for [`IpcLargeResponsePayload`] flags (`flags: u8`).
pub const LARGE_RESPONSE_VALID_FLAGS_MASK: u8 = 0x0F;

/// Frame bitflag: tainted payload (`DHFR` only).
pub const IPC_FRAME_FLAG_TAINTED: u16 = 1 << 0;
/// Frame bitflag: streaming delta payload (`DHFR` only).
pub const IPC_FRAME_FLAG_STREAM_DELTA: u16 = 1 << 1;
/// Frame bitflag: final streaming frame (`DHFR` only).
pub const IPC_FRAME_FLAG_STREAM_FINAL: u16 = 1 << 2;
/// Frame bitflag: payload includes structured tool calls (`DHFR` only).
pub const IPC_FRAME_FLAG_HAS_TOOL_CALL: u16 = 1 << 3;
/// Frame bitflag: request uses volatile sensory ring (`DHFR` only).
pub const IPC_FRAME_FLAG_USE_SENSORY_RING: u16 = 1 << 4;
/// Frame bitflag: generation cancelled (`DHFR` only).
pub const IPC_FRAME_FLAG_CANCELLED: u16 = 1 << 5;
/// Frame bitflag: explicit backend error payload (`DHFR` only).
pub const IPC_FRAME_FLAG_ERROR: u16 = 1 << 6;
/// Valid bitmask for [`IpcFrameHeader::flags`] (`DHFR` only).
pub const IPC_FRAME_VALID_FLAGS_MASK: u16 = 0x007F;

/// Maximum stop sequences permitted inside [`IpcLargePromptPayload`] (bounded fail-closed decoder).
pub const IPC_MAX_STOP_SEQUENCES: usize = 32;
/// Maximum named volatile sensory slots permitted inside [`IpcLargePromptPayload::sensory_slots`].
pub const IPC_MAX_SENSORY_SLOTS: usize = 16;
/// Maximum ASCII byte length of a single sensory slot name in [`IpcLargePromptPayload::sensory_slots`].
pub const IPC_MAX_SENSORY_SLOT_NAME_BYTES: usize = 64;
/// Maximum UTF-8 byte length permitted for [`IpcLargePromptPayload::gbnf_grammar_utf8`] (`64 KiB`).
pub const IPC_MAX_GBNF_GRAMMAR_BYTES: usize = 65_536;

/// Large prompt bitflag: trailing named `sensory_slots` list (`DHLP` only, `v3.6` backward-compatible).
pub const LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS: u8 = 1 << 4;
/// Large prompt bitflag: trailing `system_utf8` + `tool_choice_utf8` (`DHLP` only, `v3.6` backward-compatible).
pub const LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE: u8 = 1 << 5;
/// Large prompt bitflag: trailing `top_logprobs` + `allowed_token_ids` (`DHLP` only, `v3.7` backward-compatible).
pub const LARGE_PROMPT_FLAG_HAS_LOGPROB_OPTS: u8 = 1 << 6;
/// Large prompt bitflag: trailing `gbnf_grammar_utf8` (`DHLP` only, `w7c` backward-compatible).
pub const LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR: u8 = 1 << 7;
/// Valid bitmask for [`IpcLargePromptPayload`] flags (`flags: u8`).
pub const LARGE_PROMPT_VALID_FLAGS_MASK: u8 = 0xFF;

const IPC_LARGE_PROMPT_MAGIC: [u8; 4] = *b"DHLP";
const IPC_LARGE_RESPONSE_MAGIC: [u8; 4] = *b"DHLR";
const LARGE_PROMPT_FLAG_TAINTED: u8 = 1 << 0;
const LARGE_PROMPT_FLAG_STREAM: u8 = 1 << 1;
const LARGE_PROMPT_FLAG_THINKING: u8 = 1 << 2;
const LARGE_PROMPT_FLAG_HAS_SEED: u8 = 1 << 3;
const V35_TIMINGS_TRAILER_BYTES: usize = 60;

const PROMPT_HEADER_BYTES: usize = 20;
const RESPONSE_HEADER_BYTES: usize = 24;
const CONTROL_HEADER_BYTES: usize = 24;
const PACKET_CRC_BYTES: usize = 4;
const FLAG_TAINTED: u8 = 1 << 0;
const FLAG_HAS_TOOL_CALL: u8 = 1 << 1;
const FLAG_USE_SENSORY_RING: u8 = 1 << 1;

/// Slot is free and eligible for claim.
pub const IPC_SLOT_FREE: u8 = 0;
/// Client is currently writing payload bytes.
pub const IPC_SLOT_WRITING: u8 = 1;
/// Payload + CRC32C committed and ready for daemon ingestion.
pub const IPC_SLOT_READY: u8 = 2;
/// Daemon is copying payload into private memory.
pub const IPC_SLOT_READING: u8 = 3;
/// Timed-out or crashed client slot held in quarantine grace epoch before reuse.
pub const IPC_SLOT_QUARANTINED: u8 = 4;

/// Maximum per-slot payload length clamped on atomic single-read (`[M2]` double-fetch defense).
pub const MAX_SLOT_PAYLOAD: u32 = 65_536;
/// Fixed cacheline size of [`IpcSlotHeader`].
pub const IPC_SLOT_HEADER_SIZE: usize = 64;
/// Reserved 8-byte aligned byte offset (`32..40`) inside each `64 B` shared IPC slot header
/// carrying the asynchronous `AtomicU64` cancellation epoch (`req_epoch` match aborts prefill/decode).
pub const SLOT_OFF_CANCEL_EPOCH: usize = 32;

const EPOCH_U48_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

/// Cacheline-aligned (`#[repr(C, align(64))]`) lock-free IPC slot descriptor.
///
/// Packs `(epoch_u48 << 16) | (state_u8 << 8) | flags_u8` into a single `AtomicU64`
/// to prevent ABA races across slot reclamation and client restarts, while exposing
/// `cancel_epoch: AtomicU64` at exact byte offset [`SLOT_OFF_CANCEL_EPOCH`] (`32`).
#[repr(C, align(64))]
#[derive(Debug)]
pub struct IpcSlotHeader {
    pub state_and_epoch: AtomicU64,
    pub pid_start_ticks: AtomicU64,
    pub client_pid: AtomicU32,
    pub payload_len: AtomicU32,
    pub payload_crc32c: AtomicU32,
    pub _pad0: [u8; 4],
    pub cancel_epoch: AtomicU64,
    pub _pad: [u8; 24],
}

const _: () = assert!(size_of::<IpcSlotHeader>() == IPC_SLOT_HEADER_SIZE);
const _: () = assert!(align_of::<IpcSlotHeader>() == 64);
const _: () = assert!(offset_of!(IpcSlotHeader, cancel_epoch) == SLOT_OFF_CANCEL_EPOCH);

impl Default for IpcSlotHeader {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcSlotHeader {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state_and_epoch: AtomicU64::new(0),
            pid_start_ticks: AtomicU64::new(0),
            client_pid: AtomicU32::new(0),
            payload_len: AtomicU32::new(0),
            payload_crc32c: AtomicU32::new(0),
            _pad0: [0u8; 4],
            cancel_epoch: AtomicU64::new(0),
            _pad: [0u8; 24],
        }
    }

    /// Pack `(epoch_u48, state_u8, flags_u8)` into one `u64` word.
    #[must_use]
    pub const fn pack_state_epoch(epoch_u48: u64, state: u8, flags: u8) -> u64 {
        ((epoch_u48 & EPOCH_U48_MASK) << 16) | ((state as u64) << 8) | (flags as u64)
    }

    /// Unpack `(epoch_u48, state_u8, flags_u8)` from the packed `u64` word.
    #[must_use]
    pub const fn unpack_state_epoch(packed: u64) -> (u64, u8, u8) {
        let epoch = packed >> 16;
        let state = ((packed >> 8) & 0xFF) as u8;
        let flags = (packed & 0xFF) as u8;
        (epoch, state, flags)
    }

    /// Atomically load and unpack `(epoch_u48, state_u8, flags_u8)`.
    #[must_use]
    pub fn load_state_epoch(&self, order: Ordering) -> (u64, u8, u8) {
        Self::unpack_state_epoch(self.state_and_epoch.load(order))
    }

    /// Single-step CAS transition on `(epoch, state, flags)`.
    pub fn try_transition(
        &self,
        expected_epoch: u64,
        expected_state: u8,
        expected_flags: u8,
        new_epoch: u64,
        new_state: u8,
        new_flags: u8,
    ) -> Result<u64, u64> {
        let current = Self::pack_state_epoch(expected_epoch, expected_state, expected_flags);
        let next = Self::pack_state_epoch(new_epoch, new_state, new_flags);
        self.state_and_epoch
            .compare_exchange(current, next, Ordering::AcqRel, Ordering::Acquire)
    }

    /// Read `payload_len` once via atomic load and clamp to [`MAX_SLOT_PAYLOAD`].
    #[must_use]
    pub fn load_clamped_payload_len(&self) -> u32 {
        self.payload_len
            .load(Ordering::Acquire)
            .min(MAX_SLOT_PAYLOAD)
    }
}

/// Fail-closed encoding/decoding errors for IPC wire packets and multi-frame envelopes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcPacketError {
    BufferTooSmall { needed: usize, available: usize },
    PayloadTooLarge { total_bytes: usize, max_bytes: usize },
    Truncated { expected: usize, actual: usize },
    TrailingBytes { expected: usize, actual: usize },
    InvalidMagic,
    UnsupportedVersion { got: u8, expected: u8 },
    InvalidFlags(u8),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidUtf8,
    InvalidFrameFlags(u16),
    InvalidFrameSequence { frame_idx: u16, total_frames: u16 },
    DuplicateFrame { frame_idx: u16 },
    FrameMismatch { reason: &'static str },
    IncompleteFrameSet { received: u16, expected: u16 },
}

impl From<crate::logprob_wire::LogprobWireError> for IpcPacketError {
    fn from(err: crate::logprob_wire::LogprobWireError) -> Self {
        match err {
            crate::logprob_wire::LogprobWireError::PayloadTooLarge { total_bytes, max_bytes } => {
                Self::PayloadTooLarge { total_bytes, max_bytes }
            }
            crate::logprob_wire::LogprobWireError::Truncated { expected, actual } => {
                Self::Truncated { expected, actual }
            }
            crate::logprob_wire::LogprobWireError::InvalidFlags(f) => Self::InvalidFlags(f),
            crate::logprob_wire::LogprobWireError::InvalidUtf8 => Self::InvalidUtf8,
            crate::logprob_wire::LogprobWireError::NonFiniteLogprob => Self::FrameMismatch {
                reason: "non-finite logprob_f32 in IpcTokenLogprob",
            },
        }
    }
}

impl fmt::Display for IpcPacketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall { needed, available } => {
                write!(f, "IPC destination buffer too small ({available} B < {needed} B)")
            }
            Self::PayloadTooLarge {
                total_bytes,
                max_bytes,
            } => {
                write!(
                    f,
                    "IPC packet size {total_bytes} B exceeds slot limit {max_bytes} B"
                )
            }
            Self::Truncated { expected, actual } => {
                write!(f, "truncated IPC packet ({actual} B < {expected} B)")
            }
            Self::TrailingBytes { expected, actual } => {
                write!(f, "unexpected trailing bytes in IPC packet ({actual} B != {expected} B)")
            }
            Self::InvalidMagic => write!(f, "invalid IPC packet magic"),
            Self::UnsupportedVersion { got, expected } => {
                write!(f, "unsupported IPC packet version {got} (expected {expected})")
            }
            Self::InvalidFlags(flags) => write!(f, "invalid IPC packet flags 0x{flags:02x}"),
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "IPC packet CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
                )
            }
            Self::InvalidUtf8 => write!(f, "IPC packet contains invalid UTF-8"),
            Self::InvalidFrameFlags(flags) => {
                write!(f, "invalid IPC frame flags 0x{flags:04x}")
            }
            Self::InvalidFrameSequence {
                frame_idx,
                total_frames,
            } => {
                write!(
                    f,
                    "invalid IPC frame sequence (frame_idx={frame_idx}, total_frames={total_frames})"
                )
            }
            Self::DuplicateFrame { frame_idx } => {
                write!(f, "duplicate IPC frame index {frame_idx}")
            }
            Self::FrameMismatch { reason } => {
                write!(f, "IPC frame mismatch: {reason}")
            }
            Self::IncompleteFrameSet { received, expected } => {
                write!(
                    f,
                    "incomplete IPC frame set (received {received} of {expected} frames)"
                )
            }
        }
    }
}

impl std::error::Error for IpcPacketError {}

/// Pure-safe client-to-daemon inference prompt wire packet (`<= 4096 B`, CRC32C-guarded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcPromptPacket {
    pub request_id: u64,
    pub max_new_tokens: u16,
    pub temperature_milli: u16,
    pub tainted: bool,
    pub prompt_utf8: String,
}

impl IpcPromptPacket {
    /// Encode into `dst` (returning total bytes written). Enforces the `<= 4096 B` slot ceiling.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let prompt_bytes = self.prompt_utf8.as_bytes();
        let total_bytes = PROMPT_HEADER_BYTES
            .checked_add(prompt_bytes.len())
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            })?;
        if total_bytes > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }
        let prompt_len_u16 = u16::try_from(prompt_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;

        let flags = if self.tainted { FLAG_TAINTED } else { 0 };
        dst[0..4].copy_from_slice(&IPC_PROMPT_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = flags;
        dst[6..8].copy_from_slice(&self.max_new_tokens.to_le_bytes());
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.temperature_milli.to_le_bytes());
        dst[18..20].copy_from_slice(&prompt_len_u16.to_le_bytes());
        let body_end = PROMPT_HEADER_BYTES + prompt_bytes.len();
        dst[PROMPT_HEADER_BYTES..body_end].copy_from_slice(prompt_bytes);
        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify an [`IpcPromptPacket`] from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = PROMPT_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_PROMPT_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !FLAG_TAINTED) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let max_new_tokens = u16::from_le_bytes([src[6], src[7]]);
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let temperature_milli = u16::from_le_bytes([src[16], src[17]]);
        let prompt_len = u16::from_le_bytes([src[18], src[19]]) as usize;

        let body_end = PROMPT_HEADER_BYTES + prompt_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if expected_total > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: expected_total,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let prompt_utf8 = core::str::from_utf8(&src[PROMPT_HEADER_BYTES..body_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();

        Ok(Self {
            request_id,
            max_new_tokens,
            temperature_milli,
            tainted: (flags & FLAG_TAINTED) != 0,
            prompt_utf8,
        })
    }
}

/// Pure-safe daemon-to-client inference response wire packet (`<= 4096 B`, CRC32C-guarded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcResponsePacket {
    pub request_id: u64,
    pub tokens_generated: u16,
    pub reflection_turns: u8,
    pub tainted: bool,
    pub text_utf8: String,
    pub tool_call_cmd: Option<String>,
}

impl IpcResponsePacket {
    /// Encode into `dst` (returning total bytes written). Enforces the `<= 4096 B` slot ceiling.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let text_bytes = self.text_utf8.as_bytes();
        let tool_bytes = self
            .tool_call_cmd
            .as_deref()
            .map(str::as_bytes)
            .unwrap_or(&[]);
        let total_bytes = RESPONSE_HEADER_BYTES
            .checked_add(text_bytes.len())
            .and_then(|n| n.checked_add(tool_bytes.len()))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            })?;
        if total_bytes > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }
        let text_len_u16 = u16::try_from(text_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;
        let tool_len_u16 = u16::try_from(tool_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;

        let mut flags = 0u8;
        if self.tainted {
            flags |= FLAG_TAINTED;
        }
        if self.tool_call_cmd.is_some() {
            flags |= FLAG_HAS_TOOL_CALL;
        }

        dst[0..4].copy_from_slice(&IPC_RESPONSE_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = flags;
        dst[6] = self.reflection_turns;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.tokens_generated.to_le_bytes());
        dst[18..20].copy_from_slice(&text_len_u16.to_le_bytes());
        dst[20..22].copy_from_slice(&tool_len_u16.to_le_bytes());
        dst[22..24].copy_from_slice(&0u16.to_le_bytes());

        let text_end = RESPONSE_HEADER_BYTES + text_bytes.len();
        dst[RESPONSE_HEADER_BYTES..text_end].copy_from_slice(text_bytes);
        let body_end = text_end + tool_bytes.len();
        dst[text_end..body_end].copy_from_slice(tool_bytes);
        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify an [`IpcResponsePacket`] from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = RESPONSE_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_RESPONSE_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !(FLAG_TAINTED | FLAG_HAS_TOOL_CALL)) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        if src[7] != 0 || src[22..24] != [0, 0] {
            return Err(IpcPacketError::InvalidFlags(src[7]));
        }
        let reflection_turns = src[6];
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let tokens_generated = u16::from_le_bytes([src[16], src[17]]);
        let text_len = u16::from_le_bytes([src[18], src[19]]) as usize;
        let tool_len = u16::from_le_bytes([src[20], src[21]]) as usize;
        let has_tool_call = (flags & FLAG_HAS_TOOL_CALL) != 0;
        if !has_tool_call && tool_len != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let text_end = RESPONSE_HEADER_BYTES + text_len;
        let body_end = text_end + tool_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if expected_total > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: expected_total,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let text_utf8 = core::str::from_utf8(&src[RESPONSE_HEADER_BYTES..text_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();
        let tool_call_cmd = if has_tool_call {
            Some(
                core::str::from_utf8(&src[text_end..body_end])
                    .map_err(|_| IpcPacketError::InvalidUtf8)?
                    .to_owned(),
            )
        } else {
            None
        };

        Ok(Self {
            request_id,
            tokens_generated,
            reflection_turns,
            tainted: (flags & FLAG_TAINTED) != 0,
            text_utf8,
            tool_call_cmd,
        })
    }
}

/// Control opcode carried inside [`IpcControlPacket`] (`DHCT`) over `MAP_SHARED` `daehan-ipc`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpcControlOp {
    /// Query live daemon telemetry (uptime, VRAM/RSS, hot/cold evals, sentinel stats, power state).
    Ping = 1,
    /// Immediately zeroize volatile sensory ring and lock ingestion (`sensory-off`).
    SensoryOff = 2,
    /// Request clean graceful resident daemon shutdown (`daemon-stop`).
    DaemonStop = 3,
    /// Execute multimodal prompt inference with optional `--image <PATH>` or volatile sensory ring frame.
    MultimodalInfer = 4,
    /// Trigger idle `DHSLEEP1` `Layer 39` (`Post-Attn(40) MoE(40)`) zero-drift sleep distillation / query status.
    SleepDistill = 5,
    /// Query spinal motor reflex, Wayland seat isolation, rollback, and `DHSLEEP1` bank status.
    MotorReflexStatus = 6,
    /// Atomically hot-swap resident model directory (`prompt_utf8 = model_dir`) without daemon restart.
    HotSwapModel = 7,
    /// Release active GPU VRAM buffers, `0` VQ chunks, and host slab/PLE mappings while keeping IPC alive.
    UnloadModel = 8,
    /// Immediately execute background VRAM/slab/PLE reclamation (`cuMemFree` + `MADV_DONTNEED` + PLE shrink).
    ReclaimMemoryNow = 9,
    /// Cancel in-flight streaming generation matching `request_id` on client disconnect.
    StreamCancel = 10,
    /// Execute a `0`-token `lm_head`-bypass prefill and return the projected `h_lang` latent vector (`M27`).
    EmbedLatentSubgoal = 11,
    /// Export live KV + `30L` DeltaNet + PLE/QSA/MTP session state into a SHA-256 `DHHAND01` file (`prompt_utf8 = path`).
    ExportHandoffState = 12,
    /// Import and fail-closed SHA-256 verify a `DHHAND01` file for `0`-prefill restoration (`prompt_utf8 = path`).
    ImportHandoffState = 13,
}

impl IpcControlOp {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Ping),
            2 => Some(Self::SensoryOff),
            3 => Some(Self::DaemonStop),
            4 => Some(Self::MultimodalInfer),
            5 => Some(Self::SleepDistill),
            6 => Some(Self::MotorReflexStatus),
            7 => Some(Self::HotSwapModel),
            8 => Some(Self::UnloadModel),
            9 => Some(Self::ReclaimMemoryNow),
            10 => Some(Self::StreamCancel),
            11 => Some(Self::EmbedLatentSubgoal),
            12 => Some(Self::ExportHandoffState),
            13 => Some(Self::ImportHandoffState),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Pure-safe client-to-daemon control & multimodal inference wire packet (`<= 4096 B`, CRC32C-guarded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcControlPacket {
    pub op: IpcControlOp,
    pub request_id: u64,
    pub max_new_tokens: u16,
    pub temperature_milli: u16,
    pub tainted: bool,
    pub use_sensory_ring: bool,
    pub prompt_utf8: String,
    pub image_path_utf8: String,
}

impl IpcControlPacket {
    /// Encode into `dst` (returning total bytes written). Enforces `<= 4096 B` slot ceiling.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let prompt_bytes = self.prompt_utf8.as_bytes();
        let img_bytes = self.image_path_utf8.as_bytes();
        let total_bytes = CONTROL_HEADER_BYTES
            .checked_add(prompt_bytes.len())
            .and_then(|n| n.checked_add(img_bytes.len()))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            })?;
        if total_bytes > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }
        let prompt_len_u16 = u16::try_from(prompt_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;
        let img_len_u16 = u16::try_from(img_bytes.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;

        let mut flags = 0u8;
        if self.tainted {
            flags |= FLAG_TAINTED;
        }
        if self.use_sensory_ring {
            flags |= FLAG_USE_SENSORY_RING;
        }

        dst[0..4].copy_from_slice(&IPC_CONTROL_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = self.op.as_u8();
        dst[6] = flags;
        dst[7] = 0;
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.max_new_tokens.to_le_bytes());
        dst[18..20].copy_from_slice(&self.temperature_milli.to_le_bytes());
        dst[20..22].copy_from_slice(&prompt_len_u16.to_le_bytes());
        dst[22..24].copy_from_slice(&img_len_u16.to_le_bytes());

        let prompt_end = CONTROL_HEADER_BYTES + prompt_bytes.len();
        dst[CONTROL_HEADER_BYTES..prompt_end].copy_from_slice(prompt_bytes);
        let body_end = prompt_end + img_bytes.len();
        dst[prompt_end..body_end].copy_from_slice(img_bytes);
        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify an [`IpcControlPacket`] from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = CONTROL_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_CONTROL_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let op = IpcControlOp::from_u8(src[5]).ok_or(IpcPacketError::InvalidFlags(src[5]))?;
        let flags = src[6];
        if (flags & !(FLAG_TAINTED | FLAG_USE_SENSORY_RING)) != 0 || src[7] != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let max_new_tokens = u16::from_le_bytes([src[16], src[17]]);
        let temperature_milli = u16::from_le_bytes([src[18], src[19]]);
        let prompt_len = u16::from_le_bytes([src[20], src[21]]) as usize;
        let img_len = u16::from_le_bytes([src[22], src[23]]) as usize;

        let prompt_end = CONTROL_HEADER_BYTES + prompt_len;
        let body_end = prompt_end + img_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if expected_total > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: expected_total,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let prompt_utf8 = core::str::from_utf8(&src[CONTROL_HEADER_BYTES..prompt_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();
        let image_path_utf8 = core::str::from_utf8(&src[prompt_end..body_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();

        Ok(Self {
            op,
            request_id,
            max_new_tokens,
            temperature_milli,
            tainted: (flags & FLAG_TAINTED) != 0,
            use_sensory_ring: (flags & FLAG_USE_SENSORY_RING) != 0,
            prompt_utf8,
            image_path_utf8,
        })
    }
}

/// Inspect the 4-byte wire magic of a raw ring slot payload (`DHPR`, `DHRS`, `DHCT`, `DHFR`, `DHST`).
pub fn peek_ipc_magic(src: &[u8]) -> Result<[u8; 4], IpcPacketError> {
    if src.len() < 4 {
        return Err(IpcPacketError::Truncated {
            expected: 4,
            actual: src.len(),
        });
    }
    Ok([src[0], src[1], src[2], src[3]])
}

/// Logical payload kind carried across a segmented `DHFR` multi-frame message.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpcFrameKind {
    Prompt = 1,
    Response = 2,
    Control = 3,
    /// Reserved strictly for oversized (`> 4056 B`) `DHFR`-segmented stream deltas if ever needed.
    StreamDelta = 4,
}

impl IpcFrameKind {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Prompt),
            2 => Some(Self::Response),
            3 => Some(Self::Control),
            4 => Some(Self::StreamDelta),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Fixed `28 B` Little-Endian header for multi-frame `DHFR` segmented messages (`DHFR` exclusive).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcFrameHeader {
    pub magic: [u8; 4],
    pub version: u8,
    pub kind: IpcFrameKind,
    pub flags: u16,
    pub msg_id: u64,
    pub frame_idx: u16,
    pub total_frames: u16,
    pub payload_len: u16,
    pub reserved: u16,
    pub payload_crc32c: u32,
}

impl IpcFrameHeader {
    fn write_prefix_24(&self, dst: &mut [u8; 24], payload_len: u16) {
        dst[0..4].copy_from_slice(&self.magic);
        dst[4] = self.version;
        dst[5] = self.kind.as_u8();
        dst[6..8].copy_from_slice(&self.flags.to_le_bytes());
        dst[8..16].copy_from_slice(&self.msg_id.to_le_bytes());
        dst[16..18].copy_from_slice(&self.frame_idx.to_le_bytes());
        dst[18..20].copy_from_slice(&self.total_frames.to_le_bytes());
        dst[20..22].copy_from_slice(&payload_len.to_le_bytes());
        dst[22..24].copy_from_slice(&self.reserved.to_le_bytes());
    }

    fn compute_crc32c_for_payload(&self, payload: &[u8]) -> u32 {
        let mut prefix = [0u8; 24];
        self.write_prefix_24(&mut prefix, payload.len() as u16);
        crc32c_update(crc32c(&prefix), payload)
    }
}

/// Single `<= 4096 B` `DHFR` wire frame carrying up to `4068 B` of a segmented message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcFramePacket {
    pub header: IpcFrameHeader,
    pub payload: Vec<u8>,
}

impl IpcFramePacket {
    /// Encode this `DHFR` frame into `dst`, returning total bytes written (`28 + payload.len()`).
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        if self.header.magic != IPC_FRAME_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if self.header.version != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: self.header.version,
                expected: IPC_PACKET_VERSION,
            });
        }
        if (self.header.flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(self.header.flags));
        }
        if self.header.reserved != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(self.header.reserved));
        }
        if self.header.total_frames == 0
            || self.header.total_frames > IPC_MAX_FRAMES_PER_MESSAGE
            || self.header.frame_idx >= self.header.total_frames
        {
            return Err(IpcPacketError::InvalidFrameSequence {
                frame_idx: self.header.frame_idx,
                total_frames: self.header.total_frames,
            });
        }
        if self.payload.len() > IPC_FRAME_MAX_PAYLOAD_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_FRAME_HEADER_BYTES.saturating_add(self.payload.len()),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let payload_len_u16 = u16::try_from(self.payload.len()).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_PACKET_MAX_BYTES,
            }
        })?;
        if self.header.payload_len != 0 && self.header.payload_len != payload_len_u16 {
            return Err(IpcPacketError::FrameMismatch {
                reason: "header payload_len does not match payload slice length",
            });
        }
        let total_bytes = IPC_FRAME_HEADER_BYTES + self.payload.len();
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }

        let mut prefix = [0u8; 24];
        self.header.write_prefix_24(&mut prefix, payload_len_u16);
        let crc = crc32c_update(crc32c(&prefix), &self.payload);
        dst[0..24].copy_from_slice(&prefix);
        dst[24..28].copy_from_slice(&crc.to_le_bytes());
        dst[IPC_FRAME_HEADER_BYTES..total_bytes].copy_from_slice(&self.payload);
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify a `DHFR` frame from `src`. Rejects any non-`DHFR` magic (`DHST`, etc.).
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if src.len() < IPC_FRAME_HEADER_BYTES {
            return Err(IpcPacketError::Truncated {
                expected: IPC_FRAME_HEADER_BYTES,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_FRAME_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let kind = IpcFrameKind::from_u8(src[5]).ok_or(IpcPacketError::InvalidFlags(src[5]))?;
        let flags = u16::from_le_bytes([src[6], src[7]]);
        if (flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(flags));
        }
        let msg_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let frame_idx = u16::from_le_bytes([src[16], src[17]]);
        let total_frames = u16::from_le_bytes([src[18], src[19]]);
        let payload_len = u16::from_le_bytes([src[20], src[21]]);
        let reserved = u16::from_le_bytes([src[22], src[23]]);
        let payload_crc32c = u32::from_le_bytes([src[24], src[25], src[26], src[27]]);

        if reserved != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(reserved));
        }
        if total_frames == 0
            || total_frames > IPC_MAX_FRAMES_PER_MESSAGE
            || frame_idx >= total_frames
        {
            return Err(IpcPacketError::InvalidFrameSequence {
                frame_idx,
                total_frames,
            });
        }
        let payload_len_usize = usize::from(payload_len);
        if payload_len_usize > IPC_FRAME_MAX_PAYLOAD_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_FRAME_HEADER_BYTES + payload_len_usize,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let expected_total = IPC_FRAME_HEADER_BYTES + payload_len_usize;
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let payload_slice = &src[IPC_FRAME_HEADER_BYTES..expected_total];
        let actual_crc = crc32c_update(crc32c(&src[0..24]), payload_slice);
        if actual_crc != payload_crc32c {
            return Err(IpcPacketError::CrcMismatch {
                expected: payload_crc32c,
                actual: actual_crc,
            });
        }

        Ok(Self {
            header: IpcFrameHeader {
                magic: IPC_FRAME_MAGIC,
                version: IPC_PACKET_VERSION,
                kind,
                flags,
                msg_id,
                frame_idx,
                total_frames,
                payload_len,
                reserved,
                payload_crc32c,
            },
            payload: payload_slice.to_vec(),
        })
    }
}

/// Segment an arbitrary message body (`<= IPC_MAX_MESSAGE_BYTES`) into `1..=1032` `DHFR` frames.
pub fn encode_message_frames(
    msg_id: u64,
    kind: IpcFrameKind,
    flags: u16,
    full_payload: &[u8],
) -> Result<Vec<IpcFramePacket>, IpcPacketError> {
    if (flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
        return Err(IpcPacketError::InvalidFrameFlags(flags));
    }
    if full_payload.len() > IPC_MAX_MESSAGE_BYTES {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: full_payload.len(),
            max_bytes: IPC_MAX_MESSAGE_BYTES,
        });
    }

    if full_payload.is_empty() {
        let mut header = IpcFrameHeader {
            magic: IPC_FRAME_MAGIC,
            version: IPC_PACKET_VERSION,
            kind,
            flags,
            msg_id,
            frame_idx: 0,
            total_frames: 1,
            payload_len: 0,
            reserved: 0,
            payload_crc32c: 0,
        };
        header.payload_crc32c = header.compute_crc32c_for_payload(&[]);
        return Ok(vec![IpcFramePacket {
            header,
            payload: Vec::new(),
        }]);
    }

    let total_frames_usize = full_payload.len().div_ceil(IPC_FRAME_MAX_PAYLOAD_BYTES);
    let total_frames = u16::try_from(total_frames_usize).map_err(|_| {
        IpcPacketError::PayloadTooLarge {
            total_bytes: full_payload.len(),
            max_bytes: IPC_MAX_MESSAGE_BYTES,
        }
    })?;
    if total_frames > IPC_MAX_FRAMES_PER_MESSAGE {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: full_payload.len(),
            max_bytes: IPC_MAX_MESSAGE_BYTES,
        });
    }

    let mut frames = Vec::with_capacity(total_frames_usize);
    for (idx, chunk) in full_payload.chunks(IPC_FRAME_MAX_PAYLOAD_BYTES).enumerate() {
        let mut header = IpcFrameHeader {
            magic: IPC_FRAME_MAGIC,
            version: IPC_PACKET_VERSION,
            kind,
            flags,
            msg_id,
            frame_idx: idx as u16,
            total_frames,
            payload_len: chunk.len() as u16,
            reserved: 0,
            payload_crc32c: 0,
        };
        header.payload_crc32c = header.compute_crc32c_for_payload(chunk);
        frames.push(IpcFramePacket {
            header,
            payload: chunk.to_vec(),
        });
    }
    Ok(frames)
}

/// Bounded, fail-closed `DHFR` multi-frame reassembler (`<= 4 MiB`, rejects out-of-range, duplicate,
/// mismatched `msg_id`/`kind`/`total_frames`, or trailing bytes exceeding `IPC_MAX_MESSAGE_BYTES`).
#[derive(Debug, Clone)]
pub struct IpcFrameAssembler {
    expected_msg_id: u64,
    expected_kind: IpcFrameKind,
    expected_total_frames: Option<u16>,
    flags: u16,
    received_count: u16,
    total_bytes: usize,
    frames: Vec<Option<Vec<u8>>>,
}

impl IpcFrameAssembler {
    #[must_use]
    pub fn new(expected_msg_id: u64, expected_kind: IpcFrameKind) -> Self {
        Self {
            expected_msg_id,
            expected_kind,
            expected_total_frames: None,
            flags: 0,
            received_count: 0,
            total_bytes: 0,
            frames: Vec::new(),
        }
    }

    /// Returns `Ok(true)` once all `0..total_frames` unique frames have been ingested.
    pub fn push_frame(&mut self, frame: &IpcFramePacket) -> Result<bool, IpcPacketError> {
        let hdr = &frame.header;
        if hdr.magic != IPC_FRAME_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if hdr.version != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: hdr.version,
                expected: IPC_PACKET_VERSION,
            });
        }
        if (hdr.flags & !IPC_FRAME_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(hdr.flags));
        }
        if hdr.reserved != 0 {
            return Err(IpcPacketError::InvalidFrameFlags(hdr.reserved));
        }
        if hdr.msg_id != self.expected_msg_id {
            return Err(IpcPacketError::FrameMismatch {
                reason: "msg_id mismatch",
            });
        }
        if hdr.kind != self.expected_kind {
            return Err(IpcPacketError::FrameMismatch {
                reason: "frame kind mismatch",
            });
        }
        if hdr.total_frames == 0
            || hdr.total_frames > IPC_MAX_FRAMES_PER_MESSAGE
            || hdr.frame_idx >= hdr.total_frames
        {
            return Err(IpcPacketError::InvalidFrameSequence {
                frame_idx: hdr.frame_idx,
                total_frames: hdr.total_frames,
            });
        }
        if frame.payload.len() > IPC_FRAME_MAX_PAYLOAD_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_FRAME_HEADER_BYTES.saturating_add(frame.payload.len()),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        if usize::from(hdr.payload_len) != frame.payload.len() {
            return Err(IpcPacketError::FrameMismatch {
                reason: "payload_len mismatch",
            });
        }
        let actual_crc = hdr.compute_crc32c_for_payload(&frame.payload);
        if actual_crc != hdr.payload_crc32c {
            return Err(IpcPacketError::CrcMismatch {
                expected: hdr.payload_crc32c,
                actual: actual_crc,
            });
        }

        if let Some(expected_total) = self.expected_total_frames {
            if hdr.total_frames != expected_total {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "total_frames mismatch",
                });
            }
            if hdr.flags != self.flags {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "frame flags mismatch",
                });
            }
        } else {
            self.expected_total_frames = Some(hdr.total_frames);
            self.flags = hdr.flags;
            self.frames = vec![None; usize::from(hdr.total_frames)];
        }

        let idx = usize::from(hdr.frame_idx);
        if self.frames[idx].is_some() {
            return Err(IpcPacketError::DuplicateFrame {
                frame_idx: hdr.frame_idx,
            });
        }
        let next_total_bytes = self
            .total_bytes
            .checked_add(frame.payload.len())
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        if next_total_bytes > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: next_total_bytes,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }

        self.frames[idx] = Some(frame.payload.clone());
        self.total_bytes = next_total_bytes;
        self.received_count = self.received_count.saturating_add(1);
        Ok(self.is_complete())
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self.expected_total_frames, Some(total) if self.received_count == total)
    }

    /// Return the total payload bytes currently buffered across received frames.
    #[must_use]
    pub const fn buffered_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Consume the completed assembler and return `(flags, assembled_bytes)`.
    pub fn finish(self) -> Result<(u16, Vec<u8>), IpcPacketError> {
        let Some(expected) = self.expected_total_frames else {
            return Err(IpcPacketError::IncompleteFrameSet {
                received: 0,
                expected: 1,
            });
        };
        if self.received_count != expected {
            return Err(IpcPacketError::IncompleteFrameSet {
                received: self.received_count,
                expected,
            });
        }
        let mut out = Vec::with_capacity(self.total_bytes);
        for slot in self.frames {
            let chunk = slot.ok_or(IpcPacketError::IncompleteFrameSet {
                received: self.received_count,
                expected,
            })?;
            out.extend_from_slice(&chunk);
        }
        Ok((self.flags, out))
    }
}

fn read_u32_le(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<u32, IpcPacketError> {
    let limit = max_end.min(src.len());
    let end = cursor.checked_add(4).ok_or(IpcPacketError::Truncated {
        expected: usize::MAX,
        actual: src.len(),
    })?;
    if end > limit {
        return Err(IpcPacketError::Truncated {
            expected: end.saturating_add(PACKET_CRC_BYTES),
            actual: src.len(),
        });
    }
    let val = u32::from_le_bytes([
        src[*cursor],
        src[*cursor + 1],
        src[*cursor + 2],
        src[*cursor + 3],
    ]);
    *cursor = end;
    Ok(val)
}

fn read_utf8_field(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<String, IpcPacketError> {
    let len_u32 = read_u32_le(src, cursor, max_end)?;
    let len = usize::try_from(len_u32).map_err(|_| IpcPacketError::PayloadTooLarge {
        total_bytes: usize::MAX,
        max_bytes: IPC_MAX_MESSAGE_BYTES,
    })?;
    let end = cursor.checked_add(len).ok_or(IpcPacketError::PayloadTooLarge {
        total_bytes: usize::MAX,
        max_bytes: IPC_MAX_MESSAGE_BYTES,
    })?;
    let limit = max_end.min(src.len());
    if end > limit {
        return Err(IpcPacketError::Truncated {
            expected: end.saturating_add(PACKET_CRC_BYTES),
            actual: src.len(),
        });
    }
    let s = core::str::from_utf8(&src[*cursor..end])
        .map_err(|_| IpcPacketError::InvalidUtf8)?
        .to_owned();
    *cursor = end;
    Ok(s)
}

fn validate_sensory_slot_name(slot: &str) -> Result<(), IpcPacketError> {
    if slot.is_empty() {
        return Err(IpcPacketError::FrameMismatch {
            reason: "sensory slot name must be non-empty",
        });
    }
    if slot.len() > IPC_MAX_SENSORY_SLOT_NAME_BYTES {
        return Err(IpcPacketError::PayloadTooLarge {
            total_bytes: slot.len(),
            max_bytes: IPC_MAX_SENSORY_SLOT_NAME_BYTES,
        });
    }
    if !slot.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(IpcPacketError::FrameMismatch {
            reason: "sensory slot name must contain only printable ASCII bytes",
        });
    }
    Ok(())
}

fn read_f64_le(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<f64, IpcPacketError> {
    let limit = max_end.min(src.len());
    let end = cursor.checked_add(8).ok_or(IpcPacketError::Truncated {
        expected: usize::MAX,
        actual: src.len(),
    })?;
    if end > limit {
        return Err(IpcPacketError::Truncated {
            expected: end.saturating_add(PACKET_CRC_BYTES),
            actual: src.len(),
        });
    }
    let v = f64::from_le_bytes([
        src[*cursor],
        src[*cursor + 1],
        src[*cursor + 2],
        src[*cursor + 3],
        src[*cursor + 4],
        src[*cursor + 5],
        src[*cursor + 6],
        src[*cursor + 7],
    ]);
    *cursor = end;
    if !v.is_finite() {
        return Err(IpcPacketError::FrameMismatch {
            reason: "non-finite f64 in v3.5 timings trailer",
        });
    }
    Ok(v)
}

fn read_f32_le(src: &[u8], cursor: &mut usize, max_end: usize) -> Result<f32, IpcPacketError> {
    let bits = read_u32_le(src, cursor, max_end)?;
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        return Err(IpcPacketError::FrameMismatch {
            reason: "non-finite f32 in v3.5 timings trailer",
        });
    }
    Ok(v)
}

/// High-capacity (`<= 4 MiB`, `u32` field lengths + trailing CRC32C) assembled prompt envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcLargePromptPayload {
    pub request_id: u64,
    pub max_new_tokens: u32,
    pub temperature_milli: u16,
    pub top_p_milli: u16,
    pub tainted: bool,
    pub stream: bool,
    pub enable_thinking: bool,
    pub seed: Option<u64>,
    pub model_id: String,
    pub prompt_utf8: String,
    pub stop_sequences: Vec<String>,
    pub tools_json: String,
    pub sensory_slots: Vec<String>,
    /// Optional separated system prompt UTF-8 for `PrefixStateSnapshot` parity (empty = legacy format).
    pub system_utf8: String,
    /// Optional tool choice encoding (`""`=`auto`, `"none"`, `"required"`, `"named:<fn>"`).
    pub tool_choice_utf8: String,
    /// Optional first-token top-k logprobs count (`0..=20`; `0` omits trailer).
    pub top_logprobs: u8,
    /// Optional allowed token-ID subspace (`<= 64` entries; empty omits constraint).
    pub allowed_token_ids: Vec<u32>,
    /// Optional compiled GBNF grammar source UTF-8 (`<= 65,536 B`; empty omits trailer).
    pub gbnf_grammar_utf8: String,
}

impl IpcLargePromptPayload {
    const FIXED_HEADER_BYTES: usize = 32;

    pub fn encode_bytes(&self) -> Result<Vec<u8>, IpcPacketError> {
        if self.stop_sequences.len() > IPC_MAX_STOP_SEQUENCES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: self.stop_sequences.len(),
                max_bytes: IPC_MAX_STOP_SEQUENCES,
            });
        }
        if self.sensory_slots.len() > IPC_MAX_SENSORY_SLOTS {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: self.sensory_slots.len(),
                max_bytes: IPC_MAX_SENSORY_SLOTS,
            });
        }
        for slot in &self.sensory_slots {
            validate_sensory_slot_name(slot)?;
        }
        let mut total = Self::FIXED_HEADER_BYTES
            .checked_add(4)
            .and_then(|n| n.checked_add(self.model_id.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(self.prompt_utf8.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(self.tools_json.len()))
            .and_then(|n| n.checked_add(4)) // stop_sequences count
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        for s in &self.stop_sequences {
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(s.len()))
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
        }
        let has_sensory_slots = !self.sensory_slots.is_empty();
        if has_sensory_slots {
            total = total
                .checked_add(4)
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
            for slot in &self.sensory_slots {
                total = total
                    .checked_add(4)
                    .and_then(|n| n.checked_add(slot.len()))
                    .ok_or(IpcPacketError::PayloadTooLarge {
                        total_bytes: usize::MAX,
                        max_bytes: IPC_MAX_MESSAGE_BYTES,
                    })?;
            }
        }
        let has_system_and_tool_choice =
            !self.system_utf8.is_empty() || !self.tool_choice_utf8.is_empty();
        if has_system_and_tool_choice {
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(self.system_utf8.len()))
                .and_then(|n| n.checked_add(4))
                .and_then(|n| n.checked_add(self.tool_choice_utf8.len()))
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
        }
        let has_logprob_opts = self.top_logprobs > 0 || !self.allowed_token_ids.is_empty();
        if has_logprob_opts {
            let lp_bytes = crate::logprob_wire::logprob_opts_trailer_bytes(
                self.top_logprobs,
                &self.allowed_token_ids,
            )?;
            total = total.checked_add(lp_bytes).ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        }
        let has_gbnf_grammar = !self.gbnf_grammar_utf8.is_empty();
        if has_gbnf_grammar {
            if self.gbnf_grammar_utf8.len() > IPC_MAX_GBNF_GRAMMAR_BYTES {
                return Err(IpcPacketError::PayloadTooLarge {
                    total_bytes: self.gbnf_grammar_utf8.len(),
                    max_bytes: IPC_MAX_GBNF_GRAMMAR_BYTES,
                });
            }
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(self.gbnf_grammar_utf8.len()))
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
        }
        if total > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: total,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }

        let mut flags = 0u8;
        if self.tainted {
            flags |= LARGE_PROMPT_FLAG_TAINTED;
        }
        if self.stream {
            flags |= LARGE_PROMPT_FLAG_STREAM;
        }
        if self.enable_thinking {
            flags |= LARGE_PROMPT_FLAG_THINKING;
        }
        if self.seed.is_some() {
            flags |= LARGE_PROMPT_FLAG_HAS_SEED;
        }
        if has_sensory_slots {
            flags |= LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS;
        }
        if has_system_and_tool_choice {
            flags |= LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE;
        }
        if has_logprob_opts {
            flags |= LARGE_PROMPT_FLAG_HAS_LOGPROB_OPTS;
        }
        if has_gbnf_grammar {
            flags |= LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR;
        }

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&IPC_LARGE_PROMPT_MAGIC); // [0..4]
        out.push(IPC_PACKET_VERSION); // [4]
        out.push(flags); // [5]
        out.extend_from_slice(&0u16.to_le_bytes()); // [6..8] reserved
        out.extend_from_slice(&self.request_id.to_le_bytes()); // [8..16]
        out.extend_from_slice(&self.max_new_tokens.to_le_bytes()); // [16..20]
        out.extend_from_slice(&self.temperature_milli.to_le_bytes()); // [20..22]
        out.extend_from_slice(&self.top_p_milli.to_le_bytes()); // [22..24]
        out.extend_from_slice(&self.seed.unwrap_or(0).to_le_bytes()); // [24..32]

        out.extend_from_slice(&(self.model_id.len() as u32).to_le_bytes());
        out.extend_from_slice(self.model_id.as_bytes());
        out.extend_from_slice(&(self.prompt_utf8.len() as u32).to_le_bytes());
        out.extend_from_slice(self.prompt_utf8.as_bytes());
        out.extend_from_slice(&(self.stop_sequences.len() as u32).to_le_bytes());
        for s in &self.stop_sequences {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        out.extend_from_slice(&(self.tools_json.len() as u32).to_le_bytes());
        out.extend_from_slice(self.tools_json.as_bytes());
        if has_sensory_slots {
            out.extend_from_slice(&(self.sensory_slots.len() as u32).to_le_bytes());
            for slot in &self.sensory_slots {
                out.extend_from_slice(&(slot.len() as u32).to_le_bytes());
                out.extend_from_slice(slot.as_bytes());
            }
        }
        if has_system_and_tool_choice {
            out.extend_from_slice(&(self.system_utf8.len() as u32).to_le_bytes());
            out.extend_from_slice(self.system_utf8.as_bytes());
            out.extend_from_slice(&(self.tool_choice_utf8.len() as u32).to_le_bytes());
            out.extend_from_slice(self.tool_choice_utf8.as_bytes());
        }
        if has_logprob_opts {
            crate::logprob_wire::encode_logprob_opts_trailer(
                self.top_logprobs,
                &self.allowed_token_ids,
                &mut out,
            )?;
        }
        if has_gbnf_grammar {
            out.extend_from_slice(&(self.gbnf_grammar_utf8.len() as u32).to_le_bytes());
            out.extend_from_slice(self.gbnf_grammar_utf8.as_bytes());
        }

        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn decode_bytes(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }
        let min_len = Self::FIXED_HEADER_BYTES + 16 + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_LARGE_PROMPT_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !LARGE_PROMPT_VALID_FLAGS_MASK) != 0 || src[6..8] != [0, 0] {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let body_end = src.len() - PACKET_CRC_BYTES;
        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let max_new_tokens = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
        let temperature_milli = u16::from_le_bytes([src[20], src[21]]);
        let top_p_milli = u16::from_le_bytes([src[22], src[23]]);
        let seed_raw = u64::from_le_bytes([
            src[24], src[25], src[26], src[27], src[28], src[29], src[30], src[31],
        ]);
        let has_seed = (flags & LARGE_PROMPT_FLAG_HAS_SEED) != 0;
        if !has_seed && seed_raw != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let mut cursor = Self::FIXED_HEADER_BYTES;
        let model_id = read_utf8_field(src, &mut cursor, body_end)?;
        let prompt_utf8 = read_utf8_field(src, &mut cursor, body_end)?;
        let stop_count_u32 = read_u32_le(src, &mut cursor, body_end)?;
        let stop_count = usize::try_from(stop_count_u32).map_err(|_| {
            IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_STOP_SEQUENCES,
            }
        })?;
        if stop_count > IPC_MAX_STOP_SEQUENCES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: stop_count,
                max_bytes: IPC_MAX_STOP_SEQUENCES,
            });
        }
        if stop_count > (body_end.saturating_sub(cursor)) / 4 {
            return Err(IpcPacketError::Truncated {
                expected: cursor
                    .saturating_add(stop_count.saturating_mul(4))
                    .saturating_add(PACKET_CRC_BYTES),
                actual: src.len(),
            });
        }
        let mut stop_sequences = Vec::with_capacity(stop_count);
        for _ in 0..stop_count {
            stop_sequences.push(read_utf8_field(src, &mut cursor, body_end)?);
        }
        let tools_json = read_utf8_field(src, &mut cursor, body_end)?;

        let sensory_slots = if (flags & LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS) != 0 {
            let slot_count_u32 = read_u32_le(src, &mut cursor, body_end)?;
            let slot_count = usize::try_from(slot_count_u32).map_err(|_| {
                IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_SENSORY_SLOTS,
                }
            })?;
            if slot_count == 0 {
                return Err(IpcPacketError::InvalidFlags(flags));
            }
            if slot_count > IPC_MAX_SENSORY_SLOTS {
                return Err(IpcPacketError::PayloadTooLarge {
                    total_bytes: slot_count,
                    max_bytes: IPC_MAX_SENSORY_SLOTS,
                });
            }
            if slot_count > (body_end.saturating_sub(cursor)) / 4 {
                return Err(IpcPacketError::Truncated {
                    expected: cursor
                        .saturating_add(slot_count.saturating_mul(4))
                        .saturating_add(PACKET_CRC_BYTES),
                    actual: src.len(),
                });
            }
            let mut slots = Vec::with_capacity(slot_count);
            for _ in 0..slot_count {
                let slot = read_utf8_field(src, &mut cursor, body_end)?;
                validate_sensory_slot_name(&slot)?;
                slots.push(slot);
            }
            slots
        } else {
            Vec::new()
        };

        let (system_utf8, tool_choice_utf8) =
            if (flags & LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE) != 0 {
                let sys = read_utf8_field(src, &mut cursor, body_end)?;
                let tc = read_utf8_field(src, &mut cursor, body_end)?;
                if sys.is_empty() && tc.is_empty() {
                    return Err(IpcPacketError::InvalidFlags(flags));
                }
                (sys, tc)
            } else {
                (String::new(), String::new())
            };

        let (top_logprobs, allowed_token_ids) =
            if (flags & LARGE_PROMPT_FLAG_HAS_LOGPROB_OPTS) != 0 {
                crate::logprob_wire::decode_logprob_opts_trailer(src, &mut cursor, body_end, flags)?
            } else {
                (0, Vec::new())
            };

        let gbnf_grammar_utf8 = if (flags & LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR) != 0 {
            let gbnf_len_u32 = read_u32_le(src, &mut cursor, body_end)?;
            let gbnf_len = usize::try_from(gbnf_len_u32).map_err(|_| {
                IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_GBNF_GRAMMAR_BYTES,
                }
            })?;
            if gbnf_len == 0 {
                return Err(IpcPacketError::InvalidFlags(flags));
            }
            if gbnf_len > IPC_MAX_GBNF_GRAMMAR_BYTES {
                return Err(IpcPacketError::PayloadTooLarge {
                    total_bytes: gbnf_len,
                    max_bytes: IPC_MAX_GBNF_GRAMMAR_BYTES,
                });
            }
            let end = cursor.checked_add(gbnf_len).ok_or(IpcPacketError::Truncated {
                expected: usize::MAX,
                actual: src.len(),
            })?;
            if end > body_end {
                return Err(IpcPacketError::Truncated {
                    expected: end.saturating_add(PACKET_CRC_BYTES),
                    actual: src.len(),
                });
            }
            let text = core::str::from_utf8(&src[cursor..end])
                .map_err(|_| IpcPacketError::InvalidUtf8)?
                .to_owned();
            cursor = end;
            text
        } else {
            String::new()
        };

        if cursor != body_end {
            return Err(IpcPacketError::TrailingBytes {
                expected: cursor + PACKET_CRC_BYTES,
                actual: src.len(),
            });
        }

        Ok(Self {
            request_id,
            max_new_tokens,
            temperature_milli,
            top_p_milli,
            tainted: (flags & LARGE_PROMPT_FLAG_TAINTED) != 0,
            stream: (flags & LARGE_PROMPT_FLAG_STREAM) != 0,
            enable_thinking: (flags & LARGE_PROMPT_FLAG_THINKING) != 0,
            seed: if has_seed { Some(seed_raw) } else { None },
            model_id,
            prompt_utf8,
            stop_sequences,
            tools_json,
            sensory_slots,
            system_utf8,
            tool_choice_utf8,
            top_logprobs,
            allowed_token_ids,
            gbnf_grammar_utf8,
        })
    }
}

/// High-capacity (`<= 4 MiB`, `u32` field lengths + trailing CRC32C) assembled response envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct IpcLargeResponsePayload {
    pub request_id: u64,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub finish_reason_code: u8,
    pub reflection_turns: u8,
    pub tainted: bool,
    pub text_utf8: String,
    pub tool_calls_json: String,
    pub timings: Option<crate::v35_telemetry::TurnTimingsReport>,
    pub kv_free_pct: f32,
    pub first_token_logprobs: Vec<crate::logprob_wire::IpcTokenLogprob>,
}

impl IpcLargeResponsePayload {
    const FIXED_HEADER_BYTES: usize = 24;

    /// Returns `true` when this response carries an explicit out-of-band backend error flag.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        self.finish_reason_code == IPC_FINISH_REASON_ERROR
    }

    /// Construct an explicit out-of-band backend error payload (`IPC_FINISH_REASON_ERROR` + `LARGE_RESPONSE_FLAG_ERROR`).
    #[must_use]
    pub fn new_error(request_id: u64, tainted: bool, message: impl Into<String>) -> Self {
        Self {
            request_id,
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason_code: IPC_FINISH_REASON_ERROR,
            reflection_turns: 0,
            tainted,
            text_utf8: message.into(),
            tool_calls_json: String::new(),
            timings: None,
            kv_free_pct: 0.0,
            first_token_logprobs: Vec::new(),
        }
    }

    pub fn encode_bytes(&self) -> Result<Vec<u8>, IpcPacketError> {
        let has_timings = self.timings.is_some();
        if let Some(t) = &self.timings {
            if !t.ttft_ms.is_finite()
                || !t.prefill_tok_s.is_finite()
                || !t.decode_tok_s.is_finite()
                || !t.gpu_hit_pct.is_finite()
                || !t.sol_pct.is_finite()
                || !self.kv_free_pct.is_finite()
            {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "non-finite float in v3.5 timings trailer",
                });
            }
        }
        let timings_bytes = if has_timings {
            V35_TIMINGS_TRAILER_BYTES
        } else {
            0
        };
        let has_first_logprobs = !self.first_token_logprobs.is_empty();
        let lp_bytes = if has_first_logprobs {
            crate::logprob_wire::first_token_logprobs_trailer_bytes(&self.first_token_logprobs)?
        } else {
            0
        };
        let total = Self::FIXED_HEADER_BYTES
            .checked_add(4)
            .and_then(|n| n.checked_add(self.text_utf8.len()))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(self.tool_calls_json.len()))
            .and_then(|n| n.checked_add(timings_bytes))
            .and_then(|n| n.checked_add(lp_bytes))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        if total > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: total,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }

        let mut flags = 0u8;
        if self.tainted {
            flags |= LARGE_RESPONSE_FLAG_TAINTED;
        }
        if self.is_error() {
            flags |= LARGE_RESPONSE_FLAG_ERROR;
        }
        if has_timings {
            flags |= LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS;
        }
        if has_first_logprobs {
            flags |= LARGE_RESPONSE_FLAG_HAS_FIRST_LOGPROBS;
        }
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&IPC_LARGE_RESPONSE_MAGIC); // [0..4]
        out.push(IPC_PACKET_VERSION); // [4]
        out.push(flags); // [5]
        out.push(self.finish_reason_code); // [6]
        out.push(self.reflection_turns); // [7]
        out.extend_from_slice(&self.request_id.to_le_bytes()); // [8..16]
        out.extend_from_slice(&self.prompt_tokens.to_le_bytes()); // [16..20]
        out.extend_from_slice(&self.completion_tokens.to_le_bytes()); // [20..24]

        out.extend_from_slice(&(self.text_utf8.len() as u32).to_le_bytes());
        out.extend_from_slice(self.text_utf8.as_bytes());
        out.extend_from_slice(&(self.tool_calls_json.len() as u32).to_le_bytes());
        out.extend_from_slice(self.tool_calls_json.as_bytes());

        if let Some(t) = &self.timings {
            out.extend_from_slice(&t.ttft_ms.to_le_bytes());
            out.extend_from_slice(&t.prefill_tok_s.to_le_bytes());
            out.extend_from_slice(&t.decode_tok_s.to_le_bytes());
            out.extend_from_slice(&t.spec_proposed.to_le_bytes());
            out.extend_from_slice(&t.spec_accepted.to_le_bytes());
            out.extend_from_slice(&t.gpu_hit_pct.to_le_bytes());
            out.extend_from_slice(&t.sol_pct.to_le_bytes());
            out.extend_from_slice(&t.cached_prompt_tokens.to_le_bytes());
            out.extend_from_slice(&t.reasoning_tokens.to_le_bytes());
            out.extend_from_slice(&self.kv_free_pct.to_le_bytes());
        }
        if has_first_logprobs {
            crate::logprob_wire::encode_first_token_logprobs_trailer(
                &self.first_token_logprobs,
                &mut out,
            )?;
        }

        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn decode_bytes(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }
        let min_len = Self::FIXED_HEADER_BYTES + 8 + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_LARGE_RESPONSE_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !LARGE_RESPONSE_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }

        let body_end = src.len() - PACKET_CRC_BYTES;
        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let finish_reason_code = if (flags & LARGE_RESPONSE_FLAG_ERROR) != 0 {
            IPC_FINISH_REASON_ERROR
        } else {
            src[6]
        };
        let reflection_turns = src[7];
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let prompt_tokens = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
        let completion_tokens = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);

        let mut cursor = Self::FIXED_HEADER_BYTES;
        let text_utf8 = read_utf8_field(src, &mut cursor, body_end)?;
        let tool_calls_json = read_utf8_field(src, &mut cursor, body_end)?;

        let (timings, kv_free_pct) = if (flags & LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS) != 0 {
            let ttft_ms = read_f64_le(src, &mut cursor, body_end)?;
            let prefill_tok_s = read_f64_le(src, &mut cursor, body_end)?;
            let decode_tok_s = read_f64_le(src, &mut cursor, body_end)?;
            let spec_proposed = read_u32_le(src, &mut cursor, body_end)?;
            let spec_accepted = read_u32_le(src, &mut cursor, body_end)?;
            let gpu_hit_pct = read_f64_le(src, &mut cursor, body_end)?;
            let sol_pct = read_f64_le(src, &mut cursor, body_end)?;
            let cached_prompt_tokens = read_u32_le(src, &mut cursor, body_end)?;
            let reasoning_tokens = read_u32_le(src, &mut cursor, body_end)?;
            let kv_free_pct = read_f32_le(src, &mut cursor, body_end)?;
            (
                Some(crate::v35_telemetry::TurnTimingsReport {
                    ttft_ms,
                    prefill_tok_s,
                    decode_tok_s,
                    spec_proposed,
                    spec_accepted,
                    gpu_hit_pct,
                    sol_pct,
                    cached_prompt_tokens,
                    reasoning_tokens,
                }),
                kv_free_pct,
            )
        } else {
            (None, 0.0)
        };

        let first_token_logprobs = if (flags & LARGE_RESPONSE_FLAG_HAS_FIRST_LOGPROBS) != 0 {
            crate::logprob_wire::decode_first_token_logprobs_trailer(
                src,
                &mut cursor,
                body_end,
                flags,
            )?
        } else {
            Vec::new()
        };

        if cursor != body_end {
            return Err(IpcPacketError::TrailingBytes {
                expected: cursor.saturating_add(PACKET_CRC_BYTES),
                actual: src.len(),
            });
        }

        Ok(Self {
            request_id,
            prompt_tokens,
            completion_tokens,
            finish_reason_code,
            reflection_turns,
            tainted: (flags & LARGE_RESPONSE_FLAG_TAINTED) != 0,
            text_utf8,
            tool_calls_json,
            timings,
            kv_free_pct,
            first_token_logprobs,
        })
    }
}

/// Standalone single-slot (`<= 4096 B`) per-token streaming delta packet owning
/// `IPC_STREAM_CHUNK_MAGIC` (`*b"DHST"`) exclusively (never wrapped inside `IpcFrameHeader`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcStreamDeltaPacket {
    pub request_id: u64,
    pub chunk_seq: u32,
    pub token_id: Option<u32>,
    pub is_final: bool,
    pub finish_reason_code: u8,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub text_delta: String,
}

impl IpcStreamDeltaPacket {
    /// Returns `true` when this final streaming packet signals an explicit out-of-band backend error.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        self.is_final && self.finish_reason_code == IPC_FINISH_REASON_ERROR
    }

    /// Construct an explicit out-of-band final error delta (`IPC_STREAM_FLAG_ERROR` + `IPC_FINISH_REASON_ERROR`).
    #[must_use]
    pub fn new_error(request_id: u64, chunk_seq: u32, message: impl Into<String>) -> Self {
        Self {
            request_id,
            chunk_seq,
            token_id: None,
            is_final: true,
            finish_reason_code: IPC_FINISH_REASON_ERROR,
            prompt_tokens: 0,
            completion_tokens: 0,
            text_delta: message.into(),
        }
    }

    /// Encode into `dst` (`36 B` header + UTF-8 `text_delta` + `4 B` CRC32C).
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<usize, IpcPacketError> {
        let valid_finish = if self.is_final {
            (1..=4).contains(&self.finish_reason_code)
                || self.finish_reason_code == IPC_FINISH_REASON_ERROR
        } else {
            self.finish_reason_code == 0
        };
        if !valid_finish {
            return Err(IpcPacketError::InvalidFlags(self.finish_reason_code));
        }
        let delta_bytes = self.text_delta.as_bytes();
        if delta_bytes.len() > IPC_STREAM_DELTA_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_STREAM_DELTA_HEADER_BYTES
                    .saturating_add(delta_bytes.len())
                    .saturating_add(PACKET_CRC_BYTES),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let body_end = IPC_STREAM_DELTA_HEADER_BYTES + delta_bytes.len();
        let total_bytes = body_end + PACKET_CRC_BYTES;
        if dst.len() < total_bytes {
            return Err(IpcPacketError::BufferTooSmall {
                needed: total_bytes,
                available: dst.len(),
            });
        }

        let mut flags = 0u8;
        if self.is_final {
            flags |= IPC_STREAM_FLAG_IS_FINAL;
        }
        if self.token_id.is_some() {
            flags |= IPC_STREAM_FLAG_HAS_TOKEN_ID;
        }
        if self.is_error() {
            flags |= IPC_STREAM_FLAG_ERROR;
        }

        dst[0..4].copy_from_slice(&IPC_STREAM_CHUNK_MAGIC);
        dst[4] = IPC_PACKET_VERSION;
        dst[5] = flags;
        dst[6] = self.finish_reason_code;
        dst[7] = 0; // reserved0
        dst[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        dst[16..20].copy_from_slice(&self.chunk_seq.to_le_bytes());
        dst[20..24].copy_from_slice(&self.token_id.unwrap_or(0).to_le_bytes());
        dst[24..28].copy_from_slice(&self.prompt_tokens.to_le_bytes());
        dst[28..32].copy_from_slice(&self.completion_tokens.to_le_bytes());
        dst[32..34].copy_from_slice(&(delta_bytes.len() as u16).to_le_bytes());
        dst[34..36].copy_from_slice(&0u16.to_le_bytes()); // reserved1
        dst[IPC_STREAM_DELTA_HEADER_BYTES..body_end].copy_from_slice(delta_bytes);

        let crc = crc32c(&dst[0..body_end]);
        dst[body_end..total_bytes].copy_from_slice(&crc.to_le_bytes());
        Ok(total_bytes)
    }

    /// Decode and CRC32C-verify a standalone `DHST` streaming delta packet from `src`.
    pub fn decode_from(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_PACKET_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let min_len = IPC_STREAM_DELTA_HEADER_BYTES + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_STREAM_CHUNK_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        let flags = src[5];
        if (flags & !IPC_STREAM_VALID_FLAGS_MASK) != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let is_final = (flags & IPC_STREAM_FLAG_IS_FINAL) != 0;
        let has_err_flag = (flags & IPC_STREAM_FLAG_ERROR) != 0;
        if has_err_flag && !is_final {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let finish_reason_code = if has_err_flag {
            IPC_FINISH_REASON_ERROR
        } else {
            src[6]
        };
        let valid_finish = if is_final {
            (1..=4).contains(&finish_reason_code) || finish_reason_code == IPC_FINISH_REASON_ERROR
        } else {
            finish_reason_code == 0
        };
        if !valid_finish {
            return Err(IpcPacketError::InvalidFlags(finish_reason_code));
        }
        if src[7] != 0 {
            return Err(IpcPacketError::InvalidFlags(src[7]));
        }
        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let chunk_seq = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
        let token_id_raw = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);
        let has_token_id = (flags & IPC_STREAM_FLAG_HAS_TOKEN_ID) != 0;
        if !has_token_id && token_id_raw != 0 {
            return Err(IpcPacketError::InvalidFlags(flags));
        }
        let prompt_tokens = u32::from_le_bytes([src[24], src[25], src[26], src[27]]);
        let completion_tokens = u32::from_le_bytes([src[28], src[29], src[30], src[31]]);
        let delta_len = u16::from_le_bytes([src[32], src[33]]) as usize;
        let reserved1 = u16::from_le_bytes([src[34], src[35]]);
        if reserved1 != 0 {
            return Err(IpcPacketError::InvalidFlags(0xFF));
        }
        if delta_len > IPC_STREAM_DELTA_MAX_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: IPC_STREAM_DELTA_HEADER_BYTES + delta_len + PACKET_CRC_BYTES,
                max_bytes: IPC_PACKET_MAX_BYTES,
            });
        }
        let body_end = IPC_STREAM_DELTA_HEADER_BYTES + delta_len;
        let expected_total = body_end + PACKET_CRC_BYTES;
        if src.len() < expected_total {
            return Err(IpcPacketError::Truncated {
                expected: expected_total,
                actual: src.len(),
            });
        }
        if src.len() > expected_total {
            return Err(IpcPacketError::TrailingBytes {
                expected: expected_total,
                actual: src.len(),
            });
        }

        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[0..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let text_delta = core::str::from_utf8(&src[IPC_STREAM_DELTA_HEADER_BYTES..body_end])
            .map_err(|_| IpcPacketError::InvalidUtf8)?
            .to_owned();

        Ok(Self {
            request_id,
            chunk_seq,
            token_id: if has_token_id {
                Some(token_id_raw)
            } else {
                None
            },
            is_final: (flags & IPC_STREAM_FLAG_IS_FINAL) != 0,
            finish_reason_code,
            prompt_tokens,
            completion_tokens,
            text_delta,
        })
    }
}

/// 4-byte wire magic for [`SpawnConfinedReadOnlyCliPayload`] (`"DHGC"`).
pub const IPC_GATE_CLI_SPAWN_MAGIC: [u8; 4] = *b"DHGC";
/// Maximum permitted CLI flag entries in [`SpawnConfinedReadOnlyCliPayload::fixed_flags_argv`].
pub const IPC_GATE_CLI_MAX_FLAGS: usize = 32;
/// Maximum byte length of a single static CLI flag in [`SpawnConfinedReadOnlyCliPayload::fixed_flags_argv`].
pub const IPC_GATE_CLI_MAX_FLAG_BYTES: usize = 256;

/// Canonical opcode contract for `daehan-gated` (`DHG1`) spinal security RPC (`docs/INVARIANTS.md` Clauses 7 & 20).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IpcGateOp {
    PingStatus = 1,
    SubmitAction = 2,
    EvaluateAndRollback = 3,
    IssueChallenge = 4,
    ListPendingChallenges = 5,
    ApproveAndSubmit = 6,
    InjectPhysicalEvdev = 7,
    DaemonStop = 8,
    /// Spawn a manual `@cli` subscription CLI subprocess inside an empty `0700` `cwd`,
    /// isolated `HOME`/`XDG_CONFIG_HOME` profile, piped `stdin`-only prompt (`0` `argv` prompt bytes),
    /// and kernel Landlock confinement denying `~/.ssh`, `~/.config/daehan`, `.env*`, and workspaces.
    SpawnConfinedReadOnlyCli = 9,
}

impl IpcGateOp {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::PingStatus),
            2 => Some(Self::SubmitAction),
            3 => Some(Self::EvaluateAndRollback),
            4 => Some(Self::IssueChallenge),
            5 => Some(Self::ListPendingChallenges),
            6 => Some(Self::ApproveAndSubmit),
            7 => Some(Self::InjectPhysicalEvdev),
            8 => Some(Self::DaemonStop),
            9 => Some(Self::SpawnConfinedReadOnlyCli),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// CRC32C-framed contract payload for [`IpcGateOp::SpawnConfinedReadOnlyCli`] (`spec.md` §4.2.2).
///
/// Enforces fail-closed invariants at encode and decode time:
/// - `resolved_binary_path` must be an absolute path and never a shell (`sh`, `bash`, `cmd`, `powershell`, `pwsh`).
/// - `empty_temp_cwd` and `isolated_home_dir` must be non-empty, distinct, and must NOT reference
///   `.ssh`, `.config/daehan`, `.aws`, `.gnupg`, or `.env`.
/// - `stdin_prompt_utf8` is delivered exclusively over piped `ChildStdin`; any `fixed_flags_argv`
///   entry containing the prompt text (when `>= 8` bytes) or control newlines is rejected fail-closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpawnConfinedReadOnlyCliPayload {
    pub request_id: u64,
    pub vendor_id: String,
    pub resolved_binary_path: String,
    pub fixed_flags_argv: Vec<String>,
    pub empty_temp_cwd: String,
    pub isolated_home_dir: String,
    pub stdin_prompt_utf8: String,
    pub ttfb_timeout_ms: u64,
    pub turn_timeout_ms: u64,
}

impl SpawnConfinedReadOnlyCliPayload {
    const FIXED_HEADER_BYTES: usize = 32;

    /// Validate all six Clause 20 confinement hygiene invariants on the wire contract.
    pub fn validate_confinement(&self) -> Result<(), IpcPacketError> {
        if !matches!(self.vendor_id.as_str(), "claude" | "codex" | "gemini") {
            return Err(IpcPacketError::FrameMismatch {
                reason: "SpawnConfinedReadOnlyCli vendor_id must be claude, codex, or gemini",
            });
        }
        let bin = self.resolved_binary_path.trim();
        let is_abs = bin.starts_with('/')
            || (bin.len() >= 3
                && bin.as_bytes()[0].is_ascii_alphabetic()
                && bin.as_bytes()[1] == b':'
                && matches!(bin.as_bytes()[2], b'/' | b'\\'));
        if !is_abs || bin.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r') {
            return Err(IpcPacketError::FrameMismatch {
                reason: "resolved_binary_path must be an absolute path with 0 NUL/newline bytes",
            });
        }
        let bin_base = bin
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let stem = bin_base.strip_suffix(".exe").unwrap_or(&bin_base);
        if matches!(
            stem,
            "sh" | "bash" | "zsh" | "dash" | "ksh" | "cmd" | "powershell" | "pwsh"
        ) {
            return Err(IpcPacketError::FrameMismatch {
                reason: "shell binaries are strictly forbidden in SpawnConfinedReadOnlyCli",
            });
        }
        if self.empty_temp_cwd.trim().is_empty()
            || self.isolated_home_dir.trim().is_empty()
            || self.empty_temp_cwd == self.isolated_home_dir
        {
            return Err(IpcPacketError::FrameMismatch {
                reason: "empty_temp_cwd and isolated_home_dir must be distinct non-empty paths",
            });
        }
        for dir in [&self.empty_temp_cwd, &self.isolated_home_dir] {
            let low = dir.replace('\\', "/").to_ascii_lowercase();
            if low.contains("/.ssh")
                || low.contains("/.config/daehan")
                || low.contains("/.aws")
                || low.contains("/.gnupg")
                || low.contains("..")
            {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "sandbox path must not traverse or overlap protected host credential dirs",
                });
            }
        }
        if self.stdin_prompt_utf8.is_empty() {
            return Err(IpcPacketError::FrameMismatch {
                reason: "stdin_prompt_utf8 must be non-empty",
            });
        }
        if self.fixed_flags_argv.len() > IPC_GATE_CLI_MAX_FLAGS {
            return Err(IpcPacketError::FrameMismatch {
                reason: "fixed_flags_argv exceeds IPC_GATE_CLI_MAX_FLAGS",
            });
        }
        for flag in &self.fixed_flags_argv {
            if flag.is_empty()
                || flag.len() > IPC_GATE_CLI_MAX_FLAG_BYTES
                || flag.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r')
            {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "fixed_flags_argv entry invalid or contains control bytes",
                });
            }
            if self.stdin_prompt_utf8.len() >= 8 && flag.contains(&self.stdin_prompt_utf8) {
                return Err(IpcPacketError::FrameMismatch {
                    reason: "prompt bytes strictly forbidden inside argv (stdin-only invariant)",
                });
            }
        }
        if self.ttfb_timeout_ms == 0
            || self.turn_timeout_ms == 0
            || self.ttfb_timeout_ms > self.turn_timeout_ms
        {
            return Err(IpcPacketError::FrameMismatch {
                reason: "invalid CLI timeout bounds (require 0 < ttfb_timeout_ms <= turn_timeout_ms)",
            });
        }
        Ok(())
    }

    /// Encode into a CRC32C-guarded `<= 4 MiB` byte envelope.
    pub fn encode_bytes(&self) -> Result<Vec<u8>, IpcPacketError> {
        self.validate_confinement()?;
        let mut total = Self::FIXED_HEADER_BYTES
            .checked_add(24) // 6 x u32 lengths (vendor, bin, flags_count, cwd, home, prompt)
            .and_then(|n| n.checked_add(self.vendor_id.len()))
            .and_then(|n| n.checked_add(self.resolved_binary_path.len()))
            .and_then(|n| n.checked_add(self.empty_temp_cwd.len()))
            .and_then(|n| n.checked_add(self.isolated_home_dir.len()))
            .and_then(|n| n.checked_add(self.stdin_prompt_utf8.len()))
            .and_then(|n| n.checked_add(PACKET_CRC_BYTES))
            .ok_or(IpcPacketError::PayloadTooLarge {
                total_bytes: usize::MAX,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            })?;
        for f in &self.fixed_flags_argv {
            total = total
                .checked_add(4)
                .and_then(|n| n.checked_add(f.len()))
                .ok_or(IpcPacketError::PayloadTooLarge {
                    total_bytes: usize::MAX,
                    max_bytes: IPC_MAX_MESSAGE_BYTES,
                })?;
        }
        if total > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: total,
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }

        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&IPC_GATE_CLI_SPAWN_MAGIC); // [0..4]
        out.push(IPC_PACKET_VERSION); // [4]
        out.push(IpcGateOp::SpawnConfinedReadOnlyCli.as_u8()); // [5]
        out.extend_from_slice(&0u16.to_le_bytes()); // [6..8]
        out.extend_from_slice(&self.request_id.to_le_bytes()); // [8..16]
        out.extend_from_slice(&self.ttfb_timeout_ms.to_le_bytes()); // [16..24]
        out.extend_from_slice(&self.turn_timeout_ms.to_le_bytes()); // [24..32]

        for s in [
            &self.vendor_id,
            &self.resolved_binary_path,
            &self.empty_temp_cwd,
            &self.isolated_home_dir,
            &self.stdin_prompt_utf8,
        ] {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        out.extend_from_slice(&(self.fixed_flags_argv.len() as u32).to_le_bytes());
        for f in &self.fixed_flags_argv {
            out.extend_from_slice(&(f.len() as u32).to_le_bytes());
            out.extend_from_slice(f.as_bytes());
        }
        let crc = crc32c(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decode, CRC32C-verify, and validate confinement invariants on a [`SpawnConfinedReadOnlyCliPayload`].
    pub fn decode_bytes(src: &[u8]) -> Result<Self, IpcPacketError> {
        if src.len() > IPC_MAX_MESSAGE_BYTES {
            return Err(IpcPacketError::PayloadTooLarge {
                total_bytes: src.len(),
                max_bytes: IPC_MAX_MESSAGE_BYTES,
            });
        }
        let min_len = Self::FIXED_HEADER_BYTES + 24 + PACKET_CRC_BYTES;
        if src.len() < min_len {
            return Err(IpcPacketError::Truncated {
                expected: min_len,
                actual: src.len(),
            });
        }
        if src[0..4] != IPC_GATE_CLI_SPAWN_MAGIC {
            return Err(IpcPacketError::InvalidMagic);
        }
        if src[4] != IPC_PACKET_VERSION {
            return Err(IpcPacketError::UnsupportedVersion {
                got: src[4],
                expected: IPC_PACKET_VERSION,
            });
        }
        if src[5] != IpcGateOp::SpawnConfinedReadOnlyCli.as_u8() || src[6..8] != [0, 0] {
            return Err(IpcPacketError::InvalidFlags(src[5]));
        }

        let body_end = src.len() - PACKET_CRC_BYTES;
        let expected_crc = u32::from_le_bytes([
            src[body_end],
            src[body_end + 1],
            src[body_end + 2],
            src[body_end + 3],
        ]);
        let actual_crc = crc32c(&src[..body_end]);
        if actual_crc != expected_crc {
            return Err(IpcPacketError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let request_id = u64::from_le_bytes([
            src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
        ]);
        let ttfb_timeout_ms = u64::from_le_bytes([
            src[16], src[17], src[18], src[19], src[20], src[21], src[22], src[23],
        ]);
        let turn_timeout_ms = u64::from_le_bytes([
            src[24], src[25], src[26], src[27], src[28], src[29], src[30], src[31],
        ]);

        let mut cursor = Self::FIXED_HEADER_BYTES;
        let vendor_id = read_utf8_field(src, &mut cursor, body_end)?;
        let resolved_binary_path = read_utf8_field(src, &mut cursor, body_end)?;
        let empty_temp_cwd = read_utf8_field(src, &mut cursor, body_end)?;
        let isolated_home_dir = read_utf8_field(src, &mut cursor, body_end)?;
        let stdin_prompt_utf8 = read_utf8_field(src, &mut cursor, body_end)?;

        let flags_count = read_u32_le(src, &mut cursor, body_end)? as usize;
        if flags_count > IPC_GATE_CLI_MAX_FLAGS {
            return Err(IpcPacketError::FrameMismatch {
                reason: "fixed_flags_argv count exceeds IPC_GATE_CLI_MAX_FLAGS",
            });
        }
        let mut fixed_flags_argv = Vec::with_capacity(flags_count);
        for _ in 0..flags_count {
            fixed_flags_argv.push(read_utf8_field(src, &mut cursor, body_end)?);
        }
        if cursor != body_end {
            return Err(IpcPacketError::TrailingBytes {
                expected: cursor.saturating_add(PACKET_CRC_BYTES),
                actual: src.len(),
            });
        }

        let payload = Self {
            request_id,
            vendor_id,
            resolved_binary_path,
            fixed_flags_argv,
            empty_temp_cwd,
            isolated_home_dir,
            stdin_prompt_utf8,
            ttfb_timeout_ms,
            turn_timeout_ms,
        };
        payload.validate_confinement()?;
        Ok(payload)
    }
}

/// Execution outcome returned by `daehan-gated` for [`IpcGateOp::SpawnConfinedReadOnlyCli`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpawnConfinedReadOnlyCliResult {
    pub request_id: u64,
    pub exit_code: i32,
    pub landlock_enforced: bool,
    pub redacted_stdout_utf8: String,
    pub redacted_stderr_utf8: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn test_ipc_slot_header_layout_and_packing() {
        assert_eq!(size_of::<IpcSlotHeader>(), IPC_SLOT_HEADER_SIZE);
        assert_eq!(align_of::<IpcSlotHeader>(), 64);

        let packed = IpcSlotHeader::pack_state_epoch(0x0000_ABCD_1234_5678, IPC_SLOT_READY, 0x5A);
        assert_eq!(
            IpcSlotHeader::unpack_state_epoch(packed),
            (0x0000_ABCD_1234_5678, IPC_SLOT_READY, 0x5A)
        );

        let hdr = IpcSlotHeader::new();
        assert_eq!(hdr.load_state_epoch(Ordering::Acquire), (0, IPC_SLOT_FREE, 0));
        assert!(hdr
            .try_transition(0, IPC_SLOT_FREE, 0, 1, IPC_SLOT_WRITING, 0x01)
            .is_ok());
        assert_eq!(
            hdr.load_state_epoch(Ordering::Acquire),
            (1, IPC_SLOT_WRITING, 0x01)
        );
        // Stale epoch CAS fails cleanly
        assert!(hdr
            .try_transition(0, IPC_SLOT_WRITING, 0x01, 2, IPC_SLOT_READY, 0x01)
            .is_err());
    }

    #[test]
    fn test_ipc_prompt_packet_roundtrip_and_guards() {
        let pkt = IpcPromptPacket {
            request_id: 42,
            max_new_tokens: 128,
            temperature_milli: 700,
            tainted: true,
            prompt_utf8: "안녕하세요 HPE-BrainOS".to_owned(),
        };
        let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
        let written = pkt.encode_into(&mut buf).expect("encode prompt");
        let decoded = IpcPromptPacket::decode_from(&buf[..written]).expect("decode prompt");
        assert_eq!(decoded, pkt);

        // Overflow > 4096 B rejected
        let oversized = IpcPromptPacket {
            request_id: 99,
            max_new_tokens: 16,
            temperature_milli: 0,
            tainted: false,
            prompt_utf8: "a".repeat(IPC_PACKET_MAX_BYTES),
        };
        assert!(matches!(
            oversized.encode_into(&mut buf),
            Err(IpcPacketError::PayloadTooLarge { .. })
        ));

        // Truncated rejected
        assert!(matches!(
            IpcPromptPacket::decode_from(&buf[..written - 1]),
            Err(IpcPacketError::Truncated { .. })
        ));

        // Bad magic rejected
        let mut bad_magic = buf[..written].to_vec();
        bad_magic[0] = b'X';
        assert_eq!(
            IpcPromptPacket::decode_from(&bad_magic),
            Err(IpcPacketError::InvalidMagic)
        );

        // Corrupted CRC rejected
        let mut bad_crc = buf[..written].to_vec();
        bad_crc[PROMPT_HEADER_BYTES] ^= 0x01;
        assert!(matches!(
            IpcPromptPacket::decode_from(&bad_crc),
            Err(IpcPacketError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn test_ipc_response_packet_roundtrip_and_guards() {
        let resp_with_tool = IpcResponsePacket {
            request_id: 1001,
            tokens_generated: 64,
            reflection_turns: 2,
            tainted: false,
            text_utf8: "결과를 확인합니다.".to_owned(),
            tool_call_cmd: Some("status --json".to_owned()),
        };
        let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
        let n = resp_with_tool.encode_into(&mut buf).expect("encode resp");
        let dec = IpcResponsePacket::decode_from(&buf[..n]).expect("decode resp");
        assert_eq!(dec, resp_with_tool);

        let resp_no_tool = IpcResponsePacket {
            request_id: 1002,
            tokens_generated: 12,
            reflection_turns: 0,
            tainted: true,
            text_utf8: "done".to_owned(),
            tool_call_cmd: None,
        };
        let n2 = resp_no_tool.encode_into(&mut buf).expect("encode resp 2");
        let dec2 = IpcResponsePacket::decode_from(&buf[..n2]).expect("decode resp 2");
        assert_eq!(dec2, resp_no_tool);

        // Overflow > 4096 B rejected
        let oversized = IpcResponsePacket {
            request_id: 1003,
            tokens_generated: 1,
            reflection_turns: 0,
            tainted: false,
            text_utf8: "x".repeat(4000),
            tool_call_cmd: Some("y".repeat(200)),
        };
        assert!(matches!(
            oversized.encode_into(&mut buf),
            Err(IpcPacketError::PayloadTooLarge { .. })
        ));

        // Bad magic & truncation
        let mut bad_magic = buf[..n2].to_vec();
        bad_magic[3] = b'Z';
        assert_eq!(
            IpcResponsePacket::decode_from(&bad_magic),
            Err(IpcPacketError::InvalidMagic)
        );
        assert!(matches!(
            IpcResponsePacket::decode_from(&buf[..10]),
            Err(IpcPacketError::Truncated { .. })
        ));
    }

    #[test]
    fn test_ipc_control_ops_7_to_10_roundtrip() {
        for (raw, expected) in [
            (7u8, IpcControlOp::HotSwapModel),
            (8u8, IpcControlOp::UnloadModel),
            (9u8, IpcControlOp::ReclaimMemoryNow),
            (10u8, IpcControlOp::StreamCancel),
            (11u8, IpcControlOp::EmbedLatentSubgoal),
            (12u8, IpcControlOp::ExportHandoffState),
            (13u8, IpcControlOp::ImportHandoffState),
        ] {
            assert_eq!(IpcControlOp::from_u8(raw), Some(expected));
            assert_eq!(expected.as_u8(), raw);
            let pkt = IpcControlPacket {
                op: expected,
                request_id: 700 + u64::from(raw),
                max_new_tokens: 0,
                temperature_milli: 0,
                tainted: false,
                use_sensory_ring: false,
                prompt_utf8: match expected {
                    IpcControlOp::HotSwapModel => "/models/qwen4".to_owned(),
                    IpcControlOp::ExportHandoffState | IpcControlOp::ImportHandoffState => {
                        "/tmp/session.dhhand".to_owned()
                    }
                    _ => String::new(),
                },
                image_path_utf8: String::new(),
            };
            let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
            let n = pkt.encode_into(&mut buf).expect("encode control");
            assert_eq!(peek_ipc_magic(&buf[..n]), Ok(IPC_CONTROL_MAGIC));
            let dec = IpcControlPacket::decode_from(&buf[..n]).expect("decode control");
            assert_eq!(dec, pkt);
        }
        assert_eq!(IpcControlOp::from_u8(0), None);
        assert_eq!(IpcControlOp::from_u8(14), None);
    }

    #[test]
    fn test_framed_ipc_12kib_and_4mib_roundtrip_and_adversarial_guards() {
        // 1. > 12 KiB prompt envelope segmented across DHFR frames and reassembled out-of-order
        let large_prompt = IpcLargePromptPayload {
            request_id: 9001,
            max_new_tokens: 2048,
            temperature_milli: 600,
            top_p_milli: 950,
            tainted: true,
            stream: true,
            enable_thinking: true,
            seed: Some(123_456_789),
            model_id: "qwen4-35b-a3b".to_owned(),
            prompt_utf8: "한글 멀티바이트 시스템 프롬프트 ".repeat(512), // > 20 KiB
            stop_sequences: vec!["<|im_end|>".to_owned(), "\nUser:".to_owned()],
            tools_json: r#"[{"name":"read_file","parameters":{"type":"object"}}]"#.to_owned(),
            sensory_slots: Vec::new(),
            system_utf8: String::new(),
            tool_choice_utf8: String::new(),
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar_utf8: String::new(),
        };
        let encoded_prompt = large_prompt.encode_bytes().expect("encode large prompt");
        assert!(encoded_prompt.len() > 12 * 1024);

        let frames = encode_message_frames(
            9001,
            IpcFrameKind::Prompt,
            IPC_FRAME_FLAG_TAINTED | IPC_FRAME_FLAG_STREAM_DELTA,
            &encoded_prompt,
        )
        .expect("segment frames");
        assert!(frames.len() >= 4);

        // Wire round-trip every frame in reverse order to verify out-of-order reassembly
        let mut assembler = IpcFrameAssembler::new(9001, IpcFrameKind::Prompt);
        let mut slot = [0u8; IPC_PACKET_MAX_BYTES];
        for (step, frame) in frames.iter().rev().enumerate() {
            let n = frame.encode_into(&mut slot).expect("encode frame");
            assert_eq!(peek_ipc_magic(&slot[..n]), Ok(IPC_FRAME_MAGIC));
            let decoded_frame = IpcFramePacket::decode_from(&slot[..n]).expect("decode frame");
            assert_eq!(&decoded_frame, frame);
            let done = assembler.push_frame(&decoded_frame).expect("push frame");
            assert_eq!(done, step + 1 == frames.len());
        }
        assert!(assembler.is_complete());
        let (flags, reassembled) = assembler.finish().expect("finish reassembly");
        assert_eq!(flags, IPC_FRAME_FLAG_TAINTED | IPC_FRAME_FLAG_STREAM_DELTA);
        assert_eq!(reassembled, encoded_prompt);
        let decoded_prompt =
            IpcLargePromptPayload::decode_bytes(&reassembled).expect("decode large prompt");
        assert_eq!(decoded_prompt, large_prompt);

        // 2. Full 4 MiB boundary round-trip (1032 frames) + 4 MiB + 1 rejection
        let max_body = vec![0xA5u8; IPC_MAX_MESSAGE_BYTES];
        let max_frames =
            encode_message_frames(42, IpcFrameKind::Response, 0, &max_body).expect("4 MiB frames");
        assert_eq!(max_frames.len(), usize::from(IPC_MAX_FRAMES_PER_MESSAGE));
        let mut asm_4m = IpcFrameAssembler::new(42, IpcFrameKind::Response);
        for f in &max_frames {
            let _ = asm_4m.push_frame(f).expect("push 4 MiB frame");
        }
        let (_, assembled_4m) = asm_4m.finish().expect("finish 4 MiB");
        assert_eq!(assembled_4m.len(), IPC_MAX_MESSAGE_BYTES);

        let oversized_body = vec![0u8; IPC_MAX_MESSAGE_BYTES + 1];
        assert!(matches!(
            encode_message_frames(43, IpcFrameKind::Prompt, 0, &oversized_body),
            Err(IpcPacketError::PayloadTooLarge { .. })
        ));

        // 3. Adversarial frame rejections (duplicate, msg_id/kind/total_frames mismatch, corrupt CRC, bad flags)
        let mut adv_asm = IpcFrameAssembler::new(9001, IpcFrameKind::Prompt);
        assert_eq!(adv_asm.push_frame(&frames[0]), Ok(false));
        assert_eq!(
            adv_asm.push_frame(&frames[0]),
            Err(IpcPacketError::DuplicateFrame { frame_idx: 0 })
        );
        let mut wrong_id = frames[1].clone();
        wrong_id.header.msg_id = 9999;
        wrong_id.header.payload_crc32c = wrong_id.header.compute_crc32c_for_payload(&wrong_id.payload);
        assert!(matches!(
            adv_asm.push_frame(&wrong_id),
            Err(IpcPacketError::FrameMismatch { .. })
        ));
        let mut corrupt_crc = frames[1].clone();
        corrupt_crc.payload[0] ^= 0xFF;
        assert!(matches!(
            adv_asm.push_frame(&corrupt_crc),
            Err(IpcPacketError::CrcMismatch { .. })
        ));
        assert!(matches!(
            adv_asm.finish(),
            Err(IpcPacketError::IncompleteFrameSet { received: 1, .. })
        ));

        // Corrupt frame wire bytes (invalid flags, invalid sequence, trailing bytes)
        let n0 = frames[0].encode_into(&mut slot).expect("encode frame 0");
        let mut bad_flags = slot[..n0].to_vec();
        bad_flags[6] = 0x80; // bit 7 outside IPC_FRAME_VALID_FLAGS_MASK
        assert!(matches!(
            IpcFramePacket::decode_from(&bad_flags),
            Err(IpcPacketError::InvalidFrameFlags(_))
        ));
        let mut bad_seq = slot[..n0].to_vec();
        bad_seq[18..20].copy_from_slice(&0u16.to_le_bytes()); // total_frames = 0
        assert!(matches!(
            IpcFramePacket::decode_from(&bad_seq),
            Err(IpcPacketError::InvalidFrameSequence { .. })
        ));

        // Large response envelope round-trip
        let large_resp = IpcLargeResponsePayload {
            request_id: 9001,
            prompt_tokens: 1500,
            completion_tokens: 320,
            finish_reason_code: 3,
            reflection_turns: 1,
            tainted: false,
            text_utf8: "완료 결과 ".repeat(2000),
            tool_calls_json: r#"[{"id":"call_1","name":"status","arguments":"{}"}]"#.to_owned(),
            timings: None,
            kv_free_pct: 0.0,
            first_token_logprobs: Vec::new(),
        };
        let resp_bytes = large_resp.encode_bytes().expect("encode large resp");
        let dec_resp = IpcLargeResponsePayload::decode_bytes(&resp_bytes).expect("decode large resp");
        assert_eq!(dec_resp, large_resp);
    }

    #[test]
    fn test_stream_delta_dhst_exclusive_magic_and_guards() {
        let delta = IpcStreamDeltaPacket {
            request_id: 555,
            chunk_seq: 12,
            token_id: Some(151_645),
            is_final: false,
            finish_reason_code: 0,
            prompt_tokens: 128,
            completion_tokens: 13,
            text_delta: "안녕".to_owned(),
        };
        let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
        let n = delta.encode_into(&mut buf).expect("encode DHST");
        assert_eq!(peek_ipc_magic(&buf[..n]), Ok(IPC_STREAM_CHUNK_MAGIC));

        // Zero magic collision: DHST packet MUST fail closed in IpcFramePacket::decode_from!
        assert_eq!(
            IpcFramePacket::decode_from(&buf[..n]),
            Err(IpcPacketError::InvalidMagic)
        );
        let decoded = IpcStreamDeltaPacket::decode_from(&buf[..n]).expect("decode DHST");
        assert_eq!(decoded, delta);

        // Final chunk with token_id = None
        let final_delta = IpcStreamDeltaPacket {
            request_id: 555,
            chunk_seq: 13,
            token_id: None,
            is_final: true,
            finish_reason_code: 1,
            prompt_tokens: 128,
            completion_tokens: 13,
            text_delta: String::new(),
        };
        let nf = final_delta.encode_into(&mut buf).expect("encode final DHST");
        assert_eq!(
            IpcStreamDeltaPacket::decode_from(&buf[..nf]).expect("decode final DHST"),
            final_delta
        );

        // Non-zero reserved1 -> InvalidFlags(0xFF)
        let mut bad_resv1 = buf[..nf].to_vec();
        bad_resv1[34] = 1;
        assert_eq!(
            IpcStreamDeltaPacket::decode_from(&bad_resv1),
            Err(IpcPacketError::InvalidFlags(0xFF))
        );

        // Non-zero token_id when HAS_TOKEN_ID == 0 -> InvalidFlags
        let mut bad_tok = buf[..nf].to_vec();
        bad_tok[20] = 7;
        assert!(matches!(
            IpcStreamDeltaPacket::decode_from(&bad_tok),
            Err(IpcPacketError::InvalidFlags(_))
        ));

        // Oversized delta > 4056 B rejected
        let big_delta = IpcStreamDeltaPacket {
            text_delta: "a".repeat(IPC_STREAM_DELTA_MAX_BYTES + 1),
            ..delta
        };
        assert!(matches!(
            big_delta.encode_into(&mut buf),
            Err(IpcPacketError::PayloadTooLarge { .. })
        ));
    }

    #[test]
    fn large_prompt_decoder_caps_stop_count_and_stream_delta_validates_finish_reason() {
        // 1. stop_count > IPC_MAX_STOP_SEQUENCES (32) must fail closed on both encode and decode.
        let mut too_many = IpcLargePromptPayload {
            request_id: 77,
            max_new_tokens: 16,
            temperature_milli: 0,
            top_p_milli: 1000,
            tainted: false,
            stream: false,
            enable_thinking: false,
            seed: None,
            model_id: "m".to_owned(),
            prompt_utf8: "hi".to_owned(),
            stop_sequences: (0..=IPC_MAX_STOP_SEQUENCES)
                .map(|i| format!("s{i}"))
                .collect(),
            tools_json: String::new(),
            sensory_slots: Vec::new(),
            system_utf8: String::new(),
            tool_choice_utf8: String::new(),
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar_utf8: String::new(),
        };
        assert!(matches!(
            too_many.encode_bytes(),
            Err(IpcPacketError::PayloadTooLarge {
                max_bytes: IPC_MAX_STOP_SEQUENCES,
                ..
            })
        ));

        // Craft raw bytes with stop_count = 33 and valid CRC32C to test decoder directly.
        too_many.stop_sequences.clear();
        let mut raw = too_many.encode_bytes().expect("encode valid base");
        // Layout: 32B header + 4B+1B ("m") + 4B+2B ("hi") = offset 43 is stop_count u32.
        let stop_count_off = 32 + 5 + 6;
        raw[stop_count_off..stop_count_off + 4]
            .copy_from_slice(&((IPC_MAX_STOP_SEQUENCES + 1) as u32).to_le_bytes());
        let body_end = raw.len() - PACKET_CRC_BYTES;
        let new_crc = crc32c(&raw[..body_end]);
        raw[body_end..].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            IpcLargePromptPayload::decode_bytes(&raw),
            Err(IpcPacketError::PayloadTooLarge {
                max_bytes: IPC_MAX_STOP_SEQUENCES,
                ..
            })
        ));

        // 2. IpcStreamDeltaPacket finish_reason_code validation (non-final must be 0; final 1..=4).
        let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
        let bad_non_final = IpcStreamDeltaPacket {
            request_id: 1,
            chunk_seq: 0,
            token_id: Some(1),
            is_final: false,
            finish_reason_code: 1,
            prompt_tokens: 1,
            completion_tokens: 1,
            text_delta: "x".to_owned(),
        };
        assert!(matches!(
            bad_non_final.encode_into(&mut buf),
            Err(IpcPacketError::InvalidFlags(1))
        ));

        let bad_final_zero = IpcStreamDeltaPacket {
            request_id: 1,
            chunk_seq: 1,
            token_id: None,
            is_final: true,
            finish_reason_code: 0,
            prompt_tokens: 1,
            completion_tokens: 1,
            text_delta: String::new(),
        };
        assert!(matches!(
            bad_final_zero.encode_into(&mut buf),
            Err(IpcPacketError::InvalidFlags(0))
        ));

        let bad_final_high = IpcStreamDeltaPacket {
            finish_reason_code: 5,
            ..bad_final_zero
        };
        assert!(matches!(
            bad_final_high.encode_into(&mut buf),
            Err(IpcPacketError::InvalidFlags(5))
        ));

        // Corrupt finish_reason_code on wire with valid CRC32C and ensure decode_from fails closed.
        let valid_non_final = IpcStreamDeltaPacket {
            request_id: 2,
            chunk_seq: 0,
            token_id: Some(9),
            is_final: false,
            finish_reason_code: 0,
            prompt_tokens: 4,
            completion_tokens: 1,
            text_delta: "ok".to_owned(),
        };
        let n = valid_non_final.encode_into(&mut buf).expect("encode valid");
        buf[6] = 2; // invalid for !is_final
        let crc = crc32c(&buf[..n - PACKET_CRC_BYTES]);
        buf[n - PACKET_CRC_BYTES..n].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            IpcStreamDeltaPacket::decode_from(&buf[..n]),
            Err(IpcPacketError::InvalidFlags(2))
        ));

        let valid_final = IpcStreamDeltaPacket {
            request_id: 2,
            chunk_seq: 1,
            token_id: None,
            is_final: true,
            finish_reason_code: 3,
            prompt_tokens: 4,
            completion_tokens: 1,
            text_delta: String::new(),
        };
        let nf = valid_final.encode_into(&mut buf).expect("encode valid final");
        buf[6] = 0; // invalid for is_final
        let crc_f = crc32c(&buf[..nf - PACKET_CRC_BYTES]);
        buf[nf - PACKET_CRC_BYTES..nf].copy_from_slice(&crc_f.to_le_bytes());
        assert!(matches!(
            IpcStreamDeltaPacket::decode_from(&buf[..nf]),
            Err(IpcPacketError::InvalidFlags(0))
        ));
    }

    #[test]
    fn gate20_and_gate22_explicit_error_flags_and_body_end_bounds() {
        // 1. Explicit error flag roundtrip on IpcLargeResponsePayload (GATE-20)
        let err_resp = IpcLargeResponsePayload::new_error(77, false, "backend exploded");
        assert!(err_resp.is_error());
        let enc = err_resp.encode_bytes().expect("encode error resp");
        assert_ne!(enc[5] & LARGE_RESPONSE_FLAG_ERROR, 0);
        let dec = IpcLargeResponsePayload::decode_bytes(&enc).expect("decode error resp");
        assert!(dec.is_error());
        assert_eq!(dec.text_utf8, "backend exploded");

        // Normal text starting with "ERROR:" does NOT set is_error()!
        let normal_resp = IpcLargeResponsePayload {
            request_id: 78,
            prompt_tokens: 10,
            completion_tokens: 5,
            finish_reason_code: 1,
            reflection_turns: 0,
            tainted: false,
            text_utf8: "ERROR: this is valid model text".to_owned(),
            tool_calls_json: String::new(),
            timings: None,
            kv_free_pct: 0.0,
            first_token_logprobs: Vec::new(),
        };
        assert!(!normal_resp.is_error());
        let dec_norm = IpcLargeResponsePayload::decode_bytes(
            &normal_resp.encode_bytes().expect("encode normal"),
        )
        .expect("decode normal");
        assert!(!dec_norm.is_error());

        // 2. Explicit error flag roundtrip on IpcStreamDeltaPacket (GATE-20)
        let mut buf = [0u8; IPC_PACKET_MAX_BYTES];
        let err_delta = IpcStreamDeltaPacket::new_error(99, 0, "encoded prompt exceeds max_seq_len 4096");
        assert!(err_delta.is_error());
        let n = err_delta.encode_into(&mut buf).expect("encode err delta");
        assert_ne!(buf[5] & IPC_STREAM_FLAG_ERROR, 0);
        let dec_delta = IpcStreamDeltaPacket::decode_from(&buf[..n]).expect("decode err delta");
        assert!(dec_delta.is_error());
        assert_eq!(dec_delta.text_delta, "encoded prompt exceeds max_seq_len 4096");

        // Non-final packet with IPC_STREAM_FLAG_ERROR must fail closed
        let mut bad = buf[..n].to_vec();
        bad[5] = IPC_STREAM_FLAG_ERROR;
        bad[6] = 0;
        let crc = crc32c(&bad[..n - PACKET_CRC_BYTES]);
        bad[n - PACKET_CRC_BYTES..n].copy_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            IpcStreamDeltaPacket::decode_from(&bad),
            Err(IpcPacketError::InvalidFlags(_))
        ));

        // 3. GATE-22: read_u32_le must respect body_end (never read into CRC trailer)
        let mut crafted = vec![0u8; 32 + 16 + 4];
        crafted[0..4].copy_from_slice(&IPC_LARGE_PROMPT_MAGIC);
        crafted[4] = IPC_PACKET_VERSION;
        crafted[5] = 0;
        // model_id length = 10 -> consumes 4 + 10 = 14 bytes of the 16-byte body, leaving only 2 bytes before body_end!
        // Next read_u32_le (prompt_utf8 len) must fail Truncated instead of reading 2 bytes of CRC trailer!
        crafted[32..36].copy_from_slice(&10u32.to_le_bytes());
        crafted[36..46].copy_from_slice(b"0123456789");
        let body_end = crafted.len() - PACKET_CRC_BYTES;
        let c = crc32c(&crafted[..body_end]);
        crafted[body_end..].copy_from_slice(&c.to_le_bytes());
        assert!(matches!(
            IpcLargePromptPayload::decode_bytes(&crafted),
            Err(IpcPacketError::Truncated { .. })
        ));
    }

    #[test]
    fn fuzz_ipc_decoders_xorshift64_2000_iters() {
        let mut state: u64 = 0xD4E4_F022_C0DE_0001;
        let mut next_u64 = || -> u64 {
            let mut x = state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state = x;
            x
        };

        let magics: [&[u8; 4]; 7] = [
            &IPC_PROMPT_MAGIC,
            &IPC_RESPONSE_MAGIC,
            &IPC_CONTROL_MAGIC,
            &IPC_FRAME_MAGIC,
            &IPC_STREAM_CHUNK_MAGIC,
            &IPC_LARGE_PROMPT_MAGIC,
            &IPC_LARGE_RESPONSE_MAGIC,
        ];

        for iter in 0..2_000usize {
            let len = (next_u64() as usize) % 256;
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = (next_u64() & 0xFF) as u8;
            }
            // Half the iterations inject a real magic + valid version + valid trailing CRC32C
            // so the fuzzer deeply penetrates past header/CRC checks into field parsing!
            if iter % 2 == 0 && len >= 12 {
                let magic = magics[iter % magics.len()];
                buf[0..4].copy_from_slice(magic);
                buf[4] = IPC_PACKET_VERSION;
                let body_end = len - PACKET_CRC_BYTES;
                let crc = crc32c(&buf[..body_end]);
                buf[body_end..].copy_from_slice(&crc.to_le_bytes());
            }

            let _ = IpcPromptPacket::decode_from(&buf);
            let _ = IpcResponsePacket::decode_from(&buf);
            let _ = IpcControlPacket::decode_from(&buf);
            let _ = IpcFramePacket::decode_from(&buf);
            let _ = IpcStreamDeltaPacket::decode_from(&buf);
            let _ = IpcLargePromptPayload::decode_bytes(&buf);
            let _ = IpcLargeResponsePayload::decode_bytes(&buf);
            let _ = SpawnConfinedReadOnlyCliPayload::decode_bytes(&buf);
        }
    }

    #[test]
    fn test_spawn_confined_readonly_cli_contract_roundtrip_and_guards() {
        let valid = SpawnConfinedReadOnlyCliPayload {
            request_id: 77,
            vendor_id: "claude".to_owned(),
            resolved_binary_path: "/usr/local/bin/claude".to_owned(),
            fixed_flags_argv: vec![
                "--print".to_owned(),
                "--tools".to_owned(),
                "none".to_owned(),
                "--strict-mcp-config".to_owned(),
            ],
            empty_temp_cwd: "/var/lib/daehan/cli_sandbox/run_001".to_owned(),
            isolated_home_dir: "/var/lib/daehan/cli_sandbox/profile_claude".to_owned(),
            stdin_prompt_utf8: "Summarize this Rust lifetime error cleanly.".to_owned(),
            ttfb_timeout_ms: 15_000,
            turn_timeout_ms: 120_000,
        };
        let wire = valid.encode_bytes().expect("valid confined cli payload");
        let decoded = SpawnConfinedReadOnlyCliPayload::decode_bytes(&wire).expect("decode");
        assert_eq!(decoded, valid);
        assert_eq!(
            IpcGateOp::from_u8(IpcGateOp::SpawnConfinedReadOnlyCli.as_u8()),
            Some(IpcGateOp::SpawnConfinedReadOnlyCli)
        );

        // Prompt leaked into argv MUST fail closed
        let mut leaked_argv = valid.clone();
        leaked_argv
            .fixed_flags_argv
            .push(valid.stdin_prompt_utf8.clone());
        assert!(leaked_argv.encode_bytes().is_err());

        // Shell binary MUST fail closed
        let mut shell_bin = valid.clone();
        shell_bin.resolved_binary_path = "/bin/bash".to_owned();
        assert!(shell_bin.encode_bytes().is_err());

        // Protected credential directory overlap MUST fail closed
        let mut bad_home = valid;
        bad_home.isolated_home_dir = "/root/.config/daehan".to_owned();
        assert!(bad_home.encode_bytes().is_err());
    }

    #[test]
    fn test_v36_sensory_slots_and_v35_timings_roundtrip_compat_and_adversarial_guards() {
        // 1. Empty sensory_slots keeps exact legacy flag bits and byte format (no 1<<4 flag)
        let base_prompt = IpcLargePromptPayload {
            request_id: 301,
            max_new_tokens: 64,
            temperature_milli: 0,
            top_p_milli: 1000,
            tainted: false,
            stream: false,
            enable_thinking: false,
            seed: None,
            model_id: "qwen36".to_owned(),
            prompt_utf8: "hello".to_owned(),
            stop_sequences: Vec::new(),
            tools_json: String::new(),
            sensory_slots: Vec::new(),
            system_utf8: String::new(),
            tool_choice_utf8: String::new(),
            top_logprobs: 0,
            allowed_token_ids: Vec::new(),
            gbnf_grammar_utf8: String::new(),
        };
        let base_wire = base_prompt.encode_bytes().expect("encode base prompt");
        assert_eq!(base_wire[5] & LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS, 0);
        assert_eq!(
            base_wire[5] & LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE,
            0
        );
        assert_eq!(
            IpcLargePromptPayload::decode_bytes(&base_wire).expect("decode base prompt"),
            base_prompt
        );

        // 1b. Populated system_utf8 / tool_choice_utf8 sets bit 5 and round-trips cleanly
        let mut with_sys_tc = base_prompt.clone();
        with_sys_tc.system_utf8 = "You are DAEHAN.".to_owned();
        with_sys_tc.tool_choice_utf8 = "named:read_file".to_owned();
        with_sys_tc.sensory_slots = vec!["ipc_0".to_owned()];
        let sys_tc_wire = with_sys_tc.encode_bytes().expect("encode sys+tc prompt");
        assert_ne!(
            sys_tc_wire[5] & LARGE_PROMPT_FLAG_HAS_SYSTEM_AND_TOOL_CHOICE,
            0
        );
        assert_ne!(sys_tc_wire[5] & LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS, 0);
        assert_eq!(
            IpcLargePromptPayload::decode_bytes(&sys_tc_wire).expect("decode sys+tc prompt"),
            with_sys_tc
        );

        // Truncated system/tool_choice trailer fails closed
        let mut trunc_sys = sys_tc_wire[..sys_tc_wire.len() - PACKET_CRC_BYTES - 4].to_vec();
        let c_ts = crc32c(&trunc_sys);
        trunc_sys.extend_from_slice(&c_ts.to_le_bytes());
        assert!(matches!(
            IpcLargePromptPayload::decode_bytes(&trunc_sys),
            Err(IpcPacketError::Truncated { .. })
        ));

        // 2. Populated sensory_slots sets LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS and round-trips
        let mut with_slots = base_prompt.clone();
        with_slots.sensory_slots = vec![
            "ext".to_owned(),
            "wrist".to_owned(),
            "screen".to_owned(),
            "ipc_0".to_owned(),
        ];
        let slots_wire = with_slots.encode_bytes().expect("encode slots prompt");
        assert_ne!(slots_wire[5] & LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS, 0);
        assert_eq!(
            IpcLargePromptPayload::decode_bytes(&slots_wire).expect("decode slots prompt"),
            with_slots
        );

        // 3. Adversarial sensory_slots: > 16 slots, > 64 bytes, non-ASCII, empty, truncated
        let mut too_many_slots = base_prompt.clone();
        too_many_slots.sensory_slots = (0..=IPC_MAX_SENSORY_SLOTS)
            .map(|i| format!("ipc_{i}"))
            .collect();
        assert!(matches!(
            too_many_slots.encode_bytes(),
            Err(IpcPacketError::PayloadTooLarge {
                max_bytes: IPC_MAX_SENSORY_SLOTS,
                ..
            })
        ));

        let mut non_ascii_slot = base_prompt.clone();
        non_ascii_slot.sensory_slots = vec!["카메라0".to_owned()];
        assert!(matches!(
            non_ascii_slot.encode_bytes(),
            Err(IpcPacketError::FrameMismatch { .. })
        ));

        let mut long_slot = base_prompt.clone();
        long_slot.sensory_slots = vec!["a".repeat(IPC_MAX_SENSORY_SLOT_NAME_BYTES + 1)];
        assert!(matches!(
            long_slot.encode_bytes(),
            Err(IpcPacketError::PayloadTooLarge {
                max_bytes: IPC_MAX_SENSORY_SLOT_NAME_BYTES,
                ..
            })
        ));

        // Craft raw wire with flag set and slot_count = 17 (with valid CRC) -> decode rejects
        let mut raw_many = base_wire.clone();
        let body_end = raw_many.len() - PACKET_CRC_BYTES;
        raw_many.truncate(body_end);
        raw_many[5] |= LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS;
        raw_many.extend_from_slice(&17u32.to_le_bytes());
        let crc = crc32c(&raw_many);
        raw_many.extend_from_slice(&crc.to_le_bytes());
        assert!(matches!(
            IpcLargePromptPayload::decode_bytes(&raw_many),
            Err(IpcPacketError::PayloadTooLarge {
                max_bytes: IPC_MAX_SENSORY_SLOTS,
                ..
            })
        ));

        // Truncated sensory_slots trailer (flag set, missing count) -> Truncated
        let mut raw_trunc = base_wire.clone();
        let b_end = raw_trunc.len() - PACKET_CRC_BYTES;
        raw_trunc.truncate(b_end);
        raw_trunc[5] |= LARGE_PROMPT_FLAG_HAS_SENSORY_SLOTS;
        raw_trunc.extend_from_slice(&[1, 0]); // only 2 bytes of u32 count
        let crc_t = crc32c(&raw_trunc);
        raw_trunc.extend_from_slice(&crc_t.to_le_bytes());
        assert!(matches!(
            IpcLargePromptPayload::decode_bytes(&raw_trunc),
            Err(IpcPacketError::Truncated { .. })
        ));

        // 4. IpcLargeResponsePayload with timings=None stays 100% byte-identical (flag bit 2 unset)
        let base_resp = IpcLargeResponsePayload {
            request_id: 401,
            prompt_tokens: 120,
            completion_tokens: 45,
            finish_reason_code: 1,
            reflection_turns: 0,
            tainted: false,
            text_utf8: "ok".to_owned(),
            tool_calls_json: String::new(),
            timings: None,
            kv_free_pct: 0.0,
            first_token_logprobs: Vec::new(),
        };
        let base_resp_wire = base_resp.encode_bytes().expect("encode base resp");
        assert_eq!(base_resp_wire[5] & LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS, 0);
        assert_eq!(
            base_resp_wire.len(),
            IpcLargeResponsePayload::FIXED_HEADER_BYTES + 4 + 2 + 4 + PACKET_CRC_BYTES
        );
        assert_eq!(
            IpcLargeResponsePayload::decode_bytes(&base_resp_wire).expect("decode base resp"),
            base_resp
        );

        // 5. IpcLargeResponsePayload with v3.5 TurnTimingsReport + kv_free_pct round-trips cleanly
        let timings = crate::v35_telemetry::TurnTimingsReport {
            ttft_ms: 18.5,
            prefill_tok_s: 1450.25,
            decode_tok_s: 124.75,
            spec_proposed: 32,
            spec_accepted: 24,
            gpu_hit_pct: 91.5,
            sol_pct: 78.25,
            cached_prompt_tokens: 96,
            reasoning_tokens: 14,
        };
        let mut timed_resp = base_resp.clone();
        timed_resp.timings = Some(timings);
        timed_resp.kv_free_pct = 82.5;
        let timed_wire = timed_resp.encode_bytes().expect("encode timed resp");
        assert_ne!(timed_wire[5] & LARGE_RESPONSE_FLAG_HAS_V35_TIMINGS, 0);
        assert_eq!(
            timed_wire.len(),
            base_resp_wire.len() + V35_TIMINGS_TRAILER_BYTES
        );
        assert_eq!(
            IpcLargeResponsePayload::decode_bytes(&timed_wire).expect("decode timed resp"),
            timed_resp
        );

        // Truncated timings trailer (valid CRC over shortened body) -> Truncated
        let mut trunc_timed = timed_wire[..timed_wire.len() - PACKET_CRC_BYTES - 12].to_vec();
        let c_tt = crc32c(&trunc_timed);
        trunc_timed.extend_from_slice(&c_tt.to_le_bytes());
        assert!(matches!(
            IpcLargeResponsePayload::decode_bytes(&trunc_timed),
            Err(IpcPacketError::Truncated { .. })
        ));
    }
}
