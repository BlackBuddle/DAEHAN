// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cacheline-aligned (`64 B`) `DHARB001` Arbiter-to-`sched_ext` shared memory wire frame
//! (`#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates).

use crate::crypto::crc32c;

/// 8-byte ASCII magic identifying a DAEHAN v4.2 Arbiter SHM frame (`DHARB001`).
pub const ARBITER_SHM_MAGIC: [u8; 8] = *b"DHARB001";

/// Current wire ABI version for [`ArbiterShmFrame`].
pub const ARBITER_SHM_VERSION: u32 = 1;

/// Exact wire and struct byte size of [`ArbiterShmFrame`] (1 CPU cache line).
pub const ARBITER_SHM_FRAME_SIZE: usize = 64;

/// Required cacheline alignment for [`ArbiterShmFrame`].
pub const ARBITER_SHM_FRAME_ALIGN: usize = 64;

/// Byte offset of `crc32c` inside [`ArbiterShmFrame`] (checksum covers bytes `0..60`).
pub const ARBITER_SHM_CRC_OFFSET: usize = 60;

/// Active inference turn or user-pinned lease protecting AI VRAM from voluntary yield.
pub const FLAG_LEASE_PINNED: u32 = 1 << 0;

/// Human `seat0` activity detected (yields `seat0` actuation and boosts UI priority only).
pub const FLAG_SEAT0_HUMAN_ACTIVE: u32 = 1 << 1;

/// Physical VRAM free floor breached (`< 12%`), authorizing emergency unpinned cache shrink.
pub const FLAG_HARD_FLOOR: u32 = 1 << 2;

/// Real-time robotics control loop active (`Saebyeok` / RT), protecting AI/RT resources.
pub const FLAG_RT_ROBOT_ACTIVE: u32 = 1 << 3;

/// External `arbiter_policy.json` Tier-3 override is active.
pub const FLAG_POLICY_OVERRIDE: u32 = 1 << 4;

/// Exact `64 B` cacheline-aligned Arbiter SHM frame shared read-only with `sched_ext` loader.
///
/// Layout (`#[repr(C, align(64))]`, `0` implicit padding, little-endian wire encoding):
/// - `0..8`: `magic: [u8; 8]` (`"DHARB001"`)
/// - `8..12`: `version: u32` (`1`)
/// - `12..16`: `flags: u32` (`FLAG_*` bitmask)
/// - `16..24`: `seq_write: u64` (even = stable committed frame, odd = writer in progress)
/// - `24..32`: `causal_scores_q8: [u16; 4]` (`[external_gpu, internal_cold_miss, thermal_tbw, active_turn_urgency]`)
/// - `32..34`: `vram_target_delta_chunks: i16` (signed `64 MiB` chunk delta)
/// - `34..35`: `cpu_ai_core_pct: u8` (`0..=100`)
/// - `35..36`: `power_state: u8` (`GpuPowerState` code)
/// - `36..40`: `lease_ttl_ms: u32`
/// - `40..48`: `evicted_bytes_last_tick: u64`
/// - `48..60`: `reserved: [u8; 12]`
/// - `60..64`: `crc32c: u32` (Castagnoli CRC32C over bytes `0..60`)
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArbiterShmFrame {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub seq_write: u64,
    pub causal_scores_q8: [u16; 4],
    pub vram_target_delta_chunks: i16,
    pub cpu_ai_core_pct: u8,
    pub power_state: u8,
    pub lease_ttl_ms: u32,
    pub evicted_bytes_last_tick: u64,
    pub reserved: [u8; 12],
    pub crc32c: u32,
}

const _: () = assert!(core::mem::size_of::<ArbiterShmFrame>() == ARBITER_SHM_FRAME_SIZE);
const _: () = assert!(core::mem::align_of::<ArbiterShmFrame>() == ARBITER_SHM_FRAME_ALIGN);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, magic) == 0);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, version) == 8);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, flags) == 12);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, seq_write) == 16);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, causal_scores_q8) == 24);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, vram_target_delta_chunks) == 32);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, cpu_ai_core_pct) == 34);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, power_state) == 35);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, lease_ttl_ms) == 36);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, evicted_bytes_last_tick) == 40);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, reserved) == 48);
const _: () = assert!(core::mem::offset_of!(ArbiterShmFrame, crc32c) == ARBITER_SHM_CRC_OFFSET);

impl ArbiterShmFrame {
    /// Construct a canonical [`ArbiterShmFrame`] and populate its Castagnoli `crc32c` over bytes `0..60`.
    #[must_use]
    pub fn new_with_crc(
        flags: u32,
        seq_write: u64,
        causal_scores_q8: [u16; 4],
        vram_target_delta_chunks: i16,
        cpu_ai_core_pct: u8,
        power_state: u8,
        lease_ttl_ms: u32,
        evicted_bytes_last_tick: u64,
    ) -> Self {
        let mut frame = Self {
            magic: ARBITER_SHM_MAGIC,
            version: ARBITER_SHM_VERSION,
            flags,
            seq_write,
            causal_scores_q8,
            vram_target_delta_chunks,
            cpu_ai_core_pct: cpu_ai_core_pct.min(100),
            power_state,
            lease_ttl_ms,
            evicted_bytes_last_tick,
            reserved: [0u8; 12],
            crc32c: 0,
        };
        let raw = frame.to_le_bytes();
        frame.crc32c = crc32c(&raw[..ARBITER_SHM_CRC_OFFSET]);
        frame
    }

    /// Serialize this frame to its exact 64-byte little-endian wire representation.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; ARBITER_SHM_FRAME_SIZE] {
        let mut out = [0u8; ARBITER_SHM_FRAME_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.seq_write.to_le_bytes());
        for (i, &score) in self.causal_scores_q8.iter().enumerate() {
            let off = 24 + i * 2;
            out[off..off + 2].copy_from_slice(&score.to_le_bytes());
        }
        out[32..34].copy_from_slice(&self.vram_target_delta_chunks.to_le_bytes());
        out[34] = self.cpu_ai_core_pct;
        out[35] = self.power_state;
        out[36..40].copy_from_slice(&self.lease_ttl_ms.to_le_bytes());
        out[40..48].copy_from_slice(&self.evicted_bytes_last_tick.to_le_bytes());
        out[48..60].copy_from_slice(&self.reserved);
        out[60..64].copy_from_slice(&self.crc32c.to_le_bytes());
        out
    }

    /// Decode and validate a 64-byte little-endian wire frame (checks magic, version, even
    /// `seq_write`, `cpu_ai_core_pct <= 100`, and Castagnoli `crc32c`).
    pub fn from_le_bytes(bytes: &[u8; ARBITER_SHM_FRAME_SIZE]) -> Result<Self, &'static str> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if magic != ARBITER_SHM_MAGIC {
            return Err("invalid ArbiterShmFrame magic (expected DHARB001)");
        }
        let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if version != ARBITER_SHM_VERSION {
            return Err("unsupported ArbiterShmFrame version");
        }
        let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let seq_write = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        if (seq_write & 1) != 0 {
            return Err("torn ArbiterShmFrame: odd seq_write indicates write in progress");
        }
        let causal_scores_q8 = [
            u16::from_le_bytes([bytes[24], bytes[25]]),
            u16::from_le_bytes([bytes[26], bytes[27]]),
            u16::from_le_bytes([bytes[28], bytes[29]]),
            u16::from_le_bytes([bytes[30], bytes[31]]),
        ];
        let vram_target_delta_chunks = i16::from_le_bytes([bytes[32], bytes[33]]);
        let cpu_ai_core_pct = bytes[34];
        if cpu_ai_core_pct > 100 {
            return Err("invalid ArbiterShmFrame cpu_ai_core_pct > 100");
        }
        let power_state = bytes[35];
        let lease_ttl_ms = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        let evicted_bytes_last_tick = u64::from_le_bytes([
            bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
        ]);
        let mut reserved = [0u8; 12];
        reserved.copy_from_slice(&bytes[48..60]);
        let stored_crc = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
        let expected_crc = crc32c(&bytes[..ARBITER_SHM_CRC_OFFSET]);
        if stored_crc != expected_crc {
            return Err("ArbiterShmFrame CRC32C checksum mismatch");
        }
        Ok(Self {
            magic,
            version,
            flags,
            seq_write,
            causal_scores_q8,
            vram_target_delta_chunks,
            cpu_ai_core_pct,
            power_state,
            lease_ttl_ms,
            evicted_bytes_last_tick,
            reserved,
            crc32c: stored_crc,
        })
    }

    /// Return `true` iff this frame satisfies all wire invariants (magic, version, even `seq_write`,
    /// bounded `cpu_ai_core_pct`, and exact Castagnoli `crc32c`).
    #[must_use]
    pub fn is_valid(&self) -> bool {
        if self.magic != ARBITER_SHM_MAGIC
            || self.version != ARBITER_SHM_VERSION
            || (self.seq_write & 1) != 0
            || self.cpu_ai_core_pct > 100
        {
            return false;
        }
        let raw = self.to_le_bytes();
        crc32c(&raw[..ARBITER_SHM_CRC_OFFSET]) == self.crc32c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arbiter_shm_frame_roundtrip_and_tamper_rejection() {
        let frame = ArbiterShmFrame::new_with_crc(
            FLAG_LEASE_PINNED | FLAG_SEAT0_HUMAN_ACTIVE,
            42,
            [12, 180, 25, 255],
            -2,
            75,
            0,
            1_500,
            128 * 1024 * 1024,
        );
        assert!(frame.is_valid());
        let bytes = frame.to_le_bytes();
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[0..8], b"DHARB001");
        let decoded = ArbiterShmFrame::from_le_bytes(&bytes).expect("valid decode");
        assert_eq!(decoded, frame);

        // Odd seq_write MUST fail closed.
        let odd = ArbiterShmFrame::new_with_crc(FLAG_LEASE_PINNED, 43, [0; 4], 0, 50, 0, 0, 0);
        assert!(!odd.is_valid());
        assert!(ArbiterShmFrame::from_le_bytes(&odd.to_le_bytes()).is_err());

        // Single-bit flip MUST trigger CRC32C mismatch.
        let mut tampered = bytes;
        tampered[34] ^= 0x01;
        assert!(ArbiterShmFrame::from_le_bytes(&tampered).is_err());

        // Bad magic MUST fail closed.
        let mut bad_magic = bytes;
        bad_magic[0] = b'X';
        assert!(ArbiterShmFrame::from_le_bytes(&bad_magic).is_err());
    }
}
