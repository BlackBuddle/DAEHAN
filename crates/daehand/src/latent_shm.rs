// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `M27` — Lock-free Seqlock publisher/reader over `/dev/shm/daehan_h_lang` on Linux
//! (safe file / in-memory Seqlock fallback on Windows tests), odd `seq_version` while writing,
//! even + Castagnoli `CRC32C` on commit, `0 B` heap allocation on steady-state publish,
//! `#![forbid(unsafe_code)]`, air-gapped (`0` networking), `0` external crates.

use core::fmt;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use daehan_contract::{
    clamp_vla_control_scalar, decode_frame_verified, encode_frame_into, project_hidden_to_h_lang,
    VlaLatentError, VlaLatentFrame, VLA_LATENT_DIM, VLA_LATENT_FRAME_SIZE,
};

/// Canonical Linux SHM path for the `0-token` VLA latent subgoal bridge (`M27`).
pub const DEFAULT_VLA_LATENT_SHM_PATH: &str = "/dev/shm/daehan_h_lang";

/// Number of `u64` payload words after the leading `seq_version` word (`39 * 8 = 312 B`,
/// total `40 * 8 = 320 B == VLA_LATENT_FRAME_SIZE`).
const PAYLOAD_U64_WORDS: usize = (VLA_LATENT_FRAME_SIZE / 8) - 1;
const _: () = assert!((PAYLOAD_U64_WORDS + 1) * 8 == VLA_LATENT_FRAME_SIZE);

/// Default reader spin ceiling before reporting `TornReadExhausted`.
pub const DEFAULT_SEQLOCK_MAX_SPINS: usize = 10_000;

/// Errors emitted by [`LatentShmBridge`] / [`LatentShmReader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LatentShmError {
    InvalidPath(String),
    Io(String),
    NoFramePublished,
    TornReadExhausted,
    InvalidFrame(VlaLatentError),
}

impl fmt::Display for LatentShmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(msg) => write!(f, "invalid latent SHM path: {msg}"),
            Self::Io(msg) => write!(f, "latent SHM I/O error: {msg}"),
            Self::NoFramePublished => write!(f, "no VLA latent frame has been published yet"),
            Self::TornReadExhausted => {
                write!(f, "Seqlock reader exceeded max_spins due to writer contention")
            }
            Self::InvalidFrame(e) => write!(f, "VLA latent frame verification failed: {e}"),
        }
    }
}

impl std::error::Error for LatentShmError {}

/// Cacheline-aligned (`64 B`), `320 B` lock-free Seqlock slot (`100%` safe Rust atomics).
#[repr(C, align(64))]
struct AtomicSeqlockSlot {
    seq: AtomicU64,
    words: [AtomicU64; PAYLOAD_U64_WORDS],
}

const _: () = assert!(core::mem::align_of::<AtomicSeqlockSlot>() == 64);
const _: () = assert!(core::mem::size_of::<AtomicSeqlockSlot>() == VLA_LATENT_FRAME_SIZE);

impl AtomicSeqlockSlot {
    fn new_zeroed() -> Self {
        Self {
            seq: AtomicU64::new(0),
            words: core::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

#[cfg(unix)]
fn file_write_all_at(file: &File, mut offset: u64, mut data: &[u8]) -> Result<(), LatentShmError> {
    use std::os::unix::fs::FileExt;
    while !data.is_empty() {
        let n = file
            .write_at(data, offset)
            .map_err(|e| LatentShmError::Io(e.to_string()))?;
        if n == 0 {
            return Err(LatentShmError::Io("short write_at (0 bytes)".to_owned()));
        }
        offset += n as u64;
        data = &data[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn file_read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<(), LatentShmError> {
    use std::os::unix::fs::FileExt;
    while !dst.is_empty() {
        let n = file
            .read_at(dst, offset)
            .map_err(|e| LatentShmError::Io(e.to_string()))?;
        if n == 0 {
            return Err(LatentShmError::Io("unexpected EOF in read_at".to_owned()));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn file_write_all_at(file: &File, mut offset: u64, mut data: &[u8]) -> Result<(), LatentShmError> {
    use std::os::windows::fs::FileExt;
    while !data.is_empty() {
        let n = file
            .seek_write(data, offset)
            .map_err(|e| LatentShmError::Io(e.to_string()))?;
        if n == 0 {
            return Err(LatentShmError::Io("short seek_write (0 bytes)".to_owned()));
        }
        offset += n as u64;
        data = &data[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn file_read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<(), LatentShmError> {
    use std::os::windows::fs::FileExt;
    while !dst.is_empty() {
        let n = file
            .seek_read(dst, offset)
            .map_err(|e| LatentShmError::Io(e.to_string()))?;
        if n == 0 {
            return Err(LatentShmError::Io("unexpected EOF in seek_read".to_owned()));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

fn validate_shm_path(path: &Path) -> Result<(), LatentShmError> {
    let s = path.to_string_lossy();
    if s.is_empty() || s.contains('\0') {
        return Err(LatentShmError::InvalidPath(
            "path must be non-empty and contain no NUL bytes".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn read_linux_euid() -> Result<u32, LatentShmError> {
    let raw = std::fs::read_to_string("/proc/self/status")
        .map_err(|e| LatentShmError::Io(format!("read /proc/self/status: {e}")))?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let mut it = rest.split_whitespace();
            let _real = it.next();
            let eff = it.next().ok_or_else(|| {
                LatentShmError::Io("malformed Uid line in /proc/self/status".to_owned())
            })?;
            return eff
                .parse::<u32>()
                .map_err(|e| LatentShmError::Io(format!("parse effective uid: {e}")));
        }
    }
    Err(LatentShmError::Io(
        "Uid line missing in /proc/self/status".to_owned(),
    ))
}

fn open_or_create_shm_file(path: &Path) -> Result<File, LatentShmError> {
    validate_shm_path(path)?;
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_arch = "aarch64")]
        const O_NOFOLLOW_FLAG: i32 = 0x100000;
        #[cfg(not(target_arch = "aarch64"))]
        const O_NOFOLLOW_FLAG: i32 = 0x20000;
        const O_CLOEXEC_FLAG: i32 = 0x80000;
        opts.custom_flags(O_NOFOLLOW_FLAG | O_CLOEXEC_FLAG)
            .mode(0o600);
    }
    let file = opts
        .open(path)
        .map_err(|e| LatentShmError::Io(format!("open '{}': {e}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|e| LatentShmError::Io(format!("stat '{}': {e}", path.display())))?;
    if !meta.file_type().is_file() {
        return Err(LatentShmError::InvalidPath(format!(
            "'{}' is not a regular file",
            path.display()
        )));
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        let my_euid = read_linux_euid()?;
        if meta.uid() != my_euid {
            return Err(LatentShmError::InvalidPath(format!(
                "'{}' owner uid {} does not match process euid {}",
                path.display(),
                meta.uid(),
                my_euid
            )));
        }
        if (meta.mode() & 0o022) != 0 {
            return Err(LatentShmError::InvalidPath(format!(
                "'{}' has overly permissive mode {:o} (group/other write forbidden)",
                path.display(),
                meta.mode() & 0o777
            )));
        }
    }
    if meta.len() < VLA_LATENT_FRAME_SIZE as u64 {
        file.set_len(VLA_LATENT_FRAME_SIZE as u64)
            .map_err(|e| LatentShmError::Io(format!("set_len '{}': {e}", path.display())))?;
    }
    Ok(file)
}

/// Lock-free-reader / mutex-serialized-writer Seqlock bridge for `0-token` [`VlaLatentFrame`]s (`M27`).
///
/// - Steady-state [`Self::publish_frame`] and [`Self::publish_hidden_state`] perform **0 B heap
///   allocation** (stack-only `[u8; 320]` wire encoding + atomic `SeqlockSlot` stores + optional
///   positional `pwrite`/`seek_write` to `/dev/shm/daehan_h_lang`).
/// - Serializes concurrent writers via `write_lock: Mutex<()>` so parallel callers can never
///   corrupt the Seqlock sequence or CRC32C payload.
/// - Guarantees odd `seq_version` while writing and non-zero even `seq_version` + `CRC32C` on commit.
pub struct LatentShmBridge {
    write_lock: Mutex<()>,
    slot: Arc<AtomicSeqlockSlot>,
    file: Option<File>,
    backing_path: Option<PathBuf>,
    publish_count: Arc<AtomicU64>,
    torn_retries: Arc<AtomicU64>,
}

/// Lock-free cloneable reader handle sharing a [`LatentShmBridge`]'s atomic Seqlock slot.
#[derive(Clone)]
pub struct LatentShmReader {
    slot: Arc<AtomicSeqlockSlot>,
    torn_retries: Arc<AtomicU64>,
}

impl LatentShmBridge {
    /// Construct an in-memory lock-free Seqlock bridge (`0` FS I/O; safe fallback on Windows tests).
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            write_lock: Mutex::new(()),
            slot: Arc::new(AtomicSeqlockSlot::new_zeroed()),
            file: None,
            backing_path: None,
            publish_count: Arc::new(AtomicU64::new(0)),
            torn_retries: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Open a file-backed Seqlock bridge at `path` (e.g. `/dev/shm/daehan_h_lang` on Linux or an
    /// isolated test file on Windows/Linux).
    pub fn open_path(path: &Path) -> Result<Self, LatentShmError> {
        let file = open_or_create_shm_file(path)?;
        Ok(Self {
            write_lock: Mutex::new(()),
            slot: Arc::new(AtomicSeqlockSlot::new_zeroed()),
            file: Some(file),
            backing_path: Some(path.to_path_buf()),
            publish_count: Arc::new(AtomicU64::new(0)),
            torn_retries: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Open the default bridge: `/dev/shm/daehan_h_lang` on Linux, or in-memory Seqlock fallback
    /// on Windows/non-Linux hosts.
    pub fn open_default() -> Result<Self, LatentShmError> {
        #[cfg(target_os = "linux")]
        {
            Self::open_path(Path::new(DEFAULT_VLA_LATENT_SHM_PATH))
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(Self::in_memory())
        }
    }

    /// Create a cloneable lock-free [`LatentShmReader`] attached to this bridge's Seqlock slot.
    #[must_use]
    pub fn reader(&self) -> LatentShmReader {
        LatentShmReader {
            slot: Arc::clone(&self.slot),
            torn_retries: Arc::clone(&self.torn_retries),
        }
    }

    #[inline]
    #[must_use]
    pub fn backing_path(&self) -> Option<&Path> {
        self.backing_path.as_deref()
    }

    #[inline]
    #[must_use]
    pub fn publish_count(&self) -> u64 {
        self.publish_count.load(Ordering::Relaxed)
    }

    #[inline]
    #[must_use]
    pub fn torn_retry_count(&self) -> u64 {
        self.torn_retries.load(Ordering::Relaxed)
    }

    #[inline]
    #[must_use]
    pub fn current_seq_version(&self) -> u64 {
        self.slot.seq.load(Ordering::Acquire)
    }

    /// Publish a `CRC32C`-sealed [`VlaLatentFrame`] into the lock-free Seqlock slot (and optional
    /// backing SHM file) with **0 B heap allocation** on steady-state publish.
    ///
    /// Returns the committed even `seq_version` (`2, 4, 6, ...`).
    pub fn publish_frame(
        &self,
        monotonic_ns: u64,
        task_hash: u64,
        recommended_stiffness: f32,
        recommended_vel_scale: f32,
        h_lang_fp16: [u16; VLA_LATENT_DIM],
    ) -> Result<u64, LatentShmError> {
        let _writer_guard = self
            .write_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let cur = self.slot.seq.load(Ordering::Relaxed);
        let next_odd = if (cur & 1) == 0 {
            cur.wrapping_add(1)
        } else {
            cur.wrapping_add(2)
        };
        let next_even = next_odd.wrapping_add(1);
        // Never wrap to 0 (uninitialized sentinel): jump to (1, 2).
        let (odd_seq, even_seq) = if even_seq_is_zero(next_even) {
            (1u64, 2u64)
        } else {
            (next_odd, next_even)
        };

        // Stack-only frame serialization (0 B heap allocation!).
        let frame = VlaLatentFrame {
            seq_version: even_seq,
            monotonic_ns,
            task_hash,
            recommended_stiffness: clamp_vla_control_scalar(recommended_stiffness),
            recommended_vel_scale: clamp_vla_control_scalar(recommended_vel_scale),
            h_lang_fp16,
            crc32c: 0,
            _pad: [0u8; 4],
        };
        let mut wire = [0u8; VLA_LATENT_FRAME_SIZE];
        encode_frame_into(&frame, &mut wire);

        // 1. Mark Seqlock odd (write in progress).
        self.slot.seq.store(odd_seq, Ordering::Release);
        fence(Ordering::Release);

        // 2. Write all 39 payload u64 words (bytes 8..320) from stack buffer.
        for i in 0..PAYLOAD_U64_WORDS {
            let off = (i + 1) * 8;
            let word = u64::from_le_bytes([
                wire[off],
                wire[off + 1],
                wire[off + 2],
                wire[off + 3],
                wire[off + 4],
                wire[off + 5],
                wire[off + 6],
                wire[off + 7],
            ]);
            self.slot.words[i].store(word, Ordering::Relaxed);
        }

        // 3. Release fence + commit even seq_version.
        fence(Ordering::Release);
        self.slot.seq.store(even_seq, Ordering::Release);

        // 4. Mirror to backing file using odd -> payload -> even positional writes (0 B heap alloc).
        if let Some(ref file) = self.file {
            file_write_all_at(file, 0, &odd_seq.to_le_bytes())?;
            file_write_all_at(file, 8, &wire[8..VLA_LATENT_FRAME_SIZE])?;
            file_write_all_at(file, 0, &even_seq.to_le_bytes())?;
        }

        self.publish_count.fetch_add(1, Ordering::Relaxed);
        Ok(even_seq)
    }

    /// Project a hidden-state `f32` slice directly to `h_lang_fp16` and publish (`0 B` heap alloc,
    /// `0` generated tokens, `lm_head` bypassed).
    pub fn publish_hidden_state(
        &self,
        monotonic_ns: u64,
        task_hash: u64,
        recommended_stiffness: f32,
        recommended_vel_scale: f32,
        hidden: &[f32],
    ) -> Result<u64, LatentShmError> {
        let h_lang_fp16 = project_hidden_to_h_lang(hidden);
        self.publish_frame(
            monotonic_ns,
            task_hash,
            recommended_stiffness,
            recommended_vel_scale,
            h_lang_fp16,
        )
    }

    /// Perform a torn-free, `CRC32C`-verified Seqlock read from this bridge.
    pub fn read_latest(&self, max_spins: usize) -> Result<VlaLatentFrame, LatentShmError> {
        read_from_atomic_slot(&self.slot, &self.torn_retries, max_spins)
    }
}

#[inline]
const fn even_seq_is_zero(seq: u64) -> bool {
    seq == 0
}

fn read_from_atomic_slot(
    slot: &AtomicSeqlockSlot,
    torn_retries: &AtomicU64,
    max_spins: usize,
) -> Result<VlaLatentFrame, LatentShmError> {
    let spins = max_spins.max(1);
    let mut wire = [0u8; VLA_LATENT_FRAME_SIZE];
    for _ in 0..spins {
        let seq1 = slot.seq.load(Ordering::Acquire);
        if seq1 == 0 {
            return Err(LatentShmError::NoFramePublished);
        }
        if (seq1 & 1) != 0 {
            torn_retries.fetch_add(1, Ordering::Relaxed);
            core::hint::spin_loop();
            continue;
        }
        wire[0..8].copy_from_slice(&seq1.to_le_bytes());
        for i in 0..PAYLOAD_U64_WORDS {
            let word = slot.words[i].load(Ordering::Relaxed);
            let off = (i + 1) * 8;
            wire[off..off + 8].copy_from_slice(&word.to_le_bytes());
        }
        fence(Ordering::Acquire);
        let seq2 = slot.seq.load(Ordering::Acquire);
        if seq1 != seq2 {
            torn_retries.fetch_add(1, Ordering::Relaxed);
            core::hint::spin_loop();
            continue;
        }
        return decode_frame_verified(&wire).map_err(LatentShmError::InvalidFrame);
    }
    Err(LatentShmError::TornReadExhausted)
}

impl LatentShmReader {
    /// Perform a torn-free, `CRC32C`-verified Seqlock read (`0 B` heap allocation).
    pub fn read_latest(&self, max_spins: usize) -> Result<VlaLatentFrame, LatentShmError> {
        read_from_atomic_slot(&self.slot, &self.torn_retries, max_spins)
    }

    #[inline]
    #[must_use]
    pub fn torn_retry_count(&self) -> u64 {
        self.torn_retries.load(Ordering::Relaxed)
    }
}

/// Read and verify the latest [`VlaLatentFrame`] directly from a backing SHM file path using the
/// Seqlock odd/even protocol + `CRC32C` verification (cross-process reader path).
pub fn read_latest_from_shm_file(
    path: &Path,
    max_spins: usize,
) -> Result<VlaLatentFrame, LatentShmError> {
    validate_shm_path(path)?;
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(target_arch = "aarch64")]
        const O_NOFOLLOW_FLAG: i32 = 0x100000;
        #[cfg(not(target_arch = "aarch64"))]
        const O_NOFOLLOW_FLAG: i32 = 0x20000;
        const O_CLOEXEC_FLAG: i32 = 0x80000;
        opts.custom_flags(O_NOFOLLOW_FLAG | O_CLOEXEC_FLAG);
    }
    let file = opts
        .open(path)
        .map_err(|e| LatentShmError::Io(format!("open '{}': {e}", path.display())))?;

    let spins = max_spins.max(1);
    let mut wire = [0u8; VLA_LATENT_FRAME_SIZE];
    let mut seq_buf = [0u8; 8];
    for _ in 0..spins {
        file_read_exact_at(&file, 0, &mut seq_buf)?;
        let seq1 = u64::from_le_bytes(seq_buf);
        if seq1 == 0 {
            return Err(LatentShmError::NoFramePublished);
        }
        if (seq1 & 1) != 0 {
            core::hint::spin_loop();
            continue;
        }
        file_read_exact_at(&file, 0, &mut wire)?;
        file_read_exact_at(&file, 0, &mut seq_buf)?;
        let seq2 = u64::from_le_bytes(seq_buf);
        let wire_seq = u64::from_le_bytes([
            wire[0], wire[1], wire[2], wire[3], wire[4], wire[5], wire[6], wire[7],
        ]);
        if seq1 != seq2 || seq1 != wire_seq {
            core::hint::spin_loop();
            continue;
        }
        return decode_frame_verified(&wire).map_err(LatentShmError::InvalidFrame);
    }
    Err(LatentShmError::TornReadExhausted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_contract::f32_to_fp16;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    #[test]
    fn test_seqlock_concurrent_zero_torn_reads_and_monotonic_seq() {
        let bridge = Arc::new(LatentShmBridge::in_memory());
        let done = Arc::new(AtomicBool::new(false));

        // Seed initial coherent frame before spawning readers.
        let init_seq = bridge
            .publish_frame(0, 0, 0.5, 0.5, [f32_to_fp16(0.0); VLA_LATENT_DIM])
            .unwrap();
        assert_eq!(init_seq, 2);

        let mut reader_handles = Vec::new();
        for _ in 0..4 {
            let reader = bridge.reader();
            let done_r = Arc::clone(&done);
            reader_handles.push(thread::spawn(move || {
                let mut reads = 0u64;
                let mut last_seq = 0u64;
                while !done_r.load(Ordering::Acquire) || reads < 500 {
                    let frame = reader
                        .read_latest(DEFAULT_SEQLOCK_MAX_SPINS)
                        .expect("Seqlock read must never return a torn or invalid CRC frame");
                    assert_eq!(frame.seq_version & 1, 0, "seq must always be even");
                    assert!(
                        frame.seq_version >= last_seq,
                        "seq must be monotonically non-decreasing: {} < {}",
                        frame.seq_version,
                        last_seq
                    );
                    last_seq = frame.seq_version;
                    // Verify internal cross-field coherence: monotonic_ns == task_hash == expected fill!
                    let expected_bits = f32_to_fp16(((frame.task_hash % 100) as f32) * 0.01);
                    assert_eq!(frame.monotonic_ns, frame.task_hash);
                    assert_eq!(frame.h_lang_fp16[0], expected_bits);
                    assert_eq!(frame.h_lang_fp16[VLA_LATENT_DIM - 1], expected_bits);
                    reads += 1;
                    if done_r.load(Ordering::Acquire) && reads >= 500 {
                        break;
                    }
                }
                reads
            }));
        }

        // Single writer rapidly publishing 4,000 coherent frames.
        for iter in 1u64..=4_000 {
            let bits = f32_to_fp16(((iter % 100) as f32) * 0.01);
            let seq = bridge
                .publish_frame(iter, iter, 0.25, 0.85, [bits; VLA_LATENT_DIM])
                .unwrap();
            assert_eq!(seq & 1, 0);
        }
        done.store(true, Ordering::Release);

        let mut total_reads = 0u64;
        for h in reader_handles {
            total_reads += h.join().expect("reader thread clean exit");
        }
        assert!(total_reads >= 2_000);
        assert_eq!(bridge.publish_count(), 4_001);
    }

    #[test]
    fn test_file_backed_shm_roundtrip_and_nan_clamp() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "daehan_h_lang_test_{}_{}.shm",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));

        let bridge = LatentShmBridge::open_path(&path).expect("open file-backed bridge");
        let hidden = vec![0.3f32; 256];
        let seq = bridge
            .publish_hidden_state(42_000, 0xABCD_1234, f32::NAN, 9.5, &hidden)
            .expect("publish hidden state");
        assert_eq!(seq, 2);

        let from_mem = bridge.read_latest(128).expect("read from mem");
        let from_file = read_latest_from_shm_file(&path, 128).expect("read from file");
        assert_eq!(from_mem, from_file);
        assert_eq!(from_file.recommended_stiffness, 0.1);
        assert_eq!(from_file.recommended_vel_scale, 1.0);
        assert_eq!(from_file.task_hash, 0xABCD_1234);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_concurrent_multi_writer_seqlock_zero_torn_crc() {
        let bridge = Arc::new(LatentShmBridge::in_memory());
        let done = Arc::new(AtomicBool::new(false));
        let mut writers = Vec::new();
        for wid in 0u64..4 {
            let b = Arc::clone(&bridge);
            writers.push(std::thread::spawn(move || {
                for iter in 1u64..=400 {
                    let bits = f32_to_fp16(((wid * 10 + (iter % 10)) as f32) * 0.01);
                    let seq = b
                        .publish_frame(iter, wid, 0.4, 0.8, [bits; VLA_LATENT_DIM])
                        .expect("serialized publish must succeed");
                    assert_eq!(seq & 1, 0);
                }
            }));
        }
        let mut readers = Vec::new();
        for _ in 0..2 {
            let r = bridge.reader();
            let flag = Arc::clone(&done);
            readers.push(std::thread::spawn(move || {
                let mut ok_reads = 0u64;
                while !flag.load(Ordering::Acquire) {
                    match r.read_latest(256) {
                        Ok(frame) => {
                            let expected_bits = frame.h_lang_fp16[0];
                            for &v in &frame.h_lang_fp16 {
                                assert_eq!(v, expected_bits, "torn frame detected across concurrent writers");
                            }
                            ok_reads += 1;
                        }
                        Err(LatentShmError::NoFramePublished)
                        | Err(LatentShmError::TornReadExhausted) => {}
                        Err(e) => panic!("unexpected SHM error under concurrent writers: {e}"),
                    }
                }
                ok_reads
            }));
        }
        for w in writers {
            w.join().unwrap();
        }
        done.store(true, Ordering::Release);
        for r in readers {
            let _ = r.join().unwrap();
        }
        assert_eq!(bridge.publish_count(), 1_600);
    }
}
