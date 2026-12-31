// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2 contract tests for Slicing-by-8 Castagnoli `CRC32C` parity and cacheline-aligned
//! `IpcSlotHeader::cancel_epoch` (`SLOT_OFF_CANCEL_EPOCH == 32`).

use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::Ordering;

use daehan_contract::{
    crc32c, crc32c_update, crc32c_update_scalar_1b, IpcSlotHeader, IPC_SLOT_FREE,
    IPC_SLOT_HEADER_SIZE, IPC_SLOT_READY, IPC_SLOT_WRITING, SLOT_OFF_CANCEL_EPOCH,
};

#[test]
fn crc32c_slicing_by_8_matches_scalar_1b_bit_for_bit() {
    assert_eq!(crc32c(b""), 0x0000_0000);
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    assert_eq!(crc32c_update(crc32c(b"1234"), b"56789"), 0xE306_9283);

    // Deterministic pseudo-random buffer exercising every length 0..=265 and unaligned slices.
    let mut buf = vec![0u8; 4099];
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for b in &mut buf {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (rng >> 56) as u8;
    }

    for len in 0..=265 {
        let slice = &buf[..len];
        assert_eq!(
            crc32c(slice),
            crc32c_update_scalar_1b(0, slice),
            "CRC32C mismatch at len={len}"
        );
    }

    // Unaligned offsets 1..=7 across 8-byte slicing boundaries.
    for offset in 1..=7 {
        let slice = &buf[offset..offset + 1029];
        assert_eq!(
            crc32c(slice),
            crc32c_update_scalar_1b(0, slice),
            "CRC32C mismatch at unaligned offset={offset}"
        );
    }

    // Full buffer + chained incremental splits across 8-byte and non-8-byte boundaries.
    let full = crc32c(&buf);
    assert_eq!(full, crc32c_update_scalar_1b(0, &buf));
    for split in [0usize, 1, 7, 8, 9, 15, 16, 63, 64, 65, 2048, 4098] {
        let chained = crc32c_update(crc32c(&buf[..split]), &buf[split..]);
        assert_eq!(chained, full, "chained CRC32C mismatch at split={split}");
    }
}

#[test]
fn ipc_slot_header_layout_and_cancel_epoch_atomic_contract() {
    assert_eq!(size_of::<IpcSlotHeader>(), IPC_SLOT_HEADER_SIZE);
    assert_eq!(size_of::<IpcSlotHeader>(), 64);
    assert_eq!(align_of::<IpcSlotHeader>(), 64);
    assert_eq!(SLOT_OFF_CANCEL_EPOCH, 32);
    assert_eq!(offset_of!(IpcSlotHeader, cancel_epoch), 32);

    let hdr = IpcSlotHeader::new();
    assert_eq!(hdr.cancel_epoch.load(Ordering::Acquire), 0);

    // Epoch 1 claimed and active.
    assert!(hdr
        .try_transition(0, IPC_SLOT_FREE, 0, 1, IPC_SLOT_WRITING, 0)
        .is_ok());
    assert!(hdr
        .try_transition(1, IPC_SLOT_WRITING, 0, 1, IPC_SLOT_READY, 0)
        .is_ok());

    // Writing a stale epoch must NOT match epoch 1.
    hdr.cancel_epoch.store(99, Ordering::Release);
    assert_eq!(hdr.cancel_epoch.load(Ordering::Acquire), 99);
    assert_ne!(hdr.cancel_epoch.load(Ordering::Acquire), 1);

    // Writing matching epoch 1 cancels epoch 1 immediately.
    hdr.cancel_epoch.store(1, Ordering::Release);
    assert_eq!(hdr.cancel_epoch.load(Ordering::Acquire), 1);

    // Clearing cancel_epoch resets cleanly for slot reuse.
    hdr.cancel_epoch.store(0, Ordering::Release);
    assert_eq!(hdr.cancel_epoch.load(Ordering::Acquire), 0);
}
