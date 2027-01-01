# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: Bit-exact `DHSENS02` multi-slot RGB24 mmap sensory ring writer/reader.

Wire-compatible with `crates/daehan-slab/src/sensory_multi_ring.rs` and
`crates/daehan-contract/src/crypto.rs::crc32c` (Castagnoli poly `0x82F63B78`).
"""
from __future__ import annotations

from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import struct
import time
from typing import Sequence

from .models import (
    SENSORY_GLOBAL_HEADER_BYTES, SENSORY_MAX_SLOT_PAYLOAD_BYTES, SENSORY_MULTI_MAGIC,
    SENSORY_MULTI_MAX_SLOTS, SENSORY_MULTI_VERSION, SENSORY_OFF_GLOBAL_EPOCH,
    SENSORY_OFF_KILL_SWITCH, SENSORY_OFF_SLOT_COUNT, SENSORY_OFF_SLOT_PAYLOAD_CAP,
    SENSORY_OFF_VERSION, SENSORY_SLOT_DESC_BYTES, SENSORY_SLOT_NAME_MAX_BYTES,
    SENSORY_SLOT_OFF_BYTE_LEN, SENSORY_SLOT_OFF_CRC32C, SENSORY_SLOT_OFF_FLAGS,
    SENSORY_SLOT_OFF_HEIGHT, SENSORY_SLOT_OFF_NAME_BYTES, SENSORY_SLOT_OFF_NAME_LEN,
    SENSORY_SLOT_OFF_SEQ, SENSORY_SLOT_OFF_TIMESTAMP_NS, SENSORY_SLOT_OFF_WIDTH,
    SENSORY_SLOT_SCREEN,
)

SENSORY_MULTI_RING_FILENAME: str = "sensory_multi.ring"
DEFAULT_SENSORY_SLOT_NAMES: tuple[str, ...] = (
    "ext", "wrist", "screen", "ipc_0", "ipc_1", "ipc_2", "ipc_3", "ipc_4", "ipc_5", "ipc_6", "ipc_7",
)
CACHELINE_ALIGN: int = 64
CRC32C_POLY_REFLECTED: int = 0x82F63B78


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = ((crc >> 1) ^ CRC32C_POLY_REFLECTED) if (crc & 1) else (crc >> 1)
        table.append(crc & 0xFFFFFFFF)
    return tuple(table)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Pure-Python Castagnoli CRC32C matching `daehan_contract::crc32c` (poly 0x82F63B78)."""
    table, crc = _CRC32C_TABLE, 0xFFFFFFFF
    for b in data:
        crc = (crc >> 8) ^ table[(crc ^ b) & 0xFF]
    return (~crc) & 0xFFFFFFFF


def align_up_64(n: int) -> int:
    if n <= 0 or n > SENSORY_MAX_SLOT_PAYLOAD_BYTES:
        raise ValueError(f"Invalid sensory slot payload capacity: {n}")
    aligned = (n + (CACHELINE_ALIGN - 1)) & ~(CACHELINE_ALIGN - 1)
    if aligned > SENSORY_MAX_SLOT_PAYLOAD_BYTES:
        raise ValueError(f"Aligned sensory slot payload capacity exceeds 16 MiB: {aligned}")
    return aligned


def blackout_rgb24_rects(
    rgb24: bytes | bytearray | memoryview, width: int, height: int, rects: Sequence[tuple[int, int, int, int]],
    margin_px: int = 8, scale_x: float = 1.0, scale_y: float = 1.0, origin_x: int = 0, origin_y: int = 0,
) -> bytes:
    """Overwrite `[x, y, w, h]` rectangles (+margin_px) with `0x00` directly on RGB24 pixels."""
    if not rects:
        return bytes(rgb24)
    buf, m, row_stride = bytearray(rgb24[: width * height * 3]), max(0, int(margin_px)), width * 3
    for rx, ry, rw, rh in rects:
        if rw <= 0 or rh <= 0:
            raise SensoryRingError("Degenerate password ROI bounds cannot be masked fail-closed")
        x0 = max(0, int(round((rx - origin_x - m) * scale_x)))
        y0 = max(0, int(round((ry - origin_y - m) * scale_y)))
        x1 = min(width, int(round((rx - origin_x + rw + m) * scale_x)))
        y1 = min(height, int(round((ry - origin_y + rh + m) * scale_y)))
        if x1 <= x0 or y1 <= y0:
            continue
        span = (x1 - x0) * 3
        zeros = bytes(span)
        for py in range(y0, y1):
            off = py * row_stride + x0 * 3
            buf[off : off + span] = zeros
    return bytes(buf)


def discover_sensory_dir(explicit: str | Path | None = None) -> Path | None:
    """Auto-discover writable sensory tmpfs dir: explicit -> DAEHAN_SENSORY_DIR -> /run/user/<UID>/daehan -> /run/daehan."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("DAEHAN_SENSORY_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    if os.name == "posix":
        candidates.extend([Path(f"/run/user/{os.getuid()}/daehan"), Path("/run/daehan")])
    for p in candidates:
        try:
            if p.is_dir() and os.access(p, os.W_OK):
                return p
        except OSError:
            continue
    return None


class SensoryRingError(RuntimeError):
    """Fail-closed DHSENS02 ring error."""


class KillSwitchEngagedError(SensoryRingError):
    """Raised when DHSENS02 kill_switch != 0."""


@dataclass(frozen=True)
class SensoryFrameSnapshot:
    slot_name: str
    seq: int
    width: int
    height: int
    timestamp_ns: int
    rgb24: bytes


class MultiSlotSensoryRingWriter:
    """Memory-mapped `DHSENS02` writer/reader with seqlock framing + Castagnoli CRC32C."""

    def __init__(
        self, path: str | Path, slot_names: Sequence[str] = DEFAULT_SENSORY_SLOT_NAMES,
        max_frame_bytes: int = 1280 * 720 * 3,
    ) -> None:
        self.path = Path(path)
        self._slot_names: list[str] = []
        self._slot_payload_cap: int = align_up_64(int(max_frame_bytes))
        self._fd: int = -1
        self._mm: mmap.mmap | None = None
        self._open_or_init(list(slot_names))

    def _open_or_init(self, requested_slots: list[str]) -> None:
        if not requested_slots or len(requested_slots) > SENSORY_MULTI_MAX_SLOTS or len(set(requested_slots)) != len(requested_slots):
            raise SensoryRingError(f"Invalid sensory slots: {requested_slots!r}")
        for name in requested_slots:
            if not (1 <= len(name.encode("ascii")) <= SENSORY_SLOT_NAME_MAX_BYTES):
                raise SensoryRingError(f"Invalid slot name: {name!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = self.path.is_file() and self.path.stat().st_size >= SENSORY_GLOBAL_HEADER_BYTES
        self._fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if existing:
                file_sz = os.fstat(self._fd).st_size
                mm = mmap.mmap(self._fd, file_sz, access=mmap.ACCESS_WRITE)
                if mm[0:8] == SENSORY_MULTI_MAGIC:
                    ver, cnt, cap = struct.unpack_from("<III", mm, SENSORY_OFF_VERSION)
                    exp_sz = SENSORY_GLOBAL_HEADER_BYTES + cnt * SENSORY_SLOT_DESC_BYTES + cnt * cap
                    if ver != SENSORY_MULTI_VERSION or cnt == 0 or cnt > SENSORY_MULTI_MAX_SLOTS or file_sz < exp_sz:
                        mm.close()
                        raise SensoryRingError("Corrupt or truncated DHSENS02 file")
                    names: list[str] = []
                    for idx in range(cnt):
                        desc = SENSORY_GLOBAL_HEADER_BYTES + idx * SENSORY_SLOT_DESC_BYTES
                        nlen = struct.unpack_from("<I", mm, desc + SENSORY_SLOT_OFF_NAME_LEN)[0]
                        if nlen == 0 or nlen > SENSORY_SLOT_NAME_MAX_BYTES:
                            mm.close()
                            raise SensoryRingError("Corrupt DHSENS02 slot name length")
                        names.append(bytes(mm[desc + SENSORY_SLOT_OFF_NAME_BYTES : desc + SENSORY_SLOT_OFF_NAME_BYTES + nlen]).decode("ascii"))
                    self._slot_names, self._slot_payload_cap = names, int(cap)
                    self._payload_base = SENSORY_GLOBAL_HEADER_BYTES + cnt * SENSORY_SLOT_DESC_BYTES
                    self._mm = mm
                    return
                mm.close()
            cnt = len(requested_slots)
            total_bytes = SENSORY_GLOBAL_HEADER_BYTES + cnt * SENSORY_SLOT_DESC_BYTES + cnt * self._slot_payload_cap
            os.ftruncate(self._fd, total_bytes)
            mm = mmap.mmap(self._fd, total_bytes, access=mmap.ACCESS_WRITE)
            mm[0:total_bytes] = bytes(total_bytes)
            mm[0:8] = SENSORY_MULTI_MAGIC
            struct.pack_into("<IIIIQ", mm, SENSORY_OFF_VERSION, SENSORY_MULTI_VERSION, cnt, self._slot_payload_cap, 0, 0)
            for idx, name in enumerate(requested_slots):
                desc, nb = SENSORY_GLOBAL_HEADER_BYTES + idx * SENSORY_SLOT_DESC_BYTES, name.encode("ascii")
                struct.pack_into("<I", mm, desc + SENSORY_SLOT_OFF_NAME_LEN, len(nb))
                mm[desc + SENSORY_SLOT_OFF_NAME_BYTES : desc + SENSORY_SLOT_OFF_NAME_BYTES + len(nb)] = nb
            self._slot_names = list(requested_slots)
            self._payload_base = SENSORY_GLOBAL_HEADER_BYTES + cnt * SENSORY_SLOT_DESC_BYTES
            self._mm = mm
        except Exception:
            self.close()
            raise

    @property
    def slot_names(self) -> list[str]:
        return list(self._slot_names)

    @property
    def slot_payload_capacity(self) -> int:
        return int(self._slot_payload_cap)

    def is_kill_switch_engaged(self) -> bool:
        return True if self._mm is None else (struct.unpack_from("<I", self._mm, SENSORY_OFF_KILL_SWITCH)[0] != 0)

    def _slot_index(self, slot_name: str) -> int:
        try:
            return self._slot_names.index(slot_name)
        except ValueError as exc:
            raise SensoryRingError(f"Unknown sensory slot: {slot_name!r}") from exc

    def publish_rgb24(
        self, width: int, height: int, rgb24: bytes | bytearray | memoryview, *,
        slot_name: str = SENSORY_SLOT_SCREEN, timestamp_ns: int | None = None,
    ) -> int:
        if self._mm is None or self.is_kill_switch_engaged():
            raise KillSwitchEngagedError("DHSENS02 kill switch engaged")
        idx, w, h, raw = self._slot_index(slot_name), int(width), int(height), bytes(rgb24)
        if w <= 0 or h <= 0 or len(raw) != w * h * 3:
            raise SensoryRingError(f"RGB24 dimension mismatch: {w}x{h} vs {len(raw)} bytes")
        if len(raw) > self._slot_payload_cap:
            raise SensoryRingError(f"Frame {len(raw)} B exceeds slot cap {self._slot_payload_cap} B")
        desc = SENSORY_GLOBAL_HEADER_BYTES + idx * SENSORY_SLOT_DESC_BYTES
        payload_off = self._payload_base + idx * self._slot_payload_cap
        cur_seq = struct.unpack_from("<Q", self._mm, desc + SENSORY_SLOT_OFF_SEQ)[0]
        if (cur_seq & 1) != 0:
            raise SensoryRingError(f"Concurrent write contention on slot {slot_name!r}")
        odd_seq = (cur_seq + 1) & 0xFFFFFFFFFFFFFFFF
        struct.pack_into("<Q", self._mm, desc + SENSORY_SLOT_OFF_SEQ, odd_seq)
        ts_ns = int(time.time_ns()) if timestamp_ns is None else int(timestamp_ns)
        self._mm[payload_off : payload_off + len(raw)] = raw
        struct.pack_into("<IIIIQ", self._mm, desc + SENSORY_SLOT_OFF_WIDTH, w, h, len(raw), crc32c(raw), ts_ns)
        struct.pack_into("<I", self._mm, desc + SENSORY_SLOT_OFF_FLAGS, 1)
        if self.is_kill_switch_engaged():
            self._mm[payload_off : payload_off + self._slot_payload_cap] = bytes(self._slot_payload_cap)
            struct.pack_into("<Q", self._mm, desc + SENSORY_SLOT_OFF_SEQ, 0)
            raise KillSwitchEngagedError("DHSENS02 kill switch engaged mid-write")
        pub_seq = (odd_seq + 1) & 0xFFFFFFFFFFFFFFFF
        struct.pack_into("<Q", self._mm, desc + SENSORY_SLOT_OFF_SEQ, pub_seq)
        epoch = struct.unpack_from("<Q", self._mm, SENSORY_OFF_GLOBAL_EPOCH)[0]
        struct.pack_into("<Q", self._mm, SENSORY_OFF_GLOBAL_EPOCH, (epoch + 1) & 0xFFFFFFFFFFFFFFFF)
        return pub_seq

    def read_rgb24(self, slot_name: str = SENSORY_SLOT_SCREEN) -> SensoryFrameSnapshot:
        if self._mm is None or self.is_kill_switch_engaged():
            raise KillSwitchEngagedError("DHSENS02 kill switch engaged")
        idx = self._slot_index(slot_name)
        desc = SENSORY_GLOBAL_HEADER_BYTES + idx * SENSORY_SLOT_DESC_BYTES
        payload_off = self._payload_base + idx * self._slot_payload_cap
        for _ in range(16):
            if self.is_kill_switch_engaged():
                raise KillSwitchEngagedError("DHSENS02 kill switch engaged")
            s1 = struct.unpack_from("<Q", self._mm, desc + SENSORY_SLOT_OFF_SEQ)[0]
            if s1 == 0:
                raise SensoryRingError(f"Sensory slot {slot_name!r} is empty")
            if (s1 & 1) != 0:
                continue
            w, h, byte_len, expected_crc, ts_ns = struct.unpack_from("<IIIIQ", self._mm, desc + SENSORY_SLOT_OFF_WIDTH)
            if byte_len == 0 or byte_len > self._slot_payload_cap or byte_len != w * h * 3:
                if struct.unpack_from("<Q", self._mm, desc + SENSORY_SLOT_OFF_SEQ)[0] != s1:
                    continue
                raise SensoryRingError(f"Invalid RGB24 geometry {w}x{h} ({byte_len} B)")
            buf = bytes(self._mm[payload_off : payload_off + byte_len])
            if struct.unpack_from("<Q", self._mm, desc + SENSORY_SLOT_OFF_SEQ)[0] != s1:
                continue
            if self.is_kill_switch_engaged():
                raise KillSwitchEngagedError("DHSENS02 kill switch engaged")
            actual_crc = crc32c(buf)
            if actual_crc != expected_crc:
                raise SensoryRingError(f"CRC32C mismatch: expected 0x{expected_crc:08x}, actual 0x{actual_crc:08x}")
            return SensoryFrameSnapshot(slot_name=slot_name, seq=s1, width=w, height=h, timestamp_ns=ts_ns, rgb24=buf)
        raise SensoryRingError(f"Concurrent write contention reading slot {slot_name!r}")

    def engage_kill_switch(self) -> None:
        if self._mm is None:
            return
        struct.pack_into("<I", self._mm, SENSORY_OFF_KILL_SWITCH, 1)
        zeros = bytes(self._slot_payload_cap)
        for idx in range(len(self._slot_names)):
            desc = SENSORY_GLOBAL_HEADER_BYTES + idx * SENSORY_SLOT_DESC_BYTES
            # Match Rust `sensory_multi_ring.rs`: zero SEQ/WIDTH/HEIGHT/BYTE_LEN/CRC/TS (0..32) and FLAGS (36), preserve NAME_LEN (32).
            struct.pack_into("<QIIIIQ", self._mm, desc + SENSORY_SLOT_OFF_SEQ, 0, 0, 0, 0, 0, 0)
            struct.pack_into("<I", self._mm, desc + SENSORY_SLOT_OFF_FLAGS, 0)
            off = self._payload_base + idx * self._slot_payload_cap
            self._mm[off : off + self._slot_payload_cap] = zeros

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except OSError:
                pass
            self._mm = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __enter__(self) -> "MultiSlotSensoryRingWriter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
