# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Core: 160x90 BT.601 luma downsampling, FNV-1a 64-bit hash, caret/clock-masked
`diff_gray` (TF-4), and pre-click TOCTOU `roi_diff`.

Zero OS, UI, HTTP, mmap, socket, ctypes, or subprocess imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

GRID_W: int = 160
GRID_H: int = 90
GRID_PIXELS: int = GRID_W * GRID_H

_FNV64_OFFSET: int = 0xCBF29CE484222325
_FNV64_PRIME: int = 0x100000001B3
_FNV64_MASK: int = 0xFFFFFFFFFFFFFFFF


def rgb24_to_luma_160x90(rgb_bytes: bytes | bytearray | memoryview, width: int, height: int) -> list[int]:
    """Convert packed row-major RGB24 buffer to 160x90 BT.601 integer luma grid."""
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid RGB24 dimensions: {w}x{h}")
    if len(rgb_bytes) < w * h * 3:
        raise ValueError(f"RGB24 buffer too small: {len(rgb_bytes)} < {w * h * 3}")
    src = memoryview(rgb_bytes)
    out = [0] * GRID_PIXELS
    sx_offsets = [min(w - 1, (gx * w) // GRID_W) * 3 for gx in range(GRID_W)]
    for gy in range(GRID_H):
        sy = min(h - 1, (gy * h) // GRID_H)
        row_off = sy * w * 3
        dst_off = gy * GRID_W
        for gx, x_off in enumerate(sx_offsets):
            p = row_off + x_off
            out[dst_off + gx] = (77 * src[p] + 150 * src[p + 1] + 29 * src[p + 2]) >> 8
    return out


def screen_luma_hash64(luma_160x90: Sequence[int]) -> int:
    """Compute deterministic 64-bit FNV-1a hash over 160x90 luma bytes."""
    h = _FNV64_OFFSET
    for v in luma_160x90:
        h ^= (int(v) & 0xFF)
        h = (h * _FNV64_PRIME) & _FNV64_MASK
    return h


def screen_luma_hash_hex(luma_160x90: Sequence[int]) -> str:
    """Return 16-char lowercase hex representation of `screen_luma_hash64`."""
    return f"{screen_luma_hash64(luma_160x90):016x}"


def is_masked_region(gx: int, gy: int) -> bool:
    """Mask top/bottom clock corners and center status-bar clock band."""
    return (gy <= 3 or gy >= GRID_H - 4) and (gx >= GRID_W - 22 or (66 <= gx <= 94))


@dataclass(frozen=True)
class GrayDiffResult:
    changed: bool
    mean: float
    frac: float
    raw_changed: int


@dataclass(frozen=True)
class RoiDiffResult:
    stale: bool
    mean: float
    frac: float


def diff_gray(
    prev_luma: Sequence[int],
    curr_luma: Sequence[int],
    noise_tol: int = 12,
) -> GrayDiffResult:
    """TF-4 caret/clock-masked 160x90 gray diff (`changed` iff `mean >= 0.5 || frac >= 0.0025`)."""
    if len(prev_luma) != GRID_PIXELS or len(curr_luma) != GRID_PIXELS:
        raise ValueError(f"Expected {GRID_PIXELS} luma samples, got {len(prev_luma)} and {len(curr_luma)}")
    changed = 0
    total = 0
    abs_sum = 0
    changed_coords: list[tuple[int, int]] = []
    tol = max(0, int(noise_tol))
    for gy in range(GRID_H):
        off = gy * GRID_W
        for gx in range(GRID_W):
            if is_masked_region(gx, gy):
                continue
            d = abs(int(curr_luma[off + gx]) - int(prev_luma[off + gx]))
            total += 1
            if d > tol:
                changed += 1
                abs_sum += d
                if len(changed_coords) <= 8:
                    changed_coords.append((gx, gy))
    # Suppress isolated thin blinking caret (<= 6 cells, w <= 1, h <= 6)
    if 0 < changed <= 6:
        xs = [p[0] for p in changed_coords]
        ys = [p[1] for p in changed_coords]
        if (max(xs) - min(xs)) <= 1 and (max(ys) - min(ys)) <= 6:
            return GrayDiffResult(changed=False, mean=0.0, frac=0.0, raw_changed=changed)
    mean_d = abs_sum / float(max(1, total))
    frac = changed / float(max(1, total))
    return GrayDiffResult(
        changed=(mean_d >= 0.5) or (frac >= 0.0025),
        mean=mean_d,
        frac=frac,
        raw_changed=changed,
    )


def roi_diff(
    prev_luma: Sequence[int],
    curr_luma: Sequence[int],
    x_norm_1000: int,
    y_norm_1000: int,
    radius_norm: int = 40,
) -> RoiDiffResult:
    """Pre-click local ROI TOCTOU diff (`stale=True` iff `mean >= 20.0 || frac >= 0.35`)."""
    if len(prev_luma) != GRID_PIXELS or len(curr_luma) != GRID_PIXELS:
        raise ValueError(f"Expected {GRID_PIXELS} luma samples, got {len(prev_luma)} and {len(curr_luma)}")
    cx = (max(0, min(1000, int(x_norm_1000))) * GRID_W) // 1000
    cy = (max(0, min(1000, int(y_norm_1000))) * GRID_H) // 1000
    rx = max(2, (max(1, int(radius_norm)) * GRID_W) // 1000)
    ry = max(2, (max(1, int(radius_norm)) * GRID_H) // 1000)
    x0, x1 = max(0, cx - rx), min(GRID_W, cx + rx + 1)
    y0, y1 = max(0, cy - ry), min(GRID_H, cy + ry + 1)
    total = 0
    changed = 0
    abs_sum = 0
    for gy in range(y0, y1):
        off = gy * GRID_W
        for gx in range(x0, x1):
            d = abs(int(curr_luma[off + gx]) - int(prev_luma[off + gx]))
            total += 1
            abs_sum += d
            if d > 12:
                changed += 1
    mean_d = abs_sum / float(max(1, total))
    frac = changed / float(max(1, total))
    return RoiDiffResult(stale=(mean_d >= 20.0) or (frac >= 0.35), mean=mean_d, frac=frac)
