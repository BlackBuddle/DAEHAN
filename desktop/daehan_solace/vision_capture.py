# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Pure-Python v3.6.0 multimodal VLM screen capture, 24-bit BMP codec,
`sensory://screen` ring publisher, and fail-closed password-screen suppression.

INVARIANTS:
- Stdlib only (zero external Python deps, zero PIL/numpy/GTK3 dependency).
- Zero temp disk writes for BMP data-URI screen frames.
- Fail-closed privacy guard: suppresses pixel capture & encoding BEFORE
  touching X11/framebuffers whenever any password/PIN/secret element is present.
- 100% wire-compatible with `crates/daehan-core/src/image_codec.rs::decode_bmp_to_rgb24`.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
import re
import struct
from typing import Callable
import zlib

from .eye import FrameChangeDetector, capture_x11_root_frame
from .models import ElementRef, MonitorRect, is_headless_monitors

BMP_PIXEL_OFFSET: int = 54
BMP_DIB_HEADER_SIZE: int = 40
BMP_MAX_DIM: int = 4096
SENSORY_RING_MAGIC: bytes = b"DHSCRN01"

_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "passcode",
    "passphrase",
    "secret",
    "비밀번호",
    "암호",
    "보안코드",
)
_SENSITIVE_WORD_RE = re.compile(r"\b(?:pin|otp|2fa|cvv|totp|token)\b", re.IGNORECASE)


def _downsample_rgb24_nearest(
    width: int,
    height: int,
    rgb24: bytes | bytearray | memoryview,
    max_width: int,
    max_height: int,
) -> tuple[int, int, bytes | memoryview]:
    """Aspect-preserving nearest-neighbor RGB24 downsampler (pure Python)."""
    if width <= max_width and height <= max_height:
        return (width, height, memoryview(rgb24)[: width * height * 3])

    scale = min(max_width / float(width), max_height / float(height))
    dst_w = max(1, min(max_width, int(round(width * scale))))
    dst_h = max(1, min(max_height, int(round(height * scale))))

    src = memoryview(rgb24)
    src_row_bytes = width * 3
    x_offsets = [((dx * width) // dst_w) * 3 for dx in range(dst_w)]
    out = bytearray(dst_w * dst_h * 3)
    dst_pos = 0
    for dy in range(dst_h):
        sy = (dy * height) // dst_h
        row_base = sy * src_row_bytes
        for x_off in x_offsets:
            p = row_base + x_off
            out[dst_pos] = src[p]
            out[dst_pos + 1] = src[p + 1]
            out[dst_pos + 2] = src[p + 2]
            dst_pos += 3
    return (dst_w, dst_h, bytes(out))


def encode_rgb24_to_bmp_bytes(
    width: int,
    height: int,
    rgb24: bytes | bytearray | memoryview,
    max_width: int = 1280,
    max_height: int = 720,
) -> tuple[bytes, int, int]:
    """Downsample (if needed) and encode row-major RGB24 pixels to 24-bit bottom-up BGR BMP.

    Returns `(bmp_bytes, encoded_width, encoded_height)` with `pixel_offset == 54`
    and 4-byte row padding matching `daehan-core::image_codec`. Zero disk writes.
    """
    w = int(width)
    h = int(height)
    mw = int(max_width)
    mh = int(max_height)
    if w <= 0 or h <= 0 or mw <= 0 or mh <= 0:
        raise ValueError(f"Invalid image or bound dimensions: {w}x{h} (max {mw}x{mh})")
    if w > BMP_MAX_DIM or h > BMP_MAX_DIM:
        raise ValueError(f"Input image dimensions {w}x{h} exceed {BMP_MAX_DIM}x{BMP_MAX_DIM}")
    expected_bytes = w * h * 3
    if len(rgb24) < expected_bytes:
        raise ValueError(f"RGB24 buffer too small: {len(rgb24)} < {expected_bytes}")

    dst_w, dst_h, sampled = _downsample_rgb24_nearest(w, h, rgb24, min(mw, BMP_MAX_DIM), min(mh, BMP_MAX_DIM))
    row_bytes = dst_w * 3
    stride = (row_bytes + 3) & ~3
    pad_len = stride - row_bytes
    pixel_bytes = stride * dst_h
    file_size = BMP_PIXEL_OFFSET + pixel_bytes

    bmp = bytearray(file_size)
    struct.pack_into("<2sIII", bmp, 0, b"BM", file_size, 0, BMP_PIXEL_OFFSET)
    struct.pack_into(
        "<IiiHHIIIIII",
        bmp,
        14,
        BMP_DIB_HEADER_SIZE,
        dst_w,
        dst_h,  # positive height = standard bottom-up DIB
        1,  # planes
        24,  # bits per pixel (BGR24)
        0,  # BI_RGB uncompressed
        pixel_bytes,
        2835,  # ~72 DPI X
        2835,  # ~72 DPI Y
        0,
        0,
    )

    src_mv = memoryview(sampled)
    dst_off = BMP_PIXEL_OFFSET
    for y in range(dst_h - 1, -1, -1):
        row = src_mv[y * row_bytes : (y + 1) * row_bytes]
        bmp[dst_off : dst_off + row_bytes : 3] = row[2::3]  # B
        bmp[dst_off + 1 : dst_off + row_bytes : 3] = row[1::3]  # G
        bmp[dst_off + 2 : dst_off + row_bytes : 3] = row[0::3]  # R
        dst_off += row_bytes + pad_len

    return (bytes(bmp), dst_w, dst_h)


def encode_rgb24_to_bmp_data_uri(
    width: int,
    height: int,
    rgb24: bytes,
    max_width: int = 1280,
    max_height: int = 720,
) -> str:
    """Encode RGB24 pixels into a zero-disk-write `data:image/bmp;base64,...` URI."""
    bmp_bytes, _w, _h = encode_rgb24_to_bmp_bytes(
        width,
        height,
        rgb24,
        max_width=max_width,
        max_height=max_height,
    )
    return "data:image/bmp;base64," + base64.b64encode(bmp_bytes).decode("ascii")


def has_sensitive_screen_element(elements: list[ElementRef]) -> bool:
    """Return True if any harvested UI element represents a password, PIN, or secret field."""
    for elem in elements:
        if elem.is_password:
            return True
        combined = f"{elem.role} {elem.label}".lower()
        if any(tok in combined for tok in _SENSITIVE_SUBSTRINGS):
            return True
        if _SENSITIVE_WORD_RE.search(combined):
            return True
    return False


def _raw_frame_to_rgb24(
    pixel_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    channels: int,
    *,
    is_bgrx: bool,
) -> bytes:
    """Convert 3- or 4-channel captured pixel buffer to packed row-major RGB24."""
    px_count = width * height
    mv = memoryview(pixel_bytes)
    if channels == 3:
        if not is_bgrx:
            return bytes(mv[: px_count * 3])
        out = bytearray(px_count * 3)
        raw3 = mv[: px_count * 3]
        out[0::3] = raw3[2::3]
        out[1::3] = raw3[1::3]
        out[2::3] = raw3[0::3]
        return bytes(out)
    if channels == 4:
        out = bytearray(px_count * 3)
        raw4 = mv[: px_count * 4]
        if is_bgrx:
            out[0::3] = raw4[2::4]  # R
            out[1::3] = raw4[1::4]  # G
            out[2::3] = raw4[0::4]  # B
        else:
            out[0::3] = raw4[0::4]  # R
            out[1::3] = raw4[1::4]  # G
            out[2::3] = raw4[2::4]  # B
        return bytes(out)
    raise ValueError(f"Unsupported pixel channel count: {channels}")


def _publish_sensory_ring(
    sensory_dir: Path,
    bmp_bytes: bytes,
    width: int,
    height: int,
) -> bool:
    """Atomically publish BMP screen payload into a configured tmpfs sensory ring directory."""
    try:
        if not (sensory_dir.is_dir() and os.access(sensory_dir, os.W_OK)):
            return False
        crc = zlib.crc32(bmp_bytes) & 0xFFFFFFFF
        header = struct.pack("<8sIIII", SENSORY_RING_MAGIC, width, height, len(bmp_bytes), crc)
        tmp_path = sensory_dir / f".screen.ring.{os.getpid()}"
        dst_path = sensory_dir / "screen.ring"
        with open(tmp_path, "wb") as fh:
            fh.write(header)
            fh.write(bmp_bytes)
        os.replace(tmp_path, dst_path)
        return True
    except OSError:
        return False


def prepare_vlm_screen_attachment(
    monitors: list[MonitorRect],
    elements: list[ElementRef],
    *,
    enabled: bool,
    sim: bool = False,
    detector: FrameChangeDetector | None = None,
    sensory_dir: Path | None = None,
    max_width: int = 1280,
    max_height: int = 720,
    capture_fn: Callable[[], tuple[bytes, int, int, int] | None] | None = None,
) -> tuple[str | None, int | None, str]:
    """Fail-closed screen attachment gate for `PlanRequest.screen_image` (`27L ViT`).

    Returns `(attachment_uri_or_none, primary_monitor_index_or_none, status_tag)`:
    - `"disabled"` when visual grounding is turned off.
    - `"suppressed_sensitive"` when any password/PIN/secret element is present (0 pixels captured).
    - `"headless"` when no active monitors exist.
    - `"capture_unavailable"` if X11 root capture fails.
    - `"unchanged_static_frame"` when perceptual dHash reports an unchanged screen.
    - `"sensory://screen"` when published to a configured writable `sensory_dir` ring.
    - `"attached_bmp_data_uri"` with zero-disk-write `data:image/bmp;base64,...` payload.
    """
    if not enabled:
        return (None, None, "disabled")
    if has_sensitive_screen_element(elements):
        return (None, None, "suppressed_sensitive")
    if is_headless_monitors(monitors):
        return (None, None, "headless")

    captured = capture_fn() if capture_fn is not None else capture_x11_root_frame(sim=sim)
    if captured is None:
        return (None, None, "capture_unavailable")
    raw_pixels, width, height, channels = captured

    if detector is not None and not detector.has_changed(raw_pixels, width, height, channels):
        return (None, None, "unchanged_static_frame")

    rgb24 = _raw_frame_to_rgb24(raw_pixels, width, height, channels, is_bgrx=(not sim))
    primary_idx = next((idx for idx, m in enumerate(monitors) if m.is_primary), 0)

    if sensory_dir is not None:
        bmp_bytes, enc_w, enc_h = encode_rgb24_to_bmp_bytes(
            width,
            height,
            rgb24,
            max_width=max_width,
            max_height=max_height,
        )
        if _publish_sensory_ring(sensory_dir, bmp_bytes, enc_w, enc_h):
            return ("sensory://screen", primary_idx, "sensory://screen")
        data_uri = "data:image/bmp;base64," + base64.b64encode(bmp_bytes).decode("ascii")
        return (data_uri, primary_idx, "attached_bmp_data_uri")

    data_uri = encode_rgb24_to_bmp_data_uri(
        width,
        height,
        rgb24,
        max_width=max_width,
        max_height=max_height,
    )
    return (data_uri, primary_idx, "attached_bmp_data_uri")
