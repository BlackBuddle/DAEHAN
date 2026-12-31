# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""L4-Adapter: Pure-Python v3.7 multimodal VLM screen capture, 24-bit BMP codec,
bit-exact `DHSENS02` (`sensory_multi.ring` slot `screen`) RGB24 publisher with
password-ROI `0x00` blackout, and fail-closed password-screen suppression.
"""
from __future__ import annotations

import base64
import logging
import math
import os
from pathlib import Path
import re
import struct
from typing import Callable

from .eye import FrameChangeDetector, capture_x11_root_frame
from .frame_diff import rgb24_to_luma_160x90, screen_luma_hash_hex
from .models import ElementRef, MonitorRect, SENSORY_SLOT_SCREEN, is_headless_monitors
from .sensory_ring_writer import (
    MultiSlotSensoryRingWriter,
    SENSORY_MULTI_RING_FILENAME,
    blackout_rgb24_rects,
)

BMP_PIXEL_OFFSET: int = 54
BMP_DIB_HEADER_SIZE: int = 40
BMP_MAX_DIM: int = 4096

_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
    "password", "passcode", "passphrase", "secret", "비밀번호", "암호", "보안코드",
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
        row_base = ((dy * height) // dst_h) * src_row_bytes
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
    """Downsample and encode row-major RGB24 pixels to 24-bit bottom-up BGR BMP (zero disk writes)."""
    w, h, mw, mh = int(width), int(height), int(max_width), int(max_height)
    if w <= 0 or h <= 0 or mw <= 0 or mh <= 0:
        raise ValueError(f"Invalid image or bound dimensions: {w}x{h} (max {mw}x{mh})")
    if w > BMP_MAX_DIM or h > BMP_MAX_DIM:
        raise ValueError(f"Input image dimensions {w}x{h} exceed {BMP_MAX_DIM}x{BMP_MAX_DIM}")
    if len(rgb24) < w * h * 3:
        raise ValueError(f"RGB24 buffer too small: {len(rgb24)} < {w * h * 3}")
    dst_w, dst_h, sampled = _downsample_rgb24_nearest(w, h, rgb24, min(mw, BMP_MAX_DIM), min(mh, BMP_MAX_DIM))
    row_bytes = dst_w * 3
    stride = (row_bytes + 3) & ~3
    pad_len = stride - row_bytes
    pixel_bytes = stride * dst_h
    file_size = BMP_PIXEL_OFFSET + pixel_bytes

    bmp = bytearray(file_size)
    struct.pack_into("<2sIII", bmp, 0, b"BM", file_size, 0, BMP_PIXEL_OFFSET)
    struct.pack_into("<IiiHHIIIIII", bmp, 14, BMP_DIB_HEADER_SIZE, dst_w, dst_h, 1, 24, 0, pixel_bytes, 2835, 2835, 0, 0)
    src_mv = memoryview(sampled)
    dst_off = BMP_PIXEL_OFFSET
    for y in range(dst_h - 1, -1, -1):
        row = src_mv[y * row_bytes : (y + 1) * row_bytes]
        bmp[dst_off : dst_off + row_bytes : 3] = row[2::3]
        bmp[dst_off + 1 : dst_off + row_bytes : 3] = row[1::3]
        bmp[dst_off + 2 : dst_off + row_bytes : 3] = row[0::3]
        dst_off += row_bytes + pad_len
    return (bytes(bmp), dst_w, dst_h)


def encode_rgb24_to_bmp_data_uri(
    width: int, height: int, rgb24: bytes, max_width: int = 1280, max_height: int = 720
) -> str:
    """Encode RGB24 pixels into a zero-disk-write `data:image/bmp;base64,...` URI."""
    bmp_bytes, _w, _h = encode_rgb24_to_bmp_bytes(width, height, rgb24, max_width=max_width, max_height=max_height)
    return "data:image/bmp;base64," + base64.b64encode(bmp_bytes).decode("ascii")


def sensitive_element_rects(elements: list[ElementRef]) -> list[tuple[int, int, int, int]]:
    """Return bounding rects of all password/PIN/secret elements for ROI blackout."""
    rects: list[tuple[int, int, int, int]] = []
    for elem in elements:
        combined = f"{elem.role} {elem.label}".lower()
        if elem.is_password or any(tok in combined for tok in _SENSITIVE_SUBSTRINGS) or _SENSITIVE_WORD_RE.search(combined):
            rects.append(elem.bounds)
    return rects


def has_sensitive_screen_element(elements: list[ElementRef]) -> bool:
    """Return True if any harvested UI element represents a password, PIN, or secret field."""
    return bool(sensitive_element_rects(elements))


def _raw_frame_to_rgb24(
    pixel_bytes: bytes | bytearray | memoryview, width: int, height: int, channels: int, *, is_bgrx: bool
) -> bytes:
    """Convert 3- or 4-channel captured pixel buffer to packed row-major RGB24."""
    px_count = width * height
    mv = memoryview(pixel_bytes)
    if channels == 3:
        if not is_bgrx:
            return bytes(mv[: px_count * 3])
        out = bytearray(px_count * 3)
        raw3 = mv[: px_count * 3]
        out[0::3], out[1::3], out[2::3] = raw3[2::3], raw3[1::3], raw3[0::3]
        return bytes(out)
    if channels == 4:
        out = bytearray(px_count * 3)
        raw4 = mv[: px_count * 4]
        if is_bgrx:
            out[0::3], out[1::3], out[2::3] = raw4[2::4], raw4[1::4], raw4[0::4]
        else:
            out[0::3], out[1::3], out[2::3] = raw4[0::4], raw4[1::4], raw4[2::4]
        return bytes(out)
    raise ValueError(f"Unsupported pixel channel count: {channels}")


def _crop_rgb24_to_monitor(
    rgb24: bytes, width: int, height: int, mon: MonitorRect
) -> tuple[bytes, int, int, int, int]:
    """Crop multi-monitor root buffer to `mon` when `mon` fits inside root bounds.
    Returns `(cropped_rgb24, out_w, out_h, origin_x, origin_y)`.
    """
    if (
        mon.width > 0
        and mon.height > 0
        and mon.x >= 0
        and mon.y >= 0
        and (mon.width < width or mon.height < height)
        and mon.x + mon.width <= width
        and mon.y + mon.height <= height
    ):
        row_stride = width * 3
        crop_stride = mon.width * 3
        out = bytearray(mon.height * crop_stride)
        for dy in range(mon.height):
            src_off = (mon.y + dy) * row_stride + mon.x * 3
            dst_off = dy * crop_stride
            out[dst_off : dst_off + crop_stride] = rgb24[src_off : src_off + crop_stride]
        return (bytes(out), mon.width, mon.height, mon.x, mon.y)
    return (rgb24, width, height, 0, 0)


def publish_rgb24_to_dhsens02(
    sensory_dir: Path,
    rgb24: bytes,
    width: int,
    height: int,
    *,
    password_rects: list[tuple[int, int, int, int]] | None = None,
    origin_x: int = 0,
    origin_y: int = 0,
    max_width: int = 1280,
    max_height: int = 720,
) -> tuple[bool, int, int]:
    """Publish raw RGB24 (with +8px password ROI 0x00 blackout) into `DHSENS02` `sensory_multi.ring`."""
    try:
        if not (sensory_dir.is_dir() and os.access(sensory_dir, os.W_OK)):
            return (False, 0, 0)
        ring_path = sensory_dir / SENSORY_MULTI_RING_FILENAME
        init_cap = max(max_width * max_height * 3, 64)
        with MultiSlotSensoryRingWriter(ring_path, max_frame_bytes=init_cap) as writer:
            slot_cap = writer.slot_payload_capacity
            eff_max_w = max_width
            eff_max_h = max_height
            if eff_max_w * eff_max_h * 3 > slot_cap:
                scale = math.sqrt(slot_cap / float(3 * eff_max_w * eff_max_h))
                eff_max_w = max(1, int(math.floor(eff_max_w * scale)))
                eff_max_h = max(1, int(math.floor(eff_max_h * scale)))
                while eff_max_w * eff_max_h * 3 > slot_cap and eff_max_h > 1:
                    eff_max_h -= 1
            dst_w, dst_h, sampled = _downsample_rgb24_nearest(width, height, rgb24, eff_max_w, eff_max_h)
            sx = dst_w / float(max(1, width))
            sy = dst_h / float(max(1, height))
            clean_rgb = blackout_rgb24_rects(
                sampled, dst_w, dst_h, password_rects or [],
                margin_px=8, scale_x=sx, scale_y=sy, origin_x=origin_x, origin_y=origin_y,
            )
            writer.publish_rgb24(dst_w, dst_h, clean_rgb, slot_name=SENSORY_SLOT_SCREEN)
        return (True, dst_w, dst_h)
    except Exception as exc:
        logging.getLogger(__name__).debug("DHSENS02 publish failed: %s", exc)
        return (False, 0, 0)


def capture_screen_luma_160x90(
    *,
    sim: bool = False,
    capture_fn: Callable[[], tuple[bytes, int, int, int] | None] | None = None,
) -> tuple[list[int], str] | None:
    """Capture current frame and return `(luma_160x90, fnv1a_hash_hex)` for diff_gray/roi_diff."""
    captured = capture_fn() if capture_fn is not None else capture_x11_root_frame(sim=sim)
    if captured is None:
        return None
    raw_pixels, width, height, channels = captured
    rgb24 = _raw_frame_to_rgb24(raw_pixels, width, height, channels, is_bgrx=(not sim))
    luma = rgb24_to_luma_160x90(rgb24, width, height)
    return (luma, screen_luma_hash_hex(luma))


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
    allow_blackout_instead_of_suppress: bool = False,
    target_monitor_idx: int | None = None,
    preserve_static_uri: bool = False,
) -> tuple[str | None, int | None, str]:
    """Fail-closed screen attachment gate for `PlanRequest.screen_image` (`27L ViT`)."""
    if not enabled:
        return (None, None, "disabled")
    pw_rects = sensitive_element_rects(elements)
    if pw_rects and not allow_blackout_instead_of_suppress:
        return (None, None, "suppressed_sensitive")
    if is_headless_monitors(monitors):
        return (None, None, "headless")

    captured = capture_fn() if capture_fn is not None else capture_x11_root_frame(sim=sim)
    if captured is None:
        return (None, None, "capture_unavailable")
    raw_pixels, width, height, channels = captured

    target_idx = (
        target_monitor_idx
        if (target_monitor_idx is not None and 0 <= target_monitor_idx < len(monitors))
        else next((idx for idx, m in enumerate(monitors) if m.is_primary), 0)
    )

    if detector is not None and not detector.has_changed(raw_pixels, width, height, channels):
        cached_uri = getattr(detector, "last_vlm_uri", None)
        if (sensory_dir is not None or preserve_static_uri) and cached_uri:
            same_mon = getattr(detector, "last_vlm_monitor_idx", None) == target_idx
            same_pw = getattr(detector, "last_pw_rects", None) == pw_rects
            ring_ok = (cached_uri != "sensory://screen") or (
                sensory_dir is not None and (sensory_dir / SENSORY_MULTI_RING_FILENAME).is_file()
            )
            if same_mon and same_pw and ring_ok:
                status = "sensory://screen_cached" if cached_uri == "sensory://screen" else "attached_bmp_cached"
                return (cached_uri, target_idx, status)
        else:
            return (None, None, "unchanged_static_frame")

    mon = monitors[target_idx]
    rgb24 = _raw_frame_to_rgb24(raw_pixels, width, height, channels, is_bgrx=(not sim))
    rgb24, width, height, ox, oy = _crop_rgb24_to_monitor(rgb24, width, height, mon)
    if pw_rects:
        rgb24 = blackout_rgb24_rects(rgb24, width, height, pw_rects, margin_px=8, origin_x=ox, origin_y=oy)

    if sensory_dir is not None:
        ok, _ew, _eh = publish_rgb24_to_dhsens02(
            sensory_dir, rgb24, width, height, password_rects=pw_rects,
            origin_x=ox, origin_y=oy, max_width=max_width, max_height=max_height,
        )
        if ok:
            if detector is not None:
                detector.last_vlm_uri = "sensory://screen"
                detector.last_vlm_monitor_idx = target_idx
                detector.last_pw_rects = list(pw_rects)
            return ("sensory://screen", target_idx, "sensory://screen")

    data_uri = encode_rgb24_to_bmp_data_uri(width, height, rgb24, max_width=max_width, max_height=max_height)
    if detector is not None:
        detector.last_vlm_uri = data_uri
        detector.last_vlm_monitor_idx = target_idx
        detector.last_pw_rects = list(pw_rects)
    return (data_uri, target_idx, "attached_bmp_data_uri")
