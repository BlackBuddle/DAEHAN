#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Deterministic packaging pipeline for 40 Nano Banana 3D Obsidian & Celadon Najeon RGBA PNG icons.

Reads the 5 master concept sheets in branding/concepts/najeon_icons_sheet_{1..5}.jpg,
segments each cell via border-seeded exterior flood-fill (keeping dark obsidian glass
interiors 100% solid), applies 1.2 px anti-aliased alpha feathering, dark-fringe color
decontamination, and vectorized HSV purple-band clamping, then exports premultiplied-alpha
Lanczos RGBA PNGs at 256x256, 128x128, 64x64, and 48x48 plus an alpha-QA contact sheet.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent
CONCEPTS_DIR = REPO_ROOT / "branding" / "concepts"
ICON_ROOT = REPO_ROOT / "theme" / "icons" / "Daehan-Najeon"
SOLACE_PNG_DST = REPO_ROOT / "desktop" / "assets" / "daehan-solace.png"
CONTACT_SHEET_DST = REPO_ROOT / ".tmp" / "najeon_png_contact_sheet.png"

SIZES: tuple[int, ...] = (256, 128, 64, 48)
FRAMELESS_APPS = {"daehan-solace"}
MULTI_PART_ICONS = {"dialog-information", "dialog-warning", "user-desktop"}

SHEET_SPECS: list[tuple[str, int, list[tuple[str, str]]]] = [
    (
        "najeon_icons_sheet_1.jpg",
        3,
        [
            ("places", "folder"),
            ("places", "folder-documents"),
            ("places", "folder-download"),
            ("places", "folder-pictures"),
            ("places", "user-home"),
            ("places", "user-desktop"),
            ("places", "user-trash"),
            ("places", "user-trash-full"),
            ("apps", "daehan-solace"),
        ],
    ),
    (
        "najeon_icons_sheet_2.jpg",
        3,
        [
            ("apps", "org.gnome.Nautilus"),
            ("apps", "google-chrome"),
            ("apps", "firefox"),
            ("apps", "org.gnome.Terminal"),
            ("apps", "code"),
            ("apps", "org.gnome.Settings"),
            ("apps", "view-app-grid"),
            ("apps", "stm32cubeide"),
            ("apps", "stm32cubemx"),
        ],
    ),
    (
        "najeon_icons_sheet_3.jpg",
        3,
        [
            ("apps", "org.gnome.SystemMonitor"),
            ("apps", "org.gnome.Calculator"),
            ("apps", "org.gnome.TextEditor"),
            ("apps", "org.gnome.Calendar"),
            ("apps", "snap-store"),
            ("apps", "org.gnome.DiskUtility"),
            ("apps", "org.gnome.FileRoller"),
            ("apps", "org.gnome.Logs"),
            ("apps", "org.gnome.tweaks"),
        ],
    ),
    (
        "najeon_icons_sheet_4.jpg",
        3,
        [
            ("apps", "org.gnome.Loupe"),
            ("apps", "org.gnome.Snapshot"),
            ("apps", "org.gnome.Totem"),
            ("apps", "org.gnome.Rhythmbox3"),
            ("apps", "libreoffice-writer"),
            ("apps", "org.gnome.Evolution"),
            ("apps", "remmina"),
            ("apps", "yelp"),
            ("apps", "daehan-brainos"),
        ],
    ),
    (
        "najeon_icons_sheet_5.jpg",
        2,
        [
            ("status", "dialog-information"),
            ("status", "dialog-warning"),
            ("status", "dialog-error"),
            ("status", "security-high"),
        ],
    ),
]


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C1-continuous Hermite interpolation between edge0 and edge1."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rgb_to_hsv_vec(arr01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..1] -> HSV (H in [0..360), S, V in [0..1])."""
    r, g, b = arr01[..., 0], arr01[..., 1], arr01[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    h = np.zeros_like(mx)
    nz = df > 1e-6
    mr = nz & (mx == r)
    mg = nz & (mx == g) & (~mr)
    mb = nz & (mx == b) & (~mr) & (~mg)
    h[mr] = (60.0 * ((g[mr] - b[mr]) / df[mr]) + 360.0) % 360.0
    h[mg] = (60.0 * ((b[mg] - r[mg]) / df[mg]) + 120.0) % 360.0
    h[mb] = (60.0 * ((r[mb] - g[mb]) / df[mb]) + 240.0) % 360.0
    s = np.where(mx > 1e-6, df / np.maximum(mx, 1e-6), 0.0)
    return h, s, mx


def _hsv_to_rgb_vec(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized HSV (H in [0..360), S, V in [0..1]) -> RGB [0..1]."""
    c = v * s
    hp = (h % 360.0) / 60.0
    x = c * (1.0 - np.abs((hp % 2.0) - 1.0))
    m = v - c
    ro = np.zeros_like(v)
    go = np.zeros_like(v)
    bo = np.zeros_like(v)
    k = np.floor(hp).astype(np.int32) % 6
    sectors = [
        (c, x, 0.0),
        (x, c, 0.0),
        (0.0, c, x),
        (0.0, x, c),
        (x, 0.0, c),
        (c, 0.0, x),
    ]
    for idx, (rv, gv, bv) in enumerate(sectors):
        sel = k == idx
        ro[sel] = rv[sel] if isinstance(rv, np.ndarray) else rv
        go[sel] = gv[sel] if isinstance(gv, np.ndarray) else gv
        bo[sel] = bv[sel] if isinstance(bv, np.ndarray) else bv
    return np.stack([ro + m, go + m, bo + m], axis=-1)


def clamp_purple_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized HSV purple/magenta clamp (260..340 deg -> celadon/pearl 182 deg).

    Guarantees zero banned purple/magenta pixels (HSV 265..335 deg, S>=0.25, V>=0.20)
    while keeping obsidian glass, crimson Taegeuk, and celadon mother-of-pearl intact.
    """
    arr01 = np.clip(rgb / 255.0, 0.0, 1.0)
    h, s, _v = _rgb_to_hsv_vec(arr01)
    in_h = smoothstep(245.0, 260.0, h) * (1.0 - smoothstep(340.0, 355.0, h))
    in_s = smoothstep(0.10, 0.20, s)
    w = (in_h * in_s)[..., None]
    if np.any(w > 1e-4):
        lum = 0.2126 * arr01[..., 0] + 0.7152 * arr01[..., 1] + 0.0722 * arr01[..., 2]
        target_v = np.clip(lum * 1.02, 0.0, 1.0)
        target_s = np.minimum(s * 0.20, 0.08)
        target01 = _hsv_to_rgb_vec(np.full_like(h, 182.0), target_s, target_v)
        arr01 = arr01 * (1.0 - w) + target01 * w
    # Hard safety pass for any residual boundary rounding inside 262..338 deg
    h2, s2, v2 = _rgb_to_hsv_vec(arr01)
    hard = (h2 >= 262.0) & (h2 <= 338.0) & (s2 >= 0.22) & (v2 >= 0.16)
    if np.any(hard):
        lum2 = 0.2126 * arr01[..., 0] + 0.7152 * arr01[..., 1] + 0.0722 * arr01[..., 2]
        repl = _hsv_to_rgb_vec(
            np.full_like(h2, 182.0),
            np.minimum(s2 * 0.15, 0.07),
            np.clip(lum2 * 1.02, 0.0, 1.0),
        )
        arr01[hard] = repl[hard]
    return np.clip(arr01 * 255.0, 0.0, 255.0)


def count_banned_purple_pixels(img: Image.Image) -> int:
    """Count visible pixels in HSV 265..335 deg (S >= 0.25, V >= 0.20)."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
    h, s, v = _rgb_to_hsv_vec(rgba[..., :3] / 255.0)
    alpha = rgba[..., 3] / 255.0
    bad = (alpha >= 0.05) & (h >= 265.0) & (h <= 335.0) & (s >= 0.25) & (v >= 0.20)
    return int(bad.sum())


def _measure_border_bg(rgb: np.ndarray, margin: int = 6) -> np.ndarray:
    """Measure per-cell actual dark border background RGB via robust median."""
    border_pixels = np.concatenate(
        [
            rgb[:margin, :, :].reshape(-1, 3),
            rgb[-margin:, :, :].reshape(-1, 3),
            rgb[:, :margin, :].reshape(-1, 3),
            rgb[:, -margin:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(border_pixels, axis=0).astype(np.float32)


def _segment_cell_foreground(rgb: np.ndarray, icon_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Border-seeded exterior flood-fill keeping dark obsidian interiors 100% solid."""
    h, w, _ = rgb.shape
    bg_rgb = _measure_border_bg(rgb, margin=6)

    # Color distance from measured cell border background + RGB gradient magnitude
    diff = rgb - bg_rgb[None, None, :]
    color_dist = np.linalg.norm(diff, axis=-1)

    gx = ndimage.sobel(rgb, axis=1) / 8.0
    gy = ndimage.sobel(rgb, axis=0) / 8.0
    grad = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))

    # Measure border noise floor to keep threshold adaptive yet tight
    border_dist = np.concatenate(
        [color_dist[:6, :].ravel(), color_dist[-6:, :].ravel(), color_dist[:, :6].ravel(), color_dist[:, -6:].ravel()]
    )
    dist_thresh = max(11.5, float(np.percentile(border_dist, 99.0)) + 5.5)
    grad_thresh = 10.5

    bg_cand = (color_dist < dist_thresh) & (grad < grad_thresh)
    # Guarantee 1px outer frame pixels close to backdrop are valid seeds
    outer = np.zeros((h, w), dtype=bool)
    outer[0, :] = outer[-1, :] = outer[:, 0] = outer[:, -1] = True
    bg_cand |= outer & (color_dist < dist_thresh * 1.4)

    # 4-connected exterior flood-fill strictly from outer cell borders
    labels, _ = ndimage.label(bg_cand)
    border_labels = np.unique(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )
    border_labels = border_labels[border_labels > 0]
    exterior_bg = np.isin(labels, border_labels)

    raw_fg = ~exterior_bg
    # Keep solid interior connected components
    comp_labels, num_comp = ndimage.label(raw_fg, structure=np.ones((3, 3), dtype=np.int32))
    if num_comp == 0:
        raise RuntimeError(f"Segmentation produced empty foreground for {icon_name}")

    areas = ndimage.sum(raw_fg, comp_labels, index=np.arange(1, num_comp + 1))
    max_area = float(np.max(areas))
    largest_id = int(np.argmax(areas)) + 1

    keep = comp_labels == largest_id
    if icon_name in MULTI_PART_ICONS:
        # Preserve detached central parts (e.g. stand, glow dots) >= 1% of largest component
        pad_y, pad_x = max(4, int(h * 0.04)), max(4, int(w * 0.04))
        for cid in range(1, num_comp + 1):
            if cid == largest_id or areas[cid - 1] < 0.01 * max_area:
                continue
            ys, xs = np.nonzero(comp_labels == cid)
            if ys.min() >= pad_y and ys.max() < h - pad_y and xs.min() >= pad_x and xs.max() < w - pad_x:
                keep |= comp_labels == cid

    # Fill any internal holes so dark obsidian interiors remain strictly alpha == 255
    keep = ndimage.binary_fill_holes(keep)
    # Remove 1px jagged exterior fuzz while preserving clean silhouette
    keep = ndimage.binary_opening(keep, structure=np.ones((3, 3), dtype=bool))
    keep = ndimage.binary_fill_holes(keep)

    # Smooth 1.2 px anti-aliased alpha edge feathering via Gaussian blur + smooth ramp
    mask_u8 = (keep.astype(np.uint8) * 255)
    feathered = Image.fromarray(mask_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=1.2))
    alpha = np.asarray(feathered, dtype=np.float32) / 255.0
    # Tighten outer halo slightly while keeping core 100% solid opaque
    alpha = np.where(keep & (alpha > 0.72), 1.0, alpha)
    alpha = np.clip((alpha - 0.08) / 0.84, 0.0, 1.0)
    alpha = np.where(alpha < 0.015, 0.0, alpha)
    return alpha, bg_rgb


def _decontaminate_fringe(rgb: np.ndarray, alpha: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """Remove dark background color spill at semi-transparent anti-aliased edge pixels."""
    out = rgb.copy()
    solid = alpha >= 0.96
    edge = (alpha > 0.0) & (~solid)
    if not np.any(solid) or not np.any(edge):
        return out

    # Nearest opaque interior pixel RGB prevents black haloing at soft outer edges
    _, (idx_y, idx_x) = ndimage.distance_transform_edt(~solid, return_indices=True)
    nearest_fg = rgb[idx_y, idx_x]

    # Blend unmixed foreground color (for high alpha) with nearest solid interior (for low alpha)
    a3 = alpha[..., None]
    unmixed = np.clip((rgb - (1.0 - a3) * bg_rgb[None, None, :]) / np.maximum(a3, 0.25), 0.0, 255.0)
    mix_w = smoothstep(0.25, 0.85, alpha)[..., None]
    clean_edge = nearest_fg * (1.0 - mix_w) + unmixed * mix_w

    out[edge] = clean_edge[edge]
    out[alpha == 0.0] = nearest_fg[alpha == 0.0]
    return np.clip(out, 0.0, 255.0)


def _resize_rgba_premul(rgba: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize float32 RGBA (RGB in [0..255], A in [0..1]) in premultiplied Lanczos space."""
    alpha = np.clip(rgba[..., 3:4], 0.0, 1.0)
    premul_rgb = np.clip(rgba[..., :3] * alpha, 0.0, 255.0)

    rgb_img = Image.fromarray(np.rint(premul_rgb).astype(np.uint8), mode="RGB").resize(
        size, Image.Resampling.LANCZOS
    )
    a_img = Image.fromarray(np.rint(alpha[..., 0] * 255.0).astype(np.uint8), mode="L").resize(
        size, Image.Resampling.LANCZOS
    )

    r_rgb = np.asarray(rgb_img, dtype=np.float32)
    r_a = np.asarray(a_img, dtype=np.float32)[..., None] / 255.0
    unpremul = np.where(r_a > 1e-3, r_rgb / np.maximum(r_a, 1e-3), 0.0)
    unpremul = clamp_purple_hsv(np.clip(unpremul, 0.0, 255.0))
    return np.concatenate([unpremul, r_a], axis=-1)


def _compose_centered_icon(
    rgba_crop: np.ndarray, canvas_size: int, fill_ratio: float
) -> Image.Image:
    """Scale tight-cropped RGBA icon cleanly onto a centered square canvas."""
    ch, cw, _ = rgba_crop.shape
    max_dim = max(ch, cw)
    target_max = max(1, int(round(canvas_size * fill_ratio)))
    scale = target_max / float(max_dim)
    new_w = max(1, min(canvas_size - 2, int(round(cw * scale))))
    new_h = max(1, min(canvas_size - 2, int(round(ch * scale))))

    scaled = _resize_rgba_premul(rgba_crop, (new_w, new_h))

    canvas = np.zeros((canvas_size, canvas_size, 4), dtype=np.float32)
    off_x = (canvas_size - new_w) // 2
    off_y = (canvas_size - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = scaled

    # Enforce strict alpha == 0 on all 4 outer corners
    for cy, cx in ((0, 0), (0, canvas_size - 1), (canvas_size - 1, 0), (canvas_size - 1, canvas_size - 1)):
        canvas[cy, cx, 3] = 0.0

    # Zero RGB where fully transparent for cleaner PNG compression & zero fringe
    rgb_u8 = np.rint(clamp_purple_hsv(canvas[..., :3])).astype(np.uint8)
    a_u8 = np.rint(np.clip(canvas[..., 3], 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb_u8[a_u8 == 0] = 0
    out_rgba = np.concatenate([rgb_u8, a_u8[..., None]], axis=-1)
    return Image.fromarray(out_rgba, mode="RGBA")


def _build_contact_sheet(icons: Sequence[tuple[str, str, Image.Image]], dst: Path) -> None:
    """Render 40 256x256 icons on a dark slate checkerboard (#1A212B/#222B36) for alpha QA."""
    cols = 8
    rows = (len(icons) + cols - 1) // cols
    cell_w, cell_h = 280, 308
    pad = 16
    sheet_w = cols * cell_w + pad * 2
    sheet_h = rows * cell_h + pad * 2

    # Checkerboard ground (#1A212B / #222B36, 16px tiles)
    yy, xx = np.mgrid[0:sheet_h, 0:sheet_w]
    checker = ((yy // 16) + (xx // 16)) % 2
    bg = np.empty((sheet_h, sheet_w, 3), dtype=np.uint8)
    bg[checker == 0] = (0x1A, 0x21, 0x2B)
    bg[checker == 1] = (0x22, 0x2B, 0x36)
    sheet = Image.fromarray(bg, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(sheet)

    for idx, (cat, name, img256) in enumerate(icons):
        r, c = divmod(idx, cols)
        x0 = pad + c * cell_w
        y0 = pad + r * cell_h
        # Subtle cell frame
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 5, y0 + cell_h - 5], outline=(0x32, 0x42, 0x52, 255))
        sheet.alpha_composite(img256, dest=(x0 + (cell_w - 256) // 2, y0 + 10))
        label = f"{cat}/{name}"
        if len(label) > 30:
            label = label[:29] + "…"
        draw.text((x0 + 12, y0 + 276), label, fill=(0xE6, 0xF2, 0xEE, 255))

    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(dst, format="PNG", compress_level=6)


def process_all_sheets() -> int:
    """Extract, clean, resize, verify, and save all 40 icons across 4 resolutions."""
    for sz in SIZES:
        for cat in ("apps", "places", "status"):
            (ICON_ROOT / f"{sz}x{sz}" / cat).mkdir(parents=True, exist_ok=True)

    qa_icons: list[tuple[str, str, Image.Image]] = []
    total_written = 0

    for filename, grid, mapping in SHEET_SPECS:
        sheet_path = CONCEPTS_DIR / filename
        if not sheet_path.is_file():
            raise FileNotFoundError(f"Missing master icon sheet: {sheet_path}")

        with Image.open(sheet_path) as im:
            sheet_rgb = np.asarray(im.convert("RGB"), dtype=np.float32)

        sh, sw, _ = sheet_rgb.shape
        expected_cells = grid * grid
        if len(mapping) != expected_cells:
            raise ValueError(f"{filename}: expected {expected_cells} icons, got {len(mapping)}")

        for idx, (cat, name) in enumerate(mapping):
            row, col = divmod(idx, grid)
            y0 = int(round(row * sh / grid))
            y1 = int(round((row + 1) * sh / grid))
            x0 = int(round(col * sw / grid))
            x1 = int(round((col + 1) * sw / grid))
            cell_rgb = sheet_rgb[y0:y1, x0:x1, :]

            alpha, bg_rgb = _segment_cell_foreground(cell_rgb, name)
            clean_rgb = _decontaminate_fringe(cell_rgb, alpha, bg_rgb)
            clean_rgb = clamp_purple_hsv(clean_rgb)

            # Tight-crop alpha bounding box
            ys, xs = np.nonzero(alpha > 0.02)
            if ys.size == 0 or xs.size == 0:
                raise RuntimeError(f"Empty alpha bounding box for {cat}/{name}")
            crop_rgba = np.concatenate(
                [
                    clean_rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1],
                    alpha[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1, None],
                ],
                axis=-1,
            )

            is_squircle_app = (cat == "apps") and (name not in FRAMELESS_APPS)
            fill_ratio = 0.88 if is_squircle_app else 0.86

            img_256: Image.Image | None = None
            for sz in SIZES:
                out_img = _compose_centered_icon(crop_rgba, sz, fill_ratio)
                # Strict inline invariant verification
                arr_a = np.asarray(out_img)[..., 3]
                corners = (int(arr_a[0, 0]), int(arr_a[0, -1]), int(arr_a[-1, 0]), int(arr_a[-1, -1]))
                if any(c != 0 for c in corners):
                    raise AssertionError(f"{sz}x{sz}/{cat}/{name}: non-zero corners {corners}")
                purp = count_banned_purple_pixels(out_img)
                if purp != 0:
                    raise AssertionError(f"{sz}x{sz}/{cat}/{name}: {purp} banned purple pixels remain")

                dst = ICON_ROOT / f"{sz}x{sz}" / cat / f"{name}.png"
                out_img.save(dst, format="PNG", compress_level=9)
                total_written += 1
                if sz == 256:
                    img_256 = out_img

            assert img_256 is not None
            qa_icons.append((cat, name, img_256))
            print(
                f"[OK] {cat:6s}/{name:24s} | crop={crop_rgba.shape[1]:3d}x{crop_rgba.shape[0]:3d} "
                f"| fill={int(fill_ratio * 100)}% | bg={tuple(int(round(v)) for v in bg_rgb)}"
            )

    solace_src = ICON_ROOT / "256x256" / "apps" / "daehan-solace.png"
    SOLACE_PNG_DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(solace_src, SOLACE_PNG_DST)
    print(f"[OK] Copied identical 256x256 RGBA PNG -> {SOLACE_PNG_DST.relative_to(REPO_ROOT)}")

    _build_contact_sheet(qa_icons, CONTACT_SHEET_DST)
    print(f"[OK] Wrote 40-icon alpha-QA contact sheet -> {CONTACT_SHEET_DST.relative_to(REPO_ROOT)}")
    print(f"[DONE] Generated {len(qa_icons)} icons x {len(SIZES)} sizes = {total_written} RGBA PNGs (0 purple px).")
    return total_written


if __name__ == "__main__":
    process_all_sheets()
