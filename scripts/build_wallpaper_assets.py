#!/usr/bin/env python3
"""Deterministic asset generator for DAEHAN-Najeon OS wallpapers, master emblems & Plymouth logos.

Produces:
  - theme/wallpapers/daehan-najeon-dark-1920x1080.png          (16:9 lossless, dithered, DING-safe)
  - theme/wallpapers/daehan-najeon-dark-2560x1440.png          (16:9 lossless, dithered, DING-safe)
  - theme/wallpapers/daehan-najeon-gdm-blur-1920x1080.png      (1920x1080 darkened & blurred GDM3 backdrop)
  - theme/wallpapers/daehan-najeon-gdm-blur.png                (compatibility alias for GDM3 scripts)
  - theme/wallpapers/daehan-najeon-dark-portrait-1080x1920.png (9:16 lossless, dithered, DING-safe <= 70)
  - theme/wallpapers/daehan-najeon-dark-portrait-1440x2560.png (9:16 lossless, dithered, DING-safe <= 70)
  - branding/png/daehan-logo-{512,256,128,48}.png              (RGBA transparent-corner master emblem)
  - branding/svg/{daehan-logo-hero,daehan-logo-48}.svg         (lossless master brand SVGs)
  - theme/icons/Daehan-Najeon/scalable/apps/daehan-brainos.svg (FreeDesktop scalable app icon)
  - theme/plymouth/daehan-najeon/{daehan-logo,watermark}.png   (256x256 & 128x128 RGBA Plymouth logos)
"""

from __future__ import annotations

import base64
import io
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
CONCEPTS_DIR = REPO_ROOT / "branding" / "concepts"
BRAND_PNG_DIR = REPO_ROOT / "branding" / "png"
BRAND_SVG_DIR = REPO_ROOT / "branding" / "svg"
ICON_APPS_DIR = REPO_ROOT / "theme" / "icons" / "Daehan-Najeon" / "scalable" / "apps"
ICON_SYM_APPS_DIR = REPO_ROOT / "theme" / "icons" / "Daehan-Najeon" / "symbolic" / "apps"
WALLPAPERS_DIR = REPO_ROOT / "theme" / "wallpapers"
PLYMOUTH_DIR = REPO_ROOT / "theme" / "plymouth" / "daehan-najeon"

WALLPAPER_16X9_SRC = CONCEPTS_DIR / "wallpaper_najeon_dark_16x9.jpg"
WALLPAPER_9X16_SRC = CONCEPTS_DIR / "wallpaper_najeon_dark_9x16.jpg"
LOGO_SRC = CONCEPTS_DIR / "logo_phoenix_taegeuk_v2_nacre_glow.jpg"

OBSIDIAN_RGB = np.array([11.0, 14.0, 17.0], dtype=np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C1-continuous Hermite interpolation between edge0 and edge1."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 relative luminance in [0, 255] scale."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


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
    sectors = [(c, x, 0.0), (x, c, 0.0), (0.0, c, x), (0.0, x, c), (x, 0.0, c), (c, 0.0, x)]
    for idx, (rv, gv, bv) in enumerate(sectors):
        sel = k == idx
        ro[sel] = rv[sel] if isinstance(rv, np.ndarray) else rv
        go[sel] = gv[sel] if isinstance(gv, np.ndarray) else gv
        bo[sel] = bv[sel] if isinstance(bv, np.ndarray) else bv
    return np.stack([ro + m, go + m, bo + m], axis=-1)


def clamp_purple_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized HSV purple-band clamp (260..340 deg -> celadon/pearl 182 deg).

    Uses wide C1-smooth RGB interpolation toward luminance-preserving celadon-pearl
    so zero purple pixels exist and crimson/indigo gradients never form hard seams.
    """
    arr01 = np.clip(rgb / 255.0, 0.0, 1.0)
    h, s, _v = _rgb_to_hsv_vec(arr01)
    in_h = smoothstep(238.0, 265.0, h) * (1.0 - smoothstep(334.0, 354.0, h))
    in_s = smoothstep(0.08, 0.22, s)
    w = (in_h * in_s)[..., None]
    if np.any(w > 1e-4):
        lum = 0.2126 * arr01[..., 0] + 0.7152 * arr01[..., 1] + 0.0722 * arr01[..., 2]
        target_v = np.clip(lum * 1.03, 0.0, 1.0)
        target_s = np.minimum(s * 0.22, 0.09)
        target01 = _hsv_to_rgb_vec(np.full_like(h, 182.0), target_s, target_v)
        arr01 = arr01 * (1.0 - w) + target01 * w
    return np.clip(arr01 * 255.0, 0.0, 255.0)


def blue_noise_triangular_dither(shape: tuple[int, int], seed: int = 42, amp: float = 1.5) -> np.ndarray:
    """Deterministic high-frequency triangular dither approximating blue noise (+-amp/255)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    raw = rng.random((h, w), dtype=np.float32) - rng.random((h, w), dtype=np.float32)
    pad = np.pad(raw, 1, mode="reflect")
    local_avg = (
        pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
        + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
        + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
    ) / 9.0
    hp = raw - local_avg
    scale = amp / max(float(np.percentile(np.abs(hp), 99.5)), 1e-5)
    return np.clip(hp * scale, -amp, amp)


def apply_ding_vignette(rgb: np.ndarray, asymp_lum: float = 80.0) -> np.ndarray:
    """Apply soft dark vignette over bottom-right DING icon zone (x > 88%, y > 60%)."""
    h, w, _ = rgb.shape
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    mask_x = smoothstep(0.78, 0.88, xs)
    mask_y = smoothstep(0.50, 0.60, ys)
    mask = mask_x * mask_y

    lum = compute_luminance(rgb)
    compressed_lum = lum / (1.0 + lum / asymp_lum)
    ratio = np.where(lum > 1e-3, compressed_lum / np.maximum(lum, 1e-3), 1.0)
    eff_scale = 1.0 - mask * (1.0 - ratio)

    out = rgb * eff_scale[..., None]
    return np.clip(out, 0.0, 255.0)


def apply_dark_dither(rgb: np.ndarray, seed: int = 42, amp: float = 1.5) -> np.ndarray:
    """Apply deterministic +-1.5/255 TPDF dithering across dark regions (lum < 60, feathered to 76)."""
    h, w, _ = rgb.shape
    lum = compute_luminance(rgb)
    dark_weight = 1.0 - smoothstep(60.0, 76.0, lum)
    noise = blue_noise_triangular_dither((h, w), seed=seed, amp=amp)
    noise_r = noise
    noise_g = np.roll(noise, 1, axis=1)
    noise_b = np.roll(noise, 1, axis=0)
    dither_rgb = np.stack([noise_r, noise_g, noise_b], axis=-1) * dark_weight[..., None]
    return np.clip(rgb + dither_rgb, 0.0, 255.0)


def build_wallpaper(
    src_img: Image.Image,
    size: tuple[int, int],
    seed: int,
    asymp_lum: float = 80.0,
) -> tuple[Image.Image, dict[str, float]]:
    """Upscale, sharpen, clamp purple band, vignette (DING), and dither into lossless RGB PNG."""
    up = src_img.resize(size, Image.Resampling.LANCZOS)
    sharp = up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=2))
    rgb = np.asarray(sharp, dtype=np.float32)

    rgb = clamp_purple_hsv(rgb)
    rgb = apply_ding_vignette(rgb, asymp_lum=asymp_lum)
    rgb = apply_dark_dither(rgb, seed=seed, amp=1.5)
    rgb = clamp_purple_hsv(rgb)

    out_u8 = np.rint(rgb).astype(np.uint8)
    lum = compute_luminance(out_u8.astype(np.float32))
    h, w = lum.shape
    br = lum[int(0.60 * h):, int(0.88 * w):]
    top = lum[:int(0.04 * h), :]
    left = lum[:, :int(0.06 * w)]

    stats = {
        "br_max": float(br.max()),
        "br_mean": float(br.mean()),
        "top_max": float(top.max()),
        "left_max": float(left.max()),
    }
    return Image.fromarray(out_u8, mode="RGB"), stats


def build_gdm_blur(wallpaper_1080: Image.Image) -> Image.Image:
    """Create softly darkened (~55%) & Gaussian-blurred (r=18) GDM3 obsidian login backdrop."""
    blurred = wallpaper_1080.filter(ImageFilter.GaussianBlur(radius=18))
    rgb = np.asarray(blurred, dtype=np.float32)
    darkened = OBSIDIAN_RGB * 0.45 + rgb * 0.55
    dithered = apply_dark_dither(darkened, seed=108, amp=1.5)
    dithered = clamp_purple_hsv(dithered)
    return Image.fromarray(np.rint(dithered).astype(np.uint8), mode="RGB")


def resize_rgba_premul(rgba: np.ndarray, size: tuple[int, int]) -> Image.Image:
    """Resize float32 RGBA array cleanly in premultiplied space to prevent edge fringing."""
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
    unpremul = np.where(r_a > 1e-3, r_rgb / np.maximum(r_a, 1e-3), OBSIDIAN_RGB)
    unpremul = clamp_purple_hsv(np.clip(unpremul, 0.0, 255.0))

    out = np.concatenate(
        [np.rint(unpremul).astype(np.uint8), np.rint(r_a * 255.0).astype(np.uint8)],
        axis=-1,
    )
    return Image.fromarray(out, mode="RGBA")


def _exterior_background_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment smooth radial obsidian backdrop from the 3D glass & nacre sculpture.

    Uses radial background estimation + Sobel edge barrier + exterior BFS flood-fill
    on a working grid, so interior dark obsidian glass stays 100% solid (no white
    holes) and exterior halo becomes cleanly transparent (alpha == 0).
    """
    from collections import deque

    work_n = 256
    small = np.asarray(
        Image.fromarray(np.rint(rgb).astype(np.uint8), mode="RGB").resize(
            (work_n, work_n), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    yy, xx = np.mgrid[0:work_n, 0:work_n].astype(np.float32)
    nx = (xx - (work_n - 1) * 0.5) / (work_n * 0.5)
    ny = (yy - (work_n - 1) * 0.5) / (work_n * 0.5)
    dist = np.sqrt(nx * nx + ny * ny)

    # Estimate smooth radial ambient glow from the darkest 35% pixels per radial ring
    lum = compute_luminance(small)
    bg_lum = np.full_like(lum, float(np.median(lum[:12, :12])))
    for b_idx in range(28):
        r0 = b_idx * 0.05
        r1 = r0 + 0.055
        ring = (dist >= r0) & (dist < r1)
        if np.any(ring):
            bg_lum[ring] = float(np.percentile(lum[ring], 25))
    bg_lum = np.asarray(
        Image.fromarray(np.clip(bg_lum, 0, 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=6.0)
        ),
        dtype=np.float32,
    )

    # Compute local luminance gradient magnitude to detect glass outer silhouette rim
    gx = np.abs(np.pad(lum, ((0, 0), (1, 1)), mode="edge")[:, 2:] - np.pad(lum, ((0, 0), (1, 1)), mode="edge")[:, :-2])
    gy = np.abs(np.pad(lum, ((1, 1), (0, 0)), mode="edge")[2:, :] - np.pad(lum, ((1, 1), (0, 0)), mode="edge")[:-2, :])
    grad = np.sqrt(gx * gx + gy * gy)

    # Background candidate: close to radial ambient glow, low edge gradient, low chroma
    chroma = small.max(axis=-1) - small.min(axis=-1)
    is_bg_cand = (
        (dist > 0.90)
        | (
            (np.abs(lum - bg_lum) < 9.5)
            & (grad < 7.5)
            & (chroma < 14.0)
            & (lum < 38.0)
        )
    )

    # Flood-fill strictly from outer border so dark interior glass pockets are NEVER touched
    bg = np.zeros((work_n, work_n), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for i in range(work_n):
        for r, c in ((0, i), (work_n - 1, i), (i, 0), (i, work_n - 1)):
            if not bg[r, c] and is_bg_cand[r, c]:
                bg[r, c] = True
                q.append((r, c))

    while q:
        r, c = q.popleft()
        if r > 0 and not bg[r - 1, c] and is_bg_cand[r - 1, c]:
            bg[r - 1, c] = True
            q.append((r - 1, c))
        if r + 1 < work_n and not bg[r + 1, c] and is_bg_cand[r + 1, c]:
            bg[r + 1, c] = True
            q.append((r + 1, c))
        if c > 0 and not bg[r, c - 1] and is_bg_cand[r, c - 1]:
            bg[r, c - 1] = True
            q.append((r, c - 1))
        if c + 1 < work_n and not bg[r, c + 1] and is_bg_cand[r, c + 1]:
            bg[r, c + 1] = True
            q.append((r, c + 1))

    # Keep strictly the single largest connected foreground component (eliminates isolated specks)
    raw_fg = ~bg
    visited = np.zeros((work_n, work_n), dtype=bool)
    best_comp: list[tuple[int, int]] = []
    for rr in range(work_n):
        for cc in range(work_n):
            if raw_fg[rr, cc] and not visited[rr, cc]:
                comp: list[tuple[int, int]] = []
                cq: deque[tuple[int, int]] = deque([(rr, cc)])
                visited[rr, cc] = True
                while cq:
                    cr, cc2 = cq.popleft()
                    comp.append((cr, cc2))
                    for nr, nc in ((cr - 1, cc2), (cr + 1, cc2), (cr, cc2 - 1), (cr, cc2 + 1)):
                        if 0 <= nr < work_n and 0 <= nc < work_n and raw_fg[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            cq.append((nr, nc))
                if len(comp) > len(best_comp):
                    best_comp = comp

    fg = np.zeros((work_n, work_n), dtype=np.uint8)
    for cr, cc2 in best_comp:
        fg[cr, cc2] = 255
    # Close tiny edge notches, tighten 1px dark rim, and feather smoothly to 1024x1024
    fg_img = Image.fromarray(fg, mode="L")
    fg_img = fg_img.filter(ImageFilter.MaxFilter(size=3)).filter(ImageFilter.MinFilter(size=5))
    fg_hi = fg_img.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BICUBIC)
    fg_hi = fg_hi.filter(ImageFilter.GaussianBlur(radius=1.5))
    alpha = np.asarray(fg_hi, dtype=np.float32) / 255.0
    return np.clip((alpha - 0.12) / 0.80, 0.0, 1.0)


def extract_alpha_emblem(
    logo_src: Image.Image,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image, Image.Image]:
    """Extract clean transparent-background RGBA master emblem from 시안 A sculpture.

    Guarantees alpha == 0 on all 4 corners and exterior halo while keeping the dark
    clearcoated obsidian glass, celadon mother-of-pearl ribbons, and Taegeuk sphere solid.
    """
    rgb = clamp_purple_hsv(np.asarray(logo_src.convert("RGB"), dtype=np.float32))
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - (w - 1) * 0.5) / (w * 0.5)
    ny = (yy - (h - 1) * 0.5) / (h * 0.5)
    dist = np.sqrt(nx * nx + ny * ny)

    alpha = _exterior_background_mask(rgb)
    # Enforce strictly transparent corners and outer safety margin
    alpha = alpha * (1.0 - smoothstep(0.92, 0.99, dist))
    alpha = np.where(alpha < 0.015, 0.0, alpha)

    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    logo_512 = resize_rgba_premul(rgba, (512, 512))
    logo_256 = resize_rgba_premul(rgba, (256, 256))
    watermark_128 = resize_rgba_premul(rgba, (128, 128))
    logo_96 = resize_rgba_premul(rgba, (96, 96))
    logo_48 = resize_rgba_premul(rgba, (48, 48))
    return logo_512, logo_256, watermark_128, logo_96, logo_48


def _png_to_b64(img: Image.Image) -> str:
    """Encode lossless RGBA PNG cleanly to base64 (deterministic compress_level=8)."""
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=8)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_master_brand_svgs(logo_256: Image.Image, logo_96: Image.Image) -> None:
    """Wrap the exact luminous master PNG into scalable SVGs for GNOME/GTK/web fidelity."""
    BRAND_SVG_DIR.mkdir(parents=True, exist_ok=True)
    ICON_APPS_DIR.mkdir(parents=True, exist_ok=True)

    b64_256 = _png_to_b64(logo_256)
    b64_96 = _png_to_b64(logo_96)

    hero_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" '
        'role="img" aria-label="DAEHAN BrainOS Celadon S-Ribbon and Taegeuk Master Emblem">\n'
        "  <title>DAEHAN BrainOS — Obsidian Glass &amp; Celadon Najeon S-Ribbon Emblem</title>\n"
        f'  <image x="0" y="0" width="512" height="512" preserveAspectRatio="xMidYMid meet" '
        f'href="data:image/png;base64,{b64_256}"/>\n'
        "</svg>\n"
    )
    (BRAND_SVG_DIR / "daehan-logo-hero.svg").write_text(hero_svg, encoding="utf-8", newline="\n")

    logo48_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="48" height="48" '
        'role="img" aria-label="DAEHAN BrainOS 48px Emblem">\n'
        "  <title>DAEHAN BrainOS 48px</title>\n"
        f'  <image x="0" y="0" width="48" height="48" preserveAspectRatio="xMidYMid meet" '
        f'href="data:image/png;base64,{b64_96}"/>\n'
        "</svg>\n"
    )
    (BRAND_SVG_DIR / "daehan-logo-48.svg").write_text(logo48_svg, encoding="utf-8", newline="\n")

    app_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" '
        'role="img" aria-label="DAEHAN BrainOS">\n'
        "  <title>DAEHAN BrainOS</title>\n"
        '  <rect x="4" y="4" width="56" height="56" rx="14" fill="#141A21" stroke="#2A3B45" stroke-width="1"/>\n'
        f'  <image x="7" y="7" width="50" height="50" preserveAspectRatio="xMidYMid meet" '
        f'href="data:image/png;base64,{b64_96}"/>\n'
        "</svg>\n"
    )
    (ICON_APPS_DIR / "daehan-brainos.svg").write_text(app_svg, encoding="utf-8", newline="\n")

    sym_src = BRAND_SVG_DIR / "daehan-logo-symbolic.svg"
    if sym_src.exists() and ICON_SYM_APPS_DIR.exists():
        shutil.copyfile(sym_src, ICON_SYM_APPS_DIR / "distributor-logo-symbolic.svg")


def _assert_corners_transparent(img: Image.Image, label: str) -> None:
    arr = np.asarray(img)[..., 3]
    corners = (int(arr[0, 0]), int(arr[0, -1]), int(arr[-1, 0]), int(arr[-1, -1]))
    if any(c != 0 for c in corners):
        raise AssertionError(f"{label} corners not strictly transparent: {corners}")


def main() -> None:
    for req in (WALLPAPER_16X9_SRC, WALLPAPER_9X16_SRC, LOGO_SRC):
        if not req.exists():
            raise FileNotFoundError(f"Missing required concept asset: {req}")

    WALLPAPERS_DIR.mkdir(parents=True, exist_ok=True)
    PLYMOUTH_DIR.mkdir(parents=True, exist_ok=True)
    BRAND_PNG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Landscape 16:9 wallpapers + GDM3 blur
    with Image.open(WALLPAPER_16X9_SRC) as src_wp:
        src_wp_rgb = src_wp.convert("RGB")

        wp_1080, stats_1080 = build_wallpaper(src_wp_rgb, (1920, 1080), seed=42, asymp_lum=80.0)
        p_1080 = WALLPAPERS_DIR / "daehan-najeon-dark-1920x1080.png"
        wp_1080.save(p_1080, format="PNG", optimize=True)
        print(
            f"[OK] {p_1080.relative_to(REPO_ROOT)} (1920x1080) | "
            f"BR max={stats_1080['br_max']:.1f} mean={stats_1080['br_mean']:.1f} | "
            f"top={stats_1080['top_max']:.1f} left={stats_1080['left_max']:.1f}"
        )
        assert stats_1080["br_max"] <= 72.0, f"1080p BR lum exceeded 72: {stats_1080['br_max']}"

        wp_1440, stats_1440 = build_wallpaper(src_wp_rgb, (2560, 1440), seed=42, asymp_lum=80.0)
        p_1440 = WALLPAPERS_DIR / "daehan-najeon-dark-2560x1440.png"
        wp_1440.save(p_1440, format="PNG", optimize=True)
        print(
            f"[OK] {p_1440.relative_to(REPO_ROOT)} (2560x1440) | "
            f"BR max={stats_1440['br_max']:.1f} mean={stats_1440['br_mean']:.1f} | "
            f"top={stats_1440['top_max']:.1f} left={stats_1440['left_max']:.1f}"
        )
        assert stats_1440["br_max"] <= 72.0, f"1440p BR lum exceeded 72: {stats_1440['br_max']}"

        wp_gdm = build_gdm_blur(wp_1080)
        p_gdm_named = WALLPAPERS_DIR / "daehan-najeon-gdm-blur-1920x1080.png"
        p_gdm_compat = WALLPAPERS_DIR / "daehan-najeon-gdm-blur.png"
        wp_gdm.save(p_gdm_named, format="PNG", optimize=True)
        wp_gdm.save(p_gdm_compat, format="PNG", optimize=True)
        gdm_lum = compute_luminance(np.asarray(wp_gdm, dtype=np.float32))
        print(
            f"[OK] {p_gdm_named.relative_to(REPO_ROOT)} + gdm-blur.png (1920x1080) | "
            f"mean={gdm_lum.mean():.1f} max={gdm_lum.max():.1f}"
        )

    # 2. Vertical Portrait 9:16 wallpapers
    with Image.open(WALLPAPER_9X16_SRC) as src_port:
        src_port_rgb = src_port.convert("RGB")
        for dims, fname in (
            ((1080, 1920), "daehan-najeon-dark-portrait-1080x1920.png"),
            ((1440, 2560), "daehan-najeon-dark-portrait-1440x2560.png"),
        ):
            wp_p, stats_p = build_wallpaper(src_port_rgb, dims, seed=77, asymp_lum=74.0)
            p_out = WALLPAPERS_DIR / fname
            wp_p.save(p_out, format="PNG", optimize=True)
            print(
                f"[OK] {p_out.relative_to(REPO_ROOT)} ({dims[0]}x{dims[1]}) | "
                f"BR max={stats_p['br_max']:.1f} mean={stats_p['br_mean']:.1f}"
            )
            assert stats_p["br_max"] <= 70.0, f"{fname} BR lum exceeded 70: {stats_p['br_max']}"

    # 3. Master OS Emblem (RGBA PNGs, SVGs, App icon, Plymouth)
    with Image.open(LOGO_SRC) as src_lg:
        logo_512, logo_256, watermark_128, logo_96, logo_48 = extract_alpha_emblem(src_lg)
        exports = [
            (BRAND_PNG_DIR / "daehan-logo-512.png", logo_512),
            (BRAND_PNG_DIR / "daehan-logo-256.png", logo_256),
            (BRAND_PNG_DIR / "daehan-logo-128.png", watermark_128),
            (BRAND_PNG_DIR / "daehan-logo-48.png", logo_48),
            (PLYMOUTH_DIR / "daehan-logo.png", logo_256),
            (PLYMOUTH_DIR / "watermark.png", watermark_128),
        ]
        for dst, img in exports:
            _assert_corners_transparent(img, dst.name)
            img.save(dst, format="PNG", optimize=True)

        write_master_brand_svgs(logo_256, logo_96)
        print(
            "[OK] Master emblem exported: branding/png/daehan-logo-{512,256,128,48}.png, "
            "branding/svg/{daehan-logo-hero,daehan-logo-48}.svg, "
            "theme/icons/.../daehan-brainos.svg, theme/plymouth/daehan-najeon/{daehan-logo,watermark}.png"
        )


if __name__ == "__main__":
    main()
