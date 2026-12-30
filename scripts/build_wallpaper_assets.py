#!/usr/bin/env python3
"""Deterministic asset generator for DAEHAN-Najeon OS wallpapers & Plymouth logos.

Produces:
  - theme/wallpapers/daehan-najeon-dark-1920x1080.png (lossless, dithered, DING-safe)
  - theme/wallpapers/daehan-najeon-dark-2560x1440.png (lossless, dithered, DING-safe)
  - theme/wallpapers/daehan-najeon-gdm-blur.png       (1920x1080 darkened & blurred GDM3 backdrop)
  - theme/plymouth/daehan-najeon/daehan-logo.png      (256x256 RGBA seamless obsidian-blended logo)
  - theme/plymouth/daehan-najeon/watermark.png        (128x128 RGBA seamless obsidian-blended logo)

Fixes UX audit blockers B-02 (8-bit gradient banding) and M-02 (bottom-right DING icon legibility).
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

WALLPAPER_SRC = CONCEPTS_DIR / "wallpaper_najeon_dark_16x9.jpg"
LOGO_SRC = CONCEPTS_DIR / "logo_phoenix_taegeuk_v2_nacre_glow.jpg"

OBSIDIAN_RGB = np.array([11.0, 14.0, 17.0], dtype=np.float32)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C1-continuous Hermite interpolation between edge0 and edge1."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 relative luminance in [0, 255] scale."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def blue_noise_triangular_dither(shape: tuple[int, int], seed: int = 42, amp: float = 1.5) -> np.ndarray:
    """Deterministic high-frequency triangular dither approximating blue noise (±amp/255)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    # Generate triangular PDF noise in [-1, 1]
    raw = rng.random((h, w), dtype=np.float32) - rng.random((h, w), dtype=np.float32)
    # High-pass filter (subtract 3x3 local average) to suppress low-frequency blotches
    pad = np.pad(raw, 1, mode="reflect")
    local_avg = (
        pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
        + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
        + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
    ) / 9.0
    hp = raw - local_avg
    # Normalize peak to ±amp (in 0..255 domain, i.e., ±1.5/255 normalized)
    scale = amp / max(float(np.percentile(np.abs(hp), 99.5)), 1e-5)
    return np.clip(hp * scale, -amp, amp)


def apply_ding_vignette(rgb: np.ndarray) -> np.ndarray:
    """Apply imperceptible soft dark vignette over bottom-right DING icon zone (M-02).

    Feathers smoothly from (x=0.80, y=0.52) to (x=0.88, y=0.60) and compresses
    luminance in (x > 0.88, y > 0.60) so max luminance stays strictly <= 72
    while preserving dark calm contrast on top bar (y < 4%) and left dock (x < 6%).
    """
    h, w, _ = rgb.shape
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    # Smooth feather starting at x=0.78, y=0.50 reaching 1.0 by x=0.88, y=0.60
    mask_x = smoothstep(0.78, 0.88, xs)
    mask_y = smoothstep(0.50, 0.60, ys)
    mask = mask_x * mask_y

    lum = compute_luminance(rgb)
    # Smooth C-infinity tone compression: asymptotically < 82; for lum<=255 gives <= 62.0
    compressed_lum = lum / (1.0 + lum / 82.0)
    ratio = np.where(lum > 1e-3, compressed_lum / np.maximum(lum, 1e-3), 1.0)
    eff_scale = 1.0 - mask * (1.0 - ratio)

    out = rgb * eff_scale[..., None]
    return np.clip(out, 0.0, 255.0)


def apply_dark_dither(rgb: np.ndarray, seed: int = 42, amp: float = 1.5) -> np.ndarray:
    """Apply deterministic ±1.5/255 dithering across dark regions (lum < 60, feathered to 75)."""
    h, w, _ = rgb.shape
    lum = compute_luminance(rgb)
    # Full dither strength for lum <= 60, smoothly tapering to 0 by lum = 76
    dark_weight = 1.0 - smoothstep(60.0, 76.0, lum)
    noise = blue_noise_triangular_dither((h, w), seed=seed, amp=amp)
    # Subtle per-channel decorrelation while keeping chroma neutral in obsidian darks
    noise_r = noise
    noise_g = np.roll(noise, 1, axis=1)
    noise_b = np.roll(noise, 1, axis=0)
    dither_rgb = np.stack([noise_r, noise_g, noise_b], axis=-1) * dark_weight[..., None]
    return np.clip(rgb + dither_rgb, 0.0, 255.0)


def build_wallpaper(src_img: Image.Image, size: tuple[int, int], seed: int) -> tuple[Image.Image, dict[str, float]]:
    """Upscale, sharpen, vignette (M-02), and dither (B-02) wallpaper into lossless RGB PNG."""
    up = src_img.resize(size, Image.Resampling.LANCZOS)
    sharp = up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=65, threshold=2))
    rgb = np.asarray(sharp, dtype=np.float32)

    rgb = apply_ding_vignette(rgb)
    rgb = apply_dark_dither(rgb, seed=seed, amp=1.5)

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
    # Darken smoothly toward obsidian lacquer (~55% brightness with subtle obsidian floor)
    darkened = OBSIDIAN_RGB * 0.45 + rgb * 0.55
    # Dither across dark tones to eliminate any post-blur 8-bit banding
    dithered = apply_dark_dither(darkened, seed=108, amp=1.5)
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
    unpremul = np.clip(unpremul, 0.0, 255.0)

    out = np.concatenate([np.rint(unpremul).astype(np.uint8), np.rint(r_a * 255.0).astype(np.uint8)], axis=-1)
    return Image.fromarray(out, mode="RGBA")


def build_plymouth_logos(logo_src: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Generate transparent-edged obsidian-blended Plymouth PNGs (256x256 & 128x128).

    Computes smooth radial + luminance alpha over the #0B0E11 background so the luminous
    nacre glow composites seamlessly onto #0B0E11 Plymouth screens without any square box.
    """
    rgb = np.asarray(logo_src.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape

    # Sample actual dark corner backdrop RGB so residual JPEG background becomes alpha=0
    corner_bg = np.median(
        np.concatenate(
            [
                rgb[:24, :24].reshape(-1, 3),
                rgb[:24, -24:].reshape(-1, 3),
                rgb[-24:, :24].reshape(-1, 3),
                rgb[-24:, -24:].reshape(-1, 3),
            ],
            axis=0,
        ),
        axis=0,
    )

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - (w - 1) * 0.5) / (w * 0.5)
    ny = (yy - (h - 1) * 0.5) / (h * 0.5)
    dist = np.sqrt(nx * nx + ny * ny)

    # Radial soft fade guarantees outer edges are strictly transparent (zero square seam)
    radial_fade = 1.0 - smoothstep(0.76, 0.95, dist)

    # Excess intensity above dark corner background drives alpha for plumage + nacre glow
    diff = np.maximum(rgb - corner_bg[None, None, :], 0.0)
    excess = np.max(diff, axis=-1)

    # Crisp emblem body (gold/nacre/taegeuk) vs soft translucent luminous nacre halo
    body_alpha = smoothstep(22.0, 44.0, excess)
    # Soft glow alpha proportional to excess teal luminance (clean on #0B0E11 & neutral previews)
    glow_alpha = np.clip((excess - 2.0) / 110.0, 0.0, 0.38) * smoothstep(2.0, 8.0, excess)

    # Keep central Taegeuk + its gold frame solidly opaque (r <= 0.26)
    taegeuk_solid = 1.0 - smoothstep(0.24, 0.27, dist)

    alpha = np.clip(np.maximum(np.maximum(body_alpha, taegeuk_solid), glow_alpha) * radial_fade, 0.0, 1.0)

    # Un-premultiply luminous glow color so (1-a)*#0B0E11 + a*final_rgb == #0B0E11 + diff exactly
    glow_rgb = np.clip(
        OBSIDIAN_RGB + diff / np.maximum(alpha[..., None], 0.04),
        0.0,
        255.0,
    )
    solid_blend = np.maximum(body_alpha, taegeuk_solid)[..., None]
    final_rgb = np.clip(glow_rgb * (1.0 - solid_blend) + rgb * solid_blend, 0.0, 255.0)

    rgba = np.concatenate([final_rgb, alpha[..., None]], axis=-1)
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
    """Wrap the exact luminous master PNG (Boot/Login quality, authentic upright Taegeuk)
    into scalable SVGs for universal GNOME/GTK/browser fidelity."""
    BRAND_SVG_DIR.mkdir(parents=True, exist_ok=True)
    ICON_APPS_DIR.mkdir(parents=True, exist_ok=True)

    b64_256 = _png_to_b64(logo_256)
    b64_96 = _png_to_b64(logo_96)

    hero_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" '
        'role="img" aria-label="DAEHAN BrainOS Phoenix Embracing Taegeuk Emblem">\n'
        '  <title>DAEHAN BrainOS — Phoenix Embracing Taegeuk (Master Nacre Glow)</title>\n'
        f'  <image x="0" y="0" width="512" height="512" preserveAspectRatio="xMidYMid meet" '
        f'href="data:image/png;base64,{b64_256}"/>\n'
        '</svg>\n'
    )
    (BRAND_SVG_DIR / "daehan-logo-hero.svg").write_text(hero_svg, encoding="utf-8", newline="\n")

    logo48_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="48" height="48" '
        'role="img" aria-label="DAEHAN BrainOS 48px Emblem">\n'
        '  <title>DAEHAN BrainOS 48px</title>\n'
        f'  <image x="0" y="0" width="48" height="48" preserveAspectRatio="xMidYMid meet" '
        f'href="data:image/png;base64,{b64_96}"/>\n'
        '</svg>\n'
    )
    (BRAND_SVG_DIR / "daehan-logo-48.svg").write_text(logo48_svg, encoding="utf-8", newline="\n")

    app_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" '
        'role="img" aria-label="DAEHAN BrainOS">\n'
        '  <title>DAEHAN BrainOS</title>\n'
        '  <rect x="4" y="4" width="56" height="56" rx="14" fill="#141A21" stroke="#2A3B45" stroke-width="1"/>\n'
        f'  <image x="7" y="7" width="50" height="50" preserveAspectRatio="xMidYMid meet" '
        f'href="data:image/png;base64,{b64_96}"/>\n'
        '</svg>\n'
    )
    (ICON_APPS_DIR / "daehan-brainos.svg").write_text(app_svg, encoding="utf-8", newline="\n")

    sym_src = BRAND_SVG_DIR / "daehan-logo-symbolic.svg"
    if sym_src.exists() and ICON_SYM_APPS_DIR.exists():
        shutil.copyfile(sym_src, ICON_SYM_APPS_DIR / "distributor-logo-symbolic.svg")


def main() -> None:
    if not WALLPAPER_SRC.exists():
        raise FileNotFoundError(f"Missing wallpaper concept: {WALLPAPER_SRC}")
    if not LOGO_SRC.exists():
        raise FileNotFoundError(f"Missing logo concept: {LOGO_SRC}")

    WALLPAPERS_DIR.mkdir(parents=True, exist_ok=True)
    PLYMOUTH_DIR.mkdir(parents=True, exist_ok=True)

    with Image.open(WALLPAPER_SRC) as src_wp:
        src_wp_rgb = src_wp.convert("RGB")

        wp_1080, stats_1080 = build_wallpaper(src_wp_rgb, (1920, 1080), seed=42)
        p_1080 = WALLPAPERS_DIR / "daehan-najeon-dark-1920x1080.png"
        wp_1080.save(p_1080, format="PNG", optimize=True)
        print(
            f"[OK] {p_1080.relative_to(REPO_ROOT)} (1920x1080) | "
            f"BR max={stats_1080['br_max']:.1f} mean={stats_1080['br_mean']:.1f} | "
            f"top={stats_1080['top_max']:.1f} left={stats_1080['left_max']:.1f}"
        )
        assert stats_1080["br_max"] <= 72.0, f"1080p BR luminance exceeded 72: {stats_1080['br_max']}"

        wp_1440, stats_1440 = build_wallpaper(src_wp_rgb, (2560, 1440), seed=42)
        p_1440 = WALLPAPERS_DIR / "daehan-najeon-dark-2560x1440.png"
        wp_1440.save(p_1440, format="PNG", optimize=True)
        print(
            f"[OK] {p_1440.relative_to(REPO_ROOT)} (2560x1440) | "
            f"BR max={stats_1440['br_max']:.1f} mean={stats_1440['br_mean']:.1f} | "
            f"top={stats_1440['top_max']:.1f} left={stats_1440['left_max']:.1f}"
        )
        assert stats_1440["br_max"] <= 72.0, f"1440p BR luminance exceeded 72: {stats_1440['br_max']}"

        wp_gdm = build_gdm_blur(wp_1080)
        p_gdm = WALLPAPERS_DIR / "daehan-najeon-gdm-blur.png"
        wp_gdm.save(p_gdm, format="PNG", optimize=True)
        gdm_lum = compute_luminance(np.asarray(wp_gdm, dtype=np.float32))
        print(
            f"[OK] {p_gdm.relative_to(REPO_ROOT)} (1920x1080) | "
            f"mean={gdm_lum.mean():.1f} max={gdm_lum.max():.1f}"
        )

    with Image.open(LOGO_SRC) as src_lg:
        logo_512, logo_256, watermark_128, logo_96, logo_48 = build_plymouth_logos(src_lg)
        BRAND_PNG_DIR.mkdir(parents=True, exist_ok=True)
        logo_512.save(BRAND_PNG_DIR / "daehan-logo-512.png", format="PNG", optimize=True)
        logo_256.save(BRAND_PNG_DIR / "daehan-logo-256.png", format="PNG", optimize=True)
        watermark_128.save(BRAND_PNG_DIR / "daehan-logo-128.png", format="PNG", optimize=True)
        logo_48.save(BRAND_PNG_DIR / "daehan-logo-48.png", format="PNG", optimize=True)

        p_logo = PLYMOUTH_DIR / "daehan-logo.png"
        p_wm = PLYMOUTH_DIR / "watermark.png"
        logo_256.save(p_logo, format="PNG", optimize=True)
        watermark_128.save(p_wm, format="PNG", optimize=True)
        write_master_brand_svgs(logo_256, logo_96)
        # Verify corners are strictly transparent (alpha == 0)
        a256 = np.asarray(logo_256)[..., 3]
        a128 = np.asarray(watermark_128)[..., 3]
        assert int(a256[0, 0]) == 0 and int(a256[-1, -1]) == 0, "daehan-logo.png border not transparent"
        assert int(a128[0, 0]) == 0 and int(a128[-1, -1]) == 0, "watermark.png border not transparent"
        print(
            f"[OK] {p_logo.relative_to(REPO_ROOT)} (256x256 RGBA, corner_a={a256[0,0]}) & "
            f"{p_wm.relative_to(REPO_ROOT)} (128x128 RGBA, corner_a={a128[0,0]}) & "
            f"branding/png + master brand SVGs updated"
        )


if __name__ == "__main__":
    main()
