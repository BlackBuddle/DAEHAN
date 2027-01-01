#!/usr/bin/env python3
"""Automated Verification Gate for DAEHAN-Najeon OS Visual & Desktop Theme.

Verifies all visual and desktop theme contracts in DESIGN.md:
  1. Brand SVGs & README Banner (branding/svg/)
  2. FreeDesktop Icon Theme (theme/icons/Daehan-Najeon/)
  3. Landscape + Portrait Wallpapers, Master Emblem PNGs & Plymouth PNGs (zero purple pixels)
  4. CSS & Theme Files + WCAG 2.2 AA Contrast Ratios (zero purple/magenta hexes)
  5. Plymouth & Shell Scripts (LF, set -euo pipefail, no GTK_THEME hack, --portrait, bash -n)
  6. Preview HTML asset link integrity (theme/preview/index.html) + full icon-pack coverage
  7. Terminal 16-color profiles (theme/terminal/): Ghostty, Kitty, Alacritty, GNOME Terminal
     exist, agree with each other, contain zero purple, and meet background contrast floors

Photoreal brand and color-icon SVGs may embed a lossless RGBA PNG
(<image href="data:image/png;base64,...">). Every embedded PNG is decoded and must
contain zero purple pixels. Symbolic SVGs stay pure currentColor vectors.

Exit code: 0 on full pass, 1 on any failure.
"""

from __future__ import annotations

import base64
import binascii
import colorsys
import configparser
import io
import re
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

HEX_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
SRC_ATTR_RE = re.compile(r"""\bsrc\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
DATA_PNG_RE = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)")
RASTER_REF_RE = re.compile(r"<image\b|data:image/", re.IGNORECASE)
STYLE_BLOCK_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.DOTALL | re.IGNORECASE)
HEX6_RE = re.compile(r"#[0-9a-fA-F]{6}\b")

EXPLICIT_BANNED_HEX = {
    "#8b5cf6", "#a855f7", "#9333ea", "#7c3aed", "#6d28d9",
    "#c084fc", "#d8b4fe", "#ec4899", "#db2777", "#d946ef",
    "#e879f9", "#ff00ff", "#f0abfc", "#6366f1", "#818cf8",
}


class Checker:
    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[str] = []
        self.notes: List[str] = []

    def check(self, cond: bool, label: str, detail: str = "") -> bool:
        if cond:
            self.passed.append(label)
            return True
        msg = f"{label}: {detail}" if detail else label
        self.failed.append(msg)
        return False

    def note(self, msg: str) -> None:
        self.notes.append(msg)


def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def is_banned_purple_magenta(hex_str: str) -> bool:
    norm = "#" + (
        "".join(c * 2 for c in hex_str.lstrip("#"))
        if len(hex_str.lstrip("#")) == 3
        else hex_str.lstrip("#")
    ).lower()
    if norm in EXPLICIT_BANNED_HEX:
        return True
    r, g, b = hex_to_rgb(norm)
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    deg = h * 360.0
    return (265.0 <= deg <= 335.0) and (s >= 0.25) and (v >= 0.20)


def find_banned_colors(text: str) -> List[str]:
    found = []
    for m in HEX_RE.finditer(text):
        token = "#" + m.group(1)
        if is_banned_purple_magenta(token):
            found.append(token)
    return sorted(set(found))


def count_banned_purple_pixels(img: Image.Image) -> int:
    """Count opaque pixels in HSV 265..335 deg (S >= 0.25, V >= 0.20)."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
    arr01 = rgba[..., :3] / 255.0
    alpha = rgba[..., 3] / 255.0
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
    bad = (alpha >= 0.05) & (h >= 265.0) & (h <= 335.0) & (s >= 0.25) & (mx >= 0.20)
    return int(bad.sum())


def relative_luminance(hex_str: str) -> float:
    r, g, b = hex_to_rgb(hex_str)
    lin = []
    for c in (r, g, b):
        s = c / 255.0
        lin.append(s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(fg: str, bg: str) -> float:
    l1 = relative_luminance(fg)
    l2 = relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def validate_svg(path: Path) -> Tuple[bool, str, ET.Element | None, str]:
    if not path.exists():
        return False, "file missing", None, ""
    text = path.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return False, f"XML parse error: {exc}", None, text
    vb = root.attrib.get("viewBox", "").strip()
    parts = vb.replace(",", " ").split()
    if len(parts) != 4:
        return False, f"invalid or missing viewBox ({vb!r})", root, text
    try:
        nums = [float(p) for p in parts]
        if nums[2] <= 0 or nums[3] <= 0:
            return False, f"non-positive viewBox dimensions ({vb!r})", root, text
    except ValueError:
        return False, f"non-numeric viewBox ({vb!r})", root, text
    banned = find_banned_colors(text)
    if banned:
        return False, f"banned purple/magenta colors found: {banned}", root, text
    return True, "", root, text


def embedded_png_purple(svg_text: str) -> Tuple[int, int, str]:
    """Decode every base64 PNG embedded in an SVG.

    Returns (embedded PNG count, total banned purple pixels, first decode error).
    """
    count = 0
    purple = 0
    for m in DATA_PNG_RE.finditer(svg_text):
        count += 1
        try:
            raw = base64.b64decode("".join(m.group(1).split()), validate=True)
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                if img.format != "PNG":
                    return count, purple, f"embedded image #{count} is {img.format}, not PNG"
                purple += count_banned_purple_pixels(img)
        except (binascii.Error, OSError, ValueError) as exc:
            return count, purple, f"embedded PNG #{count} unreadable: {exc}"
    return count, purple, ""


def check_brand_svgs(c: Checker) -> None:
    # Caps allow one embedded photoreal RGBA PNG; the symbolic mark stays a tiny pure vector.
    specs = [
        ("branding/svg/daehan-logo-hero.svg", 260 * 1024, None, None),
        ("branding/svg/daehan-logo-48.svg", 64 * 1024, False, None),
        ("branding/svg/daehan-logo-symbolic.svg", 3 * 1024, None, True),
        ("branding/svg/daehan-readme-banner.svg", 320 * 1024, False, None),
    ]
    for rel, max_bytes, allow_filter, require_current_color in specs:
        p = ROOT / rel
        ok, err, _root, text = validate_svg(p)
        c.check(ok, f"Brand SVG valid XML/viewBox/colors: {rel}", err)
        if not p.exists():
            continue
        size = p.stat().st_size
        c.check(size < max_bytes, f"Brand SVG size < {max_bytes // 1024} KB: {rel}", f"{size} bytes")
        if allow_filter is False:
            c.check("<filter" not in text.lower(), f"Brand SVG no <filter: {rel}", "found <filter element")
        if require_current_color is True:
            c.check("currentColor" in text, f"Brand SVG uses currentColor: {rel}", "currentColor missing")
            c.check(
                not RASTER_REF_RE.search(text),
                f"Brand SVG is pure vector (no embedded raster): {rel}",
                "found <image or data:image",
            )
        n_png, purple_px, png_err = embedded_png_purple(text)
        c.check(
            not png_err and purple_px == 0,
            f"Brand SVG embedded PNG zero purple/magenta pixels ({n_png} embedded): {rel}",
            png_err or f"purple_px={purple_px}",
        )


def check_icon_theme(c: Checker) -> None:
    base = ROOT / "theme/icons/Daehan-Najeon"
    idx = base / "index.theme"
    c.check(idx.exists(), "Icon theme index.theme exists", str(idx))
    c.check(not (base / "scalable").exists(), "Legacy flat 2D scalable/ directory retired", str(base / "scalable"))
    if not idx.exists():
        return

    raw_idx = idx.read_bytes()
    c.check(b"\r\n" not in raw_idx, "index.theme uses LF (no CRLF)", "found CRLF")

    parser = configparser.ConfigParser(interpolation=None)
    parser.read(idx, encoding="utf-8")
    has_section = parser.has_section("Icon Theme")
    c.check(has_section, "index.theme has [Icon Theme] section")
    if not has_section:
        return

    inherits = parser.get("Icon Theme", "Inherits", fallback="").strip()
    c.check(inherits == "Adwaita,hicolor", "index.theme Inherits=Adwaita,hicolor", f"got {inherits!r}")

    dirs_raw = parser.get("Icon Theme", "Directories", fallback="")
    dirs = [d.strip() for d in dirs_raw.split(",") if d.strip()]
    expected_dirs = [
        "48x48/apps", "48x48/places", "48x48/status",
        "64x64/apps", "64x64/places", "64x64/status",
        "128x128/apps", "128x128/places", "128x128/status",
        "256x256/apps", "256x256/places", "256x256/status",
        "symbolic/apps", "symbolic/status",
    ]
    c.check(dirs == expected_dirs, "index.theme lists exact 4-size PNG + symbolic Directories", f"got {dirs}")

    png_sizes = {"48x48": 48, "64x64": 64, "128x128": 128, "256x256": 256}
    for d in dirs:
        dpath = base / d
        if d.startswith("symbolic/"):
            svgs = sorted(dpath.glob("*.svg")) if dpath.is_dir() else []
            c.check(dpath.is_dir() and len(svgs) > 0, f"Symbolic dir exists with SVGs: {d}", f"count={len(svgs)}")
            bad_svgs = []
            oversize = []
            for svg in svgs:
                ok, err, _root, _text = validate_svg(svg)
                if not ok:
                    bad_svgs.append(f"{svg.name} ({err})")
                if svg.stat().st_size >= 4 * 1024:
                    oversize.append(f"{svg.name} ({svg.stat().st_size} B)")
            c.check(not bad_svgs, f"All SVGs valid XML/viewBox/colors in {d}", "; ".join(bad_svgs))
            c.check(not oversize, f"All SVGs < 4 KB in {d}", "; ".join(oversize))
            continue

        size_key = d.split("/", 1)[0]
        exp_dim = png_sizes.get(size_key)
        c.check(exp_dim is not None, f"Icon dir uses recognized PNG resolution: {d}")
        if exp_dim is None:
            continue
        pngs = sorted(dpath.glob("*.png")) if dpath.is_dir() else []
        c.check(dpath.is_dir() and len(pngs) > 0, f"Icon dir exists with PNGs: {d}", f"count={len(pngs)}")

        bad_pngs = []
        purple_pngs = []
        bad_corners = []
        for png in pngs:
            try:
                with Image.open(png) as img:
                    img.load()
                    if img.format != "PNG" or img.mode != "RGBA" or img.size != (exp_dim, exp_dim):
                        bad_pngs.append(f"{png.name} (fmt={img.format}, mode={img.mode}, size={img.size})")
                        continue
                    purp = count_banned_purple_pixels(img)
                    if purp != 0:
                        purple_pngs.append(f"{png.name} (purple_px={purp})")
                    alpha = np.asarray(img)[..., 3]
                    corners = (int(alpha[0, 0]), int(alpha[0, -1]), int(alpha[-1, 0]), int(alpha[-1, -1]))
                    if any(v != 0 for v in corners):
                        bad_corners.append(f"{png.name} (corners={corners})")
            except Exception as exc:
                bad_pngs.append(f"{png.name} ({exc})")

        c.check(not bad_pngs, f"All PNGs valid RGBA {exp_dim}x{exp_dim} in {d}", "; ".join(bad_pngs))
        c.check(not purple_pngs, f"All PNGs zero purple/magenta pixels in {d}", "; ".join(purple_pngs))
        c.check(not bad_corners, f"All PNGs 4 corners alpha == 0 in {d}", "; ".join(bad_corners))

    for sz_dir in ("48x48", "64x64", "128x128", "256x256"):
        apps_count = len(list((base / sz_dir / "apps").glob("*.png"))) if (base / sz_dir / "apps").is_dir() else 0
        places_count = len(list((base / sz_dir / "places").glob("*.png"))) if (base / sz_dir / "places").is_dir() else 0
        status_count = len(list((base / sz_dir / "status").glob("*.png"))) if (base / sz_dir / "status").is_dir() else 0
        c.check(apps_count >= 24, f"{sz_dir}/apps >= 24 PNG icons", f"count={apps_count}")
        c.check(places_count >= 8, f"{sz_dir}/places >= 8 PNG icons", f"count={places_count}")
        c.check(status_count >= 4, f"{sz_dir}/status >= 4 PNG icons", f"count={status_count}")

    sym_apps = len(list((base / "symbolic/apps").glob("*.svg"))) if (base / "symbolic/apps").is_dir() else 0
    sym_status = len(list((base / "symbolic/status").glob("*.svg"))) if (base / "symbolic/status").is_dir() else 0
    sym_total = sym_apps + sym_status
    c.check(sym_total >= 12, "symbolic/ >= 12 SVG icons", f"count={sym_total} (apps={sym_apps}, status={sym_status})")

    aliases = base / "aliases.tsv"
    c.check(aliases.exists(), "aliases.tsv exists")
    if aliases.exists():
        raw_aliases = aliases.read_bytes()
        c.check(b"\r\n" not in raw_aliases, "aliases.tsv uses LF (no CRLF)", "found CRLF")
        broken = []
        line_count = 0
        for lineno, raw in enumerate(raw_aliases.decode("utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                broken.append(f"L{lineno}: expected 3 tab columns, got {len(parts)}")
                continue
            subdir, _alias, target = parts
            if subdir in ("apps", "places", "status"):
                for sz_dir in ("48x48", "64x64", "128x128", "256x256"):
                    target_path = base / sz_dir / subdir / target
                    if not target_path.is_file():
                        broken.append(f"L{lineno}: missing {sz_dir}/{subdir}/{target}")
            else:
                target_path = base / subdir / target
                if not target_path.is_file():
                    broken.append(f"L{lineno}: missing {subdir}/{target}")
            line_count += 1
        c.check(line_count > 0 and not broken, f"aliases.tsv targets resolve ({line_count} entries)", "; ".join(broken))


def check_pngs(c: Checker) -> None:
    png_specs = [
        ("theme/wallpapers/daehan-najeon-dark-1920x1080.png", (1920, 1080), None, True, False),
        ("theme/wallpapers/daehan-najeon-dark-2560x1440.png", (2560, 1440), None, True, False),
        ("theme/wallpapers/daehan-najeon-gdm-blur-1920x1080.png", (1920, 1080), None, False, False),
        ("theme/wallpapers/daehan-najeon-gdm-blur.png", (1920, 1080), None, False, False),
        ("theme/wallpapers/daehan-najeon-dark-portrait-1080x1920.png", (1080, 1920), None, True, False),
        ("theme/wallpapers/daehan-najeon-dark-portrait-1440x2560.png", (1440, 2560), None, True, False),
        ("branding/png/daehan-logo-512.png", (512, 512), "RGBA", False, True),
        ("branding/png/daehan-logo-256.png", (256, 256), "RGBA", False, True),
        ("branding/png/daehan-logo-128.png", (128, 128), "RGBA", False, True),
        ("branding/png/daehan-logo-48.png", (48, 48), "RGBA", False, True),
        ("theme/plymouth/daehan-najeon/daehan-logo.png", (256, 256), "RGBA", False, True),
        ("theme/plymouth/daehan-najeon/watermark.png", (128, 128), "RGBA", False, True),
    ]
    for rel, expected_size, expected_mode, check_ding, check_corners in png_specs:
        p = ROOT / rel
        if not p.exists():
            c.check(False, f"PNG exists: {rel}", "file missing")
            continue
        try:
            with Image.open(p) as img:
                img.load()
                fmt_ok = img.format == "PNG"
                size_ok = img.size == expected_size
                mode_ok = (expected_mode is None) or (img.mode == expected_mode)
                c.check(
                    fmt_ok and size_ok and mode_ok,
                    f"PNG valid ({expected_size[0]}x{expected_size[1]}{' ' + expected_mode if expected_mode else ''}): {rel}",
                    f"format={img.format}, size={img.size}, mode={img.mode}",
                )
                purp_px = count_banned_purple_pixels(img)
                c.check(purp_px == 0, f"PNG zero purple/magenta pixels: {rel}", f"purple_px={purp_px}")

                if check_corners:
                    alpha = np.asarray(img.convert("RGBA"))[..., 3]
                    corners = (int(alpha[0, 0]), int(alpha[0, -1]), int(alpha[-1, 0]), int(alpha[-1, -1]))
                    c.check(all(v == 0 for v in corners), f"PNG 4 corners alpha == 0: {rel}", f"corners={corners}")

                if check_ding:
                    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
                    h, w, _ = arr.shape
                    roi = arr[int(h * 0.60):, int(w * 0.88):, :]
                    lum = 0.2126 * roi[:, :, 0] + 0.7152 * roi[:, :, 1] + 0.0722 * roi[:, :, 2]
                    max_lum = float(np.max(lum))
                    c.check(
                        max_lum <= 75.0,
                        f"DING zone (x>88%, y>60%) max lum <= 75: {rel}",
                        f"max_lum={max_lum:.2f}",
                    )
        except Exception as exc:
            c.check(False, f"PNG readable: {rel}", str(exc))


def check_css_and_contrast(c: Checker) -> None:
    css_files = [
        "theme/gtk-4.0/gtk.css",
        "theme/gtk-3.0/gtk.css",
        "theme/gnome-shell/gnome-shell.css",
        "theme/gdm3/daehan-gdm3.css",
        "theme/preview/preview.css",
    ]
    for rel in css_files:
        p = ROOT / rel
        if not p.exists():
            if rel == "theme/preview/preview.css":
                continue
            c.check(False, f"CSS exists: {rel}", "file missing")
            continue
        text = p.read_text(encoding="utf-8")
        stripped = CSS_COMMENT_RE.sub("", text)
        depth = 0
        min_depth = 0
        for ch in stripped:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                min_depth = min(min_depth, depth)
        c.check(depth == 0 and min_depth == 0, f"CSS balanced braces: {rel}", f"final_depth={depth}, min_depth={min_depth}")
        banned = find_banned_colors(text)
        c.check(not banned, f"CSS zero banned purple/magenta colors: {rel}", str(banned))

    gtk4 = ROOT / "theme/gtk-4.0/gtk.css"
    if gtk4.exists():
        t = gtk4.read_text(encoding="utf-8")
        c.check(bool(re.search(r"@define-color\s+window_bg_color\b", t)), "gtk-4.0 defines window_bg_color")
        c.check(bool(re.search(r"@define-color\s+sidebar_bg_color\b", t)), "gtk-4.0 defines sidebar_bg_color")
        c.check(bool(re.search(r"@define-color\s+secondary_sidebar_bg_color\b", t)), "gtk-4.0 defines secondary_sidebar_bg_color")
        c.check(bool(re.search(r"@define-color\s+accent_fg_color\s+#0[bB]0[eE]11\s*;", t)), "gtk-4.0 defines accent_fg_color #0B0E11")
        c.check(bool(re.search(r"@define-color\s+error_color\s+#[eE]26[dD]67\s*;", t)), "gtk-4.0 defines error_color #E26D67")
        c.check("#4a5d6e" in t.lower(), "gtk-4.0 uses #4A5D6E interactive border")

    pairs = [
        ("#E6F2EE", "#0B0E11"),
        ("#E6F2EE", "#10151B"),
        ("#E6F2EE", "#151C24"),
        ("#E6F2EE", "#1B2430"),
        ("#93A3B1", "#10151B"),
        ("#9AB0AC", "#13181E"),
        ("#0B0E11", "#3EC9B0"),
        ("#0B0E11", "#C9B27C"),
        ("#E26D67", "#13181E"),
    ]
    for fg, bg in pairs:
        ratio = contrast_ratio(fg, bg)
        c.check(ratio >= 4.5, f"WCAG 2.2 AA contrast >= 4.5:1 ({fg} on {bg})", f"{ratio:.2f}:1")

    # Couture Ottchil & Optical Nacre tokens (DESIGN.md section 1); body ink must reach AAA.
    couture_pairs = [
        ("#EFF6F4", "#080B0E", 7.0),
        ("#EFF6F4", "#10161D", 7.0),
        ("#EFF6F4", "#17202A", 7.0),
        ("#EFF6F4", "#1F2B38", 7.0),
        ("#9BAAB8", "#10161D", 4.5),
        ("#9BAAB8", "#17202A", 4.5),
        ("#9BAAB8", "#1F2B38", 4.5),
        ("#080B0E", "#4FD1BE", 7.0),
        ("#080B0E", "#D8C292", 7.0),
        ("#4FD1BE", "#17202A", 4.5),
        ("#D8C292", "#17202A", 4.5),
        ("#E6BE6A", "#17202A", 4.5),
        ("#E26D67", "#17202A", 4.5),
        ("#7D8F9D", "#10161D", 4.5),
    ]
    for fg, bg, floor in couture_pairs:
        ratio = contrast_ratio(fg, bg)
        c.check(ratio >= floor, f"Couture contrast >= {floor:.1f}:1 ({fg} on {bg})", f"{ratio:.2f}:1")


def check_plymouth_and_scripts(c: Checker) -> None:
    sh_files = [
        "theme/install.sh",
        "theme/uninstall.sh",
        "theme/gdm3/apply_gdm3.sh",
        "theme/gdm3/restore_gdm3.sh",
    ]
    bash_path = shutil.which("bash")
    for rel in sh_files:
        p = ROOT / rel
        if not p.exists():
            c.check(False, f"Shell script exists: {rel}", "file missing")
            continue
        raw = p.read_bytes()
        c.check(b"\r\n" not in raw, f"Shell script uses LF (no CRLF): {rel}", "found CRLF")
        text = raw.decode("utf-8")
        c.check("set -euo pipefail" in text, f"Shell script has 'set -euo pipefail': {rel}")
        has_gtk_theme_hack = any(
            re.search(r"\bexport\s+GTK_THEME\b", line)
            for line in text.splitlines()
            if not line.lstrip().startswith("#")
        )
        c.check(not has_gtk_theme_hack, f"Shell script has zero 'export GTK_THEME' hacks: {rel}")
        if rel == "theme/install.sh":
            c.check("--portrait" in text, "theme/install.sh supports --portrait flag")
            c.check("daehan-najeon-portrait.xml" in text, "theme/install.sh writes daehan-najeon-portrait.xml")
        if bash_path:
            proc = subprocess.run([bash_path, "-n"], input=raw, capture_output=True)
            c.check(proc.returncode == 0, f"bash -n syntax check: {rel}", proc.stderr.decode("utf-8", errors="replace").strip())
        else:
            c.note(f"bash not on PATH; skipped bash -n for {rel}")

    ply = ROOT / "theme/plymouth/daehan-najeon/daehan-najeon.plymouth"
    ply_script = ROOT / "theme/plymouth/daehan-najeon/daehan-najeon.script"
    c.check(ply.exists(), "daehan-najeon.plymouth exists")
    c.check(ply_script.exists(), "daehan-najeon.script exists")
    if ply.exists():
        c.check("daehan-najeon.script" in ply.read_text(encoding="utf-8"), "daehan-najeon.plymouth references daehan-najeon.script")
    if ply_script.exists():
        c.check("daehan-logo.png" in ply_script.read_text(encoding="utf-8"), "daehan-najeon.script references daehan-logo.png")


def check_preview_html(c: Checker) -> None:
    html = ROOT / "theme/preview/index.html"
    c.check(html.exists(), "Preview HTML exists: theme/preview/index.html")
    if not html.exists():
        return
    text = html.read_text(encoding="utf-8")
    banned = find_banned_colors(text)
    c.check(not banned, "Preview HTML zero banned purple/magenta colors", str(banned))
    srcs = SRC_ATTR_RE.findall(text)
    rel_srcs = [s for s in srcs if not s.startswith(("http://", "https://", "data:", "//"))]
    c.check(len(rel_srcs) > 0, "Preview HTML references relative src assets", f"count={len(rel_srcs)}")
    missing = []
    for s in rel_srcs:
        clean = s.split("?", 1)[0].split("#", 1)[0]
        target = (html.parent / clean).resolve()
        if not target.is_file():
            missing.append(s)
    c.check(not missing, f"All {len(rel_srcs)} relative src paths in preview/index.html exist", ", ".join(missing))

    # The showcase must present the whole icon pack, so a new icon cannot ship unseen.
    icon_base = ROOT / "theme/icons/Daehan-Najeon"
    referenced = {(html.parent / s.split("?", 1)[0].split("#", 1)[0]).resolve() for s in rel_srcs}
    all_icons = sorted(icon_base.rglob("*.svg"))
    unseen = [str(p.relative_to(icon_base)) for p in all_icons if p.resolve() not in referenced]
    c.check(
        len(all_icons) > 0 and not unseen,
        f"Preview HTML shows every icon in Daehan-Najeon ({len(all_icons)} SVGs)",
        ", ".join(unseen),
    )

    for i, block in enumerate(STYLE_BLOCK_RE.findall(text), start=1):
        stripped = CSS_COMMENT_RE.sub("", block)
        depth = 0
        min_depth = 0
        for ch in stripped:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                min_depth = min(min_depth, depth)
        c.check(depth == 0 and min_depth == 0, f"Preview HTML inline <style> #{i} balanced braces", f"final_depth={depth}, min_depth={min_depth}")


TERMINAL_FIELDS = ("background", "foreground", "cursor", "cursor_text", "selection_bg", "selection_fg")
ANSI_NAMES = ("black", "red", "green", "yellow", "blue", "magenta", "cyan", "white")


def _hex6(value: object) -> str:
    """Return the first #RRGGBB in value, upper-cased, or '' when there is none."""
    m = HEX6_RE.search(str(value))
    return m.group(0).upper() if m else ""


def _new_profile() -> Dict[str, object]:
    return {"palette": {}}


def parse_ghostty(text: str) -> Dict[str, object]:
    keymap = {
        "background": "background", "foreground": "foreground",
        "cursor-color": "cursor", "cursor-text": "cursor_text",
        "selection-background": "selection_bg", "selection-foreground": "selection_fg",
    }
    prof = _new_profile()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key == "palette":
            slot, _, color = val.partition("=")
            if slot.strip().isdigit() and _hex6(color):
                prof["palette"][int(slot.strip())] = _hex6(color)
        elif key in keymap and _hex6(val):
            prof[keymap[key]] = _hex6(val)
    return prof


def parse_kitty(text: str) -> Dict[str, object]:
    keymap = {
        "background": "background", "foreground": "foreground",
        "cursor": "cursor", "cursor_text_color": "cursor_text",
        "selection_background": "selection_bg", "selection_foreground": "selection_fg",
    }
    prof = _new_profile()
    for raw in text.splitlines():
        parts = raw.strip().split(None, 1)
        if len(parts) != 2 or parts[0].startswith("#"):
            continue
        key, val = parts
        slot = re.fullmatch(r"color(\d+)", key)
        if slot and _hex6(val):
            prof["palette"][int(slot.group(1))] = _hex6(val)
        elif key in keymap and _hex6(val):
            prof[keymap[key]] = _hex6(val)
    return prof


def parse_alacritty(text: str) -> Dict[str, object]:
    colors = tomllib.loads(text).get("colors", {})
    prof = _new_profile()
    sources = {
        "background": ("primary", "background"), "foreground": ("primary", "foreground"),
        "cursor": ("cursor", "cursor"), "cursor_text": ("cursor", "text"),
        "selection_bg": ("selection", "background"), "selection_fg": ("selection", "text"),
    }
    for field, (table, key) in sources.items():
        color = _hex6(colors.get(table, {}).get(key, ""))
        if color:
            prof[field] = color
    for offset, table in ((0, "normal"), (8, "bright")):
        for i, name in enumerate(ANSI_NAMES):
            color = _hex6(colors.get(table, {}).get(name, ""))
            if color:
                prof["palette"][offset + i] = color
    return prof


def parse_gnome_terminal(text: str) -> Dict[str, object]:
    varmap = {
        "BG_COLOR": "background", "FG_COLOR": "foreground",
        "CURSOR_BG": "cursor", "CURSOR_FG": "cursor_text",
        "HIGHLIGHT_BG": "selection_bg", "HIGHLIGHT_FG": "selection_fg",
    }
    prof = _new_profile()
    for var, field in varmap.items():
        m = re.search(rf"^{var}=(.+)$", text, re.MULTILINE)
        if m and _hex6(m.group(1)):
            prof[field] = _hex6(m.group(1))
    m = re.search(r"^PALETTE=(.+)$", text, re.MULTILINE)
    if m:
        for i, color in enumerate(HEX6_RE.findall(m.group(1))):
            prof["palette"][i] = color.upper()
    return prof


def hue_degrees(hex_str: str) -> float:
    r, g, b = hex_to_rgb(hex_str)
    return colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)[0] * 360.0


def check_terminal_profiles(c: Checker) -> None:
    profiles = [
        ("Ghostty", "theme/terminal/daehan-couture.ghostty", parse_ghostty),
        ("Kitty", "theme/terminal/daehan-couture.kitty.conf", parse_kitty),
        ("Alacritty", "theme/terminal/daehan-couture.alacritty.toml", parse_alacritty),
        ("GNOME Terminal", "theme/terminal/apply_gnome_terminal.sh", parse_gnome_terminal),
    ]
    parsed: List[Tuple[str, Dict[str, object]]] = []
    for name, rel, parser in profiles:
        p = ROOT / rel
        if not c.check(p.is_file(), f"Terminal profile exists: {rel}", "file missing"):
            continue
        text = p.read_text(encoding="utf-8")
        banned = find_banned_colors(text)
        c.check(not banned, f"Terminal profile zero banned purple/magenta colors: {rel}", str(banned))
        try:
            prof = parser(text)
        except (tomllib.TOMLDecodeError, ValueError) as exc:
            c.check(False, f"Terminal profile parses: {rel}", str(exc))
            continue

        palette: Dict[int, str] = prof["palette"]  # type: ignore[assignment]
        missing_fields = [f for f in TERMINAL_FIELDS if f not in prof]
        missing_slots = [i for i in range(16) if i not in palette]
        complete = not missing_fields and not missing_slots and len(palette) == 16
        c.check(
            complete,
            f"{name} defines background/foreground/cursor/selection + ANSI 0..15",
            f"missing fields={missing_fields}, missing slots={missing_slots}, slots={sorted(palette)}",
        )
        if not complete:
            continue
        parsed.append((name, prof))

        bg = str(prof["background"])
        fg_ratio = contrast_ratio(str(prof["foreground"]), bg)
        c.check(fg_ratio >= 7.0, f"{name} foreground on background >= 7.0:1 (AAA)", f"{fg_ratio:.2f}:1")

        ansi = {i: contrast_ratio(palette[i], bg) for i in range(1, 16)}
        low = {i: round(r, 2) for i, r in ansi.items() if r < 4.8}
        worst = min(ansi, key=ansi.get)
        c.check(
            not low,
            f"{name} ANSI 1..15 on background >= 4.8:1 (min slot {worst} = {ansi[worst]:.2f}:1)",
            f"below floor: {low}",
        )

        cursor_ratio = contrast_ratio(str(prof["cursor"]), bg)
        c.check(cursor_ratio >= 3.0, f"{name} cursor on background >= 3.0:1", f"{cursor_ratio:.2f}:1")
        ctext_ratio = contrast_ratio(str(prof["cursor_text"]), str(prof["cursor"]))
        c.check(ctext_ratio >= 4.5, f"{name} cursor text on cursor >= 4.5:1", f"{ctext_ratio:.2f}:1")
        sel_ratio = contrast_ratio(str(prof["selection_fg"]), str(prof["selection_bg"]))
        c.check(sel_ratio >= 4.5, f"{name} selection text on selection >= 4.5:1", f"{sel_ratio:.2f}:1")

        # ANSI magenta slots must be the warm Dancheong Coral / Rose Gold, never a purple.
        hues = {i: hue_degrees(palette[i]) for i in (5, 13)}
        c.check(
            all(h < 25.0 for h in hues.values()),
            f"{name} ANSI magenta slots 5/13 are warm coral (hue < 25 deg)",
            ", ".join(f"slot {i}={palette[i]} hue={h:.1f}" for i, h in hues.items()),
        )

    c.check(len(parsed) == len(profiles), "All 4 terminal profiles parsed completely", f"parsed={[n for n, _ in parsed]}")
    if len(parsed) >= 2:
        ref_name, ref = parsed[0]
        for name, prof in parsed[1:]:
            diffs = [f for f in TERMINAL_FIELDS if prof[f] != ref[f]]
            diffs += [f"ansi{i}" for i in range(16) if prof["palette"][i] != ref["palette"][i]]  # type: ignore[index]
            c.check(not diffs, f"{name} palette identical to {ref_name}", ", ".join(diffs))

    gnome_sh = ROOT / "theme/terminal/apply_gnome_terminal.sh"
    if gnome_sh.is_file():
        rel = "theme/terminal/apply_gnome_terminal.sh"
        raw = gnome_sh.read_bytes()
        text = raw.decode("utf-8")
        c.check(b"\r\n" not in raw, f"Shell script uses LF (no CRLF): {rel}", "found CRLF")
        c.check("set -euo pipefail" in text, f"Shell script has 'set -euo pipefail': {rel}")
        c.check("--dry-run" in text, f"Shell script supports --dry-run: {rel}")
        bash_path = shutil.which("bash")
        if bash_path:
            proc = subprocess.run([bash_path, "-n"], input=raw, capture_output=True)
            c.check(proc.returncode == 0, f"bash -n syntax check: {rel}", proc.stderr.decode("utf-8", errors="replace").strip())
        else:
            c.note(f"bash not on PATH; skipped bash -n for {rel}")


def main() -> int:
    c = Checker()
    check_brand_svgs(c)
    check_icon_theme(c)
    check_pngs(c)
    check_css_and_contrast(c)
    check_plymouth_and_scripts(c)
    check_preview_html(c)
    check_terminal_profiles(c)

    print("=== DAEHAN-Najeon Theme Verification ===")
    print(f"Passed: {len(c.passed)} | Failed: {len(c.failed)}")
    for n in c.notes:
        print(f"[NOTE] {n}")
    if c.failed:
        print("\nFAILURES:")
        for f in c.failed:
            print(f"  [FAIL] {f}")
        return 1
    print("ALL CHECKS PASSED (0 failures).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
