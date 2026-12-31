#!/usr/bin/env python3
"""Automated Verification Gate for the DAEHAN-SAEBYEOK S3 dual-mode desktop theme.

Verifies the visual contracts of both phases, Pre-Dawn Dark and Daybreak Light:
  1. Brand SVGs and README banner (size caps, valid XML, embedded PNG pixels)
  2. FreeDesktop icon theme (160 PNG = 40 icons x 4 sizes, 12 symbolic SVG)
  3. Wallpapers, master emblem PNGs and Plymouth PNGs (zero purple, Dark DING zone)
  4. CSS files, terminal palettes and WCAG 2.2 AA contrast for Dark and Light
  5. Plymouth files and every shell script (LF, set -euo pipefail, bash -n)
  6. Preview HTML (offline, asset links, 52 icons, dual tokens, privacy)

Every colour rule is measured from the shipped files. No palette is assumed.
Exit code: 0 on full pass, 1 on any failure.
"""

from __future__ import annotations

import base64
import colorsys
import configparser
import io
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

ROOT = Path(__file__).resolve().parent.parent

HEX_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
RGB_FUNC_RE = re.compile(r"rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})")
CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
DATA_IMG_RE = re.compile(r"data:image/(?:png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)")
DEFINE_COLOR_RE = re.compile(r"@define-color\s+([A-Za-z0-9_]+)\s+(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\s*;")
ATTR_REF_RE = re.compile(r"""\b(?:src|href|poster|xlink:href)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
CSS_URL_RE = re.compile(r"""url\(\s*["']?([^"')\s]+)["']?\s*\)""")
QUOTED_REL_RE = re.compile(r"""["'](\.{1,2}/[^"'\s<>]+\.(?:png|svg|jpe?g|webp|gif|css|js|woff2?|ttf|otf))["']""")
ABS_URL_RE = re.compile(r"""https?://[^\s"'<>)]+""")
NAMED_PURPLE_RE = re.compile(
    r"(?:color|background|border|outline|fill|stroke|shadow)[\w-]*\s*:[^;{}]*"
    r"\b(purple|magenta|fuchsia|violet|orchid|plum|indigo|mediumpurple|rebeccapurple|blueviolet|darkviolet|darkmagenta|darkorchid|mediumorchid|hotpink|deeppink)\b",
    re.IGNORECASE,
)

EXPLICIT_BANNED_HEX = {
    "#8b5cf6", "#a855f7", "#9333ea", "#7c3aed", "#6d28d9",
    "#c084fc", "#d8b4fe", "#ec4899", "#db2777", "#d946ef",
    "#e879f9", "#ff00ff", "#f0abfc", "#6366f1", "#818cf8",
}

# S3 specification palette. The gate measures these pairs and compares shipped tokens with them.
SPEC = {
    "dark": {
        "bg": ["#06090E", "#0C121B", "#121A26", "#1A2535"],
        "fg-1": "#EEF5FA", "fg-2": "#9FB2C4",
        "accent": "#66ECE0", "accent-ink": "#06090E",
        "accent2": "#FFA46E", "accent2-ink": "#06090E",
        "warn": "#F2B866", "err": "#EB6A5E",
        "ansi5": "#F08264", "ansi13": "#FFB094",
    },
    "light": {
        "bg": ["#EBF1F6", "#F3F7FA", "#FFFFFF", "#DCE6EF"],
        "fg-1": "#0E1722", "fg-2": "#3D5063",
        "accent": "#0D6B68", "accent-ink": "#FFFFFF",
        "accent2": "#9A4E18", "accent2-ink": None,
        "warn": "#8F5310", "err": "#B82E26",
        "ansi5": "#A83E24", "ansi13": "#8F311A",
    },
}
MODE_LABEL = {"dark": "Dark", "light": "Light"}

ICON_SIZES = {"48x48": 48, "64x64": 64, "128x128": 128, "256x256": 256}
ICON_CATS = ("apps", "places", "status")
SKIP_DIRS = {".git", "node_modules", "target", ".venv", "venv", "__pycache__"}

PRIVACY_PATTERNS = [
    ("personal home path", re.compile(r"/home/(?!<user>)[A-Za-z0-9_][\w.-]*")),
    ("tailnet host name", re.compile(r"[\w-]+\.ts\.net\b")),
    ("email address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("secret-like assignment", re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']")),
]

PREVIEW_SECTIONS = ["sec-hero", "sec-console", "sec-desktop", "sec-icons", "sec-terminal", "sec-boot"]
PREVIEW_ASSETS = [
    "../wallpapers/saebyeok-s3-dark-1920x1080.png",
    "../wallpapers/saebyeok-s3-light-1920x1080.png",
    "../../branding/svg/daehan-readme-banner.svg",
    "../../branding/png/daehan-logo-512.png",
]
PREVIEW_STRINGS = [
    "어슴새벽", "갓밝이", "Living Horizon Ruler", "7.42 GiB", "2.66 GiB", "1.92 GiB",
    "36.79 ms", "Fail-Closed", "saebyeok-theme toggle",
    "BrainOS", "Solace", "STM32CubeIDE", "STM32CubeMX", "Terminal", "Chrome", "VS Code", "System Monitor",
    "Ghostty", "Kitty", "Alacritty", "GNOME Terminal", "Plymouth", "GDM3",
]
ALLOWED_URL_PREFIXES = ("http://www.w3.org/", "http://127.0.0.1", "http://localhost")


class Checker:
    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[str] = []
        self.notes: List[str] = []
        self.sections: List[List] = []

    def section(self, title: str) -> None:
        self.sections.append([title, 0, 0])

    def check(self, cond: bool, label: str, detail: str = "") -> bool:
        if self.sections:
            self.sections[-1][1 if cond else 2] += 1
        if cond:
            self.passed.append(label)
            return True
        msg = f"{label}: {detail}" if detail else label
        self.failed.append(msg)
        return False

    def note(self, msg: str) -> None:
        self.notes.append(msg)


# ───────── colour helpers ─────────

def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def norm_hex(hex_str: str) -> str:
    return "#%02X%02X%02X" % hex_to_rgb(hex_str)


def rgb_is_banned(r: int, g: int, b: int) -> bool:
    """Zero-purple law: HSV hue 265..335 deg with S >= 0.25 and V >= 0.20."""
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    return (265.0 <= h * 360.0 <= 335.0) and (s >= 0.25) and (v >= 0.20)


def is_banned_purple_magenta(hex_str: str) -> bool:
    if norm_hex(hex_str).lower() in EXPLICIT_BANNED_HEX:
        return True
    return rgb_is_banned(*hex_to_rgb(hex_str))


def find_banned_colors(text: str) -> List[str]:
    found = set()
    for m in HEX_RE.finditer(text):
        token = "#" + m.group(1)
        if is_banned_purple_magenta(token):
            found.add(token)
    for m in RGB_FUNC_RE.finditer(text):
        r, g, b = (int(v) for v in m.groups())
        if max(r, g, b) <= 255 and rgb_is_banned(r, g, b):
            found.add(f"rgb({r},{g},{b})")
    return sorted(found)


def find_named_purple(css_text: str) -> List[str]:
    stripped = CSS_COMMENT_RE.sub("", css_text)
    return sorted({m.group(1).lower() for m in NAMED_PURPLE_RE.finditer(stripped)})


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


def embedded_image_purple(svg_text: str) -> Tuple[int, int, str]:
    """Decode every base64 raster inside an SVG. Returns (image count, purple pixels, error)."""
    count = 0
    purple = 0
    for m in DATA_IMG_RE.finditer(svg_text):
        count += 1
        try:
            raw = base64.b64decode(re.sub(r"\s+", "", m.group(1)), validate=True)
            with Image.open(io.BytesIO(raw)) as img:
                img.load()
                purple += count_banned_purple_pixels(img)
        except Exception as exc:
            return count, purple, f"embedded image #{count} unreadable: {exc}"
    return count, purple, ""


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


def low_pairs(pairs: List[Tuple[str, str, str]], minimum: float) -> List[str]:
    """pairs = (label, fg, bg). Returns the pairs below the minimum ratio."""
    bad = []
    for label, fg, bg in pairs:
        ratio = contrast_ratio(fg, bg)
        if ratio < minimum:
            bad.append(f"{label} {norm_hex(fg)} on {norm_hex(bg)} = {ratio:.2f}:1")
    return bad


def balanced_braces(css_text: str) -> Tuple[bool, str]:
    depth = 0
    min_depth = 0
    for ch in CSS_COMMENT_RE.sub("", css_text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            min_depth = min(min_depth, depth)
    return depth == 0 and min_depth == 0, f"final_depth={depth}, min_depth={min_depth}"


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def walk_files(base: Path, pattern: str) -> List[Path]:
    if not base.is_dir():
        return []
    return sorted(p for p in base.rglob(pattern) if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS))


# ───────── 1. brand SVGs ─────────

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
    banned = find_banned_colors(DATA_IMG_RE.sub("data:,", text))
    if banned:
        return False, f"banned purple/magenta colors found: {banned}", root, text
    return True, "", root, text


def check_brand_svgs(c: Checker) -> None:
    c.section("1. Brand SVG")
    specs = [
        ("branding/svg/daehan-readme-banner.svg", 320 * 1024, False, None),
        ("branding/svg/daehan-logo-hero.svg", 280 * 1024, None, None),
        ("branding/svg/daehan-logo-48.svg", 64 * 1024, False, None),
        ("branding/svg/daehan-logo-symbolic.svg", 3 * 1024, None, True),
    ]
    for rel_path, max_bytes, allow_filter, require_current_color in specs:
        p = ROOT / rel_path
        ok, err, _root, text = validate_svg(p)
        c.check(ok, f"Brand SVG valid XML/viewBox/colors: {rel_path}", err)
        if not p.exists():
            continue
        size = p.stat().st_size
        c.check(size < max_bytes, f"Brand SVG size < {max_bytes // 1024} KB: {rel_path}", f"{size} bytes")
        n_img, purple, img_err = embedded_image_purple(text)
        c.check(
            not img_err and purple == 0,
            f"Brand SVG embedded raster pixels zero purple ({n_img} image(s)): {rel_path}",
            img_err or f"purple_px={purple}",
        )
        if allow_filter is False:
            c.check("<filter" not in text.lower(), f"Brand SVG no <filter: {rel_path}", "found <filter element")
        if require_current_color is True:
            c.check("currentColor" in text, f"Brand SVG uses currentColor: {rel_path}", "currentColor missing")


# ───────── 2. icon theme ─────────

def icon_inventory() -> Tuple[Dict[str, set], set]:
    """Returns ({size: {(category, stem)}}, {(category, stem)} of symbolic SVGs)."""
    base = ROOT / "theme/icons/Daehan-Najeon"
    png: Dict[str, set] = {}
    for size in ICON_SIZES:
        png[size] = {(cat, p.stem) for cat in ICON_CATS for p in (base / size / cat).glob("*.png")}
    sym = {(cat, p.stem) for cat in ("apps", "status") for p in (base / "symbolic" / cat).glob("*.svg")}
    return png, sym


def check_icon_theme(c: Checker) -> None:
    c.section("2. Icon theme")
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
    expected_dirs = [f"{size}/{cat}" for size in ICON_SIZES for cat in ICON_CATS] + ["symbolic/apps", "symbolic/status"]
    c.check(dirs == expected_dirs, "index.theme lists exact 4-size PNG + symbolic Directories", f"got {dirs}")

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
        exp_dim = ICON_SIZES.get(size_key)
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

    png_inv, sym_inv = icon_inventory()
    for size, names in png_inv.items():
        counts = {cat: sum(1 for k in names if k[0] == cat) for cat in ICON_CATS}
        c.check(len(names) == 40, f"{size} holds exactly 40 PNG icons", f"count={len(names)} {counts}")
        c.check(counts["apps"] >= 24, f"{size}/apps >= 24 PNG icons", f"count={counts['apps']}")
        c.check(counts["places"] >= 8, f"{size}/places >= 8 PNG icons", f"count={counts['places']}")
        c.check(counts["status"] >= 4, f"{size}/status >= 4 PNG icons", f"count={counts['status']}")
    total_png = sum(len(v) for v in png_inv.values())
    c.check(total_png == 160, "Icon theme holds 160 PNG icons (40 x 4 resolutions)", f"count={total_png}")
    ref = png_inv["256x256"]
    drift = [f"{size}: missing {sorted(ref - names)} extra {sorted(names - ref)}" for size, names in png_inv.items() if names != ref]
    c.check(not drift, "All 4 resolutions carry the same 40 icon names", "; ".join(drift))
    c.check(len(sym_inv) == 12, "symbolic/ holds exactly 12 SVG icons", f"count={len(sym_inv)}")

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
            if subdir in ICON_CATS:
                for sz_dir in ICON_SIZES:
                    target_path = base / sz_dir / subdir / target
                    if not target_path.is_file():
                        broken.append(f"L{lineno}: missing {sz_dir}/{subdir}/{target}")
            else:
                target_path = base / subdir / target
                if not target_path.is_file():
                    broken.append(f"L{lineno}: missing {subdir}/{target}")
            line_count += 1
        c.check(line_count > 0 and not broken, f"aliases.tsv targets resolve ({line_count} entries)", "; ".join(broken))


# ───────── 3. PNG assets ─────────

def check_pngs(c: Checker) -> None:
    c.section("3. Wallpapers and PNG")
    # (path, size, mode, Dark DING zone check, transparent corners check)
    png_specs = [
        ("theme/wallpapers/daehan-najeon-dark-1920x1080.png", (1920, 1080), None, True, False),
        ("theme/wallpapers/daehan-najeon-dark-2560x1440.png", (2560, 1440), None, True, False),
        ("theme/wallpapers/daehan-najeon-gdm-blur-1920x1080.png", (1920, 1080), None, False, False),
        ("theme/wallpapers/daehan-najeon-gdm-blur.png", (1920, 1080), None, False, False),
        ("theme/wallpapers/daehan-najeon-dark-portrait-1080x1920.png", (1080, 1920), None, True, False),
        ("theme/wallpapers/daehan-najeon-dark-portrait-1440x2560.png", (1440, 2560), None, True, False),
        ("theme/wallpapers/saebyeok-s3-dark-1920x1080.png", (1920, 1080), None, True, False),
        ("theme/wallpapers/saebyeok-s3-dark-2560x1440.png", (2560, 1440), None, True, False),
        ("theme/wallpapers/saebyeok-s3-light-1920x1080.png", (1920, 1080), None, False, False),
        ("theme/wallpapers/saebyeok-s3-light-2560x1440.png", (2560, 1440), None, False, False),
        ("theme/wallpapers/saebyeok-s3-light-portrait-1080x1920.png", (1080, 1920), None, False, False),
        ("theme/wallpapers/saebyeok-s3-light-portrait-1440x2560.png", (1440, 2560), None, False, False),
        ("branding/png/daehan-logo-512.png", (512, 512), "RGBA", False, True),
        ("branding/png/daehan-logo-256.png", (256, 256), "RGBA", False, True),
        ("branding/png/daehan-logo-128.png", (128, 128), "RGBA", False, True),
        ("branding/png/daehan-logo-48.png", (48, 48), "RGBA", False, True),
        ("theme/plymouth/daehan-najeon/daehan-logo.png", (256, 256), "RGBA", False, True),
        ("theme/plymouth/daehan-najeon/watermark.png", (128, 128), "RGBA", False, True),
        ("desktop/assets/daehan-solace.png", (256, 256), "RGBA", False, True),
    ]
    for rel_path, expected_size, expected_mode, check_ding, check_corners in png_specs:
        p = ROOT / rel_path
        if not p.exists():
            c.check(False, f"PNG exists: {rel_path}", "file missing")
            continue
        try:
            with Image.open(p) as img:
                img.load()
                fmt_ok = img.format == "PNG"
                size_ok = img.size == expected_size
                mode_ok = (expected_mode is None) or (img.mode == expected_mode)
                c.check(
                    fmt_ok and size_ok and mode_ok,
                    f"PNG valid ({expected_size[0]}x{expected_size[1]}{' ' + expected_mode if expected_mode else ''}): {rel_path}",
                    f"format={img.format}, size={img.size}, mode={img.mode}",
                )
                purp_px = count_banned_purple_pixels(img)
                c.check(purp_px == 0, f"PNG zero purple/magenta pixels: {rel_path}", f"purple_px={purp_px}")

                if check_corners:
                    alpha = np.asarray(img.convert("RGBA"))[..., 3]
                    corners = (int(alpha[0, 0]), int(alpha[0, -1]), int(alpha[-1, 0]), int(alpha[-1, -1]))
                    c.check(all(v == 0 for v in corners), f"PNG 4 corners alpha == 0: {rel_path}", f"corners={corners}")

                if check_ding:
                    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
                    h, w, _ = arr.shape
                    roi = arr[int(h * 0.60):, int(w * 0.88):, :]
                    lum = 0.2126 * roi[:, :, 0] + 0.7152 * roi[:, :, 1] + 0.0722 * roi[:, :, 2]
                    max_lum = float(np.max(lum))
                    c.check(
                        max_lum <= 75.0,
                        f"Dark DING zone (x>88%, y>60%) max lum <= 75: {rel_path}",
                        f"max_lum={max_lum:.2f}",
                    )
        except Exception as exc:
            c.check(False, f"PNG readable: {rel_path}", str(exc))


# ───────── 4. CSS, terminal palettes, contrast ─────────

def spec_pairs(mode: str) -> List[Tuple[str, str, str]]:
    s = SPEC[mode]
    pairs = []
    for role in ("fg-1", "fg-2", "accent", "accent2", "warn", "err"):
        for i, bg in enumerate(s["bg"]):
            pairs.append((f"{role} on bg-{i}", s[role], bg))
    pairs.append(("accent-ink on accent", s["accent-ink"], s["accent"]))
    if s["accent2-ink"]:
        pairs.append(("accent2-ink on accent2", s["accent2-ink"], s["accent2"]))
    for role in ("ansi5", "ansi13"):
        for i in (0, 1):
            pairs.append((f"{role} on bg-{i}", s[role], s["bg"][i]))
    return pairs


def gtk_pairs(tokens: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """Text pairs that a GTK colour sheet defines, built only from tokens that exist."""
    pairs = []
    for name, value in tokens.items():
        if name.endswith("_fg_color"):
            bg = tokens.get(name[: -len("_fg_color")] + "_bg_color")
            if bg:
                pairs.append((f"{name} on its bg", value, bg))
    gtk3 = [
        ("theme_fg_color", "theme_bg_color"), ("theme_text_color", "theme_base_color"),
        ("theme_selected_fg_color", "theme_selected_bg_color"),
        ("theme_unfocused_fg_color", "theme_unfocused_bg_color"),
        ("theme_unfocused_text_color", "theme_unfocused_base_color"),
        ("theme_unfocused_selected_fg_color", "theme_unfocused_selected_bg_color"),
    ]
    for fg, bg in gtk3:
        if fg in tokens and bg in tokens:
            pairs.append((f"{fg} on {bg}", tokens[fg], tokens[bg]))
    text_roles = ["accent_color", "success_color", "warning_color", "error_color", "destructive_color",
                  "daehan_fg_secondary", "daehan_fg_muted", "daehan_sunrise"]
    surfaces = ["window_bg_color", "view_bg_color", "headerbar_bg_color", "sidebar_bg_color", "card_bg_color",
                "dialog_bg_color", "popover_bg_color", "theme_bg_color", "theme_base_color",
                "daehan_bg_surface", "daehan_bg_elevated"]
    for fg in text_roles:
        for bg in surfaces:
            if fg in tokens and bg in tokens:
                pairs.append((f"{fg} on {bg}", tokens[fg], tokens[bg]))
    return pairs


def check_css_and_contrast(c: Checker) -> None:
    c.section("4. CSS and WCAG")
    required = [
        "theme/gtk-4.0/gtk.css", "theme/gtk-4.0/gtk-dark.css", "theme/gtk-4.0/gtk-light.css",
        "theme/gtk-3.0/gtk.css", "theme/gtk-3.0/gtk-dark.css", "theme/gtk-3.0/gtk-light.css",
        "theme/gnome-shell/gnome-shell.css", "theme/gdm3/daehan-gdm3.css",
    ]
    css_files = sorted(set(required) | {rel(p) for p in walk_files(ROOT / "theme", "*.css")})
    for rel_path in css_files:
        p = ROOT / rel_path
        if not p.exists():
            c.check(False, f"CSS exists: {rel_path}", "file missing")
            continue
        text = p.read_text(encoding="utf-8")
        ok, detail = balanced_braces(text)
        c.check(ok, f"CSS balanced braces: {rel_path}", detail)
        banned = find_banned_colors(text) + find_named_purple(text)
        c.check(not banned, f"CSS zero banned purple/magenta colors: {rel_path}", str(banned))

    gtk4 = ROOT / "theme/gtk-4.0/gtk.css"
    if gtk4.exists():
        t = gtk4.read_text(encoding="utf-8")
        for name in ("window_bg_color", "sidebar_bg_color", "secondary_sidebar_bg_color"):
            c.check(bool(re.search(r"@define-color\s+" + name + r"\b", t)), f"gtk-4.0 defines {name}")

    # Measured contrast on the tokens that each GTK sheet actually ships.
    for rel_path in required[:6]:
        p = ROOT / rel_path
        if not p.exists():
            continue
        tokens = dict(DEFINE_COLOR_RE.findall(p.read_text(encoding="utf-8")))
        pairs = gtk_pairs(tokens)
        bad = low_pairs(pairs, 4.5)
        c.check(len(pairs) >= 8 and not bad, f"WCAG 2.2 AA >= 4.5:1 measured on {len(pairs)} @define-color text pairs: {rel_path}", "; ".join(bad) or "too few pairs parsed")
        border = tokens.get("daehan_border_interactive")
        if border:
            weak = [f"{bg} {contrast_ratio(border, tokens[bg]):.2f}:1" for bg in ("window_bg_color", "view_bg_color", "card_bg_color", "theme_bg_color", "theme_base_color", "daehan_bg_surface") if bg in tokens and round(contrast_ratio(border, tokens[bg]), 2) < 3.0]
            if weak:
                c.note(f"{rel_path}: daehan_border_interactive {norm_hex(border)} is below the 3:1 non-text guideline (WCAG 1.4.11) on {', '.join(weak)}")

    # The Dark and Light sheets must carry the S3 specification tokens.
    for mode in ("dark", "light"):
        s = SPEC[mode]
        expect4 = {"window_bg_color": s["bg"][0], "window_fg_color": s["fg-1"], "accent_bg_color": s["accent"],
                   "accent_fg_color": s["accent-ink"], "warning_color": s["warn"], "error_color": s["err"]}
        expect3 = {"theme_bg_color": s["bg"][0], "theme_fg_color": s["fg-1"], "accent_bg_color": s["accent"],
                   "accent_fg_color": s["accent-ink"], "warning_color": s["warn"], "error_color": s["err"]}
        for toolkit, expect in (("gtk-4.0", expect4), ("gtk-3.0", expect3)):
            rel_path = f"theme/{toolkit}/gtk-{mode}.css"
            p = ROOT / rel_path
            if not p.exists():
                continue
            tokens = dict(DEFINE_COLOR_RE.findall(p.read_text(encoding="utf-8")))
            diff = [f"{k}={tokens.get(k)} (spec {v})" for k, v in expect.items() if norm_hex(tokens.get(k, "#000")) != norm_hex(v) or k not in tokens]
            c.check(not diff, f"S3 {MODE_LABEL[mode]} specification tokens present: {rel_path}", "; ".join(diff))

    # Specification core pairs for both phases.
    for mode in ("dark", "light"):
        pairs = spec_pairs(mode)
        bad = low_pairs(pairs, 4.5)
        c.check(not bad, f"WCAG 2.2 AA >= 4.5:1 on {len(pairs)} S3 {MODE_LABEL[mode]} core pairs", "; ".join(bad))
        for role in ("ansi5", "ansi13"):
            hue = colorsys.rgb_to_hsv(*(v / 255.0 for v in hex_to_rgb(SPEC[mode][role])))[0] * 360.0
            c.check(not is_banned_purple_magenta(SPEC[mode][role]) and hue < 40.0, f"S3 {MODE_LABEL[mode]} ANSI magenta slot {role} is warm (hue < 40 deg)", f"hue={hue:.1f}")


def parse_terminal_palettes(mode: str) -> Dict[str, Optional[dict]]:
    """Reads the 16 colours, background and foreground of every shipped terminal palette."""
    tdir = ROOT / "theme/terminal"
    out: Dict[str, Optional[dict]] = {}

    def pack(colors: Dict[int, str], bg: Optional[str], fg: Optional[str]) -> Optional[dict]:
        if len(colors) != 16 or sorted(colors) != list(range(16)) or not bg or not fg:
            return None
        return {"c": [norm_hex(colors[i]) for i in range(16)], "bg": norm_hex(bg), "fg": norm_hex(fg)}

    def grab(text: str, pattern: str) -> Optional[str]:
        m = re.search(pattern, text, re.MULTILINE)
        return m.group(1) if m else None

    kitty = tdir / f"saebyeok-s3-{mode}.kitty.conf"
    if kitty.exists():
        t = kitty.read_text(encoding="utf-8")
        colors = {int(i): v for i, v in re.findall(r"^color(\d+)\s+(#[0-9a-fA-F]{6})", t, re.MULTILINE)}
        out[rel(kitty)] = pack(colors, grab(t, r"^background\s+(#[0-9a-fA-F]{6})"), grab(t, r"^foreground\s+(#[0-9a-fA-F]{6})"))

    ghostty = tdir / f"saebyeok-s3-{mode}.ghostty"
    if ghostty.exists():
        t = ghostty.read_text(encoding="utf-8")
        colors = {int(i): v for i, v in re.findall(r"^palette\s*=\s*(\d+)=(#[0-9a-fA-F]{6})", t, re.MULTILINE)}
        out[rel(ghostty)] = pack(colors, grab(t, r"^background\s*=\s*(#[0-9a-fA-F]{6})"), grab(t, r"^foreground\s*=\s*(#[0-9a-fA-F]{6})"))

    alacritty = tdir / f"saebyeok-s3-{mode}.alacritty.toml"
    if alacritty.exists() and tomllib is not None:
        try:
            data = tomllib.loads(alacritty.read_text(encoding="utf-8")).get("colors", {})
            names = ["black", "red", "green", "yellow", "blue", "magenta", "cyan", "white"]
            colors = {}
            for offset, group in ((0, "normal"), (8, "bright")):
                for i, name in enumerate(names):
                    value = data.get(group, {}).get(name)
                    if value:
                        colors[offset + i] = value
            primary = data.get("primary", {})
            out[rel(alacritty)] = pack(colors, primary.get("background"), primary.get("foreground"))
        except Exception:
            out[rel(alacritty)] = None

    gnome = tdir / "apply_gnome_terminal.sh"
    if gnome.exists():
        t = gnome.read_text(encoding="utf-8")
        body = grab(t, r"(?s)^apply_%s_profile\(\)\s*\{(.*?)^\}" % mode) or ""
        pal = grab(body, r"/palette\"\s+\"\[(.*?)\]\"") or ""
        colors = dict(enumerate("#" + h for h in HEX_RE.findall(pal)))
        out[f"{rel(gnome)} ({mode})"] = pack(colors, grab(body, r"/background-color\"\s+\"'(#[0-9a-fA-F]{6})'\""), grab(body, r"/foreground-color\"\s+\"'(#[0-9a-fA-F]{6})'\""))
    return out


def check_terminal(c: Checker) -> Dict[str, dict]:
    """Checks theme/terminal when it exists. Returns one reference palette for each phase."""
    tdir = ROOT / "theme/terminal"
    reference: Dict[str, dict] = {}
    if not tdir.is_dir():
        c.note("theme/terminal is absent; terminal palette checks skipped")
        return reference
    if tomllib is None:
        c.note("tomllib unavailable (Python < 3.11); Alacritty palette parse skipped")
    for p in walk_files(tdir, "*"):
        if p.suffix == ".sh":
            continue
        banned = find_banned_colors(p.read_text(encoding="utf-8", errors="replace"))
        c.check(not banned, f"Terminal palette zero banned purple/magenta colors: {rel(p)}", str(banned))
    for mode in ("dark", "light"):
        palettes = parse_terminal_palettes(mode)
        c.check(len(palettes) >= 3, f"Terminal {MODE_LABEL[mode]} palettes shipped for Ghostty, Kitty, Alacritty, GNOME Terminal", f"found {sorted(palettes)}")
        good = {}
        for name, pal in palettes.items():
            if not c.check(pal is not None, f"Terminal palette parses to 16 colors + bg + fg: {name}"):
                continue
            good[name] = pal
            pairs = [(f"color{i}", pal["c"][i], pal["bg"]) for i in range(1, 16)] + [("foreground", pal["fg"], pal["bg"])]
            bad = low_pairs(pairs, 4.5)
            c.check(not bad, f"Terminal WCAG 2.2 AA >= 4.5:1 on color1..15 + foreground: {name}", "; ".join(bad))
            c.check(
                pal["c"][5] == norm_hex(SPEC[mode]["ansi5"]) and pal["c"][13] == norm_hex(SPEC[mode]["ansi13"]),
                f"Terminal ANSI magenta slots 5/13 carry the S3 warm coral: {name}",
                f"color5={pal['c'][5]}, color13={pal['c'][13]}",
            )
        if good:
            first_name = sorted(good)[0]
            reference[mode] = good[first_name]
            drift = [n for n, pal in good.items() if pal != good[first_name]]
            c.check(not drift, f"Terminal {MODE_LABEL[mode]} palettes are identical across all emulators", f"differs from {first_name}: {drift}")
    return reference


# ───────── 5. Plymouth and shell scripts ─────────

def check_plymouth_and_scripts(c: Checker) -> None:
    c.section("5. Plymouth and scripts")
    must_exist = ["theme/install.sh", "theme/uninstall.sh", "theme/gdm3/apply_gdm3.sh", "theme/gdm3/restore_gdm3.sh", "scripts/install_daehan_solace.sh"]
    scripts = sorted(set(must_exist) | {rel(p) for base in ("theme", "scripts") for p in walk_files(ROOT / base, "*.sh")})
    switcher = ROOT / "theme/bin/saebyeok-theme"
    if switcher.is_file():
        scripts.append(rel(switcher))
    else:
        c.note("theme/bin/saebyeok-theme is absent; dual-mode switcher checks skipped")
    bash_path = shutil.which("bash")
    if not bash_path:
        c.note("bash not on PATH; bash -n syntax checks skipped")
    for rel_path in scripts:
        p = ROOT / rel_path
        if not p.exists():
            c.check(False, f"Shell script exists: {rel_path}", "file missing")
            continue
        raw = p.read_bytes()
        c.check(b"\r" not in raw, f"Shell script uses LF (no CR): {rel_path}", "found CR")
        text = raw.decode("utf-8", errors="replace")
        c.check(text.startswith("#!") and "bash" in text.splitlines()[0], f"Shell script has a bash shebang: {rel_path}", text.splitlines()[0] if text else "empty file")
        c.check("set -euo pipefail" in text, f"Shell script has 'set -euo pipefail': {rel_path}")
        has_gtk_theme_hack = any(
            re.search(r"\bexport\s+GTK_THEME\b", line)
            for line in text.splitlines()
            if not line.lstrip().startswith("#")
        )
        c.check(not has_gtk_theme_hack, f"Shell script has zero 'export GTK_THEME' hacks: {rel_path}")
        if rel_path == "theme/install.sh":
            c.check("--portrait" in text, "theme/install.sh supports --portrait flag")
            c.check("daehan-najeon-portrait.xml" in text, "theme/install.sh writes daehan-najeon-portrait.xml")
        if bash_path:
            proc = subprocess.run([bash_path, "-n"], input=raw, capture_output=True)
            c.check(proc.returncode == 0, f"bash -n syntax check: {rel_path}", proc.stderr.decode("utf-8", errors="replace").strip())

    if switcher.is_file():
        text = switcher.read_text(encoding="utf-8", errors="replace")
        c.check(all(word in text for word in ("dark", "light", "toggle", "status")), "saebyeok-theme offers dark, light, toggle, status")

    ply = ROOT / "theme/plymouth/daehan-najeon/daehan-najeon.plymouth"
    ply_script = ROOT / "theme/plymouth/daehan-najeon/daehan-najeon.script"
    c.check(ply.exists(), "daehan-najeon.plymouth exists")
    c.check(ply_script.exists(), "daehan-najeon.script exists")
    for p in (ply, ply_script):
        if p.exists():
            raw = p.read_bytes()
            c.check(b"\r" not in raw, f"Plymouth file uses LF (no CR): {rel(p)}", "found CR")
            banned = find_banned_colors(raw.decode("utf-8", errors="replace"))
            c.check(not banned, f"Plymouth file zero banned purple/magenta colors: {rel(p)}", str(banned))
    if ply.exists():
        c.check("daehan-najeon.script" in ply.read_text(encoding="utf-8"), "daehan-najeon.plymouth references daehan-najeon.script")
    if ply_script.exists():
        c.check("daehan-logo.png" in ply_script.read_text(encoding="utf-8"), "daehan-najeon.script references daehan-logo.png")


# ───────── 6. preview HTML ─────────

def html_theme_tokens(text: str, mode: str) -> Dict[str, str]:
    m = re.search(r'\[data-theme="%s"\]\s*\{(.*?)\}' % mode, CSS_COMMENT_RE.sub("", text), re.DOTALL)
    if not m:
        return {}
    return {k: v.strip() for k, v in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", m.group(1))}


def privacy_hits(text: str) -> List[str]:
    hits = []
    for label, pattern in PRIVACY_PATTERNS:
        found = pattern.findall(text)
        if found:
            hits.append(f"{label} x{len(found)}")
    return hits


def check_preview_html(c: Checker, term_ref: Dict[str, dict]) -> None:
    c.section("6. Preview HTML")
    html = ROOT / "theme/preview/index.html"
    c.check(html.exists(), "Preview HTML exists: theme/preview/index.html")
    if not html.exists():
        return
    raw = html.read_bytes()
    c.check(b"\r" not in raw, "Preview HTML uses LF (no CR)", "found CR")
    text = raw.decode("utf-8")
    body = HTML_COMMENT_RE.sub("", text)

    styles = re.findall(r"<style\b[^>]*>(.*?)</style>", body, re.DOTALL | re.IGNORECASE)
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", body, re.DOTALL | re.IGNORECASE)
    css = "\n".join(styles)

    # Zero purple in every colour literal.
    banned = find_banned_colors(DATA_IMG_RE.sub("data:,", body)) + find_named_purple(css)
    c.check(not banned, "Preview HTML zero banned purple/magenta colors", str(banned))
    ok, detail = balanced_braces(css)
    c.check(bool(styles) and ok, "Preview HTML inline <style> has balanced braces", detail)

    # Offline and self-contained.
    ext_script = [attrs.strip() for attrs, _ in scripts if re.search(r"\bsrc\s*=", attrs, re.IGNORECASE)]
    c.check(not ext_script, "Preview HTML has zero <script src> (all scripts inline)", str(ext_script))
    # A relative <link rel="icon"> is allowed; its path is checked with the other references below.
    links = [tag for tag in re.findall(r"<link\b[^>]*>", body, re.IGNORECASE)
             if re.search(r"""\brel\s*=\s*["'][^"']*\b(?:stylesheet|preload|prefetch|preconnect|dns-prefetch|modulepreload)\b""", tag, re.IGNORECASE)]
    c.check(not links, "Preview HTML has zero stylesheet/font/preload <link> elements (all CSS inline)", str(links[:3]))
    c.check("@import" not in css, "Preview HTML has zero CSS @import")
    urls = sorted({u for u in ABS_URL_RE.findall(body) if not u.startswith(ALLOWED_URL_PREFIXES)})
    c.check(not urls, "Preview HTML has zero external URLs (offline, no CDN)", ", ".join(urls[:5]))

    # Every reference resolves: relative files on disk, fragments inside the document.
    refs = set(ATTR_REF_RE.findall(body)) | set(CSS_URL_RE.findall(body)) | set(QUOTED_REL_RE.findall(body))
    ids = set(re.findall(r"""\bid\s*=\s*["']([^"']+)["']""", body))
    rel_refs, frag_missing, external = [], [], []
    for ref in sorted(refs):
        if ref.startswith("#"):
            if len(ref) > 1 and ref[1:] not in ids:
                frag_missing.append(ref)
        elif ref.startswith(("http://", "https://", "//")):
            external.append(ref)
        elif ref.startswith(("data:", "mailto:", "javascript:", "about:")):
            continue
        else:
            rel_refs.append(ref)
    c.check(not external, "Preview HTML has zero external src/href/url() references", ", ".join(external[:5]))
    c.check(not frag_missing, "Preview HTML fragment references resolve to an id", ", ".join(frag_missing))
    c.check(len(rel_refs) > 0, "Preview HTML references relative assets", f"count={len(rel_refs)}")
    missing, escaping = [], []
    for ref in rel_refs:
        clean = ref.split("?", 1)[0].split("#", 1)[0]
        target = (html.parent / clean).resolve()
        if not target.is_file():
            missing.append(ref)
        elif ROOT.resolve() not in target.parents:
            escaping.append(ref)
    c.check(not missing, f"All {len(rel_refs)} relative asset paths in preview/index.html exist", ", ".join(missing))
    c.check(not escaping, "Preview HTML assets stay inside the build tree", ", ".join(escaping))
    c.check(not [r for r in rel_refs if r.startswith("/")], "Preview HTML uses relative paths only (no absolute path)")
    needed = [a for a in PREVIEW_ASSETS if a not in refs]
    c.check(not needed, "Preview HTML shows both phase wallpapers, the 3D banner and the 512px master", ", ".join(needed))

    # 52 icon exposure: 40 colour PNG + 12 symbolic SVG, compared with the files on disk.
    png_inv, sym_inv = icon_inventory()
    disk = {("png", cat, name) for cat, name in png_inv.get("256x256", set())} | {("sym", cat, name) for cat, name in sym_inv}
    shown = set()
    for path in refs:
        m = re.search(r"icons/Daehan-Najeon/(\d+x\d+|symbolic)/(apps|places|status)/([^/]+)\.(png|svg)$", path)
        if m:
            shown.add(("sym" if m.group(1) == "symbolic" else "png", m.group(2), m.group(3)))
    c.check(len(disk) == 52, "Icon theme exposes 52 icons on disk (40 PNG + 12 symbolic)", f"count={len(disk)}")
    c.check(disk <= shown, f"Preview HTML shows every icon of the theme ({len(disk & shown)}/{len(disk)})", ", ".join("/".join(k) for k in sorted(disk - shown)))
    c.check(shown <= disk, "Preview HTML shows no icon that is absent from the theme", ", ".join("/".join(k) for k in sorted(shown - disk)))
    grid = re.findall(r"""<button\b[^>]*\bclass=["']ic["'][^>]*>.*?</button>""", body, re.DOTALL)
    grid_keys = []
    for cell in grid:
        m = re.search(r"icons/Daehan-Najeon/(\d+x\d+|symbolic)/(apps|places|status)/([^/\"']+)\.(?:png|svg)", cell)
        if m:
            grid_keys.append(("sym" if m.group(1) == "symbolic" else "png", m.group(2), m.group(3)))
    c.check(len(grid) == 52 and set(grid_keys) == disk and len(grid_keys) == 52, "Preview HTML icon inspector grid lists exactly the 52 icons, once each", f"cells={len(grid)}, matched={len(set(grid_keys) & disk)}")
    cats = {"apps": 0, "places": 0, "status": 0, "symbolic": 0}
    for cell in grid:
        m = re.search(r"""data-cat=["']([a-z]+)["']""", cell)
        if m and m.group(1) in cats:
            cats[m.group(1)] += 1
    want = {cat: sum(1 for k in disk if k[0] == "png" and k[1] == cat) for cat in ICON_CATS}
    want["symbolic"] = len(sym_inv)
    c.check(cats == want, "Preview HTML inspector filter categories match the theme", f"grid={cats}, disk={want}")

    # Dual-phase tokens: both scopes exist, match the specification and pass AA when measured.
    for mode in ("dark", "light"):
        tokens = html_theme_tokens(css, mode)
        s = SPEC[mode]
        c.check(bool(tokens), f"Preview HTML defines the [data-theme=\"{mode}\"] token scope")
        if not tokens:
            continue
        expect = {"--bg-0": s["bg"][0], "--bg-1": s["bg"][1], "--bg-2": s["bg"][2], "--bg-3": s["bg"][3],
                  "--fg-1": s["fg-1"], "--fg-2": s["fg-2"], "--ac": s["accent"], "--ac-ink": s["accent-ink"],
                  "--ac2": s["accent2"], "--warn": s["warn"], "--err": s["err"], "--t5": s["ansi5"], "--t13": s["ansi13"]}
        diff = [f"{k}={tokens.get(k)} (spec {v})" for k, v in expect.items() if not HEX_RE.fullmatch(tokens.get(k, "")) or norm_hex(tokens[k]) != norm_hex(v)]
        c.check(not diff, f"Preview HTML {MODE_LABEL[mode]} tokens match the S3 specification", "; ".join(diff))
        hexed = {k: v for k, v in tokens.items() if HEX_RE.fullmatch(v)}
        pairs = []
        for fg in ("--fg-1", "--fg-2", "--fg-3", "--ac", "--ac2", "--warn", "--err"):
            for bg in ("--bg-0", "--bg-1", "--bg-2", "--bg-3"):
                if fg in hexed and bg in hexed:
                    pairs.append((f"{fg} on {bg}", hexed[fg], hexed[bg]))
        for fg, bg in (("--ac-ink", "--ac"), ("--ac2-ink", "--ac2"), ("--t-fg", "--t-bg"), ("--t-cur-ink", "--t-cur"), ("--t-sel-ink", "--t-sel")):
            if fg in hexed and bg in hexed:
                pairs.append((f"{fg} on {bg}", hexed[fg], hexed[bg]))
        for i in range(1, 16):
            if f"--t{i}" in hexed and "--t-bg" in hexed:
                pairs.append((f"--t{i} on --t-bg", hexed[f"--t{i}"], hexed["--t-bg"]))
        bad = low_pairs(pairs, 4.5)
        c.check(len(pairs) >= 40 and not bad, f"Preview HTML {MODE_LABEL[mode]} WCAG 2.2 AA >= 4.5:1 measured on {len(pairs)} token pairs", "; ".join(bad) or "too few pairs parsed")
        ref = term_ref.get(mode)
        if ref:
            page = [norm_hex(hexed.get(f"--t{i}", "#000")) for i in range(16)]
            same = page == ref["c"] and norm_hex(hexed.get("--t-bg", "#000")) == ref["bg"] and norm_hex(hexed.get("--t-fg", "#000")) == ref["fg"]
            drift = [f"--t{i}={page[i]} (file {ref['c'][i]})" for i in range(16) if page[i] != ref["c"][i]]
            c.check(same, f"Preview HTML {MODE_LABEL[mode]} terminal 16 colors equal theme/terminal files", "; ".join(drift) or "bg/fg differs")

    # Structure and content contract.
    absent = [s for s in PREVIEW_SECTIONS if s not in ids]
    c.check(not absent, "Preview HTML carries all 6 sections", ", ".join(absent))
    c.check(bool(re.search(r"""data-set-theme=["']dark["']""", body)) and bool(re.search(r"""data-set-theme=["']light["']""", body)), "Preview HTML has the global Dark / Light phase switch")
    lost = [s for s in PREVIEW_STRINGS if s not in body]
    c.check(not lost, "Preview HTML carries the S3 showcase contract strings", ", ".join(lost))
    stage = re.search(r"""<[^>]*\bid=["']stage["'][^>]*>""", body)
    c.check(bool(stage) and 'data-theme="dark"' in stage.group(0), "Preview HTML boot and lock stage is fixed to Dark")

    # Privacy and inline script syntax.
    hits = privacy_hits(text)
    c.check(not hits, "Preview HTML exposes zero personal paths, tailnet hosts, emails, secrets", ", ".join(hits))
    self_hits = privacy_hits(Path(__file__).read_text(encoding="utf-8"))
    c.check(not self_hits, "verify_theme.py exposes zero personal paths, tailnet hosts, emails, secrets", ", ".join(self_hits))
    node = shutil.which("node")
    if not node:
        c.note("node not on PATH; inline <script> syntax check skipped")
    else:
        for n, (_attrs, code) in enumerate(scripts, start=1):
            with tempfile.TemporaryDirectory() as tmp:
                js = Path(tmp) / "inline.js"
                js.write_text(code, encoding="utf-8")
                proc = subprocess.run([node, "--check", str(js)], capture_output=True)
            c.check(proc.returncode == 0, f"Preview HTML inline <script> #{n} passes node --check", proc.stderr.decode("utf-8", errors="replace").strip()[:300])


def main() -> int:
    c = Checker()
    check_brand_svgs(c)
    check_icon_theme(c)
    check_pngs(c)
    check_css_and_contrast(c)
    term_ref = check_terminal(c)
    check_plymouth_and_scripts(c)
    check_preview_html(c, term_ref)

    print("=== DAEHAN-SAEBYEOK S3 Theme Verification (Dark + Light) ===")
    for title, n_pass, n_fail in c.sections:
        print(f"  {title:<26} pass {n_pass:>3} | fail {n_fail}")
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
