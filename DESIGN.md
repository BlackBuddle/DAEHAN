# DAEHAN-Najeon OS Design System (`DESIGN.md`)

> Visual identity, master sculptural emblem, landscape (`16:9`) + portrait (`9:16`) wallpapers, 4-terminal 16-color ANSI palette, and Ubuntu 24.04.5 LTS / GNOME Shell 46.0 desktop (`theme/`) & companion (`desktop/daehan_solace/`) specification for **HPE-BrainOS — DAEHAN (대한) v3.7.0**.
> Direction: **Couture Ottchil & Optical Nacre (쿠튀르 흑칠 스모크 글래스 × 광학 청옥·24K 샴페인 골드 세공)** — velvety multi-tier black-ottchil lacquer (`#080B0E` → `#10161D` → `#17202A` → `#1F2B38`), crisp top specular inset rims (`inset 0 1px 0 rgba(239, 246, 244, 0.06)`), optical celadon mother-of-pearl (`#4FD1BE`), 24K champagne gold inlay trim (`#D8C292`), and satin crimson/indigo Taegeuk dual-core.
> Pure visual/theme layer only: zero edits to Rust OS runtime crates (`crates/`).

## 1. Couture Ottchil Elevation & Measured WCAG 2.2 AA/AAA Token Skeleton

| Token | Value | Measured Contrast / Usage Rule |
|---|---|---|
| `bg-0` (Abyssal Ottchil Void) | `#080B0E` | Root canvas, Plymouth boot backdrop, GNOME top bar (`rgba(8,11,14,0.88)`), terminal void (`#0B0E11` legacy compat alias) |
| `bg-1` (Ottchil Lacquer Surface 1) | `#10161D` | GTK view/sidebar/entry floor, Ubuntu Dock (`rgba(16,22,29,0.88)`), submenu floor |
| `bg-2` (Smoked Glass Surface 2) | `#17202A` | GTK headerbar/card/dialog, GNOME Quick Settings & modal, GDM3 login card (`rgba(23,32,42,0.90)`) |
| `bg-3` (Elevated Lacquer Plate) | `#1F2B38` | Popover, hover plate, active tab, notification card, elevated control (`#273646` active hover) |
| `specular-rim` (Top Specular Rim) | `inset 0 1px 0 rgba(239,246,244,0.06)` | Optical lacquer bevel on headerbars, cards, popovers, toggles & modals (`0.08` on elevated popovers) |
| `fg-1` (Mother-of-Pearl White) | `#EFF6F4` | Primary ink: **18.00:1** on `bg-0`, **16.59:1** on `bg-1`, **15.01:1** on `bg-2`, **13.11:1** on `bg-3` (all WCAG AAA) |
| `fg-2` (Celadon Slate Muted) | `#9BAAB8` | Secondary labels, captions, placeholders: **8.30:1** on `bg-0`, **7.65:1** on `bg-1`, **6.92:1** on `bg-2`, **6.05:1** on `bg-3` (AA+/AAA) |
| `border-hairline` | `#253240` | 1px structural divider between ottchil tonal tiers |
| `border-interactive` | `#4A5D6E` | Input fields, unfocused buttons, checkboxes, toggle outlines |
| `accent-jade` (`@accent_bg_color`) | `#4FD1BE` | Optical celadon focus ring (`2px`), active toggle/tab, Dock running dot, optical reticle S-arc (**10.52:1** on `bg-0`, **8.77:1** on `bg-2`; hover `#68DFCD`, deep `#2FA89A`) |
| `accent-fg` (`@accent_fg_color`) | `#080B0E` | **Mandatory abyssal dark ink on `#4FD1BE` (10.52:1 WCAG AAA) and `#D8C292` (11.32:1 WCAG AAA) — NEVER white text** |
| `accent-gold` (24K Champagne Gold) | `#D8C292` | Modal/dialog crown inlay (`2px`), hover underline, progress leading tip, gimbal ring (**11.32:1** on `bg-0`, **9.44:1** on `bg-2`; `#080B0E` ink) |
| `status-ok` / `warn` / `err` / `stale` | `#4FD1BE` / `#E6BE6A` / `#E26D67` / `#7D8F9D` | Operational telemetry & fail-closed badges (`#E6BE6A` **9.35:1** on `bg-2`, `#E26D67` **5.18:1** on `bg-2`, `#7D8F9D` **5.45:1** on `bg-1`; dark ink `#080B0E` on fills **>= 6.22:1**) |
| `emblem-crimson` / `emblem-indigo` | `#D64545` / `#2B6CB0` | **Reserved for Taegeuk sphere & optical reticle orbital dots ONLY — NEVER small body text** |
| `font-stack` | `"Inter", "Noto Sans CJK KR", "Ubuntu Sans", sans-serif` + `"JetBrains Mono", "Ubuntu Mono", monospace` | Offline-safe typography (`word-break: keep-all`; `font-feature-settings: "tnum"` scoped strictly to `.numeric`/telemetry/clocks) |
| `spacing` / `radius` / `motion` | `4 / 8 / 16 / 24 px` · `radius 6 / 10 / 14 px` · `<= 150ms ease-out` (`prefers-reduced-motion`) | Disciplined engineering density; zero neon bloom |

## 2. Five-State Discipline, Upstream Invariants & Zero-Purple Law
- **States**: Every widget & web control differentiates `Default`, `Hover`, `Focus` (`2px solid #4FD1BE` outline), `Active` (`#4FD1BE` fill + `#080B0E` AAA ink), and `Disabled` (`#7D8F9D` muted ink, no specular shadow).
- **Zero Purple/Magenta**: `scripts/verify_theme.py` enforces **0** CSS/SVG/terminal hexes and **0** PNG pixels in HSV `265°..335°` (`S >= 0.25, V >= 0.20`). No neon haze, no emoji chrome, no active `export GTK_THEME`.
- **Mandatory Desktop & Installer Invariants (`70076ef` Parity)**:
  - `theme/gtk-4.0/gtk.css` and `theme/gtk-3.0/gtk.css` preserve `window.desktopwindow, window.desktopwindow.background, window.solace-overlay, window.solace-overlay.background { background-color: transparent; background-image: none; }` so Ubuntu DING icons and Solace click-through overlays never occlude the wallpaper.
  - `font-feature-settings: "tnum";` remains strictly scoped to numeric/telemetry widgets.
  - `theme/install.sh` cleans stale `/usr/share/icons/Daehan-Najeon` and `/usr/share/themes/Daehan-Najeon` on `--with-system` and never sets or exports `GTK_THEME`.

## 3. Master Emblem, Landscape/Portrait Wallpapers & Icon Theme

### 3.1 Master Sculptural Emblem (`branding/`)
- Source: `branding/concepts/logo_phoenix_taegeuk_v2_nacre_glow.jpg` (`1024x1024` clean extraction of clearcoated obsidian glass & iridescent celadon S-ribbon + satin crimson/indigo Taegeuk sphere, zero purple pixels, stripped metadata).
- Exports (`scripts/build_wallpaper_assets.py`):
  - `branding/png/daehan-logo-{512,256,128,48}.png` (RGBA cutout, `alpha == 0` on all 4 corners).
  - `branding/svg/{daehan-logo-hero,daehan-logo-48}.svg`, `branding/svg/daehan-logo-symbolic.svg` (`< 3 KB` monochrome `currentColor` S-ribbon + dual-core Taegeuk), and `branding/svg/daehan-readme-banner.svg` (`< 16 KB` obsidian architectural banner).
  - `theme/plymouth/daehan-najeon/{daehan-logo,watermark}.png` (256x256 & 128x128 RGBA Plymouth logos) & `desktop/assets/daehan-solace.png` (256x256 RGBA Solace icon).

### 3.2 Landscape (`16:9`) & Vertical Portrait (`9:16`) Wallpapers (`theme/wallpapers/`)
- **Landscape (`16:9`)**: `daehan-najeon-dark-1920x1080.png`, `daehan-najeon-dark-2560x1440.png`, `daehan-najeon-gdm-blur-1920x1080.png` (and `daehan-najeon-gdm-blur.png` compatibility alias).
- **Portrait (`9:16`)**: `daehan-najeon-dark-portrait-1080x1920.png`, `daehan-najeon-dark-portrait-1440x2560.png` (`wallpaper_najeon_dark_9x16.jpg` master).
- **Pipeline Contract**: Vectorized HSV purple-band clamp (`260°..340°` → celadon/pearl `182°`), `±1.5/255` TPDF dark dithering (zero 8-bit banding), and bottom-right DING zone (`x > 88%, y > 60%`) smoothly attenuated (`<= 75` max luminance).
- **Installer (`theme/install.sh`)**: LF-only, `set -euo pipefail`, installs both landscape + portrait PNGs, GNOME XML background properties (`daehan-najeon.xml`, `daehan-najeon-portrait.xml`), and Couture terminal presets, supporting `--portrait`, `--apply-gnome-terminal`, `--user-only` (default), and opt-in `--with-system`.

### 3.3 FreeDesktop Icon Theme (`theme/icons/Daehan-Najeon/`)
- `index.theme` (`Inherits=Adwaita,hicolor`), **40 Nano Banana 3D Couture Ottchil & Optical Nacre RGBA PNG icons** packaged across 4 resolutions (`256x256` Scalable `MinSize=16/MaxSize=512`, plus `128x128`, `64x64`, `48x48` Fixed = **160 RGBA PNGs**: `apps` 28 including `google-chrome`, `stm32cubeide`, `stm32cubemx`, `daehan-solace`, `daehan-brainos`; frameless `places` 8; frameless `status` 4; zero purple pixels, 4 corners `alpha == 0`), plus **12 monochrome `currentColor` SVGs** in `symbolic/{apps,status}` and `aliases.tsv` (materialized across all 4 size dirs by `theme/install.sh`). Legacy flat 2D `scalable/` SVGs are retired.

## 4. Couture 16-Color Terminal Specification (`theme/terminal/`)

Unified across **Ghostty** (`daehan-couture.ghostty`), **Kitty** (`daehan-couture.kitty.conf`), **Alacritty** (`daehan-couture.alacritty.toml`), and **GNOME Terminal** (`apply_gnome_terminal.sh`, LF, `set -euo pipefail`, `--dry-run` supported).
- **Zero Purple Enforcement**: 0 colors in `HSV 265°..335°`. ANSI Magenta (`5`) and Bright Magenta (`13`) are mapped to **Dancheong Coral** (`#E38C74`, `Hue 13.0°`) and **Rose Gold** (`#EEAA95`, `Hue 14.2°`), both strictly `< 25°`.
- **Foreground Legibility Guarantee**: Default foreground (`#EFF6F4`, `18.00:1`) and every ANSI foreground color (`1..15`) achieve `>= 6.31:1` against `#080B0E` (exceeding the `>= 4.8:1` target).

| ANSI Slot | Role / Couture Material Name | Hex | Contrast vs `#080B0E` | HSV Hue |
|---|---|---|---|---|
| Background | Abyssal Ottchil Void | `#080B0E` | `1.00:1` | `210.0°` |
| Foreground | Mother-of-Pearl White | `#EFF6F4` | `18.00:1` (AAA) | `162.9°` |
| Cursor / Text | Optical Celadon / Abyssal Ink | `#4FD1BE` / `#080B0E` | `10.52:1` (AAA) | `171.2°` |
| Selection BG / FG | Deep Lacquer Teal / Pearl White | `#1D353C` / `#EFF6F4` | `12.71:1` (AAA) | `193.5°` |
| `0` Black | Smoked Glass Surface 2 (surface/inverse slot) | `#17202A` | `1.20:1` | `211.6°` |
| `1` Red | Dancheong Vermilion | `#E5746E` | `6.63:1` (AA+) | `3.0°` |
| `2` Green | Optical Celadon Jade | `#4FD1BE` | `10.52:1` (AAA) | `171.2°` |
| `3` Yellow | 24K Champagne Gold | `#D8C292` | `11.32:1` (AAA) | `41.1°` |
| `4` Blue | Taegeuk Azure | `#6FAEE8` | `8.36:1` (AAA) | `208.8°` |
| `5` Magenta | Dancheong Coral (`Hue < 25°`) | `#E38C74` | `7.77:1` (AAA) | `13.0°` |
| `6` Cyan | Optical Nacre Cyan | `#5AD6D2` | `11.26:1` (AAA) | `178.1°` |
| `7` White | Pearl Mist | `#D6E2DF` | `14.85:1` (AAA) | `165.0°` |
| `8` Bright Black | Celadon Slate Ink (comments/dim) | `#8294A3` | `6.31:1` (AA+) | `207.3°` |
| `9` Bright Red | Luminous Vermilion | `#F0918B` | `8.57:1` (AAA) | `3.6°` |
| `10` Bright Green | Luminous Jade | `#7AE3D3` | `12.92:1` (AAA) | `170.9°` |
| `11` Bright Yellow | Luminous Champagne Gold | `#E8D4A8` | `13.54:1` (AAA) | `41.3°` |
| `12` Bright Blue | Luminous Azure | `#92C5F2` | `10.79:1` (AAA) | `208.1°` |
| `13` Bright Magenta | Rose Gold (`Hue < 25°`) | `#EEAA95` | `10.16:1` (AAA) | `14.2°` |
| `14` Bright Cyan | Luminous Nacre Cyan | `#86E5E2` | `13.45:1` (AAA) | `178.1°` |
| `15` Bright White | Pure Mother-of-Pearl | `#EFF6F4` | `18.00:1` (AAA) | `162.9°` |

## 5. Internal Surfaces: `theme/` & `desktop/daehan_solace/` (`v3.7.0`)
- **`theme/{gtk-4.0,gtk-3.0,gnome-shell,gdm3,plymouth}`**: Couture Ottchil multi-tier elevation (`#080B0E`/`#10161D`/`#17202A`/`#1F2B38`) with `inset 0 1px 0 rgba(239,246,244,0.06)` specular top rims, `#D8C292` champagne gold crown inlays on dialogs/GDM3/Plymouth LUKS prompt, and `#4FD1BE` + `#080B0E` AAA active surfaces; `theme/preview/` hosts the interactive desktop, GDM3/Plymouth, GTK4 5-state playground, and Solace Companion showcase.
- **`desktop/daehan_solace/` (`v3.7.0`)**: GTK4 (`gtk_window.py` + `gtk_theme.py` + `widgets.py`) preserves backward-compatible surface tokens (`BG_0..BG_3`) while adopting Couture Optical Nacre (`#4FD1BE`), 24K Champagne Gold (`#D8C292`), Abyssal Ink (`#080B0E`), and `rgba(239, 246, 244, 0.06)` specular rims; hosts the live unspoofed 4-gauge segmented telemetry deck & rolling sparklines, mode/safety pills, `27L ViT` visual grounding toggle, `<think>` reasoning summary, zero-disk-write BMP capture, and isolated GTK3/Cairo 60 Hz click-through optical reticle worker (`overlay_worker.py` + `overlay_cairo.py`).
