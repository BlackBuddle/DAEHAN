# DAEHAN-Najeon OS Design System (`DESIGN.md`)

> Visual identity, master sculptural emblem, landscape (`16:9`) + portrait (`9:16`) wallpapers, and Ubuntu 24.04.5 LTS / GNOME Shell 46.0 desktop (`theme/`) & companion (`desktop/daehan_solace/`) specification for **HPE-BrainOS — DAEHAN (대한) v3.6.0**.
> Direction: **Obsidian Glass & Celadon Najeon (`시안 A`)** — clearcoated black-obsidian glass, iridescent celadon mother-of-pearl S-ribbon, hairline pale gold trim, and satin crimson/indigo Taegeuk dual-core.
> Pure visual/theme layer only: zero edits to Rust OS runtime crates (`crates/`).

## 1. Frosted-Obsidian Elevation & WCAG 2.2 AA Token Skeleton

| Token | Value | Contrast / Usage Rule |
|---|---|---|
| `bg-0` (Obsidian Void) | `#0B0E11` | Root canvas, Plymouth boot backdrop, GNOME top bar (`rgba(11,14,17,0.88)`), web void |
| `bg-1` (Obsidian Surface 1) | `#10151B` | GTK view/sidebar/entry floor, Solace telemetry deck frame, card base |
| `bg-2` (Obsidian Surface 2) | `#151C24` | GTK headerbar/card/dialog, GNOME Quick Settings & modal surface, Solace gauge cells |
| `bg-3` (Obsidian Elevated) | `#1B2430` | Popover, hover plate, active tab, elevated pill (`inset 0 1px 0 rgba(230,242,238,0.10)` rim) |
| `fg-1` (Pearl White Ink) | `#E6F2EE` | Primary text on `bg-0`..`bg-3` (`>= 13.6:1` WCAG AAA) |
| `fg-2` (Slate Muted Ink) | `#93A3B1` | Secondary labels, captions, placeholders (`>= 7.1:1` on `bg-1` WCAG AAA; `#9AB0AC` legacy alias) |
| `border-hairline` | `#26323D` | 1px subtle structural divider between tonal surfaces |
| `border-interactive` | `#4A5D6E` | Input fields, unfocused buttons, checkboxes, toggle outlines |
| `accent-jade` (`@accent_bg_color`) | `#3EC9B0` | Active focus ring (`2px`), selected toggle/tab, Dock running dot, optical reticle S-arc |
| `accent-fg` (`@accent_fg_color`) | `#0B0E11` | **Mandatory dark ink on `#3EC9B0`/`#C9B27C` (`9.39:1` AA+; NEVER white text)** |
| `accent-gold` (Pale Gold) | `#C9B27C` | Hairline inlay trim, top card highlight, emblem gimbal ring, progress end-cap (`#0B0E11` ink) |
| `status-ok` / `warn` / `err` / `stale` | `#3EC9B0` / `#E0B866` / `#E26D67` / `#7E919B` | Operational telemetry & fail-closed badges (`>= 5.2:1` on dark surfaces) |
| `emblem-crimson` / `emblem-indigo` | `#D64545` / `#2B6CB0` | **Reserved for Taegeuk sphere & optical reticle orbital dots ONLY — NEVER small body text** |
| `font-stack` | `"Inter", "Noto Sans CJK KR", "Ubuntu Sans", sans-serif` + `"JetBrains Mono", "Ubuntu Mono", monospace` | Offline-safe typography (`word-break: keep-all`; `tnum` scoped strictly to `.numeric`/telemetry) |
| `spacing` / `radius` / `motion` | `4 / 8 / 16 / 24 px` · `radius 6 / 10 / 14 px` · `<= 150ms ease-out` (`prefers-reduced-motion`) | Disciplined engineering density; frosted top rim `inset 0 1px 0 rgba(230,242,238,0.10)` |

## 2. Five-State Discipline & Zero-Purple Law
- **States**: Every widget & web control differentiates `Default`, `Hover`, `Focus` (`2px solid #3EC9B0` outline), `Active` (`#3EC9B0` fill + `#0B0E11` ink), and `Disabled` (`#7E919B` dashed/muted).
- **Zero Purple/Magenta**: `scripts/verify_theme.py` enforces **0** CSS/SVG hexes and **0** PNG pixels in HSV `265°..335°` (`S >= 0.25, V >= 0.20`). No neon haze, no emoji chrome, no active `export GTK_THEME`.

## 3. Master Emblem, Landscape/Portrait Wallpapers & Icon Theme

### 3.1 Master Sculptural Emblem (`branding/`)
- Source: `branding/concepts/logo_phoenix_taegeuk_v2_nacre_glow.jpg` (`1024x1024` clean extraction of the `시안 A` clearcoated obsidian glass & iridescent celadon S-ribbon + satin crimson/indigo Taegeuk sphere, zero purple pixels, stripped metadata).
- Exports (`scripts/build_wallpaper_assets.py`):
  - `branding/png/daehan-logo-{512,256,128,48}.png` (RGBA cutout, `alpha == 0` on all 4 corners).
  - `branding/svg/{daehan-logo-hero,daehan-logo-48}.svg`, `branding/svg/daehan-logo-symbolic.svg` (`< 3 KB` monochrome `currentColor` S-ribbon + dual-core Taegeuk), and `branding/svg/daehan-readme-banner.svg` (`< 16 KB` obsidian architectural banner).
  - `theme/plymouth/daehan-najeon/{daehan-logo,watermark}.png` (256x256 & 128x128 RGBA Plymouth logos).

### 3.2 Landscape (`16:9`) & Vertical Portrait (`9:16`) Wallpapers (`theme/wallpapers/`)
- **Landscape (`16:9`)**: `daehan-najeon-dark-1920x1080.png`, `daehan-najeon-dark-2560x1440.png`, `daehan-najeon-gdm-blur-1920x1080.png` (and `daehan-najeon-gdm-blur.png` compatibility alias).
- **Portrait (`9:16`)**: `daehan-najeon-dark-portrait-1080x1920.png`, `daehan-najeon-dark-portrait-1440x2560.png` (`wallpaper_najeon_dark_9x16.jpg` master).
- **Pipeline Contract**: Vectorized HSV purple-band clamp (`260°..340°` -> celadon/pearl `182°`), `±1.5/255` TPDF dark dithering (zero 8-bit banding), and bottom-right DING zone (`x > 88%, y > 60%`) smoothly attenuated (`<= 72` landscape, `<= 70` portrait).
- **Installer (`theme/install.sh`)**: LF-only, `set -euo pipefail`, installs both landscape + portrait PNGs and GNOME XML background properties (`daehan-najeon.xml`, `daehan-najeon-portrait.xml`), supporting `--portrait`, `--user-only` (default), and opt-in `--with-system`.

### 3.3 FreeDesktop Icon Theme (`theme/icons/Daehan-Najeon/`)
- `index.theme` (`Inherits=Adwaita,hicolor`), **40 Nano Banana 3D Obsidian & Celadon Najeon RGBA PNG icons** packaged across 4 resolutions (`256x256` Scalable `MinSize=16/MaxSize=512`, plus `128x128`, `64x64`, `48x48` Fixed = **160 RGBA PNGs** via `scripts/build_najeon_png_icons.py`: `apps` 28 including `google-chrome`, `stm32cubeide`, `stm32cubemx`, `daehan-solace`, `daehan-brainos`; frameless `places` 8; frameless `status` 4; zero purple pixels, 4 corners `alpha == 0`), plus **12 monochrome `currentColor` SVGs** in `symbolic/{apps,status}` and `aliases.tsv` (materialized across all 4 size dirs by `theme/install.sh`). Legacy flat 2D `scalable/` SVGs are retired.

## 4. Internal Surfaces: `theme/` & `desktop/daehan_solace/` (`v3.6.0`)
- **`theme/{gtk-4.0,gtk-3.0,gnome-shell,gdm3}`**: Frosted-obsidian elevation (`#0B0E11`/`#10151B`/`#151C24`/`#1B2430`) with `inset 0 1px 0 rgba(230,242,238,0.10)` top rim; `theme/preview/` provides the interactive Ubuntu Desktop, Theme & **Section 06 Solace v3.6.0 Companion & 60 Hz Optical Reticle Studio** (16:9 / 9:16 / Dual-Monitor switcher, clickable top bar, Quick Settings, toast trigger, Dock, GDM3/Plymouth tabs, GTK4 5-state playground + WCAG readout, live 4-gauge Solace telemetry deck, and interactive `[0..1000]` VLM + Set-of-Mark optical reticle canvas).
- **`desktop/daehan_solace/` (`v3.6.0`)**: GTK4 (`gtk_window.py` + `widgets.py`) hosts the live unspoofed 4-gauge segmented telemetry deck & rolling sparklines (VRAM Reserve `>= 12%`, `10 ms` PSI, `32K RHT_INT8` KV Free %, Throughput `tok/s`, rendering honest `--` when offline/`None`), mode/safety pills, `27L ViT` visual grounding toggle, and `<think>` reasoning summary; `vision_capture.py` implements zero-disk-write pure-Python 24-bit BMP encoding (`daehan-core::image_codec` compatible), `sensory://screen` ring publishing, and fail-closed password-screen suppression; isolated GTK3/Cairo worker (`overlay_worker.py` + `overlay_cairo.py`) renders the 60 Hz click-through optical celadon S-arc + crimson/indigo dual-dot rotating reticle, spring-damped ripples, and pointer trail; `desktop/assets/daehan-solace.png` (`256x256` 3D RGBA PNG S-ribbon + Taegeuk icon, `<= 256 KB`).
