# DAEHAN-SAEBYEOK OS Design System (`DESIGN.md`)

> Visual identity, master sculptural emblem, dual-mode landscape (`16:9`) + portrait (`9:16`) wallpapers, and Ubuntu 24.04.5 LTS / GNOME Shell 46.0 desktop (`theme/`) & companion (`desktop/daehan_solace/`) specification for **HPE-BrainOS — DAEHAN-SAEBYEOK (대한-새벽) S3**.
> Direction: **S3 — 5-Axis CNC Space-Black Titanium × Dichroic Daybreak Sapphire Prism (Dual Mode: 어슴새벽 Pre-Dawn Dark & 갓밝이 Daybreak Light)**.
> Pure visual/theme layer only: zero edits to Rust OS runtime crates (`crates/`).

## 1. Dual-Mode Elevation & WCAG 2.2 AA/AAA Token Matrix

### 1.1 어슴새벽 (`Pre-Dawn Dark`, Default `gtk.css` = `gtk-dark.css`)

| Token | Value | Contrast / Usage Rule |
|---|---|---|
| `bg-0` (Titanium Void) | `#06090E` | Root canvas, Plymouth boot backdrop, GNOME top bar (`rgba(6,9,14,0.88)`), terminal void |
| `bg-1` (CNC Surface 1) | `#0C121B` | GTK view/sidebar/entry floor, Solace telemetry deck frame, card base |
| `bg-2` (CNC Surface 2) | `#121A26` | GTK headerbar/card/dialog, GNOME Quick Settings & modal surface, Solace gauge cells |
| `bg-3` (CNC Elevated) | `#1A2535` | Popover, hover plate, active tab, elevated pill (`inset 0 1px 0 rgba(238,245,250,0.11)` rim) |
| `fg-1` (Frost Pearl Ink) | `#EEF5FA` | Primary text on `bg-0`..`bg-3` (`18.11:1` on `bg-0`, `14.03:1` on `bg-3` WCAG AAA) |
| `fg-2` (Steel Mist Ink) | `#9FB2C4` | Secondary labels, captions, placeholders (`8.62:1` on `bg-1`, `8.02:1` on `bg-2` WCAG AAA) |
| `fg-muted` (Titanium Muted) | `#7F94A8` | Tertiary metadata, disabled labels (`6.00:1` on `bg-1`, `4.93:1` on `bg-3` WCAG AA) |
| `border-hairline` | `#223044` | 1px CNC bevel structural divider between tonal surfaces |
| `border-interactive` | `#58728F` | Input fields, unfocused buttons, checkboxes, toggle outlines |
| `accent-sapphire` (`@accent_bg_color`, `ACCENT_JADE` alias) | `#66ECE0` | Ice-Cyan Sapphire: focus ring (`2px`), active toggle/tab, Dock running dot, optical reticle S-arc |
| `accent-sapphire-deep` (`ACCENT_JADE_DEEP` alias) | `#35C8BC` | Pressed primary CTA fill & progress start gradient (`9.63:1` with `#06090E` ink) |
| `accent-fg` (`@accent_fg_color`) | `#06090E` | **Mandatory dark ink on `#66ECE0` (`13.90:1` AAA) & `#FFA46E` (`10.24:1` AAA) — NEVER white text** |
| `accent-sunrise` (`ACCENT_GOLD` alias) | `#FFA46E` | Sunrise Peach-Amber: hairline inlay trim, top dialog bevel, gimbal ring, progress end-cap |
| `status-ok` / `warn` / `err` / `stale` | `#5BE3B6` / `#F2B866` / `#EB6A5E` / `#7F94A8` | Operational telemetry & fail-closed badges (`>= 6.0:1` on `bg-1`; `#06090E` ink on filled badges) |

### 1.2 갓밝이 (`Daybreak Light`, `gtk-light.css`)

| Token | Value | Contrast / Usage Rule |
|---|---|---|
| `bg-0` (Daybreak Mist) | `#EBF1F6` | Root window canvas, desktop backdrop tone |
| `bg-1` (Porcelain Surface 1) | `#F3F7FA` | GTK view/sidebar/entry floor, terminal canvas |
| `bg-2` (Pure Daylight Surface 2) | `#FFFFFF` | GTK headerbar/card/dialog, elevated popover surface |
| `bg-3` (CNC Cool Aluminum 3) | `#DCE6EF` | Hover plate, active tab well, progress trough, pressed control well |
| `fg-1` (Deep Titanium Ink) | `#0E1722` | Primary text (`15.84:1` on `bg-0`, `16.74:1` on `bg-1`, `18.04:1` on `bg-2` WCAG AAA) |
| `fg-2` (Slate Graphite Ink) | `#3D5063` | Secondary labels, captions (`7.30:1` on `bg-0`, `7.72:1` on `bg-1` WCAG AAA) |
| `fg-muted` (Muted Slate) | `#52667A` | Tertiary labels, disabled text (`5.21:1` on `bg-0`, `5.51:1` on `bg-1` WCAG AA) |
| `border-hairline` | `#C7D5E2` | 1px machined aluminum structural divider |
| `border-interactive` | `#637B92` | Input fields, unfocused buttons, checkboxes, toggle outlines |
| `accent-sapphire` (`@accent_bg_color`) | `#0D6B68` | Condensed Sapphire Teal: primary CTA (`6.33:1` with `#FFFFFF` ink AA+), focus ring (`2px`), active tab |
| `accent-fg` (`@accent_fg_color`) | `#FFFFFF` | **Mandatory white ink on `#0D6B68` (`6.33:1` AA+) & `#9A4E18` (`6.04:1` AA+)** |
| `accent-sunrise` | `#9A4E18` | Condensed Sunrise Bronze: inlay accent, hover/tab highlight (`5.61:1` on `#F3F7FA` AA+) |
| `status-ok` / `warn` / `err` / `stale` | `#0F6E52` / `#8F5310` / `#B82E26` / `#52667A` | Semantic status tokens (`>= 5.6:1` on `#F3F7FA` AA+; `#FFFFFF` ink on filled badges) |

### 1.3 Typography, Spacing & Motion
- **Font Stack**: `"Inter", "Noto Sans CJK KR", "Ubuntu Sans", sans-serif` + `"JetBrains Mono", "Ubuntu Mono", monospace` (offline-safe; `word-break: keep-all`).
- **Tabular Figures**: `font-feature-settings: "tnum" 1;` strictly scoped to `.numeric`, clocks, spinbuttons, progressbars, scales, and telemetry readouts.
- **Spacing / Radius / Motion**: `4 / 8 / 16 / 24 px` · `radius 6 / 10 / 14 px` · `<= 150ms ease-out` (`prefers-reduced-motion`).

## 2. Five-State Discipline, Invariants & Zero-Purple Law
- **Five States**: Every interactive control differentiates `Default`, `Hover`, `Focus` (`2px solid` Sapphire outline), `Active/Checked` (Sapphire fill + high-contrast ink), and `Disabled` (muted slate).
- **Zero Purple/Magenta Law**: Every CSS, SVG, terminal profile, script, and PNG MUST contain **0** hex tokens and **0** opaque pixels in HSV `265°..335°` (`S >= 0.25, V >= 0.20`) and **0** explicit banned purple/magenta hexes.
- **Terminal ANSI Magenta Mapping (5 / 13)**:
  - **Pre-Dawn Dark**: ANSI 5 = `#F08264` (`H=12.9°`, `7.67:1`), ANSI 13 = `#FFB094` (`H=15.7°`, `11.29:1`).
  - **Daybreak Light**: ANSI 5 = `#A83E24` (`H=11.8°`, `5.77:1`), ANSI 13 = `#8F311A` (`H=11.8°`, `7.43:1`).
- **Transparent Window Invariant**: GTK3 and GTK4 MUST preserve `background: transparent; background-color: transparent; background-image: none; box-shadow: none;` for `window.desktopwindow`, `window.background.desktopwindow`, and `window.solace-overlay`.
- **Zero `GTK_THEME` Hacking**: Never `export GTK_THEME` in any shell script, desktop entry, or runtime code.

## 3. Master Emblem, Dual-Mode Wallpapers & Icon Theme

### 3.1 Master Sculptural Emblem (`branding/`)
- Exports: `branding/png/daehan-logo-{512,256,128,48}.png` (RGBA cutout, 4 corners `alpha == 0`), `branding/svg/{daehan-logo-hero,daehan-logo-48,daehan-readme-banner}.svg`, `branding/svg/daehan-logo-symbolic.svg` (`< 3 KB` precision `currentColor` monochrome S3 prism S-ribbon + dual-core Taegeuk), and `theme/plymouth/daehan-najeon/{daehan-logo,watermark}.png`.

### 3.2 Dual-Mode Landscape (`16:9`) & Portrait (`9:16`) Wallpapers (`theme/wallpapers/`)
- **Pre-Dawn Dark**: `saebyeok-s3-dark-1920x1080.png`, `saebyeok-s3-dark-2560x1440.png` (plus `daehan-najeon-dark-{1920x1080,2560x1440,portrait-1080x1920,portrait-1440x2560}.png` & `daehan-najeon-gdm-blur*.png`).
- **Daybreak Light**: `saebyeok-s3-light-1920x1080.png`, `saebyeok-s3-light-2560x1440.png`, `saebyeok-s3-light-portrait-1080x1920.png`, `saebyeok-s3-light-portrait-1440x2560.png`.
- **Atomic Dual-Mode Switcher (`theme/bin/saebyeok-theme`)**:
  - Installed to `~/.local/bin/saebyeok-theme` by `theme/install.sh`.
  - Supports `saebyeok-theme dark | light | toggle | status` and `--dry-run`.
  - Atomically replaces `~/.config/gtk-4.0/gtk.css` and `~/.config/gtk-3.0/gtk.css` from installed `gtk-dark.css` / `gtk-light.css`, syncs GNOME `color-scheme` (`'prefer-dark'` / `'default'`), `picture-uri-dark` (`saebyeok-s3-dark-2560x1440.png`), `picture-uri` (`saebyeok-s3-light-2560x1440.png`), and Ubuntu Dock palette when `gsettings` is available.

### 3.3 FreeDesktop Icon Theme (`theme/icons/Daehan-Najeon/`)
- `index.theme` (`Inherits=Adwaita,hicolor`), **69 4-resolution 3D RGBA PNG master icons** (`51 apps` + `14 places/drives` + `4 status` across `48x48`, `64x64`, `128x128`, `256x256` = **276 RGBA PNGs**) + `aliases.tsv` symlink materialization across all 4 sizes by `theme/install.sh`, plus **12 precision `currentColor` monochrome SVGs** (`< 4 KB` each) in `symbolic/{apps,status}` (**81 total icons**) tuned to S3 CNC titanium & prism chamfer geometry.

## 4. Internal Surfaces: `theme/` & `desktop/daehan_solace/`
- **`theme/{gtk-4.0,gtk-3.0}`**: Complete dual-mode stylesheets (`gtk.css` = `gtk-dark.css`, plus `gtk-light.css`) with CNC titanium bevel rims, 5-state controls, DING/Solace transparency invariant, and GTK3/GTK4 `font-feature-settings: "tnum" 1;`.
- **`theme/{gnome-shell,gdm3,plymouth}`**: S3 Pre-Dawn Space-Black Titanium shell panel (`rgba(6,9,14,0.88)`), Quick Settings (`#121A26`/`#1A2535`), Sapphire (`#66ECE0`) + Sunrise (`#FFA46E`) highlights, GDM3 login card with Sunrise top bevel, and static crisp Plymouth boot splash (`#06090E` void + 2px Sapphire-to-Sunrise progress hairline).
- **`theme/terminal/`**: Dual-mode profiles for Ghostty (`saebyeok-s3-{dark,light}.ghostty`), Kitty (`saebyeok-s3-{dark,light}.kitty.conf`), Alacritty (`saebyeok-s3-{dark,light}.alacritty.toml`), and GNOME Terminal (`apply_gnome_terminal.sh`).
- **`desktop/daehan_solace/`**: Preserves 100% constant compatibility (`BG_0..BG_3`, `ACCENT_JADE`, `ACCENT_GOLD`, `NAJEON_COLORS`, `NAJEON_GTK4_CSS`) while adopting S3 Pre-Dawn Dark tokens (`#06090E`, `#0C121B`, `#121A26`, `#1A2535`, `#66ECE0`, `#FFA46E`, `#5BE3B6`, `#F2B866`, `#EB6A5E`).
