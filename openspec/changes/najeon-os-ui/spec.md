# OpenSpec Change: `najeon-os-ui` — DAEHAN-Najeon Korean Mother-of-Pearl OS Identity & Desktop Theme

- **Status**: Approved (`T2-Design` UX pre-audit passed with `B-01..N-02` remediations locked)
- **Target OS**: Ubuntu 24.04.5 LTS · GNOME Shell 46.0 · libadwaita 1.5 / GTK4 / GTK3 · Plymouth · GDM3 (`daehan-4070s`, `1920x1080`)
- **Non-Goal / Invariant**: **Pure visual/theme layer only.** Zero edits to Rust crates (`crates/`), systemd BrainOS daemons, or existing Linux app logic.

## 1. Deliverables & Disjoint Ownership Boundaries

### Track A — `svg-icons` (Brand Vectors, Master Wallpaper PNG, FreeDesktop Icon Theme)
- `branding/svg/daehan-logo-hero.svg` (512x512, centered Taegeuk, faceted Phoenix nacre sheen + luminous reflection glow, `<24 KB`)
- `branding/svg/daehan-logo-48.svg` (48x48, `<=14` facets, gold stroke `>=1.25px`, no blur filter, `<8 KB`)
- `branding/svg/daehan-logo-symbolic.svg` (16x16, monochrome `currentColor`, `<=4` feather islands + Taegeuk `1.0`/`0.45` opacity, `<3 KB`)
- `scripts/build_wallpaper_assets.py` + generated outputs in `theme/wallpapers/`:
  - `daehan-najeon-dark-1920x1080.png` (lossless 1080p PNG from approved concept, `±1.5/255` blue-noise dithering, soft bottom-right DING vignette `lum<=75`)
  - `daehan-najeon-gdm-blur.png` (darkened blurred obsidian backdrop for GDM3)
  - `theme/plymouth/daehan-najeon/daehan-logo.png` & `watermark.png` (clean rasterized PNGs from `daehan-logo-hero.svg` / `logo_phoenix_taegeuk_v2_nacre_glow.jpg` with clean dark obsidian blend)
- `theme/icons/Daehan-Najeon/`:
  - `index.theme` (`Name=Daehan-Najeon`, `Inherits=Adwaita,hicolor`, `scalable` + `symbolic` directories)
  - `scalable/apps/*.svg` (>=22 core Linux desktop app icons + Snap/Ubuntu 24.04 aliases via symlinks or clean alias files, 5-category traditional Najeon accents, `<12 KB` each)
  - `scalable/places/*.svg` (>=8 folder/place icons WITHOUT outer squircle baseplate)
  - `scalable/status/*.svg` & `symbolic/apps/*.svg` & `symbolic/status/*.svg` (>=12 crisp `16x16` symbolic icons including `distributor-logo-symbolic` and `view-app-grid-symbolic`)

### Track B — `gnome-gtk-boot-theme` (GNOME 46, GTK4/GTK3, Plymouth, GDM3, Safe Install/Rollback)
- `theme/gtk-4.0/gtk.css` (libadwaita 1.5 full `@define-color` overrides including `sidebar_bg_color`, `secondary_sidebar_bg_color`, `#0B0E11` `@accent_fg_color`, `#E26D67` `@error_color`, `#4A5D6E` interactive border)
- `theme/gtk-3.0/gtk.css` (GTK3 obsidian lacquer dark parity)
- `theme/gnome-shell/gnome-shell.css` & `theme/gnome-shell/index.theme` (GNOME Shell 46 top bar, Ubuntu Dock, Quick Settings, OSD, Calendar, Notifications, Overview, App Grid)
- `theme/plymouth/daehan-najeon/daehan-najeon.plymouth` + `daehan-najeon.script` (or `two-step` static PNG + `2px` celadon-gold progress bar, `#0B0E11` background, zero alpha-breathing flicker)
- `theme/gdm3/daehan-gdm3.css` + `theme/gdm3/apply_gdm3.sh` + `theme/gdm3/restore_gdm3.sh` (timestamped backup of Yaru/GNOME `gnome-shell-theme.gresource`, safe compile/patch with `0644` permissions, exact restore)
- `theme/install.sh` (`--dry-run` default-safe preview, `--user-only` for wallpaper + icon theme + GTK4/GTK3 + GNOME Shell + `ubuntu-dock` dconf + DING `top-left` option, `--with-system` opt-in for `sudo` Plymouth + GDM3)
- `theme/uninstall.sh` (idempotent full rollback restoring prior `gsettings`/`dconf` snapshot, GTK CSS backups, and optional `--with-system` Plymouth/GDM3 restoration)

### Track C — `ui-preview-qa` (Interactive Preview Catalog + Automated E2 Verification)
- `theme/preview/index.html` (offline-safe standalone desktop mockup + 16/24/48/128px SVG icon matrix + 3-tier Logo showcase + GTK4/GNOME widget 5-state showcase + Plymouth/GDM3 visual preview)
- `scripts/verify_theme_e2.py` (automated `E2` gate verifying: all SVG XML well-formedness, `viewBox` integrity, size budgets `<24KB`/`<12KB`/`<8KB`/`<3KB`, zero banned purple/magenta slop colors, WCAG AA contrast check on `DESIGN.md`/CSS tokens, wallpaper resolution `>=1920x1080` + bottom-right luminance `<=75` + banding check, `index.theme` directory integrity, bash syntax check on `install.sh`/`uninstall.sh`/`gdm3/*.sh`)

## 2. Verification Criteria
- **`E2` (Autonomous Local Gate)**:
  1. `python scripts/verify_theme_e2.py` -> exit `0`, `0` failures
  2. `python D:\Plugins\agy-tools\ui_probe.py theme/preview/index.html` -> exit `0`, `0` physical/layout/contrast defects
  3. `python scripts/t0_boundary_check.py` -> exit `0` (confirms zero regressions to Rust OS workspace)
- **`E3` (Target `daehan-4070s` Gate — Requires Explicit User Approval Before Mutation)**:
  1. `ssh daehan-4070s` `bash theme/install.sh --dry-run` -> clean plan, zero errors
  2. Upon user approval: `bash theme/install.sh --user-only` (and `--with-system` if approved) -> verify active `gsettings`, `gtk-update-icon-cache`, visual screenshot capture, and `uninstall.sh` rollback integrity.
