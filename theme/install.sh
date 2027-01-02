#!/usr/bin/env bash
set -euo pipefail

# DAEHAN-NAJEON-THEME: Safe Non-Destructive Installer
# HPE-BrainOS (DAEHAN v3.7.0) — Couture Ottchil & Optical Nacre
# Ubuntu 24.04.5 LTS / GNOME Shell 46.0
# Default mode is --user-only (zero sudo required). System boot/login changes
# (Plymouth + GDM3) require explicit --with-system opt-in.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/daehan-najeon"
BACKUP_ENV="$STATE_DIR/backup.env"

BG_DEST_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/backgrounds/daehan-najeon"
BG_PROPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/gnome-background-properties"
ICON_DEST_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/Daehan-Najeon"
TERM_DEST_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/daehan-najeon/terminal"
THEME_DEST_DIR="$HOME/.themes/Daehan-Najeon"
GTK4_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/gtk-4.0"
GTK3_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/gtk-3.0"

PLYMOUTH_DEST="/usr/share/plymouth/themes/daehan-najeon"
PLYMOUTH_BACKUP_DIR="/var/backups/daehan-najeon-plymouth"

DRY_RUN=0
WITH_SYSTEM=0
DING_TOP_LEFT=0
PORTRAIT_MODE=0
APPLY_GNOME_TERMINAL=0
APPLY_UBUNTU_DEFAULTS=0

usage() {
  cat <<'EOF'
Usage: install.sh [OPTIONS]

Installs the DAEHAN-Najeon Couture Ottchil & Optical Nacre desktop theme on
Ubuntu 24.04 / GNOME Shell 46 safely and idempotently.

Options:
  --dry-run                Print every planned file copy, symlink, gsettings/dconf change,
                           and optional system command without modifying the system
  --user-only              Install user-space assets only (default; no sudo required)
  --portrait               Set the active GNOME wallpaper to the 9:16 vertical portrait
                           edition (1080x1920; both landscape & portrait XMLs are installed)
  --apply-gnome-terminal   Also register the 'DAEHAN Couture' 16-color profile in GNOME Terminal
  --apply-ubuntu-defaults  Opt-in Ubuntu 24.04 / GNOME 46 user-space defaults & a11y setup
                           (invokes ubuntu-defaults/apply_ubuntu_defaults.sh without sudo)
  --with-system            Opt-in system-level install for Plymouth boot & GDM3 login
                           (requires sudo; backs up original system files first)
  --ding-top-left          Also set Ubuntu Desktop Icons NG (DING) start-corner to
                           'top-left' (default preserves current DING layout)
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --user-only) WITH_SYSTEM=0; shift ;;
    --portrait) PORTRAIT_MODE=1; shift ;;
    --apply-gnome-terminal) APPLY_GNOME_TERMINAL=1; shift ;;
    --apply-ubuntu-defaults) APPLY_UBUNTU_DEFAULTS=1; shift ;;
    --with-system) WITH_SYSTEM=1; shift ;;
    --ding-top-left) DING_TOP_LEFT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

log_info() { printf '[INFO] %s\n' "$*"; }
log_ok()   { printf '[OK] %s\n' "$*"; }
log_warn() { printf '[WARN] %s\n' "$*"; }
log_plan() { printf '[DRY-RUN] %s\n' "$*"; }

# Reject running user-space steps as root (prevents root-owned files in $HOME)
if [[ "${EUID:-$(id -u)}" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
  echo "[ERROR] Do not run theme/install.sh as root (would create root-owned files in \$HOME)." >&2
  echo "[ERROR] Run as your normal desktop user; pass --with-system to invoke sudo only for system steps." >&2
  exit 1
fi

ensure_dbus_session() {
  if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    local bus="/run/user/$(id -u)/bus"
    if [[ -S "$bus" ]]; then
      export DBUS_SESSION_BUS_ADDRESS="unix:path=${bus}"
    fi
  fi
}

uri_escape_path() {
  local raw="$1"
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe="/:@-._~"))' "$raw"
    return 0
  fi
  local out="$raw"
  out="${out//%/%25}"
  out="${out// /%20}"
  out="${out//#/%23}"
  out="${out//\?/%3F}"
  out="${out//\'/%27}"
  out="${out//\"/%22}"
  out="${out//&/%26}"
  printf '%s\n' "$out"
}

xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"
  s="${s//</&lt;}"
  s="${s//>/&gt;}"
  s="${s//\"/&quot;}"
  s="${s//\'/&apos;}"
  printf '%s\n' "$s"
}

gvariant_quote() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\'/\\\'}"
  printf "'%s'\n" "$s"
}

# ── Helper: gsettings & Extension Schema Discovery ───────────────────────────
HAS_GSETTINGS=0
if command -v gsettings >/dev/null 2>&1; then
  HAS_GSETTINGS=1
fi

find_user_theme_schemadir() {
  local d
  for d in \
    "$HOME/.local/share/gnome-shell/extensions/user-theme@gnome-shell-extensions.gcampax.github.com/schemas" \
    "/usr/share/gnome-shell/extensions/user-theme@gnome-shell-extensions.gcampax.github.com/schemas"; do
    if [[ -d "$d" ]]; then
      printf '%s\n' "$d"
      return 0
    fi
  done
  return 1
}

has_gsettings_schema() {
  local schema="$1"
  local schemadir="${2:-}"
  [[ "$HAS_GSETTINGS" -eq 1 ]] || return 1
  local schemas=""
  if [[ -n "$schemadir" ]]; then
    schemas="$(gsettings --schemadir "$schemadir" list-schemas 2>/dev/null || true)"
  else
    schemas="$(gsettings list-schemas 2>/dev/null || true)"
  fi
  [[ -n "$schemas" ]] && grep -Fxq -- "$schema" <<< "$schemas"
}

get_gsetting() {
  local schema="$1"
  local key="$2"
  local schemadir="${3:-}"
  if [[ -n "$schemadir" ]]; then
    gsettings --schemadir "$schemadir" get "$schema" "$key" 2>/dev/null || true
  else
    gsettings get "$schema" "$key" 2>/dev/null || true
  fi
}

set_gsetting() {
  local schema="$1"
  local key="$2"
  local value="$3"
  local schemadir="${4:-}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ -n "$schemadir" ]]; then
      log_plan "gsettings --schemadir $schemadir set $schema $key $value"
    else
      log_plan "gsettings set $schema $key $value"
    fi
    return 0
  fi
  if [[ -n "$schemadir" ]]; then
    gsettings --schemadir "$schemadir" set "$schema" "$key" "$value"
  else
    gsettings set "$schema" "$key" "$value"
  fi
}

record_backup_var() {
  local target_file="$1"
  local var_name="$2"
  local var_val="$3"
  printf '%s=%q\n' "$var_name" "$var_val" >> "$target_file"
}

USER_THEME_SCHEMADIR=""
USER_THEME_SCHEMADIR="$(find_user_theme_schemadir || true)"

# ── Step 1: Snapshot Current gsettings / dconf State (Idempotent) ────────────
snapshot_state() {
  ensure_dbus_session

  if [[ -f "$BACKUP_ENV" ]]; then
    log_info "Existing pre-theme backup preserved: $BACKUP_ENV"
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Create state snapshot: $BACKUP_ENV (gtk-theme, icon-theme, color-scheme, wallpaper, ubuntu-dock, ding, user-theme)"
    return 0
  fi

  mkdir -p "$STATE_DIR"
  local tmp_backup
  tmp_backup="$(mktemp "$STATE_DIR/backup.env.XXXXXX")"
  trap 'rm -f "${tmp_backup:-}"' RETURN

  cat > "$tmp_backup" <<'EOF'
# DAEHAN-NAJEON-THEME pre-install gsettings snapshot (auto-generated)
EOF

  if has_gsettings_schema "org.gnome.desktop.interface"; then
    record_backup_var "$tmp_backup" "ORIG_INTERFACE_THEME" "$(get_gsetting org.gnome.desktop.interface gtk-theme)"
    record_backup_var "$tmp_backup" "ORIG_ICON_THEME" "$(get_gsetting org.gnome.desktop.interface icon-theme)"
    record_backup_var "$tmp_backup" "ORIG_COLOR_SCHEME" "$(get_gsetting org.gnome.desktop.interface color-scheme)"
  fi

  if has_gsettings_schema "org.gnome.desktop.background"; then
    record_backup_var "$tmp_backup" "ORIG_BG_URI" "$(get_gsetting org.gnome.desktop.background picture-uri)"
    record_backup_var "$tmp_backup" "ORIG_BG_URI_DARK" "$(get_gsetting org.gnome.desktop.background picture-uri-dark)"
    record_backup_var "$tmp_backup" "ORIG_BG_OPTIONS" "$(get_gsetting org.gnome.desktop.background picture-options)"
  fi

  if has_gsettings_schema "org.gnome.shell.extensions.user-theme"; then
    record_backup_var "$tmp_backup" "ORIG_USER_THEME" "$(get_gsetting org.gnome.shell.extensions.user-theme name)"
  elif [[ -n "$USER_THEME_SCHEMADIR" ]] && has_gsettings_schema "org.gnome.shell.extensions.user-theme" "$USER_THEME_SCHEMADIR"; then
    record_backup_var "$tmp_backup" "ORIG_USER_THEME" "$(get_gsetting org.gnome.shell.extensions.user-theme name "$USER_THEME_SCHEMADIR")"
  fi

  if has_gsettings_schema "org.gnome.shell.extensions.dash-to-dock"; then
    record_backup_var "$tmp_backup" "ORIG_DOCK_CUSTOM_BG" "$(get_gsetting org.gnome.shell.extensions.dash-to-dock custom-background-color)"
    record_backup_var "$tmp_backup" "ORIG_DOCK_BG_COLOR" "$(get_gsetting org.gnome.shell.extensions.dash-to-dock background-color)"
    record_backup_var "$tmp_backup" "ORIG_DOCK_TRANS_MODE" "$(get_gsetting org.gnome.shell.extensions.dash-to-dock transparency-mode)"
    record_backup_var "$tmp_backup" "ORIG_DOCK_BG_OPACITY" "$(get_gsetting org.gnome.shell.extensions.dash-to-dock background-opacity)"
    record_backup_var "$tmp_backup" "ORIG_DOCK_DOTS_COLOR" "$(get_gsetting org.gnome.shell.extensions.dash-to-dock custom-theme-running-dots-color)"
    record_backup_var "$tmp_backup" "ORIG_DOCK_DOTS_BORDER" "$(get_gsetting org.gnome.shell.extensions.dash-to-dock custom-theme-running-dots-border-color)"
  fi

  if has_gsettings_schema "org.gnome.shell.extensions.ding"; then
    record_backup_var "$tmp_backup" "ORIG_DING_CORNER" "$(get_gsetting org.gnome.shell.extensions.ding start-corner)"
  fi

  chmod 0644 "$tmp_backup"
  mv -f "$tmp_backup" "$BACKUP_ENV"
  tmp_backup=""
  log_ok "Saved pre-theme gsettings snapshot: $BACKUP_ENV"
}

# ── Step 2: Landscape + Portrait Wallpapers, GNOME XML Entries & Dark Scheme ─
write_gnome_bg_xml() {
  local xml_path="$1"
  local display_name="$2"
  local img_path="$3"
  local esc_name esc_img
  esc_name="$(xml_escape "$display_name")"
  esc_img="$(xml_escape "$img_path")"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Write GNOME background entry $xml_path -> $img_path"
    return 0
  fi

  mkdir -p "$BG_PROPS_DIR"
  cat > "$xml_path" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE wallpapers SYSTEM "gnome-wp-list.dtd">
<wallpapers>
  <wallpaper deleted="false">
    <name>${esc_name}</name>
    <filename>${esc_img}</filename>
    <filename-dark>${esc_img}</filename-dark>
    <options>zoom</options>
    <shade_type>solid</shade_type>
    <pcolor>#080B0E</pcolor>
    <scolor>#080B0E</scolor>
  </wallpaper>
</wallpapers>
EOF
  chmod 0644 "$xml_path"
}

install_wallpapers() {
  local wp_src_dir="$SCRIPT_DIR/wallpapers"
  local landscape_name="daehan-najeon-dark-1920x1080.png"
  local portrait_name="daehan-najeon-dark-portrait-1080x1920.png"
  local primary_name="$landscape_name"
  if [[ "$PORTRAIT_MODE" -eq 1 ]]; then
    primary_name="$portrait_name"
  fi
  local primary_dest="$BG_DEST_DIR/$primary_name"
  local wp_ready=0

  if [[ ! -d "$wp_src_dir" ]]; then
    log_warn "Wallpaper directory not found ($wp_src_dir); skipping wallpaper copy."
  else
    local copied=0
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "mkdir -p $BG_DEST_DIR $BG_PROPS_DIR"
      local f
      for f in "$wp_src_dir"/daehan-najeon-dark-*.png; do
        [[ -f "$f" ]] || continue
        log_plan "cp $f -> $BG_DEST_DIR/$(basename "$f")"
        copied=$((copied + 1))
      done
    else
      mkdir -p "$BG_DEST_DIR" "$BG_PROPS_DIR"
      local f
      for f in "$wp_src_dir"/daehan-najeon-dark-*.png; do
        [[ -f "$f" ]] || continue
        install -m 0644 "$f" "$BG_DEST_DIR/$(basename "$f")"
        copied=$((copied + 1))
      done
      if (( copied > 0 )); then
        log_ok "Installed landscape + portrait wallpapers to $BG_DEST_DIR"
      fi
    fi

    if [[ -f "$wp_src_dir/$landscape_name" ]]; then
      write_gnome_bg_xml "$BG_PROPS_DIR/daehan-najeon.xml" "DAEHAN-Najeon Dark (16:9)" "$BG_DEST_DIR/$landscape_name"
    fi
    if [[ -f "$wp_src_dir/$portrait_name" ]]; then
      write_gnome_bg_xml "$BG_PROPS_DIR/daehan-najeon-portrait.xml" "DAEHAN-Najeon Dark Portrait (9:16)" "$BG_DEST_DIR/$portrait_name"
    fi

    if [[ ! -f "$wp_src_dir/$primary_name" ]]; then
      local fallback
      fallback="$(ls -1 "$wp_src_dir"/daehan-najeon-dark-*.png 2>/dev/null | head -n 1 || true)"
      if [[ -n "$fallback" ]]; then
        primary_dest="$BG_DEST_DIR/$(basename "$fallback")"
      fi
    fi

    if (( copied > 0 )) && { [[ "$DRY_RUN" -eq 1 ]] || [[ -f "$primary_dest" ]]; }; then
      wp_ready=1
    fi
  fi

  if [[ "$wp_ready" -eq 1 ]]; then
    if has_gsettings_schema "org.gnome.desktop.background"; then
      local escaped_uri gv_uri
      escaped_uri="file://$(uri_escape_path "$primary_dest")"
      gv_uri="$(gvariant_quote "$escaped_uri")"
      set_gsetting org.gnome.desktop.background picture-uri-dark "$gv_uri"
      set_gsetting org.gnome.desktop.background picture-uri "$gv_uri"
      set_gsetting org.gnome.desktop.background picture-options "'zoom'"
    else
      log_info "gsettings schema org.gnome.desktop.background unavailable; skipped wallpaper gsettings."
    fi
  else
    log_warn "No wallpaper installed; skipping wallpaper gsettings to avoid blank desktop."
  fi

  if has_gsettings_schema "org.gnome.desktop.interface"; then
    set_gsetting org.gnome.desktop.interface color-scheme "'prefer-dark'"
  fi
}

# ── Step 3: FreeDesktop Icon Theme & aliases.tsv Symlinks ────────────────────
install_icons() {
  local icon_src_dir="$SCRIPT_DIR/icons/Daehan-Najeon"
  local aliases_file="$icon_src_dir/aliases.tsv"

  if [[ ! -d "$icon_src_dir" ]]; then
    log_warn "Icon theme directory not found ($icon_src_dir); skipping icon installation."
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Clean stale $ICON_DEST_DIR/scalable and copy icon theme $icon_src_dir -> $ICON_DEST_DIR"
  else
    mkdir -p "$ICON_DEST_DIR"
    chmod -R u+w "$ICON_DEST_DIR" 2>/dev/null || true
    rm -rf "$ICON_DEST_DIR/scalable"
    cp -a "$icon_src_dir/." "$ICON_DEST_DIR/"
    chmod -R u+w "$ICON_DEST_DIR"
  fi

  if [[ -f "$aliases_file" ]]; then
    local link_count=0
    local subdir alias_stem target_filename alias_file sz
    while IFS=$'\t' read -r subdir alias_stem target_filename || [[ -n "${subdir:-}" ]]; do
      subdir="${subdir%$'\r'}"
      alias_stem="${alias_stem%$'\r'}"
      target_filename="${target_filename%$'\r'}"
      [[ -z "$subdir" || "$subdir" == \#* || "$subdir" == "subdir" ]] && continue
      [[ -z "$alias_stem" || -z "$target_filename" ]] && continue

      if [[ "$subdir" == "apps" || "$subdir" == "places" || "$subdir" == "status" ]]; then
        alias_file="${alias_stem%.png}"
        alias_file="${alias_file%.svg}.png"
        [[ "$alias_file" == "$target_filename" ]] && continue
        for sz in 48x48 64x64 128x128 256x256; do
          if [[ "$DRY_RUN" -eq 1 ]]; then
            link_count=$((link_count + 1))
          else
            mkdir -p "$ICON_DEST_DIR/$sz/$subdir"
            ln -sf "$target_filename" "$ICON_DEST_DIR/$sz/$subdir/$alias_file"
            link_count=$((link_count + 1))
          fi
        done
      else
        alias_file="${alias_stem%.svg}.svg"
        [[ "$alias_file" == "$target_filename" ]] && continue
        if [[ "$DRY_RUN" -eq 1 ]]; then
          link_count=$((link_count + 1))
        else
          mkdir -p "$ICON_DEST_DIR/$subdir"
          ln -sf "$target_filename" "$ICON_DEST_DIR/$subdir/$alias_file"
          link_count=$((link_count + 1))
        fi
      fi
    done < "$aliases_file"

    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "Materialize $link_count icon symlinks from $aliases_file into $ICON_DEST_DIR"
    else
      log_ok "Materialized $link_count icon symlinks from aliases.tsv"
    fi
  fi

  if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "gtk-update-icon-cache -f -t $ICON_DEST_DIR"
    else
      gtk-update-icon-cache -f -t "$ICON_DEST_DIR" >/dev/null 2>&1 || true
      log_ok "Updated icon cache: $ICON_DEST_DIR"
    fi
  fi

  if has_gsettings_schema "org.gnome.desktop.interface"; then
    set_gsetting org.gnome.desktop.interface icon-theme "'Daehan-Najeon'"
  fi
}

# ── Step 4: GTK4 / libadwaita 1.5 & GTK3 CSS (Zero Env-Var Hacks) ────────────
install_gtk_css_pair() {
  local label="$1"
  local src_css="$2"
  local dest_dir="$3"
  local backup_name="$4"
  local dest_css="$dest_dir/gtk.css"
  local backup_path="$STATE_DIR/$backup_name"

  if [[ ! -f "$src_css" ]]; then
    log_warn "Missing $label stylesheet: $src_css"
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ -f "$dest_css" ]] && ! grep -q "DAEHAN-NAJEON-THEME" "$dest_css" && [[ ! -f "$backup_path" ]]; then
      log_plan "Backup existing $dest_css -> $backup_path"
    fi
    log_plan "Install $src_css -> $dest_css"
    return 0
  fi

  mkdir -p "$dest_dir" "$STATE_DIR"
  if [[ -f "$dest_css" ]] && ! grep -q "DAEHAN-NAJEON-THEME" "$dest_css" && [[ ! -f "$backup_path" ]]; then
    cp -p "$dest_css" "$backup_path"
    log_ok "Backed up prior $label CSS: $backup_path"
  fi
  install -m 0644 "$src_css" "$dest_css"
  log_ok "Installed $label CSS: $dest_css"
}

# ── Step 5: GNOME Shell 46 Theme (~/.themes/Daehan-Najeon) ───────────────────
install_gnome_shell_theme() {
  local gs_src_dir="$SCRIPT_DIR/gnome-shell"

  if [[ ! -f "$gs_src_dir/gnome-shell.css" || ! -f "$gs_src_dir/index.theme" ]]; then
    log_warn "GNOME Shell theme source files missing in $gs_src_dir; skipping GNOME Shell theme."
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Install GNOME Shell theme -> $THEME_DEST_DIR/gnome-shell/ (plus index.theme, gtk-3.0, gtk-4.0)"
  else
    mkdir -p "$THEME_DEST_DIR/gnome-shell" "$THEME_DEST_DIR/gtk-3.0" "$THEME_DEST_DIR/gtk-4.0"
    install -m 0644 "$gs_src_dir/gnome-shell.css" "$THEME_DEST_DIR/gnome-shell/gnome-shell.css"
    install -m 0644 "$gs_src_dir/index.theme" "$THEME_DEST_DIR/gnome-shell/index.theme"
    install -m 0644 "$gs_src_dir/index.theme" "$THEME_DEST_DIR/index.theme"
    [[ -f "$SCRIPT_DIR/gtk-3.0/gtk.css" ]] && install -m 0644 "$SCRIPT_DIR/gtk-3.0/gtk.css" "$THEME_DEST_DIR/gtk-3.0/gtk.css"
    [[ -f "$SCRIPT_DIR/gtk-4.0/gtk.css" ]] && install -m 0644 "$SCRIPT_DIR/gtk-4.0/gtk.css" "$THEME_DEST_DIR/gtk-4.0/gtk.css"
    log_ok "Installed GNOME Shell theme bundle to $THEME_DEST_DIR"
  fi

  local ext_id="user-theme@gnome-shell-extensions.gcampax.github.com"
  local ext_installed=0
  if [[ -d "$HOME/.local/share/gnome-shell/extensions/$ext_id" || -d "/usr/share/gnome-shell/extensions/$ext_id" ]]; then
    ext_installed=1
  elif command -v gnome-extensions >/dev/null 2>&1 && gnome-extensions info "$ext_id" >/dev/null 2>&1; then
    ext_installed=1
  fi

  if [[ "$ext_installed" -eq 1 ]]; then
    if command -v gnome-extensions >/dev/null 2>&1; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log_plan "gnome-extensions enable $ext_id"
      else
        gnome-extensions enable "$ext_id" >/dev/null 2>&1 || true
      fi
    fi

    if has_gsettings_schema "org.gnome.shell.extensions.user-theme"; then
      set_gsetting org.gnome.shell.extensions.user-theme name "'Daehan-Najeon'"
    elif [[ -n "$USER_THEME_SCHEMADIR" ]] && has_gsettings_schema "org.gnome.shell.extensions.user-theme" "$USER_THEME_SCHEMADIR"; then
      set_gsetting org.gnome.shell.extensions.user-theme name "'Daehan-Najeon'" "$USER_THEME_SCHEMADIR"
    fi
  else
    log_info "GNOME Shell extension '$ext_id' is not installed (optional: sudo apt install gnome-shell-extensions)."
  fi
}

# ── Step 6: Ubuntu Dock dconf Sync ───────────────────────────────────────────
configure_ubuntu_dock() {
  if ! has_gsettings_schema "org.gnome.shell.extensions.dash-to-dock"; then
    log_info "Schema org.gnome.shell.extensions.dash-to-dock not present; skipping Ubuntu Dock sync."
    return 0
  fi

  set_gsetting org.gnome.shell.extensions.dash-to-dock custom-background-color "true"
  set_gsetting org.gnome.shell.extensions.dash-to-dock background-color "'#10161D'"
  set_gsetting org.gnome.shell.extensions.dash-to-dock transparency-mode "'FIXED'"
  set_gsetting org.gnome.shell.extensions.dash-to-dock background-opacity "0.88"
  set_gsetting org.gnome.shell.extensions.dash-to-dock custom-theme-running-dots-color "'#4FD1BE'"
  set_gsetting org.gnome.shell.extensions.dash-to-dock custom-theme-running-dots-border-color "'#D8C292'"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    log_ok "Synced Ubuntu Dock colors with DAEHAN Couture Ottchil palette"
  fi
}

# ── Step 6b: Couture 16-Color Terminal Themes (Ghostty / Kitty / Alacritty / GNOME) ──
install_terminal_themes() {
  local term_src_dir="$SCRIPT_DIR/terminal"
  if [[ ! -d "$term_src_dir" ]]; then
    log_info "Terminal theme directory not found ($term_src_dir); skipping terminal themes."
    return 0
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Copy terminal theme presets $term_src_dir -> $TERM_DEST_DIR"
  else
    mkdir -p "$TERM_DEST_DIR"
    local tf
    for tf in \
      daehan-couture.ghostty \
      daehan-couture.kitty.conf \
      daehan-couture.alacritty.toml; do
      if [[ -f "$term_src_dir/$tf" ]]; then
        install -m 0644 "$term_src_dir/$tf" "$TERM_DEST_DIR/$tf"
      fi
    done
    if [[ -f "$term_src_dir/apply_gnome_terminal.sh" ]]; then
      install -m 0755 "$term_src_dir/apply_gnome_terminal.sh" "$TERM_DEST_DIR/apply_gnome_terminal.sh"
    fi
    log_ok "Installed Couture terminal presets to $TERM_DEST_DIR"
  fi

  if [[ "$APPLY_GNOME_TERMINAL" -eq 1 && -f "$term_src_dir/apply_gnome_terminal.sh" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      bash "$term_src_dir/apply_gnome_terminal.sh" --dry-run
    else
      bash "$term_src_dir/apply_gnome_terminal.sh"
    fi
  fi
}

# ── Step 7: Optional DING Start-Corner (--ding-top-left) ─────────────────────
configure_ding() {
  if [[ "$DING_TOP_LEFT" -ne 1 ]]; then
    log_info "Preserving existing DING desktop icon layout (pass --ding-top-left to change)."
    return 0
  fi
  if has_gsettings_schema "org.gnome.shell.extensions.ding"; then
    set_gsetting org.gnome.shell.extensions.ding start-corner "'top-left'"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      log_ok "Set DING start-corner to 'top-left'"
    fi
  else
    log_info "Schema org.gnome.shell.extensions.ding not present; skipped --ding-top-left."
  fi
}

# ── Step 7b: Opt-In Ubuntu 24.04 / GNOME 46 User Defaults (Zero Sudo) ────────
install_ubuntu_defaults() {
  [[ "$APPLY_UBUNTU_DEFAULTS" -eq 1 ]] || return 0
  local ubuntu_apply="$SCRIPT_DIR/ubuntu-defaults/apply_ubuntu_defaults.sh"
  if [[ ! -f "$ubuntu_apply" ]]; then
    log_warn "Ubuntu defaults installer not found ($ubuntu_apply); skipping."
    return 0
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "bash $ubuntu_apply --dry-run"
    bash "$ubuntu_apply" --dry-run
  else
    bash "$ubuntu_apply"
  fi
}

# ── Step 8: Opt-In System Install (Plymouth + GDM3, requires sudo) ───────────
install_system_layer() {
  local plymouth_src="$SCRIPT_DIR/plymouth/daehan-najeon"
  local gdm_apply="$SCRIPT_DIR/gdm3/apply_gdm3.sh"

  log_warn "System-level installation (--with-system) modifies Plymouth boot splash and GDM3 login theme."

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "sudo rm -rf /usr/share/icons/Daehan-Najeon /usr/share/themes/Daehan-Najeon"
    log_plan "sudo install -d -m 0755 $PLYMOUTH_DEST $PLYMOUTH_BACKUP_DIR"
    log_plan "sudo install -m 0644 $plymouth_src/* $PLYMOUTH_DEST/"
    log_plan "Record original default.plymouth alternative to $PLYMOUTH_BACKUP_DIR/original.txt"
    log_plan "sudo update-alternatives --install /usr/share/plymouth/themes/default.plymouth default.plymouth $PLYMOUTH_DEST/daehan-najeon.plymouth 200"
    log_plan "sudo update-alternatives --set default.plymouth $PLYMOUTH_DEST/daehan-najeon.plymouth"
    log_plan "sudo update-initramfs -u"
    log_plan "bash $gdm_apply --dry-run"
    if [[ -f "$gdm_apply" ]]; then
      bash "$gdm_apply" --dry-run || true
    fi
    return 0
  fi

  local SUDO=""
  if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    if ! command -v sudo >/dev/null 2>&1; then
      echo "[ERROR] --with-system requires root privileges (sudo not found)." >&2
      exit 1
    fi
    SUDO="sudo"
  fi

  $SUDO rm -rf /usr/share/icons/Daehan-Najeon /usr/share/themes/Daehan-Najeon
  log_ok "Cleaned stale /usr/share/icons/Daehan-Najeon and /usr/share/themes/Daehan-Najeon (if present)"

  if [[ -d "$plymouth_src" ]]; then
    if ! command -v update-alternatives >/dev/null 2>&1; then
      log_warn "update-alternatives not found; skipping Plymouth installation."
    else
      $SUDO install -d -m 0755 "$PLYMOUTH_DEST" "$PLYMOUTH_BACKUP_DIR"
      local cur_plymouth=""
      cur_plymouth="$(update-alternatives --query default.plymouth 2>/dev/null | awk '/^Value: /{print $2; exit}' || true)"
      if [[ ! -f "$PLYMOUTH_BACKUP_DIR/original.txt" && -n "$cur_plymouth" ]]; then
        printf '%s\n' "$cur_plymouth" | $SUDO tee "$PLYMOUTH_BACKUP_DIR/original.txt" >/dev/null
        $SUDO chmod 0644 "$PLYMOUTH_BACKUP_DIR/original.txt"
      fi

      local pfile
      for pfile in "$plymouth_src"/*; do
        [[ -f "$pfile" ]] || continue
        $SUDO install -m 0644 "$pfile" "$PLYMOUTH_DEST/$(basename "$pfile")"
      done

      $SUDO update-alternatives --install \
        /usr/share/plymouth/themes/default.plymouth default.plymouth \
        "$PLYMOUTH_DEST/daehan-najeon.plymouth" 200
      $SUDO update-alternatives --set default.plymouth \
        "$PLYMOUTH_DEST/daehan-najeon.plymouth"
      if ! $SUDO update-initramfs -u; then
        log_warn "update-initramfs -u failed; rolling back default.plymouth alternative."
        if [[ -n "$cur_plymouth" ]]; then
          $SUDO update-alternatives --set default.plymouth "$cur_plymouth" || true
        else
          $SUDO update-alternatives --remove default.plymouth "$PLYMOUTH_DEST/daehan-najeon.plymouth" || true
        fi
        exit 1
      fi
      log_ok "Installed Plymouth theme 'daehan-najeon' and rebuilt initramfs."
    fi
  else
    log_warn "Plymouth source directory not found ($plymouth_src); skipping Plymouth."
  fi

  if [[ -f "$gdm_apply" ]]; then
    $SUDO bash "$gdm_apply"
  else
    log_warn "GDM3 installer not found ($gdm_apply); skipping GDM3."
  fi
}

# ── Main Execution Flow ──────────────────────────────────────────────────────
log_info "DAEHAN-Najeon installer starting (dry-run=$DRY_RUN, portrait=$PORTRAIT_MODE, ubuntu-defaults=$APPLY_UBUNTU_DEFAULTS, with-system=$WITH_SYSTEM)"

snapshot_state
install_wallpapers
install_icons
install_gtk_css_pair "GTK4/libadwaita" "$SCRIPT_DIR/gtk-4.0/gtk.css" "$GTK4_DIR" "gtk-4.0.gtk.css.bak"
install_gtk_css_pair "GTK3" "$SCRIPT_DIR/gtk-3.0/gtk.css" "$GTK3_DIR" "gtk-3.0.gtk.css.bak"
install_gnome_shell_theme
configure_ubuntu_dock
install_terminal_themes
configure_ding
install_ubuntu_defaults

if [[ "$WITH_SYSTEM" -eq 1 ]]; then
  install_system_layer
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_ok "Dry-run complete. Zero files or system settings were modified."
else
  log_ok "DAEHAN-Najeon theme installation complete. Log out/in (or restart apps) to see all changes."
fi
