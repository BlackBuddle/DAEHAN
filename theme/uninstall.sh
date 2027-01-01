#!/usr/bin/env bash
set -euo pipefail

# DAEHAN-NAJEON-THEME | DAEHAN-SAEBYEOK-S3: Idempotent Full Rollback Uninstaller
# Restores prior gsettings/dconf snapshot from ~/.local/state/daehan-najeon/backup.env,
# restores or removes GTK4/GTK3 dual-mode CSS, removes saebyeok-theme CLI and
# terminal/icon/shell/wallpaper assets, and optionally reverts system Plymouth & GDM3.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/daehan-najeon"
BACKUP_ENV="$STATE_DIR/backup.env"
MODE_FILE="$STATE_DIR/mode"

BG_DEST_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/backgrounds/daehan-najeon"
BG_PROPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/gnome-background-properties"
ICON_DEST_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/Daehan-Najeon"
THEME_DEST_DIR="$HOME/.themes/Daehan-Najeon"
GTK4_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/gtk-4.0"
GTK3_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/gtk-3.0"
SWITCHER_BIN="$HOME/.local/bin/saebyeok-theme"
TERMINAL_DEST_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/daehan-saebyeok"

PLYMOUTH_DEST="/usr/share/plymouth/themes/daehan-najeon"
PLYMOUTH_BACKUP_DIR="/var/backups/daehan-najeon-plymouth"

DRY_RUN=0
WITH_SYSTEM=0

usage() {
  cat <<'EOF'
Usage: uninstall.sh [OPTIONS]

Reverts the DAEHAN-SAEBYEOK S3 desktop theme cleanly and idempotently.

Options:
  --dry-run      Print every planned restore/removal without modifying the system
  --user-only    Restore user-space theme settings & files only (default)
  --with-system  Also restore Plymouth default alternative and original GDM3
                 gresource (requires sudo)
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --user-only)
      WITH_SYSTEM=0
      shift
      ;;
    --with-system)
      WITH_SYSTEM=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

log_info() { printf '[INFO] %s\n' "$*"; }
log_ok()   { printf '[OK] %s\n' "$*"; }
log_warn() { printf '[WARN] %s\n' "$*"; }
log_plan() { printf '[DRY-RUN] %s\n' "$*"; }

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
  if [[ -n "$schemadir" ]]; then
    gsettings --schemadir "$schemadir" list-schemas 2>/dev/null | grep -Fxq "$schema"
  else
    gsettings list-schemas 2>/dev/null | grep -Fxq "$schema"
  fi
}

restore_gsetting() {
  local schema="$1"
  local key="$2"
  local value="${3:-}"
  local schemadir="${4:-}"
  [[ -n "$value" ]] || return 0
  has_gsettings_schema "$schema" "$schemadir" || return 0

  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ -n "$schemadir" ]]; then
      log_plan "gsettings --schemadir $schemadir set $schema $key $value"
    else
      log_plan "gsettings set $schema $key $value"
    fi
    return 0
  fi

  if [[ -n "$schemadir" ]]; then
    gsettings --schemadir "$schemadir" set "$schema" "$key" "$value" || true
  else
    gsettings set "$schema" "$key" "$value" || true
  fi
}

USER_THEME_SCHEMADIR=""
USER_THEME_SCHEMADIR="$(find_user_theme_schemadir || true)"

# ── Step 1: Restore gsettings Snapshot ───────────────────────────────────────
restore_state() {
  if [[ ! -f "$BACKUP_ENV" ]]; then
    log_info "No gsettings snapshot found at $BACKUP_ENV; skipping gsettings restore."
    return 0
  fi

  # shellcheck disable=SC1090
  source "$BACKUP_ENV"

  restore_gsetting org.gnome.desktop.interface gtk-theme "${ORIG_INTERFACE_THEME:-}"
  restore_gsetting org.gnome.desktop.interface icon-theme "${ORIG_ICON_THEME:-}"
  restore_gsetting org.gnome.desktop.interface color-scheme "${ORIG_COLOR_SCHEME:-}"

  restore_gsetting org.gnome.desktop.background picture-uri "${ORIG_BG_URI:-}"
  restore_gsetting org.gnome.desktop.background picture-uri-dark "${ORIG_BG_URI_DARK:-}"
  restore_gsetting org.gnome.desktop.background picture-options "${ORIG_BG_OPTIONS:-}"

  if has_gsettings_schema "org.gnome.shell.extensions.user-theme"; then
    restore_gsetting org.gnome.shell.extensions.user-theme name "${ORIG_USER_THEME:-}"
  elif [[ -n "$USER_THEME_SCHEMADIR" ]]; then
    restore_gsetting org.gnome.shell.extensions.user-theme name "${ORIG_USER_THEME:-}" "$USER_THEME_SCHEMADIR"
  fi

  restore_gsetting org.gnome.shell.extensions.dash-to-dock custom-background-color "${ORIG_DOCK_CUSTOM_BG:-}"
  restore_gsetting org.gnome.shell.extensions.dash-to-dock background-color "${ORIG_DOCK_BG_COLOR:-}"
  restore_gsetting org.gnome.shell.extensions.dash-to-dock transparency-mode "${ORIG_DOCK_TRANS_MODE:-}"
  restore_gsetting org.gnome.shell.extensions.dash-to-dock background-opacity "${ORIG_DOCK_BG_OPACITY:-}"
  restore_gsetting org.gnome.shell.extensions.dash-to-dock custom-theme-running-dots-color "${ORIG_DOCK_DOTS_COLOR:-}"
  restore_gsetting org.gnome.shell.extensions.dash-to-dock custom-theme-running-dots-border-color "${ORIG_DOCK_DOTS_BORDER:-}"

  restore_gsetting org.gnome.shell.extensions.ding start-corner "${ORIG_DING_CORNER:-}"

  if [[ "$DRY_RUN" -eq 0 ]]; then
    log_ok "Restored gsettings snapshot from $BACKUP_ENV"
  fi
}

# ── Step 2: Restore or Remove GTK4 & GTK3 Dual-Mode CSS ──────────────────────
restore_gtk_css_pair() {
  local label="$1"
  local dest_dir="$2"
  local backup_name="$3"
  local dest_css="$dest_dir/gtk.css"
  local backup_path="$STATE_DIR/$backup_name"

  if [[ -f "$backup_path" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "Restore $backup_path -> $dest_css"
    else
      mkdir -p "$dest_dir"
      mv -f "$backup_path" "$dest_css"
      log_ok "Restored original $label CSS: $dest_css"
    fi
  elif [[ -f "$dest_css" ]] && grep -qE "DAEHAN-NAJEON-THEME|DAEHAN-SAEBYEOK-S3" "$dest_css"; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "Remove DAEHAN-SAEBYEOK $dest_css"
    else
      rm -f "$dest_css"
      log_ok "Removed DAEHAN-SAEBYEOK $label CSS: $dest_css"
    fi
  else
    log_info "No DAEHAN-SAEBYEOK $label CSS to remove at $dest_css"
  fi

  local variant
  for variant in gtk-dark.css gtk-light.css; do
    local vpath="$dest_dir/$variant"
    if [[ -f "$vpath" ]] && grep -qE "DAEHAN-NAJEON-THEME|DAEHAN-SAEBYEOK-S3" "$vpath"; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log_plan "rm -f $vpath"
      else
        rm -f "$vpath"
        log_ok "Removed $vpath"
      fi
    fi
  done
}

# ── Step 3: Remove User Theme Directories, Switcher & Terminal Assets ────────
remove_user_assets() {
  local target
  for target in \
    "$ICON_DEST_DIR" \
    "$THEME_DEST_DIR" \
    "$BG_DEST_DIR" \
    "$TERMINAL_DEST_DIR" \
    "$SWITCHER_BIN" \
    "$BG_PROPS_DIR/daehan-najeon.xml" \
    "$BG_PROPS_DIR/daehan-najeon-portrait.xml"; do
    if [[ -e "$target" || -L "$target" ]]; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log_plan "rm -rf $target"
      else
        rm -rf "$target"
        log_ok "Removed $target"
      fi
    fi
  done

  for target in "$BACKUP_ENV" "$MODE_FILE"; do
    if [[ -f "$target" ]]; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log_plan "rm -f $target"
      else
        rm -f "$target"
      fi
    fi
  done
  if [[ "$DRY_RUN" -eq 0 ]]; then
    rmdir "$STATE_DIR" 2>/dev/null || true
  fi
}

# ── Step 4: Opt-In System Rollback (Plymouth + GDM3) ─────────────────────────
restore_system_layer() {
  local gdm_restore="$SCRIPT_DIR/gdm3/restore_gdm3.sh"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Restore Plymouth default.plymouth alternative (from $PLYMOUTH_BACKUP_DIR/original.txt or --auto)"
    log_plan "sudo update-alternatives --remove default.plymouth $PLYMOUTH_DEST/daehan-najeon.plymouth"
    log_plan "sudo rm -rf $PLYMOUTH_DEST"
    log_plan "sudo update-initramfs -u"
    if [[ -f "$gdm_restore" ]]; then
      bash "$gdm_restore" --dry-run || true
    fi
    return 0
  fi

  local SUDO=""
  if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    if ! command -v sudo >/dev/null 2>&1; then
      echo "[ERROR] --with-system rollback requires root privileges (sudo not found)." >&2
      exit 1
    fi
    SUDO="sudo"
  fi

  if [[ -d "$PLYMOUTH_DEST" ]] || [[ -f "$PLYMOUTH_BACKUP_DIR/original.txt" ]]; then
    if [[ -f "$PLYMOUTH_BACKUP_DIR/original.txt" ]]; then
      local orig_plymouth
      orig_plymouth="$(head -n 1 "$PLYMOUTH_BACKUP_DIR/original.txt" | tr -d '\r')"
      if [[ -n "$orig_plymouth" && -f "$orig_plymouth" ]]; then
        $SUDO update-alternatives --set default.plymouth "$orig_plymouth" || true
      else
        $SUDO update-alternatives --auto default.plymouth || true
      fi
    else
      $SUDO update-alternatives --auto default.plymouth || true
    fi

    $SUDO update-alternatives --remove default.plymouth "$PLYMOUTH_DEST/daehan-najeon.plymouth" 2>/dev/null || true
    $SUDO rm -rf "$PLYMOUTH_DEST"
    $SUDO update-initramfs -u
    log_ok "Restored Plymouth default boot theme and rebuilt initramfs."
  else
    log_info "No DAEHAN-SAEBYEOK Plymouth installation detected; skipping Plymouth restore."
  fi

  if [[ -f "$gdm_restore" ]]; then
    $SUDO bash "$gdm_restore"
  else
    log_warn "GDM3 restore script not found ($gdm_restore); skipping GDM3 restore."
  fi
}

# ── Main Execution Flow ──────────────────────────────────────────────────────
log_info "DAEHAN-SAEBYEOK S3 uninstaller starting (dry-run=$DRY_RUN, with-system=$WITH_SYSTEM)"

restore_state
restore_gtk_css_pair "GTK4/libadwaita" "$GTK4_DIR" "gtk-4.0.gtk.css.bak"
restore_gtk_css_pair "GTK3" "$GTK3_DIR" "gtk-3.0.gtk.css.bak"
remove_user_assets

if [[ "$WITH_SYSTEM" -eq 1 ]]; then
  restore_system_layer
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_ok "Dry-run rollback complete. Zero files or system settings were modified."
else
  log_ok "DAEHAN-SAEBYEOK S3 theme rollback complete."
fi
