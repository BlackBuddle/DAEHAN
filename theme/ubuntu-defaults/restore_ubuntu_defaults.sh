#!/usr/bin/env bash
set -euo pipefail

# DAEHAN OS (v5.0) — Non-Destructive Rollback for Ubuntu 24.04 / GNOME 46 Defaults
# Restores backed-up dconf keys and removes/restores installed user-space files (zero sudo).

DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
STATE_HOME="${XDG_STATE_HOME:-$HOME/.local/state}"

BACKUP_DIR="${STATE_HOME}/daehan-najeon/ubuntu-defaults-backup"
DCONF_BACKUP="${BACKUP_DIR}/dconf-original.tsv"
FILE_MANIFEST="${BACKUP_DIR}/installed-files.list"
FILE_BACKUP_DIR="${BACKUP_DIR}/files"

DRY_RUN=0
A11Y_ONLY=0

usage() {
  cat <<'EOF'
Usage: restore_ubuntu_defaults.sh [OPTIONS]

Reverts DAEHAN Ubuntu user-space defaults cleanly and idempotently (no root privileges).

Options:
  --dry-run    Print planned restore/removal steps without modifying files or dconf
  --a11y-only  Restore accessibility dconf keys only
  -h, --help   Show this help message
EOF
}

log_info() { printf '[INFO] %s\n' "$*"; }
log_ok()   { printf '[OK] %s\n' "$*"; }
log_plan() { printf '[DRY-RUN] %s\n' "$*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --a11y-only) A11Y_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${EUID:-$(id -u)}" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
  echo "[ERROR] Do not run restore_ubuntu_defaults.sh as root (user-space XDG/dconf only)." >&2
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

is_a11y_key() {
  case "$1" in
    /org/gnome/desktop/interface/text-scaling-factor|\
    /org/gnome/desktop/interface/enable-animations|\
    /org/gnome/desktop/a11y/interface/*)
      return 0 ;;
    *) return 1 ;;
  esac
}

DAEHANS_KEYBINDING_DIRS=(
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-solace/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-os-console/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-game-mode/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-1/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-2/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-3/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-4/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-5/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-6/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-7/"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-8/"
)

restore_dconf_keys() {
  ensure_dbus_session
  if [[ ! -f "$DCONF_BACKUP" ]]; then
    log_info "No dconf backup found at ${DCONF_BACKUP}; nothing to restore for dconf."
    return 0
  fi
  if [[ "$DRY_RUN" -eq 0 && -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    log_info "No active D-Bus session; skipped live dconf restore."
    return 0
  fi

  local key val
  while IFS=$'\t' read -r key val || [[ -n "${key:-}" ]]; do
    key="${key%$'\r'}"
    val="${val%$'\r'}"
    [[ -z "$key" || "$key" == \#* ]] && continue
    if [[ "$A11Y_ONLY" -eq 1 ]] && ! is_a11y_key "$key"; then
      continue
    fi
    if [[ "$val" == "__UNSET__" || -z "$val" ]]; then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log_plan "dconf reset ${key}"
      elif command -v dconf >/dev/null 2>&1; then
        dconf reset "$key" || true
      fi
    else
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log_plan "dconf write ${key} \"${val}\""
      elif command -v dconf >/dev/null 2>&1; then
        dconf write "$key" "$val" || true
      fi
    fi
  done < "$DCONF_BACKUP"

  if [[ "$A11Y_ONLY" -eq 0 ]]; then
    local kb_dir
    for kb_dir in "${DAEHANS_KEYBINDING_DIRS[@]}"; do
      if [[ "$DRY_RUN" -eq 1 ]]; then
        log_plan "dconf reset -f ${kb_dir}"
      elif command -v dconf >/dev/null 2>&1; then
        dconf reset -f "$kb_dir" || true
      fi
    done
  fi
  if [[ "$DRY_RUN" -eq 0 ]]; then
    log_ok "Restored dconf keys from ${DCONF_BACKUP}"
  fi
}

restore_or_remove_file() {
  local dest="$1"
  local safe_name
  safe_name="$(printf '%s' "$dest" | tr '/: \\' '____')"
  local bak="${FILE_BACKUP_DIR}/${safe_name}"

  if [[ -f "$bak" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "Restore original ${bak} -> ${dest}"
    else
      mkdir -p "$(dirname "$dest")"
      mv -f "$bak" "$dest"
      log_ok "Restored original file: ${dest}"
    fi
  elif [[ -e "$dest" ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "rm -f ${dest}"
    else
      rm -f "$dest"
      log_ok "Removed installed file: ${dest}"
    fi
  fi
}

restore_user_files() {
  local -a targets=()
  if [[ -f "$FILE_MANIFEST" ]]; then
    local line
    while IFS= read -r line || [[ -n "${line:-}" ]]; do
      line="${line%$'\r'}"
      [[ -n "$line" ]] && targets+=("$line")
    done < "$FILE_MANIFEST"
  else
    targets=(
      "${DATA_HOME}/mime/packages/daehan-models.xml"
      "${DATA_HOME}/gtksourceview-5/styles/daehan-najeon.xml"
      "${DATA_HOME}/applications/daehan-os-console.desktop"
      "${DATA_HOME}/applications/daehan-settings.desktop"
      "${DATA_HOME}/applications/daehan-game-mode.desktop"
      "${DATA_HOME}/nautilus/scripts/DAEHAN - 모델로 가져오기"
      "${DATA_HOME}/nautilus/scripts/DAEHAN - AI 워크스페이스에서 열기"
      "${DATA_HOME}/nautilus/scripts/DAEHAN - Solace에게 분석 요청"
      "${CONFIG_HOME}/daehan/daehan-env.sh"
    )
  fi

  local t
  for t in "${targets[@]}"; do
    restore_or_remove_file "$t"
  done

  if [[ "$DRY_RUN" -eq 0 ]]; then
    command -v update-mime-database >/dev/null 2>&1 && update-mime-database "${DATA_HOME}/mime" >/dev/null 2>&1 || true
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${DATA_HOME}/applications" >/dev/null 2>&1 || true
    rm -rf "$BACKUP_DIR"
    rmdir "${CONFIG_HOME}/daehan" 2>/dev/null || true
    log_ok "Removed backup state directory: ${BACKUP_DIR}"
  else
    log_plan "Refresh MIME/desktop caches and remove ${BACKUP_DIR}"
  fi
}

log_info "DAEHAN Ubuntu defaults restore starting (dry-run=${DRY_RUN}, a11y-only=${A11Y_ONLY})"

restore_dconf_keys
if [[ "$A11Y_ONLY" -eq 0 ]]; then
  restore_user_files
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_ok "Dry-run restore complete. Zero files or dconf settings were modified."
else
  log_ok "DAEHAN Ubuntu defaults restore complete."
fi
