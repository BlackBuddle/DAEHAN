#!/usr/bin/env bash
set -euo pipefail

# DAEHAN OS (v5.0) — Safe Non-Destructive Ubuntu 24.04 / GNOME 46 Defaults Installer
# User-space only (zero sudo). Backs up original dconf keys and files before applying.
# Visual Contract: Couture Ottchil & Optical Nacre (Zero Purple).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
CONFIG_HOME="${XDG_CONFIG_HOME:-$HOME/.config}"
STATE_HOME="${XDG_STATE_HOME:-$HOME/.local/state}"

BACKUP_DIR="${STATE_HOME}/daehan-najeon/ubuntu-defaults-backup"
DCONF_BACKUP="${BACKUP_DIR}/dconf-original.tsv"
FILE_MANIFEST="${BACKUP_DIR}/installed-files.list"
FILE_BACKUP_DIR="${BACKUP_DIR}/files"

DRY_RUN=0
A11Y_ONLY=0
FONT_SCALE="1.0"
HIGH_CONTRAST="0"
REDUCE_MOTION="0"

usage() {
  cat <<'EOF'
Usage: apply_ubuntu_defaults.sh [OPTIONS]

Applies DAEHAN OS Ubuntu 24.04 / GNOME 46 user-space defaults cleanly (no root privileges).
Original dconf values and overwritten files are backed up for restore_ubuntu_defaults.sh.

Options:
  --dry-run                Print planned changes without modifying files or dconf
  --a11y-only              Apply accessibility keys only (font-scale, high-contrast, reduce-motion)
  --font-scale <1.0..1.5>  Set GNOME text-scaling-factor (default: 1.0)
  --high-contrast <0|1>    Toggle GNOME high-contrast mode (default: 0)
  --reduce-motion <0|1>    Disable GNOME animations when 1 (default: 0)
  -h, --help               Show this help message
EOF
}

log_info() { printf '[INFO] %s\n' "$*"; }
log_ok()   { printf '[OK] %s\n' "$*"; }
log_warn() { printf '[WARN] %s\n' "$*"; }
log_plan() { printf '[DRY-RUN] %s\n' "$*"; }

validate_font_scale() {
  local raw="$1"
  if [[ ! "$raw" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "[ERROR] Invalid --font-scale '${raw}': expected numeric value in 1.0..=1.5." >&2
    exit 2
  fi
  local int_part="${raw%%.*}"
  local frac_part=""
  [[ "$raw" == *.* ]] && frac_part="${raw#*.}"
  local int_val=$((10#$int_part))
  local padded="${frac_part}000000"
  local frac_6=$((10#${padded:0:6}))
  local extra="${frac_part:6}"
  local extra_nonzero=0
  [[ "$extra" =~ [1-9] ]] && extra_nonzero=1

  if (( int_val != 1 )) || (( frac_6 > 500000 )) || (( frac_6 == 500000 && extra_nonzero == 1 )); then
    echo "[ERROR] Out-of-range --font-scale '${raw}': must be within 1.0..=1.5." >&2
    exit 2
  fi
  if [[ -z "$frac_part" ]]; then
    FONT_SCALE="${int_val}.0"
  else
    FONT_SCALE="${int_val}.${frac_part}"
  fi
}

validate_bool_01() {
  local flag="$1"
  local val="$2"
  if [[ "$val" != "0" && "$val" != "1" ]]; then
    echo "[ERROR] Invalid ${flag} '${val}': expected 0 or 1." >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --a11y-only) A11Y_ONLY=1; shift ;;
    --font-scale)
      [[ $# -ge 2 ]] || { echo "[ERROR] --font-scale requires a value." >&2; exit 2; }
      validate_font_scale "$2"; shift 2 ;;
    --font-scale=*)
      validate_font_scale "${1#*=}"; shift ;;
    --high-contrast)
      [[ $# -ge 2 ]] || { echo "[ERROR] --high-contrast requires 0 or 1." >&2; exit 2; }
      validate_bool_01 "--high-contrast" "$2"; HIGH_CONTRAST="$2"; shift 2 ;;
    --high-contrast=*)
      val="${1#*=}"; validate_bool_01 "--high-contrast" "$val"; HIGH_CONTRAST="$val"; shift ;;
    --reduce-motion)
      [[ $# -ge 2 ]] || { echo "[ERROR] --reduce-motion requires 0 or 1." >&2; exit 2; }
      validate_bool_01 "--reduce-motion" "$2"; REDUCE_MOTION="$2"; shift 2 ;;
    --reduce-motion=*)
      val="${1#*=}"; validate_bool_01 "--reduce-motion" "$val"; REDUCE_MOTION="$val"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${EUID:-$(id -u)}" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
  echo "[ERROR] Do not run apply_ubuntu_defaults.sh as root (user-space XDG/dconf only)." >&2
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

has_dbus_session() {
  ensure_dbus_session
  [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]
}

A11Y_DCONF_KEYS=(
  "/org/gnome/desktop/interface/text-scaling-factor"
  "/org/gnome/desktop/interface/enable-animations"
  "/org/gnome/desktop/a11y/interface/high-contrast"
  "/org/gnome/desktop/a11y/interface/show-status-shapes"
)

PROFILE_DCONF_KEYS=(
  "/org/gnome/shell/favorite-apps"
  "/org/gnome/desktop/interface/color-scheme"
  "/org/gnome/desktop/interface/gtk-theme"
  "/org/gnome/desktop/interface/icon-theme"
  "/org/gnome/desktop/interface/clock-format"
  "/org/gnome/desktop/interface/clock-show-weekday"
  "/org/gnome/desktop/interface/clock-show-seconds"
  "/org/gnome/desktop/interface/show-battery-percentage"
  "/org/gnome/desktop/privacy/report-technical-problems"
  "/org/gnome/desktop/privacy/send-software-usage-stats"
  "/org/gnome/TextEditor/style-scheme"
  "/org/gnome/TextEditor/use-system-font"
  "/org/gnome/TextEditor/show-line-numbers"
  "/org/gnome/TextEditor/highlight-current-line"
  "/org/gnome/desktop/a11y/applications/screen-reader-enabled"
  "/org/gnome/shell/extensions/dash-to-dock/custom-background-color"
  "/org/gnome/shell/extensions/dash-to-dock/background-color"
  "/org/gnome/shell/extensions/dash-to-dock/transparency-mode"
  "/org/gnome/shell/extensions/dash-to-dock/background-opacity"
  "/org/gnome/shell/extensions/dash-to-dock/custom-theme-running-dots-color"
  "/org/gnome/shell/extensions/dash-to-dock/custom-theme-running-dots-border-color"
  "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"
)

backup_dconf_keys() {
  ensure_dbus_session
  local -a keys=("${A11Y_DCONF_KEYS[@]}")
  if [[ "$A11Y_ONLY" -eq 0 ]]; then
    keys+=("${PROFILE_DCONF_KEYS[@]}")
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Backup original dconf keys (${#keys[@]} keys) -> ${DCONF_BACKUP}"
    return 0
  fi
  mkdir -p "$BACKUP_DIR"
  if [[ ! -f "$DCONF_BACKUP" ]]; then
    printf '# key\toriginal_value\n' > "$DCONF_BACKUP"
  fi
  local k cur
  for k in "${keys[@]}"; do
    if awk -F'\t' -v k="$k" '$1==k{f=1} END{exit !f}' "$DCONF_BACKUP" 2>/dev/null; then
      continue
    fi
    cur="__UNSET__"
    if command -v dconf >/dev/null 2>&1; then
      local val
      val="$(dconf read "$k" 2>/dev/null || true)"
      [[ -n "$val" ]] && cur="$val"
    fi
    printf '%s\t%s\n' "$k" "$cur" >> "$DCONF_BACKUP"
  done
  log_ok "Backed up original dconf state -> ${DCONF_BACKUP}"
}

record_manifest_entry() {
  local dest="$1"
  touch "$FILE_MANIFEST"
  if ! grep -Fxq -- "$dest" "$FILE_MANIFEST" 2>/dev/null; then
    printf '%s\n' "$dest" >> "$FILE_MANIFEST"
  fi
}

install_tracked_file() {
  local src="$1"
  local dest="$2"
  local mode="$3"
  if [[ ! -f "$src" ]]; then
    log_warn "Missing source file: $src"
    return 0
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "install -m ${mode} ${src} -> ${dest}"
    return 0
  fi
  mkdir -p "$(dirname "$dest")" "$BACKUP_DIR" "$FILE_BACKUP_DIR"
  if [[ -f "$dest" ]] && ! grep -Fxq -- "$dest" "$FILE_MANIFEST" 2>/dev/null; then
    local safe_name
    safe_name="$(printf '%s' "$dest" | tr '/: \\' '____')"
    if [[ ! -f "${FILE_BACKUP_DIR}/${safe_name}" ]]; then
      cp -p "$dest" "${FILE_BACKUP_DIR}/${safe_name}"
    fi
  fi
  install -m "$mode" "$src" "$dest"
  if [[ "$mode" == "0755" ]]; then
    chmod +x "$dest"
  fi
  record_manifest_entry "$dest"
}

install_user_assets() {
  local mime_dest="${DATA_HOME}/mime/packages/daehan-models.xml"
  install_tracked_file "${SCRIPT_DIR}/mime/daehan-models.xml" "$mime_dest" "0644"
  if command -v update-mime-database >/dev/null 2>&1; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "update-mime-database ${DATA_HOME}/mime"
    else
      update-mime-database "${DATA_HOME}/mime" >/dev/null 2>&1 || true
      log_ok "Updated user MIME database: ${DATA_HOME}/mime"
    fi
  else
    log_info "update-mime-database not found; skipped MIME cache refresh."
  fi

  local gsv_dest="${DATA_HOME}/gtksourceview-5/styles/daehan-najeon.xml"
  install_tracked_file "${SCRIPT_DIR}/gtksourceview-5/daehan-najeon.xml" "$gsv_dest" "0644"

  local f
  for f in "${SCRIPT_DIR}"/nautilus-scripts/*; do
    [[ -f "$f" ]] || continue
    install_tracked_file "$f" "${DATA_HOME}/nautilus/scripts/$(basename "$f")" "0755"
  done

  for f in "${SCRIPT_DIR}"/desktop-entries/*.desktop; do
    [[ -f "$f" ]] || continue
    install_tracked_file "$f" "${DATA_HOME}/applications/$(basename "$f")" "0644"
  done
  if command -v update-desktop-database >/dev/null 2>&1; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      log_plan "update-desktop-database ${DATA_HOME}/applications"
    else
      update-desktop-database "${DATA_HOME}/applications" >/dev/null 2>&1 || true
    fi
  fi

  local env_dest="${CONFIG_HOME}/daehan/daehan-env.sh"
  install_tracked_file "${SCRIPT_DIR}/shell/daehan-env.sh" "$env_dest" "0644"
  log_info "Optional shell integration: add 'source \"${env_dest}\"' to ~/.bashrc or ~/.zshrc."
}

apply_dconf_profile() {
  local profile="${SCRIPT_DIR}/daehan-ubuntu-profile.dconf"
  if [[ ! -f "$profile" ]]; then
    log_warn "Profile not found: $profile"
    return 0
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "dconf load / < ${profile}"
    return 0
  fi
  if ! has_dbus_session; then
    log_warn "No active D-Bus session; skipped loading ${profile} (files installed)."
    return 0
  fi
  if command -v dconf >/dev/null 2>&1; then
    dconf load / < "$profile"
    log_ok "Loaded GNOME user profile from ${profile}"
  else
    log_warn "dconf command not found; skipped loading ${profile}"
  fi
}

set_desktop_key() {
  local schema="$1"
  local key="$2"
  local dconf_path="$3"
  local val="$4"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "gsettings set ${schema} ${key} ${val} (dconf ${dconf_path})"
    return 0
  fi
  if ! has_dbus_session; then
    log_info "No active D-Bus session; skipped ${schema} ${key}"
    return 0
  fi
  if command -v gsettings >/dev/null 2>&1 && gsettings list-schemas 2>/dev/null | grep -Fxq -- "$schema"; then
    gsettings set "$schema" "$key" "$val"
  elif command -v dconf >/dev/null 2>&1; then
    dconf write "$dconf_path" "$val"
  else
    log_info "Neither gsettings nor dconf available; skipped ${schema} ${key}"
  fi
}

apply_a11y_settings() {
  local hc_bool="false"
  [[ "$HIGH_CONTRAST" == "1" ]] && hc_bool="true"
  local anim_bool="true"
  [[ "$REDUCE_MOTION" == "1" ]] && anim_bool="false"

  set_desktop_key "org.gnome.desktop.interface" "text-scaling-factor" \
    "/org/gnome/desktop/interface/text-scaling-factor" "$FONT_SCALE"
  set_desktop_key "org.gnome.desktop.a11y.interface" "high-contrast" \
    "/org/gnome/desktop/a11y/interface/high-contrast" "$hc_bool"
  set_desktop_key "org.gnome.desktop.interface" "enable-animations" \
    "/org/gnome/desktop/interface/enable-animations" "$anim_bool"
}

log_info "DAEHAN Ubuntu defaults starting (dry-run=${DRY_RUN}, a11y-only=${A11Y_ONLY}, font-scale=${FONT_SCALE}, high-contrast=${HIGH_CONTRAST}, reduce-motion=${REDUCE_MOTION})"

backup_dconf_keys
if [[ "$A11Y_ONLY" -eq 0 ]]; then
  install_user_assets
  apply_dconf_profile
fi
apply_a11y_settings

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_ok "Dry-run complete. Zero files or dconf settings were modified."
else
  log_ok "DAEHAN Ubuntu defaults applied. Revert anytime with restore_ubuntu_defaults.sh."
fi
