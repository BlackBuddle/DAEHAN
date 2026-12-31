#!/usr/bin/env bash
set -euo pipefail

# DAEHAN-SAEBYEOK-S3: GNOME Terminal Dual-Mode Profile Installer
# Installs idempotent dconf profiles for Pre-Dawn Dark (어슴새벽) and
# Daybreak Light (갓밝이) with zero purple/magenta ANSI colors.

DARK_UUID="5a3b0e01-5300-4d3a-8c01-000000000001"
LIGHT_UUID="5a3b0e01-5300-4d3a-8c01-000000000002"
BASE_PATH="/org/gnome/terminal/legacy/profiles:"

DRY_RUN=0
MODE="both"
SET_DEFAULT=""

usage() {
  cat <<'EOF'
Usage: apply_gnome_terminal.sh [--dry-run] [--set-default dark|light] [dark|light|both]

Installs DAEHAN-SAEBYEOK S3 Pre-Dawn Dark and/or Daybreak Light profiles into
GNOME Terminal via dconf without modifying existing user profiles.

Options:
  --dry-run                Print planned dconf changes without modifying settings
  --set-default dark|light Set the installed Dark or Light profile as default
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --set-default)
      if [[ $# -lt 2 ]]; then
        echo "[ERROR] --set-default requires 'dark' or 'light'" >&2
        exit 2
      fi
      SET_DEFAULT="$2"
      shift 2
      ;;
    dark|light|both)
      MODE="$1"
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

if [[ -n "$SET_DEFAULT" && "$SET_DEFAULT" != "dark" && "$SET_DEFAULT" != "light" ]]; then
  echo "[ERROR] Invalid --set-default value: $SET_DEFAULT (expected dark or light)" >&2
  exit 2
fi

log_info() { printf '[INFO] %s\n' "$*"; }
log_ok()   { printf '[OK] %s\n' "$*"; }
log_plan() { printf '[DRY-RUN] %s\n' "$*"; }

dconf_write() {
  local key="$1"
  local val="$2"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "dconf write $key $val"
    return 0
  fi
  dconf write "$key" "$val"
}

register_profile_uuid() {
  local uuid="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "Ensure '$uuid' is registered in ${BASE_PATH}/list"
    return 0
  fi
  local cur_list=""
  cur_list="$(dconf read "${BASE_PATH}/list" 2>/dev/null || true)"
  if [[ "$cur_list" == *"'$uuid'"* ]]; then
    return 0
  fi
  if [[ -z "$cur_list" || "$cur_list" == "@as []" || "$cur_list" == "[]" ]]; then
    dconf write "${BASE_PATH}/list" "['${uuid}']"
  else
    local updated="${cur_list%]}, '${uuid}']"
    dconf write "${BASE_PATH}/list" "$updated"
  fi
}

apply_dark_profile() {
  local p="${BASE_PATH}/:${DARK_UUID}"
  register_profile_uuid "$DARK_UUID"
  dconf_write "${p}/visible-name" "'DAEHAN-SAEBYEOK S3 Dark'"
  dconf_write "${p}/use-theme-colors" "false"
  dconf_write "${p}/use-theme-transparency" "false"
  dconf_write "${p}/background-color" "'#06090E'"
  dconf_write "${p}/foreground-color" "'#EEF5FA'"
  dconf_write "${p}/bold-color-same-as-fg" "true"
  dconf_write "${p}/cursor-colors-set" "true"
  dconf_write "${p}/cursor-background-color" "'#66ECE0'"
  dconf_write "${p}/cursor-foreground-color" "'#06090E'"
  dconf_write "${p}/highlight-colors-set" "true"
  dconf_write "${p}/highlight-background-color" "'#1E3648'"
  dconf_write "${p}/highlight-foreground-color" "'#EEF5FA'"
  dconf_write "${p}/palette" "['#121A26', '#EB6A5E', '#5BE3B6', '#F2B866', '#5FA8F5', '#F08264', '#66ECE0', '#C7D6E4', '#7F94A8', '#FF8A7E', '#7CF0C8', '#FFD08A', '#86C1FF', '#FFB094', '#94F7EE', '#EEF5FA']"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    log_ok "Installed GNOME Terminal profile: DAEHAN-SAEBYEOK S3 Dark"
  fi
}

apply_light_profile() {
  local p="${BASE_PATH}/:${LIGHT_UUID}"
  register_profile_uuid "$LIGHT_UUID"
  dconf_write "${p}/visible-name" "'DAEHAN-SAEBYEOK S3 Light'"
  dconf_write "${p}/use-theme-colors" "false"
  dconf_write "${p}/use-theme-transparency" "false"
  dconf_write "${p}/background-color" "'#F3F7FA'"
  dconf_write "${p}/foreground-color" "'#0E1722'"
  dconf_write "${p}/bold-color-same-as-fg" "true"
  dconf_write "${p}/cursor-colors-set" "true"
  dconf_write "${p}/cursor-background-color" "'#0D6B68'"
  dconf_write "${p}/cursor-foreground-color" "'#FFFFFF'"
  dconf_write "${p}/highlight-colors-set" "true"
  dconf_write "${p}/highlight-background-color" "'#C9E3E8'"
  dconf_write "${p}/highlight-foreground-color" "'#0E1722'"
  dconf_write "${p}/palette" "['#0E1722', '#B82E26', '#0F6E52', '#8F5310', '#1759A8', '#A83E24', '#0D6B68', '#52667A', '#3D5063', '#9E221B', '#0A5942', '#78430A', '#104587', '#8F311A', '#095452', '#243445']"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    log_ok "Installed GNOME Terminal profile: DAEHAN-SAEBYEOK S3 Light"
  fi
}

if [[ "$DRY_RUN" -eq 0 ]] && ! command -v dconf >/dev/null 2>&1; then
  log_info "dconf not available; skipping GNOME Terminal profile installation."
  exit 0
fi

case "$MODE" in
  dark)
    apply_dark_profile
    ;;
  light)
    apply_light_profile
    ;;
  both)
    apply_dark_profile
    apply_light_profile
    ;;
esac

if [[ "$SET_DEFAULT" == "dark" ]]; then
  dconf_write "${BASE_PATH}/default" "'${DARK_UUID}'"
elif [[ "$SET_DEFAULT" == "light" ]]; then
  dconf_write "${BASE_PATH}/default" "'${LIGHT_UUID}'"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_ok "Dry-run complete. Zero dconf settings were modified."
fi
