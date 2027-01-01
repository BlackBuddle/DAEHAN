#!/usr/bin/env bash
set -euo pipefail

# DAEHAN-NAJEON-THEME: GNOME Terminal 16-Color Couture Ottchil Profile Installer
# HPE-BrainOS (DAEHAN v3.7.0) — Couture Ottchil & Optical Nacre
# Zero purple (HSV 265..335 deg = 0); ANSI Magenta mapped to Dancheong Coral / Rose Gold (Hue < 25 deg).
# Idempotent: creates or updates a dedicated profile without overwriting existing user profiles.

PROFILE_NAME="DAEHAN Couture"
PROFILE_UUID="d4e8a701-3700-4c07-8a1e-000dae4a0001"
BASE_PATH="/org/gnome/terminal/legacy/profiles:"

BG_COLOR="#080B0E"
FG_COLOR="#EFF6F4"
BOLD_COLOR="#EFF6F4"
CURSOR_BG="#4FD1BE"
CURSOR_FG="#080B0E"
HIGHLIGHT_BG="#1D353C"
HIGHLIGHT_FG="#EFF6F4"

PALETTE="['#17202A', '#E5746E', '#4FD1BE', '#D8C292', '#6FAEE8', '#E38C74', '#5AD6D2', '#D6E2DF', '#8294A3', '#F0918B', '#7AE3D3', '#E8D4A8', '#92C5F2', '#EEAA95', '#86E5E2', '#EFF6F4']"

DRY_RUN=0
SET_DEFAULT=0

usage() {
  cat <<'EOF'
Usage: apply_gnome_terminal.sh [OPTIONS]

Installs or updates the 'DAEHAN Couture' 16-color palette profile in GNOME Terminal
via dconf safely and idempotently.

Options:
  --dry-run              Print planned dconf changes without modifying settings
  --set-default          Also set the DAEHAN Couture profile as GNOME Terminal's default
  --profile-name <NAME>  Override visible profile name (default: "DAEHAN Couture")
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --set-default)
      SET_DEFAULT=1
      shift
      ;;
    --profile-name)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "[ERROR] --profile-name requires a non-empty value." >&2
        exit 2
      fi
      PROFILE_NAME="$2"
      shift 2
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
log_plan() { printf '[DRY-RUN] %s\n' "$*"; }

gvariant_quote() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\'/\\\'}"
  printf "'%s'\n" "$s"
}

ensure_dbus_session() {
  if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    local bus="/run/user/$(id -u)/bus"
    if [[ -S "$bus" ]]; then
      export DBUS_SESSION_BUS_ADDRESS="unix:path=${bus}"
    fi
  fi
}

dconf_write() {
  local key="$1"
  local val="$2"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    log_plan "dconf write $key \"$val\""
    return 0
  fi
  dconf write "$key" "$val"
}

if [[ "$DRY_RUN" -eq 0 ]]; then
  if ! command -v dconf >/dev/null 2>&1; then
    echo "[ERROR] dconf command not found. Install dconf-cli (sudo apt install dconf-cli) or pass --dry-run." >&2
    exit 1
  fi
  ensure_dbus_session
fi

CURRENT_LIST=""
if command -v dconf >/dev/null 2>&1; then
  CURRENT_LIST="$(dconf read "$BASE_PATH/list" 2>/dev/null || true)"
fi

UPDATED_LIST=""
if [[ -z "$CURRENT_LIST" || "$CURRENT_LIST" == "@as []" || "$CURRENT_LIST" == "[]" ]]; then
  UPDATED_LIST="['$PROFILE_UUID']"
elif grep -Fq "'$PROFILE_UUID'" <<< "$CURRENT_LIST"; then
  UPDATED_LIST="$CURRENT_LIST"
else
  UPDATED_LIST="${CURRENT_LIST%]}, '$PROFILE_UUID']"
fi

PROFILE_PATH="$BASE_PATH/:$PROFILE_UUID"
QUOTED_NAME="$(gvariant_quote "$PROFILE_NAME")"

log_info "Configuring GNOME Terminal profile '$PROFILE_NAME' ($PROFILE_UUID, dry-run=$DRY_RUN)"

dconf_write "$BASE_PATH/list" "$UPDATED_LIST"
dconf_write "$PROFILE_PATH/visible-name" "$QUOTED_NAME"
dconf_write "$PROFILE_PATH/use-theme-colors" "false"
dconf_write "$PROFILE_PATH/use-theme-transparency" "false"
dconf_write "$PROFILE_PATH/background-color" "'$BG_COLOR'"
dconf_write "$PROFILE_PATH/foreground-color" "'$FG_COLOR'"
dconf_write "$PROFILE_PATH/bold-color-same-as-fg" "false"
dconf_write "$PROFILE_PATH/bold-color" "'$BOLD_COLOR'"
dconf_write "$PROFILE_PATH/cursor-colors-set" "true"
dconf_write "$PROFILE_PATH/cursor-background-color" "'$CURSOR_BG'"
dconf_write "$PROFILE_PATH/cursor-foreground-color" "'$CURSOR_FG'"
dconf_write "$PROFILE_PATH/highlight-colors-set" "true"
dconf_write "$PROFILE_PATH/highlight-background-color" "'$HIGHLIGHT_BG'"
dconf_write "$PROFILE_PATH/highlight-foreground-color" "'$HIGHLIGHT_FG'"
dconf_write "$PROFILE_PATH/palette" "$PALETTE"

if [[ "$SET_DEFAULT" -eq 1 ]]; then
  dconf_write "$BASE_PATH/default" "'$PROFILE_UUID'"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_ok "Dry-run complete. Zero GNOME Terminal dconf settings were modified."
else
  log_ok "Applied GNOME Terminal profile '$PROFILE_NAME' ($PROFILE_UUID)."
fi
