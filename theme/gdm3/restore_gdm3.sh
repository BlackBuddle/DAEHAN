#!/usr/bin/env bash
set -euo pipefail

# DAEHAN-NAJEON-THEME: Safe GDM3 Theme Rollback
# Restores the pristine backed-up GNOME Shell / Yaru gresource with mode 0644
# and verifies archive integrity via gresource list.

BACKUP_DIR="/var/backups/daehan-najeon-gdm3"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: restore_gdm3.sh [--dry-run] [-h|--help]

Restores the original Ubuntu/GNOME Shell GDM3 gresource from
/var/backups/daehan-najeon-gdm3/ with mode 0644 and verifies integrity.

Options:
  --dry-run   Print planned restore target and source backup without modifying files
  -h, --help  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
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

BACKUP_SRC=""
if [[ -f "$BACKUP_DIR/original.bak" ]]; then
  BACKUP_SRC="$BACKUP_DIR/original.bak"
else
  BACKUP_SRC="$(ls -1t "$BACKUP_DIR"/gresource.*.bak 2>/dev/null | head -n 1 || true)"
fi

if [[ -z "$BACKUP_SRC" || ! -f "$BACKUP_SRC" ]]; then
  echo "[INFO] No GDM3 backup found in $BACKUP_DIR; nothing to restore."
  exit 0
fi

TARGET_GRESOURCE=""
if [[ -f "$BACKUP_DIR/original_target.txt" ]]; then
  TARGET_GRESOURCE="$(head -n 1 "$BACKUP_DIR/original_target.txt" | tr -d '\r')"
fi

if [[ -z "$TARGET_GRESOURCE" ]]; then
  for candidate in \
    "/usr/share/gnome-shell/theme/Yaru/gnome-shell-theme.gresource" \
    "/usr/share/gnome-shell/gnome-shell-theme.gresource"; do
    if [[ -f "$candidate" ]]; then
      TARGET_GRESOURCE="$(readlink -f "$candidate")"
      break
    fi
  done
fi

if [[ -z "$TARGET_GRESOURCE" ]]; then
  echo "[ERROR] Could not determine target gresource path for restoration." >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Would restore $BACKUP_SRC -> $TARGET_GRESOURCE (mode 0644)."
  echo "[DRY-RUN] Would verify integrity with gresource list."
  exit 0
fi

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "[ERROR] Root privileges required to restore GDM3 gresource. Re-run with sudo." >&2
  exit 1
fi

TMP_RESTORE="${TARGET_GRESOURCE}.restore.tmp.$$"
install -m 0644 "$BACKUP_SRC" "$TMP_RESTORE"
mv -f "$TMP_RESTORE" "$TARGET_GRESOURCE"
chmod 0644 "$TARGET_GRESOURCE"

if command -v gresource >/dev/null 2>&1; then
  ENTRY_COUNT="$(gresource list "$TARGET_GRESOURCE" | wc -l)"
  if [[ "$ENTRY_COUNT" -lt 1 ]]; then
    echo "[ERROR] Restored gresource appears empty: $TARGET_GRESOURCE" >&2
    exit 1
  fi
  echo "[OK] Restored original GDM3 gresource: $TARGET_GRESOURCE (mode 0644, $ENTRY_COUNT resources verified)."
else
  echo "[OK] Restored original GDM3 gresource: $TARGET_GRESOURCE (mode 0644)."
fi
