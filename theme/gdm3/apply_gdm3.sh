#!/usr/bin/env bash
set -euo pipefail

# DAEHAN-NAJEON-THEME: Safe Non-Destructive GDM3 Theme Installer
# Extracts active Ubuntu 24.04 Yaru/GNOME Shell gresource, creates a timestamped
# backup under /var/backups/daehan-najeon-gdm3/, embeds DAEHAN-Najeon assets & CSS,
# compiles, installs with 0644 permissions (M-05), and verifies integrity.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THEME_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GDM_CSS_SRC="$SCRIPT_DIR/daehan-gdm3.css"
GDM_BG_SRC="$THEME_ROOT/wallpapers/daehan-najeon-gdm-blur.png"
GDM_LOGO_SRC="$THEME_ROOT/plymouth/daehan-najeon/daehan-logo.png"
BACKUP_DIR="/var/backups/daehan-najeon-gdm3"

DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: apply_gdm3.sh [--dry-run] [-h|--help]

Applies the DAEHAN-Najeon dark obsidian lacquer GDM3 login theme safely with
automatic timestamped backup and 0644 permission verification.

Options:
  --dry-run   Inspect detected gresource and print planned steps without changes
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

detect_gresource() {
  local alt_path=""
  if command -v update-alternatives >/dev/null 2>&1; then
    alt_path="$(update-alternatives --query gdm-theme.gresource 2>/dev/null | awk '/^Value: /{print $2; exit}' || true)"
    if [[ -n "$alt_path" && -f "$alt_path" ]]; then
      readlink -f "$alt_path"
      return 0
    fi
  fi

  local candidate
  for candidate in \
    "/usr/share/gnome-shell/theme/Yaru/gnome-shell-theme.gresource" \
    "/usr/share/gnome-shell/gnome-shell-theme.gresource"; do
    if [[ -f "$candidate" ]]; then
      readlink -f "$candidate"
      return 0
    fi
  done

  return 1
}

if [[ ! -f "$GDM_CSS_SRC" ]]; then
  echo "[ERROR] Missing GDM3 CSS source: $GDM_CSS_SRC" >&2
  exit 1
fi

MISSING_TOOLS=()
command -v gresource >/dev/null 2>&1 || MISSING_TOOLS+=("gresource")
command -v glib-compile-resources >/dev/null 2>&1 || MISSING_TOOLS+=("glib-compile-resources")

if [[ ${#MISSING_TOOLS[@]} -gt 0 ]]; then
  echo "[ERROR] Missing required tools (${MISSING_TOOLS[*]}). Install with: sudo apt install libglib2.0-dev-bin" >&2
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] Aborting preview because gresource tooling is not installed."
  fi
  exit 1
fi

TARGET_GRESOURCE=""
if ! TARGET_GRESOURCE="$(detect_gresource)"; then
  echo "[ERROR] Could not locate Ubuntu/GNOME Shell GDM3 gresource file." >&2
  exit 1
fi

echo "[INFO] Detected GDM3 gresource: $TARGET_GRESOURCE"
echo "[INFO] Backup directory: $BACKUP_DIR"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Would require root (sudo) for writing $BACKUP_DIR and $TARGET_GRESOURCE."
  echo "[DRY-RUN] Would save timestamped backup in $BACKUP_DIR/gresource.<timestamp>.bak (and preserve original.bak)."
  echo "[DRY-RUN] Would extract $TARGET_GRESOURCE into a mktemp -d staging directory."
  if [[ -f "$GDM_BG_SRC" ]]; then
    echo "[DRY-RUN] Would embed backdrop: $GDM_BG_SRC"
  else
    echo "[DRY-RUN] Optional backdrop not found ($GDM_BG_SRC); CSS will fall back cleanly to #0B0E11."
  fi
  if [[ -f "$GDM_LOGO_SRC" ]]; then
    echo "[DRY-RUN] Would embed logo: $GDM_LOGO_SRC"
  else
    echo "[DRY-RUN] Optional logo not found ($GDM_LOGO_SRC); login-dialog-logo-bin will omit image."
  fi
  echo "[DRY-RUN] Would append $GDM_CSS_SRC into extracted gdm.css / gnome-shell.css."
  echo "[DRY-RUN] Would compile with glib-compile-resources, verify via gresource list, and install with mode 0644."
  exit 0
fi

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "[ERROR] Root privileges required to modify GDM3 gresource. Re-run with sudo." >&2
  exit 1
fi

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
install -d -m 0755 "$BACKUP_DIR"

if [[ ! -f "$BACKUP_DIR/original.bak" ]]; then
  install -m 0644 "$TARGET_GRESOURCE" "$BACKUP_DIR/original.bak"
  printf '%s\n' "$TARGET_GRESOURCE" > "$BACKUP_DIR/original_target.txt"
  chmod 0644 "$BACKUP_DIR/original_target.txt"
  echo "[OK] Saved pristine baseline backup: $BACKUP_DIR/original.bak"
fi

TS_BACKUP="$BACKUP_DIR/gresource.${TIMESTAMP}.bak"
install -m 0644 "$TARGET_GRESOURCE" "$TS_BACKUP"
echo "[OK] Saved timestamped backup: $TS_BACKUP"

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

EXTRACT_DIR="$WORKDIR/extracted"
mkdir -p "$EXTRACT_DIR"

RESOURCE_LIST="$WORKDIR/resources.txt"
gresource list "$TARGET_GRESOURCE" > "$RESOURCE_LIST"

if [[ ! -s "$RESOURCE_LIST" ]]; then
  echo "[ERROR] Existing gresource reported an empty resource list: $TARGET_GRESOURCE" >&2
  exit 1
fi

while IFS= read -r res_path; do
  [[ -z "$res_path" ]] && continue
  rel_path="${res_path#/}"
  mkdir -p "$EXTRACT_DIR/$(dirname "$rel_path")"
  gresource extract "$TARGET_GRESOURCE" "$res_path" > "$EXTRACT_DIR/$rel_path"
done < "$RESOURCE_LIST"

# Determine the active theme resource directory prefix inside the gresource
CSS_SAMPLE="$(grep -E '(gdm|gnome-shell)\.css$' "$RESOURCE_LIST" | head -n 1 || true)"
if [[ -z "$CSS_SAMPLE" ]]; then
  echo "[ERROR] No gdm.css or gnome-shell.css found inside $TARGET_GRESOURCE" >&2
  exit 1
fi
THEME_PREFIX="$(dirname "$CSS_SAMPLE")"
THEME_REL_DIR="${THEME_PREFIX#/}"

# Stage DAEHAN-Najeon CSS with resource prefix matched to this gresource
STAGED_CSS="$WORKDIR/daehan-gdm3.staged.css"
sed "s|resource:///org/gnome/shell/theme/|resource://${THEME_PREFIX}/|g" "$GDM_CSS_SRC" > "$STAGED_CSS"

# Embed optional wallpaper blur & Phoenix-Taegeuk logo into the extracted resource tree
EXTRA_RESOURCES=()
if [[ -f "$GDM_BG_SRC" ]]; then
  cp "$GDM_BG_SRC" "$EXTRACT_DIR/$THEME_REL_DIR/daehan-najeon-gdm-blur.png"
  EXTRA_RESOURCES+=("${THEME_PREFIX}/daehan-najeon-gdm-blur.png")
fi
if [[ -f "$GDM_LOGO_SRC" ]]; then
  cp "$GDM_LOGO_SRC" "$EXTRACT_DIR/$THEME_REL_DIR/daehan-logo.png"
  EXTRA_RESOURCES+=("${THEME_PREFIX}/daehan-logo.png")
fi

# Idempotently append DAEHAN-Najeon GDM3 CSS to gdm.css / gdm3.css / gnome-shell*.css
PATCHED_COUNT=0
while IFS= read -r res_path; do
  case "$res_path" in
    */gdm.css|*/gdm3.css|*/gnome-shell.css|*/gnome-shell-dark.css)
      css_file="$EXTRACT_DIR/${res_path#/}"
      if [[ -f "$css_file" ]]; then
        awk '
          /\/\* DAEHAN-NAJEON-GDM3-START \*\// { skip=1; next }
          /\/\* DAEHAN-NAJEON-GDM3-END \*\//   { skip=0; next }
          !skip { print }
        ' "$css_file" > "${css_file}.clean"
        {
          cat "${css_file}.clean"
          printf '\n/* DAEHAN-NAJEON-GDM3-START */\n'
          cat "$STAGED_CSS"
          printf '\n/* DAEHAN-NAJEON-GDM3-END */\n'
        } > "$css_file"
        rm -f "${css_file}.clean"
        PATCHED_COUNT=$((PATCHED_COUNT + 1))
      fi
      ;;
  esac
done < "$RESOURCE_LIST"

if [[ "$PATCHED_COUNT" -eq 0 ]]; then
  echo "[ERROR] Failed to patch any stylesheet inside $TARGET_GRESOURCE" >&2
  exit 1
fi

# Build merged unique resource list and XML manifest
ALL_RESOURCES="$WORKDIR/all_resources.txt"
{
  cat "$RESOURCE_LIST"
  for extra in "${EXTRA_RESOURCES[@]}"; do
    printf '%s\n' "$extra"
  done
} | sort -u > "$ALL_RESOURCES"

MANIFEST_XML="$WORKDIR/gnome-shell-theme.gresource.xml"
{
  printf '<?xml version="1.0" encoding="UTF-8"?>\n'
  printf '<gresources>\n'
  printf '  <gresource prefix="/">\n'
  while IFS= read -r res_path; do
    [[ -z "$res_path" ]] && continue
    rel_path="${res_path#/}"
    printf '    <file>%s</file>\n' "$rel_path"
  done < "$ALL_RESOURCES"
  printf '  </gresource>\n'
  printf '</gresources>\n'
} > "$MANIFEST_XML"

COMPILED_OUT="$WORKDIR/gnome-shell-theme.gresource"
glib-compile-resources --sourcedir="$EXTRACT_DIR" --target="$COMPILED_OUT" "$MANIFEST_XML"

# Verify compiled gresource before swapping into place (avoid SIGPIPE with grep -q under pipefail)
VERIFY_LIST="$WORKDIR/verify_resources.txt"
gresource list "$COMPILED_OUT" > "$VERIFY_LIST"
if ! grep -Eq '(gdm|gnome-shell(-dark)?)\.css$' "$VERIFY_LIST"; then
  echo "[ERROR] Compiled gresource failed verification." >&2
  exit 1
fi

TMP_INSTALL="${TARGET_GRESOURCE}.daehan.tmp.$$"
install -m 0644 "$COMPILED_OUT" "$TMP_INSTALL"
mv -f "$TMP_INSTALL" "$TARGET_GRESOURCE"
chmod 0644 "$TARGET_GRESOURCE"

# Post-install integrity check
ENTRY_COUNT="$(gresource list "$TARGET_GRESOURCE" | wc -l)"
echo "[OK] Installed DAEHAN-Najeon GDM3 theme to $TARGET_GRESOURCE (mode 0644, $ENTRY_COUNT resources, $PATCHED_COUNT stylesheets patched)."
echo "[INFO] To revert cleanly at any time, run: sudo bash $SCRIPT_DIR/restore_gdm3.sh"
