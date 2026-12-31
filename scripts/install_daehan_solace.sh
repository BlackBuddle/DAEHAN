#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
# Idempotent user-space OS launcher & Najeon 3D RGBA PNG icon installer for DAEHAN Solace v3.7.0 (撫民).
# Zero sudo, zero apt, zero pip, zero GTK_THEME exports.
set -euo pipefail

SOLACE_VERSION="3.7.0"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PNG_SRC="${REPO_ROOT}/desktop/assets/daehan-solace.png"
NAJEON_SRC_ROOT="${REPO_ROOT}/theme/icons/Daehan-Najeon"
DESKTOP_SRC="${REPO_ROOT}/desktop/assets/daehan-solace.desktop"
if [[ ! -f "${DESKTOP_SRC}" && -f "${REPO_ROOT}/desktop/daehan-solace.desktop" ]]; then
  DESKTOP_SRC="${REPO_ROOT}/desktop/daehan-solace.desktop"
fi

BIN_DIR="${HOME}/.local/bin"
BIN_DST="${BIN_DIR}/daehan-solace"

HICOLOR_ROOT="${HOME}/.local/share/icons/hicolor"
HICOLOR_DIR="${HICOLOR_ROOT}/256x256/apps"
HICOLOR_ICON="${HICOLOR_DIR}/daehan-solace.png"
STALE_HICOLOR_SVG="${HICOLOR_ROOT}/scalable/apps/daehan-solace.svg"

NAJEON_THEME_ROOT="${HOME}/.local/share/icons/Daehan-Najeon"
NAJEON_ICON_DIR="${NAJEON_THEME_ROOT}/256x256/apps"
NAJEON_ICON="${NAJEON_ICON_DIR}/daehan-solace.png"
STALE_NAJEON_SVG="${NAJEON_THEME_ROOT}/scalable/apps/daehan-solace.svg"

APP_DIR="${HOME}/.local/share/applications"
APP_DESKTOP="${APP_DIR}/daehan-solace.desktop"

resolve_desktop_dir() {
  local d=""
  if command -v xdg-user-dir >/dev/null 2>&1; then
    d="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
  fi
  if [[ -n "${d}" && "${d}" != "${HOME}" ]]; then
    printf '%s\n' "${d}"
  else
    printf '%s\n' "${HOME}/Desktop"
  fi
}

DESKTOP_DIR="$(resolve_desktop_dir)"
DESKTOP_SHORTCUT="${DESKTOP_DIR}/DAEHAN-Solace.desktop"

ensure_dbus_session() {
  if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    local bus="/run/user/$(id -u)/bus"
    if [[ -S "${bus}" ]]; then
      export DBUS_SESSION_BUS_ADDRESS="unix:path=${bus}"
    fi
  fi
}

render_desktop_file() {
  local target="$1"
  local mode="$2"
  local target_dir tmp_file
  target_dir="$(dirname "${target}")"
  mkdir -p "${target_dir}"
  tmp_file="$(mktemp "${target_dir}/.daehan-solace.desktop.XXXXXX")"
  trap 'rm -f "${tmp_file:-}"' RETURN

  if command -v python3 >/dev/null 2>&1; then
    python3 - "${DESKTOP_SRC}" "${tmp_file}" "${HOME}" <<'PY'
import sys
src_path, dst_path, home_dir = sys.argv[1], sys.argv[2], sys.argv[3]
lines = open(src_path, "r", encoding="utf-8").read().splitlines()
out_lines = []
for line in lines:
    if line.startswith("Exec="):
        exec_val = line[len("Exec="):].replace("__HOME__", home_dir)
        # FreeDesktop Desktop Entry Spec quoting for Exec= paths
        escaped = exec_val.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
        out_lines.append(f'Exec="{escaped}"')
    else:
        out_lines.append(line.replace("__HOME__", home_dir))
with open(dst_path, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(out_lines) + "\n")
PY
  else
    local line replaced escaped_exec
    : > "${tmp_file}"
    while IFS= read -r line || [[ -n "${line}" ]]; do
      if [[ "${line}" == *__HOME__* ]]; then
        replaced="${line%%__HOME__*}${HOME}${line#*__HOME__}"
      else
        replaced="${line}"
      fi
      if [[ "${replaced}" == Exec=* ]]; then
        escaped_exec="${replaced#Exec=}"
        escaped_exec="${escaped_exec//\\/\\\\}"
        escaped_exec="${escaped_exec//\"/\\\"}"
        escaped_exec="${escaped_exec//\$/\\\$}"
        escaped_exec="${escaped_exec//\`/\\\`}"
        printf 'Exec="%s"\n' "${escaped_exec}" >> "${tmp_file}"
      else
        printf '%s\n' "${replaced}" >> "${tmp_file}"
      fi
    done < "${DESKTOP_SRC}"
  fi

  chmod "${mode}" "${tmp_file}"
  mv -f "${tmp_file}" "${target}"
  tmp_file=""
}

do_install() {
  if [[ ! -f "${PNG_SRC}" ]]; then
    echo "[ERROR] Missing RGBA PNG asset: ${PNG_SRC}" >&2
    exit 1
  fi
  if [[ ! -f "${DESKTOP_SRC}" ]]; then
    echo "[ERROR] Missing desktop entry template: ${DESKTOP_SRC}" >&2
    exit 1
  fi

  mkdir -p "${BIN_DIR}" "${HICOLOR_DIR}" "${APP_DIR}"

  local escaped_repo tmp_bin
  printf -v escaped_repo '%q' "${REPO_ROOT}"
  tmp_bin="$(mktemp "${BIN_DIR}/.daehan-solace.XXXXXX")"
  trap 'rm -f "${tmp_bin:-}"' RETURN
  cat > "${tmp_bin}" <<EOF
#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
set -euo pipefail
unset GTK_THEME || true
REPO_ROOT=${escaped_repo}
export PYTHONPATH="\${REPO_ROOT}:\${REPO_ROOT}/desktop\${PYTHONPATH:+:\${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

# Preserve local CPU-only voice-venv & ONNX voice models dynamically via \${HOME}
VOICE_VENV="\${HOME}/.local/share/daehan/voice-venv"
VOICE_DIR="\${HOME}/.local/share/daehan/voice"
if [[ -d "\${VOICE_VENV}/lib" ]]; then
  for _sp in "\${VOICE_VENV}"/lib/python*/site-packages; do
    if [[ -d "\${_sp}" ]]; then
      export PYTHONPATH="\${PYTHONPATH}:\${_sp}"
    fi
  done
fi
export CUDA_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
export ORT_DISABLE_CUDA="1"
if [[ -z "\${DAEHAN_PIPER_MODEL:-}" ]]; then
  if [[ -f "\${VOICE_DIR}/snap_female12_kind_22k.onnx" ]]; then
    export DAEHAN_PIPER_MODEL="\${VOICE_DIR}/snap_female12_kind_22k.onnx"
  elif [[ -f "\${VOICE_DIR}/tts/ko/model.onnx" ]]; then
    export DAEHAN_PIPER_MODEL="\${VOICE_DIR}/tts/ko/model.onnx"
  fi
fi
if [[ -z "\${DAEHAN_SHERPA_STT_DIR:-}" ]]; then
  if [[ -d "\${VOICE_DIR}/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17" ]]; then
    export DAEHAN_SHERPA_STT_DIR="\${VOICE_DIR}/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
  elif [[ -d "\${VOICE_DIR}/sense-voice" ]]; then
    export DAEHAN_SHERPA_STT_DIR="\${VOICE_DIR}/sense-voice"
  fi
fi

exec python3 -m desktop.daehan_solace.main "\$@"
EOF
  chmod 0755 "${tmp_bin}"
  mv -f "${tmp_bin}" "${BIN_DST}"
  tmp_bin=""

  # Remove stale scalable SVGs and install multi-resolution RGBA PNGs
  rm -f "${STALE_HICOLOR_SVG}" "${STALE_NAJEON_SVG}"
  install -m 0644 "${PNG_SRC}" "${HICOLOR_ICON}"

  local sz src_sz
  for sz in 48x48 64x64 128x128; do
    src_sz="${NAJEON_SRC_ROOT}/${sz}/apps/daehan-solace.png"
    if [[ -f "${src_sz}" ]]; then
      mkdir -p "${HICOLOR_ROOT}/${sz}/apps"
      install -m 0644 "${src_sz}" "${HICOLOR_ROOT}/${sz}/apps/daehan-solace.png"
    fi
  done

  if [[ -d "${NAJEON_THEME_ROOT}" ]]; then
    mkdir -p "${NAJEON_ICON_DIR}"
    install -m 0644 "${PNG_SRC}" "${NAJEON_ICON}"
    for sz in 48x48 64x64 128x128; do
      src_sz="${NAJEON_SRC_ROOT}/${sz}/apps/daehan-solace.png"
      if [[ -f "${src_sz}" ]]; then
        mkdir -p "${NAJEON_THEME_ROOT}/${sz}/apps"
        install -m 0644 "${src_sz}" "${NAJEON_THEME_ROOT}/${sz}/apps/daehan-solace.png"
      fi
    done
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
      gtk-update-icon-cache -f -t "${NAJEON_THEME_ROOT}" >/dev/null 2>&1 || true
    fi
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -f "${HICOLOR_ROOT}/index.theme" ]]; then
    gtk-update-icon-cache -f -t "${HICOLOR_ROOT}" >/dev/null 2>&1 || true
  fi

  render_desktop_file "${APP_DESKTOP}" 0644
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
  fi

  mkdir -p "${DESKTOP_DIR}"
  render_desktop_file "${DESKTOP_SHORTCUT}" 0755
  ensure_dbus_session
  if command -v gio >/dev/null 2>&1 && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    gio set "${DESKTOP_SHORTCUT}" metadata::trusted true >/dev/null 2>&1 || true
  fi

  echo "[OK] Installed DAEHAN Solace v${SOLACE_VERSION} launcher, 3D Najeon RGBA PNG icon, and desktop shortcut."
  echo "     Self-check: ${BIN_DST} --self-check --sim"
  echo "     Live audit: python3 -m desktop.daehan_solace.main --self-check"
}

do_check() {
  local errors=0

  if [[ ! -x "${BIN_DST}" ]]; then
    echo "[FAIL] Missing or non-executable wrapper: ${BIN_DST}" >&2
    errors=$((errors + 1))
  fi

  if [[ ! -f "${HICOLOR_ICON}" ]]; then
    echo "[FAIL] Missing hicolor PNG icon: ${HICOLOR_ICON}" >&2
    errors=$((errors + 1))
  else
    local sz png_sig
    sz="$(wc -c < "${HICOLOR_ICON}")"
    if (( sz > 262144 )); then
      echo "[FAIL] Hicolor PNG icon exceeds 256 KB (${sz} bytes)" >&2
      errors=$((errors + 1))
    fi
    png_sig="$(od -An -tx1 -N4 "${HICOLOR_ICON}" 2>/dev/null | tr -d ' \n' || true)"
    if [[ "${png_sig}" != "89504e47" ]]; then
      echo "[FAIL] Hicolor icon is not a valid PNG file: ${HICOLOR_ICON}" >&2
      errors=$((errors + 1))
    fi
  fi

  if [[ -f "${STALE_HICOLOR_SVG}" ]]; then
    echo "[FAIL] Stale legacy SVG still present: ${STALE_HICOLOR_SVG}" >&2
    errors=$((errors + 1))
  fi

  if [[ -d "${NAJEON_THEME_ROOT}" && ! -f "${NAJEON_ICON}" ]]; then
    echo "[FAIL] Daehan-Najeon theme directory present but PNG icon missing: ${NAJEON_ICON}" >&2
    errors=$((errors + 1))
  fi

  if [[ ! -f "${APP_DESKTOP}" ]]; then
    echo "[FAIL] Missing application menu desktop entry: ${APP_DESKTOP}" >&2
    errors=$((errors + 1))
  elif grep -q '__HOME__' "${APP_DESKTOP}"; then
    echo "[FAIL] Unexpanded __HOME__ placeholder in ${APP_DESKTOP}" >&2
    errors=$((errors + 1))
  fi

  if [[ ! -x "${DESKTOP_SHORTCUT}" ]]; then
    echo "[FAIL] Missing or non-executable Desktop shortcut (0755 required): ${DESKTOP_SHORTCUT}" >&2
    errors=$((errors + 1))
  elif grep -q '__HOME__' "${DESKTOP_SHORTCUT}"; then
    echo "[FAIL] Unexpanded __HOME__ placeholder in ${DESKTOP_SHORTCUT}" >&2
    errors=$((errors + 1))
  fi

  ensure_dbus_session
  if [[ -f "${DESKTOP_SHORTCUT}" ]] && command -v gio >/dev/null 2>&1 && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    if ! gio info -a metadata::trusted "${DESKTOP_SHORTCUT}" 2>/dev/null | grep -q 'metadata::trusted: true'; then
      echo "[WARN] Desktop shortcut metadata::trusted not set to true (GVFS/DING may prompt)" >&2
    fi
  fi

  if (( errors > 0 )); then
    echo "[CHECK FAIL] ${errors} issue(s) found." >&2
    exit 1
  fi
  echo "[CHECK PASS] DAEHAN Solace v${SOLACE_VERSION} OS launcher & 3D PNG icon installation valid."
  echo "             Verify v3.7.0 runtime & 27L ViT privacy guard via: ${BIN_DST} --self-check --sim"
}

do_uninstall() {
  rm -f "${BIN_DST}" "${HICOLOR_ICON}" "${NAJEON_ICON}" "${STALE_HICOLOR_SVG}" "${STALE_NAJEON_SVG}" "${APP_DESKTOP}" "${DESKTOP_SHORTCUT}"
  local sz
  for sz in 48x48 64x64 128x128; do
    rm -f "${HICOLOR_ROOT}/${sz}/apps/daehan-solace.png" "${NAJEON_THEME_ROOT}/${sz}/apps/daehan-solace.png"
  done
  if command -v update-desktop-database >/dev/null 2>&1 && [[ -d "${APP_DIR}" ]]; then
    update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -d "${NAJEON_THEME_ROOT}" ]]; then
    gtk-update-icon-cache -f -t "${NAJEON_THEME_ROOT}" >/dev/null 2>&1 || true
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -f "${HICOLOR_ROOT}/index.theme" ]]; then
    gtk-update-icon-cache -f -t "${HICOLOR_ROOT}" >/dev/null 2>&1 || true
  fi
  echo "[OK] Uninstalled DAEHAN Solace user-space launcher & icons."
}

case "${1:-}" in
  "")
    do_install
    ;;
  --check)
    do_check
    ;;
  --uninstall)
    do_uninstall
    ;;
  -h|--help)
    echo "DAEHAN Solace v${SOLACE_VERSION} user-space installer"
    echo "Usage: $0 [--check | --uninstall]"
    echo "Post-install self-check: daehan-solace --self-check --sim"
    ;;
  *)
    echo "[ERROR] Unknown option: $1 (expected --check or --uninstall)" >&2
    exit 2
    ;;
esac
