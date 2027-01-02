#!/usr/bin/env bash
# DAEHAN OS — User Shell Environment & Local Loopback Helper Functions
# Source this snippet from ~/.bashrc or ~/.zshrc:
#   source "${XDG_CONFIG_HOME:-$HOME/.config}/daehan/daehan-env.sh"

export DAEHAN_API_URL="${DAEHAN_API_URL:-http://127.0.0.1:8080}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8080/v1}"

_daehan_http() {
  local method="$1"
  local path="$2"
  local body="${3:-}"
  local url="${DAEHAN_API_URL%/}${path}"
  local -a args=(
    -fsS
    --connect-timeout 2
    --max-time 10
    -X "$method"
  )
  if [[ -n "${DAEHAN_API_TOKEN:-}" ]]; then
    args+=(-H "Authorization: Bearer ${DAEHAN_API_TOKEN}")
  fi
  if [[ -n "$body" ]]; then
    args+=(-H "Content-Type: application/json" -d "$body")
  fi
  curl --noproxy '*' "${args[@]}" "$url"
}

daehan-status() {
  local arbiter game
  if ! arbiter="$(_daehan_http GET /v1/os/arbiter 2>/dev/null)"; then
    printf '[DAEHAN] Daemon unreachable at %s\n' "$DAEHAN_API_URL" >&2
    return 1
  fi
  game="$(_daehan_http GET /v1/os/game-mode 2>/dev/null || printf '{}')"
  printf '== DAEHAN Arbiter (%s) ==\n%s\n' "$DAEHAN_API_URL" "$arbiter"
  printf '== Game Mode ==\n%s\n' "$game"
}

daehan-game() {
  local mode="${1:-toggle}"
  local want=""
  case "$mode" in
    status)
      _daehan_http GET /v1/os/game-mode
      printf '\n'
      return $?
      ;;
    on|1|true)
      want="true"
      ;;
    off|0|false)
      want="false"
      ;;
    toggle)
      local cur
      cur="$(_daehan_http GET /v1/os/game-mode 2>/dev/null || true)"
      if [[ "$cur" == *'"enabled":true'* ]]; then
        want="false"
      else
        want="true"
      fi
      ;;
    *)
      printf 'Usage: daehan-game [on|off|toggle|status]\n' >&2
      return 2
      ;;
  esac
  _daehan_http POST /v1/os/game-mode "{\"enabled\":${want}}"
  printf '\n'
}

daehan-models() {
  local sub="${1:-list}"
  case "$sub" in
    list)
      _daehan_http GET /v1/os/models
      printf '\n'
      ;;
    loaded)
      _daehan_http GET /v1/models
      printf '\n'
      ;;
    jobs)
      _daehan_http GET /v1/os/models/jobs
      printf '\n'
      ;;
    *)
      printf 'Usage: daehan-models [list|loaded|jobs]\n' >&2
      return 2
      ;;
  esac
}

daehan-console() {
  local anchor="${1:-}"
  local url="${DAEHAN_API_URL%/}/ui"
  if [[ -n "$anchor" ]]; then
    url="${url}#${anchor#\#}"
  fi
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$url" >/dev/null 2>&1 &
  else
    printf '%s\n' "$url"
  fi
}
